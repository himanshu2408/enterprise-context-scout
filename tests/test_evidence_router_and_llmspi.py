"""Permanent failing-first regression tests for Wave 2a evidence routing and LLMSPI/MLX parity.

Covers:
1. Post-retrieval evidence router (mixed code+doc unified single-pass, code-only,
   whole-doc-only, and $0 abstention when neither passes CALIBRATED_RELEVANCE_FLOOR).
2. `federated_all` single-pass pooling across N >= 3 authorized domains (<= 1 synthesis call).
3. `LLMBackendSPI` & MLX parity:
   - Non-offline `LLMBackendSPI` (`complete`) accepted by `_resolve_whole_doc_llm_backend`.
   - `OpenAICompatibleLLMBackend.is_online()` sends `Authorization: Bearer <api_key>`.
   - `LocalGemmaClient.complete` & `OpenWeightsVLLMBackend.complete` (without `temperature`)
     do not raise `TypeError` when invoked by `whole_doc/verify.py` or `LiveWholeDocService`.
   - `MLXLLMBackend` uses `get_process_mlx_cache()` + `GPUMutualExclusionLock`.
   - `BM25sLexicalChannel` caches by `(index_dir, mtime_ns)` and invalidates on `mtime_ns` change.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import sys
import types
import uuid
from pathlib import Path
from typing import Any, Literal

import httpx
import pytest
from fastapi.testclient import TestClient

from context_scout.agents.domain_registry import DomainRegistry
from context_scout.agents.open_weights_vllm_executor import OpenWeightsVLLMExecutor
from context_scout.agents.workflow_pkg.local_gemma_client import LocalGemmaClient
from context_scout.api.dependencies import (
    get_domain_registry,
    get_local_gemma_client,
    get_principal_context,
    get_repository,
)
from context_scout.api.main import create_app
from context_scout.api.routes import evidence_router
from context_scout.config import ScoutSettings
from context_scout.db.repositories import PostgresRLSRepository
from context_scout.db.schema import ASTSymbolRecord, CodeFileRecord, DocChunkRecord
from context_scout.db.session import PoolRole, RLSConnectionManager
from context_scout.mcp_servers.common import PostgresScoutGraphAdapter
from context_scout.schemas.contracts import (
    AuthorityRules,
    DocumentScope,
    DomainPackManifest,
    PrincipalContext,
    RoleType,
)
from context_scout.whole_doc.channels import BM25sLexicalChannel
from context_scout.whole_doc.verify import (
    MLXLLMBackend,
    OpenAICompatibleLLMBackend,
    PointwiseB3Verifier,
)


class _DeterministicTestEmbedder:
    """Unit-norm 768d test double avoiding remote HuggingFace downloads."""

    def __init__(self, model_id: str = "Qwen/Qwen3-Embedding-0.6B", dimensions: int = 768) -> None:
        self.model_id = model_id
        self.dimensions = dimensions
        self.provider_name = "test-double"
        self.supports_matryoshka = True

    def _vec(self, text: str) -> list[float]:
        raw = [0.0] * self.dimensions
        for idx, tok in enumerate(text.lower().split()):
            slot = sum(ord(c) for c in tok) % self.dimensions
            raw[slot] += 1.0 + (idx % 3) * 0.1
        norm = math.sqrt(sum(v * v for v in raw))
        if norm == 0.0:
            raw[0] = 1.0
            return raw
        return [round(v / norm, 6) for v in raw]

    def embed_query(self, text: str) -> list[float]:
        return self._vec(text)

    def embed_text(self, text: str, is_query: bool = False) -> list[float]:
        _ = is_query
        return self._vec(text)

    def embed_batch(
        self, texts: list[str], is_query: bool = False, batch_size: int = 32
    ) -> list[list[float]]:
        _ = (is_query, batch_size)
        return [self._vec(t) for t in texts]


class _CountingLLMSPIClient(LocalGemmaClient):
    """Counting LocalGemmaClient subclass supporting `.complete()` without `temperature`."""

    def __init__(self, verbatim_quote: str) -> None:
        super().__init__(offline_mode=False, use_live_mlx=False)
        self._quote = verbatim_quote
        self.complete_calls: list[dict[str, Any]] = []

    def is_online(self) -> bool:
        return True

    def complete(
        self,
        prompt: str,
        domain_id: str | None = None,
        system_instruction: str | None = None,
        max_tokens: int = 1024,
        *,
        principal: PrincipalContext | None = None,
        priority: Any = None,
    ) -> str:
        _ = (domain_id, principal, priority)
        self.complete_calls.append(
            {
                "prompt_len": len(prompt),
                "system_len": len(system_instruction or ""),
                "max_tokens": max_tokens,
            }
        )
        # Support both XML whole-doc synthesis and JSON brief prompts cleanly.
        if "<evidence>" in (system_instruction or "") or "<D1>" in prompt or "[D1]" in prompt:
            return (
                f"<evidence>- [D1] {self._quote}</evidence>\n"
                "<answer>Observed verified policy and implementation [D1].</answer>\n"
                "<cited>D1</cited>\n"
                "<abstained>false</abstained>"
            )
        return json.dumps(
            {
                "brief_title": "Gateway Rate Limit Timeout Brief",
                "domain_id": domain_id or "default",
                "executive_summary": f"Verified documentation: {self._quote}",
                "core_findings_and_rules": [self._quote],
                "domain_constraints_and_caveats": [],
                "known_risks_and_failure_modes": [],
            }
        )


def _pg_settings() -> ScoutSettings:
    default_app = "postgresql://scout_app_user:scout_local_dev_pw@127.0.0.1:54329/context_scout"
    default_admin = "postgresql://postgres:postgres_local_admin_pw@127.0.0.1:54329/context_scout"
    return ScoutSettings(
        db_app_url=os.environ.get("SCOUT_DB_APP_URL", "").strip() or default_app,
        db_admin_url=os.environ.get("SCOUT_DB_ADMIN_URL", "").strip() or default_admin,
        storage_backend="postgres",
        allow_insecure_dev_secret=True,
    )


def _cleanup_tenant_domains(
    settings: ScoutSettings,
    tenant_id: uuid.UUID,
    domain_ids: list[str],
) -> None:
    mgr = RLSConnectionManager(settings.db_app_url, use_pool=False, pool_role=PoolRole.INGESTION)
    cleaner = PrincipalContext(
        user_id="test:cleanup",
        role=RoleType.COMPLIANCE_OFFICER,
        allowed_scopes=[
            "system:connector_ingest",
            "public_eng",
            "public_docs",
            "public",
        ],
        tenant_id=tenant_id,
    )
    try:
        with mgr.scoped_transaction(cleaner, enable_hnsw_iterative_scan=False) as conn:
            for dom_id in domain_ids:
                conn.execute("DELETE FROM ast_edges WHERE domain_id = %s;", (dom_id,))
                conn.execute("DELETE FROM ast_symbols WHERE domain_id = %s;", (dom_id,))
                conn.execute("DELETE FROM code_files WHERE domain_id = %s;", (dom_id,))
                conn.execute("DELETE FROM whole_documents WHERE domain_id = %s;", (dom_id,))
                conn.execute("DELETE FROM doc_chunks WHERE domain_id = %s;", (dom_id,))
                conn.execute("DELETE FROM domain_sync_manifests WHERE domain_id = %s;", (dom_id,))
                conn.execute("DELETE FROM domain_packs WHERE domain_id = %s;", (dom_id,))
    finally:
        mgr.close()


def _seed_domain_manifest(
    conn: Any,
    pg_repo: PostgresRLSRepository,
    *,
    domain_id: str,
    scopes: list[str],
    primary_truth_source: Literal["code", "document"],
    modalities: list[Literal["code", "document", "issues"]],
) -> None:
    pg_repo.upsert_domain_pack(
        conn,
        DomainPackManifest(
            domain_id=domain_id,
            display_name=domain_id.replace("_", " ").title(),
            base_model_id="google/gemma-4-26B-A4B-it",
            lora_adapter_id=f"gemma4_26b_{domain_id}",
            lora_adapter_path=f"domains/{domain_id}/adapters/gemma4_26b_{domain_id}",
            lora_enabled=False,
            embedding_model_id="Qwen/Qwen3-Embedding-0.6B",
            embedding_dimensions=768,
            default_scopes=scopes,
            modalities=modalities,
            authority_rules=AuthorityRules(primary_truth_source=primary_truth_source),
            mcp_read_tools_allowed=[
                "code_repo_mcp:search_code_trigram",
                "code_repo_mcp:lookup_ast_symbol",
                "code_repo_mcp:slice_file_lines",
                "doc_corpus_mcp:search_hybrid_rrf",
                "doc_corpus_mcp:verify_citation_quote",
                "doc_corpus_mcp:get_document_section",
            ],
            output_contract="ImplementationContextPack",
            description=f"Test domain {domain_id}",
        ),
    )


def _insert_whole_doc(
    conn: Any,
    *,
    tenant_id: uuid.UUID,
    domain_id: str,
    doc_id: str,
    title: str,
    content: str,
    scopes: list[str],
    source_type: str = "confluence",
) -> None:
    sha = hashlib.sha256(content.encode("utf-8")).hexdigest()
    conn.execute(
        """
        INSERT INTO whole_documents (
            tenant_id, domain_id, doc_id, source_type, doc_title, date_hint,
            content, merged_row_count, content_sha256, doc_len_tokens, allowed_scopes
        ) VALUES (%s, %s, %s, %s, %s, %s, %s, 1, %s, %s, %s);
        """,
        (
            tenant_id,
            domain_id,
            doc_id,
            source_type,
            title,
            "2026-06-01",
            content,
            sha,
            len(content.split()),
            scopes,
        ),
    )


# =============================================================================
# 1. Post-Retrieval Evidence Router (Unified Mixed, Code-Only, Whole-Doc-Only, $0)
# =============================================================================


@pytest.mark.postgres
def test_evidence_router_mixed_code_only_doc_only_and_zero_spend_abstention(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Routes post-retrieval on CALIBRATED_RELEVANCE_FLOOR without pre-retrieval forks."""
    settings = _pg_settings()
    det_emb = _DeterministicTestEmbedder()
    monkeypatch.setenv("SCOUT_STORAGE_BACKEND", "postgres")
    monkeypatch.setenv("SCOUT_DB_APP_URL", settings.db_app_url)
    monkeypatch.setattr(
        "context_scout.whole_doc.live_service.get_embedding_provider",
        lambda **_kw: det_emb,
    )
    monkeypatch.setattr(
        "context_scout.retrieval.embedder.get_embedding_provider",
        lambda **_kw: det_emb,
    )
    monkeypatch.setattr(
        "context_scout.agents.preflight_pkg.constants_and_state._embed_query_for_hybrid_rrf",
        det_emb.embed_text,
    )
    monkeypatch.setattr(
        "context_scout.agents.preflight_gate._embed_query_for_hybrid_rrf",
        det_emb.embed_text,
    )
    monkeypatch.setattr(
        "context_scout.agents.preflight_pkg.bound_graph_repo._embed_query_for_hybrid_rrf",
        det_emb.embed_text,
    )

    tenant_id = uuid.uuid4()
    sfx = uuid.uuid4().hex[:8]
    mixed_dom = f"mix_dom_{sfx}"
    code_only_dom = f"code_dom_{sfx}"
    doc_only_dom = f"doc_dom_{sfx}"
    scopes = ["public_eng", "public_docs"]
    doc_quote = "The gateway rate_limit timeout is 60 seconds in production."
    code_src = (
        "def resolve_gateway_rate_limit_timeout() -> int:\n"
        '    """Gateway rate_limit timeout = 30 seconds."""\n'
        "    timeout = 30\n"
        "    return timeout\n"
    )

    ing_principal = PrincipalContext(
        user_id="test_router_seeder",
        role=RoleType.COMPLIANCE_OFFICER,
        allowed_scopes=[*scopes, "system:connector_ingest"],
        tenant_id=tenant_id,
    )
    query_principal = PrincipalContext(
        user_id="test_router_eng",
        role=RoleType.ENGINEER,
        allowed_scopes=scopes,
        tenant_id=tenant_id,
    )
    ing_mgr = RLSConnectionManager(
        settings.db_app_url, use_pool=False, pool_role=PoolRole.INGESTION
    )
    pg_repo = PostgresRLSRepository()

    try:
        with ing_mgr.scoped_transaction(ing_principal, enable_hnsw_iterative_scan=False) as conn:
            # 1) Mixed domain (code + whole_documents with conflicting timeout 30s vs 60s)
            _seed_domain_manifest(
                conn,
                pg_repo,
                domain_id=mixed_dom,
                scopes=scopes,
                primary_truth_source="code",
                modalities=["code", "document"],
            )
            fid_mix = uuid.uuid4()
            pg_repo.insert_code_file(
                conn,
                CodeFileRecord(
                    file_id=fid_mix,
                    tenant_id=tenant_id,
                    domain_id=mixed_dom,
                    repo_name="gateway-service",
                    file_path="src/gateway/rate_limit_timeout.py",
                    git_commit_sha="a" * 40,
                    git_blob_sha=hashlib.sha1(code_src.encode("utf-8")).hexdigest(),
                    language="python",
                    allowed_scopes=scopes,
                    raw_content=code_src,
                    line_count=len(code_src.splitlines()),
                ),
            )
            pg_repo.insert_ast_symbol(
                conn,
                ASTSymbolRecord(
                    symbol_id=uuid.uuid4(),
                    tenant_id=tenant_id,
                    file_id=fid_mix,
                    domain_id=mixed_dom,
                    qualified_name="resolve_gateway_rate_limit_timeout",
                    symbol_kind="function",
                    start_line=1,
                    end_line=4,
                    signature_skeleton="def resolve_gateway_rate_limit_timeout() -> int:",
                    contextual_summary=(
                        "Gateway rate_limit timeout configuration in "
                        "src/gateway/rate_limit_timeout.py"
                    ),
                    allowed_scopes=scopes,
                    embedding=det_emb.embed_text(
                        "gateway rate_limit timeout resolve_gateway_rate_limit_timeout"
                    ),
                ),
            )
            _insert_whole_doc(
                conn,
                tenant_id=tenant_id,
                domain_id=mixed_dom,
                doc_id="adr_rate_limit_timeout",
                title="Gateway Rate Limit ADR",
                content=f"# Gateway Rate Limit\n\n{doc_quote}\n",
                scopes=scopes,
                source_type="internal_adr",
            )
            pg_repo.insert_doc_chunk(
                conn,
                DocChunkRecord(
                    chunk_id=uuid.uuid4(),
                    tenant_id=tenant_id,
                    domain_id=mixed_dom,
                    doc_id="adr_rate_limit_timeout",
                    doc_title="Gateway Rate Limit ADR",
                    source_uri=f"doc://{mixed_dom}/adr_rate_limit_timeout",
                    market_scope=DocumentScope.ENTERPRISE_DOC,
                    authority_weight=1.0,
                    section_heading="Timeout",
                    contextual_header="Gateway Rate Limit ADR",
                    verbatim_content=doc_quote,
                    published_date=None,
                    metadata_json={},
                    allowed_scopes=scopes,
                    embedding=det_emb.embed_text(doc_quote),
                    embedding_space_id="qwen3-embedding-0.6b-768",
                    source_type="internal_adr",
                ),
            )

            # 2) Code-only domain
            _seed_domain_manifest(
                conn,
                pg_repo,
                domain_id=code_only_dom,
                scopes=scopes,
                primary_truth_source="code",
                modalities=["code"],
            )
            fid_code = uuid.uuid4()
            pg_repo.insert_code_file(
                conn,
                CodeFileRecord(
                    file_id=fid_code,
                    tenant_id=tenant_id,
                    domain_id=code_only_dom,
                    repo_name="gateway-service",
                    file_path="src/gateway/rate_limit_timeout.py",
                    git_commit_sha="b" * 40,
                    git_blob_sha=hashlib.sha1(code_src.encode("utf-8")).hexdigest(),
                    language="python",
                    allowed_scopes=scopes,
                    raw_content=code_src,
                    line_count=len(code_src.splitlines()),
                ),
            )
            pg_repo.insert_ast_symbol(
                conn,
                ASTSymbolRecord(
                    symbol_id=uuid.uuid4(),
                    tenant_id=tenant_id,
                    file_id=fid_code,
                    domain_id=code_only_dom,
                    qualified_name="resolve_gateway_rate_limit_timeout",
                    symbol_kind="function",
                    start_line=1,
                    end_line=4,
                    signature_skeleton="def resolve_gateway_rate_limit_timeout() -> int:",
                    contextual_summary="Gateway rate_limit timeout configuration",
                    allowed_scopes=scopes,
                    embedding=det_emb.embed_text(
                        "gateway rate_limit timeout resolve_gateway_rate_limit_timeout"
                    ),
                ),
            )

            # 3) Whole-doc-only domain
            _seed_domain_manifest(
                conn,
                pg_repo,
                domain_id=doc_only_dom,
                scopes=scopes,
                primary_truth_source="document",
                modalities=["document"],
            )
            _insert_whole_doc(
                conn,
                tenant_id=tenant_id,
                domain_id=doc_only_dom,
                doc_id="adr_rate_limit_timeout",
                title="Gateway Rate Limit ADR",
                content=f"# Gateway Rate Limit\n\n{doc_quote}\n",
                scopes=scopes,
                source_type="internal_adr",
            )
        ing_mgr.close()

        query_mgr = RLSConnectionManager(
            settings.db_app_url, use_pool=False, pool_role=PoolRole.QUERY
        )
        adapter = PostgresScoutGraphAdapter(query_mgr, settings)
        llm_stub = _CountingLLMSPIClient(doc_quote)
        reg = DomainRegistry(Path("domains"), connection_manager=query_mgr)
        reg.load_all(principal=query_principal)

        app = create_app()
        app.dependency_overrides[get_repository] = lambda: adapter
        app.dependency_overrides[get_principal_context] = lambda: query_principal
        app.dependency_overrides[get_local_gemma_client] = lambda: llm_stub
        app.dependency_overrides[get_domain_registry] = lambda: reg

        try:
            with TestClient(app) as client:
                # Case A: Mixed code+doc above floor -> 1 unified pass (slice+doc://+conflict)
                llm_stub.complete_calls.clear()
                mixed_resp = client.post(
                    "/api/v1/scout/query",
                    json={
                        "query": "What is the gateway rate_limit timeout?",
                        "domain_id": mixed_dom,
                    },
                )
                assert mixed_resp.status_code == 200, mixed_resp.text
                mixed_body = mixed_resp.json()
                assert mixed_body["passed"] is True
                mixed_pack = mixed_body["context_pack"]
                assert mixed_pack["code_slices"], "Mixed evidence must include VerbatimCodeSlice"
                assert any(
                    c["source_uri"].startswith("doc://")
                    for c in mixed_pack["supporting_doc_citations"]
                ), "Mixed evidence must include doc:// citations"
                assert mixed_pack["doc_vs_code_conflicts_detected"], (
                    "Mixed evidence with 30s code vs 60s ADR must surface ConflictDetector warnings"
                )
                assert len(llm_stub.complete_calls) <= 1

                # Case B: Code-only evidence -> routes to code
                code_resp = client.post(
                    "/api/v1/scout/query",
                    json={
                        "query": "What is the gateway rate_limit timeout?",
                        "domain_id": code_only_dom,
                    },
                )
                assert code_resp.status_code == 200
                code_body = code_resp.json()
                assert code_body["passed"] is True
                assert code_body["context_pack"]["code_slices"]
                assert code_body["context_pack"]["supporting_doc_citations"] == []

                # Case C: Whole-doc-only evidence -> routes to whole-doc
                doc_resp = client.post(
                    "/api/v1/scout/query",
                    json={
                        "query": "What is the gateway rate_limit timeout?",
                        "domain_id": doc_only_dom,
                    },
                )
                assert doc_resp.status_code == 200
                doc_body = doc_resp.json()
                assert doc_body["passed"] is True
                assert doc_body["context_pack"]["code_slices"] == []
                assert any(
                    c["source_uri"].startswith("doc://")
                    for c in doc_body["context_pack"]["supporting_doc_citations"]
                )

                # Case D: Neither passes floor -> $0 abstention
                miss_resp = client.post(
                    "/api/v1/scout/query",
                    json={
                        "query": "xyzzynonexistentquantumwidget",
                        "domain_id": mixed_dom,
                    },
                )
                assert miss_resp.status_code == 200
                miss_body = miss_resp.json()
                assert miss_body["passed"] is False
                assert miss_body["diagnostic"]["is_abstention"] is True
                assert miss_body["diagnostic"]["paid_tokens_spent"] == 0
        finally:
            query_mgr.close()
    finally:
        _cleanup_tenant_domains(settings, tenant_id, [mixed_dom, code_only_dom, doc_only_dom])


# =============================================================================
# 2. federated_all Single-Pass Across N >= 3 Domains (<= 1 LLM Synthesis Call)
# =============================================================================


@pytest.mark.postgres
def test_federated_all_pools_three_domains_with_at_most_one_llm_synthesis_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """federated_all across N >= 3 domains pools evidence and makes <= 1 synthesis call."""
    settings = _pg_settings()
    det_emb = _DeterministicTestEmbedder()
    monkeypatch.setenv("SCOUT_STORAGE_BACKEND", "postgres")
    monkeypatch.setenv("SCOUT_DB_APP_URL", settings.db_app_url)
    monkeypatch.setattr(
        "context_scout.whole_doc.live_service.get_embedding_provider",
        lambda **_kw: det_emb,
    )

    tenant_id = uuid.uuid4()
    sfx = uuid.uuid4().hex[:8]
    domains = [f"fed_dom_{i}_{sfx}" for i in range(1, 4)]
    scopes = ["public_docs"]
    shared_quote = "Federated rotation policy requires 24 hour KMS key rollover."

    ing_principal = PrincipalContext(
        user_id="test_fed_seeder",
        role=RoleType.COMPLIANCE_OFFICER,
        allowed_scopes=[*scopes, "system:connector_ingest"],
        tenant_id=tenant_id,
    )
    query_principal = PrincipalContext(
        user_id="test_fed_user",
        role=RoleType.DOMAIN_RESEARCHER,
        allowed_scopes=scopes,
        tenant_id=tenant_id,
    )
    ing_mgr = RLSConnectionManager(
        settings.db_app_url, use_pool=False, pool_role=PoolRole.INGESTION
    )
    pg_repo = PostgresRLSRepository()

    try:
        with ing_mgr.scoped_transaction(ing_principal, enable_hnsw_iterative_scan=False) as conn:
            for idx, dom_id in enumerate(domains, start=1):
                _seed_domain_manifest(
                    conn,
                    pg_repo,
                    domain_id=dom_id,
                    scopes=scopes,
                    primary_truth_source="document",
                    modalities=["document"],
                )
                _insert_whole_doc(
                    conn,
                    tenant_id=tenant_id,
                    domain_id=dom_id,
                    doc_id=f"rotation_doc_{idx}",
                    title=f"Rotation Policy Domain {idx}",
                    content=f"# Key Rotation {idx}\n\n{shared_quote}\n",
                    scopes=scopes,
                )
        ing_mgr.close()

        query_mgr = RLSConnectionManager(
            settings.db_app_url, use_pool=False, pool_role=PoolRole.QUERY
        )
        adapter = PostgresScoutGraphAdapter(query_mgr, settings)
        llm_stub = _CountingLLMSPIClient(shared_quote)
        reg = DomainRegistry(Path("domains"), connection_manager=query_mgr)
        reg.load_all(principal=query_principal)

        app = create_app()
        app.dependency_overrides[get_repository] = lambda: adapter
        app.dependency_overrides[get_principal_context] = lambda: query_principal
        app.dependency_overrides[get_local_gemma_client] = lambda: llm_stub
        app.dependency_overrides[get_domain_registry] = lambda: reg

        try:
            with TestClient(app) as client:
                resp = client.post(
                    "/api/v1/scout/query",
                    json={
                        "query": "What is the federated rotation policy for KMS keys?",
                        "domain_id": "federated_all",
                    },
                )
                assert resp.status_code == 200, resp.text
                body = resp.json()
                assert body["passed"] is True
                assert len(llm_stub.complete_calls) <= 1, (
                    f"Expected <= 1 pooled synthesis call across {len(domains)} domains, "
                    f"got {len(llm_stub.complete_calls)}"
                )
        finally:
            query_mgr.close()
    finally:
        _cleanup_tenant_domains(settings, tenant_id, domains)


# =============================================================================
# 3. LLMBackendSPI & MLX / BM25s Cache Parity
# =============================================================================


def test_resolve_whole_doc_llm_backend_accepts_non_offline_llm_spi() -> None:
    """Non-offline LLMBackendSPI (`complete`) is accepted by whole-doc resolver."""
    resolve_fn = (
        evidence_router.resolve_whole_doc_llm_backend
        if hasattr(evidence_router, "resolve_whole_doc_llm_backend")
        else evidence_router._resolve_whole_doc_llm_backend
    )

    class _CompleteOnlySPI:
        offline_mode = False
        model_id = "mlx-community/gemma-4-26b-a4b-it-4bit"

        def is_online(self) -> bool:
            return True

        def complete(
            self,
            prompt: str,
            domain_id: str | None = None,
            system_instruction: str | None = None,
            max_tokens: int = 1024,
        ) -> str:
            _ = (prompt, domain_id, system_instruction, max_tokens)
            return "<answer>ok</answer>"

    spi = _CompleteOnlySPI()
    resolved = resolve_fn(spi)
    assert resolved is not None
    assert resolved.is_online() is True
    assert resolved.complete("hello") == "<answer>ok</answer>"

    live_mlx_client = LocalGemmaClient(use_live_mlx=True, offline_mode=False)
    assert resolve_fn(live_mlx_client) is not None

    offline_client = LocalGemmaClient(offline_mode=True)
    assert resolve_fn(offline_client) is None


def test_openai_compatible_llm_backend_is_online_sends_bearer_header(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """OpenAICompatibleLLMBackend.is_online() forwards Authorization: Bearer <api_key>."""
    captured: list[dict[str, Any]] = []

    def _fake_get(url: str, **kwargs: Any) -> httpx.Response:
        captured.append({"url": url, "headers": dict(kwargs.get("headers") or {})})
        return httpx.Response(200, json={"data": []})

    monkeypatch.setattr("context_scout.whole_doc.verify.httpx.get", _fake_get)
    backend = OpenAICompatibleLLMBackend(
        base_url="http://127.0.0.1:8000",
        model_id="Qwen/Qwen3-32B",
        api_key="tok-verify-secret-123",
    )
    assert backend.is_online() is True
    assert captured
    assert captured[0]["headers"].get("Authorization") == "Bearer tok-verify-secret-123"


def test_llm_spi_complete_without_temperature_kwarg_does_not_raise_type_error() -> None:
    """LocalGemmaClient.complete & OpenWeightsVLLMBackend.complete work without TypeError."""
    quote = "PostgreSQL 17 enforces FORCE ROW LEVEL SECURITY."
    expected_json = json.dumps({"relevant": True, "confidence": 0.95, "quote": quote})

    # 1. LocalGemmaClient (no `temperature` parameter in .complete())
    gemma_client = LocalGemmaClient(
        offline_mode=False,
        completion_fixture=lambda **_kw: expected_json,
    )
    verifier_gemma = PointwiseB3Verifier(llm=gemma_client)  # type: ignore[arg-type]
    rec_gemma = verifier_gemma.verify_one(
        "How is RLS enforced?",
        "doc_1",
        "confluence",
        "Security",
        quote,
    )
    assert rec_gemma.error is None, f"Unexpected error: {rec_gemma.error}"
    assert rec_gemma.b3_relevant is True
    assert rec_gemma.b3_quote_grounded is True

    # 2. OpenWeightsVLLMExecutor (no `temperature` parameter in .complete())
    vllm_http = httpx.Client(
        transport=httpx.MockTransport(
            lambda _req: httpx.Response(
                200,
                json={"choices": [{"message": {"content": expected_json}}]},
            )
        )
    )
    vllm_backend = OpenWeightsVLLMExecutor(
        model_id="Qwen/Qwen3-32B",
        endpoint_url="http://127.0.0.1:8000/v1",
        http_client=vllm_http,
        auto_discover_max_len=False,
    )
    verifier_vllm = PointwiseB3Verifier(llm=vllm_backend)  # type: ignore[arg-type]
    rec_vllm = verifier_vllm.verify_one(
        "How is RLS enforced?",
        "doc_1",
        "confluence",
        "Security",
        quote,
    )
    assert rec_vllm.error is None, f"Unexpected error: {rec_vllm.error}"
    assert rec_vllm.b3_relevant is True


def test_mlx_llm_backend_uses_process_cache_and_gpu_lock(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """MLXLLMBackend routes through get_process_mlx_cache() and GPUMutualExclusionLock."""
    cache_calls: list[str] = []
    lock_events: list[str] = []

    class _FakeTokenizer:
        def apply_chat_template(self, msgs: list[dict[str, str]], **_kw: Any) -> str:
            return msgs[-1]["content"]

    class _FakeCache:
        def get_or_load(self, model_id: str, **_kw: Any) -> tuple[object, _FakeTokenizer]:
            cache_calls.append(model_id)
            return object(), _FakeTokenizer()

    class _FakeGPUModalLock:
        def __init__(self, *_args: Any, **_kwargs: Any) -> None:
            pass

        def __enter__(self) -> _FakeGPUModalLock:
            lock_events.append("enter")
            return self

        def __exit__(self, *_args: Any) -> None:
            lock_events.append("exit")

    def _forbid_raw_load(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("Raw mlx_lm.load() must NOT be called directly by MLXLLMBackend")

    fake_mlx_lm = types.ModuleType("mlx_lm")
    fake_mlx_lm.load = _forbid_raw_load  # type: ignore[attr-defined]
    fake_mlx_lm.generate = lambda *_a, **_kw: "mlx-ok"  # type: ignore[attr-defined]
    fake_sample_utils = types.ModuleType("mlx_lm.sample_utils")
    fake_sample_utils.make_sampler = lambda **_kw: object()  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "mlx_lm", fake_mlx_lm)
    monkeypatch.setitem(sys.modules, "mlx_lm.sample_utils", fake_sample_utils)
    monkeypatch.setattr(
        "context_scout.agents.mlx_process_cache.get_process_mlx_cache",
        lambda: _FakeCache(),
    )
    monkeypatch.setattr(
        "context_scout.retrieval.rerank_utils.GPUMutualExclusionLock",
        _FakeGPUModalLock,
    )
    from context_scout.whole_doc import verify as verify_mod

    if hasattr(verify_mod, "get_process_mlx_cache"):
        monkeypatch.setattr(verify_mod, "get_process_mlx_cache", lambda: _FakeCache())
    if hasattr(verify_mod, "GPUMutualExclusionLock"):
        monkeypatch.setattr(verify_mod, "GPUMutualExclusionLock", _FakeGPUModalLock)

    backend = MLXLLMBackend(model_id="mlx-community/gemma-4-26b-a4b-it-4bit")
    out = backend.complete("Say ok", system_instruction="System", max_tokens=16, temperature=0.0)
    assert out == "mlx-ok"
    assert cache_calls == ["mlx-community/gemma-4-26b-a4b-it-4bit"]
    assert "enter" in lock_events and "exit" in lock_events


def test_bm25s_lexical_channel_process_cache_hits_and_invalidates_on_mtime(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """BM25sLexicalChannel caches by (index_dir, mtime_ns) and invalidates when mtime_ns changes."""
    idx_dir = tmp_path / "whole_doc_bm25s"
    idx_dir.mkdir()
    doc_ids_file = idx_dir / "doc_ids.json"
    doc_ids_file.write_text(json.dumps(["d1", "d2"]), encoding="utf-8")

    load_calls: list[str] = []

    class _FakeBM25Index:
        def retrieve(self, _tokens: Any, *, k: int, show_progress: bool = False) -> Any:
            _ = (k, show_progress)
            return [[0]], [[1.0]]

    class _FakeBM25Cls:
        @staticmethod
        def load(path: str, **_kw: Any) -> _FakeBM25Index:
            load_calls.append(path)
            return _FakeBM25Index()

    fake_bm25s = types.ModuleType("bm25s")
    fake_bm25s.BM25 = _FakeBM25Cls  # type: ignore[attr-defined]
    fake_bm25s.tokenize = lambda texts, **_kw: texts  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "bm25s", fake_bm25s)

    ch1 = BM25sLexicalChannel(index_dir=idx_dir, use_stemming=False, require_acl_filter=True)
    res1 = ch1.search(
        "policy",
        tenant_id=str(uuid.uuid4()),
        principal_scopes=["public"],
        allowed_doc_ids={"d1", "d2"},
    )
    assert res1 == ["d1"]
    assert len(load_calls) == 1

    # Second distinct channel instance on unchanged index_dir + mtime_ns MUST hit process cache
    ch2 = BM25sLexicalChannel(index_dir=idx_dir, use_stemming=False, require_acl_filter=True)
    res2 = ch2.search(
        "policy",
        tenant_id=str(uuid.uuid4()),
        principal_scopes=["public"],
        allowed_doc_ids={"d1", "d2"},
    )
    assert res2 == ["d1"]
    assert len(load_calls) == 1

    # Mutate index file and advance mtime_ns strictly -> MUST invalidate cache and reload
    old_mtime_ns = doc_ids_file.stat().st_mtime_ns
    doc_ids_file.write_text(json.dumps(["d_reloaded", "d2"]), encoding="utf-8")
    os.utime(doc_ids_file, ns=(old_mtime_ns + 2_000_000, old_mtime_ns + 2_000_000))

    ch3 = BM25sLexicalChannel(index_dir=idx_dir, use_stemming=False, require_acl_filter=True)
    res3 = ch3.search(
        "policy",
        tenant_id=str(uuid.uuid4()),
        principal_scopes=["public"],
        allowed_doc_ids={"d_reloaded"},
    )
    assert res3 == ["d_reloaded"]
    assert len(load_calls) == 2


# =============================================================================
# 4. Gate 2 Reviewer Regression Tests (QuoteVerificationError & Multi-Domain Check 4/5)
# =============================================================================


@pytest.mark.postgres
def test_evidence_router_skips_non_alphanumeric_quote_without_unhandled_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Non-alphanumeric/empty quote candidate ('- [D1] ---') never raises QuoteVerificationError."""
    settings = _pg_settings()
    det_emb = _DeterministicTestEmbedder()
    monkeypatch.setenv("SCOUT_STORAGE_BACKEND", "postgres")
    monkeypatch.setenv("SCOUT_DB_APP_URL", settings.db_app_url)
    monkeypatch.setattr(
        "context_scout.whole_doc.live_service.get_embedding_provider",
        lambda **_kw: det_emb,
    )

    tenant_id = uuid.uuid4()
    domain_id = f"quote_guard_{uuid.uuid4().hex[:8]}"
    scopes = ["public_docs"]
    doc_quote = "Gateway rate_limit rotation requires strict audit logging."

    class _QuoteEdgeLLM(LocalGemmaClient):
        def __init__(self, evidence_block: str) -> None:
            super().__init__(offline_mode=False, use_live_mlx=False)
            self._evidence_block = evidence_block

        def is_online(self) -> bool:
            return True

        def complete(
            self,
            prompt: str,
            domain_id: str | None = None,
            system_instruction: str | None = None,
            max_tokens: int = 1024,
            *,
            principal: PrincipalContext | None = None,
            priority: Any = None,
        ) -> str:
            _ = (prompt, domain_id, system_instruction, max_tokens, principal, priority)
            return (
                f"<evidence>{self._evidence_block}</evidence>\n"
                "<answer>Rate limit rotation policy [D1].</answer>\n"
                "<cited>D1</cited>\n"
                "<abstained>false</abstained>"
            )

    ing_principal = PrincipalContext(
        user_id="test_quote_guard_seeder",
        role=RoleType.COMPLIANCE_OFFICER,
        allowed_scopes=[*scopes, "system:connector_ingest"],
        tenant_id=tenant_id,
    )
    query_principal = PrincipalContext(
        user_id="test_quote_guard_user",
        role=RoleType.DOMAIN_RESEARCHER,
        allowed_scopes=scopes,
        tenant_id=tenant_id,
    )
    ing_mgr = RLSConnectionManager(
        settings.db_app_url, use_pool=False, pool_role=PoolRole.INGESTION
    )
    pg_repo = PostgresRLSRepository()

    try:
        with ing_mgr.scoped_transaction(ing_principal, enable_hnsw_iterative_scan=False) as conn:
            _seed_domain_manifest(
                conn,
                pg_repo,
                domain_id=domain_id,
                scopes=scopes,
                primary_truth_source="document",
                modalities=["document"],
            )
            _insert_whole_doc(
                conn,
                tenant_id=tenant_id,
                domain_id=domain_id,
                doc_id="adr_quote_guard",
                title="Quote Guard ADR",
                content=f"# Quote Guard\n\n{doc_quote}\n",
                scopes=scopes,
            )
        ing_mgr.close()

        query_mgr = RLSConnectionManager(
            settings.db_app_url, use_pool=False, pool_role=PoolRole.QUERY
        )
        adapter = PostgresScoutGraphAdapter(query_mgr, settings)
        reg = DomainRegistry(Path("domains"), connection_manager=query_mgr)
        reg.load_all(principal=query_principal)

        app = create_app()
        app.dependency_overrides[get_repository] = lambda: adapter
        app.dependency_overrides[get_principal_context] = lambda: query_principal
        app.dependency_overrides[get_domain_registry] = lambda: reg

        try:
            with TestClient(app) as client:

                def _make_quote_llm(ev: str) -> Any:
                    return lambda: _QuoteEdgeLLM(ev)

                # 1. Non-alphanumeric/empty quotes fail closed cleanly at $0 (no HTTP 400/500)
                for bad_ev in ("- [D1] ---", "- [D1] ***"):
                    app.dependency_overrides[get_local_gemma_client] = _make_quote_llm(bad_ev)
                    r1 = client.post(
                        "/api/v1/scout/query",
                        json={"query": "gateway rate_limit rotation", "domain_id": domain_id},
                    )
                    assert r1.status_code == 200, r1.text
                    b1 = r1.json()
                    assert b1["passed"] is False
                    assert b1["diagnostic"]["is_abstention"] is True
                    assert b1["diagnostic"]["paid_tokens_spent"] == 0

                # 2. Bad lines before valid quote -> skip cleanly and verify line 3
                app.dependency_overrides[get_local_gemma_client] = _make_quote_llm(
                    f"- [D1] ---\n- [D1] ***\n- [D1] {doc_quote}"
                )
                r2 = client.post(
                    "/api/v1/scout/query",
                    json={"query": "gateway rate_limit rotation", "domain_id": domain_id},
                )
                assert r2.status_code == 200, r2.text
                b2 = r2.json()
                assert b2["passed"] is True
                assert b2["citations"]
                assert b2["citations"][0]["verbatim_quote"] == doc_quote
        finally:
            query_mgr.close()
    finally:
        _cleanup_tenant_domains(settings, tenant_id, [domain_id])


@pytest.mark.postgres
def test_federated_all_multi_domain_code_slices_preserve_both_domains_past_preflight(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """federated_all across >=2 code domains passes Check 4/5 without excising 2nd domain."""
    settings = _pg_settings()
    det_emb = _DeterministicTestEmbedder()
    monkeypatch.setenv("SCOUT_STORAGE_BACKEND", "postgres")
    monkeypatch.setenv("SCOUT_DB_APP_URL", settings.db_app_url)
    monkeypatch.setattr(
        "context_scout.whole_doc.live_service.get_embedding_provider",
        lambda **_kw: det_emb,
    )
    monkeypatch.setattr(
        "context_scout.retrieval.embedder.get_embedding_provider",
        lambda **_kw: det_emb,
    )
    monkeypatch.setattr(
        "context_scout.agents.preflight_pkg.constants_and_state._embed_query_for_hybrid_rrf",
        det_emb.embed_text,
    )
    monkeypatch.setattr(
        "context_scout.agents.preflight_gate._embed_query_for_hybrid_rrf",
        det_emb.embed_text,
    )
    monkeypatch.setattr(
        "context_scout.agents.preflight_pkg.bound_graph_repo._embed_query_for_hybrid_rrf",
        det_emb.embed_text,
    )

    tenant_id = uuid.uuid4()
    sfx = uuid.uuid4().hex[:8]
    code_dom_a = f"fed_code_a_{sfx}"
    code_dom_b = f"fed_code_b_{sfx}"
    doc_dom = f"fed_doc_c_{sfx}"
    scopes = ["public_eng", "public_docs"]
    doc_quote = "Federated circuit_breaker timeout is 45 seconds across services."
    code_a = (
        "def alpha_circuit_breaker_timeout() -> int:\n"
        '    """Federated circuit_breaker timeout = 30 seconds."""\n'
        "    timeout = 30\n"
        "    return timeout\n"
    )
    code_b = (
        "def beta_circuit_breaker_timeout() -> int:\n"
        '    """Federated circuit_breaker timeout = 45 seconds."""\n'
        "    timeout = 45\n"
        "    return timeout\n"
    )

    ing_principal = PrincipalContext(
        user_id="test_fed2_seeder",
        role=RoleType.COMPLIANCE_OFFICER,
        allowed_scopes=[*scopes, "system:connector_ingest"],
        tenant_id=tenant_id,
    )
    query_principal = PrincipalContext(
        user_id="test_fed2_eng",
        role=RoleType.ENGINEER,
        allowed_scopes=scopes,
        tenant_id=tenant_id,
    )
    ing_mgr = RLSConnectionManager(
        settings.db_app_url, use_pool=False, pool_role=PoolRole.INGESTION
    )
    pg_repo = PostgresRLSRepository()

    try:
        with ing_mgr.scoped_transaction(ing_principal, enable_hnsw_iterative_scan=False) as conn:
            for dom_id, repo_name, fpath, sym_name, src in (
                (
                    code_dom_a,
                    "alpha-svc",
                    "src/alpha/circuit_breaker.py",
                    "alpha_circuit_breaker_timeout",
                    code_a,
                ),
                (
                    code_dom_b,
                    "beta-svc",
                    "src/beta/circuit_breaker.py",
                    "beta_circuit_breaker_timeout",
                    code_b,
                ),
            ):
                _seed_domain_manifest(
                    conn,
                    pg_repo,
                    domain_id=dom_id,
                    scopes=scopes,
                    primary_truth_source="code",
                    modalities=["code"],
                )
                fid = uuid.uuid4()
                pg_repo.insert_code_file(
                    conn,
                    CodeFileRecord(
                        file_id=fid,
                        tenant_id=tenant_id,
                        domain_id=dom_id,
                        repo_name=repo_name,
                        file_path=fpath,
                        git_commit_sha="c" * 40,
                        git_blob_sha=hashlib.sha1(src.encode("utf-8")).hexdigest(),
                        language="python",
                        allowed_scopes=scopes,
                        raw_content=src,
                        line_count=len(src.splitlines()),
                    ),
                )
                pg_repo.insert_ast_symbol(
                    conn,
                    ASTSymbolRecord(
                        symbol_id=uuid.uuid4(),
                        tenant_id=tenant_id,
                        file_id=fid,
                        domain_id=dom_id,
                        qualified_name=sym_name,
                        symbol_kind="function",
                        start_line=1,
                        end_line=4,
                        signature_skeleton=f"def {sym_name}() -> int:",
                        contextual_summary=f"Federated circuit_breaker timeout in {fpath}",
                        allowed_scopes=scopes,
                        embedding=det_emb.embed_text(
                            f"federated circuit_breaker timeout {sym_name}"
                        ),
                    ),
                )

            _seed_domain_manifest(
                conn,
                pg_repo,
                domain_id=doc_dom,
                scopes=scopes,
                primary_truth_source="document",
                modalities=["document"],
            )
            _insert_whole_doc(
                conn,
                tenant_id=tenant_id,
                domain_id=doc_dom,
                doc_id="adr_circuit_breaker",
                title="Circuit Breaker Timeout ADR",
                content=f"# Circuit Breaker\n\n{doc_quote}\n",
                scopes=scopes,
                source_type="internal_adr",
            )
        ing_mgr.close()

        query_mgr = RLSConnectionManager(
            settings.db_app_url, use_pool=False, pool_role=PoolRole.QUERY
        )
        adapter = PostgresScoutGraphAdapter(query_mgr, settings)
        llm_stub = _CountingLLMSPIClient(doc_quote)
        reg = DomainRegistry(Path("domains"), connection_manager=query_mgr)
        reg.load_all(principal=query_principal)

        app = create_app()
        app.dependency_overrides[get_repository] = lambda: adapter
        app.dependency_overrides[get_principal_context] = lambda: query_principal
        app.dependency_overrides[get_local_gemma_client] = lambda: llm_stub
        app.dependency_overrides[get_domain_registry] = lambda: reg

        try:
            with TestClient(app) as client:
                resp = client.post(
                    "/api/v1/scout/query",
                    json={
                        "query": "What is the federated circuit_breaker timeout?",
                        "domain_id": "federated_all",
                    },
                )
                assert resp.status_code == 200, resp.text
                body = resp.json()
                assert body["passed"] is True, body.get("diagnostic")
                pack = body["context_pack"]
                slice_paths = {sl["file_path"] for sl in pack["code_slices"]}
                assert "src/alpha/circuit_breaker.py" in slice_paths
                assert "src/beta/circuit_breaker.py" in slice_paths, (
                    f"2nd code domain slices were excised by PreFlightValidator: {slice_paths}"
                )
        finally:
            query_mgr.close()
    finally:
        _cleanup_tenant_domains(settings, tenant_id, [code_dom_a, code_dom_b, doc_dom])


@pytest.mark.postgres
def test_ecs318_stage1_rls_details_and_offline_doc_chunks_vs_no_chunks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """ECS-318: Stage 1 SSE mentions PostgreSQL 17 RLS; offline wiki uses doc_chunks if present."""
    from context_scout.agents.scout_workflow import ScoutWorkflow
    from context_scout.schemas.contracts import (
        ImplementationContextPack,
        InsufficientContextDiagnostic,
    )

    settings = _pg_settings()
    det_emb = _DeterministicTestEmbedder()
    monkeypatch.setenv("SCOUT_STORAGE_BACKEND", "postgres")
    monkeypatch.setenv("SCOUT_DB_APP_URL", settings.db_app_url)
    monkeypatch.setattr(
        "context_scout.whole_doc.live_service.get_embedding_provider",
        lambda **_kw: det_emb,
    )
    monkeypatch.setattr(
        "context_scout.retrieval.embedder.get_embedding_provider",
        lambda **_kw: det_emb,
    )
    monkeypatch.setattr(
        "context_scout.agents.preflight_pkg.constants_and_state._embed_query_for_hybrid_rrf",
        det_emb.embed_text,
    )
    monkeypatch.setattr(
        "context_scout.agents.preflight_gate._embed_query_for_hybrid_rrf",
        det_emb.embed_text,
    )
    monkeypatch.setattr(
        "context_scout.agents.preflight_pkg.bound_graph_repo._embed_query_for_hybrid_rrf",
        det_emb.embed_text,
    )

    tenant_id = uuid.uuid4()
    sfx = uuid.uuid4().hex[:8]
    chunks_dom = f"ecs318_chunks_{sfx}"
    no_chunks_dom = f"ecs318_nochunks_{sfx}"
    scopes = ["public_docs"]
    quote = "PostgreSQL 17 FORCE ROW LEVEL SECURITY isolates tenant knowledge."

    ing_principal = PrincipalContext(
        user_id="test_ecs318_seeder",
        role=RoleType.COMPLIANCE_OFFICER,
        allowed_scopes=[*scopes, "system:connector_ingest"],
        tenant_id=tenant_id,
    )
    query_principal = PrincipalContext(
        user_id="test_ecs318_user",
        role=RoleType.DOMAIN_RESEARCHER,
        allowed_scopes=scopes,
        tenant_id=tenant_id,
    )
    ing_mgr = RLSConnectionManager(
        settings.db_app_url, use_pool=False, pool_role=PoolRole.INGESTION
    )
    pg_repo = PostgresRLSRepository()

    try:
        with ing_mgr.scoped_transaction(ing_principal, enable_hnsw_iterative_scan=False) as conn:
            for dom_id in (chunks_dom, no_chunks_dom):
                _seed_domain_manifest(
                    conn,
                    pg_repo,
                    domain_id=dom_id,
                    scopes=scopes,
                    primary_truth_source="document",
                    modalities=["document"],
                )
                _insert_whole_doc(
                    conn,
                    tenant_id=tenant_id,
                    domain_id=dom_id,
                    doc_id="rls_spec",
                    title="RLS Isolation Spec",
                    content=f"# Isolation\n\n{quote}\n",
                    scopes=scopes,
                    source_type="confluence",
                )
            # Only chunks_dom has doc_chunks; no_chunks_dom has 0 doc_chunks (--no-chunks)
            pg_repo.insert_doc_chunk(
                conn,
                DocChunkRecord(
                    chunk_id=uuid.uuid4(),
                    tenant_id=tenant_id,
                    domain_id=chunks_dom,
                    doc_id="rls_spec",
                    doc_title="RLS Isolation Spec",
                    source_uri=f"doc://{chunks_dom}/rls_spec",
                    market_scope=DocumentScope.ENTERPRISE_DOC,
                    authority_weight=1.0,
                    section_heading="Isolation",
                    contextual_header="RLS Isolation Spec",
                    verbatim_content=quote,
                    published_date=None,
                    metadata_json={},
                    allowed_scopes=scopes,
                    embedding=det_emb.embed_text(quote),
                    embedding_space_id="qwen3-embedding-0.6b-768",
                    source_type="confluence",
                ),
            )
        ing_mgr.close()

        query_mgr = RLSConnectionManager(
            settings.db_app_url, use_pool=False, pool_role=PoolRole.QUERY
        )
        adapter = PostgresScoutGraphAdapter(query_mgr, settings)
        reg = DomainRegistry(Path("domains"), connection_manager=query_mgr)
        reg.load_all(principal=query_principal)
        offline_client = LocalGemmaClient(offline_mode=True)

        try:
            stage_events: list[dict[str, Any]] = []
            res_chunks, _ = evidence_router.route_evidence_query(
                repo=adapter,
                principal=query_principal,
                domain_id=chunks_dom,
                query="PostgreSQL 17 FORCE ROW LEVEL SECURITY tenant knowledge",
                trace_id="trace_ecs318_chunks",
                source_filter="wiki",
                local_client=offline_client,
                registry=reg,
                push_stage_event=stage_events.append,
                workflow_factory=lambda: ScoutWorkflow(
                    registry=reg,
                    repo=adapter,
                    local_client=offline_client,
                ),
            )
            s1_events = [
                ev
                for ev in stage_events
                if ev.get("event_type") == "stage_update" and int(ev.get("stage") or 0) == 1
            ]
            assert s1_events, "Expected Stage 1 SSE event"
            assert "PostgreSQL 17 RLS" in str(s1_events[0].get("details") or "")
            assert isinstance(res_chunks, ImplementationContextPack), (
                f"Expected ImplementationContextPack on offline doc_chunks-backed domain, "
                f"got {type(res_chunks).__name__}: {getattr(res_chunks, 'reason', '')}"
            )

            no_chunks_events: list[dict[str, Any]] = []
            res_no_chunks, _ = evidence_router.route_evidence_query(
                repo=adapter,
                principal=query_principal,
                domain_id=no_chunks_dom,
                query="PostgreSQL 17 FORCE ROW LEVEL SECURITY tenant knowledge",
                trace_id="trace_ecs318_nochunks",
                source_filter="wiki",
                local_client=offline_client,
                registry=reg,
                push_stage_event=no_chunks_events.append,
                workflow_factory=lambda: ScoutWorkflow(
                    registry=reg,
                    repo=adapter,
                    local_client=offline_client,
                ),
            )
            assert isinstance(res_no_chunks, InsufficientContextDiagnostic)
            assert res_no_chunks.is_abstention is True
            assert res_no_chunks.paid_tokens_spent == 0
        finally:
            query_mgr.close()
    finally:
        _cleanup_tenant_domains(settings, tenant_id, [chunks_dom, no_chunks_dom])
