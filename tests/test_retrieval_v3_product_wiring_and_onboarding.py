"""Regression tests for Task C2: zero-token onboarding & first-class V3 product wiring.

All PG17 tests run strictly with unique per-test `tenant_id` UUIDs against `SCOUT_DB_APP_URL`
(`NOBYPASSRLS` role `scout_app_user`). Existing benchmark data on `:54330` is never touched.
"""

from __future__ import annotations

import asyncio
import math
import os
import uuid
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from context_scout.agents.preflight_pkg.constants_and_state import (
    build_custom_doc_chunk_records,
)
from context_scout.api.dependencies import (
    get_domain_registry,
    get_local_gemma_client,
    get_principal_context,
    get_repository,
)
from context_scout.api.main import create_app
from context_scout.config import ScoutSettings
from context_scout.db.session import PoolRole, RLSConnectionManager
from context_scout.mcp_servers.common import PostgresScoutGraphAdapter
from context_scout.mcp_servers.doc_corpus_mcp import create_doc_corpus_mcp_server
from context_scout.retrieval import embedder as embedder_mod
from context_scout.retrieval_v3.channels import BM25sWholeDocChannel, PGWholeDocLexicalChannel
from context_scout.retrieval_v3.ingest import ingest_docs_to_v3
from context_scout.retrieval_v3.live_service import (
    LiveV3DocumentService,
    has_v3_documents,
    verify_v3_doc_quote,
)
from context_scout.schemas.contracts import PrincipalContext, RoleType
from context_scout.security.rbac import bind_session_principal


class _DeterministicTestEmbedder:
    """Test-only unit-norm 768d embedder avoiding remote downloads in unit/RLS tests."""

    def __init__(self, model_id: str = "Qwen/Qwen3-Embedding-0.6B", dimensions: int = 768) -> None:
        self.model_id = model_id
        self.dimensions = dimensions
        self.provider_name = "test-double"
        self.supports_matryoshka = True

    def _vec(self, text: str) -> list[float]:
        # Deterministic smooth topic projection (strictly test-only double, never used in prod).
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


class _OfflineLLMClient:
    offline_mode = True
    endpoint_url = "http://127.0.0.1:8000/v1"
    model_id = "google/gemma-4-26B-A4B-it"

    def is_online(self) -> bool:
        return False


class _StubSynthesisLLMClient:
    offline_mode = False
    endpoint_url = "http://127.0.0.1:8000/v1"
    model_id = "google/gemma-4-26B-A4B-it"

    def __init__(self, verbatim_quote: str, *, abstain: bool = False) -> None:
        self._quote = verbatim_quote
        self._abstain = abstain

    def is_online(self) -> bool:
        return True

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        _ = (system_prompt, user_prompt)
        if self._abstain:
            return (
                "<evidence></evidence>"
                "<answer>No provided record answers this question.</answer>"
                "<cited></cited>"
                "<abstained>true</abstained>"
            )
        return (
            f"<evidence>- [D1] {self._quote}</evidence>"
            "<answer>PostgreSQL 17 enforces kernel-level isolation [D1].</answer>"
            "<cited>D1</cited>"
            "<abstained>false</abstained>"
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


def _cleanup_tenant_domain(settings: ScoutSettings, tenant_id: uuid.UUID, domain_id: str) -> None:
    mgr = RLSConnectionManager(settings.db_app_url, use_pool=False, pool_role=PoolRole.INGESTION)
    cleaner = PrincipalContext(
        user_id="test:cleanup",
        role=RoleType.COMPLIANCE_OFFICER,
        allowed_scopes=["system:connector_ingest"],
        tenant_id=tenant_id,
    )
    try:
        with mgr.scoped_transaction(cleaner, enable_hnsw_iterative_scan=False) as conn:
            conn.execute("DELETE FROM doc_documents_v3 WHERE domain_id = %s;", (domain_id,))
            conn.execute("DELETE FROM doc_chunks WHERE domain_id = %s;", (domain_id,))
            conn.execute("DELETE FROM domain_sync_manifests WHERE domain_id = %s;", (domain_id,))
            conn.execute("DELETE FROM domain_packs WHERE domain_id = %s;", (domain_id,))
    finally:
        mgr.close()


def test_onboarding_embedding_fallback_without_hf_token(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("HUGGING_FACE_HUB_TOKEN", raising=False)
    monkeypatch.delenv("SCOUT_EMBEDDING_MODEL_ID", raising=False)
    monkeypatch.delenv("SCOUT_EMBEDDING_DIMENSIONS", raising=False)
    from context_scout.retrieval import onboarding_embedder as onb_mod

    monkeypatch.setattr(onb_mod, "is_model_cached_locally", lambda _m: False)
    monkeypatch.setattr(onb_mod, "has_huggingface_token", lambda: False)

    model_id, dims, space_id = embedder_mod.resolve_onboarding_embedding_model()
    assert model_id == "Qwen/Qwen3-Embedding-0.6B"
    assert dims == 768
    assert space_id == "qwen3-embedding-0.6b-768"

    # When embeddinggemma-2 is explicitly requested and cached locally, honor it at 768d.
    monkeypatch.setattr(onb_mod, "is_model_cached_locally", lambda _m: True)
    g_model, g_dims, g_space = embedder_mod.resolve_onboarding_embedding_model(
        "google/embeddinggemma-2"
    )
    assert g_model == "google/embeddinggemma-2"
    assert g_dims == 768
    assert g_space == "embeddinggemma-2-768"

    # Explicit non-default dims are honored.
    q_model, q_dims, q_space = embedder_mod.resolve_onboarding_embedding_model(
        "Qwen/Qwen3-Embedding-0.6B", 1024
    )
    assert (q_model, q_dims, q_space) == (
        "Qwen/Qwen3-Embedding-0.6B",
        1024,
        "qwen3-embedding-0.6b-1024",
    )


def test_doc_chunk_embedding_space_id_matches_embedder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_emb = _DeterministicTestEmbedder(model_id="Qwen/Qwen3-Embedding-0.6B", dimensions=768)
    monkeypatch.setattr(
        "context_scout.agents.preflight_gate._get_custom_doc_embedder",
        lambda: fake_emb,
    )
    doc_path = tmp_path / "note.md"
    content = "# Isolation\nPostgreSQL 17 enforces FORCE ROW LEVEL SECURITY on all tables."
    doc_path.write_text(content, encoding="utf-8")

    records = build_custom_doc_chunk_records(
        domain_id="space_test_dom",
        file_entries=[(doc_path, "note.md", content, content.encode("utf-8"), "deadbeef")],
    )
    assert records
    assert all(r.embedding_space_id == "qwen3-embedding-0.6b-768" for r in records)


def test_bm25s_channel_fails_closed_without_acl_filter(tmp_path: Path) -> None:
    ch = BM25sWholeDocChannel(index_dir=tmp_path, require_acl_filter=True)
    with pytest.raises(PermissionError, match="allowed_doc_ids"):
        ch.search(
            "secret query",
            tenant_id=str(uuid.uuid4()),
            principal_scopes=["public"],
            allowed_doc_ids=None,
        )


def test_v3_domain_id_path_traversal_rejected(tmp_path: Path) -> None:
    settings = _pg_settings()
    mgr = RLSConnectionManager(settings.db_app_url, use_pool=False, pool_role=PoolRole.QUERY)
    try:
        svc = LiveV3DocumentService(mgr, settings=settings, domains_dir=tmp_path)
        assert svc._resolve_bm25s_dir("../escape", None) is None
        assert svc._resolve_bm25s_dir("a/b", None) is None
        with pytest.raises(ValueError):
            ingest_docs_to_v3(
                tmp_path,
                domain_id="../escape",
                skip_migrations=True,
                write_chunks=False,
                settings=settings,
            )
    finally:
        mgr.close()


def test_v3_ingest_rls_isolation_api_and_mcp_roundtrip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = _pg_settings()
    monkeypatch.setenv("SCOUT_STORAGE_BACKEND", "postgres")
    monkeypatch.setenv("SCOUT_DB_APP_URL", settings.db_app_url)
    monkeypatch.setenv("SCOUT_DB_ADMIN_URL", settings.db_admin_url)
    det_embedder = _DeterministicTestEmbedder()
    monkeypatch.setattr(
        "context_scout.retrieval_v3.live_service.get_embedding_provider",
        lambda **_kw: det_embedder,
    )
    tenant_a = uuid.uuid4()
    tenant_b = uuid.uuid4()
    domain_id = f"v3_wire_{uuid.uuid4().hex[:8]}"
    quote_line = "Tenant isolation is enforced by PostgreSQL 17 FORCE ROW LEVEL SECURITY."

    (tmp_path / "architecture.md").write_text(
        f"# Security Architecture\n\n{quote_line}\n\n"
        "Zero admin URLs are allowed in runtime routes.",
        encoding="utf-8",
    )
    (tmp_path / "guide.html").write_text(
        "<html><body><h1>Onboarding</h1>"
        "<p>Zero token embeddings use Qwen3-Embedding-0.6B at 768d.</p></body></html>",
        encoding="utf-8",
    )

    try:
        ingest_res = ingest_docs_to_v3(
            tmp_path,
            domain_id=domain_id,
            tenant_id=tenant_a,
            allowed_scopes=["public_docs", f"domain:{domain_id}"],
            source_type="architecture_doc",
            skip_migrations=True,
            write_chunks=True,
            settings=settings,
            embedder_override=_DeterministicTestEmbedder(),
        )
        assert ingest_res["docs_loaded"] == 2
        assert ingest_res["chunks_indexed"] >= 2
        assert ingest_res["embedding_space_id"] == "qwen3-embedding-0.6b-768"

        mgr = RLSConnectionManager(settings.db_app_url, use_pool=False, pool_role=PoolRole.QUERY)
        principal_a = PrincipalContext(
            user_id="alice",
            role=RoleType.DOMAIN_RESEARCHER,
            allowed_scopes=["public_docs", f"domain:{domain_id}"],
            tenant_id=tenant_a,
        )
        principal_b = PrincipalContext(
            user_id="bob",
            role=RoleType.DOMAIN_RESEARCHER,
            allowed_scopes=["public_docs", f"domain:{domain_id}"],
            tenant_id=tenant_b,
        )
        principal_unscoped = PrincipalContext(
            user_id="eve",
            role=RoleType.DOMAIN_RESEARCHER,
            allowed_scopes=["other_scope_only"],
            tenant_id=tenant_a,
        )

        # (a) Zero cross-tenant & cross-scope leakage under NOBYPASSRLS
        assert has_v3_documents(mgr, principal_a, domain_id) is True
        assert has_v3_documents(mgr, principal_b, domain_id) is False
        assert has_v3_documents(mgr, principal_unscoped, domain_id) is False

        pg_lex = PGWholeDocLexicalChannel(rls_pool=mgr, domain_id=domain_id)
        assert pg_lex.search(
            "PostgreSQL FORCE ROW LEVEL SECURITY",
            tenant_id=str(tenant_a),
            principal_scopes=principal_a.allowed_scopes,
        )
        assert (
            pg_lex.search(
                "PostgreSQL FORCE ROW LEVEL SECURITY",
                tenant_id=str(tenant_b),
                principal_scopes=principal_b.allowed_scopes,
            )
            == []
        )

        # (b) Fail-closed quote check under FORCE RLS
        arch_doc_id = f"{domain_id}:architecture.md"
        ok_quote = verify_v3_doc_quote(mgr, principal_a, domain_id, arch_doc_id, quote_line)
        assert ok_quote["verified"] is True
        bad_quote = verify_v3_doc_quote(
            mgr, principal_a, domain_id, arch_doc_id, "This quote definitely does not exist."
        )
        assert bad_quote["verified"] is False
        leak_quote = verify_v3_doc_quote(mgr, principal_b, domain_id, arch_doc_id, quote_line)
        assert leak_quote["verified"] is False

        # (c) API fail-closed when LLM is offline AND grounded round-trip when online
        adapter = PostgresScoutGraphAdapter(mgr, settings)
        app = create_app()
        app.dependency_overrides[get_repository] = lambda: adapter
        app.dependency_overrides[get_principal_context] = lambda: principal_a
        app.dependency_overrides[get_local_gemma_client] = lambda: _OfflineLLMClient()
        from context_scout.agents.domain_registry import DomainRegistry

        reg = DomainRegistry(Path("domains"), connection_manager=mgr)
        reg.load_all(principal=principal_a)
        app.dependency_overrides[get_domain_registry] = lambda: reg

        with TestClient(app) as client:
            dom_resp = client.get("/api/v1/domains")
            assert dom_resp.status_code == 200
            dom_entry = next(d for d in dom_resp.json()["domains"] if d["domain_id"] == domain_id)
            assert dom_entry["doc_documents_count"] == 2
            assert dom_entry["v3_documents_count"] == 2

            # Offline synthesis fails closed ($0, MODEL_UNAVAILABLE) with retrieved doc hints.
            off_resp = client.post(
                "/api/v1/scout/query",
                json={
                    "query": "How does PostgreSQL enforce tenant isolation?",
                    "domain_id": domain_id,
                },
            )
            assert off_resp.status_code == 200, off_resp.text
            off_body = off_resp.json()
            assert off_body["passed"] is False
            assert off_body["diagnostic"]["is_abstention"] is True
            assert off_body["diagnostic"]["paid_tokens_spent"] == 0
            assert off_body["diagnostic"]["failure_check"] == "MODEL_UNAVAILABLE"
            assert (
                off_body["trace_attributes"]["context_scout.retrieval_engine"] == "whole_doc_hybrid"
            )

            # Missing / unrelated evidence fails closed at $0 spend.
            app.dependency_overrides[get_local_gemma_client] = lambda: _StubSynthesisLLMClient(
                quote_line, abstain=True
            )
            miss_resp = client.post(
                "/api/v1/scout/query",
                json={
                    "query": "xyzzynonexistentquantumwidget",
                    "domain_id": domain_id,
                },
            )
            assert miss_resp.status_code == 200
            assert miss_resp.json()["passed"] is False
            assert miss_resp.json()["diagnostic"]["is_abstention"] is True
            assert miss_resp.json()["diagnostic"]["paid_tokens_spent"] == 0
            assert miss_resp.json()["diagnostic"]["failure_check"] in {
                "NO_VISIBLE_EVIDENCE",
                "INSUFFICIENT_EVIDENCE",
                "CITATION_VERIFICATION_FAILED",
            }

            # Online synthesis returns verified citation pack.
            app.dependency_overrides[get_local_gemma_client] = lambda: _StubSynthesisLLMClient(
                quote_line
            )
            ok_resp = client.post(
                "/api/v1/scout/query",
                json={
                    "query": "How does PostgreSQL enforce tenant isolation?",
                    "domain_id": domain_id,
                },
            )
            assert ok_resp.status_code == 200
            ok_body = ok_resp.json()
            assert ok_body["passed"] is True
            assert ok_body["citations"]
            assert ok_body["citations"][0]["doc_id"] == arch_doc_id
            assert ok_body["citations"][0]["verbatim_quote"] == quote_line
            assert (
                ok_body["trace_attributes"]["context_scout.retrieval_engine"] == "whole_doc_hybrid"
            )

        # (d) LiveV3DocumentService always fuses PGWholeDocLexicalChannel
        svc = LiveV3DocumentService(
            mgr,
            settings=settings,
            embed_fn_factory=lambda _sp, _d: _DeterministicTestEmbedder().embed_query,
        )
        v3_ret = svc.retrieve(
            "PostgreSQL FORCE ROW LEVEL SECURITY",
            principal=principal_a,
            domain_id=domain_id,
        )
        assert "pg_whole_doc_lexical" in v3_ret.channels_used
        assert v3_ret.hydrated.documents

        # (e) MCP /mcp/docs/mcp round-trip (mode="auto" + FORCE-RLS verify_citation_quote)
        import json as _json

        def _unwrap_mcp(res: Any) -> dict[str, Any]:
            sc = getattr(res, "structured_content", None) or getattr(res, "structuredContent", None)
            if isinstance(sc, dict):
                return sc
            if isinstance(res, tuple) and isinstance(res[1], dict):
                return res[1]
            if isinstance(res, dict):
                return res
            content = getattr(res, "content", None) or []
            if content and hasattr(content[0], "text"):
                return dict(_json.loads(content[0].text))
            raise AssertionError(f"Unexpected MCP result shape: {type(res).__name__}")

        mcp_srv = create_doc_corpus_mcp_server(repo=adapter, settings=settings)
        with bind_session_principal(principal_a):
            res_search: Any = asyncio.run(
                mcp_srv.call_tool(
                    "search_hybrid_rrf",
                    {
                        "domain_id": domain_id,
                        "query": "PostgreSQL FORCE ROW LEVEL SECURITY",
                        "top_k": 5,
                        "mode": "auto",
                    },
                )
            )
            payload_search = _unwrap_mcp(res_search)
            assert payload_search["retrieval_engine"] == "v3_whole_doc"
            assert payload_search["hits"]

            res_ver: Any = asyncio.run(
                mcp_srv.call_tool(
                    "verify_citation_quote",
                    {
                        "domain_id": domain_id,
                        "chunk_id": arch_doc_id,
                        "verbatim_quote": quote_line,
                    },
                )
            )
            payload_ver = _unwrap_mcp(res_ver)
            assert payload_ver["verified"] is True

        # Cross-tenant MCP quote check fails closed (denied at RBAC gate or verified=False)
        with bind_session_principal(principal_b):
            try:
                res_leak: Any = asyncio.run(
                    mcp_srv.call_tool(
                        "verify_citation_quote",
                        {
                            "domain_id": domain_id,
                            "chunk_id": arch_doc_id,
                            "verbatim_quote": quote_line,
                        },
                    )
                )
                assert _unwrap_mcp(res_leak)["verified"] is False
            except Exception as exc:
                assert "verify_citation_quote" in str(exc) or "not authorized" in str(exc).lower()

        mgr.close()
    finally:
        _cleanup_tenant_domain(settings, tenant_a, domain_id)
