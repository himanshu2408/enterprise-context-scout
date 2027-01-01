"""Permanent regression tests for Task U1: unified sync bridge & cold-audit honesty fixes."""

from __future__ import annotations

import datetime as dt
import os
import uuid
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient

from context_scout.api.dependencies import (
    get_domain_registry,
    get_principal_context,
    get_repository,
)
from context_scout.api.main import create_app
from context_scout.config import ModelGovernancePolicy, ScoutSettings
from context_scout.db.repositories import PostgresRLSRepository
from context_scout.db.schema import DocChunkRecord
from context_scout.db.session import PoolRole, RLSConnectionManager
from context_scout.schemas.contracts import (
    DEFAULT_TENANT_ID,
    AuthorityRules,
    DomainPackManifest,
    PrincipalContext,
    RoleType,
)
from context_scout.security.guardrails_pkg.neural_and_shield import (
    LocalNeuralGuardrailProvider,
)
from context_scout.whole_doc.live_service import (
    build_configured_reranker,
    query_whole_doc_counts,
)
from context_scout.whole_doc.sync_bridge import (
    _merge_active_chunk_texts,
    delete_whole_doc_records,
    mirror_chunks_to_whole_docs,
    sync_whole_doc_allowed_scopes,
)


def _pg_app_url() -> str:
    return os.environ.get(
        "SCOUT_DB_APP_URL",
        "postgresql://scout_app_user:scout_local_dev_pw@127.0.0.1:54329/context_scout",
    )


def _make_chunk(
    *,
    domain_id: str,
    doc_id: str,
    ordinal: int,
    content: str,
    scopes: list[str],
    section: str = "Overview",
    is_stale: bool = False,
    tenant_id: uuid.UUID = DEFAULT_TENANT_ID,
) -> DocChunkRecord:
    return DocChunkRecord(
        chunk_id=uuid.uuid4(),
        domain_id=domain_id,
        doc_id=doc_id,
        doc_title=f"Title for {doc_id}",
        source_uri=f"urn:test:{doc_id}",
        market_scope="ENTERPRISE_DOC",
        published_date=dt.date(2026, 12, 1),
        authority_weight=1.0,
        section_heading=section,
        contextual_header=f"{doc_id} — {section}",
        verbatim_content=content,
        metadata_json={"chunk_ordinal": ordinal},
        allowed_scopes=list(scopes),
        embedding=[0.01] * 768,
        source_type="confluence",
        chunk_ordinal=ordinal,
        is_stale=is_stale,
        tenant_id=tenant_id,
    )


def test_sync_bridge_deduplicates_chunk_overlap_and_headers() -> None:
    """Overlapping chunk boundaries and duplicate headings are collapsed cleanly."""
    overlap = "shared boundary clause that spans across consecutive chunks"
    c1 = _make_chunk(
        domain_id="u1_test",
        doc_id="doc:overlap",
        ordinal=0,
        section="Policy",
        content=f"Policy introduction. {overlap}",
        scopes=["public_docs"],
    )
    c2 = _make_chunk(
        domain_id="u1_test",
        doc_id="doc:overlap",
        ordinal=1,
        section="Policy",
        content=f"{overlap} followed by unique appendix text.",
        scopes=["public_docs"],
    )
    merged = _merge_active_chunk_texts([c2, c1])
    assert merged.count(overlap) == 1
    assert "Policy introduction." in merged
    assert "followed by unique appendix text." in merged


@pytest.mark.postgres
def test_pg17_acl_revocation_hides_doc_in_both_chunks_and_whole_docs() -> None:
    """Live PG17 FORCE RLS test: revoking scope hides doc from doc_chunks AND whole_documents."""
    tag = uuid.uuid4().hex[:8]
    domain_id = f"u1_acl_{tag}"
    doc_id = f"confluence:page-{tag}"
    old_scope = f"u1_read_{tag}"
    new_scope = f"u1_restricted_{tag}"

    ing_principal = PrincipalContext(
        user_id=f"u1_ing_{tag}",
        role=RoleType.COMPLIANCE_OFFICER,
        allowed_scopes=[old_scope, new_scope, "system:connector_ingest"],
        tenant_id=DEFAULT_TENANT_ID,
    )
    reader_old = PrincipalContext(
        user_id=f"u1_reader_old_{tag}",
        role=RoleType.ENGINEER,
        allowed_scopes=[old_scope],
        tenant_id=DEFAULT_TENANT_ID,
    )
    reader_new = PrincipalContext(
        user_id=f"u1_reader_new_{tag}",
        role=RoleType.ENGINEER,
        allowed_scopes=[new_scope],
        tenant_id=DEFAULT_TENANT_ID,
    )

    mgr = RLSConnectionManager(_pg_app_url(), use_pool=False, pool_role=PoolRole.INGESTION)
    repo = PostgresRLSRepository()
    chk = _make_chunk(
        domain_id=domain_id,
        doc_id=doc_id,
        ordinal=0,
        content="Quarterly architecture review mandates zero-downtime migrations.",
        scopes=[old_scope],
    )
    try:
        with mgr.scoped_transaction(ing_principal, enable_hnsw_iterative_scan=False) as conn:
            repo.upsert_domain_pack(
                conn,
                DomainPackManifest(
                    domain_id=domain_id,
                    display_name=f"U1 ACL Test {tag}",
                    base_model_id="google/gemma-4-26B-A4B-it",
                    contextualizer_model_id="google/gemma-4-E4B-it",
                    lora_adapter_id=f"test_{tag}",
                    lora_adapter_path=f"domains/{domain_id}/adapter",
                    lora_enabled=False,
                    embedding_model_id="Qwen/Qwen3-Embedding-0.6B",
                    embedding_dimensions=768,
                    default_scopes=[old_scope],
                    mcp_read_tools_allowed=["doc_corpus_mcp:search_hybrid_rrf"],
                    authority_rules=AuthorityRules(primary_truth_source="document"),
                    output_contract="DomainKnowledgeBrief",
                    modalities=["document"],
                ),
                tenant_id=DEFAULT_TENANT_ID,
            )
            repo.insert_doc_chunks_batch(conn, [chk])
            assert mirror_chunks_to_whole_docs(conn, [chk]) == 1

        # Before revocation: reader_old sees both doc_chunks and whole_documents.
        with mgr.scoped_transaction(reader_old, enable_hnsw_iterative_scan=False) as conn:
            c_cnt = conn.execute(
                "SELECT COUNT(*) FROM doc_chunks WHERE domain_id = %s AND doc_id = %s;",
                (domain_id, doc_id),
            ).fetchone()
            v3_cnt = conn.execute(
                "SELECT COUNT(*) FROM whole_documents WHERE domain_id = %s AND doc_id = %s;",
                (domain_id, doc_id),
            ).fetchone()
            assert c_cnt is not None and int(str(c_cnt[0])) == 1
            assert v3_cnt is not None and int(str(v3_cnt[0])) == 1

        # Revoke old_scope -> restrict to new_scope across both tables atomically.
        with mgr.scoped_transaction(ing_principal, enable_hnsw_iterative_scan=False) as conn:
            conn.execute(
                "UPDATE doc_chunks SET allowed_scopes = %s WHERE domain_id = %s AND doc_id = %s;",
                ([new_scope], domain_id, doc_id),
            )
            assert sync_whole_doc_allowed_scopes(conn, domain_id, doc_id, [new_scope]) == 1

        # After revocation: reader_old sees 0 rows in BOTH tables; reader_new sees 1 in both.
        with mgr.scoped_transaction(reader_old, enable_hnsw_iterative_scan=False) as conn:
            c_old = conn.execute(
                "SELECT COUNT(*) FROM doc_chunks WHERE domain_id = %s AND doc_id = %s;",
                (domain_id, doc_id),
            ).fetchone()
            v3_old = conn.execute(
                "SELECT COUNT(*) FROM whole_documents WHERE domain_id = %s AND doc_id = %s;",
                (domain_id, doc_id),
            ).fetchone()
            assert c_old is not None and int(str(c_old[0])) == 0
            assert v3_old is not None and int(str(v3_old[0])) == 0

        with mgr.scoped_transaction(reader_new, enable_hnsw_iterative_scan=False) as conn:
            c_new = conn.execute(
                "SELECT COUNT(*) FROM doc_chunks WHERE domain_id = %s AND doc_id = %s;",
                (domain_id, doc_id),
            ).fetchone()
            v3_new = conn.execute(
                "SELECT COUNT(*) FROM whole_documents WHERE domain_id = %s AND doc_id = %s;",
                (domain_id, doc_id),
            ).fetchone()
            assert c_new is not None and int(str(c_new[0])) == 1
            assert v3_new is not None and int(str(v3_new[0])) == 1
            counts = query_whole_doc_counts(mgr, reader_new)
            assert counts.get(domain_id) == 1

        # Tombstone / delete removes row from whole_documents completely.
        with mgr.scoped_transaction(ing_principal, enable_hnsw_iterative_scan=False) as conn:
            assert delete_whole_doc_records(conn, domain_id, [doc_id]) == 1
        with mgr.scoped_transaction(reader_new, enable_hnsw_iterative_scan=False) as conn:
            gone = conn.execute(
                "SELECT COUNT(*) FROM whole_documents WHERE domain_id = %s AND doc_id = %s;",
                (domain_id, doc_id),
            ).fetchone()
            assert gone is not None and int(str(gone[0])) == 0
    finally:
        with mgr.scoped_transaction(ing_principal, enable_hnsw_iterative_scan=False) as conn:
            conn.execute("DELETE FROM whole_documents WHERE domain_id = %s;", (domain_id,))
            conn.execute("DELETE FROM doc_chunks WHERE domain_id = %s;", (domain_id,))
            conn.execute("DELETE FROM domain_packs WHERE domain_id = %s;", (domain_id,))
        mgr.close()


def test_config_defaults_keep_qwen3_768d_and_typed_env_fields(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Default embedder stays Qwen3-Embedding-0.6B at 768d even without env override."""
    monkeypatch.delenv("SCOUT_EMBEDDING_MODEL_ID", raising=False)
    monkeypatch.delenv("SCOUT_EMBEDDING_DIMENSIONS", raising=False)
    cfg = ScoutSettings(_env_file=None)  # type: ignore[call-arg]
    assert cfg.embedding_model_id == "Qwen/Qwen3-Embedding-0.6B"
    assert cfg.embedding_dimensions == 768

    # Promoted typed env fields exist on ScoutSettings.
    for field_name in (
        "embedding_device",
        "allow_uk_ch_adequacy_regions",
        "cors_origins",
        "vllm_api_key",
    ):
        assert field_name in ScoutSettings.model_fields


def test_guardrail_fallback_reports_deterministic_honestly() -> None:
    """Fallback guardrail must never claim neural classifier execution."""
    provider = LocalNeuralGuardrailProvider(allow_deterministic_fallback=True)
    decision = provider.evaluate("How does RLS tenant isolation work?")
    assert decision.used_fallback is True
    assert decision.stage_evaluated == "deterministic_fallback"
    assert "neural classifier unavailable" in decision.rationale.lower()
    assert "passed local neural subword classifier" not in decision.rationale.lower()


def test_whole_doc_reranker_surfaces_explicit_warning_when_unavailable() -> None:
    """Configured reranker provider without endpoint/model emits explicit warning."""
    cfg = ScoutSettings(reranker_provider="vllm", reranker_endpoint_url=None)
    rr, warns = build_configured_reranker(cfg, preserve_tail_after_k=25)
    assert rr is None
    assert any("reranker_unavailable" in w for w in warns)


def test_models_pricing_endpoint_serves_governed_2026_12_26_rates() -> None:
    """GET /api/v1/models/pricing requires auth and serves the 9 verified frontier models."""
    app = create_app()
    with TestClient(app) as client:
        unauth_resp = client.get("/api/v1/models/pricing")
    assert unauth_resp.status_code in {401, 403}

    principal = PrincipalContext(
        user_id="u1_pricing_reader",
        role=RoleType.ENGINEER,
        allowed_scopes=["public_eng"],
        tenant_id=DEFAULT_TENANT_ID,
    )
    app.dependency_overrides[get_principal_context] = lambda: principal
    with TestClient(app) as client:
        resp = client.get("/api/v1/models/pricing")
    assert resp.status_code == 200
    body = resp.json()
    assert body["verified_date"] == "2026-12-26"
    by_id = {m["model_id"]: m for m in body["frontier_models"]}
    assert set(by_id) == {
        "gemini-3.8-flash",
        "gemini-3.1-pro-preview",
        "gemini-4-hydrogen",
        "gemini-4-neon",
        "gemini-4-carbon",
        "claude-sonnet-5-5",
        "claude-opus-5-5",
        "gpt-6.2-sol",
        "gpt-6.3-astra",
    }
    assert by_id["gemini-3.8-flash"]["input_usd_per_1m"] == 0.75
    assert by_id["gemini-3.1-pro-preview"]["input_usd_per_1m"] == 2.00
    assert by_id["gemini-4-hydrogen"]["input_usd_per_1m"] == 1.50
    assert by_id["gemini-4-neon"]["input_usd_per_1m"] == 3.00
    assert by_id["gemini-4-carbon"]["input_usd_per_1m"] == 4.00
    assert by_id["claude-sonnet-5-5"]["input_usd_per_1m"] == 2.00
    assert by_id["claude-opus-5-5"]["input_usd_per_1m"] == 4.00
    assert by_id["gpt-6.2-sol"]["input_usd_per_1m"] == 2.00
    assert by_id["gpt-6.3-astra"]["input_usd_per_1m"] == 8.00
    for stale in (
        "gemini-4-argon",
        "gpt-5.6-sol",
        "gpt-6-astra",
        "claude-sonnet-5.5",
        "claude-opus-5.5",
    ):
        assert stale not in by_id

    policy = ModelGovernancePolicy.from_registry_file(
        Path("config/model_registry.yaml"),
        allow_external_cloud_egress=True,
    )
    for model_id in by_id:
        assert policy.validate_cloud_egress(model_id) == model_id


def test_adapter_validate_endpoint_never_simulates_pass_when_offline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """POST /api/v1/admin/adapters/{id}/validate reports explicit offline status."""
    import httpx

    def _boom(*_args: Any, **_kwargs: Any) -> Any:
        raise httpx.ConnectError("sidecar offline")

    monkeypatch.setattr(httpx, "get", _boom)

    principal = PrincipalContext(
        user_id="u1_admin",
        role=RoleType.ENGINEER,
        allowed_scopes=["public_eng"],
        tenant_id=DEFAULT_TENANT_ID,
    )
    fake_reg = MagicMock()
    manifest = MagicMock()
    manifest.lora_enabled = False
    fake_reg.get.return_value = manifest
    fake_reg.adapter_pool.verify_adapter.return_value = {
        "is_valid": True,
        "rank": None,
        "safetensors_bytes": 0,
    }

    app = create_app()
    app.dependency_overrides[get_principal_context] = lambda: principal
    app.dependency_overrides[get_domain_registry] = lambda: fake_reg
    app.dependency_overrides[get_repository] = lambda: MagicMock()
    with TestClient(app) as client:
        resp = client.post(
            "/api/v1/admin/adapters/code_architecture_scout/validate",
            json={"probe_sidecar": True},
        )
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "config_valid_sidecar_offline"
    assert body["sidecar_probed"] is True
    assert body["sidecar_online"] is False
    assert "simulated" not in body["summary"].lower()
