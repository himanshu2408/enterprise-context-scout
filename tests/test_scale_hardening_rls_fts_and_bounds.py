"""Scale hardening regression tests: Option A LEAKPROOF FTS, nullable vec768, COPY & bounds."""

from __future__ import annotations

import dataclasses
import json
import math
import uuid
from unittest.mock import patch

import psycopg
import pytest

from context_scout.agents.preflight_gate import PreFlightValidator
from context_scout.agents.preflight_pkg.bound_graph_repo import BoundGraphRepository
from context_scout.config import ScoutSettings
from context_scout.db.repositories import (
    DocChunkRecord,
    PostgresRLSRepository,
    deterministic_doc_chunk_uuid,
)
from context_scout.db.session import RLSConnectionManager
from context_scout.schemas.contracts import (
    DocCitationSpan,
    DocumentScope,
    PrincipalContext,
    RoleType,
)


def _norm_vec(dim: int, hot_idx: int) -> list[float]:
    vec = [0.001] * dim
    vec[hot_idx % dim] = 1.0
    norm = math.sqrt(sum(x * x for x in vec))
    return [round(x / norm, 6) for x in vec]


def _bootstrap_domain(
    admin_url: str,
    tenant_id: uuid.UUID,
    domain_id: str,
    scopes: list[str],
) -> None:
    with psycopg.connect(admin_url) as conn:
        conn.execute(
            """
            INSERT INTO domain_packs (
                tenant_id, domain_id, display_name, lora_adapter_id,
                primary_truth_source, freshness_half_life_days, config_json
            )
            VALUES (%s, %s, %s, %s, 'document', 180, %s::jsonb)
            ON CONFLICT (tenant_id, domain_id) DO NOTHING;
            """,
            (
                tenant_id,
                domain_id,
                domain_id,
                "none",
                json.dumps({"default_scopes": scopes}),
            ),
        )
        conn.commit()


def _cleanup_tenant(admin_url: str, tenant_id: uuid.UUID) -> None:
    with psycopg.connect(admin_url) as conn:
        conn.execute("DELETE FROM doc_chunks WHERE tenant_id = %s;", (tenant_id,))
        conn.execute("DELETE FROM domain_packs WHERE tenant_id = %s;", (tenant_id,))
        conn.commit()


@pytest.mark.postgres
def test_leakproof_fts_uses_gin_index_under_force_rls_and_supports_copy_upsert() -> None:
    """ECS-224 & ECS-231: Option A LEAKPROOF FTS hits idx_doc_chunks_fts; 1024d leaves vec NULL."""
    settings = ScoutSettings()
    tenant_id = uuid.uuid4()
    domain_id = f"scale_fts_{uuid.uuid4().hex[:8]}"
    scopes = ["public_docs"]
    _bootstrap_domain(settings.db_admin_url, tenant_id, domain_id, scopes)
    mgr = RLSConnectionManager(settings.db_app_url, use_pool=False)
    pg_repo = PostgresRLSRepository()
    ingest_principal = PrincipalContext(
        user_id="scale_ingest",
        role=RoleType.ENGINEER,
        allowed_scopes=["public_docs", "system:connector_ingest"],
        tenant_id=tenant_id,
    )
    query_principal = PrincipalContext(
        user_id="scale_query",
        role=RoleType.ENGINEER,
        allowed_scopes=["public_docs"],
        tenant_id=tenant_id,
    )
    try:
        chunks: list[DocChunkRecord] = []
        for idx in range(2000):
            token = "raretokenxyz" if idx == 77 else f"commonword{idx % 17}"
            chunks.append(
                DocChunkRecord(
                    chunk_id=uuid.uuid4(),
                    tenant_id=tenant_id,
                    domain_id=domain_id,
                    doc_id=f"doc_{idx // 2}",
                    doc_title=f"Runbook {idx // 2}",
                    source_uri=f"doc://runbook/{idx // 2}",
                    market_scope=DocumentScope.ENTERPRISE_DOC,
                    published_date=None,
                    authority_weight=1.0,
                    section_heading="Configuration",
                    contextual_header=f"[enterprise_doc | Runbook {idx // 2}]",
                    verbatim_content=f"Operational guide entry {idx} referencing {token}.",
                    metadata_json={},
                    allowed_scopes=scopes,
                    embedding=_norm_vec(768, idx),
                    embedding_space_id="embeddinggemma-2-768",
                    source_type="enterprise_doc",
                    chunk_ordinal=idx % 2,
                )
            )
        with mgr.scoped_transaction(ingest_principal, enable_hnsw_iterative_scan=False) as conn:
            inserted = pg_repo.upsert_doc_chunks_copy_batch(conn, chunks)
            assert inserted == 2000

            # Idempotent re-upsert updates existing rows without duplicating.
            updated_first = dataclasses.replace(
                chunks[0], verbatim_content="Updated entry 0 referencing raretokenxyz."
            )
            pg_repo.upsert_doc_chunks_copy_batch(conn, [updated_first])

        with psycopg.connect(settings.db_admin_url) as admin_conn:
            admin_conn.execute("ANALYZE doc_chunks;")
            admin_conn.commit()

        with mgr.scoped_transaction(query_principal) as conn:
            cnt_row = conn.execute(
                "SELECT count(*) FROM doc_chunks WHERE domain_id = %s;", (domain_id,)
            ).fetchone()
            assert cnt_row is not None and int(str(cnt_row[0])) == 2000

            conn.execute("SET LOCAL enable_seqscan = off;")
            plan_row = conn.execute(
                """
                EXPLAIN (FORMAT JSON)
                SELECT chunk_id
                FROM doc_chunks
                WHERE fts_doc @@ websearch_to_tsquery('english', 'raretokenxyz')
                LIMIT 20;
                """
            ).fetchone()
            plan_json = json.dumps(plan_row[0]) if plan_row else ""
            assert "idx_doc_chunks_fts" in plan_json

        # Non-768d (1024-d) vector must NOT fabricate a 768-d embedding column value.
        chunk_1024 = DocChunkRecord(
            chunk_id=uuid.uuid4(),
            tenant_id=tenant_id,
            domain_id=domain_id,
            doc_id="doc_bge_1024",
            doc_title="BGE M3 Spec",
            source_uri="doc://bge/1024",
            market_scope=DocumentScope.ENTERPRISE_DOC,
            published_date=None,
            authority_weight=1.0,
            section_heading="Vectors",
            contextual_header="[enterprise_doc | BGE M3 Spec]",
            verbatim_content="Native 1024d embedding without fake 768d projection.",
            metadata_json={},
            allowed_scopes=scopes,
            embedding=_norm_vec(1024, 3),
            embedding_space_id="bge-m3-1024",
            source_type="enterprise_doc",
            chunk_ordinal=0,
        )
        with mgr.scoped_transaction(ingest_principal, enable_hnsw_iterative_scan=False) as conn:
            pg_repo.upsert_doc_chunks_copy_batch(conn, [chunk_1024])
            check_row = conn.execute(
                "SELECT embedding IS NULL, vector_dims(embedding_halfvec) "
                "FROM doc_chunks WHERE chunk_id = %s;",
                (chunk_1024.chunk_id,),
            ).fetchone()
            assert check_row is not None
            assert check_row[0] is True
            assert int(str(check_row[1])) == 1024

            # ECS-236: (a) Idempotent deterministic_doc_chunk_uuid re-upsert + intra-batch dedupe
            det_id = deterministic_doc_chunk_uuid(tenant_id, domain_id, "det_doc", 0)
            det_a = dataclasses.replace(
                chunk_1024, chunk_id=det_id, doc_id="det_doc", verbatim_content="First version"
            )
            det_b = dataclasses.replace(
                chunk_1024, chunk_id=det_id, doc_id="det_doc", verbatim_content="Updated version"
            )
            assert pg_repo.upsert_doc_chunks_copy_batch(conn, [det_a, det_b]) == 1
            upd_row = conn.execute(
                "SELECT verbatim_content FROM doc_chunks WHERE chunk_id = %s;",
                (det_id,),
            ).fetchone()
            assert upd_row is not None and upd_row[0] == "Updated version"

            # ECS-236: (b) Legacy multi-section callers with chunk_ordinal=0 & distinct chunk_id
            sec0 = dataclasses.replace(
                chunk_1024, chunk_id=uuid.uuid4(), doc_id="legacy_multi", chunk_ordinal=0
            )
            sec1 = dataclasses.replace(
                chunk_1024, chunk_id=uuid.uuid4(), doc_id="legacy_multi", chunk_ordinal=0
            )
            assert pg_repo.upsert_doc_chunks_copy_batch(conn, [sec0, sec1]) == 2

        # Cross-tenant mismatch in COPY staging must fail closed under FORCE RLS.
        other_tenant = uuid.uuid4()
        bad_chunk = dataclasses.replace(
            chunk_1024, chunk_id=uuid.uuid4(), tenant_id=other_tenant, doc_id="bad_cross"
        )
        with (
            pytest.raises(psycopg.errors.InsufficientPrivilege),
            mgr.scoped_transaction(ingest_principal, enable_hnsw_iterative_scan=False) as conn,
        ):
            pg_repo.upsert_doc_chunks_copy_batch(conn, [bad_chunk])
    finally:
        _cleanup_tenant(settings.db_admin_url, tenant_id)


@pytest.mark.postgres
def test_preflight_checks_and_short_chat_and_semantic_recall() -> None:
    """ECS-232 & ECS-233: Bounded PreFlight (0 list_visible calls) + short-chat/semantic recall."""
    settings = ScoutSettings()
    tenant_id = uuid.uuid4()
    domain_id = f"scale_bounds_{uuid.uuid4().hex[:8]}"
    scopes = ["public_eng"]
    _bootstrap_domain(settings.db_admin_url, tenant_id, domain_id, scopes)
    mgr = RLSConnectionManager(settings.db_app_url, use_pool=False)
    pg_repo = PostgresRLSRepository()
    pg_repo.connection_manager = mgr  # type: ignore[attr-defined]
    ingest_p = PrincipalContext(
        user_id="ingest_u",
        role=RoleType.ENGINEER,
        allowed_scopes=["public_eng", "system:connector_ingest"],
        tenant_id=tenant_id,
    )
    query_p = PrincipalContext(
        user_id="query_u",
        role=RoleType.ENGINEER,
        allowed_scopes=["public_eng"],
        tenant_id=tenant_id,
    )
    try:
        slack_short = DocChunkRecord(
            chunk_id=uuid.uuid4(),
            tenant_id=tenant_id,
            domain_id=domain_id,
            doc_id="slack_short_1",
            doc_title="ops-alerts",
            source_uri="slack://ops-alerts/1",
            market_scope=DocumentScope.ENTERPRISE_DOC,
            published_date=None,
            authority_weight=1.0,
            section_heading="Redis",
            contextual_header="[slack | ops-alerts]",
            verbatim_content="Moved prod Redis to port 6499",
            metadata_json={},
            allowed_scopes=scopes,
            embedding=_norm_vec(768, 11),
            source_type="slack",
            chunk_ordinal=0,
        )
        semantic_only = DocChunkRecord(
            chunk_id=uuid.uuid4(),
            tenant_id=tenant_id,
            domain_id=domain_id,
            doc_id="drive_sem_1",
            doc_title="Account Handoffs",
            source_uri="drive://handoffs/1",
            market_scope=DocumentScope.ENTERPRISE_DOC,
            published_date=None,
            authority_weight=1.0,
            section_heading="Escalation",
            contextual_header="[google_drive | Account Handoffs]",
            verbatim_content="Retention escalation duties belong to Priya Sharma.",
            metadata_json={},
            allowed_scopes=scopes,
            embedding=_norm_vec(768, 99),
            source_type="google_drive",
            chunk_ordinal=0,
        )
        # Pad > 50 rows to prove no small-domain branch is needed for short-chat/semantic recall.
        padding = [
            DocChunkRecord(
                chunk_id=uuid.uuid4(),
                tenant_id=tenant_id,
                domain_id=domain_id,
                doc_id=f"pad_{i}",
                doc_title=f"Pad {i}",
                source_uri=f"doc://pad/{i}",
                market_scope=DocumentScope.ENTERPRISE_DOC,
                published_date=None,
                authority_weight=1.0,
                section_heading="Notes",
                contextual_header=f"[enterprise_doc | Pad {i}]",
                verbatim_content=f"Unrelated background document number {i} for scale padding.",
                metadata_json={},
                allowed_scopes=scopes,
                embedding=_norm_vec(768, 200 + (i % 50)),
                source_type="enterprise_doc",
                chunk_ordinal=0,
            )
            for i in range(60)
        ]
        with mgr.scoped_transaction(ingest_p, enable_hnsw_iterative_scan=False) as conn:
            pg_repo.upsert_doc_chunks_copy_batch(conn, [slack_short, semantic_only, *padding])

        with mgr.scoped_transaction(query_p) as conn:
            short_hits = pg_repo.search_doc_chunks_hybrid_rrf(
                conn=conn,
                domain_id=domain_id,
                query_text="prod Redis port 6499",
                query_embedding=_norm_vec(768, 11),
                top_k=5,
            )
            assert any(h.item_id == slack_short.chunk_id for h in short_hits)

            # Zero lexical overlap query ("Who handles customer churn?") still hits semantic_only.
            sem_hits = pg_repo.search_doc_chunks_hybrid_rrf(
                conn=conn,
                domain_id=domain_id,
                query_text="Who handles customer churn?",
                query_embedding=_norm_vec(768, 99),
                top_k=5,
            )
            assert any(h.item_id == semantic_only.chunk_id for h in sem_hits)

        bound = BoundGraphRepository(pg_repo)
        validator = PreFlightValidator(repo=bound, principal=query_p)
        cit = DocCitationSpan(
            chunk_id=str(slack_short.chunk_id),
            doc_id=slack_short.doc_id,
            doc_title=slack_short.doc_title,
            source_uri=slack_short.source_uri,
            section_heading=slack_short.section_heading,
            verbatim_quote="Moved prod Redis to port 6499",
        )
        with patch.object(
            bound,
            "list_visible_doc_chunks",
            side_effect=AssertionError("ECS-232: unbounded list_visible_doc_chunks forbidden"),
        ):
            ok_cit, cit_errs = validator.check_citations([cit], None, bound, query_p, domain_id)
            assert ok_cit, cit_errs
            ok_sc, _, kept_cits, _, _ = validator.check_principal_scopes(
                [], [cit], bound, query_p, domain_id
            )
            assert ok_sc and len(kept_cits) == 1
            ok_fr, stale_errs, _ = validator.check_document_freshness(
                [cit], None, bound, query_p, domain_id
            )
            assert ok_fr, stale_errs
    finally:
        _cleanup_tenant(settings.db_admin_url, tenant_id)


@pytest.mark.postgres
def test_hundred_to_one_tenant_skew_hnsw_recall_and_zero_leak() -> None:
    """ECS-233: 100:1 tenant skew preserves small-tenant recall with 0 cross-tenant leakage."""
    settings = ScoutSettings()
    tenant_big = uuid.uuid4()
    tenant_small = uuid.uuid4()
    domain_id = "skew_shared_domain"
    _bootstrap_domain(settings.db_admin_url, tenant_big, domain_id, ["public_docs"])
    _bootstrap_domain(settings.db_admin_url, tenant_small, domain_id, ["public_docs"])
    mgr = RLSConnectionManager(settings.db_app_url, use_pool=False, hnsw_max_scan_tuples=40_000)
    pg_repo = PostgresRLSRepository()
    p_big_in = PrincipalContext(
        user_id="big_in",
        role=RoleType.ENGINEER,
        allowed_scopes=["public_docs", "system:connector_ingest"],
        tenant_id=tenant_big,
    )
    p_small_in = PrincipalContext(
        user_id="small_in",
        role=RoleType.ENGINEER,
        allowed_scopes=["public_docs", "system:connector_ingest"],
        tenant_id=tenant_small,
    )
    p_small_q = PrincipalContext(
        user_id="small_q",
        role=RoleType.ENGINEER,
        allowed_scopes=["public_docs"],
        tenant_id=tenant_small,
    )
    try:
        big_chunks = [
            DocChunkRecord(
                chunk_id=uuid.uuid4(),
                tenant_id=tenant_big,
                domain_id=domain_id,
                doc_id=f"big_{i}",
                doc_title=f"Big {i}",
                source_uri=f"doc://big/{i}",
                market_scope=DocumentScope.ENTERPRISE_DOC,
                published_date=None,
                authority_weight=1.0,
                section_heading="Body",
                contextual_header=f"[enterprise_doc | Big {i}]",
                verbatim_content=f"Large tenant noise chunk {i} about kubernetes pods.",
                metadata_json={},
                allowed_scopes=["public_docs"],
                embedding=_norm_vec(768, 500 + (i % 10)),
                chunk_ordinal=0,
            )
            for i in range(1000)
        ]
        target_vec = _norm_vec(768, 500)
        small_chunks = [
            DocChunkRecord(
                chunk_id=uuid.uuid4(),
                tenant_id=tenant_small,
                domain_id=domain_id,
                doc_id=f"small_{i}",
                doc_title=f"Small {i}",
                source_uri=f"doc://small/{i}",
                market_scope=DocumentScope.ENTERPRISE_DOC,
                published_date=None,
                authority_weight=1.0,
                section_heading="Body",
                contextual_header=f"[enterprise_doc | Small {i}]",
                verbatim_content=f"Small tenant target {i} about kubernetes pods.",
                metadata_json={},
                allowed_scopes=["public_docs"],
                embedding=target_vec if i < 5 else _norm_vec(768, 600 + i),
                chunk_ordinal=0,
            )
            for i in range(10)
        ]
        with mgr.scoped_transaction(p_big_in, enable_hnsw_iterative_scan=False) as conn:
            pg_repo.upsert_doc_chunks_copy_batch(conn, big_chunks)
        with mgr.scoped_transaction(p_small_in, enable_hnsw_iterative_scan=False) as conn:
            pg_repo.upsert_doc_chunks_copy_batch(conn, small_chunks)

        with mgr.scoped_transaction(p_small_q) as conn:
            hits = pg_repo.search_doc_chunks_hybrid_rrf(
                conn=conn,
                domain_id=domain_id,
                query_text="kubernetes pods",
                query_embedding=target_vec,
                top_k=5,
            )
            expected_ids = {c.chunk_id for c in small_chunks[:5]}
            big_ids = {c.chunk_id for c in big_chunks}
            hit_ids = {h.item_id for h in hits}
            assert hit_ids == expected_ids
            assert hit_ids.isdisjoint(big_ids)

            # Multi-word natural-language query must succeed via 3-tier bounded FTS pool.
            multi_hits = pg_repo.search_doc_chunks_hybrid_rrf(
                conn=conn,
                domain_id=domain_id,
                query_text="What are the kubernetes pods configuration settings in small?",
                query_embedding=target_vec,
                top_k=5,
            )
            assert any(h.item_id in expected_ids for h in multi_hits)
    finally:
        _cleanup_tenant(settings.db_admin_url, tenant_big)
        _cleanup_tenant(settings.db_admin_url, tenant_small)
