"""Regression & FORCE RLS tests for Tier 2 PG17 Corpus-IDF BM25, Title-FTS & compound tokens."""

from __future__ import annotations

import dataclasses
import json
import math
import time
import uuid
from datetime import date
from uuid import UUID, uuid4

import psycopg
import pytest

from context_scout.config import ScoutSettings
from context_scout.db.repos.pg_lexical_bm25 import (
    build_compound_tsquery_expr,
    expand_compound_tokens,
    expand_text_for_tsvector,
    fetch_visible_corpus_term_stats,
    split_compound_word,
)
from context_scout.db.repositories import (
    DocChunkRecord,
    InMemoryRLSRepository,
    PostgresRLSRepository,
)
from context_scout.db.session import RLSConnectionManager
from context_scout.schemas.contracts import DocumentScope, PrincipalContext, RoleType


def _unit_vec(dim: int, hot_idx: int) -> list[float]:
    vec = [0.005] * dim
    vec[hot_idx % dim] = 1.0
    norm = math.sqrt(sum(v * v for v in vec))
    return [round(v / norm, 6) for v in vec]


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
        conn.execute("DELETE FROM doc_chunk_lexical WHERE tenant_id = %s;", (tenant_id,))
        conn.execute("DELETE FROM doc_term_stats WHERE tenant_id = %s;", (tenant_id,))
        conn.execute("DELETE FROM doc_corpus_stats WHERE tenant_id = %s;", (tenant_id,))
        conn.execute("DELETE FROM doc_chunks WHERE tenant_id = %s;", (tenant_id,))
        conn.execute("DELETE FROM domain_packs WHERE tenant_id = %s;", (tenant_id,))
        conn.commit()


def test_compound_token_expander_and_linear_time_bound() -> None:
    """Expands CamelCase, snake_case, kebab-case, SOC2/SOC 2, ENG-421 in O(n) time."""
    assert split_compound_word("TrafficEscrow") == ["traffic", "escrow"]
    assert split_compound_word("XMLHttpRequest") == ["xml", "http", "request"]
    assert split_compound_word("auth_token_ttl") == ["auth", "token", "ttl"]
    assert split_compound_word("SOC2") == ["soc", "2"]
    assert split_compound_word("ENG-421") == ["eng", "421"]

    toks_camel = expand_compound_tokens("TrafficEscrow", preserve_multiplicity=False)
    assert {"trafficescrow", "traffic", "escrow"}.issubset(set(toks_camel))

    toks_soc = expand_compound_tokens("SOC 2 audit", preserve_multiplicity=False)
    assert "soc2" in toks_soc and "soc" in toks_soc

    toks_snake = expand_compound_tokens("auth_token_ttl", preserve_multiplicity=False)
    assert {"authtokenttl", "auth", "token", "ttl"}.issubset(set(toks_snake))

    exp_txt, raw_cnt = expand_text_for_tsvector("Review TrafficEscrow and auth_token_ttl for SOC 2")
    assert raw_cnt == 7
    assert "traffic" in exp_txt and "escrow" in exp_txt and "soc2" in exp_txt

    tsq = build_compound_tsquery_expr("TrafficEscrow SOC2")
    assert tsq is not None
    assert "(trafficescrow | (traffic & escrow))" in tsq
    assert "(soc2 | (soc & 2))" in tsq

    # Linear-time bound on 50 KB pathological token payload.
    big_payload = ("CamelCase_Token123-xyz " * 2200) + "FinalNeedle"
    t0 = time.perf_counter()
    big_exp, _ = expand_text_for_tsvector(big_payload)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert "finalneedle" in big_exp.lower()
    assert elapsed_ms < 250.0


def test_in_memory_bm25_title_only_compound_and_rare_term_survival() -> None:
    """InMemory parity: title-only match, compound tokens, and IDF rare-term prioritization."""
    repo = InMemoryRLSRepository()
    tid = uuid4()
    principal = PrincipalContext(
        user_id="t2_mem",
        role=RoleType.ENGINEER,
        allowed_scopes=["public_eng"],
        tenant_id=tid,
    )
    q_vec = _unit_vec(128, 0)

    # 30 distractors containing common words ("service policy")
    for i in range(30):
        repo.insert_doc_chunk(
            principal,
            DocChunkRecord(
                chunk_id=uuid4(),
                tenant_id=tid,
                domain_id="d_t2",
                doc_id=f"noise-{i}",
                doc_title=f"Service Policy {i}",
                source_uri=f"doc://noise/{i}",
                market_scope=DocumentScope.ENTERPRISE_DOC,
                published_date=date(2025, 1, 1),
                authority_weight=1.0,
                section_heading="Policy",
                contextual_header="[doc | Policy]",
                verbatim_content="Standard service policy configuration guide.",
                metadata_json={},
                allowed_scopes=["public_eng"],
                embedding=_unit_vec(128, 50 + (i % 10)),
                source_type="confluence",
                chunk_ordinal=0,
            ),
        )

    title_only_doc = DocChunkRecord(
        chunk_id=uuid4(),
        tenant_id=tid,
        domain_id="d_t2",
        doc_id="title-only-1",
        doc_title="TrafficEscrow SOC2 Rotation",
        source_uri="doc://title-only-1",
        market_scope=DocumentScope.ENTERPRISE_DOC,
        published_date=date(2025, 2, 1),
        authority_weight=1.0,
        section_heading="Overview",
        contextual_header="[doc | Overview]",
        verbatim_content="Follow standard operational approval steps.",
        metadata_json={},
        allowed_scopes=["public_eng"],
        embedding=_unit_vec(128, 99),
        source_type="confluence",
        chunk_ordinal=0,
    )
    rare_body_doc = DocChunkRecord(
        chunk_id=uuid4(),
        tenant_id=tid,
        domain_id="d_t2",
        doc_id="rare-body-1",
        doc_title="Service Policy Appendix",
        source_uri="doc://rare-body-1",
        market_scope=DocumentScope.ENTERPRISE_DOC,
        published_date=date(2025, 2, 2),
        authority_weight=1.0,
        section_heading="Details",
        contextual_header="[doc | Details]",
        verbatim_content="Service policy enforces auth_token_ttl with xerxes_canary_99.",
        metadata_json={},
        allowed_scopes=["public_eng"],
        embedding=_unit_vec(128, 98),
        source_type="confluence",
        chunk_ordinal=0,
    )
    repo.insert_doc_chunk(principal, title_only_doc)
    repo.insert_doc_chunk(principal, rare_body_doc)

    pool = repo.fetch_agentic_candidate_pool(
        principal,
        "d_t2",
        q_vec,
        ["traffic escrow SOC 2"],
    )
    ranked_lex = sorted((row for row in pool if row[2] > 0), key=lambda x: x[2])
    assert ranked_lex and ranked_lex[0][0].doc_id == "title-only-1"

    lex_hits = repo.search_doc_chunks_lexical_exact(
        principal,
        "d_t2",
        ["service", "policy", "xerxes_canary_99"],
        top_k=3,
    )
    assert lex_hits and lex_hits[0].doc_id == "rare-body-1"


@pytest.mark.postgres
def test_pg17_title_fts_compound_idf_bm25_rls_and_purge_lifecycle() -> None:
    """Live PG17 FORCE RLS: title-only GIN, compound tokens, IDF survival, 0 leak, purge."""
    settings = ScoutSettings()
    tenant_a = uuid4()
    tenant_b = uuid4()
    domain_id = f"tier2_pg_{uuid4().hex[:8]}"
    _bootstrap_domain(settings.db_admin_url, tenant_a, domain_id, ["public_eng"])
    _bootstrap_domain(settings.db_admin_url, tenant_b, domain_id, ["public_eng"])

    mgr = RLSConnectionManager(settings.db_app_url, use_pool=False)
    pg_repo = PostgresRLSRepository()
    ingest_a = PrincipalContext(
        user_id="t2_ingest_a",
        role=RoleType.ENGINEER,
        allowed_scopes=["public_eng", "system:connector_ingest"],
        tenant_id=tenant_a,
    )
    reader_pub_a = PrincipalContext(
        user_id="t2_pub_a",
        role=RoleType.ENGINEER,
        allowed_scopes=["public_eng"],
        tenant_id=tenant_a,
    )
    reader_exec_a = PrincipalContext(
        user_id="t2_exec_a",
        role=RoleType.ENGINEER,
        allowed_scopes=["exec_restricted"],
        tenant_id=tenant_a,
    )
    ingest_b = PrincipalContext(
        user_id="t2_ingest_b",
        role=RoleType.ENGINEER,
        allowed_scopes=["public_eng", "system:connector_ingest"],
        tenant_id=tenant_b,
    )
    q_vec = _unit_vec(768, 0)

    try:
        # 750 common-word distractors so naive LIMIT 600 TID order would starve late rare rows.
        batch_chunks: list[DocChunkRecord] = []
        for idx in range(750):
            batch_chunks.append(
                DocChunkRecord(
                    chunk_id=uuid4(),
                    tenant_id=tenant_a,
                    domain_id=domain_id,
                    doc_id=f"common-noise-{idx}",
                    doc_title=f"Operational Service Guide {idx}",
                    source_uri=f"confluence://noise/{idx}",
                    market_scope=DocumentScope.ENTERPRISE_DOC,
                    published_date=date(2025, 1, 10),
                    authority_weight=1.0,
                    section_heading="Service Policy",
                    contextual_header="[confluence | Service Guide]",
                    verbatim_content=(
                        "Standard service deployment policy and operational checklist."
                    ),
                    metadata_json={},
                    allowed_scopes=["public_eng"],
                    embedding=_unit_vec(768, 10 + (idx % 12)),
                    source_type="confluence",
                    chunk_ordinal=0,
                )
            )

        # Target 1: Title-only + compound tokens (query words absent from body!)
        title_only = DocChunkRecord(
            chunk_id=uuid4(),
            tenant_id=tenant_a,
            domain_id=domain_id,
            doc_id="t2-title-only",
            doc_title="TrafficEscrow SOC2 Failover",
            source_uri="confluence://t2-title-only",
            market_scope=DocumentScope.ENTERPRISE_DOC,
            published_date=date(2025, 5, 1),
            authority_weight=1.0,
            section_heading="Runbook",
            contextual_header="[confluence | Runbook]",
            verbatim_content="Verify standby replica health before cutover.",
            metadata_json={},
            allowed_scopes=["public_eng"],
            embedding=_unit_vec(768, 200),
            source_type="confluence",
            chunk_ordinal=0,
        )

        # Target 2: Rare anchor inserted AFTER 750 common distractors (must survive LIMIT!)
        rare_late = DocChunkRecord(
            chunk_id=uuid4(),
            tenant_id=tenant_a,
            domain_id=domain_id,
            doc_id="t2-rare-late",
            doc_title="Operational Service Guide Late",
            source_uri="confluence://t2-rare-late",
            market_scope=DocumentScope.ENTERPRISE_DOC,
            published_date=date(2025, 5, 2),
            authority_weight=1.0,
            section_heading="Token TTL",
            contextual_header="[confluence | Token TTL]",
            verbatim_content=(
                "Standard service policy requires auth_token_ttl and quicksilver_nonce_77."
            ),
            metadata_json={},
            allowed_scopes=["public_eng"],
            embedding=_unit_vec(768, 201),
            source_type="confluence",
            chunk_ordinal=0,
        )

        # Target 3: exec_restricted secret term (must NEVER leak df or rows to public_eng)
        secret_exec = DocChunkRecord(
            chunk_id=uuid4(),
            tenant_id=tenant_a,
            domain_id=domain_id,
            doc_id="t2-secret-exec",
            doc_title="ProjectFalcon Confidential",
            source_uri="confluence://t2-secret-exec",
            market_scope=DocumentScope.ENTERPRISE_DOC,
            published_date=date(2025, 5, 3),
            authority_weight=2.0,
            section_heading="M&A",
            contextual_header="[confluence | M&A]",
            verbatim_content="ProjectFalcon uses obsidian_vault_999 acquisition escrow.",
            metadata_json={},
            allowed_scopes=["exec_restricted"],
            embedding=q_vec,
            source_type="confluence",
            chunk_ordinal=0,
        )

        # Tenant B isolation row with same domain_id
        tenant_b_row = dataclasses.replace(
            title_only,
            chunk_id=uuid4(),
            tenant_id=tenant_b,
            doc_id="t2-tenant-b",
        )

        with mgr.scoped_transaction(ingest_a, enable_hnsw_iterative_scan=False) as conn:
            pg_repo.upsert_doc_chunks_copy_batch(
                conn, [*batch_chunks, title_only, rare_late, secret_exec]
            )
        with mgr.scoped_transaction(ingest_b, enable_hnsw_iterative_scan=False) as conn:
            pg_repo.upsert_doc_chunks_copy_batch(conn, [tenant_b_row])

        with psycopg.connect(settings.db_admin_url, autocommit=True) as adm:
            adm.execute("ANALYZE doc_chunk_lexical;")
            adm.execute("ANALYZE doc_term_stats;")
            adm.execute("ANALYZE doc_corpus_stats;")

        with mgr.scoped_transaction(reader_pub_a) as conn:
            # 1. Cross-scope zero-inference check on doc_corpus_stats & doc_term_stats
            pub_stats = fetch_visible_corpus_term_stats(
                conn, domain_id, ["service", "obsidian", "projectfalcon"]
            )
            assert pub_stats is not None
            assert pub_stats.n_docs == 752  # excludes exec_restricted & tenant_b!
            assert pub_stats.df_by_stem.get(pub_stats.stem_by_raw["obsidian"], 0) == 0

            # 2. Normal-query title-only + compound-token match (no explicit title_query!)
            title_pool = pg_repo.fetch_agentic_candidate_pool(
                conn,
                domain_id,
                q_vec,
                ["traffic escrow SOC 2"],
                vec_limit=10,
                per_probe_limit=20,
            )
            title_ids = {rec.doc_id: f_rk for rec, _cos, f_rk in title_pool if f_rk > 0}
            assert "t2-title-only" in title_ids
            assert "t2-secret-exec" not in {rec.doc_id for rec, _, _ in title_pool}
            assert "t2-tenant-b" not in {rec.doc_id for rec, _, _ in title_pool}

            # 3. Rare-term survival under 750 common-word distractors (LIMIT=200)
            rare_pool = pg_repo.fetch_agentic_candidate_pool(
                conn,
                domain_id,
                q_vec,
                ["service policy auth token ttl quicksilver_nonce_77"],
                vec_limit=10,
                per_probe_limit=20,
                fts_gin_scan_limit=200,
            )
            rare_lex_ids = {rec.doc_id: f_rk for rec, _cos, f_rk in rare_pool if f_rk > 0}
            assert "t2-rare-late" in rare_lex_ids
            assert rare_lex_ids["t2-rare-late"] == 1

            # 4. EXPLAIN check: Index Scan on doc_chunk_lexical (0 Seq Scan)
            conn.execute("SET LOCAL enable_seqscan = off;")
            plan_row = conn.execute(
                """
                EXPLAIN (FORMAT JSON)
                SELECT chunk_id
                FROM doc_chunk_lexical
                WHERE domain_id = %s AND title_fts @@ to_tsquery('english', 'trafficescrow')
                LIMIT 20;
                """,
                (domain_id,),
            ).fetchone()
            plan_txt = json.dumps(plan_row[0]) if plan_row else ""
            assert "idx_doc_chunk_lexical_title_fts" in plan_txt
            assert "Seq Scan" not in plan_txt

            # 5. list_docs_by_metadata compound title match
            meta_docs = pg_repo.list_docs_by_metadata(conn, domain_id, title_query="traffic escrow")
            assert [d.doc_id for d in meta_docs] == ["t2-title-only"]

        with mgr.scoped_transaction(reader_exec_a) as conn:
            exec_stats = fetch_visible_corpus_term_stats(conn, domain_id, ["obsidian"])
            assert exec_stats is not None and exec_stats.n_docs == 1
            assert exec_stats.df_by_stem.get(exec_stats.stem_by_raw["obsidian"], 0) == 1

        # 6. <60s purge clears doc_chunk_lexical + decrements doc_term_stats & doc_corpus_stats
        with mgr.scoped_transaction(ingest_a) as conn:
            purge_counts = pg_repo.purge_domain_artifacts(conn, domain_id, doc_id="t2-rare-late")
            assert purge_counts["doc_chunks"] == 1
            assert purge_counts["doc_chunk_lexical"] == 1
        with mgr.scoped_transaction(reader_pub_a) as conn:
            post_purge = fetch_visible_corpus_term_stats(conn, domain_id, ["quicksilver"])
            assert post_purge is not None and post_purge.n_docs == 751
            assert post_purge.df_by_stem.get(post_purge.stem_by_raw["quicksilver"], 0) == 0
    finally:
        _cleanup_tenant(settings.db_admin_url, tenant_a)
        _cleanup_tenant(settings.db_admin_url, tenant_b)


def test_hop1_second_slot_preserves_top_dense_chunk_and_bm25_cap_exceeds_300() -> None:
    """Slot-2 selection preserves semantic peak when lexical chunks tie; BM25 cap >= 450."""
    from context_scout.agents.workflow_pkg.agentic_followup_helpers import (
        build_best_dense_chunk_by_doc,
        fill_hop1_second_slot_pass,
    )
    from context_scout.db.repos.pg_lexical_bm25 import (
        VisibleCorpusStats,
        build_bm25_lexical_ctes_and_params,
    )

    tid = uuid4()
    c_lex0 = DocChunkRecord(
        chunk_id=UUID(int=1),
        tenant_id=tid,
        domain_id="d_div",
        doc_id="doc-a",
        doc_title="Doc A",
        source_uri="confluence://doc-a",
        market_scope=None,
        published_date=date(2025, 1, 1),
        authority_weight=1.0,
        section_heading="Intro",
        contextual_header="[confluence | Doc A]",
        verbatim_content="Intro mention",
        metadata_json={},
        allowed_scopes=["public_eng"],
        embedding=[1.0],
        source_type="confluence",
        chunk_ordinal=0,
    )
    c_lex1 = dataclasses.replace(c_lex0, chunk_id=UUID(int=2), chunk_ordinal=1)
    c_dense_ans = dataclasses.replace(c_lex0, chunk_id=UUID(int=3), chunk_ordinal=8)
    cos_by_id = {c_lex0.chunk_id: 0.77, c_lex1.chunk_id: 0.71, c_dense_ans.chunk_id: 0.94}
    scored = {c_lex0.chunk_id: c_lex0}
    per_doc = {"doc-a": 1}
    best_dense = build_best_dense_chunk_by_doc([c_lex0, c_lex1, c_dense_ans], cos_by_id)
    fill_hop1_second_slot_pass(
        hop1_rrf_pool=[c_lex0, c_lex1, c_dense_ans],
        scored_chunks=scored,
        per_doc_hop1=per_doc,
        best_dense_by_doc=best_dense,
        rerank_cap=10,
    )
    assert c_dense_ans.chunk_id in scored
    assert c_lex1.chunk_id not in scored

    stats = VisibleCorpusStats(
        n_docs=1000,
        avg_body_dl=100.0,
        avg_title_dl=10.0,
        df_by_stem={"isv": 100, "decemb": 50, "pilot": 200, "vendor": 300},
        idf_by_stem={"isv": 3.0, "decemb": 4.0, "pilot": 1.5, "vendor": 1.2},
        stem_by_raw={"isv": "isv", "december": "decemb", "pilot": "pilot", "vendor": "vendor"},
    )
    built = build_bm25_lexical_ctes_and_params(
        domain_id="d_div",
        probes=["ISV pilot vendor in December"],
        eff_title="",
        stats=stats,
        gin_cap=600,
        f_lim=45,
        stale_sql="AND NOT dcl.is_stale",
        scope_sql="AND dcl.allowed_scopes && %s",
        scope_params=[["public_eng"]],
        meta_sql="",
        meta_params=[],
        include_quorum_fts=True,
        extract_phrase_fn=lambda s: (False, s),
    )
    assert built is not None
    assert "WHERE ranked.doc_rn <= 2" in built[2]
    assert "LIMIT 90" in built[2]
    assert "SELECT chunk_id, 1 AS b_prio FROM _fts_mq_ids" in "\n".join(built[0])


def test_dense_primary_rrf_hop1_breadth_reserve_and_bm25_env_toggle(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Proves dense-primary RRF, ~180+ doc breadth under cap=200, and SCOUT_ENABLE_PG_BM25."""
    from context_scout.agents.workflow_pkg.agentic_followup_helpers import (
        compute_pool_rrf,
        select_hop1_breadth_and_second_slots,
    )
    from context_scout.db.repos.pg_lexical_bm25 import is_pg_bm25_enabled

    assert is_pg_bm25_enabled() is True
    monkeypatch.setenv("SCOUT_ENABLE_PG_BM25", "0")
    assert is_pg_bm25_enabled() is False
    monkeypatch.delenv("SCOUT_ENABLE_PG_BM25", raising=False)
    assert is_pg_bm25_enabled() is True

    tid = uuid4()

    def _mk(doc_id: str, idx: int) -> DocChunkRecord:
        return DocChunkRecord(
            chunk_id=UUID(int=idx),
            tenant_id=tid,
            domain_id="d_rrf",
            doc_id=doc_id,
            doc_title=f"Title {doc_id}",
            source_uri=f"confluence://{doc_id}",
            market_scope=None,
            published_date=date(2025, 1, 1),
            authority_weight=1.0,
            section_heading="Body",
            contextual_header=f"[confluence | {doc_id}]",
            verbatim_content=f"Body {doc_id}",
            metadata_json={},
            allowed_scopes=["public_eng"],
            embedding=[1.0],
            source_type="confluence",
            chunk_ordinal=0,
        )

    # 150 dense-only docs + 90 lexical-only docs (0 overlap) + 1 dual hit at top
    dense_docs = [_mk(f"dense-{i:03d}", 100 + i) for i in range(150)]
    lex_docs = [_mk(f"lex-{i:03d}", 500 + i) for i in range(90)]
    chunks = [*dense_docs, *lex_docs]
    cos_by_id = {c.chunk_id: 0.90 - i * 0.002 for i, c in enumerate(dense_docs)}
    fts_by_id = {c.chunk_id: i + 1 for i, c in enumerate(lex_docs)}
    scores = compute_pool_rrf(chunks, cos_by_id, fts_by_id)
    assert all(0.0 <= v <= 1.0 for v in scores.values())
    # Dense rank #120 (zero lex) must outrank weak lex-only tail #85 (zero cos)
    assert scores[dense_docs[119].chunk_id] > scores[lex_docs[84].chunk_id]

    # Add second chunk on top 25 dense docs; Pass 2 must cap pre-breadth 2nd slots at <= 12
    multi_chunks = [
        dataclasses.replace(dense_docs[i], chunk_id=UUID(int=900 + i), chunk_ordinal=1)
        for i in range(25)
    ]
    for i, mc in enumerate(multi_chunks):
        cos_by_id[mc.chunk_id] = 0.89 - i * 0.002
    all_chunks = [*chunks, *multi_chunks]
    scores_all = compute_pool_rrf(all_chunks, cos_by_id, fts_by_id)
    sorted_all = sorted(all_chunks, key=lambda c: scores_all[c.chunk_id], reverse=True)
    scored: dict[UUID, DocChunkRecord] = {}
    per_doc: dict[str, int] = {}
    select_hop1_breadth_and_second_slots(
        hop1_all=all_chunks,
        hop1_sorted_all=sorted_all,
        hop1_rrf_pool=sorted_all[:220],
        scored_chunks=scored,
        per_doc_hop1=per_doc,
        cos_by_id=cos_by_id,
        fts_rank_by_id=fts_by_id,
        rerank_cap=200,
    )
    assert len(scored) == 200
    assert len(per_doc) >= 185
    assert sum(1 for c in scored.values() if fts_by_id.get(c.chunk_id, -1) > 0) >= 35
    assert dense_docs[144].chunk_id in scored
