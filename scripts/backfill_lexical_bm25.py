#!/usr/bin/env python3
"""Tier 2 companion backfill + ephemeral-role (:54330) Layer A/B funnel runner."""

from __future__ import annotations

import argparse
import json
import os
import secrets
import sys
import time
from pathlib import Path
from typing import Any, Literal
from urllib.parse import quote, urlparse, urlunparse
from uuid import UUID

import psycopg
from psycopg import sql as pg_sql

from context_scout.config import ScoutSettings
from context_scout.db.migrations_runner import run_alembic_upgrade
from context_scout.db.repos.pg_lexical_bm25 import (
    canonicalize_scopes,
    expand_text_for_tsvector,
)
from context_scout.evals.enterprise_rag_bench.bench_db import (
    check_hnsw_768_index_state,
    create_bench_rls_manager,
)
from context_scout.evals.enterprise_rag_bench.evaluator import (
    BenchQueryCase,
    evaluate_layer_a_with_breakdown,
)
from context_scout.evals.enterprise_rag_bench.fast_loop_subsets import (
    ALIGNED_AGENTIC_MAX_CHUNKS,
    ALIGNED_AGENTIC_TOP_DOCS,
    build_agentic_doc_retriever,
    build_bench_reranker,
    build_live_mlx_complete_fn,
    select_stratified_erb_dev50,
)
from context_scout.evals.enterprise_rag_bench.hf_runner import (
    BENCH_TENANT_ID,
    SubsetLabel,
    download_enterprise_rag_bench,
    load_and_lock_questions,
    release_accelerator_memory,
    run_layer_b_live_eval,
    run_oracle_and_layer_a,
)
from context_scout.mcp_servers.common import PostgresScoutGraphAdapter
from context_scout.retrieval.embedder import LocalSemanticEmbedder
from context_scout.schemas.contracts import PrincipalContext, RoleType

EPHEMERAL_TIER2_APP_ROLE = "scout_tier2_bench_app"

_COMPANION_INDEXES: tuple[tuple[str, str], ...] = (
    (
        "idx_doc_chunk_lexical_body_fts",
        "CREATE INDEX CONCURRENTLY IF NOT EXISTS idx_doc_chunk_lexical_body_fts "
        "ON doc_chunk_lexical USING GIN (body_fts);",
    ),
    (
        "idx_doc_chunk_lexical_title_fts",
        "CREATE INDEX CONCURRENTLY IF NOT EXISTS idx_doc_chunk_lexical_title_fts "
        "ON doc_chunk_lexical USING GIN (title_fts);",
    ),
    (
        "idx_doc_chunk_lexical_scopes",
        "CREATE INDEX CONCURRENTLY IF NOT EXISTS idx_doc_chunk_lexical_scopes "
        "ON doc_chunk_lexical USING GIN (allowed_scopes);",
    ),
    (
        "idx_doc_term_stats_lookup",
        "CREATE INDEX CONCURRENTLY IF NOT EXISTS idx_doc_term_stats_lookup "
        "ON doc_term_stats (tenant_id, domain_id, term);",
    ),
    (
        "idx_doc_term_stats_scopes",
        "CREATE INDEX CONCURRENTLY IF NOT EXISTS idx_doc_term_stats_scopes "
        "ON doc_term_stats USING GIN (allowed_scopes);",
    ),
    (
        "idx_doc_corpus_stats_scopes",
        "CREATE INDEX CONCURRENTLY IF NOT EXISTS idx_doc_corpus_stats_scopes "
        "ON doc_corpus_stats USING GIN (allowed_scopes);",
    ),
)


def _create_ephemeral_app_role(bench_admin_url: str) -> str:
    """Provisions ephemeral NOBYPASSRLS INHERIT role and upgrades Alembic head."""
    pw = secrets.token_urlsafe(24)
    role_flags = "NOSUPERUSER NOCREATEDB NOCREATEROLE NOBYPASSRLS INHERIT"
    with psycopg.connect(bench_admin_url, autocommit=True) as conn:
        exists = conn.execute(
            "SELECT 1 FROM pg_roles WHERE rolname = %s;", (EPHEMERAL_TIER2_APP_ROLE,)
        ).fetchone()
        if exists is None:
            conn.execute(
                pg_sql.SQL(f"CREATE ROLE {{}} WITH LOGIN PASSWORD {{}} {role_flags};").format(
                    pg_sql.Identifier(EPHEMERAL_TIER2_APP_ROLE),
                    pg_sql.Literal(pw),
                )
            )
        else:
            conn.execute(
                pg_sql.SQL(f"ALTER ROLE {{}} WITH LOGIN PASSWORD {{}} {role_flags};").format(
                    pg_sql.Identifier(EPHEMERAL_TIER2_APP_ROLE),
                    pg_sql.Literal(pw),
                )
            )
    run_alembic_upgrade(
        bench_admin_url,
        target_revision="head",
        app_db_url=None,
        grant_iam_principals=(EPHEMERAL_TIER2_APP_ROLE,),
    )
    parsed = urlparse(bench_admin_url)
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or 54330
    return urlunparse(
        parsed._replace(
            netloc=f"{EPHEMERAL_TIER2_APP_ROLE}:{quote(pw, safe='')}@{host}:{port}",
        )
    )


def _drop_ephemeral_app_role(bench_admin_url: str) -> None:
    with psycopg.connect(bench_admin_url, autocommit=True) as conn:
        exists = conn.execute(
            "SELECT 1 FROM pg_roles WHERE rolname = %s;", (EPHEMERAL_TIER2_APP_ROLE,)
        ).fetchone()
        if exists is None:
            return
        ident = pg_sql.Identifier(EPHEMERAL_TIER2_APP_ROLE)
        for stmt in (
            "REVOKE ALL PRIVILEGES ON ALL TABLES IN SCHEMA public FROM {};",
            "REVOKE ALL PRIVILEGES ON ALL SEQUENCES IN SCHEMA public FROM {};",
            "REVOKE ALL PRIVILEGES ON ALL FUNCTIONS IN SCHEMA public FROM {};",
            "REVOKE ALL PRIVILEGES ON SCHEMA public FROM {};",
            "DROP ROLE IF EXISTS {};",
        ):
            conn.execute(pg_sql.SQL(stmt).format(ident))


def _sanitize_pg(val: str) -> str:
    return val.replace("\x00", "")


def backfill_domain_lexical_bulk(
    bench_admin_url: str,
    *,
    domain_id: str,
    tenant_id: UUID,
    batch_size: int = 15_000,
    force_rebuild: bool = False,
) -> dict[str, Any]:
    """Zero-bloat bulk backfill of doc_chunk_lexical, doc_term_stats, and doc_corpus_stats."""
    t0 = time.perf_counter()
    hnsw_before = check_hnsw_768_index_state(bench_admin_url)
    if hnsw_before != (True, True):
        raise RuntimeError(f"idx_doc_chunks_halfvec_768 invalid before backfill: {hnsw_before}")

    with psycopg.connect(bench_admin_url) as conn:
        src_cnt_row = conn.execute(
            "SELECT COUNT(*) FROM doc_chunks WHERE tenant_id = %s AND domain_id = %s;",
            (tenant_id, domain_id),
        ).fetchone()
        lex_cnt_row = conn.execute(
            "SELECT COUNT(*) FROM doc_chunk_lexical WHERE tenant_id = %s AND domain_id = %s;",
            (tenant_id, domain_id),
        ).fetchone()
        stats_cnt_row = conn.execute(
            "SELECT COUNT(*) FROM doc_corpus_stats WHERE tenant_id = %s AND domain_id = %s;",
            (tenant_id, domain_id),
        ).fetchone()
        src_cnt = int(str((src_cnt_row or (0,))[0]))
        lex_cnt = int(str((lex_cnt_row or (0,))[0]))
        stats_cnt = int(str((stats_cnt_row or (0,))[0]))

    if not force_rebuild and src_cnt > 0 and lex_cnt == src_cnt and stats_cnt > 0:
        return {
            "skipped_already_backfilled": True,
            "doc_chunks": src_cnt,
            "doc_chunk_lexical": lex_cnt,
            "hnsw_valid": True,
        }

    # 1. Drop companion GIN/B-tree indexes on companion tables only (never doc_chunks!).
    with psycopg.connect(bench_admin_url, autocommit=True) as conn:
        for idx_name, _ddl in _COMPANION_INDEXES:
            conn.execute(f"DROP INDEX CONCURRENTLY IF EXISTS {idx_name};")

    # 2. Clear domain rows on companion tables for zero-bloat single-shot load.
    with psycopg.connect(bench_admin_url) as conn:
        conn.execute(
            "DELETE FROM doc_term_stats WHERE tenant_id = %s AND domain_id = %s;",
            (tenant_id, domain_id),
        )
        conn.execute(
            "DELETE FROM doc_corpus_stats WHERE tenant_id = %s AND domain_id = %s;",
            (tenant_id, domain_id),
        )
        conn.execute(
            "DELETE FROM doc_chunk_lexical WHERE tenant_id = %s AND domain_id = %s;",
            (tenant_id, domain_id),
        )
        conn.commit()

    # 3. Stream doc_chunks via keyset pagination and COPY into doc_chunk_lexical.
    loaded = 0
    last_cid: UUID | None = None
    step = max(1_000, int(batch_size))
    with (
        psycopg.connect(bench_admin_url) as read_conn,
        psycopg.connect(bench_admin_url) as write_conn,
    ):
        write_conn.execute("SET synchronous_commit = off;")
        while True:
            if last_cid is None:
                rows = read_conn.execute(
                    """
                    SELECT chunk_id, doc_title, section_heading, contextual_header,
                           verbatim_content, allowed_scopes, source_type, published_date,
                           authority_weight, is_stale, is_low_signal
                    FROM doc_chunks
                    WHERE tenant_id = %s AND domain_id = %s
                    ORDER BY chunk_id ASC
                    LIMIT %s;
                    """,
                    (tenant_id, domain_id, step),
                ).fetchall()
            else:
                rows = read_conn.execute(
                    """
                    SELECT chunk_id, doc_title, section_heading, contextual_header,
                           verbatim_content, allowed_scopes, source_type, published_date,
                           authority_weight, is_stale, is_low_signal
                    FROM doc_chunks
                    WHERE tenant_id = %s AND domain_id = %s AND chunk_id > %s
                    ORDER BY chunk_id ASC
                    LIMIT %s;
                    """,
                    (tenant_id, domain_id, last_cid, step),
                ).fetchall()
            if not rows:
                break

            with write_conn.cursor() as cur:
                cur.execute(
                    """
                    CREATE TEMP TABLE IF NOT EXISTS _bk_lex_stage (
                        chunk_id UUID NOT NULL,
                        tenant_id UUID NOT NULL,
                        domain_id TEXT NOT NULL,
                        allowed_scopes TEXT[] NOT NULL,
                        source_type TEXT NOT NULL,
                        published_date DATE,
                        authority_weight REAL NOT NULL,
                        is_stale BOOLEAN NOT NULL,
                        is_low_signal BOOLEAN NOT NULL,
                        title_raw TEXT NOT NULL,
                        body_raw TEXT NOT NULL,
                        title_token_count BIGINT NOT NULL,
                        body_token_count BIGINT NOT NULL
                    ) ON COMMIT DROP;
                    """
                )
                cur.execute("TRUNCATE TABLE _bk_lex_stage;")
                with cur.copy(
                    """
                    COPY _bk_lex_stage (
                        chunk_id, tenant_id, domain_id, allowed_scopes, source_type,
                        published_date, authority_weight, is_stale, is_low_signal,
                        title_raw, body_raw, title_token_count, body_token_count
                    ) FROM STDIN
                    """
                ) as copy:
                    for r in rows:
                        cid = UUID(str(r[0]))
                        last_cid = cid
                        t_clean = _sanitize_pg(str(r[1] or ""))
                        s_clean = _sanitize_pg(str(r[2] or ""))
                        title_src = f"{t_clean} {s_clean}".strip()
                        body_src = (
                            f"{_sanitize_pg(str(r[3] or ''))} "
                            f"{_sanitize_pg(str(r[2] or ''))} "
                            f"{_sanitize_pg(str(r[4] or ''))}"
                        ).strip()
                        t_exp, t_cnt = expand_text_for_tsvector(title_src)
                        b_exp, b_cnt = expand_text_for_tsvector(body_src)
                        copy.write_row(
                            (
                                cid,
                                tenant_id,
                                domain_id,
                                list(r[5]) if isinstance(r[5], (list, tuple)) else [],
                                str(r[6] or "enterprise_doc"),
                                r[7],
                                float(str(r[8] or 1.0)),
                                bool(r[9]),
                                bool(r[10]),
                                t_exp,
                                b_exp,
                                t_cnt,
                                b_cnt,
                            )
                        )
                cur.execute(
                    """
                    INSERT INTO doc_chunk_lexical (
                        chunk_id, tenant_id, domain_id, allowed_scopes, source_type,
                        published_date, authority_weight, is_stale, is_low_signal,
                        title_fts, body_fts, title_token_count, body_token_count
                    )
                    SELECT
                        chunk_id, tenant_id, domain_id, allowed_scopes, source_type,
                        published_date, authority_weight, is_stale, is_low_signal,
                        to_tsvector('english', title_raw),
                        to_tsvector('english', body_raw),
                        title_token_count, body_token_count
                    FROM _bk_lex_stage;
                    """
                )
            write_conn.commit()
            loaded += len(rows)
            elapsed = max(0.1, time.perf_counter() - t0)
            rate = loaded / elapsed
            eta_s = max(0.0, (src_cnt - loaded) / max(1.0, rate))
            print(
                f"[BACKFILL] {loaded}/{src_cnt} chunks ({rate:.0f}/s, eta={eta_s:.0f}s)",
                flush=True,
            )

    # 4. Single-shot post-load aggregation into doc_corpus_stats & doc_term_stats (0 dead tuples).
    t_agg = time.perf_counter()
    with psycopg.connect(bench_admin_url) as conn:
        conn.execute("SET work_mem = '512MB';")
        scope_groups = conn.execute(
            """
            SELECT allowed_scopes,
                   COUNT(*)::bigint AS cnt,
                   COALESCE(SUM(body_token_count), 0)::bigint AS tot_body,
                   COALESCE(SUM(title_token_count), 0)::bigint AS tot_title
            FROM doc_chunk_lexical
            WHERE tenant_id = %s
              AND domain_id = %s
              AND NOT is_stale
              AND NOT is_low_signal
              AND authority_weight > 0.0
            GROUP BY allowed_scopes;
            """,
            (tenant_id, domain_id),
        ).fetchall()

        merged_corp: dict[str, tuple[list[str], int, int, int]] = {}
        distinct_raw_scopes: list[tuple[list[str], str, list[str]]] = []
        for raw_sc, cnt, b_sum, t_sum in scope_groups:
            raw_list = [str(s) for s in raw_sc] if isinstance(raw_sc, (list, tuple)) else []
            sig, norm_list = canonicalize_scopes(raw_list)
            distinct_raw_scopes.append((raw_list, sig, norm_list))
            prev = merged_corp.get(sig)
            if prev is None:
                merged_corp[sig] = (norm_list, int(str(cnt)), int(str(b_sum)), int(str(t_sum)))
            else:
                merged_corp[sig] = (
                    prev[0],
                    prev[1] + int(str(cnt)),
                    prev[2] + int(str(b_sum)),
                    prev[3] + int(str(t_sum)),
                )

        with conn.cursor() as cur:
            cur.executemany(
                """
                INSERT INTO doc_corpus_stats (
                    tenant_id, domain_id, scope_signature, allowed_scopes,
                    chunk_count, total_body_tokens, total_title_tokens
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s);
                """,
                [
                    (tenant_id, domain_id, sig, norm_s, cnt, b_sum, t_sum)
                    for sig, (norm_s, cnt, b_sum, t_sum) in sorted(merged_corp.items())
                ],
            )
        conn.commit()

        # Aggregate doc_term_stats per canonical scope_signature (0 dead tuples).
        by_sig_raw: dict[str, tuple[list[str], list[list[str]]]] = {}
        for raw_list, sig, norm_list in distinct_raw_scopes:
            if sig not in by_sig_raw:
                by_sig_raw[sig] = (norm_list, [raw_list])
            else:
                by_sig_raw[sig][1].append(raw_list)

        for sig, (norm_list, raw_variants) in sorted(by_sig_raw.items()):
            print(f"[BACKFILL] Aggregating doc_term_stats for scope_sig={sig[:12]}...", flush=True)
            if len(raw_variants) == 1:
                scope_match_sql = "dcl.allowed_scopes = %s::text[]"
                scope_match_param: Any = raw_variants[0]
            else:
                scope_match_sql = "dcl.allowed_scopes = ANY(%s)"
                scope_match_param = raw_variants
            conn.execute(
                f"""
                INSERT INTO doc_term_stats (
                    tenant_id, domain_id, scope_signature, term, allowed_scopes, doc_freq
                )
                SELECT dcl.tenant_id,
                       dcl.domain_id,
                       %s,
                       u.lexeme,
                       %s::text[],
                       COUNT(*)::bigint
                FROM doc_chunk_lexical dcl
                CROSS JOIN LATERAL (
                    SELECT DISTINCT lexeme
                    FROM (
                        SELECT lexeme FROM unnest(dcl.body_fts)
                        UNION ALL
                        SELECT lexeme FROM unnest(dcl.title_fts)
                    ) t
                ) u
                WHERE dcl.tenant_id = %s
                  AND dcl.domain_id = %s
                  AND {scope_match_sql}
                  AND NOT dcl.is_stale
                  AND NOT dcl.is_low_signal
                  AND dcl.authority_weight > 0.0
                GROUP BY dcl.tenant_id, dcl.domain_id, u.lexeme;
                """,
                (sig, norm_list, tenant_id, domain_id, scope_match_param),
            )
            conn.commit()
    agg_sec = round(time.perf_counter() - t_agg, 2)

    # 5. Recreate companion indexes CONCURRENTLY + ANALYZE.
    t_idx = time.perf_counter()
    with psycopg.connect(bench_admin_url, autocommit=True) as conn:
        conn.execute("SET maintenance_work_mem = '3GB';")
        conn.execute("SET max_parallel_maintenance_workers = 4;")
        for idx_name, ddl in _COMPANION_INDEXES:
            print(f"[BACKFILL] Creating {idx_name}...", flush=True)
            conn.execute(ddl)
        conn.execute("ANALYZE doc_chunk_lexical;")
        conn.execute("ANALYZE doc_term_stats;")
        conn.execute("ANALYZE doc_corpus_stats;")
    idx_sec = round(time.perf_counter() - t_idx, 2)

    hnsw_after = check_hnsw_768_index_state(bench_admin_url)
    if hnsw_after != (True, True):
        raise RuntimeError(f"idx_doc_chunks_halfvec_768 corrupted after backfill: {hnsw_after}")

    from context_scout.db.rls_catalog_audit import audit_rls_catalog

    audit_code, audit_msgs = audit_rls_catalog(bench_admin_url)
    if audit_code != 0:
        raise RuntimeError("RLS catalog audit failed on bench DB: " + "; ".join(audit_msgs))

    return {
        "skipped_already_backfilled": False,
        "doc_chunks_source": src_cnt,
        "doc_chunk_lexical_loaded": loaded,
        "agg_seconds": agg_sec,
        "index_build_seconds": idx_sec,
        "total_seconds": round(time.perf_counter() - t0, 2),
        "hnsw_valid": True,
        "rls_audit": audit_msgs,
    }


def run_sanity_5q_layer_a(
    *,
    bench_app_url: str,
    cache_dir: Path,
    domain_id: str,
) -> dict[str, Any]:
    """Runs fast 5-query sanity check without mutating erb_512k_layer_a ledgers."""
    mgr = create_bench_rls_manager(bench_app_url, use_pool=True)
    eval_p = PrincipalContext(
        user_id="bench_sanity5q",
        role=RoleType.ENGINEER,
        allowed_scopes=["public_eng", "public_docs"],
        tenant_id=BENCH_TENANT_ID,
    )
    q_parquet, _ = download_enterprise_rag_bench(cache_dir)
    questions, manifest = load_and_lock_questions(
        q_parquet, cache_dir / "split_manifest_30_70.json"
    )
    dev50 = select_stratified_erb_dev50(
        [q for q in questions if q.query_id in set(manifest.dev_ids)],
        test_ids=manifest.test_ids,
        manifest_path=cache_dir / "split_manifest_erb_dev50.json",
    )[:5]
    q_cache_path = cache_dir / "query_vecs_dev.json"
    cached_qvecs: dict[str, list[float]] = json.loads(q_cache_path.read_text(encoding="utf-8"))
    q_sub_cache_path = cache_dir / "subquery_vecs_dev.json"
    cached_subvecs: dict[str, list[float]] = (
        json.loads(q_sub_cache_path.read_text(encoding="utf-8"))
        if q_sub_cache_path.is_file()
        else {}
    )
    sub_embedder: LocalSemanticEmbedder | None = None

    def _sub_batch(texts: list[str]) -> list[list[float]]:
        nonlocal sub_embedder
        missing = [t for t in texts if t not in cached_subvecs]
        if missing:
            if sub_embedder is None:
                sub_embedder = LocalSemanticEmbedder(model_id="google/embeddinggemma-2")
            for t, v in zip(missing, sub_embedder.embed_batch(missing, is_query=True), strict=True):
                cached_subvecs[t] = list(v)
        return [list(cached_subvecs[t]) for t in texts]

    def _sub_fn(text: str) -> list[float]:
        return _sub_batch([text])[0]

    _sub_fn.embed_batch = _sub_batch  # type: ignore[attr-defined]
    reranker = build_bench_reranker()
    llm_fn = build_live_mlx_complete_fn(domain_id=domain_id, principal=eval_p)
    adapter = PostgresScoutGraphAdapter(mgr, ScoutSettings(db_app_url=bench_app_url))
    ag_ret = build_agentic_doc_retriever(
        repo=adapter,
        reranker=reranker,
        embed_fn=_sub_fn,
        max_hops=3,
        llm_complete_fn=llm_fn,
    )
    cases = [
        BenchQueryCase(
            query_id=q.query_id,
            category=q.category,
            query=q.query,
            gold_doc_ids=q.gold_doc_ids,
            query_embedding=cached_qvecs[q.query],
            expected_abstain=q.expected_abstain,
        )
        for q in dev50
    ]
    stage_rankings_by_qid: dict[str, dict[str, list[str]]] = {}
    doc_scores_by_qid: dict[str, dict[str, float]] = {}
    latencies: list[float] = []

    def _ag_fn(case: BenchQueryCase) -> tuple[list[str], float, int]:
        res = ag_ret.retrieve(
            principal=eval_p,
            domain_id=domain_id,
            query=case.query,
            query_embedding=list(case.query_embedding),
            top_docs=ALIGNED_AGENTIC_TOP_DOCS,
            max_chunks_total=ALIGNED_AGENTIC_MAX_CHUNKS,
        )
        latencies.append(res.latency_ms)
        stage_rankings_by_qid[case.query_id] = {
            k: list(v) for k, v in (res.stage_doc_rankings or {}).items()
        }
        doc_scores_by_qid[case.query_id] = dict(res.doc_scores or {})
        leaks = sum(
            1
            for ch in res.chunks
            if ch.tenant_id != eval_p.tenant_id
            or not set(ch.allowed_scopes).intersection(eval_p.allowed_scopes)
        )
        top_sc = max(res.doc_scores.values()) if res.doc_scores else 0.0
        return res.ranked_doc_ids, top_sc, leaks

    from context_scout.db.repositories import PostgresRLSRepository

    try:
        rep, _ = evaluate_layer_a_with_breakdown(
            conn_mgr=mgr,
            pg_repo=PostgresRLSRepository(),
            principal=eval_p,
            domain_id=domain_id,
            cases=cases,
            reranker=reranker,
            subquery_embed_fn=_sub_fn,
            agentic_retrieve_fn=_ag_fn,
            stage_rankings_by_query_id=stage_rankings_by_qid,
            doc_scores_by_query_id=doc_scores_by_qid,
        )
    finally:
        mgr.close()
        release_accelerator_memory()
    return {
        "queries": rep.total_queries,
        "r_at_10": rep.doc_recall_at_10,
        "r_at_20": rep.doc_recall_at_20,
        "stage_recalls": rep.stage_recalls,
        "acl_leaks": rep.cross_tenant_or_acl_leaks,
        "latencies_ms": [round(x, 1) for x in latencies],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Tier 2 :54330 backfill & ephemeral funnel CLI")
    parser.add_argument(
        "action",
        choices=(
            "backfill",
            "sanity-5q",
            "dev50-layer-a",
            "dev150-layer-a",
            "dev50-layer-b",
            "dev150-layer-b",
            "test350-layer-a",
            "test350-layer-b",
            "multihop-160",
            "multihop-dev40",
        ),
    )
    parser.add_argument("--bench-admin-url", default=None)
    parser.add_argument("--domain-id", default="bench_redwood_512k")
    parser.add_argument("--batch-size", type=int, default=15_000)
    parser.add_argument("--force-rebuild", action="store_true")
    parser.add_argument("--cache-dir", type=Path, default=Path(".cache/context_scout/benchmarks"))
    parser.add_argument("--run-tag", default=None)
    parser.add_argument("--layer-a-cache-tag", default=None)
    parser.add_argument("--base-model-id", default=None)
    parser.add_argument("--pr", default="Tier-2")
    parser.add_argument("--why", default=None)
    parser.add_argument("--verdict", default=None)
    args = parser.parse_args(argv)

    if args.pr:
        os.environ["SCOUT_BENCH_PR"] = str(args.pr).strip()
    if args.why:
        os.environ["SCOUT_BENCH_WHY"] = str(args.why).strip()
    if args.verdict:
        os.environ["SCOUT_BENCH_VERDICT"] = str(args.verdict).strip()
    if args.base_model_id:
        os.environ["SCOUT_BENCH_BASE_MODEL_ID"] = str(args.base_model_id).strip()
    os.environ.setdefault("SCOUT_QUERY_STATEMENT_TIMEOUT_MS", "60000")

    repo_root = Path(__file__).resolve().parents[1]
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    from scripts.run_enterprise_scale_qualification import resolve_bench_db_url

    bench_admin_url = resolve_bench_db_url(
        args.bench_admin_url,
        env_var="SCOUT_BENCH_DB_ADMIN_URL",
        cli_flag="--bench-admin-url",
    )
    bench_app_url = _create_ephemeral_app_role(bench_admin_url)
    try:
        if args.action == "backfill":
            res = backfill_domain_lexical_bulk(
                bench_admin_url,
                domain_id=args.domain_id,
                tenant_id=BENCH_TENANT_ID,
                batch_size=args.batch_size,
                force_rebuild=args.force_rebuild,
            )
            print(json.dumps(res, indent=2))
            return 0
        if args.action == "sanity-5q":
            res = run_sanity_5q_layer_a(
                bench_app_url=bench_app_url,
                cache_dir=args.cache_dir,
                domain_id=args.domain_id,
            )
            print(json.dumps(res, indent=2))
            return 0
        if args.action in {"dev50-layer-a", "dev150-layer-a", "test350-layer-a"}:
            split_a: Literal["dev", "test"] = "test" if args.action == "test350-layer-a" else "dev"
            subset_a: SubsetLabel = "dev50" if args.action == "dev50-layer-a" else "full"
            res = run_oracle_and_layer_a(
                bench_app_url=bench_app_url,
                cache_dir=args.cache_dir,
                scale="512k",
                split=split_a,
                subset=subset_a,
                run_oracle=False,
                use_agentic_retriever=True,
                use_agentic_llm=True,
                run_tag=args.run_tag,
            )
            print(json.dumps(res, indent=2))
            return 0
        if args.action in {"multihop-160", "multihop-dev40"}:
            from context_scout.evals.multihop_external_eval import run_multihop_external_eval

            mh_subset: Literal["full", "dev40"] = (
                "full" if args.action == "multihop-160" else "dev40"
            )
            mh_tag = args.run_tag or (
                "v130_blind_mh160" if args.action == "multihop-160" else "mh_dev40"
            )
            res = run_multihop_external_eval(
                bench_admin_url=bench_admin_url,
                bench_app_url=bench_app_url,
                cache_dir=args.cache_dir / "multihop_rag",
                tag=mh_tag,
                subset=mh_subset,
                use_agentic_retriever=True,
                use_agentic_llm=True,
                reuse_layer_a_cache=bool(args.layer_a_cache_tag),
                layer_a_cache_tag=args.layer_a_cache_tag,
                run_layer_b=True,
                base_model_id=args.base_model_id,
            )
            print(json.dumps(res, indent=2))
            return 0
        split_b: Literal["dev", "test"] = "test" if args.action == "test350-layer-b" else "dev"
        subset_b: SubsetLabel = "dev50" if args.action == "dev50-layer-b" else "full"
        res = run_layer_b_live_eval(
            bench_app_url=bench_app_url,
            cache_dir=args.cache_dir,
            scale="512k",
            split=split_b,
            subset=subset_b,
            run_tag=args.run_tag,
            reuse_layer_a_cache=True,
            layer_a_cache_tag=args.layer_a_cache_tag,
        )
        print(json.dumps(res, indent=2))
        return 0
    finally:
        _drop_ephemeral_app_role(bench_admin_url)


if __name__ == "__main__":
    sys.exit(main())
