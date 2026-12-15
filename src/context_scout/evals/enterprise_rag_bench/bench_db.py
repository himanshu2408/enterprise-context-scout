"""Database connection, domain bootstrap, and HNSW index helpers for EnterpriseRAG-Bench."""

from __future__ import annotations

import time
from typing import Final
from uuid import UUID

import psycopg

from context_scout.db.session import PoolRole, RLSConnectionManager

BENCH_QUERY_STATEMENT_TIMEOUT_MS: Final[int] = 60_000


def check_hnsw_768_index_state(admin_url: str) -> tuple[bool, bool]:
    """Returns (exists, is_valid) for idx_doc_chunks_halfvec_768."""
    with psycopg.connect(admin_url) as conn:
        row = conn.execute(
            "SELECT i.indisvalid FROM pg_index i JOIN pg_class c ON c.oid = i.indexrelid "
            "WHERE c.relname = 'idx_doc_chunks_halfvec_768';"
        ).fetchone()
    return (False, False) if row is None else (True, bool(row[0]))


def ensure_bench_domain(admin_url: str, domain_id: str, tenant_id: UUID) -> None:
    """Ensures the isolated benchmark domain row exists in domain_packs."""
    with psycopg.connect(admin_url) as conn:
        conn.execute("SELECT set_config('app.tenant_id', %s, true);", (str(tenant_id),))
        conn.execute(
            "INSERT INTO domain_packs (tenant_id, domain_id, display_name, lora_adapter_id, "
            "primary_truth_source, freshness_half_life_days, config_json) VALUES "
            "(%s, %s, %s, %s, 'document', 365, '{}'::jsonb) "
            "ON CONFLICT (tenant_id, domain_id) DO NOTHING;",
            (tenant_id, domain_id, f"Bench {domain_id}", f"adapter_{domain_id}"),
        )
        conn.commit()


def fetch_ingested_doc_ids(admin_url: str, *, domain_id: str, tenant_id: UUID) -> set[str]:
    """Returns distinct doc_ids already persisted for resume."""
    with psycopg.connect(admin_url) as conn:
        conn.execute("SELECT set_config('app.tenant_id', %s, true);", (str(tenant_id),))
        rows = conn.execute(
            "SELECT DISTINCT doc_id FROM doc_chunks WHERE tenant_id = %s AND domain_id = %s;",
            (tenant_id, domain_id),
        ).fetchall()
    return {str(r[0]) for r in rows}


def drop_hnsw_768_index(admin_url: str) -> None:
    """Drops idx_doc_chunks_halfvec_768 concurrently before bulk ingestion."""
    with psycopg.connect(admin_url, autocommit=True) as conn:
        conn.execute("DROP INDEX CONCURRENTLY IF EXISTS idx_doc_chunks_halfvec_768;")


def rebuild_hnsw_768_index(admin_url: str, *, drop_invalid: bool) -> float:
    """Rebuilds idx_doc_chunks_halfvec_768 concurrently and returns elapsed seconds."""
    t0 = time.perf_counter()
    with psycopg.connect(admin_url, autocommit=True) as conn:
        if drop_invalid:
            conn.execute("DROP INDEX CONCURRENTLY IF EXISTS idx_doc_chunks_halfvec_768;")
        for stmt in (
            "SET maintenance_work_mem = '3GB';",
            "SET max_parallel_maintenance_workers = 4;",
            "CREATE INDEX CONCURRENTLY IF NOT EXISTS idx_doc_chunks_halfvec_768 ON doc_chunks "
            "USING hnsw ((embedding_halfvec::halfvec(768)) halfvec_cosine_ops) "
            "WITH (m = 24, ef_construction = 128) WHERE (vector_dims(embedding_halfvec) = 768);",
            "ANALYZE doc_chunks;",
        ):
            conn.execute(stmt)
    return round(time.perf_counter() - t0, 2)


def create_bench_rls_manager(
    bench_app_url: str,
    *,
    use_pool: bool = True,
    max_size: int = 8,
    statement_timeout_ms: int = BENCH_QUERY_STATEMENT_TIMEOUT_MS,
) -> RLSConnectionManager:
    """Builds a pooled RLSConnectionManager for benchmark queries."""
    return RLSConnectionManager(
        bench_app_url,
        use_pool=use_pool,
        pool_role=PoolRole.QUERY,
        max_size=max_size,
        statement_timeout_ms=statement_timeout_ms,
    )
