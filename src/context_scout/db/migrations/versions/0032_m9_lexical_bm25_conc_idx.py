"""Create concurrent GIN and B-tree indexes for lexical BM25 companion tables.

Revision ID: 0032_m9_lexical_bm25_conc_idx
Revises: 0031_m9_lexical_bm25_tables
Create Date: 2026-12-14
"""

from __future__ import annotations

from collections.abc import Sequence

from alembic import op

revision: str = "0032_m9_lexical_bm25_conc_idx"
down_revision: str | Sequence[str] | None = "0031_m9_lexical_bm25_tables"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

_CONCURRENT_INDEX_DDL: tuple[str, ...] = (
    "CREATE INDEX CONCURRENTLY IF NOT EXISTS idx_doc_chunk_lexical_body_fts "
    "ON doc_chunk_lexical USING GIN (body_fts);",
    "CREATE INDEX CONCURRENTLY IF NOT EXISTS idx_doc_chunk_lexical_title_fts "
    "ON doc_chunk_lexical USING GIN (title_fts);",
    "CREATE INDEX CONCURRENTLY IF NOT EXISTS idx_doc_chunk_lexical_scopes "
    "ON doc_chunk_lexical USING GIN (allowed_scopes);",
    "CREATE INDEX CONCURRENTLY IF NOT EXISTS idx_doc_chunk_lexical_tenant_domain "
    "ON doc_chunk_lexical (tenant_id, domain_id);",
    "CREATE INDEX CONCURRENTLY IF NOT EXISTS idx_doc_term_stats_lookup "
    "ON doc_term_stats (tenant_id, domain_id, term);",
    "CREATE INDEX CONCURRENTLY IF NOT EXISTS idx_doc_term_stats_scopes "
    "ON doc_term_stats USING GIN (allowed_scopes);",
    "CREATE INDEX CONCURRENTLY IF NOT EXISTS idx_doc_corpus_stats_scopes "
    "ON doc_corpus_stats USING GIN (allowed_scopes);",
)

_INDEX_NAMES: tuple[str, ...] = (
    "idx_doc_chunk_lexical_body_fts",
    "idx_doc_chunk_lexical_title_fts",
    "idx_doc_chunk_lexical_scopes",
    "idx_doc_chunk_lexical_tenant_domain",
    "idx_doc_term_stats_lookup",
    "idx_doc_term_stats_scopes",
    "idx_doc_corpus_stats_scopes",
)


def upgrade() -> None:
    with op.get_context().autocommit_block():
        op.execute("SET lock_timeout = '2s';")
        op.execute("SET statement_timeout = '600s';")
        for stmt in _CONCURRENT_INDEX_DDL:
            op.execute(stmt)
        op.execute("RESET lock_timeout;")
        op.execute("RESET statement_timeout;")


def downgrade() -> None:
    with op.get_context().autocommit_block():
        op.execute("SET lock_timeout = '2s';")
        op.execute("SET statement_timeout = '120s';")
        for idx_name in reversed(_INDEX_NAMES):
            op.execute(f"DROP INDEX CONCURRENTLY IF EXISTS {idx_name};")
        op.execute("RESET lock_timeout;")
        op.execute("RESET statement_timeout;")
