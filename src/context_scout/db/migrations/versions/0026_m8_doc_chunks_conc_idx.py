"""Create natural-key & title-FTS concurrent indexes; drop duplicate vec32 & body-trgm indexes.

Revision ID: 0026_m8_doc_chunks_conc_idx
Revises: 0025_m8_leakproof_fts_vec_swap
Create Date: 2026-11-30
"""

from __future__ import annotations

from collections.abc import Sequence

from alembic import op

revision: str = "0026_m8_doc_chunks_conc_idx"
down_revision: str | Sequence[str] | None = "0025_m8_leakproof_fts_vec_swap"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    with op.get_context().autocommit_block():
        op.execute("SET lock_timeout = '2s';")
        op.execute("SET statement_timeout = '600s';")
        op.execute(
            "CREATE INDEX CONCURRENTLY IF NOT EXISTS idx_doc_chunks_natural_lookup "
            "ON doc_chunks (tenant_id, domain_id, doc_id, chunk_ordinal);"
        )
        op.execute(
            "CREATE INDEX CONCURRENTLY IF NOT EXISTS idx_doc_chunks_title_fts "
            "ON doc_chunks USING GIN ("
            "to_tsvector('english', COALESCE(doc_title, '') || ' ' || "
            "COALESCE(section_heading, '')));"
        )
        op.execute("DROP INDEX CONCURRENTLY IF EXISTS idx_doc_chunks_vec;")
        op.execute("DROP INDEX CONCURRENTLY IF EXISTS idx_doc_chunks_trgm;")
        op.execute("RESET lock_timeout;")
        op.execute("RESET statement_timeout;")


def downgrade() -> None:
    with op.get_context().autocommit_block():
        op.execute("SET lock_timeout = '2s';")
        op.execute("SET statement_timeout = '600s';")
        op.execute(
            "CREATE INDEX CONCURRENTLY IF NOT EXISTS idx_doc_chunks_trgm "
            "ON doc_chunks USING GIN (verbatim_content gin_trgm_ops);"
        )
        op.execute(
            "CREATE INDEX CONCURRENTLY IF NOT EXISTS idx_doc_chunks_vec "
            "ON doc_chunks USING hnsw (embedding vector_cosine_ops);"
        )
        op.execute("DROP INDEX CONCURRENTLY IF EXISTS idx_doc_chunks_title_fts;")
        op.execute("DROP INDEX CONCURRENTLY IF EXISTS idx_doc_chunks_natural_lookup;")
        op.execute("RESET lock_timeout;")
        op.execute("RESET statement_timeout;")
