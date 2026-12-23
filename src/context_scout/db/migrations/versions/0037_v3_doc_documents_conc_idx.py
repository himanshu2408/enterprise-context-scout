"""Create generic concurrent GIN and B-tree indexes for doc_documents_v3.

Revision ID: 0037_v3_doc_documents_conc_idx
Revises: 0036_v3_doc_documents_rls
Create Date: 2026-12-23
"""

from __future__ import annotations

from collections.abc import Sequence

from alembic import op

revision: str = "0037_v3_doc_documents_conc_idx"
down_revision: str | Sequence[str] | None = "0036_v3_doc_documents_rls"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

_CONCURRENT_INDEX_DDL: tuple[str, ...] = (
    "CREATE INDEX CONCURRENTLY IF NOT EXISTS idx_doc_documents_v3_body_fts "
    "ON doc_documents_v3 USING GIN (body_fts);",
    "CREATE INDEX CONCURRENTLY IF NOT EXISTS idx_doc_documents_v3_scopes "
    "ON doc_documents_v3 USING GIN (allowed_scopes);",
    "CREATE INDEX CONCURRENTLY IF NOT EXISTS idx_doc_documents_v3_tenant_domain_src "
    "ON doc_documents_v3 (tenant_id, domain_id, source_type);",
)

_INDEX_NAMES: tuple[str, ...] = (
    "idx_doc_documents_v3_body_fts",
    "idx_doc_documents_v3_scopes",
    "idx_doc_documents_v3_tenant_domain_src",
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
