"""Create concurrent GIN and B-tree indexes for whole_documents.

Revision ID: 0039_whole_documents_conc_idx
Revises: 0038_whole_documents_force_rls
Create Date: 2027-01-01
"""

from __future__ import annotations

from collections.abc import Sequence

from alembic import op

revision: str = "0039_whole_documents_conc_idx"
down_revision: str | Sequence[str] | None = "0038_whole_documents_force_rls"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

_CONCURRENT_INDEX_DDL: tuple[str, ...] = (
    "CREATE INDEX CONCURRENTLY IF NOT EXISTS idx_whole_documents_body_fts "
    "ON whole_documents USING GIN (body_fts);",
    "CREATE INDEX CONCURRENTLY IF NOT EXISTS idx_whole_documents_scopes "
    "ON whole_documents USING GIN (allowed_scopes);",
    "CREATE INDEX CONCURRENTLY IF NOT EXISTS idx_whole_documents_tenant_domain_src "
    "ON whole_documents (tenant_id, domain_id, source_type);",
)

_INDEX_NAMES: tuple[str, ...] = (
    "idx_whole_documents_body_fts",
    "idx_whole_documents_scopes",
    "idx_whole_documents_tenant_domain_src",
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
