"""Add composite source_type btree index on doc_chunks and mark lower/btrim LEAKPROOF.

Revision ID: 0029_m8_source_type_idx
Revises: 0028_m8_leakproof_title_fts
Create Date: 2026-12-09
"""

from __future__ import annotations

from collections.abc import Sequence

from alembic import op

revision: str = "0029_m8_source_type_idx"
down_revision: str | Sequence[str] | None = "0028_m8_leakproof_title_fts"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    with op.get_context().autocommit_block():
        op.execute("SET lock_timeout = '2s';")
        op.execute("SET statement_timeout = '600s';")
        op.execute(
            """
            DO $$
            BEGIN
                IF COALESCE(
                    (SELECT rolsuper FROM pg_roles WHERE rolname = current_user),
                    FALSE
                ) THEN
                    ALTER FUNCTION pg_catalog.lower(text) LEAKPROOF;
                    ALTER FUNCTION pg_catalog.btrim(text) LEAKPROOF;
                END IF;
            END
            $$;
            """
        )
        op.execute(
            "CREATE INDEX CONCURRENTLY IF NOT EXISTS idx_doc_chunks_source_type "
            "ON doc_chunks (tenant_id, domain_id, LOWER(btrim(source_type))) "
            "WHERE NOT is_stale AND source_type IS NOT NULL AND btrim(source_type) <> '';"
        )
        op.execute("RESET lock_timeout;")
        op.execute("RESET statement_timeout;")


def downgrade() -> None:
    with op.get_context().autocommit_block():
        op.execute("SET lock_timeout = '2s';")
        op.execute("SET statement_timeout = '600s';")
        op.execute("DROP INDEX CONCURRENTLY IF EXISTS idx_doc_chunks_source_type;")
        op.execute(
            """
            DO $$
            BEGIN
                IF COALESCE(
                    (SELECT rolsuper FROM pg_roles WHERE rolname = current_user),
                    FALSE
                ) THEN
                    ALTER FUNCTION pg_catalog.btrim(text) NOT LEAKPROOF;
                    ALTER FUNCTION pg_catalog.lower(text) NOT LEAKPROOF;
                END IF;
            END
            $$;
            """
        )
        op.execute("RESET lock_timeout;")
        op.execute("RESET statement_timeout;")
