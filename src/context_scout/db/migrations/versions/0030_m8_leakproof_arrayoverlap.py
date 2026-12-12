"""Mark pg_catalog.arrayoverlap(anyarray, anyarray) LEAKPROOF for allowed_scopes GIN pushdown.

Revision ID: 0030_m8_leakproof_arrayoverlap
Revises: 0029_m8_source_type_idx
Create Date: 2026-12-10
"""

from __future__ import annotations

from collections.abc import Sequence

from alembic import op

revision: str = "0030_m8_leakproof_arrayoverlap"
down_revision: str | Sequence[str] | None = "0029_m8_source_type_idx"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.execute("SET lock_timeout = '4s';")
    op.execute("SET statement_timeout = '60s';")
    op.execute(
        """
        DO $$
        BEGIN
            IF COALESCE((SELECT rolsuper FROM pg_roles WHERE rolname = current_user), FALSE) THEN
                ALTER FUNCTION pg_catalog.arrayoverlap(anyarray, anyarray) LEAKPROOF;
            END IF;
        END
        $$;
        """
    )
    op.execute("RESET lock_timeout;")
    op.execute("RESET statement_timeout;")


def downgrade() -> None:
    op.execute("SET lock_timeout = '4s';")
    op.execute("SET statement_timeout = '60s';")
    op.execute(
        """
        DO $$
        BEGIN
            IF COALESCE((SELECT rolsuper FROM pg_roles WHERE rolname = current_user), FALSE) THEN
                ALTER FUNCTION pg_catalog.arrayoverlap(anyarray, anyarray) NOT LEAKPROOF;
            END IF;
        END
        $$;
        """
    )
    op.execute("RESET lock_timeout;")
    op.execute("RESET statement_timeout;")
