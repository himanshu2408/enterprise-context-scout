"""Mark to_tsvector(regconfig, text) & textcat(text, text) LEAKPROOF for title GIN FTS.

Revision ID: 0028_m8_leakproof_title_fts
Revises: 0027_m8_validate_vec_chk
Create Date: 2026-12-01
"""

from __future__ import annotations

from collections.abc import Sequence

from alembic import op

revision: str = "0028_m8_leakproof_title_fts"
down_revision: str | Sequence[str] | None = "0027_m8_validate_vec_chk"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.execute("SET lock_timeout = '4s';")
    op.execute("SET statement_timeout = '60s';")
    op.execute("ALTER FUNCTION pg_catalog.to_tsvector(regconfig, text) LEAKPROOF;")
    op.execute("ALTER FUNCTION pg_catalog.textcat(text, text) LEAKPROOF;")
    op.execute("RESET lock_timeout;")
    op.execute("RESET statement_timeout;")


def downgrade() -> None:
    op.execute("SET lock_timeout = '4s';")
    op.execute("SET statement_timeout = '60s';")
    op.execute("ALTER FUNCTION pg_catalog.textcat(text, text) NOT LEAKPROOF;")
    op.execute("ALTER FUNCTION pg_catalog.to_tsvector(regconfig, text) NOT LEAKPROOF;")
    op.execute("RESET lock_timeout;")
    op.execute("RESET statement_timeout;")
