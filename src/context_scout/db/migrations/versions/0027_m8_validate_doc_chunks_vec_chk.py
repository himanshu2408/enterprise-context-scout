"""Validate chk_doc_chunks_nonzero_vec in a separate transaction after 0025/0026.

Revision ID: 0027_m8_validate_vec_chk
Revises: 0026_m8_doc_chunks_conc_idx
Create Date: 2026-11-30
"""

from __future__ import annotations

from collections.abc import Sequence

from alembic import op

revision: str = "0027_m8_validate_vec_chk"
down_revision: str | Sequence[str] | None = "0026_m8_doc_chunks_conc_idx"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.execute("SET lock_timeout = '4s';")
    op.execute("SET statement_timeout = '60s';")
    op.execute("ALTER TABLE doc_chunks VALIDATE CONSTRAINT chk_doc_chunks_nonzero_vec;")
    op.execute("RESET lock_timeout;")
    op.execute("RESET statement_timeout;")


def downgrade() -> None:
    op.execute("SELECT 1;")
