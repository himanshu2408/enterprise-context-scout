"""Add NOT VALID CASCADE foreign keys on lexical BM25 companion tables.

Revision ID: 0033_m9_lexical_bm25_fks
Revises: 0032_m9_lexical_bm25_conc_idx
Create Date: 2026-12-14
"""

from __future__ import annotations

from collections.abc import Sequence

from alembic import op

revision: str = "0033_m9_lexical_bm25_fks"
down_revision: str | Sequence[str] | None = "0032_m9_lexical_bm25_conc_idx"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.execute("SET LOCAL lock_timeout = '4s';")
    op.execute("SET LOCAL statement_timeout = '60s';")
    op.execute(
        "ALTER TABLE doc_chunk_lexical ADD CONSTRAINT fk_doc_chunk_lexical_chunk "
        "FOREIGN KEY (chunk_id) REFERENCES doc_chunks(chunk_id) ON DELETE CASCADE NOT VALID;"
    )
    op.execute(
        "ALTER TABLE doc_chunk_lexical ADD CONSTRAINT fk_doc_chunk_lexical_tenant_domain "
        "FOREIGN KEY (tenant_id, domain_id) REFERENCES domain_packs(tenant_id, domain_id) "
        "ON DELETE CASCADE NOT VALID;"
    )
    op.execute(
        "ALTER TABLE doc_term_stats ADD CONSTRAINT fk_doc_term_stats_tenant_domain "
        "FOREIGN KEY (tenant_id, domain_id) REFERENCES domain_packs(tenant_id, domain_id) "
        "ON DELETE CASCADE NOT VALID;"
    )
    op.execute(
        "ALTER TABLE doc_corpus_stats ADD CONSTRAINT fk_doc_corpus_stats_tenant_domain "
        "FOREIGN KEY (tenant_id, domain_id) REFERENCES domain_packs(tenant_id, domain_id) "
        "ON DELETE CASCADE NOT VALID;"
    )


def downgrade() -> None:
    op.execute("SET LOCAL lock_timeout = '4s';")
    op.execute("SET LOCAL statement_timeout = '60s';")
    op.execute(
        "ALTER TABLE doc_corpus_stats DROP CONSTRAINT IF EXISTS fk_doc_corpus_stats_tenant_domain;"
    )
    op.execute(
        "ALTER TABLE doc_term_stats DROP CONSTRAINT IF EXISTS fk_doc_term_stats_tenant_domain;"
    )
    op.execute(
        "ALTER TABLE doc_chunk_lexical "
        "DROP CONSTRAINT IF EXISTS fk_doc_chunk_lexical_tenant_domain;"
    )
    op.execute(
        "ALTER TABLE doc_chunk_lexical DROP CONSTRAINT IF EXISTS fk_doc_chunk_lexical_chunk;"
    )
