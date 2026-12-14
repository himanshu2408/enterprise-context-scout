"""Validate lexical BM25 FKs and enforce ENABLE + FORCE RLS with scope-parity policies.

Revision ID: 0034_m9_lexical_bm25_force_rls
Revises: 0033_m9_lexical_bm25_fks
Create Date: 2026-12-14
"""

from __future__ import annotations

from collections.abc import Sequence

from alembic import op

revision: str = "0034_m9_lexical_bm25_force_rls"
down_revision: str | Sequence[str] | None = "0033_m9_lexical_bm25_fks"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

_TENANT_PRED = "tenant_id = NULLIF(current_setting('app.tenant_id', true), '')::uuid"
_SCOPE_ARRAY_EXPR = (
    "string_to_array(NULLIF(current_setting('app.principal_scopes', true), ''), ',')"
)
_SCOPE_OR_CONNECTOR_PRED = (
    f"((allowed_scopes && {_SCOPE_ARRAY_EXPR}) "
    f"OR ('system:connector_ingest' = ANY({_SCOPE_ARRAY_EXPR})))"
)
_ACL_PRED = f"({_TENANT_PRED}) AND {_SCOPE_OR_CONNECTOR_PRED}"

_LEXICAL_TABLES: tuple[tuple[str, str], ...] = (
    ("doc_chunk_lexical", "rls_doc_chunk_lexical_scope"),
    ("doc_term_stats", "rls_doc_term_stats_scope"),
    ("doc_corpus_stats", "rls_doc_corpus_stats_scope"),
)


def upgrade() -> None:
    op.execute("SET LOCAL lock_timeout = '4s';")
    op.execute("SET LOCAL statement_timeout = '600s';")

    op.execute("ALTER TABLE doc_chunk_lexical VALIDATE CONSTRAINT fk_doc_chunk_lexical_chunk;")
    op.execute(
        "ALTER TABLE doc_chunk_lexical VALIDATE CONSTRAINT fk_doc_chunk_lexical_tenant_domain;"
    )
    op.execute("ALTER TABLE doc_term_stats VALIDATE CONSTRAINT fk_doc_term_stats_tenant_domain;")
    op.execute(
        "ALTER TABLE doc_corpus_stats VALIDATE CONSTRAINT fk_doc_corpus_stats_tenant_domain;"
    )

    for table, policy_name in _LEXICAL_TABLES:
        op.execute(f"ALTER TABLE {table} ENABLE ROW LEVEL SECURITY;")
        op.execute(f"ALTER TABLE {table} FORCE ROW LEVEL SECURITY;")
        op.execute(f"DROP POLICY IF EXISTS {policy_name} ON {table};")
        op.execute(
            f"CREATE POLICY {policy_name} ON {table} USING ({_ACL_PRED}) WITH CHECK ({_ACL_PRED});"
        )

    op.execute(
        "GRANT SELECT, INSERT, UPDATE, DELETE "
        "ON doc_chunk_lexical, doc_term_stats, doc_corpus_stats "
        "TO scout_app_user;"
    )


def downgrade() -> None:
    op.execute("SET LOCAL lock_timeout = '4s';")
    op.execute("SET LOCAL statement_timeout = '60s';")
    for table, policy_name in reversed(_LEXICAL_TABLES):
        op.execute(f"DROP POLICY IF EXISTS {policy_name} ON {table};")
        op.execute(f"ALTER TABLE {table} NO FORCE ROW LEVEL SECURITY;")
        op.execute(f"ALTER TABLE {table} DISABLE ROW LEVEL SECURITY;")
