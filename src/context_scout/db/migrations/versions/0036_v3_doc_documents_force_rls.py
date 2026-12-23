"""Create generic V3 whole-doc table doc_documents_v3 with ENABLE + FORCE RLS.

Revision ID: 0036_v3_doc_documents_rls
Revises: 0035_v2_summaries_graph_rls
Create Date: 2026-12-23
"""

from __future__ import annotations

from collections.abc import Sequence

from alembic import op

revision: str = "0036_v3_doc_documents_rls"
down_revision: str | Sequence[str] | None = "0035_v2_summaries_graph_rls"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

_TENANT_DEFAULT_EXPR = (
    "COALESCE(NULLIF(current_setting('app.tenant_id', true), '')::uuid, "
    "'00000000-0000-0000-0000-000000000001'::uuid)"
)
_TENANT_PRED = "tenant_id = NULLIF(current_setting('app.tenant_id', true), '')::uuid"
_SCOPE_ARRAY_EXPR = (
    "string_to_array(NULLIF(current_setting('app.principal_scopes', true), ''), ',')"
)
_ACL_PRED = (
    f"({_TENANT_PRED}) AND "
    f"((allowed_scopes && {_SCOPE_ARRAY_EXPR}) "
    f"OR ('system:connector_ingest' = ANY({_SCOPE_ARRAY_EXPR})))"
)


def upgrade() -> None:
    op.execute("SET LOCAL lock_timeout = '4s';")
    op.execute("SET LOCAL statement_timeout = '60s';")

    op.execute(
        f"""
        CREATE TABLE IF NOT EXISTS doc_documents_v3 (
            tenant_id UUID NOT NULL DEFAULT {_TENANT_DEFAULT_EXPR},
            domain_id TEXT NOT NULL,
            doc_id TEXT NOT NULL,
            source_type TEXT NOT NULL DEFAULT 'enterprise_doc',
            doc_title TEXT,
            date_hint TEXT,
            content TEXT NOT NULL,
            merged_row_count BIGINT NOT NULL DEFAULT 1 CHECK (merged_row_count >= 1),
            content_sha256 TEXT NOT NULL,
            doc_len_tokens BIGINT NOT NULL DEFAULT 0 CHECK (doc_len_tokens >= 0),
            body_fts TSVECTOR,
            allowed_scopes TEXT[] NOT NULL,
            created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            PRIMARY KEY (tenant_id, domain_id, doc_id),
            CONSTRAINT chk_doc_documents_v3_tenant_nn CHECK (tenant_id IS NOT NULL)
        );
        """
    )

    op.execute(
        """
        CREATE OR REPLACE FUNCTION sync_doc_documents_v3_fts() RETURNS trigger AS $$
        BEGIN
            IF NEW.body_fts IS NULL OR (
                TG_OP = 'UPDATE'
                AND (
                    NEW.content IS DISTINCT FROM OLD.content
                    OR NEW.doc_title IS DISTINCT FROM OLD.doc_title
                )
                AND NEW.body_fts IS NOT DISTINCT FROM OLD.body_fts
            ) THEN
                NEW.body_fts := to_tsvector(
                    'english',
                    COALESCE(NEW.doc_title, '') || ' ' || COALESCE(NEW.content, '')
                );
            END IF;
            RETURN NEW;
        END;
        $$ LANGUAGE plpgsql;
        """
    )
    op.execute("DROP TRIGGER IF EXISTS trg_doc_documents_v3_sync_fts ON doc_documents_v3;")
    op.execute(
        "CREATE TRIGGER trg_doc_documents_v3_sync_fts "
        "BEFORE INSERT OR UPDATE OF doc_title, content, body_fts "
        "ON doc_documents_v3 FOR EACH ROW EXECUTE FUNCTION sync_doc_documents_v3_fts();"
    )

    op.execute("ALTER TABLE doc_documents_v3 ENABLE ROW LEVEL SECURITY;")
    op.execute("ALTER TABLE doc_documents_v3 FORCE ROW LEVEL SECURITY;")
    op.execute("DROP POLICY IF EXISTS rls_doc_documents_v3_scope ON doc_documents_v3;")
    op.execute(
        f"CREATE POLICY rls_doc_documents_v3_scope ON doc_documents_v3 "
        f"USING ({_ACL_PRED}) WITH CHECK ({_ACL_PRED});"
    )
    op.execute("GRANT SELECT, INSERT, UPDATE, DELETE ON doc_documents_v3 TO scout_app_user;")


def downgrade() -> None:
    op.execute("SET LOCAL lock_timeout = '4s';")
    op.execute("SET LOCAL statement_timeout = '60s';")
    op.execute("DROP POLICY IF EXISTS rls_doc_documents_v3_scope ON doc_documents_v3;")
    op.execute("ALTER TABLE doc_documents_v3 NO FORCE ROW LEVEL SECURITY;")
    op.execute("ALTER TABLE doc_documents_v3 DISABLE ROW LEVEL SECURITY;")
    op.execute("DROP TRIGGER IF EXISTS trg_doc_documents_v3_sync_fts ON doc_documents_v3;")
    op.execute("DROP FUNCTION IF EXISTS sync_doc_documents_v3_fts();")
    op.execute("DROP TABLE IF EXISTS doc_documents_v3;")
