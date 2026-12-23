"""Create V2 doc_summaries, doc_entities, and doc_edges with ENABLE + FORCE RLS.

Revision ID: 0035_v2_summaries_graph_rls
Revises: 0034_m9_lexical_bm25_force_rls
Create Date: 2026-12-15
"""

from __future__ import annotations

from collections.abc import Sequence

from alembic import op

revision: str = "0035_v2_summaries_graph_rls"
down_revision: str | Sequence[str] | None = "0034_m9_lexical_bm25_force_rls"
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
_ACL_OR_CONNECTOR_PRED = (
    f"((acl_allow_principals && {_SCOPE_ARRAY_EXPR}) "
    f"OR ('system:connector_ingest' = ANY({_SCOPE_ARRAY_EXPR})))"
)
_ACL_PRED = f"({_TENANT_PRED}) AND {_ACL_OR_CONNECTOR_PRED}"

_V2_GRAPH_TABLES: tuple[tuple[str, str], ...] = (
    ("doc_summaries", "rls_doc_summaries_scope"),
    ("doc_entities", "rls_doc_entities_scope"),
    ("doc_edges", "rls_doc_edges_scope"),
)

_CONCURRENT_INDEX_DDL: tuple[str, ...] = (
    "CREATE INDEX CONCURRENTLY IF NOT EXISTS idx_doc_summaries_halfvec_768 "
    "ON doc_summaries USING hnsw ((embedding_halfvec::halfvec(768)) halfvec_cosine_ops) "
    "WHERE vector_dims(embedding_halfvec) = 768;",
    "CREATE INDEX CONCURRENTLY IF NOT EXISTS idx_doc_summaries_halfvec_1024 "
    "ON doc_summaries USING hnsw ((embedding_halfvec::halfvec(1024)) halfvec_cosine_ops) "
    "WHERE vector_dims(embedding_halfvec) = 1024;",
    "CREATE INDEX CONCURRENTLY IF NOT EXISTS idx_doc_summaries_summary_fts "
    "ON doc_summaries USING GIN (summary_fts);",
    "CREATE INDEX CONCURRENTLY IF NOT EXISTS idx_doc_summaries_acl "
    "ON doc_summaries USING GIN (acl_allow_principals);",
    "CREATE INDEX CONCURRENTLY IF NOT EXISTS idx_doc_summaries_tenant_domain_meta "
    "ON doc_summaries (tenant_id, domain_id, source_type, published_date DESC);",
    "CREATE INDEX CONCURRENTLY IF NOT EXISTS idx_doc_entities_lookup "
    "ON doc_entities (tenant_id, domain_id, entity_norm, entity_kind);",
    "CREATE INDEX CONCURRENTLY IF NOT EXISTS idx_doc_entities_doc "
    "ON doc_entities (tenant_id, domain_id, doc_id);",
    "CREATE INDEX CONCURRENTLY IF NOT EXISTS idx_doc_entities_acl "
    "ON doc_entities USING GIN (acl_allow_principals);",
    "CREATE INDEX CONCURRENTLY IF NOT EXISTS idx_doc_edges_src "
    "ON doc_edges (tenant_id, domain_id, src_doc_id, edge_kind);",
    "CREATE INDEX CONCURRENTLY IF NOT EXISTS idx_doc_edges_dst "
    "ON doc_edges (tenant_id, domain_id, dst_doc_id, edge_kind);",
    "CREATE INDEX CONCURRENTLY IF NOT EXISTS idx_doc_edges_acl "
    "ON doc_edges USING GIN (acl_allow_principals);",
)

_INDEX_NAMES: tuple[str, ...] = (
    "idx_doc_summaries_halfvec_768",
    "idx_doc_summaries_halfvec_1024",
    "idx_doc_summaries_summary_fts",
    "idx_doc_summaries_acl",
    "idx_doc_summaries_tenant_domain_meta",
    "idx_doc_entities_lookup",
    "idx_doc_entities_doc",
    "idx_doc_entities_acl",
    "idx_doc_edges_src",
    "idx_doc_edges_dst",
    "idx_doc_edges_acl",
)


def upgrade() -> None:
    op.execute("SET LOCAL lock_timeout = '4s';")
    op.execute("SET LOCAL statement_timeout = '60s';")

    op.execute(
        f"""
        CREATE TABLE IF NOT EXISTS doc_summaries (
            id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
            tenant_id UUID NOT NULL DEFAULT {_TENANT_DEFAULT_EXPR},
            domain_id TEXT NOT NULL,
            doc_id TEXT NOT NULL,
            source_type TEXT NOT NULL DEFAULT 'enterprise_doc',
            doc_title TEXT,
            published_date TIMESTAMPTZ,
            summary_text TEXT NOT NULL,
            toc_json JSONB NOT NULL DEFAULT '[]'::jsonb,
            metadata_json JSONB NOT NULL DEFAULT '{{}}'::jsonb,
            embedding_space_id TEXT NOT NULL DEFAULT 'embeddinggemma-2-768',
            embedding_halfvec halfvec,
            summary_fts TSVECTOR,
            acl_allow_principals TEXT[] NOT NULL,
            created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            CONSTRAINT chk_doc_summaries_tenant_nn CHECK (tenant_id IS NOT NULL),
            CONSTRAINT chk_doc_summaries_nonzero_hv CHECK (
                embedding_halfvec IS NULL OR l2_norm(embedding_halfvec) > 0.0
            ),
            CONSTRAINT uq_doc_summaries_tenant_domain_doc_space UNIQUE (
                tenant_id, domain_id, doc_id, embedding_space_id
            )
        );
        """
    )

    op.execute(
        """
        CREATE OR REPLACE FUNCTION sync_doc_summaries_fts() RETURNS trigger AS $$
        BEGIN
            IF NEW.summary_fts IS NULL OR (
                TG_OP = 'UPDATE'
                AND (
                    NEW.summary_text IS DISTINCT FROM OLD.summary_text
                    OR NEW.doc_title IS DISTINCT FROM OLD.doc_title
                )
                AND NEW.summary_fts IS NOT DISTINCT FROM OLD.summary_fts
            ) THEN
                NEW.summary_fts := to_tsvector(
                    'english',
                    COALESCE(NEW.doc_title, '') || ' ' || COALESCE(NEW.summary_text, '')
                );
            END IF;
            RETURN NEW;
        END;
        $$ LANGUAGE plpgsql;
        """
    )
    op.execute("DROP TRIGGER IF EXISTS trg_doc_summaries_sync_fts ON doc_summaries;")
    op.execute(
        "CREATE TRIGGER trg_doc_summaries_sync_fts "
        "BEFORE INSERT OR UPDATE OF doc_title, summary_text, summary_fts "
        "ON doc_summaries FOR EACH ROW EXECUTE FUNCTION sync_doc_summaries_fts();"
    )

    op.execute(
        f"""
        CREATE TABLE IF NOT EXISTS doc_entities (
            tenant_id UUID NOT NULL DEFAULT {_TENANT_DEFAULT_EXPR},
            domain_id TEXT NOT NULL,
            doc_id TEXT NOT NULL,
            entity_norm TEXT NOT NULL,
            entity_kind TEXT NOT NULL,
            mention_count BIGINT NOT NULL DEFAULT 1 CHECK (mention_count >= 1),
            acl_allow_principals TEXT[] NOT NULL,
            PRIMARY KEY (tenant_id, domain_id, doc_id, entity_norm),
            CONSTRAINT chk_doc_entities_tenant_nn CHECK (tenant_id IS NOT NULL)
        );
        """
    )

    op.execute(
        f"""
        CREATE TABLE IF NOT EXISTS doc_edges (
            tenant_id UUID NOT NULL DEFAULT {_TENANT_DEFAULT_EXPR},
            domain_id TEXT NOT NULL,
            src_doc_id TEXT NOT NULL,
            dst_doc_id TEXT NOT NULL,
            edge_kind TEXT NOT NULL,
            weight REAL NOT NULL DEFAULT 1.0,
            acl_allow_principals TEXT[] NOT NULL,
            PRIMARY KEY (tenant_id, domain_id, src_doc_id, dst_doc_id, edge_kind),
            CONSTRAINT chk_doc_edges_tenant_nn CHECK (tenant_id IS NOT NULL)
        );
        """
    )

    for table, policy_name in _V2_GRAPH_TABLES:
        op.execute(f"ALTER TABLE {table} ENABLE ROW LEVEL SECURITY;")
        op.execute(f"ALTER TABLE {table} FORCE ROW LEVEL SECURITY;")
        op.execute(f"DROP POLICY IF EXISTS {policy_name} ON {table};")
        op.execute(
            f"CREATE POLICY {policy_name} ON {table} USING ({_ACL_PRED}) WITH CHECK ({_ACL_PRED});"
        )

    op.execute(
        "GRANT SELECT, INSERT, UPDATE, DELETE "
        "ON doc_summaries, doc_entities, doc_edges "
        "TO scout_app_user;"
    )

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

    op.execute("SET LOCAL lock_timeout = '4s';")
    op.execute("SET LOCAL statement_timeout = '60s';")
    for table, policy_name in reversed(_V2_GRAPH_TABLES):
        op.execute(f"DROP POLICY IF EXISTS {policy_name} ON {table};")
        op.execute(f"ALTER TABLE {table} NO FORCE ROW LEVEL SECURITY;")
        op.execute(f"ALTER TABLE {table} DISABLE ROW LEVEL SECURITY;")
    op.execute("DROP TRIGGER IF EXISTS trg_doc_summaries_sync_fts ON doc_summaries;")
    op.execute("DROP FUNCTION IF EXISTS sync_doc_summaries_fts();")
    op.execute("DROP TABLE IF EXISTS doc_edges;")
    op.execute("DROP TABLE IF EXISTS doc_entities;")
    op.execute("DROP TABLE IF EXISTS doc_summaries;")
