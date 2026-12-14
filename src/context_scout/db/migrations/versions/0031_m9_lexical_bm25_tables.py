"""Create FORCE RLS lexical BM25 companion tables (doc_chunk_lexical, term & corpus stats).

Revision ID: 0031_m9_lexical_bm25_tables
Revises: 0030_m8_leakproof_arrayoverlap
Create Date: 2026-12-14
"""

from __future__ import annotations

from collections.abc import Sequence

from alembic import op

revision: str = "0031_m9_lexical_bm25_tables"
down_revision: str | Sequence[str] | None = "0030_m8_leakproof_arrayoverlap"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

_TENANT_DEFAULT_EXPR = (
    "COALESCE(NULLIF(current_setting('app.tenant_id', true), '')::uuid, "
    "'00000000-0000-0000-0000-000000000001'::uuid)"
)


def upgrade() -> None:
    op.execute("SET LOCAL lock_timeout = '4s';")
    op.execute("SET LOCAL statement_timeout = '60s';")
    op.execute(
        f"""
        CREATE TABLE IF NOT EXISTS doc_chunk_lexical (
            chunk_id UUID PRIMARY KEY,
            tenant_id UUID NOT NULL DEFAULT {_TENANT_DEFAULT_EXPR},
            domain_id TEXT NOT NULL,
            allowed_scopes TEXT[] NOT NULL,
            source_type TEXT NOT NULL DEFAULT 'enterprise_doc',
            published_date DATE,
            authority_weight REAL NOT NULL DEFAULT 1.0,
            is_stale BOOLEAN NOT NULL DEFAULT FALSE,
            is_low_signal BOOLEAN NOT NULL DEFAULT FALSE,
            title_fts TSVECTOR NOT NULL,
            body_fts TSVECTOR NOT NULL,
            title_token_count BIGINT NOT NULL DEFAULT 0 CHECK (title_token_count >= 0),
            body_token_count BIGINT NOT NULL DEFAULT 0 CHECK (body_token_count >= 0),
            CONSTRAINT chk_doc_chunk_lexical_tenant_nn CHECK (tenant_id IS NOT NULL)
        );
        """
    )
    op.execute(
        f"""
        CREATE TABLE IF NOT EXISTS doc_term_stats (
            tenant_id UUID NOT NULL DEFAULT {_TENANT_DEFAULT_EXPR},
            domain_id TEXT NOT NULL,
            scope_signature TEXT NOT NULL,
            term TEXT NOT NULL,
            allowed_scopes TEXT[] NOT NULL,
            doc_freq BIGINT NOT NULL DEFAULT 0 CHECK (doc_freq >= 0),
            PRIMARY KEY (tenant_id, domain_id, scope_signature, term),
            CONSTRAINT chk_doc_term_stats_tenant_nn CHECK (tenant_id IS NOT NULL)
        );
        """
    )
    op.execute(
        f"""
        CREATE TABLE IF NOT EXISTS doc_corpus_stats (
            tenant_id UUID NOT NULL DEFAULT {_TENANT_DEFAULT_EXPR},
            domain_id TEXT NOT NULL,
            scope_signature TEXT NOT NULL,
            allowed_scopes TEXT[] NOT NULL,
            chunk_count BIGINT NOT NULL DEFAULT 0 CHECK (chunk_count >= 0),
            total_body_tokens BIGINT NOT NULL DEFAULT 0 CHECK (total_body_tokens >= 0),
            total_title_tokens BIGINT NOT NULL DEFAULT 0 CHECK (total_title_tokens >= 0),
            PRIMARY KEY (tenant_id, domain_id, scope_signature),
            CONSTRAINT chk_doc_corpus_stats_tenant_nn CHECK (tenant_id IS NOT NULL)
        );
        """
    )


def downgrade() -> None:
    op.execute("SET LOCAL lock_timeout = '4s';")
    op.execute("SET LOCAL statement_timeout = '60s';")
    op.execute("DROP TABLE IF EXISTS doc_corpus_stats;")
    op.execute("DROP TABLE IF EXISTS doc_term_stats;")
    op.execute("DROP TABLE IF EXISTS doc_chunk_lexical;")
