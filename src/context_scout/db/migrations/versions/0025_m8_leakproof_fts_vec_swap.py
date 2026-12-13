"""Mark FTS match functions LEAKPROOF, relax doc_chunks.embedding NOT NULL & add ordinal.

Revision ID: 0025_m8_leakproof_fts_vec_swap
Revises: 0024_m5_scim_idx_conn_rls
Create Date: 2026-11-30
"""

from __future__ import annotations

from collections.abc import Sequence

from alembic import op

revision: str = "0025_m8_leakproof_fts_vec_swap"
down_revision: str | Sequence[str] | None = "0024_m5_scim_idx_conn_rls"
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
                ALTER FUNCTION pg_catalog.ts_match_vq(tsvector, tsquery) LEAKPROOF;
                ALTER FUNCTION pg_catalog.ts_match_qv(tsquery, tsvector) LEAKPROOF;
            END IF;
        END
        $$;
        """
    )
    op.execute(
        "ALTER TABLE doc_chunks ADD COLUMN IF NOT EXISTS chunk_ordinal BIGINT NOT NULL DEFAULT 0;"
    )
    op.execute(
        "ALTER TABLE doc_chunks ADD COLUMN IF NOT EXISTS "
        "is_low_signal BOOLEAN NOT NULL DEFAULT FALSE;"
    )
    op.execute("ALTER TABLE doc_chunks ALTER COLUMN embedding DROP NOT NULL;")
    op.execute(
        """
        CREATE OR REPLACE FUNCTION sync_default_embedding_halfvec() RETURNS trigger AS $$
        BEGIN
            IF NEW.embedding_space_id IS NULL OR btrim(NEW.embedding_space_id) = '' THEN
                NEW.embedding_space_id := 'embeddinggemma-2-768';
            END IF;
            IF NEW.embedding IS NOT NULL AND (
                NEW.embedding_halfvec IS NULL
                OR (
                    TG_OP = 'UPDATE'
                    AND NEW.embedding IS DISTINCT FROM OLD.embedding
                    AND NEW.embedding_halfvec IS NOT DISTINCT FROM OLD.embedding_halfvec
                )
            ) THEN
                NEW.embedding_halfvec := NEW.embedding::halfvec;
            END IF;
            RETURN NEW;
        END;
        $$ LANGUAGE plpgsql;
        """
    )
    op.execute(
        """
        UPDATE doc_chunks d
        SET chunk_ordinal = sub.rn
        FROM (
            SELECT chunk_id,
                   ROW_NUMBER() OVER (
                       PARTITION BY tenant_id, domain_id, doc_id ORDER BY chunk_id
                   ) - 1 AS rn
            FROM doc_chunks
        ) sub
        WHERE d.chunk_id = sub.chunk_id AND sub.rn > 0;
        """
    )
    op.execute("ALTER TABLE doc_chunks DROP CONSTRAINT IF EXISTS chk_doc_chunks_nonzero_vec;")
    op.execute(
        """
        ALTER TABLE doc_chunks
            ADD CONSTRAINT chk_doc_chunks_nonzero_vec CHECK (
                (embedding IS NULL OR vector_norm(embedding) > 0.0)
                AND embedding_halfvec IS NOT NULL
                AND l2_norm(embedding_halfvec) > 0.0
                AND (shadow_embedding_halfvec IS NULL OR l2_norm(shadow_embedding_halfvec) > 0.0)
            ) NOT VALID;
        """
    )
    op.execute("RESET lock_timeout;")
    op.execute("RESET statement_timeout;")


def downgrade() -> None:
    op.execute("SET lock_timeout = '4s';")
    op.execute("SET statement_timeout = '60s';")
    op.execute("ALTER TABLE doc_chunks DROP CONSTRAINT IF EXISTS chk_doc_chunks_nonzero_vec;")
    op.execute(
        """
        ALTER TABLE doc_chunks
            ADD CONSTRAINT chk_doc_chunks_nonzero_vec CHECK (
                (embedding IS NULL OR vector_norm(embedding) > 0.0)
                AND (embedding_halfvec IS NULL OR l2_norm(embedding_halfvec) > 0.0)
                AND (shadow_embedding_halfvec IS NULL OR l2_norm(shadow_embedding_halfvec) > 0.0)
            ) NOT VALID;
        """
    )
    op.execute("ALTER TABLE doc_chunks DROP COLUMN IF EXISTS is_low_signal;")
    op.execute("ALTER TABLE doc_chunks DROP COLUMN IF EXISTS chunk_ordinal;")
    op.execute(
        """
        DO $$
        BEGIN
            IF COALESCE((SELECT rolsuper FROM pg_roles WHERE rolname = current_user), FALSE) THEN
                ALTER FUNCTION pg_catalog.ts_match_qv(tsquery, tsvector) NOT LEAKPROOF;
                ALTER FUNCTION pg_catalog.ts_match_vq(tsvector, tsquery) NOT LEAKPROOF;
            END IF;
        END
        $$;
        """
    )
    op.execute("RESET lock_timeout;")
    op.execute("RESET statement_timeout;")
