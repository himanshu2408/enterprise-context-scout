"""PostgreSQL RLS repository mixin: doc_chunks COPY upsert and LEAKPROOF Hybrid RRF."""

from __future__ import annotations

import json
import logging
from collections.abc import Sequence
from datetime import date
from functools import lru_cache
from uuid import UUID

from psycopg import Connection

from context_scout.config import ScoutSettings
from context_scout.db.repos.pg_lexical_bm25 import sync_lexical_for_chunks
from context_scout.db.repos.types_and_helpers import (
    CalibratedRankedSearchHit,
    _apply_authority_score,
    _compute_calibrated_relevance,
    _extract_substantive_tokens,
    _format_doc_chunk_vectors,
    _infer_market_scopes_from_query,
    _market_scope_aliases,
    _parse_market_scope,
    _serialize_market_scope,
)
from context_scout.db.schema import (
    DocChunkRecord,
    RankedSearchHit,
)
from context_scout.schemas.contracts import (
    DocumentScope,
    compute_normalized_rrf,
)

logger = logging.getLogger(__name__)


def _sanitize_pg_text(val: str) -> str:
    return val.replace("\x00", "")


def _sanitize_pg_json_obj(val: object) -> object:
    if isinstance(val, str):
        return val.replace("\x00", "")
    if isinstance(val, dict):
        return {
            (k.replace("\x00", "") if isinstance(k, str) else k): _sanitize_pg_json_obj(v)
            for k, v in val.items()
        }
    if isinstance(val, list):
        return [_sanitize_pg_json_obj(x) for x in val]
    if isinstance(val, tuple):
        return [_sanitize_pg_json_obj(x) for x in val]
    return val


def _dump_pg_json(val: object) -> str:
    return json.dumps(_sanitize_pg_json_obj(val))


@lru_cache(maxsize=1)
def _default_query_statement_timeout_ms() -> int:
    return ScoutSettings().query_statement_timeout_ms


@lru_cache(maxsize=1)
def _default_fts_gin_scan_limit() -> int:
    return ScoutSettings().query_fts_gin_scan_limit


class _PgDocChunksSearchMixin:
    """DocChunk persistence, RLS-safe TEMP-table COPY upsert, and LEAKPROOF Hybrid RRF."""

    def insert_doc_chunk(
        self, conn: Connection[tuple[object, ...]], record: DocChunkRecord
    ) -> None:
        market_val = _serialize_market_scope(record.market_scope)
        vec_literal, halfvec_literal = _format_doc_chunk_vectors(record.embedding)
        conn.execute(
            """
            INSERT INTO doc_chunks (
                chunk_id, tenant_id, domain_id, doc_id, doc_title, source_uri,
                market_scope, published_date, authority_weight,
                section_heading, contextual_header, verbatim_content,
                metadata_json, allowed_scopes, embedding,
                embedding_space_id, embedding_halfvec,
                source_type, version_str, is_stale, stale_reason,
                chunk_ordinal, is_low_signal
            )
            VALUES (
                %s, %s, %s, %s, %s, %s,
                %s, %s, %s,
                %s, %s, %s,
                %s::jsonb, %s, %s::vector,
                %s, %s::halfvec,
                %s, %s, %s, %s,
                %s, %s
            )
            ON CONFLICT (chunk_id) DO UPDATE SET
                doc_id = EXCLUDED.doc_id,
                chunk_ordinal = EXCLUDED.chunk_ordinal,
                doc_title = EXCLUDED.doc_title,
                source_uri = EXCLUDED.source_uri,
                market_scope = EXCLUDED.market_scope,
                published_date = EXCLUDED.published_date,
                authority_weight = EXCLUDED.authority_weight,
                section_heading = EXCLUDED.section_heading,
                contextual_header = EXCLUDED.contextual_header,
                verbatim_content = EXCLUDED.verbatim_content,
                metadata_json = EXCLUDED.metadata_json,
                allowed_scopes = EXCLUDED.allowed_scopes,
                embedding = EXCLUDED.embedding,
                embedding_space_id = EXCLUDED.embedding_space_id,
                embedding_halfvec = EXCLUDED.embedding_halfvec,
                source_type = EXCLUDED.source_type,
                version_str = EXCLUDED.version_str,
                is_stale = EXCLUDED.is_stale,
                stale_reason = EXCLUDED.stale_reason,
                is_low_signal = EXCLUDED.is_low_signal;
            """,
            (
                record.chunk_id,
                record.tenant_id,
                record.domain_id,
                _sanitize_pg_text(record.doc_id),
                _sanitize_pg_text(record.doc_title),
                _sanitize_pg_text(record.source_uri),
                market_val,
                record.published_date,
                record.authority_weight,
                _sanitize_pg_text(record.section_heading),
                _sanitize_pg_text(record.contextual_header),
                _sanitize_pg_text(record.verbatim_content),
                _dump_pg_json(record.metadata_json),
                [_sanitize_pg_text(s) for s in record.allowed_scopes],
                vec_literal,
                record.embedding_space_id,
                halfvec_literal,
                _sanitize_pg_text(record.source_type),
                _sanitize_pg_text(record.version_str),
                record.is_stale,
                _sanitize_pg_text(record.stale_reason) if record.stale_reason is not None else None,
                record.chunk_ordinal,
                record.is_low_signal,
            ),
        )
        sync_lexical_for_chunks(conn, [record])

    def insert_doc_chunks_batch(
        self, conn: Connection[tuple[object, ...]], records: list[DocChunkRecord]
    ) -> int:
        return self.upsert_doc_chunks_copy_batch(conn, records)

    def upsert_doc_chunks_copy_batch(
        self,
        conn: Connection[tuple[object, ...]],
        records: list[DocChunkRecord],
        *,
        defer_lexical_stats: bool = False,
    ) -> int:
        """Bulk-upserts DocChunkRecords via session TEMP staging COPY + RLS-checked INSERT."""
        if not records:
            return 0
        deduped = list({r.chunk_id: r for r in records}.values())
        with conn.cursor() as cur:
            cur.execute(
                """
                CREATE TEMP TABLE IF NOT EXISTS _scout_doc_chunks_stage (
                    chunk_id UUID NOT NULL,
                    tenant_id UUID NOT NULL,
                    domain_id TEXT NOT NULL,
                    doc_id TEXT NOT NULL,
                    doc_title TEXT NOT NULL,
                    source_uri TEXT NOT NULL,
                    market_scope TEXT,
                    published_date DATE,
                    authority_weight REAL NOT NULL,
                    section_heading TEXT NOT NULL,
                    contextual_header TEXT NOT NULL,
                    verbatim_content TEXT NOT NULL,
                    metadata_json JSONB NOT NULL,
                    allowed_scopes TEXT[] NOT NULL,
                    embedding vector(768),
                    embedding_space_id TEXT NOT NULL,
                    embedding_halfvec halfvec NOT NULL,
                    source_type TEXT NOT NULL,
                    version_str TEXT NOT NULL,
                    is_stale BOOLEAN NOT NULL,
                    stale_reason TEXT,
                    chunk_ordinal BIGINT NOT NULL,
                    is_low_signal BOOLEAN NOT NULL
                ) ON COMMIT DROP;
                """
            )
            cur.execute("TRUNCATE TABLE _scout_doc_chunks_stage;")
            with cur.copy(
                """
                COPY _scout_doc_chunks_stage (
                    chunk_id, tenant_id, domain_id, doc_id, doc_title, source_uri,
                    market_scope, published_date, authority_weight,
                    section_heading, contextual_header, verbatim_content,
                    metadata_json, allowed_scopes, embedding,
                    embedding_space_id, embedding_halfvec,
                    source_type, version_str, is_stale, stale_reason,
                    chunk_ordinal, is_low_signal
                ) FROM STDIN
                """
            ) as copy:
                for record in deduped:
                    vec_lit, hv_lit = _format_doc_chunk_vectors(record.embedding)
                    copy.write_row(
                        (
                            record.chunk_id,
                            record.tenant_id,
                            record.domain_id,
                            _sanitize_pg_text(record.doc_id),
                            _sanitize_pg_text(record.doc_title),
                            _sanitize_pg_text(record.source_uri),
                            _serialize_market_scope(record.market_scope),
                            record.published_date,
                            record.authority_weight,
                            _sanitize_pg_text(record.section_heading),
                            _sanitize_pg_text(record.contextual_header),
                            _sanitize_pg_text(record.verbatim_content),
                            _dump_pg_json(record.metadata_json),
                            [_sanitize_pg_text(s) for s in record.allowed_scopes],
                            vec_lit,
                            record.embedding_space_id,
                            hv_lit,
                            _sanitize_pg_text(record.source_type),
                            _sanitize_pg_text(record.version_str),
                            record.is_stale,
                            _sanitize_pg_text(record.stale_reason)
                            if record.stale_reason is not None
                            else None,
                            record.chunk_ordinal,
                            record.is_low_signal,
                        )
                    )
            cur.execute(
                """
                INSERT INTO doc_chunks (
                    chunk_id, tenant_id, domain_id, doc_id, doc_title, source_uri,
                    market_scope, published_date, authority_weight,
                    section_heading, contextual_header, verbatim_content,
                    metadata_json, allowed_scopes, embedding,
                    embedding_space_id, embedding_halfvec,
                    source_type, version_str, is_stale, stale_reason,
                    chunk_ordinal, is_low_signal
                )
                SELECT
                    chunk_id, tenant_id, domain_id, doc_id, doc_title, source_uri,
                    market_scope, published_date, authority_weight,
                    section_heading, contextual_header, verbatim_content,
                    metadata_json, allowed_scopes, embedding,
                    embedding_space_id, embedding_halfvec,
                    source_type, version_str, is_stale, stale_reason,
                    chunk_ordinal, is_low_signal
                FROM _scout_doc_chunks_stage
                ON CONFLICT (chunk_id) DO UPDATE SET
                    doc_id = EXCLUDED.doc_id,
                    chunk_ordinal = EXCLUDED.chunk_ordinal,
                    doc_title = EXCLUDED.doc_title,
                    source_uri = EXCLUDED.source_uri,
                    market_scope = EXCLUDED.market_scope,
                    published_date = EXCLUDED.published_date,
                    authority_weight = EXCLUDED.authority_weight,
                    section_heading = EXCLUDED.section_heading,
                    contextual_header = EXCLUDED.contextual_header,
                    verbatim_content = EXCLUDED.verbatim_content,
                    metadata_json = EXCLUDED.metadata_json,
                    allowed_scopes = EXCLUDED.allowed_scopes,
                    embedding = EXCLUDED.embedding,
                    embedding_space_id = EXCLUDED.embedding_space_id,
                    embedding_halfvec = EXCLUDED.embedding_halfvec,
                    source_type = EXCLUDED.source_type,
                    version_str = EXCLUDED.version_str,
                    is_stale = EXCLUDED.is_stale,
                    stale_reason = EXCLUDED.stale_reason,
                    is_low_signal = EXCLUDED.is_low_signal;
                """
            )
        sync_lexical_for_chunks(conn, deduped, update_stats=not defer_lexical_stats)
        return len(deduped)

    def list_visible_doc_chunks(
        self,
        conn: Connection[tuple[object, ...]],
        domain_id: str,
        market_scope: DocumentScope | str | None = None,
        include_stale: bool = False,
    ) -> list[DocChunkRecord]:
        query = """
            SELECT chunk_id, domain_id, doc_id, doc_title, source_uri,
                   market_scope, published_date, authority_weight,
                   section_heading, contextual_header, verbatim_content,
                   metadata_json, allowed_scopes,
                   COALESCE(embedding_halfvec::text, embedding::text) AS active_vec,
                   source_type, version_str, is_stale, stale_reason,
                   COALESCE(embedding_space_id, 'embeddinggemma-2-768') AS space_id,
                   chunk_ordinal, is_low_signal, tenant_id
            FROM doc_chunks
            WHERE domain_id = %s
        """
        params: list[object] = [domain_id]
        if not include_stale:
            query += " AND NOT is_stale"
        serialized_market = _serialize_market_scope(market_scope)
        if serialized_market is not None:
            query += " AND market_scope = %s"
            params.append(serialized_market)
        query += " ORDER BY doc_id, chunk_ordinal, chunk_id;"

        rows = conn.execute(query, tuple(params)).fetchall()
        return [self._row_to_doc_chunk_record(r) for r in rows]

    def get_doc_chunks_by_ids(
        self,
        conn: Connection[tuple[object, ...]],
        domain_id: str,
        chunk_ids: Sequence[UUID],
        include_stale: bool = False,
    ) -> list[DocChunkRecord]:
        """Fetches specific DocChunkRecords by chunk_id under FORCE RLS."""
        if not chunk_ids:
            return []
        query = """
            SELECT chunk_id, domain_id, doc_id, doc_title, source_uri,
                   market_scope, published_date, authority_weight,
                   section_heading, contextual_header, verbatim_content,
                   metadata_json, allowed_scopes,
                   COALESCE(embedding_halfvec::text, embedding::text) AS active_vec,
                   source_type, version_str, is_stale, stale_reason,
                   COALESCE(embedding_space_id, 'embeddinggemma-2-768') AS space_id,
                   chunk_ordinal, is_low_signal, tenant_id
            FROM doc_chunks
            WHERE domain_id = %s
              AND chunk_id = ANY(%s::uuid[])
        """
        if not include_stale:
            query += " AND NOT is_stale"
        query += " ORDER BY doc_id, chunk_ordinal, chunk_id;"
        rows = conn.execute(query, (domain_id, list(chunk_ids))).fetchall()
        return [self._row_to_doc_chunk_record(r) for r in rows]

    @staticmethod
    def _row_to_doc_chunk_record(r: tuple[object, ...]) -> DocChunkRecord:
        raw_emb = r[13]
        if isinstance(raw_emb, str):
            emb_floats = [float(x.strip()) for x in raw_emb.strip("[]").split(",") if x.strip()]
        elif hasattr(raw_emb, "tolist"):
            emb_floats = [float(x) for x in raw_emb.tolist()]
        elif isinstance(raw_emb, (list, tuple)):
            emb_floats = [float(x) for x in raw_emb]
        else:
            emb_floats = []

        meta = r[11]
        if isinstance(meta, str):
            meta_dict = json.loads(meta)
        elif isinstance(meta, dict):
            meta_dict = meta
        else:
            meta_dict = {}

        pub_date = r[6]
        if isinstance(pub_date, str):
            pub_date = date.fromisoformat(pub_date)
        elif not isinstance(pub_date, date):
            pub_date = None

        raw_scopes = r[12]
        scopes_list = [str(s) for s in raw_scopes] if isinstance(raw_scopes, (list, tuple)) else []
        return DocChunkRecord(
            chunk_id=UUID(str(r[0])),
            domain_id=str(r[1]),
            doc_id=str(r[2]),
            doc_title=str(r[3]),
            source_uri=str(r[4]),
            market_scope=_parse_market_scope(r[5]),
            published_date=pub_date,
            authority_weight=float(str(r[7])),
            section_heading=str(r[8]),
            contextual_header=str(r[9]),
            verbatim_content=str(r[10]),
            metadata_json=meta_dict,
            allowed_scopes=scopes_list,
            embedding=emb_floats,
            source_type=str(r[14]) if r[14] is not None else "enterprise_doc",
            version_str=str(r[15]) if r[15] is not None else "1",
            is_stale=bool(r[16]),
            stale_reason=str(r[17]) if r[17] is not None else None,
            embedding_space_id=str(r[18]) if r[18] is not None else "embeddinggemma-2-768",
            chunk_ordinal=int(str(r[19] or 0)),
            is_low_signal=bool(r[20]),
            tenant_id=UUID(str(r[21])),
        )

    def search_doc_chunks_hybrid_rrf(
        self,
        conn: Connection[tuple[object, ...]],
        domain_id: str,
        query_text: str,
        query_embedding: list[float],
        market_scope: DocumentScope | str | None = None,
        top_k: int = 5,
        include_stale: bool = False,
        min_calibrated_score: float = 0.0,
        source_types: Sequence[str] | None = None,
        date_from: date | None = None,
        date_to: date | None = None,
        relax_lexical_floor_for_reranker: bool = False,
        statement_timeout_ms: int | None = None,
        fts_gin_scan_limit: int | None = None,
    ) -> list[RankedSearchHit]:
        """Executes index-backed 3-way Hybrid RRF (LEAKPROOF FTS + Title FTS + halfvec HNSW)."""
        q_dim = len(query_embedding)
        if q_dim < 128 or q_dim > 4096:
            raise ValueError(f"Query embedding dimension must be in [128, 4096], got {q_dim}")
        vec_literal = "[" + ",".join(f"{v:.6f}" for v in query_embedding) + "]"
        vec_dist_expr = f"(embedding_halfvec::halfvec({q_dim}) <=> %s::halfvec({q_dim}))"
        outer_dist_expr = f"(d.embedding_halfvec::halfvec({q_dim}) <=> %s::halfvec({q_dim}))"
        vec_dim_clause = f"AND vector_dims(embedding_halfvec) = {q_dim}"

        market_str = _serialize_market_scope(market_scope)
        candidate_pool = max(100, top_k * 10)
        penalty_rank = candidate_pool + 1

        stripped_q = query_text.strip()
        if stripped_q.endswith(")"):
            open_idx = stripped_q.rfind("(")
            if open_idx != -1 and 3 <= (len(stripped_q) - open_idx - 2) <= 200:
                raw_base_query = stripped_q[:open_idx].strip()
            else:
                raw_base_query = stripped_q
        else:
            raw_base_query = stripped_q
        is_disjunctive_query = " OR " in query_text
        base_tokens = _extract_substantive_tokens(raw_base_query or query_text)
        content_tokens = _extract_substantive_tokens(query_text)
        and_query = (
            (base_tokens[0] if is_disjunctive_query else " ".join(base_tokens))
            if base_tokens
            else raw_base_query or query_text.strip()
        )
        or_query = " OR ".join(content_tokens) if content_tokens else query_text.strip()
        if market_str is None:
            inferred_markets, inferred_alias_str, market_tokens_set = (
                _infer_market_scopes_from_query(query_text, domain_id=domain_id)
            )
        else:
            inferred_markets, inferred_alias_str, market_tokens_set = [], "", set()
        non_market_tokens = [t for t in content_tokens if t not in market_tokens_set]
        non_market_or = " OR ".join(non_market_tokens) if non_market_tokens else or_query
        market_only_query = bool(inferred_markets and not non_market_tokens)

        unique_tokens = list(dict.fromkeys(content_tokens))
        spec_tokens = sorted(
            unique_tokens,
            key=lambda t: (any(c.isdigit() for c in t), len(t)),
            reverse=True,
        )
        resolved_timeout_ms = (
            max(100, int(statement_timeout_ms))
            if statement_timeout_ms is not None
            else _default_query_statement_timeout_ms()
        )
        resolved_gin_limit = max(
            100,
            min(
                int(fts_gin_scan_limit)
                if fts_gin_scan_limit is not None
                else _default_fts_gin_scan_limit(),
                500_000,
            ),
        )
        conn.execute(
            "SELECT set_config('statement_timeout', %s, true), set_config('jit', 'off', true);",
            (f"{resolved_timeout_ms}ms",),
        )

        fts_tier1_q = (
            or_query
            if is_disjunctive_query
            else (" ".join(spec_tokens[:5]) if spec_tokens else and_query)
        )
        if is_disjunctive_query:
            fts_tier2_q = or_query
        elif len(spec_tokens) >= 4:
            fts_tier2_q = " ".join(spec_tokens[:3])
        elif len(spec_tokens) >= 2:
            fts_tier2_q = f"{spec_tokens[0]} {spec_tokens[1]}"
        else:
            fts_tier2_q = fts_tier1_q

        if is_disjunctive_query or market_only_query:
            fts_tier3_q = or_query
        elif len(spec_tokens) >= 4:
            fts_tier3_q = f"{spec_tokens[0]} {spec_tokens[1]}"
        elif len(spec_tokens) == 3:
            fts_tier3_q = f"{spec_tokens[0]} {spec_tokens[2]}"
        else:
            fts_tier3_q = fts_tier2_q

        fts_rank_ref_q = or_query
        title_ref_q = non_market_or

        fts_market_clause = (
            """
                          OR (
                              %s <> '{}'::text[]
                              AND market_scope::text = ANY(%s)
                          )
            """
            if market_only_query
            else ""
        )
        market_clause_params: tuple[object, ...] = (
            (inferred_markets, inferred_markets) if market_only_query else ()
        )
        src_list = [str(s).strip().lower() for s in (source_types or ()) if str(s).strip()]

        def _meta_filter(alias: str = "") -> tuple[str, tuple[object, ...]]:
            prefix = f"{alias}." if alias else ""
            clauses: list[str] = []
            f_params: list[object] = []
            if src_list:
                clauses.append(f"AND LOWER({prefix}source_type) = ANY(%s::text[])")
                f_params.append(src_list)
            if date_from is not None:
                clauses.append(
                    f"AND ({prefix}published_date IS NULL OR {prefix}published_date >= %s::date)"
                )
                f_params.append(date_from)
            if date_to is not None:
                clauses.append(
                    f"AND ({prefix}published_date IS NULL OR {prefix}published_date <= %s::date)"
                )
                f_params.append(date_to)
            return "\n                      ".join(clauses), tuple(f_params)

        _, _ = _meta_filter("")
        d_meta_sql, d_meta_params = _meta_filter("d")
        query = f"""
            WITH domain_size AS (
                SELECT COUNT(*) AS cnt FROM (
                    SELECT 1 FROM doc_chunks
                    WHERE domain_id = %s
                    ORDER BY doc_id ASC
                    LIMIT 51
                ) _ds
            ),
            scope_hint AS (
                SELECT %s::text[] AS markets, %s::text AS aliases, %s::text AS nm_or
            ),
            _fts_b1 AS MATERIALIZED (
                SELECT chunk_id, fts_doc, authority_weight
                FROM doc_chunks
                WHERE domain_id = %s
                  AND (%s::text IS NULL OR market_scope = %s)
                  AND authority_weight > 0.0
                  AND (%s OR NOT is_stale)
                  AND NOT is_low_signal
                  AND fts_doc @@ websearch_to_tsquery('english', %s)
                LIMIT %s
            ),
            _fts_b2 AS MATERIALIZED (
                SELECT chunk_id, fts_doc, authority_weight
                FROM doc_chunks
                WHERE domain_id = %s
                  AND (%s::text IS NULL OR market_scope = %s)
                  AND authority_weight > 0.0
                  AND (%s OR NOT is_stale)
                  AND NOT is_low_signal
                  AND fts_doc @@ websearch_to_tsquery('english', %s)
                LIMIT %s
            ),
            _fts_b3 AS MATERIALIZED (
                SELECT chunk_id, fts_doc, authority_weight
                FROM doc_chunks
                WHERE domain_id = %s
                  AND (%s::text IS NULL OR market_scope = %s)
                  AND authority_weight > 0.0
                  AND (%s OR NOT is_stale)
                  AND NOT is_low_signal
                  AND (
                      fts_doc @@ websearch_to_tsquery('english', %s)
                      {fts_market_clause}
                  )
                LIMIT %s
            ),
            fts_pool AS (
                (
                    SELECT chunk_id
                    FROM _fts_b1
                    ORDER BY ts_rank_cd(fts_doc, websearch_to_tsquery('english', %s))
                             * authority_weight DESC,
                             chunk_id ASC
                    LIMIT 120
                )
                UNION
                (
                    SELECT chunk_id
                    FROM _fts_b2
                    ORDER BY ts_rank_cd(fts_doc, websearch_to_tsquery('english', %s))
                             * authority_weight DESC,
                             chunk_id ASC
                    LIMIT 120
                )
                UNION
                (
                    SELECT chunk_id
                    FROM _fts_b3
                    ORDER BY ts_rank_cd(fts_doc, websearch_to_tsquery('english', %s))
                             * authority_weight DESC,
                             chunk_id ASC
                    LIMIT 120
                )
            ),
            fts_ranked AS (
                SELECT chunk_id,
                       fts_score,
                       ROW_NUMBER() OVER (
                           ORDER BY fts_score DESC, chunk_id
                       ) AS fts_rank
                FROM (
                    SELECT d.chunk_id,
                           (
                               ts_rank_cd(d.fts_doc, plainto_tsquery('english', %s)) * 3.0
                               + ts_rank_cd(d.fts_doc, websearch_to_tsquery('english', %s))
                               + ts_rank_cd(
                                   setweight(
                                       to_tsvector(
                                           'english',
                                           COALESCE(d.doc_title, '') || ' ' ||
                                           COALESCE(d.section_heading, '')
                                       ),
                                       'A'
                                   ),
                                   websearch_to_tsquery('english', sh.nm_or)
                               ) * 2.5
                               + CASE
                                   WHEN sh.markets <> '{{}}'::text[]
                                        AND d.market_scope::text = ANY(sh.markets)
                                        AND to_tsvector(
                                            'english',
                                            COALESCE(d.doc_title, '') || ' ' ||
                                            COALESCE(d.section_heading, '')
                                        ) @@ websearch_to_tsquery('english', sh.nm_or)
                                   THEN 0.50
                                   WHEN sh.markets <> '{{}}'::text[]
                                        AND d.market_scope::text = ANY(sh.markets)
                                   THEN 0.25
                                   ELSE 0.0
                                 END
                           ) * d.authority_weight AS fts_score
                    FROM fts_pool fp
                    JOIN doc_chunks d ON d.chunk_id = fp.chunk_id
                    CROSS JOIN scope_hint sh
                    WHERE d.domain_id = %s
                    ORDER BY fts_score DESC, d.chunk_id
                    LIMIT %s
                ) fts_sub
            ),
            vec_ranked AS (
                SELECT chunk_id,
                       vec_dist,
                       ROW_NUMBER() OVER (
                           ORDER BY vec_dist ASC, chunk_id
                       ) AS vec_rank
                FROM (
                    SELECT chunk_id, {vec_dist_expr} AS vec_dist
                    FROM doc_chunks
                    WHERE domain_id = %s
                      AND (%s::text IS NULL OR market_scope = %s)
                      AND authority_weight > 0.0
                      AND (%s OR NOT is_stale)
                      AND NOT is_low_signal
                      {vec_dim_clause}
                    ORDER BY {vec_dist_expr} ASC
                    LIMIT %s
                ) vec_sub
            ),
            base_candidates AS (
                SELECT chunk_id FROM fts_ranked
                UNION
                SELECT chunk_id FROM vec_ranked
            ),
            title_ranked AS (
                SELECT chunk_id,
                       title_score,
                       ROW_NUMBER() OVER (
                           ORDER BY title_score DESC, chunk_id
                       ) AS title_rank
                FROM (
                    SELECT d.chunk_id,
                           ts_rank_cd(
                               to_tsvector(
                                   'english',
                                   COALESCE(d.doc_title, '') || ' ' ||
                                   COALESCE(d.section_heading, '')
                               ),
                               websearch_to_tsquery('english', sh.nm_or)
                           ) * d.authority_weight AS title_score
                    FROM base_candidates bc
                    JOIN doc_chunks d ON d.chunk_id = bc.chunk_id
                    CROSS JOIN scope_hint sh
                    WHERE d.domain_id = %s
                      AND to_tsvector(
                          'english',
                          COALESCE(d.doc_title, '') || ' ' ||
                          COALESCE(d.section_heading, '')
                      ) @@ websearch_to_tsquery('english', sh.nm_or)
                    ORDER BY title_score DESC, d.chunk_id
                    LIMIT %s
                ) title_sub
            ),
            candidate_ids AS (
                SELECT chunk_id FROM base_candidates
            )
            SELECT d.chunk_id, d.doc_title, d.section_heading,
                   COALESCE(f.fts_rank, %s) AS fts_rank,
                   COALESCE(v.vec_rank, %s) AS vec_rank,
                   COALESCE(t.title_rank, %s) AS title_rank,
                   d.authority_weight,
                   COALESCE(f.fts_score, 0.0) AS fts_score,
                   CASE
                       WHEN COALESCE(v.vec_dist, {outer_dist_expr}) = 'NaN'::float8
                       THEN 0.0
                       ELSE GREATEST(
                           0.0, 1.0 - COALESCE(v.vec_dist, {outer_dist_expr})
                       )
                   END AS vec_cos,
                   COALESCE(t.title_score, 0.0) AS title_score,
                   LEFT(
                       COALESCE(d.contextual_header, '') || ' ' || d.verbatim_content,
                       2000
                   ) AS content_preview,
                   d.market_scope::text AS market_scope_val,
                   d.doc_id,
                   (SELECT cnt FROM domain_size) AS domain_cnt
            FROM candidate_ids c
            JOIN doc_chunks d ON d.chunk_id = c.chunk_id
            LEFT JOIN fts_ranked f ON d.chunk_id = f.chunk_id
            LEFT JOIN vec_ranked v ON d.chunk_id = v.chunk_id
            LEFT JOIN title_ranked t ON d.chunk_id = t.chunk_id
            WHERE d.domain_id = %s
              AND (%s::text IS NULL OR d.market_scope = %s)
              AND d.authority_weight > 0.0
              AND (%s OR NOT d.is_stale)
              AND NOT d.is_low_signal
              {d_meta_sql};
        """
        params: tuple[object, ...] = (
            domain_id,
            inferred_markets,
            inferred_alias_str,
            title_ref_q,
            domain_id,
            market_str,
            market_str,
            include_stale,
            fts_tier1_q,
            resolved_gin_limit,
            domain_id,
            market_str,
            market_str,
            include_stale,
            fts_tier2_q,
            resolved_gin_limit,
            domain_id,
            market_str,
            market_str,
            include_stale,
            fts_tier3_q,
            *market_clause_params,
            resolved_gin_limit,
            fts_tier1_q,
            fts_tier2_q,
            fts_tier3_q,
            and_query,
            fts_rank_ref_q,
            domain_id,
            candidate_pool,
            vec_literal,
            domain_id,
            market_str,
            market_str,
            include_stale,
            vec_literal,
            candidate_pool,
            domain_id,
            candidate_pool,
            penalty_rank,
            penalty_rank,
            penalty_rank,
            vec_literal,
            vec_literal,
            domain_id,
            market_str,
            market_str,
            include_stale,
            *d_meta_params,
        )
        rows = conn.execute(query, params).fetchall()
        scored_hits: list[tuple[float, float, float, str, CalibratedRankedSearchHit]] = []
        for r in rows:
            chunk_id = UUID(str(r[0]))
            doc_title = str(r[1])
            section_heading = str(r[2])
            fts_rank = int(str(r[3]))
            vec_rank = int(str(r[4]))
            title_rank = int(str(r[5]))
            auth_weight = float(str(r[6]))
            fts_score = float(str(r[7]))
            vec_cos = float(str(r[8]))
            title_score = float(str(r[9]))
            content_preview = str(r[10] or "")
            row_market_scope = str(r[11]) if r[11] is not None else None
            doc_id_str = str(r[12])
            domain_cnt = int(str(r[13])) if len(r) > 13 else 100
            is_scope_mismatch = bool(
                market_str is None
                and inferred_markets
                and row_market_scope
                and row_market_scope not in inferred_markets
                and _market_scope_aliases(row_market_scope, domain_id=domain_id)
            )

            base_rrf = compute_normalized_rrf(
                [title_rank, fts_rank, vec_rank], num_modalities=3, k=60
            )
            weighted_score = _apply_authority_score(base_rrf, auth_weight)
            calibrated_score, lexical_cov, is_boiler = _compute_calibrated_relevance(
                query_text=query_text,
                title=doc_title,
                section=section_heading,
                content=content_preview,
                cosine_similarity=vec_cos,
                bm25_score=fts_score,
                trigram_score=title_score,
                raw_rrf_score=base_rrf,
                authority_weight=auth_weight,
                market_scope=row_market_scope,
                domain_id=domain_id,
                scope_mismatch=is_scope_mismatch,
            )

            if domain_cnt > 8:
                if is_boiler:
                    continue
                passes_floor = (
                    (vec_cos >= 0.46 and (lexical_cov > 0.0 or not content_tokens))
                    or (vec_cos >= 0.50)
                    or (vec_rank <= 5 and vec_cos >= 0.48)
                    or (
                        relax_lexical_floor_for_reranker
                        and (vec_cos >= 0.42 or (vec_rank <= 25 and vec_cos >= 0.35))
                    )
                    or (
                        lexical_cov >= 0.34
                        and (vec_cos >= 0.18 or fts_score > 0.0 or title_score >= 0.18)
                    )
                    or (fts_score >= 0.20 and (lexical_cov >= 0.25 or vec_cos >= 0.25))
                )
                if not passes_floor:
                    continue
            if min_calibrated_score > 0.0 and calibrated_score < min_calibrated_score:
                continue

            hit = CalibratedRankedSearchHit(
                item_id=chunk_id,
                qualified_name_or_title=f"{doc_title} > {section_heading}",
                normalized_rrf_score=weighted_score,
                trigram_rank=title_rank,
                bm25_rank=fts_rank,
                vector_rank=vec_rank,
                cosine_similarity=round(vec_cos, 6),
                bm25_score=round(fts_score, 6),
                trigram_score=round(title_score, 6),
                raw_rrf_score=round(base_rrf, 6),
                calibrated_score=calibrated_score,
                domain_id=domain_id,
                lexical_coverage=lexical_cov,
                is_boilerplate=is_boiler,
            )
            rank_key = calibrated_score if domain_cnt > 8 else weighted_score
            scored_hits.append((rank_key, weighted_score, auth_weight, doc_id_str, hit))
        scored_hits.sort(key=lambda item: (item[0], item[1], item[2]), reverse=True)
        selected: list[RankedSearchHit] = []
        overflow: list[RankedSearchHit] = []
        per_doc_counts: dict[str, int] = {}
        max_primary_per_doc = 2
        for item in scored_hits:
            did_key = item[3]
            cnt = per_doc_counts.get(did_key, 0)
            if cnt < max_primary_per_doc:
                selected.append(item[4])
                per_doc_counts[did_key] = cnt + 1
                if len(selected) >= top_k:
                    break
            else:
                overflow.append(item[4])
        if len(selected) < top_k and overflow:
            selected.extend(overflow[: top_k - len(selected)])
        return selected
