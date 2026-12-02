"""PostgreSQL 17 FORCE RLS agentic retrieval tools (sibling windows & exact lexical)."""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Sequence
from datetime import date
from typing import Any

from psycopg import Connection

from context_scout.db.schema import DocChunkRecord

_DOC_CHUNK_SELECT_COLS = (
    "dc.chunk_id, dc.domain_id, dc.doc_id, dc.doc_title, dc.source_uri, "
    "dc.market_scope, dc.published_date, dc.authority_weight, dc.section_heading, "
    "dc.contextual_header, dc.verbatim_content, dc.metadata_json, dc.allowed_scopes, "
    "NULL::float4[] AS embedding, dc.source_type, dc.version_str, dc.is_stale, "
    "dc.stale_reason, dc.embedding_space_id, dc.chunk_ordinal, dc.is_low_signal, dc.tenant_id"
)

_TOKEN_CLEAN_RE = re.compile(r"[^A-Za-z0-9_.\-]+")


def _row_to_full_doc_chunk(row: tuple[object, ...]) -> DocChunkRecord:
    from context_scout.db.repos.pg_doc_chunks_search import _PgDocChunksSearchMixin

    return _PgDocChunksSearchMixin._row_to_doc_chunk_record(row)


def _normalize_tsquery_or(terms: Sequence[str]) -> str:
    cleaned: list[str] = []
    for raw in terms:
        tok = _TOKEN_CLEAN_RE.sub(" ", str(raw or "")).strip()
        if not tok:
            continue
        parts = [p for p in tok.split() if len(p) >= 2]
        if len(parts) == 1:
            cleaned.append(parts[0])
        elif len(parts) > 1:
            cleaned.append(f'"{" ".join(parts)}"')
    return " OR ".join(dict.fromkeys(cleaned[:16]))


class _PgDocAgenticToolsMixin:
    """Mixin adding index-backed window hydration & exact lexical search under FORCE RLS."""

    def fetch_doc_chunk_windows(
        self,
        conn: Connection[tuple[object, ...]],
        domain_id: str,
        doc_anchors: Sequence[tuple[str, int]],
        *,
        window_radius: int = 2,
        max_chunks_per_doc: int = 8,
        include_stale: bool = False,
    ) -> list[DocChunkRecord]:
        """Hydrates sibling chunks around (doc_id, chunk_ordinal) via natural lookup B-tree."""
        if not doc_anchors:
            return []
        radius = max(0, min(int(window_radius), 12))
        cap = max(1, min(int(max_chunks_per_doc), 32))
        doc_ids: list[str] = []
        center_ords: list[int] = []
        anchors_by_doc: dict[str, list[int]] = defaultdict(list)
        for did, ord_val in doc_anchors:
            s_did = str(did or "").strip()
            if not s_did:
                continue
            o_int = max(0, int(ord_val))
            doc_ids.append(s_did)
            center_ords.append(o_int)
            anchors_by_doc[s_did].append(o_int)
        if not doc_ids:
            return []

        sql = f"""
            WITH anchors AS (
                SELECT DISTINCT a.doc_id, a.center_ord
                FROM unnest(%s::text[], %s::int[]) AS a(doc_id, center_ord)
            )
            SELECT DISTINCT ON (dc.chunk_id) {_DOC_CHUNK_SELECT_COLS}
            FROM anchors a
            JOIN doc_chunks dc
              ON dc.domain_id = %s
             AND dc.doc_id = a.doc_id
             AND dc.chunk_ordinal BETWEEN GREATEST(0, a.center_ord - %s) AND (a.center_ord + %s)
            WHERE (%s OR NOT dc.is_stale)
            ORDER BY dc.chunk_id, dc.doc_id ASC, dc.chunk_ordinal ASC;
        """
        rows = conn.execute(
            sql,
            (doc_ids, center_ords, domain_id, radius, radius, bool(include_stale)),
        ).fetchall()

        by_doc: dict[str, list[DocChunkRecord]] = defaultdict(list)
        for r in rows:
            rec = _row_to_full_doc_chunk(r)
            by_doc[rec.doc_id].append(rec)

        out: list[DocChunkRecord] = []
        for did in dict.fromkeys(doc_ids):
            cands = by_doc.get(did, [])
            if len(cands) > cap:
                centers = anchors_by_doc[did]
                cands.sort(
                    key=lambda c: (
                        min(abs(c.chunk_ordinal - ctr) for ctr in centers),
                        c.chunk_ordinal,
                    )
                )
                cands = cands[:cap]
            cands.sort(key=lambda c: (c.chunk_ordinal, str(c.chunk_id)))
            out.extend(cands)
        return out

    def search_doc_chunks_lexical_exact(
        self,
        conn: Connection[tuple[object, ...]],
        domain_id: str,
        exact_terms: Sequence[str],
        *,
        phrase_queries: Sequence[str] = (),
        source_types: Sequence[str] | None = None,
        date_from: date | None = None,
        date_to: date | None = None,
        top_k: int = 15,
        include_stale: bool = False,
    ) -> list[DocChunkRecord]:
        """Executes index-backed fts_doc exact/phrase search with optional filters."""
        or_q = _normalize_tsquery_or([*exact_terms, *phrase_queries])
        if not or_q:
            return []
        phrase_list = [p.strip() for p in phrase_queries if p and p.strip()][:4]
        src_list = [str(s).strip().lower() for s in (source_types or ()) if str(s).strip()]
        limit_k = max(1, min(int(top_k), 50))

        phrase_boost_parts: list[str] = []
        phrase_params: list[Any] = []
        for ph in phrase_list:
            phrase_boost_parts.append(
                "ts_rank_cd(dc.fts_doc, phraseto_tsquery('english', %s)) * 4.0"
            )
            phrase_params.append(ph)
        phrase_expr = (" + " + " + ".join(phrase_boost_parts)) if phrase_boost_parts else ""

        src_sql = "AND LOWER(dc.source_type) = ANY(%s::text[])" if src_list else ""
        df_sql = (
            "AND (dc.published_date IS NULL OR dc.published_date >= %s::date)"
            if date_from is not None
            else ""
        )
        dt_sql = (
            "AND (dc.published_date IS NULL OR dc.published_date <= %s::date)"
            if date_to is not None
            else ""
        )
        filter_params: list[Any] = [domain_id]
        if src_list:
            filter_params.append(src_list)
        if date_from is not None:
            filter_params.append(date_from)
        if date_to is not None:
            filter_params.append(date_to)

        sql = f"""
            WITH q AS (
                SELECT websearch_to_tsquery('english', %s) AS tsq
            ),
            pool AS (
                SELECT dc.chunk_id
                FROM doc_chunks dc, q
                WHERE dc.domain_id = %s
                  AND (%s OR NOT dc.is_stale)
                  AND NOT dc.is_low_signal
                  AND dc.authority_weight > 0.0
                  AND dc.fts_doc @@ q.tsq
                LIMIT 250
            )
            SELECT {_DOC_CHUNK_SELECT_COLS}
            FROM pool p
            JOIN doc_chunks dc ON dc.chunk_id = p.chunk_id
            CROSS JOIN q
            WHERE dc.domain_id = %s
              {src_sql}
              {df_sql}
              {dt_sql}
            ORDER BY (
                (
                    ts_rank_cd(
                        to_tsvector(
                            'english',
                            COALESCE(dc.doc_title, '') || ' ' || COALESCE(dc.section_heading, '')
                        ),
                        q.tsq
                    ) * 2.5
                    + ts_rank_cd(dc.fts_doc, q.tsq)
                    {phrase_expr}
                ) * dc.authority_weight
            ) DESC,
            dc.published_date DESC NULLS LAST,
            dc.doc_id ASC,
            dc.chunk_ordinal ASC
            LIMIT %s;
        """
        params: tuple[Any, ...] = (
            or_q,
            domain_id,
            bool(include_stale),
            *filter_params,
            *phrase_params,
            limit_k,
        )
        rows = conn.execute(sql, params).fetchall()
        return [_row_to_full_doc_chunk(r) for r in rows]

    def fetch_agentic_candidate_pool(
        self,
        conn: Connection[tuple[object, ...]],
        domain_id: str,
        query_embedding: Sequence[float],
        websearch_probes: Sequence[str],
        *,
        vec_limit: int = 220,
        per_probe_limit: int = 45,
        include_stale: bool = False,
    ) -> list[tuple[DocChunkRecord, float, int]]:
        """Executes single-round-trip HNSW + multi-branch FTS pool without BitmapOr starvation."""
        q_dim = len(query_embedding)
        if q_dim < 128 or q_dim > 4096:
            raise ValueError(f"Query embedding dimension must be in [128, 4096], got {q_dim}")
        vec_lit = "[" + ",".join(f"{float(v):.6f}" for v in query_embedding) + "]"
        v_lim = max(10, min(int(vec_limit), 400))
        f_lim = max(5, min(int(per_probe_limit), 100))
        probes = [p.strip() for p in websearch_probes if p and p.strip()][:6]

        fts_unions: list[str] = []
        f_params: list[Any] = []
        for b_idx, pq_str in enumerate(probes):
            fts_unions.append(
                f"(SELECT chunk_id, {b_idx} AS b_prio FROM doc_chunks "
                "WHERE domain_id = %s AND (%s OR NOT is_stale) AND NOT is_low_signal "
                "AND authority_weight > 0.0 "
                f"AND fts_doc @@ websearch_to_tsquery('english', %s) LIMIT {f_lim})"
            )
            f_params.extend([domain_id, bool(include_stale), pq_str])
        fts_sql = (
            " UNION ALL ".join(fts_unions)
            if fts_unions
            else "SELECT NULL::uuid AS chunk_id, 99 AS b_prio WHERE FALSE"
        )
        sql = f"""
            WITH v AS (
                SELECT chunk_id
                FROM doc_chunks
                WHERE domain_id = %s
                  AND (%s OR NOT is_stale)
                  AND NOT is_low_signal
                  AND authority_weight > 0.0
                  AND vector_dims(embedding_halfvec) = {q_dim}
                ORDER BY embedding_halfvec::halfvec({q_dim}) <=> %s::halfvec({q_dim}) ASC
                LIMIT {v_lim}
            ),
            f AS (
                SELECT chunk_id, MIN(b_prio) AS best_b
                FROM ({fts_sql}) _f
                GROUP BY chunk_id
            ),
            u AS (
                SELECT chunk_id FROM v
                UNION
                SELECT chunk_id FROM f
            )
            SELECT {_DOC_CHUNK_SELECT_COLS},
                   CASE
                       WHEN (dc.embedding_halfvec::halfvec({q_dim}) <=> %s::halfvec({q_dim}))
                            = 'NaN'::float8
                       THEN 0.0
                       ELSE GREATEST(
                           0.0,
                           1.0 - (dc.embedding_halfvec::halfvec({q_dim}) <=> %s::halfvec({q_dim}))
                       )
                   END AS cos,
                   COALESCE(f.best_b, 99) AS f_prio
            FROM u
            JOIN doc_chunks dc ON dc.chunk_id = u.chunk_id
            LEFT JOIN f ON f.chunk_id = u.chunk_id
            WHERE dc.domain_id = %s;
        """
        params: tuple[Any, ...] = (
            domain_id,
            bool(include_stale),
            vec_lit,
            *f_params,
            vec_lit,
            vec_lit,
            domain_id,
        )
        rows = conn.execute(sql, params).fetchall()
        out: list[tuple[DocChunkRecord, float, int]] = []
        for r in rows:
            rec = _row_to_full_doc_chunk(r[:22])
            cos_val = float(str(r[22] or 0.0))
            f_prio = int(str(r[23] or 99))
            out.append((rec, cos_val, f_prio))
        return out
