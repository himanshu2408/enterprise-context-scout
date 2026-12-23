"""PostgreSQL 17 FORCE RLS typed search tools (grep_chunks, list_docs_by_metadata, etc.)."""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Sequence
from datetime import date
from typing import Any, Final

from psycopg import Connection

from context_scout.db.repos.pg_doc_agentic_tools import (
    _DOC_CHUNK_SELECT_COLS,
    _build_metadata_where,
    _build_quorum_anchor_tsquery,
    _build_stale_where,
    _build_title_anchor_tsquery,
    _clean_probe_text,
    _default_fts_gin_scan_limit,
    _filter_existing_source_types,
    _format_scope_gin_where,
    _read_principal_scopes,
    _row_to_full_doc_chunk,
)
from context_scout.db.repos.pg_doc_graph_tools import (
    DocSummaryHit,
    EntityNeighborHit,
    _PgDocGraphToolsMixin,
    build_doc_recency_metadata_map,
    compute_doc_recency_ranks,
    extract_toc_ordinal_windows,
    format_effective_date_recency_header,
)
from context_scout.db.repos.pg_lexical_bm25 import (
    PG_ENGLISH_STOPWORDS as _PG_ENGLISH_STOPWORDS,
)
from context_scout.db.repos.pg_lexical_bm25 import (
    build_compound_tsquery_expr,
    is_pg_bm25_enabled,
    search_lexical_exact_bm25,
)
from context_scout.db.schema import DocChunkRecord
from context_scout.retrieval.zoekt.query_builder import (
    RE2SyntaxError,
    compile_re2,
    validate_re2_pattern,
)

MAX_GREP_PATTERN_LENGTH: Final[int] = 256
MAX_GREP_SCAN_ROWS: Final[int] = 10_000
MAX_METADATA_HEAP_SCAN_ROWS: Final[int] = 4_000

_LITERAL_SEED_WORD_RE = re.compile(r"[A-Za-z0-9]+(?:-[A-Za-z0-9]+)*")
_METADATA_STOPWORDS: frozenset[str] = frozenset(
    {
        "the",
        "and",
        "for",
        "with",
        "from",
        "that",
        "this",
        "what",
        "which",
        "who",
        "when",
        "where",
        "why",
        "how",
        "are",
        "was",
        "were",
        "have",
        "has",
        "had",
        "into",
        "across",
        "about",
        "all",
        "any",
    }
)


def validate_grep_pattern(
    pattern: str,
    *,
    is_regex: bool = False,
    case_sensitive: bool = False,
    max_length: int = MAX_GREP_PATTERN_LENGTH,
) -> str:
    """Validates grep pattern length and enforces O(n) RE2 bounds when is_regex=True."""
    raw = str(pattern or "")
    if not raw.strip():
        raise RE2SyntaxError("Grep pattern must be a non-empty string.")
    if "\x00" in raw:
        raise RE2SyntaxError("Grep pattern cannot contain NUL bytes.")
    if len(raw) > max_length:
        raise RE2SyntaxError(f"Grep pattern length {len(raw)} exceeds maximum {max_length}.")
    if is_regex:
        validate_re2_pattern(raw, max_pattern_length=max_length)
        compile_re2(raw, case_insensitive=not case_sensitive)
    return raw


def _extract_grep_fts_seed(pattern: str, *, is_regex: bool) -> str | None:
    """Extracts conjunctive FTS seed tokens from literal or regex pattern without OR scans."""
    candidate = pattern
    if is_regex:
        # Strip regex escapes, character classes, and quantifier fragments before extracting words.
        candidate = re.sub(r"\\[dDwWsSbBAZz]|\[[^\]]*\]|\{\d+(?:,\d*)?\}", " ", candidate)
    words: list[str] = []
    for tok in _LITERAL_SEED_WORD_RE.findall(candidate):
        if len(tok.replace("-", "")) < 3:
            continue
        low = tok.lower()
        if low not in words:
            words.append(low)
        if len(words) >= 4:
            break
    if not words:
        return None
    return " ".join(words)


def _clean_metadata_query_tokens(query_tokens: Sequence[str] | None) -> str | None:
    """Normalizes query tokens into space-joined non-stopword seeds without OR scans."""
    if not query_tokens:
        return None
    clean: list[str] = []
    for raw in query_tokens:
        for tok in _LITERAL_SEED_WORD_RE.findall(_clean_probe_text(raw)):
            low = tok.lower()
            if (
                len(low.replace("-", "")) < 2
                or low in _METADATA_STOPWORDS
                or low in _PG_ENGLISH_STOPWORDS
            ):
                continue
            if low not in clean:
                clean.append(low)
            if len(clean) >= 16:
                return " ".join(clean)
    return " ".join(clean) if clean else None


def select_doc_section_chunks(
    chunks: Sequence[DocChunkRecord],
    *,
    section_query: str | None = None,
    max_chunks: int = 12,
) -> list[DocChunkRecord]:
    """Selects section-matched chunks plus +/-1 same-section siblings in ordinal order."""
    cap = max(1, min(int(max_chunks), 32))
    if not chunks:
        return []
    clean_sq = " ".join(_clean_probe_text(section_query).split()).lower()
    if not clean_sq:
        return list(chunks[:cap])

    sq_tokens = [t for t in clean_sq.split() if len(t) >= 2]
    matched_ordinals: set[int] = set()
    matched_sections: set[str] = set()
    for ch in chunks:
        sec_low = ch.section_heading.lower()
        hay = f"{sec_low} {ch.contextual_header.lower()} {ch.verbatim_content.lower()}"
        sec_hit = clean_sq in sec_low or (sq_tokens and all(t in sec_low for t in sq_tokens))
        body_hit = clean_sq in hay or (
            sq_tokens and sum(1 for t in sq_tokens if t in hay) >= max(1, len(sq_tokens) // 2 + 1)
        )
        if sec_hit or body_hit:
            matched_ordinals.add(ch.chunk_ordinal)
            if sec_low.strip():
                matched_sections.add(sec_low.strip())

    if not matched_ordinals:
        return list(chunks[:cap])

    expanded_ordinals: set[int] = set()
    for o in matched_ordinals:
        expanded_ordinals.update((max(0, o - 1), o, o + 1))

    selected = [
        ch
        for ch in chunks
        if ch.chunk_ordinal in expanded_ordinals
        or (ch.section_heading.strip().lower() in matched_sections)
    ]
    by_ord: dict[int, list[DocChunkRecord]] = defaultdict(list)
    for ch in selected:
        by_ord[ch.chunk_ordinal].append(ch)
    ordered: list[DocChunkRecord] = []
    for ord_k in sorted(by_ord):
        ordered.extend(by_ord[ord_k])
    return ordered[:cap]


class _PgDocAgenticSearchToolsMixin(_PgDocGraphToolsMixin):
    """Mixin adding typed read-only FORCE RLS search tools for selective multi-hop retrieval."""

    def grep_chunks(
        self,
        conn: Connection[tuple[object, ...]],
        domain_id: str,
        pattern: str,
        *,
        is_regex: bool = False,
        case_sensitive: bool = False,
        source_types: Sequence[str] | None = None,
        doc_ids: Sequence[str] | None = None,
        published_after: date | None = None,
        published_before: date | None = None,
        top_k: int = 20,
        include_stale: bool = False,
        max_scan_rows: int = 5000,
        fts_gin_scan_limit: int | None = None,
    ) -> list[DocChunkRecord]:
        """Exact substring or O(n)-validated regex grep over visible doc_chunks under FORCE RLS."""
        validated = validate_grep_pattern(pattern, is_regex=is_regex, case_sensitive=case_sensitive)
        compiled_rx = (
            compile_re2(validated, case_insensitive=not case_sensitive) if is_regex else None
        )
        conn.execute("SET LOCAL jit = off;")

        limit_k = max(1, min(int(top_k), 60))
        scan_cap = max(50, min(int(max_scan_rows), MAX_GREP_SCAN_ROWS))
        gin_cap = max(
            100,
            min(
                int(fts_gin_scan_limit)
                if fts_gin_scan_limit is not None
                else _default_fts_gin_scan_limit(),
                500_000,
            ),
        )
        clean_doc_ids = [
            s for s in dict.fromkeys(str(d or "").strip() for d in (doc_ids or ())) if s
        ][:50]

        scopes = _read_principal_scopes(conn)
        eff_source_types = _filter_existing_source_types(
            conn, domain_id, source_types, include_stale=include_stale, scopes=scopes
        )
        if eff_source_types is not None and not eff_source_types:
            return []
        stale_sql = _build_stale_where(alias="dc", include_stale=include_stale)
        scope_sql, scope_params = _format_scope_gin_where(scopes, alias="dc")
        meta_sql, meta_params = _build_metadata_where(
            alias="dc",
            source_types=eff_source_types,
            published_after=published_after,
            published_before=published_before,
        )

        fts_seed = None if clean_doc_ids else _extract_grep_fts_seed(validated, is_regex=is_regex)
        if clean_doc_ids:
            cte_sql = f"""
                _grep_pool AS MATERIALIZED (
                    SELECT {_DOC_CHUNK_SELECT_COLS}
                    FROM doc_chunks dc
                    WHERE dc.domain_id = %s
                      AND dc.doc_id = ANY(%s::text[])
                      {stale_sql}
                      AND NOT dc.is_low_signal
                      AND dc.authority_weight > 0.0
                      {scope_sql}
                      {meta_sql}
                    ORDER BY dc.doc_id ASC, dc.chunk_ordinal ASC
                    LIMIT %s
                )
            """
            cte_params: list[Any] = [
                domain_id,
                clean_doc_ids,
                *scope_params,
                *meta_params,
                scan_cap,
            ]
        elif fts_seed:
            cte_sql = f"""
                _grep_ids AS MATERIALIZED (
                    SELECT dc.chunk_id
                    FROM doc_chunks dc
                    WHERE dc.domain_id = %s
                      {stale_sql}
                      AND NOT dc.is_low_signal
                      AND dc.authority_weight > 0.0
                      {scope_sql}
                      {meta_sql}
                      AND dc.fts_doc @@ plainto_tsquery('english', %s)
                    LIMIT %s
                ),
                _grep_pool AS MATERIALIZED (
                    SELECT {_DOC_CHUNK_SELECT_COLS}
                    FROM _grep_ids g
                    JOIN doc_chunks dc ON dc.chunk_id = g.chunk_id
                    WHERE dc.domain_id = %s
                )
            """
            cte_params = [
                domain_id,
                *scope_params,
                *meta_params,
                fts_seed,
                gin_cap,
                domain_id,
            ]
        else:
            cte_sql = f"""
                _grep_pool AS MATERIALIZED (
                    SELECT {_DOC_CHUNK_SELECT_COLS}
                    FROM doc_chunks dc
                    WHERE dc.domain_id = %s
                      {stale_sql}
                      AND NOT dc.is_low_signal
                      AND dc.authority_weight > 0.0
                      {scope_sql}
                      {meta_sql}
                    LIMIT %s
                )
            """
            cte_params = [domain_id, *scope_params, *meta_params, scan_cap]

        hay_expr = (
            "COALESCE(p.doc_title, '') || ' ' || COALESCE(p.section_heading, '') || ' ' || "
            "COALESCE(p.verbatim_content, '')"
        )
        if is_regex:
            # Skip SQL regex execution for Thompson-NFA shapes; filter linearly in Python below.
            if compiled_rx is not None and compiled_rx.uses_thompson_nfa:
                match_sql = "TRUE"
                match_params: list[Any] = []
                fetch_limit = scan_cap
            else:
                op = "~" if case_sensitive else "~*"
                match_sql = f"({hay_expr}) {op} %s"
                match_params = [validated]
                fetch_limit = limit_k
        else:
            if case_sensitive:
                match_sql = f"STRPOS({hay_expr}, %s) > 0"
                match_params = [validated]
            else:
                match_sql = f"STRPOS(LOWER({hay_expr}), LOWER(%s)) > 0"
                match_params = [validated]
            fetch_limit = limit_k

        sql = f"""
            WITH {cte_sql}
            SELECT p.chunk_id, p.domain_id, p.doc_id, p.doc_title, p.source_uri,
                   p.market_scope, p.published_date, p.authority_weight, p.section_heading,
                   p.contextual_header, p.verbatim_content, p.metadata_json, p.allowed_scopes,
                   NULL::float4[] AS embedding, p.source_type, p.version_str, p.is_stale,
                   p.stale_reason, p.embedding_space_id, p.chunk_ordinal, p.is_low_signal,
                   p.tenant_id
            FROM _grep_pool p
            WHERE {match_sql}
            ORDER BY p.authority_weight DESC, p.published_date DESC NULLS LAST,
                     p.doc_id ASC, p.chunk_ordinal ASC
            LIMIT %s;
        """
        rows = conn.execute(sql, (*cte_params, *match_params, fetch_limit)).fetchall()
        records = [_row_to_full_doc_chunk(r) for r in rows]
        if compiled_rx is not None:
            records = [
                rec
                for rec in records
                if compiled_rx.contains(
                    f"{rec.doc_title} {rec.section_heading} {rec.verbatim_content}"
                )
            ]
        return records[:limit_k]

    def list_docs_by_metadata(
        self,
        conn: Connection[tuple[object, ...]],
        domain_id: str,
        *,
        source_types: Sequence[str] | None = None,
        title_query: str | None = None,
        query_tokens: Sequence[str] | None = None,
        published_after: date | None = None,
        published_before: date | None = None,
        limit: int = 30,
        include_stale: bool = False,
        fts_gin_scan_limit: int | None = None,
    ) -> list[DocChunkRecord]:
        """Lists distinct visible docs matching metadata/FTS filters under FORCE RLS."""
        conn.execute("SET LOCAL jit = off;")
        limit_k = max(1, min(int(limit), 80))
        gin_cap = max(
            100,
            min(
                int(fts_gin_scan_limit)
                if fts_gin_scan_limit is not None
                else _default_fts_gin_scan_limit(),
                500_000,
            ),
        )
        clean_title = " ".join(_clean_probe_text(title_query).split())
        fts_seed = None if clean_title else _clean_metadata_query_tokens(query_tokens)

        scopes = _read_principal_scopes(conn)
        eff_source_types = _filter_existing_source_types(
            conn, domain_id, source_types, include_stale=include_stale, scopes=scopes
        )
        if eff_source_types is not None and not eff_source_types:
            return []
        stale_sql = _build_stale_where(alias="dc", include_stale=include_stale)
        scope_sql, scope_params = _format_scope_gin_where(scopes, alias="dc")
        meta_sql, meta_params = _build_metadata_where(
            alias="dc",
            source_types=eff_source_types,
            published_after=published_after,
            published_before=published_before,
        )

        if clean_title:
            has_lex_row = (
                conn.execute(
                    "SELECT 1 FROM doc_corpus_stats WHERE domain_id = %s LIMIT 1;",
                    (domain_id,),
                ).fetchone()
                if is_pg_bm25_enabled() and hasattr(conn, "info")
                else None
            )
            title_cap = min(gin_cap, 400)
            if has_lex_row is not None:
                comp_title_tsq = build_compound_tsquery_expr(clean_title, max_terms=6)
                t_fn = "to_tsquery" if comp_title_tsq else "plainto_tsquery"
                t_arg = comp_title_tsq or clean_title
                dcl_stale = _build_stale_where(alias="dcl", include_stale=include_stale)
                dcl_scope, dcl_scope_p = _format_scope_gin_where(scopes, alias="dcl")
                dcl_meta, dcl_meta_p = _build_metadata_where(
                    alias="dcl",
                    source_types=eff_source_types,
                    published_after=published_after,
                    published_before=published_before,
                )
                cte_sql = f"""
                    _meta_pool AS MATERIALIZED (
                        SELECT dcl.chunk_id,
                               ts_rank_cd(dcl.title_fts, {t_fn}('english', %s)) AS rank_score
                        FROM doc_chunk_lexical dcl
                        WHERE dcl.domain_id = %s
                          {dcl_stale}
                          AND NOT dcl.is_low_signal
                          AND dcl.authority_weight > 0.0
                          {dcl_scope}
                          {dcl_meta}
                          AND dcl.title_fts @@ {t_fn}('english', %s)
                        LIMIT %s
                    )
                """
                cte_params = [
                    t_arg,
                    domain_id,
                    *dcl_scope_p,
                    *dcl_meta_p,
                    t_arg,
                    title_cap,
                ]
            else:
                title_tsq = _build_title_anchor_tsquery(clean_title)
                t_fn = "to_tsquery" if title_tsq else "plainto_tsquery"
                t_arg = title_tsq or clean_title
                cte_sql = f"""
                    _meta_fts AS MATERIALIZED (
                        SELECT dc.chunk_id, dc.doc_title, dc.section_heading
                        FROM doc_chunks dc
                        WHERE dc.domain_id = %s
                          {stale_sql}
                          AND NOT dc.is_low_signal
                          AND dc.authority_weight > 0.0
                          {scope_sql}
                          {meta_sql}
                          AND dc.fts_doc @@ {t_fn}('english', %s)
                        LIMIT %s
                    ),
                    _meta_pool AS MATERIALIZED (
                        SELECT m.chunk_id, 0.0::float8 AS rank_score
                        FROM _meta_fts m
                        WHERE to_tsvector(
                            'english',
                            COALESCE(m.doc_title, '') || ' ' || COALESCE(m.section_heading, '')
                        ) @@ {t_fn}('english', %s)
                    )
                """
                cte_params = [
                    domain_id,
                    *scope_params,
                    *meta_params,
                    t_arg,
                    title_cap,
                    t_arg,
                ]
        elif fts_seed:
            bm25_meta_hits = (
                search_lexical_exact_bm25(
                    conn,
                    domain_id,
                    exact_terms=fts_seed.split(),
                    phrase_queries=(),
                    clean_title="",
                    scopes=scopes,
                    stale_sql=stale_sql,
                    scope_sql=scope_sql,
                    scope_params=scope_params,
                    meta_sql=meta_sql,
                    meta_params=meta_params,
                    gin_cap=gin_cap,
                    limit_k=limit_k,
                    row_to_chunk_fn=_row_to_full_doc_chunk,
                    chunk_select_cols=_DOC_CHUNK_SELECT_COLS,
                )
                if is_pg_bm25_enabled() and hasattr(conn, "info")
                else None
            )
            if bm25_meta_hits is not None:
                dedup_docs: list[DocChunkRecord] = []
                seen_dids: set[str] = set()
                for rec in bm25_meta_hits:
                    if rec.doc_id not in seen_dids:
                        seen_dids.add(rec.doc_id)
                        dedup_docs.append(rec)
                        if len(dedup_docs) >= limit_k:
                            break
                return dedup_docs
            quorum_tsq = _build_quorum_anchor_tsquery([fts_seed])
            ts_fn = "to_tsquery" if quorum_tsq else "plainto_tsquery"
            ts_arg = quorum_tsq or fts_seed
            cte_sql = f"""
                _meta_ids AS MATERIALIZED (
                    SELECT dc.chunk_id
                    FROM doc_chunks dc
                    WHERE dc.domain_id = %s
                      {stale_sql}
                      AND NOT dc.is_low_signal
                      AND dc.authority_weight > 0.0
                      {scope_sql}
                      {meta_sql}
                      AND dc.fts_doc @@ {ts_fn}('english', %s)
                    LIMIT 300
                ),
                _meta_pool AS MATERIALIZED (
                    SELECT dc.chunk_id,
                           ts_rank_cd(dc.fts_doc, {ts_fn}('english', %s)) AS rank_score
                    FROM _meta_ids mi
                    JOIN doc_chunks dc ON dc.chunk_id = mi.chunk_id
                    WHERE dc.domain_id = %s
                )
            """
            cte_params = [
                domain_id,
                *scope_params,
                *meta_params,
                ts_arg,
                ts_arg,
                domain_id,
            ]
        else:
            # Zero-token pure metadata listing: strictly bounded scan.
            cte_sql = f"""
                _meta_pool AS MATERIALIZED (
                    SELECT dc.chunk_id, 0.0::float8 AS rank_score
                    FROM doc_chunks dc
                    WHERE dc.domain_id = %s
                      {stale_sql}
                      AND NOT dc.is_low_signal
                      AND dc.authority_weight > 0.0
                      {scope_sql}
                      {meta_sql}
                    LIMIT {MAX_METADATA_HEAP_SCAN_ROWS}
                )
            """
            cte_params = [domain_id, *scope_params, *meta_params]

        sql = f"""
            WITH {cte_sql},
            per_doc AS (
                SELECT DISTINCT ON (dc.doc_id) {_DOC_CHUNK_SELECT_COLS},
                       mp.rank_score AS _meta_rank
                FROM _meta_pool mp
                JOIN doc_chunks dc ON dc.chunk_id = mp.chunk_id
                WHERE dc.domain_id = %s
                ORDER BY dc.doc_id ASC, mp.rank_score DESC, dc.chunk_ordinal ASC, dc.chunk_id ASC
            )
            SELECT chunk_id, domain_id, doc_id, doc_title, source_uri, market_scope,
                   published_date, authority_weight, section_heading, contextual_header,
                   verbatim_content, metadata_json, allowed_scopes, NULL::float4[] AS embedding,
                   source_type, version_str, is_stale, stale_reason, embedding_space_id,
                   chunk_ordinal, is_low_signal, tenant_id
            FROM per_doc
            ORDER BY _meta_rank DESC, authority_weight DESC,
                     published_date DESC NULLS LAST, doc_id ASC
            LIMIT %s;
        """
        rows = conn.execute(sql, (*cte_params, domain_id, limit_k)).fetchall()
        return [_row_to_full_doc_chunk(r) for r in rows]

    def read_doc_section(
        self,
        conn: Connection[tuple[object, ...]],
        domain_id: str,
        doc_id: str,
        *,
        section_query: str | None = None,
        start_ordinal: int = 0,
        max_chunks: int = 12,
        include_stale: bool = False,
    ) -> list[DocChunkRecord]:
        """Reads ordered section-matched chunks using section_heading + doc_summaries.toc_json."""
        clean_doc_id = str(doc_id or "").strip()
        if not clean_doc_id:
            return []
        min_ord = max(0, int(start_ordinal))
        clean_sq = " ".join(_clean_probe_text(section_query).split())
        toc_windows: list[tuple[int, int]] = []
        if clean_sq and hasattr(conn, "info"):
            toc_row = conn.execute(
                "SELECT toc_json FROM doc_summaries WHERE domain_id = %s AND doc_id = %s LIMIT 1;",
                (domain_id, clean_doc_id),
            ).fetchone()
            if toc_row and toc_row[0]:
                toc_windows = extract_toc_ordinal_windows(toc_row[0], clean_sq)

        if toc_windows:
            min_ords = [max(min_ord, w_min) for w_min, _ in toc_windows]
            max_ords = [max(min_ord, w_max) for _, w_max in toc_windows]
            sql = f"""
                WITH toc_win AS (
                    SELECT w.min_ord, w.max_ord
                    FROM unnest(%s::int[], %s::int[]) AS w(min_ord, max_ord)
                )
                SELECT DISTINCT ON (dc.chunk_id) {_DOC_CHUNK_SELECT_COLS}
                FROM toc_win w
                JOIN doc_chunks dc
                  ON dc.domain_id = %s
                 AND dc.doc_id = %s
                 AND dc.chunk_ordinal BETWEEN w.min_ord AND w.max_ord
                WHERE (%s OR NOT dc.is_stale)
                ORDER BY dc.chunk_id, dc.chunk_ordinal ASC
                LIMIT 64;
            """
            rows = conn.execute(
                sql,
                (min_ords, max_ords, domain_id, clean_doc_id, bool(include_stale)),
            ).fetchall()
            chunks = sorted(
                (_row_to_full_doc_chunk(r) for r in rows),
                key=lambda c: (c.chunk_ordinal, str(c.chunk_id)),
            )
            if chunks:
                return select_doc_section_chunks(
                    chunks, section_query=section_query, max_chunks=max_chunks
                )

        if clean_sq and hasattr(conn, "info"):
            sec_sql = f"""
                SELECT {_DOC_CHUNK_SELECT_COLS}
                FROM doc_chunks dc
                WHERE dc.domain_id = %s
                  AND dc.doc_id = %s
                  AND dc.chunk_ordinal >= %s
                  AND (%s OR NOT dc.is_stale)
                  AND LOWER(COALESCE(dc.section_heading, '')) LIKE %s
                ORDER BY dc.chunk_ordinal ASC, dc.chunk_id ASC
                LIMIT 32;
            """
            sec_rows = conn.execute(
                sec_sql,
                (
                    domain_id,
                    clean_doc_id,
                    min_ord,
                    bool(include_stale),
                    f"%{clean_sq.lower()}%",
                ),
            ).fetchall()
            if sec_rows:
                sec_chunks = [_row_to_full_doc_chunk(r) for r in sec_rows]
                return select_doc_section_chunks(
                    sec_chunks, section_query=section_query, max_chunks=max_chunks
                )

        sql = f"""
            SELECT {_DOC_CHUNK_SELECT_COLS}
            FROM doc_chunks dc
            WHERE dc.domain_id = %s
              AND dc.doc_id = %s
              AND dc.chunk_ordinal >= %s
              AND (%s OR NOT dc.is_stale)
            ORDER BY dc.chunk_ordinal ASC, dc.chunk_id ASC
            LIMIT 64;
        """
        rows = conn.execute(
            sql,
            (domain_id, clean_doc_id, min_ord, bool(include_stale)),
        ).fetchall()
        chunks = [_row_to_full_doc_chunk(r) for r in rows]
        return select_doc_section_chunks(chunks, section_query=section_query, max_chunks=max_chunks)

    def grep_corpus_exact(
        self,
        conn: Connection[tuple[object, ...]],
        domain_id: str,
        pattern: str,
        *,
        is_regex: bool = False,
        case_sensitive: bool = False,
        source_types: Sequence[str] | None = None,
        doc_ids: Sequence[str] | None = None,
        published_after: date | None = None,
        published_before: date | None = None,
        top_k: int = 20,
        include_stale: bool = False,
        fts_gin_scan_limit: int | None = None,
    ) -> list[DocChunkRecord]:
        """GIN-indexed doc_chunk_lexical.body_fts (+ title_fts) exact grep under FORCE RLS."""
        validated = validate_grep_pattern(pattern, is_regex=is_regex, case_sensitive=case_sensitive)
        compiled_rx = (
            compile_re2(validated, case_insensitive=not case_sensitive) if is_regex else None
        )
        clean_doc_ids = [
            s for s in dict.fromkeys(str(d or "").strip() for d in (doc_ids or ())) if s
        ][:50]
        has_lex_row = (
            conn.execute(
                "SELECT 1 FROM doc_chunk_lexical WHERE domain_id = %s LIMIT 1;",
                (domain_id,),
            ).fetchone()
            if not clean_doc_ids and hasattr(conn, "info")
            else None
        )
        fts_seed = None if clean_doc_ids else _extract_grep_fts_seed(validated, is_regex=is_regex)
        if has_lex_row is None or not fts_seed:
            return self.grep_chunks(
                conn,
                domain_id,
                validated,
                is_regex=is_regex,
                case_sensitive=case_sensitive,
                source_types=source_types,
                doc_ids=doc_ids,
                published_after=published_after,
                published_before=published_before,
                top_k=top_k,
                include_stale=include_stale,
                fts_gin_scan_limit=fts_gin_scan_limit,
            )

        conn.execute("SET LOCAL jit = off;")
        limit_k = max(1, min(int(top_k), 60))
        gin_cap = max(
            100,
            min(
                int(fts_gin_scan_limit)
                if fts_gin_scan_limit is not None
                else _default_fts_gin_scan_limit(),
                500_000,
            ),
        )
        scopes = _read_principal_scopes(conn)
        eff_source_types = _filter_existing_source_types(
            conn, domain_id, source_types, include_stale=include_stale, scopes=scopes
        )
        if eff_source_types is not None and not eff_source_types:
            return []

        dcl_stale = _build_stale_where(alias="dcl", include_stale=include_stale)
        dcl_scope, dcl_scope_p = _format_scope_gin_where(scopes, alias="dcl")
        dcl_meta, dcl_meta_p = _build_metadata_where(
            alias="dcl",
            source_types=eff_source_types,
            published_after=published_after,
            published_before=published_before,
        )
        comp_tsq = build_compound_tsquery_expr(fts_seed, max_terms=6)
        ts_fn = "to_tsquery" if comp_tsq else "plainto_tsquery"
        ts_arg = comp_tsq or fts_seed
        title_cap = min(gin_cap, 400)

        hay_expr = (
            "COALESCE(p.doc_title, '') || ' ' || COALESCE(p.section_heading, '') || ' ' || "
            "COALESCE(p.verbatim_content, '')"
        )
        if is_regex:
            if compiled_rx is not None and compiled_rx.uses_thompson_nfa:
                match_sql = "TRUE"
                match_params: list[Any] = []
                fetch_limit = min(MAX_GREP_SCAN_ROWS, gin_cap)
            else:
                op = "~" if case_sensitive else "~*"
                match_sql = f"({hay_expr}) {op} %s"
                match_params = [validated]
                fetch_limit = limit_k
        elif case_sensitive:
            match_sql = f"STRPOS({hay_expr}, %s) > 0"
            match_params = [validated]
            fetch_limit = limit_k
        else:
            match_sql = f"STRPOS(LOWER({hay_expr}), LOWER(%s)) > 0"
            match_params = [validated]
            fetch_limit = limit_k

        sql = f"""
            WITH _lex_body_ids AS MATERIALIZED (
                SELECT dcl.chunk_id
                FROM doc_chunk_lexical dcl
                WHERE dcl.domain_id = %s
                  {dcl_stale}
                  AND NOT dcl.is_low_signal
                  AND dcl.authority_weight > 0.0
                  {dcl_scope}
                  {dcl_meta}
                  AND dcl.body_fts @@ {ts_fn}('english', %s)
                LIMIT %s
            ),
            _lex_title_ids AS MATERIALIZED (
                SELECT dcl.chunk_id
                FROM doc_chunk_lexical dcl
                WHERE dcl.domain_id = %s
                  {dcl_stale}
                  AND NOT dcl.is_low_signal
                  AND dcl.authority_weight > 0.0
                  {dcl_scope}
                  {dcl_meta}
                  AND dcl.title_fts @@ {ts_fn}('english', %s)
                LIMIT %s
            ),
            _lex_ids AS MATERIALIZED (
                SELECT chunk_id FROM _lex_body_ids
                UNION
                SELECT chunk_id FROM _lex_title_ids
            ),
            _grep_pool AS MATERIALIZED (
                SELECT {_DOC_CHUNK_SELECT_COLS}
                FROM _lex_ids g
                JOIN doc_chunks dc ON dc.chunk_id = g.chunk_id
                WHERE dc.domain_id = %s
            )
            SELECT p.chunk_id, p.domain_id, p.doc_id, p.doc_title, p.source_uri,
                   p.market_scope, p.published_date, p.authority_weight, p.section_heading,
                   p.contextual_header, p.verbatim_content, p.metadata_json, p.allowed_scopes,
                   NULL::float4[] AS embedding, p.source_type, p.version_str, p.is_stale,
                   p.stale_reason, p.embedding_space_id, p.chunk_ordinal, p.is_low_signal,
                   p.tenant_id
            FROM _grep_pool p
            WHERE {match_sql}
            ORDER BY p.authority_weight DESC, p.published_date DESC NULLS LAST,
                     p.doc_id ASC, p.chunk_ordinal ASC
            LIMIT %s;
        """
        params: list[Any] = [
            domain_id,
            *dcl_scope_p,
            *dcl_meta_p,
            ts_arg,
            gin_cap,
            domain_id,
            *dcl_scope_p,
            *dcl_meta_p,
            ts_arg,
            title_cap,
            domain_id,
            *match_params,
            fetch_limit,
        ]
        rows = conn.execute(sql, tuple(params)).fetchall()
        records = [_row_to_full_doc_chunk(r) for r in rows]
        if compiled_rx is not None:
            records = [
                rec
                for rec in records
                if compiled_rx.contains(
                    f"{rec.doc_title} {rec.section_heading} {rec.verbatim_content}"
                )
            ]
        return records[:limit_k]

    def search_doc_titles(
        self,
        conn: Connection[tuple[object, ...]],
        domain_id: str,
        title_query: str,
        *,
        source_types: Sequence[str] | None = None,
        published_after: date | None = None,
        published_before: date | None = None,
        limit: int = 25,
        include_stale: bool = False,
        fts_gin_scan_limit: int | None = None,
    ) -> list[DocChunkRecord]:
        """GIN-indexed doc_chunk_lexical.title_fts search returning top chunk per doc under RLS."""
        clean_title = " ".join(_clean_probe_text(title_query).split())
        if not clean_title:
            return []
        has_lex_row = (
            conn.execute(
                "SELECT 1 FROM doc_chunk_lexical WHERE domain_id = %s LIMIT 1;",
                (domain_id,),
            ).fetchone()
            if hasattr(conn, "info")
            else None
        )
        if has_lex_row is None:
            return self.list_docs_by_metadata(
                conn,
                domain_id,
                source_types=source_types,
                title_query=clean_title,
                published_after=published_after,
                published_before=published_before,
                limit=limit,
                include_stale=include_stale,
                fts_gin_scan_limit=fts_gin_scan_limit,
            )

        conn.execute("SET LOCAL jit = off;")
        limit_k = max(1, min(int(limit), 80))
        gin_cap = max(
            100,
            min(
                int(fts_gin_scan_limit)
                if fts_gin_scan_limit is not None
                else _default_fts_gin_scan_limit(),
                500_000,
            ),
        )
        scopes = _read_principal_scopes(conn)
        eff_source_types = _filter_existing_source_types(
            conn, domain_id, source_types, include_stale=include_stale, scopes=scopes
        )
        if eff_source_types is not None and not eff_source_types:
            return []

        dcl_stale = _build_stale_where(alias="dcl", include_stale=include_stale)
        dcl_scope, dcl_scope_p = _format_scope_gin_where(scopes, alias="dcl")
        dcl_meta, dcl_meta_p = _build_metadata_where(
            alias="dcl",
            source_types=eff_source_types,
            published_after=published_after,
            published_before=published_before,
        )
        comp_title_tsq = build_compound_tsquery_expr(clean_title, max_terms=6)
        t_fn = "to_tsquery" if comp_title_tsq else "plainto_tsquery"
        t_arg = comp_title_tsq or clean_title
        title_cap = min(gin_cap, 400)
        sql = f"""
            WITH _title_pool AS MATERIALIZED (
                SELECT dcl.chunk_id,
                       ts_rank_cd(dcl.title_fts, {t_fn}('english', %s)) AS rank_score
                FROM doc_chunk_lexical dcl
                WHERE dcl.domain_id = %s
                  {dcl_stale}
                  AND NOT dcl.is_low_signal
                  AND dcl.authority_weight > 0.0
                  {dcl_scope}
                  {dcl_meta}
                  AND dcl.title_fts @@ {t_fn}('english', %s)
                LIMIT %s
            ),
            per_doc AS (
                SELECT DISTINCT ON (dc.doc_id) {_DOC_CHUNK_SELECT_COLS},
                       tp.rank_score AS _title_rank
                FROM _title_pool tp
                JOIN doc_chunks dc ON dc.chunk_id = tp.chunk_id
                WHERE dc.domain_id = %s
                ORDER BY dc.doc_id ASC, tp.rank_score DESC, dc.chunk_ordinal ASC, dc.chunk_id ASC
            )
            SELECT chunk_id, domain_id, doc_id, doc_title, source_uri, market_scope,
                   published_date, authority_weight, section_heading, contextual_header,
                   verbatim_content, metadata_json, allowed_scopes, NULL::float4[] AS embedding,
                   source_type, version_str, is_stale, stale_reason, embedding_space_id,
                   chunk_ordinal, is_low_signal, tenant_id
            FROM per_doc
            ORDER BY _title_rank DESC, authority_weight DESC,
                     published_date DESC NULLS LAST, doc_id ASC
            LIMIT %s;
        """
        rows = conn.execute(
            sql,
            (
                t_arg,
                domain_id,
                *dcl_scope_p,
                *dcl_meta_p,
                t_arg,
                title_cap,
                domain_id,
                limit_k,
            ),
        ).fetchall()
        return [_row_to_full_doc_chunk(r) for r in rows]

    def read_whole_doc(
        self,
        conn: Connection[tuple[object, ...]],
        domain_id: str,
        doc_id: str,
        *,
        max_chunks: int = 24,
        include_stale: bool = False,
    ) -> list[DocChunkRecord]:
        """Reads all ordered chunks for doc_id up to max_chunks under FORCE RLS."""
        clean_doc_id = str(doc_id or "").strip()
        if not clean_doc_id:
            return []
        cap = max(1, min(int(max_chunks), 64))
        sql = f"""
            SELECT {_DOC_CHUNK_SELECT_COLS}
            FROM doc_chunks dc
            WHERE dc.domain_id = %s
              AND dc.doc_id = %s
              AND (%s OR NOT dc.is_stale)
            ORDER BY dc.chunk_ordinal ASC, dc.chunk_id ASC
            LIMIT %s;
        """
        rows = conn.execute(sql, (domain_id, clean_doc_id, bool(include_stale), cap)).fetchall()
        return [_row_to_full_doc_chunk(r) for r in rows]

    def read_doc_toc(
        self,
        conn: Connection[tuple[object, ...]],
        domain_id: str,
        doc_id: str,
        *,
        max_entries: int = 64,
        include_stale: bool = False,
    ) -> list[dict[str, Any]]:
        """Reads lightweight ordered section headings and char lengths for doc_id under RLS."""
        clean_doc_id = str(doc_id or "").strip()
        if not clean_doc_id:
            return []
        cap = max(1, min(int(max_entries), 128))
        sql = """
            SELECT dc.chunk_id, dc.chunk_ordinal, dc.section_heading, dc.doc_title,
                   CHAR_LENGTH(COALESCE(dc.verbatim_content, '')) AS char_length
            FROM doc_chunks dc
            WHERE dc.domain_id = %s
              AND dc.doc_id = %s
              AND (%s OR NOT dc.is_stale)
            ORDER BY dc.chunk_ordinal ASC, dc.chunk_id ASC
            LIMIT %s;
        """
        rows = conn.execute(sql, (domain_id, clean_doc_id, bool(include_stale), cap)).fetchall()
        return [
            {
                "chunk_id": str(r[0]),
                "chunk_ordinal": int(str(r[1])),
                "section_heading": str(r[2] or ""),
                "doc_title": str(r[3] or ""),
                "char_length": int(str(r[4] or 0)),
            }
            for r in rows
        ]

    def count_doc_chunks_by_ids(
        self,
        conn: Connection[tuple[object, ...]],
        domain_id: str,
        doc_ids: Sequence[str],
        *,
        include_stale: bool = False,
    ) -> dict[str, int]:
        """Counts visible chunks per doc_id under FORCE RLS for record_escalation."""
        clean_ids = [s for s in dict.fromkeys(str(d or "").strip() for d in doc_ids) if s][:50]
        if not clean_ids:
            return {}
        sql = """
            SELECT dc.doc_id, COUNT(*)::int AS total_chunks
            FROM doc_chunks dc
            WHERE dc.domain_id = %s
              AND dc.doc_id = ANY(%s::text[])
              AND (%s OR NOT dc.is_stale)
            GROUP BY dc.doc_id;
        """
        rows = conn.execute(sql, (domain_id, clean_ids, bool(include_stale))).fetchall()
        return {str(r[0]): int(str(r[1])) for r in rows if r and r[0]}


__all__ = [
    "MAX_GREP_PATTERN_LENGTH",
    "MAX_GREP_SCAN_ROWS",
    "MAX_METADATA_HEAP_SCAN_ROWS",
    "DocSummaryHit",
    "EntityNeighborHit",
    "_PgDocAgenticSearchToolsMixin",
    "build_doc_recency_metadata_map",
    "compute_doc_recency_ranks",
    "format_effective_date_recency_header",
    "select_doc_section_chunks",
    "validate_grep_pattern",
]
