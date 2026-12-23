"""PostgreSQL 17 FORCE RLS agentic retrieval tools (sibling windows & ranked FTS/HNSW)."""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Mapping, Sequence
from datetime import date
from functools import lru_cache
from typing import Any

from psycopg import Connection

from context_scout.config import ScoutSettings
from context_scout.db.repos.pg_lexical_bm25 import (
    PG_ENGLISH_STOPWORDS as _PG_ENGLISH_STOPWORDS,
)
from context_scout.db.repos.pg_lexical_bm25 import (
    build_bm25_lexical_ctes_and_params,
    expand_compound_tokens,
    fetch_visible_corpus_term_stats,
    is_pg_bm25_enabled,
    search_lexical_exact_bm25,
)
from context_scout.db.schema import DocChunkRecord

_DOC_CHUNK_SELECT_COLS = (
    "dc.chunk_id, dc.domain_id, dc.doc_id, dc.doc_title, dc.source_uri, "
    "dc.market_scope, dc.published_date, dc.authority_weight, dc.section_heading, "
    "dc.contextual_header, dc.verbatim_content, dc.metadata_json, dc.allowed_scopes, "
    "NULL::float4[] AS embedding, dc.source_type, dc.version_str, dc.is_stale, "
    "dc.stale_reason, dc.embedding_space_id, dc.chunk_ordinal, dc.is_low_signal, dc.tenant_id"
)


@lru_cache(maxsize=1)
def _default_fts_gin_scan_limit() -> int:
    """Returns per-branch GIN heap detoast ceiling from ScoutSettings.query_fts_gin_scan_limit."""
    return ScoutSettings().query_fts_gin_scan_limit


_TOKEN_CLEAN_RE = re.compile(r"[^A-Za-z0-9_.\-#]+")
_IDENTIFIER_LIKE_RE = re.compile(r"(?:[A-Z]{2,}|[a-z][A-Z]|[0-9]|[-_.#])")
_DISJUNCTIVE_SPLIT_RE = re.compile(r"\s+(?:OR|\|)\s+", re.IGNORECASE)
_TSQUERY_SEG_RE = re.compile(r"[A-Za-z0-9_.\-#/]+")
_TSQUERY_PART_RE = re.compile(r"[A-Za-z0-9]+")
_CODELIKE_ID_RE = re.compile(r"(?:[0-9]|_|[a-z][A-Z]|[A-Z]{2,}|#)")
# Re-exported from pg_lexical_bm25.PG_ENGLISH_STOPWORDS above.


def _extract_tsquery_tokens(raw_text: str) -> list[tuple[str, tuple[int, int, int]]]:
    """Extracts deduplicated PG17-safe tsquery tokens ranked by specificity."""
    order: list[str] = []
    specs: dict[str, tuple[int, int, int]] = {}
    for seg_idx, seg in enumerate(_TSQUERY_SEG_RE.findall(raw_text or "")):
        has_id = 1 if _CODELIKE_ID_RE.search(seg) else 0
        is_prop = (
            1
            if (
                len(seg) >= 2
                and (
                    seg.isupper()
                    or any(c.isupper() for c in seg[1:])
                    or (seg_idx > 0 and seg[0].isupper())
                )
            )
            else 0
        )
        for part in _TSQUERY_PART_RE.findall(seg):
            low = part.lower()
            if len(low) < 2 or low in _PG_ENGLISH_STOPWORDS:
                continue
            spec = (has_id, is_prop, len(low))
            if low not in specs:
                order.append(low)
                specs[low] = spec
            elif spec > specs[low]:
                specs[low] = spec
    return [(tok, specs[tok]) for tok in order]


def _build_quorum_anchor_tsquery(probes: Sequence[str]) -> str | None:
    """Builds a bounded Anchor-Quorum to_tsquery expr for >=5 content-stem queries."""
    merged_order: list[str] = []
    merged_specs: dict[str, tuple[int, int, int]] = {}
    for probe in probes:
        for tok, spec in _extract_tsquery_tokens(probe):
            if tok not in merged_specs:
                merged_order.append(tok)
                merged_specs[tok] = spec
            elif spec > merged_specs[tok]:
                merged_specs[tok] = spec
    if len(merged_order) < 5:
        return None
    indexed = list(enumerate((tok, merged_specs[tok]) for tok in merged_order))
    ranked = sorted(
        indexed,
        key=lambda item: (-item[1][1][0], -item[1][1][1], -item[1][1][2], item[0]),
    )
    anchor_cnt = (
        3 if (len(merged_order) >= 7 and sum(item[1][1][0] for item in ranked[:3]) >= 2) else 2
    )
    anchors = [item[1][0] for item in ranked[:anchor_cnt]]
    anchor_set = set(anchors)
    remaining = [tok for tok in merged_order if tok not in anchor_set][:24]
    if not remaining:
        return None
    return f"{' & '.join(anchors)} & ({' | '.join(remaining)})"


def _build_title_anchor_tsquery(title_text: str) -> str | None:
    """Builds a selective PG17-safe anchor to_tsquery expr for _fts_mt / _fts_mt_title."""
    tokens = _extract_tsquery_tokens(title_text)
    if not tokens:
        return None
    if len(tokens) <= 3:
        return " & ".join(t for t, _ in tokens)
    ranked = sorted(
        enumerate(tokens),
        key=lambda item: (-item[1][1][0], -item[1][1][1], -item[1][1][2], item[0]),
    )
    anchor_cnt = 3 if (len(tokens) >= 7 and sum(item[1][1][0] for item in ranked[:3]) >= 2) else 2
    anchors = [item[1][0] for item in ranked[:anchor_cnt]]
    anchor_set = set(anchors)
    rem = [t for t, _ in tokens if t not in anchor_set][:6]
    return f"{' & '.join(anchors)} & ({' | '.join(rem)})" if rem else " & ".join(anchors)


def _row_to_full_doc_chunk(row: tuple[object, ...]) -> DocChunkRecord:
    from context_scout.db.repos.pg_doc_chunks_search import _PgDocChunksSearchMixin

    return _PgDocChunksSearchMixin._row_to_doc_chunk_record(row)


def _clean_probe_text(raw: str | None) -> str:
    if not raw:
        return ""
    cleaned = re.sub(r"[^\w\s\"\-./:#]", " ", str(raw))
    return " ".join(cleaned.split()).strip()


def _normalize_conjunctive_probes(raw_probes: Sequence[str], *, max_probes: int = 6) -> list[str]:
    """Splits any OR clauses into conjunctive branches and drops redundant 1-word generic probes."""
    candidates: list[str] = []
    for raw in raw_probes:
        if not raw:
            continue
        for part in _DISJUNCTIVE_SPLIT_RE.split(str(raw)):
            cleaned = _clean_probe_text(part)
            if cleaned:
                candidates.append(cleaned)
    dedup = list(dict.fromkeys(candidates))
    if len(dedup) <= 1:
        return dedup[:max_probes]

    multi_or_ident = [
        p for p in dedup if (" " in p.strip('"')) or bool(_IDENTIFIER_LIKE_RE.search(p))
    ]
    if multi_or_ident:
        return multi_or_ident[:max_probes]
    return dedup[:max_probes]


def _build_ranked_lexical_probes(
    exact_terms: Sequence[str],
    phrase_queries: Sequence[str],
    title_query: str | None = None,
) -> list[str]:
    """Builds selective conjunctive/phrase websearch_to_tsquery branches without OR scans."""
    phrases: list[str] = []
    for raw_p in phrase_queries:
        for sub_p in _DISJUNCTIVE_SPLIT_RE.split(str(raw_p or "")):
            cleaned_p = _TOKEN_CLEAN_RE.sub(" ", sub_p).strip().strip('"')
            parts = [p for p in cleaned_p.split() if len(p) >= 2]
            if parts:
                phrases.append(f'"{" ".join(parts)}"')

    single_terms: list[str] = []
    identifier_terms: list[str] = []
    for raw_t in exact_terms:
        for raw_s in _DISJUNCTIVE_SPLIT_RE.split(str(raw_t or "")):
            raw_s = raw_s.strip()
            if not raw_s:
                continue
            is_id = bool(_IDENTIFIER_LIKE_RE.search(raw_s))
            tok = _TOKEN_CLEAN_RE.sub(" ", raw_s).strip()
            parts = [p.lstrip("#") for p in tok.split() if len(p.lstrip("#")) >= 2]
            if not parts:
                continue
            if len(parts) > 1:
                phrases.append(f'"{" ".join(parts)}"')
            else:
                term = parts[0]
                single_terms.append(term)
                if is_id:
                    identifier_terms.append(term)

    dedup_phrases = list(dict.fromkeys(phrases))[:4]
    dedup_terms = list(dict.fromkeys(single_terms))[:8]
    dedup_idents = list(dict.fromkeys(identifier_terms))[:5]

    probes: list[str] = []
    probes.extend(dedup_phrases)

    if len(dedup_terms) >= 2:
        probes.append(" ".join(dedup_terms[:6]))
    elif len(dedup_terms) == 1:
        probes.append(dedup_terms[0])

    for ident in dedup_idents:
        if ident not in probes:
            probes.append(ident)

    clean_title = _clean_probe_text(title_query)
    if clean_title and not probes:
        probes.extend(_normalize_conjunctive_probes([clean_title], max_probes=2))

    return list(dict.fromkeys(p for p in probes if p.strip()))[:6]


def _extract_quoted_phrase(probe: str) -> tuple[bool, str]:
    """Returns (True, inner_phrase) if probe is a multi-word quoted phrase."""
    stripped = probe.strip()
    if len(stripped) >= 5 and stripped.startswith('"') and stripped.endswith('"'):
        inner = " ".join(stripped[1:-1].split()).strip()
        if len(inner.split()) >= 2:
            return True, inner
    return False, stripped


def _merge_ordinal_intervals(centers: Sequence[int], radius: int) -> list[tuple[int, int]]:
    """Merges overlapping or adjacent [center-radius, center+radius] ordinal windows."""
    if not centers:
        return []
    raw = sorted((max(0, c - radius), c + radius) for c in centers)
    merged: list[tuple[int, int]] = [raw[0]]
    for start, end in raw[1:]:
        prev_start, prev_end = merged[-1]
        if start <= prev_end + 1:
            merged[-1] = (prev_start, max(prev_end, end))
        else:
            merged.append((start, end))
    return merged


def _build_stale_where(*, alias: str, include_stale: bool) -> str:
    if include_stale:
        return ""
    prefix = f"{alias}." if alias else ""
    return f"AND NOT {prefix}is_stale"


def _read_principal_scopes(conn: Connection[tuple[object, ...]]) -> list[str]:
    """Reads app.principal_scopes once per call for GIN allowed_scopes pre-filtering."""
    cur = conn.execute("SELECT NULLIF(current_setting('app.principal_scopes', true), '');")
    row = cur.fetchone() if hasattr(cur, "fetchone") else None
    raw = str(row[0] or "").strip() if row and row[0] else ""
    if not raw:
        return []
    scopes = [s.strip() for s in raw.split(",") if s.strip()]
    if not scopes or "system:connector_ingest" in scopes:
        return []
    return scopes


def _format_scope_gin_where(scopes: Sequence[str], *, alias: str) -> tuple[str, list[Any]]:
    if not scopes:
        return ("", [])
    prefix = f"{alias}." if alias else ""
    return (f"AND {prefix}allowed_scopes && %s::text[]", [list(scopes)])


def _build_scope_gin_where(
    conn: Connection[tuple[object, ...]], *, alias: str
) -> tuple[str, list[Any]]:
    """Emits an additive GIN allowed_scopes pre-filter when app.principal_scopes is bounded."""
    return _format_scope_gin_where(_read_principal_scopes(conn), alias=alias)


def _filter_existing_source_types(
    conn: Connection[tuple[object, ...]],
    domain_id: str,
    source_types: Sequence[str] | None,
    *,
    include_stale: bool,
    scopes: Sequence[str] | None = None,
) -> list[str] | None:
    """Narrows source_types via idx_doc_chunks_source_type; returns None if unconstrained."""
    src_list = [str(s).strip().lower() for s in (source_types or ()) if str(s).strip()]
    if not src_list:
        return None
    if include_stale or not hasattr(conn, "info"):
        return src_list
    eff_scopes = _read_principal_scopes(conn) if scopes is None else list(scopes)
    scope_sql, scope_params = _format_scope_gin_where(eff_scopes, alias="dc")
    rows = conn.execute(
        f"""
        SELECT st
        FROM unnest(%s::text[]) AS st
        WHERE EXISTS (
            SELECT 1
            FROM doc_chunks dc
            WHERE dc.domain_id = %s
              AND NOT dc.is_stale
              {scope_sql}
              AND dc.source_type IS NOT NULL
              AND btrim(dc.source_type) <> ''
              AND LOWER(btrim(dc.source_type)) = st
        );
        """,
        (src_list, domain_id, *scope_params),
    ).fetchall()
    return [str(r[0]) for r in rows if r and r[0]]


def _build_metadata_where(
    *,
    alias: str,
    source_types: Sequence[str] | None,
    published_after: date | None,
    published_before: date | None,
) -> tuple[str, list[Any]]:
    prefix = f"{alias}." if alias else ""
    clauses: list[str] = []
    params: list[Any] = []
    src_list = [str(s).strip().lower() for s in (source_types or ()) if str(s).strip()]
    if src_list:
        clauses.append(
            f"AND {prefix}source_type IS NOT NULL "
            f"AND btrim({prefix}source_type) <> '' "
            f"AND LOWER(btrim({prefix}source_type)) = ANY(%s::text[])"
        )
        params.append(src_list)
    if published_after is not None:
        clauses.append(
            f"AND ({prefix}published_date IS NULL OR {prefix}published_date >= %s::date)"
        )
        params.append(published_after)
    if published_before is not None:
        clauses.append(
            f"AND ({prefix}published_date IS NULL OR {prefix}published_date <= %s::date)"
        )
        params.append(published_before)
    return (" ".join(clauses), params)


class _PgDocAgenticToolsMixin:
    """Mixin adding index-backed window hydration & ranked lexical/hybrid pools under FORCE RLS."""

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
        """Hydrates section-bounded merged sibling windows via natural lookup B-tree."""
        if not doc_anchors:
            return []
        radius = max(0, min(int(window_radius), 12))
        cap = max(1, min(int(max_chunks_per_doc), 32))
        anchors_by_doc: dict[str, list[int]] = defaultdict(list)
        for did, ord_val in doc_anchors:
            s_did = str(did or "").strip()
            if s_did:
                anchors_by_doc[s_did].append(max(0, int(ord_val)))
        if not anchors_by_doc:
            return []

        win_doc_ids: list[str] = []
        win_min_ords: list[int] = []
        win_max_ords: list[int] = []
        for s_did, centers in anchors_by_doc.items():
            for w_min, w_max in _merge_ordinal_intervals(centers, radius):
                win_doc_ids.append(s_did)
                win_min_ords.append(w_min)
                win_max_ords.append(w_max)

        sql = f"""
            WITH anchors AS (
                SELECT a.doc_id, a.min_ord, a.max_ord
                FROM unnest(%s::text[], %s::int[], %s::int[]) AS a(doc_id, min_ord, max_ord)
            )
            SELECT DISTINCT ON (dc.chunk_id) {_DOC_CHUNK_SELECT_COLS}
            FROM anchors a
            JOIN doc_chunks dc
              ON dc.domain_id = %s
             AND dc.doc_id = a.doc_id
             AND dc.chunk_ordinal BETWEEN a.min_ord AND a.max_ord
            WHERE (%s OR NOT dc.is_stale)
            ORDER BY dc.chunk_id, dc.doc_id ASC, dc.chunk_ordinal ASC;
        """
        rows = conn.execute(
            sql,
            (win_doc_ids, win_min_ords, win_max_ords, domain_id, bool(include_stale)),
        ).fetchall()

        by_doc: dict[str, list[DocChunkRecord]] = defaultdict(list)
        for r in rows:
            rec = _row_to_full_doc_chunk(r)
            by_doc[rec.doc_id].append(rec)

        out: list[DocChunkRecord] = []
        for did, centers in anchors_by_doc.items():
            cands = by_doc.get(did, [])
            if len(cands) > cap:
                center_set = set(centers)
                anchor_secs = {
                    str(c.section_heading or "").strip().lower()
                    for c in cands
                    if c.chunk_ordinal in center_set and str(c.section_heading or "").strip()
                }
                cands.sort(
                    key=lambda c: (
                        0
                        if (
                            not anchor_secs
                            or c.chunk_ordinal in center_set
                            or str(c.section_heading or "").strip().lower() in anchor_secs
                        )
                        else 1,
                        min(abs(c.chunk_ordinal - ctr) for ctr in centers),
                        c.chunk_ordinal,
                    )
                )
                cands = cands[:cap]
            cands.sort(key=lambda c: (c.chunk_ordinal, str(c.chunk_id)))
            out.extend(cands)
        return out

    def fetch_full_documents_by_ids(
        self,
        conn: Connection[tuple[object, ...]],
        domain_id: str,
        doc_ids: Sequence[str],
        *,
        max_chunks_per_doc: int = 24,
        include_stale: bool = False,
        anchor_ordinals_by_doc: Mapping[str, Sequence[int]] | None = None,
    ) -> dict[str, list[DocChunkRecord]]:
        """Fetches 100% whole records (<=8 chunks), else ch0 + section + anchors±2 + tail."""
        clean_ids = [s for s in dict.fromkeys(str(d or "").strip() for d in doc_ids) if s]
        if not clean_ids:
            return {}
        cap = max(1, min(int(max_chunks_per_doc), 64))
        seen_pairs: dict[tuple[str, int], None] = {}
        deep_ids: list[str] = []
        for did in clean_ids:
            ords = [int(o) for o in ((anchor_ordinals_by_doc or {}).get(did) or ())]
            for o in ords:
                seen_pairs[(did, o)] = None
            if any(o >= 13 for o in ords):
                deep_ids.append(did)
        a_docs = [p[0] for p in seen_pairs]
        a_ords = [p[1] for p in seen_pairs]
        rn_lim = (
            "CASE WHEN dc.doc_id = ANY(%s::text[]) THEN LEAST(64, GREATEST(%s, 28)) ELSE %s END"
            if deep_ids
            else "%s"
        )
        if a_docs:
            ctes = """WITH anchors AS (
                SELECT a_doc, a_ord FROM UNNEST(%s::text[], %s::int[]) AS a(a_doc, a_ord)
            ),
            scored AS (
                SELECT dc.*,
                       COUNT(*) OVER (PARTITION BY dc.doc_id) AS _cnt,
                       MAX(dc.chunk_ordinal) OVER (PARTITION BY dc.doc_id) AS _max_ord,
                       (a.a_ord IS NOT NULL) AS _is_anchor,
                       BOOL_OR(
                           a.a_ord IS NOT NULL
                           AND LOWER(BTRIM(COALESCE(dc.section_heading, 'Main'))) <> 'main'
                       ) OVER (
                           PARTITION BY dc.doc_id, LOWER(BTRIM(COALESCE(dc.section_heading, '')))
                       ) AS _match_sec
                FROM doc_chunks dc
                LEFT JOIN anchors a ON a.a_doc = dc.doc_id AND a.a_ord = dc.chunk_ordinal
                WHERE dc.domain_id = %s AND dc.doc_id = ANY(%s::text[]) AND (%s OR NOT dc.is_stale)
            ),"""
            order_expr = (
                "(CASE WHEN s.chunk_ordinal = 0 THEN 0 WHEN s._is_anchor THEN 1 "
                "WHEN EXISTS (SELECT 1 FROM anchors ax WHERE ax.a_doc = s.doc_id "
                "AND ABS(s.chunk_ordinal - ax.a_ord) <= 2) THEN 2 "
                "WHEN s._match_sec THEN 3 WHEN s.chunk_ordinal = s._max_ord THEN 4 "
                "WHEN s.chunk_ordinal < 16 THEN 5 "
                "WHEN EXISTS (SELECT 1 FROM anchors ax WHERE ax.a_doc = s.doc_id "
                "AND ABS(s.chunk_ordinal - ax.a_ord) <= 3) THEN 6 ELSE 7 END) ASC, "
            )
        else:
            ctes = """WITH scored AS (
                SELECT dc.*,
                       COUNT(*) OVER (PARTITION BY dc.doc_id) AS _cnt,
                       MAX(dc.chunk_ordinal) OVER (PARTITION BY dc.doc_id) AS _max_ord
                FROM doc_chunks dc
                WHERE dc.domain_id = %s AND dc.doc_id = ANY(%s::text[]) AND (%s OR NOT dc.is_stale)
            ),"""
            order_expr = (
                "(CASE WHEN s.chunk_ordinal = 0 THEN 0 "
                "WHEN s.chunk_ordinal = s._max_ord THEN 1 ELSE 2 END) ASC, "
            )
        sql = f"""
            {ctes}
            ranked AS (
                SELECT s.*,
                       ROW_NUMBER() OVER (
                           PARTITION BY s.doc_id
                           ORDER BY {order_expr}s.chunk_ordinal ASC, s.chunk_id ASC
                       ) AS _doc_rn
                FROM scored s
            )
            SELECT {_DOC_CHUNK_SELECT_COLS}
            FROM ranked dc
            WHERE dc._cnt <= 8 OR dc._doc_rn <= {rn_lim}
            ORDER BY dc.doc_id ASC, dc.chunk_ordinal ASC, dc.chunk_id ASC;
        """
        base_params: list[Any] = [domain_id, clean_ids, bool(include_stale)]
        lim_params: list[Any] = [deep_ids, cap, cap] if deep_ids else [cap]
        q_params: tuple[Any, ...] = tuple(
            ([a_docs, a_ords] if a_docs else []) + base_params + lim_params
        )
        rows = conn.execute(sql, q_params).fetchall()
        by_doc: dict[str, list[DocChunkRecord]] = defaultdict(list)
        for r in rows:
            rec = _row_to_full_doc_chunk(r)
            by_doc[rec.doc_id].append(rec)
        return {did: by_doc[did] for did in clean_ids if did in by_doc}

    def search_doc_chunks_lexical_exact(
        self,
        conn: Connection[tuple[object, ...]],
        domain_id: str,
        exact_terms: Sequence[str] = (),
        *,
        phrase_queries: Sequence[str] = (),
        source_types: Sequence[str] | None = None,
        published_after: date | None = None,
        published_before: date | None = None,
        date_from: date | None = None,
        date_to: date | None = None,
        title_query: str | None = None,
        top_k: int = 15,
        include_stale: bool = False,
        fts_gin_scan_limit: int | None = None,
    ) -> list[DocChunkRecord]:
        """Executes GIN-backed ts_rank_cd DESC lexical search with MATERIALIZED detoast bound."""
        eff_after = published_after if published_after is not None else date_from
        eff_before = published_before if published_before is not None else date_to
        clean_title = " ".join(
            _DISJUNCTIVE_SPLIT_RE.split(_clean_probe_text(title_query))[0].split()
        )
        probes = _build_ranked_lexical_probes(exact_terms, phrase_queries, clean_title)
        if not probes:
            return []

        conn.execute("SET LOCAL jit = off;")
        scopes = _read_principal_scopes(conn)
        eff_source_types = _filter_existing_source_types(
            conn, domain_id, source_types, include_stale=include_stale, scopes=scopes
        )
        if eff_source_types is not None and not eff_source_types:
            return []
        gin_cap = max(
            100,
            min(
                int(fts_gin_scan_limit)
                if fts_gin_scan_limit is not None
                else _default_fts_gin_scan_limit(),
                500_000,
            ),
        )
        limit_k = max(1, min(int(top_k), 80))
        per_branch_cap = max(30, min(limit_k * 3, 120))
        phrase_list = [p.strip() for p in phrase_queries if p and p.strip()][:4]

        stale_sql = _build_stale_where(alias="dc", include_stale=include_stale)
        scope_sql, scope_params = _format_scope_gin_where(scopes, alias="dc")
        meta_sql, meta_params = _build_metadata_where(
            alias="dc",
            source_types=eff_source_types,
            published_after=eff_after,
            published_before=eff_before,
        )

        bm25_hits = (
            search_lexical_exact_bm25(
                conn,
                domain_id,
                exact_terms=exact_terms,
                phrase_queries=phrase_queries,
                clean_title=clean_title,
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
            if is_pg_bm25_enabled()
            else None
        )
        if bm25_hits is not None:
            return bm25_hits

        title_filter_sql = ""
        title_filter_params: list[Any] = []
        title_anchor_tsq = _build_title_anchor_tsquery(clean_title) if clean_title else None
        if title_anchor_tsq:
            title_filter_sql = (
                "AND dc.fts_doc @@ to_tsquery('english', %s) "
                "AND to_tsvector('english', COALESCE(dc.doc_title, '') || ' ' || "
                "COALESCE(dc.section_heading, '')) @@ to_tsquery('english', %s)"
            )
            title_filter_params = [title_anchor_tsq, title_anchor_tsq]

        mat_ctes: list[str] = []
        mat_params: list[Any] = []
        rank_unions: list[str] = []
        rank_params: list[Any] = []
        for b_idx, p_str in enumerate(probes):
            cte_name = f"_lex_m{b_idx}"
            mat_ctes.append(
                f"""{cte_name} AS MATERIALIZED (
                    SELECT dc.chunk_id, dc.fts_doc, dc.authority_weight
                    FROM doc_chunks dc
                    WHERE dc.domain_id = %s
                      {stale_sql}
                      AND NOT dc.is_low_signal
                      AND dc.authority_weight > 0.0
                      {scope_sql}
                      {meta_sql}
                      {title_filter_sql}
                      AND dc.fts_doc @@ plainto_tsquery('english', %s)
                    LIMIT %s
                )"""
            )
            mat_params.extend(
                [
                    domain_id,
                    *scope_params,
                    *meta_params,
                    *title_filter_params,
                    p_str,
                    gin_cap,
                ]
            )
            rank_unions.append(
                f"""(
                    SELECT m.chunk_id,
                           (
                               ts_rank_cd(m.fts_doc, plainto_tsquery('english', %s))
                               + ts_rank_cd(m.fts_doc, websearch_to_tsquery('english', %s))
                           ) * m.authority_weight AS body_rank,
                           {b_idx} AS b_prio
                    FROM {cte_name} m
                    ORDER BY body_rank DESC, m.chunk_id ASC
                    LIMIT {per_branch_cap}
                )"""
            )
            rank_params.extend([p_str, p_str])

        phrase_boost_parts: list[str] = []
        phrase_params: list[Any] = []
        for ph in phrase_list:
            phrase_boost_parts.append(
                "ts_rank_cd(dc.fts_doc, phraseto_tsquery('english', %s)) * 3.0"
            )
            phrase_params.append(ph)
        phrase_expr = (" + " + " + ".join(phrase_boost_parts)) if phrase_boost_parts else ""

        rank_ref_query = clean_title or probes[0]
        sql = f"""
            WITH {", ".join(mat_ctes)},
            ranked_branches AS (
                {" UNION ALL ".join(rank_unions)}
            ),
            dedup_pool AS (
                SELECT chunk_id,
                       MAX(body_rank) AS best_body_rank,
                       MIN(b_prio) AS best_prio
                FROM ranked_branches
                GROUP BY chunk_id
            )
            SELECT {_DOC_CHUNK_SELECT_COLS}
            FROM dedup_pool p
            JOIN doc_chunks dc ON dc.chunk_id = p.chunk_id
            WHERE dc.domain_id = %s
            ORDER BY (
                (
                    ts_rank_cd(
                        to_tsvector(
                            'english',
                            COALESCE(dc.doc_title, '') || ' ' || COALESCE(dc.section_heading, '')
                        ),
                        websearch_to_tsquery('english', %s)
                    ) * 2.5
                    + p.best_body_rank
                    {phrase_expr}
                ) * dc.authority_weight
            ) DESC,
            p.best_prio ASC,
            dc.published_date DESC NULLS LAST,
            dc.doc_id ASC,
            dc.chunk_ordinal ASC
            LIMIT %s;
        """
        params: tuple[Any, ...] = (
            *mat_params,
            *rank_params,
            domain_id,
            rank_ref_query,
            *phrase_params,
            limit_k,
        )
        rows = conn.execute(sql, params).fetchall()
        return [_row_to_full_doc_chunk(r) for r in rows]

    def list_distinct_doc_source_types(
        self,
        conn: Connection[tuple[object, ...]],
        domain_id: str,
        *,
        include_stale: bool = False,
    ) -> list[str]:
        """Lists all distinct lowercase source_type values visible in domain_id under FORCE RLS."""
        conn.execute("SET LOCAL jit = off;")
        conn.execute("SET LOCAL statement_timeout = '10000';")
        if include_stale:
            rows = conn.execute(
                """
                SELECT DISTINCT LOWER(btrim(source_type)) AS st
                FROM doc_chunks
                WHERE domain_id = %s
                  AND source_type IS NOT NULL
                  AND btrim(source_type) <> ''
                ORDER BY st ASC
                LIMIT 64;
                """,
                (domain_id,),
            ).fetchall()
        else:
            # Recursive loose index skip-scan over idx_doc_chunks_source_type (ECS-297)
            rows = conn.execute(
                """
                WITH RECURSIVE distinct_st AS (
                    (
                        SELECT LOWER(btrim(source_type)) AS st
                        FROM doc_chunks
                        WHERE domain_id = %s
                          AND NOT is_stale
                          AND source_type IS NOT NULL
                          AND btrim(source_type) <> ''
                        ORDER BY LOWER(btrim(source_type)) ASC
                        LIMIT 1
                    )
                    UNION ALL
                    SELECT next_row.st
                    FROM distinct_st d
                    CROSS JOIN LATERAL (
                        SELECT LOWER(btrim(dc.source_type)) AS st
                        FROM doc_chunks dc
                        WHERE dc.domain_id = %s
                          AND NOT dc.is_stale
                          AND dc.source_type IS NOT NULL
                          AND btrim(dc.source_type) <> ''
                          AND LOWER(btrim(dc.source_type)) > d.st
                        ORDER BY LOWER(btrim(dc.source_type)) ASC
                        LIMIT 1
                    ) next_row
                )
                SELECT st FROM distinct_st ORDER BY st ASC LIMIT 64;
                """,
                (domain_id, domain_id),
            ).fetchall()
        return [str(r[0]) for r in rows if r and r[0]]

    def fetch_agentic_candidate_pool(
        self,
        conn: Connection[tuple[object, ...]],
        domain_id: str,
        query_embedding: Sequence[float],
        websearch_probes: Sequence[str],
        *,
        vec_limit: int = 300,
        per_probe_limit: int = 50,
        source_types: Sequence[str] | None = None,
        published_after: date | None = None,
        published_before: date | None = None,
        title_query: str | None = None,
        title_boost_query: str | None = None,
        include_stale: bool = False,
        fts_gin_scan_limit: int | None = None,
        include_quorum_fts: bool = True,
    ) -> list[tuple[DocChunkRecord, float, int]]:
        """Executes single-round-trip HNSW + MATERIALIZED ts_rank_cd DESC multi-branch FTS pool."""
        q_dim = len(query_embedding)
        if q_dim < 128 or q_dim > 4096:
            raise ValueError(f"Query embedding dimension must be in [128, 4096], got {q_dim}")
        conn.execute("SET LOCAL jit = off;")
        scopes = _read_principal_scopes(conn)
        eff_source_types = _filter_existing_source_types(
            conn, domain_id, source_types, include_stale=include_stale, scopes=scopes
        )
        if eff_source_types is not None and not eff_source_types:
            return []
        gin_cap = max(
            100,
            min(
                int(fts_gin_scan_limit)
                if fts_gin_scan_limit is not None
                else _default_fts_gin_scan_limit(),
                500_000,
            ),
        )
        vec_lit = "[" + ",".join(f"{float(v):.6f}" for v in query_embedding) + "]"
        v_lim = max(10, min(int(vec_limit), 500))
        f_lim = max(5, min(int(per_probe_limit), 120))
        probes = _normalize_conjunctive_probes(websearch_probes, max_probes=6)
        clean_title = " ".join(
            _DISJUNCTIVE_SPLIT_RE.split(_clean_probe_text(title_query))[0].split()
        )
        clean_boost_title = " ".join(
            _DISJUNCTIVE_SPLIT_RE.split(_clean_probe_text(title_boost_query))[0].split()
        )
        eff_title = clean_title or clean_boost_title

        v_scope_sql, v_scope_params = _format_scope_gin_where(scopes, alias="")
        f_scope_sql, f_scope_params = _format_scope_gin_where(scopes, alias="dc")
        v_stale_sql = _build_stale_where(alias="", include_stale=include_stale)
        f_stale_sql = _build_stale_where(alias="dc", include_stale=include_stale)
        v_meta_sql, v_meta_params = _build_metadata_where(
            alias="",
            source_types=eff_source_types,
            published_after=published_after,
            published_before=published_before,
        )
        f_meta_sql, f_meta_params = _build_metadata_where(
            alias="dc",
            source_types=eff_source_types,
            published_after=published_after,
            published_before=published_before,
        )

        if v_meta_sql:
            hnsw_oversample = min(max(v_lim * 3, 360), 500)
            v_cte_sql = f"""
            v_hnsw AS MATERIALIZED (
                SELECT chunk_id, source_type, published_date
                FROM doc_chunks
                WHERE domain_id = %s
                  {v_stale_sql}
                  AND NOT is_low_signal
                  AND authority_weight > 0.0
                  {v_scope_sql}
                  AND vector_dims(embedding_halfvec) = {q_dim}
                ORDER BY embedding_halfvec::halfvec({q_dim}) <=> %s::halfvec({q_dim}) ASC
                LIMIT {hnsw_oversample}
            ),
            v AS (
                SELECT chunk_id
                FROM v_hnsw
                WHERE TRUE {v_meta_sql}
                LIMIT {v_lim}
            )"""
            v_params: list[Any] = [domain_id, *v_scope_params, vec_lit, *v_meta_params]
        else:
            v_cte_sql = f"""
            v AS (
                SELECT chunk_id
                FROM doc_chunks
                WHERE domain_id = %s
                  {v_stale_sql}
                  AND NOT is_low_signal
                  AND authority_weight > 0.0
                  {v_scope_sql}
                  AND vector_dims(embedding_halfvec) = {q_dim}
                ORDER BY embedding_halfvec::halfvec({q_dim}) <=> %s::halfvec({q_dim}) ASC
                LIMIT {v_lim}
            )"""
            v_params = [domain_id, *v_scope_params, vec_lit]

        bm25_enabled = is_pg_bm25_enabled()
        bm25_raw_tokens: list[str] = []
        if bm25_enabled:
            for raw_txt in (eff_title, *probes):
                if raw_txt:
                    bm25_raw_tokens.extend(
                        expand_compound_tokens(raw_txt, preserve_multiplicity=False)
                    )
        corpus_stats = (
            fetch_visible_corpus_term_stats(conn, domain_id, bm25_raw_tokens)
            if bm25_enabled and bm25_raw_tokens
            else None
        )
        if corpus_stats is not None:
            dcl_scope_sql, dcl_scope_params = _format_scope_gin_where(scopes, alias="dcl")
            dcl_stale_sql = _build_stale_where(alias="dcl", include_stale=include_stale)
            dcl_meta_sql, dcl_meta_params = _build_metadata_where(
                alias="dcl",
                source_types=eff_source_types,
                published_after=published_after,
                published_before=published_before,
            )
            bm25_built = build_bm25_lexical_ctes_and_params(
                domain_id=domain_id,
                probes=probes,
                eff_title=eff_title,
                stats=corpus_stats,
                gin_cap=gin_cap,
                f_lim=f_lim,
                stale_sql=dcl_stale_sql,
                scope_sql=dcl_scope_sql,
                scope_params=dcl_scope_params,
                meta_sql=dcl_meta_sql,
                meta_params=dcl_meta_params,
                include_quorum_fts=include_quorum_fts,
                extract_phrase_fn=_extract_quoted_phrase,
            )
            if bm25_built is not None:
                bm25_ctes, bm25_cand_params, f_cte_sql, bm25_f_params = bm25_built
                bm25_sql = f"""
                    WITH {", ".join(bm25_ctes)},
                    {v_cte_sql},
                    {f_cte_sql},
                    u AS (
                        SELECT chunk_id FROM v
                        UNION
                        SELECT chunk_id FROM f
                    )
                    SELECT {_DOC_CHUNK_SELECT_COLS},
                           CASE
                               WHEN (
                                   dc.embedding_halfvec::halfvec({q_dim}) <=> %s::halfvec({q_dim})
                               ) = 'NaN'::float8
                               THEN 0.0
                               ELSE GREATEST(
                                   0.0,
                                   1.0 - (
                                       dc.embedding_halfvec::halfvec({q_dim})
                                       <=> %s::halfvec({q_dim})
                                   )
                               )
                           END AS cos,
                           COALESCE(f.f_rank, -1) AS f_rank
                    FROM u
                    JOIN doc_chunks dc ON dc.chunk_id = u.chunk_id
                    LEFT JOIN f ON f.chunk_id = u.chunk_id
                    WHERE dc.domain_id = %s;
                """
                bm25_all_params: tuple[Any, ...] = (
                    *bm25_cand_params,
                    *v_params,
                    *bm25_f_params,
                    vec_lit,
                    vec_lit,
                    domain_id,
                )
                rows = conn.execute(bm25_sql, bm25_all_params).fetchall()
                return [
                    (
                        _row_to_full_doc_chunk(r[:22]),
                        float(str(r[22] or 0.0)),
                        int(str(r[23] if r[23] is not None else -1)),
                    )
                    for r in rows
                ]

        mat_ctes: list[str] = []
        mat_params: list[Any] = []
        fts_unions: list[str] = []
        f_params: list[Any] = []

        title_anchor_tsq = _build_title_anchor_tsquery(eff_title) if eff_title else None
        if eff_title and title_anchor_tsq:
            title_scan_cap = min(gin_cap, 400)
            mat_ctes.append(
                f"""_fts_mt AS MATERIALIZED (
                    SELECT dc.chunk_id, dc.doc_title, dc.section_heading,
                           dc.authority_weight
                    FROM doc_chunks dc
                    WHERE dc.domain_id = %s
                      {f_stale_sql}
                      AND NOT dc.is_low_signal
                      AND dc.authority_weight > 0.0
                      {f_scope_sql}
                      {f_meta_sql}
                      AND dc.fts_doc @@ to_tsquery('english', %s)
                    LIMIT %s
                ),
                _fts_mt_title AS MATERIALIZED (
                    SELECT m.chunk_id, m.doc_title, m.section_heading,
                           m.authority_weight
                    FROM _fts_mt m
                    WHERE to_tsvector(
                        'english',
                        COALESCE(m.doc_title, '') || ' ' || COALESCE(m.section_heading, '')
                    ) @@ to_tsquery('english', %s)
                )"""
            )
            mat_params.extend(
                [
                    domain_id,
                    *f_scope_params,
                    *f_meta_params,
                    title_anchor_tsq,
                    title_scan_cap,
                    title_anchor_tsq,
                ]
            )
            fts_unions.append(
                f"""(
                    SELECT m.chunk_id,
                           ts_rank_cd(
                               to_tsvector(
                                   'english',
                                   COALESCE(m.doc_title, '') || ' '
                                   || COALESCE(m.section_heading, '')
                               ),
                               to_tsquery('english', %s)
                           ) * 2.5 * m.authority_weight AS f_score,
                           0 AS b_prio
                    FROM _fts_mt_title m
                    ORDER BY f_score DESC, m.chunk_id ASC
                    LIMIT {f_lim}
                )"""
            )
            f_params.append(title_anchor_tsq)

        for b_idx, pq_str in enumerate(probes, start=1):
            cte_name = f"_fts_m{b_idx}"
            is_phrase, inner_phrase = _extract_quoted_phrase(pq_str)
            ts_fn = "phraseto_tsquery" if is_phrase else "plainto_tsquery"
            ts_arg = inner_phrase if is_phrase else pq_str
            ids_cap = min(gin_cap, 400) if is_phrase else min(gin_cap, 600)
            phrase_join_filter = (
                "AND phraseto_tsquery('english', %s) @@ dc.fts_doc" if is_phrase else ""
            )
            mat_ctes.append(
                f"""{cte_name}_ids AS MATERIALIZED (
                    SELECT dc.chunk_id
                    FROM doc_chunks dc
                    WHERE dc.domain_id = %s
                      {f_stale_sql}
                      AND NOT dc.is_low_signal
                      AND dc.authority_weight > 0.0
                      {f_scope_sql}
                      {f_meta_sql}
                      AND dc.fts_doc @@ plainto_tsquery('english', %s)
                    LIMIT %s
                ),
                {cte_name} AS MATERIALIZED (
                    SELECT dc.chunk_id, dc.fts_doc, dc.authority_weight
                    FROM {cte_name}_ids ids
                    JOIN doc_chunks dc ON dc.chunk_id = ids.chunk_id
                    WHERE dc.domain_id = %s
                      {phrase_join_filter}
                )"""
            )
            mat_params.extend(
                [domain_id, *f_scope_params, *f_meta_params, ts_arg, ids_cap, domain_id]
            )
            if is_phrase:
                mat_params.append(ts_arg)
            fts_unions.append(
                f"""(
                    SELECT m.chunk_id,
                           (
                               ts_rank_cd(m.fts_doc, {ts_fn}('english', %s))
                               + ts_rank_cd(m.fts_doc, websearch_to_tsquery('english', %s))
                           ) * m.authority_weight AS f_score,
                           {b_idx} AS b_prio
                    FROM {cte_name} m
                    ORDER BY f_score DESC, m.chunk_id ASC
                    LIMIT {f_lim}
                )"""
            )
            f_params.extend([ts_arg, pq_str])

        quorum_tsq = _build_quorum_anchor_tsquery(probes) if include_quorum_fts else None
        if quorum_tsq:
            quorum_prio = len(probes) + 1
            quorum_scan_cap = min(gin_cap, 350)
            mat_ctes.append(
                f"""_fts_mq_ids AS MATERIALIZED (
                    SELECT dc.chunk_id
                    FROM doc_chunks dc
                    WHERE dc.domain_id = %s
                      {f_stale_sql}
                      AND NOT dc.is_low_signal
                      AND dc.authority_weight > 0.0
                      {f_scope_sql}
                      {f_meta_sql}
                      AND dc.fts_doc @@ to_tsquery('english', %s)
                    LIMIT %s
                ),
                _fts_mq AS MATERIALIZED (
                    SELECT dc.chunk_id, dc.fts_doc, dc.authority_weight
                    FROM _fts_mq_ids ids
                    JOIN doc_chunks dc ON dc.chunk_id = ids.chunk_id
                    WHERE dc.domain_id = %s
                )"""
            )
            mat_params.extend(
                [
                    domain_id,
                    *f_scope_params,
                    *f_meta_params,
                    quorum_tsq,
                    quorum_scan_cap,
                    domain_id,
                ]
            )
            fts_unions.append(
                f"""(
                    SELECT m.chunk_id,
                           ts_rank_cd(m.fts_doc, to_tsquery('english', %s))
                           * m.authority_weight AS f_score,
                           {quorum_prio} AS b_prio
                    FROM _fts_mq m
                    ORDER BY f_score DESC, m.chunk_id ASC
                    LIMIT {f_lim}
                )"""
            )
            f_params.append(quorum_tsq)

        mat_prefix = (", ".join(mat_ctes) + ",") if mat_ctes else ""
        fts_sql = (
            " UNION ALL ".join(fts_unions)
            if fts_unions
            else "SELECT NULL::uuid AS chunk_id, 0.0::float8 AS f_score, 99 AS b_prio WHERE FALSE"
        )
        sql = f"""
            WITH {mat_prefix}{v_cte_sql},
            f AS (
                SELECT chunk_id,
                       ROW_NUMBER() OVER (
                           ORDER BY MAX(f_score) DESC, MIN(b_prio) ASC, chunk_id ASC
                       )::int AS f_rank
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
                   COALESCE(f.f_rank, -1) AS f_rank
            FROM u
            JOIN doc_chunks dc ON dc.chunk_id = u.chunk_id
            LEFT JOIN f ON f.chunk_id = u.chunk_id
            WHERE dc.domain_id = %s;
        """
        params: tuple[Any, ...] = (
            *mat_params,
            *v_params,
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
            f_rank = int(str(r[23] if r[23] is not None else -1))
            out.append((rec, cos_val, f_rank))
        return out
