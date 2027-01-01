"""PG17 FORCE RLS Corpus-IDF Okapi BM25, O(n) compound-token expansion & companion sync."""

from __future__ import annotations

import math
import os
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Final
from uuid import UUID

from psycopg import Connection

from context_scout.db.repos.lexical_compound_tokens import (
    PG_ENGLISH_STOPWORDS,
    build_compound_tsquery_expr,
    canonicalize_scopes,
    expand_compound_tokens,
    expand_text_for_tsvector,
    extract_query_units,
    format_unit_tsquery,
    is_safe_lexeme,
    split_compound_word,
)
from context_scout.db.schema import DocChunkRecord

BM25_K1: Final[float] = 1.2
BM25_B: Final[float] = 0.75
BM25_TITLE_BOOST: Final[float] = 2.5


def is_pg_bm25_enabled() -> bool:
    """Returns whether PG17 companion BM25/title-FTS routing is active (default True)."""
    raw = (os.environ.get("SCOUT_ENABLE_PG_BM25") or "1").strip().lower()
    return raw not in {"0", "false", "no", "off"}


@dataclass(frozen=True)
class VisibleCorpusStats:
    """Principal-visible corpus & term document frequency snapshot under FORCE RLS."""

    n_docs: int
    avg_body_dl: float
    avg_title_dl: float
    stem_by_raw: dict[str, str]
    df_by_stem: dict[str, int]
    idf_by_stem: dict[str, float]


def fetch_visible_corpus_term_stats(
    conn: Connection[tuple[object, ...]],
    domain_id: str,
    raw_tokens: Sequence[str],
) -> VisibleCorpusStats | None:
    """Fetches principal-visible N, avgdl, PG17 stems, and df in 1 FORCE RLS round-trip."""
    clean_tokens = [
        tok
        for tok in dict.fromkeys(str(t).strip().lower() for t in raw_tokens if str(t).strip())
        if is_safe_lexeme(tok) and tok not in PG_ENGLISH_STOPWORDS
    ][:48]
    if not clean_tokens:
        return None

    sql = """
        WITH _raw_q AS (
            SELECT ord::int, raw_tok,
                   (
                       SELECT u.lexeme
                       FROM unnest(to_tsvector('english', raw_tok)) AS u(lexeme, positions, weights)
                       LIMIT 1
                   ) AS stem
            FROM unnest(%s::text[]) WITH ORDINALITY AS t(raw_tok, ord)
        ),
        _corpus AS (
            SELECT COALESCE(SUM(chunk_count), 0)::bigint AS n_docs,
                   COALESCE(SUM(total_body_tokens), 0)::bigint AS tot_body,
                   COALESCE(SUM(total_title_tokens), 0)::bigint AS tot_title
            FROM doc_corpus_stats
            WHERE domain_id = %s
        ),
        _dfs AS (
            SELECT term, COALESCE(SUM(doc_freq), 0)::bigint AS df
            FROM doc_term_stats
            WHERE domain_id = %s
              AND term = ANY(
                  ARRAY(SELECT DISTINCT stem FROM _raw_q WHERE stem IS NOT NULL)
              )
            GROUP BY term
        )
        SELECT rq.raw_tok, rq.stem,
               c.n_docs, c.tot_body, c.tot_title,
               COALESCE(d.df, 0)::bigint AS df
        FROM _raw_q rq
        CROSS JOIN _corpus c
        LEFT JOIN _dfs d ON d.term = rq.stem
        ORDER BY rq.ord ASC;
    """
    cur = conn.execute(sql, (clean_tokens, domain_id, domain_id))
    rows = cur.fetchall() if hasattr(cur, "fetchall") else []
    if not rows:
        return None

    n_docs = int(str(rows[0][2] or 0))
    if n_docs <= 0:
        return None

    tot_body = int(str(rows[0][3] or 0))
    tot_title = int(str(rows[0][4] or 0))
    avg_body = max(1.0, tot_body / float(n_docs))
    avg_title = max(1.0, tot_title / float(n_docs))

    stem_by_raw: dict[str, str] = {}
    df_by_stem: dict[str, int] = {}
    idf_by_stem: dict[str, float] = {}
    for row in rows:
        raw_tok = str(row[0] or "")
        stem = str(row[1] or "")
        df_val = max(0, min(n_docs, int(str(row[5] or 0))))
        if raw_tok and stem:
            stem_by_raw[raw_tok] = stem
            df_by_stem[stem] = df_val
            idf_by_stem[stem] = math.log(1.0 + (n_docs - df_val + 0.5) / (df_val + 0.5))

    if not stem_by_raw:
        return None
    return VisibleCorpusStats(
        n_docs=n_docs,
        avg_body_dl=avg_body,
        avg_title_dl=avg_title,
        stem_by_raw=stem_by_raw,
        df_by_stem=df_by_stem,
        idf_by_stem=idf_by_stem,
    )


def _rank_units_by_idf(
    units: Sequence[tuple[str, tuple[str, ...]]],
    stats: VisibleCorpusStats,
) -> list[tuple[str, tuple[str, ...], float, int]]:
    ranked: list[tuple[str, tuple[str, ...], float, int, int]] = []
    for idx, (primary, alts) in enumerate(units):
        stem = stats.stem_by_raw.get(primary)
        idf = stats.idf_by_stem.get(stem, 0.0) if stem else 0.0
        df = stats.df_by_stem.get(stem, 0) if stem else 0
        if alts:
            for a in alts:
                if a.isdigit():
                    continue
                alt_stem = stats.stem_by_raw.get(a, "")
                alt_df = stats.df_by_stem.get(alt_stem, 0) if alt_stem else 0
                alt_idf = stats.idf_by_stem.get(alt_stem, 0.0) if alt_stem else 0.0
                if alt_df > 0 and (df == 0 or alt_idf > idf):
                    idf = alt_idf
                    df = alt_df
        ranked.append((primary, alts, idf, df, idx))
    # Prefer terms that actually appear in the visible corpus (df > 0) sorted by highest IDF.
    ranked.sort(key=lambda item: (0 if item[3] > 0 else 1, -item[2], item[3], item[4]))
    return [(p, alts, idf, df) for p, alts, idf, df, _ in ranked]


def _build_idf_title_tsquery(
    *,
    eff_title: str,
    probes: Sequence[str],
    stats: VisibleCorpusStats,
    extract_phrase_fn: Any = None,
) -> str | None:
    if eff_title:
        title_units = extract_query_units(eff_title)
        if not title_units:
            return None
        ranked_t = _rank_units_by_idf(title_units, stats)
        if len(ranked_t) <= 3:
            return " & ".join(format_unit_tsquery(p, alts) for p, alts, _, _ in ranked_t)
        anchors = [format_unit_tsquery(p, alts) for p, alts, _, _ in ranked_t[:2]]
        rem = [format_unit_tsquery(p, alts) for p, alts, _, _ in ranked_t[2:7]]
        return f"{' & '.join(anchors)} & ({' | '.join(rem)})"

    merged_units: list[tuple[str, tuple[str, ...]]] = []
    seen_p: set[str] = set()
    for probe in probes:
        if extract_phrase_fn is not None and extract_phrase_fn(probe)[0]:
            continue
        for p, alts in extract_query_units(probe):
            if p not in seen_p:
                seen_p.add(p)
                merged_units.append((p, alts))
    if not merged_units:
        return None
    ranked = _rank_units_by_idf(merged_units, stats)
    if len(ranked) >= 2:
        return " & ".join(format_unit_tsquery(p, alts) for p, alts, _, _ in ranked[:2])
    rare_single = ranked[0]
    if rare_single[3] <= max(1200, int(0.015 * stats.n_docs)):
        return format_unit_tsquery(rare_single[0], rare_single[1])
    return None


def _build_idf_rare_and_quorum_queries(
    probes: Sequence[str],
    stats: VisibleCorpusStats,
    *,
    include_quorum_fts: bool,
    extract_phrase_fn: Any = None,
) -> tuple[str | None, str | None]:
    merged_units: list[tuple[str, tuple[str, ...]]] = []
    seen_p: set[str] = set()
    for probe in probes:
        if extract_phrase_fn is not None and extract_phrase_fn(probe)[0]:
            continue
        for p, alts in extract_query_units(probe):
            if p not in seen_p:
                seen_p.add(p)
                merged_units.append((p, alts))
    if not merged_units:
        return None, None

    ranked = _rank_units_by_idf(merged_units, stats)
    rare_tsq: str | None = None
    rare_cap = max(600, int(0.005 * stats.n_docs))
    if ranked[0][3] <= rare_cap:
        rare_tsq = format_unit_tsquery(ranked[0][0], ranked[0][1])
    elif len(ranked) >= 2:
        rare_tsq = " & ".join(format_unit_tsquery(p, alts) for p, alts, _, _ in ranked[:2])

    quorum_tsq: str | None = None
    if include_quorum_fts and len(ranked) >= 4:
        anchors = [format_unit_tsquery(p, alts) for p, alts, _, _ in ranked[:2]]
        rem = [format_unit_tsquery(p, alts) for p, alts, _, _ in ranked[2:22]]
        if rem:
            quorum_tsq = f"{' & '.join(anchors)} & ({' | '.join(rem)})"
    return rare_tsq, quorum_tsq


def _build_idf_probe_tsquery(probe_str: str, stats: VisibleCorpusStats) -> str | None:
    units = extract_query_units(probe_str)
    if not units:
        return None
    ranked = _rank_units_by_idf(units, stats)
    if len(ranked) <= 4:
        return " & ".join(format_unit_tsquery(p, alts) for p, alts, _, _ in ranked)
    # Prune ultra-common noise words (>15% DF) when >=3 higher-IDF terms exist.
    selective = [item for item in ranked if item[3] <= max(500, int(0.15 * stats.n_docs))]
    chosen = selective[:5] if len(selective) >= 3 else ranked[:5]
    return " & ".join(format_unit_tsquery(p, alts) for p, alts, _, _ in chosen)


def _collect_query_stems_and_idfs(
    probes: Sequence[str],
    eff_title: str,
    stats: VisibleCorpusStats,
) -> tuple[list[str], list[float]]:
    raw_cands: list[str] = []
    for text in (eff_title, *probes):
        for p, alts in extract_query_units(text):
            raw_cands.append(p)
            for a in alts:
                if not a.isdigit():
                    raw_cands.append(a)
    stem_idfs: dict[str, float] = {}
    for raw_t in raw_cands:
        stem = stats.stem_by_raw.get(raw_t)
        if stem and stem not in stem_idfs:
            stem_idfs[stem] = stats.idf_by_stem.get(stem, 0.0)
    if not stem_idfs:
        return [], []
    ordered = sorted(stem_idfs.items(), key=lambda kv: (-kv[1], kv[0]))
    return [k for k, _ in ordered], [v for _, v in ordered]


def build_bm25_lexical_ctes_and_params(
    *,
    domain_id: str,
    probes: Sequence[str],
    eff_title: str,
    stats: VisibleCorpusStats,
    gin_cap: int,
    f_lim: int,
    stale_sql: str,
    scope_sql: str,
    scope_params: Sequence[Any],
    meta_sql: str,
    meta_params: Sequence[Any],
    include_quorum_fts: bool,
    extract_phrase_fn: Any,
) -> tuple[list[str], list[Any], str, list[Any]] | None:
    """Builds PG17 FORCE RLS GIN + Okapi BM25 SQL CTEs over doc_chunk_lexical ONLY."""
    q_lexemes, q_idfs = _collect_query_stems_and_idfs(probes, eff_title, stats)
    if not q_lexemes:
        return None

    cand_ctes: list[str] = []
    cand_params: list[Any] = []
    union_parts: list[str] = []
    phrase_strs: list[str] = []

    title_tsq = _build_idf_title_tsquery(
        eff_title=eff_title, probes=probes, stats=stats, extract_phrase_fn=extract_phrase_fn
    )
    if title_tsq:
        title_cap = min(gin_cap, 400)
        cand_ctes.append(
            f"""_fts_mt_ids AS MATERIALIZED (
                SELECT dcl.chunk_id
                FROM doc_chunk_lexical dcl
                WHERE dcl.domain_id = %s
                  {stale_sql}
                  AND NOT dcl.is_low_signal
                  AND dcl.authority_weight > 0.0
                  {scope_sql}
                  {meta_sql}
                  AND dcl.title_fts @@ to_tsquery('english', %s)
                LIMIT %s
            )"""
        )
        cand_params.extend([domain_id, *scope_params, *meta_params, title_tsq, title_cap])
        union_parts.append("SELECT chunk_id, 0 AS b_prio FROM _fts_mt_ids")

    rare_tsq, quorum_tsq = _build_idf_rare_and_quorum_queries(
        probes,
        stats,
        include_quorum_fts=include_quorum_fts,
        extract_phrase_fn=extract_phrase_fn,
    )
    if rare_tsq:
        rare_cap = min(gin_cap, 600)
        cand_ctes.append(
            f"""_fts_idf_ids AS MATERIALIZED (
                SELECT dcl.chunk_id
                FROM doc_chunk_lexical dcl
                WHERE dcl.domain_id = %s
                  {stale_sql}
                  AND NOT dcl.is_low_signal
                  AND dcl.authority_weight > 0.0
                  {scope_sql}
                  {meta_sql}
                  AND dcl.body_fts @@ to_tsquery('english', %s)
                LIMIT %s
            )"""
        )
        cand_params.extend([domain_id, *scope_params, *meta_params, rare_tsq, rare_cap])
        union_parts.append("SELECT chunk_id, 2 AS b_prio FROM _fts_idf_ids")

    for b_idx, pq_str in enumerate(probes, start=1):
        is_phrase, inner_phrase = extract_phrase_fn(pq_str)
        if is_phrase:
            phrase_strs.append(inner_phrase)
            ids_cap = min(gin_cap, 400)
            cand_ctes.append(
                f"""_fts_m{b_idx}_ids AS MATERIALIZED (
                    SELECT dcl.chunk_id
                    FROM doc_chunk_lexical dcl
                    WHERE dcl.domain_id = %s
                      {stale_sql}
                      AND NOT dcl.is_low_signal
                      AND dcl.authority_weight > 0.0
                      {scope_sql}
                      {meta_sql}
                      AND dcl.body_fts @@ phraseto_tsquery('english', %s)
                    LIMIT %s
                )"""
            )
            cand_params.extend([domain_id, *scope_params, *meta_params, inner_phrase, ids_cap])
            union_parts.append(f"SELECT chunk_id, {b_idx + 2} AS b_prio FROM _fts_m{b_idx}_ids")
        else:
            probe_tsq = _build_idf_probe_tsquery(pq_str, stats)
            if not probe_tsq:
                continue
            ids_cap = min(gin_cap, 600)
            cand_ctes.append(
                f"""_fts_m{b_idx}_ids AS MATERIALIZED (
                    SELECT dcl.chunk_id
                    FROM doc_chunk_lexical dcl
                    WHERE dcl.domain_id = %s
                      {stale_sql}
                      AND NOT dcl.is_low_signal
                      AND dcl.authority_weight > 0.0
                      {scope_sql}
                      {meta_sql}
                      AND dcl.body_fts @@ to_tsquery('english', %s)
                    LIMIT %s
                )"""
            )
            cand_params.extend([domain_id, *scope_params, *meta_params, probe_tsq, ids_cap])
            union_parts.append(f"SELECT chunk_id, {b_idx + 2} AS b_prio FROM _fts_m{b_idx}_ids")

    if quorum_tsq:
        quorum_cap = min(gin_cap, 500)
        cand_ctes.append(
            f"""_fts_mq_ids AS MATERIALIZED (
                SELECT dcl.chunk_id
                FROM doc_chunk_lexical dcl
                WHERE dcl.domain_id = %s
                  {stale_sql}
                  AND NOT dcl.is_low_signal
                  AND dcl.authority_weight > 0.0
                  {scope_sql}
                  {meta_sql}
                  AND dcl.body_fts @@ to_tsquery('english', %s)
                LIMIT %s
            )"""
        )
        cand_params.extend([domain_id, *scope_params, *meta_params, quorum_tsq, quorum_cap])
        union_parts.append("SELECT chunk_id, 1 AS b_prio FROM _fts_mq_ids")

    if not cand_ctes:
        return None

    cand_ctes.append(
        f"""_lex_dedup AS MATERIALIZED (
            SELECT chunk_id, MIN(b_prio)::int AS b_prio
            FROM ({" UNION ALL ".join(union_parts)}) _all_lex
            GROUP BY chunk_id
        ),
        _q_bm25 AS MATERIALIZED (
            SELECT lex, idf
            FROM unnest(%s::text[], %s::float8[]) AS qt(lex, idf)
        )"""
    )
    cand_params.extend([q_lexemes, q_idfs])

    phrase_parts = [
        "ts_rank_cd(dcl.body_fts, phraseto_tsquery('english', %s)) * 3.0" for _ in phrase_strs
    ]
    phrase_sql = (" + " + " + ".join(phrase_parts)) if phrase_parts else ""
    k1_plus_1 = BM25_K1 + 1.0
    one_minus_b = 1.0 - BM25_B
    f_pool_cap = min(100, max(90, f_lim * 2))
    f_cte_sql = f"""f AS MATERIALIZED (
        SELECT ranked.chunk_id,
               ROW_NUMBER() OVER (
                   ORDER BY ranked.bm25_score DESC, ranked.b_prio ASC, ranked.chunk_id ASC
               )::int AS f_rank
        FROM (
            SELECT scored.chunk_id,
                   scored.b_prio,
                   scored.bm25_score,
                   ROW_NUMBER() OVER (
                       PARTITION BY scored.doc_id
                       ORDER BY scored.bm25_score DESC, scored.b_prio ASC, scored.chunk_id ASC
                   ) AS doc_rn
            FROM (
                SELECT ld.chunk_id,
                       dc.doc_id,
                       ld.b_prio,
                       (
                           COALESCE((
                               SELECT SUM(
                                   qb.idf * (
                                       (
                                           COALESCE(array_length(ub.positions, 1), 0)::float8
                                           * {k1_plus_1}
                                       )
                                       / (
                                           COALESCE(array_length(ub.positions, 1), 0)::float8
                                           + {BM25_K1} * (
                                               {one_minus_b}
                                               + {BM25_B} * (
                                                   GREATEST(1, dcl.body_token_count)::float8 / %s
                                               )
                                           )
                                       )
                                   )
                               )
                               FROM unnest(dcl.body_fts) AS ub(lexeme, positions, weights)
                               JOIN _q_bm25 qb ON qb.lex = ub.lexeme
                           ), 0.0)
                           + {BM25_TITLE_BOOST} * COALESCE((
                               SELECT SUM(
                                   qb.idf * (
                                       (
                                           COALESCE(array_length(ut.positions, 1), 0)::float8
                                           * {k1_plus_1}
                                       )
                                       / (
                                           COALESCE(array_length(ut.positions, 1), 0)::float8
                                           + {BM25_K1} * (
                                               {one_minus_b}
                                               + {BM25_B} * (
                                                   GREATEST(1, dcl.title_token_count)::float8 / %s
                                               )
                                           )
                                       )
                                   )
                               )
                               FROM unnest(dcl.title_fts) AS ut(lexeme, positions, weights)
                               JOIN _q_bm25 qb ON qb.lex = ut.lexeme
                           ), 0.0)
                           + CASE WHEN ld.b_prio = 1 THEN 18.0 ELSE 0.0 END
                           {phrase_sql}
                       ) * dcl.authority_weight AS bm25_score
                FROM _lex_dedup ld
                JOIN doc_chunk_lexical dcl ON dcl.chunk_id = ld.chunk_id
                JOIN doc_chunks dc ON dc.chunk_id = dcl.chunk_id AND dc.domain_id = dcl.domain_id
                WHERE dcl.domain_id = %s
            ) scored
        ) ranked
        WHERE ranked.doc_rn <= 2
        ORDER BY ranked.bm25_score DESC, ranked.b_prio ASC, ranked.chunk_id ASC
        LIMIT {f_pool_cap}
    )"""
    f_params: list[Any] = [stats.avg_body_dl, stats.avg_title_dl, *phrase_strs, domain_id]
    return cand_ctes, cand_params, f_cte_sql, f_params


def _apply_stats_delta_python_sig(
    conn: Connection[tuple[object, ...]],
    chunk_ids: Sequence[UUID],
    *,
    sign: int,
    include_all_rows: bool = False,
) -> None:
    """Applies exact scope-partitioned stats delta (+1/-1) without pgcrypto dependency."""
    if not chunk_ids or sign not in (-1, 1):
        return
    cids = list(dict.fromkeys(chunk_ids))
    active_filter = (
        ""
        if (include_all_rows and sign < 0)
        else ("AND NOT dcl.is_stale AND NOT dcl.is_low_signal AND dcl.authority_weight > 0.0")
    )
    rows = conn.execute(
        f"""
        SELECT dcl.tenant_id,
               dcl.domain_id,
               dcl.allowed_scopes,
               dcl.body_token_count,
               dcl.title_token_count,
               ARRAY(
                   SELECT DISTINCT lex
                   FROM (
                       SELECT ub.lexeme AS lex
                       FROM unnest(dcl.body_fts) AS ub(lexeme, positions, weights)
                       UNION ALL
                       SELECT ut.lexeme AS lex
                       FROM unnest(dcl.title_fts) AS ut(lexeme, positions, weights)
                   ) t
               ) AS terms
        FROM doc_chunk_lexical dcl
        WHERE dcl.chunk_id = ANY(%s::uuid[])
          {active_filter};
        """,
        (cids,),
    ).fetchall()
    if not rows:
        return

    corp_delta: dict[tuple[UUID, str, str], tuple[list[str], int, int, int]] = {}
    term_delta: dict[tuple[UUID, str, str, str], tuple[list[str], int]] = {}
    for row in rows:
        tid = UUID(str(row[0]))
        did = str(row[1])
        raw_scopes = [str(s) for s in row[2]] if isinstance(row[2], (list, tuple)) else []
        sig, norm_scopes = canonicalize_scopes(raw_scopes)
        b_tok = int(str(row[3] or 0))
        t_tok = int(str(row[4] or 0))
        terms = [str(t) for t in row[5]] if isinstance(row[5], (list, tuple)) else []

        ckey = (tid, did, sig)
        prev_c = corp_delta.get(ckey)
        if prev_c is None:
            corp_delta[ckey] = (norm_scopes, sign, sign * b_tok, sign * t_tok)
        else:
            corp_delta[ckey] = (
                prev_c[0],
                prev_c[1] + sign,
                prev_c[2] + sign * b_tok,
                prev_c[3] + sign * t_tok,
            )
        for term in terms:
            tkey = (tid, did, sig, term)
            prev_t = term_delta.get(tkey)
            if prev_t is None:
                term_delta[tkey] = (norm_scopes, sign)
            else:
                term_delta[tkey] = (prev_t[0], prev_t[1] + sign)

    with conn.cursor() as cur:
        if sign > 0:
            cur.executemany(
                """
                INSERT INTO doc_corpus_stats (
                    tenant_id, domain_id, scope_signature, allowed_scopes,
                    chunk_count, total_body_tokens, total_title_tokens
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (tenant_id, domain_id, scope_signature) DO UPDATE SET
                    chunk_count = doc_corpus_stats.chunk_count + EXCLUDED.chunk_count,
                    total_body_tokens = (
                        doc_corpus_stats.total_body_tokens + EXCLUDED.total_body_tokens
                    ),
                    total_title_tokens = (
                        doc_corpus_stats.total_title_tokens + EXCLUDED.total_title_tokens
                    );
                """,
                [
                    (tid, did, sig, scopes, cnt, b_sum, t_sum)
                    for (tid, did, sig), (scopes, cnt, b_sum, t_sum) in sorted(corp_delta.items())
                ],
            )
            cur.executemany(
                """
                INSERT INTO doc_term_stats (
                    tenant_id, domain_id, scope_signature, term, allowed_scopes, doc_freq
                )
                VALUES (%s, %s, %s, %s, %s, %s)
                ON CONFLICT (tenant_id, domain_id, scope_signature, term) DO UPDATE SET
                    doc_freq = doc_term_stats.doc_freq + EXCLUDED.doc_freq;
                """,
                [
                    (tid, did, sig, term, scopes, df_d)
                    for (tid, did, sig, term), (scopes, df_d) in sorted(term_delta.items())
                ],
            )
        else:
            cur.executemany(
                """
                UPDATE doc_corpus_stats
                SET chunk_count = GREATEST(0, chunk_count + %s),
                    total_body_tokens = GREATEST(0, total_body_tokens + %s),
                    total_title_tokens = GREATEST(0, total_title_tokens + %s)
                WHERE tenant_id = %s AND domain_id = %s AND scope_signature = %s;
                """,
                [
                    (cnt, b_sum, t_sum, tid, did, sig)
                    for (tid, did, sig), (_scopes, cnt, b_sum, t_sum) in sorted(corp_delta.items())
                ],
            )
            cur.executemany(
                """
                UPDATE doc_term_stats
                SET doc_freq = GREATEST(0, doc_freq + %s)
                WHERE tenant_id = %s AND domain_id = %s AND scope_signature = %s AND term = %s;
                """,
                [
                    (df_d, tid, did, sig, term)
                    for (tid, did, sig, term), (_scopes, df_d) in sorted(term_delta.items())
                ],
            )
            cur.execute(
                "DELETE FROM doc_term_stats dts "
                "USING unnest(%s::uuid[], %s::text[], %s::text[]) AS k(tid, did, sig) "
                "WHERE dts.doc_freq <= 0 "
                "AND dts.tenant_id = k.tid AND dts.domain_id = k.did "
                "AND dts.scope_signature = k.sig;",
                (
                    [tid for (tid, _d, _s) in corp_delta],
                    [did for (_t, did, _s) in corp_delta],
                    [sig for (_t, _d, sig) in corp_delta],
                ),
            )
            cur.execute(
                "DELETE FROM doc_corpus_stats dcs "
                "USING unnest(%s::uuid[], %s::text[], %s::text[]) AS k(tid, did, sig) "
                "WHERE dcs.chunk_count <= 0 "
                "AND dcs.tenant_id = k.tid AND dcs.domain_id = k.did "
                "AND dcs.scope_signature = k.sig;",
                (
                    [tid for (tid, _d, _s) in corp_delta],
                    [did for (_t, did, _s) in corp_delta],
                    [sig for (_t, _d, sig) in corp_delta],
                ),
            )


def _sanitize_pg(val: str) -> str:
    return val.replace("\x00", "")


def sync_lexical_for_chunks(
    conn: Connection[tuple[object, ...]],
    records: Sequence[DocChunkRecord],
    *,
    update_stats: bool = True,
) -> int:
    """Upserts doc_chunk_lexical & optionally updates scope-partitioned BM25 stats."""
    if not records:
        return 0
    deduped = list({r.chunk_id: r for r in records}.values())
    chunk_ids = [r.chunk_id for r in deduped]
    if update_stats:
        _apply_stats_delta_python_sig(conn, chunk_ids, sign=-1)

    with conn.cursor() as cur:
        cur.execute(
            """
            CREATE TEMP TABLE IF NOT EXISTS _scout_doc_chunk_lexical_stage (
                chunk_id UUID NOT NULL,
                tenant_id UUID NOT NULL,
                domain_id TEXT NOT NULL,
                allowed_scopes TEXT[] NOT NULL,
                source_type TEXT NOT NULL,
                published_date DATE,
                authority_weight REAL NOT NULL,
                is_stale BOOLEAN NOT NULL,
                is_low_signal BOOLEAN NOT NULL,
                title_raw TEXT NOT NULL,
                body_raw TEXT NOT NULL,
                title_token_count BIGINT NOT NULL,
                body_token_count BIGINT NOT NULL
            ) ON COMMIT DROP;
            """
        )
        cur.execute("TRUNCATE TABLE _scout_doc_chunk_lexical_stage;")
        with cur.copy(
            """
            COPY _scout_doc_chunk_lexical_stage (
                chunk_id, tenant_id, domain_id, allowed_scopes, source_type,
                published_date, authority_weight, is_stale, is_low_signal,
                title_raw, body_raw, title_token_count, body_token_count
            ) FROM STDIN
            """
        ) as copy:
            for r in deduped:
                clean_doc_title = _sanitize_pg(r.doc_title).strip()
                clean_sec = _sanitize_pg(r.section_heading).strip()
                raw_hpath = (
                    r.metadata_json.get("heading_path")
                    if isinstance(r.metadata_json, dict)
                    else None
                )
                clean_hpath = (
                    _sanitize_pg(" ".join(str(h) for h in raw_hpath if str(h).strip()))
                    if isinstance(raw_hpath, list)
                    else ""
                )
                heading_ctx = clean_hpath if clean_hpath else clean_sec
                title_src = f"{clean_doc_title} {heading_ctx}".strip()
                body_prefix_parts: list[str] = []
                if clean_doc_title:
                    body_prefix_parts.append(clean_doc_title)
                if heading_ctx and heading_ctx.lower() != clean_doc_title.lower():
                    body_prefix_parts.append(heading_ctx)
                clean_ctx_hdr = _sanitize_pg(r.contextual_header).strip()
                if clean_ctx_hdr:
                    body_prefix_parts.append(clean_ctx_hdr)
                body_prefix_parts.append(_sanitize_pg(r.verbatim_content).strip())
                body_src = " ".join(p for p in body_prefix_parts if p).strip()
                title_exp, title_cnt = expand_text_for_tsvector(title_src)
                body_exp, body_cnt = expand_text_for_tsvector(body_src)
                copy.write_row(
                    (
                        r.chunk_id,
                        r.tenant_id,
                        r.domain_id,
                        list(r.allowed_scopes),
                        r.source_type,
                        r.published_date,
                        float(r.authority_weight),
                        bool(r.is_stale),
                        bool(r.is_low_signal),
                        title_exp,
                        body_exp,
                        title_cnt,
                        body_cnt,
                    )
                )
        cur.execute(
            """
            INSERT INTO doc_chunk_lexical (
                chunk_id, tenant_id, domain_id, allowed_scopes, source_type,
                published_date, authority_weight, is_stale, is_low_signal,
                title_fts, body_fts, title_token_count, body_token_count
            )
            SELECT
                chunk_id, tenant_id, domain_id, allowed_scopes, source_type,
                published_date, authority_weight, is_stale, is_low_signal,
                to_tsvector('english', title_raw),
                to_tsvector('english', body_raw),
                title_token_count, body_token_count
            FROM _scout_doc_chunk_lexical_stage
            ON CONFLICT (chunk_id) DO UPDATE SET
                allowed_scopes = EXCLUDED.allowed_scopes,
                source_type = EXCLUDED.source_type,
                published_date = EXCLUDED.published_date,
                authority_weight = EXCLUDED.authority_weight,
                is_stale = EXCLUDED.is_stale,
                is_low_signal = EXCLUDED.is_low_signal,
                title_fts = EXCLUDED.title_fts,
                body_fts = EXCLUDED.body_fts,
                title_token_count = EXCLUDED.title_token_count,
                body_token_count = EXCLUDED.body_token_count;
            """
        )
    if update_stats:
        _apply_stats_delta_python_sig(conn, chunk_ids, sign=1)
    return len(deduped)


def rebuild_domain_lexical_stats(
    conn: Connection[tuple[object, ...]],
    *,
    tenant_id: UUID,
    domain_id: str,
) -> dict[str, int]:
    """Rebuilds doc_corpus_stats and doc_term_stats for one domain via C-level ts_stat."""
    from psycopg import sql as pgsql

    conn.execute("SET LOCAL statement_timeout = 0;")
    conn.execute("SET LOCAL work_mem = '256MB';")
    conn.execute(
        "DELETE FROM doc_term_stats WHERE tenant_id = %s AND domain_id = %s;",
        (tenant_id, domain_id),
    )
    conn.execute(
        "DELETE FROM doc_corpus_stats WHERE tenant_id = %s AND domain_id = %s;",
        (tenant_id, domain_id),
    )
    scope_rows = conn.execute(
        """
        INSERT INTO doc_corpus_stats (
            tenant_id, domain_id, scope_signature, allowed_scopes,
            chunk_count, total_title_tokens, total_body_tokens
        )
        SELECT
            tenant_id,
            domain_id,
            array_to_string(
                ARRAY(SELECT DISTINCT s FROM unnest(allowed_scopes) AS s ORDER BY s),
                '|'
            ) AS scope_signature,
            ARRAY(SELECT DISTINCT s FROM unnest(allowed_scopes) AS s ORDER BY s) AS canon_scopes,
            COUNT(*)::BIGINT,
            COALESCE(SUM(title_token_count), 0)::BIGINT,
            COALESCE(SUM(body_token_count), 0)::BIGINT
        FROM doc_chunk_lexical
        WHERE tenant_id = %s
          AND domain_id = %s
          AND NOT is_stale
        GROUP BY tenant_id, domain_id, scope_signature, canon_scopes
        RETURNING scope_signature, allowed_scopes;
        """,
        (tenant_id, domain_id),
    ).fetchall()
    for scope_sig, canon_scopes in scope_rows:
        if len(scope_rows) == 1:
            inner_sql = (
                pgsql.SQL(
                    "SELECT setweight(title_fts, 'A') || body_fts "
                    "FROM doc_chunk_lexical "
                    "WHERE tenant_id = {} AND domain_id = {} AND NOT is_stale"
                )
                .format(pgsql.Literal(str(tenant_id)), pgsql.Literal(domain_id))
                .as_string(conn if hasattr(conn, "info") else None)
            )
        else:
            inner_sql = (
                pgsql.SQL(
                    "SELECT setweight(title_fts, 'A') || body_fts "
                    "FROM doc_chunk_lexical "
                    "WHERE tenant_id = {} AND domain_id = {} AND NOT is_stale "
                    "AND array_to_string("
                    "ARRAY(SELECT DISTINCT s FROM unnest(allowed_scopes) AS s ORDER BY s), '|'"
                    ") = {}"
                )
                .format(
                    pgsql.Literal(str(tenant_id)),
                    pgsql.Literal(domain_id),
                    pgsql.Literal(str(scope_sig)),
                )
                .as_string(conn if hasattr(conn, "info") else None)
            )
        conn.execute(
            """
            INSERT INTO doc_term_stats (
                tenant_id, domain_id, scope_signature, allowed_scopes, term, doc_freq
            )
            SELECT %s, %s, %s, %s, word, ndoc::BIGINT
            FROM ts_stat(%s);
            """,
            (tenant_id, domain_id, scope_sig, canon_scopes, inner_sql),
        )
    c_row = conn.execute(
        "SELECT COUNT(*) FROM doc_corpus_stats WHERE tenant_id = %s AND domain_id = %s;",
        (tenant_id, domain_id),
    ).fetchone()
    t_row = conn.execute(
        "SELECT COUNT(*) FROM doc_term_stats WHERE tenant_id = %s AND domain_id = %s;",
        (tenant_id, domain_id),
    ).fetchone()
    return {
        "corpus_rows": int(str(c_row[0])) if c_row else 0,
        "term_rows": int(str(t_row[0])) if t_row else 0,
    }


def sync_lexical_stale_for_doc_ids(
    conn: Connection[tuple[object, ...]],
    domain_id: str,
    doc_ids: Sequence[str],
) -> int:
    """Marks doc_chunk_lexical stale for doc_ids and decrements BM25 stats."""
    clean_ids = [d for d in doc_ids if d]
    if not clean_ids:
        return 0
    rows = conn.execute(
        """
        SELECT chunk_id
        FROM doc_chunk_lexical
        WHERE domain_id = %s AND chunk_id IN (
            SELECT chunk_id FROM doc_chunks WHERE domain_id = %s AND doc_id = ANY(%s::text[])
        ) AND NOT is_stale;
        """,
        (domain_id, domain_id, clean_ids),
    ).fetchall()
    cids = [UUID(str(r[0])) for r in rows]
    if not cids:
        return 0
    _apply_stats_delta_python_sig(conn, cids, sign=-1)
    cur = conn.execute(
        "UPDATE doc_chunk_lexical SET is_stale = TRUE "
        "WHERE domain_id = %s AND chunk_id = ANY(%s::uuid[]);",
        (domain_id, cids),
    )
    return max(cur.rowcount or 0, 0)


def sync_lexical_scopes_for_doc_id(
    conn: Connection[tuple[object, ...]],
    domain_id: str,
    doc_id: str,
    allowed_scopes: Sequence[str],
) -> int:
    """Moves doc_chunk_lexical & BM25 stats when doc_chunks.allowed_scopes changes."""
    if not doc_id:
        return 0
    rows = conn.execute(
        """
        SELECT chunk_id
        FROM doc_chunk_lexical
        WHERE domain_id = %s
          AND NOT is_stale
          AND chunk_id IN (
              SELECT chunk_id FROM doc_chunks WHERE domain_id = %s AND doc_id = %s AND NOT is_stale
          );
        """,
        (domain_id, domain_id, doc_id),
    ).fetchall()
    cids = [UUID(str(r[0])) for r in rows]
    if not cids:
        return 0
    _apply_stats_delta_python_sig(conn, cids, sign=-1)
    cur = conn.execute(
        "UPDATE doc_chunk_lexical SET allowed_scopes = %s "
        "WHERE domain_id = %s AND chunk_id = ANY(%s::uuid[]);",
        (list(allowed_scopes), domain_id, cids),
    )
    _apply_stats_delta_python_sig(conn, cids, sign=1)
    return max(cur.rowcount or 0, 0)


def sync_lexical_stale_for_chunk_ids(
    conn: Connection[tuple[object, ...]],
    domain_id: str,
    chunk_ids: Sequence[UUID],
) -> int:
    """Marks doc_chunk_lexical stale for chunk_ids and decrements BM25 stats."""
    clean_cids = list(dict.fromkeys(chunk_ids))
    if not clean_cids:
        return 0
    rows = conn.execute(
        "SELECT chunk_id FROM doc_chunk_lexical "
        "WHERE domain_id = %s AND chunk_id = ANY(%s::uuid[]) AND NOT is_stale;",
        (domain_id, clean_cids),
    ).fetchall()
    cids = [UUID(str(r[0])) for r in rows]
    if not cids:
        return 0
    _apply_stats_delta_python_sig(conn, cids, sign=-1)
    cur = conn.execute(
        "UPDATE doc_chunk_lexical SET is_stale = TRUE "
        "WHERE domain_id = %s AND chunk_id = ANY(%s::uuid[]);",
        (domain_id, cids),
    )
    return max(cur.rowcount or 0, 0)


def purge_lexical_for_doc_ids(
    conn: Connection[tuple[object, ...]],
    domain_id: str,
    doc_ids: Sequence[str] = (),
    *,
    version_str: str | None = None,
    chunk_ids: Sequence[UUID] = (),
) -> int:
    """Decrements BM25 stats (incl. stale/low-signal) and deletes doc_chunk_lexical rows."""
    clean_cids = list(dict.fromkeys(chunk_ids))
    clean_dids = [d for d in dict.fromkeys(doc_ids) if d]
    cids: list[UUID] = []
    if clean_cids:
        rows = conn.execute(
            "SELECT chunk_id FROM doc_chunk_lexical "
            "WHERE domain_id = %s AND chunk_id = ANY(%s::uuid[]);",
            (domain_id, clean_cids),
        ).fetchall()
        cids = [UUID(str(r[0])) for r in rows]
    elif clean_dids:
        ver_sql = " AND version_str = %s" if version_str is not None else ""
        params: tuple[Any, ...] = (
            (domain_id, domain_id, clean_dids, version_str)
            if version_str is not None
            else (domain_id, domain_id, clean_dids)
        )
        rows = conn.execute(
            f"""
            SELECT chunk_id FROM doc_chunk_lexical
            WHERE domain_id = %s AND chunk_id IN (
                SELECT chunk_id FROM doc_chunks
                WHERE domain_id = %s AND doc_id = ANY(%s::text[]){ver_sql}
            );
            """,
            params,
        ).fetchall()
        cids = [UUID(str(r[0])) for r in rows]
    if not cids:
        return 0
    _apply_stats_delta_python_sig(conn, cids, sign=-1, include_all_rows=True)
    cur = conn.execute(
        "DELETE FROM doc_chunk_lexical WHERE domain_id = %s AND chunk_id = ANY(%s::uuid[]);",
        (domain_id, cids),
    )
    return max(cur.rowcount or 0, 0)


def purge_lexical_for_domain(
    conn: Connection[tuple[object, ...]],
    domain_id: str,
) -> int:
    """Purges doc_chunk_lexical, doc_term_stats, and doc_corpus_stats for domain_id under RLS."""
    cur = conn.execute("DELETE FROM doc_chunk_lexical WHERE domain_id = %s;", (domain_id,))
    conn.execute("DELETE FROM doc_term_stats WHERE domain_id = %s;", (domain_id,))
    conn.execute("DELETE FROM doc_corpus_stats WHERE domain_id = %s;", (domain_id,))
    return max(cur.rowcount or 0, 0)


def purge_lexical_for_doc_filter(
    conn: Connection[tuple[object, ...]],
    domain_id: str,
    *,
    doc_id: str | None = None,
    wiki_doc_variants: Sequence[str] = (),
) -> int:
    """Decrements BM25 stats and deletes matching doc_chunk_lexical rows before DELETE."""
    if doc_id:
        return purge_lexical_for_doc_ids(conn, domain_id, [doc_id])
    cids: list[UUID] = []
    if wiki_doc_variants and len(wiki_doc_variants) == 2:
        repo_a, repo_b = wiki_doc_variants
        rows = conn.execute(
            """
            SELECT chunk_id FROM doc_chunk_lexical
            WHERE domain_id = %s AND chunk_id IN (
                SELECT chunk_id FROM doc_chunks
                WHERE domain_id = %s
                  AND source_type = 'repo_wiki'
                  AND (
                      doc_id = %s OR doc_id LIKE %s
                      OR doc_id = %s OR doc_id LIKE %s
                  )
            );
            """,
            (
                domain_id,
                domain_id,
                f"repo_wiki:{repo_a}",
                f"repo_wiki:{repo_a}:%",
                f"repo_wiki:{repo_b}",
                f"repo_wiki:{repo_b}:%",
            ),
        ).fetchall()
        cids = [UUID(str(r[0])) for r in rows]

    if not cids:
        return 0
    _apply_stats_delta_python_sig(conn, cids, sign=-1, include_all_rows=True)
    cur = conn.execute(
        "DELETE FROM doc_chunk_lexical WHERE domain_id = %s AND chunk_id = ANY(%s::uuid[]);",
        (domain_id, cids),
    )
    return max(cur.rowcount or 0, 0)


def search_lexical_exact_bm25(
    conn: Connection[tuple[object, ...]],
    domain_id: str,
    *,
    exact_terms: Sequence[str],
    phrase_queries: Sequence[str],
    clean_title: str,
    scopes: Sequence[str],
    stale_sql: str,
    scope_sql: str,
    scope_params: Sequence[Any],
    meta_sql: str,
    meta_params: Sequence[Any],
    gin_cap: int,
    limit_k: int,
    row_to_chunk_fn: Any,
    chunk_select_cols: str,
) -> list[DocChunkRecord] | None:
    """Executes compound-aware BM25 search_doc_chunks_lexical_exact on doc_chunk_lexical."""
    _ = scopes
    raw_toks: list[str] = []
    for text in (clean_title, *exact_terms, *phrase_queries):
        for p, alts in extract_query_units(text):
            raw_cands = [p, *(a for a in alts if not a.isdigit())]
            raw_toks.extend(raw_cands)
    stats = fetch_visible_corpus_term_stats(conn, domain_id, raw_toks)
    if stats is None:
        return None

    probes = [t for t in exact_terms if t and t.strip()][:6]
    if phrase_queries:
        ph_probes = [f'"{p.strip().strip(chr(34))}"' for p in phrase_queries if p and p.strip()][:3]
        probes = ph_probes + probes
    if not probes and clean_title:
        probes = [clean_title]

    def _extract_ph(p: str) -> tuple[bool, str]:
        s = p.strip()
        if len(s) >= 5 and s.startswith('"') and s.endswith('"'):
            inner = " ".join(s[1:-1].split()).strip()
            if len(inner.split()) >= 2:
                return True, inner
        return False, s

    built = build_bm25_lexical_ctes_and_params(
        domain_id=domain_id,
        probes=probes[:6],
        eff_title=clean_title,
        stats=stats,
        gin_cap=gin_cap,
        f_lim=limit_k,
        stale_sql=stale_sql.replace("dc.", "dcl."),
        scope_sql=scope_sql.replace("dc.", "dcl."),
        scope_params=scope_params,
        meta_sql=meta_sql.replace("dc.", "dcl."),
        meta_params=meta_params,
        include_quorum_fts=True,
        extract_phrase_fn=_extract_ph,
    )
    if built is None:
        return None
    cand_ctes, bm25_cand_params, f_cte_sql, bm25_f_params = built
    title_strict_sql = ""
    title_strict_params: list[Any] = []
    if clean_title:
        strict_tsq = build_compound_tsquery_expr(clean_title, max_terms=6)
        if strict_tsq:
            title_strict_sql = "AND dcl.title_fts @@ to_tsquery('english', %s)"
            title_strict_params.append(strict_tsq)
    sql = f"""
        WITH {", ".join(cand_ctes)},
        {f_cte_sql}
        SELECT {chunk_select_cols}
        FROM f
        JOIN doc_chunks dc ON dc.chunk_id = f.chunk_id
        JOIN doc_chunk_lexical dcl ON dcl.chunk_id = f.chunk_id
        WHERE dc.domain_id = %s
          {title_strict_sql}
        ORDER BY f.f_rank ASC
        LIMIT %s;
    """
    rows = conn.execute(
        sql, (*bm25_cand_params, *bm25_f_params, domain_id, *title_strict_params, limit_k)
    ).fetchall()
    return [row_to_chunk_fn(r) for r in rows]


__all__ = [
    "BM25_B",
    "BM25_K1",
    "BM25_TITLE_BOOST",
    "PG_ENGLISH_STOPWORDS",
    "VisibleCorpusStats",
    "build_bm25_lexical_ctes_and_params",
    "build_compound_tsquery_expr",
    "canonicalize_scopes",
    "expand_compound_tokens",
    "expand_text_for_tsvector",
    "fetch_visible_corpus_term_stats",
    "is_pg_bm25_enabled",
    "purge_lexical_for_doc_filter",
    "purge_lexical_for_doc_ids",
    "purge_lexical_for_domain",
    "search_lexical_exact_bm25",
    "split_compound_word",
    "sync_lexical_for_chunks",
    "sync_lexical_scopes_for_doc_id",
    "sync_lexical_stale_for_chunk_ids",
    "sync_lexical_stale_for_doc_ids",
]
