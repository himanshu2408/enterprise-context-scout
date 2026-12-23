"""PostgreSQL 17 FORCE RLS V2 document summary, entity graph & recency tools."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime
from typing import Any
from uuid import UUID

from psycopg import Connection

from context_scout.db.repos.pg_doc_agentic_tools import (
    _build_metadata_where,
    _build_stale_where,
    _clean_probe_text,
    _format_scope_gin_where,
    _read_principal_scopes,
)
from context_scout.retrieval.embedder import validate_non_zero_embedding

_ISO_DATE_PREFIX_RE = re.compile(r"^(\d{4})-(\d{2})-(\d{2})")
_WORD_TOK_RE = re.compile(r"[A-Za-z0-9]+(?:-[A-Za-z0-9]+)*")


@dataclass
class DocSummaryHit:
    """Visible document summary record returned by summary vector/metadata search."""

    id: UUID
    tenant_id: UUID
    domain_id: str
    doc_id: str
    source_type: str
    doc_title: str
    published_date: datetime | None
    summary_text: str
    toc_json: list[dict[str, Any]]
    metadata_json: dict[str, Any]
    embedding_space_id: str
    acl_allow_principals: list[str]
    similarity: float = 0.0
    effective_date: date | None = None
    recency_rank: int | None = None
    recency_header: str = ""


@dataclass
class EntityNeighborHit:
    """Visible neighbor document expanded from doc_edges or shared doc_entities under RLS."""

    doc_id: str
    source_doc_id: str
    edge_kind: str
    weight: float
    shared_entities: tuple[str, ...]
    doc_title: str
    source_type: str
    published_date: datetime | None
    summary_text: str
    effective_date: date | None = None
    recency_rank: int | None = None
    recency_header: str = ""


def coerce_effective_date(
    published_date: date | datetime | str | None,
    metadata_json: Mapping[str, Any] | None = None,
) -> date | None:
    """Normalizes published_date or metadata_json timestamps to a calendar date."""
    if isinstance(published_date, datetime):
        dt = published_date.astimezone(UTC) if published_date.tzinfo is not None else published_date
        return dt.date()
    if isinstance(published_date, date):
        return published_date
    if isinstance(published_date, str):
        m = _ISO_DATE_PREFIX_RE.match(published_date.strip())
        if m:
            try:
                return date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
            except ValueError:
                pass
    meta = metadata_json if isinstance(metadata_json, Mapping) else {}
    for key in (
        "effective_date",
        "published_at",
        "published_date",
        "updated_at",
        "created_at",
        "date",
    ):
        val = meta.get(key)
        if val is None or val is published_date:
            continue
        parsed = coerce_effective_date(val, None)
        if parsed is not None:
            return parsed
    return None


def _extract_doc_item_id_and_date(item: Any) -> tuple[str, date | None]:
    if isinstance(item, Mapping):
        did = str(item.get("doc_id") or "").strip()
        pub = item.get("published_date") or item.get("effective_date")
        meta = item.get("metadata_json") if isinstance(item.get("metadata_json"), Mapping) else item
        return did, coerce_effective_date(pub, meta)
    did = str(getattr(item, "doc_id", "") or "").strip()
    eff = getattr(item, "effective_date", None)
    if isinstance(eff, date):
        return did, eff
    pub = getattr(item, "published_date", None)
    meta = getattr(item, "metadata_json", None)
    return did, coerce_effective_date(pub, meta if isinstance(meta, Mapping) else None)


def compute_doc_recency_ranks(docs: Sequence[Any]) -> dict[str, int]:
    """Ranks distinct dated doc_ids from 1 (latest) to N (oldest), preserving ties."""
    best_by_doc: dict[str, date] = {}
    for item in docs:
        did, eff = _extract_doc_item_id_and_date(item)
        if not did or eff is None:
            continue
        prev = best_by_doc.get(did)
        if prev is None or eff > prev:
            best_by_doc[did] = eff
    if not best_by_doc:
        return {}
    distinct_dates = sorted(set(best_by_doc.values()), reverse=True)
    rank_by_date = {dt: idx + 1 for idx, dt in enumerate(distinct_dates)}
    return {did: rank_by_date[dt] for did, dt in best_by_doc.items()}


def format_effective_date_recency_header(
    effective_date: date | datetime | str | None,
    *,
    recency_rank: int | None = None,
) -> str:
    """Formats canonical `[EFFECTIVE_DATE | RECENCY_RANK: 1=LATEST]` metadata tag."""
    eff = coerce_effective_date(effective_date)
    date_part = eff.isoformat() if eff is not None else "UNKNOWN"
    if recency_rank is None or eff is None:
        rank_part = "UNRANKED"
    elif int(recency_rank) == 1:
        rank_part = "1=LATEST"
    else:
        rank_part = str(int(recency_rank))
    return f"[EFFECTIVE_DATE: {date_part} | RECENCY_RANK: {rank_part}]"


def build_doc_recency_metadata_map(docs: Sequence[Any]) -> dict[str, str]:
    """Builds `{doc_id: '[EFFECTIVE_DATE: ... | RECENCY_RANK: ...]'} ` for retrieved docs."""
    ranks = compute_doc_recency_ranks(docs)
    out: dict[str, str] = {}
    for item in docs:
        did, eff = _extract_doc_item_id_and_date(item)
        if not did or did in out:
            continue
        out[did] = format_effective_date_recency_header(eff, recency_rank=ranks.get(did))
    return out


def _annotate_summary_hits_recency(hits: list[DocSummaryHit]) -> list[DocSummaryHit]:
    for h in hits:
        h.effective_date = coerce_effective_date(h.published_date, h.metadata_json)
    ranks = compute_doc_recency_ranks(hits)
    for h in hits:
        h.recency_rank = ranks.get(h.doc_id)
        h.recency_header = format_effective_date_recency_header(
            h.effective_date, recency_rank=h.recency_rank
        )
    return hits


def _annotate_neighbor_hits_recency(hits: list[EntityNeighborHit]) -> list[EntityNeighborHit]:
    for h in hits:
        h.effective_date = coerce_effective_date(h.published_date)
    ranks = compute_doc_recency_ranks(hits)
    for h in hits:
        h.recency_rank = ranks.get(h.doc_id)
        h.recency_header = format_effective_date_recency_header(
            h.effective_date, recency_rank=h.recency_rank
        )
    return hits


def _format_acl_gin_where(scopes: Sequence[str], *, alias: str) -> tuple[str, list[Any]]:
    if not scopes:
        return ("", [])
    prefix = f"{alias}." if alias else ""
    return (f"AND {prefix}acl_allow_principals && %s::text[]", [list(scopes)])


def _format_halfvec_literal(vec: Sequence[float]) -> tuple[str, int]:
    checked = validate_non_zero_embedding(vec)
    dim = len(checked)
    if dim < 128 or dim > 4096:
        raise ValueError(f"Embedding dimension must be in [128, 4096], got {dim}")
    lit = "[" + ",".join(f"{v:.6f}" for v in checked) + "]"
    return lit, dim


def _parse_json_value(raw: Any, fallback: Any) -> Any:
    if raw is None:
        return fallback
    if isinstance(raw, str):
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            return fallback
    return raw


def _row_to_summary_hit(row: tuple[object, ...]) -> DocSummaryHit:
    toc_raw = _parse_json_value(row[8], [])
    meta_raw = _parse_json_value(row[9], {})
    pub_raw = row[6]
    pub_dt = pub_raw if isinstance(pub_raw, datetime) else None
    sim_val = float(str(row[12])) if len(row) > 12 and row[12] is not None else 0.0
    return DocSummaryHit(
        id=UUID(str(row[0])),
        tenant_id=UUID(str(row[1])),
        domain_id=str(row[2]),
        doc_id=str(row[3]),
        source_type=str(row[4] or "enterprise_doc"),
        doc_title=str(row[5] or ""),
        published_date=pub_dt,
        summary_text=str(row[7] or ""),
        toc_json=list(toc_raw) if isinstance(toc_raw, list) else [],
        metadata_json=dict(meta_raw) if isinstance(meta_raw, dict) else {},
        embedding_space_id=str(row[10] or ""),
        acl_allow_principals=[str(s) for s in (row[11] or ()) if str(s)]
        if isinstance(row[11], Sequence) and not isinstance(row[11], (str, bytes))
        else [],
        similarity=max(0.0, min(1.0, sim_val)),
    )


def extract_toc_ordinal_windows(
    toc_json: Any,
    section_query: str | None,
    *,
    radius: int = 1,
    max_windows: int = 6,
) -> list[tuple[int, int]]:
    """Matches section_query against doc_summaries.toc_json and merges ordinal ranges."""
    if (
        not section_query
        or not isinstance(toc_json, Sequence)
        or isinstance(toc_json, (str, bytes))
    ):
        return []
    clean_sq = " ".join(_clean_probe_text(section_query).split()).lower()
    if not clean_sq:
        return []
    sq_tokens = [t.lower() for t in _WORD_TOK_RE.findall(clean_sq) if len(t) >= 2]
    if not sq_tokens:
        return []

    raw_ranges: list[tuple[int, int]] = []
    for entry in toc_json:
        if not isinstance(entry, Mapping):
            continue
        heading = str(
            entry.get("section_heading")
            or entry.get("heading")
            or entry.get("title")
            or entry.get("section")
            or entry.get("name")
            or ""
        ).lower()
        if not heading:
            continue
        matched = clean_sq in heading or all(tok in heading for tok in sq_tokens)
        if not matched and len(sq_tokens) >= 2:
            matched = sum(1 for tok in sq_tokens if tok in heading) >= (len(sq_tokens) // 2 + 1)
        if not matched:
            continue
        start_val = (
            entry.get("chunk_ordinal_start")
            if entry.get("chunk_ordinal_start") is not None
            else entry.get("start_ordinal")
            if entry.get("start_ordinal") is not None
            else entry.get("chunk_ordinal")
            if entry.get("chunk_ordinal") is not None
            else entry.get("ordinal")
            if entry.get("ordinal") is not None
            else entry.get("start")
        )
        if start_val is None:
            continue
        try:
            s_ord = max(0, int(start_val))
        except (TypeError, ValueError):
            continue
        end_val = (
            entry.get("chunk_ordinal_end")
            if entry.get("chunk_ordinal_end") is not None
            else entry.get("end_ordinal")
            if entry.get("end_ordinal") is not None
            else entry.get("end")
        )
        try:
            e_ord = max(s_ord, int(end_val)) if end_val is not None else s_ord
        except (TypeError, ValueError):
            e_ord = s_ord
        raw_ranges.append((max(0, s_ord - radius), e_ord + radius))

    if not raw_ranges:
        return []
    raw_ranges.sort()
    merged: list[tuple[int, int]] = [raw_ranges[0]]
    for s_ord, e_ord in raw_ranges[1:]:
        p_s, p_e = merged[-1]
        if s_ord <= p_e + 1:
            merged[-1] = (p_s, max(p_e, e_ord))
        else:
            merged.append((s_ord, e_ord))
    return merged[:max_windows]


class _PgDocGraphToolsMixin:
    """Mixin adding FORCE RLS doc_summaries, doc_entities, and doc_edges query tools."""

    def upsert_doc_summary(
        self,
        conn: Connection[tuple[object, ...]],
        *,
        tenant_id: UUID,
        domain_id: str,
        doc_id: str,
        source_type: str = "enterprise_doc",
        doc_title: str | None = None,
        published_date: datetime | date | None = None,
        summary_text: str,
        toc_json: Sequence[Mapping[str, Any]] | None = None,
        metadata_json: Mapping[str, Any] | None = None,
        embedding_space_id: str = "embeddinggemma-2-768",
        embedding: Sequence[float] | None = None,
        acl_allow_principals: Sequence[str],
    ) -> UUID:
        """Upserts a doc_summaries row under FORCE RLS."""
        scopes = [str(s).strip() for s in acl_allow_principals if str(s).strip()]
        if not scopes:
            raise ValueError("acl_allow_principals must be non-empty")
        hv_lit: str | None = None
        if embedding is not None:
            hv_lit, _dim = _format_halfvec_literal(embedding)
        pub_dt: datetime | None
        if isinstance(published_date, datetime):
            pub_dt = published_date
        elif isinstance(published_date, date):
            pub_dt = datetime(
                published_date.year, published_date.month, published_date.day, tzinfo=UTC
            )
        else:
            pub_dt = None

        row = conn.execute(
            """
            INSERT INTO doc_summaries (
                tenant_id, domain_id, doc_id, source_type, doc_title,
                published_date, summary_text, toc_json, metadata_json,
                embedding_space_id, embedding_halfvec, acl_allow_principals
            )
            VALUES (
                %s, %s, %s, %s, %s,
                %s, %s, %s::jsonb, %s::jsonb,
                %s, %s::halfvec, %s
            )
            ON CONFLICT (tenant_id, domain_id, doc_id, embedding_space_id) DO UPDATE SET
                source_type = EXCLUDED.source_type,
                doc_title = EXCLUDED.doc_title,
                published_date = EXCLUDED.published_date,
                summary_text = EXCLUDED.summary_text,
                toc_json = EXCLUDED.toc_json,
                metadata_json = EXCLUDED.metadata_json,
                embedding_halfvec = COALESCE(
                    EXCLUDED.embedding_halfvec, doc_summaries.embedding_halfvec
                ),
                acl_allow_principals = EXCLUDED.acl_allow_principals
            RETURNING id;
            """,
            (
                tenant_id,
                domain_id,
                doc_id,
                source_type,
                doc_title,
                pub_dt,
                summary_text,
                json.dumps(list(toc_json or ())),
                json.dumps(dict(metadata_json or {})),
                embedding_space_id,
                hv_lit,
                scopes,
            ),
        ).fetchone()
        if row is None:
            raise RuntimeError(f"Failed to upsert doc_summary for {doc_id!r}")
        return UUID(str(row[0]))

    def upsert_doc_entities(
        self,
        conn: Connection[tuple[object, ...]],
        *,
        tenant_id: UUID,
        domain_id: str,
        entities: Sequence[Mapping[str, Any]],
    ) -> int:
        """Bulk-upserts doc_entities rows under FORCE RLS."""
        if not entities:
            return 0
        params: list[tuple[Any, ...]] = []
        for ent in entities:
            scopes = [
                str(s).strip() for s in (ent.get("acl_allow_principals") or ()) if str(s).strip()
            ]
            if not scopes:
                raise ValueError("doc_entities.acl_allow_principals must be non-empty")
            params.append(
                (
                    tenant_id,
                    domain_id,
                    str(ent["doc_id"]),
                    str(ent["entity_norm"]).strip().lower(),
                    str(ent.get("entity_kind") or "entity").strip(),
                    max(1, int(ent.get("mention_count", 1))),
                    scopes,
                )
            )
        with conn.cursor() as cur:
            cur.executemany(
                """
                INSERT INTO doc_entities (
                    tenant_id, domain_id, doc_id, entity_norm,
                    entity_kind, mention_count, acl_allow_principals
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (tenant_id, domain_id, doc_id, entity_norm) DO UPDATE SET
                    entity_kind = EXCLUDED.entity_kind,
                    mention_count = EXCLUDED.mention_count,
                    acl_allow_principals = EXCLUDED.acl_allow_principals;
                """,
                params,
            )
            return max(cur.rowcount or 0, 0)

    def upsert_doc_edges(
        self,
        conn: Connection[tuple[object, ...]],
        *,
        tenant_id: UUID,
        domain_id: str,
        edges: Sequence[Mapping[str, Any]],
    ) -> int:
        """Bulk-upserts doc_edges rows under FORCE RLS."""
        if not edges:
            return 0
        params: list[tuple[Any, ...]] = []
        for edge in edges:
            scopes = [
                str(s).strip() for s in (edge.get("acl_allow_principals") or ()) if str(s).strip()
            ]
            if not scopes:
                raise ValueError("doc_edges.acl_allow_principals must be non-empty")
            params.append(
                (
                    tenant_id,
                    domain_id,
                    str(edge["src_doc_id"]),
                    str(edge["dst_doc_id"]),
                    str(edge["edge_kind"]).strip(),
                    float(edge.get("weight", 1.0)),
                    scopes,
                )
            )
        with conn.cursor() as cur:
            cur.executemany(
                """
                INSERT INTO doc_edges (
                    tenant_id, domain_id, src_doc_id, dst_doc_id,
                    edge_kind, weight, acl_allow_principals
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (tenant_id, domain_id, src_doc_id, dst_doc_id, edge_kind) DO UPDATE SET
                    weight = EXCLUDED.weight,
                    acl_allow_principals = EXCLUDED.acl_allow_principals;
                """,
                params,
            )
            return max(cur.rowcount or 0, 0)

    def search_docs_by_summary_vec(
        self,
        conn: Connection[tuple[object, ...]],
        domain_id: str,
        query_embedding: Sequence[float],
        *,
        embedding_space_id: str | None = None,
        source_types: Sequence[str] | None = None,
        published_after: date | None = None,
        published_before: date | None = None,
        top_k: int = 12,
        fts_query: str | None = None,
    ) -> list[DocSummaryHit]:
        """HNSW-indexed cosine search over visible doc_summaries under FORCE RLS."""
        hv_lit, q_dim = _format_halfvec_literal(query_embedding)
        limit_k = max(1, min(int(top_k), 60))
        scopes = _read_principal_scopes(conn)
        acl_sql, acl_params = _format_acl_gin_where(scopes, alias="ds")
        meta_sql, meta_params = _build_metadata_where(
            alias="ds",
            source_types=source_types,
            published_after=published_after,
            published_before=published_before,
        )
        extra_sql = ""
        extra_params: list[Any] = []
        if embedding_space_id and str(embedding_space_id).strip():
            extra_sql += " AND ds.embedding_space_id = %s"
            extra_params.append(str(embedding_space_id).strip())
        clean_fts = " ".join(_clean_probe_text(fts_query).split())
        if clean_fts:
            extra_sql += " AND ds.summary_fts @@ plainto_tsquery('english', %s)"
            extra_params.append(clean_fts)

        sql = f"""
            SELECT ds.id, ds.tenant_id, ds.domain_id, ds.doc_id, ds.source_type,
                   ds.doc_title, ds.published_date, ds.summary_text, ds.toc_json,
                   ds.metadata_json, ds.embedding_space_id, ds.acl_allow_principals,
                   1.0 - (ds.embedding_halfvec::halfvec({q_dim}) <=> %s::halfvec({q_dim}))
                       AS similarity
            FROM doc_summaries ds
            WHERE ds.domain_id = %s
              AND ds.embedding_halfvec IS NOT NULL
              AND vector_dims(ds.embedding_halfvec) = {q_dim}
              {acl_sql}
              {meta_sql}
              {extra_sql}
            ORDER BY (ds.embedding_halfvec::halfvec({q_dim}) <=> %s::halfvec({q_dim})) ASC,
                     ds.published_date DESC NULLS LAST,
                     ds.doc_id ASC
            LIMIT %s;
        """
        rows = conn.execute(
            sql,
            (
                hv_lit,
                domain_id,
                *acl_params,
                *meta_params,
                *extra_params,
                hv_lit,
                limit_k,
            ),
        ).fetchall()
        hits = [_row_to_summary_hit(r) for r in rows]
        return _annotate_summary_hits_recency(hits)

    def list_doc_summaries_by_metadata(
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
    ) -> list[DocSummaryHit]:
        """Lists visible doc_summaries rows matching metadata and summary_fts under FORCE RLS."""
        limit_k = max(1, min(int(limit), 80))
        scopes = _read_principal_scopes(conn)
        acl_sql, acl_params = _format_acl_gin_where(scopes, alias="ds")
        meta_sql, meta_params = _build_metadata_where(
            alias="ds",
            source_types=source_types,
            published_after=published_after,
            published_before=published_before,
        )
        clean_title = " ".join(_clean_probe_text(title_query).split())
        tok_str = " ".join(
            tok.lower()
            for raw in (query_tokens or ())
            for tok in _WORD_TOK_RE.findall(_clean_probe_text(raw))
            if len(tok) >= 2
        )
        fts_seed = clean_title or tok_str
        if fts_seed:
            rank_expr = "ts_rank_cd(ds.summary_fts, plainto_tsquery('english', %s))"
            fts_where = "AND ds.summary_fts @@ plainto_tsquery('english', %s)"
            fts_params: list[Any] = [fts_seed]
            fts_rank_params: list[Any] = [fts_seed]
        else:
            rank_expr = "0.0::float8"
            fts_where = ""
            fts_params = []
            fts_rank_params = []

        title_where = ""
        title_params: list[Any] = []
        if clean_title:
            title_where = "AND COALESCE(ds.doc_title, '') ILIKE %s"
            title_params = [f"%{clean_title}%"]

        sql = f"""
            SELECT DISTINCT ON (ds.doc_id)
                   ds.id, ds.tenant_id, ds.domain_id, ds.doc_id, ds.source_type,
                   ds.doc_title, ds.published_date, ds.summary_text, ds.toc_json,
                   ds.metadata_json, ds.embedding_space_id, ds.acl_allow_principals,
                   {rank_expr} AS similarity
            FROM doc_summaries ds
            WHERE ds.domain_id = %s
              {acl_sql}
              {meta_sql}
              {fts_where}
              {title_where}
            ORDER BY ds.doc_id ASC, ds.published_date DESC NULLS LAST, ds.created_at DESC
        """
        wrapped_sql = f"""
            WITH dedup AS ({sql})
            SELECT *
            FROM dedup
            ORDER BY similarity DESC, published_date DESC NULLS LAST, doc_id ASC
            LIMIT %s;
        """
        rows = conn.execute(
            wrapped_sql,
            (
                *fts_rank_params,
                domain_id,
                *acl_params,
                *meta_params,
                *fts_params,
                *title_params,
                limit_k,
            ),
        ).fetchall()
        hits = [_row_to_summary_hit(r) for r in rows]
        return _annotate_summary_hits_recency(hits)

    def expand_entity_neighbors(
        self,
        conn: Connection[tuple[object, ...]],
        domain_id: str,
        seed_doc_ids: Sequence[str],
        *,
        entity_norms: Sequence[str] | None = None,
        edge_kinds: Sequence[str] | None = None,
        top_k: int = 12,
        include_stale: bool = False,
    ) -> list[EntityNeighborHit]:
        """Expands doc_edges and shared doc_entities, always re-joining docs under FORCE RLS."""
        clean_seeds = [s for s in dict.fromkeys(str(d or "").strip() for d in seed_doc_ids) if s][
            :50
        ]
        clean_ents = [
            e
            for e in dict.fromkeys(str(x or "").strip().lower() for x in (entity_norms or ()))
            if e
        ][:30]
        if not clean_seeds and not clean_ents:
            return []
        limit_k = max(1, min(int(top_k), 60))
        cand_cap = max(48, limit_k * 4)
        tenant_sql = "current_setting('app.tenant_id', true)::uuid"
        scopes = _read_principal_scopes(conn)
        edge_acl, edge_acl_p = _format_acl_gin_where(scopes, alias="de")
        ent_acl, ent_acl_p = _format_acl_gin_where(scopes, alias="ent")
        ent2_acl, ent2_acl_p = _format_acl_gin_where(scopes, alias="e2")
        sum_acl, sum_acl_p = _format_acl_gin_where(scopes, alias="ds")
        chk_acl, chk_acl_p = _format_scope_gin_where(scopes, alias="dc")
        chk_stale = _build_stale_where(alias="dc", include_stale=include_stale)

        clean_kinds = [
            k for k in dict.fromkeys(str(x or "").strip() for x in (edge_kinds or ())) if k
        ][:20]
        kind_sql = "AND de.edge_kind = ANY(%s::text[])" if clean_kinds else ""
        kind_params: list[Any] = [clean_kinds] if clean_kinds else []

        ctes: list[str] = []
        cte_params: list[Any] = []
        union_parts: list[str] = []
        union_params: list[Any] = []

        if clean_seeds:
            ctes.append(
                f"""
                _edge_cands AS (
                    SELECT
                        de.dst_doc_id AS neighbor_doc_id,
                        de.src_doc_id AS source_doc_id,
                        de.edge_kind AS edge_kind,
                        de.weight::float8 AS weight,
                        NULL::text AS shared_entity
                    FROM doc_edges de
                    WHERE de.tenant_id = {tenant_sql}
                      AND de.domain_id = %s
                      {edge_acl}
                      {kind_sql}
                      AND de.src_doc_id = ANY(%s::text[])
                      AND NOT (de.dst_doc_id = ANY(%s::text[]))
                    UNION ALL
                    SELECT
                        de.src_doc_id AS neighbor_doc_id,
                        de.dst_doc_id AS source_doc_id,
                        de.edge_kind AS edge_kind,
                        de.weight::float8 AS weight,
                        NULL::text AS shared_entity
                    FROM doc_edges de
                    WHERE de.tenant_id = {tenant_sql}
                      AND de.domain_id = %s
                      {edge_acl}
                      {kind_sql}
                      AND de.dst_doc_id = ANY(%s::text[])
                      AND NOT (de.src_doc_id = ANY(%s::text[]))
                )
                """
            )
            cte_params.extend(
                [
                    domain_id,
                    *edge_acl_p,
                    *kind_params,
                    clean_seeds,
                    clean_seeds,
                    domain_id,
                    *edge_acl_p,
                    *kind_params,
                    clean_seeds,
                    clean_seeds,
                ]
            )
            union_parts.append(
                "SELECT neighbor_doc_id, source_doc_id, edge_kind, weight, shared_entity "
                "FROM _edge_cands"
            )

        if clean_ents or clean_seeds:
            if clean_ents:
                seed_ent_sql = f"""
                    SELECT DISTINCT ent.entity_norm, %s::text AS source_doc_id
                    FROM doc_entities ent
                    WHERE ent.tenant_id = {tenant_sql}
                      AND ent.domain_id = %s
                      {ent_acl}
                      AND ent.entity_norm = ANY(%s::text[])
                    LIMIT 24
                """
                seed_ent_params: list[Any] = [
                    clean_seeds[0] if clean_seeds else "",
                    domain_id,
                    *ent_acl_p,
                    clean_ents,
                ]
                df_filter_sql = ""
            else:
                seed_ent_sql = f"""
                    SELECT
                        ent.entity_norm,
                        (ARRAY_AGG(ent.doc_id ORDER BY ent.mention_count DESC, ent.doc_id ASC))[1]
                            AS source_doc_id,
                        MIN(
                            CASE ent.entity_kind
                                WHEN 'ticket_or_pr' THEN 1
                                WHEN 'doc_ref' THEN 2
                                WHEN 'service_slug' THEN 3
                                WHEN 'email' THEN 4
                                ELSE 5
                            END
                        ) AS kind_prio,
                        MAX(ent.mention_count) AS max_mc
                    FROM doc_entities ent
                    WHERE ent.tenant_id = {tenant_sql}
                      AND ent.domain_id = %s
                      {ent_acl}
                      AND ent.doc_id = ANY(%s::text[])
                    GROUP BY ent.entity_norm
                    ORDER BY kind_prio ASC, max_mc DESC, ent.entity_norm ASC
                    LIMIT 24
                """
                seed_ent_params = [domain_id, *ent_acl_p, clean_seeds]
                df_filter_sql = "WHERE ent_df <= 120"

            excl_sql = "AND NOT (e2.doc_id = ANY(%s::text[]))" if clean_seeds else ""
            excl_p: list[Any] = [clean_seeds] if clean_seeds else []
            ctes.append(
                f"""
                _seed_entities AS ({seed_ent_sql}),
                _entity_lat AS (
                    SELECT
                        lat.doc_id AS neighbor_doc_id,
                        se.source_doc_id AS source_doc_id,
                        lat.mention_count,
                        lat.entity_norm AS shared_entity,
                        COUNT(*) OVER (PARTITION BY se.entity_norm) AS ent_df
                    FROM _seed_entities se
                    CROSS JOIN LATERAL (
                        SELECT e2.doc_id, e2.mention_count, e2.entity_norm
                        FROM doc_entities e2
                        WHERE e2.tenant_id = {tenant_sql}
                          AND e2.domain_id = %s
                          AND e2.entity_norm = se.entity_norm
                          {ent2_acl}
                          {excl_sql}
                        LIMIT 121
                    ) lat
                ),
                _entity_cands AS (
                    SELECT
                        neighbor_doc_id,
                        source_doc_id,
                        'SHARED_ENTITY'::text AS edge_kind,
                        LEAST(5.0, mention_count::float8)
                            * (1.0 / LN(2.0 + ent_df::float8)) AS weight,
                        shared_entity
                    FROM _entity_lat
                    {df_filter_sql}
                )
                """
            )
            cte_params.extend([*seed_ent_params, domain_id, *ent2_acl_p, *excl_p])
            union_parts.append(
                "SELECT neighbor_doc_id, source_doc_id, edge_kind, weight, shared_entity "
                "FROM _entity_cands"
            )

        # Mandatory RLS re-join against doc_chunks (and/or doc_summaries) so edges never leak
        # an ACL-denied or cross-tenant document.
        sql = f"""
            WITH {", ".join(ctes)},
            _raw_neighbors AS (
                {" UNION ALL ".join(union_parts)}
            ),
            _agg_neighbors AS (
                SELECT
                    rn.neighbor_doc_id AS doc_id,
                    (ARRAY_AGG(rn.source_doc_id ORDER BY rn.weight DESC, rn.source_doc_id ASC))[1]
                        AS source_doc_id,
                    (ARRAY_AGG(rn.edge_kind ORDER BY rn.weight DESC, rn.edge_kind ASC))[1]
                        AS edge_kind,
                    SUM(rn.weight) AS total_weight,
                    ARRAY_REMOVE(ARRAY_AGG(DISTINCT rn.shared_entity), NULL) AS shared_entities
                FROM _raw_neighbors rn
                GROUP BY rn.neighbor_doc_id
                ORDER BY total_weight DESC, rn.neighbor_doc_id ASC
                LIMIT %s
            ),
            _visible_chunks_meta AS (
                SELECT DISTINCT ON (dc.doc_id)
                       dc.doc_id,
                       dc.doc_title,
                       dc.source_type,
                       dc.published_date::timestamptz AS published_date
                FROM doc_chunks dc
                JOIN _agg_neighbors an ON an.doc_id = dc.doc_id
                WHERE dc.tenant_id = {tenant_sql}
                  AND dc.domain_id = %s
                  {chk_stale}
                  {chk_acl}
                ORDER BY dc.doc_id ASC, dc.chunk_ordinal ASC, dc.chunk_id ASC
            ),
            _visible_summaries_meta AS (
                SELECT DISTINCT ON (ds.doc_id)
                       ds.doc_id,
                       ds.doc_title,
                       ds.source_type,
                       ds.published_date,
                       ds.summary_text
                FROM doc_summaries ds
                JOIN _agg_neighbors an ON an.doc_id = ds.doc_id
                WHERE ds.tenant_id = {tenant_sql}
                  AND ds.domain_id = %s
                  {sum_acl}
                ORDER BY ds.doc_id ASC, ds.published_date DESC NULLS LAST, ds.created_at DESC
            ),
            _domain_has_chunks AS (
                SELECT EXISTS (
                    SELECT 1 FROM doc_chunks dc_any
                    WHERE dc_any.tenant_id = {tenant_sql}
                      AND dc_any.domain_id = %s
                      {"" if include_stale else "AND NOT dc_any.is_stale"}
                ) AS has_chunks
            )
            SELECT
                an.doc_id,
                an.source_doc_id,
                an.edge_kind,
                an.total_weight,
                an.shared_entities,
                COALESCE(vs.doc_title, vc.doc_title, '') AS doc_title,
                COALESCE(vs.source_type, vc.source_type, 'enterprise_doc') AS source_type,
                COALESCE(vs.published_date, vc.published_date) AS published_date,
                COALESCE(vs.summary_text, '') AS summary_text
            FROM _agg_neighbors an
            CROSS JOIN _domain_has_chunks dhc
            LEFT JOIN _visible_chunks_meta vc ON vc.doc_id = an.doc_id
            LEFT JOIN _visible_summaries_meta vs ON vs.doc_id = an.doc_id
            WHERE (vc.doc_id IS NOT NULL)
               OR (NOT dhc.has_chunks AND vs.doc_id IS NOT NULL)
            ORDER BY an.total_weight DESC, published_date DESC NULLS LAST, an.doc_id ASC
            LIMIT %s;
        """
        rows = conn.execute(
            sql,
            (
                *cte_params,
                *union_params,
                cand_cap,
                domain_id,
                *chk_acl_p,
                domain_id,
                *sum_acl_p,
                domain_id,
                limit_k,
            ),
        ).fetchall()
        hits = [
            EntityNeighborHit(
                doc_id=str(r[0]),
                source_doc_id=str(r[1] or ""),
                edge_kind=str(r[2] or ""),
                weight=float(str(r[3] or 0.0)),
                shared_entities=tuple(sorted(str(x) for x in (r[4] or ()) if str(x).strip()))
                if isinstance(r[4], Sequence) and not isinstance(r[4], (str, bytes))
                else (),
                doc_title=str(r[5] or ""),
                source_type=str(r[6] or "enterprise_doc"),
                published_date=r[7] if isinstance(r[7], datetime) else None,
                summary_text=str(r[8] or ""),
            )
            for r in rows
        ]
        return _annotate_neighbor_hits_recency(hits)


__all__ = [
    "DocSummaryHit",
    "EntityNeighborHit",
    "_PgDocGraphToolsMixin",
    "build_doc_recency_metadata_map",
    "coerce_effective_date",
    "compute_doc_recency_ranks",
    "extract_toc_ordinal_windows",
    "format_effective_date_recency_header",
]
