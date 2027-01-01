"""Shared whole-document MCP helpers keeping code_repo_mcp.py and common.py <= 1,200 LOC."""

from __future__ import annotations

import contextlib
import logging
from typing import Any
from uuid import NAMESPACE_URL, UUID, uuid5

from context_scout.ast_engine.deterministic_slicer import (
    DeterministicSlicer,
    QuoteVerificationError,
)
from context_scout.config import ScoutSettings
from context_scout.db.schema import DocChunkRecord
from context_scout.db.session import RLSConnectionManager
from context_scout.schemas.contracts import DocCitationSpan, PrincipalContext

logger = logging.getLogger(__name__)


def escape_sql_like(value: str) -> str:
    """Escapes SQL LIKE/ILIKE wildcards (\\, %, _) for ESCAPE '\\' queries."""
    return value.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def has_active_doc_chunks(
    repo: Any,
    principal: PrincipalContext,
    domain_id: str,
) -> bool:
    """Checks if `doc_chunks` has >=1 active row under RLS without triggering embeddings."""
    conn_mgr = getattr(repo, "connection_manager", None)
    if conn_mgr is None:
        return True
    if hasattr(repo, "count_visible_doc_chunks"):
        try:
            active_cnt, _ = repo.count_visible_doc_chunks(principal, domain_id, max_scan_rows=1)
            return int(active_cnt) > 0
        except Exception as exc:
            logger.debug("count_visible_doc_chunks check skipped (%s): %s", type(exc).__name__, exc)
    try:
        with conn_mgr.scoped_transaction(principal, enable_hnsw_iterative_scan=False) as conn:
            row = conn.execute(
                "SELECT 1 FROM doc_chunks WHERE domain_id = %s AND NOT is_stale LIMIT 1;",
                (domain_id,),
            ).fetchone()
        return row is not None
    except Exception as exc:
        logger.debug("has_active_doc_chunks check skipped (%s): %s", type(exc).__name__, exc)
        return True


def verify_whole_doc_citation(
    conn_mgr: RLSConnectionManager,
    principal: PrincipalContext,
    domain_id: str,
    doc_id: str,
    verbatim_quote: str,
    slicer: DeterministicSlicer,
) -> dict[str, Any] | None:
    """Verifies a quote against caller-visible `whole_documents` using VAL-02 NFKC >= 0.98."""
    with conn_mgr.scoped_transaction(principal, enable_hnsw_iterative_scan=False) as conn:
        row = conn.execute(
            "SELECT doc_id, doc_title, source_type, content "
            "FROM whole_documents "
            "WHERE tenant_id = %s AND domain_id = %s AND doc_id = %s "
            "LIMIT 1;",
            (principal.tenant_id, domain_id, doc_id),
        ).fetchone()
    if row is None:
        return None
    found_id = str(row[0])
    title = str(row[1] or found_id)
    content = str(row[3] or "")
    if not verbatim_quote or not verbatim_quote.strip():
        return {
            "domain_id": domain_id,
            "chunk_id": found_id,
            "doc_id": found_id,
            "doc_title": title,
            "verified": False,
            "is_valid": False,
            "matched_source_segment": "",
            "token_overlap_ratio": 0.0,
            "retrieval_engine": "whole_doc_hybrid",
            "reason": "Verbatim quote cannot be empty.",
        }
    cit = DocCitationSpan(
        chunk_id=found_id,
        doc_id=found_id,
        doc_title=title,
        source_uri=f"doc://{domain_id}/{found_id}",
        section_heading="full_document",
        verbatim_quote=verbatim_quote,
    )
    try:
        verif = slicer.verify_doc_citation(cit, content)
    except QuoteVerificationError as exc:
        return {
            "domain_id": domain_id,
            "chunk_id": found_id,
            "doc_id": found_id,
            "doc_title": title,
            "verified": False,
            "is_valid": False,
            "matched_source_segment": "",
            "token_overlap_ratio": 0.0,
            "retrieval_engine": "whole_doc_hybrid",
            "reason": str(exc),
        }
    return {
        "domain_id": domain_id,
        "chunk_id": found_id,
        "doc_id": found_id,
        "doc_title": title,
        "verified": verif.is_valid,
        "is_valid": verif.is_valid,
        "matched_source_segment": verif.matched_source_segment,
        "token_overlap_ratio": verif.token_overlap_ratio,
        "retrieval_engine": "whole_doc_hybrid",
    }


def search_whole_doc_github_issues(
    conn: Any,
    principal: PrincipalContext,
    target_domain_id: str,
    query: str,
    clean_state: str | None,
    limit: int,
    seen_doc_ids: set[str],
) -> list[dict[str, Any]]:
    """Searches `gh-issue:*` rows in `whole_documents` under caller's FORCE RLS transaction."""
    if limit <= 0:
        return []
    wildcard = f"%{escape_sql_like(query)}%"
    state_clauses = ""
    state_params: list[object] = []
    if clean_state is not None:
        esc_state = escape_sql_like(clean_state)
        state_clauses = (
            " AND NOT EXISTS ("
            "   SELECT 1 FROM doc_chunks dc "
            "   WHERE dc.tenant_id = whole_documents.tenant_id "
            "     AND dc.domain_id = whole_documents.domain_id "
            "     AND dc.doc_id = whole_documents.doc_id "
            "     AND NOT dc.is_stale"
            " ) "
            " AND ("
            "   content ILIKE %s ESCAPE '\\' "
            "   OR content ILIKE %s ESCAPE '\\' "
            "   OR COALESCE(doc_title, '') ILIKE %s ESCAPE '\\'"
            " )"
        )
        state_params.extend([f"%state: {esc_state}%", f"%status: {esc_state}%", f"%[{esc_state}]%"])

    ts_vec = "COALESCE(body_fts, to_tsvector('english', COALESCE(doc_title, '') || ' ' || content))"
    sql = f"""
        SELECT doc_id, COALESCE(doc_title, doc_id), source_type, content,
               ts_rank_cd({ts_vec}, plainto_tsquery('english', %s)) AS fts_score,
               similarity(content, %s) AS trgm_score
        FROM whole_documents
        WHERE tenant_id = %s
          AND domain_id = %s
          AND doc_id LIKE 'gh-issue:%%'
          {state_clauses}
          AND (
              {ts_vec} @@ plainto_tsquery('english', %s)
              OR content %% %s
              OR COALESCE(doc_title, '') ILIKE %s ESCAPE '\\'
              OR content ILIKE %s ESCAPE '\\'
          )
        ORDER BY (COALESCE(doc_title, '') ILIKE %s ESCAPE '\\') DESC,
                 fts_score DESC, trgm_score DESC
        LIMIT %s;
    """
    params: tuple[object, ...] = (
        query,
        query,
        principal.tenant_id,
        target_domain_id,
        *state_params,
        query,
        query,
        wildcard,
        wildcard,
        wildcard,
        limit + len(seen_doc_ids),
    )
    rows = conn.execute(sql, params).fetchall()
    out: list[dict[str, Any]] = []
    for r in rows:
        did = str(r[0])
        if did in seen_doc_ids:
            continue
        seen_doc_ids.add(did)
        out.append(
            {
                "doc_id": did,
                "title": str(r[1] or did),
                "source_uri": f"doc://{target_domain_id}/{did}",
                "section_heading": "full_document",
                "state": clean_state or "unknown",
                "labels": [],
                "excerpt": str(r[3] or "")[:400],
                "retrieval_engine": "whole_doc_hybrid",
            }
        )
        if len(out) >= limit:
            break
    return out


def build_whole_doc_chunks_for_pack(
    conn_mgr: RLSConnectionManager,
    graph_adapter: Any,
    settings: ScoutSettings,
    principal: PrincipalContext,
    domain_id: str,
    query: str,
    *,
    top_k: int = 10,
) -> list[DocChunkRecord] | None:
    """Retrieves FORCE-RLS `whole_documents` (merged with `doc_chunks` if present) for packs."""
    from context_scout.whole_doc.live_service import LiveWholeDocService, has_whole_docs

    if not has_whole_docs(conn_mgr, principal, domain_id):
        return None

    svc = LiveWholeDocService(conn_mgr, settings=settings, domains_dir=settings.domains_dir)
    wd_resp = svc.retrieve(query, principal=principal, domain_id=domain_id, top_k=top_k)
    hydrated_docs = list(wd_resp.hydrated.documents)
    if not hydrated_docs:
        return None

    scopes_by_doc: dict[str, list[str]] = {}
    doc_ids = [d.doc_id for d in hydrated_docs]
    with conn_mgr.scoped_transaction(principal, enable_hnsw_iterative_scan=False) as conn:
        rows = conn.execute(
            "SELECT doc_id, allowed_scopes FROM whole_documents "
            "WHERE tenant_id = %s AND domain_id = %s AND doc_id = ANY(%s::text[]);",
            (principal.tenant_id, domain_id, doc_ids),
        ).fetchall()
    for did_raw, scopes_raw in rows:
        scopes_list = (
            [str(s).strip() for s in scopes_raw if str(s).strip()]
            if isinstance(scopes_raw, (list, tuple))
            else []
        )
        if scopes_list:
            scopes_by_doc[str(did_raw)] = scopes_list

    combined: list[DocChunkRecord] = []
    seen_doc_ids: set[str] = set()
    if has_active_doc_chunks(graph_adapter, principal, domain_id):
        existing = graph_adapter.search_visible_doc_chunks(principal, domain_id, query, limit=15)
        for chk in existing:
            if not getattr(chk, "is_stale", False):
                combined.append(chk)
                seen_doc_ids.add(chk.doc_id)

    for d in hydrated_docs:
        if d.doc_id in seen_doc_ids:
            continue
        doc_scopes = scopes_by_doc.get(d.doc_id)
        if not doc_scopes:
            continue
        linked = wd_resp.linked_chunks.get(d.doc_id)
        cid = uuid5(NAMESPACE_URL, f"{principal.tenant_id}:{domain_id}:{d.doc_id}")
        if linked:
            with contextlib.suppress(ValueError):
                cid = UUID(str(linked[0]))
        combined.append(
            DocChunkRecord(
                chunk_id=cid,
                tenant_id=principal.tenant_id,
                domain_id=domain_id,
                doc_id=d.doc_id,
                doc_title=d.title or d.doc_id,
                source_uri=linked[1] if linked else f"doc://{domain_id}/{d.doc_id}",
                market_scope=None,
                published_date=None,
                authority_weight=1.0,
                section_heading=linked[2] if linked else "full_document",
                contextual_header=f"Document '{d.title or d.doc_id}' ({d.source_type or 'doc'})",
                verbatim_content=d.content,
                metadata_json={"retrieval_engine": "whole_doc_hybrid"},
                allowed_scopes=doc_scopes,
                embedding=[],
                source_type=d.source_type or "enterprise_doc",
                chunk_ordinal=0,
            )
        )
        seen_doc_ids.add(d.doc_id)

    return combined or None


__all__ = [
    "build_whole_doc_chunks_for_pack",
    "escape_sql_like",
    "has_active_doc_chunks",
    "search_whole_doc_github_issues",
    "verify_whole_doc_citation",
]
