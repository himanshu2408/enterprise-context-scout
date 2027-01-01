"""Domain-Agnostic Document & Knowledge Corpus Enterprise MCP Server (doc_corpus_mcp).

Provides typed read tools for any custom document, research, legal, medical, or
enterprise knowledge corpus onboarded via `context-scout init-domain --kind knowledge|research`,
enforcing out-of-band PrincipalContext authorization (SEC-04), Forced RLS, 3-Way Normalized
RRF retrieval, VAL-02 NFKC verbatim quote verification, and hard caps (<=25 items, <=128 KB).
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import anyio
from mcp.server._otel import OpenTelemetryMiddleware
from mcp.server.mcpserver import Context, MCPServer
from starlette.types import ASGIApp

from context_scout.agents.domain_registry import DomainRegistry
from context_scout.agents.preflight_gate import (
    BoundGraphRepository,
    sync_custom_domain_corpus_if_needed,
)
from context_scout.ast_engine.deterministic_slicer import (
    DeterministicSlicer,
    QuoteVerificationError,
)
from context_scout.config import ScoutSettings, get_storage_backend
from context_scout.db.repositories import InMemoryRLSRepository, PostgresRLSRepository
from context_scout.mcp_servers.common import (
    MAX_PAYLOAD_ITEMS,
    bound_payload_dict,
    create_stateless_mcp_http_app,
)
from context_scout.mcp_servers.whole_doc_helpers import (
    escape_sql_like as _escape_sql_like,
)
from context_scout.mcp_servers.whole_doc_helpers import (
    has_active_doc_chunks,
    verify_whole_doc_citation,
)
from context_scout.schemas.contracts import DocCitationSpan
from context_scout.security.rbac import (
    DomainAuthorizationGate,
    get_current_principal,
    validate_tool_call_arguments,
)

logger = logging.getLogger(__name__)


def create_doc_corpus_mcp_server(
    domains_dir: Path | None = None,
    repo: Any = None,
    settings: ScoutSettings | None = None,
) -> MCPServer:
    """Factory creating the domain-agnostic doc_corpus_mcp MCP Server."""
    st = settings or ScoutSettings()
    resolved_domains_dir = domains_dir or st.domains_dir
    effective_repo = repo
    if effective_repo is None:
        if st.storage_backend == "memory" or get_storage_backend() == "memory":
            effective_repo = InMemoryRLSRepository()
        else:
            from context_scout.db.session import get_query_pool
            from context_scout.mcp_servers.common import PostgresScoutGraphAdapter

            effective_repo = PostgresScoutGraphAdapter(get_query_pool(st), st)
    registry = DomainRegistry(
        resolved_domains_dir,
        connection_manager=getattr(effective_repo, "connection_manager", None),
    )
    registry.load_all(include_pg=False)
    auth_gate = DomainAuthorizationGate(registry)
    is_pg_repo = isinstance(effective_repo, PostgresRLSRepository) or hasattr(
        effective_repo, "connection_manager"
    )
    bound_repo = BoundGraphRepository(effective_repo)
    slicer = DeterministicSlicer()

    server = MCPServer("doc_corpus_mcp", middleware=[OpenTelemetryMiddleware()])

    @server.tool(
        name="search_hybrid_rrf",
        description=(
            "Search any onboarded document/knowledge domain using 3-Way Normalized RRF "
            "(or whole-doc hybrid retrieval when populated) under FORCE RLS enforcement."
        ),
    )
    async def search_hybrid_rrf(
        domain_id: str,
        query: str,
        top_k: int = 5,
        strategy: str = "auto",
        ctx: Context | None = None,
    ) -> dict[str, Any]:
        """Executes hybrid RRF (or whole-doc) search under caller's FORCE RLS."""

        def _sync() -> dict[str, Any]:
            validate_tool_call_arguments(
                {"domain_id": domain_id, "query": query, "top_k": top_k, "strategy": strategy}
            )
            if strategy not in {"auto", "chunk", "whole_doc"}:
                raise ValueError(
                    f"Unsupported search strategy {strategy!r}; "
                    "expected 'auto', 'chunk', or 'whole_doc'"
                )
            principal = get_current_principal()
            auth_gate.authorize_tool_call(domain_id, "doc_corpus_mcp:search_hybrid_rrf", principal)

            clamped_k = min(max(1, top_k), MAX_PAYLOAD_ITEMS)
            conn_mgr = getattr(effective_repo, "connection_manager", None)
            if conn_mgr is not None and strategy in {"auto", "whole_doc"}:
                from context_scout.whole_doc.live_service import (
                    LiveWholeDocService,
                    has_whole_docs,
                )

                if strategy == "whole_doc" or has_whole_docs(conn_mgr, principal, domain_id):
                    whole_doc_svc = LiveWholeDocService(
                        conn_mgr,
                        settings=st,
                        domains_dir=resolved_domains_dir,
                    )
                    whole_doc_resp = whole_doc_svc.retrieve(
                        query,
                        principal=principal,
                        domain_id=domain_id,
                        top_k=clamped_k,
                    )
                    whole_doc_hits = []
                    for d in whole_doc_resp.hydrated.documents[:clamped_k]:
                        linked = whole_doc_resp.linked_chunks.get(d.doc_id)
                        whole_doc_hits.append(
                            {
                                "chunk_id": linked[0] if linked else d.doc_id,
                                "doc_id": d.doc_id,
                                "doc_title": d.title or d.doc_id,
                                "source_uri": linked[1]
                                if linked
                                else f"doc://{domain_id}/{d.doc_id}",
                                "section_heading": linked[2] if linked else "full_document",
                                "verbatim_content": d.content,
                                "source_type": d.source_type,
                                "date_hint": d.date_hint,
                                "merged_row_count": d.merged_row_count,
                                "rank": d.rank,
                                "retrieval_engine": "whole_doc_hybrid",
                            }
                        )
                    return bound_payload_dict(
                        {
                            "domain_id": domain_id,
                            "query": query,
                            "retrieval_engine": "whole_doc_hybrid",
                            "packing_route": whole_doc_resp.hydrated.route,
                            "channels_used": whole_doc_resp.channels_used,
                            "warnings": whole_doc_resp.warnings,
                            "count": len(whole_doc_hits),
                            "hits": whole_doc_hits,
                        }
                    )

            if is_pg_repo:
                sync_custom_domain_corpus_if_needed(domain_id, require_manifest=True)
                if not has_active_doc_chunks(effective_repo, principal, domain_id):
                    return bound_payload_dict(
                        {"domain_id": domain_id, "query": query, "count": 0, "hits": []}
                    )

            if hasattr(bound_repo, "search_hybrid_rrf_doc_chunks"):
                chunks, cal_hits = bound_repo.search_hybrid_rrf_doc_chunks(
                    principal,
                    domain_id,
                    query,
                    top_k=clamped_k,
                )
            else:
                chunks, cal_hits = bound_repo.search_visible_doc_chunks_calibrated(
                    principal,
                    domain_id,
                    query,
                    limit=clamped_k,
                )
            hit_by_id = {str(h.item_id): h for h in cal_hits}
            hits = []
            for c in chunks[:clamped_k]:
                if getattr(c, "is_stale", False):
                    continue
                cal_h = hit_by_id.get(str(c.chunk_id))
                hits.append(
                    {
                        "chunk_id": str(c.chunk_id),
                        "doc_id": c.doc_id,
                        "doc_title": c.doc_title,
                        "source_uri": c.source_uri,
                        "section_heading": c.section_heading,
                        "contextual_header": c.contextual_header,
                        "verbatim_content": c.verbatim_content,
                        "authority_weight": c.authority_weight,
                        "source_type": c.source_type,
                        "metadata_json": c.metadata_json,
                        "rrf_score": cal_h.normalized_rrf_score if cal_h is not None else 0.0,
                        "calibrated_score": cal_h.calibrated_score if cal_h is not None else 0.0,
                        "trigram_rank": cal_h.trigram_rank if cal_h is not None else None,
                        "bm25_rank": cal_h.bm25_rank if cal_h is not None else None,
                        "vector_rank": cal_h.vector_rank if cal_h is not None else None,
                    }
                )
            return bound_payload_dict(
                {
                    "domain_id": domain_id,
                    "query": query,
                    "count": len(hits),
                    "hits": hits,
                }
            )

        return await anyio.to_thread.run_sync(_sync)

    @server.tool(
        name="verify_citation_quote",
        description=(
            "Verify a verbatim quote against a document chunk using VAL-02 NFKC "
            "normalization (>=0.98 token overlap)."
        ),
    )
    async def verify_citation_quote(
        domain_id: str,
        chunk_id: str,
        verbatim_quote: str,
        ctx: Context | None = None,
    ) -> dict[str, Any]:
        """Deterministically verifies that verbatim_quote exists in chunk_id."""

        def _sync() -> dict[str, Any]:
            validate_tool_call_arguments(
                {
                    "domain_id": domain_id,
                    "chunk_id": chunk_id,
                    "verbatim_quote": verbatim_quote,
                }
            )
            principal = get_current_principal()
            auth_gate.authorize_tool_call(
                domain_id, "doc_corpus_mcp:verify_citation_quote", principal
            )
            if is_pg_repo:
                sync_custom_domain_corpus_if_needed(domain_id, require_manifest=True)

            # Check whole_documents FIRST under FORCE RLS (NFKC >= 0.98) so --no-chunks
            # domains never trigger wasted dense embedding queries on empty doc_chunks.
            conn_mgr = getattr(effective_repo, "connection_manager", None)
            if conn_mgr is not None:
                wd_verif = verify_whole_doc_citation(
                    conn_mgr,
                    principal,
                    domain_id,
                    chunk_id,
                    verbatim_quote,
                    slicer,
                )
                if wd_verif is not None:
                    return bound_payload_dict(wd_verif)

            target_chunk = None
            if hasattr(bound_repo, "get_doc_chunks_by_ids"):
                direct = [
                    c
                    for c in bound_repo.get_doc_chunks_by_ids(principal, domain_id, [chunk_id])
                    if not getattr(c, "is_stale", False)
                ]
                if direct:
                    target_chunk = direct[0]
            if target_chunk is None and has_active_doc_chunks(effective_repo, principal, domain_id):
                visible_chunks = [
                    c
                    for c in bound_repo.search_visible_doc_chunks(
                        principal, domain_id, chunk_id, limit=20
                    )
                    if not getattr(c, "is_stale", False)
                ]
                target_chunk = next(
                    (
                        c
                        for c in visible_chunks
                        if str(c.chunk_id) == chunk_id or c.doc_id == chunk_id
                    ),
                    None,
                )
            if target_chunk is None:
                return bound_payload_dict(
                    {
                        "domain_id": domain_id,
                        "chunk_id": chunk_id,
                        "verified": False,
                        "is_valid": False,
                        "overlap_ratio": 0.0,
                        "token_overlap_ratio": 0.0,
                        "reason": f"Chunk '{chunk_id}' not found or not visible to principal.",
                    }
                )

            if not verbatim_quote or not verbatim_quote.strip():
                return bound_payload_dict(
                    {
                        "domain_id": domain_id,
                        "chunk_id": str(target_chunk.chunk_id),
                        "doc_id": target_chunk.doc_id,
                        "doc_title": target_chunk.doc_title,
                        "verified": False,
                        "is_valid": False,
                        "matched_source_segment": "",
                        "token_overlap_ratio": 0.0,
                        "reason": "Verbatim quote cannot be empty.",
                    }
                )

            cit = DocCitationSpan(
                chunk_id=str(target_chunk.chunk_id),
                doc_id=target_chunk.doc_id,
                doc_title=target_chunk.doc_title,
                source_uri=target_chunk.source_uri,
                section_heading=target_chunk.section_heading,
                verbatim_quote=verbatim_quote,
            )
            try:
                verif = slicer.verify_doc_citation(cit, target_chunk.verbatim_content)
            except QuoteVerificationError as exc:
                return bound_payload_dict(
                    {
                        "domain_id": domain_id,
                        "chunk_id": str(target_chunk.chunk_id),
                        "doc_id": target_chunk.doc_id,
                        "doc_title": target_chunk.doc_title,
                        "verified": False,
                        "is_valid": False,
                        "matched_source_segment": "",
                        "token_overlap_ratio": 0.0,
                        "reason": str(exc),
                    }
                )
            return bound_payload_dict(
                {
                    "domain_id": domain_id,
                    "chunk_id": str(target_chunk.chunk_id),
                    "doc_id": target_chunk.doc_id,
                    "doc_title": target_chunk.doc_title,
                    "verified": verif.is_valid,
                    "is_valid": verif.is_valid,
                    "matched_source_segment": verif.matched_source_segment,
                    "token_overlap_ratio": verif.token_overlap_ratio,
                }
            )

        return await anyio.to_thread.run_sync(_sync)

    @server.tool(
        name="get_document_section",
        description="Retrieve full verbatim sections for a document ID within a domain.",
    )
    async def get_document_section(
        domain_id: str,
        doc_id: str,
        section_query: str | None = None,
        ctx: Context | None = None,
    ) -> dict[str, Any]:
        """Returns matching sections for doc_id under Forced RLS."""

        def _sync() -> dict[str, Any]:
            validate_tool_call_arguments(
                {"domain_id": domain_id, "doc_id": doc_id, "section_query": section_query}
            )
            principal = get_current_principal()
            auth_gate.authorize_tool_call(
                domain_id, "doc_corpus_mcp:get_document_section", principal
            )
            if is_pg_repo:
                sync_custom_domain_corpus_if_needed(domain_id, require_manifest=True)

            conn_mgr = getattr(effective_repo, "connection_manager", None)
            if conn_mgr is not None:
                from context_scout.whole_doc.channels import fetch_whole_docs_by_ids

                escaped_doc_id = _escape_sql_like(doc_id)
                with conn_mgr.scoped_transaction(principal, enable_hnsw_iterative_scan=False) as (
                    conn
                ):
                    whole_doc_rows = conn.execute(
                        "SELECT doc_id FROM whole_documents "
                        "WHERE domain_id = %s "
                        "AND (doc_id = %s OR doc_title ILIKE %s ESCAPE '\\') "
                        "LIMIT %s;",
                        (domain_id, doc_id, f"%{escaped_doc_id}%", MAX_PAYLOAD_ITEMS),
                    ).fetchall()
                whole_doc_ids = [str(r[0]) for r in whole_doc_rows if r and r[0]]
                if whole_doc_ids:
                    docs_map = fetch_whole_docs_by_ids(
                        conn_mgr,
                        tenant_id=str(principal.tenant_id),
                        principal_scopes=[str(s) for s in principal.allowed_scopes],
                        domain_id=domain_id,
                        doc_ids=whole_doc_ids,
                    )
                    whole_doc_items: list[dict[str, Any]] = []
                    for did in whole_doc_ids:
                        drec = docs_map.get(did)
                        if drec is None:
                            continue
                        content_txt = str(drec.get("content") or "")
                        if section_query:
                            sq_l = section_query.lower()
                            blocks = [b.strip() for b in content_txt.split("\n\n") if b.strip()]
                            hit_blocks = [b for b in blocks if sq_l in b.lower()]
                            if hit_blocks:
                                content_txt = "\n\n".join(hit_blocks)
                        whole_doc_items.append(
                            {
                                "chunk_id": did,
                                "doc_id": did,
                                "doc_title": str(drec.get("title") or did),
                                "source_uri": f"doc://{domain_id}/{did}",
                                "section_heading": section_query or "full_document",
                                "verbatim_content": content_txt,
                                "source_type": str(drec.get("source_type") or ""),
                                "retrieval_engine": "whole_doc_hybrid",
                            }
                        )
                    if whole_doc_items:
                        return bound_payload_dict(
                            {
                                "domain_id": domain_id,
                                "doc_id": doc_id,
                                "retrieval_engine": "whole_doc_hybrid",
                                "count": len(whole_doc_items),
                                "items": whole_doc_items,
                            }
                        )

            if not has_active_doc_chunks(effective_repo, principal, domain_id):
                return bound_payload_dict(
                    {"domain_id": domain_id, "doc_id": doc_id, "count": 0, "items": []}
                )

            visible_chunks = [
                c
                for c in bound_repo.search_visible_doc_chunks(
                    principal, domain_id, doc_id, limit=30
                )
                if not getattr(c, "is_stale", False)
            ]
            matching = [
                c
                for c in visible_chunks
                if c.doc_id == doc_id or str(c.chunk_id) == doc_id or doc_id in c.doc_title
            ]
            if section_query:
                sq_l = section_query.lower()
                filtered = [
                    c
                    for c in matching
                    if sq_l in c.section_heading.lower() or sq_l in c.verbatim_content.lower()
                ]
                if filtered:
                    matching = filtered

            items = [
                {
                    "chunk_id": str(c.chunk_id),
                    "doc_id": c.doc_id,
                    "doc_title": c.doc_title,
                    "source_uri": c.source_uri,
                    "section_heading": c.section_heading,
                    "verbatim_content": c.verbatim_content,
                }
                for c in matching[:MAX_PAYLOAD_ITEMS]
            ]
            return bound_payload_dict(
                {
                    "domain_id": domain_id,
                    "doc_id": doc_id,
                    "count": len(items),
                    "items": items,
                }
            )

        return await anyio.to_thread.run_sync(_sync)

    orig_call_tool = server.call_tool

    async def secure_call_tool(
        name: str,
        arguments: dict[str, Any] | None = None,
        context: Context[Any, Any] | None = None,
    ) -> Any:
        if arguments:
            validate_tool_call_arguments(arguments)
        return await orig_call_tool(
            name, arguments=arguments if arguments is not None else {}, context=context
        )

    server.call_tool = secure_call_tool  # type: ignore[method-assign]

    return server


def create_doc_corpus_mcp_http_app(
    domains_dir: Path | None = None,
    repo: Any = None,
    settings: ScoutSettings | None = None,
    *,
    streamable_http_path: str = "/mcp",
    allowed_hosts: Sequence[str] | None = None,
    require_auth: bool = True,
) -> ASGIApp:
    """Builds a stateless MCP 2026-07-28 Streamable HTTP ASGI app for doc_corpus_mcp."""
    st = settings or ScoutSettings()
    server = create_doc_corpus_mcp_server(
        domains_dir=domains_dir,
        repo=repo,
        settings=st,
    )
    return create_stateless_mcp_http_app(
        server,
        streamable_http_path=streamable_http_path,
        json_response=True,
        allowed_hosts=allowed_hosts,
        require_auth=require_auth,
        settings=st,
    )


__all__ = ["create_doc_corpus_mcp_http_app", "create_doc_corpus_mcp_server"]
