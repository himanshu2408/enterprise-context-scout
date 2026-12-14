"""Shared MCP Utilities: Out-of-band context, payload caps, and Postgres graph adapter."""

from __future__ import annotations

import copy
import json
import logging
import os
import re
from collections.abc import Mapping, Sequence
from datetime import date
from typing import Any, Final
from uuid import UUID

import psycopg

from context_scout.config import ScoutSettings
from context_scout.db.repositories import (
    ASTEdgeRecord,
    ASTNeighborhoodRecord,
    ASTSymbolRecord,
    CodeFileRecord,
    DocChunkRecord,
    JiraIssueRecord,
    ScoutSessionRecord,
    SideEffectRecord,
    _parse_market_scope,
)
from context_scout.db.session import RLSConnectionManager
from context_scout.mcp_servers.http_transport import (
    _CLOUD_TRACE_RE as _CLOUD_TRACE_RE,
)
from context_scout.mcp_servers.http_transport import (
    _DEFAULT_ALLOWED_MCP_HOSTS as _DEFAULT_ALLOWED_MCP_HOSTS,
)
from context_scout.mcp_servers.http_transport import (
    _DEFAULT_ALLOWED_MCP_ORIGINS as _DEFAULT_ALLOWED_MCP_ORIGINS,
)
from context_scout.mcp_servers.http_transport import (
    _SINGLE_AUTH_HEADERS as _SINGLE_AUTH_HEADERS,
)
from context_scout.mcp_servers.http_transport import (
    _SINGLE_CONTEXT_HEADERS as _SINGLE_CONTEXT_HEADERS,
)
from context_scout.mcp_servers.http_transport import (
    MCP_PROTOCOL_VERSION_2026_07_28 as MCP_PROTOCOL_VERSION_2026_07_28,
)
from context_scout.mcp_servers.http_transport import (
    SUPPORTED_MCP_PROTOCOL_VERSIONS as SUPPORTED_MCP_PROTOCOL_VERSIONS,
)
from context_scout.mcp_servers.http_transport import (
    _extract_bearer_token_claims as _extract_bearer_token_claims,
)
from context_scout.mcp_servers.http_transport import (
    _host_matches_pattern as _host_matches_pattern,
)
from context_scout.mcp_servers.http_transport import (
    _origin_matches_pattern as _origin_matches_pattern,
)
from context_scout.mcp_servers.http_transport import (
    _request_origin_from_scope as _request_origin_from_scope,
)
from context_scout.mcp_servers.http_transport import (
    _rewrite_headers as _rewrite_headers,
)
from context_scout.mcp_servers.http_transport import (
    _StatelessMCPHTTPASGIApp as _StatelessMCPHTTPASGIApp,
)
from context_scout.mcp_servers.http_transport import (
    _token_matches_expected_resource as _token_matches_expected_resource,
)
from context_scout.mcp_servers.http_transport import (
    build_mcp_well_known_metadata as build_mcp_well_known_metadata,
)
from context_scout.mcp_servers.http_transport import (
    build_oauth_protected_resource_metadata as build_oauth_protected_resource_metadata,
)
from context_scout.mcp_servers.http_transport import (
    create_stateless_mcp_http_app as create_stateless_mcp_http_app,
)
from context_scout.mcp_servers.http_transport import (
    parse_cloud_trace_to_traceparent as parse_cloud_trace_to_traceparent,
)
from context_scout.mcp_servers.http_transport import (
    resolve_traceparent_from_headers as resolve_traceparent_from_headers,
)
from context_scout.schemas.contracts import DEFAULT_TENANT_ID, DocumentScope, PrincipalContext
from context_scout.security.rbac import (
    scoped_db_session,
)

logger = logging.getLogger(__name__)

MAX_PAYLOAD_ITEMS: Final[int] = 25
MAX_PAYLOAD_BYTES: Final[int] = 131_072  # 128 KB hard serialized JSON cap
TRUNCATION_INDICATOR: Final[str] = "[PAYLOAD_TRUNCATED]"


def _as_uuid(val: object) -> UUID:
    return val if isinstance(val, UUID) else UUID(str(val))


def _serialized_byte_len(data: dict[str, Any]) -> int:
    return len(json.dumps(data, default=str).encode("utf-8"))


def bound_payload_dict(
    payload: dict[str, Any],
    max_items: int = MAX_PAYLOAD_ITEMS,
    max_bytes: int = MAX_PAYLOAD_BYTES,
) -> dict[str, Any]:
    """Clamps item counts to <= max_items and enforces <= max_bytes serialized JSON limit."""
    data = copy.deepcopy(payload)

    # 1. Clamp any collection fields to max_items
    collection_keys = (
        "items",
        "matches",
        "symbols",
        "hits",
        "issues",
        "equations",
        "tables",
        "comparison",
        "snapshots",
        "deltas",
        "files",
        "branches",
    )
    for key in collection_keys:
        if key in data and isinstance(data[key], list) and len(data[key]) > max_items:
            data[key] = data[key][:max_items]

    # 2. Check byte size
    if _serialized_byte_len(data) <= max_bytes:
        return data

    data["payload_truncated"] = True
    data["truncation_notice"] = TRUNCATION_INDICATOR

    # 3. Drop trailing list items cleanly first so retained items remain un-truncated
    for key in collection_keys:
        if key in data and isinstance(data[key], list) and len(data[key]) > 1:
            while len(data[key]) > 1:
                data[key].pop()
                if _serialized_byte_len(data) <= max_bytes:
                    return data

    # 4. Only if a single item alone still exceeds max_bytes, slice its largest text field(s)
    # proportionally to fit max_bytes (never hardcoded [:150] mutilation).
    text_fields = (
        "verbatim_content",
        "raw_content",
        "snippet",
        "excerpt",
        "contextual_summary",
        "signature_skeleton",
        "content",
    )
    suffix = f"... {TRUNCATION_INDICATOR}"
    for key in collection_keys:
        if key in data and isinstance(data[key], list) and data[key]:
            single_item = data[key][0]
            if isinstance(single_item, dict):
                while _serialized_byte_len(data) > max_bytes:
                    largest_field: str | None = None
                    largest_len = 0
                    for tf in text_fields:
                        val = single_item.get(tf)
                        if (
                            isinstance(val, str)
                            and not val.endswith(TRUNCATION_INDICATOR)
                            and len(val) > largest_len
                        ):
                            largest_len = len(val)
                            largest_field = tf
                    if largest_field is None or largest_len == 0:
                        break
                    orig_val = str(single_item[largest_field])
                    single_item[largest_field] = suffix
                    base_bytes = _serialized_byte_len(data)
                    available_bytes = max_bytes - base_bytes
                    if available_bytes <= 0:
                        break
                    # Binary-search largest prefix of orig_val that fits within max_bytes
                    lo, hi = 0, len(orig_val)
                    best = 0
                    while lo <= hi:
                        mid = (lo + hi) // 2
                        single_item[largest_field] = orig_val[:mid] + suffix
                        if _serialized_byte_len(data) <= max_bytes:
                            best = mid
                            lo = mid + 1
                        else:
                            hi = mid - 1
                    single_item[largest_field] = orig_val[:best] + suffix

    # Ensure final JSON is strictly within max_bytes
    if _serialized_byte_len(data) > max_bytes:
        # Ultimate guarantee: minimal truncated payload
        return {
            "payload_truncated": True,
            "truncation_notice": TRUNCATION_INDICATOR,
            "error": (
                f"Payload exceeded {max_bytes} byte threshold "
                "and was truncated to minimal representation"
            ),
            "retained_metadata": {
                k: v for k, v in data.items() if not isinstance(v, list) and len(str(v)) < 100
            },
        }

    return data


class PostgresScoutGraphAdapter:
    """Live PostgreSQL 17 graph repository adapter conforming to ScoutGraphRepository (SEC-03)."""

    def __init__(
        self,
        connection_manager: RLSConnectionManager,
        settings: ScoutSettings | None = None,
    ) -> None:
        self.connection_manager = connection_manager
        self.settings = settings or ScoutSettings()

    def list_visible_code_files(
        self,
        principal: PrincipalContext,
        domain_id: str,
        *,
        limit: int = 5_000,
        include_raw_content: bool = True,
    ) -> list[CodeFileRecord]:
        """Returns visible code files for the principal under Forced RLS (bounded by limit)."""
        safe_limit = max(1, min(limit, 5000))
        content_col = "raw_content" if include_raw_content else "'' AS raw_content"
        with scoped_db_session(self.connection_manager, principal) as conn:
            rows = conn.execute(
                f"""
                SELECT file_id, domain_id, repo_name, file_path, git_commit_sha,
                       git_blob_sha, language, allowed_scopes, {content_col}, line_count
                FROM code_files
                WHERE domain_id = %s
                ORDER BY file_path
                LIMIT %s;
                """,
                (domain_id, safe_limit),
            ).fetchall()
            results: list[CodeFileRecord] = []
            for r in rows:
                scopes_raw = r[7]
                scopes_list = (
                    [str(s) for s in scopes_raw] if isinstance(scopes_raw, (list, tuple)) else []
                )
                results.append(
                    CodeFileRecord(
                        file_id=_as_uuid(r[0]),
                        domain_id=str(r[1]),
                        repo_name=str(r[2]),
                        file_path=str(r[3]),
                        git_commit_sha=str(r[4]),
                        git_blob_sha=str(r[5]),
                        language=str(r[6]),
                        allowed_scopes=scopes_list,
                        raw_content=str(r[8]),
                        line_count=int(str(r[9])),
                        tenant_id=principal.tenant_id,
                    )
                )
            return results

    def list_visible_ast_symbols(
        self,
        principal: PrincipalContext,
        domain_id: str,
        *,
        include_embeddings: bool = False,
    ) -> list[ASTSymbolRecord]:
        """Returns all AST symbols visible to the principal under Forced RLS."""
        cols = (
            "symbol_id, file_id, domain_id, qualified_name, symbol_kind, "
            "start_line, end_line, signature_skeleton, contextual_summary, "
            "allowed_scopes"
        )
        if include_embeddings:
            cols += ", embedding"
        with scoped_db_session(self.connection_manager, principal) as conn:
            rows = conn.execute(
                f"""
                SELECT {cols}
                FROM ast_symbols
                WHERE domain_id = %s
                ORDER BY qualified_name;
                """,
                (domain_id,),
            ).fetchall()
            results: list[ASTSymbolRecord] = []
            for r in rows:
                emb_floats: list[float] = []
                if include_embeddings and len(r) > 10:
                    raw_emb = r[10]
                    if isinstance(raw_emb, str):
                        emb_floats = [
                            float(x.strip()) for x in raw_emb.strip("[]").split(",") if x.strip()
                        ]
                    elif hasattr(raw_emb, "tolist"):
                        emb_floats = [float(x) for x in raw_emb.tolist()]
                    elif isinstance(raw_emb, (list, tuple)):
                        emb_floats = [float(x) for x in raw_emb]

                scopes_raw = r[9]
                scopes_list = (
                    [str(s) for s in scopes_raw] if isinstance(scopes_raw, (list, tuple)) else []
                )
                kind_str = str(r[4])
                results.append(
                    ASTSymbolRecord(
                        symbol_id=_as_uuid(r[0]),
                        file_id=_as_uuid(r[1]),
                        domain_id=str(r[2]),
                        qualified_name=str(r[3]),
                        symbol_kind=kind_str,
                        start_line=int(str(r[5])),
                        end_line=int(str(r[6])),
                        signature_skeleton=str(r[7]),
                        contextual_summary=str(r[8]),
                        allowed_scopes=scopes_list,
                        embedding=emb_floats,
                    )
                )
            return results

    def search_visible_ast_symbols(
        self,
        principal: PrincipalContext,
        domain_id: str,
        query_text: str,
        limit: int = 50,
    ) -> list[ASTSymbolRecord]:
        """Searches visible AST symbols via SQL pushdown (ILIKE + LIMIT) under Forced RLS."""
        import re

        words = [
            w.lower()
            for w in re.findall(r"[A-Za-z0-9_]{3,}", query_text)
            if w.lower()
            not in {
                "the",
                "and",
                "for",
                "with",
                "how",
                "what",
                "where",
                "when",
                "from",
                "into",
                "this",
                "that",
            }
        ]
        if not words:
            return self.list_visible_ast_symbols(principal, domain_id)[:limit]

        score_parts: list[str] = []
        where_parts: list[str] = []
        score_params: list[object] = []
        where_params: list[object] = []
        for w in words[:8]:
            pat = f"%{w}%"
            score_parts.append(
                "(CASE WHEN qualified_name ILIKE %s THEN 6 ELSE 0 END + "
                "CASE WHEN signature_skeleton ILIKE %s THEN 3 ELSE 0 END + "
                "CASE WHEN contextual_summary ILIKE %s THEN 1 ELSE 0 END)"
            )
            score_params.extend([pat, pat, pat])
            where_parts.append(
                "(qualified_name ILIKE %s OR signature_skeleton ILIKE %s "
                "OR contextual_summary ILIKE %s)"
            )
            where_params.extend([pat, pat, pat])

        score_expr = " + ".join(score_parts)
        where_expr = " OR ".join(where_parts)
        sql = f"""
            SELECT symbol_id, file_id, domain_id, qualified_name, symbol_kind,
                   start_line, end_line, signature_skeleton, contextual_summary,
                   allowed_scopes
            FROM ast_symbols
            WHERE domain_id = %s
              AND ({where_expr})
            ORDER BY ({score_expr}) DESC, qualified_name ASC
            LIMIT %s;
        """
        full_params: list[object] = [domain_id, *where_params, *score_params, limit]
        with scoped_db_session(self.connection_manager, principal) as conn:
            rows = conn.execute(sql, tuple(full_params)).fetchall()
            results: list[ASTSymbolRecord] = []
            for r in rows:
                scopes_raw = r[9]
                scopes_list = (
                    [str(s) for s in scopes_raw] if isinstance(scopes_raw, (list, tuple)) else []
                )
                results.append(
                    ASTSymbolRecord(
                        symbol_id=_as_uuid(r[0]),
                        file_id=_as_uuid(r[1]),
                        domain_id=str(r[2]),
                        qualified_name=str(r[3]),
                        symbol_kind=str(r[4]),
                        start_line=int(str(r[5])),
                        end_line=int(str(r[6])),
                        signature_skeleton=str(r[7]),
                        contextual_summary=str(r[8]),
                        allowed_scopes=scopes_list,
                        embedding=[],
                    )
                )
            return results

    def get_code_files_by_ids(
        self,
        principal: PrincipalContext,
        domain_id: str,
        file_ids: list[UUID | str],
    ) -> list[CodeFileRecord]:
        """Fetches specific code files by UUID under Forced RLS without scanning whole table."""
        valid_uuids: list[str] = []
        for fid in file_ids:
            try:
                valid_uuids.append(str(UUID(str(fid))))
            except ValueError as exc:
                logger.debug(
                    "Skipping invalid code file UUID %r (%s): %s",
                    fid,
                    type(exc).__name__,
                    exc,
                )
                continue
        if not valid_uuids:
            return []
        with scoped_db_session(self.connection_manager, principal) as conn:
            rows = conn.execute(
                """
                SELECT file_id, domain_id, repo_name, file_path, git_commit_sha,
                       git_blob_sha, language, allowed_scopes, raw_content, line_count
                FROM code_files
                WHERE domain_id = %s
                  AND file_id = ANY(%s::uuid[])
                ORDER BY file_path;
                """,
                (domain_id, valid_uuids),
            ).fetchall()
            results: list[CodeFileRecord] = []
            for r in rows:
                scopes_raw = r[7]
                scopes_list = (
                    [str(s) for s in scopes_raw] if isinstance(scopes_raw, (list, tuple)) else []
                )
                results.append(
                    CodeFileRecord(
                        file_id=_as_uuid(r[0]),
                        domain_id=str(r[1]),
                        repo_name=str(r[2]),
                        file_path=str(r[3]),
                        git_commit_sha=str(r[4]),
                        git_blob_sha=str(r[5]),
                        language=str(r[6]),
                        allowed_scopes=scopes_list,
                        raw_content=str(r[8]),
                        line_count=int(str(r[9])),
                    )
                )
            return results

    def list_visible_ast_edges(
        self, principal: PrincipalContext, domain_id: str
    ) -> list[ASTEdgeRecord]:
        """Returns all directed AST call/import edges visible to the principal under Forced RLS."""
        with scoped_db_session(self.connection_manager, principal) as conn:
            rows = conn.execute(
                """
                SELECT edge_id, domain_id, source_symbol_id, target_qualified_name,
                       target_symbol_id, edge_kind, allowed_scopes
                FROM ast_edges
                WHERE domain_id = %s
                ORDER BY target_qualified_name;
                """,
                (domain_id,),
            ).fetchall()
            results: list[ASTEdgeRecord] = []
            for r in rows:
                t_sym_id = _as_uuid(r[4]) if r[4] is not None else None
                scopes_raw = r[6]
                scopes_list = (
                    [str(s) for s in scopes_raw] if isinstance(scopes_raw, (list, tuple)) else []
                )
                results.append(
                    ASTEdgeRecord(
                        edge_id=_as_uuid(r[0]),
                        domain_id=str(r[1]),
                        source_symbol_id=_as_uuid(r[2]),
                        target_qualified_name=str(r[3]),
                        target_symbol_id=t_sym_id,
                        edge_kind=str(r[5]),
                        allowed_scopes=scopes_list,
                    )
                )
            return results

    @staticmethod
    def _row_to_doc_chunk(r: tuple[object, ...]) -> DocChunkRecord:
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
        source_type = str(r[13]) if len(r) > 13 and r[13] is not None else "doc"
        chunk_ordinal = int(str(r[14])) if len(r) > 14 and r[14] is not None else 0
        tenant_id = _as_uuid(r[15]) if len(r) > 15 and r[15] is not None else DEFAULT_TENANT_ID
        return DocChunkRecord(
            chunk_id=_as_uuid(r[0]),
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
            embedding=[],
            source_type=source_type,
            chunk_ordinal=chunk_ordinal,
            tenant_id=tenant_id,
        )

    def list_visible_doc_chunks(
        self,
        principal: PrincipalContext,
        domain_id: str,
        market_scope: DocumentScope | str | None = None,
    ) -> list[DocChunkRecord]:
        """Returns visible document chunks under Forced RLS (bounded to 100 rows)."""
        with scoped_db_session(self.connection_manager, principal) as conn:
            query = """
                SELECT chunk_id, domain_id, doc_id, doc_title, source_uri,
                       market_scope, published_date, authority_weight,
                       section_heading, contextual_header, verbatim_content,
                       metadata_json, allowed_scopes, source_type, chunk_ordinal, tenant_id
                FROM doc_chunks
                WHERE domain_id = %s
                  AND is_stale = FALSE
            """
            params: list[object] = [domain_id]
            if market_scope is not None:
                query += " AND market_scope = %s"
                params.append(
                    market_scope.value if hasattr(market_scope, "value") else str(market_scope)
                )
            query += " ORDER BY doc_id, chunk_id LIMIT 100;"
            rows = conn.execute(query, tuple(params)).fetchall()
            return [self._row_to_doc_chunk(r) for r in rows]

    def count_visible_doc_chunks(
        self,
        principal: PrincipalContext,
        domain_id: str,
        *,
        max_scan_rows: int | None = None,
    ) -> tuple[int, int]:
        """Returns (active_non_stale_count, stale_count) visible to principal under RLS."""
        with scoped_db_session(self.connection_manager, principal) as conn:
            if max_scan_rows is not None and max_scan_rows > 0:
                row = conn.execute(
                    """
                    SELECT
                        COUNT(*) FILTER (WHERE NOT COALESCE(is_stale, FALSE)),
                        COUNT(*) FILTER (WHERE COALESCE(is_stale, FALSE))
                    FROM (
                        SELECT is_stale
                        FROM doc_chunks
                        WHERE domain_id = %s
                        LIMIT %s
                    ) AS bounded_doc_chunks;
                    """,
                    (domain_id, int(max_scan_rows)),
                ).fetchone()
            else:
                row = conn.execute(
                    """
                    SELECT
                        COUNT(*) FILTER (WHERE NOT COALESCE(is_stale, FALSE)),
                        COUNT(*) FILTER (WHERE COALESCE(is_stale, FALSE))
                    FROM doc_chunks
                    WHERE domain_id = %s;
                    """,
                    (domain_id,),
                ).fetchone()
            if row is None:
                return (0, 0)
            return (int(str(row[0] or 0)), int(str(row[1] or 0)))

    def search_visible_doc_chunks(
        self,
        principal: PrincipalContext,
        domain_id: str,
        query_text: str,
        market_scope: DocumentScope | str | None = None,
        limit: int = 50,
    ) -> list[DocChunkRecord]:
        """Searches visible document chunks ranked by RRF, keyword, and market scope under RLS."""
        from context_scout.retrieval.embedder import is_test_hash_embeddings_enabled

        use_hash_for_tests = is_test_hash_embeddings_enabled()
        if (
            query_text.strip()
            and not use_hash_for_tests
            and (
                not os.environ.get("PYTEST_CURRENT_TEST")
                or os.environ.get("SCOUT_ENABLE_HYBRID_RRF_IN_PYTEST", "").strip() == "1"
            )
        ):
            try:
                from context_scout.agents.preflight_gate import _embed_query_for_hybrid_rrf
                from context_scout.agents.preflight_pkg.bound_graph_pg import RepositoryQueryError
                from context_scout.db.repositories import PostgresRLSRepository

                query_vec = _embed_query_for_hybrid_rrf(query_text)
                pg_repo = PostgresRLSRepository()
                with scoped_db_session(self.connection_manager, principal) as conn:
                    hits = pg_repo.search_doc_chunks_hybrid_rrf(
                        conn=conn,
                        domain_id=domain_id,
                        query_text=query_text,
                        query_embedding=query_vec,
                        market_scope=market_scope,
                        top_k=limit,
                    )
                if hits:
                    ordered_ids = [str(h.item_id) for h in hits]
                    fetched = self.get_doc_chunks_by_ids(principal, domain_id, ordered_ids)
                    by_id = {str(c.chunk_id): c for c in fetched}
                    ranked_hits = [by_id[cid] for cid in ordered_ids if cid in by_id]
                    if ranked_hits:
                        return ranked_hits[:limit]
            except (psycopg.Error, RepositoryQueryError):
                raise
            except Exception as exc:
                logger.debug(
                    "PG17 hybrid RRF doc search fallback (%s): %s",
                    type(exc).__name__,
                    exc,
                )

        words = [
            w.lower()
            for w in re.findall(r"[A-Za-z0-9]{3,}", query_text)
            if w.lower()
            not in {
                "the",
                "and",
                "for",
                "with",
                "best",
                "way",
                "how",
                "what",
                "does",
                "stand",
                "stands",
                "mean",
                "means",
                "define",
                "definition",
                "implement",
                "implementing",
                "implementation",
                "using",
                "from",
                "into",
            }
        ]
        if not words:
            return []
        with scoped_db_session(self.connection_manager, principal) as conn:
            score_parts: list[str] = []
            where_parts: list[str] = []
            score_params: list[object] = []
            where_params: list[object] = []

            for w in words[:8]:
                pat = f"%{w}%"
                score_parts.append(
                    "(CASE WHEN doc_title ILIKE %s THEN 6 ELSE 0 END + "
                    "CASE WHEN section_heading ILIKE %s THEN 3 ELSE 0 END + "
                    "CASE WHEN verbatim_content ILIKE %s THEN 1 ELSE 0 END)"
                )
                score_params.extend([pat, pat, pat])
                where_parts.append(
                    "(doc_title ILIKE %s OR section_heading ILIKE %s OR verbatim_content ILIKE %s)"
                )
                where_params.extend([pat, pat, pat])

            market_bonus_sql = "0"
            market_order_prefix = ""
            market_bonus_params: list[object] = []
            if market_scope is not None:
                m_val = market_scope.value if hasattr(market_scope, "value") else str(market_scope)
                market_bonus_sql = "(CASE WHEN market_scope = %s THEN 5 ELSE 0 END)"
                market_order_prefix = f"{market_bonus_sql} DESC,"
                market_bonus_params.append(m_val)

            score_expr = " + ".join(score_parts) + f" + {market_bonus_sql}"
            tsquery_str = " OR ".join(words[:8])

            fts_sql = f"""
                WITH q AS (
                    SELECT websearch_to_tsquery('english', %s) AS tsq
                ),
                candidates AS (
                    SELECT chunk_id, domain_id, doc_id, doc_title, source_uri,
                           market_scope, published_date, authority_weight,
                           section_heading, contextual_header, verbatim_content,
                           metadata_json, allowed_scopes, source_type, chunk_ordinal, tenant_id
                    FROM doc_chunks, q
                    WHERE domain_id = %s
                      AND is_stale = FALSE
                      AND fts_doc @@ q.tsq
                    ORDER BY {market_order_prefix}
                             ts_rank_cd(fts_doc, q.tsq) DESC,
                             authority_weight DESC
                    LIMIT 250
                )
                SELECT chunk_id, domain_id, doc_id, doc_title, source_uri,
                       market_scope, published_date, authority_weight,
                       section_heading, contextual_header, verbatim_content,
                       metadata_json, allowed_scopes, source_type, chunk_ordinal, tenant_id
                FROM candidates
                ORDER BY ({score_expr}) DESC, authority_weight DESC, doc_id ASC, chunk_id ASC
                LIMIT %s;
            """
            fts_params: list[object] = [
                tsquery_str,
                domain_id,
                *market_bonus_params,
                *score_params,
                *market_bonus_params,
                limit,
            ]
            rows = conn.execute(fts_sql, tuple(fts_params)).fetchall()
            return [self._row_to_doc_chunk(r) for r in rows]

    def get_doc_chunks_by_ids(
        self,
        principal: PrincipalContext,
        domain_id: str,
        chunk_ids: list[str],
    ) -> list[DocChunkRecord]:
        """Fetches specific document chunks by UUID under Forced RLS for citation verification."""
        valid_uuids: list[str] = []
        for cid in chunk_ids:
            try:
                valid_uuids.append(str(UUID(str(cid))))
            except ValueError as exc:
                logger.debug(
                    "Skipping invalid doc chunk UUID %r (%s): %s",
                    cid,
                    type(exc).__name__,
                    exc,
                )
                continue
        if not valid_uuids:
            return []
        with scoped_db_session(self.connection_manager, principal) as conn:
            sql = """
                SELECT chunk_id, domain_id, doc_id, doc_title, source_uri,
                       market_scope, published_date, authority_weight,
                       section_heading, contextual_header, verbatim_content,
                       metadata_json, allowed_scopes, source_type, chunk_ordinal, tenant_id
                FROM doc_chunks
                WHERE domain_id = %s
                  AND chunk_id = ANY(%s::uuid[])
                  AND is_stale = FALSE;
            """
            rows = conn.execute(sql, (domain_id, valid_uuids)).fetchall()
            return [self._row_to_doc_chunk(r) for r in rows]

    def traverse_1hop_neighborhood(
        self,
        principal: PrincipalContext,
        domain_id: str,
        focus_symbol_id: UUID | str,
        max_direct_callers: int = 3,
    ) -> list[ASTNeighborhoodRecord]:
        """Executes memory-bounded recursive CTE 1-hop AST closure directly in PostgreSQL 17."""
        from context_scout.db.repositories import PostgresRLSRepository

        repo = PostgresRLSRepository()
        with scoped_db_session(self.connection_manager, principal) as conn:
            return repo.traverse_1hop_neighborhood(
                conn=conn,
                domain_id=domain_id,
                focus_symbol_id=focus_symbol_id,
                max_direct_callers=max_direct_callers,
            )

    def list_visible_side_effects(
        self,
        principal: PrincipalContext,
        domain_id: str,
        *,
        effect_category: str | None = None,
        repo_name: str | None = None,
        file_path: str | None = None,
    ) -> list[SideEffectRecord]:
        """Lists side effects visible to principal under Forced RLS."""
        from context_scout.db.repositories import PostgresRLSRepository

        repo = PostgresRLSRepository()
        with scoped_db_session(self.connection_manager, principal) as conn:
            return repo.list_visible_side_effects(
                conn=conn,
                domain_id=domain_id,
                effect_category=effect_category,
                repo_name=repo_name,
                file_path=file_path,
            )

    def list_visible_jira_issues(
        self,
        principal: PrincipalContext,
        domain_id: str,
        *,
        project_key: str | None = None,
    ) -> list[JiraIssueRecord]:
        """Lists Jira issues visible to principal under Forced RLS."""
        from context_scout.db.repositories import PostgresRLSRepository

        repo = PostgresRLSRepository()
        with scoped_db_session(self.connection_manager, principal) as conn:
            return repo.list_jira_issues(conn=conn, domain_id=domain_id, project_key=project_key)

    def get_scout_session(
        self,
        principal: PrincipalContext,
        session_id: str,
    ) -> ScoutSessionRecord | None:
        """Loads a multi-turn scout_sessions record for principal under Forced RLS."""
        from context_scout.db.repositories import PostgresRLSRepository

        repo = PostgresRLSRepository()
        with scoped_db_session(self.connection_manager, principal) as conn:
            return repo.get_scout_session(
                conn=conn,
                session_id=session_id,
                principal_id=principal.user_id,
            )

    def upsert_scout_session(
        self,
        principal: PrincipalContext,
        record: ScoutSessionRecord,
    ) -> ScoutSessionRecord:
        """Upserts a multi-turn scout_sessions record for principal under Forced RLS."""
        from context_scout.db.repositories import PostgresRLSRepository

        repo = PostgresRLSRepository()
        with scoped_db_session(self.connection_manager, principal) as conn:
            return repo.upsert_scout_session(conn=conn, record=record)

    def _apply_query_statement_timeout(self, conn: Any) -> None:
        timeout_ms = max(100, int(self.settings.query_statement_timeout_ms))
        conn.execute(
            "SELECT set_config('statement_timeout', %s, true);",
            (f"{timeout_ms}ms",),
        )

    def fetch_doc_chunk_windows(
        self,
        principal: PrincipalContext,
        domain_id: str,
        doc_anchors: Sequence[tuple[str, int]],
        *,
        window_radius: int = 2,
        max_chunks_per_doc: int = 8,
        include_stale: bool = False,
    ) -> list[DocChunkRecord]:
        """Hydrates sibling chunk windows around (doc_id, chunk_ordinal) under Forced RLS."""
        from context_scout.db.repositories import PostgresRLSRepository

        repo = PostgresRLSRepository()
        with scoped_db_session(self.connection_manager, principal) as conn:
            self._apply_query_statement_timeout(conn)
            return repo.fetch_doc_chunk_windows(
                conn=conn,
                domain_id=domain_id,
                doc_anchors=doc_anchors,
                window_radius=window_radius,
                max_chunks_per_doc=max_chunks_per_doc,
                include_stale=include_stale,
            )

    def fetch_full_documents_by_ids(
        self,
        principal: PrincipalContext,
        domain_id: str,
        doc_ids: Sequence[str],
        *,
        max_chunks_per_doc: int = 24,
        include_stale: bool = False,
        anchor_ordinals_by_doc: Mapping[str, Sequence[int]] | None = None,
    ) -> dict[str, list[DocChunkRecord]]:
        """Fetches ordered chunks (with optional hit-ordinal anchors) under Forced RLS."""
        from context_scout.db.repositories import PostgresRLSRepository

        repo = PostgresRLSRepository()
        with scoped_db_session(self.connection_manager, principal) as conn:
            self._apply_query_statement_timeout(conn)
            return repo.fetch_full_documents_by_ids(
                conn=conn,
                domain_id=domain_id,
                doc_ids=doc_ids,
                max_chunks_per_doc=max_chunks_per_doc,
                include_stale=include_stale,
                anchor_ordinals_by_doc=anchor_ordinals_by_doc,
            )

    def search_doc_chunks_lexical_exact(
        self,
        principal: PrincipalContext,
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
    ) -> list[DocChunkRecord]:
        """Executes LEAKPROOF title+body ranked lexical search under Forced RLS."""
        from context_scout.db.repositories import PostgresRLSRepository

        repo = PostgresRLSRepository()
        with scoped_db_session(self.connection_manager, principal) as conn:
            self._apply_query_statement_timeout(conn)
            return repo.search_doc_chunks_lexical_exact(
                conn=conn,
                domain_id=domain_id,
                exact_terms=exact_terms,
                phrase_queries=phrase_queries,
                source_types=source_types,
                published_after=published_after,
                published_before=published_before,
                date_from=date_from,
                date_to=date_to,
                title_query=title_query,
                top_k=top_k,
                include_stale=include_stale,
            )

    def search_doc_chunks_hybrid_rrf(
        self,
        principal: PrincipalContext,
        domain_id: str,
        query_text: str,
        query_embedding: list[float],
        *,
        market_scope: DocumentScope | str | None = None,
        top_k: int = 15,
        include_stale: bool = False,
        min_calibrated_score: float = 0.0,
        source_types: Sequence[str] | None = None,
        date_from: date | None = None,
        date_to: date | None = None,
        relax_lexical_floor_for_reranker: bool = False,
    ) -> list[Any]:
        """Executes PG17 3-way Hybrid RRF with optional source/date & reranker-floor relax."""
        from context_scout.db.repositories import PostgresRLSRepository

        repo = PostgresRLSRepository()
        with scoped_db_session(self.connection_manager, principal) as conn:
            return repo.search_doc_chunks_hybrid_rrf(
                conn=conn,
                domain_id=domain_id,
                query_text=query_text,
                query_embedding=query_embedding,
                market_scope=market_scope,
                top_k=top_k,
                include_stale=include_stale,
                min_calibrated_score=min_calibrated_score,
                source_types=source_types,
                date_from=date_from,
                date_to=date_to,
                relax_lexical_floor_for_reranker=relax_lexical_floor_for_reranker,
                statement_timeout_ms=self.settings.query_statement_timeout_ms,
            )

    def fetch_agentic_candidate_pool(
        self,
        principal: PrincipalContext,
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
        include_quorum_fts: bool = True,
    ) -> list[tuple[DocChunkRecord, float, int]]:
        """Executes single-round-trip HNSW + ranked multi-branch FTS pool under FORCE RLS."""
        from context_scout.db.repositories import PostgresRLSRepository

        repo = PostgresRLSRepository()
        with scoped_db_session(self.connection_manager, principal) as conn:
            self._apply_query_statement_timeout(conn)
            env_ef = (os.environ.get("SCOUT_HNSW_EF_SEARCH") or "").strip()
            ef_val = str(max(10, int(env_ef))) if env_ef.isdigit() else "160"
            conn.execute(f"SET LOCAL hnsw.ef_search = '{ef_val}';")
            conn.execute("SET LOCAL hnsw.max_scan_tuples = '40000';")
            return repo.fetch_agentic_candidate_pool(
                conn=conn,
                domain_id=domain_id,
                query_embedding=query_embedding,
                websearch_probes=websearch_probes,
                vec_limit=vec_limit,
                per_probe_limit=per_probe_limit,
                source_types=source_types,
                published_after=published_after,
                published_before=published_before,
                title_query=title_query,
                title_boost_query=title_boost_query,
                include_stale=include_stale,
                include_quorum_fts=include_quorum_fts,
            )

    def grep_chunks(
        self,
        principal: PrincipalContext,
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
    ) -> list[DocChunkRecord]:
        """Executes O(n)-validated literal/RE2 grep over doc_chunks under Forced RLS."""
        from context_scout.db.repositories import PostgresRLSRepository

        repo = PostgresRLSRepository()
        with scoped_db_session(self.connection_manager, principal) as conn:
            self._apply_query_statement_timeout(conn)
            return repo.grep_chunks(
                conn=conn,
                domain_id=domain_id,
                pattern=pattern,
                is_regex=is_regex,
                case_sensitive=case_sensitive,
                source_types=source_types,
                doc_ids=doc_ids,
                published_after=published_after,
                published_before=published_before,
                top_k=top_k,
                include_stale=include_stale,
            )

    def list_docs_by_metadata(
        self,
        principal: PrincipalContext,
        domain_id: str,
        *,
        source_types: Sequence[str] | None = None,
        title_query: str | None = None,
        query_tokens: Sequence[str] | None = None,
        published_after: date | None = None,
        published_before: date | None = None,
        limit: int = 30,
        include_stale: bool = False,
    ) -> list[DocChunkRecord]:
        """Lists distinct visible documents matching metadata/FTS filters under Forced RLS."""
        from context_scout.db.repositories import PostgresRLSRepository

        repo = PostgresRLSRepository()
        with scoped_db_session(self.connection_manager, principal) as conn:
            self._apply_query_statement_timeout(conn)
            return repo.list_docs_by_metadata(
                conn=conn,
                domain_id=domain_id,
                source_types=source_types,
                title_query=title_query,
                query_tokens=query_tokens,
                published_after=published_after,
                published_before=published_before,
                limit=limit,
                include_stale=include_stale,
            )

    def read_doc_section(
        self,
        principal: PrincipalContext,
        domain_id: str,
        doc_id: str,
        *,
        section_query: str | None = None,
        start_ordinal: int = 0,
        max_chunks: int = 12,
        include_stale: bool = False,
    ) -> list[DocChunkRecord]:
        """Reads ordered section-matched chunks for doc_id under Forced RLS."""
        from context_scout.db.repositories import PostgresRLSRepository

        repo = PostgresRLSRepository()
        with scoped_db_session(self.connection_manager, principal) as conn:
            self._apply_query_statement_timeout(conn)
            return repo.read_doc_section(
                conn=conn,
                domain_id=domain_id,
                doc_id=doc_id,
                section_query=section_query,
                start_ordinal=start_ordinal,
                max_chunks=max_chunks,
                include_stale=include_stale,
            )


__all__ = [
    "MAX_PAYLOAD_BYTES",
    "MAX_PAYLOAD_ITEMS",
    "MCP_PROTOCOL_VERSION_2026_07_28",
    "SUPPORTED_MCP_PROTOCOL_VERSIONS",
    "TRUNCATION_INDICATOR",
    "PostgresScoutGraphAdapter",
    "bound_payload_dict",
    "build_mcp_well_known_metadata",
    "build_oauth_protected_resource_metadata",
    "create_stateless_mcp_http_app",
    "parse_cloud_trace_to_traceparent",
    "resolve_traceparent_from_headers",
]
