"""PG17 RLS query & 1-hop AST neighborhood traversal mixin for BoundGraphRepository."""

from __future__ import annotations

import datetime
import json
import logging
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any
from uuid import UUID

import psycopg
from psycopg import Connection

from context_scout.agents.preflight_pkg.constants_and_state import (
    _DOMAIN_SYNC_EPOCHS,
    _deserialize_pg_market_scope,
    _pf_override,
)
from context_scout.db.repositories import (
    ASTEdgeRecord,
    ASTNeighborhoodRecord,
    ASTSymbolRecord,
    CodeFileRecord,
    DocChunkRecord,
)
from context_scout.db.session import RLSConnectionManager, get_query_pool
from context_scout.schemas.contracts import (
    DEFAULT_TENANT_ID,
    DocumentScope,
    PrincipalContext,
)

logger = logging.getLogger(__name__)


class RepositoryQueryError(RuntimeError):
    """Raised when a live PostgreSQL 17 RLS query fails or times out (fail-closed)."""


class BoundGraphPgMixin:
    """Low-level PG17 RLS queries and graph traversal methods."""

    if TYPE_CHECKING:
        _repo: Any
        _conn: Connection[tuple[object, ...]] | None
        _files_cache: dict[tuple[UUID, tuple[str, ...], str, int], list[CodeFileRecord]]
        _symbols_cache: dict[tuple[UUID, tuple[str, ...], str, int], list[ASTSymbolRecord]]
        _edges_cache: dict[tuple[UUID, tuple[str, ...], str, int], list[ASTEdgeRecord]]
        _chunks_cache: dict[
            tuple[UUID, tuple[str, ...], str, str | None, bool, int], list[DocChunkRecord]
        ]

        def _use_pg17(self) -> bool: ...
        def _has_in_memory_domain_records(self, domain_id: str) -> bool: ...

    @contextmanager
    def _pg_tx(self, principal: PrincipalContext) -> Iterator[Connection[tuple[object, ...]]]:
        if self._conn is not None:
            yield self._conn
            return
        conn_mgr = getattr(self._repo, "connection_manager", None)
        if isinstance(conn_mgr, _pf_override("RLSConnectionManager", RLSConnectionManager)):
            with conn_mgr.scoped_transaction(principal) as conn:
                yield conn
            return
        mgr = _pf_override("get_query_pool", get_query_pool)()
        with mgr.scoped_transaction(principal) as conn:
            yield conn

    def _query_pg_code_files(
        self,
        principal: PrincipalContext,
        domain_id: str,
        *,
        limit: int = 5_000,
    ) -> list[CodeFileRecord]:
        safe_limit = max(1, min(limit, 25_000))
        try:
            with self._pg_tx(principal) as conn:
                rows = conn.execute(
                    """
                    SELECT file_id, domain_id, repo_name, file_path, git_commit_sha,
                           git_blob_sha, language, allowed_scopes, raw_content, line_count, repo_id
                    FROM code_files
                    WHERE domain_id = %s
                    ORDER BY repo_name, file_path
                    LIMIT %s
                    """,
                    (domain_id, safe_limit),
                ).fetchall()
            return [
                CodeFileRecord(
                    file_id=UUID(str(r[0])),
                    domain_id=str(r[1]),
                    repo_name=str(r[2]),
                    file_path=str(r[3]),
                    git_commit_sha=str(r[4]),
                    git_blob_sha=str(r[5]),
                    language=str(r[6]),
                    allowed_scopes=[str(s) for s in r[7]]
                    if isinstance(r[7], (list, tuple))
                    else [],
                    raw_content=str(r[8]),
                    line_count=int(str(r[9])),
                    repo_id=UUID(str(r[10])) if r[10] is not None else None,
                    tenant_id=principal.tenant_id,
                )
                for r in rows
            ]
        except psycopg.Error as exc:
            logger.warning(
                "PG17 code_files query failed for domain '%s' (%s): %s",
                domain_id,
                type(exc).__name__,
                exc,
            )
            raise RepositoryQueryError(
                f"PG17 code_files query failed for domain '{domain_id}': {exc}"
            ) from exc
        except Exception as exc:
            logger.warning(
                "PG17 code_files query failed for domain '%s' (%s): %s",
                domain_id,
                type(exc).__name__,
                exc,
            )
            return []

    def _query_pg_ast_symbols(
        self,
        principal: PrincipalContext,
        domain_id: str,
        symbol_ids: list[UUID] | None = None,
    ) -> list[ASTSymbolRecord]:
        try:
            with self._pg_tx(principal) as conn:
                if symbol_ids:
                    rows = conn.execute(
                        """
                        SELECT symbol_id, file_id, domain_id, qualified_name, symbol_kind,
                               start_line, end_line, signature_skeleton, contextual_summary,
                               allowed_scopes, repo_id, repo_qualified_id, bare_name
                        FROM ast_symbols
                        WHERE domain_id = %s
                          AND symbol_id = ANY(%s)
                        ORDER BY qualified_name, start_line
                        """,
                        (domain_id, symbol_ids),
                    ).fetchall()
                else:
                    rows = conn.execute(
                        """
                        SELECT symbol_id, file_id, domain_id, qualified_name, symbol_kind,
                               start_line, end_line, signature_skeleton, contextual_summary,
                               allowed_scopes, repo_id, repo_qualified_id, bare_name
                        FROM ast_symbols
                        WHERE domain_id = %s
                        ORDER BY qualified_name, start_line
                        """,
                        (domain_id,),
                    ).fetchall()
            return [
                ASTSymbolRecord(
                    symbol_id=UUID(str(r[0])),
                    file_id=UUID(str(r[1])),
                    domain_id=str(r[2]),
                    qualified_name=str(r[3]),
                    symbol_kind=str(r[4]),
                    start_line=int(str(r[5])),
                    end_line=int(str(r[6])),
                    signature_skeleton=str(r[7]),
                    contextual_summary=str(r[8]),
                    allowed_scopes=[str(s) for s in r[9]]
                    if isinstance(r[9], (list, tuple))
                    else [],
                    embedding=[],
                    repo_id=UUID(str(r[10])) if r[10] is not None else None,
                    repo_qualified_id=str(r[11]) if r[11] is not None else None,
                    bare_name=str(r[12]) if r[12] is not None else None,
                    tenant_id=principal.tenant_id,
                )
                for r in rows
            ]
        except psycopg.Error as exc:
            logger.warning(
                "PG17 ast_symbols query failed for domain '%s' (%s): %s",
                domain_id,
                type(exc).__name__,
                exc,
            )
            raise RepositoryQueryError(
                f"PG17 ast_symbols query failed for domain '{domain_id}': {exc}"
            ) from exc
        except Exception as exc:
            logger.warning(
                "PG17 ast_symbols query failed for domain '%s' (%s): %s",
                domain_id,
                type(exc).__name__,
                exc,
            )
            return []

    def _query_pg_ast_edges(
        self, principal: PrincipalContext, domain_id: str
    ) -> list[ASTEdgeRecord]:
        try:
            with self._pg_tx(principal) as conn:
                rows = conn.execute(
                    """
                    SELECT edge_id, domain_id, source_symbol_id, target_qualified_name,
                           target_symbol_id, edge_kind, allowed_scopes,
                           target_repo_qualified_id, is_cross_repo
                    FROM ast_edges
                    WHERE domain_id = %s
                    """,
                    (domain_id,),
                ).fetchall()
            return [
                ASTEdgeRecord(
                    edge_id=UUID(str(r[0])),
                    domain_id=str(r[1]),
                    source_symbol_id=UUID(str(r[2])),
                    target_qualified_name=str(r[3]),
                    target_symbol_id=UUID(str(r[4])) if r[4] is not None else None,
                    edge_kind=str(r[5]),
                    allowed_scopes=[str(s) for s in r[6]]
                    if isinstance(r[6], (list, tuple))
                    else [],
                    target_repo_qualified_id=str(r[7]) if r[7] is not None else None,
                    is_cross_repo=bool(r[8]),
                    tenant_id=principal.tenant_id,
                )
                for r in rows
            ]
        except psycopg.Error as exc:
            logger.warning(
                "PG17 ast_edges query failed for domain '%s' (%s): %s",
                domain_id,
                type(exc).__name__,
                exc,
            )
            raise RepositoryQueryError(
                f"PG17 ast_edges query failed for domain '{domain_id}': {exc}"
            ) from exc
        except Exception as exc:
            logger.warning(
                "PG17 ast_edges query failed for domain '%s' (%s): %s",
                domain_id,
                type(exc).__name__,
                exc,
            )
            return []

    def _query_pg_ast_edges_for_symbols(
        self,
        principal: PrincipalContext,
        domain_id: str,
        source_symbol_ids: Sequence[UUID],
        *,
        edge_kinds: Sequence[str] | None = None,
        include_target_matches: bool = False,
    ) -> list[ASTEdgeRecord]:
        clean_ids = list(dict.fromkeys(UUID(str(sid)) for sid in source_symbol_ids))
        if not clean_ids:
            return []
        clean_kinds = [str(k).strip() for k in (edge_kinds or ()) if str(k).strip()]
        kind_clause = "AND edge_kind = ANY(%s::text[])" if clean_kinds else ""
        cols = (
            "edge_id, domain_id, source_symbol_id, target_qualified_name, "
            "target_symbol_id, edge_kind, allowed_scopes, "
            "target_repo_qualified_id, is_cross_repo"
        )
        if include_target_matches:
            sql = f"""
                SELECT {cols}
                FROM ast_edges
                WHERE domain_id = %s
                  AND source_symbol_id = ANY(%s::uuid[])
                  {kind_clause}
                UNION
                SELECT {cols}
                FROM ast_edges
                WHERE domain_id = %s
                  AND target_symbol_id = ANY(%s::uuid[])
                  {kind_clause}
            """
            params: tuple[Any, ...] = (
                (domain_id, clean_ids, clean_kinds, domain_id, clean_ids, clean_kinds)
                if clean_kinds
                else (domain_id, clean_ids, domain_id, clean_ids)
            )
        else:
            sql = f"""
                SELECT {cols}
                FROM ast_edges
                WHERE domain_id = %s
                  AND source_symbol_id = ANY(%s::uuid[])
                  {kind_clause}
            """
            params = (domain_id, clean_ids, clean_kinds) if clean_kinds else (domain_id, clean_ids)
        try:
            with self._pg_tx(principal) as conn:
                rows = conn.execute(sql, params).fetchall()
            return [
                ASTEdgeRecord(
                    edge_id=UUID(str(r[0])),
                    domain_id=str(r[1]),
                    source_symbol_id=UUID(str(r[2])),
                    target_qualified_name=str(r[3]),
                    target_symbol_id=UUID(str(r[4])) if r[4] is not None else None,
                    edge_kind=str(r[5]),
                    allowed_scopes=[str(s) for s in r[6]]
                    if isinstance(r[6], (list, tuple))
                    else [],
                    target_repo_qualified_id=str(r[7]) if r[7] is not None else None,
                    is_cross_repo=bool(r[8]),
                    tenant_id=principal.tenant_id,
                )
                for r in rows
            ]
        except psycopg.Error as exc:
            logger.warning(
                "PG17 filtered ast_edges query failed for domain '%s' (%s): %s",
                domain_id,
                type(exc).__name__,
                exc,
            )
            raise RepositoryQueryError(
                f"PG17 filtered ast_edges query failed for domain '{domain_id}': {exc}"
            ) from exc
        except Exception as exc:
            logger.warning(
                "PG17 filtered ast_edges query failed for domain '%s' (%s): %s",
                domain_id,
                type(exc).__name__,
                exc,
            )
            return []

    def _query_pg_doc_chunks(
        self,
        principal: PrincipalContext,
        domain_id: str,
        market_scope: DocumentScope | None = None,
        include_stale: bool = False,
        chunk_ids: list[UUID] | None = None,
        max_rows: int = 5000,
    ) -> list[DocChunkRecord]:
        try:
            with self._pg_tx(principal) as conn:
                query = """
                    SELECT chunk_id, domain_id, doc_id, doc_title, source_uri,
                           market_scope, published_date, authority_weight, section_heading,
                           contextual_header, verbatim_content, metadata_json, allowed_scopes,
                           source_type, version_str, is_stale, stale_reason, chunk_ordinal
                    FROM doc_chunks
                    WHERE domain_id = %s
                """
                params: list[object] = [domain_id]
                if chunk_ids is not None:
                    if not chunk_ids:
                        return []
                    query += " AND chunk_id = ANY(%s)"
                    params.append(chunk_ids)
                if not include_stale:
                    query += " AND is_stale = FALSE"
                if market_scope is not None:
                    mkt_val = (
                        market_scope.value if hasattr(market_scope, "value") else str(market_scope)
                    )
                    query += " AND (market_scope = %s OR market_scope IS NULL)"
                    params.append(mkt_val)
                if chunk_ids is None:
                    query += " ORDER BY chunk_id LIMIT %s"
                    params.append(max(1, int(max_rows)))
                rows = conn.execute(query, tuple(params)).fetchall()
            out: list[DocChunkRecord] = []
            for r in rows:
                raw_meta = r[11]
                meta_dict = (
                    json.loads(raw_meta)
                    if isinstance(raw_meta, str)
                    else (dict(raw_meta) if isinstance(raw_meta, dict) else {})
                )
                pub_d = r[6]
                if isinstance(pub_d, str):
                    pub_d = datetime.date.fromisoformat(pub_d)
                elif not isinstance(pub_d, datetime.date):
                    pub_d = None
                out.append(
                    DocChunkRecord(
                        chunk_id=UUID(str(r[0])),
                        domain_id=str(r[1]),
                        doc_id=str(r[2]),
                        doc_title=str(r[3]),
                        source_uri=str(r[4]),
                        market_scope=_deserialize_pg_market_scope(r[5]),
                        published_date=pub_d,
                        authority_weight=float(str(r[7])),
                        section_heading=str(r[8]),
                        contextual_header=str(r[9]),
                        verbatim_content=str(r[10]),
                        metadata_json=meta_dict,
                        allowed_scopes=[str(s) for s in r[12]]
                        if isinstance(r[12], (list, tuple))
                        else [],
                        embedding=[],
                        source_type=str(r[13]) if r[13] is not None else "enterprise_doc",
                        version_str=str(r[14]) if r[14] is not None else "1",
                        is_stale=bool(r[15]),
                        stale_reason=str(r[16]) if r[16] is not None else None,
                        chunk_ordinal=int(str(r[17])) if len(r) > 17 and r[17] is not None else 0,
                        tenant_id=principal.tenant_id,
                    )
                )
            return out
        except psycopg.Error as exc:
            logger.warning(
                "PG17 doc_chunks query failed for domain '%s' (%s): %s",
                domain_id,
                type(exc).__name__,
                exc,
            )
            raise RepositoryQueryError(
                f"PG17 doc_chunks query failed for domain '{domain_id}': {exc}"
            ) from exc
        except Exception as exc:
            logger.warning(
                "PG17 doc_chunks query failed for domain '%s' (%s): %s",
                domain_id,
                type(exc).__name__,
                exc,
            )
            return []

    def _row_to_symbol_and_file(
        self,
        row: tuple[object, ...],
        *,
        tenant_id: UUID = DEFAULT_TENANT_ID,
    ) -> tuple[ASTSymbolRecord, CodeFileRecord]:
        sym = ASTSymbolRecord(
            symbol_id=UUID(str(row[0])),
            file_id=UUID(str(row[1])),
            domain_id=str(row[2]),
            qualified_name=str(row[3]),
            symbol_kind=str(row[4]),
            start_line=int(str(row[5])),
            end_line=int(str(row[6])),
            signature_skeleton=str(row[7]),
            contextual_summary=str(row[8]),
            allowed_scopes=[str(s) for s in row[9]] if isinstance(row[9], (list, tuple)) else [],
            embedding=[],
            repo_id=UUID(str(row[10])) if row[10] is not None else None,
            repo_qualified_id=str(row[11]) if row[11] is not None else None,
            bare_name=str(row[12]) if row[12] is not None else None,
            tenant_id=tenant_id,
        )
        cf = CodeFileRecord(
            file_id=UUID(str(row[13])),
            domain_id=str(row[14]),
            repo_name=str(row[15]),
            file_path=str(row[16]),
            git_commit_sha=str(row[17]),
            git_blob_sha=str(row[18]),
            language=str(row[19]),
            allowed_scopes=(
                [str(s) for s in row[20]] if isinstance(row[20], (list, tuple)) else []
            ),
            raw_content=str(row[21]),
            line_count=int(str(row[22])),
            repo_id=UUID(str(row[23])) if row[23] is not None else None,
            tenant_id=tenant_id,
        )
        return sym, cf

    def traverse_1hop_neighborhood(
        self,
        principal: PrincipalContext,
        domain_id: str,
        focus_symbol_id: UUID | str,
        max_direct_callers: int = 3,
    ) -> list[ASTNeighborhoodRecord]:
        if not self._use_pg17():
            if hasattr(self._repo, "traverse_1hop_neighborhood"):
                try:
                    res: list[ASTNeighborhoodRecord] = self._repo.traverse_1hop_neighborhood(
                        principal, domain_id, focus_symbol_id, max_direct_callers
                    )
                    return res
                except Exception as exc:
                    logger.debug(
                        "In-memory traverse_1hop_neighborhood fallback (%s): %s",
                        type(exc).__name__,
                        exc,
                    )
            return []

        focus_uuid = UUID(str(focus_symbol_id))
        try:
            with self._pg_tx(principal) as conn:
                focus_row = conn.execute(
                    """
                    SELECT s.symbol_id, s.file_id, s.qualified_name,
                           s.repo_qualified_id, f.repo_name
                    FROM ast_symbols s
                    JOIN code_files f ON s.file_id = f.file_id
                    WHERE s.domain_id = %s AND s.symbol_id = %s
                    """,
                    (domain_id, focus_uuid),
                ).fetchone()
                if focus_row is None:
                    return []
                focus_file_id = UUID(str(focus_row[1]))
                focus_qn = str(focus_row[2])
                focus_rqid = (
                    str(focus_row[3]) if focus_row[3] is not None else f"{focus_row[4]}::{focus_qn}"
                )
                focus_repo = str(focus_row[4])

                out_rows = conn.execute(
                    """
                    SELECT DISTINCT ON (ts.symbol_id, e.edge_kind)
                           ts.symbol_id, ts.file_id, ts.domain_id, ts.qualified_name,
                           ts.symbol_kind, ts.start_line, ts.end_line, ts.signature_skeleton,
                           ts.contextual_summary, ts.allowed_scopes, ts.repo_id,
                           ts.repo_qualified_id, ts.bare_name,
                           tf.file_id, tf.domain_id, tf.repo_name, tf.file_path, tf.git_commit_sha,
                           tf.git_blob_sha, tf.language, tf.allowed_scopes, tf.raw_content,
                           tf.line_count, tf.repo_id,
                           e.edge_kind
                    FROM ast_edges e
                    JOIN ast_symbols ts ON ts.domain_id = e.domain_id AND (
                        e.target_symbol_id = ts.symbol_id
                        OR (
                            e.target_symbol_id IS NULL AND e.is_cross_repo = TRUE
                            AND (
                                ts.repo_qualified_id = e.target_repo_qualified_id
                                OR ts.qualified_name = e.target_qualified_name
                            )
                        )
                        OR (
                            e.target_symbol_id IS NULL AND e.is_cross_repo = FALSE
                            AND (
                                ts.qualified_name = ltrim(e.target_qualified_name, '.')
                                OR ts.qualified_name
                                    LIKE '%%.' || ltrim(e.target_qualified_name, '.')
                            )
                        )
                    )
                    JOIN code_files tf ON ts.file_id = tf.file_id
                    WHERE e.domain_id = %s
                      AND e.source_symbol_id = %s
                      AND ts.symbol_id <> %s
                      AND (
                          e.edge_kind IN (
                              'USES_TYPE', 'IMPORTS', 'INHERITS',
                              'PROVISIONED_BY', 'DISPATCHES', 'SELECTS', 'DOCUMENTS_COMPONENT',
                              'OWNED_BY_TEAM', 'PART_OF_SYSTEM',
                              'PUBLISHES_EVENT', 'SUBSCRIBES_EVENT', 'READS_TABLE',
                              'WRITES_TABLE', 'RENDERS_TEMPLATE', 'IMPLEMENTS_SPEC',
                              'IMPLEMENTS_ISSUE', 'BINDS_SERVICE_ACCOUNT', 'ACCESSES_SECRET'
                          )
                          OR (
                              e.edge_kind = 'CALLS'
                              AND (e.is_cross_repo = TRUE OR tf.file_id = %s)
                          )
                      )
                      AND (e.is_cross_repo = TRUE OR tf.repo_name = %s)
                    """,
                    (domain_id, focus_uuid, focus_uuid, focus_file_id, focus_repo),
                ).fetchall()

                in_rows = conn.execute(
                    """
                    SELECT DISTINCT ON (ss.symbol_id, e.edge_kind)
                           ss.symbol_id, ss.file_id, ss.domain_id, ss.qualified_name,
                           ss.symbol_kind, ss.start_line, ss.end_line, ss.signature_skeleton,
                           ss.contextual_summary, ss.allowed_scopes, ss.repo_id,
                           ss.repo_qualified_id, ss.bare_name,
                           sf.file_id, sf.domain_id, sf.repo_name, sf.file_path, sf.git_commit_sha,
                           sf.git_blob_sha, sf.language, sf.allowed_scopes, sf.raw_content,
                           sf.line_count, sf.repo_id,
                           e.edge_kind
                    FROM ast_edges e
                    JOIN ast_symbols ss ON e.source_symbol_id = ss.symbol_id
                    JOIN code_files sf ON ss.file_id = sf.file_id
                    WHERE e.domain_id = %s
                      AND ss.symbol_id <> %s
                      AND (
                          e.edge_kind = 'CALLS'
                          OR (
                              e.is_cross_repo = TRUE
                              AND e.edge_kind IN (
                                  'CALLS', 'USES_TYPE', 'PROVISIONED_BY', 'DOCUMENTS_COMPONENT',
                                  'PUBLISHES_EVENT', 'SUBSCRIBES_EVENT', 'READS_TABLE',
                                  'WRITES_TABLE', 'RENDERS_TEMPLATE', 'IMPLEMENTS_SPEC',
                                  'IMPLEMENTS_ISSUE', 'BINDS_SERVICE_ACCOUNT', 'ACCESSES_SECRET'
                              )
                          )
                      )
                      AND (
                          e.target_symbol_id = %s
                          OR (e.is_cross_repo = TRUE AND e.target_repo_qualified_id = %s)
                          OR e.target_qualified_name = %s
                      )
                      AND (e.is_cross_repo = TRUE OR sf.repo_name = %s)
                    LIMIT %s
                    """,
                    (
                        domain_id,
                        focus_uuid,
                        focus_uuid,
                        focus_rqid,
                        focus_qn,
                        focus_repo,
                        max(max_direct_callers * 4, 20),
                    ),
                ).fetchall()

                test_rows = conn.execute(
                    """
                    SELECT ts.symbol_id, ts.file_id, ts.domain_id, ts.qualified_name,
                           ts.symbol_kind, ts.start_line, ts.end_line, ts.signature_skeleton,
                           ts.contextual_summary, ts.allowed_scopes, ts.repo_id,
                           ts.repo_qualified_id, ts.bare_name,
                           tf.file_id, tf.domain_id, tf.repo_name, tf.file_path, tf.git_commit_sha,
                           tf.git_blob_sha, tf.language, tf.allowed_scopes, tf.raw_content,
                           tf.line_count, tf.repo_id,
                           e.edge_kind
                    FROM ast_edges e
                    JOIN ast_symbols ts ON (
                        e.target_symbol_id = ts.symbol_id
                        OR (e.source_symbol_id = ts.symbol_id AND e.target_symbol_id = %s)
                    )
                    JOIN code_files tf ON ts.file_id = tf.file_id
                    WHERE e.domain_id = %s
                      AND e.edge_kind = 'TESTED_BY'
                      AND (e.source_symbol_id = %s OR e.target_symbol_id = %s)
                      AND ts.symbol_id <> %s
                      AND tf.repo_name = %s
                    LIMIT 3
                    """,
                    (focus_uuid, domain_id, focus_uuid, focus_uuid, focus_uuid, focus_repo),
                ).fetchall()

            neighbors: list[ASTNeighborhoodRecord] = []
            for row in out_rows:
                sym, cf = self._row_to_symbol_and_file(row[:-1], tenant_id=principal.tenant_id)
                neighbors.append(
                    ASTNeighborhoodRecord(
                        symbol=sym,
                        file=cf,
                        edge_kind=str(row[-1]),
                        intent_role="imported_type",
                        depth=1,
                    )
                )
            for row in in_rows:
                sym, cf = self._row_to_symbol_and_file(row[:-1], tenant_id=principal.tenant_id)
                neighbors.append(
                    ASTNeighborhoodRecord(
                        symbol=sym,
                        file=cf,
                        edge_kind=str(row[-1]),
                        intent_role="direct_caller",
                        depth=1,
                    )
                )
            for row in test_rows:
                sym, cf = self._row_to_symbol_and_file(row[:-1], tenant_id=principal.tenant_id)
                neighbors.append(
                    ASTNeighborhoodRecord(
                        symbol=sym,
                        file=cf,
                        edge_kind="TESTED_BY",
                        intent_role="test_fixture",
                        depth=1,
                    )
                )
            return neighbors
        except Exception as exc:
            logger.warning(
                "PG17 traverse_1hop_neighborhood failed (%s): %s",
                type(exc).__name__,
                exc,
            )
            return []

    def list_visible_code_files(
        self, principal: PrincipalContext, domain_id: str
    ) -> list[CodeFileRecord]:
        epoch = _DOMAIN_SYNC_EPOCHS.get((principal.tenant_id, domain_id), 0)
        inst_cache_key = (
            principal.tenant_id,
            tuple(sorted(set(principal.allowed_scopes))),
            domain_id,
            epoch,
        )
        if inst_cache_key in self._files_cache:
            return list(self._files_cache[inst_cache_key])
        if not self._use_pg17() and hasattr(self._repo, "list_visible_code_files"):
            try:
                result = self._repo.list_visible_code_files(principal, domain_id)
                if isinstance(result, list) and (
                    result or self._has_in_memory_domain_records(domain_id)
                ):
                    typed_res = list(result)
                    self._files_cache[inst_cache_key] = typed_res
                    return list(typed_res)
            except TypeError as exc:
                logger.debug(
                    "In-memory list_visible_code_files fallback (%s): %s",
                    type(exc).__name__,
                    exc,
                )
        pg_files = self._query_pg_code_files(principal, domain_id)
        self._files_cache[inst_cache_key] = pg_files
        return list(pg_files)

    def list_visible_ast_symbols(
        self, principal: PrincipalContext, domain_id: str
    ) -> list[ASTSymbolRecord]:
        epoch = _DOMAIN_SYNC_EPOCHS.get((principal.tenant_id, domain_id), 0)
        inst_cache_key = (
            principal.tenant_id,
            tuple(sorted(set(principal.allowed_scopes))),
            domain_id,
            epoch,
        )
        if inst_cache_key in self._symbols_cache:
            return list(self._symbols_cache[inst_cache_key])
        if not self._use_pg17() and hasattr(self._repo, "list_visible_ast_symbols"):
            try:
                result = self._repo.list_visible_ast_symbols(principal, domain_id)
                if isinstance(result, list) and (
                    result or self._has_in_memory_domain_records(domain_id)
                ):
                    typed_res = list(result)
                    self._symbols_cache[inst_cache_key] = typed_res
                    return list(typed_res)
            except TypeError as exc:
                logger.debug(
                    "In-memory list_visible_ast_symbols fallback (%s): %s",
                    type(exc).__name__,
                    exc,
                )
        pg_syms = self._query_pg_ast_symbols(principal, domain_id)
        self._symbols_cache[inst_cache_key] = pg_syms
        return list(pg_syms)

    def list_visible_ast_edges(
        self, principal: PrincipalContext, domain_id: str
    ) -> list[ASTEdgeRecord]:
        epoch = _DOMAIN_SYNC_EPOCHS.get((principal.tenant_id, domain_id), 0)
        inst_cache_key = (
            principal.tenant_id,
            tuple(sorted(set(principal.allowed_scopes))),
            domain_id,
            epoch,
        )
        if inst_cache_key in self._edges_cache:
            return list(self._edges_cache[inst_cache_key])
        if not self._use_pg17() and hasattr(self._repo, "list_visible_ast_edges"):
            try:
                result = self._repo.list_visible_ast_edges(principal, domain_id)
                if isinstance(result, list) and (
                    result or self._has_in_memory_domain_records(domain_id)
                ):
                    typed_res = list(result)
                    self._edges_cache[inst_cache_key] = typed_res
                    return list(typed_res)
            except TypeError as exc:
                logger.debug(
                    "In-memory list_visible_ast_edges fallback (%s): %s",
                    type(exc).__name__,
                    exc,
                )
        pg_edges = self._query_pg_ast_edges(principal, domain_id)
        self._edges_cache[inst_cache_key] = pg_edges
        return list(pg_edges)

    def list_visible_ast_edges_for_symbols(
        self,
        principal: PrincipalContext,
        domain_id: str,
        source_symbol_ids: Sequence[UUID],
        *,
        edge_kinds: Sequence[str] | None = None,
        include_target_matches: bool = False,
    ) -> list[ASTEdgeRecord]:
        """Fetches ast_edges only for specific source (and optionally target) symbol_ids."""
        clean_ids = list(dict.fromkeys(UUID(str(sid)) for sid in source_symbol_ids))
        if not clean_ids:
            return []
        kind_set = {str(k).strip() for k in (edge_kinds or ()) if str(k).strip()}
        if not self._use_pg17() and hasattr(self._repo, "list_visible_ast_edges"):
            id_set = set(clean_ids)
            all_mem = self.list_visible_ast_edges(principal, domain_id)
            return [
                e
                for e in all_mem
                if (
                    e.source_symbol_id in id_set
                    or (include_target_matches and e.target_symbol_id in id_set)
                )
                and (not kind_set or e.edge_kind in kind_set)
            ]
        return self._query_pg_ast_edges_for_symbols(
            principal,
            domain_id,
            clean_ids,
            edge_kinds=list(kind_set) or None,
            include_target_matches=include_target_matches,
        )

    def list_visible_doc_chunks(
        self,
        principal: PrincipalContext,
        domain_id: str,
        market_scope: DocumentScope | None = None,
        include_stale: bool = False,
    ) -> list[DocChunkRecord]:
        mkt_key = market_scope.value if market_scope is not None else None
        epoch = _DOMAIN_SYNC_EPOCHS.get((principal.tenant_id, domain_id), 0)
        cache_key = (
            principal.tenant_id,
            tuple(sorted(set(principal.allowed_scopes))),
            domain_id,
            mkt_key,
            include_stale,
            epoch,
        )
        if cache_key in self._chunks_cache:
            return list(self._chunks_cache[cache_key])
        if not self._use_pg17() and hasattr(self._repo, "list_visible_doc_chunks"):
            try:
                if include_stale:
                    try:
                        result = self._repo.list_visible_doc_chunks(
                            principal, domain_id, market_scope, include_stale=True
                        )
                    except TypeError:
                        result = self._repo.list_visible_doc_chunks(
                            principal, domain_id, market_scope
                        )
                else:
                    result = self._repo.list_visible_doc_chunks(principal, domain_id, market_scope)
                if isinstance(result, list) and (
                    result or self._has_in_memory_domain_records(domain_id)
                ):
                    typed_res = (
                        list(result)
                        if include_stale
                        else [c for c in result if not getattr(c, "is_stale", False)]
                    )
                    self._chunks_cache[cache_key] = typed_res
                    return list(typed_res)
            except TypeError as exc:
                logger.debug(
                    "In-memory list_visible_doc_chunks fallback (%s): %s",
                    type(exc).__name__,
                    exc,
                )
        pg_chunks = self._query_pg_doc_chunks(
            principal,
            domain_id,
            market_scope=market_scope,
            include_stale=include_stale,
        )
        self._chunks_cache[cache_key] = pg_chunks
        return list(pg_chunks)

    def has_visible_doc_chunks(
        self,
        principal: PrincipalContext,
        domain_id: str,
        *,
        include_stale: bool = False,
    ) -> bool:
        """O(1) existence check for visible doc_chunks without loading rows into RAM."""
        if not self._use_pg17():
            if hasattr(self._repo, "count_visible_doc_chunks"):
                res = self._repo.count_visible_doc_chunks(principal, domain_id)
                if isinstance(res, tuple) and len(res) == 2:
                    return (int(res[0]) + (int(res[1]) if include_stale else 0)) > 0
            return bool(
                self.list_visible_doc_chunks(principal, domain_id, include_stale=include_stale)
            )
        try:
            with self._pg_tx(principal) as conn:
                sql = "SELECT EXISTS (SELECT 1 FROM doc_chunks WHERE domain_id = %s"
                if not include_stale:
                    sql += " AND is_stale = FALSE"
                sql += ");"
                row = conn.execute(sql, (domain_id,)).fetchone()
                return bool(row and row[0])
        except psycopg.Error as exc:
            logger.warning(
                "PG17 has_visible_doc_chunks failed for '%s' (%s): %s",
                domain_id,
                type(exc).__name__,
                exc,
            )
            raise RepositoryQueryError(
                f"PG17 has_visible_doc_chunks failed for domain '{domain_id}': {exc}"
            ) from exc

    def count_visible_doc_chunks(
        self,
        principal: PrincipalContext,
        domain_id: str,
        *,
        max_scan_rows: int | None = None,
    ) -> tuple[int, int]:
        """Returns (visible_non_stale_count, stale_count) under RLS without row cap truncation."""
        if not self._use_pg17():
            if hasattr(self._repo, "count_visible_doc_chunks"):
                try:
                    res = self._repo.count_visible_doc_chunks(
                        principal, domain_id, max_scan_rows=max_scan_rows
                    )
                except TypeError:
                    res = self._repo.count_visible_doc_chunks(principal, domain_id)
                if isinstance(res, tuple) and len(res) == 2:
                    return int(res[0]), int(res[1])
            if self._has_in_memory_domain_records(domain_id) or hasattr(
                self._repo, "list_visible_doc_chunks"
            ):
                all_c = self.list_visible_doc_chunks(principal, domain_id, include_stale=True)
                if max_scan_rows is not None and max_scan_rows > 0:
                    all_c = all_c[: int(max_scan_rows)]
                stale_c = sum(1 for c in all_c if bool(getattr(c, "is_stale", False)))
                return len(all_c) - stale_c, stale_c
        try:
            with self._pg_tx(principal) as conn:
                if max_scan_rows is not None and max_scan_rows > 0:
                    row = conn.execute(
                        """
                        SELECT
                            COUNT(*) FILTER (WHERE is_stale = FALSE),
                            COUNT(*) FILTER (WHERE is_stale = TRUE)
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
                            COUNT(*) FILTER (WHERE is_stale = FALSE),
                            COUNT(*) FILTER (WHERE is_stale = TRUE)
                        FROM doc_chunks
                        WHERE domain_id = %s;
                        """,
                        (domain_id,),
                    ).fetchone()
            if row is not None:
                return int(str(row[0] or 0)), int(str(row[1] or 0))
            return 0, 0
        except psycopg.Error as exc:
            logger.warning(
                "PG17 count_visible_doc_chunks failed for '%s' (%s): %s",
                domain_id,
                type(exc).__name__,
                exc,
            )
            raise RepositoryQueryError(
                f"PG17 count_visible_doc_chunks failed for domain '{domain_id}': {exc}"
            ) from exc
