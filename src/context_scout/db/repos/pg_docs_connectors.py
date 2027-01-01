"""PostgreSQL RLS repository mixin: Confluence, Jira, doc_chunks hybrid RRF, and watermarks."""

from __future__ import annotations

import json
import logging
from typing import Any, cast
from uuid import UUID

from psycopg import Connection

from context_scout.db.repos.pg_doc_chunks_search import _PgDocChunksSearchMixin
from context_scout.db.repos.pg_lexical_bm25 import (
    sync_lexical_scopes_for_doc_id,
    sync_lexical_stale_for_doc_ids,
)
from context_scout.db.repos.types_and_helpers import (
    _as_dt,
    _as_opt_dt,
)
from context_scout.db.schema import (
    ConfluencePageRecord,
    ConnectorWatermarkRecord,
    JiraIssueRecord,
)

logger = logging.getLogger(__name__)


class _PgDocsAndConnectorsMixin(_PgDocChunksSearchMixin):
    def insert_confluence_page(
        self, conn: Connection[tuple[object, ...]], record: ConfluencePageRecord
    ) -> None:
        conn.execute(
            """
            INSERT INTO confluence_pages (
                page_id, tenant_id, domain_id, confluence_page_id, space_key,
                title, version_number, author_username, source_url,
                allowed_scopes, last_modified_at, indexed_at,
                status, is_deleted
            )
            VALUES (
                %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s,
                COALESCE(%s, NOW()), 'current', FALSE
            )
            ON CONFLICT (tenant_id, domain_id, confluence_page_id) DO UPDATE SET
                space_key = EXCLUDED.space_key,
                title = EXCLUDED.title,
                version_number = EXCLUDED.version_number,
                author_username = EXCLUDED.author_username,
                source_url = EXCLUDED.source_url,
                allowed_scopes = EXCLUDED.allowed_scopes,
                last_modified_at = EXCLUDED.last_modified_at,
                indexed_at = NOW(),
                status = 'current',
                is_deleted = FALSE;
            """,
            (
                record.page_id,
                record.tenant_id,
                record.domain_id,
                record.confluence_page_id,
                record.space_key,
                record.title,
                record.version_number,
                record.author_username,
                record.source_url,
                record.allowed_scopes,
                record.last_modified_at,
                record.indexed_at,
            ),
        )

    def get_confluence_page(
        self,
        conn: Connection[tuple[object, ...]],
        domain_id: str,
        confluence_page_id: str,
        include_deleted: bool = False,
    ) -> ConfluencePageRecord | None:
        query = """
            SELECT page_id, domain_id, confluence_page_id, space_key,
                   title, version_number, author_username, source_url,
                   allowed_scopes, last_modified_at, indexed_at
            FROM confluence_pages
            WHERE domain_id = %s AND confluence_page_id = %s
        """
        if not include_deleted:
            query += " AND NOT is_deleted"
        query += ";"
        row = conn.execute(query, (domain_id, confluence_page_id)).fetchone()
        if not row:
            return None
        return ConfluencePageRecord(
            page_id=UUID(str(row[0])),
            domain_id=str(row[1]),
            confluence_page_id=str(row[2]),
            space_key=str(row[3]),
            title=str(row[4]),
            version_number=int(str(row[5])),
            author_username=str(row[6]),
            source_url=str(row[7]),
            allowed_scopes=[str(s) for s in row[8]] if isinstance(row[8], list) else [],
            last_modified_at=_as_dt(row[9]),
            indexed_at=_as_opt_dt(row[10]),
        )

    def list_confluence_pages(
        self,
        conn: Connection[tuple[object, ...]],
        domain_id: str,
        space_key: str | None = None,
        include_deleted: bool = False,
    ) -> list[ConfluencePageRecord]:
        query = """
            SELECT page_id, domain_id, confluence_page_id, space_key,
                   title, version_number, author_username, source_url,
                   allowed_scopes, last_modified_at, indexed_at
            FROM confluence_pages
            WHERE domain_id = %s
        """
        params: list[object] = [domain_id]
        if space_key:
            query += " AND space_key = %s"
            params.append(space_key)
        if not include_deleted:
            query += " AND NOT is_deleted"
        query += " ORDER BY title;"
        rows = conn.execute(query, tuple(params)).fetchall()
        return [
            ConfluencePageRecord(
                page_id=UUID(str(row[0])),
                domain_id=str(row[1]),
                confluence_page_id=str(row[2]),
                space_key=str(row[3]),
                title=str(row[4]),
                version_number=int(str(row[5])),
                author_username=str(row[6]),
                source_url=str(row[7]),
                allowed_scopes=[str(s) for s in row[8]] if isinstance(row[8], list) else [],
                last_modified_at=_as_dt(row[9]),
                indexed_at=_as_opt_dt(row[10]),
            )
            for row in rows
        ]

    def tombstone_confluence_pages(
        self,
        conn: Connection[tuple[object, ...]],
        domain_id: str,
        confluence_page_ids: list[str],
        reason: str = "Page deleted or archived in Confluence",
        status: str = "deleted",
    ) -> tuple[int, int]:
        """Soft-deletes Confluence pages and marks their active doc_chunks stale."""
        clean_ids = [pid for pid in confluence_page_ids if pid]
        if not clean_ids:
            return (0, 0)
        doc_ids = [f"confluence:{pid}" for pid in clean_ids]
        with conn.cursor() as cur:
            cur.execute(
                """
                UPDATE confluence_pages
                SET is_deleted = TRUE,
                    status = %s
                WHERE domain_id = %s
                  AND confluence_page_id = ANY(%s::text[])
                  AND (NOT is_deleted OR status <> %s);
                """,
                (status, domain_id, clean_ids, status),
            )
            pages_tombstoned = max(cur.rowcount or 0, 0)
            cur.execute(
                """
                UPDATE doc_chunks
                SET is_stale = TRUE,
                    stale_reason = %s
                WHERE domain_id = %s
                  AND doc_id = ANY(%s::text[])
                  AND NOT is_stale;
                """,
                (reason, domain_id, doc_ids),
            )
            chunks_flagged = max(cur.rowcount or 0, 0)
            cur.execute(
                """
                DELETE FROM doc_summaries
                WHERE domain_id = %s AND doc_id = ANY(%s::text[]);
                """,
                (domain_id, doc_ids),
            )
            cur.execute(
                """
                DELETE FROM doc_entities
                WHERE domain_id = %s AND doc_id = ANY(%s::text[]);
                """,
                (domain_id, doc_ids),
            )
            cur.execute(
                """
                DELETE FROM doc_edges
                WHERE domain_id = %s
                  AND (src_doc_id = ANY(%s::text[]) OR dst_doc_id = ANY(%s::text[]));
                """,
                (domain_id, doc_ids, doc_ids),
            )
        sync_lexical_stale_for_doc_ids(conn, domain_id, doc_ids)
        from context_scout.whole_doc.sync_bridge import delete_whole_doc_records

        delete_whole_doc_records(conn, domain_id, doc_ids)
        return (pages_tombstoned, chunks_flagged)

    def update_confluence_allowed_scopes(
        self,
        conn: Connection[tuple[object, ...]],
        domain_id: str,
        confluence_page_id: str,
        allowed_scopes: list[str],
    ) -> int:
        """Synchronizes changed allowed_scopes across confluence_pages and active doc_chunks."""
        doc_id = f"confluence:{confluence_page_id}"
        clean_scopes = list(dict.fromkeys(str(s).strip() for s in allowed_scopes if str(s).strip()))
        with conn.cursor() as cur:
            cur.execute(
                """
                UPDATE confluence_pages
                SET allowed_scopes = %s
                WHERE domain_id = %s AND confluence_page_id = %s;
                """,
                (clean_scopes, domain_id, confluence_page_id),
            )
            cur.execute(
                """
                UPDATE doc_chunks
                SET allowed_scopes = %s
                WHERE domain_id = %s AND doc_id = %s AND NOT is_stale;
                """,
                (clean_scopes, domain_id, doc_id),
            )
            updated_cnt = max(cur.rowcount or 0, 0)
            if not clean_scopes:
                cur.execute(
                    "DELETE FROM doc_summaries WHERE domain_id = %s AND doc_id = %s;",
                    (domain_id, doc_id),
                )
                cur.execute(
                    "DELETE FROM doc_entities WHERE domain_id = %s AND doc_id = %s;",
                    (domain_id, doc_id),
                )
                cur.execute(
                    """
                    DELETE FROM doc_edges
                    WHERE domain_id = %s AND (src_doc_id = %s OR dst_doc_id = %s);
                    """,
                    (domain_id, doc_id, doc_id),
                )
            else:
                cur.execute(
                    """
                    UPDATE doc_summaries
                    SET acl_allow_principals = %s
                    WHERE domain_id = %s AND doc_id = %s;
                    """,
                    (clean_scopes, domain_id, doc_id),
                )
                cur.execute(
                    """
                    UPDATE doc_entities
                    SET acl_allow_principals = %s
                    WHERE domain_id = %s AND doc_id = %s;
                    """,
                    (clean_scopes, domain_id, doc_id),
                )
                edge_rows = cur.execute(
                    """
                    SELECT src_doc_id, dst_doc_id, edge_kind
                    FROM doc_edges
                    WHERE domain_id = %s AND (src_doc_id = %s OR dst_doc_id = %s);
                    """,
                    (domain_id, doc_id, doc_id),
                ).fetchall()
                if edge_rows:
                    other_ids = list(
                        dict.fromkeys(
                            (str(r[1]) if str(r[0]) == doc_id else str(r[0]))
                            for r in edge_rows
                            if (str(r[1]) if str(r[0]) == doc_id else str(r[0])) != doc_id
                        )
                    )
                    scopes_by_doc: dict[str, set[str]] = {}
                    if other_ids:
                        for row_doc_id, row_scopes in cur.execute(
                            """
                            SELECT doc_id, allowed_scopes
                            FROM doc_chunks
                            WHERE domain_id = %s AND doc_id = ANY(%s::text[]) AND NOT is_stale;
                            """,
                            (domain_id, other_ids),
                        ).fetchall():
                            if isinstance(row_scopes, (list, tuple)):
                                scopes_by_doc.setdefault(str(row_doc_id), set()).update(
                                    str(s).strip() for s in row_scopes if str(s).strip()
                                )
                        missing_ids = [oid for oid in other_ids if oid not in scopes_by_doc]
                        if missing_ids:
                            for row_doc_id, row_scopes in cur.execute(
                                """
                                SELECT doc_id, allowed_scopes
                                FROM whole_documents
                                WHERE domain_id = %s AND doc_id = ANY(%s::text[]);
                                """,
                                (domain_id, missing_ids),
                            ).fetchall():
                                if isinstance(row_scopes, (list, tuple)):
                                    scopes_by_doc.setdefault(str(row_doc_id), set()).update(
                                        str(s).strip() for s in row_scopes if str(s).strip()
                                    )
                        missing_ids = [oid for oid in other_ids if oid not in scopes_by_doc]
                        if missing_ids:
                            for row_doc_id, row_scopes in cur.execute(
                                """
                                SELECT doc_id, acl_allow_principals
                                FROM doc_summaries
                                WHERE domain_id = %s AND doc_id = ANY(%s::text[]);
                                """,
                                (domain_id, missing_ids),
                            ).fetchall():
                                if isinstance(row_scopes, (list, tuple)):
                                    scopes_by_doc.setdefault(str(row_doc_id), set()).update(
                                        str(s).strip() for s in row_scopes if str(s).strip()
                                    )
                    clean_set = set(clean_scopes)
                    for src_id, dst_id, edge_kind in edge_rows:
                        src_s, dst_s, kind_s = str(src_id), str(dst_id), str(edge_kind)
                        other_id = dst_s if src_s == doc_id else src_s
                        other_set = (
                            clean_set if other_id == doc_id else scopes_by_doc.get(other_id, set())
                        )
                        intersected = sorted(clean_set & other_set)
                        if intersected:
                            cur.execute(
                                """
                                UPDATE doc_edges
                                SET acl_allow_principals = %s
                                WHERE domain_id = %s
                                  AND src_doc_id = %s
                                  AND dst_doc_id = %s
                                  AND edge_kind = %s;
                                """,
                                (intersected, domain_id, src_s, dst_s, kind_s),
                            )
                        else:
                            cur.execute(
                                """
                                DELETE FROM doc_edges
                                WHERE domain_id = %s
                                  AND src_doc_id = %s
                                  AND dst_doc_id = %s
                                  AND edge_kind = %s;
                                """,
                                (domain_id, src_s, dst_s, kind_s),
                            )
        sync_lexical_scopes_for_doc_id(conn, domain_id, doc_id, clean_scopes)
        from context_scout.whole_doc.sync_bridge import sync_whole_doc_allowed_scopes

        sync_whole_doc_allowed_scopes(conn, domain_id, doc_id, clean_scopes)
        return updated_cnt

    def insert_jira_issue(
        self, conn: Connection[tuple[object, ...]], record: JiraIssueRecord
    ) -> None:
        conn.execute(
            """
            INSERT INTO jira_issues (
                issue_id, tenant_id, domain_id, issue_key, project_key,
                summary, issue_type, status, resolution,
                assignee_username, source_url, allowed_scopes,
                updated_at, indexed_at,
                epic_key, parent_issue_key, linked_issues_json, linked_mrs_json
            )
            VALUES (
                %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, COALESCE(%s, NOW()),
                %s, %s, %s::jsonb, %s::jsonb
            )
            ON CONFLICT (tenant_id, domain_id, issue_key) DO UPDATE SET
                project_key = EXCLUDED.project_key,
                summary = EXCLUDED.summary,
                issue_type = EXCLUDED.issue_type,
                status = EXCLUDED.status,
                resolution = EXCLUDED.resolution,
                assignee_username = EXCLUDED.assignee_username,
                source_url = EXCLUDED.source_url,
                allowed_scopes = EXCLUDED.allowed_scopes,
                updated_at = EXCLUDED.updated_at,
                indexed_at = NOW(),
                epic_key = EXCLUDED.epic_key,
                parent_issue_key = EXCLUDED.parent_issue_key,
                linked_issues_json = EXCLUDED.linked_issues_json,
                linked_mrs_json = EXCLUDED.linked_mrs_json;
            """,
            (
                record.issue_id,
                record.tenant_id,
                record.domain_id,
                record.issue_key,
                record.project_key,
                record.summary,
                record.issue_type,
                record.status,
                record.resolution,
                record.assignee_username,
                record.source_url,
                record.allowed_scopes,
                record.updated_at,
                record.indexed_at,
                record.epic_key,
                record.parent_issue_key,
                json.dumps(record.linked_issues),
                json.dumps(record.linked_mrs),
            ),
        )

    @staticmethod
    def _row_to_jira_issue(row: tuple[object, ...]) -> JiraIssueRecord:
        linked_issues_raw = (
            row[13] if isinstance(row[13], list) else json.loads(str(row[13] or "[]"))
        )
        linked_mrs_raw = row[14] if isinstance(row[14], list) else json.loads(str(row[14] or "[]"))
        return JiraIssueRecord(
            issue_id=UUID(str(row[0])),
            domain_id=str(row[1]),
            issue_key=str(row[2]),
            project_key=str(row[3]),
            summary=str(row[4]),
            issue_type=str(row[5]),
            status=str(row[6]),
            resolution=str(row[7]) if row[7] is not None else None,
            assignee_username=str(row[8]) if row[8] is not None else None,
            source_url=str(row[9]),
            allowed_scopes=[str(s) for s in row[10]] if isinstance(row[10], list) else [],
            updated_at=_as_dt(row[11]),
            indexed_at=_as_opt_dt(row[12]),
            epic_key=str(row[15]) if row[15] is not None else None,
            parent_issue_key=str(row[16]) if row[16] is not None else None,
            linked_issues=[dict(item) for item in linked_issues_raw if isinstance(item, dict)],
            linked_mrs=[str(item) for item in linked_mrs_raw],
            tenant_id=UUID(str(row[17])),
        )

    def get_jira_issue(
        self, conn: Connection[tuple[object, ...]], domain_id: str, issue_key: str
    ) -> JiraIssueRecord | None:
        row = conn.execute(
            """
            SELECT issue_id, domain_id, issue_key, project_key,
                   summary, issue_type, status, resolution,
                   assignee_username, source_url, allowed_scopes,
                   updated_at, indexed_at,
                   linked_issues_json, linked_mrs_json,
                   epic_key, parent_issue_key, tenant_id
            FROM jira_issues
            WHERE domain_id = %s AND issue_key = %s;
            """,
            (domain_id, issue_key),
        ).fetchone()
        if not row:
            return None
        return self._row_to_jira_issue(row)

    def list_jira_issues(
        self, conn: Connection[tuple[object, ...]], domain_id: str, project_key: str | None = None
    ) -> list[JiraIssueRecord]:
        if project_key:
            rows = conn.execute(
                """
                SELECT issue_id, domain_id, issue_key, project_key,
                       summary, issue_type, status, resolution,
                       assignee_username, source_url, allowed_scopes,
                       updated_at, indexed_at,
                       linked_issues_json, linked_mrs_json,
                       epic_key, parent_issue_key, tenant_id
                FROM jira_issues
                WHERE domain_id = %s AND project_key = %s
                ORDER BY issue_key;
                """,
                (domain_id, project_key),
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT issue_id, domain_id, issue_key, project_key,
                       summary, issue_type, status, resolution,
                       assignee_username, source_url, allowed_scopes,
                       updated_at, indexed_at,
                       linked_issues_json, linked_mrs_json,
                       epic_key, parent_issue_key, tenant_id
                FROM jira_issues
                WHERE domain_id = %s
                ORDER BY issue_key;
                """,
                (domain_id,),
            ).fetchall()
        return [self._row_to_jira_issue(row) for row in rows]

    @staticmethod
    def _row_to_watermark(row: tuple[object, ...]) -> ConnectorWatermarkRecord:
        meta_raw = row[10] if isinstance(row[10], dict) else json.loads(str(row[10] or "{}"))
        tier_str = str(row[5] or "watermark")
        tier = cast(
            Any,
            tier_str
            if tier_str in {"webhook", "watermark", "reconcile", "bundle"}
            else "watermark",
        )
        return ConnectorWatermarkRecord(
            tenant_id=UUID(str(row[0])),
            domain_id=str(row[1]),
            source_id=str(row[2]),
            container_key=str(row[3]),
            watermark_cursor=str(row[4] or ""),
            sync_tier=tier,
            items_synced=int(str(row[6] or 0)),
            last_webhook_at=_as_opt_dt(row[7]),
            last_watermark_sync_at=_as_opt_dt(row[8]),
            last_reconciliation_at=_as_opt_dt(row[9]),
            metadata_json=dict(meta_raw),
            updated_at=_as_opt_dt(row[11]),
        )

    def upsert_connector_watermark(
        self,
        conn: Connection[tuple[object, ...]],
        record: ConnectorWatermarkRecord,
    ) -> None:
        conn.execute(
            """
            INSERT INTO connector_sync_watermarks (
                tenant_id, domain_id, source_id, container_key,
                watermark_cursor, sync_tier, items_synced,
                last_webhook_at, last_watermark_sync_at, last_reconciliation_at,
                metadata_json, updated_at
            )
            VALUES (
                %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s::jsonb, COALESCE(%s, NOW())
            )
            ON CONFLICT (tenant_id, domain_id, source_id, container_key) DO UPDATE SET
                watermark_cursor = CASE
                    WHEN EXCLUDED.watermark_cursor <> '' THEN EXCLUDED.watermark_cursor
                    ELSE connector_sync_watermarks.watermark_cursor
                END,
                sync_tier = EXCLUDED.sync_tier,
                items_synced = EXCLUDED.items_synced,
                last_webhook_at = COALESCE(
                    EXCLUDED.last_webhook_at,
                    connector_sync_watermarks.last_webhook_at
                ),
                last_watermark_sync_at = COALESCE(
                    EXCLUDED.last_watermark_sync_at,
                    connector_sync_watermarks.last_watermark_sync_at
                ),
                last_reconciliation_at = COALESCE(
                    EXCLUDED.last_reconciliation_at,
                    connector_sync_watermarks.last_reconciliation_at
                ),
                metadata_json = EXCLUDED.metadata_json,
                updated_at = NOW();
            """,
            (
                record.tenant_id,
                record.domain_id,
                record.source_id,
                record.container_key,
                record.watermark_cursor,
                record.sync_tier,
                record.items_synced,
                record.last_webhook_at,
                record.last_watermark_sync_at,
                record.last_reconciliation_at,
                json.dumps(record.metadata_json),
                record.updated_at,
            ),
        )

    def reset_connector_watermark(
        self,
        conn: Connection[tuple[object, ...]],
        record: ConnectorWatermarkRecord,
    ) -> None:
        """Unconditionally rewinds watermark_cursor (including to empty) after PITR."""
        conn.execute(
            """
            INSERT INTO connector_sync_watermarks (
                tenant_id, domain_id, source_id, container_key,
                watermark_cursor, sync_tier, items_synced,
                last_webhook_at, last_watermark_sync_at, last_reconciliation_at,
                metadata_json, updated_at
            )
            VALUES (
                %s, %s, %s, %s, %s, %s, %s, %s, %s, COALESCE(%s, NOW()), %s::jsonb, NOW()
            )
            ON CONFLICT (tenant_id, domain_id, source_id, container_key) DO UPDATE SET
                watermark_cursor = EXCLUDED.watermark_cursor,
                sync_tier = EXCLUDED.sync_tier,
                items_synced = EXCLUDED.items_synced,
                last_reconciliation_at = COALESCE(
                    EXCLUDED.last_reconciliation_at,
                    NOW()
                ),
                metadata_json = EXCLUDED.metadata_json,
                updated_at = NOW();
            """,
            (
                record.tenant_id,
                record.domain_id,
                record.source_id,
                record.container_key,
                record.watermark_cursor,
                record.sync_tier,
                record.items_synced,
                record.last_webhook_at,
                record.last_watermark_sync_at,
                record.last_reconciliation_at,
                json.dumps(record.metadata_json),
            ),
        )

    def get_connector_watermark(
        self,
        conn: Connection[tuple[object, ...]],
        domain_id: str,
        source_id: str,
        container_key: str,
    ) -> ConnectorWatermarkRecord | None:
        row = conn.execute(
            """
            SELECT tenant_id, domain_id, source_id, container_key,
                   watermark_cursor, sync_tier, items_synced,
                   last_webhook_at, last_watermark_sync_at, last_reconciliation_at,
                   metadata_json, updated_at
            FROM connector_sync_watermarks
            WHERE domain_id = %s AND source_id = %s AND container_key = %s;
            """,
            (domain_id, source_id, container_key),
        ).fetchone()
        return self._row_to_watermark(row) if row is not None else None

    def list_connector_watermarks(
        self,
        conn: Connection[tuple[object, ...]],
        domain_id: str,
        source_id: str | None = None,
    ) -> list[ConnectorWatermarkRecord]:
        if source_id:
            rows = conn.execute(
                """
                SELECT tenant_id, domain_id, source_id, container_key,
                       watermark_cursor, sync_tier, items_synced,
                       last_webhook_at, last_watermark_sync_at, last_reconciliation_at,
                       metadata_json, updated_at
                FROM connector_sync_watermarks
                WHERE domain_id = %s AND source_id = %s
                ORDER BY source_id, container_key;
                """,
                (domain_id, source_id),
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT tenant_id, domain_id, source_id, container_key,
                       watermark_cursor, sync_tier, items_synced,
                       last_webhook_at, last_watermark_sync_at, last_reconciliation_at,
                       metadata_json, updated_at
                FROM connector_sync_watermarks
                WHERE domain_id = %s
                ORDER BY source_id, container_key;
                """,
                (domain_id,),
            ).fetchall()
        return [self._row_to_watermark(row) for row in rows]
