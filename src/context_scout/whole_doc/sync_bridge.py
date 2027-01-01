"""Transactional whole-document sync bridge between `doc_chunks` and `whole_documents`.

All operations execute strictly inside the caller's `scout_app_user` (`NOBYPASSRLS`)
PostgreSQL 17 transaction under `FORCE ROW LEVEL SECURITY`. Never accepts or opens
`db_admin_url`.
"""

from __future__ import annotations

import hashlib
import logging
from collections import defaultdict
from collections.abc import Sequence
from typing import Any
from uuid import UUID

from context_scout.db.schema import DocChunkRecord
from context_scout.schemas.contracts import DEFAULT_TENANT_ID

logger = logging.getLogger(__name__)

_MIN_OVERLAP_CHARS = 24
_MAX_OVERLAP_CHARS = 400


def _strip_leading_overlap(previous: str, current: str) -> str:
    """Removes duplicated sliding-window overlap where current starts with tail of previous."""
    if not previous or not current:
        return current
    max_len = min(_MAX_OVERLAP_CHARS, len(previous), len(current))
    if max_len < _MIN_OVERLAP_CHARS:
        return current
    prev_tail = previous[-max_len:]
    curr_head = current[:max_len]
    for size in range(max_len, _MIN_OVERLAP_CHARS - 1, -1):
        if prev_tail.endswith(curr_head[:size]):
            return current[size:].lstrip()
    return current


def _merge_active_chunk_texts(chunks: Sequence[DocChunkRecord]) -> str:
    """Merges ordered chunks into one whole document, deduplicating headers and overlap."""
    ordered = sorted(
        chunks,
        key=lambda c: (int(getattr(c, "chunk_ordinal", 0) or 0), str(c.chunk_id)),
    )
    parts: list[str] = []
    seen_exact: set[str] = set()
    prev_raw = ""
    prev_heading = ""
    for chk in ordered:
        raw = str(chk.verbatim_content or "").replace("\x00", "").strip()
        if not raw:
            continue
        heading = str(chk.section_heading or "").strip()
        norm_key = " ".join(f"{heading}\n{raw}".split())
        if norm_key in seen_exact:
            continue
        seen_exact.add(norm_key)

        deduped_raw = _strip_leading_overlap(prev_raw, raw)
        if not deduped_raw:
            continue
        same_heading = bool(heading and heading == prev_heading)
        if (
            heading
            and not same_heading
            and not deduped_raw.startswith(heading)
            and heading.lower() not in {"full", "full_document", "document", "body"}
        ):
            parts.append(f"## {heading}\n{deduped_raw}")
        else:
            parts.append(deduped_raw)
        prev_raw = raw
        prev_heading = heading
    return "\n\n".join(parts).strip()


def delete_whole_doc_records(
    conn: Any,
    domain_id: str,
    doc_ids: Sequence[str],
) -> int:
    """Deletes tombstoned, deleted, or superseded docs from `whole_documents` under RLS."""
    clean_ids = list(dict.fromkeys(str(did).strip() for did in doc_ids if str(did).strip()))
    if not clean_ids:
        return 0
    with conn.cursor() as cur:
        cur.execute(
            """
            DELETE FROM whole_documents
            WHERE domain_id = %s AND doc_id = ANY(%s::text[]);
            """,
            (domain_id, clean_ids),
        )
        return max(int(cur.rowcount or 0), 0)


def delete_domain_whole_doc_records(conn: Any, domain_id: str) -> int:
    """Deletes all visible `whole_documents` rows for a domain under RLS (re-seed/replace)."""
    with conn.cursor() as cur:
        cur.execute(
            "DELETE FROM whole_documents WHERE domain_id = %s;",
            (domain_id,),
        )
        return max(int(cur.rowcount or 0), 0)


def sync_whole_doc_allowed_scopes(
    conn: Any,
    domain_id: str,
    doc_id: str,
    allowed_scopes: Sequence[str],
) -> int:
    """Immediately mirrors narrowed or revoked `allowed_scopes` into `whole_documents`.

    If `allowed_scopes` is empty, fails closed by deleting the document row.
    """
    clean_doc_id = str(doc_id).strip()
    if not clean_doc_id:
        return 0
    clean_scopes = list(dict.fromkeys(str(s).strip() for s in allowed_scopes if str(s).strip()))
    if not clean_scopes:
        return delete_whole_doc_records(conn, domain_id, [clean_doc_id])
    with conn.cursor() as cur:
        cur.execute(
            """
            UPDATE whole_documents
            SET allowed_scopes = %s
            WHERE domain_id = %s AND doc_id = %s;
            """,
            (clean_scopes, domain_id, clean_doc_id),
        )
        return max(int(cur.rowcount or 0), 0)


def mirror_chunks_to_whole_docs(
    conn: Any,
    chunks: Sequence[DocChunkRecord],
    *,
    tenant_id: UUID | None = None,
    allowed_scopes_override: Sequence[str] | None = None,
) -> int:
    """Atomically mirrors whole-doc records derived from `DocChunkRecord`s into `whole_documents`.

    Active (non-stale) chunks are merged by `(tenant_id, domain_id, doc_id)` with duplicate
    and sliding-window overlap removal. Documents whose provided chunks are all stale/empty
    are deleted from `whole_documents` so revoked or superseded docs never leak.
    """
    if not chunks:
        return 0

    grouped_active: dict[tuple[UUID, str, str], list[DocChunkRecord]] = defaultdict(list)
    stale_only_keys: set[tuple[UUID, str, str]] = set()
    all_keys: set[tuple[UUID, str, str]] = set()

    for chk in chunks:
        tid = tenant_id or getattr(chk, "tenant_id", None) or DEFAULT_TENANT_ID
        dom_id = str(chk.domain_id).strip()
        doc_id = str(chk.doc_id).strip()
        if not dom_id or not doc_id:
            continue
        key = (tid, dom_id, doc_id)
        all_keys.add(key)
        if getattr(chk, "is_stale", False):
            stale_only_keys.add(key)
        else:
            grouped_active[key].append(chk)

    stale_to_delete: dict[str, list[str]] = defaultdict(list)
    for key in stale_only_keys:
        if key not in grouped_active:
            stale_to_delete[key[1]].append(key[2])
    for dom_id, dids in stale_to_delete.items():
        delete_whole_doc_records(conn, dom_id, dids)

    override_scopes = (
        list(dict.fromkeys(str(s).strip() for s in allowed_scopes_override if str(s).strip()))
        if allowed_scopes_override is not None
        else None
    )

    upserted = 0
    with conn.cursor() as cur:
        for (tid, dom_id, doc_id), doc_chunks in sorted(grouped_active.items()):
            content = _merge_active_chunk_texts(doc_chunks)
            if not content:
                delete_whole_doc_records(conn, dom_id, [doc_id])
                continue

            if override_scopes is not None:
                scopes = override_scopes
            else:
                scopes = list(
                    dict.fromkeys(
                        str(s).strip()
                        for c in doc_chunks
                        for s in (c.allowed_scopes or [])
                        if str(s).strip()
                    )
                )
            if not scopes:
                logger.warning(
                    "Refusing to mirror doc '%s' in domain '%s' with empty allowed_scopes "
                    "(fail-closed RLS); removing any stale whole-doc row.",
                    doc_id,
                    dom_id,
                )
                delete_whole_doc_records(conn, dom_id, [doc_id])
                continue

            lead = min(
                doc_chunks,
                key=lambda c: (int(getattr(c, "chunk_ordinal", 0) or 0), str(c.chunk_id)),
            )
            title = str(lead.doc_title or doc_id).replace("\x00", "").strip()
            source_type = str(lead.source_type or "enterprise_doc").replace("\x00", "").strip()
            pub_date = getattr(lead, "published_date", None)
            date_hint = pub_date.isoformat() if pub_date is not None else ""
            sha = hashlib.sha256(content.encode("utf-8")).hexdigest()
            token_count = len(content.split())

            cur.execute(
                """
                INSERT INTO whole_documents (
                    tenant_id, domain_id, doc_id, source_type, doc_title, date_hint,
                    content, merged_row_count, content_sha256, doc_len_tokens, allowed_scopes
                ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (tenant_id, domain_id, doc_id) DO UPDATE SET
                    source_type = EXCLUDED.source_type,
                    doc_title = EXCLUDED.doc_title,
                    date_hint = EXCLUDED.date_hint,
                    content = EXCLUDED.content,
                    merged_row_count = EXCLUDED.merged_row_count,
                    content_sha256 = EXCLUDED.content_sha256,
                    doc_len_tokens = EXCLUDED.doc_len_tokens,
                    allowed_scopes = EXCLUDED.allowed_scopes;
                """,
                (
                    tid,
                    dom_id,
                    doc_id,
                    source_type or "enterprise_doc",
                    title,
                    date_hint,
                    content,
                    len(doc_chunks),
                    sha,
                    token_count,
                    scopes,
                ),
            )
            upserted += 1
    return upserted


__all__ = [
    "delete_domain_whole_doc_records",
    "delete_whole_doc_records",
    "mirror_chunks_to_whole_docs",
    "sync_whole_doc_allowed_scopes",
]
