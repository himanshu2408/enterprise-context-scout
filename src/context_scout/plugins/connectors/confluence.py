"""Confluence REST API Connector and Lossless Verbatim Chunker (F15)."""

from __future__ import annotations

import dataclasses
import logging
import re
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from typing import Any
from uuid import UUID, uuid4

import httpx

from context_scout.db.repositories import PostgresRLSRepository
from context_scout.db.schema import ConfluencePageRecord, DocChunkRecord
from context_scout.plugins.base import SourceConnectorPlugin, SyncResult
from context_scout.plugins.connectors._confluence_macros import (
    _extract_jira_keys_from_text,
    extract_confluence_structures,
    split_markdown_blocks_preserving_structures,
)
from context_scout.plugins.connectors.confluence_models import (
    _BOOST_TITLE_PATTERN as _BOOST_TITLE_PATTERN,
)
from context_scout.plugins.connectors.confluence_models import (
    _DEPRECATED_TITLE_PATTERN as _DEPRECATED_TITLE_PATTERN,
)
from context_scout.plugins.connectors.confluence_models import (
    _DRAFT_TITLE_PATTERN as _DRAFT_TITLE_PATTERN,
)
from context_scout.plugins.connectors.confluence_models import (
    _HEADING_PATTERN as _HEADING_PATTERN,
)
from context_scout.plugins.connectors.confluence_models import (
    _MEETING_TITLE_PATTERN as _MEETING_TITLE_PATTERN,
)
from context_scout.plugins.connectors.confluence_models import (
    _RESTRICTED_STATES as _RESTRICTED_STATES,
)
from context_scout.plugins.connectors.confluence_models import (
    _TAG_CLEANER as _TAG_CLEANER,
)
from context_scout.plugins.connectors.confluence_models import (
    _TBD_TODO_PATTERN as _TBD_TODO_PATTERN,
)
from context_scout.plugins.connectors.confluence_models import (
    _WHITESPACE_NORMALIZER as _WHITESPACE_NORMALIZER,
)
from context_scout.plugins.connectors.confluence_models import (
    ConfluenceNoisePolicy as ConfluenceNoisePolicy,
)
from context_scout.plugins.connectors.confluence_models import (
    ConfluencePageDTO as ConfluencePageDTO,
)
from context_scout.plugins.connectors.confluence_models import (
    ConfluenceVerbatimChunk as ConfluenceVerbatimChunk,
)
from context_scout.plugins.connectors.confluence_models import (
    NoiseEvaluationResult as NoiseEvaluationResult,
)
from context_scout.plugins.connectors.confluence_models import (
    _ensure_utc as _ensure_utc,
)
from context_scout.plugins.connectors.confluence_models import (
    _extract_labels as _extract_labels,
)
from context_scout.plugins.connectors.confluence_models import (
    _parse_restriction_payload as _parse_restriction_payload,
)
from context_scout.retrieval.embedder import get_embedding_provider
from context_scout.schemas.contracts import DEFAULT_TENANT_ID
from context_scout.security.permission_mirror import (
    ConfluencePermission,
    PermissionMirror,
    sanitize_scope_identifier,
)
from context_scout.security.pre_index_scrubber import PreIndexScrubber

logger = logging.getLogger(__name__)


class ConfluenceConnectorPlugin(SourceConnectorPlugin):
    """Production Confluence Cloud REST API v2 connector."""

    def __init__(
        self,
        base_url: str = "https://mock.atlassian.net",
        email: str | None = None,
        api_token: str | None = None,
        bearer_token: str | None = None,
        client: httpx.Client | None = None,
        freshness_half_life_days: int = 180,
        noise_policy: ConfluenceNoisePolicy | None = None,
        scrubber: PreIndexScrubber | None = None,
    ) -> None:
        from context_scout.security.ssrf_guard import validate_url_target

        self.base_url = validate_url_target(base_url, allow_private_networks=True).rstrip("/")
        self.freshness_half_life_days = freshness_half_life_days
        self.noise_policy = noise_policy or ConfluenceNoisePolicy()
        self.scrubber = scrubber or PreIndexScrubber()

        headers = {
            "Accept": "application/json",
            "Content-Type": "application/json",
        }
        auth = None
        if bearer_token:
            headers["Authorization"] = f"Bearer {bearer_token}"
        elif email and api_token:
            auth = httpx.BasicAuth(email, api_token)

        self.client = client or httpx.Client(
            base_url=self.base_url,
            headers=headers,
            auth=auth,
            timeout=30.0,
        )

    @property
    def source_id(self) -> str:
        return "confluence"

    @property
    def source_type(self) -> str:
        return "confluence"

    def validate_webhook_origin(self, payload: Mapping[str, Any]) -> None:
        """Validates Confluence webhook `_links.base` / URLs match configured base_url origin."""
        from context_scout.security.ssrf_guard import validate_same_origin_url

        links = payload.get("_links")
        if isinstance(links, Mapping):
            base_val = links.get("base")
            if isinstance(base_val, str) and base_val.strip():
                validate_same_origin_url(
                    base_val.strip(), self.base_url, allow_private_networks=True
                )
        page_obj = payload.get("page")
        if isinstance(page_obj, Mapping) and isinstance(page_obj.get("_links"), Mapping):
            pbase = page_obj["_links"].get("base")
            if isinstance(pbase, str) and pbase.strip():
                validate_same_origin_url(pbase.strip(), self.base_url, allow_private_networks=True)

    def mirror_permissions(self, container_key: str) -> list[str]:
        """Maps Confluence space key to RLS allowed_scopes."""
        clean_key = sanitize_scope_identifier(container_key)
        return PermissionMirror.map_confluence_permissions_to_scopes(
            clean_key, [ConfluencePermission.READ]
        )

    def evaluate_page_noise(
        self,
        page: ConfluencePageDTO,
        base_authority_weight: float = 1.0,
    ) -> NoiseEvaluationResult:
        """Evaluates lifecycle noise tier and authority weight for a Confluence page."""
        stripped_body = self._convert_html_to_verbatim_text(page.body_storage)
        return self.noise_policy.evaluate(
            page=page,
            stripped_body=stripped_body,
            base_authority_weight=base_authority_weight,
        )

    def fetch_item(self, item_id: str, version: str | None = None) -> dict[str, Any] | None:
        """Fetches a specific page by ID from Confluence REST API v2."""
        endpoint = f"/wiki/api/v2/pages/{item_id}"
        params = {"body-format": "storage"}
        resp = self.client.get(endpoint, params=params)
        if resp.status_code == 404:
            return None
        resp.raise_for_status()
        data: Any = resp.json()
        return data if isinstance(data, dict) else None

    def fetch_page_restriction_state(self, page_id: str) -> dict[str, Any]:
        """Fetches and normalizes Confluence V2 /restriction-state, failing closed on 403/404."""
        endpoint = f"/wiki/api/v2/pages/{page_id}/restriction-state"
        resp = self.client.get(endpoint)
        if resp.status_code in {403, 404}:
            try:
                err_raw: Any = resp.json()
            except ValueError:
                err_raw = {}
            return {
                "page_id": page_id,
                "restriction_state": "view_restricted",
                "is_view_restricted": True,
                "principals": (),
                "raw": err_raw if isinstance(err_raw, dict) else {},
            }
        resp.raise_for_status()
        data: Any = resp.json()
        if not isinstance(data, dict):
            return {
                "page_id": page_id,
                "restriction_state": "view_restricted",
                "is_view_restricted": True,
                "principals": (),
                "raw": {},
            }
        norm_state, is_view_restricted, principals = _parse_restriction_payload(data)
        return {
            "page_id": page_id,
            "restriction_state": norm_state,
            "is_view_restricted": is_view_restricted,
            "principals": principals,
            "raw": data,
        }

    def _dto_from_api_item(
        self,
        item: dict[str, Any],
        *,
        default_space_key: str,
        fetch_restrictions: bool = False,
    ) -> ConfluencePageDTO:
        """Builds a ConfluencePageDTO from a Confluence V2 page JSON item."""
        page_id = str(item.get("id"))
        space_key = str(item.get("spaceKey") or item.get("spaceId") or default_space_key)
        title = str(item.get("title", ""))
        version_info = item.get("version", {})
        if not isinstance(version_info, dict):
            version_info = {}
        version_num = int(version_info.get("number", 1))
        author = str(version_info.get("authorId") or "unknown_author")
        last_modified_raw = version_info.get("createdAt") or item.get("createdAt")
        last_modified = (
            _ensure_utc(datetime.fromisoformat(last_modified_raw.replace("Z", "+00:00")))
            if isinstance(last_modified_raw, str) and last_modified_raw
            else datetime.now(UTC)
        )

        body_obj = item.get("body", {})
        storage_obj = body_obj.get("storage", {}) if isinstance(body_obj, dict) else {}
        body_storage = str(storage_obj.get("value", "")) if isinstance(storage_obj, dict) else ""
        parent_id = str(item.get("parentId")) if item.get("parentId") else None
        status_val = str(item.get("status") or "current").strip().lower() or "current"
        labels_val = _extract_labels(item.get("labels"))
        source_url = f"{self.base_url}/wiki/spaces/{space_key}/pages/{page_id}"

        raw_ancestors = item.get("ancestors", [])
        ancestor_ids_list: list[str] = []
        if isinstance(raw_ancestors, (list, tuple)):
            for anc in raw_ancestors:
                if isinstance(anc, dict) and anc.get("id"):
                    ancestor_ids_list.append(str(anc["id"]))
                elif isinstance(anc, str) and anc.strip():
                    ancestor_ids_list.append(anc.strip())

        norm_state, is_restricted, principals = _parse_restriction_payload(item)
        if fetch_restrictions or (is_restricted and not principals):
            rstate = self.fetch_page_restriction_state(page_id)
            norm_state = str(rstate["restriction_state"])
            is_restricted = bool(rstate["is_view_restricted"])
            principals = tuple(rstate["principals"])

        view_principals: tuple[str, ...] | None = principals if is_restricted else None

        return ConfluencePageDTO(
            page_id=page_id,
            space_key=space_key,
            title=title,
            version_number=version_num,
            author_username=author,
            source_url=source_url,
            body_storage=body_storage,
            parent_id=parent_id,
            labels=labels_val,
            status=status_val,
            restriction_state=norm_state,
            view_restricted_principals=view_principals,
            ancestor_ids=tuple(ancestor_ids_list),
            created_at=last_modified,
            last_modified_at=last_modified,
        )

    def _fetch_ancestor_dto(
        self, page_id: str, *, default_space_key: str
    ) -> ConfluencePageDTO | None:
        """Fetches a missing ancestor page and its restriction state, returning None on 403/404."""
        try:
            item = self.fetch_item(page_id)
        except httpx.HTTPStatusError as exc:
            from context_scout.plugins.connector_sdk import raise_if_rate_limited

            raise_if_rate_limited(exc.response, source_id="confluence", container_key=page_id)
            return None
        except httpx.HTTPError:
            return None
        if item is None:
            return None
        try:
            return self._dto_from_api_item(
                item,
                default_space_key=default_space_key,
                fetch_restrictions=True,
            )
        except httpx.HTTPStatusError as exc:
            from context_scout.plugins.connector_sdk import raise_if_rate_limited

            raise_if_rate_limited(exc.response, source_id="confluence", container_key=page_id)
            return None
        except httpx.HTTPError:
            return None

    def _normalize_principal_scope(self, clean_space: str, principal: str) -> str:
        """Normalizes a Confluence principal identifier to a canonical RLS scope string."""
        cleaned = sanitize_scope_identifier(principal)
        if ":" in cleaned:
            return cleaned
        return f"confluence:space:{clean_space}:principal:{cleaned}:read"

    def resolve_effective_page_scopes(
        self,
        page: ConfluencePageDTO,
        pages_by_id: Mapping[str, ConfluencePageDTO] | None = None,
        *,
        default_space_scopes: Sequence[str] | None = None,
        page_allowed_scopes_map: Mapping[str, Sequence[str]] | None = None,
        fetch_missing_ancestors: bool = False,
    ) -> list[str]:
        """Resolves effective RLS scopes by intersecting ancestor-to-child VIEW_RESTRICTED sets."""
        clean_space = sanitize_scope_identifier(page.space_key)
        fail_closed_scope = [f"confluence:space:{clean_space}:restricted:none"]
        space_wide_read_scope = f"confluence:space:{clean_space}:read"

        lookup: dict[str, ConfluencePageDTO] = dict(pages_by_id) if pages_by_id else {}
        lookup.setdefault(page.page_id, page)

        if page.page_id in page.ancestor_ids:
            return fail_closed_scope

        # Walk parent_id chain upwards from page, detecting cycles
        ancestors_bottom_up: list[ConfluencePageDTO] = []
        visited: set[str] = {page.page_id}
        current = page
        while current.parent_id:
            pid = current.parent_id
            if pid in visited:
                return fail_closed_scope
            parent_node = lookup.get(pid)
            if parent_node is None and fetch_missing_ancestors:
                parent_node = self._fetch_ancestor_dto(pid, default_space_key=page.space_key)
                if parent_node is None:
                    return fail_closed_scope
                lookup[pid] = parent_node
            if parent_node is None:
                break
            visited.add(pid)
            ancestors_bottom_up.append(parent_node)
            current = parent_node

        # Include any additional ancestor_ids not already visited (ordered root -> parent)
        extra_ancestors: list[ConfluencePageDTO] = []
        for anc_id in page.ancestor_ids:
            if anc_id in visited:
                continue
            anc_node = lookup.get(anc_id)
            if anc_node is None and fetch_missing_ancestors:
                anc_node = self._fetch_ancestor_dto(anc_id, default_space_key=page.space_key)
                if anc_node is None:
                    return fail_closed_scope
                lookup[anc_id] = anc_node
            if anc_node is not None:
                visited.add(anc_id)
                extra_ancestors.append(anc_node)

        chain: list[ConfluencePageDTO] = [
            *extra_ancestors,
            *reversed(ancestors_bottom_up),
            page,
        ]

        default_unrestricted_set = (
            {sanitize_scope_identifier(s) for s in default_space_scopes}
            if default_space_scopes is not None
            else set(self.mirror_permissions(page.space_key))
        )

        restricted_scope_sets: list[set[str]] = []
        any_restricted = False

        for node in chain:
            state_lower = node.restriction_state.strip().lower()
            dto_restricted = (
                node.view_restricted_principals is not None or state_lower in _RESTRICTED_STATES
            )
            if dto_restricted:
                any_restricted = True
                if node.view_restricted_principals is not None:
                    principals = node.view_restricted_principals
                elif fetch_missing_ancestors:
                    try:
                        rstate = self.fetch_page_restriction_state(node.page_id)
                    except httpx.HTTPStatusError as exc:
                        from context_scout.plugins.connector_sdk import raise_if_rate_limited

                        raise_if_rate_limited(
                            exc.response,
                            source_id="confluence",
                            container_key=node.page_id,
                        )
                        return fail_closed_scope
                    except httpx.HTTPError:
                        return fail_closed_scope
                    principals = (
                        tuple(rstate.get("principals", ()))
                        if rstate.get("is_view_restricted", True)
                        else ()
                    )
                else:
                    principals = ()

                node_scopes = {self._normalize_principal_scope(clean_space, p) for p in principals}
                node_scopes.discard(space_wide_read_scope)
                restricted_scope_sets.append(node_scopes)

            if page_allowed_scopes_map and node.page_id in page_allowed_scopes_map:
                mapped_scopes = {
                    sanitize_scope_identifier(s) for s in page_allowed_scopes_map[node.page_id]
                }
                if node.page_id != page.page_id and mapped_scopes != default_unrestricted_set:
                    any_restricted = True
                if any_restricted:
                    mapped_scopes.discard(space_wide_read_scope)
                    restricted_scope_sets.append(mapped_scopes)

        if not any_restricted:
            if page_allowed_scopes_map and page.page_id in page_allowed_scopes_map:
                return sorted(set(page_allowed_scopes_map[page.page_id]))
            return (
                list(default_space_scopes)
                if default_space_scopes is not None
                else self.mirror_permissions(page.space_key)
            )

        if any(len(s) == 0 for s in restricted_scope_sets):
            return fail_closed_scope

        intersected = set.intersection(*restricted_scope_sets)
        intersected.discard(space_wide_read_scope)
        if not intersected:
            return fail_closed_scope
        return sorted(intersected)

    def fetch_space_pages(
        self,
        space_key: str,
        since_updated_at: datetime | None = None,
        *,
        fetch_restrictions: bool = False,
    ) -> list[ConfluencePageDTO]:
        """Paginates pages in a given space via REST API v2, filtering by incremental cursor."""
        pages: list[ConfluencePageDTO] = []
        cursor: str | None = None
        since_utc = _ensure_utc(since_updated_at) if since_updated_at is not None else None

        while True:
            params: dict[str, Any] = {
                "space-key": space_key,
                "body-format": "storage",
                "limit": 50,
            }
            if cursor:
                params["cursor"] = cursor

            resp = self.client.get("/wiki/api/v2/pages", params=params)
            resp.raise_for_status()
            data = resp.json()

            results = data.get("results", [])
            for item in results:
                version_info = item.get("version", {})
                last_modified_raw = (
                    version_info.get("createdAt") if isinstance(version_info, dict) else None
                ) or item.get("createdAt")
                last_modified = (
                    _ensure_utc(datetime.fromisoformat(last_modified_raw.replace("Z", "+00:00")))
                    if isinstance(last_modified_raw, str) and last_modified_raw
                    else datetime.now(UTC)
                )

                if since_utc is not None and last_modified <= since_utc:
                    continue

                pages.append(
                    self._dto_from_api_item(
                        item,
                        default_space_key=space_key,
                        fetch_restrictions=fetch_restrictions,
                    )
                )

            links = data.get("_links", {})
            next_url = links.get("next")
            if not next_url:
                break
            match = re.search(r"cursor=([^&]+)", next_url)
            cursor = match.group(1) if match else None
            if not cursor:
                break

        return pages

    def chunk_page_verbatim(
        self,
        page: ConfluencePageDTO,
        max_chunk_chars: int = 2500,
        allowed_scopes: list[str] | None = None,
        authority_weight: float = 1.0,
    ) -> list[ConfluenceVerbatimChunk]:
        """Splits page storage content into lossless verbatim chunks with 50-token headers."""
        raw_storage = page.body_storage
        effective_scopes = (
            list(allowed_scopes)
            if allowed_scopes is not None
            else self.mirror_permissions(page.space_key)
        )

        # Check temporal decay
        now = datetime.now(UTC)
        days_old = (now - _ensure_utc(page.last_modified_at)).days
        is_decayed = days_old > self.freshness_half_life_days
        decay_reason = (
            f"Page last updated {days_old} days ago (> threshold of "
            f"{self.freshness_half_life_days} days)"
            if is_decayed
            else None
        )

        parsed = extract_confluence_structures(raw_storage, preserve_headings=True)
        structured_body = parsed.markdown_text
        serialized_diagrams = [
            {
                "diagram_type": d.diagram_type,
                "title": d.title,
                "nodes": list(d.nodes),
                "edges": [list(e) for e in d.edges],
                "summary_markdown": d.summary_markdown,
            }
            for d in parsed.diagrams
        ]
        page_jira_keys = list(
            dict.fromkeys([*parsed.linked_jira_keys, *_extract_jira_keys_from_text(page.title)])
        )
        fence_spans = [m.span() for m in re.finditer(r"```[\s\S]*?```", structured_body)]

        def _inside_fence(pos: int) -> bool:
            return any(f_start <= pos < f_end for f_start, f_end in fence_spans)

        # Extract sections by HTML headings while never slicing inside code fences
        sections: list[tuple[str, str]] = []
        last_end = 0
        current_heading = "Overview"

        for match in _HEADING_PATTERN.finditer(structured_body):
            start, end = match.span()
            if _inside_fence(start):
                continue
            section_content = structured_body[last_end:start].strip()
            if section_content:
                sections.append((current_heading, section_content))

            heading_raw = match.group(2)
            current_heading = _TAG_CLEANER.sub("", heading_raw).strip() or "Untitled Section"
            last_end = end

        remaining = structured_body[last_end:].strip()
        if remaining:
            sections.append((current_heading, remaining))

        if not sections and structured_body.strip():
            sections.append(("Overview", structured_body.strip()))

        chunks: list[ConfluenceVerbatimChunk] = []

        for heading, body in sections:
            scrub_res = self.scrubber.scrub_text(body, source_name=f"confluence:{page.page_id}")
            scrubbed_body = scrub_res.scrubbed_text
            section_findings = scrub_res.secret_count + scrub_res.pii_count
            text_blocks = self._split_text_blocks(scrubbed_body, max_chunk_chars)
            for block in text_blocks:
                # Deterministic 50-token Anthropic Context Header
                context_header = (
                    f"This document is from Confluence space '{page.space_key}' > '{page.title}' "
                    f"(Page ID: {page.page_id}, Version: {page.version_number}, "
                    f"Last Modified: {page.last_modified_at.strftime('%Y-%m-%d')} "
                    f"by {page.author_username}). "
                    f"Section: '{heading}'. The following text specifies the exact requirements:"
                )

                chunks.append(
                    ConfluenceVerbatimChunk(
                        page_id=page.page_id,
                        space_key=page.space_key,
                        page_title=page.title,
                        version_number=page.version_number,
                        section_heading=heading,
                        contextual_header=context_header,
                        verbatim_content=block,
                        allowed_scopes=effective_scopes,
                        last_modified_at=page.last_modified_at,
                        authority_weight=authority_weight,
                        is_stale=is_decayed,
                        stale_reason=decay_reason,
                        linked_jira_keys=page_jira_keys,
                        diagrams=serialized_diagrams,
                        macros_seen=list(parsed.macros_seen),
                        scrub_findings_count=section_findings,
                    )
                )

        return chunks

    def _convert_html_to_verbatim_text(self, raw_html: str) -> str:
        """Convert storage HTML, macros, tables, and diagrams to structured text."""
        return extract_confluence_structures(raw_html).markdown_text

    def _split_text_blocks(self, text: str, max_chars: int) -> list[str]:
        return split_markdown_blocks_preserving_structures(text, max_chars)

    def tombstone_deleted_or_restricted_pages(
        self,
        domain_id: str,
        repository: PostgresRLSRepository | Any,
        deleted_page_ids: list[str],
        conn: Any = None,
        reason: str = "Page deleted or archived in Confluence",
        status: str = "deleted",
        *,
        tenant_id: UUID = DEFAULT_TENANT_ID,
    ) -> tuple[int, int]:
        """Soft-deletes removed or restricted pages and marks their active doc_chunks stale."""
        clean_ids = list(dict.fromkeys(pid.strip() for pid in deleted_page_ids if pid.strip()))
        if not clean_ids:
            return (0, 0)

        is_postgres = hasattr(repository, "insert_doc_chunks_batch") and conn is not None
        if is_postgres and hasattr(repository, "tombstone_confluence_pages"):
            pg_repo: Any = repository
            pages_tombstoned, chunks_flagged = pg_repo.tombstone_confluence_pages(
                conn, domain_id, clean_ids, reason=reason, status=status
            )
            return (int(pages_tombstoned), int(chunks_flagged))
        if is_postgres:
            from context_scout.whole_doc.sync_bridge import delete_whole_doc_records

            delete_whole_doc_records(conn, domain_id, [f"confluence:{pid}" for pid in clean_ids])

        if not is_postgres and hasattr(repository, "tombstone_confluence_pages"):
            mem_repo: Any = repository
            pages_tombstoned, chunks_flagged = mem_repo.tombstone_confluence_pages(
                domain_id, clean_ids, reason=reason, status=status, tenant_id=tenant_id
            )
            return (int(pages_tombstoned), int(chunks_flagged))

        target_doc_ids = {f"confluence:{pid}" for pid in clean_ids}
        chunks_flagged = 0
        if hasattr(repository, "_docs"):
            for cid, doc in list(repository._docs.items()):
                if (
                    doc.tenant_id == tenant_id
                    and doc.domain_id == domain_id
                    and doc.doc_id in target_doc_ids
                    and not doc.is_stale
                ):
                    repository._docs[cid] = dataclasses.replace(
                        doc,
                        is_stale=True,
                        stale_reason=reason,
                    )
                    chunks_flagged += 1
        return (len(clean_ids) if chunks_flagged > 0 else 0, chunks_flagged)

    def _list_active_space_page_ids(
        self,
        domain_id: str,
        space_key: str,
        repository: PostgresRLSRepository | Any,
        conn: Any = None,
        principal: Any = None,
    ) -> list[str]:
        """Lists active Confluence page IDs currently indexed for a domain/space."""
        is_postgres = hasattr(repository, "insert_doc_chunks_batch") and conn is not None
        if is_postgres and hasattr(repository, "list_confluence_pages"):
            existing = repository.list_confluence_pages(conn, domain_id, space_key=space_key)
            return [p.confluence_page_id for p in existing]
        if (
            not is_postgres
            and principal is not None
            and hasattr(repository, "list_confluence_pages")
        ):
            existing = repository.list_confluence_pages(principal, domain_id, space_key=space_key)
            return [p.confluence_page_id for p in existing]
        if hasattr(repository, "_confluence"):
            deleted: Any = getattr(repository, "_deleted_confluence", set())
            return [
                p.confluence_page_id
                for p in repository._confluence.values()
                if p.domain_id == domain_id
                and p.space_key == space_key
                and (domain_id, p.confluence_page_id) not in deleted
            ]
        return []

    def _sync_allowed_scopes(
        self,
        domain_id: str,
        page_id: str,
        allowed_scopes: list[str],
        repository: PostgresRLSRepository | Any,
        conn: Any = None,
        *,
        tenant_id: UUID = DEFAULT_TENANT_ID,
    ) -> None:
        """Immediately synchronizes allowed_scopes on confluence_pages and active doc_chunks."""
        is_postgres = hasattr(repository, "insert_doc_chunks_batch") and conn is not None
        repo_any: Any = repository
        if is_postgres:
            from context_scout.whole_doc.sync_bridge import sync_whole_doc_allowed_scopes

            if hasattr(repository, "update_confluence_allowed_scopes"):
                repo_any.update_confluence_allowed_scopes(conn, domain_id, page_id, allowed_scopes)
            sync_whole_doc_allowed_scopes(conn, domain_id, f"confluence:{page_id}", allowed_scopes)
        else:
            if not hasattr(repository, "update_confluence_allowed_scopes"):
                return
            repo_any.update_confluence_allowed_scopes(
                domain_id, page_id, allowed_scopes, tenant_id=tenant_id
            )

    def sync_space_to_repository(
        self,
        domain_id: str,
        space_key: str,
        repository: PostgresRLSRepository | Any,
        conn: Any = None,
        principal: Any = None,
        current_pages: list[ConfluencePageDTO] | None = None,
        *,
        since_updated_at: datetime | None = None,
        deleted_page_ids: list[str] | None = None,
        reconcile_deletes: bool = False,
        space_allowed_scopes: list[str] | None = None,
        page_allowed_scopes_map: dict[str, list[str]] | None = None,
        ancestor_pages: Mapping[str, ConfluencePageDTO] | None = None,
        fetch_missing_ancestors: bool = False,
    ) -> SyncResult:
        """Executes full or incremental space synchronization with noise filtering and lifecycle."""
        start_time = datetime.now(UTC)
        since_utc = _ensure_utc(since_updated_at) if since_updated_at is not None else None
        if current_pages is not None:
            pages = (
                [p for p in current_pages if _ensure_utc(p.last_modified_at) > since_utc]
                if since_utc is not None
                else list(current_pages)
            )
        else:
            pages = self.fetch_space_pages(space_key, since_updated_at=since_utc)

        pages_by_id: dict[str, ConfluencePageDTO] = {}
        if ancestor_pages:
            pages_by_id.update(ancestor_pages)
        if current_pages is not None:
            for p in current_pages:
                pages_by_id[p.page_id] = p
        for p in pages:
            pages_by_id[p.page_id] = p

        default_space_scopes = (
            list(space_allowed_scopes)
            if space_allowed_scopes is not None
            else self.mirror_permissions(space_key)
        )

        items_scanned = len(pages)
        items_indexed = 0
        items_updated = 0
        stale_flagged = 0
        noise_filtered_count = 0
        noise_demoted_count = 0
        tombstoned_count = 0
        filter_breakdown: dict[str, int] = {}
        already_tombstoned: set[str] = set()

        effective_tenant_id: UUID = (
            getattr(principal, "tenant_id", DEFAULT_TENANT_ID)
            if principal is not None
            else DEFAULT_TENANT_ID
        )
        is_postgres = hasattr(repository, "insert_doc_chunks_batch") and conn is not None

        for page in pages:
            noise = self.evaluate_page_noise(page)
            filter_breakdown[noise.reason_key] = filter_breakdown.get(noise.reason_key, 0) + 1

            if noise.action == "exclude":
                noise_filtered_count += 1
                tomb_status = (
                    page.status.strip().lower()
                    if page.status.strip().lower() in {"archived", "trashed", "deleted"}
                    else "deleted"
                )
                pages_tomb, chunks_tomb = self.tombstone_deleted_or_restricted_pages(
                    domain_id=domain_id,
                    repository=repository,
                    deleted_page_ids=[page.page_id],
                    conn=conn,
                    reason=noise.reason_detail,
                    status=tomb_status,
                    tenant_id=effective_tenant_id,
                )
                if pages_tomb > 0 or chunks_tomb > 0:
                    already_tombstoned.add(page.page_id)
                    tombstoned_count += max(pages_tomb, 1 if chunks_tomb > 0 else 0)
                    stale_flagged += chunks_tomb
                continue

            if noise.action == "demote":
                noise_demoted_count += 1

            effective_scopes = self.resolve_effective_page_scopes(
                page,
                pages_by_id,
                default_space_scopes=default_space_scopes,
                page_allowed_scopes_map=page_allowed_scopes_map,
                fetch_missing_ancestors=fetch_missing_ancestors,
            )

            page_rec = ConfluencePageRecord(
                page_id=uuid4(),
                domain_id=domain_id,
                confluence_page_id=page.page_id,
                space_key=page.space_key,
                title=page.title,
                version_number=page.version_number,
                author_username=page.author_username,
                source_url=page.source_url,
                allowed_scopes=effective_scopes,
                last_modified_at=page.last_modified_at,
                indexed_at=datetime.now(UTC),
                tenant_id=effective_tenant_id,
            )
            target_id = f"confluence:{page.page_id}"
            max_existing_ver = 0

            if is_postgres:
                with conn.cursor() as cur:
                    cur.execute(
                        """
                        SELECT COALESCE(MAX(
                            CASE WHEN version_str ~ '^[0-9]+$'
                                 THEN CAST(version_str AS integer)
                                 ELSE 0
                            END
                        ), 0)
                        FROM doc_chunks
                        WHERE domain_id = %s AND doc_id = %s;
                        """,
                        (domain_id, target_id),
                    )
                    row = cur.fetchone()
                    max_existing_ver = int(row[0]) if row and row[0] is not None else 0
            elif hasattr(repository, "_docs"):
                existing_vers = [
                    int(d.version_str)
                    for d in repository._docs.values()
                    if d.tenant_id == effective_tenant_id
                    and d.domain_id == domain_id
                    and d.doc_id == target_id
                    and d.version_str
                    and d.version_str.isdigit()
                ]
                max_existing_ver = max(existing_vers) if existing_vers else 0

            is_rollback = page.version_number < max_existing_ver
            is_same_version = page.version_number == max_existing_ver and max_existing_ver > 0

            if is_postgres:
                repository.insert_confluence_page(conn, page_rec)
                if not is_rollback:
                    from context_scout.db.repos.pg_lexical_bm25 import (
                        purge_lexical_for_doc_ids,
                        sync_lexical_stale_for_chunk_ids,
                    )

                    staled_cids: list[UUID] = []
                    with conn.cursor() as cur:
                        if is_same_version:
                            purge_lexical_for_doc_ids(
                                conn,
                                domain_id,
                                [target_id],
                                version_str=str(page.version_number),
                            )
                            cur.execute(
                                """
                                DELETE FROM doc_chunks
                                WHERE domain_id = %s AND doc_id = %s AND version_str = %s;
                                """,
                                (domain_id, target_id, str(page.version_number)),
                            )
                        cur.execute(
                            """
                            UPDATE doc_chunks
                            SET is_stale = TRUE,
                                stale_reason = %s
                            WHERE domain_id = %s
                              AND doc_id = %s
                              AND NOT is_stale
                              AND (
                                  CASE WHEN version_str ~ '^[0-9]+$'
                                       THEN CAST(version_str AS integer) < %s
                                       ELSE FALSE
                                  END
                              )
                            RETURNING chunk_id;
                            """,
                            (
                                f"Superseded by page version {page.version_number}",
                                domain_id,
                                target_id,
                                page.version_number,
                            ),
                        )
                        staled_rows = cur.fetchall() if hasattr(cur, "fetchall") else []
                        if staled_rows:
                            staled_cids = [UUID(str(r[0])) for r in staled_rows if r and r[0]]
                            stale_flagged += len(staled_cids)
                        else:
                            stale_flagged += max(cur.rowcount or 0, 0)
                    if staled_cids:
                        sync_lexical_stale_for_chunk_ids(conn, domain_id, staled_cids)
            else:
                if principal is not None:
                    repository.insert_confluence_page(principal, page_rec)
                elif hasattr(repository, "_confluence"):
                    deleted_set = getattr(repository, "_deleted_confluence", None)
                    if isinstance(deleted_set, set):
                        deleted_set.discard((domain_id, page_rec.confluence_page_id))
                    for old_id, p in list(repository._confluence.items()):
                        if (
                            p.tenant_id == effective_tenant_id
                            and p.domain_id == domain_id
                            and p.confluence_page_id == page_rec.confluence_page_id
                        ):
                            repository._confluence.pop(old_id, None)
                    repository._confluence[page_rec.page_id] = page_rec

                if not is_rollback and hasattr(repository, "_docs"):
                    if is_same_version:
                        for d_id, doc in list(repository._docs.items()):
                            if (
                                doc.tenant_id == effective_tenant_id
                                and doc.domain_id == domain_id
                                and doc.doc_id == target_id
                                and doc.version_str == str(page.version_number)
                            ):
                                repository._docs.pop(d_id, None)

                    for d_id, doc in list(repository._docs.items()):
                        if (
                            doc.tenant_id == effective_tenant_id
                            and doc.domain_id == domain_id
                            and doc.doc_id == target_id
                        ):
                            doc_ver = (
                                int(doc.version_str)
                                if doc.version_str and doc.version_str.isdigit()
                                else 0
                            )
                            if doc_ver < page.version_number and not doc.is_stale:
                                repository._docs[d_id] = dataclasses.replace(
                                    doc,
                                    is_stale=True,
                                    stale_reason=(
                                        f"Superseded by page version {page.version_number}"
                                    ),
                                )
                                stale_flagged += 1

            chunks = self.chunk_page_verbatim(
                page,
                allowed_scopes=effective_scopes,
                authority_weight=noise.authority_weight,
            )
            doc_chunk_records: list[DocChunkRecord] = []
            if chunks:
                embedder = get_embedding_provider()
                chunk_embeddings = embedder.embed_batch(
                    [f"{chk.contextual_header} {chk.verbatim_content}" for chk in chunks],
                    is_query=False,
                )
            else:
                chunk_embeddings = []

            for chk, emb in zip(chunks, chunk_embeddings, strict=True):
                doc_chunk_records.append(
                    DocChunkRecord(
                        chunk_id=chk.chunk_id,
                        domain_id=domain_id,
                        doc_id=target_id,
                        doc_title=page.title,
                        source_uri=page.source_url,
                        market_scope=None,
                        published_date=page.last_modified_at.date(),
                        authority_weight=noise.authority_weight,
                        section_heading=chk.section_heading,
                        contextual_header=chk.contextual_header,
                        verbatim_content=chk.verbatim_content,
                        metadata_json={
                            "space_key": page.space_key,
                            "page_id": page.page_id,
                            "version": page.version_number,
                            "author": page.author_username,
                            "parent_id": page.parent_id,
                            "labels": list(page.labels),
                            "status": page.status,
                            "noise_action": noise.action,
                            "noise_reason": noise.reason_key,
                            "linked_jira_keys": list(chk.linked_jira_keys),
                            "diagrams": list(chk.diagrams),
                            "macros_seen": list(chk.macros_seen),
                            "scrub_findings_count": chk.scrub_findings_count,
                        },
                        allowed_scopes=chk.allowed_scopes,
                        embedding=emb,
                        source_type="confluence",
                        version_str=str(page.version_number),
                        is_stale=chk.is_stale or is_rollback,
                        stale_reason=(
                            f"Superseded by page version {max_existing_ver}"
                            if is_rollback
                            else chk.stale_reason
                        ),
                        tenant_id=effective_tenant_id,
                    )
                )

            if is_postgres:
                repository.insert_doc_chunks_batch(conn, doc_chunk_records)
                from context_scout.whole_doc.sync_bridge import (
                    delete_whole_doc_records,
                    mirror_chunks_to_whole_docs,
                )

                if not is_rollback:
                    mirror_chunks_to_whole_docs(
                        conn,
                        doc_chunk_records,
                        tenant_id=effective_tenant_id,
                        allowed_scopes_override=effective_scopes,
                    )
                    if all(c.is_stale for c in doc_chunk_records):
                        delete_whole_doc_records(conn, domain_id, [target_id])
            else:
                for c in doc_chunk_records:
                    if hasattr(repository, "insert_doc_chunk") and principal is not None:
                        repository.insert_doc_chunk(principal, c)
                    elif hasattr(repository, "_docs"):
                        repository._docs[c.chunk_id] = c
                    elif hasattr(repository, "_doc_chunks"):
                        repository._doc_chunks[c.chunk_id] = c

            # Propagate narrowed/updated scopes across confluence_pages and active doc_chunks
            self._sync_allowed_scopes(
                domain_id=domain_id,
                page_id=page.page_id,
                allowed_scopes=effective_scopes,
                repository=repository,
                conn=conn,
                tenant_id=effective_tenant_id,
            )

            items_indexed += len(doc_chunk_records)
            items_updated += 1

        # Reconcile explicit deletions and missing space pages (full sync only)
        pending_tombstones: list[str] = [
            pid.strip()
            for pid in (deleted_page_ids or [])
            if pid.strip() and pid.strip() not in already_tombstoned
        ]
        if reconcile_deletes and since_utc is None:
            active_existing_ids = self._list_active_space_page_ids(
                domain_id=domain_id,
                space_key=space_key,
                repository=repository,
                conn=conn,
                principal=principal,
            )
            seen_page_ids = {p.page_id for p in pages}
            for existing_pid in active_existing_ids:
                if existing_pid not in seen_page_ids and existing_pid not in already_tombstoned:
                    pending_tombstones.append(existing_pid)

        if pending_tombstones:
            pages_tomb, chunks_tomb = self.tombstone_deleted_or_restricted_pages(
                domain_id=domain_id,
                repository=repository,
                deleted_page_ids=pending_tombstones,
                conn=conn,
                reason="Page deleted or restricted in Confluence",
                status="deleted",
                tenant_id=effective_tenant_id,
            )
            if pages_tomb > 0 or chunks_tomb > 0:
                tombstoned_count += max(pages_tomb, 1 if chunks_tomb > 0 else 0)
                stale_flagged += chunks_tomb

        if pages:
            checkpoint = max(_ensure_utc(p.last_modified_at) for p in pages).isoformat()
        elif since_utc is not None:
            checkpoint = since_utc.isoformat()
        else:
            checkpoint = datetime.now(UTC).isoformat()

        duration = (datetime.now(UTC) - start_time).total_seconds() * 1000.0

        return SyncResult(
            source_type="confluence",
            items_scanned=items_scanned,
            items_indexed=items_indexed,
            items_updated=items_updated,
            items_deleted=tombstoned_count,
            stale_items_flagged=stale_flagged,
            noise_filtered_count=noise_filtered_count,
            noise_demoted_count=noise_demoted_count,
            tombstoned_count=tombstoned_count,
            filter_breakdown=filter_breakdown,
            cursor_or_checkpoint=checkpoint,
            duration_ms=round(duration, 2),
        )

    # Alias for convenience
    sync_space = sync_space_to_repository


__all__ = [
    "ConfluenceConnectorPlugin",
    "ConfluenceNoisePolicy",
    "ConfluencePageDTO",
    "ConfluenceVerbatimChunk",
    "NoiseEvaluationResult",
]
