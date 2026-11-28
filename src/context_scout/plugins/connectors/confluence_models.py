"""Confluence DTOs, HTML/macro regexes, and ConfluenceNoisePolicy."""

from __future__ import annotations

import logging
import re
from datetime import UTC, datetime
from typing import Any, Literal
from uuid import UUID, uuid4

from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)


# Regular expressions for clean structural HTML/storage format parsing
_HEADING_PATTERN = re.compile(r"<h([1-6])[^>]*>(.*?)</h\1>", re.IGNORECASE | re.DOTALL)
_TAG_CLEANER = re.compile(r"<[^>]+>")
_WHITESPACE_NORMALIZER = re.compile(r"\n{3,}")
_DEPRECATED_TITLE_PATTERN = re.compile(
    r"(?:\[(?:deprecated|archived|obsolete)\]|\b(?:deprecated|archived|obsolete)\b)",
    re.IGNORECASE,
)
_MEETING_TITLE_PATTERN = re.compile(
    r"(?:^|[\s\[\(\-_/:])"
    r"(?:meeting[\s_-]*notes?|retro(?:spective)?|stand[\s_-]*up|1[\s_-]*on[\s_-]*1|weekly[\s_-]*sync)"
    r"(?:$|[\s\]\)\-_/:,])",
    re.IGNORECASE,
)
_DRAFT_TITLE_PATTERN = re.compile(
    r"(?:\[(?:draft|wip)\]|\b(?:draft|wip)\b)",
    re.IGNORECASE,
)
_BOOST_TITLE_PATTERN = re.compile(
    r"\b(?:runbook|playbook|adr|rfc|architecture|sla|onboarding|policy)\b",
    re.IGNORECASE,
)
_TBD_TODO_PATTERN = re.compile(r"\b(?:TBD|TODO)\b")
_RESTRICTED_STATES = frozenset(
    {"restricted", "view_restricted", "read_restricted", "inherited_restricted"}
)


def _ensure_utc(dt: datetime) -> datetime:
    """Normalizes naive or offset datetimes to UTC."""
    if dt.tzinfo is None:
        return dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC)


def _extract_labels(raw_labels: Any) -> tuple[str, ...]:
    """Parses Confluence v2 or simplified list labels into a normalized tuple."""
    if not raw_labels:
        return ()
    items = raw_labels.get("results", []) if isinstance(raw_labels, dict) else raw_labels
    if not isinstance(items, (list, tuple)):
        return ()
    out: list[str] = []
    for entry in items:
        if isinstance(entry, dict):
            name = str(entry.get("name") or entry.get("label") or "").strip()
        else:
            name = str(entry).strip()
        if name:
            out.append(name)
    return tuple(out)


def _extract_principal_id(entry: Any) -> str | None:
    """Extracts a principal identifier from a Confluence user/group entry."""
    if isinstance(entry, str):
        val = entry.strip()
        return val or None
    if isinstance(entry, dict):
        for key in ("accountId", "username", "userKey", "id", "name", "email", "publicName"):
            raw = entry.get(key)
            if isinstance(raw, str) and raw.strip():
                return raw.strip()
    return None


def _extract_principals_from_container(container: Any, out: list[str]) -> None:
    """Appends user/group principals from a Confluence restrictions container."""
    if not isinstance(container, dict):
        return
    for key in ("user", "users", "group", "groups"):
        block = container.get(key)
        if isinstance(block, dict):
            items = block.get("results", [])
        elif isinstance(block, (list, tuple)):
            items = block
        else:
            continue
        if isinstance(items, (list, tuple)):
            for entry in items:
                pid = _extract_principal_id(entry)
                if pid:
                    out.append(pid)


def _parse_restriction_payload(data: dict[str, Any]) -> tuple[str, bool, tuple[str, ...]]:
    """Normalizes Confluence V2 restriction-state or inline restriction payloads."""
    raw_state = str(data.get("restrictionState") or data.get("restriction_state") or "").strip()
    state_lower = raw_state.lower()

    principals_raw: list[str] = []
    has_read_block = False

    restrictions = data.get("restrictions")
    if isinstance(restrictions, dict):
        read_block = restrictions.get("read") or restrictions.get("view")
        if isinstance(read_block, dict):
            has_read_block = True
            inner = read_block.get("restrictions")
            if isinstance(inner, dict):
                _extract_principals_from_container(inner, principals_raw)
            _extract_principals_from_container(read_block, principals_raw)
        _extract_principals_from_container(restrictions, principals_raw)

    operations = data.get("operations")
    if isinstance(operations, (list, tuple)):
        for op in operations:
            if isinstance(op, str):
                if op.strip().lower() in {"read", "view"}:
                    has_read_block = True
            elif isinstance(op, dict):
                op_name = str(op.get("operation") or op.get("key") or "").strip().lower()
                if op_name in {"read", "view"}:
                    has_read_block = True
                    inner_rest = op.get("restrictions")
                    if isinstance(inner_rest, dict):
                        _extract_principals_from_container(inner_rest, principals_raw)
                    _extract_principals_from_container(op, principals_raw)

    for top_key in ("allowedPrincipals", "allowed_principals", "principals"):
        top_vals = data.get(top_key)
        if isinstance(top_vals, (list, tuple)):
            for entry in top_vals:
                pid = _extract_principal_id(entry)
                if pid:
                    principals_raw.append(pid)

    _extract_principals_from_container(data, principals_raw)

    principals = tuple(dict.fromkeys(principals_raw))
    explicit_bool_restricted = bool(
        data.get("isRestricted")
        or data.get("is_restricted")
        or data.get("isViewRestricted")
        or data.get("is_view_restricted")
    )

    is_view_restricted = (
        state_lower in _RESTRICTED_STATES
        or has_read_block
        or explicit_bool_restricted
        or bool(principals)
    )
    if is_view_restricted:
        norm_state = state_lower if state_lower in _RESTRICTED_STATES else "view_restricted"
    else:
        norm_state = "unrestricted"

    return norm_state, is_view_restricted, principals


class ConfluencePageDTO(BaseModel):
    """Pydantic representation of an upstream Confluence page."""

    page_id: str
    space_key: str
    title: str
    version_number: int
    author_username: str
    source_url: str
    body_storage: str
    parent_id: str | None = None
    labels: tuple[str, ...] = ()
    status: str = "current"
    restriction_state: str = "unrestricted"
    view_restricted_principals: tuple[str, ...] | None = None
    ancestor_ids: tuple[str, ...] = ()
    created_at: datetime
    last_modified_at: datetime


class NoiseEvaluationResult(BaseModel):
    """Outcome of ConfluenceNoisePolicy evaluation for a single page."""

    action: Literal["exclude", "demote", "boost", "standard"]
    authority_weight: float
    reason_key: str
    reason_detail: str


class ConfluenceNoisePolicy(BaseModel):
    """Configurable lifecycle noise filter and authority weighting policy for Confluence pages."""

    exclude_personal_spaces: bool = True
    excluded_statuses: tuple[str, ...] = ("archived", "trashed", "deleted")
    deprecated_tokens: tuple[str, ...] = ("deprecated", "archived", "obsolete")
    meeting_tokens: tuple[str, ...] = (
        "meeting-notes",
        "meeting_notes",
        "meeting notes",
        "retro",
        "retrospective",
        "standup",
        "stand-up",
        "1-on-1",
        "weekly-sync",
    )
    draft_tokens: tuple[str, ...] = ("draft", "wip")
    boost_tokens: tuple[str, ...] = (
        "runbook",
        "playbook",
        "adr",
        "rfc",
        "architecture",
        "sla",
        "onboarding",
        "policy",
    )
    boilerplate_phrases: tuple[str, ...] = ("click here to edit",)
    boilerplate_tags: tuple[str, ...] = ("<ac:placeholder",)
    min_substantive_chars: int = Field(default=15, ge=1)
    draft_multiplier: float = Field(default=0.20, gt=0.0, le=1.0)
    boost_multiplier: float = Field(default=1.35, ge=1.0, le=2.0)
    max_authority_weight: float = Field(default=2.0, ge=1.0, le=5.0)

    def evaluate(
        self,
        page: ConfluencePageDTO,
        stripped_body: str,
        base_authority_weight: float = 1.0,
    ) -> NoiseEvaluationResult:
        """Evaluates whether a Confluence page is excluded, demoted, boosted, or standard."""
        space_clean = page.space_key.strip()
        if self.exclude_personal_spaces and space_clean.startswith("~"):
            return NoiseEvaluationResult(
                action="exclude",
                authority_weight=0.0,
                reason_key="personal_space",
                reason_detail=f"Excluded personal space '{space_clean}'",
            )

        status_norm = page.status.strip().lower()
        if status_norm in {s.lower() for s in self.excluded_statuses}:
            return NoiseEvaluationResult(
                action="exclude",
                authority_weight=0.0,
                reason_key="status_excluded",
                reason_detail=f"Excluded page status '{status_norm}'",
            )

        labels_lower = {lbl.strip().lower() for lbl in page.labels if lbl.strip()}
        title_lower = page.title.strip().lower()

        if any(tok in labels_lower for tok in self.deprecated_tokens) or (
            _DEPRECATED_TITLE_PATTERN.search(title_lower) is not None
        ):
            return NoiseEvaluationResult(
                action="exclude",
                authority_weight=0.0,
                reason_key="deprecated_or_archived",
                reason_detail=f"Excluded deprecated/archived page '{page.title}'",
            )

        if any(tok in labels_lower for tok in self.meeting_tokens) or (
            _MEETING_TITLE_PATTERN.search(title_lower) is not None
        ):
            return NoiseEvaluationResult(
                action="exclude",
                authority_weight=0.0,
                reason_key="meeting_notes",
                reason_detail=f"Excluded meeting/retro/standup page '{page.title}'",
            )

        raw_lower = page.body_storage.lower()
        stripped_clean = stripped_body.strip()
        stripped_lower = stripped_clean.lower()

        if any(tag in raw_lower for tag in self.boilerplate_tags) or any(
            phrase in stripped_lower for phrase in self.boilerplate_phrases
        ):
            return NoiseEvaluationResult(
                action="exclude",
                authority_weight=0.0,
                reason_key="template_boilerplate",
                reason_detail="Excluded Confluence template placeholder boilerplate",
            )

        if _TBD_TODO_PATTERN.search(stripped_clean):
            without_markers = _TBD_TODO_PATTERN.sub("", stripped_clean).strip(" \t\r\n.:;-")
            if len(without_markers) < self.min_substantive_chars or len(stripped_clean) < 120:
                return NoiseEvaluationResult(
                    action="exclude",
                    authority_weight=0.0,
                    reason_key="template_boilerplate",
                    reason_detail="Excluded TBD/TODO stub or template page",
                )

        if len(stripped_clean) < self.min_substantive_chars:
            return NoiseEvaluationResult(
                action="exclude",
                authority_weight=0.0,
                reason_key="stub_too_short",
                reason_detail=(
                    f"Excluded stub ({len(stripped_clean)} chars < {self.min_substantive_chars})"
                ),
            )

        if any(tok in labels_lower for tok in self.draft_tokens) or (
            _DRAFT_TITLE_PATTERN.search(title_lower) is not None
        ):
            demoted = round(
                min(
                    self.max_authority_weight,
                    max(0.01, base_authority_weight * self.draft_multiplier),
                ),
                4,
            )
            return NoiseEvaluationResult(
                action="demote",
                authority_weight=demoted,
                reason_key="draft_or_wip",
                reason_detail=f"Demoted draft/WIP page '{page.title}' to weight {demoted}",
            )

        if any(tok in labels_lower for tok in self.boost_tokens) or (
            _BOOST_TITLE_PATTERN.search(title_lower) is not None
        ):
            boosted = round(
                min(self.max_authority_weight, base_authority_weight * self.boost_multiplier),
                4,
            )
            return NoiseEvaluationResult(
                action="boost",
                authority_weight=boosted,
                reason_key="authoritative_boost",
                reason_detail=f"Boosted authoritative page '{page.title}' to weight {boosted}",
            )

        standard_weight = round(min(self.max_authority_weight, base_authority_weight), 4)
        return NoiseEvaluationResult(
            action="standard",
            authority_weight=standard_weight,
            reason_key="standard",
            reason_detail="Standard active Confluence page",
        )


class ConfluenceVerbatimChunk(BaseModel):
    """Verbatim text chunk enriched with Anthropic 50-token contextual header."""

    chunk_id: UUID = Field(default_factory=uuid4)
    page_id: str
    space_key: str
    page_title: str
    version_number: int
    section_heading: str
    contextual_header: str
    verbatim_content: str
    allowed_scopes: list[str]
    last_modified_at: datetime
    authority_weight: float = 1.0
    is_stale: bool = False
    stale_reason: str | None = None
    linked_jira_keys: list[str] = Field(default_factory=list)
    diagrams: list[dict[str, Any]] = Field(default_factory=list)
    macros_seen: list[str] = Field(default_factory=list)
    scrub_findings_count: int = 0
