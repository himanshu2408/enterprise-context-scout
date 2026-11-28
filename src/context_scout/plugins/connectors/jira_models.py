"""Jira Cloud DTOs, staleness status sets, MR extractors, and Epic-Story-MR builders."""

from __future__ import annotations

import logging
import re
from collections.abc import Sequence
from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field

from context_scout.db.schema import JiraIssueRecord

logger = logging.getLogger(__name__)


STALE_STATUSES = frozenset(
    {
        "closed",
        "archived",
        "obsolete",
        "resolved (obsolete)",
        "resolved(obsolete)",
        "cancelled",
        "rejected",
        "wontfix",
        "won't fix",
        "wont fix",
        "won't do",
        "wont do",
        "wontdo",
        "abandoned",
    }
)
STALE_RESOLUTIONS = frozenset(
    {
        "won't fix",
        "wont fix",
        "wontfix",
        "won't do",
        "wont do",
        "wontdo",
        "abandoned",
        "duplicate",
        "incomplete",
        "cannot reproduce",
        "declined",
        "rejected",
        "cancelled",
        "obsolete",
    }
)


class JiraIssueLink(BaseModel):
    """Directed dependency between two Jira issues."""

    target_key: str
    link_type: str  # e.g. "blocks", "is_blocked_by", "relates_to", "parent", "subtask"
    target_status: str | None = None


class JiraCommentDTO(BaseModel):
    """Pydantic representation of a Jira issue comment with optional visibility ACL."""

    comment_id: str
    author: str = "unknown"
    body_text: str
    created_at: datetime
    updated_at: datetime
    visibility_type: str | None = None  # "role" or "group"
    visibility_value: str | None = None
    is_visibility_malformed: bool = False


class JiraIssueDTO(BaseModel):
    """Pydantic representation of an upstream Jira issue."""

    issue_id: str
    issue_key: str = Field(pattern=r"^[A-Z][A-Z0-9]+-[0-9]+$")
    project_key: str
    summary: str
    issue_type: str
    status: str
    resolution: str | None = None
    assignee: str | None = None
    reporter: str | None = None
    source_url: str
    description_text: str
    acceptance_criteria: str | None = None
    linked_issues: list[JiraIssueLink] = Field(default_factory=list)
    epic_key: str | None = None
    parent_issue_key: str | None = None
    linked_mrs: list[str] = Field(default_factory=list)
    security_level_id: str | None = None
    security_level_name: str | None = None
    security_level_principals: tuple[str, ...] | None = None
    browse_principals: tuple[str, ...] | None = None
    comments: list[JiraCommentDTO] = Field(default_factory=list)
    created_at: datetime
    updated_at: datetime


_JIRA_KEY_EXACT_RE = re.compile(r"^[A-Z][A-Z0-9]+-[0-9]+$")
_GL_MR_URL_RE = re.compile(r"https?://[^\s)\]'\"<>]+/-/merge_requests/\d+")
_GH_PR_URL_RE = re.compile(r"https?://[^\s)\]'\"<>]+/pull/\d+")
_GL_MR_SHORT_RE = re.compile(
    r"(?:^|[\s(\[,])((?:[A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+)+)?![0-9]+)(?=$|[\s)\],.;:])"
)
_GH_PR_SHORT_RE = re.compile(r"\b([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+#[0-9]+)\b")


def extract_linked_mrs(
    *,
    raw: dict[str, Any] | None = None,
    fields: dict[str, Any] | None = None,
    texts: Sequence[str | None] = (),
) -> list[str]:
    """Extract deduplicated GitLab MR / GitHub PR references from Jira payloads & prose."""
    found: list[str] = []
    seen: set[str] = set()

    def _add(ref: str) -> None:
        cleaned = ref.strip().rstrip(".,;:)")
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            found.append(cleaned)

    for container in (raw, fields):
        if not isinstance(container, dict):
            continue
        dev_mrs = container.get("customfield_dev_mrs")
        if isinstance(dev_mrs, list):
            for entry in dev_mrs:
                if isinstance(entry, str):
                    _add(entry)
                elif isinstance(entry, dict) and entry.get("url"):
                    _add(str(entry["url"]))
        remotelinks = container.get("remotelinks")
        if isinstance(remotelinks, list):
            for rl in remotelinks:
                if isinstance(rl, str):
                    _add(rl)
                elif isinstance(rl, dict):
                    obj = rl.get("object") if isinstance(rl.get("object"), dict) else rl
                    url_val = str(obj.get("url", "")) if isinstance(obj, dict) else ""
                    if "/merge_requests/" in url_val or "/pull/" in url_val:
                        _add(url_val)

    for text in texts:
        if not text:
            continue
        for pat in (_GL_MR_URL_RE, _GH_PR_URL_RE, _GL_MR_SHORT_RE, _GH_PR_SHORT_RE):
            for m in pat.finditer(text):
                val = m.group(1) if m.lastindex else m.group(0)
                _add(val)

    return found


def build_epic_story_mr_hierarchy(
    issues: Sequence[JiraIssueDTO | JiraIssueRecord],
    *,
    allowed_scopes: Sequence[str] | None = None,
    scope_resolver: Any | None = None,
) -> dict[str, Any]:
    """Assemble Epic -> Story -> Subtask -> MR hierarchy strictly bounded by allowed_scopes."""
    principal_scopes = (
        {s.strip() for s in allowed_scopes if s and s.strip()}
        if allowed_scopes is not None
        else None
    )

    normalized: list[dict[str, Any]] = []
    for item in issues:
        if isinstance(item, JiraIssueDTO):
            scopes = (
                scope_resolver(item)
                if scope_resolver is not None
                else list(item.browse_principals or ())
            )
            linked_mrs = list(
                item.linked_mrs
                or extract_linked_mrs(
                    texts=[
                        item.summary,
                        item.description_text,
                        item.acceptance_criteria,
                        *(c.body_text for c in item.comments),
                    ]
                )
            )
            linked_list = [lk.model_dump() for lk in item.linked_issues]
            entry: dict[str, Any] = {
                "issue_key": item.issue_key,
                "summary": item.summary,
                "issue_type": item.issue_type,
                "status": item.status,
                "epic_key": item.epic_key,
                "parent_issue_key": item.parent_issue_key,
                "linked_mrs": linked_mrs,
                "linked_issues": linked_list,
                "allowed_scopes": list(scopes),
            }
        else:
            scopes = list(item.allowed_scopes)
            entry = {
                "issue_key": item.issue_key,
                "summary": item.summary,
                "issue_type": item.issue_type,
                "status": item.status,
                "epic_key": item.epic_key,
                "parent_issue_key": item.parent_issue_key,
                "linked_mrs": list(item.linked_mrs),
                "linked_issues": list(item.linked_issues),
                "allowed_scopes": scopes,
            }

        if principal_scopes is not None:
            item_scopes = {s.strip() for s in entry["allowed_scopes"] if s and s.strip()}
            if not item_scopes.intersection(principal_scopes):
                continue
        normalized.append(entry)

    by_key = {e["issue_key"]: e for e in normalized}
    epics_map: dict[str, dict[str, Any]] = {}
    for e in normalized:
        if str(e["issue_type"]).strip().lower() == "epic":
            epics_map[e["issue_key"]] = {
                "epic_key": e["issue_key"],
                "summary": e["summary"],
                "status": e["status"],
                "linked_mrs": list(e["linked_mrs"]),
                "stories": [],
                "all_linked_mrs": set(e["linked_mrs"]),
            }

    subtasks_by_parent: dict[str, list[dict[str, Any]]] = {}
    stories: list[dict[str, Any]] = []
    for e in normalized:
        if e["issue_key"] in epics_map:
            continue
        it_low = str(e["issue_type"]).strip().lower()
        p_key = e.get("parent_issue_key")
        if (
            it_low in {"sub-task", "subtask"}
            and p_key
            and p_key in by_key
            and p_key not in epics_map
        ):
            subtasks_by_parent.setdefault(p_key, []).append(
                {
                    "issue_key": e["issue_key"],
                    "summary": e["summary"],
                    "issue_type": e["issue_type"],
                    "status": e["status"],
                    "linked_mrs": sorted(set(e["linked_mrs"])),
                }
            )
        else:
            stories.append(e)

    orphans: list[dict[str, Any]] = []
    for st in stories:
        target_epic = st.get("epic_key")
        if not target_epic and st.get("parent_issue_key") in epics_map:
            target_epic = st["parent_issue_key"]

        subs = sorted(subtasks_by_parent.get(st["issue_key"], []), key=lambda x: x["issue_key"])
        combined_story_mrs = sorted(
            set(st["linked_mrs"]).union(*(set(s["linked_mrs"]) for s in subs))
        )
        story_node = {
            "issue_key": st["issue_key"],
            "summary": st["summary"],
            "issue_type": st["issue_type"],
            "status": st["status"],
            "linked_mrs": combined_story_mrs,
            "subtasks": subs,
        }
        if target_epic and target_epic in epics_map:
            epic_bucket = epics_map[target_epic]
            epic_bucket["stories"].append(story_node)
            epic_bucket["all_linked_mrs"].update(combined_story_mrs)
        else:
            # Never leak details of an invisible/restricted Epic in orphan output.
            orphans.append(story_node)

    epics_out: list[dict[str, Any]] = []
    for epic_key in sorted(epics_map):
        bucket = epics_map[epic_key]
        bucket["stories"].sort(key=lambda s: s["issue_key"])
        epics_out.append(
            {
                "epic_key": bucket["epic_key"],
                "summary": bucket["summary"],
                "status": bucket["status"],
                "linked_mrs": sorted(set(bucket["linked_mrs"])),
                "stories": bucket["stories"],
                "all_linked_mrs": sorted(bucket["all_linked_mrs"]),
            }
        )

    orphans.sort(key=lambda o: o["issue_key"])
    return {"epics": epics_out, "orphan_issues": orphans}
