"""Source-aware enterprise document chunker for Slack, Gmail, Linear, Jira, and Confluence."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date
from typing import Any
from uuid import UUID

from context_scout.agents.workflow_pkg.full_doc_mapreduce import parse_enterprise_doc_envelope
from context_scout.db.repositories import DocChunkRecord, deterministic_doc_chunk_uuid
from context_scout.schemas.contracts import DocumentScope

_CHAT_SOURCES = frozenset({"slack", "gmail", "fireflies"})
_TICKET_SOURCES = frozenset({"linear", "jira", "github", "hubspot"})
_MD_HEADING_RE = re.compile(r"^(#{1,4})\s+(.+)$", re.MULTILINE)


@dataclass(frozen=True)
class BenchRawDocument:
    """Normalized enterprise source document prior to chunking."""

    doc_id: str
    source_type: str
    title: str
    source_uri: str
    content: str
    allowed_scopes: list[str]
    published_date: date | None = None
    metadata_json: dict[str, Any] = field(default_factory=dict)
    is_stale: bool = False


def _split_windowed_lines(lines: list[str], max_chars: int) -> list[str]:
    windows: list[str] = []
    buf: list[str] = []
    cur_len = 0
    for line in lines:
        stripped = line.rstrip()
        if not stripped:
            continue
        if len(stripped) > max_chars:
            if buf:
                windows.append("\n".join(buf))
                buf = []
                cur_len = 0
            for i in range(0, len(stripped), max_chars):
                windows.append(stripped[i : i + max_chars])
            continue
        if buf and cur_len + len(stripped) + 1 > max_chars:
            windows.append("\n".join(buf))
            buf = [stripped]
            cur_len = len(stripped)
        else:
            buf.append(stripped)
            cur_len += len(stripped) + (1 if len(buf) > 1 else 0)
    if buf:
        windows.append("\n".join(buf))
    return windows or [""]


def _split_markdown_sections(text: str, max_chars: int) -> list[tuple[str, str]]:
    matches = list(_MD_HEADING_RE.finditer(text))
    if not matches:
        return [
            ("Main", body) for body in _split_windowed_lines(text.splitlines(), max_chars=max_chars)
        ]
    sections: list[tuple[str, str]] = []
    if matches[0].start() > 0:
        preamble = text[: matches[0].start()].strip()
        if preamble:
            for part in _split_windowed_lines(preamble.splitlines(), max_chars=max_chars):
                sections.append(("Overview", part))
    for idx, m in enumerate(matches):
        heading = m.group(2).strip()[:120]
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(text)
        body = text[m.end() : end].strip() or m.group(0)
        for part in _split_windowed_lines(body.splitlines(), max_chars=max_chars):
            sections.append((heading, part))
    return sections or [("Main", text[:max_chars])]


def chunk_enterprise_document(
    doc: BenchRawDocument,
    *,
    tenant_id: UUID,
    domain_id: str,
    max_chars: int = 1400,
    embedding_space_id: str = "embeddinggemma-2-768",
) -> list[DocChunkRecord]:
    """Chunks an enterprise document preserving chat turns, ticket metadata, or MD headings."""
    src_type = doc.source_type.strip().lower() or "enterprise_doc"
    raw_text = doc.content.strip()
    if not raw_text:
        return []
    envelope = parse_enterprise_doc_envelope(
        doc_id=doc.doc_id,
        title=doc.title,
        source_type=src_type,
        content=raw_text,
        raw_published_date=doc.published_date.isoformat() if doc.published_date else None,
    )
    text = envelope.clean_text.strip() or raw_text
    effective_pub_date = doc.published_date
    if effective_pub_date is None and envelope.date_iso:
        try:
            effective_pub_date = date.fromisoformat(envelope.date_iso)
        except ValueError:
            effective_pub_date = None
    merged_meta: dict[str, Any] = dict(doc.metadata_json)
    if envelope.author:
        merged_meta.setdefault("author", envelope.author)
    if envelope.recipients:
        merged_meta.setdefault("recipients", envelope.recipients)
    if envelope.subject:
        merged_meta.setdefault("subject", envelope.subject)
    if envelope.date_iso:
        merged_meta.setdefault("date_iso", envelope.date_iso)

    if src_type in _CHAT_SOURCES:
        bodies = _split_windowed_lines(text.splitlines(), max_chars=max_chars)
        chunks_meta = [(f"{src_type} thread part {i + 1}", b) for i, b in enumerate(bodies)]
    elif src_type in _TICKET_SOURCES:
        header = f"[{src_type} | {doc.title}]"
        eff_max = max(256, max_chars - len(header) - 1)
        bodies = _split_windowed_lines(text.splitlines(), max_chars=eff_max)
        chunks_meta = [
            (doc.title[:120], f"{header}\n{b}" if not b.startswith(header) else b) for b in bodies
        ]
    else:
        chunks_meta = _split_markdown_sections(text, max_chars=max_chars)

    records: list[DocChunkRecord] = []
    for ordinal, (heading, body) in enumerate(chunks_meta):
        if not body.strip():
            continue
        records.append(
            DocChunkRecord(
                chunk_id=deterministic_doc_chunk_uuid(tenant_id, domain_id, doc.doc_id, ordinal),
                tenant_id=tenant_id,
                domain_id=domain_id,
                doc_id=doc.doc_id,
                doc_title=doc.title,
                source_uri=doc.source_uri,
                market_scope=DocumentScope.ENTERPRISE_DOC,
                published_date=effective_pub_date,
                authority_weight=1.0,
                section_heading=heading or "Main",
                contextual_header=f"[{envelope.format_header_tag()} | {heading}]",
                verbatim_content=body,
                metadata_json=merged_meta,
                allowed_scopes=list(doc.allowed_scopes),
                embedding=[],
                embedding_space_id=embedding_space_id,
                source_type=src_type,
                is_stale=doc.is_stale,
                chunk_ordinal=ordinal,
            )
        )
    return records
