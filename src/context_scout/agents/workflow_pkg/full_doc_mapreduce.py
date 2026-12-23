"""Full-document reconstruction, enterprise envelope parsing, and Map-Reduce synthesis."""

from __future__ import annotations

import inspect
import json
import logging
import re
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

from context_scout.db.repositories import DocChunkRecord
from context_scout.security.guardrails import (
    frame_untrusted_content,
    generate_untrusted_nonce,
)

logger = logging.getLogger(__name__)

_ISO_DATE_RE = re.compile(r"\b(20\d{2}|19\d{2})-(0[1-9]|1[0-2])-(0[1-9]|[12]\d|3[01])\b")
_HEADER_LINE_RE = re.compile(
    r"^(From|To|Cc|Bcc|Date|Sent|Subject|Author|Organizer|Owner|Assignee|Created|Updated|Title)\s*:\s*(.+)$",
    re.IGNORECASE | re.MULTILINE,
)
_SPEAKER_LINE_RE = re.compile(r"^([A-Za-z][A-Za-z0-9 ._-]{1,40}):\s+", re.MULTILINE)


_ISO_TIMESTAMP_TIME_RE = re.compile(r"\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}")
_CONNECTOR_SOURCE_TYPES = frozenset(
    {
        "confluence",
        "jira",
        "slack",
        "gmail",
        "github",
        "gitlab",
        "linear",
        "hubspot",
        "fireflies",
        "enterprise_doc",
        "markdown",
        "pdf",
        "notion",
        "news",
    }
)
_UPPER_MEDIA_ACRONYMS = frozenset(
    {"CBS", "BBC", "CNBC", "ESPN", "IGN", "FOX", "CNN", "USA", "NYT", "AP"}
)
_LOWER_OUTLET_WORDS = frozenset({"and", "for", "the", "of", "in", "on", "at", "to", "or"})


@dataclass(slots=True)
class EnterpriseDocEnvelope:
    """Structured metadata extracted from raw enterprise document headers."""

    doc_id: str
    source_type: str
    title: str
    author: str = ""
    recipients: str = ""
    subject: str = ""
    date_iso: str = ""
    date_raw: str = ""
    published_at_display: str = ""
    outlet: str = ""
    clean_text: str = ""

    def format_header_tag(self) -> str:
        """Return a compact metadata tag for retriever summaries and Map prompts."""
        src_disp = self.outlet or self.source_type or "doc"
        parts = [self.doc_id or "unknown", src_disp]
        if self.published_at_display:
            parts.append(self.published_at_display)
        elif self.date_iso:
            parts.append(self.date_iso)
        elif self.date_raw:
            parts.append(self.date_raw[:24])
        if self.author:
            parts.append(f"author={self.author[:48]}")
        if self.subject and self.subject.lower() != self.title.lower():
            parts.append(f"subject={self.subject[:64]}")
        return " | ".join(parts)


@dataclass(slots=True)
class ReconstructedDocument:
    """Ordered full document reconstructed from DocChunkRecords with parsed envelope."""

    doc_id: str
    title: str
    source_type: str
    source_uri: str
    envelope: EnterpriseDocEnvelope
    full_text: str
    bounded_text: str
    chunks: list[DocChunkRecord] = field(default_factory=list)
    score: float = 0.0


def _normalize_date_iso(raw_date: str) -> str:
    """Best-effort normalization of RFC-2822 / ISO / US date strings to YYYY-MM-DD."""
    cleaned = str(raw_date or "").strip()
    if not cleaned:
        return ""
    m = _ISO_DATE_RE.search(cleaned)
    if m:
        return m.group(0)
    for fmt in (
        "%a, %d %b %Y %H:%M:%S %z",
        "%d %b %Y %H:%M:%S %z",
        "%a, %d %b %Y %H:%M:%S",
        "%d %b %Y",
        "%b %d, %Y",
        "%B %d, %Y",
        "%Y/%m/%d",
    ):
        try:
            dt = datetime.strptime(cleaned[:31].strip(), fmt)
            return dt.strftime("%Y-%m-%d")
        except ValueError:
            continue
    return ""


def _decode_json_email_payload(raw_text: str) -> str:
    """Unwrap serialized JSON string arrays used by Gmail benchmark exports."""
    stripped = raw_text.lstrip()
    if not stripped.startswith("["):
        return raw_text
    try:
        loaded = json.loads(stripped)
        if isinstance(loaded, list) and loaded and all(isinstance(x, str) for x in loaded):
            return "\n\n---\n\n".join(x.strip() for x in loaded if x.strip())
    except (json.JSONDecodeError, TypeError, ValueError):
        logger.debug("full_doc_mapreduce_json_email_decode_fallback")
    if stripped.startswith('["') and stripped.endswith('"]'):
        inner = stripped[2:-2]
        return inner.replace("\\r\\n", "\n").replace("\\n", "\n").replace('\\"', '"')
    return raw_text


def _format_published_at_display(raw_ts: str) -> tuple[str, str]:
    """Returns (YYYY-MM-DD, 'ISO_UTC (Month D, YYYY HH:MM UTC)') when time-of-day exists."""
    cleaned = str(raw_ts or "").strip()
    if not cleaned or not _ISO_TIMESTAMP_TIME_RE.search(cleaned):
        return "", ""
    try:
        dt = datetime.fromisoformat(cleaned.replace("Z", "+00:00"))
    except ValueError:
        return "", ""
    dt_utc = dt.replace(tzinfo=UTC) if dt.tzinfo is None else dt.astimezone(UTC)
    iso_utc = dt_utc.strftime("%Y-%m-%dT%H:%M:%SZ")
    human_utc = (
        f"{dt_utc.strftime('%B')} {dt_utc.day}, {dt_utc.year} {dt_utc.strftime('%H:%M')} UTC"
    )
    return dt_utc.strftime("%Y-%m-%d"), f"{iso_utc} ({human_utc})"


def _format_outlet_display(source_type: str, metadata_json: Mapping[str, Any] | None = None) -> str:
    """Preserves original-case outlet/source from metadata or smart-formats news outlets."""
    meta = metadata_json if isinstance(metadata_json, Mapping) else {}
    explicit = str(meta.get("source") or meta.get("outlet") or "").strip()
    if explicit:
        return explicit
    raw_src = str(source_type or "").strip()
    if (
        not raw_src
        or raw_src.lower() in _CONNECTOR_SOURCE_TYPES
        or any(c.isupper() for c in raw_src)
    ):
        return raw_src
    tokens = raw_src.split()
    formatted: list[str] = []
    for idx, tok in enumerate(tokens):
        upper = tok.upper()
        if upper in _UPPER_MEDIA_ACRONYMS:
            formatted.append(upper)
        elif idx > 0 and tok.lower() in _LOWER_OUTLET_WORDS:
            formatted.append(tok.lower())
        elif "." in tok:
            formatted.append(tok)
        else:
            formatted.append(tok.capitalize())
    return " ".join(formatted)


def parse_enterprise_doc_envelope(
    *,
    doc_id: str = "",
    title: str = "",
    source_type: str = "",
    content: str = "",
    raw_published_date: str | None = None,
    metadata_json: Mapping[str, Any] | None = None,
) -> EnterpriseDocEnvelope:
    """Extract structured enterprise envelope metadata from raw document text & metadata."""
    clean_text = _decode_json_email_payload(str(content or ""))
    head = clean_text[:2400]
    meta = metadata_json if isinstance(metadata_json, Mapping) else {}
    author = ""
    recipients_parts: list[str] = []
    subject = ""
    meta_pub = str(meta.get("published_at") or "").strip()
    date_raw = meta_pub or str(raw_published_date or "").strip()

    for match in _HEADER_LINE_RE.finditer(head):
        key = match.group(1).strip().lower()
        val = match.group(2).strip()
        if not val:
            continue
        if key in ("from", "author", "organizer", "owner", "assignee") and not author:
            author = val[:120]
        elif key in ("to", "cc") and len(recipients_parts) < 3:
            recipients_parts.append(f"{key.title()}: {val[:100]}")
        elif key in ("subject", "title") and not subject:
            subject = val[:160]
        elif key in ("date", "sent", "created", "updated") and not date_raw:
            date_raw = val[:80]

    if not author and source_type.lower() in ("slack", "fireflies", "transcript"):
        spk = _SPEAKER_LINE_RE.search(head)
        if spk:
            author = spk.group(1).strip()[:80]
    if not author:
        meta_author = str(meta.get("author") or "").strip()
        if meta_author:
            author = meta_author[:120]

    date_iso, published_at_display = _format_published_at_display(meta_pub or date_raw)
    if not date_iso:
        date_iso = _normalize_date_iso(date_raw)
    if not date_iso:
        m = _ISO_DATE_RE.search(head)
        if m:
            date_iso = m.group(0)
            if not date_raw:
                date_raw = date_iso
    outlet = _format_outlet_display(source_type, meta)

    return EnterpriseDocEnvelope(
        doc_id=str(doc_id or "").strip(),
        source_type=str(source_type or "").strip(),
        title=str(title or "").strip(),
        author=author,
        recipients="; ".join(recipients_parts),
        subject=subject,
        date_iso=date_iso,
        date_raw=date_raw,
        published_at_display=published_at_display,
        outlet=outlet,
        clean_text=clean_text,
    )


def _collect_anchor_positions(
    text_low: str,
    *,
    anchor_snippets: Sequence[str],
    terms: Sequence[str],
) -> list[int]:
    """Finds sorted character offsets matching retrieved anchor snippets or query terms."""
    anchor_positions: list[int] = []
    for snip in anchor_snippets:
        unwrapped = _decode_json_email_payload(str(snip or "")).strip().lower()
        for frag in (unwrapped[:64], unwrapped[len(unwrapped) // 2 : len(unwrapped) // 2 + 64]):
            needle = frag.strip()
            if len(needle) >= 16:
                pos = text_low.find(needle)
                if pos >= 0:
                    anchor_positions.append(pos)
                    break
    term_positions: list[int] = []
    for term in terms:
        pos = text_low.find(term)
        if pos >= 0:
            term_positions.append(pos)
    anchor_positions.sort()
    term_positions.sort()
    chosen = list(anchor_positions[:3])
    for tp in term_positions:
        if len(chosen) >= 4:
            break
        if all(abs(tp - ap) > 200 for ap in chosen):
            chosen.append(tp)
    chosen.sort()
    return chosen


def _smart_bound_document_text(
    clean_text: str,
    *,
    max_chars: int = 24_000,
    query_terms: Sequence[str] = (),
    anchor_snippets: Sequence[str] = (),
) -> str:
    """Retain full text up to max_chars; compact anchor window <=1.8k; else head+mid+tail."""
    if len(clean_text) <= max_chars:
        return clean_text
    terms = [t.lower() for t in query_terms if len(t.strip()) >= 3][:8]
    if max_chars <= 1_800:
        positions = _collect_anchor_positions(
            clean_text.lower(), anchor_snippets=anchor_snippets, terms=terms
        )
        body_budget = max(200, max_chars - 12)
        if positions:
            start = max(0, positions[0] - body_budget // 3)
            if start + body_budget > len(clean_text):
                start = max(0, len(clean_text) - body_budget)
            end = min(len(clean_text), start + body_budget)
            excerpt = clean_text[start:end].strip()
            prefix = "[...] " if start > 0 else ""
            suffix = " [...]" if end < len(clean_text) else ""
            return f"{prefix}{excerpt}{suffix}"[:max_chars]
        return clean_text[: max(1, max_chars - 6)].rstrip() + " [...]"

    head_budget = max(400, max_chars // 3)
    tail_budget = max(400, max_chars // 3)
    mid_budget = max(200, max_chars - head_budget - tail_budget)
    head = clean_text[:head_budget]
    tail = clean_text[-tail_budget:]
    middle = clean_text[head_budget:-tail_budget]

    mid_snippet = ""
    if (anchor_snippets or terms) and middle:
        chosen_positions = _collect_anchor_positions(
            middle.lower(), anchor_snippets=anchor_snippets, terms=terms
        )
        if chosen_positions:
            win_size = min(mid_budget, max(400, mid_budget // min(len(chosen_positions), 3)))
            parts: list[str] = []
            used = 0
            last_end = -1
            for pos in chosen_positions[:4]:
                start = max(last_end + 1, pos - win_size // 3)
                end = min(len(middle), start + win_size)
                if end <= start or used + (end - start) > mid_budget:
                    continue
                parts.append(middle[start:end].strip())
                used += end - start
                last_end = end
            if parts:
                mid_snippet = "\n[... middle excerpt ...]\n".join(parts)

    if not mid_snippet and middle:
        mid_snippet = middle[:mid_budget].strip()

    return (
        f"{head.rstrip()}\n\n[... truncated ...]\n\n"
        f"{mid_snippet}\n\n[... truncated ...]\n\n"
        f"{tail.lstrip()}"
    )


def reconstruct_and_parse_enterprise_doc(
    doc_id: str,
    chunks: Sequence[DocChunkRecord],
    *,
    max_chars: int = 24_000,
    query_terms: Sequence[str] = (),
    anchor_snippets: Sequence[str] = (),
    score: float = 0.0,
) -> ReconstructedDocument | None:
    """Reconstruct ordered document text and structured envelope from DocChunkRecords."""
    ordered = sorted(chunks, key=lambda c: (c.chunk_ordinal, str(c.chunk_id)))
    if not ordered:
        return None
    first = ordered[0]
    joined_raw = "\n\n".join(
        c.verbatim_content.strip() for c in ordered if c.verbatim_content.strip()
    )
    meta = next(
        (
            c.metadata_json
            for c in ordered
            if isinstance(getattr(c, "metadata_json", None), Mapping) and c.metadata_json
        ),
        first.metadata_json,
    )
    raw_date = first.published_date.isoformat() if first.published_date else None
    envelope = parse_enterprise_doc_envelope(
        doc_id=doc_id or first.doc_id,
        title=first.doc_title,
        source_type=first.source_type,
        content=joined_raw,
        raw_published_date=raw_date,
        metadata_json=meta if isinstance(meta, Mapping) else None,
    )
    bounded = _smart_bound_document_text(
        envelope.clean_text,
        max_chars=max_chars,
        query_terms=query_terms,
        anchor_snippets=anchor_snippets,
    )
    return ReconstructedDocument(
        doc_id=doc_id or first.doc_id,
        title=first.doc_title,
        source_type=first.source_type,
        source_uri=first.source_uri,
        envelope=envelope,
        full_text=envelope.clean_text,
        bounded_text=bounded,
        chunks=list(ordered),
        score=score,
    )


def hydrate_docs_and_promote_multidoc(
    *,
    fresh_chunks: list[DocChunkRecord],
    local_doc_scores: Mapping[str, float],
    effective_multi_doc_mode: bool | None,
    user_prompt: str,
    single_max_docs: int,
    active_principal: Any,
    domain_id: str,
    hydrate_target_repo: Any,
    can_hydrate: bool,
) -> tuple[list[DocChunkRecord], bool | None, dict[str, list[str]]]:
    """Promotes live/cached multi_doc_mode, extracts Layer-A anchors, and hydrates full docs."""
    from context_scout.agents.workflow_pkg.agentic_doc_tools import detect_multi_doc_cues
    from context_scout.agents.workflow_pkg.synthesis_prompt_repair import (
        should_promote_post_retrieval_multi_doc,
    )

    promoted_mode = effective_multi_doc_mode
    if promoted_mode is not True and (
        detect_multi_doc_cues(user_prompt)
        or should_promote_post_retrieval_multi_doc(
            local_doc_scores, fresh_chunks, user_prompt=user_prompt
        )
    ):
        promoted_mode = True

    anchor_ordinals_by_doc: dict[str, list[int]] = defaultdict(list)
    anchor_snippets_by_doc: dict[str, list[str]] = defaultdict(list)
    for ch in fresh_chunks:
        did = str(ch.doc_id)
        ord_val = int(getattr(ch, "chunk_ordinal", 0))
        if ord_val not in anchor_ordinals_by_doc[did]:
            anchor_ordinals_by_doc[did].append(ord_val)
        txt = str(getattr(ch, "verbatim_content", "") or "").strip()
        if txt:
            anchor_snippets_by_doc[did].append(txt)

    if not can_hydrate or not fresh_chunks:
        return fresh_chunks, promoted_mode, dict(anchor_snippets_by_doc)

    hydrate_top_n = 14 if promoted_mode is not False else max(10, int(single_max_docs))
    seen_order: list[str] = []
    for ch in fresh_chunks:
        if ch.doc_id not in seen_order:
            seen_order.append(ch.doc_id)
    ordered_top_ids = sorted(
        seen_order,
        key=lambda did: (-float(local_doc_scores.get(did, 0.0)), seen_order.index(did)),
    )[:hydrate_top_n]
    fetch_fn = hydrate_target_repo.fetch_full_documents_by_ids
    try:
        sig = inspect.signature(fetch_fn)
        accepts_anchors = "anchor_ordinals_by_doc" in sig.parameters or any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
        )
    except (TypeError, ValueError):
        accepts_anchors = False
    fetch_kwargs: dict[str, Any] = {"max_chunks_per_doc": 24}
    if accepts_anchors and anchor_ordinals_by_doc:
        fetch_kwargs["anchor_ordinals_by_doc"] = {
            did: anchor_ordinals_by_doc[did]
            for did in ordered_top_ids
            if did in anchor_ordinals_by_doc
        }
    full_by_doc = fetch_fn(active_principal, domain_id, ordered_top_ids, **fetch_kwargs)
    if not full_by_doc:
        return fresh_chunks, promoted_mode, dict(anchor_snippets_by_doc)

    merged: list[DocChunkRecord] = []
    seen_hydrated_cids: set[str] = set()
    for did in ordered_top_ids:
        for fc in full_by_doc.get(did, ()):
            if bool(getattr(fc, "is_stale", False)):
                continue
            cid_s = str(fc.chunk_id)
            if cid_s not in seen_hydrated_cids:
                seen_hydrated_cids.add(cid_s)
                merged.append(fc)
    for ch in fresh_chunks:
        cid_s = str(ch.chunk_id)
        if cid_s not in seen_hydrated_cids:
            seen_hydrated_cids.add(cid_s)
            merged.append(ch)
    return merged, promoted_mode, dict(anchor_snippets_by_doc)


def _render_doc_entry(
    *,
    rec: ReconstructedDocument,
    idx: int,
    active_nonce: str,
    alias_start: int,
    use_compact: bool,
    recency_header: str = "",
) -> tuple[str, list[tuple[str, DocChunkRecord]]]:
    """Frame one reconstructed document in compact-alias or legacy format."""
    rep_chunk = rec.chunks[0]
    eff_str = (
        rec.envelope.published_at_display
        or rec.envelope.date_iso
        or (rep_chunk.published_date.isoformat() if rep_chunk.published_date else "unknown")
    )
    author_str = rec.envelope.author or "unknown"
    source_disp = rec.envelope.outlet or rec.source_type
    raw_scope = getattr(rep_chunk, "market_scope", None)
    scope_str = str(getattr(raw_scope, "value", raw_scope) or "GLOBAL")
    rendered_body = rec.bounded_text
    pending_aliases: list[tuple[str, DocChunkRecord]] = []
    rep_alias = ""

    if len(rec.chunks) > 1:
        boundaries: list[tuple[int, DocChunkRecord]] = []
        search_from = 0
        for ch in rec.chunks:
            snippet = _decode_json_email_payload(ch.verbatim_content or "").strip()[:40]
            if not snippet:
                continue
            found_at = rendered_body.find(snippet, search_from)
            if found_at >= 0:
                boundaries.append((found_at, ch))
                search_from = found_at
        next_num = alias_start + 1
        if use_compact and not any(ch is rep_chunk for _, ch in boundaries):
            rep_alias = f"C{next_num}"
            pending_aliases.append((rep_alias, rep_chunk))
            next_num += 1
        chunk_lines_out: list[str] = []
        search_from = 0
        for found_at, ch in boundaries:
            if use_compact:
                alias = f"C{next_num}"
                next_num += 1
                pending_aliases.append((alias, ch))
                if ch is rep_chunk:
                    rep_alias = alias
                marker = f"[{alias}]"
            else:
                marker = f"[chunk_id={ch.chunk_id}]"
            if found_at > search_from:
                chunk_lines_out.append(rendered_body[search_from:found_at].rstrip())
            chunk_lines_out.append(marker)
            search_from = found_at
        if chunk_lines_out:
            if search_from < len(rendered_body):
                chunk_lines_out.append(rendered_body[search_from:])
            rendered_body = "\n".join(p for p in chunk_lines_out if p)
    elif use_compact:
        rep_alias = f"C{alias_start + 1}"
        pending_aliases.append((rep_alias, rep_chunk))

    did_seg = f" did=D{idx + 1} |" if use_compact else ""
    cid_seg = f" cid={rep_alias} |" if use_compact else ""
    recency_tag = recency_header.strip() if recency_header else ""
    recency_seg = f" {recency_tag} |" if recency_tag else ""
    extra_meta = "" if use_compact else f"doc_id: {rec.doc_id}\ndoc_title: {rec.title}\n"
    untrusted_doc_text = (
        f"[Rank #{idx + 1} |{did_seg}{cid_seg}{recency_seg} doc_id={rec.doc_id} | "
        f"source_type={source_disp} | effective_date={eff_str} | author={author_str} | "
        f"title={rec.title}]\n"
        f"{extra_meta}"
        f"source_uri: {rec.source_uri}\n"
        f"section_heading: {rep_chunk.section_heading}\n"
        f"market_scope: {scope_str}\n"
        f"verbatim_content:\n{rendered_body}"
    )
    chunk_lbl = (
        f"{rep_alias} | chunk_id={rep_chunk.chunk_id}"
        if use_compact
        else f"chunk_id={rep_chunk.chunk_id}"
    )
    framed = frame_untrusted_content(
        untrusted_doc_text,
        source_id=str(rep_chunk.chunk_id),
        domain_id=str(getattr(rep_chunk, "domain_id", "default") or "default"),
        nonce=active_nonce,
    )
    return f"Retrieved Corpus Chunk ({chunk_lbl}):\n{framed}", pending_aliases


def format_reconstructed_full_docs_for_synthesis(
    chunks: Sequence[DocChunkRecord],
    *,
    user_prompt: str,
    doc_scores: Mapping[str, float] | None = None,
    max_docs: int = 5,
    max_chars_top_docs: int = 9_500,
    max_chars_later_docs: int = 4_000,
    max_total_chars: int = 44_000,
    top_doc_count: int = 4,
    nonce: str | None = None,
    anchor_snippets_by_doc: Mapping[str, Sequence[str]] | None = None,
    out_chunk_alias_map: dict[str, DocChunkRecord] | None = None,
) -> list[str]:
    """Format reconstructed full documents in cross-encoder rank order with nonce framing."""
    if not chunks:
        return []
    active_nonce = nonce or generate_untrusted_nonce()
    grouped: dict[str, list[DocChunkRecord]] = defaultdict(list)
    first_seen: dict[str, int] = {}
    for ch in chunks:
        if ch.doc_id not in first_seen:
            first_seen[ch.doc_id] = len(first_seen)
        grouped[ch.doc_id].append(ch)
    scores = doc_scores or {}
    ordered_doc_ids = sorted(
        grouped.keys(),
        key=lambda did: (-float(scores.get(did, 0.0)), first_seen[did]),
    )[: max(1, int(max_docs))]

    query_terms = [w for w in re.findall(r"[A-Za-z0-9_-]{3,}", user_prompt)]
    use_compact = out_chunk_alias_map is not None
    est_frame = 520 if use_compact else 760
    reserve_per_doc = 950 if use_compact else 1_400
    tag_weight = 8 if use_compact else 52
    alias_seq = len(out_chunk_alias_map) if out_chunk_alias_map is not None else 0

    from context_scout.db.repos.pg_doc_graph_tools import build_doc_recency_metadata_map

    recency_by_doc = build_doc_recency_metadata_map(chunks)
    formatted: list[str] = []
    used = 0
    for idx, did in enumerate(ordered_doc_ids):
        doc_chunks = grouped[did]
        doc_anchors = (anchor_snippets_by_doc or {}).get(did, ())
        docs_left = max(1, len(ordered_doc_ids) - idx)
        docs_after = max(0, docs_left - 1)
        inline_tag_overhead = 0 if len(doc_chunks) <= 1 else len(doc_chunks) * tag_weight

        doc_budget = max_chars_top_docs if idx < top_doc_count else max_chars_later_docs
        if idx < top_doc_count and docs_after > 0:
            avail = (
                max_total_chars
                - used
                - docs_after * reserve_per_doc
                - est_frame
                - inline_tag_overhead
                - 124
            )
            if avail < doc_budget:
                doc_budget = max(240, avail)
        elif idx >= top_doc_count and max_total_chars > used:
            fair_body = max(
                240, ((max_total_chars - used) // docs_left) - est_frame - inline_tag_overhead
            )
            doc_budget = min(doc_budget, fair_body)

        rec = reconstruct_and_parse_enterprise_doc(
            did,
            doc_chunks,
            max_chars=doc_budget,
            query_terms=query_terms,
            anchor_snippets=doc_anchors,
            score=float(scores.get(did, 0.0)),
        )
        if rec is None or not rec.bounded_text.strip():
            continue

        render_kw: dict[str, Any] = {
            "rec": rec,
            "idx": idx,
            "active_nonce": active_nonce,
            "alias_start": alias_seq,
            "use_compact": use_compact,
            "recency_header": recency_by_doc.get(did, ""),
        }
        entry, pending_aliases = _render_doc_entry(**render_kw)
        entry_limit = max_total_chars - docs_after * 450
        for target_limit in (entry_limit, max_total_chars):
            if used + len(entry) <= target_limit:
                break
            excess = (used + len(entry)) - target_limit
            raw_new = min(doc_budget, len(rec.bounded_text)) - excess
            rebound_budget = max(160, raw_new - (124 if raw_new > 1_800 else 0))
            rebounded = _smart_bound_document_text(
                rec.full_text,
                max_chars=rebound_budget,
                query_terms=query_terms,
                anchor_snippets=doc_anchors,
            )
            if rebounded.strip():
                rec.bounded_text = rebounded
                doc_budget = rebound_budget
                entry, pending_aliases = _render_doc_entry(**render_kw)
        if used + len(entry) > max_total_chars and formatted:
            break
        if out_chunk_alias_map is not None:
            for alias, ch in pending_aliases:
                out_chunk_alias_map[alias] = ch
            alias_seq += len(pending_aliases)
        formatted.append(entry)
        used += len(entry)
    return formatted


_LAZY_EFM_EXPORTS = frozenset(
    {
        "MapDocExtraction",
        "_anchor_quotes_to_chunks",
        "_build_map_batches",
        "_extract_json_object",
        "_invoke_llm",
        "_quote_overlaps_chunk",
        "_run_map_batch",
        "align_quote_span_to_chunk_content",
        "normalize_chunk_alias",
        "normalize_doc_alias",
        "repair_citation_fuzzy_ids",
        "synthesize_mapreduce_domain_brief",
    }
)


def __getattr__(name: str) -> Any:
    if name in _LAZY_EFM_EXPORTS:
        import context_scout.agents.workflow_pkg.evidence_first_mapreduce as _efm

        val = getattr(_efm, name)
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
