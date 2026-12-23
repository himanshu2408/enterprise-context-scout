"""Connector-aware enterprise document chunker, metadata/date extractor & entity/summary builder."""

from __future__ import annotations

import ast
import json
import re
from collections import Counter
from dataclasses import dataclass, field, replace
from datetime import date, datetime
from typing import Any
from uuid import UUID

from context_scout.agents.workflow_pkg.full_doc_mapreduce import parse_enterprise_doc_envelope
from context_scout.db.repositories import DocChunkRecord, deterministic_doc_chunk_uuid
from context_scout.schemas.contracts import DocumentScope

_CHAT_SOURCES = frozenset({"slack", "fireflies"})
_TICKET_SOURCES = frozenset({"linear", "jira", "github", "hubspot"})
_WIKI_DOC_SOURCES = frozenset(
    {"confluence", "google_drive", "gdrive", "notion", "markdown", "enterprise_doc"}
)

_MD_HEADING_RE = re.compile(r"^(#{1,4})\s+(.+)$")
_CONFLUENCE_HEADING_RE = re.compile(r"^h([1-4])\.\s+(.+)$", re.IGNORECASE)
_BOLD_HEADING_RE = re.compile(r"^(?:\*\*([^*\n]{2,100})\*\*|\*([^*\n]{2,100})\*)\s*$")
_SETEXT_H1_RE = re.compile(r"^={3,}\s*$")
_SETEXT_H2_RE = re.compile(r"^-{3,}\s*$")

_EMAIL_HEADER_RE = re.compile(
    r"^(From|To|Cc|Bcc|Date|Sent|Subject|Attachments)\s*:\s*(.*)$",
    re.IGNORECASE,
)
_SPEAKER_TS_RE = re.compile(
    r"^(?:\[(?P<ts_b>\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}(?::\d{2})?Z?)\]\s*)?"
    r"(?P<spk>@?[A-Za-z][A-Za-z0-9 ._'-]{0,38})"
    r"(?:\s*\((?P<ts_p>(?:\d{4}-\d{2}-\d{2}[T ])?\d{1,2}:\d{2}(?::\d{2})?)\))?"
    r"\s*:\s+(?P<body>.*)$"
)
_ISO_TS_FULL_RE = re.compile(
    r"\b(\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}(?::\d{2})?(?:Z|[+-]\d{2}:?\d{2})?)\b"
)
_ISO_DATE_RE = re.compile(r"(?<!\d)((?:19|20)\d{2})-(0[1-9]|1[0-2])-(0[1-9]|[12]\d|3[01])(?!\d)")
_US_DATE_RE = re.compile(
    r"\b(?:Mon|Tue|Wed|Thu|Fri|Sat|Sun),?\s+"
    r"(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+"
    r"(\d{1,2}),\s+((?:19|20)\d{2})\b",
    re.IGNORECASE,
)
_RFC_DATE_RE = re.compile(
    r"\b(?:Mon|Tue|Wed|Thu|Fri|Sat|Sun),?\s+(\d{1,2})\s+"
    r"(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+"
    r"((?:19|20)\d{2})\b",
    re.IGNORECASE,
)
_MONTH_MAP: dict[str, int] = {
    "jan": 1,
    "feb": 2,
    "mar": 3,
    "apr": 4,
    "may": 5,
    "jun": 6,
    "jul": 7,
    "aug": 8,
    "sep": 9,
    "oct": 10,
    "nov": 11,
    "dec": 12,
}

_TICKET_ID_RE = re.compile(
    r"\b([A-Z]{2,10}-\d{1,7})\b|(?:PR|MR|Issue)\s*#(\d{1,7})\b|/pull/(\d{1,7})\b|/issues/(\d{1,7})\b"
)
_EMAIL_ADDR_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_AT_HANDLE_RE = re.compile(r"(?<![A-Za-z0-9._%+-])@([A-Za-z][A-Za-z0-9._-]{1,32})\b")
_KEBAB_SLUG_RE = re.compile(r"\b([a-z][a-z0-9]{1,18}(?:-[a-z0-9]{1,18}){1,4})\b")
_PROPER_PHRASE_RE = re.compile(r"\b([A-Z][a-z0-9]{2,}(?:\s+[A-Z][a-z0-9&.-]{1,}){1,3})\b")
_DSID_REF_RE = re.compile(r"\b(dsid_[a-f0-9]{12,40})\b")
_STOP_PROPER = frozenset(
    {
        "Action Items",
        "Executive Summary",
        "Issue Summary",
        "Meeting Header",
        "Next Steps",
        "Rollout Plan",
        "High Level",
    }
)
_STOP_SLUGS = frozenset({"high-level", "real-time", "follow-up", "end-to-end", "up-to-date"})
_DEFAULT_MAX_CHARS = 1450
_DEFAULT_OVERLAP_CHARS = 150
_MIN_SECTION_CHARS = 80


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


def _unescape_text_newlines(text: str) -> str:
    cur = text
    for _ in range(2):
        if "\n" not in cur and ("\\n" in cur or "\\r\\n" in cur):
            cur = cur.replace("\\r\\n", "\n").replace("\\n", "\n").replace("\\t", "\t")
        elif "\\n" in cur and cur.count("\\n") > cur.count("\n") * 2:
            cur = cur.replace("\\r\\n", "\n").replace("\\n", "\n")
        else:
            break
    return cur


def _extract_decoded_items(loaded: object) -> list[str]:
    if not isinstance(loaded, list) or not loaded:
        return []
    out: list[str] = []
    for item in loaded:
        if isinstance(item, str):
            cleaned = _unescape_text_newlines(item).strip()
            if cleaned:
                out.append(cleaned)
        elif isinstance(item, dict):
            body = str(item.get("body") or item.get("text") or "").strip()
            if body:
                out.append(_unescape_text_newlines(body))
    return out


def decode_message_list(raw_text: str) -> list[str]:
    """Decodes Gmail/chat JSON or Python-repr message arrays and unescapes newlines."""
    raw = str(raw_text or "")
    stripped = raw.lstrip()
    if stripped.startswith("["):
        try:
            out = _extract_decoded_items(json.loads(stripped))
            if out:
                return out
        except (json.JSONDecodeError, TypeError, ValueError):
            pass
        try:
            out = _extract_decoded_items(ast.literal_eval(stripped))
            if out:
                return out
        except (SyntaxError, ValueError, TypeError, RecursionError):
            pass
        if stripped.startswith(('["', "['")) and stripped.rstrip().endswith(('"]', "']")):
            quote = stripped[1]
            inner = stripped.rstrip()[2:-2]
            sep = rf"{re.escape(quote)},\s*{re.escape(quote)}"
            parts = re.split(sep, inner)
            decoded_parts = [
                _unescape_text_newlines(p.replace(f"\\{quote}", quote)).strip()
                for p in parts
                if p.strip()
            ]
            if decoded_parts:
                return decoded_parts
    single = _unescape_text_newlines(raw).strip()
    return [single] if single else []


def _extract_date_and_ts(
    text: str, *, fallback_date: date | None = None
) -> tuple[date | None, str]:
    m_ts = _ISO_TS_FULL_RE.search(text)
    if m_ts:
        raw_ts = m_ts.group(1)
        try:
            return date.fromisoformat(raw_ts[:10]), raw_ts
        except ValueError:
            pass
    m_iso = _ISO_DATE_RE.search(text)
    if m_iso:
        try:
            return date.fromisoformat(m_iso.group(0)), m_iso.group(0)
        except ValueError:
            pass
    m_us = _US_DATE_RE.search(text)
    if m_us:
        mon = _MONTH_MAP.get(m_us.group(1).lower()[:3], 0)
        if mon:
            try:
                d = date(int(m_us.group(3)), mon, int(m_us.group(2)))
                return d, d.isoformat()
            except ValueError:
                pass
    m_rfc = _RFC_DATE_RE.search(text)
    if m_rfc:
        mon = _MONTH_MAP.get(m_rfc.group(2).lower()[:3], 0)
        if mon:
            try:
                d = date(int(m_rfc.group(3)), mon, int(m_rfc.group(1)))
                return d, d.isoformat()
            except ValueError:
                pass
    if fallback_date is not None:
        return fallback_date, fallback_date.isoformat()
    return None, ""


def _split_text_with_overlap(
    text: str,
    *,
    max_chars: int,
    overlap_chars: int = _DEFAULT_OVERLAP_CHARS,
) -> list[str]:
    clean = text.strip()
    if not clean:
        return []
    eff_max = max(160, max_chars)
    if len(clean) <= eff_max:
        return [clean]
    eff_overlap = max(0, min(overlap_chars, eff_max // 3))
    lines = [ln.rstrip() for ln in clean.splitlines() if ln.rstrip()]
    if not lines:
        return [clean]

    windows: list[str] = []
    buf: list[str] = []
    cur_len = 0

    def _flush_with_overlap() -> None:
        nonlocal buf, cur_len
        if not buf:
            return
        chunk = "\n".join(buf)
        windows.append(chunk)
        if eff_overlap <= 0:
            buf = []
            cur_len = 0
            return
        carry: list[str] = []
        carry_len = 0
        for ln in reversed(buf):
            if carry_len + len(ln) + (1 if carry else 0) > eff_overlap and carry:
                break
            if len(ln) > eff_overlap and not carry:
                carry.append(ln[-eff_overlap:])
                carry_len = len(carry[0])
                break
            carry.append(ln)
            carry_len += len(ln) + (1 if len(carry) > 1 else 0)
        carry.reverse()
        buf = carry
        cur_len = carry_len

    for line in lines:
        if len(line) > eff_max:
            if buf:
                _flush_with_overlap()
                buf = []
                cur_len = 0
            step = max(64, eff_max - eff_overlap)
            pos = 0
            while pos < len(line):
                seg = line[pos : pos + eff_max].strip()
                if seg:
                    windows.append(seg)
                if pos + eff_max >= len(line):
                    break
                pos += step
            continue
        added = len(line) + (1 if buf else 0)
        if buf and cur_len + added > eff_max:
            _flush_with_overlap()
            if buf and cur_len + len(line) + 1 > eff_max:
                buf = []
                cur_len = 0
        buf.append(line)
        cur_len = sum(len(x) for x in buf) + max(0, len(buf) - 1)
    if buf:
        joined = "\n".join(buf)
        if not windows or joined != windows[-1]:
            windows.append(joined)
    return windows or [clean[:eff_max]]


def _parse_gmail_message(raw_msg: str, defaults: dict[str, str]) -> tuple[dict[str, str], str]:
    headers = dict(defaults)
    body_lines: list[str] = []
    in_headers = True
    for idx, line in enumerate(raw_msg.splitlines()):
        stripped = line.strip()
        if in_headers:
            if not stripped:
                if idx > 0:
                    in_headers = False
                continue
            m = _EMAIL_HEADER_RE.match(stripped)
            if m:
                headers[m.group(1).lower()] = m.group(2).strip()
                continue
            in_headers = False
        body_lines.append(line)
    body = "\n".join(body_lines).strip() or raw_msg.strip()
    return headers, body


def _chunk_gmail_document(
    doc: BenchRawDocument,
    raw_text: str,
    *,
    max_chars: int,
    overlap_chars: int,
    fallback_date: date | None,
) -> tuple[list[tuple[str, str, int]], dict[str, Any], date | None]:
    messages = decode_message_list(raw_text) or [raw_text]
    thread_defaults: dict[str, str] = {"subject": doc.title.strip()}
    parsed_msgs: list[tuple[dict[str, str], str]] = []
    all_participants: list[str] = []
    seen_part: set[str] = set()
    first_date: date | None = fallback_date
    first_ts = ""
    author = ""

    for raw_m in messages:
        hdrs, body = _parse_gmail_message(raw_m, thread_defaults)
        for k in ("subject", "to"):
            if hdrs.get(k) and not thread_defaults.get(k):
                thread_defaults[k] = hdrs[k]
        if hdrs.get("from") and not author:
            author = hdrs["from"][:120]
        for fld in ("from", "to", "cc"):
            val = hdrs.get(fld, "")
            for part in re.split(r",|;", val):
                p_clean = " ".join(part.split()).strip()
                if p_clean and p_clean not in seen_part and len(all_participants) < 16:
                    seen_part.add(p_clean)
                    all_participants.append(p_clean)
        msg_date, msg_ts = _extract_date_and_ts(hdrs.get("date", "") or raw_m[:400])
        if first_date is None and msg_date is not None:
            first_date = msg_date
        if not first_ts and msg_ts:
            first_ts = msg_ts
        parsed_msgs.append((hdrs, body))

    chunks_out: list[tuple[str, str, int]] = []
    msg_idx = 0
    while msg_idx < len(parsed_msgs):
        hdrs, body = parsed_msgs[msg_idx]
        frm = hdrs.get("from") or author or "unknown"
        to = hdrs.get("to") or thread_defaults.get("to") or "recipients"
        dt_str = hdrs.get("date") or hdrs.get("sent") or first_ts or "undated"
        subj = hdrs.get("subject") or doc.title or "Email"
        prefix = f"[{frm[:64]} | {to[:64]} | {dt_str[:40]} | {subj[:80]}]"
        body_budget = max(240, max_chars - len(prefix) - 1)

        # Pack consecutive short messages when they fit within one window.
        if len(body) < body_budget and msg_idx + 1 < len(parsed_msgs):
            packed_parts = [body]
            cur_len = len(body)
            j = msg_idx + 1
            while j < len(parsed_msgs):
                nh, nb = parsed_msgs[j]
                nf = nh.get("from") or "unknown"
                nd = nh.get("date") or ""
                entry = f"---\nFrom: {nf}" + (f" ({nd})" if nd else "") + f"\n{nb}"
                if cur_len + len(entry) + 2 > body_budget:
                    break
                packed_parts.append(entry)
                cur_len += len(entry) + 2
                j += 1
            if len(packed_parts) > 1:
                combined = "\n\n".join(packed_parts)
                chunks_out.append((f"Messages {msg_idx + 1}-{j}", f"{prefix}\n{combined}", 1))
                msg_idx = j
                continue

        windows = _split_text_with_overlap(body, max_chars=body_budget, overlap_chars=overlap_chars)
        for part_i, win in enumerate(windows):
            sec = (
                f"Message {msg_idx + 1}"
                if len(windows) == 1
                else f"Message {msg_idx + 1} (part {part_i + 1})"
            )
            chunks_out.append((sec, f"{prefix}\n{win}", 1))
        msg_idx += 1

    extra_meta: dict[str, Any] = {}
    if author:
        extra_meta["author"] = author
    if all_participants:
        extra_meta["participants"] = all_participants
    if first_ts:
        extra_meta["effective_ts"] = first_ts
    return chunks_out, extra_meta, first_date


def _looks_like_plain_heading(line: str, prev_blank: bool, next_nonempty: str) -> bool:
    s = line.strip()
    if not prev_blank or not next_nonempty or len(s) < 2 or len(s) > 72:
        return False
    if s.startswith(("-", "*", "•", ">", "[", "{", "|")) or re.match(r"^\d+[.)]\s", s):
        return False
    if s.endswith((".", ",", ";", "?", "!")):
        return False
    if ":" in s and not s.endswith(":"):
        return False
    words = s.rstrip(":").split()
    if not words or len(words) > 9:
        return False
    if s.endswith(":"):
        return len(words) <= 5
    return s[0].isupper() and not next_nonempty.lstrip().startswith(("=", "-"))


def _parse_structured_sections(text: str) -> list[tuple[int, str, str]]:
    """Parses Markdown, Confluence wiki (h1.-h4.), underline, bold, and Drive headings."""
    lines = text.splitlines()
    raw_sections: list[tuple[int, str, list[str]]] = []
    cur_level = 1
    cur_heading = "Overview"
    cur_body: list[str] = []
    i = 0
    n = len(lines)

    while i < n:
        ln = lines[i]
        stripped = ln.strip()
        next_ln = lines[i + 1].strip() if i + 1 < n else ""
        prev_blank = i == 0 or not lines[i - 1].strip()

        m_conf = _CONFLUENCE_HEADING_RE.match(stripped)
        m_md = _MD_HEADING_RE.match(stripped)
        m_bold = _BOLD_HEADING_RE.match(stripped) if prev_blank and next_ln else None

        if m_conf:
            if cur_body:
                raw_sections.append((cur_level, cur_heading, cur_body))
                cur_body = []
            cur_level = int(m_conf.group(1))
            cur_heading = m_conf.group(2).strip()[:120]
            i += 1
            continue
        if m_md:
            if cur_body:
                raw_sections.append((cur_level, cur_heading, cur_body))
                cur_body = []
            cur_level = len(m_md.group(1))
            cur_heading = m_md.group(2).strip()[:120]
            i += 1
            continue
        if (
            stripped
            and i + 1 < n
            and (_SETEXT_H1_RE.match(next_ln) or _SETEXT_H2_RE.match(next_ln))
        ):
            if cur_body:
                raw_sections.append((cur_level, cur_heading, cur_body))
                cur_body = []
            cur_level = 1 if _SETEXT_H1_RE.match(next_ln) else 2
            cur_heading = stripped[:120]
            i += 2
            continue
        if m_bold:
            heading_txt = (m_bold.group(1) or m_bold.group(2) or "").strip()
            if heading_txt and len(heading_txt.split()) <= 10:
                if cur_body:
                    raw_sections.append((cur_level, cur_heading, cur_body))
                    cur_body = []
                cur_level = 2
                cur_heading = heading_txt[:120]
                i += 1
                continue
        if _looks_like_plain_heading(stripped, prev_blank, next_ln):
            if cur_body:
                raw_sections.append((cur_level, cur_heading, cur_body))
                cur_body = []
            cur_level = 2
            cur_heading = stripped.rstrip(":")[:120]
            i += 1
            continue

        cur_body.append(ln)
        i += 1

    if cur_body or not raw_sections:
        raw_sections.append((cur_level, cur_heading, cur_body))

    # Merge <80-char micro-fragments cleanly into adjacent sections.
    merged: list[tuple[int, str, str]] = []
    pending_heading = ""
    pending_level = 1
    pending_text = ""

    for lvl, heading, body_lines in raw_sections:
        body = "\n".join(body_lines).strip()
        if not body and heading == "Overview":
            continue
        block = f"{heading}\n{body}".strip() if pending_heading else body
        if pending_text:
            body = f"{pending_text}\n\n{heading}\n{body}".strip()
            heading = (
                f"{pending_heading} > {heading}"[:120] if pending_heading != heading else heading
            )
            lvl = pending_level
            pending_heading = ""
            pending_text = ""
        if len(body) < _MIN_SECTION_CHARS and len(raw_sections) > 1:
            pending_heading = heading
            pending_level = lvl
            pending_text = block if not pending_text else f"{pending_text}\n{block}"
            continue
        if body:
            merged.append((lvl, heading, body))

    if pending_text:
        if merged:
            prev_lvl, prev_h, prev_b = merged[-1]
            merged[-1] = (prev_lvl, prev_h, f"{prev_b}\n\n{pending_text}".strip())
        else:
            merged.append((pending_level, pending_heading or "Main", pending_text))

    return merged or [(1, "Main", text.strip())]


def _chunk_structured_document(
    text: str,
    *,
    max_chars: int,
    overlap_chars: int,
) -> list[tuple[str, str, int]]:
    sections = _parse_structured_sections(text)
    raw_chunks: list[tuple[str, str, int]] = []
    for lvl, heading, body in sections:
        parts = _split_text_with_overlap(body, max_chars=max_chars, overlap_chars=overlap_chars)
        for part in parts:
            if not part.strip():
                continue
            if raw_chunks:
                prev_h, prev_b, prev_lvl = raw_chunks[-1]
                # Coalesce adjacent short sections up to max_chars to prevent micro-chunk bloat.
                sep_hdr = f"\n\n{heading}\n" if heading and heading != prev_h else "\n\n"
                if len(prev_b) + len(sep_hdr) + len(part) <= max_chars:
                    merged_h = (
                        f"{prev_h} | {heading}"[:120]
                        if heading and heading != prev_h and heading not in prev_h
                        else prev_h
                    )
                    raw_chunks[-1] = (merged_h, f"{prev_b}{sep_hdr}{part}".strip(), prev_lvl)
                    continue
            raw_chunks.append((heading or "Main", part, lvl))
    return raw_chunks or [("Main", text.strip()[:max_chars], 1)]


def _parse_ts_seconds(ts_raw: str) -> float | None:
    cleaned = ts_raw.strip().replace("Z", "+00:00")
    if "T" in cleaned or "-" in cleaned:
        try:
            return datetime.fromisoformat(cleaned).timestamp()
        except ValueError:
            return None
    parts = cleaned.split(":")
    try:
        if len(parts) == 2:
            return int(parts[0]) * 3600.0 + int(parts[1]) * 60.0
        if len(parts) == 3:
            return int(parts[0]) * 3600.0 + int(parts[1]) * 60.0 + int(parts[2])
    except ValueError:
        return None
    return None


def _chunk_chat_or_transcript(
    doc: BenchRawDocument,
    src_type: str,
    text: str,
    *,
    max_chars: int,
    overlap_chars: int,
    fallback_date: date | None,
) -> tuple[list[tuple[str, str, int]], dict[str, Any], date | None]:
    lines = text.splitlines()
    turns: list[tuple[str, str, str]] = []
    cur_spk = ""
    cur_ts = ""
    cur_lines: list[str] = []

    for line in lines:
        m = _SPEAKER_TS_RE.match(line.strip())
        if m:
            if cur_lines:
                turns.append((cur_spk, cur_ts, "\n".join(cur_lines).strip()))
            cur_spk = m.group("spk").strip()
            cur_ts = (m.group("ts_b") or m.group("ts_p") or "").strip()
            cur_lines = [line.rstrip()]
        else:
            if line.strip():
                cur_lines.append(line.rstrip())
    if cur_lines:
        turns.append((cur_spk, cur_ts, "\n".join(cur_lines).strip()))

    if not turns:
        turns = [("", "", text.strip())]

    # Group speaker turns by >=15m time-gap or max_chars window.
    windows: list[list[tuple[str, str, str]]] = []
    cur_win: list[tuple[str, str, str]] = []
    cur_len = 0
    prev_sec: float | None = None

    for spk, ts_str, turn_txt in turns:
        sec_val = _parse_ts_seconds(ts_str) if ts_str else None
        time_gap = (
            prev_sec is not None
            and sec_val is not None
            and abs(sec_val - prev_sec) >= 900.0
            and cur_len >= 150
        )
        if cur_win and (time_gap or cur_len + len(turn_txt) + 1 > max_chars):
            windows.append(cur_win)
            # Carry trailing speaker context if within overlap budget.
            last_turn = cur_win[-1]
            if not time_gap and len(last_turn[2]) <= overlap_chars:
                cur_win = [last_turn]
                cur_len = len(last_turn[2])
            else:
                cur_win = []
                cur_len = 0
        if len(turn_txt) > max_chars:
            if cur_win:
                windows.append(cur_win)
                cur_win = []
                cur_len = 0
            for sub in _split_text_with_overlap(
                turn_txt, max_chars=max_chars, overlap_chars=overlap_chars
            ):
                windows.append([(spk, ts_str, sub)])
        else:
            cur_win.append((spk, ts_str, turn_txt))
            cur_len += len(turn_txt) + (1 if len(cur_win) > 1 else 0)
        if sec_val is not None:
            prev_sec = sec_val
    if cur_win:
        windows.append(cur_win)

    all_speakers = list(
        dict.fromkeys(s for s, _, _ in turns if s and s.lower() not in {"summary", "transcript"})
    )
    all_dates = _ISO_DATE_RE.findall(text)
    iso_dates = [f"{y}-{m}-{d}" for y, m, d in all_dates]
    eff_date = fallback_date
    if eff_date is None and iso_dates:
        try:
            eff_date = date.fromisoformat(iso_dates[0])
        except ValueError:
            eff_date = None
    date_range = (
        f"{iso_dates[0]}..{iso_dates[-1]}"
        if len(iso_dates) >= 2 and iso_dates[0] != iso_dates[-1]
        else (iso_dates[0] if iso_dates else (eff_date.isoformat() if eff_date else "undated"))
    )
    channel = doc.title.strip() or src_type
    chunks_out: list[tuple[str, str, int]] = []
    for _idx, win in enumerate(windows):
        win_text = "\n".join(t for _, _, t in win).strip()
        if not win_text:
            continue
        win_spks = list(
            dict.fromkeys(s for s, _, _ in win if s and s.lower() not in {"summary", "transcript"})
        )
        part_str = ",".join((win_spks or all_speakers)[:4]) or "participants"
        ents = _extract_entity_strings(win_text)[:4]
        ent_str = ",".join(ents) if ents else "general"
        heading = f"[{channel[:48]} | {date_range} | {part_str[:48]} | {ent_str[:48]}]"
        chunks_out.append((heading, win_text, 1))

    extra_meta: dict[str, Any] = {}
    if all_speakers:
        extra_meta["author"] = all_speakers[0]
        extra_meta["participants"] = all_speakers[:16]
    if eff_date is not None:
        extra_meta["effective_ts"] = eff_date.isoformat()
    return (
        chunks_out or [(f"[{channel[:48]} | {date_range}]", text[:max_chars], 1)],
        extra_meta,
        eff_date,
    )


def _chunk_ticket_document(
    text: str,
    *,
    max_chars: int,
    overlap_chars: int,
) -> list[tuple[str, str, int]]:
    """Splits Jira/Linear/GitHub/HubSpot tickets by logical blocks without title duplication."""
    sections = _parse_structured_sections(text)
    out: list[tuple[str, str, int]] = []
    for lvl, heading, body in sections:
        sec_label = "Description" if heading == "Overview" else heading
        for part in _split_text_with_overlap(
            body, max_chars=max_chars, overlap_chars=overlap_chars
        ):
            if part.strip():
                out.append((sec_label[:120], part.strip(), lvl))
    return out or [("Description", text.strip()[:max_chars], 1)]


def _extract_entity_strings(text: str) -> list[str]:
    found: list[str] = []
    seen: set[str] = set()
    for m in _TICKET_ID_RE.finditer(text):
        val = next((g for g in m.groups() if g), "")
        if val and val not in seen:
            seen.add(val)
            found.append(val)
    for m in _KEBAB_SLUG_RE.finditer(text):
        val = m.group(1)
        if val not in _STOP_SLUGS and val not in seen:
            seen.add(val)
            found.append(val)
    for m in _PROPER_PHRASE_RE.finditer(text):
        val = m.group(1).strip()
        if val not in _STOP_PROPER and val not in seen:
            seen.add(val)
            found.append(val)
    return found


def extract_doc_entities_and_edges(
    doc: BenchRawDocument,
    chunks: list[DocChunkRecord],
    metadata: dict[str, Any] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Extracts generic normalized doc_entities and doc_edges from a chunked document."""
    body_text = "\n".join(c.verbatim_content for c in chunks) or doc.content
    full_text = f"{doc.title}\n{body_text}" if doc.title else body_text
    counts: Counter[tuple[str, str]] = Counter()

    for m in _TICKET_ID_RE.finditer(full_text):
        raw = m.group(0).strip()
        norm = raw.lower().lstrip("/")
        counts[(norm, "ticket_or_pr")] += 1
    for m in _EMAIL_ADDR_RE.finditer(full_text):
        counts[(m.group(0).lower(), "email")] += 1
    for m in _AT_HANDLE_RE.finditer(full_text):
        counts[(f"@{m.group(1).lower()}", "handle")] += 1
    for m in _KEBAB_SLUG_RE.finditer(full_text):
        slug = m.group(1).lower()
        if slug not in _STOP_SLUGS:
            counts[(slug, "service_or_slug")] += 1
    for m in _PROPER_PHRASE_RE.finditer(full_text):
        phrase = " ".join(m.group(1).split())
        if phrase not in _STOP_PROPER:
            counts[(phrase.lower(), "named_entity")] += 1

    raw_meta: Any = (
        metadata if metadata is not None else (chunks[0].metadata_json if chunks else {})
    )
    meta_map: dict[str, Any] = dict(raw_meta) if isinstance(raw_meta, dict) else {}
    raw_parts = meta_map.get("participants")
    if isinstance(raw_parts, (list, tuple)):
        for part in raw_parts:
            p_norm = " ".join(str(part).split()).lower()
            if p_norm:
                counts[(p_norm, "participant")] += 1

    entities: list[dict[str, Any]] = [
        {"entity_norm": norm, "entity_kind": kind, "mention_count": cnt}
        for (norm, kind), cnt in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[:48]
    ]

    edges: list[dict[str, Any]] = []
    seen_edges: set[tuple[str, str]] = set()
    for dsid in _DSID_REF_RE.findall(full_text):
        if dsid != doc.doc_id and (dsid, "REFERENCES_DOC") not in seen_edges:
            seen_edges.add((dsid, "REFERENCES_DOC"))
            edges.append({"dst_doc_id": dsid, "edge_kind": "REFERENCES_DOC", "weight": 1.0})
    for ent in entities[:16]:
        if ent["entity_kind"] in {"ticket_or_pr", "service_or_slug", "named_entity"}:
            dst = f"entity:{ent['entity_kind']}:{ent['entity_norm']}"
            kind = (
                "REFERENCES_TICKET" if ent["entity_kind"] == "ticket_or_pr" else "MENTIONS_ENTITY"
            )
            if (dst, kind) not in seen_edges:
                seen_edges.add((dst, kind))
                edges.append(
                    {
                        "dst_doc_id": dst,
                        "edge_kind": kind,
                        "weight": min(5.0, float(int(ent["mention_count"]))),
                    }
                )
    return entities, edges


def build_record_summary_text(
    doc: BenchRawDocument,
    chunks: list[DocChunkRecord],
    metadata: dict[str, Any] | None = None,
) -> str:
    """Builds deterministic RECORD_SUMMARY text for doc_summaries indexing."""
    raw_meta: Any = (
        metadata if metadata is not None else (chunks[0].metadata_json if chunks else {})
    )
    meta: dict[str, Any] = dict(raw_meta) if isinstance(raw_meta, dict) else {}
    eff_ts = str(
        meta.get("effective_ts")
        or (doc.published_date.isoformat() if doc.published_date else "")
        or "undated"
    )
    author = str(meta.get("author") or "unknown")
    raw_parts = meta.get("participants")
    parts = [str(p) for p in raw_parts[:6]] if isinstance(raw_parts, (list, tuple)) else []
    raw_tix = meta.get("ticket_or_pr_ids")
    tickets = [str(t) for t in raw_tix[:6]] if isinstance(raw_tix, (list, tuple)) else []
    raw_ents = meta.get("entity_refs")
    entities = [str(e) for e in raw_ents[:8]] if isinstance(raw_ents, (list, tuple)) else []
    raw_toc = meta.get("toc_json")
    toc = list(raw_toc) if isinstance(raw_toc, (list, tuple)) else []
    headings = [str(item.get("heading") or "") for item in toc[:8] if isinstance(item, dict)]
    lead_digest = " ".join(
        " ".join(c.verbatim_content.splitlines()[:3])[:220] for c in chunks[:2]
    ).strip()[:440]
    fields = [
        "RECORD_SUMMARY",
        f"source={doc.source_type}",
        f"title={doc.title.strip()[:140]}",
        f"date={eff_ts}",
        f"author={author[:80]}",
    ]
    if parts:
        fields.append(f"participants={', '.join(parts)}")
    if tickets:
        fields.append(f"tickets={', '.join(tickets)}")
    if entities:
        fields.append(f"entities={', '.join(entities)}")
    if headings:
        fields.append(f"toc={'; '.join(h for h in headings if h)}")
    if lead_digest:
        fields.append(f"digest={lead_digest}")
    return " | ".join(fields)


def _strip_nul_obj(val: Any) -> Any:
    if isinstance(val, str):
        return val.replace("\x00", "")
    if isinstance(val, dict):
        return {
            (k.replace("\x00", "") if isinstance(k, str) else k): _strip_nul_obj(v)
            for k, v in val.items()
        }
    if isinstance(val, list):
        return [_strip_nul_obj(x) for x in val]
    if isinstance(val, tuple):
        return [_strip_nul_obj(x) for x in val]
    return val


def chunk_enterprise_document(
    doc: BenchRawDocument,
    *,
    tenant_id: UUID,
    domain_id: str,
    max_chars: int = _DEFAULT_MAX_CHARS,
    overlap_chars: int = _DEFAULT_OVERLAP_CHARS,
    embedding_space_id: str = "embeddinggemma-2-768",
) -> list[DocChunkRecord]:
    """Chunks an enterprise document with connector-aware structure, dates, and metadata."""
    if (
        "\x00" in doc.content
        or "\x00" in doc.title
        or "\x00" in doc.doc_id
        or "\x00" in doc.source_uri
        or doc.metadata_json
    ):
        doc = replace(
            doc,
            doc_id=doc.doc_id.replace("\x00", ""),
            title=doc.title.replace("\x00", ""),
            source_uri=doc.source_uri.replace("\x00", ""),
            content=doc.content.replace("\x00", ""),
            allowed_scopes=[s.replace("\x00", "") for s in doc.allowed_scopes],
            metadata_json=_strip_nul_obj(doc.metadata_json) if doc.metadata_json else {},
        )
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
        metadata_json=doc.metadata_json,
    )
    fallback_date = doc.published_date
    if fallback_date is None and envelope.date_iso:
        try:
            fallback_date = date.fromisoformat(envelope.date_iso)
        except ValueError:
            fallback_date = None

    extra_meta: dict[str, Any] = {}
    parsed_date: date | None = fallback_date
    if src_type == "gmail":
        chunks_spec, extra_meta, parsed_date = _chunk_gmail_document(
            doc,
            raw_text,
            max_chars=max_chars,
            overlap_chars=overlap_chars,
            fallback_date=fallback_date,
        )
    elif src_type in _CHAT_SOURCES:
        clean_text = _unescape_text_newlines(envelope.clean_text.strip() or raw_text)
        chunks_spec, extra_meta, parsed_date = _chunk_chat_or_transcript(
            doc,
            src_type,
            clean_text,
            max_chars=max_chars,
            overlap_chars=overlap_chars,
            fallback_date=fallback_date,
        )
    elif src_type in _TICKET_SOURCES:
        clean_text = _unescape_text_newlines(envelope.clean_text.strip() or raw_text)
        chunks_spec = _chunk_ticket_document(
            clean_text, max_chars=max_chars, overlap_chars=overlap_chars
        )
    else:
        clean_text = _unescape_text_newlines(envelope.clean_text.strip() or raw_text)
        chunks_spec = _chunk_structured_document(
            clean_text, max_chars=max_chars, overlap_chars=overlap_chars
        )

    if parsed_date is None:
        parsed_date, detected_ts = _extract_date_and_ts(
            f"{doc.title}\n{raw_text[:2000]}", fallback_date=fallback_date
        )
    else:
        detected_ts = extra_meta.get("effective_ts") or envelope.date_iso or parsed_date.isoformat()

    merged_meta: dict[str, Any] = dict(doc.metadata_json)
    for k, v in extra_meta.items():
        if v and k not in merged_meta:
            merged_meta[k] = v
    if envelope.author and not merged_meta.get("author"):
        merged_meta["author"] = envelope.author
    if envelope.recipients and not merged_meta.get("recipients"):
        merged_meta["recipients"] = envelope.recipients
    if envelope.subject and not merged_meta.get("subject"):
        merged_meta["subject"] = envelope.subject
    if parsed_date is not None:
        merged_meta.setdefault("date_iso", parsed_date.isoformat())
    if detected_ts:
        merged_meta.setdefault("effective_ts", detected_ts)

    full_body = "\n".join(body for _, body, _ in chunks_spec)
    ticket_ids = [
        next((g for g in m.groups() if g), m.group(0))
        for m in _TICKET_ID_RE.finditer(f"{doc.title}\n{full_body}")
    ]
    merged_meta.setdefault("ticket_or_pr_ids", list(dict.fromkeys(ticket_ids))[:16])
    merged_meta.setdefault("entity_refs", _extract_entity_strings(f"{doc.title}\n{full_body}")[:24])
    merged_meta.setdefault("participants", [])

    # Build TOC across final chunk ordinals.
    toc_entries: list[dict[str, Any]] = []
    for ordinal, (heading, body, lvl) in enumerate(chunks_spec):
        if not body.strip():
            continue
        if toc_entries and toc_entries[-1]["heading"] == heading:
            toc_entries[-1]["chunk_ordinal_end"] = ordinal
        else:
            toc_entries.append(
                {
                    "level": lvl,
                    "heading": heading,
                    "chunk_ordinal_start": ordinal,
                    "chunk_ordinal_end": ordinal,
                }
            )
    filtered_spec = [(h, b, lvl) for h, b, lvl in chunks_spec if b.strip()]
    merged_meta["total_chunks"] = len(filtered_spec)
    merged_meta["toc_json"] = toc_entries

    header_tag = envelope.format_header_tag()
    records: list[DocChunkRecord] = []
    for ordinal, (heading, body, _lvl) in enumerate(filtered_spec):
        ctx_header = (
            heading
            if (src_type in _CHAT_SOURCES and heading.startswith("[") and heading.endswith("]"))
            else f"[{header_tag} | {heading}]"
        )
        records.append(
            DocChunkRecord(
                chunk_id=deterministic_doc_chunk_uuid(tenant_id, domain_id, doc.doc_id, ordinal),
                tenant_id=tenant_id,
                domain_id=domain_id,
                doc_id=doc.doc_id,
                doc_title=doc.title,
                source_uri=doc.source_uri,
                market_scope=DocumentScope.ENTERPRISE_DOC,
                published_date=parsed_date,
                authority_weight=1.0,
                section_heading=heading or "Main",
                contextual_header=ctx_header,
                verbatim_content=body,
                metadata_json=dict(merged_meta),
                allowed_scopes=list(doc.allowed_scopes),
                embedding=[],
                embedding_space_id=embedding_space_id,
                source_type=src_type,
                is_stale=doc.is_stale,
                chunk_ordinal=ordinal,
            )
        )
    if records:
        rec_summary = build_record_summary_text(doc, records, merged_meta)
        for rec in records:
            rec.metadata_json["record_summary"] = rec_summary
    return records


__all__ = [
    "BenchRawDocument",
    "build_record_summary_text",
    "chunk_enterprise_document",
    "decode_message_list",
    "extract_doc_entities_and_edges",
]
