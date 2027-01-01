"""Token allocation, head-mid-tail compression, and bracketed-only XML citation parsing."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from typing import Any

from context_scout.whole_doc.contracts import TokenizerLike

_WORD_RE = re.compile(r"[a-z0-9]{3,}", re.IGNORECASE)
_STOPWORDS = frozenset(
    {
        "the",
        "and",
        "for",
        "with",
        "that",
        "this",
        "from",
        "are",
        "was",
        "were",
        "have",
        "has",
        "had",
        "not",
        "but",
        "what",
        "which",
        "who",
        "when",
        "where",
        "why",
        "how",
        "all",
        "any",
        "can",
        "will",
        "about",
        "into",
        "their",
        "there",
    }
)
_BRACKET_ALIAS_RE = re.compile(r"\[(D\d{1,2})\]")
_ALIAS_TAG_RE = re.compile(r"\b(D\d{1,2})\b")
_XML_TAGS = {
    k: re.compile(rf"<{k}>(.*?)</{k}>", re.DOTALL | re.IGNORECASE)
    for k in ("evidence", "answer", "cited", "abstained")
}


class WordTokenCounter:
    """Deterministic lightweight tokenizer fallback for unit tests and local estimation."""

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        _ = add_special_tokens
        return list(range(len(text.split())))

    def decode(self, ids: Sequence[int], skip_special_tokens: bool = False) -> str:
        _ = skip_special_tokens
        return " ".join("tok" for _ in ids)


def _split_words_slice(text: str, start: int, end: int) -> str:
    return " ".join(text.split()[start:end])


def _query_terms(text: str) -> set[str]:
    return {w.lower() for w in _WORD_RE.findall(text) if w.lower() not in _STOPWORDS}


def allocate_token_caps(raw_lengths: Sequence[int], budget: int) -> list[int]:
    """Allocates per-doc token caps summing <= budget without dropping short documents."""
    n = len(raw_lengths)
    if n == 0:
        return []
    if sum(raw_lengths) <= budget:
        return list(raw_lengths)
    caps = [0] * n
    remaining_idxs = list(range(n))
    remaining_budget = max(0, int(budget))
    while remaining_idxs:
        share = max(1, remaining_budget // len(remaining_idxs))
        short_idxs = [i for i in remaining_idxs if raw_lengths[i] <= share]
        if not short_idxs:
            rem = remaining_budget - share * len(remaining_idxs)
            for pos, i in enumerate(remaining_idxs):
                caps[i] = share + (1 if pos < rem else 0)
            break
        for i in short_idxs:
            caps[i] = raw_lengths[i]
            remaining_budget -= raw_lengths[i]
        short_set = set(short_idxs)
        remaining_idxs = [i for i in remaining_idxs if i not in short_set]
    return caps


def compress_text_head_mid_tail(
    text: str,
    query_text: str,
    *,
    max_tokens: int,
    token_ids: Sequence[int],
    tokenizer: TokenizerLike,
) -> tuple[str, bool]:
    """Compresses overflowing text keeping head + query-matched middle slice + tail."""
    if len(token_ids) <= max_tokens:
        return text, False
    is_word_tok = isinstance(tokenizer, WordTokenCounter)
    marker = "\n...[truncated]...\n"
    marker_toks = len(tokenizer.encode(marker, add_special_tokens=False))
    avail = max(16, max_tokens - 2 * marker_toks)

    def _dec(start: int, end: int) -> str:
        if is_word_tok:
            return _split_words_slice(text, start, end)
        return tokenizer.decode(token_ids[start:end], skip_special_tokens=False)

    if max_tokens <= 32:
        return _dec(0, max_tokens), True
    head_len = max(8, int(avail * 0.35))
    tail_len = max(8, int(avail * 0.30))
    mid_len = max(0, avail - head_len - tail_len)
    if mid_len < 16 or (len(token_ids) - tail_len) <= (head_len + mid_len):
        budget_nm = max(16, max_tokens - marker_toks)
        hl = budget_nm // 2
        tail_s = _dec(len(token_ids) - (budget_nm - hl), len(token_ids))
        return f"{_dec(0, hl)}{marker}{tail_s}", True

    qterms = _query_terms(query_text)
    mid_start, mid_end = head_len, len(token_ids) - tail_len
    best_pos = mid_start + (mid_end - mid_start - mid_len) // 2
    if qterms:
        step = max(32, mid_len // 2)
        best_hits = -1
        for pos in range(mid_start, mid_end - mid_len + 1, step):
            chunk_str = _dec(pos, pos + mid_len).lower()
            hits = sum(1 for t in qterms if t in chunk_str)
            if hits > best_hits:
                best_hits = hits
                best_pos = pos
    return (
        f"{_dec(0, head_len)}{marker}{_dec(best_pos, best_pos + mid_len)}"
        f"{marker}{_dec(mid_end, len(token_ids))}",
        True,
    )


_THINK_TAG_RE = re.compile(
    r"<\s*(?:(?P<close>/)\s*think\s*|think(?:\s[^<>]*)?)>",
    re.IGNORECASE,
)
_STREAM_TAG_RE = re.compile(
    r"<\s*(?:(?P<close>/)\s*(?P<cname>think|answer)\s*|(?P<oname>think|answer)(?:\s[^<>]*)?)>",
    re.IGNORECASE,
)
_PARTIAL_STREAM_TAG_RE = re.compile(
    r"<\s*(?:"
    r"/\s*(?:t(?:h(?:i(?:n(?:k\s*)?)?)?)?|a(?:n(?:s(?:w(?:e(?:r\s*)?)?)?)?)?)?"
    r"|t(?:h(?:i(?:n(?:k(?:\s[^<>]*)?)?)?)?)?"
    r"|a(?:n(?:s(?:w(?:e(?:r(?:\s[^<>]*)?)?)?)?)?)?"
    r")?$",
    re.IGNORECASE,
)


def _strip_think_blocks(raw_text: str) -> str:
    """Strips balanced and unclosed `<think>` blocks using nesting depth tracking."""
    out: list[str] = []
    cursor = 0
    depth = 0
    for match in _THINK_TAG_RE.finditer(raw_text):
        is_close = match.group("close") is not None
        if not is_close:
            if depth == 0:
                out.append(raw_text[cursor : match.start()])
            depth += 1
        elif depth > 0:
            depth -= 1
        else:
            # Top-level </think> without an opening <think> (e.g. template-prefilled <think>).
            out.clear()
        cursor = match.end()
    if depth == 0:
        out.append(raw_text[cursor:])
    return "".join(out)


def parse_synthesis_response(
    raw_text: str,
    alias_map: Mapping[str, str],
    valid_doc_ids: set[str] | frozenset[str],
    *,
    raw_id_pattern: re.Pattern[str] | None = None,
) -> dict[str, Any]:
    """Parses XML synthesis output expanding ONLY bracketed `[D#]` aliases in prose."""
    raw_text = _strip_think_blocks(raw_text)
    m_evi = _XML_TAGS["evidence"].search(raw_text)
    m_ans = _XML_TAGS["answer"].search(raw_text)
    m_cit = _XML_TAGS["cited"].search(raw_text)
    m_abs = _XML_TAGS["abstained"].search(raw_text)
    abstained = (m_abs.group(1).strip().lower() == "true") if m_abs else False
    if not m_ans:
        raise ValueError("Missing <answer> tag")
    raw_ans = m_ans.group(1).strip()
    if not raw_ans and not abstained:
        raise ValueError("Empty <answer> with abstained=false")
    inv_alias = {did: alias for alias, did in alias_map.items()}
    used_from_ans: list[str] = []

    def _repl(m: re.Match[str], *, track: bool) -> str:
        did = alias_map.get(m.group(1))
        if did and did in valid_doc_ids:
            if track:
                used_from_ans.append(did)
            return f"[{did}]"
        return m.group(0)

    answer = _BRACKET_ALIAS_RE.sub(lambda m: _repl(m, track=True), raw_ans)
    evidence = [
        _BRACKET_ALIAS_RE.sub(lambda m: _repl(m, track=False), ln.lstrip("-* ").strip())
        for ln in (m_evi.group(1).splitlines() if m_evi else [])
        if ln.strip()
    ]
    raw_cited: list[str] = []
    if m_cit:
        cit_txt = m_cit.group(1)
        raw_cited.extend(alias_map[t] for t in _ALIAS_TAG_RE.findall(cit_txt) if t in alias_map)
        if raw_id_pattern is not None:
            raw_cited.extend(t.lower() for t in raw_id_pattern.findall(cit_txt))
    raw_cited.extend(used_from_ans)
    if raw_id_pattern is not None:
        raw_cited.extend(t.lower() for t in raw_id_pattern.findall(answer))

    cited_doc_ids: list[str] = []
    if not abstained:
        for ds in raw_cited:
            if ds in valid_doc_ids and ds not in cited_doc_ids:
                cited_doc_ids.append(ds)
    return {
        "evidence": evidence,
        "answer": answer,
        "cited_doc_ids": cited_doc_ids,
        "cited_aliases": [inv_alias[d] for d in cited_doc_ids if d in inv_alias],
        "abstained": abstained,
    }


def build_force_close_suffix(*, enable_thinking: bool) -> str:
    """Returns the continuation boundary suffix used to recover truncated generations."""
    return "\n</think>\n" if enable_thinking else "\n</evidence>\n<answer>\n"


def stitch_force_close_evidence(prefix_text: str, continuation_text: str) -> str:
    """Wraps a truncated evidence prefix and continuation into parseable XML tags."""
    return f"<evidence>\n{prefix_text}\n</evidence>\n<answer>\n{continuation_text}</answer>"


class AnswerStreamFilter:
    """Incrementally strips nested `<think>` blocks and emits only `<answer>` body deltas."""

    def __init__(self) -> None:
        self._think_depth: int = 0
        self._in_answer: bool = False
        self._done: bool = False
        self._pending: str = ""

    def feed(self, chunk: str) -> str:
        if not chunk or self._done:
            return ""
        text = self._pending + chunk
        self._pending = ""
        out: list[str] = []
        while text and not self._done:
            match = _STREAM_TAG_RE.search(text)
            if match is not None:
                if self._in_answer and self._think_depth == 0 and match.start() > 0:
                    out.append(text[: match.start()])
                is_close = match.group("close") is not None
                name = (match.group("cname") or match.group("oname") or "").lower()
                if name == "think":
                    if not is_close:
                        self._think_depth += 1
                    elif self._think_depth > 0:
                        self._think_depth -= 1
                elif name == "answer" and self._think_depth == 0:
                    if not is_close:
                        self._in_answer = True
                    elif self._in_answer:
                        self._in_answer = False
                        self._done = True
                        break
                text = text[match.end() :]
                continue
            lt = text.rfind("<")
            if lt >= 0 and _PARTIAL_STREAM_TAG_RE.fullmatch(text[lt:]):
                if self._in_answer and self._think_depth == 0 and lt > 0:
                    out.append(text[:lt])
                self._pending = text[lt:]
            elif self._in_answer and self._think_depth == 0:
                out.append(text)
            break
        return "".join(out)

    def flush(self) -> str:
        rem = self._pending
        self._pending = ""
        if self._in_answer and self._think_depth == 0:
            self._in_answer = False
            self._done = True
            return rem
        self._done = True
        return ""
