"""Pure O(n) compound-token normalization & PG17-safe tsquery builders (zero DB/IO deps)."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Sequence
from typing import Final

_RAW_SPAN_RE: Final[re.Pattern[str]] = re.compile(r"[A-Za-z0-9_.\-/]+")
_SEP_SPLIT_RE: Final[re.Pattern[str]] = re.compile(r"[_\-./]+")
_SAFE_LEXEME_RE: Final[re.Pattern[str]] = re.compile(r"^[a-z0-9]+$")

# Superset of PostgreSQL 17 tsearch_data/english.stop so to_tsquery operands never collapse empty.
PG_ENGLISH_STOPWORDS: Final[frozenset[str]] = frozenset(
    {
        "a",
        "about",
        "above",
        "after",
        "again",
        "against",
        "all",
        "also",
        "am",
        "an",
        "and",
        "any",
        "are",
        "as",
        "at",
        "be",
        "because",
        "been",
        "before",
        "being",
        "below",
        "between",
        "both",
        "but",
        "by",
        "can",
        "could",
        "couldn",
        "did",
        "didn",
        "do",
        "does",
        "doesn",
        "doing",
        "don",
        "down",
        "during",
        "each",
        "few",
        "for",
        "from",
        "further",
        "had",
        "hadn",
        "has",
        "hasn",
        "have",
        "haven",
        "having",
        "he",
        "her",
        "here",
        "hers",
        "herself",
        "him",
        "himself",
        "his",
        "how",
        "i",
        "if",
        "in",
        "into",
        "is",
        "isn",
        "it",
        "its",
        "itself",
        "just",
        "ll",
        "m",
        "may",
        "me",
        "might",
        "mightn",
        "more",
        "most",
        "must",
        "mustn",
        "my",
        "myself",
        "needn",
        "no",
        "nor",
        "not",
        "now",
        "of",
        "off",
        "on",
        "once",
        "only",
        "or",
        "other",
        "our",
        "ours",
        "ourselves",
        "out",
        "over",
        "own",
        "re",
        "s",
        "same",
        "shall",
        "shan",
        "she",
        "should",
        "shouldn",
        "so",
        "some",
        "such",
        "t",
        "than",
        "that",
        "the",
        "their",
        "theirs",
        "them",
        "themselves",
        "then",
        "there",
        "these",
        "they",
        "this",
        "those",
        "through",
        "to",
        "too",
        "under",
        "until",
        "up",
        "ve",
        "very",
        "was",
        "wasn",
        "we",
        "were",
        "weren",
        "what",
        "when",
        "where",
        "which",
        "while",
        "who",
        "whom",
        "why",
        "will",
        "with",
        "won",
        "would",
        "wouldn",
        "you",
        "your",
        "yours",
        "yourself",
        "yourselves",
    }
)


def canonicalize_scopes(allowed_scopes: Sequence[str]) -> tuple[str, list[str]]:
    """Returns (sha256_signature, sorted_unique_scopes) for scope-partitioned BM25 stats."""
    cleaned = sorted({str(s).strip() for s in allowed_scopes if str(s).strip()})
    sig = hashlib.sha256("\x1f".join(cleaned).encode("utf-8")).hexdigest()
    return sig, cleaned


def split_compound_word(word: str) -> list[str]:
    """Splits separators, CamelCase/acronyms, and alpha-digit boundaries in O(n) time."""
    if not word:
        return []
    parts: list[str] = []
    for seg in _SEP_SPLIT_RE.split(word):
        if not seg:
            continue
        buf: list[str] = []
        n = len(seg)
        for idx, ch in enumerate(seg):
            if not ch.isalnum():
                continue
            if idx > 0 and buf:
                prev = seg[idx - 1]
                split_camel = ch.isupper() and (
                    prev.islower() or (prev.isupper() and idx + 1 < n and seg[idx + 1].islower())
                )
                split_alnum = (ch.isdigit() and prev.isalpha()) or (ch.isalpha() and prev.isdigit())
                if split_camel or split_alnum:
                    part = "".join(buf).lower()
                    if part:
                        parts.append(part)
                    buf.clear()
            buf.append(ch)
        if buf:
            part = "".join(buf).lower()
            if part:
                parts.append(part)
    return parts


def expand_compound_tokens(
    text: str,
    *,
    include_adjacent_alnum_joins: bool = True,
    preserve_multiplicity: bool = True,
) -> list[str]:
    """Deterministic O(n) compound-token expander for CamelCase, snake/kebab, and SOC2/SOC 2."""
    if not text:
        return []
    tokens: list[str] = []
    raw_spans = _RAW_SPAN_RE.findall(text)
    prev_simple_alpha: str | None = None

    for span in raw_spans:
        parts = split_compound_word(span)
        if not parts:
            prev_simple_alpha = None
            continue
        joined = "".join(parts)
        if len(parts) == 1:
            tok = parts[0]
            if len(tok) >= 2 or tok.isdigit():
                tokens.append(tok)
            if include_adjacent_alnum_joins and prev_simple_alpha and tok.isdigit():
                tokens.append(f"{prev_simple_alpha}{tok}")
            prev_simple_alpha = tok if tok.isalpha() and 2 <= len(tok) <= 12 else None
        else:
            prev_simple_alpha = None
            if len(joined) >= 2:
                tokens.append(joined)
            for p in parts:
                if len(p) >= 2 or p.isdigit():
                    tokens.append(p)
    if preserve_multiplicity:
        return tokens
    return list(dict.fromkeys(tokens))


def expand_text_for_tsvector(text: str) -> tuple[str, int]:
    """Returns (original_plus_unique_compound_expansions, raw_token_count) in O(n) time."""
    raw_spans = _RAW_SPAN_RE.findall(text or "")
    raw_count = len(raw_spans)
    if not raw_spans:
        return "", 0
    base_words = {s.lower() for s in raw_spans}
    extra: list[str] = []
    seen_extra: set[str] = set()
    for tok in expand_compound_tokens(text, include_adjacent_alnum_joins=True):
        if tok not in base_words and tok not in seen_extra and tok not in PG_ENGLISH_STOPWORDS:
            seen_extra.add(tok)
            extra.append(tok)
    if not extra:
        return text, raw_count
    return f"{text}\n{' '.join(extra)}", raw_count


def extract_query_units(text: str) -> list[tuple[str, tuple[str, ...]]]:
    """Extracts (primary_safe_lexeme, compound_alternatives) units preserving query order."""
    if not text:
        return []
    raw_spans = _RAW_SPAN_RE.findall(text)
    units: list[tuple[str, tuple[str, ...]]] = []
    seen_keys: set[str] = set()
    prev_alpha: str | None = None

    for span in raw_spans:
        parts = split_compound_word(span)
        if not parts:
            prev_alpha = None
            continue
        joined = "".join(parts)
        if not _SAFE_LEXEME_RE.match(joined):
            prev_alpha = None
            continue
        if len(parts) == 1:
            tok = parts[0]
            if prev_alpha and tok.isdigit():
                merged = f"{prev_alpha}{tok}"
                if merged not in seen_keys:
                    seen_keys.add(merged)
                    units.append((merged, (prev_alpha, tok)))
            if len(tok) >= 2 and tok not in PG_ENGLISH_STOPWORDS and tok not in seen_keys:
                seen_keys.add(tok)
                units.append((tok, ()))
            prev_alpha = tok if tok.isalpha() and 2 <= len(tok) <= 12 else None
        else:
            prev_alpha = None
            sub_clean = tuple(
                p
                for p in parts
                if _SAFE_LEXEME_RE.match(p)
                and (len(p) >= 2 or p.isdigit())
                and p not in PG_ENGLISH_STOPWORDS
            )
            if len(joined) >= 2 and joined not in PG_ENGLISH_STOPWORDS and joined not in seen_keys:
                seen_keys.add(joined)
                units.append((joined, sub_clean if len(sub_clean) >= 2 else ()))
            elif sub_clean:
                for p in sub_clean:
                    if p not in seen_keys:
                        seen_keys.add(p)
                        units.append((p, ()))
    return units


def format_unit_tsquery(primary: str, alts: tuple[str, ...]) -> str:
    if alts:
        return f"({primary} | ({' & '.join(alts)}))"
    return primary


def build_compound_tsquery_expr(
    text: str, *, max_terms: int = 8, joiner: str = " & "
) -> str | None:
    """Builds a PG17-safe compound-aware to_tsquery expression without OR table scans."""
    units = extract_query_units(text)[:max_terms]
    if not units:
        return None
    return joiner.join(format_unit_tsquery(p, alts) for p, alts in units)


def is_safe_lexeme(token: str) -> bool:
    return bool(_SAFE_LEXEME_RE.match(token))


__all__ = [
    "PG_ENGLISH_STOPWORDS",
    "build_compound_tsquery_expr",
    "canonicalize_scopes",
    "expand_compound_tokens",
    "expand_text_for_tsvector",
    "extract_query_units",
    "format_unit_tsquery",
    "is_safe_lexeme",
    "split_compound_word",
]
