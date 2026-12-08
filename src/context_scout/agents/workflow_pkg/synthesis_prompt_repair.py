"""Adaptive synthesis budgeting, grounding rules, overflow gating, and citation/JSON repair."""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from context_scout.schemas.contracts import DomainKnowledgeBrief

JSON_SUFFIX_REPAIR_MAX_TOKENS: int = 384
JSON_FULL_FALLBACK_REPAIR_MAX_TOKENS: int = 1536
MULTI_DOC_SINGLE_SHOT_MAX_CHARS: int = 66_000
OVERFLOW_MAPREDUCE_DOC_THRESHOLD: int = 14
_COMPACT_RE = re.compile(r"(?:^|[-_/])(?:a[1-9]b|e[1-9]b|[1-9]b|1[0-9]b)(?:$|[-_/])", re.I)
_THOUGHT_RE = re.compile(
    r"(?:<\|channel>thought[\s\S]*?<channel\|>|<thought>[\s\S]*?</thought>)", re.I
)
_FENCE_RE = re.compile(r"^\s*```(?:json)?\s*", re.I)
_GROUNDING_TAIL = (
    "\n- Include `sufficiency_verdict` ('sufficient' | 'partial' | 'insufficient') and "
    "`missing_aspects` (list of missing sub-topics).\n"
    "- Answer strictly what was asked using only directly matching document(s); do not blend "
    "numbers, SLAs, or policies from unrelated customers, projects, or incidents.\n"
    "- Answer the user's question directly and thoroughly ONLY from the chunks above, "
    "enumerating every distinct supported sub-fact in `core_findings_and_rules`.\n"
    "- Pay close attention to `[doc_id | source_type | date]` headers: for timeline, sequence, "
    "or cross-date comparison questions, preserve each event's exact date; when multiple versions "
    "of the same policy/decision exist and the user asks for the current state, cite the "
    "authoritative latest decision while noting superseded context if helpful; if required facts "
    "are absent from the chunks, state clearly what is missing (and set "
    "`sufficiency_verdict='insufficient'` if the question cannot be answered at all).\n"
    "- Set `sufficiency_verdict` to `'sufficient'` when the chunks answer the core question, or "
    "`'partial'` when the chunks genuinely answer the core subject or majority of facets while "
    "leaving minor sub-details uncovered (listing those in `missing_aspects`).\n"
    "- Set `sufficiency_verdict` to `'insufficient'` with empty `verified_citations: []` when "
    "the chunks are off-topic, discuss a DIFFERENT entity/metric/timeframe than asked, or fail to "
    "address the core subject.\n"
    "- Preserve ALL exact technical identifiers, HTTP header/metric/function/CLI names, JSON/code "
    "shapes, percentages, latency numbers, and dates verbatim from the matching document(s), and "
    "preserve scope, tier/region/env/cohort conditions, exclusions, and units verbatim; never "
    "generalize concrete names or numbers into vague descriptions.\n"
)


def is_compact_active_model(model_id: str) -> bool:
    """Returns True for <=19B dense or small-active MoE models suited to top-5 hydration."""
    return bool(_COMPACT_RE.search(str(model_id or "")))


def resolve_adaptive_single_max_docs(
    doc_scores: Mapping[str, float] | None,
    *,
    model_id: str = "",
    multi_doc_mode: bool = False,
    default_unscored: int = 10,
) -> int:
    """Returns 8 on ultra-sharp >=20B dense margin, 10 otherwise; 5 compact; 14 multi-doc."""
    if multi_doc_mode:
        return OVERFLOW_MAPREDUCE_DOC_THRESHOLD
    if is_compact_active_model(model_id):
        return 5
    if not doc_scores:
        return max(1, int(default_unscored))
    scores = sorted((float(v) for v in doc_scores.values()), reverse=True)
    return 8 if len(scores) >= 6 and (scores[0] - scores[5]) >= 0.18 and scores[0] >= 0.80 else 10


def build_synthesis_grounding_rules(*, multi_doc_mode: bool | None) -> str:
    """Returns PR-1 grounding rules with 1-5 multi-doc citation cap & explicit qualifier clause."""
    cit = (
        "1-5 short verbatim quotes (<= 180 chars each; 1 per distinct matching doc)"
        if multi_doc_mode is True
        else "1-3 short verbatim quotes (<= 180 chars each)"
    )
    return (
        "\n\nAdditional Grounding Rules:\n"
        "- Be concise (zero filler or repetition across fields): keep `executive_summary` to "
        "1-3 direct sentences, enumerate each distinct supported sub-fact ONCE in "
        "`core_findings_and_rules`, leave `domain_constraints_and_caveats`, "
        "`known_risks_and_failure_modes`, and `structured_metadata` empty (`[]`/`{}`) unless "
        f"directly stated and relevant to the question, and keep `verified_citations` to {cit}."
        f"{_GROUNDING_TAIL}"
    )


def should_use_overflow_mapreduce(
    *, target_doc_ids: Sequence[str], rendered_lines: Sequence[str], doc_limit: int = 14
) -> bool:
    """Triggers Map-Reduce strictly when proportional single-shot drops docs or exceeds 14 docs."""
    return bool(target_doc_ids) and (
        len(target_doc_ids) > doc_limit or len(rendered_lines) < len(target_doc_ids)
    )


def build_json_suffix_repair_prompt(rag_prompt: str, raw_text: str) -> tuple[str, str | None, int]:
    """Builds 384-tok suffix-completion prompt if truncated prefix exists, else 1536-tok repair."""
    cleaned = _FENCE_RE.sub("", _THOUGHT_RE.sub("", str(raw_text or "")).strip()).strip()
    prefix, dec, idx, n = None, json.JSONDecoder(strict=False), 0, len(cleaned)
    while "{" in cleaned and idx < n and (pos := cleaned.find("{", idx)) >= 0:
        try:
            _obj, end_off = dec.raw_decode(cleaned[pos:])
            idx = pos + max(1, end_off)
        except json.JSONDecodeError:
            tail = cleaned[pos:].strip()
            prefix = tail if len(tail) >= 20 else None
            break
    if prefix is not None:
        return (
            f"{rag_prompt}\n\nCRITICAL JSON SUFFIX REPAIR: Continue and complete the truncated "
            f"JSON below. Output ONLY the remaining suffix after:\n{prefix}\nNo <thought>/fences.",
            prefix,
            JSON_SUFFIX_REPAIR_MAX_TOKENS,
        )
    return (
        f"{rag_prompt}\n\nCRITICAL FORMAT REPAIR: Output ONLY one valid JSON object starting "
        "with '{' and ending with '}'. Zero <thought> blocks or markdown fences.",
        None,
        JSON_FULL_FALLBACK_REPAIR_MAX_TOKENS,
    )


def parse_suffix_repaired_brief(
    repaired: str,
    prefix: str | None,
    *,
    domain_id: str,
    live_mode: str,
    parse_fn: Callable[..., DomainKnowledgeBrief | None],
) -> DomainKnowledgeBrief | None:
    """Parses full repaired JSON or stitches suffix completion onto truncated JSON prefix."""
    cands = (
        (repaired,)
        if prefix is None
        else (repaired, f"{prefix}{repaired}", f"{prefix}{repaired.lstrip()}")
    )
    for cand in cands:
        if (
            res := parse_fn(cand, domain_id=domain_id, candidate_chunks=None, live_mode=live_mode)
        ) is not None:
            return res
    return None
