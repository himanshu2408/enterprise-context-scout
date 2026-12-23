"""Adaptive synthesis budgeting, grounding rules, overflow gating, and citation/JSON repair."""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from context_scout.schemas.contracts import DomainKnowledgeBrief

JSON_SUFFIX_REPAIR_MAX_TOKENS: int = 384
JSON_FULL_FALLBACK_REPAIR_MAX_TOKENS: int = 1536
MULTI_DOC_SINGLE_SHOT_MAX_CHARS: int = 46_000
OVERFLOW_MAPREDUCE_DOC_THRESHOLD: int = 14
MAPREDUCE_HYDRATED_CHAR_THRESHOLD: int = 34_000
_COMPACT_RE = re.compile(r"(?:^|[-_/])(?:a[1-9]b|e[1-9]b|[1-9]b|1[0-9]b)(?:$|[-_/])", re.I)
_THOUGHT_RE = re.compile(r"<\|channel>thought[\s\S]*?<channel\|>|<thought>[\s\S]*?</thought>", re.I)
_FENCE_RE = re.compile(r"^\s*```(?:json)?\s*", re.I)
_GROUNDING_TAIL = (
    "\n- Include `sufficiency_verdict` ('sufficient' | 'partial' | 'insufficient') and "
    "`missing_aspects` (list of missing sub-topics).\n"
    "- Answer strictly what was asked using only directly matching document(s); do not blend "
    "numbers, SLAs, or policies from unrelated customers, projects, or incidents.\n"
    "- Answer directly and thoroughly ONLY from the chunks above, enumerating every distinct "
    "supported sub-fact in `core_findings_and_rules`.\n"
    "- Check `[doc_id | source_type | date]` headers: preserve each event's exact date/timestamp "
    "and outlet for timeline or comparison queries; when multiple versions of the same policy or "
    "decision exist and the user asks for the current state, cite the authoritative latest "
    "decision while noting superseded qualifiers, and scope latest-date supersession STRICTLY to "
    "the SAME named entity, customer, project, or policy — NEVER let a newer document about a "
    "different entity, customer, project, or policy supersede the target entity; state missing "
    "facts clearly (set `sufficiency_verdict='insufficient'` if unanswerable).\n"
    "- Set `sufficiency_verdict` to `'sufficient'` when answering the core question, `'partial'` "
    "when covering core/majority facets with minor gaps (list in `missing_aspects`), or "
    "`'insufficient'` with `verified_citations: []` when off-topic or wrong entity/timeframe.\n"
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
    """Always hydrates >=10 docs (14 when multi_doc_mode=True); removes 10->5 clamp."""
    _ = (doc_scores, model_id)
    if multi_doc_mode:
        return OVERFLOW_MAPREDUCE_DOC_THRESHOLD
    return max(10, int(default_unscored))


def should_promote_post_retrieval_multi_doc(
    doc_scores: Mapping[str, float] | None,
    chunks: Sequence[Any] | None = None,
    *,
    user_prompt: str = "",
) -> bool:
    """Promotes multi_doc_mode on cues, flat top-5, >=2 source types, or date diversity."""
    from context_scout.agents.workflow_pkg.evidence_first_mapreduce import (
        evaluate_post_retrieval_multi_doc,
    )

    return evaluate_post_retrieval_multi_doc(doc_scores, chunks, user_prompt=user_prompt)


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
        "2-5 concise, fact-complete sentences covering all requested facets and qualifiers, "
        "enumerate each distinct supported sub-fact ONCE in "
        "`core_findings_and_rules`, leave `domain_constraints_and_caveats`, "
        "`known_risks_and_failure_modes`, and `structured_metadata` empty (`[]`/`{}`) unless "
        f"directly stated and relevant to the question, and keep `verified_citations` to {cit}."
        f"{_GROUNDING_TAIL}"
    )


def should_use_overflow_mapreduce(
    *,
    target_doc_ids: Sequence[str],
    rendered_lines: Sequence[str],
    doc_limit: int = 14,
    multi_doc_mode: bool | None = None,
    hydrated_chars: int = 0,
    max_single_shot_chars: int = MAPREDUCE_HYDRATED_CHAR_THRESHOLD,
) -> bool:
    """Triggers Map-Reduce on multi_doc_mode=True, >34k hydrated context, or doc overflow."""
    n_docs = len(target_doc_ids)
    return bool(n_docs) and (
        multi_doc_mode is True
        or hydrated_chars > max_single_shot_chars
        or n_docs > doc_limit
        or len(rendered_lines) < n_docs
    )


def build_json_suffix_repair_prompt(rag_prompt: str, raw_text: str) -> tuple[str, str | None, int]:
    """Builds 384-tok suffix-completion prompt if truncated prefix exists, else 1536-tok repair."""
    cleaned = _FENCE_RE.sub("", _THOUGHT_RE.sub("", str(raw_text or "")).strip()).strip()
    prefix, dec, idx, n = None, json.JSONDecoder(strict=False), 0, len(cleaned)
    while "{" in cleaned and idx < n and (pos := cleaned.find("{", idx)) >= 0:
        try:
            idx = pos + max(1, dec.raw_decode(cleaned[pos:])[1])
        except json.JSONDecodeError:
            tail = cleaned[pos:].strip()
            prefix = tail if len(tail) >= 20 else None
            break
    if prefix is not None:
        p = (
            f"{rag_prompt}\n\nCRITICAL JSON SUFFIX REPAIR: Continue and complete the truncated "
            f"JSON below. Output ONLY the remaining suffix after:\n{prefix}\nNo <thought>/fences."
        )
        return p, prefix, JSON_SUFFIX_REPAIR_MAX_TOKENS
    p = (
        f"{rag_prompt}\n\nCRITICAL FORMAT REPAIR: Output ONLY one valid JSON object starting "
        "with '{' and ending with '}'. Zero <thought> blocks or markdown fences."
    )
    return p, None, JSON_FULL_FALLBACK_REPAIR_MAX_TOKENS


def parse_suffix_repaired_brief(
    repaired: str,
    prefix: str | None,
    *,
    domain_id: str,
    live_mode: str,
    parse_fn: Callable[..., DomainKnowledgeBrief | None],
) -> DomainKnowledgeBrief | None:
    """Parses full repaired JSON or stitches suffix completion onto truncated JSON prefix."""
    cands = (repaired,) if not prefix else (repaired, prefix + repaired, prefix + repaired.lstrip())
    for cand in cands:
        res = parse_fn(cand, domain_id=domain_id, candidate_chunks=None, live_mode=live_mode)
        if res is not None:
            return res
    return None
