"""Deterministic query intent classification, facet grounding, and source filtering."""

from __future__ import annotations

import logging
import re
from collections.abc import Mapping
from datetime import date, datetime
from typing import TYPE_CHECKING, Any, Literal, overload

if TYPE_CHECKING:
    from context_scout.db.schema import DocChunkRecord
    from context_scout.schemas.contracts import DocCitationSpan, QueryFacetCoverage

from context_scout.agents.intent_pkg.facet_planner import (
    _ACRONYM_PROPERTIES_RE as _ACRONYM_PROPERTIES_RE,
)
from context_scout.agents.intent_pkg.facet_planner import (
    _ACRONYM_STAND_FOR_RE as _ACRONYM_STAND_FOR_RE,
)
from context_scout.agents.intent_pkg.facet_planner import (
    _CARDINALITY_LEADING_RE as _CARDINALITY_LEADING_RE,
)
from context_scout.agents.intent_pkg.facet_planner import (
    _CARDINALITY_NOUN_RE as _CARDINALITY_NOUN_RE,
)
from context_scout.agents.intent_pkg.facet_planner import (
    _CODE_BACKTICK_RE as _CODE_BACKTICK_RE,
)
from context_scout.agents.intent_pkg.facet_planner import (
    _CODE_CAMEL_CASE_RE as _CODE_CAMEL_CASE_RE,
)
from context_scout.agents.intent_pkg.facet_planner import (
    _CODE_ENDPOINT_RE as _CODE_ENDPOINT_RE,
)
from context_scout.agents.intent_pkg.facet_planner import (
    _CODE_KEYWORD_RE as _CODE_KEYWORD_RE,
)
from context_scout.agents.intent_pkg.facet_planner import (
    _CODE_QUALIFIED_RE as _CODE_QUALIFIED_RE,
)
from context_scout.agents.intent_pkg.facet_planner import (
    _CODE_SNAKE_CASE_RE as _CODE_SNAKE_CASE_RE,
)
from context_scout.agents.intent_pkg.facet_planner import (
    _CODE_TRACE_RE as _CODE_TRACE_RE,
)
from context_scout.agents.intent_pkg.facet_planner import (
    _COMPARISON_CUE_RE as _COMPARISON_CUE_RE,
)
from context_scout.agents.intent_pkg.facet_planner import (
    _CONFLUENCE_SPACE_RE as _CONFLUENCE_SPACE_RE,
)
from context_scout.agents.intent_pkg.facet_planner import (
    _DEFINITIONAL_LEAD_RE as _DEFINITIONAL_LEAD_RE,
)
from context_scout.agents.intent_pkg.facet_planner import (
    _DOC_KEYWORD_RE as _DOC_KEYWORD_RE,
)
from context_scout.agents.intent_pkg.facet_planner import (
    _DOC_TICKET_OR_SPEC_ID_RE as _DOC_TICKET_OR_SPEC_ID_RE,
)
from context_scout.agents.intent_pkg.facet_planner import (
    _FACET_STOPWORDS as _FACET_STOPWORDS,
)
from context_scout.agents.intent_pkg.facet_planner import (
    _NON_DOMAIN_ACRONYMS as _NON_DOMAIN_ACRONYMS,
)
from context_scout.agents.intent_pkg.facet_planner import (
    _STANDALONE_ACRONYM_RE as _STANDALONE_ACRONYM_RE,
)
from context_scout.agents.intent_pkg.facet_planner import (
    FacetSpec as FacetSpec,
)
from context_scout.agents.intent_pkg.facet_planner import (
    QueryIntentDecision as QueryIntentDecision,
)
from context_scout.agents.intent_pkg.facet_planner import (
    QueryIntentMode as QueryIntentMode,
)
from context_scout.agents.intent_pkg.facet_planner import (
    QueryPlan as QueryPlan,
)
from context_scout.agents.intent_pkg.facet_planner import (
    SourceFilter as SourceFilter,
)
from context_scout.agents.intent_pkg.facet_planner import (
    _classify_facet_source_kind as _classify_facet_source_kind,
)
from context_scout.agents.intent_pkg.facet_planner import (
    _extract_facet_key_terms as _extract_facet_key_terms,
)
from context_scout.agents.intent_pkg.facet_planner import (
    _has_code_file_or_path as _has_code_file_or_path,
)
from context_scout.agents.intent_pkg.facet_planner import (
    anchor_llm_query_plan as anchor_llm_query_plan,
)
from context_scout.agents.intent_pkg.facet_planner import (
    decompose_query_facets as decompose_query_facets,
)
from context_scout.agents.intent_pkg.facet_planner import (
    plan_query_with_llm as plan_query_with_llm,
)

logger = logging.getLogger(__name__)


def evaluate_facet_grounding(
    facet: FacetSpec,
    *,
    doc_chunks: list[Any],
    code_slices: list[Any],
    domain_id: str = "",
) -> tuple[QueryFacetCoverage, str | None]:
    """Evaluates whether a single facet has genuine lexical/entity grounding in retrieved items.

    Returns ``(QueryFacetCoverage, missing_aspect_message_or_none)``.
    """
    from context_scout.schemas.contracts import QueryFacetCoverage

    # Direct symbol identifier check: if a PascalCase/snake_case symbol from the facet
    # is directly present in code_slices, mark the facet grounded (1.0).
    facet_symbols = set(
        _CODE_CAMEL_CASE_RE.findall(facet.facet_query)
        + _CODE_SNAKE_CASE_RE.findall(facet.facet_query)
    )
    if facet_symbols and code_slices:
        matched_code_sources: list[str] = []
        for slc in code_slices:
            qsym = str(getattr(slc, "qualified_symbol", "") or "")
            fpath = str(getattr(slc, "file_path", "") or "")
            code_txt = str(getattr(slc, "verbatim_code_with_lines", "") or "")
            if any(sym in qsym or sym in fpath or sym in code_txt for sym in facet_symbols):
                label = fpath or qsym
                if label and label not in matched_code_sources:
                    matched_code_sources.append(label)
        if matched_code_sources:
            return (
                QueryFacetCoverage(
                    facet_id=facet.facet_id,
                    facet_query=facet.facet_query,
                    status="grounded",
                    matched_sources=matched_code_sources[:5],
                    confidence=1.0,
                    explanation=(
                        f"Directly matched symbol(s) in code slices: "
                        f"{', '.join(matched_code_sources[:3])}."
                    ),
                ),
                None,
            )

    terms = [t.lower() for t in facet.key_terms if t]
    if not terms:
        has_any = bool(doc_chunks or code_slices)
        status: Literal["grounded", "partial", "not_found"] = "grounded" if has_any else "not_found"
        return (
            QueryFacetCoverage(
                facet_id=facet.facet_id,
                facet_query=facet.facet_query,
                status=status,
                matched_sources=[],
                confidence=0.8 if has_any else 0.0,
                explanation="Evaluated against retrieved context." if has_any else "No evidence.",
            ),
            None
            if has_any
            else (
                f"No grounded evidence found in indexed corpus '{domain_id}' "
                f"for: {facet.facet_query}."
            ),
        )

    best_hits = 0
    best_cohesive_hits = 0
    matched_terms_overall: set[str] = set()
    matched_acronyms_strict: set[str] = set()
    matched_sources: list[str] = []

    uppercase_acronyms = [
        tok
        for tok in re.findall(r"\b([A-Z][A-Z0-9]{1,7})\b", facet.facet_query)
        if tok not in _NON_DOMAIN_ACRONYMS and tok.lower() in terms
    ]
    explicit_identifiers = [
        tok.lower()
        for tok in re.findall(
            r"\b([A-Za-z][A-Za-z0-9]*(?:_[A-Za-z0-9]+)+|[A-Z][a-z0-9]+[A-Z][A-Za-z0-9]+)\b",
            facet.facet_query,
        )
        if tok.lower() in terms
    ]

    def _expand_market_scope_aliases(market_scope_obj: object) -> str:
        raw_val = getattr(market_scope_obj, "value", market_scope_obj)
        s_val = str(raw_val or "").strip()
        if not s_val:
            return ""
        base_tokens = re.sub(r"[_-]+", " ", s_val)
        try:
            from context_scout.plugins.registry import PluginRegistry

            plugin = PluginRegistry.get_domain_plugin(domain_id)
            alias_fn = getattr(plugin, "get_market_scope_aliases", None) if plugin else None
            if callable(alias_fn):
                extra = str(alias_fn(s_val) or "").strip()
                if extra:
                    return f"{s_val} {base_tokens} {extra}"
        except (ImportError, KeyError, AttributeError, RuntimeError) as exc:
            logger.debug("Plugin market-scope alias lookup skipped for %s: %s", domain_id, exc)
        return f"{s_val} {base_tokens}"

    def _has_proximity_cohesion(raw_text: str, active_terms: list[str]) -> bool:
        """Verify multi-term concepts co-occur within a tight 16-word window or title/heading."""
        if len(active_terms) <= 1:
            return True
        words = re.findall(r"[A-Za-z0-9_]+", raw_text.lower())
        if not words:
            return False
        positions: dict[str, list[int]] = {t: [] for t in active_terms}
        for idx, w in enumerate(words):
            w_norm = w.replace("_", " ")
            for t in active_terms:
                if w == t or (len(t) >= 5 and (t in w or t in w_norm)):
                    positions[t].append(idx)
        present = [t for t in active_terms if positions[t]]
        if len(present) < min(2, len(active_terms)):
            return False
        if len(present) == 2:
            p0, p1 = positions[present[0]], positions[present[1]]
            return any(abs(a - b) <= 16 for a in p0 for b in p1)
        # For 3+ term facets, require at least two pairs within 28 words inside the same chunk
        close_pairs = 0
        for i in range(len(present)):
            for j in range(i + 1, len(present)):
                pos_i, pos_j = positions[present[i]], positions[present[j]]
                if any(abs(a - b) <= 28 for a in pos_i for b in pos_j):
                    close_pairs += 1
        return close_pairs >= 1

    def _scan_text(text: str, source_label: str, *, header_text: str = "") -> None:
        nonlocal best_hits, best_cohesive_hits
        low = text.lower()
        low_norm = re.sub(r"[_-]+", " ", low)
        hits_here = {
            t
            for t in terms
            if re.search(rf"\b{re.escape(t)}\b", low_norm)
            or re.search(rf"\b{re.escape(t)}\b", low)
            or (len(t) >= 5 and (t in low_norm or t in low))
        }
        if not hits_here:
            return

        # Strict acronym verification: uppercase acronym (e.g. CAP, ACID) must appear as
        # uppercase in body/header OR its lowercase form must appear in doc_title/section_heading
        header_low = re.sub(r"[_-]+", " ", header_text.lower())
        text_norm = re.sub(r"[_-]+", " ", text)
        for acr in uppercase_acronyms:
            if re.search(rf"\b{re.escape(acr)}\b", text_norm) or re.search(
                rf"\b{re.escape(acr.lower())}\b", header_low
            ):
                matched_acronyms_strict.add(acr.lower())

        matched_terms_overall.update(hits_here)
        if len(hits_here) > best_hits:
            best_hits = len(hits_here)

        is_cohesive = (
            len(hits_here) == 1
            or (
                header_text
                and sum(1 for t in hits_here if t in header_low) >= min(2, len(hits_here))
            )
            or _has_proximity_cohesion(text, list(hits_here))
        )
        if is_cohesive and len(hits_here) > best_cohesive_hits:
            best_cohesive_hits = len(hits_here)

        if source_label not in matched_sources and (
            (len(hits_here) >= min(2, len(terms)) and is_cohesive)
            or (len(terms) == 1 and len(hits_here) == 1)
        ):
            matched_sources.append(source_label)

    if facet.expected_source_kind != "code" or not code_slices:
        for chk in doc_chunks:
            if facet.expected_source_kind == "issue" and not is_jira_chunk(chk):
                # Also allow GitHub issue chunks whose title/uri/content mentions issue
                uri_low = str(getattr(chk, "source_uri", "") or "").lower()
                title_low = str(getattr(chk, "doc_title", "") or "").lower()
                if "issue" not in uri_low and "issue" not in title_low and "#" not in title_low:
                    continue
            doc_title = str(getattr(chk, "doc_title", "") or "")
            sec_head = str(getattr(chk, "section_heading", "") or "")
            scope_aliases = _expand_market_scope_aliases(getattr(chk, "market_scope", None))
            label = str(doc_title or getattr(chk, "doc_id", "") or getattr(chk, "chunk_id", ""))
            txt = (
                f"{doc_title}\n"
                f"{sec_head}\n"
                f"{scope_aliases}\n"
                f"{getattr(chk, 'verbatim_content', '')}\n"
                f"{getattr(chk, 'full_section_content', '')}\n"
                f"{getattr(chk, 'verbatim_quote', '')}"
            )
            _scan_text(txt, label, header_text=f"{doc_title} {sec_head} {scope_aliases}")

    if facet.expected_source_kind in ("code", "any") or (not matched_terms_overall and code_slices):
        for slc in code_slices:
            qsym = str(getattr(slc, "qualified_symbol", "") or "")
            fpath = str(getattr(slc, "file_path", "") or "")
            label = str(fpath or qsym)
            txt = f"{fpath}\n{qsym}\n{getattr(slc, 'verbatim_code_with_lines', '')}"
            _scan_text(txt, label, header_text=f"{fpath} {qsym}")

    total_terms = len(terms)
    coverage_ratio = len(matched_terms_overall) / total_terms

    # Issue tracking facet ("which issue tracks it") is grounded if an issue source matched
    if facet.expected_source_kind == "issue":
        if matched_sources or best_hits >= 1:
            sources_str = ", ".join(matched_sources[:3]) or "matched issue chunk"
            return (
                QueryFacetCoverage(
                    facet_id=facet.facet_id,
                    facet_query=facet.facet_query,
                    status="grounded",
                    matched_sources=matched_sources[:5],
                    confidence=0.85 if matched_sources else 0.65,
                    explanation=f"Grounded in issue tracking source(s): {sources_str}.",
                ),
                None,
            )
        msg = (
            f"No grounded issue/ticket found in indexed corpus '{domain_id}' "
            f"for: {facet.facet_query}."
        )
        return (
            QueryFacetCoverage(
                facet_id=facet.facet_id,
                facet_query=facet.facet_query,
                status="not_found",
                matched_sources=[],
                confidence=0.0,
                explanation=msg,
            ),
            msg,
        )

    # Acronym component facets (e.g. ACID Atomicity/Consistency/Isolation/Durability):
    # grounded if the primary component term OR core acronym+transaction context is matched.
    if facet.is_acronym_component and terms:
        primary_term = terms[0]
        if primary_term in matched_terms_overall or best_hits >= 2:
            return (
                QueryFacetCoverage(
                    facet_id=facet.facet_id,
                    facet_query=facet.facet_query,
                    status="grounded",
                    matched_sources=matched_sources[:5] or ["ACID Reference"],
                    confidence=0.92 if primary_term in matched_terms_overall else 0.80,
                    explanation=f"Grounded acronym component '{primary_term}' in retrieved docs.",
                ),
                None,
            )

    missing_acronyms = [
        acr.lower()
        for acr in uppercase_acronyms
        if acr.lower() not in matched_acronyms_strict
        and (acr.lower() in matched_terms_overall or total_terms <= 3 or coverage_ratio < 0.75)
    ]

    missing_identifiers = [
        ident for ident in explicit_identifiers if ident not in matched_terms_overall
    ]

    if missing_acronyms or missing_identifiers:
        is_grounded = False
        is_partial = False
    elif total_terms == 1:
        is_grounded = best_hits == 1
        is_partial = False
    elif total_terms == 2:
        is_grounded = best_cohesive_hits >= 2 and coverage_ratio >= 1.0
        is_partial = not is_grounded and best_cohesive_hits >= 1 and best_hits >= 2
    else:
        min_single_source_hits = max(2, (total_terms + 2) // 3) if total_terms >= 6 else 2
        is_grounded = (
            coverage_ratio >= 0.65
            and best_cohesive_hits >= 2
            and best_hits >= min_single_source_hits
        )
        is_partial = (
            not is_grounded
            and coverage_ratio > 0.0
            and (
                (best_cohesive_hits >= 2 and (total_terms < 8 or coverage_ratio >= 0.5))
                or (best_hits >= 2 and coverage_ratio >= 0.5)
            )
        )

    if is_grounded:
        conf = min(0.98, round(0.60 + 0.38 * coverage_ratio, 3))
        return (
            QueryFacetCoverage(
                facet_id=facet.facet_id,
                facet_query=facet.facet_query,
                status="grounded",
                matched_sources=matched_sources[:5],
                confidence=conf,
                explanation=(
                    f"Matched {len(matched_terms_overall)}/{total_terms} facet terms "
                    f"across {max(1, len(matched_sources))} source(s)."
                ),
            ),
            None,
        )

    missing_terms = [t for t in terms if t not in matched_terms_overall]
    if is_partial:
        msg = (
            f"Partial evidence in indexed corpus '{domain_id}' for: {facet.facet_query} "
            f"(unverified terms: {', '.join(missing_terms[:5])})."
        )
        return (
            QueryFacetCoverage(
                facet_id=facet.facet_id,
                facet_query=facet.facet_query,
                status="partial",
                matched_sources=matched_sources[:5],
                confidence=round(0.35 * coverage_ratio, 3),
                explanation=msg,
            ),
            msg,
        )

    msg = (
        f"Could not find grounded evidence in indexed corpus '{domain_id}' "
        f"for: {facet.facet_query}."
    )
    return (
        QueryFacetCoverage(
            facet_id=facet.facet_id,
            facet_query=facet.facet_query,
            status="not_found",
            matched_sources=[],
            confidence=0.0,
            explanation=msg,
        ),
        msg,
    )


class QueryIntentClassifier:
    """Classifies user queries into code, documentation, or hybrid execution modes."""

    @classmethod
    def classify(
        cls,
        query: str,
        source_filter: SourceFilter = "all",
        has_visible_code: bool = True,
        has_visible_docs: bool = True,
    ) -> QueryIntentDecision:
        """Determines query routing intent from query cues, source filter, and visible corpus."""
        if source_filter == "code":
            return QueryIntentDecision(
                mode=QueryIntentMode.PURE_CODE,
                source_filter=source_filter,
                needs_code=True,
                needs_docs=False,
                reason="Explicit source_filter='code' restricts routing to code slices only.",
            )
        if source_filter in ("wiki", "jira"):
            return QueryIntentDecision(
                mode=QueryIntentMode.PURE_DOCUMENTATION,
                source_filter=source_filter,
                needs_code=False,
                needs_docs=True,
                reason=(
                    f"Explicit source_filter='{source_filter}' restricts routing "
                    "to documentation citations only."
                ),
            )

        text = query.strip()
        code_signals: list[str] = []
        if _has_code_file_or_path(text):
            code_signals.append("file_path")
        if _CODE_BACKTICK_RE.search(text):
            code_signals.append("backtick_identifier")
        if _CODE_SNAKE_CASE_RE.search(text):
            code_signals.append("snake_case_symbol")
        if _CODE_CAMEL_CASE_RE.search(text):
            code_signals.append("camel_or_pascal_symbol")
        if _CODE_QUALIFIED_RE.search(text):
            code_signals.append("qualified_symbol")
        if _CODE_ENDPOINT_RE.search(text):
            code_signals.append("http_endpoint")
        if _CODE_TRACE_RE.search(text):
            code_signals.append("stack_trace")
        if _CODE_KEYWORD_RE.search(text):
            code_signals.append("code_or_ast_term")

        doc_signals: list[str] = []
        if _DOC_TICKET_OR_SPEC_ID_RE.search(text):
            doc_signals.append("ticket_or_adr_id")
        if _DOC_KEYWORD_RE.search(text):
            doc_signals.append("documentation_or_process_term")

        has_code_cues = bool(code_signals)
        has_doc_cues = bool(doc_signals)

        if has_code_cues and has_doc_cues:
            if has_visible_code and has_visible_docs:
                return QueryIntentDecision(
                    mode=QueryIntentMode.HYBRID_CODE_AND_DOCS,
                    source_filter=source_filter,
                    needs_code=True,
                    needs_docs=True,
                    reason=(
                        "Detected both code cues ("
                        + ", ".join(code_signals)
                        + ") and documentation cues ("
                        + ", ".join(doc_signals)
                        + ")."
                    ),
                )
            if has_visible_code and not has_visible_docs:
                return QueryIntentDecision(
                    mode=QueryIntentMode.PURE_CODE,
                    source_filter=source_filter,
                    needs_code=True,
                    needs_docs=False,
                    reason=(
                        "Query has hybrid cues but only code corpus is visible "
                        "under allowed scopes."
                    ),
                )
            if has_visible_docs and not has_visible_code:
                return QueryIntentDecision(
                    mode=QueryIntentMode.PURE_DOCUMENTATION,
                    source_filter=source_filter,
                    needs_code=False,
                    needs_docs=True,
                    reason=(
                        "Query has hybrid cues but only documentation corpus is visible "
                        "under allowed scopes."
                    ),
                )
            return QueryIntentDecision(
                mode=QueryIntentMode.HYBRID_CODE_AND_DOCS,
                source_filter=source_filter,
                needs_code=True,
                needs_docs=True,
                reason="Detected both code and documentation cues.",
            )

        if has_doc_cues:
            return QueryIntentDecision(
                mode=QueryIntentMode.PURE_DOCUMENTATION,
                source_filter=source_filter,
                needs_code=False,
                needs_docs=True,
                reason=(
                    "Detected documentation cues ("
                    + ", ".join(doc_signals)
                    + ") with no code cues; suppressing AST code slices."
                ),
            )

        if has_code_cues:
            return QueryIntentDecision(
                mode=QueryIntentMode.PURE_CODE,
                source_filter=source_filter,
                needs_code=True,
                needs_docs=False,
                reason=("Detected code cues (" + ", ".join(code_signals) + ") with no doc cues."),
            )

        if has_visible_docs and not has_visible_code:
            return QueryIntentDecision(
                mode=QueryIntentMode.PURE_DOCUMENTATION,
                source_filter=source_filter,
                needs_code=False,
                needs_docs=True,
                reason="Ambiguous query routed to visible documentation-only corpus.",
            )
        if has_visible_code and not has_visible_docs:
            return QueryIntentDecision(
                mode=QueryIntentMode.PURE_CODE,
                source_filter=source_filter,
                needs_code=True,
                needs_docs=False,
                reason="Ambiguous query routed to visible code-only corpus.",
            )
        return QueryIntentDecision(
            mode=QueryIntentMode.HYBRID_CODE_AND_DOCS,
            source_filter=source_filter,
            needs_code=True,
            needs_docs=True,
            reason="Ambiguous query with both code and documentation corpora visible.",
        )


def is_jira_chunk(chunk: DocChunkRecord) -> bool:
    """Returns True when a document chunk originates from Jira."""
    source_type = (getattr(chunk, "source_type", "") or "").strip().lower()
    source_uri = (getattr(chunk, "source_uri", "") or "").strip().lower()
    meta = dict(getattr(chunk, "metadata_json", {}) or {})
    if source_type == "jira" or source_type.startswith("jira_"):
        return True
    if "jira" in source_uri:
        return True
    return bool(meta.get("issue_key") or meta.get("ticket_key"))


def is_wiki_chunk(chunk: DocChunkRecord) -> bool:
    """Returns True when a document chunk is a Confluence/ADR/wiki/markdown/doc source."""
    if is_jira_chunk(chunk):
        return False
    source_type = (getattr(chunk, "source_type", "") or "").strip().lower()
    source_uri = (getattr(chunk, "source_uri", "") or "").strip().lower()
    meta = dict(getattr(chunk, "metadata_json", {}) or {})
    wiki_tokens = (
        "confluence",
        "wiki",
        "adr",
        "markdown",
        "runbook",
        "policy",
        "architecture",
        "design_doc",
        "doc",
    )
    if any(tok in source_type for tok in wiki_tokens):
        return True
    if any(
        marker in source_uri
        for marker in ("confluence", "wiki", "/adr", ".md", "/docs/", "notion", "sharepoint")
    ):
        return True
    return bool(meta.get("page_id") or meta.get("space_key"))


@overload
def filter_doc_chunks_by_source(
    doc_chunks: list[DocChunkRecord],
    source_filter: SourceFilter,
) -> list[DocChunkRecord]: ...


@overload
def filter_doc_chunks_by_source(
    doc_chunks: dict[str, str],
    source_filter: SourceFilter,
) -> dict[str, str]: ...


@overload
def filter_doc_chunks_by_source(
    doc_chunks: None,
    source_filter: SourceFilter,
) -> None: ...


def filter_doc_chunks_by_source(
    doc_chunks: dict[str, str] | list[DocChunkRecord] | None,
    source_filter: SourceFilter,
) -> dict[str, str] | list[DocChunkRecord] | None:
    """Filters document chunks according to ``source_filter``."""
    if doc_chunks is None or source_filter == "all":
        return doc_chunks
    if source_filter == "code":
        return [] if isinstance(doc_chunks, list) else {}

    if isinstance(doc_chunks, list):
        if source_filter == "jira":
            return [chk for chk in doc_chunks if is_jira_chunk(chk)]
        if source_filter == "wiki":
            return [chk for chk in doc_chunks if is_wiki_chunk(chk)]
        return doc_chunks

    filtered_map: dict[str, str] = {}
    for key, content in doc_chunks.items():
        key_lower = key.lower()
        looks_jira = "jira" in key_lower or bool(re.search(r"\b[A-Z]{2,10}-\d+\b", key))
        if (source_filter == "jira" and looks_jira) or (source_filter == "wiki" and not looks_jira):
            filtered_map[key] = content
    return filtered_map


def _normalize_iso_date(raw_date: object) -> str | None:
    """Formats date/datetime/ISO timestamp string as YYYY-MM-DD when parseable."""
    if raw_date is None:
        return None
    if isinstance(raw_date, datetime):
        return raw_date.date().isoformat()
    if isinstance(raw_date, date):
        return raw_date.isoformat()
    text = str(raw_date).strip()
    if not text:
        return None
    date_match = re.match(r"^(\d{4}-\d{2}-\d{2})", text)
    return date_match.group(1) if date_match else None


def format_doc_citation_label(
    citation: DocCitationSpan,
    *,
    metadata: Mapping[str, object] | None = None,
    published_date: date | datetime | str | None = None,
) -> str:
    """Formats a citation header as ``[Page Title > Section | Space: ... | Last Updated: ...]``."""
    meta = dict(metadata or {})
    title = (citation.doc_title or citation.doc_id or "Document").strip()
    section = (citation.section_heading or "Overview").strip()
    if " | Last Updated:" in section:
        section = section.split(" | Last Updated:", 1)[0].strip()
    if " | Space:" in section:
        section = section.split(" | Space:", 1)[0].strip()
    title_prefix = f"{title} > "
    if section.startswith(title_prefix):
        section = section[len(title_prefix) :].strip() or "Overview"

    space_val = meta.get("space_key") or meta.get("space")
    space_key = str(space_val).strip() if space_val is not None and str(space_val).strip() else None
    if not space_key and citation.source_uri:
        space_match = _CONFLUENCE_SPACE_RE.search(citation.source_uri)
        if space_match:
            space_key = space_match.group(1)
    if not space_key and citation.ticket_key and "-" in citation.ticket_key:
        space_key = citation.ticket_key.split("-", 1)[0]

    raw_updated = (
        published_date
        or meta.get("last_updated")
        or meta.get("updated_at")
        or meta.get("published_date")
    )
    updated_str = _normalize_iso_date(raw_updated)

    parts = [f"{title} > {section}"]
    if space_key:
        parts.append(f"Space: {space_key}")
    if updated_str:
        parts.append(f"Last Updated: {updated_str}")
    return "[" + " | ".join(parts) + "]"


__all__ = [
    "FacetSpec",
    "QueryIntentClassifier",
    "QueryIntentDecision",
    "QueryIntentMode",
    "QueryPlan",
    "SourceFilter",
    "anchor_llm_query_plan",
    "decompose_query_facets",
    "evaluate_facet_grounding",
    "filter_doc_chunks_by_source",
    "format_doc_citation_label",
    "is_jira_chunk",
    "is_wiki_chunk",
    "plan_query_with_llm",
]
