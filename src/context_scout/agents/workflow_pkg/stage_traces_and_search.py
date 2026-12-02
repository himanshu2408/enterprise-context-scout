"""Stage detail formatters, _SourceFilteredGraphRepo, conflict & stratified search helpers."""

from __future__ import annotations

import logging
import re
import unicodedata
from typing import Any

from context_scout.agents.conflict_detector import ConflictDetector
from context_scout.agents.intent_router import (
    QueryPlan,
    SourceFilter,
    evaluate_facet_grounding,
    filter_doc_chunks_by_source,
    format_doc_citation_label,
)
from context_scout.agents.preflight_gate import (
    BoundGraphRepository,
)
from context_scout.db.repositories import (
    CalibratedRankedSearchHit,
    DocChunkRecord,
)
from context_scout.schemas.contracts import (
    DocCitationSpan,
    DocumentScope,
    DomainKnowledgeBrief,
    PreFlightValidationReport,
    PrincipalContext,
    QueryFacetCoverage,
    StageConfidence,
    VerbatimCodeSlice,
)

logger = logging.getLogger(__name__)


def _format_scopes(principal: PrincipalContext) -> str:
    return ", ".join(principal.allowed_scopes) if principal.allowed_scopes else "none"


def _stage1_details(
    *,
    domains: list[str],
    principal: PrincipalContext,
    visible_files_count: int,
    visible_chunks_count: int,
    stale_excluded_count: int,
    elapsed_ms: int,
) -> str:
    domains_text = ", ".join(domains)
    stale_suffix = f", {stale_excluded_count} stale excluded" if stale_excluded_count > 0 else ""
    return (
        f"Screened domain(s) [{domains_text}] under PostgreSQL 17 RLS "
        f"(scopes: {_format_scopes(principal)}): {visible_files_count} visible file(s), "
        f"{visible_chunks_count} doc chunk(s){stale_suffix} in {elapsed_ms} ms"
    )


def _stage2_details(
    *,
    model_label: str,
    adapter_id: str,
    pointers_count: int,
    citations_count: int,
    elapsed_ms: int,
) -> str:
    return (
        f"Local {model_label} (adapter '{adapter_id}') drafted {pointers_count} AST pointer(s) "
        f"and {citations_count} citation(s) at $0 paid tokens in {elapsed_ms} ms"
    )


def _stage3_details(
    *,
    slices: list[VerbatimCodeSlice],
    citations_count: int,
    conflicts_count: int,
    elapsed_ms: int,
    budget_tokens: int = 10_000,
) -> str:
    auto_1hop = sum(1 for s in slices if s.auto_expanded_by_ast)
    direct_slices = len(slices) - auto_1hop
    return (
        f"Hydrated {direct_slices} direct slice(s) + {auto_1hop} 1-hop AST dependency slice(s) "
        f"under {budget_tokens:,}-token budget, verified {citations_count} citation(s), "
        f"flagged {conflicts_count} doc-vs-code conflict(s) in {elapsed_ms} ms"
    )


def _stage4_passed_details(
    *,
    report: PreFlightValidationReport,
    pack_tokens: int,
    local_tokens: int,
    total_ms: int,
) -> str:
    checks_total = len(report.check_results) if report.check_results else 6
    checks_passed = (
        sum(1 for ok in report.check_results.values() if ok)
        if report.check_results
        else checks_total
    )
    return (
        f"Passed {checks_passed}/{checks_total} pre-flight checks "
        f"(RRF {report.normalized_rrf_score:.2f}); curated {pack_tokens:,} pack tokens "
        f"from {local_tokens:,} local tokens explored ($0 frontier exploration cost) "
        f"in {total_ms} ms"
    )


def _stage4_failed_details(*, reason: str, total_ms: int) -> str:
    return f"$0 abstention after {total_ms} ms: {reason}"


def _extract_chunk_version(chk: DocChunkRecord) -> str:
    """Extracts normalized document version string from chunk metadata or URI."""
    meta = dict(getattr(chk, "metadata_json", {}) or {})
    raw_ver = (
        meta.get("version")
        or meta.get("page_version")
        or meta.get("version_str")
        or getattr(chk, "version_str", None)
    )
    if raw_ver is not None and str(raw_ver).strip():
        return str(raw_ver).strip()
    uri_match = re.search(r"[?&]v=(\d+)", chk.source_uri or "")
    if uri_match:
        return uri_match.group(1)
    return "1.0"


def _numeric_version(version_str: str) -> float:
    """Parses numeric sort key from a version string, defaulting to 0.0."""
    cleaned = re.sub(r"^[vV]\.?", "", version_str.strip())
    try:
        return float(cleaned)
    except ValueError:
        return 0.0


class _SourceFilteredGraphRepo:
    """Wraps a BoundGraphRepository to enforce source_filter on visible doc chunks."""

    def __init__(self, inner: BoundGraphRepository, source_filter: SourceFilter) -> None:
        self._inner = inner
        self._source_filter = source_filter

    def list_visible_doc_chunks(
        self, principal: PrincipalContext, domain_id: str
    ) -> list[DocChunkRecord]:
        raw_chunks = self._inner.list_visible_doc_chunks(principal, domain_id)
        return filter_doc_chunks_by_source(raw_chunks, self._source_filter)

    def search_visible_doc_chunks(
        self,
        principal: PrincipalContext,
        domain_id: str,
        query_text: str = "",
        market_scope: DocumentScope | None = None,
        limit: int = 10,
    ) -> list[DocChunkRecord]:
        fetch_limit = max(limit, limit * 3) if self._source_filter != "all" else limit
        raw_chunks = self._inner.search_visible_doc_chunks(
            principal=principal,
            domain_id=domain_id,
            query_text=query_text,
            market_scope=market_scope,
            limit=fetch_limit,
        )
        return filter_doc_chunks_by_source(raw_chunks, self._source_filter)[:limit]

    def search_visible_doc_chunks_calibrated(
        self,
        principal: PrincipalContext,
        domain_id: str,
        query_text: str,
        market_scope: DocumentScope | None = None,
        limit: int = 50,
        min_calibrated_score: float = 0.0,
    ) -> tuple[list[DocChunkRecord], list[CalibratedRankedSearchHit]]:
        fetch_limit = max(limit, limit * 3) if self._source_filter != "all" else limit
        raw_chunks, raw_hits = self._inner.search_visible_doc_chunks_calibrated(
            principal=principal,
            domain_id=domain_id,
            query_text=query_text,
            market_scope=market_scope,
            limit=fetch_limit,
            min_calibrated_score=min_calibrated_score,
        )
        filtered_chunks = filter_doc_chunks_by_source(raw_chunks, self._source_filter)[:limit]
        allowed_ids = {str(chk.chunk_id) for chk in filtered_chunks}
        filtered_hits = [hit for hit in raw_hits if str(hit.item_id) in allowed_ids]
        return filtered_chunks, filtered_hits

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


def _detect_pack_conflicts(
    code_slices: list[VerbatimCodeSlice],
    doc_chunks: list[DocChunkRecord],
    initial_conflicts: list[str] | None = None,
) -> list[str]:
    """Runs ConflictDetector across visible Confluence pages and code slices, preserving order."""
    detector = ConflictDetector()
    page_conflicts = detector.detect_confluence_page_conflicts(doc_chunks)
    code_doc_conflicts = detector.detect_code_vs_doc_conflicts(code_slices, doc_chunks)
    combined = [
        *(initial_conflicts or []),
        *page_conflicts,
        *code_doc_conflicts,
    ]
    return list(dict.fromkeys(combined))


def _build_domain_brief_from_citations(
    *,
    user_prompt: str,
    domain_id: str,
    citations: list[DocCitationSpan],
    chunks_by_id: dict[str, DocChunkRecord] | None = None,
) -> DomainKnowledgeBrief:
    """Synthesizes a grounded DomainKnowledgeBrief directly from verified citations."""
    if not citations:
        return DomainKnowledgeBrief(
            brief_title="Insufficient Verified Corpus Citations",
            domain_id=domain_id,
            executive_summary="No verified corpus citations found for prompt.",
            formal_expression_or_rule=None,
            core_findings_and_rules=[],
            domain_constraints_and_caveats=[],
            known_risks_and_failure_modes=[],
            structured_metadata={"domain_id": domain_id, "verified_citations_count": 0},
            verified_citations=[],
        )

    chunk_lookup = chunks_by_id or {}
    formatted_labels: list[str] = []
    findings: list[str] = []
    for cit in citations:
        chk = chunk_lookup.get(cit.chunk_id)
        meta = dict(getattr(chk, "metadata_json", {}) or {}) if chk is not None else None
        pub_date = getattr(chk, "published_date", None) if chk is not None else None
        label = format_doc_citation_label(cit, metadata=meta, published_date=pub_date)
        formatted_labels.append(label)
        clean_quote = unicodedata.normalize("NFKC", cit.verbatim_quote)
        findings.append(f"{label} {clean_quote}")

    primary_title = unicodedata.normalize(
        "NFKC", citations[0].doc_title or citations[0].doc_id or "Verified Documentation"
    )
    return DomainKnowledgeBrief(
        brief_title=primary_title,
        domain_id=domain_id,
        executive_summary=unicodedata.normalize(
            "NFKC",
            f"Grounded synthesis for '{user_prompt.strip()}' across "
            f"{len(citations)} verified citation(s): {'; '.join(formatted_labels)}",
        ),
        formal_expression_or_rule=None,
        core_findings_and_rules=findings,
        domain_constraints_and_caveats=[
            (
                f"Grounded exclusively in {len(citations)} verified non-stale citation(s) "
                f"visible under domain '{domain_id}' RBAC scopes."
            )
        ],
        known_risks_and_failure_modes=[
            (
                "Stale, superseded, or negatively resolved documents are excluded; "
                "re-verify upstream Confluence/Jira revisions before policy changes."
            )
        ],
        structured_metadata={
            "domain_id": domain_id,
            "verified_citations_count": len(citations),
        },
        verified_citations=list(citations),
    )


def _stitch_section_content(
    chk: DocChunkRecord,
    all_chunks: list[DocChunkRecord] | None = None,
) -> str:
    """Stitches adjacent sibling chunks with the same (doc_id, section_heading)."""
    base = (chk.verbatim_content or "").strip()
    if not all_chunks:
        return base
    siblings = [
        c
        for c in all_chunks
        if c.doc_id == chk.doc_id
        and (c.section_heading or "") == (chk.section_heading or "")
        and (c.verbatim_content or "").strip()
    ]
    if len(siblings) <= 1:
        return base
    seen_texts: set[str] = set()
    parts: list[str] = []
    for sib in siblings:
        txt = (sib.verbatim_content or "").strip()
        if txt and txt not in seen_texts:
            seen_texts.add(txt)
            parts.append(txt)
    return "\n\n".join(parts) if parts else base


def _stratified_doc_search(
    bound_repo: BoundGraphRepository | Any,
    *,
    principal: PrincipalContext,
    domain_id: str,
    plan: QueryPlan,
    market_scope: Any = None,
    per_facet_limit: int = 6,
    max_total: int = 12,
) -> list[DocChunkRecord]:
    """Runs holistic + per-facet RRF retrieval and round-robin merges without facet starvation."""
    queries: list[str] = [plan.original_query]
    core_subj = plan.core_subject.strip()
    for f in plan.facets:
        q_cand = (
            f"{core_subj} {f.facet_query}".strip()
            if (
                len(f.key_terms) <= 2
                and core_subj
                and f.facet_query.lower() not in core_subj.lower()
            )
            else f.facet_query
        )
        if q_cand not in queries:
            queries.append(q_cand)

    per_query_results: list[list[DocChunkRecord]] = []
    for q_text in queries:
        try:
            res = bound_repo.search_visible_doc_chunks(
                principal=principal,
                domain_id=domain_id,
                query_text=q_text,
                market_scope=market_scope,
                limit=per_facet_limit,
            )
            per_query_results.append(list(res))
        except Exception as exc:
            logger.debug(
                "Multi-facet doc search failed for domain '%s' (%s): %s",
                domain_id,
                type(exc).__name__,
                exc,
            )
            per_query_results.append([])

    merged: list[DocChunkRecord] = []
    seen_ids: set[str] = set()
    max_len = max((len(r) for r in per_query_results), default=0)
    for idx in range(max_len):
        for bucket in per_query_results:
            if idx < len(bucket):
                chk = bucket[idx]
                cid = str(chk.chunk_id)
                if cid not in seen_ids:
                    seen_ids.add(cid)
                    merged.append(chk)
                    if len(merged) >= max_total:
                        return merged
    return merged


def _evaluate_query_plan_coverage(
    plan: QueryPlan,
    *,
    doc_chunks: list[Any],
    code_slices: list[Any],
    domain_id: str,
) -> tuple[list[QueryFacetCoverage], list[str], float]:
    """Evaluates per-facet grounding -> (coverages, missing_aspects, completeness_ratio)."""
    if not plan.facets:
        return [], [], 1.0
    coverages: list[QueryFacetCoverage] = []
    missing_aspects: list[str] = []
    score_sum = 0.0
    for facet in plan.facets:
        cov, missing_msg = evaluate_facet_grounding(
            facet,
            doc_chunks=doc_chunks,
            code_slices=code_slices,
            domain_id=domain_id,
        )
        coverages.append(cov)
        if missing_msg:
            missing_aspects.append(missing_msg)
        if cov.status == "grounded":
            score_sum += 1.0
        elif cov.status == "partial":
            score_sum += 0.5
    completeness_ratio = round(score_sum / max(1, len(coverages)), 4)
    return coverages, missing_aspects, completeness_ratio


def _compute_stage_confidences(
    *,
    principal: PrincipalContext,
    plan: QueryPlan,
    normalized_rrf: float,
    completeness_ratio: float,
    query_facets: list[QueryFacetCoverage],
    code_slices: list[Any],
    citations: list[Any],
    synthesis_mode: str,
    preflight_report: PreFlightValidationReport | None,
    conflicts_count: int = 0,
    stale_count: int = 0,
    is_abstention: bool = False,
    injection_threat_score: float = 0.0,
) -> list[StageConfidence]:
    """Computes calibrated Stage 1..4 confidence scores and signal breakdowns."""
    grounded_count = sum(1 for f in query_facets if f.status == "grounded")
    total_facets = max(1, len(query_facets) or len(plan.facets))
    rls_count = len(principal.allowed_scopes)

    s1_score = max(
        0.0,
        min(
            1.0,
            (1.0 - injection_threat_score) * (0.85 if rls_count > 0 else 0.50) + 0.15,
        ),
    )
    s1 = StageConfidence.from_score(
        stage=1,
        stage_name="Stage 1: Security, Auth & Intent",
        score=s1_score,
        signals={
            "rls_scopes_count": rls_count,
            "injection_threat_score": round(injection_threat_score, 4),
            "facet_count": len(plan.facets),
            "requested_cardinality": plan.requested_cardinality or 0,
        },
        summary=f"RLS enforced ({rls_count} scopes), {len(plan.facets)} facet(s) parsed.",
    )

    modality_hits = sum(
        [
            1 if code_slices else 0,
            1 if citations else 0,
            1 if (normalized_rrf >= 0.55 and (code_slices or citations)) else 0,
        ]
    )
    modality_cov = modality_hits / 3.0
    if is_abstention or (grounded_count == 0 and not code_slices and not citations):
        s2_score = min(0.20, 0.20 * normalized_rrf)
    else:
        s2_score = 0.45 * normalized_rrf + 0.40 * completeness_ratio + 0.15 * modality_cov
    s2 = StageConfidence.from_score(
        stage=2,
        stage_name="Stage 2: Federated Retrieval",
        score=s2_score,
        signals={
            "normalized_rrf": round(normalized_rrf, 4),
            "grounded_facets": grounded_count,
            "total_facets": total_facets,
            "completeness_ratio": round(completeness_ratio, 4),
            "modality_coverage": round(modality_cov, 3),
        },
        summary=(f"RRF {normalized_rrf:.2f}; {grounded_count}/{total_facets} facets grounded."),
    )

    ast_closure_count = sum(1 for s in code_slices if getattr(s, "auto_expanded_by_ast", False))
    sym_res_ratio = (
        1.0
        if (
            preflight_report is not None
            and preflight_report.check_results.get("check_1_symbol_resolution", True)
        )
        else (0.0 if is_abstention else 0.6)
    )
    mode_base = (
        0.94
        if synthesis_mode == "live_qlora_json"
        else (
            0.88
            if synthesis_mode in ("ast_extractive", "hybrid_federated")
            else (0.82 if synthesis_mode == "degraded_extractive_reranked" else 0.78)
        )
    )
    s3_score = (
        0.0 if is_abstention else (mode_base * (0.4 + 0.6 * completeness_ratio) * sym_res_ratio)
    )
    s3 = StageConfidence.from_score(
        stage=3,
        stage_name="Stage 3: Synthesis & AST Closure",
        score=s3_score,
        signals={
            "symbol_resolution_ratio": round(sym_res_ratio, 4),
            "ast_closure_count": ast_closure_count,
            "synthesis_mode": synthesis_mode,
        },
        summary=f"Mode: {synthesis_mode}; AST closure slices: {ast_closure_count}.",
    )

    if preflight_report is not None and preflight_report.check_results:
        checks_total = len(preflight_report.check_results)
        checks_passed = (
            0 if is_abstention else sum(1 for ok in preflight_report.check_results.values() if ok)
        )
        checks_ratio = checks_passed / max(1, checks_total)
        gate_ok = (not is_abstention) and preflight_report.passed
    else:
        checks_total = 6
        checks_passed = 0 if is_abstention else 6
        checks_ratio = 0.0 if is_abstention else 1.0
        gate_ok = not is_abstention

    conflict_penalty = min(0.20, 0.05 * conflicts_count)
    stale_penalty = min(0.15, 0.05 * stale_count)
    s4_score = (
        0.0
        if not gate_ok
        else max(
            0.0,
            0.50 * checks_ratio
            + 0.35 * completeness_ratio
            + 0.15
            - conflict_penalty
            - stale_penalty,
        )
    )
    s4 = StageConfidence.from_score(
        stage=4,
        stage_name="Stage 4: Pre-Flight Gate & Audit",
        score=s4_score,
        signals={
            "checks_passed": checks_passed,
            "checks_total": checks_total,
            "completeness_ratio": round(completeness_ratio, 4),
            "conflicts_count": conflicts_count,
            "stale_excluded_count": stale_count,
        },
        summary=(
            f"Pre-flight {checks_passed}/{checks_total}; completeness {completeness_ratio:.0%}."
        ),
    )
    return [s1, s2, s3, s4]
