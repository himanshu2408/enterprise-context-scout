"""Graph 1 Phase B mixin: Pre-Flight gate, $0 bounce-back loop, and ContextPack assembly."""

from __future__ import annotations

import contextvars
import logging
import re
import time
import uuid
from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING, Any, Literal

from context_scout.agents.intent_router import (
    QueryIntentDecision,
    QueryIntentMode,
    QueryPlan,
    decompose_query_facets,
)
from context_scout.agents.llm_backend import (
    ComplexityTier,
    LLMBackendSPI,
)
from context_scout.agents.preflight_gate import (
    BoundGraphRepository,
    PreFlightValidator,
)
from context_scout.agents.workflow_pkg.local_gemma_client import LocalGemmaClient
from context_scout.agents.workflow_pkg.models_and_parsing import (
    CALIBRATED_RELEVANCE_FLOOR,
    _hydrate_missing_files_for_paths,
)
from context_scout.agents.workflow_pkg.side_effects_and_mermaid import (
    _build_architecture_mermaid,
    _build_server_side_effects,
    _snap_python_ast_pointer_bounds,
    fetch_slice_ast_edges,
)
from context_scout.agents.workflow_pkg.stage_citations_and_budget import (
    _build_preflight_ledger,
    _has_verified_code_slice_hit,
    _pack_slices_within_budget,
)
from context_scout.agents.workflow_pkg.stage_traces_and_search import (
    _compute_stage_confidences,
    _detect_pack_conflicts,
    _evaluate_query_plan_coverage,
    _stage4_failed_details,
    _stage4_passed_details,
)
from context_scout.ast_engine.dependency_expander import ASTDependencyExpander
from context_scout.ast_engine.deterministic_slicer import DeterministicSlicer
from context_scout.db.repositories import (
    ASTEdgeRecord,
    ASTSymbolRecord,
    CodeFileRecord,
    DocChunkRecord,
    SideEffectRecord,
)
from context_scout.schemas.contracts import (
    CodeSlicePointer,
    DocCitationSpan,
    DomainKnowledgeBrief,
    DomainPackManifest,
    ImplementationContextPack,
    InsufficientContextDiagnostic,
    ModificationIntent,
    PrincipalContext,
    QueryFacetCoverage,
    RetrievalHitTrace,
    StageExecutionTrace,
    VerbatimCodeSlice,
)
from context_scout.telemetry.cost_governance import DEFAULT_EXPLORATION_TOKEN_KILL_SWITCH

logger = logging.getLogger(__name__)


def _retrieval_gate_overridden(
    *,
    check_results: Mapping[str, bool],
    llm_verified_sufficient: bool,
    doc_only: bool,
    enabled: bool,
) -> bool:
    """True when ONLY the uncalibrated retrieval-score check failed and the live LLM verdict
    plus 100% verified citations already vouch for the answer (documentation queries only)."""
    if not (enabled and doc_only and llm_verified_sufficient):
        return False
    failed = [name for name, ok in check_results.items() if not ok]
    return failed == ["check_3_rrf"]


class Graph1GateMixin:
    """Executes Graph 1 Stage 3 PreFlight bounce-back loop and Stage 4 pack assembly."""

    if TYPE_CHECKING:
        repo: Any
        slicer: DeterministicSlicer
        expander: ASTDependencyExpander
        validator: PreFlightValidator
        local_client: LocalGemmaClient
        llm_backend: LLMBackendSPI | None
        _run_ctx: contextvars.ContextVar[dict[str, Any] | None]

        def _coalesce_and_enrich_target_file_slices(
            self, hydrated_slices: list[VerbatimCodeSlice], *args: Any, **kwargs: Any
        ) -> list[VerbatimCodeSlice]: ...

    def _execute_graph1_phase_b(self, run_ctx: dict[str, Any], g1_state: dict[str, Any]) -> None:
        dag_t0: float = run_ctx["dag_t0"]
        user_prompt: str = run_ctx["user_prompt"]
        effective_query: str = run_ctx["effective_query"]
        principal: PrincipalContext = run_ctx["principal"]
        domain_id: str = run_ctx["domain_id"]
        active_trace_id: str = run_ctx["active_trace_id"]
        normalized_rrf_score: float | None = run_ctx["normalized_rrf_score"]
        filtered_doc_chunks = run_ctx["filtered_doc_chunks"]
        stale_excluded_s1: int = run_ctx["stale_excluded_s1"]
        supporting_doc_citations: list[DocCitationSpan] | None = run_ctx["supporting_doc_citations"]
        max_bounce_backs: int = run_ctx["max_bounce_backs"]
        on_stage_event = run_ctx["on_stage_event"]
        manifest: DomainPackManifest = run_ctx["manifest"]
        run_bound_repo: BoundGraphRepository = run_ctx["run_bound_repo"]
        s1_trace: StageExecutionTrace = run_ctx["s1_trace"]
        query_plan: QueryPlan = run_ctx["query_plan"]
        complexity_tier: ComplexityTier = run_ctx["complexity_tier"]
        effective_budget: int = run_ctx["effective_budget"]
        session_id: str | None = run_ctx.get("session_id")
        commit_drift_warnings: list[str] = run_ctx.get("commit_drift_warnings", [])

        gpu_degraded: bool = g1_state["gpu_degraded"]
        auto_research_route: bool = g1_state["auto_research_route"]
        used_research_domain: str | None = g1_state["used_research_domain"]
        research_domain_id: str = g1_state["research_domain_id"] or domain_id
        reranked_s1_docs: list[DocChunkRecord] = g1_state["reranked_s1_docs"]
        stage2_hits: list[RetrievalHitTrace] = g1_state["stage2_hits"]
        bound_repo: BoundGraphRepository = g1_state["bound_repo"]
        visible_symbols: list[ASTSymbolRecord] = g1_state["visible_symbols"]
        files_by_path: dict[str, CodeFileRecord] = g1_state["files_by_path"]
        overlay_files_by_path: dict[str, Any] = g1_state["overlay_files_by_path"]
        candidate_pointers: list[CodeSlicePointer] = g1_state["candidate_pointers"]
        hydrated_slices: list[VerbatimCodeSlice] = g1_state["hydrated_slices"]
        supporting_doc_citations = g1_state["supporting_doc_citations"]
        domain_knowledge_brief: DomainKnowledgeBrief | None = g1_state["domain_knowledge_brief"]
        retriever_doc_scores: dict[str, float] = dict(g1_state.get("retriever_doc_scores") or {})
        conflicts: list[Any] = g1_state["conflicts"]
        conflict_doc_chunks: list[DocChunkRecord] = g1_state["conflict_doc_chunks"]
        s2_trace: StageExecutionTrace = g1_state["s2_trace"]
        s3_trace: StageExecutionTrace = g1_state["s3_trace"]
        intent_decision: QueryIntentDecision = g1_state["intent_decision"]
        calibrated_retrieval_score: float = g1_state["calibrated_retrieval_score"] or 0.0
        effective_rrf_score: float | None = g1_state["effective_rrf_score"]
        unresolved_pointers: list[CodeSlicePointer] = g1_state["unresolved_pointers"]
        _synth_code_pointers: Callable[..., Any] = g1_state["_synth_code_pointers"]

        # =====================================================================
        # Stage 3: Pre-Flight Gate & $0 Local 4-Turn SWE-Grep Remediation Loop
        # =====================================================================
        if not hydrated_slices and not supporting_doc_citations:
            no_ctx_reason = (
                f"No matching code symbols, files, or verified document citations "
                f"found in '{domain_id}' for query: '{user_prompt.strip()}'. "
                "Paid frontier tokens spent: 0."
            )
            no_ctx_plan = decompose_query_facets(effective_query)
            no_ctx_facets = (
                [
                    QueryFacetCoverage(
                        facet_id=f.facet_id,
                        facet_query=f.facet_query,
                        status="not_found",
                        matched_sources=[],
                        confidence=0.0,
                        explanation=f"No grounded evidence found in '{domain_id}'.",
                    )
                    for f in no_ctx_plan.facets
                ]
                if no_ctx_plan.facets
                else []
            )
            no_ctx_confidences = _compute_stage_confidences(
                principal=principal,
                plan=no_ctx_plan,
                normalized_rrf=0.0,
                completeness_ratio=0.0,
                query_facets=no_ctx_facets,
                code_slices=[],
                citations=[],
                synthesis_mode="ast_extractive",
                preflight_report=None,
                stale_count=stale_excluded_s1,
                is_abstention=True,
            )
            s4_empty_trace = StageExecutionTrace(
                stage=4,
                stage_name="Stage 4: Pre-Flight Sufficiency Gate",
                status="failed",
                elapsed_ms=float(max(1, int((time.perf_counter() - dag_t0) * 1000))),
                summary=no_ctx_reason,
                sufficiency_verdict="insufficient",
                grounded_facets=0,
                total_facets=len(no_ctx_facets),
                checks=_build_preflight_ledger(
                    report=None,
                    calibrated_score=calibrated_retrieval_score,
                    min_floor=CALIBRATED_RELEVANCE_FLOOR,
                    sufficiency_verdict="insufficient",
                    grounded_facets=0,
                    total_facets=len(no_ctx_facets),
                ),
                final_decision="abstain_zero_paid",
                paid_tokens_spent=0,
            )
            if on_stage_event is not None:
                total_ms = max(1, int((time.perf_counter() - dag_t0) * 1000))
                on_stage_event(
                    {
                        "event_type": "stage_update",
                        "stage": 4,
                        "stage_name": "Stage 4: Pre-Flight Sufficiency Gate",
                        "status": "failed",
                        "details": _stage4_failed_details(reason=no_ctx_reason, total_ms=total_ms),
                        "confidence": no_ctx_confidences[3].model_dump(),
                        "stage_trace": s4_empty_trace.model_dump(),
                    }
                )
            unresolved_syms = list(
                dict.fromkeys(p.qualified_symbol for p in unresolved_pointers if p.qualified_symbol)
            )
            unresolved_files = list(
                dict.fromkeys(p.file_path for p in unresolved_pointers if p.file_path)
            )
            run_ctx["result"] = InsufficientContextDiagnostic(
                trace_id=active_trace_id,
                domain_id=domain_id,
                reason=no_ctx_reason,
                missing_symbols=unresolved_syms,
                missing_items=(
                    [f"unresolved_pointer:{s}" for s in unresolved_syms]
                    or [f"domain:{domain_id}:no_verifiable_context"]
                ),
                partial_candidate_files=unresolved_files,
                paid_tokens_spent=0,
                query_facets=no_ctx_facets,
                missing_or_unverified_aspects=[f.facet_query for f in no_ctx_plan.facets],
                retriever_doc_scores=retriever_doc_scores,
                stage_confidences=no_ctx_confidences,
                stage_traces=[s1_trace, s2_trace, s3_trace, s4_empty_trace],
            )
            return

        val_domain = (
            research_domain_id if (auto_research_route or used_research_domain) else domain_id
        )
        initial_report = self.validator.validate(
            code_slices=hydrated_slices,
            user_prompt=effective_query,
            supporting_doc_citations=supporting_doc_citations,
            normalized_rrf_score=effective_rrf_score,
            cross_encoder_score=g1_state.get("cross_encoder_score"),
            repo=run_bound_repo,
            principal=principal,
            domain_id=val_domain,
            doc_chunks=filtered_doc_chunks,
            overlay_files_by_path=overlay_files_by_path or None,
        )

        final_report = initial_report
        remediation_turns_used = 0
        max_remediation_turns = min(3, max(0, max_bounce_backs))
        while (
            not final_report.passed
            and remediation_turns_used < max_remediation_turns
            and intent_decision.mode != QueryIntentMode.PURE_DOCUMENTATION
        ):
            remediation_turns_used += 1
            active_feedback = final_report.bounce_back_feedback or (
                "Pre-flight validation triggered $0 local self-correction pass "
                f"#{remediation_turns_used}"
            )
            logger.info(
                "Stage 3 Pre-Flight validation failed ($0 local bounce-back turn %d/%d): %s",
                remediation_turns_used,
                max_remediation_turns,
                active_feedback,
            )
            if on_stage_event is not None:
                on_stage_event(
                    {
                        "event_type": "bounce_back",
                        "stage": 3,
                        "status": "bounce_back_triggered",
                        "turn": remediation_turns_used + 1,
                        "feedback": active_feedback,
                        "paid_tokens_spent": 0,
                        "cost_usd": 0.0,
                        "details": "$0 local bounce-back loop triggered to resolve missing symbols",
                    }
                )
            remediated_pointers = _synth_code_pointers(
                effective_query,
                bounce_back_feedback=active_feedback,
            )
            if final_report.unresolved_symbols:
                sym_by_id_cache: dict[uuid.UUID, CodeFileRecord] = {
                    f.file_id: f for f in files_by_path.values()
                }
                for dep_qname in final_report.unresolved_symbols[:24]:
                    dep_bare = dep_qname.rsplit(".", 1)[-1]
                    matched_dep = None
                    try:
                        dep_hits = run_bound_repo.search_visible_ast_symbols(
                            principal, val_domain, dep_qname, limit=5
                        )
                        matched_dep = next(
                            (
                                s
                                for s in dep_hits
                                if s.qualified_name == dep_qname
                                or s.qualified_name.endswith(f".{dep_bare}")
                                or s.bare_name == dep_bare
                            ),
                            None,
                        )
                        if matched_dep is None and dep_bare != dep_qname:
                            bare_hits = run_bound_repo.search_visible_ast_symbols(
                                principal, val_domain, dep_bare, limit=10
                            )
                            matched_dep = next(
                                (
                                    s
                                    for s in bare_hits
                                    if s.qualified_name == dep_qname
                                    or s.qualified_name.endswith(f".{dep_bare}")
                                    or s.bare_name == dep_bare
                                ),
                                None,
                            )
                    except Exception as exc:
                        logger.debug(
                            "Bounce-back symbol lookup failed for %s (%s): %s",
                            dep_qname,
                            type(exc).__name__,
                            exc,
                        )
                        matched_dep = None
                    if matched_dep is None:
                        continue
                    dep_file = sym_by_id_cache.get(matched_dep.file_id)
                    if dep_file is None:
                        try:
                            fetched_by_id = run_bound_repo.get_code_files_by_ids(
                                principal, val_domain, [matched_dep.file_id]
                            )
                            if fetched_by_id:
                                dep_file = fetched_by_id[0]
                                files_by_path.setdefault(dep_file.file_path, dep_file)
                                sym_by_id_cache[dep_file.file_id] = dep_file
                        except Exception as exc:
                            logger.debug(
                                "Bounce-back file lookup failed for %s (%s): %s",
                                dep_qname,
                                type(exc).__name__,
                                exc,
                            )
                    if dep_file is not None:
                        remediated_pointers.append(
                            CodeSlicePointer(
                                repo_name=dep_file.repo_name,
                                file_path=dep_file.file_path,
                                qualified_symbol=matched_dep.qualified_name,
                                start_line=matched_dep.start_line,
                                end_line=matched_dep.end_line,
                                selection_reason="Bounce-back 1-hop dependency closure",
                                modification_intent=ModificationIntent.REFERENCE_ONLY,
                            )
                        )
            _hydrate_missing_files_for_paths(
                run_bound_repo,
                principal,
                val_domain,
                [p.file_path for p in remediated_pointers],
                files_by_path,
            )
            added_any = False
            for ptr in remediated_pointers:
                if not any(
                    s.file_path == ptr.file_path and s.qualified_symbol == ptr.qualified_symbol
                    for s in hydrated_slices
                ):
                    file_rec = files_by_path.get(ptr.file_path)
                    if file_rec is not None:
                        try:
                            snapped_ptr = _snap_python_ast_pointer_bounds(ptr, file_rec)
                            remed_slice = self.slicer.slice_pointer(
                                pointer=snapped_ptr,
                                file_record=file_rec,
                                auto_expanded_by_ast=False,
                            )
                            hydrated_slices.append(remed_slice)
                            added_any = True
                        except Exception as exc:
                            logger.debug(
                                "Skipping remediated slice %s (%s): %s",
                                ptr.file_path,
                                type(exc).__name__,
                                exc,
                            )

            final_report = self.validator.validate(
                code_slices=hydrated_slices,
                user_prompt=effective_query,
                supporting_doc_citations=supporting_doc_citations,
                normalized_rrf_score=effective_rrf_score,
                cross_encoder_score=g1_state.get("cross_encoder_score"),
                repo=run_bound_repo,
                principal=principal,
                domain_id=val_domain,
                doc_chunks=filtered_doc_chunks,
                overlay_files_by_path=overlay_files_by_path or None,
            )
            if not added_any:
                break

        total_slice_chars_prelim = sum(len(s.verbatim_code_with_lines) for s in hydrated_slices)
        citation_chars = (
            sum(len(c.verbatim_quote) for c in supporting_doc_citations)
            if supporting_doc_citations
            else 0
        )
        brief_chars = (
            (
                len(domain_knowledge_brief.brief_title)
                + len(domain_knowledge_brief.executive_summary)
                + sum(len(x) for x in domain_knowledge_brief.core_findings_and_rules)
                + sum(len(x) for x in domain_knowledge_brief.domain_constraints_and_caveats)
                + sum(len(x) for x in domain_knowledge_brief.known_risks_and_failure_modes)
            )
            if domain_knowledge_brief is not None
            else 0
        )
        overhead_tokens = int((citation_chars + brief_chars) / 3.8)
        if hydrated_slices:
            slice_budget = (
                max(64, effective_budget - min(effective_budget // 2, overhead_tokens))
                if effective_budget > 128
                else effective_budget
            )
            hydrated_slices, budgeted_slice_tokens = _pack_slices_within_budget(
                hydrated_slices, slice_budget
            )
        else:
            budgeted_slice_tokens = 0
        if supporting_doc_citations and overhead_tokens + budgeted_slice_tokens > effective_budget:
            allowed_cit_tokens = max(0, effective_budget - budgeted_slice_tokens)
            kept_cits: list[DocCitationSpan] = []
            used_cit_tokens = 0
            for cit in supporting_doc_citations:
                cit_toks = max(1, int(len(cit.verbatim_quote) / 3.8))
                if not kept_cits or used_cit_tokens + cit_toks <= allowed_cit_tokens:
                    kept_cits.append(cit)
                    used_cit_tokens += cit_toks
            supporting_doc_citations = kept_cits

        if (
            domain_knowledge_brief is not None
            and domain_knowledge_brief.query_facets
            and not hydrated_slices
        ):
            pack_facets = list(domain_knowledge_brief.query_facets)
            pack_missing = list(domain_knowledge_brief.missing_or_unverified_aspects)
            pack_completeness = float(domain_knowledge_brief.completeness_ratio)
            pack_synth_mode: Literal[
                "live_qlora_json",
                "live_base_gemma4_json",
                "deterministic_extractive_fallback",
                "degraded_extractive_reranked",
                "ast_extractive",
                "hybrid_federated",
            ] = (
                "degraded_extractive_reranked"
                if gpu_degraded
                else domain_knowledge_brief.synthesis_mode
            )
        else:
            base_eval_chunks = (
                list(filtered_doc_chunks)
                if isinstance(filtered_doc_chunks, list)
                else list(reranked_s1_docs)
            )
            eval_doc_chunks: list[Any] = [*(supporting_doc_citations or []), *base_eval_chunks]
            pack_facets, pack_missing, pack_completeness = _evaluate_query_plan_coverage(
                query_plan,
                doc_chunks=eval_doc_chunks,
                code_slices=hydrated_slices,
                domain_id=val_domain,
            )
            if domain_knowledge_brief is not None:
                domain_knowledge_brief.query_facets = pack_facets
                domain_knowledge_brief.missing_or_unverified_aspects = pack_missing
                domain_knowledge_brief.completeness_ratio = pack_completeness
                if gpu_degraded:
                    domain_knowledge_brief = domain_knowledge_brief.model_copy(
                        update={"synthesis_mode": "degraded_extractive_reranked"}
                    )
                pack_synth_mode = (
                    "degraded_extractive_reranked"
                    if gpu_degraded
                    else domain_knowledge_brief.synthesis_mode
                )
            elif gpu_degraded:
                pack_synth_mode = "degraded_extractive_reranked"
            elif hydrated_slices and supporting_doc_citations:
                pack_synth_mode = "hybrid_federated"
            elif hydrated_slices:
                pack_synth_mode = "ast_extractive"
            else:
                pack_synth_mode = "deterministic_extractive_fallback"

        grounded_facet_count = sum(1 for f in pack_facets if f.status == "grounded")
        partial_facet_count = sum(1 for f in pack_facets if f.status == "partial")
        has_direct_symbol_hit = _has_verified_code_slice_hit(
            effective_query,
            hydrated_slices,
            partial_facet_count=partial_facet_count,
        )
        effective_sufficiency: Literal["sufficient", "partial", "insufficient"] = (
            domain_knowledge_brief.sufficiency_verdict
            if domain_knowledge_brief is not None
            else (
                "sufficient"
                if (grounded_facet_count > 0 or has_direct_symbol_hit or not pack_facets)
                else ("partial" if partial_facet_count > 0 else "insufficient")
            )
        )
        floor_failed = (
            normalized_rrf_score is None
            and bool(stage2_hits)
            and calibrated_retrieval_score < CALIBRATED_RELEVANCE_FLOOR
            and not has_direct_symbol_hit
        )
        live_synth_modes = ("live_base_gemma4_json", "live_qlora_json", "live_mlx_json")
        raw_brief_verdict = (
            domain_knowledge_brief.sufficiency_verdict
            if domain_knowledge_brief is not None
            else "insufficient"
        )
        llm_verified_sufficient = (
            pack_synth_mode in live_synth_modes
            and raw_brief_verdict in ("sufficient", "partial")
            and bool(supporting_doc_citations)
            and final_report.citations_verified_100_pct
        )
        if (
            pack_facets
            and grounded_facet_count == 0
            and (partial_facet_count == 0 or not llm_verified_sufficient)
            and not has_direct_symbol_hit
            and not llm_verified_sufficient
        ):
            effective_sufficiency = "insufficient"

        s3_trace.grounded_facets = grounded_facet_count
        s3_trace.total_facets = len(pack_facets)
        s3_trace.sufficiency_verdict = effective_sufficiency
        s4_ledger = _build_preflight_ledger(
            report=final_report,
            calibrated_score=calibrated_retrieval_score,
            min_floor=CALIBRATED_RELEVANCE_FLOOR,
            sufficiency_verdict=effective_sufficiency,
            grounded_facets=grounded_facet_count,
            total_facets=len(pack_facets),
            llm_verified_sufficient=llm_verified_sufficient,
            code_symbol_verified=(has_direct_symbol_hit and not floor_failed),
        )

        retrieval_gate_overridden = not final_report.passed and _retrieval_gate_overridden(
            check_results=final_report.check_results,
            llm_verified_sufficient=llm_verified_sufficient,
            doc_only=intent_decision.mode == QueryIntentMode.PURE_DOCUMENTATION,
            enabled=self.validator.domain_config.llm_verdict_overrides_retrieval_gate,
        )
        if retrieval_gate_overridden:
            logger.info(
                "Retrieval-score gate overridden by LLM-verified sufficiency "
                "(top score %.3f, domain %s).",
                final_report.normalized_rrf_score or 0.0,
                domain_id,
            )
        if (
            (not final_report.passed and not retrieval_gate_overridden)
            or (floor_failed and not llm_verified_sufficient)
            or effective_sufficiency == "insufficient"
        ):
            if not final_report.passed and not retrieval_gate_overridden:
                fail_reason = final_report.bounce_back_feedback or "Pre-Flight validation failed"
            elif floor_failed and not llm_verified_sufficient:
                fail_reason = (
                    f"Calibrated retrieval relevance {calibrated_retrieval_score:.3f} is below "
                    f"floor {CALIBRATED_RELEVANCE_FLOOR:.2f} in '{domain_id}'. "
                    "Paid frontier tokens spent: 0."
                )
            else:
                fail_reason = (
                    f"Abstained ($0 spent): the requested topic or identifiers are not present "
                    f"in the indexed '{domain_id}' domain corpus for query: "
                    f"'{user_prompt.strip()}'. Paid frontier tokens spent: 0."
                )
            diag_rrf = (
                0.0
                if (
                    (floor_failed and not llm_verified_sufficient)
                    or effective_sufficiency == "insufficient"
                )
                else final_report.normalized_rrf_score
            )
            diag_confidences = _compute_stage_confidences(
                principal=principal,
                plan=query_plan,
                normalized_rrf=diag_rrf,
                completeness_ratio=0.0,
                query_facets=pack_facets,
                code_slices=hydrated_slices,
                citations=supporting_doc_citations or [],
                synthesis_mode=pack_synth_mode,
                preflight_report=final_report,
                stale_count=stale_excluded_s1,
                is_abstention=True,
            )
            s4_fail_trace = StageExecutionTrace(
                stage=4,
                stage_name="Stage 4: Pre-Flight Sufficiency Gate",
                status="failed",
                elapsed_ms=float(max(1, int((time.perf_counter() - dag_t0) * 1000))),
                summary=fail_reason,
                sufficiency_verdict=effective_sufficiency,
                grounded_facets=grounded_facet_count,
                total_facets=len(pack_facets),
                checks=s4_ledger,
                final_decision="abstain_zero_paid",
                paid_tokens_spent=0,
            )
            if on_stage_event is not None:
                total_ms = max(1, int((time.perf_counter() - dag_t0) * 1000))
                on_stage_event(
                    {
                        "event_type": "stage_update",
                        "stage": 4,
                        "stage_name": "Stage 4: Pre-Flight Sufficiency Gate",
                        "status": "failed",
                        "details": _stage4_failed_details(reason=fail_reason, total_ms=total_ms),
                        "confidence": diag_confidences[3].model_dump(),
                        "stage_trace": s4_fail_trace.model_dump(),
                    }
                )
            diag = self.validator.create_diagnostic(
                trace_id=active_trace_id,
                domain_id=domain_id,
                report=final_report,
                partial_candidate_files=list({s.file_path for s in hydrated_slices}),
                custom_reason=fail_reason,
            )
            diag.query_facets = pack_facets
            diag.missing_or_unverified_aspects = pack_missing
            diag.retriever_doc_scores = retriever_doc_scores
            diag.stage_confidences = diag_confidences
            diag.stage_traces = [s1_trace, s2_trace, s3_trace, s4_fail_trace]
            run_ctx["result"] = diag
            return

        # =====================================================================
        # Stage 4: Context Pack Assembly
        # =====================================================================
        plan = [
            f"Stage 1: Verified domain '{domain_id}' via {manifest.display_name}",
            f"Stage 2: Hydrated {len(hydrated_slices)} code slices with AST 1-hop closure",
            (
                "Stage 3: Pre-Flight gate PASSED with Normalized RRF "
                f"{final_report.normalized_rrf_score:.4f}"
            ),
            "Stage 4: Assembled compiler-complete ImplementationContextPack for handoff",
        ]
        is_multi_facet_plan = (query_plan.requested_cardinality or 0) >= 2 or len(
            query_plan.facets
        ) >= 2
        if is_multi_facet_plan and hydrated_slices and domain_knowledge_brief is None:
            for slc in hydrated_slices[:6]:
                role_tag = "1-hop AST dependency" if slc.auto_expanded_by_ast else "Primary match"
                plan.append(
                    f"{role_tag}: {slc.qualified_symbol} "
                    f"({slc.file_path}:L{slc.start_line}-L{slc.end_line})"
                )
        if is_multi_facet_plan and pack_missing:
            plan.append(
                "Partial corpus coverage — missing/unverified aspects: " + "; ".join(pack_missing)
            )

        total_slice_chars = sum(len(s.verbatim_code_with_lines) for s in hydrated_slices)
        if supporting_doc_citations:
            total_slice_chars += sum(len(c.verbatim_quote) for c in supporting_doc_citations)
        if domain_knowledge_brief is not None:
            total_slice_chars += (
                len(domain_knowledge_brief.brief_title)
                + len(domain_knowledge_brief.executive_summary)
                + sum(len(x) for x in domain_knowledge_brief.core_findings_and_rules)
                + sum(len(x) for x in domain_knowledge_brief.domain_constraints_and_caveats)
                + sum(len(x) for x in domain_knowledge_brief.known_risks_and_failure_modes)
            )
        est_pack_tokens = min(
            effective_budget,
            max(1, int(total_slice_chars / 3.8)),
        )
        explored_file_paths = {p.file_path for p in candidate_pointers} | {
            s.file_path for s in hydrated_slices
        }
        explored_files = [files_by_path[p] for p in explored_file_paths if p in files_by_path]
        explored_file_tokens = sum(max(1, int(len(f.raw_content) / 3.8)) for f in explored_files)
        _ = total_slice_chars_prelim

        prompt_ident_words = set(re.findall(r"[A-Za-z_][A-Za-z0-9_]{2,}", effective_query))
        matched_ast_symbols = [
            s
            for s in visible_symbols
            if any(w.lower() in s.qualified_name.lower() for w in prompt_ident_words if len(w) >= 3)
        ]
        candidate_symbol_tokens = sum(
            max(1, int(len(s.signature_skeleton + " " + s.contextual_summary) / 3.8))
            for s in matched_ast_symbols
        )

        retrieved_doc_tokens = 0
        if supporting_doc_citations:
            retrieved_doc_tokens += sum(
                max(1, int(len(c.verbatim_quote) / 3.8)) for c in supporting_doc_citations
            )
        if filtered_doc_chunks:
            if isinstance(filtered_doc_chunks, list):
                retrieved_doc_tokens += sum(
                    max(1, int(len(c.verbatim_content) / 3.8)) for c in filtered_doc_chunks
                )
            elif isinstance(filtered_doc_chunks, dict):
                retrieved_doc_tokens += sum(
                    max(1, int(len(v) / 3.8)) for v in filtered_doc_chunks.values()
                )
        elif reranked_s1_docs:
            retrieved_doc_tokens += sum(
                max(1, int(len(c.verbatim_content) / 3.8))
                for c in reranked_s1_docs
                if not bool(getattr(c, "is_stale", False))
            )

        total_tokens_explored = (
            est_pack_tokens + explored_file_tokens + candidate_symbol_tokens + retrieved_doc_tokens
        )
        if not explored_files and not matched_ast_symbols and supporting_doc_citations:
            total_tokens_explored = max(total_tokens_explored, est_pack_tokens, 15000)

        local_tokens_consumed = max(est_pack_tokens, total_tokens_explored)

        if local_tokens_consumed > DEFAULT_EXPLORATION_TOKEN_KILL_SWITCH:
            kill_reason = (
                f"Automated kill-switch triggered: cumulative exploration tokens "
                f"({local_tokens_consumed:,}) exceeded safety ceiling "
                f"({DEFAULT_EXPLORATION_TOKEN_KILL_SWITCH:,})"
            )
            logger.warning(
                "Exploration token kill-switch triggered: cumulative local tokens %d > cap %d",
                local_tokens_consumed,
                DEFAULT_EXPLORATION_TOKEN_KILL_SWITCH,
            )
            if on_stage_event is not None:
                total_ms = max(1, int((time.perf_counter() - dag_t0) * 1000))
                on_stage_event(
                    {
                        "event_type": "stage_update",
                        "stage": 4,
                        "stage_name": "Stage 4: Pre-Flight Deterministic Validation",
                        "status": "failed",
                        "details": _stage4_failed_details(reason=kill_reason, total_ms=total_ms),
                    }
                )
            run_ctx["result"] = InsufficientContextDiagnostic(
                trace_id=active_trace_id,
                domain_id=domain_id,
                reason=kill_reason,
                missing_symbols=[],
                partial_candidate_files=[],
                failure_check="kill_switch_exploration_breached",
                paid_tokens_spent=0,
                retriever_doc_scores=retriever_doc_scores,
            )
            return

        conflicts = _detect_pack_conflicts(hydrated_slices, conflict_doc_chunks)
        stage_confidences = _compute_stage_confidences(
            principal=principal,
            plan=query_plan,
            normalized_rrf=final_report.normalized_rrf_score,
            completeness_ratio=pack_completeness,
            query_facets=pack_facets,
            code_slices=hydrated_slices,
            citations=supporting_doc_citations or [],
            synthesis_mode=pack_synth_mode,
            preflight_report=final_report,
            conflicts_count=len(conflicts),
            stale_count=stale_excluded_s1,
            is_abstention=False,
        )
        s4_pass_trace = StageExecutionTrace(
            stage=4,
            stage_name="Stage 4: Pre-Flight Sufficiency Gate",
            status="completed",
            elapsed_ms=float(max(1, int((time.perf_counter() - dag_t0) * 1000))),
            summary=(
                f"Handoff ready (calibrated={calibrated_retrieval_score:.3f}, "
                f"sufficiency={effective_sufficiency}, "
                f"facets={grounded_facet_count}/{len(pack_facets)})."
            ),
            sufficiency_verdict=effective_sufficiency,
            grounded_facets=grounded_facet_count,
            total_facets=len(pack_facets),
            checks=s4_ledger,
            final_decision="handoff_ready",
            paid_tokens_spent=0,
        )
        g1_side_effect_records: list[SideEffectRecord] = []
        g1_ast_edges: list[ASTEdgeRecord] = []
        if hydrated_slices:
            try:
                g1_side_effect_records = list(
                    bound_repo.list_visible_side_effects(principal, domain_id)
                )
            except Exception as exc:
                logger.debug("Skipping PG side_effects lookup (%s): %s", type(exc).__name__, exc)
            try:
                g1_ast_edges = fetch_slice_ast_edges(
                    bound_repo, principal, domain_id, hydrated_slices, visible_symbols
                )
            except Exception as exc:
                logger.debug("Skipping AST edges lookup (%s): %s", type(exc).__name__, exc)
        g1_side_effects = _build_server_side_effects(
            code_slices=hydrated_slices,
            files_by_path=files_by_path,
            side_effect_records=g1_side_effect_records,
            conflicts=conflicts,
            domain_id=domain_id,
            brief_title=domain_knowledge_brief.brief_title if domain_knowledge_brief else None,
        )
        g1_arch_mermaid = _build_architecture_mermaid(
            code_slices=hydrated_slices,
            citations=supporting_doc_citations or [],
            side_effects=g1_side_effects,
            ast_edges=g1_ast_edges,
            symbols_by_id={s.symbol_id: s for s in visible_symbols},
        )
        if domain_knowledge_brief is not None and not domain_knowledge_brief.retriever_doc_scores:
            domain_knowledge_brief.retriever_doc_scores = retriever_doc_scores
        pack = ImplementationContextPack(
            trace_id=active_trace_id,
            domain_id=domain_id,
            user_task=user_prompt,
            architectural_execution_plan=plan,
            doc_vs_code_conflicts_detected=conflicts,
            code_slices=hydrated_slices,
            supporting_doc_citations=supporting_doc_citations or [],
            domain_knowledge_brief=domain_knowledge_brief,
            preflight_report=final_report,
            local_tokens_consumed=local_tokens_consumed,
            pack_token_count=est_pack_tokens,
            query_facets=pack_facets,
            missing_or_unverified_aspects=pack_missing,
            completeness_ratio=pack_completeness,
            retriever_doc_scores=retriever_doc_scores,
            synthesis_mode=pack_synth_mode,
            graph_executed="graph_1_swe_grep",
            complexity_tier=complexity_tier,
            effective_token_budget=effective_budget,
            session_id=session_id,
            commit_drift_warnings=commit_drift_warnings,
            spec_drift_warnings=[],
            side_effects=g1_side_effects,
            architecture_mermaid=g1_arch_mermaid,
            stage_confidences=stage_confidences,
            stage_traces=[s1_trace, s2_trace, s3_trace, s4_pass_trace],
        )

        if on_stage_event is not None:
            total_ms = max(1, int((time.perf_counter() - dag_t0) * 1000))
            on_stage_event(
                {
                    "event_type": "stage_update",
                    "stage": 4,
                    "stage_name": "Stage 4: Pre-Flight Sufficiency Gate",
                    "status": "completed",
                    "details": _stage4_passed_details(
                        report=final_report,
                        pack_tokens=est_pack_tokens,
                        local_tokens=local_tokens_consumed,
                        total_ms=total_ms,
                    ),
                    "confidence": stage_confidences[3].model_dump(),
                    "stage_trace": s4_pass_trace.model_dump(),
                }
            )

        run_ctx["result"] = pack
