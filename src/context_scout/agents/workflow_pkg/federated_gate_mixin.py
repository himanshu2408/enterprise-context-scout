"""Federated Stage 4 Composite Pre-Flight Gate & Pack Assembly mixin."""

from __future__ import annotations

import logging
import time
from typing import TYPE_CHECKING, Any, Literal

from context_scout.agents.intent_router import QueryIntentDecision, QueryIntentMode, QueryPlan
from context_scout.agents.preflight_gate import BoundGraphRepository, PreFlightValidator
from context_scout.agents.session_compactor import ScoutSessionManager, SessionPreflightResult
from context_scout.agents.workflow_pkg.local_gemma_client import LocalGemmaClient
from context_scout.agents.workflow_pkg.models_and_parsing import CALIBRATED_RELEVANCE_FLOOR
from context_scout.agents.workflow_pkg.side_effects_and_mermaid import (
    _build_architecture_mermaid,
    _build_server_side_effects,
    _snap_python_ast_pointer_bounds,
    fetch_slice_ast_edges,
)
from context_scout.agents.workflow_pkg.stage_citations_and_budget import (
    _build_preflight_ledger,
    _should_route_graph_2,
)
from context_scout.agents.workflow_pkg.stage_traces_and_search import (
    _compute_stage_confidences,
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
    ImplementationContextPack,
    InsufficientContextDiagnostic,
    PrincipalContext,
    QueryFacetCoverage,
    StageExecutionTrace,
    VerbatimCodeSlice,
)

logger = logging.getLogger(__name__)


class FederatedGateMixin:
    """Executes Composite Pre-Flight validation, federated bounce-back, and Pack assembly."""

    if TYPE_CHECKING:
        repo: Any
        validator: PreFlightValidator
        slicer: DeterministicSlicer
        expander: ASTDependencyExpander
        local_client: LocalGemmaClient
        session_manager: ScoutSessionManager

    def _finalize_federated_pack(
        self,
        *args: Any,
        state: dict[str, Any],
    ) -> ImplementationContextPack | InsufficientContextDiagnostic:
        _ = args
        dag_t0: float = state["dag_t0"]
        user_prompt: str = state["user_prompt"]
        principal: PrincipalContext = state["principal"]
        active_principal: PrincipalContext = state["active_principal"]
        active_trace_id: str = state["active_trace_id"]
        research_domain: str = state["research_domain"]
        code_domain: str = state["code_domain"]
        selected_ids: list[str] = state["selected_ids"]
        fed_domain: str = state["fed_domain"]
        fed_bound_repo: BoundGraphRepository = state["fed_bound_repo"]
        bound_repo: BoundGraphRepository = state["bound_repo"]
        intent_decision: QueryIntentDecision = state["intent_decision"]
        hydrated_slices: list[VerbatimCodeSlice] = state["hydrated_slices"]
        citations: list[DocCitationSpan] = state["citations"]
        domain_knowledge_brief: DomainKnowledgeBrief | None = state["domain_knowledge_brief"]
        conflicts: list[Any] = state["conflicts"]
        active_chunks: list[DocChunkRecord] = state["active_chunks"]
        visible_symbols: list[ASTSymbolRecord] = state["visible_symbols"]
        files_by_path: dict[str, CodeFileRecord] = state["files_by_path"]
        code_pointers: list[CodeSlicePointer] = state["code_pointers"]
        code_prompt: str = state["code_prompt"]
        effective_fed_rrf: float | None = state["effective_fed_rrf"]
        calibrated_fed_score: float = state["calibrated_fed_score"] or 0.0
        max_bounce_backs: int = state["max_bounce_backs"]
        on_stage_event: Any = state["on_stage_event"]
        session_id: str | None = state["session_id"]
        fed_preflight_session: SessionPreflightResult = state["fed_preflight_session"]
        fed_plan: QueryPlan = state["fed_plan"]
        fed_facets: list[QueryFacetCoverage] = state["fed_facets"]
        fed_completeness: Any = state["fed_completeness"]
        fed_sufficiency: Literal["sufficient", "partial", "insufficient"] = state["fed_sufficiency"]
        fed_missing: list[str] = state["fed_missing"]
        fed_llm_verified_sufficient: bool = state["fed_llm_verified_sufficient"]
        fed_floor_failed: bool = state["fed_floor_failed"]
        grounded_fed: int = state["grounded_fed"]
        has_direct_fed_symbol: bool = state["has_direct_fed_symbol"]
        force_gpu_degraded: bool = state["force_gpu_degraded"]
        s1_fed_trace: StageExecutionTrace = state["s1_fed_trace"]
        s2_fed_trace: StageExecutionTrace = state["s2_fed_trace"]
        s3_fed_trace: StageExecutionTrace = state["s3_fed_trace"]
        graph_mode: Literal["auto", "graph_1", "graph_2"] = state["graph_mode"]
        # Stage 4: Composite Pre-Flight Gate & Hard $0 Abstention
        # ---------------------------------------------------------------------
        validation_domain = (
            research_domain
            if (intent_decision.mode == QueryIntentMode.PURE_DOCUMENTATION or not hydrated_slices)
            else code_domain
        )
        report = self.validator.validate(
            code_slices=hydrated_slices,
            user_prompt=user_prompt,
            supporting_doc_citations=citations,
            normalized_rrf_score=effective_fed_rrf,
            repo=fed_bound_repo,
            principal=active_principal,
            domain_id=validation_domain,
            doc_chunks=active_chunks,
        )

        if (
            not report.passed
            and max_bounce_backs > 0
            and intent_decision.mode != QueryIntentMode.PURE_DOCUMENTATION
        ):
            active_feedback = (
                report.bounce_back_feedback
                or "Pre-flight validation triggered $0 local self-correction pass"
            )
            logger.info(
                "Federated Pre-Flight failed, running local bounce-back: %s",
                active_feedback,
            )
            if on_stage_event is not None:
                on_stage_event(
                    {
                        "event_type": "bounce_back",
                        "stage": 3,
                        "status": "bounce_back_triggered",
                        "feedback": active_feedback,
                        "paid_tokens_spent": 0,
                        "cost_usd": 0.0,
                        "details": "$0 local bounce-back loop triggered to resolve missing symbols",
                    }
                )
            remed_ptrs = self.local_client.generate_code_pointers(
                user_prompt=code_prompt,
                domain_id=code_domain,
                repo=fed_bound_repo,
                principal=active_principal,
                bounce_back_feedback=active_feedback,
            )
            for ptr in remed_ptrs:
                if not any(
                    s.file_path == ptr.file_path and s.qualified_symbol == ptr.qualified_symbol
                    for s in hydrated_slices
                ):
                    f_rec = files_by_path.get(ptr.file_path)
                    if f_rec is not None:
                        try:
                            snapped_ptr = _snap_python_ast_pointer_bounds(ptr, f_rec)
                            hydrated_slices.append(
                                self.slicer.slice_pointer(
                                    pointer=snapped_ptr,
                                    file_record=f_rec,
                                    auto_expanded_by_ast=False,
                                )
                            )
                        except Exception as exc:
                            logger.debug(
                                "Skipping invalid bounce-back slice %s (%s): %s",
                                ptr.file_path,
                                type(exc).__name__,
                                exc,
                            )

            report = self.validator.validate(
                code_slices=hydrated_slices,
                user_prompt=user_prompt,
                supporting_doc_citations=citations,
                normalized_rrf_score=effective_fed_rrf,
                repo=fed_bound_repo,
                principal=active_principal,
                domain_id=validation_domain,
                doc_chunks=active_chunks,
            )

        fed_ledger = _build_preflight_ledger(
            report=report,
            calibrated_score=calibrated_fed_score,
            min_floor=CALIBRATED_RELEVANCE_FLOOR,
            sufficiency_verdict=fed_sufficiency,
            grounded_facets=grounded_fed,
            total_facets=len(fed_facets),
            llm_verified_sufficient=(
                fed_llm_verified_sufficient and report.citations_verified_100_pct
            ),
            code_symbol_verified=(has_direct_fed_symbol and not fed_floor_failed),
        )
        if fed_llm_verified_sufficient and not report.citations_verified_100_pct:
            fed_sufficiency = "insufficient"

        if (
            not report.passed
            or (fed_floor_failed and not fed_llm_verified_sufficient)
            or fed_sufficiency == "insufficient"
        ):
            fail_msg = (
                report.bounce_back_feedback
                if not report.passed and report.bounce_back_feedback
                else (
                    f"Federated context is insufficient ({fed_sufficiency}, "
                    f"calibrated={calibrated_fed_score:.3f}). Paid frontier tokens spent: 0."
                )
            )
            s4_fed_fail_trace = StageExecutionTrace(
                stage=4,
                stage_name="Stage 4: Pre-Flight Sufficiency Gate",
                status="failed",
                elapsed_ms=float(max(1, int((time.perf_counter() - dag_t0) * 1000))),
                summary=fail_msg,
                sufficiency_verdict=fed_sufficiency,
                grounded_facets=grounded_fed,
                total_facets=len(fed_facets),
                checks=fed_ledger,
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
                        "details": _stage4_failed_details(reason=fail_msg, total_ms=total_ms),
                        "stage_trace": s4_fed_fail_trace.model_dump(),
                    }
                )
            diag = self.validator.create_diagnostic(
                trace_id=active_trace_id,
                domain_id=(
                    fed_domain
                    if (fed_domain == "federated_all" and len(selected_ids) >= 2)
                    else validation_domain
                ),
                report=report,
                partial_candidate_files=list({s.file_path for s in hydrated_slices}),
                custom_reason=fail_msg,
            )
            diag.query_facets = fed_facets
            diag.missing_or_unverified_aspects = fed_missing
            diag.stage_traces = [s1_fed_trace, s2_fed_trace, s3_fed_trace, s4_fed_fail_trace]
            return diag

        # ---------------------------------------------------------------------
        # Composite Pack Assembly
        # ---------------------------------------------------------------------
        if domain_knowledge_brief is not None:
            stage1_plan_line = (
                f"Stage 1 (Documentation {research_domain}): Extracted "
                f"'{domain_knowledge_brief.brief_title}' with {len(citations)} citation(s)"
            )
        else:
            stage1_plan_line = (
                f"Stage 1 (Intent {intent_decision.mode.value}): "
                "Routed directly to code localization"
            )
        plan = [
            stage1_plan_line,
            (
                f"Stage 2 (Code {code_domain}): Located {len(hydrated_slices)} code slices "
                "via AST localization"
            ),
            f"Stage 3: Composite Pre-Flight Gate PASSED with RRF {report.normalized_rrf_score:.4f}",
            "Stage 4: Assembled cross-domain composite ImplementationContextPack",
        ]

        total_slice_chars = sum(len(s.verbatim_code_with_lines) for s in hydrated_slices)
        if citations:
            total_slice_chars += sum(len(c.verbatim_quote) for c in citations)
        est_tokens = max(1, int(total_slice_chars / 3.8)) + 300

        if isinstance(active_chunks, dict):
            total_doc_tokens = sum(max(1, int(len(v) / 3.8)) for v in active_chunks.values())
        elif isinstance(active_chunks, list):
            total_doc_tokens = sum(
                max(1, int(len(c.verbatim_content) / 3.8)) for c in active_chunks
            )
        else:
            total_doc_tokens = 0

        explored_file_paths = {p.file_path for p in code_pointers} | {
            s.file_path for s in hydrated_slices
        }
        explored_files = [files_by_path[p] for p in explored_file_paths if p in files_by_path]
        total_code_tokens = sum(max(1, int(len(f.raw_content) / 3.8)) for f in explored_files)
        total_tokens_explored = max(est_tokens, total_doc_tokens + total_code_tokens)

        pack_domain = (
            fed_domain
            if (
                fed_domain == "federated_all"
                and len(selected_ids) >= 2
                and (bool(citations) or bool(hydrated_slices))
            )
            else validation_domain
        )
        fed_gpu_degraded = (
            force_gpu_degraded
            or bool(self.local_client.simulate_gpu_overload)
            or (self.local_client._gpu_degraded_reason is not None)
        )
        fed_synth_mode: Literal[
            "live_qlora_json",
            "live_base_gemma4_json",
            "deterministic_extractive_fallback",
            "degraded_extractive_reranked",
            "ast_extractive",
            "hybrid_federated",
        ] = (
            "degraded_extractive_reranked"
            if fed_gpu_degraded
            else (
                "hybrid_federated"
                if (hydrated_slices and citations)
                else ("ast_extractive" if hydrated_slices else "deterministic_extractive_fallback")
            )
        )
        if fed_missing:
            plan.append(
                "Partial corpus coverage — missing/unverified aspects: " + "; ".join(fed_missing)
            )
        fed_confidences = _compute_stage_confidences(
            principal=principal,
            plan=fed_plan,
            normalized_rrf=report.normalized_rrf_score,
            completeness_ratio=fed_completeness,
            query_facets=fed_facets,
            code_slices=hydrated_slices,
            citations=citations,
            synthesis_mode=fed_synth_mode,
            preflight_report=report,
            conflicts_count=len(conflicts),
            is_abstention=False,
        )
        s4_fed_pass_trace = StageExecutionTrace(
            stage=4,
            stage_name="Stage 4: Pre-Flight Sufficiency Gate",
            status="completed",
            elapsed_ms=float(max(1, int((time.perf_counter() - dag_t0) * 1000))),
            summary=(
                f"Handoff ready across {', '.join(selected_ids)} "
                f"(calibrated={calibrated_fed_score:.3f}, facets={grounded_fed}/{len(fed_facets)})."
            ),
            sufficiency_verdict=fed_sufficiency,
            grounded_facets=grounded_fed,
            total_facets=len(fed_facets),
            checks=fed_ledger,
            final_decision="handoff_ready",
            paid_tokens_spent=0,
        )
        fed_side_effect_records: list[SideEffectRecord] = []
        fed_ast_edges: list[ASTEdgeRecord] = []
        if hydrated_slices:
            try:
                fed_side_effect_records = list(
                    bound_repo.list_visible_side_effects(active_principal, code_domain)
                )
            except Exception as exc:
                logger.debug(
                    "Skipping federated side_effects lookup (%s): %s", type(exc).__name__, exc
                )
            try:
                fed_ast_edges = fetch_slice_ast_edges(
                    bound_repo, active_principal, code_domain, hydrated_slices, visible_symbols
                )
            except Exception as exc:
                logger.debug(
                    "Skipping federated AST edges lookup (%s): %s", type(exc).__name__, exc
                )
        fed_side_effects = _build_server_side_effects(
            code_slices=hydrated_slices,
            files_by_path=files_by_path,
            side_effect_records=fed_side_effect_records,
            conflicts=conflicts,
            domain_id=pack_domain,
            brief_title=domain_knowledge_brief.brief_title if domain_knowledge_brief else None,
        )
        fed_arch_mermaid = _build_architecture_mermaid(
            code_slices=hydrated_slices,
            citations=citations,
            side_effects=fed_side_effects,
            ast_edges=fed_ast_edges,
            symbols_by_id={s.symbol_id: s for s in visible_symbols},
        )
        pack = ImplementationContextPack(
            trace_id=active_trace_id,
            domain_id=pack_domain,
            user_task=user_prompt,
            architectural_execution_plan=plan,
            doc_vs_code_conflicts_detected=conflicts,
            code_slices=hydrated_slices,
            supporting_doc_citations=citations,
            domain_knowledge_brief=domain_knowledge_brief,
            preflight_report=report,
            local_tokens_consumed=total_tokens_explored,
            pack_token_count=est_tokens,
            query_facets=fed_facets,
            missing_or_unverified_aspects=fed_missing,
            completeness_ratio=fed_completeness,
            synthesis_mode=fed_synth_mode,
            graph_executed=(
                "graph_2_deep_mapreduce"
                if _should_route_graph_2(user_prompt, graph_mode)
                else "graph_1_swe_grep"
            ),
            complexity_tier="cross_repo",
            effective_token_budget=None,
            session_id=session_id,
            commit_drift_warnings=list(fed_preflight_session.commit_drift_warnings),
            spec_drift_warnings=[],
            side_effects=fed_side_effects,
            architecture_mermaid=fed_arch_mermaid,
            stage_confidences=fed_confidences,
            stage_traces=[s1_fed_trace, s2_fed_trace, s3_fed_trace, s4_fed_pass_trace],
        )

        if session_id:
            self.session_manager.record_completed_turn(
                self.repo,
                principal,
                session_id=session_id,
                domain_id=pack_domain,
                user_prompt=user_prompt,
                result=pack,
                preflight=fed_preflight_session,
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
                        report=report,
                        pack_tokens=est_tokens,
                        local_tokens=total_tokens_explored,
                        total_ms=total_ms,
                    ),
                    "confidence": fed_confidences[3].model_dump(),
                    "stage_trace": s4_fed_pass_trace.model_dump(),
                }
            )

        return pack
