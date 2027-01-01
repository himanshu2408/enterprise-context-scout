"""FederatedScoutCoordinator: 2-stage dynamic cross-domain DAG."""

from __future__ import annotations

import logging
import re
import time
import uuid
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from context_scout.agents.domain_registry import DomainRegistry
from context_scout.agents.intent_router import (
    QueryIntentClassifier,
    QueryIntentDecision,
    QueryIntentMode,
    QueryPlan,
    SourceFilter,
    filter_doc_chunks_by_source,
)
from context_scout.agents.llm_backend import (
    AdapterRouter,
    RedisGPUQuotaManager,
)
from context_scout.agents.preflight_gate import (
    BoundGraphRepository,
    PreFlightValidator,
)
from context_scout.agents.session_compactor import ScoutSessionManager
from context_scout.agents.workflow_pkg.federated_gate_mixin import FederatedGateMixin
from context_scout.agents.workflow_pkg.federated_probing import (
    FederatedProbingMixin,
    load_registry_manifests,
)
from context_scout.agents.workflow_pkg.local_gemma_client import LocalGemmaClient
from context_scout.agents.workflow_pkg.models_and_parsing import (
    CALIBRATED_RELEVANCE_FLOOR,
    DEFAULT_LOCAL_GEMMA_MODEL,
    _hydrate_missing_files_for_paths,
    _resolve_role_domains,
)
from context_scout.agents.workflow_pkg.side_effects_and_mermaid import (
    _snap_python_ast_pointer_bounds,
)
from context_scout.agents.workflow_pkg.stage_citations_and_budget import (
    _build_preflight_ledger,
    _compute_effective_retrieval_scores,
    _extract_hybrid_doc_citations,
    _has_verified_code_slice_hit,
)
from context_scout.agents.workflow_pkg.stage_traces_and_search import (
    _build_domain_brief_from_citations,
    _compute_stage_confidences,
    _detect_pack_conflicts,
    _evaluate_query_plan_coverage,
    _SourceFilteredGraphRepo,
    _stage1_details,
    _stage2_details,
    _stage3_details,
    _stage4_failed_details,
)
from context_scout.ast_engine.dependency_expander import ASTDependencyExpander
from context_scout.ast_engine.deterministic_slicer import DeterministicSlicer
from context_scout.db.repositories import (
    ASTSymbolRecord,
    CalibratedRankedSearchHit,
    CodeFileRecord,
    DocChunkRecord,
)
from context_scout.retrieval.reranker import (
    RerankerProviderSPI,
    get_reranker_provider,
)
from context_scout.schemas.contracts import (
    CodeSlicePointer,
    DocCitationSpan,
    DomainKnowledgeBrief,
    DomainProbeTrace,
    ImplementationContextPack,
    InsufficientContextDiagnostic,
    ModificationIntent,
    PrincipalContext,
    RetrievalHitTrace,
    StageExecutionTrace,
    VerbatimCodeSlice,
)
from context_scout.security.guardrails import (
    GuardrailProviderSPI,
    ShieldGemmaGuardrail,
    get_guardrail_provider,
)
from context_scout.security.rbac import (
    DomainAuthorizationGate,
)
from context_scout.telemetry import ScoutTelemetryTracer

logger = logging.getLogger(__name__)


class FederatedScoutCoordinator(FederatedProbingMixin, FederatedGateMixin):
    """2-Stage Cross-Domain Federated Scout DAG (ARC-01).

    Stage 1: Research domain runs over document chunks to extract and validate a
             structured research brief and domain rules.
    Stage 2: Passes validated research context to the paired code domain over AST
             tables (code_files, ast_symbols, ast_edges) to locate implementation
             target files and 1-hop AST dependencies.
    Composite Merge: Merges both stages' outputs into a composite ImplementationContextPack
                     and verifies the unified pack against PreFlightValidator.
    """

    def __init__(
        self,
        registry: DomainRegistry,
        repo: Any = None,
        local_client: LocalGemmaClient | None = None,
        validator: PreFlightValidator | None = None,
        slicer: DeterministicSlicer | None = None,
        expander: ASTDependencyExpander | None = None,
        guardrail: GuardrailProviderSPI | ShieldGemmaGuardrail | None = None,
        auth_gate: DomainAuthorizationGate | None = None,
        code_domain_id: str | None = None,
        research_domain_id: str | None = None,
        federated_domain_id: str | None = None,
        reranker: RerankerProviderSPI | None = None,
        adapter_router: AdapterRouter | None = None,
        gpu_quota_manager: RedisGPUQuotaManager | None = None,
        session_manager: ScoutSessionManager | None = None,
        per_domain_probe_timeout_seconds: float = 5.0,
    ) -> None:
        default_code, default_research, default_federated = _resolve_role_domains()
        self.code_domain_id = code_domain_id or default_code
        self.research_domain_id = research_domain_id or default_research
        self.federated_domain_id = federated_domain_id or default_federated
        self.registry = registry
        self.repo = repo
        self.per_domain_probe_timeout_seconds = max(0.05, float(per_domain_probe_timeout_seconds))
        self.slicer = slicer or DeterministicSlicer()
        self.expander = expander or ASTDependencyExpander(
            max_direct_callers=8,
            max_expansion_token_budget=10_000,
        )
        self.validator = validator or PreFlightValidator(
            repo=self.repo,
            slicer=self.slicer,
            expander=self.expander,
        )
        self.local_client = local_client or LocalGemmaClient(
            adapter_pool=self.registry.adapter_pool
        )
        self.guardrail = guardrail or get_guardrail_provider()
        self.auth_gate = auth_gate or DomainAuthorizationGate(self.registry)
        self.reranker: RerankerProviderSPI = reranker or get_reranker_provider()
        resolved_pool = self.local_client.adapter_pool or self.registry.adapter_pool
        self.adapter_router: AdapterRouter = (
            adapter_router
            or getattr(self.local_client, "adapter_router", None)
            or AdapterRouter(adapter_pool=resolved_pool)
        )
        self.gpu_quota_manager: RedisGPUQuotaManager = (
            gpu_quota_manager
            or getattr(self.local_client, "gpu_quota_manager", None)
            or RedisGPUQuotaManager()
        )
        if getattr(self.local_client, "adapter_router", None) is None:
            self.local_client.adapter_router = self.adapter_router
        if getattr(self.local_client, "gpu_quota_manager", None) is None:
            self.local_client.gpu_quota_manager = self.gpu_quota_manager
        self.session_manager: ScoutSessionManager = session_manager or ScoutSessionManager()

    def run(
        self,
        user_prompt: str,
        principal: PrincipalContext,
        trace_id: str | None = None,
        normalized_rrf_score: float | None = None,
        doc_chunks: dict[str, str] | list[DocChunkRecord] | None = None,
        max_bounce_backs: int = 1,
        on_stage_event: Callable[[dict[str, Any]], None] | None = None,
        source_filter: SourceFilter = "all",
        session_id: str | None = None,
        branch_id: str | None = None,
        graph_mode: Literal["auto", "graph_1", "graph_2"] = "auto",
        _force_gpu_degraded: bool = False,
    ) -> ImplementationContextPack | InsufficientContextDiagnostic:
        """Executes the multi-domain federated DAG with OpenTelemetry instrumentation."""
        active_trace_id = trace_id or f"fed_trace_{uuid.uuid4().hex[:12]}"
        tracer = ScoutTelemetryTracer.get_instance()
        from context_scout.telemetry.otel import resolve_otel_model_and_provider

        fed_model_id, fed_provider = resolve_otel_model_and_provider()
        with tracer.trace_workflow(
            span_name="scout.federated_workflow",
            domain_id=self.federated_domain_id,
            trace_id=active_trace_id,
            model_id=fed_model_id,
            system=fed_provider,
        ) as fed_span:
            result = self._run_federated_dag(
                user_prompt=user_prompt,
                principal=principal,
                active_trace_id=active_trace_id,
                normalized_rrf_score=normalized_rrf_score,
                doc_chunks=doc_chunks,
                max_bounce_backs=max_bounce_backs,
                on_stage_event=on_stage_event,
                source_filter=source_filter,
                session_id=session_id,
                branch_id=branch_id,
                graph_mode=graph_mode,
                force_gpu_degraded=_force_gpu_degraded,
            )
            fed_span.record_pack(result)
            return result

    def _run_federated_dag(
        self,
        user_prompt: str,
        principal: PrincipalContext,
        active_trace_id: str,
        normalized_rrf_score: float | None,
        doc_chunks: dict[str, str] | list[DocChunkRecord] | None,
        max_bounce_backs: int,
        on_stage_event: Callable[[dict[str, Any]], None] | None = None,
        source_filter: SourceFilter = "all",
        session_id: str | None = None,
        branch_id: str | None = None,
        graph_mode: Literal["auto", "graph_1", "graph_2"] = "auto",
        force_gpu_degraded: bool = False,
    ) -> ImplementationContextPack | InsufficientContextDiagnostic:
        """Executes true dynamic multi-domain federated routing & synthesis."""

        prep = self._prepare_federated_routing(
            user_prompt=user_prompt,
            principal=principal,
            active_trace_id=active_trace_id,
            normalized_rrf_score=normalized_rrf_score,
            doc_chunks=doc_chunks,
            max_bounce_backs=max_bounce_backs,
            on_stage_event=on_stage_event,
            source_filter=source_filter,
            session_id=session_id,
            branch_id=branch_id,
            graph_mode=graph_mode,
            force_gpu_degraded=force_gpu_degraded,
        )
        if not isinstance(prep, dict):
            return prep
        dag_t0: float = prep["dag_t0"]
        fed_domain: str = prep["fed_domain"]
        fed_bound_repo: BoundGraphRepository = prep["fed_bound_repo"]
        query_plan: QueryPlan = prep["query_plan"]
        s1_t0: float = prep["s1_t0"]
        s1_ms: int = prep["s1_ms"]
        s2_t0: float = prep["s2_t0"]
        s2_ms: int = prep["s2_ms"]
        probe_traces: list[DomainProbeTrace] = prep["probe_traces"]
        domain_results: dict[str, dict[str, Any]] = prep["domain_results"]
        selected_ids: list[str] = prep["selected_ids"]
        doc_candidates: list[str] = prep["doc_candidates"]
        code_candidates: list[str] = prep["code_candidates"]
        top_is_code: bool = prep["top_is_code"]
        research_domain: str = prep["research_domain"]
        code_domain: str = prep["code_domain"]
        active_principal: PrincipalContext = prep["active_principal"]
        doc_records_multi: list[DocChunkRecord] = prep["doc_records_multi"]
        multi_hits: list[CalibratedRankedSearchHit] = prep["multi_hits"]
        code_files_multi: list[CodeFileRecord] = list(prep.get("code_files_multi") or [])

        # ---------------------------------------------------------------------
        # Stage 1: Research / Documentation Domain Extraction
        # ---------------------------------------------------------------------
        s1_t0 = time.perf_counter()
        visible_files = (
            code_files_multi
            if code_files_multi
            else (
                fed_bound_repo.list_visible_code_files(active_principal, code_domain)
                if (code_candidates or doc_chunks is not None)
                else []
            )
        )
        fed_preflight_session = self.session_manager.preflight_session(
            self.repo,
            active_principal,
            session_id=session_id,
            domain_id=code_domain if visible_files else research_domain,
            user_prompt=user_prompt,
            visible_files=visible_files,
        )
        raw_active_chunks = (
            doc_chunks
            if doc_chunks is not None
            else (
                doc_records_multi
                or fed_bound_repo.search_visible_doc_chunks(
                    active_principal, research_domain, user_prompt, limit=20
                )
            )
        )
        active_chunks = filter_doc_chunks_by_source(raw_active_chunks, source_filter)
        doc_bound_repo: BoundGraphRepository | _SourceFilteredGraphRepo = (
            _SourceFilteredGraphRepo(fed_bound_repo, source_filter)
            if source_filter != "all"
            else fed_bound_repo
        )
        stale_excluded_s1 = (
            sum(1 for c in active_chunks if bool(getattr(c, "is_stale", False)))
            if isinstance(active_chunks, list)
            else 0
        )
        visible_chunks_s1 = (
            len(active_chunks) - stale_excluded_s1
            if isinstance(active_chunks, list)
            else len(active_chunks)
        )
        intent_decision = QueryIntentClassifier.classify(
            user_prompt,
            source_filter=source_filter,
            has_visible_code=bool(visible_files),
            has_visible_docs=bool(active_chunks),
        )
        if (
            source_filter == "all"
            and intent_decision.mode == QueryIntentMode.PURE_CODE
            and doc_candidates
            and bool(active_chunks)
            and not re.search(
                r"\b[A-Za-z0-9_./-]+\.(?:py|ts|tsx|js|jsx|sql|go|rs|java)\b",
                user_prompt,
            )
            and (
                not top_is_code
                or any(
                    d != code_domain and float(domain_results[d]["max_calibrated_score"]) >= 0.45
                    for d in doc_candidates
                )
            )
        ):
            intent_decision = QueryIntentDecision(
                mode=QueryIntentMode.HYBRID_CODE_AND_DOCS,
                source_filter=source_filter,
                needs_code=True,
                needs_docs=True,
                reason=(
                    "Multi-domain probe selected above-floor doc and code domains; "
                    "retaining hybrid synthesis."
                ),
            )

        domain_knowledge_brief: DomainKnowledgeBrief | None = None
        citations: list[DocCitationSpan] = []
        res_manifest = load_registry_manifests(self.registry, active_principal).get(research_domain)

        if intent_decision.mode == QueryIntentMode.PURE_CODE:
            s1_ms = max(1, int((time.perf_counter() - s1_t0) * 1000))
        else:
            cross_domain_chunks = (
                list(active_chunks) if (isinstance(active_chunks, list) and active_chunks) else None
            )
            domain_knowledge_brief = self.local_client.generate_domain_knowledge_brief(
                user_prompt=user_prompt,
                domain_id=research_domain,
                repo=doc_bound_repo,
                principal=active_principal,
                pre_retrieved_chunks=cross_domain_chunks,
            )
            if domain_knowledge_brief is not None and domain_knowledge_brief.verified_citations:
                citations = list(domain_knowledge_brief.verified_citations)
            if not citations and isinstance(active_chunks, list) and active_chunks:
                fallback_min_hits = (
                    1 if intent_decision.mode == QueryIntentMode.PURE_DOCUMENTATION else None
                )
                citations = _extract_hybrid_doc_citations(
                    user_prompt=user_prompt,
                    doc_chunks=active_chunks,
                    slicer=self.slicer,
                    validator=self.validator,
                    min_hits_override=fallback_min_hits,
                )
                if citations:
                    chunks_by_id = {str(c.chunk_id): c for c in active_chunks}
                    domain_knowledge_brief = _build_domain_brief_from_citations(
                        user_prompt=user_prompt,
                        domain_id=research_domain,
                        citations=citations,
                        chunks_by_id=chunks_by_id,
                    )
            s1_ms = max(1, int((time.perf_counter() - s1_t0) * 1000))

            if not citations:
                no_brief_reason = "Research brief synthesis returned no verified citations"
                s1_no_brief_trace = StageExecutionTrace(
                    stage=1,
                    stage_name="Stage 1: Auth, Guardrail & Query Plan",
                    status="completed",
                    elapsed_ms=float(s1_ms),
                    summary=(
                        f"Guardrail passed; query_type={query_plan.query_type}; "
                        f"target_domains={', '.join(selected_ids)}."
                    ),
                    principal_id=active_principal.user_id,
                    principal_scopes=list(active_principal.allowed_scopes),
                    guardrail_verdict="passed",
                    query_type=query_plan.query_type,
                    core_subject=query_plan.core_subject,
                    required_facets=[f.facet_query for f in query_plan.facets],
                    target_domains=selected_ids,
                )
                if on_stage_event is not None:
                    on_stage_event(
                        {
                            "event_type": "stage_update",
                            "stage": 1,
                            "stage_name": "Stage 1: Auth, Guardrail & Query Plan",
                            "status": "completed",
                            "details": _stage1_details(
                                domains=selected_ids,
                                principal=active_principal,
                                visible_files_count=len(visible_files),
                                visible_chunks_count=visible_chunks_s1,
                                stale_excluded_count=stale_excluded_s1,
                                elapsed_ms=s1_ms,
                            ),
                            "stage_trace": s1_no_brief_trace.model_dump(),
                            "timestamp": datetime.now(UTC).isoformat(),
                        }
                    )
                s2_no_brief_trace = StageExecutionTrace(
                    stage=2,
                    stage_name="Stage 2: Multi-Domain Hybrid Retrieval & AST Closure",
                    status="completed",
                    elapsed_ms=1.0,
                    summary=f"Probed {', '.join(selected_ids)}; 0 grounded citations.",
                    target_domains=selected_ids,
                    domain_probes=probe_traces,
                )
                s3_no_brief_trace = StageExecutionTrace(
                    stage=3,
                    stage_name="Stage 3: Local Gemma-4 Synthesis & Facet Grounding",
                    status="completed",
                    elapsed_ms=1.0,
                    summary=no_brief_reason,
                    chunks_fed=0,
                    sufficiency_verdict="insufficient",
                    grounded_facets=0,
                    total_facets=len(query_plan.facets),
                )
                s4_no_brief_trace = StageExecutionTrace(
                    stage=4,
                    stage_name="Stage 4: Pre-Flight Sufficiency Gate",
                    status="failed",
                    elapsed_ms=float(max(1, int((time.perf_counter() - dag_t0) * 1000))),
                    summary=f"{no_brief_reason}. Paid frontier tokens spent: 0.",
                    sufficiency_verdict="insufficient",
                    grounded_facets=0,
                    total_facets=len(query_plan.facets),
                    checks=_build_preflight_ledger(
                        report=None,
                        calibrated_score=max(
                            (p.max_calibrated_score for p in probe_traces), default=0.0
                        ),
                        min_floor=CALIBRATED_RELEVANCE_FLOOR,
                        sufficiency_verdict="insufficient",
                        grounded_facets=0,
                        total_facets=len(query_plan.facets),
                    ),
                    final_decision="abstain_zero_paid",
                    paid_tokens_spent=0,
                )
                if on_stage_event is not None:
                    on_stage_event(
                        {
                            "event_type": "stage_update",
                            "stage": 4,
                            "stage_name": "Stage 4: Pre-Flight Sufficiency Gate",
                            "status": "failed",
                            "details": _stage4_failed_details(
                                reason=no_brief_reason,
                                total_ms=max(1, int((time.perf_counter() - dag_t0) * 1000)),
                            ),
                            "stage_trace": s4_no_brief_trace.model_dump(),
                            "timestamp": datetime.now(UTC).isoformat(),
                        }
                    )
                no_brief_confs = _compute_stage_confidences(
                    principal=principal,
                    plan=query_plan,
                    normalized_rrf=max((p.max_calibrated_score for p in probe_traces), default=0.0),
                    completeness_ratio=0.0,
                    query_facets=[],
                    code_slices=[],
                    citations=[],
                    synthesis_mode="deterministic_extractive_fallback",
                    preflight_report=None,
                    is_abstention=True,
                )
                no_brief_diag = InsufficientContextDiagnostic(
                    trace_id=active_trace_id,
                    domain_id=(
                        fed_domain
                        if (fed_domain == "federated_all" and len(selected_ids) >= 2)
                        else research_domain
                    ),
                    reason=no_brief_reason,
                    missing_symbols=[],
                    partial_candidate_files=[],
                    paid_tokens_spent=0,
                    missing_or_unverified_aspects=[f.facet_query for f in query_plan.facets],
                    stage_confidences=no_brief_confs,
                    stage_traces=[
                        s1_no_brief_trace,
                        s2_no_brief_trace,
                        s3_no_brief_trace,
                        s4_no_brief_trace,
                    ],
                )
                if session_id:
                    self.session_manager.record_completed_turn(
                        self.repo,
                        principal,
                        session_id=session_id,
                        domain_id=no_brief_diag.domain_id,
                        user_prompt=user_prompt,
                        result=no_brief_diag,
                        preflight=fed_preflight_session,
                    )
                return no_brief_diag

        s1_fed_trace = StageExecutionTrace(
            stage=1,
            stage_name="Stage 1: Auth, Guardrail & Query Plan",
            status="completed",
            elapsed_ms=float(s1_ms),
            summary=(
                f"Guardrail passed; query_type={query_plan.query_type}; "
                f"target_domains={', '.join(selected_ids)}."
            ),
            principal_id=active_principal.user_id,
            principal_scopes=list(active_principal.allowed_scopes),
            guardrail_verdict="passed",
            query_type=query_plan.query_type,
            core_subject=query_plan.core_subject,
            required_facets=[f.facet_query for f in query_plan.facets],
            target_domains=selected_ids,
        )
        if on_stage_event is not None:
            on_stage_event(
                {
                    "event_type": "stage_update",
                    "stage": 1,
                    "stage_name": "Stage 1: Auth, Guardrail & Query Plan",
                    "status": "completed",
                    "details": _stage1_details(
                        domains=selected_ids,
                        principal=active_principal,
                        visible_files_count=len(visible_files),
                        visible_chunks_count=visible_chunks_s1,
                        stale_excluded_count=stale_excluded_s1,
                        elapsed_ms=s1_ms,
                    ),
                    "stage_trace": s1_fed_trace.model_dump(),
                    "timestamp": datetime.now(UTC).isoformat(),
                }
            )

        # ---------------------------------------------------------------------
        # Stage 2: Code Domain Implementation Localization
        # ---------------------------------------------------------------------
        s2_t0 = time.perf_counter()

        if domain_knowledge_brief is not None:
            code_prompt = f"{user_prompt}\nBrief Title: {domain_knowledge_brief.brief_title}"
        else:
            code_prompt = user_prompt

        code_pointers: list[Any] = []
        if intent_decision.mode == QueryIntentMode.PURE_DOCUMENTATION:
            code_pointers = []
        elif len(code_candidates) >= 2:
            # Pool code pointer candidates across ALL authorized code domains in a single pass.
            seen_ptr_keys: set[tuple[str, str]] = set()
            for cdom in code_candidates[:3]:
                cdom_principal = domain_results.get(cdom, {}).get("principal") or active_principal
                cdom_ptrs = self.local_client._deterministic_code_pointers_fallback(
                    user_prompt=code_prompt,
                    domain_id=cdom,
                    repo=fed_bound_repo,
                    principal=cdom_principal,
                    bounce_back_feedback=None,
                )
                for p in cdom_ptrs:
                    pk = (p.file_path, p.qualified_symbol)
                    if pk not in seen_ptr_keys:
                        seen_ptr_keys.add(pk)
                        code_pointers.append(p)
            if not code_pointers:
                code_pointers = self.local_client.generate_code_pointers(
                    user_prompt=code_prompt,
                    domain_id=code_domain,
                    repo=fed_bound_repo,
                    principal=active_principal,
                    bounce_back_feedback=None,
                )
        else:
            code_pointers = self.local_client.generate_code_pointers(
                user_prompt=code_prompt,
                domain_id=code_domain,
                repo=fed_bound_repo,
                principal=active_principal,
                bounce_back_feedback=None,
            )
        s2_ms = max(1, int((time.perf_counter() - s2_t0) * 1000))
        s2_fed_trace = StageExecutionTrace(
            stage=2,
            stage_name="Stage 2: Multi-Domain Hybrid Retrieval & AST Closure",
            status="completed",
            elapsed_ms=float(s2_ms),
            summary=(
                f"Cross-domain retrieval across {', '.join(selected_ids)}: "
                f"{len(code_pointers)} code pointer(s), {len(citations)} citation(s)."
            ),
            target_domains=selected_ids,
            domain_probes=probe_traces,
        )

        if on_stage_event is not None:
            on_stage_event(
                {
                    "event_type": "stage_update",
                    "stage": 2,
                    "stage_name": "Stage 2: Multi-Domain Hybrid Retrieval & AST Closure",
                    "status": "completed",
                    "details": _stage2_details(
                        model_label="gemma-4-26B-A4B-it",
                        adapter_id=code_domain,
                        pointers_count=len(code_pointers),
                        citations_count=len(citations),
                        elapsed_ms=s2_ms,
                    ),
                    "stage_trace": s2_fed_trace.model_dump(),
                    "timestamp": datetime.now(UTC).isoformat(),
                }
            )

        s3_t0 = time.perf_counter()
        bound_repo = fed_bound_repo
        files_by_path: dict[str, CodeFileRecord] = {f.file_path: f for f in visible_files}

        hydrated_slices: list[VerbatimCodeSlice] = []
        for ptr in code_pointers:
            f_rec = files_by_path.get(ptr.file_path)
            if f_rec is not None:
                try:
                    snapped_ptr = _snap_python_ast_pointer_bounds(ptr, f_rec)
                    slice_item = self.slicer.slice_pointer(
                        pointer=snapped_ptr,
                        file_record=f_rec,
                        auto_expanded_by_ast=False,
                    )
                    hydrated_slices.append(slice_item)
                except Exception as exc:
                    logger.warning(
                        "Failed slicing federated pointer %s (%s): %s",
                        ptr.file_path,
                        type(exc).__name__,
                        exc,
                    )
            else:
                logger.warning(
                    "Skipping unhydratable federated code pointer %s (%s): file not visible.",
                    ptr.qualified_symbol,
                    ptr.file_path,
                )

        visible_symbols: list[ASTSymbolRecord] = []
        seen_sym_ids: set[Any] = set()
        for cdom in code_candidates[:3] if code_candidates else [code_domain]:
            cdom_principal = domain_results.get(cdom, {}).get("principal") or active_principal
            for sym in bound_repo.list_visible_ast_symbols(cdom_principal, cdom):
                if sym.symbol_id not in seen_sym_ids:
                    seen_sym_ids.add(sym.symbol_id)
                    visible_symbols.append(sym)
        for s in list(hydrated_slices):
            if s.modification_intent == ModificationIntent.MODIFY_TARGET:
                sym_rec = next(
                    (sym for sym in visible_symbols if sym.qualified_name == s.qualified_symbol),
                    None,
                )
                if sym_rec is not None:
                    exp_res = self.expander.expand_1hop(
                        focus_symbol=sym_rec,
                        repo=bound_repo,
                        principal=active_principal,
                        domain_id=code_domain,
                    )
                    exp_ptrs_fed = (
                        exp_res.imported_type_slices
                        + exp_res.caller_slices
                        + exp_res.test_fixture_slices
                    )
                    _hydrate_missing_files_for_paths(
                        bound_repo,
                        active_principal,
                        code_domain,
                        [p.file_path for p in exp_ptrs_fed],
                        files_by_path,
                    )
                    for auto_ptr in exp_ptrs_fed:
                        if not any(
                            ex.file_path == auto_ptr.file_path
                            and ex.qualified_symbol == auto_ptr.qualified_symbol
                            for ex in hydrated_slices
                        ):
                            f_rec = files_by_path.get(auto_ptr.file_path)
                            if f_rec is not None:
                                try:
                                    snapped_auto = _snap_python_ast_pointer_bounds(auto_ptr, f_rec)
                                    hydrated_slices.append(
                                        self.slicer.slice_pointer(
                                            pointer=snapped_auto,
                                            file_record=f_rec,
                                            auto_expanded_by_ast=True,
                                        )
                                    )
                                except Exception as exc:
                                    logger.debug(
                                        "Skipping invalid 1-hop slice %s (%s): %s",
                                        auto_ptr.file_path,
                                        type(exc).__name__,
                                        exc,
                                    )

        if intent_decision.mode == QueryIntentMode.PURE_DOCUMENTATION:
            hydrated_slices = []

        conflicts: list[str] = []

        fed_chunk_records: list[DocChunkRecord] = (
            list(active_chunks)
            if isinstance(active_chunks, list)
            else (
                doc_bound_repo.search_visible_doc_chunks(
                    active_principal, research_domain, user_prompt, limit=20
                )
                + doc_bound_repo.search_visible_doc_chunks(
                    active_principal, code_domain, user_prompt, limit=20
                )
            )
        )
        conflicts = _detect_pack_conflicts(
            hydrated_slices,
            fed_chunk_records,
            initial_conflicts=conflicts,
        )

        fed_plan = query_plan
        fed_facets, fed_missing, fed_completeness = _evaluate_query_plan_coverage(
            fed_plan,
            doc_chunks=[*citations, *fed_chunk_records],
            code_slices=hydrated_slices,
            domain_id=research_domain if not hydrated_slices else code_domain,
        )
        effective_fed_rrf, calibrated_fed_score = _compute_effective_retrieval_scores(
            explicit_score=normalized_rrf_score,
            retrieval_hits=multi_hits,
            hydrated_slices=hydrated_slices,
            citations=citations,
            completeness_ratio=fed_completeness,
        )

        s3_ms = max(1, int((time.perf_counter() - s3_t0) * 1000))
        fed_sufficiency: Literal["sufficient", "partial", "insufficient"] = (
            domain_knowledge_brief.sufficiency_verdict
            if domain_knowledge_brief is not None
            else ("sufficient" if (hydrated_slices or citations) else "insufficient")
        )
        grounded_fed = sum(1 for f in fed_facets if f.status == "grounded")
        partial_fed = sum(1 for f in fed_facets if f.status == "partial")
        if (
            domain_knowledge_brief is not None
            and domain_knowledge_brief.sufficiency_verdict == "insufficient"
            and domain_knowledge_brief.synthesis_mode == "deterministic_extractive_fallback"
            and domain_knowledge_brief.verified_citations
            and hydrated_slices
            and grounded_fed >= 1
        ):
            reconciled_verdict: Literal["sufficient", "partial", "insufficient"] = (
                "sufficient" if (not fed_missing and partial_fed == 0) else "partial"
            )
            domain_knowledge_brief.sufficiency_verdict = reconciled_verdict
            domain_knowledge_brief.missing_aspects = list(fed_missing)
            fed_sufficiency = reconciled_verdict
        has_direct_fed_symbol = _has_verified_code_slice_hit(
            user_prompt,
            hydrated_slices,
            partial_facet_count=partial_fed,
        )
        fed_floor_failed = (
            normalized_rrf_score is None
            and bool(multi_hits)
            and calibrated_fed_score < CALIBRATED_RELEVANCE_FLOOR
            and not hydrated_slices
        )
        fed_brief_mode = (
            domain_knowledge_brief.synthesis_mode
            if domain_knowledge_brief is not None
            else "deterministic_extractive_fallback"
        )
        fed_live_modes = ("live_base_gemma4_json", "live_qlora_json", "live_mlx_json")
        fed_raw_verdict = (
            domain_knowledge_brief.sufficiency_verdict
            if domain_knowledge_brief is not None
            else "insufficient"
        )
        fed_chunks_by_id = {str(c.chunk_id): c for c in fed_chunk_records}
        fed_cits_verified = bool(citations) and all(
            str(c.chunk_id) in fed_chunks_by_id
            and self.slicer.verify_doc_citation(
                citation=c,
                chunk_content=fed_chunks_by_id[str(c.chunk_id)].verbatim_content,
            ).is_valid
            for c in citations
        )
        fed_llm_verified_sufficient = (
            fed_brief_mode in fed_live_modes
            and fed_raw_verdict in ("sufficient", "partial")
            and fed_cits_verified
        )
        if (
            fed_facets
            and grounded_fed == 0
            and not has_direct_fed_symbol
            and not fed_llm_verified_sufficient
        ):
            fed_sufficiency = "insufficient"

        fed_chunks_fed = (
            max(
                len(citations),
                min(6, len(active_chunks or [])),
                int(getattr(self.local_client, "_last_chunks_fed", 0)),
            )
            if (citations or domain_knowledge_brief is not None)
            else 0
        )
        s3_fed_trace = StageExecutionTrace(
            stage=3,
            stage_name="Stage 3: Local Gemma-4 Synthesis & Facet Grounding",
            status="completed",
            elapsed_ms=float(s3_ms),
            summary=f"Sufficiency={fed_sufficiency}, grounded={grounded_fed}/{len(fed_facets)}.",
            ast_one_hop_count=sum(1 for s in hydrated_slices if s.auto_expanded_by_ast),
            model_id=res_manifest.base_model_id if res_manifest else DEFAULT_LOCAL_GEMMA_MODEL,
            adapter_mode=(
                "qlora_adapter" if (res_manifest and res_manifest.lora_enabled) else "base_gemma4"
            ),
            chunks_fed=fed_chunks_fed,
            sufficiency_verdict=fed_sufficiency,
            grounded_facets=grounded_fed,
            total_facets=len(fed_facets),
        )
        if on_stage_event is not None:
            on_stage_event(
                {
                    "event_type": "stage_update",
                    "stage": 3,
                    "stage_name": "Stage 3: Local Gemma-4 Synthesis & Facet Grounding",
                    "status": "completed",
                    "details": _stage3_details(
                        slices=hydrated_slices,
                        citations_count=len(citations),
                        conflicts_count=len(conflicts),
                        elapsed_ms=s3_ms,
                        budget_tokens=self.expander.max_expansion_token_budget,
                    ),
                    "stage_trace": s3_fed_trace.model_dump(),
                    "timestamp": datetime.now(UTC).isoformat(),
                }
            )

        # ---------------------------------------------------------------------
        return self._finalize_federated_pack(
            state={
                "dag_t0": dag_t0,
                "user_prompt": user_prompt,
                "principal": principal,
                "active_principal": active_principal,
                "active_trace_id": active_trace_id,
                "research_domain": research_domain,
                "code_domain": code_domain,
                "selected_ids": selected_ids,
                "fed_domain": fed_domain,
                "fed_bound_repo": fed_bound_repo,
                "bound_repo": bound_repo,
                "intent_decision": intent_decision,
                "hydrated_slices": hydrated_slices,
                "citations": citations,
                "domain_knowledge_brief": domain_knowledge_brief,
                "conflicts": conflicts,
                "active_chunks": active_chunks,
                "visible_symbols": visible_symbols,
                "files_by_path": files_by_path,
                "code_pointers": code_pointers,
                "code_prompt": code_prompt,
                "effective_fed_rrf": effective_fed_rrf,
                "calibrated_fed_score": calibrated_fed_score,
                "max_bounce_backs": max_bounce_backs,
                "on_stage_event": on_stage_event,
                "session_id": session_id,
                "fed_preflight_session": fed_preflight_session,
                "fed_plan": fed_plan,
                "fed_facets": fed_facets,
                "fed_completeness": fed_completeness,
                "fed_sufficiency": fed_sufficiency,
                "fed_missing": fed_missing,
                "fed_llm_verified_sufficient": fed_llm_verified_sufficient,
                "fed_floor_failed": fed_floor_failed,
                "grounded_fed": grounded_fed,
                "has_direct_fed_symbol": has_direct_fed_symbol,
                "force_gpu_degraded": force_gpu_degraded,
                "s1_fed_trace": s1_fed_trace,
                "s2_fed_trace": s2_fed_trace,
                "s3_fed_trace": s3_fed_trace,
                "graph_mode": graph_mode,
            }
        )


def retrieve_code_candidates(
    *,
    bound_repo: BoundGraphRepository,
    principal: PrincipalContext,
    domain_id: str,
    query: str,
    registry: Any | None,
) -> tuple[float, dict[str, dict[str, Any]], list[DomainProbeTrace]]:
    """Retrieves AST/code evidence across target domain or all authorized domains (0 LLM calls)."""
    cand_domains = (
        sorted(load_registry_manifests(registry, principal).keys())
        if (domain_id == "federated_all" and registry is not None)
        else [domain_id]
    )
    code_by_dom: dict[str, dict[str, Any]] = {}
    probe_traces: list[DomainProbeTrace] = []
    q_low = query.lower()

    for dom in cand_domains:
        try:
            visible_files = bound_repo.list_visible_code_files(principal, dom)
        except Exception as exc:
            logger.debug("Visible code files probe skipped for '%s': %s", dom, exc)
            continue
        if not visible_files:
            continue
        try:
            sym_records, sym_hits = bound_repo.search_visible_ast_symbols_calibrated(
                principal=principal, domain_id=dom, query_text=query, limit=16
            )
        except Exception as exc:
            logger.debug("AST symbol probe skipped for '%s': %s", dom, exc)
            sym_records, sym_hits = [], []

        max_sym = max((float(h.calibrated_score) for h in sym_hits), default=0.0)
        explicit_file = any(
            (f.file_path.lower() in q_low or Path(f.file_path).name.lower() in q_low)
            for f in visible_files
        )
        dom_score = max(max_sym, 0.85 if explicit_file else 0.0)
        code_by_dom[dom] = {
            "score": dom_score,
            "visible_files": visible_files,
            "sym_records": sym_records,
            "sym_hits": sym_hits,
        }
        probe_traces.append(
            DomainProbeTrace(
                domain_id=dom,
                display_name=dom,
                authorized=bool(principal.allowed_scopes),
                probed_hits=len(sym_hits),
                accepted_hits=sum(
                    1 for h in sym_hits if h.calibrated_score >= CALIBRATED_RELEVANCE_FLOOR
                ),
                rejected_hits=sum(
                    1 for h in sym_hits if h.calibrated_score < CALIBRATED_RELEVANCE_FLOOR
                ),
                max_calibrated_score=round(dom_score, 4),
                selected=dom_score >= CALIBRATED_RELEVANCE_FLOOR,
                selection_reason=f"AST probe score={dom_score:.3f} ({len(visible_files)} files)",
                top_hits=[
                    RetrievalHitTrace(
                        item_id=str(h.item_id),
                        domain_id=dom,
                        title=h.qualified_name_or_title,
                        modality="code",
                        cosine_similarity=round(h.cosine_similarity, 4),
                        bm25_score=round(h.bm25_score, 4),
                        trigram_score=round(h.trigram_score, 4),
                        calibrated_score=round(h.calibrated_score, 4),
                        accepted=h.calibrated_score >= CALIBRATED_RELEVANCE_FLOOR,
                    )
                    for h in sym_hits[:5]
                ],
            )
        )
    best = max((float(v["score"]) for v in code_by_dom.values()), default=0.0)
    return best, code_by_dom, probe_traces


def hydrate_code_slices_from_candidates(
    *,
    bound_repo: BoundGraphRepository,
    principal: PrincipalContext,
    query: str,
    local_client: Any,
    code_by_dom: dict[str, dict[str, Any]],
) -> tuple[list[VerbatimCodeSlice], dict[str, CodeFileRecord], list[ASTSymbolRecord], str]:
    """Hydrates verified VerbatimCodeSlice blocks with 1-hop AST dependency expansion."""
    slicer = DeterministicSlicer()
    expander = ASTDependencyExpander(max_direct_callers=8, max_expansion_token_budget=10_000)
    passing_doms = sorted(
        (d for d, i in code_by_dom.items() if float(i["score"]) >= CALIBRATED_RELEVANCE_FLOOR),
        key=lambda d: float(code_by_dom[d]["score"]),
        reverse=True,
    )
    if not passing_doms:
        return [], {}, [], "default"

    hydrated: list[VerbatimCodeSlice] = []
    files_by_path: dict[str, CodeFileRecord] = {}
    all_symbols: list[ASTSymbolRecord] = []

    def _try_append(ptr: CodeSlicePointer, *, auto_exp: bool) -> None:
        if any(
            ex.file_path == ptr.file_path and ex.qualified_symbol == ptr.qualified_symbol
            for ex in hydrated
        ):
            return
        f_rec = files_by_path.get(ptr.file_path)
        if f_rec is None:
            return
        try:
            hydrated.append(
                slicer.slice_pointer(
                    pointer=_snap_python_ast_pointer_bounds(ptr, f_rec),
                    file_record=f_rec,
                    auto_expanded_by_ast=auto_exp,
                )
            )
        except Exception as exc:
            logger.debug("Skipping slice %s (%s): %s", ptr.file_path, type(exc).__name__, exc)

    for dom in passing_doms[:3]:
        files_by_path.update({f.file_path: f for f in code_by_dom[dom]["visible_files"]})
        dom_syms = bound_repo.list_visible_ast_symbols(principal, dom)
        all_symbols.extend(dom_syms)
        pointers: list[CodeSlicePointer] = local_client._deterministic_code_pointers_fallback(
            user_prompt=query,
            domain_id=dom,
            repo=bound_repo,
            principal=principal,
            bounce_back_feedback=None,
        )
        for ptr in pointers:
            _try_append(ptr, auto_exp=False)
        for slc in list(hydrated):
            if slc.modification_intent != ModificationIntent.MODIFY_TARGET:
                continue
            sym = next((s for s in dom_syms if s.qualified_name == slc.qualified_symbol), None)
            if sym is None:
                continue
            exp = expander.expand_1hop(
                focus_symbol=sym, repo=bound_repo, principal=principal, domain_id=dom
            )
            exp_ptrs = exp.imported_type_slices + exp.caller_slices + exp.test_fixture_slices
            _hydrate_missing_files_for_paths(
                bound_repo, principal, dom, [p.file_path for p in exp_ptrs], files_by_path
            )
            for auto_ptr in exp_ptrs:
                _try_append(auto_ptr, auto_exp=True)

    return hydrated, files_by_path, all_symbols, passing_doms[0]
