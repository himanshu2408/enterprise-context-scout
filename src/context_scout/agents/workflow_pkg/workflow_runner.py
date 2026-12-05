"""4-Stage Google ADK 2.x ScoutWorkflow coordinator."""

from __future__ import annotations

import logging
import re
import threading
import time
import uuid
from collections.abc import Callable
from typing import Any, Literal

from context_scout.agents.domain_registry import DomainRegistry
from context_scout.agents.intent_router import (
    SourceFilter,
    decompose_query_facets,
    filter_doc_chunks_by_source,
    plan_query_with_llm,
)
from context_scout.agents.llm_backend import (
    AdapterRouter,
    GPUOverloadError,
    LLMBackendSPI,
    RedisGPUQuotaManager,
    compute_adaptive_complexity_budget,
)
from context_scout.agents.preflight_gate import (
    PROMPT_STOPWORDS,
    BoundGraphRepository,
    PreFlightValidator,
)
from context_scout.agents.session_compactor import ScoutSessionManager
from context_scout.agents.workflow_pkg.cross_domain_coordinator import FederatedScoutCoordinator
from context_scout.agents.workflow_pkg.graph1_phase_a_retrieval import Graph1RetrievalMixin
from context_scout.agents.workflow_pkg.graph1_phase_b_gate import Graph1GateMixin
from context_scout.agents.workflow_pkg.graph2_mixin import Graph2Mixin
from context_scout.agents.workflow_pkg.local_gemma_client import LocalGemmaClient
from context_scout.agents.workflow_pkg.models_and_parsing import (
    HAS_GOOGLE_ADK,
    ADKContext,
    ADKInMemorySessionService,
    ADKJoinNode,
    ADKRunner,
    ADKWorkflow,
    ModelUnavailableError,
    _evaluate_query_domain_relevance,
    _resolve_default_domain,
    _run_coro_sync,
    genai_types,
)
from context_scout.agents.workflow_pkg.slice_coalesce_mixin import SliceCoalesceMixin
from context_scout.agents.workflow_pkg.stage_citations_and_budget import _should_route_graph_2
from context_scout.agents.workflow_pkg.stage_traces_and_search import (
    _SourceFilteredGraphRepo,
    _stage1_details,
)
from context_scout.ast_engine.dependency_expander import ASTDependencyExpander
from context_scout.ast_engine.deterministic_slicer import DeterministicSlicer
from context_scout.db.repositories import (
    CalibratedRankedSearchHit,
    CodeFileRecord,
    DocChunkRecord,
    PostgresRLSRepository,
)
from context_scout.plugins.registry import PluginRegistry
from context_scout.retrieval.reranker import (
    RerankerProviderSPI,
    get_reranker_provider,
    load_domain_glossary,
)
from context_scout.retrieval.zoekt_client import (
    LocalTrigramZoektIndex,
)
from context_scout.schemas.contracts import (
    DocCitationSpan,
    ImplementationContextPack,
    InsufficientContextDiagnostic,
    PrincipalContext,
    StageExecutionTrace,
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


class ScoutWorkflow(Graph1RetrievalMixin, Graph1GateMixin, Graph2Mixin, SliceCoalesceMixin):
    """4-Stage Google ADK 2.x Context Scout DAG with $0 Local Bounce-Back Loop.

    Stage 1: Guardrail scan (ShieldGemma Guardrail + Sanitizer) & RBAC Principal verification.
    Stage 2: MCP Read Tool execution, candidate AST localization, 1-hop dependency expansion,
             and byte-for-byte DeterministicSlicer hydration.
    Stage 3: PreFlightValidator gate with $0 Local Bounce-Back Self-Correction Loop
             (max 1 local retry before returning InsufficientContextDiagnostic without paid tokens).
    Stage 4: Compiler-complete ImplementationContextPack assembly.
    """

    def __init__(
        self,
        registry: DomainRegistry | None = None,
        repo: Any = None,
        local_client: LocalGemmaClient | None = None,
        validator: PreFlightValidator | None = None,
        slicer: DeterministicSlicer | None = None,
        expander: ASTDependencyExpander | None = None,
        guardrail: GuardrailProviderSPI | ShieldGemmaGuardrail | None = None,
        auth_gate: DomainAuthorizationGate | None = None,
        max_search_hops: int = 2,
        reranker: RerankerProviderSPI | None = None,
        adapter_router: AdapterRouter | None = None,
        gpu_quota_manager: RedisGPUQuotaManager | None = None,
        session_manager: ScoutSessionManager | None = None,
        llm_backend: LLMBackendSPI | None = None,
    ) -> None:
        if registry is None:
            from context_scout.api.dependencies import get_domain_registry

            registry = get_domain_registry()
        self.registry = registry
        self.repo = repo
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
        resolved_pool = self.registry.adapter_pool if self.registry else None
        if local_client is not None:
            if local_client.adapter_pool is None and self.registry is not None:
                if not self.registry._manifests and (
                    self.registry._domains_dir is None or self.registry._domains_dir.exists()
                ):
                    self.registry.load_all()
                local_client.adapter_pool = self.registry.adapter_pool
            if (
                getattr(local_client, "_domain_registry", None) is None
                and self.registry is not None
            ):
                local_client._domain_registry = self.registry
            self.local_client = local_client
        else:
            self.local_client = LocalGemmaClient(
                adapter_pool=resolved_pool,
                domain_registry=self.registry,
            )

        resolved_router = (
            adapter_router
            or getattr(self.local_client, "adapter_router", None)
            or AdapterRouter(adapter_pool=self.local_client.adapter_pool or resolved_pool)
        )
        resolved_quota = (
            gpu_quota_manager
            or getattr(self.local_client, "gpu_quota_manager", None)
            or getattr(llm_backend, "gpu_quota_manager", None)
            or RedisGPUQuotaManager()
        )
        if getattr(self.local_client, "adapter_router", None) is None:
            self.local_client.adapter_router = resolved_router
        if getattr(self.local_client, "gpu_quota_manager", None) is None:
            self.local_client.gpu_quota_manager = resolved_quota

        self.guardrail = guardrail or get_guardrail_provider()
        self.auth_gate = auth_gate or DomainAuthorizationGate(self.registry)
        self.max_search_hops = max_search_hops
        self.reranker: RerankerProviderSPI = reranker or get_reranker_provider()
        self.adapter_router: AdapterRouter = resolved_router
        self.gpu_quota_manager: RedisGPUQuotaManager = resolved_quota
        self.session_manager: ScoutSessionManager = session_manager or ScoutSessionManager()
        self.llm_backend: LLMBackendSPI = llm_backend or self.local_client
        if llm_backend is not None and llm_backend is not self.local_client:
            self.local_client.llm_backend = llm_backend
            if getattr(llm_backend, "gpu_quota_manager", None) is None and hasattr(
                llm_backend, "gpu_quota_manager"
            ):
                llm_backend.gpu_quota_manager = resolved_quota
        self._runs_lock = threading.Lock()
        self._active_runs: dict[str, dict[str, Any]] = {}
        self._cached_adk_workflow: Any = None

    def _stage1_retrieve(self, state: dict[str, Any]) -> dict[str, Any]:
        """Stage 1 ADK node: Guardrail scan, RBAC verification, and hybrid RRF retrieval."""
        user_prompt = str(state.get("user_prompt", ""))
        principal = state.get("principal")
        if principal is not None:
            decision = self.guardrail.evaluate(user_prompt, principal=principal)
            state["guardrail_passed"] = decision.passed
        state["stage"] = 1
        return state

    def _stage2_expand(self, state: dict[str, Any]) -> dict[str, Any]:
        """Stage 2 ADK node: Candidate AST pointer synthesis and 1-hop dependency closure."""
        state["stage"] = 2
        return state

    def _stage3_slice(self, state: dict[str, Any]) -> dict[str, Any]:
        """Stage 3 ADK node: Deterministic byte-for-byte line slicing and quote hydration."""
        state["stage"] = 3
        return state

    def _stage4_validate(self, state: dict[str, Any]) -> dict[str, Any]:
        """Stage 4 ADK node: PreFlightValidator gate and $0 local bounce-back verification."""
        state["stage"] = 4
        return state

    def as_adk_workflow(self) -> Any:
        """Returns unified 3-Graph Google ADK 2.x Workflow representation."""
        stages = [
            self._stage1_retrieve,
            self._stage2_expand,
            self._stage3_slice,
            self._stage4_validate,
        ]
        if not HAS_GOOGLE_ADK:
            return None
        if self._cached_adk_workflow is not None:
            return self._cached_adk_workflow

        g0 = self._g0_preflight
        g0_ab = self._g0_abstain_finalize
        g1_d = self._g1_dispatch
        g1_p1 = self._g1_p1_zoekt
        g1_p2 = self._g1_p2_ast_scip
        g1_p3 = self._g1_p3_vector_halfvec
        g1_p4 = self._g1_p4_bm25_glossary
        g1_r = self._g1_rerank_and_synthesize
        g2_d = self._g2_dispatch
        g2_p5 = self._g2_p5_side_effects_wiki
        g2_p1 = self._g2_p1_uncapped_zoekt
        g2_p2 = self._g2_p2_ast_contracts
        g2_sp = self._g2_specs_jira_prd
        g2_r = self._g2_reduce_spec_drift_pack
        fin = self._g_finalize_pack

        g1_join = ADKJoinNode(name="g1_pillar_join")
        g2_join = ADKJoinNode(name="g2_mapreduce_join")
        wf_obj = ADKWorkflow(
            name="scout_workflow_4stage",
            description=(
                "Google ADK 2.x Unified 3-Graph Context Scout Workflow "
                "(Graph 0 Preflight -> Graph 1 SWE-Grep / Graph 2 Deep MapReduce)"
            ),
            edges=[
                ("START", g0),
                (g0, {"graph_1": g1_d, "graph_2": g2_d, "abstain": g0_ab}),
                (g1_d, (g1_p1, g1_p2, g1_p3, g1_p4)),
                ((g1_p1, g1_p2, g1_p3, g1_p4), g1_join),
                (g1_join, g1_r),
                (g1_r, fin),
                (g2_d, (g2_p5, g2_p1, g2_p2, g2_sp)),
                ((g2_p5, g2_p1, g2_p2, g2_sp), g2_join),
                (g2_join, g2_r),
                (g2_r, fin),
            ],
        )
        object.__setattr__(wf_obj, "stages", stages)
        object.__setattr__(
            wf_obj,
            "graphs",
            ("graph_0_preflight", "graph_1_swe_grep", "graph_2_deep_mapreduce"),
        )
        self._cached_adk_workflow = wf_obj
        return wf_obj

    def execute(
        self,
        user_prompt: str,
        principal: PrincipalContext,
        domain_id: str | None = None,
        trace_id: str | None = None,
        session_id: str | None = None,
        graph_mode: Literal["auto", "graph_1", "graph_2"] = "auto",
        **kwargs: Any,
    ) -> ImplementationContextPack | InsufficientContextDiagnostic:
        """Executes the scout workflow DAG, enforcing fail-closed model verification."""
        domain_id = _resolve_default_domain(domain_id, role="code")
        active_trace_id = trace_id or f"trace_{uuid.uuid4().hex[:12]}"
        try:
            _ = self.llm_backend.complete(
                prompt=user_prompt,
                domain_id=domain_id,
                principal=principal,
            )
        except GPUOverloadError as exc:
            logger.warning(
                "GPU overload in execute pre-check (trace=%s, scope=%s); degrading cleanly",
                active_trace_id,
                exc.scope,
            )
            return self.run(
                user_prompt=user_prompt,
                principal=principal,
                domain_id=domain_id,
                trace_id=active_trace_id,
                session_id=session_id,
                graph_mode=graph_mode,
                _force_gpu_degraded=True,
                **kwargs,
            )
        except RuntimeError as e:
            ext_diag = getattr(e, "diagnostic", None)
            if not isinstance(e, ModelUnavailableError) and not isinstance(
                ext_diag, InsufficientContextDiagnostic
            ):
                raise
            is_default_local = self.llm_backend is self.local_client
            from context_scout.telemetry.otel import resolve_otel_model_and_provider

            raw_model = None if is_default_local else self.llm_backend.model_id
            span_model_id, span_system = resolve_otel_model_and_provider(raw_model)
            missing_list: list[Any] = (
                list(ext_diag.missing_items)
                if isinstance(ext_diag, InsufficientContextDiagnostic) and ext_diag.missing_items
                else (
                    ["model:local_gemma:unavailable"]
                    if is_default_local
                    else [f"model:{self.llm_backend.model_id}:unavailable"]
                )
            )
            tracer = ScoutTelemetryTracer.get_instance()
            with tracer.trace_workflow(
                span_name="scout.workflow",
                domain_id=domain_id,
                trace_id=active_trace_id,
                model_id=span_model_id,
                system=span_system,
            ) as wf_span:
                diag = InsufficientContextDiagnostic(
                    trace_id=active_trace_id,
                    domain_id=domain_id,
                    reason=f"Model unavailable: {e}",
                    is_abstention=True,
                    paid_tokens_spent=0,
                    missing_items=missing_list,
                    failure_check="MODEL_UNAVAILABLE",
                )
                wf_span.record_pack(diag)
                return diag

        return self.run(
            user_prompt=user_prompt,
            principal=principal,
            domain_id=domain_id,
            trace_id=active_trace_id,
            session_id=session_id,
            graph_mode=graph_mode,
            **kwargs,
        )

    def run(
        self,
        user_prompt: str,
        principal: PrincipalContext,
        domain_id: str | None = None,
        trace_id: str | None = None,
        normalized_rrf_score: float | None = None,
        doc_chunks: dict[str, str] | list[DocChunkRecord] | None = None,
        supporting_doc_citations: list[DocCitationSpan] | None = None,
        max_bounce_backs: int = 1,
        on_stage_event: Callable[[dict[str, Any]], None] | None = None,
        source_filter: SourceFilter = "all",
        session_id: str | None = None,
        branch_id: str | None = None,
        graph_mode: Literal["auto", "graph_1", "graph_2"] = "auto",
        _force_gpu_degraded: bool = False,
        pre_retrieved_chunks: list[DocChunkRecord] | None = None,
        pre_retrieved_doc_scores: dict[str, float] | None = None,
        multi_doc_mode: bool | None = None,
    ) -> ImplementationContextPack | InsufficientContextDiagnostic:
        """Executes the unified 3-Graph Scout Workflow DAG with OpenTelemetry instrumentation."""
        domain_id = _resolve_default_domain(domain_id, role="code")
        active_trace_id = trace_id or f"trace_{uuid.uuid4().hex[:12]}"
        tracer = ScoutTelemetryTracer.get_instance()
        from context_scout.telemetry.otel import resolve_otel_model_and_provider

        raw_model = (
            None
            if getattr(self, "llm_backend", None) is getattr(self, "local_client", None)
            else getattr(self.llm_backend, "model_id", None)
        )
        wf_model_id, wf_provider = resolve_otel_model_and_provider(raw_model)
        with tracer.trace_workflow(
            span_name="scout.workflow",
            domain_id=domain_id,
            trace_id=active_trace_id,
            model_id=wf_model_id,
            system=wf_provider,
        ) as wf_span:
            try:
                result = self._run_dag(
                    user_prompt=user_prompt,
                    principal=principal,
                    domain_id=domain_id,
                    active_trace_id=active_trace_id,
                    normalized_rrf_score=normalized_rrf_score,
                    doc_chunks=doc_chunks,
                    supporting_doc_citations=supporting_doc_citations,
                    max_bounce_backs=max_bounce_backs,
                    on_stage_event=on_stage_event,
                    source_filter=source_filter,
                    session_id=session_id,
                    branch_id=branch_id,
                    graph_mode=graph_mode,
                    force_gpu_degraded=_force_gpu_degraded,
                    pre_retrieved_chunks=pre_retrieved_chunks,
                    pre_retrieved_doc_scores=pre_retrieved_doc_scores,
                    multi_doc_mode=multi_doc_mode,
                )
            except ModelUnavailableError as e:
                logger.warning(
                    "Model unavailable during workflow execution (trace=%s, domain=%s): %s",
                    active_trace_id,
                    domain_id,
                    e,
                )
                result = InsufficientContextDiagnostic(
                    trace_id=active_trace_id,
                    domain_id=domain_id,
                    reason=f"Model unavailable: {e}",
                    is_abstention=True,
                    paid_tokens_spent=0,
                    missing_items=["model:local_gemma:unavailable"],
                    failure_check="MODEL_UNAVAILABLE",
                )
            wf_span.record_pack(result)
            return result

    def _run_dag(
        self,
        user_prompt: str,
        principal: PrincipalContext,
        domain_id: str,
        active_trace_id: str,
        normalized_rrf_score: float | None,
        doc_chunks: dict[str, str] | list[DocChunkRecord] | None,
        supporting_doc_citations: list[DocCitationSpan] | None,
        max_bounce_backs: int,
        on_stage_event: Callable[[dict[str, Any]], None] | None = None,
        source_filter: SourceFilter = "all",
        session_id: str | None = None,
        branch_id: str | None = None,
        graph_mode: Literal["auto", "graph_1", "graph_2"] = "auto",
        force_gpu_degraded: bool = False,
        pre_retrieved_chunks: list[DocChunkRecord] | None = None,
        pre_retrieved_doc_scores: dict[str, float] | None = None,
        multi_doc_mode: bool | None = None,
    ) -> ImplementationContextPack | InsufficientContextDiagnostic:
        """Executes the unified 3-Graph ADK Workflow (Graph 0 -> Graph 1 / Graph 2)."""
        effective_doc_chunks = (
            pre_retrieved_chunks
            if (pre_retrieved_chunks is not None and doc_chunks is None)
            else doc_chunks
        )
        run_ctx: dict[str, Any] = {
            "dag_t0": time.perf_counter(),
            "user_prompt": user_prompt,
            "principal": principal,
            "domain_id": domain_id,
            "active_trace_id": active_trace_id,
            "normalized_rrf_score": normalized_rrf_score,
            "doc_chunks": effective_doc_chunks,
            "pre_retrieved_already_ranked": pre_retrieved_chunks is not None,
            "pre_retrieved_doc_scores": (
                dict(pre_retrieved_doc_scores) if pre_retrieved_doc_scores else None
            ),
            "multi_doc_mode": multi_doc_mode,
            "supporting_doc_citations": supporting_doc_citations,
            "max_bounce_backs": max_bounce_backs,
            "on_stage_event": on_stage_event,
            "source_filter": source_filter,
            "session_id": session_id,
            "branch_id": branch_id,
            "graph_mode": graph_mode,
            "force_gpu_degraded": force_gpu_degraded,
            "delegated": False,
            "result": None,
            "model_error": None,
        }

        if HAS_GOOGLE_ADK:
            adk_wf = self.as_adk_workflow()
            session_svc = ADKInMemorySessionService()

            async def _invoke_adk() -> None:
                session = await session_svc.create_session(
                    app_name="context_scout",
                    user_id=principal.user_id,
                    state={},
                )
                run_key = str(session.id)
                with self._runs_lock:
                    self._active_runs[run_key] = run_ctx
                try:
                    runner = ADKRunner(
                        app_name="context_scout",
                        node=adk_wf,
                        session_service=session_svc,
                        auto_create_session=True,
                    )
                    msg = genai_types.Content(
                        role="user",
                        parts=[genai_types.Part(text=user_prompt)],
                    )
                    async for _ in runner.run_async(
                        user_id=principal.user_id,
                        session_id=run_key,
                        new_message=msg,
                    ):
                        pass
                finally:
                    with self._runs_lock:
                        self._active_runs.pop(run_key, None)

            _run_coro_sync(_invoke_adk())
        else:
            run_key = f"fallback_{uuid.uuid4().hex}"
            with self._runs_lock:
                self._active_runs[run_key] = run_ctx
            try:
                fake_session = type("_FallbackSession", (), {"id": run_key})()
                fake_ctx = type("_FallbackCtx", (), {"session": fake_session, "route": None})()
                self._g0_preflight(fake_ctx)
                if fake_ctx.route == "graph_1":
                    self._g1_dispatch(fake_ctx)
                    self._g1_p1_zoekt(fake_ctx)
                    self._g1_p2_ast_scip(fake_ctx)
                    self._g1_p3_vector_halfvec(fake_ctx)
                    self._g1_p4_bm25_glossary(fake_ctx)
                    self._g1_rerank_and_synthesize(fake_ctx)
                    self._g_finalize_pack(fake_ctx)
                elif fake_ctx.route == "graph_2":
                    self._g2_dispatch(fake_ctx)
                    self._g2_p5_side_effects_wiki(fake_ctx)
                    self._g2_p1_uncapped_zoekt(fake_ctx)
                    self._g2_p2_ast_contracts(fake_ctx)
                    self._g2_specs_jira_prd(fake_ctx)
                    self._g2_reduce_spec_drift_pack(fake_ctx)
                    self._g_finalize_pack(fake_ctx)
                else:
                    self._g0_abstain_finalize(fake_ctx)
            finally:
                with self._runs_lock:
                    self._active_runs.pop(run_key, None)

        if run_ctx.get("model_error") is not None:
            raise run_ctx["model_error"]
        result = run_ctx.get("result")
        if result is None:
            return InsufficientContextDiagnostic(
                trace_id=active_trace_id,
                domain_id=domain_id,
                reason="Workflow completed without producing a verifiable context pack.",
                missing_symbols=[],
                partial_candidate_files=[],
                paid_tokens_spent=0,
            )
        return result  # type: ignore[no-any-return]

    def _get_run_ctx(self, ctx: ADKContext) -> dict[str, Any] | None:
        session = getattr(ctx, "session", None)
        if session is None:
            return None
        with self._runs_lock:
            return self._active_runs.get(str(session.id))

    def _persist_session_turn(self, run_ctx: dict[str, Any]) -> None:
        session_id = run_ctx.get("session_id")
        result = run_ctx.get("result")
        if not session_id or result is None or run_ctx.get("delegated"):
            return
        self.session_manager.record_completed_turn(
            self.repo,
            run_ctx["principal"],
            session_id=str(session_id),
            domain_id=str(run_ctx["domain_id"]),
            user_prompt=str(run_ctx["user_prompt"]),
            result=result,
            preflight=run_ctx.get("preflight_session"),
        )

    def _g0_abstain_finalize(self, ctx: ADKContext) -> None:
        run_ctx = self._get_run_ctx(ctx)
        if run_ctx is not None:
            self._persist_session_turn(run_ctx)

    def _g_finalize_pack(self, ctx: ADKContext) -> None:
        run_ctx = self._get_run_ctx(ctx)
        if run_ctx is not None:
            self._persist_session_turn(run_ctx)

    def _g0_preflight(self, ctx: ADKContext) -> None:
        """Graph 0: $0 preflight guardrails, RBAC, glossary expansion, session compaction."""
        run_ctx = self._get_run_ctx(ctx)
        if run_ctx is None:
            ctx.route = "abstain"
            return

        user_prompt: str = run_ctx["user_prompt"]
        principal: PrincipalContext = run_ctx["principal"]
        domain_id: str = run_ctx["domain_id"]
        active_trace_id: str = run_ctx["active_trace_id"]
        normalized_rrf_score: float | None = run_ctx["normalized_rrf_score"]
        doc_chunks = run_ctx["doc_chunks"]
        max_bounce_backs: int = run_ctx["max_bounce_backs"]
        on_stage_event = run_ctx["on_stage_event"]
        source_filter: SourceFilter = run_ctx["source_filter"]
        session_id: str | None = run_ctx["session_id"]
        graph_mode: Literal["auto", "graph_1", "graph_2"] = run_ctx["graph_mode"]

        guardrail_decision = self.guardrail.evaluate(user_prompt, principal=principal)
        if not guardrail_decision.passed:
            logger.warning(
                "Graph 0 Guardrail rejected prompt (trace=%s): %s",
                active_trace_id,
                guardrail_decision.rationale,
            )
            run_ctx["result"] = InsufficientContextDiagnostic(
                trace_id=active_trace_id,
                domain_id=domain_id,
                reason=f"Security guardrail rejected input: {guardrail_decision.rationale}",
                missing_symbols=[],
                partial_candidate_files=[],
                paid_tokens_spent=0,
            )
            ctx.route = "abstain"
            return

        domain_plugin = PluginRegistry.get_domain_plugin(domain_id)
        if domain_plugin is not None and domain_plugin.is_federated_domain(domain_id):
            fed_coord = FederatedScoutCoordinator(
                registry=self.registry,
                repo=self.repo,
                local_client=self.local_client,
                validator=self.validator,
                slicer=self.slicer,
                expander=self.expander,
                guardrail=self.guardrail,
                auth_gate=self.auth_gate,
                reranker=self.reranker,
                adapter_router=self.adapter_router,
                gpu_quota_manager=self.gpu_quota_manager,
                session_manager=self.session_manager,
            )
            run_ctx["result"] = fed_coord._run_federated_dag(
                user_prompt=user_prompt,
                principal=principal,
                active_trace_id=active_trace_id,
                normalized_rrf_score=normalized_rrf_score,
                doc_chunks=doc_chunks,
                max_bounce_backs=max_bounce_backs,
                on_stage_event=on_stage_event,
                source_filter=source_filter,
                session_id=session_id,
                graph_mode=graph_mode,
                force_gpu_degraded=bool(run_ctx.get("force_gpu_degraded")),
            )
            run_ctx["delegated"] = True
            ctx.route = "abstain"
            return

        try:
            manifest = self.registry.get(domain_id)
        except KeyError as exc:
            logger.warning(
                "Domain '%s' not found in DomainRegistry (%s)",
                domain_id,
                type(exc).__name__,
            )
            run_ctx["result"] = InsufficientContextDiagnostic(
                trace_id=active_trace_id,
                domain_id=domain_id,
                reason=f"Domain '{domain_id}' not found in DomainRegistry",
                missing_symbols=[],
                partial_candidate_files=[],
                paid_tokens_spent=0,
            )
            ctx.route = "abstain"
            return

        is_pg_repo = (
            self.repo is None
            or isinstance(self.repo, PostgresRLSRepository)
            or hasattr(self.repo, "connection_manager")
        )
        try:
            from context_scout.agents.preflight_gate import sync_custom_domain_corpus_if_needed
            from context_scout.ingestion.git_merkle_indexer import sync_tracked_in_memory_repos

            sync_tracked_in_memory_repos(self.repo, principal=principal, domain_id=domain_id)
            if is_pg_repo:
                sync_custom_domain_corpus_if_needed(domain_id, require_manifest=True)
        except Exception as exc:
            logger.debug(
                "Live repository sync skipped for domain '%s' (%s): %s",
                domain_id,
                type(exc).__name__,
                exc,
            )

        run_bound_repo = BoundGraphRepository(self.repo)
        relevance_rejection = _evaluate_query_domain_relevance(
            user_prompt=user_prompt,
            domain_id=domain_id,
            bound_repo=run_bound_repo,
            principal=principal,
        )
        if relevance_rejection is not None:
            run_ctx["result"] = InsufficientContextDiagnostic(
                trace_id=active_trace_id,
                domain_id=domain_id,
                reason=relevance_rejection,
                missing_symbols=[],
                partial_candidate_files=[],
                paid_tokens_spent=0,
            )
            ctx.route = "abstain"
            return

        s1_t0 = time.perf_counter()
        glossary = load_domain_glossary(domain_id)
        visible_files = run_bound_repo.list_visible_code_files(principal, domain_id)
        branch_id = run_ctx.get("branch_id")
        branch_snapshot, branch_deltas = run_bound_repo.resolve_branch_overlay(
            principal, domain_id, branch_id
        )
        overlay_files_by_path: dict[str, CodeFileRecord] = {}
        if branch_snapshot is not None and branch_deltas:
            base_by_path = {f.file_path: f for f in visible_files}
            for delta in branch_deltas:
                if delta.change_type == "deleted":
                    base_by_path.pop(delta.file_path, None)
                    continue
                delta_content = delta.raw_content or ""
                if not delta_content:
                    continue
                existing = base_by_path.get(delta.file_path)
                overlay_rec = CodeFileRecord(
                    file_id=(
                        existing.file_id
                        if existing is not None
                        else uuid.uuid5(
                            uuid.NAMESPACE_URL,
                            f"{principal.tenant_id}:{domain_id}:overlay:{delta.file_path}",
                        )
                    ),
                    domain_id=domain_id,
                    repo_name=delta.repo_name or branch_snapshot.repo_name,
                    file_path=delta.file_path,
                    git_commit_sha=branch_snapshot.head_commit_sha,
                    git_blob_sha=delta.overlay_blob_sha or branch_snapshot.head_commit_sha,
                    language=delta.language or (existing.language if existing else "python"),
                    allowed_scopes=list(delta.allowed_scopes),
                    raw_content=delta_content,
                    line_count=max(1, delta.line_count or len(delta_content.splitlines())),
                    repo_id=existing.repo_id if existing is not None else branch_snapshot.repo_id,
                    tenant_id=principal.tenant_id,
                )
                base_by_path[delta.file_path] = overlay_rec
                overlay_files_by_path[delta.file_path] = overlay_rec
            visible_files = list(base_by_path.values())
        run_ctx["branch_snapshot"] = branch_snapshot
        run_ctx["branch_deltas"] = branch_deltas
        run_ctx["overlay_files_by_path"] = overlay_files_by_path
        preflight_session = self.session_manager.preflight_session(
            self.repo,
            principal,
            session_id=session_id,
            domain_id=domain_id,
            user_prompt=user_prompt,
            visible_files=visible_files,
        )
        effective_query = preflight_session.effective_query
        filtered_doc_chunks = filter_doc_chunks_by_source(doc_chunks, source_filter)
        doc_bound_repo: BoundGraphRepository | _SourceFilteredGraphRepo = (
            _SourceFilteredGraphRepo(run_bound_repo, source_filter)
            if source_filter != "all"
            else run_bound_repo
        )
        is_pure_doc_domain = (
            not visible_files
            and manifest.authority_rules.primary_truth_source == "document"
            and source_filter != "code"
        )
        raw_underlying = getattr(self.repo, "_repo", self.repo)
        will_use_agentic_retriever = bool(
            is_pure_doc_domain
            and not isinstance(filtered_doc_chunks, list)
            and hasattr(raw_underlying, "search_doc_chunks_hybrid_rrf")
            and hasattr(raw_underlying, "search_doc_chunks_lexical_exact")
            and (
                self.local_client.use_live_mlx
                or (not self.local_client.offline_mode and self.local_client.is_online())
            )
        )
        bypass_redundant_doc_sql = bool(
            is_pure_doc_domain
            and (isinstance(filtered_doc_chunks, list) or will_use_agentic_retriever)
        )
        if bypass_redundant_doc_sql:
            query_plan = decompose_query_facets(effective_query)
        else:
            query_plan = plan_query_with_llm(
                effective_query,
                self.local_client,
                domain_id=domain_id,
                principal=principal,
            )
        if domain_plugin is not None and hasattr(domain_plugin, "expand_query_plan"):
            query_plan = domain_plugin.expand_query_plan(query_plan)

        glossary_exp = glossary.expand_query(effective_query) if glossary is not None else None
        # Keep the raw user query strictly intact for conjunctive FTS, embeddings, and facet
        # grounding; glossary synonyms act purely as disjunctive (OR) recall boosts in Pillar 4
        # and reranking.
        retrieval_query = effective_query

        is_cross_repo = len({f.repo_name for f in visible_files}) >= 2
        complexity_tier, effective_budget = compute_adaptive_complexity_budget(
            effective_query,
            query_plan,
            max_model_len=self.llm_backend.max_model_len,
            is_cross_repo=is_cross_repo,
        )

        count_fn = (
            getattr(doc_bound_repo, "count_visible_doc_chunks", None)
            or getattr(getattr(doc_bound_repo, "adapter", None), "count_visible_doc_chunks", None)
            or getattr(
                getattr(getattr(doc_bound_repo, "_inner", None), "adapter", None),
                "count_visible_doc_chunks",
                None,
            )
        )
        if isinstance(filtered_doc_chunks, list):
            s1_raw_chunks = filtered_doc_chunks
            stale_excluded_s1 = sum(
                1 for c in filtered_doc_chunks if bool(getattr(c, "is_stale", False))
            )
            visible_chunks_s1 = len(filtered_doc_chunks) - stale_excluded_s1
        elif callable(count_fn):
            try:
                visible_chunks_s1, stale_excluded_s1 = count_fn(
                    principal, domain_id, max_scan_rows=5000
                )
            except TypeError:
                visible_chunks_s1, stale_excluded_s1 = count_fn(principal, domain_id)
            if visible_chunks_s1 > 0 and not bypass_redundant_doc_sql:
                s1_raw_chunks, _ = doc_bound_repo.search_visible_doc_chunks_calibrated(
                    principal=principal,
                    domain_id=domain_id,
                    query_text=retrieval_query,
                    limit=36,
                )
            else:
                s1_raw_chunks = []
        else:
            if retrieval_query.strip() and not bypass_redundant_doc_sql:
                s1_raw_chunks, _ = doc_bound_repo.search_visible_doc_chunks_calibrated(
                    principal=principal,
                    domain_id=domain_id,
                    query_text=retrieval_query,
                    limit=36,
                )
            else:
                s1_raw_chunks = []
            stale_excluded_s1 = sum(1 for c in s1_raw_chunks if bool(getattr(c, "is_stale", False)))
            visible_chunks_s1 = len(s1_raw_chunks) - stale_excluded_s1
        s1_ms = max(1, int((time.perf_counter() - s1_t0) * 1000))
        s1_trace = StageExecutionTrace(
            stage=1,
            stage_name="Stage 1: Auth, Guardrail & Query Plan",
            status="completed",
            elapsed_ms=float(s1_ms),
            summary=(
                f"Guardrail passed; {len(principal.allowed_scopes)} scope(s); "
                f"query_type={query_plan.query_type}; {len(query_plan.facets)} facet(s)."
            ),
            principal_id=principal.user_id,
            principal_scopes=list(principal.allowed_scopes),
            guardrail_verdict="passed",
            query_type=query_plan.query_type,
            core_subject=query_plan.core_subject,
            required_facets=[f.facet_query for f in query_plan.facets],
            target_domains=[domain_id],
        )
        if on_stage_event is not None:
            on_stage_event(
                {
                    "event_type": "stage_update",
                    "stage": 1,
                    "stage_name": "Stage 1: Auth, Guardrail & Query Plan",
                    "status": "completed",
                    "details": _stage1_details(
                        domains=[domain_id],
                        principal=principal,
                        visible_files_count=len(visible_files),
                        visible_chunks_count=visible_chunks_s1,
                        stale_excluded_count=stale_excluded_s1,
                        elapsed_ms=s1_ms,
                    ),
                    "stage_trace": s1_trace.model_dump(),
                }
            )

        run_ctx.update(
            {
                "manifest": manifest,
                "domain_plugin": domain_plugin,
                "run_bound_repo": run_bound_repo,
                "doc_bound_repo": doc_bound_repo,
                "visible_files": visible_files,
                "filtered_doc_chunks": filtered_doc_chunks,
                "s1_raw_chunks": s1_raw_chunks,
                "stale_excluded_s1": stale_excluded_s1,
                "visible_chunks_s1": visible_chunks_s1,
                "bypass_redundant_doc_sql": bypass_redundant_doc_sql,
                "will_use_agentic_retriever": will_use_agentic_retriever,
                "s1_trace": s1_trace,
                "glossary": glossary,
                "glossary_exp": glossary_exp,
                "preflight_session": preflight_session,
                "effective_query": effective_query,
                "retrieval_query": retrieval_query,
                "commit_drift_warnings": list(preflight_session.commit_drift_warnings),
                "query_plan": query_plan,
                "complexity_tier": complexity_tier,
                "effective_budget": effective_budget,
            }
        )
        ctx.route = "graph_2" if _should_route_graph_2(user_prompt, graph_mode) else "graph_1"

    def _g1_dispatch(self, ctx: ADKContext) -> None:
        run_ctx = self._get_run_ctx(ctx)
        if run_ctx is not None:
            run_ctx["s2_t0"] = time.perf_counter()

    def _g1_p1_zoekt(self, ctx: ADKContext) -> None:
        run_ctx = self._get_run_ctx(ctx)
        if run_ctx is None:
            return
        visible_files: list[CodeFileRecord] = run_ctx.get("visible_files", [])
        principal: PrincipalContext = run_ctx["principal"]
        domain_id: str = run_ctx["domain_id"]
        retrieval_query: str = run_ctx.get("retrieval_query", run_ctx["user_prompt"])
        if not visible_files:
            run_ctx["g1_zoekt_paths"] = []
            return
        zoekt = LocalTrigramZoektIndex()
        for f_rec in visible_files:
            zoekt.index_file(
                tenant_id=f_rec.tenant_id,
                domain_id=f_rec.domain_id,
                repo_name=f_rec.repo_name,
                file_path=f_rec.file_path,
                content=f_rec.raw_content,
                allowed_scopes=f_rec.allowed_scopes,
                language=f_rec.language,
                ranking_weight=f_rec.ranking_weight,
                is_generated=f_rec.is_generated,
                is_vendored=f_rec.is_vendored,
                checksum=f_rec.git_blob_sha,
            )
        tokens = [
            tok
            for tok in re.findall(r"[A-Za-z_][A-Za-z0-9_]{2,}", retrieval_query)
            if tok.lower() not in PROMPT_STOPWORDS
        ][:6]
        matched_paths: list[str] = []
        seen_paths: set[str] = set()
        for tok in tokens:
            try:
                resp = zoekt.search(
                    re.escape(tok),
                    principal,
                    domain_id=domain_id,
                    limit=25,
                    uncapped=False,
                )
                for fm in resp.file_matches:
                    if fm.file_path not in seen_paths:
                        seen_paths.add(fm.file_path)
                        matched_paths.append(fm.file_path)
            except Exception as exc:
                logger.debug("Graph 1 Zoekt search skipped (%s): %s", type(exc).__name__, exc)
        run_ctx["g1_zoekt_paths"] = matched_paths

    def _g1_p2_ast_scip(self, ctx: ADKContext) -> None:
        run_ctx = self._get_run_ctx(ctx)
        if run_ctx is None:
            return
        if (
            not run_ctx.get("visible_files")
            and run_ctx["manifest"].authority_rules.primary_truth_source == "document"
        ):
            run_ctx["g1_p2_syms"] = []
            run_ctx["g1_p2_sym_hits"] = []
            return
        bound_repo: BoundGraphRepository = run_ctx["run_bound_repo"]
        principal: PrincipalContext = run_ctx["principal"]
        domain_id: str = run_ctx["domain_id"]
        retrieval_query: str = run_ctx.get("retrieval_query", run_ctx["user_prompt"])
        try:
            syms, sym_hits = bound_repo.search_visible_ast_symbols_calibrated(
                principal=principal,
                domain_id=domain_id,
                query_text=retrieval_query,
                limit=12,
            )
        except Exception as exc:
            logger.debug("Graph 1 Pillar 2 AST probe skipped (%s): %s", type(exc).__name__, exc)
            syms, sym_hits = [], []
        run_ctx["g1_p2_syms"] = syms
        run_ctx["g1_p2_sym_hits"] = sym_hits

    def _g1_p3_vector_halfvec(self, ctx: ADKContext) -> None:
        run_ctx = self._get_run_ctx(ctx)
        if run_ctx is None:
            return
        if bool(run_ctx.get("bypass_redundant_doc_sql")):
            run_ctx["g1_p3_docs"] = []
            run_ctx["g1_p3_doc_hits"] = []
            run_ctx["g1_p3_research_docs"] = []
            run_ctx["g1_p3_research_doc_hits"] = []
            return
        doc_bound_repo = run_ctx["doc_bound_repo"]
        principal: PrincipalContext = run_ctx["principal"]
        domain_id: str = run_ctx["domain_id"]
        domain_plugin = run_ctx.get("domain_plugin")
        retrieval_query: str = run_ctx.get("retrieval_query", run_ctx["user_prompt"])
        research_domain_id = (
            domain_plugin.get_role_domain_ids().get("research", domain_id)
            if domain_plugin is not None
            else domain_id
        )
        try:
            docs, doc_hits = doc_bound_repo.search_visible_doc_chunks_calibrated(
                principal=principal,
                domain_id=domain_id,
                query_text=retrieval_query,
                limit=12,
            )
        except Exception as exc:
            logger.debug("Graph 1 Pillar 3 vector probe skipped (%s): %s", type(exc).__name__, exc)
            docs, doc_hits = [], []

        research_docs: list[DocChunkRecord] = []
        research_doc_hits: list[CalibratedRankedSearchHit] = []
        if research_domain_id != domain_id:
            try:
                research_docs, research_doc_hits = (
                    doc_bound_repo.search_visible_doc_chunks_calibrated(
                        principal=principal,
                        domain_id=research_domain_id,
                        query_text=retrieval_query,
                        limit=12,
                    )
                )
            except Exception as exc:
                logger.debug(
                    "Graph 1 Pillar 3 research probe skipped (%s): %s",
                    type(exc).__name__,
                    exc,
                )
        run_ctx["g1_p3_docs"] = docs
        run_ctx["g1_p3_doc_hits"] = doc_hits
        run_ctx["g1_p3_research_docs"] = research_docs
        run_ctx["g1_p3_research_doc_hits"] = research_doc_hits

    def _g1_p4_bm25_glossary(self, ctx: ADKContext) -> None:
        run_ctx = self._get_run_ctx(ctx)
        if run_ctx is None:
            return
        glossary_exp = run_ctx.get("glossary_exp")
        if (
            glossary_exp is None
            or not glossary_exp.added_synonyms
            or bool(run_ctx.get("bypass_redundant_doc_sql"))
        ):
            run_ctx["g1_p4_docs"] = []
            run_ctx["g1_p4_doc_hits"] = []
            return
        doc_bound_repo = run_ctx["doc_bound_repo"]
        principal: PrincipalContext = run_ctx["principal"]
        domain_id: str = run_ctx["domain_id"]
        syn_query = " OR ".join(glossary_exp.added_synonyms[:6])
        try:
            docs, doc_hits = doc_bound_repo.search_visible_doc_chunks_calibrated(
                principal=principal,
                domain_id=domain_id,
                query_text=syn_query,
                limit=8,
            )
        except Exception as exc:
            logger.debug(
                "Graph 1 Pillar 4 glossary probe skipped (%s): %s",
                type(exc).__name__,
                exc,
            )
            docs, doc_hits = [], []
        run_ctx["g1_p4_docs"] = docs
        run_ctx["g1_p4_doc_hits"] = doc_hits

    def _g1_rerank_and_synthesize(self, ctx: ADKContext) -> None:
        """Graph 1 Reduce: cross-encoder rerank, 4-turn SWE-grep, budget pack, Pre-Flight."""
        run_ctx = self._get_run_ctx(ctx)
        if run_ctx is None:
            return
        try:
            self._execute_graph1_reduce(run_ctx)
        except ModelUnavailableError as exc:
            run_ctx["model_error"] = exc

    def _execute_graph1_reduce(self, run_ctx: dict[str, Any]) -> None:
        """Executes Graph 1 Stage 2 -> Stage 4 synthesis inside isolated run context."""
        g1_state = self._execute_graph1_phase_a(run_ctx)
        self._execute_graph1_phase_b(run_ctx, g1_state)
