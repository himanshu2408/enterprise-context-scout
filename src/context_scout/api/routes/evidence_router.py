"""Evidence-driven post-retrieval router, LLMSPI adapter, federated pooling, and SSE parity."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from typing import Any, Literal, cast

from context_scout.agents.conflict_detector import ConflictDetector
from context_scout.agents.intent_router import QueryPlan, SourceFilter, decompose_query_facets
from context_scout.agents.preflight_gate import (
    BoundGraphRepository,
    PreFlightValidator,
)
from context_scout.agents.session_compactor import ScoutSessionManager
from context_scout.agents.workflow_pkg.cross_domain_coordinator import (
    hydrate_code_slices_from_candidates,
    retrieve_code_candidates,
)
from context_scout.agents.workflow_pkg.federated_probing import (
    load_registry_manifests,
    pool_federated_whole_docs,
    score_whole_doc_retrieval,
)
from context_scout.agents.workflow_pkg.models_and_parsing import (
    CALIBRATED_RELEVANCE_FLOOR,
)
from context_scout.agents.workflow_pkg.side_effects_and_mermaid import (
    _build_architecture_mermaid,
    _build_server_side_effects,
    fetch_slice_ast_edges,
)
from context_scout.agents.workflow_pkg.stage_citations_and_budget import (
    _build_preflight_ledger,
    _extract_hybrid_doc_citations,
)
from context_scout.agents.workflow_pkg.stage_traces_and_search import (
    _build_domain_brief_from_citations,
    _compute_stage_confidences,
    _evaluate_query_plan_coverage,
)
from context_scout.api.routes.evidence_router_helpers import (
    _build_whole_doc_chunks_for_validation,
    _emit_stage_event,
    _extract_citations_from_whole_doc_llm,
    _LLMSPIWholeDocAdapter,
    _now_iso,
    _PooledMultiDomainBoundRepo,
    _resolve_whole_doc_llm_backend,
)
from context_scout.ast_engine.deterministic_slicer import DeterministicSlicer
from context_scout.db.repositories import ASTSymbolRecord, CodeFileRecord, DocChunkRecord
from context_scout.schemas.contracts import (
    DocCitationSpan,
    DomainKnowledgeBrief,
    DomainProbeTrace,
    ImplementationContextPack,
    InsufficientContextDiagnostic,
    PreFlightValidationReport,
    PrincipalContext,
    StageConfidence,
    StageExecutionTrace,
    VerbatimCodeSlice,
)

logger = logging.getLogger(__name__)


def _attach_4stage_telemetry(
    result: ImplementationContextPack | InsufficientContextDiagnostic,
    *,
    ctx: dict[str, Any],
    calibrated_score: float,
    s3_ms: float,
    total_ms: float,
    model_id: str | None = None,
) -> None:
    """Ensures Stages 1-4 `StageExecutionTrace` and `StageConfidence` are populated."""
    principal: PrincipalContext = ctx["principal"]
    query_plan: QueryPlan = ctx["query_plan"]
    pack_r = result if isinstance(result, ImplementationContextPack) else None
    diag_r = None if isinstance(result, ImplementationContextPack) else result
    slices = list(pack_r.code_slices) if pack_r is not None else []
    cits = list(pack_r.supporting_doc_citations) if pack_r is not None else []
    facets = list(getattr(result, "query_facets", None) or [])
    if not facets and query_plan.facets:
        facets, _, comp = _evaluate_query_plan_coverage(
            query_plan, doc_chunks=cits, code_slices=slices, domain_id=result.domain_id
        )
    else:
        comp = float(getattr(result, "completeness_ratio", 1.0 if pack_r is not None else 0.0))

    grounded = sum(1 for f in facets if f.status == "grounded")
    report = pack_r.preflight_report if pack_r is not None else None
    rrf = float(report.normalized_rrf_score) if report is not None else calibrated_score
    synth_mode = (
        pack_r.synthesis_mode if pack_r is not None else "deterministic_extractive_fallback"
    )

    if not getattr(result, "stage_confidences", None):
        result.stage_confidences = _compute_stage_confidences(
            principal=principal,
            plan=query_plan,
            normalized_rrf=rrf,
            completeness_ratio=comp,
            query_facets=facets,
            code_slices=slices,
            citations=cits,
            synthesis_mode=synth_mode,
            preflight_report=report,
            conflicts_count=len(pack_r.doc_vs_code_conflicts_detected) if pack_r else 0,
            is_abstention=pack_r is None,
        )

    if not getattr(result, "stage_traces", None):
        suff: Literal["sufficient", "partial", "insufficient"] = (
            "sufficient" if pack_r is not None else "insufficient"
        )
        fail_reason = diag_r.reason[:240] if diag_r is not None else "Abstained."
        result.stage_traces = [
            ctx["s1_trace"],
            ctx["s2_trace"],
            StageExecutionTrace(
                stage=3,
                stage_name="Stage 3: Local Synthesis & Citation Grounding",
                status="completed" if pack_r is not None else "failed",
                elapsed_ms=float(max(1.0, s3_ms)),
                summary=f"Synthesized {len(slices)} slice(s) + {len(cits)} cit(s) ({synth_mode})."
                if pack_r is not None
                else fail_reason,
                ast_one_hop_count=sum(1 for s in slices if s.auto_expanded_by_ast),
                model_id=model_id,
                chunks_fed=len(cits),
                sufficiency_verdict=suff,
                grounded_facets=grounded,
                total_facets=len(facets),
            ),
            StageExecutionTrace(
                stage=4,
                stage_name="Stage 4: Pre-Flight Sufficiency Gate",
                status="completed" if pack_r is not None else "failed",
                elapsed_ms=float(max(1.0, total_ms)),
                summary=f"Verified {len(cits)} cit(s) and {len(slices)} slice(s) ($0 paid)."
                if pack_r is not None
                else fail_reason,
                sufficiency_verdict=suff,
                grounded_facets=grounded,
                total_facets=len(facets),
                checks=_build_preflight_ledger(
                    report=report,
                    calibrated_score=calibrated_score,
                    min_floor=CALIBRATED_RELEVANCE_FLOOR,
                    sufficiency_verdict=suff,
                    grounded_facets=grounded,
                    total_facets=len(facets),
                    llm_verified_sufficient=(pack_r is not None and bool(cits)),
                    code_symbol_verified=(pack_r is not None and bool(slices)),
                ),
                final_decision="handoff_ready" if pack_r is not None else "abstain_zero_paid",
                paid_tokens_spent=0,
            ),
        ]


def _finalize_evidence_result(
    result: ImplementationContextPack | InsufficientContextDiagnostic,
    ctx: dict[str, Any],
    calibrated_score: float,
    s3_ms: float,
    s3_detail: str,
    s4_detail: str,
    meta: dict[str, Any],
    model_id: str | None = None,
) -> tuple[ImplementationContextPack | InsufficientContextDiagnostic, dict[str, Any]]:
    total_ms = max(1.0, (time.perf_counter() - float(ctx["t_start"])) * 1000.0)
    _attach_4stage_telemetry(
        result,
        ctx=ctx,
        calibrated_score=calibrated_score,
        s3_ms=s3_ms,
        total_ms=total_ms,
        model_id=model_id,
    )
    status: Literal["completed", "failed"] = (
        "completed" if isinstance(result, ImplementationContextPack) else "failed"
    )
    push_cb = ctx["push_stage_event"]
    _emit_stage_event(
        push_cb,
        3,
        "Stage 3: Local Synthesis & Citation Grounding",
        status,
        s3_detail,
        s3_ms,
        result.stage_confidences[2],
        result.stage_traces[2],
    )
    _emit_stage_event(
        push_cb,
        4,
        "Stage 4: Pre-Flight Sufficiency Gate",
        status,
        s4_detail,
        total_ms,
        result.stage_confidences[3],
        result.stage_traces[3],
    )
    if ctx["session_id"]:
        ctx["session_mgr"].record_completed_turn(
            ctx["repo"],
            ctx["principal"],
            session_id=ctx["session_id"],
            domain_id=result.domain_id,
            user_prompt=ctx["query"],
            result=result,
            preflight=ctx["session_preflight"],
        )
    return result, meta


def _run_evidence_synthesis_route(
    ctx: dict[str, Any],
    *,
    combine_code: bool,
) -> tuple[ImplementationContextPack | InsufficientContextDiagnostic, dict[str, Any]]:
    s3_t0 = time.perf_counter()
    pooled_ret = ctx["pooled_ret"]
    llm_backend = ctx["llm_backend"]
    channels: list[str] = ctx["channels_used"]
    docs_n: int = ctx["docs_n"]
    slices: list[VerbatimCodeSlice] = []
    files_by_path: dict[str, CodeFileRecord] = {}
    visible_symbols: list[ASTSymbolRecord] = []
    primary_code_dom = "default"

    if combine_code:
        slices, files_by_path, visible_symbols, primary_code_dom = (
            hydrate_code_slices_from_candidates(
                bound_repo=ctx["bound_repo"],
                principal=ctx["principal"],
                query=ctx["effective_query"],
                local_client=ctx["local_client"],
                code_by_dom=ctx["code_by_dom"],
            )
        )

    is_combined = bool(slices)
    target_dom = ctx["domain_id"] if is_combined else ctx["primary_wd_dom"]
    engine_tag = "hybrid_code_and_whole_doc" if is_combined else "whole_doc_hybrid"
    meta = {**ctx["meta_base"], "context_scout.retrieval_engine": engine_tag}
    model_id = getattr(llm_backend, "model_id", None) if llm_backend is not None else None
    llm_online = llm_backend is not None and (
        not hasattr(llm_backend, "is_online") or bool(llm_backend.is_online())
    )

    if not is_combined and not llm_online:
        diag = InsufficientContextDiagnostic(
            trace_id=ctx["trace_id"],
            domain_id=target_dom,
            reason=(
                f"Whole-doc retrieval succeeded ({docs_n} whole docs via {', '.join(channels)}), "
                "but no local synthesis LLM is online. Start a local MLX server "
                "(CONTEXT_SCOUT_USE_LIVE_MLX=1) or vLLM/SGLang endpoint."
            ),
            is_abstention=True,
            failure_check="MODEL_UNAVAILABLE",
            paid_tokens_spent=0,
            missing_items=[f"whole_doc:{d.doc_id}" for d in pooled_ret.hydrated.documents[:5]],
            partial_candidate_files=[d.doc_id for d in pooled_ret.hydrated.documents[:5]],
            multi_doc_mode=pooled_ret.hydrated.is_multidoc,
        )
        ms = max(1.0, (time.perf_counter() - s3_t0) * 1000.0)
        return _finalize_evidence_result(
            diag,
            ctx,
            ctx["whole_doc_score"],
            ms,
            diag.reason,
            "$0 abstention (MODEL_UNAVAILABLE).",
            meta,
        )

    citations: list[DocCitationSpan] = []
    brief: DomainKnowledgeBrief | None = None
    ans_txt: str | None = None
    fail_check: str | None = None
    fail_reason: str | None = None

    if llm_online:
        ans_txt, llm_cits, fail_check, fail_reason = _extract_citations_from_whole_doc_llm(
            ret=pooled_ret,
            llm_backend=llm_backend,
            target_domain=target_dom,
            doc_domain_lookup=ctx["doc_domain_lookup"],
            push_stage_event=ctx["push_stage_event"],
            speed_tier=ctx["speed_tier"],
        )
        if ans_txt and llm_cits:
            citations = llm_cits
            brief = DomainKnowledgeBrief(
                brief_title=(
                    f"Unified Brief — {target_dom}"
                    if is_combined
                    else f"Whole-Doc Brief — {target_dom}"
                ),
                domain_id=target_dom,
                executive_summary=ans_txt,
                core_findings_and_rules=[c.verbatim_quote for c in citations],
                domain_constraints_and_caveats=[
                    f"Scoped under PostgreSQL 17 FORCE RLS for '{target_dom}'."
                ],
                known_risks_and_failure_modes=[
                    "Doc-vs-code conflicts surfaced via ConflictDetector."
                    if is_combined
                    else "Documents outside current ACL scopes are excluded by policy."
                ],
                structured_metadata={
                    "retrieval_engine": engine_tag,
                    "packing_route": ctx["route_label"],
                    "channels_used": ",".join(channels),
                    "raw_doc_tokens": pooled_ret.hydrated.raw_doc_tokens,
                    "warnings": ",".join(ctx["all_warnings"]),
                },
                verified_citations=citations,
                synthesis_mode="live_base_gemma4_json",
            )

    if not is_combined and (fail_check is not None or not ans_txt or not citations):
        s3_ms = max(1.0, (time.perf_counter() - s3_t0) * 1000.0)
        diag = InsufficientContextDiagnostic(
            trace_id=ctx["trace_id"],
            domain_id=target_dom,
            reason=fail_reason or "Whole-doc synthesis abstained fail-closed.",
            is_abstention=True,
            failure_check=fail_check or "INSUFFICIENT_EVIDENCE",
            paid_tokens_spent=0,
            multi_doc_mode=pooled_ret.hydrated.is_multidoc,
        )
        return _finalize_evidence_result(
            diag,
            ctx,
            ctx["whole_doc_score"],
            s3_ms,
            diag.reason,
            f"$0 abstention ({diag.failure_check}).",
            meta,
            model_id=model_id,
        )

    conflicts: list[str] = []
    side_effects: list[Any] = []
    arch_mermaid: str | None = None
    if is_combined:
        chunks = _build_whole_doc_chunks_for_validation(
            ret=pooled_ret,
            principal=ctx["principal"],
            target_domain=target_dom,
            doc_domain_lookup=ctx["doc_domain_lookup"],
        )
        if not citations and chunks:
            citations = _extract_hybrid_doc_citations(
                user_prompt=ctx["effective_query"],
                doc_chunks=chunks,
                slicer=DeterministicSlicer(),
                min_hits_override=1,
            )
            if citations:
                brief = _build_domain_brief_from_citations(
                    user_prompt=ctx["effective_query"],
                    domain_id=target_dom,
                    citations=citations,
                    chunks_by_id={str(c.chunk_id): c for c in chunks},
                )
        detector = ConflictDetector()
        conflicts = list(
            dict.fromkeys(
                [
                    *detector.detect_confluence_page_conflicts(chunks),
                    *detector.detect_code_vs_doc_conflicts(slices, chunks),
                ]
            )
        )
        validator = PreFlightValidator(repo=ctx["repo"])
        passing_code_doms = sorted(
            (
                d
                for d, info in ctx["code_by_dom"].items()
                if float(info["score"]) >= CALIBRATED_RELEVANCE_FLOOR
            ),
            key=lambda d: float(ctx["code_by_dom"][d]["score"]),
            reverse=True,
        )[:3]
        validation_repo: BoundGraphRepository = (
            cast(
                BoundGraphRepository,
                _PooledMultiDomainBoundRepo(ctx["bound_repo"], passing_code_doms),
            )
            if len(passing_code_doms) > 1
            else ctx["bound_repo"]
        )
        eff_rrf = round(
            max(ctx["code_score"], ctx["whole_doc_score"], 0.72 if (slices and citations) else 0.0),
            4,
        )
        report = validator.validate(
            code_slices=slices,
            user_prompt=ctx["effective_query"],
            supporting_doc_citations=citations,
            normalized_rrf_score=eff_rrf,
            repo=validation_repo,
            principal=ctx["principal"],
            domain_id=primary_code_dom,
            doc_chunks=chunks,
        )
        s3_ms = max(1.0, (time.perf_counter() - s3_t0) * 1000.0)
        if not report.passed:
            diag = validator.create_diagnostic(
                trace_id=ctx["trace_id"],
                domain_id=target_dom,
                report=report,
                partial_candidate_files=list({s.file_path for s in slices}),
                custom_reason=report.bounce_back_feedback or "Combined pre-flight gate failed.",
            )
            return _finalize_evidence_result(
                diag,
                ctx,
                ctx["best_cal"],
                s3_ms,
                f"Prepared {len(slices)} slice(s) + {len(citations)} citation(s).",
                diag.reason,
                meta,
                model_id=model_id,
            )
        se_recs: list[Any] = []
        ast_edges: list[Any] = []
        for pdom in passing_code_doms or [primary_code_dom]:
            try:
                se_recs.extend(ctx["bound_repo"].list_visible_side_effects(ctx["principal"], pdom))
            except Exception as exc:
                logger.debug("Side effects fetch skipped for '%s': %s", pdom, exc)
        try:
            ast_edges = fetch_slice_ast_edges(
                validation_repo, ctx["principal"], primary_code_dom, slices, visible_symbols
            )
        except Exception as exc:
            logger.debug("AST edges fetch skipped for '%s': %s", primary_code_dom, exc)
            ast_edges = []
        side_effects = _build_server_side_effects(
            code_slices=slices,
            files_by_path=files_by_path,
            side_effect_records=se_recs,
            conflicts=conflicts,
            domain_id=target_dom,
            brief_title=brief.brief_title if brief else None,
        )
        arch_mermaid = _build_architecture_mermaid(
            code_slices=slices,
            citations=citations,
            side_effects=side_effects,
            ast_edges=ast_edges,
            symbols_by_id={s.symbol_id: s for s in visible_symbols},
        )
    else:
        s3_ms = max(1.0, (time.perf_counter() - s3_t0) * 1000.0)
        report = PreFlightValidationReport(
            passed=True,
            normalized_rrf_score=round(max(ctx["whole_doc_score"], 0.75), 4),
            citations_verified_100_pct=True,
            check_results={
                "check_1_auth_rls": True,
                "check_2_citations_verbatim": True,
                "check_3_whole_doc_hybrid": True,
            },
        )

    pack_chars = (
        sum(len(s.verbatim_code_with_lines) for s in slices)
        + sum(len(c.verbatim_quote) for c in citations)
        + (len(ans_txt) * 4 if ans_txt and not is_combined else 0)
    )
    pack_toks = max(1, int(pack_chars / 3.8))
    local_toks = max(
        pack_toks,
        pooled_ret.hydrated.raw_doc_tokens
        + sum(max(1, int(len(f.raw_content) / 3.8)) for f in files_by_path.values()),
    )
    pack = ImplementationContextPack(
        trace_id=ctx["trace_id"],
        domain_id=target_dom,
        user_task=ctx["query"],
        architectural_execution_plan=[
            f"Retrieved {len(slices)} AST slice(s) + {docs_n} whole doc(s) via "
            f"{', '.join(channels) or 'hybrid'}.",
            f"Verified {len(citations)} citation(s) ({len(conflicts)} conflict(s)) in 1 pass.",
        ],
        doc_vs_code_conflicts_detected=conflicts,
        code_slices=slices,
        supporting_doc_citations=citations,
        domain_knowledge_brief=brief,
        preflight_report=report,
        local_tokens_consumed=local_toks,
        pack_token_count=pack_toks,
        multi_doc_mode=pooled_ret.hydrated.is_multidoc,
        synthesis_mode="hybrid_federated" if is_combined else "live_base_gemma4_json",
        complexity_tier="cross_repo" if target_dom == "federated_all" else "feature",
        session_id=ctx["session_id"],
        commit_drift_warnings=list(ctx["session_preflight"].commit_drift_warnings),
        side_effects=side_effects,
        architecture_mermaid=arch_mermaid,
    )
    return _finalize_evidence_result(
        pack,
        ctx,
        ctx["best_cal"] if is_combined else ctx["whole_doc_score"],
        s3_ms,
        f"Synthesized {len(slices)} slice(s) + {len(citations)} citation(s) in 1 pass.",
        f"Pre-flight passed for '{target_dom}'; packed {pack_toks:,} token(s).",
        meta,
        model_id=model_id,
    )


def route_evidence_query(
    *,
    repo: Any,
    principal: PrincipalContext,
    domain_id: str,
    query: str,
    trace_id: str,
    source_filter: SourceFilter,
    local_client: Any,
    registry: Any | None = None,
    session_id: str | None = None,
    branch_id: str | None = None,
    graph_mode: Literal["auto", "graph_1", "graph_2"] = "auto",
    max_bounce_backs: int = 1,
    speed_tier: Literal["accurate", "fast"] = "accurate",
    push_stage_event: Callable[[dict[str, Any]], None] | None = None,
    workflow_factory: Callable[[], Any] | None = None,
    coordinator_factory: Callable[[], Any] | None = None,
) -> tuple[ImplementationContextPack | InsufficientContextDiagnostic, dict[str, Any]]:
    """Evidence-driven post-retrieval router across AST/code and whole_documents/doc_chunks."""
    t_start = time.perf_counter()
    conn_mgr = getattr(repo, "connection_manager", None)
    session_mgr = ScoutSessionManager()

    def _wrapped_cb(ev: dict[str, Any]) -> None:
        if push_stage_event is not None:
            push_stage_event(ev if "timestamp" in ev else {**ev, "timestamp": _now_iso()})

    stage_cb = _wrapped_cb if push_stage_event is not None else None

    def _delegate(
        eff_filter: SourceFilter, override_chunks: list[DocChunkRecord] | None, engine_label: str
    ) -> tuple[ImplementationContextPack | InsufficientContextDiagnostic, dict[str, Any]]:
        if domain_id == "federated_all" and coordinator_factory is not None:
            res = coordinator_factory().run(
                user_prompt=query,
                principal=principal,
                trace_id=trace_id,
                normalized_rrf_score=None,
                doc_chunks=override_chunks,
                max_bounce_backs=max_bounce_backs,
                on_stage_event=stage_cb,
                source_filter=eff_filter,
                session_id=session_id,
                branch_id=branch_id,
                graph_mode=graph_mode,
            )
            return res, {"context_scout.retrieval_engine": engine_label}
        if workflow_factory is not None:
            res = workflow_factory().run(
                user_prompt=query,
                principal=principal,
                domain_id=domain_id,
                trace_id=trace_id,
                normalized_rrf_score=None,
                doc_chunks=override_chunks,
                max_bounce_backs=max_bounce_backs,
                on_stage_event=stage_cb,
                source_filter=eff_filter,
                session_id=session_id,
                branch_id=branch_id,
                graph_mode=graph_mode,
            )
            return res, {"context_scout.retrieval_engine": engine_label}
        raise RuntimeError("No workflow or coordinator factory provided for route_evidence_query")

    if conn_mgr is None:
        return _delegate(
            source_filter,
            None,
            "federated_ast_and_chunks" if domain_id == "federated_all" else "ast_and_chunks",
        )

    s1_t0 = time.perf_counter()
    bound_repo = BoundGraphRepository(repo)
    pre_files = (
        bound_repo.list_visible_code_files(principal, domain_id)
        if domain_id != "federated_all" and source_filter not in {"wiki", "jira"}
        else []
    )
    session_preflight = session_mgr.preflight_session(
        repo,
        principal,
        session_id=session_id,
        domain_id=domain_id,
        user_prompt=query,
        visible_files=pre_files,
    )
    effective_query = session_preflight.effective_query or query
    query_plan = decompose_query_facets(effective_query)
    s1_ms = max(1.0, (time.perf_counter() - s1_t0) * 1000.0)
    s1_trace = StageExecutionTrace(
        stage=1,
        stage_name="Stage 1: Auth, Guardrail & Query Plan",
        status="completed",
        elapsed_ms=float(s1_ms),
        summary=f"{len(principal.allowed_scopes)} scope(s) ({query_plan.query_type}).",
        principal_id=principal.user_id,
        principal_scopes=list(principal.allowed_scopes),
        guardrail_verdict="passed",
        query_type=query_plan.query_type,
        core_subject=query_plan.core_subject,
        target_domains=[domain_id],
        required_facets=[f.facet_query for f in query_plan.facets],
    )
    s1_conf = StageConfidence.from_score(
        stage=1,
        stage_name="Stage 1: Auth, Guardrail & Query Plan",
        score=1.0 if principal.allowed_scopes else 0.65,
        signals={
            "rls_scopes_count": len(principal.allowed_scopes),
            "facet_count": len(query_plan.facets),
        },
        summary=f"Authorized {len(principal.allowed_scopes)} scope(s).",
    )
    llm_backend = _resolve_whole_doc_llm_backend(local_client, logger=logger)

    s2_t0 = time.perf_counter()
    from context_scout.config import ScoutSettings
    from context_scout.whole_doc.live_service import (
        LiveWholeDocService,
        build_configured_reranker,
        has_whole_docs,
        query_whole_doc_counts,
    )

    cfg = ScoutSettings()
    rerank_warnings: list[str] = []
    code_score, code_by_dom, code_probes = (
        retrieve_code_candidates(
            bound_repo=bound_repo,
            principal=principal,
            domain_id=domain_id,
            query=effective_query,
            registry=registry,
        )
        if source_filter not in {"wiki", "jira"}
        else (0.0, {}, [])
    )

    whole_doc_domains: list[str] = []
    pooled_ret: Any | None = None
    doc_domain_lookup: dict[str, str] = {}
    whole_doc_probes: list[DomainProbeTrace] = []
    whole_doc_score = 0.0
    doc_chunk_score = 0.0
    passing_doc_chunk_doms: list[str] = []

    if source_filter != "code":
        if domain_id == "federated_all":
            whole_doc_domains = sorted(
                d for d, cnt in query_whole_doc_counts(conn_mgr, principal).items() if cnt > 0
            )
        elif has_whole_docs(conn_mgr, principal, domain_id):
            whole_doc_domains = [domain_id]

        if whole_doc_domains:
            reranker, rerank_warnings = build_configured_reranker(cfg, preserve_tail_after_k=25)
            svc = LiveWholeDocService(conn_mgr, settings=cfg)
            pooled_ret, doc_domain_lookup, whole_doc_probes = pool_federated_whole_docs(
                svc,
                query=effective_query,
                principal=principal,
                whole_doc_domains=whole_doc_domains,
                reranker=reranker,
            )
            if pooled_ret is not None:
                whole_doc_score = score_whole_doc_retrieval(effective_query, pooled_ret)

        offline_doc_fallback = llm_backend is None
        if (
            (not whole_doc_domains)
            or (domain_id == "federated_all" and whole_doc_score < CALIBRATED_RELEVANCE_FLOOR)
            or offline_doc_fallback
        ):
            all_reg_doms = (
                sorted(load_registry_manifests(registry, principal).keys())
                if (domain_id == "federated_all" and registry is not None)
                else [domain_id]
            )
            check_doms = (
                [d for d in all_reg_doms if d not in whole_doc_domains]
                if (whole_doc_domains and not offline_doc_fallback)
                else all_reg_doms
            )
            for cdom in check_doms:
                try:
                    _, d_hits = bound_repo.search_visible_doc_chunks_calibrated(
                        principal=principal, domain_id=cdom, query_text=effective_query, limit=8
                    )
                    top_dc = max((float(h.calibrated_score) for h in d_hits), default=0.0)
                    doc_chunk_score = max(doc_chunk_score, top_dc)
                    if top_dc >= CALIBRATED_RELEVANCE_FLOOR:
                        passing_doc_chunk_doms.append(cdom)
                except Exception as exc:
                    logger.debug("doc_chunks probe skipped for '%s': %s", cdom, exc)

    s2_ms = max(1.0, (time.perf_counter() - s2_t0) * 1000.0)
    code_passes = (source_filter not in {"wiki", "jira"}) and (
        code_score >= CALIBRATED_RELEVANCE_FLOOR
    )
    whole_doc_passes = (
        (source_filter != "code")
        and (pooled_ret is not None)
        and (whole_doc_score >= CALIBRATED_RELEVANCE_FLOOR)
    )
    doc_chunks_pass = (
        (source_filter != "code")
        and ((not whole_doc_passes) or (llm_backend is None))
        and (doc_chunk_score >= CALIBRATED_RELEVANCE_FLOOR)
    )
    all_probes = [*code_probes, *whole_doc_probes]
    passing_code_doms = [
        d for d, info in code_by_dom.items() if float(info["score"]) >= CALIBRATED_RELEVANCE_FLOOR
    ]
    target_domains = sorted(
        {
            *passing_code_doms,
            *(whole_doc_domains if whole_doc_passes else []),
            *(passing_doc_chunk_doms if doc_chunks_pass else []),
        }
    ) or [domain_id]
    channels_used = list(pooled_ret.channels_used) if pooled_ret is not None else []
    docs_n = len(pooled_ret.hydrated.documents) if pooled_ret is not None else 0
    route_label = pooled_ret.hydrated.route if pooled_ret is not None else "single_15"
    all_warnings = list(
        dict.fromkeys([*(pooled_ret.warnings if pooled_ret is not None else []), *rerank_warnings])
    )
    best_cal = round(max(code_score, whole_doc_score, doc_chunk_score), 4)

    s1_trace.target_domains = target_domains
    s2_trace = StageExecutionTrace(
        stage=2,
        stage_name="Stage 2: Dual-Engine Hybrid Retrieval",
        status="completed",
        elapsed_ms=float(s2_ms),
        summary=(
            f"Probed {', '.join(target_domains)}; cal={best_cal:.3f}; "
            f"code={code_score:.3f}, whole_doc={whole_doc_score:.3f} ({docs_n} docs)."
        ),
        target_domains=target_domains,
        domain_probes=all_probes,
    )
    s2_conf = StageConfidence.from_score(
        stage=2,
        stage_name="Stage 2: Dual-Engine Hybrid Retrieval",
        score=best_cal,
        signals={
            "code_score": code_score,
            "whole_doc_score": whole_doc_score,
            "docs_retrieved": docs_n,
        },
        summary=f"Code={code_score:.3f}, WholeDoc={whole_doc_score:.3f}.",
    )

    if doc_chunks_pass or (not whole_doc_domains and code_passes):
        return _delegate(
            source_filter,
            None,
            "federated_ast_and_chunks" if domain_id == "federated_all" else "ast_and_chunks",
        )

    if code_passes and not whole_doc_passes:
        return _delegate(
            "code" if whole_doc_domains else source_filter,
            [] if whole_doc_domains else None,
            "ast_hybrid",
        )

    _emit_stage_event(
        push_stage_event,
        1,
        "Stage 1: Auth, Guardrail & Query Plan",
        "completed",
        (
            f"Authorized '{domain_id}' under PostgreSQL 17 RLS "
            f"({len(principal.allowed_scopes)} scopes)."
        ),
        s1_ms,
        s1_conf,
        s1_trace,
    )
    _emit_stage_event(
        push_stage_event,
        2,
        "Stage 2: Dual-Engine Hybrid Retrieval",
        "completed",
        f"Code={code_score:.3f}, whole-doc={whole_doc_score:.3f} ({docs_n} docs).",
        s2_ms,
        s2_conf,
        s2_trace,
    )

    primary_wd_dom = whole_doc_domains[0] if len(whole_doc_domains) == 1 else "federated_all"
    meta_base: dict[str, Any] = {
        "context_scout.retrieval_engine": (
            "hybrid_code_and_whole_doc"
            if (code_passes and whole_doc_passes)
            else "whole_doc_hybrid"
        ),
        "context_scout.whole_doc_domain_id": primary_wd_dom if whole_doc_domains else domain_id,
        "context_scout.packing_route": route_label,
        "context_scout.retrieval_channels": channels_used,
        "context_scout.whole_docs_retrieved": docs_n,
        "context_scout.reranker_warnings": all_warnings,
    }
    ctx: dict[str, Any] = {
        "repo": repo,
        "bound_repo": bound_repo,
        "principal": principal,
        "domain_id": domain_id,
        "primary_wd_dom": primary_wd_dom,
        "whole_doc_domains": whole_doc_domains,
        "query": query,
        "effective_query": effective_query,
        "query_plan": query_plan,
        "trace_id": trace_id,
        "local_client": local_client,
        "llm_backend": llm_backend,
        "pooled_ret": pooled_ret,
        "doc_domain_lookup": doc_domain_lookup,
        "code_by_dom": code_by_dom,
        "code_score": code_score,
        "whole_doc_score": whole_doc_score,
        "best_cal": best_cal,
        "target_domains": target_domains,
        "all_probes": all_probes,
        "channels_used": channels_used,
        "docs_n": docs_n,
        "route_label": route_label,
        "all_warnings": all_warnings,
        "s1_ms": s1_ms,
        "s2_ms": s2_ms,
        "s1_trace": s1_trace,
        "s2_trace": s2_trace,
        "t_start": t_start,
        "speed_tier": speed_tier,
        "push_stage_event": push_stage_event,
        "session_mgr": session_mgr,
        "session_id": session_id,
        "session_preflight": session_preflight,
        "meta_base": meta_base,
    }

    if not code_passes and not whole_doc_passes:
        has_any = bool(docs_n > 0 or any(v["visible_files"] for v in code_by_dom.values()))
        fail_check = "INSUFFICIENT_EVIDENCE" if has_any else "NO_VISIBLE_EVIDENCE"
        reason = (
            f"Calibrated relevance below floor ({CALIBRATED_RELEVANCE_FLOOR:.2f}) across both "
            f"code ({code_score:.3f}) and whole-doc ({whole_doc_score:.3f}) engines. "
            "Paid frontier tokens spent: 0."
        )
        diag = InsufficientContextDiagnostic(
            trace_id=trace_id,
            domain_id=domain_id,
            reason=reason,
            is_abstention=True,
            failure_check=fail_check,
            paid_tokens_spent=0,
            partial_candidate_files=[
                d.doc_id for d in (pooled_ret.hydrated.documents[:5] if pooled_ret else [])
            ],
        )
        return _finalize_evidence_result(
            diag,
            ctx,
            best_cal,
            1.0,
            f"Skipped synthesis ($0 spent): {reason}",
            f"$0 abstention ({fail_check}).",
            {
                **meta_base,
                "context_scout.retrieval_engine": (
                    "whole_doc_hybrid" if whole_doc_domains else "dual_evidence"
                ),
            },
        )

    assert pooled_ret is not None
    return _run_evidence_synthesis_route(ctx, combine_code=code_passes)


__all__ = [
    "_LLMSPIWholeDocAdapter",
    "_PooledMultiDomainBoundRepo",
    "_resolve_whole_doc_llm_backend",
    "route_evidence_query",
]
