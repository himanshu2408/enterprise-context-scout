"""Graph 2 Mixin: deep side-effect, uncapped Zoekt, contract edge, and spec-drift DAG."""

from __future__ import annotations

import contextvars
import logging
import re
import time
import uuid
from typing import TYPE_CHECKING, Any, Literal

from context_scout.agents.intent_router import (
    QueryPlan,
    SourceFilter,
    is_wiki_chunk,
)
from context_scout.agents.llm_backend import (
    AdapterRouter,
    GPUOverloadError,
    GPUPriorityClass,
    LLMBackendSPI,
)
from context_scout.agents.preflight_gate import (
    PROMPT_STOPWORDS,
    BoundGraphRepository,
    PreFlightValidator,
)
from context_scout.agents.workflow_pkg.local_gemma_client import LocalGemmaClient
from context_scout.agents.workflow_pkg.models_and_parsing import (
    CALIBRATED_RELEVANCE_FLOOR,
    ADKContext,
    ModelUnavailableError,
    _hydrate_missing_files_for_paths,
)
from context_scout.agents.workflow_pkg.side_effects_and_mermaid import (
    _build_architecture_mermaid,
    _build_server_side_effects,
    _detect_prd_jira_spec_drift,
    _snap_python_ast_pointer_bounds,
)
from context_scout.agents.workflow_pkg.stage_citations_and_budget import (
    _build_preflight_ledger,
    _compute_effective_retrieval_scores,
    _extract_hybrid_doc_citations,
)
from context_scout.agents.workflow_pkg.stage_traces_and_search import (
    _compute_stage_confidences,
    _detect_pack_conflicts,
    _evaluate_query_plan_coverage,
    _stage4_passed_details,
)
from context_scout.ast_engine.dependency_expander import ASTDependencyExpander
from context_scout.ast_engine.deterministic_slicer import DeterministicSlicer
from context_scout.ast_engine.side_effect_extractor import SideEffectExtractor
from context_scout.db.repositories import (
    ASTEdgeRecord,
    ASTSymbolRecord,
    CalibratedRankedSearchHit,
    CodeFileRecord,
    DocChunkRecord,
    JiraIssueRecord,
    SideEffectRecord,
)
from context_scout.retrieval.reranker import (
    DomainGlossary,
    RerankCandidate,
    RerankerProviderSPI,
)
from context_scout.retrieval.zoekt_client import (
    UNCAPPED_ZOEK_DISPLAY_COUNT,
    LocalTrigramZoektIndex,
)
from context_scout.schemas.contracts import (
    CodeSlicePointer,
    DocCitationSpan,
    DomainPackManifest,
    ImplementationContextPack,
    InsufficientContextDiagnostic,
    ModificationIntent,
    PrincipalContext,
    StageExecutionTrace,
    VerbatimCodeSlice,
)

logger = logging.getLogger(__name__)


class Graph2Mixin:
    """Graph 2 uncapped exploration & PRD/Jira spec drift pipeline for ScoutWorkflow."""

    if TYPE_CHECKING:
        repo: Any
        slicer: DeterministicSlicer
        expander: ASTDependencyExpander
        validator: PreFlightValidator
        local_client: LocalGemmaClient
        adapter_router: AdapterRouter
        gpu_quota_manager: Any
        reranker: RerankerProviderSPI
        llm_backend: LLMBackendSPI | None
        _run_ctx: contextvars.ContextVar[dict[str, Any] | None]

        def _get_run_ctx(self, ctx: ADKContext) -> dict[str, Any] | None: ...
        def _coalesce_and_enrich_target_file_slices(
            self, hydrated_slices: list[VerbatimCodeSlice], *args: Any, **kwargs: Any
        ) -> list[VerbatimCodeSlice]: ...

    def _g2_dispatch(self, ctx: ADKContext) -> None:
        run_ctx = self._get_run_ctx(ctx)
        if run_ctx is not None:
            run_ctx["s2_t0"] = time.perf_counter()

    def _g2_p5_side_effects_wiki(self, ctx: ADKContext) -> None:
        run_ctx = self._get_run_ctx(ctx)
        if run_ctx is None:
            return
        bound_repo: BoundGraphRepository = run_ctx["run_bound_repo"]
        principal: PrincipalContext = run_ctx["principal"]
        domain_id: str = run_ctx["domain_id"]
        visible_files: list[CodeFileRecord] = run_ctx.get("visible_files", [])
        side_effects = list(bound_repo.list_visible_side_effects(principal, domain_id))
        if not side_effects and visible_files:
            extractor = SideEffectExtractor()
            visible_symbols = bound_repo.list_visible_ast_symbols(principal, domain_id)
            syms_by_file: dict[Any, list[ASTSymbolRecord]] = {}
            for sym in visible_symbols:
                syms_by_file.setdefault(sym.file_id, []).append(sym)
            for f_rec in visible_files:
                side_effects.extend(
                    extractor.extract_from_code_file(
                        f_rec,
                        symbols=syms_by_file.get(f_rec.file_id, ()),
                    )
                )
        s1_raw_chunks: list[DocChunkRecord] = run_ctx.get("s1_raw_chunks", [])
        wiki_chunks = [
            chk
            for chk in s1_raw_chunks
            if not getattr(chk, "is_stale", False)
            and (
                is_wiki_chunk(chk)
                or "wiki" in chk.doc_title.lower()
                or "architecture" in chk.doc_title.lower()
            )
        ]
        run_ctx["g2_side_effects"] = side_effects
        run_ctx["g2_wiki_chunks"] = wiki_chunks

    def _g2_p1_uncapped_zoekt(self, ctx: ADKContext) -> None:
        run_ctx = self._get_run_ctx(ctx)
        if run_ctx is None:
            return
        visible_files: list[CodeFileRecord] = run_ctx.get("visible_files", [])
        principal: PrincipalContext = run_ctx["principal"]
        domain_id: str = run_ctx["domain_id"]
        retrieval_query: str = run_ctx.get("retrieval_query", run_ctx["user_prompt"])
        if not visible_files:
            run_ctx["g2_zoekt_paths"] = []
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
        ][:8]
        matched_paths: list[str] = []
        seen_paths: set[str] = set()
        for tok in tokens:
            try:
                resp = zoekt.search(
                    re.escape(tok),
                    principal,
                    domain_id=domain_id,
                    limit=UNCAPPED_ZOEK_DISPLAY_COUNT,
                    uncapped=True,
                )
                for fm in resp.file_matches:
                    if fm.file_path not in seen_paths:
                        seen_paths.add(fm.file_path)
                        matched_paths.append(fm.file_path)
            except Exception as exc:
                logger.debug("Graph 2 Zoekt search skipped (%s): %s", type(exc).__name__, exc)
        low_prompt = run_ctx["user_prompt"].lower()
        if not matched_paths or any(
            kw in low_prompt for kw in ("every file", "exhaustive", "all callers", "every caller")
        ):
            for f_rec in visible_files:
                if f_rec.file_path not in seen_paths:
                    seen_paths.add(f_rec.file_path)
                    matched_paths.append(f_rec.file_path)
        run_ctx["g2_zoekt_paths"] = matched_paths

    def _g2_p2_ast_contracts(self, ctx: ADKContext) -> None:
        run_ctx = self._get_run_ctx(ctx)
        if run_ctx is None:
            return
        bound_repo: BoundGraphRepository = run_ctx["run_bound_repo"]
        principal: PrincipalContext = run_ctx["principal"]
        domain_id: str = run_ctx["domain_id"]
        run_ctx["g2_symbols"] = bound_repo.list_visible_ast_symbols(principal, domain_id)
        run_ctx["g2_edges"] = bound_repo.list_visible_ast_edges(principal, domain_id)

    def _g2_specs_jira_prd(self, ctx: ADKContext) -> None:
        run_ctx = self._get_run_ctx(ctx)
        if run_ctx is None:
            return
        bound_repo: BoundGraphRepository = run_ctx["run_bound_repo"]
        doc_bound_repo = run_ctx["doc_bound_repo"]
        principal: PrincipalContext = run_ctx["principal"]
        domain_id: str = run_ctx["domain_id"]
        run_ctx["g2_jira_issues"] = bound_repo.list_visible_jira_issues(principal, domain_id)
        repo_docs = doc_bound_repo.search_visible_doc_chunks(
            principal, domain_id, str(run_ctx.get("effective_query") or ""), limit=30
        )
        filtered_docs = run_ctx.get("filtered_doc_chunks")
        if isinstance(filtered_docs, list):
            seen_ids = {str(c.chunk_id) for c in filtered_docs}
            combined = [*filtered_docs, *(c for c in repo_docs if str(c.chunk_id) not in seen_ids)]
        else:
            s1_raw = run_ctx.get("s1_raw_chunks", [])
            seen_ids = {str(c.chunk_id) for c in repo_docs}
            combined = [*repo_docs, *(c for c in s1_raw if str(c.chunk_id) not in seen_ids)]
        run_ctx["g2_spec_chunks"] = combined

    def _g2_reduce_spec_drift_pack(self, ctx: ADKContext) -> None:
        """Graph 2 Reduce: uncapped Pillar 5/1/2 synthesis, PRD/Jira spec drift, Pre-Flight."""
        run_ctx = self._get_run_ctx(ctx)
        if run_ctx is None:
            return
        try:
            self._execute_graph2_reduce(run_ctx)
        except ModelUnavailableError as exc:
            run_ctx["model_error"] = exc

    def _execute_graph2_reduce(self, run_ctx: dict[str, Any]) -> None:
        """Executes Graph 2 uncapped MapReduce synthesis inside isolated run context."""
        dag_t0: float = run_ctx["dag_t0"]
        s2_t0: float = float(run_ctx.get("s2_t0") or time.perf_counter())
        user_prompt: str = run_ctx["user_prompt"]
        effective_query: str = run_ctx["effective_query"]
        principal: PrincipalContext = run_ctx["principal"]
        domain_id: str = run_ctx["domain_id"]
        active_trace_id: str = run_ctx["active_trace_id"]
        normalized_rrf_score: float | None = run_ctx["normalized_rrf_score"]
        filtered_doc_chunks = run_ctx["filtered_doc_chunks"]
        supporting_doc_citations: list[DocCitationSpan] | None = run_ctx["supporting_doc_citations"]
        max_bounce_backs: int = run_ctx["max_bounce_backs"]
        on_stage_event = run_ctx["on_stage_event"]
        source_filter: SourceFilter = run_ctx["source_filter"]
        manifest: DomainPackManifest = run_ctx["manifest"]
        run_bound_repo: BoundGraphRepository = run_ctx["run_bound_repo"]
        doc_bound_repo = run_ctx["doc_bound_repo"]
        visible_files: list[CodeFileRecord] = run_ctx["visible_files"]
        s1_trace: StageExecutionTrace = run_ctx["s1_trace"]
        stale_excluded_s1: int = run_ctx["stale_excluded_s1"]
        glossary: DomainGlossary | None = run_ctx.get("glossary")
        query_plan: QueryPlan = run_ctx["query_plan"]
        session_id: str | None = run_ctx.get("session_id")
        commit_drift_warnings: list[str] = run_ctx.get("commit_drift_warnings", [])

        side_effects: list[SideEffectRecord] = list(run_ctx.get("g2_side_effects", []))
        wiki_chunks: list[DocChunkRecord] = list(run_ctx.get("g2_wiki_chunks", []))
        zoekt_paths: list[str] = list(run_ctx.get("g2_zoekt_paths", []))
        visible_symbols: list[ASTSymbolRecord] = list(run_ctx.get("g2_symbols", []))
        jira_issues: list[JiraIssueRecord] = list(run_ctx.get("g2_jira_issues", []))
        spec_chunks: list[DocChunkRecord] = list(run_ctx.get("g2_spec_chunks", []))

        route_decision = self.adapter_router.route(
            domain_id,
            principal,
            manifest=manifest,
            verify_weights=True,
        )
        gpu_degraded = bool(run_ctx.get("force_gpu_degraded")) or bool(
            self.local_client.simulate_gpu_overload
        )

        files_by_path: dict[str, CodeFileRecord] = {f.file_path: f for f in visible_files}
        syms_by_file_id: dict[Any, list[ASTSymbolRecord]] = {}
        for sym in visible_symbols:
            syms_by_file_id.setdefault(sym.file_id, []).append(sym)
        syms_by_path: dict[str, list[ASTSymbolRecord]] = {}
        for f_rec in visible_files:
            file_syms = sorted(
                syms_by_file_id.get(f_rec.file_id, []),
                key=lambda s: s.start_line,
            )
            if file_syms:
                syms_by_path[f_rec.file_path] = file_syms

        base_pointers: list[CodeSlicePointer] = []
        if not gpu_degraded:
            try:
                with self.gpu_quota_manager.lease(
                    principal,
                    priority=GPUPriorityClass.P1,
                    estimated_tokens=2048,
                ):
                    base_pointers = self.local_client.generate_code_pointers(
                        user_prompt=effective_query,
                        domain_id=domain_id,
                        repo=run_bound_repo,
                        principal=principal,
                        priority=GPUPriorityClass.P1,
                    )
                if self.local_client._gpu_degraded_reason is not None:
                    gpu_degraded = True
            except GPUOverloadError as exc:
                gpu_degraded = True
                logger.warning(
                    "GPU P1 lease overloaded in Graph 2 MapReduce (%s): %s",
                    exc.scope,
                    exc,
                )
        if gpu_degraded and not base_pointers:
            base_pointers = self.local_client._deterministic_code_pointers_fallback(
                user_prompt=effective_query,
                domain_id=domain_id,
                repo=run_bound_repo,
                principal=principal,
                bounce_back_feedback=None,
            )

        candidate_pointers: list[CodeSlicePointer] = list(base_pointers)
        seen_ptr_keys = {(p.file_path, p.qualified_symbol) for p in candidate_pointers}
        query_words = {
            w.lower()
            for w in re.findall(r"[A-Za-z_][A-Za-z0-9_]{2,}", effective_query)
            if w.lower() not in PROMPT_STOPWORDS
        }

        uncapped_file_order: list[str] = []
        seen_paths: set[str] = set()
        for path in [*zoekt_paths, *(se.file_path for se in side_effects)]:
            if path in files_by_path and path not in seen_paths:
                seen_paths.add(path)
                uncapped_file_order.append(path)

        for path in uncapped_file_order:
            f_rec = files_by_path[path]
            file_syms = syms_by_path.get(path, [])
            if file_syms:
                sym = file_syms[0]
                is_direct = any(
                    w in sym.qualified_name.lower() or w in path.lower() for w in query_words
                )
                key = (path, sym.qualified_name)
                if key not in seen_ptr_keys:
                    seen_ptr_keys.add(key)
                    candidate_pointers.append(
                        CodeSlicePointer(
                            repo_name=f_rec.repo_name,
                            file_path=path,
                            start_line=max(1, sym.start_line),
                            end_line=max(sym.start_line, min(f_rec.line_count, sym.end_line)),
                            qualified_symbol=sym.qualified_name,
                            selection_reason=(
                                "Graph 2 uncapped Zoekt / Pillar 5 side-effect audit match"
                            ),
                            modification_intent=(
                                ModificationIntent.MODIFY_TARGET
                                if (is_direct or not candidate_pointers)
                                else ModificationIntent.REFERENCE_ONLY
                            ),
                        )
                    )
            else:
                q_sym = f"{f_rec.repo_name}:{path}"
                key = (path, q_sym)
                if key not in seen_ptr_keys:
                    seen_ptr_keys.add(key)
                    candidate_pointers.append(
                        CodeSlicePointer(
                            repo_name=f_rec.repo_name,
                            file_path=path,
                            start_line=1,
                            end_line=max(1, min(f_rec.line_count, 120)),
                            qualified_symbol=q_sym,
                            selection_reason="Graph 2 uncapped file match",
                            modification_intent=(
                                ModificationIntent.MODIFY_TARGET
                                if not candidate_pointers
                                else ModificationIntent.REFERENCE_ONLY
                            ),
                        )
                    )

        all_doc_pool: list[DocChunkRecord] = []
        seen_doc_ids: set[str] = set()
        for chk in [*spec_chunks, *wiki_chunks]:
            cid = str(chk.chunk_id)
            if cid not in seen_doc_ids:
                seen_doc_ids.add(cid)
                all_doc_pool.append(chk)

        if all_doc_pool and source_filter != "code":
            cands = [
                RerankCandidate(
                    candidate_id=str(c.chunk_id),
                    text=c.verbatim_content,
                    title=f"{c.doc_title} {c.section_heading}".strip(),
                    prior_score=0.40,
                    authority_weight=float(getattr(c, "authority_weight", 1.0)),
                    is_stale=bool(getattr(c, "is_stale", False)),
                    published_ordinal=(
                        c.published_date.toordinal() if c.published_date is not None else 0
                    ),
                )
                for c in all_doc_pool
            ]
            reranked = self.reranker.rerank(effective_query, cands, glossary=glossary)
            by_cid = {str(c.chunk_id): c for c in all_doc_pool}
            reranked_docs = [by_cid[r.candidate_id] for r in reranked if r.candidate_id in by_cid]
            if not supporting_doc_citations and reranked_docs:
                extracted_cits = _extract_hybrid_doc_citations(
                    user_prompt=effective_query,
                    doc_chunks=reranked_docs,
                    slicer=self.slicer,
                    validator=self.validator,
                    min_hits_override=1,
                )
                if extracted_cits:
                    supporting_doc_citations = extracted_cits

        hydrated_slices: list[VerbatimCodeSlice] = []
        for ptr in candidate_pointers:
            target_file = files_by_path.get(ptr.file_path)
            if target_file is None:
                continue
            try:
                snapped = _snap_python_ast_pointer_bounds(ptr, target_file)
                hydrated_slices.append(
                    self.slicer.slice_pointer(
                        pointer=snapped,
                        file_record=target_file,
                        auto_expanded_by_ast=False,
                    )
                )
            except Exception as exc:
                logger.debug(
                    "Graph 2 skipping slice %s (%s): %s",
                    ptr.qualified_symbol,
                    type(exc).__name__,
                    exc,
                )

        for slc in list(hydrated_slices):
            if slc.modification_intent != ModificationIntent.MODIFY_TARGET:
                continue
            sym_rec = next(
                (s for s in visible_symbols if s.qualified_name == slc.qualified_symbol),
                None,
            )
            if sym_rec is not None:
                exp_res = self.expander.expand_1hop(
                    focus_symbol=sym_rec,
                    repo=run_bound_repo,
                    principal=principal,
                    domain_id=domain_id,
                )
                exp_ptrs = (
                    exp_res.imported_type_slices
                    + exp_res.caller_slices
                    + exp_res.test_fixture_slices
                )
                _hydrate_missing_files_for_paths(
                    run_bound_repo,
                    principal,
                    domain_id,
                    [p.file_path for p in exp_ptrs],
                    files_by_path,
                )
                for auto_ptr in exp_ptrs:
                    if not any(
                        s.file_path == auto_ptr.file_path
                        and s.qualified_symbol == auto_ptr.qualified_symbol
                        for s in hydrated_slices
                    ):
                        exp_file = files_by_path.get(auto_ptr.file_path)
                        if exp_file is not None:
                            try:
                                snapped_auto = _snap_python_ast_pointer_bounds(auto_ptr, exp_file)
                                hydrated_slices.append(
                                    self.slicer.slice_pointer(
                                        pointer=snapped_auto,
                                        file_record=exp_file,
                                        auto_expanded_by_ast=True,
                                    )
                                )
                            except Exception as exc:
                                logger.debug(
                                    "Graph 2 skipping expanded slice %s (%s): %s",
                                    auto_ptr.file_path,
                                    type(exc).__name__,
                                    exc,
                                )

        stage2_hits: list[CalibratedRankedSearchHit] = []
        try:
            _, sym_hits = run_bound_repo.search_visible_ast_symbols_calibrated(
                principal=principal,
                domain_id=domain_id,
                query_text=effective_query,
                limit=12,
            )
            stage2_hits.extend(sym_hits)
        except Exception as exc:
            logger.debug("Graph 2 AST hit probe skipped (%s): %s", type(exc).__name__, exc)
        if source_filter != "code":
            try:
                _, doc_hits = doc_bound_repo.search_visible_doc_chunks_calibrated(
                    principal=principal,
                    domain_id=domain_id,
                    query_text=effective_query,
                    limit=12,
                )
                stage2_hits.extend(doc_hits)
            except Exception as exc:
                logger.debug("Graph 2 doc hit probe skipped (%s): %s", type(exc).__name__, exc)

        effective_rrf_score, calibrated_retrieval_score = _compute_effective_retrieval_scores(
            explicit_score=normalized_rrf_score,
            retrieval_hits=stage2_hits,
            hydrated_slices=hydrated_slices,
            citations=supporting_doc_citations or [],
            completeness_ratio=1.0 if (hydrated_slices or supporting_doc_citations) else 0.0,
        )
        if normalized_rrf_score is None and (hydrated_slices or side_effects) and not stage2_hits:
            effective_rrf_score = 0.78
            calibrated_retrieval_score = 0.78

        s2_ms = max(1, int((time.perf_counter() - s2_t0) * 1000))
        s2_trace = StageExecutionTrace(
            stage=2,
            stage_name="Stage 2: Multi-Domain Hybrid Retrieval & AST Closure",
            status="completed",
            elapsed_ms=float(s2_ms),
            summary=(
                f"Graph 2 MapReduce: {len(hydrated_slices)} slice(s), "
                f"{len(side_effects)} side-effect(s), {len(jira_issues)} Jira item(s)."
            ),
            target_domains=[domain_id],
        )

        g2_synth_mode: Literal[
            "live_qlora_json",
            "live_base_gemma4_json",
            "deterministic_extractive_fallback",
            "degraded_extractive_reranked",
            "ast_extractive",
            "hybrid_federated",
        ] = (
            "degraded_extractive_reranked"
            if gpu_degraded
            else (
                "hybrid_federated"
                if (hydrated_slices and supporting_doc_citations)
                else ("ast_extractive" if hydrated_slices else "deterministic_extractive_fallback")
            )
        )
        s3_ast_count = sum(1 for s in hydrated_slices if s.auto_expanded_by_ast)
        s3_trace = StageExecutionTrace(
            stage=3,
            stage_name="Stage 3: Local Gemma-4 Synthesis & Facet Grounding",
            status="completed",
            elapsed_ms=1.0,
            summary=f"Graph 2 mode={g2_synth_mode}, AST 1-hop={s3_ast_count}.",
            ast_one_hop_count=s3_ast_count,
            model_id=route_decision.base_model_id,
            adapter_mode="qlora_adapter" if route_decision.routed_to_lora else "base_gemma4",
            chunks_fed=len(all_doc_pool),
            sufficiency_verdict=(
                "sufficient" if (hydrated_slices or supporting_doc_citations) else "insufficient"
            ),
        )

        if not hydrated_slices and not supporting_doc_citations:
            no_ctx_reason = (
                f"No matching code symbols, side effects, or verified docs found in '{domain_id}' "
                f"for Graph 2 query: '{user_prompt.strip()}'. Paid frontier tokens spent: 0."
            )
            run_ctx["result"] = InsufficientContextDiagnostic(
                trace_id=active_trace_id,
                domain_id=domain_id,
                reason=no_ctx_reason,
                missing_symbols=[],
                missing_items=[f"domain:{domain_id}:no_verifiable_context"],
                partial_candidate_files=[],
                paid_tokens_spent=0,
                stage_traces=[s1_trace, s2_trace, s3_trace],
            )
            return

        spec_drift_warnings = _detect_prd_jira_spec_drift(
            domain_id=domain_id,
            visible_files=visible_files,
            visible_symbols=visible_symbols,
            hydrated_slices=hydrated_slices,
            side_effects=side_effects,
            jira_issues=jira_issues,
            doc_chunks=all_doc_pool,
        )
        conflicts = _detect_pack_conflicts(
            hydrated_slices,
            all_doc_pool,
            initial_conflicts=spec_drift_warnings,
        )

        final_report = self.validator.validate(
            code_slices=hydrated_slices,
            user_prompt=effective_query,
            supporting_doc_citations=supporting_doc_citations,
            normalized_rrf_score=effective_rrf_score,
            repo=run_bound_repo,
            principal=principal,
            domain_id=domain_id,
            doc_chunks=filtered_doc_chunks,
        )
        if not final_report.passed and max_bounce_backs > 0:
            active_feedback = final_report.bounce_back_feedback or "Graph 2 $0 remediation pass"
            remed_ptrs = self.local_client._deterministic_code_pointers_fallback(
                user_prompt=effective_query,
                domain_id=domain_id,
                repo=run_bound_repo,
                principal=principal,
                bounce_back_feedback=active_feedback,
            )
            for ptr in remed_ptrs:
                if not any(
                    s.file_path == ptr.file_path and s.qualified_symbol == ptr.qualified_symbol
                    for s in hydrated_slices
                ):
                    remed_file = files_by_path.get(ptr.file_path)
                    if remed_file is not None:
                        try:
                            snapped = _snap_python_ast_pointer_bounds(ptr, remed_file)
                            hydrated_slices.append(
                                self.slicer.slice_pointer(
                                    pointer=snapped,
                                    file_record=remed_file,
                                    auto_expanded_by_ast=False,
                                )
                            )
                        except Exception as exc:
                            logger.debug(
                                "Graph 2 skipping remediated slice %s (%s): %s",
                                ptr.file_path,
                                type(exc).__name__,
                                exc,
                            )
            final_report = self.validator.validate(
                code_slices=hydrated_slices,
                user_prompt=effective_query,
                supporting_doc_citations=supporting_doc_citations,
                normalized_rrf_score=effective_rrf_score,
                repo=run_bound_repo,
                principal=principal,
                domain_id=domain_id,
                doc_chunks=filtered_doc_chunks,
            )

        if not final_report.passed:
            fail_reason = (
                final_report.bounce_back_feedback or "Graph 2 Pre-Flight validation failed"
            )
            diag = self.validator.create_diagnostic(
                trace_id=active_trace_id,
                domain_id=domain_id,
                report=final_report,
                partial_candidate_files=list({s.file_path for s in hydrated_slices}),
                custom_reason=fail_reason,
            )
            diag.stage_traces = [s1_trace, s2_trace, s3_trace]
            run_ctx["result"] = diag
            return

        pack_facets, pack_missing, pack_completeness = _evaluate_query_plan_coverage(
            query_plan,
            doc_chunks=[*(supporting_doc_citations or []), *all_doc_pool],
            code_slices=hydrated_slices,
            domain_id=domain_id,
        )
        total_slice_chars = sum(len(s.verbatim_code_with_lines) for s in hydrated_slices) + (
            sum(len(c.verbatim_quote) for c in supporting_doc_citations)
            if supporting_doc_citations
            else 0
        )
        est_pack_tokens = max(1, int(total_slice_chars / 3.8))
        explored_tokens = sum(
            max(1, int(len(files_by_path[s.file_path].raw_content) / 3.8))
            for s in hydrated_slices
            if s.file_path in files_by_path
        )
        local_tokens_consumed = max(est_pack_tokens, explored_tokens)

        plan = [
            f"Stage 1: Verified domain '{domain_id}' via Graph 2 uncapped MapReduce",
            (
                f"Stage 2: Audited {len(hydrated_slices)} slices across "
                f"{len(uncapped_file_order)} file(s), {len(side_effects)} Pillar-5 side-effects, "
                f"and {len(jira_issues)} Jira spec(s)"
            ),
            (
                "Stage 3: Pre-Flight gate PASSED with Normalized RRF "
                f"{final_report.normalized_rrf_score:.4f} "
                f"({len(spec_drift_warnings)} spec drift warning(s))"
            ),
            "Stage 4: Assembled uncapped Graph 2 ImplementationContextPack",
        ]
        stage_confidences = _compute_stage_confidences(
            principal=principal,
            plan=query_plan,
            normalized_rrf=final_report.normalized_rrf_score,
            completeness_ratio=pack_completeness,
            query_facets=pack_facets,
            code_slices=hydrated_slices,
            citations=supporting_doc_citations or [],
            synthesis_mode=g2_synth_mode,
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
                f"Graph 2 MapReduce handoff ready (slices={len(hydrated_slices)}, "
                f"side_effects={len(side_effects)}, spec_drift={len(spec_drift_warnings)})."
            ),
            sufficiency_verdict="sufficient",
            grounded_facets=sum(1 for f in pack_facets if f.status == "grounded"),
            total_facets=len(pack_facets),
            checks=_build_preflight_ledger(
                report=final_report,
                calibrated_score=max(calibrated_retrieval_score, final_report.normalized_rrf_score),
                min_floor=CALIBRATED_RELEVANCE_FLOOR,
                sufficiency_verdict="sufficient",
                grounded_facets=sum(1 for f in pack_facets if f.status == "grounded"),
                total_facets=len(pack_facets),
                code_symbol_verified=bool(hydrated_slices),
            ),
            final_decision="handoff_ready",
            paid_tokens_spent=0,
        )
        g2_ast_edges: list[ASTEdgeRecord] = []
        g2_symbols_by_id: dict[uuid.UUID, ASTSymbolRecord] = {}
        try:
            g2_ast_edges = list(run_bound_repo.list_visible_ast_edges(principal, domain_id))
            g2_symbols_by_id = {
                s.symbol_id: s
                for s in run_bound_repo.list_visible_ast_symbols(principal, domain_id)
            }
        except Exception as exc:
            logger.debug("Skipping Graph 2 AST edges lookup (%s): %s", type(exc).__name__, exc)
        g2_side_effects_matrix = _build_server_side_effects(
            code_slices=hydrated_slices,
            files_by_path={f.file_path: f for f in visible_files},
            side_effect_records=side_effects,
            conflicts=conflicts,
            spec_drift_warnings=spec_drift_warnings,
            domain_id=domain_id,
        )
        g2_arch_mermaid = _build_architecture_mermaid(
            code_slices=hydrated_slices,
            citations=supporting_doc_citations or [],
            side_effects=g2_side_effects_matrix,
            ast_edges=g2_ast_edges,
            symbols_by_id=g2_symbols_by_id,
        )
        pack = ImplementationContextPack(
            trace_id=active_trace_id,
            domain_id=domain_id,
            user_task=user_prompt,
            architectural_execution_plan=plan,
            doc_vs_code_conflicts_detected=conflicts,
            code_slices=hydrated_slices,
            supporting_doc_citations=supporting_doc_citations or [],
            domain_knowledge_brief=None,
            preflight_report=final_report,
            local_tokens_consumed=local_tokens_consumed,
            pack_token_count=est_pack_tokens,
            query_facets=pack_facets,
            missing_or_unverified_aspects=pack_missing,
            completeness_ratio=pack_completeness,
            synthesis_mode=g2_synth_mode,
            graph_executed="graph_2_deep_mapreduce",
            complexity_tier="uncapped_mapreduce",
            effective_token_budget=None,
            session_id=session_id,
            commit_drift_warnings=commit_drift_warnings,
            spec_drift_warnings=spec_drift_warnings,
            side_effects=g2_side_effects_matrix,
            architecture_mermaid=g2_arch_mermaid,
            stage_confidences=stage_confidences,
            stage_traces=[s1_trace, s2_trace, s3_trace, s4_pass_trace],
        )
        if on_stage_event is not None:
            total_ms = max(1, int((time.perf_counter() - dag_t0) * 1000))
            for stage_payload in (
                {
                    "event_type": "stage_update",
                    "stage": 2,
                    "stage_name": s2_trace.stage_name,
                    "status": "completed",
                    "details": s2_trace.summary,
                    "confidence": stage_confidences[1].model_dump(),
                    "stage_trace": s2_trace.model_dump(),
                },
                {
                    "event_type": "stage_update",
                    "stage": 3,
                    "stage_name": s3_trace.stage_name,
                    "status": "completed",
                    "details": s3_trace.summary,
                    "confidence": stage_confidences[2].model_dump(),
                    "stage_trace": s3_trace.model_dump(),
                },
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
                },
            ):
                on_stage_event(stage_payload)
        run_ctx["result"] = pack
