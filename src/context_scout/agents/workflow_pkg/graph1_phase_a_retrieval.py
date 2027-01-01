"""Graph 1 Phase A mixin: Stage 2 retrieval, AST localization, slicing, and Stage 3 synthesis."""

from __future__ import annotations

import logging
import time
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, Literal

from context_scout.agents.intent_router import (
    QueryIntentClassifier,
    QueryIntentMode,
    QueryPlan,
    SourceFilter,
)
from context_scout.agents.llm_backend import (
    AdapterRouter,
    GPUOverloadError,
    GPUPriorityClass,
    LLMBackendSPI,
)
from context_scout.agents.preflight_gate import (
    BoundGraphRepository,
)
from context_scout.agents.workflow_pkg.local_gemma_client import LocalGemmaClient
from context_scout.agents.workflow_pkg.models_and_parsing import (
    _hydrate_missing_files_for_paths,
    _resolve_code_pointer_against_candidates,
)
from context_scout.agents.workflow_pkg.side_effects_and_mermaid import (
    _snap_python_ast_pointer_bounds,
)
from context_scout.agents.workflow_pkg.stage_citations_and_budget import (
    _build_retrieval_hit_traces,
    _compute_effective_retrieval_scores,
    _extract_hybrid_doc_citations,
)
from context_scout.agents.workflow_pkg.stage_traces_and_search import (
    _build_domain_brief_from_citations,
    _detect_pack_conflicts,
    _stage2_details,
    _stage3_details,
)
from context_scout.ast_engine.dependency_expander import ASTDependencyExpander
from context_scout.ast_engine.deterministic_slicer import DeterministicSlicer
from context_scout.db.repositories import (
    CalibratedRankedSearchHit,
    CodeFileRecord,
    DocChunkRecord,
)
from context_scout.retrieval.reranker import (
    DomainGlossary,
    RerankCandidate,
)
from context_scout.schemas.contracts import (
    CodeSlicePointer,
    DocCitationSpan,
    DomainKnowledgeBrief,
    DomainPackManifest,
    DomainProbeTrace,
    ModificationIntent,
    PrincipalContext,
    StageConfidence,
    StageExecutionTrace,
    VerbatimCodeSlice,
)

logger = logging.getLogger(__name__)


class Graph1RetrievalMixin:
    """Executes Graph 1 Stage 2 retrieval/slicing and Stage 3 synthesis before PreFlight gate."""

    if TYPE_CHECKING:
        repo: Any
        slicer: DeterministicSlicer
        expander: ASTDependencyExpander
        validator: Any
        local_client: LocalGemmaClient
        adapter_router: AdapterRouter
        gpu_quota_manager: Any
        reranker: Any
        llm_backend: LLMBackendSPI | None

        def _coalesce_and_enrich_target_file_slices(
            self, hydrated_slices: list[VerbatimCodeSlice], *args: Any, **kwargs: Any
        ) -> list[VerbatimCodeSlice]: ...

    def _execute_graph1_phase_a(self, run_ctx: dict[str, Any]) -> dict[str, Any]:
        effective_query: str = run_ctx["effective_query"]
        principal: PrincipalContext = run_ctx["principal"]
        domain_id: str = run_ctx["domain_id"]
        normalized_rrf_score: float | None = run_ctx["normalized_rrf_score"]
        filtered_doc_chunks = run_ctx["filtered_doc_chunks"]
        s1_raw_chunks: list[DocChunkRecord] = run_ctx["s1_raw_chunks"]
        supporting_doc_citations: list[DocCitationSpan] | None = run_ctx["supporting_doc_citations"]
        on_stage_event = run_ctx["on_stage_event"]
        source_filter: SourceFilter = run_ctx["source_filter"]
        manifest: DomainPackManifest = run_ctx["manifest"]
        domain_plugin = run_ctx["domain_plugin"]
        run_bound_repo: BoundGraphRepository = run_ctx["run_bound_repo"]
        doc_bound_repo = run_ctx["doc_bound_repo"]
        visible_files: list[CodeFileRecord] = run_ctx["visible_files"]
        glossary: DomainGlossary | None = run_ctx.get("glossary")
        query_plan: QueryPlan = run_ctx["query_plan"]

        route_decision = self.adapter_router.route(
            domain_id,
            principal,
            manifest=manifest,
            verify_weights=True,
        )
        gpu_degraded = bool(run_ctx.get("force_gpu_degraded")) or bool(
            self.local_client.simulate_gpu_overload
        )
        s2_t0 = float(run_ctx.get("s2_t0") or time.perf_counter())
        max_rerank_score: float | None = None

        def _rerank_doc_pool(pool: list[DocChunkRecord]) -> list[DocChunkRecord]:
            nonlocal max_rerank_score
            if len(pool) <= 1 or bool(run_ctx.get("pre_retrieved_already_ranked")):
                return list(pool)
            doc_hit_scores: dict[str, float] = {}
            for hit in [*run_ctx.get("g1_p3_doc_hits", []), *run_ctx.get("g1_p4_doc_hits", [])]:
                doc_hit_scores[str(hit.item_id)] = max(
                    doc_hit_scores.get(str(hit.item_id), 0.0),
                    float(hit.calibrated_score),
                )
            cands = []
            for c in pool:
                pub_dt = getattr(c, "published_date", None)
                cands.append(
                    RerankCandidate(
                        candidate_id=str(c.chunk_id),
                        text=c.verbatim_content,
                        title=f"{c.doc_title} {c.section_heading}".strip(),
                        prior_score=doc_hit_scores.get(str(c.chunk_id), 0.35),
                        authority_weight=float(getattr(c, "authority_weight", 1.0)),
                        is_stale=bool(getattr(c, "is_stale", False)),
                        published_ordinal=(pub_dt.toordinal() if pub_dt is not None else 0),
                    )
                )
            reranked = self.reranker.rerank(effective_query, cands, glossary=glossary)
            if reranked and getattr(self.reranker, "provider_name", "local") != "local":
                top_rr = float(reranked[0].rerank_score)
                max_rerank_score = (
                    top_rr if max_rerank_score is None else max(max_rerank_score, top_rr)
                )
            by_id = {str(c.chunk_id): c for c in pool}
            ordered = [by_id[r.candidate_id] for r in reranked if r.candidate_id in by_id]
            seen_ordered = {str(c.chunk_id) for c in ordered}
            ordered.extend(c for c in pool if str(c.chunk_id) not in seen_ordered)
            return ordered

        merged_doc_pool: list[DocChunkRecord] = []
        seen_doc_ids: set[str] = set()
        for chk in [
            *s1_raw_chunks,
            *run_ctx.get("g1_p3_docs", []),
            *run_ctx.get("g1_p4_docs", []),
        ]:
            cid = str(chk.chunk_id)
            if cid not in seen_doc_ids:
                seen_doc_ids.add(cid)
                merged_doc_pool.append(chk)
        reranked_s1_docs = _rerank_doc_pool(merged_doc_pool)

        def _get_doc_candidates_for_domain(target_doc_domain: str) -> list[DocChunkRecord]:
            if isinstance(filtered_doc_chunks, list):
                return _rerank_doc_pool(list(filtered_doc_chunks))
            domain_reranked = [
                c
                for c in reranked_s1_docs
                if getattr(c, "domain_id", target_doc_domain) == target_doc_domain
            ]
            if domain_reranked and len(domain_reranked) < 100:
                return domain_reranked
            searched = doc_bound_repo.search_visible_doc_chunks(
                principal=principal,
                domain_id=target_doc_domain,
                query_text=effective_query,
                limit=20,
            )
            return _rerank_doc_pool(searched)

        synth_retrieved_chunks: list[DocChunkRecord] = []
        synth_doc_scores: dict[str, float] = {}

        def _synth_domain_brief(target_doc_domain: str) -> DomainKnowledgeBrief | None:
            nonlocal gpu_degraded, synth_retrieved_chunks, synth_doc_scores
            pre_chunks: list[DocChunkRecord] | None = None
            is_live_synthesis = not self.local_client.offline_mode and (
                self.local_client.use_live_mlx or self.local_client.is_online()
            )
            if isinstance(filtered_doc_chunks, list):
                pre_chunks = _rerank_doc_pool(list(filtered_doc_chunks))
            elif (
                not is_live_synthesis
                and len(query_plan.facets) < 2
                and not query_plan.is_acronym_query
                and reranked_s1_docs
            ):
                matching_pre = [
                    c
                    for c in reranked_s1_docs
                    if getattr(c, "domain_id", target_doc_domain) == target_doc_domain
                    and not getattr(c, "is_stale", False)
                ]
                if matching_pre:
                    pre_chunks = matching_pre

            if not gpu_degraded:
                try:
                    call_telemetry: dict[str, Any] = {}
                    with self.gpu_quota_manager.lease(
                        principal,
                        priority=GPUPriorityClass.P0,
                        estimated_tokens=512,
                    ):
                        kb = self.local_client.generate_domain_knowledge_brief(
                            user_prompt=effective_query,
                            domain_id=target_doc_domain,
                            repo=doc_bound_repo,
                            principal=principal,
                            pre_retrieved_chunks=pre_chunks,
                            pre_retrieved_doc_scores=run_ctx.get("pre_retrieved_doc_scores"),
                            multi_doc_mode=run_ctx.get("multi_doc_mode"),
                            priority=GPUPriorityClass.P0,
                            reranker=self.reranker,
                            _out_retrieval_telemetry=call_telemetry,
                        )
                    synth_retrieved_chunks = [
                        c
                        for c in list(call_telemetry.get("retrieved_chunks") or [])
                        if c.tenant_id == principal.tenant_id
                    ]
                    synth_doc_scores = dict(
                        (kb.retriever_doc_scores if kb is not None else None)
                        or call_telemetry.get("doc_scores")
                        or {}
                    )
                    if self.local_client._gpu_degraded_reason is not None:
                        gpu_degraded = True
                    if kb is not None and gpu_degraded:
                        kb = kb.model_copy(
                            update={"synthesis_mode": "degraded_extractive_reranked"}
                        )
                    return kb
                except GPUOverloadError as exc:
                    gpu_degraded = True
                    logger.warning(
                        "GPU P0 lease overloaded during brief synthesis (%s): %s",
                        exc.scope,
                        exc,
                    )

            cand_docs = pre_chunks or _get_doc_candidates_for_domain(target_doc_domain)
            if not cand_docs:
                return None
            extracted = _extract_hybrid_doc_citations(
                user_prompt=effective_query,
                doc_chunks=cand_docs,
                slicer=self.slicer,
                validator=self.validator,
                min_hits_override=1,
            )
            if not extracted:
                return None
            kb = _build_domain_brief_from_citations(
                user_prompt=effective_query,
                domain_id=target_doc_domain,
                citations=extracted,
                chunks_by_id={str(c.chunk_id): c for c in cand_docs},
            )
            return kb.model_copy(update={"synthesis_mode": "degraded_extractive_reranked"})

        def _synth_code_pointers(
            target_prompt: str,
            *,
            bounce_back_feedback: str | None = None,
        ) -> list[CodeSlicePointer]:
            nonlocal gpu_degraded
            if not gpu_degraded:
                try:
                    with self.gpu_quota_manager.lease(
                        principal,
                        priority=GPUPriorityClass.P0,
                        estimated_tokens=512,
                    ):
                        ptrs = self.local_client.generate_code_pointers(
                            user_prompt=target_prompt,
                            domain_id=domain_id,
                            repo=run_bound_repo,
                            principal=principal,
                            bounce_back_feedback=bounce_back_feedback,
                            priority=GPUPriorityClass.P0,
                        )
                    if self.local_client._gpu_degraded_reason is not None:
                        gpu_degraded = True
                    return ptrs
                except GPUOverloadError as exc:
                    gpu_degraded = True
                    logger.warning(
                        "GPU P0 lease overloaded during pointer synthesis (%s): %s",
                        exc.scope,
                        exc,
                    )

            return self.local_client._deterministic_code_pointers_fallback(
                user_prompt=target_prompt,
                domain_id=domain_id,
                repo=run_bound_repo,
                principal=principal,
                bounce_back_feedback=bounce_back_feedback,
            )

        # =====================================================================
        # Stage 2: MCP Read Exploration, AST Localization, & Slicing
        # =====================================================================
        prompt_l = effective_query.lower()
        has_code_indicators = any(
            ext in prompt_l
            for ext in (
                ".py",
                ".ts",
                ".tsx",
                ".js",
                ".jsx",
                ".sql",
                ".yaml",
                ".yml",
                ".tf",
                ".go",
                ".rs",
                ".java",
                "`",
            )
        ) or any(
            kw in prompt_l
            for kw in (
                "code",
                "codebase",
                "file",
                "class",
                "method",
                "function",
                "refactor",
                "module",
                "symbol",
                "bindings",
            )
        )
        auto_research_route = (
            source_filter != "code"
            and domain_plugin is not None
            and not has_code_indicators
            and domain_plugin.should_auto_route_research(
                effective_query, domain_id, allowed_scopes=principal.allowed_scopes
            )
        )
        research_domain_id = (
            domain_plugin.get_role_domain_ids().get("research", domain_id)
            if domain_plugin is not None
            else domain_id
        )

        has_visible_code = bool(visible_files)
        has_visible_docs = (
            bool(reranked_s1_docs)
            or bool(supporting_doc_citations)
            or int(run_ctx.get("visible_chunks_s1", 0)) > 0
        )
        if (
            not has_visible_docs
            and research_domain_id != domain_id
            and (
                doc_bound_repo.has_visible_doc_chunks(principal, research_domain_id)
                if hasattr(doc_bound_repo, "has_visible_doc_chunks")
                else bool(doc_bound_repo.list_visible_doc_chunks(principal, research_domain_id))
            )
        ):
            has_visible_docs = True
        intent_decision = QueryIntentClassifier.classify(
            effective_query,
            source_filter=source_filter,
            has_visible_code=has_visible_code,
            has_visible_docs=has_visible_docs,
        )

        is_doc_domain = (
            manifest.output_contract == "DomainKnowledgeBrief"
            or (
                manifest.authority_rules.primary_truth_source == "document" and not has_visible_code
            )
            or (domain_plugin is not None and domain_plugin.is_research_domain(domain_id))
            or auto_research_route
        )
        used_research_domain = False
        domain_knowledge_brief: DomainKnowledgeBrief | None = None
        candidate_pointers: list[CodeSlicePointer] = []

        if intent_decision.mode == QueryIntentMode.PURE_DOCUMENTATION:
            candidate_pointers = []
            explicit_doc_abstention = False
            if is_doc_domain:
                doc_domain = research_domain_id if auto_research_route else domain_id
                domain_knowledge_brief = _synth_domain_brief(doc_domain)
                if domain_knowledge_brief is not None and domain_knowledge_brief.verified_citations:
                    supporting_doc_citations = list(domain_knowledge_brief.verified_citations)
                elif (
                    domain_knowledge_brief is not None
                    and domain_knowledge_brief.sufficiency_verdict == "insufficient"
                ):
                    explicit_doc_abstention = True
                    supporting_doc_citations = []
                else:
                    domain_knowledge_brief = None
                    supporting_doc_citations = supporting_doc_citations or []

            if not supporting_doc_citations and not explicit_doc_abstention:
                candidate_doc_chunks = _get_doc_candidates_for_domain(domain_id)
                if candidate_doc_chunks:
                    extracted_cits = _extract_hybrid_doc_citations(
                        user_prompt=effective_query,
                        doc_chunks=candidate_doc_chunks,
                        slicer=self.slicer,
                        validator=self.validator,
                        min_hits_override=1,
                    )
                    if extracted_cits:
                        supporting_doc_citations = extracted_cits
                        chunks_by_id = {str(c.chunk_id): c for c in candidate_doc_chunks}
                        domain_knowledge_brief = _build_domain_brief_from_citations(
                            user_prompt=effective_query,
                            domain_id=domain_id,
                            citations=extracted_cits,
                            chunks_by_id=chunks_by_id,
                        )
            elif domain_knowledge_brief is None and supporting_doc_citations:
                chunks_by_id = {str(c.chunk_id): c for c in reranked_s1_docs}
                domain_knowledge_brief = _build_domain_brief_from_citations(
                    user_prompt=effective_query,
                    domain_id=domain_id,
                    citations=supporting_doc_citations,
                    chunks_by_id=chunks_by_id,
                )

            if (
                not supporting_doc_citations
                and not explicit_doc_abstention
                and not is_doc_domain
                and research_domain_id != domain_id
            ):
                domain_knowledge_brief = _synth_domain_brief(research_domain_id)
                if domain_knowledge_brief is not None and (
                    domain_knowledge_brief.verified_citations
                    or domain_knowledge_brief.sufficiency_verdict == "insufficient"
                ):
                    used_research_domain = True
                    supporting_doc_citations = list(domain_knowledge_brief.verified_citations)
        elif is_doc_domain and source_filter != "code":
            doc_domain = research_domain_id if auto_research_route else domain_id
            domain_knowledge_brief = _synth_domain_brief(doc_domain)
            explicit_doc_abstention = False
            if domain_knowledge_brief is not None and domain_knowledge_brief.verified_citations:
                supporting_doc_citations = list(domain_knowledge_brief.verified_citations)
            elif (
                domain_knowledge_brief is not None
                and domain_knowledge_brief.sufficiency_verdict == "insufficient"
            ):
                explicit_doc_abstention = True
                supporting_doc_citations = []
            else:
                domain_knowledge_brief = None
                supporting_doc_citations = supporting_doc_citations or []
            if not supporting_doc_citations and not explicit_doc_abstention:
                candidate_doc_chunks = _get_doc_candidates_for_domain(domain_id)
                if candidate_doc_chunks:
                    extracted_cits = _extract_hybrid_doc_citations(
                        user_prompt=effective_query,
                        doc_chunks=candidate_doc_chunks,
                        slicer=self.slicer,
                        validator=self.validator,
                        min_hits_override=1,
                    )
                    if extracted_cits:
                        supporting_doc_citations = extracted_cits
                        chunks_by_id = {str(c.chunk_id): c for c in candidate_doc_chunks}
                        domain_knowledge_brief = _build_domain_brief_from_citations(
                            user_prompt=effective_query,
                            domain_id=domain_id,
                            citations=extracted_cits,
                            chunks_by_id=chunks_by_id,
                        )
            candidate_pointers = []
        else:
            if source_filter == "code":
                supporting_doc_citations = []
            candidate_pointers = _synth_code_pointers(effective_query)
            zoekt_paths: list[str] = list(run_ctx.get("g1_zoekt_paths", []))
            if candidate_pointers and zoekt_paths:
                zoekt_rank = {p: idx for idx, p in enumerate(zoekt_paths)}
                candidate_pointers = sorted(
                    candidate_pointers,
                    key=lambda ptr: (
                        0 if ptr.modification_intent == ModificationIntent.MODIFY_TARGET else 1,
                        zoekt_rank.get(ptr.file_path, len(zoekt_rank)),
                    ),
                )
            if (
                intent_decision.mode == QueryIntentMode.HYBRID_CODE_AND_DOCS
                and source_filter != "code"
                and candidate_pointers
                and supporting_doc_citations is None
                and reranked_s1_docs
            ):
                candidate_doc_chunks = (
                    reranked_s1_docs
                    if isinstance(filtered_doc_chunks, list) or len(reranked_s1_docs) < 100
                    else _rerank_doc_pool(
                        doc_bound_repo.search_visible_doc_chunks(
                            principal=principal,
                            domain_id=domain_id,
                            query_text=effective_query,
                            limit=10,
                        )
                    )
                )
                hybrid_cits = _extract_hybrid_doc_citations(
                    user_prompt=effective_query,
                    doc_chunks=candidate_doc_chunks,
                    slicer=self.slicer,
                    validator=self.validator,
                )
                if hybrid_cits:
                    supporting_doc_citations = hybrid_cits
                    chunks_by_id = {str(c.chunk_id): c for c in candidate_doc_chunks}
                    domain_knowledge_brief = _build_domain_brief_from_citations(
                        user_prompt=effective_query,
                        domain_id=domain_id,
                        citations=hybrid_cits,
                        chunks_by_id=chunks_by_id,
                    )

        if not reranked_s1_docs and synth_retrieved_chunks:
            reranked_s1_docs = list(synth_retrieved_chunks)

        stage2_hits: list[CalibratedRankedSearchHit] = []
        if supporting_doc_citations or is_doc_domain:
            if auto_research_route or used_research_domain:
                stage2_hits.extend(run_ctx.get("g1_p3_research_doc_hits", []))
            else:
                stage2_hits.extend(run_ctx.get("g1_p3_doc_hits", []))
            stage2_hits.extend(run_ctx.get("g1_p4_doc_hits", []))
            if (
                not stage2_hits
                and reranked_s1_docs
                and bool(run_ctx.get("bypass_redundant_doc_sql"))
            ):
                for idx, chk in enumerate(reranked_s1_docs[:12]):
                    raw_sc = float(
                        synth_doc_scores.get(chk.doc_id, 0.78 if supporting_doc_citations else 0.0)
                    )
                    cal_sc = round(
                        min(
                            1.0,
                            max(0.0, raw_sc if raw_sc <= 1.0 else (raw_sc / (1.0 + raw_sc))),
                        ),
                        4,
                    )
                    stage2_hits.append(
                        CalibratedRankedSearchHit(
                            item_id=chk.chunk_id,
                            qualified_name_or_title=chk.doc_title,
                            normalized_rrf_score=cal_sc,
                            trigram_rank=None,
                            bm25_rank=idx + 1,
                            vector_rank=idx + 1,
                            calibrated_score=cal_sc,
                            domain_id=chk.domain_id,
                        )
                    )
        if candidate_pointers:
            stage2_hits.extend(run_ctx.get("g1_p2_sym_hits", []))

        active_doc_domain = (
            research_domain_id if (auto_research_route or used_research_domain) else domain_id
        )
        s2_comp_prelim = (
            domain_knowledge_brief.completeness_ratio
            if domain_knowledge_brief is not None
            else (1.0 if (candidate_pointers or supporting_doc_citations) else 0.0)
        )
        effective_rrf_score, calibrated_retrieval_score = _compute_effective_retrieval_scores(
            explicit_score=normalized_rrf_score,
            retrieval_hits=stage2_hits,
            hydrated_slices=[],
            citations=supporting_doc_citations or [],
            completeness_ratio=s2_comp_prelim,
        )
        if (
            normalized_rrf_score is None
            and reranked_s1_docs
            and (supporting_doc_citations or run_ctx.get("glossary_exp") is not None)
            and run_ctx.get("glossary_exp") is not None
            and run_ctx["glossary_exp"].added_synonyms
        ):
            top_rerank = self.reranker.rerank(
                effective_query,
                [
                    RerankCandidate(
                        candidate_id=str(c.chunk_id),
                        text=c.verbatim_content,
                        title=f"{c.doc_title} {c.section_heading}",
                        prior_score=calibrated_retrieval_score,
                        authority_weight=float(getattr(c, "authority_weight", 1.0)),
                        is_stale=bool(getattr(c, "is_stale", False)),
                    )
                    for c in reranked_s1_docs[:4]
                ],
                top_k=1,
                glossary=glossary,
            )
            if top_rerank and top_rerank[0].rerank_score >= 0.45:
                calibrated_retrieval_score = round(
                    max(calibrated_retrieval_score, top_rerank[0].calibrated_score), 4
                )
        if (
            normalized_rrf_score is None
            and max_rerank_score is not None
            and max_rerank_score >= 0.60
        ):
            calibrated_retrieval_score = round(max(calibrated_retrieval_score, max_rerank_score), 4)
        if normalized_rrf_score is None and candidate_pointers and not stage2_hits:
            effective_rrf_score = 0.72
            calibrated_retrieval_score = 0.72

        s2_modality: Literal["code", "document", "issues"] = (
            "document" if (supporting_doc_citations and not candidate_pointers) else "code"
        )
        s2_hit_traces = _build_retrieval_hit_traces(
            stage2_hits,
            domain_id=active_doc_domain if supporting_doc_citations else domain_id,
            modality=s2_modality,
        )
        s2_probe_trace = DomainProbeTrace(
            domain_id=domain_id,
            display_name=manifest.display_name,
            authorized=True,
            probed_hits=len(stage2_hits),
            accepted_hits=sum(1 for t in s2_hit_traces if t.accepted),
            rejected_hits=sum(1 for t in s2_hit_traces if not t.accepted),
            max_cosine_similarity=round(
                max((h.cosine_similarity for h in stage2_hits), default=0.0), 4
            ),
            max_calibrated_score=round(calibrated_retrieval_score, 4),
            selected=bool(candidate_pointers or supporting_doc_citations),
            selection_reason=f"Target domain '{domain_id}' probed (router={route_decision.reason})",
            top_hits=s2_hit_traces,
        )

        s2_ms = max(1, int((time.perf_counter() - s2_t0) * 1000))
        s2_trace = StageExecutionTrace(
            stage=2,
            stage_name="Stage 2: Multi-Domain Hybrid Retrieval & AST Closure",
            status="completed",
            elapsed_ms=float(s2_ms),
            summary=(
                f"Calibrated score {calibrated_retrieval_score:.3f}; "
                f"{len(candidate_pointers)} pointer(s), "
                f"{len(supporting_doc_citations or [])} citation(s)."
            ),
            target_domains=[domain_id],
            domain_probes=[s2_probe_trace],
        )
        if on_stage_event is not None:
            model_label = route_decision.base_model_id.split("/")[-1]
            adapter_label = (
                route_decision.lora_adapter_id
                if route_decision.routed_to_lora and route_decision.lora_adapter_id
                else f"base_gemma4 ({route_decision.reason})"
            )
            s2_has_hits = bool(candidate_pointers or supporting_doc_citations)
            s2_comp = (
                domain_knowledge_brief.completeness_ratio
                if domain_knowledge_brief is not None
                else (1.0 if s2_has_hits else 0.0)
            )
            s2_conf = StageConfidence.from_score(
                stage=2,
                stage_name="Stage 2: Federated Retrieval",
                score=(
                    (0.45 * calibrated_retrieval_score + 0.40 * s2_comp + 0.15)
                    if s2_has_hits
                    else min(0.20, 0.20 * calibrated_retrieval_score)
                ),
                signals={
                    "normalized_rrf": round(effective_rrf_score, 4),
                    "calibrated_score": round(calibrated_retrieval_score, 4),
                    "pointers_count": len(candidate_pointers),
                    "citations_count": len(supporting_doc_citations or []),
                    "completeness_ratio": round(s2_comp, 4),
                },
                summary=(
                    f"Retrieved {len(candidate_pointers)} pointer(s) and "
                    f"{len(supporting_doc_citations or [])} citation(s)."
                ),
            )
            on_stage_event(
                {
                    "event_type": "stage_update",
                    "stage": 2,
                    "stage_name": "Stage 2: Multi-Domain Hybrid Retrieval & AST Closure",
                    "status": "completed",
                    "details": _stage2_details(
                        model_label=model_label,
                        adapter_id=adapter_label,
                        pointers_count=len(candidate_pointers),
                        citations_count=len(supporting_doc_citations or []),
                        elapsed_ms=s2_ms,
                    ),
                    "confidence": s2_conf.model_dump(),
                    "stage_trace": s2_trace.model_dump(),
                }
            )

        s3_t0 = time.perf_counter()
        bound_repo = run_bound_repo
        overlay_files_by_path: dict[str, CodeFileRecord] = dict(
            run_ctx.get("overlay_files_by_path") or {}
        )
        branch_snapshot = run_ctx.get("branch_snapshot")
        branch_deltas = list(run_ctx.get("branch_deltas") or [])

        if branch_snapshot is not None and branch_deltas and overlay_files_by_path:
            existing_ptr_keys = {(p.file_path, p.qualified_symbol) for p in candidate_pointers}
            overlay_ptrs: list[CodeSlicePointer] = []
            mr_label = (
                f"!{branch_snapshot.mr_iid}"
                if getattr(branch_snapshot, "mr_iid", None)
                else str(getattr(branch_snapshot, "ref_name", "overlay"))
            )
            for delta in branch_deltas:
                ov_file = overlay_files_by_path.get(delta.file_path)
                if ov_file is None:
                    continue
                syms_j = list(getattr(delta, "symbols_json", None) or [])
                first_sym = syms_j[0] if syms_j and isinstance(syms_j[0], Mapping) else None
                sym_name = (
                    str(first_sym.get("qualified_name") or first_sym.get("name") or "")
                    if first_sym is not None
                    else ""
                ) or delta.file_path
                if (delta.file_path, sym_name) in existing_ptr_keys:
                    continue
                s_line = max(1, int(first_sym.get("start_line", 1))) if first_sym else 1
                e_line = (
                    max(
                        s_line,
                        min(int(first_sym.get("end_line", ov_file.line_count)), ov_file.line_count),
                    )
                    if first_sym
                    else min(ov_file.line_count, 80)
                )
                overlay_ptrs.append(
                    CodeSlicePointer(
                        repo_name=ov_file.repo_name,
                        file_path=ov_file.file_path,
                        start_line=s_line,
                        end_line=max(s_line, e_line),
                        qualified_symbol=sym_name,
                        selection_reason=(
                            f"[MR Overlay {mr_label} ({delta.change_type})] "
                            f"CoW working-tree diff slice on {branch_snapshot.ref_name}"
                        ),
                        modification_intent=ModificationIntent.MODIFY_TARGET,
                    )
                )
            if overlay_ptrs:
                candidate_pointers = [*overlay_ptrs, *candidate_pointers]

        pointer_paths = list({p.file_path for p in candidate_pointers})
        targeted_files = (
            bound_repo.get_code_files_by_paths(principal, domain_id, pointer_paths)
            if pointer_paths
            else []
        )
        files_by_path: dict[str, CodeFileRecord] = {
            f.file_path: f for f in [*visible_files, *targeted_files]
        }
        # Overlay working-tree files strictly supersede base HEAD files during MR branch queries.
        files_by_path.update(overlay_files_by_path)

        visible_symbols = (
            bound_repo.list_visible_ast_symbols(principal, domain_id)
            if (candidate_pointers or visible_files)
            else []
        )
        hydrated_slices: list[VerbatimCodeSlice] = []
        unresolved_pointers: list[CodeSlicePointer] = []
        for ptr in candidate_pointers:
            effective_ptr = ptr
            file_rec = files_by_path.get(effective_ptr.file_path)
            if file_rec is None:
                resolved_ptr = _resolve_code_pointer_against_candidates(
                    effective_ptr,
                    candidate_files=files_by_path,
                    candidate_symbols=visible_symbols,
                )
                if resolved_ptr is not None:
                    effective_ptr = resolved_ptr
                    file_rec = files_by_path.get(effective_ptr.file_path)
            if file_rec is not None:
                try:
                    snapped_ptr = _snap_python_ast_pointer_bounds(effective_ptr, file_rec)
                    slice_item = self.slicer.slice_pointer(
                        pointer=snapped_ptr,
                        file_record=file_rec,
                        auto_expanded_by_ast=False,
                    )
                    hydrated_slices.append(slice_item)
                except Exception as e:
                    unresolved_pointers.append(effective_ptr)
                    logger.warning(
                        "Could not hydrate pointer %s: %s", effective_ptr.qualified_symbol, e
                    )
            else:
                unresolved_pointers.append(effective_ptr)
                logger.warning(
                    "Skipping unhydratable code pointer %s (%s): file not visible in repository.",
                    effective_ptr.qualified_symbol,
                    effective_ptr.file_path,
                )
        for slice_item in list(hydrated_slices):
            if slice_item.modification_intent == ModificationIntent.MODIFY_TARGET:
                pushed_syms = bound_repo.search_visible_ast_symbols(
                    principal, domain_id, slice_item.qualified_symbol, limit=10
                )
                sym_rec = next(
                    (
                        s
                        for s in [*pushed_syms, *visible_symbols]
                        if s.qualified_name == slice_item.qualified_symbol
                    ),
                    None,
                )
                if sym_rec is None and (pushed_syms or visible_symbols):
                    from context_scout.ast_engine.symbol_ranker import (
                        RankableEdge,
                        RankableSymbol,
                        rank_symbols_with_full_signals,
                    )

                    cand_pool = list(
                        {str(s.symbol_id): s for s in [*pushed_syms, *visible_symbols]}.values()
                    )
                    file_path_by_id = {
                        str(f_rec.file_id): f_rec.file_path
                        for f_rec in files_by_path.values()
                        if getattr(f_rec, "file_id", None) is not None
                    }
                    file_scores_wf: dict[str, float] = {slice_item.file_path: 10.0}
                    syms_by_file_wf: dict[str, list[RankableSymbol]] = {}
                    by_sid_wf: dict[str, Any] = {}
                    for s in cand_pool:
                        sid = str(s.symbol_id)
                        by_sid_wf[sid] = s
                        s_fid = getattr(s, "file_id", None)
                        fp = str(
                            getattr(s, "file_path", "")
                            or (file_path_by_id.get(str(s_fid), "") if s_fid is not None else "")
                            or slice_item.file_path
                        )
                        file_scores_wf.setdefault(fp, 1.0)
                        syms_by_file_wf.setdefault(fp, []).append(
                            RankableSymbol(
                                symbol_id=sid,
                                short_name=s.qualified_name.split("::")[-1].split(".")[-1],
                                qualified_name=s.qualified_name,
                                kind=str(getattr(s, "symbol_kind", "function")),
                                file_path=fp,
                                start_line=int(s.start_line),
                                end_line=int(s.end_line),
                                signature=str(getattr(s, "signature_skeleton", "") or ""),
                                docstring=str(getattr(s, "contextual_summary", "") or ""),
                            )
                        )
                    wf_edges: list[RankableEdge] = []
                    if hasattr(bound_repo, "list_visible_ast_edges_for_symbols"):
                        try:
                            for edge_rec in bound_repo.list_visible_ast_edges_for_symbols(
                                principal, domain_id, [s.symbol_id for s in cand_pool[:40]]
                            ):
                                wf_edges.append(
                                    RankableEdge(
                                        source_id=str(edge_rec.source_symbol_id),
                                        target_id=str(edge_rec.target_symbol_id),
                                        edge_kind=str(edge_rec.edge_kind),
                                    )
                                )
                        except Exception as exc:
                            logger.debug(
                                "AST edge lookup skipped during workflow symbol ranking: %s",
                                exc,
                            )
                            wf_edges = []
                    wf_file_contents = {
                        fp: str(getattr(f_rec, "raw_content", "") or "")
                        for fp, f_rec in files_by_path.items()
                        if getattr(f_rec, "raw_content", "")
                    }
                    ranked_wf = rank_symbols_with_full_signals(
                        file_scores=file_scores_wf,
                        symbols_by_file=syms_by_file_wf,
                        edges=wf_edges,
                        query=effective_query,
                        query_terms=[slice_item.qualified_symbol, effective_query],
                        file_contents=wf_file_contents,
                        matched_lines_by_file={
                            slice_item.file_path: [(int(slice_item.start_line), 4.0)]
                        },
                        include_classes=True,
                        max_results=1,
                    )
                    if ranked_wf and ranked_wf[0].symbol_id in by_sid_wf:
                        sym_rec = by_sid_wf[ranked_wf[0].symbol_id]
                if sym_rec is not None:
                    exp_result = self.expander.expand_1hop(
                        focus_symbol=sym_rec,
                        repo=bound_repo,
                        principal=principal,
                        domain_id=domain_id,
                    )
                    exp_pointers = (
                        exp_result.imported_type_slices
                        + exp_result.caller_slices
                        + exp_result.test_fixture_slices
                    )
                    _hydrate_missing_files_for_paths(
                        bound_repo,
                        principal,
                        domain_id,
                        [p.file_path for p in exp_pointers],
                        files_by_path,
                    )
                    for auto_ptr in exp_pointers:
                        if not any(
                            s.file_path == auto_ptr.file_path
                            and s.qualified_symbol == auto_ptr.qualified_symbol
                            for s in hydrated_slices
                        ):
                            f_rec = files_by_path.get(auto_ptr.file_path)
                            if f_rec is not None:
                                try:
                                    snapped_auto = _snap_python_ast_pointer_bounds(auto_ptr, f_rec)
                                    hydrated_auto = self.slicer.slice_pointer(
                                        pointer=snapped_auto,
                                        file_record=f_rec,
                                        auto_expanded_by_ast=True,
                                    )
                                    hydrated_slices.append(hydrated_auto)
                                except Exception as exc:
                                    logger.debug(
                                        "Skipping auto-expanded slice %s (%s): %s",
                                        auto_ptr.file_path,
                                        type(exc).__name__,
                                        exc,
                                    )

        hydrated_slices = self._coalesce_and_enrich_target_file_slices(
            hydrated_slices=hydrated_slices,
            files_by_path=files_by_path,
            user_prompt=effective_query,
        )

        if intent_decision.mode == QueryIntentMode.PURE_DOCUMENTATION:
            hydrated_slices = []

        conflict_doc_chunks: list[DocChunkRecord] = list(reranked_s1_docs)
        if not conflict_doc_chunks and (auto_research_route or used_research_domain):
            conflict_doc_chunks = doc_bound_repo.search_visible_doc_chunks(
                principal, research_domain_id, effective_query, limit=20
            )
        conflicts = _detect_pack_conflicts(hydrated_slices, conflict_doc_chunks)

        s3_ms = max(1, int((time.perf_counter() - s3_t0) * 1000))
        s3_ast_count = sum(1 for s in hydrated_slices if s.auto_expanded_by_ast)
        s3_has_ctx = bool(hydrated_slices or supporting_doc_citations)
        if gpu_degraded:
            s3_mode: str = "degraded_extractive_reranked"
        elif domain_knowledge_brief is not None:
            s3_mode = domain_knowledge_brief.synthesis_mode
        elif hydrated_slices:
            s3_mode = "ast_extractive"
        else:
            s3_mode = "deterministic_extractive_fallback"
        s3_verdict: Literal["sufficient", "partial", "insufficient"] = (
            domain_knowledge_brief.sufficiency_verdict
            if domain_knowledge_brief is not None
            else ("sufficient" if s3_has_ctx else "insufficient")
        )
        s3_chunks_fed = (
            max(
                len(supporting_doc_citations or []),
                min(6, len(reranked_s1_docs or [])),
                int(getattr(self.local_client, "_last_chunks_fed", 0)),
            )
            if (supporting_doc_citations or domain_knowledge_brief is not None)
            else 0
        )
        s3_trace = StageExecutionTrace(
            stage=3,
            stage_name="Stage 3: Local Gemma-4 Synthesis & Facet Grounding",
            status="completed",
            elapsed_ms=float(s3_ms),
            summary=f"Mode={s3_mode}, sufficiency={s3_verdict}, AST 1-hop={s3_ast_count}.",
            ast_one_hop_count=s3_ast_count,
            model_id=route_decision.base_model_id,
            adapter_mode="qlora_adapter" if route_decision.routed_to_lora else "base_gemma4",
            chunks_fed=s3_chunks_fed,
            sufficiency_verdict=s3_verdict,
        )
        if on_stage_event is not None:
            s3_conf = StageConfidence.from_score(
                stage=3,
                stage_name="Stage 3: Synthesis & AST Closure",
                score=(0.88 if s3_mode == "ast_extractive" else 0.82) if s3_has_ctx else 0.0,
                signals={
                    "ast_closure_count": s3_ast_count,
                    "synthesis_mode": s3_mode,
                    "conflicts_count": len(conflicts),
                    "sufficiency_verdict": s3_verdict,
                },
                summary=f"Mode: {s3_mode}; AST closure slices: {s3_ast_count}.",
            )
            on_stage_event(
                {
                    "event_type": "stage_update",
                    "stage": 3,
                    "stage_name": "Stage 3: Local Gemma-4 Synthesis & Facet Grounding",
                    "status": "completed",
                    "details": _stage3_details(
                        slices=hydrated_slices,
                        citations_count=len(supporting_doc_citations or []),
                        conflicts_count=len(conflicts),
                        elapsed_ms=s3_ms,
                        budget_tokens=self.expander.max_expansion_token_budget,
                    ),
                    "confidence": s3_conf.model_dump(),
                    "stage_trace": s3_trace.model_dump(),
                }
            )

        return {
            "s2_t0": s2_t0,
            "route_decision": route_decision,
            "gpu_degraded": gpu_degraded,
            "auto_research_route": auto_research_route,
            "used_research_domain": used_research_domain,
            "research_domain_id": research_domain_id,
            "reranked_s1_docs": reranked_s1_docs,
            "stage2_hits": stage2_hits,
            "bound_repo": bound_repo,
            "visible_symbols": visible_symbols,
            "files_by_path": files_by_path,
            "overlay_files_by_path": overlay_files_by_path,
            "candidate_pointers": candidate_pointers,
            "hydrated_slices": hydrated_slices,
            "supporting_doc_citations": supporting_doc_citations,
            "domain_knowledge_brief": domain_knowledge_brief,
            "retriever_doc_scores": dict(synth_doc_scores),
            "conflicts": conflicts,
            "conflict_doc_chunks": conflict_doc_chunks,
            "s2_trace": s2_trace,
            "s3_trace": s3_trace,
            "intent_decision": intent_decision,
            "calibrated_retrieval_score": calibrated_retrieval_score,
            "cross_encoder_score": max_rerank_score,
            "effective_rrf_score": effective_rrf_score,
            "unresolved_pointers": unresolved_pointers,
            "_synth_code_pointers": _synth_code_pointers,
        }
