"""Federated multi-domain authorization probing & routing mixin."""

from __future__ import annotations

import concurrent.futures
import contextvars
import inspect
import logging
import math
import re
import time
import unicodedata
from collections.abc import Sequence
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any, Literal

from context_scout.agents.domain_registry import DomainRegistry
from context_scout.agents.intent_router import (
    QueryIntentClassifier,
    QueryIntentMode,
    SourceFilter,
    filter_doc_chunks_by_source,
    plan_query_with_llm,
)
from context_scout.agents.preflight_gate import (
    PROMPT_STOPWORDS,
    BoundGraphRepository,
)
from context_scout.agents.workflow_pkg.local_gemma_client import LocalGemmaClient
from context_scout.agents.workflow_pkg.models_and_parsing import (
    CALIBRATED_RELEVANCE_FLOOR,
    CONVERSATIONAL_AND_GENERIC_WORDS,
    _evaluate_query_domain_relevance,
)
from context_scout.agents.workflow_pkg.stage_citations_and_budget import (
    _build_preflight_ledger,
    _build_retrieval_hit_traces,
)
from context_scout.agents.workflow_pkg.stage_traces_and_search import (
    _compute_stage_confidences,
    _stage1_details,
    _stage4_failed_details,
)
from context_scout.db.repositories import (
    ASTSymbolRecord,
    CalibratedRankedSearchHit,
    CodeFileRecord,
    DocChunkRecord,
)
from context_scout.plugins.registry import PluginRegistry
from context_scout.retrieval.reranker import (
    RerankCandidate,
    RerankerProviderSPI,
)
from context_scout.schemas.contracts import (
    DomainPackManifest,
    DomainProbeTrace,
    ImplementationContextPack,
    InsufficientContextDiagnostic,
    PrincipalContext,
    StageExecutionTrace,
)
from context_scout.security.guardrails import (
    GuardrailProviderSPI,
    ShieldGemmaGuardrail,
)
from context_scout.security.rbac import (
    DomainAuthorizationGate,
    ScopeAccessDeniedError,
    SecurityError,
)

logger = logging.getLogger(__name__)


class FederatedProbingMixin:
    """Parallel domain probing and federated routing setup."""

    if TYPE_CHECKING:
        repo: Any
        federated_domain_id: str
        research_domain_id: str
        code_domain_id: str
        max_probe_domains: int
        per_domain_probe_timeout_seconds: float
        guardrail: GuardrailProviderSPI | ShieldGemmaGuardrail
        auth_gate: DomainAuthorizationGate
        registry: DomainRegistry
        local_client: LocalGemmaClient
        reranker: RerankerProviderSPI
        validator: Any
        slicer: Any
        expander: Any
        adapter_router: Any
        gpu_quota_manager: Any
        session_manager: Any

    def _probe_single_domain(
        self,
        *,
        dom_id: str,
        manifest: DomainPackManifest,
        user_prompt: str,
        principal: PrincipalContext,
        fed_bound_repo: BoundGraphRepository,
        source_filter: SourceFilter,
    ) -> tuple[DomainProbeTrace, dict[str, Any] | None]:
        """Probe a single authorized domain under RLS and compute trace + domain candidates."""
        modalities = list(manifest.modalities) or [manifest.authority_rules.primary_truth_source]
        dom_plugin = PluginRegistry.get_domain_plugin(dom_id)
        dom_principal = principal
        if dom_plugin is not None and hasattr(dom_plugin, "elevate_principal_for_research"):
            dom_principal = dom_plugin.elevate_principal_for_research(principal)

        doc_records: list[DocChunkRecord] = []
        doc_hits: list[CalibratedRankedSearchHit] = []
        sym_records: list[ASTSymbolRecord] = []
        sym_hits: list[CalibratedRankedSearchHit] = []

        if source_filter != "code" and (
            "document" in modalities
            or "issues" in modalities
            or manifest.output_contract != "ImplementationContextPack"
        ):
            doc_records, doc_hits = fed_bound_repo.search_visible_doc_chunks_calibrated(
                principal=dom_principal,
                domain_id=dom_id,
                query_text=user_prompt,
                limit=8,
            )
            if source_filter != "all" and doc_records:
                filtered_recs = filter_doc_chunks_by_source(doc_records, source_filter)
                allowed_ids = {str(c.chunk_id) for c in filtered_recs}
                doc_records = filtered_recs
                doc_hits = [h for h in doc_hits if str(h.item_id) in allowed_ids]

        if source_filter in ("all", "code") and (
            "code" in modalities or manifest.output_contract == "ImplementationContextPack"
        ):
            sym_records, sym_hits = fed_bound_repo.search_visible_ast_symbols_calibrated(
                principal=dom_principal,
                domain_id=dom_id,
                query_text=user_prompt,
                limit=16,
            )

        all_hits = [*doc_hits, *sym_hits]
        accepted_doc_hits = [
            h
            for h in doc_hits
            if h.calibrated_score >= CALIBRATED_RELEVANCE_FLOOR and not h.is_boilerplate
        ]
        accepted_sym_hits = [
            h for h in sym_hits if h.calibrated_score >= CALIBRATED_RELEVANCE_FLOOR
        ]
        accepted_all = [*accepted_doc_hits, *accepted_sym_hits]
        max_cos = round(max((h.cosine_similarity for h in all_hits), default=0.0), 4)
        max_cal = round(max((h.calibrated_score for h in all_hits), default=0.0), 4)

        top_hit_traces = _build_retrieval_hit_traces(
            sorted(all_hits, key=lambda h: h.calibrated_score, reverse=True)[:5],
            domain_id=dom_id,
            modality="code" if (len(sym_hits) >= len(doc_hits) and sym_hits) else "document",
        )
        above_floor = bool(accepted_all) and max_cal >= CALIBRATED_RELEVANCE_FLOOR
        reason = (
            f"Matched {len(accepted_all)} above-floor hit(s) (max calibrated={max_cal:.3f})"
            if above_floor
            else (
                f"Rejected: max calibrated={max_cal:.3f} < floor {CALIBRATED_RELEVANCE_FLOOR:.2f}"
                if all_hits
                else "No above-floor hits in PostgreSQL 17 RLS view"
            )
        )
        trace = DomainProbeTrace(
            domain_id=dom_id,
            display_name=manifest.display_name,
            authorized=bool(dom_principal.allowed_scopes),
            probed_hits=len(all_hits),
            accepted_hits=len(accepted_all),
            rejected_hits=len(all_hits) - len(accepted_all),
            max_cosine_similarity=max_cos,
            max_calibrated_score=max_cal,
            selected=above_floor,
            selection_reason=reason,
            top_hits=top_hit_traces,
        )
        result_entry: dict[str, Any] | None = None
        if above_floor:
            accepted_doc_ids = {str(h.item_id) for h in accepted_doc_hits}
            accepted_sym_ids = {h.item_id for h in accepted_sym_hits}
            kept_docs = [c for c in doc_records if str(c.chunk_id) in accepted_doc_ids]
            kept_syms = [s for s in sym_records if s.symbol_id in accepted_sym_ids]
            result_entry = {
                "manifest": manifest,
                "principal": dom_principal,
                "doc_records": kept_docs or doc_records,
                "doc_hits": accepted_doc_hits,
                "sym_records": kept_syms or sym_records,
                "sym_hits": accepted_sym_hits,
                "max_calibrated_score": max_cal,
                "is_code": bool(accepted_sym_hits)
                and ("code" in modalities or len(accepted_sym_hits) > len(accepted_doc_hits)),
                "is_doc": bool(accepted_doc_hits),
            }
        return trace, result_entry

    def _probe_all_authorized_domains(
        self,
        *,
        user_prompt: str,
        principal: PrincipalContext,
        fed_bound_repo: BoundGraphRepository,
        source_filter: SourceFilter,
    ) -> tuple[
        list[DomainProbeTrace],
        dict[str, dict[str, Any]],
    ]:
        """Dynamically probe EVERY registered domain with per-domain timeout bounds under RLS."""
        import concurrent.futures

        manifests = load_registry_manifests(self.registry, principal)
        probe_traces: list[DomainProbeTrace] = []
        domain_results: dict[str, dict[str, Any]] = {}
        if not manifests:
            return probe_traces, domain_results

        max_workers = min(4, len(manifests))
        timeout_s = self.per_domain_probe_timeout_seconds
        # Warm the query embedding once outside the per-domain SQL timeout window when probing
        # live PG17 so cold model load or cross-process MPS contention cannot starve all probes.
        use_pg17_fn = getattr(fed_bound_repo, "_use_pg17", None)
        if user_prompt.strip() and callable(use_pg17_fn) and use_pg17_fn():
            try:
                from context_scout.agents.preflight_pkg.constants_and_state import (
                    _embed_query_for_hybrid_rrf,
                )
                from context_scout.retrieval.embedder import is_test_hash_embeddings_enabled

                if not is_test_hash_embeddings_enabled():
                    _embed_query_for_hybrid_rrf(user_prompt)
            except Exception as exc:
                logger.debug(
                    "Federated query embedding pre-warm skipped (%s): %s",
                    type(exc).__name__,
                    exc,
                )

        pool = concurrent.futures.ThreadPoolExecutor(
            max_workers=max_workers, thread_name_prefix="scout-dom-probe"
        )
        timed_out_any = False
        try:
            futures: dict[str, tuple[DomainPackManifest, concurrent.futures.Future[Any]]] = {}
            for dom_id, manifest in manifests.items():
                ctx = contextvars.copy_context()
                fut = pool.submit(
                    ctx.run,
                    self._probe_single_domain,
                    dom_id=dom_id,
                    manifest=manifest,
                    user_prompt=user_prompt,
                    principal=principal,
                    fed_bound_repo=fed_bound_repo,
                    source_filter=source_filter,
                )
                futures[dom_id] = (manifest, fut)

            deadline = time.monotonic() + timeout_s
            for dom_id, (manifest, fut) in futures.items():
                remaining = max(0.01, deadline - time.monotonic())
                try:
                    trace, result_entry = fut.result(timeout=remaining)
                    probe_traces.append(trace)
                    if result_entry is not None:
                        domain_results[dom_id] = result_entry
                except concurrent.futures.TimeoutError:
                    timed_out_any = True
                    fut.cancel()
                    logger.warning(
                        "Federated domain probe timed out for '%s' after %.2fs",
                        dom_id,
                        timeout_s,
                    )
                    probe_traces.append(
                        DomainProbeTrace(
                            domain_id=dom_id,
                            display_name=manifest.display_name,
                            authorized=bool(principal.allowed_scopes),
                            probed_hits=0,
                            accepted_hits=0,
                            rejected_hits=0,
                            max_cosine_similarity=0.0,
                            max_calibrated_score=0.0,
                            selected=False,
                            selection_reason=f"Probe timed out after {timeout_s:.2f}s",
                            top_hits=[],
                        )
                    )
                except (SecurityError, ScopeAccessDeniedError):
                    raise
                except Exception as exc:
                    logger.warning(
                        "Federated domain probe failed for '%s' (%s): %s",
                        dom_id,
                        type(exc).__name__,
                        exc,
                    )
                    probe_traces.append(
                        DomainProbeTrace(
                            domain_id=dom_id,
                            display_name=manifest.display_name,
                            authorized=bool(principal.allowed_scopes),
                            probed_hits=0,
                            accepted_hits=0,
                            rejected_hits=0,
                            max_cosine_similarity=0.0,
                            max_calibrated_score=0.0,
                            selected=False,
                            selection_reason=f"Probe error ({type(exc).__name__}): {exc}",
                            top_hits=[],
                        )
                    )
        finally:
            pool.shutdown(wait=not timed_out_any, cancel_futures=True)

        probe_traces.sort(key=lambda t: t.max_calibrated_score, reverse=True)
        return probe_traces, domain_results

    def _prepare_federated_routing(
        self,
        user_prompt: str,
        principal: PrincipalContext,
        active_trace_id: str,
        normalized_rrf_score: float | None = None,
        doc_chunks: dict[str, str] | list[DocChunkRecord] | None = None,
        max_bounce_backs: int = 1,
        on_stage_event: Any = None,
        source_filter: SourceFilter = "all",
        session_id: str | None = None,
        branch_id: str | None = None,
        graph_mode: Literal["auto", "graph_1", "graph_2"] = "auto",
        force_gpu_degraded: bool = False,
    ) -> dict[str, Any] | ImplementationContextPack | InsufficientContextDiagnostic:
        dag_t0 = time.perf_counter()
        fed_domain = self.federated_domain_id

        decision = self.guardrail.evaluate(user_prompt, principal=principal)
        if not decision.passed:
            return InsufficientContextDiagnostic(
                trace_id=active_trace_id,
                domain_id=fed_domain,
                reason=f"Security guardrail rejection: {decision.rationale}",
                missing_symbols=[],
                partial_candidate_files=[],
                paid_tokens_spent=0,
            )

        fed_bound_repo = BoundGraphRepository(self.repo)
        relevance_rejection = _evaluate_query_domain_relevance(
            user_prompt=user_prompt,
            domain_id=fed_domain,
            bound_repo=fed_bound_repo,
            principal=principal,
        )
        if relevance_rejection is not None:
            return InsufficientContextDiagnostic(
                trace_id=active_trace_id,
                domain_id=fed_domain,
                reason=relevance_rejection,
                missing_symbols=[],
                partial_candidate_files=[],
                paid_tokens_spent=0,
            )

        query_plan = plan_query_with_llm(user_prompt, self.local_client)
        s1_t0 = dag_t0
        s1_ms = 1
        s2_t0 = dag_t0
        s2_ms = 1
        domain_results: dict[str, dict[str, Any]] = {}
        top_is_code = False

        # Dynamic multi-domain routing path (all registered domains in DomainRegistry)
        if doc_chunks is None:
            s1_t0 = time.perf_counter()
            all_domains = list(load_registry_manifests(self.registry, principal).keys())
            s1_ms = max(1, int((time.perf_counter() - s1_t0) * 1000))
            s1_trace = StageExecutionTrace(
                stage=1,
                stage_name="Stage 1: Auth, Guardrail & Query Plan",
                status="completed",
                elapsed_ms=float(s1_ms),
                summary=(
                    f"Multi-domain planner: query_type={query_plan.query_type}, "
                    f"{len(query_plan.facets)} facet(s), probing {len(all_domains)} domain(s)."
                ),
                principal_id=principal.user_id,
                principal_scopes=list(principal.allowed_scopes),
                guardrail_verdict="passed",
                query_type=query_plan.query_type,
                core_subject=query_plan.core_subject,
                required_facets=[f.facet_query for f in query_plan.facets],
                target_domains=all_domains,
            )

            s2_t0 = time.perf_counter()
            probe_traces, domain_results = self._probe_all_authorized_domains(
                user_prompt=user_prompt,
                principal=principal,
                fed_bound_repo=fed_bound_repo,
                source_filter=source_filter,
            )

            # Joint cross-domain reranking against the raw user query prevents per-domain
            # rank-relative RRF in tiny corpora from tying or crowding out authoritative domains.
            if len(domain_results) >= 2:
                raw_q_lower = user_prompt.lower()
                raw_q_tokens = [
                    t.lower()
                    for t in re.findall(r"[A-Za-z0-9_]{3,}", user_prompt)
                    if t.lower() not in PROMPT_STOPWORDS
                ]
                raw_acronyms = [
                    tok
                    for tok in re.findall(r"\b[A-Z]{2,8}\b", user_prompt)
                    if tok not in {"THE", "AND", "FOR", "NOT", "HOW", "WHAT", "WHY", "SQL"}
                ]
                joint_candidates: list[RerankCandidate] = []
                cand_meta: dict[str, tuple[str, str, bool]] = {}
                for dom_id, info in domain_results.items():
                    for idx_c, ch in enumerate(list(info.get("doc_records", []))[:6]):
                        title_h = f"{ch.doc_title} {ch.section_heading}".strip()
                        cid = f"doc:{dom_id}:{idx_c}"
                        cand_meta[cid] = (dom_id, title_h, True)
                        joint_candidates.append(
                            RerankCandidate(
                                candidate_id=cid,
                                text=f"{title_h}\n{ch.verbatim_content[:900]}",
                                title=title_h,
                                prior_score=float(info["max_calibrated_score"]),
                                authority_weight=float(getattr(ch, "authority_weight", 1.0) or 1.0),
                            )
                        )
                    for idx_s, sym in enumerate(list(info.get("sym_records", []))[:6]):
                        sig = f"{sym.qualified_name} {sym.signature_skeleton}".strip()
                        cid = f"sym:{dom_id}:{idx_s}"
                        cand_meta[cid] = (dom_id, sig, False)
                        joint_candidates.append(
                            RerankCandidate(
                                candidate_id=cid,
                                text=f"{sig}\n{sym.contextual_summary[:500]}",
                                title=sym.qualified_name,
                                prior_score=float(info["max_calibrated_score"]),
                            )
                        )

                dom_rerank_best: dict[str, float] = {d: 0.0 for d in domain_results}
                dom_title_affinity: dict[str, float] = {d: 0.0 for d in domain_results}
                if joint_candidates:
                    try:
                        rerank_items = self.reranker.rerank(
                            user_prompt,
                            joint_candidates,
                            top_k=len(joint_candidates),
                        )
                        for r_item in rerank_items:
                            meta_entry = cand_meta.get(r_item.candidate_id)
                            if meta_entry is None:
                                continue
                            d_id, heading_txt, is_doc_cand = meta_entry
                            sc_val = float(r_item.calibrated_score)
                            if sc_val > dom_rerank_best[d_id]:
                                dom_rerank_best[d_id] = sc_val
                            h_low = heading_txt.lower()
                            acr_hit = any(
                                re.search(rf"\b{re.escape(a.lower())}\b", h_low)
                                for a in raw_acronyms
                            )
                            tok_cov = (
                                sum(1 for t in set(raw_q_tokens) if t in h_low)
                                / max(1, len(set(raw_q_tokens)))
                                if raw_q_tokens
                                else 0.0
                            )
                            aff = (0.20 if (acr_hit and is_doc_cand) else 0.0) + (0.12 * tok_cov)
                            if aff > dom_title_affinity[d_id]:
                                dom_title_affinity[d_id] = aff
                    except Exception as exc:
                        logger.debug(
                            "Federated joint cross-domain reranking skipped (%s): %s",
                            type(exc).__name__,
                            exc,
                        )

                for dom_id, info in domain_results.items():
                    base_cal = float(info["max_calibrated_score"])
                    rr_sc = dom_rerank_best.get(dom_id, 0.0)
                    t_aff = dom_title_affinity.get(dom_id, 0.0)
                    # Blend per-domain calibrated score with joint cross-domain rerank + title
                    # definitional affinity so incidental hits cannot outrank authoritative docs.
                    joint_sc = (
                        (0.45 * base_cal + 0.55 * rr_sc + t_aff)
                        if rr_sc > 0.0
                        else (base_cal + t_aff)
                    )
                    info["joint_score"] = round(min(1.25, joint_sc), 4)
                    info["title_affinity"] = round(t_aff, 4)
                    info["raw_query_match"] = bool(
                        t_aff > 0.0
                        or (
                            raw_q_lower
                            and any(
                                t in f"{c.doc_title} {c.verbatim_content[:600]}".lower()
                                for c in list(info.get("doc_records", []))[:4]
                                for t in raw_q_tokens[:4]
                            )
                        )
                    )
            else:
                for info in domain_results.values():
                    info["joint_score"] = float(info["max_calibrated_score"])
                    info["title_affinity"] = 0.0

            selected_ids = sorted(
                domain_results.keys(),
                key=lambda d: (
                    1
                    if (
                        query_plan.query_type == "concept_definition"
                        and bool(domain_results[d].get("doc_records"))
                        and not bool(domain_results[d].get("is_code"))
                    )
                    else 0,
                    float(
                        domain_results[d].get(
                            "joint_score", domain_results[d]["max_calibrated_score"]
                        )
                    ),
                ),
                reverse=True,
            )
            if selected_ids:
                raw_words = re.findall(r"[A-Za-z0-9_]{3,}", user_prompt)
                q_tokens = {w.lower() for w in raw_words if w.lower() not in PROMPT_STOPWORDS}
                explicit_ident_tokens = {
                    w.lower()
                    for w in raw_words
                    if "_" in w
                    or (any("a" <= c <= "z" for c in w) and any("A" <= c <= "Z" for c in w[1:]))
                }
                direct_code_tokens: dict[str, set[str]] = {}
                for dom_id in selected_ids:
                    sym_hits = domain_results[dom_id].get("sym_hits", [])
                    matched_toks: set[str] = set()
                    for h in sym_hits:
                        qname = str(getattr(h, "qualified_name_or_title", "") or "").lower()
                        parts = [p for p in re.split(r"[.:/]", qname) if p]
                        for tok in q_tokens:
                            if tok in parts[:2] or (tok in parts and tok in explicit_ident_tokens):
                                matched_toks.add(tok)
                    if matched_toks:
                        direct_code_tokens[dom_id] = matched_toks

                # Keep domains sorted strictly by calibrated relevance; only break near-ties
                # (within 0.05) in favor of explicit package/symbol identifier matches, and never
                # prune high-scoring doc domains (>= 0.50 or within 0.25 of top score).
                if direct_code_tokens and source_filter in ("all", "code"):
                    top_raw_score = max(
                        float(domain_results[d]["max_calibrated_score"]) for d in selected_ids
                    )
                    all_code_toks = set().union(*direct_code_tokens.values())
                    filtered_ids: list[str] = []
                    for dom_id in selected_ids:
                        info = domain_results[dom_id]
                        sc_dom = float(info["max_calibrated_score"])
                        if (
                            dom_id in direct_code_tokens
                            or info.get("is_code")
                            or sc_dom >= 0.50
                            or (top_raw_score - sc_dom) <= 0.25
                        ):
                            filtered_ids.append(dom_id)
                        else:
                            doc_blob = " ".join(
                                f"{c.doc_title} {c.verbatim_content[:800]}".lower()
                                for c in info.get("doc_records", [])
                            )
                            if any(tok in doc_blob for tok in all_code_toks):
                                filtered_ids.append(dom_id)
                    if filtered_ids:
                        selected_ids = filtered_ids
                        selected_ids.sort(
                            key=lambda d: (
                                1
                                if (
                                    query_plan.query_type != "concept_definition"
                                    and d in direct_code_tokens
                                    and (
                                        top_raw_score
                                        - float(domain_results[d]["max_calibrated_score"])
                                    )
                                    <= 0.05
                                )
                                else 0,
                                1
                                if (
                                    query_plan.query_type == "concept_definition"
                                    and bool(domain_results[d].get("doc_records"))
                                )
                                else 0,
                                float(domain_results[d]["max_calibrated_score"]),
                            ),
                            reverse=True,
                        )

                top_id = selected_ids[0]
                top_score = float(domain_results[top_id]["max_calibrated_score"])
                top_joint = float(domain_results[top_id].get("joint_score", top_score))
                top_is_code = bool(domain_results[top_id].get("is_code"))
                fed_has_code = any(bool(domain_results[d].get("is_code")) for d in selected_ids)
                fed_has_docs = any(bool(domain_results[d].get("is_doc")) for d in selected_ids)
                fed_intent_mode = QueryIntentClassifier.classify(
                    user_prompt,
                    source_filter=source_filter,
                    has_visible_code=fed_has_code,
                    has_visible_docs=fed_has_docs,
                ).mode
                all_code_toks_keep = (
                    set().union(*direct_code_tokens.values()) if direct_code_tokens else set()
                )
                max_gap = (
                    0.10
                    if (query_plan.query_type == "concept_definition" and top_joint >= 0.70)
                    else 0.20
                )
                kept_ids: list[str] = []
                for dom_id in selected_ids:
                    info = domain_results[dom_id]
                    sc = float(info["max_calibrated_score"])
                    j_sc = float(info.get("joint_score", sc))
                    is_complementary_doc = (
                        top_is_code
                        and bool(info.get("is_doc"))
                        and not bool(info.get("is_code"))
                        and (
                            (top_score - sc) <= 0.40
                            or any(
                                tok in f"{c.doc_title} {c.verbatim_content[:800]}".lower()
                                for c in info.get("doc_records", [])
                                for tok in all_code_toks_keep
                            )
                        )
                    )
                    is_complementary_code = (
                        not top_is_code
                        and bool(info.get("is_code"))
                        and query_plan.query_type != "concept_definition"
                        and fed_intent_mode
                        in (QueryIntentMode.HYBRID_CODE_AND_DOCS, QueryIntentMode.PURE_CODE)
                        and sc >= 0.38
                        and (
                            (dom_id in direct_code_tokens and (top_score - sc) <= 0.55)
                            or ((top_score - sc) <= 0.18 and (top_joint - j_sc) <= 0.18)
                        )
                    )
                    if (
                        dom_id == top_id
                        or (
                            query_plan.query_type != "concept_definition"
                            and dom_id in direct_code_tokens
                            and (top_score - sc) <= 0.25
                        )
                        or is_complementary_doc
                        or is_complementary_code
                        or (
                            (top_joint - j_sc) <= max_gap
                            and (top_score - sc) <= max_gap
                            and not (
                                query_plan.query_type == "concept_definition"
                                and not top_is_code
                                and bool(info.get("is_code"))
                            )
                        )
                    ):
                        kept_ids.append(dom_id)
                selected_ids = kept_ids

                selected_set = set(selected_ids)
                for p in probe_traces:
                    if p.selected and p.domain_id not in selected_set:
                        p.selected = False
                        p.selection_reason = (
                            f"Pruned relative to higher-scoring domain(s) "
                            f"(calibrated={p.max_calibrated_score:.3f})"
                        )

            # 0 domains above relevance floor -> abstain at $0 immediately
            if not selected_ids:
                s2_ms = max(1, int((time.perf_counter() - s2_t0) * 1000))
                max_observed = round(
                    max((p.max_calibrated_score for p in probe_traces), default=0.0), 4
                )
                if on_stage_event is not None:
                    on_stage_event(
                        {
                            "event_type": "stage_update",
                            "stage": 1,
                            "stage_name": "Stage 1: Auth, Guardrail & Query Plan",
                            "status": "completed",
                            "details": _stage1_details(
                                domains=all_domains,
                                principal=principal,
                                visible_files_count=0,
                                visible_chunks_count=0,
                                stale_excluded_count=0,
                                elapsed_ms=s1_ms,
                            ),
                            "stage_trace": s1_trace.model_dump(),
                            "timestamp": datetime.now(UTC).isoformat(),
                        }
                    )
                s2_empty_trace = StageExecutionTrace(
                    stage=2,
                    stage_name="Stage 2: Multi-Domain Hybrid Retrieval & AST Closure",
                    status="completed",
                    elapsed_ms=float(s2_ms),
                    summary=(
                        f"Probed {len(probe_traces)} domain(s); 0 above relevance floor "
                        f"{CALIBRATED_RELEVANCE_FLOOR:.2f} (max={max_observed:.3f})."
                    ),
                    target_domains=[],
                    domain_probes=probe_traces,
                )
                if on_stage_event is not None:
                    on_stage_event(
                        {
                            "event_type": "stage_update",
                            "stage": 2,
                            "stage_name": "Stage 2: Multi-Domain Hybrid Retrieval & AST Closure",
                            "status": "completed",
                            "details": s2_empty_trace.summary,
                            "stage_trace": s2_empty_trace.model_dump(),
                            "timestamp": datetime.now(UTC).isoformat(),
                        }
                    )
                s3_empty_trace = StageExecutionTrace(
                    stage=3,
                    stage_name="Stage 3: Local Gemma-4 Synthesis & Facet Grounding",
                    status="completed",
                    elapsed_ms=1.0,
                    summary="Skipped synthesis: zero domains cleared Stage 2 calibrated floor.",
                    chunks_fed=0,
                    sufficiency_verdict="insufficient",
                    grounded_facets=0,
                    total_facets=len(query_plan.facets),
                )
                reason = (
                    f"Zero domains cleared calibrated relevance floor "
                    f"({CALIBRATED_RELEVANCE_FLOOR:.2f}) for query '{user_prompt.strip()}' "
                    f"across {len(probe_traces)} probed domain(s) "
                    f"(max calibrated={max_observed:.3f}). Paid frontier tokens spent: 0."
                )
                s4_fail_trace = StageExecutionTrace(
                    stage=4,
                    stage_name="Stage 4: Pre-Flight Sufficiency Gate",
                    status="failed",
                    elapsed_ms=float(max(1, int((time.perf_counter() - dag_t0) * 1000))),
                    summary=reason,
                    sufficiency_verdict="insufficient",
                    grounded_facets=0,
                    total_facets=len(query_plan.facets),
                    checks=_build_preflight_ledger(
                        report=None,
                        calibrated_score=max_observed,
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
                                reason=reason,
                                total_ms=max(1, int((time.perf_counter() - dag_t0) * 1000)),
                            ),
                            "stage_trace": s4_fail_trace.model_dump(),
                            "timestamp": datetime.now(UTC).isoformat(),
                        }
                    )
                empty_confs = _compute_stage_confidences(
                    principal=principal,
                    plan=query_plan,
                    normalized_rrf=max_observed,
                    completeness_ratio=0.0,
                    query_facets=[],
                    code_slices=[],
                    citations=[],
                    synthesis_mode="deterministic_extractive_fallback",
                    preflight_report=None,
                    is_abstention=True,
                )
                empty_diag = InsufficientContextDiagnostic(
                    trace_id=active_trace_id,
                    domain_id=fed_domain,
                    reason=reason,
                    missing_symbols=[],
                    missing_items=[f"federated:{d}:below_floor" for d in all_domains],
                    partial_candidate_files=[],
                    paid_tokens_spent=0,
                    missing_or_unverified_aspects=[f.facet_query for f in query_plan.facets],
                    stage_confidences=empty_confs,
                    stage_traces=[s1_trace, s2_empty_trace, s3_empty_trace, s4_fail_trace],
                )
                if session_id:
                    self.session_manager.record_completed_turn(
                        self.repo,
                        principal,
                        session_id=session_id,
                        domain_id=fed_domain,
                        user_prompt=user_prompt,
                        result=empty_diag,
                    )
                return empty_diag

            # Single best domain above floor -> route cleanly to that single domain!
            if len(selected_ids) == 1:
                from context_scout.agents.workflow_pkg.workflow_runner import ScoutWorkflow

                win_dom = selected_ids[0]
                win_info = domain_results[win_dom]
                win_principal: PrincipalContext = win_info["principal"]
                single_wf = ScoutWorkflow(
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

                def _relay_stage_event(ev: dict[str, Any]) -> None:
                    if ev.get("stage") == 2 and isinstance(ev.get("stage_trace"), dict):
                        ev["stage_trace"]["domain_probes"] = [p.model_dump() for p in probe_traces]
                        ev["stage_trace"]["target_domains"] = [win_dom]
                    if on_stage_event is not None:
                        on_stage_event(ev)

                win_res = single_wf.run(
                    user_prompt=user_prompt,
                    principal=win_principal,
                    domain_id=win_dom,
                    trace_id=active_trace_id,
                    normalized_rrf_score=normalized_rrf_score,
                    max_bounce_backs=max_bounce_backs,
                    on_stage_event=_relay_stage_event if on_stage_event is not None else None,
                    source_filter=source_filter,
                    session_id=session_id,
                    branch_id=branch_id,
                    graph_mode=graph_mode,
                    _force_gpu_degraded=force_gpu_degraded,
                )
                if getattr(win_res, "stage_traces", None):
                    for st in win_res.stage_traces:
                        if st.stage == 2:
                            st.domain_probes = probe_traces
                            st.target_domains = [win_dom]
                return win_res

            # 2+ domains genuinely cleared the relevance floor -> cross-domain synthesis
            doc_candidates = [d for d in selected_ids if domain_results[d]["is_doc"]]
            code_candidates = [d for d in selected_ids if domain_results[d]["is_code"]]
            research_domain = doc_candidates[0] if doc_candidates else selected_ids[0]
            code_domain = code_candidates[0] if code_candidates else selected_ids[0]
            active_principal = domain_results.get(research_domain, {}).get("principal") or principal
            doc_records_multi: list[DocChunkRecord] = []
            multi_hits: list[CalibratedRankedSearchHit] = []
            doc_lists = [list(domain_results[d]["doc_records"]) for d in doc_candidates[:3]]
            hit_lists = [list(domain_results[d]["doc_hits"]) for d in doc_candidates[:3]]
            max_doc_len = max((len(lst) for lst in doc_lists), default=0)
            for idx in range(max_doc_len):
                for lst in doc_lists:
                    if idx < len(lst):
                        doc_records_multi.append(lst[idx])
            max_hit_len = max((len(lst) for lst in hit_lists), default=0)
            for idx in range(max_hit_len):
                for lst in hit_lists:
                    if idx < len(lst):
                        multi_hits.append(lst[idx])
            for d in code_candidates[:3]:
                multi_hits.extend(domain_results[d]["sym_hits"])
            code_files_multi: list[CodeFileRecord] = []
            seen_file_paths: set[str] = set()
            for cdom in code_candidates[:3]:
                cdom_principal = domain_results.get(cdom, {}).get("principal") or active_principal
                for cf in fed_bound_repo.list_visible_code_files(cdom_principal, cdom):
                    if cf.file_path not in seen_file_paths:
                        seen_file_paths.add(cf.file_path)
                        code_files_multi.append(cf)
        else:
            probe_traces = []
            research_domain = self.research_domain_id
            code_domain = self.code_domain_id
            selected_ids = [research_domain, code_domain]
            doc_candidates = []
            code_candidates = [code_domain]
            domain_plugin_init = PluginRegistry.get_domain_plugin(research_domain)
            active_principal = (
                domain_plugin_init.elevate_principal_for_research(principal)
                if domain_plugin_init is not None
                and hasattr(domain_plugin_init, "elevate_principal_for_research")
                else principal
            )
            doc_records_multi = []
            multi_hits = []
            code_files_multi = []

        return {
            "dag_t0": dag_t0,
            "fed_domain": fed_domain,
            "fed_bound_repo": fed_bound_repo,
            "query_plan": query_plan,
            "s1_t0": s1_t0,
            "s1_ms": s1_ms,
            "s2_t0": s2_t0,
            "s2_ms": s2_ms,
            "probe_traces": probe_traces,
            "domain_results": domain_results,
            "selected_ids": selected_ids,
            "doc_candidates": doc_candidates,
            "code_candidates": code_candidates,
            "top_is_code": top_is_code,
            "research_domain": research_domain,
            "code_domain": code_domain,
            "active_principal": active_principal,
            "doc_records_multi": doc_records_multi,
            "multi_hits": multi_hits,
            "code_files_multi": code_files_multi,
        }


_FED_STOPWORDS = PROMPT_STOPWORDS | CONVERSATIONAL_AND_GENERIC_WORDS | {"enforce", "enforces"}


def _fed_sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x)) if x >= 0.0 else math.exp(x) / (1.0 + math.exp(x))


def _extract_fed_terms(query: str) -> list[str]:
    found = [t.lower() for t in re.findall(r"[A-Za-z0-9_]{3,}", query)]
    return list(dict.fromkeys(t for t in found if t not in _FED_STOPWORDS))


def _fed_doc_lex_cov(terms: Sequence[str], title: str, content: str) -> float:
    if not terms:
        return 0.0
    hay = unicodedata.normalize("NFKC", f"{title}\n{content[:8000]}").lower()
    hits = sum(
        1
        for t in terms
        if re.search(rf"\b{re.escape(t)}\b", hay) is not None or (len(t) >= 5 and t in hay)
    )
    return hits / len(terms)


def load_registry_manifests(
    registry: Any,
    principal: PrincipalContext | None = None,
) -> dict[str, Any]:
    """Calls `registry.load_all(principal=...)` only when `load_all` accepts `principal`."""
    load_fn = registry.load_all
    try:
        params = inspect.signature(load_fn).parameters
        accepts_principal = "principal" in params or any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
        )
    except (TypeError, ValueError):
        accepts_principal = False
    if principal is not None and accepts_principal:
        return dict(load_fn(principal=principal))
    return dict(load_fn())


def score_whole_doc_retrieval(query: str, ret: Any) -> float:
    """Computes calibrated [0.0, 1.0] evidence score for a WholeDocRetrievalResponse."""
    docs = list(getattr(getattr(ret, "hydrated", None), "documents", None) or [])
    if not docs:
        return 0.0
    terms = _extract_fed_terms(query)
    best_lex = max((_fed_doc_lex_cov(terms, d.title, d.content) for d in docs[:10]), default=0.0)
    probs = [
        _fed_sigmoid(float(lv))
        for c in list(getattr(ret, "candidates", None) or [])[:5]
        if (lv := getattr(c, "logit_score", None)) is not None
    ]
    if probs:
        return round(min(1.0, max(0.0, 0.65 * max(probs) + 0.35 * best_lex)), 4)
    if best_lex <= 0.0:
        return 0.0
    if best_lex < 0.34 and len(terms) >= 3:
        return round(min(0.32, 0.20 + 0.40 * best_lex), 4)
    bonus = 0.05 if len(getattr(ret, "channels_used", []) or []) >= 2 else 0.0
    return round(min(0.95, 0.30 + 0.60 * best_lex + bonus), 4)


def pool_federated_whole_docs(
    svc: Any,
    *,
    query: str,
    principal: PrincipalContext,
    whole_doc_domains: list[str],
    reranker: Any | None,
) -> tuple[Any | None, dict[str, str], list[DomainProbeTrace]]:
    """Pools whole-doc candidates across ALL authorized domains in parallel (0 LLM calls)."""
    from context_scout.whole_doc.contracts import CandidateRef, HydratedDocument
    from context_scout.whole_doc.hydrate import build_hydrated_context
    from context_scout.whole_doc.live_service import WholeDocRetrievalResponse

    per_domain_rets: list[tuple[str, WholeDocRetrievalResponse]] = []
    if len(whole_doc_domains) == 1:
        dom = whole_doc_domains[0]
        r = svc.retrieve(query, principal=principal, domain_id=dom, top_k=15, reranker=reranker)
        per_domain_rets.append((dom, r))
    else:
        with concurrent.futures.ThreadPoolExecutor(
            max_workers=min(4, len(whole_doc_domains)), thread_name_prefix="wd-fed-ret"
        ) as pool:
            futs = {
                dom: pool.submit(
                    contextvars.copy_context().run,
                    svc.retrieve,
                    query,
                    principal=principal,
                    domain_id=dom,
                    top_k=15,
                    reranker=reranker,
                )
                for dom in whole_doc_domains
            }
            for dom, fut in futs.items():
                try:
                    per_domain_rets.append((dom, fut.result(timeout=20.0)))
                except Exception as exc:
                    logger.warning("Whole-doc retrieve skipped '%s': %s", dom, exc)

    terms = _extract_fed_terms(query)
    entries: list[
        tuple[float, int, str, HydratedDocument, CandidateRef | None, tuple[str, str, str] | None]
    ] = []
    all_channels: list[str] = []
    all_warnings: list[str] = []
    probe_traces: list[DomainProbeTrace] = []

    for dom, ret in per_domain_rets:
        dom_score = score_whole_doc_retrieval(query, ret)
        all_channels.extend(c for c in ret.channels_used if c not in all_channels)
        all_warnings.extend(w for w in ret.warnings if w not in all_warnings)
        cands_by_id = {c.doc_id: c for c in ret.candidates}
        docs_in_dom = list(ret.hydrated.documents)
        above = dom_score >= CALIBRATED_RELEVANCE_FLOOR
        probe_traces.append(
            DomainProbeTrace(
                domain_id=dom,
                display_name=dom,
                authorized=bool(principal.allowed_scopes),
                probed_hits=len(docs_in_dom),
                accepted_hits=len(docs_in_dom) if above else 0,
                rejected_hits=0 if above else len(docs_in_dom),
                max_calibrated_score=dom_score,
                selected=above,
                selection_reason=f"Pooled {len(docs_in_dom)} doc(s) ({dom_score:.3f})",
            )
        )
        for doc in docs_in_dom:
            cand = cands_by_id.get(doc.doc_id)
            lex = _fed_doc_lex_cov(terms, doc.title, doc.content)
            rrf = 1.0 / (60.0 + float(doc.rank))
            comb = (
                0.65 * _fed_sigmoid(float(cand.logit_score)) + 0.35 * lex + rrf
                if (cand is not None and cand.logit_score is not None)
                else lex + rrf
            )
            entries.append((comb, doc.rank, dom, doc, cand, ret.linked_chunks.get(doc.doc_id)))

    if not entries:
        return None, {}, probe_traces

    entries.sort(key=lambda item: (-item[0], item[1], item[2], item[3].doc_id))
    id_counts: dict[str, int] = {}
    for _, _, _, doc, _, _ in entries:
        id_counts[doc.doc_id] = id_counts.get(doc.doc_id, 0) + 1

    docs_map: dict[str, dict[str, Any]] = {}
    pooled_cands: list[CandidateRef] = []
    pooled_linked: dict[str, tuple[str, str, str]] = {}
    domain_lookup: dict[str, str] = {}
    for new_rank, (_sc, _old_r, dom, doc, cand, linked) in enumerate(entries, start=1):
        pid = doc.doc_id if id_counts[doc.doc_id] == 1 else f"{dom}::{doc.doc_id}"
        if pid in docs_map:
            continue
        docs_map[pid] = {
            "doc_id": pid,
            "source_type": doc.source_type,
            "title": doc.title,
            "date_hint": doc.date_hint,
            "content": doc.content,
            "merged_row_count": doc.merged_row_count,
        }
        domain_lookup[pid] = f"{dom}\x1f{doc.doc_id}"
        if linked is not None:
            pooled_linked[pid] = linked
        pooled_cands.append(
            cand.model_copy(update={"doc_id": pid, "rank": new_rank})
            if cand is not None
            else CandidateRef(doc_id=pid, rank=new_rank, source_type=doc.source_type)
        )

    hydrated = build_hydrated_context(query, [c.model_dump() for c in pooled_cands], docs_map)
    pooled_ret = WholeDocRetrievalResponse(
        domain_id="federated_all",
        query=query,
        hydrated=hydrated,
        candidates=pooled_cands,
        channels_used=all_channels,
        linked_chunks=pooled_linked,
        warnings=all_warnings,
    )
    return pooled_ret, domain_lookup, probe_traces
