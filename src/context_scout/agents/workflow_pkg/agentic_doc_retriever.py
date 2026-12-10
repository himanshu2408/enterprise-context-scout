"""Bounded multi-hop AgenticDocRetriever (max_hops=3) over PG17 FORCE RLS tools."""

from __future__ import annotations

import inspect
import logging
import os
import re
import time
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import date
from typing import Any
from uuid import UUID

from context_scout.agents.workflow_pkg.agentic_doc_tools import (
    CrossDocReferenceSet as CrossDocReferenceSet,
)
from context_scout.agents.workflow_pkg.agentic_doc_tools import (
    FollowUpSearchAction,
    analyze_gaps_with_llm,
    build_syntactic_query_probes,
    extract_grammatical_content_tokens,
    plan_hop1_probes_with_llm,
    resolve_domain_source_types,
)
from context_scout.agents.workflow_pkg.agentic_doc_tools import (
    QueryProbePlan as QueryProbePlan,
)
from context_scout.agents.workflow_pkg.agentic_doc_tools import (
    extract_cross_doc_references as extract_cross_doc_references,
)
from context_scout.agents.workflow_pkg.agentic_doc_tools import (
    extract_effective_doc_date as extract_effective_doc_date,
)
from context_scout.agents.workflow_pkg.agentic_tool_dispatch import (
    FOLLOWUP_RERANK_POOL_CAP,
    build_deterministic_followup_actions,
    call_repo_candidate_pool,
    call_repo_lexical_exact,
    dispatch_followup_action,
    evaluate_hop_confidence,
    find_dangling_cross_refs,
    score_hop_candidates_query_conditioned,
)
from context_scout.agents.workflow_pkg.synthesis_prompt_repair import (
    should_promote_post_retrieval_multi_doc,
)
from context_scout.db.schema import DocChunkRecord
from context_scout.schemas.contracts import PrincipalContext, compute_normalized_rrf

logger = logging.getLogger(__name__)

# Standard Reciprocal Rank Fusion constant (Cormack et al., SIGIR 2009)
_RRF_K = 60
_HOP1_RRF_POOL_SIZE = 220
_HOP1_RERANK_POOL_CAP = 200
_EXACT_PIN_MAX_SLOTS = 24
_SOURCE_RESERVE_CAP = 4
_FOLLOWUP_RERANK_POOL_CAP = FOLLOWUP_RERANK_POOL_CAP
_MAX_HYDRATED_CHUNKS_PER_DOC = 3
_EXACT_ID_TOKEN_RE = re.compile(
    r"\b(?:[A-Z]{2,8}-\d{1,6}|[A-Za-z]+[-_][A-Za-z0-9_-]*\d[A-Za-z0-9_-]*|"
    r"[a-z]+[A-Z][A-Za-z0-9]{2,}|[A-Za-z0-9]+_[A-Za-z0-9_]{2,})\b"
)


def _extract_exact_pin_needles(query: str, phrase_queries: Sequence[str] = ()) -> list[str]:
    """Extracts exact ticket/symbol IDs and quoted phrases for pre-rerank pinning."""
    needles: list[str] = [p.strip().lower() for p in phrase_queries if len(p.strip()) >= 4]
    for tok in _EXACT_ID_TOKEN_RE.findall(query):
        low = tok.strip().lower()
        if len(low) >= 4 and low not in needles:
            needles.append(low)
    return needles[:10]


def _resolve_hop1_rerank_cap(override: int | None) -> int:
    if override is not None:
        return max(16, int(override))
    raw = os.environ.get("SCOUT_HOP1_RERANK_POOL_CAP", "").strip()
    if raw.isdigit():
        return max(16, int(raw))
    return _HOP1_RERANK_POOL_CAP


def _build_concise_title_boost(plan: QueryProbePlan) -> str | None:
    """Selects selective >=2-term title boost for additive MATERIALIZED _fts_mt branch."""
    if plan.title_query:
        return None
    raw_terms = (
        list(plan.exact_terms[:4]) or extract_grammatical_content_tokens(plan.full_query)[:4]
    )
    clean = [t for t in raw_terms if len(t) >= 4 and " " not in t][:3]
    if len(clean) >= 2:
        return " ".join(clean[:2])
    if plan.phrase_queries:
        return str(plan.phrase_queries[0])
    return None


@dataclass
class AgenticRetrievalResult:
    """Output of bounded multi-hop retrieval with round-robin sibling window hydration."""

    chunks: list[DocChunkRecord]
    ranked_doc_ids: list[str]
    doc_scores: dict[str, float] = field(default_factory=dict)
    effective_dates: dict[str, date | None] = field(default_factory=dict)
    hops_used: int = 1
    latency_ms: float = 0.0
    cross_refs_followed: list[str] = field(default_factory=list)
    temporal_conflict_detected: bool = False
    multi_doc_mode: bool = False
    hop_discovered_doc_ids: list[str] = field(default_factory=list)
    planner_calls: int = 0
    planner_failures: int = 0
    gap_calls: int = 0
    gap_failures: int = 0
    reranker_failures: int = 0
    injection_blocks: int = 0
    llm_escalated: bool = False
    confidence_gate_reason: str = ""


def build_query_probes(query: str) -> QueryProbePlan:
    """Builds clean syntactic probes when no live LLM planner function is supplied."""
    return build_syntactic_query_probes(query)


class AgenticDocRetriever:
    """Bounded multi-hop document retriever using PG17 FORCE RLS tools & bge-reranker-v2-m3."""

    def __init__(
        self,
        *,
        repo: Any,
        reranker: Any | None = None,
        embed_fn: Callable[[str], list[float]] | None = None,
        embed_batch_fn: Callable[[list[str]], Sequence[Sequence[float]]] | None = None,
        llm_complete_fn: Callable[[str, int], str] | None = None,
        max_hops: int = 3,
        rerank_pool_cap: int | None = None,
        confidence_gated: bool | None = None,
    ) -> None:
        self.repo = getattr(repo, "_repo", repo)
        self.reranker = reranker
        self.embed_fn = embed_fn
        self.embed_batch_fn = embed_batch_fn
        self.llm_complete_fn = llm_complete_fn
        self.max_hops = max(1, min(int(max_hops), 3))
        self.rerank_pool_cap = _resolve_hop1_rerank_cap(rerank_pool_cap)
        self.confidence_gated = (
            (reranker is not None) if confidence_gated is None else bool(confidence_gated)
        )

    def _safe_embed_many(
        self, texts: Sequence[str], cache: dict[str, list[float]]
    ) -> dict[str, list[float]]:
        norms: list[str] = []
        for t in texts:
            n = " ".join(t.split()).strip()
            if n and n not in norms:
                norms.append(n)
        missing = [n for n in norms if n not in cache]
        batch_fn = self.embed_batch_fn or getattr(self.embed_fn, "embed_batch", None)
        if missing and callable(batch_fn) and len(missing) > 1:
            try:
                vecs = list(batch_fn(missing))
                for txt, vec in zip(missing, vecs, strict=True):
                    v_list = [float(x) for x in vec]
                    if v_list:
                        cache[txt] = v_list
            except Exception as exc:
                logger.warning(
                    "AgenticDocRetriever batch embed failed (%s): %s", type(exc).__name__, exc
                )
        for n in norms:
            if n not in cache:
                self._safe_embed(n, cache)
        return {n: cache[n] for n in norms if n in cache}

    def _safe_embed(self, text: str, cache: dict[str, list[float]]) -> list[float] | None:
        norm = " ".join(text.split()).strip()
        if not norm:
            return None
        if norm in cache:
            return cache[norm]
        if self.embed_fn is None:
            return None
        try:
            vec = list(self.embed_fn(norm))
            if vec:
                cache[norm] = vec
                return vec
        except Exception as exc:
            logger.warning(
                "AgenticDocRetriever embed call failed (%s): %s", type(exc).__name__, exc
            )
        return None

    def _score_candidates(
        self,
        query: str,
        chunks: Sequence[DocChunkRecord],
        prior_by_id: dict[UUID, float],
    ) -> tuple[dict[UUID, float], bool]:
        """Cross-encodes unique chunks onto [0.0, 1.0] sigmoid probabilities."""
        if not chunks:
            return {}, False
        unique_chunks = list({c.chunk_id: c for c in chunks}.values())
        probs: dict[UUID, float] = {}
        rerank_failed = False
        if self.reranker is not None and hasattr(self.reranker, "rerank"):
            try:
                from context_scout.retrieval.reranker import RerankCandidate

                cands = [
                    RerankCandidate(
                        candidate_id=str(c.chunk_id),
                        title=f"{c.doc_title} | {c.section_heading}".strip(),
                        text=f"{c.contextual_header}\n{c.verbatim_content[:2800]}".strip(),
                        prior_score=max(0.0, min(1.0, prior_by_id.get(c.chunk_id, 0.5))),
                        authority_weight=float(getattr(c, "authority_weight", 1.0)),
                        is_stale=bool(getattr(c, "is_stale", False)),
                    )
                    for c in unique_chunks
                ]
                for rr in self.reranker.rerank(query, cands):
                    probs[UUID(rr.candidate_id)] = max(0.0, min(1.0, float(rr.rerank_score)))
                return probs, False
            except Exception as exc:
                rerank_failed = True
                logger.warning(
                    "AgenticDocRetriever reranker failed; falling back to lexical+prior (%s): %s",
                    type(exc).__name__,
                    exc,
                )
                probs = {}

        q_toks = [t.lower() for t in extract_grammatical_content_tokens(query)]
        for c in unique_chunks:
            txt = f"{c.doc_title} {c.contextual_header} {c.verbatim_content}".lower()
            overlap = sum(1 for t in q_toks if t in txt) / float(len(q_toks)) if q_toks else 0.0
            prior_v = max(0.0, min(1.0, prior_by_id.get(c.chunk_id, 0.0)))
            probs[c.chunk_id] = round(min(1.0, 0.65 * overlap + 0.35 * prior_v), 6)
        return probs, rerank_failed

    @staticmethod
    def _compute_pool_rrf(
        chunks: Sequence[DocChunkRecord],
        cos_by_id: dict[UUID, float],
        fts_rank_by_id: dict[UUID, int],
    ) -> dict[UUID, float]:
        """Computes normalized 2-modality RRF (k=60) over HNSW cosine and FTS ts_rank_cd ranks."""
        if not chunks:
            return {}
        penalty_rank = len(chunks) + 100
        vec_sorted = sorted(
            chunks,
            key=lambda c: (cos_by_id.get(c.chunk_id, 0.0), str(c.chunk_id)),
            reverse=True,
        )
        v_rank = {
            c.chunk_id: (idx if cos_by_id.get(c.chunk_id, 0.0) > 0.0 else penalty_rank)
            for idx, c in enumerate(vec_sorted, start=1)
        }
        fts_hits = [c for c in chunks if fts_rank_by_id.get(c.chunk_id, -1) > 0]
        fts_sorted = sorted(
            fts_hits,
            key=lambda c: (fts_rank_by_id[c.chunk_id], -cos_by_id.get(c.chunk_id, 0.0)),
        )
        f_rank: dict[UUID, int] = {c.chunk_id: penalty_rank for c in chunks}
        for idx, c in enumerate(fts_sorted, start=1):
            f_rank[c.chunk_id] = idx

        return {
            c.chunk_id: compute_normalized_rrf(
                [v_rank[c.chunk_id], f_rank[c.chunk_id]],
                num_modalities=2,
                k=_RRF_K,
            )
            for c in chunks
        }

    def _merge_pool_rows(
        self,
        rows: Sequence[tuple[DocChunkRecord, float, int]],
        chunk_pool: dict[UUID, DocChunkRecord],
        cos_by_id: dict[UUID, float],
        fts_rank_by_id: dict[UUID, int],
    ) -> list[DocChunkRecord]:
        returned: list[DocChunkRecord] = []
        for rec, cos_v, f_rk in rows:
            chunk_pool[rec.chunk_id] = rec
            if cos_v > cos_by_id.get(rec.chunk_id, 0.0):
                cos_by_id[rec.chunk_id] = cos_v
            if f_rk > 0:
                prev = fts_rank_by_id.get(rec.chunk_id, -1)
                fts_rank_by_id[rec.chunk_id] = f_rk if prev <= 0 else min(prev, f_rk)
            returned.append(rec)
        return returned

    def _execute_followup_action(
        self,
        *,
        action: FollowUpSearchAction,
        principal: PrincipalContext,
        domain_id: str,
        primary_query: str,
        base_vec: list[float] | None,
        emb_cache: dict[str, list[float]],
        chunk_pool: dict[UUID, DocChunkRecord],
        cur_top_map: Mapping[str, DocChunkRecord],
        cos_by_id: dict[UUID, float],
        fts_rank_by_id: dict[UUID, int],
    ) -> list[DocChunkRecord]:
        return dispatch_followup_action(
            repo=self.repo,
            action=action,
            principal=principal,
            domain_id=domain_id,
            primary_query=primary_query,
            base_vec=base_vec,
            safe_embed_fn=self._safe_embed,
            emb_cache=emb_cache,
            chunk_pool=chunk_pool,
            cur_top_map=cur_top_map,
            cos_by_id=cos_by_id,
            fts_rank_by_id=fts_rank_by_id,
            merge_pool_rows_fn=self._merge_pool_rows,
        )

    def _hydrate_windows(
        self,
        principal: PrincipalContext,
        domain_id: str,
        anchor_chunks: Sequence[DocChunkRecord],
        chunk_pool: dict[UUID, DocChunkRecord],
    ) -> None:
        """Hydrates best_chunk ± 1 neighbor (<= 3 chunks/doc) uniformly across ranked_docs."""
        if not anchor_chunks or not hasattr(self.repo, "fetch_doc_chunk_windows"):
            return
        anchors: list[tuple[str, int]] = []
        seen_docs: set[str] = set()
        for c in anchor_chunks:
            if c.doc_id in seen_docs:
                continue
            seen_docs.add(c.doc_id)
            anchors.append((c.doc_id, c.chunk_ordinal))
        if not anchors:
            return
        for wc in self.repo.fetch_doc_chunk_windows(
            principal,
            domain_id,
            anchors,
            window_radius=1,
            max_chunks_per_doc=_MAX_HYDRATED_CHUNKS_PER_DOC,
        ):
            chunk_pool[wc.chunk_id] = wc

    @staticmethod
    def _pack_round_robin_chunks(
        *,
        ranked_docs: Sequence[str],
        doc_top_chunk: dict[str, DocChunkRecord],
        doc_chunks: dict[str, list[DocChunkRecord]],
        chunk_scores: dict[UUID, float],
        max_chunks_total: int,
    ) -> list[DocChunkRecord]:
        """Packs chunks round-robin across ranked_docs, then orders by chunk_ordinal per doc."""
        budget = max(1, int(max_chunks_total))
        per_doc_ordered: dict[str, list[DocChunkRecord]] = {}
        for did in ranked_docs:
            cands = list({c.chunk_id: c for c in doc_chunks.get(did, [])}.values())
            if not cands:
                continue
            best_c = doc_top_chunk.get(did, cands[0])
            direct_scored = sorted(
                (c for c in cands if c.chunk_id != best_c.chunk_id and c.chunk_id in chunk_scores),
                key=lambda c: (
                    chunk_scores[c.chunk_id],
                    -abs(c.chunk_ordinal - best_c.chunk_ordinal),
                ),
                reverse=True,
            )
            neighbors = sorted(
                (
                    c
                    for c in cands
                    if c.chunk_id != best_c.chunk_id
                    and c.chunk_id not in chunk_scores
                    and abs(c.chunk_ordinal - best_c.chunk_ordinal) <= 1
                ),
                key=lambda c: (abs(c.chunk_ordinal - best_c.chunk_ordinal), c.chunk_ordinal),
            )
            ordered: list[DocChunkRecord] = [best_c]
            for extra in [*direct_scored[:1], *neighbors, *direct_scored[1:]]:
                if len(ordered) >= _MAX_HYDRATED_CHUNKS_PER_DOC:
                    break
                if all(x.chunk_id != extra.chunk_id for x in ordered):
                    ordered.append(extra)
            per_doc_ordered[did] = ordered

        # Pass 1 (slots 0-1): best 1-2 chunks across ALL ranked_docs so docs #3..#14 never starve
        # Pass 2 (slot 2): 3rd neighbor chunk for highest-ranked docs until budget is reached
        selected_by_doc: dict[str, list[DocChunkRecord]] = defaultdict(list)
        total_selected = 0
        for slot in range(_MAX_HYDRATED_CHUNKS_PER_DOC):
            if total_selected >= budget:
                break
            for did in ranked_docs:
                if total_selected >= budget:
                    break
                doc_list = per_doc_ordered.get(did, [])
                if slot < len(doc_list):
                    selected_by_doc[did].append(doc_list[slot])
                    total_selected += 1

        final_chunks: list[DocChunkRecord] = []
        for did in ranked_docs:
            chosen = selected_by_doc.get(did)
            if chosen:
                chosen.sort(key=lambda c: (c.chunk_ordinal, str(c.chunk_id)))
                final_chunks.extend(chosen)
        return final_chunks

    def _run_offline_cross_ref_followup(
        self,
        *,
        principal: PrincipalContext,
        domain_id: str,
        full_query: str,
        cur_docs: Sequence[str],
        cur_top_map: Mapping[str, DocChunkRecord],
        chunk_pool: dict[UUID, DocChunkRecord],
        cos_by_id: dict[UUID, float],
        fts_rank_by_id: dict[UUID, int],
        scored_chunks: dict[UUID, DocChunkRecord],
        ce_probs: dict[UUID, float],
        cross_refs_followed: list[str],
    ) -> tuple[bool, int]:
        """Executes single bounded cross-doc reference lookup when live LLM is unavailable."""
        top_hop1_chunks = [cur_top_map[d] for d in cur_docs[:8] if d in cur_top_map]
        refs = extract_cross_doc_references(top_hop1_chunks)
        seen_doc_ids = {c.doc_id for c in chunk_pool.values()}
        dangling_refs = [
            k
            for k in (*refs.issue_keys[:6], *refs.pr_refs[:4], *refs.thread_ids[:3])
            if k not in seen_doc_ids
        ]
        if not dangling_refs or not hasattr(self.repo, "search_doc_chunks_lexical_exact"):
            return False, 0
        cross_refs_followed.extend(dangling_refs)
        try:
            ref_hits = call_repo_lexical_exact(
                self.repo,
                principal,
                domain_id,
                dangling_refs,
                phrase_queries=refs.quoted_titles[:3],
                top_k=15,
            )
        except Exception as exc:
            logger.warning(
                "AgenticDocRetriever cross-ref follow-up failed (%s): %s",
                type(exc).__name__,
                exc,
            )
            return False, 0
        new_ref_chunks: list[DocChunkRecord] = []
        for idx, c in enumerate(ref_hits, start=1):
            chunk_pool[c.chunk_id] = c
            prev = fts_rank_by_id.get(c.chunk_id, -1)
            fts_rank_by_id[c.chunk_id] = idx if prev <= 0 else min(prev, idx)
            if c.chunk_id not in ce_probs:
                new_ref_chunks.append(c)
        rr_fail = 0
        if new_ref_chunks:
            rrf_ref = self._compute_pool_rrf(list(chunk_pool.values()), cos_by_id, fts_rank_by_id)
            ref_ce, failed_ce = self._score_candidates(full_query, new_ref_chunks, rrf_ref)
            if failed_ce:
                rr_fail += 1
            for ch in new_ref_chunks:
                scored_chunks[ch.chunk_id] = ch
                ce_probs[ch.chunk_id] = ref_ce.get(ch.chunk_id, 0.0)
        return True, rr_fail

    def retrieve(
        self,
        *,
        principal: PrincipalContext,
        domain_id: str,
        query: str,
        query_embedding: list[float] | None = None,
        top_docs: int = 14,
        max_chunks_total: int = 28,
        llm_complete_fn: Callable[[str, int], str] | None = None,
        skip_window_hydration: bool = False,
    ) -> AgenticRetrievalResult:
        """Executes bounded 1..3-hop Search-Read-Gap retrieval with round-robin hydration."""
        t0 = time.perf_counter()
        active_llm = llm_complete_fn if llm_complete_fn is not None else self.llm_complete_fn
        available_source_types = resolve_domain_source_types(self.repo, principal, domain_id)
        planner_llm = None if self.confidence_gated else active_llm
        plan, planner_calls, planner_failures = plan_hop1_probes_with_llm(
            query,
            planner_llm,
            available_source_types=available_source_types,
        )
        gap_calls = 0
        gap_failures = 0
        reranker_failures = 0
        injection_blocks = 0

        emb_cache: dict[str, list[float]] = {}
        if query_embedding:
            emb_cache[plan.full_query] = list(query_embedding)
        to_embed: list[str] = []
        if plan.full_query and plan.full_query not in emb_cache:
            to_embed.append(plan.full_query)
        if plan.semantic_probe:
            to_embed.append(plan.semantic_probe)
        if to_embed:
            self._safe_embed_many(to_embed, emb_cache)
        base_vec = emb_cache.get(plan.full_query)

        chunk_pool: dict[UUID, DocChunkRecord] = {}
        cos_by_id: dict[UUID, float] = {}
        fts_rank_by_id: dict[UUID, int] = {}
        cross_refs_followed: list[str] = []
        prior_queries: list[str] = list(dict.fromkeys([plan.full_query, *plan.websearch_probes]))
        title_boost = _build_concise_title_boost(plan)

        # Hop 1: Probe #0 + optional semantic & metadata PG17 pools (parallel when pooled)
        if base_vec and hasattr(self.repo, "fetch_agentic_candidate_pool"):
            hop1_tasks: list[tuple[str, Callable[[], list[tuple[DocChunkRecord, float, int]]]]] = [
                (
                    "base",
                    lambda: call_repo_candidate_pool(
                        self.repo,
                        principal,
                        domain_id,
                        base_vec,
                        plan.websearch_probes,
                        vec_limit=360,
                        per_probe_limit=55,
                        title_boost_query=title_boost,
                    ),
                )
            ]
            if plan.semantic_probe:
                sem_vec = emb_cache.get(plan.semantic_probe) or self._safe_embed(
                    plan.semantic_probe, emb_cache
                )
                if sem_vec:
                    prior_queries.append(plan.semantic_probe)
                    sem_probe_txt = plan.semantic_probe
                    sem_vec_copy = list(sem_vec)

                    def _run_sem() -> list[tuple[DocChunkRecord, float, int]]:
                        return call_repo_candidate_pool(
                            self.repo,
                            principal,
                            domain_id,
                            sem_vec_copy,
                            [sem_probe_txt],
                            vec_limit=150,
                            per_probe_limit=40,
                            include_quorum_fts=False,
                        )

                    hop1_tasks.append(("semantic", _run_sem))
            if (
                plan.source_types
                or plan.published_after is not None
                or plan.published_before is not None
                or plan.title_query
            ):
                filt_probes = list(
                    dict.fromkeys(
                        [
                            *plan.websearch_probes[:3],
                            *([plan.semantic_probe] if plan.semantic_probe else []),
                        ]
                    )
                )[:4]

                def _run_filt(
                    fp: list[str] = filt_probes,
                ) -> list[tuple[DocChunkRecord, float, int]]:
                    return call_repo_candidate_pool(
                        self.repo,
                        principal,
                        domain_id,
                        base_vec,
                        fp,
                        vec_limit=100,
                        per_probe_limit=35,
                        source_types=plan.source_types or None,
                        published_after=plan.published_after,
                        published_before=plan.published_before,
                        title_query=plan.title_query,
                        include_quorum_fts=False,
                    )

                hop1_tasks.append(("filtered", _run_filt))

            def _run_hop1_task(
                label: str, fn: Callable[[], list[tuple[DocChunkRecord, float, int]]]
            ) -> list[tuple[DocChunkRecord, float, int]]:
                try:
                    return fn()
                except Exception as exc:
                    logger.warning(
                        "AgenticDocRetriever Hop-1 %s probe failed (%s): %s",
                        label,
                        type(exc).__name__,
                        exc,
                    )
                    return []

            can_parallel = (
                len(hop1_tasks) > 1
                and getattr(self.repo, "_conn", None) is None
                and hasattr(self.repo, "connection_manager")
            )
            if can_parallel:
                with ThreadPoolExecutor(max_workers=len(hop1_tasks)) as pool:
                    task_results = list(pool.map(lambda item: _run_hop1_task(*item), hop1_tasks))
            else:
                task_results = [_run_hop1_task(lbl, fn) for lbl, fn in hop1_tasks]
            for rows in task_results:
                if rows:
                    self._merge_pool_rows(rows, chunk_pool, cos_by_id, fts_rank_by_id)
        else:
            if base_vec and hasattr(self.repo, "search_doc_chunks_hybrid_rrf"):
                rrf_fn = self.repo.search_doc_chunks_hybrid_rrf
                rrf_kwargs: dict[str, Any] = {
                    "top_k": 30,
                    "relax_lexical_floor_for_reranker": (self.reranker is not None),
                }
                repo_settings = getattr(self.repo, "settings", None)
                if (
                    repo_settings is not None
                    and "statement_timeout_ms" in inspect.signature(rrf_fn).parameters
                ):
                    rrf_kwargs["statement_timeout_ms"] = repo_settings.query_statement_timeout_ms
                hits = rrf_fn(
                    principal,
                    domain_id,
                    plan.full_query,
                    base_vec,
                    **rrf_kwargs,
                )
                hit_ids = [h.item_id for h in hits if isinstance(getattr(h, "item_id", None), UUID)]
                for idx, h in enumerate(hits, start=1):
                    hid = getattr(h, "item_id", None)
                    if isinstance(hid, UUID):
                        cos_by_id[hid] = float(getattr(h, "cosine_similarity", 0.5))
                        if int(getattr(h, "bm25_rank", 999)) < 200:
                            fts_rank_by_id[hid] = idx
                if hit_ids and hasattr(self.repo, "get_doc_chunks_by_ids"):
                    for c in self.repo.get_doc_chunks_by_ids(principal, domain_id, hit_ids):
                        chunk_pool[c.chunk_id] = c
            if (plan.exact_terms or plan.phrase_queries or plan.title_query) and hasattr(
                self.repo, "search_doc_chunks_lexical_exact"
            ):
                lex_initial = call_repo_lexical_exact(
                    self.repo,
                    principal,
                    domain_id,
                    plan.exact_terms,
                    phrase_queries=plan.phrase_queries,
                    source_types=plan.source_types or None,
                    published_after=plan.published_after,
                    published_before=plan.published_before,
                    title_query=plan.title_query,
                    top_k=20,
                )
                for idx, c in enumerate(lex_initial, start=1):
                    chunk_pool[c.chunk_id] = c
                    fts_rank_by_id[c.chunk_id] = idx

        hop1_all = list(chunk_pool.values())
        hop1_rrf = self._compute_pool_rrf(hop1_all, cos_by_id, fts_rank_by_id)

        scored_chunks: dict[UUID, DocChunkRecord] = {}
        per_doc_hop1: dict[str, int] = {}
        hop1_sorted_all = sorted(
            hop1_all, key=lambda x: hop1_rrf.get(x.chunk_id, 0.0), reverse=True
        )
        hop1_rrf_pool = hop1_sorted_all[:_HOP1_RRF_POOL_SIZE]
        rerank_cap = self.rerank_pool_cap
        per_src_reserved: dict[str, int] = {}

        # Pass 0: Pin exact-ID / quoted-phrase matches (up to 3 chunks/doc)
        pin_needles = _extract_exact_pin_needles(plan.full_query, plan.phrase_queries)
        if pin_needles:
            pinned_count = 0
            for c in hop1_sorted_all:
                if pinned_count >= _EXACT_PIN_MAX_SLOTS or len(scored_chunks) >= rerank_cap:
                    break
                if per_doc_hop1.get(c.doc_id, 0) >= 3:
                    continue
                hay = f"{c.doc_id} {c.doc_title} {c.section_heading} {c.verbatim_content}".lower()
                if any(nd in hay for nd in pin_needles):
                    scored_chunks[c.chunk_id] = c
                    per_doc_hop1[c.doc_id] = per_doc_hop1.get(c.doc_id, 0) + 1
                    src_k = str(getattr(c, "source_type", "") or "").strip().lower()
                    if src_k:
                        per_src_reserved[src_k] = per_src_reserved.get(src_k, 0) + 1
                    pinned_count += 1

        # Pass 1: Per-source-type stratified reservation (1 best chunk per distinct doc)
        for c in hop1_sorted_all:
            if len(scored_chunks) >= rerank_cap:
                break
            if c.chunk_id in scored_chunks:
                continue
            src_k = str(getattr(c, "source_type", "") or "").strip().lower()
            if not src_k or per_src_reserved.get(src_k, 0) >= _SOURCE_RESERVE_CAP:
                continue
            if per_doc_hop1.get(c.doc_id, 0) < 1:
                scored_chunks[c.chunk_id] = c
                per_doc_hop1[c.doc_id] = per_doc_hop1.get(c.doc_id, 0) + 1
                per_src_reserved[src_k] = per_src_reserved.get(src_k, 0) + 1

        # Pass 2: Preserve up to 3 chunks/doc for top-10 RRF anchors + 2nd chunk for >=3-hit docs
        top_rrf_docs: list[str] = []
        pool_doc_counts: dict[str, int] = defaultdict(int)
        for c in hop1_sorted_all:
            pool_doc_counts[c.doc_id] += 1
        top_multi_hit_docs: list[str] = []
        for c in hop1_rrf_pool:
            if c.doc_id not in top_rrf_docs and len(top_rrf_docs) < 10:
                top_rrf_docs.append(c.doc_id)
            if (
                pool_doc_counts.get(c.doc_id, 0) >= 3
                and c.doc_id not in top_multi_hit_docs
                and len(top_multi_hit_docs) < 25
            ):
                top_multi_hit_docs.append(c.doc_id)
        top_rrf_doc_set = set(top_rrf_docs)
        top_multi_hit_set = set(top_multi_hit_docs)
        for c in hop1_rrf_pool:
            if len(scored_chunks) >= rerank_cap:
                break
            if c.chunk_id in scored_chunks:
                continue
            max_allowed = (
                3 if c.doc_id in top_rrf_doc_set else (2 if c.doc_id in top_multi_hit_set else 0)
            )
            if per_doc_hop1.get(c.doc_id, 0) < max_allowed:
                scored_chunks[c.chunk_id] = c
                per_doc_hop1[c.doc_id] = per_doc_hop1.get(c.doc_id, 0) + 1

        # Pass 3: Maximize unique-doc breadth across entire Hop-1 pool (1 best chunk/doc first)
        for c in hop1_sorted_all:
            if len(scored_chunks) >= rerank_cap:
                break
            if c.chunk_id in scored_chunks:
                continue
            if per_doc_hop1.get(c.doc_id, 0) < 1:
                scored_chunks[c.chunk_id] = c
                per_doc_hop1[c.doc_id] = 1

        # Pass 4: Fill remaining budget up to 2..3 chunks/doc across top-200 RRF pool
        for max_per_doc in (2, 3):
            for c in hop1_rrf_pool:
                if len(scored_chunks) >= rerank_cap:
                    break
                if c.chunk_id in scored_chunks:
                    continue
                if per_doc_hop1.get(c.doc_id, 0) < max_per_doc:
                    scored_chunks[c.chunk_id] = c
                    per_doc_hop1[c.doc_id] = per_doc_hop1.get(c.doc_id, 0) + 1

        ce_probs, hop1_rr_fail = self._score_candidates(
            plan.full_query, list(scored_chunks.values()), hop1_rrf
        )
        if hop1_rr_fail:
            reranker_failures += 1
            if self.confidence_gated and planner_calls == 0 and active_llm is not None:
                plan, p_calls, p_fails = plan_hop1_probes_with_llm(
                    query,
                    active_llm,
                    available_source_types=available_source_types,
                )
                planner_calls += p_calls
                planner_failures += p_fails

        seen_chunk_ids: set[UUID] = set(ce_probs.keys())
        hops_used = 1
        multi_doc_mode = plan.multi_doc_enumeration
        hop_discovered_docs: list[str] = []
        llm_escalated = False
        confidence_gate_reason = "un_gated" if not self.confidence_gated else ""

        def _current_ranked_docs() -> tuple[list[str], dict[str, DocChunkRecord], dict[str, float]]:
            rrf_now = self._compute_pool_rrf(list(chunk_pool.values()), cos_by_id, fts_rank_by_id)
            d_sc: dict[str, float] = {}
            d_top: dict[str, DocChunkRecord] = {}
            for cid, ch in scored_chunks.items():
                sc = round(
                    max(
                        0.0,
                        min(1.0, 0.85 * ce_probs.get(cid, 0.0) + 0.15 * rrf_now.get(cid, 0.0)),
                    ),
                    6,
                )
                if ch.doc_id not in d_sc or sc > d_sc[ch.doc_id]:
                    d_sc[ch.doc_id] = sc
                    d_top[ch.doc_id] = ch
            ordered_d = sorted(d_sc.keys(), key=lambda d: d_sc[d], reverse=True)
            return ordered_d, d_top, d_sc

        hop1_docs_order, _, _ = _current_ranked_docs()
        hop1_doc_set = set(hop1_docs_order)

        # Hops 2..max_hops: Confidence-Gated Selective Multi-Hop Loop
        for hop_idx in range(1, self.max_hops):
            cur_docs, cur_top_map, _ = _current_ranked_docs()
            if not cur_docs:
                break

            gate = evaluate_hop_confidence(
                ranked_docs=cur_docs,
                cur_top_map=cur_top_map,
                ce_probs=ce_probs,
                chunk_pool=chunk_pool,
                plan=plan,
                hop1_rr_fail=hop1_rr_fail,
            )
            if hop_idx == 1 and self.confidence_gated:
                confidence_gate_reason = gate.reason
                if not gate.escalate:
                    break

            use_llm_this_hop = (active_llm is not None) and (
                not self.confidence_gated or gate.needs_llm
            )
            actions_to_run: list[FollowUpSearchAction] = []
            hop_missing_info = ""

            if use_llm_this_hop and active_llm is not None:
                llm_escalated = True
                gap_calls += 1
                valid_pool_doc_ids = frozenset(c.doc_id for c in chunk_pool.values())
                decision, g_fail, inj_blk = analyze_gaps_with_llm(
                    query=plan.full_query,
                    ranked_docs=cur_docs,
                    cur_top_map=cur_top_map,
                    valid_pool_doc_ids=valid_pool_doc_ids,
                    available_source_types=available_source_types,
                    domain_id=domain_id,
                    prior_queries=prior_queries,
                    hop_index=hop_idx,
                    llm_complete_fn=active_llm,
                )
                gap_failures += g_fail
                injection_blocks += inj_blk

                if decision.parse_failed:
                    if hop_idx == 1:
                        did_ref_hop, rr_f = self._run_offline_cross_ref_followup(
                            principal=principal,
                            domain_id=domain_id,
                            full_query=plan.full_query,
                            cur_docs=cur_docs,
                            cur_top_map=cur_top_map,
                            chunk_pool=chunk_pool,
                            cos_by_id=cos_by_id,
                            fts_rank_by_id=fts_rank_by_id,
                            scored_chunks=scored_chunks,
                            ce_probs=ce_probs,
                            cross_refs_followed=cross_refs_followed,
                        )
                        reranker_failures += rr_f
                        seen_chunk_ids.update(ce_probs.keys())
                        if did_ref_hop:
                            hops_used = 2
                    break

                if decision.multi_doc_set_query:
                    multi_doc_mode = True
                force_det_followup = (
                    decision.sufficient
                    and hop_idx == 1
                    and not cross_refs_followed
                    and bool(gate.missing_cued_sources or gate.dangling_refs)
                )
                if decision.sufficient and not force_det_followup:
                    break
                if decision.follow_ups and not force_det_followup:
                    actions_to_run = list(decision.follow_ups[:3])
                    hop_missing_info = decision.missing_info
                    has_discovery = any(
                        a.tool not in ("read_doc_section", "doc_window", "read_full_doc")
                        for a in actions_to_run
                    )
                    if (
                        len(actions_to_run) < 3
                        and not has_discovery
                        and (multi_doc_mode or gate.missing_cued_sources or gate.dangling_refs)
                    ):
                        det_supp = build_deterministic_followup_actions(
                            repo=self.repo,
                            plan=plan,
                            ranked_docs=cur_docs,
                            cur_top_map=cur_top_map,
                            gate=gate,
                            already_followed=cross_refs_followed,
                        )
                        if det_supp:
                            actions_to_run.append(det_supp[0])
                else:
                    actions_to_run = build_deterministic_followup_actions(
                        repo=self.repo,
                        plan=plan,
                        ranked_docs=cur_docs,
                        cur_top_map=cur_top_map,
                        gate=gate,
                        already_followed=cross_refs_followed,
                    )
                    if not actions_to_run:
                        break
            else:
                if not self.confidence_gated and hop_idx > 1:
                    break
                actions_to_run = build_deterministic_followup_actions(
                    repo=self.repo,
                    plan=plan,
                    ranked_docs=cur_docs,
                    cur_top_map=cur_top_map,
                    gate=gate,
                    already_followed=cross_refs_followed,
                )
                if not actions_to_run:
                    if hop_idx == 1:
                        did_ref_hop, rr_f = self._run_offline_cross_ref_followup(
                            principal=principal,
                            domain_id=domain_id,
                            full_query=plan.full_query,
                            cur_docs=cur_docs,
                            cur_top_map=cur_top_map,
                            chunk_pool=chunk_pool,
                            cos_by_id=cos_by_id,
                            fts_rank_by_id=fts_rank_by_id,
                            scored_chunks=scored_chunks,
                            ce_probs=ce_probs,
                            cross_refs_followed=cross_refs_followed,
                        )
                        reranker_failures += rr_f
                        seen_chunk_ids.update(ce_probs.keys())
                        if did_ref_hop:
                            hops_used = 2
                    break

            prior_seen_docs = set(cur_docs[:10])
            unscored_hop_chunks: list[DocChunkRecord] = []
            hop_context_by_chunk_id: dict[UUID, str] = {}
            for action in actions_to_run[:3]:
                label = (
                    action.query
                    or action.pattern
                    or (
                        f"meta:{','.join(action.source_types)}"
                        if action.tool == "list_docs_by_metadata" and action.source_types
                        else (
                            f"sec:{action.doc_id}"
                            if action.tool == "read_doc_section" and action.doc_id
                            else f"{action.tool}:{action.doc_id}"
                        )
                    )
                )
                cross_refs_followed.append(label)
                if action.query:
                    prior_queries.append(action.query)
                added = self._execute_followup_action(
                    action=action,
                    principal=principal,
                    domain_id=domain_id,
                    primary_query=plan.full_query,
                    base_vec=base_vec,
                    emb_cache=emb_cache,
                    chunk_pool=chunk_pool,
                    cur_top_map=cur_top_map,
                    cos_by_id=cos_by_id,
                    fts_rank_by_id=fts_rank_by_id,
                )
                hop_ctx = (
                    action.query
                    or action.pattern
                    or action.section_query
                    or action.title_query
                    or hop_missing_info
                )
                for ch in added:
                    if ch.chunk_id not in seen_chunk_ids:
                        unscored_hop_chunks.append(ch)
                        if hop_ctx and ch.chunk_id not in hop_context_by_chunk_id:
                            hop_context_by_chunk_id[ch.chunk_id] = hop_ctx
                    elif (
                        self.confidence_gated
                        and ch.doc_id not in prior_seen_docs
                        and hop_ctx
                        and ch.chunk_id not in hop_context_by_chunk_id
                        and len(unscored_hop_chunks) < _FOLLOWUP_RERANK_POOL_CAP
                    ):
                        unscored_hop_chunks.append(ch)
                        hop_context_by_chunk_id[ch.chunk_id] = hop_ctx

            if not unscored_hop_chunks and hop_idx > 1:
                break

            hops_used = hop_idx + 1
            rrf_mid = self._compute_pool_rrf(list(chunk_pool.values()), cos_by_id, fts_rank_by_id)

            dedup_unscored = list({c.chunk_id: c for c in unscored_hop_chunks}.values())
            dedup_unscored.sort(
                key=lambda ch: (
                    1 if ch.doc_id not in prior_seen_docs else 0,
                    rrf_mid.get(ch.chunk_id, 0.0),
                ),
                reverse=True,
            )
            selected_hop_chunks: list[DocChunkRecord] = []
            selected_cids: set[UUID] = set()
            hop_doc_cnt: dict[str, int] = {}
            for ch in dedup_unscored:
                if len(selected_hop_chunks) >= _FOLLOWUP_RERANK_POOL_CAP:
                    break
                if hop_doc_cnt.get(ch.doc_id, 0) < 2:
                    selected_hop_chunks.append(ch)
                    selected_cids.add(ch.chunk_id)
                    hop_doc_cnt[ch.doc_id] = hop_doc_cnt.get(ch.doc_id, 0) + 1

            # Zero-DB-cost sweep of unscored chunk_pool tail & multi-chunk top-30 docs on Hop-2.
            if hop_idx == 1 and len(selected_hop_chunks) < _FOLLOWUP_RERANK_POOL_CAP:
                scored_doc_set = {c.doc_id for c in scored_chunks.values()}
                unscored_pool_sorted = sorted(
                    (
                        c
                        for c in chunk_pool.values()
                        if c.chunk_id not in seen_chunk_ids and c.chunk_id not in selected_cids
                    ),
                    key=lambda c: rrf_mid.get(c.chunk_id, 0.0),
                    reverse=True,
                )
                tail_doc_added = 0
                for ch in unscored_pool_sorted:
                    if (
                        len(selected_hop_chunks) >= _FOLLOWUP_RERANK_POOL_CAP
                        or tail_doc_added >= 16
                    ):
                        break
                    if ch.doc_id not in scored_doc_set and hop_doc_cnt.get(ch.doc_id, 0) == 0:
                        selected_hop_chunks.append(ch)
                        selected_cids.add(ch.chunk_id)
                        hop_doc_cnt[ch.doc_id] = 1
                        tail_doc_added += 1

                top_multi_docs = {
                    d
                    for d in cur_docs[:30]
                    if d in cur_top_map and ce_probs.get(cur_top_map[d].chunk_id, 0.0) >= 0.55
                }
                subchunk_added = 0
                for ch in unscored_pool_sorted:
                    if (
                        len(selected_hop_chunks) >= _FOLLOWUP_RERANK_POOL_CAP
                        or subchunk_added >= 10
                    ):
                        break
                    if ch.doc_id in top_multi_docs and hop_doc_cnt.get(ch.doc_id, 0) < 2:
                        selected_hop_chunks.append(ch)
                        selected_cids.add(ch.chunk_id)
                        hop_doc_cnt[ch.doc_id] = hop_doc_cnt.get(ch.doc_id, 0) + 1
                        subchunk_added += 1

            if not selected_hop_chunks:
                break

            hop_ce, hop_rr_fail = score_hop_candidates_query_conditioned(
                reranker=self.reranker,
                full_query=plan.full_query,
                chunks=selected_hop_chunks,
                prior_by_id=rrf_mid,
                hop_context_by_chunk_id=hop_context_by_chunk_id,
            )
            if hop_rr_fail:
                reranker_failures += 1
            for ch in selected_hop_chunks:
                seen_chunk_ids.add(ch.chunk_id)
                scored_chunks[ch.chunk_id] = ch
                ce_probs[ch.chunk_id] = hop_ce.get(ch.chunk_id, 0.0)
                if ch.doc_id not in hop1_doc_set and ch.doc_id not in hop_discovered_docs:
                    hop_discovered_docs.append(ch.doc_id)

            if not use_llm_this_hop:
                # Only continue to Hop 3 in $0 deterministic mode if new dangling refs emerged.
                next_docs, next_top_map, _ = _current_ranked_docs()
                if not find_dangling_cross_refs(next_docs, next_top_map, chunk_pool):
                    break

        # Final calibrated per-chunk and per-document scoring against the primary user query
        final_rrf = self._compute_pool_rrf(list(chunk_pool.values()), cos_by_id, fts_rank_by_id)
        chunk_cal_scores: dict[UUID, float] = {}
        doc_scores_all: dict[str, float] = {}
        doc_top_chunk: dict[str, DocChunkRecord] = {}
        for cid, ch in scored_chunks.items():
            cal = round(
                max(
                    0.0,
                    min(1.0, 0.85 * ce_probs.get(cid, 0.0) + 0.15 * final_rrf.get(cid, 0.0)),
                ),
                6,
            )
            chunk_cal_scores[cid] = cal
            if ch.doc_id not in doc_scores_all or cal > doc_scores_all[ch.doc_id]:
                doc_scores_all[ch.doc_id] = cal
                doc_top_chunk[ch.doc_id] = ch

        cap_docs = max(1, int(top_docs))
        ranked_docs = sorted(doc_scores_all, key=lambda d: doc_scores_all[d], reverse=True)[
            :cap_docs
        ]
        if not multi_doc_mode and should_promote_post_retrieval_multi_doc(
            {d: doc_scores_all.get(d, 0.0) for d in ranked_docs},
            [ch for ch in chunk_pool.values() if ch.doc_id in set(ranked_docs)],
        ):
            multi_doc_mode = True

        if not skip_window_hydration:
            self._hydrate_windows(
                principal,
                domain_id,
                [doc_top_chunk[d] for d in ranked_docs if d in doc_top_chunk],
                chunk_pool,
            )

        doc_chunks: dict[str, list[DocChunkRecord]] = defaultdict(list)
        for c in chunk_pool.values():
            doc_chunks[c.doc_id].append(c)

        final_chunks = self._pack_round_robin_chunks(
            ranked_docs=ranked_docs,
            doc_top_chunk=doc_top_chunk,
            doc_chunks=doc_chunks,
            chunk_scores=chunk_cal_scores,
            max_chunks_total=max_chunks_total,
        )

        effective_dates: dict[str, date | None] = {}
        distinct_dates: set[date] = set()
        for did in ranked_docs:
            d_list = sorted(doc_chunks[did], key=lambda c: (c.chunk_ordinal, str(c.chunk_id)))
            eff_d = next(
                (dt for dt in (extract_effective_doc_date(x) for x in d_list) if dt is not None),
                None,
            )
            effective_dates[did] = eff_d
            if eff_d is not None:
                distinct_dates.add(eff_d)

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return AgenticRetrievalResult(
            chunks=final_chunks,
            ranked_doc_ids=ranked_docs,
            doc_scores={d: doc_scores_all.get(d, 0.0) for d in ranked_docs},
            effective_dates=effective_dates,
            hops_used=hops_used,
            latency_ms=latency_ms,
            cross_refs_followed=cross_refs_followed,
            temporal_conflict_detected=len(distinct_dates) >= 2,
            multi_doc_mode=multi_doc_mode,
            hop_discovered_doc_ids=hop_discovered_docs,
            planner_calls=planner_calls,
            planner_failures=planner_failures,
            gap_calls=gap_calls,
            gap_failures=gap_failures,
            reranker_failures=reranker_failures,
            injection_blocks=injection_blocks,
            llm_escalated=llm_escalated,
            confidence_gate_reason=confidence_gate_reason,
        )
