"""Bounded multi-hop AgenticDocRetriever (max_hops=3) over PG17 FORCE RLS tools."""

from __future__ import annotations

import inspect
import logging
import time
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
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
    call_repo_candidate_pool,
    call_repo_lexical_exact,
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
from context_scout.db.schema import DocChunkRecord
from context_scout.schemas.contracts import PrincipalContext, compute_normalized_rrf

logger = logging.getLogger(__name__)

# Standard Reciprocal Rank Fusion constant (Cormack et al., SIGIR 2009)
_RRF_K = 60
_HOP1_RERANK_POOL_CAP = 180
_FOLLOWUP_RERANK_POOL_CAP = 72
_MAX_HYDRATED_CHUNKS_PER_DOC = 3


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
        llm_complete_fn: Callable[[str, int], str] | None = None,
        max_hops: int = 3,
    ) -> None:
        self.repo = getattr(repo, "_repo", repo)
        self.reranker = reranker
        self.embed_fn = embed_fn
        self.llm_complete_fn = llm_complete_fn
        self.max_hops = max(1, min(int(max_hops), 3))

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
        base_vec: list[float] | None,
        emb_cache: dict[str, list[float]],
        chunk_pool: dict[UUID, DocChunkRecord],
        cur_top_map: Mapping[str, DocChunkRecord],
        cos_by_id: dict[UUID, float],
        fts_rank_by_id: dict[UUID, int],
    ) -> list[DocChunkRecord]:
        discovered: list[DocChunkRecord] = []
        if action.tool == "read_full_doc" and action.doc_id:
            known_doc_ids = {c.doc_id for c in chunk_pool.values()}
            if action.doc_id not in known_doc_ids:
                logger.warning(
                    "Ignored read_full_doc request for doc_id=%r absent from candidate pool.",
                    action.doc_id,
                )
                return []
            if hasattr(self.repo, "fetch_full_documents_by_ids"):
                by_doc = self.repo.fetch_full_documents_by_ids(
                    principal,
                    domain_id,
                    [action.doc_id],
                    max_chunks_per_doc=24,
                )
                for wc in by_doc.get(action.doc_id, ()):
                    chunk_pool[wc.chunk_id] = wc
                    discovered.append(wc)
            elif hasattr(self.repo, "fetch_doc_chunk_windows"):
                for wc in self.repo.fetch_doc_chunk_windows(
                    principal,
                    domain_id,
                    [(action.doc_id, 0)],
                    window_radius=12,
                    max_chunks_per_doc=24,
                ):
                    chunk_pool[wc.chunk_id] = wc
                    discovered.append(wc)
            return discovered

        if action.tool == "doc_window" and action.doc_id:
            known_doc_ids = {c.doc_id for c in chunk_pool.values()}
            if action.doc_id not in known_doc_ids:
                logger.warning(
                    "Ignored doc_window request for doc_id=%r absent from candidate pool.",
                    action.doc_id,
                )
                return []
            anchor_chunk = cur_top_map.get(action.doc_id) or next(
                (c for c in chunk_pool.values() if c.doc_id == action.doc_id),
                None,
            )
            eff_center_ord = (
                action.center_ordinal
                if action.center_ordinal is not None
                else (anchor_chunk.chunk_ordinal if anchor_chunk is not None else 0)
            )
            if hasattr(self.repo, "fetch_doc_chunk_windows"):
                for wc in self.repo.fetch_doc_chunk_windows(
                    principal,
                    domain_id,
                    [(action.doc_id, eff_center_ord)],
                    window_radius=2,
                    max_chunks_per_doc=4,
                ):
                    chunk_pool[wc.chunk_id] = wc
                    discovered.append(wc)
            return discovered

        if action.tool == "hybrid" and hasattr(self.repo, "fetch_agentic_candidate_pool"):
            sub_vec = self._safe_embed(action.query, emb_cache) or base_vec
            if sub_vec:
                sub_plan = build_syntactic_query_probes(action.query)
                rows: list[tuple[DocChunkRecord, float, int]] = []
                try:
                    rows = call_repo_candidate_pool(
                        self.repo,
                        principal,
                        domain_id,
                        sub_vec,
                        sub_plan.websearch_probes,
                        vec_limit=120,
                        per_probe_limit=40,
                        source_types=action.source_types or None,
                        published_after=action.published_after,
                        published_before=action.published_before,
                        title_query=action.title_query,
                    )
                except Exception as exc:
                    logger.warning(
                        "AgenticDocRetriever hybrid follow-up failed (%s): %s; retrying unfiltered",
                        type(exc).__name__,
                        exc,
                    )
                    rows = []
                if not rows and (action.source_types or action.title_query):
                    try:
                        rows = call_repo_candidate_pool(
                            self.repo,
                            principal,
                            domain_id,
                            sub_vec,
                            sub_plan.websearch_probes,
                            vec_limit=120,
                            per_probe_limit=40,
                        )
                    except Exception as exc:
                        logger.warning(
                            "AgenticDocRetriever unfiltered hybrid follow-up failed (%s): %s",
                            type(exc).__name__,
                            exc,
                        )
                        rows = []
                discovered.extend(
                    self._merge_pool_rows(rows, chunk_pool, cos_by_id, fts_rank_by_id)
                )
                return discovered

        if hasattr(self.repo, "search_doc_chunks_lexical_exact"):
            terms = extract_grammatical_content_tokens(action.query) or (
                [action.query] if action.query else []
            )
            try:
                lex_hits = call_repo_lexical_exact(
                    self.repo,
                    principal,
                    domain_id,
                    terms,
                    source_types=action.source_types or None,
                    published_after=action.published_after,
                    published_before=action.published_before,
                    title_query=action.title_query,
                    top_k=25,
                )
            except Exception as exc:
                logger.warning(
                    "AgenticDocRetriever lexical follow-up failed (%s): %s",
                    type(exc).__name__,
                    exc,
                )
                lex_hits = []
            if not lex_hits and (action.source_types or action.title_query) and terms:
                lex_hits = call_repo_lexical_exact(
                    self.repo,
                    principal,
                    domain_id,
                    terms,
                    top_k=25,
                )
            for idx, c in enumerate(lex_hits, start=1):
                chunk_pool[c.chunk_id] = c
                prev = fts_rank_by_id.get(c.chunk_id, -1)
                fts_rank_by_id[c.chunk_id] = idx if prev <= 0 else min(prev, idx)
                discovered.append(c)
        return discovered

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
        ref_hits = call_repo_lexical_exact(
            self.repo,
            principal,
            domain_id,
            dangling_refs,
            phrase_queries=refs.quoted_titles[:3],
            top_k=15,
        )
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
    ) -> AgenticRetrievalResult:
        """Executes bounded 1..3-hop Search-Read-Gap retrieval with round-robin hydration."""
        t0 = time.perf_counter()
        active_llm = llm_complete_fn if llm_complete_fn is not None else self.llm_complete_fn
        available_source_types = (
            resolve_domain_source_types(self.repo, principal, domain_id)
            if active_llm is not None
            else ()
        )
        plan, planner_calls, planner_failures = plan_hop1_probes_with_llm(
            query,
            active_llm,
            available_source_types=available_source_types,
        )
        gap_calls = 0
        gap_failures = 0
        reranker_failures = 0
        injection_blocks = 0

        emb_cache: dict[str, list[float]] = {}
        if query_embedding:
            emb_cache[plan.full_query] = list(query_embedding)
        base_vec = (
            list(query_embedding)
            if query_embedding
            else self._safe_embed(plan.full_query, emb_cache)
        )

        chunk_pool: dict[UUID, DocChunkRecord] = {}
        cos_by_id: dict[UUID, float] = {}
        fts_rank_by_id: dict[UUID, int] = {}
        cross_refs_followed: list[str] = []
        prior_queries: list[str] = list(dict.fromkeys([plan.full_query, *plan.websearch_probes]))

        # Hop 1: Probe #0 (always unfiltered HNSW LIMIT 300 + ranked FTS) + orthogonal LLM probes
        if base_vec and hasattr(self.repo, "fetch_agentic_candidate_pool"):
            rows0 = call_repo_candidate_pool(
                self.repo,
                principal,
                domain_id,
                base_vec,
                plan.websearch_probes,
                vec_limit=300,
                per_probe_limit=50,
            )
            self._merge_pool_rows(rows0, chunk_pool, cos_by_id, fts_rank_by_id)

            if plan.semantic_probe:
                sem_vec = self._safe_embed(plan.semantic_probe, emb_cache)
                if sem_vec:
                    prior_queries.append(plan.semantic_probe)
                    sem_rows = call_repo_candidate_pool(
                        self.repo,
                        principal,
                        domain_id,
                        sem_vec,
                        [plan.semantic_probe],
                        vec_limit=150,
                        per_probe_limit=40,
                    )
                    self._merge_pool_rows(sem_rows, chunk_pool, cos_by_id, fts_rank_by_id)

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
                try:
                    filt_rows = call_repo_candidate_pool(
                        self.repo,
                        principal,
                        domain_id,
                        base_vec,
                        filt_probes,
                        vec_limit=150 if plan.source_types else 120,
                        per_probe_limit=50 if plan.source_types else 40,
                        source_types=plan.source_types or None,
                        published_after=plan.published_after,
                        published_before=plan.published_before,
                        title_query=plan.title_query,
                    )
                    self._merge_pool_rows(filt_rows, chunk_pool, cos_by_id, fts_rank_by_id)
                except Exception as exc:
                    logger.warning(
                        "AgenticDocRetriever Hop-0 additive filtered probe failed (%s): %s",
                        type(exc).__name__,
                        exc,
                    )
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
        hop1_sorted = sorted(hop1_all, key=lambda x: hop1_rrf.get(x.chunk_id, 0.0), reverse=True)
        # Per-source-type stratified reservation so non-wiki connectors (gmail, slack,
        # fireflies, jira, linear, github) are never starved out of cross-encoder scoring.
        per_src_reserved: dict[str, int] = {}
        for c in hop1_sorted:
            if len(scored_chunks) >= _HOP1_RERANK_POOL_CAP:
                break
            src_k = str(getattr(c, "source_type", "") or "").strip().lower()
            if not src_k or per_src_reserved.get(src_k, 0) >= 12:
                continue
            if per_doc_hop1.get(c.doc_id, 0) < 2:
                scored_chunks[c.chunk_id] = c
                per_doc_hop1[c.doc_id] = per_doc_hop1.get(c.doc_id, 0) + 1
                per_src_reserved[src_k] = per_src_reserved.get(src_k, 0) + 1
        for c in hop1_sorted:
            if len(scored_chunks) >= _HOP1_RERANK_POOL_CAP:
                break
            if c.chunk_id in scored_chunks:
                continue
            if per_doc_hop1.get(c.doc_id, 0) < 3:
                scored_chunks[c.chunk_id] = c
                per_doc_hop1[c.doc_id] = per_doc_hop1.get(c.doc_id, 0) + 1

        ce_probs, hop1_rr_fail = self._score_candidates(
            plan.full_query, list(scored_chunks.values()), hop1_rrf
        )
        if hop1_rr_fail:
            reranker_failures += 1

        hops_used = 1
        multi_doc_mode = plan.multi_doc_enumeration
        hop_discovered_docs: list[str] = []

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

        # Hops 2..max_hops: Iterative Read-Gap-Search Loop
        for hop_idx in range(1, self.max_hops):
            cur_docs, cur_top_map, _ = _current_ranked_docs()
            if not cur_docs:
                break

            if active_llm is not None:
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
                        if did_ref_hop:
                            hops_used = 2
                    break

                if decision.multi_doc_set_query:
                    multi_doc_mode = True
                if decision.sufficient or not decision.follow_ups:
                    break

                prior_seen_docs = set(cur_docs[: max(10, top_docs)])
                unscored_hop_chunks: list[DocChunkRecord] = []
                for action in decision.follow_ups[:3]:
                    label = action.query or f"{action.tool}:{action.doc_id}"
                    cross_refs_followed.append(label)
                    if action.query:
                        prior_queries.append(action.query)
                    added = self._execute_followup_action(
                        action=action,
                        principal=principal,
                        domain_id=domain_id,
                        base_vec=base_vec,
                        emb_cache=emb_cache,
                        chunk_pool=chunk_pool,
                        cur_top_map=cur_top_map,
                        cos_by_id=cos_by_id,
                        fts_rank_by_id=fts_rank_by_id,
                    )
                    for ch in added:
                        if ch.chunk_id not in ce_probs:
                            unscored_hop_chunks.append(ch)

                if not unscored_hop_chunks:
                    break

                hops_used = hop_idx + 1
                rrf_mid = self._compute_pool_rrf(
                    list(chunk_pool.values()), cos_by_id, fts_rank_by_id
                )

                dedup_unscored = list({c.chunk_id: c for c in unscored_hop_chunks}.values())
                dedup_unscored.sort(
                    key=lambda ch: (
                        1 if ch.doc_id not in prior_seen_docs else 0,
                        rrf_mid.get(ch.chunk_id, 0.0),
                    ),
                    reverse=True,
                )
                selected_hop_chunks: list[DocChunkRecord] = []
                hop_doc_cnt: dict[str, int] = {}
                for ch in dedup_unscored:
                    if len(selected_hop_chunks) >= _FOLLOWUP_RERANK_POOL_CAP:
                        break
                    if hop_doc_cnt.get(ch.doc_id, 0) < 2:
                        selected_hop_chunks.append(ch)
                        hop_doc_cnt[ch.doc_id] = hop_doc_cnt.get(ch.doc_id, 0) + 1

                # Score strictly against the primary user query so drifted subqueries
                # cannot inflate final document relevance scores.
                hop_ce, hop_rr_fail = self._score_candidates(
                    plan.full_query, selected_hop_chunks, rrf_mid
                )
                if hop_rr_fail:
                    reranker_failures += 1
                for ch in selected_hop_chunks:
                    scored_chunks[ch.chunk_id] = ch
                    ce_probs[ch.chunk_id] = hop_ce.get(ch.chunk_id, 0.0)
                    if ch.doc_id not in hop1_doc_set and ch.doc_id not in hop_discovered_docs:
                        hop_discovered_docs.append(ch.doc_id)
            else:
                if hop_idx > 1:
                    break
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
                if did_ref_hop:
                    hops_used = 2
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
        )
