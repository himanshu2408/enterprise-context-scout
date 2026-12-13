"""Pure Hop-2/3 follow-up selection and $0 fallback helpers (no subprocess/os/eval)."""

from __future__ import annotations

import logging
import re
from collections.abc import Callable, Collection, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import Any
from uuid import UUID

from context_scout.agents.workflow_pkg.agentic_doc_tools import (
    FollowUpSearchAction,
    QueryProbePlan,
    extract_grammatical_content_tokens,
)
from context_scout.db.schema import DocChunkRecord

logger = logging.getLogger(__name__)

FOLLOWUP_RERANK_POOL_CAP = 52
_CLAUSE_SPLIT_RE = re.compile(r"\s*(?:,|;|\band\b|\bwhile\b|\bwhereas\b)\s*", re.IGNORECASE)
_LOW_SIGNAL_PROBE_WORDS = frozenset(
    {
        "what",
        "which",
        "who",
        "whom",
        "whose",
        "when",
        "where",
        "why",
        "how",
        "does",
        "did",
        "was",
        "were",
        "are",
        "is",
        "the",
        "for",
        "between",
        "about",
        "also",
    }
)


def _interleave_action_buckets(
    *,
    action_buckets: Sequence[Sequence[DocChunkRecord]],
    prior_docs_set: set[str],
    rrf_mid: Mapping[UUID, float],
    fts_rank_by_id: Mapping[UUID, int] | None,
) -> list[DocChunkRecord]:
    """Sorts each bucket and round-robins across actions so no probe starves others."""
    fts_map = fts_rank_by_id or {}
    sorted_buckets: list[list[DocChunkRecord]] = []
    for bucket in action_buckets:
        if not bucket:
            continue
        b_dedup = list({c.chunk_id: c for c in bucket}.values())
        b_dedup.sort(
            key=lambda ch: (
                1 if ch.doc_id not in prior_docs_set else 0,
                1 if 1 <= fts_map.get(ch.chunk_id, -1) <= 15 else 0,
                rrf_mid.get(ch.chunk_id, 0.0),
                1 if ch.chunk_ordinal == 0 else 0,
                -int(ch.chunk_ordinal),
            ),
            reverse=True,
        )
        sorted_buckets.append(b_dedup)
    out: list[DocChunkRecord] = []
    seen_cids: set[UUID] = set()
    max_len = max((len(b) for b in sorted_buckets), default=0)
    for pos in range(max_len):
        for b in sorted_buckets:
            if pos < len(b):
                ch = b[pos]
                if ch.chunk_id not in seen_cids:
                    out.append(ch)
                    seen_cids.add(ch.chunk_id)
    return out


def select_hop_chunks_for_rerank(
    *,
    unscored_hop_chunks: Sequence[DocChunkRecord],
    chunk_pool: Mapping[UUID, DocChunkRecord],
    scored_chunks: Mapping[UUID, DocChunkRecord],
    seen_chunk_ids: Collection[UUID],
    prior_seen_docs: Collection[str],
    top_multi_docs: Collection[str],
    rrf_mid: Mapping[UUID, float],
    hop_idx: int,
    action_buckets: Sequence[Sequence[DocChunkRecord]] | None = None,
    fts_rank_by_id: Mapping[UUID, int] | None = None,
) -> list[DocChunkRecord]:
    """Two-pass Hop-2/3 selection with action interleaving and $0 Hop-1 pool-tail sweep."""
    prior_docs_set = set(prior_seen_docs)
    seen_set = set(seen_chunk_ids)
    if action_buckets:
        dedup = _interleave_action_buckets(
            action_buckets=action_buckets,
            prior_docs_set=prior_docs_set,
            rrf_mid=rrf_mid,
            fts_rank_by_id=fts_rank_by_id,
        )
        # Preserve any fallback unscored chunks not present in action_buckets
        in_dedup = {c.chunk_id for c in dedup}
        for ch in unscored_hop_chunks:
            if ch.chunk_id not in in_dedup:
                dedup.append(ch)
                in_dedup.add(ch.chunk_id)
    else:
        dedup = list({c.chunk_id: c for c in unscored_hop_chunks}.values())
        dedup.sort(
            key=lambda ch: (
                1 if ch.doc_id not in prior_docs_set else 0,
                rrf_mid.get(ch.chunk_id, 0.0),
                1 if ch.chunk_ordinal == 0 else 0,
                -int(ch.chunk_ordinal),
            ),
            reverse=True,
        )
    skip_tail = seen_set | {c.chunk_id for c in dedup}
    has_unscored_pool = hop_idx == 1 and any(
        c.chunk_id not in skip_tail for c in chunk_pool.values()
    )
    exp_cap = FOLLOWUP_RERANK_POOL_CAP - 16 if has_unscored_pool else FOLLOWUP_RERANK_POOL_CAP
    selected: list[DocChunkRecord] = []
    selected_cids: set[UUID] = set()
    hop_doc_cnt: dict[str, int] = {}
    for max_per_doc in (1, 2):
        for ch in dedup:
            if len(selected) >= exp_cap:
                break
            if ch.chunk_id not in selected_cids and hop_doc_cnt.get(ch.doc_id, 0) < max_per_doc:
                selected.append(ch)
                selected_cids.add(ch.chunk_id)
                hop_doc_cnt[ch.doc_id] = hop_doc_cnt.get(ch.doc_id, 0) + 1

    if hop_idx >= 1 and len(selected) < FOLLOWUP_RERANK_POOL_CAP:
        scored_doc_set = {c.doc_id for c in scored_chunks.values()}
        pool_skip = seen_set | selected_cids
        unscored_pool = sorted(
            (c for c in chunk_pool.values() if c.chunk_id not in pool_skip),
            key=lambda c: (
                rrf_mid.get(c.chunk_id, 0.0),
                1 if c.chunk_ordinal == 0 else 0,
                -int(c.chunk_ordinal),
            ),
            reverse=True,
        )
        tail_added = 0
        for ch in unscored_pool:
            if len(selected) >= FOLLOWUP_RERANK_POOL_CAP or tail_added >= 16:
                break
            if (
                ch.chunk_id in skip_tail
                or ch.doc_id in scored_doc_set
                or hop_doc_cnt.get(ch.doc_id)
            ):
                continue
            selected.append(ch)
            selected_cids.add(ch.chunk_id)
            hop_doc_cnt[ch.doc_id] = 1
            tail_added += 1

        top_multi = set(top_multi_docs)
        sub_added = 0
        for ch in unscored_pool:
            if len(selected) >= FOLLOWUP_RERANK_POOL_CAP or sub_added >= 10:
                break
            if ch.doc_id in top_multi and hop_doc_cnt.get(ch.doc_id, 0) < 2:
                selected.append(ch)
                selected_cids.add(ch.chunk_id)
                hop_doc_cnt[ch.doc_id] = hop_doc_cnt.get(ch.doc_id, 0) + 1
                sub_added += 1
    return selected


def build_low_ce_hop3_fallback_actions(
    *,
    repo: Any,
    plan: QueryProbePlan,
    already_followed: Sequence[str],
) -> list[FollowUpSearchAction]:
    """$0 Hop-3 clause-split + core-keyword hybrid probes when Hop-2 top_ce stays < 0.74."""
    has_hybrid = hasattr(repo, "fetch_agentic_candidate_pool")
    tool: Any = "hybrid" if has_hybrid else "lexical"
    if not has_hybrid and not hasattr(repo, "search_doc_chunks_lexical_exact"):
        return []
    tried = {" ".join(s.lower().split()) for s in already_followed if s}
    actions: list[FollowUpSearchAction] = []

    toks = [
        t
        for t in (extract_grammatical_content_tokens(plan.full_query) or list(plan.exact_terms))
        if t.lower() not in _LOW_SIGNAL_PROBE_WORDS and len(t) >= 3
    ]
    compact_q = " ".join(toks[:3]).strip()
    if compact_q and compact_q.lower() not in tried:
        actions.append(FollowUpSearchAction(tool=tool, query=compact_q))
        tried.add(compact_q.lower())
    elif len(toks) >= 2:
        pair_q = f"{toks[0]} {toks[-1]}".strip()
        if pair_q.lower() not in tried:
            actions.append(FollowUpSearchAction(tool=tool, query=pair_q))
            tried.add(pair_q.lower())

    raw_clauses = [
        " ".join(c.split()).strip(" ?.,;:")
        for c in _CLAUSE_SPLIT_RE.split(plan.full_query)
        if len(c.split()) >= 4
    ]
    if len(raw_clauses) >= 2 and len(actions) < 2:
        c0 = raw_clauses[0]
        if c0.lower() != plan.full_query.strip().lower() and c0.lower() not in tried:
            actions.append(FollowUpSearchAction(tool=tool, query=c0))
            tried.add(c0.lower())
    if len(toks) >= 5 and len(actions) < 2:
        span_q = " ".join(dict.fromkeys((toks[0], toks[-2], toks[-1]))).strip()
        if span_q and span_q.lower() not in tried:
            actions.append(FollowUpSearchAction(tool=tool, query=span_q))
    return actions[:2]


def execute_hop1_pool_tasks(
    *,
    tasks: Sequence[tuple[str, Callable[[], list[tuple[DocChunkRecord, float, int]]]]],
    can_parallel: bool,
    base_fallback_fn: Callable[[], list[tuple[DocChunkRecord, float, int]]],
) -> list[list[tuple[DocChunkRecord, float, int]]]:
    """Runs Hop-1 pool tasks and falls back to pure-HNSW if base FTS+HNSW times out."""

    def _run_one(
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
            if label == "base":
                try:
                    return base_fallback_fn()
                except Exception as fb_exc:
                    logger.warning(
                        "AgenticDocRetriever Hop-1 base HNSW fallback failed (%s): %s",
                        type(fb_exc).__name__,
                        fb_exc,
                    )
            return []

    if can_parallel:
        with ThreadPoolExecutor(max_workers=len(tasks)) as pool:
            return list(pool.map(lambda item: _run_one(*item), tasks))
    return [_run_one(lbl, fn) for lbl, fn in tasks]


def collect_hop_action_bucket(
    *,
    added: Sequence[DocChunkRecord],
    action: FollowUpSearchAction,
    confidence_gated: bool,
    active_hyde_query: str,
    is_enum: bool,
    low_ce: bool,
    hop_missing_info: str,
    seen_chunk_ids: Collection[UUID],
    prior_seen_docs: Collection[str],
    unscored_hop_chunks: list[DocChunkRecord],
    hop_context_by_chunk_id: dict[UUID, str],
    capped_cond_cids: set[UUID],
) -> list[DocChunkRecord]:
    """Filters Hop-2/3 action chunks, tracks conservative probe caps, and returns action bucket."""
    is_hyde = (
        confidence_gated
        and bool(active_hyde_query)
        and action.tool == "hybrid"
        and action.query == active_hyde_query
    )
    hop_ctx = (
        ""
        if is_hyde
        else (
            action.query
            or action.pattern
            or action.section_query
            or action.title_query
            or hop_missing_info
        )
    )
    is_probe_cap = confidence_gated and action.tool in ("lexical", "hybrid")
    allow_rescore = (
        confidence_gated
        and bool(hop_ctx)
        and ((not is_enum and low_ce) or (is_enum and action.tool != "hybrid"))
    )
    bucket: list[DocChunkRecord] = []
    rescore_added = 0
    for ch in added:
        if ch.chunk_id not in seen_chunk_ids:
            unscored_hop_chunks.append(ch)
            bucket.append(ch)
            if hop_ctx and ch.chunk_id not in hop_context_by_chunk_id:
                hop_context_by_chunk_id[ch.chunk_id] = hop_ctx
                if is_probe_cap:
                    capped_cond_cids.add(ch.chunk_id)
        elif (
            allow_rescore
            and ch.doc_id not in prior_seen_docs
            and ch.chunk_id not in hop_context_by_chunk_id
            and rescore_added < 12
        ):
            unscored_hop_chunks.append(ch)
            bucket.append(ch)
            hop_context_by_chunk_id[ch.chunk_id] = hop_ctx
            rescore_added += 1
            if is_probe_cap:
                capped_cond_cids.add(ch.chunk_id)
    return bucket


__all__ = [
    "FOLLOWUP_RERANK_POOL_CAP",
    "build_low_ce_hop3_fallback_actions",
    "collect_hop_action_bucket",
    "execute_hop1_pool_tasks",
    "select_hop_chunks_for_rerank",
]
