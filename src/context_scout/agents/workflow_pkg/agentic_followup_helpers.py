"""Pure Hop-2/3 follow-up selection and $0 fallback helpers (no subprocess/os/eval)."""

from __future__ import annotations

import logging
import math
import os
import re
from collections import defaultdict
from collections.abc import Callable, Collection, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Literal
from uuid import UUID

from context_scout.agents.workflow_pkg.agentic_doc_tools import (
    FollowUpSearchAction,
    QueryProbePlan,
    extract_grammatical_content_tokens,
)
from context_scout.agents.workflow_pkg.evidence_conditioned_escalation import (
    WHOLE_DOC_MAX_CHUNKS,
    run_deterministic_anchor_sql_expansion,
)
from context_scout.db.repos.pg_lexical_bm25 import is_pg_bm25_enabled
from context_scout.db.schema import DocChunkRecord
from context_scout.retrieval.coverage_select import (
    calibrate_deferred_stage2_scores,
    merge_stage2_with_aspect_coverage,
)
from context_scout.retrieval.doc_aggregation import (
    aggregate_top3_chunk_doc_scores,
    run_2stage_merged_doc_cascade,
)
from context_scout.schemas.contracts import PrincipalContext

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


def resolve_stage1_fusion_mode(mode: str | None = None) -> Literal["rrf", "dbsf"]:
    """Resolves Hop-1 Stage-1 fusion mode ('rrf' or 'dbsf') from arg or SCOUT_STAGE1_FUSION_MODE."""
    raw = (mode if mode is not None else os.environ.get("SCOUT_STAGE1_FUSION_MODE", "")).strip()
    return "dbsf" if raw.lower() == "dbsf" else "rrf"


def deduplicate_hop1_pool_per_doc(
    chunks: Sequence[DocChunkRecord],
    cos_by_id: Mapping[UUID, float],
    fts_rank_by_id: Mapping[UUID, int],
    *,
    max_chunks_per_doc: int = 2,
) -> list[DocChunkRecord]:
    """Caps Hop-1 fusion pool at <=max_chunks_per_doc, preserving top-cos & top-FTS anchors."""
    cap = max(1, int(max_chunks_per_doc))
    if not chunks:
        return []
    by_doc: dict[str, list[DocChunkRecord]] = defaultdict(list)
    for ch in chunks:
        by_doc[ch.doc_id].append(ch)
    kept_ids: set[UUID] = set()
    for doc_chunks in by_doc.values():
        if len(doc_chunks) <= cap:
            for ch in doc_chunks:
                kept_ids.add(ch.chunk_id)
            continue
        chosen: list[DocChunkRecord] = []
        chosen_ids: set[UUID] = set()
        cos_hits = [c for c in doc_chunks if cos_by_id.get(c.chunk_id, 0.0) > 0.0]
        if cos_hits:
            best_cos = max(
                cos_hits,
                key=lambda c: (
                    cos_by_id.get(c.chunk_id, 0.0),
                    1 if fts_rank_by_id.get(c.chunk_id, -1) > 0 else 0,
                    -fts_rank_by_id.get(c.chunk_id, 999999),
                    1 if c.chunk_ordinal == 0 else 0,
                    -int(c.chunk_ordinal),
                ),
            )
            chosen.append(best_cos)
            chosen_ids.add(best_cos.chunk_id)
        fts_hits = [c for c in doc_chunks if fts_rank_by_id.get(c.chunk_id, -1) > 0]
        if len(chosen) < cap and fts_hits:
            best_fts = min(
                fts_hits,
                key=lambda c: (
                    fts_rank_by_id[c.chunk_id],
                    -cos_by_id.get(c.chunk_id, 0.0),
                    0 if c.chunk_ordinal == 0 else 1,
                    int(c.chunk_ordinal),
                ),
            )
            if best_fts.chunk_id not in chosen_ids:
                chosen.append(best_fts)
                chosen_ids.add(best_fts.chunk_id)
        if len(chosen) < cap:
            rest = sorted(
                (c for c in doc_chunks if c.chunk_id not in chosen_ids),
                key=lambda c: (
                    1 if fts_rank_by_id.get(c.chunk_id, -1) > 0 else 0,
                    cos_by_id.get(c.chunk_id, 0.0),
                    -fts_rank_by_id.get(c.chunk_id, 999999)
                    if fts_rank_by_id.get(c.chunk_id, -1) > 0
                    else 0,
                    1 if c.chunk_ordinal == 0 else 0,
                    -int(c.chunk_ordinal),
                ),
                reverse=True,
            )
            chosen.extend(rest[: cap - len(chosen)])
        for ch in chosen[:cap]:
            kept_ids.add(ch.chunk_id)
    return [ch for ch in chunks if ch.chunk_id in kept_ids]


def compute_pool_dbsf(
    chunks: Sequence[DocChunkRecord],
    cos_by_id: Mapping[UUID, float],
    fts_rank_by_id: Mapping[UUID, int],
) -> dict[UUID, float]:
    """2-channel zero-anchored 3-sigma DBSF over dense cosine and FTS rank strength."""
    if not chunks:
        return {}

    def _zero_anchored_3sigma(raw_map: Mapping[UUID, float]) -> dict[UUID, float]:
        vals = [v for v in raw_map.values() if v > 0.0]
        if not vals:
            return {}
        n = float(len(vals))
        mu = sum(vals) / n
        var = sum((v - mu) ** 2 for v in vals) / n
        std = math.sqrt(var)
        lo = max(0.0, mu - 3.0 * std)
        hi = mu + 3.0 * std
        span = hi - lo
        if span <= 1e-9:
            return {cid: 1.0 for cid, v in raw_map.items() if v > 0.0}
        return {cid: max(0.0, min(1.0, (v - lo) / span)) for cid, v in raw_map.items() if v > 0.0}

    raw_vec = {
        c.chunk_id: float(cos_by_id.get(c.chunk_id, 0.0))
        for c in chunks
        if cos_by_id.get(c.chunk_id, 0.0) > 0.0
    }
    raw_lex = {
        c.chunk_id: 1.0 / (10.0 + float(fts_rank_by_id[c.chunk_id]))
        for c in chunks
        if fts_rank_by_id.get(c.chunk_id, -1) > 0
    }
    norm_vec = _zero_anchored_3sigma(raw_vec)
    norm_lex = _zero_anchored_3sigma(raw_lex)
    return {
        c.chunk_id: round(
            0.5 * norm_vec.get(c.chunk_id, 0.0) + 0.5 * norm_lex.get(c.chunk_id, 0.0), 6
        )
        for c in chunks
    }


def compute_pool_rrf(
    chunks: Sequence[DocChunkRecord],
    cos_by_id: Mapping[UUID, float],
    fts_rank_by_id: Mapping[UUID, int],
    *,
    rrf_k: int = 60,
    vec_weight: float = 1.0,
    lex_weight: float | None = None,
) -> dict[UUID, float]:
    """Computes normalized RRF (k=60): 1.0/0.55 with PG BM25 active, 1.0/1.0 in legacy mode."""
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
    eff_lex = (0.55 if is_pg_bm25_enabled() else 1.0) if lex_weight is None else lex_weight
    v_w = max(0.0, float(vec_weight))
    l_w = max(0.0, float(eff_lex))
    denom = max(1e-9, (v_w + l_w) * (1.0 / (rrf_k + 1.0)))
    return {
        c.chunk_id: round(
            min(
                max(
                    (v_w / (rrf_k + v_rank[c.chunk_id]) + l_w / (rrf_k + f_rank[c.chunk_id]))
                    / denom,
                    0.0,
                ),
                1.0,
            ),
            6,
        )
        for c in chunks
    }


def compute_pool_stage1_scores(
    chunks: Sequence[DocChunkRecord],
    cos_by_id: Mapping[UUID, float],
    fts_rank_by_id: Mapping[UUID, int],
    *,
    fusion_mode: str | None = None,
) -> dict[UUID, float]:
    """Dispatches Stage-1 fusion between k=60 RRF and 2-channel 3-sigma DBSF."""
    if resolve_stage1_fusion_mode(fusion_mode) == "dbsf":
        return compute_pool_dbsf(chunks, cos_by_id, fts_rank_by_id)
    return compute_pool_rrf(chunks, cos_by_id, fts_rank_by_id)


def build_hop1_stage_rankings(
    chunks: Sequence[DocChunkRecord],
    cos_by_id: Mapping[UUID, float],
    fts_rank_by_id: Mapping[UUID, int],
    fused_scores: Mapping[UUID, float],
) -> dict[str, list[str]]:
    """Extracts uncapped Stage-1 unique doc_id rankings (dense_only, lexical_only, fused_stage1)."""

    def _unique_docs(ordered: Sequence[DocChunkRecord]) -> list[str]:
        out: list[str] = []
        seen: set[str] = set()
        for ch in ordered:
            if ch.doc_id not in seen:
                seen.add(ch.doc_id)
                out.append(ch.doc_id)
        return out

    dense_sorted = sorted(
        (c for c in chunks if cos_by_id.get(c.chunk_id, 0.0) > 0.0),
        key=lambda c: (cos_by_id.get(c.chunk_id, 0.0), str(c.chunk_id)),
        reverse=True,
    )
    lex_sorted = sorted(
        (c for c in chunks if fts_rank_by_id.get(c.chunk_id, -1) > 0),
        key=lambda c: (
            fts_rank_by_id[c.chunk_id],
            -cos_by_id.get(c.chunk_id, 0.0),
            str(c.chunk_id),
        ),
    )
    fused_sorted = sorted(
        chunks,
        key=lambda c: (
            fused_scores.get(c.chunk_id, 0.0),
            1 if c.chunk_ordinal == 0 else 0,
            -int(c.chunk_ordinal),
        ),
        reverse=True,
    )
    return {
        "dense_only": _unique_docs(dense_sorted),
        "lexical_only": _unique_docs(lex_sorted),
        "fused_stage1": _unique_docs(fused_sorted),
    }


def build_concise_title_boost(plan: QueryProbePlan) -> str | None:
    """Selects selective >=2-term title boost preserving short IDs/acronyms."""
    if plan.title_query:
        return plan.title_query
    raw_terms = (
        list(plan.exact_terms[:5]) or extract_grammatical_content_tokens(plan.full_query)[:5]
    )
    clean = [
        t
        for t in raw_terms
        if " " not in t and (len(t) >= 4 or any(c.isdigit() for c in t) or t.isupper())
    ][:3]
    if len(clean) >= 2:
        return " ".join(clean[:2])
    if len(clean) == 1 and (any(c.isdigit() for c in clean[0]) or clean[0].isupper()):
        return clean[0]
    if plan.phrase_queries:
        return str(plan.phrase_queries[0])
    return None


def build_best_dense_chunk_by_doc(
    chunks: Sequence[DocChunkRecord],
    cos_by_id: Mapping[UUID, float],
) -> dict[str, DocChunkRecord]:
    """Maps each doc_id to its highest-cosine chunk so 2-slot selection keeps semantic peaks."""
    best: dict[str, DocChunkRecord] = {}
    for ch in chunks:
        prev = best.get(ch.doc_id)
        if prev is None or cos_by_id.get(ch.chunk_id, 0.0) > cos_by_id.get(prev.chunk_id, 0.0):
            best[ch.doc_id] = ch
    return best


def pick_second_hop1_chunk_with_dense_diversity(
    candidate: DocChunkRecord,
    *,
    per_doc_count: int,
    best_dense_by_doc: Mapping[str, DocChunkRecord],
    scored_chunks: Mapping[UUID, DocChunkRecord],
) -> DocChunkRecord:
    """When adding slot #2 for a doc, prefers its top dense chunk if not already selected."""
    if per_doc_count == 1:
        dense_c = best_dense_by_doc.get(candidate.doc_id)
        if dense_c is not None and dense_c.chunk_id not in scored_chunks:
            return dense_c
    return candidate


def fill_hop1_second_slot_pass(
    *,
    hop1_rrf_pool: Sequence[DocChunkRecord],
    scored_chunks: dict[UUID, DocChunkRecord],
    per_doc_hop1: dict[str, int],
    best_dense_by_doc: Mapping[str, DocChunkRecord],
    rerank_cap: int,
    allowed_doc_ids: Collection[str] | None = None,
    max_slots_added: int | None = None,
) -> int:
    """Fills up to 2 chunks/doc in Hop-1 while preserving each doc's top-cosine chunk."""
    added = 0
    for c in hop1_rrf_pool:
        if len(scored_chunks) >= rerank_cap:
            break
        if max_slots_added is not None and added >= max_slots_added:
            break
        if c.chunk_id in scored_chunks:
            continue
        if allowed_doc_ids is not None and c.doc_id not in allowed_doc_ids:
            continue
        cur_doc_cnt = per_doc_hop1.get(c.doc_id, 0)
        if cur_doc_cnt < 2:
            chosen = pick_second_hop1_chunk_with_dense_diversity(
                c,
                per_doc_count=cur_doc_cnt,
                best_dense_by_doc=best_dense_by_doc,
                scored_chunks=scored_chunks,
            )
            scored_chunks[chosen.chunk_id] = chosen
            per_doc_hop1[chosen.doc_id] = cur_doc_cnt + 1
            added += 1
    return added


def _select_hop1_legacy_passes(
    *,
    hop1_sorted_all: Sequence[DocChunkRecord],
    hop1_rrf_pool: Sequence[DocChunkRecord],
    scored_chunks: dict[UUID, DocChunkRecord],
    per_doc_hop1: dict[str, int],
    pool_doc_counts: Mapping[str, int],
    rerank_cap: int,
) -> None:
    """Preserves legacy Tier-1A Pass 2-4 Hop-1 selection when SCOUT_ENABLE_PG_BM25 is off."""
    top_rrf_docs: list[str] = []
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
    top_anchor_set = set(top_rrf_docs) | set(top_multi_hit_docs)
    for c in hop1_rrf_pool:
        if len(scored_chunks) >= rerank_cap:
            break
        if c.chunk_id in scored_chunks:
            continue
        max_allowed = 2 if c.doc_id in top_anchor_set else 0
        if per_doc_hop1.get(c.doc_id, 0) < max_allowed:
            scored_chunks[c.chunk_id] = c
            per_doc_hop1[c.doc_id] = per_doc_hop1.get(c.doc_id, 0) + 1
    for c in hop1_sorted_all:
        if len(scored_chunks) >= rerank_cap:
            break
        if c.chunk_id in scored_chunks:
            continue
        if per_doc_hop1.get(c.doc_id, 0) < 1:
            scored_chunks[c.chunk_id] = c
            per_doc_hop1[c.doc_id] = 1
    for c in hop1_rrf_pool:
        if len(scored_chunks) >= rerank_cap:
            break
        if c.chunk_id in scored_chunks:
            continue
        if per_doc_hop1.get(c.doc_id, 0) < 2:
            scored_chunks[c.chunk_id] = c
            per_doc_hop1[c.doc_id] = per_doc_hop1.get(c.doc_id, 0) + 1


def select_hop1_breadth_and_second_slots(
    *,
    hop1_all: Sequence[DocChunkRecord],
    hop1_sorted_all: Sequence[DocChunkRecord],
    hop1_rrf_pool: Sequence[DocChunkRecord],
    scored_chunks: dict[UUID, DocChunkRecord],
    per_doc_hop1: dict[str, int],
    cos_by_id: Mapping[UUID, float],
    fts_rank_by_id: Mapping[UUID, int],
    rerank_cap: int,
    pool_doc_counts: Mapping[str, int] | None = None,
    max_pre_breadth_second_slots: int = 15,
    bm25_doc_reserve: int = 35,
    dense_doc_reserve: int = 150,
) -> None:
    """Balances Pass 2 (<=15 anchor slot-2s), Pass 3 (BM25 + dense doc breadth), and Pass 4."""
    if not is_pg_bm25_enabled():
        _select_hop1_legacy_passes(
            hop1_sorted_all=hop1_sorted_all,
            hop1_rrf_pool=hop1_rrf_pool,
            scored_chunks=scored_chunks,
            per_doc_hop1=per_doc_hop1,
            pool_doc_counts=pool_doc_counts or {},
            rerank_cap=rerank_cap,
        )
        return
    top_rrf_docs: list[str] = []
    for c in hop1_rrf_pool:
        if c.doc_id not in top_rrf_docs:
            top_rrf_docs.append(c.doc_id)
            if len(top_rrf_docs) >= 15:
                break
    best_dense_by_doc = build_best_dense_chunk_by_doc(hop1_all, cos_by_id)
    top_rrf_set = set(top_rrf_docs)
    by_doc_rrf: dict[str, list[DocChunkRecord]] = defaultdict(list)
    for c in hop1_rrf_pool:
        if c.doc_id in top_rrf_set:
            by_doc_rrf[c.doc_id].append(c)
    second_added = 0
    for did in top_rrf_docs:
        if len(scored_chunks) >= rerank_cap:
            break
        cands_did = by_doc_rrf.get(did, ())
        if per_doc_hop1.get(did, 0) < 1 and cands_did:
            first_c = next((x for x in cands_did if x.chunk_id not in scored_chunks), None)
            if first_c is not None:
                scored_chunks[first_c.chunk_id] = first_c
                per_doc_hop1[did] = per_doc_hop1.get(did, 0) + 1
        if len(scored_chunks) >= rerank_cap or second_added >= max_pre_breadth_second_slots:
            continue
        if per_doc_hop1.get(did, 0) == 1:
            dense_c = best_dense_by_doc.get(did)
            chosen = (
                dense_c
                if (dense_c is not None and dense_c.chunk_id not in scored_chunks)
                else next((x for x in cands_did if x.chunk_id not in scored_chunks), None)
            )
            if chosen is not None:
                scored_chunks[chosen.chunk_id] = chosen
                per_doc_hop1[did] = 2
                second_added += 1

    # Pass 3a: Reserve top-BM25 unique docs so lexical-only matches never starve under cap=200.
    fts_sorted = sorted(
        (c for c in hop1_sorted_all if fts_rank_by_id.get(c.chunk_id, -1) > 0),
        key=lambda c: (fts_rank_by_id[c.chunk_id], -cos_by_id.get(c.chunk_id, 0.0)),
    )
    bm25_top_seen: set[str] = set()
    for c in fts_sorted:
        if len(scored_chunks) >= rerank_cap:
            break
        bm25_top_seen.add(c.doc_id)
        if len(bm25_top_seen) > bm25_doc_reserve:
            break
        if c.chunk_id in scored_chunks or per_doc_hop1.get(c.doc_id, 0) >= 1:
            continue
        scored_chunks[c.chunk_id] = c
        per_doc_hop1[c.doc_id] = 1

    # Pass 3b: Reserve top-cosine unique docs so semantic ranks #90..#165 enter Stage-2A.
    dense_sorted = sorted(
        (c for c in hop1_sorted_all if cos_by_id.get(c.chunk_id, 0.0) > 0.0),
        key=lambda c: (cos_by_id.get(c.chunk_id, 0.0), str(c.chunk_id)),
        reverse=True,
    )
    dense_top_seen: set[str] = set()
    for c in dense_sorted:
        if len(scored_chunks) >= rerank_cap:
            break
        dense_top_seen.add(c.doc_id)
        if len(dense_top_seen) > dense_doc_reserve:
            break
        if c.chunk_id in scored_chunks or per_doc_hop1.get(c.doc_id, 0) >= 1:
            continue
        scored_chunks[c.chunk_id] = c
        per_doc_hop1[c.doc_id] = 1

    # Pass 3c: Fill any remaining unique-doc breadth in dense-primary weighted RRF order.
    for c in hop1_sorted_all:
        if len(scored_chunks) >= rerank_cap:
            break
        if c.chunk_id not in scored_chunks and per_doc_hop1.get(c.doc_id, 0) < 1:
            scored_chunks[c.chunk_id] = c
            per_doc_hop1[c.doc_id] = 1

    # Pass 4: Fill remaining capacity up to 2 chunks/doc across top-220 RRF pool.
    fill_hop1_second_slot_pass(
        hop1_rrf_pool=hop1_rrf_pool,
        scored_chunks=scored_chunks,
        per_doc_hop1=per_doc_hop1,
        best_dense_by_doc=best_dense_by_doc,
        rerank_cap=rerank_cap,
    )


def resolve_stage1_max_chunks_per_doc(explicit: int | None = None) -> int:
    """Returns opt-in Stage-1 per-doc dedup cap (0 = disabled by default)."""
    if explicit is not None:
        return max(0, int(explicit))
    raw = (os.environ.get("SCOUT_STAGE1_MAX_CHUNKS_PER_DOC") or "").strip()
    if raw.isdigit():
        return max(0, int(raw))
    return 0


def pack_round_robin_chunks(
    *,
    ranked_docs: Sequence[str],
    doc_top_chunk: dict[str, DocChunkRecord],
    doc_chunks: dict[str, list[DocChunkRecord]],
    chunk_scores: dict[UUID, float],
    max_chunks_total: int,
    expanded_doc_ids: Collection[str] = (),
    default_chunks_per_doc: int = 3,
) -> list[DocChunkRecord]:
    """Packs chunks round-robin across ranked_docs, then orders by chunk_ordinal per doc."""
    budget = max(1, int(max_chunks_total))
    expanded_set = set(expanded_doc_ids)
    max_per_doc_cap = WHOLE_DOC_MAX_CHUNKS if expanded_set else default_chunks_per_doc
    per_doc_ordered: dict[str, list[DocChunkRecord]] = {}
    for did in ranked_docs:
        cands = list({c.chunk_id: c for c in doc_chunks.get(did, [])}.values())
        if not cands:
            continue
        doc_cap = WHOLE_DOC_MAX_CHUNKS if did in expanded_set else default_chunks_per_doc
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
            (c for c in cands if c.chunk_id != best_c.chunk_id and c.chunk_id not in chunk_scores),
            key=lambda c: (abs(c.chunk_ordinal - best_c.chunk_ordinal), c.chunk_ordinal),
        )
        ordered: list[DocChunkRecord] = [best_c]
        for extra in [*direct_scored[:1], *neighbors, *direct_scored[1:]]:
            if len(ordered) >= doc_cap:
                break
            if all(x.chunk_id != extra.chunk_id for x in ordered):
                ordered.append(extra)
        per_doc_ordered[did] = ordered

    selected_by_doc: dict[str, list[DocChunkRecord]] = defaultdict(list)
    total_selected = 0
    for slot in range(max_per_doc_cap):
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


def score_hop1_with_optional_cascade(
    *,
    reranker: Any | None,
    query: str,
    scored_chunks: Mapping[UUID, DocChunkRecord],
    chunk_pool: Mapping[UUID, DocChunkRecord],
    hop1_rrf: dict[UUID, float],
    stage_doc_rankings: dict[str, list[str]],
    score_candidates_fn: Callable[
        [str, Sequence[DocChunkRecord], dict[UUID, float]], tuple[dict[UUID, float], bool]
    ],
    multi_doc: bool = False,
    hydrate_windows_fn: Callable[[Sequence[DocChunkRecord]], None] | None = None,
) -> tuple[dict[UUID, float], bool, dict[str, float] | None]:
    """Runs 2-stage merged-passage cascade when stage1+stage2 exist, else single-pass."""
    cascade_doc_scores: dict[str, float] | None = None
    cascade_failed = False
    if reranker is not None and hasattr(reranker, "stage1") and hasattr(reranker, "stage2"):
        pool_by_doc: dict[str, list[DocChunkRecord]] = defaultdict(list)
        for c in chunk_pool.values():
            pool_by_doc[c.doc_id].append(c)
        try:
            cascade_out = run_2stage_merged_doc_cascade(
                query=query,
                stage1_chunks=list(scored_chunks.values()),
                all_pool_chunks_by_doc=pool_by_doc,
                rrf_by_id=hop1_rrf,
                reranker=reranker,
                multi_doc=multi_doc,
                hydrate_windows_fn=hydrate_windows_fn,
            )
            stage_doc_rankings["stage2a"] = cascade_out.stage1_doc_ranking
            stage_doc_rankings["stage2_mode"] = ["2stage_merged"]
            return (
                dict(cascade_out.chunk_scores),
                cascade_out.rerank_failed,
                cascade_out.stage2_doc_scores,
            )
        except Exception as exc:
            cascade_failed = True
            stage_doc_rankings["stage2_mode"] = ["single_pass_fallback"]
            logger.warning(
                "2-stage merged cascade failed; falling back to single-pass rerank (%s): %s",
                type(exc).__name__,
                exc,
            )

    ce_probs, hop1_rr_fail = score_candidates_fn(query, list(scored_chunks.values()), hop1_rrf)
    if "stage2_mode" not in stage_doc_rankings:
        stage_doc_rankings["stage2_mode"] = ["single_pass"]
    s1_fn = getattr(reranker, "get_last_stage1_scores", None)
    s1_raw = s1_fn() if callable(s1_fn) else None
    if isinstance(s1_raw, Mapping) and s1_raw:
        s1_cid_map = {cid: float(s1_raw[str(cid)]) for cid in scored_chunks if str(cid) in s1_raw}
    else:
        s1_cid_map = ce_probs
    top3_aggs = aggregate_top3_chunk_doc_scores(list(scored_chunks.values()), s1_cid_map)
    stage_doc_rankings["stage2a"] = [
        a.doc_id
        for a in sorted(
            top3_aggs.values(),
            key=lambda a: (a.z_score, a.raw_score, a.max_chunk_score),
            reverse=True,
        )
    ]
    return ce_probs, (hop1_rr_fail or cascade_failed), cascade_doc_scores


def run_hop1_anchor_sql_hook(
    *,
    repo: Any,
    principal: PrincipalContext,
    domain_id: str,
    full_query: str,
    top_docs: Sequence[str],
    cur_top_map: Mapping[str, DocChunkRecord],
    chunk_pool: dict[UUID, DocChunkRecord],
    cos_by_id: Mapping[UUID, float],
    fts_rank_by_id: dict[UUID, int],
    scored_chunks: dict[UUID, DocChunkRecord],
    ce_probs: dict[UUID, float],
    seen_chunk_ids: set[UUID],
    cross_refs_followed: list[str],
    hop_discovered_docs: list[str],
    hop1_doc_set: Collection[str],
    score_candidates_fn: Callable[
        [str, Sequence[DocChunkRecord], dict[UUID, float]], tuple[dict[UUID, float], bool]
    ],
) -> tuple[bool, int]:
    """Runs deterministic $0 Hop-1 anchor ticket/title SQL expansion and symmetric scoring."""
    top_anchors = [cur_top_map[d] for d in top_docs[:5] if d in cur_top_map]
    discovered, followed = run_deterministic_anchor_sql_expansion(
        repo=repo,
        principal=principal,
        domain_id=domain_id,
        top_anchors=top_anchors,
        chunk_pool=chunk_pool,
        max_anchors=5,
    )
    if followed:
        cross_refs_followed.extend(followed)
    if not discovered:
        return False, 0

    new_chunks: list[DocChunkRecord] = []
    for idx, ch in enumerate(discovered, start=1):
        chunk_pool[ch.chunk_id] = ch
        prev = fts_rank_by_id.get(ch.chunk_id, -1)
        fts_rank_by_id[ch.chunk_id] = idx if prev <= 0 else min(prev, idx)
        if ch.chunk_id not in ce_probs:
            new_chunks.append(ch)
    if not new_chunks:
        return False, 0

    rrf_now = compute_pool_stage1_scores(list(chunk_pool.values()), cos_by_id, fts_rank_by_id)
    new_ce, failed = score_candidates_fn(full_query, new_chunks, rrf_now)
    for ch in new_chunks:
        seen_chunk_ids.add(ch.chunk_id)
        scored_chunks[ch.chunk_id] = ch
        ce_probs[ch.chunk_id] = new_ce.get(ch.chunk_id, 0.0)
        if ch.doc_id not in hop1_doc_set and ch.doc_id not in hop_discovered_docs:
            hop_discovered_docs.append(ch.doc_id)
    return True, (1 if failed else 0)


def finalize_ranked_docs_with_coverage(
    *,
    scored_chunks: Mapping[UUID, DocChunkRecord],
    ce_probs: Mapping[UUID, float],
    final_rrf: Mapping[UUID, float],
    aspect_chunk_scores: Mapping[str, Mapping[UUID, float]],
    chunk_pool: Mapping[UUID, DocChunkRecord],
    cascade_doc_scores: Mapping[str, float] | None = None,
    multi_doc: bool = False,
) -> tuple[dict[UUID, float], dict[str, float], dict[str, DocChunkRecord], list[str]]:
    """Computes symmetric chunk/doc scores and merges per-aspect lists via xQuAD/MMR."""
    chunk_cal_scores: dict[UUID, float] = {}
    doc_scores_all: dict[str, float] = {}
    doc_top_chunk: dict[str, DocChunkRecord] = {}
    chunk_to_doc: dict[UUID, str] = {}

    for cid, ch in scored_chunks.items():
        chunk_to_doc[cid] = ch.doc_id
        cal = round(
            max(0.0, min(1.0, 0.85 * ce_probs.get(cid, 0.0) + 0.15 * final_rrf.get(cid, 0.0))),
            6,
        )
        chunk_cal_scores[cid] = cal
        if ch.doc_id not in doc_scores_all or cal > doc_scores_all[ch.doc_id]:
            doc_scores_all[ch.doc_id] = cal
            doc_top_chunk[ch.doc_id] = ch

    if cascade_doc_scores:
        for did, sc in cascade_doc_scores.items():
            if did in doc_scores_all:
                doc_scores_all[did] = round(max(0.0, min(1.0, float(sc))), 6)

    if aspect_chunk_scores or cascade_doc_scores:
        ordered_docs, merged_scores = merge_stage2_with_aspect_coverage(
            doc_scores_all,
            aspect_chunk_scores,
            chunk_to_doc,
            chunk_pool,
            cascade_active=bool(cascade_doc_scores),
            multi_doc=multi_doc,
        )
        return chunk_cal_scores, merged_scores, doc_top_chunk, ordered_docs

    ordered_docs = sorted(doc_scores_all, key=lambda d: doc_scores_all[d], reverse=True)
    return chunk_cal_scores, doc_scores_all, doc_top_chunk, ordered_docs


def score_hop1_stage1_for_deferred_cascade(
    *,
    reranker: Any,
    query: str,
    scored_chunks: Mapping[UUID, DocChunkRecord],
    hop1_rrf: dict[UUID, float],
    stage_doc_rankings: dict[str, list[str]],
    score_candidates_fn: Callable[
        [str, Sequence[DocChunkRecord], dict[UUID, float]], tuple[dict[UUID, float], bool]
    ],
) -> tuple[dict[UUID, float], bool]:
    """Runs fast Stage-1 ModernBERT only on Hop-1, deferring Stage-2 Qwen3-4B to finalize."""
    from context_scout.retrieval import stage1_rerank_config as _s1

    chunks_list = list(scored_chunks.values())
    if not chunks_list:
        stage_doc_rankings["stage2a"], stage_doc_rankings["stage2_mode"] = [], ["deferred_stage1"]
        return {}, False
    try:
        pairs = [
            (
                query,
                f"{c.doc_title} | {c.section_heading}\n{c.contextual_header}\n"
                f"{c.verbatim_content[:2400]}".strip(),
            )
            for c in chunks_list
        ]
        raw_scores = _s1.score_tuples_via(reranker.stage1, pairs)
        s1_probs = {
            c.chunk_id: round(max(0.0, min(1.0, float(sc))), 6)
            for c, sc in zip(chunks_list, raw_scores, strict=True)
        }
        top3 = aggregate_top3_chunk_doc_scores(chunks_list, s1_probs)
        s_aggs = sorted(top3.values(), key=lambda a: (a.z_score, a.raw_score), reverse=True)
        stage_doc_rankings["stage2a"] = [a.doc_id for a in s_aggs]
        stage_doc_rankings["stage2_mode"] = ["deferred_stage1"]
        return s1_probs, False
    except Exception as exc:
        stage_doc_rankings["stage2_mode"] = ["single_pass_fallback"]
        logger.warning(
            "Deferred Stage-1 scoring failed; falling back (%s): %s", type(exc).__name__, exc
        )
        ce_probs, _ = score_candidates_fn(query, chunks_list, hop1_rrf)
        return ce_probs, True


def run_deferred_final_stage2_cascade(
    *,
    reranker: Any | None,
    query: str,
    scored_chunks: Mapping[UUID, DocChunkRecord],
    chunk_pool: Mapping[UUID, DocChunkRecord],
    final_rrf: Mapping[UUID, float],
    ce_probs: dict[UUID, float],
    aspect_chunk_scores: Mapping[str, Mapping[UUID, float]],
    stage_doc_rankings: dict[str, list[str]],
    multi_doc: bool = False,
    hydrate_windows_fn: Callable[[Sequence[DocChunkRecord]], None] | None = None,
) -> tuple[dict[str, float] | None, bool]:
    """Runs Stage-2 Qwen3-4B ONCE over the unified multi-hop pool (Hop-1 + Anchor + Hop-2/3)."""
    if (
        reranker is None
        or not (hasattr(reranker, "stage1") and hasattr(reranker, "stage2"))
        or stage_doc_rankings.get("stage2_mode") == ["single_pass_fallback"]
    ):
        return None, False

    pool_by_doc: dict[str, list[DocChunkRecord]] = defaultdict(list)
    for c in chunk_pool.values():
        pool_by_doc[c.doc_id].append(c)
    aspect_doc_best: dict[str, float] = {}
    for cmap in aspect_chunk_scores.values():
        for cid, sc in cmap.items():
            ch = chunk_pool.get(cid) or scored_chunks.get(cid)
            if ch is not None:
                aspect_doc_best[ch.doc_id] = max(aspect_doc_best.get(ch.doc_id, 0.0), float(sc))
    hop1_s2a = stage_doc_rankings.get("stage2a", [])[:12]
    asp_top = sorted(aspect_doc_best, key=aspect_doc_best.__getitem__, reverse=True)[:4]
    forced_dids = list(dict.fromkeys([*hop1_s2a, *asp_top]))[:8]
    try:
        cascade_out = run_2stage_merged_doc_cascade(
            query=query,
            stage1_chunks=list(scored_chunks.values()),
            all_pool_chunks_by_doc=pool_by_doc,
            rrf_by_id=final_rrf,
            reranker=reranker,
            multi_doc=multi_doc,
            hydrate_windows_fn=hydrate_windows_fn,
            precomputed_s1_scores=ce_probs,
            forced_doc_ids=forced_dids,
        )
        calibrate_deferred_stage2_scores(
            scored_chunks=scored_chunks,
            ce_probs=ce_probs,
            aspect_chunk_scores=aspect_chunk_scores,
            cascade_doc_scores=cascade_out.stage2_doc_scores,
            doc_aggs=cascade_out.doc_aggs,
        )
        stage_doc_rankings["stage2_mode"] = ["2stage_merged"]
        return cascade_out.stage2_doc_scores, cascade_out.rerank_failed
    except Exception as exc:
        logger.warning("Deferred Stage-2 cascade failed (%s): %s", type(exc).__name__, exc)
        return None, True


__all__ = [
    "FOLLOWUP_RERANK_POOL_CAP",
    "build_best_dense_chunk_by_doc",
    "build_concise_title_boost",
    "build_hop1_stage_rankings",
    "build_low_ce_hop3_fallback_actions",
    "collect_hop_action_bucket",
    "compute_pool_dbsf",
    "compute_pool_rrf",
    "compute_pool_stage1_scores",
    "deduplicate_hop1_pool_per_doc",
    "execute_hop1_pool_tasks",
    "fill_hop1_second_slot_pass",
    "finalize_ranked_docs_with_coverage",
    "pack_round_robin_chunks",
    "pick_second_hop1_chunk_with_dense_diversity",
    "resolve_stage1_fusion_mode",
    "resolve_stage1_max_chunks_per_doc",
    "run_deferred_final_stage2_cascade",
    "run_hop1_anchor_sql_hook",
    "score_hop1_stage1_for_deferred_cascade",
    "score_hop1_with_optional_cascade",
    "select_hop1_breadth_and_second_slots",
    "select_hop_chunks_for_rerank",
]
