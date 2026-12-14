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
from context_scout.db.schema import DocChunkRecord
from context_scout.schemas.contracts import compute_normalized_rrf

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
            [v_rank[c.chunk_id], f_rank[c.chunk_id]], num_modalities=2, k=rrf_k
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
) -> None:
    """Fills up to 2 chunks/doc in Hop-1 while preserving each doc's top-cosine chunk."""
    for c in hop1_rrf_pool:
        if len(scored_chunks) >= rerank_cap:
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


def resolve_stage1_max_chunks_per_doc(explicit: int | None = None) -> int:
    """Returns opt-in Stage-1 per-doc dedup cap (0 = disabled by default)."""
    if explicit is not None:
        return max(0, int(explicit))
    raw = (os.environ.get("SCOUT_STAGE1_MAX_CHUNKS_PER_DOC") or "").strip()
    if raw.isdigit():
        return max(0, int(raw))
    return 0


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
    "pick_second_hop1_chunk_with_dense_diversity",
    "resolve_stage1_fusion_mode",
    "resolve_stage1_max_chunks_per_doc",
    "select_hop_chunks_for_rerank",
]
