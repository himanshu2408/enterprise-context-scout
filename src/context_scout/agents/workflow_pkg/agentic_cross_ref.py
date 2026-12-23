"""Offline single-hop cross-document reference follow-up helper for AgenticDocRetriever."""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping, Sequence
from uuid import UUID

from context_scout.agents.workflow_pkg.agentic_doc_tools import extract_cross_doc_references
from context_scout.agents.workflow_pkg.agentic_tool_dispatch import call_repo_lexical_exact
from context_scout.db.repositories import DocChunkRecord
from context_scout.schemas.contracts import PrincipalContext

logger = logging.getLogger(__name__)


def run_offline_cross_ref_followup(
    *,
    repo: object,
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
    compute_pool_rrf_fn: Callable[
        [list[DocChunkRecord], dict[UUID, float], dict[UUID, int]],
        dict[UUID, float],
    ],
    score_candidates_fn: Callable[
        [str, Sequence[DocChunkRecord], dict[UUID, float]],
        tuple[dict[UUID, float], bool],
    ],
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
    if not dangling_refs or not hasattr(repo, "search_doc_chunks_lexical_exact"):
        return False, 0
    cross_refs_followed.extend(dangling_refs)
    try:
        ref_hits = call_repo_lexical_exact(
            repo,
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
        rrf_ref = compute_pool_rrf_fn(list(chunk_pool.values()), cos_by_id, fts_rank_by_id)
        ref_ce, failed_ce = score_candidates_fn(full_query, new_ref_chunks, rrf_ref)
        if failed_ce:
            rr_fail += 1
        for ch in new_ref_chunks:
            scored_chunks[ch.chunk_id] = ch
            ce_probs[ch.chunk_id] = ref_ce.get(ch.chunk_id, 0.0)
    return True, rr_fail
