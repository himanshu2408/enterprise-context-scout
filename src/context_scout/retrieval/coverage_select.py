"""Symmetric xQuAD / Aspect-MMR coverage selection over bare-query and per-aspect lists."""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from typing import Any
from uuid import UUID

from context_scout.agents.workflow_pkg.agentic_doc_tools import extract_grammatical_content_tokens
from context_scout.db.schema import DocChunkRecord


@dataclass(frozen=True)
class AspectRankedList:
    """Single bare aspect query paired with symmetric per-document relevance scores."""

    aspect_query: str
    doc_scores: dict[str, float]


def compute_jaccard_similarity(tokens_a: Collection[str], tokens_b: Collection[str]) -> float:
    """Computes bounded Jaccard token overlap in [0.0, 1.0] for Aspect-MMR diversity."""
    if not tokens_a or not tokens_b:
        return 0.0
    set_a = set(tokens_a)
    set_b = set(tokens_b)
    union_sz = len(set_a | set_b)
    if union_sz == 0:
        return 0.0
    return len(set_a & set_b) / float(union_sz)


def build_doc_token_sets(
    chunks: Sequence[DocChunkRecord],
    *,
    doc_ids: Collection[str] | None = None,
) -> dict[str, frozenset[str]]:
    """Extracts compact normalized content-token sets per doc_id for MMR redundancy checks."""
    allowed = set(doc_ids) if doc_ids is not None else None
    per_doc: dict[str, set[str]] = {}
    for ch in chunks:
        if allowed is not None and ch.doc_id not in allowed:
            continue
        bucket = per_doc.setdefault(ch.doc_id, set())
        if len(bucket) >= 96:
            continue
        txt = f"{ch.doc_title} {ch.section_heading} {ch.verbatim_content[:600]}"
        for tok in extract_grammatical_content_tokens(txt):
            bucket.add(tok.lower())
            if len(bucket) >= 96:
                break
    return {did: frozenset(toks) for did, toks in per_doc.items()}


def aggregate_chunk_aspect_scores_to_docs(
    aspect_chunk_scores: Mapping[str, Mapping[UUID, float]],
    chunk_to_doc: Mapping[UUID, str],
) -> list[AspectRankedList]:
    """Collapses {aspect_query: {chunk_id: score}} into per-aspect {doc_id: max_score} lists."""
    lists: list[AspectRankedList] = []
    for aspect_q, cid_scores in aspect_chunk_scores.items():
        clean_q = " ".join(str(aspect_q or "").split()).strip()
        if not clean_q or not cid_scores:
            continue
        doc_map: dict[str, float] = {}
        for cid, raw_sc in cid_scores.items():
            did = chunk_to_doc.get(cid)
            if not did:
                continue
            sc = max(0.0, min(1.0, float(raw_sc)))
            if did not in doc_map or sc > doc_map[did]:
                doc_map[did] = round(sc, 6)
        if doc_map:
            lists.append(AspectRankedList(aspect_query=clean_q, doc_scores=doc_map))
    return lists


def _normalize_aspect_input(
    aspect_lists: Sequence[AspectRankedList] | Mapping[str, Mapping[str, float]],
) -> list[AspectRankedList]:
    if isinstance(aspect_lists, Mapping):
        return [
            AspectRankedList(
                aspect_query=str(k),
                doc_scores={str(did): max(0.0, min(1.0, float(v))) for did, v in dmap.items()},
            )
            for k, dmap in aspect_lists.items()
            if str(k).strip() and dmap
        ]
    return [al for al in aspect_lists if al.aspect_query.strip() and al.doc_scores]


def merge_aspect_lists_xquad(
    base_doc_scores: Mapping[str, float],
    aspect_lists: Sequence[AspectRankedList] | Mapping[str, Mapping[str, float]] = (),
    *,
    doc_tokens_by_id: Mapping[str, frozenset[str]] | None = None,
    lambda_div: float = 0.42,
    mmr_redundancy_weight: float = 0.10,
    top_k: int | None = None,
) -> tuple[list[str], dict[str, float]]:
    """Merges bare-query doc scores with per-aspect lists via greedy xQuAD + Aspect-MMR.

    All scores remain symmetric (each document's base score comes purely from the bare
    full user question; aspect lists only reward uncovered aspect coverage while penalizing
    near-duplicate redundancy). Returns (ordered_doc_ids, monotonic_scores_in_0_1).
    """
    clean_base = {
        str(did): round(max(0.0, min(1.0, float(sc))), 6) for did, sc in base_doc_scores.items()
    }
    if not clean_base:
        return [], {}

    aspects = _normalize_aspect_input(aspect_lists)
    all_docs = set(clean_base.keys())
    for al in aspects:
        for did in al.doc_scores:
            all_docs.add(did)
            clean_base.setdefault(did, 0.0)

    if not aspects:
        ordered = sorted(all_docs, key=lambda d: (-clean_base[d], d))
        if top_k is not None and top_k >= 0:
            ordered = ordered[:top_k]
        return ordered, {d: clean_base[d] for d in ordered}

    lam = max(0.0, min(1.0, float(lambda_div)))
    mmr_w = max(0.0, min(0.5, float(mmr_redundancy_weight)))
    n_aspects = len(aspects)
    uncovered = [1.0] * n_aspects

    remaining = set(all_docs)
    selected_order: list[str] = []
    selected_scores: dict[str, float] = {}
    target_k = len(remaining) if top_k is None or top_k < 0 else min(len(remaining), int(top_k))
    prev_ceiling = 1.0

    while remaining and len(selected_order) < target_k:
        best_doc = ""
        best_util = -1.0
        best_rel = -1.0

        for did in remaining:
            rel = clean_base.get(did, 0.0)
            gains = [
                max(0.0, min(1.0, float(al.doc_scores.get(did, 0.0)))) * uncovered[idx]
                for idx, al in enumerate(aspects)
            ]
            best_g = max(gains, default=0.0)
            other_g = ((sum(gains) - best_g) / float(n_aspects - 1)) if n_aspects > 1 else 0.0
            div_gain = min(1.0, best_g + 0.15 * other_g)

            redundancy = 0.0
            if mmr_w > 0.0 and doc_tokens_by_id and selected_order:
                cand_toks = doc_tokens_by_id.get(did)
                if cand_toks:
                    redundancy = max(
                        (
                            compute_jaccard_similarity(cand_toks, doc_tokens_by_id.get(sel_d, ()))
                            for sel_d in selected_order[-12:]
                        ),
                        default=0.0,
                    )

            util = (1.0 - lam) * rel + lam * div_gain - mmr_w * redundancy
            tie_better = abs(util - best_util) <= 1e-12 and (
                rel > best_rel or (rel == best_rel and did < best_doc)
            )
            if util > best_util or tie_better:
                best_util = util
                best_rel = rel
                best_doc = did

        if not best_doc:
            break
        remaining.remove(best_doc)
        selected_order.append(best_doc)
        raw_step = max(best_rel * (1.0 - 0.15 * lam), best_util)
        cap = 1.0 if len(selected_order) == 1 else max(0.0, prev_ceiling - 1e-5)
        clamped_score = round(max(0.0, min(cap, raw_step)), 6)
        selected_scores[best_doc] = clamped_score
        prev_ceiling = clamped_score

        for idx, al in enumerate(aspects):
            p_da = max(0.0, min(1.0, float(al.doc_scores.get(best_doc, 0.0))))
            uncovered[idx] *= 1.0 - 0.65 * p_da

    return selected_order, selected_scores


def calibrate_deferred_stage2_scores(
    *,
    scored_chunks: Mapping[UUID, Any],
    ce_probs: dict[UUID, float],
    aspect_chunk_scores: Mapping[str, Mapping[UUID, float]],
    cascade_doc_scores: Mapping[str, float],
    doc_aggs: Mapping[str, Any],
) -> None:
    """Calibrates Stage-1 & Hop-2 aspect scores against authoritative Stage-2 doc scores."""
    for cid, ch in scored_chunks.items():
        if ch.doc_id in cascade_doc_scores:
            doc_s2 = float(cascade_doc_scores[ch.doc_id])
            agg = doc_aggs.get(ch.doc_id)
            if agg is not None and cid == agg.anchor_chunk.chunk_id:
                ce_probs[cid] = round(doc_s2, 6)
            else:
                max_s1 = max(float(getattr(agg, "max_chunk_score", 1.0) or 1.0), 1e-6)
                scaled = float(ce_probs.get(cid, 0.0)) * (doc_s2 / max_s1)
                ce_probs[cid] = round(min(doc_s2, scaled), 6)
    for aq, cmap in aspect_chunk_scores.items():
        if not isinstance(cmap, dict):
            continue
        present_dids: set[str] = set()
        for cid, raw_asp in list(cmap.items()):
            ch = scored_chunks.get(cid)
            if ch is not None and ch.doc_id in cascade_doc_scores:
                present_dids.add(ch.doc_id)
                doc_s2 = float(cascade_doc_scores[ch.doc_id])
                if doc_s2 < 0.45:
                    cmap[cid] = round(min(float(raw_asp), doc_s2 * 0.55), 6)
                else:
                    cmap[cid] = round(min(float(raw_asp), min(1.0, doc_s2 * 1.05)), 6)
        aq_toks = set(extract_grammatical_content_tokens(aq))
        if not aq_toks:
            continue
        for did, agg in doc_aggs.items():
            doc_s2 = float(cascade_doc_scores.get(did, 0.0))
            if did in present_dids or doc_s2 < 0.45:
                continue
            anc = agg.anchor_chunk
            txt = f"{anc.doc_title} {anc.section_heading} {anc.verbatim_content[:1200]}"
            doc_toks = set(extract_grammatical_content_tokens(txt))
            hit_frac = len(aq_toks & doc_toks) / float(len(aq_toks))
            if hit_frac >= 0.34:
                cmap[anc.chunk_id] = round(min(1.0, doc_s2 * (0.5 + 0.5 * hit_frac)), 6)


def _enforce_strict_monotonic_scores(
    ordered_docs: Sequence[str],
    raw_scores: Mapping[str, float],
) -> dict[str, float]:
    out: dict[str, float] = {}
    prev = 1.0
    for idx, did in enumerate(ordered_docs):
        cap = 1.0 if idx == 0 else max(0.0, prev - 1e-5)
        sc = round(max(0.0, min(cap, float(raw_scores.get(did, 0.0)))), 6)
        out[did] = sc
        prev = sc
    return out


def merge_stage2_with_aspect_coverage(
    doc_scores_all: Mapping[str, float],
    aspect_chunk_scores: Mapping[str, Mapping[UUID, float]],
    chunk_to_doc: Mapping[UUID, str],
    chunk_pool: Mapping[UUID, DocChunkRecord],
    *,
    cascade_active: bool,
    multi_doc: bool,
) -> tuple[list[str], dict[str, float]]:
    """Protects Stage-2 winners from MMR demotion while preserving multi-doc aspect coverage."""
    s2_sorted = sorted(doc_scores_all, key=lambda d: (-float(doc_scores_all[d]), d))
    if not aspect_chunk_scores or (cascade_active and not multi_doc):
        return s2_sorted, _enforce_strict_monotonic_scores(s2_sorted, doc_scores_all)

    aspect_lists = aggregate_chunk_aspect_scores_to_docs(aspect_chunk_scores, chunk_to_doc)
    doc_tokens = build_doc_token_sets(list(chunk_pool.values()), doc_ids=set(doc_scores_all.keys()))
    if not cascade_active:
        return merge_aspect_lists_xquad(doc_scores_all, aspect_lists, doc_tokens_by_id=doc_tokens)

    xquad_order, xquad_scores = merge_aspect_lists_xquad(
        doc_scores_all,
        aspect_lists,
        doc_tokens_by_id=doc_tokens,
        lambda_div=0.22,
        mmr_redundancy_weight=0.03,
    )
    pinned = [d for d in s2_sorted[:6] if float(doc_scores_all[d]) >= 0.72]
    pinned_set = set(pinned)
    ordered = pinned + [d for d in xquad_order if d not in pinned_set]
    blended_raw = {
        d: (float(doc_scores_all[d]) if d in pinned_set else xquad_scores.get(d, 0.0))
        for d in ordered
    }
    return ordered, _enforce_strict_monotonic_scores(ordered, blended_raw)


__all__ = [
    "AspectRankedList",
    "aggregate_chunk_aspect_scores_to_docs",
    "build_doc_token_sets",
    "calibrate_deferred_stage2_scores",
    "compute_jaccard_similarity",
    "merge_aspect_lists_xquad",
    "merge_stage2_with_aspect_coverage",
]
