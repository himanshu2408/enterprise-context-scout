"""RRF ordering-only fusion, soft source-type router boost, and 250-doc pool assembly."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence


def rrf_fuse(
    ranked_lists: Mapping[str, Sequence[str]],
    *,
    rrf_k: int = 60,
    weights: Mapping[str, float] | None = None,
    top_k: int = 300,
) -> list[tuple[str, float]]:
    """Reciprocal Rank Fusion used strictly to ORDER candidate doc_ids (never blend scores).

    Duplicate doc_ids within any single ranked list are ignored after first occurrence
    so no channel can double-count a document.
    """
    if rrf_k <= 0:
        raise ValueError("rrf_k must be > 0")
    if top_k <= 0:
        return []

    scores: dict[str, float] = defaultdict(float)
    for name, doc_ids in ranked_lists.items():
        w = float(weights.get(name, 1.0)) if weights is not None else 1.0
        if w == 0.0:
            continue
        seen: set[str] = set()
        rank = 1
        for doc_id in doc_ids:
            ds = str(doc_id)
            if ds in seen:
                continue
            seen.add(ds)
            scores[ds] += w / (rrf_k + rank)
            rank += 1

    ordered = sorted(scores.items(), key=lambda item: (-item[1], item[0]))
    return ordered[:top_k]


def apply_soft_source_boost(
    rankings: Mapping[str, Sequence[str]],
    doc_to_source: Mapping[str, str],
    router_probs: Mapping[str, Mapping[str, float]],
    *,
    rrf_k: int = 60,
    boost_alpha: float = 0.25,
    top_k: int = 300,
) -> dict[str, list[str]]:
    """Softly re-weights RRF ranks by router source probability; never hard-filters docs."""
    out: dict[str, list[str]] = {}
    for qid, doc_ids in rankings.items():
        probs = router_probs.get(qid)
        if not probs or boost_alpha <= 0.0:
            out[qid] = [str(d) for d in doc_ids[:top_k]]
            continue
        scored: list[tuple[str, float]] = []
        seen: set[str] = set()
        rank = 1
        for did in doc_ids:
            ds = str(did)
            if ds in seen:
                continue
            seen.add(ds)
            base = 1.0 / (rrf_k + rank)
            src = doc_to_source.get(ds, "").lower()
            p = float(probs.get(src, 0.0))
            scored.append((ds, base * (1.0 + boost_alpha * p)))
            rank += 1
        scored.sort(key=lambda item: (-item[1], item[0]))
        out[qid] = [d for d, _ in scored[:top_k]]
    return out


def build_b0_views_tail(
    a0: Mapping[str, Sequence[str]],
    a0_plus_a4_sparse: Mapping[str, Sequence[str]],
    a0_plus_a4_dense: Mapping[str, Sequence[str]],
    a4_all_views: Mapping[str, Sequence[str]],
    *,
    doc_to_source: Mapping[str, str] | None = None,
    router_probs: Mapping[str, Mapping[str, float]] | None = None,
    boost_alpha: float = 0.25,
    keep_head: int = 85,
    pool_size: int = 100,
) -> dict[str, list[str]]:
    """Keeps A0 top-85 intact and rescues tail slots 86..100 from A4/A5 views."""
    out: dict[str, list[str]] = {}
    for qid, base_docs in a0.items():
        cur = [str(d) for d in base_docs[:keep_head]]
        seen = set(cur)
        tail_fused = rrf_fuse(
            {
                "a4_sparse": list(a0_plus_a4_sparse.get(qid, ())),
                "a4_dense": list(a0_plus_a4_dense.get(qid, ())),
                "a4_all": list(a4_all_views.get(qid, ())),
            },
            weights={"a4_sparse": 1.0, "a4_dense": 0.35, "a4_all": 0.25},
            top_k=pool_size * 2,
        )
        tail_ids = [d for d, _ in tail_fused]
        if doc_to_source and router_probs and qid in router_probs and boost_alpha > 0.0:
            tail_ids = apply_soft_source_boost(
                {qid: tail_ids},
                doc_to_source,
                router_probs,
                boost_alpha=boost_alpha,
                top_k=len(tail_ids),
            )[qid]
        for ds in tail_ids:
            if ds not in seen:
                cur.append(ds)
                seen.add(ds)
                if len(cur) >= pool_size:
                    break
        if len(cur) < pool_size:
            for d in base_docs[keep_head:]:
                ds = str(d)
                if ds not in seen:
                    cur.append(ds)
                    seen.add(ds)
                    if len(cur) >= pool_size:
                        break
        out[qid] = cur
    return out


def build_b0_views_250(
    b0_views_tail: Mapping[str, Sequence[str]],
    a0_plus_a4_plus_a5: Mapping[str, Sequence[str]],
    a0_plus_a4_sparse: Mapping[str, Sequence[str]],
    a0: Mapping[str, Sequence[str]],
    *,
    keep_head: int = 100,
    pool_size: int = 250,
) -> dict[str, list[str]]:
    """Preserves tail-rescued top-100 intact and fills 101..250 from cached expansion rankings."""
    out: dict[str, list[str]] = {}
    for qid, head_src in b0_views_tail.items():
        cur: list[str] = []
        seen: set[str] = set()
        for d in head_src[:keep_head]:
            ds = str(d)
            if ds not in seen:
                cur.append(ds)
                seen.add(ds)
        for src in (a0_plus_a4_plus_a5, a0_plus_a4_sparse, a0):
            for d in src.get(qid, ()):
                ds = str(d)
                if ds not in seen:
                    cur.append(ds)
                    seen.add(ds)
                    if len(cur) >= pool_size:
                        break
            if len(cur) >= pool_size:
                break
        out[qid] = cur
    return out
