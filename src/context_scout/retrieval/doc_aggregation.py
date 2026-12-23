"""200-pool top-3-chunk aggregation and merged-passage Stage-2 cascade helpers (M0b)."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Final
from uuid import UUID

from context_scout.db.schema import DocChunkRecord
from context_scout.retrieval import stage1_rerank_config as _s1

if TYPE_CHECKING:
    from context_scout.retrieval import reranker as rr

DEFAULT_STAGE2_TOP_DOCS: Final[int] = 28
MIN_STAGE2_TOP_DOCS: Final[int] = 24
MAX_STAGE2_TOP_DOCS: Final[int] = 30
MULTI_DOC_STAGE2_TOP_DOCS: Final[int] = 44
MAX_MULTI_DOC_STAGE2_TOP_DOCS: Final[int] = 48
STAGE1_RRF_RESERVE_TOP_DOCS: Final[int] = 14
MULTI_DOC_RRF_RESERVE_TOP_DOCS: Final[int] = 20
MAX_RRF_RESERVE_EXTRA_DOCS: Final[int] = 8
DEFAULT_STAGE2_PASSAGE_MAX_TOKENS: Final[int] = 1024
# Reserve ~180 tokens for Qwen3-Reranker instruction + query + chat wrapper within 640 tok.
_STAGE2_BODY_CHAR_BUDGET: Final[int] = 3000
_STAGE2_BODY_WORD_BUDGET: Final[int] = 620


@dataclass(frozen=True)
class DocAggregatedScore:
    """Per-document Stage-1 aggregation from top-3 chunks (raw + per-query z-score)."""

    doc_id: str
    raw_score: float
    z_score: float
    max_chunk_score: float
    top_chunk_ids: tuple[UUID, ...]
    anchor_chunk: DocChunkRecord


@dataclass(frozen=True)
class Stage2CascadeOutput:
    """Output of 200-pool Stage-1 -> top-3 agg -> <=30 merged-passage Stage-2 cascade."""

    chunk_scores: dict[UUID, float]
    stage1_chunk_scores: dict[UUID, float]
    doc_aggs: dict[str, DocAggregatedScore]
    stage1_doc_ranking: list[str]
    stage2_doc_scores: dict[str, float]
    stage2_doc_ranking: list[str]
    stage2_candidates_count: int
    rerank_failed: bool = False


def resolve_stage2_top_docs(
    requested: int | None = None,
    *,
    multi_doc: bool = False,
) -> int:
    """Clamps Stage-2 pool into [24, 30] (or widens to 44..48 for multi_doc/record_escalation)."""
    if requested is None:
        return MULTI_DOC_STAGE2_TOP_DOCS if multi_doc else DEFAULT_STAGE2_TOP_DOCS
    val = int(requested)
    if val <= 0:
        return MULTI_DOC_STAGE2_TOP_DOCS if multi_doc else MIN_STAGE2_TOP_DOCS
    if multi_doc:
        return min(MAX_MULTI_DOC_STAGE2_TOP_DOCS, max(val, MULTI_DOC_STAGE2_TOP_DOCS))
    if val >= MIN_STAGE2_TOP_DOCS:
        return min(MAX_STAGE2_TOP_DOCS, val)
    return val


def aggregate_top3_chunk_doc_scores(
    chunks: Sequence[DocChunkRecord],
    chunk_scores: Mapping[UUID, float],
) -> dict[str, DocAggregatedScore]:
    """Computes doc score = max + 0.3*second + 0.15*third, z-scored per query."""
    by_doc: dict[str, list[DocChunkRecord]] = defaultdict(list)
    for ch in chunks:
        by_doc[ch.doc_id].append(ch)
    if not by_doc:
        return {}

    raw_rows: list[tuple[str, float, float, tuple[UUID, ...], DocChunkRecord]] = []
    for did, doc_cands in by_doc.items():
        dedup = list({c.chunk_id: c for c in doc_cands}.values())
        dedup.sort(
            key=lambda c: (
                float(chunk_scores.get(c.chunk_id, 0.0)),
                1 if c.chunk_ordinal == 0 else 0,
                -int(c.chunk_ordinal),
            ),
            reverse=True,
        )
        top3 = dedup[:3]
        s1 = max(0.0, float(chunk_scores.get(top3[0].chunk_id, 0.0)))
        s2 = max(0.0, float(chunk_scores.get(top3[1].chunk_id, 0.0))) if len(top3) >= 2 else 0.0
        s3 = max(0.0, float(chunk_scores.get(top3[2].chunk_id, 0.0))) if len(top3) >= 3 else 0.0
        raw_val = s1 + 0.3 * s2 + 0.15 * s3
        raw_rows.append(
            (did, round(raw_val, 6), round(s1, 6), tuple(c.chunk_id for c in top3), top3[0])
        )

    vals = [r[1] for r in raw_rows]
    n = float(len(vals))
    mu = sum(vals) / n
    var = sum((v - mu) ** 2 for v in vals) / n
    std = math.sqrt(var)

    out: dict[str, DocAggregatedScore] = {}
    for did, raw_val, max_c, top_cids, anchor in raw_rows:
        z_val = ((raw_val - mu) / std) if std > 1e-9 else 0.0
        out[did] = DocAggregatedScore(
            doc_id=did,
            raw_score=raw_val,
            z_score=round(z_val, 6),
            max_chunk_score=max_c,
            top_chunk_ids=top_cids,
            anchor_chunk=anchor,
        )
    return out


def _trim_text_budget(text: str, *, max_chars: int, max_words: int, keep_tail: bool = False) -> str:
    clean = " ".join(str(text or "").split()).strip()
    if not clean:
        return ""
    words = clean.split()
    if len(words) > max_words:
        words = words[-max_words:] if keep_tail else words[:max_words]
        clean = " ".join(words)
    if len(clean) > max_chars:
        clean = clean[-max_chars:].lstrip() if keep_tail else clean[:max_chars].rstrip()
    return clean


def build_merged_doc_passage(
    doc_chunks: Sequence[DocChunkRecord],
    anchor_chunk: DocChunkRecord,
    *,
    max_tokens: int = DEFAULT_STAGE2_PASSAGE_MAX_TOKENS,
    preferred_chunk_ids: Sequence[UUID] = (),
) -> tuple[str, str, tuple[UUID, ...]]:
    """Builds 1 merged top-3 / +/-1 neighbor passage (<=1024 tok) preserving anchor."""
    scale = max(0.25, min(2.0, float(max_tokens) / float(DEFAULT_STAGE2_PASSAGE_MAX_TOKENS)))
    char_budget = max(400, int(_STAGE2_BODY_CHAR_BUDGET * scale))
    word_budget = max(80, int(_STAGE2_BODY_WORD_BUDGET * scale))

    anchor_ord = int(anchor_chunk.chunk_ordinal)
    anchor_sec = str(anchor_chunk.section_heading or "").strip().lower()
    dedup = list({c.chunk_id: c for c in doc_chunks}.values())
    by_cid = {c.chunk_id: c for c in dedup}
    non_tiny = [c for c in dedup if len((c.verbatim_content or "").strip()) >= 45]

    selected: list[DocChunkRecord] = [anchor_chunk]
    seen_sel: set[UUID] = {anchor_chunk.chunk_id}
    for cid in preferred_chunk_ids:
        if len(selected) >= 3:
            break
        cand = by_cid.get(cid)
        if cand is None or cand.chunk_id in seen_sel:
            continue
        if len((cand.verbatim_content or "").strip()) < 45 and len(non_tiny) >= 3:
            continue
        selected.append(cand)
        seen_sel.add(cand.chunk_id)

    if len(selected) < 3:
        nbrs = [
            c
            for c in dedup
            if c.chunk_id not in seen_sel and abs(int(c.chunk_ordinal) - anchor_ord) <= 1
        ]
        nbrs.sort(key=lambda x: (-len((x.verbatim_content or "").strip()), int(x.chunk_ordinal)))
        for cand in nbrs:
            if len(selected) >= 3:
                break
            if len((cand.verbatim_content or "").strip()) < 45 and len(non_tiny) > len(selected):
                continue
            selected.append(cand)
            seen_sel.add(cand.chunk_id)

    if anchor_sec and len(selected) < 3:
        rem_cands = sorted(
            dedup, key=lambda x: (abs(int(x.chunk_ordinal) - anchor_ord), x.chunk_ordinal)
        )
        for c in rem_cands:
            if (
                c.chunk_id not in seen_sel
                and str(c.section_heading or "").strip().lower() == anchor_sec
            ):
                selected.append(c)
                seen_sel.add(c.chunk_id)
                if len(selected) >= 3:
                    break
    selected.sort(key=lambda c: (int(c.chunk_ordinal), str(c.chunk_id)))

    # Guarantee anchor gets primary share of budget before neighbors consume tokens.
    anchor_share = 0.46 if len(selected) >= 2 else 0.56
    anchor_char_cap = max(300, int(char_budget * anchor_share))
    anchor_word_cap = max(60, int(word_budget * anchor_share))
    anchor_txt = _trim_text_budget(
        anchor_chunk.verbatim_content,
        max_chars=anchor_char_cap,
        max_words=anchor_word_cap,
        keep_tail=False,
    )
    rem_chars = max(120, char_budget - len(anchor_txt))
    rem_words = max(24, word_budget - len(anchor_txt.split()))
    neighbors = [c for c in selected if c.chunk_id != anchor_chunk.chunk_id]
    per_nbr_chars = rem_chars // max(1, len(neighbors))
    per_nbr_words = rem_words // max(1, len(neighbors))

    parts: list[str] = []
    header = str(anchor_chunk.contextual_header or "").strip()
    if header:
        parts.append(header[:220])
    for ch in selected:
        if ch.chunk_id == anchor_chunk.chunk_id:
            body_seg = anchor_txt
        else:
            keep_tail = int(ch.chunk_ordinal) < anchor_ord
            body_seg = _trim_text_budget(
                ch.verbatim_content,
                max_chars=per_nbr_chars,
                max_words=per_nbr_words,
                keep_tail=keep_tail,
            )
        if not body_seg:
            continue
        sec = str(ch.section_heading or "").strip()
        parts.append(f"[{sec}] {body_seg}" if sec else body_seg)

    title_str = f"{anchor_chunk.doc_title} | {anchor_chunk.section_heading}".strip(" |")
    return title_str, "\n\n".join(parts).strip(), tuple(c.chunk_id for c in selected)


def build_stage2_merged_candidates(
    ranked_doc_aggs: Sequence[DocAggregatedScore],
    chunks_by_doc: Mapping[str, Sequence[DocChunkRecord]],
    *,
    prior_by_doc: Mapping[str, float] | None = None,
    top_n_docs: int = DEFAULT_STAGE2_TOP_DOCS,
    max_tokens: int = DEFAULT_STAGE2_PASSAGE_MAX_TOKENS,
    multi_doc: bool = False,
    allow_reserve_overflow: bool = False,
) -> list[rr.RerankCandidate]:
    """Builds strictly 1 merged RerankCandidate per top-24..30 (or 44 multi_doc) document."""
    from context_scout.retrieval import reranker as rr

    cap = (
        min(len(ranked_doc_aggs), MAX_MULTI_DOC_STAGE2_TOP_DOCS)
        if allow_reserve_overflow
        else resolve_stage2_top_docs(top_n_docs, multi_doc=multi_doc)
    )
    out: list[rr.RerankCandidate] = []
    for agg in ranked_doc_aggs[:cap]:
        d_chunks = chunks_by_doc.get(agg.doc_id) or (agg.anchor_chunk,)
        title_str, body_str, merged_cids = build_merged_doc_passage(
            d_chunks,
            agg.anchor_chunk,
            max_tokens=max_tokens,
            preferred_chunk_ids=agg.top_chunk_ids,
        )
        prior_val = float((prior_by_doc or {}).get(agg.doc_id, agg.max_chunk_score))
        out.append(
            rr.RerankCandidate(
                candidate_id=agg.doc_id,
                title=title_str,
                text=body_str,
                prior_score=max(0.0, min(1.0, prior_val)),
                authority_weight=float(getattr(agg.anchor_chunk, "authority_weight", 1.0)),
                is_stale=bool(getattr(agg.anchor_chunk, "is_stale", False)),
                metadata={
                    "doc_id": agg.doc_id,
                    "anchor_chunk_id": str(agg.anchor_chunk.chunk_id),
                    "merged_chunk_ids": [str(cid) for cid in merged_cids],
                    "stage1_raw": agg.raw_score,
                    "stage1_z": agg.z_score,
                },
            )
        )
    return out


def _format_chunk_for_stage1(chunk: DocChunkRecord) -> str:
    title = f"{chunk.doc_title} | {chunk.section_heading}".strip(" |")
    body = f"{chunk.contextual_header}\n{chunk.verbatim_content[:2800]}".strip()
    return f"{title}\n{body}".strip() if title else body


def _zscore_map(scores: Mapping[str, float]) -> dict[str, float]:
    """Per-query z-score normalization for combining heterogeneous Stage-1/Stage-2 scales."""
    if not scores:
        return {}
    vals = list(scores.values())
    n = float(len(vals))
    mu = sum(vals) / n
    std = math.sqrt(sum((v - mu) ** 2 for v in vals) / n)
    if std <= 1e-9:
        return {k: 0.0 for k in scores}
    return {k: (v - mu) / std for k, v in scores.items()}


def run_2stage_merged_doc_cascade(
    *,
    query: str,
    stage1_chunks: Sequence[DocChunkRecord],
    all_pool_chunks_by_doc: Mapping[str, Sequence[DocChunkRecord]],
    rrf_by_id: Mapping[UUID, float],
    reranker: Any,
    stage2_top_docs: int | None = None,
    stage2_weight: float = 0.65,
    multi_doc: bool = False,
    hydrate_windows_fn: Callable[[Sequence[DocChunkRecord]], None] | None = None,
    precomputed_s1_scores: Mapping[UUID, float] | None = None,
    forced_doc_ids: Sequence[str] = (),
) -> Stage2CascadeOutput:
    """Runs Stage-1 (<=200 + 3rd-chunk top-doc fill) -> top-3 agg -> merged Stage-2."""
    unique_chunks = list({c.chunk_id: c for c in stage1_chunks}.values())
    if not unique_chunks:
        return Stage2CascadeOutput({}, {}, {}, [], {}, [], 0, False)

    s1_by_cid: dict[UUID, float] = {}
    need_s1: list[DocChunkRecord] = []
    for c in unique_chunks:
        if precomputed_s1_scores is not None and c.chunk_id in precomputed_s1_scores:
            s1_by_cid[c.chunk_id] = max(0.0, min(1.0, float(precomputed_s1_scores[c.chunk_id])))
        else:
            need_s1.append(c)
    if need_s1:
        pairs_s1 = [(query, _format_chunk_for_stage1(c)) for c in need_s1]
        s1_raw_scores = _s1.score_tuples_via(reranker.stage1, pairs_s1)
        for c, sc in zip(need_s1, s1_raw_scores, strict=True):
            s1_by_cid[c.chunk_id] = max(0.0, min(1.0, float(sc)))

    init_aggs = aggregate_top3_chunk_doc_scores(unique_chunks, s1_by_cid)
    init_ordered = sorted(
        init_aggs.values(),
        key=lambda a: (a.z_score, a.raw_score, a.max_chunk_score),
        reverse=True,
    )
    req_top = (
        stage2_top_docs if stage2_top_docs is not None else getattr(reranker, "stage2_top_n", None)
    )
    eff_top_docs = resolve_stage2_top_docs(req_top, multi_doc=multi_doc)

    # Ensure top Stage-1 docs score up to 3 chunks so 0.15*third is genuinely populated.
    extra_s1_chunks: list[DocChunkRecord] = []
    scored_by_doc: dict[str, int] = defaultdict(int)
    for c in unique_chunks:
        scored_by_doc[c.doc_id] += 1
    for agg in init_ordered[:eff_top_docs]:
        have = scored_by_doc.get(agg.doc_id, 0)
        if have >= 3:
            continue
        pool_cands = sorted(
            (c for c in all_pool_chunks_by_doc.get(agg.doc_id, ()) if c.chunk_id not in s1_by_cid),
            key=lambda c: (
                0 if len((c.verbatim_content or "").strip()) >= 45 else 1,
                -float(rrf_by_id.get(c.chunk_id, 0.0)),
                abs(int(c.chunk_ordinal) - int(agg.anchor_chunk.chunk_ordinal)),
                int(c.chunk_ordinal),
            ),
        )
        for ch in pool_cands[: 3 - have]:
            extra_s1_chunks.append(ch)
            unique_chunks.append(ch)
    if extra_s1_chunks:
        extra_pairs = [(query, _format_chunk_for_stage1(c)) for c in extra_s1_chunks]
        extra_scores = _s1.score_tuples_via(reranker.stage1, extra_pairs)
        for ch, sc in zip(extra_s1_chunks, extra_scores, strict=True):
            s1_by_cid[ch.chunk_id] = max(0.0, min(1.0, float(sc)))

    if (loc := getattr(reranker, "_stage1_local", None)) is not None:
        loc.last_stage1_scores = {str(cid): sc for cid, sc in s1_by_cid.items()}

    doc_aggs = aggregate_top3_chunk_doc_scores(unique_chunks, s1_by_cid)
    ordered_aggs = sorted(
        doc_aggs.values(),
        key=lambda a: (a.z_score, a.raw_score, a.max_chunk_score),
        reverse=True,
    )
    stage1_doc_ranking = [a.doc_id for a in ordered_aggs]
    doc_rrf_all = {
        did: max(
            (float(rrf_by_id.get(c.chunk_id, 0.0)) for c in all_pool_chunks_by_doc.get(did, ())),
            default=0.0,
        )
        for did in doc_aggs
    }
    top_aggs = list(ordered_aggs[:eff_top_docs])
    top_ids = {a.doc_id for a in top_aggs}
    rrf_reserve_n = MULTI_DOC_RRF_RESERVE_TOP_DOCS if multi_doc else STAGE1_RRF_RESERVE_TOP_DOCS
    rrf_ranked_dids = sorted(
        doc_aggs,
        key=lambda d: (doc_rrf_all.get(d, 0.0), doc_aggs[d].raw_score),
        reverse=True,
    )
    added_rrf = 0
    for did in rrf_ranked_dids[:rrf_reserve_n]:
        if did not in top_ids and added_rrf < MAX_RRF_RESERVE_EXTRA_DOCS:
            top_aggs.append(doc_aggs[did])
            top_ids.add(did)
            added_rrf += 1
    added_forced = 0
    for did in forced_doc_ids:
        if did in doc_aggs and did not in top_ids and added_forced < 6:
            top_aggs.append(doc_aggs[did])
            top_ids.add(did)
            added_forced += 1

    if hydrate_windows_fn is not None and top_aggs:
        hydrate_windows_fn([a.anchor_chunk for a in top_aggs])

    prior_by_doc = {a.doc_id: doc_rrf_all.get(a.doc_id, a.max_chunk_score) for a in top_aggs}
    stage2_max_len = min(
        896, int(getattr(reranker.stage2, "_max_length", DEFAULT_STAGE2_PASSAGE_MAX_TOKENS))
    )
    merged_cands = build_stage2_merged_candidates(
        top_aggs,
        all_pool_chunks_by_doc,
        prior_by_doc=prior_by_doc,
        top_n_docs=len(top_aggs),
        max_tokens=stage2_max_len,
        multi_doc=multi_doc,
        allow_reserve_overflow=(added_rrf > 0 or added_forced > 0),
    )
    s2_pairs = [
        (query, f"{c.title}\n{c.text}".strip() if c.title else c.text) for c in merged_cands
    ]
    s2_scores_list = _s1.score_tuples_via(reranker.stage2, s2_pairs)
    s2_by_doc = {
        cand.candidate_id: max(0.0, min(1.0, float(sc)))
        for cand, sc in zip(merged_cands, s2_scores_list, strict=True)
    }

    evaluated_top_aggs = [a for a in top_aggs if a.doc_id in s2_by_doc]
    w2 = max(0.0, min(1.0, float(getattr(reranker, "stage2_weight", stage2_weight))))
    w1 = 1.0 - w2
    z_s2 = _zscore_map(s2_by_doc)
    z_s1 = _zscore_map({a.doc_id: a.raw_score for a in evaluated_top_aggs})
    z_fused = {
        a.doc_id: w2 * z_s2.get(a.doc_id, 0.0) + w1 * z_s1.get(a.doc_id, 0.0)
        for a in evaluated_top_aggs
    }
    blended_doc_scores: dict[str, float] = {}
    for agg in evaluated_top_aggs:
        s2_v = s2_by_doc[agg.doc_id]
        s1_prior = 0.70 * agg.max_chunk_score + 0.30 * prior_by_doc.get(
            agg.doc_id, agg.max_chunk_score
        )
        raw_blend = w2 * s2_v + w1 * s1_prior
        z_bonus = 1e-4 / (1.0 + math.exp(-max(-20.0, min(20.0, z_fused.get(agg.doc_id, 0.0)))))
        blended_doc_scores[agg.doc_id] = round(max(0.0, min(1.0, raw_blend + z_bonus)), 6)

    tail_aggs = [a for a in ordered_aggs if a.doc_id not in s2_by_doc]
    if tail_aggs and blended_doc_scores:
        top_desc = sorted(blended_doc_scores.values(), reverse=True)
        pivot_sc = top_desc[min(13, len(top_desc) - 1)]
        tail_cap = min(max(top_desc) - 1e-4, max(0.02, pivot_sc - 1e-4))
        tail_raws = {
            a.doc_id: 0.65 * a.max_chunk_score + 0.35 * doc_rrf_all.get(a.doc_id, a.max_chunk_score)
            for a in tail_aggs
        }
        denom = max(max(tail_raws.values()), 1e-6)
        for agg in tail_aggs:
            tr = tail_raws[agg.doc_id]
            blended_doc_scores[agg.doc_id] = round(min(tr, tail_cap * (tr / denom)), 6)
    else:
        for agg in tail_aggs:
            blended_doc_scores[agg.doc_id] = round(agg.max_chunk_score, 6)

    top_set = {a.doc_id for a in evaluated_top_aggs}
    eval_ordered = sorted(
        top_set,
        key=lambda d: (z_fused.get(d, -1e9), blended_doc_scores[d], doc_aggs[d].z_score),
        reverse=True,
    )
    eval_vals = sorted((blended_doc_scores[d] for d in eval_ordered), reverse=True)
    for did, val in zip(eval_ordered, eval_vals, strict=True):
        blended_doc_scores[did] = val

    chunk_scores = dict(s1_by_cid)
    for agg in evaluated_top_aggs:
        chunk_scores[agg.anchor_chunk.chunk_id] = blended_doc_scores[agg.doc_id]

    tail_ordered = sorted(
        (d for d in blended_doc_scores if d not in top_set),
        key=lambda d: (blended_doc_scores[d], doc_aggs[d].z_score),
        reverse=True,
    )
    stage2_doc_ranking = eval_ordered + tail_ordered
    return Stage2CascadeOutput(
        chunk_scores=chunk_scores,
        stage1_chunk_scores=s1_by_cid,
        doc_aggs=doc_aggs,
        stage1_doc_ranking=stage1_doc_ranking,
        stage2_doc_scores=blended_doc_scores,
        stage2_doc_ranking=stage2_doc_ranking,
        stage2_candidates_count=len(merged_cands),
        rerank_failed=False,
    )


def rerank_candidates_with_merged_stage2(
    *,
    cascade: Any,
    query: str,
    candidates: Sequence[rr.RerankCandidate],
    top_k: int | None = None,
    glossary: rr.DomainGlossary | None = None,
) -> list[rr.RerankResult]:
    """Candidate-level 2-stage cascade grouping by metadata['doc_id'] into 1 merged passage/doc."""
    from context_scout.retrieval import reranker as rr

    if not candidates:
        return []
    expanded_q = glossary.expand_query(query).expanded_query if glossary else query
    docs_s1 = [f"{c.title}\n{c.text}".strip() if c.title else c.text for c in candidates]
    s1_scores = _s1.score_tuples_via(cascade.stage1, [(expanded_q, d) for d in docs_s1])
    if (loc := getattr(cascade, "_stage1_local", None)) is not None:
        loc.last_stage1_scores = {
            c.candidate_id: float(v) for c, v in zip(candidates, s1_scores, strict=True)
        }

    # Group candidates by metadata['doc_id'] when present; else each candidate is its own doc.
    by_doc: dict[str, list[tuple[rr.RerankCandidate, float]]] = defaultdict(list)
    for cand, s1_v in zip(candidates, s1_scores, strict=True):
        did = str((cand.metadata or {}).get("doc_id") or cand.candidate_id)
        by_doc[did].append((cand, max(0.0, min(1.0, float(s1_v)))))

    doc_entries: list[tuple[str, float, float, list[tuple[rr.RerankCandidate, float]]]] = []
    for did, items in by_doc.items():
        items_sorted = sorted(
            items, key=lambda x: (-x[1], int((x[0].metadata or {}).get("chunk_ordinal", 0)))
        )
        s1 = items_sorted[0][1]
        s2 = items_sorted[1][1] if len(items_sorted) >= 2 else 0.0
        s3 = items_sorted[2][1] if len(items_sorted) >= 3 else 0.0
        raw_top3 = s1 + 0.3 * s2 + 0.15 * s3
        doc_entries.append((did, raw_top3, s1, items_sorted))

    doc_entries.sort(key=lambda row: (-row[1], -row[2], row[0]))
    eff_top = resolve_stage2_top_docs(getattr(cascade, "stage2_top_n", DEFAULT_STAGE2_TOP_DOCS))
    top_docs = doc_entries[:eff_top]

    stage2_pairs: list[tuple[str, str]] = []
    for _did, _raw3, _max_s1, items_sorted in top_docs:
        anchor_cand = items_sorted[0][0]
        anchor_ord = int((anchor_cand.metadata or {}).get("chunk_ordinal", 0))
        nbrs = sorted(
            (
                c
                for c, _ in items_sorted
                if c.candidate_id == anchor_cand.candidate_id
                or abs(int((c.metadata or {}).get("chunk_ordinal", anchor_ord)) - anchor_ord) <= 1
            ),
            key=lambda c: int((c.metadata or {}).get("chunk_ordinal", 0)),
        )[:3]
        merged_txt = "\n\n".join(
            f"{c.title}\n{c.text}".strip() if c.title else c.text for c in nbrs
        )[:_STAGE2_BODY_CHAR_BUDGET]
        stage2_pairs.append((expanded_q, merged_txt))

    s2_scores = _s1.score_tuples_via(cascade.stage2, stage2_pairs)
    w2 = max(0.0, min(1.0, float(getattr(cascade, "stage2_weight", 0.65))))
    w1 = 1.0 - w2
    doc_final: dict[str, float] = {}
    for (did, _raw3, max_s1, _items), s2_v in zip(top_docs, s2_scores, strict=True):
        doc_final[did] = round(max(0.0, min(1.0, w2 * float(s2_v) + w1 * max_s1)), 6)

    tail_docs = doc_entries[eff_top:]
    if tail_docs and doc_final:
        tail_cap = max(0.0, min(doc_final.values()) - 1e-4)
        denom = max(max(row[2] for row in tail_docs), 1e-6)
        for did, _raw3, max_s1, _items in tail_docs:
            doc_final[did] = round(min(max_s1, tail_cap * (max_s1 / denom)), 6)

    blended_per_cand: list[float] = []
    for cand, s1_v in zip(candidates, s1_scores, strict=True):
        did = str((cand.metadata or {}).get("doc_id") or cand.candidate_id)
        anchor_id = by_doc[did]
        best_cid = max(anchor_id, key=lambda x: x[1])[0].candidate_id
        if cand.candidate_id == best_cid and did in doc_final:
            blended_per_cand.append(doc_final[did])
        elif did in doc_final:
            blended_per_cand.append(round(min(doc_final[did], float(s1_v)), 6))
        else:
            blended_per_cand.append(round(max(0.0, min(1.0, float(s1_v))), 6))

    return rr._finalize_rerank_results(
        query, candidates, blended_per_cand, top_k=top_k, glossary=glossary
    )


def build_merged_cascade_provider(
    *,
    stage1: Any,
    stage2: Any,
    stage2_top_n: int = DEFAULT_STAGE2_TOP_DOCS,
    stage2_weight: float = 0.65,
) -> Any:
    """Builds a TwoStageCascadeRerankerProvider subclass passing 1 merged passage/doc to Stage-2."""
    from context_scout.retrieval import mlx_qwen_reranker as mq

    class _MergedPassageCascadeRerankerProvider(mq.TwoStageCascadeRerankerProvider):
        def rerank(
            self,
            query: str,
            candidates: Sequence[Any],
            *,
            top_k: int | None = None,
            glossary: Any | None = None,
        ) -> list[Any]:
            if not candidates:
                return []
            has_doc_groups = any((c.metadata or {}).get("doc_id") for c in candidates)
            if has_doc_groups:
                return rerank_candidates_with_merged_stage2(
                    cascade=self,
                    query=query,
                    candidates=candidates,
                    top_k=top_k,
                    glossary=glossary,
                )
            return super().rerank(query, candidates, top_k=top_k, glossary=glossary)

    return _MergedPassageCascadeRerankerProvider(
        stage1=stage1,
        stage2=stage2,
        stage2_top_n=stage2_top_n,
        stage2_weight=stage2_weight,
    )


def format_hop_merged_doc_passage(
    chunk: DocChunkRecord,
    pool_chunks_by_doc: Mapping[str, Sequence[DocChunkRecord]] | None = None,
    *,
    max_chars: int = 1800,
) -> str:
    """Formats a Hop-2/3 chunk merged with up to 2 sibling chunks for document-level scoring."""
    header = f"{chunk.doc_title} | {chunk.section_heading}\n{chunk.contextual_header}".strip()
    if not pool_chunks_by_doc or chunk.doc_id not in pool_chunks_by_doc:
        return f"{header}\n{chunk.verbatim_content[:max_chars]}".strip()
    siblings = sorted(
        {c.chunk_id: c for c in pool_chunks_by_doc[chunk.doc_id]}.values(),
        key=lambda c: (abs(int(c.chunk_ordinal) - int(chunk.chunk_ordinal)), int(c.chunk_ordinal)),
    )[:3]
    siblings.sort(key=lambda c: int(c.chunk_ordinal))
    parts: list[str] = []
    used = 0
    for ch in siblings:
        txt = (ch.verbatim_content or "").strip()
        if not txt:
            continue
        take = max(0, max_chars - used)
        if take <= 80:
            break
        parts.append(txt[:take])
        used += len(parts[-1]) + 2
    body = "\n\n".join(parts) if parts else chunk.verbatim_content[:max_chars]
    return f"{header}\n{body}".strip()


__all__ = [
    "DEFAULT_STAGE2_PASSAGE_MAX_TOKENS",
    "DEFAULT_STAGE2_TOP_DOCS",
    "MAX_STAGE2_TOP_DOCS",
    "MIN_STAGE2_TOP_DOCS",
    "DocAggregatedScore",
    "Stage2CascadeOutput",
    "aggregate_top3_chunk_doc_scores",
    "build_merged_cascade_provider",
    "build_merged_doc_passage",
    "build_stage2_merged_candidates",
    "format_hop_merged_doc_passage",
    "rerank_candidates_with_merged_stage2",
    "resolve_stage2_top_docs",
    "run_2stage_merged_doc_cascade",
]
