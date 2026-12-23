"""Layer A deterministic retrieval evaluator & Cohen's kappa judge-calibration helper."""

from __future__ import annotations

import json
import logging
import math
import os
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from context_scout.agents.intent_router import decompose_query_facets
from context_scout.db.repositories import PostgresRLSRepository
from context_scout.db.session import RLSConnectionManager
from context_scout.retrieval.reranker import RerankCandidate, RerankerProviderSPI
from context_scout.schemas.contracts import PrincipalContext

STAGE_RECALL_KS: tuple[int, ...] = (5, 10, 20, 50, 100, 150, 200)
STAGE_NAMES: tuple[str, ...] = (
    "dense_only",
    "lexical_only",
    "fused_stage1",
    "stage2a",
    "stage2b",
)


@dataclass(frozen=True)
class BenchQueryCase:
    """Single evaluation query with gold document IDs and optional ACL/abstention expectations."""

    query_id: str
    category: str
    query: str
    gold_doc_ids: tuple[str, ...]
    query_embedding: Sequence[float]
    forbidden_doc_ids: tuple[str, ...] = ()
    expected_abstain: bool = False


@dataclass(frozen=True)
class LayerARetrievalReport:
    """Deterministic retrieval & ACL-isolation metrics across a held-out benchmark split."""

    total_queries: int
    doc_recall_at_5: float | None
    doc_recall_at_10: float | None
    doc_recall_at_20: float | None
    completeness_at_10: float | None
    mrr: float | None
    ndcg_at_10: float | None
    invalid_extra_docs_avg: float | None
    abstention_precision: float
    abstention_recall: float
    cross_tenant_or_acl_leaks: int
    gold_bearing_queries: int = 0
    doc_recall_at_50: float | None = None
    doc_recall_at_100: float | None = None
    doc_recall_at_150: float | None = None
    doc_recall_at_200: float | None = None
    stage_recalls: dict[str, dict[str, float | None]] = field(default_factory=dict)
    score_quantiles: dict[str, dict[str, float]] = field(default_factory=dict)


def compute_cohens_kappa(labels_a: Sequence[int], labels_b: Sequence[int]) -> float:
    """Computes binary/categorical Cohen's kappa for cross-family judge calibration."""
    if len(labels_a) != len(labels_b) or not labels_a:
        raise ValueError("labels_a and labels_b must be non-empty sequences of equal length")
    n = len(labels_a)
    agree = sum(1 for a, b in zip(labels_a, labels_b, strict=True) if a == b)
    p_o = agree / n
    cats = sorted(set(labels_a) | set(labels_b))
    p_e = sum(
        (sum(1 for a in labels_a if a == c) / n) * (sum(1 for b in labels_b if b == c) / n)
        for c in cats
    )
    if p_e >= 1.0 - 1e-12:
        return 1.0 if p_o >= 1.0 - 1e-12 else 0.0
    return round((p_o - p_e) / (1.0 - p_e), 6)


def _ndcg_at_k(ranked_doc_ids: Sequence[str], gold_set: set[str], k: int = 10) -> float:
    if not gold_set:
        return 0.0
    seen: set[str] = set()
    dcg = 0.0
    for idx, doc_id in enumerate(ranked_doc_ids[:k], start=1):
        if doc_id in gold_set and doc_id not in seen:
            seen.add(doc_id)
            dcg += 1.0 / math.log2(idx + 1)
    ideal_hits = min(k, len(gold_set))
    idcg = sum(1.0 / math.log2(idx + 1) for idx in range(1, ideal_hits + 1))
    return dcg / idcg if idcg > 0.0 else 0.0


@dataclass(frozen=True)
class _CaseEvalOutcome:
    category: str
    expected_abstain: bool
    abstain_tp: int
    abstain_fp: int
    abstain_fn: int
    acl_leaks: int
    has_gold: bool
    r5: float = 0.0
    r10: float = 0.0
    r20: float = 0.0
    r50: float = 0.0
    r100: float = 0.0
    r150: float = 0.0
    r200: float = 0.0
    comp10: float = 0.0
    mrr: float = 0.0
    ndcg10: float = 0.0
    extra_docs: int = 0
    stage_recalls: dict[str, dict[str, float]] = field(default_factory=dict)
    sorted_doc_scores: tuple[float, ...] = ()


def _compute_recall_at_ks(ranked_docs: Sequence[str], gold: set[str]) -> dict[str, float]:
    denom = float(len(gold))
    return {f"r{k}": len(set(ranked_docs[:k]).intersection(gold)) / denom for k in STAGE_RECALL_KS}


def _quantile_summary(values: Sequence[float]) -> dict[str, float]:
    if not values:
        return {}
    ordered = sorted(float(v) for v in values)
    n = len(ordered)

    def _q(pct: float) -> float:
        idx = round(pct * (n - 1))
        return round(ordered[max(0, min(n - 1, idx))], 6)

    return {
        "count": float(n),
        "min": round(ordered[0], 6),
        "p10": _q(0.10),
        "p25": _q(0.25),
        "p50": _q(0.50),
        "p75": _q(0.75),
        "p90": _q(0.90),
        "max": round(ordered[-1], 6),
        "mean": round(sum(ordered) / n, 6),
    }


def _compute_score_quantiles(score_lists: Sequence[Sequence[float]]) -> dict[str, dict[str, float]]:
    top1_vals = [float(sc[0]) for sc in score_lists if sc]
    gap16_vals = [float(sc[0]) - float(sc[5]) for sc in score_lists if len(sc) >= 6]
    out: dict[str, dict[str, float]] = {}
    if top1_vals:
        out["scores_top1"] = _quantile_summary(top1_vals)
    if gap16_vals:
        gap_stats = _quantile_summary(gap16_vals)
        sharp_hits = sum(
            1
            for sc in score_lists
            if len(sc) >= 6 and float(sc[0]) >= 0.80 and (float(sc[0]) - float(sc[5])) >= 0.18
        )
        gap_stats["sharp_gate_pass_rate"] = round(sharp_hits / len(gap16_vals), 6)
        out["scores_top1_minus_6"] = gap_stats
    return out


def _aggregate_outcomes(outcomes: Sequence[_CaseEvalOutcome]) -> LayerARetrievalReport:
    gold_outcomes = [o for o in outcomes if o.has_gold]
    pos_r5 = [o.r5 for o in gold_outcomes]
    pos_r10 = [o.r10 for o in gold_outcomes]
    pos_r20 = [o.r20 for o in gold_outcomes]
    pos_r50 = [o.r50 for o in gold_outcomes]
    pos_r100 = [o.r100 for o in gold_outcomes]
    pos_r150 = [o.r150 for o in gold_outcomes]
    pos_r200 = [o.r200 for o in gold_outcomes]
    pos_comp10 = [o.comp10 for o in gold_outcomes]
    pos_mrr = [o.mrr for o in gold_outcomes]
    pos_ndcg10 = [o.ndcg10 for o in gold_outcomes]
    extra_docs_counts = [float(o.extra_docs) for o in gold_outcomes]

    abstain_tp = sum(o.abstain_tp for o in outcomes)
    abstain_fp = sum(o.abstain_fp for o in outcomes)
    abstain_fn = sum(o.abstain_fn for o in outcomes)
    acl_leaks = sum(o.acl_leaks for o in outcomes)

    def _avg(vals: Sequence[float]) -> float | None:
        return round(sum(vals) / len(vals), 6) if vals else None

    stage_recalls: dict[str, dict[str, float | None]] = {}
    if gold_outcomes:
        seen_stages = [
            s for s in STAGE_NAMES if any(s in o.stage_recalls for o in gold_outcomes)
        ] + sorted({s for o in gold_outcomes for s in o.stage_recalls if s not in STAGE_NAMES})
        for st_name in seen_stages:
            st_rows = [
                o.stage_recalls[st_name] for o in gold_outcomes if st_name in o.stage_recalls
            ]
            if st_rows:
                stage_recalls[st_name] = {
                    f"r{k}": _avg([r[f"r{k}"] for r in st_rows]) for k in STAGE_RECALL_KS
                }
    score_quantiles = _compute_score_quantiles([o.sorted_doc_scores for o in gold_outcomes])

    abs_prec = round(abstain_tp / max(1, abstain_tp + abstain_fp), 6)
    abs_rec = round(abstain_tp / max(1, abstain_tp + abstain_fn), 6)
    return LayerARetrievalReport(
        total_queries=len(outcomes),
        doc_recall_at_5=_avg(pos_r5),
        doc_recall_at_10=_avg(pos_r10),
        doc_recall_at_20=_avg(pos_r20),
        completeness_at_10=_avg(pos_comp10),
        mrr=_avg(pos_mrr),
        ndcg_at_10=_avg(pos_ndcg10),
        invalid_extra_docs_avg=_avg(extra_docs_counts),
        abstention_precision=abs_prec,
        abstention_recall=abs_rec,
        cross_tenant_or_acl_leaks=acl_leaks,
        gold_bearing_queries=len(gold_outcomes),
        doc_recall_at_50=_avg(pos_r50),
        doc_recall_at_100=_avg(pos_r100),
        doc_recall_at_150=_avg(pos_r150),
        doc_recall_at_200=_avg(pos_r200),
        stage_recalls=stage_recalls,
        score_quantiles=score_quantiles,
    )


def evaluate_layer_a_with_breakdown(
    *,
    conn_mgr: RLSConnectionManager,
    pg_repo: PostgresRLSRepository,
    principal: PrincipalContext,
    domain_id: str,
    cases: Sequence[BenchQueryCase],
    abstention_score_floor: float = 0.25,
    reranker: RerankerProviderSPI | None = None,
    subquery_embed_fn: Callable[[str], Sequence[float]] | None = None,
    candidate_pool_k: int = 50,
    agentic_retrieve_fn: Callable[[BenchQueryCase], tuple[list[str], float, int]] | None = None,
    stage_rankings_by_query_id: Mapping[str, Mapping[str, Sequence[str]]] | None = None,
    doc_scores_by_query_id: Mapping[str, Mapping[str, float]] | None = None,
) -> tuple[LayerARetrievalReport, dict[str, LayerARetrievalReport]]:
    """Runs Layer A PG17 retrieval once per query and returns (overall, by_category)."""
    if not cases:
        raise ValueError("cases must be non-empty")

    outcomes: list[_CaseEvalOutcome] = []
    fetch_k = candidate_pool_k if reranker is not None else 20
    t_eval_start = time.perf_counter()

    for case_idx, case in enumerate(cases, start=1):
        case_stages: dict[str, list[str]] = {}
        case_sorted_scores: tuple[float, ...] = ()
        if agentic_retrieve_fn is not None:
            ordered_docs, top_cal, acl_leaks = agentic_retrieve_fn(case)
            predicted_abstain = (not ordered_docs) or (top_cal < abstention_score_floor)
            raw_stages = (stage_rankings_by_query_id or {}).get(case.query_id)
            if raw_stages:
                case_stages = {k: list(v) for k, v in raw_stages.items()}
            if "stage2b" not in case_stages:
                case_stages["stage2b"] = list(ordered_docs)
            raw_scores = (doc_scores_by_query_id or {}).get(case.query_id)
            if raw_scores:
                case_sorted_scores = tuple(
                    sorted((float(v) for v in raw_scores.values()), reverse=True)
                )
        else:
            sub_queries: list[tuple[str, Sequence[float]]] = []
        if agentic_retrieve_fn is None:
            if reranker is not None and subquery_embed_fn is not None and not case.expected_abstain:
                plan = decompose_query_facets(case.query)
                if len(plan.facets) >= 2:
                    seen_fq = {case.query.strip().lower()}
                    for facet in plan.facets:
                        fq = facet.facet_query.strip()
                        if fq and fq.lower() not in seen_fq:
                            seen_fq.add(fq.lower())
                            sub_queries.append((fq, subquery_embed_fn(fq)))
                        if len(sub_queries) >= 3:
                            break

            with conn_mgr.scoped_transaction(principal, enable_hnsw_iterative_scan=True) as conn:
                hits = list(
                    pg_repo.search_doc_chunks_hybrid_rrf(
                        conn=conn,
                        domain_id=domain_id,
                        query_text=case.query,
                        query_embedding=list(case.query_embedding),
                        market_scope=None,
                        top_k=fetch_k,
                        statement_timeout_ms=int(getattr(conn_mgr, "statement_timeout_ms", 60_000)),
                    )
                )
                if sub_queries:
                    by_item = {h.item_id: h for h in hits}
                    for fq, fvec in sub_queries:
                        for sub_hit in pg_repo.search_doc_chunks_hybrid_rrf(
                            conn=conn,
                            domain_id=domain_id,
                            query_text=fq,
                            query_embedding=list(fvec),
                            market_scope=None,
                            top_k=15,
                            statement_timeout_ms=int(
                                getattr(conn_mgr, "statement_timeout_ms", 60_000)
                            ),
                        ):
                            prev = by_item.get(sub_hit.item_id)
                            sub_sc = float(
                                getattr(sub_hit, "calibrated_score", sub_hit.normalized_rrf_score)
                            )
                            prev_sc = (
                                float(getattr(prev, "calibrated_score", prev.normalized_rrf_score))
                                if prev is not None
                                else -1.0
                            )
                            if prev is None or sub_sc > prev_sc:
                                by_item[sub_hit.item_id] = sub_hit
                            if len(by_item) >= 65:
                                break
                        if len(by_item) >= 65:
                            break
                    hits = list(by_item.values())
                hit_ids = [h.item_id for h in hits]
                chunks_by_id = {
                    c.chunk_id: c for c in pg_repo.get_doc_chunks_by_ids(conn, domain_id, hit_ids)
                }

            acl_leaks = 0
            for h in hits:
                ch = chunks_by_id.get(h.item_id)
                if ch is None:
                    continue
                if ch.tenant_id != principal.tenant_id or not set(ch.allowed_scopes).intersection(
                    principal.allowed_scopes
                ):
                    acl_leaks += 1
                if ch.doc_id in case.forbidden_doc_ids:
                    acl_leaks += 1

            if reranker is not None:
                cands: list[RerankCandidate] = []
                hit_cal_by_id: dict[str, float] = {}
                for h in hits:
                    ch = chunks_by_id.get(h.item_id)
                    if ch is None:
                        continue
                    cid_str = str(ch.chunk_id)
                    cal_sc = float(getattr(h, "calibrated_score", h.normalized_rrf_score))
                    hit_cal_by_id[cid_str] = cal_sc
                    cands.append(
                        RerankCandidate(
                            candidate_id=cid_str,
                            title=f"{ch.doc_title} | {ch.section_heading}".strip(),
                            text=f"{ch.contextual_header}\n{ch.verbatim_content}".strip(),
                            prior_score=cal_sc,
                            authority_weight=float(getattr(ch, "authority_weight", 1.0)),
                            is_stale=bool(getattr(ch, "is_stale", False)),
                        )
                    )
                reranked = reranker.rerank(case.query, cands) if cands else []
                doc_best: dict[str, tuple[float, float]] = {}
                for rr_hit in reranked:
                    ch = next(
                        (
                            c
                            for c in chunks_by_id.values()
                            if str(c.chunk_id) == rr_hit.candidate_id
                        ),
                        None,
                    )
                    if ch is None:
                        continue
                    cur = (float(rr_hit.calibrated_score), float(rr_hit.rerank_score))
                    prev_d = doc_best.get(ch.doc_id)
                    if prev_d is None or cur > prev_d:
                        doc_best[ch.doc_id] = cur
                doc_scores = sorted(
                    [(did, sc[0], sc[1]) for did, sc in doc_best.items()],
                    key=lambda item: (item[1], item[2]),
                    reverse=True,
                )
                ordered_docs = [did for did, _, _ in doc_scores]
                top_cal = doc_scores[0][1] if doc_scores else 0.0
                predicted_abstain = (not doc_scores) or (top_cal < abstention_score_floor)
                case_sorted_scores = tuple(float(sc[1]) for sc in doc_scores)
            else:
                ordered_docs = []
                seen_docs: set[str] = set()
                for h in hits:
                    ch = chunks_by_id.get(h.item_id)
                    if ch is None:
                        continue
                    if ch.doc_id not in seen_docs:
                        seen_docs.add(ch.doc_id)
                        ordered_docs.append(ch.doc_id)
                top_score = (
                    float(getattr(hits[0], "calibrated_score", hits[0].normalized_rrf_score))
                    if hits
                    else 0.0
                )
                predicted_abstain = (not hits) or (top_score < abstention_score_floor)

            # Record non-agentic stage diagnostics (dense, lexical, fused Stage-1, Stage-2B).
            dense_docs: list[str] = []
            seen_d: set[str] = set()
            for h in sorted(
                hits,
                key=lambda x: float(getattr(x, "cosine_similarity", 0.0) or 0.0),
                reverse=True,
            ):
                ch = chunks_by_id.get(h.item_id)
                if (
                    ch is not None
                    and float(getattr(h, "cosine_similarity", 0.0) or 0.0) > 0.0
                    and ch.doc_id not in seen_d
                ):
                    seen_d.add(ch.doc_id)
                    dense_docs.append(ch.doc_id)
            lex_docs: list[str] = []
            seen_l: set[str] = set()
            for h in sorted(
                (
                    x
                    for x in hits
                    if int(getattr(x, "bm25_rank", 999999) or 999999) > 0
                    and (
                        float(getattr(x, "bm25_score", 0.0) or 0.0) > 0.0
                        or int(getattr(x, "bm25_rank", 999999) or 999999) < 200
                    )
                ),
                key=lambda x: int(getattr(x, "bm25_rank", 999999) or 999999),
            ):
                ch = chunks_by_id.get(h.item_id)
                if ch is not None and ch.doc_id not in seen_l:
                    seen_l.add(ch.doc_id)
                    lex_docs.append(ch.doc_id)
            fused_docs: list[str] = []
            seen_f: set[str] = set()
            for h in hits:
                ch = chunks_by_id.get(h.item_id)
                if ch is not None and ch.doc_id not in seen_f:
                    seen_f.add(ch.doc_id)
                    fused_docs.append(ch.doc_id)
            case_stages = {
                "dense_only": dense_docs,
                "lexical_only": lex_docs,
                "fused_stage1": fused_docs,
                "stage2b": list(ordered_docs),
            }

        if len(cases) >= 20 and (case_idx % 10 == 0 or case_idx == len(cases)):
            elapsed_s = time.perf_counter() - t_eval_start
            print(
                f"[LAYER-A] {case_idx}/{len(cases)} elapsed={elapsed_s:.1f}s "
                f"({elapsed_s / case_idx:.1f}s/q)",
                flush=True,
            )

        if case.expected_abstain:
            if case.forbidden_doc_ids:
                is_tp = predicted_abstain or not set(ordered_docs).intersection(
                    case.forbidden_doc_ids
                )
            else:
                is_tp = predicted_abstain
            outcomes.append(
                _CaseEvalOutcome(
                    category=case.category,
                    expected_abstain=True,
                    abstain_tp=1 if is_tp else 0,
                    abstain_fp=0,
                    abstain_fn=0 if is_tp else 1,
                    acl_leaks=acl_leaks,
                    has_gold=False,
                )
            )
            continue

        abstain_fp = 1 if predicted_abstain else 0
        gold = set(case.gold_doc_ids)
        if not gold:
            outcomes.append(
                _CaseEvalOutcome(
                    category=case.category,
                    expected_abstain=False,
                    abstain_tp=0,
                    abstain_fp=abstain_fp,
                    abstain_fn=0,
                    acl_leaks=acl_leaks,
                    has_gold=False,
                )
            )
            continue

        final_ranked = case_stages.get("stage2b") or ordered_docs
        r5 = len(set(ordered_docs[:5]).intersection(gold)) / len(gold)
        r10 = len(set(ordered_docs[:10]).intersection(gold)) / len(gold)
        r20 = len(set(ordered_docs[:20]).intersection(gold)) / len(gold)
        r50 = len(set(final_ranked[:50]).intersection(gold)) / len(gold)
        r100 = len(set(final_ranked[:100]).intersection(gold)) / len(gold)
        r150 = len(set(final_ranked[:150]).intersection(gold)) / len(gold)
        r200 = len(set(final_ranked[:200]).intersection(gold)) / len(gold)
        stage_rec_row = {
            st_name: _compute_recall_at_ks(st_docs, gold)
            for st_name, st_docs in case_stages.items()
        }
        comp10 = 1.0 if gold.issubset(set(ordered_docs[:10])) else 0.0
        rr = 0.0
        for rank, did in enumerate(ordered_docs[:20], start=1):
            if did in gold:
                rr = 1.0 / rank
                break
        ndcg10 = _ndcg_at_k(ordered_docs, gold, k=10)
        extra_docs = len([d for d in ordered_docs[:10] if d not in gold])
        outcomes.append(
            _CaseEvalOutcome(
                category=case.category,
                expected_abstain=False,
                abstain_tp=0,
                abstain_fp=abstain_fp,
                abstain_fn=0,
                acl_leaks=acl_leaks,
                has_gold=True,
                r5=r5,
                r10=r10,
                r20=r20,
                r50=r50,
                r100=r100,
                r150=r150,
                r200=r200,
                comp10=comp10,
                mrr=rr,
                ndcg10=ndcg10,
                extra_docs=extra_docs,
                stage_recalls=stage_rec_row,
                sorted_doc_scores=case_sorted_scores,
            )
        )

    overall_rep = _aggregate_outcomes(outcomes)
    by_category: dict[str, LayerARetrievalReport] = {}
    for cat in sorted({o.category for o in outcomes}):
        by_category[cat] = _aggregate_outcomes([o for o in outcomes if o.category == cat])
    return overall_rep, by_category


def evaluate_layer_a_retrieval(
    *,
    conn_mgr: RLSConnectionManager,
    pg_repo: PostgresRLSRepository,
    principal: PrincipalContext,
    domain_id: str,
    cases: Sequence[BenchQueryCase],
    abstention_score_floor: float = 0.25,
    reranker: RerankerProviderSPI | None = None,
    subquery_embed_fn: Callable[[str], Sequence[float]] | None = None,
    candidate_pool_k: int = 50,
    agentic_retrieve_fn: Callable[[BenchQueryCase], tuple[list[str], float, int]] | None = None,
    stage_rankings_by_query_id: Mapping[str, Mapping[str, Sequence[str]]] | None = None,
    doc_scores_by_query_id: Mapping[str, Mapping[str, float]] | None = None,
) -> LayerARetrievalReport:
    """Runs Layer A deterministic PG17 hybrid RRF retrieval metrics under FORCE RLS."""
    overall_rep, _ = evaluate_layer_a_with_breakdown(
        conn_mgr=conn_mgr,
        pg_repo=pg_repo,
        principal=principal,
        domain_id=domain_id,
        cases=cases,
        abstention_score_floor=abstention_score_floor,
        reranker=reranker,
        subquery_embed_fn=subquery_embed_fn,
        candidate_pool_k=candidate_pool_k,
        agentic_retrieve_fn=agentic_retrieve_fn,
        stage_rankings_by_query_id=stage_rankings_by_query_id,
        doc_scores_by_query_id=doc_scores_by_query_id,
    )
    return overall_rep


def enrich_layer_a_report_payload(
    report: dict[str, Any],
    *,
    overall_rep: LayerARetrievalReport,
    cat_reports: Mapping[str, LayerARetrievalReport],
    reranker: Any | None = None,
) -> dict[str, Any]:
    """Attaches stage-by-stage R@5..R@200, score quantiles, and MLX cache/Metal telemetry."""
    from context_scout.agents.mlx_process_cache import (
        get_helper_mlx_cache,
        get_mlx_memory_snapshot,
        get_process_mlx_cache,
    )

    ov = report.get("overall")
    if isinstance(ov, dict):
        ov["doc_recall_at_50"] = overall_rep.doc_recall_at_50
        ov["doc_recall_at_100"] = overall_rep.doc_recall_at_100
        ov["doc_recall_at_150"] = overall_rep.doc_recall_at_150
        ov["doc_recall_at_200"] = overall_rep.doc_recall_at_200
        ov["stage_recalls"] = dict(overall_rep.stage_recalls)
        ov["score_quantiles"] = dict(overall_rep.score_quantiles)

    by_cat = report.get("by_category")
    if isinstance(by_cat, dict):
        for cat, cat_rep in cat_reports.items():
            row = by_cat.get(cat)
            if isinstance(row, dict):
                row["doc_recall_at_50"] = cat_rep.doc_recall_at_50
                row["doc_recall_at_100"] = cat_rep.doc_recall_at_100
                row["doc_recall_at_150"] = cat_rep.doc_recall_at_150
                row["doc_recall_at_200"] = cat_rep.doc_recall_at_200
                row["stage_recalls"] = dict(cat_rep.stage_recalls)
                row["score_quantiles"] = dict(cat_rep.score_quantiles)

    proc_stats = get_process_mlx_cache().stats()
    helper_stats = get_helper_mlx_cache().stats()
    mem = get_mlx_memory_snapshot()
    report["reranker_model_id"] = str(getattr(reranker, "model_id", "") or "")
    report["process_mlx_evictions"] = int(proc_stats.get("evictions", 0) or 0)
    report["helper_mlx_evictions"] = int(helper_stats.get("evictions", 0) or 0)
    report["peak_metal_gb"] = round(float(mem.get("active_plus_cache_peak_mib", 0.0)) / 1024.0, 3)
    return report


def finalize_layer_a_report(
    *,
    report: dict[str, Any],
    overall_rep: LayerARetrievalReport,
    cat_reports: Mapping[str, LayerARetrievalReport],
    reranker: Any | None,
    report_path: Path,
    cache_dir: Path,
    questions: Sequence[Any],
    run_tag: str | None,
) -> dict[str, Any]:
    """Enriches, writes, and auto-appends a Layer A evaluation report to the benchmark ledger."""
    enrich_layer_a_report_payload(
        report, overall_rep=overall_rep, cat_reports=cat_reports, reranker=reranker
    )
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    if run_tag or os.environ.get("SCOUT_BENCHMARK_LEDGER_DIR"):
        try:
            from context_scout.evals.benchmark_run_ledger import record_erb_layer_a_run

            record_erb_layer_a_run(
                report=report,
                report_path=report_path,
                cache_dir=cache_dir,
                questions_by_id={q.query_id: q for q in questions},
            )
        except Exception as exc:
            logging.getLogger(__name__).warning(
                "Layer A ledger append skipped (%s): %s", type(exc).__name__, exc
            )
    return report


def finalize_layer_b_summary(
    *,
    summary: dict[str, Any],
    rows_out: Sequence[Mapping[str, Any]],
    reports_dir: Path,
    scale: str,
    split: str,
    subset_suffix: str,
    tag_suffix: str,
    gen_path: Path,
    run_tag: str | None,
    cache_dir: Path,
) -> dict[str, Any]:
    """Exports Onyx answers, writes Layer B summary JSON, and auto-appends to the ledger."""
    if run_tag:
        from context_scout.evals.enterprise_rag_bench.official_bench_exporter import (
            export_onyx_answers_jsonl,
        )

        export_onyx_answers_jsonl(
            [
                {
                    "question_id": r["query_id"],
                    "answer": r.get("answer") or r.get("answer_excerpt") or "",
                    "document_ids": r.get("cited_doc_ids") or [],
                    "abstained": bool(r.get("abstained", False)),
                }
                for r in rows_out
            ],
            reports_dir / f"answers_{scale}_{split}{subset_suffix}{tag_suffix}.jsonl",
        )
    summary_path = reports_dir / f"layer_b_{scale}_{split}{subset_suffix}{tag_suffix}.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if run_tag or os.environ.get("SCOUT_BENCHMARK_LEDGER_DIR"):
        try:
            from context_scout.evals.benchmark_run_ledger import record_erb_layer_b_stage0_run

            record_erb_layer_b_stage0_run(
                summary=summary,
                summary_path=summary_path,
                generations_jsonl=gen_path,
                rows_out=rows_out,
                run_tag=run_tag,
                cache_dir=cache_dir,
            )
        except Exception as exc:
            logging.getLogger(__name__).warning(
                "Layer B ledger append skipped (%s): %s", type(exc).__name__, exc
            )
    return summary


def build_layer_a_report_payload(
    *,
    scale: str,
    split: str,
    subset: str,
    is_filtered_subset: bool,
    active_fp: str,
    run_tag: str | None,
    use_agentic_retriever: bool,
    use_agentic_llm: bool,
    layer_a_cache_path: Path | None,
    domain_id: str,
    manifest_sha256: str,
    oracle_recall_val: float | None,
    oracle_queries_val: int,
    p50_ms: float,
    p95_ms: float,
    agentic_latencies_ms: Sequence[float],
    agentic_hops: Sequence[int],
    failure_counts: dict[str, Any],
    overall_rep: Any,
    cat_reports: Mapping[str, Any],
) -> dict[str, Any]:
    """Formats the persisted Layer A JSON report dictionary from evaluator summaries."""
    by_cat = {
        cat: {
            "queries": r.total_queries,
            "gold_bearing_queries": r.gold_bearing_queries,
            "doc_recall_at_5": r.doc_recall_at_5,
            "doc_recall_at_10": r.doc_recall_at_10,
            "doc_recall_at_20": r.doc_recall_at_20,
            "completeness_at_10": r.completeness_at_10,
            "mrr": r.mrr,
            "ndcg_at_10": r.ndcg_at_10,
            "abstention_recall": r.abstention_recall,
            "acl_leaks": r.cross_tenant_or_acl_leaks,
        }
        for cat, r in cat_reports.items()
    }
    ag_sorted = sorted(agentic_latencies_ms)
    ag_p50 = round(ag_sorted[len(ag_sorted) // 2], 2) if ag_sorted else 0.0
    ag_p95 = round(ag_sorted[int(0.95 * (len(ag_sorted) - 1))], 2) if ag_sorted else 0.0
    return {
        "scale": scale,
        "split": split,
        "subset": subset,
        "is_filtered_subset": is_filtered_subset,
        "active_config_fingerprint": active_fp,
        "run_tag": run_tag,
        "use_agentic_retriever": use_agentic_retriever,
        "use_agentic_llm": use_agentic_llm,
        "layer_a_cache_path": str(layer_a_cache_path) if layer_a_cache_path else None,
        "domain_id": domain_id,
        "config_fingerprint": active_fp,
        "manifest_sha256": manifest_sha256,
        "oracle_hnsw_recall_at_10": oracle_recall_val,
        "oracle_queries": oracle_queries_val,
        "latency_p50_ms": p50_ms,
        "latency_p95_ms": p95_ms,
        "agentic_latency_p50_ms": ag_p50,
        "agentic_latency_p95_ms": ag_p95,
        "agentic_avg_hops": round(sum(agentic_hops) / max(1, len(agentic_hops)), 3)
        if agentic_hops
        else 0.0,
        "agentic_failure_counts": failure_counts,
        "overall": {
            "total_queries": overall_rep.total_queries,
            "gold_bearing_queries": overall_rep.gold_bearing_queries,
            "doc_recall_at_5": overall_rep.doc_recall_at_5,
            "doc_recall_at_10": overall_rep.doc_recall_at_10,
            "doc_recall_at_20": overall_rep.doc_recall_at_20,
            "completeness_at_10": overall_rep.completeness_at_10,
            "mrr": overall_rep.mrr,
            "ndcg_at_10": overall_rep.ndcg_at_10,
            "invalid_extra_docs_avg": overall_rep.invalid_extra_docs_avg,
            "abstention_precision": overall_rep.abstention_precision,
            "abstention_recall": overall_rep.abstention_recall,
            "cross_tenant_or_acl_leaks": overall_rep.cross_tenant_or_acl_leaks,
        },
        "by_category": by_cat,
    }
