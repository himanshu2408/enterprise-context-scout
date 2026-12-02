"""Layer A deterministic retrieval evaluator & Cohen's kappa judge-calibration helper."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from context_scout.agents.intent_router import decompose_query_facets
from context_scout.db.repositories import PostgresRLSRepository
from context_scout.db.session import RLSConnectionManager
from context_scout.retrieval.reranker import RerankCandidate, RerankerProviderSPI
from context_scout.schemas.contracts import PrincipalContext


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
    comp10: float = 0.0
    mrr: float = 0.0
    ndcg10: float = 0.0
    extra_docs: int = 0


def _aggregate_outcomes(outcomes: Sequence[_CaseEvalOutcome]) -> LayerARetrievalReport:
    gold_outcomes = [o for o in outcomes if o.has_gold]
    pos_r5 = [o.r5 for o in gold_outcomes]
    pos_r10 = [o.r10 for o in gold_outcomes]
    pos_r20 = [o.r20 for o in gold_outcomes]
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
) -> tuple[LayerARetrievalReport, dict[str, LayerARetrievalReport]]:
    """Runs Layer A PG17 retrieval once per query and returns (overall, by_category)."""
    if not cases:
        raise ValueError("cases must be non-empty")

    outcomes: list[_CaseEvalOutcome] = []
    fetch_k = candidate_pool_k if reranker is not None else 20

    for case in cases:
        if agentic_retrieve_fn is not None:
            ordered_docs, top_cal, acl_leaks = agentic_retrieve_fn(case)
            predicted_abstain = (not ordered_docs) or (top_cal < abstention_score_floor)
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

        r5 = len(set(ordered_docs[:5]).intersection(gold)) / len(gold)
        r10 = len(set(ordered_docs[:10]).intersection(gold)) / len(gold)
        r20 = len(set(ordered_docs[:20]).intersection(gold)) / len(gold)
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
                comp10=comp10,
                mrr=rr,
                ndcg10=ndcg10,
                extra_docs=extra_docs,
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
    )
    return overall_rep
