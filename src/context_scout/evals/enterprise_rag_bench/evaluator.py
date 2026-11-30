"""Layer A deterministic retrieval evaluator & Cohen's kappa judge-calibration helper."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from context_scout.db.repositories import PostgresRLSRepository
from context_scout.db.session import RLSConnectionManager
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
    doc_recall_at_5: float
    doc_recall_at_10: float
    doc_recall_at_20: float
    completeness_at_10: float
    mrr: float
    ndcg_at_10: float
    invalid_extra_docs_avg: float
    abstention_precision: float
    abstention_recall: float
    cross_tenant_or_acl_leaks: int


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


def evaluate_layer_a_retrieval(
    *,
    conn_mgr: RLSConnectionManager,
    pg_repo: PostgresRLSRepository,
    principal: PrincipalContext,
    domain_id: str,
    cases: Sequence[BenchQueryCase],
    abstention_score_floor: float = 0.25,
) -> LayerARetrievalReport:
    """Runs Layer A deterministic PG17 hybrid RRF retrieval metrics under FORCE RLS."""
    if not cases:
        raise ValueError("cases must be non-empty")

    pos_r5: list[float] = []
    pos_r10: list[float] = []
    pos_r20: list[float] = []
    pos_comp10: list[float] = []
    pos_mrr: list[float] = []
    pos_ndcg10: list[float] = []
    extra_docs_counts: list[int] = []

    abstain_tp = 0
    abstain_fp = 0
    abstain_fn = 0
    acl_leaks = 0

    for case in cases:
        with conn_mgr.scoped_transaction(principal, enable_hnsw_iterative_scan=True) as conn:
            hits = pg_repo.search_doc_chunks_hybrid_rrf(
                conn=conn,
                domain_id=domain_id,
                query_text=case.query,
                query_embedding=list(case.query_embedding),
                market_scope=None,
                top_k=20,
            )
            hit_ids = [h.item_id for h in hits]
            chunks_by_id = {
                c.chunk_id: c for c in pg_repo.get_doc_chunks_by_ids(conn, domain_id, hit_ids)
            }

        ordered_docs: list[str] = []
        seen_docs: set[str] = set()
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
            if predicted_abstain or not set(ordered_docs).intersection(case.forbidden_doc_ids):
                abstain_tp += 1
            else:
                abstain_fn += 1
            continue

        if predicted_abstain:
            abstain_fp += 1

        gold = set(case.gold_doc_ids)
        if not gold:
            continue
        r5 = len(set(ordered_docs[:5]).intersection(gold)) / len(gold)
        r10 = len(set(ordered_docs[:10]).intersection(gold)) / len(gold)
        r20 = len(set(ordered_docs[:20]).intersection(gold)) / len(gold)
        pos_r5.append(r5)
        pos_r10.append(r10)
        pos_r20.append(r20)
        pos_comp10.append(1.0 if gold.issubset(set(ordered_docs[:10])) else 0.0)
        rr = 0.0
        for rank, did in enumerate(ordered_docs[:20], start=1):
            if did in gold:
                rr = 1.0 / rank
                break
        pos_mrr.append(rr)
        pos_ndcg10.append(_ndcg_at_k(ordered_docs, gold, k=10))
        extra_docs_counts.append(len([d for d in ordered_docs[:10] if d not in gold]))

    def _avg(vals: list[float]) -> float:
        return round(sum(vals) / len(vals), 6) if vals else 0.0

    abs_prec = round(abstain_tp / max(1, abstain_tp + abstain_fp), 6)
    abs_rec = round(abstain_tp / max(1, abstain_tp + abstain_fn), 6)
    return LayerARetrievalReport(
        total_queries=len(cases),
        doc_recall_at_5=_avg(pos_r5),
        doc_recall_at_10=_avg(pos_r10),
        doc_recall_at_20=_avg(pos_r20),
        completeness_at_10=_avg(pos_comp10),
        mrr=_avg(pos_mrr),
        ndcg_at_10=_avg(pos_ndcg10),
        invalid_extra_docs_avg=round(sum(extra_docs_counts) / max(1, len(extra_docs_counts)), 6),
        abstention_precision=abs_prec,
        abstention_recall=abs_rec,
        cross_tenant_or_acl_leaks=acl_leaks,
    )
