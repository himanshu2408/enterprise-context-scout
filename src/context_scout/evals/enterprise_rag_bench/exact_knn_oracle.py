"""Exact-kNN brute-force oracle vs HNSW halfvec recall auditor under FORCE RLS."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from context_scout.db.session import RLSConnectionManager
from context_scout.schemas.contracts import PrincipalContext


@dataclass(frozen=True)
class ExactKnnOracleReport:
    """Comparison of pgvector HNSW iterative scan against exact sequential kNN."""

    queries_evaluated: int
    top_k: int
    recall_at_k: float
    per_query_recalls: tuple[float, ...]


def evaluate_hnsw_vs_exact_knn(
    *,
    conn_mgr: RLSConnectionManager,
    principal: PrincipalContext,
    domain_id: str,
    query_vectors: Sequence[Sequence[float]],
    top_k: int = 10,
) -> ExactKnnOracleReport:
    """Measures HNSW Recall@K against exact sequential cosine kNN under FORCE RLS."""
    if not query_vectors:
        return ExactKnnOracleReport(
            queries_evaluated=0, top_k=top_k, recall_at_k=1.0, per_query_recalls=()
        )
    recalls: list[float] = []
    for q_vec in query_vectors:
        dim = len(q_vec)
        hv_lit = "[" + ",".join(f"{v:.6f}" for v in q_vec) + "]"
        with conn_mgr.scoped_transaction(principal, enable_hnsw_iterative_scan=True) as conn:
            hnsw_rows = conn.execute(
                f"""
                SELECT chunk_id
                FROM doc_chunks
                WHERE domain_id = %s
                  AND NOT is_stale
                  AND vector_dims(embedding_halfvec) = %s
                ORDER BY (embedding_halfvec::halfvec({dim})) <=> (%s::halfvec({dim}))
                LIMIT %s;
                """,
                (domain_id, dim, hv_lit, top_k),
            ).fetchall()
            conn.execute("SET LOCAL statement_timeout = '180s';")
            conn.execute("SET LOCAL max_parallel_workers_per_gather = 4;")
            conn.execute("SET LOCAL jit = off;")
            conn.execute("SET LOCAL enable_indexscan = off;")
            conn.execute("SET LOCAL enable_bitmapscan = off;")
            exact_rows = conn.execute(
                f"""
                SELECT chunk_id
                FROM doc_chunks
                WHERE domain_id = %s
                  AND NOT is_stale
                  AND vector_dims(embedding_halfvec) = %s
                ORDER BY (embedding_halfvec::halfvec({dim})) <=> (%s::halfvec({dim}))
                LIMIT %s;
                """,
                (domain_id, dim, hv_lit, top_k),
            ).fetchall()
        hnsw_set = {str(r[0]) for r in hnsw_rows}
        exact_set = {str(r[0]) for r in exact_rows}
        if not exact_set:
            recalls.append(1.0)
        else:
            recalls.append(len(hnsw_set.intersection(exact_set)) / len(exact_set))

    mean_recall = round(sum(recalls) / len(recalls), 6)
    return ExactKnnOracleReport(
        queries_evaluated=len(recalls),
        top_k=top_k,
        recall_at_k=mean_recall,
        per_query_recalls=tuple(round(r, 6) for r in recalls),
    )
