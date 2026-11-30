"""Isolated EnterpriseRAG-Bench scale qualification & evaluation harness."""

from context_scout.evals.enterprise_rag_bench.bulk_loader import (
    BenchTargetGuardError,
    DiskEmbeddingCache,
    bulk_ingest_chunks_isolated,
    validate_isolated_bench_target,
)
from context_scout.evals.enterprise_rag_bench.chat_aware_chunker import (
    BenchRawDocument,
    chunk_enterprise_document,
)
from context_scout.evals.enterprise_rag_bench.evaluator import (
    BenchQueryCase,
    LayerARetrievalReport,
    compute_cohens_kappa,
    evaluate_layer_a_retrieval,
)
from context_scout.evals.enterprise_rag_bench.exact_knn_oracle import (
    ExactKnnOracleReport,
    evaluate_hnsw_vs_exact_knn,
)
from context_scout.evals.enterprise_rag_bench.split_manifest import (
    AclNegativeQuery,
    StratifiedSplitManifest,
    build_acl_negative_queries,
    build_stratified_dev_test_split,
)

__all__ = [
    "AclNegativeQuery",
    "BenchQueryCase",
    "BenchRawDocument",
    "BenchTargetGuardError",
    "DiskEmbeddingCache",
    "ExactKnnOracleReport",
    "LayerARetrievalReport",
    "StratifiedSplitManifest",
    "build_acl_negative_queries",
    "build_stratified_dev_test_split",
    "bulk_ingest_chunks_isolated",
    "chunk_enterprise_document",
    "compute_cohens_kappa",
    "evaluate_hnsw_vs_exact_knn",
    "evaluate_layer_a_retrieval",
    "validate_isolated_bench_target",
]
