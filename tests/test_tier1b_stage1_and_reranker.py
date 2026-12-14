"""Unit tests for Tier 1B Stage-1 recall/DBSF/dedup, ModernBERT MPS config, and instrumentation."""

from __future__ import annotations

import inspect
from collections.abc import Sequence
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

import pytest

from context_scout.agents.workflow_pkg.agentic_doc_retriever import AgenticDocRetriever
from context_scout.agents.workflow_pkg.agentic_followup_helpers import (
    compute_pool_dbsf,
    compute_pool_rrf,
    deduplicate_hop1_pool_per_doc,
    resolve_stage1_fusion_mode,
)
from context_scout.config import ModelGovernancePolicy, ScoutSettings
from context_scout.db.schema import DocChunkRecord
from context_scout.db.session import RLSConnectionManager
from context_scout.evals.enterprise_rag_bench.evaluator import (
    BenchQueryCase,
    evaluate_layer_a_with_breakdown,
)
from context_scout.evals.enterprise_rag_bench.fast_loop_subsets import build_bench_reranker
from context_scout.retrieval.mlx_qwen_reranker import TwoStageCascadeRerankerProvider
from context_scout.retrieval.rerank_utils import (
    build_cross_encoder_config_kwargs,
    build_cross_encoder_model_kwargs,
    resolve_stage1_reranker_config,
)
from context_scout.retrieval.reranker import (
    DomainGlossary,
    RerankCandidate,
    RerankResult,
    SentenceTransformersRerankerProvider,
    get_reranker_provider,
    resolve_reranker_model_spec,
)
from context_scout.schemas.contracts import PrincipalContext, RoleType


def _make_chunk(doc_id: str, ordinal: int, text: str = "body") -> DocChunkRecord:
    return DocChunkRecord(
        chunk_id=uuid4(),
        tenant_id=UUID("11111111-2222-4333-8444-555555555555"),
        domain_id="dom",
        doc_id=doc_id,
        doc_title=f"Title {doc_id}",
        source_uri=f"doc://{doc_id}",
        market_scope=None,
        published_date=None,
        authority_weight=1.0,
        section_heading="Sec",
        contextual_header="Hdr",
        verbatim_content=text,
        metadata_json={},
        allowed_scopes=["public_eng"],
        embedding=[],
        source_type="confluence",
        version_str="1",
        is_stale=False,
        stale_reason=None,
        embedding_space_id="embeddinggemma-2-768",
        chunk_ordinal=ordinal,
        is_low_signal=False,
    )


def test_hnsw_ef_search_defaults_160_and_honors_env_override(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("SCOUT_HNSW_EF_SEARCH", raising=False)
    mgr = RLSConnectionManager(
        "postgresql://scout_app_user@127.0.0.1:5432/context_scout", use_pool=False
    )
    assert mgr._hnsw_ef_search == 160
    monkeypatch.setenv("SCOUT_HNSW_EF_SEARCH", "200")
    mgr_200 = RLSConnectionManager(
        "postgresql://scout_app_user@127.0.0.1:5432/context_scout", use_pool=False
    )
    assert mgr_200._hnsw_ef_search == 200
    common_src = Path("src/context_scout/mcp_servers/common.py").read_text(encoding="utf-8")
    assert "SCOUT_HNSW_EF_SEARCH" in common_src
    assert 'else "160"' in common_src


def test_deduplicate_hop1_pool_per_doc_preserves_top_cos_and_top_fts() -> None:
    c_cos = _make_chunk("doc_multi", 0, "semantic hit")
    c_mid = _make_chunk("doc_multi", 1, "middle hit")
    c_fts = _make_chunk("doc_multi", 2, "lexical hit")
    c_other = _make_chunk("doc_single", 0, "other doc")
    cos_by_id = {
        c_cos.chunk_id: 0.91,
        c_mid.chunk_id: 0.72,
        c_fts.chunk_id: 0.40,
        c_other.chunk_id: 0.85,
    }
    fts_by_id = {c_fts.chunk_id: 1, c_mid.chunk_id: 8}

    dedup = deduplicate_hop1_pool_per_doc(
        [c_cos, c_mid, c_fts, c_other], cos_by_id, fts_by_id, max_chunks_per_doc=2
    )
    kept_ids = {c.chunk_id for c in dedup}
    assert len(dedup) == 3
    assert c_cos.chunk_id in kept_ids
    assert c_fts.chunk_id in kept_ids
    assert c_other.chunk_id in kept_ids
    assert c_mid.chunk_id not in kept_ids


def test_compute_pool_dbsf_zero_anchored_prevents_tail_lexical_floor() -> None:
    chunks = [_make_chunk(f"d{i}", 0) for i in range(151)]
    cos_by_id: dict[UUID, float] = {}
    fts_by_id: dict[UUID, int] = {}
    for rank, ch in enumerate(chunks[:150], start=1):
        # Varying baseline cosines so weak 0.25 sits near/below mean-3*std rather than constant.
        cos_by_id[ch.chunk_id] = 0.55 - (rank / 150.0) * 0.30
        fts_by_id[ch.chunk_id] = rank
    # Strong dense-only semantic hit absent from FTS:
    semantic_only = chunks[150]
    cos_by_id[semantic_only.chunk_id] = 0.88

    dbsf = compute_pool_dbsf(chunks, cos_by_id, fts_by_id)
    tail_noise = chunks[149]  # rank #150 FTS + weak 0.25 cosine
    # Lexical-only rank #150 (with cos=0) must stay far below semantic_only (~0.05 vs ~0.50).
    lex_only_tail = compute_pool_dbsf(
        [*chunks[:149], _make_chunk("lex_tail", 0), semantic_only],
        {c.chunk_id: cos_by_id[c.chunk_id] for c in chunks[:149]} | {semantic_only.chunk_id: 0.88},
        fts_by_id | {},
    )
    assert dbsf[tail_noise.chunk_id] < 0.20
    assert dbsf[semantic_only.chunk_id] > dbsf[tail_noise.chunk_id]
    assert lex_only_tail[semantic_only.chunk_id] > 0.40
    assert resolve_stage1_fusion_mode("dbsf") == "dbsf"
    assert resolve_stage1_fusion_mode("rrf") == "rrf"
    assert compute_pool_rrf(chunks[:2], cos_by_id, fts_by_id)


def test_agentic_retriever_keeps_full_pool_for_multi_hit_and_pins_while_deduping_rerank(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    d_multi = [_make_chunk("doc_multi", i, f"ENG-77 detail {i}") for i in range(4)]
    d_extra = [_make_chunk(f"doc_{i}", 0, "general note") for i in range(6)]
    all_rows = [
        (d_multi[0], 0.90, 1),
        (d_multi[1], 0.80, -1),
        (d_multi[2], 0.70, 2),
        (d_multi[3], 0.60, -1),
        *[(ch, 0.55 - i * 0.02, -1) for i, ch in enumerate(d_extra)],
    ]

    class _FakeRepo:
        def fetch_agentic_candidate_pool(self, *_a: Any, **_kw: Any) -> list[Any]:
            return list(all_rows)

    seen_rerank_ids: list[str] = []

    class _FakeCascade:
        model_id = "stage1+stage2"
        provider_name = "mlx-cascade"

        def get_last_stage1_scores(self) -> dict[str, float]:
            return {cid: 0.9 if i == 0 else 0.5 for i, cid in enumerate(seen_rerank_ids)}

        def rerank(self, _q: str, cands: Sequence[RerankCandidate]) -> list[RerankResult]:
            seen_rerank_ids[:] = [c.candidate_id for c in cands]
            return [
                RerankResult(
                    candidate_id=c.candidate_id,
                    rerank_score=0.92 if i == 0 else 0.45,
                    calibrated_score=0.90 if i == 0 else 0.40,
                    original_rank=i + 1,
                    new_rank=i + 1,
                )
                for i, c in enumerate(cands)
            ]

    retriever = AgenticDocRetriever(
        repo=_FakeRepo(),
        reranker=_FakeCascade(),
        embed_fn=lambda _t: [0.1] * 768,
        max_hops=1,
    )
    principal = PrincipalContext(
        user_id="u1",
        role=RoleType.ENGINEER,
        allowed_scopes=["public_eng"],
        tenant_id=UUID("11111111-2222-4333-8444-555555555555"),
    )
    monkeypatch.setenv("SCOUT_STAGE1_MAX_CHUNKS_PER_DOC", "2")
    res = retriever.retrieve(
        principal=principal,
        domain_id="dom",
        query="Summarize non-pinned architectural details",
        query_embedding=[0.1] * 768,
        top_docs=10,
        skip_window_hydration=True,
    )
    # Without pin match, doc_multi is capped at 2 chunks in Hop-1 rerank selection
    reranked_multi = [c for c in d_multi if str(c.chunk_id) in seen_rerank_ids]
    assert len(reranked_multi) == 2
    assert set(["dense_only", "lexical_only", "fused_stage1", "stage2a", "stage2b"]).issubset(
        res.stage_doc_rankings
    )


def test_modernbert_registry_mps_kwargs_and_1024_overrides(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    policy = ModelGovernancePolicy.default()
    assert (
        policy.validate_local_model_id("Alibaba-NLP/gte-reranker-modernbert-base")
        == "Alibaba-NLP/gte-reranker-modernbert-base"
    )
    spec = resolve_reranker_model_spec("Alibaba-NLP/gte-reranker-modernbert-base")
    assert spec.family == "Alibaba-NLP/gte-reranker-modernbert-base"
    assert spec.max_length == 8192

    mps_kwargs = build_cross_encoder_model_kwargs("Alibaba-NLP/gte-reranker-modernbert-base", "mps")
    assert mps_kwargs is not None
    assert mps_kwargs.get("attn_implementation") == "sdpa"
    assert "reference_compile" not in mps_kwargs

    from transformers import ModernBertConfig

    expected_cfg = (
        {"reference_compile": False}
        if "reference_compile" in inspect.signature(ModernBertConfig.__init__).parameters
        else None
    )
    assert (
        build_cross_encoder_config_kwargs("Alibaba-NLP/gte-reranker-modernbert-base")
        == expected_cfg
    )

    monkeypatch.delenv("SCOUT_RERANKER_STAGE1_MODEL_ID", raising=False)
    monkeypatch.delenv("SCOUT_RERANKER_MODEL_ID", raising=False)
    monkeypatch.delenv("SCOUT_RERANKER_STAGE1_MAX_LENGTH", raising=False)
    monkeypatch.delenv("SCOUT_RERANKER_MAX_LENGTH", raising=False)
    assert resolve_stage1_reranker_config(ScoutSettings()) == ("BAAI/bge-reranker-v2-m3", 512)
    monkeypatch.setenv("SCOUT_RERANKER_STAGE1_MAX_LENGTH", "1024")
    assert resolve_stage1_reranker_config(ScoutSettings()) == ("BAAI/bge-reranker-v2-m3", 1024)

    monkeypatch.setenv("SCOUT_RERANKER_MODEL_ID", "Alibaba-NLP/gte-reranker-modernbert-base")
    monkeypatch.setenv("SCOUT_RERANKER_STAGE1_MAX_LENGTH", "1024")
    monkeypatch.setenv("SCOUT_BENCH_RERANKER_MODE", "bge_only")
    bench_rr = build_bench_reranker()
    assert isinstance(bench_rr, SentenceTransformersRerankerProvider)
    assert bench_rr.model_id == "Alibaba-NLP/gte-reranker-modernbert-base"
    assert bench_rr._max_length == 1024

    st_rr = get_reranker_provider(
        ScoutSettings(reranker_provider="sentence-transformers", use_live_mlx=True)
    )
    assert isinstance(st_rr, SentenceTransformersRerankerProvider)
    assert st_rr.model_id == "Alibaba-NLP/gte-reranker-modernbert-base"
    assert st_rr._max_length == 1024


def test_two_stage_cascade_records_thread_local_stage1_scores() -> None:
    class _StubReranker:
        def __init__(self, mid: str, by_doc: dict[str, float]) -> None:
            self._mid = mid
            self._by_doc = by_doc

        @property
        def model_id(self) -> str:
            return self._mid

        @property
        def provider_name(self) -> str:
            return "stub"

        def score_pair_tuples(self, pairs: Sequence[tuple[str, str]]) -> list[float]:
            return [self._by_doc[d] for _, d in pairs]

        def score_pairs(self, _q: str, docs: Sequence[str]) -> list[float]:
            return [self._by_doc[str(d)] for d in docs]

        def rerank(
            self,
            query: str,
            candidates: Sequence[RerankCandidate],
            *,
            top_k: int | None = None,
            glossary: DomainGlossary | None = None,
        ) -> list[RerankResult]:
            _ = (query, candidates, top_k, glossary)
            return []

    cascade = TwoStageCascadeRerankerProvider(
        stage1=_StubReranker("s1", {"a": 0.4, "b": 0.8}),
        stage2=_StubReranker("s2", {"a": 0.2, "b": 0.95}),
        stage2_top_n=2,
    )
    cands = [
        RerankCandidate(candidate_id="c1", text="a"),
        RerankCandidate(candidate_id="c2", text="b"),
    ]
    res = cascade.rerank("query", cands)
    assert res[0].candidate_id == "c2"
    assert cascade.get_last_stage1_scores() == {"c1": 0.4, "c2": 0.8}


def test_evaluator_stage_recalls_and_score_quantiles() -> None:
    principal = PrincipalContext(
        user_id="u",
        role=RoleType.ENGINEER,
        allowed_scopes=["public_eng"],
        tenant_id=UUID("11111111-2222-4333-8444-555555555555"),
    )
    cases = [
        BenchQueryCase(
            query_id="q1",
            category="semantic",
            query="q1",
            gold_doc_ids=("d_gold",),
            query_embedding=[0.1] * 8,
        )
    ]
    stage_map = {
        "q1": {
            "dense_only": [f"x{i}" for i in range(60)] + ["d_gold"],
            "lexical_only": [],
            "fused_stage1": [f"x{i}" for i in range(12)] + ["d_gold"],
            "stage2a": [f"x{i}" for i in range(4)] + ["d_gold"],
            "stage2b": ["d_gold"] + [f"x{i}" for i in range(6)],
        }
    }
    score_map = {"q1": {"d_gold": 0.90, "x0": 0.75, "x1": 0.72, "x2": 0.70, "x3": 0.68, "x4": 0.65}}
    lazy_stages: dict[str, dict[str, list[str]]] = {}
    lazy_scores: dict[str, dict[str, float]] = {}

    def _lazy_agentic(c: BenchQueryCase) -> tuple[list[str], float, int]:
        lazy_stages[c.query_id] = stage_map[c.query_id]
        lazy_scores[c.query_id] = score_map[c.query_id]
        return stage_map[c.query_id]["stage2b"][:20], 0.90, 0

    rep, by_cat = evaluate_layer_a_with_breakdown(
        conn_mgr=None,  # type: ignore[arg-type]
        pg_repo=None,  # type: ignore[arg-type]
        principal=principal,
        domain_id="dom",
        cases=cases,
        agentic_retrieve_fn=_lazy_agentic,
        stage_rankings_by_query_id=lazy_stages,
        doc_scores_by_query_id=lazy_scores,
    )
    assert rep.doc_recall_at_5 == pytest.approx(1.0)
    assert rep.doc_recall_at_150 == pytest.approx(1.0)
    assert rep.stage_recalls["dense_only"]["r50"] == pytest.approx(0.0)
    assert rep.stage_recalls["dense_only"]["r100"] == pytest.approx(1.0)
    assert rep.stage_recalls["fused_stage1"]["r20"] == pytest.approx(1.0)
    assert rep.stage_recalls["stage2a"]["r5"] == pytest.approx(1.0)
    assert rep.score_quantiles["scores_top1"]["p50"] == pytest.approx(0.90)
    assert rep.score_quantiles["scores_top1_minus_6"]["p50"] == pytest.approx(0.25)
    assert rep.score_quantiles["scores_top1_minus_6"]["sharp_gate_pass_rate"] == pytest.approx(1.0)
    assert "semantic" in by_cat and by_cat["semantic"].stage_recalls["dense_only"]["r100"] == 1.0
