"""Unit tests for whole_doc pool fusion, logit rerank cascade, and cached parity."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest


def test_rrf_fuse_deduplicates_within_single_list_and_orders_only() -> None:
    from context_scout.whole_doc.pool import rrf_fuse

    fused = rrf_fuse(
        {
            "v1": ["a", "a", "a", "b"],
            "v2": ["b", "c"],
        },
        rrf_k=60,
        top_k=10,
    )
    scores = dict(fused)
    assert scores["a"] == pytest.approx(1.0 / 61.0)
    assert scores["b"] == pytest.approx(1.0 / 62.0 + 1.0 / 61.0)
    assert [d for d, _ in fused[:3]] == ["b", "a", "c"]


def test_soft_source_boost_never_hard_filters_docs() -> None:
    from context_scout.whole_doc.pool import apply_soft_source_boost

    rankings = {"q1": ["d_jira", "d_gmail", "d_slack"]}
    doc_to_source = {"d_jira": "jira", "d_gmail": "gmail", "d_slack": "slack"}
    probs = {"q1": {"gmail": 0.99}}
    boosted = apply_soft_source_boost(
        rankings, doc_to_source, probs, rrf_k=60, boost_alpha=0.25, top_k=10
    )
    assert set(boosted["q1"]) == {"d_jira", "d_gmail", "d_slack"}
    assert boosted["q1"][0] == "d_gmail"


def test_build_b0_views_250_preserves_head_intact() -> None:
    from context_scout.whole_doc.pool import build_b0_views_250

    head = [f"h{i}" for i in range(100)]
    a45 = [f"x{i}" for i in range(80)] + ["h0"]
    a4s = [f"y{i}" for i in range(80)]
    a0 = [f"z{i}" for i in range(80)]
    out = build_b0_views_250(
        {"q1": [*head, "extra_tail"]},
        {"q1": a45},
        {"q1": a4s},
        {"q1": a0},
        keep_head=100,
        pool_size=250,
    )
    assert out["q1"][:100] == head
    assert len(out["q1"]) == 250
    assert len(set(out["q1"])) == 250
    assert out["q1"][100] == "x0"


def test_logit_clipping_and_coverage_tiered_non_alphabetical_tail() -> None:
    from context_scout.whole_doc.rerank import logit, rank_logit_cascade

    assert logit(0.5) == pytest.approx(0.0)
    assert logit(0.0) == pytest.approx(math.log(1e-6 / (1.0 - 1e-6)))
    assert logit(1.0) == pytest.approx(math.log((1.0 - 1e-6) / 1e-6))

    # Regression for P3 build_b1_cascade.py:62 alphabetical tail bug:
    # Unscored tail docs z_first, a_second MUST keep base_docs order (z_first before a_second).
    pool = {"q1": ["d_scored_2", "d_scored_1", "z_first", "a_second", "m_third"]}
    s1 = {"q1": {"d_scored_2": 0.9, "d_scored_1": 0.99}}
    s2 = {"q1": {"d_scored_2": 0.2, "d_scored_1": 0.95}}
    ranked = rank_logit_cascade(pool, [s1, s2], top_k=5, max_out=5)
    assert ranked["q1"] == ["d_scored_1", "d_scored_2", "z_first", "a_second", "m_third"]


def test_logit_cascade_beats_raw_probability_saturation() -> None:
    from context_scout.whole_doc.rerank import rank_logit_cascade

    # d_confident has 0.9999 & 0.50 (logit ~ 9.21 + 0 = +4.605)
    # d_flat has 0.80 & 0.80 (logit ~ 1.386 + 1.386 = +1.386)
    pool = {"q1": ["d_flat", "d_confident"]}
    s1 = {"q1": {"d_flat": 0.80, "d_confident": 0.9999}}
    s2 = {"q1": {"d_flat": 0.80, "d_confident": 0.50}}
    ranked = rank_logit_cascade(pool, [s1, s2], top_k=2, max_out=2)
    assert ranked["q1"][0] == "d_confident"


def test_rerank_cascade_deduplicates_calls_and_fails_closed() -> None:
    from context_scout.whole_doc.rerank import LogitCascadeReranker

    class _CountingScorer:
        def __init__(self, name: str, base: float, *, fail: bool = False) -> None:
            self.model_id = name
            self.base = base
            self.fail = fail
            self.calls: list[tuple[str, str]] = []

        def score_pairs(self, query: str, docs: list[tuple[str, str]]) -> dict[str, float]:
            if self.fail:
                raise RuntimeError("reranker_offline")
            out: dict[str, float] = {}
            for doc_id, _text in docs:
                self.calls.append((query, doc_id))
                out[doc_id] = self.base
            return out

    s06 = _CountingScorer("q06", 0.7)
    sbge = _CountingScorer("bge", 0.6)
    s4 = _CountingScorer("q4", 0.8)
    s8 = _CountingScorer("q8", 0.9)
    cascade = LogitCascadeReranker(
        stage1_scorers=[s06, sbge],
        stage2_scorer=s4,
        stage3_scorer=s8,
        stage2_top_k=3,
        stage3_top_k=2,
    )
    doc_texts = {f"d{i}": f"text {i}" for i in range(5)}
    res = cascade.rerank("hello world", ["d0", "d1", "d2", "d3", "d4", "d0"], doc_texts)
    assert len(res) == 5
    # No duplicate (query, doc_id) calls per scorer even though "d0" appeared twice in pool
    for scorer in (s06, sbge, s4, s8):
        assert len(scorer.calls) == len(set(scorer.calls))
    assert len(s06.calls) == 5
    assert len(s4.calls) == 3
    assert len(s8.calls) == 2

    # Second run reusing cache invokes zero extra calls
    cascade.rerank("hello world", ["d0", "d1", "d2"], doc_texts)
    assert len(s06.calls) == 5

    # Offline reranker MUST fail closed (never fabricate scores)
    broken = LogitCascadeReranker(
        stage1_scorers=[_CountingScorer("bad", 0.0, fail=True)],
    )
    with pytest.raises(RuntimeError, match="reranker_offline"):
        broken.rerank("hello", ["d0"], {"d0": "text"})


def test_cached_p2_and_p35_artifacts_if_present() -> None:
    from context_scout.whole_doc.pool import apply_soft_source_boost
    from context_scout.whole_doc.rerank import logit

    views_path = Path(".cache/context_scout/v3/p2/views_mlx/query_views_500.jsonl")
    router_path = Path(".cache/context_scout/v3/p2/a5/router_a5_500.jsonl")
    selected_path = Path(".cache/context_scout/v3/p3/selected_docs.jsonl")
    if views_path.is_file() and router_path.is_file():
        v_rows = [json.loads(line) for line in views_path.read_text().splitlines() if line.strip()]
        r_rows = [json.loads(line) for line in router_path.read_text().splitlines() if line.strip()]
        assert len(v_rows) == 500
        assert len(r_rows) == 500
        sample_q = str(r_rows[0]["question_id"])
        sample_probs = {sample_q: {str(k): float(v) for k, v in r_rows[0]["probabilities"].items()}}
        boosted = apply_soft_source_boost(
            {sample_q: ["d1", "d2", "d3"]},
            {"d1": "gmail", "d2": "jira", "d3": "slack"},
            sample_probs,
            boost_alpha=0.25,
        )
        assert len(boosted[sample_q]) == 3
    if selected_path.is_file():
        first = json.loads(selected_path.read_text().splitlines()[0])
        c0 = first["candidates"][0]
        vals = [
            c0[k]
            for k in ("score_06b", "score_bge", "score_4b", "score_8b")
            if c0.get(k) is not None
        ]
        if vals and c0.get("logit_score") is not None:
            mean_l = sum(logit(float(v)) for v in vals) / len(vals)
            assert mean_l == pytest.approx(float(c0["logit_score"]), abs=1e-4)


def test_logit_cascade_reranker_lru_cap_16384_and_thread_safety() -> None:
    """LogitCascadeReranker enforces thread-safe OrderedDict LRU cap 16,384."""
    import concurrent.futures
    from collections import OrderedDict

    from context_scout.whole_doc.rerank import LogitCascadeReranker

    class _ConstantScorer:
        model_id = "const-s1"

        def score_pairs(self, query: str, docs: list[tuple[str, str]]) -> dict[str, float]:
            _ = query
            return {did: 0.7 for did, _ in docs}

    reranker = LogitCascadeReranker(stage1_scorers=[_ConstantScorer()], stage1_top_k=250)
    assert isinstance(reranker._cache, OrderedDict)

    # Populate > 16,384 distinct (query, doc_id) keys across batches
    docs = {f"d{i}": f"text {i}" for i in range(250)}
    pool = list(docs.keys())
    for q_idx in range(70):  # 70 * 250 = 17,500 > 16,384
        reranker.rerank(f"query_{q_idx}", pool, docs)

    assert len(reranker._cache) == 16_384

    # Concurrent multi-threaded rerank on the shared cache must not raise or exceed cap
    def _worker(tid: int) -> int:
        res = reranker.rerank(f"concurrent_q_{tid % 10}", pool[:40], docs)
        return len(res)

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as exec_pool:
        counts = list(exec_pool.map(_worker, range(32)))
    assert all(c == 40 for c in counts)
    assert len(reranker._cache) <= 16_384


def test_logit_cascade_reranker_defaults_preserve_tail_after_k_25() -> None:
    """LogitCascadeReranker defaults preserve_tail_after_k == 25."""
    from context_scout.whole_doc.rerank import LogitCascadeReranker

    class _ReverseScorer:
        model_id = "rev-s1"

        def score_pairs(self, query: str, docs: list[tuple[str, str]]) -> dict[str, float]:
            _ = query
            return {did: 0.1 + 0.02 * int(did[1:]) for did, _ in docs}

    reranker = LogitCascadeReranker(stage1_scorers=[_ReverseScorer()], stage1_top_k=50)
    assert reranker._preserve_tail_after_k == 25

    pool = [f"d{i}" for i in range(35)]
    docs = {did: f"body {did}" for did in pool}
    out = reranker.rerank("tail preservation", pool, docs)
    ranked_ids = [c.doc_id for c in out]

    # Top 25 are the highest-scoring docs; tail 26..35 keep upstream RRF order (d0..d9).
    assert ranked_ids[:25] == [f"d{i}" for i in range(34, 9, -1)]
    assert ranked_ids[25:] == [f"d{i}" for i in range(10)]


def test_logit_cascade_reranker_rrf_prior_weight_log_odds_blending() -> None:
    """rrf_prior_weight blends RRF log-odds prior so top-RRF candidates win near-ties."""
    from context_scout.whole_doc.rerank import LogitCascadeReranker

    class _NearTieScorer:
        model_id = "tie-s1"

        def score_pairs(self, query: str, docs: list[tuple[str, str]]) -> dict[str, float]:
            _ = query
            return {did: (0.75 if did == "d9" else 0.74) for did, _ in docs}

    pool = [f"d{i}" for i in range(10)]
    docs = {did: f"doc {did}" for did in pool}

    reranker_no_prior = LogitCascadeReranker(
        stage1_scorers=[_NearTieScorer()],
        rrf_prior_weight=0.0,
    )
    out_no_prior = reranker_no_prior.rerank("no prior", pool, docs)
    assert out_no_prior[0].doc_id == "d9"

    reranker_with_prior = LogitCascadeReranker(
        stage1_scorers=[_NearTieScorer()],
        rrf_prior_weight=0.5,
    )
    out_with_prior = reranker_with_prior.rerank("blended prior", pool, docs)
    assert out_with_prior[0].doc_id == "d0"
