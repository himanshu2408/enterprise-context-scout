"""PR-B unit & live PG17 EXPLAIN tests for Quorum FTS and 4-bit MLX Qwen3-Reranker."""

from __future__ import annotations

import json
import math
import sys
import types
from collections.abc import Sequence
from pathlib import Path
from typing import Any, cast
from unittest.mock import patch
from uuid import uuid4

import numpy as np
import psycopg
import pytest

from context_scout.agents.mlx_process_cache import get_helper_mlx_cache, get_process_mlx_cache
from context_scout.config import ModelGovernancePolicy, ScoutSettings
from context_scout.db.repos.pg_doc_agentic_tools import (
    _build_quorum_anchor_tsquery,
    _build_scope_gin_where,
    _build_title_anchor_tsquery,
    _extract_tsquery_tokens,
)
from context_scout.db.repositories import DocChunkRecord, PostgresRLSRepository
from context_scout.db.session import RLSConnectionManager
from context_scout.retrieval.mlx_qwen_reranker import (
    MLXQwen3CausalRerankerProvider,
    TwoStageCascadeRerankerProvider,
)
from context_scout.retrieval.rerank_utils import QWEN3_ASSISTANT_THINK_SUFFIX
from context_scout.retrieval.reranker import (
    RerankCandidate,
    SentenceTransformersRerankerProvider,
    get_reranker_provider,
)
from context_scout.schemas.contracts import DocumentScope, PrincipalContext, RoleType

REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_principal(
    *, tenant_id: Any, scopes: list[str], user_id: str = "pr_b_u"
) -> PrincipalContext:
    return PrincipalContext(
        tenant_id=tenant_id, user_id=user_id, role=RoleType.ENGINEER, allowed_scopes=scopes
    )


def _make_chunk(
    *,
    tenant_id: Any,
    domain_id: str,
    doc_id: str,
    title: str,
    section_heading: str,
    content: str,
    allowed_scopes: list[str] | None = None,
    embedding: list[float] | None = None,
    source_type: str = "confluence",
) -> DocChunkRecord:
    return DocChunkRecord(
        chunk_id=uuid4(),
        tenant_id=tenant_id,
        domain_id=domain_id,
        doc_id=doc_id,
        doc_title=title,
        source_uri=f"bench://confluence/{doc_id}",
        market_scope=DocumentScope.ENTERPRISE_DOC,
        published_date=None,
        authority_weight=1.0,
        section_heading=section_heading,
        contextual_header=f"[confluence | {title}]",
        verbatim_content=content,
        metadata_json={},
        allowed_scopes=allowed_scopes or ["public_eng"],
        embedding=embedding or [0.0] * 767 + [1.0],
        embedding_space_id="embeddinggemma-2-768",
        source_type=source_type,
        chunk_ordinal=0,
    )


def _install_fake_mlx(
    monkeypatch: pytest.MonkeyPatch, logit_pairs: dict[str, tuple[float, float]]
) -> dict[str, Any]:
    """Installs a Linux-safe fake mlx.core module supporting batched right-padded forward passes."""
    state: dict[str, Any] = {"batch_shapes": [], "last_positions": []}

    class _FakeArray:
        def __init__(self, data: np.ndarray) -> None:
            self.data = np.asarray(data)

        @property
        def shape(self) -> tuple[int, ...]:
            return self.data.shape

        def astype(self, _dtype: Any) -> _FakeArray:
            return self

        def __getitem__(self, key: Any) -> _FakeArray:
            if (
                isinstance(key, tuple)
                and len(key) == 3
                and isinstance(key[0], _FakeArray)
                and isinstance(key[1], _FakeArray)
            ):
                return _FakeArray(self.data[key[0].data, key[1].data, :])
            unwrapped = (
                tuple(k.data if isinstance(k, _FakeArray) else k for k in key)
                if isinstance(key, tuple)
                else key
            )
            return _FakeArray(self.data[unwrapped])

        def __sub__(self, other: _FakeArray) -> _FakeArray:
            return _FakeArray(self.data - other.data)

        def tolist(self) -> Any:
            return self.data.tolist()

    fake_mlx_pkg = types.ModuleType("mlx")
    fake_mx = types.ModuleType("mlx.core")
    fake_mx.int32 = np.int32  # type: ignore[attr-defined]
    fake_mx.float32 = np.float32  # type: ignore[attr-defined]
    fake_mx.array = lambda data, dtype=None: _FakeArray(np.array(data, dtype=dtype))  # type: ignore[attr-defined]
    fake_mx.arange = lambda n, dtype=None: _FakeArray(np.arange(n, dtype=dtype))  # type: ignore[attr-defined]
    fake_mx.stack = lambda arrs, axis=-1: _FakeArray(np.stack([a.data for a in arrs], axis=axis))  # type: ignore[attr-defined]
    fake_mx.logsumexp = lambda arr, axis=-1, keepdims=False: _FakeArray(  # type: ignore[attr-defined]
        np.log(
            np.sum(
                np.exp(arr.data - np.max(arr.data, axis=axis, keepdims=True)),
                axis=axis,
                keepdims=keepdims,
            )
        )
        + np.max(arr.data, axis=axis, keepdims=keepdims)
    )
    fake_mx.exp = lambda arr: _FakeArray(np.exp(arr.data))  # type: ignore[attr-defined]
    fake_mx.eval = lambda *_a: None  # type: ignore[attr-defined]
    fake_mlx_pkg.core = fake_mx  # type: ignore[attr-defined]

    class _FakeTok:
        pad_token_id = 0
        eos_token_id = 0

        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            _ = add_special_tokens
            if text == "no":
                return [10]
            if text == "yes":
                return [11]
            # Encode each char as >=20 so pad=0 never collides.
            return [20 + (ord(ch) % 50) for ch in text]

    class _FakeModel:
        def __call__(self, input_ids: _FakeArray) -> _FakeArray:
            arr = input_ids.data
            state["batch_shapes"].append(arr.shape)
            bsz, seq_len = arr.shape
            logits = np.zeros((bsz, seq_len, 16), dtype=np.float32)
            for row in range(bsz):
                non_pad = np.where(arr[row] != 0)[0]
                last_pos = int(non_pad[-1]) if len(non_pad) else 0
                state["last_positions"].append(last_pos)
                # Map seq length parity or matched tag into deterministic logits.
                key = next((k for k in logit_pairs if len(k) == last_pos), None)
                no_v, yes_v = logit_pairs.get(key or "default", (0.0, 2.0))
                logits[row, last_pos, 10] = no_v
                logits[row, last_pos, 11] = yes_v
                # Corrupt padding positions to prove right-padding does not alter last_pos output.
                if last_pos + 1 < seq_len:
                    logits[row, last_pos + 1 :, 10] = 999.0
                    logits[row, last_pos + 1 :, 11] = -999.0
            return _FakeArray(logits)

    monkeypatch.setitem(sys.modules, "mlx", fake_mlx_pkg)
    monkeypatch.setitem(sys.modules, "mlx.core", fake_mx)
    state["model"] = _FakeModel()
    state["tok"] = _FakeTok()
    return state


def test_pr_b_loc_ceilings_and_governance_allowlist() -> None:
    """PR-B LOC ceilings and ASI04 mlx-community/Qwen3-Reranker-* allowlist checks."""
    assert (
        len(
            (REPO_ROOT / "src/context_scout/retrieval/mlx_qwen_reranker.py")
            .read_text("utf-8")
            .splitlines()
        )
        <= 240
    )
    assert (
        len((REPO_ROOT / "src/context_scout/retrieval/reranker.py").read_text("utf-8").splitlines())
        < 1190
    )
    assert (
        len(
            (REPO_ROOT / "src/context_scout/evals/enterprise_rag_bench/hf_runner.py")
            .read_text("utf-8")
            .splitlines()
        )
        < 1050
    )
    assert (
        len(
            (REPO_ROOT / "src/context_scout/db/repos/pg_doc_agentic_tools.py")
            .read_text("utf-8")
            .splitlines()
        )
        <= 1200
    )

    policy = ModelGovernancePolicy.default()
    assert (
        policy.validate_local_model_id("mlx-community/Qwen3-Reranker-0.6B-4bit")
        == "mlx-community/Qwen3-Reranker-0.6B-4bit"
    )
    assert (
        policy.validate_local_model_id("mlx-community/Qwen3-Reranker-4B-mxfp8")
        == "mlx-community/Qwen3-Reranker-4B-mxfp8"
    )
    with pytest.raises(ValueError):
        policy.validate_local_model_id("eviluser/Qwen3-Reranker-4B-4bit")


def test_pr_b_quorum_and_title_tsquery_builders() -> None:
    """Quorum builder requires >=5 stems, selects 2-3 anchors, and strips Snowball stopwords."""
    assert _build_quorum_anchor_tsquery(["short query text"]) is None
    q = (
        "When Redwood Gateway failover triggers during Q3-2025, which RedisCluster "
        "health check threshold prevents cascading timeouts across worker nodes?"
    )
    tsq = _build_quorum_anchor_tsquery([q])
    assert tsq is not None
    assert " & (" in tsq and " | " in tsq
    for sw in ("when", "which", "during", "the", "this", "that", "for", "with"):
        assert f" {sw} " not in f" {tsq} "
    assert "q3" in tsq and "2025" in tsq

    assert _build_title_anchor_tsquery("the and of") is None
    assert _build_title_anchor_tsquery("Apollo") == "apollo"
    assert _build_title_anchor_tsquery("Apollo Latency") == "apollo & latency"
    t3 = _build_title_anchor_tsquery("Project Apollo Latency Budget")
    assert t3 is not None and " & " in t3

    toks = dict(_extract_tsquery_tokens("Determine whether Redwood Gateway uses RedisCluster API"))
    assert toks["determine"][1] == 0
    assert toks["redwood"][1] == 1
    assert toks["rediscluster"][1] == 1
    assert toks["api"][1] == 1
    q7 = _build_quorum_anchor_tsquery(["alpha bravo charlie delta echo foxtrot golf"])
    assert q7 is not None and q7.split(" & (")[0].count(" & ") == 1
    q7_ids = _build_quorum_anchor_tsquery(["EC-101 PG-17 bravo charlie delta echo foxtrot golf"])
    assert q7_ids is not None and q7_ids.split(" & (")[0].count(" & ") == 2
    t7 = _build_title_anchor_tsquery("alpha bravo charlie delta echo foxtrot golf")
    assert t7 is not None and t7.split(" & (")[0].count(" & ") == 1
    t7_ids = _build_title_anchor_tsquery("EC-101 PG-17 bravo charlie delta echo foxtrot")
    assert t7_ids is not None and t7_ids.split(" & (")[0].count(" & ") == 2

    executed: list[tuple[str, Any]] = []

    class _RecordingCursor:
        def fetchall(self) -> list[Any]:
            return []

    class _RecordingConn:
        def execute(self, sql: str, params: Any = None) -> _RecordingCursor:
            executed.append((sql, params))
            return _RecordingCursor()

    PostgresRLSRepository().fetch_agentic_candidate_pool(
        cast(Any, _RecordingConn()),
        "dom_x",
        [0.1] * 768,
        ["alpha one", "bravo two", "charlie three"],
        source_types=["confluence"],
        title_query="Redwood Gateway Failover",
    )
    pool_sql, pool_params = next((s, p) for s, p in executed if "_fts_mt" in s)
    mt_block = pool_sql.split("_fts_mt AS MATERIALIZED", 1)[1].split("_fts_m1", 1)[0]
    assert "SELECT dc.chunk_id, dc.doc_title, dc.section_heading" in mt_block
    assert "SELECT m.chunk_id, m.doc_title, m.section_heading" in mt_block
    assert "dc.fts_doc," not in mt_block and "m.fts_doc" not in mt_block
    assert "LOWER(btrim(dc.source_type)) = ANY(%s::text[])" in mt_block
    assert "AND NOT dc.is_stale" in mt_block
    assert "OR NOT dc.is_stale" not in pool_sql
    assert "_fts_m1_ids AS MATERIALIZED" in pool_sql
    assert "_fts_mq_ids AS MATERIALIZED" in pool_sql
    assert "v_hnsw AS MATERIALIZED" in pool_sql
    v_hnsw_block = pool_sql.split("v_hnsw AS MATERIALIZED", 1)[1].split("v AS (", 1)[0]
    assert "source_type) =" not in v_hnsw_block and "WHERE" in v_hnsw_block
    assert "published_date" not in v_hnsw_block.split("FROM", 1)[1]
    assert 400 in pool_params and 350 in pool_params and 600 in pool_params

    executed.clear()
    PostgresRLSRepository().fetch_agentic_candidate_pool(
        cast(Any, _RecordingConn()),
        "dom_x",
        [0.1] * 768,
        ["alpha one"],
    )
    unfilt_sql = next(s for s, _ in executed if "_fts_m1" in s)
    assert "v_hnsw AS MATERIALIZED" not in unfilt_sql

    class _ScopeConn:
        def __init__(self, val: str) -> None:
            self.val = val

        def execute(self, _sql: str) -> Any:
            return types.SimpleNamespace(fetchone=lambda: (self.val,))

    s_sql, s_params = _build_scope_gin_where(cast(Any, _ScopeConn("public_eng,team_x")), alias="dc")
    assert s_sql == "AND dc.allowed_scopes && %s::text[]" and s_params == [["public_eng", "team_x"]]
    assert _build_scope_gin_where(
        cast(Any, _ScopeConn("system:connector_ingest,public_eng")), alias="dc"
    ) == ("", [])


def test_pr_b_qwen3_untrained_head_guard_and_auto_routing(monkeypatch: pytest.MonkeyPatch) -> None:
    """CrossEncoder guard blocks Qwen3-Reranker; auto-routing picks MLX on Apple Silicon."""
    monkeypatch.delenv("SCOUT_RERANKER_MODEL_ID", raising=False)
    monkeypatch.delenv("SCOUT_RERANKER_PROVIDER", raising=False)
    monkeypatch.delenv("SCOUT_RERANKER_ENDPOINT_URL", raising=False)
    st_qwen = SentenceTransformersRerankerProvider(model_id="Qwen/Qwen3-Reranker-0.6B")
    with pytest.raises(ValueError, match="untrained classification head"):
        st_qwen._get_model()
    st_mlx = SentenceTransformersRerankerProvider(model_id="mlx-community/Qwen3-Reranker-4B-mxfp8")
    with pytest.raises(ValueError, match="untrained classification head"):
        st_mlx._get_model()

    monkeypatch.setattr(
        "context_scout.retrieval.mlx_qwen_reranker.is_apple_silicon_mlx_available", lambda: True
    )
    routed_mlx = get_reranker_provider(
        ScoutSettings(
            reranker_model_id="mlx-community/Qwen3-Reranker-0.6B-4bit",
            reranker_provider="auto",
            use_live_mlx=True,
        )
    )
    assert isinstance(routed_mlx, MLXQwen3CausalRerankerProvider)

    routed_cascade = get_reranker_provider(
        ScoutSettings(
            reranker_model_id="BAAI/bge-reranker-v2-m3",
            reranker_stage2_model_id="mlx-community/Qwen3-Reranker-0.6B-4bit",
            reranker_provider="auto",
            use_live_mlx=True,
        )
    )
    assert isinstance(routed_cascade, TwoStageCascadeRerankerProvider)


def test_pr_b_mlx_qwen3_batched_logits_truncation_helper_cache_and_lock(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verifies batch_size=8 right-padded pass, P(yes), suffix, and helper cache slot."""
    fake = _install_fake_mlx(monkeypatch, {"default": (-1.0, 2.0)})
    locked: list[str] = []

    class _SpyLock:
        def __init__(self, **_kw: Any) -> None:
            pass

        def __enter__(self) -> _SpyLock:
            locked.append("enter")
            return self

        def __exit__(self, *_a: Any) -> None:
            locked.append("exit")

    monkeypatch.setattr("context_scout.retrieval.rerank_utils.GPUMutualExclusionLock", _SpyLock)
    get_helper_mlx_cache().clear()
    proc_misses_before = int(get_process_mlx_cache().stats()["misses"])
    try:
        provider = MLXQwen3CausalRerankerProvider(
            model_id="mlx-community/Qwen3-Reranker-0.6B-4bit", max_length=160, batch_size=8
        )
        seen_prompts: list[list[int]] = []

        class _CaptureModel:
            def __call__(self, x: Any) -> Any:
                return fake["model"](x)

        orig_encode = provider._encode_pair

        def _cap_encode(tok: Any, q: str, d: str, c: dict[str, list[int]]) -> list[int]:
            seq = orig_encode(tok, q, d, c)
            seen_prompts.append(seq)
            return seq

        monkeypatch.setattr(provider, "_encode_pair", _cap_encode)
        cache_calls: dict[str, Any] = {
            "limit": None,
            "cleared": 0,
            "cache_mem": 5 * 1024 * 1024 * 1024,
        }
        fake_mx = sys.modules["mlx.core"]
        monkeypatch.setattr(
            fake_mx, "set_cache_limit", lambda v: cache_calls.__setitem__("limit", v), raising=False
        )
        monkeypatch.setattr(
            fake_mx, "get_cache_memory", lambda: cache_calls["cache_mem"], raising=False
        )
        monkeypatch.setattr(
            fake_mx,
            "clear_cache",
            lambda: cache_calls.__setitem__("cleared", cache_calls["cleared"] + 1),
            raising=False,
        )
        with patch.object(
            get_helper_mlx_cache(), "get_or_load", return_value=(_CaptureModel(), fake["tok"])
        ) as m_load:
            docs = [("long " * 80) + str(i) for i in range(10)]
            scores = provider.score_pairs("which timeout?", docs)
        m_load.assert_called_once_with("mlx-community/Qwen3-Reranker-0.6B-4bit")
        assert cache_calls["limit"] == 4 * 1024 * 1024 * 1024
        assert cache_calls["cleared"] == 1
        assert int(get_process_mlx_cache().stats()["misses"]) == proc_misses_before
        assert locked == ["enter", "exit"]
        assert fake["batch_shapes"] == [
            (8, 160),
            (2, 160),
        ]
        # Verify 64-token bucketing on short sequences and no clear_cache when <= 4 GiB
        bucket_prov = MLXQwen3CausalRerankerProvider(
            model_id="mlx-community/Qwen3-Reranker-0.6B-4bit",
            max_length=512,
            batch_size=8,
            instruction="ok",
        )
        cache_calls["cache_mem"] = 128 * 1024 * 1024
        with patch.object(
            get_helper_mlx_cache(), "get_or_load", return_value=(_CaptureModel(), fake["tok"])
        ):
            bucket_prov.score_pairs("short?", ["tiny doc a", "tiny doc b"])
        assert cache_calls["cleared"] == 1
        assert fake["batch_shapes"][-1][1] % 64 == 0
        assert 64 <= fake["batch_shapes"][-1][1] < 512
        expected_p = round(math.exp(2.0) / (math.exp(-1.0) + math.exp(2.0)), 6)
        assert len(scores) == 10 and all(s == pytest.approx(expected_p, abs=1e-5) for s in scores)
        suffix_ids = [20 + (ord(ch) % 50) for ch in f"<|im_end|>\n{QWEN3_ASSISTANT_THINK_SUFFIX}"]
        assert all(len(s) <= 160 and s[-len(suffix_ids) :] == suffix_ids for s in seen_prompts)

        # Verify model.model(inp) last-token slice fast path (no full-seq vocab projection)
        projected_shapes: list[tuple[int, ...]] = []

        class _FakeInnerBackbone:
            def __init__(self, *, tie: bool) -> None:
                _ = tie

                class _Embed:
                    def as_linear(self, h: Any) -> Any:
                        projected_shapes.append(h.shape)
                        logits = np.zeros((h.shape[0], 16), dtype=np.float32)
                        logits[:, 10] = -1.0
                        logits[:, 11] = 2.0
                        return h.__class__(logits)

                self.embed_tokens = _Embed()

            def __call__(self, inp: Any) -> Any:
                fake["batch_shapes"].append(inp.shape)
                arr = np.zeros((*inp.shape, 8), dtype=np.float32)
                return inp.__class__(arr)

        class _FastModel:
            def __init__(self, *, tie: bool) -> None:
                self.args = types.SimpleNamespace(tie_word_embeddings=tie)
                self.model = _FakeInnerBackbone(tie=tie)

            def lm_head(self, h: Any) -> Any:
                projected_shapes.append(h.shape)
                logits = np.zeros((h.shape[0], 16), dtype=np.float32)
                logits[:, 10] = -1.0
                logits[:, 11] = 2.0
                return h.__class__(logits)

            def __call__(self, *_a: Any) -> Any:
                raise AssertionError("Full vocab forward must not run when model.model exists")

        for tie_flag in (True, False):
            projected_shapes.clear()
            with patch.object(
                get_helper_mlx_cache(),
                "get_or_load",
                return_value=(_FastModel(tie=tie_flag), fake["tok"]),
            ):
                fast_scores = provider.score_pairs("which timeout?", ["doc a", "doc b"])
            assert projected_shapes == [(2, 8)]
            assert all(s == pytest.approx(expected_p, abs=1e-5) for s in fast_scores)

        # Fail-closed on non-finite logits
        fake["model"] = lambda x: type(x)(np.full((*x.shape, 16), np.nan, dtype=np.float32))
        with (
            patch.object(
                get_helper_mlx_cache(), "get_or_load", return_value=(fake["model"], fake["tok"])
            ),
            pytest.raises(ValueError, match="Non-finite"),
        ):
            provider.score_pairs("q", ["d"])
    finally:
        get_helper_mlx_cache().clear()


def test_pr_b_two_stage_cascade_per_query_grouping_and_blend() -> None:
    """Stage 1 filters 180->36 per query group; 0.65*s2 + 0.35*s1 blend & smooth tail scaling."""
    seen_s2_tuples: list[tuple[str, str]] = []

    class _FakeS1:
        model_id = "BAAI/bge-reranker-v2-m3"
        provider_name = "sentence-transformers"

        def score_pairs(self, query: str, documents: Sequence[str]) -> list[float]:
            return self.score_pair_tuples([(query, d) for d in documents])

        def score_pair_tuples(self, pairs: Sequence[tuple[str, str]]) -> list[float]:
            return [round(0.90 - 0.004 * i, 6) for i, _ in enumerate(pairs)]

        def rerank(self, *_a: Any, **_kw: Any) -> list[Any]:
            return []

    class _FakeS2:
        model_id = "mlx-community/Qwen3-Reranker-0.6B-4bit"
        provider_name = "mlx"

        def score_pairs(self, query: str, documents: Sequence[str]) -> list[float]:
            return self.score_pair_tuples([(query, d) for d in documents])

        def score_pair_tuples(self, pairs: Sequence[tuple[str, str]]) -> list[float]:
            seen_s2_tuples.extend(pairs)
            return [0.10 if "distractor" in d else 0.92 for _, d in pairs]

        def rerank(self, *_a: Any, **_kw: Any) -> list[Any]:
            return []

    cascade = TwoStageCascadeRerankerProvider(
        stage1=_FakeS1(), stage2=_FakeS2(), stage2_top_n=36, stage2_weight=0.65
    )
    cands = [
        RerankCandidate(
            candidate_id=f"c_{i}",
            text=("distractor doc " if i == 0 else "gold doc ") + str(i),
            prior_score=0.5,
        )
        for i in range(180)
    ]
    res = cascade.rerank("query", cands)
    assert len(seen_s2_tuples) == 36
    assert res[0].candidate_id == "c_1"
    # c_1 had s1=0.896, s2=0.92 -> 0.65*0.92 + 0.35*0.896 = 0.9116
    assert res[0].rerank_score == pytest.approx(round(0.65 * 0.92 + 0.35 * 0.896, 6), abs=1e-5)
    # Tail candidates (36..179) remain strictly below the lowest Stage-2 blended score
    top_36_min = min(r.rerank_score for r in res if int(r.candidate_id.split("_")[1]) < 36)
    tail_max = max(r.rerank_score for r in res if int(r.candidate_id.split("_")[1]) >= 36)
    assert tail_max < top_36_min

    # Per-query grouping splits Stage-2 budget across groups: max(6, min(12, 36 // 2)) = 12
    seen_s2_tuples.clear()
    mixed_pairs = [("q1", f"d{i}") for i in range(45)] + [("q2_cond", f"d{i}") for i in range(10)]
    mixed_scores = cascade.score_pair_tuples(mixed_pairs)
    assert len(mixed_scores) == 55
    assert sum(1 for q, _ in seen_s2_tuples if q == "q1") == 12
    assert sum(1 for q, _ in seen_s2_tuples if q == "q2_cond") == 10


@pytest.mark.postgres
def test_pr_b_live_pg17_quorum_fts_title_gin_and_explain_index_usage() -> None:
    """Proves Quorum FTS recovery, FORCE RLS isolation, index scans, and <50ms EXPLAIN on PG17."""
    settings = ScoutSettings()
    mgr = RLSConnectionManager(settings.db_app_url, use_pool=True)
    repo = PostgresRLSRepository()
    tenant_a, tenant_b = uuid4(), uuid4()
    dom = f"prb_live_{tenant_a.hex[:8]}"
    reader_a = _make_principal(tenant_id=tenant_a, scopes=["public_eng"], user_id="prb_a")
    reader_b = _make_principal(tenant_id=tenant_b, scopes=["public_eng"], user_id="prb_b")
    q_vec = [0.0] * 767 + [1.0]
    opp_vec = [1.0] + [0.0] * 767
    # Incompressible vector orthogonal to q_vec so filler rows span ~500 heap pages.
    filler_vec = [((k * 37) % 97) / 100.0 for k in range(767)] + [0.0]

    c_quorum = _make_chunk(
        tenant_id=tenant_a,
        domain_id=dom,
        doc_id="doc_quorum_hit",
        title="Redwood Gateway Failover Architecture",
        section_heading="Cluster Control",
        content=(
            "During Redwood Gateway failover in Q3-2025, RedisCluster heartbeat probes "
            "prevent cascading timeouts across distributed worker nodes."
        ),
        embedding=opp_vec,
    )
    c_secret = _make_chunk(
        tenant_id=tenant_a,
        domain_id=dom,
        doc_id="doc_secret_scope",
        title="Redwood Gateway Failover Secret",
        section_heading="Secret",
        content="Redwood Gateway Q3-2025 RedisCluster secret failover notes.",
        allowed_scopes=["exec_restricted"],
        embedding=q_vec,
    )
    c_other_tenant = _make_chunk(
        tenant_id=tenant_b,
        domain_id=dom,
        doc_id="doc_tenant_b",
        title="Redwood Gateway Failover Tenant B",
        section_heading="Tenant B",
        content="Redwood Gateway Q3-2025 RedisCluster failover tenant B.",
        embedding=q_vec,
    )

    try:
        with psycopg.connect(settings.db_admin_url) as adm:
            for tid, dname in ((tenant_a, dom), (tenant_b, dom)):
                adm.execute(
                    """
                    INSERT INTO domain_packs (
                        tenant_id, domain_id, display_name, lora_adapter_id,
                        primary_truth_source, freshness_half_life_days, config_json
                    )
                    VALUES (%s, %s, %s, %s, 'document', 365, '{}'::jsonb)
                    ON CONFLICT (tenant_id, domain_id) DO NOTHING;
                    """,
                    (tid, dname, dname, f"adapter_{dname}"),
                )
            adm.commit()
        filler_chunks = [
            _make_chunk(
                tenant_id=tenant_a,
                domain_id=dom,
                doc_id=f"doc_filler_{i:04d}",
                title=f"Filler Document {i}",
                section_heading="Appendix",
                content=f"the and of in to {i} " * 30,
                embedding=filler_vec,
                source_type="markdown",
            )
            for i in range(2000)
        ]
        for p, batch in (
            (reader_a, [c_quorum, *filler_chunks]),
            (_make_principal(tenant_id=tenant_a, scopes=["exec_restricted"]), [c_secret]),
            (reader_b, [c_other_tenant]),
        ):
            with mgr.scoped_transaction(p) as conn:
                repo.upsert_doc_chunks_copy_batch(conn, batch)
        with psycopg.connect(settings.db_admin_url, autocommit=True) as adm:
            adm.execute("VACUUM ANALYZE doc_chunks;")

        long_query = (
            "During Redwood Gateway failover in Q3-2025, how do RedisCluster heartbeat probes "
            "stop cascading timeouts across kubernetes worker pods?"
        )
        with mgr.scoped_transaction(reader_a) as conn:
            pool = repo.fetch_agentic_candidate_pool(
                conn,
                dom,
                q_vec,
                [long_query],
                vec_limit=10,
                per_probe_limit=10,
                title_query="Redwood Gateway Failover Plan",
            )
            hit_ids = {rec.doc_id for rec, _c, f_rk in pool if f_rk > 0}
            assert "doc_quorum_hit" in hit_ids
            assert "doc_secret_scope" not in hit_ids
            assert "doc_tenant_b" not in hit_ids

            # Verify EXPLAIN index usage & <50ms execution on _fts_mt + _fts_mq under FORCE RLS.
            tsq_quorum = _build_quorum_anchor_tsquery([long_query])
            tsq_title = _build_title_anchor_tsquery("Redwood Gateway Failover Plan")
            assert tsq_quorum and tsq_title
            conn.execute("SET LOCAL enable_seqscan = off;")
            plan_rows = conn.execute(
                """
                EXPLAIN (ANALYZE, FORMAT JSON)
                WITH _fts_mt AS MATERIALIZED (
                    SELECT dc.chunk_id, dc.doc_title, dc.section_heading,
                           dc.authority_weight
                    FROM doc_chunks dc
                    WHERE dc.domain_id = %s AND NOT dc.is_stale AND NOT dc.is_low_signal
                      AND dc.authority_weight > 0.0 AND dc.fts_doc @@ to_tsquery('english', %s)
                    LIMIT 400
                ),
                _fts_mt_title AS MATERIALIZED (
                    SELECT m.chunk_id FROM _fts_mt m
                    WHERE to_tsvector(
                        'english',
                        COALESCE(m.doc_title, '') || ' ' || COALESCE(m.section_heading, '')
                    ) @@ to_tsquery('english', %s)
                ),
                _fts_mq AS MATERIALIZED (
                    SELECT dc.chunk_id FROM doc_chunks dc
                    WHERE dc.domain_id = %s AND NOT dc.is_stale AND NOT dc.is_low_signal
                      AND dc.authority_weight > 0.0 AND dc.fts_doc @@ to_tsquery('english', %s)
                    LIMIT 350
                )
                SELECT chunk_id FROM _fts_mt_title UNION ALL SELECT chunk_id FROM _fts_mq;
                """,
                (dom, tsq_title, tsq_title, dom, tsq_quorum),
            ).fetchall()
            plan_json_raw = plan_rows[0][0]
            plan_obj: Any = (
                json.loads(plan_json_raw) if isinstance(plan_json_raw, str) else plan_json_raw
            )
            exec_ms = float(cast(list[dict[str, Any]], plan_obj)[0]["Execution Time"])
            plan_text = json.dumps(plan_obj)
            assert exec_ms < 50.0, f"EXPLAIN exceeded 50ms: {exec_ms:.2f}ms"
            assert '"Node Type": "Seq Scan"' not in plan_text

            conn.execute("RESET enable_seqscan;")
            conn.execute("SET LOCAL enable_indexscan = off;")
            gin_rows = conn.execute(
                """
                EXPLAIN (ANALYZE, FORMAT JSON)
                SELECT dc.chunk_id
                FROM doc_chunks dc
                WHERE NOT dc.is_stale
                  AND NOT dc.is_low_signal
                  AND dc.fts_doc @@ to_tsquery('english', %s);
                """,
                (tsq_quorum,),
            ).fetchall()
            gin_raw = gin_rows[0][0]
            gin_obj: Any = json.loads(gin_raw) if isinstance(gin_raw, str) else gin_raw
            gin_ms = float(cast(list[dict[str, Any]], gin_obj)[0]["Execution Time"])
            gin_text = json.dumps(gin_obj)
            assert gin_ms < 50.0, f"GIN EXPLAIN exceeded 50ms: {gin_ms:.2f}ms"
            assert "idx_doc_chunks_fts" in gin_text
            assert '"Node Type": "Seq Scan"' not in gin_text

            # Verify arrayoverlap LEAKPROOF pushes scopes & source_type indexes
            lp_row = conn.execute(
                "SELECT proleakproof FROM pg_proc "
                "WHERE oid = 'pg_catalog.arrayoverlap(anyarray, anyarray)'::regprocedure;"
            ).fetchone()
            assert lp_row and lp_row[0] is True
            scope_rows = conn.execute(
                """
                EXPLAIN (ANALYZE, FORMAT JSON)
                SELECT dc.chunk_id
                FROM doc_chunks dc
                WHERE dc.allowed_scopes && ARRAY['exec_restricted']::text[];
                """
            ).fetchall()
            sc_obj: Any = (
                json.loads(scope_rows[0][0])
                if isinstance(scope_rows[0][0], str)
                else scope_rows[0][0]
            )
            sc_ms = float(cast(list[dict[str, Any]], sc_obj)[0]["Execution Time"])
            sc_text = json.dumps(sc_obj)
            assert sc_ms < 50.0, f"Scopes EXPLAIN exceeded 50ms: {sc_ms:.2f}ms"
            assert "idx_doc_chunks_scopes" in sc_text
            assert '"Node Type": "Seq Scan"' not in sc_text
            assert '"Node Type": "Parallel Seq Scan"' not in sc_text

            src_rows = conn.execute(
                """
                EXPLAIN (ANALYZE, FORMAT JSON)
                SELECT dc.chunk_id
                FROM doc_chunks dc
                WHERE dc.domain_id = %s
                  AND NOT dc.is_stale
                  AND dc.allowed_scopes && ARRAY['public_eng']::text[]
                  AND dc.source_type IS NOT NULL
                  AND btrim(dc.source_type) <> ''
                  AND LOWER(btrim(dc.source_type)) = ANY(ARRAY['confluence']::text[]);
                """,
                (dom,),
            ).fetchall()
            ss_raw = src_rows[0][0]
            ss_obj: Any = json.loads(ss_raw) if isinstance(ss_raw, str) else ss_raw
            ss_ms = float(cast(list[dict[str, Any]], ss_obj)[0]["Execution Time"])
            ss_text = json.dumps(ss_obj)
            assert ss_ms < 50.0, f"SourceType EXPLAIN exceeded 50ms: {ss_ms:.2f}ms"
            assert "idx_doc_chunks_source_type" in ss_text
            assert '"Node Type": "Seq Scan"' not in ss_text
            assert '"Node Type": "Parallel Seq Scan"' not in ss_text

            # Verify 2-stage v_hnsw keeps idx_doc_chunks_halfvec_768 under metadata filter
            conn.execute("RESET enable_indexscan;")
            conn.execute("SET LOCAL enable_sort = off;")
            v_hnsw_rows = conn.execute(
                """
                EXPLAIN (ANALYZE, FORMAT JSON)
                WITH v_hnsw AS MATERIALIZED (
                    SELECT chunk_id, source_type, published_date
                    FROM doc_chunks
                    WHERE domain_id = %s
                      AND NOT is_stale
                      AND NOT is_low_signal
                      AND authority_weight > 0.0
                      AND vector_dims(embedding_halfvec) = 768
                    ORDER BY embedding_halfvec::halfvec(768) <=> %s::halfvec(768) ASC
                    LIMIT 5
                ),
                v AS (
                    SELECT chunk_id
                    FROM v_hnsw
                    WHERE TRUE
                      AND source_type IS NOT NULL
                      AND btrim(source_type) <> ''
                      AND LOWER(btrim(source_type)) = ANY(ARRAY['confluence']::text[])
                    LIMIT 5
                )
                SELECT chunk_id FROM v;
                """,
                (dom, "[" + ",".join(f"{float(v):.6f}" for v in q_vec) + "]"),
            ).fetchall()
            vh_raw = v_hnsw_rows[0][0]
            vh_obj: Any = json.loads(vh_raw) if isinstance(vh_raw, str) else vh_raw
            vh_ms = float(cast(list[dict[str, Any]], vh_obj)[0]["Execution Time"])
            vh_text = json.dumps(vh_obj)
            assert vh_ms < 1000.0, f"v_hnsw EXPLAIN exceeded 1000ms: {vh_ms:.2f}ms"
            assert "idx_doc_chunks_halfvec_768" in vh_text
            assert "idx_doc_chunks_source_type" not in vh_text
            assert '"Node Type": "Seq Scan"' not in vh_text

            # Verify 0-row source_type guard & metadata search under FORCE RLS
            assert (
                repo.fetch_agentic_candidate_pool(
                    conn, dom, q_vec, [long_query], source_types=["nonexistent_source_xyz"]
                )
                == []
            )
            meta_hits = repo.list_docs_by_metadata(
                conn,
                dom,
                source_types=["confluence"],
                query_tokens=["Redwood", "Gateway", "RedisCluster", "failover", "timeouts"],
            )
            meta_ids = {r.doc_id for r in meta_hits}
            assert "doc_quorum_hit" in meta_ids
            assert "doc_secret_scope" not in meta_ids
            assert "doc_tenant_b" not in meta_ids
    finally:
        mgr.close()
        with psycopg.connect(settings.db_admin_url) as adm:
            adm.execute("DELETE FROM doc_chunks WHERE domain_id = %s;", (dom,))
            adm.execute("DELETE FROM domain_packs WHERE domain_id = %s;", (dom,))
            adm.commit()
