"""Regression tests for PR-2 (ECS-279, ECS-280, ECS-281, ECS-289)."""

from __future__ import annotations

import contextlib
import threading
import time
from datetime import date
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock
from uuid import UUID, uuid4

import psycopg
import pytest

from context_scout.agents.preflight_gate import BoundGraphRepository, PreFlightValidator
from context_scout.agents.workflow_pkg.agentic_doc_retriever import AgenticDocRetriever
from context_scout.agents.workflow_pkg.agentic_doc_tools import (
    build_syntactic_query_probes,
    clear_domain_source_types_cache,
    detect_multi_doc_cues,
    resolve_domain_source_types,
)
from context_scout.agents.workflow_pkg.doc_brief_synthesizer import DocBriefSynthesizerMixin
from context_scout.ast_engine.dependency_expander import ASTDependencyExpander
from context_scout.config import ScoutSettings
from context_scout.db.repositories import (
    ASTEdgeRecord,
    ASTSymbolRecord,
    CodeFileRecord,
    DocChunkRecord,
    InMemoryRLSRepository,
    PostgresRLSRepository,
)
from context_scout.db.session import RLSConnectionManager
from context_scout.retrieval.embedder import resolve_torch_device
from context_scout.retrieval.rerank_utils import (
    QWEN3_ASSISTANT_THINK_SUFFIX,
    GPUMutualExclusionLock,
    format_reranker_pair,
    gpu_lock_for_device,
    resolve_reranker_max_length,
)
from context_scout.retrieval.reranker import SentenceTransformersRerankerProvider
from context_scout.schemas.contracts import (
    ModificationIntent,
    PrincipalContext,
    RoleType,
    VerbatimCodeSlice,
)
from context_scout.tuning.train_mlx_lora import (
    GPUContentionError as TuningGPUContentionError,
)
from context_scout.tuning.train_mlx_lora import (
    GPUMutualExclusionLock as TuningGPUMutualExclusionLock,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_principal(
    *,
    tenant_id: UUID | None = None,
    scopes: list[str] | None = None,
    user_id: str = "pr2_user",
) -> PrincipalContext:
    return PrincipalContext(
        user_id=user_id,
        role=RoleType.ENGINEER,
        allowed_scopes=scopes or ["public_eng"],
        tenant_id=tenant_id or uuid4(),
    )


def _make_chunk(
    *,
    tenant_id: UUID,
    domain_id: str,
    doc_id: str,
    chunk_ordinal: int = 0,
    content: str = "chunk body",
    title: str = "Doc Title",
    section_heading: str = "Overview",
    source_type: str = "confluence",
    scopes: list[str] | None = None,
    embedding: list[float] | None = None,
) -> DocChunkRecord:
    return DocChunkRecord(
        chunk_id=uuid4(),
        tenant_id=tenant_id,
        domain_id=domain_id,
        doc_id=doc_id,
        doc_title=title,
        source_uri=f"{source_type}://{doc_id}",
        market_scope=None,
        published_date=date(2025, 6, 1),
        authority_weight=1.0,
        section_heading=section_heading,
        contextual_header=f"[{source_type} | {title}]",
        verbatim_content=content,
        metadata_json={},
        allowed_scopes=scopes or ["public_eng"],
        embedding=embedding if embedding is not None else [0.1] * 128,
        source_type=source_type,
        chunk_ordinal=chunk_ordinal,
    )


def test_pr2_loc_ceilings_and_rerank_utils_bounds() -> None:
    """PR-2 LOC guard: rerank_utils.py <= 140 LOC and all owned src/ files <= 1200 LOC."""
    rerank_utils = REPO_ROOT / "src/context_scout/retrieval/rerank_utils.py"
    assert len(rerank_utils.read_text(encoding="utf-8").splitlines()) <= 140

    owned = [
        "src/context_scout/retrieval/reranker.py",
        "src/context_scout/retrieval/embedder.py",
        "src/context_scout/agents/workflow_pkg/agentic_doc_tools.py",
        "src/context_scout/agents/workflow_pkg/agentic_doc_retriever.py",
        "src/context_scout/agents/workflow_pkg/doc_brief_synthesizer.py",
        "src/context_scout/db/repos/pg_doc_agentic_tools.py",
        "src/context_scout/agents/preflight_pkg/bound_graph_pg.py",
        "src/context_scout/agents/preflight_pkg/checks_syntax_and_closure.py",
        "src/context_scout/ast_engine/dependency_expander.py",
        "src/context_scout/mcp_servers/common.py",
    ]
    for rel in owned:
        loc = len((REPO_ROOT / rel).read_text(encoding="utf-8").splitlines())
        assert loc <= 1200, f"{rel} exceeded 1200 LOC ({loc})"
    hf_loc = len(
        (REPO_ROOT / "src/context_scout/evals/enterprise_rag_bench/hf_runner.py")
        .read_text(encoding="utf-8")
        .splitlines()
    )
    assert hf_loc < 1050


def test_ecs_279_gpu_lock_serialization_max_len_qwen3_and_mps_device(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """ECS-279: GPU lock re-exports, CPU skip vs MPS lock, max_len=512, Qwen3 suffix, MPS probe."""
    assert TuningGPUMutualExclusionLock is GPUMutualExclusionLock
    assert issubclass(TuningGPUContentionError, RuntimeError)

    lock_path = tmp_path / "gpu_pr2.lock"
    order: list[str] = []

    def _worker(name: str, hold_s: float) -> None:
        with GPUMutualExclusionLock(lock_path=lock_path, timeout_seconds=5.0, poll_interval=0.01):
            order.append(f"{name}:enter")
            time.sleep(hold_s)
            order.append(f"{name}:exit")

    t1 = threading.Thread(target=_worker, args=("t1", 0.08))
    t2 = threading.Thread(target=_worker, args=("t2", 0.01))
    t1.start()
    time.sleep(0.02)
    t2.start()
    t1.join()
    t2.join()
    assert order in (
        ["t1:enter", "t1:exit", "t2:enter", "t2:exit"],
        ["t2:enter", "t2:exit", "t1:enter", "t1:exit"],
    )

    locked_calls: list[str] = []

    class _SpyLock:
        def __init__(self, **_kw: Any) -> None:
            pass

        def __enter__(self) -> _SpyLock:
            locked_calls.append("enter")
            return self

        def __exit__(self, *_args: Any) -> None:
            locked_calls.append("exit")

    monkeypatch.setattr("context_scout.retrieval.rerank_utils.GPUMutualExclusionLock", _SpyLock)
    with gpu_lock_for_device("cpu"):
        pass
    assert locked_calls == []
    with gpu_lock_for_device("mps"):
        pass
    assert locked_calls == ["enter", "exit"]

    monkeypatch.delenv("SCOUT_RERANKER_MAX_LENGTH", raising=False)
    assert resolve_reranker_max_length(8192) == 512
    assert resolve_reranker_max_length(8192, 256) == 256
    monkeypatch.setenv("SCOUT_RERANKER_MAX_LENGTH", "768")
    assert resolve_reranker_max_length(8192) == 768

    q_qwen, d_qwen = format_reranker_pair(
        "latency sla", "doc body", is_qwen3=True, instruction="inst"
    )
    assert "<Instruct>: inst" in q_qwen and "<Query>: latency sla" in q_qwen
    assert d_qwen.endswith(QWEN3_ASSISTANT_THINK_SUFFIX)
    assert format_reranker_pair("latency sla", "doc body", is_qwen3=False) == (
        "latency sla",
        "doc body",
    )

    provider = SentenceTransformersRerankerProvider(model_id="Qwen/Qwen3-Reranker-0.6B")
    seen_pairs: list[tuple[str, str]] = []
    fake_model = MagicMock()
    fake_model.device = "cpu"

    def _fake_predict(pairs: list[tuple[str, str]], **_kw: Any) -> list[float]:
        seen_pairs.extend(pairs)
        return [1.2 for _ in pairs]

    fake_model.predict.side_effect = _fake_predict
    provider._get_model = lambda: fake_model  # type: ignore[method-assign]
    scores = provider.score_pairs("which ticket?", ["ENG-42 rollout"])
    assert len(scores) == 1 and scores[0] > 0.7
    assert seen_pairs[0][1].endswith(QWEN3_ASSISTANT_THINK_SUFFIX)

    # Multi-batch score_pairs releases GPU lock between 16-item MPS chunks to prevent starvation.
    locked_calls.clear()
    fake_model.device = "mps"
    scores_40 = provider.score_pairs("which ticket?", [f"doc {i}" for i in range(40)])
    assert len(scores_40) == 40
    assert locked_calls == ["enter", "exit", "enter", "exit", "enter", "exit"]

    # Even with CONTEXT_SCOUT_USE_LIVE_MLX=1, MPS is allowed because GPU lock guards it.
    monkeypatch.delenv("SCOUT_EMBEDDING_DEVICE", raising=False)
    monkeypatch.setenv("CONTEXT_SCOUT_USE_LIVE_MLX", "1")
    assert resolve_torch_device() in {"mps", "cuda", "cpu"}


def test_ecs_280_nollm_multi_doc_cues_source_discovery_pinning_and_batch_embed() -> None:
    """ECS-280: deterministic multi_doc_mode, nollm source cues, pinning, and batched embeds."""
    clear_domain_source_types_cache()
    assert detect_multi_doc_cues("List all incidents across multiple teams") is True
    assert detect_multi_doc_cues("Compare Redwood Gateway and Control Plane") is True
    assert detect_multi_doc_cues("What is the default timeout for HealthCheck?") is False

    plan = build_syntactic_query_probes("Compare all incidents in Slack for ENG-4091")
    assert plan.multi_doc_enumeration is True

    tid = uuid4()
    principal = _make_principal(tenant_id=tid, scopes=["public_eng"])
    rows: list[tuple[DocChunkRecord, float, int]] = []
    for idx in range(130):
        ch = _make_chunk(
            tenant_id=tid,
            domain_id="dom_pin",
            doc_id=f"wiki_{idx:03d}",
            content=f"General architectural wiki note {idx}",
            source_type="confluence",
        )
        rows.append((ch, 0.92 - idx * 0.001, idx + 1))

    # Exact-ID needle sits outside top-96 RRF (rank ~195) and must be pinned pre-rerank.
    needle = _make_chunk(
        tenant_id=tid,
        domain_id="dom_pin",
        doc_id="slack_needle",
        content="Hotfix status for ENG-4091 is verified in staging.",
        source_type="slack",
    )
    rows.append((needle, 0.35, 195))

    seen_rerank_ids: list[str] = []
    seen_pool_kwargs: list[dict[str, Any]] = []

    class _PinSpyRepo:
        def list_distinct_doc_source_types(self, principal: PrincipalContext, _d: str) -> list[str]:
            _ = principal
            return ["confluence", "slack"]

        def fetch_agentic_candidate_pool(
            self,
            _p: PrincipalContext,
            _d: str,
            _v: list[float],
            _probes: list[str],
            *,
            vec_limit: int = 300,
            per_probe_limit: int = 50,
            source_types: list[str] | None = None,
            published_after: date | None = None,
            published_before: date | None = None,
            title_query: str | None = None,
            title_boost_query: str | None = None,
        ) -> list[tuple[DocChunkRecord, float, int]]:
            seen_pool_kwargs.append(
                {
                    "vec_limit": vec_limit,
                    "per_probe_limit": per_probe_limit,
                    "source_types": source_types,
                    "published_after": published_after,
                    "published_before": published_before,
                    "title_query": title_query,
                    "title_boost_query": title_boost_query,
                }
            )
            return rows

    class _PinReranker:
        def rerank(self, _query: str, cands: list[Any]) -> list[Any]:
            seen_rerank_ids.extend(c.candidate_id for c in cands)
            return [
                SimpleNamespace(
                    candidate_id=c.candidate_id,
                    rerank_score=0.99 if c.candidate_id == str(needle.chunk_id) else 0.1,
                )
                for c in cands
            ]

    batch_calls: list[list[str]] = []

    def _embed_single(txt: str) -> list[float]:
        return [0.2] * 128

    def _embed_batch(txts: list[str]) -> list[list[float]]:
        batch_calls.append(list(txts))
        return [[0.2] * 128 for _ in txts]

    ret = AgenticDocRetriever(
        repo=_PinSpyRepo(),
        reranker=_PinReranker(),
        embed_fn=_embed_single,
        embed_batch_fn=_embed_batch,
        max_hops=1,
        rerank_pool_cap=96,
    )
    res = ret.retrieve(
        principal=principal,
        domain_id="dom_pin",
        query="List all Slack threads mentioning ENG-4091",
        top_docs=5,
    )
    assert res.multi_doc_mode is True
    assert len(seen_rerank_ids) <= 96
    assert str(needle.chunk_id) in seen_rerank_ids
    assert res.ranked_doc_ids[0] == "slack_needle"
    # nollm mode must discover source_types and emit additive filtered + title_boost_query probes.
    assert any(kw.get("source_types") == ["slack"] for kw in seen_pool_kwargs)
    assert any(kw.get("title_boost_query") for kw in seen_pool_kwargs)

    # _safe_embed_many batches [full_query, semantic_probe] in 1 call.
    emb_cache: dict[str, list[float]] = {}
    ret._safe_embed_many(["query one", "semantic paraphrase"], emb_cache)
    assert batch_calls == [["query one", "semantic paraphrase"]]

    # TTL + LRU cache distinguishes scopes & can be cleared.
    p_other_scope = _make_principal(tenant_id=tid, scopes=["secret_exec"])
    assert resolve_domain_source_types(_PinSpyRepo(), p_other_scope, "dom_pin") == (
        "confluence",
        "slack",
    )
    clear_domain_source_types_cache()


def test_ecs_281_window_merging_in_memory_and_synthesizer_skip_hydration() -> None:
    """ECS-281: merged section-bounded windows + synthesizer skips redundant _hydrate_windows."""
    tid = uuid4()
    principal = _make_principal(tenant_id=tid, scopes=["public_eng"])
    repo = InMemoryRLSRepository()
    chunks = [
        _make_chunk(
            tenant_id=tid,
            domain_id="dom_win",
            doc_id="doc_sections",
            chunk_ordinal=0,
            section_heading="Intro",
            content="Intro chunk 0",
        ),
        _make_chunk(
            tenant_id=tid,
            domain_id="dom_win",
            doc_id="doc_sections",
            chunk_ordinal=1,
            section_heading="Rollout",
            content="Rollout chunk 1",
        ),
        _make_chunk(
            tenant_id=tid,
            domain_id="dom_win",
            doc_id="doc_sections",
            chunk_ordinal=2,
            section_heading="Rollout",
            content="Rollout chunk 2",
        ),
        _make_chunk(
            tenant_id=tid,
            domain_id="dom_win",
            doc_id="doc_sections",
            chunk_ordinal=3,
            section_heading="Rollout",
            content="Rollout chunk 3",
        ),
        _make_chunk(
            tenant_id=tid,
            domain_id="dom_win",
            doc_id="doc_sections",
            chunk_ordinal=4,
            section_heading="Appendix",
            content="Appendix chunk 4",
        ),
    ]
    for ch in chunks:
        repo.insert_doc_chunk(principal, ch)

    win = repo.fetch_doc_chunk_windows(
        principal,
        "dom_win",
        [("doc_sections", 1), ("doc_sections", 2)],
        window_radius=1,
        max_chunks_per_doc=3,
    )
    assert [c.chunk_ordinal for c in win] == [1, 2, 3]
    assert all(c.section_heading == "Rollout" for c in win)

    # Online synthesizer passes skip_window_hydration=True when fetch_full_documents_by_ids exists.
    import context_scout.agents.workflow_pkg.agentic_doc_retriever as ag_mod

    ret_calls: list[dict[str, Any]] = []

    class _DummyClient(DocBriefSynthesizerMixin):
        def __init__(self) -> None:
            self.model_id = "google/gemma-4-26B-A4B-it"
            self.offline_mode = False
            self.use_live_mlx = True
            self.require_live_llm = False
            self.llm_backend = None
            self.gpu_quota_manager = None
            self.endpoint_url = "http://127.0.0.1:1"
            self.timeout_seconds = 5.0
            self.max_kv_size = 8192
            self.completion_fixture = None
            self.adapter_router = MagicMock()
            self.simulate_gpu_overload = False
            self._active_domain_id = None
            self._last_chunks_fed = 0
            self._last_retrieved_chunks = []
            self._last_doc_scores = {}
            self._gpu_degraded_reason = None

        def is_online(self) -> bool:
            return True

        def _call_in_process_mlx(self, *_a: Any, **_kw: Any) -> str:
            return "{}"

    class _FakeAgRetriever:
        def __init__(self, **_kw: Any) -> None:
            pass

        def retrieve(self, **kwargs: Any) -> Any:
            ret_calls.append(dict(kwargs))
            return SimpleNamespace(
                chunks=[chunks[1]],
                ranked_doc_ids=["doc_sections"],
                doc_scores={"doc_sections": 0.9},
                multi_doc_mode=False,
            )

    class _FakeRepo:
        def search_doc_chunks_hybrid_rrf(self, *_a: Any, **_kw: Any) -> list[Any]:
            return []

        def search_doc_chunks_lexical_exact(self, *_a: Any, **_kw: Any) -> list[Any]:
            return []

        def fetch_full_documents_by_ids(self, *_a: Any, **_kw: Any) -> dict[str, list[Any]]:
            return {"doc_sections": chunks[1:4]}

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(ag_mod, "AgenticDocRetriever", _FakeAgRetriever)
        client = _DummyClient()
        with contextlib.suppress(Exception):
            client.generate_domain_knowledge_brief(
                user_prompt="Summarize Rollout",
                domain_id="dom_win",
                repo=_FakeRepo(),
                principal=principal,
                embed_fn=lambda _q: [0.1] * 128,
            )

    assert ret_calls and ret_calls[0].get("skip_window_hydration") is True


def test_ecs_289_targeted_ast_edges_avoids_full_domain_scan() -> None:
    """ECS-289: Check-1 & ASTDependencyExpander query targeted symbol edges, never full scan."""
    tid = uuid4()
    principal = _make_principal(tenant_id=tid, scopes=["public_eng"])
    file_id = uuid4()
    sym_a = uuid4()
    sym_b = uuid4()
    code_file = CodeFileRecord(
        file_id=file_id,
        domain_id="dom_ast",
        repo_name="svc",
        file_path="svc/app.py",
        git_commit_sha="a" * 40,
        git_blob_sha="b" * 40,
        language="python",
        allowed_scopes=["public_eng"],
        raw_content="class Helper:\n    pass\n\ndef run(h: Helper) -> None:\n    pass\n",
        line_count=5,
        tenant_id=tid,
    )
    sym_rec_a = ASTSymbolRecord(
        symbol_id=sym_a,
        file_id=file_id,
        domain_id="dom_ast",
        qualified_name="svc.app.run",
        symbol_kind="function",
        start_line=4,
        end_line=5,
        signature_skeleton="def run(h: Helper) -> None:",
        contextual_summary="run",
        allowed_scopes=["public_eng"],
        embedding=[],
        tenant_id=tid,
    )
    sym_rec_b = ASTSymbolRecord(
        symbol_id=sym_b,
        file_id=file_id,
        domain_id="dom_ast",
        qualified_name="svc.app.Helper",
        symbol_kind="class",
        start_line=1,
        end_line=2,
        signature_skeleton="class Helper:",
        contextual_summary="Helper",
        allowed_scopes=["public_eng"],
        embedding=[],
        tenant_id=tid,
    )
    edge_ab = ASTEdgeRecord(
        edge_id=uuid4(),
        domain_id="dom_ast",
        source_symbol_id=sym_a,
        target_qualified_name="svc.app.Helper",
        target_symbol_id=sym_b,
        edge_kind="USES_TYPE",
        allowed_scopes=["public_eng"],
        tenant_id=tid,
    )

    class _SpyBoundRepo:
        def __init__(self) -> None:
            self.targeted_calls: list[list[UUID]] = []

        def list_visible_ast_symbols(self, *_a: Any) -> list[ASTSymbolRecord]:
            return [sym_rec_a, sym_rec_b]

        def list_visible_code_files(self, *_a: Any) -> list[CodeFileRecord]:
            return [code_file]

        def list_visible_ast_edges(self, *_a: Any) -> list[ASTEdgeRecord]:
            raise AssertionError(
                "ECS-289 regression: full list_visible_ast_edges must not be called"
            )

        def list_visible_ast_edges_for_symbols(
            self,
            _p: PrincipalContext,
            _d: str,
            source_symbol_ids: list[UUID],
            *,
            edge_kinds: tuple[str, ...] | None = None,
            include_target_matches: bool = False,
        ) -> list[ASTEdgeRecord]:
            _ = (edge_kinds, include_target_matches)
            self.targeted_calls.append(list(source_symbol_ids))
            return [edge_ab] if sym_a in source_symbol_ids else []

    spy = _SpyBoundRepo()
    validator = PreFlightValidator()
    slices = [
        VerbatimCodeSlice(
            repo_name="svc",
            file_path="svc/app.py",
            qualified_symbol="svc.app.run",
            start_line=4,
            end_line=5,
            verbatim_code_with_lines="4: def run(h: Helper) -> None:\n5:     pass",
            modification_intent=ModificationIntent.MODIFY_TARGET,
            selection_reason="target",
            git_commit_sha="a" * 40,
            git_blob_sha="b" * 40,
        ),
        VerbatimCodeSlice(
            repo_name="svc",
            file_path="svc/app.py",
            qualified_symbol="svc.app.Helper",
            start_line=1,
            end_line=2,
            verbatim_code_with_lines="1: class Helper:\n2:     pass",
            modification_intent=ModificationIntent.IMPORTED_TYPE,
            selection_reason="dep",
            git_commit_sha="a" * 40,
            git_blob_sha="b" * 40,
        ),
    ]
    unresolved, _ = validator.check_symbol_resolution(
        slices,
        spy,  # type: ignore[arg-type]
        principal,
        "dom_ast",
    )
    assert unresolved == []
    assert [sym_a] in spy.targeted_calls

    exp = ASTDependencyExpander()
    exp.expand_1hop(sym_rec_a, spy, principal, "dom_ast")  # type: ignore[arg-type]
    assert len(spy.targeted_calls) >= 2


@pytest.mark.postgres
def test_pr2_live_pg17_phrase_fts_distinct_sources_windows_and_targeted_edges() -> None:
    """Live PG17 FORCE RLS test for phrase FTS, unbiased source_types, windows, & AST edges."""
    settings = ScoutSettings()
    mgr = RLSConnectionManager(settings.db_app_url, use_pool=True)
    repo = PostgresRLSRepository()
    tenant_a = uuid4()
    tenant_b = uuid4()
    domain_id = f"pr2_live_{tenant_a.hex[:8]}"
    reader_a = _make_principal(tenant_id=tenant_a, scopes=["public_eng"], user_id="pr2_a")
    reader_b = _make_principal(tenant_id=tenant_b, scopes=["public_eng"], user_id="pr2_b")
    q_vec = [0.0] * 768
    q_vec[0] = 1.0

    # Verify phraseto_tsquery distinguishes exact "alpha beacon" vs reversed "beacon ... alpha".
    c_exact = _make_chunk(
        tenant_id=tenant_a,
        domain_id=domain_id,
        doc_id="doc_phrase_exact",
        title="Alpha Beacon Runbook",
        section_heading="Runbook",
        content="The alpha beacon threshold triggers automatic failover.",
        source_type="confluence",
        embedding=q_vec,
    )
    c_wrong_order = _make_chunk(
        tenant_id=tenant_a,
        domain_id=domain_id,
        doc_id="doc_phrase_wrong_order",
        title="Unrelated Notes",
        section_heading="Notes",
        content="The beacon signaled after alpha completed.",
        source_type="slack",
        embedding=[0.0, 1.0] + [0.0] * 766,
    )
    c_sec_0 = _make_chunk(
        tenant_id=tenant_a,
        domain_id=domain_id,
        doc_id="doc_win_pg",
        chunk_ordinal=0,
        section_heading="Intro",
        content="Intro text",
        source_type="linear",
        embedding=[0.0, 0.0, 1.0] + [0.0] * 765,
    )
    c_sec_1 = _make_chunk(
        tenant_id=tenant_a,
        domain_id=domain_id,
        doc_id="doc_win_pg",
        chunk_ordinal=1,
        section_heading="Failover",
        content="Failover step 1",
        source_type="linear",
        embedding=[0.0, 0.0, 1.0] + [0.0] * 765,
    )
    c_sec_2 = _make_chunk(
        tenant_id=tenant_a,
        domain_id=domain_id,
        doc_id="doc_win_pg",
        chunk_ordinal=2,
        section_heading="Failover",
        content="Failover step 2",
        source_type="linear",
        embedding=[0.0, 0.0, 1.0] + [0.0] * 765,
    )
    c_sec_3 = _make_chunk(
        tenant_id=tenant_a,
        domain_id=domain_id,
        doc_id="doc_win_pg",
        chunk_ordinal=3,
        section_heading="Outro",
        content="Outro text",
        source_type="linear",
        embedding=[0.0, 0.0, 1.0] + [0.0] * 765,
    )

    file_id = uuid4()
    sym_src = uuid4()
    sym_tgt = uuid4()
    edge_id = uuid4()

    try:
        with psycopg.connect(settings.db_admin_url) as adm:
            for tid in (tenant_a, tenant_b):
                adm.execute(
                    """
                    INSERT INTO domain_packs (
                        tenant_id, domain_id, display_name, lora_adapter_id,
                        primary_truth_source, freshness_half_life_days, config_json
                    )
                    VALUES (%s, %s, %s, %s, 'document', 365, '{}'::jsonb)
                    ON CONFLICT (tenant_id, domain_id) DO NOTHING;
                    """,
                    (tid, domain_id, f"PR2 {domain_id}", f"adapter_{domain_id}"),
                )
            adm.commit()

        with mgr.scoped_transaction(reader_a) as conn:
            repo.upsert_doc_chunks_copy_batch(
                conn, [c_exact, c_wrong_order, c_sec_0, c_sec_1, c_sec_2, c_sec_3]
            )
            repo.insert_code_file(
                conn,
                CodeFileRecord(
                    file_id=file_id,
                    domain_id=domain_id,
                    repo_name="pr2_repo",
                    file_path="pr2_repo/mod.py",
                    git_commit_sha="1" * 40,
                    git_blob_sha="2" * 40,
                    language="python",
                    allowed_scopes=["public_eng"],
                    raw_content="def a(): pass\ndef b(): pass\n",
                    line_count=2,
                    tenant_id=tenant_a,
                ),
            )
            for sid, qname in ((sym_src, "pr2_repo.mod.a"), (sym_tgt, "pr2_repo.mod.b")):
                repo.insert_ast_symbol(
                    conn,
                    ASTSymbolRecord(
                        symbol_id=sid,
                        file_id=file_id,
                        domain_id=domain_id,
                        qualified_name=qname,
                        symbol_kind="function",
                        start_line=1,
                        end_line=1,
                        signature_skeleton=f"def {qname.rsplit('.', 1)[-1]}():",
                        contextual_summary=qname,
                        allowed_scopes=["public_eng"],
                        embedding=q_vec,
                        tenant_id=tenant_a,
                    ),
                )
            repo.insert_ast_edge(
                conn,
                ASTEdgeRecord(
                    edge_id=edge_id,
                    domain_id=domain_id,
                    source_symbol_id=sym_src,
                    target_qualified_name="pr2_repo.mod.b",
                    target_symbol_id=sym_tgt,
                    edge_kind="USES_TYPE",
                    allowed_scopes=["public_eng"],
                    tenant_id=tenant_a,
                ),
            )

        with mgr.scoped_transaction(reader_a) as conn:
            assert repo.list_distinct_doc_source_types(conn, domain_id) == [
                "confluence",
                "linear",
                "slack",
            ]
            pool = repo.fetch_agentic_candidate_pool(
                conn,
                domain_id,
                [0.0] * 767 + [1.0],
                ['"alpha beacon"'],
                vec_limit=10,
                per_probe_limit=10,
                title_boost_query="Alpha Beacon",
            )
            fts_matched_ids = {rec.doc_id for rec, _cos, f_rk in pool if f_rk > 0}
            assert "doc_phrase_exact" in fts_matched_ids
            assert "doc_phrase_wrong_order" not in fts_matched_ids

            win = repo.fetch_doc_chunk_windows(
                conn,
                domain_id,
                [("doc_win_pg", 1)],
                window_radius=1,
                max_chunks_per_doc=2,
            )
            assert [c.chunk_ordinal for c in win] == [1, 2]

        bound = BoundGraphRepository(repo=SimpleNamespace(connection_manager=mgr))
        edges_a = bound.list_visible_ast_edges_for_symbols(
            reader_a, domain_id, [sym_src], edge_kinds=("USES_TYPE",)
        )
        assert [e.edge_id for e in edges_a] == [edge_id]
        assert (
            bound.list_visible_ast_edges_for_symbols(
                reader_b, domain_id, [sym_src], edge_kinds=("USES_TYPE",)
            )
            == []
        )
    finally:
        mgr.close()
        with psycopg.connect(settings.db_admin_url) as adm:
            adm.execute("DELETE FROM ast_edges WHERE domain_id = %s;", (domain_id,))
            adm.execute("DELETE FROM ast_symbols WHERE domain_id = %s;", (domain_id,))
            adm.execute("DELETE FROM code_files WHERE domain_id = %s;", (domain_id,))
            adm.execute("DELETE FROM doc_chunks WHERE domain_id = %s;", (domain_id,))
            adm.execute("DELETE FROM domain_packs WHERE domain_id = %s;", (domain_id,))
            adm.commit()


def test_federated_probing_prewarms_query_vector_and_shares_deadline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Warm PG17 query embedding once outside domain timeout and share deadline."""
    import time as time_mod
    from types import SimpleNamespace

    from context_scout.agents.workflow_pkg.federated_probing import FederatedProbingMixin
    from context_scout.schemas.contracts import (
        AuthorityRules,
        DomainPackManifest,
        DomainProbeTrace,
    )

    manifests = {
        f"dom_{i}": DomainPackManifest(
            domain_id=f"dom_{i}",
            display_name=f"Domain {i}",
            description=f"Test domain {i}",
            base_model_id="google/gemma-4-26B-A4B-it",
            lora_adapter_id=f"lora_{i}",
            lora_adapter_path=f"domains/dom_{i}/adapters/lora_{i}",
            mcp_read_tools_allowed=["doc_corpus_mcp:search_hybrid_rrf"],
            modalities=["document"],
            sample_queries=["q"],
            output_contract="DomainKnowledgeBrief",
            lora_enabled=False,
            default_scopes=["public"],
            authority_rules=AuthorityRules(primary_truth_source="document"),
        )
        for i in range(4)
    }
    warm_calls: list[str] = []

    def _fake_warm(q: str) -> list[float]:
        warm_calls.append(q)
        return [0.1] * 8

    monkeypatch.setattr(
        "context_scout.agents.preflight_pkg.constants_and_state._embed_query_for_hybrid_rrf",
        _fake_warm,
    )
    monkeypatch.setattr(
        "context_scout.retrieval.embedder.is_test_hash_embeddings_enabled",
        lambda: False,
    )

    class _DummyCoord(FederatedProbingMixin):
        def __init__(self) -> None:
            self.registry = SimpleNamespace(load_all=lambda: manifests)  # type: ignore[assignment]
            self.per_domain_probe_timeout_seconds = 0.08

        def _probe_single_domain(
            self, *, dom_id: str, manifest: DomainPackManifest, **_kw: Any
        ) -> tuple[DomainProbeTrace, dict[str, Any] | None]:
            time_mod.sleep(0.35)
            return (
                DomainProbeTrace(
                    domain_id=dom_id,
                    display_name=manifest.display_name,
                    authorized=True,
                    probed_hits=0,
                    accepted_hits=0,
                    rejected_hits=0,
                    max_cosine_similarity=0.0,
                    max_calibrated_score=0.0,
                    selected=False,
                    selection_reason="miss",
                    top_hits=[],
                ),
                None,
            )

    coord = _DummyCoord()
    principal = _make_principal(tenant_id=uuid4(), scopes=["public"])
    fake_bound_repo = SimpleNamespace(_use_pg17=lambda: True)
    t0 = time_mod.monotonic()
    traces, _ = coord._probe_all_authorized_domains(
        user_prompt="Explain ACID",
        principal=principal,
        fed_bound_repo=fake_bound_repo,  # type: ignore[arg-type]
        source_filter="all",
    )
    elapsed = time_mod.monotonic() - t0
    assert warm_calls == ["Explain ACID"]
    assert len(traces) == 4
    assert all("Probe timed out" in t.selection_reason for t in traces)
    assert elapsed < 0.25, f"Expected shared deadline across 4 domains, took {elapsed:.2f}s"
