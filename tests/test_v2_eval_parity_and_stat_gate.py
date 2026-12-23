"""Unit tests for Track 1A Phase 0 eval parity, gold tracer, stat gate, and holdout fuse."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

from context_scout.evals.benchmark_run_ledger import BenchmarkLedgerEntry, append_ledger_entries
from context_scout.evals.enterprise_rag_bench import hf_runner
from context_scout.evals.enterprise_rag_bench.gold_trace import (
    GoldTraceRecorder,
    filter_bench_questions,
)
from context_scout.evals.enterprise_rag_bench.official_bench_exporter import (
    DEFAULT_JUDGE_CANDIDATE_CHAR_LIMIT,
    DEFAULT_JUDGE_MAX_TOKENS,
    JUDGE_CACHE_VERSION,
    CrossFamilyMLXJudge,
    OfficialEvalQuestion,
    _build_compact_prompt,
    _build_onyx_correctness_prompt,
    _build_onyx_single_fact_prompt,
    _strip_inline_citations,
    export_stage0_answers_from_generations,
)
from context_scout.evals.enterprise_rag_bench.stat_gate import (
    HoldoutFuseError,
    assert_holdout_unlocked,
    compute_active_config_fingerprint,
    evaluate_dual_rubric_stat_gate,
    paired_bootstrap_ci,
    record_dev_gate_pass,
    resolve_active_config_fingerprint,
)
from context_scout.evals.multihop_external_eval import run_multihop_external_eval


@dataclass
class _StubChunk:
    doc_id: str
    contextual_header: str
    verbatim_content: str


@dataclass
class _StubAgenticResult:
    ranked_doc_ids: list[str]
    doc_scores: dict[str, float]
    chunks: list[_StubChunk]
    stage_doc_rankings: dict[str, list[str]]
    hop_discovered_doc_ids: list[str] = field(default_factory=list)
    dense_scores_by_doc: dict[str, float] = field(default_factory=dict)
    bm25_scores_by_doc: dict[str, float] = field(default_factory=dict)
    bm25_ranks_by_doc: dict[str, int] = field(default_factory=dict)
    stage2a_scores_by_doc: dict[str, float] = field(default_factory=dict)
    stage2b_scores_by_doc: dict[str, float] = field(default_factory=dict)
    tool_recovery_sources: dict[str, str] = field(default_factory=dict)


def test_official_exporter_onyx_parity_reason_first_citations_and_v3(tmp_path: Path) -> None:
    """Verify Onyx prompt parity, reason-first backward-compat parser, citation strip, and v3."""
    assert DEFAULT_JUDGE_CANDIDATE_CHAR_LIMIT == 24000
    assert JUDGE_CACHE_VERSION == "v3"

    q = OfficialEvalQuestion(
        question_id="qst_parity",
        question="What is the GPU quota and owner?",
        question_type="basic",
        gold_answer="The quota is 8 GPUs owned by Infra.",
        answer_facts=("The quota is 8 GPUs", "The answer must not say 16 GPUs"),
        expected_doc_ids=("dsid_0123456789abcdef01234567",),
        expected_abstain=False,
    )
    cand = "The quota is 8 GPUs [C1] owned by Infra [D2] per dsid_0123456789abcdef01234567."
    stripped = _strip_inline_citations(cand)
    assert "[C1]" not in stripped
    assert "[D2]" not in stripped
    assert "dsid_0123456789abcdef01234567" not in stripped
    assert stripped == "The quota is 8 GPUs owned by Infra per."

    onyx_corr_prompt = _build_onyx_correctness_prompt(q, stripped)
    assert "specific quantities mentioned in both answers, they must match" in onyx_corr_prompt
    assert "separate check for answer completeness" in onyx_corr_prompt
    assert "contain more details, richer information" in onyx_corr_prompt
    assert onyx_corr_prompt.index('"reason"') < onyx_corr_prompt.index('"correct"')

    compact_prompt = _build_compact_prompt(q, stripped, list(q.answer_facts))
    assert "specific quantities mentioned in both answers, they must match" in compact_prompt
    assert "separate check for answer completeness" in compact_prompt
    assert compact_prompt.index('"reason"') < compact_prompt.index('"correct"')

    fact_prompt = _build_onyx_single_fact_prompt(q, stripped, q.answer_facts[1])
    assert "## Answer" in fact_prompt
    assert f"## Statement\n```\nRequired Fact: {q.answer_facts[1]}\n```" in fact_prompt
    assert "caveats or qualifications" in fact_prompt

    # Export full answer (>2000 chars) instead of truncated answer_excerpt[:2000]
    long_ans = ("X" * 2100) + " FULL_TAIL_24K_MARKER"
    gen_jsonl = tmp_path / "layer_b_gen.jsonl"
    gen_jsonl.write_text(
        json.dumps(
            {
                "query_id": "q1",
                "answer": long_ans,
                "answer_excerpt": long_ans[:2000],
                "cited_doc_ids": ["d1"],
                "abstained": False,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    ans_out = export_stage0_answers_from_generations(gen_jsonl, tmp_path / "answers.jsonl")
    exported_rec = json.loads(ans_out.read_text(encoding="utf-8").splitlines()[0])
    assert "FULL_TAIL_24K_MARKER" in exported_rec["answer"]

    # Seed poisoned v2 cache entry and ensure v3 ignores it + parses with/without reason
    cache_file = tmp_path / "judge_cache.json"
    v2_key = "v2:" + hashlib.sha256(b"poisoned").hexdigest()
    cache_file.write_text(
        json.dumps({v2_key: {"correct": 0, "completeness": 0.0, "supported_count": 0}}),
        encoding="utf-8",
    )
    judge = CrossFamilyMLXJudge(cache_path=cache_file, rubric="onyx_2stage")
    responses = [
        {"reason": "Exact quota matches gold.", "correct": 1},
        {"supported": 1},
        {"supported": 1},
    ]
    with patch.object(judge, "_generate_json", side_effect=responses):
        corr, comp, sup = judge.judge_answer(question=q, candidate_answer=stripped)
    assert (corr, comp, sup) == (1, 1.0, 2)
    saved = json.loads(cache_file.read_text(encoding="utf-8"))
    assert any(k.startswith("v3:") for k in saved)

    # Backward-compatible parse without "reason" in compact mode
    judge_compact = CrossFamilyMLXJudge(cache_path=tmp_path / "jc.json", rubric="compact")

    def _no_reason(_prompt: str, *, max_tokens: int = DEFAULT_JUDGE_MAX_TOKENS) -> dict[str, Any]:
        _ = max_tokens
        return {"correct": 1, "supported_fact_indices": [1, 2]}

    with patch.object(judge_compact, "_generate_json", side_effect=_no_reason):
        assert judge_compact.judge_answer(question=q, candidate_answer=stripped) == (1, 1.0, 2)


def test_gold_trace_records_all_stages_tool_sources_and_drop_stages(tmp_path: Path) -> None:
    """Verify GoldTraceRecorder tracks dense/BM25/stage2A/2B/hydration/drop_stage per gold doc."""
    stub_res = _StubAgenticResult(
        ranked_doc_ids=["d_ret", "d_hyd_drop"],
        doc_scores={"d_ret": 0.92, "d_hyd_drop": 0.85},
        chunks=[_StubChunk(doc_id="d_ret", contextual_header="[jira]", verbatim_content="Fixed!")],
        stage_doc_rankings={
            "dense_only": ["d_ret", "d_s2a_drop"],
            "lexical_only": ["d_ret", "d_s2b_drop"],
            "fused_stage1": ["d_ret", "d_s2a_drop", "d_s2b_drop"],
            "stage2a": ["d_ret", "d_s2b_drop", "d_hyd_drop"],
            "stage2b": ["d_ret", "d_hyd_drop", "d_topk_drop"],
        },
        hop_discovered_doc_ids=["d_topk_drop"],
        dense_scores_by_doc={"d_ret": 0.81, "d_s2a_drop": 0.62},
        bm25_scores_by_doc={"d_ret": 12.4, "d_s2b_drop": 9.1},
        bm25_ranks_by_doc={"d_ret": 1, "d_s2b_drop": 4},
        stage2a_scores_by_doc={"d_ret": 0.88, "d_s2b_drop": 0.41},
        stage2b_scores_by_doc={"d_ret": 0.92, "d_hyd_drop": 0.85, "d_topk_drop": 0.72},
        tool_recovery_sources={"d_topk_drop": "grep_exact"},
    )
    recorder = GoldTraceRecorder()
    qt = recorder.record_agentic_result(
        query_id="qst_trace",
        category="project_related",
        gold_doc_ids=["d_ret", "d_hyd_drop", "d_topk_drop", "d_s2b_drop", "d_s2a_drop", "d_miss"],
        result=stub_res,
    )
    assert qt is not None
    by_doc = {d.doc_id: d for d in qt.doc_traces}
    assert by_doc["d_ret"].drop_stage == "retained"
    assert by_doc["d_ret"].hydrated_char_count == len("[jira]") + len("Fixed!")
    assert by_doc["d_ret"].dense_rank == 1 and by_doc["d_ret"].bm25_rank == 1
    assert by_doc["d_hyd_drop"].drop_stage == "dropped_hydration"
    assert by_doc["d_topk_drop"].drop_stage == "dropped_final_topk"
    assert by_doc["d_topk_drop"].agentic_tool_source == "grep_exact"
    assert by_doc["d_s2b_drop"].drop_stage == "dropped_stage2b"
    assert by_doc["d_s2a_drop"].drop_stage == "dropped_stage2a"
    assert by_doc["d_miss"].drop_stage == "missed_stage1"

    rep: dict[str, Any] = {}
    out_p = recorder.attach_to_report(rep, tmp_path / "gold_trace.jsonl")
    assert out_p is not None and out_p.is_file()
    assert rep["gold_trace_summary"]["drops_by_stage"]["retained"] == 1
    assert rep["gold_trace_summary"]["drops_by_stage"]["missed_stage1"] == 1


def test_filter_bench_questions_and_cli_slice_flags(tmp_path: Path) -> None:
    """Verify --categories and --question-ids filtering and CLI wiring."""
    import scripts.run_enterprise_scale_qualification as cli

    qs = [
        {"query_id": "q1", "category": "semantic"},
        {"query_id": "q2", "category": "project_related"},
        {"query_id": "q3", "category": "completeness"},
        {"query_id": "q4", "category": "basic"},
    ]
    sub = filter_bench_questions(qs, categories="semantic,completeness")
    assert [q["query_id"] for q in sub] == ["q1", "q3"]
    sub_qid = filter_bench_questions(qs, categories="semantic,project_related", question_ids="q2")
    assert [q["query_id"] for q in sub_qid] == ["q2"]
    with pytest.raises(ValueError, match="matched 0 questions"):
        filter_bench_questions(qs, categories="nonexistent_cat")

    with (
        patch.object(cli, "run_oracle_and_layer_a", return_value={"ok": True}) as mock_a,
        patch.object(cli, "run_layer_b_live_eval", return_value={"ok": True}) as mock_b,
        patch.object(cli, "ingest_enterprise_rag_bench", return_value={"ok": True}),
        patch.object(cli, "run_multihop_external_eval", return_value={"ok": True}) as mock_mh,
    ):
        rc = cli.main(
            [
                "run-all",
                "--scale",
                "512k",
                "--split",
                "dev",
                "--skip-oracle",
                "--with-layer-b",
                "--categories",
                "semantic,project_related",
                "--question-ids",
                "q1,q2",
                "--bench-admin-url",
                "postgresql://admin@127.0.0.1:54330/context_scout_bench",
                "--bench-app-url",
                "postgresql://scout_app_user@127.0.0.1:54330/context_scout_bench",
                "--cache-dir",
                str(tmp_path),
            ]
        )
        assert rc == 0
        assert mock_a.call_args.kwargs["categories"] == "semantic,project_related"
        assert mock_a.call_args.kwargs["question_ids"] == "q1,q2"
        assert mock_b.call_args.kwargs["categories"] == "semantic,project_related"
        assert mock_b.call_args.kwargs["question_ids"] == "q1,q2"

        rc_mh = cli.main(
            [
                "eval-multihop",
                "--multihop-subset",
                "full",
                "--canary-regression-check",
                "--bench-admin-url",
                "postgresql://admin@127.0.0.1:54330/context_scout_bench",
                "--bench-app-url",
                "postgresql://scout_app_user@127.0.0.1:54330/context_scout_bench",
                "--cache-dir",
                str(tmp_path),
            ]
        )
        assert rc_mh == 0
        assert mock_mh.call_args.kwargs["subset"] == "full"
        assert mock_mh.call_args.kwargs["canary_regression_check"] is True


def test_paired_bootstrap_ci_and_dual_rubric_stat_gate() -> None:
    """Verify 10k paired bootstrap CI, dual-rubric enforcement, and FA non-regression."""
    base_onyx = {f"q{i:03d}": 0.0 if i % 2 == 0 else 1.0 for i in range(60)}
    cand_onyx = {f"q{i:03d}": 1.0 if i < 48 else 0.0 for i in range(60)}
    base_s0 = {f"q{i:03d}": 0.4 for i in range(60)}
    cand_s0_good = {f"q{i:03d}": 0.7 for i in range(60)}
    cand_s0_bad = {f"q{i:03d}": 0.2 for i in range(60)}

    ci = paired_bootstrap_ci(base_onyx, cand_onyx, n_resamples=10_000, seed=42)
    assert ci.n_resamples == 10_000
    assert ci.n_pairs == 60
    assert ci.mean_delta > 0.0 and ci.ci_low > 0.0

    base_rows = [{"expected_abstain": False, "abstained": i == 0} for i in range(60)]
    cand_rows_ok = [{"expected_abstain": False, "abstained": i == 0} for i in range(60)]
    cand_rows_fa_spike = [{"expected_abstain": False, "abstained": i < 6} for i in range(60)]

    passed = evaluate_dual_rubric_stat_gate(
        baseline_onyx_scores=base_onyx,
        candidate_onyx_scores=cand_onyx,
        baseline_stage0_scores=base_s0,
        candidate_stage0_scores=cand_s0_good,
        baseline_rows=base_rows,
        candidate_rows=cand_rows_ok,
    )
    assert passed.passed is True
    assert passed.fa_rate_delta == 0.0

    # Stage-0 regression must fail even if onyx_2stage passed
    failed_s0 = evaluate_dual_rubric_stat_gate(
        baseline_onyx_scores=base_onyx,
        candidate_onyx_scores=cand_onyx,
        baseline_stage0_scores=base_s0,
        candidate_stage0_scores=cand_s0_bad,
        baseline_rows=base_rows,
        candidate_rows=cand_rows_ok,
    )
    assert failed_s0.passed is False
    assert any("stage0_fact" in r for r in failed_s0.reasons)

    # False-abstention regression must fail
    failed_fa = evaluate_dual_rubric_stat_gate(
        baseline_onyx_scores=base_onyx,
        candidate_onyx_scores=cand_onyx,
        baseline_stage0_scores=base_s0,
        candidate_stage0_scores=cand_s0_good,
        baseline_rows=base_rows,
        candidate_rows=cand_rows_fa_spike,
    )
    assert failed_fa.passed is False
    assert any("false_abstention_rate" in r for r in failed_fa.reasons)


def test_programmatic_holdout_fuse_blocks_and_unlocks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify holdout fuse blocks Test-350 / MH-160 until Dev-150 & MH-Dev40 pass."""
    ledger_dir = tmp_path / "ledger"
    ledger_dir.mkdir(parents=True)
    monkeypatch.setenv("SCOUT_BENCHMARK_LEDGER_DIR", str(ledger_dir))

    # Empty ledger blocks both Test-350 and MH-160 (even with canary flag!)
    with pytest.raises(HoldoutFuseError, match="Holdout fuse blocked"):
        hf_runner.run_oracle_and_layer_a(
            bench_app_url="postgresql://scout_app_user@127.0.0.1:54330/context_scout_bench",
            cache_dir=tmp_path,
            scale="512k",
            split="test",
            canary_regression_check=True,
        )
    with pytest.raises(HoldoutFuseError, match="Holdout fuse blocked"):
        hf_runner.run_layer_b_live_eval(
            bench_app_url="postgresql://scout_app_user@127.0.0.1:54330/context_scout_bench",
            cache_dir=tmp_path,
            scale="512k",
            split="test",
        )
    with pytest.raises(HoldoutFuseError, match="Holdout fuse blocked"):
        run_multihop_external_eval(
            bench_admin_url="postgresql://admin@127.0.0.1:54330/context_scout_bench",
            bench_app_url="postgresql://scout_app_user@127.0.0.1:54330/context_scout_bench",
            cache_dir=tmp_path / "mh",
            tag="blocked_mh",
            subset="full",
        )

    fp = compute_active_config_fingerprint(
        model_id="mlx-community/Qwen3.8-27B-4bit",
        lora_path="adapters/none",
        reranker_config="BAAI/bge-reranker-v2-m3",
    )
    other_fp = compute_active_config_fingerprint(
        model_id="mlx-community/Qwen3.8-27B-4bit",
        lora_path="adapters/custom_lora",
        reranker_config="BAAI/bge-reranker-v2-m3",
    )

    # Record passing Dev-150 and MH-Dev40 ledger entries for fp
    append_ledger_entries(
        "erb_512k_layer_b",
        [
            BenchmarkLedgerEntry(
                entry_id="erb_512k_layer_b:dev150:layer_b_official:onyx_2stage:v2_dev:direct_run",
                recorded_at_utc="2026-12-15T12:00:00+00:00",
                run_tag="v2_dev",
                verdict="PASS_GATE",
                source_artifact="reports/v2_dev.json",
                benchmark_id="erb_512k_layer_b",
                split_id="dev150",
                stage="layer_b_official",
                rubric="onyx_2stage",
                notes=f"config_fingerprint={fp}",
            )
        ],
        ledger_dir=ledger_dir,
    )
    append_ledger_entries(
        "multihop_rag",
        [
            BenchmarkLedgerEntry(
                entry_id="multihop_rag:mh_dev40:e2e:onyx_2stage:v2_mh_dev:direct_run",
                recorded_at_utc="2026-12-15T12:05:00+00:00",
                run_tag="v2_mh_dev",
                verdict="PROMOTED",
                source_artifact="reports/v2_mh_dev.json",
                benchmark_id="multihop_rag",
                split_id="mh_dev40",
                stage="e2e",
                rubric="onyx_2stage",
                notes=f"config_fingerprint={fp}",
            )
        ],
        ledger_dir=ledger_dir,
    )

    # Matching fp unlocks both Test-350 and MH-160
    res_test = assert_holdout_unlocked(target_split="test", config_fingerprint=fp)
    res_mh = assert_holdout_unlocked(target_split="full", config_fingerprint=fp)
    assert res_test["unlocked"] is True and res_mh["unlocked"] is True

    # Mismatched fp is blocked unless canary_regression_check=True (after Dev gates passed)
    with pytest.raises(HoldoutFuseError, match="Holdout fuse blocked"):
        assert_holdout_unlocked(target_split="test", config_fingerprint=other_fp)

    canary_ok = assert_holdout_unlocked(
        target_split="test", config_fingerprint=other_fp, canary_regression_check=True
    )
    assert canary_ok["unlocked"] is True

    # Gate receipt also unlocks other_fp explicitly without canary flag
    record_dev_gate_pass(split_id="dev150", config_fingerprint=other_fp, ledger_dir=ledger_dir)
    record_dev_gate_pass(split_id="mh_dev40", config_fingerprint=other_fp, ledger_dir=ledger_dir)
    assert assert_holdout_unlocked(target_split="full", config_fingerprint=other_fp)["unlocked"]

    # Split-agnostic fingerprint matches resolve_active_config_fingerprint
    monkeypatch.delenv("SCOUT_BENCH_BASE_MODEL_ID", raising=False)
    monkeypatch.delenv("SCOUT_RERANKER_STAGE2_MODEL_ID", raising=False)
    monkeypatch.delenv("SCOUT_RERANKER_STAGE1_MODEL_ID", raising=False)
    monkeypatch.delenv("SCOUT_RERANKER_MODEL_ID", raising=False)
    assert resolve_active_config_fingerprint() == fp


def test_eval_gates_default_to_deterministic_cross_query_batch_size_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify hf_runner and multihop_external_eval enforce cross-query B=1 unless overridden."""
    import inspect

    monkeypatch.delenv("SCOUT_LAYER_B_BATCH_SIZE", raising=False)
    hf_src = inspect.getsource(hf_runner.run_layer_b_live_eval)
    mh_src = inspect.getsource(run_multihop_external_eval)
    expected = 'batch_size=int(os.environ.get("SCOUT_LAYER_B_BATCH_SIZE") or "1")'
    assert expected in hf_src
    assert expected in mh_src
