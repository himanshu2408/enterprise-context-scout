"""Tests for append-only per-benchmark ledgers, split isolation & matched-subset projections."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from context_scout.evals.benchmark_run_ledger import (
    BenchmarkLedgerEntry,
    append_ledger_entries,
    load_ledger_entries,
    make_entry_id,
    project_erb_layer_a_dev50,
    project_erb_layer_b_subsets,
    record_erb_official_eval_run,
    render_ledger_markdown,
    should_auto_record_to_ledger,
)


def _entry(
    *,
    split_id: str,
    run_tag: str,
    r_at_10: float = 0.80,
    recorded_at_utc: str = "2026-12-13T10:00:00+00:00",
    entry_kind: str = "direct_run",
) -> BenchmarkLedgerEntry:
    return BenchmarkLedgerEntry(
        entry_id=make_entry_id(
            benchmark_id="erb_512k_layer_a",
            split_id=split_id,
            stage="layer_a",
            rubric="retrieval",
            run_tag=run_tag,
            entry_kind=entry_kind,  # type: ignore[arg-type]
        ),
        recorded_at_utc=recorded_at_utc,
        run_tag=run_tag,
        entry_kind=entry_kind,  # type: ignore[arg-type]
        source_artifact=f".cache/context_scout/benchmarks/reports/{run_tag}.json",
        benchmark_id="erb_512k_layer_a",
        split_id=split_id,
        stage="layer_a",
        rubric="retrieval",
        r_at_10=r_at_10,
    )


def test_ledger_append_dedup_and_split_partitioning(tmp_path: Path) -> None:
    """Append-only JSONL deduplicates by entry_id and partitions Markdown tables by split_id."""
    e1 = _entry(split_id="dev50", run_tag="run_a", r_at_10=0.81).model_copy(
        update={
            "git_sha": "def72c29",
            "git_tag": "v1.1.1+",
            "pr_or_mr": "PR #129",
            "verdict": "PROMOTED",
            "what_and_why": "Quorum FTS test",
        }
    )
    e2 = _entry(
        split_id="dev150",
        run_tag="run_b",
        r_at_10=0.80,
        recorded_at_utc="2026-12-13T11:00:00+00:00",
    )
    jsonl_p = append_ledger_entries("erb_512k_layer_a", [e1, e2], ledger_dir=tmp_path)

    # Re-appending same entry_id updates idempotently without duplicate rows; new run_tag appends
    e1_upd = e1.model_copy(update={"r_at_10": 0.82})
    e3 = _entry(
        split_id="dev50", run_tag="run_c", r_at_10=0.85, recorded_at_utc="2026-12-13T12:00:00+00:00"
    )
    append_ledger_entries("erb_512k_layer_a", [e1_upd, e3], ledger_dir=tmp_path)

    loaded = load_ledger_entries(jsonl_p)
    assert len(loaded) == 3
    by_tag = {(e.split_id, e.run_tag): e for e in loaded}
    assert by_tag[("dev50", "run_a")].r_at_10 == pytest.approx(0.82)
    assert by_tag[("dev50", "run_c")].r_at_10 == pytest.approx(0.85)

    md = (tmp_path / "erb_512k_layer_a.md").read_text(encoding="utf-8")
    assert "## Split: `dev50` (`2` runs)" in md
    assert "## Split: `dev150` (`1` runs)" in md
    assert "Date (UTC)" in md
    assert "Git / PR / Tag" in md
    assert "Verdict" in md
    assert "What Changed & Why" in md
    assert "2026-12-13 10:00Z" in md
    assert "`def72c29` · PR #129 · `v1.1.1+`" in md
    assert "`PROMOTED`" in md
    assert "Quorum FTS test" in md
    assert (tmp_path / "README.md").is_file()
    rendered = render_ledger_markdown("erb_512k_layer_a", loaded)
    assert rendered == md

    lb_md = render_ledger_markdown(
        "erb_512k_layer_b",
        [
            BenchmarkLedgerEntry(
                entry_id="lb:1",
                recorded_at_utc="2026-12-13T10:00:00+00:00",
                run_tag="lb_a",
                source_artifact="reports/lb.json",
                benchmark_id="erb_512k_layer_b",
                split_id="dev50",
                stage="layer_b_stage0",
                rubric="stage0_fact",
                layer_a_cache_tag="tier1a_dev50",
                verdict="PASS_GATE",
                what_and_why="Dynamic pruning check",
            )
        ],
    )
    assert "LA Cache" in lb_md
    assert "`tier1a_dev50`" in lb_md


def test_ledger_rejects_host_paths_and_secrets() -> None:
    """Validator rejects user home paths and secret patterns in source_artifact/notes."""
    with pytest.raises(ValueError, match="Disallowed host path"):
        BenchmarkLedgerEntry(
            entry_id="x",
            recorded_at_utc="2026-12-13T10:00:00+00:00",
            run_tag="bad",
            source_artifact="/" + "Users/alice/secret.json",
            benchmark_id="erb_512k_layer_a",
            split_id="dev50",
            stage="layer_a",
            rubric="retrieval",
        )


def test_matched_subset_projections_for_layer_a_and_b(tmp_path: Path) -> None:
    """Dev-150 Layer A & B runs project matched Dev-50 and dev50_timing15 rows accurately."""
    chunks_p = tmp_path / "layer_a_chunks_512k_dev_testrun.jsonl"
    chunks_p.write_text(
        "\n".join(
            [
                json.dumps({"query_id": "q1", "ranked_doc_ids": ["g1", "d2"]}),
                json.dumps({"query_id": "q2", "ranked_doc_ids": ["d1", "g2"]}),
                json.dumps({"query_id": "q_other", "ranked_doc_ids": ["d9"]}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    q_map = {
        "q1": SimpleNamespace(gold_doc_ids=["g1"], category="basic"),
        "q2": SimpleNamespace(gold_doc_ids=["g2"], category="semantic"),
        "q_other": SimpleNamespace(gold_doc_ids=["g9"], category="basic"),
    }
    proj_a = project_erb_layer_a_dev50(
        chunks_jsonl=chunks_p,
        questions_by_id=q_map,
        dev50_ids=["q1", "q2"],
        run_tag="testrun",
        git_sha="abc1234",
        git_branch="feat/test",
        git_dirty=False,
        recorded_at_utc="2026-12-13T12:00:00+00:00",
        repo_root=tmp_path,
    )
    assert proj_a is not None
    assert proj_a.split_id == "dev50"
    assert proj_a.entry_kind == "matched_subset_projection"
    assert proj_a.r_at_5 == pytest.approx(1.0)
    assert proj_a.semantic_r_at_10 == pytest.approx(1.0)

    gen_p = tmp_path / "layer_b_generations_512k_dev_testrun.jsonl"
    gen_p.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "query_id": "q1",
                        "answer_correct": 1,
                        "completeness": 1.0,
                        "synthesis_mode": "live_base_gemma4_json",
                        "prompt_chars": 24000,
                        "prompt_tokens": 7000,
                        "output_tokens": 500,
                        "ttft_ms": 14000.0,
                        "synthesis_total_ms": 50000.0,
                        "prefill_tps": 500.0,
                        "decode_tps": 16.0,
                        "peak_metal_mb": 19500.0,
                    }
                ),
                json.dumps(
                    {
                        "query_id": "q2",
                        "answer_correct": 0,
                        "completeness": 0.5,
                        "synthesis_mode": "live_base_gemma4_json",
                        "prompt_chars": 26000,
                        "prompt_tokens": 7500,
                        "output_tokens": 600,
                        "ttft_ms": 16000.0,
                        "synthesis_total_ms": 60000.0,
                        "prefill_tps": 480.0,
                        "decode_tps": 16.5,
                        "peak_metal_mb": 19600.0,
                    }
                ),
                json.dumps(
                    {
                        "query_id": "q_other",
                        "answer_correct": 1,
                        "completeness": 1.0,
                        "synthesis_mode": "live_base_gemma4_json",
                        "ttft_ms": 99000.0,
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    proj_b = project_erb_layer_b_subsets(
        generations_jsonl=gen_p,
        run_tag="testrun",
        git_sha="abc1234",
        git_branch="feat/test",
        git_dirty=False,
        recorded_at_utc="2026-12-13T12:00:00+00:00",
        synthesis_model="Qwen3.8-27B-4bit",
        dev50_ids=["q1", "q2"],
        timing15_ids=["q1"],
        include_dev50_projection=True,
        repo_root=tmp_path,
    )
    assert len(proj_b) == 2
    by_split = {e.split_id: e for e in proj_b}
    assert by_split["dev50"].overall_score == pytest.approx(0.5)
    assert by_split["dev50_timing15"].ttft_p50_ms == pytest.approx(14000.0)


def test_official_eval_recorder_respects_env_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """record_erb_official_eval_run writes only to SCOUT_BENCHMARK_LEDGER_DIR."""
    ledger_dir = tmp_path / "ledger"
    monkeypatch.setenv("SCOUT_BENCHMARK_LEDGER_DIR", str(ledger_dir))
    out_p = tmp_path / "official_eval_v2_dev50_sample.json"
    ans_p = tmp_path / "answers_512k_dev_dev50_sample.jsonl"
    record_erb_official_eval_run(
        result={
            "overall": {
                "count": 50,
                "overall_score": 0.78,
                "correctness": 0.82,
                "completeness": 0.80,
                "doc_recall": 0.75,
                "invalid_extra_docs_avg": 0.85,
            }
        },
        output_path=out_p,
        answers_path=ans_p,
        rubric="onyx_2stage",
        judge_model="Gemma-4-26B",
    )
    entries = load_ledger_entries(ledger_dir / "erb_512k_layer_b.jsonl")
    assert len(entries) == 1
    assert entries[0].split_id == "dev50"
    assert entries[0].overall_score == pytest.approx(0.78)


def test_auto_record_skips_pytest_tmp_runs_without_explicit_ledger_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """SEV-0 regression: pytest runs must never contaminate tracked reports/benchmarks/."""
    monkeypatch.delenv("SCOUT_BENCHMARK_LEDGER_DIR", raising=False)
    monkeypatch.setenv(
        "PYTEST_CURRENT_TEST", "tests/test_layer_b_telemetry_and_registry.py::test_x"
    )
    out_p = tmp_path / "official_eval_v2_telem_test.json"
    ans_p = tmp_path / "answers_512k_dev_telem_test.jsonl"
    assert should_auto_record_to_ledger(out_p, explicit_ledger_dir=None) is False
    # Calling recorder under PYTEST_CURRENT_TEST with no explicit ledger dir is a safe no-op.
    record_erb_official_eval_run(
        result={"overall": {"count": 1, "overall_score": 1.0, "correctness": 1.0}},
        output_path=out_p,
        answers_path=ans_p,
        rubric="compact",
        judge_model="Gemma-4-26B",
    )
    # Explicit SCOUT_BENCHMARK_LEDGER_DIR still enables recording.
    explicit_dir = tmp_path / "explicit_ledger"
    monkeypatch.setenv("SCOUT_BENCHMARK_LEDGER_DIR", str(explicit_dir))
    assert should_auto_record_to_ledger(out_p, explicit_ledger_dir=None) is True


def test_official_eval_recorder_links_companion_and_emits_dev50_projection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Official Dev-150 judge entries inherit LA cache + synth model and project Dev-50."""
    ledger_dir = tmp_path / "ledger"
    monkeypatch.setenv("SCOUT_BENCHMARK_LEDGER_DIR", str(ledger_dir))
    append_ledger_entries(
        "erb_512k_layer_b",
        [
            BenchmarkLedgerEntry(
                entry_id=make_entry_id(
                    benchmark_id="erb_512k_layer_b",
                    split_id="dev150",
                    stage="layer_b_stage0",
                    rubric="stage0_fact",
                    run_tag="tier2_bm25_dev150_qwen38",
                    entry_kind="direct_run",
                ),
                recorded_at_utc="2026-12-14T21:27:00+00:00",
                git_sha="9428080b",
                git_branch="feat/test",
                git_dirty=False,
                run_tag="tier2_bm25_dev150_qwen38",
                entry_kind="direct_run",
                source_artifact="reports/stage0.json",
                benchmark_id="erb_512k_layer_b",
                split_id="dev150",
                stage="layer_b_stage0",
                rubric="stage0_fact",
                synthesis_model="mlx-community/Qwen3.8-27B-4bit",
                layer_a_cache_tag="tier2_cal_dev150_v2",
            )
        ],
        ledger_dir=ledger_dir,
    )
    rep_dir = tmp_path / "reports"
    rep_dir.mkdir(parents=True, exist_ok=True)
    (tmp_path / "split_manifest_erb_dev50.json").write_text(
        json.dumps({"selected_ids": ["q1"]}), encoding="utf-8"
    )
    out_p = rep_dir / "official_eval_512k_dev_tier2_bm25_dev150_onyx2stage_gemma4.json"
    ans_p = rep_dir / "answers_512k_dev_tier2_bm25_dev150_qwen38.jsonl"
    record_erb_official_eval_run(
        result={
            "overall": {
                "count": 150,
                "overall_score": 0.74305,
                "correctness": 0.786667,
                "completeness": 0.788337,
                "doc_recall": 0.738042,
                "invalid_extra_docs_avg": 0.503546,
            },
            "per_question": [
                {
                    "question_id": "q1",
                    "overall": 0.78,
                    "correctness": 1,
                    "completeness": 0.85,
                    "doc_recall": 0.8,
                    "invalid_extra_docs": 0.0,
                },
                {
                    "question_id": "q2",
                    "overall": 0.5,
                    "correctness": 0,
                    "completeness": 0.5,
                    "doc_recall": 0.0,
                    "invalid_extra_docs": 1.0,
                },
            ],
        },
        output_path=out_p,
        answers_path=ans_p,
        rubric="onyx_2stage",
        judge_model="mlx-community/gemma-4-26b-a4b-it-4bit",
    )
    entries = load_ledger_entries(ledger_dir / "erb_512k_layer_b.jsonl")
    by_split = {e.split_id: e for e in entries if e.stage == "layer_b_official"}
    assert set(by_split) == {"dev150", "dev50"}
    assert by_split["dev150"].synthesis_model == "mlx-community/Qwen3.8-27B-4bit"
    assert by_split["dev150"].layer_a_cache_tag == "tier2_cal_dev150_v2"
    assert by_split["dev50"].entry_kind == "matched_subset_projection"
    assert by_split["dev50"].overall_score == pytest.approx(0.78)
    assert by_split["dev50"].layer_a_cache_tag == "tier2_cal_dev150_v2"


def test_record_multihop_run_maps_full_subset_to_mh160_blind_and_reads_correctness(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """record_multihop_run maps subset='full' to mh_160_blind and reads correctness/completeness."""
    from context_scout.evals.benchmark_run_ledger import record_multihop_run

    ledger_dir = tmp_path / "ledger"
    monkeypatch.setenv("SCOUT_BENCHMARK_LEDGER_DIR", str(ledger_dir))
    record_multihop_run(
        summary={
            "subset": "full",
            "base_model_id": "mlx-community/Qwen3.8-27B-4bit",
            "judge_model_id": "mlx-community/gemma-4-26b-a4b-it-4bit",
            "layer_a": {
                "overall": {
                    "doc_recall_at_10": 0.9,
                    "doc_recall_at_20": 0.9764,
                    "cross_tenant_or_acl_leaks": 0,
                }
            },
            "official_eval": {
                "count": 160,
                "overall_score": 0.68125,
                "correctness": 0.7,
                "completeness": 0.68125,
                "doc_recall": 0.429861,
                "invalid_extra_docs_avg": 0.425,
            },
            "official_eval_compact": {
                "count": 160,
                "overall_score": 0.7,
                "correctness": 0.7,
                "completeness": 0.70625,
                "doc_recall": 0.429861,
                "invalid_extra_docs_avg": 0.425,
            },
        },
        run_tag="v131_post138_blind_mh160",
        reports_dir=tmp_path,
        ledger_dir=ledger_dir,
    )
    entries = load_ledger_entries(ledger_dir / "multihop_rag.jsonl")
    assert len(entries) == 2
    for e in entries:
        assert e.split_id == "mh_160_blind"
        assert e.is_blind_holdout is True
        assert e.total_queries == 160
        assert e.correctness == pytest.approx(0.7)
        assert e.completeness in (pytest.approx(0.68125), pytest.approx(0.70625))


def test_ledger_refuses_to_overwrite_row_from_different_run(tmp_path: Path) -> None:
    """Regression: same entry_id with another git_sha or timestamp must not replace history."""
    base = _entry(split_id="dev150", run_tag="run_x").model_copy(update={"git_sha": "aaaaaaaa"})
    append_ledger_entries("erb_512k_layer_a", [base], ledger_dir=tmp_path)
    for update in (
        {"git_sha": "bbbbbbbb"},
        {"recorded_at_utc": "2026-12-14T10:00:00+00:00"},
    ):
        with pytest.raises(ValueError, match="entry_id"):
            append_ledger_entries(
                "erb_512k_layer_a", [base.model_copy(update=update)], ledger_dir=tmp_path
            )
    loaded = load_ledger_entries(tmp_path / "erb_512k_layer_a.jsonl")
    assert [(e.git_sha, e.recorded_at_utc) for e in loaded] == [
        ("aaaaaaaa", "2026-12-13T10:00:00+00:00")
    ]


def test_backfill_preserves_existing_live_row_and_dedups_copied_artifacts(tmp_path: Path) -> None:
    """Backfill must not raise on or overwrite live-recorded rows, and must dedup copied files."""
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "benchmark_ledger_script",
        Path(__file__).resolve().parents[1] / "scripts/benchmark_ledger.py",
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    live = _entry(
        split_id="dev50",
        run_tag="tier1b_dev50_dbsf_1024",
        recorded_at_utc="2026-12-13T22:18:49.471236+00:00",
    ).model_copy(update={"git_sha": "648e84e7"})
    append_ledger_entries("erb_512k_layer_a", [live], ledger_dir=tmp_path)

    rederived_live = live.model_copy(
        update={"git_sha": "3d7a11ed", "recorded_at_utc": "2026-12-13T22:18:49.214981+00:00"}
    )
    dup_a = _entry(
        split_id="dev150",
        run_tag="prb_dev150_fts_only_v5",
        recorded_at_utc="2026-12-09T23:44:30.199542+00:00",
    ).model_copy(update={"git_sha": "def72c29"})
    dup_b = dup_a.model_copy(update={"recorded_at_utc": "2026-12-09T23:44:45.568750+00:00"})

    mod._append_backfill_entries(
        "erb_512k_layer_a", [rederived_live, dup_a, dup_b], ledger_dir=tmp_path
    )
    loaded = {e.entry_id: e for e in load_ledger_entries(tmp_path / "erb_512k_layer_a.jsonl")}
    assert len(loaded) == 2
    assert loaded[live.entry_id].git_sha == "648e84e7"
    assert loaded[live.entry_id].recorded_at_utc == "2026-12-13T22:18:49.471236+00:00"
    assert loaded[dup_a.entry_id].recorded_at_utc == "2026-12-09T23:44:45.568750+00:00"
