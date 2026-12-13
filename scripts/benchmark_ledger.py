#!/usr/bin/env python3
"""Backfill and inspect append-only per-benchmark ledgers under reports/benchmarks/."""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from context_scout.evals.benchmark_run_ledger import (
    LEDGER_FILES,
    BenchmarkLedgerEntry,
    append_ledger_entries,
    load_ledger_entries,
    make_entry_id,
    project_erb_layer_a_dev50,
    project_erb_layer_b_subsets,
    repo_relative_artifact,
)
from context_scout.evals.enterprise_rag_bench.hf_runner import (
    download_enterprise_rag_bench,
    load_and_lock_questions,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _mtime_utc(path: Path) -> str:
    return datetime.fromtimestamp(path.stat().st_mtime, tz=UTC).isoformat()


def _pct(vals: list[float], q: float) -> float | None:
    if not vals:
        return None
    s = sorted(vals)
    return round(float(s[int(q * (len(s) - 1))]), 2)


def _backfill_erb(cache_dir: Path, ledger_dir: Path) -> None:
    rep_dir = cache_dir / "reports"
    if not rep_dir.is_dir():
        return
    q_parquet, _ = download_enterprise_rag_bench(cache_dir)
    questions, _ = load_and_lock_questions(q_parquet, cache_dir / "split_manifest_30_70.json")
    q_by_id = {q.query_id: q for q in questions}
    m50_p = cache_dir / "split_manifest_erb_dev50.json"
    dev50_ids: list[str] = (
        json.loads(m50_p.read_text(encoding="utf-8")).get("selected_ids") or []
        if m50_p.is_file()
        else []
    )
    t15_p = rep_dir / "layer_b_generations_512k_dev_dev50_timing_anchor_15_qwen38.jsonl"
    t15_ids: list[str] = (
        [
            str(json.loads(ln)["query_id"])
            for ln in t15_p.read_text(encoding="utf-8").splitlines()
            if ln
        ]
        if t15_p.is_file()
        else []
    )

    la_entries: list[BenchmarkLedgerEntry] = []
    for p in sorted(rep_dir.glob("layer_a_512k_*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        split = str(d.get("split") or "")
        subset = str(d.get("subset") or "full")
        split_id = (
            "test350_blind" if split == "test" else ("dev50" if subset == "dev50" else "dev150")
        )
        tag = str(d.get("run_tag") or p.stem.removeprefix("layer_a_512k_"))
        ov = d.get("overall") or {}
        cats = d.get("by_category") or {}
        fail = d.get("agentic_failure_counts") or {}
        rr = "Qwen3-Reranker-0.6B" if "qwen3_rr_06b" in tag else "BAAI/bge-reranker-v2-m3"
        ts = _mtime_utc(p)
        la_entries.append(
            BenchmarkLedgerEntry(
                entry_id=make_entry_id(
                    benchmark_id="erb_512k_layer_a",
                    split_id=split_id,
                    stage="layer_a",
                    rubric="retrieval",
                    run_tag=tag,
                    entry_kind="direct_run",
                ),
                recorded_at_utc=ts,
                run_tag=tag,
                entry_kind="direct_run",
                is_blind_holdout=(split_id == "test350_blind"),
                source_artifact=repo_relative_artifact(p, REPO_ROOT),
                benchmark_id="erb_512k_layer_a",
                split_id=split_id,
                stage="layer_a",
                rubric="retrieval",
                manifest_sha256=d.get("manifest_sha256"),
                total_queries=ov.get("total_queries"),
                gold_bearing_queries=ov.get("gold_bearing_queries"),
                embedder_model="google/embeddinggemma-2",
                reranker_config=rr,
                agentic_retriever=bool(d.get("use_agentic_retriever")),
                r_at_5=ov.get("doc_recall_at_5"),
                r_at_10=ov.get("doc_recall_at_10"),
                r_at_20=ov.get("doc_recall_at_20"),
                mrr=ov.get("mrr"),
                ndcg_at_10=ov.get("ndcg_at_10"),
                semantic_r_at_10=(cats.get("semantic") or {}).get("doc_recall_at_10"),
                completeness_r_at_10=(cats.get("completeness") or {}).get("doc_recall_at_10"),
                project_r_at_10=(cats.get("project_related") or {}).get("doc_recall_at_10"),
                invalid_extra_docs=ov.get("invalid_extra_docs_avg"),
                acl_leaks=ov.get("cross_tenant_or_acl_leaks"),
                agentic_failures=fail.get("total_failures"),
                non_agentic_p50_ms=d.get("latency_p50_ms"),
                agentic_p50_ms=d.get("agentic_latency_p50_ms"),
                agentic_p95_ms=d.get("agentic_latency_p95_ms"),
                avg_hops=d.get("agentic_avg_hops"),
            )
        )
        if split_id == "dev150" and d.get("layer_a_cache_path"):
            chunks_p = cache_dir / "reports" / Path(str(d["layer_a_cache_path"])).name
            if proj := project_erb_layer_a_dev50(
                chunks_jsonl=chunks_p,
                questions_by_id=q_by_id,
                dev50_ids=dev50_ids,
                run_tag=tag,
                git_sha="hist",
                git_branch="hist",
                git_dirty=False,
                recorded_at_utc=ts,
                manifest_sha256=d.get("manifest_sha256"),
                reranker_config=rr,
                repo_root=REPO_ROOT,
            ):
                la_entries.append(proj)
    if la_entries:
        append_ledger_entries("erb_512k_layer_a", la_entries, ledger_dir=ledger_dir)

    lb_entries: list[BenchmarkLedgerEntry] = []
    for p in sorted(rep_dir.glob("layer_b_512k_*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        split = str(d.get("split") or "")
        subset = str(d.get("subset") or "full")
        split_id = (
            "test350_blind" if split == "test" else ("dev50" if subset == "dev50" else "dev150")
        )
        tag = (
            p.stem.removeprefix("layer_b_512k_dev_dev50_")
            .removeprefix("layer_b_512k_dev_")
            .removeprefix("layer_b_512k_test_")
        )
        gen_p = rep_dir / p.name.replace("layer_b_", "layer_b_generations_").replace(
            ".json", ".jsonl"
        )
        rows = (
            [json.loads(ln) for ln in gen_p.read_text(encoding="utf-8").splitlines() if ln]
            if gen_p.is_file()
            else []
        )
        live_rows = [r for r in rows if float(r.get("ttft_ms") or 0) > 0]
        synth_model = next((str(r.get("model_id")) for r in live_rows if r.get("model_id")), None)
        if not synth_model:
            synth_model = (
                "Qwen3.8-27B-4bit"
                if "qwen38" in tag or "tier1a" in tag
                else ("Gemma-4-26B-A4B" if "gemma4" in tag else None)
            )
        ts = _mtime_utc(p)
        eff_split = "dev50_timing15" if "timing_anchor_15" in tag else split_id
        lb_entries.append(
            BenchmarkLedgerEntry(
                entry_id=make_entry_id(
                    benchmark_id="erb_512k_layer_b",
                    split_id=eff_split,
                    stage="layer_b_stage0",
                    rubric="stage0_fact",
                    run_tag=tag,
                    entry_kind="direct_run",
                ),
                recorded_at_utc=ts,
                run_tag=tag,
                entry_kind="direct_run",
                is_blind_holdout=(eff_split == "test350_blind"),
                source_artifact=repo_relative_artifact(p, REPO_ROOT),
                benchmark_id="erb_512k_layer_b",
                split_id=eff_split,
                stage="layer_b_stage0",
                rubric="stage0_fact",
                total_queries=d.get("queries_evaluated"),
                synthesis_model=synth_model,
                lora_enabled=bool(d.get("lora_enabled", False)),
                layer_a_cache_tag=d.get("layer_a_cache_tag"),
                overall_score=d.get("overall_score"),
                correctness=d.get("answer_correctness"),
                completeness=d.get("answer_completeness"),
                live_syntheses=d.get("live_mlx_syntheses"),
                fallbacks=sum(1 for r in rows if "fallback" in str(r.get("synthesis_mode", ""))),
                prompt_chars_p50=_pct([float(r["prompt_chars"]) for r in live_rows], 0.5),
                prompt_tokens_p50=_pct([float(r["prompt_tokens"]) for r in live_rows], 0.5),
                output_tokens_p50=_pct([float(r["output_tokens"]) for r in live_rows], 0.5),
                ttft_p50_ms=_pct([float(r["ttft_ms"]) for r in live_rows], 0.5),
                ttft_p95_ms=_pct([float(r["ttft_ms"]) for r in live_rows], 0.95),
                synth_p50_ms=_pct([float(r["synthesis_total_ms"]) for r in live_rows], 0.5),
                synth_p95_ms=_pct([float(r["synthesis_total_ms"]) for r in live_rows], 0.95),
                prefill_tps_p50=_pct([float(r["prefill_tps"]) for r in live_rows], 0.5),
                decode_tps_p50=_pct([float(r["decode_tps"]) for r in live_rows], 0.5),
                peak_metal_mb=max(
                    (float(r.get("peak_metal_mb") or 0) for r in live_rows), default=None
                ),
            )
        )
        if gen_p.is_file() and "timing_anchor_15" not in tag:
            lb_entries.extend(
                project_erb_layer_b_subsets(
                    generations_jsonl=gen_p,
                    run_tag=tag,
                    git_sha="hist",
                    git_branch="hist",
                    git_dirty=False,
                    recorded_at_utc=ts,
                    synthesis_model=synth_model,
                    layer_a_cache_tag=d.get("layer_a_cache_tag"),
                    dev50_ids=dev50_ids,
                    timing15_ids=t15_ids,
                    include_dev50_projection=(split_id == "dev150"),
                    repo_root=REPO_ROOT,
                )
            )
    for p in sorted(rep_dir.glob("official_*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        ov = d.get("overall") or {}
        n = int(ov.get("count") or ov.get("questions_scored") or 0)
        ans_name = Path(str(d.get("answers_file") or "")).name.lower()
        p_name = p.name.lower()
        if (
            "test350" in p_name
            or "test350" in ans_name
            or "_test_" in p_name
            or "_test_" in ans_name
            or "512k_test" in p_name
            or "512k_test" in ans_name
            or n >= 300
        ):
            split_id = "test350_blind"
        elif "dev50" in p_name or "dev50" in ans_name or n == 50:
            split_id = "dev50"
        else:
            split_id = "dev150"
        rubric: Any = "onyx_2stage" if "onyx" in p.name else "compact"
        tag = p.stem.removeprefix("official_eval_v2_").removeprefix("official_")
        lb_entries.append(
            BenchmarkLedgerEntry(
                entry_id=make_entry_id(
                    benchmark_id="erb_512k_layer_b",
                    split_id=split_id,
                    stage="layer_b_official",
                    rubric=rubric,
                    run_tag=tag,
                    entry_kind="direct_run",
                ),
                recorded_at_utc=_mtime_utc(p),
                run_tag=tag,
                entry_kind="direct_run",
                is_blind_holdout=(split_id == "test350_blind"),
                source_artifact=repo_relative_artifact(p, REPO_ROOT),
                benchmark_id="erb_512k_layer_b",
                split_id=split_id,
                stage="layer_b_official",
                rubric=rubric,
                total_queries=n or None,
                judge_model=str(d.get("judge_model_id") or "Gemma-4-26B-A4B"),
                overall_score=ov.get("overall_score"),
                correctness=ov.get("correctness")
                if ov.get("correctness") is not None
                else ov.get("answer_correctness"),
                completeness=ov.get("completeness")
                if ov.get("completeness") is not None
                else ov.get("answer_completeness"),
                cited_doc_recall=ov.get("doc_recall"),
                invalid_extra_docs=ov.get("invalid_extra_docs_avg"),
            )
        )
    if lb_entries:
        append_ledger_entries("erb_512k_layer_b", lb_entries, ledger_dir=ledger_dir)


def _backfill_multihop_and_suites(cache_dir: Path, reports_dir: Path, ledger_dir: Path) -> None:
    mh_rep_dir = cache_dir / "multihop_rag" / "reports"
    mh_entries: list[BenchmarkLedgerEntry] = []
    for p in (
        sorted(mh_rep_dir.glob("multihop_*_official_eval*.json")) if mh_rep_dir.is_dir() else []
    ):
        d = json.loads(p.read_text(encoding="utf-8"))
        ov = d.get("overall") or {}
        n = int(ov.get("count") or ov.get("questions_scored") or 0)
        split_id = (
            "mh_160_blind" if ("mh160" in p.name or "160" in p.name or n >= 100) else "mh_dev40"
        )
        rubric: Any = "compact" if "compact" in p.name else "onyx_2stage"
        tag = (
            p.stem.removeprefix("multihop_")
            .replace("_official_eval_compact", "")
            .replace("_official_eval", "")
        )
        mh_entries.append(
            BenchmarkLedgerEntry(
                entry_id=make_entry_id(
                    benchmark_id="multihop_rag",
                    split_id=split_id,
                    stage="e2e",
                    rubric=rubric,
                    run_tag=tag,
                    entry_kind="direct_run",
                ),
                recorded_at_utc=_mtime_utc(p),
                run_tag=tag,
                entry_kind="direct_run",
                is_blind_holdout=(split_id == "mh_160_blind"),
                source_artifact=repo_relative_artifact(p, REPO_ROOT),
                benchmark_id="multihop_rag",
                split_id=split_id,
                stage="e2e",
                rubric=rubric,
                total_queries=n or None,
                judge_model=str(d.get("judge_model_id") or "") or None,
                overall_score=ov.get("overall_score"),
                correctness=ov.get("correctness")
                if ov.get("correctness") is not None
                else ov.get("answer_correctness"),
                completeness=ov.get("completeness")
                if ov.get("completeness") is not None
                else ov.get("answer_completeness"),
                cited_doc_recall=ov.get("doc_recall"),
                invalid_extra_docs=ov.get("invalid_extra_docs_avg"),
                fallbacks=ov.get("extractive_fallbacks"),
            )
        )
    if mh_entries:
        append_ledger_entries("multihop_rag", mh_entries, ledger_dir=ledger_dir)

    suite_specs = (
        (
            "m6_pg17",
            "m6_eval_report.json",
            "PG17 6-gate eval (Sufficiency 100%, Recall@5 100%, RBAC 22/22, PI 22/22)",
        ),
        (
            "wiki_10k",
            "enterprise_wiki_10k_qualification.json",
            "10K Enterprise Wiki (noise 12/12, v3 27/27, conflict 10/10, RBAC 12/12)",
        ),
        (
            "polyglot_50repo",
            "polyglot_unseen_v2_benchmark.json",
            "50-repo polyglot scale (Recall@5 59/60 = 98.33%, 92.66% token savings)",
        ),
        (
            "unseen_30pr",
            "unseen_repo_ab_report.json",
            "30-PR unseen repo A/B (File & Symbol Recall@5 30/30, 81.96% token savings)",
        ),
        (
            "de_holdout_40",
            "data_engineering_scout_benchmark.json",
            "Data engineering holdout (Recall@5 37/40 = 92.50%, 99.81% token savings)",
        ),
        (
            "m7_rslora_metal",
            "m7_qlora_benchmark_report.json",
            "Empirical Metal GPU M7 rsLoRA (schema 100%, Recall@5 100%, 67.67 tok/s)",
        ),
    )
    suite_entries: list[BenchmarkLedgerEntry] = []
    for split_id, fname, notes in suite_specs:
        p = reports_dir / fname
        if p.is_file():
            suite_entries.append(
                BenchmarkLedgerEntry(
                    entry_id=make_entry_id(
                        benchmark_id="core_and_domain_suites",
                        split_id=split_id,
                        stage="e2e",
                        rubric="suite_gate",
                        run_tag=p.stem,
                        entry_kind="direct_run",
                    ),
                    recorded_at_utc=_mtime_utc(p),
                    run_tag=p.stem,
                    source_artifact=repo_relative_artifact(p, REPO_ROOT),
                    benchmark_id="core_and_domain_suites",
                    split_id=split_id,
                    stage="e2e",
                    rubric="suite_gate",
                    notes=notes,
                )
            )
    if suite_entries:
        append_ledger_entries("core_and_domain_suites", suite_entries, ledger_dir=ledger_dir)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Benchmark ledger backfill & summary CLI.")
    sub = parser.add_subparsers(dest="cmd", required=True)
    bf = sub.add_parser("backfill", help="Backfill ledgers from historical JSON/JSONL artifacts.")
    bf.add_argument(
        "--cache-dir", type=Path, default=REPO_ROOT / ".cache" / "context_scout" / "benchmarks"
    )
    bf.add_argument("--reports-dir", type=Path, default=REPO_ROOT / "reports")
    bf.add_argument("--ledger-dir", type=Path, default=REPO_ROOT / "reports" / "benchmarks")

    sm = sub.add_parser("summary", help="Print entry counts per ledger and split.")
    sm.add_argument("--ledger-dir", type=Path, default=REPO_ROOT / "reports" / "benchmarks")
    args = parser.parse_args(argv)

    if args.cmd == "backfill":
        _backfill_erb(args.cache_dir, args.ledger_dir)
        _backfill_multihop_and_suites(args.cache_dir, args.reports_dir, args.ledger_dir)
        print(f"[LEDGER] Backfilled ledgers into {args.ledger_dir}")
        return 0
    for fam in LEDGER_FILES:
        entries = load_ledger_entries(args.ledger_dir / f"{fam}.jsonl")
        print(f"{fam}: {len(entries)} entries")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
