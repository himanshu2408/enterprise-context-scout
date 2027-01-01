#!/usr/bin/env python3
"""Backfill and inspect append-only per-benchmark ledgers under reports/benchmarks/."""

from __future__ import annotations

import argparse
import json
import re
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from context_scout.evals.benchmark_run_ledger import (
    LEDGER_FILES,
    BenchmarkFamily,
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


def _append_backfill_entries(
    family: BenchmarkFamily,
    entries: list[BenchmarkLedgerEntry],
    *,
    ledger_dir: Path,
) -> None:
    """Appends only unseen entry_ids so backfill preserves live-recorded provenance."""
    if not entries:
        return
    existing_ids = {e.entry_id for e in load_ledger_entries(ledger_dir / f"{family}.jsonl")}
    deduped: dict[str, BenchmarkLedgerEntry] = {}
    for entry in entries:
        if entry.entry_id in existing_ids:
            continue
        prior = deduped.get(entry.entry_id)
        if prior is not None and prior.git_sha != entry.git_sha:
            raise ValueError(
                f"backfill batch has conflicting git_sha for {entry.entry_id!r}: "
                f"{prior.git_sha!r} vs {entry.git_sha!r}"
            )
        if prior is None or entry.recorded_at_utc >= prior.recorded_at_utc:
            deduped[entry.entry_id] = entry
    if deduped:
        append_ledger_entries(family, list(deduped.values()), ledger_dir=ledger_dir)


def _pct(vals: list[float], q: float) -> float | None:
    if not vals:
        return None
    s = sorted(vals)
    return round(float(s[int(q * (len(s) - 1))]), 2)


_HIST_RULES: tuple[tuple[str, str, str, bool, str, str, str, str], ...] = (
    # (prefix_or_substr, sha, branch, dirty, git_tag, pr_or_mr, verdict, what_and_why)
    (
        "unseen_repo_ab_report",
        "43b1c463",
        "main",
        False,
        "v1.0.0",
        "PR #54",
        "PROMOTED",
        "30-PR unseen httpx/click A/B (File & Symbol Recall@5 30/30, 81.96% token savings)",
    ),
    (
        "polyglot_code_scout_benchmark",
        "43b1c463",
        "main",
        False,
        "v1.0.0",
        "PR #54",
        "PROMOTED",
        "50-repo polyglot scale (Recall@5 59/60 = 98.33%, 92.66% token savings)",
    ),
    (
        "data_engineering_scout_benchmark",
        "43b1c463",
        "main",
        False,
        "v1.0.0",
        "PR #54",
        "PROMOTED",
        "Data engineering holdout (Recall@5 37/40 = 92.50%, 99.81% token savings)",
    ),
    (
        "m6_eval_report",
        "fb086003",
        "main",
        False,
        "v1.1.1",
        "PR #86",
        "PROMOTED",
        "PG17 6-gate eval (Sufficiency 100%, Recall@5 100%, RBAC 22/22, PI 22/22)",
    ),
    (
        "m7_qlora_benchmark_report",
        "fb086003",
        "main",
        False,
        "v1.1.1",
        "PR #86",
        "PROMOTED",
        "Empirical Metal GPU M7 rsLoRA (schema 100%, Recall@5 100%, 67.67 tok/s)",
    ),
    (
        "enterprise_wiki_10k_qualification",
        "dca56044",
        "main",
        False,
        "v1.1.1+",
        "PR #90",
        "PROMOTED",
        "10K Enterprise Wiki (noise 12/12, v3 27/27, conflict 10/10, RBAC 12/12)",
    ),
    (
        "tier1a_clean_dev150",
        "f4055f8e",
        "feat/tier1a-zero-reindex",
        False,
        "v1.1.1+",
        "Tier-1A",
        "PROMOTED",
        "Clean Tier-1A (0-eviction Qwen3.8 + Top-40 enum + 1-shot HyDE + bucket interleave)",
    ),
    (
        "tier1a_gaprestore_dev150",
        "f4055f8e",
        "feat/tier1a-zero-reindex",
        False,
        "v1.1.1+",
        "Tier-1A",
        "REJECTED",
        "1-shot analyze_gaps_with_llm <0.74 restore (79.11% R@10 < 79.73% clean; reverted)",
    ),
    (
        "tier1a_optb_dev50",
        "f4055f8e",
        "feat/tier1a-zero-reindex",
        False,
        "v1.1.1+",
        "Tier-1A",
        "PASS_GATE",
        "Option B Hop-2 HyDE lexical anchor + min_rrf + Qwen3.8 helper (0 fail, 87.70% R@20)",
    ),
    (
        "tier1a_optb_dev150",
        "f4055f8e",
        "feat/tier1a-zero-reindex",
        False,
        "v1.1.1+",
        "Tier-1A",
        "HOLD_GATE",
        "Option B Dev-150 Layer A (78.43% R@10, 0 fail; held -2.07pp vs 80.50% PR-B gate)",
    ),
    (
        "tier1a_dev50",
        "f4055f8e",
        "feat/tier1a-zero-reindex",
        False,
        "v1.1.1+",
        "Tier-1A",
        "PROMOTED",
        "Tier-1A Dynamic Context Pruning (26k/38k/46k): +1.85pp onyx_2stage & 2.53x faster TTFT",
    ),
    (
        "tier1a_dev150",
        "f4055f8e",
        "feat/tier1a-zero-reindex",
        False,
        "v1.1.1+",
        "Tier-1A",
        "HOLD_GATE",
        "Initial Tier-1A Dev-150 Layer A; paused (-2.78pp vs 80.50% gate) on Hop-2 HyDE loss",
    ),
    (
        "tier1a_v",
        "f4055f8e",
        "feat/tier1a-zero-reindex",
        False,
        "v1.1.1+",
        "Tier-1A",
        "ABLATION",
        "Intermediate Tier-1A Hop-2/3 retrieval ablation superseded by tier1a_clean_dev150",
    ),
    (
        "timing_anchor_15",
        "65574188",
        "main",
        False,
        "v1.1.1+",
        "PR #135",
        "BASELINE",
        "15-query Dev-50 MLX latency/TTFT/tok-per-sec timing anchor baseline",
    ),
    (
        "qwen35_a3b",
        "65574188",
        "main",
        False,
        "v1.1.1+",
        "PR #135",
        "REJECTED",
        "Dev-50 fast MoE shootout on pipeshub_v1 -> NO-GO (-8.56pp Stage-0 vs Qwen3.8-27B)",
    ),
    (
        "gpt_oss_20b",
        "65574188",
        "main",
        False,
        "v1.1.1+",
        "PR #135",
        "REJECTED",
        "Dev-50 fast MoE shootout on pipeshub_v1 -> NO-GO (-21.46pp Stage-0 vs Qwen3.8-27B)",
    ),
    (
        "prd_",
        "46d72880",
        "main",
        False,
        "v1.1.1+",
        "PR #131 (PR-D)",
        "PROMOTED",
        "PR-D ECS-307 same-entity supersession, Ubuntu CI & post-GA scorecard sync",
    ),
    (
        "prc_",
        "1c7d3ba2",
        "main",
        False,
        "v1.1.1+",
        "PR #130 (PR-C)",
        "PROMOTED",
        "PR-C multi-doc promotion, hit-ordinal hydration & metadata timestamps",
    ),
    (
        "prb_dev150_fts_only_v5",
        "def72c29",
        "main",
        False,
        "v1.1.1+",
        "PR #129 (PR-B)",
        "PROMOTED",
        "PR-B Quorum Anchor-Conjunction FTS + 0030 LEAKPROOF arrayoverlap (HEAD winner)",
    ),
    (
        "prb_dev150_fts_only",
        "def72c29",
        "main",
        False,
        "v1.1.1+",
        "PR #129 (PR-B)",
        "ABLATION",
        "PR-B Quorum Anchor-Conjunction PG17 FTS ablation iteration",
    ),
    (
        "prb_dev150_qwen3_rr_06b",
        "def72c29",
        "main",
        False,
        "v1.1.1+",
        "PR #129 (PR-B)",
        "ABLATION",
        "PR-B 4-bit MLX Qwen3-Reranker-0.6B cascade trial (v1 prompt bug -> v2 fixed)",
    ),
    (
        "pra_dev150_26b_gap",
        "423dfbac",
        "main",
        False,
        "v1.1.1+",
        "PR #128 (PR-A)",
        "PROMOTED",
        "PR-A stateless KV bypass & 26B gap-planner routing (+2.13pp vs E4B)",
    ),
    (
        "pra_dev150_",
        "423dfbac",
        "main",
        False,
        "v1.1.1+",
        "PR #128 (PR-A)",
        "ABLATION",
        "PR-A lazy mlx_lm init, stateless KV bypass & E4B gap-planner check",
    ),
    (
        "v120_final_",
        "57b09284",
        "main",
        False,
        "v1.1.1+",
        "PR #126/#127",
        "SEALED_HOLDOUT",
        "Frozen 57b09284 post-PR-5 SSE/KV-cache $0 qualification (blind Test-350 / MH)",
    ),
    (
        "pr6_",
        "57b09284",
        "feat/pr6-metadata-prefix",
        False,
        "v1.1.1+",
        "PR-6 (exp)",
        "ABLATION",
        "Experimental metadata-prefix & entity-graph branch vs no-LLM restore check",
    ),
    (
        "pr4_v2_",
        "9ccfd40f",
        "main",
        False,
        "v1.1.1+",
        "PR #125 (PR-4)",
        "PROMOTED",
        "PR-4 adaptive 14-doc synthesis, fuzzy citation repair & suffix JSON repair",
    ),
    (
        "pr4_",
        "9ccfd40f",
        "main",
        False,
        "v1.1.1+",
        "PR #125 (PR-4)",
        "ABLATION",
        "PR-4 adaptive synthesis initial iteration before v2 citation repair",
    ),
    (
        "pr3_dev150_v4",
        "67ee397c",
        "main",
        False,
        "v1.1.1+",
        "PR #124 (PR-3)",
        "PROMOTED",
        "PR-3 confidence-gated selective multi-hop & typed PG17 RLS search tools (v4)",
    ),
    (
        "pr3_dev150_",
        "67ee397c",
        "main",
        False,
        "v1.1.1+",
        "PR #124 (PR-3)",
        "ABLATION",
        "PR-3 selective multi-hop ablation iterations",
    ),
    (
        "pr2_dev150_",
        "2ad63e73",
        "main",
        False,
        "v1.1.1+",
        "PR #123 (PR-2)",
        "ABLATION",
        "PR-2 Pool-200 diversity/pinning & rerank pool cap sweep (96/128/180)",
    ),
    (
        "pr1_head_dev150",
        "33ea9a2c",
        "main",
        False,
        "v1.1.1+",
        "PR #122 (PR-1)",
        "BASELINE",
        "PR-1 Onyx 2-stage evaluator parity, bench_db pooling & citation/JSON floor fixes",
    ),
    (
        "pipeshub_v1_gemma4",
        "e83d14eb",
        "main",
        False,
        "v1.1.1+",
        "PR #104",
        "ABLATION",
        "Gemma-4-26B-A4B (3.8B active) synthesis comparison on pipeshub_v1 cache",
    ),
    (
        "pipeshub_v1",
        "e83d14eb",
        "main",
        False,
        "v1.1.1+",
        "PR #104",
        "PROMOTED",
        "Source-modality routing, stratified rerank pool & adaptive hydration",
    ),
    (
        "ablate_",
        "e83d14eb",
        "main",
        False,
        "v1.1.1+",
        "PR #104",
        "ABLATION",
        "LLM vs no-LLM gap-planner & gate ablation on 512k Dev-50/150",
    ),
    (
        "devfull_concise",
        "e83d14eb",
        "main",
        False,
        "v1.1.1+",
        "PR #104",
        "ABLATION",
        "Concise synthesis prompt ablation on ablate_nollm_devfull Layer A cache",
    ),
    (
        "nollm_gatefix",
        "e83d14eb",
        "main",
        False,
        "v1.1.1+",
        "PR #104",
        "ABLATION",
        "No-LLM confidence gate fix check on blind Test-350",
    ),
    (
        "fulldoc_v4",
        "5965a817",
        "main",
        False,
        "v1.1.1+",
        "PR #102",
        "PROMOTED",
        "Full-document envelope hydration + Qwen3.8-27B-4bit BYO & Gemma-4 judge",
    ),
    (
        "pr91_iter1",
        "473e4567",
        "main",
        False,
        "v1.1.1+",
        "PR #101",
        "REJECTED",
        "Initial bounded-LLM agentic iteration (0% recall bug before GIN fix)",
    ),
    (
        "pr91_",
        "473e4567",
        "main",
        False,
        "v1.1.1+",
        "PR #101",
        "ABLATION",
        "Bounded-LLM AgenticDocRetriever + MATERIALIZED GIN scan limit=3000",
    ),
    (
        "mapreduce_",
        "473e4567",
        "main",
        False,
        "v1.1.1+",
        "PR #101",
        "ABLATION",
        "Map-reduce vs full-doc synthesis & retrieval ablations on Dev-50",
    ),
    (
        "pr3_rslora",
        "dca56044",
        "main",
        False,
        "v1.1.1+",
        "PR #90",
        "REJECTED",
        "54-row prose rsLoRA+DPO; quarantined due to -10.0pp MultiHopRAG OOD drop",
    ),
    (
        "pr2_agentic",
        "371d9a25",
        "main",
        False,
        "v1.1.1+",
        "PR #89",
        "PROMOTED",
        "Tier-1 deterministic AgenticDocRetriever multi-hop recall + Onyx exporter",
    ),
    (
        "zeroshot",
        "9743c69c",
        "main",
        False,
        "v1.1.1+",
        "PR #88",
        "BASELINE",
        "512k (2.1M-chunk) zero-shot HNSW-only baseline before LEAKPROOF FTS",
    ),
)


def _resolve_historical_provenance(run_tag: str, iso_ts: str) -> dict[str, Any]:
    low = run_tag.lower()
    for pat, sha, branch, dirty, tag, pr, verdict, why in _HIST_RULES:
        if pat in low:
            eff_verdict = "PASS_GATE" if (pat == "v120_final_" and "mh40" in low) else verdict
            return {
                "git_sha": sha,
                "git_branch": branch,
                "git_dirty": dirty,
                "git_tag": tag,
                "pr_or_mr": pr,
                "verdict": eff_verdict,
                "what_and_why": why,
            }
    if low in {"dev", "test"} or "stage0" in low or low.startswith("layer_b_512k_"):
        return {
            "git_sha": "9743c69c",
            "git_branch": "main",
            "git_dirty": False,
            "git_tag": "v1.1.1+",
            "pr_or_mr": "PR #88",
            "verdict": "BASELINE",
            "what_and_why": "512k (2.1M-chunk) PG17 LEAKPROOF FTS + HNSW Stage-0 baseline",
        }
    try:
        out = subprocess.check_output(
            ["git", "log", "-1", f"--until={iso_ts}", "--format=%h|%s", "HEAD"],
            cwd=REPO_ROOT,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        if "|" in out:
            sha, subj = out.split("|", 1)
            pr_m = re.search(r"\(#(\d+)\)", subj)
            return {
                "git_sha": sha[:8],
                "git_branch": "main",
                "git_dirty": False,
                "git_tag": "v1.1.1+",
                "pr_or_mr": f"PR #{pr_m.group(1)}" if pr_m else "main",
                "verdict": None,
                "what_and_why": subj[:120],
            }
    except Exception:
        pass
    return {
        "git_sha": "unknown",
        "git_branch": "unknown",
        "git_dirty": False,
        "git_tag": None,
        "pr_or_mr": None,
        "verdict": None,
        "what_and_why": None,
    }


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
        prov = _resolve_historical_provenance(tag, ts)
        helper_m = (
            "mlx-community/Qwen3.8-27B-4bit"
            if ("tier1a_" in tag and tag not in {"tier1a_dev50", "tier1a_dev150"})
            else (
                "mlx-community/gemma-4-e4b-it-4bit"
                if "e4b" in tag
                else ("mlx-community/gemma-4-26b-a4b-it-4bit" if d.get("use_agentic_llm") else None)
            )
        )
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
                git_sha=prov["git_sha"],
                git_branch=prov["git_branch"],
                git_dirty=prov["git_dirty"],
                git_tag=prov["git_tag"],
                pr_or_mr=prov["pr_or_mr"],
                verdict=prov["verdict"],
                what_and_why=prov["what_and_why"],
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
                agentic_helper_model=helper_m,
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
                git_sha=prov["git_sha"],
                git_branch=prov["git_branch"],
                git_dirty=prov["git_dirty"],
                git_tag=prov["git_tag"],
                pr_or_mr=prov["pr_or_mr"],
                verdict=prov["verdict"],
                what_and_why=prov["what_and_why"],
                recorded_at_utc=ts,
                manifest_sha256=d.get("manifest_sha256"),
                reranker_config=rr,
                agentic_helper_model=helper_m,
                repo_root=REPO_ROOT,
            ):
                la_entries.append(proj)
    _append_backfill_entries("erb_512k_layer_a", la_entries, ledger_dir=ledger_dir)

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
        prov = _resolve_historical_provenance(tag, ts)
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
                git_sha=prov["git_sha"],
                git_branch=prov["git_branch"],
                git_dirty=prov["git_dirty"],
                git_tag=prov["git_tag"],
                pr_or_mr=prov["pr_or_mr"],
                verdict=prov["verdict"],
                what_and_why=prov["what_and_why"],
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
                    git_sha=prov["git_sha"],
                    git_branch=prov["git_branch"],
                    git_dirty=prov["git_dirty"],
                    git_tag=prov["git_tag"],
                    pr_or_mr=prov["pr_or_mr"],
                    verdict=prov["verdict"],
                    what_and_why=prov["what_and_why"],
                    recorded_at_utc=ts,
                    synthesis_model=synth_model,
                    layer_a_cache_tag=d.get("layer_a_cache_tag"),
                    dev50_ids=dev50_ids,
                    timing15_ids=t15_ids,
                    include_dev50_projection=(split_id == "dev150"),
                    repo_root=REPO_ROOT,
                )
            )
    lb_by_tag = {e.run_tag: e for e in lb_entries if e.entry_kind == "direct_run"}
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
        ts = _mtime_utc(p)
        prov = _resolve_historical_provenance(tag, ts)
        cand_tag = (
            Path(str(d.get("answers_file") or ""))
            .stem.removeprefix("answers_512k_dev_dev50_")
            .removeprefix("answers_512k_dev_")
            .removeprefix("answers_512k_test_")
        )
        comp = lb_by_tag.get(cand_tag)
        inferred_synth = (
            comp.synthesis_model
            if comp and comp.synthesis_model
            else (
                "Qwen3.8-27B-4bit"
                if "qwen38" in cand_tag or "v120_final" in cand_tag or "prc_" in cand_tag
                else (
                    "Qwen3.5-35B-A3B-4bit"
                    if "qwen35" in cand_tag
                    else (
                        "gpt-oss-20b-MXFP4-Q8"
                        if "gpt_oss" in cand_tag
                        else ("Gemma-4-26B-A4B" if "gemma4" in cand_tag else None)
                    )
                )
            )
        )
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
                recorded_at_utc=ts,
                git_sha=prov["git_sha"],
                git_branch=prov["git_branch"],
                git_dirty=prov["git_dirty"],
                git_tag=prov["git_tag"],
                pr_or_mr=prov["pr_or_mr"],
                verdict=prov["verdict"],
                what_and_why=prov["what_and_why"],
                run_tag=tag,
                entry_kind="direct_run",
                is_blind_holdout=(split_id == "test350_blind"),
                source_artifact=repo_relative_artifact(p, REPO_ROOT),
                benchmark_id="erb_512k_layer_b",
                split_id=split_id,
                stage="layer_b_official",
                rubric=rubric,
                total_queries=n or None,
                synthesis_model=inferred_synth,
                judge_model=str(d.get("judge_model_id") or "Gemma-4-26B-A4B"),
                layer_a_cache_tag=comp.layer_a_cache_tag if comp else None,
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
        if split_id == "dev150" and dev50_ids:
            pq_all = d.get("per_question") or []
            pq_50 = [x for x in pq_all if x.get("question_id") in set(dev50_ids)]
            if len(pq_50) == len(dev50_ids):
                n50 = len(pq_50)
                rec50 = [float(x["doc_recall"]) for x in pq_50 if x.get("doc_recall") is not None]
                ex50 = [
                    float(x["invalid_extra_docs"])
                    for x in pq_50
                    if x.get("invalid_extra_docs") is not None
                ]
                lb_entries.append(
                    BenchmarkLedgerEntry(
                        entry_id=make_entry_id(
                            benchmark_id="erb_512k_layer_b",
                            split_id="dev50",
                            stage="layer_b_official",
                            rubric=rubric,
                            run_tag=tag,
                            entry_kind="matched_subset_projection",
                        ),
                        recorded_at_utc=ts,
                        git_sha=prov["git_sha"],
                        git_branch=prov["git_branch"],
                        git_dirty=prov["git_dirty"],
                        git_tag=prov["git_tag"],
                        pr_or_mr=prov["pr_or_mr"],
                        verdict=prov["verdict"],
                        what_and_why=prov["what_and_why"],
                        run_tag=tag,
                        entry_kind="matched_subset_projection",
                        is_blind_holdout=False,
                        source_artifact=repo_relative_artifact(p, REPO_ROOT),
                        benchmark_id="erb_512k_layer_b",
                        split_id="dev50",
                        stage="layer_b_official",
                        rubric=rubric,
                        total_queries=n50,
                        synthesis_model=inferred_synth,
                        judge_model=str(d.get("judge_model_id") or "Gemma-4-26B-A4B"),
                        layer_a_cache_tag=comp.layer_a_cache_tag if comp else None,
                        overall_score=round(sum(float(x["overall"]) for x in pq_50) / n50, 6),
                        correctness=round(sum(int(x["correctness"]) for x in pq_50) / n50, 6),
                        completeness=round(sum(float(x["completeness"]) for x in pq_50) / n50, 6),
                        cited_doc_recall=(round(sum(rec50) / len(rec50), 6) if rec50 else None),
                        invalid_extra_docs=(round(sum(ex50) / len(ex50), 6) if ex50 else None),
                        notes=f"Matched Dev-50 ({n50}q) sliced from Dev-150 {tag}",
                    )
                )
    _append_backfill_entries("erb_512k_layer_b", lb_entries, ledger_dir=ledger_dir)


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
        ts = _mtime_utc(p)
        prov = _resolve_historical_provenance(tag, ts)
        la_path = mh_rep_dir / f"multihop_{tag}_layer_a.json"
        if not la_path.is_file() and tag == "prd_mh_dev40_qwen38":
            la_path = mh_rep_dir / "multihop_prc_mh_dev40_qwen38_layer_a.json"
        la_ov = (
            (json.loads(la_path.read_text(encoding="utf-8")).get("overall") or {})
            if la_path.is_file()
            else {}
        )
        synth_m = (
            "Qwen3.8-27B-4bit"
            if any(
                k in tag
                for k in ("qwen38", "fulldoc_v4", "pipeshub_v1", "v120_final", "prc_", "prd_")
            )
            else "Gemma-4-26B-A4B"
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
                recorded_at_utc=ts,
                git_sha=prov["git_sha"],
                git_branch=prov["git_branch"],
                git_dirty=prov["git_dirty"],
                git_tag=prov["git_tag"],
                pr_or_mr=prov["pr_or_mr"],
                verdict=prov["verdict"],
                what_and_why=prov["what_and_why"],
                run_tag=tag,
                entry_kind="direct_run",
                is_blind_holdout=(split_id == "mh_160_blind"),
                source_artifact=repo_relative_artifact(p, REPO_ROOT),
                benchmark_id="multihop_rag",
                split_id=split_id,
                stage="e2e",
                rubric=rubric,
                total_queries=n or None,
                synthesis_model=synth_m,
                judge_model=str(d.get("judge_model_id") or "") or None,
                lora_enabled=("rslora" in tag),
                r_at_10=la_ov.get("doc_recall_at_10"),
                r_at_20=la_ov.get("doc_recall_at_20"),
                overall_score=ov.get("overall_score"),
                correctness=ov.get("correctness")
                if ov.get("correctness") is not None
                else ov.get("answer_correctness"),
                completeness=ov.get("completeness")
                if ov.get("completeness") is not None
                else ov.get("answer_completeness"),
                cited_doc_recall=ov.get("doc_recall"),
                invalid_extra_docs=ov.get("invalid_extra_docs_avg"),
                acl_leaks=la_ov.get("cross_tenant_or_acl_leaks"),
                fallbacks=ov.get("extractive_fallbacks"),
            )
        )
    _append_backfill_entries("multihop_rag", mh_entries, ledger_dir=ledger_dir)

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
            "polyglot_code_scout_benchmark.json",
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
            ts = _mtime_utc(p)
            prov = _resolve_historical_provenance(p.stem, ts)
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
                    recorded_at_utc=ts,
                    git_sha=prov["git_sha"],
                    git_branch=prov["git_branch"],
                    git_dirty=prov["git_dirty"],
                    git_tag=prov["git_tag"],
                    pr_or_mr=prov["pr_or_mr"],
                    verdict=prov["verdict"],
                    what_and_why=prov["what_and_why"] or notes,
                    run_tag=p.stem,
                    source_artifact=repo_relative_artifact(p, REPO_ROOT),
                    benchmark_id="core_and_domain_suites",
                    split_id=split_id,
                    stage="e2e",
                    rubric="suite_gate",
                    notes=notes,
                )
            )
    _append_backfill_entries("core_and_domain_suites", suite_entries, ledger_dir=ledger_dir)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Benchmark ledger backfill & summary CLI.")
    sub = parser.add_subparsers(dest="cmd", required=True)
    bf = sub.add_parser("backfill", help="Backfill ledgers from historical JSON/JSONL artifacts.")
    bf.add_argument(
        "--cache-dir", type=Path, default=REPO_ROOT / ".cache" / "context_scout" / "benchmarks"
    )
    bf.add_argument("--reports-dir", type=Path, default=REPO_ROOT / "reports")
    bf.add_argument("--ledger-dir", type=Path, default=REPO_ROOT / "reports" / "benchmarks")
    bf.add_argument(
        "--rebuild",
        action="store_true",
        help="Clear existing ledger JSONL files before backfilling cleanly.",
    )

    sm = sub.add_parser("summary", help="Print entry counts per ledger and split.")
    sm.add_argument("--ledger-dir", type=Path, default=REPO_ROOT / "reports" / "benchmarks")
    args = parser.parse_args(argv)

    if args.cmd == "backfill":
        if args.rebuild:
            for fam in LEDGER_FILES:
                jf = args.ledger_dir / f"{fam}.jsonl"
                if jf.is_file():
                    jf.unlink()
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
