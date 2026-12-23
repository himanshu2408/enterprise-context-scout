"""Paired bootstrap statistical gate, dual-rubric check, and programmatic holdout fuse."""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from context_scout.evals.benchmark_run_ledger import (
    BenchmarkLedgerEntry,
    load_ledger_entries,
    resolve_ledger_dir,
)
from context_scout.evals.enterprise_rag_bench.fast_loop_subsets import (
    normalize_lora_adapter_path,
)

DEFAULT_BOOTSTRAP_RESAMPLES = 10_000
DEFAULT_BOOTSTRAP_CI_LEVEL = 0.95
PASSING_LEDGER_VERDICTS: frozenset[str] = frozenset({"PROMOTED", "PASS_GATE"})
BLOCKING_LEDGER_VERDICTS: frozenset[str] = frozenset({"REJECTED", "HOLD_GATE"})


class HoldoutFuseError(RuntimeError):
    """Raised when sealed holdouts (Test-350 / MH-160) are invoked before Dev gates pass."""


@dataclass(frozen=True)
class PairedBootstrapResult:
    """Paired bootstrap confidence interval over per-query score deltas."""

    n_pairs: int
    n_resamples: int
    ci_level: float
    baseline_mean: float
    candidate_mean: float
    mean_delta: float
    ci_low: float
    ci_high: float
    p_non_positive: float
    wins: int
    losses: int
    ties: int

    def to_dict(self) -> dict[str, Any]:
        """Serializes bootstrap metrics to a JSON-safe dictionary."""
        return asdict(self)


@dataclass(frozen=True)
class DualRubricGateResult:
    """Outcome of dual-rubric (onyx_2stage + stage0_fact) & false-abstention gate."""

    passed: bool
    reasons: tuple[str, ...]
    onyx_2stage: PairedBootstrapResult
    stage0_fact: PairedBootstrapResult
    baseline_fa_rate: float
    candidate_fa_rate: float
    fa_rate_delta: float
    baseline_fa_count: int
    candidate_fa_count: int
    answerable_count: int
    config_fingerprint: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serializes dual-rubric gate evaluation into a JSON-safe dictionary."""
        return {
            "passed": self.passed,
            "reasons": list(self.reasons),
            "onyx_2stage": self.onyx_2stage.to_dict(),
            "stage0_fact": self.stage0_fact.to_dict(),
            "baseline_fa_rate": self.baseline_fa_rate,
            "candidate_fa_rate": self.candidate_fa_rate,
            "fa_rate_delta": self.fa_rate_delta,
            "baseline_fa_count": self.baseline_fa_count,
            "candidate_fa_count": self.candidate_fa_count,
            "answerable_count": self.answerable_count,
            "config_fingerprint": self.config_fingerprint,
        }


def _align_paired_scores(
    baseline_scores: Mapping[str, float] | Sequence[float],
    candidate_scores: Mapping[str, float] | Sequence[float],
) -> tuple[np.ndarray, np.ndarray]:
    if isinstance(baseline_scores, Mapping) and isinstance(candidate_scores, Mapping):
        base_keys = set(baseline_scores.keys())
        cand_keys = set(candidate_scores.keys())
        if base_keys != cand_keys:
            missing_in_cand = sorted(base_keys - cand_keys)[:5]
            missing_in_base = sorted(cand_keys - base_keys)[:5]
            raise ValueError(
                "Paired score mappings must contain identical question_ids "
                f"(missing_in_cand={missing_in_cand}, missing_in_base={missing_in_base})."
            )
        keys = sorted(base_keys)
        if not keys:
            raise ValueError("Paired score mappings must be non-empty.")
        base_arr = np.asarray([float(baseline_scores[k]) for k in keys], dtype=np.float64)
        cand_arr = np.asarray([float(candidate_scores[k]) for k in keys], dtype=np.float64)
        return base_arr, cand_arr
    if isinstance(baseline_scores, Mapping) or isinstance(candidate_scores, Mapping):
        raise TypeError("baseline_scores and candidate_scores must both be mappings or sequences.")
    if len(baseline_scores) != len(candidate_scores) or not baseline_scores:
        raise ValueError("Paired score sequences must be non-empty and have equal length.")
    base_arr = np.asarray([float(x) for x in baseline_scores], dtype=np.float64)
    cand_arr = np.asarray([float(x) for x in candidate_scores], dtype=np.float64)
    return base_arr, cand_arr


def paired_bootstrap_ci(
    baseline_scores: Mapping[str, float] | Sequence[float],
    candidate_scores: Mapping[str, float] | Sequence[float],
    *,
    n_resamples: int = DEFAULT_BOOTSTRAP_RESAMPLES,
    ci_level: float = DEFAULT_BOOTSTRAP_CI_LEVEL,
    seed: int = 42,
) -> PairedBootstrapResult:
    """Computes 10,000-resample paired bootstrap CI over per-query deltas."""
    if n_resamples < 100:
        raise ValueError(f"n_resamples must be >= 100, got {n_resamples}")
    if not (0.0 < ci_level < 1.0):
        raise ValueError(f"ci_level must be in (0, 1), got {ci_level}")

    base_arr, cand_arr = _align_paired_scores(baseline_scores, candidate_scores)
    deltas = cand_arr - base_arr
    n_pairs = int(deltas.shape[0])

    rng = np.random.default_rng(seed)
    boot_means = np.empty(n_resamples, dtype=np.float64)
    chunk_size = 1000
    offset = 0
    while offset < n_resamples:
        cur = min(chunk_size, n_resamples - offset)
        idx = rng.integers(0, n_pairs, size=(cur, n_pairs))
        boot_means[offset : offset + cur] = deltas[idx].mean(axis=1)
        offset += cur

    alpha = (1.0 - ci_level) / 2.0
    ci_low = float(np.quantile(boot_means, alpha))
    ci_high = float(np.quantile(boot_means, 1.0 - alpha))
    p_non_pos = float(np.mean(boot_means <= 0.0))

    wins = int(np.sum(deltas > 1e-12))
    losses = int(np.sum(deltas < -1e-12))
    ties = n_pairs - wins - losses

    return PairedBootstrapResult(
        n_pairs=n_pairs,
        n_resamples=n_resamples,
        ci_level=ci_level,
        baseline_mean=round(float(base_arr.mean()), 6),
        candidate_mean=round(float(cand_arr.mean()), 6),
        mean_delta=round(float(deltas.mean()), 6),
        ci_low=round(ci_low, 6),
        ci_high=round(ci_high, 6),
        p_non_positive=round(p_non_pos, 6),
        wins=wins,
        losses=losses,
        ties=ties,
    )


def compute_false_abstention_rate(rows: Sequence[Mapping[str, Any]]) -> tuple[float, int, int]:
    """Computes (fa_rate, fa_count, answerable_count) across answerable questions."""
    answerable = [r for r in rows if not bool(r.get("expected_abstain", False))]
    if not answerable:
        return 0.0, 0, 0
    fa_count = sum(1 for r in answerable if bool(r.get("abstained", False)))
    return round(fa_count / len(answerable), 6), fa_count, len(answerable)


def load_onyx_2stage_scores(
    official_eval_json: Path,
) -> tuple[dict[str, float], list[dict[str, Any]]]:
    """Loads per-question overall scores and rows from an official_eval JSON artifact."""
    payload = json.loads(official_eval_json.read_text(encoding="utf-8"))
    per_q = list(payload.get("per_question") or [])
    scores = {
        str(row["question_id"]): float(row["overall"])
        for row in per_q
        if str(row.get("question_id") or "").strip()
    }
    return scores, per_q


def load_stage0_fact_scores(
    generations_jsonl: Path,
) -> tuple[dict[str, float], list[dict[str, Any]]]:
    """Loads per-query Stage-0 overall scores (answer_correct * completeness) from JSONL."""
    rows = [
        json.loads(line)
        for line in generations_jsonl.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    scores = {
        str(r.get("query_id") or r.get("question_id")): round(
            float(r["answer_correct"]) * float(r["completeness"]), 6
        )
        for r in rows
        if str(r.get("query_id") or r.get("question_id") or "").strip()
    }
    return scores, rows


def evaluate_dual_rubric_stat_gate(
    *,
    baseline_onyx_scores: Mapping[str, float],
    candidate_onyx_scores: Mapping[str, float],
    baseline_stage0_scores: Mapping[str, float],
    candidate_stage0_scores: Mapping[str, float],
    baseline_rows: Sequence[Mapping[str, Any]],
    candidate_rows: Sequence[Mapping[str, Any]],
    n_resamples: int = DEFAULT_BOOTSTRAP_RESAMPLES,
    ci_level: float = DEFAULT_BOOTSTRAP_CI_LEVEL,
    min_mean_delta: float = 0.0,
    min_ci_low: float = 0.0,
    max_fa_regression: float = 0.0,
    seed: int = 42,
    config_fingerprint: str | None = None,
) -> DualRubricGateResult:
    """Enforces 10k paired bootstrap CI across BOTH onyx_2stage & stage0_fact + FA<=baseline."""
    onyx_ci = paired_bootstrap_ci(
        baseline_onyx_scores,
        candidate_onyx_scores,
        n_resamples=n_resamples,
        ci_level=ci_level,
        seed=seed,
    )
    stage0_ci = paired_bootstrap_ci(
        baseline_stage0_scores,
        candidate_stage0_scores,
        n_resamples=n_resamples,
        ci_level=ci_level,
        seed=seed,
    )
    base_fa_rate, base_fa_cnt, base_ans_cnt = compute_false_abstention_rate(baseline_rows)
    cand_fa_rate, cand_fa_cnt, cand_ans_cnt = compute_false_abstention_rate(candidate_rows)
    fa_delta = round(cand_fa_rate - base_fa_rate, 6)

    reasons: list[str] = []
    if onyx_ci.mean_delta < min_mean_delta or onyx_ci.ci_low < min_ci_low:
        reasons.append(
            f"onyx_2stage gate failed: delta={onyx_ci.mean_delta:+.4f}, "
            f"CI95=[{onyx_ci.ci_low:+.4f}, {onyx_ci.ci_high:+.4f}] "
            f"(required mean>={min_mean_delta:+.4f}, ci_low>={min_ci_low:+.4f})."
        )
    if stage0_ci.mean_delta < min_mean_delta or stage0_ci.ci_low < min_ci_low:
        reasons.append(
            f"stage0_fact gate failed: delta={stage0_ci.mean_delta:+.4f}, "
            f"CI95=[{stage0_ci.ci_low:+.4f}, {stage0_ci.ci_high:+.4f}] "
            f"(required mean>={min_mean_delta:+.4f}, ci_low>={min_ci_low:+.4f})."
        )
    if fa_delta > max_fa_regression + 1e-9:
        reasons.append(
            f"false_abstention_rate regressed: baseline={base_fa_rate:.4f} ({base_fa_cnt}/"
            f"{base_ans_cnt}), candidate={cand_fa_rate:.4f} ({cand_fa_cnt}/{cand_ans_cnt}), "
            f"delta={fa_delta:+.4f} > max_fa_regression={max_fa_regression:+.4f}."
        )

    return DualRubricGateResult(
        passed=not reasons,
        reasons=tuple(reasons),
        onyx_2stage=onyx_ci,
        stage0_fact=stage0_ci,
        baseline_fa_rate=base_fa_rate,
        candidate_fa_rate=cand_fa_rate,
        fa_rate_delta=fa_delta,
        baseline_fa_count=base_fa_cnt,
        candidate_fa_count=cand_fa_cnt,
        answerable_count=max(base_ans_cnt, cand_ans_cnt),
        config_fingerprint=config_fingerprint,
    )


def compute_active_config_fingerprint(
    *,
    model_id: str,
    lora_path: str | None = None,
    reranker_config: str | None = None,
) -> str:
    """Computes split-agnostic SHA-256 fingerprint for matching Dev gates to holdout runs."""
    norm_lora, _ = normalize_lora_adapter_path(lora_path)
    payload = json.dumps(
        {
            "model_id": str(model_id or "").strip(),
            "lora_path": norm_lora,
            "reranker_config": str(reranker_config or "").strip(),
        },
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def _receipts_path(ledger_dir: Path) -> Path:
    return ledger_dir / "stat_gate_receipts.jsonl"


def record_dev_gate_pass(
    *,
    split_id: str,
    config_fingerprint: str,
    gate_result: DualRubricGateResult | None = None,
    run_tag: str = "",
    ledger_dir: Path | None = None,
) -> Path:
    """Records a verified Dev-150 or MH-Dev40 gate receipt for config_fingerprint."""
    if split_id not in {"dev150", "mh_dev40"}:
        raise ValueError(f"Dev gate receipts are only valid for dev150/mh_dev40, got {split_id!r}.")
    if gate_result is not None and not gate_result.passed:
        raise ValueError("Refusing to record passing Dev gate receipt for a failing gate_result.")
    target_dir = resolve_ledger_dir(ledger_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    r_path = _receipts_path(target_dir)
    rec = {
        "split_id": split_id,
        "config_fingerprint": str(config_fingerprint).strip(),
        "run_tag": run_tag,
        "passed": True,
        "recorded_at_utc": datetime.now(UTC).isoformat(),
        "gate": gate_result.to_dict() if gate_result is not None else None,
    }
    with r_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return r_path


def _entry_matches_fingerprint(entry: BenchmarkLedgerEntry, fp: str) -> bool:
    if not fp:
        return False
    for field_val in (entry.notes, entry.what_and_why, entry.run_tag):
        if field_val and fp in field_val:
            return True
    art_path = Path(entry.source_artifact)
    if art_path.is_file():
        try:
            if art_path.suffix == ".jsonl":
                for line in art_path.read_text(encoding="utf-8").splitlines()[:20]:
                    if line.strip() and fp in line:
                        return True
            else:
                text = art_path.read_text(encoding="utf-8")
                if fp in text:
                    return True
        except OSError:
            return False
    return False


def _has_passing_split_gate(
    *,
    entries: Sequence[BenchmarkLedgerEntry],
    receipts: Sequence[Mapping[str, Any]],
    split_id: str,
    config_fingerprint: str,
    canary_regression_check: bool,
) -> tuple[bool, str]:
    split_entries = [e for e in entries if e.split_id == split_id]
    split_receipts = [r for r in receipts if r.get("split_id") == split_id and r.get("passed")]
    passing_entries = [
        e for e in split_entries if str(e.verdict or "").upper() in PASSING_LEDGER_VERDICTS
    ]
    if not passing_entries and not split_receipts:
        return False, f"no passing {split_id} ledger entry (verdict in PROMOTED/PASS_GATE)"

    fp_receipts = [
        r
        for r in split_receipts
        if str(r.get("config_fingerprint") or "").strip() == config_fingerprint
    ]
    fp_entries = [e for e in split_entries if _entry_matches_fingerprint(e, config_fingerprint)]
    if fp_entries and str(fp_entries[-1].verdict or "").upper() in BLOCKING_LEDGER_VERDICTS:
        return (
            False,
            f"latest {split_id} entry for {config_fingerprint} is {fp_entries[-1].verdict}",
        )

    fp_passing = [e for e in fp_entries if str(e.verdict or "").upper() in PASSING_LEDGER_VERDICTS]
    if fp_passing or fp_receipts:
        return True, f"matched {split_id} passing gate for {config_fingerprint}"

    if canary_regression_check:
        # Canary regression check still requires Dev gates to have passed overall.
        if (
            split_entries
            and str(split_entries[-1].verdict or "").upper() in BLOCKING_LEDGER_VERDICTS
        ):
            return False, f"latest {split_id} ledger verdict is {split_entries[-1].verdict}"
        return True, f"canary_regression_check allowed after passing {split_id} gate"

    return (
        False,
        f"{split_id} has no passing ledger entry matching "
        f"config_fingerprint={config_fingerprint!r}",
    )


def assert_holdout_unlocked(
    *,
    target_split: str,
    config_fingerprint: str,
    ledger_dir: Path | None = None,
    canary_regression_check: bool = False,
) -> dict[str, Any]:
    """Fail-closed holdout fuse blocking Test-350 / MH-160 unless Dev-150 & MH-Dev40 pass."""
    norm_split = str(target_split or "").strip().lower()
    if norm_split not in {"test", "test350_blind", "full", "mh_160_blind"}:
        return {"unlocked": True, "target_split": target_split, "reason": "non_holdout_split"}

    target_dir = resolve_ledger_dir(ledger_dir)
    erb_entries = load_ledger_entries(target_dir / "erb_512k_layer_a.jsonl") + load_ledger_entries(
        target_dir / "erb_512k_layer_b.jsonl"
    )
    mh_entries = load_ledger_entries(target_dir / "multihop_rag.jsonl")
    receipts: list[dict[str, Any]] = []
    r_path = _receipts_path(target_dir)
    if r_path.is_file():
        receipts = [
            json.loads(line)
            for line in r_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]

    ok_dev150, msg_dev150 = _has_passing_split_gate(
        entries=erb_entries,
        receipts=receipts,
        split_id="dev150",
        config_fingerprint=config_fingerprint,
        canary_regression_check=canary_regression_check,
    )
    ok_mh40, msg_mh40 = _has_passing_split_gate(
        entries=mh_entries,
        receipts=receipts,
        split_id="mh_dev40",
        config_fingerprint=config_fingerprint,
        canary_regression_check=canary_regression_check,
    )
    if not (ok_dev150 and ok_mh40):
        raise HoldoutFuseError(
            f"Holdout fuse blocked {target_split!r} for config_fingerprint={config_fingerprint!r}: "
            f"Dev-150=({msg_dev150}); MH-Dev40=({msg_mh40}). "
            "Pass Dev-150 and MH-Dev40 gates for this config_fingerprint first, "
            "or pass --canary-regression-check after Dev gates pass."
        )
    return {
        "unlocked": True,
        "target_split": target_split,
        "config_fingerprint": config_fingerprint,
        "canary_regression_check": canary_regression_check,
        "dev150": msg_dev150,
        "mh_dev40": msg_mh40,
    }


def resolve_active_config_fingerprint(
    *,
    model_id: str | None = None,
    lora_path: str | None = None,
    reranker_config: str | None = None,
) -> str:
    """Resolves canonical split-agnostic config_fingerprint from explicit args + env."""
    eff_model = (
        str(model_id or "").strip()
        or os.environ.get("SCOUT_BENCH_BASE_MODEL_ID", "").strip()
        or "mlx-community/Qwen3.8-27B-4bit"
    )
    eff_reranker = (
        str(reranker_config or "").strip()
        or os.environ.get("SCOUT_RERANKER_STAGE2_MODEL_ID", "").strip()
        or os.environ.get("SCOUT_RERANKER_STAGE1_MODEL_ID", "").strip()
        or os.environ.get("SCOUT_RERANKER_MODEL_ID", "").strip()
        or "BAAI/bge-reranker-v2-m3"
    )
    return compute_active_config_fingerprint(
        model_id=eff_model,
        lora_path=lora_path,
        reranker_config=eff_reranker,
    )


def enforce_holdout_fuse(
    *,
    target_split: str,
    model_id: str | None = None,
    lora_path: str | None = None,
    reranker_config: str | None = None,
    canary_regression_check: bool = False,
    ledger_dir: Path | None = None,
) -> str:
    """Resolves active config_fingerprint and enforces holdout fuse on sealed splits."""
    fp = resolve_active_config_fingerprint(
        model_id=model_id,
        lora_path=lora_path,
        reranker_config=reranker_config,
    )
    assert_holdout_unlocked(
        target_split=target_split,
        config_fingerprint=fp,
        ledger_dir=ledger_dir,
        canary_regression_check=canary_regression_check,
    )
    return fp
