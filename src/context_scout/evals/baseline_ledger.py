"""10-Dimension Enterprise Baseline Schema, Diff Engine, and SLA Enforcement (ECS-195)."""

from __future__ import annotations

import json
import math
import os
import platform
import re
import subprocess
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Final, Literal

from pydantic import BaseModel, ConfigDict, Field

DirectionType = Literal["higher_better", "lower_better"]
ChangeVerdict = Literal["IMPROVED", "UNCHANGED", "MEASURED", "REGRESSED"]
BASELINE_INPUTS_REL_DIR: Final[Path] = Path(".cache") / "context_scout" / "baseline_inputs"
DimensionName = Literal[
    "quality_and_grounding",
    "security_and_governance",
    "latency_slas_ms",
    "concurrency_and_throughput",
    "finops_and_token_economics",
    "resource_and_container_footprint",
    "resilience_and_dr",
    "empirical_model_and_lora",
    "webui_and_ux",
    "engineering_and_supply_chain",
]

ALL_DIMENSIONS: Final[tuple[DimensionName, ...]] = (
    "quality_and_grounding",
    "security_and_governance",
    "latency_slas_ms",
    "concurrency_and_throughput",
    "finops_and_token_economics",
    "resource_and_container_footprint",
    "resilience_and_dr",
    "empirical_model_and_lora",
    "webui_and_ux",
    "engineering_and_supply_chain",
)

DIMENSION_TITLES: Final[dict[DimensionName, str]] = {
    "quality_and_grounding": "1. Quality & Grounding",
    "security_and_governance": "2. Security & Governance",
    "latency_slas_ms": "3. Latency SLAs (ms)",
    "concurrency_and_throughput": "4. Concurrency & Throughput",
    "finops_and_token_economics": "5. FinOps & Token Economics",
    "resource_and_container_footprint": "6. Resource & Container Footprint",
    "resilience_and_dr": "7. Resilience & Disaster Recovery",
    "empirical_model_and_lora": "8. Empirical Model & rsLoRA",
    "webui_and_ux": "9. Web-UI & UX",
    "engineering_and_supply_chain": "10. Engineering & Supply Chain",
}


class BaselineMetricValue(BaseModel):
    """Single numeric enterprise metric with optimization direction and optional hard SLA."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    value: float
    unit: str = Field(min_length=1)
    direction: DirectionType
    sla_bound: float | None = None
    description: str = ""
    measured: bool = True

    def passes_sla(self) -> bool:
        """Return True if value meets sla_bound (or no bound is configured / unmeasured)."""
        if not self.measured:
            return True
        if self.sla_bound is None:
            return True
        if not math.isfinite(self.value):
            return False
        if self.direction == "higher_better":
            return self.value >= self.sla_bound
        return self.value <= self.sla_bound


class HostHardwareProfile(BaseModel):
    """Host CPU/RAM/OS/DB/Metal metadata recorded alongside each baseline snapshot."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    os_platform: str
    cpu_arch: str
    cpu_brand: str
    logical_cores: int = Field(ge=1)
    total_ram_gib: float = Field(ge=0.0)
    python_version: str
    postgres_server_version: str
    mlx_version: str | None = None
    metal_gpu_available: bool = False


class EnterpriseBaselineSnapshot(BaseModel):
    """Versioned 10-dimension enterprise qualification baseline snapshot."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["1.0"] = "1.0"
    label: str = Field(min_length=1)
    app_version: str = Field(min_length=1)
    git_sha: str = Field(min_length=1)
    captured_at_utc: str = Field(min_length=1)
    host_profile: HostHardwareProfile
    metadata: dict[str, str | int | float | bool] = Field(default_factory=dict)
    dimensions: dict[DimensionName, dict[str, BaselineMetricValue]]

    def iter_metrics(self) -> list[tuple[DimensionName, str, BaselineMetricValue]]:
        rows: list[tuple[DimensionName, str, BaselineMetricValue]] = []
        for dim in ALL_DIMENSIONS:
            bucket = self.dimensions.get(dim, {})
            for metric_name, metric in bucket.items():
                rows.append((dim, metric_name, metric))
        return rows


class BaselineIndexEntry(BaseModel):
    """Single entry in reports/baselines/baseline_index.json."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    label: str
    app_version: str
    git_sha: str
    captured_at_utc: str
    snapshot_file: str
    sla_passed: bool


class BaselineIndex(BaseModel):
    """Longitudinal index tracking initial and subsequent enterprise baseline snapshots."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["1.0"] = "1.0"
    initial_label: str
    initial_path: str
    latest_label: str
    latest_path: str
    entries: list[BaselineIndexEntry] = Field(default_factory=list)


class MetricDiffRow(BaseModel):
    """Comparison row between a baseline snapshot and a target snapshot."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    dimension: DimensionName
    metric: str
    unit: str
    direction: DirectionType
    before: float | None
    after: float
    delta: float | None
    pct_change: float | None
    verdict: ChangeVerdict
    sla_bound: float | None
    sla_passed: bool
    after_measured: bool = True


def sanitize_baseline_label(label: str) -> str:
    """Normalizes a baseline label into a safe filename token."""
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", label.strip()).strip("_.")
    if not cleaned:
        raise ValueError(f"Invalid baseline label: {label!r}")
    return cleaned


def percentile_ms(samples_ms: Sequence[float], pct: float) -> float:
    """Computes linear-interpolated percentile in milliseconds."""
    if not samples_ms:
        return 0.0
    ordered = sorted(float(x) for x in samples_ms)
    if len(ordered) == 1:
        return round(ordered[0], 3)
    rank = (max(0.0, min(100.0, pct)) / 100.0) * (len(ordered) - 1)
    lo = math.floor(rank)
    hi = min(len(ordered) - 1, lo + 1)
    frac = rank - lo
    val = ordered[lo] + (ordered[hi] - ordered[lo]) * frac
    return round(val, 3)


def peak_process_rss_mib() -> float:
    """Returns current process peak RSS in MiB (handling macOS bytes vs Linux KiB)."""
    import resource

    raw_rss = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    if platform.system() == "Darwin":
        return round(raw_rss / (1024.0 * 1024.0), 2)
    return round(raw_rss / 1024.0, 2)


def detect_host_hardware_profile(postgres_server_version: str) -> HostHardwareProfile:
    """Collects authentic CPU, RAM, OS, Python, PG17, and MLX hardware metadata."""
    sys_name = platform.system()
    cpu_brand = platform.processor() or platform.machine()
    ram_bytes = 0
    if sys_name == "Darwin":
        try:
            cpu_brand = (
                subprocess.check_output(
                    ["sysctl", "-n", "machdep.cpu.brand_string"],
                    text=True,
                    stderr=subprocess.DEVNULL,
                    timeout=2,
                ).strip()
                or cpu_brand
            )
            mem_raw = subprocess.check_output(
                ["sysctl", "-n", "hw.memsize"],
                text=True,
                stderr=subprocess.DEVNULL,
                timeout=2,
            ).strip()
            if mem_raw.isdigit():
                ram_bytes = int(mem_raw)
        except (OSError, subprocess.SubprocessError):
            pass
    elif sys_name == "Linux":
        try:
            page_size = os.sysconf("SC_PAGE_SIZE")
            phys_pages = os.sysconf("SC_PHYS_PAGES")
            if page_size > 0 and phys_pages > 0:
                ram_bytes = int(page_size) * int(phys_pages)
        except (OSError, ValueError):
            pass

    mlx_version: str | None = None
    metal_ok = False
    try:
        import mlx.core as mx

        mlx_version = str(getattr(mx, "__version__", "unknown"))
        if hasattr(mx, "metal") and hasattr(mx.metal, "is_available"):
            metal_ok = bool(mx.metal.is_available())
        else:
            metal_ok = sys_name == "Darwin" and platform.machine() == "arm64"
    except ImportError:
        pass

    return HostHardwareProfile(
        os_platform=platform.platform(),
        cpu_arch=platform.machine(),
        cpu_brand=cpu_brand,
        logical_cores=max(1, int(os.cpu_count() or 1)),
        total_ram_gib=round(ram_bytes / (1024.0**3), 2) if ram_bytes > 0 else 0.0,
        python_version=platform.python_version(),
        postgres_server_version=postgres_server_version,
        mlx_version=mlx_version,
        metal_gpu_available=metal_ok,
    )


def enforce_snapshot_slas(
    snapshot: EnterpriseBaselineSnapshot,
    *,
    require_empirical_m7: bool = False,
    require_all_measured: bool = False,
) -> list[str]:
    """Validates every configured SLA bound and returns human-readable violation strings."""
    failures: list[str] = []
    for dim in ALL_DIMENSIONS:
        if dim not in snapshot.dimensions:
            failures.append(f"missing dimension: {dim}")
            continue
        for name, metric in snapshot.dimensions[dim].items():
            if require_all_measured and not metric.measured:
                failures.append(f"{dim}.{name} is unmeasured (measured=False)")
                continue
            if not metric.passes_sla():
                op = ">=" if metric.direction == "higher_better" else "<="
                failures.append(
                    f"{dim}.{name}={metric.value} {metric.unit} breached SLA "
                    f"({op} {metric.sla_bound})"
                )
    if require_empirical_m7:
        emp = snapshot.dimensions.get("empirical_model_and_lora", {}).get("is_empirical_metal_gpu")
        if emp is None or emp.value < 1.0:
            failures.append(
                "empirical_model_and_lora.is_empirical_metal_gpu < 1.0 "
                "(M7 report is not empirical Metal GPU)"
            )
    return failures


def compare_snapshots(
    before: EnterpriseBaselineSnapshot | None,
    after: EnterpriseBaselineSnapshot,
    *,
    tolerance: float = 1e-6,
) -> list[MetricDiffRow]:
    """Computes metric-by-metric delta, % change, and direction-aware improvement verdict."""
    rows: list[MetricDiffRow] = []
    before_emp = (
        before.dimensions.get("empirical_model_and_lora", {}).get("is_empirical_metal_gpu")
        if before is not None
        else None
    )
    after_emp = after.dimensions.get("empirical_model_and_lora", {}).get("is_empirical_metal_gpu")
    is_emp_transition = (
        before_emp is not None
        and after_emp is not None
        and before_emp.value < 0.5
        and after_emp.value >= 0.5
    )

    for dim in ALL_DIMENSIONS:
        after_bucket = after.dimensions.get(dim, {})
        before_bucket = before.dimensions.get(dim, {}) if before is not None else {}
        for metric_name, after_m in after_bucket.items():
            prev_m = before_bucket.get(metric_name)
            prev_val = prev_m.value if (prev_m is not None and prev_m.measured) else None
            delta: float | None = None
            pct_change: float | None = None
            verdict: ChangeVerdict = "UNCHANGED"
            if not after_m.measured:
                verdict = "UNCHANGED"
            elif prev_m is not None:
                if not prev_m.measured:
                    verdict = "MEASURED"
                else:
                    delta = round(after_m.value - prev_m.value, 4)
                    if abs(prev_m.value) > tolerance:
                        pct_change = round(
                            ((after_m.value - prev_m.value) / abs(prev_m.value)) * 100.0, 2
                        )
                    if is_emp_transition and (
                        dim == "empirical_model_and_lora"
                        or metric_name == "metal_gpu_tokens_per_sec"
                    ):
                        if abs(delta) > tolerance:
                            verdict = "MEASURED"
                    elif abs(prev_m.value) <= tolerance:
                        if abs(after_m.value) <= tolerance:
                            verdict = "UNCHANGED"
                        elif after_m.sla_bound == 0.0 and after_m.direction == "lower_better":
                            verdict = "REGRESSED"
                        else:
                            verdict = "MEASURED"
                    elif (
                        metric_name.startswith("docker_")
                        and metric_name.endswith("_image_mib")
                        and pct_change is not None
                        and abs(pct_change) <= 1.0
                    ):
                        verdict = "UNCHANGED"
                    elif abs(delta) > tolerance:
                        improved = (
                            delta > 0.0 if after_m.direction == "higher_better" else delta < 0.0
                        )
                        verdict = "IMPROVED" if improved else "REGRESSED"
            rows.append(
                MetricDiffRow(
                    dimension=dim,
                    metric=metric_name,
                    unit=after_m.unit,
                    direction=after_m.direction,
                    before=prev_val,
                    after=after_m.value,
                    delta=delta,
                    pct_change=pct_change,
                    verdict=verdict,
                    sla_bound=after_m.sla_bound,
                    sla_passed=after_m.passes_sla(),
                    after_measured=after_m.measured,
                )
            )
    return rows


def render_comparison_markdown(
    current: EnterpriseBaselineSnapshot,
    *,
    initial: EnterpriseBaselineSnapshot | None = None,
    previous: EnterpriseBaselineSnapshot | None = None,
    sla_failures: Sequence[str] = (),
) -> str:
    """Formats longitudinal comparison Markdown report across all 10 enterprise dimensions."""
    baseline_ref = previous or initial
    ref_label = baseline_ref.label if baseline_ref is not None else "none"
    diff_rows = compare_snapshots(baseline_ref, current)
    init_rows = (
        {(r.dimension, r.metric): r for r in compare_snapshots(initial, current)}
        if initial is not None and previous is not None and initial.label != previous.label
        else {}
    )

    improved = sum(1 for r in diff_rows if r.verdict == "IMPROVED")
    measured_cnt = sum(1 for r in diff_rows if r.verdict == "MEASURED")
    unchanged = sum(1 for r in diff_rows if r.verdict == "UNCHANGED")
    regressed = sum(1 for r in diff_rows if r.verdict == "REGRESSED")
    sla_status = "PASS (0 violations)" if not sla_failures else f"FAIL ({len(sla_failures)})"

    lines: list[str] = [
        f"# Enterprise Context Scout — Longitudinal Baseline Comparison (`{current.label}`)",
        "",
        f"- **Current Snapshot:** `{current.label}` (`v{current.app_version}`, "
        f"`{current.git_sha}`)",
        f"- **Reference Snapshot:** `{ref_label}`",
        f"- **Captured At (UTC):** `{current.captured_at_utc}`",
        (
            f"- **Host Profile:** `{current.host_profile.cpu_brand}` | "
            f"`{current.host_profile.total_ram_gib} GiB RAM` | "
            f"`{current.host_profile.postgres_server_version}` | "
            f"`MLX={current.host_profile.mlx_version or 'n/a'}`"
        ),
        (
            f"- **Summary vs `{ref_label}`:** `{improved}` improved, "
            f"`{measured_cnt}` measured, `{unchanged}` unchanged, `{regressed}` regressed"
        ),
        f"- **Hard SLA Gate:** `{sla_status}`",
        "",
    ]

    if sla_failures:
        lines.append("## SLA Violations")
        lines.append("")
        for err in sla_failures:
            lines.append(f"- `{err}`")
        lines.append("")

    by_dim: dict[DimensionName, list[MetricDiffRow]] = {d: [] for d in ALL_DIMENSIONS}
    for row in diff_rows:
        by_dim[row.dimension].append(row)

    for dim in ALL_DIMENSIONS:
        dim_rows = by_dim.get(dim, [])
        if not dim_rows:
            continue
        lines.append(f"## {DIMENSION_TITLES[dim]}")
        lines.append("")
        if init_rows:
            lines.append(
                "| Metric | Unit | Initial | Before | After | Delta | % Change | Verdict | SLA |"
            )
            lines.append("| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- | :--- |")
        else:
            lines.append("| Metric | Unit | Before | After | Delta | % Change | Verdict | SLA |")
            lines.append("| :--- | :--- | ---: | ---: | ---: | ---: | :--- | :--- |")

        for row in dim_rows:
            before_s = f"`{row.before}`" if row.before is not None else "—"
            after_s = f"`{row.after}`" if row.after_measured else "`NOT_RUN`"
            delta_s = f"`{row.delta:+g}`" if row.delta is not None else "—"
            pct_s = f"`{row.pct_change:+.2f}%`" if row.pct_change is not None else "—"
            sla_s = "NOT_RUN" if not row.after_measured else ("PASS" if row.sla_passed else "FAIL")
            if row.sla_bound is not None and row.after_measured:
                op = ">=" if row.direction == "higher_better" else "<="
                sla_s = f"{sla_s} (`{op} {row.sla_bound}`)"
            if init_rows:
                init_r = init_rows.get((row.dimension, row.metric))
                init_s = f"`{init_r.before}`" if init_r and init_r.before is not None else "—"
                lines.append(
                    f"| `{row.metric}` | `{row.unit}` | {init_s} | {before_s} | "
                    f"{after_s} | {delta_s} | {pct_s} | `{row.verdict}` | {sla_s} |"
                )
            else:
                lines.append(
                    f"| `{row.metric}` | `{row.unit}` | {before_s} | {after_s} | "
                    f"{delta_s} | {pct_s} | `{row.verdict}` | {sla_s} |"
                )
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def save_snapshot_and_update_index(
    snapshot: EnterpriseBaselineSnapshot,
    *,
    baselines_dir: Path,
    compare_previous: bool = False,
    enforce_slas: bool = False,
    require_empirical_m7: bool = False,
    require_all_measured: bool = False,
) -> tuple[Path, Path, Path | None, list[str]]:
    """Persists snapshot JSON, updates baseline_index.json, and writes comparison Markdown."""
    baselines_dir.mkdir(parents=True, exist_ok=True)
    safe_label = sanitize_baseline_label(snapshot.label)
    snap_filename = f"baseline_{safe_label}.json"
    snap_path = baselines_dir / snap_filename
    index_path = baselines_dir / "baseline_index.json"

    sla_failures = enforce_snapshot_slas(
        snapshot,
        require_empirical_m7=require_empirical_m7,
        require_all_measured=require_all_measured,
    )
    existing_index: BaselineIndex | None = None
    if index_path.is_file():
        existing_index = BaselineIndex.model_validate_json(index_path.read_text(encoding="utf-8"))

    initial_snap: EnterpriseBaselineSnapshot | None = None
    previous_snap: EnterpriseBaselineSnapshot | None = None
    if existing_index is not None:
        init_file = baselines_dir / existing_index.initial_path
        if init_file.is_file():
            initial_snap = EnterpriseBaselineSnapshot.model_validate_json(
                init_file.read_text(encoding="utf-8")
            )
        prev_file = baselines_dir / existing_index.latest_path
        if prev_file.is_file():
            previous_snap = EnterpriseBaselineSnapshot.model_validate_json(
                prev_file.read_text(encoding="utf-8")
            )

    snap_path.write_text(snapshot.model_dump_json(indent=2) + "\n", encoding="utf-8")

    new_entry = BaselineIndexEntry(
        label=snapshot.label,
        app_version=snapshot.app_version,
        git_sha=snapshot.git_sha,
        captured_at_utc=snapshot.captured_at_utc,
        snapshot_file=snap_filename,
        sla_passed=(len(sla_failures) == 0),
    )
    if existing_index is None:
        updated_index = BaselineIndex(
            initial_label=snapshot.label,
            initial_path=snap_filename,
            latest_label=snapshot.label,
            latest_path=snap_filename,
            entries=[new_entry],
        )
    else:
        filtered = [e for e in existing_index.entries if e.label != snapshot.label]
        filtered.append(new_entry)
        updated_index = BaselineIndex(
            initial_label=existing_index.initial_label,
            initial_path=existing_index.initial_path,
            latest_label=snapshot.label,
            latest_path=snap_filename,
            entries=filtered,
        )
    index_path.write_text(updated_index.model_dump_json(indent=2) + "\n", encoding="utf-8")

    comparison_path: Path | None = None
    if compare_previous or existing_index is not None:
        prev_for_cmp = (
            previous_snap
            if (previous_snap is not None and previous_snap.label != snapshot.label)
            else initial_snap
        )
        comparison_md = render_comparison_markdown(
            snapshot,
            initial=initial_snap,
            previous=prev_for_cmp,
            sla_failures=sla_failures,
        )
        comparison_path = baselines_dir / "LATEST_BASELINE_COMPARISON.md"
        comparison_path.write_text(comparison_md, encoding="utf-8")

    if enforce_slas and sla_failures:
        return snap_path, index_path, comparison_path, sla_failures
    return snap_path, index_path, comparison_path, sla_failures


def read_json_if_exists(path: Path) -> dict[str, Any] | None:
    """Safely loads a JSON object from disk if present."""
    if not path.is_file():
        return None
    try:
        parsed = json.loads(path.read_text(encoding="utf-8"))
        return parsed if isinstance(parsed, dict) else None
    except (OSError, json.JSONDecodeError):
        return None


def _as_dict(val: Any) -> dict[str, Any]:
    return val if isinstance(val, dict) else {}


def collect_report_derived_metrics(
    repo_root: Path,
    *,
    smoke_summary_path: Path | None = None,
    pytest_summary_path: Path | None = None,
    soak_summary_path: Path | None = None,
) -> dict[str, Any]:
    """Reads verified M6, M7, 10K-wiki, Vite, AI-BOM, LOC, and optional smoke/soak artifacts."""
    reports_dir = repo_root / "reports"
    inputs_dir = repo_root / BASELINE_INPUTS_REL_DIR
    resolved_smoke = smoke_summary_path or (inputs_dir / "live_wire_smoke_summary.json")
    resolved_pytest = pytest_summary_path or (inputs_dir / "pytest_batches_summary.json")
    resolved_soak = soak_summary_path or (inputs_dir / "soak_summary.json")
    m6 = read_json_if_exists(reports_dir / "m6_eval_report.json") or {}
    m7 = read_json_if_exists(reports_dir / "m7_qlora_benchmark_report.json") or {}
    wiki10k = read_json_if_exists(reports_dir / "enterprise_wiki_10k_qualification.json") or {}
    smoke = read_json_if_exists(resolved_smoke) or {}
    pytest_sum = read_json_if_exists(resolved_pytest) or {}
    soak = read_json_if_exists(resolved_soak) or {}

    m6_metrics = _as_dict(m6.get("metrics"))
    suff_blk = _as_dict(m6_metrics.get("zero_touch_sufficiency_rate"))
    suff = float(suff_blk.get("measured_value", 0.0))
    cit_faith = float(
        _as_dict(m6_metrics.get("verbatim_citation_faithfulness")).get("measured_value", 0.0)
    )
    tok_blk = _as_dict(m6_metrics.get("frontier_token_savings_ratio"))
    tok_save = float(tok_blk.get("measured_value", 0.0))
    inj_block = float(
        _as_dict(m6_metrics.get("prompt_injection_block_rate")).get("measured_value", 0.0)
    )
    recall_blk = _as_dict(m6_metrics.get("file_and_symbol_recall_at_5"))
    breakdown = _as_dict(recall_blk.get("details")).get("task_breakdown") or []
    file_recalls = [float(x["file_recall"]) for x in breakdown if "file_recall" in x]
    sym_recalls = [float(x["symbol_recall"]) for x in breakdown if "symbol_recall" in x]
    file_recall_5 = (
        round(sum(file_recalls) / len(file_recalls), 2)
        if file_recalls
        else float(recall_blk.get("measured_value", 0.0))
    )
    sym_recall_5 = (
        round(sum(sym_recalls) / len(sym_recalls), 2)
        if sym_recalls
        else float(recall_blk.get("measured_value", 0.0))
    )
    tok_details = _as_dict(tok_blk.get("details"))
    sent_total = float(tok_details.get("total_context_pack_tokens_sent", 0.0))
    task_results = _as_dict(suff_blk.get("details")).get("task_results") or []
    task_cnt = max(1, len(task_results) or 7)
    median_pack_tokens = round(sent_total / task_cnt, 1) if sent_total > 0 else 0.0

    ckpts = wiki10k.get("head_checkpoints") or []
    last_ckpt = ckpts[-1] if ckpts else {}
    tbl_pct = round(
        float(last_ckpt.get("table_lookup_passed", 0))
        / max(1, int(last_ckpt.get("table_lookup_total", 1)))
        * 100.0,
        2,
    )
    noise_pct = round(
        float(last_ckpt.get("noise_rejection_clean", 0))
        / max(1, int(last_ckpt.get("noise_rejection_total", 1)))
        * 100.0,
        2,
    )
    rbac_pct = round(
        float(last_ckpt.get("rbac_zero_leak_passed", 0))
        / max(1, int(last_ckpt.get("rbac_total", 1)))
        * 100.0,
        2,
    )
    wrongful_refusal_pct = float(last_ckpt.get("in_scope_refusal_pct", 0.0))

    m7_metrics = _as_dict(m7.get("metrics"))
    m7_schema = _as_dict(m7_metrics.get("pydantic_schema_adherence_pass_rate"))
    m7_recall = _as_dict(m7_metrics.get("ast_skeleton_localization_recall_at_5"))
    m7_perf = _as_dict(m7_metrics.get("latency_and_efficiency"))
    is_emp_m7 = (
        1.0
        if (m7.get("benchmark_mode") == "empirical_mlx_metal_gpu" and bool(m7.get("is_empirical")))
        else 0.0
    )
    adapters_meta = _as_dict(m7.get("adapter_pool_verification"))
    adapter_sizes_mib = [
        float(v["safetensors_bytes"]) / (1024.0 * 1024.0)
        for v in adapters_meta.values()
        if isinstance(v, Mapping) and "safetensors_bytes" in v
    ]
    max_adapter_mib = round(max(adapter_sizes_mib), 3) if adapter_sizes_mib else 0.0

    src_pkg = repo_root / "src" / "context_scout"
    src_py = [
        p
        for p in sorted(src_pkg.rglob("*.py"))
        if "__pycache__" not in p.parts and not ("migrations" in p.parts and "versions" in p.parts)
    ]
    max_loc = max((len(p.read_text(encoding="utf-8").splitlines()) for p in src_py), default=0)
    p50_fallback = float(m7_perf.get("prefill_latency_after_ms", 0.0))

    return {
        "m6_sufficiency_pct": suff,
        "file_recall_at_5_pct": file_recall_5,
        "symbol_recall_at_5_pct": sym_recall_5,
        "citation_faithfulness_pct": cit_faith,
        "frontier_token_savings_pct": tok_save,
        "median_context_pack_tokens": median_pack_tokens,
        "prompt_injection_block_pct": inj_block,
        "wiki_10k_table_lookup_pct": tbl_pct,
        "wiki_10k_noise_rejection_pct": noise_pct,
        "wiki_10k_rbac_precision_pct": rbac_pct,
        "eval04_wrongful_refusal_pct": wrongful_refusal_pct,
        "is_empirical_metal_gpu": is_emp_m7,
        "base_zero_shot_json_validity_pct": float(m7_schema.get("before_zero_shot", 0.0)),
        "rslora_zero_shot_json_validity_pct": float(m7_schema.get("after_qlora_zero_shot", 0.0)),
        "rslora_grounding_recall_at_5_pct": float(m7_recall.get("after_qlora_adapter", 0.0)),
        "rslora_latency_p50_ms": float(m7_perf.get("rslora_latency_p50_ms", p50_fallback)),
        "rslora_latency_p95_ms": float(m7_perf.get("rslora_latency_p95_ms", p50_fallback)),
        "metal_gpu_tokens_per_sec": float(m7_perf.get("metal_gpu_tokens_per_sec", 0.0)),
        "metal_gpu_active_plus_cache_peak_mib": float(
            m7_perf.get("metal_gpu_active_plus_cache_peak_mib", 0.0)
        ),
        "adapter_size_mib": max_adapter_mib,
        "src_file_count": float(len(src_py)),
        "src_max_file_loc": float(max_loc),
        "smoke": smoke,
        "pytest_sum": pytest_sum,
        "soak": soak,
    }


def collect_vite_bundle_metrics(repo_root: Path) -> tuple[float, float, float]:
    """Returns (raw_kib, gzip_kib, external_egress_static_count) from web-ui/dist/assets."""
    import gzip

    assets_dir = repo_root / "web-ui" / "dist" / "assets"
    if not assets_dir.is_dir():
        npm_proc = subprocess.run(
            ["npm", "--prefix", str(repo_root / "web-ui"), "run", "build"],
            capture_output=True,
            text=True,
            check=False,
        )
        if npm_proc.returncode != 0:
            raise RuntimeError(f"web-ui build failed: {npm_proc.stderr[-1000:]}")

    raw_bytes = 0
    gz_bytes = 0
    ext_hits = 0
    for asset in sorted(assets_dir.iterdir()):
        if asset.is_file() and asset.suffix in {".js", ".css"}:
            data = asset.read_bytes()
            raw_bytes += len(data)
            gz_bytes += len(gzip.compress(data, compresslevel=9))
            text = data.decode("utf-8", errors="ignore")
            for forbidden in ("fonts.googleapis.com", "fonts.gstatic.com", "https://cdn."):
                if forbidden in text:
                    ext_hits += 1
    return round(raw_bytes / 1024.0, 2), round(gz_bytes / 1024.0, 2), float(ext_hits)


def metric(
    value: float,
    unit: str,
    direction: DirectionType,
    sla_bound: float | None = None,
    description: str = "",
    *,
    measured: bool = True,
) -> BaselineMetricValue:
    """Convenience constructor rounding floats cleanly for stable baseline JSON."""
    return BaselineMetricValue(
        value=round(float(value), 4),
        unit=unit,
        direction=direction,
        sla_bound=sla_bound,
        description=description,
        measured=measured,
    )
