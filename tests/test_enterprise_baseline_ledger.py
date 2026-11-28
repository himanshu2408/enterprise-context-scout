"""Unit and integration tests for the 10-dimension Enterprise Baseline Engine (ECS-195)."""

from __future__ import annotations

import json
from pathlib import Path

from context_scout.evals.baseline_ledger import (
    ALL_DIMENSIONS,
    BaselineIndex,
    BaselineMetricValue,
    DimensionName,
    EnterpriseBaselineSnapshot,
    HostHardwareProfile,
    collect_report_derived_metrics,
    compare_snapshots,
    enforce_snapshot_slas,
    metric,
    render_comparison_markdown,
    save_snapshot_and_update_index,
)


def _sample_snapshot(
    *,
    label: str,
    suff: float = 100.0,
    latency_p95: float = 120.0,
    is_empirical: float = 1.0,
) -> EnterpriseBaselineSnapshot:
    host = HostHardwareProfile(
        os_platform="macOS-test",
        cpu_arch="arm64",
        cpu_brand="Apple Silicon Test",
        logical_cores=12,
        total_ram_gib=48.0,
        python_version="3.12.0",
        postgres_server_version="PostgreSQL 17.0",
        mlx_version="0.32.4",
        metal_gpu_available=True,
    )
    dims: dict[DimensionName, dict[str, BaselineMetricValue]] = {
        "quality_and_grounding": {
            "m6_sufficiency_pct": metric(suff, "%", "higher_better", 85.0),
        },
        "security_and_governance": {
            "pg17_force_rls_tables": metric(23.0, "count", "higher_better", 23.0),
        },
        "latency_slas_ms": {
            "pg17_2hop_ast_cte_p95_ms": metric(latency_p95, "ms", "lower_better", 200.0),
        },
        "concurrency_and_throughput": {
            "concurrent_error_pct": metric(0.0, "%", "lower_better", 0.0),
        },
        "finops_and_token_economics": {
            "frontier_token_savings_pct": metric(91.0, "%", "higher_better", 80.0),
        },
        "resource_and_container_footprint": {
            "docker_api_image_mib": metric(1891.0, "MiB", "lower_better", 2048.0),
        },
        "resilience_and_dr": {
            "chaos_failover_rpo_lost_rows": metric(0.0, "rows", "lower_better", 0.0),
        },
        "empirical_model_and_lora": {
            "is_empirical_metal_gpu": metric(is_empirical, "flag", "higher_better"),
            "rslora_zero_shot_json_validity_pct": metric(100.0, "%", "higher_better", 95.0),
        },
        "webui_and_ux": {
            "external_egress_requests": metric(0.0, "count", "lower_better", 0.0),
        },
        "engineering_and_supply_chain": {
            "src_max_file_loc": metric(1185.0, "LOC", "lower_better", 1200.0),
        },
    }
    return EnterpriseBaselineSnapshot(
        label=label,
        app_version="1.1.0",
        git_sha="deadbeef",
        captured_at_utc="2026-11-28T20:00:00+00:00",
        host_profile=host,
        dimensions=dims,
    )


def test_create_if_missing_then_compare_if_exists_and_delta_math(tmp_path: Path) -> None:
    """First run initializes baseline_index.json; second run diffs before vs after cleanly."""
    snap_v1 = _sample_snapshot(label="v1.0.1", suff=92.0, latency_p95=160.0, is_empirical=0.0)
    p1, idx_path, cmp1, fail1 = save_snapshot_and_update_index(
        snap_v1,
        baselines_dir=tmp_path,
        compare_previous=False,
        enforce_slas=False,
    )
    assert p1.is_file()
    assert idx_path.is_file()
    assert cmp1 is None
    assert fail1 == []

    snap_v2 = _sample_snapshot(label="v1.1.0", suff=100.0, latency_p95=80.0, is_empirical=1.0)
    p2, _, cmp2, fail2 = save_snapshot_and_update_index(
        snap_v2,
        baselines_dir=tmp_path,
        compare_previous=True,
        enforce_slas=True,
        require_empirical_m7=True,
    )
    assert p2.is_file()
    assert cmp2 is not None and cmp2.is_file()
    assert fail2 == []

    idx = BaselineIndex.model_validate_json(idx_path.read_text(encoding="utf-8"))
    assert idx.initial_label == "v1.0.1"
    assert idx.latest_label == "v1.1.0"
    assert len(idx.entries) == 2

    diffs = {(r.dimension, r.metric): r for r in compare_snapshots(snap_v1, snap_v2)}
    suff_diff = diffs[("quality_and_grounding", "m6_sufficiency_pct")]
    assert suff_diff.verdict == "IMPROVED"
    assert suff_diff.delta == 8.0

    lat_diff = diffs[("latency_slas_ms", "pg17_2hop_ast_cte_p95_ms")]
    assert lat_diff.verdict == "IMPROVED"
    assert lat_diff.delta == -80.0
    assert lat_diff.pct_change == -50.0

    md = render_comparison_markdown(snap_v2, initial=snap_v1, previous=snap_v1, sla_failures=fail2)
    assert "IMPROVED" in md
    assert "pg17_2hop_ast_cte_p95_ms" in md


def test_sla_gate_fails_on_breach_and_non_empirical_m7() -> None:
    """Breaching an SLA bound or failing require_empirical_m7 emits explicit violations."""
    bad_snap = _sample_snapshot(label="bad", suff=70.0, latency_p95=250.0, is_empirical=0.0)
    failures = enforce_snapshot_slas(bad_snap, require_empirical_m7=True)
    assert len(failures) == 3
    assert any("m6_sufficiency_pct" in f for f in failures)
    assert any("pg17_2hop_ast_cte_p95_ms" in f for f in failures)
    assert any("is_empirical_metal_gpu" in f for f in failures)
    assert set(bad_snap.dimensions.keys()) == set(ALL_DIMENSIONS)


def test_collect_report_derived_metrics_reads_repo_reports() -> None:
    """Verifies real repository reports and src/ LOC bounds are collected cleanly."""
    repo_root = Path(__file__).resolve().parents[1]
    data = collect_report_derived_metrics(repo_root)
    assert data["m6_sufficiency_pct"] >= 85.0
    assert 0.0 < data["src_max_file_loc"] <= 1200.0
    assert data["src_file_count"] >= 200.0
    assert json.dumps(data)
