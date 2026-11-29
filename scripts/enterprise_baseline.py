#!/usr/bin/env python3
"""Enterprise 10-Dimension Baseline Capture, Diff, and SLA Gate CLI (ECS-195)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from context_scout import __version__
from context_scout.evals.baseline_ledger import (
    BaselineIndex,
    EnterpriseBaselineSnapshot,
    enforce_snapshot_slas,
    render_comparison_markdown,
    save_snapshot_and_update_index,
)
from context_scout.evals.baseline_probes import capture_enterprise_baseline_snapshot

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BASELINES_DIR = REPO_ROOT / "reports" / "baselines"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="10-Dimension Enterprise Baseline CLI.")
    sub = parser.add_subparsers(dest="command", required=True)

    run_p = sub.add_parser("run", help="Capture a 10-dimension baseline snapshot.")
    run_p.add_argument("--label", default=f"v{__version__}")
    run_p.add_argument("--baselines-dir", type=Path, default=DEFAULT_BASELINES_DIR)
    run_p.add_argument("--capture-only", action="store_true")
    run_p.add_argument("--compare-previous", action="store_true")
    run_p.add_argument("--enforce-slas", action="store_true")
    run_p.add_argument("--require-empirical-m7", action="store_true")
    run_p.add_argument("--require-all-measured", action="store_true")
    run_p.add_argument("--live-mlx-samples", type=int, default=3)

    cmp_p = sub.add_parser("compare", help="Compare two captured baseline JSON files.")
    cmp_p.add_argument("--before", type=Path, required=True)
    cmp_p.add_argument("--after", type=Path, required=True)
    cmp_p.add_argument("--output-md", type=Path, default=None)
    cmp_p.add_argument("--enforce-slas", action="store_true")
    cmp_p.add_argument("--require-empirical-m7", action="store_true")
    cmp_p.add_argument("--require-all-measured", action="store_true")

    ver_p = sub.add_parser("verify", help="Verify latest baseline snapshot against SLA bounds.")
    ver_p.add_argument("--baselines-dir", type=Path, default=DEFAULT_BASELINES_DIR)
    ver_p.add_argument("--enforce-slas", action="store_true", default=True)
    ver_p.add_argument("--require-empirical-m7", action="store_true")
    ver_p.add_argument("--require-all-measured", action="store_true")

    args = parser.parse_args(argv)

    if args.command == "run":
        snap = capture_enterprise_baseline_snapshot(
            repo_root=REPO_ROOT,
            label=args.label,
            live_mlx_samples=args.live_mlx_samples,
        )
        snap_path, idx_path, cmp_path, failures = save_snapshot_and_update_index(
            snap,
            baselines_dir=args.baselines_dir,
            compare_previous=args.compare_previous and not args.capture_only,
            enforce_slas=args.enforce_slas and not args.capture_only,
            require_empirical_m7=args.require_empirical_m7,
            require_all_measured=args.require_all_measured,
        )
        print(f"[BASELINE] Saved {snap_path} (index: {idx_path})")
        if cmp_path is not None:
            print(f"[BASELINE] Updated comparison report: {cmp_path}")
        if args.enforce_slas and not args.capture_only and failures:
            for f in failures:
                print(f"[SLA FAIL] {f}", file=sys.stderr)
            return 1
        print(f"[BASELINE] SLA violations: {len(failures)}")
        return 0

    if args.command == "compare":
        before_snap = EnterpriseBaselineSnapshot.model_validate_json(
            args.before.read_text(encoding="utf-8")
        )
        after_snap = EnterpriseBaselineSnapshot.model_validate_json(
            args.after.read_text(encoding="utf-8")
        )
        failures = enforce_snapshot_slas(
            after_snap,
            require_empirical_m7=args.require_empirical_m7,
            require_all_measured=args.require_all_measured,
        )
        md = render_comparison_markdown(
            after_snap,
            initial=before_snap,
            previous=before_snap,
            sla_failures=failures,
        )
        if args.output_md is not None:
            args.output_md.write_text(md, encoding="utf-8")
            print(f"[COMPARE] Wrote {args.output_md}")
        else:
            print(md)
        if args.enforce_slas and failures:
            return 1
        return 0

    if args.command == "verify":
        idx_path = args.baselines_dir / "baseline_index.json"
        if not idx_path.is_file():
            print(f"[VERIFY FAIL] Missing {idx_path}", file=sys.stderr)
            return 1
        idx = BaselineIndex.model_validate_json(idx_path.read_text(encoding="utf-8"))
        latest_snap = EnterpriseBaselineSnapshot.model_validate_json(
            (args.baselines_dir / idx.latest_path).read_text(encoding="utf-8")
        )
        failures = enforce_snapshot_slas(
            latest_snap,
            require_empirical_m7=args.require_empirical_m7,
            require_all_measured=args.require_all_measured,
        )
        if failures:
            for f in failures:
                print(f"[SLA FAIL] {f}", file=sys.stderr)
            return 1
        print(f"[VERIFY PASS] {latest_snap.label} passed all 10-dimension SLA bounds.")
        return 0

    return 2


if __name__ == "__main__":
    sys.exit(main())
