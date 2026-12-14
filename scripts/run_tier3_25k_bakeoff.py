#!/usr/bin/env python3
"""CLI runner for the isolated Tier 3 25k-slice embedder bake-off on :54330."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from scripts.run_enterprise_scale_qualification import resolve_bench_db_url

from context_scout.evals.enterprise_rag_bench.embed_bakeoff_25k import (
    BAKEOFF_ARMS,
    BAKEOFF_ARMS_BY_SLUG,
    DEFAULT_HELPER_MODEL_ID,
    derive_bakeoff_db_urls,
    drop_bakeoff_database,
    ensure_bakeoff_database,
    run_single_bakeoff_arm,
    write_bakeoff_ledger,
)


def _resolve_arms(raw_arm: str) -> list[Any]:
    cleaned = raw_arm.strip()
    if cleaned == "all":
        return list(BAKEOFF_ARMS)
    selected = []
    for part in cleaned.split(","):
        slug = part.strip()
        if slug not in BAKEOFF_ARMS_BY_SLUG:
            valid = ", ".join(["all", *BAKEOFF_ARMS_BY_SLUG])
            raise ValueError(f"Unknown bake-off arm {slug!r}; expected one of: {valid}")
        selected.append(BAKEOFF_ARMS_BY_SLUG[slug])
    return selected


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run isolated 25k-slice embedder bake-off on ephemeral context_scout_bench_25k"
    )
    parser.add_argument(
        "--arm",
        default="all",
        help="Arm slug or comma-separated slugs, or 'all' (default: all)",
    )
    parser.add_argument(
        "--sanity-5q",
        action="store_true",
        help="Run fast 5-query sanity funnel instead of full Dev-150",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Skip arms whose dev150 JSON report already exists under tier3_25k_bakeoff/reports",
    )
    parser.add_argument(
        "--keep-db",
        action="store_true",
        help="Keep ephemeral context_scout_bench_25k database after exit (default: drop)",
    )
    parser.add_argument(
        "--skip-oracle",
        action="store_true",
        help="Skip HNSW vs Exact-kNN oracle check",
    )
    parser.add_argument(
        "--embed-batch-size",
        type=int,
        default=64,
        help="Chunk embedding batch size (default: 64)",
    )
    parser.add_argument(
        "--helper-model-id",
        default=DEFAULT_HELPER_MODEL_ID,
        help=f"Agentic helper MLX model ID (default: {DEFAULT_HELPER_MODEL_ID})",
    )
    parser.add_argument(
        "--bench-admin-url",
        default=None,
        help="Isolated benchmark admin DB URL (defaults to SCOUT_BENCH_DB_ADMIN_URL)",
    )
    parser.add_argument(
        "--bench-app-url",
        default=None,
        help="Isolated benchmark app DB URL (or SCOUT_BENCH_DB_APP_URL)",
    )
    parser.add_argument(
        "--ephemeral-app-role",
        action="store_true",
        help="Provision ephemeral NOBYPASSRLS INHERIT role on context_scout_bench_25k",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=Path(".cache/context_scout/benchmarks"),
        help="Gitignored benchmark cache directory",
    )
    parser.add_argument(
        "--write-ledger",
        action="store_true",
        help="Write reports/benchmarks/erb_25k_embed_bakeoff.{jsonl,md} from completed reports",
    )
    args = parser.parse_args(argv)

    arms = _resolve_arms(args.arm)
    bench_admin_url = resolve_bench_db_url(
        args.bench_admin_url,
        env_var="SCOUT_BENCH_DB_ADMIN_URL",
        cli_flag="--bench-admin-url",
    )
    if args.ephemeral_app_role:
        bench_app_url: str | None = None
        bakeoff_admin_url, derived_app_url = derive_bakeoff_db_urls(
            bench_admin_url, bench_admin_url
        )
    else:
        bench_app_url = resolve_bench_db_url(
            args.bench_app_url,
            env_var="SCOUT_BENCH_DB_APP_URL",
            cli_flag="--bench-app-url",
        )
        bakeoff_admin_url, derived_app_url = derive_bakeoff_db_urls(bench_admin_url, bench_app_url)
    reports_dir = args.cache_dir / "tier3_25k_bakeoff" / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    results: list[dict[str, Any]] = []
    bakeoff_app_url = ensure_bakeoff_database(
        bench_admin_url,
        bakeoff_admin_url,
        None if args.ephemeral_app_role else derived_app_url,
        use_ephemeral_app_role=args.ephemeral_app_role,
    )
    try:
        for arm in arms:
            tag = "sanity5q" if args.sanity_5q else "dev150"
            rep_path = reports_dir / f"bakeoff_25k_{arm.slug}_{tag}.json"
            if args.resume and not args.sanity_5q and rep_path.is_file():
                print(f"[BAKEOFF-25K] Resuming cached report for arm={arm.slug}", flush=True)
                results.append(json.loads(rep_path.read_text(encoding="utf-8")))
                continue
            print(f"[BAKEOFF-25K] Starting arm={arm.slug} ({arm.model_id})", flush=True)
            rep = run_single_bakeoff_arm(
                arm=arm,
                bench_admin_url=bench_admin_url,
                bench_app_url=bench_app_url,
                bakeoff_app_url_override=bakeoff_app_url,
                use_ephemeral_app_role=args.ephemeral_app_role,
                cache_dir=args.cache_dir,
                helper_model_id=args.helper_model_id,
                sanity_5q=args.sanity_5q,
                embed_batch_size=args.embed_batch_size,
                keep_db=True,
                skip_oracle=args.skip_oracle,
                manage_db_lifecycle=False,
            )
            results.append(rep)
            d150 = rep["dev150"]
            s1_150 = (d150.get("stage_recalls") or {}).get("fused_stage1", {}).get("r150")
            print(
                f"[BAKEOFF-25K] Done arm={arm.slug} chunks/s={rep['ingest']['chunks_per_sec']} "
                f"oracle={rep['oracle_hnsw_recall_at_10']} "
                f"dev150_r10={d150.get('r_at_10')} dev150_s1_r150={s1_150} "
                f"acl_leaks={d150.get('acl_leaks')}",
                flush=True,
            )
    finally:
        if not args.keep_db:
            drop_bakeoff_database(bench_admin_url)

    if (not args.sanity_5q) and (args.write_ledger or args.arm == "all"):
        all_arm_reports: list[dict[str, Any]] = []
        for arm in BAKEOFF_ARMS:
            p = reports_dir / f"bakeoff_25k_{arm.slug}_dev150.json"
            if p.is_file():
                all_arm_reports.append(json.loads(p.read_text(encoding="utf-8")))
        if all_arm_reports:
            jsonl_p, md_p = write_bakeoff_ledger(all_arm_reports)
            print(f"[BAKEOFF-25K] Wrote ledger: {jsonl_p} & {md_p}", flush=True)

    print(json.dumps({"arms_completed": [r["arm"] for r in results]}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
