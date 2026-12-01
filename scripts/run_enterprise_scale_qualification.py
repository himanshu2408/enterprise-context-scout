#!/usr/bin/env python3
"""Sequential 48 GB MPS/PG17-Bench orchestrator for enterprise-scale qualification."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

from context_scout.evals.enterprise_rag_bench.hf_runner import (
    BENCH_TENANT_ID,
    ScaleLabel,
    SplitLabel,
    ingest_enterprise_rag_bench,
    release_accelerator_memory,
    run_layer_b_live_eval,
    run_oracle_and_layer_a,
)


def _cmd_mps_probe() -> dict[str, Any]:
    info: dict[str, Any] = {"python": sys.version.split()[0], "mps_available": False}
    try:
        import torch

        info["torch_version"] = torch.__version__
        info["mps_available"] = bool(torch.backends.mps.is_available())
    except ImportError:
        info["torch_version"] = "not_installed"
    try:
        import mlx.core as mx

        info["mlx_metal_available"] = bool(mx.metal.is_available())
    except ImportError:
        info["mlx_metal_available"] = False
    release_accelerator_memory()
    return info


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Sequential enterprise-scale qualification & distillation CLI"
    )
    parser.add_argument(
        "stage",
        choices=(
            "mps-probe",
            "ingest",
            "oracle",
            "eval-layer-a",
            "eval-layer-b",
            "run-all",
            "distill-train",
        ),
        help="Sequential pipeline stage to execute",
    )
    parser.add_argument(
        "--scale",
        choices=("1k", "50k", "512k"),
        default="50k",
        help="Corpus scale slice (default: 50k)",
    )
    parser.add_argument(
        "--split",
        choices=("dev", "test"),
        default="dev",
        help="Frozen evaluation split (default: dev)",
    )
    parser.add_argument("--reset-domain", action="store_true", help="Reset target bench domain")
    parser.add_argument(
        "--confirm-wipe-512k",
        action="store_true",
        help="Required alongside --reset-domain if bench_redwood_512k already has >=100k docs",
    )
    parser.add_argument(
        "--no-resume", action="store_true", help="Disable skipping already-ingested doc_ids"
    )
    parser.add_argument(
        "--with-layer-b", action="store_true", help="Also run live MLX Layer B synthesis in run-all"
    )
    parser.add_argument("--max-layer-b-queries", type=int, default=None)
    parser.add_argument(
        "--skip-oracle",
        action="store_true",
        help="Skip 50-query Exact-kNN brute-force oracle during eval-layer-a",
    )
    parser.add_argument(
        "--bench-admin-url",
        default=os.environ.get(
            "SCOUT_BENCH_DB_ADMIN_URL",
            "postgresql://postgres:postgres_local_admin_pw@127.0.0.1:54330/context_scout_bench",
        ),
        help="Isolated benchmark admin database URL (port 54330)",
    )
    parser.add_argument(
        "--bench-app-url",
        default=os.environ.get(
            "SCOUT_BENCH_DB_APP_URL",
            "postgresql://scout_app_user:scout_app_pw@127.0.0.1:54330/context_scout_bench",
        ),
        help="Isolated benchmark app database URL (port 54330)",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=Path(".cache/context_scout/benchmarks"),
        help="Gitignored cache directory for benchmark artifacts & float16 embeddings",
    )
    args = parser.parse_args(argv)

    if args.stage == "mps-probe":
        print(json.dumps(_cmd_mps_probe(), indent=2))
        return 0

    scale: ScaleLabel = args.scale
    split: SplitLabel = args.split
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    out: dict[str, Any] = {"tenant_id": str(BENCH_TENANT_ID), "scale": scale, "split": split}

    if args.stage in {"ingest", "run-all"}:
        out["ingest"] = ingest_enterprise_rag_bench(
            bench_admin_url=args.bench_admin_url,
            bench_app_url=args.bench_app_url,
            cache_dir=args.cache_dir,
            scale=scale,
            reset_domain=args.reset_domain,
            confirm_wipe_512k=args.confirm_wipe_512k,
            resume=not args.no_resume,
        )
    if args.stage in {"oracle", "eval-layer-a", "run-all"}:
        out["layer_a"] = run_oracle_and_layer_a(
            bench_app_url=args.bench_app_url,
            cache_dir=args.cache_dir,
            scale=scale,
            split=split,
            run_oracle=not args.skip_oracle,
        )
    if args.stage == "eval-layer-b" or (args.stage == "run-all" and args.with_layer_b):
        out["layer_b"] = run_layer_b_live_eval(
            bench_app_url=args.bench_app_url,
            cache_dir=args.cache_dir,
            scale=scale,
            split=split,
            max_queries=args.max_layer_b_queries,
        )
    if args.stage == "distill-train":
        out["distill_train"] = {"status": "ready", "note": "Run against TENANT_TRAIN_CORPUS only"}

    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
