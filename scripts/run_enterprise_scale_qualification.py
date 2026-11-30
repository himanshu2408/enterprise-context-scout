#!/usr/bin/env python3
"""Sequential 48 GB MPS/PG17-Bench orchestrator for enterprise-scale qualification."""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
from pathlib import Path
from typing import Any

from context_scout.evals.enterprise_rag_bench.bulk_loader import validate_isolated_bench_target


def _release_accelerator_memory() -> None:
    gc.collect()
    try:
        import torch

        if hasattr(torch, "mps") and torch.backends.mps.is_available():
            torch.mps.empty_cache()
    except ImportError:
        pass
    try:
        import mlx.core as mx

        if hasattr(mx, "clear_cache"):
            mx.clear_cache()
    except ImportError:
        pass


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
    _release_accelerator_memory()
    return info


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Sequential enterprise-scale qualification & distillation CLI"
    )
    parser.add_argument(
        "stage",
        choices=("mps-probe", "ingest", "oracle", "eval-layer-a", "eval-layer-b", "distill-train"),
        help="Sequential pipeline stage to execute",
    )
    parser.add_argument(
        "--bench-db-url",
        default=os.environ.get(
            "SCOUT_BENCH_DB_APP_URL",
            "postgresql://scout_app_user:scout_app_pw@127.0.0.1:54330/context_scout_bench",
        ),
        help="Isolated benchmark database URL (port 54330)",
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

    from uuid import UUID

    bench_tenant = UUID("11111111-2222-4333-8444-555555555555")
    validate_isolated_bench_target(
        db_url=args.bench_db_url,
        tenant_id=bench_tenant,
        domain_id="bench_enterprise_eval",
    )
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    _release_accelerator_memory()
    print(
        json.dumps(
            {
                "stage": args.stage,
                "status": "ready",
                "bench_db_url_redacted": args.bench_db_url.rsplit("@", 1)[-1],
                "cache_dir": str(args.cache_dir),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
