#!/usr/bin/env python3
"""Sequential 48 GB MPS/PG17-Bench orchestrator for enterprise-scale qualification."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

from context_scout.evals.enterprise_rag_bench.fast_loop_subsets import (
    DEFAULT_LORA_ADAPTER_PATH,
)
from context_scout.evals.enterprise_rag_bench.hf_runner import (
    BENCH_TENANT_ID,
    ScaleLabel,
    SplitLabel,
    SubsetLabel,
    ingest_enterprise_rag_bench,
    release_accelerator_memory,
    run_layer_b_live_eval,
    run_oracle_and_layer_a,
)
from context_scout.evals.multihop_external_eval import (
    MultiHopSubsetLabel,
    run_multihop_external_eval,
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
            "eval-multihop",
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
    parser.add_argument(
        "--subset",
        choices=("full", "dev50"),
        default="full",
        help="Fast-loop ERB subset: 'full' (dev-150 / test-350) or 'dev50' (stratified dev-50)",
    )
    parser.add_argument(
        "--multihop-subset",
        choices=("full", "dev40"),
        default="dev40",
        help="MultiHopRAG subset: 'dev40' (disjoint from holdout-160) or 'full' (holdout-160)",
    )
    parser.add_argument(
        "--reuse-layer-a-cache",
        action="store_true",
        help="Streamlined Gear 2: reuse cached Layer A chunks/doc_scores in Layer B synthesis",
    )
    parser.add_argument(
        "--use-agentic-retriever",
        action="store_true",
        help="Use AgenticDocRetriever (top_docs=14, max_chunks_total=28) in Layer A",
    )
    parser.add_argument(
        "--agentic-llm",
        action="store_true",
        help="Enable live local MLX llm_complete_fn inside AgenticDocRetriever",
    )
    parser.add_argument(
        "--run-tag",
        default=None,
        help="Optional run tag suffix for reports, chunk cache, and Onyx answers.jsonl export",
    )
    parser.add_argument(
        "--lora-adapter-path",
        default=DEFAULT_LORA_ADAPTER_PATH,
        help="Optional LoRA adapter path (defaults to 'adapters/none' = disabled)",
    )
    parser.add_argument(
        "--layer-a-only",
        action="store_true",
        help="For eval-multihop: run Gear-1 retrieval only without Layer B synthesis",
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
    subset: SubsetLabel = args.subset
    mh_subset: MultiHopSubsetLabel = args.multihop_subset
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    out: dict[str, Any] = {
        "tenant_id": str(BENCH_TENANT_ID),
        "scale": scale,
        "split": split,
        "subset": subset,
        "run_tag": args.run_tag,
    }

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
            subset=subset,
            run_oracle=not args.skip_oracle,
            use_agentic_retriever=args.use_agentic_retriever or args.agentic_llm,
            use_agentic_llm=args.agentic_llm,
            run_tag=args.run_tag,
        )
    if args.stage == "eval-layer-b" or (args.stage == "run-all" and args.with_layer_b):
        out["layer_b"] = run_layer_b_live_eval(
            bench_app_url=args.bench_app_url,
            cache_dir=args.cache_dir,
            scale=scale,
            split=split,
            subset=subset,
            max_queries=args.max_layer_b_queries,
            run_tag=args.run_tag,
            lora_adapter_path=args.lora_adapter_path,
            reuse_layer_a_cache=args.reuse_layer_a_cache,
        )
    if args.stage == "eval-multihop":
        out["multihop"] = run_multihop_external_eval(
            bench_admin_url=args.bench_admin_url,
            bench_app_url=args.bench_app_url,
            cache_dir=args.cache_dir / "multihop_rag",
            tag=args.run_tag or f"{mh_subset}_run",
            subset=mh_subset,
            use_agentic_retriever=args.use_agentic_retriever or args.agentic_llm,
            use_agentic_llm=args.agentic_llm,
            reuse_layer_a_cache=args.reuse_layer_a_cache,
            run_layer_b=not args.layer_a_only,
            lora_adapter_path=args.lora_adapter_path,
        )
    if args.stage == "distill-train":
        out["distill_train"] = {"status": "ready", "note": "Run against TENANT_TRAIN_CORPUS only"}

    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
