#!/usr/bin/env python3
"""Sequential 48 GB MPS/PG17-Bench orchestrator for enterprise-scale qualification."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from context_scout.config import ScoutSettings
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


class BenchmarkDatabaseConfigError(RuntimeError):
    """Raised when benchmark DB configuration is missing or targets the main daily-driver DB."""


def _read_dotenv_var(env_file: Path, key: str) -> str:
    if not env_file.is_file():
        return ""
    prefix = f"{key}="
    for raw_line in env_file.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or not line.startswith(prefix):
            continue
        return line[len(prefix) :].strip().strip("\"'")
    return ""


def _db_identity(url: str) -> tuple[int, str]:
    parsed = urlparse(url.strip())
    port = parsed.port if parsed.port is not None else 5432
    db_name = parsed.path.lstrip("/").strip()
    return port, db_name


def _main_db_identities(env_file: Path | None) -> set[tuple[int, str]]:
    """Reads main daily-driver DB (port, db_name) identities dynamically from ScoutSettings."""
    if env_file is not None and env_file.is_file():
        settings = ScoutSettings(_env_file=env_file)  # type: ignore[call-arg]
    else:
        settings = ScoutSettings(_env_file=None)  # type: ignore[call-arg]
    identities: set[tuple[int, str]] = set()
    for raw_url in (settings.db_app_url, settings.db_admin_url):
        if raw_url and raw_url.strip():
            identities.add(_db_identity(raw_url))
    return identities


def resolve_bench_db_url(
    explicit_url: str | None,
    *,
    env_var: str,
    cli_flag: str,
    env_file: Path | None = Path(".env"),
) -> str:
    """Resolves isolated bench DB URL from CLI or SCOUT_BENCH_DB_* only; fails closed otherwise."""
    candidate = (
        (explicit_url or "").strip()
        or os.environ.get(env_var, "").strip()
        or (_read_dotenv_var(env_file, env_var) if env_file is not None else "")
    )
    if not candidate:
        raise BenchmarkDatabaseConfigError(
            f"Benchmark database URL is unset; configure {env_var} in the environment/.env "
            f"or pass {cli_flag}. Falling back to SCOUT_DB_* is forbidden."
        )
    cand_port, cand_db = _db_identity(candidate)
    main_ids = _main_db_identities(env_file)
    if (cand_port, cand_db) in main_ids:
        raise BenchmarkDatabaseConfigError(
            f"Refusing to target main daily-driver database (port={cand_port}, db={cand_db!r}) "
            f"matched from ScoutSettings; configure an isolated benchmark database via "
            f"{env_var} or {cli_flag}."
        )
    if not cand_db or "bench" not in cand_db.lower():
        raise BenchmarkDatabaseConfigError(
            f"Refusing non-benchmark database name {cand_db!r} for {env_var}; "
            "expected an isolated benchmark database name containing 'bench'."
        )
    return candidate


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
        "--layer-a-cache-tag",
        default=None,
        help="Optional existing Layer A cache tag to reuse (e.g. 'pr91_v5') when running Gear 2",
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
        default=None,
        help=(
            "Isolated benchmark admin database URL "
            "(defaults to SCOUT_BENCH_DB_ADMIN_URL / .env; fails closed if unset)"
        ),
    )
    parser.add_argument(
        "--bench-app-url",
        default=None,
        help=(
            "Isolated benchmark app database URL "
            "(defaults to SCOUT_BENCH_DB_APP_URL / .env; fails closed if unset)"
        ),
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=Path(".cache/context_scout/benchmarks"),
        help="Gitignored cache directory for benchmark artifacts & float16 embeddings",
    )
    parser.add_argument(
        "--base-model-id",
        default=None,
        help="Optional BYO base model ID for benchmark synthesis (sets SCOUT_BENCH_BASE_MODEL_ID)",
    )
    parser.add_argument(
        "--pr",
        default=None,
        help="Optional PR/MR label for the benchmark ledger (sets SCOUT_BENCH_PR)",
    )
    parser.add_argument(
        "--why",
        default=None,
        help="Optional 1-line summary of what changed and why (sets SCOUT_BENCH_WHY)",
    )
    parser.add_argument(
        "--verdict",
        default=None,
        help="Optional verdict tag (e.g. BASELINE, PROMOTED, PASS_GATE, HOLD_GATE, REJECTED)",
    )
    parser.add_argument(
        "--categories",
        default=None,
        help="Optional comma-separated category filter (e.g. semantic,project_related)",
    )
    parser.add_argument(
        "--question-ids",
        default=None,
        help="Optional comma-separated question IDs filter (e.g. qst_0001,qst_0002)",
    )
    parser.add_argument(
        "--canary-regression-check",
        action="store_true",
        help="Permit sealed Test-350 / MH-160 canary regression run after Dev gates pass",
    )
    args = parser.parse_args(argv)
    if args.base_model_id:
        os.environ["SCOUT_BENCH_BASE_MODEL_ID"] = str(args.base_model_id).strip()
    if args.pr:
        os.environ["SCOUT_BENCH_PR"] = str(args.pr).strip()
    if args.why:
        os.environ["SCOUT_BENCH_WHY"] = str(args.why).strip()
    if args.verdict:
        os.environ["SCOUT_BENCH_VERDICT"] = str(args.verdict).strip()

    if args.stage == "mps-probe":
        print(json.dumps(_cmd_mps_probe(), indent=2))
        return 0

    needs_admin = args.stage in {"ingest", "eval-multihop", "run-all"}
    needs_app = args.stage in {
        "ingest",
        "oracle",
        "eval-layer-a",
        "eval-layer-b",
        "eval-multihop",
        "run-all",
    }
    bench_admin_url = (
        resolve_bench_db_url(
            args.bench_admin_url,
            env_var="SCOUT_BENCH_DB_ADMIN_URL",
            cli_flag="--bench-admin-url",
        )
        if needs_admin
        else ""
    )
    bench_app_url = (
        resolve_bench_db_url(
            args.bench_app_url,
            env_var="SCOUT_BENCH_DB_APP_URL",
            cli_flag="--bench-app-url",
        )
        if needs_app
        else ""
    )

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
            bench_admin_url=bench_admin_url,
            bench_app_url=bench_app_url,
            cache_dir=args.cache_dir,
            scale=scale,
            reset_domain=args.reset_domain,
            confirm_wipe_512k=args.confirm_wipe_512k,
            resume=not args.no_resume,
        )
    if args.stage in {"oracle", "eval-layer-a", "run-all"}:
        out["layer_a"] = run_oracle_and_layer_a(
            bench_app_url=bench_app_url,
            cache_dir=args.cache_dir,
            scale=scale,
            split=split,
            subset=subset,
            run_oracle=not args.skip_oracle,
            use_agentic_retriever=args.use_agentic_retriever or args.agentic_llm,
            use_agentic_llm=args.agentic_llm,
            run_tag=args.run_tag,
            categories=args.categories,
            question_ids=args.question_ids,
            canary_regression_check=args.canary_regression_check,
        )
    if args.stage == "eval-layer-b" or (args.stage == "run-all" and args.with_layer_b):
        out["layer_b"] = run_layer_b_live_eval(
            bench_app_url=bench_app_url,
            cache_dir=args.cache_dir,
            scale=scale,
            split=split,
            subset=subset,
            max_queries=args.max_layer_b_queries,
            run_tag=args.run_tag,
            lora_adapter_path=args.lora_adapter_path,
            reuse_layer_a_cache=args.reuse_layer_a_cache or bool(args.layer_a_cache_tag),
            layer_a_cache_tag=args.layer_a_cache_tag,
            categories=args.categories,
            question_ids=args.question_ids,
            canary_regression_check=args.canary_regression_check,
        )
    if args.stage == "eval-multihop":
        out["multihop"] = run_multihop_external_eval(
            bench_admin_url=bench_admin_url,
            bench_app_url=bench_app_url,
            cache_dir=args.cache_dir / "multihop_rag",
            tag=args.run_tag or f"{mh_subset}_run",
            subset=mh_subset,
            use_agentic_retriever=args.use_agentic_retriever or args.agentic_llm,
            use_agentic_llm=args.agentic_llm,
            reuse_layer_a_cache=args.reuse_layer_a_cache or bool(args.layer_a_cache_tag),
            layer_a_cache_tag=args.layer_a_cache_tag,
            run_layer_b=not args.layer_a_only,
            lora_adapter_path=args.lora_adapter_path,
            base_model_id=args.base_model_id,
            canary_regression_check=args.canary_regression_check,
        )
    if args.stage == "distill-train":
        out["distill_train"] = {"status": "ready", "note": "Run against TENANT_TRAIN_CORPUS only"}

    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
