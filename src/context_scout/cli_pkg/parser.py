"""Argparse CLI definition for Enterprise Context Scout.

Exposes 5 grouped top-level commands (``init``, ``index``, ``query``, ``ops``,
``lora``) while preserving hidden legacy flat aliases for script and test
compatibility.
"""

from __future__ import annotations

import argparse
from pathlib import Path


def _add_seed_demo_args(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--repo-root",
        type=Path,
        default=None,
        help="Repository root directory to index (default: current working directory)",
    )
    p.add_argument("--domains-dir", type=Path, default=None)
    p.add_argument("--tenant-id", default=None, help="Optional tenant UUID override")
    p.add_argument(
        "--skip-migrations",
        action="store_true",
        help="Skip running Alembic migrations prior to seeding",
    )
    p.add_argument(
        "--quick",
        action="store_true",
        help="Index a bounded subset strictly for fast unit-test fixtures",
    )


def _add_ingest_docs_args(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "path",
        type=Path,
        help="Directory or file containing supported documents (.md, .pdf, .html, .txt, ...)",
    )
    p.add_argument(
        "--domain",
        "--domain-id",
        dest="domain_id",
        required=True,
        help="Target domain ID (created automatically if missing)",
    )
    p.add_argument(
        "--source-type",
        default="enterprise_doc",
        help="Document source_type label stored in doc_documents_v3 (default: enterprise_doc)",
    )
    p.add_argument(
        "--scope",
        action="append",
        default=[],
        dest="allowed_scopes",
        help="Allowed ACL scope (repeatable; defaults to public, public_docs, domain:<id>)",
    )
    p.add_argument("--tenant-id", default=None, help="Optional tenant UUID override")
    p.add_argument("--domains-dir", type=Path, default=None)
    p.add_argument(
        "--replace",
        action="store_true",
        help="Replace existing V3 docs and chunks for this tenant/domain before loading",
    )
    p.add_argument(
        "--skip-migrations",
        action="store_true",
        help="Skip running Alembic migrations prior to ingestion",
    )
    p.add_argument(
        "--no-chunks",
        action="store_true",
        help="Load only doc_documents_v3 without embedding dense doc_chunks",
    )
    p.add_argument(
        "--build-bm25s",
        action="store_true",
        help="Build optional mmap bm25s index (requires extra `retrieval-v3`)",
    )


def _add_verify_backend_args(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--postgres",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Execute against live PostgreSQL 17 (default: true)",
    )
    p.add_argument(
        "--live-mlx",
        action="store_true",
        help="Set CONTEXT_SCOUT_USE_LIVE_MLX=1 and verify live Gemma-4 Metal execution",
    )
    p.add_argument(
        "--vllm-url",
        default=None,
        help="Optional vLLM/SGLang OpenAI-compatible base URL override",
    )
    p.add_argument(
        "--domain-id",
        action="append",
        default=[],
        dest="domain_ids",
        help="Optional domain_id filter (repeatable)",
    )
    p.add_argument(
        "--fail-under-threshold",
        nargs="?",
        const=0.90,
        type=float,
        default=0.90,
        help="Minimum pass rate [0.0..1.0] required for exit code 0 (default: 0.90)",
    )
    p.add_argument(
        "--output-json",
        type=Path,
        default=None,
        help="JSON report output path (default: /tmp/context_scout_backend_authenticity.json)",
    )
    p.add_argument(
        "--output-md",
        type=Path,
        default=None,
        help="Markdown report output path (default: /tmp/context_scout_backend_authenticity.md)",
    )


def _add_worker_args(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--poll-interval",
        type=float,
        default=1.0,
        help="Idle poll interval in seconds (default: 1.0)",
    )
    p.add_argument(
        "--max-idle-backoff",
        type=float,
        default=5.0,
        help="Maximum exponential idle backoff in seconds (default: 5.0)",
    )
    p.add_argument(
        "--once",
        action="store_true",
        help="Process at most one queued task and exit cleanly",
    )


def _add_init_domain_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--domain-id", required=True, help="Snake-case domain ID (e.g. rust_core_scout)")
    p.add_argument(
        "--kind",
        "--domain-type",
        dest="kind",
        choices=["code", "research", "knowledge", "document"],
        default="code",
        help="Domain archetype (code, knowledge, document, or research)",
    )
    p.add_argument("--display-name", default=None, help="Human-readable display name")
    p.add_argument(
        "--source-dir",
        type=Path,
        default=None,
        help="Optional default source directory to record in domain.yaml",
    )
    p.add_argument("--domains-dir", type=Path, default=Path("domains"))


def _add_distill_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--domain-id", required=True, help="Target domain ID")
    p.add_argument("--source-dir", type=Path, default=None, help="Path to code or docs folder")
    p.add_argument("--num-samples", type=int, default=40, help="Number of samples to generate")
    p.add_argument("--domains-dir", type=Path, default=Path("domains"))
    p.add_argument("--data-dir", type=Path, default=None)


def _add_train_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--domain-id", required=True, help="Target domain ID")
    p.add_argument(
        "--steps",
        "--iters",
        dest="steps",
        type=int,
        default=20,
        help="Training steps / iterations",
    )
    p.add_argument("--domains-dir", type=Path, default=Path("domains"))
    p.add_argument("--data-dir", type=Path, default=None)
    p.add_argument(
        "--mlx-native",
        action="store_true",
        help="Run native mlx_lm 4-bit QLoRA training on Apple Silicon GPU",
    )


def _add_benchmark_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--domain-id", required=True, help="Target domain ID")
    p.add_argument("--domains-dir", type=Path, default=Path("domains"))
    p.add_argument(
        "--max-queries", type=int, default=20, help="Number of benchmark queries to evaluate"
    )
    p.add_argument(
        "--output-json", type=Path, default=None, help="Optional path to save JSON report"
    )
    p.add_argument(
        "--output-md", type=Path, default=None, help="Optional path to save Markdown report"
    )
    p.add_argument(
        "--live-mlx",
        action="store_true",
        help="Run live in-process MLX QLoRA inference on retrieved AST candidates",
    )


def _add_db_subparsers(p: argparse.ArgumentParser) -> None:
    db_sub = p.add_subparsers(dest="db_command", required=True)
    p_db_upgrade = db_sub.add_parser(
        "upgrade", help="Run squawk-safe Alembic migrations to target revision"
    )
    p_db_upgrade.add_argument(
        "--revision",
        default="head",
        help="Target Alembic revision (default: head)",
    )
    p_db_upgrade.add_argument(
        "--from-postgres-env",
        action="store_true",
        help="Construct admin DSN from POSTGRES_HOST/PORT/USER/ADMIN_PASSWORD/DB env vars",
    )
    p_db_downgrade = db_sub.add_parser("downgrade", help="Run Alembic downgrade to target revision")
    p_db_downgrade.add_argument(
        "--revision",
        default="-1",
        help="Target Alembic downgrade revision (default: -1)",
    )
    p_db_downgrade.add_argument(
        "--from-postgres-env",
        action="store_true",
        help="Construct admin DSN from POSTGRES_HOST/PORT/USER/ADMIN_PASSWORD/DB env vars",
    )


def _add_import_bundle_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--domain-id", required=True, help="Target domain ID")
    p.add_argument(
        "--bundle-path",
        required=True,
        type=Path,
        help="Path to .tar.gz/.tar archive or directory containing manifest.json",
    )
    p.add_argument("--tenant-id", default=None, help="Optional tenant UUID override")
    p.add_argument(
        "--allowed-scope",
        action="append",
        default=[],
        dest="allowed_scopes",
        help="Default ACL scope(s) if omitted per file in manifest.json",
    )


def _add_purge_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--domain-id", required=True, help="Target domain ID")
    p.add_argument("--tenant-id", default=None, help="Tenant UUID (default: default tenant)")
    p.add_argument("--repo-name", default=None, help="Repository name to purge")
    p.add_argument("--file-path", default=None, help="File path (requires --repo-name)")
    p.add_argument("--commit-sha", default=None, help="Git commit SHA to purge")
    p.add_argument("--blob-sha", default=None, help="Git blob SHA to purge")
    p.add_argument("--doc-id", default=None, help="Document ID to purge")
    p.add_argument("--confluence-page-id", default=None, help="Confluence page ID to purge")
    p.add_argument("--jira-issue-key", default=None, help="Jira issue key to purge")
    p.add_argument(
        "--object-key",
        action="append",
        default=[],
        dest="object_keys",
        help="Explicit tenant-prefixed object storage key(s) to purge",
    )
    p.add_argument(
        "--allowed-scope",
        action="append",
        default=[],
        dest="allowed_scopes",
        help="Principal ACL scopes used to authorize purge (default: public)",
    )


def _add_reconcile_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--domain-id", required=True, help="Target domain ID")
    p.add_argument("--tenant-id", default=None, help="Tenant UUID (default: default tenant)")
    p.add_argument(
        "--prune-orphan-objects",
        action="store_true",
        help="Delete orphaned adapter weights/configs under domain adapters/ prefix",
    )
    p.add_argument(
        "--allowed-scope",
        action="append",
        default=[],
        dest="allowed_scopes",
        help="Principal ACL scopes for reconciliation (default: public,public_eng,public_docs)",
    )


def _add_migrate_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--target-base-model-id", required=True, help="Governed target base model")
    p.add_argument(
        "--target-revision-sha256",
        default=None,
        help="64-char hex SHA-256 pinning target base model weights",
    )
    p.add_argument(
        "--domain-id",
        action="append",
        default=[],
        dest="domain_ids",
        help="Domain ID(s) to migrate (defaults to all domains with specialization.yaml)",
    )
    p.add_argument("--domains-dir", type=Path, default=Path("domains"))
    p.add_argument("--output-root", type=Path, default=None)
    p.add_argument("--storage-uri", default=None, help="gs:// or s3:// object store URI")
    p.add_argument("--steps", type=int, default=8, help="SFT replay steps")
    p.add_argument("--dpo-steps", type=int, default=4, help="DPO replay steps")
    p.add_argument("--min-eval-f1", type=float, default=0.0, help="Minimum Task-F1 gate")
    p.add_argument("--activate", action="store_true", help="Atomically activate migrated LoRA")
    p.add_argument("--redistill", action="store_true", help="Force re-distillation before SFT")
    p.add_argument("--tenant-id", default=None, help="Tenant UUID override")
    p.add_argument("--no-register-db", action="store_true", help="Skip PG17 DB registration")


def build_cli_parser() -> argparse.ArgumentParser:
    """Builds the top-level ArgumentParser for `context-scout`."""
    parser = argparse.ArgumentParser(
        prog="context-scout",
        description=(
            "Enterprise Context Scout CLI — self-hosted, FORCE-RLS context server "
            "(`init`, `index`, `query`, `ops`, `lora`)"
        ),
    )
    sub = parser.add_subparsers(
        dest="command",
        required=True,
        metavar="{init,index,query,ops,lora}",
    )

    # 1. init — hardware check + Alembic upgrade + seed demo corpora
    p_init_grp = sub.add_parser(
        "init",
        help="Detect hardware, run Alembic migrations, and seed local demo corpora",
    )
    _add_seed_demo_args(p_init_grp)
    p_init_grp.add_argument(
        "--skip-hardware",
        action="store_true",
        help="Skip printing the detected host hardware summary",
    )
    p_init_grp.add_argument(
        "--hardware-only",
        action="store_true",
        help="Only print auto-detected host hardware & memory budget without touching PG17",
    )

    # 2. index — docs / repo / sync / bundle
    p_index_grp = sub.add_parser(
        "index",
        help="Index documents, code repositories, or offline air-gapped bundles",
    )
    idx_sub = p_index_grp.add_subparsers(dest="index_command", required=True)
    p_idx_docs = idx_sub.add_parser(
        "docs",
        help="Ingest a folder or file of docs into FORCE-RLS doc_documents_v3 (+ doc_chunks)",
    )
    _add_ingest_docs_args(p_idx_docs)

    p_idx_repo = idx_sub.add_parser(
        "repo",
        help="Scaffold a DomainPack and optionally sync it incrementally into PostgreSQL 17",
    )
    _add_init_domain_args(p_idx_repo)
    p_idx_repo.add_argument(
        "--sync",
        action="store_true",
        help="Immediately run an incremental sync after registering the domain",
    )
    p_idx_repo.add_argument(
        "--sync-only",
        action="store_true",
        help="Skip scaffolding and incrementally sync an existing domain",
    )

    p_idx_bundle = idx_sub.add_parser(
        "bundle",
        help="Verify, scrub, and import an offline air-gapped .tar.gz or directory bundle",
    )
    _add_import_bundle_args(p_idx_bundle)

    # 3. query — local Scout discovery
    p_query = sub.add_parser(
        "query",
        help="Run local Scout discovery ($0) and optional handoff on a domain",
    )
    p_query.add_argument("--domain-id", required=True, help="Target domain ID")
    p_query.add_argument("--prompt", required=True, help="Engineering or research query")
    p_query.add_argument(
        "--handoff-apply",
        action="store_true",
        help="Run Execution Model handoff after Pre-Flight Gate passes",
    )
    p_query.add_argument(
        "--repo-root",
        type=Path,
        default=None,
        help="Optional target Git repository root for worktree patch verification",
    )
    p_query.add_argument("--domains-dir", type=Path, default=Path("domains"))

    # 4. ops — worker / db / verify / benchmark / purge / reconcile
    p_ops_grp = sub.add_parser(
        "ops",
        help="Operations: worker, db migrations, verify, benchmark, purge, and reconcile",
    )
    ops_sub = p_ops_grp.add_subparsers(dest="ops_command", required=True)
    _add_worker_args(
        ops_sub.add_parser(
            "worker",
            help="Run the background IndexingWorker consuming PostgreSQL SKIP LOCKED tasks",
        )
    )
    _add_db_subparsers(
        ops_sub.add_parser("db", help="Database schema & Alembic migration operations")
    )
    _add_verify_backend_args(
        ops_sub.add_parser(
            "verify",
            help=(
                "Run the 60-case headless backend, chatbot, and Stateless HTTP MCP "
                "authenticity suite"
            ),
        )
    )
    _add_benchmark_args(
        ops_sub.add_parser(
            "benchmark",
            help="Run a repeatable multi-category readiness benchmark on any onboarded domain",
        )
    )
    _add_purge_args(
        ops_sub.add_parser(
            "purge",
            help="<60s multi-store secret/artifact purge across PG17, Zoekt, and Object Store",
        )
    )
    _add_reconcile_args(
        ops_sub.add_parser(
            "reconcile",
            help=(
                "Reconcile PG17 commit, embedding, and LoRA watermarks vs Zoekt & GCS/S3 post-PITR"
            ),
        )
    )

    # 5. lora — distill / train / migrate
    p_lora_grp = sub.add_parser(
        "lora",
        help="BYO adapter specialization: distill, train, and base-model migrate",
    )
    lora_sub = p_lora_grp.add_subparsers(dest="lora_command", required=True)
    _add_distill_args(
        lora_sub.add_parser("distill", help="Distill RAG-conditioned JSONL from a source folder")
    )
    _add_train_args(lora_sub.add_parser("train", help="Train QLoRA adapter for a domain"))
    _add_migrate_args(
        lora_sub.add_parser(
            "migrate",
            help="Replay 3-source distillation/rsLoRA DAG to migrate domain adapters to a new base",
        )
    )

    # Hidden legacy flat aliases (backwards-compatible for scripts, CI, and tests)
    # Omitting `help` keeps them out of `context-scout --help` while remaining parseable.
    def _hidden(name: str) -> argparse.ArgumentParser:
        return sub.add_parser(name)

    _hidden("hardware")
    _add_seed_demo_args(_hidden("seed-demo"))
    _add_ingest_docs_args(_hidden("ingest-docs"))
    _add_verify_backend_args(_hidden("verify-backend"))
    _add_worker_args(_hidden("worker"))
    _add_init_domain_args(_hidden("init-domain"))
    _add_distill_args(_hidden("distill"))
    _add_train_args(_hidden("train"))
    p_sync = _hidden("sync")
    p_sync.add_argument("--domain-id", required=True, help="Target domain ID")
    p_sync.add_argument("--domains-dir", type=Path, default=Path("domains"))
    _add_benchmark_args(_hidden("benchmark-domain"))
    _add_db_subparsers(_hidden("db"))
    _add_import_bundle_args(_hidden("import-bundle"))
    _add_purge_args(_hidden("purge-artifact"))
    _add_reconcile_args(_hidden("reconcile-state"))
    _add_migrate_args(_hidden("migrate-base-model"))

    return parser
