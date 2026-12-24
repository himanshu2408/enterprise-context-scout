"""Argparse CLI definition for Enterprise Context Scout."""

from __future__ import annotations

import argparse
from pathlib import Path


def build_cli_parser() -> argparse.ArgumentParser:
    """Builds the top-level ArgumentParser for `context-scout`."""
    parser = argparse.ArgumentParser(
        prog="context-scout",
        description=(
            "Enterprise Context Scout CLI: Hardware detection, "
            "Domain scaffolding, Distillation & QLoRA Training"
        ),
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("hardware", help="Print auto-detected host hardware & memory budget")

    p_seed_demo = sub.add_parser(
        "seed-demo",
        help="Upgrade PG17 schema and seed rich local demo corpus with zero git working-tree edits",
    )
    p_seed_demo.add_argument(
        "--repo-root",
        type=Path,
        default=None,
        help="Repository root directory to index (default: current working directory)",
    )
    p_seed_demo.add_argument("--domains-dir", type=Path, default=None)
    p_seed_demo.add_argument("--tenant-id", default=None, help="Optional tenant UUID override")
    p_seed_demo.add_argument(
        "--skip-migrations",
        action="store_true",
        help="Skip running Alembic migrations prior to seeding",
    )
    p_seed_demo.add_argument(
        "--quick",
        action="store_true",
        help="Index a bounded subset strictly for fast unit-test fixtures",
    )

    p_ingest_docs = sub.add_parser(
        "ingest-docs",
        help="Ingest a folder or file of docs into FORCE-RLS doc_documents_v3 (+ dense doc_chunks)",
    )
    p_ingest_docs.add_argument(
        "path",
        type=Path,
        help="Directory or file containing supported documents (.md, .pdf, .html, .txt, ...)",
    )
    p_ingest_docs.add_argument(
        "--domain",
        "--domain-id",
        dest="domain_id",
        required=True,
        help="Target domain ID (created automatically if missing)",
    )
    p_ingest_docs.add_argument(
        "--source-type",
        default="enterprise_doc",
        help="Document source_type label stored in doc_documents_v3 (default: enterprise_doc)",
    )
    p_ingest_docs.add_argument(
        "--scope",
        action="append",
        default=[],
        dest="allowed_scopes",
        help="Allowed ACL scope (repeatable; defaults to public, public_docs, domain:<id>)",
    )
    p_ingest_docs.add_argument("--tenant-id", default=None, help="Optional tenant UUID override")
    p_ingest_docs.add_argument("--domains-dir", type=Path, default=None)
    p_ingest_docs.add_argument(
        "--replace",
        action="store_true",
        help="Replace existing V3 docs and chunks for this tenant/domain before loading",
    )
    p_ingest_docs.add_argument(
        "--skip-migrations",
        action="store_true",
        help="Skip running Alembic migrations prior to ingestion",
    )
    p_ingest_docs.add_argument(
        "--no-chunks",
        action="store_true",
        help="Load only doc_documents_v3 without embedding dense doc_chunks",
    )
    p_ingest_docs.add_argument(
        "--build-bm25s",
        action="store_true",
        help="Build optional mmap bm25s index (requires extra `retrieval-v3`)",
    )

    p_verify_be = sub.add_parser(
        "verify-backend",
        help="Run the 48-case headless backend, chatbot, and Stateless HTTP MCP authenticity suite",
    )
    p_verify_be.add_argument(
        "--postgres",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Execute against live PostgreSQL 17 (default: true)",
    )
    p_verify_be.add_argument(
        "--live-mlx",
        action="store_true",
        help="Set CONTEXT_SCOUT_USE_LIVE_MLX=1 and verify live Gemma-4 Metal execution",
    )
    p_verify_be.add_argument(
        "--vllm-url",
        default=None,
        help="Optional vLLM/SGLang OpenAI-compatible base URL override",
    )
    p_verify_be.add_argument(
        "--domain-id",
        action="append",
        default=[],
        dest="domain_ids",
        help="Optional domain_id filter (repeatable)",
    )
    p_verify_be.add_argument(
        "--fail-under-threshold",
        nargs="?",
        const=0.90,
        type=float,
        default=0.90,
        help="Minimum pass rate [0.0..1.0] required for exit code 0 (default: 0.90)",
    )
    p_verify_be.add_argument(
        "--output-json",
        type=Path,
        default=None,
        help="JSON report output path (default: /tmp/context_scout_backend_authenticity.json)",
    )
    p_verify_be.add_argument(
        "--output-md",
        type=Path,
        default=None,
        help="Markdown report output path (default: /tmp/context_scout_backend_authenticity.md)",
    )

    p_worker = sub.add_parser(
        "worker", help="Run the background IndexingWorker consuming PostgreSQL SKIP LOCKED tasks"
    )
    p_worker.add_argument(
        "--poll-interval",
        type=float,
        default=1.0,
        help="Idle poll interval in seconds (default: 1.0)",
    )
    p_worker.add_argument(
        "--max-idle-backoff",
        type=float,
        default=5.0,
        help="Maximum exponential idle backoff in seconds (default: 5.0)",
    )
    p_worker.add_argument(
        "--once",
        action="store_true",
        help="Process at most one queued task and exit cleanly",
    )

    p_init = sub.add_parser("init-domain", help="Scaffold a new specialized DomainPack")
    p_init.add_argument(
        "--domain-id", required=True, help="Snake-case domain ID (e.g. rust_core_scout)"
    )
    p_init.add_argument(
        "--kind",
        "--domain-type",
        dest="kind",
        choices=["code", "research", "knowledge", "document"],
        default="code",
        help="Domain archetype (code, knowledge, document, or research)",
    )
    p_init.add_argument("--display-name", default=None, help="Human-readable display name")
    p_init.add_argument(
        "--source-dir",
        type=Path,
        default=None,
        help="Optional default source directory to record in domain.yaml",
    )
    p_init.add_argument("--domains-dir", type=Path, default=Path("domains"))

    p_distill = sub.add_parser("distill", help="Distill RAG-conditioned JSONL from a source folder")
    p_distill.add_argument("--domain-id", required=True, help="Target domain ID")
    p_distill.add_argument(
        "--source-dir", type=Path, default=None, help="Path to code or docs folder"
    )
    p_distill.add_argument(
        "--num-samples", type=int, default=40, help="Number of samples to generate"
    )
    p_distill.add_argument("--domains-dir", type=Path, default=Path("domains"))
    p_distill.add_argument("--data-dir", type=Path, default=None)

    p_train = sub.add_parser("train", help="Train QLoRA adapter for a domain")
    p_train.add_argument("--domain-id", required=True, help="Target domain ID")
    p_train.add_argument(
        "--steps",
        "--iters",
        dest="steps",
        type=int,
        default=20,
        help="Training steps / iterations",
    )
    p_train.add_argument("--domains-dir", type=Path, default=Path("domains"))
    p_train.add_argument("--data-dir", type=Path, default=None)
    p_train.add_argument(
        "--mlx-native",
        action="store_true",
        help="Run native mlx_lm 4-bit QLoRA training on Apple Silicon GPU",
    )

    p_query = sub.add_parser(
        "query", help="Run local Scout discovery ($0) and optional handoff on a domain"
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

    p_sync = sub.add_parser(
        "sync",
        help="Incrementally sync a custom domain into PostgreSQL 17 from its live working tree",
    )
    p_sync.add_argument("--domain-id", required=True, help="Target domain ID")
    p_sync.add_argument("--domains-dir", type=Path, default=Path("domains"))

    p_bench = sub.add_parser(
        "benchmark-domain",
        help="Run a repeatable multi-category readiness benchmark on any onboarded domain",
    )
    p_bench.add_argument("--domain-id", required=True, help="Target domain ID")
    p_bench.add_argument("--domains-dir", type=Path, default=Path("domains"))
    p_bench.add_argument(
        "--max-queries", type=int, default=20, help="Number of benchmark queries to evaluate"
    )
    p_bench.add_argument(
        "--output-json", type=Path, default=None, help="Optional path to save JSON report"
    )
    p_bench.add_argument(
        "--output-md", type=Path, default=None, help="Optional path to save Markdown report"
    )
    p_bench.add_argument(
        "--live-mlx",
        action="store_true",
        help="Run live in-process MLX QLoRA inference on retrieved AST candidates",
    )

    p_db = sub.add_parser("db", help="Database schema & Alembic migration operations")
    db_sub = p_db.add_subparsers(dest="db_command", required=True)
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

    p_import = sub.add_parser(
        "import-bundle",
        help="Verify, scrub, and import an offline air-gapped .tar.gz or directory bundle",
    )
    p_import.add_argument("--domain-id", required=True, help="Target domain ID")
    p_import.add_argument(
        "--bundle-path",
        required=True,
        type=Path,
        help="Path to .tar.gz/.tar archive or directory containing manifest.json",
    )
    p_import.add_argument("--tenant-id", default=None, help="Optional tenant UUID override")
    p_import.add_argument(
        "--allowed-scope",
        action="append",
        default=[],
        dest="allowed_scopes",
        help="Default ACL scope(s) if omitted per file in manifest.json",
    )

    p_purge = sub.add_parser(
        "purge-artifact",
        help="<60s multi-store secret/artifact purge across PG17, Zoekt, and Object Store",
    )
    p_purge.add_argument("--domain-id", required=True, help="Target domain ID")
    p_purge.add_argument("--tenant-id", default=None, help="Tenant UUID (default: default tenant)")
    p_purge.add_argument("--repo-name", default=None, help="Repository name to purge")
    p_purge.add_argument("--file-path", default=None, help="File path (requires --repo-name)")
    p_purge.add_argument("--commit-sha", default=None, help="Git commit SHA to purge")
    p_purge.add_argument("--blob-sha", default=None, help="Git blob SHA to purge")
    p_purge.add_argument("--doc-id", default=None, help="Document ID to purge")
    p_purge.add_argument("--confluence-page-id", default=None, help="Confluence page ID to purge")
    p_purge.add_argument("--jira-issue-key", default=None, help="Jira issue key to purge")
    p_purge.add_argument(
        "--object-key",
        action="append",
        default=[],
        dest="object_keys",
        help="Explicit tenant-prefixed object storage key(s) to purge",
    )
    p_purge.add_argument(
        "--allowed-scope",
        action="append",
        default=[],
        dest="allowed_scopes",
        help="Principal ACL scopes used to authorize purge (default: public)",
    )

    p_rec = sub.add_parser(
        "reconcile-state",
        help="Reconcile PG17 commit, embedding, and LoRA watermarks vs Zoekt & GCS/S3 post-PITR",
    )
    p_rec.add_argument("--domain-id", required=True, help="Target domain ID")
    p_rec.add_argument("--tenant-id", default=None, help="Tenant UUID (default: default tenant)")
    p_rec.add_argument(
        "--prune-orphan-objects",
        action="store_true",
        help="Delete orphaned adapter weights/configs under domain adapters/ prefix",
    )
    p_rec.add_argument(
        "--allowed-scope",
        action="append",
        default=[],
        dest="allowed_scopes",
        help="Principal ACL scopes for reconciliation (default: public,public_eng,public_docs)",
    )

    p_mig = sub.add_parser(
        "migrate-base-model",
        help="Replay 3-source distillation/rsLoRA DAG to migrate domain adapters to a new base",
    )
    p_mig.add_argument("--target-base-model-id", required=True, help="Governed target base model")
    p_mig.add_argument(
        "--target-revision-sha256",
        default=None,
        help="64-char hex SHA-256 pinning target base model weights",
    )
    p_mig.add_argument(
        "--domain-id",
        action="append",
        default=[],
        dest="domain_ids",
        help="Domain ID(s) to migrate (defaults to all domains with specialization.yaml)",
    )
    p_mig.add_argument("--domains-dir", type=Path, default=Path("domains"))
    p_mig.add_argument("--output-root", type=Path, default=None)
    p_mig.add_argument("--storage-uri", default=None, help="gs:// or s3:// object store URI")
    p_mig.add_argument("--steps", type=int, default=8, help="SFT replay steps")
    p_mig.add_argument("--dpo-steps", type=int, default=4, help="DPO replay steps")
    p_mig.add_argument("--min-eval-f1", type=float, default=0.0, help="Minimum Task-F1 gate")
    p_mig.add_argument("--activate", action="store_true", help="Atomically activate migrated LoRA")
    p_mig.add_argument("--redistill", action="store_true", help="Force re-distillation before SFT")
    p_mig.add_argument("--tenant-id", default=None, help="Tenant UUID override")
    p_mig.add_argument("--no-register-db", action="store_true", help="Skip PG17 DB registration")

    return parser
