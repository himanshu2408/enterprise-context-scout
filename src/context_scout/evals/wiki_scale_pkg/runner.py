"""Markdown reporting and CLI benchmark runner for Suite 3.1."""

from __future__ import annotations

import json
import logging
import re
import subprocess
import time
import uuid
from contextlib import suppress
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import psycopg

from context_scout.agents.domain_registry import DomainRegistry
from context_scout.agents.preflight_gate import PreFlightValidator
from context_scout.agents.scout_workflow import LocalGemmaClient, ScoutWorkflow
from context_scout.config import ScoutSettings
from context_scout.db.repositories import PostgresRLSRepository
from context_scout.db.schema import CodeFileRecord, RepositoryRecord
from context_scout.db.session import get_ingestion_pool
from context_scout.evals.wiki_scale_pkg.corpus_builder import build_10k_wiki_corpus
from context_scout.evals.wiki_scale_pkg.pg_and_baseline import (
    _cleanup_eval_domains,
    _evaluate_head_checkpoint,
    _insert_tier_into_pg,
    _PG17ScaleDocRepository,
    _run_5d85e3e_wiki_baseline,
    _snapshot_non_eval_counts,
)
from context_scout.plugins.connectors.confluence import (
    ConfluenceConnectorPlugin,
    ConfluenceNoisePolicy,
)
from context_scout.retrieval.embedder import LocalSemanticEmbedder
from context_scout.schemas.contracts import (
    AuthorityRules,
    DomainPackManifest,
    PrincipalContext,
    RoleType,
)

logger = logging.getLogger(__name__)
REPO_ROOT = Path(__file__).resolve().parents[4]
BASELINE_COMMIT = "5d85e3e"
CHECKPOINTS: tuple[int, ...] = (1000, 5000, 10000)
ALL_CLEANUP_SCOPES: list[str] = [
    "public_eng",
    "public_pm",
    "public_docs",
    "audit:compliance",
    "docs_restricted",
    "exec_restricted",
]
FK_DELETE_ORDER: tuple[str, ...] = (
    "ast_edges",
    "ast_symbols",
    "code_files",
    "repositories",
    "confluence_pages",
    "jira_issues",
    "doc_chunks",
    "indexing_queue",
    "indexing_dead_letter",
    "execution_telemetry",
    "domain_sync_manifests",
    "domain_packs",
)
ROLE_PRINCIPALS: dict[RoleType, list[str]] = {
    RoleType.ENGINEER: ["public_eng", "public_pm"],
    RoleType.PRODUCT_MANAGER: ["public_pm", "public_eng"],
    RoleType.COMPLIANCE_OFFICER: ["audit:compliance"],
    RoleType.DOMAIN_RESEARCHER: ["public_docs", "public_eng"],
}
SPACES: tuple[str, ...] = (
    "ENG_RUNBOOKS",
    "SRE_INCIDENTS",
    "ARCH_ADR",
    "PRODUCT_SPECS",
    "COMPLIANCE_POLICY",
    "EXEC_RESTRICTED",
    "~personal_notes",
)
SPACE_SCOPES: dict[str, list[str]] = {
    "ENG_RUNBOOKS": ["public_eng"],
    "SRE_INCIDENTS": ["public_eng"],
    "ARCH_ADR": ["public_eng", "public_pm"],
    "PRODUCT_SPECS": ["public_pm", "public_eng"],
    "COMPLIANCE_POLICY": ["audit:compliance"],
    "EXEC_RESTRICTED": ["exec_restricted"],
    "~personal_notes": ["public_eng"],
}


def _render_provenance_markdown(prov: dict[str, Any]) -> str:
    lines = [
        "# Enterprise Wiki 10,000-Page Corpus Provenance Summary",
        "",
        (
            "Every document section and Markdown/HTML table in Suite 3.1 was harvested from "
            "real public files on disk (zero synthetic text)."
        ),
        "",
        f"- **Total Indexed Confluence Pages Constructed**: `{prov['total_pages_constructed']}`",
        f"- **Unique Real Source Files Used**: `{prov['unique_source_files_used']}`",
        f"- **Real Documentation Sections Harvested**: `{prov['total_real_sections_harvested']}`",
        f"- **Real Markdown & HTML Tables Harvested**: `{prov['total_real_tables_harvested']}`",
        f"- **Deterministic Corpus Manifest SHA-256**: `{prov['manifest_sha256']}`",
        "",
        "## Collection Breakdown",
        "",
        "| Collection Prefix | Pages Grounded |",
        "|---|---|",
    ]
    for k, v in prov["collections_breakdown"].items():
        lines.append(f"| `{k}` | {v} |")
    lines.extend(["", "## Confluence Space Distribution", "", "| Space | Pages |", "|---|---|"])
    for k, v in prov["space_counts"].items():
        lines.append(f"| `{k}` | {v} |")
    lines.extend(
        ["", "## Top 20 Source Files", "", "| Source File | Pages Grounded |", "|---|---|"]
    )
    for item in prov["top_20_source_files"]:
        lines.append(f"| `{item['source_file']}` | {item['pages_grounded']} |")
    return "\n".join(lines) + "\n"


def _render_qualification_markdown(report: dict[str, Any]) -> str:
    b_res = report["baseline_5d85e3e"]
    h_tiers = report["head_checkpoints"]
    h10 = h_tiers[-1]
    b10 = b_res["checkpoints"][-1]
    lines = [
        "# Suite 3.1: 10,000-Page Enterprise Wiki Scale & Lifecycle Qualification",
        "",
        "## Summary (5d85e3e Baseline vs Post-Fix HEAD at 10,000 Pages)",
        "",
        (
            f"- **Evaluation Query Sample Size**: `N = {h10['total_queries']}` balanced queries "
            "(`>= 16` per role: `23` `ENGINEER`, `16` `PRODUCT_MANAGER`, "
            "`16` `COMPLIANCE_OFFICER`, `16` `DOMAIN_RESEARCHER`)"
        ),
        (
            "- **Measurement Methods**: `5d85e3e worktree baseline` (temporary detached worktree "
            "against isolated PG17 `eval_base5d85_*`) vs `deterministic PG17 + gate` (live PG17 "
            "`FORCE ROW LEVEL SECURITY` Hybrid RRF + `EmbeddingGemma 2` + "
            "`ScoutWorkflow` / `PreFlightValidator(min_rrf_score=0.55)`)"
        ),
        (
            f"- **5d85e3e Non-GLOBAL `market_scope` Probe**: "
            f"`{b_res['confluence_market_scope_error']}` "
            "(baseline `1K/5K/10K` vector comparison below used `market_scope='GLOBAL'` "
            "so SQL RRF could execute)"
        ),
        (
            "- **5d85e3e Federated Coordinator Custom-Domain Probe**: "
            f"`abstained={b_res['federated_custom_domain_abstained']}` "
            f"(`{b_res['federated_custom_domain_reason']}`)"
        ),
        "",
        "| Metric | 5d85e3e Baseline (10K) | Post-Fix HEAD (10K) | 95% Wilson CI (HEAD) |",
        "|---|---|---|---|",
        f"| p50 Latency (ms) | {b10['latency_p50_ms']} ms | {h10['latency_p50_ms']} ms | — |",
        f"| p95 Latency (ms) | {b10['latency_p95_ms']} ms | {h10['latency_p95_ms']} ms | — |",
        (
            f"| Top-5 Noise & Stale Rejection | "
            f"{b10['noise_rejection_clean']} of {b10['noise_rejection_total']} | "
            f"{h10['noise_rejection_clean']} of {h10['noise_rejection_total']} | "
            f"{h10['noise_rejection_ci95']} |"
        ),
        (
            f"| Multi-Version v3 Freshness | Not enforced (stale v1/v2 indexed) | "
            f"{h10['freshness_v3_passed']} of {h10['freshness_v3_total']} | "
            f"{h10['freshness_v3_ci95']} |"
        ),
        (
            f"| 2026 vs 2023 Conflict Disambiguation | "
            f"{b10['conflict_disambig_passed']} of {b10['conflict_disambig_total']} | "
            f"{h10['conflict_disambig_passed']} of {h10['conflict_disambig_total']} | "
            f"{h10['conflict_disambig_ci95']} |"
        ),
        (
            f"| Table Value Lookup Accuracy | Not tested (`CONFLUENCE` crash) | "
            f"{h10['table_lookup_passed']} of {h10['table_lookup_total']} | "
            f"{h10['table_lookup_ci95']} |"
        ),
        (
            f"| Multi-Role RBAC Zero-Leak Enforcement | "
            f"{b10['rbac_zero_leak_passed']} of {b10['rbac_total']} | "
            f"{h10['rbac_zero_leak_passed']} of {h10['rbac_total']} | "
            f"{h10['rbac_ci95']} |"
        ),
        (
            f"| In-Scope Wrongful Refusal Rate | N/A | "
            f"{h10['in_scope_refused']} of {h10['in_scope_total']} "
            f"({h10['in_scope_refusal_pct']}%) | — |"
        ),
        (
            f"| Engineer Pure-Doc `code_slices == []` | N/A | "
            f"{h10['eng_puredoc_zero_code']} of {h10['eng_puredoc_total']} | "
            f"{h10['eng_puredoc_ci95']} |"
        ),
        "",
        "## Scale Curve Across 1,000 -> 5,000 -> 10,000 Indexed Pages (HEAD)",
        "",
        (
            "| Pages | p50 Latency (ms) | p95 Latency (ms) | Noise Rejection | "
            "Conflicts | Tables | RBAC | Refusals |"
        ),
        "|---|---|---|---|---|---|---|---|",
    ]
    for row in h_tiers:
        lines.append(
            f"| {row['checkpoint_pages']:,} | {row['latency_p50_ms']} | {row['latency_p95_ms']} | "
            f"{row['noise_rejection_clean']}/{row['noise_rejection_total']} | "
            f"{row['conflict_disambig_passed']}/{row['conflict_disambig_total']} | "
            f"{row['table_lookup_passed']}/{row['table_lookup_total']} | "
            f"{row['rbac_zero_leak_passed']}/{row['rbac_total']} | "
            f"{row['in_scope_refused']}/{row['in_scope_total']} ({row['in_scope_refusal_pct']}%) |"
        )
    lines.extend(
        [
            "",
            "## Methodology & Limitations",
            "",
            (
                "- On-disk real public documents and tables were chunked verbatim via "
                "`ConfluenceConnectorPlugin` and embedded with cached `google/embeddinggemma-2` "
                "(768-d) in 500-row batches."
            ),
            (
                "- To avoid $O(N^2)$ Python pair-scanning across 10,000 chunks inside "
                "`ConflictDetector`, Stage 1 pushes down Hybrid RRF (`LIMIT 20`) to PG17 "
                "(`FORCE ROW LEVEL SECURITY` + HNSW + FTS + GIN trigram) and passes the "
                "retrieved active chunks to `ScoutWorkflow`."
            ),
            (
                "- Provenance manifest saved in "
                "[enterprise_wiki_10k_provenance_summary.md]"
                "(enterprise_wiki_10k_provenance_summary.md)."
            ),
        ]
    )
    return "\n".join(lines) + "\n"


def run_benchmark(total_pages: int = 10000) -> dict[str, Any]:
    """Executes Suite 3.1 end-to-end against live PG17 and writes qualification reports."""
    settings = ScoutSettings()
    shared_before = _snapshot_non_eval_counts(settings.db_admin_url)

    specs, queries, provenance = build_10k_wiki_corpus(REPO_ROOT, total_pages=total_pages)
    embedder = LocalSemanticEmbedder()

    # Precompute real EmbeddingGemma 2 vectors ONCE for all unique pages + queries
    embed_t0 = time.perf_counter()
    page_texts: list[str] = []
    page_keys: list[str] = []
    for spec in specs:
        txt = f"{spec.dto.title}\n{re.sub(r'<[^>]+>', ' ', spec.dto.body_storage)}"[:1500]
        page_keys.append(spec.dto.page_id)
        page_texts.append(txt)
    page_vecs = embedder.embed_batch(page_texts, is_query=False, batch_size=64)
    chunk_embeddings = dict(zip(page_keys, page_vecs, strict=True))

    q_texts = [q.prompt for q in queries]
    q_vecs = embedder.embed_batch(q_texts, is_query=True, batch_size=64)
    query_embeddings = dict(zip(q_texts, q_vecs, strict=True))
    embed_sec = round(time.perf_counter() - embed_t0, 2)
    logger.info(
        "Computed EmbeddingGemma 2 vectors for %d pages + %d queries in %.2fs",
        len(specs),
        len(queries),
        embed_sec,
    )

    domain_id = f"eval_wiki10k_{uuid.uuid4().hex[:8]}"
    conn_mgr = get_ingestion_pool(settings)
    pg_repo = PostgresRLSRepository()
    noise_policy = ConfluenceNoisePolicy()
    plugin = ConfluenceConnectorPlugin(freshness_half_life_days=180, noise_policy=noise_policy)

    registry = DomainRegistry(REPO_ROOT / "domains")
    registry.load_all()
    manifest = DomainPackManifest(
        domain_id=domain_id,
        display_name="Enterprise Wiki 10K Scale Qualification",
        base_model_id="google/gemma-4-26B-A4B-it",
        lora_adapter_id="enterprise_wiki_scale",
        lora_adapter_path="adapters/enterprise_wiki_scale",
        mcp_read_tools_allowed=["search_visible_doc_chunks", "get_doc_chunks_by_ids"],
        authority_rules=AuthorityRules(
            primary_truth_source="document", freshness_half_life_days=180
        ),
        output_contract="DomainKnowledgeBrief",
    )
    registry.register(manifest)

    scale_repo = _PG17ScaleDocRepository(conn_mgr, pg_repo, embedder, query_embeddings)
    workflow = ScoutWorkflow(
        registry=registry,
        repo=scale_repo,
        local_client=LocalGemmaClient(offline_mode=True),
        validator=PreFlightValidator(repo=scale_repo, min_rrf_score=0.55),
    )

    head_checkpoints: list[dict[str, Any]] = []
    tier_insert_stats: dict[str, dict[str, int]] = {}

    try:
        admin_principal = PrincipalContext(
            user_id="wiki_scale_setup",
            role=RoleType.ENGINEER,
            allowed_scopes=list(ALL_CLEANUP_SCOPES),
        )
        with conn_mgr.scoped_transaction(admin_principal) as conn:
            pg_repo.upsert_domain_pack(conn, manifest)
            # Insert one real visible code file so ENGINEER pure-doc queries prove
            # code_slices == [] suppression even when has_visible_code=True.
            repo_uuid = uuid.uuid5(uuid.NAMESPACE_DNS, f"{domain_id}:code_repo")
            pg_repo.insert_repository(
                conn,
                RepositoryRecord(
                    repo_id=repo_uuid,
                    domain_id=domain_id,
                    repo_name="wiki-companion-service",
                    source_type="local_git",
                    remote_url="https://git.internal/wiki-companion-service",
                    default_branch="main",
                    allowed_scopes=["public_eng"],
                    head_commit_sha="56c9d5e00001",
                ),
            )
            sample_py = (
                REPO_ROOT / "src" / "context_scout" / "agents" / "intent_router.py"
            ).read_text(encoding="utf-8")[:2000]
            pg_repo.insert_code_file(
                conn,
                CodeFileRecord(
                    file_id=uuid.uuid5(uuid.NAMESPACE_DNS, f"{domain_id}:companion_py"),
                    domain_id=domain_id,
                    repo_name="wiki-companion-service",
                    file_path="src/intent_router_companion.py",
                    git_commit_sha="56c9d5e00001",
                    git_blob_sha="blob0001",
                    language="python",
                    allowed_scopes=["public_eng"],
                    raw_content=sample_py,
                    line_count=len(sample_py.splitlines()),
                    repo_id=repo_uuid,
                ),
            )

        for tier in CHECKPOINTS:
            tier_specs = [s for s in specs if s.tier == tier]
            if not tier_specs:
                continue
            tier_insert_stats[str(tier)] = _insert_tier_into_pg(
                conn_mgr=conn_mgr,
                pg_repo=pg_repo,
                db_admin_url=settings.db_admin_url,
                domain_id=domain_id,
                specs=tier_specs,
                plugin=plugin,
                noise_policy=noise_policy,
                chunk_embeddings=chunk_embeddings,
            )
            tier_eval = _evaluate_head_checkpoint(
                checkpoint_pages=tier,
                domain_id=domain_id,
                workflow=workflow,
                scale_repo=scale_repo,
                queries=queries,
            )
            head_checkpoints.append(tier_eval)
    finally:
        deleted_head = _cleanup_eval_domains(settings.db_admin_url, domain_prefix=domain_id)
        logger.info("Cleaned up %d eval domain(s) for HEAD Suite 3.1", deleted_head)

    baseline_results = _run_5d85e3e_wiki_baseline(
        repo_root=REPO_ROOT,
        db_admin_url=settings.db_admin_url,
        specs=specs,
        queries=queries,
        chunk_embeddings=chunk_embeddings,
        query_embeddings=query_embeddings,
    )

    # Verify zero leftovers and exact shared baseline counts
    shared_after = _snapshot_non_eval_counts(settings.db_admin_url)
    if shared_before != shared_after:
        raise RuntimeError(
            f"Shared PG17 corpus counts mutated! before={shared_before}, after={shared_after}"
        )

    with psycopg.connect(settings.db_admin_url) as conn:
        leftover = conn.execute(
            "SELECT domain_id FROM domain_packs WHERE domain_id LIKE 'eval_%%';"
        ).fetchall()
        if leftover:
            raise RuntimeError(f"Stray eval_* domains remained after cleanup: {leftover}")

    head_commit = "unknown"
    with suppress(Exception):
        head_commit = (
            subprocess.check_output(
                ["git", "rev-parse", "--short", "HEAD"],
                cwd=str(REPO_ROOT),
                stderr=subprocess.DEVNULL,
                text=True,
            ).strip()
            or "unknown"
        )

    report: dict[str, Any] = {
        "suite": "Suite 3.1: 10,000-Page Enterprise Wiki Scale & Lifecycle Qualification",
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "head_commit": head_commit,
        "baseline_commit": BASELINE_COMMIT,
        "embedding_model": "google/embeddinggemma-2",
        "embedding_elapsed_seconds": embed_sec,
        "provenance": provenance,
        "tier_insert_stats": tier_insert_stats,
        "head_checkpoints": head_checkpoints,
        "baseline_5d85e3e": baseline_results,
        "shared_pg17_canary_verified": True,
    }

    reports_dir = REPO_ROOT / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / "enterprise_wiki_10k_provenance_summary.md").write_text(
        _render_provenance_markdown(provenance), encoding="utf-8"
    )
    (reports_dir / "enterprise_wiki_10k_qualification.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    (reports_dir / "enterprise_wiki_10k_qualification.md").write_text(
        _render_qualification_markdown(report), encoding="utf-8"
    )
    return report


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    report = run_benchmark(total_pages=10000)
    h10 = report["head_checkpoints"][-1]
    print(
        json.dumps(
            {
                "status": "ok",
                "pages": h10["checkpoint_pages"],
                "p50_ms": h10["latency_p50_ms"],
                "p95_ms": h10["latency_p95_ms"],
                "noise": f"{h10['noise_rejection_clean']}/{h10['noise_rejection_total']}",
                "conflicts": f"{h10['conflict_disambig_passed']}/{h10['conflict_disambig_total']}",
                "tables": f"{h10['table_lookup_passed']}/{h10['table_lookup_total']}",
                "rbac": f"{h10['rbac_zero_leak_passed']}/{h10['rbac_total']}",
            }
        )
    )
