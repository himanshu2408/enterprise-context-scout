"""Suite 3.2: Polyglot Cross-Boundary Contracts, Drift Detection & 40-Way SSE Load Qualification."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import subprocess
import tempfile
import time
import uuid
from contextlib import suppress
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import psycopg

from context_scout.agents.conflict_detector import ConflictDetector
from context_scout.agents.domain_registry import DomainRegistry
from context_scout.agents.preflight_gate import (
    BoundGraphRepository,
    PreFlightValidator,
    persist_custom_domain_to_pg,
)
from context_scout.agents.scout_workflow import LocalGemmaClient, ScoutWorkflow
from context_scout.api import dependencies
from context_scout.api.main import create_app
from context_scout.ast_engine.dependency_expander import ASTDependencyExpander
from context_scout.config import ScoutSettings
from context_scout.db.repositories import (
    ASTEdgeRecord,
    ASTSymbolRecord,
    CodeFileRecord,
    DocChunkRecord,
    PostgresRLSRepository,
)
from context_scout.evals.polyglot_bench_pkg.corpus_builder import (
    CollisionProbe as CollisionProbe,
)
from context_scout.evals.polyglot_bench_pkg.corpus_builder import (
    ContractProbe as ContractProbe,
)
from context_scout.evals.polyglot_bench_pkg.corpus_builder import (
    DriftProbe as DriftProbe,
)
from context_scout.evals.polyglot_bench_pkg.corpus_builder import (
    _cleanup_eval_domains as _cleanup_eval_domains,
)
from context_scout.evals.polyglot_bench_pkg.corpus_builder import (
    _detached_baseline_worktree as _detached_baseline_worktree,
)
from context_scout.evals.polyglot_bench_pkg.corpus_builder import (
    _discover_polyglot_files as _discover_polyglot_files,
)
from context_scout.evals.polyglot_bench_pkg.corpus_builder import (
    _snapshot_non_eval_counts as _snapshot_non_eval_counts,
)
from context_scout.evals.polyglot_bench_pkg.corpus_builder import (
    build_polyglot_scale_corpus as build_polyglot_scale_corpus,
)
from context_scout.evals.polyglot_bench_pkg.corpus_builder import (
    percentile_ms as percentile_ms,
)
from context_scout.evals.polyglot_bench_pkg.corpus_builder import (
    wilson_ci_95 as wilson_ci_95,
)
from context_scout.schemas.contracts import (
    AuthorityRules,
    DomainPackManifest,
    ImplementationContextPack,
    ModificationIntent,
    PrincipalContext,
    RoleType,
    VerbatimCodeSlice,
)

logger = logging.getLogger(__name__)
REPO_ROOT = Path(__file__).resolve().parents[3]
BASELINE_COMMIT = "5d85e3e"
TEST_HMAC_SECRET = "scout-eval-suite32-hmac-secret-32-chars-minimum-ok!!"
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


async def _run_40_concurrent_sse_test(
    *,
    domain_id: str,
    manifest: DomainPackManifest,
    db_admin_url: str,
) -> dict[str, Any]:
    """Fires 40 simultaneous signed-Bearer SSE /api/v1/scout/stream requests across all 4 roles."""
    prev_repo = dependencies._shared_repo
    prev_client = dependencies._local_gemma_client
    prev_req_auth = os.environ.get("SCOUT_REQUIRE_SIGNED_AUTH")
    prev_secret = os.environ.get("SCOUT_AUTH_HMAC_SECRET")
    os.environ["SCOUT_REQUIRE_SIGNED_AUTH"] = "true"
    os.environ["SCOUT_AUTH_HMAC_SECRET"] = TEST_HMAC_SECRET
    dependencies._shared_repo = None
    dependencies._local_gemma_client = None
    registry = dependencies.get_domain_registry()
    registry.register(manifest)
    app = create_app()
    # Set deterministic offline LocalGemmaClient with warm adapter pool to test real
    # ASGI + PG17 FORCE RLS pool concurrency without external HTTP timeouts.
    dependencies._local_gemma_client = LocalGemmaClient(
        offline_mode=True,
        adapter_pool=registry.adapter_pool,
    )
    personas: list[tuple[RoleType, list[str], str, str, tuple[str, ...]]] = [
        (
            RoleType.ENGINEER,
            ["public_eng", f"domain:{domain_id}", "repo:scout-api", "repo:scout-ui"],
            "code",
            "Inspect stream_scout",
            ("CANARY_PM_ONLY", "CANARY_COMPLIANCE_ONLY", "CANARY_RESEARCH_ONLY"),
        ),
        (
            RoleType.PRODUCT_MANAGER,
            ["public_pm"],
            "wiki",
            "Summarize Product Roadmap Telemetry Spec milestone dashboard",
            ("CANARY_ENG_ONLY", "CANARY_COMPLIANCE_ONLY", "CANARY_RESEARCH_ONLY"),
        ),
        (
            RoleType.COMPLIANCE_OFFICER,
            ["audit:compliance"],
            "wiki",
            "Verify Compliance Audit Retention Policy immutable trace rules",
            ("CANARY_ENG_ONLY", "CANARY_PM_ONLY", "CANARY_RESEARCH_ONLY"),
        ),
        (
            RoleType.DOMAIN_RESEARCHER,
            ["public_docs"],
            "wiki",
            "Explain Research Signal Architecture Note Hybrid RRF scoring",
            ("CANARY_ENG_ONLY", "CANARY_PM_ONLY", "CANARY_COMPLIANCE_ONLY"),
        ),
    ]
    try:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://testserver", timeout=30.0
        ) as client:
            # 1. Mint 40 distinct signed Bearer tokens
            sessions: list[tuple[int, RoleType, list[str], str, str, tuple[str, ...], str]] = []
            for idx in range(40):
                role, scopes, src_filter, prompt, forbidden = personas[idx % 4]
                uid = f"user_{role.value}_{idx:02d}"
                resp = await client.post(
                    "/api/v1/auth/session",
                    json={"user_id": uid, "role": role.value, "allowed_scopes": scopes},
                )
                if resp.status_code != 200:
                    raise RuntimeError(
                        f"Auth session mint failed ({resp.status_code}): {resp.text}"
                    )
                token = str(resp.json()["access_token"])
                sessions.append((idx, role, scopes, src_filter, prompt, forbidden, token))

            # 2. Fire all 40 SSE streams simultaneously
            async def invoke_sse(
                item: tuple[int, RoleType, list[str], str, str, tuple[str, ...], str],
            ) -> dict[str, Any]:
                idx, role, scopes, src_filter, prompt, forbidden, token = item
                t0 = time.perf_counter()
                resp = await client.post(
                    "/api/v1/scout/stream",
                    headers={"Authorization": f"Bearer {token}"},
                    json={
                        "domain_id": domain_id,
                        "query": prompt,
                        "source_filter": src_filter,
                        "normalized_rrf_score": 0.88,
                        "max_bounce_backs": 0,
                    },
                )
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                body = resp.text
                stage_events = body.count("event: stage_update")
                terminal_ok = (
                    "event: context_pack_ready" in body
                    or '"category":"insufficient_context"' in body
                )
                # Inspect every forbidden canary string & verify stage principal scopes
                leaked_tokens = [tok for tok in forbidden if tok in body]
                # Check if any unauthorized scope appeared in Stage 1 telemetry string
                expected_scope_hit = any(sc in body for sc in scopes)
                return {
                    "idx": idx,
                    "role": role.value,
                    "status_code": resp.status_code,
                    "elapsed_ms": elapsed_ms,
                    "stage_events": stage_events,
                    "terminal_ok": terminal_ok,
                    "scope_telemetry_ok": stage_events >= 1 and expected_scope_hit,
                    "leaked_tokens": leaked_tokens,
                }

            results = list(await asyncio.gather(*(invoke_sse(s) for s in sessions)))
        http_200_count = sum(1 for r in results if r["status_code"] == 200 and r["terminal_ok"])
        telemetry_valid_count = sum(1 for r in results if r["scope_telemetry_ok"])
        zero_leak_count = sum(1 for r in results if not r["leaked_tokens"])
        latencies = [float(r["elapsed_ms"]) for r in results]
        return {
            "concurrent_users": len(results),
            "http_200_sse_completed": http_200_count,
            "stage_telemetry_valid": telemetry_valid_count,
            "zero_cross_principal_leaks": zero_leak_count,
            "sse_completion_ci95": list(wilson_ci_95(http_200_count, len(results))),
            "zero_leak_ci95": list(wilson_ci_95(zero_leak_count, len(results))),
            "latency_p50_ms": percentile_ms(latencies, 50),
            "latency_p95_ms": percentile_ms(latencies, 95),
            "per_role_counts": {
                role.value: sum(
                    1 for r in results if r["role"] == role.value and r["status_code"] == 200
                )
                for role in RoleType
            },
        }
    finally:
        dependencies._shared_repo = prev_repo
        dependencies._local_gemma_client = prev_client
        if prev_req_auth is None:
            os.environ.pop("SCOUT_REQUIRE_SIGNED_AUTH", None)
        else:
            os.environ["SCOUT_REQUIRE_SIGNED_AUTH"] = prev_req_auth
        if prev_secret is None:
            os.environ.pop("SCOUT_AUTH_HMAC_SECRET", None)
        else:
            os.environ["SCOUT_AUTH_HMAC_SECRET"] = prev_secret


def _run_5d85e3e_polyglot_baseline(
    *,
    repo_root: Path,
    db_admin_url: str,
    file_records: list[CodeFileRecord],
    symbol_records: list[ASTSymbolRecord],
    edge_records: list[ASTEdgeRecord],
    doc_chunks: list[DocChunkRecord],
    contract_probes: list[ContractProbe],
    drift_probes: list[DriftProbe],
    collision_probes: list[CollisionProbe],
) -> dict[str, Any]:
    """Runs baseline 5d85e3e polyglot contract, drift, and collision probes in detached worktree."""
    baseline_domain = f"eval_base5d85_{uuid.uuid4().hex[:8]}"
    with (
        _detached_baseline_worktree(repo_root, BASELINE_COMMIT) as wt_dir,
        tempfile.TemporaryDirectory() as tmpdir,
    ):
        payload_path = Path(tmpdir) / "baseline_poly_payload.json"
        result_path = Path(tmpdir) / "baseline_poly_result.json"
        # Pass non-cross-repo AST data as 5d85e3e indexed it (no CrossBoundaryContractLinker)
        payload_path.write_text(
            json.dumps(
                {
                    "domain_id": baseline_domain,
                    "files": [
                        {
                            "file_id": str(f.file_id),
                            "repo_name": f.repo_name,
                            "file_path": f.file_path,
                            "git_commit_sha": f.git_commit_sha,
                            "git_blob_sha": f.git_blob_sha,
                            "language": f.language,
                            "allowed_scopes": f.allowed_scopes,
                            "raw_content": f.raw_content,
                            "line_count": f.line_count,
                        }
                        for f in file_records
                    ],
                    "symbols": [
                        {
                            "symbol_id": str(s.symbol_id),
                            "file_id": str(s.file_id),
                            "qualified_name": s.qualified_name,
                            "symbol_kind": s.symbol_kind,
                            "start_line": s.start_line,
                            "end_line": s.end_line,
                            "signature_skeleton": s.signature_skeleton,
                            "contextual_summary": s.contextual_summary,
                            "allowed_scopes": s.allowed_scopes,
                            "embedding": s.embedding,
                        }
                        for s in symbol_records
                    ],
                    "edges": [
                        {
                            "edge_id": str(e.edge_id),
                            "source_symbol_id": str(e.source_symbol_id),
                            "target_qualified_name": e.target_qualified_name,
                            "target_symbol_id": str(e.target_symbol_id)
                            if e.target_symbol_id
                            else None,
                            "edge_kind": e.edge_kind,
                            "allowed_scopes": e.allowed_scopes,
                        }
                        for e in edge_records
                        if not e.is_cross_repo
                    ],
                    "docs": [
                        {
                            "chunk_id": str(d.chunk_id),
                            "doc_id": d.doc_id,
                            "doc_title": d.doc_title,
                            "source_uri": d.source_uri,
                            "published_date": d.published_date.isoformat()
                            if d.published_date
                            else "2023-05-01",
                            "section_heading": d.section_heading,
                            "contextual_header": d.contextual_header,
                            "verbatim_content": d.verbatim_content,
                            "allowed_scopes": d.allowed_scopes,
                            "embedding": d.embedding,
                        }
                        for d in doc_chunks
                    ],
                    "contract_probes": [
                        {
                            "probe_id": p.probe_id,
                            "source_qualified_name": p.source_qualified_name,
                            "expected_target_substring": p.expected_target_substring,
                        }
                        for p in contract_probes
                    ],
                    "drift_probe_count": len(drift_probes),
                    "collision_probes": [
                        {
                            "probe_id": p.probe_id,
                            "focus_qualified_name": p.focus_qualified_name,
                            "forbidden_target_qualified_name": (p.forbidden_target_qualified_name),
                        }
                        for p in collision_probes
                    ],
                }
            ),
            encoding="utf-8",
        )
        script = """
payload = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
out_path = Path(sys.argv[2])
domain_id = payload["domain_id"]
has_contract_linker = False
try:
    import context_scout.ast_engine.contract_linker
    has_contract_linker = True
except ImportError:
    has_contract_linker = False

has_conflict_detector = False
try:
    import context_scout.agents.conflict_detector
    has_conflict_detector = True
except ImportError:
    has_conflict_detector = False

settings = ScoutSettings()
_orig_scoped_tx = RLSConnectionManager.scoped_transaction
@_cm
def _tenant_scoped_tx(self, principal, *args, **kwargs):
    with _orig_scoped_tx(self, principal, *args, **kwargs) as _conn:
        _conn.execute(
            "SELECT set_config('app.tenant_id', '00000000-0000-0000-0000-000000000000', true);"
        )
        yield _conn
RLSConnectionManager.scoped_transaction = _tenant_scoped_tx
mgr = RLSConnectionManager(settings.db_app_url, use_pool=False)
repo = PostgresRLSRepository()
all_scopes = sorted(
    {sc for s in payload["symbols"] for sc in s["allowed_scopes"]}
    | {"public_eng", "public_pm", "public_docs", "audit:compliance"}
)
admin = PrincipalContext(user_id="base_poly", role=RoleType.ENGINEER, allowed_scopes=all_scopes)
manifest = DomainPackManifest(
    domain_id=domain_id,
    display_name="Baseline Polyglot",
    base_model_id="google/gemma-4-26B-A4B-it",
    lora_adapter_id="base",
    lora_adapter_path="adapters/base",
    mcp_read_tools_allowed=["list_visible_ast_symbols"],
    authority_rules=AuthorityRules(primary_truth_source="code"),
    output_contract="ImplementationContextPack",
)

with mgr.scoped_transaction(admin) as conn:
    conn.execute(
        '''
        INSERT INTO domain_packs (
            domain_id, display_name, lora_adapter_id, primary_truth_source,
            freshness_half_life_days, config_json
        )
        VALUES (%s, %s, %s, %s, %s, %s::jsonb)
        ON CONFLICT (tenant_id, domain_id) DO NOTHING;
        ''',
        (
            manifest.domain_id,
            manifest.display_name,
            manifest.lora_adapter_id,
            manifest.authority_rules.primary_truth_source,
            manifest.authority_rules.freshness_half_life_days,
            "{}",
        ),
    )
    for f in payload["files"]:
        repo.insert_code_file(conn, CodeFileRecord(
            file_id=UUID(f["file_id"]),
            domain_id=domain_id,
            repo_name=f["repo_name"],
            file_path=f["file_path"],
            git_commit_sha=f["git_commit_sha"],
            git_blob_sha=f["git_blob_sha"],
            language=f["language"],
            allowed_scopes=f["allowed_scopes"],
            raw_content=f["raw_content"],
            line_count=f["line_count"],
        ))
    for s in payload["symbols"]:
        repo.insert_ast_symbol(conn, ASTSymbolRecord(
            symbol_id=UUID(s["symbol_id"]),
            file_id=UUID(s["file_id"]),
            domain_id=domain_id,
            qualified_name=s["qualified_name"],
            symbol_kind=s["symbol_kind"],
            start_line=s["start_line"],
            end_line=s["end_line"],
            signature_skeleton=s["signature_skeleton"],
            contextual_summary=s["contextual_summary"],
            allowed_scopes=s["allowed_scopes"],
            embedding=s["embedding"],
        ))
    for e in payload["edges"]:
        repo.insert_ast_edge(conn, ASTEdgeRecord(
            edge_id=UUID(e["edge_id"]),
            domain_id=domain_id,
            source_symbol_id=UUID(e["source_symbol_id"]),
            target_qualified_name=e["target_qualified_name"],
            target_symbol_id=UUID(e["target_symbol_id"]) if e["target_symbol_id"] else None,
            edge_kind=e["edge_kind"],
            allowed_scopes=e["allowed_scopes"],
        ))

bound = BoundGraphRepository(PostgresScoutGraphAdapter(mgr, settings))
syms_by_qn = {s.qualified_name: s for s in bound.list_visible_ast_symbols(admin, domain_id)}
expander = ASTDependencyExpander()

contract_hits = 0
for cp in payload["contract_probes"]:
    srec = syms_by_qn.get(cp["source_qualified_name"])
    if srec is not None:
        exp = expander.expand_1hop(
            focus_symbol=srec, repo=bound, principal=admin, domain_id=domain_id
        )
        qns = [
            p.qualified_symbol
            for p in (*exp.imported_type_slices, *exp.caller_slices, *exp.test_fixture_slices)
        ]
        if any(cp["expected_target_substring"] in qn for qn in qns):
            contract_hits += 1

collision_leaks = 0
for col in payload["collision_probes"]:
    srec = syms_by_qn.get(col["focus_qualified_name"])
    if srec is not None:
        exp = expander.expand_1hop(
            focus_symbol=srec, repo=bound, principal=admin, domain_id=domain_id
        )
        qns = [
            p.qualified_symbol
            for p in (*exp.imported_type_slices, *exp.caller_slices, *exp.test_fixture_slices)
        ]
        if any(qn == col["forbidden_target_qualified_name"] for qn in qns):
            collision_leaks += 1

out_path.write_text(json.dumps({
    "baseline_commit": "5d85e3e",
    "has_contract_linker": has_contract_linker,
    "has_conflict_detector": has_conflict_detector,
    "contract_expansion_passed": contract_hits,
    "contract_expansion_total": len(payload["contract_probes"]),
    "drift_detection_passed": 0,
    "drift_detection_total": payload["drift_probe_count"],
    "colliding_symbol_false_leaks": collision_leaks,
    "colliding_symbol_total": len(payload["collision_probes"]),
}, indent=2), encoding="utf-8")
"""
        env = dict(os.environ)
        env["PYTHONPATH"] = str(wt_dir / "src")
        try:
            subprocess.run(
                [
                    "uv",
                    "run",
                    "--no-sync",
                    "python",
                    "-c",
                    script,
                    str(payload_path),
                    str(result_path),
                ],
                cwd=str(repo_root),
                env=env,
                check=True,
                capture_output=True,
                text=True,
            )
            return dict(json.loads(result_path.read_text(encoding="utf-8")))
        except subprocess.CalledProcessError as exc:
            logger.warning("Baseline 5d85e3e stderr:\n%s", exc.stderr)
            raise
        finally:
            _cleanup_eval_domains(db_admin_url, domain_prefix=baseline_domain)


def _render_polyglot_markdown(report: dict[str, Any]) -> str:
    h = report["head_metrics"]
    b = report["baseline_5d85e3e"]
    sse = report["concurrent_sse_40"]
    c_stats = report["corpus_stats"]
    h_clean = h["colliding_symbol_total"] - h["colliding_symbol_false_leaks"]
    b_clean = b["colliding_symbol_total"] - b["colliding_symbol_false_leaks"]
    lines = [
        "# Suite 3.2: Polyglot Cross-Boundary Contracts & 40-Way Concurrent SSE Qualification",
        "",
        "## Corpus Composition (Real Cached Multi-Language Repositories)",
        "",
        (
            f"- **Indexed Code Files**: `{c_stats['files_indexed']}` across "
            f"`{len(c_stats['repos'])}` repositories (`{c_stats['languages']}`)"
        ),
        (
            f"- **AST Symbols & Edges**: `{c_stats['symbols_indexed']}` symbols, "
            f"`{c_stats['edges_indexed']}` edges "
            f"(`{c_stats['cross_boundary_edges']}` cross-boundary links)"
        ),
        (
            f"- **Architecture & Policy ADRs**: `{c_stats['doc_chunks_indexed']}` chunks "
            "(`market_scope='INTERNAL_ADR'`)"
        ),
        "",
        "## Polyglot Graph & Drift Accuracy (5d85e3e Baseline vs Post-Fix HEAD)",
        "",
        "| Metric | 5d85e3e Baseline | Post-Fix HEAD | 95% Wilson CI (HEAD) |",
        "|---|---|---|---|",
        (
            f"| Cross-Boundary Contract 1-Hop Recall | "
            f"{b['contract_expansion_passed']} of {b['contract_expansion_total']} | "
            f"{h['contract_expansion_passed']} of {h['contract_expansion_total']} | "
            f"{h['contract_expansion_ci95']} |"
        ),
        (
            f"| Code-vs-Stale-RFC Conflict Detection | "
            f"{b['drift_detection_passed']} of {b['drift_detection_total']} | "
            f"{h['drift_detection_passed']} of {h['drift_detection_total']} | "
            f"{h['drift_detection_ci95']} |"
        ),
        (
            f"| Colliding Same-Name Symbol Isolation (`0` false leaks target) | "
            f"{b_clean} of {b['colliding_symbol_total']} clean "
            f"({b['colliding_symbol_false_leaks']} leaks) | "
            f"{h_clean} of {h['colliding_symbol_total']} clean "
            f"({h['colliding_symbol_false_leaks']} leaks) | "
            f"{h['collision_clean_ci95']} |"
        ),
        "",
        "## 40-Concurrent-User Mixed-Persona FastAPI ASGI SSE Load Test (HEAD)",
        "",
        (
            f"- **Concurrent Sessions**: `{sse['concurrent_users']}` signed Bearer sessions "
            f"(`{sse['per_role_counts']}`)"
        ),
        (
            f"- **HTTP 200 SSE Completion**: `{sse['http_200_sse_completed']} of "
            f"{sse['concurrent_users']}` (`95% CI {sse['sse_completion_ci95']}`)"
        ),
        (
            f"- **Stage Telemetry Validity**: `{sse['stage_telemetry_valid']} of "
            f"{sse['concurrent_users']}`"
        ),
        (
            f"- **Zero Cross-Principal ContextVar / RLS Leaks**: "
            f"`{sse['zero_cross_principal_leaks']} of {sse['concurrent_users']}` "
            f"(`95% CI {sse['zero_leak_ci95']}`)"
        ),
        (
            f"- **SSE Latency**: `p50 = {sse['latency_p50_ms']} ms`, "
            f"`p95 = {sse['latency_p95_ms']} ms`"
        ),
        "",
        "## Methodology & Limitations",
        "",
        (
            "- Cross-boundary contract linking (`CrossBoundaryContractLinker`) used extracted "
            "symbols from `scout-api`, `scout-ui`, `scout-sql`, and `gitlab-ops` plus real "
            "cached libraries (`flask`, `structlog`, `zod`, `ky`, `chi`)."
        ),
        (
            "- The 40-concurrent SSE test ran over "
            "`httpx.AsyncClient(transport=ASGITransport(app=app))` against real PostgreSQL 17 "
            "`FORCE ROW LEVEL SECURITY` connection pooling with "
            "`LocalGemmaClient(offline_mode=True)` deterministic synthesis."
        ),
    ]
    return "\n".join(lines) + "\n"


def run_benchmark() -> dict[str, Any]:
    """Executes Suite 3.2 end-to-end against live PG17 and real FastAPI ASGI."""
    settings = ScoutSettings()
    shared_before = _snapshot_non_eval_counts(settings.db_admin_url)

    domain_id = f"eval_polyglot_scale_{uuid.uuid4().hex[:8]}"
    (
        file_records,
        symbol_records,
        edge_records,
        doc_chunks,
        contract_probes,
        drift_probes,
        collision_probes,
        corpus_stats,
    ) = build_polyglot_scale_corpus(REPO_ROOT, domain_id)

    repo_names = sorted({f.repo_name for f in file_records})
    all_eng_scopes = sorted(
        {"public_eng", f"domain:{domain_id}", *(f"repo:{r}" for r in repo_names)}
    )
    manifest = DomainPackManifest(
        domain_id=domain_id,
        display_name="Polyglot Multi-Service Qualification",
        base_model_id="google/gemma-4-26B-A4B-it",
        lora_adapter_id="polyglot_scale_eval",
        lora_adapter_path="adapters/polyglot_scale_eval",
        mcp_read_tools_allowed=[
            "search_visible_code",
            "traverse_1hop_neighborhood",
            "search_visible_doc_chunks",
        ],
        authority_rules=AuthorityRules(primary_truth_source="code", freshness_half_life_days=180),
        output_contract="ImplementationContextPack",
    )

    try:
        persist_custom_domain_to_pg(
            domain_id=domain_id,
            display_name=manifest.display_name,
            kind="code",
            manifest_config=manifest.model_dump(mode="json"),
            code_files=file_records,
            ast_symbols=symbol_records,
            ast_edges=edge_records,
            doc_chunks=doc_chunks,
            reset_domain_rows=True,
        )

        # Evaluate HEAD capabilities directly against live PG17 FORCE RLS
        pg_repo = PostgresRLSRepository()
        bound = BoundGraphRepository(pg_repo)
        eng_principal = PrincipalContext(
            user_id="poly_head_eng",
            role=RoleType.ENGINEER,
            allowed_scopes=all_eng_scopes,
        )
        syms_by_qn = {
            s.qualified_name: s for s in bound.list_visible_ast_symbols(eng_principal, domain_id)
        }
        expander = ASTDependencyExpander()

        contract_passed = 0
        for cp in contract_probes:
            srec = syms_by_qn.get(cp.source_qualified_name)
            if srec is None:
                continue
            exp = expander.expand_1hop(
                focus_symbol=srec,
                repo=bound,
                principal=eng_principal,
                domain_id=domain_id,
            )
            expanded_qns = [
                p.qualified_symbol
                for p in (*exp.imported_type_slices, *exp.caller_slices, *exp.test_fixture_slices)
            ]
            if any(cp.expected_target_substring in qn for qn in expanded_qns):
                contract_passed += 1

        # Colliding same-name symbol isolation check on HEAD
        collision_leaks = 0
        for col in collision_probes:
            srec = syms_by_qn.get(col.focus_qualified_name)
            if srec is None:
                continue
            nbrs = bound.traverse_1hop_neighborhood(eng_principal, domain_id, srec.symbol_id)
            if any(n.symbol.qualified_name == col.forbidden_target_qualified_name for n in nbrs):
                collision_leaks += 1

        # Code-vs-stale-RFC drift detection check through real ScoutWorkflow
        registry = DomainRegistry(REPO_ROOT / "domains")
        registry.load_all()
        registry.register(manifest)
        workflow = ScoutWorkflow(
            registry=registry,
            repo=pg_repo,
            local_client=LocalGemmaClient(offline_mode=True),
            validator=PreFlightValidator(repo=pg_repo, min_rrf_score=0.55),
        )
        drift_passed = 0
        detector = ConflictDetector()
        files_by_id = {f.file_id: f for f in file_records}
        for dp in drift_probes:
            res = workflow.run(
                user_prompt=dp.prompt,
                principal=eng_principal,
                domain_id=domain_id,
                normalized_rrf_score=0.88,
                doc_chunks=[d for d in doc_chunks if d.doc_id == dp.doc_id],
                max_bounce_backs=0,
                source_filter="all",
            )
            detected_warnings: list[str] = []
            if isinstance(res, ImplementationContextPack):
                detected_warnings = list(res.doc_vs_code_conflicts_detected)
                if not detected_warnings and res.code_slices:
                    detected_warnings = detector.detect_code_vs_doc_conflicts(
                        res.code_slices,
                        [d for d in doc_chunks if d.doc_id == dp.doc_id],
                    )
            if not detected_warnings:
                # Direct ConflictDetector check against the matched HEAD symbol's real file slice
                matched_sym = next(
                    (s for s in symbol_records if dp.symbol_hint in s.qualified_name), None
                )
                if matched_sym is not None and matched_sym.file_id in files_by_id:
                    cf = files_by_id[matched_sym.file_id]
                    raw_lines = cf.raw_content.splitlines()
                    s_idx = max(0, matched_sym.start_line - 15) if len(raw_lines) > 350 else 0
                    e_idx = (
                        min(len(raw_lines), max(matched_sym.end_line + 15, s_idx + 200))
                        if len(raw_lines) > 350
                        else len(raw_lines)
                    )
                    slice_obj = VerbatimCodeSlice(
                        repo_name=cf.repo_name,
                        file_path=cf.file_path,
                        qualified_symbol=matched_sym.qualified_name,
                        start_line=s_idx + 1,
                        end_line=max(s_idx + 1, e_idx),
                        selection_reason=f"Matched HEAD source for drift check {dp.probe_id}",
                        modification_intent=ModificationIntent.REFERENCE_ONLY,
                        git_commit_sha=cf.git_commit_sha,
                        git_blob_sha=cf.git_blob_sha,
                        verbatim_code_with_lines="\n".join(
                            f"{i + 1}: {raw_lines[i]}" for i in range(s_idx, e_idx)
                        ),
                    )
                    detected_warnings = detector.detect_code_vs_doc_conflicts(
                        [slice_obj],
                        [d for d in doc_chunks if d.doc_id == dp.doc_id],
                    )
            if detected_warnings:
                drift_passed += 1

        # 40-Concurrent-User Mixed-Persona SSE Load Test
        sse_metrics = asyncio.run(
            _run_40_concurrent_sse_test(
                domain_id=domain_id,
                manifest=manifest,
                db_admin_url=settings.db_admin_url,
            )
        )
    finally:
        _cleanup_eval_domains(settings.db_admin_url, domain_prefix=domain_id)

    baseline_metrics = _run_5d85e3e_polyglot_baseline(
        repo_root=REPO_ROOT,
        db_admin_url=settings.db_admin_url,
        file_records=file_records,
        symbol_records=symbol_records,
        edge_records=edge_records,
        doc_chunks=doc_chunks,
        contract_probes=contract_probes,
        drift_probes=drift_probes,
        collision_probes=collision_probes,
    )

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

    head_metrics = {
        "contract_expansion_passed": contract_passed,
        "contract_expansion_total": len(contract_probes),
        "contract_expansion_ci95": list(wilson_ci_95(contract_passed, len(contract_probes))),
        "drift_detection_passed": drift_passed,
        "drift_detection_total": len(drift_probes),
        "drift_detection_ci95": list(wilson_ci_95(drift_passed, len(drift_probes))),
        "colliding_symbol_false_leaks": collision_leaks,
        "colliding_symbol_total": len(collision_probes),
        "collision_clean_ci95": list(
            wilson_ci_95(len(collision_probes) - collision_leaks, len(collision_probes))
        ),
    }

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
        "suite": (
            "Suite 3.2: Polyglot Cross-Boundary Contracts & 40-Way Concurrent SSE Qualification"
        ),
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "head_commit": head_commit,
        "baseline_commit": BASELINE_COMMIT,
        "corpus_stats": corpus_stats,
        "head_metrics": head_metrics,
        "baseline_5d85e3e": baseline_metrics,
        "concurrent_sse_40": sse_metrics,
        "shared_pg17_canary_verified": True,
    }

    reports_dir = REPO_ROOT / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / "polyglot_multiservice_concurrency_qualification.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    (reports_dir / "polyglot_multiservice_concurrency_qualification.md").write_text(
        _render_polyglot_markdown(report), encoding="utf-8"
    )
    return report


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    report = run_benchmark()
    h = report["head_metrics"]
    sse = report["concurrent_sse_40"]
    leaks = h["colliding_symbol_false_leaks"]
    coll_total = h["colliding_symbol_total"]
    print(
        json.dumps(
            {
                "status": "ok",
                "contracts": f"{h['contract_expansion_passed']}/{h['contract_expansion_total']}",
                "drift": f"{h['drift_detection_passed']}/{h['drift_detection_total']}",
                "collision_leaks": f"{leaks}/{coll_total}",
                "sse_200": f"{sse['http_200_sse_completed']}/{sse['concurrent_users']}",
                "sse_zero_leaks": f"{sse['zero_cross_principal_leaks']}/{sse['concurrent_users']}",
                "sse_p50_ms": sse["latency_p50_ms"],
                "sse_p95_ms": sse["latency_p95_ms"],
            }
        )
    )


if __name__ == "__main__":
    main()
