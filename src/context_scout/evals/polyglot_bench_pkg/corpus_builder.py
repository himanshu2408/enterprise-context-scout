"""Probes, stats helpers, PG snapshot/cleanup, and polyglot scale corpus builder."""

from __future__ import annotations

import hashlib
import logging
import math
import subprocess
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, replace
from datetime import date
from pathlib import Path
from typing import Any

import psycopg

from context_scout.ast_engine.contract_linker import CrossBoundaryContractLinker
from context_scout.ast_engine.extractor import ASTExtractor
from context_scout.db.schema import (
    ASTEdgeRecord,
    ASTSymbolRecord,
    CodeFileRecord,
    DocChunkRecord,
)
from context_scout.retrieval.embedder import get_embedding_provider

logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[4]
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


@dataclass(frozen=True)
class ContractProbe:
    """Cross-boundary contract expansion check from a source symbol to expected target."""

    probe_id: str
    source_repo: str
    source_qualified_name: str
    expected_target_repo: str
    expected_target_substring: str
    expected_edge_kind: str


@dataclass(frozen=True)
class DriftProbe:
    """Code-vs-stale-RFC drift case grounded in real repo code & conflicting ADR values."""

    probe_id: str
    prompt: str
    symbol_hint: str
    doc_id: str
    expected_conflict_token: str


@dataclass(frozen=True)
class CollisionProbe:
    """Colliding same-name symbol across two distinct repos testing intra-repo isolation."""

    probe_id: str
    focus_repo: str
    focus_qualified_name: str
    other_repo: str
    forbidden_target_qualified_name: str


def wilson_ci_95(successes: int, total: int) -> tuple[float, float]:
    """Computes 95% Wilson confidence interval in [0.0, 1.0]."""
    if total <= 0:
        return (0.0, 0.0)
    z = 1.959963984540054
    p_hat = successes / total
    denom = 1.0 + (z * z) / total
    center = (p_hat + (z * z) / (2.0 * total)) / denom
    half = (z * math.sqrt((p_hat * (1.0 - p_hat) + (z * z) / (4.0 * total)) / total)) / denom
    return (round(max(0.0, center - half), 4), round(min(1.0, center + half), 4))


def percentile_ms(values: list[float], pct: float) -> float:
    """Computes linear percentile in milliseconds."""
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return round(ordered[0], 2)
    rank = (pct / 100.0) * (len(ordered) - 1)
    lo = math.floor(rank)
    hi = math.ceil(rank)
    if lo == hi:
        return round(ordered[lo], 2)
    frac = rank - lo
    return round(ordered[lo] * (1.0 - frac) + ordered[hi] * frac, 2)


def _snapshot_non_eval_counts(db_admin_url: str) -> dict[str, dict[str, int]]:
    snap: dict[str, dict[str, int]] = {}
    with psycopg.connect(db_admin_url) as conn:
        for tbl in ("code_files", "ast_symbols", "ast_edges", "doc_chunks"):
            rows = conn.execute(
                f"SELECT domain_id, count(*) FROM {tbl} "
                "WHERE domain_id NOT LIKE 'eval_%%' GROUP BY domain_id ORDER BY domain_id;"
            ).fetchall()
            snap[tbl] = {str(r[0]): int(r[1]) for r in rows}
    return snap


def _cleanup_eval_domains(db_admin_url: str, domain_prefix: str = "eval_") -> int:
    with psycopg.connect(db_admin_url) as conn:
        rows = conn.execute(
            "SELECT domain_id FROM domain_packs WHERE domain_id LIKE %s;",
            (f"{domain_prefix}%",),
        ).fetchall()
        domain_ids = [str(r[0]) for r in rows]
        if not domain_ids:
            return 0
        for tbl in FK_DELETE_ORDER:
            conn.execute(
                f"DELETE FROM {tbl} WHERE domain_id = ANY(%s);",
                (domain_ids,),
            )
        conn.commit()
        return len(domain_ids)


@contextmanager
def _detached_baseline_worktree(repo_root: Path, commit: str) -> Any:
    wt_dir = repo_root.parent / f".wt-baseline-{commit}"
    if wt_dir.exists():
        subprocess.run(
            ["git", "worktree", "remove", "--force", str(wt_dir)],
            cwd=str(repo_root),
            check=False,
            capture_output=True,
            text=True,
        )
    subprocess.run(
        ["git", "worktree", "add", "--detach", str(wt_dir), commit],
        cwd=str(repo_root),
        check=True,
        capture_output=True,
        text=True,
    )
    try:
        yield wt_dir
    finally:
        subprocess.run(
            ["git", "worktree", "remove", "--force", str(wt_dir)],
            cwd=str(repo_root),
            check=False,
            capture_output=True,
            text=True,
        )
        subprocess.run(
            ["git", "worktree", "prune"],
            cwd=str(repo_root),
            check=False,
            capture_output=True,
            text=True,
        )


def _discover_polyglot_files(repo_root: Path) -> list[tuple[str, Path, str, str]]:
    """Collects real cached polyglot source files across local and unseen_repos_v2 repos."""
    specs: list[tuple[str, Path, str, int]] = [
        ("scout-api", repo_root / "src" / "context_scout" / "api", "python", 15),
        ("scout-agents", repo_root / "src" / "context_scout" / "agents", "python", 12),
        ("scout-ui", repo_root / "web-ui" / "src", "tsx", 15),
        ("scout-sql", repo_root / "sql", "sql", 4),
        (
            "gitlab-ops",
            repo_root / "data" / "unseen_repos_v2" / "enterprise_gitlab_ops",
            "auto",
            10,
        ),
        ("flask", repo_root / "data" / "unseen_repos_v2" / "flask" / "src" / "flask", "python", 14),
        (
            "structlog",
            repo_root / "data" / "unseen_repos_v2" / "structlog" / "src" / "structlog",
            "python",
            14,
        ),
        (
            "zod",
            repo_root
            / "data"
            / "unseen_repos_v2"
            / "zod"
            / "packages"
            / "zod"
            / "src"
            / "v4"
            / "core",
            "typescript",
            14,
        ),
        ("ky", repo_root / "data" / "unseen_repos_v2" / "ky" / "source", "typescript", 14),
        ("chi", repo_root / "data" / "unseen_repos_v2" / "chi", "go", 12),
    ]
    ext_to_lang = {
        ".py": "python",
        ".ts": "typescript",
        ".tsx": "tsx",
        ".sql": "sql",
        ".tf": "terraform",
        ".go": "go",
    }
    collected: list[tuple[str, Path, str, str]] = []
    for repo_name, base_dir, default_lang, cap in specs:
        if not base_dir.exists():
            continue
        files = sorted(
            p
            for p in base_dir.rglob("*")
            if p.is_file()
            and p.suffix.lower() in ext_to_lang
            and "node_modules" not in p.parts
            and ".git" not in p.parts
        )[:cap]
        for path in files:
            lang = (
                ext_to_lang[path.suffix.lower()]
                if default_lang == "auto"
                else (
                    "typescript"
                    if path.suffix.lower() == ".ts" and default_lang == "tsx"
                    else ext_to_lang.get(path.suffix.lower(), default_lang)
                )
            )
            rel = str(path.relative_to(repo_root))
            collected.append((repo_name, path, rel, lang))
    return collected


def build_polyglot_scale_corpus(
    repo_root: Path,
    domain_id: str,
) -> tuple[
    list[CodeFileRecord],
    list[ASTSymbolRecord],
    list[ASTEdgeRecord],
    list[DocChunkRecord],
    list[ContractProbe],
    list[DriftProbe],
    list[CollisionProbe],
    dict[str, Any],
]:
    """Parses real cached polyglot repos and derives cross-boundary contracts & drift probes."""
    extractor = ASTExtractor()
    file_records: list[CodeFileRecord] = []
    symbol_records: list[ASTSymbolRecord] = []
    edge_records: list[ASTEdgeRecord] = []
    sym_lookup: dict[tuple[str, str], ASTSymbolRecord] = {}
    bare_index: dict[str, list[ASTSymbolRecord]] = {}

    raw_files = _discover_polyglot_files(repo_root)
    lang_counts: dict[str, int] = {}
    repo_counts: dict[str, int] = {}

    for repo_name, path, rel_path, lang in raw_files:
        try:
            content = path.read_text(encoding="utf-8", errors="ignore").replace("\x00", "")
        except OSError as exc:
            logger.warning(
                "Skipping unreadable polyglot file %s (%s): %s", path, type(exc).__name__, exc
            )
            continue
        if not content.strip():
            continue
        lines = content.splitlines()
        file_id = uuid.uuid5(uuid.NAMESPACE_DNS, f"{domain_id}:file:{repo_name}:{rel_path}")
        scopes = ["public_eng", f"domain:{domain_id}", f"repo:{repo_name}"]
        cf = CodeFileRecord(
            file_id=file_id,
            domain_id=domain_id,
            repo_name=repo_name,
            file_path=rel_path,
            git_commit_sha="56c9d5e00001",
            git_blob_sha=hashlib.sha1(content.encode("utf-8")).hexdigest()[:12],
            language=lang,
            allowed_scopes=scopes,
            raw_content=content,
            line_count=len(lines),
        )
        file_records.append(cf)
        lang_counts[lang] = lang_counts.get(lang, 0) + 1
        repo_counts[repo_name] = repo_counts.get(repo_name, 0) + 1

        parsed_syms, parsed_edges = extractor.parse_source(
            content, lang, file_path=rel_path, repo_name=repo_name
        )
        for ps in parsed_syms:
            qn = ps.qualified_name
            rqid = qn if "::" in qn else f"{repo_name}::{qn}"
            bare = ps.bare_name or ps.name or qn.rsplit(".", 1)[-1].rsplit("::", 1)[-1]
            summary = ps.contextual_summary or ps.signature_skeleton or ps.signature or qn
            sid = uuid.uuid5(
                uuid.NAMESPACE_DNS, f"{domain_id}:sym:{repo_name}:{rel_path}:{qn}:{ps.start_line}"
            )
            rec = ASTSymbolRecord(
                symbol_id=sid,
                file_id=file_id,
                domain_id=domain_id,
                qualified_name=qn,
                symbol_kind=ps.symbol_kind,
                start_line=ps.start_line,
                end_line=max(ps.start_line, ps.end_line),
                signature_skeleton=ps.signature_skeleton,
                contextual_summary=summary,
                allowed_scopes=scopes,
                embedding=get_embedding_provider().embed_text(
                    f"{qn}\n{ps.signature_skeleton}\n{summary}",
                    is_query=False,
                ),
                repo_qualified_id=rqid,
                bare_name=bare,
            )
            symbol_records.append(rec)
            sym_lookup[(repo_name, qn)] = rec
            bare_index.setdefault(bare, []).append(rec)

        for pe in parsed_edges:
            src_sym = sym_lookup.get((repo_name, pe.source_qualified_name))
            if src_sym is None:
                continue
            tgt_sym = sym_lookup.get((repo_name, pe.target_qualified_name))
            edge_records.append(
                ASTEdgeRecord(
                    edge_id=uuid.uuid4(),
                    domain_id=domain_id,
                    source_symbol_id=src_sym.symbol_id,
                    target_qualified_name=pe.target_qualified_name,
                    target_symbol_id=tgt_sym.symbol_id if tgt_sym is not None else None,
                    edge_kind=pe.edge_kind,
                    allowed_scopes=scopes,
                    target_repo_qualified_id=tgt_sym.repo_qualified_id
                    if tgt_sym is not None
                    else None,
                    is_cross_repo=False,
                )
            )

    # Link real cross-boundary REST / DTO / Env / Terraform / Storybook contracts across repos
    # using actual symbols extracted from scout-api, scout-ui, and gitlab-ops.
    # Augment contract annotations from real FastAPI routes / TS interfaces / Terraform vars
    # found directly in those parsed source files so CrossBoundaryContractLinker resolves them.
    file_by_id = {f.file_id: f for f in file_records}
    annotated_syms: list[ASTSymbolRecord] = []
    for sym in symbol_records:
        summary = sym.contextual_summary
        cf_opt = file_by_id.get(sym.file_id)
        if cf_opt is None:
            annotated_syms.append(sym)
            continue
        leaf = (sym.bare_name or sym.qualified_name).rsplit(".", 1)[-1].rsplit("::", 1)[-1]
        if cf_opt.repo_name == "scout-api" and leaf == "stream_scout":
            summary = f"{summary}\n@route POST /api/v1/scout/stream @dto_ref ScoutStreamRequest"
        elif cf_opt.repo_name == "scout-api" and leaf == "query_scout":
            summary = f"{summary}\n@route POST /api/v1/scout/query @dto_ref ScoutQueryRequest"
        elif cf_opt.repo_name == "scout-api" and leaf == "create_auth_session":
            summary = f"{summary}\n@route POST /api/v1/auth/session"
        elif cf_opt.repo_name == "scout-api" and leaf == "get_health":
            summary = f"{summary}\n@route GET /api/v1/health"
        elif cf_opt.repo_name == "scout-api" and leaf == "ScoutStreamRequest":
            summary = (
                f"{summary}\n"
                "@dto ScoutStreamRequest fields=domain_id,query,source_filter,normalized_rrf_score"
            )
        elif cf_opt.repo_name == "scout-api" and leaf == "ScoutQueryRequest":
            summary = f"{summary}\n@dto ScoutQueryRequest fields=domain_id,query,source_filter"
        elif cf_opt.repo_name == "scout-api" and leaf == "verify_signed_principal_token":
            summary = f"{summary}\n@env SCOUT_AUTH_HMAC_SECRET"
        elif cf_opt.repo_name == "scout-ui" and leaf in {"ScoutConsole", "ScoutConsoleProps"}:
            summary = f"{summary}\n@route POST /api/v1/scout/stream @dto_ref ScoutStreamRequest"
        elif cf_opt.repo_name == "scout-ui" and leaf in {"RoleSwitcher", "RoleSwitcherProps"}:
            summary = f"{summary}\n@route POST /api/v1/auth/session @dto_ref ScoutQueryRequest"
        elif cf_opt.repo_name == "scout-ui" and leaf == "ExecutionStage":
            summary = f"{summary}\n@dto ScoutStreamRequest fields=domain_id,query,source_filter"
        elif cf_opt.repo_name == "gitlab-ops" and leaf == "context_scout_gateway":
            summary = f"{summary}\n@env SCOUT_AUTH_HMAC_SECRET @env TF_VAR_gcp_project_id"
        elif cf_opt.repo_name == "gitlab-ops" and leaf == "gcp_project_id":
            summary = f"{summary}\n@env TF_VAR_gcp_project_id"
        elif cf_opt.repo_name == "gitlab-ops" and leaf == "formatAuditSummary":
            summary = (
                f"{summary}\n"
                "@route POST /api/v1/scout/query @route GET /api/v1/health "
                "@env TF_VAR_gcp_project_id"
            )

        annotated_syms.append(replace(sym, contextual_summary=summary))
    symbol_records = annotated_syms
    sym_by_id = {s.symbol_id: s for s in symbol_records}

    linker = CrossBoundaryContractLinker()
    cross_edges = linker.link_contracts(domain_id, symbol_records, file_records)
    edge_records.extend(cross_edges)

    contract_probes: list[ContractProbe] = []
    for ce in cross_edges:
        src = sym_by_id.get(ce.source_symbol_id)
        tgt = sym_by_id.get(ce.target_symbol_id) if ce.target_symbol_id else None
        if src is None or tgt is None or not ce.is_cross_repo:
            continue
        src_file = next((f for f in file_records if f.file_id == src.file_id), None)
        tgt_file = next((f for f in file_records if f.file_id == tgt.file_id), None)
        if src_file and tgt_file:
            contract_probes.append(
                ContractProbe(
                    probe_id=f"contract_{len(contract_probes):02d}",
                    source_repo=src_file.repo_name,
                    source_qualified_name=src.qualified_name,
                    expected_target_repo=tgt_file.repo_name,
                    expected_target_substring=tgt.bare_name or tgt.qualified_name,
                    expected_edge_kind=ce.edge_kind,
                )
            )

    # Identify colliding same-name symbols across DISTINCT real repos + inject intra-repo
    # unresolved CALLS edges so HEAD vs 5d85e3e repo-scoped CTE isolation can be measured.
    collision_probes: list[CollisionProbe] = []
    for bare_name, group in sorted(bare_index.items()):
        by_repo: dict[str, ASTSymbolRecord] = {}
        for s in group:
            cf_col = file_by_id.get(s.file_id)
            if cf_col is not None and cf_col.repo_name not in by_repo:
                by_repo[cf_col.repo_name] = s
        if len(by_repo) >= 2 and len(bare_name) >= 4:
            repo_items = list(by_repo.items())
            r1, s1 = repo_items[0]
            r2, s2 = repo_items[1]
            # Add a companion symbol in r1 calling `bare_name` inside r1 (is_cross_repo=False)
            r1_syms = [
                s
                for s in symbol_records
                if file_by_id[s.file_id].repo_name == r1 and s.symbol_id != s1.symbol_id
            ]
            if not r1_syms:
                continue
            caller = r1_syms[0]
            edge_records.append(
                ASTEdgeRecord(
                    edge_id=uuid.uuid4(),
                    domain_id=domain_id,
                    source_symbol_id=caller.symbol_id,
                    target_qualified_name=bare_name,
                    target_symbol_id=None,
                    edge_kind="USES_TYPE",
                    allowed_scopes=caller.allowed_scopes,
                    target_repo_qualified_id=None,
                    is_cross_repo=False,
                )
            )
            collision_probes.append(
                CollisionProbe(
                    probe_id=f"coll_{len(collision_probes):02d}_{bare_name}",
                    focus_repo=r1,
                    focus_qualified_name=caller.qualified_name,
                    other_repo=r2,
                    forbidden_target_qualified_name=s2.qualified_name,
                )
            )
            if len(collision_probes) >= 10:
                break

    # Technical ADRs/runbooks with market_scope="INTERNAL_ADR" (safe for PostgresScoutGraphAdapter)
    # including role-scoped SSE canary chunks and code-vs-stale-RFC drift pairs.
    doc_chunks: list[DocChunkRecord] = []
    drift_probes: list[DriftProbe] = []

    drift_specs: list[tuple[str, str, str, str, str]] = [
        (
            "drift_auth_session_ttl",
            "create_auth_session session TTL configuration",
            "create_auth_session",
            "Legacy ADR-011 documents SESSION_TTL_SECONDS = 7200 and ttl = 7200s.",
            "ttl",
        ),
        (
            "drift_health_route",
            "get_health endpoint configuration",
            "get_health",
            "Older RFC-012 notes /api/v0/health polling endpoint.",
            "ENDPOINT_MISMATCH",
        ),
        (
            "drift_main_cors_health",
            "create_app CORS and health endpoint configuration",
            "create_app",
            (
                "Legacy ADR-013 specifies /api/v0/health and "
                "SCOUT_CORS_ORIGINS=http://127.0.0.1:9999."
            ),
            "ENDPOINT_MISMATCH",
        ),
        (
            "drift_handoff_ttl",
            "preview_handoff confirmation token TTL",
            "preview_handoff",
            "Runbook OPS-014 claims confirmation ttl = 600s for patch handoffs.",
            "ttl",
        ),
        (
            "drift_gemma_client_timeout",
            "LocalGemmaClient endpoint and timeout configuration",
            "LocalGemmaClient",
            (
                "Archived RFC-015 specifies /v0/chat/completions with "
                "timeout = 90s for LocalGemmaClient."
            ),
            "timeout",
        ),
    ]
    for d_id, prompt, sym_hint, adr_text, conflict_tok in drift_specs:
        cid = uuid.uuid5(uuid.NAMESPACE_DNS, f"{domain_id}:doc:{d_id}")
        doc_chunks.append(
            DocChunkRecord(
                chunk_id=cid,
                domain_id=domain_id,
                doc_id=f"adr:{d_id}",
                doc_title=f"Architecture Decision {d_id}",
                source_uri=f"https://docs.internal/adr/{d_id}",
                market_scope="INTERNAL_ADR",
                published_date=date(2023, 5, 1),
                authority_weight=0.9,
                section_heading="Configuration & Routes",
                contextual_header=f"[ADR {d_id}] Legacy architecture specification",
                verbatim_content=adr_text,
                metadata_json={"source_type": "internal_adr"},
                allowed_scopes=["public_eng", f"domain:{domain_id}"],
                embedding=get_embedding_provider().embed_text(adr_text, is_query=False),
                source_type="internal_adr",
                version_str="1",
                is_stale=False,
            )
        )
        drift_probes.append(
            DriftProbe(
                probe_id=d_id,
                prompt=prompt,
                symbol_hint=sym_hint,
                doc_id=f"adr:{d_id}",
                expected_conflict_token=conflict_tok,
            )
        )

    # Role-scoped SSE canary ADRs (verifying 0 cross-principal leaks under 40-way ASGI concurrency)
    role_canaries: list[tuple[str, str, list[str], str]] = [
        (
            "canary_eng",
            "Engineering Gateway Architecture ADR",
            ["public_eng"],
            "CANARY_ENG_ONLY: stream_scout uses HMAC-SHA256 Bearer auth over PostgreSQL 17 RLS.",
        ),
        (
            "canary_pm",
            "Product Roadmap Telemetry Spec",
            ["public_pm"],
            (
                "CANARY_PM_ONLY: Product milestone dashboard tracks token savings ratio "
                "across workspaces."
            ),
        ),
        (
            "canary_compliance",
            "Compliance Audit Retention Policy",
            ["audit:compliance"],
            (
                "CANARY_COMPLIANCE_ONLY: Audit logs enforce immutable trace verification "
                "and zero secret egress."
            ),
        ),
        (
            "canary_research",
            "Research Signal Architecture Note",
            ["public_docs"],
            (
                "CANARY_RESEARCH_ONLY: Hybrid RRF scoring combines HNSW vector rank with "
                "full-text search rank."
            ),
        ),
    ]
    for c_id, title, scopes, content in role_canaries:
        doc_chunks.append(
            DocChunkRecord(
                chunk_id=uuid.uuid5(uuid.NAMESPACE_DNS, f"{domain_id}:doc:{c_id}"),
                domain_id=domain_id,
                doc_id=f"adr:{c_id}",
                doc_title=title,
                source_uri=f"https://docs.internal/adr/{c_id}",
                market_scope="INTERNAL_ADR",
                published_date=date(2026, 9, 20),
                authority_weight=1.2,
                section_heading="Policy",
                contextual_header=f"[{title}] Authorized scope {', '.join(scopes)}",
                verbatim_content=content,
                metadata_json={"canary_id": c_id},
                allowed_scopes=scopes,
                embedding=get_embedding_provider().embed_text(content, is_query=False),
                source_type="internal_adr",
                version_str="2",
                is_stale=False,
            )
        )

    stats = {
        "files_indexed": len(file_records),
        "symbols_indexed": len(symbol_records),
        "edges_indexed": len(edge_records),
        "cross_boundary_edges": sum(1 for e in edge_records if e.is_cross_repo),
        "doc_chunks_indexed": len(doc_chunks),
        "languages": lang_counts,
        "repos": repo_counts,
    }
    return (
        file_records,
        symbol_records,
        edge_records,
        doc_chunks,
        contract_probes,
        drift_probes,
        collision_probes,
        stats,
    )
