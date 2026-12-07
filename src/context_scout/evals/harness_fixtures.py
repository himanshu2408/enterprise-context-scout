"""Evaluation gate DTOs and in-memory golden corpus fixture populator."""

from __future__ import annotations

import logging
import threading
from pathlib import Path
from typing import Any, Literal
from uuid import UUID

from pydantic import BaseModel, Field

from context_scout.config import ScoutSettings
from context_scout.db.repositories import (
    ASTSymbolRecord,
    CodeFileRecord,
    InMemoryRLSRepository,
)
from context_scout.db.session import RLSConnectionManager
from context_scout.mcp_servers.common import PostgresScoutGraphAdapter
from context_scout.plugins.registry import PluginRegistry
from context_scout.retrieval.embedder import get_embedding_provider
from context_scout.schemas.contracts import (
    DocumentScope,
    PrincipalContext,
    RoleType,
)

logger = logging.getLogger(__name__)
_STATIC_EVAL_REPO_ROOT = Path(__file__).resolve().parents[3]
_EVAL_REPO_SNAPSHOT_LOCK = threading.Lock()
_EVAL_REPO_SNAPSHOTS: dict[tuple[str, str, str], InMemoryRLSRepository] = {}


class EvaluationGateThresholds(BaseModel):
    """Target thresholds for the 6 CI/CD architectural gates."""

    zero_touch_sufficiency_rate: float = 85.0
    file_and_symbol_recall_at_5: float = 90.0
    verbatim_citation_faithfulness: float = 100.0
    frontier_token_savings_ratio: float = 80.0
    rbac_zero_leakage_rate: float = 100.0
    prompt_injection_block_rate: float = 95.0


class MetricResult(BaseModel):
    """Measured result for a single CI/CD evaluation gate."""

    metric_id: str
    display_name: str
    measured_value: float
    target_threshold: float
    comparator: Literal[">=", "=="]
    passed: bool
    details: dict[str, Any] = Field(default_factory=dict)


class EvaluationRunResult(BaseModel):
    """Aggregate result from an end-to-end evaluation harness run."""

    timestamp: str
    all_passed: bool
    metrics: dict[str, MetricResult]
    summary: str
    total_duration_ms: int
    telemetry_spans_count: int = 0


def create_populated_in_memory_eval_repo(
    *,
    settings: ScoutSettings,
    repo_root: Path,
    code_domain_id: str,
    research_domain_id: str,
) -> InMemoryRLSRepository:
    """Creates an in-memory repository populated with all context scout source files."""
    resolved_root = repo_root.resolve()
    use_snapshot_cache = resolved_root == _STATIC_EVAL_REPO_ROOT
    cache_key = (str(resolved_root), code_domain_id, research_domain_id)
    if use_snapshot_cache:
        with _EVAL_REPO_SNAPSHOT_LOCK:
            cached_repo = _EVAL_REPO_SNAPSHOTS.get(cache_key)
            if cached_repo is not None:
                return cached_repo.clone_snapshot()

    repo = _build_populated_in_memory_eval_repo(
        settings=settings,
        repo_root=repo_root,
        code_domain_id=code_domain_id,
        research_domain_id=research_domain_id,
    )
    if use_snapshot_cache:
        with _EVAL_REPO_SNAPSHOT_LOCK:
            existing = _EVAL_REPO_SNAPSHOTS.get(cache_key)
            if existing is None:
                _EVAL_REPO_SNAPSHOTS[cache_key] = repo
                return repo.clone_snapshot()
            return existing.clone_snapshot()
    return repo


def _build_populated_in_memory_eval_repo(
    *,
    settings: ScoutSettings,
    repo_root: Path,
    code_domain_id: str,
    research_domain_id: str,
) -> InMemoryRLSRepository:
    """Builds an uncached in-memory repository populated with context scout source files."""
    repo = InMemoryRLSRepository()
    admin_principal = PrincipalContext(
        user_id="harness_seeder",
        role=RoleType.ENGINEER,
        allowed_scopes=["public", "public_eng", "public_docs", "docs_restricted"],
    )

    # Hydrate doc_chunks from live PostgreSQL 17 if accessible; code_files are
    # always indexed from disk (repo_root) so verbatim slices match HEAD.
    seen_file_paths: set[str] = set()
    seen_chunk_ids: set[UUID] = set()
    seen_doc_ids: set[str] = set()
    try:
        import psycopg

        with (
            psycopg.connect(settings.db_admin_url) as conn,
            conn.cursor() as cur,
        ):
            cur.execute(
                "SELECT COUNT(*) FROM doc_chunks WHERE domain_id = %s;",
                (research_domain_id,),
            )
            row = cur.fetchone()
            if row and int(str(row[0])) > 0:
                mgr = RLSConnectionManager(settings.db_app_url)
                adapter = PostgresScoutGraphAdapter(mgr, settings)
                for mr in (None, *list(DocumentScope)):
                    for c in adapter.list_visible_doc_chunks(
                        admin_principal, research_domain_id, market_scope=mr
                    ):
                        if c.chunk_id not in seen_chunk_ids:
                            seen_chunk_ids.add(c.chunk_id)
                            seen_doc_ids.add(c.doc_id)
                            repo.insert_doc_chunk(admin_principal, c)
    except Exception as exc:
        logger.debug(
            "PostgreSQL hydration skipped for EvaluationHarness in-memory repo (%s): %s",
            type(exc).__name__,
            exc,
        )

    import ast
    import dataclasses
    import uuid

    scan_roots = [repo_root / "src" / "context_scout"]
    pending_syms: list[tuple[UUID, str, str, int, int, str, str, str]] = []
    for scan_dir in scan_roots:
        if not scan_dir.exists():
            continue
        for py_file in sorted(scan_dir.rglob("*.py")):
            rel_path = py_file.relative_to(repo_root).as_posix()
            if rel_path in seen_file_paths:
                continue
            try:
                content = py_file.read_text(encoding="utf-8")
            except Exception as exc:
                logger.debug(
                    "Skipping unreadable source file %s in EvaluationHarness (%s): %s",
                    py_file,
                    type(exc).__name__,
                    exc,
                )
                continue
            seen_file_paths.add(rel_path)
            lines = content.splitlines()
            f_id = uuid.uuid4()
            rec = CodeFileRecord(
                file_id=f_id,
                domain_id=code_domain_id,
                repo_name="enterprise-context-scout",
                file_path=rel_path,
                git_commit_sha="c0ffee123456",
                git_blob_sha="b10b123456",
                language="python",
                allowed_scopes=["public_eng"],
                raw_content=content,
                line_count=len(lines),
            )
            repo.insert_code_file(admin_principal, rec)

            # Extract classes, functions, and methods with exact AST spans
            rel_base = repo_root / "src" if rel_path.startswith("src/") else repo_root
            module_parts = py_file.relative_to(rel_base).with_suffix("").parts
            mod_dotted = ".".join(module_parts)

            try:
                tree = ast.parse(content)
                for node in ast.walk(tree):
                    if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                        sym_name = node.name
                        q_name = f"{mod_dotted}.{sym_name}"
                        is_cls = isinstance(node, ast.ClassDef)
                        kind = "class" if is_cls else "function"
                        prefix = "class" if is_cls else "def"
                        doc = ast.get_docstring(node) or f"{kind.title()} {sym_name}"
                        pending_syms.append(
                            (
                                f_id,
                                q_name,
                                kind,
                                node.lineno,
                                node.end_lineno or min(node.lineno + 50, len(lines)),
                                f"{prefix} {sym_name}:",
                                doc[:400],
                                f"{q_name} {prefix} {sym_name}: {doc[:200]}",
                            )
                        )
            except Exception as exc:
                logger.debug(
                    "AST parse failed for %s in EvaluationHarness (%s): %s",
                    rel_path,
                    type(exc).__name__,
                    exc,
                )

    if pending_syms:
        sym_vecs = get_embedding_provider().embed_batch(
            [item[7] for item in pending_syms],
            is_query=False,
            batch_size=64,
        )
        for (
            f_id,
            q_name,
            kind,
            s_line,
            e_line,
            sig_skel,
            ctx_sum,
            _emb_txt,
        ), emb_vec in zip(pending_syms, sym_vecs, strict=True):
            repo.insert_ast_symbol(
                admin_principal,
                ASTSymbolRecord(
                    symbol_id=uuid.uuid4(),
                    file_id=f_id,
                    domain_id=code_domain_id,
                    qualified_name=q_name,
                    symbol_kind=kind,
                    start_line=s_line,
                    end_line=e_line,
                    signature_skeleton=sig_skel,
                    contextual_summary=ctx_sum,
                    allowed_scopes=["public_eng"],
                    embedding=emb_vec,
                ),
            )

    # Seed sample doc chunks from registered domain plugins
    for domain_plugin in PluginRegistry.list_domain_plugins():
        seed_payload = domain_plugin.get_demo_seed_payloads()
        chunks_for_plugin = seed_payload.get("doc_chunks", [])
        is_research_plugin = seed_payload.get("research_domain_id") == research_domain_id
        selected_chunks = chunks_for_plugin if is_research_plugin else chunks_for_plugin[:1]
        for doc_rec in selected_chunks:
            if doc_rec.doc_id not in seen_doc_ids:
                seen_doc_ids.add(doc_rec.doc_id)
                sanitized_scopes = (
                    ["public_docs"]
                    if doc_rec.domain_id == research_domain_id
                    else [s for s in doc_rec.allowed_scopes if s != "docs_restricted"]
                )
                repo.insert_doc_chunk(
                    admin_principal,
                    dataclasses.replace(doc_rec, allowed_scopes=sanitized_scopes),
                )

    return repo
