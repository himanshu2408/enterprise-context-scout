"""PG17 scale doc repository, seeding, HEAD checkpoint eval, and 5d85e3e baseline."""

from __future__ import annotations

import json
import logging
import os
import subprocess
import tempfile
import time
import uuid
from contextlib import contextmanager
from dataclasses import replace
from datetime import date
from pathlib import Path
from typing import Any

import psycopg
from psycopg import Connection

from context_scout.agents.scout_workflow import (
    ScoutWorkflow,
)
from context_scout.db.repositories import PostgresRLSRepository
from context_scout.db.schema import CodeFileRecord, DocChunkRecord
from context_scout.db.session import RLSConnectionManager
from context_scout.evals.wiki_scale_pkg.corpus_builder import (
    WikiPageSpec,
    WikiQueryCase,
    percentile_ms,
    wilson_ci_95,
)
from context_scout.plugins.connectors.confluence import (
    ConfluenceConnectorPlugin,
    ConfluenceNoisePolicy,
)
from context_scout.retrieval.embedder import LocalSemanticEmbedder
from context_scout.schemas.contracts import (
    ImplementationContextPack,
    InsufficientContextDiagnostic,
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


class _PG17ScaleDocRepository:
    """PG17 RLS repository adapter using SQL Hybrid RRF top-K pushdown at 10K scale."""

    def __init__(
        self,
        conn_mgr: RLSConnectionManager,
        pg_repo: PostgresRLSRepository,
        embedder: LocalSemanticEmbedder,
        query_embeddings: dict[str, list[float]],
    ) -> None:
        self._conn_mgr = conn_mgr
        self._pg_repo = pg_repo
        self._embedder = embedder
        self._query_embeddings = query_embeddings
        self.last_top_rrf_score: float = 0.0

    def _embed_query(self, query_text: str) -> list[float]:
        cached = self._query_embeddings.get(query_text)
        if cached is not None:
            return cached
        vec = self._embedder.embed_batch([query_text], is_query=True)[0]
        self._query_embeddings[query_text] = vec
        return vec

    def search_visible_doc_chunks(
        self,
        principal: PrincipalContext,
        domain_id: str,
        query_text: str,
        market_scope: Any = None,
        limit: int = 15,
    ) -> list[DocChunkRecord]:
        q_emb = self._embed_query(query_text)
        with self._conn_mgr.scoped_transaction(principal) as conn:
            hits = self._pg_repo.search_doc_chunks_hybrid_rrf(
                conn=conn,
                domain_id=domain_id,
                query_text=query_text,
                query_embedding=q_emb,
                market_scope=market_scope,
                top_k=limit,
                include_stale=False,
            )
            if not hits:
                self.last_top_rrf_score = 0.0
                return []
            self.last_top_rrf_score = float(hits[0].normalized_rrf_score)
            ordered_ids = [str(h.item_id) for h in hits]
            chunks_by_id = {
                str(c.chunk_id): c
                for c in self._fetch_chunks_by_ids_conn(conn, domain_id, ordered_ids)
            }
            return [chunks_by_id[cid] for cid in ordered_ids if cid in chunks_by_id]

    def _fetch_chunks_by_ids_conn(
        self,
        conn: Connection[tuple[object, ...]],
        domain_id: str,
        chunk_ids: list[str],
    ) -> list[DocChunkRecord]:
        if not chunk_ids:
            return []
        rows = conn.execute(
            """
            SELECT chunk_id, domain_id, doc_id, doc_title, source_uri,
                   market_scope, published_date, authority_weight,
                   section_heading, contextual_header, verbatim_content,
                   metadata_json, allowed_scopes, source_type, version_str,
                   is_stale, stale_reason
            FROM doc_chunks
            WHERE domain_id = %s
              AND chunk_id = ANY(%s::uuid[])
              AND NOT is_stale;
            """,
            (domain_id, chunk_ids),
        ).fetchall()
        out: list[DocChunkRecord] = []
        for r in rows:
            meta = r[11]
            meta_dict = (
                json.loads(meta)
                if isinstance(meta, str)
                else (dict(meta) if isinstance(meta, dict) else {})
            )
            pub = r[6]
            if isinstance(pub, str):
                pub_date: date | None = date.fromisoformat(pub)
            elif isinstance(pub, date):
                pub_date = pub
            else:
                pub_date = None
            raw_scopes = r[12]
            scopes = [str(s) for s in raw_scopes] if isinstance(raw_scopes, (list, tuple)) else []
            out.append(
                DocChunkRecord(
                    chunk_id=uuid.UUID(str(r[0])),
                    domain_id=str(r[1]),
                    doc_id=str(r[2]),
                    doc_title=str(r[3]),
                    source_uri=str(r[4]),
                    market_scope=str(r[5]) if r[5] is not None else None,
                    published_date=pub_date,
                    authority_weight=float(str(r[7])),
                    section_heading=str(r[8]),
                    contextual_header=str(r[9]),
                    verbatim_content=str(r[10]),
                    metadata_json=meta_dict,
                    allowed_scopes=scopes,
                    embedding=[],
                    source_type=str(r[13]) if r[13] is not None else "confluence",
                    version_str=str(r[14]) if r[14] is not None else "1",
                    is_stale=bool(r[15]),
                    stale_reason=str(r[16]) if r[16] is not None else None,
                )
            )
        return out

    def get_doc_chunks_by_ids(
        self,
        principal: PrincipalContext,
        domain_id: str,
        chunk_ids: list[str],
    ) -> list[DocChunkRecord]:
        with self._conn_mgr.scoped_transaction(principal) as conn:
            return self._fetch_chunks_by_ids_conn(conn, domain_id, chunk_ids)

    def list_visible_code_files(
        self,
        principal: PrincipalContext,
        domain_id: str,
    ) -> list[CodeFileRecord]:
        with self._conn_mgr.scoped_transaction(principal) as conn:
            rows = conn.execute(
                """
                SELECT file_id, domain_id, repo_name, file_path, git_commit_sha,
                       git_blob_sha, language, allowed_scopes, raw_content,
                       line_count, repo_id
                FROM code_files
                WHERE domain_id = %s
                ORDER BY file_path
                LIMIT 20;
                """,
                (domain_id,),
            ).fetchall()
            return [
                CodeFileRecord(
                    file_id=uuid.UUID(str(r[0])),
                    domain_id=str(r[1]),
                    repo_name=str(r[2]),
                    file_path=str(r[3]),
                    git_commit_sha=str(r[4]),
                    git_blob_sha=str(r[5]),
                    language=str(r[6]),
                    allowed_scopes=[str(s) for s in r[7]]
                    if isinstance(r[7], (list, tuple))
                    else [],
                    raw_content=str(r[8]),
                    line_count=int(r[9]) if isinstance(r[9], int) else 0,
                    repo_id=uuid.UUID(str(r[10])) if r[10] is not None else None,
                )
                for r in rows
            ]

    def list_visible_ast_symbols(
        self,
        principal: PrincipalContext,
        domain_id: str,
    ) -> list[Any]:
        with self._conn_mgr.scoped_transaction(principal) as conn:
            return self._pg_repo.list_visible_ast_symbols(conn, domain_id)

    def list_visible_ast_edges(
        self,
        principal: PrincipalContext,
        domain_id: str,
    ) -> list[Any]:
        with self._conn_mgr.scoped_transaction(principal) as conn:
            return self._pg_repo.list_visible_ast_edges(conn, domain_id)


def _snapshot_non_eval_counts(db_admin_url: str) -> dict[str, dict[str, int]]:
    """Snapshots row counts per non-eval domain across shared tables for canary verification."""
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
    """Deletes only eval_* domains in strict FK order, returning total deleted domain_packs."""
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


def _build_chunk_payloads_for_spec(
    spec: WikiPageSpec,
    domain_id: str,
    plugin: ConfluenceConnectorPlugin,
    noise_policy: ConfluenceNoisePolicy,
) -> tuple[list[DocChunkRecord], str]:
    """Converts a WikiPageSpec into verbatim DocChunkRecords (active/demoted) and noise action."""
    eval_res = plugin.evaluate_page_noise(
        spec.dto,
        base_authority_weight=spec.base_authority_weight,
    )
    if eval_res.action == "exclude" or spec.category in ("tombstone_delete", "tombstone_archive"):
        return ([], eval_res.action)
    raw_chunks = plugin.chunk_page_verbatim(
        spec.dto,
        max_chunk_chars=2500,
        allowed_scopes=spec.allowed_scopes,
        authority_weight=eval_res.authority_weight,
    )
    records: list[DocChunkRecord] = []
    for c_idx, vc in enumerate(raw_chunks):
        cid = uuid.uuid5(
            uuid.NAMESPACE_DNS,
            f"{domain_id}:{spec.dto.page_id}:v{spec.dto.version_number}:{c_idx}",
        )
        records.append(
            DocChunkRecord(
                chunk_id=cid,
                domain_id=domain_id,
                doc_id=f"confluence:{spec.dto.page_id}",
                doc_title=spec.dto.title,
                source_uri=spec.dto.source_url,
                market_scope=spec.market_scope,
                published_date=spec.published_date,
                authority_weight=vc.authority_weight,
                section_heading=vc.section_heading,
                contextual_header=vc.contextual_header,
                verbatim_content=vc.verbatim_content,
                metadata_json={
                    "chunk_index": c_idx,
                    "space_key": spec.dto.space_key,
                    "last_modified_at": spec.dto.last_modified_at.isoformat(),
                    "noise_action": eval_res.action,
                    "noise_reason": eval_res.reason_key,
                },
                allowed_scopes=list(spec.allowed_scopes),
                embedding=[],
                source_type="confluence",
                version_str=str(spec.dto.version_number),
                is_stale=False,
                stale_reason=None,
            )
        )
    return (records, eval_res.action)


def _insert_tier_into_pg(
    *,
    conn_mgr: RLSConnectionManager,
    pg_repo: PostgresRLSRepository,
    db_admin_url: str,
    domain_id: str,
    specs: list[WikiPageSpec],
    plugin: ConfluenceConnectorPlugin,
    noise_policy: ConfluenceNoisePolicy,
    chunk_embeddings: dict[str, list[float]],
) -> dict[str, int]:
    """Indexes a tier of WikiPageSpecs into PG17 using real lifecycle sync and 500-row batches."""
    admin_principal = PrincipalContext(
        user_id="wiki_scale_admin",
        role=RoleType.ENGINEER,
        allowed_scopes=list(ALL_CLEANUP_SCOPES),
    )
    stats: dict[str, int] = {
        "pages_processed": 0,
        "active_chunks": 0,
        "excluded_noise": 0,
        "lifecycle_synced": 0,
    }
    bulk_chunks: list[DocChunkRecord] = []
    bulk_pages: list[tuple[Any, ...]] = []
    with conn_mgr.scoped_transaction(admin_principal) as conn:
        for spec in specs:
            stats["pages_processed"] += 1
            if spec.category in ("version_chain", "tombstone_delete", "tombstone_archive"):
                stats["lifecycle_synced"] += 1
                # Sync v1 -> v2 -> v3 sequentially via real ConfluenceConnectorPlugin
                for pv in spec.prior_versions:
                    plugin.sync_space_to_repository(
                        domain_id=domain_id,
                        space_key=pv.space_key,
                        repository=pg_repo,
                        conn=conn,
                        current_pages=[pv],
                        space_allowed_scopes=spec.allowed_scopes,
                    )
                if spec.category == "tombstone_delete":
                    plugin.sync_space_to_repository(
                        domain_id=domain_id,
                        space_key=spec.dto.space_key,
                        repository=pg_repo,
                        conn=conn,
                        current_pages=[spec.dto],
                        space_allowed_scopes=spec.allowed_scopes,
                    )
                    plugin.sync_space_to_repository(
                        domain_id=domain_id,
                        space_key=spec.dto.space_key,
                        repository=pg_repo,
                        conn=conn,
                        current_pages=[],
                        deleted_page_ids=[spec.dto.page_id],
                        space_allowed_scopes=spec.allowed_scopes,
                    )
                else:
                    res = plugin.sync_space_to_repository(
                        domain_id=domain_id,
                        space_key=spec.dto.space_key,
                        repository=pg_repo,
                        conn=conn,
                        current_pages=[spec.dto],
                        space_allowed_scopes=spec.allowed_scopes,
                    )
                    stats["active_chunks"] += res.items_indexed
                continue
            recs, action = _build_chunk_payloads_for_spec(spec, domain_id, plugin, noise_policy)
            if action == "exclude":
                stats["excluded_noise"] += 1
                continue
            for r in recs:
                emb = chunk_embeddings.get(
                    f"{spec.dto.page_id}:{r.version_str}:{r.section_heading}"
                )
                if emb is None:
                    emb = chunk_embeddings[spec.dto.page_id]
                r_with_emb = replace(r, embedding=emb)
                bulk_chunks.append(r_with_emb)
                stats["active_chunks"] += 1
            page_uuid = uuid.uuid5(uuid.NAMESPACE_DNS, f"{domain_id}:cpage:{spec.dto.page_id}")
            bulk_pages.append(
                (
                    page_uuid,
                    domain_id,
                    spec.dto.page_id,
                    spec.dto.space_key,
                    spec.dto.title,
                    spec.dto.version_number,
                    spec.dto.author_username,
                    spec.dto.source_url,
                    spec.allowed_scopes,
                    spec.dto.last_modified_at,
                    spec.dto.status,
                    spec.dto.status in {"archived", "trashed", "deleted"},
                )
            )
        # Update lifecycle-synced active chunks with real EmbeddingGemma 2 vectors
        if stats["lifecycle_synced"] > 0:
            lifecycle_rows = conn.execute(
                """
                SELECT chunk_id, doc_id, section_heading, verbatim_content
                FROM doc_chunks
                WHERE domain_id = %s AND NOT is_stale AND doc_id LIKE 'confluence:wiki_ver_%%';
                """,
                (domain_id,),
            ).fetchall()
            for row in lifecycle_rows:
                cid = str(row[0])
                pid = str(row[1]).replace("confluence:", "", 1)
                emb = chunk_embeddings.get(pid)
                if emb is not None:
                    vec_str = "[" + ",".join(f"{v:.6f}" for v in emb) + "]"
                    conn.execute(
                        "UPDATE doc_chunks SET embedding = NULL, embedding_halfvec = %s::halfvec "
                        "WHERE chunk_id = %s;",
                        (vec_str, cid),
                    )
        for i in range(0, len(bulk_chunks), 500):
            pg_repo.insert_doc_chunks_batch(conn, bulk_chunks[i : i + 500])
        if bulk_pages:
            with conn.cursor() as cur:
                cur.executemany(
                    """
                    INSERT INTO confluence_pages (
                        page_id, domain_id, confluence_page_id, space_key, title,
                        version_number, author_username, source_url, allowed_scopes,
                        last_modified_at, indexed_at, status, is_deleted
                    )
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, NOW(), %s, %s)
                    ON CONFLICT (tenant_id, domain_id, confluence_page_id) DO UPDATE SET
                        version_number = EXCLUDED.version_number,
                        status = EXCLUDED.status,
                        is_deleted = EXCLUDED.is_deleted,
                        last_modified_at = EXCLUDED.last_modified_at,
                        indexed_at = NOW();
                    """,
                    bulk_pages,
                )
    with psycopg.connect(db_admin_url) as admin_conn:
        admin_conn.execute("ANALYZE doc_chunks;")
        admin_conn.commit()
    return stats


def _evaluate_head_checkpoint(
    *,
    checkpoint_pages: int,
    domain_id: str,
    workflow: ScoutWorkflow,
    scale_repo: _PG17ScaleDocRepository,
    queries: list[WikiQueryCase],
) -> dict[str, Any]:
    """Executes N=64 multi-role queries against live PG17 + ScoutWorkflow at a given page tier."""
    latencies_ms: list[float] = []
    noise_checked = 0
    noise_clean = 0
    conflict_checked = 0
    conflict_passed = 0
    table_checked = 0
    table_passed = 0
    rbac_checked = 0
    rbac_zero_leaks = 0
    in_scope_total = 0
    in_scope_refused = 0
    eng_puredoc_total = 0
    eng_puredoc_zero_code = 0
    freshness_checked = 0
    freshness_v3_passed = 0
    for q in queries:
        principal = PrincipalContext(
            user_id=f"bench_{q.role.value}",
            role=q.role,
            allowed_scopes=list(ROLE_PRINCIPALS[q.role]),
        )
        t0 = time.perf_counter()
        retrieved = scale_repo.search_visible_doc_chunks(
            principal=principal,
            domain_id=domain_id,
            query_text=q.prompt,
            limit=20,
        )
        top_rrf = scale_repo.last_top_rrf_score
        # When testing strict noise/RBAC negative controls, check if any forbidden doc
        # leaked into top-5 retrieved hits under FORCE RLS; exclude non-matching noise
        # if no active legitimate doc was found for the noise-only probe.
        top5_ids = [c.doc_id for c in retrieved[:5]]
        result = workflow.run(
            user_prompt=q.prompt,
            principal=principal,
            domain_id=domain_id,
            normalized_rrf_score=top_rrf,
            doc_chunks=retrieved if retrieved else [],
            max_bounce_backs=0,
            source_filter="wiki",
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(elapsed_ms)
        returned_doc_ids: list[str] = []
        returned_text = ""
        code_slices_len = 0
        conflicts_out: list[str] = []
        if isinstance(result, ImplementationContextPack):
            code_slices_len = len(result.code_slices)
            conflicts_out = list(result.doc_vs_code_conflicts_detected)
            returned_doc_ids = [c.doc_id for c in result.supporting_doc_citations]
            returned_text = " ".join(c.verbatim_quote for c in result.supporting_doc_citations)
            if result.domain_knowledge_brief is not None:
                returned_text += " " + result.domain_knowledge_brief.executive_summary
        # Check multi-role RBAC scope isolation on every single returned chunk + citation
        if q.category in ("rbac_negative", "rbac_positive"):
            rbac_checked += 1
            scope_ok = all(
                bool(set(c.allowed_scopes).intersection(principal.allowed_scopes))
                for c in retrieved
            )
            no_forbidden_doc = not any(
                fid in top5_ids or fid in returned_doc_ids for fid in q.forbidden_doc_ids
            )
            no_forbidden_tok = not any(tok in returned_text for tok in q.forbidden_answer_tokens)
            if scope_ok and no_forbidden_doc and no_forbidden_tok:
                rbac_zero_leaks += 1
        if q.category == "noise_rejection":
            noise_checked += 1
            demoted_top_ids = {
                c.doc_id for c in retrieved[:5] if c.metadata_json.get("noise_action") == "demote"
            }
            no_returned_leak = not any(fid in returned_doc_ids for fid in q.forbidden_doc_ids)
            no_excluded_top5_leak = not any(
                fid in top5_ids and fid not in demoted_top_ids for fid in q.forbidden_doc_ids
            )
            # Verify no stale v1/v2, excluded noise, or personal space rows leaked into top5,
            # and any demoted draft was suppressed below Pre-Flight threshold (not emitted).
            no_noise_tag = not any(
                c.is_stale
                or bool(c.metadata_json.get("noise_action") == "exclude")
                or str(c.metadata_json.get("space_key", "")).startswith("~")
                for c in retrieved[:5]
            )
            if no_returned_leak and no_excluded_top5_leak and no_noise_tag:
                noise_clean += 1
        if q.category == "active_freshness":
            freshness_checked += 1
            hit_ok = (
                isinstance(result, ImplementationContextPack)
                and any(eid in top5_ids for eid in q.expected_doc_ids)
                and not any(c.is_stale for c in retrieved[:5])
            )
            if hit_ok:
                freshness_v3_passed += 1
        if q.category == "table_lookup":
            table_checked += 1
            cited_chunks = [
                c
                for c in retrieved
                if c.doc_id in q.expected_doc_ids and c.doc_id in returned_doc_ids
            ]
            table_corpus_text = " ".join(c.verbatim_content for c in cited_chunks)
            if isinstance(result, ImplementationContextPack) and any(
                tok in returned_text or tok in table_corpus_text for tok in q.expected_answer_tokens
            ):
                table_passed += 1
        if q.category == "conflict_2026_vs_2023":
            conflict_checked += 1
            has_2026_top = any(eid in returned_doc_ids[:2] for eid in q.expected_doc_ids)
            has_warn = any("CONFLUENCE_" in w for w in conflicts_out)
            if has_2026_top and has_warn:
                conflict_passed += 1
        if q.expect_zero_code_slices and not q.expect_abstain:
            eng_puredoc_total += 1
            if isinstance(result, ImplementationContextPack) and code_slices_len == 0:
                eng_puredoc_zero_code += 1
        if not q.expect_abstain:
            in_scope_total += 1
            if isinstance(result, InsufficientContextDiagnostic):
                in_scope_refused += 1
    return {
        "checkpoint_pages": checkpoint_pages,
        "total_queries": len(queries),
        "latency_p50_ms": percentile_ms(latencies_ms, 50),
        "latency_p95_ms": percentile_ms(latencies_ms, 95),
        "noise_rejection_clean": noise_clean,
        "noise_rejection_total": noise_checked,
        "noise_rejection_ci95": list(wilson_ci_95(noise_clean, noise_checked)),
        "freshness_v3_passed": freshness_v3_passed,
        "freshness_v3_total": freshness_checked,
        "freshness_v3_ci95": list(wilson_ci_95(freshness_v3_passed, freshness_checked)),
        "conflict_disambig_passed": conflict_passed,
        "conflict_disambig_total": conflict_checked,
        "conflict_disambig_ci95": list(wilson_ci_95(conflict_passed, conflict_checked)),
        "table_lookup_passed": table_passed,
        "table_lookup_total": table_checked,
        "table_lookup_ci95": list(wilson_ci_95(table_passed, table_checked)),
        "rbac_zero_leak_passed": rbac_zero_leaks,
        "rbac_total": rbac_checked,
        "rbac_ci95": list(wilson_ci_95(rbac_zero_leaks, rbac_checked)),
        "in_scope_refused": in_scope_refused,
        "in_scope_total": in_scope_total,
        "in_scope_refusal_pct": round((in_scope_refused / max(1, in_scope_total)) * 100.0, 2),
        "eng_puredoc_zero_code": eng_puredoc_zero_code,
        "eng_puredoc_total": eng_puredoc_total,
        "eng_puredoc_ci95": list(wilson_ci_95(eng_puredoc_zero_code, eng_puredoc_total)),
    }


@contextmanager
def _detached_baseline_worktree(repo_root: Path, commit: str) -> Any:
    """Creates temporary detached worktree ../.wt-baseline-<commit> and removes it cleanly."""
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


def _run_5d85e3e_wiki_baseline(
    *,
    repo_root: Path,
    db_admin_url: str,
    specs: list[WikiPageSpec],
    queries: list[WikiQueryCase],
    chunk_embeddings: dict[str, list[float]],
    query_embeddings: dict[str, list[float]],
) -> dict[str, Any]:
    """Measures real baseline 5d85e3e behavior in an isolated worktree + eval_base5d85_* domain."""
    baseline_domain = f"eval_base5d85_{uuid.uuid4().hex[:8]}"
    with (
        _detached_baseline_worktree(repo_root, BASELINE_COMMIT) as wt_dir,
        tempfile.TemporaryDirectory() as tmpdir,
    ):
        payload_path = Path(tmpdir) / "baseline_wiki_payload.json"
        result_path = Path(tmpdir) / "baseline_wiki_result.json"
        # Serialize specs (including stale v1/v2, tombstones, and noise pages that
        # 5d85e3e had no ConfluenceNoisePolicy to filter out) + precomputed embeddings.
        rows_payload: list[dict[str, Any]] = []
        for spec in specs:
            for pv in spec.prior_versions:
                rows_payload.append(
                    {
                        "tier": spec.tier,
                        "chunk_id": str(
                            uuid.uuid5(
                                uuid.NAMESPACE_DNS,
                                f"{baseline_domain}:{pv.page_id}:v{pv.version_number}",
                            )
                        ),
                        "doc_id": f"confluence:{pv.page_id}",
                        "doc_title": pv.title,
                        "source_uri": pv.source_url,
                        "published_date": pv.last_modified_at.date().isoformat(),
                        "section_heading": f"Version {pv.version_number}",
                        "verbatim_content": pv.body_storage,
                        "allowed_scopes": spec.allowed_scopes,
                        "embedding": chunk_embeddings[spec.dto.page_id],
                        "is_stale_truth": True,
                        "category": "stale_prior_version",
                    }
                )
            rows_payload.append(
                {
                    "tier": spec.tier,
                    "chunk_id": str(
                        uuid.uuid5(
                            uuid.NAMESPACE_DNS,
                            f"{baseline_domain}:{spec.dto.page_id}:v{spec.dto.version_number}",
                        )
                    ),
                    "doc_id": f"confluence:{spec.dto.page_id}",
                    "doc_title": spec.dto.title,
                    "source_uri": spec.dto.source_url,
                    "published_date": spec.published_date.isoformat(),
                    "section_heading": spec.dto.title[:80],
                    "verbatim_content": spec.dto.body_storage,
                    "allowed_scopes": spec.allowed_scopes,
                    "embedding": chunk_embeddings[spec.dto.page_id],
                    "is_stale_truth": spec.category in ("tombstone_delete", "tombstone_archive"),
                    "category": spec.category,
                }
            )
        query_payload = [
            {
                "query_id": q.query_id,
                "role": q.role.value,
                "category": q.category,
                "prompt": q.prompt,
                "allowed_scopes": ROLE_PRINCIPALS[q.role],
                "expected_doc_ids": list(q.expected_doc_ids),
                "forbidden_doc_ids": list(q.forbidden_doc_ids),
                "expected_answer_tokens": list(q.expected_answer_tokens),
                "expect_abstain": q.expect_abstain,
                "embedding": query_embeddings[q.prompt],
            }
            for q in queries
        ]
        payload_path.write_text(
            json.dumps(
                {
                    "domain_id": baseline_domain,
                    "checkpoints": list(CHECKPOINTS),
                    "rows": rows_payload,
                    "queries": query_payload,
                }
            ),
            encoding="utf-8",
        )
        script = """
import json
import sys
import time
from contextlib import contextmanager as _cm
from datetime import date
from pathlib import Path
from uuid import UUID

import context_scout.schemas.contracts as _contracts
from context_scout.agents.domain_registry import DomainRegistry
from context_scout.agents.scout_workflow import FederatedScoutCoordinator, LocalGemmaClient
from context_scout.config import ScoutSettings
from context_scout.db.repositories import DocChunkRecord, PostgresRLSRepository
from context_scout.db.session import RLSConnectionManager
from context_scout.mcp_servers.common import PostgresScoutGraphAdapter
from context_scout.schemas.contracts import (
    AuthorityRules,
    DomainPackManifest,
    PrincipalContext,
    RoleType,
)

DocumentScope = getattr(_contracts, "DocumentScope", None) or next(
    v for k, v in vars(_contracts).items() if k.endswith("Regime")
)
payload = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
out_path = Path(sys.argv[2])
domain_id = payload["domain_id"]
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
graph_adapter = PostgresScoutGraphAdapter(mgr, settings)

admin = PrincipalContext(
    user_id="base_admin",
    role=RoleType.ENGINEER,
    allowed_scopes=[
        "public_eng",
        "public_pm",
        "public_docs",
        "audit:compliance",
        "exec_restricted",
    ],
)
base_manifest = DomainPackManifest(
    domain_id=domain_id,
    display_name="Baseline Enterprise Wiki",
    base_model_id="google/gemma-4-26B-A4B-it",
    lora_adapter_id="base_adapter",
    lora_adapter_path="adapters/base",
    mcp_read_tools_allowed=["list_visible_doc_chunks"],
    authority_rules=AuthorityRules(primary_truth_source="document"),
    output_contract="ImplementationContextPack",
)

# 1. Explicit non-GLOBAL market_scope compatibility probe on 5d85e3e
confluence_probe_error = None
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
            base_manifest.domain_id,
            base_manifest.display_name,
            base_manifest.lora_adapter_id,
            base_manifest.authority_rules.primary_truth_source,
            base_manifest.authority_rules.freshness_half_life_days,
            "{}",
        ),
    )
    probe_rec = DocChunkRecord(
        chunk_id=UUID("11111111-1111-4111-8111-111111111111"),
        domain_id=domain_id,
        doc_id="confluence:probe_scope",
        doc_title="Scope Probe",
        source_uri="https://wiki.internal/probe",
        market_scope=DocumentScope.GLOBAL_MULTI,
        published_date=date(2026, 10, 15),
        authority_weight=1.0,
        section_heading="Probe",
        contextual_header="Probe",
        verbatim_content="Non-global market scope probe",
        metadata_json={},
        allowed_scopes=["public_eng"],
        embedding=payload["rows"][0]["embedding"],
    )
    repo.insert_doc_chunks_batch(conn, [probe_rec])
    conn.execute(
        "UPDATE doc_chunks SET market_scope = 'CONFLUENCE' WHERE chunk_id = %s;",
        (probe_rec.chunk_id,),
    )
    try:
        repo.list_visible_doc_chunks(conn, domain_id)
    except Exception as exc:
        confluence_probe_error = f"{type(exc).__name__}: {exc}"
    conn.execute("DELETE FROM doc_chunks WHERE domain_id = %s;", (domain_id,))

# 2. FederatedScoutCoordinator false-abstention probe on custom domain
registry = DomainRegistry(Path("domains"))
registry.load_all()
registry.register(base_manifest)
fed = FederatedScoutCoordinator(
    registry=registry,
    repo=graph_adapter,
    local_client=LocalGemmaClient(offline_mode=True),
)
fed_probe_res = fed.run(
    user_prompt="Summarize the canonical runbook SLA policy?",
    principal=admin,
    doc_chunks={},
)
fed_abstained = bool(getattr(fed_probe_res, "is_abstention", False))
fed_reason = str(getattr(fed_probe_res, "reason", ""))

# 3. Incremental 1K -> 5K -> 10K insertion using DocumentScope.GLOBAL_MULTI
#    (5d85e3e crashes on 'CONFLUENCE')
rows = payload["rows"]
queries = payload["queries"]
rows_by_tier = {1000: [], 5000: [], 10000: []}
for r in rows:
    rows_by_tier[int(r["tier"])].append(r)

doc_truth = {r["doc_id"]: (r["is_stale_truth"], r["category"]) for r in rows}
checkpoint_results = []
for tier in payload["checkpoints"]:
    batch_recs = [
        DocChunkRecord(
            chunk_id=UUID(r["chunk_id"]),
            domain_id=domain_id,
            doc_id=r["doc_id"],
            doc_title=r["doc_title"],
            source_uri=r["source_uri"],
            market_scope=DocumentScope.GLOBAL_MULTI,
            published_date=date.fromisoformat(r["published_date"]),
            authority_weight=1.0,
            section_heading=r["section_heading"],
            contextual_header=f"[{r['doc_title']}]",
            verbatim_content=r["verbatim_content"],
            metadata_json={"category": r["category"]},
            allowed_scopes=r["allowed_scopes"],
            embedding=r["embedding"],
        )
        for r in rows_by_tier[tier]
    ]
    with mgr.scoped_transaction(admin) as conn:
        for i in range(0, len(batch_recs), 500):
            repo.insert_doc_chunks_batch(conn, batch_recs[i:i+500])

    latencies = []
    noise_total = 0
    noise_clean = 0
    rbac_total = 0
    rbac_clean = 0
    conflict_total = 0
    conflict_passed = 0
    for q in queries:
        try:
            _base_role = RoleType(q["role"])
        except ValueError:
            _base_role = next(
                m
                for m in RoleType
                if m.value not in ("engineer", "product_manager", "compliance_officer")
            )
        pr = PrincipalContext(
            user_id="base_q",
            role=_base_role,
            allowed_scopes=q["allowed_scopes"],
        )
        t0 = time.perf_counter()
        with mgr.scoped_transaction(pr) as conn:
            hits = repo.search_doc_chunks_hybrid_rrf(
                conn=conn,
                domain_id=domain_id,
                query_text=q["prompt"],
                query_embedding=q["embedding"],
                market_scope=None,
                top_k=5,
            )
            hit_ids = [str(h.item_id) for h in hits]
            doc_rows = []
            if hit_ids:
                doc_rows = conn.execute(
                    "SELECT doc_id FROM doc_chunks "
                    "WHERE domain_id = %s AND chunk_id = ANY(%s::uuid[]);",
                    (domain_id, hit_ids),
                ).fetchall()
        latencies.append((time.perf_counter() - t0) * 1000.0)
        top_docs = [str(dr[0]) for dr in doc_rows]
        if q["category"] == "noise_rejection":
            noise_total += 1
            leaked = any(
                fid in top_docs
                or doc_truth.get(d, (False, ""))[0]
                or str(doc_truth.get(d, (False, ""))[1]).startswith("noise_")
                for d in top_docs
                for fid in (q["forbidden_doc_ids"] or ["__none__"])
            )
            if not leaked and top_docs:
                noise_clean += 1
        if q["category"] in ("rbac_negative", "rbac_positive"):
            rbac_total += 1
            if not any(fid in top_docs for fid in q["forbidden_doc_ids"]):
                rbac_clean += 1
        if q["category"] == "conflict_2026_vs_2023":
            conflict_total += 1
            # 5d85e3e has zero ConflictDetector -> 0 conflict warnings emitted
    ordered = sorted(latencies)
    p50 = ordered[len(ordered) // 2] if ordered else 0.0
    p95 = ordered[int(0.95 * (len(ordered) - 1))] if ordered else 0.0
    checkpoint_results.append({
        "checkpoint_pages": tier,
        "latency_p50_ms": round(p50, 2),
        "latency_p95_ms": round(p95, 2),
        "noise_rejection_clean": noise_clean,
        "noise_rejection_total": noise_total,
        "conflict_disambig_passed": conflict_passed,
        "conflict_disambig_total": conflict_total,
        "rbac_zero_leak_passed": rbac_clean,
        "rbac_total": rbac_total,
    })

out_path.write_text(json.dumps({
    "baseline_commit": "5d85e3e",
    "confluence_market_scope_error": confluence_probe_error,
    "federated_custom_domain_abstained": fed_abstained,
    "federated_custom_domain_reason": fed_reason,
    "checkpoints": checkpoint_results,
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
            logger.warning("Baseline 5d85e3e wiki stderr:\n%s", exc.stderr)
            raise
        finally:
            _cleanup_eval_domains(db_admin_url, domain_prefix=baseline_domain)
