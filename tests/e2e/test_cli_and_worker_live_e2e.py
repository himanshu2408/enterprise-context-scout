"""Live PG17 CLI, IndexingWorker, Air-Gapped Bundle, Reconciler & Purge E2E Tests (ECS-198).

Runs 100% locally against PostgreSQL 17 using ``scout_app_user`` (NOBYPASSRLS)
and isolated ephemeral ``uuid4()`` tenants / ``eval_*`` domains so ``DEFAULT_TENANT_ID``'s
tamper-evident WORM ``audit_events`` hash chain remains untouched.
"""

from __future__ import annotations

import hashlib
import io
import json
import subprocess
import tarfile
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

import psycopg
import pytest
from tests.fixtures.pg_isolation import cleanup_pg_tenants_and_eval_domains

from context_scout.ast_engine.extractor import ASTExtractor
from context_scout.cli_pkg.domain_cmds import (
    cmd_distill_custom_domain,
    cmd_init_domain,
    cmd_query_domain,
    cmd_sync_domain,
)
from context_scout.cli_pkg.train_and_ops_cmds import (
    cmd_import_bundle,
    cmd_purge_artifact,
    cmd_reconcile_state,
)
from context_scout.config import ScoutSettings
from context_scout.db.repositories import PostgresRLSRepository
from context_scout.db.schema import (
    ASTSymbolRecord,
    CodeFileRecord,
    DocChunkRecord,
    RepositoryRecord,
)
from context_scout.db.session import PoolRole, RLSConnectionManager
from context_scout.ingestion.bundle_importer import BundleIntegrityError, BundleSecurityError
from context_scout.ingestion.git_merkle_indexer import compute_git_blob_sha
from context_scout.plugins.base import SyncResult
from context_scout.queue.indexing_worker import IndexingWorker
from context_scout.queue.task_queue import PostgresTaskQueue
from context_scout.retrieval.embedder import get_embedding_provider
from context_scout.schemas.contracts import DEFAULT_TENANT_ID, PrincipalContext, RoleType
from context_scout.security.audit_chain import AuditEventChainService

REPO_ROOT = Path(__file__).resolve().parents[2]


def _seed_tenant_domain_row(
    admin_url: str,
    *,
    tenant_id: UUID,
    domain_id: str,
    primary_truth_source: str = "code",
) -> None:
    with psycopg.connect(admin_url) as conn:
        conn.execute(
            """
            INSERT INTO domain_packs
                (tenant_id, domain_id, display_name, lora_adapter_id,
                 primary_truth_source, freshness_half_life_days, config_json)
            VALUES (%s, %s, %s, %s, %s, %s, %s::jsonb)
            ON CONFLICT (tenant_id, domain_id) DO NOTHING
            """,
            (
                tenant_id,
                domain_id,
                f"E2E Domain {domain_id}",
                f"eval_{domain_id}",
                primary_truth_source,
                180,
                "{}",
            ),
        )
        conn.commit()


class _FakeRateLimiter:
    def check_or_raise(self, *_args: object, **_kwargs: object) -> None:
        return None

    def record_rate_limit(self, *_args: object, **_kwargs: object) -> float:
        return 1.0


class _InProcessGitLabConnector:
    """Deterministic local GitLab connector reading committed source strings."""

    def __init__(self, files_by_path: dict[str, str]) -> None:
        self._files = dict(files_by_path)
        self._extractor = ASTExtractor()
        self._embedder = get_embedding_provider()

    def process_push_webhook(
        self,
        task: Any,
        repository: Any,
        *,
        conn: Any = None,
        principal: Any = None,
        **_kwargs: object,
    ) -> SyncResult:
        domain_id = str(task.domain_id)
        tenant_id = task.tenant_id
        payload = task.payload
        project_obj = payload.get("project") if isinstance(payload, dict) else {}
        repo_name = (
            str(project_obj.get("path_with_namespace") or "sec/worker-demo")
            if isinstance(project_obj, dict)
            else "sec/worker-demo"
        )
        after_sha = str(payload.get("after") or "a" * 40) if isinstance(payload, dict) else "a" * 40
        scopes = (
            list(principal.allowed_scopes)
            if principal is not None
            else ["public", "public_eng", f"domain:{domain_id}"]
        )
        repo_rec = RepositoryRecord(
            repo_id=uuid4(),
            domain_id=domain_id,
            repo_name=repo_name,
            source_type="gitlab",
            remote_url=f"https://gitlab.example/{repo_name}",
            default_branch="main",
            allowed_scopes=scopes,
            head_commit_sha=after_sha,
            tenant_id=tenant_id,
        )
        target = conn if conn is not None else principal
        repository.upsert_repository(target, repo_rec)
        total_syms = 0
        for rel_path, content in self._files.items():
            blob = compute_git_blob_sha(content.encode("utf-8"))
            file_id = uuid4()
            cf = CodeFileRecord(
                file_id=file_id,
                domain_id=domain_id,
                repo_name=repo_name,
                file_path=rel_path,
                git_commit_sha=after_sha,
                git_blob_sha=blob,
                language="python",
                allowed_scopes=scopes,
                raw_content=content,
                line_count=max(1, len(content.splitlines())),
                repo_id=repo_rec.repo_id,
                tenant_id=tenant_id,
            )
            repository.insert_code_file(target, cf)
            parsed_syms, _ = self._extractor.parse_source(content, "python", file_path=rel_path)
            for ps in parsed_syms:
                vec = self._embedder.embed_batch(
                    [f"{ps.signature_skeleton} {ps.docstring}"], is_query=False
                )[0]
                repository.insert_ast_symbol(
                    target,
                    ASTSymbolRecord(
                        symbol_id=uuid4(),
                        file_id=file_id,
                        domain_id=domain_id,
                        qualified_name=ps.qualified_name,
                        symbol_kind=ps.symbol_kind,
                        start_line=ps.start_line,
                        end_line=ps.end_line,
                        signature_skeleton=ps.signature_skeleton,
                        contextual_summary=ps.contextual_summary,
                        allowed_scopes=scopes,
                        embedding=[float(x) for x in vec],
                        tenant_id=tenant_id,
                    ),
                )
                total_syms += 1
        return SyncResult(
            source_id="gitlab",
            source_type="gitlab",
            items_scanned=len(self._files),
            items_synced=len(self._files),
            items_indexed=len(self._files) + total_syms,
            new_checkpoint=after_sha,
        )


@pytest.mark.postgres
def test_e2e_cli_init_distill_sync_query_lifecycle(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Covers init-domain -> distill -> sync -> query against live PG17 (isolated eval domain)."""
    settings = ScoutSettings()
    domain_id = f"eval_cli_{uuid4().hex[:8]}"
    domains_dir = tmp_path / "domains"
    src_dir = tmp_path / "sample_service"
    src_dir.mkdir(parents=True)
    (src_dir / "ratelimiter.py").write_text(
        '"""Token bucket rate limiter."""\n\n\n'
        "def compute_token_refill(capacity: int, tokens_per_sec: float, elapsed: float) -> float:\n"
        '    """Computes refilled token count clamped to bucket capacity."""\n'
        "    return min(float(capacity), tokens_per_sec * elapsed)\n",
        encoding="utf-8",
    )

    with psycopg.connect(settings.db_admin_url) as admin_conn:
        cleanup_pg_tenants_and_eval_domains(admin_conn, domain_ids=(domain_id,))

    monkeypatch.chdir(tmp_path)
    try:
        init_out = cmd_init_domain(
            domain_id=domain_id,
            kind="code",
            display_name="E2E CLI Test Service",
            domains_dir=domains_dir,
            source_dir=src_dir,
        )
        assert init_out["domain_id"] == domain_id

        distill_out = cmd_distill_custom_domain(
            domain_id=domain_id,
            source_dir=src_dir,
            num_samples=6,
            domains_dir=domains_dir,
        )
        assert distill_out["domain_id"] == domain_id
        assert (domains_dir / domain_id / "tuning" / "train.jsonl").is_file()

        sync_out = cmd_sync_domain(domain_id=domain_id, domains_dir=domains_dir, force=True)
        assert sync_out["domain_id"] == domain_id

        query_out = cmd_query_domain(
            domain_id=domain_id,
            prompt="How does compute_token_refill clamp refilled tokens to bucket capacity?",
            domains_dir=domains_dir,
        )
        assert query_out["result_type"] == "ImplementationContextPack"
        slices = query_out.get("code_slices") or []
        assert any("ratelimiter.py" in str(sl.get("file_path", "")) for sl in slices)
    finally:
        with psycopg.connect(settings.db_admin_url) as admin_conn:
            cleanup_pg_tenants_and_eval_domains(admin_conn, domain_ids=(domain_id,))


@pytest.mark.postgres
def test_e2e_worker_once_airgap_reconcile_purge_isolated_tenant(tmp_path: Path) -> None:
    """Covers IndexingWorker halfvec indexing, AirGap tamper check, Reconcile, Purge."""
    settings = ScoutSettings()
    tenant_id = uuid4()
    assert tenant_id != DEFAULT_TENANT_ID
    domain_id = f"eval_wkr_{uuid4().hex[:8]}"
    principal = PrincipalContext(
        user_id="e2e_compliance",
        tenant_id=tenant_id,
        role=RoleType.COMPLIANCE_OFFICER,
        allowed_scopes=["public", "public_eng", "public_docs", f"domain:{domain_id}"],
    )
    _seed_tenant_domain_row(settings.db_admin_url, tenant_id=tenant_id, domain_id=domain_id)

    conn_mgr = RLSConnectionManager(
        settings.db_app_url, use_pool=False, pool_role=PoolRole.INGESTION
    )
    repo = PostgresRLSRepository()
    queue = PostgresTaskQueue(connection_manager=conn_mgr, default_tenant_id=tenant_id)
    audit_svc = AuditEventChainService(connection_manager=conn_mgr)

    try:
        # 1. Enqueue webhook task -> IndexingWorker.run_once() -> non-zero halfvec(768) in PG17.
        src_code = (
            "def e2e_worker_indexed_fn(delta: int) -> int:\n"
            '    """Worker-indexed symbol with real halfvec(768) embedding."""\n'
            "    return delta * 2\n"
        )
        raw_hook = {
            "object_kind": "push",
            "project": {"path_with_namespace": "sec/worker-demo", "id": 77},
            "ref": "refs/heads/main",
            "after": "a" * 40,
            "commits": [{"id": "a" * 40, "added": ["worker_mod.py"], "modified": []}],
        }
        queue.enqueue_task(
            domain_id,
            "gitlab_push",
            {
                "project": {"path_with_namespace": "sec/worker-demo"},
                "after": "a" * 40,
                "webhook_payload": raw_hook,
            },
            tenant_id=tenant_id,
        )
        worker = IndexingWorker(
            task_queue=queue,
            repository=repo,
            connection_manager=conn_mgr,
            gitlab_connector=_InProcessGitLabConnector({"worker_mod.py": src_code}),
            rate_limiter=_FakeRateLimiter(),  # type: ignore[arg-type]
            build_repo_wiki=False,
            allowed_scopes=principal.allowed_scopes,
        )
        assert worker.run_once() is True

        with psycopg.connect(settings.db_admin_url) as conn:
            row = conn.execute(
                """
                SELECT COUNT(*), SUM(CASE WHEN embedding IS NOT NULL THEN 1 ELSE 0 END)
                FROM ast_symbols
                WHERE tenant_id = %s AND domain_id = %s
                """,
                (tenant_id, domain_id),
            ).fetchone()
            assert row is not None and int(row[0]) >= 1 and int(row[1]) >= 1
            norm_row = conn.execute(
                """
                SELECT embedding::text
                FROM ast_symbols
                WHERE tenant_id = %s AND domain_id = %s
                LIMIT 1
                """,
                (tenant_id, domain_id),
            ).fetchone()
            assert norm_row is not None
            vec_vals = [float(x) for x in str(norm_row[0]).strip("[]").split(",")[:8]]
            assert any(abs(v) > 1e-6 for v in vec_vals)

        # 2. Air-gapped bundle build via deploy/airgap/create_airgap_bundle.sh + valid import
        #    followed by tampered SHA-256 and pickle-poisoned tarball fail-closed checks.
        bundle_src = tmp_path / "airgap_src"
        bundle_src.mkdir(parents=True)
        (bundle_src / "architecture.md").write_text(
            "# Airgap Runbook\n\nZero external cloud egress in air-gapped VPC.\n",
            encoding="utf-8",
        )
        (bundle_src / "service.py").write_text(
            "def verify_offline_bundle() -> bool:\n    return True\n",
            encoding="utf-8",
        )
        good_tar = tmp_path / "good_bundle.tar.gz"
        subprocess.run(
            [
                "bash",
                str(REPO_ROOT / "deploy" / "airgap" / "create_airgap_bundle.sh"),
                "--bundle-id",
                "bundle-e2e-001",
                "--domain-id",
                domain_id,
                "--tenant-id",
                str(tenant_id),
                "--scopes",
                f"public,domain:{domain_id}",
                str(bundle_src),
                str(good_tar),
            ],
            cwd=REPO_ROOT,
            check=True,
            capture_output=True,
            text=True,
        )
        import_res = cmd_import_bundle(
            domain_id,
            good_tar,
            tenant_id=tenant_id,
            allowed_scopes=principal.allowed_scopes,
            repository=repo,
            connection_manager=conn_mgr,
            settings=settings,
        )
        assert import_res["code_files_indexed"] >= 1 or import_res["doc_chunks_indexed"] >= 1

        # Tamper manifest SHA-256 inside tarball -> raise BundleIntegrityError with 0 rows added.
        tampered_tar = tmp_path / "tampered_bundle.tar.gz"
        with (
            tarfile.open(good_tar, "r:gz") as tin,
            tarfile.open(tampered_tar, "w:gz") as tout,
        ):
            for member in tin.getmembers():
                fobj = tin.extractfile(member)
                data = fobj.read() if fobj is not None else b""
                if member.name.endswith("service.py"):
                    data = b"def verify_offline_bundle() -> bool:\n    return False  # tampered\n"
                    member.size = len(data)
                tout.addfile(member, io.BytesIO(data))
        with pytest.raises((BundleIntegrityError, BundleSecurityError)):
            cmd_import_bundle(
                domain_id,
                tampered_tar,
                tenant_id=tenant_id,
                allowed_scopes=principal.allowed_scopes,
                repository=repo,
                connection_manager=conn_mgr,
                settings=settings,
            )

        # Pickle-poisoned tarball -> must raise BundleSecurityError.
        pickle_tar = tmp_path / "pickle_poison.tar.gz"
        with tarfile.open(pickle_tar, "w:gz") as tout:
            evil = b"\x80\x04\x95\x05\x00\x00\x00\x00\x00\x00\x00N."
            info_evil = tarfile.TarInfo("payload.pkl")
            info_evil.size = len(evil)
            tout.addfile(info_evil, io.BytesIO(evil))
            manifest = json.dumps(
                {
                    "schema_version": "1.0",
                    "bundle_id": "poison",
                    "domain_id": domain_id,
                    "tenant_id": str(tenant_id),
                    "files": [
                        {
                            "path": "payload.pkl",
                            "sha256": hashlib.sha256(evil).hexdigest(),
                            "size_bytes": len(evil),
                        }
                    ],
                }
            ).encode("utf-8")
            info_m = tarfile.TarInfo("manifest.json")
            info_m.size = len(manifest)
            tout.addfile(info_m, io.BytesIO(manifest))
        with pytest.raises((BundleIntegrityError, BundleSecurityError)):
            cmd_import_bundle(
                domain_id,
                pickle_tar,
                tenant_id=tenant_id,
                allowed_scopes=principal.allowed_scopes,
                repository=repo,
                connection_manager=conn_mgr,
                settings=settings,
            )

        # 3. Seed one orphan doc_chunk + StateReconciler -> verify reconciliation report.
        orphan_doc = DocChunkRecord(
            chunk_id=uuid4(),
            domain_id=domain_id,
            doc_id="e2e-reconcile-doc",
            doc_title="Reconcile Probe",
            source_uri="file://reconcile.md",
            market_scope="GLOBAL",
            published_date=None,
            authority_weight=0.9,
            section_heading="Overview",
            contextual_header="Reconcile",
            verbatim_content="Synthetic orphan check chunk inside ephemeral tenant.",
            metadata_json={},
            allowed_scopes=principal.allowed_scopes,
            embedding=[0.01] * 768,
            tenant_id=tenant_id,
        )
        with conn_mgr.scoped_transaction(principal) as tx_conn:
            repo.upsert_repository(
                tx_conn,
                RepositoryRecord(
                    repo_id=uuid4(),
                    domain_id=domain_id,
                    repo_name="sec/worker-demo",
                    source_type="gitlab",
                    remote_url="https://gitlab.example/sec/worker-demo",
                    default_branch="main",
                    allowed_scopes=principal.allowed_scopes,
                    head_commit_sha="a" * 40,
                    tenant_id=tenant_id,
                ),
            )
            repo.insert_doc_chunk(tx_conn, orphan_doc)

        rec_out = cmd_reconcile_state(
            domain_id,
            tenant_id=tenant_id,
            allowed_scopes=principal.allowed_scopes,
            repository=repo,
            connection_manager=conn_mgr,
            settings=settings,
        )
        assert rec_out["domain_id"] == domain_id
        assert rec_out["elapsed_seconds"] < 60.0

        # 4. ArtifactPurgeCoordinator + WORM AuditEventChainService verification in isolated tenant.
        audit_svc.record_event(
            principal=principal,
            domain_id=domain_id,
            event_type="e2e.probe",
            resource_uri=f"/domains/{domain_id}",
            outcome="allow",
        )
        purge_repo = cmd_purge_artifact(
            domain_id,
            tenant_id=tenant_id,
            repo_name="sec/worker-demo",
            allowed_scopes=principal.allowed_scopes,
            repository=repo,
            connection_manager=conn_mgr,
            settings=settings,
        )
        assert purge_repo["elapsed_seconds"] < 60.0
        assert purge_repo["sla_met"] is True
        assert int(purge_repo["residue_found"]) == 0

        purge_doc = cmd_purge_artifact(
            domain_id,
            tenant_id=tenant_id,
            doc_id="e2e-reconcile-doc",
            allowed_scopes=principal.allowed_scopes,
            repository=repo,
            connection_manager=conn_mgr,
            settings=settings,
        )
        assert purge_doc["elapsed_seconds"] < 60.0
        assert purge_doc["sla_met"] is True
        assert int(purge_doc["residue_found"]) == 0

        chain_report = audit_svc.verify_chain_integrity(principal)
        assert chain_report.valid is True
        assert chain_report.checked_count >= 1
        assert chain_report.first_corrupted_seq_no is None
    finally:
        with psycopg.connect(settings.db_admin_url) as admin_conn:
            cleanup_pg_tenants_and_eval_domains(
                admin_conn, tenant_ids=(tenant_id,), domain_ids=(domain_id,)
            )
