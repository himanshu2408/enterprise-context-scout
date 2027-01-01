"""Command-Line Interface for Enterprise Context Scout.

Allows any developer cloning the repository to:
1. Inspect auto-detected host hardware (`context-scout hardware`).
2. Scaffold a brand-new specialized domain (`context-scout init-domain`).
3. Distill RAG-conditioned training/validation JSONL from any local code or document
   directory (`context-scout distill`).
4. Train a domain QLoRA adapter (`context-scout train`) and hot-register it into
   `DomainRegistry` and `AdapterPool` without editing platform code.
"""

from __future__ import annotations

import json
import logging
import uuid
from pathlib import Path
from typing import Any
from uuid import UUID

from context_scout.agents.domain_registry import DomainRegistry
from context_scout.agents.preflight_gate import (
    CUSTOM_DOC_EXTENSIONS,
    derive_custom_repo_name,
    persist_custom_domain_to_pg,
)
from context_scout.cli_pkg.benchmark_cmd import cmd_benchmark_domain
from context_scout.cli_pkg.domain_cmds import (
    _resolve_repo_name_for_path,
    cmd_distill_custom_domain,
    cmd_init_domain,
    cmd_query_domain,
    cmd_sync_domain,
)
from context_scout.cli_pkg.parser import build_cli_parser
from context_scout.cli_pkg.seed_helpers import (
    _batch_embed_sorted,
    _bulk_insert_code_domain_pg,
    _chunk_and_embed_docs,
    _collect_code_domain_records,
    _discover_public_demo_docs,
)
from context_scout.cli_pkg.train_and_ops_cmds import (
    cmd_hardware,
    cmd_import_bundle,
    cmd_migrate_base_model,
    cmd_purge_artifact,
    cmd_reconcile_state,
    cmd_train_domain,
    cmd_worker,
)
from context_scout.config import ScoutSettings
from context_scout.db.migrations_runner import (
    build_admin_url_from_postgres_env,
    run_alembic_downgrade,
    run_alembic_upgrade,
)
from context_scout.db.repos.pg_lexical_bm25 import purge_lexical_for_domain
from context_scout.db.repositories import PostgresRLSRepository
from context_scout.ingestion.git_merkle_indexer import (
    CODE_EXTENSIONS,
    compute_git_blob_sha,
)
from context_scout.retrieval.embedder import get_embedding_provider
from context_scout.schemas.contracts import PrincipalContext, RoleType

logger = logging.getLogger(__name__)


def cmd_seed_demo(
    *,
    repo_root: Path | None = None,
    domains_dir: Path | None = None,
    tenant_id: UUID | str | None = None,
    skip_migrations: bool = False,
    quick: bool = False,
    settings: ScoutSettings | None = None,
) -> dict[str, Any]:
    """Seeds all 4 real domain corpora into PG17 under FORCE RLS with zero tracked-file edits.

    Default (``quick=False``) indexes 100% of all 4 real corpora:
    - ``code_architecture_scout``: all ``src/context_scout/**/*.py`` (all subpackages & migrations),
      ``deploy/terraform/**/*.tf``, ``deploy/helm/context-scout/**/*.yaml``, + 1 CoW MR overlay.
    - ``enterprise_docs_scout``: all tracked public Markdown docs (root + ``docs/**/*.md``).
    - ``data_engineering_scout``: 100% of ``data/data_engineering/`` (or clean-clone fallback under
      ``examples/sample_corpora/data_engineering/``).
    - ``polyglot_code_scout``: 100% of ``data/unseen_repos_v2/`` (or clean-clone fallback under
      ``examples/sample_corpora/polyglot/``).
    Pass ``quick=True`` strictly for fast unit-test fixtures.
    """
    import hashlib
    from datetime import UTC, datetime

    from context_scout.agents.llm_backend import detect_adapter_weight_format
    from context_scout.agents.preflight_gate import (
        _should_skip_sync_parts,
    )
    from context_scout.db.schema import (
        DomainSyncManifestRecord,
        ModelArtifactRecord,
        OverlayFileDeltaRecord,
        RefSnapshotRecord,
        RepositoryRecord,
    )
    from context_scout.db.session import PoolRole, RLSConnectionManager
    from context_scout.ingestion.git_merkle_indexer import _resolve_commit_sha
    from context_scout.ingestion.repo_wiki_builder import RepoWikiBuilder
    from context_scout.schemas.contracts import DEFAULT_TENANT_ID
    from context_scout.security.betrvg_privacy import pseudonymize_actor_if_enabled
    from context_scout.telemetry.cost_governance import SessionBudgetTracker

    cfg = settings or ScoutSettings()
    root = (repo_root or Path.cwd()).resolve()
    dom_dir = (domains_dir or (root / "domains")).resolve()
    resolved_tid = UUID(str(tenant_id)) if tenant_id else DEFAULT_TENANT_ID

    # (a) Run idempotent Alembic upgrade so all PG17 FORCE RLS tables exist.
    if not skip_migrations:
        run_alembic_upgrade(cfg.db_admin_url, target_revision="head", app_db_url=cfg.db_app_url)

    registry = DomainRegistry(domains_dir=dom_dir)
    manifests = registry.load_all()
    if not manifests:
        raise FileNotFoundError(f"No DomainPack manifests found under {dom_dir}")

    try:
        head_commit_sha = _resolve_commit_sha(root, "HEAD")
    except Exception as exc:
        logger.debug("Using synthetic seed commit SHA (%s): %s", type(exc).__name__, exc)
        head_commit_sha = hashlib.sha1(f"seed-demo:{root.name}".encode()).hexdigest()

    code_domain_id = "code_architecture_scout"
    docs_domain_id = "enterprise_docs_scout"
    de_domain_id = "data_engineering_scout"
    poly_domain_id = "polyglot_code_scout"
    repo_name = "enterprise-context-scout"

    code_scopes = ["public", "public_eng", f"repo:{code_domain_id}", f"domain:{code_domain_id}"]
    doc_scopes = ["public", "public_docs", "corpus:enterprise_docs", f"domain:{docs_domain_id}"]
    de_scopes = ["public", "public_eng", "domain:data_engineering", f"domain:{de_domain_id}"]
    poly_scopes = ["public", "public_eng", f"domain:{poly_domain_id}"]

    from context_scout.retrieval.embedder import resolve_onboarding_embedding_model

    resolved_emb_model, resolved_emb_dims, resolved_emb_space_id = (
        resolve_onboarding_embedding_model(
            cfg.embedding_model_id if "embedding_model_id" in cfg.model_fields_set else None,
            cfg.embedding_dimensions if "embedding_dimensions" in cfg.model_fields_set else None,
            force_vector_768=True,
        )
    )
    embedder = get_embedding_provider(
        settings=cfg,
        model_id=resolved_emb_model,
        dimensions=resolved_emb_dims,
    )

    # ------------------------------------------------------------------
    # 1. code_architecture_scout (100% of src/context_scout + tf + helm)
    # ------------------------------------------------------------------
    target_code_paths: list[Path] = []
    src_pkg = root / "src" / "context_scout"
    if quick:
        for top_py in ("__init__.py", "config.py"):
            top_path = src_pkg / top_py
            if top_path.is_file():
                target_code_paths.append(top_path)
        for sub in (
            "api",
            "security",
            "agents",
            "retrieval",
            "db",
            "ops",
            "ast_engine",
            "telemetry",
            "schemas",
        ):
            sub_dir = src_pkg / sub
            if sub_dir.is_dir():
                target_code_paths.extend(
                    sorted(
                        p
                        for p in sub_dir.rglob("*.py")
                        if p.is_file()
                        and "__pycache__" not in p.parts
                        and not ("migrations" in p.parts and "versions" in p.parts)
                    )
                )
        tf_quick = root / "deploy" / "terraform" / "gcp-gke"
        if tf_quick.is_dir():
            target_code_paths.extend(sorted(p for p in tf_quick.glob("*.tf") if p.is_file()))
    else:
        if src_pkg.is_dir():
            target_code_paths.extend(
                sorted(
                    p for p in src_pkg.rglob("*.py") if p.is_file() and "__pycache__" not in p.parts
                )
            )
        tf_root = root / "deploy" / "terraform"
        if tf_root.is_dir():
            target_code_paths.extend(
                sorted(
                    p for p in tf_root.rglob("*.tf") if p.is_file() and ".terraform" not in p.parts
                )
            )
        helm_root = root / "deploy" / "helm" / "context-scout"
        if helm_root.is_dir():
            target_code_paths.extend(sorted(p for p in helm_root.rglob("*.yaml") if p.is_file()))

    code_entries = [(p, repo_name, p.relative_to(root).as_posix()) for p in target_code_paths]
    (
        code_file_records,
        ast_symbol_records,
        ast_edge_records,
        side_effect_records,
        code_repo_ids,
    ) = _collect_code_domain_records(
        domain_id=code_domain_id,
        file_entries=code_entries,
        allowed_scopes=code_scopes,
        tenant_id=resolved_tid,
        head_commit_sha=head_commit_sha,
        embedder=embedder,
        extract_side_effects=True,
        batch_size=64,
    )
    repo_uuid = code_repo_ids.get(
        repo_name,
        uuid.uuid5(uuid.NAMESPACE_URL, f"{resolved_tid}:{code_domain_id}:repo:{repo_name}"),
    )

    wiki_chunks = RepoWikiBuilder().build_wiki_chunks(
        domain_id=code_domain_id,
        repo_name=repo_name,
        code_files=code_file_records,
        symbols=ast_symbol_records,
        edges=ast_edge_records,
        side_effects=side_effect_records,
        commit_sha=head_commit_sha,
        tenant_id=resolved_tid,
        embed=True,
        embedder=embedder,
    )

    # Seed 1 real Copy-on-Write MR overlay (ref_snapshots + overlay_file_deltas) on StateReconciler.
    mr_snapshot: RefSnapshotRecord | None = None
    mr_deltas: list[OverlayFileDeltaRecord] = []
    reconciler_file = next(
        (
            cf
            for cf in code_file_records
            if cf.file_path == "src/context_scout/ops/state_reconciler.py"
        ),
        None,
    )
    if reconciler_file is not None:
        mr_head_sha = hashlib.sha1(f"{head_commit_sha}:mr/42:pitr-guard".encode()).hexdigest()
        overlay_addition = (
            "\n\n"
            "def verify_pitr_overlay_watermark_lag(\n"
            "    pg_lsn_lag_seconds: float,\n"
            "    max_allowed_lag_seconds: float = 30.0,\n"
            ") -> bool:\n"
            '    """MR !42 CoW overlay guard bounding PITR watermark lag before shard healing."""\n'
            "    return 0.0 <= pg_lsn_lag_seconds <= max_allowed_lag_seconds\n"
        )
        overlay_content = reconciler_file.raw_content.rstrip("\n") + overlay_addition
        overlay_blob_sha = compute_git_blob_sha(overlay_content.encode("utf-8"))
        base_lines = len(reconciler_file.raw_content.rstrip("\n").splitlines())
        mr_snapshot_id = uuid.uuid5(
            uuid.NAMESPACE_URL, f"{resolved_tid}:{code_domain_id}:mr_snapshot:42"
        )
        mr_snapshot = RefSnapshotRecord(
            snapshot_id=mr_snapshot_id,
            domain_id=code_domain_id,
            repo_name=repo_name,
            ref_name="mr/42",
            ref_kind="merge_request",
            base_commit_sha=head_commit_sha,
            head_commit_sha=mr_head_sha,
            allowed_scopes=list(code_scopes),
            repo_id=repo_uuid,
            mr_iid="42",
            state="open",
            metadata_json={
                "title": "feat(ops): bound PITR watermark lag in StateReconciler",
                "seeded_by": "context-scout seed-demo",
            },
            tenant_id=resolved_tid,
        )
        mr_deltas.append(
            OverlayFileDeltaRecord(
                delta_id=uuid.uuid5(
                    uuid.NAMESPACE_URL,
                    f"{resolved_tid}:{code_domain_id}:mr_delta:42:{reconciler_file.file_path}",
                ),
                snapshot_id=mr_snapshot_id,
                domain_id=code_domain_id,
                repo_name=repo_name,
                file_path=reconciler_file.file_path,
                change_type="modified",
                allowed_scopes=list(code_scopes),
                previous_file_path=reconciler_file.file_path,
                base_blob_sha=reconciler_file.git_blob_sha,
                overlay_blob_sha=overlay_blob_sha,
                language="python",
                raw_content=overlay_content,
                line_count=len(overlay_content.splitlines()),
                symbols_json=[
                    {
                        "qualified_name": (
                            "context_scout.ops.state_reconciler.verify_pitr_overlay_watermark_lag"
                        ),
                        "name": "verify_pitr_overlay_watermark_lag",
                        "symbol_kind": "function",
                        "start_line": base_lines + 3,
                        "end_line": len(overlay_content.splitlines()),
                    }
                ],
                edges_json=[],
                tenant_id=resolved_tid,
            )
        )

    # ------------------------------------------------------------------
    # 2. enterprise_docs_scout (100% of tracked public Markdown docs)
    # ------------------------------------------------------------------
    doc_paths = _discover_public_demo_docs(root)
    doc_files_count, doc_chunk_records = _chunk_and_embed_docs(
        domain_id=docs_domain_id,
        doc_paths=doc_paths,
        source_root=root,
        allowed_scopes=doc_scopes,
        tenant_id=resolved_tid,
        embedder=embedder,
        batch_size=64,
    )

    # ------------------------------------------------------------------
    # 3. data_engineering_scout (100% of data/data_engineering/ or CI fallback)
    # ------------------------------------------------------------------
    de_source_dir = root / "data" / "data_engineering"
    de_fallback_dir = root / "examples" / "sample_corpora" / "data_engineering"
    use_de_dir = de_fallback_dir if (quick or not de_source_dir.is_dir()) else de_source_dir
    de_doc_paths: list[Path] = []
    if use_de_dir.is_dir():
        de_doc_paths = sorted(
            p
            for p in use_de_dir.rglob("*")
            if p.is_file()
            and not p.name.startswith(".")
            and p.suffix.lower() in CUSTOM_DOC_EXTENSIONS
            and ".git" not in p.parts
            and not _should_skip_sync_parts(
                p.relative_to(use_de_dir).parts[:-1], is_multi_repo=True
            )
        )
    de_files_count, de_chunk_records = _chunk_and_embed_docs(
        domain_id=de_domain_id,
        doc_paths=de_doc_paths,
        source_root=use_de_dir,
        allowed_scopes=de_scopes,
        tenant_id=resolved_tid,
        embedder=embedder,
        batch_size=64,
    )

    # ------------------------------------------------------------------
    # 4. polyglot_code_scout (100% of data/unseen_repos_v2/ or CI fallback)
    # ------------------------------------------------------------------
    poly_source_dir = root / "data" / "unseen_repos_v2"
    poly_fallback_dir = root / "examples" / "sample_corpora" / "polyglot"
    use_poly_dir = poly_fallback_dir if (quick or not poly_source_dir.is_dir()) else poly_source_dir
    poly_entries: list[tuple[Path, str, str]] = []
    poly_effective_exts = set(CODE_EXTENSIONS) | {".cs"}
    if use_poly_dir.is_dir():
        for cf_p in sorted(use_poly_dir.rglob("*")):
            if not cf_p.is_file():
                continue
            if cf_p.suffix.lower() not in poly_effective_exts:
                continue
            rel_parts = cf_p.relative_to(use_poly_dir).parts
            if ".git" in rel_parts or _should_skip_sync_parts(rel_parts[:-1], is_multi_repo=True):
                continue
            r_name = derive_custom_repo_name(cf_p, use_poly_dir, poly_domain_id)
            rel_inside_repo = (
                "/".join(rel_parts[1:])
                if len(rel_parts) > 1 and rel_parts[0] == r_name
                else cf_p.relative_to(use_poly_dir).as_posix()
            )
            poly_entries.append((cf_p, r_name, rel_inside_repo))

    (
        poly_code_files,
        poly_ast_symbols,
        poly_ast_edges,
        _poly_se,
        poly_repo_ids,
    ) = _collect_code_domain_records(
        domain_id=poly_domain_id,
        file_entries=poly_entries,
        allowed_scopes=poly_scopes,
        tenant_id=resolved_tid,
        head_commit_sha=head_commit_sha,
        embedder=embedder,
        extract_side_effects=False,
        batch_size=64,
    )

    # ------------------------------------------------------------------
    # 5. Register ONLY genuine trained .safetensors adapters (NEVER fabricate fake weights!)
    # ------------------------------------------------------------------
    adapters_registered: list[dict[str, Any]] = []
    model_artifact_records: list[ModelArtifactRecord] = []
    all_seed_scopes: list[str] = list(
        dict.fromkeys(
            [
                *code_scopes,
                *doc_scopes,
                *de_scopes,
                *poly_scopes,
                "audit:compliance",
                *(sc for m in manifests.values() for sc in m.default_scopes),
            ]
        )
    )

    for dom_id, manifest in manifests.items():
        if not manifest.lora_enabled:
            continue
        raw_adapter_path = manifest.lora_adapter_path
        if raw_adapter_path.startswith("domains/"):
            adapter_dir = (dom_dir / raw_adapter_path[len("domains/") :]).resolve()
        else:
            adapter_dir = (root / raw_adapter_path).resolve()
        st_path = adapter_dir / "adapters.safetensors"
        alt_st_path = adapter_dir / "adapter_model.safetensors"
        active_st: Path | None = None
        if st_path.is_file() and st_path.stat().st_size > 8:
            active_st = st_path
        elif alt_st_path.is_file() and alt_st_path.stat().st_size > 8:
            active_st = alt_st_path
        if active_st is None:
            continue
        weight_fmt = detect_adapter_weight_format(active_st)
        if weight_fmt == "corrupt":
            continue

        weights_sha = hashlib.sha256(active_st.read_bytes()).hexdigest()
        base_rev_sha = hashlib.sha256(manifest.base_model_id.encode("utf-8")).hexdigest()
        ceiling = list(manifest.default_scopes) or ["public", "public_eng", f"domain:{dom_id}"]
        rel_adapter = manifest.lora_adapter_path.strip("/")
        cfg_file = adapter_dir / "adapter_config.json"
        lora_rank = 16
        lora_alpha = 32
        if cfg_file.is_file():
            try:
                cfg_data = json.loads(cfg_file.read_text(encoding="utf-8"))
                parsed_r = int(cfg_data.get("r", 16))
                if parsed_r in {8, 16, 32}:
                    lora_rank = parsed_r
                parsed_alpha = int(cfg_data.get("lora_alpha", 32))
                if parsed_alpha > 0:
                    lora_alpha = parsed_alpha
            except (OSError, ValueError, TypeError) as exc:
                logger.debug(
                    "Using default LoRA rank/alpha for %s (%s): %s",
                    dom_id,
                    type(exc).__name__,
                    exc,
                )

        model_artifact_records.append(
            ModelArtifactRecord(
                tenant_id=resolved_tid,
                domain_id=dom_id,
                artifact_id=manifest.lora_adapter_id or f"gemma4_26b_{dom_id}",
                artifact_kind="lora_adapter",
                base_model_id=manifest.base_model_id,
                base_model_revision_sha256=base_rev_sha,
                storage_uri=f"local://{rel_adapter}",
                weights_object_key=f"{rel_adapter}/{active_st.name}",
                config_object_key=f"{rel_adapter}/adapter_config.json",
                weights_sha256=weights_sha,
                lora_rank=lora_rank,
                lora_alpha=lora_alpha,
                use_rslora=True,
                use_dora=False,
                training_scope_ceiling=ceiling,
                allowed_scopes=ceiling,
                canary_leak_count=0,
                metadata_json={
                    "seeded_by": "context-scout seed-demo",
                    "weight_format": weight_fmt,
                    "safetensors_bytes": active_st.stat().st_size,
                },
                status="active",
                is_active=True,
            )
        )
        display_st = (
            str(active_st.relative_to(root)) if active_st.is_relative_to(root) else str(active_st)
        )
        adapters_registered.append(
            {
                "domain_id": dom_id,
                "artifact_id": manifest.lora_adapter_id,
                "safetensors_path": display_st,
                "safetensors_bytes": active_st.stat().st_size,
                "weight_format": weight_fmt,
            }
        )

    # ------------------------------------------------------------------
    # 6. Persist all 4 domains into PostgreSQL 17 under FORCE RLS
    # ------------------------------------------------------------------
    seed_principal = PrincipalContext(
        user_id="cli:seed-demo",
        role=RoleType.COMPLIANCE_OFFICER,
        allowed_scopes=all_seed_scopes,
        tenant_id=resolved_tid,
    )
    conn_mgr = RLSConnectionManager(cfg.db_app_url, use_pool=False, pool_role=PoolRole.INGESTION)
    pg_repo = PostgresRLSRepository()

    with conn_mgr.scoped_transaction(seed_principal, enable_hnsw_iterative_scan=False) as conn:
        for manifest in manifests.values():
            pg_repo.upsert_domain_pack(conn, manifest, tenant_id=resolved_tid)

        # Clean existing rows for all 4 domains idempotently before re-inserting.
        for target_dom in (code_domain_id, docs_domain_id, de_domain_id, poly_domain_id):
            conn.execute("DELETE FROM overlay_file_deltas WHERE domain_id = %s", (target_dom,))
            conn.execute("DELETE FROM ref_snapshots WHERE domain_id = %s", (target_dom,))
            conn.execute("DELETE FROM side_effects WHERE domain_id = %s", (target_dom,))
            conn.execute("DELETE FROM ast_edges WHERE domain_id = %s", (target_dom,))
            conn.execute("DELETE FROM ast_symbols WHERE domain_id = %s", (target_dom,))
            conn.execute("DELETE FROM code_files WHERE domain_id = %s", (target_dom,))
            purge_lexical_for_domain(conn, target_dom)
            conn.execute("DELETE FROM doc_chunks WHERE domain_id = %s", (target_dom,))
            from context_scout.whole_doc.sync_bridge import delete_domain_whole_doc_records

            delete_domain_whole_doc_records(conn, target_dom)
            conn.execute("DELETE FROM repositories WHERE domain_id = %s", (target_dom,))

        # Purge stale execution_telemetry for built-in demo_* principals & reset in-memory tracker.
        demo_principals = ("demo_engineer", "demo_pm", "demo_compliance")
        demo_ids_to_clear = list(
            dict.fromkeys(
                [
                    *demo_principals,
                    *(pseudonymize_actor_if_enabled(uid, resolved_tid) for uid in demo_principals),
                ]
            )
        )
        conn.execute(
            "DELETE FROM execution_telemetry WHERE principal_id = ANY(%s)",
            (demo_ids_to_clear,),
        )
        conn.execute(
            "DELETE FROM scout_sessions WHERE principal_id = ANY(%s) OR session_id = %s",
            (demo_ids_to_clear, "sess-default"),
        )
        budget_tracker = SessionBudgetTracker.get_instance()
        for uid in demo_principals:
            budget_tracker.reset_principal(uid, resolved_tid)

        # Repositories
        pg_repo.upsert_repository(
            conn,
            RepositoryRecord(
                repo_id=repo_uuid,
                domain_id=code_domain_id,
                repo_name=repo_name,
                source_type="local_git",
                remote_url=f"local://{repo_name}",
                default_branch="main",
                head_commit_sha=head_commit_sha,
                allowed_scopes=list(code_scopes),
                metadata_json={"seeded_by": "context-scout seed-demo"},
                tenant_id=resolved_tid,
            ),
        )
        for p_repo_name, p_repo_id in sorted(poly_repo_ids.items()):
            pg_repo.upsert_repository(
                conn,
                RepositoryRecord(
                    repo_id=p_repo_id,
                    domain_id=poly_domain_id,
                    repo_name=p_repo_name,
                    source_type="local_git",
                    remote_url=f"local://{poly_domain_id}/{p_repo_name}",
                    default_branch="main",
                    head_commit_sha=head_commit_sha,
                    allowed_scopes=list(poly_scopes),
                    metadata_json={"seeded_by": "context-scout seed-demo"},
                    tenant_id=resolved_tid,
                ),
            )

        # Bulk-insert code domains
        _bulk_insert_code_domain_pg(
            conn,
            domain_id=code_domain_id,
            tenant_id=resolved_tid,
            code_files=code_file_records,
            ast_symbols=ast_symbol_records,
            ast_edges=ast_edge_records,
        )
        side_effects_stored = pg_repo.upsert_side_effects_batch(conn, side_effect_records)
        if mr_snapshot is not None:
            pg_repo.upsert_ref_snapshot(conn, mr_snapshot)
            for delta in mr_deltas:
                pg_repo.upsert_overlay_file_delta(conn, delta)

        _bulk_insert_code_domain_pg(
            conn,
            domain_id=poly_domain_id,
            tenant_id=resolved_tid,
            code_files=poly_code_files,
            ast_symbols=poly_ast_symbols,
            ast_edges=poly_ast_edges,
        )

        # Batch-insert doc chunks (500 per batch) and mirror whole docs to whole_documents
        from context_scout.whole_doc.sync_bridge import mirror_chunks_to_whole_docs

        for chunk_list in (wiki_chunks, doc_chunk_records, de_chunk_records):
            for start in range(0, len(chunk_list), 500):
                pg_repo.insert_doc_chunks_batch(conn, chunk_list[start : start + 500])
            if chunk_list:
                mirror_chunks_to_whole_docs(conn, chunk_list, tenant_id=resolved_tid)

        now_dt = datetime.now(UTC)
        pg_repo.upsert_domain_sync_manifest(
            conn,
            DomainSyncManifestRecord(
                domain_id=code_domain_id,
                kind="code",
                source_dir="seed://enterprise-context-scout",
                repo_commit_shas={repo_name: head_commit_sha},
                code_files_indexed=len(code_file_records),
                ast_symbols_indexed=len(ast_symbol_records),
                ast_edges_indexed=len(ast_edge_records),
                doc_chunks_indexed=len(wiki_chunks),
                tenant_id=resolved_tid,
                synced_at=now_dt,
            ),
        )
        pg_repo.upsert_domain_sync_manifest(
            conn,
            DomainSyncManifestRecord(
                domain_id=docs_domain_id,
                kind="document",
                source_dir="seed://enterprise-docs",
                repo_commit_shas={},
                code_files_indexed=0,
                ast_symbols_indexed=0,
                ast_edges_indexed=0,
                doc_chunks_indexed=len(doc_chunk_records),
                tenant_id=resolved_tid,
                synced_at=now_dt,
            ),
        )
        pg_repo.upsert_domain_sync_manifest(
            conn,
            DomainSyncManifestRecord(
                domain_id=de_domain_id,
                kind="document",
                source_dir="seed://data-engineering",
                repo_commit_shas={},
                code_files_indexed=0,
                ast_symbols_indexed=0,
                ast_edges_indexed=0,
                doc_chunks_indexed=len(de_chunk_records),
                tenant_id=resolved_tid,
                synced_at=now_dt,
            ),
        )
        pg_repo.upsert_domain_sync_manifest(
            conn,
            DomainSyncManifestRecord(
                domain_id=poly_domain_id,
                kind="code",
                source_dir="seed://polyglot-code-scout",
                repo_commit_shas={r: head_commit_sha for r in poly_repo_ids},
                code_files_indexed=len(poly_code_files),
                ast_symbols_indexed=len(poly_ast_symbols),
                ast_edges_indexed=len(poly_ast_edges),
                doc_chunks_indexed=0,
                tenant_id=resolved_tid,
                synced_at=now_dt,
            ),
        )

        for art in model_artifact_records:
            pg_repo.register_model_artifact(conn, art)

    return {
        "status": "ok",
        "quick": quick,
        "tenant_id": str(resolved_tid),
        "commit_sha": head_commit_sha,
        "embedding_model_id": resolved_emb_model,
        "embedding_dimensions": resolved_emb_dims,
        "embedding_space_id": resolved_emb_space_id,
        "domain_packs_registered": sorted(manifests.keys()),
        "code_architecture_scout": {
            "code_files": len(code_file_records),
            "ast_symbols": len(ast_symbol_records),
            "ast_edges": len(ast_edge_records),
            "side_effects": side_effects_stored,
            "wiki_chunks": len(wiki_chunks),
            "mr_overlays": len(mr_deltas),
        },
        "enterprise_docs_scout": {
            "doc_files": doc_files_count,
            "doc_chunks": len(doc_chunk_records),
        },
        "data_engineering_scout": {
            "source_dir": str(use_de_dir.relative_to(root))
            if use_de_dir.is_relative_to(root)
            else str(use_de_dir),
            "doc_files": de_files_count,
            "doc_chunks": len(de_chunk_records),
        },
        "polyglot_code_scout": {
            "source_dir": str(use_poly_dir.relative_to(root))
            if use_poly_dir.is_relative_to(root)
            else str(use_poly_dir),
            "repositories": len(poly_repo_ids),
            "code_files": len(poly_code_files),
            "ast_symbols": len(poly_ast_symbols),
            "ast_edges": len(poly_ast_edges),
        },
        "model_artifacts_registered": len(model_artifact_records),
        "adapters": adapters_registered,
    }


def main(argv: list[str] | None = None) -> int:
    """Entry point for `context-scout` CLI."""
    parser = build_cli_parser()
    args = parser.parse_args(argv)

    cmd = args.command
    if cmd == "init":
        if args.hardware_only:
            return cmd_hardware()
        if not args.skip_hardware:
            cmd_hardware()
        out = cmd_seed_demo(
            repo_root=args.repo_root,
            domains_dir=args.domains_dir,
            tenant_id=args.tenant_id,
            skip_migrations=args.skip_migrations,
            quick=args.quick,
        )
        print(json.dumps(out, indent=2))
        return 0
    if cmd == "index":
        if args.index_command == "docs":
            cmd = "ingest-docs"
        elif args.index_command == "repo":
            if args.sync_only:
                cmd = "sync"
            else:
                init_out = cmd_init_domain(
                    domain_id=args.domain_id,
                    kind=args.kind,
                    display_name=args.display_name,
                    domains_dir=args.domains_dir,
                    source_dir=args.source_dir,
                )
                if args.sync:
                    sync_out = cmd_sync_domain(
                        domain_id=args.domain_id,
                        domains_dir=args.domains_dir,
                        force=True,
                    )
                    print(json.dumps({"init": init_out, "sync": sync_out}, indent=2))
                else:
                    print(json.dumps(init_out, indent=2))
                return 0
        elif args.index_command == "bundle":
            cmd = "import-bundle"
    elif cmd == "ops":
        ops_map = {
            "worker": "worker",
            "db": "db",
            "verify": "verify-backend",
            "benchmark": "benchmark-domain",
            "purge": "purge-artifact",
            "reconcile": "reconcile-state",
        }
        cmd = ops_map[args.ops_command]
    elif cmd == "lora":
        lora_map = {
            "distill": "distill",
            "train": "train",
            "migrate": "migrate-base-model",
        }
        cmd = lora_map[args.lora_command]

    if cmd == "hardware":
        return cmd_hardware()
    if cmd == "seed-demo":
        out = cmd_seed_demo(
            repo_root=args.repo_root,
            domains_dir=args.domains_dir,
            tenant_id=args.tenant_id,
            skip_migrations=args.skip_migrations,
            quick=args.quick,
        )
        print(json.dumps(out, indent=2))
        return 0
    if cmd == "ingest-docs":
        from context_scout.whole_doc.ingest import ingest_whole_docs

        out = ingest_whole_docs(
            args.path,
            domain_id=args.domain_id,
            tenant_id=args.tenant_id,
            allowed_scopes=args.allowed_scopes or None,
            source_type=args.source_type,
            replace_domain=bool(args.replace),
            skip_migrations=bool(args.skip_migrations),
            write_chunks=not bool(args.no_chunks),
            build_bm25s=bool(args.build_bm25s),
            domains_dir=args.domains_dir,
        )
        print(json.dumps(out, indent=2))
        return 0
    if cmd == "verify-backend":
        from context_scout.evals.backend_authenticity_suite import (
            run_backend_authenticity_suite,
        )

        report = run_backend_authenticity_suite(
            use_postgres=bool(args.postgres),
            use_live_mlx=bool(args.live_mlx),
            vllm_url=args.vllm_url,
            domain_ids=args.domain_ids or None,
            fail_under_threshold=float(args.fail_under_threshold),
            output_json=args.output_json,
            output_md=args.output_md,
        )
        summary_out = {
            "passed_cases": report.passed_cases,
            "total_cases": report.total_cases,
            "failed_cases": report.failed_cases,
            "pass_rate": round(report.pass_rate, 4),
            "threshold": report.threshold,
            "passed_threshold": report.passed_threshold,
            "category_summary": report.category_summary,
            "failed_details": [
                {
                    "case_id": r.case_id,
                    "domain_id": r.domain_id,
                    "reasons": r.failure_reasons,
                    "rrf": r.top_rrf_score,
                    "calibrated": r.calibrated_score,
                }
                for r in report.results
                if not r.passed
            ],
        }
        print(json.dumps(summary_out, indent=2))
        return 0 if report.passed_threshold else 2
    if cmd == "worker":
        return cmd_worker(
            poll_interval_seconds=args.poll_interval,
            max_idle_backoff_seconds=args.max_idle_backoff,
            once=args.once,
        )
    if cmd == "init-domain":
        out = cmd_init_domain(
            domain_id=args.domain_id,
            kind=args.kind,
            display_name=args.display_name,
            domains_dir=args.domains_dir,
            source_dir=args.source_dir,
        )
        print(json.dumps(out, indent=2))
        return 0
    if cmd == "distill":
        out = cmd_distill_custom_domain(
            domain_id=args.domain_id,
            source_dir=args.source_dir,
            num_samples=args.num_samples,
            domains_dir=args.domains_dir,
            data_dir=args.data_dir,
        )
        print(json.dumps(out, indent=2))
        return 0
    if cmd == "train":
        out = cmd_train_domain(
            domain_id=args.domain_id,
            steps=args.steps,
            domains_dir=args.domains_dir,
            data_dir=args.data_dir,
            use_mlx_native=args.mlx_native,
        )
        print(json.dumps(out, indent=2))
        return 0
    if cmd == "query":
        out = cmd_query_domain(
            domain_id=args.domain_id,
            prompt=args.prompt,
            domains_dir=args.domains_dir,
            handoff_apply=args.handoff_apply,
            repo_root=args.repo_root,
        )
        print(json.dumps(out, indent=2))
        return 0
    if cmd == "sync":
        out = cmd_sync_domain(
            domain_id=args.domain_id,
            domains_dir=args.domains_dir,
            force=True,
        )
        print(json.dumps(out, indent=2))
        return 0
    if cmd == "benchmark-domain":
        out = cmd_benchmark_domain(
            domain_id=args.domain_id,
            domains_dir=args.domains_dir,
            max_queries=args.max_queries,
            output_json=args.output_json,
            output_md=args.output_md,
            run_live_mlx=args.live_mlx,
        )
        print(json.dumps(out, indent=2))
        return 0
    if cmd == "db" and args.db_command == "upgrade":
        if args.from_postgres_env:
            admin_url = build_admin_url_from_postgres_env()
            app_db_url: str | None = None
        else:
            settings = ScoutSettings()
            admin_url = settings.db_admin_url
            app_db_url = settings.db_app_url
        run_alembic_upgrade(admin_url, target_revision=args.revision, app_db_url=app_db_url)
        print(json.dumps({"status": "ok", "target_revision": args.revision}, indent=2))
        return 0
    if cmd == "db" and args.db_command == "downgrade":
        admin_url = (
            build_admin_url_from_postgres_env()
            if args.from_postgres_env
            else ScoutSettings().db_admin_url
        )
        run_alembic_downgrade(admin_url, target_revision=args.revision)
        print(json.dumps({"status": "ok", "downgraded_to": args.revision}, indent=2))
        return 0
    if cmd == "import-bundle":
        out = cmd_import_bundle(
            domain_id=args.domain_id,
            bundle_path=args.bundle_path,
            tenant_id=args.tenant_id,
            allowed_scopes=args.allowed_scopes,
        )
        print(json.dumps(out, indent=2))
        return 0
    if cmd == "purge-artifact":
        out = cmd_purge_artifact(
            domain_id=args.domain_id,
            tenant_id=args.tenant_id,
            repo_name=args.repo_name,
            file_path=args.file_path,
            commit_sha=args.commit_sha,
            blob_sha=args.blob_sha,
            doc_id=args.doc_id,
            confluence_page_id=args.confluence_page_id,
            jira_issue_key=args.jira_issue_key,
            object_keys=args.object_keys,
            allowed_scopes=args.allowed_scopes or ("public",),
        )
        print(json.dumps(out, indent=2))
        return 0 if out.get("sla_met") else 2
    if cmd == "reconcile-state":
        out = cmd_reconcile_state(
            domain_id=args.domain_id,
            tenant_id=args.tenant_id,
            allowed_scopes=args.allowed_scopes or ("public", "public_eng", "public_docs"),
            prune_orphan_objects=args.prune_orphan_objects,
        )
        print(json.dumps(out, indent=2))
        return 0 if out.get("healed") else 2
    if cmd == "migrate-base-model":
        out = cmd_migrate_base_model(
            target_base_model_id=args.target_base_model_id,
            target_revision_sha256=args.target_revision_sha256,
            domain_ids=args.domain_ids,
            domains_dir=args.domains_dir,
            output_root=args.output_root,
            storage_uri=args.storage_uri,
            steps=args.steps,
            dpo_steps=args.dpo_steps,
            min_eval_task_f1=args.min_eval_f1,
            activate=args.activate,
            redistill=args.redistill,
            register_in_db=not args.no_register_db,
            tenant_id=args.tenant_id,
        )
        print(json.dumps(out, indent=2))
        return 0 if out.get("passed") else 2
    return 1


if __name__ == "__main__":
    raise SystemExit(main())

__all__ = [
    "_batch_embed_sorted",
    "_bulk_insert_code_domain_pg",
    "_chunk_and_embed_docs",
    "_collect_code_domain_records",
    "_discover_public_demo_docs",
    "_resolve_repo_name_for_path",
    "cmd_benchmark_domain",
    "cmd_distill_custom_domain",
    "cmd_hardware",
    "cmd_import_bundle",
    "cmd_init_domain",
    "cmd_migrate_base_model",
    "cmd_purge_artifact",
    "cmd_query_domain",
    "cmd_reconcile_state",
    "cmd_seed_demo",
    "cmd_sync_domain",
    "cmd_train_domain",
    "cmd_worker",
    "main",
    "persist_custom_domain_to_pg",
]
