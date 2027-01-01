"""Hardware, training, base-model migration, bundle/purge/reconcile, and worker CLI commands."""

from __future__ import annotations

import json
import logging
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any
from uuid import UUID

import yaml

from context_scout.agents.domain_registry import DomainRegistry
from context_scout.config import ScoutSettings, detect_hardware_profile
from context_scout.db.repositories import PostgresRLSRepository
from context_scout.schemas.contracts import PrincipalContext, RoleType
from context_scout.tuning.train_mlx_lora import LocalQLoRATrainer

logger = logging.getLogger(__name__)


def _resolve_scout_settings() -> Any:
    cli_mod = sys.modules.get("context_scout.cli")
    if cli_mod is not None and hasattr(cli_mod, "ScoutSettings"):
        return cli_mod.ScoutSettings
    return ScoutSettings


def cmd_hardware() -> int:
    """Prints the auto-detected hardware profile as JSON."""
    profile = detect_hardware_profile(_resolve_scout_settings()())
    print(json.dumps(profile, indent=2))
    return 0


def cmd_train_domain(
    domain_id: str,
    steps: int = 20,
    domains_dir: Path = Path("domains"),
    data_dir: Path | None = None,
    use_mlx_native: bool = False,
) -> dict[str, Any]:
    """Trains rsLoRA/QLoRA adapter for domain_id and registers it in DomainRegistry."""
    from context_scout.tuning.specialization_compiler import SpecializationCompiler
    from context_scout.tuning.train_peft_lora import PEFTRsLoRATrainer, PEFTTrainingConfig

    tuning_root = domains_dir / domain_id / "tuning"
    if data_dir is not None and (data_dir / domain_id / "train.jsonl").exists():
        tuning_root = data_dir / domain_id
    train_jsonl = tuning_root / "train.jsonl"
    valid_jsonl = tuning_root / "valid.jsonl"
    eval_jsonl = tuning_root / "eval.jsonl"
    canaries_json = tuning_root / "canaries.json"
    if not train_jsonl.exists():
        raise FileNotFoundError(
            f"Training data not found for '{domain_id}'. Run `context-scout distill` first."
        )

    manifest_path = domains_dir / domain_id / "domain.yaml"
    manifest: dict[str, Any] = {}
    if manifest_path.exists():
        with open(manifest_path, encoding="utf-8") as f:
            manifest = yaml.safe_load(f) or {}
        default_rel = f"domains/{domain_id}/adapters/gemma4_26b_{domain_id}"
        rel_adapter = manifest.get("lora_adapter_path", default_rel)
        if str(rel_adapter).startswith("domains/"):
            output_dir = domains_dir / str(rel_adapter)[len("domains/") :]
        else:
            output_dir = Path(rel_adapter)
    else:
        output_dir = domains_dir / domain_id / "adapters" / f"gemma4_26b_{domain_id}"

    if use_mlx_native:
        mlx_trainer = LocalQLoRATrainer()
        mlx_res = mlx_trainer.train(
            train_jsonl=train_jsonl,
            valid_jsonl=valid_jsonl,
            output_adapter_dir=output_dir,
            domain_id=domain_id,
            num_steps=steps,
            use_mlx_native=True,
        )
        registry = DomainRegistry(domains_dir=domains_dir)
        registry.load_all()
        verification = registry.adapter_pool.verify_adapter(domain_id, base_dir=domains_dir.parent)
        return {
            "domain_id": domain_id,
            "status": mlx_res.status,
            "initial_loss": mlx_res.metrics.initial_loss,
            "final_loss": mlx_res.metrics.final_loss,
            "safetensors_path": str(mlx_res.safetensors_path),
            "adapter_verified": verification.get("is_valid", False),
        }

    spec_path = domains_dir / domain_id / "specialization.yaml"
    compiled = None
    if spec_path.is_file():
        compiler = SpecializationCompiler(
            workspace_root=domains_dir.resolve().parent,
            domains_dir=domains_dir.resolve(),
        )
        compiled = compiler.compile(spec_path, domain_yaml_path=manifest_path)
        peft_cfg = PEFTTrainingConfig.from_compiled(
            compiled,
            sft_steps=max(1, steps),
            eval_steps=max(1, min(steps, 5)),
            dpo_steps=0,
            max_seq_length=512,
        )
    else:
        scopes = [
            str(s).strip() for s in (manifest.get("default_scopes") or ()) if str(s).strip()
        ] or ["public", "public_eng", f"domain:{domain_id}"]
        peft_cfg = PEFTTrainingConfig(
            domain_id=domain_id,
            base_model_id=str(manifest.get("base_model_id") or "google/gemma-4-26B-A4B-it"),
            training_scope_ceiling=scopes,
            sft_steps=max(1, steps),
            eval_steps=max(1, min(steps, 5)),
            dpo_steps=0,
            max_seq_length=512,
        )

    peft_trainer = PEFTRsLoRATrainer(peft_cfg, use_gpu_lock=False)
    peft_res = peft_trainer.train(
        train_jsonl=train_jsonl,
        valid_jsonl=valid_jsonl,
        eval_jsonl=eval_jsonl if eval_jsonl.is_file() else None,
        canaries_json=canaries_json if canaries_json.is_file() else None,
        compiled=compiled,
        output_adapter_dir=output_dir,
        artifact_id=str(manifest.get("lora_adapter_id") or f"gemma4_26b_{domain_id}"),
        allow_offline_tiny_model=True,
        require_canary_gate=canaries_json.is_file(),
    )

    registry = DomainRegistry(domains_dir=domains_dir)
    registry.load_all()
    verification = registry.adapter_pool.verify_adapter(domain_id, base_dir=domains_dir.parent)

    return {
        "domain_id": domain_id,
        "status": "COMPLETED",
        "initial_loss": peft_res.sft_initial_loss,
        "final_loss": peft_res.sft_final_loss,
        "best_eval_task_f1": peft_res.best_eval_task_f1,
        "canary_leak_count": peft_res.canary_audit.canary_leak_count,
        "use_rslora": True,
        "safetensors_path": str(peft_res.safetensors_path),
        "adapter_verified": verification.get("is_valid", False),
    }


def cmd_migrate_base_model(
    target_base_model_id: str,
    *,
    target_revision_sha256: str | None = None,
    domain_ids: Sequence[str] = (),
    domains_dir: Path = Path("domains"),
    output_root: Path | None = None,
    storage_uri: str | None = None,
    steps: int = 8,
    dpo_steps: int = 4,
    min_eval_task_f1: float = 0.0,
    activate: bool = False,
    redistill: bool = False,
    register_in_db: bool = True,
    allow_synthetic_artifact_registration: bool = False,
    tenant_id: UUID | str | None = None,
    rls_conn_manager: Any | None = None,
    in_memory_repo: Any | None = None,
    object_store: Any | None = None,
    cosign_private_key: Any | None = None,
    cosign_verifier: Any | None = None,
    settings: ScoutSettings | None = None,
) -> dict[str, Any]:
    """Runs the 4-stage ``migrate-base-model`` replay DAG across domain specializations."""
    import hashlib

    from context_scout.schemas.contracts import DEFAULT_TENANT_ID
    from context_scout.tuning.train_peft_lora import BaseModelMigrationOrchestrator

    cfg = settings or _resolve_scout_settings()()
    resolved_tid = UUID(str(tenant_id)) if tenant_id else DEFAULT_TENANT_ID
    rev_sha = (
        target_revision_sha256.strip().lower()
        if target_revision_sha256
        else hashlib.sha256(target_base_model_id.encode("utf-8")).hexdigest()
    )
    orchestrator = BaseModelMigrationOrchestrator(
        domains_dir=domains_dir,
        settings=cfg,
        tenant_id=resolved_tid,
        rls_conn_manager=rls_conn_manager,
        in_memory_repo=in_memory_repo,
        object_store=object_store,
    )
    report = orchestrator.migrate(
        target_base_model_id=target_base_model_id,
        target_base_model_revision_sha256=rev_sha,
        domain_ids=domain_ids or None,
        output_root=output_root,
        storage_uri=storage_uri,
        sft_steps=steps,
        dpo_steps=dpo_steps,
        min_eval_task_f1=min_eval_task_f1,
        cosign_private_key=cosign_private_key,
        cosign_verifier=cosign_verifier,
        activate=activate,
        register_in_db=register_in_db,
        allow_offline_tiny_model=True,
        allow_synthetic_artifact_registration=allow_synthetic_artifact_registration,
        redistill=redistill,
    )
    return {
        "passed": report.passed,
        "target_base_model_id": report.target_base_model_id,
        "target_base_model_revision_sha256": report.target_base_model_revision_sha256,
        "migrated_domains": [
            {
                "domain_id": d.domain_id,
                "previous_base_model_id": d.previous_base_model_id,
                "target_base_model_id": d.target_base_model_id,
                "artifact_id": d.artifact_id,
                "eval_task_f1": d.eval_task_f1,
                "canary_leak_count": d.canary_leak_count,
                "weights_sha256": d.weights_sha256,
                "storage_uri": d.storage_uri,
                "activated": d.activated,
                "stages_completed": list(d.stages_completed),
            }
            for d in report.migrated_domains
        ],
    }


def cmd_import_bundle(
    domain_id: str,
    bundle_path: Path | str,
    *,
    tenant_id: UUID | str | None = None,
    allowed_scopes: Sequence[str] = (),
    repository: Any | None = None,
    connection_manager: Any | None = None,
    zoekt_index: Any | None = None,
    object_store: Any | None = None,
    settings: ScoutSettings | None = None,
) -> dict[str, Any]:
    """Verify, scrub, and ingest an offline air-gapped `.tar.gz`/directory bundle."""
    from context_scout.db.session import PoolRole, RLSConnectionManager
    from context_scout.ingestion.bundle_importer import AirGappedBundleImporter
    from context_scout.storage.object_store import get_artifact_object_store

    cfg = settings or _resolve_scout_settings()()
    resolved_tid = UUID(str(tenant_id)) if tenant_id else None
    if repository is None:
        repository = PostgresRLSRepository()
        if connection_manager is None:
            connection_manager = RLSConnectionManager(
                cfg.db_app_url,
                use_pool=False,
                pool_role=PoolRole.INGESTION,
            )

    importer = AirGappedBundleImporter(
        repository=repository,
        connection_manager=connection_manager,
        zoekt_index=zoekt_index,
        object_store=object_store or get_artifact_object_store(cfg),
    )
    report = importer.import_bundle(
        bundle_path,
        domain_id=domain_id,
        tenant_id=resolved_tid,
        default_allowed_scopes=allowed_scopes,
    )
    return report.to_dict()


def cmd_purge_artifact(
    domain_id: str,
    *,
    tenant_id: UUID | str | None = None,
    repo_name: str | None = None,
    file_path: str | None = None,
    commit_sha: str | None = None,
    blob_sha: str | None = None,
    doc_id: str | None = None,
    confluence_page_id: str | None = None,
    jira_issue_key: str | None = None,
    object_keys: Sequence[str] = (),
    allowed_scopes: Sequence[str] = ("public",),
    include_derived_wiki: bool = True,
    purge_domain: bool = False,
    repository: Any | None = None,
    connection_manager: Any | None = None,
    zoekt_index: Any | None = None,
    object_store: Any | None = None,
    permission_cache: Any | None = None,
    domains_dir: Path | None = None,
    settings: ScoutSettings | None = None,
) -> dict[str, Any]:
    """Execute <60s multi-store purge + zero-residue verification across PG17/Zoekt/Store."""
    from context_scout.db.session import PoolRole, RLSConnectionManager
    from context_scout.ops.artifact_purger import ArtifactPurgeCoordinator
    from context_scout.schemas.contracts import DEFAULT_TENANT_ID
    from context_scout.security.permission_mirror import CachedPermissionMirrorService
    from context_scout.storage.object_store import get_artifact_object_store

    cfg = settings or _resolve_scout_settings()()
    resolved_tid = UUID(str(tenant_id)) if tenant_id else DEFAULT_TENANT_ID
    principal = PrincipalContext(
        user_id="cli:purge-artifact",
        role=RoleType.COMPLIANCE_OFFICER,
        allowed_scopes=[s.strip() for s in allowed_scopes if s and s.strip()] or ["public"],
        tenant_id=resolved_tid,
    )

    if repository is None:
        repository = PostgresRLSRepository()
        if connection_manager is None:
            connection_manager = RLSConnectionManager(
                cfg.db_app_url,
                use_pool=False,
                pool_role=PoolRole.INGESTION,
            )

    if permission_cache is None:
        redis_url = (cfg.redis_url or "").strip() or None
        permission_cache = CachedPermissionMirrorService(redis_url=redis_url)

    coordinator = ArtifactPurgeCoordinator(
        repository=repository,
        connection_manager=connection_manager,
        zoekt_index=zoekt_index,
        object_store=object_store or get_artifact_object_store(cfg),
        permission_cache=permission_cache,
        domains_dir=domains_dir or cfg.domains_dir,
        settings=cfg,
    )
    report = coordinator.purge(
        principal,
        domain_id,
        repo_name=repo_name,
        file_path=file_path,
        commit_sha=commit_sha,
        blob_sha=blob_sha,
        doc_id=doc_id,
        confluence_page_id=confluence_page_id,
        jira_issue_key=jira_issue_key,
        object_keys=object_keys,
        include_derived_wiki=include_derived_wiki,
        purge_domain=purge_domain,
    )
    return report.to_dict()


def cmd_reconcile_state(
    domain_id: str,
    *,
    tenant_id: UUID | str | None = None,
    allowed_scopes: Sequence[str] = ("public", "public_eng", "public_docs"),
    prune_orphan_objects: bool = False,
    repository: Any | None = None,
    connection_manager: Any | None = None,
    zoekt_index: Any | None = None,
    object_store: Any | None = None,
    object_stores_by_scheme: dict[str, Any] | None = None,
    adapter_sidecar: Any | None = None,
    task_queue: Any | None = None,
    embedder: Any | None = None,
    permission_cache: Any | None = None,
    domains_dir: Path | None = None,
    settings: ScoutSettings | None = None,
) -> dict[str, Any]:
    """Reconcile PG17 state, Zoekt shards, GCS/S3 manifests, embeddings, & LoRA watermarks."""
    from context_scout.db.session import PoolRole, RLSConnectionManager
    from context_scout.ops.state_reconciler import StateReconciler
    from context_scout.schemas.contracts import DEFAULT_TENANT_ID
    from context_scout.security.permission_mirror import CachedPermissionMirrorService
    from context_scout.storage.object_store import get_artifact_object_store

    cfg = settings or _resolve_scout_settings()()
    resolved_tid = UUID(str(tenant_id)) if tenant_id else DEFAULT_TENANT_ID
    principal = PrincipalContext(
        user_id="cli:reconcile-state",
        role=RoleType.COMPLIANCE_OFFICER,
        allowed_scopes=[s.strip() for s in allowed_scopes if s and s.strip()] or ["public"],
        tenant_id=resolved_tid,
    )

    if repository is None:
        repository = PostgresRLSRepository()
        if connection_manager is None:
            connection_manager = RLSConnectionManager(
                cfg.db_app_url,
                use_pool=False,
                pool_role=PoolRole.INGESTION,
            )

    if permission_cache is None:
        redis_url = (cfg.redis_url or "").strip() or None
        permission_cache = CachedPermissionMirrorService(redis_url=redis_url)

    reconciler = StateReconciler(
        repository=repository,
        connection_manager=connection_manager,
        zoekt_index=zoekt_index,
        default_object_store=object_store or get_artifact_object_store(cfg),
        object_stores_by_scheme=object_stores_by_scheme,
        adapter_sidecar=adapter_sidecar,
        task_queue=task_queue,
        embedder=embedder,
        permission_cache=permission_cache,
        domains_dir=domains_dir,
        settings=cfg,
        prune_orphan_objects=prune_orphan_objects,
    )
    report = reconciler.reconcile(principal, domain_id)
    return report.to_dict()


def cmd_worker(
    *,
    poll_interval_seconds: float = 1.0,
    max_idle_backoff_seconds: float = 5.0,
    once: bool = False,
) -> int:
    """Runs the PostgreSQL 17 SKIP LOCKED background IndexingWorker."""
    from context_scout.db.session import PoolRole, RLSConnectionManager
    from context_scout.queue.indexing_worker import IndexingWorker
    from context_scout.queue.task_queue import PostgresTaskQueue
    from context_scout.storage.object_store import get_artifact_object_store

    cfg = _resolve_scout_settings()()
    conn_mgr = RLSConnectionManager(cfg.db_app_url, use_pool=True, pool_role=PoolRole.INGESTION)
    repo = PostgresRLSRepository()
    task_queue = PostgresTaskQueue(connection_manager=conn_mgr)
    object_store = get_artifact_object_store(cfg)
    worker = IndexingWorker(
        task_queue=task_queue,
        poll_interval_seconds=poll_interval_seconds,
        max_idle_backoff_seconds=max_idle_backoff_seconds,
        repository=repo,
        connection_manager=conn_mgr,
        object_store=object_store,
    )
    if once:
        worker.run_once()
        return 0
    worker.install_signal_handlers()
    worker.run()
    return 0
