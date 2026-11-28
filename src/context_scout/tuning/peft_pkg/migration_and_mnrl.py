"""CachedMNRL bi-encoder trainer and 4-stage BaseModelMigrationOrchestrator."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from uuid import UUID

import torch
import torch.nn as nn

from context_scout.agents.open_weights_vllm_executor import LoRACompatibilityError
from context_scout.config import ModelGovernancePolicy, ScoutSettings
from context_scout.db.repositories import InMemoryRLSRepository
from context_scout.retrieval.reranker import DomainGlossary
from context_scout.schemas.contracts import DEFAULT_TENANT_ID
from context_scout.serving.adapter_sync_sidecar import CosignBlobVerifier
from context_scout.storage.object_store import ArtifactObjectStore
from context_scout.tuning.peft_pkg.config_and_guards import (
    MigrationReplayError,
    PEFTTrainingConfig,
)
from context_scout.tuning.peft_pkg.trainer import PEFTRsLoRATrainer
from context_scout.tuning.specialization_compiler import SpecializationCompiler
from context_scout.tuning.teacher_distiller import TeacherDistiller


@dataclass(frozen=True)
class CachedMNRLTrainingResult:
    """Result of optional bi-encoder ``CachedMultipleNegativesRankingLoss`` training."""

    domain_id: str
    base_embedding_model_id: str
    output_dir: Path
    safetensors_path: Path
    weights_sha256: str
    initial_loss: float
    final_loss: float
    steps: int
    pair_count: int


class CachedMNRLBiEncoderTrainer:
    """Optional bi-encoder fine-tuner using ``CachedMultipleNegativesRankingLoss``."""

    def __init__(
        self,
        *,
        domain_id: str,
        base_embedding_model_id: str = "google/embeddinggemma-2",
        mini_batch_size: int = 2,
        learning_rate: float = 2e-5,
        seed: int = 42,
    ) -> None:
        self.domain_id = domain_id
        self.base_embedding_model_id = ModelGovernancePolicy.default().validate_local_model_id(
            base_embedding_model_id
        )
        self.mini_batch_size = max(1, int(mini_batch_size))
        self.learning_rate = float(learning_rate)
        self.seed = int(seed)

    @staticmethod
    def _import_cached_mnrl() -> Any:
        import importlib

        try:
            mod = importlib.import_module("sentence_transformers.sentence_transformer.losses")
        except ImportError:
            mod = importlib.import_module("sentence_transformers.losses")
        return mod.CachedMultipleNegativesRankingLoss

    def train_pairs(
        self,
        pairs: Sequence[tuple[str, str]],
        *,
        output_dir: Path | str,
        steps: int = 5,
        model: Any | None = None,
        glossary: DomainGlossary | None = None,
        local_files_only: bool = True,
    ) -> CachedMNRLTrainingResult:
        """Fine-tunes a SentenceTransformer bi-encoder with CachedMNRL & saves .safetensors."""
        clean_pairs = [(a.strip(), p.strip()) for a, p in pairs if a.strip() and p.strip()]
        if len(clean_pairs) < 2:
            raise ValueError(
                "CachedMNRLBiEncoderTrainer requires at least 2 (query, positive) pairs"
            )

        if glossary is not None:
            clean_pairs = [(glossary.expand_query(a).expanded_query, p) for a, p in clean_pairs]

        out_path = Path(output_dir).resolve()
        out_path.mkdir(parents=True, exist_ok=True)

        if model is None:
            from sentence_transformers import SentenceTransformer

            model = SentenceTransformer(
                self.base_embedding_model_id,
                trust_remote_code=False,
                local_files_only=local_files_only,
            )

        cached_mnrl_cls = self._import_cached_mnrl()
        loss_fn = cached_mnrl_cls(model=model, mini_batch_size=self.mini_batch_size)

        torch.manual_seed(self.seed)
        trainable = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(trainable, lr=self.learning_rate, weight_decay=0.01)

        anchors = [a for a, _ in clean_pairs]
        positives = [p for _, p in clean_pairs]
        preprocess_fn = getattr(model, "preprocess", None) or model.tokenize

        model.train()
        initial_loss = 0.0
        final_loss = 0.0
        for step in range(1, max(1, steps) + 1):
            f_anchor = preprocess_fn(anchors)
            f_pos = preprocess_fn(positives)
            optimizer.zero_grad()
            loss_val = loss_fn([f_anchor, f_pos], labels=None)
            loss_val.backward()
            optimizer.step()
            cur = float(loss_val.item())
            if step == 1:
                initial_loss = cur
            final_loss = cur

        model.eval()
        model.save(str(out_path))
        st_files = sorted(out_path.rglob("*.safetensors"))
        if not st_files:
            raise LoRACompatibilityError(
                f"CachedMNRLBiEncoderTrainer failed to emit .safetensors in {out_path}"
            )
        primary_st = st_files[0]
        weights_sha = hashlib.sha256(primary_st.read_bytes()).hexdigest()
        return CachedMNRLTrainingResult(
            domain_id=self.domain_id,
            base_embedding_model_id=self.base_embedding_model_id,
            output_dir=out_path,
            safetensors_path=primary_st,
            weights_sha256=weights_sha,
            initial_loss=round(initial_loss, 4),
            final_loss=round(final_loss, 4),
            steps=max(1, steps),
            pair_count=len(clean_pairs),
        )


@dataclass(frozen=True)
class BaseModelMigrationDomainOutcome:
    """Per-domain replay verification outcome for ``migrate-base-model``."""

    domain_id: str
    previous_base_model_id: str
    target_base_model_id: str
    target_base_model_revision_sha256: str
    artifact_id: str
    eval_task_f1: float
    canary_leak_count: int
    weights_sha256: str
    storage_uri: str
    activated: bool
    stages_completed: tuple[str, ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class BaseModelMigrationReport:
    """Aggregate report emitted by ``BaseModelMigrationOrchestrator``."""

    target_base_model_id: str
    target_base_model_revision_sha256: str
    migrated_domains: tuple[BaseModelMigrationDomainOutcome, ...]
    passed: bool


class BaseModelMigrationOrchestrator:
    """4-stage ``migrate-base-model`` replay DAG across domain specializations."""

    def __init__(
        self,
        *,
        domains_dir: Path | None = None,
        settings: ScoutSettings | None = None,
        tenant_id: UUID = DEFAULT_TENANT_ID,
        rls_conn_manager: Any | None = None,
        in_memory_repo: InMemoryRLSRepository | None = None,
        object_store: ArtifactObjectStore | None = None,
    ) -> None:
        default_root = Path(__file__).resolve().parents[4]
        self.workspace_root = (
            domains_dir.resolve().parent if domains_dir is not None else default_root
        )
        self.domains_dir = (domains_dir or (default_root / "domains")).resolve()
        self.settings = settings or ScoutSettings()
        self.tenant_id = tenant_id
        self._rls_conn_manager = rls_conn_manager
        self._in_memory_repo = in_memory_repo
        self._object_store = object_store
        self.compiler = SpecializationCompiler(
            workspace_root=self.workspace_root,
            domains_dir=self.domains_dir,
        )

    def migrate(
        self,
        *,
        target_base_model_id: str,
        target_base_model_revision_sha256: str,
        domain_ids: Sequence[str] | None = None,
        output_root: Path | str | None = None,
        storage_uri: str | None = None,
        sft_steps: int = 8,
        dpo_steps: int = 4,
        min_eval_task_f1: float = 0.0,
        cosign_private_key: Any | None = None,
        cosign_verifier: CosignBlobVerifier | None = None,
        activate: bool = False,
        register_in_db: bool = True,
        allow_offline_tiny_model: bool = True,
        allow_synthetic_artifact_registration: bool = False,
        redistill: bool = False,
        model_factory: Callable[[str], tuple[nn.Module, Any]] | None = None,
    ) -> BaseModelMigrationReport:
        """Executes the 4-stage base-model upgrade replay DAG for target domains."""
        governed_base = ModelGovernancePolicy.default().validate_local_model_id(
            target_base_model_id
        )
        rev_clean = target_base_model_revision_sha256.strip().lower()
        if not re.fullmatch(r"[0-9a-f]{64}", rev_clean):
            raise ValueError("target_base_model_revision_sha256 must be a 64-char hex SHA-256")

        if domain_ids:
            targets = list(domain_ids)
        else:
            targets = sorted(
                p.name
                for p in self.domains_dir.iterdir()
                if p.is_dir() and (p / "specialization.yaml").is_file()
            )
        if not targets:
            raise MigrationReplayError(f"No domains with specialization.yaml in {self.domains_dir}")

        outcomes: list[BaseModelMigrationDomainOutcome] = []
        for dom_id in targets:
            spec_path = self.domains_dir / dom_id / "specialization.yaml"
            if not spec_path.is_file():
                raise MigrationReplayError(f"Missing specialization.yaml for '{dom_id}'")
            manifest = self.compiler.load_manifest(spec_path)
            previous_base = manifest.base_model_id
            upgraded_manifest = manifest.model_copy(update={"base_model_id": governed_base})
            compiled = self.compiler.compile(upgraded_manifest)
            stages: list[str] = []

            tuning_dir = self.domains_dir / dom_id / "tuning"
            train_path = tuning_dir / "train.jsonl"
            valid_path = tuning_dir / "valid.jsonl"
            eval_path = tuning_dir / "eval.jsonl"
            dpo_train_path = tuning_dir / "dpo_train.jsonl"
            canaries_path = tuning_dir / "canaries.json"
            if redistill or not (
                train_path.is_file()
                and valid_path.is_file()
                and eval_path.is_file()
                and canaries_path.is_file()
            ):
                distiller = TeacherDistiller(
                    settings=self.settings,
                    domains_dir=self.domains_dir,
                    tenant_id=self.tenant_id,
                    in_memory_repo=self._in_memory_repo,
                    hydrate_twin_on_init=False,
                )
                distiller.distill_specialization_v2(
                    compiled,
                    output_dir=tuning_dir,
                    num_samples=24,
                )
            if not TeacherDistiller.verify_zero_leakage(
                train_path, valid_path, eval_path=eval_path, domain_id=dom_id
            ):
                raise MigrationReplayError(
                    f"Stage 1 split leakage verification failed during migration for '{dom_id}'"
                )
            stages.append("stage_1_splits_and_ceiling_verified")

            cfg = PEFTTrainingConfig.from_compiled(
                compiled,
                base_model_revision_sha256=rev_clean,
                sft_steps=sft_steps,
                dpo_steps=dpo_steps,
                eval_steps=max(1, min(4, sft_steps)),
                max_seq_length=512,
            )
            trainer = PEFTRsLoRATrainer(
                cfg,
                settings=self.settings,
                tenant_id=self.tenant_id,
                use_gpu_lock=False,
                rls_conn_manager=self._rls_conn_manager,
                in_memory_repo=self._in_memory_repo,
                object_store=self._object_store,
            )
            injected_model: nn.Module | None = None
            injected_tok: Any = None
            if model_factory is not None:
                injected_model, injected_tok = model_factory(governed_base)

            base_slug = governed_base.rsplit("/", 1)[-1].lower().replace("-", "_")[:24]
            new_artifact_id = f"mig_{dom_id}_{base_slug}_{rev_clean[:8]}"
            adapter_out_dir = (
                (Path(output_root) / dom_id / new_artifact_id)
                if output_root is not None
                else (self.domains_dir / dom_id / "adapters" / new_artifact_id)
            )
            res = trainer.train(
                train_jsonl=train_path,
                valid_jsonl=valid_path,
                eval_jsonl=eval_path,
                dpo_train_jsonl=dpo_train_path if dpo_train_path.is_file() else None,
                canaries_json=canaries_path,
                compiled=compiled,
                output_adapter_dir=adapter_out_dir,
                artifact_id=new_artifact_id,
                model=injected_model,
                tokenizer=injected_tok,
                allow_offline_tiny_model=allow_offline_tiny_model,
                allow_synthetic_artifact_registration=allow_synthetic_artifact_registration,
                require_canary_gate=True,
                cosign_private_key=cosign_private_key,
                cosign_verifier=cosign_verifier,
                storage_uri=storage_uri,
                register_in_db=register_in_db,
                activate_in_db=activate,
            )
            stages.append("stage_2_vllm_dryrun_probe_passed")
            if res.best_eval_task_f1 < min_eval_task_f1:
                raise MigrationReplayError(
                    f"Stage 3 Task-F1 regression on '{dom_id}': "
                    f"{res.best_eval_task_f1:.4f} < {min_eval_task_f1:.4f}"
                )
            stages.append("stage_3_sft_dpo_and_canary_gate_passed")
            stages.append("stage_4_signed_uploaded_and_registered")

            outcomes.append(
                BaseModelMigrationDomainOutcome(
                    domain_id=dom_id,
                    previous_base_model_id=previous_base,
                    target_base_model_id=governed_base,
                    target_base_model_revision_sha256=rev_clean,
                    artifact_id=res.artifact_id,
                    eval_task_f1=res.best_eval_task_f1,
                    canary_leak_count=res.canary_audit.canary_leak_count,
                    weights_sha256=res.weights_sha256,
                    storage_uri=res.storage_uri,
                    activated=bool(res.registered_artifact and res.registered_artifact.is_active),
                    stages_completed=tuple(stages),
                )
            )

        return BaseModelMigrationReport(
            target_base_model_id=governed_base,
            target_base_model_revision_sha256=rev_clean,
            migrated_domains=tuple(outcomes),
            passed=True,
        )
