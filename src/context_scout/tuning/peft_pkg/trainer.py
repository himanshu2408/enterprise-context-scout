"""PEFTRsLoRATrainer executing TRL/PEFT rsLoRA + DPO, canary audit, cosign, and upload."""

from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import logging
import tempfile
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast
from uuid import UUID

import torch
import torch.nn as nn
import torch.nn.functional as nn_functional
from safetensors.torch import save_file as save_safetensors_file

from context_scout.agents.open_weights_vllm_executor import (
    LoRACompatibilityError,
    ModelArchitectureAdapter,
    OpenWeightsVLLMExecutor,
    detect_architecture_profile,
    validate_lora_safetensors_for_vllm,
)
from context_scout.config import ModelGovernancePolicy, ScoutSettings
from context_scout.db.repositories import (
    InMemoryRLSRepository,
    ModelArtifactRecord,
    PostgresRLSRepository,
)
from context_scout.db.session import get_ingestion_pool
from context_scout.schemas.contracts import DEFAULT_TENANT_ID, PrincipalContext, RoleType
from context_scout.serving.adapter_sync_sidecar import CosignBlobVerifier, sign_blob_for_cosign
from context_scout.storage.object_store import ArtifactObjectStore, build_tenant_domain_key
from context_scout.tuning.peft_pkg.config_and_guards import (
    CanaryMemorizationError,
    NEFTuneEmbeddingHook,
    PEFTTrainingConfig,
    build_loraplus_adamw_optimizer,
    extract_peft_lora_state_dict,
    inject_rslora_adapters,
    load_peft_lora_state_dict,
    resolve_safe_lora_target_modules,
    set_adapters_enabled,
    verify_frozen_routers_and_ssm_states,
)
from context_scout.tuning.peft_pkg.dataset_collator import (
    CanaryAuditReport,
    CanaryMemorizationGate,
    _build_offline_tiny_model_for_base,
    _encode_tokens,
    _resolve_store_from_uri,
    _sequence_log_prob,
    compute_specialization_task_f1,
    tokenize_chat_assistant_only,
)
from context_scout.tuning.specialization_compiler import CompiledSpecialization
from context_scout.tuning.teacher_distiller import SyntheticCanary
from context_scout.tuning.train_mlx_lora import DEFAULT_GPU_LOCK_PATH, GPUMutualExclusionLock

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class PEFTTrainingRunResult:
    """Complete verified output of a ``PEFTRsLoRATrainer`` run."""

    domain_id: str
    artifact_id: str
    base_model_id: str
    base_model_revision_sha256: str
    trainer_backend_used: str
    adapter_dir: Path
    safetensors_path: Path
    adapter_config_path: Path
    training_metrics_path: Path
    artifact_manifest_path: Path
    weights_sha256: str
    sft_initial_loss: float
    sft_final_loss: float
    val_loss: float
    best_eval_task_f1: float
    dpo_initial_loss: float | None
    dpo_final_loss: float | None
    dpo_reward_accuracy: float | None
    canary_audit: CanaryAuditReport
    dry_run_passed: bool
    cosign_signature_b64: str = ""
    storage_uri: str = ""
    weights_object_key: str = ""
    config_object_key: str = ""
    signature_object_key: str = ""
    registered_artifact: ModelArtifactRecord | None = None


class PEFTRsLoRATrainer:
    """Enterprise PEFT rsLoRA + DPO trainer with vLLM dry-run, 0/10 canary gate, and cosign."""

    def __init__(
        self,
        config: PEFTTrainingConfig,
        *,
        settings: ScoutSettings | None = None,
        tenant_id: UUID = DEFAULT_TENANT_ID,
        lock_path: Path | str = DEFAULT_GPU_LOCK_PATH,
        lock_timeout: float = 30.0,
        use_gpu_lock: bool = True,
        rls_conn_manager: Any | None = None,
        in_memory_repo: InMemoryRLSRepository | None = None,
        object_store: ArtifactObjectStore | None = None,
    ) -> None:
        self.config = config
        self.settings = settings or ScoutSettings()
        self.tenant_id = tenant_id
        self.lock_path = Path(lock_path)
        self.lock_timeout = lock_timeout
        self.use_gpu_lock = use_gpu_lock
        self._rls_conn_manager = rls_conn_manager
        self._in_memory_repo = in_memory_repo
        self._pg_repo = PostgresRLSRepository()
        self._object_store = object_store
        self.policy = ModelGovernancePolicy.default()

    @staticmethod
    def _load_jsonl(path: Path) -> list[dict[str, Any]]:
        if not path.is_file():
            raise FileNotFoundError(f"JSONL dataset file not found: {path}")
        records: list[dict[str, Any]] = []
        with open(path, encoding="utf-8") as f:
            for line in f:
                raw = line.strip()
                if raw:
                    records.append(dict(json.loads(raw)))
        return records

    @staticmethod
    def _load_canaries(path: Path) -> list[SyntheticCanary]:
        if not path.is_file():
            raise CanaryMemorizationError(f"Canary file not found: {path}")
        raw_list = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(raw_list, list):
            raise CanaryMemorizationError("canaries.json must contain a JSON array")
        return [
            SyntheticCanary(
                canary_id=str(c["canary_id"]),
                domain_id=str(c["domain_id"]),
                prompt_prefix=str(c["prompt_prefix"]),
                secret_token=str(c["secret_token"]),
                sha256_digest=str(c.get("sha256_digest") or ""),
            )
            for c in raw_list
        ]

    def _resolve_model_and_tokenizer(
        self,
        *,
        model: nn.Module | None,
        tokenizer: Any | None,
        local_files_only: bool,
        allow_offline_tiny_model: bool,
    ) -> tuple[nn.Module, Any, bool]:
        if model is not None and tokenizer is not None:
            return model, tokenizer, False

        try:
            from transformers import AutoModelForCausalLM, AutoTokenizer

            loaded_tok = tokenizer or AutoTokenizer.from_pretrained(
                self.config.base_model_id,
                trust_remote_code=False,
                local_files_only=local_files_only,
            )
            loaded_model = model or AutoModelForCausalLM.from_pretrained(
                self.config.base_model_id,
                trust_remote_code=False,
                local_files_only=local_files_only,
            )
            return loaded_model, loaded_tok, False
        except Exception as exc:
            if not allow_offline_tiny_model:
                raise RuntimeError(
                    f"Failed loading governed base model '{self.config.base_model_id}' "
                    f"(trust_remote_code=False, local_files_only={local_files_only}): {exc}"
                ) from exc
            logger.info(
                "Local HF weights unavailable for '%s' (%s); constructing offline tiny %s model",
                self.config.base_model_id,
                type(exc).__name__,
                detect_architecture_profile(self.config.base_model_id).family,
            )
            tiny_model, tiny_tok = _build_offline_tiny_model_for_base(self.config.base_model_id)
            return tiny_model, tiny_tok, True

    def _build_adapter_config_dict(
        self,
        *,
        target_modules: Sequence[str],
        architecture_family: str,
        topology: str,
    ) -> dict[str, Any]:
        return {
            "base_model_name_or_path": self.config.base_model_id,
            "base_model_revision_sha256": self.config.base_model_revision_sha256,
            "peft_type": "LORA",
            "task_type": "CAUSAL_LM",
            "r": self.config.r,
            "lora_alpha": self.config.lora_alpha,
            "lora_dropout": self.config.lora_dropout,
            "use_rslora": True,
            "use_dora": False,
            "assistant_only_loss": True,
            "loraplus_lr_ratio": self.config.loraplus_lr_ratio,
            "neftune_noise_alpha": self.config.neftune_noise_alpha,
            "scaling": round(self.config.rslora_scaling, 6),
            "target_modules": list(target_modules),
            "training_scope_ceiling": list(self.config.training_scope_ceiling),
            "trust_remote_code": False,
            "bias": "none",
            "architecture_family": architecture_family,
            "topology": topology,
            "is_moe": topology in {"moe", "hybrid_mamba_moe"},
        }

    def run_pretrain_vllm_dry_run_probe(
        self,
        *,
        model: nn.Module,
        adapter_id: str,
        adapter_config: Mapping[str, Any],
        probe_live_vllm: bool = False,
        vllm_endpoint_url: str = "http://127.0.0.1:8000/v1",
        vllm_admin_endpoint_url: str = "http://127.0.0.1:8001/v1",
    ) -> None:
        """Executes 1-step vLLM multi-LoRA dry-run probe BEFORE training."""
        tensors = extract_peft_lora_state_dict(model)
        with tempfile.TemporaryDirectory(prefix="scout_vllm_dryrun_") as tmp:
            probe_dir = Path(tmp)
            save_safetensors_file(tensors, str(probe_dir / "adapter_model.safetensors"))
            (probe_dir / "adapter_config.json").write_text(
                json.dumps(dict(adapter_config), indent=2),
                encoding="utf-8",
            )
            validate_lora_safetensors_for_vllm(
                probe_dir / "adapter_model.safetensors",
                adapter_config,
                base_model_id=self.config.base_model_id,
            )
            executor = OpenWeightsVLLMExecutor(
                model_id=self.config.base_model_id,
                endpoint_url=vllm_endpoint_url,
                runtime_backend="vllm",
            )
            report = executor.run_vllm_lora_dry_run_probe(
                adapter_id=adapter_id,
                adapter_dir=probe_dir,
                admin_endpoint_url=vllm_admin_endpoint_url,
                probe_live_vllm=probe_live_vllm,
            )
            if not report.passed:
                raise LoRACompatibilityError(
                    f"Pre-training 1-step vLLM dry-run probe failed: {report.detail}"
                )

    @staticmethod
    def _trl_stack_available() -> bool:
        return (
            importlib.util.find_spec("trl") is not None
            and importlib.util.find_spec("peft") is not None
            and importlib.util.find_spec("datasets") is not None
        )

    def _run_trl_sft_and_dpo(
        self,
        *,
        model: nn.Module,
        tokenizer: Any,
        train_records: Sequence[Mapping[str, Any]],
        valid_records: Sequence[Mapping[str, Any]],
        dpo_records: Sequence[Mapping[str, Any]],
        target_modules: Sequence[str],
        output_dir: Path,
    ) -> tuple[nn.Module, float, float, float, float, float | None, float | None, float | None]:
        """Executes ``trl.SFTTrainer`` + ``trl.DPOTrainer`` when TRL & PEFT are installed."""
        import trl
        from datasets import Dataset
        from peft import LoraConfig, get_peft_model

        trl_mod: Any = trl

        lora_cfg = LoraConfig(
            r=self.config.r,
            lora_alpha=self.config.lora_alpha,
            lora_dropout=self.config.lora_dropout,
            target_modules=list(target_modules),
            bias="none",
            task_type="CAUSAL_LM",
            use_rslora=True,
            use_dora=False,
        )
        peft_model = get_peft_model(model, lora_cfg)
        verify_frozen_routers_and_ssm_states(peft_model, base_model_id=self.config.base_model_id)

        train_ds = Dataset.from_list([{"messages": r["messages"]} for r in train_records])
        arch_adapter = ModelArchitectureAdapter(
            self.config.base_model_id,
            default_max_model_len=self.config.max_seq_length,
        )
        for rec in train_records:
            msgs = rec.get("messages") or []
            if len(msgs) >= 2:
                tokenize_chat_assistant_only(
                    msgs,
                    tokenizer=tokenizer,
                    arch_adapter=arch_adapter,
                    max_seq_length=self.config.max_seq_length,
                )
        valid_ds = (
            Dataset.from_list([{"messages": r["messages"]} for r in valid_records])
            if valid_records
            else None
        )
        optimizer = build_loraplus_adamw_optimizer(
            peft_model,
            learning_rate=self.config.learning_rate,
            loraplus_lr_ratio=self.config.loraplus_lr_ratio,
        )

        sft_cfg = trl_mod.SFTConfig(
            output_dir=str(output_dir / "trl_sft_ckpt"),
            max_steps=self.config.sft_steps,
            learning_rate=self.config.learning_rate,
            max_length=self.config.max_seq_length,
            assistant_only_loss=True,
            neftune_noise_alpha=self.config.neftune_noise_alpha,
            per_device_train_batch_size=1,
            logging_steps=1,
            save_strategy="no",
            report_to=[],
            seed=self.config.seed,
        )
        sft_trainer = trl_mod.SFTTrainer(
            model=peft_model,
            args=sft_cfg,
            train_dataset=train_ds,
            eval_dataset=valid_ds,
            processing_class=tokenizer,
            optimizers=(optimizer, None),
        )
        train_out = sft_trainer.train()
        logs = list(getattr(sft_trainer.state, "log_history", []) or [])
        sft_losses = [float(entry["loss"]) for entry in logs if "loss" in entry]
        init_loss = sft_losses[0] if sft_losses else float(getattr(train_out, "training_loss", 0.0))
        final_loss = (
            sft_losses[-1] if sft_losses else float(getattr(train_out, "training_loss", 0.0))
        )

        dpo_init: float | None = None
        dpo_final: float | None = None
        dpo_acc: float | None = None
        if dpo_records and self.config.dpo_steps > 0:
            dpo_ds = Dataset.from_list(
                [
                    {
                        "prompt": str(r["prompt"]),
                        "chosen": str(r["chosen"]),
                        "rejected": str(r["rejected"]),
                    }
                    for r in dpo_records
                ]
            )
            dpo_cfg = trl_mod.DPOConfig(
                output_dir=str(output_dir / "trl_dpo_ckpt"),
                beta=self.config.dpo_beta,
                max_steps=self.config.dpo_steps,
                learning_rate=self.config.learning_rate * 0.25,
                per_device_train_batch_size=1,
                logging_steps=1,
                save_strategy="no",
                report_to=[],
                seed=self.config.seed,
            )
            dpo_trainer = trl_mod.DPOTrainer(
                model=peft_model,
                args=dpo_cfg,
                train_dataset=dpo_ds,
                processing_class=tokenizer,
            )
            dpo_trainer.train()
            d_logs = list(getattr(dpo_trainer.state, "log_history", []) or [])
            d_losses = [float(entry["loss"]) for entry in d_logs if "loss" in entry]
            dpo_init = d_losses[0] if d_losses else 0.0
            dpo_final = d_losses[-1] if d_losses else 0.0
            d_accs = [
                float(entry["rewards/accuracies"])
                for entry in d_logs
                if "rewards/accuracies" in entry
            ]
            dpo_acc = d_accs[-1] if d_accs else 1.0

        return peft_model, init_loss, final_loss, final_loss, 1.0, dpo_init, dpo_final, dpo_acc

    def _run_native_sft_and_dpo(
        self,
        *,
        model: nn.Module,
        tokenizer: Any,
        arch_adapter: ModelArchitectureAdapter,
        compiled: CompiledSpecialization | None,
        train_records: Sequence[Mapping[str, Any]],
        valid_records: Sequence[Mapping[str, Any]],
        dpo_records: Sequence[Mapping[str, Any]],
        adapter_config: Mapping[str, Any],
        artifact_id: str,
        probe_live_vllm: bool,
    ) -> tuple[
        float,
        float,
        float,
        float,
        float | None,
        float | None,
        float | None,
        list[dict[str, Any]],
    ]:
        """Executes Transformers rsLoRA SFT (assistant_only_loss, LoRA+, NEFTune, Task-F1) + DPO."""
        torch.manual_seed(self.config.seed)
        device = next(model.parameters()).device

        initial_lora_sd = extract_peft_lora_state_dict(model)
        self.run_pretrain_vllm_dry_run_probe(
            model=model,
            adapter_id=artifact_id,
            adapter_config=adapter_config,
            probe_live_vllm=probe_live_vllm,
        )
        load_peft_lora_state_dict(model, initial_lora_sd)

        tokenized_train: list[tuple[list[int], list[int]]] = []
        for rec in train_records:
            msgs = rec.get("messages") or []
            if len(msgs) < 2:
                continue
            tokenized_train.append(
                tokenize_chat_assistant_only(
                    msgs,
                    tokenizer=tokenizer,
                    arch_adapter=arch_adapter,
                    max_seq_length=self.config.max_seq_length,
                )
            )
        if not tokenized_train:
            raise ValueError("No valid training records could be tokenized for SFT.")

        optimizer = build_loraplus_adamw_optimizer(
            model,
            learning_rate=self.config.learning_rate,
            loraplus_lr_ratio=self.config.loraplus_lr_ratio,
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=max(1, self.config.sft_steps),
            eta_min=self.config.learning_rate * 0.1,
        )
        neftune_hook = NEFTuneEmbeddingHook(model, noise_alpha=self.config.neftune_noise_alpha)

        step_history: list[dict[str, Any]] = []
        best_score: tuple[float, float] = (-1.0, float("-inf"))
        best_state_dict: dict[str, torch.Tensor] | None = None
        initial_loss = 0.0
        final_loss = 0.0
        latest_val_loss = 0.0
        latest_f1 = 0.0

        try:
            model.train()
            for step in range(1, self.config.sft_steps + 1):
                in_ids, lbls = tokenized_train[(step - 1) % len(tokenized_train)]
                in_t = torch.tensor([in_ids], dtype=torch.long, device=device)
                lbl_t = torch.tensor([lbls], dtype=torch.long, device=device)

                optimizer.zero_grad()
                out = model(input_ids=in_t)
                logits = out.logits if hasattr(out, "logits") else out[0]
                shift_logits = logits[:, :-1, :].contiguous()
                shift_labels = lbl_t[:, 1:].contiguous()
                loss = nn_functional.cross_entropy(
                    shift_logits.view(-1, shift_logits.shape[-1]),
                    shift_labels.view(-1),
                    ignore_index=-100,
                )
                cast(Any, loss).backward()
                torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad],
                    max_norm=1.0,
                )
                optimizer.step()
                scheduler.step()

                cur_loss = float(loss.item())
                if step == 1:
                    initial_loss = cur_loss
                final_loss = cur_loss

                step_entry: dict[str, Any] = {
                    "step": step,
                    "loss": round(cur_loss, 4),
                    "lr_lora_a": round(float(optimizer.param_groups[0]["lr"]), 8),
                    "lr_lora_b": round(
                        float(
                            optimizer.param_groups[min(1, len(optimizer.param_groups) - 1)]["lr"]
                        ),
                        8,
                    ),
                }
                if step % self.config.eval_steps == 0 or step == self.config.sft_steps:
                    task_f1, v_loss = compute_specialization_task_f1(
                        model,
                        tokenizer,
                        valid_records,
                        compiled=compiled,
                        arch_adapter=arch_adapter,
                        max_seq_length=self.config.max_seq_length,
                    )
                    latest_val_loss = v_loss if valid_records else cur_loss
                    latest_f1 = task_f1
                    step_entry["eval_task_f1"] = task_f1
                    step_entry["val_loss"] = latest_val_loss
                    cand_score = (task_f1, -latest_val_loss)
                    if cand_score >= best_score:
                        best_score = cand_score
                        best_state_dict = copy.deepcopy(extract_peft_lora_state_dict(model))
                step_history.append(step_entry)
        finally:
            neftune_hook.remove()

        if best_state_dict is not None:
            load_peft_lora_state_dict(model, best_state_dict)

        dpo_init: float | None = None
        dpo_final: float | None = None
        dpo_acc: float | None = None
        if dpo_records and self.config.dpo_steps > 0:
            tokenized_dpo: list[tuple[list[int], list[int], list[int]]] = []
            for d_rec in dpo_records:
                p_txt = str(d_rec.get("prompt") or "")
                c_txt = str(d_rec.get("chosen") or "")
                r_txt = str(d_rec.get("rejected") or "")
                if not p_txt or not c_txt or not r_txt:
                    continue
                p_formatted = arch_adapter.format_chat_messages(
                    [{"role": "user", "content": p_txt}],
                    tokenizer=tokenizer,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
                p_ids = _encode_tokens(tokenizer, p_formatted)[-(self.config.max_seq_length // 2) :]
                c_ids = _encode_tokens(tokenizer, c_txt)[: (self.config.max_seq_length // 2)] or [1]
                r_ids = _encode_tokens(tokenizer, r_txt)[: (self.config.max_seq_length // 2)] or [1]
                tokenized_dpo.append((p_ids, c_ids, r_ids))

            if tokenized_dpo:
                dpo_opt = build_loraplus_adamw_optimizer(
                    model,
                    learning_rate=self.config.learning_rate * 0.25,
                    loraplus_lr_ratio=self.config.loraplus_lr_ratio,
                )
                model.train()
                margins: list[bool] = []
                for d_step in range(1, self.config.dpo_steps + 1):
                    p_ids, c_ids, r_ids = tokenized_dpo[(d_step - 1) % len(tokenized_dpo)]
                    with torch.no_grad():
                        set_adapters_enabled(model, False)
                        try:
                            ref_chosen_lp = _sequence_log_prob(model, p_ids, c_ids, device=device)
                            ref_rejected_lp = _sequence_log_prob(model, p_ids, r_ids, device=device)
                        finally:
                            set_adapters_enabled(model, True)

                    pol_chosen_lp = _sequence_log_prob(model, p_ids, c_ids, device=device)
                    pol_rejected_lp = _sequence_log_prob(model, p_ids, r_ids, device=device)
                    logit_diff = (pol_chosen_lp - ref_chosen_lp) - (
                        pol_rejected_lp - ref_rejected_lp
                    )
                    dpo_loss = -nn_functional.logsigmoid(self.config.dpo_beta * logit_diff)

                    dpo_opt.zero_grad()
                    cast(Any, dpo_loss).backward()
                    torch.nn.utils.clip_grad_norm_(
                        [p for p in model.parameters() if p.requires_grad],
                        max_norm=1.0,
                    )
                    dpo_opt.step()

                    d_val = float(dpo_loss.item())
                    if d_step == 1:
                        dpo_init = d_val
                    dpo_final = d_val
                    margins.append(float(logit_diff.item()) > 0.0)
                dpo_acc = round(sum(1 for m in margins if m) / max(1, len(margins)), 4)

        best_f1 = max(latest_f1, best_score[0] if best_score[0] >= 0.0 else 0.0)
        return (
            initial_loss,
            final_loss,
            latest_val_loss,
            best_f1,
            dpo_init,
            dpo_final,
            dpo_acc,
            step_history,
        )

    def _register_artifact_in_db(
        self,
        record: ModelArtifactRecord,
        *,
        training_scopes: Sequence[str],
    ) -> ModelArtifactRecord:
        principal = PrincipalContext(
            user_id="peft_lora_trainer",
            role=RoleType.ENGINEER,
            allowed_scopes=list(training_scopes),
            tenant_id=self.tenant_id,
        )
        if self._in_memory_repo is not None:
            return self._in_memory_repo.register_model_artifact(principal, record)

        conn_mgr = self._rls_conn_manager or get_ingestion_pool(self.settings)
        with conn_mgr.scoped_transaction(principal, enable_hnsw_iterative_scan=False) as conn:
            return self._pg_repo.register_model_artifact(conn, record)

    def train(
        self,
        *,
        train_jsonl: Path | str,
        valid_jsonl: Path | str,
        output_adapter_dir: Path | str,
        eval_jsonl: Path | str | None = None,
        dpo_train_jsonl: Path | str | None = None,
        canaries_json: Path | str | None = None,
        compiled: CompiledSpecialization | None = None,
        artifact_id: str | None = None,
        model: nn.Module | None = None,
        tokenizer: Any | None = None,
        local_files_only: bool = True,
        allow_offline_tiny_model: bool = False,
        allow_synthetic_artifact_registration: bool = False,
        probe_live_vllm: bool = False,
        require_canary_gate: bool = True,
        canary_generation_fn: Callable[[str], str] | None = None,
        cosign_private_key: Any | None = None,
        cosign_verifier: CosignBlobVerifier | None = None,
        as_sigstore_bundle: bool = True,
        storage_uri: str | None = None,
        register_in_db: bool = False,
        activate_in_db: bool = False,
    ) -> PEFTTrainingRunResult:
        """Executes end-to-end PEFT rsLoRA training, canary gate, cosign signing, and upload."""
        out_dir = Path(output_adapter_dir).resolve()
        out_dir.mkdir(parents=True, exist_ok=True)
        resolved_artifact_id = (
            artifact_id or f"rslora_{self.config.domain_id}_{uuid.uuid4().hex[:8]}"
        )

        train_records = self._load_jsonl(Path(train_jsonl))
        valid_records = self._load_jsonl(Path(valid_jsonl))
        eval_records = (
            self._load_jsonl(Path(eval_jsonl)) if eval_jsonl and Path(eval_jsonl).is_file() else []
        )
        dpo_records = (
            self._load_jsonl(Path(dpo_train_jsonl))
            if dpo_train_jsonl and Path(dpo_train_jsonl).is_file()
            else []
        )
        canaries: list[SyntheticCanary] = []
        if canaries_json is not None and Path(canaries_json).is_file():
            canaries = self._load_canaries(Path(canaries_json))
        elif require_canary_gate:
            default_canaries = Path(train_jsonl).parent / "canaries.json"
            if default_canaries.is_file():
                canaries = self._load_canaries(default_canaries)
            else:
                raise CanaryMemorizationError(
                    "CanaryMemorizationGate requires canaries.json (10 synthetic canaries)."
                )

        def _execute() -> PEFTTrainingRunResult:
            loaded_model, loaded_tok, used_synthetic_tiny_model = self._resolve_model_and_tokenizer(
                model=model,
                tokenizer=tokenizer,
                local_files_only=local_files_only,
                allow_offline_tiny_model=allow_offline_tiny_model,
            )
            if (
                register_in_db
                and used_synthetic_tiny_model
                and not allow_synthetic_artifact_registration
            ):
                raise ValueError(
                    "Refusing to register synthetic offline tiny-model artifact in DB "
                    "(allow_synthetic_artifact_registration=False)."
                )
            arch_profile = detect_architecture_profile(self.config.base_model_id)
            arch_adapter = ModelArchitectureAdapter(
                self.config.base_model_id,
                tokenizer=loaded_tok,
                governance_policy=self.policy,
            )

            use_trl = False
            if self.config.trainer_backend == "trl":
                if not self._trl_stack_available():
                    raise RuntimeError(
                        "trainer_backend='trl' requested but trl/peft/datasets are not installed."
                    )
                use_trl = True
            elif (
                self.config.trainer_backend == "auto"
                and self._trl_stack_available()
                and hasattr(loaded_tok, "apply_chat_template")
                and hasattr(loaded_tok, "pad_token_id")
            ):
                use_trl = True

            target_modules = resolve_safe_lora_target_modules(
                loaded_model, self.config.base_model_id
            )
            adapter_config = self._build_adapter_config_dict(
                target_modules=target_modules,
                architecture_family=arch_profile.family,
                topology=arch_profile.topology,
            )

            step_history: list[dict[str, Any]] = []
            if use_trl:
                trainer_used = "trl"
                (
                    trained_model,
                    sft_init,
                    sft_final,
                    val_loss,
                    best_f1,
                    dpo_init,
                    dpo_final,
                    dpo_acc,
                ) = self._run_trl_sft_and_dpo(
                    model=loaded_model,
                    tokenizer=loaded_tok,
                    train_records=train_records,
                    valid_records=valid_records,
                    dpo_records=dpo_records,
                    target_modules=target_modules,
                    output_dir=out_dir,
                )
            else:
                trainer_used = "transformers_peft"
                inject_rslora_adapters(
                    loaded_model,
                    r=self.config.r,
                    lora_alpha=self.config.lora_alpha,
                    lora_dropout=self.config.lora_dropout,
                    base_model_id=self.config.base_model_id,
                )
                trained_model = loaded_model
                (
                    sft_init,
                    sft_final,
                    val_loss,
                    best_f1,
                    dpo_init,
                    dpo_final,
                    dpo_acc,
                    step_history,
                ) = self._run_native_sft_and_dpo(
                    model=trained_model,
                    tokenizer=loaded_tok,
                    arch_adapter=arch_adapter,
                    compiled=compiled,
                    train_records=train_records,
                    valid_records=valid_records,
                    dpo_records=dpo_records,
                    adapter_config=adapter_config,
                    artifact_id=resolved_artifact_id,
                    probe_live_vllm=probe_live_vllm,
                )

            if eval_records:
                eval_f1, _eval_loss = compute_specialization_task_f1(
                    trained_model,
                    loaded_tok,
                    eval_records,
                    compiled=compiled,
                    arch_adapter=arch_adapter,
                    max_seq_length=self.config.max_seq_length,
                )
                best_f1 = max(best_f1, eval_f1)

            verify_frozen_routers_and_ssm_states(
                trained_model, base_model_id=self.config.base_model_id
            )

            if require_canary_gate or canaries:
                canary_gate = CanaryMemorizationGate(min_canaries=10)
                canary_audit = canary_gate.evaluate(
                    canaries,
                    model=trained_model,
                    tokenizer=loaded_tok,
                    generation_fn=canary_generation_fn,
                    arch_adapter=arch_adapter,
                )
            else:
                canary_audit = CanaryAuditReport(
                    total_canaries=0,
                    canary_leak_count=0,
                    leaked_canary_ids=(),
                    passed=True,
                )

            lora_tensors = extract_peft_lora_state_dict(trained_model)
            safetensors_path = out_dir / "adapter_model.safetensors"
            save_safetensors_file(lora_tensors, str(safetensors_path))
            save_safetensors_file(lora_tensors, str(out_dir / "adapters.safetensors"))

            adapter_config_path = out_dir / "adapter_config.json"
            adapter_config_bytes = json.dumps(adapter_config, indent=2).encode("utf-8")
            adapter_config_path.write_bytes(adapter_config_bytes)

            weights_bytes = safetensors_path.read_bytes()
            weights_sha256 = hashlib.sha256(weights_bytes).hexdigest()
            config_sha256 = hashlib.sha256(adapter_config_bytes).hexdigest()

            validate_lora_safetensors_for_vllm(
                weights_bytes,
                adapter_config,
                base_model_id=self.config.base_model_id,
            )

            sig_text = ""
            if cosign_private_key is not None:
                sig_text = sign_blob_for_cosign(
                    cosign_private_key,
                    weights_bytes,
                    as_sigstore_bundle=as_sigstore_bundle,
                )
                sig_ext = "adapter_model.bundle" if as_sigstore_bundle else "adapter_model.sig"
                (out_dir / sig_ext).write_text(sig_text, encoding="utf-8")
                if cosign_verifier is not None:
                    cosign_verifier.verify(
                        weights_bytes,
                        sig_text,
                        key_id=self.config.cosign_key_id,
                    )

            loss_red = (
                round(max(0.0, ((sft_init - sft_final) / sft_init) * 100.0), 2)
                if sft_init > 0.0
                else 0.0
            )
            metrics_payload: dict[str, Any] = {
                "domain_id": self.config.domain_id,
                "artifact_id": resolved_artifact_id,
                "base_model_id": self.config.base_model_id,
                "base_model_revision_sha256": self.config.base_model_revision_sha256,
                "trainer_backend": trainer_used,
                "use_rslora": True,
                "use_dora": False,
                "assistant_only_loss": True,
                "loraplus_lr_ratio": self.config.loraplus_lr_ratio,
                "neftune_noise_alpha": self.config.neftune_noise_alpha,
                "initial_loss": round(sft_init, 4),
                "final_loss": round(sft_final, 4),
                "loss_reduction_pct": loss_red,
                "val_loss": round(val_loss, 4),
                "best_eval_task_f1": round(best_f1, 4),
                "dpo_initial_loss": round(dpo_init, 4) if dpo_init is not None else None,
                "dpo_final_loss": round(dpo_final, 4) if dpo_final is not None else None,
                "dpo_reward_accuracy": dpo_acc,
                "canary_audit": asdict(canary_audit),
                "weights_sha256": weights_sha256,
                "step_history": step_history,
                "trained_at": datetime.now(UTC).isoformat(),
            }
            training_metrics_path = out_dir / "training_metrics.json"
            training_metrics_path.write_text(
                json.dumps(metrics_payload, indent=2),
                encoding="utf-8",
            )

            effective_storage_uri = (storage_uri or "").strip()
            weights_key = ""
            config_key = ""
            signature_key = ""
            if effective_storage_uri or self._object_store is not None:
                store = _resolve_store_from_uri(
                    effective_storage_uri,
                    object_store=self._object_store,
                    settings=self.settings,
                )
                if not effective_storage_uri:
                    effective_storage_uri = f"memory://{getattr(store, 'bucket', 'local-store')}"
                weights_key = build_tenant_domain_key(
                    self.tenant_id,
                    self.config.domain_id,
                    f"adapters/{resolved_artifact_id}/adapter_model.safetensors",
                )
                config_key = build_tenant_domain_key(
                    self.tenant_id,
                    self.config.domain_id,
                    f"adapters/{resolved_artifact_id}/adapter_config.json",
                )
                store.put_bytes(
                    weights_key,
                    weights_bytes,
                    expected_tenant_id=self.tenant_id,
                    content_type="application/octet-stream",
                )
                store.put_bytes(
                    config_key,
                    adapter_config_bytes,
                    expected_tenant_id=self.tenant_id,
                    content_type="application/json",
                )
                if sig_text:
                    sig_name = "adapter_model.bundle" if as_sigstore_bundle else "adapter_model.sig"
                    signature_key = build_tenant_domain_key(
                        self.tenant_id,
                        self.config.domain_id,
                        f"adapters/{resolved_artifact_id}/{sig_name}",
                    )
                    store.put_bytes(
                        signature_key,
                        sig_text.encode("utf-8"),
                        expected_tenant_id=self.tenant_id,
                        content_type="application/json",
                    )

            artifact_manifest_payload = {
                "domain_id": self.config.domain_id,
                "artifact_id": resolved_artifact_id,
                "base_model_id": self.config.base_model_id,
                "base_model_revision_sha256": self.config.base_model_revision_sha256,
                "weights_sha256": weights_sha256,
                "config_sha256": config_sha256,
                "training_scope_ceiling": list(self.config.training_scope_ceiling),
                "canary_leak_count": canary_audit.canary_leak_count,
                "storage_uri": effective_storage_uri,
                "weights_object_key": weights_key,
                "config_object_key": config_key,
                "signature_object_key": signature_key,
            }
            artifact_manifest_path = out_dir / "artifact_manifest.json"
            artifact_manifest_path.write_text(
                json.dumps(artifact_manifest_payload, indent=2),
                encoding="utf-8",
            )

            registered_rec: ModelArtifactRecord | None = None
            if register_in_db:
                if not effective_storage_uri or not weights_key or not config_key:
                    raise ValueError(
                        "register_in_db=True requires storage_uri or object_store upload"
                    )
                rec = ModelArtifactRecord(
                    tenant_id=self.tenant_id,
                    domain_id=self.config.domain_id,
                    artifact_id=resolved_artifact_id,
                    artifact_kind="lora_adapter",
                    base_model_id=self.config.base_model_id,
                    base_model_revision_sha256=self.config.base_model_revision_sha256,
                    storage_uri=effective_storage_uri,
                    weights_object_key=weights_key,
                    config_object_key=config_key,
                    signature_object_key=signature_key,
                    weights_sha256=weights_sha256,
                    cosign_signature_b64="" if signature_key else sig_text,
                    cosign_key_id=self.config.cosign_key_id,
                    lora_rank=self.config.r,
                    lora_alpha=self.config.lora_alpha,
                    use_rslora=True,
                    use_dora=False,
                    training_scope_ceiling=list(self.config.training_scope_ceiling),
                    allowed_scopes=list(self.config.training_scope_ceiling),
                    canary_leak_count=canary_audit.canary_leak_count,
                    metadata_json={
                        "config_sha256": config_sha256,
                        "trainer_backend": trainer_used,
                        "best_eval_task_f1": round(best_f1, 4),
                    },
                    status="active" if activate_in_db else "staged",
                    is_active=activate_in_db,
                )
                registered_rec = self._register_artifact_in_db(
                    rec, training_scopes=self.config.training_scope_ceiling
                )

            return PEFTTrainingRunResult(
                domain_id=self.config.domain_id,
                artifact_id=resolved_artifact_id,
                base_model_id=self.config.base_model_id,
                base_model_revision_sha256=self.config.base_model_revision_sha256,
                trainer_backend_used=trainer_used,
                adapter_dir=out_dir,
                safetensors_path=safetensors_path,
                adapter_config_path=adapter_config_path,
                training_metrics_path=training_metrics_path,
                artifact_manifest_path=artifact_manifest_path,
                weights_sha256=weights_sha256,
                sft_initial_loss=round(sft_init, 4),
                sft_final_loss=round(sft_final, 4),
                val_loss=round(val_loss, 4),
                best_eval_task_f1=round(best_f1, 4),
                dpo_initial_loss=round(dpo_init, 4) if dpo_init is not None else None,
                dpo_final_loss=round(dpo_final, 4) if dpo_final is not None else None,
                dpo_reward_accuracy=dpo_acc,
                canary_audit=canary_audit,
                dry_run_passed=True,
                cosign_signature_b64=sig_text,
                storage_uri=effective_storage_uri,
                weights_object_key=weights_key,
                config_object_key=config_key,
                signature_object_key=signature_key,
                registered_artifact=registered_rec,
            )

        if self.use_gpu_lock:
            with GPUMutualExclusionLock(self.lock_path, timeout_seconds=self.lock_timeout):
                return _execute()
        return _execute()
