"""Production PEFT rsLoRA + DPO + CachedMNRL trainer, canary gate, & base-model migration."""

from __future__ import annotations

from context_scout.tuning.peft_pkg.config_and_guards import (
    CanaryMemorizationError,
    MigrationReplayError,
    NEFTuneEmbeddingHook,
    PEFTTrainingConfig,
    RsLoRALinear,
    build_loraplus_adamw_optimizer,
    extract_peft_lora_state_dict,
    inject_rslora_adapters,
    is_frozen_router_or_ssm_path,
    iter_safe_linear_targets,
    load_peft_lora_state_dict,
    resolve_safe_lora_target_modules,
    set_adapters_enabled,
    verify_frozen_routers_and_ssm_states,
)
from context_scout.tuning.peft_pkg.dataset_collator import (
    CanaryAuditReport,
    CanaryMemorizationGate,
    _build_offline_tiny_model_for_base,
    compute_specialization_task_f1,
    tokenize_chat_assistant_only,
)
from context_scout.tuning.peft_pkg.migration_and_mnrl import (
    BaseModelMigrationDomainOutcome,
    BaseModelMigrationOrchestrator,
    BaseModelMigrationReport,
    CachedMNRLBiEncoderTrainer,
    CachedMNRLTrainingResult,
)
from context_scout.tuning.peft_pkg.trainer import PEFTRsLoRATrainer, PEFTTrainingRunResult

__all__ = [
    "BaseModelMigrationDomainOutcome",
    "BaseModelMigrationOrchestrator",
    "BaseModelMigrationReport",
    "CachedMNRLBiEncoderTrainer",
    "CachedMNRLTrainingResult",
    "CanaryAuditReport",
    "CanaryMemorizationError",
    "CanaryMemorizationGate",
    "MigrationReplayError",
    "NEFTuneEmbeddingHook",
    "PEFTRsLoRATrainer",
    "PEFTTrainingConfig",
    "PEFTTrainingRunResult",
    "RsLoRALinear",
    "_build_offline_tiny_model_for_base",
    "build_loraplus_adamw_optimizer",
    "compute_specialization_task_f1",
    "extract_peft_lora_state_dict",
    "inject_rslora_adapters",
    "is_frozen_router_or_ssm_path",
    "iter_safe_linear_targets",
    "load_peft_lora_state_dict",
    "resolve_safe_lora_target_modules",
    "set_adapters_enabled",
    "tokenize_chat_assistant_only",
    "verify_frozen_routers_and_ssm_states",
]
