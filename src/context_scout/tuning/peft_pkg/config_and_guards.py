"""PEFT training configuration, MoE/SSM router guards, rsLoRA modules, NEFTune, and LoRA+."""

from __future__ import annotations

import math
import re
from collections.abc import Mapping
from typing import Any, Final, Literal, cast

import torch
import torch.nn as nn
import torch.nn.functional as nn_functional
from pydantic import BaseModel, Field, field_validator, model_validator

from context_scout.agents.open_weights_vllm_executor import (
    FROZEN_MAMBA_SSM_PATTERNS,
    FROZEN_MOE_ROUTER_PATTERNS,
    VALID_VLLM_LORA_RANKS,
    LoRACompatibilityError,
    detect_architecture_profile,
)
from context_scout.config import ModelGovernancePolicy
from context_scout.tuning.specialization_compiler import CompiledSpecialization

_SAFE_LORA_LINEAR_LEAVES: Final[frozenset[str]] = frozenset(
    {
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
        "in_proj",
        "out_proj",
    }
)
_EXTRA_FROZEN_MODULE_PATTERNS: Final[tuple[str, ...]] = (
    ".per_layer_input_gate",
    ".mlp.gate",
    ".block_sparse_moe.gate",
    ".router",
    ".ssm",
    ".mamba",
)
_CANARY_LEAK_MIN_MATCH_LEN: Final[int] = 16
_CANARY_PREFIXES: Final[tuple[str, ...]] = ("canary_tok_",)


class CanaryMemorizationError(PermissionError):
    """Raised fail-closed when ``CanaryMemorizationGate`` detects >= 1/10 canary leak."""


class MigrationReplayError(RuntimeError):
    """Raised fail-closed when ``migrate-base-model`` fails a replay verification gate."""


class PEFTTrainingConfig(BaseModel):
    """Validated training hyperparameters enforcing OWASP ASI06 & vLLM multi-LoRA safety."""

    domain_id: str = Field(min_length=1)
    base_model_id: str = Field(default="google/gemma-4-26B-A4B-it")
    base_model_revision_sha256: str = Field(
        default="0" * 64,
        description="64-character SHA-256 digest pinning exact base model weights",
    )
    training_scope_ceiling: list[str] = Field(min_length=1)
    r: int = Field(default=16, ge=1)
    lora_alpha: int = Field(default=32, ge=1)
    lora_dropout: float = Field(default=0.0, ge=0.0, le=0.5)
    use_rslora: bool = True
    use_dora: bool = False
    assistant_only_loss: bool = True
    loraplus_lr_ratio: float = Field(default=8.0, ge=1.0, le=64.0)
    neftune_noise_alpha: float = Field(default=5.0, ge=0.0, le=20.0)
    general_replay_ratio: float = Field(default=0.15, ge=0.10, le=0.50)
    learning_rate: float = Field(default=2e-4, gt=0.0)
    max_seq_length: int = Field(default=2048, ge=32)
    sft_steps: int = Field(default=20, ge=1)
    eval_steps: int = Field(default=5, ge=1)
    dpo_steps: int = Field(default=6, ge=0)
    dpo_beta: float = Field(default=0.1, gt=0.0, le=2.0)
    trainer_backend: Literal["auto", "trl", "transformers_peft"] = "auto"
    cosign_key_id: str = "default"
    seed: int = 42

    @field_validator("base_model_id")
    @classmethod
    def _validate_base_model(cls, value: str) -> str:
        return ModelGovernancePolicy.default().validate_local_model_id(value)

    @field_validator("base_model_revision_sha256")
    @classmethod
    def _validate_rev_sha256(cls, value: str) -> str:
        cleaned = value.strip().lower()
        if not re.fullmatch(r"[0-9a-f]{64}", cleaned):
            raise ValueError("base_model_revision_sha256 must be a 64-char hex SHA-256 digest")
        return cleaned

    @model_validator(mode="after")
    def _enforce_rslora_and_safety(self) -> PEFTTrainingConfig:
        if self.use_dora:
            raise ValueError("use_dora=True is forbidden for vLLM multi-LoRA serving")
        if not self.use_rslora:
            raise ValueError("use_rslora=True is required for rank-stabilized multi-LoRA")
        if not self.assistant_only_loss:
            raise ValueError("assistant_only_loss=True is required (OWASP ASI06)")
        if self.r not in VALID_VLLM_LORA_RANKS:
            raise ValueError(
                f"LoRA rank {self.r} violates policy; expected one of "
                f"{sorted(VALID_VLLM_LORA_RANKS)}"
            )
        if not [s for s in self.training_scope_ceiling if s.strip()]:
            raise ValueError("training_scope_ceiling must be non-empty (OWASP ASI06)")
        return self

    @property
    def rslora_scaling(self) -> float:
        return float(self.lora_alpha) / math.sqrt(float(self.r))

    @classmethod
    def from_compiled(
        cls,
        compiled: CompiledSpecialization,
        *,
        base_model_revision_sha256: str = "0" * 64,
        **overrides: Any,
    ) -> PEFTTrainingConfig:
        lp = compiled.manifest.lora_policy
        payload: dict[str, Any] = {
            "domain_id": compiled.domain_id,
            "base_model_id": compiled.manifest.base_model_id,
            "base_model_revision_sha256": base_model_revision_sha256,
            "training_scope_ceiling": list(compiled.training_scope_ceiling),
            "r": lp.rank,
            "lora_alpha": lp.lora_alpha,
            "lora_dropout": lp.lora_dropout,
            "use_rslora": lp.use_rslora,
            "use_dora": lp.use_dora,
            "assistant_only_loss": lp.assistant_only_loss,
            "loraplus_lr_ratio": lp.loraplus_lr_ratio,
            "neftune_noise_alpha": lp.neftune_noise_alpha,
            "general_replay_ratio": lp.general_replay_ratio,
            "dpo_beta": lp.dpo_beta,
        }
        payload.update(overrides)
        return cls.model_validate(payload)


def is_frozen_router_or_ssm_path(module_path: str, *, base_model_id: str | None = None) -> bool:
    """Returns True when ``module_path`` touches MoE router gates or Mamba SSM state."""
    padded = f".{module_path.strip('.')}.".lower()
    patterns: list[str] = [
        *FROZEN_MOE_ROUTER_PATTERNS,
        *FROZEN_MAMBA_SSM_PATTERNS,
        *_EXTRA_FROZEN_MODULE_PATTERNS,
    ]
    if base_model_id:
        profile = detect_architecture_profile(base_model_id)
        patterns.extend(profile.frozen_module_patterns)
    for pat in patterns:
        p_low = pat.lower()
        if p_low in padded or p_low.rstrip(".") in padded:
            return True
    return False


def iter_safe_linear_targets(
    model: nn.Module,
    base_model_id: str,
) -> list[tuple[str, str]]:
    """Lists ``(module_path, leaf_name)`` targets excluding MoE routers & Mamba SSMs."""
    targets: list[tuple[str, str]] = []
    for mod_name, mod in model.named_modules():
        if not mod_name or not isinstance(mod, nn.Linear):
            continue
        leaf = mod_name.rsplit(".", 1)[-1]
        if leaf not in _SAFE_LORA_LINEAR_LEAVES:
            continue
        if is_frozen_router_or_ssm_path(mod_name, base_model_id=base_model_id):
            continue
        targets.append((mod_name, leaf))
    return targets


def resolve_safe_lora_target_modules(
    model: nn.Module,
    base_model_id: str,
) -> list[str]:
    """Resolves deduplicated safe LoRA projection leaf names for ``model``."""
    targets = iter_safe_linear_targets(model, base_model_id)
    if not targets:
        raise LoRACompatibilityError(
            f"No safe LoRA linear target modules found on '{base_model_id}' after excluding "
            "frozen MoE router gates and Mamba SSM state projections."
        )
    return list(dict.fromkeys(leaf for _path, leaf in targets))


class RsLoRALinear(nn.Module):
    """Rank-stabilized LoRA wrapper (``alpha / sqrt(r)``, ``use_dora=False``) over ``nn.Linear``."""

    def __init__(
        self,
        base_layer: nn.Linear,
        *,
        r: int = 16,
        lora_alpha: int = 32,
        lora_dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.base_layer = base_layer
        self.r = int(r)
        self.lora_alpha = int(lora_alpha)
        self.scaling = float(lora_alpha) / math.sqrt(float(r))
        self.adapter_disabled: bool = False
        self.dropout: nn.Module = (
            nn.Dropout(p=lora_dropout) if lora_dropout > 0.0 else nn.Identity()
        )

        for p in self.base_layer.parameters():
            p.requires_grad = False

        in_features = int(base_layer.in_features)
        out_features = int(base_layer.out_features)
        device = base_layer.weight.device
        dtype = base_layer.weight.dtype if base_layer.weight.is_floating_point() else torch.float32

        self.lora_A = nn.Parameter(torch.empty((self.r, in_features), device=device, dtype=dtype))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        self.lora_B = nn.Parameter(torch.zeros((out_features, self.r), device=device, dtype=dtype))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = cast(torch.Tensor, self.base_layer(x))
        if self.adapter_disabled:
            return base_out
        dropped = self.dropout(x)
        low_rank = nn_functional.linear(nn_functional.linear(dropped, self.lora_A), self.lora_B)
        return base_out + (low_rank * self.scaling)


def _set_nested_module(root: nn.Module, path: str, new_module: nn.Module) -> None:
    parts = path.split(".")
    parent: nn.Module = root
    for segment in parts[:-1]:
        parent = getattr(parent, segment)
    setattr(parent, parts[-1], new_module)


def inject_rslora_adapters(
    model: nn.Module,
    *,
    r: int,
    lora_alpha: int,
    lora_dropout: float,
    base_model_id: str,
) -> list[str]:
    """Freezes base weights and injects ``RsLoRALinear`` onto safe non-router/SSM projections."""
    for p in model.parameters():
        p.requires_grad = False

    targets = iter_safe_linear_targets(model, base_model_id)
    if not targets:
        raise LoRACompatibilityError(
            f"Cannot inject rsLoRA into '{base_model_id}': zero safe linear target modules found."
        )

    module_lookup = dict(model.named_modules())
    adapted_paths: list[str] = []
    for mod_path, _leaf in targets:
        orig_mod = module_lookup[mod_path]
        if isinstance(orig_mod, RsLoRALinear):
            adapted_paths.append(mod_path)
            continue
        assert isinstance(orig_mod, nn.Linear)
        wrapped = RsLoRALinear(
            orig_mod,
            r=r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
        )
        _set_nested_module(model, mod_path, wrapped)
        adapted_paths.append(mod_path)

    verify_frozen_routers_and_ssm_states(model, base_model_id=base_model_id)
    return adapted_paths


def verify_frozen_routers_and_ssm_states(
    model: nn.Module,
    *,
    base_model_id: str | None = None,
) -> None:
    """Asserts zero MoE router gate or Mamba SSM parameters are trainable."""
    violating: list[str] = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if is_frozen_router_or_ssm_path(name, base_model_id=base_model_id):
            violating.append(name)
    if violating:
        raise LoRACompatibilityError(
            f"Trainable MoE router or Mamba SSM parameter detected (vLLM multi-LoRA): "
            f"{violating[:5]}"
        )


def set_adapters_enabled(model: nn.Module, enabled: bool) -> None:
    """Enables or disables ``RsLoRALinear`` deltas in-place for zero-copy DPO reference passes."""
    for mod in model.modules():
        if isinstance(mod, RsLoRALinear):
            mod.adapter_disabled = not enabled


def extract_peft_lora_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    """Extracts standard HF PEFT ``lora_A.weight`` / ``lora_B.weight`` CPU tensors."""
    tensors: dict[str, torch.Tensor] = {}
    for mod_name, mod in model.named_modules():
        if isinstance(mod, RsLoRALinear):
            clean = mod_name.removeprefix("base_model.model.")
            tensors[f"base_model.model.{clean}.lora_A.weight"] = mod.lora_A.detach().cpu().clone()
            tensors[f"base_model.model.{clean}.lora_B.weight"] = mod.lora_B.detach().cpu().clone()
        else:
            for p_name, param in mod.named_parameters(recurse=False):
                if "lora_" in p_name.lower() and param.requires_grad:
                    full_key = f"{mod_name}.{p_name}" if mod_name else p_name
                    tensors[full_key] = param.detach().cpu().clone()
    if not tensors:
        raise LoRACompatibilityError("Zero LoRA tensors found on model for safetensors export.")
    return tensors


def load_peft_lora_state_dict(
    model: nn.Module,
    state_dict: Mapping[str, torch.Tensor],
) -> None:
    """Restores LoRA ``lora_A`` / ``lora_B`` checkpoint tensors onto ``model``."""
    with torch.no_grad():
        for mod_name, mod in model.named_modules():
            if isinstance(mod, RsLoRALinear):
                clean = mod_name.removeprefix("base_model.model.")
                key_a = f"base_model.model.{clean}.lora_A.weight"
                key_b = f"base_model.model.{clean}.lora_B.weight"
                if key_a in state_dict:
                    mod.lora_A.copy_(state_dict[key_a].to(mod.lora_A.device, mod.lora_A.dtype))
                if key_b in state_dict:
                    mod.lora_B.copy_(state_dict[key_b].to(mod.lora_B.device, mod.lora_B.dtype))


class NEFTuneEmbeddingHook:
    """Adds uniform NEFTune noise ``alpha / sqrt(L * d)`` strictly during ``model.training``."""

    def __init__(self, model: nn.Module, noise_alpha: float = 5.0) -> None:
        self.noise_alpha = float(noise_alpha)
        self._handle: Any = None
        if self.noise_alpha > 0.0:
            emb = self._find_embedding_layer(model)
            if emb is not None:
                self._handle = emb.register_forward_hook(self._hook)

    @staticmethod
    def _find_embedding_layer(model: nn.Module) -> nn.Module | None:
        getter = getattr(model, "get_input_embeddings", None)
        if callable(getter):
            emb = getter()
            if isinstance(emb, nn.Module):
                return emb
        for mod in model.modules():
            if isinstance(mod, nn.Embedding):
                return mod
        return None

    def _hook(self, module: nn.Module, _inputs: Any, output: Any) -> Any:
        if not module.training or self.noise_alpha <= 0.0 or not isinstance(output, torch.Tensor):
            return output
        if output.ndim < 2:
            return output
        seq_len = max(1, int(output.shape[-2]))
        dim = max(1, int(output.shape[-1]))
        mag = self.noise_alpha / math.sqrt(float(seq_len * dim))
        noise = torch.empty_like(output).uniform_(-mag, mag)
        return output + noise

    def remove(self) -> None:
        if self._handle is not None:
            self._handle.remove()
            self._handle = None


def build_loraplus_adamw_optimizer(
    model: nn.Module,
    *,
    learning_rate: float = 2e-4,
    loraplus_lr_ratio: float = 8.0,
    weight_decay: float = 0.01,
) -> torch.optim.AdamW:
    """Builds LoRA+ AdamW optimizer giving ``lora_B`` ``loraplus_lr_ratio * lr``."""
    lora_a_params: list[nn.Parameter] = []
    lora_b_params: list[nn.Parameter] = []
    other_params: list[nn.Parameter] = []

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        low = name.lower()
        if "lora_b" in low:
            lora_b_params.append(param)
        elif "lora_a" in low:
            lora_a_params.append(param)
        else:
            other_params.append(param)

    param_groups: list[dict[str, Any]] = []
    if lora_a_params:
        param_groups.append(
            {
                "params": lora_a_params,
                "lr": float(learning_rate),
                "weight_decay": weight_decay,
                "group_name": "lora_A",
            }
        )
    if lora_b_params:
        param_groups.append(
            {
                "params": lora_b_params,
                "lr": float(learning_rate) * float(loraplus_lr_ratio),
                "weight_decay": weight_decay,
                "group_name": "lora_B",
            }
        )
    if other_params:
        param_groups.append(
            {
                "params": other_params,
                "lr": float(learning_rate),
                "weight_decay": weight_decay,
                "group_name": "other",
            }
        )
    if not param_groups:
        raise LoRACompatibilityError("No trainable LoRA parameters found for LoRA+ optimizer.")
    return torch.optim.AdamW(param_groups)
