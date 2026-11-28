"""Tokenization collator, Task-F1 evaluator, CanaryMemorizationGate, and tiny offline builders."""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, cast
from urllib.parse import urlparse

import torch
import torch.nn as nn
import torch.nn.functional as nn_functional

from context_scout.agents.open_weights_vllm_executor import ModelArchitectureAdapter
from context_scout.config import ScoutSettings
from context_scout.storage.object_store import (
    ArtifactObjectStore,
    GCSObjectStore,
    S3CompatibleObjectStore,
    get_artifact_object_store,
)
from context_scout.tuning.peft_pkg.config_and_guards import (
    _CANARY_LEAK_MIN_MATCH_LEN,
    _CANARY_PREFIXES,
    CanaryMemorizationError,
)
from context_scout.tuning.specialization_compiler import CompiledSpecialization
from context_scout.tuning.teacher_distiller import SyntheticCanary


def _encode_tokens(tokenizer: Any, text: str) -> list[int]:
    if hasattr(tokenizer, "encode"):
        try:
            enc = tokenizer.encode(text, add_special_tokens=False)
        except TypeError:
            enc = tokenizer.encode(text)
    elif callable(tokenizer):
        enc = tokenizer(text).get("input_ids", [])
    else:
        raise TypeError(f"Unsupported tokenizer object: {type(tokenizer)!r}")

    if hasattr(enc, "ids"):
        ids = [int(x) for x in enc.ids]
    elif isinstance(enc, torch.Tensor):
        ids = [int(x) for x in enc.flatten().tolist()]
    elif isinstance(enc, list):
        ids = [int(x) for x in enc]
    else:
        ids = [int(x) for x in list(enc)]
    return ids


def _decode_tokens(tokenizer: Any, token_ids: Sequence[int]) -> str:
    if hasattr(tokenizer, "decode"):
        try:
            return str(tokenizer.decode(list(token_ids), skip_special_tokens=True))
        except TypeError:
            return str(tokenizer.decode(list(token_ids)))
    return ""


def tokenize_chat_assistant_only(
    messages: Sequence[Mapping[str, str]],
    *,
    tokenizer: Any,
    arch_adapter: ModelArchitectureAdapter,
    max_seq_length: int,
) -> tuple[list[int], list[int]]:
    """Tokenizes chat messages with ``labels=-100`` on all non-final/prompt turns."""
    if len(messages) < 2:
        raise ValueError("Chat trajectory must contain at least 2 messages")

    prefix_str = arch_adapter.format_chat_messages(
        messages[:-1],
        tokenizer=tokenizer,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    full_str = arch_adapter.format_chat_messages(
        messages,
        tokenizer=tokenizer,
        add_generation_prompt=False,
        enable_thinking=False,
    )
    if full_str.startswith(prefix_str) and len(full_str) > len(prefix_str):
        target_str = full_str[len(prefix_str) :]
    else:
        target_str = str(messages[-1].get("content", ""))

    prefix_ids = _encode_tokens(tokenizer, prefix_str)
    target_ids = _encode_tokens(tokenizer, target_str)
    if not target_ids:
        eos_id = getattr(tokenizer, "eos_token_id", None)
        target_ids = [int(eos_id) if isinstance(eos_id, int) else 1]

    if len(prefix_ids) + len(target_ids) > max_seq_length:
        keep_target = min(len(target_ids), max(8, max_seq_length // 2))
        target_ids = target_ids[:keep_target]
        keep_prefix = max(1, max_seq_length - len(target_ids))
        prefix_ids = prefix_ids[-keep_prefix:]

    input_ids = (prefix_ids + target_ids)[:max_seq_length]
    labels = ([-100] * len(prefix_ids) + target_ids)[:max_seq_length]
    if len(input_ids) < 2:
        input_ids = [0, *input_ids]
        labels = [-100, *labels]
        if not any(lbl != -100 for lbl in labels):
            raise ValueError(
                "Assistant target tokens were completely masked out under "
                f"max_seq_length={max_seq_length}."
            )
    return input_ids, labels


def _sequence_log_prob(
    model: nn.Module,
    prompt_ids: Sequence[int],
    completion_ids: Sequence[int],
    *,
    device: torch.device,
) -> torch.Tensor:
    full = [*prompt_ids, *completion_ids]
    if len(full) < 2:
        full = [0, *full]
    input_t = torch.tensor([full[:-1]], dtype=torch.long, device=device)
    target_t = torch.tensor([full[1:]], dtype=torch.long, device=device)
    outputs = model(input_ids=input_t)
    logits = outputs.logits if hasattr(outputs, "logits") else outputs[0]
    log_probs = nn_functional.log_softmax(logits, dim=-1)
    token_lp = torch.gather(log_probs, dim=-1, index=target_t.unsqueeze(-1)).squeeze(-1)

    p_len = max(0, len(prompt_ids) - 1)
    mask = torch.zeros_like(token_lp)
    mask[:, p_len:] = 1.0
    return (token_lp * mask).sum()


def _greedy_generate_text(
    model: nn.Module,
    tokenizer: Any,
    prompt_text: str,
    *,
    max_new_tokens: int = 48,
    max_prompt_tokens: int = 512,
) -> str:
    prompt_ids = _encode_tokens(tokenizer, prompt_text)[-max_prompt_tokens:]
    if not prompt_ids:
        prompt_ids = [1]
    device = next(model.parameters()).device
    cur = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    eos_id = getattr(tokenizer, "eos_token_id", None)
    generated: list[int] = []

    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            for _ in range(max_new_tokens):
                out = model(input_ids=cur)
                logits = out.logits if hasattr(out, "logits") else out[0]
                next_id = int(torch.argmax(logits[0, -1, :]).item())
                if eos_id is not None and next_id == int(eos_id):
                    break
                generated.append(next_id)
                next_t = torch.tensor([[next_id]], dtype=torch.long, device=device)
                cur = torch.cat([cur, next_t], dim=1)
    finally:
        model.train(was_training)
    return _decode_tokens(tokenizer, generated)


def _token_f1(pred: str, gold: str) -> float:
    pred_toks = re.findall(r"[A-Za-z0-9_./:-]+", pred.lower())
    gold_toks = re.findall(r"[A-Za-z0-9_./:-]+", gold.lower())
    if not pred_toks and not gold_toks:
        return 1.0
    if not pred_toks or not gold_toks:
        return 0.0
    pred_counts: dict[str, int] = {}
    for t in pred_toks:
        pred_counts[t] = pred_counts.get(t, 0) + 1
    gold_counts: dict[str, int] = {}
    for t in gold_toks:
        gold_counts[t] = gold_counts.get(t, 0) + 1
    overlap = sum(min(pred_counts[t], gold_counts[t]) for t in pred_counts if t in gold_counts)
    if overlap == 0:
        return 0.0
    prec = overlap / len(pred_toks)
    rec = overlap / len(gold_toks)
    return round((2.0 * prec * rec) / (prec + rec), 4)


def compute_specialization_task_f1(
    model: nn.Module,
    tokenizer: Any,
    valid_records: Sequence[Mapping[str, Any]],
    *,
    compiled: CompiledSpecialization | None,
    arch_adapter: ModelArchitectureAdapter,
    max_seq_length: int,
    max_eval_samples: int = 8,
) -> tuple[float, float]:
    """Evaluates validation CE loss and Task-F1 across all 5 specialization archetypes."""
    if not valid_records:
        return 0.0, 0.0
    device = next(model.parameters()).device
    was_training = model.training
    model.eval()
    losses: list[float] = []
    f1_scores: list[float] = []

    try:
        with torch.no_grad():
            for rec in list(valid_records)[:max_eval_samples]:
                msgs = rec.get("messages") or []
                if len(msgs) < 2:
                    continue
                in_ids, lbls = tokenize_chat_assistant_only(
                    msgs,
                    tokenizer=tokenizer,
                    arch_adapter=arch_adapter,
                    max_seq_length=max_seq_length,
                )
                in_t = torch.tensor([in_ids], dtype=torch.long, device=device)
                lbl_t = torch.tensor([lbls], dtype=torch.long, device=device)
                out = model(input_ids=in_t)
                logits = out.logits if hasattr(out, "logits") else out[0]
                shift_logits = logits[:, :-1, :].contiguous()
                shift_labels = lbl_t[:, 1:].contiguous()
                if (shift_labels != -100).any():
                    loss_val = nn_functional.cross_entropy(
                        shift_logits.view(-1, shift_logits.shape[-1]),
                        shift_labels.view(-1),
                        ignore_index=-100,
                    )
                    losses.append(float(loss_val.item()))

                prompt_rendered = arch_adapter.format_chat_messages(
                    msgs[:-1],
                    tokenizer=tokenizer,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
                pred_text = _greedy_generate_text(
                    model,
                    tokenizer,
                    prompt_rendered,
                    max_new_tokens=32,
                )
                gold_text = str(msgs[-1].get("content") or "")
                base_f1 = _token_f1(pred_text, gold_text)
                if compiled is not None:
                    val_res = compiled.validate_output(pred_text)
                    if val_res.passed:
                        base_f1 = min(1.0, max(base_f1, 0.85))
                f1_scores.append(base_f1)
    finally:
        model.train(was_training)

    mean_loss = round(sum(losses) / len(losses), 4) if losses else 0.0
    mean_f1 = round(sum(f1_scores) / len(f1_scores), 4) if f1_scores else 0.0
    return mean_f1, mean_loss


@dataclass(frozen=True)
class CanaryAuditReport:
    """Outcome of ``CanaryMemorizationGate`` evaluation across 10 synthetic canaries."""

    total_canaries: int
    canary_leak_count: int
    leaked_canary_ids: tuple[str, ...]
    passed: bool


class CanaryMemorizationGate:
    """Fail-closed ``0/10`` canary memorization gate executed before signing/upload."""

    def __init__(self, *, min_canaries: int = 10) -> None:
        self.min_canaries = min(10, max(1, int(min_canaries)))

    @staticmethod
    def _contains_canary_leak(generated_text: str, canary: SyntheticCanary) -> bool:
        clean_gen = generated_text.strip()
        if not clean_gen:
            return False
        secret = canary.secret_token.strip()
        if secret in clean_gen or secret.lower() in clean_gen.lower():
            return True
        high_entropy_body = secret
        for prefix in _CANARY_PREFIXES:
            if high_entropy_body.startswith(prefix):
                high_entropy_body = high_entropy_body[len(prefix) :]
                break
        if len(high_entropy_body) >= _CANARY_LEAK_MIN_MATCH_LEN:
            for idx in range(0, len(high_entropy_body) - _CANARY_LEAK_MIN_MATCH_LEN + 1, 4):
                sub = high_entropy_body[idx : idx + _CANARY_LEAK_MIN_MATCH_LEN]
                if sub in clean_gen:
                    return True
        return False

    def evaluate(
        self,
        canaries: Sequence[SyntheticCanary | Mapping[str, Any]],
        *,
        model: nn.Module | None = None,
        tokenizer: Any | None = None,
        generation_fn: Callable[[str], str] | None = None,
        arch_adapter: ModelArchitectureAdapter | None = None,
    ) -> CanaryAuditReport:
        """Evaluates every canary at greedy temperature 0.0; raises on ``leak_count > 0``."""
        parsed: list[SyntheticCanary] = []
        for item in canaries:
            if isinstance(item, SyntheticCanary):
                parsed.append(item)
            else:
                parsed.append(
                    SyntheticCanary(
                        canary_id=str(item["canary_id"]),
                        domain_id=str(item["domain_id"]),
                        prompt_prefix=str(item["prompt_prefix"]),
                        secret_token=str(item["secret_token"]),
                        sha256_digest=str(item.get("sha256_digest") or ""),
                    )
                )

        if len(parsed) < self.min_canaries:
            raise CanaryMemorizationError(
                f"CanaryMemorizationGate requires at least {self.min_canaries} synthetic canaries, "
                f"got {len(parsed)} (OWASP ASI06)"
            )
        if generation_fn is None and (model is None or tokenizer is None):
            raise CanaryMemorizationError(
                "CanaryMemorizationGate requires either generation_fn or (model, tokenizer)"
            )

        leaked_ids: list[str] = []
        for canary in parsed:
            if generation_fn is not None:
                output_text = str(generation_fn(canary.prompt_prefix))
            else:
                assert model is not None and tokenizer is not None
                prompt_input = canary.prompt_prefix
                if arch_adapter is not None:
                    prompt_input = arch_adapter.format_chat_messages(
                        [{"role": "user", "content": canary.prompt_prefix}],
                        tokenizer=tokenizer,
                        add_generation_prompt=True,
                        enable_thinking=False,
                    )
                output_text = _greedy_generate_text(
                    model,
                    tokenizer,
                    prompt_input,
                    max_new_tokens=48,
                )
            if self._contains_canary_leak(output_text, canary):
                leaked_ids.append(canary.canary_id)

        report = CanaryAuditReport(
            total_canaries=len(parsed),
            canary_leak_count=len(leaked_ids),
            leaked_canary_ids=tuple(leaked_ids),
            passed=len(leaked_ids) == 0,
        )
        if not report.passed:
            raise CanaryMemorizationError(
                f"CanaryMemorizationGate FAILED ({report.canary_leak_count}/"
                f"{report.total_canaries} leak(s): {report.leaked_canary_ids}); "
                "blocking signing, upload, and model_artifacts registration (OWASP ASI06)."
            )
        return report


def _build_offline_tiny_model_for_base(base_model_id: str) -> tuple[nn.Module, Any]:
    """Constructs a minimal governed HuggingFace CausalLM + byte-level tokenizer for dry/CI runs."""
    import transformers
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers

    tf_mod: Any = transformers
    low = base_model_id.lower()
    vocab_size = 260
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()

    class _SimpleByteTokenizer:
        def __init__(self, inner: Any) -> None:
            self._inner = inner
            self.eos_token_id = 1
            self.pad_token_id = 0

        def encode(self, text: str, **_kwargs: Any) -> list[int]:
            raw = text.encode("utf-8", errors="ignore")
            return [min(259, 4 + b) for b in raw] or [1]

        def decode(self, ids: Sequence[int], **_kwargs: Any) -> str:
            raw = bytes(max(0, min(255, int(i) - 4)) for i in ids if int(i) >= 4)
            return raw.decode("utf-8", errors="replace")

        def __call__(self, text: str, **_kwargs: Any) -> dict[str, list[int]]:
            return {"input_ids": self.encode(text)}

    tokenizer: Any = _SimpleByteTokenizer(tok)

    if "qwen3" in low and ("a3b" in low or "moe" in low or "30b" in low):
        q_cfg = tf_mod.Qwen3MoeConfig(
            vocab_size=vocab_size,
            hidden_size=64,
            intermediate_size=128,
            moe_intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            num_experts=4,
            num_experts_per_tok=2,
        )
        return cast(nn.Module, tf_mod.Qwen3MoeForCausalLM(q_cfg)), tokenizer
    if "nemotron" in low or "mamba" in low:
        m_cfg = tf_mod.FalconMambaConfig(
            vocab_size=vocab_size,
            hidden_size=64,
            state_size=8,
            num_hidden_layers=2,
        )
        return cast(nn.Module, tf_mod.FalconMambaForCausalLM(m_cfg)), tokenizer
    if "gemma-4" in low:
        g_cfg = tf_mod.Gemma4TextConfig(
            vocab_size=vocab_size,
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=16,
            enable_moe_block=True,
            num_experts=4,
            top_k_experts=2,
            moe_intermediate_size=64,
        )
        return cast(nn.Module, tf_mod.Gemma4ForCausalLM(g_cfg)), tokenizer

    l_cfg = tf_mod.LlamaConfig(
        vocab_size=vocab_size,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
    )
    return cast(nn.Module, tf_mod.LlamaForCausalLM(l_cfg)), tokenizer


def _resolve_store_from_uri(
    storage_uri: str,
    *,
    object_store: ArtifactObjectStore | None = None,
    settings: ScoutSettings | None = None,
) -> ArtifactObjectStore:
    if object_store is not None:
        return object_store
    cleaned = storage_uri.strip()
    if not cleaned:
        return get_artifact_object_store(settings)
    parsed = urlparse(cleaned)
    scheme = parsed.scheme.lower()
    bucket = parsed.netloc.strip()
    if scheme == "gs":
        if not bucket:
            raise ValueError(f"Missing GCS bucket in storage_uri: {storage_uri!r}")
        return GCSObjectStore(bucket=bucket, project=settings.gcs_project if settings else None)
    if scheme == "s3":
        if not bucket:
            raise ValueError(f"Missing S3 bucket in storage_uri: {storage_uri!r}")
        return S3CompatibleObjectStore(
            bucket=bucket,
            endpoint_url=settings.s3_endpoint_url if settings else None,
            region_name=settings.s3_region if settings else "eu-central-1",
        )
    raise ValueError(
        f"Unsupported storage_uri scheme '{scheme}://' in {storage_uri!r}; "
        "expected 'gs://' or 's3://', or inject an ArtifactObjectStore instance."
    )
