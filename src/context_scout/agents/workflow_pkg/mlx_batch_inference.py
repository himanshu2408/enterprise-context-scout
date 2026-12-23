"""Single-process MLX batch completion engine and capture/replay hooks."""

from __future__ import annotations

import gc
import hashlib
import importlib
import logging
import time
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any, Literal

from context_scout.agents.mlx_process_cache import is_compact_helper_mlx_model
from context_scout.agents.workflow_pkg.mlx_streaming_cache import (
    _encode_tokens,
    get_kv_prefix_store,
    stream_mlx_with_cache,
)
from context_scout.agents.workflow_pkg.mlx_synthesis_telemetry import (
    get_mlx_synthesis_telemetry,
    record_mlx_synthesis_telemetry,
)
from context_scout.agents.workflow_pkg.models_and_parsing import (
    _STREAM_CONTEXT,
    FAST_MLX_MODEL_ID,
    _strip_gemma4_thought_blocks,
    resolve_mlx_model_for_speed_tier,
    split_static_prefix_before_untrusted,
)

logger = logging.getLogger(__name__)

_LORA_BENCH_PREFIXES: tuple[str, ...] = (
    "You are a local code scout. Return only a JSON array of "
    "CodeSlicePointer objects.\nUser task: ",
    "You are a domain research specialist. Return only a verified research brief JSON.\nTask: ",
)


class _SynthesisPromptCaptured(BaseException):
    """Control-flow signal carrying a captured 1-shot synthesis prompt before GPU lock."""

    def __init__(
        self,
        *,
        prompt: str,
        prompt_sha256: str,
        domain_id: str | None,
        max_tokens: int,
    ) -> None:
        self.prompt = prompt
        self.prompt_sha256 = prompt_sha256
        self.domain_id = domain_id
        self.max_tokens = max_tokens
        super().__init__("Synthesis prompt captured for batch execution")


@dataclass
class BatchHookState:
    """Context state controlling capture vs replay in LocalGemmaClient._call_in_process_mlx."""

    mode: Literal["capture", "replay"]
    expected_prompt_sha256: str = ""
    precomputed_text: str = ""
    precomputed_telemetry: dict[str, Any] | None = None
    consumed: bool = False


_BATCH_HOOK_CTX: ContextVar[BatchHookState | None] = ContextVar(
    "context_scout_mlx_batch_hook", default=None
)


@contextmanager
def batch_hook_context(state: BatchHookState) -> Iterator[BatchHookState]:
    """Installs a BatchHookState for the current execution context and resets cleanly."""
    token = _BATCH_HOOK_CTX.set(state)
    try:
        yield state
    finally:
        _BATCH_HOOK_CTX.reset(token)


@dataclass(frozen=True)
class BatchSynthesisItem:
    """Cleaned completion text and amortized per-item telemetry from batch_generate."""

    text: str
    telemetry: dict[str, Any]


def resolve_in_process_mlx_target(
    client: Any,
    domain_id: str | None = None,
    *,
    principal: Any = None,
    use_helper_model: bool = False,
    model_id_override: str | None = None,
) -> tuple[str, str | None, bool, str]:
    """Resolves (mlx_model_id, adapter_path, uses_lora, cache_key) for in-process MLX."""
    adapter_path: str | None = None
    uses_lora = False
    if model_id_override and model_id_override.strip():
        mlx_model_id = model_id_override.strip()
    elif use_helper_model:
        mlx_model_id = FAST_MLX_MODEL_ID
    else:
        _base_model, adapter_path, uses_lora, _route = client._resolve_domain_adapter(
            domain_id, principal=principal, runtime_backend="mlx_lm"
        )
        cand = (_base_model or client.model_id or "").strip()
        stream_ctx = _STREAM_CONTEXT.get()
        if stream_ctx is not None:
            mlx_model_id = resolve_mlx_model_for_speed_tier(
                cand, stream_ctx.speed_tier, adapter_path=adapter_path
            )
        elif cand.startswith("mlx-community/"):
            mlx_model_id = cand
        elif cand in ("Qwen/Qwen3.8-27B", "Qwen/Qwen3.8-27B-FP8"):
            mlx_model_id = "mlx-community/Qwen3.8-27B-4bit"
        elif cand == "google/gemma-4-E4B-it":
            mlx_model_id = "mlx-community/gemma-4-e4b-it-4bit"
        elif str(client.model_id or "").startswith("mlx-community/"):
            mlx_model_id = str(client.model_id)
        else:
            mlx_model_id = resolve_mlx_model_for_speed_tier(
                cand, "accurate", adapter_path=adapter_path
            )
    cache_key = f"{mlx_model_id}:{domain_id or 'base'}:{adapter_path or 'base_only'}"
    return mlx_model_id, adapter_path, uses_lora, cache_key


def format_mlx_chat_prompt(
    tokenizer: Any,
    prompt: str,
    mlx_model_id: str,
    *,
    uses_lora: bool = False,
    adapter_path: str | None = None,
) -> str:
    """Applies the model chat template with non-thinking defaults and TypeError fallback."""
    user_text = prompt
    if uses_lora and adapter_path:
        for bench_prefix in _LORA_BENCH_PREFIXES:
            if user_text.startswith(bench_prefix):
                user_text = user_text[len(bench_prefix) :]
                break
    template_kwargs: dict[str, Any] = {
        "tokenize": False,
        "add_generation_prompt": True,
        "enable_thinking": False,
    }
    if "gpt-oss" in mlx_model_id.lower():
        template_kwargs["reasoning_effort"] = "low"
    try:
        return str(
            tokenizer.apply_chat_template(
                [{"role": "user", "content": user_text}],
                **template_kwargs,
            )
        )
    except TypeError as exc:
        logger.debug(
            "Tokenizer chat template fallback without optional kwargs (%s)",
            type(exc).__name__,
        )
        return str(
            tokenizer.apply_chat_template(
                [{"role": "user", "content": user_text}],
                tokenize=False,
                add_generation_prompt=True,
            )
        )


def _resolve_greedy_sampler() -> Any:
    try:
        from mlx_lm.sample_utils import make_sampler

        return make_sampler(temp=0.0)
    except Exception as exc:
        logger.debug("mlx_lm.sample_utils unavailable (%s)", type(exc).__name__)
        return None


def _resolve_batch_generate_fn(mlx_lm_mod: Any) -> Any:
    fn = getattr(mlx_lm_mod, "batch_generate", None)
    if fn is not None:
        return fn
    return importlib.import_module("mlx_lm.generate").batch_generate


def _checkout_shared_static_prefix_caches(
    *,
    model: Any,
    tokenizer: Any,
    formatted_prompts: Sequence[str],
    full_toks_list: list[list[int]],
    max_kv_size: int | None,
) -> tuple[list[list[int]], list[list[Any]] | None]:
    if not formatted_prompts or not all(full_toks_list):
        return full_toks_list, None
    static_prefixes = [split_static_prefix_before_untrusted(fp) for fp in formatted_prompts]
    if any(not sp for sp in static_prefixes):
        return full_toks_list, None
    st_toks_0 = _encode_tokens(tokenizer, static_prefixes[0] or "")
    if len(st_toks_0) < 2:
        return full_toks_list, None
    if any(len(ft) <= len(st_toks_0) or ft[: len(st_toks_0)] != st_toks_0 for ft in full_toks_list):
        return full_toks_list, None
    store = get_kv_prefix_store()
    store.ensure_global_static_prefix(model, st_toks_0, max_kv_size)
    caches: list[list[Any]] = []
    rems: list[list[int]] = []
    for ft in full_toks_list:
        pc, rem, hit = store.checkout(model, ft, st_toks_0, None, max_kv_size)
        if hit != "global_prefix_hit" or pc is None or not rem:
            return full_toks_list, None
        caches.append(pc)
        rems.append(rem)
    return rems, caches


def _reclaim_mlx_batch_headroom(*, evict_tenant_caches: bool) -> None:
    if evict_tenant_caches:
        try:
            store = get_kv_prefix_store()
            with store._lock:
                store._tenant_caches.clear()
        except (ImportError, AttributeError) as exc:
            logger.debug("KV tenant cache eviction skipped (%s)", type(exc).__name__)
    gc.collect()
    try:
        import mlx.core as mx

        if hasattr(mx, "clear_cache"):
            mx.clear_cache()
    except (ImportError, AttributeError, RuntimeError) as exc:
        logger.debug("MLX cache clear skipped (%s)", type(exc).__name__)


def _query_peak_metal_mb(stats: Any) -> float:
    peak_gb = float(getattr(stats, "peak_memory", 0.0) or 0.0)
    if peak_gb > 0.0:
        return round(peak_gb * 1024.0, 2)
    try:
        import mlx.core as mx

        if hasattr(mx, "get_peak_memory"):
            return round(float(mx.get_peak_memory()) / (1024.0 * 1024.0), 2)
    except (ImportError, AttributeError, RuntimeError) as exc:
        logger.debug("Peak Metal memory query unavailable (%s)", type(exc).__name__)
    return 0.0


def _uses_gated_delta_linear_attn(model: Any) -> bool:
    """Returns True when model uses GatedDeltaNet linear-attention layers.

    mlx_lm's _gated_delta_kernel_impl disables the 8x SIMD-packed Metal kernel whenever
    ArraysCache emits a non-None padding/length mask in batch_generate, degrading prefill/decode
    by ~10x. Running unmasked B=1 stream_generate preserves _gated_delta_kernel_packed + KV prefix.
    """
    layers = getattr(model, "layers", None) or getattr(
        getattr(model, "language_model", None), "layers", None
    )
    if not isinstance(layers, Sequence):
        return False
    return any(
        bool(getattr(ly, "is_linear", False))
        or hasattr(ly, "linear_attn")
        or type(ly).__name__ == "GatedDeltaNet"
        for ly in layers
    )


def run_mlx_batch_completions(
    client: Any,
    prompts: Sequence[str],
    *,
    domain_id: str | None = None,
    principal: Any = None,
    max_tokens: int = 4096,
    prefill_batch_size: int = 2,
    completion_batch_size: int = 6,
) -> list[BatchSynthesisItem]:
    """Executes single-process MLX batch completion under GPUMutualExclusionLock."""
    n = len(prompts)
    if n == 0:
        return []

    import mlx_lm

    from context_scout.tuning.train_mlx_lora import GPUMutualExclusionLock

    batch_generate_fn = _resolve_batch_generate_fn(mlx_lm)
    mlx_model_id, adapter_path, uses_lora, cache_key = resolve_in_process_mlx_target(
        client, domain_id=domain_id, principal=principal
    )
    lock_timeout_s = max(float(getattr(client, "timeout_seconds", 120.0)), 60.0)
    sampler = _resolve_greedy_sampler()

    with GPUMutualExclusionLock(timeout_seconds=lock_timeout_s, poll_interval=0.01):
        model, tokenizer = client._get_or_load_mlx_model(
            mlx_model_id=mlx_model_id,
            cache_key=cache_key,
            adapter_path=adapter_path,
            loader_fn=mlx_lm.load,
            use_helper_slot=is_compact_helper_mlx_model(mlx_model_id),
        )
        formatted_prompts = [
            format_mlx_chat_prompt(
                tokenizer, p, mlx_model_id, uses_lora=uses_lora, adapter_path=adapter_path
            )
            for p in prompts
        ]
        if _uses_gated_delta_linear_attn(model) and hasattr(mlx_lm, "stream_generate"):
            max_kv = int(getattr(client, "max_kv_size", 32768) or 32768)
            seq_texts: list[str] = []
            seq_telems: list[dict[str, Any]] = []
            t_seq_start = time.perf_counter()
            for idx, fp in enumerate(formatted_prompts):
                prev_t = get_mlx_synthesis_telemetry()
                prev_ms = float(prev_t.get("synthesis_total_ms", 0.0) or 0.0)
                prev_out = int(prev_t.get("output_tokens", 0) or 0)
                txt = stream_mlx_with_cache(
                    model=model,
                    tokenizer=tokenizer,
                    formatted_prompt=fp,
                    mlx_model_id=mlx_model_id,
                    adapter_path=adapter_path,
                    domain_id=domain_id,
                    principal=principal,
                    max_tokens=max_tokens,
                    max_kv_size=max_kv,
                    stream_generate_fn=mlx_lm.stream_generate,
                    sampler=sampler,
                )
                cur_t = get_mlx_synthesis_telemetry()
                call_ms = round(
                    max(0.0, float(cur_t.get("synthesis_total_ms", 0.0) or 0.0) - prev_ms), 3
                )
                call_out = max(0, int(cur_t.get("output_tokens", 0) or 0) - prev_out)
                seq_texts.append(txt)
                seq_telems.append(
                    {
                        "model_id": mlx_model_id,
                        "prompt_chars": len(fp),
                        "prompt_tokens": int(cur_t.get("prompt_tokens", 0) or 0),
                        "output_tokens": call_out,
                        "ttft_ms": float(cur_t.get("ttft_ms", 0.0) or 0.0),
                        "prefill_tps": float(cur_t.get("prefill_tps", 0.0) or 0.0),
                        "decode_tps": float(cur_t.get("decode_tps", 0.0) or 0.0),
                        "synthesis_total_ms": call_ms,
                        "peak_metal_mb": float(cur_t.get("peak_metal_mb", 0.0) or 0.0),
                        "llm_calls": 1,
                        "used_overflow_mapreduce": "Map-Reduce Synthesis Rules:" in prompts[idx],
                        "truncated_max_tokens": int(max_tokens) > 0 and call_out >= int(max_tokens),
                        "batch_size": 1,
                        "batch_wall_ms": 0.0,
                    }
                )
            total_seq_wall = round((time.perf_counter() - t_seq_start) * 1000.0, 3)
            return [
                BatchSynthesisItem(
                    text=t,
                    telemetry={**tm, "batch_wall_ms": total_seq_wall},
                )
                for t, tm in zip(seq_texts, seq_telems, strict=True)
            ]

        full_toks_list = [_encode_tokens(tokenizer, fp) for fp in formatted_prompts]
        token_prompts, prompt_caches = _checkout_shared_static_prefix_caches(
            model=model,
            tokenizer=tokenizer,
            formatted_prompts=formatted_prompts,
            full_toks_list=full_toks_list,
            max_kv_size=getattr(client, "max_kv_size", None),
        )
        bg_kwargs: dict[str, Any] = {
            "max_tokens": max_tokens,
            "return_token_ids": True,
            "prefill_batch_size": min(max(1, prefill_batch_size), n),
            "completion_batch_size": min(max(1, completion_batch_size), n),
            "prefill_step_size": 1024,
            "max_kv_size": getattr(client, "max_kv_size", None),
        }
        if prompt_caches is not None:
            bg_kwargs["prompt_caches"] = prompt_caches
        if sampler is not None:
            bg_kwargs["sampler"] = sampler

        prompt_weights = [max(1, len(tp)) for tp in token_prompts]
        resp: Any = None
        _reclaim_mlx_batch_headroom(evict_tenant_caches=True)
        t_start = time.perf_counter()
        try:
            try:
                resp = batch_generate_fn(model, tokenizer, token_prompts, **bg_kwargs)
            except TypeError as exc:
                logger.debug("batch_generate optional kwargs fallback (%s)", type(exc).__name__)
                try:
                    resp = batch_generate_fn(
                        model,
                        tokenizer,
                        full_toks_list,
                        max_tokens=max_tokens,
                        return_token_ids=True,
                    )
                except TypeError:
                    resp = batch_generate_fn(
                        model, tokenizer, full_toks_list, max_tokens=max_tokens
                    )
            wall_ms = (time.perf_counter() - t_start) * 1000.0
            stats = getattr(resp, "stats", None)
            stats_wall_s = float(getattr(stats, "wall_time", 0.0) or 0.0)
            batch_wall_ms = round(stats_wall_s * 1000.0 if stats_wall_s > 0.0 else wall_ms, 3)
            prompt_tps = round(float(getattr(stats, "prompt_tps", 0.0) or 0.0), 3)
            generation_tps = round(float(getattr(stats, "generation_tps", 0.0) or 0.0), 3)
            peak_metal_mb = _query_peak_metal_mb(stats)
            total_prompt_ms = min(
                batch_wall_ms, max(0.0, float(getattr(stats, "prompt_time", 0.0) or 0.0) * 1000.0)
            )
            total_decode_ms = max(0.0, batch_wall_ms - total_prompt_ms)
            raw_tids = getattr(resp, "token_ids", None)
            token_ids_list = (
                [list(t) if t is not None else None for t in raw_tids]
                if raw_tids is not None
                else None
            )
            raw_texts = [str(t) for t in getattr(resp, "texts", ())]
        finally:
            resp = None
            prompt_caches = None
            _reclaim_mlx_batch_headroom(evict_tenant_caches=False)

    out_counts: list[int] = []
    for idx in range(n):
        if (
            token_ids_list is not None
            and idx < len(token_ids_list)
            and token_ids_list[idx] is not None
        ):
            out_counts.append(len(token_ids_list[idx]))  # type: ignore[arg-type]
        else:
            out_counts.append(len(_encode_tokens(tokenizer, str(raw_texts[idx]))))

    decode_weights = [max(1, oc) for oc in out_counts]
    sum_pw = max(1, sum(prompt_weights))
    sum_dw = max(1, sum(decode_weights))

    items: list[BatchSynthesisItem] = []
    for idx in range(n):
        raw_text = str(raw_texts[idx])
        cleaned = _strip_gemma4_thought_blocks(raw_text)
        ttft_i = round(total_prompt_ms * (prompt_weights[idx] / sum_pw), 3)
        decode_i = total_decode_ms * (decode_weights[idx] / sum_dw)
        synth_i = max(ttft_i, round(ttft_i + decode_i, 3))
        p_toks = len(full_toks_list[idx]) or len(token_prompts[idx])
        o_toks = out_counts[idx]
        telem = {
            "model_id": mlx_model_id,
            "prompt_chars": len(formatted_prompts[idx]),
            "prompt_tokens": p_toks,
            "output_tokens": o_toks,
            "ttft_ms": ttft_i,
            "prefill_tps": prompt_tps,
            "decode_tps": generation_tps,
            "synthesis_total_ms": synth_i,
            "peak_metal_mb": peak_metal_mb,
            "llm_calls": 1,
            "used_overflow_mapreduce": "Map-Reduce Synthesis Rules:" in prompts[idx],
            "truncated_max_tokens": int(max_tokens) > 0 and o_toks >= int(max_tokens),
            "batch_size": n,
            "batch_wall_ms": batch_wall_ms,
        }
        items.append(BatchSynthesisItem(text=cleaned, telemetry=telem))
    if _BATCH_HOOK_CTX.get() is None and items:
        record_mlx_synthesis_telemetry(
            model_id=mlx_model_id,
            prompt_chars=sum(len(fp) for fp in formatted_prompts),
            prompt_tokens=sum(len(ft) for ft in full_toks_list),
            output_tokens=sum(out_counts),
            ttft_ms=round(total_prompt_ms, 3),
            prefill_tps=prompt_tps,
            decode_tps=generation_tps,
            synthesis_total_ms=batch_wall_ms,
            peak_metal_mb=peak_metal_mb,
            llm_calls=n,
            batch_size=n,
            batch_wall_ms=batch_wall_ms,
        )
    return items


def compute_prompt_sha256(prompt: str) -> str:
    """Computes canonical UTF-8 SHA-256 hex digest for batch capture/replay matching."""
    return hashlib.sha256(prompt.encode("utf-8")).hexdigest()
