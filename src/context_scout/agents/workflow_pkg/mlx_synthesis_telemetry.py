"""Thread-safe per-query MLX synthesis latency and Metal memory telemetry."""

from __future__ import annotations

import logging
import threading
import time
from contextvars import ContextVar
from typing import Any

from context_scout.agents.workflow_pkg.models_and_parsing import (
    SpeedTier,
    StreamingThoughtFilter,
)

logger = logging.getLogger(__name__)

_MLX_TELEMETRY_LOCK = threading.Lock()
_MLX_TELEMETRY_LATEST: dict[str, Any] | None = None
_MLX_SYNTHESIS_TELEMETRY: ContextVar[dict[str, Any] | None] = ContextVar(
    "context_scout_mlx_synthesis_telemetry", default=None
)


def reset_mlx_synthesis_telemetry() -> None:
    """Clears accumulated per-query MLX synthesis telemetry in the current context."""
    global _MLX_TELEMETRY_LATEST
    _MLX_SYNTHESIS_TELEMETRY.set(None)
    with _MLX_TELEMETRY_LOCK:
        _MLX_TELEMETRY_LATEST = None


def record_mlx_synthesis_telemetry(
    *,
    model_id: str,
    prompt_chars: int,
    prompt_tokens: int,
    output_tokens: int,
    ttft_ms: float,
    prefill_tps: float,
    decode_tps: float,
    synthesis_total_ms: float,
    peak_metal_mb: float,
) -> dict[str, Any]:
    """Records or accumulates MLX synthesis timing telemetry for the active query."""
    global _MLX_TELEMETRY_LATEST
    with _MLX_TELEMETRY_LOCK:
        prev = _MLX_SYNTHESIS_TELEMETRY.get() or _MLX_TELEMETRY_LATEST
        total_synth = round(
            (float(prev["synthesis_total_ms"]) if prev else 0.0) + float(synthesis_total_ms), 3
        )
        total_out = (int(prev["output_tokens"]) if prev else 0) + int(output_tokens)
        peak_mb = max(float(prev["peak_metal_mb"]) if prev else 0.0, float(peak_metal_mb))
        rec: dict[str, Any] = {
            "model_id": str(model_id),
            "prompt_chars": int(prompt_chars),
            "prompt_tokens": int(prompt_tokens),
            "output_tokens": int(total_out),
            "ttft_ms": round(float(ttft_ms), 3),
            "prefill_tps": round(float(prefill_tps), 3),
            "decode_tps": round(float(decode_tps), 3),
            "synthesis_total_ms": total_synth,
            "peak_metal_mb": round(peak_mb, 2),
        }
        _MLX_SYNTHESIS_TELEMETRY.set(rec)
        _MLX_TELEMETRY_LATEST = rec
        return rec


def get_mlx_synthesis_telemetry() -> dict[str, Any]:
    """Returns the current query's accumulated MLX synthesis telemetry (or zeroed defaults)."""
    with _MLX_TELEMETRY_LOCK:
        cur = _MLX_SYNTHESIS_TELEMETRY.get() or _MLX_TELEMETRY_LATEST
        if cur is not None:
            return dict(cur)
    return {
        "model_id": "",
        "prompt_chars": 0,
        "prompt_tokens": 0,
        "output_tokens": 0,
        "ttft_ms": 0.0,
        "prefill_tps": 0.0,
        "decode_tps": 0.0,
        "synthesis_total_ms": 0.0,
        "peak_metal_mb": 0.0,
    }


def capture_stream_mlx_telemetry(
    *,
    mlx_model_id: str,
    formatted_prompt: str,
    full_toks: list[int],
    raw_chunks: list[str],
    last_resp: Any,
    t_start: float,
    t_first: float | None,
    t_end: float,
) -> dict[str, Any]:
    """Computes and records timing, throughput, and Metal peak memory for an MLX stream call."""
    total_ms = (t_end - t_start) * 1000.0
    ttft_ms = ((t_first - t_start) * 1000.0) if t_first is not None else total_ms
    resp_prompt_toks = getattr(last_resp, "prompt_tokens", None) if last_resp is not None else None
    prompt_tokens = int(resp_prompt_toks) if resp_prompt_toks else len(full_toks)
    resp_gen_toks = getattr(last_resp, "generation_tokens", None) if last_resp is not None else None
    output_tokens = int(resp_gen_toks) if resp_gen_toks is not None else len(raw_chunks)
    resp_ptps = getattr(last_resp, "prompt_tps", None) if last_resp is not None else None
    prefill_tps = (
        float(resp_ptps)
        if resp_ptps
        else (prompt_tokens / (ttft_ms / 1000.0) if ttft_ms > 0 and prompt_tokens > 0 else 0.0)
    )
    resp_gtps = getattr(last_resp, "generation_tps", None) if last_resp is not None else None
    decode_s = (t_end - t_first) if t_first is not None else 0.0
    decode_tps = (
        float(resp_gtps)
        if resp_gtps
        else (output_tokens / decode_s if decode_s > 0 and output_tokens > 0 else 0.0)
    )
    resp_peak_gb = getattr(last_resp, "peak_memory", None) if last_resp is not None else None
    peak_metal_mb = float(resp_peak_gb) * 1024.0 if resp_peak_gb else 0.0
    if peak_metal_mb <= 0.0:
        try:
            import mlx.core as mx

            if hasattr(mx, "get_peak_memory"):
                peak_metal_mb = float(mx.get_peak_memory()) / (1024.0 * 1024.0)
        except (ImportError, AttributeError, RuntimeError) as exc:
            logger.debug("Peak Metal memory query unavailable (%s)", type(exc).__name__)
            peak_metal_mb = 0.0
    return record_mlx_synthesis_telemetry(
        model_id=mlx_model_id,
        prompt_chars=len(formatted_prompt),
        prompt_tokens=prompt_tokens,
        output_tokens=output_tokens,
        ttft_ms=ttft_ms,
        prefill_tps=prefill_tps,
        decode_tps=decode_tps,
        synthesis_total_ms=total_ms,
        peak_metal_mb=peak_metal_mb,
    )


def _emit_token_delta(cb: Any, delta: str, model_id: str, tier: SpeedTier, idx: int) -> None:
    msg = {"event_type": "token_delta", "delta": delta, "model_id": model_id}
    cb({**msg, "speed_tier": tier, "token_index": idx})


def run_timed_mlx_stream(
    *,
    stream_generate_fn: Any,
    model: Any,
    tokenizer: Any,
    kw: dict[str, Any],
    formatted_prompt: str,
    max_tokens: int,
    mlx_model_id: str,
    full_toks: list[int],
    cb: Any,
    tier: SpeedTier,
) -> list[str]:
    """Calls stream_generate_fn, emits filtered token deltas, and records MLX telemetry."""
    t_start = time.perf_counter()
    try:
        gen = stream_generate_fn(model, tokenizer, **kw)
    except TypeError:
        gen = stream_generate_fn(model, tokenizer, prompt=formatted_prompt, max_tokens=max_tokens)
    raw: list[str] = []
    tf, idx = StreamingThoughtFilter(), 0
    t_first: float | None = None
    last_resp: Any = None
    for resp in gen:
        if t_first is None:
            t_first = time.perf_counter()
        last_resp = resp
        if piece := getattr(resp, "text", str(resp)):
            raw.append(piece)
            if cb is not None and (vis := tf.feed(piece)):
                idx += 1
                _emit_token_delta(cb, vis, mlx_model_id, tier, idx)
    t_end = time.perf_counter()
    if cb is not None and (tail := tf.flush()):
        _emit_token_delta(cb, tail, mlx_model_id, tier, idx + 1)
    capture_stream_mlx_telemetry(
        mlx_model_id=mlx_model_id,
        formatted_prompt=formatted_prompt,
        full_toks=full_toks,
        raw_chunks=raw,
        last_resp=last_resp,
        t_start=t_start,
        t_first=t_first,
        t_end=t_end,
    )
    return raw
