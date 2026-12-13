"""Tenant-isolated MLX KV prefix cache and token-delta streaming helpers."""

from __future__ import annotations

import copy
import logging
import threading
import time
from collections import OrderedDict
from contextvars import ContextVar
from typing import Any, Final

from context_scout.agents.workflow_pkg.models_and_parsing import (
    _STREAM_CONTEXT,
    SpeedTier,
    StreamingThoughtFilter,
    TenantKVCacheKey,
    _strip_gemma4_thought_blocks,
    build_tenant_kv_cache_key,
    split_static_prefix_before_untrusted,
)

logger = logging.getLogger(__name__)
DEFAULT_MAX_KV_CACHE_BYTES: Final[int] = 2 * 1024 * 1024 * 1024


class TenantIsolatedKVPrefixStore:
    """Two-tier LRU KV cache: immutable global static prefix + tenant-partitioned KV."""

    def __init__(self, max_bytes: int = DEFAULT_MAX_KV_CACHE_BYTES) -> None:
        from mlx_lm.models.cache import LRUPromptCache

        self._lru_cls = LRUPromptCache
        self._lock = threading.Lock()
        self._max_bytes = max(1, int(max_bytes))
        self._global_cap = min(256 * 1024**2, self._max_bytes)
        self._global_cache = LRUPromptCache(max_size=4, max_bytes=self._global_cap)
        self._tenant_caches: OrderedDict[TenantKVCacheKey, Any] = OrderedDict()

    def clear(self) -> int:
        with self._lock:
            n = len(self._tenant_caches) + len(self._global_cache)
            self._global_cache = self._lru_cls(max_size=4, max_bytes=self._global_cap)
            self._tenant_caches.clear()
            return n

    def stats(self) -> dict[str, Any]:
        with self._lock:
            tb = sum(c.nbytes for c in self._tenant_caches.values())
            gb = self._global_cache.nbytes
            return {"global": gb, "tenants": len(self._tenant_caches), "total": gb + tb}

    def _prefill(self, model: Any, tokens: list[int], pc: Any) -> bool:
        if not tokens or pc is None:
            return False
        try:
            import mlx.core as mx

            for i in range(0, len(tokens), 2048):
                model(mx.array([tokens[i : i + 2048]]), cache=pc)
                mx.eval([c.state for c in pc])
            return True
        except Exception as exc:
            logger.debug("KV prefix prefill skipped (%s)", type(exc).__name__)
            return False

    def ensure_global_static_prefix(
        self, model: Any, static_tokens: list[int], max_kv_size: int | None
    ) -> None:
        if len(static_tokens) < 2:
            return
        mk = id(model)
        with self._lock:
            trie = getattr(self._global_cache, "_trie", None)
            if trie is not None and trie.search(mk, static_tokens).exact is not None:
                return
            if trie is None:
                cached, rem = self._global_cache.fetch_nearest_cache(mk, static_tokens)
                if cached is not None and not rem:
                    return
        if self._prefill(model, static_tokens, pc := self._new_cache(model, max_kv_size)):
            with self._lock:
                self._global_cache.insert_cache(mk, list(static_tokens), pc, cache_type="system")

    def _new_cache(self, model: Any, max_kv_size: int | None) -> Any:
        from mlx_lm.models.cache import make_prompt_cache

        try:
            return make_prompt_cache(model, max_kv_size=max_kv_size)
        except (AttributeError, TypeError):
            return None

    def checkout(
        self,
        model: Any,
        full_tokens: list[int],
        static_tokens: list[int] | None,
        key: TenantKVCacheKey | None,
        max_kv_size: int | None = None,
    ) -> tuple[Any, list[int], str]:
        from mlx_lm.models.cache import can_trim_prompt_cache, trim_prompt_cache

        if len(full_tokens) < 2:
            return self._new_cache(model, max_kv_size), list(full_tokens), "cold"
        mk = id(model)
        with self._lock:
            if key is not None and (lru := self._tenant_caches.get(key)) is not None:
                self._tenant_caches.move_to_end(key)
                cache, rem = lru.fetch_nearest_cache(mk, full_tokens)
                if cache is not None and not rem and can_trim_prompt_cache(cache):
                    trim_prompt_cache(cache, 1)
                    return cache, list(full_tokens[-1:]), "tenant_exact_hit"
                if cache is not None and rem and len(rem) < len(full_tokens):
                    return cache, list(rem), "tenant_prefix_hit"
            if static_tokens and 1 < len(static_tokens) < len(full_tokens):
                gc, gr = self._global_cache.fetch_nearest_cache(mk, static_tokens)
                if gc is not None and not gr:
                    return gc, list(full_tokens[len(static_tokens) :]), "global_prefix_hit"
        return self._new_cache(model, max_kv_size), list(full_tokens), "cold"

    def store(self, model: Any, tokens: list[int], pcache: Any, key: TenantKVCacheKey) -> None:
        if not tokens or pcache is None:
            return
        with self._lock:
            lru = self._tenant_caches.setdefault(
                key, self._lru_cls(max_size=4, max_bytes=self._max_bytes)
            )
            self._tenant_caches.move_to_end(key)
            lru.insert_cache(id(model), list(tokens), pcache, cache_type="user")
            while len(self._tenant_caches) > 8 or (
                self._global_cache.nbytes + sum(c.nbytes for c in self._tenant_caches.values())
                > self._max_bytes
            ):
                self._tenant_caches.popitem(last=False)


_KV_PREFIX_STORE: TenantIsolatedKVPrefixStore | None = None
_KV_PREFIX_STORE_LOCK = threading.Lock()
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


def get_kv_prefix_store() -> TenantIsolatedKVPrefixStore:
    global _KV_PREFIX_STORE
    if _KV_PREFIX_STORE is None:
        with _KV_PREFIX_STORE_LOCK:
            if _KV_PREFIX_STORE is None:
                _KV_PREFIX_STORE = TenantIsolatedKVPrefixStore()
    return _KV_PREFIX_STORE


def clear_mlx_prompt_caches() -> int:
    return 0 if _KV_PREFIX_STORE is None else _KV_PREFIX_STORE.clear()


def _encode_tokens(tokenizer: Any, text: str) -> list[int]:
    if not hasattr(tokenizer, "encode"):
        return []
    bos = getattr(tokenizer, "bos_token", None)
    try:
        return list(
            tokenizer.encode(text, add_special_tokens=bos is None or not text.startswith(bos))
        )
    except TypeError:
        return list(tokenizer.encode(text))


def _emit(cb: Any, delta: str, model_id: str, tier: SpeedTier, idx: int) -> None:
    msg = {"event_type": "token_delta", "delta": delta, "model_id": model_id}
    cb({**msg, "speed_tier": tier, "token_index": idx})


def stream_mlx_with_cache(
    *,
    model: Any,
    tokenizer: Any,
    formatted_prompt: str,
    mlx_model_id: str,
    adapter_path: str | None,
    domain_id: str | None,
    principal: Any,
    max_tokens: int,
    max_kv_size: int,
    stream_generate_fn: Any,
    sampler: Any = None,
) -> str:
    from mlx_lm.models.cache import can_trim_prompt_cache, trim_prompt_cache

    ctx = _STREAM_CONTEXT.get()
    tier: SpeedTier = ctx.speed_tier if ctx is not None else "accurate"
    cb = ctx.on_token_delta if (ctx and ctx.emit_token_deltas and max_tokens >= 1024) else None
    full_toks = _encode_tokens(tokenizer, formatted_prompt)
    sp = split_static_prefix_before_untrusted(formatted_prompt)
    st_toks = _encode_tokens(tokenizer, sp) if sp else None
    has_session = bool(ctx is not None and ctx.session_id)
    sid = ctx.session_id if ctx is not None else None
    key = (
        build_tenant_kv_cache_key(principal, domain_id, sid, mlx_model_id, adapter_path)
        if has_session
        else None
    )
    store = get_kv_prefix_store()
    pcache: Any = None
    p_in: str | list[int] = formatted_prompt
    if full_toks:
        if st_toks:
            store.ensure_global_static_prefix(model, st_toks, max_kv_size)
        pcache, rem_toks, _ = store.checkout(model, full_toks, st_toks, key, max_kv_size)
        if (
            key is not None
            and pcache is not None
            and not can_trim_prompt_cache(pcache)
            and len(rem_toks) > 1
            and store._prefill(model, rem_toks[:-1], pcache)
        ):
            store.store(model, full_toks[:-1], copy.deepcopy(pcache), key)
            rem_toks = rem_toks[-1:]
        p_in = rem_toks
    kw: dict[str, Any] = {"prompt": p_in, "max_tokens": max_tokens}
    if pcache is not None:
        kw["prompt_cache"] = pcache
    if sampler is not None:
        kw["sampler"] = sampler
    t_start = time.perf_counter()
    try:
        gen = stream_generate_fn(model, tokenizer, **kw)
    except TypeError:
        gen = stream_generate_fn(model, tokenizer, prompt=formatted_prompt, max_tokens=max_tokens)
    raw, tf, idx = [], StreamingThoughtFilter(), 0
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
                _emit(cb, vis, mlx_model_id, tier, idx)
    t_end = time.perf_counter()
    if cb is not None and (tail := tf.flush()):
        _emit(cb, tail, mlx_model_id, tier, idx + 1)
    if key is not None and full_toks and pcache is not None and can_trim_prompt_cache(pcache):
        if (clen := int(getattr(pcache[0], "offset", len(full_toks)))) > len(full_toks):
            trim_prompt_cache(pcache, clen - len(full_toks))
        store.store(model, full_toks, copy.deepcopy(pcache), key)

    total_ms = (t_end - t_start) * 1000.0
    ttft_ms = ((t_first - t_start) * 1000.0) if t_first is not None else total_ms
    resp_prompt_toks = getattr(last_resp, "prompt_tokens", None) if last_resp is not None else None
    prompt_tokens = int(resp_prompt_toks) if resp_prompt_toks else len(full_toks)
    resp_gen_toks = getattr(last_resp, "generation_tokens", None) if last_resp is not None else None
    output_tokens = int(resp_gen_toks) if resp_gen_toks is not None else len(raw)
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
        except Exception:
            peak_metal_mb = 0.0
    record_mlx_synthesis_telemetry(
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
    return _strip_gemma4_thought_blocks("".join(raw))
