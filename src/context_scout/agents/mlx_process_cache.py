"""Thread-safe Process-Singleton MLX (model, tokenizer) Cache & Metal Memory Telemetry (ECS-202)."""

from __future__ import annotations

import contextlib
import gc
import logging
import os
import platform
import re
import threading
import time
from collections import OrderedDict
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any, Final

logger = logging.getLogger(__name__)

MAX_LOADED_MLX_MODELS: Final[int] = 1
DEFAULT_HELPER_MLX_MODEL_ID: Final[str] = "mlx-community/gemma-4-e4b-it-4bit"
_LARGE_MODEL_SIZE_RE: Final[re.Pattern[str]] = re.compile(
    r"(?:^|[-/_])(?:[5-9]|[1-9]\d+)(?:\.\d+)?b(?:$|[-/_])"
)
_COMPACT_HELPER_SIZE_RE: Final[re.Pattern[str]] = re.compile(
    r"(?:^|[-/_])e?(?:0\.\d+|[1-3](?:\.\d+)?|4(?:\.[0-5])?)b(?:$|[-/_])"
)


def is_compact_helper_mlx_model(model_id: str) -> bool:
    """Returns True for compact <=4.5B models (excluding MoE >=10B like 26b-a4b)."""
    low = (model_id or "").strip().lower()
    if not low or _LARGE_MODEL_SIZE_RE.search(low):
        return False
    return bool(_COMPACT_HELPER_SIZE_RE.search(low))


def resolve_helper_mlx_model_id(configured_model_id: str | None = None) -> str:
    """Maps ScoutSettings.contextualizer_model_id onto its 4-bit MLX checkpoint."""
    cand = (configured_model_id or "").strip()
    if cand.startswith("mlx-community/"):
        return cand
    if cand in ("", "google/gemma-4-E4B-it", "google/gemma-4-e4b-it"):
        return DEFAULT_HELPER_MLX_MODEL_ID
    return DEFAULT_HELPER_MLX_MODEL_ID


def release_metal_memory_cache(*, reset_peak: bool = False) -> None:
    """Runs Python GC and clears Apple Silicon MLX Metal buffer caches."""
    gc.collect()
    try:
        import mlx.core as mx

        if hasattr(mx, "clear_cache"):
            mx.clear_cache()
        elif hasattr(mx, "metal") and hasattr(mx.metal, "clear_cache"):
            mx.metal.clear_cache()
        if reset_peak:
            if hasattr(mx, "reset_peak_memory"):
                mx.reset_peak_memory()
            elif hasattr(mx, "metal") and hasattr(mx.metal, "reset_peak_memory"):
                mx.metal.reset_peak_memory()
    except Exception as exc:
        logger.debug("MLX Metal cache release skipped (%s): %s", type(exc).__name__, exc)


def get_mlx_memory_snapshot() -> dict[str, float]:
    """Returns real Metal GPU active/peak/cache MiB plus process OS peak RSS MiB."""
    import resource

    raw_rss = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    rss_mib = (
        round(raw_rss / (1024.0 * 1024.0), 2)
        if platform.system() == "Darwin"
        else round(raw_rss / 1024.0, 2)
    )
    active_mib = 0.0
    peak_mib = 0.0
    cache_mib = 0.0
    try:
        import mlx.core as mx

        if hasattr(mx, "get_active_memory"):
            active_mib = round(float(mx.get_active_memory()) / (1024.0 * 1024.0), 2)
        if hasattr(mx, "get_peak_memory"):
            peak_mib = round(float(mx.get_peak_memory()) / (1024.0 * 1024.0), 2)
        if hasattr(mx, "get_cache_memory"):
            cache_mib = round(float(mx.get_cache_memory()) / (1024.0 * 1024.0), 2)
    except Exception as exc:
        logger.debug("MLX memory snapshot unavailable (%s): %s", type(exc).__name__, exc)
    return {
        "active_mib": active_mib,
        "peak_mib": peak_mib,
        "cache_mib": cache_mib,
        "active_plus_cache_peak_mib": round(peak_mib + cache_mib, 2),
        "rss_mib": rss_mib,
    }


def normalize_mlx_adapter_key(
    adapter_path: str | Path | None,
    *,
    weight_format_fn: Callable[[Path | str | None], str] | None = None,
) -> str:
    """Normalizes an MLX LoRA adapter directory path into a canonical cache key component."""
    if not adapter_path:
        return ""
    cand = Path(adapter_path)
    if not cand.exists():
        return ""
    if weight_format_fn is not None:
        weight_fmt = weight_format_fn(cand)
        if weight_fmt != "mlx_lm":
            logger.warning(
                "Adapter at %s has format '%s' (incompatible with mlx-lm); "
                "serving clean base weights",
                cand,
                weight_fmt,
            )
            return ""
    return str(cand.resolve())


class ProcessMLXModelCache:
    """Thread-safe process singleton caching `(model, tokenizer)` by `(model_id, adapter_path)`."""

    def __init__(self, max_models: int = MAX_LOADED_MLX_MODELS) -> None:
        self.max_models = max(1, int(max_models))
        self.lock = threading.Lock()
        self._lease_cond = threading.Condition(self.lock)
        self.entries: OrderedDict[tuple[str, str], tuple[Any, Any]] = OrderedDict()
        self._active_leases: dict[tuple[str, str], int] = {}
        self.hits = 0
        self.misses = 0
        self.evictions = 0
        self.last_load_ms = 0.0

    def _resolve_cache_key(
        self,
        model_id: str,
        adapter_path: str | Path | None = None,
        *,
        weight_format_fn: Callable[[Path | str | None], str] | None = None,
    ) -> tuple[str, tuple[str, str]]:
        norm_adapter = normalize_mlx_adapter_key(adapter_path, weight_format_fn=weight_format_fn)
        return norm_adapter, (model_id, norm_adapter)

    def _evict_unleased_locked(self, target_size: int, *, count_evictions: bool = True) -> int:
        evicted = 0
        for key in list(self.entries.keys()):
            if len(self.entries) <= target_size:
                break
            if self._active_leases.get(key, 0) > 0:
                continue
            self.entries.pop(key)
            evicted += 1
        if evicted > 0:
            if count_evictions:
                self.evictions += evicted
            release_metal_memory_cache(reset_peak=True)
        return evicted

    def _get_or_load_locked(
        self,
        model_id: str,
        norm_adapter: str,
        cache_key: tuple[str, str],
        *,
        loader_fn: Callable[..., Any] | None = None,
        tokenizer_config: dict[str, Any] | None = None,
    ) -> tuple[Any, Any]:
        if cache_key in self.entries:
            self.hits += 1
            self.entries.move_to_end(cache_key)
            return self.entries[cache_key]

        self.misses += 1
        if len(self.entries) >= self.max_models:
            self._evict_unleased_locked(self.max_models - 1)
        if len(self.entries) >= self.max_models:
            active_models = sorted({k[0] for k in self._active_leases})
            raise RuntimeError(
                f"Cannot evict active MLX model(s) while generation lease is held: {active_models}"
            )

        if loader_fn is None:
            import mlx_lm

            resolved_loader: Callable[..., Any] = mlx_lm.load
        else:
            resolved_loader = loader_fn

        if os.environ.get("MLX_DISABLE_COMPILE") == "1":
            try:
                import mlx.core as mx

                if hasattr(mx, "disable_compile"):
                    mx.disable_compile()
            except Exception as exc:
                logger.debug("mx.disable_compile skipped (%s)", type(exc).__name__)

        t0 = time.perf_counter()
        load_kwargs: dict[str, Any] = {}
        if norm_adapter:
            load_kwargs["adapter_path"] = norm_adapter
        if tokenizer_config is not None:
            load_kwargs["tokenizer_config"] = tokenizer_config
        loaded: Any = resolved_loader(model_id, **load_kwargs)
        self.last_load_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        model, tokenizer = loaded[0], loaded[1]
        self.entries[cache_key] = (model, tokenizer)
        return model, tokenizer

    def get_or_load(
        self,
        model_id: str,
        adapter_path: str | Path | None = None,
        *,
        loader_fn: Callable[..., Any] | None = None,
        tokenizer_config: dict[str, Any] | None = None,
        weight_format_fn: Callable[[Path | str | None], str] | None = None,
    ) -> tuple[Any, Any]:
        """Returns cached `(model, tokenizer)` or loads once and evicts unleased slots cleanly."""
        norm_adapter, cache_key = self._resolve_cache_key(
            model_id, adapter_path, weight_format_fn=weight_format_fn
        )
        with self.lock:
            return self._get_or_load_locked(
                model_id,
                norm_adapter,
                cache_key,
                loader_fn=loader_fn,
                tokenizer_config=tokenizer_config,
            )

    @contextlib.contextmanager
    def acquire_lease(
        self,
        model_id: str,
        adapter_path: str | Path | None = None,
        *,
        loader_fn: Callable[..., Any] | None = None,
        tokenizer_config: dict[str, Any] | None = None,
        weight_format_fn: Callable[[Path | str | None], str] | None = None,
    ) -> Iterator[tuple[Any, Any]]:
        """Loads/hits `(model, tokenizer)` and holds an eviction-blocking generation lease."""
        norm_adapter, cache_key = self._resolve_cache_key(
            model_id, adapter_path, weight_format_fn=weight_format_fn
        )
        with self.lock:
            model, tokenizer = self._get_or_load_locked(
                model_id,
                norm_adapter,
                cache_key,
                loader_fn=loader_fn,
                tokenizer_config=tokenizer_config,
            )
            self._active_leases[cache_key] = self._active_leases.get(cache_key, 0) + 1
        try:
            yield model, tokenizer
        finally:
            with self.lock:
                cur = self._active_leases.get(cache_key, 0)
                if cur <= 1:
                    self._active_leases.pop(cache_key, None)
                else:
                    self._active_leases[cache_key] = cur - 1
                self._lease_cond.notify_all()

    @contextlib.contextmanager
    def hold_lease(
        self,
        model_id: str,
        adapter_path: str | Path | None = None,
        *,
        weight_format_fn: Callable[[Path | str | None], str] | None = None,
    ) -> Iterator[None]:
        """Tracks an active-generation lease on `cache_key` without triggering a load."""
        _, cache_key = self._resolve_cache_key(
            model_id, adapter_path, weight_format_fn=weight_format_fn
        )
        with self.lock:
            self._active_leases[cache_key] = self._active_leases.get(cache_key, 0) + 1
        try:
            yield
        finally:
            with self.lock:
                cur = self._active_leases.get(cache_key, 0)
                if cur <= 1:
                    self._active_leases.pop(cache_key, None)
                else:
                    self._active_leases[cache_key] = cur - 1
                self._lease_cond.notify_all()

    def evict(
        self,
        model_id: str,
        adapter_path: str | Path | None = None,
        *,
        weight_format_fn: Callable[[Path | str | None], str] | None = None,
    ) -> bool:
        """Evicts a specific cached slot if present and unleased; refuses active leases."""
        _, cache_key = self._resolve_cache_key(
            model_id, adapter_path, weight_format_fn=weight_format_fn
        )
        with self.lock:
            if cache_key not in self.entries or self._active_leases.get(cache_key, 0) > 0:
                return False
            self.entries.pop(cache_key)
            self.evictions += 1
        release_metal_memory_cache(reset_peak=True)
        return True

    def clear(self) -> int:
        """Evicts all unleased cached MLX models and releases Metal buffer cache."""
        with self.lock:
            evicted = self._evict_unleased_locked(0, count_evictions=False)
        return evicted

    def stats(self) -> dict[str, Any]:
        with self.lock:
            return {
                "loaded_keys": list(self.entries.keys()),
                "active_leases": {f"{k[0]}|{k[1]}": cnt for k, cnt in self._active_leases.items()},
                "active_lease_count": sum(self._active_leases.values()),
                "hits": self.hits,
                "misses": self.misses,
                "evictions": self.evictions,
                "last_load_ms": self.last_load_ms,
            }


_GLOBAL_PROCESS_MLX_CACHE: Final[ProcessMLXModelCache] = ProcessMLXModelCache()
_GLOBAL_HELPER_MLX_CACHE: Final[ProcessMLXModelCache] = ProcessMLXModelCache(max_models=1)


def get_process_mlx_cache() -> ProcessMLXModelCache:
    """Returns the process-wide primary MLX `(model, tokenizer)` singleton cache."""
    return _GLOBAL_PROCESS_MLX_CACHE


def get_helper_mlx_cache() -> ProcessMLXModelCache:
    """Returns the process-wide compact <=4.5B helper MLX `(model, tokenizer)` cache."""
    return _GLOBAL_HELPER_MLX_CACHE


def clear_all_process_mlx_caches() -> int:
    """Evicts both primary and compact helper MLX model caches."""
    return _GLOBAL_PROCESS_MLX_CACHE.clear() + _GLOBAL_HELPER_MLX_CACHE.clear()
