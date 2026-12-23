"""Native Apple Silicon MLX bf16 Qwen3-Embedding fast provider (right-padded last_pos)."""

from __future__ import annotations

import importlib.util
import json
import platform
import threading
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Final

import numpy as np

from context_scout.config import ModelGovernancePolicy, ScoutSettings
from context_scout.retrieval.embedder import (
    is_test_hash_embeddings_enabled,
    normalize_embedding,
    resolve_embedding_model_spec,
)
from context_scout.retrieval.rerank_utils import GPUMutualExclusionLock

DEFAULT_MLX_EMBEDDING_MODEL: Final[str] = "Qwen/Qwen3-Embedding-0.6B"
DEFAULT_MLX_EMBED_BATCH_SIZE: Final[int] = 16
DEFAULT_MLX_EMBED_MAX_LENGTH: Final[int] = 2048
_MLX_CACHE_CAP_BYTES: Final[int] = 4 * 1024 * 1024 * 1024

_MLX_EMBED_LOCK: Final[threading.Lock] = threading.Lock()
_MLX_MODEL_CACHE: dict[str, tuple[Any, Any]] = {}


def _has_module_spec(mod_name: str) -> bool:
    try:
        return importlib.util.find_spec(mod_name) is not None
    except (ModuleNotFoundError, ValueError):
        return False


def is_apple_silicon_mlx_embedding_available() -> bool:
    """Returns True on Apple Silicon macOS when mlx, mlx_lm, and transformers are importable."""
    ok_plat = platform.system() == "Darwin" and platform.machine() == "arm64"
    return ok_plat and all(_has_module_spec(mod) for mod in ("mlx", "mlx_lm", "transformers"))


def clear_mlx_fast_embedder_caches() -> None:
    """Clears in-process loaded MLX embedding models and releases Metal buffer cache."""
    with _MLX_EMBED_LOCK:
        _MLX_MODEL_CACHE.clear()
    try:
        import mlx.core as mx

        if hasattr(mx, "clear_cache"):
            mx.clear_cache()
    except ImportError:
        pass


def _resolve_model_snapshot_dir(model_id: str) -> Path:
    as_path = Path(model_id)
    if as_path.is_dir():
        return as_path.resolve()
    from huggingface_hub import snapshot_download

    try:
        local_dir = snapshot_download(repo_id=model_id, local_files_only=True)
        return Path(local_dir).resolve()
    except Exception:
        remote_dir = snapshot_download(repo_id=model_id)
        return Path(remote_dir).resolve()


def _load_mlx_qwen3_embedding_model(model_id: str) -> tuple[Any, Any]:
    """Loads Qwen3-Embedding weights in native bf16 into mlx_lm.models.qwen3.Model."""
    if not is_apple_silicon_mlx_embedding_available():
        raise RuntimeError(
            "MLXFastEmbedder requires Apple Silicon macOS with mlx, mlx_lm, and transformers."
        )
    snap_dir = _resolve_model_snapshot_dir(model_id)
    cfg_path = snap_dir / "config.json"
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Missing config.json in embedding model directory: {snap_dir}")
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    files = [p.name for p in snap_dir.iterdir() if p.is_file()]
    ModelGovernancePolicy.default().validate_weights_safety(
        files, trust_remote_code=False, config_payload=cfg
    )
    weight_files = sorted(snap_dir.glob("*.safetensors"))
    if not weight_files:
        raise FileNotFoundError(f"No .safetensors weight files found in {snap_dir}")

    import mlx.core as mx
    from mlx_lm.models import qwen3
    from transformers import AutoTokenizer

    qwen3_mod: Any = qwen3
    args = qwen3_mod.ModelArgs.from_dict(cfg)
    model = qwen3_mod.Model(args)
    raw_weights: dict[str, Any] = {}
    for wf in weight_files:
        loaded = mx.load(str(wf))
        if not isinstance(loaded, dict):
            raise ValueError(f"Unexpected safetensors payload type in {wf}")
        raw_weights.update(loaded)
    normalized_weights = [
        (k if k.startswith("model.") else f"model.{k}", v) for k, v in raw_weights.items()
    ]
    model.load_weights(normalized_weights, strict=True)
    mx.eval(model.parameters())

    tokenizer = AutoTokenizer.from_pretrained(
        str(snap_dir),
        padding_side="right",
        local_files_only=True,
    )
    if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    return model, tokenizer


class MLXFastEmbedder:
    """Native MLX bfloat16 Qwen3-Embedding provider using right-padded last_pos pooling."""

    def __init__(
        self,
        model_id: str | None = None,
        *,
        dimensions: int | None = None,
        batch_size: int = DEFAULT_MLX_EMBED_BATCH_SIZE,
        max_length: int = DEFAULT_MLX_EMBED_MAX_LENGTH,
        settings: ScoutSettings | None = None,
        policy: ModelGovernancePolicy | None = None,
    ) -> None:
        is_test_hash_embeddings_enabled()
        self.settings = settings or ScoutSettings()
        is_test_hash_embeddings_enabled(getattr(self.settings, "environment", None))
        gov = policy or ModelGovernancePolicy.default()
        raw_id = (model_id or DEFAULT_MLX_EMBEDDING_MODEL).strip()
        self._model_id = gov.validate_local_model_id(raw_id)
        spec, resolved_dim = resolve_embedding_model_spec(
            self._model_id,
            requested_dimensions=dimensions,
        )
        if spec.family != "Qwen3-Embedding":
            raise ValueError(
                f"MLXFastEmbedder only supports Qwen3-Embedding models, got {self._model_id!r}."
            )
        self._spec = spec
        self._dimensions = resolved_dim
        self._batch_size = max(1, min(int(batch_size), 32))
        self._max_length = max(64, min(int(max_length), 8192))
        self._lock = _MLX_EMBED_LOCK

    @property
    def model_id(self) -> str:
        return self._model_id

    @property
    def dimensions(self) -> int:
        return self._dimensions

    @property
    def provider_name(self) -> str:
        return "mlx"

    @property
    def supports_matryoshka(self) -> bool:
        return self._spec.supports_matryoshka

    def _get_model(self) -> tuple[Any, Any]:
        with self._lock:
            cached = _MLX_MODEL_CACHE.get(self._model_id)
            if cached is not None:
                return cached
            loaded = _load_mlx_qwen3_embedding_model(self._model_id)
            _MLX_MODEL_CACHE[self._model_id] = loaded
            return loaded

    def embed_text(self, text: str, is_query: bool = False) -> list[float]:
        return self.embed_batch([text], is_query=is_query, batch_size=1)[0]

    def embed_query(self, text: str) -> list[float]:
        return self.embed_text(text, is_query=True)

    def embed_documents(
        self,
        texts: list[str],
        batch_size: int = DEFAULT_MLX_EMBED_BATCH_SIZE,
        *,
        doc_titles: Sequence[str | None] | None = None,
    ) -> list[list[float]]:
        return self.embed_batch(
            texts,
            is_query=False,
            batch_size=batch_size,
            doc_titles=doc_titles,
        )

    def embed_batch(
        self,
        texts: list[str],
        is_query: bool = False,
        batch_size: int = DEFAULT_MLX_EMBED_BATCH_SIZE,
        *,
        doc_titles: Sequence[str | None] | None = None,
    ) -> list[list[float]]:
        """Encodes texts with length-sorted right-padded batches (`bf16`, `last_pos`)."""
        if not texts:
            return []
        if doc_titles is not None and len(doc_titles) != len(texts):
            raise ValueError(
                f"doc_titles length ({len(doc_titles)}) must match texts length ({len(texts)})."
            )

        prepared: list[str] = []
        for idx, raw in enumerate(texts):
            cleaned = raw.strip()[:8000] or " "
            if is_query:
                prefix = self._spec.query_instruction_prefix or ""
                if prefix and not cleaned.startswith("Instruct:"):
                    cleaned = f"{prefix}{cleaned}"
            elif doc_titles is not None:
                title = " ".join(str(doc_titles[idx] or "").split())
                if title and not cleaned.startswith("Title: "):
                    cleaned = f"Title: {title}\n{cleaned}"
            prepared.append(cleaned)

        eff_bs = max(1, min(int(batch_size or self._batch_size), 32))

        with (
            GPUMutualExclusionLock(timeout_seconds=120.0, poll_interval=0.01),
            self._lock,
        ):
            cached = _MLX_MODEL_CACHE.get(self._model_id)
            if cached is None:
                cached = _load_mlx_qwen3_embedding_model(self._model_id)
                _MLX_MODEL_CACHE[self._model_id] = cached
            model, tokenizer = cached

            try:
                import mlx.core as mx
            except ImportError as exc:
                raise RuntimeError(
                    "MLXFastEmbedder requires Apple Silicon macOS with "
                    "mlx, mlx_lm, and transformers."
                ) from exc

            if hasattr(mx, "set_cache_limit"):
                mx.set_cache_limit(_MLX_CACHE_CAP_BYTES)

            # Tokenize without padding first so we length-sort accurately by token count.
            encoded_unpadded = tokenizer(
                prepared,
                padding=False,
                truncation=True,
                max_length=self._max_length,
            )["input_ids"]
            pad_id = (
                int(tokenizer.pad_token_id)
                if tokenizer.pad_token_id is not None
                else int(tokenizer.eos_token_id or 0)
            )
            order = sorted(range(len(encoded_unpadded)), key=lambda i: len(encoded_unpadded[i]))
            results: list[list[float]] = [[] for _ in prepared]

            for batch_idx, start in enumerate(range(0, len(order), eff_bs)):
                chunk_indices = order[start : start + eff_bs]
                seqs = [encoded_unpadded[i] or [pad_id] for i in chunk_indices]
                max_len = min(
                    self._max_length,
                    max(1, ((max(len(s) for s in seqs) + 31) // 32) * 32),
                )
                padded = np.full((len(seqs), max_len), pad_id, dtype=np.int32)
                last_pos_arr = np.zeros(len(seqs), dtype=np.int32)
                for row_i, seq in enumerate(seqs):
                    use_len = min(len(seq), max_len)
                    padded[row_i, :use_len] = seq[:use_len]
                    last_pos_arr[row_i] = max(0, use_len - 1)

                inp = mx.array(padded, dtype=mx.int32)
                last_pos = mx.array(last_pos_arr, dtype=mx.int32)
                b_idx = mx.arange(len(seqs), dtype=mx.int32)
                hidden = model.model(inp)
                pooled = hidden[b_idx, last_pos, :].astype(mx.float32)
                if self._dimensions < int(pooled.shape[-1]):
                    if not self._spec.supports_matryoshka:
                        raise ValueError(
                            f"Model {self._model_id!r} cannot truncate to {self._dimensions}d."
                        )
                    pooled = pooled[:, : self._dimensions]
                norms = mx.maximum(mx.linalg.norm(pooled, axis=-1, keepdims=True), 1e-12)
                normed = pooled / norms
                mx.eval(normed)
                batch_vecs = normed.tolist()
                for orig_i, vec in zip(chunk_indices, batch_vecs, strict=True):
                    results[orig_i] = normalize_embedding(
                        vec,
                        target_dim=self._dimensions,
                        supports_matryoshka=self._spec.supports_matryoshka,
                    )
                if (batch_idx + 1) % 32 == 0 and hasattr(mx, "clear_cache"):
                    mx.clear_cache()

        return results


__all__ = [
    "DEFAULT_MLX_EMBEDDING_MODEL",
    "DEFAULT_MLX_EMBED_BATCH_SIZE",
    "DEFAULT_MLX_EMBED_MAX_LENGTH",
    "MLXFastEmbedder",
    "clear_mlx_fast_embedder_caches",
    "is_apple_silicon_mlx_embedding_available",
]
