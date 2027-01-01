"""Stage-1 CrossEncoder model/max_length resolution & ModernBERT MPS kwargs helpers."""

from __future__ import annotations

import contextlib
import errno
import fnmatch
import inspect
import os
import stat
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

from context_scout.config import ModelGovernancePolicy

DEFAULT_STAGE1_RERANKER_MODEL: Final[str] = "BAAI/bge-reranker-v2-m3"
DEFAULT_STAGE1_MAX_LENGTH: Final[int] = 512
DEFAULT_QWEN3_RERANKER_INSTRUCTION: Final[str] = (
    "Given a search query, retrieve relevant passages that answer or directly support the query."
)


@dataclass(frozen=True)
class RerankerModelSpec:
    """Metadata describing an approved cross-encoder reranker model."""

    pattern: str
    family: str
    max_length: int
    supports_instruction: bool
    default_instruction: str | None = None


RERANKER_MODEL_CATALOG: Final[tuple[RerankerModelSpec, ...]] = (
    RerankerModelSpec(
        pattern="Qwen/Qwen3-Reranker-*",
        family="Qwen3-Reranker",
        max_length=8192,
        supports_instruction=True,
        default_instruction=DEFAULT_QWEN3_RERANKER_INSTRUCTION,
    ),
    RerankerModelSpec(
        pattern="mlx-community/Qwen3-Reranker-*",
        family="Qwen3-Reranker",
        max_length=8192,
        supports_instruction=True,
        default_instruction=DEFAULT_QWEN3_RERANKER_INSTRUCTION,
    ),
    RerankerModelSpec(
        pattern="BAAI/bge-reranker-v2-m3*",
        family="BAAI/bge-reranker-v2-m3",
        max_length=8192,
        supports_instruction=False,
        default_instruction=None,
    ),
    RerankerModelSpec(
        pattern="Alibaba-NLP/gte-reranker-modernbert*",
        family="Alibaba-NLP/gte-reranker-modernbert-base",
        max_length=8192,
        supports_instruction=False,
        default_instruction=None,
    ),
)


def resolve_reranker_model_spec(model_id: str) -> RerankerModelSpec:
    """Validates model_id via ModelGovernancePolicy and resolves reranker metadata."""
    cleaned = ModelGovernancePolicy.default().validate_local_model_id(model_id)
    cleaned_lower = cleaned.lower()
    for spec in RERANKER_MODEL_CATALOG:
        if fnmatch.fnmatchcase(cleaned_lower, spec.pattern.lower()):
            return spec
    return RerankerModelSpec(
        pattern=cleaned,
        family="custom",
        max_length=4096,
        supports_instruction=False,
        default_instruction=None,
    )


def resolve_stage2_reranker_model_id(
    settings: Any | None = None, *, default_stage2: str | None = None
) -> str | None:
    """Resolves Stage-2 cascade model ID from SCOUT_RERANKER_STAGE2_MODEL_ID or ScoutSettings."""
    env_val = os.environ.get("SCOUT_RERANKER_STAGE2_MODEL_ID", "").strip()
    if env_val:
        return env_val
    cfg_val = str(getattr(settings, "reranker_stage2_model_id", "") or "").strip()
    return cfg_val or default_stage2


def encode_no_special(tok: Any, text: str) -> list[int]:
    """Tokenizes text without special tokens when supported."""
    try:
        return [int(t) for t in tok.encode(text, add_special_tokens=False)]
    except TypeError:
        return [int(t) for t in tok.encode(text)]


def resolve_token_id(tok: Any, token_text: str) -> int:
    """Resolves a single token ID for causal yes/no logit extraction."""
    ids = encode_no_special(tok, token_text)
    if len(ids) == 1 and ids[0] >= 0:
        return ids[0]
    tid = tok.convert_tokens_to_ids(token_text) if hasattr(tok, "convert_tokens_to_ids") else -1
    if isinstance(tid, int) and tid >= 0:
        return tid
    raise ValueError(f"Tokenizer did not resolve single token ID for {token_text!r}: {ids!r}")


def score_tuples_via(provider: Any, pairs: Sequence[tuple[str, str]]) -> list[float]:
    """Scores (query, doc) pairs using batched score_pair_tuples when available."""
    if callable(fn := getattr(provider, "score_pair_tuples", None)):
        return [float(x) for x in fn(pairs)]
    return [float(provider.score_pairs(q, [d])[0]) for q, d in pairs]


def is_modernbert_model(model_id: str) -> bool:
    """Returns True when model_id refers to a ModernBERT-based cross-encoder."""
    return "modernbert" in (model_id or "").strip().lower()


def build_cross_encoder_model_kwargs(model_id: str, device: str) -> dict[str, Any] | None:
    """Builds CrossEncoder model_kwargs without unsupported reference_compile kwargs."""
    dev = (device or "").strip().lower()
    if dev not in {"mps", "cuda"}:
        return None
    import torch

    kwargs: dict[str, Any] = {"dtype": torch.float16}
    if dev == "mps" and is_modernbert_model(model_id):
        kwargs["attn_implementation"] = "sdpa"
    return kwargs


def build_cross_encoder_config_kwargs(model_id: str) -> dict[str, Any] | None:
    """Returns {'reference_compile': False} for ModernBERT only if ModernBertConfig accepts it."""
    if not is_modernbert_model(model_id):
        return None
    try:
        from transformers import ModernBertConfig
    except ImportError:
        return None
    if "reference_compile" in inspect.signature(ModernBertConfig.__init__).parameters:
        return {"reference_compile": False}
    return None


def resolve_stage1_reranker_config(
    settings: Any | None = None,
    *,
    model_id: str | None = None,
    max_length: int | None = None,
) -> tuple[str, int]:
    """Resolves Stage-1 reranker (model_id, max_length=1024) from args, env, or ScoutSettings."""
    if settings is None:
        from context_scout.config import ScoutSettings

        cfg = ScoutSettings()
    else:
        cfg = settings

    env_model = (
        os.environ.get("SCOUT_RERANKER_STAGE1_MODEL_ID", "").strip()
        or os.environ.get("SCOUT_RERANKER_MODEL_ID", "").strip()
    )
    resolved_model = (
        (model_id or "").strip()
        or env_model
        or str(getattr(cfg, "reranker_model_id", "") or "").strip()
        or DEFAULT_STAGE1_RERANKER_MODEL
    )

    if max_length is not None:
        resolved_len = int(max_length)
    else:
        env_len_raw = (
            os.environ.get("SCOUT_RERANKER_STAGE1_MAX_LENGTH", "").strip()
            or os.environ.get("SCOUT_RERANKER_MAX_LENGTH", "").strip()
        )
        if env_len_raw.isdigit():
            resolved_len = int(env_len_raw)
        else:
            cfg_len = getattr(cfg, "reranker_stage1_max_length", DEFAULT_STAGE1_MAX_LENGTH)
            resolved_len = int(cfg_len) if cfg_len is not None else DEFAULT_STAGE1_MAX_LENGTH

    return resolved_model, max(64, resolved_len)


def merge_cascade_group(
    g_idx: Sequence[int],
    s1: Sequence[float],
    s2: dict[int, float],
    *,
    stage2_weight: float,
    eff_n: int,
) -> dict[int, float]:
    """Blends Stage-1 and Stage-2 scores for top_n and caps tail strictly below top_n."""
    w2, w1 = stage2_weight, 1.0 - stage2_weight
    top_g = sorted(g_idx, key=lambda i: (-s1[i], i))[:eff_n]
    top_set = set(top_g)
    out = {i: round(max(0.0, min(1.0, w2 * s2[i] + w1 * float(s1[i]))), 6) for i in top_g}
    tail = [i for i in g_idx if i not in top_set]
    if tail and out:
        tail_cap = max(0.0, min(out.values()) - 1e-4)
        denom = max(max(float(s1[i]) for i in tail), 1e-6)
        for i in tail:
            out[i] = round(min(float(s1[i]), tail_cap * (float(s1[i]) / denom)), 6)
    return out


def verify_gpu_lock_fd(fd: int, lock_path: Path | str) -> None:
    """Verifies an opened GPU lock fd is a regular file owned by current UID (0o600)."""
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise PermissionError(f"GPU lock path is not a regular file: {lock_path}")
        if hasattr(os, "getuid") and st.st_uid != os.getuid():
            raise PermissionError(
                f"GPU lock path {lock_path} owned by uid {st.st_uid}, expected {os.getuid()}"
            )
        if stat.S_IMODE(st.st_mode) & 0o077:
            os.fchmod(fd, 0o600)
    except Exception:
        with contextlib.suppress(OSError):
            os.close(fd)
        raise


def open_verified_gpu_lock_fd(lock_path: Path | str, flags: int, mode: int = 0o600) -> int:
    """Opens GPU lock file safely with O_NOFOLLOW and verifies regular-file ownership."""
    try:
        fd = os.open(str(lock_path), flags, mode)
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise PermissionError(f"Refusing symlink GPU lock path: {lock_path}") from exc
        raise
    verify_gpu_lock_fd(fd, lock_path)
    return fd
