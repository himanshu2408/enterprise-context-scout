"""Zero-token onboarding embedding resolution (`Qwen/Qwen3-Embedding-0.6B` 768d MRL default)."""

from __future__ import annotations

import logging
import os
import re
from pathlib import Path
from typing import Final

logger = logging.getLogger(__name__)

DEFAULT_GOOGLE_EMBEDDING_MODEL: Final[str] = "google/embeddinggemma-2"
DEFAULT_UNGATED_EMBEDDING_MODEL: Final[str] = "Qwen/Qwen3-Embedding-0.6B"
DEFAULT_UNGATED_EMBEDDING_DIM: Final[int] = 768
EXPECTED_EMBEDDING_DIM: Final[int] = 768


def derive_embedding_space_id(model_id: str, dimensions: int) -> str:
    """Derives a canonical, stable embedding_space_id from model ID and output dimensions."""
    cleaned = model_id.strip()
    slug = cleaned.split("/")[-1].lower()
    slug = re.sub(r"[^a-z0-9._-]+", "-", slug).strip("-") or "custom"
    return f"{slug}-{int(dimensions)}"


def has_huggingface_token() -> bool:
    """Returns True when an HF token is configured in env or local Hugging Face cache."""
    if (
        os.environ.get("HF_TOKEN", "").strip()
        or os.environ.get("HUGGING_FACE_HUB_TOKEN", "").strip()
    ):
        return True
    try:
        from huggingface_hub import get_token

        return bool((get_token() or "").strip())
    except Exception as exc:
        logger.debug(
            "Unable to read Hugging Face token (%s): %s",
            type(exc).__name__,
            exc,
        )
        return False


def is_model_cached_locally(model_id: str) -> bool:
    """Returns True if SentenceTransformer/HF weights for model_id exist in local HF cache."""
    cleaned = model_id.strip()
    if not cleaned:
        return False
    repo_dir_name = "models--" + cleaned.replace("/", "--")
    default_hub = str(
        Path(os.environ.get("HF_HOME", "").strip() or (Path.home() / ".cache" / "huggingface"))
        / "hub"
    )
    hub_roots = [
        Path(p)
        for p in (
            os.environ.get("HF_HUB_CACHE", "").strip(),
            os.environ.get("HUGGINGFACE_HUB_CACHE", "").strip(),
            default_hub,
        )
        if p
    ]
    for root in hub_roots:
        snap_root = root / repo_dir_name / "snapshots"
        if snap_root.is_dir() and any(
            (s / "config.json").is_file() for s in snap_root.iterdir() if s.is_dir()
        ):
            return True
    return False


def resolve_onboarding_embedding_model(
    requested_model_id: str | None = None,
    requested_dimensions: int | None = None,
    *,
    force_vector_768: bool = True,
) -> tuple[str, int, str]:
    """Resolves embedding model for CLI onboarding (`seed-demo`, `ingest-docs`).

    Keeps `google/embeddinggemma-2` when cached locally or when an HF token is set;
    otherwise selects ungated Apache-2.0 `Qwen/Qwen3-Embedding-0.6B` (768d MRL by default so
    `vector(768)` columns and `idx_doc_chunks_halfvec_768` match losslessly).
    """
    from context_scout.retrieval.embedder import resolve_embedding_model_spec

    env_model = os.environ.get("SCOUT_EMBEDDING_MODEL_ID", "").strip()
    env_dim_raw = os.environ.get("SCOUT_EMBEDDING_DIMENSIONS", "").strip()
    model_id = (requested_model_id or env_model or DEFAULT_GOOGLE_EMBEDDING_MODEL).strip()
    explicit_dim = requested_dimensions
    if explicit_dim is None and env_dim_raw:
        explicit_dim = int(env_dim_raw)

    if (
        model_id == DEFAULT_GOOGLE_EMBEDDING_MODEL
        and not is_model_cached_locally(model_id)
        and not has_huggingface_token()
    ):
        model_id = DEFAULT_UNGATED_EMBEDDING_MODEL
        logger.info(
            "No HF_TOKEN detected and '%s' is not cached locally; "
            "selecting ungated Apache-2.0 '%s' (%dd MRL). "
            "Set SCOUT_EMBEDDING_MODEL_ID=%s after `hf auth login` to opt in.",
            DEFAULT_GOOGLE_EMBEDDING_MODEL,
            model_id,
            explicit_dim or DEFAULT_UNGATED_EMBEDDING_DIM,
            DEFAULT_GOOGLE_EMBEDDING_MODEL,
        )

    spec, native_dim = resolve_embedding_model_spec(model_id, requested_dimensions=explicit_dim)
    if explicit_dim is not None:
        resolved_dim = explicit_dim
    elif (
        force_vector_768
        and spec.supports_matryoshka
        and spec.max_dimensions >= EXPECTED_EMBEDDING_DIM
    ):
        resolved_dim = EXPECTED_EMBEDDING_DIM
    else:
        resolved_dim = native_dim
    return model_id, resolved_dim, derive_embedding_space_id(model_id, resolved_dim)


__all__ = [
    "DEFAULT_UNGATED_EMBEDDING_DIM",
    "DEFAULT_UNGATED_EMBEDDING_MODEL",
    "derive_embedding_space_id",
    "has_huggingface_token",
    "is_model_cached_locally",
    "resolve_onboarding_embedding_model",
]
