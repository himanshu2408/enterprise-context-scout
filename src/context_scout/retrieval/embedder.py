"""Pluggable EmbeddingProviderSPI keeping google/embeddinggemma-2 (768d MRL) as local default.

Supports:
1. Local SentenceTransformers (`google/embeddinggemma-2` 768d Matryoshka default,
   `Qwen/Qwen3-Embedding-0.6B/4B/8B` MRL, `BAAI/bge-m3` 1024d) on Apple Silicon MPS / CUDA / CPU.
2. Self-hosted `vLLM --task embed` and Hugging Face `TEI` (`/v1/embeddings` & `/embed`).
3. Optional keyless GCP Vertex AI (`google.genai.Client(vertexai=True)` via ADC) when
   `allow_external_cloud_egress=True` and EU residency policy permit.
4. Strict zero-norm / NaN rejection and Matryoshka (MRL) L2 re-normalization.
"""

from __future__ import annotations

import fnmatch
import logging
import math
import os
import re
import threading
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Final, Protocol, runtime_checkable

import httpx

from context_scout.config import (
    ModelGovernancePolicy,
    ScoutSettings,
    validate_vertex_location,
)
from context_scout.retrieval.onboarding_embedder import (
    DEFAULT_UNGATED_EMBEDDING_DIM as DEFAULT_UNGATED_EMBEDDING_DIM,
)
from context_scout.retrieval.onboarding_embedder import (
    DEFAULT_UNGATED_EMBEDDING_MODEL as DEFAULT_UNGATED_EMBEDDING_MODEL,
)
from context_scout.retrieval.onboarding_embedder import (
    derive_embedding_space_id as derive_embedding_space_id,
)
from context_scout.retrieval.onboarding_embedder import (
    has_huggingface_token as has_huggingface_token,
)
from context_scout.retrieval.onboarding_embedder import (
    is_model_cached_locally as is_model_cached_locally,
)
from context_scout.retrieval.onboarding_embedder import (
    resolve_onboarding_embedding_model as resolve_onboarding_embedding_model,
)
from context_scout.retrieval.rerank_utils import gpu_lock_for_device

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer

logger = logging.getLogger(__name__)

DEFAULT_GOOGLE_EMBEDDING_MODEL: Final[str] = "google/embeddinggemma-2"
DEFAULT_EMBEDDING_SPACE_ID: Final[str] = "embeddinggemma-2-768"
EXPECTED_EMBEDDING_DIM: Final[int] = 768


_ZERO_NORM_EPSILON: Final[float] = 1e-9
FORBIDDEN_TEST_HASH_ENVS: Final[frozenset[str]] = frozenset({"production", "prod", "staging", "qa"})


def is_test_hash_embeddings_enabled(environment: str | None = None) -> bool:
    """Returns True iff test hash-embedding bypass is explicitly enabled outside protected envs.

    Fails closed by raising ``RuntimeError`` when ``SCOUT_USE_HASH_EMBEDDINGS_FOR_TESTS=1`` is
    set in ``production``, ``prod``, ``staging``, or ``qa``.
    """
    if os.environ.get("SCOUT_USE_HASH_EMBEDDINGS_FOR_TESTS", "").strip() != "1":
        return False
    env_name = (
        (
            environment
            or os.environ.get("SCOUT_ENVIRONMENT")
            or os.environ.get("ENVIRONMENT")
            or os.environ.get("APP_ENV")
            or "development"
        )
        .strip()
        .lower()
    )
    if env_name in FORBIDDEN_TEST_HASH_ENVS:
        raise RuntimeError(
            f"SCOUT_USE_HASH_EMBEDDINGS_FOR_TESTS=1 is strictly prohibited when running "
            f"in protected environment {env_name!r}."
        )
    return True


_TORCH_EMBED_LOCK: Final[threading.Lock] = threading.Lock()
_EMBEDDER_MODEL_CACHE: dict[tuple[str, str], SentenceTransformer] = {}
_TEXT_VECTOR_CACHE_LOCK: Final[threading.Lock] = threading.Lock()
_TEXT_VECTOR_CACHE: dict[tuple[str, int, bool, str], list[float]] = {}
_PROVIDER_CACHE_LOCK: Final[threading.Lock] = threading.Lock()
_SHARED_LOCAL_PROVIDERS: dict[tuple[str, int, str], LocalSemanticEmbedder] = {}
_TITLED_GEMMA_PREFIX_RE: Final[re.Pattern[str]] = re.compile(
    r"^title:\s*[^\n]*?\s*\|\s*text:\s*",
    re.IGNORECASE,
)


def format_embeddinggemma_titled_document(doc_title: str | None, text: str) -> str:
    """Formats a document chunk with EmbeddingGemma's explicit `title: {title} | text: ` prefix."""
    clean_title = " ".join(str(doc_title or "").split()) or "none"
    return f"title: {clean_title} | text: {text}"


def _is_titled_embeddinggemma_input(text: str) -> bool:
    return bool(_TITLED_GEMMA_PREFIX_RE.match(text))


def clear_local_embedder_caches() -> None:
    """Clears in-process SentenceTransformer model, provider, and text-vector caches."""
    with _TORCH_EMBED_LOCK:
        _EMBEDDER_MODEL_CACHE.clear()
    with _TEXT_VECTOR_CACHE_LOCK:
        _TEXT_VECTOR_CACHE.clear()
    with _PROVIDER_CACHE_LOCK:
        _SHARED_LOCAL_PROVIDERS.clear()


@dataclass(frozen=True)
class EmbeddingModelSpec:
    """Metadata describing an approved embedding model's dimensions and Matryoshka support."""

    pattern: str
    family: str
    native_dimensions: int
    max_dimensions: int
    supports_matryoshka: bool
    query_instruction_prefix: str | None = None
    query_prompt_name: str | None = None


_QWEN3_DEFAULT_QUERY_INSTRUCTION: Final[str] = (
    "Instruct: Given a search query, retrieve relevant passages that answer the query\nQuery: "
)
_QWEN3_WORKPLACE_QUERY_INSTRUCTION: Final[str] = (
    "Instruct: Given an enterprise workplace question across emails, chats, tickets, wikis, "
    "and documents, retrieve relevant passages that answer the question\nQuery: "
)

EMBEDDING_MODEL_CATALOG: Final[tuple[EmbeddingModelSpec, ...]] = (
    EmbeddingModelSpec(
        pattern="google/embeddinggemma-2*",
        family="embeddinggemma-2",
        native_dimensions=768,
        max_dimensions=768,
        supports_matryoshka=True,
        query_prompt_name="query",
    ),
    EmbeddingModelSpec(
        pattern="Qwen/Qwen3-Embedding-0.6B*",
        family="Qwen3-Embedding",
        native_dimensions=1024,
        max_dimensions=1024,
        supports_matryoshka=True,
        query_instruction_prefix=_QWEN3_DEFAULT_QUERY_INSTRUCTION,
        query_prompt_name="query",
    ),
    EmbeddingModelSpec(
        pattern="Octen/Octen-Embedding-0.6B*",
        family="Octen-Embedding",
        native_dimensions=1024,
        max_dimensions=1024,
        supports_matryoshka=False,
        query_instruction_prefix=(
            "Instruct: Given a web search query, retrieve relevant passages that answer "
            "the query\nQuery:"
        ),
        query_prompt_name="query",
    ),
    EmbeddingModelSpec(
        pattern="microsoft/harrier-oss-v1-0.6b*",
        family="harrier-oss",
        native_dimensions=1024,
        max_dimensions=1024,
        supports_matryoshka=False,
        query_instruction_prefix=(
            "Instruct: Given a web search query, retrieve relevant passages that answer "
            "the query\nQuery: "
        ),
        query_prompt_name="web_search_query",
    ),
    EmbeddingModelSpec(
        pattern="Qwen/Qwen3-Embedding-4B*",
        family="Qwen3-Embedding",
        native_dimensions=2560,
        max_dimensions=2560,
        supports_matryoshka=True,
        query_instruction_prefix=_QWEN3_DEFAULT_QUERY_INSTRUCTION,
    ),
    EmbeddingModelSpec(
        pattern="Qwen/Qwen3-Embedding-8B*",
        family="Qwen3-Embedding",
        native_dimensions=4096,
        max_dimensions=4096,
        supports_matryoshka=True,
        query_instruction_prefix=_QWEN3_DEFAULT_QUERY_INSTRUCTION,
    ),
    EmbeddingModelSpec(
        pattern="Qwen/Qwen3-Embedding-*",
        family="Qwen3-Embedding",
        native_dimensions=1024,
        max_dimensions=4096,
        supports_matryoshka=True,
        query_instruction_prefix=_QWEN3_DEFAULT_QUERY_INSTRUCTION,
    ),
    EmbeddingModelSpec(
        pattern="BAAI/bge-m3*",
        family="BAAI/bge-m3",
        native_dimensions=1024,
        max_dimensions=1024,
        supports_matryoshka=False,
    ),
    EmbeddingModelSpec(
        pattern="gemini-embedding-*",
        family="gemini-embedding",
        native_dimensions=768,
        max_dimensions=3072,
        supports_matryoshka=True,
    ),
)


def resolve_embedding_model_spec(
    model_id: str,
    requested_dimensions: int | None = None,
) -> tuple[EmbeddingModelSpec, int]:
    """Resolves model catalog metadata and validates target embedding dimensions."""
    cleaned = model_id.strip()
    cleaned_lower = cleaned.lower()
    matched: EmbeddingModelSpec | None = None
    for spec in EMBEDDING_MODEL_CATALOG:
        if fnmatch.fnmatchcase(cleaned_lower, spec.pattern.lower()):
            matched = spec
            break
    if matched is None:
        matched = EmbeddingModelSpec(
            pattern=cleaned,
            family="custom",
            native_dimensions=requested_dimensions or EXPECTED_EMBEDDING_DIM,
            max_dimensions=max(requested_dimensions or EXPECTED_EMBEDDING_DIM, 4096),
            supports_matryoshka=True,
        )

    target_dim = (
        requested_dimensions if requested_dimensions is not None else matched.native_dimensions
    )
    if target_dim < 128 or target_dim > 4096:
        raise ValueError(
            f"Embedding dimensions must be between 128 and 4096; got {target_dim} for '{cleaned}'."
        )
    if target_dim > matched.max_dimensions:
        raise ValueError(
            f"Requested dimensions ({target_dim}) exceed maximum ({matched.max_dimensions}) "
            f"for model '{cleaned}'."
        )
    if not matched.supports_matryoshka and target_dim != matched.native_dimensions:
        raise ValueError(
            f"Model '{cleaned}' does not support Matryoshka dimension truncation; "
            f"expected native {matched.native_dimensions}d, got {target_dim}d."
        )
    return matched, target_dim


def validate_non_zero_embedding(
    vec: Sequence[float],
    *,
    expected_dim: int | None = None,
) -> list[float]:
    """Validates that a vector is non-empty, finite, matches expected_dim, and has non-zero norm."""
    if not vec:
        raise ValueError("Embedding vector cannot be empty.")
    float_list = [float(v) for v in vec]
    if expected_dim is not None and len(float_list) != expected_dim:
        raise ValueError(
            f"Embedding dimension mismatch: expected {expected_dim}, got {len(float_list)}."
        )
    if any(not math.isfinite(x) for x in float_list):
        raise ValueError("Embedding vector contains NaN or infinite values.")
    norm_sq = sum(x * x for x in float_list)
    if norm_sq <= _ZERO_NORM_EPSILON:
        raise ValueError("Zero-norm embedding vector ([0.0]*D) is prohibited.")
    return float_list


def normalize_embedding(
    vec: Sequence[float],
    *,
    target_dim: int | None = None,
    supports_matryoshka: bool = True,
) -> list[float]:
    """Applies Matryoshka slicing and L2 unit normalization, failing closed on zero norm."""
    if not vec:
        raise ValueError("Embedding vector cannot be empty.")
    float_list = [float(v) for v in vec]
    if any(not math.isfinite(x) for x in float_list):
        raise ValueError("Embedding vector contains NaN or infinite values.")

    if target_dim is not None:
        if len(float_list) > target_dim:
            if not supports_matryoshka:
                raise ValueError(
                    f"Cannot truncate non-Matryoshka vector from "
                    f"{len(float_list)}d to {target_dim}d."
                )
            float_list = float_list[:target_dim]
        elif len(float_list) < target_dim:
            raise ValueError(
                f"Embedding vector length ({len(float_list)}) is smaller "
                f"than target_dim ({target_dim})."
            )

    norm = math.sqrt(sum(x * x for x in float_list))
    if norm <= _ZERO_NORM_EPSILON:
        raise ValueError("Zero-norm embedding vector ([0.0]*D) is prohibited.")
    normalized = [round(x / norm, 6) for x in float_list]
    if sum(x * x for x in normalized) <= _ZERO_NORM_EPSILON:
        raise ValueError("Normalized embedding vector collapsed to zero norm.")
    return normalized


@runtime_checkable
class EmbeddingProviderSPI(Protocol):
    """Protocol for local, self-hosted (vLLM/TEI), and cloud-gated embedding providers."""

    @property
    def model_id(self) -> str: ...

    @property
    def dimensions(self) -> int: ...

    @property
    def provider_name(self) -> str: ...

    @property
    def supports_matryoshka(self) -> bool: ...

    def embed_text(self, text: str, is_query: bool = False) -> list[float]: ...

    def embed_batch(
        self,
        texts: list[str],
        is_query: bool = False,
        batch_size: int = 32,
    ) -> list[list[float]]: ...

    def embed_documents(self, texts: list[str], batch_size: int = 32) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


def resolve_torch_device(settings: ScoutSettings | None = None) -> str:
    """Selects embedding torch device, honoring ScoutSettings.embedding_device & MLX lock."""
    cfg = settings or ScoutSettings()
    explicit = cfg.embedding_device.strip().lower()
    if explicit == "cpu":
        return "cpu"
    if explicit in ("mps", "cuda"):
        try:
            import torch

            if (
                explicit == "mps"
                and torch.backends.mps.is_available()
                and torch.backends.mps.is_built()
            ):
                return "mps"
            if explicit == "cuda" and torch.cuda.is_available():
                return "cuda"
        except ImportError as exc:
            logger.debug(
                "torch unavailable for requested device '%s' (%s); falling back to CPU",
                explicit,
                type(exc).__name__,
            )
        return "cpu"

    try:
        import torch

        if torch.cuda.is_available():
            return "cuda"
        if torch.backends.mps.is_available() and torch.backends.mps.is_built():
            return "mps"
    except ImportError as exc:
        logger.debug(
            "torch unavailable for device probe (%s); falling back to CPU",
            type(exc).__name__,
        )
    return "cpu"


class LocalSemanticEmbedder:
    """Local SentenceTransformers EmbeddingProviderSPI (`google/embeddinggemma-2` default)."""

    def __init__(
        self,
        model_id: str | None = None,
        device: str | None = None,
        settings: ScoutSettings | None = None,
        allow_deterministic_fallback: bool = False,
        *,
        dimensions: int | None = None,
        policy: ModelGovernancePolicy | None = None,
    ) -> None:
        is_test_hash_embeddings_enabled()
        self.settings = settings or ScoutSettings()
        is_test_hash_embeddings_enabled(getattr(self.settings, "environment", None))
        gov = policy or ModelGovernancePolicy.default()
        raw_id = model_id or self.settings.embedding_model_id or DEFAULT_GOOGLE_EMBEDDING_MODEL
        self._model_id = gov.validate_local_model_id(raw_id)
        explicit_settings_dim = (
            settings is not None and "embedding_dimensions" in self.settings.model_fields_set
        )
        req_dim = (
            dimensions
            if dimensions is not None
            else (
                self.settings.embedding_dimensions
                if (model_id is None or explicit_settings_dim)
                else None
            )
        )
        spec, resolved_dim = resolve_embedding_model_spec(
            self._model_id,
            requested_dimensions=req_dim,
        )
        self._spec = spec
        self._dimensions = resolved_dim
        self.device = device or resolve_torch_device()
        self.allow_deterministic_fallback = allow_deterministic_fallback
        self._model: SentenceTransformer | None = None
        self._lock: threading.Lock = _TORCH_EMBED_LOCK

    @property
    def model_id(self) -> str:
        return self._model_id

    @property
    def dimensions(self) -> int:
        return self._dimensions

    @property
    def provider_name(self) -> str:
        return "sentence-transformers"

    @property
    def supports_matryoshka(self) -> bool:
        return self._spec.supports_matryoshka

    def _preferred_torch_dtype(self, torch_mod: Any) -> Any:
        if self.device == "mps" and self._spec.family == "embeddinggemma-2":
            return torch_mod.float16
        if self.device in ("mps", "cuda"):
            return torch_mod.bfloat16
        return torch_mod.float32

    def _load_model(self) -> SentenceTransformer:
        """Lazy-loads SentenceTransformer model onto designated device under lock."""
        with self._lock:
            if self._model is not None:
                return self._model
            cache_key = (self._model_id, self.device)
            cached = _EMBEDDER_MODEL_CACHE.get(cache_key)
            if cached is not None:
                self._model = cached
                return cached

            try:
                import torch
                from sentence_transformers import SentenceTransformer

                torch_dtype = self._preferred_torch_dtype(torch)
                logger.info(
                    "Loading semantic embedding model '%s' (%dd) on device '%s'...",
                    self._model_id,
                    self._dimensions,
                    self.device,
                )
                model_kwargs: dict[str, Any] = {
                    "torch_dtype": torch_dtype,
                }
                try:
                    loaded_model = SentenceTransformer(
                        self._model_id,
                        device="cpu",
                        model_kwargs=model_kwargs,
                        trust_remote_code=False,
                        local_files_only=True,
                    )
                except Exception as exc:
                    logger.debug(
                        "Local SentenceTransformer cache miss for %s (%s): %s; trying remote",
                        self._model_id,
                        type(exc).__name__,
                        exc,
                    )
                    loaded_model = SentenceTransformer(
                        self._model_id,
                        device="cpu",
                        model_kwargs=model_kwargs,
                        trust_remote_code=False,
                    )
                if self.device in ("mps", "cuda"):
                    with gpu_lock_for_device(self.device):
                        loaded_model.to(self.device)
                self._model = loaded_model
                if hasattr(self._model, "max_seq_length"):
                    self._model.max_seq_length = 2048
                _EMBEDDER_MODEL_CACHE[cache_key] = self._model
                return self._model
            except Exception as err:
                hint = ""
                if self._model_id == DEFAULT_GOOGLE_EMBEDDING_MODEL and not has_huggingface_token():
                    hint = (
                        f" Hint: '{self._model_id}' is license-gated on Hugging Face. "
                        f"Either run `hf auth login` / set HF_TOKEN, or switch to the ungated "
                        f"Apache-2.0 default by setting "
                        f"SCOUT_EMBEDDING_MODEL_ID={DEFAULT_UNGATED_EMBEDDING_MODEL} and "
                        f"SCOUT_EMBEDDING_DIMENSIONS={DEFAULT_UNGATED_EMBEDDING_DIM}."
                    )
                raise RuntimeError(
                    f"Unable to initialize embedding model '{self._model_id}' "
                    f"on {self.device}: {err}.{hint}"
                ) from err

    def embed_text(self, text: str, is_query: bool = False) -> list[float]:
        """Encodes a single text string into an L2-normalized float vector."""
        return self.embed_batch([text], is_query=is_query)[0]

    def embed_query(self, text: str) -> list[float]:
        """Encodes a search query string into an L2-normalized float vector."""
        return self.embed_text(text, is_query=True)

    def embed_documents(
        self,
        texts: list[str],
        batch_size: int = 32,
        *,
        doc_titles: Sequence[str | None] | None = None,
    ) -> list[list[float]]:
        """Encodes document chunks/symbols into L2-normalized float vectors."""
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
        batch_size: int = 32,
        *,
        doc_titles: Sequence[str | None] | None = None,
    ) -> list[list[float]]:
        """Encodes a batch of texts into L2-normalized float vectors."""
        if not texts:
            return []

        if doc_titles is not None:
            if len(doc_titles) != len(texts):
                raise ValueError(
                    f"doc_titles length ({len(doc_titles)}) must match texts length ({len(texts)})."
                )
            if not is_query and self._spec.family == "embeddinggemma-2":
                cleaned = [
                    (
                        t.strip()[:6000] or " "
                        if _is_titled_embeddinggemma_input(t.strip())
                        else format_embeddinggemma_titled_document(title, t.strip()[:5800] or " ")[
                            :6000
                        ]
                    )
                    for t, title in zip(texts, doc_titles, strict=True)
                ]
            else:
                cleaned = [
                    (
                        f"Title: {' '.join(str(title).split())}\n{t.strip()[:5800] or ' '}"[:6000]
                        if (not is_query and title and not t.strip().startswith("Title: "))
                        else (t.strip()[:6000] or " ")
                    )
                    for t, title in zip(texts, doc_titles, strict=True)
                ]
        else:
            cleaned = [t.strip()[:6000] or " " for t in texts]
        results: list[list[float] | None] = [None] * len(cleaned)
        missing_indices: list[int] = []
        missing_texts: list[str] = []

        with _TEXT_VECTOR_CACHE_LOCK:
            for idx, txt in enumerate(cleaned):
                cache_key = (self._model_id, self._dimensions, is_query, txt)
                cached_vec = _TEXT_VECTOR_CACHE.get(cache_key)
                if cached_vec is not None:
                    results[idx] = list(cached_vec)
                else:
                    missing_indices.append(idx)
                    missing_texts.append(txt)

        if not missing_texts:
            return [r for r in results if r is not None]

        model = self._load_model()
        import torch

        encode_inputs = list(missing_texts)
        has_prompts = bool(hasattr(model, "prompts") and model.prompts)
        has_titled_gemma_inputs = (
            not is_query
            and self._spec.family == "embeddinggemma-2"
            and any(_is_titled_embeddinggemma_input(t) for t in encode_inputs)
        )
        if has_titled_gemma_inputs:
            encode_inputs = [
                t
                if _is_titled_embeddinggemma_input(t)
                else format_embeddinggemma_titled_document(None, t)
                for t in encode_inputs
            ]

        is_gemma_mps = self.device == "mps" and self._spec.family == "embeddinggemma-2"
        eff_batch_size = max(1, min(batch_size, 16)) if is_gemma_mps else max(1, batch_size)

        with gpu_lock_for_device(self.device), self._lock:
            kwargs: dict[str, Any] = {
                "batch_size": eff_batch_size,
                "normalize_embeddings": True,
                "show_progress_bar": False,
            }
            if has_titled_gemma_inputs:
                # Prevent SentenceTransformer from prepending prompts["document"].
                kwargs["prompt"] = ""
            elif has_prompts and model.prompts:
                if is_query:
                    preferred_q_prompt = self._spec.query_prompt_name or "query"
                    if (
                        self._spec.family == "Qwen3-Embedding"
                        and self._spec.query_instruction_prefix
                    ):
                        encode_inputs = [
                            f"{self._spec.query_instruction_prefix}{t}" for t in encode_inputs
                        ]
                        kwargs["prompt"] = ""
                    elif preferred_q_prompt in model.prompts:
                        kwargs["prompt_name"] = preferred_q_prompt
                    elif "query" in model.prompts:
                        kwargs["prompt_name"] = "query"
                    elif self._spec.query_instruction_prefix:
                        encode_inputs = [
                            f"{self._spec.query_instruction_prefix}{t}" for t in encode_inputs
                        ]
                        kwargs["prompt"] = ""
                elif "document" in model.prompts:
                    kwargs["prompt_name"] = "document"
            elif is_query and self._spec.query_instruction_prefix:
                encode_inputs = [f"{self._spec.query_instruction_prefix}{t}" for t in encode_inputs]

            def _encode_slice(inputs_slice: list[str], enc_kwargs: dict[str, Any]) -> list[Any]:
                if not is_gemma_mps or len(inputs_slice) <= 1:
                    return list(model.encode(inputs_slice, **enc_kwargs))
                macro_bs = 2048
                out_vecs: list[Any] = [None] * len(inputs_slice)
                for m_start in range(0, len(inputs_slice), macro_bs):
                    m_end = min(len(inputs_slice), m_start + macro_bs)
                    sub = inputs_slice[m_start:m_end]
                    order = sorted(range(len(sub)), key=lambda i: len(sub[i]))
                    sorted_sub = [sub[i] for i in order]
                    sub_vecs = list(model.encode(sorted_sub, **enc_kwargs))
                    for pos, vec in zip(order, sub_vecs, strict=True):
                        out_vecs[m_start + pos] = vec
                    if torch.backends.mps.is_available():
                        torch.mps.empty_cache()
                return out_vecs

            try:
                raw_embeddings = _encode_slice(encode_inputs, kwargs)
            except Exception as err:
                last_err: Exception = err
                retry_succeeded = False
                if self.device == "mps" and torch.backends.mps.is_available():
                    torch.mps.empty_cache()
                    smaller_bs = max(1, min(eff_batch_size // 2, 8))
                    if smaller_bs < eff_batch_size:
                        retry_kwargs = dict(kwargs)
                        retry_kwargs["batch_size"] = smaller_bs
                        try:
                            raw_embeddings = _encode_slice(encode_inputs, retry_kwargs)
                        except Exception as retry_err:
                            logger.debug(
                                "MPS reduced-batch encode retry failed (%s): %s",
                                type(retry_err).__name__,
                                retry_err,
                            )
                            last_err = retry_err
                        else:
                            retry_succeeded = True
                if not retry_succeeded:
                    logger.warning(
                        "Encode on device '%s' failed (%s); retrying single batch on CPU float32",
                        self.device,
                        last_err,
                    )
                    orig_device = self.device
                    try:
                        if orig_device in ("mps", "cuda") and hasattr(model, "to"):
                            model.to("cpu", dtype=torch.float32)
                        cpu_kwargs = dict(kwargs)
                        cpu_kwargs["device"] = "cpu"
                        cpu_kwargs["batch_size"] = min(eff_batch_size, 8)
                        raw_embeddings = list(model.encode(encode_inputs, **cpu_kwargs))
                    finally:
                        if orig_device in ("mps", "cuda") and hasattr(model, "to"):
                            model.to(orig_device, dtype=self._preferred_torch_dtype(torch))
                        if orig_device == "mps" and torch.backends.mps.is_available():
                            torch.mps.empty_cache()

        with _TEXT_VECTOR_CACHE_LOCK:
            for m_idx, raw_vec in zip(missing_indices, raw_embeddings, strict=True):
                normalized = normalize_embedding(
                    [float(v) for v in raw_vec],
                    target_dim=self._dimensions,
                    supports_matryoshka=self._spec.supports_matryoshka,
                )
                results[m_idx] = normalized
                cache_key = (self._model_id, self._dimensions, is_query, cleaned[m_idx])
                if len(_TEXT_VECTOR_CACHE) < 16_384:
                    _TEXT_VECTOR_CACHE[cache_key] = list(normalized)

        return [r for r in results if r is not None]

    @staticmethod
    def cosine_similarity(u: list[float], v: list[float]) -> float:
        """Computes cosine similarity between two float vectors."""
        dot = sum(a * b for a, b in zip(u, v, strict=False))
        norm_u = math.sqrt(sum(a * a for a in u))
        norm_v = math.sqrt(sum(b * b for b in v))
        if norm_u == 0.0 or norm_v == 0.0:
            return 0.0
        return dot / (norm_u * norm_v)


SentenceTransformersEmbeddingProvider = LocalSemanticEmbedder


class OpenAICompatibleEmbeddingProvider:
    """EmbeddingProviderSPI for self-hosted `vLLM --task embed` and Hugging Face `TEI`."""

    def __init__(
        self,
        model_id: str = DEFAULT_GOOGLE_EMBEDDING_MODEL,
        *,
        endpoint_url: str = "http://127.0.0.1:8000/v1",
        dimensions: int | None = None,
        api_key: str | None = None,
        provider_mode: str = "vllm",
        http_client: httpx.Client | None = None,
        policy: ModelGovernancePolicy | None = None,
    ) -> None:
        gov = policy or ModelGovernancePolicy.default()
        self._model_id = gov.validate_local_model_id(model_id)
        spec, resolved_dim = resolve_embedding_model_spec(
            self._model_id,
            requested_dimensions=dimensions,
        )
        self._spec = spec
        self._dimensions = resolved_dim
        cleaned_mode = provider_mode.strip().lower()
        if cleaned_mode not in {"vllm", "tei", "openai_compatible"}:
            raise ValueError(f"Unsupported embedding provider_mode: {provider_mode!r}")
        self._provider_mode = cleaned_mode
        if not endpoint_url or not endpoint_url.strip():
            raise ValueError(
                "endpoint_url must be non-empty for OpenAICompatibleEmbeddingProvider."
            )
        self._endpoint_url = endpoint_url.strip().rstrip("/")
        self._api_key = api_key.strip() if api_key and api_key.strip() else None
        self._http_client = http_client or httpx.Client(timeout=30.0)

    @property
    def model_id(self) -> str:
        return self._model_id

    @property
    def dimensions(self) -> int:
        return self._dimensions

    @property
    def provider_name(self) -> str:
        return self._provider_mode

    @property
    def supports_matryoshka(self) -> bool:
        return self._spec.supports_matryoshka

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        return headers

    def embed_text(self, text: str, is_query: bool = False) -> list[float]:
        return self.embed_batch([text], is_query=is_query)[0]

    def embed_query(self, text: str) -> list[float]:
        return self.embed_text(text, is_query=True)

    def embed_documents(self, texts: list[str], batch_size: int = 32) -> list[list[float]]:
        return self.embed_batch(texts, is_query=False, batch_size=batch_size)

    def embed_batch(
        self,
        texts: list[str],
        is_query: bool = False,
        batch_size: int = 32,
    ) -> list[list[float]]:
        if not texts:
            return []
        cleaned = [t.strip()[:6000] or " " for t in texts]
        if is_query and self._spec.query_instruction_prefix:
            cleaned = [f"{self._spec.query_instruction_prefix}{t}" for t in cleaned]

        all_vectors: list[list[float]] = []
        step = max(1, batch_size)
        for start in range(0, len(cleaned), step):
            chunk = cleaned[start : start + step]
            if self._provider_mode == "tei" and not self._endpoint_url.endswith(
                ("/v1", "/embeddings")
            ):
                url = (
                    self._endpoint_url
                    if self._endpoint_url.endswith("/embed")
                    else f"{self._endpoint_url}/embed"
                )
                payload: dict[str, Any] = {
                    "inputs": chunk,
                    "normalize": True,
                    "truncate": True,
                }
                if self._spec.supports_matryoshka:
                    payload["dimensions"] = self._dimensions
            else:
                url = (
                    self._endpoint_url
                    if self._endpoint_url.endswith("/embeddings")
                    else f"{self._endpoint_url}/embeddings"
                )
                payload = {
                    "model": self._model_id,
                    "input": chunk,
                    "encoding_format": "float",
                }
                if self._spec.supports_matryoshka:
                    payload["dimensions"] = self._dimensions

            resp = self._http_client.post(url, json=payload, headers=self._headers())
            resp.raise_for_status()
            body = resp.json()
            raw_list: list[Sequence[float]] = []
            if isinstance(body, dict) and isinstance(body.get("data"), list):
                ordered = sorted(
                    body["data"],
                    key=lambda item: int(item.get("index", 0)) if isinstance(item, dict) else 0,
                )
                for item in ordered:
                    if isinstance(item, dict) and isinstance(item.get("embedding"), list):
                        raw_list.append(item["embedding"])
            elif isinstance(body, list):
                for item in body:
                    if isinstance(item, list):
                        raw_list.append(item)

            if len(raw_list) != len(chunk):
                raise RuntimeError(
                    f"Embedding endpoint {url} returned {len(raw_list)} "
                    f"vectors for batch of {len(chunk)}."
                )
            for raw_vec in raw_list:
                all_vectors.append(
                    normalize_embedding(
                        raw_vec,
                        target_dim=self._dimensions,
                        supports_matryoshka=self._spec.supports_matryoshka,
                    )
                )
        return all_vectors


class VertexAIEmbeddingProvider:
    """Optional keyless GCP Vertex AI EmbeddingProviderSPI (`vertexai=True` via ADC).

    Strictly enforces:
    1. `ModelGovernancePolicy` (`allow_external_cloud_egress=True` required; blocks retired
       `text-embedding-004`).
    2. GDPR EU data residency (`validate_vertex_location`, default `europe-west3`).
    3. Keyless Application Default Credentials (`vertexai=True`, zero static API keys).
    """

    def __init__(
        self,
        model_id: str = "gemini-embedding-001",
        *,
        project: str | None = None,
        location: str = "europe-west3",
        dimensions: int = EXPECTED_EMBEDDING_DIM,
        allow_non_eu_regions: bool = False,
        allow_uk_ch_adequacy_regions: bool = False,
        settings: ScoutSettings | None = None,
        policy: ModelGovernancePolicy | None = None,
        genai_client: Any | None = None,
    ) -> None:
        cfg = settings or ScoutSettings()
        allow_egress = bool(
            policy.allow_external_cloud_egress
            if policy is not None
            else cfg.allow_external_cloud_egress
        )
        gov = policy or ModelGovernancePolicy.from_registry_file(
            allow_external_cloud_egress=allow_egress
        )
        cleaned_model = model_id.strip()
        if gov.is_blocked_model(cleaned_model):
            raise ValueError(f"Prohibited or retired model ID '{model_id}'.")
        if not gov.allow_external_cloud_egress:
            raise PermissionError(
                f"Vertex AI embedding provider for '{model_id}' requires external cloud egress, "
                "which is blocked by ModelGovernancePolicy (allow_external_cloud_egress=False)."
            )
        gov.validate_model_id(
            cleaned_model,
            allow_cloud_handoff=True,
            enforce_egress_gate=True,
        )
        self._location = validate_vertex_location(
            location or cfg.gcp_location,
            allow_non_eu=allow_non_eu_regions or cfg.allow_non_eu_regions,
            allow_uk_ch_adequacy_regions=(
                allow_uk_ch_adequacy_regions or cfg.allow_uk_ch_adequacy_regions
            ),
        )
        self._project = (project or cfg.gcp_project or "").strip() or None
        spec, resolved_dim = resolve_embedding_model_spec(
            cleaned_model,
            requested_dimensions=dimensions,
        )
        self._model_id = cleaned_model
        self._spec = spec
        self._dimensions = resolved_dim
        self._client = genai_client

    @property
    def model_id(self) -> str:
        return self._model_id

    @property
    def dimensions(self) -> int:
        return self._dimensions

    @property
    def provider_name(self) -> str:
        return "vertex_ai"

    @property
    def supports_matryoshka(self) -> bool:
        return self._spec.supports_matryoshka

    @property
    def location(self) -> str:
        return self._location

    def _get_client(self) -> Any:
        if self._client is not None:
            return self._client
        from google import genai

        self._client = genai.Client(
            vertexai=True,
            project=self._project,
            location=self._location,
        )
        return self._client

    def embed_text(self, text: str, is_query: bool = False) -> list[float]:
        return self.embed_batch([text], is_query=is_query)[0]

    def embed_query(self, text: str) -> list[float]:
        return self.embed_text(text, is_query=True)

    def embed_documents(self, texts: list[str], batch_size: int = 32) -> list[list[float]]:
        return self.embed_batch(texts, is_query=False, batch_size=batch_size)

    def embed_batch(
        self,
        texts: list[str],
        is_query: bool = False,
        batch_size: int = 32,
    ) -> list[list[float]]:
        if not texts:
            return []
        cleaned = [t.strip()[:6000] or " " for t in texts]
        client = self._get_client()
        task_type = "RETRIEVAL_QUERY" if is_query else "RETRIEVAL_DOCUMENT"
        all_vectors: list[list[float]] = []
        step = max(1, batch_size)
        for start in range(0, len(cleaned), step):
            chunk = cleaned[start : start + step]
            resp = client.models.embed_content(
                model=self._model_id,
                contents=chunk,
                config={
                    "task_type": task_type,
                    "output_dimensionality": self._dimensions,
                },
            )
            embeddings = getattr(resp, "embeddings", None) or []
            if len(embeddings) != len(chunk):
                raise RuntimeError(
                    f"Vertex AI embed_content returned {len(embeddings)} "
                    f"embeddings for batch of {len(chunk)}."
                )
            for emb_obj in embeddings:
                vals = getattr(emb_obj, "values", None)
                if vals is None and isinstance(emb_obj, dict):
                    vals = emb_obj.get("values")
                if not isinstance(vals, Sequence):
                    raise ValueError("Vertex AI embedding response missing numeric 'values'.")
                all_vectors.append(
                    normalize_embedding(
                        [float(x) for x in vals],
                        target_dim=self._dimensions,
                        supports_matryoshka=self._spec.supports_matryoshka,
                    )
                )
        return all_vectors


def get_embedding_provider(
    settings: ScoutSettings | None = None,
    *,
    provider_backend: str | None = None,
    model_id: str | None = None,
    dimensions: int | None = None,
    device: str | None = None,
    endpoint_url: str | None = None,
    http_client: httpx.Client | None = None,
    genai_client: Any | None = None,
    policy: ModelGovernancePolicy | None = None,
) -> EmbeddingProviderSPI:
    """Resolves the configured EmbeddingProviderSPI (`google/embeddinggemma-2` local default)."""
    is_test_hash_embeddings_enabled()
    cfg = settings or ScoutSettings()
    is_test_hash_embeddings_enabled(getattr(cfg, "environment", None))
    backend = (
        (provider_backend or cfg.embedding_provider or "sentence-transformers").strip().lower()
    )
    resolved_model = model_id or cfg.embedding_model_id or DEFAULT_GOOGLE_EMBEDDING_MODEL
    explicit_settings_dim = settings is not None and "embedding_dimensions" in cfg.model_fields_set
    req_dim = (
        dimensions
        if dimensions is not None
        else (cfg.embedding_dimensions if (model_id is None or explicit_settings_dim) else None)
    )
    _, resolved_dim = resolve_embedding_model_spec(resolved_model, requested_dimensions=req_dim)

    if backend in {"mlx", "mlx_fast"}:
        from context_scout.retrieval.mlx_fast_embedder import MLXFastEmbedder

        return MLXFastEmbedder(
            model_id=resolved_model,
            dimensions=resolved_dim,
            settings=cfg,
            policy=policy,
        )

    if backend in {"sentence-transformers", "local", "st"}:
        resolved_device = device or resolve_torch_device()
        cache_key = (resolved_model, resolved_dim, resolved_device)
        if policy is None:
            with _PROVIDER_CACHE_LOCK:
                cached = _SHARED_LOCAL_PROVIDERS.get(cache_key)
                if cached is not None:
                    return cached
                instance = LocalSemanticEmbedder(
                    model_id=resolved_model,
                    device=resolved_device,
                    settings=cfg,
                    dimensions=resolved_dim,
                )
                _SHARED_LOCAL_PROVIDERS[cache_key] = instance
                return instance
        return LocalSemanticEmbedder(
            model_id=resolved_model,
            device=resolved_device,
            settings=cfg,
            dimensions=resolved_dim,
            policy=policy,
        )

    if backend in {"vllm", "tei", "openai_compatible"}:
        target_endpoint = endpoint_url or cfg.embedding_endpoint_url or cfg.local_mlx_endpoint
        return OpenAICompatibleEmbeddingProvider(
            model_id=resolved_model,
            endpoint_url=target_endpoint,
            dimensions=resolved_dim,
            api_key=cfg.embedding_api_key,
            provider_mode=backend,
            http_client=http_client,
            policy=policy,
        )

    if backend in {"vertex_ai", "vertex", "gcp_vertex"}:
        return VertexAIEmbeddingProvider(
            model_id=resolved_model,
            project=cfg.gcp_project,
            location=cfg.gcp_location,
            dimensions=resolved_dim,
            allow_non_eu_regions=cfg.allow_non_eu_regions,
            allow_uk_ch_adequacy_regions=cfg.allow_uk_ch_adequacy_regions,
            settings=cfg,
            policy=policy,
            genai_client=genai_client,
        )

    raise ValueError(f"Unsupported embedding provider backend: {backend!r}")
