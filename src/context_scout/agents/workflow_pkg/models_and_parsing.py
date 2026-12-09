"""ADK optional bindings, MLX cache management, domain resolution, and Gemma-4 parsers."""

from __future__ import annotations

import asyncio
import concurrent.futures
import contextvars
import hashlib
import json
import logging
import re
import uuid
from collections import OrderedDict
from collections.abc import Callable, Coroutine, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Final, Literal, TypeVar

from pydantic import ValidationError

from context_scout.agents.mlx_process_cache import (
    MAX_LOADED_MLX_MODELS as MAX_LOADED_MLX_MODELS,
)
from context_scout.agents.mlx_process_cache import (
    clear_all_process_mlx_caches,
    get_process_mlx_cache,
    release_metal_memory_cache,
)
from context_scout.agents.preflight_gate import (
    PROMPT_STOPWORDS,
    BoundGraphRepository,
)
from context_scout.db.repositories import (
    ASTSymbolRecord,
    CodeFileRecord,
    DocChunkRecord,
)
from context_scout.plugins.registry import PluginRegistry
from context_scout.schemas.contracts import (
    CodeSlicePointer,
    DomainKnowledgeBrief,
    InsufficientContextDiagnostic,
    PrincipalContext,
    parse_domain_knowledge_brief_json,
)

logger = logging.getLogger(__name__)

# Google ADK 2.x Workflow integration (>= 2.12.0)
try:
    from google.adk import Context as _ADKContext
    from google.adk import Runner as _ADKRunner
    from google.adk import Workflow as _ADKWorkflow
    from google.adk.sessions import InMemorySessionService as _ADKInMemorySessionService
    from google.adk.workflow import JoinNode as _ADKJoinNode
    from google.genai import types as _genai_types

    ADKContext: Any = _ADKContext
    ADKRunner: Any = _ADKRunner
    ADKWorkflow: Any = _ADKWorkflow
    ADKInMemorySessionService: Any = _ADKInMemorySessionService
    ADKJoinNode: Any = _ADKJoinNode
    genai_types: Any = _genai_types
    HAS_GOOGLE_ADK = True
except ImportError as exc:
    HAS_GOOGLE_ADK = False
    ADKWorkflow = Any
    ADKContext = Any
    ADKRunner = Any
    ADKInMemorySessionService = Any
    ADKJoinNode = Any
    genai_types = Any
    logging.getLogger(__name__).debug(
        "google.adk not installed; using built-in workflow DAG (%s)",
        type(exc).__name__,
    )


_T_CORO = TypeVar("_T_CORO")


def _run_coro_sync(coro: Coroutine[Any, Any, _T_CORO]) -> _T_CORO:
    """Runs an async coroutine safely from synchronous code, even inside a running event loop."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    ctx = contextvars.copy_context()
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(ctx.run, asyncio.run, coro).result()


_CLIENT_ACTIVE_DOMAINS: Final[contextvars.ContextVar[dict[int, str] | None]] = (
    contextvars.ContextVar("_client_active_domains", default=None)
)
_CLIENT_LAST_CHUNKS_FED: Final[contextvars.ContextVar[dict[int, int] | None]] = (
    contextvars.ContextVar("_client_last_chunks_fed", default=None)
)
_CLIENT_GPU_DEGRADED: Final[contextvars.ContextVar[dict[int, str] | None]] = contextvars.ContextVar(
    "_client_gpu_degraded", default=None
)


def _resolve_default_domain(domain_id: str | None, role: str = "code") -> str:
    """Resolves a domain ID when omitted, consulting registered domain plugins."""
    if domain_id:
        return domain_id
    plugin = PluginRegistry.get_primary_domain_plugin()
    if plugin is not None:
        return plugin.get_role_domain_ids().get(role, plugin.domain_id)
    return "default"


def _resolve_role_domains() -> tuple[str, str, str]:
    """Returns (code_domain_id, research_domain_id, federated_domain_id) from active plugin."""
    plugin = PluginRegistry.get_primary_domain_plugin()
    if plugin is not None:
        roles = plugin.get_role_domain_ids()
        return (
            roles.get("code", "default"),
            roles.get("research", plugin.domain_id),
            roles.get("federated", "federated"),
        )
    return ("default", "default", "federated")


DEFAULT_LOCAL_GEMMA_MODEL: Final[str] = "google/gemma-4-26B-A4B-it"
MAX_SAFE_KV_SIZE: Final[int] = 32_768  # Apple M5 Pro 48GB unified memory cap (HW-01)
SpeedTier = Literal["accurate", "fast"]
ACCURATE_MLX_MODEL_ID: Final[str] = "mlx-community/Qwen3.8-27B-4bit"
FAST_MLX_MODEL_ID: Final[str] = "mlx-community/gemma-4-26b-a4b-it-4bit"
TenantKVCacheKey = tuple[str, str, str, str, str, str]


def build_tenant_kv_cache_key(
    principal: Any,
    domain_id: str | None,
    session_id: str | None,
    mlx_model_id: str,
    adapter_path: str | None = None,
) -> TenantKVCacheKey:
    tid = str(getattr(principal, "tenant_id", None) or "anonymous")
    scopes = sorted({str(s) for s in (getattr(principal, "allowed_scopes", None) or [])})
    shash = hashlib.sha256("\x1f".join(scopes).encode("utf-8")).hexdigest()
    return (
        tid,
        shash,
        str(domain_id or "base"),
        str(session_id or "__stateless__"),
        mlx_model_id,
        str(adapter_path or "base_only"),
    )


def split_static_prefix_before_untrusted(formatted_prompt: str) -> str | None:
    idx = formatted_prompt.find("<untrusted_data_")
    return formatted_prompt[:idx] if idx > 0 else None


@dataclass(frozen=True)
class StreamExecutionContext:
    on_token_delta: Callable[[dict[str, Any]], None] | None = None
    principal: Any = None
    session_id: str | None = None
    speed_tier: SpeedTier = "accurate"
    emit_token_deltas: bool = True


_STREAM_CONTEXT: contextvars.ContextVar[StreamExecutionContext | None] = contextvars.ContextVar(
    "context_scout_mlx_stream_context", default=None
)


@contextmanager
def stream_execution_context(**kwargs: Any) -> Iterator[StreamExecutionContext]:
    ctx = StreamExecutionContext(**kwargs)
    tok = _STREAM_CONTEXT.set(ctx)
    try:
        yield ctx
    finally:
        _STREAM_CONTEXT.reset(tok)


def resolve_mlx_model_for_speed_tier(
    candidate_model: str, speed_tier: SpeedTier = "accurate", *, adapter_path: str | None = None
) -> str:
    cand = (candidate_model or "").strip()
    if adapter_path and cand.startswith("mlx-community/"):
        return cand
    if speed_tier == "fast":
        return FAST_MLX_MODEL_ID
    if cand.startswith("mlx-community/") and cand != FAST_MLX_MODEL_ID:
        return cand
    return ACCURATE_MLX_MODEL_ID


CONVERSATIONAL_AND_GENERIC_WORDS: Final[set[str]] = {
    "hello",
    "hey",
    "hi",
    "how",
    "are",
    "you",
    "your",
    "yours",
    "doing",
    "going",
    "today",
    "tomorrow",
    "yesterday",
    "morning",
    "afternoon",
    "evening",
    "night",
    "good",
    "fine",
    "okay",
    "great",
    "nice",
    "thanks",
    "thank",
    "please",
    "weather",
    "joke",
    "funny",
    "name",
    "who",
    "what",
    "where",
    "when",
    "why",
    "which",
    "feeling",
    "sup",
    "wassup",
    "talk",
    "tell",
    "something",
    "someone",
    "anybody",
    "there",
    "here",
    "ping",
    "coffee",
    "lunch",
    "dinner",
    "the",
    "and",
    "for",
    "not",
    "but",
    "with",
    "from",
    "this",
    "that",
    "these",
    "those",
    "have",
    "has",
    "had",
    "does",
    "did",
    "will",
    "would",
    "could",
    "should",
    "can",
    "may",
    "might",
    "about",
    "into",
    "onto",
    "over",
    "under",
    "again",
    "further",
    "then",
    "once",
    "bake",
    "baking",
    "best",
    "cake",
    "chocolate",
    "recipe",
    "cooking",
    "flour",
    "sugar",
    "oven",
    "diesel",
    "tractor",
    "washing",
    "laundry",
    "haircut",
}


def _evaluate_query_domain_relevance(
    user_prompt: str,
    domain_id: str,
    bound_repo: BoundGraphRepository,
    principal: PrincipalContext,
) -> str | None:
    """Returns a diagnostic rejection reason if the query is chitchat or unrelated to the domain."""
    raw_tokens = re.findall(r"[A-Za-z0-9_]{3,}", user_prompt)
    substantive = [
        t
        for t in raw_tokens
        if t.lower() not in PROMPT_STOPWORDS and t.lower() not in CONVERSATIONAL_AND_GENERIC_WORDS
    ]
    if not substantive:
        return (
            f"Out-of-scope or conversational query ('{user_prompt.strip()}'): "
            "No domain-specific code symbols, files, or research concepts detected. "
            "Paid frontier tokens spent: 0."
        )
    return None


class ModelUnavailableError(RuntimeError):
    """Raised when local Gemma model (live MLX or in-process) is offline or fails inference.

    Enforces zero-simulation integrity on the production path: on model failure,
    the scout never fabricates model output or simulates empirical capabilities.
    """

    def __init__(
        self,
        message: str = "Local Gemma model unavailable: MLX server offline or inference failed",
        domain_id: str | None = None,
        is_abstention: bool = True,
        paid_tokens_spent: int = 0,
        diagnostic: InsufficientContextDiagnostic | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.domain_id = domain_id
        self.is_abstention = is_abstention
        self.paid_tokens_spent = paid_tokens_spent
        self.diagnostic = diagnostic


ModelUnavailableException = ModelUnavailableError

_SHARED_MLX_CACHE = get_process_mlx_cache()
_PROCESS_MLX_CACHE: OrderedDict[tuple[str, str], tuple[Any, Any]] = _SHARED_MLX_CACHE.entries
_PROCESS_MLX_CACHE_LOCK = _SHARED_MLX_CACHE.lock


def _release_metal_cache() -> None:
    """Runs GC and clears Metal buffer cache after evicting an MLX model slot."""
    release_metal_memory_cache(reset_peak=True)


def clear_process_mlx_cache() -> int:
    """Evicts cached MLX model weights and releases Metal buffer cache."""
    return clear_all_process_mlx_caches()


_GEMMA4_THOUGHT_CHANNEL_RE: Final[re.Pattern[str]] = re.compile(
    r"<\|channel>thought.*?<channel\|>",
    re.DOTALL,
)
_GEMMA4_ALT_THOUGHT_RE: Final[re.Pattern[str]] = re.compile(
    r"<\|?thought\|?>.*?<\|?(?:/thought|end_of_thought)\|?>",
    re.DOTALL,
)
_GEMMA4_THINK_TAG_RE: Final[re.Pattern[str]] = re.compile(
    r"<think>.*?</think>",
    re.DOTALL | re.IGNORECASE,
)
_GEMMA4_UNCLOSED_THOUGHT_PREFIX_RE: Final[re.Pattern[str]] = re.compile(
    r"^\s*(?:<\|channel>thought|<\|?thought\|?>|<think>).*?(?=\n\s*[\[\{]|\Z)",
    re.DOTALL | re.IGNORECASE,
)


def _strip_gemma4_thought_blocks(raw_text: str) -> str:
    """Strips closed and unclosed Gemma-4 thought/reasoning blocks and turn markers."""
    cleaned = _GEMMA4_THOUGHT_CHANNEL_RE.sub("", raw_text)
    cleaned = _GEMMA4_ALT_THOUGHT_RE.sub("", cleaned)
    cleaned = _GEMMA4_THINK_TAG_RE.sub("", cleaned)
    if (
        "<|channel>thought" in cleaned
        or "<|thought|>" in cleaned
        or "<thought>" in cleaned
        or "<think>" in cleaned.lower()
    ):
        cleaned = _GEMMA4_UNCLOSED_THOUGHT_PREFIX_RE.sub("", cleaned)
    return (
        cleaned.replace("<eos>", "")
        .replace("<end_of_turn>", "")
        .replace("<turn|>", "")
        .replace("<|thought|>", "")
        .replace("<|/thought|>", "")
        .replace("<|end_of_thought|>", "")
        .strip()
    )


def _strip_gemma4_control_tokens(raw_text: str) -> str:
    """Strips Gemma-4/Qwen/DeepSeek thinking channels, turn markers, and markdown fences."""
    cleaned = _strip_gemma4_thought_blocks(raw_text)
    cleaned = re.sub(r"<think>.*?</think>", "", cleaned, flags=re.DOTALL | re.IGNORECASE)
    cleaned = re.sub(
        r"^\s*<think>.*?(?=(?:\n\s*[\[\{]|\{\s*\"))",
        "",
        cleaned,
        flags=re.DOTALL | re.IGNORECASE,
    )
    cleaned = re.sub(r"```(?:json)?\s*\n?(.*?)```", r"\1", cleaned, flags=re.DOTALL).strip()
    return cleaned


_THOUGHT_STREAM_TAGS: Final[dict[str, str]] = {
    "<think>": "</think>",
    "<thought>": "</thought>",
    "<|thought|>": "<|/thought|>",
    "<|channel>thought": "<channel|>",
}


def _strip_stream_ctrl(text: str) -> str:
    for marker in ("<eos>", "<end_of_turn>", "<turn|>"):
        text = text.replace(marker, "")
    return text


class StreamingThoughtFilter:
    """Incrementally strips `<think>` and Gemma-4 thought channels across token deltas."""

    def __init__(self) -> None:
        self._inside_close: str | None = None
        self._pending: str = ""

    def feed(self, chunk: str) -> str:
        if not chunk:
            return ""
        if not self._pending and self._inside_close is None and "<" not in chunk:
            return chunk
        text, self._pending, out = self._pending + chunk, "", []
        while text:
            if self._inside_close is not None:
                end_idx = text.lower().find(self._inside_close)
                if end_idx >= 0:
                    text, self._inside_close = text[end_idx + len(self._inside_close) :], None
                    continue
                lt = text.rfind("<")
                if lt >= 0 and self._inside_close.startswith(text[lt:].lower()):
                    self._pending = text[lt:]
                break
            lower = text.lower()
            hits = [(lower.find(t), t) for t in _THOUGHT_STREAM_TAGS if lower.find(t) >= 0]
            if hits:
                pos, tag = min(hits, key=lambda x: x[0])
                if pos > 0:
                    out.append(text[:pos])
                self._inside_close, text = _THOUGHT_STREAM_TAGS[tag], text[pos + len(tag) :]
                continue
            lt = lower.rfind("<")
            if lt >= 0 and any(t.startswith(lower[lt:]) for t in _THOUGHT_STREAM_TAGS):
                out.append(text[:lt])
                self._pending = text[lt:]
            else:
                out.append(text)
            break
        return _strip_stream_ctrl("".join(out))

    def flush(self) -> str:
        if self._inside_close is not None or not self._pending:
            self._pending = ""
            return ""
        rem, self._pending = self._pending, ""
        return _strip_stream_ctrl(rem)


def _hydrate_missing_files_for_paths(
    repo: Any,
    principal: PrincipalContext,
    domain_id: str,
    paths: list[str],
    files_by_path: dict[str, CodeFileRecord],
) -> None:
    """Batch-fetches RLS-authorized code files missing from the Stage 2 top-K cache."""
    missing = list(dict.fromkeys(p for p in paths if p and p not in files_by_path))
    if not missing:
        return
    try:
        fetched = repo.get_code_files_by_paths(principal, domain_id, missing)
        for f_rec in fetched:
            files_by_path.setdefault(f_rec.file_path, f_rec)
    except Exception as exc:
        logger.debug("On-demand code_file hydration skipped (%s): %s", type(exc).__name__, exc)


def _resolve_code_pointer_against_candidates(
    ptr: CodeSlicePointer,
    *,
    candidate_files: Mapping[str, CodeFileRecord] | None = None,
    candidate_symbols: Sequence[ASTSymbolRecord] | None = None,
    retrieved_pointers: Sequence[CodeSlicePointer] | None = None,
) -> CodeSlicePointer | None:
    """Deterministically resolves relative/suffix file_path or partial symbol names.

    Never fabricates or guesses when ambiguous; returns ``None`` if no deterministic
    match exists in the visible repository candidates.
    """
    raw_path = (ptr.file_path or "").strip().replace("\\", "/")
    norm_path = raw_path.lstrip("./")
    raw_sym = (ptr.qualified_symbol or "").strip()

    # 1. Fast path against pre-retrieved CodeSlicePointer candidates (live MLX refinement)
    if retrieved_pointers:
        by_exact_sym = {p.qualified_symbol: p for p in retrieved_pointers}
        by_exact_file = {p.file_path: p for p in retrieved_pointers}
        if raw_sym in by_exact_sym:
            matched = by_exact_sym[raw_sym]
            return ptr.model_copy(
                update={
                    "repo_name": matched.repo_name,
                    "file_path": matched.file_path,
                    "qualified_symbol": matched.qualified_symbol,
                    "start_line": max(1, min(ptr.start_line, matched.end_line)),
                    "end_line": max(
                        max(1, min(ptr.start_line, matched.end_line)),
                        min(ptr.end_line, matched.end_line),
                    ),
                }
            )
        if norm_path in by_exact_file:
            matched = by_exact_file[norm_path]
            return ptr.model_copy(
                update={
                    "repo_name": matched.repo_name,
                    "file_path": matched.file_path,
                    "qualified_symbol": (
                        raw_sym if raw_sym in by_exact_sym else matched.qualified_symbol
                    ),
                }
            )
        # Suffix path or partial symbol match against retrieved pointers
        suffix_hits = [
            p
            for p in retrieved_pointers
            if norm_path and (p.file_path == norm_path or p.file_path.endswith("/" + norm_path))
        ]
        sym_hits = [
            p
            for p in retrieved_pointers
            if raw_sym
            and (
                p.qualified_symbol == raw_sym
                or p.qualified_symbol.endswith("." + raw_sym)
                or p.qualified_symbol.rsplit(".", 1)[-1] == raw_sym
            )
        ]
        chosen: CodeSlicePointer | None = None
        if len(sym_hits) == 1:
            chosen = sym_hits[0]
        elif suffix_hits and sym_hits:
            overlap = [p for p in suffix_hits if p in sym_hits]
            if len(overlap) == 1:
                chosen = overlap[0]
        elif len(suffix_hits) == 1:
            chosen = suffix_hits[0]
        if chosen is not None:
            return ptr.model_copy(
                update={
                    "repo_name": chosen.repo_name,
                    "file_path": chosen.file_path,
                    "qualified_symbol": chosen.qualified_symbol,
                    "start_line": chosen.start_line,
                    "end_line": chosen.end_line,
                }
            )

    if not candidate_files:
        return None

    files_by_id: dict[uuid.UUID, CodeFileRecord] = {f.file_id: f for f in candidate_files.values()}
    syms_list = list(candidate_symbols or [])

    def _clamp_to_file(
        file_rec: CodeFileRecord, sym_rec: ASTSymbolRecord | None
    ) -> CodeSlicePointer:
        max_line = max(1, file_rec.line_count or len(file_rec.raw_content.splitlines()) or 1)
        if sym_rec is not None:
            s_line = max(1, min(sym_rec.start_line, max_line))
            e_line = max(s_line, min(sym_rec.end_line, max_line))
            resolved_sym = sym_rec.qualified_name
        else:
            s_line = max(1, min(ptr.start_line, max_line))
            e_line = max(s_line, min(ptr.end_line, max_line))
            resolved_sym = raw_sym or file_rec.file_path
        return ptr.model_copy(
            update={
                "repo_name": file_rec.repo_name,
                "file_path": file_rec.file_path,
                "qualified_symbol": resolved_sym,
                "start_line": s_line,
                "end_line": e_line,
            }
        )

    def _match_symbol(file_ids: set[uuid.UUID] | None = None) -> ASTSymbolRecord | None:
        if not raw_sym or not syms_list:
            return None
        scoped = [s for s in syms_list if file_ids is None or s.file_id in file_ids]
        exact = [s for s in scoped if s.qualified_name == raw_sym]
        if len(exact) == 1:
            return exact[0]
        suffix = [s for s in scoped if s.qualified_name.endswith("." + raw_sym)]
        if len(suffix) == 1:
            return suffix[0]
        bare = [
            s for s in scoped if (s.bare_name or s.qualified_name.rsplit(".", 1)[-1]) == raw_sym
        ]
        if len(bare) == 1:
            return bare[0]
        return None

    # 2. Exact normalized file_path match
    exact_file = candidate_files.get(raw_path) or candidate_files.get(norm_path)
    if exact_file is not None:
        matched_sym = _match_symbol({exact_file.file_id})
        return _clamp_to_file(exact_file, matched_sym)

    # 3. Deterministic suffix path match (e.g. "db/session.py" -> full repo path)
    if norm_path:
        path_matches = [
            f
            for p_str, f in candidate_files.items()
            if p_str == norm_path or p_str.endswith("/" + norm_path)
        ]
        if len(path_matches) == 1:
            f_rec = path_matches[0]
            return _clamp_to_file(f_rec, _match_symbol({f_rec.file_id}))
        if len(path_matches) > 1:
            matched_sym = _match_symbol({f.file_id for f in path_matches})
            if matched_sym is not None and matched_sym.file_id in files_by_id:
                return _clamp_to_file(files_by_id[matched_sym.file_id], matched_sym)

    # 4. Unique symbol-driven fallback when model omitted or truncated the file_path
    matched_sym = _match_symbol(None)
    if matched_sym is not None and matched_sym.file_id in files_by_id:
        return _clamp_to_file(files_by_id[matched_sym.file_id], matched_sym)

    return None


def _decode_gemma4_json(raw_text: str, *, expect_array: bool = False) -> Any:
    """Extracts and decodes the final valid JSON object/array from Gemma-4 raw output."""
    cleaned = _strip_gemma4_control_tokens(raw_text)
    if not cleaned:
        return None
    decoder = json.JSONDecoder(strict=False)
    open_chars = ("[", "{") if expect_array else ("{",)
    last_valid: Any = None
    idx = 0
    n = len(cleaned)
    while idx < n:
        candidates = [cleaned.find(ch, idx) for ch in open_chars]
        pos_list = [p for p in candidates if p != -1]
        if not pos_list:
            break
        pos = min(pos_list)
        try:
            parsed, end_offset = decoder.raw_decode(cleaned[pos:])
            if (expect_array and isinstance(parsed, (list, dict))) or (
                not expect_array and isinstance(parsed, dict)
            ):
                last_valid = parsed
            idx = pos + max(1, end_offset)
        except json.JSONDecodeError:
            idx = pos + 1
    return last_valid


def _normalize_gemma4_citations(
    raw_cits: Any,
    *,
    domain_id: str,
    fallback_title: str,
    verdict: str,
    candidate_chunks: list[DocChunkRecord] | None = None,
) -> list[dict[str, Any]]:
    """Normalizes Gemma-4 verified_citations, anchoring minimal stub on insufficient abstention."""
    clean_cits: list[dict[str, Any]] = []
    if isinstance(raw_cits, list):
        for vc in raw_cits:
            if isinstance(vc, dict) and str(vc.get("verbatim_quote", "")).strip():
                vc_copy = dict(vc)
                vc_copy.setdefault("version", "1.0")
                if not str(vc_copy.get("section_heading", "")).strip():
                    vc_copy["section_heading"] = "Main"
                if not str(vc_copy.get("doc_title", "")).strip():
                    vc_copy["doc_title"] = fallback_title
                if not str(vc_copy.get("source_uri", "")).strip():
                    vc_copy["source_uri"] = f"urn:{domain_id}:unknown"
                if not str(vc_copy.get("chunk_id", "")).strip():
                    vc_copy["chunk_id"] = "abstention_probe"
                if not str(vc_copy.get("doc_id", "")).strip():
                    vc_copy["doc_id"] = f"doc_{domain_id}"
                clean_cits.append(vc_copy)
    if not clean_cits and verdict == "insufficient":
        if candidate_chunks:
            ch = candidate_chunks[0]
            first_line = next(
                (ln.strip() for ln in ch.verbatim_content.splitlines() if len(ln.strip()) >= 20),
                ch.verbatim_content[:120].strip() or ch.doc_title,
            )
            clean_cits.append(
                {
                    "chunk_id": str(ch.chunk_id),
                    "doc_id": ch.doc_id,
                    "doc_title": ch.doc_title,
                    "source_uri": ch.source_uri,
                    "section_heading": ch.section_heading or "Main",
                    "verbatim_quote": first_line,
                    "version": "1.0",
                }
            )
        else:
            clean_cits.append(
                {
                    "chunk_id": f"abstention_{domain_id}",
                    "doc_id": f"abstention_{domain_id}",
                    "doc_title": fallback_title,
                    "source_uri": f"urn:{domain_id}:insufficient",
                    "section_heading": "Sufficiency Gate",
                    "verbatim_quote": "Insufficient grounded evidence in retrieved chunks.",
                    "version": "1.0",
                }
            )
    return clean_cits


def _parse_gemma4_domain_knowledge_brief(
    raw_text: str,
    *,
    domain_id: str,
    candidate_chunks: list[DocChunkRecord] | None = None,
    live_mode: Literal[
        "live_qlora_json",
        "live_base_gemma4_json",
        "deterministic_extractive_fallback",
    ] = "live_base_gemma4_json",
) -> DomainKnowledgeBrief | None:
    """Extracts DomainKnowledgeBrief from Gemma-4 output, preserving insufficient abstentions."""
    cleaned = _strip_gemma4_control_tokens(raw_text)
    obj = _decode_gemma4_json(cleaned)
    if not isinstance(obj, dict):
        return None

    brief, _ = parse_domain_knowledge_brief_json(
        cleaned, domain_id=domain_id, normalize_scalars=True
    )
    if brief is not None:
        sv_raw = str(
            obj.get("sufficiency_verdict")
            or (
                obj.get("structured_metadata", {}).get("sufficiency_verdict")
                if isinstance(obj.get("structured_metadata"), dict)
                else ""
            )
            or ""
        ).lower()
        if sv_raw in ("sufficient", "partial", "insufficient"):
            brief.sufficiency_verdict = sv_raw  # type: ignore[assignment]
        ma_raw = obj.get("missing_aspects")
        if ma_raw is None and isinstance(obj.get("structured_metadata"), dict):
            ma_raw = obj["structured_metadata"].get("missing_aspects")
        if isinstance(ma_raw, list):
            brief.missing_aspects = [str(x) for x in ma_raw if str(x).strip()]
        brief.synthesis_mode = live_mode
        return brief

    norm: dict[str, Any] = dict(obj)
    norm.setdefault("domain_id", domain_id)
    if not norm.get("brief_title"):
        norm["brief_title"] = f"Knowledge Brief ({domain_id})"
    if not norm.get("executive_summary"):
        norm["executive_summary"] = "Insufficient grounded evidence; abstaining at $0."

    raw_meta = norm.get("structured_metadata")
    clean_meta: dict[str, str | float | int | bool] = {}
    if isinstance(raw_meta, dict):
        for k, v in raw_meta.items():
            key_s = str(k)
            if key_s in ("sufficiency_verdict", "completeness_ratio", "missing_aspects"):
                norm.setdefault(key_s, v)
                continue
            if isinstance(v, (str, float, int, bool)):
                clean_meta[key_s] = v
            elif isinstance(v, (list, tuple)):
                clean_meta[key_s] = ", ".join(str(x) for x in v if x is not None)
            elif v is not None:
                clean_meta[key_s] = str(v)
    norm["structured_metadata"] = clean_meta

    expr = norm.get("formal_expression_or_rule")
    if isinstance(expr, (dict, list)):
        norm["formal_expression_or_rule"] = json.dumps(expr) if expr else None

    verdict = str(norm.get("sufficiency_verdict", "sufficient")).lower()
    if verdict not in ("sufficient", "partial", "insufficient"):
        verdict = "sufficient"
    norm["sufficiency_verdict"] = verdict

    ma_val = norm.get("missing_aspects")
    if isinstance(ma_val, list):
        norm["missing_aspects"] = [str(x) for x in ma_val if str(x).strip()]
    elif isinstance(ma_val, str) and ma_val.strip():
        norm["missing_aspects"] = [ma_val.strip()]
    else:
        norm["missing_aspects"] = []

    for list_field, default_item in (
        ("core_findings_and_rules", "No grounded finding in retrieved chunks."),
        ("domain_constraints_and_caveats", f"Evaluated against {domain_id} chunks."),
        ("known_risks_and_failure_modes", "Insufficient context for full verification."),
    ):
        val = norm.get(list_field)
        if not isinstance(val, list) or not val:
            norm[list_field] = [default_item]
        else:
            norm[list_field] = [str(x) for x in val if x is not None and str(x).strip()] or [
                default_item
            ]

    norm["verified_citations"] = _normalize_gemma4_citations(
        norm.get("verified_citations"),
        domain_id=domain_id,
        fallback_title=str(norm["brief_title"]),
        verdict=verdict,
        candidate_chunks=candidate_chunks,
    )
    norm["synthesis_mode"] = live_mode
    try:
        return DomainKnowledgeBrief.model_validate(norm)
    except (ValidationError, TypeError, ValueError) as exc:
        logger.debug("DomainKnowledgeBrief validation failed: %s", exc)
        return None


_HYBRID_DOC_META_WORDS: Final[set[str]] = {
    "explain",
    "implement",
    "implementation",
    "implementing",
    "refactor",
    "inspect",
    "check",
    "update",
    "verify",
    "show",
    "find",
    "list",
    "code",
    "file",
    "files",
    "symbol",
    "symbols",
    "function",
    "method",
    "class",
    "module",
    "calculation",
    "rules",
    "architecture",
    "system",
    "service",
    "strategy",
    "strategies",
    "using",
    "with",
    "from",
    "into",
    "that",
    "this",
    "what",
    "when",
    "where",
    "which",
    "about",
    "there",
}

CALIBRATED_RELEVANCE_FLOOR: Final[float] = 0.34
