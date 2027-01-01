"""Helper classes and functions for evidence_router (LLMSPI, citations, pooled RLS repo, SSE)."""

from __future__ import annotations

import inspect
import logging
import uuid
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any, Literal

from context_scout.agents.preflight_gate import BoundGraphRepository
from context_scout.ast_engine.deterministic_slicer import (
    DeterministicSlicer,
    QuoteVerificationError,
)
from context_scout.db.repositories import ASTSymbolRecord, CodeFileRecord, DocChunkRecord
from context_scout.schemas.contracts import (
    DocCitationSpan,
    PrincipalContext,
    StageConfidence,
    StageExecutionTrace,
)
from context_scout.whole_doc.hydrate import parse_synthesis_response
from context_scout.whole_doc.verify import verify_quote_verbatim

_DEFAULT_LOGGER = logging.getLogger(__name__)


def _now_iso() -> str:
    return datetime.now(UTC).isoformat()


def _call_complete_respecting_sig(
    complete_fn: Callable[..., Any],
    prompt: str,
    *,
    system_instruction: str | None,
    max_tokens: int,
    temperature: float,
) -> str:
    params = inspect.signature(complete_fn).parameters
    accepts_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
    kwargs: dict[str, Any] = {}
    if system_instruction is not None and ("system_instruction" in params or accepts_kw):
        kwargs["system_instruction"] = system_instruction
    if "max_tokens" in params or accepts_kw:
        kwargs["max_tokens"] = max_tokens
    if "temperature" in params or accepts_kw:
        kwargs["temperature"] = temperature
    return str(complete_fn(prompt, **kwargs) or "")


class _LLMSPIWholeDocAdapter:
    """Adapts any non-offline `LLMBackendSPI` (including `LocalGemmaClient`) to whole-doc."""

    def __init__(
        self,
        inner: Any,
        *,
        force_online: bool = False,
        prepend_system_for_in_process_mlx: bool = False,
    ) -> None:
        self._inner = inner
        self._force_online = force_online
        self._prepend_system_for_in_process_mlx = prepend_system_for_in_process_mlx

    @property
    def model_id(self) -> str:
        return str(getattr(self._inner, "model_id", "") or "google/gemma-4-26B-A4B-it")

    @property
    def max_model_len(self) -> int:
        val = getattr(self._inner, "max_model_len", None)
        if val is None:
            val = getattr(self._inner, "max_kv_size", 32_768)
        return int(val or 32_768)

    def is_online(self) -> bool:
        if getattr(self._inner, "offline_mode", False):
            return False
        if self._force_online:
            return True
        if hasattr(self._inner, "is_online") and callable(self._inner.is_online):
            return bool(self._inner.is_online())
        return True

    def complete(
        self,
        prompt: str,
        *,
        system_instruction: str | None = None,
        max_tokens: int = 512,
        temperature: float = 0.0,
    ) -> str:
        effective = (
            f"{system_instruction}\n\n{prompt}"
            if (
                self._prepend_system_for_in_process_mlx
                and system_instruction
                and getattr(self._inner, "llm_backend", None) in (None, self._inner)
            )
            else prompt
        )
        return _call_complete_respecting_sig(
            self._inner.complete,
            effective,
            system_instruction=system_instruction,
            max_tokens=max_tokens,
            temperature=temperature,
        )


def _resolve_whole_doc_llm_backend(
    local_client: Any,
    logger: Any | None = None,
) -> Any | None:
    """Returns a live whole-doc synthesis backend or None (fail-closed, never fabricates)."""
    if local_client is None or getattr(local_client, "offline_mode", False):
        return None
    if (
        hasattr(local_client, "generate")
        and callable(local_client.generate)
        and not hasattr(local_client, "complete")
    ):
        if hasattr(local_client, "is_online") and callable(local_client.is_online):
            try:
                if not bool(local_client.is_online()):
                    return None
            except Exception as exc:
                (logger or _DEFAULT_LOGGER).debug(
                    "LLM is_online() probe failed (%s): %s", type(exc).__name__, exc
                )
                return None
        return local_client

    inner = getattr(local_client, "llm_backend", None)
    if inner is not None and inner is not local_client:
        return _resolve_whole_doc_llm_backend(inner, logger=logger)

    use_live_mlx = bool(getattr(local_client, "use_live_mlx", False))
    has_fixture = getattr(local_client, "completion_fixture", None) is not None
    if (use_live_mlx or has_fixture) and hasattr(local_client, "complete"):
        return _LLMSPIWholeDocAdapter(
            local_client,
            force_online=True,
            prepend_system_for_in_process_mlx=use_live_mlx and not has_fixture,
        )

    is_plain_local = type(local_client).__name__ == "LocalGemmaClient" and getattr(
        type(local_client), "complete", None
    ) is getattr(getattr(local_client, "complete", None), "__func__", None)
    endpoint = str(getattr(local_client, "endpoint_url", "") or "").rstrip("/")
    if endpoint.endswith("/v1"):
        endpoint = endpoint[:-3]
    if is_plain_local and endpoint and hasattr(local_client, "is_online"):
        try:
            if bool(local_client.is_online()):
                from context_scout.config import ScoutSettings
                from context_scout.whole_doc.verify import OpenAICompatibleLLMBackend

                model_id = str(getattr(local_client, "model_id", "") or "google/gemma-4-26B-A4B-it")
                api_key = getattr(local_client, "api_key", None) or ScoutSettings().vllm_api_key
                return OpenAICompatibleLLMBackend(
                    base_url=endpoint, model_id=model_id, api_key=api_key
                )
        except Exception as exc:
            if logger is not None:
                logger.debug("Whole-doc HTTP probe failed (%s): %s", type(exc).__name__, exc)
        return None

    if hasattr(local_client, "complete") and callable(local_client.complete):
        if hasattr(local_client, "is_online") and callable(local_client.is_online):
            try:
                if not bool(local_client.is_online()):
                    return None
            except Exception as exc:
                (logger or _DEFAULT_LOGGER).debug(
                    "LLM is_online() probe failed (%s): %s", type(exc).__name__, exc
                )
                return None
        return _LLMSPIWholeDocAdapter(local_client)
    return None


class _PooledMultiDomainBoundRepo:
    """Delegates BoundGraphRepository calls across pooled domains while enforcing principal RLS."""

    def __init__(self, inner: BoundGraphRepository, domains: list[str]) -> None:
        self._inner = inner
        self._domains = list(dict.fromkeys(domains))

    def list_visible_code_files(
        self, principal: PrincipalContext, domain_id: str
    ) -> list[CodeFileRecord]:
        target_doms = self._domains if domain_id in self._domains else [domain_id]
        seen: set[Any] = set()
        out: list[CodeFileRecord] = []
        for dom in target_doms:
            for rec in self._inner.list_visible_code_files(principal, dom):
                if rec.file_id not in seen:
                    seen.add(rec.file_id)
                    out.append(rec)
        return out

    def list_visible_ast_symbols(
        self, principal: PrincipalContext, domain_id: str
    ) -> list[ASTSymbolRecord]:
        target_doms = self._domains if domain_id in self._domains else [domain_id]
        seen: set[Any] = set()
        out: list[ASTSymbolRecord] = []
        for dom in target_doms:
            for sym in self._inner.list_visible_ast_symbols(principal, dom):
                if sym.symbol_id not in seen:
                    seen.add(sym.symbol_id)
                    out.append(sym)
        return out

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


def _emit_stage_event(
    push_cb: Callable[[dict[str, Any]], None] | None,
    stage: int,
    stage_name: str,
    status: Literal["completed", "failed"],
    details: str,
    elapsed_ms: float | None = None,
    confidence: StageConfidence | None = None,
    stage_trace: StageExecutionTrace | None = None,
) -> None:
    if push_cb is None:
        return
    ev: dict[str, Any] = {
        "event_type": "stage_update",
        "stage": stage,
        "stage_name": stage_name,
        "status": status,
        "details": details,
        "timestamp": _now_iso(),
    }
    if elapsed_ms is not None:
        ev["elapsed_ms"] = round(float(elapsed_ms), 2)
    if confidence is not None:
        ev["confidence"] = confidence.model_dump()
    if stage_trace is not None:
        ev["stage_trace"] = stage_trace.model_dump()
    push_cb(ev)


def _emit_token_deltas(
    push_cb: Callable[[dict[str, Any]], None] | None,
    text: str,
    *,
    model_id: str | None = None,
    speed_tier: Literal["accurate", "fast"] = "accurate",
) -> None:
    if push_cb is None or not text.strip():
        return
    words = text.split(" ")
    step = max(1, min(6, len(words) // 4 or 1))
    for idx, i in enumerate(range(0, len(words), step)):
        piece = " ".join(words[i : i + step]) + (" " if i + step < len(words) else "")
        push_cb(
            {
                "event_type": "token_delta",
                "stage": 3,
                "delta": piece,
                "model_id": model_id,
                "speed_tier": speed_tier,
                "token_index": idx,
                "timestamp": _now_iso(),
            }
        )


def _resolve_doc_origin(
    pooled_id: str, target_domain: str, doc_domain_lookup: dict[str, str]
) -> tuple[str, str]:
    pair = doc_domain_lookup.get(pooled_id)
    if pair and "\x1f" in pair:
        src_dom, orig_id = pair.split("\x1f", 1)
        return src_dom, orig_id
    src_dom = target_domain if target_domain != "federated_all" else pooled_id.split(":", 1)[0]
    return src_dom, pooled_id


def _resolve_whole_doc_chunk_uuid(linked: Any, src_dom: str, orig_id: str) -> uuid.UUID:
    raw_cid = linked[0] if linked else orig_id
    try:
        return uuid.UUID(str(raw_cid))
    except ValueError:
        return uuid.uuid5(uuid.NAMESPACE_URL, f"whole_doc:{src_dom}:{orig_id}")


def _build_whole_doc_chunks_for_validation(
    *, ret: Any, principal: PrincipalContext, target_domain: str, doc_domain_lookup: dict[str, str]
) -> list[DocChunkRecord]:
    chunks: list[DocChunkRecord] = []
    for doc in ret.hydrated.documents:
        src_dom, orig_id = _resolve_doc_origin(doc.doc_id, target_domain, doc_domain_lookup)
        linked = ret.linked_chunks.get(doc.doc_id)
        chunk_uuid = _resolve_whole_doc_chunk_uuid(linked, src_dom, orig_id)
        chunks.append(
            DocChunkRecord(
                chunk_id=chunk_uuid,
                domain_id=src_dom,
                doc_id=orig_id,
                doc_title=doc.title or orig_id,
                source_uri=linked[1] if linked else f"doc://{src_dom}/{orig_id}",
                market_scope=None,
                published_date=None,
                authority_weight=1.0,
                section_heading=linked[2] if linked else "full_document",
                contextual_header="",
                verbatim_content=doc.content,
                metadata_json={"source_type": doc.source_type},
                allowed_scopes=list(principal.allowed_scopes),
                embedding=[],
                source_type=doc.source_type or "enterprise_doc",
            )
        )
    return chunks


def _extract_citations_from_whole_doc_llm(
    *,
    ret: Any,
    llm_backend: Any,
    target_domain: str,
    doc_domain_lookup: dict[str, str],
    push_stage_event: Callable[[dict[str, Any]], None] | None,
    speed_tier: Literal["accurate", "fast"],
) -> tuple[str | None, list[DocCitationSpan], str | None, str | None]:
    """Runs ONE LLM synthesis pass on `ret.hydrated` -> (answer, cits, fail_check, reason)."""
    slicer = DeterministicSlicer()
    try:
        if hasattr(llm_backend, "complete") and callable(llm_backend.complete):
            raw_out = _call_complete_respecting_sig(
                llm_backend.complete,
                ret.hydrated.user_prompt,
                system_instruction=ret.hydrated.system_prompt,
                max_tokens=2048,
                temperature=0.0,
            )
        else:
            raw_out = str(
                llm_backend.generate(ret.hydrated.system_prompt, ret.hydrated.user_prompt) or ""
            )
    except Exception as exc:
        return None, [], "MODEL_UNAVAILABLE", f"Synthesis LLM failed ({type(exc).__name__}): {exc}"

    try:
        valid_ids = frozenset(ret.hydrated.alias_map.values())
        parsed = parse_synthesis_response(str(raw_out or ""), ret.hydrated.alias_map, valid_ids)
    except ValueError as exc:
        return None, [], "EMPTY_SYNTHESIS", f"Synthesis schema validation failed ({exc})."

    if parsed.get("abstained"):
        return (
            None,
            [],
            "INSUFFICIENT_EVIDENCE",
            str(parsed.get("answer") or "Model abstained due to insufficient evidence."),
        )

    docs_by_id = {d.doc_id: d for d in ret.hydrated.documents}
    cited_ids = [str(did) for did in (parsed.get("cited_doc_ids") or []) if str(did) in docs_by_id]
    ev_lines = [str(ln).strip() for ln in (parsed.get("evidence") or []) if str(ln).strip()]
    citations: list[DocCitationSpan] = []

    for did in cited_ids:
        doc = docs_by_id[did]
        src_dom, orig_id = _resolve_doc_origin(did, target_domain, doc_domain_lookup)
        linked = ret.linked_chunks.get(did)
        cid = str(_resolve_whole_doc_chunk_uuid(linked, src_dom, orig_id))
        uri = linked[1] if linked else f"doc://{src_dom}/{orig_id}"
        sec = linked[2] if linked else "full_document"
        for ev in ev_lines:
            tag = next((t for t in (f"[{did}]", f"[{orig_id}]", f"[{doc.alias}]") if t in ev), "")
            if tag:
                cand_q = ev.split(tag, 1)[-1].lstrip(" :-").strip().strip('"')
                if not cand_q.strip():
                    continue
                cit_chk = DocCitationSpan(
                    chunk_id=cid,
                    doc_id=orig_id,
                    doc_title=doc.title or orig_id,
                    source_uri=uri,
                    section_heading=sec,
                    verbatim_quote=cand_q,
                    full_section_content=doc.content[:2000],
                )
                is_valid = verify_quote_verbatim(cand_q, doc.content)
                if not is_valid:
                    try:
                        is_valid = slicer.verify_doc_citation(
                            citation=cit_chk, chunk_content=doc.content
                        ).is_valid
                    except QuoteVerificationError:
                        is_valid = False
                if is_valid:
                    citations.append(cit_chk)
                    break

    if not citations:
        return None, [], "CITATION_VERIFICATION_FAILED", "Zero verbatim-verified citations."
    answer_text = str(parsed.get("answer") or "").strip()
    if not answer_text:
        return None, [], "EMPTY_SYNTHESIS", "Whole-doc synthesis returned an empty answer."

    _emit_token_deltas(
        push_stage_event,
        answer_text,
        model_id=getattr(llm_backend, "model_id", None),
        speed_tier=speed_tier,
    )
    return answer_text, citations, None, None
