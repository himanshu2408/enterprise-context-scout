"""Domain knowledge brief synthesis and citation verification mixin for LocalGemmaClient."""

from __future__ import annotations

import inspect
import json
import logging
import re
import unicodedata
import urllib.error
import urllib.request
from collections.abc import Callable, Mapping
from contextlib import AbstractContextManager, nullcontext
from typing import TYPE_CHECKING, Any, Literal, cast

from context_scout.agents.intent_router import (
    decompose_query_facets,
)
from context_scout.agents.llm_backend import (
    AdapterRouteDecision,
    AdapterRouter,
    GPUOverloadError,
    GPUPriorityClass,
    LLMBackendSPI,
)
from context_scout.agents.preflight_gate import (
    BoundGraphRepository,
)
from context_scout.agents.workflow_pkg import full_doc_mapreduce
from context_scout.agents.workflow_pkg.compact_wire_brief import (
    build_synthesis_prompt_for_mode,
    make_synthesis_brief_parser,
)
from context_scout.agents.workflow_pkg.evidence_first_mapreduce import (
    _anchor_quotes_to_chunks,
    apply_false_abstention_guard,
    is_noisy_citation_line,
    resolve_mr_batch_fn,
)
from context_scout.agents.workflow_pkg.mlx_batch_inference import _BATCH_HOOK_CTX
from context_scout.agents.workflow_pkg.models_and_parsing import (
    _parse_gemma4_domain_knowledge_brief,
    _resolve_default_domain,
)
from context_scout.agents.workflow_pkg.stage_citations_and_budget import _build_doc_citation_span
from context_scout.agents.workflow_pkg.stage_traces_and_search import (
    _build_domain_brief_from_citations,
    _evaluate_query_plan_coverage,
    _stitch_section_content,
    _stratified_doc_search,
)
from context_scout.agents.workflow_pkg.synthesis_prompt_repair import (
    MULTI_DOC_SINGLE_SHOT_MAX_CHARS,
    build_json_suffix_repair_prompt,
    is_compact_active_model,
    parse_suffix_repaired_brief,
    should_use_overflow_mapreduce,
)
from context_scout.ast_engine.deterministic_slicer import DeterministicSlicer
from context_scout.db.repositories import (
    DocChunkRecord,
)
from context_scout.plugins.registry import PluginRegistry
from context_scout.schemas.contracts import (
    DocCitationSpan,
    DomainKnowledgeBrief,
    PrincipalContext,
    RoleType,
    parse_domain_knowledge_brief_json,
)
from context_scout.security.guardrails import (
    frame_untrusted_content,
    generate_untrusted_nonce,
)

logger = logging.getLogger(__name__)

SYNTHESIS_MAX_CHUNKS: int = 24
SYNTHESIS_MAX_PER_DOC: int = 3
SYNTHESIS_MAX_TOTAL_CHARS: int = 36_000
# Measured: a long brief hit the old 2,560 cap on both attempts (2,559/2,558 tokens), truncating the
# JSON; generation stops at EOS, so a higher cap only costs latency on long outputs.
BRIEF_SYNTHESIS_MAX_TOKENS: int = 4096
MULTI_DOC_BRIEF_SYNTHESIS_MAX_TOKENS: int = 6144


def resolve_brief_synthesis_max_tokens(multi_doc_mode: bool | None) -> int:
    """Returns 6144 for multi_doc_mode=True Stage-R synthesis else BRIEF_SYNTHESIS_MAX_TOKENS."""
    return (
        MULTI_DOC_BRIEF_SYNTHESIS_MAX_TOKENS
        if multi_doc_mode is True
        else BRIEF_SYNTHESIS_MAX_TOKENS
    )


def _single_doc_hydration_budget(
    model_id: str,
    doc_scores: Mapping[str, float] | None = None,
) -> tuple[int, int, int, int]:
    """Returns (max_docs>=10, max_chars_top, max_chars_later, max_total_chars) for single-doc."""
    _ = model_id
    if doc_scores is None:
        return (10, 9_000, 4_500, 62_000)
    return (10, 5_400, 1_300, 30_500)


class DocBriefSynthesizerMixin:
    """Gemma-4 & deterministic doc brief synthesis methods for LocalGemmaClient."""

    if TYPE_CHECKING:
        endpoint_url: str
        model_id: str
        max_kv_size: int
        timeout_seconds: float
        offline_mode: bool
        use_live_mlx: bool
        completion_fixture: Callable[..., str] | None
        adapter_router: AdapterRouter
        gpu_quota_manager: Any
        simulate_gpu_overload: bool
        require_live_llm: bool
        llm_backend: LLMBackendSPI | None
        _active_domain_id: str | None
        _last_chunks_fed: int
        _last_retrieved_chunks: list[DocChunkRecord]
        _last_doc_scores: dict[str, float]
        _gpu_degraded_reason: str | None

        def _has_configured_live_backend(self) -> bool: ...
        def _resolve_domain_adapter(
            self,
            domain_id: str | None,
            *,
            principal: PrincipalContext | None = ...,
            runtime_backend: Literal["any", "mlx_lm", "vllm"] = ...,
        ) -> tuple[str, str | None, bool, AdapterRouteDecision]: ...
        def complete(self, *args: Any, **kwargs: Any) -> str: ...
        def is_online(self) -> bool: ...
        def _call_in_process_mlx(self, *args: Any, **kwargs: Any) -> str: ...
        def _call_mlx_raw(self, *args: Any, **kwargs: Any) -> str: ...
        def complete_in_process_mlx_batch(self, *args: Any, **kwargs: Any) -> list[Any]: ...

    @staticmethod
    def _format_full_chunks_for_synthesis(
        chunks: list[DocChunkRecord],
        max_total_chars: int = SYNTHESIS_MAX_TOTAL_CHARS,
        max_chunk_chars: int = 3_600,
        max_chunks: int = 8,
        max_per_doc: int = SYNTHESIS_MAX_PER_DOC,
        *,
        max_docs: int | None = None,
        nonce: str | None = None,
    ) -> list[str]:
        """Format top chunks with per-request XML nonce framing around untrusted content."""
        from context_scout.agents.workflow_pkg.agentic_doc_retriever import (
            extract_effective_doc_date,
        )

        active_nonce = nonce or generate_untrusted_nonce()
        candidate_chunks = chunks
        if max_docs is not None and max_docs > 0:
            allowed_doc_keys: set[str] = set()
            filtered_by_doc: list[DocChunkRecord] = []
            for chk in chunks:
                dk = str(
                    getattr(chk, "doc_id", "") or getattr(chk, "doc_title", "") or chk.chunk_id
                )
                if dk not in allowed_doc_keys:
                    if len(allowed_doc_keys) >= max_docs:
                        continue
                    allowed_doc_keys.add(dk)
                filtered_by_doc.append(chk)
            candidate_chunks = filtered_by_doc

        selected_chunks: list[DocChunkRecord] = []
        per_doc_counts: dict[str, int] = {}
        overflow_chunks: list[DocChunkRecord] = []
        for chk in candidate_chunks:
            doc_key = str(
                getattr(chk, "doc_id", "") or getattr(chk, "doc_title", "") or chk.chunk_id
            )
            if per_doc_counts.get(doc_key, 0) < max_per_doc:
                selected_chunks.append(chk)
                per_doc_counts[doc_key] = per_doc_counts.get(doc_key, 0) + 1
                if len(selected_chunks) >= max_chunks:
                    break
            else:
                overflow_chunks.append(chk)
        if len(selected_chunks) < max_chunks:
            for chk in overflow_chunks:
                selected_chunks.append(chk)
                if len(selected_chunks) >= max_chunks:
                    break

        doc_first_seen: dict[str, int] = {}
        for idx, chk in enumerate(selected_chunks):
            dk = str(getattr(chk, "doc_id", "") or chk.chunk_id)
            if dk not in doc_first_seen:
                doc_first_seen[dk] = idx
        selected_chunks.sort(
            key=lambda c: (
                doc_first_seen.get(str(getattr(c, "doc_id", "") or c.chunk_id), 0),
                int(getattr(c, "chunk_ordinal", 0)),
            )
        )

        from context_scout.agents.workflow_pkg.full_doc_mapreduce import (
            _decode_json_email_payload,
            parse_enterprise_doc_envelope,
        )

        formatted: list[str] = []
        used = 0
        for chk in selected_chunks[:max_chunks]:
            raw_body = str(getattr(chk, "verbatim_content", "") or "").strip()
            if not raw_body:
                continue
            body = _decode_json_email_payload(raw_body).strip() or raw_body
            if len(body) > max_chunk_chars:
                body = body[:max_chunk_chars].rstrip() + " ..."
            raw_scope = getattr(chk, "market_scope", None)
            scope_str = str(getattr(raw_scope, "value", raw_scope) or "GLOBAL")
            src_type = str(getattr(chk, "source_type", "doc") or "doc")
            eff_date = extract_effective_doc_date(chk)
            eff_str = eff_date.isoformat() if eff_date is not None else "unknown"
            if eff_str == "unknown":
                env = parse_enterprise_doc_envelope(
                    doc_id=str(getattr(chk, "doc_id", "")),
                    title=str(getattr(chk, "doc_title", "")),
                    source_type=src_type,
                    content=raw_body,
                )
                if env.date_iso:
                    eff_str = env.date_iso
            untrusted_chunk_text = (
                f"[doc_id={chk.doc_id} | source_type={src_type} | effective_date={eff_str} | "
                f"title={chk.doc_title}]\n"
                f"doc_id: {chk.doc_id}\n"
                f"doc_title: {chk.doc_title}\n"
                f"source_uri: {chk.source_uri}\n"
                f"section_heading: {chk.section_heading}\n"
                f"market_scope: {scope_str}\n"
                f"verbatim_content:\n{body}"
            )
            framed_chunk = frame_untrusted_content(
                untrusted_chunk_text,
                source_id=str(chk.chunk_id),
                domain_id=str(getattr(chk, "domain_id", "default") or "default"),
                nonce=active_nonce,
            )
            entry = f"Retrieved Corpus Chunk (chunk_id={chk.chunk_id}):\n{framed_chunk}"
            if used + len(entry) > max_total_chars and formatted:
                break
            formatted.append(entry)
            used += len(entry)
        return formatted

    def _call_mlx_domain_knowledge_brief(
        self,
        user_prompt: str,
        domain_id: str,
        *,
        principal: PrincipalContext | None = None,
        priority: GPUPriorityClass = GPUPriorityClass.P0,
        parse_fn: Callable[..., DomainKnowledgeBrief | None] | None = None,
        max_tokens: int = BRIEF_SYNTHESIS_MAX_TOKENS,
    ) -> DomainKnowledgeBrief | None:
        """Calls OpenAI-compatible /v1/chat/completions to synthesize a DomainKnowledgeBrief."""
        brief_parser = parse_fn or _parse_gemma4_domain_knowledge_brief
        schema_fields = ", ".join(DomainKnowledgeBrief.model_fields.keys())
        sys_msg = "You are a local domain knowledge scout. Return only a valid JSON object " + (
            "matching the schema in the prompt."
            if parse_fn is not None
            else f"conforming to DomainKnowledgeBrief schema with keys: {schema_fields}."
        )
        repair_suffix = (
            "\n\nCRITICAL FORMAT REPAIR: Output ONLY a single valid JSON object "
            "starting with '{' and ending with '}'. Zero <thought> blocks, zero "
            "markdown fences, zero prose."
        )
        if self.llm_backend is not None and self.llm_backend is not cast(Any, self):
            content = self.llm_backend.complete(
                prompt=user_prompt,
                domain_id=domain_id,
                system_instruction=sys_msg,
                max_tokens=max_tokens,
                principal=principal,
                priority=priority,
            )
            parsed_spi = brief_parser(content, domain_id=domain_id)
            if parsed_spi is None:
                repaired_content = self.llm_backend.complete(
                    prompt=f"{user_prompt}{repair_suffix}",
                    domain_id=domain_id,
                    system_instruction=sys_msg,
                    max_tokens=max_tokens,
                    principal=principal,
                    priority=priority,
                )
                parsed_spi = brief_parser(repaired_content, domain_id=domain_id)
            if parsed_spi is None:
                raise ValueError("Invalid DomainKnowledgeBrief JSON from LLMBackendSPI")
            return parsed_spi

        base_model, _adapter_path, uses_lora, decision = self._resolve_domain_adapter(
            domain_id, principal=principal
        )
        model_name = decision.lora_request if (uses_lora and decision.lora_request) else base_model

        def _post_chat_completion(prompt_text: str) -> DomainKnowledgeBrief | None:
            payload = {
                "model": model_name,
                "messages": [
                    {"role": "system", "content": sys_msg},
                    {"role": "user", "content": prompt_text},
                ],
                "temperature": 0.0,
                "max_tokens": max_tokens,
            }
            data = json.dumps(payload).encode("utf-8")
            req = urllib.request.Request(
                f"{self.endpoint_url}/chat/completions",
                data=data,
                headers={
                    "Content-Type": "application/json",
                    "User-Agent": "ContextScout-LocalGemma",
                },
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=self.timeout_seconds) as resp:
                body = json.loads(resp.read().decode("utf-8"))
                raw_content = str(body["choices"][0]["message"]["content"])
                return brief_parser(raw_content, domain_id=domain_id)

        parsed = _post_chat_completion(user_prompt)
        if parsed is None:
            parsed = _post_chat_completion(f"{user_prompt}{repair_suffix}")
        if parsed is None:
            raise ValueError("Invalid DomainKnowledgeBrief JSON from MLX server")
        return parsed

    @staticmethod
    def _extract_verified_doc_citations(
        fresh_chunks: list[DocChunkRecord],
        *,
        max_citations: int = 8,
        diversify_docs: bool = False,
        all_chunks: list[DocChunkRecord] | None = None,
    ) -> list[DocCitationSpan]:
        """Extracts verbatim-verified DocCitationSpans from non-stale document chunks."""
        slicer = DeterministicSlicer()
        ordered_chunks = list(fresh_chunks)
        if diversify_docs and len(ordered_chunks) > 1:
            primary_per_doc: list[DocChunkRecord] = []
            secondary: list[DocChunkRecord] = []
            seen_docs: set[str] = set()
            for chk in ordered_chunks:
                if chk.doc_id not in seen_docs:
                    seen_docs.add(chk.doc_id)
                    primary_per_doc.append(chk)
                else:
                    secondary.append(chk)
            ordered_chunks = primary_per_doc + secondary

        verified_citations: list[DocCitationSpan] = []
        for chk in ordered_chunks:
            if len(verified_citations) >= max_citations:
                break
            snippet = chk.verbatim_content.strip()
            if not snippet:
                continue
            para_blocks = [
                blk.strip()
                for blk in re.split(r"\n\s*\n", snippet)
                if len(blk.strip()) >= 40
                and not is_noisy_citation_line(blk.strip().splitlines()[0])
                and re.search(r"[.!?](?:\s|$)", blk.strip())
            ]
            clean_lines = [
                ln.strip() for ln in snippet.splitlines() if not is_noisy_citation_line(ln)
            ]
            lead_sentence = snippet.split(".")[0] + "." if "." in snippet else snippet[:400]
            candidates = [
                *para_blocks,
                *clean_lines,
                lead_sentence,
                *[ln.strip() for ln in snippet.splitlines() if len(ln.strip()) >= 20],
                snippet[:500],
            ]
            for raw_cand in candidates:
                cand = (
                    raw_cand
                    if len(raw_cand) <= 500
                    else (raw_cand[:500].rsplit(" ", 1)[0].strip() or raw_cand[:500])
                )
                if not cand:
                    continue
                cand_cit = _build_doc_citation_span(
                    chk, cand, all_chunks=all_chunks or fresh_chunks
                )
                if slicer.verify_doc_citation(
                    citation=cand_cit,
                    chunk_content=chk.verbatim_content,
                ).is_valid:
                    verified_citations.append(cand_cit)
                    break
        return verified_citations

    def generate_research_brief(
        self,
        user_prompt: str,
        domain_id: str | None = None,
        repo: Any = None,
        principal: PrincipalContext | None = None,
        bounce_back_feedback: str | None = None,
        pre_retrieved_chunks: list[DocChunkRecord] | None = None,
    ) -> DomainKnowledgeBrief | None:
        """Generates structured domain research brief with verified document citations."""
        _ = bounce_back_feedback
        resolved_domain = _resolve_default_domain(domain_id, role="research")
        return self.generate_domain_knowledge_brief(
            user_prompt=user_prompt,
            domain_id=resolved_domain,
            repo=repo,
            principal=principal,
            pre_retrieved_chunks=pre_retrieved_chunks,
        )

    def generate_domain_knowledge_brief(
        self,
        user_prompt: str,
        domain_id: str,
        repo: Any = None,
        principal: PrincipalContext | None = None,
        pre_retrieved_chunks: list[DocChunkRecord] | None = None,
        *,
        pre_retrieved_doc_scores: Mapping[str, float] | None = None,
        multi_doc_mode: bool | None = None,
        priority: GPUPriorityClass = GPUPriorityClass.P0,
        reranker: Any = None,
        embed_fn: Any = None,
        prompt_is_preformatted: bool = False,
        _out_retrieval_telemetry: dict[str, Any] | None = None,
    ) -> DomainKnowledgeBrief | None:
        """Synthesizes a domain-agnostic DomainKnowledgeBrief for any document/knowledge domain."""
        self._last_chunks_fed = 0
        self._last_retrieved_chunks = []
        self._last_doc_scores = {}
        self._gpu_degraded_reason = None
        effective_multi_doc_mode: bool | None = multi_doc_mode
        local_doc_scores: dict[str, float] = (
            {str(k): float(v) for k, v in pre_retrieved_doc_scores.items()}
            if pre_retrieved_doc_scores
            else {}
        )
        if _out_retrieval_telemetry is not None:
            _out_retrieval_telemetry.clear()
            _out_retrieval_telemetry["retrieved_chunks"] = []
            _out_retrieval_telemetry["doc_scores"] = {}
        has_injected_chunks = bool(prompt_is_preformatted or repo is None)
        can_call_mlx = (not self.simulate_gpu_overload) and (self.use_live_mlx or self.is_online())
        if has_injected_chunks and not self.offline_mode and can_call_mlx:
            try:
                mlx_kb: DomainKnowledgeBrief | None = None
                if self.gpu_quota_manager is not None and principal is not None:
                    with self.gpu_quota_manager.lease(
                        principal, priority=priority, estimated_tokens=1536
                    ):
                        if self.use_live_mlx:
                            raw_mlx = self._call_in_process_mlx(
                                user_prompt,
                                domain_id=domain_id,
                                max_tokens=2048,
                                principal=principal,
                            )
                            mlx_kb, _ = parse_domain_knowledge_brief_json(
                                raw_mlx,
                                domain_id=domain_id,
                                normalize_scalars=True,
                            )
                        else:
                            mlx_kb = self._call_mlx_domain_knowledge_brief(
                                user_prompt, domain_id, principal=principal, priority=priority
                            )
                elif self.use_live_mlx:
                    raw_mlx = self._call_in_process_mlx(
                        user_prompt,
                        domain_id=domain_id,
                        max_tokens=2048,
                        principal=principal,
                    )
                    mlx_kb, _ = parse_domain_knowledge_brief_json(
                        raw_mlx,
                        domain_id=domain_id,
                        normalize_scalars=True,
                    )
                else:
                    mlx_kb = self._call_mlx_domain_knowledge_brief(
                        user_prompt, domain_id, principal=principal, priority=priority
                    )
                if mlx_kb is not None and mlx_kb.verified_citations:
                    return mlx_kb
            except GPUOverloadError as exc:
                self._gpu_degraded_reason = f"gpu_quota_overload:{exc.scope}"
                logger.warning("GPU quota overload on DomainKnowledgeBrief (%s)", exc)
            except Exception as exc:
                self._gpu_degraded_reason = f"vllm_outage:{type(exc).__name__}"
                logger.warning(
                    "Local MLX DomainKnowledgeBrief synthesis failed (%s); falling back to RAG",
                    exc,
                )

        if repo is None:
            return None

        bound_repo = repo if isinstance(repo, BoundGraphRepository) else BoundGraphRepository(repo)
        domain_plugin = PluginRegistry.get_domain_plugin(domain_id)
        default_scopes = (
            domain_plugin.get_default_scopes()
            if domain_plugin is not None
            else ["public", "public_eng", "public_docs", f"domain:{domain_id}"]
        )
        active_principal = principal or PrincipalContext(
            user_id="local_gemma_knowledge",
            role=RoleType.ENGINEER,
            allowed_scopes=sorted({"public_eng", *default_scopes}),
        )
        plan = decompose_query_facets(user_prompt)
        if domain_plugin is not None and hasattr(domain_plugin, "expand_query_plan"):
            plan = domain_plugin.expand_query_plan(plan)

        if pre_retrieved_chunks is not None:
            chunks = list(pre_retrieved_chunks)
        else:
            raw_underlying = getattr(bound_repo, "_repo", bound_repo)
            chunks = []
            active_embed_fn = embed_fn
            if active_embed_fn is None and (self.use_live_mlx or self.is_online()):
                try:
                    from context_scout.retrieval.embedder import get_embedding_provider

                    _emb = getattr(self, "_cached_query_embedder", None)
                    if _emb is None:
                        _emb = get_embedding_provider()
                        self._cached_query_embedder = _emb

                    def _embed_q(txt: str) -> list[float]:
                        return list(_emb.embed_query(txt))

                    def _embed_q_batch(txts: list[str]) -> list[list[float]]:
                        return [list(v) for v in _emb.embed_batch(list(txts), is_query=True)]

                    _embed_q.embed_batch = _embed_q_batch  # type: ignore[attr-defined]
                    active_embed_fn = _embed_q
                except Exception as exc:
                    logger.debug("Query embedder unavailable (%s): %s", type(exc).__name__, exc)
                    active_embed_fn = None

            if (
                active_embed_fn is not None
                and hasattr(raw_underlying, "search_doc_chunks_hybrid_rrf")
                and hasattr(raw_underlying, "search_doc_chunks_lexical_exact")
            ):
                from context_scout.agents.workflow_pkg.agentic_doc_retriever import (
                    AgenticDocRetriever,
                )

                active_llm_complete_fn: Callable[[str, int], str] | None = None
                if not self.offline_mode and can_call_mlx:

                    def _agentic_llm_complete(prompt_txt: str, max_toks: int = 256) -> str:
                        if self.llm_backend is not None and self.llm_backend is not cast(Any, self):
                            return self.llm_backend.complete(
                                prompt=prompt_txt,
                                domain_id=domain_id,
                                max_tokens=max_toks,
                                principal=active_principal,
                                priority=priority,
                            )
                        if self.use_live_mlx:
                            lease_ctx: AbstractContextManager[Any] = (
                                self.gpu_quota_manager.lease(
                                    active_principal,
                                    priority=priority,
                                    estimated_tokens=max(128, max_toks),
                                )
                                if self.gpu_quota_manager is not None
                                else nullcontext()
                            )
                            with lease_ctx:
                                return self._call_in_process_mlx(
                                    prompt_txt,
                                    domain_id=domain_id,
                                    max_tokens=max_toks,
                                    principal=active_principal,
                                    use_helper_model=False,
                                )
                        return self.complete(
                            prompt=prompt_txt,
                            domain_id=domain_id,
                            max_tokens=max_toks,
                            principal=active_principal,
                            priority=priority,
                        )

                    active_llm_complete_fn = _agentic_llm_complete

                init_kwargs: dict[str, Any] = {
                    "repo": raw_underlying,
                    "reranker": reranker,
                    "embed_fn": active_embed_fn,
                    "max_hops": 3,
                }
                init_sig = inspect.signature(AgenticDocRetriever.__init__)
                if active_llm_complete_fn is not None and (
                    "llm_complete_fn" in init_sig.parameters
                    or any(
                        p.kind == inspect.Parameter.VAR_KEYWORD
                        for p in init_sig.parameters.values()
                    )
                ):
                    init_kwargs["llm_complete_fn"] = active_llm_complete_fn

                retriever_inst = AgenticDocRetriever(**init_kwargs)
                retrieve_kwargs: dict[str, Any] = {
                    "principal": active_principal,
                    "domain_id": domain_id,
                    "query": user_prompt,
                    "top_docs": 14,
                    "max_chunks_total": 28,
                }
                ret_sig = inspect.signature(retriever_inst.retrieve)
                if active_llm_complete_fn is not None and (
                    "llm_complete_fn" in ret_sig.parameters
                    or any(
                        p.kind == inspect.Parameter.VAR_KEYWORD for p in ret_sig.parameters.values()
                    )
                ):
                    retrieve_kwargs["llm_complete_fn"] = active_llm_complete_fn
                full_doc_target: Any = bound_repo
                for _ in range(3):
                    if hasattr(full_doc_target, "fetch_full_documents_by_ids"):
                        break
                    nxt_repo = getattr(full_doc_target, "_repo", None)
                    if nxt_repo is None or nxt_repo is full_doc_target:
                        break
                    full_doc_target = nxt_repo
                will_fetch_full_docs = (
                    not self.offline_mode
                    and (self.use_live_mlx or self.is_online())
                    and hasattr(full_doc_target, "fetch_full_documents_by_ids")
                )
                if will_fetch_full_docs and (
                    "skip_window_hydration" in ret_sig.parameters
                    or any(
                        p.kind == inspect.Parameter.VAR_KEYWORD for p in ret_sig.parameters.values()
                    )
                ):
                    retrieve_kwargs["skip_window_hydration"] = True

                ag_res = retriever_inst.retrieve(**retrieve_kwargs)
                if effective_multi_doc_mode is None and hasattr(ag_res, "multi_doc_mode"):
                    effective_multi_doc_mode = bool(ag_res.multi_doc_mode)
                chunks = list(ag_res.chunks)
                local_doc_scores = dict(ag_res.doc_scores)
                self._last_doc_scores = dict(local_doc_scores)
            if not chunks:
                if len(plan.facets) >= 2 or plan.is_acronym_query:
                    chunks = _stratified_doc_search(
                        bound_repo,
                        principal=active_principal,
                        domain_id=domain_id,
                        plan=plan,
                        per_facet_limit=10,
                        max_total=24,
                    )
                else:
                    chunks = bound_repo.search_visible_doc_chunks(
                        principal=active_principal,
                        domain_id=domain_id,
                        query_text=user_prompt,
                        limit=30,
                    )
        fresh_chunks = [
            c
            for c in chunks
            if not bool(getattr(c, "is_stale", False))
            and str((getattr(c, "metadata_json", None) or {}).get("noise_action", ""))
            .strip()
            .lower()
            not in {"exclude", "demote"}
        ]
        hydrate_target_repo: Any = bound_repo
        for _ in range(3):
            if hasattr(hydrate_target_repo, "fetch_full_documents_by_ids"):
                break
            nxt = getattr(hydrate_target_repo, "_repo", None)
            if nxt is None or nxt is hydrate_target_repo:
                break
            hydrate_target_repo = nxt
        model_id_str = str(getattr(self, "model_id", "") or "")
        single_max_docs, single_top_chars, single_later_chars, single_total_chars = (
            _single_doc_hydration_budget(model_id_str, doc_scores=local_doc_scores)
        )
        from context_scout.agents.workflow_pkg.full_doc_mapreduce import (
            hydrate_docs_and_promote_multidoc,
        )

        can_hydrate = bool(
            not has_injected_chunks
            and not self.offline_mode
            and (self.use_live_mlx or self.is_online())
            and hasattr(hydrate_target_repo, "fetch_full_documents_by_ids")
        )
        fresh_chunks, effective_multi_doc_mode, anchor_snippets_by_doc = (
            hydrate_docs_and_promote_multidoc(
                fresh_chunks=fresh_chunks,
                local_doc_scores=local_doc_scores,
                effective_multi_doc_mode=effective_multi_doc_mode,
                user_prompt=user_prompt,
                single_max_docs=single_max_docs,
                active_principal=active_principal,
                domain_id=domain_id,
                hydrate_target_repo=hydrate_target_repo,
                can_hydrate=can_hydrate,
            )
        )
        self._last_retrieved_chunks = list(fresh_chunks)
        self._last_chunks_fed = min(SYNTHESIS_MAX_CHUNKS, len(fresh_chunks))
        fed_doc_ids = {c.doc_id for c in fresh_chunks}
        local_doc_scores = {d: s for d, s in local_doc_scores.items() if d in fed_doc_ids}
        self._last_doc_scores = dict(local_doc_scores)
        if _out_retrieval_telemetry is not None:
            _out_retrieval_telemetry["retrieved_chunks"] = list(fresh_chunks)
            _out_retrieval_telemetry["doc_scores"] = dict(local_doc_scores)
            if effective_multi_doc_mode is not None:
                _out_retrieval_telemetry["multi_doc_mode"] = bool(effective_multi_doc_mode)
        chunks_by_id = {str(c.chunk_id): c for c in fresh_chunks}
        verified_citations = self._extract_verified_doc_citations(
            fresh_chunks,
            max_citations=max(12, len(plan.facets) * 2),
            diversify_docs=True,
            all_chunks=fresh_chunks,
        )
        if not verified_citations:
            return None

        query_facets, missing_aspects, completeness_ratio = _evaluate_query_plan_coverage(
            plan,
            doc_chunks=fresh_chunks[:SYNTHESIS_MAX_CHUNKS],
            code_slices=[],
            domain_id=domain_id,
        )
        all_facets_not_found = bool(
            query_facets and all(f.status == "not_found" for f in query_facets)
        )
        can_run_live_llm = bool(
            not has_injected_chunks
            and not self.offline_mode
            and (self.use_live_mlx or self.is_online())
        )
        # If ALL facets are not_found and no live LLM can verify semantics, abstain cleanly
        if all_facets_not_found and not can_run_live_llm:
            return None

        def _finalize_kb(
            kb: DomainKnowledgeBrief,
            *,
            mode: Literal[
                "live_qlora_json",
                "live_base_gemma4_json",
                "deterministic_extractive_fallback",
                "degraded_extractive_reranked",
            ],
        ) -> DomainKnowledgeBrief:
            for cit in kb.verified_citations:
                if not cit.full_section_content and cit.chunk_id in chunks_by_id:
                    cit.full_section_content = _stitch_section_content(
                        chunks_by_id[cit.chunk_id], fresh_chunks
                    )
            kb.brief_title = unicodedata.normalize("NFKC", kb.brief_title)
            kb.executive_summary = unicodedata.normalize("NFKC", kb.executive_summary)
            kb.core_findings_and_rules = [
                unicodedata.normalize("NFKC", r) for r in kb.core_findings_and_rules
            ]
            kb.query_facets = query_facets
            kb.missing_or_unverified_aspects = list(
                dict.fromkeys([*missing_aspects, *kb.missing_aspects])
            )
            kb.missing_aspects = list(kb.missing_or_unverified_aspects)
            kb.synthesis_mode = mode
            if missing_aspects and kb.sufficiency_verdict == "sufficient":
                if mode in ("deterministic_extractive_fallback", "degraded_extractive_reranked"):
                    kb.sufficiency_verdict = (
                        "insufficient" if completeness_ratio == 0.0 else "partial"
                    )
                elif not kb.verified_citations:
                    kb.sufficiency_verdict = "insufficient"
                elif completeness_ratio > 0.0:
                    kb.sufficiency_verdict = "partial"
            kb.completeness_ratio = (
                0.0 if kb.sufficiency_verdict == "insufficient" else completeness_ratio
            )
            kb.retriever_doc_scores = dict(local_doc_scores)
            kb.multi_doc_mode = effective_multi_doc_mode
            return kb

        slicer = DeterministicSlicer()
        if self.simulate_gpu_overload:
            self._gpu_degraded_reason = "gpu_overload_simulated"
        elif (
            not has_injected_chunks
            and not self.offline_mode
            and (self.use_live_mlx or self.is_online())
        ):
            _base_id, _adapter_p, uses_lora, _route_dec = self._resolve_domain_adapter(
                domain_id, principal=active_principal
            )
            live_mode: Literal["live_qlora_json", "live_base_gemma4_json"] = (
                "live_qlora_json" if uses_lora else "live_base_gemma4_json"
            )
            from context_scout.agents.workflow_pkg.full_doc_mapreduce import (
                format_reconstructed_full_docs_for_synthesis,
            )

            request_nonce = generate_untrusted_nonce()
            seen_doc_order = list(
                dict.fromkeys(
                    ch.doc_id for ch in fresh_chunks if (ch.verbatim_content or "").strip()
                )
            )
            ranked_doc_order = sorted(
                seen_doc_order,
                key=lambda did: (-float(local_doc_scores.get(did, 0.0)), seen_doc_order.index(did)),
            )
            if effective_multi_doc_mode is False:
                if is_compact_active_model(model_id_str):
                    fmt_top_count = 4
                elif single_max_docs <= 5:
                    fmt_top_count = 2
                else:
                    fmt_top_count = 3
                fmt_cfg = (
                    single_max_docs,
                    fmt_top_count,
                    single_top_chars,
                    single_later_chars,
                    single_total_chars,
                )
            else:
                fmt_cfg = (14, 5, 5_500, 1_500, MULTI_DOC_SINGLE_SHOT_MAX_CHARS)
            fmt_max_docs, fmt_top_n, fmt_top_c, fmt_later_c, fmt_total_c = fmt_cfg
            target_doc_ids = ranked_doc_order[:fmt_max_docs]
            alias_map: dict[str, DocChunkRecord] | None = None if uses_lora else {}
            chunk_lines = format_reconstructed_full_docs_for_synthesis(
                fresh_chunks,
                user_prompt=user_prompt,
                doc_scores=local_doc_scores,
                max_docs=fmt_max_docs,
                top_doc_count=fmt_top_n,
                max_chars_top_docs=fmt_top_c,
                max_chars_later_docs=fmt_later_c,
                max_total_chars=fmt_total_c,
                nonce=request_nonce,
                anchor_snippets_by_doc=anchor_snippets_by_doc,
                out_chunk_alias_map=alias_map,
            )
            if not chunk_lines:
                chunk_lines = [
                    f"Retrieved Corpus Chunk (chunk_id={c.chunk_id}):\n"
                    + frame_untrusted_content(
                        (
                            f"doc_id: {c.doc_id}\n"
                            f"doc_title: {c.doc_title}\n"
                            f"source_uri: {c.source_uri}\n"
                            f"section_heading: {c.section_heading}\n"
                            f"verbatim_quote: {json.dumps(c.verbatim_quote)}"
                        ),
                        source_id=str(c.chunk_id),
                        domain_id=domain_id,
                        nonce=request_nonce,
                    )
                    for c in verified_citations[:6]
                ]
            use_overflow_mr = should_use_overflow_mapreduce(
                target_doc_ids=target_doc_ids,
                rendered_lines=chunk_lines,
                multi_doc_mode=effective_multi_doc_mode,
                hydrated_chars=sum(len(line) for line in chunk_lines),
            )
            self._last_chunks_fed = len(chunk_lines)
            rag_prompt = build_synthesis_prompt_for_mode(
                uses_lora=uses_lora,
                user_prompt=user_prompt,
                domain_id=domain_id,
                chunk_lines=chunk_lines,
                request_nonce=request_nonce,
                multi_doc_mode=effective_multi_doc_mode,
            )
            brief_parser = make_synthesis_brief_parser(
                uses_lora=uses_lora, chunk_alias_map=alias_map
            )
            try:
                rag_kb: DomainKnowledgeBrief | None = None
                stage_r_max_tokens = resolve_brief_synthesis_max_tokens(effective_multi_doc_mode)

                def _run_mr_complete(prompt_txt: str, max_tokens: int = 2048) -> str:
                    eff_tokens = (
                        stage_r_max_tokens
                        if (effective_multi_doc_mode is True and max_tokens >= 2048)
                        else max_tokens
                    )
                    if self.use_live_mlx:
                        return self._call_in_process_mlx(
                            prompt_txt,
                            domain_id=domain_id,
                            max_tokens=eff_tokens,
                            principal=active_principal,
                        )
                    if self.llm_backend is not None and self.llm_backend is not cast(Any, self):
                        return self.llm_backend.complete(
                            prompt=prompt_txt,
                            domain_id=domain_id,
                            max_tokens=eff_tokens,
                            principal=active_principal,
                            priority=priority,
                        )
                    return self._call_mlx_raw(
                        prompt_txt,
                        domain_id=domain_id,
                        max_tokens=eff_tokens,
                        principal=active_principal,
                    )

                def _run_live_mlx_with_repair() -> DomainKnowledgeBrief | None:
                    raw_mlx = self._call_in_process_mlx(
                        rag_prompt,
                        domain_id=domain_id,
                        max_tokens=stage_r_max_tokens,
                        principal=active_principal,
                    )
                    parsed_kb = brief_parser(
                        raw_mlx,
                        domain_id=domain_id,
                        candidate_chunks=None,
                        live_mode=live_mode,
                    )
                    if parsed_kb is not None:
                        return parsed_kb
                    repair_prompt, json_prefix, repair_tokens = build_json_suffix_repair_prompt(
                        rag_prompt, raw_mlx
                    )
                    repaired_raw = self._call_in_process_mlx(
                        repair_prompt,
                        domain_id=domain_id,
                        max_tokens=repair_tokens,
                        principal=active_principal,
                    )
                    return parse_suffix_repaired_brief(
                        repaired_raw,
                        json_prefix,
                        domain_id=domain_id,
                        live_mode=live_mode,
                        parse_fn=brief_parser,
                    )

                def _dispatch_live_brief() -> tuple[DomainKnowledgeBrief | None, bool]:
                    if use_overflow_mr:
                        hook_tok = _BATCH_HOOK_CTX.set(None)
                        try:
                            batch_fn = resolve_mr_batch_fn(
                                self, domain_id=domain_id, principal=active_principal
                            )
                            mr_fn = full_doc_mapreduce.synthesize_mapreduce_domain_brief
                            mr_kb, mr_fed, mr_scores = mr_fn(
                                user_prompt=user_prompt,
                                domain_id=domain_id,
                                chunks=fresh_chunks,
                                doc_scores=local_doc_scores,
                                multi_doc_mode=effective_multi_doc_mode,
                                llm_complete_fn=_run_mr_complete,
                                slicer=slicer,
                                extract_verified_citations_fn=self._extract_verified_doc_citations,
                                live_mode=live_mode,
                                parse_brief_fn=brief_parser,
                                anchor_snippets_by_doc=anchor_snippets_by_doc,
                                single_max_docs=min(14, max(10, len(target_doc_ids))),
                                llm_batch_complete_fn=batch_fn,
                                use_compact_wire=not uses_lora,
                            )
                        finally:
                            _BATCH_HOOK_CTX.reset(hook_tok)
                        if mr_kb is not None:
                            self._last_chunks_fed = mr_fed
                            self._last_doc_scores = dict(mr_scores)
                            return mr_kb, True
                    if self.use_live_mlx:
                        return _run_live_mlx_with_repair(), False
                    return (
                        self._call_mlx_domain_knowledge_brief(
                            rag_prompt,
                            domain_id,
                            principal=active_principal,
                            priority=priority,
                            parse_fn=None if uses_lora else brief_parser,
                            max_tokens=stage_r_max_tokens,
                        ),
                        False,
                    )

                mr_succeeded = False
                if self.gpu_quota_manager is not None:
                    with self.gpu_quota_manager.lease(
                        active_principal,
                        priority=priority,
                        estimated_tokens=stage_r_max_tokens,
                    ):
                        rag_kb, mr_succeeded = _dispatch_live_brief()
                else:
                    rag_kb, mr_succeeded = _dispatch_live_brief()
                if rag_kb is not None:
                    if self._last_doc_scores:
                        local_doc_scores = dict(self._last_doc_scores)
                    if not mr_succeeded:
                        anchored = _anchor_quotes_to_chunks(
                            kb=rag_kb,
                            all_chunks=fresh_chunks,
                            slicer=slicer,
                            extract_verified_citations_fn=self._extract_verified_doc_citations,
                            chunk_alias_map=alias_map,
                        )
                        apply_false_abstention_guard(rag_kb, anchored)
                    else:
                        from context_scout.agents.workflow_pkg.mlx_synthesis_telemetry import (
                            get_mlx_synthesis_telemetry,
                            set_mlx_synthesis_telemetry,
                        )

                        cur_telem = get_mlx_synthesis_telemetry()
                        if int(cur_telem.get("llm_calls", 0) or 0) > 0:
                            set_mlx_synthesis_telemetry(
                                {**cur_telem, "used_overflow_mapreduce": True}
                            )
                    return _finalize_kb(rag_kb, mode=live_mode)
            except GPUOverloadError as exc:
                self._gpu_degraded_reason = f"gpu_quota_overload:{exc.scope}"
                logger.warning("GPU quota overload on DomainKnowledgeBrief RAG (%s)", exc)
            except Exception as exc:
                self._gpu_degraded_reason = f"vllm_outage:{type(exc).__name__}"
                logger.warning(
                    "Live MLX DomainKnowledgeBrief RAG synthesis failed (%s); using fallback",
                    exc,
                )
        elif (
            not has_injected_chunks
            and not self.offline_mode
            and self._has_configured_live_backend()
        ):
            self._gpu_degraded_reason = "vllm_endpoint_unreachable"

        if all_facets_not_found:
            return None

        fallback_mode: Literal[
            "deterministic_extractive_fallback", "degraded_extractive_reranked"
        ] = (
            "degraded_extractive_reranked"
            if self._gpu_degraded_reason is not None
            else "deterministic_extractive_fallback"
        )

        if domain_plugin is not None:
            plugin_res = domain_plugin.synthesize_research_brief(
                user_prompt=user_prompt,
                domain_id=domain_id,
                chunks=fresh_chunks,
                verified_citations=verified_citations,
            )
            if isinstance(plugin_res, DomainKnowledgeBrief):
                return _finalize_kb(plugin_res, mode=fallback_mode)

        fallback_kb = _build_domain_brief_from_citations(
            user_prompt=user_prompt,
            domain_id=domain_id,
            citations=verified_citations,
            chunks_by_id=chunks_by_id,
        )
        return _finalize_kb(fallback_kb, mode=fallback_mode)
