"""Whole-document hybrid retrieval & SSE bridge helpers for `/scout/query` and `/scout/stream`."""

from __future__ import annotations

import logging
from typing import Any

from context_scout.agents.intent_router import SourceFilter
from context_scout.schemas.contracts import (
    ImplementationContextPack,
    InsufficientContextDiagnostic,
    PrincipalContext,
)

logger = logging.getLogger(__name__)


def _resolve_whole_doc_llm_backend(local_client: Any) -> Any | None:
    """Returns a live whole-doc synthesis backend or None (fail-closed, never fabricates)."""
    if local_client is None or getattr(local_client, "offline_mode", False):
        return None
    if hasattr(local_client, "generate") and callable(local_client.generate):
        return local_client
    endpoint = str(getattr(local_client, "endpoint_url", "") or "").rstrip("/")
    if endpoint.endswith("/v1"):
        endpoint = endpoint[:-3]
    if endpoint and hasattr(local_client, "is_online"):
        try:
            if bool(local_client.is_online()):
                from context_scout.whole_doc.verify import OpenAICompatibleLLMBackend

                model_id = str(getattr(local_client, "model_id", "") or "google/gemma-4-26B-A4B-it")
                return OpenAICompatibleLLMBackend(base_url=endpoint, model_id=model_id)
        except Exception as exc:
            logger.debug(
                "Whole-doc LLM backend online probe failed (%s): %s", type(exc).__name__, exc
            )
    return None


def _emit_whole_doc_stage_events(
    push_stage_event: Any,
    result: ImplementationContextPack | InsufficientContextDiagnostic,
    meta: dict[str, Any],
    allowed_scopes: list[str],
) -> None:
    """Emits accurate live Stages 1-4 SSE events for whole-doc hybrid retrieval."""
    scopes_count = len(allowed_scopes)
    channels = ", ".join(str(c) for c in (meta.get("context_scout.retrieval_channels") or []))
    route = str(meta.get("context_scout.packing_route") or "single_15")
    docs_n = int(meta.get("context_scout.whole_docs_retrieved") or 0)
    target_dom = str(meta.get("context_scout.whole_doc_domain_id") or result.domain_id)
    warns = list(meta.get("context_scout.reranker_warnings") or [])
    warn_suffix = f" (warnings: {', '.join(str(w) for w in warns)})" if warns else ""

    push_stage_event(
        {
            "event_type": "stage_update",
            "stage": 1,
            "stage_name": "Stage 1: Auth, Guardrail & Query Plan",
            "status": "completed",
            "details": (
                f"Authorized '{target_dom}' under PostgreSQL 17 RLS ({scopes_count} scopes); "
                "routed to whole-doc hybrid engine."
            ),
        }
    )
    push_stage_event(
        {
            "event_type": "stage_update",
            "stage": 2,
            "stage_name": "Stage 2: Whole-Doc Hybrid Retrieval",
            "status": "completed",
            "details": (
                f"Retrieved {docs_n} whole doc(s) via [{channels or 'pg_whole_doc_lexical'}] "
                f"(route={route}){warn_suffix}."
            ),
        }
    )
    if isinstance(result, ImplementationContextPack):
        push_stage_event(
            {
                "event_type": "stage_update",
                "stage": 3,
                "stage_name": "Stage 3: Local Synthesis & Citation Grounding",
                "status": "completed",
                "details": (
                    f"Synthesized grounded brief with {len(result.supporting_doc_citations)} "
                    "verbatim-verified citation(s) ($0 paid tokens)."
                ),
            }
        )
        push_stage_event(
            {
                "event_type": "stage_update",
                "stage": 4,
                "stage_name": "Stage 4: Pre-Flight Sufficiency Gate",
                "status": "completed",
                "details": (
                    f"Verified citations and RLS scope isolation for '{target_dom}'; "
                    f"packed {result.pack_token_count:,} token(s)."
                ),
            }
        )
    else:
        push_stage_event(
            {
                "event_type": "stage_update",
                "stage": 3,
                "stage_name": "Stage 3: Local Synthesis & Citation Grounding",
                "status": "failed",
                "details": f"Abstained fail-closed ($0 paid tokens): {result.reason}",
            }
        )
        push_stage_event(
            {
                "event_type": "stage_update",
                "stage": 4,
                "stage_name": "Stage 4: Pre-Flight Sufficiency Gate",
                "status": "failed",
                "details": f"$0 abstention ({result.failure_check or 'insufficient_context'}).",
            }
        )


def _try_run_whole_doc_query(
    *,
    repo: Any,
    principal: PrincipalContext,
    domain_id: str,
    query: str,
    trace_id: str,
    source_filter: SourceFilter,
    local_client: Any,
    registry: Any | None = None,
) -> tuple[ImplementationContextPack | InsufficientContextDiagnostic, dict[str, Any]] | None:
    """Routes whole_documents-populated domains (including federated_all) through whole_doc.

    Code-primary domains querying offline fall through to `ScoutWorkflow` (deterministic
    AST + doc retrieval without LLM synthesis); document-primary domains always route
    through `LiveWholeDocService` and fail closed with `MODEL_UNAVAILABLE` when offline.
    """
    if source_filter not in {"all", "wiki"}:
        return None
    conn_mgr = getattr(repo, "connection_manager", None)
    if conn_mgr is None:
        return None
    from context_scout.config import ScoutSettings
    from context_scout.whole_doc.live_service import (
        LiveWholeDocService,
        build_configured_reranker,
        has_whole_docs,
        query_whole_doc_counts,
    )

    cfg = ScoutSettings()
    llm_backend = _resolve_whole_doc_llm_backend(local_client)
    if domain_id != "federated_all" and llm_backend is None and registry is not None:
        try:
            manifest = registry.get(domain_id, principal=principal)
        except Exception:
            try:
                manifest = registry.get(domain_id)
            except Exception as exc:
                logger.debug("Manifest lookup skipped for '%s': %s", domain_id, exc)
                manifest = None
        if (
            manifest is not None
            and getattr(getattr(manifest, "authority_rules", None), "primary_truth_source", None)
            == "code"
        ):
            return None

    reranker, rerank_warnings = build_configured_reranker(cfg, preserve_tail_after_k=25)
    svc = LiveWholeDocService(conn_mgr, settings=cfg)

    target_domain = domain_id
    if domain_id == "federated_all":
        counts = query_whole_doc_counts(conn_mgr, principal)
        whole_doc_domains = sorted(dom for dom, cnt in counts.items() if cnt > 0)
        if not whole_doc_domains:
            return None
        best_pair: tuple[int, str, Any, Any] | None = None
        for cand_dom in whole_doc_domains:
            cand_res, cand_ret = svc.run_query_pack(
                query,
                principal=principal,
                domain_id=cand_dom,
                trace_id=trace_id,
                llm_backend=llm_backend,
                reranker=reranker,
            )
            doc_hits = len(cand_ret.hydrated.documents)
            if doc_hits == 0:
                continue
            score = doc_hits + (100 if isinstance(cand_res, ImplementationContextPack) else 0)
            if best_pair is None or score > best_pair[0]:
                best_pair = (score, cand_dom, cand_res, cand_ret)
        if best_pair is None:
            return None
        _, target_domain, res, whole_doc_ret = best_pair
    else:
        if not has_whole_docs(conn_mgr, principal, domain_id):
            return None
        res, whole_doc_ret = svc.run_query_pack(
            query,
            principal=principal,
            domain_id=target_domain,
            trace_id=trace_id,
            llm_backend=llm_backend,
            reranker=reranker,
        )

    all_warnings = list(dict.fromkeys([*whole_doc_ret.warnings, *rerank_warnings]))
    meta: dict[str, Any] = {
        "context_scout.retrieval_engine": "whole_doc_hybrid",
        "context_scout.whole_doc_domain_id": target_domain,
        "context_scout.packing_route": whole_doc_ret.hydrated.route,
        "context_scout.retrieval_channels": list(whole_doc_ret.channels_used),
        "context_scout.whole_docs_retrieved": len(whole_doc_ret.hydrated.documents),
        "context_scout.reranker_warnings": all_warnings,
    }
    return res, meta


__all__ = [
    "_emit_whole_doc_stage_events",
    "_resolve_whole_doc_llm_backend",
    "_try_run_whole_doc_query",
]
