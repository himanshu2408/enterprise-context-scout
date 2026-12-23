"""Thin V3 retrieval orchestrator: channels -> pool -> rerank -> verify -> hydrate."""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from opentelemetry import trace

from context_scout.retrieval_v3.contracts import (
    CandidateRef,
    PipelineConfig,
    PipelineResult,
    RetrievalChannel,
    TokenizerLike,
    VerificationRecord,
)
from context_scout.retrieval_v3.hydrate import build_hydrated_context
from context_scout.retrieval_v3.pool import apply_soft_source_boost, rrf_fuse
from context_scout.retrieval_v3.rerank import LogitCascadeReranker
from context_scout.retrieval_v3.verify import PointwiseB3Verifier

_TRACER = trace.get_tracer("context_scout.retrieval_v3")
DocLoader = Callable[..., dict[str, dict[str, Any]]]


class RetrievalV3Pipeline:
    """Executes the adopted V3 retrieval recipe (B1_deep_logit + P5.7c token-routed hydrate)."""

    def __init__(
        self,
        *,
        config: PipelineConfig,
        v1_dense: RetrievalChannel,
        v2_dense: RetrievalChannel,
        whole_doc_lexical: RetrievalChannel,
        doc_loader: DocLoader,
        reranker: LogitCascadeReranker | None = None,
        verifier: PointwiseB3Verifier | None = None,
        router_probs_fn: Callable[[str], Mapping[str, float] | None] | None = None,
        tokenizer: TokenizerLike | None = None,
    ) -> None:
        self._cfg, self._v1, self._v2, self._lex = config, v1_dense, v2_dense, whole_doc_lexical
        self._doc_loader, self._reranker, self._verifier = doc_loader, reranker, verifier
        self._router_probs_fn, self._tokenizer = router_probs_fn, tokenizer

    def run(
        self,
        query: str,
        *,
        tenant_id: str,
        principal_scopes: Sequence[str],
        doc_sources: Mapping[str, str] | None = None,
    ) -> PipelineResult:
        if not tenant_id or not str(tenant_id).strip():
            raise ValueError("tenant_id is required (fail-closed RLS)")
        scopes = [str(s).strip() for s in principal_scopes if str(s).strip()]
        if not scopes:
            raise ValueError("principal_scopes must be non-empty (fail-closed ACL)")
        lat: dict[str, float] = {}
        errors: list[str] = []
        with _TRACER.start_as_current_span("retrieval_v3.run") as span:
            t = time.perf_counter()
            v1_ids, v2_ids, lx_ids = (
                ch.search(query, tenant_id=tenant_id, principal_scopes=scopes, top_k=300)
                for ch in (self._v1, self._v2, self._lex)
            )
            lat["pool_channels_ms"] = round((time.perf_counter() - t) * 1000.0, 2)
            t = time.perf_counter()
            fused = rrf_fuse(
                {"v1_dense": v1_ids, "v2_dense": v2_ids, "whole_doc_lexical": lx_ids},
                rrf_k=self._cfg.rrf_k,
                top_k=self._cfg.pool_top_k,
            )
            pool_ids = [d for d, _ in fused]
            if self._router_probs_fn is not None and doc_sources:
                probs = self._router_probs_fn(query)
                if probs:
                    pool_ids = apply_soft_source_boost(
                        {"q": pool_ids},
                        doc_sources,
                        {"q": probs},
                        rrf_k=self._cfg.rrf_k,
                        boost_alpha=self._cfg.router_boost_alpha,
                        top_k=self._cfg.pool_top_k,
                    )["q"]
            lat["pool_fuse_ms"] = round((time.perf_counter() - t) * 1000.0, 2)
            t = time.perf_counter()
            docs_map = self._doc_loader(pool_ids, tenant_id=tenant_id, principal_scopes=scopes)
            doc_texts = {did: str(d.get("content") or "") for did, d in docs_map.items()}
            src_map = {did: str(d.get("source_type") or "") for did, d in docs_map.items()}
            lat["doc_load_ms"] = round((time.perf_counter() - t) * 1000.0, 2)
            t = time.perf_counter()
            if self._reranker is not None and pool_ids:
                candidates = self._reranker.rerank(query, pool_ids, doc_texts, doc_sources=src_map)
            else:
                candidates = [
                    CandidateRef(doc_id=d, rank=i, source_type=src_map.get(d, ""))
                    for i, d in enumerate(pool_ids, start=1)
                    if d in docs_map
                ]
            lat["rerank_ms"] = round((time.perf_counter() - t) * 1000.0, 2)

            t = time.perf_counter()
            verifications: list[VerificationRecord] = []
            if self._verifier is not None and self._cfg.verify_top_k > 0:
                for cand in candidates[: self._cfg.verify_top_k]:
                    if (doc := docs_map.get(cand.doc_id)) is None:
                        continue
                    rec = self._verifier.verify_one(
                        query,
                        cand.doc_id,
                        str(doc.get("source_type") or ""),
                        str(doc.get("title") or ""),
                        str(doc.get("content") or ""),
                    )
                    if rec.error:
                        errors.append(f"verify:{cand.doc_id}:{rec.error}")
                    verifications.append(rec)
            abstain = PointwiseB3Verifier.compute_abstain_signal(verifications)
            lat["verify_ms"] = round((time.perf_counter() - t) * 1000.0, 2)

            t = time.perf_counter()
            hydrated = build_hydrated_context(
                query,
                [c.model_dump() for c in candidates],
                docs_map,
                tokenizer=self._tokenizer,
                single_top_k=self._cfg.single_top_k,
                multi_base_top_k=self._cfg.multi_base_top_k,
                heavy_raw_token_threshold=self._cfg.heavy_raw_token_threshold,
                heavy_doc_token_budget=self._cfg.heavy_doc_token_budget,
            )
            lat["hydrate_ms"] = round((time.perf_counter() - t) * 1000.0, 2)
            span.set_attribute("retrieval_v3.pool_size", len(pool_ids))
            span.set_attribute("retrieval_v3.route", hydrated.route)
            span.set_attribute("retrieval_v3.raw_doc_tokens", hydrated.raw_doc_tokens)
            return PipelineResult(
                query=query,
                pool_doc_ids=pool_ids,
                candidates=candidates,
                verifications=verifications,
                abstention_signal=abstain,
                hydrated_context=hydrated,
                stage_latencies_ms=lat,
                errors=errors,
            )
