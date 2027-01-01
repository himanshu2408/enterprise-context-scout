"""Live FORCE-RLS whole-document retrieval service for FastAPI, MCP, and CLI.

Guarantees:
1. All DB reads run strictly under the caller's `PrincipalContext` (`NOBYPASSRLS`).
2. `PGWholeDocLexicalChannel` is ALWAYS fused alongside optional `BM25sLexicalChannel`
   so restricted-scope callers never suffer post-filter starvation on large domains.
3. Offline synthesis LLM never fabricates answers — returns fail-closed
   `InsufficientContextDiagnostic(is_abstention=True, paid_tokens_spent=0)`.
"""

from __future__ import annotations

import logging
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from context_scout.agents.preflight_pkg.constants_and_state import _validate_domain_slug
from context_scout.config import ScoutSettings
from context_scout.db.session import RLSConnectionManager
from context_scout.retrieval.embedder import get_embedding_provider
from context_scout.schemas.contracts import (
    DocCitationSpan,
    DomainKnowledgeBrief,
    ImplementationContextPack,
    InsufficientContextDiagnostic,
    MissingItemRecord,
    PreFlightValidationReport,
    PrincipalContext,
    StageConfidence,
)
from context_scout.whole_doc.channels import (
    BM25sLexicalChannel,
    DenseChunkChannel,
    PGWholeDocLexicalChannel,
    fetch_whole_docs_by_ids,
)
from context_scout.whole_doc.contracts import (
    CandidateRef,
    HydratedContext,
    PipelineConfig,
)
from context_scout.whole_doc.hydrate import build_hydrated_context, parse_synthesis_response
from context_scout.whole_doc.pool import rrf_fuse
from context_scout.whole_doc.rerank import (
    LogitCascadeReranker,
    MLXQwenRerankBackend,
    OpenAICompatibleRerankBackend,
)
from context_scout.whole_doc.verify import verify_quote_verbatim

logger = logging.getLogger(__name__)


def has_whole_docs(
    rls_pool: RLSConnectionManager,
    principal: PrincipalContext,
    domain_id: str,
) -> bool:
    """Returns True when principal can see at least 1 row in `whole_documents` for domain."""
    try:
        with rls_pool.scoped_transaction(principal, enable_hnsw_iterative_scan=False) as conn:
            row = conn.execute(
                "SELECT 1 FROM whole_documents WHERE domain_id = %s LIMIT 1;",
                (domain_id,),
            ).fetchone()
        return row is not None
    except Exception as exc:
        logger.debug(
            "has_whole_docs check skipped for '%s' (%s): %s",
            domain_id,
            type(exc).__name__,
            exc,
        )
        return False


def query_whole_doc_counts(
    rls_pool: RLSConnectionManager,
    principal: PrincipalContext,
) -> dict[str, int]:
    """Returns visible `whole_documents` row counts per domain under caller's FORCE RLS."""
    counts: dict[str, int] = {}
    try:
        with rls_pool.scoped_transaction(principal, enable_hnsw_iterative_scan=False) as conn:
            rows = conn.execute(
                "SELECT domain_id, COUNT(*) FROM whole_documents GROUP BY domain_id;"
            ).fetchall()
        for dom_id, cnt in rows:
            counts[str(dom_id)] = int(cnt) if isinstance(cnt, (int, str)) else 0
    except Exception as exc:
        logger.debug("query_whole_doc_counts skipped (%s): %s", type(exc).__name__, exc)
    return counts


def fetch_allowed_doc_ids(
    rls_pool: RLSConnectionManager,
    principal: PrincipalContext,
    domain_id: str,
) -> frozenset[str]:
    """Returns the SQL FORCE-RLS visible doc_id set used to scope external BM25s retrieval."""
    with rls_pool.scoped_transaction(principal, enable_hnsw_iterative_scan=False) as conn:
        rows = conn.execute(
            "SELECT doc_id FROM whole_documents WHERE domain_id = %s;",
            (domain_id,),
        ).fetchall()
    return frozenset(str(r[0]) for r in rows)


def detect_domain_dense_space(
    rls_pool: RLSConnectionManager,
    principal: PrincipalContext,
    domain_id: str,
) -> tuple[str | None, int | None]:
    """Detects the dominant visible `(embedding_space_id, dim)` in `doc_chunks` for domain."""
    try:
        with rls_pool.scoped_transaction(principal, enable_hnsw_iterative_scan=False) as conn:
            row = conn.execute(
                "SELECT embedding_space_id, vector_dims(embedding_halfvec) AS dims, COUNT(*) "
                "FROM doc_chunks "
                "WHERE domain_id = %s AND NOT is_stale AND embedding_halfvec IS NOT NULL "
                "GROUP BY 1, 2 ORDER BY 3 DESC LIMIT 1;",
                (domain_id,),
            ).fetchone()
        if row is None:
            return None, None
        space_id = str(row[0]) if row[0] else None
        dims = int(str(row[1])) if row[1] is not None else None
        return space_id, dims
    except Exception as exc:
        logger.debug(
            "detect_domain_dense_space failed for '%s' (%s): %s",
            domain_id,
            type(exc).__name__,
            exc,
        )
        return None, None


def verify_whole_doc_quote(
    rls_pool: RLSConnectionManager,
    principal: PrincipalContext,
    domain_id: str,
    doc_id: str,
    verbatim_quote: str,
) -> dict[str, Any]:
    """Verifies a verbatim quote strictly against caller-visible `whole_documents` content."""
    if not verbatim_quote or not verbatim_quote.strip():
        return {
            "domain_id": domain_id,
            "chunk_id": doc_id,
            "doc_id": doc_id,
            "verified": False,
            "is_valid": False,
            "token_overlap_ratio": 0.0,
            "reason": "Verbatim quote cannot be empty.",
        }
    with rls_pool.scoped_transaction(principal, enable_hnsw_iterative_scan=False) as conn:
        row = conn.execute(
            "SELECT doc_id, doc_title, source_type, content "
            "FROM whole_documents WHERE domain_id = %s AND doc_id = %s LIMIT 1;",
            (domain_id, doc_id),
        ).fetchone()
    if row is None:
        return {
            "domain_id": domain_id,
            "chunk_id": doc_id,
            "doc_id": doc_id,
            "verified": False,
            "is_valid": False,
            "token_overlap_ratio": 0.0,
            "reason": f"Document '{doc_id}' not found or not visible to principal.",
        }
    found_id, title, _src, content = str(row[0]), str(row[1] or ""), str(row[2] or ""), str(row[3])
    ok = verify_quote_verbatim(verbatim_quote, content)
    return {
        "domain_id": domain_id,
        "chunk_id": found_id,
        "doc_id": found_id,
        "doc_title": title,
        "verified": ok,
        "is_valid": ok,
        "matched_source_segment": verbatim_quote.strip() if ok else "",
        "token_overlap_ratio": 1.0 if ok else 0.0,
    }


def _fetch_linked_chunk_ids(
    rls_pool: RLSConnectionManager,
    principal: PrincipalContext,
    domain_id: str,
    doc_ids: list[str],
) -> dict[str, tuple[str, str, str]]:
    """Maps `doc_id` -> `(chunk_id, source_uri, section_heading)` for visible `doc_chunks`."""
    if not doc_ids:
        return {}
    out: dict[str, tuple[str, str, str]] = {}
    try:
        with rls_pool.scoped_transaction(principal, enable_hnsw_iterative_scan=False) as conn:
            rows = conn.execute(
                "SELECT DISTINCT ON (doc_id) doc_id, chunk_id, source_uri, section_heading "
                "FROM doc_chunks "
                "WHERE domain_id = %s AND doc_id = ANY(%s::text[]) AND NOT is_stale "
                "ORDER BY doc_id, chunk_ordinal ASC;",
                (domain_id, doc_ids),
            ).fetchall()
        for did, cid, uri, sec in rows:
            out[str(did)] = (str(cid), str(uri or f"doc://{domain_id}/{did}"), str(sec or "full"))
    except Exception as exc:
        logger.debug("Linked chunk lookup skipped (%s): %s", type(exc).__name__, exc)
    return out


def _model_id_for_space(space_id: str | None, fallback_model_id: str) -> str:
    if not space_id:
        return fallback_model_id
    low = space_id.lower()
    if low.startswith("qwen3-embedding-0.6b"):
        return "Qwen/Qwen3-Embedding-0.6B"
    if low.startswith("embeddinggemma-2"):
        return "google/embeddinggemma-2"
    if low.startswith("bge-m3"):
        return "BAAI/bge-m3"
    return fallback_model_id


@dataclass
class WholeDocRetrievalResponse:
    """Output of `LiveWholeDocService.retrieve()`."""

    domain_id: str
    query: str
    hydrated: HydratedContext
    candidates: list[CandidateRef]
    channels_used: list[str]
    linked_chunks: dict[str, tuple[str, str, str]] = field(default_factory=dict)
    stage_latencies_ms: dict[str, float] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)


def build_configured_reranker(
    settings: ScoutSettings | None = None,
    *,
    preserve_tail_after_k: int = 25,
) -> tuple[LogitCascadeReranker | None, list[str]]:
    """Builds the configured whole-doc cross-encoder reranker with fail-closed warnings.

    Never silently drops an explicitly configured reranker endpoint/provider.
    """
    cfg = settings or ScoutSettings()
    warnings: list[str] = []
    provider = str(cfg.reranker_provider or "auto").strip().lower()
    model_id = str(cfg.reranker_model_id or "").strip()
    endpoint = str(cfg.reranker_endpoint_url or "").strip()

    if endpoint:
        try:
            s1 = OpenAICompatibleRerankBackend(
                base_url=endpoint,
                model_id=model_id or "BAAI/bge-reranker-v2-m3",
                api_key=cfg.reranker_api_key,
                timeout_s=float(cfg.reranker_timeout_seconds),
            )
            s2 = None
            if cfg.reranker_stage2_model_id:
                s2 = OpenAICompatibleRerankBackend(
                    base_url=endpoint,
                    model_id=cfg.reranker_stage2_model_id,
                    api_key=cfg.reranker_api_key,
                    timeout_s=float(cfg.reranker_timeout_seconds),
                )
            return (
                LogitCascadeReranker(
                    stage1_scorers=[s1],
                    stage2_scorer=s2,
                    stage2_top_k=cfg.reranker_stage2_top_n,
                    preserve_tail_after_k=preserve_tail_after_k,
                ),
                warnings,
            )
        except Exception as exc:
            msg = f"reranker_unavailable:{type(exc).__name__}:{exc}"
            logger.warning("Configured whole-doc reranker endpoint failed init: %s", msg)
            warnings.append(msg)
            return None, warnings

    if provider in {"mlx", "mlx-cascade"} and "qwen3-reranker" in model_id.lower():
        try:
            s1_mlx = MLXQwenRerankBackend(
                model_id=model_id,
                max_length=cfg.reranker_stage1_max_length,
            )
            s2_mlx = None
            if cfg.reranker_stage2_model_id and "qwen3-reranker" in (
                cfg.reranker_stage2_model_id.lower()
            ):
                s2_mlx = MLXQwenRerankBackend(
                    model_id=cfg.reranker_stage2_model_id,
                    max_length=cfg.reranker_stage2_max_length,
                )
            return (
                LogitCascadeReranker(
                    stage1_scorers=[s1_mlx],
                    stage2_scorer=s2_mlx,
                    stage2_top_k=cfg.reranker_stage2_top_n,
                    preserve_tail_after_k=preserve_tail_after_k,
                ),
                warnings,
            )
        except Exception as exc:
            msg = f"reranker_unavailable:{type(exc).__name__}:{exc}"
            logger.warning("Configured MLX whole-doc reranker failed init: %s", msg)
            warnings.append(msg)
            return None, warnings

    if provider in {"vllm", "tei", "mlx", "mlx-cascade"}:
        msg = f"reranker_unavailable:provider_{provider}_missing_endpoint_or_model"
        logger.warning("Configured whole-doc reranker unavailable: %s", msg)
        warnings.append(msg)
        return None, warnings

    warnings.append("reranker_not_configured_using_rrf")
    return None, warnings


def _effective_whole_doc_ids_for_federated(
    rls_pool: RLSConnectionManager,
    principal: PrincipalContext,
) -> list[str]:
    counts = query_whole_doc_counts(rls_pool, principal)
    return sorted(dom for dom, cnt in counts.items() if cnt > 0)


class LiveWholeDocService:
    """Coordinates SQL-scoped whole-document retrieval, citation verification, and synthesis."""

    def __init__(
        self,
        rls_pool: RLSConnectionManager,
        *,
        settings: ScoutSettings | None = None,
        config: PipelineConfig | None = None,
        domains_dir: Path | None = None,
        embed_fn_factory: Any | None = None,
    ) -> None:
        self._pool = rls_pool
        self._settings = settings or ScoutSettings()
        self._cfg = config
        self._domains_dir = (
            Path(domains_dir) if domains_dir is not None else self._settings.domains_dir
        )
        self._embed_fn_factory = embed_fn_factory

    def _effective_config(self, domain_id: str) -> PipelineConfig:
        if self._cfg is not None:
            return self._cfg
        return PipelineConfig(domain_id=domain_id)

    def _resolve_bm25s_dir(self, domain_id: str, override: Path | None) -> Path | None:
        if override is not None:
            raw_override = str(override)
            if "\x00" in raw_override:
                return None
            doc_ids_path = override / "doc_ids.json"
            if doc_ids_path.is_symlink():
                return None
            cand_real = os.path.realpath(raw_override)
            cand = Path(cand_real)
            cand_doc_ids = cand / "doc_ids.json"
            if not cand.is_dir() or cand_doc_ids.is_symlink() or not cand_doc_ids.is_file():
                return None
            return cand
        try:
            safe_domain = _validate_domain_slug(domain_id)
        except ValueError:
            return None
        base_real = os.path.realpath(str(self._domains_dir))
        cand_real = os.path.realpath(os.path.join(base_real, safe_domain, "whole_doc_bm25s"))
        if not cand_real.startswith(base_real + os.sep):
            return None
        cand = Path(cand_real)
        if cand.is_dir() and (cand / "doc_ids.json").is_file():
            return cand
        return None

    def _build_dense_embed_fn(self, space_id: str | None, dims: int | None) -> Any | None:
        if dims not in (768, 1024):
            return None
        if self._embed_fn_factory is not None:
            return self._embed_fn_factory(space_id, dims)
        target_model = _model_id_for_space(space_id, self._settings.embedding_model_id)
        try:
            provider = get_embedding_provider(
                settings=self._settings,
                model_id=target_model,
                dimensions=dims,
            )
            return provider.embed_query
        except Exception as exc:
            logger.debug(
                "Dense whole-doc query embedder unavailable for %s (%dd): %s",
                target_model,
                dims,
                exc,
            )
            return None

    def retrieve(
        self,
        query: str,
        *,
        principal: PrincipalContext,
        domain_id: str,
        top_k: int = 15,
        bm25s_index_dir: Path | None = None,
        reranker: LogitCascadeReranker | None = None,
    ) -> WholeDocRetrievalResponse:
        """Executes FORCE-RLS whole-doc hybrid retrieval across PG FTS, BM25s, and Dense."""
        if not principal.allowed_scopes:
            raise ValueError("principal.allowed_scopes must be non-empty (fail-closed ACL)")
        tid_str = str(principal.tenant_id)
        scopes = [str(s).strip() for s in principal.allowed_scopes if str(s).strip()]
        lat: dict[str, float] = {}
        warnings: list[str] = []
        rankings: dict[str, list[str]] = {}
        channels_used: list[str] = []

        t0 = time.perf_counter()
        # 1. PG17 FORCE-RLS whole-doc lexical channel is ALWAYS included (prevents BM25s
        # post-filter starvation for restricted-scope callers on large domains).
        pg_lex = PGWholeDocLexicalChannel(rls_pool=self._pool, domain_id=domain_id)
        pg_ids = pg_lex.search(query, tenant_id=tid_str, principal_scopes=scopes, top_k=300)
        rankings["pg_whole_doc_lexical"] = pg_ids
        channels_used.append("pg_whole_doc_lexical")

        # 2. Optional mmap bm25s channel strictly post-filtered by SQL FORCE-RLS allowed_doc_ids.
        bm_dir = self._resolve_bm25s_dir(domain_id, bm25s_index_dir)
        if bm_dir is not None:
            try:
                allowed_ids = fetch_allowed_doc_ids(self._pool, principal, domain_id)
                bm_ch = BM25sLexicalChannel(index_dir=bm_dir, require_acl_filter=True)
                bm_ids = bm_ch.search(
                    query,
                    tenant_id=tid_str,
                    principal_scopes=scopes,
                    top_k=300,
                    allowed_doc_ids=allowed_ids,
                )
                rankings["bm25s_whole_doc"] = bm_ids
                channels_used.append("bm25s_whole_doc")
            except ImportError:
                warnings.append("bm25s_not_installed_using_pg_fts")
            except Exception as exc:
                warnings.append(f"bm25s_skipped:{type(exc).__name__}")
                logger.debug("BM25s channel skipped for '%s': %s", domain_id, exc)

        # 3. Dense halfvec HNSW chunk channel when matching embedding space exists.
        space_id, dims = detect_domain_dense_space(self._pool, principal, domain_id)
        embed_fn = self._build_dense_embed_fn(space_id, dims)
        if embed_fn is not None and dims in (768, 1024):
            try:
                dense_ch = DenseChunkChannel(
                    rls_pool=self._pool,
                    domain_id=domain_id,
                    embed_fn=embed_fn,
                    dim=dims,
                )
                dense_ids = dense_ch.search(
                    query, tenant_id=tid_str, principal_scopes=scopes, top_k=300
                )
                rankings["dense_chunks"] = dense_ids
                channels_used.append("dense_chunks")
            except Exception as exc:
                warnings.append(f"dense_skipped:{type(exc).__name__}")
                logger.debug("Dense whole-doc channel skipped for '%s': %s", domain_id, exc)
        lat["channels_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)

        t1 = time.perf_counter()
        cfg = self._effective_config(domain_id)
        fused = rrf_fuse(rankings, rrf_k=cfg.rrf_k, top_k=max(top_k, cfg.pool_top_k))
        pool_ids = [did for did, _score in fused]
        docs_map = fetch_whole_docs_by_ids(
            self._pool,
            tenant_id=tid_str,
            principal_scopes=scopes,
            domain_id=domain_id,
            doc_ids=pool_ids,
        )
        lat["hydrate_load_ms"] = round((time.perf_counter() - t1) * 1000.0, 2)

        t2 = time.perf_counter()
        active_reranker = reranker
        if active_reranker is None and pool_ids:
            active_reranker, rerank_warnings = build_configured_reranker(
                self._settings, preserve_tail_after_k=25
            )
            warnings.extend(rerank_warnings)
        if active_reranker is not None and pool_ids:
            doc_texts = {did: str(d.get("content") or "") for did, d in docs_map.items()}
            src_map = {did: str(d.get("source_type") or "") for did, d in docs_map.items()}
            try:
                candidates = active_reranker.rerank(query, pool_ids, doc_texts, doc_sources=src_map)
            except Exception as exc:
                warn_msg = f"reranker_unavailable:{type(exc).__name__}"
                logger.warning("Whole-doc reranker failed closed (%s): %s", type(exc).__name__, exc)
                warnings.append(warn_msg)
                candidates = [
                    CandidateRef(
                        doc_id=did,
                        rank=idx,
                        source_type=str(docs_map[did].get("source_type") or ""),
                    )
                    for idx, did in enumerate(pool_ids, start=1)
                    if did in docs_map
                ]
        else:
            candidates = [
                CandidateRef(
                    doc_id=did,
                    rank=idx,
                    source_type=str(docs_map[did].get("source_type") or ""),
                )
                for idx, did in enumerate(pool_ids, start=1)
                if did in docs_map
            ]
        lat["rerank_ms"] = round((time.perf_counter() - t2) * 1000.0, 2)

        t3 = time.perf_counter()
        hydrated = build_hydrated_context(
            query,
            [c.model_dump() for c in candidates],
            docs_map,
            single_top_k=min(top_k, cfg.single_top_k),
            multi_base_top_k=min(max(top_k, cfg.multi_base_top_k), cfg.multi_base_top_k),
            heavy_raw_token_threshold=cfg.heavy_raw_token_threshold,
            heavy_doc_token_budget=cfg.heavy_doc_token_budget,
        )
        linked_chunks = _fetch_linked_chunk_ids(
            self._pool,
            principal,
            domain_id,
            [d.doc_id for d in hydrated.documents],
        )
        lat["pack_ms"] = round((time.perf_counter() - t3) * 1000.0, 2)
        return WholeDocRetrievalResponse(
            domain_id=domain_id,
            query=query,
            hydrated=hydrated,
            candidates=candidates,
            channels_used=channels_used,
            linked_chunks=linked_chunks,
            stage_latencies_ms=lat,
            warnings=warnings,
        )

    def run_query_pack(
        self,
        query: str,
        *,
        principal: PrincipalContext,
        domain_id: str,
        trace_id: str,
        llm_backend: Any | None = None,
        top_k: int = 15,
        reranker: LogitCascadeReranker | None = None,
    ) -> tuple[
        ImplementationContextPack | InsufficientContextDiagnostic,
        WholeDocRetrievalResponse,
    ]:
        """Runs full whole-doc retrieval, fail-closed synthesis, and verified citation pack."""
        ret = self.retrieve(
            query, principal=principal, domain_id=domain_id, top_k=top_k, reranker=reranker
        )
        if not ret.hydrated.documents:
            diag = InsufficientContextDiagnostic(
                trace_id=trace_id,
                domain_id=domain_id,
                reason="No visible whole documents matched the query under current RLS scopes.",
                is_abstention=True,
                failure_check="NO_VISIBLE_EVIDENCE",
                paid_tokens_spent=0,
                stage_confidences=[
                    StageConfidence.from_score(
                        stage=2,
                        stage_name="Stage 2: Whole-Doc Hybrid Retrieval",
                        score=0.0,
                        signals={"channels": ",".join(ret.channels_used), "docs_retrieved": 0},
                        summary="Zero visible documents matched query.",
                    )
                ],
            )
            return diag, ret

        if llm_backend is None or (
            hasattr(llm_backend, "is_online") and not bool(llm_backend.is_online())
        ):
            hint_docs: list[MissingItemRecord | str] = [
                f"whole_doc:{d.doc_id}" for d in ret.hydrated.documents[:5]
            ]
            diag = InsufficientContextDiagnostic(
                trace_id=trace_id,
                domain_id=domain_id,
                reason=(
                    f"Whole-doc retrieval succeeded ({len(ret.hydrated.documents)} whole docs via "
                    f"{', '.join(ret.channels_used)}), but no local synthesis LLM is online. "
                    "Start a local MLX server (CONTEXT_SCOUT_USE_LIVE_MLX=1) or vLLM/SGLang "
                    "endpoint (SCOUT_LOCAL_MLX_ENDPOINT), or query /mcp/docs/mcp directly "
                    "for raw cited retrieval without synthesis."
                ),
                is_abstention=True,
                failure_check="MODEL_UNAVAILABLE",
                paid_tokens_spent=0,
                missing_items=hint_docs,
                partial_candidate_files=[d.doc_id for d in ret.hydrated.documents[:5]],
                multi_doc_mode=ret.hydrated.is_multidoc,
                stage_confidences=[
                    StageConfidence.from_score(
                        stage=2,
                        stage_name="Stage 2: Whole-Doc Hybrid Retrieval",
                        score=1.0,
                        signals={
                            "channels": ",".join(ret.channels_used),
                            "docs_retrieved": len(ret.hydrated.documents),
                            "route": ret.hydrated.route,
                        },
                        summary=(
                            f"Retrieved {len(ret.hydrated.documents)} docs ({ret.hydrated.route})."
                        ),
                    ),
                    StageConfidence.from_score(
                        stage=3,
                        stage_name="Stage 3: Local Synthesis",
                        score=0.0,
                        signals={"llm_online": False},
                        summary="Local synthesis LLM offline; abstained without fabricating.",
                    ),
                ],
            )
            return diag, ret

        # Execute live synthesis against the token-routed P5.7c prompt.
        try:
            if hasattr(llm_backend, "complete"):
                raw_out = llm_backend.complete(
                    ret.hydrated.user_prompt,
                    system_instruction=ret.hydrated.system_prompt,
                    max_tokens=2048,
                    temperature=0.0,
                )
            else:
                raw_out = llm_backend.generate(
                    ret.hydrated.system_prompt,
                    ret.hydrated.user_prompt,
                )
        except Exception as exc:
            diag = InsufficientContextDiagnostic(
                trace_id=trace_id,
                domain_id=domain_id,
                reason=f"Local synthesis LLM failed closed ({type(exc).__name__}): {exc}",
                is_abstention=True,
                failure_check="MODEL_UNAVAILABLE",
                paid_tokens_spent=0,
            )
            return diag, ret

        try:
            valid_ids = frozenset(ret.hydrated.alias_map.values())
            parsed = parse_synthesis_response(
                str(raw_out or ""),
                ret.hydrated.alias_map,
                valid_ids,
            )
        except ValueError as exc:
            diag = InsufficientContextDiagnostic(
                trace_id=trace_id,
                domain_id=domain_id,
                reason=(
                    f"Whole-doc synthesis output failed schema validation ({exc}); failed closed."
                ),
                is_abstention=True,
                failure_check="EMPTY_SYNTHESIS",
                paid_tokens_spent=0,
                multi_doc_mode=ret.hydrated.is_multidoc,
            )
            return diag, ret
        if parsed.get("abstained"):
            diag = InsufficientContextDiagnostic(
                trace_id=trace_id,
                domain_id=domain_id,
                reason=str(parsed.get("answer") or "Model abstained due to insufficient evidence."),
                is_abstention=True,
                failure_check="INSUFFICIENT_EVIDENCE",
                paid_tokens_spent=0,
                multi_doc_mode=ret.hydrated.is_multidoc,
            )
            return diag, ret

        docs_by_id = {d.doc_id: d for d in ret.hydrated.documents}
        cited_doc_ids = [
            str(did) for did in (parsed.get("cited_doc_ids") or []) if str(did) in docs_by_id
        ]
        evidence_lines = [
            str(ln).strip() for ln in (parsed.get("evidence") or []) if str(ln).strip()
        ]
        citations: list[DocCitationSpan] = []
        for did in cited_doc_ids:
            doc = docs_by_id[did]
            quote = ""
            doc_tag = f"[{did}]"
            alias_tag = f"[{doc.alias}]"
            for ev in evidence_lines:
                tag = doc_tag if doc_tag in ev else (alias_tag if alias_tag in ev else "")
                if tag:
                    cand_q = ev.split(tag, 1)[-1].lstrip(" :-").strip().strip('"')
                    if verify_quote_verbatim(cand_q, doc.content):
                        quote = cand_q
                        break
            if not quote:
                continue
            linked = ret.linked_chunks.get(doc.doc_id)
            chunk_id = linked[0] if linked else doc.doc_id
            source_uri = linked[1] if linked else f"doc://{domain_id}/{doc.doc_id}"
            section_heading = linked[2] if linked else "full_document"
            citations.append(
                DocCitationSpan(
                    chunk_id=chunk_id,
                    doc_id=doc.doc_id,
                    doc_title=doc.title or doc.doc_id,
                    source_uri=source_uri,
                    section_heading=section_heading,
                    verbatim_quote=quote,
                    full_section_content=doc.content[:2000],
                )
            )

        if not citations:
            diag = InsufficientContextDiagnostic(
                trace_id=trace_id,
                domain_id=domain_id,
                reason=(
                    "Whole-doc synthesis produced zero verbatim-verified citations; failed closed."
                ),
                is_abstention=True,
                failure_check="CITATION_VERIFICATION_FAILED",
                paid_tokens_spent=0,
                multi_doc_mode=ret.hydrated.is_multidoc,
            )
            return diag, ret

        answer_text = str(parsed.get("answer") or "").strip()
        if not answer_text:
            diag = InsufficientContextDiagnostic(
                trace_id=trace_id,
                domain_id=domain_id,
                reason="Whole-doc synthesis returned an empty answer; failed closed.",
                is_abstention=True,
                failure_check="EMPTY_SYNTHESIS",
                paid_tokens_spent=0,
            )
            return diag, ret

        brief = DomainKnowledgeBrief(
            brief_title=f"Whole-Doc Brief — {domain_id}",
            domain_id=domain_id,
            executive_summary=answer_text,
            core_findings_and_rules=[c.verbatim_quote for c in citations],
            domain_constraints_and_caveats=[
                f"Scoped strictly under PostgreSQL 17 FORCE RLS for domain '{domain_id}'."
            ],
            known_risks_and_failure_modes=[
                "Retrieved documents outside current ACL scopes are excluded by policy."
            ],
            structured_metadata={
                "retrieval_engine": "whole_doc_hybrid",
                "packing_route": ret.hydrated.route,
                "channels_used": ",".join(ret.channels_used),
                "raw_doc_tokens": ret.hydrated.raw_doc_tokens,
                "warnings": ",".join(ret.warnings),
            },
            verified_citations=citations,
            synthesis_mode="live_base_gemma4_json",
        )
        pack_tokens = max(
            1, len(answer_text.split()) + sum(len(c.verbatim_quote.split()) for c in citations)
        )
        report = PreFlightValidationReport(
            passed=True,
            normalized_rrf_score=1.0,
            citations_verified_100_pct=True,
            check_results={
                "check_1_auth_rls": True,
                "check_2_citations_verbatim": True,
                "check_3_whole_doc_hybrid": True,
            },
        )
        pack = ImplementationContextPack(
            trace_id=trace_id,
            domain_id=domain_id,
            user_task=query,
            architectural_execution_plan=[
                (
                    f"Retrieved {len(ret.hydrated.documents)} whole docs via "
                    f"{', '.join(ret.channels_used)} ({ret.hydrated.route})."
                ),
                (
                    f"Verified {len(citations)} verbatim citation(s) against "
                    "FORCE-RLS whole_documents."
                ),
            ],
            supporting_doc_citations=citations,
            domain_knowledge_brief=brief,
            preflight_report=report,
            local_tokens_consumed=max(ret.hydrated.raw_doc_tokens, pack_tokens),
            pack_token_count=pack_tokens,
            multi_doc_mode=ret.hydrated.is_multidoc,
            synthesis_mode="live_base_gemma4_json",
        )
        return pack, ret


__all__ = [
    "LiveWholeDocService",
    "WholeDocRetrievalResponse",
    "build_configured_reranker",
    "detect_domain_dense_space",
    "fetch_allowed_doc_ids",
    "has_whole_docs",
    "query_whole_doc_counts",
    "verify_whole_doc_quote",
]
