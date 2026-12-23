"""RLS-scoped auxiliary dense retrieval bridge for cross-space cosine fusion."""

from __future__ import annotations

import json
import os
import re
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any
from uuid import UUID

from context_scout.db.schema import DocChunkRecord
from context_scout.schemas.contracts import PrincipalContext

_TOKEN_RE = re.compile(r"[a-z0-9]{4,}")


def _content_token_set(text: str) -> frozenset[str]:
    return frozenset(_TOKEN_RE.findall(str(text or "").lower()))


def align_aux_doc_cosines(
    aux_ranked_docs: Sequence[tuple[str, float]],
    primary_cos_by_doc: Mapping[str, float],
    *,
    agreement_bonus: float = 0.012,
) -> dict[str, float]:
    """Maps auxiliary dense ranks onto the primary cosine curve with agreement bonus."""
    p_curve = sorted((float(v) for v in primary_cos_by_doc.values()), reverse=True)
    out: dict[str, float] = {}
    for rank_idx, (did, raw_cos) in enumerate(aux_ranked_docs):
        mapped = p_curve[min(rank_idx, len(p_curve) - 1)] if p_curve else float(raw_cos)
        if did in primary_cos_by_doc:
            mapped = min(0.999, max(float(primary_cos_by_doc[did]), mapped) + agreement_bonus)
        out[did] = round(max(0.0, min(0.999, mapped)), 6)
    return out


def select_matching_primary_chunks(
    primary_rows: Sequence[tuple[UUID, str, int, str]],
    aux_best_snippet_by_doc: Mapping[str, str],
    *,
    lead_chunks_per_doc: int = 2,
) -> tuple[list[UUID], dict[UUID, int]]:
    """Selects up to lead_chunks_per_doc V2 chunks per doc matching the aux-winning snippet."""
    by_doc: dict[str, list[tuple[UUID, int, str]]] = defaultdict(list)
    for cid, did, ord_idx, snippet in primary_rows:
        by_doc[did].append((cid, int(ord_idx), str(snippet or "")))

    selected_ids: list[UUID] = []
    slot_rank_by_cid: dict[UUID, int] = {}
    limit = max(1, int(lead_chunks_per_doc))
    for did, cands in by_doc.items():
        aux_toks = _content_token_set(aux_best_snippet_by_doc.get(did, ""))
        denom = max(1, len(aux_toks))
        scored = [
            (
                len(_content_token_set(snip) & aux_toks) / denom if aux_toks else 0.0,
                -ord_idx,
                cid,
                ord_idx,
            )
            for cid, ord_idx, snip in cands
        ]
        scored.sort(reverse=True)
        best_cid, best_ord = scored[0][2], scored[0][3]
        picked: list[UUID] = [best_cid]
        if limit >= 2 and len(scored) >= 2:
            ord0 = next((row for row in scored if row[3] == 0 and row[2] != best_cid), None)
            second = scored[1]
            if best_ord != 0 and ord0 is not None and ord0[0] >= second[0] * 0.8:
                picked.append(ord0[2])
            else:
                picked.append(second[2])
        for slot_idx, cid in enumerate(picked[:limit]):
            selected_ids.append(cid)
            slot_rank_by_cid[cid] = slot_idx
    return selected_ids, slot_rank_by_cid


def build_rls_aux_dense_pool_fn(
    *,
    conn_mgr: Any,
    pg_repo: Any,
    primary_domain_id: str,
    aux_domain_id: str,
    aux_dim: int,
    aux_query_vecs: Mapping[str, Sequence[float]],
    aux_top_docs: int = 140,
    lead_chunks_per_doc: int = 2,
) -> Callable[
    [PrincipalContext, str, str, Mapping[str, float]],
    list[tuple[DocChunkRecord, float, int]],
]:
    """Returns an RLS-scoped callback fetching auxiliary dense hits mapped to primary chunks."""
    eff_dim = int(aux_dim)

    def _fetch_aux(
        principal: PrincipalContext,
        domain_id: str,
        query: str,
        primary_cos_by_doc: Mapping[str, float],
    ) -> list[tuple[DocChunkRecord, float, int]]:
        if (
            domain_id != primary_domain_id
            or not aux_domain_id
            or aux_domain_id == primary_domain_id
        ):
            return []
        qvec = aux_query_vecs.get(query)
        if not qvec or len(qvec) != eff_dim:
            return []
        vec_lit = "[" + ",".join(f"{float(x):.6f}" for x in qvec) + "]"
        scopes = list(principal.allowed_scopes)
        with conn_mgr.scoped_transaction(principal) as conn:
            with conn.cursor() as cur:
                cur.execute("SET LOCAL hnsw.ef_search = 240;")
                cur.execute(
                    f"""
                    SELECT doc_id,
                           1.0 - (
                               embedding_halfvec::halfvec({eff_dim}) <=> %s::halfvec({eff_dim})
                           ) AS cos,
                           left(verbatim_content, 500) AS snippet
                    FROM doc_chunks
                    WHERE tenant_id = %s
                      AND domain_id = %s
                      AND is_stale = FALSE
                      AND vector_dims(embedding_halfvec) = {eff_dim}
                      AND (cardinality(allowed_scopes) = 0 OR allowed_scopes && %s::text[])
                    ORDER BY embedding_halfvec::halfvec({eff_dim}) <=> %s::halfvec({eff_dim})
                    LIMIT 480
                    """,
                    (vec_lit, str(principal.tenant_id), aux_domain_id, scopes, vec_lit),
                )
                doc_best: dict[str, float] = {}
                doc_snip: dict[str, str] = {}
                for row in cur.fetchall():
                    did, cos_val, snip = str(row[0]), float(row[1]), str(row[2] or "")
                    if cos_val > doc_best.get(did, -1.0):
                        doc_best[did] = cos_val
                        doc_snip[did] = snip
                if not doc_best:
                    return []
                aux_ranked = sorted(doc_best.items(), key=lambda kv: kv[1], reverse=True)[
                    : int(aux_top_docs)
                ]
                aligned = align_aux_doc_cosines(aux_ranked, primary_cos_by_doc)
                cur.execute(
                    """
                    SELECT chunk_id, doc_id, chunk_ordinal, left(verbatim_content, 650)
                    FROM doc_chunks
                    WHERE tenant_id = %s
                      AND domain_id = %s
                      AND doc_id = ANY(%s::text[])
                      AND is_stale = FALSE
                      AND (cardinality(allowed_scopes) = 0 OR allowed_scopes && %s::text[])
                    ORDER BY doc_id, chunk_ordinal ASC
                    """,
                    (
                        str(principal.tenant_id),
                        primary_domain_id,
                        [d for d, _ in aux_ranked],
                        scopes,
                    ),
                )
                p_rows = [
                    (UUID(str(r[0])), str(r[1]), int(r[2]), str(r[3] or "")) for r in cur.fetchall()
                ]
                selected_ids, slot_rank = select_matching_primary_chunks(
                    p_rows, doc_snip, lead_chunks_per_doc=lead_chunks_per_doc
                )
                if not selected_ids:
                    return []
            chunks = pg_repo.get_doc_chunks_by_ids(conn, primary_domain_id, selected_ids)
        return [
            (
                ch,
                round(
                    max(0.0, aligned.get(ch.doc_id, 0.0) - 0.002 * slot_rank.get(ch.chunk_id, 0)),
                    6,
                ),
                -1,
            )
            for ch in chunks
        ]

    return _fetch_aux


def load_and_build_aux_dense_pool_fn(
    *,
    cache_dir: Path,
    split: str,
    all_texts: Sequence[str],
    conn_mgr: Any,
    pg_repo: Any,
    primary_domain_id: str,
    build_query_embedder_fn: Callable[[str], Any],
    release_memory_fn: Callable[[], None],
) -> (
    Callable[
        [PrincipalContext, str, str, Mapping[str, float]],
        list[tuple[DocChunkRecord, float, int]],
    ]
    | None
):
    """Loads/caches auxiliary query vectors from env config and builds the RLS aux bridge."""
    aux_dom = os.environ.get("SCOUT_BENCH_AUX_DENSE_DOMAIN_ID", "").strip()
    aux_model = os.environ.get(
        "SCOUT_BENCH_AUX_DENSE_EMBEDDER_MODEL_ID", "google/embeddinggemma-2"
    ).strip()
    if not aux_dom or aux_dom == primary_domain_id:
        return None
    aux_sfx = (
        ""
        if aux_model == "google/embeddinggemma-2"
        else "_" + re.sub(r"[^a-z0-9]+", "_", aux_model.lower()).strip("_")
    )
    aux_q_path = cache_dir / f"query_vecs_{split}{aux_sfx}.json"
    aux_qvecs: dict[str, list[float]] = (
        json.loads(aux_q_path.read_text(encoding="utf-8")) if aux_q_path.is_file() else {}
    )
    missing_aux = [t for t in all_texts if t not in aux_qvecs]
    if missing_aux:
        emb_aux = build_query_embedder_fn(aux_model)
        try:
            new_aux = emb_aux.embed_batch(missing_aux, is_query=True, batch_size=64)
            for txt, vec in zip(missing_aux, new_aux, strict=True):
                aux_qvecs[txt] = vec
        finally:
            emb_aux = None
            release_memory_fn()
        aux_q_path.write_text(json.dumps(aux_qvecs), encoding="utf-8")
    if not aux_qvecs:
        return None
    aux_dim = len(next(iter(aux_qvecs.values())))
    return build_rls_aux_dense_pool_fn(
        conn_mgr=conn_mgr,
        pg_repo=pg_repo,
        primary_domain_id=primary_domain_id,
        aux_domain_id=aux_dom,
        aux_dim=aux_dim,
        aux_query_vecs=aux_qvecs,
    )


__all__ = [
    "align_aux_doc_cosines",
    "build_rls_aux_dense_pool_fn",
    "load_and_build_aux_dense_pool_fn",
    "select_matching_primary_chunks",
]
