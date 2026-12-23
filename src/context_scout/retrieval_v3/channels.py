"""Scoped V3 retrieval channels: PG17 dense (V1/V2), PG17 IDF-weighted lexical, opt bm25s."""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any
from uuid import UUID

from context_scout.db.session import RLSConnectionManager
from context_scout.schemas.contracts import PrincipalContext, RoleType


def _make_principal(tenant_id: str, principal_scopes: Sequence[str]) -> PrincipalContext:
    return PrincipalContext(
        user_id="retrieval_v3",
        role=RoleType.DOMAIN_RESEARCHER,
        allowed_scopes=[str(s).strip() for s in principal_scopes if str(s).strip()],
        tenant_id=UUID(str(tenant_id)),
    )


_TOKEN_RE = re.compile(r"[a-z0-9]{2,}", re.IGNORECASE)
_STOPWORDS = frozenset(
    {
        "the",
        "and",
        "for",
        "with",
        "that",
        "this",
        "from",
        "are",
        "was",
        "were",
        "have",
        "has",
        "had",
        "not",
        "but",
        "what",
        "which",
        "who",
        "when",
        "where",
        "why",
        "how",
        "all",
        "any",
        "can",
        "will",
        "about",
        "into",
        "their",
        "there",
        "does",
        "did",
        "been",
        "being",
        "than",
        "then",
        "also",
        "more",
        "some",
        "such",
    }
)


def extract_lexical_terms(query: str, *, max_terms: int = 24) -> list[str]:
    """Extracts deduplicated lowercase alphanumeric query terms safe for tsquery."""
    tokens = [raw.lower() for raw in _TOKEN_RE.findall(query)]
    filtered = [t for t in tokens if t not in _STOPWORDS]
    source = filtered or tokens
    return list(dict.fromkeys(source))[:max_terms]


class DenseChunkChannel:
    """PG17 FORCE-RLS halfvec HNSW chunk search aggregated to unique doc_ids by min distance."""

    def __init__(
        self,
        *,
        rls_pool: RLSConnectionManager,
        domain_id: str,
        embed_fn: Callable[[str], list[float]],
        dim: int,
        use_m24_coalesce_expr: bool = False,
        ef_search: int = 200,
        chunk_oversample: int = 12,
    ) -> None:
        if dim not in (768, 1024):
            raise ValueError(f"Unsupported dense dimension: {dim}")
        self._pool = rls_pool
        self._domain_id = domain_id
        self._embed_fn = embed_fn
        self._dim = dim
        self._use_m24_coalesce_expr = use_m24_coalesce_expr
        self._ef_search = max(10, int(ef_search))
        self._chunk_oversample = max(4, int(chunk_oversample))

    @staticmethod
    def build_query_sql(*, dim: int, use_m24_coalesce_expr: bool = False) -> str:
        """Builds parameterized HNSW query SQL.

        When `use_m24_coalesce_expr=True` on 768d, emits `COALESCE(x, x)` so PG17's
        planner selects the non-destructive `m=24, ef_construction=128` index instead of
        the smaller-page `m=16` index.
        """
        vec_expr = (
            f"COALESCE(embedding_halfvec::halfvec({dim}), embedding_halfvec::halfvec({dim}))"
            if use_m24_coalesce_expr
            else f"embedding_halfvec::halfvec({dim})"
        )
        return (
            "SELECT doc_id, source_type, MIN(dist) AS best_dist "
            "FROM ("
            f"  SELECT doc_id, source_type, ({vec_expr} <=> %s::halfvec({dim})) AS dist "
            "  FROM doc_chunks "
            "  WHERE domain_id = %s "
            f"    AND vector_dims(embedding_halfvec) = {dim} "
            "    AND NOT is_stale "
            f"  ORDER BY ({vec_expr} <=> %s::halfvec({dim})) ASC "
            "  LIMIT %s"
            ") top_chunks "
            "GROUP BY doc_id, source_type "
            "ORDER BY best_dist ASC, doc_id ASC "
            "LIMIT %s;"
        )

    def search_with_sources(
        self,
        query: str,
        *,
        tenant_id: str,
        principal_scopes: list[str],
        top_k: int = 300,
        query_vec: list[float] | None = None,
    ) -> list[tuple[str, str]]:
        vec = query_vec if query_vec is not None else self._embed_fn(query)
        if len(vec) != self._dim:
            raise ValueError(f"Expected {self._dim}d query vector, got {len(vec)}d")
        norm = math.sqrt(sum(v * v for v in vec))
        if norm <= 0.0 or not math.isfinite(norm):
            raise ValueError("Refusing zero or non-finite query embedding")
        vec_literal = "[" + ",".join(f"{v:.6f}" for v in vec) + "]"
        chunk_limit = max(top_k * self._chunk_oversample, 2000)
        sql = self.build_query_sql(
            dim=self._dim,
            use_m24_coalesce_expr=self._use_m24_coalesce_expr,
        )
        principal = _make_principal(tenant_id, principal_scopes)
        with self._pool.scoped_transaction(principal, enable_hnsw_iterative_scan=True) as conn:
            conn.execute(f"SET LOCAL hnsw.ef_search = {self._ef_search};")
            conn.execute("SET LOCAL statement_timeout = '30000';")
            rows = conn.execute(
                sql,
                (vec_literal, self._domain_id, vec_literal, chunk_limit, top_k),
            ).fetchall()
        return [(str(r[0]), str(r[1] or "")) for r in rows]

    def search(
        self,
        query: str,
        *,
        tenant_id: str,
        principal_scopes: list[str],
        top_k: int = 300,
    ) -> list[str]:
        return [
            did
            for did, _src in self.search_with_sources(
                query,
                tenant_id=tenant_id,
                principal_scopes=principal_scopes,
                top_k=top_k,
            )
        ]


class PGWholeDocLexicalChannel:
    """PG17 FORCE-RLS whole-doc lexical channel using rare-term/IDF-weighted OR + length norm."""

    def __init__(
        self,
        *,
        rls_pool: RLSConnectionManager,
        domain_id: str,
        candidate_cap: int = 1500,
    ) -> None:
        self._pool = rls_pool
        self._domain_id = domain_id
        self._candidate_cap = max(300, int(candidate_cap))

    @staticmethod
    def build_query_sql() -> str:
        """Builds OR-mode tsquery SQL ordered before LIMIT with rare-term & length norm."""
        return (
            "WITH or_cand AS ("
            "  SELECT doc_id, source_type, body_fts, GREATEST(doc_len_tokens, 32) AS dlen, "
            "         ts_rank_cd(body_fts, to_tsquery('english', %s), 32) AS cd_rank "
            "  FROM doc_documents_v3 "
            "  WHERE domain_id = %s "
            "    AND body_fts @@ to_tsquery('english', %s) "
            "  ORDER BY cd_rank DESC, doc_id ASC "
            "  LIMIT %s"
            "), term_scores AS ("
            "  SELECT c.doc_id, c.source_type, c.cd_rank, c.dlen, "
            "         COALESCE(SUM(t.w * ts_rank(c.body_fts, "
            "to_tsquery('english', t.tok), 1)), 0.0) AS idf_sum "
            "  FROM or_cand c "
            "  LEFT JOIN unnest(%s::text[], %s::double precision[]) AS t(tok, w) "
            "    ON c.body_fts @@ to_tsquery('english', t.tok) "
            "  GROUP BY c.doc_id, c.source_type, c.cd_rank, c.dlen"
            ") "
            "SELECT doc_id, source_type, "
            "       ((idf_sum + 0.35 * cd_rank) / "
            "(1.0 + 0.0005 * GREATEST(dlen - 400, 0))) AS score "
            "FROM term_scores "
            "ORDER BY score DESC, doc_id ASC "
            "LIMIT %s;"
        )

    @staticmethod
    def _estimate_term_weights(terms: Sequence[str]) -> list[float]:
        # Higher prior weight on longer / digit-bearing / rare identifier tokens when stats absent
        weights: list[float] = []
        for t in terms:
            w = 1.0 + min(len(t), 16) * 0.12
            if any(ch.isdigit() for ch in t):
                w += 1.25
            weights.append(round(w, 4))
        return weights

    def search_with_sources(
        self,
        query: str,
        *,
        tenant_id: str,
        principal_scopes: list[str],
        top_k: int = 300,
    ) -> list[tuple[str, str]]:
        terms = extract_lexical_terms(query)
        if not terms:
            return []
        or_expr = " | ".join(terms)
        weights = self._estimate_term_weights(terms)
        sql = self.build_query_sql()
        principal = _make_principal(tenant_id, principal_scopes)
        with self._pool.scoped_transaction(principal, enable_hnsw_iterative_scan=False) as conn:
            conn.execute("SET LOCAL statement_timeout = '30000';")
            rows = conn.execute(
                sql,
                (
                    or_expr,
                    self._domain_id,
                    or_expr,
                    self._candidate_cap,
                    terms,
                    weights,
                    top_k,
                ),
            ).fetchall()
        return [(str(r[0]), str(r[1] or "")) for r in rows]

    def search(
        self,
        query: str,
        *,
        tenant_id: str,
        principal_scopes: list[str],
        top_k: int = 300,
    ) -> list[str]:
        return [
            did
            for did, _src in self.search_with_sources(
                query,
                tenant_id=tenant_id,
                principal_scopes=principal_scopes,
                top_k=top_k,
            )
        ]


class BM25sWholeDocChannel:
    """Optional lazy bm25s adapter; enforces fail-closed allowed_doc_ids filtering when scoped."""

    def __init__(
        self,
        *,
        index_dir: str | Path,
        use_stemming: bool = True,
        require_acl_filter: bool = True,
    ) -> None:
        self._index_dir = Path(index_dir)
        self._use_stemming = use_stemming
        self._require_acl_filter = require_acl_filter
        self._retriever: Any | None = None
        self._doc_ids: list[str] | None = None
        self._stemmer: Any | None = None

    def _ensure_loaded(self) -> None:
        if self._retriever is not None and self._doc_ids is not None:
            return
        import json

        import bm25s  # type: ignore[import-not-found]

        if self._use_stemming:
            import Stemmer  # type: ignore[import-not-found]

            self._stemmer = Stemmer.Stemmer("english")
        self._doc_ids = json.loads((self._index_dir / "doc_ids.json").read_text(encoding="utf-8"))
        self._retriever = bm25s.BM25.load(str(self._index_dir), mmap=True, load_corpus=False)

    def search(
        self,
        query: str,
        *,
        tenant_id: str,
        principal_scopes: list[str],
        top_k: int = 300,
        allowed_doc_ids: set[str] | frozenset[str] | None = None,
    ) -> list[str]:
        _ = (tenant_id, principal_scopes)
        if self._require_acl_filter and allowed_doc_ids is None:
            raise PermissionError(
                "BM25sWholeDocChannel requires SQL FORCE-RLS allowed_doc_ids when scoped"
            )
        import bm25s

        self._ensure_loaded()
        assert self._retriever is not None and self._doc_ids is not None
        fetch_k = (
            top_k if allowed_doc_ids is None else min(len(self._doc_ids), max(top_k * 4, 1000))
        )
        q_tokens = bm25s.tokenize(
            [query], stopwords="en", lower=True, stemmer=self._stemmer, show_progress=False
        )
        idxs, _scores = self._retriever.retrieve(q_tokens, k=fetch_k, show_progress=False)
        out: list[str] = []
        for idx in idxs[0]:
            did = self._doc_ids[int(idx)]
            if allowed_doc_ids is not None and did not in allowed_doc_ids:
                continue
            out.append(did)
            if len(out) >= top_k:
                break
        return out


def fetch_documents_v3_by_ids(
    rls_pool: RLSConnectionManager,
    *,
    tenant_id: str,
    principal_scopes: list[str],
    domain_id: str,
    doc_ids: Sequence[str],
) -> dict[str, dict[str, Any]]:
    """Loads hydrated whole docs from FORCE-RLS doc_documents_v3 with explicit columns."""
    if not doc_ids:
        return {}
    unique_ids = list(dict.fromkeys(str(d) for d in doc_ids))
    sql = (
        "SELECT doc_id, source_type, doc_title, date_hint, content, merged_row_count "
        "FROM doc_documents_v3 "
        "WHERE domain_id = %s AND doc_id = ANY(%s::text[]);"
    )
    principal = _make_principal(tenant_id, principal_scopes)
    with rls_pool.scoped_transaction(principal, enable_hnsw_iterative_scan=False) as conn:
        rows = conn.execute(sql, (domain_id, unique_ids)).fetchall()
    return {
        str(r[0]): {
            "doc_id": str(r[0]),
            "source_type": str(r[1] or ""),
            "title": str(r[2] or ""),
            "date_hint": str(r[3] or ""),
            "content": str(r[4] or ""),
            "merged_row_count": int(str(r[5])) if r[5] is not None else 1,
        }
        for r in rows
    }
