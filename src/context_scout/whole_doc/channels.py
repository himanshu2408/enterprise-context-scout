"""Scoped whole-doc retrieval channels: PG17 dense, PG17 IDF-weighted lexical, opt bm25s."""

from __future__ import annotations

import math
import os
import re
import threading
from collections import OrderedDict
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, Final
from uuid import UUID

from context_scout.db.session import RLSConnectionManager
from context_scout.schemas.contracts import PrincipalContext, RoleType


def _make_principal(tenant_id: str, principal_scopes: Sequence[str]) -> PrincipalContext:
    return PrincipalContext(
        user_id="whole_doc",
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
    """PG17 FORCE-RLS whole-doc lexical channel using true corpus IDF + exact-TF BM25."""

    def __init__(
        self,
        *,
        rls_pool: RLSConnectionManager,
        domain_id: str,
        candidate_cap: int = 1500,
        stats_sample_cap: int = 2000,
        k1: float | None = None,
        b: float | None = None,
    ) -> None:
        self._pool = rls_pool
        self._domain_id = domain_id
        self._candidate_cap = max(300, int(candidate_cap))
        self._stats_sample_cap = max(100, int(stats_sample_cap))
        self._k1_override = k1
        self._b_override = b

    @staticmethod
    def build_stats_sql() -> str:
        """Builds bounded FORCE-RLS corpus stats + per-term df SQL (safe on 512k+ tables).

        Reads at most `stats_sample_cap` visible rows so large domains never hit
        statement timeouts; small domains (<= cap) read 100% of rows exactly.
        """
        return (
            "WITH sample AS ("
            "  SELECT doc_len_tokens, body_fts "
            "  FROM whole_documents "
            "  WHERE domain_id = %s "
            "  LIMIT %s"
            "), meta AS ("
            "  SELECT COUNT(*)::double precision AS n_docs, "
            "         COALESCE(AVG(GREATEST(doc_len_tokens, 1)), 1.0)::double precision AS avg_dl "
            "  FROM sample"
            "), q_terms AS ("
            "  SELECT t.tok, to_tsquery('english', t.tok) AS tsq, "
            "         (SELECT lexeme FROM unnest(to_tsvector('english', t.tok)) LIMIT 1) AS lex "
            "  FROM unnest(%s::text[]) AS t(tok)"
            ") "
            "SELECT m.n_docs, m.avg_dl, qt.tok, qt.lex, "
            "       COUNT(s.body_fts) FILTER (WHERE s.body_fts @@ qt.tsq)::double precision AS df "
            "FROM meta m "
            "CROSS JOIN q_terms qt "
            "LEFT JOIN sample s ON TRUE "
            "GROUP BY m.n_docs, m.avg_dl, qt.tok, qt.lex;"
        )

    @staticmethod
    def _compute_bm25_term_idfs(
        df_rows: Sequence[Sequence[object]],
        *,
        n_docs: float,
    ) -> tuple[list[str], list[float]]:
        """Computes Lucene BM25 IDFs while retaining rare valid lexemes with df == 0 in sample."""
        toks: list[str] = []
        idfs: list[float] = []
        for row in df_rows:
            tok = str(row[2])
            lex = row[3]
            if not lex:
                continue
            df = float(str(row[4])) if row[4] is not None else 0.0
            idf = max(0.0, math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5)))
            if idf > 0.0:
                toks.append(tok)
                idfs.append(idf)
        return toks, idfs

    @staticmethod
    def _select_bm25_params(
        avg_dl_tokens: float,
        *,
        k1_override: float | None = None,
        b_override: float | None = None,
    ) -> tuple[float, float]:
        # Short-passage corpora (avg < ~400 tokens) benefit from softer length norm.
        default_k1, default_b = (0.9, 0.40) if avg_dl_tokens < 400.0 else (1.2, 0.75)
        return (
            float(k1_override) if k1_override is not None else default_k1,
            float(b_override) if b_override is not None else default_b,
        )

    @staticmethod
    def build_query_sql() -> str:
        """Builds ordered OR-mode tsquery candidate CTE + true-IDF exact-TF BM25 scoring.

        Ordering inside `or_cand` prevents unordered candidate truncation on large corpora;
        corpus stats (`N`, `avgdl`) and `df` are computed strictly inside the caller's
        FORCE-RLS transaction so zero cross-tenant statistics ever leak.
        """
        return (
            "WITH or_cand AS ("
            "  SELECT doc_id, source_type, body_fts, GREATEST(doc_len_tokens, 1)::double precision "
            "         AS dlen, ts_rank_cd(body_fts, to_tsquery('english', %s), 32) AS cd_rank "
            "  FROM whole_documents "
            "  WHERE domain_id = %s "
            "    AND body_fts @@ to_tsquery('english', %s) "
            "  ORDER BY cd_rank DESC, doc_id ASC "
            "  LIMIT %s"
            "), q_terms AS ("
            "  SELECT tok, idf, "
            "         (SELECT lexeme FROM unnest(to_tsvector('english', tok)) LIMIT 1) AS lex "
            "  FROM unnest(%s::text[], %s::double precision[]) AS t(tok, idf) "
            "  WHERE idf > 0.0"
            "), term_scores AS ("
            "  SELECT c.doc_id, c.source_type, "
            "         SUM(qt.idf * ((array_length(l.positions, 1)::double precision * (%s + 1.0)) "
            "             / (array_length(l.positions, 1)::double precision "
            "                + %s * (1.0 - %s + %s * (c.dlen / %s))))) AS bm25_score "
            "  FROM or_cand c "
            "  CROSS JOIN LATERAL unnest(c.body_fts) AS l "
            "  JOIN q_terms qt ON l.lexeme = qt.lex "
            "  GROUP BY c.doc_id, c.source_type"
            ") "
            "SELECT doc_id, source_type, bm25_score AS score "
            "FROM term_scores "
            "ORDER BY score DESC, doc_id ASC "
            "LIMIT %s;"
        )

    @staticmethod
    def _estimate_term_weights(terms: Sequence[str]) -> list[float]:
        # Kept as fallback helper when caller queries unit-test paths without corpus stats.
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
        sql = self.build_query_sql()
        principal = _make_principal(tenant_id, principal_scopes)
        with self._pool.scoped_transaction(principal, enable_hnsw_iterative_scan=False) as conn:
            conn.execute("SET LOCAL statement_timeout = '30000';")
            stat_rows = conn.execute(
                self.build_stats_sql(),
                (self._domain_id, self._stats_sample_cap, terms),
            ).fetchall()
            if not stat_rows:
                return []
            n_docs = float(str(stat_rows[0][0])) if stat_rows[0][0] is not None else 0.0
            if n_docs <= 0.0:
                return []
            avg_dl = max(
                float(str(stat_rows[0][1])) if stat_rows[0][1] is not None else 1.0,
                1.0,
            )
            toks, idfs = self._compute_bm25_term_idfs(stat_rows, n_docs=n_docs)
            if not toks:
                return []
            k1, b = self._select_bm25_params(
                avg_dl,
                k1_override=self._k1_override,
                b_override=self._b_override,
            )
            rows = conn.execute(
                sql,
                (
                    or_expr,
                    self._domain_id,
                    or_expr,
                    self._candidate_cap,
                    toks,
                    idfs,
                    k1,
                    k1,
                    b,
                    b,
                    avg_dl,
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


_BM25S_CACHE_MAX_ENTRIES: Final[int] = 64
_BM25S_CACHE_LOCK = threading.Lock()
_BM25S_INDEX_CACHE: OrderedDict[tuple[str, int], tuple[Any, list[str]]] = OrderedDict()
_BM25S_CHANNEL_CACHE: OrderedDict[tuple[str, int, bool, bool], BM25sLexicalChannel] = OrderedDict()


def _bm25s_index_mtime_ns(index_dir: str | Path) -> int:
    """Returns a nanosecond freshness fingerprint across index_dir and manifest files."""
    real_dir = os.path.realpath(str(index_dir))
    mtimes: list[int] = [0]
    for path in (
        real_dir,
        os.path.join(real_dir, "doc_ids.json"),
        os.path.join(real_dir, "params.index.json"),
    ):
        try:
            mtimes.append(int(os.stat(path).st_mtime_ns))
        except OSError:
            continue
    return max(mtimes)


def clear_bm25s_channel_cache() -> None:
    """Clears cached BM25s retrievers and channel instances."""
    with _BM25S_CACHE_LOCK:
        _BM25S_INDEX_CACHE.clear()
        _BM25S_CHANNEL_CACHE.clear()


def get_cached_bm25s_channel(
    index_dir: str | Path,
    *,
    use_stemming: bool = True,
    require_acl_filter: bool = True,
) -> BM25sLexicalChannel:
    """Returns a thread-safe process-cached BM25sLexicalChannel keyed by `(realpath, mtime_ns)`."""
    real_dir = os.path.realpath(str(index_dir))
    mtime_ns = _bm25s_index_mtime_ns(real_dir)
    key = (real_dir, mtime_ns, bool(use_stemming), bool(require_acl_filter))
    with _BM25S_CACHE_LOCK:
        cached = _BM25S_CHANNEL_CACHE.get(key)
        if cached is not None:
            _BM25S_CHANNEL_CACHE.move_to_end(key)
        else:
            stale_keys = [k for k in _BM25S_CHANNEL_CACHE if k[0] == real_dir and k[1] != mtime_ns]
            for stale_k in stale_keys:
                _BM25S_CHANNEL_CACHE.pop(stale_k, None)
            cached = BM25sLexicalChannel(
                index_dir=real_dir,
                use_stemming=use_stemming,
                require_acl_filter=require_acl_filter,
            )
            _BM25S_CHANNEL_CACHE[key] = cached
            while len(_BM25S_CHANNEL_CACHE) > _BM25S_CACHE_MAX_ENTRIES:
                _BM25S_CHANNEL_CACHE.popitem(last=False)
    cached._ensure_loaded()
    return cached


class BM25sLexicalChannel:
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
        self._stemmer_tls = threading.local()
        self._loaded_key: tuple[str, int] | None = None

    def _get_stemmer(self) -> Any | None:
        if not self._use_stemming:
            return None
        stemmer = getattr(self._stemmer_tls, "stemmer", None)
        if stemmer is None:
            import Stemmer

            stemmer = Stemmer.Stemmer("english")
            self._stemmer_tls.stemmer = stemmer
            self._stemmer = stemmer
        return stemmer

    def _ensure_loaded(self) -> None:
        real_dir = os.path.realpath(str(self._index_dir))
        mtime_ns = _bm25s_index_mtime_ns(real_dir)
        cache_key = (real_dir, mtime_ns)
        if (
            self._retriever is not None
            and self._doc_ids is not None
            and self._loaded_key == cache_key
        ):
            return
        import json

        import bm25s

        with _BM25S_CACHE_LOCK:
            cached = _BM25S_INDEX_CACHE.get(cache_key)
            if cached is not None:
                _BM25S_INDEX_CACHE.move_to_end(cache_key)
                self._retriever, self._doc_ids = cached
                self._loaded_key = cache_key
                return
            stale_keys = [k for k in _BM25S_INDEX_CACHE if k[0] == real_dir and k[1] != mtime_ns]
            for stale_k in stale_keys:
                _BM25S_INDEX_CACHE.pop(stale_k, None)
            doc_ids = list(
                json.loads((Path(real_dir) / "doc_ids.json").read_text(encoding="utf-8"))
            )
            retriever = bm25s.BM25.load(real_dir, mmap=True, load_corpus=False)
            _BM25S_INDEX_CACHE[cache_key] = (retriever, doc_ids)
            while len(_BM25S_INDEX_CACHE) > _BM25S_CACHE_MAX_ENTRIES:
                _BM25S_INDEX_CACHE.popitem(last=False)
            self._retriever = retriever
            self._doc_ids = doc_ids
            self._loaded_key = cache_key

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
                "BM25sLexicalChannel requires SQL FORCE-RLS allowed_doc_ids when scoped"
            )
        import bm25s

        self._ensure_loaded()
        assert self._retriever is not None and self._doc_ids is not None
        retriever = self._retriever
        doc_ids = self._doc_ids
        if not doc_ids or top_k <= 0:
            return []
        stemmer = self._get_stemmer()
        fetch_k = (
            min(len(doc_ids), top_k)
            if allowed_doc_ids is None
            else min(len(doc_ids), max(top_k * 4, 1000))
        )
        q_tokens = bm25s.tokenize(
            [query], stopwords="en", lower=True, stemmer=stemmer, show_progress=False
        )
        idxs, _scores = retriever.retrieve(q_tokens, k=fetch_k, show_progress=False)
        out: list[str] = []
        for idx in idxs[0]:
            did = doc_ids[int(idx)]
            if allowed_doc_ids is not None and did not in allowed_doc_ids:
                continue
            out.append(did)
            if len(out) >= top_k:
                break
        return out


def fetch_whole_docs_by_ids(
    rls_pool: RLSConnectionManager,
    *,
    tenant_id: str,
    principal_scopes: list[str],
    domain_id: str,
    doc_ids: Sequence[str],
) -> dict[str, dict[str, Any]]:
    """Loads hydrated whole docs from FORCE-RLS whole_documents with explicit columns."""
    if not doc_ids:
        return {}
    unique_ids = list(dict.fromkeys(str(d) for d in doc_ids))
    sql = (
        "SELECT doc_id, source_type, doc_title, date_hint, content, merged_row_count "
        "FROM whole_documents "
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
