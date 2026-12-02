"""Principal-aware repository adapter unifying PG17 RLS and in-memory test backends."""

from __future__ import annotations

import logging
import re
from typing import Any
from uuid import UUID

from psycopg import Connection

from context_scout.agents.preflight_pkg.bound_graph_pg import (
    BoundGraphPgMixin,
    RepositoryQueryError,
)
from context_scout.agents.preflight_pkg.constants_and_state import (
    PROMPT_STOPWORDS,
    _embed_query_for_hybrid_rrf,
)
from context_scout.db.repositories import (
    ASTEdgeRecord,
    ASTSymbolRecord,
    CalibratedRankedSearchHit,
    CodeFileRecord,
    DocChunkRecord,
    InMemoryRLSRepository,
    JiraIssueRecord,
    PostgresRLSRepository,
    ScoutSessionRecord,
    SideEffectRecord,
)
from context_scout.retrieval.embedder import (
    is_test_hash_embeddings_enabled as _is_test_hash_embeddings_enabled,
)
from context_scout.schemas.contracts import (
    DocumentScope,
    PrincipalContext,
)

logger = logging.getLogger(__name__)


class BoundGraphRepository(BoundGraphPgMixin):
    """Adapts principal-based or PG17 RLS repositories to ScoutGraphRepository."""

    def __init__(
        self,
        repo: Any,
        conn: Connection[tuple[object, ...]] | None = None,
    ) -> None:
        self._repo = repo
        self._conn = conn
        self._files_cache: dict[tuple[UUID, tuple[str, ...], str, int], list[CodeFileRecord]] = {}
        self._symbols_cache: dict[
            tuple[UUID, tuple[str, ...], str, int], list[ASTSymbolRecord]
        ] = {}
        self._edges_cache: dict[tuple[UUID, tuple[str, ...], str, int], list[ASTEdgeRecord]] = {}
        self._chunks_cache: dict[
            tuple[UUID, tuple[str, ...], str, str | None, bool, int], list[DocChunkRecord]
        ] = {}

    def _use_pg17(self) -> bool:
        if self._conn is not None or self._repo is None:
            return True
        if isinstance(self._repo, InMemoryRLSRepository):
            return False
        return isinstance(self._repo, PostgresRLSRepository) or hasattr(
            self._repo, "connection_manager"
        )

    def _has_in_memory_domain_records(self, domain_id: str) -> bool:
        # Any non-PG17 repository (InMemoryRLSRepository or test double) is isolated;
        # never fall through to live PG17 when a method returns [].
        return not self._use_pg17()

    def search_visible_doc_chunks_calibrated(
        self,
        principal: PrincipalContext,
        domain_id: str,
        query_text: str,
        market_scope: DocumentScope | None = None,
        limit: int = 50,
        min_calibrated_score: float = 0.0,
    ) -> tuple[list[DocChunkRecord], list[CalibratedRankedSearchHit]]:
        """Search visible doc chunks returning both records and calibrated hit scores."""
        use_hash_for_tests = _is_test_hash_embeddings_enabled()
        if self._use_pg17() and query_text.strip() and not use_hash_for_tests:
            try:
                query_vec = _embed_query_for_hybrid_rrf(query_text)
                pg_repo = (
                    self._repo
                    if isinstance(self._repo, PostgresRLSRepository)
                    else PostgresRLSRepository()
                )
                with self._pg_tx(principal) as conn:
                    raw_hits = pg_repo.search_doc_chunks_hybrid_rrf(
                        conn=conn,
                        domain_id=domain_id,
                        query_text=query_text,
                        query_embedding=query_vec,
                        market_scope=market_scope,
                        top_k=limit,
                        min_calibrated_score=min_calibrated_score,
                    )
                cal_hits = [
                    h
                    if isinstance(h, CalibratedRankedSearchHit)
                    else CalibratedRankedSearchHit(
                        item_id=h.item_id,
                        qualified_name_or_title=h.qualified_name_or_title,
                        normalized_rrf_score=h.normalized_rrf_score,
                        trigram_rank=h.trigram_rank,
                        bm25_rank=h.bm25_rank,
                        vector_rank=h.vector_rank,
                        calibrated_score=h.normalized_rrf_score,
                        domain_id=domain_id,
                    )
                    for h in raw_hits
                ]
                if not cal_hits:
                    # PG17 hybrid search ran and filtered everything below the relevance floor.
                    return [], []
                ordered_ids = [str(h.item_id) for h in cal_hits]
                fetched = self.get_doc_chunks_by_ids(principal, domain_id, ordered_ids)
                by_id = {str(c.chunk_id): c for c in fetched}
                ranked_chunks = [by_id[cid] for cid in ordered_ids if cid in by_id]
                matched_hits = [h for h in cal_hits if str(h.item_id) in by_id]
                return ranked_chunks[:limit], matched_hits[:limit]
            except RepositoryQueryError:
                raise
            except Exception as exc:
                if "psycopg" in type(exc).__module__:
                    raise RepositoryQueryError(
                        f"PG17 calibrated hybrid RRF doc search failed: {exc}"
                    ) from exc
                logger.warning(
                    "PG17 calibrated hybrid RRF doc search unavailable (%s): %s",
                    type(exc).__name__,
                    exc,
                )
                raise RepositoryQueryError(
                    f"PG17 calibrated hybrid RRF doc search unavailable: {exc}"
                ) from exc

        base_chunks = self.list_visible_doc_chunks(principal, domain_id, market_scope)
        if not base_chunks and market_scope is not None:
            base_chunks = self.list_visible_doc_chunks(principal, domain_id, None)
        if not base_chunks:
            return [], []
        if not query_text.strip():
            return base_chunks[:limit], []

        words = [
            w.lower()
            for w in re.findall(r"[A-Za-z0-9_]{2,}", query_text)
            if w.lower() not in PROMPT_STOPWORDS
        ]
        if not words:
            return base_chunks[:limit], []
        proper_nouns = [
            t.lower()
            for t in re.findall(r"\b[A-Z][a-z]{3,}\b", query_text.strip()[1:])
            if t.lower() not in PROMPT_STOPWORDS
        ]

        def _score_chunk(chk: DocChunkRecord) -> tuple[int, float, bool, int]:
            title_l = chk.doc_title.lower()
            sec_l = chk.section_heading.lower()
            body_l = chk.verbatim_content.lower()
            combined_l = f"{title_l} {sec_l} {body_l}"
            word_hits = 0
            any_in_title = False
            s = 0.0
            for w in words:
                stem = w[:-1] if (len(w) >= 5 and w.endswith("s") and not w.endswith("ss")) else w
                pats: tuple[str, ...] = (
                    (rf"\b{re.escape(w)}\b",)
                    if stem == w
                    else (rf"\b{re.escape(w)}\b", rf"\b{re.escape(stem)}\b")
                )
                in_title = any(bool(re.search(p, title_l)) for p in pats)
                in_sec = any(bool(re.search(p, sec_l)) for p in pats)
                in_body = any(bool(re.search(p, body_l)) for p in pats)
                if in_title or in_sec or in_body:
                    word_hits += 1
                if in_title:
                    any_in_title = True
                    s += 6.0
                if in_sec:
                    s += 3.0
                if in_body:
                    s += 1.0
            proper_hits = sum(
                1 for pn in proper_nouns if bool(re.search(rf"\b{re.escape(pn)}\b", combined_l))
            )
            if market_scope is not None and chk.market_scope == market_scope:
                s += 5.0
            elif chk.market_scope and any(
                w in chk.market_scope.lower() for w in words if len(w) >= 3
            ):
                s += 4.0
            return word_hits, s + (chk.authority_weight * 0.1), any_in_title, proper_hits

        scored_pairs = [(chk, _score_chunk(chk)) for chk in base_chunks]
        matching_pairs = [
            (chk, wh, sc, tit, ph) for chk, (wh, sc, tit, ph) in scored_pairs if wh > 0
        ]
        if not matching_pairs:
            # Zero query concepts matched any visible chunk: return empty instead of noise.
            return [], []

        matching_pairs.sort(key=lambda item: (item[1], item[2]), reverse=True)
        selected = matching_pairs[:limit]
        max_possible = max(1.0, len(words) * 1.0)
        synth_hits = []
        for idx, (chk, wh, sc, _any_in_title, proper_hits) in enumerate(selected):
            cov = wh / max_possible
            missing_named_entity = bool(
                (len(proper_nouns) >= 2 and proper_hits * 2 < len(proper_nouns))
                or (len(proper_nouns) == 1 and proper_hits == 0 and wh < 2)
            )
            if missing_named_entity:
                cal_sc = round(min(0.38, 0.20 + 0.30 * cov), 4)
            else:
                base_cal = 0.30 + 0.60 * cov if (wh >= 2 or len(words) == 1) else 0.28 + 0.42 * cov
                cal_sc = round(min(0.95, base_cal), 4)
            rrf_sc = (
                round(min(0.96, max(cal_sc, 0.68 + 0.25 * cov)), 4)
                if (not missing_named_entity and (wh >= 2 or wh >= len(words)))
                else round(min(0.95, max(cal_sc, 0.30 + 0.45 * cov)), 4)
            )
            synth_hits.append(
                CalibratedRankedSearchHit(
                    item_id=chk.chunk_id,
                    qualified_name_or_title=f"{chk.doc_title} > {chk.section_heading}",
                    normalized_rrf_score=rrf_sc,
                    trigram_rank=idx + 1,
                    bm25_rank=idx + 1,
                    vector_rank=idx + 1,
                    cosine_similarity=0.0,
                    bm25_score=round(sc, 4),
                    trigram_score=0.0,
                    raw_rrf_score=rrf_sc,
                    calibrated_score=cal_sc,
                    domain_id=domain_id,
                    lexical_coverage=round(cov, 4),
                )
            )
        if min_calibrated_score > 0.0:
            filtered = [
                (chk, hit)
                for (chk, _wh, _sc, _tit, _ph), hit in zip(selected, synth_hits, strict=True)
                if hit.calibrated_score >= min_calibrated_score
            ]
            return [c for c, _ in filtered], [h for _, h in filtered]
        return [chk for chk, _wh, _sc, _tit, _ph in selected], synth_hits

    def search_hybrid_rrf_doc_chunks(
        self,
        principal: PrincipalContext,
        domain_id: str,
        query_text: str,
        *,
        market_scope: DocumentScope | None = None,
        top_k: int = 5,
        min_calibrated_score: float = 0.0,
    ) -> tuple[list[DocChunkRecord], list[CalibratedRankedSearchHit]]:
        """Execute real 3-way hybrid RRF doc search across PG17 or InMemoryRLSRepository."""
        if not query_text.strip():
            return self.list_visible_doc_chunks(principal, domain_id, market_scope)[:top_k], []

        if self._use_pg17():
            return self.search_visible_doc_chunks_calibrated(
                principal,
                domain_id,
                query_text,
                market_scope=market_scope,
                limit=top_k,
                min_calibrated_score=min_calibrated_score,
            )

        use_hash_for_tests = _is_test_hash_embeddings_enabled()
        if hasattr(self._repo, "search_doc_chunks_hybrid_rrf") and not use_hash_for_tests:
            base_chunks = self.list_visible_doc_chunks(principal, domain_id, market_scope)
            if not base_chunks:
                return [], []
            query_vec = _embed_query_for_hybrid_rrf(query_text)
            chunk_dim = len(base_chunks[0].embedding) if base_chunks[0].embedding else 0
            if chunk_dim > 0 and chunk_dim == len(query_vec):
                raw_hits = self._repo.search_doc_chunks_hybrid_rrf(
                    principal=principal,
                    domain_id=domain_id,
                    query_text=query_text,
                    query_embedding=query_vec,
                    market_scope=market_scope,
                    top_k=top_k,
                    min_calibrated_score=min_calibrated_score,
                )
                cal_hits = [
                    h
                    if isinstance(h, CalibratedRankedSearchHit)
                    else CalibratedRankedSearchHit(
                        item_id=h.item_id,
                        qualified_name_or_title=h.qualified_name_or_title,
                        normalized_rrf_score=h.normalized_rrf_score,
                        trigram_rank=h.trigram_rank,
                        bm25_rank=h.bm25_rank,
                        vector_rank=h.vector_rank,
                        calibrated_score=h.normalized_rrf_score,
                        domain_id=domain_id,
                    )
                    for h in raw_hits
                ]
                by_id = {c.chunk_id: c for c in base_chunks}
                ranked_chunks = [by_id[h.item_id] for h in cal_hits if h.item_id in by_id]
                matched_hits = [h for h in cal_hits if h.item_id in by_id]
                return ranked_chunks[:top_k], matched_hits[:top_k]

        return self.search_visible_doc_chunks_calibrated(
            principal,
            domain_id,
            query_text,
            market_scope=market_scope,
            limit=top_k,
            min_calibrated_score=min_calibrated_score,
        )

    def search_visible_doc_chunks(
        self,
        principal: PrincipalContext,
        domain_id: str,
        query_text: str,
        market_scope: DocumentScope | None = None,
        limit: int = 50,
    ) -> list[DocChunkRecord]:
        if hasattr(self._repo, "search_visible_doc_chunks"):
            try:
                result = self._repo.search_visible_doc_chunks(
                    principal=principal,
                    domain_id=domain_id,
                    query_text=query_text,
                    market_scope=market_scope,
                    limit=limit,
                )
                if isinstance(result, list) and result:
                    return result
            except Exception as e:
                logger.debug("search_visible_doc_chunks fallback: %s", e)

        chunks, _ = self.search_visible_doc_chunks_calibrated(
            principal=principal,
            domain_id=domain_id,
            query_text=query_text,
            market_scope=market_scope,
            limit=limit,
        )
        return chunks

    def get_doc_chunks_by_ids(
        self,
        principal: PrincipalContext,
        domain_id: str,
        chunk_ids: list[str],
        *,
        include_stale: bool = False,
    ) -> list[DocChunkRecord]:
        if not chunk_ids:
            return []
        if hasattr(self._repo, "get_doc_chunks_by_ids"):
            try:
                result = self._repo.get_doc_chunks_by_ids(
                    principal=principal,
                    domain_id=domain_id,
                    chunk_ids=chunk_ids,
                )
                if isinstance(result, list) and result:
                    return result
            except Exception as e:
                logger.debug("get_doc_chunks_by_ids fallback: %s", e)
        if self._use_pg17():
            parsed_uuids: list[UUID] = []
            for cid in chunk_ids:
                try:
                    parsed_uuids.append(UUID(str(cid)))
                except ValueError:
                    continue
            if not parsed_uuids:
                return []
            return self._query_pg_doc_chunks(
                principal=principal,
                domain_id=domain_id,
                include_stale=include_stale,
                chunk_ids=parsed_uuids,
            )
        visible = self.list_visible_doc_chunks(principal, domain_id, include_stale=include_stale)
        wanted = set(chunk_ids)
        return [c for c in visible if str(c.chunk_id) in wanted]

    def search_visible_ast_symbols_calibrated(
        self,
        principal: PrincipalContext,
        domain_id: str,
        query_text: str,
        limit: int = 50,
        min_calibrated_score: float = 0.0,
    ) -> tuple[list[ASTSymbolRecord], list[CalibratedRankedSearchHit]]:
        """Search visible AST symbols returning both records and calibrated hit scores."""
        use_hash_for_tests = _is_test_hash_embeddings_enabled()
        if self._use_pg17() and query_text.strip() and not use_hash_for_tests:
            try:
                query_vec = _embed_query_for_hybrid_rrf(query_text)
                pg_repo = (
                    self._repo
                    if isinstance(self._repo, PostgresRLSRepository)
                    else PostgresRLSRepository()
                )
                with self._pg_tx(principal) as conn:
                    raw_hits = pg_repo.search_symbols_hybrid_rrf(
                        conn=conn,
                        domain_id=domain_id,
                        query_text=query_text,
                        query_embedding=query_vec,
                        top_k=limit,
                        min_calibrated_score=min_calibrated_score,
                    )
                cal_hits = [
                    h
                    if isinstance(h, CalibratedRankedSearchHit)
                    else CalibratedRankedSearchHit(
                        item_id=h.item_id,
                        qualified_name_or_title=h.qualified_name_or_title,
                        normalized_rrf_score=h.normalized_rrf_score,
                        trigram_rank=h.trigram_rank,
                        bm25_rank=h.bm25_rank,
                        vector_rank=h.vector_rank,
                        calibrated_score=h.normalized_rrf_score,
                        domain_id=domain_id,
                    )
                    for h in raw_hits
                ]
                if not cal_hits:
                    return [], []
                sym_ids = [h.item_id for h in cal_hits]
                fetched = self._query_pg_ast_symbols(principal, domain_id, symbol_ids=sym_ids)
                by_id = {s.symbol_id: s for s in fetched}
                ranked_syms = [by_id[h.item_id] for h in cal_hits if h.item_id in by_id]
                matched_hits = [h for h in cal_hits if h.item_id in by_id]
                return ranked_syms[:limit], matched_hits[:limit]
            except Exception as exc:
                logger.debug(
                    "PG17 calibrated hybrid RRF symbol search fallback (%s): %s",
                    type(exc).__name__,
                    exc,
                )

        visible = self.list_visible_ast_symbols(principal, domain_id)
        if not visible:
            return [], []
        if not query_text.strip():
            return visible[:limit], []
        q_l = query_text.strip().lower()
        words = [
            w.lower()
            for w in re.findall(r"[A-Za-z0-9_]{2,}", query_text)
            if w.lower() not in PROMPT_STOPWORDS
        ]
        sym_proper_nouns = [
            t.lower()
            for t in re.findall(r"\b[A-Z][a-z]{3,}\b", query_text.strip()[1:])
            if t.lower() not in PROMPT_STOPWORDS
        ]
        matched_pairs: list[tuple[ASTSymbolRecord, float, float, float]] = []
        for s in visible:
            hay = f"{s.qualified_name} {s.signature_skeleton} {s.contextual_summary}".lower()
            raw_leaf = s.qualified_name.split(".")[-1]
            short_sym = raw_leaf.lower()
            is_code_style_sym = (
                "_" in raw_leaf or any(ch.isupper() for ch in raw_leaf[1:]) or len(words) <= 1
            )
            exact_short = (
                len(short_sym) >= 3
                and is_code_style_sym
                and bool(re.search(rf"\b{re.escape(short_sym)}\b", q_l))
            )
            if q_l in hay or exact_short:
                matched_pairs.append((s, 0.90, 0.92, 1.0))
            elif words:
                hits_n = sum(
                    1
                    for w in words
                    if re.search(rf"\b{re.escape(w)}\b", hay) or (len(w) >= 5 and w in hay)
                )
                if hits_n > 0:
                    cov = hits_n / len(words)
                    qname_l = s.qualified_name.lower()
                    name_hits = sum(1 for w in words if len(w) >= 3 and w in qname_l)
                    pn_hits = sum(1 for pn in sym_proper_nouns if pn in hay)
                    missing_pn = bool(
                        name_hits < 3
                        and (
                            (len(sym_proper_nouns) >= 2 and pn_hits * 2 < len(sym_proper_nouns))
                            or (len(sym_proper_nouns) == 1 and pn_hits == 0 and hits_n < 2)
                        )
                    )
                    if missing_pn:
                        cal_sc = round(min(0.38, 0.20 + 0.25 * cov), 4)
                        rrf_sc = cal_sc
                    else:
                        cal_sc = round(min(0.88, 0.25 + 0.60 * cov), 4)
                        rrf_sc = (
                            round(min(0.92, max(cal_sc, 0.68 + 0.24 * cov)), 4)
                            if (hits_n >= 2 or hits_n >= len(words))
                            else cal_sc
                        )
                    matched_pairs.append((s, cal_sc, rrf_sc, round(cov, 4)))
        matched_pairs.sort(key=lambda item: (item[1], item[2]), reverse=True)
        selected = matched_pairs[:limit]
        synth_hits = [
            CalibratedRankedSearchHit(
                item_id=sym.symbol_id,
                qualified_name_or_title=sym.qualified_name,
                normalized_rrf_score=rrf_sc,
                trigram_rank=idx + 1,
                bm25_rank=idx + 1,
                vector_rank=idx + 1,
                calibrated_score=cal_sc,
                domain_id=domain_id,
                lexical_coverage=cov,
            )
            for idx, (sym, cal_sc, rrf_sc, cov) in enumerate(selected)
        ]
        if min_calibrated_score > 0.0:
            filtered = [
                (sym, hit)
                for (sym, _cal, _rrf, _cov), hit in zip(selected, synth_hits, strict=True)
                if hit.calibrated_score >= min_calibrated_score
            ]
            return [s for s, _ in filtered], [h for _, h in filtered]
        return [sym for sym, _cal, _rrf, _cov in selected], synth_hits

    def search_visible_ast_symbols(
        self,
        principal: PrincipalContext,
        domain_id: str,
        query_text: str,
        limit: int = 50,
    ) -> list[ASTSymbolRecord]:
        if hasattr(self._repo, "search_visible_ast_symbols"):
            try:
                result = self._repo.search_visible_ast_symbols(
                    principal=principal,
                    domain_id=domain_id,
                    query_text=query_text,
                    limit=limit,
                )
                if isinstance(result, list):
                    return result
            except Exception as e:
                logger.debug("search_visible_ast_symbols fallback: %s", e)
        syms, _ = self.search_visible_ast_symbols_calibrated(
            principal=principal,
            domain_id=domain_id,
            query_text=query_text,
            limit=limit,
        )
        return syms

    def get_code_files_by_ids(
        self,
        principal: PrincipalContext,
        domain_id: str,
        file_ids: list[UUID | str],
    ) -> list[CodeFileRecord]:
        if hasattr(self._repo, "get_code_files_by_ids"):
            try:
                result = self._repo.get_code_files_by_ids(
                    principal=principal,
                    domain_id=domain_id,
                    file_ids=file_ids,
                )
                if isinstance(result, list):
                    return result
            except Exception as e:
                logger.debug("get_code_files_by_ids fallback: %s", e)
        visible = self.list_visible_code_files(principal, domain_id)
        wanted = {str(fid) for fid in file_ids}
        return [f for f in visible if str(f.file_id) in wanted]

    def get_code_files_by_paths(
        self,
        principal: PrincipalContext,
        domain_id: str,
        file_paths: list[str],
    ) -> list[CodeFileRecord]:
        if hasattr(self._repo, "get_code_files_by_paths"):
            try:
                result = self._repo.get_code_files_by_paths(
                    principal=principal,
                    domain_id=domain_id,
                    file_paths=file_paths,
                )
                if isinstance(result, list):
                    return result
            except Exception as e:
                logger.debug("get_code_files_by_paths fallback: %s", e)
        visible = self.list_visible_code_files(principal, domain_id)
        wanted = {p.strip() for p in file_paths if p and p.strip()}
        return [f for f in visible if f.file_path in wanted]

    def list_visible_side_effects(
        self,
        principal: PrincipalContext,
        domain_id: str,
        *,
        effect_category: str | None = None,
        repo_name: str | None = None,
        file_path: str | None = None,
    ) -> list[SideEffectRecord]:
        """Lists side effects visible under RLS across PG17 or InMemoryRLSRepository."""
        if not self._use_pg17() and hasattr(self._repo, "list_visible_side_effects"):
            return list(
                self._repo.list_visible_side_effects(
                    principal,
                    domain_id,
                    effect_category=effect_category,
                    repo_name=repo_name,
                    file_path=file_path,
                )
            )
        if not self._use_pg17() and self._has_in_memory_domain_records(domain_id):
            return []
        pg_repo = (
            self._repo if isinstance(self._repo, PostgresRLSRepository) else PostgresRLSRepository()
        )
        try:
            with self._pg_tx(principal) as conn:
                return pg_repo.list_visible_side_effects(
                    conn,
                    domain_id,
                    effect_category=effect_category,
                    repo_name=repo_name,
                    file_path=file_path,
                )
        except Exception as exc:
            logger.debug(
                "PG17 list_visible_side_effects skipped (%s): %s",
                type(exc).__name__,
                exc,
            )
            return []

    def list_visible_jira_issues(
        self,
        principal: PrincipalContext,
        domain_id: str,
        *,
        project_key: str | None = None,
    ) -> list[JiraIssueRecord]:
        """Lists Jira issues visible under RLS across PG17 or InMemoryRLSRepository."""
        if not self._use_pg17() and hasattr(self._repo, "list_jira_issues"):
            return list(self._repo.list_jira_issues(principal, domain_id, project_key=project_key))
        if not self._use_pg17() and self._has_in_memory_domain_records(domain_id):
            return []
        pg_repo = (
            self._repo if isinstance(self._repo, PostgresRLSRepository) else PostgresRLSRepository()
        )
        try:
            with self._pg_tx(principal) as conn:
                return pg_repo.list_jira_issues(conn, domain_id, project_key=project_key)
        except Exception as exc:
            logger.debug(
                "PG17 list_visible_jira_issues skipped (%s): %s",
                type(exc).__name__,
                exc,
            )
            return []

    def get_scout_session(
        self,
        principal: PrincipalContext,
        session_id: str,
    ) -> ScoutSessionRecord | None:
        """Loads a multi-turn scout session under RLS (never using admin pool)."""
        if not self._use_pg17() and hasattr(self._repo, "get_scout_session"):
            res = self._repo.get_scout_session(principal, session_id)
            return res if isinstance(res, ScoutSessionRecord) else None
        if not self._use_pg17():
            return None
        pg_repo = (
            self._repo if isinstance(self._repo, PostgresRLSRepository) else PostgresRLSRepository()
        )
        try:
            with self._pg_tx(principal) as conn:
                return pg_repo.get_scout_session(conn, session_id, principal_id=principal.user_id)
        except Exception as exc:
            logger.debug(
                "PG17 get_scout_session skipped (%s): %s",
                type(exc).__name__,
                exc,
            )
            return None

    def upsert_scout_session(
        self,
        principal: PrincipalContext,
        record: ScoutSessionRecord,
    ) -> ScoutSessionRecord:
        """Persists a multi-turn scout session under RLS (never using admin pool)."""
        if not self._use_pg17() and hasattr(self._repo, "upsert_scout_session"):
            res = self._repo.upsert_scout_session(principal, record)
            if isinstance(res, ScoutSessionRecord):
                return res
        if not self._use_pg17():
            return record
        pg_repo = (
            self._repo if isinstance(self._repo, PostgresRLSRepository) else PostgresRLSRepository()
        )
        try:
            with self._pg_tx(principal) as conn:
                return pg_repo.upsert_scout_session(conn, record)
        except Exception as exc:
            logger.debug(
                "PG17 upsert_scout_session skipped (%s): %s",
                type(exc).__name__,
                exc,
            )
            return record

    def resolve_branch_overlay(
        self,
        principal: PrincipalContext,
        domain_id: str,
        branch_id: str | None,
    ) -> tuple[Any | None, list[Any]]:
        """Resolves active MR/branch RefSnapshotRecord and OverlayFileDeltaRecords under RLS."""
        clean_branch = (branch_id or "").strip()
        if not clean_branch or clean_branch.lower() in {"main", "master", "head"}:
            return (None, [])

        def _match_snapshot(snaps: list[Any]) -> Any | None:
            if not snaps:
                return None
            norm = clean_branch.lower()
            # Exact match on snapshot_id, ref_name, mr_iid, or "mr/<iid>" / "mr-!<iid>"
            for snap in snaps:
                sid_l = str(getattr(snap, "snapshot_id", "") or "").lower()
                ref_l = str(getattr(snap, "ref_name", "") or "").lower()
                iid_l = str(getattr(snap, "mr_iid", "") or "").lower()
                if norm in {
                    sid_l,
                    ref_l,
                    iid_l,
                    f"mr/{iid_l}",
                    f"mr-{iid_l}",
                    f"mr:!{iid_l}",
                    f"!{iid_l}",
                }:
                    return snap
            # Generic overlay selector picks the latest open merge_request/branch snapshot.
            if norm in {"mr-overlay-active", "mr:overlay-draft", "overlay", "mr-active"}:
                for snap in snaps:
                    if str(getattr(snap, "ref_kind", "")) in {"merge_request", "pull_request"}:
                        return snap
                return snaps[0]
            return None

        if not self._use_pg17():
            if hasattr(self._repo, "list_ref_snapshots") and hasattr(
                self._repo, "list_overlay_file_deltas"
            ):
                snaps = list(self._repo.list_ref_snapshots(principal, domain_id))
                matched = _match_snapshot(snaps)
                if matched is None:
                    return (None, [])
                deltas = list(
                    self._repo.list_overlay_file_deltas(principal, domain_id, matched.snapshot_id)
                )
                return (matched, deltas)
            return (None, [])

        pg_repo = (
            self._repo if isinstance(self._repo, PostgresRLSRepository) else PostgresRLSRepository()
        )
        try:
            with self._pg_tx(principal) as conn:
                snaps = pg_repo.list_ref_snapshots(conn, domain_id)
                matched = _match_snapshot(snaps)
                if matched is None:
                    return (None, [])
                deltas = pg_repo.list_overlay_file_deltas(conn, domain_id, matched.snapshot_id)
                return (matched, deltas)
        except Exception as exc:
            logger.debug(
                "PG17 resolve_branch_overlay skipped (%s): %s",
                type(exc).__name__,
                exc,
            )
            return (None, [])
