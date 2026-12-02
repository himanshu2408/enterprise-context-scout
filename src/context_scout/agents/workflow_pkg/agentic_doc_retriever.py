"""Bounded multi-hop AgenticDocRetriever (max_hops=3) over PG17 FORCE RLS tools."""

from __future__ import annotations

import logging
import re
import time
from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import date, datetime
from itertools import combinations
from typing import Any
from uuid import UUID

from context_scout.db.schema import DocChunkRecord
from context_scout.schemas.contracts import PrincipalContext

logger = logging.getLogger(__name__)

CHAT_OR_TRANSCRIPT_SOURCES = frozenset(
    {"slack", "gmail", "email", "fireflies", "teams", "chat", "transcript"}
)

_ISSUE_KEY_RE = re.compile(r"\b([A-Z][A-Z0-9]{1,9}-\d{1,6})\b")
_PR_REF_RE = re.compile(r"(?:^|\s)#(\d{2,7})\b")
_URL_RE = re.compile(r"https?://[^\s<>\"')]+")
_HANDLE_RE = re.compile(r"(?:^|\s)@([A-Za-z0-9._-]{2,40})")
_QUOTED_RE = re.compile(r'["“]([^"”]{3,80})["”]')
_ISO_DATE_RE = re.compile(r"\b(20\d{2}-\d{2}-\d{2}|19\d{2}-\d{2}-\d{2})\b")
_HUMAN_DATE_RE = re.compile(
    r"\b(January|February|March|April|May|June|July|August|September|October|November|December|"
    r"Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)\s+(\d{1,2}),?\s+(20\d{2}|19\d{2})\b",
    re.IGNORECASE,
)

_RECENCY_MARKERS = frozenset(
    {"latest", "current", "currently", "recent", "recently", "updated", "supersede", "final", "now"}
)
_MULTI_DOC_RE = re.compile(
    r"\b(all|every|list|compare|comparison|conflict|conflicting|disagree|"
    r"across|both|multiple|each|statuses|owners|timeline|history)\b",
    re.IGNORECASE,
)
_LOW_IDF_WORDS = frozenset(
    {
        "the",
        "and",
        "for",
        "with",
        "that",
        "this",
        "from",
        "into",
        "what",
        "when",
        "where",
        "which",
        "who",
        "whom",
        "whose",
        "why",
        "how",
        "are",
        "was",
        "were",
        "been",
        "being",
        "have",
        "has",
        "had",
        "does",
        "did",
        "can",
        "could",
        "would",
        "should",
        "about",
        "according",
        "please",
        "tell",
        "explain",
        "describe",
        "after",
        "before",
        "during",
        "under",
        "over",
        "between",
        "recent",
        "recently",
        "used",
        "using",
        "new",
        "our",
        "their",
        "they",
        "saw",
        "reported",
        "caused",
        "brief",
        "notes",
        "plan",
        "process",
        "team",
        "users",
        "customer",
        "customers",
        "project",
        "system",
        "service",
        "data",
        "time",
        "high",
        "low",
        "default",
        "total",
        "monthly",
        "short",
        "quick",
        "long",
        "whole",
        "keep",
        "keeping",
        "make",
        "made",
        "enterprise",
        "company",
        "hosted",
        "temporary",
        "mitigation",
        "applied",
        "started",
        "moving",
        "adding",
        "evaluating",
        "oriented",
        "set",
        "target",
        "four",
        "two",
        "main",
        "categories",
        "level",
        "mid",
        "sized",
        "internal",
        "support",
    }
)


@dataclass(frozen=True)
class CrossDocReferenceSet:
    """Deterministic cross-document references extracted from retrieved chunks."""

    issue_keys: tuple[str, ...] = ()
    pr_refs: tuple[str, ...] = ()
    urls: tuple[str, ...] = ()
    handles: tuple[str, ...] = ()
    quoted_titles: tuple[str, ...] = ()
    thread_ids: tuple[str, ...] = ()


@dataclass(frozen=True)
class QueryProbePlan:
    """General-purpose multi-probe decomposition for Hop 1 and gap-chasing."""

    full_query: str
    exact_terms: tuple[str, ...]
    phrase_queries: tuple[str, ...]
    websearch_probes: tuple[str, ...]
    bridge_subqueries: tuple[str, ...]
    recency_intent: bool
    is_multihop_or_comparison: bool


@dataclass
class AgenticRetrievalResult:
    """Output of bounded multi-hop retrieval with sibling window hydration."""

    chunks: list[DocChunkRecord]
    ranked_doc_ids: list[str]
    doc_scores: dict[str, float] = field(default_factory=dict)
    effective_dates: dict[str, date | None] = field(default_factory=dict)
    hops_used: int = 1
    latency_ms: float = 0.0
    cross_refs_followed: list[str] = field(default_factory=list)
    temporal_conflict_detected: bool = False


def _parse_date_candidate(raw: object) -> date | None:
    if isinstance(raw, datetime):
        return raw.date()
    if isinstance(raw, date):
        return raw
    txt = str(raw or "").strip()
    if not txt:
        return None
    try:
        return datetime.fromisoformat(txt.replace("Z", "+00:00")).date()
    except ValueError:
        pass
    m_iso = _ISO_DATE_RE.search(txt)
    if m_iso:
        try:
            return date.fromisoformat(m_iso.group(1))
        except ValueError:
            pass
    m_hum = _HUMAN_DATE_RE.search(txt)
    if m_hum:
        for fmt in ("%B %d %Y", "%b %d %Y"):
            try:
                return datetime.strptime(
                    f"{m_hum.group(1)} {m_hum.group(2)} {m_hum.group(3)}", fmt
                ).date()
            except ValueError:
                continue
    return None


def extract_effective_doc_date(chunk: DocChunkRecord) -> date | None:
    """Extracts effective date from published_date, metadata_json, or header/body prefix."""
    if chunk.published_date is not None:
        return chunk.published_date
    meta = chunk.metadata_json or {}
    for key in ("published_at", "created_at", "updated_at", "date", "timestamp", "sent_at"):
        val = meta.get(key)
        if val:
            parsed = _parse_date_candidate(val)
            if parsed is not None:
                return parsed
    head_text = f"{chunk.contextual_header}\n{chunk.verbatim_content[:400]}"
    return _parse_date_candidate(head_text)


def extract_cross_doc_references(chunks: Sequence[DocChunkRecord]) -> CrossDocReferenceSet:
    """Deterministically extracts issue keys, #PRs, URLs, @handles, titles & thread IDs."""
    issues: list[str] = []
    prs: list[str] = []
    urls: list[str] = []
    handles: list[str] = []
    quoted: list[str] = []
    threads: list[str] = []

    for c in chunks:
        text = f"{c.doc_title}\n{c.contextual_header}\n{c.verbatim_content}"
        issues.extend(_ISSUE_KEY_RE.findall(text))
        prs.extend(f"#{m}" for m in _PR_REF_RE.findall(text))
        urls.extend(_URL_RE.findall(text))
        handles.extend(_HANDLE_RE.findall(text))
        quoted.extend(_QUOTED_RE.findall(text))
        meta = c.metadata_json or {}
        for tkey in ("thread_ts", "parent_id", "in_reply_to", "jira_key", "issue_key"):
            val = meta.get(tkey)
            if val and str(val).strip():
                threads.append(str(val).strip())

    return CrossDocReferenceSet(
        issue_keys=tuple(dict.fromkeys(issues))[:12],
        pr_refs=tuple(dict.fromkeys(prs))[:8],
        urls=tuple(dict.fromkeys(urls))[:8],
        handles=tuple(dict.fromkeys(handles))[:8],
        quoted_titles=tuple(dict.fromkeys(quoted))[:6],
        thread_ids=tuple(dict.fromkeys(threads))[:6],
    )


def extract_websearch_probes(query: str) -> list[str]:
    """Builds non-starving websearch_to_tsquery branches for PG17 BitmapOr avoidance."""
    probes: list[str] = []
    cap_phrases = re.findall(r"\b([A-Z][A-Za-z0-9]{2,}(?:\s+[A-Z][A-Za-z0-9]{2,})+)\b", query)
    for cp in cap_phrases[:3]:
        probes.append(f'"{cp}"')
    hyphs = re.findall(r"\b([A-Za-z0-9]+(?:-[A-Za-z0-9]+)+)\b", query)
    for hy in hyphs[:3]:
        probes.append(f'"{hy.replace("-", " ")}"')

    words_with_pos = list(re.finditer(r"\b[A-Za-z0-9]{2,}\b", query))
    anchors: list[str] = []
    content: list[str] = []
    for idx, m in enumerate(words_with_pos):
        w = m.group(0)
        wl = w.lower()
        if wl in _LOW_IDF_WORDS:
            continue
        is_anc = (
            (w.isupper() and len(w) >= 2)
            or (any(c.isdigit() for c in w) and not (w.isdigit() and len(w) <= 2))
            or (idx > 0 and w[0].isupper())
        )
        if is_anc:
            if wl not in anchors:
                anchors.append(wl)
        elif wl not in content:
            content.append(wl)

    top_content = sorted(content, key=len, reverse=True)[:6]
    pool7 = (anchors + top_content)[:8]
    if len(pool7) >= 3:
        probes.append(" OR ".join(f"{a} {b} {c}" for a, b, c in combinations(pool7[:5], 3)))
    if len(pool7) >= 2:
        probes.append(" OR ".join(f"{a} {b}" for a, b in combinations(pool7[:5], 2)))
    for anc in anchors[:3]:
        partners = [c for c in pool7 if c != anc][:4]
        if partners:
            probes.append(" OR ".join(f"{anc} {p}" for p in partners))
    return list(dict.fromkeys(probes))[:6]


def build_query_probes(query: str) -> QueryProbePlan:
    """Decomposes a user query into exact terms, websearch branches & bridge subqueries."""
    q = " ".join(query.split()).strip()
    q_low = q.lower()
    exact_terms: list[str] = list(_ISSUE_KEY_RE.findall(q))
    for tok in re.findall(r"\b[A-Za-z0-9_.-]{2,}\b", q):
        low = tok.lower()
        if low in _LOW_IDF_WORDS:
            continue
        if any(ch.isdigit() for ch in tok) or tok.isupper() or (tok[0].isupper() and len(tok) > 2):
            exact_terms.append(tok)
    if not exact_terms:
        exact_terms = [
            t for t in re.findall(r"\b[A-Za-z0-9]{4,}\b", q) if t.lower() not in _LOW_IDF_WORDS
        ][:6]

    phrases = list(_QUOTED_RE.findall(q))
    phrases.extend(re.findall(r"\b(?:[A-Z][a-zA-Z0-9-]+(?:\s+[A-Z][a-zA-Z0-9-]+){1,3})\b", q))

    bridge_subqueries = [
        p.strip()
        for p in re.split(
            r"[,;?]|\b(?:where|whose|while|after|before|and how|and what|and why|across|between)\b",
            q,
            flags=re.IGNORECASE,
        )
        if len(p.strip()) >= 18
    ][:2]

    recency_intent = any(re.search(rf"\b{m}\b", q_low) for m in _RECENCY_MARKERS)
    is_multihop = bool(_MULTI_DOC_RE.search(q))
    return QueryProbePlan(
        full_query=q,
        exact_terms=tuple(dict.fromkeys(exact_terms))[:12],
        phrase_queries=tuple(dict.fromkeys(phrases))[:6],
        websearch_probes=tuple(extract_websearch_probes(q)),
        bridge_subqueries=tuple(dict.fromkeys(bridge_subqueries)),
        recency_intent=recency_intent,
        is_multihop_or_comparison=is_multihop,
    )


class AgenticDocRetriever:
    """Bounded multi-hop document retriever using PG17 FORCE RLS tools & bge-reranker-v2-m3."""

    def __init__(
        self,
        *,
        repo: Any,
        reranker: Any | None = None,
        embed_fn: Callable[[str], list[float]] | None = None,
        max_hops: int = 3,
    ) -> None:
        self.repo = getattr(repo, "_repo", repo)
        self.reranker = reranker
        self.embed_fn = embed_fn
        self.max_hops = max(1, min(int(max_hops), 3))

    def _safe_embed(self, text: str, cache: dict[str, list[float]]) -> list[float] | None:
        if text in cache:
            return cache[text]
        if self.embed_fn is None:
            return None
        try:
            vec = self.embed_fn(text)
            if vec:
                cache[text] = vec
                return vec
        except Exception as exc:
            logger.debug("AgenticDocRetriever embed fallback (%s): %s", type(exc).__name__, exc)
        return None

    def _score_candidates(
        self,
        query: str,
        chunks: Sequence[DocChunkRecord],
        cos_by_id: dict[UUID, float],
    ) -> dict[UUID, float]:
        if not chunks:
            return {}
        unique_chunks = list({c.chunk_id: c for c in chunks}.values())
        probs: dict[UUID, float] = {}
        if self.reranker is not None and hasattr(self.reranker, "rerank"):
            try:
                from context_scout.retrieval.reranker import RerankCandidate

                cands = [
                    RerankCandidate(
                        candidate_id=str(c.chunk_id),
                        title=f"{c.doc_title} | {c.section_heading}".strip(),
                        text=f"{c.contextual_header}\n{c.verbatim_content[:2800]}".strip(),
                        prior_score=max(0.0, cos_by_id.get(c.chunk_id, 0.5)),
                        authority_weight=float(getattr(c, "authority_weight", 1.0)),
                        is_stale=bool(getattr(c, "is_stale", False)),
                    )
                    for c in unique_chunks
                ]
                for rr in self.reranker.rerank(query, cands):
                    probs[UUID(rr.candidate_id)] = float(rr.rerank_score)
                return probs
            except Exception as exc:
                logger.debug("Reranker fallback (%s): %s", type(exc).__name__, exc)
                probs = {}

        q_toks = {
            t.lower()
            for t in re.findall(r"[A-Za-z0-9_.-]{3,}", query)
            if t.lower() not in _LOW_IDF_WORDS
        }
        for c in unique_chunks:
            txt = f"{c.doc_title} {c.contextual_header} {c.verbatim_content}".lower()
            overlap = sum(1 for t in q_toks if t in txt) / max(1, len(q_toks))
            probs[c.chunk_id] = min(1.0, overlap * 0.7 + 0.3 * cos_by_id.get(c.chunk_id, 0.0))
        return probs

    def _hydrate_windows(
        self,
        principal: PrincipalContext,
        domain_id: str,
        top_chunks: Sequence[DocChunkRecord],
        chunk_pool: dict[UUID, DocChunkRecord],
        *,
        max_anchor_docs: int = 8,
    ) -> None:
        if not top_chunks or not hasattr(self.repo, "fetch_doc_chunk_windows"):
            return
        chat_anchors: list[tuple[str, int]] = []
        doc_anchors: list[tuple[str, int]] = []
        seen_docs: set[str] = set()
        for c in top_chunks:
            if len(seen_docs) >= max_anchor_docs:
                break
            seen_docs.add(c.doc_id)
            if c.source_type.lower() in CHAT_OR_TRANSCRIPT_SOURCES:
                chat_anchors.append((c.doc_id, c.chunk_ordinal))
            else:
                doc_anchors.append((c.doc_id, c.chunk_ordinal))
        if chat_anchors:
            for wc in self.repo.fetch_doc_chunk_windows(
                principal, domain_id, chat_anchors, window_radius=3, max_chunks_per_doc=10
            ):
                chunk_pool[wc.chunk_id] = wc
        if doc_anchors:
            for wc in self.repo.fetch_doc_chunk_windows(
                principal, domain_id, doc_anchors, window_radius=1, max_chunks_per_doc=6
            ):
                chunk_pool[wc.chunk_id] = wc

    def retrieve(
        self,
        *,
        principal: PrincipalContext,
        domain_id: str,
        query: str,
        query_embedding: list[float] | None = None,
        top_docs: int = 10,
        max_chunks_total: int = 24,
    ) -> AgenticRetrievalResult:
        """Executes 1-round-trip HNSW+multi-branch FTS + 3-way fusion + bounded Hop 2."""
        t0 = time.perf_counter()
        plan = build_query_probes(query)
        emb_cache: dict[str, list[float]] = {}
        if query_embedding:
            emb_cache[plan.full_query] = query_embedding
        base_vec = query_embedding or self._safe_embed(plan.full_query, emb_cache)

        chunk_pool: dict[UUID, DocChunkRecord] = {}
        cos_by_id: dict[UUID, float] = {}
        f_prio_by_id: dict[UUID, int] = {}
        cross_refs_followed: list[str] = []

        if base_vec and hasattr(self.repo, "fetch_agentic_candidate_pool"):
            for rec, cos_v, f_prio in self.repo.fetch_agentic_candidate_pool(
                principal,
                domain_id,
                base_vec,
                plan.websearch_probes,
                vec_limit=220,
                per_probe_limit=45,
            ):
                chunk_pool[rec.chunk_id] = rec
                cos_by_id[rec.chunk_id] = cos_v
                f_prio_by_id[rec.chunk_id] = min(f_prio_by_id.get(rec.chunk_id, 99), f_prio)
        else:
            if base_vec and hasattr(self.repo, "search_doc_chunks_hybrid_rrf"):
                hits = self.repo.search_doc_chunks_hybrid_rrf(
                    principal,
                    domain_id,
                    plan.full_query,
                    base_vec,
                    top_k=24,
                    relax_lexical_floor_for_reranker=(self.reranker is not None),
                )
                hit_ids = [h.item_id for h in hits if isinstance(getattr(h, "item_id", None), UUID)]
                if hit_ids and hasattr(self.repo, "get_doc_chunks_by_ids"):
                    for c in self.repo.get_doc_chunks_by_ids(principal, domain_id, hit_ids):
                        chunk_pool[c.chunk_id] = c
            if (plan.exact_terms or plan.phrase_queries) and hasattr(
                self.repo, "search_doc_chunks_lexical_exact"
            ):
                for c in self.repo.search_doc_chunks_lexical_exact(
                    principal,
                    domain_id,
                    plan.exact_terms,
                    phrase_queries=plan.phrase_queries,
                    top_k=12,
                ):
                    chunk_pool[c.chunk_id] = c
                    f_prio_by_id[c.chunk_id] = 0

        q_toks = [
            t.lower()
            for t in re.findall(r"[A-Za-z0-9]{2,}", query)
            if t.lower() not in _LOW_IDF_WORDS
        ]

        def _lex_score(c: DocChunkRecord) -> float:
            tl = f"{c.doc_title} {c.section_heading}".lower()
            bl = f"{c.contextual_header} {c.verbatim_content}".lower()
            fp = f_prio_by_id.get(c.chunk_id, 99)
            branch_bonus = max(0.0, (7 - fp) * 1.5) if fp < 99 else 0.0
            return (
                sum(2.0 for t in q_toks if t in tl)
                + sum(1.0 for t in q_toks if t in bl)
                + branch_bonus
            )

        all_hop1 = list(chunk_pool.values())
        v_ord = sorted(all_hop1, key=lambda c: cos_by_id.get(c.chunk_id, 0.0), reverse=True)
        v_rk = {c.chunk_id: i + 1 for i, c in enumerate(v_ord)}
        l_vals = {c.chunk_id: _lex_score(c) for c in all_hop1}
        l_ord = sorted(
            all_hop1,
            key=lambda c: (l_vals[c.chunk_id], cos_by_id.get(c.chunk_id, 0.0)),
            reverse=True,
        )
        l_rk = {c.chunk_id: (i + 1 if l_vals[c.chunk_id] > 0 else 400) for i, c in enumerate(l_ord)}
        pre_rrf = {
            c.chunk_id: (1.3 / (20.0 + v_rk[c.chunk_id])) + (1.0 / (20.0 + l_rk[c.chunk_id]))
            for c in all_hop1
        }

        sel_chunks: list[DocChunkRecord] = []
        per_doc_cnt: dict[str, int] = {}
        for c in sorted(all_hop1, key=lambda x: pre_rrf[x.chunk_id], reverse=True):
            if len(sel_chunks) >= 105:
                break
            if per_doc_cnt.get(c.doc_id, 0) < 2:
                sel_chunks.append(c)
                per_doc_cnt[c.doc_id] = per_doc_cnt.get(c.doc_id, 0) + 1

        ce_probs = self._score_candidates(query, sel_chunks, cos_by_id)
        hops_used = 1

        top10_hop1 = sorted(sel_chunks, key=lambda c: ce_probs.get(c.chunk_id, 0.0), reverse=True)[
            :10
        ]
        refs = extract_cross_doc_references(top10_hop1)
        seen_doc_ids = {c.doc_id for c in chunk_pool.values()}
        dangling_refs = [k for k in refs.issue_keys if k not in seen_doc_ids]

        if self.max_hops >= 2 and (dangling_refs or plan.is_multihop_or_comparison):
            hops_used = 2
            new_hop2: list[DocChunkRecord] = []
            ref_terms = [*dangling_refs[:6], *refs.pr_refs[:4], *refs.thread_ids[:3]]
            if ref_terms and hasattr(self.repo, "search_doc_chunks_lexical_exact"):
                cross_refs_followed.extend(ref_terms)
                for c in self.repo.search_doc_chunks_lexical_exact(
                    principal,
                    domain_id,
                    ref_terms,
                    phrase_queries=refs.quoted_titles[:3],
                    top_k=12,
                ):
                    if c.chunk_id not in chunk_pool:
                        chunk_pool[c.chunk_id] = c
                        f_prio_by_id[c.chunk_id] = 0
                        new_hop2.append(c)

            if plan.is_multihop_or_comparison and hasattr(
                self.repo, "fetch_agentic_candidate_pool"
            ):
                for subq in plan.bridge_subqueries[:2]:
                    sub_vec = self._safe_embed(subq, emb_cache) or base_vec
                    if sub_vec:
                        for rec, cos_v, f_prio in self.repo.fetch_agentic_candidate_pool(
                            principal,
                            domain_id,
                            sub_vec,
                            extract_websearch_probes(subq),
                            vec_limit=90,
                            per_probe_limit=30,
                        ):
                            if rec.chunk_id not in chunk_pool:
                                chunk_pool[rec.chunk_id] = rec
                                cos_by_id[rec.chunk_id] = cos_v
                                f_prio_by_id[rec.chunk_id] = f_prio
                                new_hop2.append(rec)

            if new_hop2:
                hop2_sel = sorted(
                    new_hop2,
                    key=lambda c: (_lex_score(c), cos_by_id.get(c.chunk_id, 0.0)),
                    reverse=True,
                )[:36]
                ce_probs.update(self._score_candidates(query, hop2_sel, cos_by_id))
                sel_chunks.extend(hop2_sel)

        all_pool = list(chunk_pool.values())
        v_rk_all = {
            c.chunk_id: i + 1
            for i, c in enumerate(
                sorted(all_pool, key=lambda x: cos_by_id.get(x.chunk_id, 0.0), reverse=True)
            )
        }
        l_vals_all = {c.chunk_id: _lex_score(c) for c in all_pool}
        l_rk_all = {
            c.chunk_id: (i + 1 if l_vals_all[c.chunk_id] > 0 else 400)
            for i, c in enumerate(
                sorted(
                    all_pool,
                    key=lambda x: (l_vals_all[x.chunk_id], cos_by_id.get(x.chunk_id, 0.0)),
                    reverse=True,
                )
            )
        }
        ce_rk = {
            cid: i + 1
            for i, (cid, _) in enumerate(
                sorted(ce_probs.items(), key=lambda item: item[1], reverse=True)
            )
        }

        doc_fused: dict[str, float] = {}
        doc_conf: dict[str, float] = {}
        doc_top_chunk: dict[str, DocChunkRecord] = {}
        for c in sel_chunks:
            pr = ce_probs.get(c.chunk_id, 0.0)
            cos_v = cos_by_id.get(c.chunk_id, 0.0)
            f_sc = (
                2.4 / (10.0 + ce_rk.get(c.chunk_id, 200))
                + 1.0 / (25.0 + v_rk_all.get(c.chunk_id, 300))
                + 0.8 / (25.0 + l_rk_all.get(c.chunk_id, 400))
                + 0.25 * pr
            )
            if plan.recency_intent:
                eff = extract_effective_doc_date(c)
                if eff is not None:
                    f_sc += max(0.0, min(0.015, (eff.year - 2018) * 0.002))
            conf = round(max(0.0, min(1.0, 0.70 * pr + 0.30 * cos_v)), 6)
            if c.doc_id not in doc_fused or f_sc > doc_fused[c.doc_id]:
                doc_fused[c.doc_id] = f_sc
                doc_top_chunk[c.doc_id] = c
            if c.doc_id not in doc_conf or conf > doc_conf[c.doc_id]:
                doc_conf[c.doc_id] = conf

        ranked_docs = sorted(doc_fused.keys(), key=lambda d: doc_fused[d], reverse=True)[:top_docs]
        self._hydrate_windows(
            principal,
            domain_id,
            [doc_top_chunk[d] for d in ranked_docs[:8] if d in doc_top_chunk],
            chunk_pool,
            max_anchor_docs=8,
        )

        doc_chunks: dict[str, list[DocChunkRecord]] = defaultdict(list)
        for c in chunk_pool.values():
            doc_chunks[c.doc_id].append(c)

        effective_dates: dict[str, date | None] = {}
        final_chunks: list[DocChunkRecord] = []
        distinct_dates: set[date] = set()
        for did in ranked_docs:
            d_list = sorted(doc_chunks[did], key=lambda c: (c.chunk_ordinal, str(c.chunk_id)))
            eff_d = next(
                (dt for dt in (extract_effective_doc_date(x) for x in d_list) if dt is not None),
                None,
            )
            effective_dates[did] = eff_d
            if eff_d is not None:
                distinct_dates.add(eff_d)
            for c in d_list:
                if len(final_chunks) >= max_chunks_total:
                    break
                final_chunks.append(c)
            if len(final_chunks) >= max_chunks_total:
                break

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return AgenticRetrievalResult(
            chunks=final_chunks,
            ranked_doc_ids=ranked_docs,
            doc_scores={d: doc_conf.get(d, 0.0) for d in ranked_docs},
            effective_dates=effective_dates,
            hops_used=hops_used,
            latency_ms=latency_ms,
            cross_refs_followed=cross_refs_followed,
            temporal_conflict_detected=len(distinct_dates) >= 2,
        )
