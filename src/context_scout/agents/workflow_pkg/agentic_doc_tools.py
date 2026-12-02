"""Structured LLM planner/gap parsers, cross-doc reference helpers & RLS tool dispatch."""

from __future__ import annotations

import inspect
import json
import logging
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime
from typing import Any, Literal

from context_scout.db.schema import DocChunkRecord
from context_scout.schemas.contracts import PrincipalContext

logger = logging.getLogger(__name__)

# Minimal grammatical English function words only (articles, prepositions, pronouns, auxiliaries).
# Zero domain nouns, numbers, or corpus-fitted content words.
_GRAMMATICAL_FUNCTION_WORDS: frozenset[str] = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "been",
        "being",
        "but",
        "by",
        "can",
        "could",
        "did",
        "do",
        "does",
        "for",
        "from",
        "had",
        "has",
        "have",
        "how",
        "if",
        "in",
        "into",
        "is",
        "it",
        "its",
        "may",
        "might",
        "of",
        "on",
        "or",
        "our",
        "out",
        "shall",
        "should",
        "so",
        "some",
        "such",
        "than",
        "that",
        "the",
        "their",
        "them",
        "then",
        "there",
        "these",
        "they",
        "this",
        "those",
        "to",
        "up",
        "was",
        "we",
        "were",
        "what",
        "when",
        "where",
        "which",
        "who",
        "whom",
        "whose",
        "why",
        "will",
        "with",
        "would",
        "you",
        "your",
    }
)

# Strict tracker key pattern: 2-8 letters (no digits in prefix, no 1-letter prefixes like F-35)
# followed by hyphen and 2-6 digits (no single-digit model suffixes like GPT-4 or UTF-8).
_STRICT_TRACKER_KEY_RE = re.compile(r"\b([A-Z]{2,8}-\d{2,6})\b")
_NON_TICKET_DESIGNATORS: frozenset[str] = frozenset(
    {
        "COVID-19",
        "SARS-2",
        "SHA-128",
        "SHA-224",
        "SHA-256",
        "SHA-384",
        "SHA-512",
        "AES-128",
        "AES-192",
        "AES-256",
        "RSA-2048",
        "RSA-4096",
        "ISO-8601",
        "ISO-27001",
        "ISO-27002",
        "FIPS-140",
    }
)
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
_THOUGHT_BLOCK_RE = re.compile(
    r"<(?:thought|think)>.*?(?:</(?:thought|think)>|$)",
    re.DOTALL | re.IGNORECASE,
)

FollowUpToolKind = Literal["hybrid", "lexical", "doc_window"]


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
    """Multi-probe decomposition produced by LLM planner or clean syntactic fallback."""

    full_query: str
    semantic_probe: str | None = None
    exact_terms: tuple[str, ...] = ()
    phrase_queries: tuple[str, ...] = ()
    websearch_probes: tuple[str, ...] = ()
    title_query: str | None = None
    source_types: tuple[str, ...] = ()
    published_after: date | None = None
    published_before: date | None = None
    multi_doc_enumeration: bool = False


@dataclass(frozen=True)
class FollowUpSearchAction:
    """Single bounded tool call requested by the Hop 2/3 gap analyzer."""

    tool: FollowUpToolKind
    query: str
    source_types: tuple[str, ...] = ()
    published_after: date | None = None
    published_before: date | None = None
    title_query: str | None = None
    doc_id: str | None = None
    center_ordinal: int = 0


@dataclass(frozen=True)
class GapAnalysisDecision:
    """Structured output of the Hop 2/3 LLM Read-Gap-Search check."""

    sufficient: bool
    multi_doc_set_query: bool = False
    missing_info: str = ""
    follow_ups: tuple[FollowUpSearchAction, ...] = ()


def parse_date_candidate(raw: object) -> date | None:
    """Parses ISO-8601 or human-readable date strings safely into datetime.date."""
    if isinstance(raw, datetime):
        return raw.date()
    if isinstance(raw, date):
        return raw
    txt = str(raw or "").strip()
    if not txt or txt.lower() in {"none", "null"}:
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
            parsed = parse_date_candidate(val)
            if parsed is not None:
                return parsed
    head_text = f"{chunk.contextual_header}\n{chunk.verbatim_content[:400]}"
    return parse_date_candidate(head_text)


def extract_cross_doc_references(chunks: Sequence[DocChunkRecord]) -> CrossDocReferenceSet:
    """Extracts explicit tracker keys, #PRs, URLs, @handles, titles & thread IDs."""
    issues: list[str] = []
    prs: list[str] = []
    urls: list[str] = []
    handles: list[str] = []
    quoted: list[str] = []
    threads: list[str] = []

    for c in chunks:
        text = f"{c.doc_title}\n{c.contextual_header}\n{c.verbatim_content}"
        for match in _STRICT_TRACKER_KEY_RE.findall(text):
            if match.upper() not in _NON_TICKET_DESIGNATORS:
                issues.append(match)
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


def extract_grammatical_content_tokens(text: str) -> list[str]:
    """Extracts non-function tokens preserving all domain nouns, identifiers, and numbers."""
    out: list[str] = []
    for tok in re.findall(r"[A-Za-z0-9_.\-]{2,}", text):
        cleaned = tok.strip(".-_")
        if len(cleaned) < 2:
            continue
        if cleaned.lower() in _GRAMMATICAL_FUNCTION_WORDS:
            continue
        out.append(cleaned)
    return list(dict.fromkeys(out))


def build_syntactic_query_probes(query: str) -> QueryProbePlan:
    """Clean zero-hack syntactic probe builder used as baseline and offline fallback."""
    q = " ".join(query.split()).strip()
    phrases = list(_QUOTED_RE.findall(q))
    cap_phrases = re.findall(r"\b([A-Z][A-Za-z0-9]{1,}(?:\s+[A-Z][A-Za-z0-9]{1,})+)\b", q)
    for cp in cap_phrases[:3]:
        if cp not in phrases:
            phrases.append(cp)

    tokens = extract_grammatical_content_tokens(q)
    identifiers = [
        t
        for t in tokens
        if any(ch.isdigit() for ch in t)
        or "-" in t
        or "_" in t
        or (t.isupper() and len(t) >= 2)
        or (t[0].isupper() and len(t) > 2)
    ]

    probes: list[str] = [q] if q else []
    for ph in phrases[:2]:
        probes.append(f'"{ph}"')
    if tokens:
        probes.append(" ".join(tokens[:5]))
    if identifiers and len(tokens) >= 2:
        anchor_probe = " ".join(dict.fromkeys([*identifiers[:3], *tokens[:3]]))
        if anchor_probe not in probes:
            probes.append(anchor_probe)

    exact_terms = identifiers[:8] if identifiers else tokens[:6]
    return QueryProbePlan(
        full_query=q,
        semantic_probe=None,
        exact_terms=tuple(dict.fromkeys(exact_terms)),
        phrase_queries=tuple(dict.fromkeys(phrases))[:4],
        websearch_probes=tuple(dict.fromkeys(p for p in probes if p.strip()))[:5],
    )


def invoke_llm_json(
    llm_complete_fn: Callable[[str, int], str],
    prompt: str,
    max_tokens: int,
) -> dict[str, Any] | None:
    """Invokes llm_complete_fn(prompt, max_tokens) and extracts first valid JSON object."""
    try:
        sig = inspect.signature(llm_complete_fn)
        params = list(sig.parameters.values())
        if len(params) == 1 and params[0].kind not in (
            inspect.Parameter.VAR_POSITIONAL,
            inspect.Parameter.VAR_KEYWORD,
        ):
            raw = llm_complete_fn(prompt)  # type: ignore[call-arg]
        else:
            raw = llm_complete_fn(prompt, max_tokens)
    except Exception as exc:
        logger.debug("AgenticDocRetriever LLM tool call skipped (%s): %s", type(exc).__name__, exc)
        return None

    if not raw or not str(raw).strip():
        return None
    cleaned = _THOUGHT_BLOCK_RE.sub("", str(raw)).strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.IGNORECASE).strip()

    decoder = json.JSONDecoder()
    for idx, ch in enumerate(cleaned):
        if ch == "{":
            try:
                obj, _ = decoder.raw_decode(cleaned[idx:])
                if isinstance(obj, dict):
                    return obj
            except json.JSONDecodeError:
                continue
    return None


def plan_hop1_probes_with_llm(
    query: str,
    llm_complete_fn: Callable[[str, int], str] | None,
) -> QueryProbePlan:
    """Builds Hop-1 multi-probe plan via structured JSON planner (always retaining raw query #0)."""
    base = build_syntactic_query_probes(query)
    if llm_complete_fn is None or not base.full_query:
        return base

    prompt = (
        "You are a search query planner for an enterprise document index. "
        "Return ONLY valid JSON with keys:\n"
        '  "semantic_probe": string (1 concise conceptual paraphrase bridging vocabulary gaps),\n'
        '  "lexical_probes": list of 1-3 short keyword/entity search strings (2-5 terms each),\n'
        '  "title_query": string or null (expected document title keywords if implied),\n'
        '  "source_types": list of strings ONLY if user explicitly restricts the source '
        "(e.g. slack, jira, confluence, github, gmail, linear, google_drive, hubspot, fireflies), "
        "otherwise [],\n"
        '  "published_after": "YYYY-MM-DD" or null (ONLY if explicitly stated in user query),\n'
        '  "published_before": "YYYY-MM-DD" or null (ONLY if explicitly stated in user query),\n'
        '  "multi_doc_enumeration": boolean (true if query asks for all/every item across docs, '
        "a multi-entity comparison, or cross-project aggregation).\n"
        "Do NOT answer the question.\n"
        f"User query: {base.full_query}"
    )
    data = invoke_llm_json(llm_complete_fn, prompt, 256)
    if not isinstance(data, Mapping):
        return base

    sem_raw = str(data.get("semantic_probe") or "").strip()
    semantic_probe = sem_raw if (sem_raw and sem_raw.lower() != base.full_query.lower()) else None

    raw_lex = data.get("lexical_probes")
    lex_list: list[str] = []
    if isinstance(raw_lex, Sequence) and not isinstance(raw_lex, (str, bytes)):
        for item in raw_lex[:4]:
            s = " ".join(str(item or "").split()).strip()
            if s:
                lex_list.append(s)

    title_raw = str(data.get("title_query") or "").strip()
    title_q = title_raw if title_raw and title_raw.lower() not in {"null", "none"} else None

    src_raw = data.get("source_types")
    src_types: list[str] = []
    if isinstance(src_raw, Sequence) and not isinstance(src_raw, (str, bytes)):
        for s in src_raw[:4]:
            st = str(s or "").strip().lower()
            if st and st not in {"null", "none", "all", "any"}:
                src_types.append(st)

    pub_after = parse_date_candidate(data.get("published_after"))
    pub_before = parse_date_candidate(data.get("published_before"))
    multi_enum = bool(data.get("multi_doc_enumeration", False))

    # Probe #0 is ALWAYS the raw user query, followed by LLM lexical probes & syntactic anchors.
    merged_probes = list(dict.fromkeys([base.full_query, *lex_list, *base.websearch_probes]))[:6]
    merged_exact = list(dict.fromkeys([*lex_list, *base.exact_terms]))[:10]

    return QueryProbePlan(
        full_query=base.full_query,
        semantic_probe=semantic_probe,
        exact_terms=tuple(merged_exact),
        phrase_queries=base.phrase_queries,
        websearch_probes=tuple(merged_probes),
        title_query=title_q,
        source_types=tuple(dict.fromkeys(src_types)),
        published_after=pub_after,
        published_before=pub_before,
        multi_doc_enumeration=multi_enum,
    )


def analyze_gaps_with_llm(
    *,
    query: str,
    top_docs_summary: Sequence[str],
    prior_queries: Sequence[str],
    hop_index: int,
    llm_complete_fn: Callable[[str, int], str],
) -> GapAnalysisDecision:
    """Runs fast structured JSON Sufficiency/Gap Check over current retrieved snippets."""
    evidence_block = "\n".join(top_docs_summary[:10]) if top_docs_summary else "(no hits)"
    tried_str = "; ".join(prior_queries[:6])
    prompt = (
        "You are evaluating retrieved document snippets for an enterprise search agent "
        f"(completed hop {hop_index}). Return ONLY valid JSON:\n"
        '  "sufficient": boolean (true if the snippets directly and completely answer the query; '
        "false if a bridge entity/ticket/PR mentioned in the snippets must be looked up, "
        "a second side of a comparison/timeline is missing, or the query asks to list/count "
        "items across ALL matching documents),\n"
        '  "multi_doc_set_query": boolean (true if query requires gathering multiple distinct '
        "documents/postmortems/projects/customers/articles),\n"
        '  "missing_info": short string,\n'
        '  "follow_ups": list of 0-3 objects {"tool": "hybrid"|"lexical"|"doc_window", '
        '"query": "specific missing entity/topic keywords", '
        '"source_types": [], "title_query": null, "doc_id": null}.\n'
        "Do NOT repeat already-tried queries.\n"
        f"Already tried: {tried_str}\n"
        f"User query: {query}\n"
        f"Retrieved top documents:\n{evidence_block}"
    )
    data = invoke_llm_json(llm_complete_fn, prompt, 220)
    if not isinstance(data, Mapping):
        return GapAnalysisDecision(sufficient=True)

    sufficient = bool(data.get("sufficient", True))
    multi_set = bool(data.get("multi_doc_set_query", False))
    missing_info = str(data.get("missing_info") or "").strip()

    tried_norm = {" ".join(p.lower().split()) for p in prior_queries}
    actions: list[FollowUpSearchAction] = []
    raw_fups = data.get("follow_ups")
    if isinstance(raw_fups, Sequence) and not isinstance(raw_fups, (str, bytes)):
        for item in raw_fups[:3]:
            if not isinstance(item, Mapping):
                continue
            raw_tool = str(item.get("tool") or "hybrid").strip().lower()
            tool: FollowUpToolKind = (
                "lexical"
                if raw_tool == "lexical"
                else ("doc_window" if raw_tool == "doc_window" else "hybrid")
            )
            q_str = " ".join(str(item.get("query") or "").split()).strip()
            doc_id_raw = str(item.get("doc_id") or "").strip()
            doc_id = doc_id_raw if doc_id_raw and doc_id_raw.lower() != "null" else None
            if tool != "doc_window" and (not q_str or q_str.lower() in tried_norm):
                continue
            if tool == "doc_window" and not doc_id:
                continue

            src_raw = item.get("source_types")
            srcs: list[str] = []
            if isinstance(src_raw, Sequence) and not isinstance(src_raw, (str, bytes)):
                for s in src_raw[:4]:
                    st = str(s or "").strip().lower()
                    if st and st not in {"null", "none", "all", "any"}:
                        srcs.append(st)

            t_raw = str(item.get("title_query") or "").strip()
            t_query = t_raw if t_raw and t_raw.lower() not in {"null", "none"} else None
            p_after = parse_date_candidate(item.get("published_after"))
            p_before = parse_date_candidate(item.get("published_before"))
            ord_raw = item.get("center_ordinal", 0)
            c_ord = int(ord_raw) if isinstance(ord_raw, (int, float)) else 0

            actions.append(
                FollowUpSearchAction(
                    tool=tool,
                    query=q_str,
                    source_types=tuple(dict.fromkeys(srcs)),
                    published_after=p_after,
                    published_before=p_before,
                    title_query=t_query,
                    doc_id=doc_id,
                    center_ordinal=max(0, c_ord),
                )
            )
            if q_str:
                tried_norm.add(q_str.lower())

    if sufficient and not actions:
        return GapAnalysisDecision(sufficient=True, multi_doc_set_query=multi_set)
    if not actions:
        return GapAnalysisDecision(
            sufficient=True, multi_doc_set_query=multi_set, missing_info=missing_info
        )
    return GapAnalysisDecision(
        sufficient=False,
        multi_doc_set_query=multi_set,
        missing_info=missing_info,
        follow_ups=tuple(actions),
    )


def call_repo_candidate_pool(
    repo: Any,
    principal: PrincipalContext,
    domain_id: str,
    query_embedding: list[float],
    websearch_probes: Sequence[str],
    *,
    vec_limit: int = 300,
    per_probe_limit: int = 50,
    source_types: Sequence[str] | None = None,
    published_after: date | None = None,
    published_before: date | None = None,
    title_query: str | None = None,
) -> list[tuple[DocChunkRecord, float, int]]:
    """Calls repo.fetch_agentic_candidate_pool safely across PG17 and InMemory adapters."""
    fn = repo.fetch_agentic_candidate_pool
    sig = inspect.signature(fn)
    kwargs: dict[str, Any] = {
        "vec_limit": vec_limit,
        "per_probe_limit": per_probe_limit,
    }
    has_ext = "source_types" in sig.parameters
    if has_ext:
        if source_types:
            kwargs["source_types"] = list(source_types)
        if published_after is not None:
            kwargs["published_after"] = published_after
        if published_before is not None:
            kwargs["published_before"] = published_before
        if title_query:
            kwargs["title_query"] = title_query

    rows: list[tuple[DocChunkRecord, float, int]] = list(
        fn(principal, domain_id, query_embedding, list(websearch_probes), **kwargs)
    )
    is_in_mem = type(repo).__name__ == "InMemoryRLSRepository"
    out: list[tuple[DocChunkRecord, float, int]] = []
    src_set = {s.strip().lower() for s in (source_types or ()) if s.strip()}
    t_toks = [t.lower() for t in extract_grammatical_content_tokens(title_query or "")]

    for rec, cos_v, f_val in rows:
        if not has_ext:
            if src_set and rec.source_type.lower() not in src_set:
                continue
            if (
                published_after is not None
                and rec.published_date is not None
                and rec.published_date < published_after
            ):
                continue
            if (
                published_before is not None
                and rec.published_date is not None
                and rec.published_date > published_before
            ):
                continue
            if t_toks:
                t_hay = f"{rec.doc_title} {rec.section_heading}".lower()
                if not all(tok in t_hay for tok in t_toks):
                    continue
        norm_f_rank = (
            -1
            if (f_val < 0 or (is_in_mem and f_val >= 99))
            else max(1, int(f_val) + (1 if is_in_mem else 0))
        )
        out.append((rec, float(cos_v), norm_f_rank))
    return out


def call_repo_lexical_exact(
    repo: Any,
    principal: PrincipalContext,
    domain_id: str,
    exact_terms: Sequence[str],
    *,
    phrase_queries: Sequence[str] = (),
    source_types: Sequence[str] | None = None,
    published_after: date | None = None,
    published_before: date | None = None,
    title_query: str | None = None,
    top_k: int = 20,
) -> list[DocChunkRecord]:
    """Calls repo.search_doc_chunks_lexical_exact safely across PG17 and InMemory adapters."""
    fn = repo.search_doc_chunks_lexical_exact
    sig = inspect.signature(fn)
    kwargs: dict[str, Any] = {
        "phrase_queries": list(phrase_queries),
        "top_k": top_k,
    }
    if source_types:
        kwargs["source_types"] = list(source_types)
    if "published_after" in sig.parameters:
        if published_after is not None:
            kwargs["published_after"] = published_after
        if published_before is not None:
            kwargs["published_before"] = published_before
    else:
        if published_after is not None:
            kwargs["date_from"] = published_after
        if published_before is not None:
            kwargs["date_to"] = published_before

    supports_title = "title_query" in sig.parameters
    if supports_title and title_query:
        kwargs["title_query"] = title_query

    terms = list(exact_terms)
    if not terms and title_query:
        terms = extract_grammatical_content_tokens(title_query) or [title_query]

    chunks: list[DocChunkRecord] = list(fn(principal, domain_id, terms, **kwargs))
    if title_query and not supports_title:
        t_toks = [t.lower() for t in extract_grammatical_content_tokens(title_query)]
        if t_toks:
            chunks = [
                c
                for c in chunks
                if any(t in f"{c.doc_title} {c.section_heading}".lower() for t in t_toks)
            ]
    return chunks
