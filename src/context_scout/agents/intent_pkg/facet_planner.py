"""Facet planning, query intent dataclasses, and regex signal tables."""

from __future__ import annotations

import logging
import math
import re
from enum import StrEnum
from typing import TYPE_CHECKING, Any, Literal

from pydantic import BaseModel, ConfigDict

if TYPE_CHECKING:
    pass

logger = logging.getLogger(__name__)


SourceFilter = Literal["all", "code", "wiki", "jira"]


class QueryIntentMode(StrEnum):
    """Execution routing mode derived from query cues and source filters."""

    PURE_CODE = "pure_code"
    HYBRID_CODE_AND_DOCS = "hybrid_code_and_docs"
    PURE_DOCUMENTATION = "pure_documentation"


class QueryIntentDecision(BaseModel):
    """Structured routing decision emitted by QueryIntentClassifier."""

    model_config = ConfigDict(frozen=True)

    mode: QueryIntentMode
    source_filter: SourceFilter = "all"
    needs_code: bool
    needs_docs: bool
    reason: str


_CODE_FILE_EXTENSIONS: frozenset[str] = frozenset(
    {
        "py",
        "ts",
        "tsx",
        "js",
        "jsx",
        "cs",
        "tf",
        "sql",
        "go",
        "rs",
        "java",
        "kt",
        "rb",
        "yaml",
        "yml",
        "toml",
        "sh",
    }
)
_CODE_PATH_ROOTS: tuple[str, ...] = (
    "src/",
    "app/",
    "tests/",
    "test/",
    "web-ui/",
    "pkg/",
    "internal/",
    "cmd/",
    "lib/",
)
_PATH_TOKEN_RE = re.compile(r"[A-Za-z0-9_./-]+")


def _has_code_file_or_path(text: str) -> bool:
    """Linear-time O(N) check for source file extensions or standard repository path prefixes."""
    for raw_tok in _PATH_TOKEN_RE.findall(text[:8192]):
        tok = raw_tok.strip(".").rstrip("/")
        if not tok:
            continue
        if "." in tok:
            stem, ext = tok.rsplit(".", 1)
            if stem and ext.lower() in _CODE_FILE_EXTENSIONS:
                return True
        low_tok = tok.lower()
        for root in _CODE_PATH_ROOTS:
            if low_tok.startswith(root) and len(low_tok) > len(root):
                return True
            nested = "/" + root
            idx = low_tok.find(nested)
            if idx != -1 and len(low_tok) > idx + len(nested):
                return True
    return False


_CODE_BACKTICK_RE = re.compile(r"`[^`\n]{2,120}`")
_CODE_SNAKE_CASE_RE = re.compile(r"\b[A-Za-z][A-Za-z0-9]*(?:_[A-Za-z0-9]+)+\b")
_CODE_CAMEL_CASE_RE = re.compile(r"\b(?:[a-z]+[A-Z][A-Za-z0-9_]*|[A-Z][a-z]+[A-Z][A-Za-z0-9_]*)\b")
_CODE_QUALIFIED_RE = re.compile(
    r"\b[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*|::[A-Za-z_][A-Za-z0-9_]*)\b"
)
_CODE_ENDPOINT_RE = re.compile(
    r"(?:\b(?:GET|POST|PUT|PATCH|DELETE|HEAD|OPTIONS)\s+/[A-Za-z0-9_./{}-]*|"
    r"(?<!\w)/api/v\d+/[A-Za-z0-9_./{}-]*)"
)
_CODE_TRACE_RE = re.compile(
    r"(?:Traceback \(most recent call last\)|File \"[^\"]+\", line \d+|\b\w+(?:Error|Exception):)"
)
_CODE_KEYWORD_RE = re.compile(
    r"\b(?:"
    r"ast|caller|callers|callee|callees|refactor|refactoring|function|functions|"
    r"method|methods|class|classes|module|modules|symbol|symbols|endpoint|endpoints|"
    r"route|routes|handler|handlers|schema|schemas|migration|migrations|"
    r"stack\s+trace|stacktrace|codebase|repository|repo|source\s+code|"
    r"implement|implementation|implementing|patch|pytest|unit\s+test|unit\s+tests|"
    r"bindings|bounce[-_\s]?back|bugfix|bug\s+fix"
    r")\b",
    re.IGNORECASE,
)

_DOC_TICKET_OR_SPEC_ID_RE = re.compile(r"\b(?:[A-Z]{2,10}-\d+|ADR-\d+|RFC-\d+)\b")
_DOC_KEYWORD_RE = re.compile(
    r"\b(?:"
    r"sla|slo|onboarding|runbook|runbooks|playbook|playbooks|policy|policies|"
    r"escalation|escalate|incident|incidents|postmortem|post-mortem|"
    r"architecture|architectural|guideline|guidelines|compliance|audit|"
    r"governance|documentation|docs|confluence|jira|wiki|adr|rfc|"
    r"research|paper|papers|specification|spec|formula|formulas|equation|equations|"
    r"handbook|on-call|oncall|sop|"
    r"approval|changelog|decision\s+record|who\s+owns"
    r")\b",
    re.IGNORECASE,
)
_CONFLUENCE_SPACE_RE = re.compile(r"/spaces/([A-Za-z0-9_~-]+)")

_CARDINALITY_LEADING_RE = re.compile(
    r"\b(?:top|first|list|give\s+me|name|what\s+are(?:\s+the)?)\s+(\d{1,2})\b",
    re.IGNORECASE,
)
_CARDINALITY_NOUN_RE = re.compile(
    r"\b(\d{1,2})\s+(?:failure\s+modes?|risks?|models?|reasons?|ways?|strategies|"
    r"caveats?|properties|steps?|examples?|methods?|classes|files|issues?|findings?|"
    r"causes?|patterns?|techniques?|components?)\b",
    re.IGNORECASE,
)
_ACRONYM_STAND_FOR_RE = re.compile(
    r"\bwhat\s+does\s+([A-Z]{2,8})\s+stands?\s+for\b",
)
_ACRONYM_PROPERTIES_RE = re.compile(
    r"\b(?:explain|describe|what\s+are)\s+(?:the\s+)?([A-Z]{2,8})\s+"
    r"(?:properties|principles|guarantees|acronym)\b",
    re.IGNORECASE,
)
_STANDALONE_ACRONYM_RE = re.compile(r"\b([A-Z][A-Z0-9]{1,7})\b")
_NON_DOMAIN_ACRONYMS: frozenset[str] = frozenset(
    {
        "IN",
        "DE",
        "US",
        "UK",
        "EU",
        "OR",
        "AND",
        "THE",
        "FOR",
        "NOT",
        "TOP",
        "HOW",
        "WHY",
        "WHO",
        "WHAT",
        "WHEN",
        "ALL",
        "ANY",
        "VS",
        "IS",
        "IT",
        "TO",
        "OF",
        "ON",
        "AT",
        "BY",
        "AS",
        # SQL DDL/DML and standard protocol keywords are never domain acronyms to define.
        "CREATE",
        "INDEX",
        "CONCURRENTLY",
        "SELECT",
        "INSERT",
        "UPDATE",
        "DELETE",
        "ALTER",
        "DROP",
        "TABLE",
        "FORCE",
        "ENABLE",
        "ROW",
        "LEVEL",
        "SECURITY",
        "SET",
        "LOCAL",
        "WHERE",
        "FROM",
        "JOIN",
        "MERGE",
        "VACUUM",
        "RETAIN",
        "HOURS",
        "BEGIN",
        "COMMIT",
        "ROLLBACK",
        "SKIP",
        "LOCKED",
        "NULL",
        "CHECK",
        "VALID",
        "KEY",
        "PRIMARY",
        "FOREIGN",
        "UNIQUE",
    }
)
_DEFINITIONAL_LEAD_RE = re.compile(
    r"^(?:what\s+(?:is|are)\s+(?:an?\s+|the\s+)?|what\s+does\s+|explain\s+(?:the\s+)?|"
    r"describe\s+(?:the\s+)?|define\s+(?:the\s+)?|how\s+does\s+|how\s+do\s+|tell\s+me\s+about\s+)",
    re.IGNORECASE,
)
_DEFINITIONAL_TAIL_SUFFIXES: tuple[str, ...] = (
    " stands for",
    " stand for",
    " in databases",
    " in database",
    " in detail",
    " works",
    " work",
    " means",
    " mean",
)


def _strip_definitional_tail(text: str) -> str:
    """Linear-time O(N) suffix stripper avoiding polynomial regex backtracking on whitespace."""
    trimmed = text.rstrip()
    low = trimmed.lower()
    for suffix in _DEFINITIONAL_TAIL_SUFFIXES:
        if low.endswith(suffix):
            head = trimmed[: len(trimmed) - len(suffix)].rstrip()
            if head:
                return head
    return trimmed


_FACET_STOPWORDS: frozenset[str] = frozenset(
    {
        "the",
        "and",
        "for",
        "with",
        "from",
        "that",
        "this",
        "what",
        "when",
        "where",
        "which",
        "who",
        "why",
        "how",
        "does",
        "did",
        "are",
        "was",
        "were",
        "can",
        "you",
        "your",
        "our",
        "they",
        "their",
        "its",
        "into",
        "onto",
        "over",
        "under",
        "between",
        "during",
        "using",
        "running",
        "without",
        "taking",
        "long",
        "short",
        "enforce",
        "enforces",
        "configure",
        "configures",
        "handle",
        "handles",
        "handling",
        "make",
        "makes",
        "compare",
        "contrast",
        "versus",
        "against",
        "explain",
        "describe",
        "implement",
        "create",
        "build",
        "write",
        "show",
        "find",
        "locate",
        "list",
        "give",
        "top",
        "each",
        "all",
        "both",
        "also",
        "only",
        "about",
        "have",
        "has",
        "had",
        "not",
        "but",
        "stand",
        "stands",
        "mean",
        "mitigate",
        "prevent",
        "core",
        "open",
        "tracks",
        "inspect",
        "including",
        "codebase",
        "implementation",
        "contracts",
        "unit",
        "empirical",
        "findings",
        "failure",
        "modes",
        "classes",
        "research",
        "issues",
    }
)


class FacetSpec(BaseModel):
    """Single decomposed query sub-facet for stratified retrieval and grounding checks."""

    model_config = ConfigDict(frozen=True)

    facet_id: str
    facet_query: str
    key_terms: list[str]
    expected_source_kind: Literal["code", "docs", "issue", "any"] = "any"
    is_acronym_component: bool = False


class QueryPlan(BaseModel):
    """Structured query decomposition plan (intent, core subject, cardinality, and facets)."""

    model_config = ConfigDict(frozen=True)

    original_query: str
    query_type: Literal[
        "concept_definition",
        "architecture_comparison",
        "code_implementation",
        "incident_runbook",
        "multi_hop_research_to_code",
        "general",
    ] = "general"
    core_subject: str = ""
    expanded_queries: list[str] = []
    requested_cardinality: int | None = None
    is_acronym_query: bool = False
    acronym: str | None = None
    facets: list[FacetSpec]


def _extract_facet_key_terms(text: str) -> list[str]:
    """Extracts distinctive lowercase search tokens from positive clauses of a facet query."""

    def _scan(snippet: str) -> list[str]:
        raw = re.findall(r"[A-Za-z0-9_]{2,}", snippet)
        found: list[str] = []
        for tok in raw:
            low = tok.lower()
            if low in _FACET_STOPWORDS:
                continue
            if len(low) < 3 and not tok.isupper():
                continue
            if low not in found:
                found.append(low)
        return found

    stripped_neg = re.sub(
        r"\b(?:without|instead\s+of|rather\s+than)\b[^,.;?!]*",
        "",
        text,
        flags=re.IGNORECASE,
    ).strip()
    if stripped_neg:
        positive_terms = _scan(stripped_neg)
        if len(positive_terms) >= 2:
            return positive_terms
    return _scan(text)


def _classify_facet_source_kind(text: str) -> Literal["code", "docs", "issue", "any"]:
    """Infers the expected source modality for a decomposed facet."""
    low = text.lower()
    if any(
        w in low
        for w in (
            "which issue",
            "what issue",
            "which ticket",
            "what ticket",
            "jira",
            "tracks it",
            "issue tracks",
            "tracked by",
            "known issue",
            "github issue",
        )
    ) or re.search(r"\b[A-Z]{2,10}-\d+\b", text):
        return "issue"
    if (
        _has_code_file_or_path(text)
        or _CODE_BACKTICK_RE.search(text)
        or _CODE_SNAKE_CASE_RE.search(text)
        or any(
            w in low
            for w in (
                "codebase",
                "implementation",
                "class",
                "classes",
                "method",
                "function",
                "module",
                "symbol",
                "caller",
                "unit test",
            )
        )
    ):
        return "code"
    if any(
        w in low
        for w in (
            "research",
            "paper",
            "documentation",
            "docs",
            "confluence",
            "wiki",
            "adr",
            "rfc",
            "specification",
        )
    ):
        return "docs"
    return "any"


def _split_ci_phrase(text: str, sep_lower: str) -> list[str]:
    """Splits single-space-normalized text on a case-insensitive literal phrase in O(N) time."""
    low = text.lower()
    out: list[str] = []
    pos = 0
    step = len(sep_lower)
    while True:
        idx = low.find(sep_lower, pos)
        if idx == -1:
            out.append(text[pos:])
            break
        out.append(text[pos:idx])
        pos = idx + step
    return out


def _starts_with_keyword(text_lower: str, pos: int, keywords: tuple[str, ...]) -> bool:
    for kw in keywords:
        end = pos + len(kw)
        if text_lower.startswith(kw, pos) and (
            end == len(text_lower) or not text_lower[end].isalnum()
        ):
            return True
    return False


def _split_ci_before_keywords(
    text: str, sep_lower: str, keywords: tuple[str, ...]
) -> list[str] | None:
    """Splits on sep_lower only when immediately followed by one of keywords (keeping keyword)."""
    low = text.lower()
    cut_points: list[tuple[int, int]] = []
    search_from = 0
    sep_len = len(sep_lower)
    while True:
        idx = low.find(sep_lower, search_from)
        if idx == -1:
            break
        after = idx + sep_len
        if _starts_with_keyword(low, after, keywords):
            cut_points.append((idx, after))
            search_from = after
        else:
            search_from = idx + 1
    if not cut_points:
        return None
    parts: list[str] = []
    prev = 0
    for start, end in cut_points:
        parts.append(text[prev:start])
        prev = end
    parts.append(text[prev:])
    return parts


def _strip_trailing_closure_clause(text: str) -> str:
    low = text.lower()
    marker = "including "
    search_from = 0
    suffix_prefixes = (
        "callers",
        "all callers",
        "imported types",
        "all imported types",
        "unit tests",
        "all unit tests",
        "tests",
        "all tests",
    )
    while True:
        idx = low.find(marker, search_from)
        if idx == -1:
            return text
        if idx == 0 or not low[idx - 1].isalnum():
            rest = low[idx + len(marker) :]
            if _starts_with_keyword(rest, 0, suffix_prefixes):
                return text[:idx].rstrip(", ").strip()
        search_from = idx + 1


def _strip_top_n_on_preamble(text: str) -> tuple[str, bool]:
    """Linearly strips leading 'What are [the] top N <words> on ' preamble if present."""
    low = text.lower()
    prefix_len = 0
    if low.startswith("what are the top "):
        prefix_len = len("what are the top ")
    elif low.startswith("what are top "):
        prefix_len = len("what are top ")
    elif low.startswith("top "):
        prefix_len = len("top ")
    if prefix_len == 0:
        return text, False
    rest_after_top = low[prefix_len:]
    space_idx = rest_after_top.find(" ")
    if space_idx <= 0 or not rest_after_top[:space_idx].isdigit():
        return text, False
    after_num = prefix_len + space_idx + 1
    on_idx = low.find(" on ", after_num)
    if on_idx == -1 or on_idx <= after_num:
        return text, False
    middle = low[after_num:on_idx]
    if all(ch.isalnum() or ch in (" ", "_") for ch in middle):
        tail = text[on_idx + 4 :].strip()
        if tail:
            return tail, True
    return text, False


def _split_question_clauses(text: str) -> list[str]:
    """Linearly splits on ';' or ', [and ]<which|what|where|how|why>\\b'."""
    q_words = ("which", "what", "where", "how", "why")
    semi_parts = text.split(";")
    clauses: list[str] = []
    for chunk in semi_parts:
        s = chunk.strip()
        if not s:
            continue
        low = s.lower()
        prev = 0
        pos = 0
        while True:
            comma_idx = low.find(",", pos)
            if comma_idx == -1:
                break
            after_comma = comma_idx + 1
            while after_comma < len(low) and low[after_comma] == " ":
                after_comma += 1
            kw_pos = after_comma
            if low.startswith("and ", after_comma):
                kw_pos = after_comma + 4
            if _starts_with_keyword(low, kw_pos, q_words):
                clauses.append(s[prev:comma_idx])
                prev = kw_pos
                pos = kw_pos
            else:
                pos = comma_idx + 1
        clauses.append(s[prev:])
    return clauses


def _infer_query_type_and_subject(
    prompt: str,
) -> tuple[
    Literal[
        "concept_definition",
        "architecture_comparison",
        "code_implementation",
        "incident_runbook",
        "multi_hop_research_to_code",
        "general",
    ],
    str,
]:
    """Domain-agnostic syntactic classification of query type and core subject."""
    cleaned = " ".join(prompt.strip().split()).rstrip("?!. ")
    low = cleaned.lower()

    has_code_markers = bool(
        _CODE_CAMEL_CASE_RE.search(cleaned)
        or _CODE_SNAKE_CASE_RE.search(cleaned)
        or any(
            k in low
            for k in (
                "codebase",
                "class ",
                "function",
                "method",
                "callers",
                "ast ",
                "file path",
                "line ",
                "module",
                "signature",
            )
        )
    )
    has_research_markers = any(
        k in low for k in ("paper", "research", "formula", "equation", "empirical", "theory")
    )
    has_issue_markers = any(
        k in low
        for k in (
            "bug",
            "issue",
            "incident",
            "post-mortem",
            "postmortem",
            "reconnect",
            "duplicate",
            "crash",
            "outage",
            "root cause",
        )
    )

    if has_research_markers and (has_code_markers or has_issue_markers):
        query_type: Literal[
            "concept_definition",
            "architecture_comparison",
            "code_implementation",
            "incident_runbook",
            "multi_hop_research_to_code",
            "general",
        ] = "multi_hop_research_to_code"
    elif any(k in low for k in ("compare ", "contrast ", " versus ", " vs ", "difference between")):
        query_type = "architecture_comparison"
    elif has_issue_markers:
        query_type = "incident_runbook"
    elif has_code_markers:
        query_type = "code_implementation"
    elif _DEFINITIONAL_LEAD_RE.match(cleaned) or " stand for" in low:
        query_type = "concept_definition"
    else:
        query_type = "general"

    subject = _DEFINITIONAL_LEAD_RE.sub("", cleaned).strip()
    subject = _strip_definitional_tail(subject)
    subject = _strip_trailing_closure_clause(subject).strip(" ,.;:")
    if not subject:
        subject = cleaned
    return query_type, subject


def decompose_query_facets(prompt: str) -> QueryPlan:
    """Decomposes a prompt into query type, core subject, expanded queries, and sub-facets."""
    cleaned = " ".join(prompt[:4096].strip().split())
    stripped = cleaned.rstrip("?!. ")

    requested_cardinality: int | None = None
    for pat in (_CARDINALITY_LEADING_RE, _CARDINALITY_NOUN_RE):
        m = pat.search(stripped)
        if m:
            val = int(m.group(1))
            if 1 <= val <= 20:
                requested_cardinality = val
                break

    query_type, core_subject = _infer_query_type_and_subject(stripped)

    acronym: str | None = None
    is_acronym_query = False
    acr_m = _ACRONYM_STAND_FOR_RE.search(stripped) or _ACRONYM_PROPERTIES_RE.search(stripped)
    if acr_m:
        is_acronym_query = True
        acronym = acr_m.group(1).upper()
    elif query_type == "concept_definition":
        for cand in _STANDALONE_ACRONYM_RE.findall(stripped):
            if cand not in _NON_DOMAIN_ACRONYMS:
                is_acronym_query = True
                acronym = cand
                break

    # Strip trailing AST closure / meta-clauses so they don't become bogus lexical facets
    working = stripped
    if working.lower().startswith("compare "):
        working = working[len("compare ") :].strip()
    elif working.lower().startswith("contrast "):
        working = working[len("contrast ") :].strip()
    elif query_type == "concept_definition":
        working = _DEFINITIONAL_LEAD_RE.sub("", working).strip()
        working = _strip_definitional_tail(working) or working
    working = _strip_trailing_closure_clause(working)
    working, has_top_preamble = _strip_top_n_on_preamble(working)

    # First split on explicit question/issue clauses (", and which ...", ", and how ...")
    clause_parts = _split_question_clauses(working)

    raw_facets: list[str] = []
    conj_keywords = ("open", "how", "what", "which", "where")
    for part in clause_parts:
        sub = part.strip().strip(",")
        if not sub:
            continue
        # Split "X against Y and Z" or comma-separated lists ("A, B, and C")
        against_parts = _split_ci_phrase(sub, " against ") if " against " in sub.lower() else [sub]

        for ap in against_parts:
            ap_clean = ap.strip().strip(",")
            if not ap_clean:
                continue
            comma_count = ap_clean.count(",")
            has_oxford = ", and " in ap_clean.lower()
            if has_oxford or comma_count >= 2:
                for ox_part in _split_ci_phrase(ap_clean, ", and "):
                    for item in ox_part.split(","):
                        if item.strip():
                            raw_facets.append(item.strip())
            else:
                kw_split = _split_ci_before_keywords(ap_clean, " and ", conj_keywords)
                if kw_split is not None:
                    raw_facets.extend(it.strip() for it in kw_split if it.strip())
                elif has_top_preamble and " and " in ap_clean.lower():
                    items = _split_ci_phrase(ap_clean, " and ")
                    raw_facets.extend(it.strip() for it in items if it.strip())
                else:
                    raw_facets.append(ap_clean)

    # Filter out trivial fragments, trailing meta-clauses, and generic modifiers
    facets: list[FacetSpec] = []
    skip_exact = {
        "their core classes",
        "including",
        "all callers",
        "imported types",
        "unit tests",
    }
    for rf in raw_facets:
        fq = rf[4:].strip() if rf.lower().startswith("and ") else rf.strip()
        if len(fq) < 2:
            continue
        if fq.lower() in skip_exact:
            continue
        terms = _extract_facet_key_terms(fq)
        if not terms:
            if facets:
                continue
            terms = [w.lower() for w in re.findall(r"[A-Za-z0-9_]+", fq) if len(w) >= 2]
        facets.append(
            FacetSpec(
                facet_id=f"facet_{len(facets) + 1}",
                facet_query=fq,
                key_terms=terms,
                expected_source_kind=_classify_facet_source_kind(fq),
            )
        )

    if not facets:
        terms = _extract_facet_key_terms(stripped)
        facets = [
            FacetSpec(
                facet_id="facet_1",
                facet_query=core_subject or stripped or prompt.strip(),
                key_terms=terms,
                expected_source_kind=_classify_facet_source_kind(stripped),
            )
        ]

    expanded_queries: list[str] = []
    for candidate in (
        core_subject,
        f"{acronym} definition properties" if acronym else "",
        f"{core_subject} architecture overview"
        if query_type == "concept_definition" and core_subject and len(core_subject.split()) <= 5
        else "",
    ):
        c_clean = candidate.strip()
        if c_clean and c_clean.lower() != stripped.lower() and c_clean not in expanded_queries:
            expanded_queries.append(c_clean)

    return QueryPlan(
        original_query=prompt,
        query_type=query_type,
        core_subject=core_subject,
        expanded_queries=expanded_queries[:3],
        requested_cardinality=requested_cardinality,
        is_acronym_query=is_acronym_query,
        acronym=acronym,
        facets=facets,
    )


_COMPARISON_CUE_RE = re.compile(
    r"\b(?:vs\.?|versus|compare|comparison|difference|differences|contrast)\b",
    re.IGNORECASE,
)


def anchor_llm_query_plan(
    prompt: str,
    llm_plan: QueryPlan,
    base_plan: QueryPlan,
) -> QueryPlan:
    """Anchors an LLM-produced QueryPlan strictly to clauses/terms present in prompt.

    Prevents live LLM query planners from inventing unasked comparisons or extra facets
    (e.g. 'standard vs enterprise-tier') while preserving extra terms in expanded_queries.
    """
    merged_expansions: list[str] = list(
        dict.fromkeys([*base_plan.expanded_queries, *llm_plan.expanded_queries])
    )
    prompt_has_comparison = bool(_COMPARISON_CUE_RE.search(prompt))

    if base_plan.is_acronym_query:
        return QueryPlan(
            original_query=base_plan.original_query,
            query_type=llm_plan.query_type or base_plan.query_type,
            core_subject=base_plan.core_subject,
            expanded_queries=merged_expansions[:5],
            requested_cardinality=base_plan.requested_cardinality,
            is_acronym_query=True,
            acronym=base_plan.acronym,
            facets=list(base_plan.facets),
        )

    prompt_tokens: set[str] = {
        tok.lower()
        for tok in re.findall(r"[A-Za-z0-9_]{2,}", prompt)
        if tok.lower() not in _FACET_STOPWORDS
    }
    for f in base_plan.facets:
        prompt_tokens.update(t.lower() for t in f.key_terms if t)

    def _term_anchored(term: str) -> bool:
        t = term.lower()
        if t in prompt_tokens:
            return True
        if len(t) >= 5:
            return any(
                len(pt) >= 5
                and (t.startswith(pt[:5]) or pt.startswith(t[:5]) or t in pt or pt in t)
                for pt in prompt_tokens
            )
        return False

    anchored_facets: list[FacetSpec] = []
    demoted_expansions: list[str] = []
    for f in llm_plan.facets:
        if not prompt_has_comparison and _COMPARISON_CUE_RE.search(f.facet_query):
            demoted_expansions.append(f.facet_query)
            continue
        f_terms = [t.lower() for t in f.key_terms if t]
        if not f_terms:
            demoted_expansions.append(f.facet_query)
            continue
        anchored_hits = sum(1 for t in f_terms if _term_anchored(t))
        unanchored_hits = len(f_terms) - anchored_hits
        min_needed = 1 if len(f_terms) == 1 else max(2, math.ceil((len(f_terms) * 2) / 3))
        if anchored_hits >= min_needed and unanchored_hits <= 1:
            anchored_facets.append(f)
        else:
            demoted_expansions.append(f.facet_query)

    is_single_clause = (
        len(base_plan.facets) == 1
        and not prompt_has_comparison
        and not re.search(r"\b(?:and|or)\b|,|;", prompt, re.IGNORECASE)
        and prompt.count("?") <= 1
    )
    if (is_single_clause and len(anchored_facets) != 1) or not anchored_facets:
        anchored_facets = list(base_plan.facets)
    else:
        anchored_terms = {t.lower() for f in anchored_facets for t in f.key_terms}
        base_terms = {t.lower() for f in base_plan.facets for t in f.key_terms}
        if (
            prompt_tokens
            and len(anchored_terms & prompt_tokens) < len(base_terms & prompt_tokens)
            and (len(anchored_terms & prompt_tokens) / max(1, len(prompt_tokens))) < 0.65
        ):
            for bf in reversed(base_plan.facets):
                if not any(
                    len(set(bf.key_terms) & set(af.key_terms))
                    >= max(1, (len(bf.key_terms) * 2) // 3)
                    for af in anchored_facets
                ):
                    anchored_facets.insert(0, bf)

    # Re-index facet_id sequentially
    final_facets = [
        FacetSpec(
            facet_id=f"facet_{idx}",
            facet_query=f.facet_query,
            key_terms=list(f.key_terms),
            expected_source_kind=f.expected_source_kind,
            is_acronym_component=f.is_acronym_component,
        )
        for idx, f in enumerate(anchored_facets, start=1)
    ]

    all_expansions = list(dict.fromkeys([*merged_expansions, *demoted_expansions]))[:5]
    safe_subject = (
        base_plan.core_subject
        if (
            not llm_plan.core_subject.strip()
            or (not prompt_has_comparison and _COMPARISON_CUE_RE.search(llm_plan.core_subject))
        )
        else llm_plan.core_subject.strip()
    )
    return QueryPlan(
        original_query=prompt,
        query_type=llm_plan.query_type or base_plan.query_type,
        core_subject=safe_subject,
        expanded_queries=all_expansions,
        requested_cardinality=base_plan.requested_cardinality,
        is_acronym_query=base_plan.is_acronym_query,
        acronym=base_plan.acronym,
        facets=final_facets,
    )


def plan_query_with_llm(
    prompt: str,
    llm_client: Any = None,
    *,
    domain_id: str | None = None,
    principal: Any = None,
) -> QueryPlan:
    """Uses structured Gemma-4 planning when live MLX is enabled, else deterministic plan."""
    base_plan = decompose_query_facets(prompt)
    if llm_client is None or not hasattr(llm_client, "decompose_query_json"):
        return base_plan
    try:
        try:
            planned = llm_client.decompose_query_json(
                prompt,
                fallback_plan=base_plan,
                domain_id=domain_id,
                principal=principal,
            )
        except TypeError:
            planned = llm_client.decompose_query_json(prompt, fallback_plan=base_plan)
        if isinstance(planned, QueryPlan) and planned.facets:
            return anchor_llm_query_plan(prompt, planned, base_plan)
    except Exception as exc:
        logger.debug("LLM query planning skipped (%s): %s", type(exc).__name__, exc)
    return base_plan
