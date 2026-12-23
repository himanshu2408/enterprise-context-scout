"""Pydantic contracts, prompt constants, and backend protocols for V3 retrieval."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, Final, Literal, Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field

DEFAULT_TOPK: Final[int] = 15
MULTI_BASE_TOPK: Final[int] = 25
MULTI_MAX_TOPK: Final[int] = 30
HEAVY_MULTIDOC_RAW_TOKEN_THRESHOLD: Final[int] = 36_000
P57C_DOC_TOKEN_BUDGET: Final[int] = 54_000
P57C_MAX_MODEL_LEN: Final[int] = 65_536
P57C_MAX_OUTPUT_TOKENS: Final[int] = 6_144
P57C_SAFETY_MARGIN_TOKENS: Final[int] = 64

COLLIDING_RECORD_RULE: Final[str] = (
    "When a D# contains [COLLIDING UPSTREAM RECORD 1 OF 2 ...] and "
    "[COLLIDING UPSTREAM RECORD 2 OF 2 ...], treat them as two completely unrelated documents; "
    "use ONLY the record matching the query's specific team/entity/workflow and NEVER blend "
    "attributes across colliding records."
)

INFO_NOT_FOUND_RULE: Final[str] = (
    "Whenever any specific detail, schema, number, algorithm, or rule requested by the "
    "question is NOT present in ANY of the provided records, state explicitly in the very "
    "first sentence of <answer> that this question cannot be fully answered from the "
    "available documents because none of the provided records specify [missing aspect]. "
    "Do NOT claim missing information when a newer or canonical titled design record in D# "
    "explicitly specifies the requested answer. "
    "You may then briefly note related context from the records without claiming it answers "
    "the missing aspect or extrapolating unstated values. Set <abstained>true</abstained> "
    "and <cited></cited> only if no record is relevant at all."
)

P57C_RULE_5: Final[str] = (
    "5. Keep <evidence> concise (at most 20–25 short one-line bullets, <= 1,200 tokens total) "  # noqa: RUF001
    "so <answer> is never truncated. On multi-item/project/architecture questions, check all D# "
    "records past D5, prioritize canonical/accepted decisions (final ADRs, merged specs, "
    "authoritative runbooks/postmortems) over rejected PR drafts or speculative brainstorming "
    "options, and do not mix rejected proposals with the adopted standard."
)

P57_SYSTEM_PROMPT: Final[str] = (
    "You are an enterprise evidence synthesizer. Answer the user's question using ONLY the "
    "provided records (D1, D2, ...). You may reason carefully inside <think>...</think>.\n"
    "After reasoning, return your final answer using EXACTLY these four XML tags "
    "(no markdown fences, no JSON, no prose outside the tags):\n"
    "<evidence>\n"
    "- [D1] exact fact, date, number, owner, or verbatim quote\n"
    "</evidence>\n"
    "<answer>\n"
    "Complete, precise answer with inline [D1] citations.\n"
    "</answer>\n"
    "<cited>D1, D2</cited>\n"
    "<abstained>false</abstained>\n"
    "Rules:\n"
    "1. Use ONLY short document aliases (D1, D2, ...) from the headers. Never invent IDs.\n"
    "2. Evidence before answer: copy exact person names, dollar caps, traffic ramps, "
    "versions, dates, and counts verbatim — never substitute ranges, approximations, or "
    "adjacent policies for the exact requested value.\n"
    "3. " + COLLIDING_RECORD_RULE + "\n"
    "4. If records conflict on the same entity/workflow, trust the most recent/authoritative "
    "explicitly superseded record and explicitly note the update.\n"
    "5. On multi-item/project/list/tally questions, scan EVERY D# record past D5 and "
    "enumerate ALL distinct matching items with their exact supporting [D#] citations; "
    "ignore unrelated decoys that share only keywords.\n"
    "6. " + INFO_NOT_FOUND_RULE
)

P57C_HEAVY_SYSTEM_PROMPT: Final[str] = (
    "You are an enterprise evidence synthesizer. Answer the user's question using ONLY the "
    "provided records (D1, D2, ...).\n"
    "Return your final answer using EXACTLY these four XML tags "
    "(no markdown fences, no JSON, no prose outside the tags):\n"
    "<evidence>\n"
    "- [D1] exact fact, date, number, owner, or verbatim quote\n"
    "</evidence>\n"
    "<answer>\n"
    "Complete, precise answer with inline [D1] citations.\n"
    "</answer>\n"
    "<cited>D1, D2</cited>\n"
    "<abstained>false</abstained>\n"
    "Rules:\n"
    "1. Use ONLY short document aliases (D1, D2, ...) from the headers. Never invent IDs.\n"
    "2. Evidence before answer: copy exact person names, dollar caps, traffic ramps, "
    "versions, dates, and counts verbatim — never substitute ranges, approximations, or "
    "adjacent policies for the exact requested value.\n"
    "3. " + COLLIDING_RECORD_RULE + "\n"
    "4. If records conflict on the same entity/workflow, trust the most recent/authoritative "
    "explicitly superseded record and explicitly note the update.\n"
    f"{P57C_RULE_5}\n"
    "6. " + INFO_NOT_FOUND_RULE
)

ContextRoute = Literal["single_15", "compact_multi", "heavy_54k"]


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class QueryView(_StrictModel):
    """Structured query expansion view (A4); generated strictly from query text."""

    paraphrases: list[str] = Field(default_factory=list)
    keyword_query: str = ""
    hyde_passage: str = ""
    entities: list[dict[str, Any]] = Field(default_factory=list)
    source_hint: list[str] = Field(default_factory=list)
    time_hint: str = ""


class RouterPrior(_StrictModel):
    """Soft source-type probability prior (A5); never used as a hard filter."""

    probabilities: dict[str, float] = Field(default_factory=dict)
    choice: str = ""
    confidence: float = 0.0


class CandidateRef(_StrictModel):
    """Ranked candidate record after pool fusion and optional logit reranking."""

    doc_id: str
    rank: int = Field(ge=1)
    source_type: str = ""
    model_coverage: int = Field(default=0, ge=0)
    logit_score: float | None = None
    score_06b: float | None = None
    score_bge: float | None = None
    score_4b: float | None = None
    score_8b: float | None = None
    pool_channels: list[str] = Field(default_factory=list)


class VerificationRecord(_StrictModel):
    """Pointwise B3 quote-grounded verification result; None indicates unverified/error."""

    doc_id: str
    b3_relevant: bool | None = None
    b3_confidence: float | None = None
    b3_quote: str = ""
    b3_quote_grounded: bool = False
    error: str | None = None


class HydratedDocument(_StrictModel):
    """Hydrated context record presented to the reader behind a short D# alias."""

    alias: str
    doc_id: str
    rank: int = Field(ge=1)
    source_type: str = ""
    title: str = ""
    date_hint: str = ""
    content: str = ""
    truncated: bool = False
    merged_row_count: int = Field(default=1, ge=1)


class HydratedContext(_StrictModel):
    """Token-routed context bundle ready for GPU or OpenAI-compatible synthesis."""

    question: str
    route: ContextRoute
    is_multidoc: bool
    multidoc_reasons: list[str] = Field(default_factory=list)
    raw_doc_tokens: int = Field(default=0, ge=0)
    doc_token_budget: int = Field(default=P57C_DOC_TOKEN_BUDGET, ge=1)
    documents: list[HydratedDocument] = Field(default_factory=list)
    alias_map: dict[str, str] = Field(default_factory=dict)
    system_prompt: str
    user_prompt: str


class PipelineConfig(_StrictModel):
    """Runtime configuration for RetrievalV3Pipeline (forbids gold labels/question_type)."""

    domain_id_v1: str
    domain_id_v2: str
    whole_doc_domain_id: str
    rrf_k: int = Field(default=60, ge=1)
    pool_top_k: int = Field(default=250, ge=1, le=500)
    stage2_top_k: int = Field(default=40, ge=1, le=250)
    stage3_top_k: int = Field(default=25, ge=1, le=100)
    verify_top_k: int = Field(default=15, ge=0, le=30)
    single_top_k: int = Field(default=DEFAULT_TOPK, ge=1, le=30)
    multi_base_top_k: int = Field(default=MULTI_BASE_TOPK, ge=1, le=30)
    heavy_raw_token_threshold: int = Field(default=HEAVY_MULTIDOC_RAW_TOKEN_THRESHOLD, ge=1)
    heavy_doc_token_budget: int = Field(default=P57C_DOC_TOKEN_BUDGET, ge=1)
    router_boost_alpha: float = Field(default=0.25, ge=0.0, le=2.0)
    v1_use_m24_coalesce_expr: bool = True
    hnsw_ef_search: int = Field(default=200, ge=10, le=1000)


class PipelineResult(_StrictModel):
    """Output of RetrievalV3Pipeline.run with per-stage telemetry and zero fabricated fallbacks."""

    query: str
    pool_doc_ids: list[str] = Field(default_factory=list)
    candidates: list[CandidateRef] = Field(default_factory=list)
    verifications: list[VerificationRecord] = Field(default_factory=list)
    abstention_signal: bool = False
    hydrated_context: HydratedContext | None = None
    stage_latencies_ms: dict[str, float] = Field(default_factory=dict)
    errors: list[str] = Field(default_factory=list)


@runtime_checkable
class V3LLMBackend(Protocol):
    """Interface for MLX or OpenAI-compatible LLM backends used by verification/synthesis."""

    @property
    def model_id(self) -> str: ...

    @property
    def max_model_len(self) -> int: ...

    def is_online(self) -> bool: ...

    def complete(
        self,
        prompt: str,
        *,
        system_instruction: str | None = None,
        max_tokens: int = 512,
        temperature: float = 0.0,
    ) -> str: ...


@runtime_checkable
class TokenizerLike(Protocol):
    """Minimal tokenizer protocol satisfied by HuggingFace, tiktoken, and WordTokenCounter."""

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]: ...

    def decode(self, ids: Sequence[int], skip_special_tokens: bool = False) -> str: ...


@runtime_checkable
class RetrievalChannel(Protocol):
    """Minimal scoped channel interface for dense and whole-doc lexical retrieval."""

    def search(
        self,
        query: str,
        *,
        tenant_id: str,
        principal_scopes: list[str],
        top_k: int,
    ) -> list[str]: ...


@runtime_checkable
class RerankBackend(Protocol):
    """Pointwise query-document probability scorer returning {doc_id: p in [0, 1]}."""

    @property
    def model_id(self) -> str: ...

    def score_pairs(self, query: str, docs: list[tuple[str, str]]) -> dict[str, float]: ...


QueryViewMap = Mapping[str, QueryView]
