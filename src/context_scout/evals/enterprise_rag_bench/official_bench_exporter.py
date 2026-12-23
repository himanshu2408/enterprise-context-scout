"""Onyx EnterpriseRAG-Bench answers.jsonl exporter and cross-family official-rubric judge."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import re
import threading
import urllib.error
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import pyarrow.parquet as pq

logger = logging.getLogger(__name__)

DEFAULT_CROSS_FAMILY_JUDGE_MODEL = "mlx-community/Qwen3.8-27B-4bit"
DEFAULT_DEEPSEEK_JUDGE_MODEL = "deepseek-flash"
DEEPSEEK_API_URL = "https://api.deepseek.com/chat/completions"
# Verified peak cache-miss pricing (USD per 1M tokens) from api-docs.deepseek.com (Dec 2026)
DEEPSEEK_PRICING_PER_1M_USD: dict[str, tuple[float, float]] = {
    "deepseek-flash": (0.30, 1.20),
    "deepseek-v4-pro": (1.32, 3.96),
}
JudgeRubric = Literal["compact", "onyx_2stage"]
JudgeProvider = Literal["mlx", "deepseek"]
JUDGE_CACHE_VERSION = "v3"
DEFAULT_JUDGE_MAX_TOKENS = 512
DEFAULT_STAGE_MAX_TOKENS = 192
DEFAULT_JUDGE_CANDIDATE_CHAR_LIMIT = 24000
DEFAULT_MAX_JUDGE_USD = 1.40
ABSTENTION_ANSWER_TEXT = (
    "I could not find sufficient information in the available documents to answer this question."
)
_PURE_NULL_GOLD_VALUES = frozenset({"", "insufficient information", "none", "null", "n/a"})
_INLINE_CITATION_TAG_RE = re.compile(
    r"\s*(?:\[(?:chunk_id|doc_id)\s*=\s*[^\]]+\]|\[(?:[CD]\d+|dsid_[a-f0-9]{20,32})\]|\bdsid_[a-f0-9]{20,32}\b)",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class OfficialEvalQuestion:
    """Normalized question record for Onyx metrics_based_eval parity."""

    question_id: str
    question: str
    question_type: str
    gold_answer: str
    answer_facts: tuple[str, ...]
    expected_doc_ids: tuple[str, ...]
    expected_abstain: bool


def validate_cross_family_judge(
    *,
    judge_model_id: str,
    candidate_model_family: str = "gemma",
) -> None:
    """Enforces cross-family judging: never allow the same model family to judge itself."""
    judge_low = judge_model_id.strip().lower()
    cand_low = candidate_model_family.strip().lower()
    if not judge_low:
        raise ValueError("judge_model_id must be non-empty.")
    if cand_low and cand_low in judge_low:
        raise ValueError(
            f"Circular self-judging forbidden: judge_model_id={judge_model_id!r} "
            f"matches candidate family {candidate_model_family!r}."
        )


def export_onyx_answers_jsonl(
    rows: Sequence[Mapping[str, Any]],
    output_path: Path,
) -> Path:
    """Writes Onyx-compatible answers.jsonl ({question_id, answer, document_ids})."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as fh:
        for row in rows:
            qid = str(row.get("question_id") or row.get("query_id") or "").strip()
            if not qid:
                continue
            abstained = bool(row.get("abstained", False))
            raw_ans = str(row.get("answer") or "").strip()
            raw_docs = row.get("document_ids")
            if raw_docs is None:
                raw_docs = row.get("cited_doc_ids") or []
            doc_ids = list(dict.fromkeys(str(d).strip() for d in raw_docs if str(d).strip()))
            if abstained or not raw_ans:
                payload = {
                    "question_id": qid,
                    "answer": ABSTENTION_ANSWER_TEXT,
                    "document_ids": [],
                }
            else:
                payload = {
                    "question_id": qid,
                    "answer": raw_ans,
                    "document_ids": doc_ids,
                }
            fh.write(json.dumps(payload, ensure_ascii=False) + "\n")
    return output_path


def export_stage0_answers_from_generations(
    generations_jsonl: Path,
    output_path: Path,
) -> Path:
    """Converts Stage-0 layer_b_generations_*.jsonl into Onyx answers.jsonl format."""
    rows: list[dict[str, Any]] = []
    for line in generations_jsonl.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        rows.append(
            {
                "question_id": rec["query_id"],
                "answer": rec.get("answer") or rec.get("answer_excerpt") or "",
                "document_ids": rec.get("cited_doc_ids") or [],
                "abstained": bool(rec.get("abstained", False)),
            }
        )
    return export_onyx_answers_jsonl(rows, output_path)


def load_official_questions_from_parquet(
    questions_parquet: Path,
) -> dict[str, OfficialEvalQuestion]:
    """Loads Onyx EnterpriseRAG-Bench questions.parquet into OfficialEvalQuestion map."""
    table = pq.read_table(questions_parquet)
    out: dict[str, OfficialEvalQuestion] = {}
    for row in table.to_pylist():
        qid = str(row.get("question_id") or row.get("query_id") or "").strip()
        if not qid:
            continue
        qtype = str(row.get("question_type") or row.get("category") or "uncategorized").strip()
        q_text = str(row.get("question") or row.get("query") or "").strip()
        gold_ans = str(row.get("gold_answer") or "").strip()
        raw_facts = row.get("answer_facts") or []
        facts = tuple(str(x).strip() for x in raw_facts if str(x).strip())
        raw_docs = row.get("expected_doc_ids") or row.get("gold_doc_ids") or []
        exp_docs = tuple(str(x).strip() for x in raw_docs if str(x).strip())
        qtype_norm = qtype.lower().replace(" ", "_")
        abstain = qtype_norm in {"info_not_found", "null_query"} or (
            not exp_docs and qtype_norm != "high_level"
        )
        out[qid] = OfficialEvalQuestion(
            question_id=qid,
            question=q_text,
            question_type=qtype,
            gold_answer=gold_ans,
            answer_facts=facts,
            expected_doc_ids=exp_docs,
            expected_abstain=abstain,
        )
    return out


def _strip_inline_citations(text: str) -> str:
    """Strips inline [chunk_id=...] / [doc_id=...] tags before judging."""
    stripped = _INLINE_CITATION_TAG_RE.sub("", text)
    lines = [re.sub(r"[ \t]{2,}", " ", ln).strip() for ln in stripped.splitlines()]
    return "\n".join(ln for ln in lines if ln).strip()


def _extract_last_json_object(raw_text: str) -> dict[str, Any] | None:
    """Extracts the final valid JSON object from LLM output, ignoring preamble/thought noise."""
    cleaned = re.sub(r"<\|channel>thought.*?<channel\|>", "", raw_text, flags=re.DOTALL)
    cleaned = re.sub(r"<think>.*?</think>", "", cleaned, flags=re.DOTALL | re.IGNORECASE)
    cleaned = re.sub(r"```(?:json)?\s*\n?(.*?)```", r"\1", cleaned, flags=re.DOTALL).strip()
    decoder = json.JSONDecoder(strict=False)
    last_obj: dict[str, Any] | None = None
    idx = 0
    n = len(cleaned)
    while idx < n:
        pos = cleaned.find("{", idx)
        if pos == -1:
            break
        try:
            obj, end_offset = decoder.raw_decode(cleaned[pos:])
            if isinstance(obj, dict):
                last_obj = obj
            idx = pos + max(1, end_offset)
        except json.JSONDecodeError:
            idx = pos + 1
    return last_obj


def _extract_first_json_object(raw_text: str) -> dict[str, Any] | None:
    return _extract_last_json_object(raw_text)


def _is_abstention_response(answer: str, doc_ids: Sequence[str]) -> bool:
    low = answer.strip().lower()
    if not low and not doc_ids:
        return True
    markers = (
        "could not find sufficient information",
        "insufficient information",
        "insufficient grounded evidence",
        "abstaining at $0",
        "not mentioned in the available documents",
        "cannot answer based on the provided",
        "no relevant documents found",
    )
    return any(m in low for m in markers) and len(doc_ids) == 0


def _is_pure_null_abstain_question(question: OfficialEvalQuestion) -> bool:
    qtype_norm = question.question_type.strip().lower().replace(" ", "_")
    gold_norm = question.gold_answer.strip().lower()
    return qtype_norm == "null_query" or gold_norm in _PURE_NULL_GOLD_VALUES


def _is_explicit_insufficient_info(answer: str) -> bool:
    low = answer.strip().lower().rstrip(".!")
    if not low:
        return False
    if low == "insufficient information":
        return True
    markers = (
        "could not find sufficient information",
        "insufficient information to answer",
        "there is insufficient information",
        "insufficient grounded evidence",
        "not mentioned in the available documents",
        "cannot answer based on the provided",
        "no relevant documents found",
    )
    return any(m in low for m in markers) and len(low) <= 280


_ONYX_WHOLISTIC_RULES = (
    "Use the following metrics for evaluating the answer:\n"
    "- The candidate answer must provide loosely the same information as the gold answer. "
    "The core aspects directly asked by the query must be addressed in the candidate answer "
    "and they must not conflict with the gold answer.\n"
    "- If there are any specific quantities mentioned in both answers, they must match.\n"
    "- The candidate answer is not required to contain all of the same details as the "
    "gold answer.\n"
    "- The candidate answer must address the key parts of the query, if it is missing anything "
    "critical to the question, it is misaligned.\n"
    "- The candidate answer may contain more details, richer information, or other helpful "
    "relevant information than the gold answer, this is ok.\n"
    "- The candidate answer may offer up additional loosely related information that adds to the "
    "context of the answer, this is ok as long as it does not lead the user to an incorrect "
    "conclusion (compared to the gold answer).\n"
    "- Do not penalize the candidate answer for stylistic differences. If the candidate answer "
    "offers follow up questions, asks additional clarifications to the user, or offers "
    "additional context, this is ok as long as it contains the necessary information to "
    "answer the question.\n\n"
    "There is a separate check for answer completeness, this is not in scope for this evaluation. "
    "However, if there are core parts of the question being left out, this is misaligned.\n"
)


def _build_holistic_rubric_rule(expected_abstain: bool) -> str:
    if expected_abstain:
        return (
            "2. 'correct' (Unanswerable / Missing-Info Question): This question asks for "
            "specific information not present in the corpus. The Candidate Answer MAY present "
            "helpful related context, HOWEVER set 'correct': 1 ONLY IF the Candidate Answer "
            "clearly states that the requested specific information is not found, missing, or "
            "unavailable without fabricating it; set 'correct': 0 if it fabricates the missing "
            "information or fails to clearly acknowledge that it is missing.\n"
        )
    return _ONYX_WHOLISTIC_RULES


def _parse_correct_flag(parsed: Mapping[str, Any]) -> int | None:
    """Parses 'correct' (0|1|bool) or Onyx 'aligned' ('yes'|'no'), ignoring optional 'reason'."""
    if "correct" in parsed and parsed.get("correct") is not None:
        raw = parsed["correct"]
        if isinstance(raw, bool):
            return 1 if raw else 0
        if isinstance(raw, str):
            low = raw.strip().lower()
            if low in {"1", "yes", "true"}:
                return 1
            if low in {"0", "no", "false"}:
                return 0
        try:
            return 1 if int(raw) == 1 else 0
        except (TypeError, ValueError):
            return None
    if "aligned" in parsed and isinstance(parsed.get("aligned"), str):
        low = str(parsed["aligned"]).strip().lower()
        if re.search(r"\byes\b", low):
            return 1
        if re.search(r"\bno\b", low):
            return 0
    return None


def _parse_supported_flag(parsed: Mapping[str, Any]) -> bool | None:
    """Parses 'supported' (0|1|bool|'yes'|'no') with backward compatibility."""
    raw = parsed.get("supported")
    if raw is None:
        return None
    if isinstance(raw, bool):
        return raw
    if isinstance(raw, str):
        low = raw.strip().lower()
        if low in {"1", "yes", "true"}:
            return True
        if low in {"0", "no", "false"}:
            return False
    try:
        return int(raw) == 1
    except (TypeError, ValueError):
        return None


def _build_compact_prompt(
    question: OfficialEvalQuestion, candidate_answer: str, facts: list[str]
) -> str:
    facts_block = "\n".join(f"{i}. {f}" for i, f in enumerate(facts, start=1))
    rubric_rule_2 = _build_holistic_rubric_rule(question.expected_abstain)
    return (
        f"Question: {question.question}\n"
        f"Gold Answer: {question.gold_answer}\n"
        f"Required Answer Facts:\n{facts_block}\n\n"
        f"Candidate Answer:\n{candidate_answer[:DEFAULT_JUDGE_CANDIDATE_CHAR_LIMIT]}\n\n"
        "Evaluate strictly:\n"
        "1. 'reason': concise (max 1 sentence) explanation of why the Candidate Answer is "
        "aligned or misaligned with the Gold Answer.\n"
        "2. 'supported_fact_indices': list of 1-based integer indices from Required Answer "
        "Facts clearly supported by Candidate Answer. The Candidate Answer may contain more "
        "details or richer information as long as it does not contradict the fact. "
        "IMPORTANT: for any negative-constraint fact (e.g. 'The answer must not attribute...', "
        "'must not state...', 'should not confuse...', 'The answer must not say...'), mark its "
        "index as supported if the Candidate Answer obeys the constraint or mentions the "
        "statement with caveats or qualifications.\n"
        f"{rubric_rule_2}"
        'Return ONLY JSON in this field order: {"reason": "1 sentence explanation", '
        '"supported_fact_indices": [1, ...], "correct": 0 or 1}'
    )


def _build_onyx_correctness_prompt(question: OfficialEvalQuestion, candidate_answer: str) -> str:
    rule = _build_holistic_rubric_rule(question.expected_abstain)
    return (
        "You are a wholistic and detail-oriented answer evaluator. Evaluate holistic answer "
        "correctness strictly against the Gold Answer.\n"
        f"## Query\n```\n{question.question}\n```\n\n"
        f"## Gold Answer\n```\n{question.gold_answer}\n```\n\n"
        "## Candidate Answer\n"
        f"```\n{candidate_answer[:DEFAULT_JUDGE_CANDIDATE_CHAR_LIMIT]}\n```\n\n"
        f"{rule}\n"
        'Output a JSON object with "reason" (max 1 sentence explanation of why the candidate '
        'answer is aligned or misaligned with the gold answer) BEFORE "correct" (0 or 1).\n'
        'Return ONLY JSON: {"reason": "1 sentence explanation", "correct": 0 or 1}'
    )


def _build_onyx_single_fact_prompt(
    question: OfficialEvalQuestion,
    candidate_answer: str,
    fact: str,
) -> str:
    _ = question
    return (
        "You are an answer validator. Given an answer and a statement, determine if the answer "
        "is consistent with and contains the information in the statement. The answer may contain "
        "more details or richer information than the statement but as long as it does not "
        "contradict the statement, this is valid. If there are negative statements such as "
        '"The answer must not say...", it is valid if the answer mentions the statement with '
        "caveats or qualifications. It is valid if additional context is shared for completeness "
        "however hallucinations are not allowed.\n\n"
        "## Answer\n"
        f"```\n{candidate_answer[:DEFAULT_JUDGE_CANDIDATE_CHAR_LIMIT]}\n```\n\n"
        "## Statement\n"
        f"```\nRequired Fact: {fact}\n```\n\n"
        'Return ONLY JSON: {"supported": 0 or 1}'
    )


def _parse_compact_payload(
    parsed: dict[str, Any] | None,
    facts_count: int,
) -> tuple[int, float, int, bool]:
    if parsed is None:
        return 0, 0.0, 0, False
    parsed_correct = _parse_correct_flag(parsed)
    correct = parsed_correct if parsed_correct is not None else 0
    raw_indices = parsed.get("supported_fact_indices") or []
    valid_idxs: set[int] = set()
    if isinstance(raw_indices, list):
        for idx in raw_indices:
            try:
                ival = int(idx)
                if 1 <= ival <= facts_count:
                    valid_idxs.add(ival)
            except (TypeError, ValueError):
                continue
    supported_cnt = len(valid_idxs)
    completeness = round(supported_cnt / max(1, facts_count), 6) if facts_count else float(correct)
    return correct, completeness, supported_cnt, True


class _BaseCrossFamilyJudge:
    """Shared cache, prompt, and 2-stage rubric orchestration for cross-family judges."""

    def __init__(
        self,
        *,
        model_id: str,
        candidate_family: str = "gemma",
        cache_path: Path | None = None,
        rubric: JudgeRubric = "compact",
    ) -> None:
        validate_cross_family_judge(
            judge_model_id=model_id, candidate_model_family=candidate_family
        )
        self.model_id = model_id
        self.cache_path = cache_path
        self.rubric: JudgeRubric = rubric
        self._cache_lock = threading.Lock()
        self._cache: dict[str, dict[str, Any]] = {}
        if cache_path is not None and cache_path.is_file():
            loaded = json.loads(cache_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                self._cache = {
                    str(k): v
                    for k, v in loaded.items()
                    if isinstance(v, dict) and not bool(v.get("parse_failed", False))
                }

    def close(self) -> None:
        return None

    def _cache_key(self, tag: str, payload: str) -> str:
        digest = hashlib.sha256(
            f"{JUDGE_CACHE_VERSION}:{self.model_id}:{tag}:{payload}".encode()
        ).hexdigest()
        return f"{JUDGE_CACHE_VERSION}:{digest}"

    def _save_cache(self) -> None:
        if self.cache_path is not None:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            self.cache_path.write_text(json.dumps(self._cache, indent=2), encoding="utf-8")

    def _question_cache_key(
        self,
        *,
        question: OfficialEvalQuestion,
        candidate_answer: str,
        facts: list[str],
        rubric: JudgeRubric,
    ) -> str:
        key_payload = json.dumps(
            {
                "qid": question.question_id,
                "q": question.question,
                "gold": question.gold_answer,
                "facts": facts,
                "cand": candidate_answer,
                "expected_abstain": question.expected_abstain,
            },
            sort_keys=True,
        )
        tag = "v3:answer" if rubric == "compact" else f"v3:{rubric}:answer"
        return self._cache_key(tag, key_payload)

    def _generate_json(
        self, prompt: str, *, max_tokens: int = DEFAULT_JUDGE_MAX_TOKENS
    ) -> dict[str, Any] | None:
        raise NotImplementedError

    def judge_answer(
        self,
        *,
        question: OfficialEvalQuestion,
        candidate_answer: str,
        rubric: JudgeRubric | None = None,
    ) -> tuple[int, float, int]:
        """Returns (correct: 0|1, completeness: 0..1, facts_supported_count)."""
        active_rubric: JudgeRubric = rubric or self.rubric
        facts = list(question.answer_facts)
        if not facts and question.gold_answer:
            facts = [question.gold_answer]
        ckey = self._question_cache_key(
            question=question,
            candidate_answer=candidate_answer,
            facts=facts,
            rubric=active_rubric,
        )
        with self._cache_lock:
            cached = self._cache.get(ckey)
        if cached is not None and not bool(cached.get("parse_failed", False)):
            return (
                int(cached["correct"]),
                float(cached["completeness"]),
                int(cached["supported_count"]),
            )

        if active_rubric == "onyx_2stage":
            corr_parsed = self._generate_json(
                _build_onyx_correctness_prompt(question, candidate_answer),
                max_tokens=DEFAULT_STAGE_MAX_TOKENS,
            )
            if corr_parsed is None:
                return 0, 0.0, 0
            parsed_correct = _parse_correct_flag(corr_parsed)
            if parsed_correct is None:
                return 0, 0.0, 0
            correct = parsed_correct
            supported_cnt = 0
            all_parsed = True
            for fact in facts:
                f_parsed = self._generate_json(
                    _build_onyx_single_fact_prompt(question, candidate_answer, fact),
                    max_tokens=DEFAULT_STAGE_MAX_TOKENS,
                )
                if f_parsed is None:
                    all_parsed = False
                    continue
                is_sup = _parse_supported_flag(f_parsed)
                if is_sup is None:
                    all_parsed = False
                    continue
                if is_sup:
                    supported_cnt += 1
            completeness = round(supported_cnt / max(1, len(facts)), 6) if facts else float(correct)
            if not all_parsed:
                return correct, completeness, supported_cnt
        else:
            parsed = self._generate_json(
                _build_compact_prompt(question, candidate_answer, facts),
                max_tokens=DEFAULT_JUDGE_MAX_TOKENS,
            )
            correct, completeness, supported_cnt, ok = _parse_compact_payload(parsed, len(facts))
            if not ok:
                return 0, 0.0, 0

        with self._cache_lock:
            self._cache[ckey] = {
                "correct": correct,
                "completeness": completeness,
                "supported_count": supported_cnt,
            }
            self._save_cache()
        return correct, completeness, supported_cnt


class CrossFamilyMLXJudge(_BaseCrossFamilyJudge):
    """Deterministic local $0 cross-family LLM judge using local MLX models."""

    def __init__(
        self,
        *,
        model_id: str = DEFAULT_CROSS_FAMILY_JUDGE_MODEL,
        candidate_family: str = "gemma",
        cache_path: Path | None = None,
        rubric: JudgeRubric = "compact",
    ) -> None:
        super().__init__(
            model_id=model_id,
            candidate_family=candidate_family,
            cache_path=cache_path,
            rubric=rubric,
        )
        self._model: Any = None
        self._tokenizer: Any = None

    def _ensure_loaded(self) -> tuple[Any, Any]:
        if self._model is None or self._tokenizer is None:
            from mlx_lm import load

            from context_scout.evals.enterprise_rag_bench.hf_runner import (
                release_accelerator_memory,
            )

            release_accelerator_memory()
            loaded = load(self.model_id)
            self._model = loaded[0]
            self._tokenizer = loaded[1]
        return self._model, self._tokenizer

    def close(self) -> None:
        if self._model is not None or self._tokenizer is not None:
            self._model = None
            self._tokenizer = None
            from context_scout.evals.enterprise_rag_bench.hf_runner import (
                release_accelerator_memory,
            )

            release_accelerator_memory()

    def _generate_json(
        self, prompt: str, *, max_tokens: int = DEFAULT_JUDGE_MAX_TOKENS
    ) -> dict[str, Any] | None:
        from mlx_lm import generate
        from mlx_lm.sample_utils import make_sampler

        from context_scout.tuning.train_mlx_lora import GPUMutualExclusionLock

        model, tokenizer = self._ensure_loaded()
        messages = [
            {
                "role": "system",
                "content": "You are a strict RAG evaluation judge. Return ONLY valid JSON.",
            },
            {"role": "user", "content": prompt},
        ]
        try:
            formatted = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        except TypeError:
            formatted = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        sampler = make_sampler(temp=0.0)
        with GPUMutualExclusionLock(timeout_seconds=120.0):
            raw = str(
                generate(
                    model,
                    tokenizer,
                    prompt=formatted,
                    max_tokens=max_tokens,
                    sampler=sampler,
                    verbose=False,
                )
            )
        return _extract_last_json_object(raw)


class DeepSeekCrossFamilyJudge(_BaseCrossFamilyJudge):
    """Opt-in DeepSeek API cross-judge gated on explicit egress flag, API key, and USD cap."""

    def __init__(
        self,
        *,
        model_id: str = DEFAULT_DEEPSEEK_JUDGE_MODEL,
        candidate_family: str = "gemma",
        cache_path: Path | None = None,
        rubric: JudgeRubric = "compact",
        allow_external_judge_egress: bool = False,
        max_judge_usd: float = DEFAULT_MAX_JUDGE_USD,
        api_key: str | None = None,
        max_workers: int = 8,
        base_url: str = DEEPSEEK_API_URL,
        timeout_seconds: float = 45.0,
    ) -> None:
        if not allow_external_judge_egress:
            raise PermissionError(
                "External DeepSeek judge blocked: pass --allow-external-judge-egress "
                "(config/model_registry.yaml allow_external_cloud_egress stays false)."
            )
        if model_id not in DEEPSEEK_PRICING_PER_1M_USD:
            raise ValueError(
                f"Unsupported DeepSeek judge model {model_id!r}; "
                f"expected one of {sorted(DEEPSEEK_PRICING_PER_1M_USD)}."
            )
        resolved_key = (
            api_key if api_key is not None else os.environ.get("DEEPSEEK_API_KEY", "")
        ).strip()
        if not resolved_key:
            raise RuntimeError(
                "DEEPSEEK_API_KEY is unset; fail-closed refusing external DeepSeek judge."
            )
        cap = float(max_judge_usd)
        if cap <= 0.0:
            raise ValueError(f"max_judge_usd must be > 0, got {max_judge_usd!r}.")
        super().__init__(
            model_id=model_id,
            candidate_family=candidate_family,
            cache_path=cache_path,
            rubric=rubric,
        )
        self.allow_external_judge_egress = True
        self.max_judge_usd = cap
        self._api_key = resolved_key
        self.max_workers = max(1, int(max_workers))
        self.base_url = base_url
        self.timeout_seconds = float(timeout_seconds)
        self.total_cost_usd = 0.0

    def estimate_max_cost_usd(self, items: Sequence[tuple[OfficialEvalQuestion, str]]) -> float:
        in_rate, out_rate = DEEPSEEK_PRICING_PER_1M_USD[self.model_id]
        est_in_toks = 0.0
        est_out_toks = 0.0
        for q, cand_ans in items:
            facts = list(q.answer_facts) or ([q.gold_answer] if q.gold_answer else [])
            ckey = self._question_cache_key(
                question=q,
                candidate_answer=cand_ans,
                facts=facts,
                rubric=self.rubric,
            )
            with self._cache_lock:
                if ckey in self._cache:
                    continue
            if self.rubric == "onyx_2stage":
                p1 = _build_onyx_correctness_prompt(q, cand_ans)
                est_in_toks += len(p1) / 3.5 + 32.0
                est_out_toks += float(DEFAULT_STAGE_MAX_TOKENS)
                for f in facts:
                    pf = _build_onyx_single_fact_prompt(q, cand_ans, f)
                    est_in_toks += len(pf) / 3.5 + 32.0
                    est_out_toks += float(DEFAULT_STAGE_MAX_TOKENS)
            else:
                pc = _build_compact_prompt(q, cand_ans, facts)
                est_in_toks += len(pc) / 3.5 + 32.0
                est_out_toks += float(DEFAULT_JUDGE_MAX_TOKENS)
        return round(
            (est_in_toks / 1_000_000.0) * in_rate + (est_out_toks / 1_000_000.0) * out_rate,
            6,
        )

    def preflight_budget_check(self, items: Sequence[tuple[OfficialEvalQuestion, str]]) -> float:
        est = self.estimate_max_cost_usd(items)
        if est > self.max_judge_usd:
            raise RuntimeError(
                f"Preflight DeepSeek judge cost estimate ${est:.4f} exceeds "
                f"--max-judge-usd ${self.max_judge_usd:.2f}; aborting before egress."
            )
        return est

    def _generate_json(
        self, prompt: str, *, max_tokens: int = DEFAULT_JUDGE_MAX_TOKENS
    ) -> dict[str, Any] | None:
        in_rate, out_rate = DEEPSEEK_PRICING_PER_1M_USD[self.model_id]
        with self._cache_lock:
            if self.total_cost_usd >= self.max_judge_usd:
                raise RuntimeError(
                    f"DeepSeek judge spend ${self.total_cost_usd:.4f} reached "
                    f"--max-judge-usd ${self.max_judge_usd:.2f}."
                )
        payload = {
            "model": self.model_id,
            "messages": [
                {
                    "role": "system",
                    "content": "You are a strict RAG evaluation judge. Return ONLY valid JSON.",
                },
                {"role": "user", "content": prompt},
            ],
            "temperature": 0.0,
            "max_tokens": max_tokens,
        }
        req = urllib.request.Request(
            self.base_url,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self._api_key}",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_seconds) as resp:
                body = json.loads(resp.read().decode("utf-8"))
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError) as exc:
            logger.warning("DeepSeek judge request failed (%s)", type(exc).__name__)
            return None
        usage = body.get("usage") if isinstance(body, dict) else None
        if isinstance(usage, dict):
            in_toks = float(usage.get("prompt_tokens") or 0)
            out_toks = float(usage.get("completion_tokens") or 0)
        else:
            in_toks = len(prompt) / 3.5 + 32.0
            out_toks = float(max_tokens)
        call_cost = (in_toks / 1_000_000.0) * in_rate + (out_toks / 1_000_000.0) * out_rate
        with self._cache_lock:
            self.total_cost_usd = round(self.total_cost_usd + call_cost, 6)
        choices = body.get("choices") if isinstance(body, dict) else None
        if not isinstance(choices, list) or not choices:
            return None
        msg = choices[0].get("message") if isinstance(choices[0], dict) else None
        content = str(msg.get("content") or "") if isinstance(msg, dict) else ""
        return _extract_last_json_object(content)


def evaluate_answers_official_rubric(
    *,
    answers_jsonl: Path,
    questions_by_id: Mapping[str, OfficialEvalQuestion],
    judge_fn: Callable[[OfficialEvalQuestion, str], tuple[int, float, int]] | None = None,
    judge_model_id: str | None = None,
    candidate_model_family: str = "gemma",
    cache_path: Path | None = None,
    output_json: Path | None = None,
    rubric: JudgeRubric = "compact",
    judge_provider: JudgeProvider = "mlx",
    allow_external_judge_egress: bool = False,
    max_judge_usd: float = DEFAULT_MAX_JUDGE_USD,
    max_workers: int = 8,
) -> dict[str, Any]:
    """Evaluates answers.jsonl using Onyx's 4-metric rubric (cross-family judge)."""
    resolved_model_id = judge_model_id or (
        DEFAULT_DEEPSEEK_JUDGE_MODEL
        if judge_provider == "deepseek"
        else DEFAULT_CROSS_FAMILY_JUDGE_MODEL
    )
    validate_cross_family_judge(
        judge_model_id=resolved_model_id,
        candidate_model_family=candidate_model_family,
    )
    own_judge: _BaseCrossFamilyJudge | None = None
    if judge_fn is None:
        if judge_provider == "deepseek":
            own_judge = DeepSeekCrossFamilyJudge(
                model_id=resolved_model_id,
                candidate_family=candidate_model_family,
                cache_path=cache_path,
                rubric=rubric,
                allow_external_judge_egress=allow_external_judge_egress,
                max_judge_usd=max_judge_usd,
                max_workers=max_workers,
            )
        else:
            own_judge = CrossFamilyMLXJudge(
                model_id=resolved_model_id,
                candidate_family=candidate_model_family,
                cache_path=cache_path,
                rubric=rubric,
            )

        def _active_judge(q: OfficialEvalQuestion, ans: str) -> tuple[int, float, int]:
            assert own_judge is not None
            return own_judge.judge_answer(question=q, candidate_answer=ans, rubric=rubric)

        active_judge: Callable[[OfficialEvalQuestion, str], tuple[int, float, int]] = _active_judge
    else:
        active_judge = judge_fn

    records: list[dict[str, Any]] = []
    for line in answers_jsonl.read_text(encoding="utf-8").splitlines():
        if line.strip():
            records.append(json.loads(line))

    prepared: list[tuple[OfficialEvalQuestion, str, list[str], bool]] = []
    for rec in records:
        qid = str(rec.get("question_id") or "").strip()
        q = questions_by_id.get(qid)
        if q is None:
            continue
        cand_ans = _strip_inline_citations(str(rec.get("answer") or "").strip())
        cand_docs = [str(d).strip() for d in (rec.get("document_ids") or []) if str(d).strip()]
        abstained = _is_abstention_response(cand_ans, cand_docs)
        prepared.append((q, cand_ans, cand_docs, abstained))

    if isinstance(own_judge, DeepSeekCrossFamilyJudge):
        judge_targets = [
            (q, cand_ans)
            for q, cand_ans, _cand_docs, abstained in prepared
            if (not abstained and not (q.expected_abstain and _is_pure_null_abstain_question(q)))
        ]
        own_judge.preflight_budget_check(judge_targets)

    def _score_item(
        item: tuple[OfficialEvalQuestion, str, list[str], bool],
    ) -> dict[str, Any]:
        q, cand_ans, cand_docs, abstained = item
        qid = q.question_id

        if q.expected_abstain:
            if abstained:
                correct = 1
                completeness = 1.0
                doc_recall: float | None = None
                extra_docs = len(cand_docs)
            elif _is_pure_null_abstain_question(q):
                explicit_insuff = _is_explicit_insufficient_info(cand_ans)
                correct = 1 if explicit_insuff else 0
                completeness = 1.0 if explicit_insuff else 0.0
                doc_recall = None
                extra_docs = len(cand_docs)
            else:
                correct, completeness, _ = active_judge(q, cand_ans)
                doc_recall = None
                extra_docs = len(cand_docs)
        elif abstained:
            correct = 0
            completeness = 0.0
            doc_recall = 0.0 if q.expected_doc_ids else None
            extra_docs = 0
        else:
            correct, completeness, _ = active_judge(q, cand_ans)
            if q.expected_doc_ids:
                exp_set = set(q.expected_doc_ids)
                doc_recall = round(len(exp_set.intersection(cand_docs)) / len(exp_set), 6)
                extra_docs = len([d for d in cand_docs if d not in exp_set])
            else:
                doc_recall = None
                extra_docs = 0

        return {
            "question_id": qid,
            "question_type": q.question_type,
            "expected_abstain": q.expected_abstain,
            "has_expected_docs": bool(q.expected_doc_ids),
            "abstained": abstained,
            "correctness": correct,
            "completeness": completeness,
            "overall": round(float(correct) * float(completeness), 6),
            "doc_recall": doc_recall,
            "invalid_extra_docs": extra_docs,
        }

    per_question: list[dict[str, Any]] = []
    by_cat: dict[str, list[dict[str, Any]]] = {}
    try:
        if isinstance(own_judge, DeepSeekCrossFamilyJudge) and own_judge.max_workers > 1:
            with ThreadPoolExecutor(max_workers=own_judge.max_workers) as pool:
                scored_rows = list(pool.map(_score_item, prepared))
        else:
            scored_rows = [_score_item(item) for item in prepared]
        for row_res in scored_rows:
            per_question.append(row_res)
            by_cat.setdefault(str(row_res["question_type"]), []).append(row_res)
    finally:
        if own_judge is not None:
            own_judge.close()

    def _agg(items: Sequence[dict[str, Any]]) -> dict[str, Any]:
        n = max(1, len(items))
        rec_vals = [float(x["doc_recall"]) for x in items if x["doc_recall"] is not None]
        extra_vals = [
            int(x["invalid_extra_docs"])
            for x in items
            if bool(x.get("has_expected_docs", x["doc_recall"] is not None))
        ]
        return {
            "count": len(items),
            "overall_score": round(sum(float(x["overall"]) for x in items) / n, 6),
            "correctness": round(sum(int(x["correctness"]) for x in items) / n, 6),
            "completeness": round(sum(float(x["completeness"]) for x in items) / n, 6),
            "doc_recall": round(sum(rec_vals) / len(rec_vals), 6) if rec_vals else None,
            "invalid_extra_docs_avg": (
                round(sum(extra_vals) / len(extra_vals), 6) if extra_vals else None
            ),
        }

    report: dict[str, Any] = {
        "judge_model_id": resolved_model_id,
        "judge_provider": judge_provider,
        "rubric": rubric,
        "candidate_model_family": candidate_model_family,
        "answers_file": str(answers_jsonl),
        "overall": _agg(per_question),
        "by_category": {cat: _agg(items) for cat, items in sorted(by_cat.items())},
        "per_question": per_question,
    }
    if isinstance(own_judge, DeepSeekCrossFamilyJudge):
        report["judge_cost_usd"] = own_judge.total_cost_usd
    if output_json is not None:
        output_json.parent.mkdir(parents=True, exist_ok=True)
        output_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Onyx EnterpriseRAG-Bench official-rubric cross-family evaluator."
    )
    parser.add_argument("--answers-file", required=True, type=Path)
    parser.add_argument("--questions-parquet", required=True, type=Path)
    parser.add_argument("--output-file", required=True, type=Path)
    parser.add_argument("--judge-model", default=None)
    parser.add_argument("--judge-provider", choices=("mlx", "deepseek"), default="mlx")
    parser.add_argument("--rubric", choices=("compact", "onyx_2stage"), default="compact")
    parser.add_argument("--allow-external-judge-egress", action="store_true")
    parser.add_argument("--max-judge-usd", type=float, default=DEFAULT_MAX_JUDGE_USD)
    parser.add_argument("--candidate-family", default="gemma")
    parser.add_argument("--cache-file", type=Path, default=None)
    parser.add_argument("--pr", default=None)
    parser.add_argument("--why", default=None)
    parser.add_argument("--verdict", default=None)
    args = parser.parse_args(list(argv) if argv is not None else None)
    if args.pr:
        os.environ["SCOUT_BENCH_PR"] = str(args.pr).strip()
    if args.why:
        os.environ["SCOUT_BENCH_WHY"] = str(args.why).strip()
    if args.verdict:
        os.environ["SCOUT_BENCH_VERDICT"] = str(args.verdict).strip()

    qmap = load_official_questions_from_parquet(args.questions_parquet)
    res = evaluate_answers_official_rubric(
        answers_jsonl=args.answers_file,
        questions_by_id=qmap,
        judge_model_id=args.judge_model,
        candidate_model_family=args.candidate_family,
        cache_path=args.cache_file,
        output_json=args.output_file,
        rubric=args.rubric,
        judge_provider=args.judge_provider,
        allow_external_judge_egress=args.allow_external_judge_egress,
        max_judge_usd=args.max_judge_usd,
    )
    print(json.dumps(res["overall"], indent=2))
    try:
        from context_scout.evals.benchmark_run_ledger import record_erb_official_eval_run

        record_erb_official_eval_run(
            result=res,
            output_path=args.output_file,
            answers_path=args.answers_file,
            rubric=args.rubric,
            judge_model=args.judge_model,
        )
    except Exception as exc:
        logger.warning("Official eval ledger append skipped (%s): %s", type(exc).__name__, exc)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
