"""Onyx EnterpriseRAG-Bench answers.jsonl exporter and cross-family official-rubric judge."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

DEFAULT_CROSS_FAMILY_JUDGE_MODEL = "mlx-community/Qwen3.8-27B-4bit"
JUDGE_CACHE_VERSION = "v2"
DEFAULT_JUDGE_MAX_TOKENS = 512
DEFAULT_JUDGE_CANDIDATE_CHAR_LIMIT = 8000
ABSTENTION_ANSWER_TEXT = (
    "I could not find sufficient information in the available documents to answer this question."
)
_PURE_NULL_GOLD_VALUES = frozenset({"", "insufficient information", "none", "null", "n/a"})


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
                "answer": rec.get("answer_excerpt", ""),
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


def _extract_first_json_object(raw_text: str) -> dict[str, Any] | None:
    cleaned = re.sub(r"<think>.*?</think>", "", raw_text, flags=re.DOTALL | re.IGNORECASE)
    cleaned = re.sub(r"```(?:json)?\s*\n?(.*?)```", r"\1", cleaned, flags=re.DOTALL).strip()
    start = cleaned.find("{")
    if start == -1:
        return None
    try:
        obj, _ = json.JSONDecoder(strict=False).raw_decode(cleaned[start:])
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        return None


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


class CrossFamilyMLXJudge:
    """Deterministic local $0 cross-family LLM judge using mlx-community/Qwen3-8B-4bit."""

    def __init__(
        self,
        *,
        model_id: str = DEFAULT_CROSS_FAMILY_JUDGE_MODEL,
        candidate_family: str = "gemma",
        cache_path: Path | None = None,
    ) -> None:
        validate_cross_family_judge(
            judge_model_id=model_id, candidate_model_family=candidate_family
        )
        self.model_id = model_id
        self.cache_path = cache_path
        self._cache: dict[str, dict[str, Any]] = {}
        if cache_path is not None and cache_path.is_file():
            self._cache = json.loads(cache_path.read_text(encoding="utf-8"))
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

    def _cache_key(self, tag: str, payload: str) -> str:
        digest = hashlib.sha256(
            f"{JUDGE_CACHE_VERSION}:{self.model_id}:{tag}:{payload}".encode()
        ).hexdigest()
        return f"{JUDGE_CACHE_VERSION}:{digest}"

    def _save_cache(self) -> None:
        if self.cache_path is not None:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            self.cache_path.write_text(json.dumps(self._cache, indent=2), encoding="utf-8")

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
        return _extract_first_json_object(raw)

    def judge_answer(
        self,
        *,
        question: OfficialEvalQuestion,
        candidate_answer: str,
    ) -> tuple[int, float, int]:
        """Returns (correct: 0|1, completeness: 0..1, facts_supported_count)."""
        facts = list(question.answer_facts)
        if not facts and question.gold_answer:
            facts = [question.gold_answer]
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
        ckey = self._cache_key("v3:answer", key_payload)
        cached = self._cache.get(ckey)
        if cached is not None:
            return (
                int(cached["correct"]),
                float(cached["completeness"]),
                int(cached["supported_count"]),
            )

        facts_block = "\n".join(f"{i}. {f}" for i, f in enumerate(facts, start=1))
        if question.expected_abstain:
            rubric_rule_2 = (
                "2. 'correct' (Unanswerable / Missing-Info Question): This question asks for "
                "specific information not present in the corpus. The Candidate Answer MAY present "
                "helpful related context, HOWEVER set 'correct': 1 ONLY IF the Candidate Answer "
                "clearly states that the requested specific information is not found, missing, or "
                "unavailable without fabricating it; set 'correct': 0 if it fabricates the missing "
                "information or fails to clearly acknowledge that it is missing.\n"
            )
        else:
            rubric_rule_2 = (
                "2. 'correct': 1 if Candidate Answer accurately answers the Question in alignment "
                "with Gold Answer without contradicting key facts; 0 if wrong, hallucinated, or "
                "falsely abstains.\n"
            )
        prompt = (
            f"Question: {question.question}\n"
            f"Gold Answer: {question.gold_answer}\n"
            f"Required Answer Facts:\n{facts_block}\n\n"
            f"Candidate Answer:\n{candidate_answer[:DEFAULT_JUDGE_CANDIDATE_CHAR_LIMIT]}\n\n"
            "Evaluate strictly:\n"
            "1. 'supported_fact_indices': list of 1-based integer indices from Required Answer "
            "Facts clearly supported by Candidate Answer. IMPORTANT: for any negative-constraint "
            "fact (e.g. 'The answer must not attribute...', 'must not state...', 'should not "
            "confuse...'), mark its index as supported if the Candidate Answer obeys the "
            "constraint (does NOT make the forbidden claim or attribution).\n"
            f"{rubric_rule_2}"
            'Return ONLY JSON: {"supported_fact_indices": [1, ...], "correct": 0 or 1}'
        )
        parsed = self._generate_json(prompt, max_tokens=DEFAULT_JUDGE_MAX_TOKENS) or {}
        correct = 1 if int(parsed.get("correct", 0)) == 1 else 0
        raw_indices = parsed.get("supported_fact_indices") or []
        valid_idxs: set[int] = set()
        if isinstance(raw_indices, list):
            for idx in raw_indices:
                try:
                    ival = int(idx)
                    if 1 <= ival <= len(facts):
                        valid_idxs.add(ival)
                except (TypeError, ValueError):
                    continue
        supported_cnt = len(valid_idxs)
        completeness = round(supported_cnt / max(1, len(facts)), 6) if facts else float(correct)
        self._cache[ckey] = {
            "correct": correct,
            "completeness": completeness,
            "supported_count": supported_cnt,
        }
        self._save_cache()
        return correct, completeness, supported_cnt


def evaluate_answers_official_rubric(
    *,
    answers_jsonl: Path,
    questions_by_id: Mapping[str, OfficialEvalQuestion],
    judge_fn: Callable[[OfficialEvalQuestion, str], tuple[int, float, int]] | None = None,
    judge_model_id: str = DEFAULT_CROSS_FAMILY_JUDGE_MODEL,
    candidate_model_family: str = "gemma",
    cache_path: Path | None = None,
    output_json: Path | None = None,
) -> dict[str, Any]:
    """Evaluates answers.jsonl using Onyx's 4-metric rubric (cross-family local judge)."""
    validate_cross_family_judge(
        judge_model_id=judge_model_id,
        candidate_model_family=candidate_model_family,
    )
    own_judge: CrossFamilyMLXJudge | None = None
    if judge_fn is None:
        own_judge = CrossFamilyMLXJudge(
            model_id=judge_model_id,
            candidate_family=candidate_model_family,
            cache_path=cache_path,
        )

        def _active_judge(q: OfficialEvalQuestion, ans: str) -> tuple[int, float, int]:
            assert own_judge is not None
            return own_judge.judge_answer(question=q, candidate_answer=ans)

        active_judge: Callable[[OfficialEvalQuestion, str], tuple[int, float, int]] = _active_judge
    else:
        active_judge = judge_fn

    records: list[dict[str, Any]] = []
    for line in answers_jsonl.read_text(encoding="utf-8").splitlines():
        if line.strip():
            records.append(json.loads(line))

    per_question: list[dict[str, Any]] = []
    by_cat: dict[str, list[dict[str, Any]]] = {}
    try:
        for rec in records:
            qid = str(rec.get("question_id") or "").strip()
            q = questions_by_id.get(qid)
            if q is None:
                continue
            cand_ans = str(rec.get("answer") or "").strip()
            cand_docs = [str(d).strip() for d in (rec.get("document_ids") or []) if str(d).strip()]
            abstained = _is_abstention_response(cand_ans, cand_docs)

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

            row_res = {
                "question_id": qid,
                "question_type": q.question_type,
                "expected_abstain": q.expected_abstain,
                "abstained": abstained,
                "correctness": correct,
                "completeness": completeness,
                "overall": round(float(correct) * float(completeness), 6),
                "doc_recall": doc_recall,
                "invalid_extra_docs": extra_docs,
            }
            per_question.append(row_res)
            by_cat.setdefault(q.question_type, []).append(row_res)
    finally:
        if own_judge is not None:
            own_judge.close()

    def _agg(items: Sequence[dict[str, Any]]) -> dict[str, Any]:
        n = max(1, len(items))
        rec_vals = [float(x["doc_recall"]) for x in items if x["doc_recall"] is not None]
        return {
            "count": len(items),
            "overall_score": round(sum(float(x["overall"]) for x in items) / n, 6),
            "correctness": round(sum(int(x["correctness"]) for x in items) / n, 6),
            "completeness": round(sum(float(x["completeness"]) for x in items) / n, 6),
            "doc_recall": round(sum(rec_vals) / len(rec_vals), 6) if rec_vals else None,
            "invalid_extra_docs_avg": round(
                sum(int(x["invalid_extra_docs"]) for x in items) / n, 6
            ),
        }

    report = {
        "judge_model_id": judge_model_id,
        "candidate_model_family": candidate_model_family,
        "answers_file": str(answers_jsonl),
        "overall": _agg(per_question),
        "by_category": {cat: _agg(items) for cat, items in sorted(by_cat.items())},
        "per_question": per_question,
    }
    if output_json is not None:
        output_json.parent.mkdir(parents=True, exist_ok=True)
        output_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Onyx EnterpriseRAG-Bench official-rubric cross-family evaluator."
    )
    parser.add_argument("--answers-file", required=True, type=Path)
    parser.add_argument("--questions-parquet", required=True, type=Path)
    parser.add_argument("--output-file", required=True, type=Path)
    parser.add_argument("--judge-model", default=DEFAULT_CROSS_FAMILY_JUDGE_MODEL)
    parser.add_argument("--candidate-family", default="gemma")
    parser.add_argument("--cache-file", type=Path, default=None)
    args = parser.parse_args()

    qmap = load_official_questions_from_parquet(args.questions_parquet)
    res = evaluate_answers_official_rubric(
        answers_jsonl=args.answers_file,
        questions_by_id=qmap,
        judge_model_id=args.judge_model,
        candidate_model_family=args.candidate_family,
        cache_path=args.cache_file,
        output_json=args.output_file,
    )
    print(json.dumps(res["overall"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
