"""Regression tests for Bug B/D official scorer fixes, evaluator gold exclusion & fast loop."""

from __future__ import annotations

import hashlib
import inspect
import json
import re
from collections import Counter
from datetime import date
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch
from uuid import uuid4

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from context_scout.db.repositories import DocChunkRecord
from context_scout.evals.enterprise_rag_bench import hf_runner
from context_scout.evals.enterprise_rag_bench.evaluator import (
    BenchQueryCase,
    evaluate_layer_a_with_breakdown,
)
from context_scout.evals.enterprise_rag_bench.fast_loop_subsets import (
    ALIGNED_AGENTIC_MAX_CHUNKS,
    ALIGNED_AGENTIC_MAX_CHUNKS_TOTAL,
    ALIGNED_AGENTIC_TOP_DOCS,
    DEFAULT_EXPORT_DOC_MAX_WITH_SCORES,
    DEFAULT_LORA_ADAPTER_PATH,
    AgenticFailureTracker,
    CachedLayerAEntry,
    build_agentic_doc_retriever,
    extract_layer_b_pack_result,
    load_layer_a_retrieval_cache,
    normalize_lora_adapter_path,
    resolve_multi_doc_mode,
    resolve_retriever_doc_scores,
    run_bench_workflow_query,
    save_layer_a_retrieval_cache,
    select_disjoint_multihop_dev40,
    select_export_document_ids,
    select_stratified_erb_dev50,
)
from context_scout.evals.enterprise_rag_bench.official_bench_exporter import (
    DEFAULT_JUDGE_CANDIDATE_CHAR_LIMIT,
    DEFAULT_JUDGE_MAX_TOKENS,
    JUDGE_CACHE_VERSION,
    CrossFamilyMLXJudge,
    OfficialEvalQuestion,
    evaluate_answers_official_rubric,
    export_onyx_answers_jsonl,
)
from context_scout.schemas.contracts import (
    DocCitationSpan,
    DomainKnowledgeBrief,
    ImplementationContextPack,
    InsufficientContextDiagnostic,
    PreFlightValidationReport,
    PrincipalContext,
    RoleType,
)


def test_bug_b_info_not_found_routes_to_judge_while_pure_null_query_requires_abstention(
    tmp_path: Path,
) -> None:
    """Bug B: ERB info_not_found with helpful context invokes judge; pure null_query does not."""
    answers_path = tmp_path / "answers.jsonl"
    export_onyx_answers_jsonl(
        [
            {
                "question_id": "q_inf_caveated",
                "answer": (
                    "While Finance owns cost tag governance, the specific tag-to-GL mapping "
                    "table is not found in the available documents."
                ),
                "document_ids": ["doc-related-1"],
                "abstained": False,
            },
            {
                "question_id": "q_inf_fabricated",
                "answer": "The GL code for GPU tags is 4010-B.",
                "document_ids": ["doc-wrong-1", "doc-wrong-2"],
                "abstained": False,
            },
            {
                "question_id": "q_inf_abstained",
                "answer": "",
                "document_ids": [],
                "abstained": True,
            },
            {
                "question_id": "mh_null_wrong",
                "answer": "Acme Corp won the 2099 prize.",
                "document_ids": ["mh-doc-1"],
                "abstained": False,
            },
            {
                "question_id": "mh_null_explicit",
                "answer": "Insufficient information.",
                "document_ids": ["mh-doc-2"],
                "abstained": False,
            },
        ],
        answers_path,
    )

    q_map = {
        "q_inf_caveated": OfficialEvalQuestion(
            question_id="q_inf_caveated",
            question="What is the full tag-to-GL mapping table?",
            question_type="info_not_found",
            gold_answer=(
                "The answer must state that the mapping table is not found; "
                "helpful related context about Finance ownership may be included."
            ),
            answer_facts=("State that the tag-to-GL mapping table is not found.",),
            expected_doc_ids=(),
            expected_abstain=True,
        ),
        "q_inf_fabricated": OfficialEvalQuestion(
            question_id="q_inf_fabricated",
            question="What is the full tag-to-GL mapping table?",
            question_type="info_not_found",
            gold_answer="The answer must clearly mention the mapping table is not found.",
            answer_facts=("State that the mapping table is not found.",),
            expected_doc_ids=(),
            expected_abstain=True,
        ),
        "q_inf_abstained": OfficialEvalQuestion(
            question_id="q_inf_abstained",
            question="What is the CEO's private PIN?",
            question_type="info_not_found",
            gold_answer="Must state not found.",
            answer_facts=("Not found.",),
            expected_doc_ids=(),
            expected_abstain=True,
        ),
        "mh_null_wrong": OfficialEvalQuestion(
            question_id="mh_null_wrong",
            question="Who won the 2099 prize?",
            question_type="null_query",
            gold_answer="Insufficient information",
            answer_facts=(),
            expected_doc_ids=(),
            expected_abstain=True,
        ),
        "mh_null_explicit": OfficialEvalQuestion(
            question_id="mh_null_explicit",
            question="Who won the 2099 prize?",
            question_type="null_query",
            gold_answer="Insufficient information",
            answer_facts=(),
            expected_doc_ids=(),
            expected_abstain=True,
        ),
    }

    judged_qids: list[str] = []

    def _stub_judge(q: OfficialEvalQuestion, ans: str) -> tuple[int, float, int]:
        judged_qids.append(q.question_id)
        if "not found" in ans.lower():
            return 1, 1.0, 1
        return 0, 0.0, 0

    report = evaluate_answers_official_rubric(
        answers_jsonl=answers_path,
        questions_by_id=q_map,
        judge_fn=_stub_judge,
        judge_model_id="mlx-community/Qwen3-8B-4bit",
        candidate_model_family="gemma",
    )
    by_id = {row["question_id"]: row for row in report["per_question"]}

    assert judged_qids == ["q_inf_caveated", "q_inf_fabricated"]
    assert by_id["q_inf_caveated"]["correctness"] == 1
    assert by_id["q_inf_caveated"]["completeness"] == 1.0
    # Strict accounting (#31 #9): extra_docs = len(cand_docs) unconditionally on expected_abstain
    assert by_id["q_inf_caveated"]["invalid_extra_docs"] == 1
    assert by_id["q_inf_fabricated"]["correctness"] == 0
    assert by_id["q_inf_fabricated"]["invalid_extra_docs"] == 2
    assert by_id["q_inf_abstained"]["correctness"] == 1
    assert by_id["q_inf_abstained"]["invalid_extra_docs"] == 0
    assert by_id["mh_null_wrong"]["correctness"] == 0
    assert by_id["mh_null_explicit"]["correctness"] == 1


def test_bug_d_judge_max_tokens_512_char_limit_8000_v2_cache_key_and_abstain_rubric(
    tmp_path: Path,
) -> None:
    """Bug D: max_tokens=512, [:8000] answer slice, v2: cache key bypasses poisoned v1 entries."""
    sig = inspect.signature(CrossFamilyMLXJudge._generate_json)
    assert sig.parameters["max_tokens"].default == 512
    assert DEFAULT_JUDGE_MAX_TOKENS == 512
    assert DEFAULT_JUDGE_CANDIDATE_CHAR_LIMIT == 8000
    assert JUDGE_CACHE_VERSION == "v2"

    facts = tuple(f"Required fact number {i}" for i in range(1, 46))
    long_answer = ("A" * 4500) + " TAIL_MARKER_4500_PLUS_VERIFIED"
    q_many = OfficialEvalQuestion(
        question_id="qst_0441",
        question="List all 45 go/no-go gate items.",
        question_type="completeness",
        gold_answer="All 45 gate items.",
        answer_facts=facts,
        expected_doc_ids=("doc-1",),
        expected_abstain=False,
    )

    # Seed a poisoned legacy v1 (unprefixed) cache entry and prove v2 ignores it.
    v1_payload = json.dumps(
        {
            "qid": q_many.question_id,
            "q": q_many.question,
            "gold": q_many.gold_answer,
            "facts": list(facts),
            "cand": long_answer,
        },
        sort_keys=True,
    )
    v1_key = hashlib.sha256(f"mlx-community/Qwen3-8B-4bit:answer:{v1_payload}".encode()).hexdigest()
    cache_file = tmp_path / "judge_cache_qwen3_8b.json"
    cache_file.write_text(
        json.dumps({v1_key: {"correct": 0, "completeness": 0.0, "supported_count": 0}}),
        encoding="utf-8",
    )

    judge = CrossFamilyMLXJudge(cache_path=cache_file)
    captured: list[tuple[str, int]] = []

    def _fake_gen(prompt: str, *, max_tokens: int = DEFAULT_JUDGE_MAX_TOKENS) -> dict[str, Any]:
        captured.append((prompt, max_tokens))
        return {"correct": 1, "supported_fact_indices": list(range(1, 46))}

    with patch.object(judge, "_generate_json", side_effect=_fake_gen):
        correct, completeness, supported = judge.judge_answer(
            question=q_many, candidate_answer=long_answer
        )

    assert len(captured) == 1
    prompt_sent, max_tok_sent = captured[0]
    assert max_tok_sent == 512
    assert "TAIL_MARKER_4500_PLUS_VERIFIED" in prompt_sent
    assert correct == 1
    assert completeness == 1.0
    assert supported == 45

    saved_cache = json.loads(cache_file.read_text(encoding="utf-8"))
    v2_keys = [k for k in saved_cache if k.startswith("v2:")]
    assert len(v2_keys) == 1

    # Also verify unanswerable rubric note is injected when expected_abstain=True.
    q_inf = OfficialEvalQuestion(
        question_id="qst_0484",
        question="What is the exact GL mapping table?",
        question_type="info_not_found",
        gold_answer="Must state table is missing.",
        answer_facts=("State mapping table is missing.",),
        expected_doc_ids=(),
        expected_abstain=True,
    )
    captured_inf: list[str] = []

    def _fake_gen_inf(prompt: str, *, max_tokens: int = DEFAULT_JUDGE_MAX_TOKENS) -> dict[str, Any]:
        captured_inf.append(prompt)
        return {"correct": 1, "supported_fact_indices": [1]}

    with patch.object(judge, "_generate_json", side_effect=_fake_gen_inf):
        c_inf, comp_inf, _ = judge.judge_answer(
            question=q_inf,
            candidate_answer="Finance owns tags, but the specific mapping table is not found.",
        )
    assert c_inf == 1 and comp_inf == 1.0
    assert "Unanswerable / Missing-Info Question" in captured_inf[0]
    assert "falsely abstains" not in captured_inf[0]


def test_evaluator_excludes_empty_gold_high_level_from_recall_denominators() -> None:
    """evaluator.py: high_level (gold_doc_ids=()) reports None recall & 0 gold_bearing_queries."""
    principal = PrincipalContext(
        user_id="eval_u",
        role=RoleType.ENGINEER,
        allowed_scopes=["public_eng"],
        tenant_id=uuid4(),
    )
    cases = [
        BenchQueryCase(
            query_id="q_basic_1",
            category="basic",
            query="What is the upload limit?",
            gold_doc_ids=("doc-1",),
            query_embedding=[0.1] * 8,
            expected_abstain=False,
        ),
        BenchQueryCase(
            query_id="q_hl_1",
            category="high_level",
            query="What are the major departments?",
            gold_doc_ids=(),
            query_embedding=[0.1] * 8,
            expected_abstain=False,
        ),
        BenchQueryCase(
            query_id="q_hl_2",
            category="high_level",
            query="Describe the smart routing policy dimensions.",
            gold_doc_ids=(),
            query_embedding=[0.1] * 8,
            expected_abstain=False,
        ),
        BenchQueryCase(
            query_id="q_inf_1",
            category="info_not_found",
            query="Missing spec?",
            gold_doc_ids=(),
            query_embedding=[0.1] * 8,
            expected_abstain=True,
        ),
    ]

    def _agentic_stub(case: BenchQueryCase) -> tuple[list[str], float, int]:
        if case.expected_abstain:
            return [], 0.0, 0
        return ["doc-1", "doc-2"], 0.9, 0

    overall, by_cat = evaluate_layer_a_with_breakdown(
        conn_mgr=MagicMock(),
        pg_repo=MagicMock(),
        principal=principal,
        domain_id="bench_redwood_512k",
        cases=cases,
        agentic_retrieve_fn=_agentic_stub,
    )

    assert overall.total_queries == 4
    assert overall.gold_bearing_queries == 1
    assert overall.doc_recall_at_5 == 1.0
    assert overall.doc_recall_at_10 == 1.0
    assert overall.doc_recall_at_20 == 1.0
    assert overall.completeness_at_10 == 1.0
    assert overall.mrr == 1.0
    assert overall.ndcg_at_10 == 1.0

    hl = by_cat["high_level"]
    assert hl.total_queries == 2
    assert hl.gold_bearing_queries == 0
    assert hl.doc_recall_at_5 is None
    assert hl.doc_recall_at_10 is None
    assert hl.doc_recall_at_20 is None
    assert hl.completeness_at_10 is None
    assert hl.mrr is None
    assert hl.ndcg_at_10 is None
    assert hl.invalid_extra_docs_avg is None


def test_select_stratified_erb_dev50_zero_leakage_and_proportional_quotas(tmp_path: Path) -> None:
    """select_stratified_erb_dev50 produces exact 50-question 2-way stratified slice, 0 test."""
    counts = {
        "basic": 52,
        "completeness": 6,
        "conflicting_info": 6,
        "constrained": 9,
        "high_level": 3,
        "info_not_found": 6,
        "intra_document_reasoning": 12,
        "miscellaneous": 6,
        "project_related": 12,
        "semantic": 38,
    }
    sources = ["github", "confluence", "jira", "slack", "gmail"]
    dev_qs: list[dict[str, Any]] = []
    idx = 0
    for cat, n in sorted(counts.items()):
        for j in range(n):
            idx += 1
            dev_qs.append(
                {
                    "question_id": f"qst_{idx:04d}",
                    "question_type": cat,
                    "source_types": [sources[j % len(sources)]],
                }
            )
    test_ids = {f"qst_{i:04d}" for i in range(1001, 1351)}
    manifest_file = tmp_path / "split_manifest_erb_dev50.json"

    slice_a = select_stratified_erb_dev50(
        dev_qs, test_ids=test_ids, target_size=50, manifest_path=manifest_file
    )
    slice_b = select_stratified_erb_dev50(dev_qs, test_ids=test_ids, target_size=50)

    ids_a = [q["question_id"] for q in slice_a]
    ids_b = [q["question_id"] for q in slice_b]
    assert len(ids_a) == 50
    assert ids_a == ids_b
    assert ids_a == sorted(ids_a)
    assert set(ids_a).isdisjoint(test_ids)
    assert manifest_file.is_file()

    cat_counts = Counter(q["question_type"] for q in slice_a)
    assert dict(cat_counts) == {
        "basic": 17,
        "completeness": 2,
        "conflicting_info": 2,
        "constrained": 3,
        "high_level": 1,
        "info_not_found": 2,
        "intra_document_reasoning": 4,
        "miscellaneous": 2,
        "project_related": 4,
        "semantic": 13,
    }
    # Verify 2-way source diversity within basic (all 5 sources represented)
    basic_sources = {q["source_types"][0] for q in slice_a if q["question_type"] == "basic"}
    assert basic_sources == set(sources)

    # Leakage guard must raise if any dev item appears in test_ids
    with pytest.raises(ValueError, match="Data leakage detected"):
        select_stratified_erb_dev50(dev_qs, test_ids={ids_a[0]})


def test_select_disjoint_multihop_dev40_zero_overlap_and_persists_manifest(tmp_path: Path) -> None:
    """select_disjoint_multihop_dev40 draws 10/cat strictly outside holdout-160 & persists."""
    cats = ("inference_query", "comparison_query", "temporal_query", "null_query")
    all_qs: list[OfficialEvalQuestion] = []
    holdout_ids: set[str] = set()
    idx = 0
    for cat in cats:
        for j in range(60):
            qid = f"mh_{idx:04d}"
            idx += 1
            if j < 40:
                holdout_ids.add(qid)
            all_qs.append(
                OfficialEvalQuestion(
                    question_id=qid,
                    question=f"Query {qid}",
                    question_type=cat,
                    gold_answer="Insufficient information" if cat == "null_query" else "Yes",
                    answer_facts=() if cat == "null_query" else ("Yes",),
                    expected_doc_ids=() if cat == "null_query" else (f"doc_{qid}",),
                    expected_abstain=(cat == "null_query"),
                )
            )

    manifest_path = tmp_path / "split_manifest_multihop_dev40.json"
    dev40_a = select_disjoint_multihop_dev40(
        all_qs, holdout_ids, per_category=10, seed=42, manifest_path=manifest_path
    )
    dev40_b = select_disjoint_multihop_dev40(
        all_qs, holdout_ids, per_category=10, seed=42, manifest_path=manifest_path
    )

    ids_a = [q.question_id for q in dev40_a]
    ids_b = [q.question_id for q in dev40_b]
    assert len(ids_a) == 40
    assert ids_a == ids_b
    assert set(ids_a).isdisjoint(holdout_ids)
    assert dict(Counter(q.question_type for q in dev40_a)) == {cat: 10 for cat in cats}
    assert manifest_path.is_file()

    # Tampered manifest overlapping holdout must fail closed
    tampered = json.loads(manifest_path.read_text(encoding="utf-8"))
    tampered["selected_ids"][0] = next(iter(holdout_ids))
    manifest_path.write_text(json.dumps(tampered), encoding="utf-8")
    with pytest.raises(ValueError, match="overlaps holdout_160_ids"):
        select_disjoint_multihop_dev40(
            all_qs, holdout_ids, per_category=10, seed=42, manifest_path=manifest_path
        )


def test_document_ids_export_recovers_confident_evidence_and_zeros_abstentions() -> None:
    """document_ids includes verified citations + confident retrieved evidence, [] on abstain."""
    assert (
        select_export_document_ids(
            abstained=True,
            verified_citation_doc_ids=["doc-a"],
            supporting_doc_ids=["doc-a", "doc-b"],
            retriever_doc_scores={"doc-a": 0.95, "doc-b": 0.90},
        )
        == []
    )

    # LLM cited 0 UUIDs (or misquoted), yet retriever fed confident gold docs doc-1 & doc-2
    # while doc-noise is below calibrated relative/absolute floor.
    docs_with_scores = select_export_document_ids(
        abstained=False,
        verified_citation_doc_ids=[],
        supporting_doc_ids=["doc-1", "doc-2", "doc-noise", "doc-low"],
        retriever_doc_scores={"doc-1": 0.90, "doc-2": 0.72, "doc-noise": 0.25, "doc-low": 0.10},
    )
    assert docs_with_scores == ["doc-1", "doc-2"]

    # Option 1: multi_doc_mode=True supplements uncited docs >= 0.35 (preserving 0.40-0.65 2nd-hop)
    # up to max(len(verified), 6), while preserving >6 (up to 12) when LLM genuinely cites them!
    assert DEFAULT_EXPORT_DOC_MAX_WITH_SCORES == 12
    nine_doc_scores = {f"doc-{i}": round(0.80 - 0.05 * i, 2) for i in range(1, 10)}
    nine_doc_scores["doc-noise"] = 0.20
    docs_multi_supp = select_export_document_ids(
        abstained=False,
        verified_citation_doc_ids=["doc-2"],
        supporting_doc_ids=list(nine_doc_scores),
        retriever_doc_scores=nine_doc_scores,
        multi_doc_mode=True,
    )
    assert docs_multi_supp[0] == "doc-2" and len(docs_multi_supp) == 6
    assert "doc-6" in docs_multi_supp and "doc-noise" not in docs_multi_supp
    docs_eight_cited = select_export_document_ids(
        abstained=False,
        verified_citation_doc_ids=[f"doc-{i}" for i in range(1, 9)],
        supporting_doc_ids=list(nine_doc_scores),
        retriever_doc_scores=nine_doc_scores,
        multi_doc_mode=True,
    )
    assert len(docs_eight_cited) == 8 and "doc-noise" not in docs_eight_cited

    dense_scores = {"doc-1": 0.94, "doc-2": 0.92, "doc-3": 0.915, "doc-4": 0.912, "doc-5": 0.88}
    docs_focused = select_export_document_ids(
        abstained=False,
        verified_citation_doc_ids=["doc-2"],
        supporting_doc_ids=list(dense_scores),
        retriever_doc_scores=dense_scores,
        multi_doc_mode=False,
    )
    assert docs_focused == ["doc-2", "doc-1", "doc-3"]

    fourteen_scores = {f"d{i}": round(0.95 - 0.01 * i, 2) for i in range(14)}
    docs_capped_12 = select_export_document_ids(
        abstained=False,
        verified_citation_doc_ids=[],
        supporting_doc_ids=list(fourteen_scores),
        retriever_doc_scores=fourteen_scores,
    )
    assert len(docs_capped_12) == 12

    assert select_export_document_ids(
        abstained=False,
        verified_citation_doc_ids=["doc-2"],
        supporting_doc_ids=["doc-1", "doc-2", "doc-3", "doc-4"],
        retriever_doc_scores=None,
        multi_doc_mode=True,
    ) == ["doc-2", "doc-1", "doc-3"]
    assert select_export_document_ids(
        abstained=False,
        verified_citation_doc_ids=["doc-2"],
        supporting_doc_ids=["doc-1", "doc-2", "doc-3"],
        retriever_doc_scores=None,
        multi_doc_mode=False,
    ) == ["doc-2"]


def test_lora_defaults_disabled_alignment_constants_and_agentic_llm_forwarding() -> None:
    """Default LoRA is disabled 'adapters/none', Layer A/B params aligned, llm_complete_fn works."""
    assert DEFAULT_LORA_ADAPTER_PATH == "adapters/none"
    assert normalize_lora_adapter_path(None) == ("adapters/none", False)
    assert normalize_lora_adapter_path("") == ("adapters/none", False)
    assert normalize_lora_adapter_path("adapters/none") == ("adapters/none", False)
    assert normalize_lora_adapter_path("adapters/custom_v2") == ("adapters/custom_v2", True)
    assert ALIGNED_AGENTIC_TOP_DOCS == 20
    assert ALIGNED_AGENTIC_MAX_CHUNKS == 32
    assert ALIGNED_AGENTIC_MAX_CHUNKS_TOTAL == 32

    # Verify build_agentic_doc_retriever forwards llm_complete_fn when supported
    seen_kwargs: dict[str, Any] = {}

    class _FakeFutureRetriever:
        def __init__(
            self,
            *,
            repo: Any,
            reranker: Any = None,
            embed_fn: Any = None,
            max_hops: int = 3,
            llm_complete_fn: Any = None,
        ) -> None:
            seen_kwargs["llm_complete_fn"] = llm_complete_fn
            seen_kwargs["max_hops"] = max_hops

    fn = lambda prompt, max_tokens: "{}"  # noqa: E731
    with patch(
        "context_scout.agents.workflow_pkg.agentic_doc_retriever.AgenticDocRetriever",
        _FakeFutureRetriever,
    ):
        build_agentic_doc_retriever(repo=MagicMock(), llm_complete_fn=fn)
    assert seen_kwargs["llm_complete_fn"] is fn
    assert seen_kwargs["max_hops"] == 3


def test_layer_a_cache_enforces_rls_and_feeds_layer_b_pre_retrieved_chunks(
    tmp_path: Path,
) -> None:
    """Layer A->B cache enforces tenant/scope visibility and passes doc_chunks to workflow.run."""
    tenant_a = hf_runner.BENCH_TENANT_ID
    tenant_b = uuid4()
    principal = PrincipalContext(
        user_id="bench_layer_b",
        role=RoleType.ENGINEER,
        allowed_scopes=["public_eng", "public_docs"],
        tenant_id=tenant_a,
    )
    visible_chunk = _export_fixture_chunk(
        tenant_a, "d_visible", content="Retention is 90 days.", pub=date(2025, 3, 1)
    )
    restricted_chunk = _export_fixture_chunk(tenant_a, "d_secret", scopes=["exec_restricted"])
    other_tenant_chunk = _export_fixture_chunk(tenant_b, "d_other_tenant")

    cache_path = tmp_path / "reports" / "layer_a_chunks_1k_dev_fasttag.jsonl"
    save_layer_a_retrieval_cache(
        {
            "q1": CachedLayerAEntry(
                query_id="q1",
                ranked_doc_ids=["d_visible", "d_secret", "d_other_tenant"],
                doc_scores={"d_visible": 0.91, "d_secret": 0.88, "d_other_tenant": 0.85},
                chunks=[visible_chunk, restricted_chunk, other_tenant_chunk],
            )
        },
        cache_path,
    )
    loaded = load_layer_a_retrieval_cache(cache_path, principal=principal)
    assert [c.doc_id for c in loaded["q1"].chunks] == ["d_visible"]
    assert list(loaded["q1"].doc_scores) == ["d_visible"]

    # End-to-end check: run_layer_b_live_eval with reuse_layer_a_cache=True passes doc_chunks!
    q_path = tmp_path / "questions.parquet"
    d_path = tmp_path / "documents.parquet"
    pq.write_table(
        pa.table(
            {
                "question_id": ["q1"],
                "question_type": ["basic"],
                "source_types": [["confluence"]],
                "question": ["What is the retention window?"],
                "expected_doc_ids": [["d_visible"]],
                "gold_answer": ["Retention is 90 days."],
                "answer_facts": [["90 days"]],
            }
        ),
        q_path,
    )
    pq.write_table(
        pa.table(
            {
                "doc_id": ["d_visible"],
                "source_type": ["confluence"],
                "title": ["T"],
                "content": ["C"],
            }
        ),
        d_path,
    )
    hf_runner.load_and_lock_questions(q_path, tmp_path / "split_manifest_30_70.json")
    manifest = json.loads((tmp_path / "split_manifest_30_70.json").read_text(encoding="utf-8"))
    manifest["dev_ids"] = ["q1"]
    manifest["test_ids"] = []
    (tmp_path / "split_manifest_30_70.json").write_text(json.dumps(manifest), encoding="utf-8")

    cit = DocCitationSpan(
        chunk_id=str(visible_chunk.chunk_id),
        doc_id="d_visible",
        doc_title="Retention Policy",
        source_uri="bench://confluence/d_visible",
        section_heading="TTL",
        verbatim_quote="Retention is 90 days.",
    )
    pack = ImplementationContextPack(
        trace_id=str(uuid4()),
        domain_id="bench_redwood_1k",
        user_task="What is the retention window?",
        architectural_execution_plan=["Apply 90 days TTL."],
        is_abstention=False,
        local_tokens_consumed=10,
        pack_token_count=40,
        supporting_doc_citations=[cit],
        domain_knowledge_brief=DomainKnowledgeBrief(
            brief_title="Retention",
            domain_id="bench_redwood_1k",
            executive_summary="Retention is 90 days.",
            core_findings_and_rules=["Retention is 90 days."],
            domain_constraints_and_caveats=["None."],
            known_risks_and_failure_modes=["None."],
            verified_citations=[cit],
            synthesis_mode="live_base_gemma4_json",
        ),
        preflight_report=PreFlightValidationReport(
            passed=True, normalized_rrf_score=0.91, citations_verified_100_pct=True
        ),
    )

    fake_wf = MagicMock()
    fake_wf.run.return_value = pack
    with (
        patch.object(hf_runner, "download_enterprise_rag_bench", return_value=(q_path, d_path)),
        patch("context_scout.agents.scout_workflow.ScoutWorkflow", return_value=fake_wf),
        patch("context_scout.agents.scout_workflow.LocalGemmaClient"),
    ):
        summary = hf_runner.run_layer_b_live_eval(
            bench_app_url="postgresql://scout_app_user:pw@127.0.0.1:54330/context_scout_bench",
            cache_dir=tmp_path,
            scale="1k",
            split="dev",
            run_tag="fasttag",
            reuse_layer_a_cache=True,
        )

    assert summary["lora_adapter_path"] == "adapters/none"
    assert summary["lora_enabled"] is False
    assert summary["layer_a_cache_hits"] == 1
    call_kwargs = fake_wf.run.call_args.kwargs
    assert len(call_kwargs["pre_retrieved_chunks"]) == 1
    assert call_kwargs["pre_retrieved_chunks"][0].doc_id == "d_visible"
    assert call_kwargs["multi_doc_mode"] is False

    # Verify include_caveats=False strips boilerplate caveats & multi_doc_mode gates expansion
    pack_with_caveat = pack.model_copy(
        update={
            "domain_knowledge_brief": pack.domain_knowledge_brief.model_copy(
                update={"domain_constraints_and_caveats": ["DISTRACTOR_CAVEAT_SHOULD_OMIT"]}
            )
            if pack.domain_knowledge_brief is not None
            else None
        }
    )
    scores_m = {"d_visible": 0.91, "d_second_hop": 0.86, "d_third_hop": 0.80, "d_low_noise": 0.19}
    abstained_s, ans_s, docs_s, _ = extract_layer_b_pack_result(
        pack_with_caveat, retriever_doc_scores=scores_m, multi_doc_mode=False
    )
    assert abstained_s is False and docs_s == ["d_visible"]
    assert "DISTRACTOR_CAVEAT_SHOULD_OMIT" not in ans_s

    abstained_m, _ans_m, docs_m, _mode_m = extract_layer_b_pack_result(
        pack_with_caveat, retriever_doc_scores=scores_m, multi_doc_mode=True
    )
    assert abstained_m is False and docs_m == ["d_visible", "d_second_hop", "d_third_hop"]

    # Signature-safe multi_doc_mode forwarding in run_bench_workflow_query
    seen_mdm: list[bool | None] = []

    def _run_with_mdm(
        *,
        user_prompt: str,
        principal: Any,
        domain_id: str,
        pre_retrieved_chunks: Any = None,
        multi_doc_mode: bool | None = None,
    ) -> str:
        seen_mdm.append(multi_doc_mode)
        return "ok"

    def _run_no_mdm(
        *, user_prompt: str, principal: Any, domain_id: str, pre_retrieved_chunks: Any = None
    ) -> str:
        seen_mdm.append(None)
        return "ok"

    mdm_entry = CachedLayerAEntry("q1", ["d_visible"], {"d_visible": 0.9}, [visible_chunk], True)
    for wf_obj in (SimpleNamespace(run=_run_with_mdm), SimpleNamespace(run=_run_no_mdm)):
        run_bench_workflow_query(
            wf_obj, user_prompt="q", principal=principal, domain_id="d", cached_entry=mdm_entry
        )
    assert seen_mdm == [True, None]
    assert resolve_multi_doc_mode(pack, cached_entry=mdm_entry) is True

    # Extractive fallback brief with 12 mechanical citations must cap via retriever_doc_scores (<=4)
    cits_12 = [
        DocCitationSpan(
            chunk_id=str(uuid4()),
            doc_id=f"d_ext_{i}",
            doc_title=f"Doc {i}",
            source_uri=f"bench://doc/{i}",
            section_heading="Main",
            verbatim_quote="Retention is 90 days.",
        )
        for i in range(12)
    ]
    extractive_pack = pack.model_copy(
        update={
            "supporting_doc_citations": cits_12,
            "domain_knowledge_brief": pack.domain_knowledge_brief.model_copy(
                update={
                    "verified_citations": cits_12,
                    "synthesis_mode": "deterministic_extractive_fallback",
                }
            )
            if pack.domain_knowledge_brief is not None
            else None,
        }
    )
    scores_12 = {f"d_ext_{i}": round(0.95 - 0.05 * i, 2) for i in range(12)}
    abstained_ext, _ans_ext, docs_ext, mode_ext = extract_layer_b_pack_result(
        extractive_pack, retriever_doc_scores=scores_12
    )
    assert abstained_ext is False
    assert mode_ext == "deterministic_extractive_fallback"
    # threshold = max(0.35, 0.55 * 0.95) = 0.5225 -> keeps 9 high-confidence docs, prunes 3 tail
    assert docs_ext == [f"d_ext_{i}" for i in range(9)]

    # Also verify extract_layer_b_pack_result abstention contract directly
    abstained, ans, docs, mode = extract_layer_b_pack_result(
        InsufficientContextDiagnostic(
            trace_id=str(uuid4()),
            domain_id="bench_redwood_1k",
            reason="No evidence",
            paid_tokens_spent=0,
        )
    )
    assert abstained is True and ans == "" and docs == [] and mode == "abstained"


def test_seam_empty_pre_retrieved_chunks_skips_sql_and_multihop_wires_subquery_embed(
    tmp_path: Path,
) -> None:
    """Empty pre_retrieved_chunks=[] skips SQL; multihop_external_eval wires embed_fn & cache."""
    from context_scout.agents.domain_registry import DomainRegistry
    from context_scout.agents.scout_workflow import LocalGemmaClient, ScoutWorkflow
    from context_scout.schemas.contracts import AuthorityRules, DomainPackManifest

    tenant_id = hf_runner.BENCH_TENANT_ID
    principal = PrincipalContext(
        user_id="seam_u",
        role=RoleType.ENGINEER,
        allowed_scopes=["public_eng", "public_docs"],
        tenant_id=tenant_id,
    )
    sql_calls: list[str] = []

    class _NoSqlRepo:
        def list_visible_code_files(self, *args: Any, **kwargs: Any) -> list[Any]:
            return []

        def resolve_branch_overlay(self, *args: Any, **kwargs: Any) -> tuple[None, list[Any]]:
            return None, []

        def count_visible_doc_chunks(self, *args: Any, **kwargs: Any) -> tuple[int, int]:
            sql_calls.append("count")
            return 10, 0

        def search_visible_doc_chunks_calibrated(self, *args: Any, **kwargs: Any) -> Any:
            sql_calls.append("search_calibrated")
            raise AssertionError("Should not run calibrated SQL when pre_retrieved_chunks=[]")

        def search_visible_doc_chunks(self, *args: Any, **kwargs: Any) -> Any:
            sql_calls.append("search_visible")
            raise AssertionError("Should not run fallback SQL when pre_retrieved_chunks=[]")

        def search_doc_chunks_hybrid_rrf(self, *args: Any, **kwargs: Any) -> Any:
            sql_calls.append("hybrid_rrf")
            raise AssertionError("Should not run hybrid_rrf when pre_retrieved_chunks=[]")

        def search_doc_chunks_lexical_exact(self, *args: Any, **kwargs: Any) -> Any:
            sql_calls.append("lexical_exact")
            raise AssertionError("Should not run lexical_exact when pre_retrieved_chunks=[]")

    reg = DomainRegistry(Path("domains"))
    reg.load_all()
    reg.register(
        DomainPackManifest(
            domain_id="bench_seam_doc",
            display_name="Seam Doc",
            base_model_id="google/gemma-4-26B-A4B-it",
            lora_adapter_id="adapter_seam",
            lora_adapter_path="adapters/none",
            lora_enabled=False,
            mcp_read_tools_allowed=["list_visible_doc_chunks"],
            authority_rules=AuthorityRules(primary_truth_source="document"),
            output_contract="DomainKnowledgeBrief",
            default_scopes=["public_eng", "public_docs"],
        )
    )
    wf = ScoutWorkflow(
        registry=reg,
        repo=_NoSqlRepo(),
        local_client=LocalGemmaClient(offline_mode=True, use_live_mlx=False),
    )
    empty_res = wf.run(
        user_prompt="What is the missing migration window?",
        principal=principal,
        domain_id="bench_seam_doc",
        pre_retrieved_chunks=[],
    )
    assert isinstance(empty_res, InsufficientContextDiagnostic)
    assert sql_calls == []

    # Verify multihop_external_eval forwards embed_fn & routes pre_retrieved_chunks + multi_doc_mode
    mh_src = (
        Path(__file__).resolve().parents[1] / "src/context_scout/evals/multihop_external_eval.py"
    ).read_text(encoding="utf-8")
    assert "embed_fn=" in mh_src and "run_bench_workflow_query(" in mh_src


def test_qualification_cli_fast_loop_flags_no_password_literals_and_fail_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """CLI has 0 hardcoded passwords, fails closed when DB URLs unset, & parses fast-loop flags."""
    import scripts.run_enterprise_scale_qualification as cli

    cli_src = (
        Path(__file__).resolve().parents[1] / "scripts/run_enterprise_scale_qualification.py"
    ).read_text(encoding="utf-8")
    assert "postgres_local_admin_pw" not in cli_src
    assert "scout_app_pw" not in cli_src
    assert not re.search(r"postgresql://[^:\s]+:[^@\s]+@", cli_src)

    # Fail-closed when env vars and .env are unset (and never falls back to SCOUT_DB_*)
    for k in (
        "SCOUT_BENCH_DB_ADMIN_URL",
        "SCOUT_BENCH_DB_APP_URL",
        "SCOUT_DB_ADMIN_URL",
        "SCOUT_DB_APP_URL",
    ):
        monkeypatch.delenv(k, raising=False)
    with pytest.raises(cli.BenchmarkDatabaseConfigError, match="SCOUT_BENCH_DB_APP_URL"):
        cli.resolve_bench_db_url(
            None,
            env_var="SCOUT_BENCH_DB_APP_URL",
            cli_flag="--bench-app-url",
            env_file=tmp_path / "nonexistent.env",
        )

    with (
        patch.object(cli, "run_oracle_and_layer_a", return_value={"ok": True}) as mock_a,
        patch.object(cli, "run_layer_b_live_eval", return_value={"ok": True}) as mock_b,
        patch.object(cli, "ingest_enterprise_rag_bench", return_value={"ok": True}),
    ):
        rc = cli.main(
            [
                "run-all",
                "--scale",
                "512k",
                "--split",
                "dev",
                "--subset",
                "dev50",
                "--skip-oracle",
                "--agentic-llm",
                "--with-layer-b",
                "--reuse-layer-a-cache",
                "--run-tag",
                "gear2_fast",
                "--bench-admin-url",
                "postgresql://admin@127.0.0.1:54330/context_scout_bench",
                "--bench-app-url",
                "postgresql://scout_app_user@127.0.0.1:54330/context_scout_bench",
                "--cache-dir",
                str(tmp_path),
            ]
        )
    assert rc == 0
    assert mock_a.call_args.kwargs["subset"] == "dev50"
    assert mock_a.call_args.kwargs["use_agentic_retriever"] is True
    assert mock_a.call_args.kwargs["use_agentic_llm"] is True
    assert mock_b.call_args.kwargs["subset"] == "dev50"
    assert mock_b.call_args.kwargs["reuse_layer_a_cache"] is True
    assert mock_b.call_args.kwargs["lora_adapter_path"] == "adapters/none"

    with pytest.raises(ValueError, match="subset='dev50' is only valid for split='dev'"):
        hf_runner.run_oracle_and_layer_a(
            bench_app_url="postgresql://scout_app_user@127.0.0.1:54330/context_scout_bench",
            cache_dir=tmp_path,
            scale="512k",
            split="test",
            subset="dev50",
        )


def test_pack_retriever_doc_scores_seam_and_agentic_failure_counter_tracking() -> None:
    """#31 #10 & #5: reads retriever_doc_scores from pack/brief first & tracks failure counters."""
    cached = CachedLayerAEntry(
        query_id="q1", ranked_doc_ids=["d_cache"], doc_scores={"d_cache": 0.7}, chunks=[]
    )
    stale_client = SimpleNamespace(_last_doc_scores={"d_stale": 0.99})

    # 1. Pack-level retriever_doc_scores takes top priority
    pack_with_scores = SimpleNamespace(
        retriever_doc_scores={"d_pack": 0.91},
        domain_knowledge_brief=SimpleNamespace(retriever_doc_scores={"d_brief": 0.85}),
    )
    assert resolve_retriever_doc_scores(
        pack_with_scores, cached_entry=cached, local_client=stale_client
    ) == {"d_pack": 0.91}

    # 2. Brief-level retriever_doc_scores is checked before cache or legacy client
    pack_brief_scores = SimpleNamespace(
        retriever_doc_scores={},
        domain_knowledge_brief=SimpleNamespace(retriever_doc_scores={"d_brief": 0.88}),
    )
    assert resolve_retriever_doc_scores(
        pack_brief_scores, cached_entry=cached, local_client=stale_client
    ) == {"d_brief": 0.88}

    # 3. Skipped-synthesis pack (brief=None, no pack scores, no cache) NEVER reads stale client!
    pack_no_brief = SimpleNamespace(retriever_doc_scores={}, domain_knowledge_brief=None)
    assert (
        resolve_retriever_doc_scores(pack_no_brief, cached_entry=None, local_client=stale_client)
        is None
    )

    # 4. AgenticFailureTracker records planner/gap/reranker failures cleanly
    tracker = AgenticFailureTracker()
    tracker.record(SimpleNamespace(planner_failures=1, gap_failures=2, reranker_failures=0))
    tracker.record(SimpleNamespace(planner_failures=0, reranker_failures=1))
    assert tracker.to_dict() == {
        "planner_failures": 1,
        "gap_failures": 2,
        "reranker_failures": 1,
        "total_failures": 4,
        "multi_doc_mode_queries": 0,
    }


def test_owned_eval_modules_respect_loc_limits() -> None:
    """All owned Python files stay <= 1,200 LOC and hf_runner.py stays < 1,050 LOC."""
    root = Path(__file__).resolve().parents[1]
    files = [
        root / "src/context_scout/evals/enterprise_rag_bench/official_bench_exporter.py",
        root / "src/context_scout/evals/enterprise_rag_bench/evaluator.py",
        root / "src/context_scout/evals/enterprise_rag_bench/hf_runner.py",
        root / "src/context_scout/evals/enterprise_rag_bench/fast_loop_subsets.py",
        root / "src/context_scout/evals/multihop_external_eval.py",
        root / "scripts/run_enterprise_scale_qualification.py",
        Path(__file__).resolve(),
    ]
    for path in files:
        loc = len(path.read_text(encoding="utf-8").splitlines())
        assert loc <= 1200, f"{path} exceeded 1,200 LOC ({loc})"
        if path.name == "hf_runner.py":
            assert loc < 1050, f"hf_runner.py exceeded 1,050 LOC ({loc})"


def _export_fixture_chunk(
    tenant_id: Any,
    doc_id: str,
    ordinal: int = 0,
    *,
    content: str | None = None,
    scopes: list[str] | None = None,
    pub: date | None = None,
) -> DocChunkRecord:
    return DocChunkRecord(
        chunk_id=uuid4(),
        tenant_id=tenant_id,
        domain_id="bench_redwood_1k",
        doc_id=doc_id,
        doc_title=f"Title {doc_id}",
        source_uri=f"bench://confluence/{doc_id}",
        market_scope=None,
        published_date=pub,
        authority_weight=1.0,
        section_heading="S",
        contextual_header="",
        verbatim_content=content or f"Content for {doc_id}.",
        metadata_json={},
        allowed_scopes=scopes or ["public_eng"],
        embedding=[0.1] * 8,
        chunk_ordinal=ordinal,
    )


def test_layer_a_cache_persists_multi_doc_mode_and_tracker_counts_it(tmp_path: Path) -> None:
    """multi_doc_mode survives the Layer A cache roundtrip and is counted in Layer A telemetry."""
    tenant = hf_runner.BENCH_TENANT_ID
    principal = PrincipalContext(
        user_id="u",
        role=RoleType.ENGINEER,
        allowed_scopes=["public_eng"],
        tenant_id=tenant,
    )
    path = tmp_path / "cache.jsonl"
    save_layer_a_retrieval_cache(
        {
            "q_multi": CachedLayerAEntry(
                query_id="q_multi",
                ranked_doc_ids=["d1"],
                doc_scores={"d1": 0.9},
                chunks=[_export_fixture_chunk(tenant, "d1")],
                multi_doc_mode=True,
            ),
            "q_single": CachedLayerAEntry(
                query_id="q_single",
                ranked_doc_ids=["d2"],
                doc_scores={"d2": 0.9},
                chunks=[_export_fixture_chunk(tenant, "d2")],
            ),
        },
        path,
    )
    loaded = load_layer_a_retrieval_cache(path, principal=principal)
    assert loaded["q_multi"].multi_doc_mode is True
    assert loaded["q_single"].multi_doc_mode is False

    tracker = AgenticFailureTracker()
    tracker.record(SimpleNamespace(multi_doc_mode=True))
    tracker.record(SimpleNamespace(multi_doc_mode=False))
    assert tracker.to_dict()["multi_doc_mode_queries"] == 1


def test_cold_and_cache_paths_export_identical_document_ids(tmp_path: Path) -> None:
    """Cache-reuse and cold paths must export the same document_ids for the same retrieval."""
    from context_scout.agents.workflow_pkg.agentic_doc_retriever import AgenticRetrievalResult
    from context_scout.agents.workflow_pkg.local_gemma_client import LocalGemmaClient
    from context_scout.db.repositories import InMemoryRLSRepository

    tenant = hf_runner.BENCH_TENANT_ID
    principal = PrincipalContext(
        user_id="u",
        role=RoleType.ENGINEER,
        allowed_scopes=["public_eng"],
        tenant_id=tenant,
    )
    fed = [_export_fixture_chunk(tenant, f"d{i}") for i in range(3)]
    retrieved = AgenticRetrievalResult(
        chunks=fed,
        ranked_doc_ids=["d0", "d1", "d2", "d_unfed"],
        doc_scores={"d0": 0.95, "d1": 0.90, "d2": 0.80, "d_unfed": 0.99},
    )

    class _HybridStubRepo(InMemoryRLSRepository):
        def search_doc_chunks_hybrid_rrf(self, *_a: Any, **_k: Any) -> list[Any]:
            return []

        def search_doc_chunks_lexical_exact(self, *_a: Any, **_k: Any) -> list[Any]:
            return []

    repo = _HybridStubRepo()
    for ch in fed:
        repo.insert_doc_chunk(principal, ch)

    client = LocalGemmaClient(offline_mode=True, use_live_mlx=False)
    with patch(
        "context_scout.agents.workflow_pkg.agentic_doc_retriever.AgenticDocRetriever.retrieve",
        return_value=retrieved,
    ):
        client._cached_query_embedder = SimpleNamespace(embed_query=lambda _t: [0.1] * 8)
        cold_kb = client.generate_domain_knowledge_brief(
            user_prompt="Content for d0?",
            domain_id="bench_redwood_1k",
            repo=repo,
            principal=principal,
            embed_fn=lambda _t: [0.1] * 8,
        )
    assert cold_kb is not None
    assert "d_unfed" not in cold_kb.retriever_doc_scores

    cits = [
        DocCitationSpan(
            chunk_id=str(fed[0].chunk_id),
            doc_id="d0",
            doc_title="Title d0",
            source_uri="bench://confluence/d0",
            section_heading="S",
            verbatim_quote="Content for d0.",
        )
    ]
    pack = ImplementationContextPack(
        trace_id=str(uuid4()),
        domain_id="bench_redwood_1k",
        user_task="q",
        architectural_execution_plan=["p"],
        is_abstention=False,
        local_tokens_consumed=1,
        pack_token_count=1,
        supporting_doc_citations=cits,
        domain_knowledge_brief=DomainKnowledgeBrief(
            brief_title="B",
            domain_id="bench_redwood_1k",
            executive_summary="E",
            core_findings_and_rules=["F"],
            domain_constraints_and_caveats=["C"],
            known_risks_and_failure_modes=["R"],
            verified_citations=cits,
            synthesis_mode="live_base_gemma4_json",
        ),
        preflight_report=PreFlightValidationReport(
            passed=True, normalized_rrf_score=0.9, citations_verified_100_pct=True
        ),
    )

    cache_path = tmp_path / "c.jsonl"
    save_layer_a_retrieval_cache(
        {
            "q": CachedLayerAEntry(
                "q", list(retrieved.ranked_doc_ids), dict(retrieved.doc_scores), fed
            )
        },
        cache_path,
    )
    entry = load_layer_a_retrieval_cache(cache_path, principal=principal)["q"]
    cold = extract_layer_b_pack_result(
        pack, retriever_doc_scores=dict(cold_kb.retriever_doc_scores), prompt_fed_doc_ids=None
    )
    warm = extract_layer_b_pack_result(
        pack,
        retriever_doc_scores=entry.doc_scores,
        prompt_fed_doc_ids=[c.doc_id for c in entry.chunks],
    )
    assert cold[2] == warm[2] and "d_unfed" not in warm[2] and warm[2][0] == "d0"
