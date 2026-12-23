"""Permanent regression tests for PR-1 (ECS-275..ECS-278): parity, pooling, parsing & gates."""

from __future__ import annotations

import io
import json
from datetime import date
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch
from uuid import uuid4

import pytest
import yaml

from context_scout.agents.domain_registry import DomainRegistry
from context_scout.agents.intent_router import decompose_query_facets
from context_scout.agents.scout_workflow import (
    LocalGemmaClient,
    ScoutWorkflow,
)
from context_scout.agents.workflow_pkg.cross_domain_coordinator import (
    FederatedScoutCoordinator,
)
from context_scout.agents.workflow_pkg.doc_brief_synthesizer import (
    BRIEF_SYNTHESIS_MAX_TOKENS,
)
from context_scout.agents.workflow_pkg.full_doc_mapreduce import (
    _anchor_quotes_to_chunks,
    _extract_json_object,
    format_reconstructed_full_docs_for_synthesis,
)
from context_scout.agents.workflow_pkg.models_and_parsing import _decode_gemma4_json
from context_scout.ast_engine.deterministic_slicer import DeterministicSlicer
from context_scout.db.repositories import (
    CalibratedRankedSearchHit,
    DocChunkRecord,
    InMemoryRLSRepository,
)
from context_scout.db.session import RLSConnectionManager
from context_scout.evals.enterprise_rag_bench.fast_loop_subsets import (
    CachedLayerAEntry,
    resolve_prompt_fed_doc_ids,
)
from context_scout.evals.enterprise_rag_bench.official_bench_exporter import (
    CrossFamilyMLXJudge,
    DeepSeekCrossFamilyJudge,
    OfficialEvalQuestion,
    evaluate_answers_official_rubric,
    export_onyx_answers_jsonl,
)
from context_scout.schemas.contracts import (
    AuthorityRules,
    DocCitationSpan,
    DomainKnowledgeBrief,
    DomainPackManifest,
    ImplementationContextPack,
    PrincipalContext,
    RoleType,
    parse_domain_knowledge_brief_json,
)


def _chunk(
    tenant_id: Any,
    doc_id: str,
    ordinal: int,
    content: str,
    *,
    domain_id: str = "bench_redwood_1k",
) -> DocChunkRecord:
    return DocChunkRecord(
        chunk_id=uuid4(),
        tenant_id=tenant_id,
        domain_id=domain_id,
        doc_id=doc_id,
        doc_title=f"Title {doc_id}",
        source_uri=f"bench://confluence/{doc_id}",
        market_scope=None,
        published_date=date(2025, 2, 11),
        authority_weight=1.0,
        section_heading=f"Sec {ordinal}",
        contextual_header=f"[confluence | {doc_id}]",
        verbatim_content=content,
        metadata_json={},
        allowed_scopes=["public_eng"],
        embedding=[0.2] * 8,
        source_type="confluence",
        chunk_ordinal=ordinal,
    )


def test_ecs275_parse_failure_is_not_cached_and_ignores_poisoned_entries(tmp_path: Path) -> None:
    """ECS-275: JSON parse failures never write (0, 0.0, 0) into judge cache."""
    cache_file = tmp_path / "judge_cache.json"
    q = OfficialEvalQuestion(
        question_id="q_parse",
        question="What is the SLA?",
        question_type="basic",
        gold_answer="99.95% uptime.",
        answer_facts=("99.95% uptime",),
        expected_doc_ids=("doc-1",),
        expected_abstain=False,
    )
    judge = CrossFamilyMLXJudge(cache_path=cache_file)
    with patch.object(judge, "_generate_json", return_value=None):
        res_fail = judge.judge_answer(question=q, candidate_answer="99.95% uptime.")
    assert res_fail == (0, 0.0, 0)
    assert judge._cache == {}
    assert not cache_file.exists()

    # Subsequent successful parse writes cache cleanly
    with patch.object(
        judge, "_generate_json", return_value={"correct": 1, "supported_fact_indices": [1]}
    ):
        res_ok = judge.judge_answer(question=q, candidate_answer="99.95% uptime.")
    assert res_ok == (1, 1.0, 1)
    assert len(judge._cache) == 1
    assert cache_file.is_file()


def test_ecs275_strips_inline_citations_and_excludes_empty_gold_from_extra_docs_avg(
    tmp_path: Path,
) -> None:
    """ECS-275: inline [chunk_id=...] / [doc_id=...] stripped; empty expected_doc_ids excluded."""
    answers_path = tmp_path / "answers.jsonl"
    export_onyx_answers_jsonl(
        [
            {
                "question_id": "q_gold",
                "answer": (
                    "Retention is 90 days [chunk_id=11111111-2222-3333-4444-555555555555] "
                    "[doc_id=doc-1]."
                ),
                "document_ids": ["doc-1", "doc-extra"],
                "abstained": False,
            },
            {
                "question_id": "q_hl",
                "answer": "High level overview [doc_id=doc-hl].",
                "document_ids": ["doc-hl"],
                "abstained": False,
            },
            {
                "question_id": "q_inf",
                "answer": "Could not find the specific mapping table [chunk_id=abc].",
                "document_ids": ["doc-inf-noise-1", "doc-inf-noise-2"],
                "abstained": False,
            },
        ],
        answers_path,
    )
    q_map = {
        "q_gold": OfficialEvalQuestion(
            question_id="q_gold",
            question="Retention?",
            question_type="basic",
            gold_answer="90 days.",
            answer_facts=("90 days",),
            expected_doc_ids=("doc-1",),
            expected_abstain=False,
        ),
        "q_hl": OfficialEvalQuestion(
            question_id="q_hl",
            question="Overview?",
            question_type="high_level",
            gold_answer="Overview.",
            answer_facts=("Overview",),
            expected_doc_ids=(),
            expected_abstain=False,
        ),
        "q_inf": OfficialEvalQuestion(
            question_id="q_inf",
            question="Missing?",
            question_type="info_not_found",
            gold_answer="Not found.",
            answer_facts=("Not found",),
            expected_doc_ids=(),
            expected_abstain=True,
        ),
    }
    seen_answers: list[str] = []

    def _stub_judge(_q: OfficialEvalQuestion, ans: str) -> tuple[int, float, int]:
        seen_answers.append(ans)
        return 1, 1.0, 1

    rep = evaluate_answers_official_rubric(
        answers_jsonl=answers_path,
        questions_by_id=q_map,
        judge_fn=_stub_judge,
        candidate_model_family="qwen38",
    )
    assert all("[chunk_id=" not in a and "[doc_id=" not in a for a in seen_answers)
    assert "Retention is 90 days." in seen_answers[0]
    # Only q_gold has expected_doc_ids (extra=1); q_hl and q_inf (empty expected_doc_ids) excluded!
    assert rep["overall"]["invalid_extra_docs_avg"] == 1.0
    assert rep["by_category"]["high_level"]["invalid_extra_docs_avg"] is None
    assert rep["by_category"]["info_not_found"]["invalid_extra_docs_avg"] is None
    assert rep["by_category"]["basic"]["invalid_extra_docs_avg"] == 1.0


def test_ecs275_onyx_2stage_rubric_evaluates_correctness_and_per_fact(tmp_path: Path) -> None:
    """ECS-275: onyx_2stage splits holistic correctness + per-fact calls & skips partial cache."""
    cache_file = tmp_path / "cache_2stage.json"
    q = OfficialEvalQuestion(
        question_id="q_2s",
        question="What are the two ports?",
        question_type="completeness",
        gold_answer="Port 5432 and port 6379.",
        answer_facts=("Port 5432", "Port 6379"),
        expected_doc_ids=("d1",),
        expected_abstain=False,
    )
    judge = CrossFamilyMLXJudge(cache_path=cache_file, rubric="onyx_2stage")
    calls: list[str] = []

    def _gen(prompt: str, *, max_tokens: int = 96) -> dict[str, Any] | None:
        _ = max_tokens
        calls.append(prompt)
        if "holistic answer correctness" in prompt:
            return {"correct": 1}
        if "Required Fact: Port 5432" in prompt:
            return {"supported": 1}
        return {"supported": 0}

    with patch.object(judge, "_generate_json", side_effect=_gen):
        correct, comp, sup = judge.judge_answer(
            question=q, candidate_answer="Only Port 5432 is open."
        )
    assert len(calls) == 3
    assert (correct, comp, sup) == (1, 0.5, 1)
    assert len(judge._cache) == 1

    # Partial Stage-2 parse failure must NOT write to cache
    q2 = OfficialEvalQuestion(
        question_id="q_2s_fail",
        question="Ports?",
        question_type="completeness",
        gold_answer="A and B.",
        answer_facts=("Fact A", "Fact B"),
        expected_doc_ids=("d1",),
        expected_abstain=False,
    )
    with patch.object(
        judge,
        "_generate_json",
        side_effect=[{"correct": 1}, {"supported": 1}, None],
    ):
        c2, comp2, sup2 = judge.judge_answer(question=q2, candidate_answer="Fact A.")
    assert (c2, comp2, sup2) == (1, 0.5, 1)
    assert len(judge._cache) == 1


def test_ecs275_deepseek_judge_opt_in_fail_closed_and_mocked_egress(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """ECS-275: registry egress stays false; DeepSeek judge fails closed & caps USD offline."""
    reg_path = Path(__file__).resolve().parents[1] / "config/model_registry.yaml"
    reg_data = yaml.safe_load(reg_path.read_text(encoding="utf-8"))
    assert reg_data["governance"]["allow_external_cloud_egress"] is False

    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    with pytest.raises(PermissionError, match="allow-external-judge-egress"):
        DeepSeekCrossFamilyJudge(allow_external_judge_egress=False)

    with pytest.raises(RuntimeError, match="DEEPSEEK_API_KEY"):
        DeepSeekCrossFamilyJudge(allow_external_judge_egress=True)

    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-test-mock-only")
    answers_path = tmp_path / "ans.jsonl"
    export_onyx_answers_jsonl(
        [{"question_id": "q1", "answer": "PostgreSQL 17", "document_ids": ["d1"]}],
        answers_path,
    )
    qmap = {
        "q1": OfficialEvalQuestion(
            question_id="q1",
            question="DB?",
            question_type="basic",
            gold_answer="PostgreSQL 17",
            answer_facts=("PostgreSQL 17",),
            expected_doc_ids=("d1",),
            expected_abstain=False,
        )
    }
    # Budget cap preflight failure
    with pytest.raises(RuntimeError, match="max-judge-usd"):
        evaluate_answers_official_rubric(
            answers_jsonl=answers_path,
            questions_by_id=qmap,
            judge_provider="deepseek",
            judge_model_id="deepseek-v4-pro",
            allow_external_judge_egress=True,
            max_judge_usd=0.000001,
            candidate_model_family="qwen38",
        )

    class _FakeResp(io.BytesIO):
        def __enter__(self) -> _FakeResp:
            return self

        def __exit__(self, *_a: object) -> None:
            return None

    def _fake_urlopen(req: Any, timeout: float = 45.0) -> _FakeResp:
        _ = (req, timeout)
        body = {
            "choices": [{"message": {"content": '{"correct": 1, "supported_fact_indices": [1]}'}}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 20},
        }
        return _FakeResp(json.dumps(body).encode("utf-8"))

    with patch(
        "context_scout.evals.enterprise_rag_bench.official_bench_exporter.urllib.request.urlopen",
        side_effect=_fake_urlopen,
    ):
        rep = evaluate_answers_official_rubric(
            answers_jsonl=answers_path,
            questions_by_id=qmap,
            judge_provider="deepseek",
            judge_model_id="deepseek-flash",
            rubric="compact",
            allow_external_judge_egress=True,
            max_judge_usd=1.40,
            candidate_model_family="qwen38",
        )
    assert rep["overall"]["overall_score"] == 1.0
    assert rep["judge_provider"] == "deepseek"
    assert rep["judge_cost_usd"] > 0.0 and rep["judge_cost_usd"] < 0.01


def test_ecs276_bench_db_loc_pool_flag_and_session_single_round_trip() -> None:
    """ECS-276: bench_db <= 90 LOC, hf_runner < 1050 LOC + pooled, session 1 SQL RT/tx."""
    root = Path(__file__).resolve().parents[1]
    bench_db_path = root / "src/context_scout/evals/enterprise_rag_bench/bench_db.py"
    hf_path = root / "src/context_scout/evals/enterprise_rag_bench/hf_runner.py"
    assert len(bench_db_path.read_text(encoding="utf-8").splitlines()) <= 90
    assert len(hf_path.read_text(encoding="utf-8").splitlines()) < 1050
    hf_src = hf_path.read_text(encoding="utf-8")
    assert "use_pool=False" not in hf_src
    assert "create_bench_rls_manager(bench_app_url, use_pool=True)" in hf_src

    executed: list[tuple[str, Any]] = []

    class _FakeConn:
        def execute(self, sql: str, params: Any = None) -> None:
            executed.append((sql, params))

    mgr = RLSConnectionManager("postgresql://scout_app_user@127.0.0.1:54330/context_scout_bench")
    principal = PrincipalContext(
        user_id="u", role=RoleType.ENGINEER, allowed_scopes=["public_eng"], tenant_id=uuid4()
    )
    mgr._apply_tx_session_guards(_FakeConn(), principal, enable_hnsw_iterative_scan=True)  # type: ignore[arg-type]
    assert len(executed) == 1
    assert "hnsw.iterative_scan" in executed[0][0]
    assert "hnsw.ef_search" in executed[0][0]
    assert "hnsw.max_scan_tuples" in executed[0][0]

    tid = uuid4()
    chunks = [_chunk(tid, f"d{i:02d}", 0, f"Body {i}") for i in range(15)]
    entry = CachedLayerAEntry("q", [c.doc_id for c in chunks], {}, chunks, False)
    assert len(resolve_prompt_fed_doc_ids(entry, multi_doc_mode=False) or []) == 10
    assert (
        len(
            resolve_prompt_fed_doc_ids(
                entry, multi_doc_mode=False, model_id="mlx-community/gemma-4-26b-a4b-it-4bit"
            )
            or []
        )
        == 10
    )


def test_ecs277_decodes_final_valid_json_and_preserves_multichunk_citations() -> None:
    """ECS-277: final JSON decoded; multi-chunk chunk_id preserved without cand_pool[0] fallback."""
    cit_sample = {
        "chunk_id": str(uuid4()),
        "doc_id": "d1",
        "doc_title": "Title d1",
        "source_uri": "bench://confluence/d1",
        "section_heading": "Sec 0",
        "verbatim_quote": "Final answer.",
    }
    noisy_raw = (
        '<|channel>thought\nExample {broken_json} and {"draft": true}\n<channel|>\n'
        + json.dumps(
            {
                "brief_title": "Final Brief",
                "domain_id": "d1",
                "executive_summary": "Final answer.",
                "core_findings_and_rules": ["Rule 1"],
                "domain_constraints_and_caveats": ["Caveat 1"],
                "known_risks_and_failure_modes": ["Risk 1"],
                "verified_citations": [cit_sample],
            }
        )
    )
    decoded = _decode_gemma4_json(noisy_raw)
    assert isinstance(decoded, dict) and decoded["brief_title"] == "Final Brief"
    brief, strict_ok = parse_domain_knowledge_brief_json(noisy_raw)
    assert strict_ok is True and brief is not None and brief.brief_title == "Final Brief"
    assert _extract_json_object('prefix {"a": 1} suffix {"a": 2}') == {"a": 2}

    tid = uuid4()
    c0 = _chunk(tid, "doc-multi", 0, "Header intro text for document alpha.")
    c1 = _chunk(tid, "doc-multi", 1, "Critical SLA target is 99.99% across EU regions.")
    formatted = format_reconstructed_full_docs_for_synthesis(
        [c0, c1], user_prompt="SLA target EU", doc_scores={"doc-multi": 0.95}
    )
    assert len(formatted) == 1
    assert f"[chunk_id={c1.chunk_id}]" in formatted[0]

    # LLM cites c0.chunk_id while quoting text from c1 -> must re-anchor to c1 with exact quote!
    wrong_cid_quote = "Critical SLA target is 99.99% across EU regions."
    hallucinated_quote = "Completely fabricated quote that does not exist anywhere in corpus."
    kb = DomainKnowledgeBrief(
        brief_title="SLA",
        domain_id="bench_redwood_1k",
        executive_summary="99.99%.",
        core_findings_and_rules=["99.99%."],
        domain_constraints_and_caveats=["None."],
        known_risks_and_failure_modes=["None."],
        verified_citations=[
            DocCitationSpan(
                chunk_id=str(c0.chunk_id),
                doc_id="doc-multi",
                doc_title=c0.doc_title,
                source_uri=c0.source_uri,
                section_heading="Sec 0",
                verbatim_quote=wrong_cid_quote,
            ),
            DocCitationSpan(
                chunk_id=str(c0.chunk_id),
                doc_id="doc-multi",
                doc_title=c0.doc_title,
                source_uri=c0.source_uri,
                section_heading="Sec 0",
                verbatim_quote=hallucinated_quote,
            ),
        ],
    )
    anchored = _anchor_quotes_to_chunks(
        kb=kb,
        all_chunks=[c0, c1],
        slicer=DeterministicSlicer(),
        extract_verified_citations_fn=LocalGemmaClient._extract_verified_doc_citations,
    )
    assert len(anchored) == 1
    assert anchored[0].chunk_id == str(c1.chunk_id)
    assert anchored[0].verbatim_quote == wrong_cid_quote


def test_ecs278_spi_and_http_brief_use_4096_with_repair_and_decouple_floor_failed() -> None:
    """ECS-278: SPI/HTTP use 4096 max_tokens + repair; floor_failed decoupled on live citations."""
    assert BRIEF_SYNTHESIS_MAX_TOKENS == 4096
    seen_tokens: list[int] = []
    valid_json = json.dumps(
        {
            "brief_title": "DB Policy",
            "domain_id": "bench_doc",
            "executive_summary": "PG17 FORCE RLS.",
            "core_findings_and_rules": ["FORCE RLS enabled."],
            "domain_constraints_and_caveats": ["Tenant header required."],
            "known_risks_and_failure_modes": ["None observed."],
            "sufficiency_verdict": "sufficient",
            "verified_citations": [
                {
                    "chunk_id": str(uuid4()),
                    "doc_id": "doc-db",
                    "doc_title": "DB Policy",
                    "source_uri": "bench://confluence/doc-db",
                    "section_heading": "Security",
                    "verbatim_quote": "PG17 FORCE RLS enabled.",
                }
            ],
        }
    )

    class _FakeSPI:
        def complete(self, **kwargs: Any) -> str:
            seen_tokens.append(int(kwargs["max_tokens"]))
            if len(seen_tokens) == 1:
                return '{"brief_title": "truncated'
            return valid_json

    client = LocalGemmaClient(offline_mode=False, use_live_mlx=False, llm_backend=_FakeSPI())  # type: ignore[arg-type]
    parsed = client._call_mlx_domain_knowledge_brief("prompt", "bench_doc")
    assert parsed is not None and parsed.brief_title == "DB Policy"
    assert seen_tokens == [4096, 4096]

    # HTTP path also uses 4096 + repair
    http_tokens: list[int] = []

    class _FakeResp(io.BytesIO):
        def __enter__(self) -> _FakeResp:
            return self

        def __exit__(self, *_a: object) -> None:
            return None

    def _fake_http(req: Any, timeout: float = 30.0) -> _FakeResp:
        _ = timeout
        payload = json.loads(req.data.decode("utf-8"))
        http_tokens.append(int(payload["max_tokens"]))
        content = '{"broken": ' if len(http_tokens) == 1 else valid_json
        return _FakeResp(
            json.dumps({"choices": [{"message": {"content": content}}]}).encode("utf-8")
        )

    http_client = LocalGemmaClient(offline_mode=False, use_live_mlx=False)
    with patch("urllib.request.urlopen", side_effect=_fake_http):
        parsed_http = http_client._call_mlx_domain_knowledge_brief("prompt", "bench_doc")
    assert parsed_http is not None and http_tokens == [4096, 4096]

    # Graph-1 and Federated floor_failed decoupling when live citations verify verbatim
    tid = uuid4()
    principal = PrincipalContext(
        user_id="u", role=RoleType.ENGINEER, allowed_scopes=["public_eng"], tenant_id=tid
    )
    quote = "PostgreSQL 17 enforces tenant isolation via FORCE ROW LEVEL SECURITY."
    ch = _chunk(tid, "doc-rls", 0, quote, domain_id="doc_dom")
    repo = InMemoryRLSRepository()
    repo.insert_doc_chunk(principal, ch)

    reg = DomainRegistry(Path("domains"))
    reg.load_all()
    reg.register(
        DomainPackManifest(
            domain_id="doc_dom",
            display_name="Doc Dom",
            base_model_id="google/gemma-4-26B-A4B-it",
            lora_adapter_id="adapter_doc_dom",
            lora_adapter_path="adapters/none",
            lora_enabled=False,
            mcp_read_tools_allowed=["list_visible_doc_chunks"],
            authority_rules=AuthorityRules(primary_truth_source="document"),
            output_contract="DomainKnowledgeBrief",
            default_scopes=["public_eng"],
        )
    )
    cit = DocCitationSpan(
        chunk_id=str(ch.chunk_id),
        doc_id=ch.doc_id,
        doc_title=ch.doc_title,
        source_uri=ch.source_uri,
        section_heading=ch.section_heading,
        verbatim_quote=quote,
    )
    live_kb = DomainKnowledgeBrief(
        brief_title="RLS",
        domain_id="doc_dom",
        executive_summary=quote,
        core_findings_and_rules=[quote],
        domain_constraints_and_caveats=["None."],
        known_risks_and_failure_modes=["None."],
        sufficiency_verdict="sufficient",
        verified_citations=[cit],
        synthesis_mode="live_base_gemma4_json",
    )

    wf = ScoutWorkflow(
        registry=reg,
        repo=repo,
        local_client=LocalGemmaClient(offline_mode=False, use_live_mlx=True),
    )
    low_hit = CalibratedRankedSearchHit(
        item_id=ch.chunk_id,
        qualified_name_or_title=ch.doc_title,
        normalized_rrf_score=0.01,
        trigram_rank=None,
        bm25_rank=None,
        vector_rank=1,
        calibrated_score=0.20,  # Below CALIBRATED_RELEVANCE_FLOOR (0.34)!
        domain_id="doc_dom",
    )
    with (
        patch.object(wf.local_client, "generate_domain_knowledge_brief", return_value=live_kb),
        patch(
            "context_scout.agents.workflow_pkg.graph1_phase_a_retrieval.BoundGraphRepository.search_visible_doc_chunks_calibrated",
            return_value=[ch],
        ),
        patch(
            "context_scout.agents.workflow_pkg.graph1_phase_a_retrieval._compute_effective_retrieval_scores",
            return_value=(None, 0.20),
        ),
    ):
        _ = low_hit
        pack = wf.run(
            user_prompt="How does PostgreSQL 17 enforce tenant isolation?",
            principal=principal,
            domain_id="doc_dom",
            pre_retrieved_chunks=[ch],
        )
    assert isinstance(pack, ImplementationContextPack)
    assert pack.is_abstention is False

    # Sibling check in FederatedScoutCoordinator / FederatedGateMixin
    coord = FederatedScoutCoordinator(
        registry=reg,
        repo=repo,
        local_client=LocalGemmaClient(offline_mode=False, use_live_mlx=True),
        research_domain_id="doc_dom",
        code_domain_id="doc_dom",
        federated_domain_id="doc_dom",
    )
    with (
        patch.object(coord.local_client, "generate_domain_knowledge_brief", return_value=live_kb),
        patch.object(
            coord,
            "_prepare_federated_routing",
            return_value={
                "dag_t0": 0.0,
                "fed_domain": "doc_dom",
                "fed_bound_repo": MagicMock(
                    list_visible_code_files=MagicMock(return_value=[]),
                    search_visible_doc_chunks=MagicMock(return_value=[ch]),
                ),
                "query_plan": decompose_query_facets("How does PG17 enforce tenant isolation?"),
                "s1_t0": 0.0,
                "s1_ms": 1,
                "s2_t0": 0.0,
                "s2_ms": 1,
                "probe_traces": [],
                "domain_results": {"doc_dom": {"max_calibrated_score": 0.20}},
                "selected_ids": ["doc_dom"],
                "doc_candidates": ["doc_dom"],
                "code_candidates": [],
                "top_is_code": False,
                "research_domain": "doc_dom",
                "code_domain": "doc_dom",
                "active_principal": principal,
                "doc_records_multi": [ch],
                "multi_hits": [low_hit],
            },
        ),
        patch(
            "context_scout.agents.workflow_pkg.cross_domain_coordinator._compute_effective_retrieval_scores",
            return_value=(None, 0.20),
        ),
    ):
        fed_pack = coord.run(
            user_prompt="How does PostgreSQL 17 enforce tenant isolation?",
            principal=principal,
            doc_chunks=[ch],
        )
    assert isinstance(fed_pack, ImplementationContextPack)
    assert fed_pack.is_abstention is False
