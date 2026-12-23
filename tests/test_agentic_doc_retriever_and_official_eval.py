"""Regression tests for AgenticDocRetriever, PG17 FORCE RLS tools & official eval."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

import psycopg
import pytest

from context_scout.agents.workflow_pkg.agentic_doc_retriever import (
    AgenticDocRetriever,
    extract_cross_doc_references,
    extract_effective_doc_date,
)
from context_scout.agents.workflow_pkg.local_gemma_client import LocalGemmaClient
from context_scout.config import ScoutSettings
from context_scout.db.repositories import (
    DocChunkRecord,
    InMemoryRLSRepository,
    PostgresRLSRepository,
)
from context_scout.db.session import RLSConnectionManager
from context_scout.evals.enterprise_rag_bench.official_bench_exporter import (
    OfficialEvalQuestion,
    evaluate_answers_official_rubric,
    export_onyx_answers_jsonl,
    validate_cross_family_judge,
)
from context_scout.schemas.contracts import PrincipalContext, RoleType


def test_cross_family_judge_rejects_same_family_and_exports_onyx_jsonl(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="Circular self-judging forbidden"):
        validate_cross_family_judge(
            judge_model_id="google/gemma-4-26B-A4B-it",
            candidate_model_family="gemma",
        )
    validate_cross_family_judge(
        judge_model_id="mlx-community/Qwen3-8B-4bit",
        candidate_model_family="gemma",
    )

    out_file = tmp_path / "answers.jsonl"
    export_onyx_answers_jsonl(
        [
            {
                "question_id": "q1",
                "answer": "PostgreSQL 17 FORCE RLS is active.",
                "document_ids": ["doc-a", "doc-a", "doc-b"],
                "abstained": False,
            },
            {
                "question_id": "q2",
                "answer": "anything",
                "document_ids": ["doc-c"],
                "abstained": True,
            },
        ],
        out_file,
    )
    lines = [json.loads(line) for line in out_file.read_text(encoding="utf-8").splitlines()]
    assert lines[0] == {
        "question_id": "q1",
        "answer": "PostgreSQL 17 FORCE RLS is active.",
        "document_ids": ["doc-a", "doc-b"],
    }
    assert lines[1]["document_ids"] == []
    assert "could not find sufficient information" in lines[1]["answer"].lower()

    q_map = {
        "q1": OfficialEvalQuestion(
            question_id="q1",
            question="What RLS mode is active?",
            question_type="factual",
            gold_answer="PostgreSQL 17 FORCE RLS.",
            answer_facts=("PostgreSQL 17", "FORCE RLS"),
            expected_doc_ids=("doc-a", "doc-b"),
            expected_abstain=False,
        ),
        "q2": OfficialEvalQuestion(
            question_id="q2",
            question="Unanswerable?",
            question_type="info_not_found",
            gold_answer="",
            answer_facts=(),
            expected_doc_ids=(),
            expected_abstain=True,
        ),
    }
    report = evaluate_answers_official_rubric(
        answers_jsonl=out_file,
        questions_by_id=q_map,
        judge_fn=lambda q, ans: (1, 1.0, len(q.answer_facts)),
        judge_model_id="mlx-community/Qwen3-8B-4bit",
        candidate_model_family="gemma",
    )
    assert report["overall"]["overall_score"] == 1.0
    assert report["overall"]["doc_recall"] == 1.0
    assert report["overall"]["invalid_extra_docs_avg"] == 0.0


def test_date_and_cross_doc_ref_extraction_and_hop2_chasing() -> None:
    repo = InMemoryRLSRepository()
    tenant_id = uuid4()
    principal = PrincipalContext(
        user_id="tester",
        role=RoleType.ENGINEER,
        allowed_scopes=["public_eng"],
        tenant_id=tenant_id,
    )
    c1 = DocChunkRecord(
        chunk_id=uuid4(),
        tenant_id=tenant_id,
        domain_id="d1",
        doc_id="slack-thread-1",
        doc_title="eng-alerts thread",
        source_uri="slack://eng-alerts/1",
        market_scope=None,
        published_date=None,
        authority_weight=1.0,
        section_heading="msg 1",
        contextual_header="[slack | 2025-02-10]",
        verbatim_content="Rollout paused due to ENG-421 latency spike in EU.",
        metadata_json={"created_at": "2025-02-10T12:00:00Z"},
        allowed_scopes=["public_eng"],
        embedding=[0.1] * 768,
        source_type="slack",
        chunk_ordinal=0,
    )
    c2 = DocChunkRecord(
        chunk_id=uuid4(),
        tenant_id=tenant_id,
        domain_id="d1",
        doc_id="slack-thread-1",
        doc_title="eng-alerts thread",
        source_uri="slack://eng-alerts/1",
        market_scope=None,
        published_date=None,
        authority_weight=1.0,
        section_heading="msg 2",
        contextual_header="[slack | 2025-02-10]",
        verbatim_content="See Jira ENG-421 for root cause and mitigation.",
        metadata_json={"created_at": "2025-02-10T12:05:00Z"},
        allowed_scopes=["public_eng"],
        embedding=[0.1] * 768,
        source_type="slack",
        chunk_ordinal=1,
    )
    c_jira = DocChunkRecord(
        chunk_id=uuid4(),
        tenant_id=tenant_id,
        domain_id="d1",
        doc_id="jira-eng-421",
        doc_title="ENG-421 Root Cause",
        source_uri="jira://ENG-421",
        market_scope=None,
        published_date=date(2025, 2, 11),
        authority_weight=1.3,
        section_heading="Resolution",
        contextual_header="[jira | ENG-421]",
        verbatim_content="ENG-421 fixed by increasing connection pool timeout to 300ms.",
        metadata_json={},
        allowed_scopes=["public_eng"],
        embedding=[0.05] * 768,
        source_type="jira",
        chunk_ordinal=0,
    )
    for ch in (c1, c2, c_jira):
        repo.insert_doc_chunk(principal, ch)

    assert extract_effective_doc_date(c1) == date(2025, 2, 10)
    refs = extract_cross_doc_references([c2])
    assert "ENG-421" in refs.issue_keys

    ret = AgenticDocRetriever(repo=repo, reranker=None, embed_fn=None, max_hops=3)
    res = ret.retrieve(
        principal=principal,
        domain_id="d1",
        query="Why was the EU rollout paused and what fixed it?",
        query_embedding=[0.1] * 768,
        top_docs=5,
    )
    assert res.hops_used >= 2
    assert "jira-eng-421" in res.ranked_doc_ids
    assert "ENG-421" in res.cross_refs_followed


def test_doc_brief_synthesizer_json_repair_retry_recovers_truncated_thought() -> None:
    repo = InMemoryRLSRepository()
    tenant_id = uuid4()
    principal = PrincipalContext(
        user_id="synth_test",
        role=RoleType.ENGINEER,
        allowed_scopes=["public_eng"],
        tenant_id=tenant_id,
    )
    ch = DocChunkRecord(
        chunk_id=uuid4(),
        tenant_id=tenant_id,
        domain_id="enterprise_docs_scout",
        doc_id="doc-policy-1",
        doc_title="Retention Policy",
        source_uri="confluence://retention",
        market_scope=None,
        published_date=date(2025, 3, 1),
        authority_weight=1.2,
        section_heading="Rules",
        contextual_header="[confluence | 2025-03-01]",
        verbatim_content="Audit logs must be retained for 365 days in immutable storage.",
        metadata_json={},
        allowed_scopes=["public_eng"],
        embedding=[0.2] * 768,
        source_type="confluence",
        chunk_ordinal=0,
    )
    repo.insert_doc_chunk(principal, ch)

    calls: list[int] = []

    def _fake_mlx(self_obj: object, prompt: str, **kwargs: object) -> str:
        calls.append(1)
        if len(calls) == 1:
            return "<thought>Long truncated reasoning without closing JSON..."
        return json.dumps(
            {
                "brief_title": "Audit Log Retention Policy",
                "executive_summary": "Audit logs are retained for 365 days.",
                "core_findings_and_rules": [
                    "Audit logs must be retained for 365 days in immutable storage."
                ],
                "sufficiency_verdict": "sufficient",
                "missing_aspects": [],
                "verified_citations": [
                    {
                        "chunk_id": str(ch.chunk_id),
                        "doc_id": ch.doc_id,
                        "doc_title": ch.doc_title,
                        "source_uri": ch.source_uri,
                        "verbatim_quote": (
                            "Audit logs must be retained for 365 days in immutable storage."
                        ),
                        "char_start": 0,
                        "char_end": 64,
                    }
                ],
            }
        )

    client = LocalGemmaClient(offline_mode=False, use_live_mlx=True)
    with patch.object(LocalGemmaClient, "_call_in_process_mlx", _fake_mlx):
        kb = client.generate_domain_knowledge_brief(
            user_prompt="How long must audit logs be retained?",
            domain_id="enterprise_docs_scout",
            repo=repo,
            principal=principal,
            pre_retrieved_chunks=[ch],
        )
    assert len(calls) == 2
    assert kb is not None
    assert "365 days" in kb.executive_summary


@pytest.mark.postgres
def test_pg17_window_hydration_force_rls_negative_control_and_lexical_exact() -> None:
    settings = ScoutSettings()
    with psycopg.connect(settings.db_admin_url, connect_timeout=2) as chk:
        chk.execute("SELECT 1;")

    tenant_a = uuid4()
    tenant_b = uuid4()
    domain_id = f"test_agentic_{uuid4().hex[:10]}"
    admin_p_a = PrincipalContext(
        user_id="ingest_a",
        role=RoleType.ENGINEER,
        allowed_scopes=["public_eng", "exec_restricted", "system:connector_ingest"],
        tenant_id=tenant_a,
    )
    admin_p_b = PrincipalContext(
        user_id="ingest_b",
        role=RoleType.ENGINEER,
        allowed_scopes=["public_eng", "system:connector_ingest"],
        tenant_id=tenant_b,
    )
    caller_a = PrincipalContext(
        user_id="caller_a",
        role=RoleType.ENGINEER,
        allowed_scopes=["public_eng"],
        tenant_id=tenant_a,
    )
    mgr = RLSConnectionManager(settings.db_app_url, use_pool=False)
    repo = PostgresRLSRepository()

    c_pub0 = DocChunkRecord(
        chunk_id=uuid4(),
        tenant_id=tenant_a,
        domain_id=domain_id,
        doc_id="thread-100",
        doc_title="Release Sync",
        source_uri="slack://release/100",
        market_scope=None,
        published_date=date(2025, 1, 10),
        authority_weight=1.0,
        section_heading="msg 0",
        contextual_header="[slack | Release Sync]",
        verbatim_content="Deployment checklist item 1: freeze schema.",
        metadata_json={},
        allowed_scopes=["public_eng"],
        embedding=[0.01] * 768,
        source_type="slack",
        chunk_ordinal=0,
    )
    c_secret1 = DocChunkRecord(
        chunk_id=uuid4(),
        tenant_id=tenant_a,
        domain_id=domain_id,
        doc_id="thread-100",
        doc_title="Release Sync",
        source_uri="slack://release/100",
        market_scope=None,
        published_date=date(2025, 1, 10),
        authority_weight=1.0,
        section_heading="msg 1",
        contextual_header="[slack | Release Sync]",
        verbatim_content="CONFIDENTIAL COMPENSATION DATA DO NOT LEAK.",
        metadata_json={},
        allowed_scopes=["exec_restricted"],
        embedding=[0.01] * 768,
        source_type="slack",
        chunk_ordinal=1,
    )
    c_pub2 = DocChunkRecord(
        chunk_id=uuid4(),
        tenant_id=tenant_a,
        domain_id=domain_id,
        doc_id="thread-100",
        doc_title="Release Sync",
        source_uri="slack://release/100",
        market_scope=None,
        published_date=date(2025, 1, 10),
        authority_weight=1.0,
        section_heading="msg 2",
        contextual_header="[slack | Release Sync]",
        verbatim_content="Deployment checklist item 2: verify canary.",
        metadata_json={},
        allowed_scopes=["public_eng"],
        embedding=[0.01] * 768,
        source_type="slack",
        chunk_ordinal=2,
    )
    c_other_tenant = DocChunkRecord(
        chunk_id=uuid4(),
        tenant_id=tenant_b,
        domain_id=domain_id,
        doc_id="thread-100",
        doc_title="Tenant B Secret",
        source_uri="slack://b/100",
        market_scope=None,
        published_date=date(2025, 1, 10),
        authority_weight=1.0,
        section_heading="msg 0",
        contextual_header="[slack | Tenant B]",
        verbatim_content="TENANT_B_SECRET_SHOULD_NEVER_APPEAR.",
        metadata_json={},
        allowed_scopes=["public_eng"],
        embedding=[0.01] * 768,
        source_type="slack",
        chunk_ordinal=1,
    )

    try:
        with psycopg.connect(settings.db_admin_url) as adm:
            for tid in (tenant_a, tenant_b):
                adm.execute(
                    """
                    INSERT INTO domain_packs (
                        tenant_id, domain_id, display_name, lora_adapter_id,
                        primary_truth_source, freshness_half_life_days, config_json
                    )
                    VALUES (%s, %s, %s, %s, 'document', 365, '{}'::jsonb)
                    ON CONFLICT (tenant_id, domain_id) DO NOTHING;
                    """,
                    (tid, domain_id, f"Test {domain_id}", f"adapter_{domain_id}"),
                )
            adm.commit()

        with mgr.scoped_transaction(admin_p_a) as conn:
            repo.upsert_doc_chunks_copy_batch(conn, [c_pub0, c_secret1, c_pub2])
        with mgr.scoped_transaction(admin_p_b) as conn:
            repo.upsert_doc_chunks_copy_batch(conn, [c_other_tenant])

        with mgr.scoped_transaction(caller_a) as conn:
            win = repo.fetch_doc_chunk_windows(
                conn, domain_id, [("thread-100", 1)], window_radius=2, max_chunks_per_doc=8
            )
            win_ids = {c.chunk_id for c in win}
            assert win_ids == {c_pub0.chunk_id, c_pub2.chunk_id}
            assert c_secret1.chunk_id not in win_ids
            assert c_other_tenant.chunk_id not in win_ids

            lex = repo.search_doc_chunks_lexical_exact(
                conn,
                domain_id,
                ["canary"],
                source_types=["slack"],
                date_from=date(2025, 1, 1),
                date_to=date(2025, 1, 31),
            )
            assert [c.chunk_id for c in lex] == [c_pub2.chunk_id]
            lex_empty = repo.search_doc_chunks_lexical_exact(
                conn, domain_id, ["canary"], source_types=["jira"]
            )
            assert lex_empty == []
    finally:
        with psycopg.connect(settings.db_admin_url) as adm:
            adm.execute("DELETE FROM doc_chunks WHERE domain_id = %s;", (domain_id,))
            adm.execute("DELETE FROM domain_packs WHERE domain_id = %s;", (domain_id,))
            adm.commit()


def test_cold_vs_cached_multi_doc_mode_parity_seam() -> None:
    """Cold AgenticDocRetriever multi_doc_mode=True propagates onto DomainKnowledgeBrief."""
    from types import SimpleNamespace
    from unittest.mock import patch

    from context_scout.agents.workflow_pkg.agentic_doc_retriever import AgenticRetrievalResult
    from context_scout.agents.workflow_pkg.local_gemma_client import LocalGemmaClient
    from context_scout.evals.enterprise_rag_bench.fast_loop_subsets import (
        CachedLayerAEntry,
        extract_layer_b_pack_result,
        resolve_multi_doc_mode,
    )
    from context_scout.schemas.contracts import (
        ImplementationContextPack,
        PreFlightValidationReport,
    )

    tid = uuid4()
    principal = PrincipalContext(
        user_id="bench@test.local",
        role=RoleType.ENGINEER,
        allowed_scopes=["public_eng"],
        tenant_id=tid,
    )
    chunks = [
        DocChunkRecord(
            chunk_id=uuid4(),
            tenant_id=tid,
            domain_id="bench_redwood_1k",
            doc_id=f"proj-{i}",
            doc_title=f"Project {i}",
            source_uri=f"bench://confluence/proj-{i}",
            market_scope=None,
            published_date=date(2025, 2, 11),
            authority_weight=1.0,
            section_heading="Status",
            contextual_header=f"[confluence | proj-{i}]",
            verbatim_content=f"Milestone alpha status for project {i} is active.",
            metadata_json={},
            allowed_scopes=["public_eng"],
            embedding=[0.1] * 8,
            source_type="confluence",
            chunk_ordinal=0,
        )
        for i in range(6)
    ]
    scores = {f"proj-{i}": round(0.94 - 0.02 * i, 3) for i in range(6)}
    ag_res = AgenticRetrievalResult(
        chunks=chunks,
        ranked_doc_ids=list(scores.keys()),
        doc_scores=scores,
        hops_used=2,
        multi_doc_mode=True,
    )

    repo = InMemoryRLSRepository()
    for ch in chunks:
        repo.insert_doc_chunk(principal, ch)

    client = LocalGemmaClient(offline_mode=True, use_live_mlx=False)
    telemetry: dict[str, object] = {}
    with patch(
        "context_scout.agents.workflow_pkg.agentic_doc_retriever.AgenticDocRetriever.retrieve",
        return_value=ag_res,
    ):
        client._cached_query_embedder = SimpleNamespace(embed_query=lambda _t: [0.1] * 8)
        cold_kb = client.generate_domain_knowledge_brief(
            user_prompt="List all active Milestone alpha projects.",
            domain_id="bench_redwood_1k",
            repo=repo,
            principal=principal,
            embed_fn=lambda _t: [0.1] * 8,
            _out_retrieval_telemetry=telemetry,
        )
    assert cold_kb is not None
    assert telemetry.get("multi_doc_mode") is True

    live_brief = cold_kb.model_copy(
        update={
            "verified_citations": cold_kb.verified_citations[:1],
            "synthesis_mode": "live_base_gemma4_json",
        }
    )
    pack = ImplementationContextPack(
        trace_id=str(uuid4()),
        domain_id="bench_redwood_1k",
        user_task="List all active Milestone alpha projects.",
        architectural_execution_plan=["plan"],
        is_abstention=False,
        local_tokens_consumed=10,
        pack_token_count=10,
        supporting_doc_citations=cold_kb.verified_citations[:1],
        domain_knowledge_brief=live_brief,
        retriever_doc_scores=dict(cold_kb.retriever_doc_scores),
        preflight_report=PreFlightValidationReport(
            passed=True, normalized_rrf_score=0.9, citations_verified_100_pct=True
        ),
    )
    assert resolve_multi_doc_mode(pack, cached_entry=None) is True

    cached_entry = CachedLayerAEntry(
        query_id="q_multi",
        ranked_doc_ids=list(scores.keys()),
        doc_scores=scores,
        chunks=chunks,
        multi_doc_mode=True,
    )
    cold_out = extract_layer_b_pack_result(
        pack,
        retriever_doc_scores=dict(cold_kb.retriever_doc_scores),
        prompt_fed_doc_ids=None,
        multi_doc_mode=resolve_multi_doc_mode(pack, cached_entry=None),
    )
    warm_out = extract_layer_b_pack_result(
        pack,
        retriever_doc_scores=cached_entry.doc_scores,
        prompt_fed_doc_ids=[c.doc_id for c in cached_entry.chunks],
        multi_doc_mode=resolve_multi_doc_mode(pack, cached_entry=cached_entry),
    )
    assert cold_out[2] == warm_out[2]
    # V2 strict citation export returns only verified/evidence-grounded docs (no padding).
    assert cold_out[2] == ["proj-0"]


def test_v6_layer_a_cache_tag_reuse_and_prompt_fed_doc_bounds(tmp_path: Path) -> None:
    """#93: --layer-a-cache-tag resolves cross-run caches and fails closed if missing."""
    from context_scout.evals.enterprise_rag_bench.fast_loop_subsets import (
        CachedLayerAEntry,
        resolve_erb_layer_a_cache_path,
        resolve_multihop_layer_a_cache_paths,
        resolve_prompt_fed_doc_ids,
    )

    reports = tmp_path / "reports"
    reports.mkdir(parents=True)
    erb_v5 = reports / "layer_a_chunks_512k_dev_dev50_pr91_v5.jsonl"
    erb_v5.write_text("", encoding="utf-8")
    resolved_erb = resolve_erb_layer_a_cache_path(
        reports, "512k", "dev", "dev50", "pr91_v6", "pr91_v5"
    )
    assert resolved_erb == erb_v5
    with pytest.raises(FileNotFoundError, match="missing_tag"):
        resolve_erb_layer_a_cache_path(reports, "512k", "dev", "dev50", "pr91_v6", "missing_tag")

    mh_reports = tmp_path / "mh_reports"
    mh_reports.mkdir(parents=True)
    mh_chunks = mh_reports / "multihop_pr91_v5_dev40_layer_a_chunks.jsonl"
    mh_json = mh_reports / "multihop_pr91_v5_dev40_layer_a.json"
    mh_chunks.write_text("", encoding="utf-8")
    mh_json.write_text("{}", encoding="utf-8")
    assert resolve_multihop_layer_a_cache_paths(
        mh_reports, tag="pr91_v6_dev40", subset="dev40", layer_a_cache_tag="pr91_v5"
    ) == (mh_chunks, mh_json)
    assert resolve_multihop_layer_a_cache_paths(
        mh_reports, tag="pr91_v6_dev40", subset="dev40", layer_a_cache_tag="pr91_v5_dev40"
    ) == (mh_chunks, mh_json)
    with pytest.raises(FileNotFoundError, match="missing_mh"):
        resolve_multihop_layer_a_cache_paths(
            mh_reports, tag="pr91_v6_dev40", subset="dev40", layer_a_cache_tag="missing_mh"
        )

    tid = uuid4()
    twenty_chunks = [
        DocChunkRecord(
            chunk_id=uuid4(),
            tenant_id=tid,
            domain_id="bench_redwood_1k",
            doc_id=f"d{i:02d}",
            doc_title=f"Doc {i}",
            source_uri=f"bench://confluence/d{i:02d}",
            market_scope=None,
            published_date=date(2025, 2, 11),
            authority_weight=1.0,
            section_heading="S",
            contextual_header=f"[confluence | d{i:02d}]",
            verbatim_content=f"Body {i}",
            metadata_json={},
            allowed_scopes=["public_eng"],
            embedding=[0.1] * 8,
            source_type="confluence",
            chunk_ordinal=0,
        )
        for i in range(20)
    ]
    entry = CachedLayerAEntry("q", [c.doc_id for c in twenty_chunks], {}, twenty_chunks, False)
    assert resolve_prompt_fed_doc_ids(entry, multi_doc_mode=False) == [
        f"d{i:02d}" for i in range(10)
    ]
    # V2 removed the 10->5 Gemma clamp; single-doc always hydrates >= 10 docs.
    assert resolve_prompt_fed_doc_ids(
        entry, multi_doc_mode=False, model_id="mlx-community/gemma-4-26b-a4b-it-4bit"
    ) == [f"d{i:02d}" for i in range(10)]
    assert resolve_prompt_fed_doc_ids(entry, multi_doc_mode=True) == [
        f"d{i:02d}" for i in range(14)
    ]
    assert resolve_prompt_fed_doc_ids(None, multi_doc_mode=True) is None
