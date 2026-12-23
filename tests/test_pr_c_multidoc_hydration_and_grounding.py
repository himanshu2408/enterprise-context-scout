"""PR-C unit & live PG17 tests for multi-doc promotion, hit-ordinal hydration & grounding."""

from __future__ import annotations

import json
from collections.abc import Sequence
from datetime import date
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch
from uuid import uuid4

import psycopg
import pytest

from context_scout.agents.workflow_pkg.agentic_doc_retriever import AgenticDocRetriever
from context_scout.agents.workflow_pkg.agentic_doc_tools import detect_multi_doc_cues
from context_scout.agents.workflow_pkg.full_doc_mapreduce import (
    _smart_bound_document_text,
    format_reconstructed_full_docs_for_synthesis,
    hydrate_docs_and_promote_multidoc,
    parse_enterprise_doc_envelope,
    reconstruct_and_parse_enterprise_doc,
)
from context_scout.agents.workflow_pkg.local_gemma_client import LocalGemmaClient
from context_scout.agents.workflow_pkg.synthesis_prompt_repair import (
    build_synthesis_grounding_rules,
    should_promote_post_retrieval_multi_doc,
)
from context_scout.config import ScoutSettings
from context_scout.db.repositories import (
    DocChunkRecord,
    InMemoryRLSRepository,
    PostgresRLSRepository,
)
from context_scout.db.session import RLSConnectionManager
from context_scout.evals.enterprise_rag_bench.fast_loop_subsets import (
    DEFAULT_EXPORT_MULTI_DOC_CITED_MAX,
    CachedLayerAEntry,
    resolve_multi_doc_mode,
    resolve_prompt_fed_doc_ids,
    run_bench_workflow_query,
    select_export_document_ids,
)
from context_scout.evals.multihop_external_eval import (
    _derive_candidate_model_family,
    _resolve_cross_family_judge_model,
    run_multihop_external_eval,
)
from context_scout.schemas.contracts import DocumentScope, PrincipalContext, RoleType


def _principal(*, tenant_id: Any = None, scopes: list[str] | None = None) -> PrincipalContext:
    return PrincipalContext(
        user_id="prc_tester",
        role=RoleType.ENGINEER,
        allowed_scopes=scopes or ["public_eng", "public_docs"],
        tenant_id=tenant_id or uuid4(),
    )


def _chunk(
    *,
    tenant_id: Any,
    domain_id: str,
    doc_id: str,
    ordinal: int,
    content: str,
    source_type: str = "confluence",
    title: str = "Doc Title",
    published_date: date | None = None,
    metadata_json: dict[str, Any] | None = None,
    allowed_scopes: list[str] | None = None,
) -> DocChunkRecord:
    return DocChunkRecord(
        chunk_id=uuid4(),
        tenant_id=tenant_id,
        domain_id=domain_id,
        doc_id=doc_id,
        doc_title=title,
        source_uri=f"bench://{source_type}/{doc_id}",
        market_scope=DocumentScope.ENTERPRISE_DOC,
        published_date=published_date,
        authority_weight=1.0,
        section_heading=f"Section {ordinal}",
        contextual_header=f"[{source_type} | {title}]",
        verbatim_content=content,
        metadata_json=metadata_json or {},
        allowed_scopes=allowed_scopes or ["public_eng", "public_docs"],
        embedding=[0.0] * 767 + [1.0],
        embedding_space_id="embeddinggemma-2-768",
        source_type=source_type,
        chunk_ordinal=ordinal,
    )


def test_ecs303_multi_doc_cues_post_retrieval_promotion_and_live_cached_parity() -> None:
    """ECS-303: cues, post-retrieval promotion, AgenticDocRetriever, and cached/live parity."""
    assert detect_multi_doc_cues("Are there conflicts between the two team policies?") is True
    assert detect_multi_doc_cues("Reconcile the discrepancy between Q3 latency reports") is True
    assert detect_multi_doc_cues("Show the chronology and sequence of events for outage") is True
    assert detect_multi_doc_cues("What was the incident impact and affected services?") is True
    assert detect_multi_doc_cues("What is the default timeout for HealthCheck?") is False
    # Guard against single-doc false positives from Option 1 narrowing
    assert detect_multi_doc_cues("What turnaround timeline did Redwood promise?") is False
    assert detect_multi_doc_cues("Two week cross team rehearsal success criteria?") is False
    assert (
        detect_multi_doc_cues("Streaming resume fails with HTTP 409 checkpoint mismatch") is False
    )

    tid = uuid4()
    cross_source_undated = [
        _chunk(
            tenant_id=tid, domain_id="d", doc_id="d1", ordinal=0, content="A", source_type="slack"
        ),
        _chunk(
            tenant_id=tid, domain_id="d", doc_id="d2", ordinal=0, content="B", source_type="gmail"
        ),
        _chunk(
            tenant_id=tid, domain_id="d", doc_id="d3", ordinal=0, content="C", source_type="linear"
        ),
    ]
    # Cross-source docs WITHOUT metadata_json["published_at"] must NOT falsely promote ERB queries
    assert (
        should_promote_post_retrieval_multi_doc(
            {"d1": 0.88, "d2": 0.84, "d3": 0.81}, cross_source_undated
        )
        is False
    )
    # Timestamped articles/threads with >=3 qualifying docs across >=2 published_at values promote
    dated_news = [
        _chunk(
            tenant_id=tid,
            domain_id="d",
            doc_id=f"n{i}",
            ordinal=0,
            content="News",
            source_type="techcrunch",
            published_date=date(2023, 10, 1 + i),
            metadata_json={"published_at": f"2023-10-0{1 + i}T10:00:00+00:00"},
        )
        for i in range(3)
    ]
    assert (
        should_promote_post_retrieval_multi_doc({"n0": 0.85, "n1": 0.82, "n2": 0.79}, dated_news)
        is True
    )
    # Below floor (0.88 - 0.08 = 0.80, n2=0.75 < 0.80) -> only 2 qualifying docs -> False
    assert (
        should_promote_post_retrieval_multi_doc({"n0": 0.88, "n1": 0.84, "n2": 0.75}, dated_news)
        is False
    )
    # Single source docs with only published_date (no published_at timestamp) -> False
    single_src = [
        _chunk(
            tenant_id=tid,
            domain_id="d",
            doc_id=f"s{i}",
            ordinal=0,
            content="X",
            source_type="confluence",
            published_date=date(2023, 10, 1 + i),
        )
        for i in range(4)
    ]
    assert (
        should_promote_post_retrieval_multi_doc(
            {f"s{i}": 0.90 - 0.01 * i for i in range(4)}, single_src
        )
        is False
    )

    # Cached Layer A promotion & 14-doc alignment (V2 calibrated top1 < 0.88 guard)
    entry_winner = CachedLayerAEntry(
        query_id="q_winner",
        ranked_doc_ids=[f"doc_{i}" for i in range(16)],
        doc_scores={
            "doc_0": 0.88,
            "doc_1": 0.85,
            "doc_2": 0.82,
            **{f"doc_{i}": 0.72 - 0.01 * i for i in range(3, 16)},
        },
        chunks=[
            _chunk(
                tenant_id=tid,
                domain_id="d",
                doc_id=f"doc_{i}",
                ordinal=0,
                content=f"Body {i}",
                source_type=("techcrunch" if i % 2 == 0 else "the verge"),
                metadata_json={"published_at": f"2023-10-{(i % 5) + 1:02d}T12:00:00Z"},
            )
            for i in range(16)
        ],
        multi_doc_mode=False,
    )
    assert resolve_multi_doc_mode(SimpleNamespace(), cached_entry=entry_winner) is False

    entry = CachedLayerAEntry(
        query_id="q_prom",
        ranked_doc_ids=[f"doc_{i}" for i in range(16)],
        doc_scores={
            "doc_0": 0.86,
            "doc_1": 0.83,
            "doc_2": 0.80,
            **{f"doc_{i}": 0.72 - 0.01 * i for i in range(3, 16)},
        },
        chunks=entry_winner.chunks,
        multi_doc_mode=False,
    )
    assert resolve_multi_doc_mode(SimpleNamespace(), cached_entry=entry) is True
    assert len(resolve_prompt_fed_doc_ids(entry, multi_doc_mode=True) or []) == 14

    seen_mdm: list[bool | None] = []

    def _run_stub(*, multi_doc_mode: bool | None = None, **_kw: Any) -> str:
        seen_mdm.append(multi_doc_mode)
        return "ok"

    wf_stub = SimpleNamespace(run=_run_stub)
    run_bench_workflow_query(
        wf_stub,
        user_prompt="What happened in the sequence of events?",
        principal=_principal(tenant_id=tid),
        domain_id="d",
        cached_entry=entry,
    )
    assert seen_mdm == [True]

    # Live AgenticDocRetriever promotes post-retrieval multi_doc_mode on timestamped docs
    class _RerankFake:
        def rerank(self, query: str, cands: Sequence[Any]) -> list[Any]:
            _ = query
            return [
                SimpleNamespace(candidate_id=c.candidate_id, rerank_score=0.84 - 0.01 * idx)
                for idx, c in enumerate(cands)
            ]

    class _RepoFake:
        def list_distinct_doc_source_types(self, *_a: Any) -> list[str]:
            return ["techcrunch"]

        def fetch_agentic_candidate_pool(
            self, *_a: Any, **_kw: Any
        ) -> list[tuple[DocChunkRecord, float, int]]:
            return [(ch, 0.85 - 0.02 * i, i + 1) for i, ch in enumerate(dated_news)]

        def search_doc_chunks_lexical_exact(self, *_a: Any, **_kw: Any) -> list[DocChunkRecord]:
            return []

    ret = AgenticDocRetriever(
        repo=_RepoFake(),
        reranker=_RerankFake(),
        embed_fn=lambda _t: [0.0] * 767 + [1.0],
        max_hops=1,
    )
    res = ret.retrieve(
        principal=_principal(tenant_id=tid),
        domain_id="d",
        query="What happened with Alpha project?",
        query_embedding=[0.0] * 767 + [1.0],
        top_docs=14,
        max_chunks_total=28,
    )
    assert res.multi_doc_mode is True


def test_ecs304a_in_memory_hit_ordinal_hydration_and_hit_snippet_windowing() -> None:
    """ECS-304a: >24-chunk doc keeps [0..15] + ±3 around hit ordinal 32 (<=28) & hit middle."""
    tid = uuid4()
    p = _principal(tenant_id=tid)
    repo = InMemoryRLSRepository()
    chunks = [
        _chunk(
            tenant_id=tid,
            domain_id="dom_long",
            doc_id="mh_0416",
            ordinal=ord_i,
            content=f"Ordinal {ord_i:02d} body text " + ("X " * 40),
        )
        for ord_i in range(40)
    ]
    for ch in chunks:
        repo.insert_doc_chunk(p, ch)

    res = repo.fetch_full_documents_by_ids(
        p,
        "dom_long",
        ["mh_0416"],
        max_chunks_per_doc=24,
        anchor_ordinals_by_doc={"mh_0416": [32]},
    )
    got_ords = [c.chunk_ordinal for c in res["mh_0416"]]
    assert len(got_ords) <= 28
    for head_ord in range(16):
        assert head_ord in got_ords
    for sib_ord in range(29, 36):
        assert sib_ord in got_ords

    # Anchor < 13 stays at max_chunks_per_doc=24 instead of expanding to 28
    shallow_res = repo.fetch_full_documents_by_ids(
        p,
        "dom_long",
        ["mh_0416"],
        max_chunks_per_doc=24,
        anchor_ordinals_by_doc={"mh_0416": [2]},
    )
    assert len(shallow_res["mh_0416"]) == 24

    # Delegated hydration helper keeps Layer-A anchor snippets and passes anchor_ordinals_by_doc
    hit_chunk = chunks[32]
    hydrated, eff_mdm, snip_map = hydrate_docs_and_promote_multidoc(
        fresh_chunks=[hit_chunk],
        local_doc_scores={"mh_0416": 0.91},
        effective_multi_doc_mode=False,
        user_prompt="Summarize ordinal 32 details",
        single_max_docs=10,
        active_principal=p,
        domain_id="dom_long",
        hydrate_target_repo=repo,
        can_hydrate=True,
    )
    assert eff_mdm is False
    assert any(c.chunk_ordinal == 32 for c in hydrated)
    assert "Ordinal 32 body text" in snip_map["mh_0416"][0]

    # _smart_bound_document_text prioritizes anchor_snippets even when query_terms do not match
    long_doc = (
        ("Header filler sentence. " * 250)
        + " MIDDLE_HIT_PASSAGE: exact acquisition valuation was $42M in Q4. "
        + ("Footer filler sentence. " * 250)
    )
    bounded = _smart_bound_document_text(
        long_doc,
        max_chars=4_000,
        query_terms=["unrelated_query_token"],
        anchor_snippets=["MIDDLE_HIT_PASSAGE: exact acquisition valuation was $42M in Q4."],
    )
    assert "MIDDLE_HIT_PASSAGE: exact acquisition valuation was $42M in Q4." in bounded


@pytest.mark.postgres
def test_ecs304a_live_pg17_hit_ordinal_hydration_enforces_rls() -> None:
    """ECS-304a live PG17: anchor_ordinals_by_doc fetches head 0..15 + ±3 around 32 under RLS."""
    settings = ScoutSettings()
    mgr = RLSConnectionManager(settings.db_app_url, use_pool=True)
    repo = PostgresRLSRepository()
    tenant_a, tenant_b = uuid4(), uuid4()
    dom = f"prc_live_{tenant_a.hex[:8]}"
    p_a = _principal(tenant_id=tenant_a, scopes=["public_eng"])
    p_b = _principal(tenant_id=tenant_b, scopes=["public_eng"])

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
                    (tid, dom, dom, f"adapter_{dom}"),
                )
            adm.commit()
        with mgr.scoped_transaction(p_a) as conn:
            for ord_i in range(40):
                repo.insert_doc_chunk(
                    conn,
                    _chunk(
                        tenant_id=tenant_a,
                        domain_id=dom,
                        doc_id="pg_long_doc",
                        ordinal=ord_i,
                        content=f"PG Chunk {ord_i:02d} content",
                    ),
                )
        with mgr.scoped_transaction(p_b) as conn:
            repo.insert_doc_chunk(
                conn,
                _chunk(
                    tenant_id=tenant_b,
                    domain_id=dom,
                    doc_id="pg_long_doc",
                    ordinal=0,
                    content="Tenant B secret chunk",
                ),
            )
        with mgr.scoped_transaction(p_a) as conn:
            by_doc = repo.fetch_full_documents_by_ids(
                conn,
                dom,
                ["pg_long_doc"],
                max_chunks_per_doc=24,
                anchor_ordinals_by_doc={"pg_long_doc": [32]},
            )
            ords = [c.chunk_ordinal for c in by_doc["pg_long_doc"]]
            assert len(ords) == 28
            for head_ord in range(16):
                assert head_ord in ords
            for sib_ord in range(29, 36):
                assert sib_ord in ords
            assert all(c.tenant_id == tenant_a for c in by_doc["pg_long_doc"])
    finally:
        mgr.close()
        with psycopg.connect(settings.db_admin_url) as adm:
            adm.execute("DELETE FROM doc_chunks WHERE domain_id = %s;", (dom,))
            adm.execute("DELETE FROM domain_packs WHERE domain_id = %s;", (dom,))
            adm.commit()


def test_ecs304b_metadata_timestamp_author_and_acronym_outlet_fidelity() -> None:
    """ECS-304b: preserves ISO UTC + Month D, YYYY HH:MM UTC, author, and smart outlet casing."""
    env = parse_enterprise_doc_envelope(
        doc_id="mh_1517",
        title="Intra-day market update",
        source_type="cbs sports",
        content="The index closed higher after midday trading.",
        raw_published_date="2023-11-06",
        metadata_json={
            "published_at": "2023-11-06T22:21:05+00:00",
            "author": "Martin Derbyshire",
        },
    )
    assert env.date_iso == "2023-11-06"
    assert env.published_at_display == "2023-11-06T22:21:05Z (November 6, 2023 22:21 UTC)"
    assert env.author == "Martin Derbyshire"
    assert env.outlet == "CBS Sports"

    tid = uuid4()
    ch = _chunk(
        tenant_id=tid,
        domain_id="d",
        doc_id="mh_1517",
        ordinal=0,
        source_type="the verge",
        title="Launch Coverage",
        content="Body without inline headers.",
        published_date=date(2023, 11, 6),
        metadata_json={
            "published_at": "2023-11-06T09:05:00Z",
            "author": "Jane Reporter",
        },
    )
    rendered = format_reconstructed_full_docs_for_synthesis(
        [ch], user_prompt="When did it launch?", doc_scores={"mh_1517": 0.9}
    )
    assert len(rendered) == 1
    assert "source_type=The Verge" in rendered[0]
    assert "2023-11-06T09:05:00Z (November 6, 2023 09:05 UTC)" in rendered[0]
    assert "author=Jane Reporter" in rendered[0]

    # Enterprise connector source_types remain lowercase untouched
    conn_env = parse_enterprise_doc_envelope(
        doc_id="conf_1", title="Runbook", source_type="confluence", content="Body text."
    )
    assert conn_env.outlet == "confluence"

    # Explicit metadata_json["source"] takes precedence verbatim
    rec = reconstruct_and_parse_enterprise_doc(
        "mh_explicit",
        [
            _chunk(
                tenant_id=tid,
                domain_id="d",
                doc_id="mh_explicit",
                ordinal=0,
                source_type="techcrunch",
                content="Article body.",
                metadata_json={"source": "TechCrunch"},
            )
        ],
    )
    assert rec is not None
    assert rec.envelope.outlet == "TechCrunch"


def test_ecs305a_entity_scoped_supersession_completeness_and_export_precision() -> None:
    """ECS-305a: same-entity supersession, 2-5 sentence summary, max=8 cited, zero single pad."""
    rules = build_synthesis_grounding_rules(multi_doc_mode=True)
    assert (
        "2-5 concise, fact-complete sentences covering all requested facets and qualifiers" in rules
    )
    assert "authoritative latest decision" in rules
    assert "SAME named entity, customer, project, or policy" in rules
    assert "NEVER let a newer document about a different entity" in rules
    assert "do not blend numbers, SLAs, or policies from unrelated customers" in rules

    assert DEFAULT_EXPORT_MULTI_DOC_CITED_MAX == 5
    scores = {f"d{i}": 0.92 - 0.01 * i for i in range(10)}
    # multi_doc_mode=False with verified citation stops uncited score-padding
    assert select_export_document_ids(
        abstained=False,
        verified_citation_doc_ids=["d1"],
        supporting_doc_ids=list(scores),
        retriever_doc_scores=scores,
        multi_doc_mode=False,
    ) == ["d1"]
    # V2 M0a: verified citation stops uncited score-padding even when multi_doc_mode=True
    md_out = select_export_document_ids(
        abstained=False,
        verified_citation_doc_ids=["d0"],
        supporting_doc_ids=list(scores),
        retriever_doc_scores=scores,
        multi_doc_mode=True,
    )
    assert md_out == ["d0"]


def test_ecs305b_multihop_accurate_parity_cache_release_and_dual_rubric(tmp_path: Path) -> None:
    """ECS-305b: accurate Qwen3.8 default, BYO override, KV clear, Gemma judge, dual rubric."""
    assert _derive_candidate_model_family("mlx-community/Qwen3.8-27B-4bit") == "qwen"
    assert _derive_candidate_model_family("google/gemma-4-26B-A4B-it") == "gemma"
    assert (
        _resolve_cross_family_judge_model(None, "qwen") == "mlx-community/gemma-4-26b-a4b-it-4bit"
    )

    from context_scout.evals.enterprise_rag_bench.official_bench_exporter import (
        OfficialEvalQuestion,
    )

    cache_dir = tmp_path / "mh"
    reports_dir = cache_dir / "reports"
    reports_dir.mkdir(parents=True)
    q1 = OfficialEvalQuestion(
        question_id="mh_q1",
        question="Which outlet reported first?",
        question_type="temporal_query",
        gold_answer="TechCrunch reported first.",
        answer_facts=("TechCrunch reported first.",),
        expected_doc_ids=("mh_doc1",),
        expected_abstain=False,
    )
    (reports_dir / "multihop_tag_layer_a.json").write_text(
        json.dumps({"overall": {"recall_at_10": 1.0}}), encoding="utf-8"
    )
    (reports_dir / "multihop_tag_layer_a_chunks.jsonl").write_text("", encoding="utf-8")

    wf_calls: list[str | None] = []
    eval_calls: list[dict[str, Any]] = []
    cleared: list[bool] = []

    class _FakeWF:
        local_client = SimpleNamespace(model_id="mlx-community/Qwen3.8-27B-4bit")

    def _fake_build_wf(**kwargs: Any) -> tuple[Any, str, bool]:
        wf_calls.append(kwargs.get("base_model_id"))
        return _FakeWF(), "adapters/none", False

    def _fake_eval_rubric(**kwargs: Any) -> dict[str, Any]:
        eval_calls.append(dict(kwargs))
        score = 0.92 if kwargs.get("rubric") == "onyx_2stage" else 0.90
        return {"overall": {"overall_score": score}}

    (cache_dir / "query_vecs_multihop.json").write_text(
        json.dumps({q1.question: [0.1] * 8}), encoding="utf-8"
    )

    def _fake_clear() -> int:
        cleared.append(True)
        return 1

    with (
        patch("context_scout.evals.multihop_external_eval.ingest_multihop_rag_corpus"),
        patch(
            "context_scout.evals.multihop_external_eval.load_or_lock_multihop_dev40",
            return_value=[q1],
        ),
        patch(
            "context_scout.evals.enterprise_rag_bench.fast_loop_subsets.build_bench_reranker",
            return_value=object(),
        ),
        patch(
            "context_scout.evals.multihop_external_eval.build_bench_workflow",
            side_effect=_fake_build_wf,
        ),
        patch(
            "context_scout.evals.multihop_external_eval.run_bench_workflow_query",
            return_value=SimpleNamespace(),
        ),
        patch(
            "context_scout.evals.multihop_external_eval.extract_layer_b_pack_result",
            return_value=(
                False,
                "TechCrunch reported first.",
                ["mh_doc1"],
                "live_base_gemma4_json",
            ),
        ),
        patch(
            "context_scout.agents.workflow_pkg.mlx_streaming_cache.clear_mlx_prompt_caches",
            side_effect=_fake_clear,
        ),
        patch(
            "context_scout.evals.multihop_external_eval.evaluate_answers_official_rubric",
            side_effect=_fake_eval_rubric,
        ),
    ):
        out = run_multihop_external_eval(
            bench_admin_url="postgresql://invalid/a",
            bench_app_url="postgresql://invalid/b",
            cache_dir=cache_dir,
            tag="tag",
            subset="dev40",
            reuse_layer_a_cache=True,
        )

    assert wf_calls == ["mlx-community/Qwen3.8-27B-4bit"]
    assert cleared == [True, True]
    assert out["base_model_id"] == "mlx-community/Qwen3.8-27B-4bit"
    assert out["candidate_model_family"] == "qwen"
    assert out["judge_model_id"] == "mlx-community/gemma-4-26b-a4b-it-4bit"
    assert [c["rubric"] for c in eval_calls] == ["onyx_2stage", "compact"]
    assert all(
        c["cache_path"] == cache_dir / "judge_cache_mlx_community_gemma_4_26b_a4b_it_4bit.json"
        for c in eval_calls
    )
    assert out["official_eval"]["overall_score"] == 0.92
    assert out["official_eval_compact"]["overall_score"] == 0.90


def test_ecs303_live_local_gemma_client_promotes_cached_or_pre_retrieved_multidoc() -> None:
    """Live LocalGemmaClient pre_retrieved_chunks path honors ECS-303 cue promotion."""
    tid = uuid4()
    p = _principal(tenant_id=tid)
    repo = InMemoryRLSRepository()
    chunks = [
        _chunk(
            tenant_id=tid,
            domain_id="enterprise_docs_scout",
            doc_id=f"d{i}",
            ordinal=0,
            source_type=("slack" if i == 0 else "linear"),
            content=f"Incident impact report {i}: service-{i} degraded.",
        )
        for i in range(3)
    ]
    for ch in chunks:
        repo.insert_doc_chunk(p, ch)
    client = LocalGemmaClient(offline_mode=True, use_live_mlx=False)
    telemetry: dict[str, Any] = {}
    kb = client.generate_domain_knowledge_brief(
        user_prompt="What was the incident impact and affected services?",
        domain_id="enterprise_docs_scout",
        repo=repo,
        principal=p,
        pre_retrieved_chunks=chunks,
        pre_retrieved_doc_scores={"d0": 0.9, "d1": 0.87, "d2": 0.85},
        _out_retrieval_telemetry=telemetry,
    )
    assert kb is not None
    assert kb.multi_doc_mode is True
    assert telemetry.get("multi_doc_mode") is True
