"""Tests for full-doc reconstruction, envelope parsing, Map-Reduce, and retriever upgrades."""

from __future__ import annotations

import json
from datetime import date
from typing import Any, cast
from uuid import UUID, uuid4

from context_scout.agents.workflow_pkg.agentic_doc_retriever import AgenticDocRetriever
from context_scout.agents.workflow_pkg.agentic_doc_tools import analyze_gaps_with_llm
from context_scout.agents.workflow_pkg.full_doc_mapreduce import (
    parse_enterprise_doc_envelope,
    reconstruct_and_parse_enterprise_doc,
    synthesize_mapreduce_domain_brief,
)
from context_scout.agents.workflow_pkg.stage_citations_and_budget import _build_doc_citation_span
from context_scout.ast_engine.deterministic_slicer import DeterministicSlicer
from context_scout.db.repositories import DocChunkRecord, InMemoryRLSRepository
from context_scout.evals.enterprise_rag_bench.chat_aware_chunker import (
    BenchRawDocument,
    chunk_enterprise_document,
)
from context_scout.schemas.contracts import (
    DocCitationSpan,
    DocumentScope,
    DomainKnowledgeBrief,
    PrincipalContext,
    RoleType,
)


def _make_principal(
    tenant_id: UUID | None = None, scopes: list[str] | None = None
) -> PrincipalContext:
    return PrincipalContext(
        tenant_id=tenant_id or uuid4(),
        user_id="test-user@example.com",
        role=RoleType.ENGINEER,
        allowed_scopes=scopes or ["public_eng"],
    )


def _make_chunk(
    *,
    tenant_id: UUID,
    domain_id: str,
    doc_id: str,
    chunk_ordinal: int,
    content: str,
    title: str = "Test Doc",
    source_type: str = "confluence",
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
        published_date=None,
        authority_weight=1.0,
        section_heading=f"Section {chunk_ordinal}",
        contextual_header=f"[{source_type} | {title}]",
        verbatim_content=content,
        metadata_json={},
        allowed_scopes=allowed_scopes or ["public_eng"],
        embedding=[0.1] * 128,
        embedding_space_id="embeddinggemma-2-768",
        source_type=source_type,
        is_stale=False,
        chunk_ordinal=chunk_ordinal,
    )


def test_parse_enterprise_doc_envelope_gmail_json_array() -> None:
    raw = json.dumps(
        [
            "From: alice@acme.test\nTo: bob@acme.test\n"
            "Date: Tue, 15 Oct 2024 10:30:00 +0000\n"
            "Subject: Project Apollo SLA\n\n"
            "Apollo SLA uptime target is 99.95%."
        ]
    )
    env = parse_enterprise_doc_envelope(
        doc_id="gmail_001",
        title="Apollo SLA",
        source_type="gmail",
        content=raw,
    )
    assert env.author == "alice@acme.test"
    assert env.date_iso == "2024-10-15"
    assert env.subject == "Project Apollo SLA"
    assert "Apollo SLA uptime target is 99.95%." in env.clean_text
    assert not env.clean_text.startswith("[")


def test_reconstruct_and_parse_enterprise_doc_bounds_long_doc() -> None:
    tid = uuid4()
    c0 = _make_chunk(
        tenant_id=tid,
        domain_id="d1",
        doc_id="doc_long",
        chunk_ordinal=0,
        content="Author: Jane Doe\nDate: 2024-09-01\n\n" + ("A " * 7000),
    )
    c1 = _make_chunk(
        tenant_id=tid,
        domain_id="d1",
        doc_id="doc_long",
        chunk_ordinal=1,
        content=("B " * 7000) + " KEY_ANCHOR_FACT: budget is $420k. " + ("C " * 7000),
    )
    rec = reconstruct_and_parse_enterprise_doc(
        "doc_long",
        [c1, c0],
        max_chars=16_000,
        query_terms=["KEY_ANCHOR_FACT"],
    )
    assert rec is not None
    assert rec.envelope.author == "Jane Doe"
    assert rec.envelope.date_iso == "2024-09-01"
    assert len(rec.bounded_text) <= 16_500
    assert "KEY_ANCHOR_FACT" in rec.bounded_text


def test_in_memory_fetch_full_documents_by_ids_enforces_rls_and_order() -> None:
    repo = InMemoryRLSRepository()
    principal = _make_principal(scopes=["public_eng"])
    c2 = _make_chunk(
        tenant_id=principal.tenant_id,
        domain_id="dom_a",
        doc_id="doc_1",
        chunk_ordinal=2,
        content="chunk 2",
    )
    c0 = _make_chunk(
        tenant_id=principal.tenant_id,
        domain_id="dom_a",
        doc_id="doc_1",
        chunk_ordinal=0,
        content="chunk 0",
    )
    c_secret = _make_chunk(
        tenant_id=principal.tenant_id,
        domain_id="dom_a",
        doc_id="doc_secret",
        chunk_ordinal=0,
        content="classified",
        allowed_scopes=["exec_restricted"],
    )
    admin_principal = _make_principal(
        tenant_id=principal.tenant_id, scopes=["public_eng", "exec_restricted"]
    )
    for ch in (c2, c0, c_secret):
        repo.insert_doc_chunk(admin_principal, ch)

    res = repo.fetch_full_documents_by_ids(
        principal, "dom_a", ["doc_1", "doc_secret"], max_chunks_per_doc=10
    )
    assert list(res.keys()) == ["doc_1"]
    assert [c.chunk_ordinal for c in res["doc_1"]] == [0, 2]


def test_chunk_enterprise_document_enriches_date_and_metadata() -> None:
    tid = uuid4()
    raw_doc = BenchRawDocument(
        doc_id="mail_99",
        source_type="gmail",
        title="Release Window",
        source_uri="bench://gmail/mail_99",
        content=json.dumps(
            ["From: ops@acme.test\nDate: 2025-01-12\nSubject: Freeze\n\nCode freeze starts Jan 20."]
        ),
        allowed_scopes=["public_eng"],
    )
    chunks = chunk_enterprise_document(raw_doc, tenant_id=tid, domain_id="dom_x")
    assert len(chunks) == 1
    assert chunks[0].published_date == date(2025, 1, 12)
    assert chunks[0].metadata_json.get("author") == "ops@acme.test"
    assert "2025-01-12" in chunks[0].contextual_header


def test_synthesize_mapreduce_domain_brief_filters_distractors_and_anchors() -> None:
    tid = uuid4()
    c_exact = _make_chunk(
        tenant_id=tid,
        domain_id="dom_mr",
        doc_id="doc_exact",
        chunk_ordinal=0,
        content="Project Orion uses PostgreSQL 17 with FORCE RLS.",
        title="Project Orion",
    )
    c_dist = _make_chunk(
        tenant_id=tid,
        domain_id="dom_mr",
        doc_id="doc_dist",
        chunk_ordinal=0,
        content="Project Vega uses Redis Cluster for ephemeral cache.",
        title="Project Vega",
    )
    calls: list[str] = []

    def _fake_llm(prompt: str, max_tokens: int = 1600) -> str:
        calls.append(prompt)
        if '"documents"' in prompt:
            return json.dumps(
                {
                    "documents": [
                        {
                            "doc_id": "doc_exact",
                            "relevance": "exact",
                            "reason": "Direct match for Project Orion",
                            "extracted_facts": [
                                "Project Orion uses PostgreSQL 17.",
                                "FORCE RLS is enabled.",
                            ],
                            "exact_quotes": ["Project Orion uses PostgreSQL 17 with FORCE RLS."],
                        },
                        {
                            "doc_id": "doc_dist",
                            "relevance": "distractor",
                            "reason": "Wrong project (Vega)",
                            "extracted_facts": [],
                            "exact_quotes": [],
                        },
                    ]
                }
            )
        return json.dumps(
            {
                "brief_title": "Project Orion Database",
                "executive_summary": "Project Orion uses PostgreSQL 17 with FORCE RLS.",
                "core_findings_and_rules": ["Project Orion uses PostgreSQL 17 with FORCE RLS."],
                "sufficiency_verdict": "sufficient",
                "missing_aspects": [],
                "verified_citations": [
                    {
                        "chunk_id": str(c_exact.chunk_id),
                        "doc_id": "doc_exact",
                        "doc_title": "Project Orion",
                        "source_uri": "bench://confluence/doc_exact",
                        "section_heading": "Section 0",
                        "verbatim_quote": "Project Orion uses PostgreSQL 17 with FORCE RLS.",
                    }
                ],
            }
        )

    def _parse_brief(
        raw: str,
        *,
        domain_id: str,
        candidate_chunks: list[DocChunkRecord] | None = None,
        live_mode: str = "live_base_gemma4_json",
    ) -> DomainKnowledgeBrief:
        _ = candidate_chunks
        data = json.loads(raw)
        return DomainKnowledgeBrief(
            domain_id=domain_id,
            brief_title=data["brief_title"],
            executive_summary=data["executive_summary"],
            core_findings_and_rules=data["core_findings_and_rules"],
            domain_constraints_and_caveats=["Strictly grounded to retrieved doc."],
            known_risks_and_failure_modes=["None observed."],
            sufficiency_verdict=data["sufficiency_verdict"],
            missing_aspects=data["missing_aspects"],
            verified_citations=[
                DocCitationSpan.model_validate(c) for c in data["verified_citations"]
            ],
            synthesis_mode=cast(Any, live_mode),
        )

    def _extract_cit(
        chunks_in: list[DocChunkRecord],
        max_citations: int = 1,
        all_chunks: list[DocChunkRecord] | None = None,
    ) -> list[DocCitationSpan]:
        _ = all_chunks
        return [
            _build_doc_citation_span(ch, ch.verbatim_content[:80])
            for ch in chunks_in[:max_citations]
        ]

    kb, chunks_fed, scoped_scores = synthesize_mapreduce_domain_brief(
        user_prompt="What database does Project Orion use?",
        domain_id="dom_mr",
        chunks=[c_exact, c_dist],
        doc_scores={"doc_exact": 0.9, "doc_dist": 0.4},
        multi_doc_mode=False,
        llm_complete_fn=_fake_llm,
        slicer=DeterministicSlicer(),
        extract_verified_citations_fn=_extract_cit,
        live_mode="live_base_gemma4_json",
        parse_brief_fn=_parse_brief,
    )
    assert kb is not None
    assert kb.sufficiency_verdict == "sufficient"
    assert len(kb.verified_citations) == 1
    assert kb.verified_citations[0].doc_id == "doc_exact"
    assert "doc_dist" not in scoped_scores
    assert chunks_fed >= 1
    assert len(calls) == 2

    def _hallucinating_llm(prompt: str, max_tokens: int = 1600) -> str:
        if '"documents"' in prompt:
            return json.dumps(
                {
                    "documents": [
                        {
                            "doc_id": "doc_exact",
                            "relevance": "exact",
                            "reason": "Match",
                            "extracted_facts": ["Fact 1", "Fact 2"],
                            "exact_quotes": ["Project Orion uses PostgreSQL 17 with FORCE RLS."],
                        }
                    ]
                }
            )
        return json.dumps(
            {
                "brief_title": "Hallucinated",
                "executive_summary": "Ghost DB",
                "core_findings_and_rules": ["Ghost DB"],
                "sufficiency_verdict": "sufficient",
                "missing_aspects": [],
                "verified_citations": [
                    {
                        "chunk_id": "00000000-0000-0000-0000-000000000888",
                        "doc_id": "ghost_doc",
                        "doc_title": "Ghost",
                        "source_uri": "bench://ghost",
                        "section_heading": "Sec",
                        "verbatim_quote": "Fabricated quote not in corpus.",
                    }
                ],
            }
        )

    kb_fail_closed, _, _ = synthesize_mapreduce_domain_brief(
        user_prompt="What database does Ghost use?",
        domain_id="dom_mr",
        chunks=[c_exact],
        doc_scores={"doc_exact": 0.9},
        multi_doc_mode=False,
        llm_complete_fn=_hallucinating_llm,
        slicer=DeterministicSlicer(),
        extract_verified_citations_fn=_extract_cit,
        live_mode="live_base_gemma4_json",
        parse_brief_fn=_parse_brief,
    )
    assert kb_fail_closed is not None
    assert kb_fail_closed.sufficiency_verdict == "insufficient"
    assert kb_fail_closed.verified_citations == []


def test_mapreduce_preserves_first_seen_order_when_doc_scores_empty() -> None:
    tid = uuid4()
    ranked_ids = [
        "doc_z_rank1",
        "doc_y_rank2",
        "doc_x_rank3",
        "doc_w_rank4",
        "doc_v_rank5",
        "doc_u_rank6",
        "doc_a_rank7",
    ]
    chunks = [
        _make_chunk(
            tenant_id=tid,
            domain_id="dom_ord",
            doc_id=did,
            chunk_ordinal=0,
            content=f"Evidence for {did} with latency 12ms.",
            title=did,
        )
        for did in ranked_ids
    ]
    seen_map_prompts: list[str] = []

    def _fake_llm(prompt: str, max_tokens: int = 1600) -> str:
        if '"documents"' in prompt:
            seen_map_prompts.append(prompt)
            return json.dumps(
                {
                    "documents": [
                        {
                            "doc_id": "doc_z_rank1",
                            "relevance": "exact",
                            "reason": "Top ranked doc",
                            "extracted_facts": ["Fact A", "Fact B"],
                            "exact_quotes": ["Evidence for doc_z_rank1 with latency 12ms."],
                        }
                    ]
                }
            )
        return json.dumps(
            {
                "brief_title": "Order Test",
                "executive_summary": "doc_z_rank1 latency 12ms.",
                "core_findings_and_rules": ["Evidence for doc_z_rank1 with latency 12ms."],
                "sufficiency_verdict": "sufficient",
                "missing_aspects": [],
                "verified_citations": [
                    {
                        "chunk_id": str(chunks[0].chunk_id),
                        "doc_id": "doc_z_rank1",
                        "doc_title": "doc_z_rank1",
                        "source_uri": "bench://confluence/doc_z_rank1",
                        "section_heading": "Section 0",
                        "verbatim_quote": "Evidence for doc_z_rank1 with latency 12ms.",
                    }
                ],
            }
        )

    def _parse_brief(
        raw: str,
        *,
        domain_id: str,
        candidate_chunks: list[DocChunkRecord] | None = None,
        live_mode: str = "live_base_gemma4_json",
    ) -> DomainKnowledgeBrief:
        _ = candidate_chunks
        data = json.loads(raw)
        return DomainKnowledgeBrief(
            domain_id=domain_id,
            brief_title=data["brief_title"],
            executive_summary=data["executive_summary"],
            core_findings_and_rules=data["core_findings_and_rules"],
            domain_constraints_and_caveats=["Strictly grounded."],
            known_risks_and_failure_modes=["None."],
            sufficiency_verdict=data["sufficiency_verdict"],
            missing_aspects=data["missing_aspects"],
            verified_citations=[
                DocCitationSpan.model_validate(c) for c in data["verified_citations"]
            ],
            synthesis_mode=cast(Any, live_mode),
        )

    kb, _, _ = synthesize_mapreduce_domain_brief(
        user_prompt="What is the latency?",
        domain_id="dom_ord",
        chunks=chunks,
        doc_scores={},
        multi_doc_mode=False,
        llm_complete_fn=_fake_llm,
        slicer=DeterministicSlicer(),
        extract_verified_citations_fn=lambda chs, max_citations=1, all_chunks=None: [
            _build_doc_citation_span(c, c.verbatim_content[:80]) for c in chs[:max_citations]
        ],
        live_mode="live_base_gemma4_json",
        parse_brief_fn=_parse_brief,
    )
    assert kb is not None
    assert seen_map_prompts
    assert "doc_z_rank1" in seen_map_prompts[0]
    assert "doc_a_rank7" not in "\n".join(seen_map_prompts)


def test_bound_graph_repo_unwraps_for_full_doc_hydration() -> None:
    from unittest.mock import patch

    from context_scout.agents.workflow_pkg.local_gemma_client import LocalGemmaClient

    repo = InMemoryRLSRepository()
    principal = _make_principal(scopes=["public_eng"])
    doc_chunks = [
        _make_chunk(
            tenant_id=principal.tenant_id,
            domain_id="dom_wrap",
            doc_id="doc_wrapped",
            chunk_ordinal=i,
            content=f"Wrapped doc chunk {i} with specific detail {i}.",
            title="Wrapped Doc",
        )
        for i in range(4)
    ]
    for ch in doc_chunks:
        repo.insert_doc_chunk(principal, ch)

    client = LocalGemmaClient(offline_mode=False, use_live_mlx=True)

    class _FakeBoundRepoAdapter:
        def __init__(self) -> None:
            self._repo = repo

        def search_visible_doc_chunks(self, *_a: Any, **_kw: Any) -> list[DocChunkRecord]:
            return [doc_chunks[0]]

    wrapped_repo = _FakeBoundRepoAdapter()

    def _fake_mlx(self_obj: Any, prompt: str, **_kw: Any) -> str:
        if '"documents"' in prompt:
            return json.dumps(
                {
                    "documents": [
                        {
                            "doc_id": "doc_wrapped",
                            "relevance": "exact",
                            "reason": "Direct match",
                            "extracted_facts": ["Chunk 0 detail", "Chunk 3 detail"],
                            "exact_quotes": ["Wrapped doc chunk 0 with specific detail 0."],
                        }
                    ]
                }
            )
        return json.dumps(
            {
                "brief_title": "Wrapped Doc",
                "executive_summary": "Wrapped doc chunk 0 with specific detail 0.",
                "core_findings_and_rules": ["Wrapped doc chunk 0 with specific detail 0."],
                "domain_constraints_and_caveats": ["Grounded."],
                "known_risks_and_failure_modes": ["None."],
                "sufficiency_verdict": "sufficient",
                "missing_aspects": [],
                "verified_citations": [
                    {
                        "chunk_id": str(doc_chunks[0].chunk_id),
                        "doc_id": "doc_wrapped",
                        "doc_title": "Wrapped Doc",
                        "source_uri": "bench://confluence/doc_wrapped",
                        "section_heading": "Section 0",
                        "verbatim_quote": "Wrapped doc chunk 0 with specific detail 0.",
                    }
                ],
            }
        )

    with patch.object(LocalGemmaClient, "_call_in_process_mlx", _fake_mlx):
        kb = client.generate_domain_knowledge_brief(
            user_prompt="What details are in Wrapped Doc?",
            domain_id="dom_wrap",
            repo=wrapped_repo,
            principal=principal,
        )
    assert kb is not None
    assert len(client._last_retrieved_chunks) == 4


def test_fetch_agentic_candidate_pool_title_branch_keeps_leakproof_fts_doc_guard() -> None:
    from context_scout.db.repositories import PostgresRLSRepository

    executed_sqls: list[str] = []

    class _FakeCursor:
        def fetchall(self) -> list[Any]:
            return []

    class _FakeConn:
        def execute(self, sql: str, params: Any = None) -> _FakeCursor:
            _ = params
            executed_sqls.append(sql)
            return _FakeCursor()

    repo = PostgresRLSRepository()
    repo.fetch_agentic_candidate_pool(
        cast(Any, _FakeConn()),
        "bench_redwood_512k",
        [0.1] * 768,
        ["apollo"],
        title_query="Project Apollo",
    )
    main_sql = next((s for s in executed_sqls if "_fts_mt" in s), "")
    assert main_sql
    fts_mt_block = main_sql.split("_fts_mt AS MATERIALIZED", 1)[1].split("_fts_m1", 1)[0]
    assert "dc.fts_doc @@ to_tsquery('english', %s)" in fts_mt_block
    assert "_fts_mt_title AS MATERIALIZED" in fts_mt_block


def test_extract_json_object_strips_gemma4_channel_thought_with_braces() -> None:
    from context_scout.agents.workflow_pkg.full_doc_mapreduce import _extract_json_object

    raw = '<|channel>thought\nNote {"x": 1}\n<channel|>{"documents": []}'
    assert _extract_json_object(raw) == {"documents": []}


def test_qwen38_and_qwen35_registry_byo_mlx_routing_and_think_stripping() -> None:
    import sys
    import types
    from pathlib import Path
    from unittest.mock import patch

    import yaml

    from context_scout.agents.workflow_pkg.local_gemma_client import LocalGemmaClient
    from context_scout.agents.workflow_pkg.models_and_parsing import (
        _parse_gemma4_domain_knowledge_brief,
    )

    reg_data = yaml.safe_load(Path("config/model_registry.yaml").read_text(encoding="utf-8"))
    families = {
        entry["family"]: entry["patterns"]
        for entry in reg_data["byo_open_weights"]["chat_and_code"]
    }
    assert "Qwen3.8" in families and "mlx-community/Qwen3.8-*" in families["Qwen3.8"]
    assert "Qwen3.5" in families and "mlx-community/Qwen3.5-*" in families["Qwen3.5"]

    seen_model_ids: list[str] = []
    client = LocalGemmaClient(model_id="Qwen/Qwen3.8-27B", offline_mode=False, use_live_mlx=True)

    class _FakeTok:
        def apply_chat_template(self, msgs: list[dict[str, str]], **_kw: Any) -> str:
            return msgs[0]["content"]

    def _fake_get_or_load(*, mlx_model_id: str, **_kw: Any) -> tuple[object, _FakeTok]:
        seen_model_ids.append(mlx_model_id)
        return object(), _FakeTok()

    fake_mlx = types.ModuleType("mlx_lm")
    fake_mlx.load = lambda *_a, **_kw: (object(), _FakeTok())  # type: ignore[attr-defined]
    fake_mlx.generate = lambda *_a, **_kw: "{}"  # type: ignore[attr-defined]
    had_prev_mlx = "mlx_lm" in sys.modules
    prev_mlx = sys.modules.get("mlx_lm")
    sys.modules["mlx_lm"] = fake_mlx
    try:
        from contextlib import nullcontext

        with (
            patch(
                "context_scout.tuning.train_mlx_lora.GPUMutualExclusionLock",
                return_value=nullcontext(),
            ),
            patch.object(client, "_get_or_load_mlx_model", side_effect=_fake_get_or_load),
        ):
            client._call_in_process_mlx("Hello", domain_id="bench_redwood_512k")
    finally:
        if had_prev_mlx and prev_mlx is not None:
            sys.modules["mlx_lm"] = prev_mlx
        else:
            sys.modules.pop("mlx_lm", None)
    assert seen_model_ids == ["mlx-community/Qwen3.8-27B-4bit"]

    raw_qwen = (
        '<think>Reasoning {"draft": 1}</think>\n'
        '{"brief_title": "T", "executive_summary": "S", '
        '"core_findings_and_rules": ["R"], "domain_constraints_and_caveats": ["C"], '
        '"known_risks_and_failure_modes": ["K"], "sufficiency_verdict": "sufficient", '
        '"missing_aspects": [], "verified_citations": [{"chunk_id": "c1", "doc_id": "d1", '
        '"doc_title": "T", "source_uri": "bench://confluence/d1", "section_heading": "Main", '
        '"verbatim_quote": "R"}]}'
    )
    kb = _parse_gemma4_domain_knowledge_brief(raw_qwen, domain_id="dom_q")
    assert kb is not None
    assert kb.brief_title == "T"


def test_analyze_gaps_with_llm_supports_read_full_doc_and_blocks_unpooled() -> None:
    tid = uuid4()
    c1 = _make_chunk(
        tenant_id=tid,
        domain_id="dom_g",
        doc_id="doc_pooled",
        chunk_ordinal=0,
        content="Summary of incident 42",
    )

    def _fake_gap_llm(prompt: str, max_tokens: int) -> str:
        return json.dumps(
            {
                "sufficient": False,
                "multi_doc_set_query": False,
                "missing_info": "Need full incident timeline",
                "rejected_doc_ids": ["doc_unpooled_evil"],
                "follow_ups": [
                    {"tool": "read_full_doc", "doc_id": "doc_pooled"},
                    {"tool": "read_full_doc", "doc_id": "doc_unpooled_evil"},
                ],
            }
        )

    decision, failed, inj_blocks = analyze_gaps_with_llm(
        query="What happened in incident 42?",
        ranked_docs=["doc_pooled"],
        cur_top_map={"doc_pooled": c1},
        valid_pool_doc_ids=frozenset({"doc_pooled"}),
        available_source_types=["confluence"],
        domain_id="dom_g",
        prior_queries=["incident 42"],
        hop_index=1,
        llm_complete_fn=_fake_gap_llm,
    )
    assert failed == 0
    assert inj_blocks == 1
    assert len(decision.follow_ups) == 1
    assert decision.follow_ups[0].tool == "read_full_doc"
    assert decision.follow_ups[0].doc_id == "doc_pooled"
    assert decision.rejected_doc_ids == ()
    assert isinstance(AgenticDocRetriever, type)


def test_infer_cued_source_types_and_gap_source_coverage_hint() -> None:
    from context_scout.agents.workflow_pkg.agentic_doc_tools import (
        infer_cued_source_types,
        plan_hop1_probes_with_llm,
    )

    avail = ("confluence", "gmail", "zoom", "notion", "slack", "jira", "github", "linear")
    assert infer_cued_source_types(
        "In the 2027 renewal email thread about capacity bands, what SLA was agreed?", avail
    ) == ("gmail",)
    assert infer_cued_source_types(
        "In the partner sales planning call on Zoom, what due dates were agreed?", avail
    ) == ("zoom",)
    assert infer_cued_source_types(
        "In Notion design docs, what retry cap was configured?", avail
    ) == ("notion",)
    assert infer_cued_source_types(
        "In the team chat about memes, what tagging rule was proposed?", avail
    ) == ("slack",)
    # Unavailable source types are never emitted.
    assert infer_cued_source_types("In the email thread", ("confluence", "slack")) == ()

    plan, calls, fails = plan_hop1_probes_with_llm(
        "In the renewal email thread, what p95 target was promised?",
        None,
        available_source_types=avail,
    )
    assert (calls, fails) == (0, 0)
    assert plan.source_types == ("gmail",)

    seen_prompts: list[str] = []
    tid = uuid4()
    c1 = _make_chunk(
        tenant_id=tid,
        domain_id="dom_cov",
        doc_id="doc_wiki",
        chunk_ordinal=0,
        content="Wiki overview.",
        source_type="confluence",
    )

    def _capture_gap(prompt: str, max_tokens: int) -> str:
        _ = max_tokens
        seen_prompts.append(prompt)
        return json.dumps(
            {
                "sufficient": True,
                "multi_doc_set_query": False,
                "missing_info": "",
                "follow_ups": [],
            }
        )

    analyze_gaps_with_llm(
        query="What did the renewal email thread say?",
        ranked_docs=["doc_wiki"],
        cur_top_map={"doc_wiki": c1},
        valid_pool_doc_ids=frozenset({"doc_wiki"}),
        available_source_types=["confluence", "gmail", "zoom"],
        domain_id="dom_cov",
        prior_queries=["renewal email"],
        hop_index=1,
        llm_complete_fn=_capture_gap,
    )
    assert seen_prompts
    assert "not yet in top-10: gmail, zoom" in seen_prompts[0]


def test_agentic_retriever_stratifies_hop1_rerank_pool_across_source_types() -> None:
    tid = uuid4()
    principal = _make_principal(tenant_id=tid, scopes=["public_eng"])
    # 200 confluence chunks with higher cosine + 2 gmail chunks with lower cosine:
    # stratified reservation must still include the gmail chunks in cross-encoder scoring.
    pool_rows: list[tuple[DocChunkRecord, float, int]] = []
    for i in range(200):
        ch = _make_chunk(
            tenant_id=tid,
            domain_id="dom_strat",
            doc_id=f"wiki_{i:03d}",
            chunk_ordinal=0,
            content=f"Confluence doc {i}",
            source_type="confluence",
        )
        pool_rows.append((ch, 0.90 - i * 0.001, i + 1))
    gmail_ch = _make_chunk(
        tenant_id=tid,
        domain_id="dom_strat",
        doc_id="gmail_gold",
        chunk_ordinal=0,
        content="Renewal email thread committed GPU ramp.",
        source_type="gmail",
    )
    pool_rows.append((gmail_ch, 0.40, 205))

    scored_doc_ids: list[str] = []

    class _FakeRepo:
        def fetch_agentic_candidate_pool(self, *_a: Any, **_kw: Any) -> list[Any]:
            return pool_rows

        def list_domain_source_types(self, *_a: Any, **_kw: Any) -> list[str]:
            return ["confluence", "gmail"]

    class _CaptureReranker:
        def rerank(self, _query: str, cands: list[Any]) -> list[Any]:
            from types import SimpleNamespace

            out: list[Any] = []
            for cand in cands:
                if "committed GPU ramp" in cand.text:
                    scored_doc_ids.append("gmail_gold")
                    out.append(SimpleNamespace(candidate_id=cand.candidate_id, rerank_score=0.99))
                else:
                    out.append(SimpleNamespace(candidate_id=cand.candidate_id, rerank_score=0.10))
            return out

    retriever = AgenticDocRetriever(
        repo=_FakeRepo(),
        embed_fn=lambda _q: [0.1] * 128,
        reranker=_CaptureReranker(),
        max_hops=1,
    )
    res = retriever.retrieve(
        principal=principal,
        domain_id="dom_strat",
        query="What did the renewal email say?",
        top_docs=5,
    )
    assert "gmail_gold" in scored_doc_ids
    assert res.ranked_doc_ids[0] == "gmail_gold"


def test_single_doc_hydration_budget_adapts_to_model_capacity() -> None:
    from context_scout.agents.workflow_pkg.doc_brief_synthesizer import (
        _single_doc_hydration_budget,
    )

    assert _single_doc_hydration_budget("google/gemma-4-26B-A4B-it") == (10, 9_000, 4_500, 62_000)
    assert _single_doc_hydration_budget("mlx-community/gemma-4-26b-a4b-it-4bit") == (
        10,
        9_000,
        4_500,
        62_000,
    )
    assert _single_doc_hydration_budget("mlx-community/Qwen3-8B-4bit") == (
        10,
        9_000,
        4_500,
        62_000,
    )
    assert _single_doc_hydration_budget("Qwen/Qwen3.8-27B") == (10, 9_000, 4_500, 62_000)
    assert _single_doc_hydration_budget("mlx-community/Qwen3.8-27B-4bit") == (
        10,
        9_000,
        4_500,
        62_000,
    )
    assert _single_doc_hydration_budget("google/gemma-4-31B-it") == (10, 9_000, 4_500, 62_000)


def test_agentic_retriever_survives_followup_statement_timeout() -> None:
    tid = uuid4()
    principal = _make_principal(tenant_id=tid, scopes=["public_eng"])
    ch0 = _make_chunk(
        tenant_id=tid,
        domain_id="dom_to",
        doc_id="doc_hop0",
        chunk_ordinal=0,
        content="Hop 0 primary evidence.",
    )
    calls = {"n": 0}

    class _TimeoutOnFollowupRepo:
        def fetch_agentic_candidate_pool(self, *_a: Any, **_kw: Any) -> list[Any]:
            calls["n"] += 1
            if calls["n"] == 1:
                return [(ch0, 0.92, 1)]
            raise RuntimeError("canceling statement due to statement timeout")

        def list_domain_source_types(self, *_a: Any, **_kw: Any) -> list[str]:
            return ["confluence", "gmail"]

    def _fake_llm(prompt: str, max_tokens: int) -> str:
        _ = max_tokens
        if "search query planner" in prompt:
            return json.dumps(
                {
                    "semantic_probe": None,
                    "lexical_probes": ["primary evidence"],
                    "title_query": None,
                    "source_types": [],
                    "published_after": None,
                    "published_before": None,
                    "multi_doc_enumeration": False,
                }
            )
        return json.dumps(
            {
                "sufficient": False,
                "multi_doc_set_query": False,
                "missing_info": "check gmail",
                "follow_ups": [
                    {
                        "tool": "hybrid",
                        "query": "slow gmail follow up",
                        "source_types": ["gmail"],
                        "title_query": "Slow",
                    }
                ],
            }
        )

    retriever = AgenticDocRetriever(
        repo=_TimeoutOnFollowupRepo(),
        embed_fn=lambda _q: [0.1] * 128,
        llm_complete_fn=_fake_llm,
        max_hops=2,
    )
    res = retriever.retrieve(
        principal=principal,
        domain_id="dom_to",
        query="What is the primary evidence?",
        top_docs=5,
    )
    assert res.ranked_doc_ids == ["doc_hop0"]
    assert calls["n"] >= 2
