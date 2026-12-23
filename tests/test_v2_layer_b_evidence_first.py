"""Unit tests for Wave 1 Track 1B: Layer B cache fix, Evidence-First wire, O(n) align & B=4 MR."""

from __future__ import annotations

import json
import subprocess
import sys
from datetime import date
from types import ModuleType
from typing import Any
from unittest.mock import patch
from uuid import uuid4

from context_scout.agents.mlx_process_cache import (
    clear_all_process_mlx_caches,
    get_helper_mlx_cache,
    get_process_mlx_cache,
)
from context_scout.agents.workflow_pkg import synthesis_prompt_repair as spr
from context_scout.agents.workflow_pkg.compact_wire_brief import (
    INVARIANT_WIRE_STATIC_PREFIX,
    build_compact_wire_prompt,
    hydrate_compact_or_full_brief,
)
from context_scout.agents.workflow_pkg.doc_brief_synthesizer import _single_doc_hydration_budget
from context_scout.agents.workflow_pkg.evidence_first_mapreduce import (
    MapDocExtraction,
    _anchor_quotes_to_chunks,
    _merge_doc_evidence_metadata,
    align_quote_span_to_chunk_content,
    apply_false_abstention_guard,
    synthesize_mapreduce_domain_brief,
)
from context_scout.agents.workflow_pkg.full_doc_mapreduce import (
    format_reconstructed_full_docs_for_synthesis,
)
from context_scout.agents.workflow_pkg.local_gemma_client import LocalGemmaClient
from context_scout.agents.workflow_pkg.mlx_batch_inference import (
    BatchHookState,
    BatchSynthesisItem,
    _SynthesisPromptCaptured,
    batch_hook_context,
    compute_prompt_sha256,
)
from context_scout.agents.workflow_pkg.models_and_parsing import (
    ACCURATE_MLX_MODEL_ID,
    _parse_gemma4_domain_knowledge_brief,
)
from context_scout.ast_engine.deterministic_slicer import DeterministicSlicer
from context_scout.db.repositories import (
    DocChunkRecord,
    InMemoryRLSRepository,
    PostgresRLSRepository,
)
from context_scout.evals.enterprise_rag_bench.fast_loop_subsets import (
    CachedLayerAEntry,
    build_live_mlx_complete_fn,
    extract_layer_b_pack_result,
    select_export_document_ids,
)
from context_scout.evals.enterprise_rag_bench.layer_b_microbatch import (
    MicrobatchQuerySpec,
    run_bench_workflow_microbatch,
)
from context_scout.schemas.contracts import (
    DocCitationSpan,
    DomainKnowledgeBrief,
    ImplementationContextPack,
    PreFlightValidationReport,
    PrincipalContext,
    RoleType,
)


def _principal(tid: Any = None) -> PrincipalContext:
    return PrincipalContext(
        user_id="v2_layerb_tester",
        role=RoleType.ENGINEER,
        allowed_scopes=["public_eng"],
        tenant_id=tid or uuid4(),
    )


def _chunk(
    tid: Any,
    doc_id: str,
    ordinal: int,
    content: str,
    *,
    source_type: str = "confluence",
    section_heading: str = "Main",
    published_date: date | None = None,
    metadata_json: dict[str, Any] | None = None,
) -> DocChunkRecord:
    return DocChunkRecord(
        chunk_id=uuid4(),
        tenant_id=tid,
        domain_id="v2_dom",
        doc_id=doc_id,
        doc_title=f"Title {doc_id}",
        source_uri=f"bench://{source_type}/{doc_id}",
        market_scope=None,
        published_date=published_date,
        authority_weight=1.0,
        section_heading=section_heading,
        contextual_header=f"[{source_type} | {doc_id}]",
        verbatim_content=content,
        metadata_json=metadata_json or {},
        allowed_scopes=["public_eng"],
        embedding=[0.1] * 8,
        source_type=source_type,
        chunk_ordinal=ordinal,
    )


def test_sev0_helper_cache_never_evicts_reranker_and_batch_hook_runs_under_4096(
    monkeypatch: Any,
) -> None:
    """Qwen3.8-27B stays out of helper cache; batch hook works below 4096 tokens."""
    clear_all_process_mlx_caches()
    reranker_id = "mlx-community/Qwen3-Reranker-4B-mxfp8"
    primary_id = "mlx-community/Qwen3.8-27B-4bit"
    compact_id = "mlx-community/gemma-4-e4b-it-4bit"

    get_helper_mlx_cache().get_or_load(reranker_id, loader_fn=lambda m, **_kw: ("rerank_m", "tok"))
    assert (reranker_id, "") in get_helper_mlx_cache().entries

    client = LocalGemmaClient(model_id=primary_id, offline_mode=False, use_live_mlx=True)
    client._get_or_load_mlx_model(
        primary_id,
        cache_key="k1",
        adapter_path=None,
        loader_fn=lambda m, **_kw: (f"m:{m}", "tok"),
        use_helper_slot=True,
    )
    assert (reranker_id, "") in get_helper_mlx_cache().entries
    assert (primary_id, "") in get_process_mlx_cache().entries
    assert get_helper_mlx_cache().evictions == 0

    client._get_or_load_mlx_model(
        compact_id,
        cache_key="k2",
        adapter_path=None,
        loader_fn=lambda m, **_kw: (f"m:{m}", "tok"),
        use_helper_slot=False,
    )
    assert (compact_id, "") in get_helper_mlx_cache().entries

    # Batch hook captures and replays max_tokens=768..1024 cleanly
    prompt = "Stage-M shard prompt"
    with batch_hook_context(BatchHookState(mode="capture")):
        try:
            client._call_in_process_mlx(prompt, domain_id="v2_dom", max_tokens=768)
            raise AssertionError("Expected _SynthesisPromptCaptured")
        except _SynthesisPromptCaptured as cap:
            assert cap.max_tokens == 768

    replay = BatchHookState(
        mode="replay",
        expected_prompt_sha256=compute_prompt_sha256(prompt),
        precomputed_text='{"documents": []}',
    )
    with batch_hook_context(replay):
        out = client._call_in_process_mlx(prompt, domain_id="v2_dom", max_tokens=1024)
        assert out == '{"documents": []}'
        assert replay.consumed is True

    # fast_loop_subsets use_helper routing keeps resident Qwen3.8 unless override is set
    seen_use_helper: list[tuple[bool, str | None]] = []

    def _spy_call(_self: Any, _p: str, **kw: Any) -> str:
        seen_use_helper.append((bool(kw.get("use_helper_model")), kw.get("model_id_override")))
        return "ok"

    monkeypatch.delenv("SCOUT_BENCH_HELPER_MODEL_ID", raising=False)
    with patch.object(LocalGemmaClient, "_call_in_process_mlx", _spy_call):
        fn = build_live_mlx_complete_fn(domain_id="v2_dom", principal=_principal())
        assert fn("probe", 256) == "ok"
    assert seen_use_helper == [(False, None)]

    monkeypatch.setenv("SCOUT_BENCH_HELPER_MODEL_ID", compact_id)
    with patch.object(LocalGemmaClient, "_call_in_process_mlx", _spy_call):
        fn2 = build_live_mlx_complete_fn(domain_id="v2_dom", principal=_principal())
        assert fn2("probe", 256) == "ok"
    assert seen_use_helper[-1] == (True, compact_id)
    clear_all_process_mlx_caches()


def test_evidence_first_wire_schema_and_dual_alias_resolution() -> None:
    """Wire schema puts doc_evidence first, verdict last, removes 2-5 cap, resolves D/C/dsid."""
    assert '"doc_evidence"' in INVARIANT_WIRE_STATIC_PREFIX
    prefix = INVARIANT_WIRE_STATIC_PREFIX
    assert prefix.index('"doc_evidence"') < prefix.index('"summary"')
    assert prefix.index('"findings"') < prefix.index('"verdict"')
    assert "2-5 concise" not in INVARIANT_WIRE_STATIC_PREFIX
    assert "RESOLVE_CONFLICTS" in INVARIANT_WIRE_STATIC_PREFIX
    assert "SECOND_VALUE" in INVARIANT_WIRE_STATIC_PREFIX

    tid = uuid4()
    q1 = "Primary SLA latency is 12ms in eu-west-1 as of 2025-04-01."
    q2 = "Legacy SLA latency was 40ms prior to 2025-01-01."
    c1 = _chunk(tid, "dsid_alpha_11", 0, q1)
    c2 = _chunk(tid, "dsid_beta_22", 0, q2)
    alias_map: dict[str, DocChunkRecord] = {}
    lines = format_reconstructed_full_docs_for_synthesis(
        [c1, c2],
        user_prompt="What is current SLA latency?",
        doc_scores={"dsid_alpha_11": 0.95, "dsid_beta_22": 0.85},
        out_chunk_alias_map=alias_map,
    )
    assert "did=D1" in lines[0] and "did=D2" in lines[1]
    assert list(alias_map.keys()) == ["C1", "C2"]
    prompt = build_compact_wire_prompt(
        user_prompt="What is current SLA latency?",
        domain_id="v2_dom",
        chunk_lines=lines,
        request_nonce="a" * 32,
        multi_doc_mode=True,
    )
    assert prompt.startswith(INVARIANT_WIRE_STATIC_PREFIX)

    wire_json = json.dumps(
        {
            "doc_evidence": [
                {
                    "doc_id": "D1",
                    "cid": "C99",
                    "relevance": "exact",
                    "date": "2025-04-01",
                    "entity": "Gateway",
                    "facts": ["Current SLA latency is 12ms in eu-west-1."],
                    "quote": q1,
                },
                {
                    "doc_id": "dsid_beta_22",
                    "cid": "",
                    "relevance": "supporting",
                    "date": "2025-01-01",
                    "entity": "Gateway",
                    "facts": ["Legacy SLA latency was 40ms prior to 2025-01-01."],
                    "quote": q2,
                },
                {
                    "doc_id": "D9",
                    "cid": "C9",
                    "relevance": "distractor",
                    "facts": ["Unrelated billing info."],
                    "quote": "Unrelated.",
                },
            ],
            "summary": "Current SLA is 12ms in eu-west-1 (superseding 40ms pre-2025-01-01).",
            "findings": [],
            "rule": None,
            "missing": [],
            "verdict": "sufficient",
        }
    )
    kb = hydrate_compact_or_full_brief(
        wire_json, domain_id="v2_dom", chunk_alias_map=alias_map, candidate_chunks=[c1, c2]
    )
    assert kb is not None
    assert [c.doc_id for c in kb.verified_citations] == ["dsid_alpha_11", "dsid_beta_22"]
    assert len(kb.core_findings_and_rules) == 2
    ev_meta = json.loads(str(kb.structured_metadata["_doc_evidence_json"]))
    assert [e["doc_id"] for e in ev_meta] == ["dsid_alpha_11", "dsid_beta_22"]


def test_on_token_window_alignment_false_abstention_guard_and_export() -> None:
    """O(n) align rescues drifted quotes; insufficient->partial; export honors facts."""
    tid = uuid4()
    raw_content = (
        '["Header: ops\\nThe gateway SLA guarantees **99.95%** uptime '
        'in eu-west-1 (Tier-1) starting 2025-03-01."]'
    )
    c1 = _chunk(tid, "dsid_gw", 0, raw_content)
    c2 = _chunk(
        tid,
        "dsid_sup",
        0,
        "Secondary failover region is us-east-2 with 45 second drain timeout.",
    )
    c3 = _chunk(tid, "dsid_unused", 0, "Unrelated retention policy is 365 days.")
    slicer = DeterministicSlicer()

    # Quote differs in punctuation, bolding, and first 60 chars vs raw JSON array
    drifted_quote = "gateway SLA guarantees 99.95% uptime in eu west 1 Tier 1"
    aligned = align_quote_span_to_chunk_content(drifted_quote, c1.verbatim_content, slicer=slicer)
    assert aligned is not None
    assert slicer.verify_quote(aligned, c1.verbatim_content, is_doc_prose=True).is_valid

    # Pessimistic verdict="insufficient" with verified quote + findings downgrades to "partial"
    pessimistic_kb = DomainKnowledgeBrief(
        brief_title="Gateway SLA",
        domain_id="v2_dom",
        executive_summary="Gateway SLA guarantees 99.95% uptime in eu-west-1 (Tier-1).",
        core_findings_and_rules=["Gateway SLA guarantees 99.95% uptime in eu-west-1 (Tier-1)."],
        domain_constraints_and_caveats=["Tier-1 only."],
        known_risks_and_failure_modes=["None."],
        sufficiency_verdict="insufficient",
        verified_citations=[
            DocCitationSpan(
                chunk_id="unresolved",
                doc_id="dsid_gw",
                doc_title="Title dsid_gw",
                source_uri="bench://confluence/dsid_gw",
                section_heading="Main",
                verbatim_quote=drifted_quote,
            )
        ],
    )
    anchored = _anchor_quotes_to_chunks(
        kb=pessimistic_kb,
        all_chunks=[c1, c2, c3],
        slicer=slicer,
        extract_verified_citations_fn=LocalGemmaClient._extract_verified_doc_citations,
    )
    assert len(anchored) == 1
    assert anchored[0].chunk_id == str(c1.chunk_id)
    apply_false_abstention_guard(pessimistic_kb, anchored)
    assert pessimistic_kb.sufficiency_verdict == "partial"

    # True abstention when 0 verified items and empty findings
    abst_kb = hydrate_compact_or_full_brief(
        json.dumps(
            {
                "doc_evidence": [],
                "summary": "No evidence found.",
                "findings": [],
                "rule": None,
                "missing": ["all"],
                "verdict": "insufficient",
            }
        ),
        domain_id="v2_dom",
        chunk_alias_map={"C1": c1},
    )
    assert abst_kb is not None
    assert (
        _anchor_quotes_to_chunks(
            kb=abst_kb,
            all_chunks=[c1],
            slicer=slicer,
            extract_verified_citations_fn=LocalGemmaClient._extract_verified_doc_citations,
        )
        == []
    )
    apply_false_abstention_guard(abst_kb, [])
    assert abst_kb.sufficiency_verdict == "insufficient"

    # Export all exact/supporting doc_ids with facts in answer, regardless of multi_doc_mode
    ev_items = [
        {
            "doc_id": "dsid_gw",
            "relevance": "exact",
            "facts": ["Gateway SLA guarantees 99.95% uptime in eu-west-1."],
        },
        {
            "doc_id": "dsid_sup",
            "relevance": "supporting",
            "facts": ["Secondary failover region is us-east-2 with 45 second drain timeout."],
        },
        {
            "doc_id": "dsid_unused",
            "relevance": "supporting",
            "facts": ["Retention policy is 365 days."],
        },
    ]
    ans = (
        "Gateway SLA guarantees 99.95% uptime in eu-west-1; "
        "failover region us-east-2 uses a 45 second drain timeout."
    )
    for mdm in (False, True):
        exported = select_export_document_ids(
            abstained=False,
            verified_citation_doc_ids=["dsid_gw"],
            supporting_doc_ids=["dsid_gw", "dsid_sup", "dsid_unused", "dsid_tail_pad"],
            retriever_doc_scores={
                "dsid_gw": 0.94,
                "dsid_sup": 0.78,
                "dsid_unused": 0.70,
                "dsid_tail_pad": 0.91,
            },
            multi_doc_mode=mdm,
            doc_evidence=ev_items,
            answer_text=ans,
        )
        assert exported == ["dsid_gw", "dsid_sup"]
        assert "dsid_unused" not in exported and "dsid_tail_pad" not in exported

    # Fallback Stage-M item with no verified quote must NEVER enter _doc_evidence_json
    fb_kb = pessimistic_kb.model_copy(
        update={"sufficiency_verdict": "partial", "verified_citations": anchored}
    )
    _merge_doc_evidence_metadata(
        fb_kb,
        [
            MapDocExtraction(
                doc_id="dsid_unused",
                relevance="partial_context",
                reason="fallback_unparsed_map_item",
                extracted_facts=["Retention policy is 365 days."],
                exact_quotes=[],
                envelope=None,
                chunks=[c3],
            )
        ],
        slicer=slicer,
        chunks_by_doc={"dsid_gw": [c1], "dsid_unused": [c3]},
    )
    assert "_doc_evidence_json" not in (fb_kb.structured_metadata or {})

    pack = ImplementationContextPack(
        trace_id=str(uuid4()),
        user_task="SLA",
        architectural_execution_plan=["Check SLA"],
        local_tokens_consumed=10,
        pack_token_count=40,
        domain_id="v2_dom",
        supporting_doc_citations=anchored,
        preflight_report=PreFlightValidationReport(
            passed=True, normalized_rrf_score=0.92, citations_verified_100_pct=True
        ),
        domain_knowledge_brief=pessimistic_kb.model_copy(
            update={
                "executive_summary": ans,
                "synthesis_mode": "live_base_gemma4_json",
                "structured_metadata": {"_doc_evidence_json": json.dumps(ev_items)},
            }
        ),
    )
    abstained, _ans_out, pack_docs, _mode = extract_layer_b_pack_result(pack, multi_doc_mode=False)
    assert abstained is False
    assert pack_docs == ["dsid_gw", "dsid_sup"]

    # End-to-end single-shot false-abstention suppression via LocalGemmaClient
    repo_fa = InMemoryRLSRepository()
    p_fa = _principal(tid)
    repo_fa.insert_doc_chunk(p_fa, c1)
    client_fa = LocalGemmaClient(
        model_id=ACCURATE_MLX_MODEL_ID, offline_mode=False, use_live_mlx=True
    )

    def _pessimistic_mlx(_self: Any, _prompt: str, **_kw: Any) -> str:
        return json.dumps(
            {
                "doc_evidence": [
                    {
                        "doc_id": "D1",
                        "cid": "C1",
                        "relevance": "exact",
                        "facts": ["Gateway SLA guarantees 99.95% uptime in eu-west-1."],
                        "quote": drifted_quote,
                    }
                ],
                "summary": "Gateway SLA guarantees 99.95% uptime in eu-west-1.",
                "findings": ["Gateway SLA guarantees 99.95% uptime in eu-west-1."],
                "rule": None,
                "missing": ["sla penalty"],
                "verdict": "insufficient",
            }
        )

    with patch.object(LocalGemmaClient, "_call_in_process_mlx", _pessimistic_mlx):
        kb_fa = client_fa.generate_domain_knowledge_brief(
            user_prompt="What is the gateway SLA?",
            domain_id="v2_dom",
            repo=repo_fa,
            principal=p_fa,
            pre_retrieved_chunks=[c1],
            multi_doc_mode=False,
        )
    assert kb_fa is not None
    assert kb_fa.sufficiency_verdict == "partial"
    assert len(kb_fa.verified_citations) == 1


def test_hydration_promotion_sql_whole_record_and_within_query_b4_mapreduce() -> None:
    """Deletes sharp clamp, promotes multi_doc, inverts SQL <=8 whole-record, runs B=4 Stage-M."""
    assert not hasattr(spr, "is_sharp_single_doc_posterior")
    sharp = {f"d{i}": 0.96 - (0.05 * i if i >= 5 else 0.01 * i) for i in range(12)}
    assert spr.resolve_adaptive_single_max_docs(sharp, model_id=ACCURATE_MLX_MODEL_ID) == 10
    assert (
        spr.resolve_adaptive_single_max_docs(
            sharp, model_id=ACCURATE_MLX_MODEL_ID, multi_doc_mode=True
        )
        == 14
    )
    assert _single_doc_hydration_budget(ACCURATE_MLX_MODEL_ID, sharp)[0] == 10

    tid = uuid4()
    # Calibrated promotion: top1 < 0.88 and >=3 competitive docs, else sharp winner stays False
    flat = {f"d{i}": 0.84 - 0.015 * i for i in range(5)}
    assert spr.should_promote_post_retrieval_multi_doc(flat) is True
    sharp_multi_src = [
        _chunk(tid, "d0", 0, "Winner", source_type="confluence"),
        _chunk(tid, "d1", 0, "Noise 1", source_type="slack"),
        _chunk(tid, "d2", 0, "Noise 2", source_type="github"),
        _chunk(tid, "d3", 0, "Noise 3", source_type="jira"),
        _chunk(tid, "d4", 0, "Noise 4", source_type="gmail"),
    ]
    assert (
        spr.should_promote_post_retrieval_multi_doc(
            {"d0": 0.95, "d1": 0.86, "d2": 0.85, "d3": 0.84, "d4": 0.83}, sharp_multi_src
        )
        is False
    )
    multi_src_qual = [
        _chunk(tid, "d1", 0, "A", source_type="slack"),
        _chunk(tid, "d2", 0, "B", source_type="github"),
        _chunk(tid, "d3", 0, "C", source_type="confluence"),
    ]
    assert (
        spr.should_promote_post_retrieval_multi_doc(
            {"d1": 0.84, "d2": 0.80, "d3": 0.76}, multi_src_qual
        )
        is True
    )
    dated_chunks = [
        _chunk(
            tid,
            f"d{i}",
            0,
            f"Date: 2025-0{i + 1}-10\nFact {i}.",
            source_type="confluence",
        )
        for i in range(3)
    ]
    assert (
        spr.should_promote_post_retrieval_multi_doc(
            {"d0": 0.85, "d1": 0.82, "d2": 0.79}, dated_chunks
        )
        is True
    )
    assert (
        spr.should_promote_post_retrieval_multi_doc(None, user_prompt="Project Alpha status?")
        is True
    )

    # SQL priority inversion check
    seen_sqls: list[str] = []

    class _FakeCur:
        def fetchall(self) -> list[Any]:
            return []

    class _FakeConn:
        def execute(self, sql: str, _params: Any = None) -> _FakeCur:
            seen_sqls.append(sql)
            return _FakeCur()

    pg_repo = PostgresRLSRepository()
    pg_repo.fetch_full_documents_by_ids(
        _FakeConn(),  # type: ignore[arg-type]
        "v2_dom",
        ["doc_long"],
        max_chunks_per_doc=12,
        anchor_ordinals_by_doc={"doc_long": [20]},
    )
    assert seen_sqls
    assert "dc._cnt <= 8 OR dc._doc_rn <=" in seen_sqls[0]
    assert "s._match_sec" in seen_sqls[0]
    assert "s.chunk_ordinal = s._max_ord" in seen_sqls[0]
    assert "ABS(s.chunk_ordinal - ax.a_ord) <= 2" in seen_sqls[0]

    # Map-Reduce triggers on multi_doc_mode=True or >34k chars and executes B=4 Stage-M -> 1 Stage-R
    assert spr.should_use_overflow_mapreduce(
        target_doc_ids=["d1", "d2"], rendered_lines=["a", "b"], multi_doc_mode=True
    )
    assert spr.should_use_overflow_mapreduce(
        target_doc_ids=["d1"], rendered_lines=["a"], hydrated_chars=34_001
    )

    docs_12 = [
        _chunk(tid, f"d{i:02d}", 0, f"Document d{i:02d} threshold is {10 + i}ms.")
        for i in range(12)
    ]
    repo = InMemoryRLSRepository()
    p = _principal(tid)
    for ch in docs_12:
        repo.insert_doc_chunk(p, ch)

    batch_calls: list[dict[str, Any]] = []
    reduce_calls: list[str] = []

    def _fake_batch(_self: Any, prompts: Any, **kw: Any) -> list[BatchSynthesisItem]:
        batch_calls.append({"n": len(prompts), "kw": kw})
        outs = []
        for idx, _p in enumerate(prompts):
            outs.append(
                BatchSynthesisItem(
                    text=json.dumps(
                        {
                            "documents": [
                                {
                                    "doc_id": f"d{idx * 4:02d}",
                                    "relevance": "exact",
                                    "reason": "Direct match",
                                    "extracted_facts": [f"Threshold is {10 + idx * 4}ms."],
                                    "exact_quotes": [
                                        f"Document d{idx * 4:02d} threshold is {10 + idx * 4}ms."
                                    ],
                                }
                            ]
                        }
                    ),
                    telemetry={"batch_size": len(prompts)},
                )
            )
        return outs

    def _fake_single(_self: Any, prompt: str, **kw: Any) -> str:
        reduce_calls.append(prompt)
        return json.dumps(
            {
                "doc_evidence": [
                    {
                        "doc_id": "D1",
                        "cid": "C1",
                        "relevance": "exact",
                        "facts": ["Threshold is 10ms."],
                        "quote": "Document d00 threshold is 10ms.",
                    }
                ],
                "summary": "Document d00 threshold is 10ms.",
                "findings": ["Threshold is 10ms."],
                "rule": None,
                "missing": [],
                "verdict": "sufficient",
            }
        )

    client = LocalGemmaClient(model_id=ACCURATE_MLX_MODEL_ID, offline_mode=False, use_live_mlx=True)
    scores_12 = {f"d{i:02d}": 0.90 - 0.01 * i for i in range(12)}
    with (
        patch.object(LocalGemmaClient, "complete_in_process_mlx_batch", _fake_batch),
        patch.object(LocalGemmaClient, "_call_in_process_mlx", _fake_single),
    ):
        kb = client.generate_domain_knowledge_brief(
            user_prompt="Summarize all thresholds across docs",
            domain_id="v2_dom",
            repo=repo,
            principal=p,
            pre_retrieved_chunks=docs_12,
            pre_retrieved_doc_scores=scores_12,
            multi_doc_mode=True,
        )
    assert kb is not None
    assert len(batch_calls) == 1
    assert batch_calls[0]["n"] == 3  # 12 docs / 4 per shard = 3 Stage-M shards in 1 B=4 call
    assert batch_calls[0]["kw"]["completion_batch_size"] == 3
    assert batch_calls[0]["kw"]["max_tokens"] == 1024
    assert len(reduce_calls) == 1
    assert kb.sufficiency_verdict == "sufficient"
    assert kb.verified_citations[0].doc_id == "d00"
    _ = (synthesize_mapreduce_domain_brief, _parse_gemma4_domain_knowledge_brief, ModuleType)


def test_direct_import_no_circular_crash_and_microbatch_mr_no_hash_drift() -> None:
    """Direct import has zero circular crash; Map-Reduce inside microbatch batch_size=2 works."""
    subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import context_scout.agents.workflow_pkg.compact_wire_brief; "
                "import context_scout.agents.workflow_pkg.evidence_first_mapreduce"
            ),
        ],
        check=True,
    )

    tid = uuid4()
    p = _principal(tid)
    docs_8 = [
        _chunk(tid, f"mb_d{i}", 0, f"Microbatch doc mb_d{i} quota is {20 + i} req/s.")
        for i in range(8)
    ]
    repo = InMemoryRLSRepository()
    for ch in docs_8:
        repo.insert_doc_chunk(p, ch)
    scores = {f"mb_d{i}": 0.84 - 0.01 * i for i in range(8)}
    entry = CachedLayerAEntry(
        query_id="q_mr_mb",
        ranked_doc_ids=[f"mb_d{i}" for i in range(8)],
        doc_scores=scores,
        chunks=docs_8,
        multi_doc_mode=True,
    )
    client = LocalGemmaClient(model_id=ACCURATE_MLX_MODEL_ID, offline_mode=False, use_live_mlx=True)
    batch_calls: list[int] = []

    def _fake_batch(_self: Any, prompts: Any, **_kw: Any) -> list[BatchSynthesisItem]:
        batch_calls.append(len(prompts))
        return [
            BatchSynthesisItem(
                text=json.dumps(
                    {
                        "documents": [
                            {
                                "doc_id": f"mb_d{idx * 4}",
                                "relevance": "exact",
                                "reason": "Match",
                                "extracted_facts": [f"Quota is {20 + idx * 4} req/s."],
                                "exact_quotes": [
                                    f"Microbatch doc mb_d{idx * 4} quota is {20 + idx * 4} req/s."
                                ],
                            }
                        ]
                    }
                ),
                telemetry={"batch_size": len(prompts)},
            )
            for idx, _ in enumerate(prompts)
        ]

    def _fake_single(_self: Any, _prompt: str, **_kw: Any) -> str:
        return json.dumps(
            {
                "doc_evidence": [
                    {
                        "doc_id": "D1",
                        "cid": "C1",
                        "relevance": "exact",
                        "facts": ["Quota is 20 req/s."],
                        "quote": "Microbatch doc mb_d0 quota is 20 req/s.",
                    }
                ],
                "summary": "Quota is 20 req/s.",
                "findings": ["Quota is 20 req/s."],
                "rule": None,
                "missing": [],
                "verdict": "sufficient",
            }
        )

    from context_scout.agents.domain_registry import DomainRegistry
    from context_scout.agents.workflow_pkg.workflow_runner import ScoutWorkflow
    from context_scout.schemas.contracts import AuthorityRules, DomainPackManifest

    reg = DomainRegistry()
    reg.register(
        DomainPackManifest(
            domain_id="v2_dom",
            display_name="V2 Dom",
            base_model_id=ACCURATE_MLX_MODEL_ID,
            lora_adapter_id="none",
            lora_adapter_path="adapters/none",
            lora_enabled=False,
            mcp_read_tools_allowed=["list_visible_doc_chunks"],
            authority_rules=AuthorityRules(primary_truth_source="document"),
            output_contract="DomainKnowledgeBrief",
            default_scopes=["public_eng"],
        )
    )
    wf = ScoutWorkflow(registry=reg, repo=repo, local_client=client)
    seen_results: list[Any] = []
    with (
        patch.object(LocalGemmaClient, "complete_in_process_mlx_batch", _fake_batch),
        patch.object(LocalGemmaClient, "_call_in_process_mlx", _fake_single),
    ):
        run_bench_workflow_microbatch(
            wf,
            queries=[
                MicrobatchQuerySpec(
                    query_id="q_mr_mb",
                    prompt="Summarize all quotas across docs",
                    cached_entry=entry,
                )
            ],
            principal=p,
            domain_id="v2_dom",
            batch_size=2,
            on_result=lambda _spec, res: seen_results.append(res),
        )
    assert batch_calls == [2]  # 8 docs / 4 per shard = 2 shards in 1 within-query B=4 batch
    assert len(seen_results) == 1
    assert seen_results[0].domain_knowledge_brief.sufficiency_verdict == "sufficient"


def test_sev0_gated_delta_linear_attn_avoids_masked_batch_cliff_and_records_mr_telemetry(
    monkeypatch: Any,
) -> None:
    """SEV-0: GatedDeltaNet models avoid masked batch_generate cliff; compact-wire MR logs flag."""
    import sys
    from types import ModuleType, SimpleNamespace

    from context_scout.agents.mlx_process_cache import clear_all_process_mlx_caches
    from context_scout.agents.workflow_pkg.mlx_batch_inference import run_mlx_batch_completions
    from context_scout.agents.workflow_pkg.mlx_synthesis_telemetry import (
        get_mlx_synthesis_telemetry,
        record_mlx_synthesis_telemetry,
        reset_mlx_synthesis_telemetry,
    )

    clear_all_process_mlx_caches()
    batch_gen_calls: list[int] = []
    stream_gen_calls: list[str] = []

    class _FakeTok:
        bos_token = None
        eos_token_ids = (1,)

        @staticmethod
        def apply_chat_template(msgs: Any, **_kw: Any) -> str:
            return str(msgs[0]["content"])

        @staticmethod
        def encode(s: str, **_kw: Any) -> list[int]:
            return [ord(c) for c in s[:32]]

    class _FakeGatedDeltaModel:
        layers = (SimpleNamespace(is_linear=True, linear_attn=SimpleNamespace()),)

    class _FakeStandardAttnModel:
        layers = (SimpleNamespace(is_linear=False, self_attn=SimpleNamespace()),)

    active_model: list[Any] = [_FakeGatedDeltaModel()]

    class _FakeLRU:
        def __init__(self, **_kw: Any) -> None:
            self.nbytes = 0

        def __len__(self) -> int:
            return 0

        def fetch_nearest_cache(self, _mk: int, toks: list[int]) -> tuple[Any, list[int]]:
            return None, list(toks)

        def insert_cache(self, *_a: Any, **_kw: Any) -> None:
            pass

    fake_cache = ModuleType("mlx_lm.models.cache")
    fake_cache.LRUPromptCache = _FakeLRU  # type: ignore[attr-defined]
    fake_cache.make_prompt_cache = lambda *_a, **_k: []  # type: ignore[attr-defined]
    fake_cache.can_trim_prompt_cache = lambda _c: False  # type: ignore[attr-defined]
    fake_cache.trim_prompt_cache = lambda _c, _n: 0  # type: ignore[attr-defined]
    fake_models = ModuleType("mlx_lm.models")
    fake_models.cache = fake_cache  # type: ignore[attr-defined]
    fake_mlx = ModuleType("mlx_lm")
    fake_mlx.models = fake_models  # type: ignore[attr-defined]
    fake_mlx.load = lambda *_a, **_k: (active_model[0], _FakeTok())  # type: ignore[attr-defined]

    def _spy_batch_gen(_m: Any, _t: Any, prompts_tok: Any, **_kw: Any) -> Any:
        batch_gen_calls.append(len(prompts_tok))
        return SimpleNamespace(
            texts=['{"documents": []}' for _ in prompts_tok],
            token_ids=[[1, 2] for _ in prompts_tok],
            stats=SimpleNamespace(
                wall_time=0.1,
                prompt_tps=200.0,
                generation_tps=20.0,
                peak_memory=1.0,
                prompt_time=0.05,
            ),
        )

    def _spy_stream_gen(_m: Any, _t: Any, **kw: Any) -> Any:
        stream_gen_calls.append(str(kw.get("prompt")))
        yield SimpleNamespace(text='{"documents": []}', prompt_tokens=16, generation_tokens=4)

    fake_mlx.batch_generate = _spy_batch_gen  # type: ignore[attr-defined]
    fake_mlx.stream_generate = _spy_stream_gen  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "mlx_lm", fake_mlx)
    monkeypatch.setitem(sys.modules, "mlx_lm.models", fake_models)
    monkeypatch.setitem(sys.modules, "mlx_lm.models.cache", fake_cache)

    client_gd = LocalGemmaClient(
        model_id="mlx-community/Qwen3.8-27B-4bit", offline_mode=False, use_live_mlx=True
    )
    reset_mlx_synthesis_telemetry()
    items_gd = run_mlx_batch_completions(client_gd, ["shard 1", "shard 2"], max_tokens=256)
    assert len(items_gd) == 2
    assert batch_gen_calls == []  # GatedDeltaNet MUST NOT enter masked batch_generate
    assert len(stream_gen_calls) == 2
    assert get_mlx_synthesis_telemetry()["llm_calls"] == 2

    clear_all_process_mlx_caches()
    active_model[0] = _FakeStandardAttnModel()
    client_std = LocalGemmaClient(
        model_id="mlx-community/gemma-4-26b-a4b-it-4bit", offline_mode=False, use_live_mlx=True
    )
    items_std = run_mlx_batch_completions(client_std, ["shard A", "shard B"], max_tokens=256)
    assert len(items_std) == 2
    assert batch_gen_calls == [2]  # Standard attention model uses B=4 batch_generate

    # Compact-wire Map-Reduce sets used_overflow_mapreduce=True in telemetry
    tid = uuid4()
    p = _principal(tid)
    repo = InMemoryRLSRepository()
    docs_8 = [_chunk(tid, f"mrd{i}", 0, f"Doc mrd{i} limit is {i + 5}s.") for i in range(8)]
    for ch in docs_8:
        repo.insert_doc_chunk(p, ch)
    reset_mlx_synthesis_telemetry()

    def _mr_single(_self: Any, prompt: str, **_kw: Any) -> str:
        record_mlx_synthesis_telemetry(
            model_id="mlx-community/Qwen3.8-27B-4bit",
            prompt_chars=len(prompt),
            prompt_tokens=100,
            output_tokens=40,
            ttft_ms=10.0,
            prefill_tps=400.0,
            decode_tps=18.0,
            synthesis_total_ms=50.0,
            peak_metal_mb=1024.0,
            prompt=prompt,
        )
        return json.dumps(
            {
                "doc_evidence": [
                    {
                        "doc_id": "D1",
                        "cid": "C1",
                        "relevance": "exact",
                        "facts": ["Doc mrd0 limit is 5s."],
                        "quote": "Doc mrd0 limit is 5s.",
                    }
                ],
                "summary": "Doc mrd0 limit is 5s.",
                "findings": ["Doc mrd0 limit is 5s."],
                "rule": None,
                "missing": [],
                "verdict": "sufficient",
            }
        )

    with patch.object(LocalGemmaClient, "_call_in_process_mlx", _mr_single):
        kb_mr = client_gd.generate_domain_knowledge_brief(
            user_prompt="List all limits across docs",
            domain_id="v2_dom",
            repo=repo,
            principal=p,
            pre_retrieved_chunks=docs_8,
            pre_retrieved_doc_scores={f"mrd{i}": 0.85 - 0.01 * i for i in range(8)},
            multi_doc_mode=True,
        )
    assert kb_mr is not None
    assert get_mlx_synthesis_telemetry()["used_overflow_mapreduce"] is True
    import context_scout.agents.workflow_pkg.mlx_streaming_cache as _sc

    _sc._KV_PREFIX_STORE = None
    clear_all_process_mlx_caches()
