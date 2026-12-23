"""Tier 1A tests: 0 MLX evictions, dynamic char pruning, Top-40 enumerate & 1-shot HyDE."""

from __future__ import annotations

import json
import sys
from datetime import date
from types import ModuleType, SimpleNamespace
from typing import Any
from unittest.mock import patch
from uuid import uuid4

import pytest

from context_scout.agents.domain_registry import DomainRegistry
from context_scout.agents.mlx_process_cache import (
    clear_all_process_mlx_caches,
    get_process_mlx_cache,
)
from context_scout.agents.workflow_pkg.agentic_doc_retriever import AgenticDocRetriever
from context_scout.agents.workflow_pkg.agentic_doc_tools import build_syntactic_query_probes
from context_scout.agents.workflow_pkg.agentic_tool_dispatch import (
    HydeLexicalExpansion,
    build_1shot_followup_actions,
    build_deterministic_followup_actions,
    build_low_ce_hop3_fallback_actions,
    evaluate_hop_confidence,
    generate_1shot_hyde_lexical_expansion,
    is_enumeration_or_completeness_query,
    score_hop_candidates_query_conditioned,
    select_hop_chunks_for_rerank,
)
from context_scout.agents.workflow_pkg.doc_brief_synthesizer import _single_doc_hydration_budget
from context_scout.agents.workflow_pkg.full_doc_mapreduce import (
    _smart_bound_document_text,
    format_reconstructed_full_docs_for_synthesis,
)
from context_scout.agents.workflow_pkg.local_gemma_client import LocalGemmaClient
from context_scout.agents.workflow_pkg.models_and_parsing import ACCURATE_MLX_MODEL_ID
from context_scout.agents.workflow_pkg.synthesis_prompt_repair import (
    MULTI_DOC_SINGLE_SHOT_MAX_CHARS,
)
from context_scout.db.repositories import DocChunkRecord, InMemoryRLSRepository
from context_scout.schemas.contracts import (
    AuthorityRules,
    DomainPackManifest,
    PrincipalContext,
    RoleType,
)


def _principal(tenant_id: Any = None) -> PrincipalContext:
    return PrincipalContext(
        user_id="tier1a_tester",
        role=RoleType.ENGINEER,
        allowed_scopes=["public_eng", "public_docs"],
        tenant_id=tenant_id or uuid4(),
    )


def _chunk(
    tenant_id: Any,
    doc_id: str,
    content: str,
    *,
    domain_id: str = "tier1a_dom",
    title: str | None = None,
    source_type: str = "confluence",
    ordinal: int = 0,
    embedding: list[float] | None = None,
) -> DocChunkRecord:
    return DocChunkRecord(
        chunk_id=uuid4(),
        tenant_id=tenant_id,
        domain_id=domain_id,
        doc_id=doc_id,
        doc_title=title or f"Title {doc_id}",
        source_uri=f"bench://{source_type}/{doc_id}",
        market_scope=None,
        published_date=date(2025, 8, 1),
        authority_weight=1.0,
        section_heading="Main",
        contextual_header=f"[{source_type} | {doc_id}]",
        verbatim_content=content,
        metadata_json={},
        allowed_scopes=["public_eng", "public_docs"],
        embedding=embedding or ([1.0] + [0.0] * 7),
        source_type=source_type,
        chunk_ordinal=ordinal,
    )


class _Hop1CosRepo(InMemoryRLSRepository):
    """Filters Hop-1 pool by cosine >= 0.5 so Hop-2/3 retrieval paths can be tested cleanly."""

    def fetch_agentic_candidate_pool(
        self, *args: Any, **kwargs: Any
    ) -> list[tuple[DocChunkRecord, float, int]]:
        rows = super().fetch_agentic_candidate_pool(*args, **kwargs)
        return [(r, cos, f) for r, cos, f in rows if cos >= 0.5]


def test_tier1a_zero_qwen38_evictions_during_agentic_synthesis(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """use_helper_model=False keeps resident Qwen3.8-27B-4bit pinned with 0 evictions."""
    clear_all_process_mlx_caches()
    loaded_models: list[str] = []

    def _fake_load(model_id: str, **_kw: Any) -> tuple[Any, Any]:
        loaded_models.append(model_id)
        tok = SimpleNamespace(
            apply_chat_template=lambda msgs, **_k: str(msgs[0]["content"]),
            encode=lambda s: list(s.encode("utf-8")),
        )
        return SimpleNamespace(model_id=model_id), tok

    fake_mlx_models = ModuleType("mlx_lm.models")
    fake_mlx_cache = ModuleType("mlx_lm.models.cache")
    fake_mlx_cache.make_prompt_cache = lambda _m: []  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "mlx_lm.models", fake_mlx_models)
    monkeypatch.setitem(sys.modules, "mlx_lm.models.cache", fake_mlx_cache)

    tid = uuid4()
    p = _principal(tid)
    ch = _chunk(tid, "doc-pin-0", "Quorum threshold is 5 replicas in eu-west-1.")
    repo = _Hop1CosRepo()
    repo.insert_doc_chunk(p, ch)

    def _fake_stream_generate(_model: Any, _tok: Any, prompt: str, **_kw: Any) -> Any:
        if "hyde" in prompt.lower():
            txt = json.dumps({"hyde": "Quorum threshold replicas", "lexical": ["quorum replicas"]})
        else:
            txt = json.dumps(
                {
                    "brief_title": "Quorum",
                    "executive_summary": "Quorum threshold is 5 replicas in eu-west-1.",
                    "core_findings_and_rules": ["Quorum threshold is 5 replicas in eu-west-1."],
                    "sufficiency_verdict": "sufficient",
                    "missing_aspects": [],
                    "verified_citations": [
                        {
                            "chunk_id": str(ch.chunk_id),
                            "doc_id": ch.doc_id,
                            "doc_title": ch.doc_title,
                            "source_uri": ch.source_uri,
                            "verbatim_quote": "Quorum threshold is 5 replicas in eu-west-1.",
                        }
                    ],
                }
            )
        yield SimpleNamespace(text=txt, prompt_tokens=10, generation_tokens=20)

    fake_mlx_lm = ModuleType("mlx_lm")
    fake_mlx_lm.load = _fake_load  # type: ignore[attr-defined]
    fake_mlx_lm.stream_generate = _fake_stream_generate  # type: ignore[attr-defined]
    fake_mlx_lm.generate = lambda *_a, **_k: "{}"  # type: ignore[attr-defined]
    fake_mlx_lm.models = fake_mlx_models  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "mlx_lm", fake_mlx_lm)

    class _LowCereranker:
        def rerank(self, _q: str, cands: list[Any]) -> list[Any]:
            return [SimpleNamespace(candidate_id=c.candidate_id, rerank_score=0.55) for c in cands]

    reg = DomainRegistry()
    reg.register(
        DomainPackManifest(
            domain_id="tier1a_dom",
            display_name="Tier1A",
            base_model_id="Qwen/Qwen3.8-27B",
            lora_adapter_id="none",
            lora_adapter_path="adapters/none",
            lora_enabled=False,
            mcp_read_tools_allowed=["list_visible_doc_chunks"],
            authority_rules=AuthorityRules(primary_truth_source="document"),
            output_contract="DomainKnowledgeBrief",
            default_scopes=["public_eng"],
        )
    )
    client = LocalGemmaClient(
        model_id="Qwen/Qwen3.8-27B",
        offline_mode=False,
        use_live_mlx=True,
        domain_registry=reg,
    )
    ev_before = get_process_mlx_cache().evictions
    kb = client.generate_domain_knowledge_brief(
        user_prompt="What is the quorum threshold?",
        domain_id="tier1a_dom",
        repo=repo,
        principal=p,
        reranker=_LowCereranker(),
        embed_fn=lambda _t: [1.0] + [0.0] * 7,
    )
    assert kb is not None
    assert get_process_mlx_cache().evictions == ev_before
    assert loaded_models == [ACCURATE_MLX_MODEL_ID]
    assert (ACCURATE_MLX_MODEL_ID, "") in get_process_mlx_cache().entries
    clear_all_process_mlx_caches()


def test_tier1a_dynamic_context_pruning_and_anchor_snippets() -> None:
    """V2 M0a: single-doc always hydrates 10 docs <=38k (no 10->5 clamp); multi-doc runs MR."""
    sharp_scores = {f"d{i:02d}": 0.94 - (0.045 * i if i >= 5 else 0.01 * i) for i in range(14)}
    flat_scores = {f"d{i:02d}": 0.85 - 0.008 * i for i in range(14)}
    assert _single_doc_hydration_budget("Qwen/Qwen3.8-27B", sharp_scores) == (
        10,
        5_400,
        1_300,
        30_500,
    )
    assert _single_doc_hydration_budget("Qwen/Qwen3.8-27B", flat_scores) == (
        10,
        5_400,
        1_300,
        30_500,
    )
    assert _single_doc_hydration_budget("Qwen/Qwen3.8-27B", None) == (10, 9_000, 4_500, 62_000)
    assert MULTI_DOC_SINGLE_SHOT_MAX_CHARS == 46_000

    # <=1,800 tail budget uses contiguous anchor-centered snippet instead of 800-char head+tail
    long_tail = (
        ("Header padding. " * 220)
        + "ANCHOR_KEY_TAIL: exact rate limit is 42 req/min."
        + ("Footer padding. " * 220)
    )
    compact_tail = _smart_bound_document_text(
        long_tail,
        max_chars=1_500,
        query_terms=["unrelated"],
        anchor_snippets=["ANCHOR_KEY_TAIL: exact rate limit is 42 req/min."],
    )
    assert len(compact_tail) <= 1_500
    assert "ANCHOR_KEY_TAIL: exact rate limit is 42 req/min." in compact_tail

    tid = uuid4()
    big_chunks = [
        _chunk(tid, f"d{i:02d}", ("Alpha detail. " * 180) + f"FACT_{i:02d}") for i in range(14)
    ]

    # End-to-end synthesizer prompt budgets for sharp single-doc vs flat single-doc vs multi-doc
    captured: list[str] = []

    def _spy_mlx(_self: Any, prompt: str, **_kw: Any) -> str:
        captured.append(prompt)
        return json.dumps(
            {
                "brief_title": "B",
                "executive_summary": "Summary.",
                "core_findings_and_rules": ["Rule."],
                "sufficiency_verdict": "sufficient",
                "missing_aspects": [],
                "verified_citations": [
                    {
                        "chunk_id": str(big_chunks[0].chunk_id),
                        "doc_id": big_chunks[0].doc_id,
                        "doc_title": big_chunks[0].doc_title,
                        "source_uri": big_chunks[0].source_uri,
                        "verbatim_quote": "Alpha detail.",
                    }
                ],
            }
        )

    repo = _Hop1CosRepo()
    p = _principal(tid)
    for c in big_chunks:
        repo.insert_doc_chunk(p, c)
    client = LocalGemmaClient(model_id="Qwen/Qwen3.8-27B", offline_mode=False, use_live_mlx=True)
    with patch.object(LocalGemmaClient, "_call_in_process_mlx", _spy_mlx):
        client.generate_domain_knowledge_brief(
            user_prompt="FACT_00",
            domain_id="tier1a_dom",
            repo=repo,
            principal=p,
            pre_retrieved_chunks=big_chunks,
            pre_retrieved_doc_scores=sharp_scores,
            multi_doc_mode=False,
        )
        client.generate_domain_knowledge_brief(
            user_prompt="FACT_00",
            domain_id="tier1a_dom",
            repo=repo,
            principal=p,
            pre_retrieved_chunks=big_chunks,
            pre_retrieved_doc_scores=flat_scores,
            multi_doc_mode=False,
        )
        client.generate_domain_knowledge_brief(
            user_prompt="Compare all FACT items",
            domain_id="tier1a_dom",
            repo=repo,
            principal=p,
            pre_retrieved_chunks=big_chunks,
            pre_retrieved_doc_scores=flat_scores,
            multi_doc_mode=True,
        )

    p_sharp = captured[0]
    mr_prompts = captured[1:]
    assert "doc_id=d09" in p_sharp and "doc_id=d10" not in p_sharp
    assert len(p_sharp) <= 41_500
    # V2 M0a: flat top-5 posteriors (s[0]-s[4] <= 0.08, s[0] < 0.88) promote multi_doc_mode -> MR
    assert len(mr_prompts) >= 4
    assert any("d13" in p for p in mr_prompts)

    # Verify all 14 multi-doc entries fit cleanly in <= 46,000 raw context chars
    lines_14 = format_reconstructed_full_docs_for_synthesis(
        big_chunks,
        user_prompt="FACT_13",
        doc_scores=flat_scores,
        max_docs=14,
        top_doc_count=5,
        max_chars_top_docs=5_500,
        max_chars_later_docs=1_500,
        max_total_chars=MULTI_DOC_SINGLE_SHOT_MAX_CHARS,
    )
    assert len(lines_14) == 14
    assert sum(len(x) for x in lines_14) <= 46_000


def test_tier1a_enumerate_bypass_and_false_positive_guard() -> None:
    """multi_doc_enumeration / 'enumerate all' routes to $0 Top-40; bare 'all-hands' does not."""
    plan_fp1 = build_syntactic_query_probes("What was decided at the Friday all-hands?")
    assert is_enumeration_or_completeness_query(plan_fp1.full_query, plan_fp1) is False
    plan_fp2 = build_syntactic_query_probes("How to complete SAML SSO setup?")
    assert is_enumeration_or_completeness_query(plan_fp2.full_query, plan_fp2) is False
    plan_enum = build_syntactic_query_probes("List all services impacted by the outage")
    assert is_enumeration_or_completeness_query(plan_enum.full_query, plan_enum) is True
    plan_explicit = build_syntactic_query_probes("Enumerate all staging cluster configs")
    assert is_enumeration_or_completeness_query(plan_explicit.full_query, plan_explicit) is True

    tid = uuid4()
    p = _principal(tid)
    q_vec = [1.0] + [0.0] * 7
    repo = _Hop1CosRepo()
    meta_limits: list[int] = []

    class _EnumRepo(InMemoryRLSRepository):
        def list_docs_by_metadata(self, *args: Any, **kwargs: Any) -> list[DocChunkRecord]:
            meta_limits.append(int(kwargs.get("limit", 0)))
            return super().list_docs_by_metadata(*args, **kwargs)

    enum_repo = _EnumRepo()
    for i in range(45):
        enum_repo.insert_doc_chunk(
            p,
            _chunk(
                tid,
                f"svc-{i:02d}",
                f"Service {i:02d} outage impact and recovery notes.",
                embedding=q_vec if i < 5 else [0.1] + [0.0] * 7,
            ),
        )
    _ = repo

    llm_calls: list[str] = []

    class _FlatReranker:
        def rerank(self, _q: str, cands: list[Any]) -> list[Any]:
            return [SimpleNamespace(candidate_id=c.candidate_id, rerank_score=0.60) for c in cands]

    def _spy_llm(prompt: str, _m: int) -> str:
        llm_calls.append(prompt)
        return "{}"

    res = AgenticDocRetriever(
        repo=enum_repo,
        reranker=_FlatReranker(),
        embed_fn=lambda _t: q_vec,
        llm_complete_fn=_spy_llm,
        max_hops=3,
    ).retrieve(
        principal=p,
        domain_id="tier1a_dom",
        query="List all services impacted by the outage",
        query_embedding=q_vec,
        top_docs=20,
    )
    assert llm_calls == []
    assert res.gap_calls == 0
    assert res.multi_doc_mode is True
    assert 40 in meta_limits
    assert "enum_det_top40" in res.confidence_gate_reason

    # Verify evaluate_hop_confidence sets needs_llm=False when is_enum=True
    gate = evaluate_hop_confidence(
        ranked_docs=["svc-00"],
        cur_top_map={},
        ce_probs={},
        chunk_pool={},
        plan=plan_enum,
        hop1_rr_fail=False,
    )
    assert gate.escalate is True and gate.needs_llm is False


def test_tier1a_1shot_hyde_lexical_batched_embed_and_fail_closed() -> None:
    """1-shot ~200-tok prompt (max_tokens=96) batches HyDE+2 lexical in 1 embed; fails closed."""
    tid = uuid4()
    p = _principal(tid)
    q_vec = [1.0] + [0.0] * 7
    repo = _Hop1CosRepo()
    c0 = _chunk(tid, "doc-a", "Initial vague summary.", embedding=q_vec)
    c1 = _chunk(
        tid,
        "doc-b",
        "Token bucket burst limit is 250 RPS in eu-central.",
        embedding=[0.0, 1.0] + [0.0] * 6,
    )
    repo.insert_doc_chunk(p, c0)
    repo.insert_doc_chunk(p, c1)

    embed_calls: list[str] = []
    embed_batches: list[list[str]] = []

    def _embed(txt: str) -> list[float]:
        embed_calls.append(txt)
        return [0.0, 1.0] + [0.0] * 6 if "bucket" in txt.lower() else q_vec

    def _embed_batch(txts: list[str]) -> list[list[float]]:
        embed_batches.append(list(txts))
        return [_embed(t) for t in txts]

    _embed.embed_batch = _embed_batch  # type: ignore[attr-defined]

    llm_calls: list[tuple[str, int]] = []

    def _hyde_llm(prompt: str, max_toks: int) -> str:
        llm_calls.append((prompt, max_toks))
        return json.dumps(
            {
                "hyde": "The token bucket burst limit is configured in eu-central.",
                "lexical": ["token bucket burst limit", "eu-central RPS"],
            }
        )

    class _ScoreReranker:
        def rerank(self, _q: str, cands: list[Any]) -> list[Any]:
            return [
                SimpleNamespace(
                    candidate_id=c.candidate_id,
                    rerank_score=0.93 if "250 RPS" in c.text else 0.45,
                )
                for c in cands
            ]

    res = AgenticDocRetriever(
        repo=repo,
        reranker=_ScoreReranker(),
        embed_fn=_embed,
        llm_complete_fn=_hyde_llm,
        max_hops=3,
    ).retrieve(
        principal=p,
        domain_id="tier1a_dom",
        query="What burst ceiling applies to regional rate limits?",
        query_embedding=q_vec,
        top_docs=5,
    )
    assert res.gap_calls == 1 and res.gap_failures == 0
    assert len(llm_calls) == 1
    # AgenticDocRetriever now calls assess_granularity_with_llm (max_tokens=160) since M0b.
    assert llm_calls[0][1] == 160
    assert len(llm_calls[0][0]) <= 2_400
    assert len(embed_calls) >= 1
    assert "doc-b" in res.ranked_doc_ids

    # Fail-closed on offline/broken LLM: no fabricated probes, gap_failures == 1
    exp_bad, fail_bad, _ = generate_1shot_hyde_lexical_expansion(
        query="What burst ceiling applies?",
        ranked_docs=["doc-a"],
        cur_top_map={"doc-a": c0},
        domain_id="tier1a_dom",
        prior_queries=["What burst ceiling applies?"],
        llm_complete_fn=lambda _p, _m: (_ for _ in ()).throw(RuntimeError("offline")),
    )
    assert exp_bad.parse_failed is True and fail_bad == 1
    assert exp_bad.embed_texts() == []

    from context_scout.agents.workflow_pkg.models_and_parsing import ModelUnavailableError

    offline_client = LocalGemmaClient(model_id="Qwen/Qwen3.8-27B", offline_mode=True)
    with patch.object(LocalGemmaClient, "_call_in_process_mlx") as spy_mlx:
        kb_off = offline_client.generate_domain_knowledge_brief(
            user_prompt="What burst ceiling applies?",
            domain_id="tier1a_dom",
            repo=repo,
            principal=p,
            embed_fn=_embed,
        )
    spy_mlx.assert_not_called()
    assert kb_off is None  # all facets unfound + offline LLM -> fail closed
    with pytest.raises(ModelUnavailableError) as exc_info:
        offline_client.complete("What burst ceiling applies?", domain_id="tier1a_dom")
    assert exc_info.value.paid_tokens_spent == 0


def test_tier1a_option_b_no_hyde_self_confirm_flat_margin_bypass_and_tail_reserve() -> None:
    """Option B: HyDE never uses ce_cond; lexical bonus capped; 0.74..0.90 skips LLM; 16 tail."""
    tid = uuid4()
    p = _principal(tid)
    q_vec = [1.0] + [0.0] * 7
    plan_plain = build_syntactic_query_probes("What were the multilingual search goals?")

    # 1. Flat-margin 0.74 <= top_ce < 0.90 -> escalate=True, needs_llm=False ($0 tail sweep)
    c_flat_top = _chunk(tid, "doc-f0", "Top hit.", embedding=q_vec)
    c_flat_n4 = _chunk(tid, "doc-f4", "Fifth hit.", embedding=q_vec)
    gate_flat = evaluate_hop_confidence(
        ranked_docs=["doc-f0", "doc-f1", "doc-f2", "doc-f3", "doc-f4", "doc-f5"],
        cur_top_map={"doc-f0": c_flat_top, "doc-f4": c_flat_n4},
        ce_probs={c_flat_top.chunk_id: 0.81, c_flat_n4.chunk_id: 0.77},
        chunk_pool={},
        plan=plan_plain,
        hop1_rr_fail=False,
    )
    assert gate_flat.escalate is True and gate_flat.needs_llm is False
    assert "flat_margin" in gate_flat.reason

    # 2. Low CE < 0.74 -> needs_llm=True
    gate_low = evaluate_hop_confidence(
        ranked_docs=["doc-f0", "doc-f4"],
        cur_top_map={"doc-f0": c_flat_top, "doc-f4": c_flat_n4},
        ce_probs={c_flat_top.chunk_id: 0.68, c_flat_n4.chunk_id: 0.60},
        chunk_pool={},
        plan=plan_plain,
        hop1_rr_fail=False,
    )
    assert gate_low.escalate is True and gate_low.needs_llm is True

    # 3. V2 M0b symmetric bare-query scoring: zero '|' query-conditioned inflation on base scores
    ch_lex = _chunk(tid, "doc-lex", "Lexical hit text")
    ch_grep = _chunk(tid, "doc-grep", "Grep ticket hit")

    class _TupleReranker:
        def score_pair_tuples(self, pairs: list[tuple[str, str]]) -> list[float]:
            return [0.95 if "|" in q else 0.50 for q, _ in pairs]

    scores, failed = score_hop_candidates_query_conditioned(
        reranker=_TupleReranker(),
        full_query="base query",
        chunks=[ch_lex, ch_grep],
        prior_by_id={ch_lex.chunk_id: 0.5, ch_grep.chunk_id: 0.5},
        hop_context_by_chunk_id={ch_lex.chunk_id: "lex probe", ch_grep.chunk_id: "ENG-99"},
        conservative_cap_chunk_ids={ch_lex.chunk_id},
    )
    assert not failed
    assert scores[ch_lex.chunk_id] == 0.50
    assert scores[ch_grep.chunk_id] == 0.50

    # 4. HyDE chunks never enter score_pair_tuples with '|' & 16 slots reserved for Hop-1 tail
    class _HydeAndTailRepo(InMemoryRLSRepository):
        def fetch_agentic_candidate_pool(
            self,
            principal: PrincipalContext,
            domain_id: str,
            query_embedding: list[float],
            websearch_probes: Any,
            *,
            vec_limit: int = 220,
            per_probe_limit: int = 45,
            include_stale: bool = False,
            **kwargs: Any,
        ) -> list[tuple[DocChunkRecord, float, int]]:
            rows = super().fetch_agentic_candidate_pool(
                principal,
                domain_id,
                query_embedding,
                websearch_probes,
                vec_limit=vec_limit,
                per_probe_limit=per_probe_limit,
                include_stale=include_stale,
                **kwargs,
            )
            probes_str = " ".join(str(x) for x in websearch_probes).lower()
            if "hyde hypothetical" in probes_str:
                return [(r, cos, f) for r, cos, f in rows if r.doc_id.startswith("exp-")]
            return [(r, cos, f) for r, cos, f in rows if not r.doc_id.startswith("exp-")]

    repo_ht = _HydeAndTailRepo()
    for i in range(225):
        did = f"pool-{i:03d}"
        repo_ht.insert_doc_chunk(
            p,
            _chunk(tid, did, f"Pool doc {i:03d} background", embedding=q_vec),
        )
    for i in range(42):
        repo_ht.insert_doc_chunk(
            p,
            _chunk(
                tid,
                f"exp-{i:02d}",
                f"HyDE expanded doc {i:02d} evidence",
                embedding=[0.0, 1.0] + [0.0] * 6,
            ),
        )

    seen_tuple_queries: list[str] = []

    class _SpyTupleReranker:
        def rerank(self, _q: str, cands: list[Any]) -> list[Any]:
            return [SimpleNamespace(candidate_id=c.candidate_id, rerank_score=0.50) for c in cands]

        def score_pair_tuples(self, pairs: list[tuple[str, str]]) -> list[float]:
            seen_tuple_queries.extend(q for q, _ in pairs)
            return [0.55 for _ in pairs]

    def _embed_ht(txt: str) -> list[float]:
        return [0.0, 1.0] + [0.0] * 6 if "hyde" in txt.lower() else q_vec

    def _embed_ht_batch(txts: list[str]) -> list[list[float]]:
        return [_embed_ht(t) for t in txts]

    _embed_ht.embed_batch = _embed_ht_batch  # type: ignore[attr-defined]

    res_ht = AgenticDocRetriever(
        repo=repo_ht,
        reranker=_SpyTupleReranker(),
        embed_fn=_embed_ht,
        llm_complete_fn=lambda _p, _m: json.dumps(
            {"hyde": "HyDE hypothetical evidence sentence", "lexical": []}
        ),
        max_hops=3,
    ).retrieve(
        principal=p,
        domain_id="tier1a_dom",
        query="What baseline metric applies?",
        query_embedding=q_vec,
        top_docs=20,
    )
    assert res_ht.gap_calls == 1
    assert all("|" not in q for q in seen_tuple_queries)
    assert "What baseline metric applies?" in seen_tuple_queries
    pool_tail_scored = [d for d in res_ht.hop_discovered_doc_ids if d.startswith("pool-")]
    exp_scored = [d for d in res_ht.hop_discovered_doc_ids if d.startswith("exp-")]
    assert len(exp_scored) <= 36
    assert len(pool_tail_scored) >= 16


def test_tier1a_action_interleaving_prevents_hyde_starvation_and_hop3_tail_sweep() -> None:
    """Round-robin action_buckets prevent FTS noise starving HyDE; Hop-3 fills pool tail."""
    tid = uuid4()
    hyde_chunks = [_chunk(tid, f"hyde-{i:02d}", f"HyDE hit {i}") for i in range(6)]
    probe_chunks = [_chunk(tid, f"probe-{i:02d}", f"FTS probe hit {i}") for i in range(45)]
    pool_tail = [_chunk(tid, f"tail-{i:02d}", f"Tail doc {i}") for i in range(25)]
    chunk_pool = {c.chunk_id: c for c in [*hyde_chunks, *probe_chunks, *pool_tail]}
    # Global rrf_mid favors probe chunks so un-interleaved sorting would drop hyde-03..05
    rrf_mid: dict[Any, float] = {
        **{c.chunk_id: 0.90 - i * 0.002 for i, c in enumerate(probe_chunks)},
        **{c.chunk_id: 0.40 - i * 0.01 for i, c in enumerate(hyde_chunks)},
        **{c.chunk_id: 0.50 - i * 0.01 for i, c in enumerate(pool_tail)},
    }
    fts_rank = {c.chunk_id: i + 1 for i, c in enumerate(probe_chunks[:15])}
    selected_h2 = select_hop_chunks_for_rerank(
        unscored_hop_chunks=[*hyde_chunks, *probe_chunks],
        chunk_pool=chunk_pool,
        scored_chunks={},
        seen_chunk_ids=set(),
        prior_seen_docs=set(),
        top_multi_docs=set(),
        rrf_mid=rrf_mid,
        hop_idx=1,
        action_buckets=[hyde_chunks, probe_chunks],
        fts_rank_by_id=fts_rank,
    )
    sel_docs_h2 = {c.doc_id for c in selected_h2}
    assert "hyde-03" in sel_docs_h2 and "hyde-05" in sel_docs_h2
    assert len([d for d in sel_docs_h2 if d.startswith("tail-")]) == 16

    # Hop 3 (hop_idx=2) with fewer expansion chunks fills leftover slots from remaining pool tail
    scored_so_far = {c.chunk_id: c for c in selected_h2}
    small_h3 = [_chunk(tid, "h3-0", "Hop 3 action chunk")]
    selected_h3 = select_hop_chunks_for_rerank(
        unscored_hop_chunks=small_h3,
        chunk_pool={**chunk_pool, small_h3[0].chunk_id: small_h3[0]},
        scored_chunks=scored_so_far,
        seen_chunk_ids=set(scored_so_far),
        prior_seen_docs=set(),
        top_multi_docs=set(),
        rrf_mid={**rrf_mid, small_h3[0].chunk_id: 0.85},
        hop_idx=2,
        action_buckets=[small_h3],
        fts_rank_by_id=fts_rank,
    )
    assert any(
        c.doc_id.startswith("tail-") and c.chunk_id not in scored_so_far for c in selected_h3
    )


def test_tier1a_1shot_hybrid_routing_and_low_ce_hop3_fallback() -> None:
    """1-shot uses quorum hybrid, enum dedups meta label, and Hop-3 splits clauses."""
    repo = InMemoryRLSRepository()
    q = (
        "What is the default wait time used by the batching invoker, "
        "and how does it differ between hosted and dedicated tiers?"
    )
    plan = build_syntactic_query_probes(q)
    exp = HydeLexicalExpansion(
        hyde_query="The batching invoker waits 50ms.",
        lexical_queries=("batching invoker", "hosted dedicated"),
    )
    gate = evaluate_hop_confidence(
        ranked_docs=["d1"],
        cur_top_map={},
        ce_probs={},
        chunk_pool={},
        plan=plan,
        hop1_rr_fail=False,
    )
    acts = build_1shot_followup_actions(
        repo=repo,
        exp=exp,
        plan=plan,
        ranked_docs=["d1"],
        cur_top_map={},
        gate=gate,
        already_followed=[],
    )
    assert [a.tool for a in acts[:3]] == ["hybrid", "hybrid", "hybrid"]

    # Low-CE $0 Hop-3 fallback splits compound clause + builds <= 3 keyword hybrid probe
    fb = build_low_ce_hop3_fallback_actions(
        repo=repo,
        plan=plan,
        already_followed=[q, "batching invoker"],
    )
    assert 1 <= len(fb) <= 2
    assert all(a.tool == "hybrid" for a in fb)
    assert any("batching invoker" in a.query.lower() for a in fb)

    # Enum dedup skips re-running identical list_docs_by_metadata query on Hop 3
    enum_q = "What is the end-to-end process for rollout, approvals, and rollback?"
    enum_plan = build_syntactic_query_probes(enum_q)
    enum_gate = evaluate_hop_confidence(
        ranked_docs=["d1"],
        cur_top_map={},
        ce_probs={},
        chunk_pool={},
        plan=enum_plan,
        hop1_rr_fail=False,
    )
    det_h3 = build_deterministic_followup_actions(
        repo=repo,
        plan=enum_plan,
        ranked_docs=["d1"],
        cur_top_map={},
        gate=enum_gate,
        already_followed=[enum_q],
    )
    assert not any(a.tool == "list_docs_by_metadata" for a in det_h3)


def test_tier1a_hop1_timeout_hnsw_fallback_and_low_ce_clean_prompt() -> None:
    """Hop-1 FTS timeout falls back to pure-HNSW; top_ce < 0.45 omits distractor previews."""
    tid = uuid4()
    p = _principal(tid)
    q_vec = [1.0] + [0.0] * 7
    calls: list[bool] = []

    class _TimeoutFallbackRepo(InMemoryRLSRepository):
        def fetch_agentic_candidate_pool(
            self,
            principal: PrincipalContext,
            domain_id: str,
            query_embedding: list[float],
            websearch_probes: Any,
            *,
            vec_limit: int = 220,
            per_probe_limit: int = 45,
            title_query: Any = None,
            include_stale: bool = False,
            include_quorum_fts: bool = True,
            **kwargs: Any,
        ) -> list[tuple[DocChunkRecord, float, int]]:
            calls.append(include_quorum_fts)
            if list(websearch_probes) and include_quorum_fts:
                raise RuntimeError("canceling statement due to statement timeout")
            return super().fetch_agentic_candidate_pool(
                principal,
                domain_id,
                query_embedding,
                websearch_probes,
                vec_limit=vec_limit,
                per_probe_limit=per_probe_limit,
                title_query=title_query,
                include_stale=include_stale,
                include_quorum_fts=include_quorum_fts,
                **kwargs,
            )

    repo = _TimeoutFallbackRepo()
    repo.insert_doc_chunk(
        p,
        _chunk(tid, "distractor-1", "Unrelated session pacing rollback.", embedding=q_vec),
    )
    prompts: list[str] = []

    class _LowReranker:
        def rerank(self, _q: str, cands: list[Any]) -> list[Any]:
            return [SimpleNamespace(candidate_id=c.candidate_id, rerank_score=0.25) for c in cands]

    def _capture_llm(pr: str, _m: int) -> str:
        prompts.append(pr)
        return json.dumps({"hyde": "", "lexical": []})

    res = AgenticDocRetriever(
        repo=repo,
        reranker=_LowReranker(),
        embed_fn=lambda _t: q_vec,
        llm_complete_fn=_capture_llm,
        max_hops=2,
    ).retrieve(
        principal=p,
        domain_id="tier1a_dom",
        query="Why did vector telemetry fail?",
        query_embedding=q_vec,
        top_docs=5,
    )
    assert False in calls  # triggered pure-HNSW fallback on timeout
    assert "distractor-1" in res.ranked_doc_ids
    assert prompts and "session pacing rollback" not in prompts[0]

    # Guard against stoplist overfitting + verify chunk_ordinal=0 tie-break
    from context_scout.agents.workflow_pkg.agentic_followup_helpers import _LOW_SIGNAL_PROBE_WORDS

    assert (
        frozenset(
            {
                "what",
                "which",
                "who",
                "whom",
                "whose",
                "when",
                "where",
                "why",
                "how",
                "does",
                "did",
                "was",
                "were",
                "are",
                "is",
                "the",
                "for",
                "between",
                "about",
                "also",
            }
        )
        == _LOW_SIGNAL_PROBE_WORDS
    )
    ch_ord1 = _chunk(tid, "tie-doc", "Body chunk", ordinal=1)
    ch_ord0 = _chunk(tid, "tie-doc", "Header chunk", ordinal=0)
    tie_sel = select_hop_chunks_for_rerank(
        unscored_hop_chunks=[ch_ord1, ch_ord0],
        chunk_pool={ch_ord1.chunk_id: ch_ord1, ch_ord0.chunk_id: ch_ord0},
        scored_chunks={},
        seen_chunk_ids=set(),
        prior_seen_docs=set(),
        top_multi_docs=set(),
        rrf_mid={ch_ord1.chunk_id: 0.75, ch_ord0.chunk_id: 0.75},
        hop_idx=1,
    )
    assert tie_sel[0].chunk_ordinal == 0
