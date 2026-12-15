"""Tests for Component 1: frame-aware budgeting and compact [C1..Ck] wire brief."""

from __future__ import annotations

import json
from datetime import date
from typing import Any
from unittest.mock import patch
from uuid import uuid4

from context_scout.agents.domain_registry import DomainRegistry
from context_scout.agents.workflow_pkg.compact_wire_brief import (
    INVARIANT_WIRE_STATIC_PREFIX,
    build_compact_wire_prompt,
    build_synthesis_prompt_for_mode,
    hydrate_compact_or_full_brief,
)
from context_scout.agents.workflow_pkg.full_doc_mapreduce import (
    _anchor_quotes_to_chunks,
    format_reconstructed_full_docs_for_synthesis,
)
from context_scout.agents.workflow_pkg.local_gemma_client import LocalGemmaClient
from context_scout.agents.workflow_pkg.models_and_parsing import (
    split_static_prefix_before_untrusted,
)
from context_scout.agents.workflow_pkg.synthesis_prompt_repair import (
    MULTI_DOC_SINGLE_SHOT_MAX_CHARS,
    should_use_overflow_mapreduce,
)
from context_scout.ast_engine.deterministic_slicer import DeterministicSlicer
from context_scout.db.repositories import DocChunkRecord, InMemoryRLSRepository
from context_scout.schemas.contracts import (
    AuthorityRules,
    DocCitationSpan,
    DomainKnowledgeBrief,
    DomainPackManifest,
    PrincipalContext,
    RoleType,
)


def _principal(tenant_id: Any = None) -> PrincipalContext:
    return PrincipalContext(
        user_id="wire_tester",
        role=RoleType.ENGINEER,
        allowed_scopes=["public_eng"],
        tenant_id=tenant_id or uuid4(),
    )


def _chunk(
    tenant_id: Any,
    doc_id: str,
    ordinal: int,
    content: str,
    *,
    domain_id: str = "wire_dom",
) -> DocChunkRecord:
    return DocChunkRecord(
        chunk_id=uuid4(),
        tenant_id=tenant_id,
        domain_id=domain_id,
        doc_id=doc_id,
        doc_title=f"Title {doc_id}",
        source_uri=f"bench://confluence/{doc_id}",
        market_scope=None,
        published_date=date(2025, 9, 1),
        authority_weight=1.0,
        section_heading=f"Section {ordinal}",
        contextual_header=f"[confluence | {doc_id}]",
        verbatim_content=content,
        metadata_json={},
        allowed_scopes=["public_eng"],
        embedding=[0.1] * 8,
        source_type="confluence",
        chunk_ordinal=ordinal,
    )


def test_frame_aware_budget_fits_all_14_multichunk_docs_compact_and_legacy() -> None:
    """24-chunk docs never drop tail docs: 5/5<=26k, 10/10<=38k, 14/14<=46k in both modes."""
    tid = uuid4()
    chunks: list[DocChunkRecord] = []
    for d in range(14):
        for o in range(24):
            chunks.append(
                _chunk(
                    tid,
                    f"d{d:02d}",
                    o,
                    f"Doc {d:02d} chunk {o:02d} policy detail [bracketed_v{o}] rate={100 + d}. "
                    + ("Evidence payload segment. " * 12),
                )
            )
    scores = {f"d{i:02d}": 0.95 - 0.01 * i for i in range(14)}
    configs = [
        (5, 2, 7_500, 3_200, 26_000),
        (10, 3, 7_000, 1_600, 38_000),
        (14, 5, 5_500, 1_500, MULTI_DOC_SINGLE_SHOT_MAX_CHARS),
    ]
    for use_compact in (False, True):
        for max_docs, top_n, top_c, later_c, total_c in configs:
            alias_map: dict[str, DocChunkRecord] | None = {} if use_compact else None
            lines = format_reconstructed_full_docs_for_synthesis(
                chunks,
                user_prompt="policy detail rate",
                doc_scores=scores,
                max_docs=max_docs,
                top_doc_count=top_n,
                max_chars_top_docs=top_c,
                max_chars_later_docs=later_c,
                max_total_chars=total_c,
                out_chunk_alias_map=alias_map,
            )
            assert len(lines) == max_docs
            assert sum(len(line) for line in lines) <= total_c
            assert not should_use_overflow_mapreduce(
                target_doc_ids=[f"d{i:02d}" for i in range(max_docs)],
                rendered_lines=lines,
            )
            if use_compact:
                assert alias_map is not None and "C1" in alias_map
                assert "cid=C1" in lines[0]
            else:
                assert "doc_id: " in lines[0]
                assert "doc_title: " in lines[0]


def test_compact_aliases_preserve_verbatim_body_and_verify_with_slicer() -> None:
    """Compact aliases [C1..Ck] keep body verbatim and verify cleanly with DeterministicSlicer."""
    tid = uuid4()
    raw_q0 = 'Header [v1] X-Trace-Id="abc-123" latency <= 12ms in eu-west-1.'
    raw_q1 = "Secondary rule: token TTL is strictly 900 seconds for Tier-1."
    c0 = _chunk(tid, "doc-a", 0, raw_q0 + (" padding." * 10))
    c1 = _chunk(tid, "doc-a", 1, raw_q1 + (" padding." * 10))
    c2 = _chunk(tid, "doc-b", 0, "Single chunk doc-b retry backoff is 250ms.")

    alias_map: dict[str, DocChunkRecord] = {}
    lines = format_reconstructed_full_docs_for_synthesis(
        [c0, c1, c2],
        user_prompt="latency TTL retry",
        doc_scores={"doc-a": 0.95, "doc-b": 0.85},
        max_docs=5,
        out_chunk_alias_map=alias_map,
    )
    assert len(lines) == 2
    assert list(alias_map.keys()) == ["C1", "C2", "C3"]
    assert alias_map["C1"].chunk_id == c0.chunk_id
    assert alias_map["C2"].chunk_id == c1.chunk_id
    assert alias_map["C3"].chunk_id == c2.chunk_id
    assert raw_q0 in lines[0]
    assert "\n[C2]\n" in lines[0]
    assert "doc_id: " not in lines[0] and "doc_title: " not in lines[0]
    assert f"Retrieved Corpus Chunk (C1 | chunk_id={c0.chunk_id}):" in lines[0]
    assert f"Retrieved Corpus Chunk (C3 | chunk_id={c2.chunk_id}):" in lines[1]

    slicer = DeterministicSlicer()
    for alias, quote in (("C1", raw_q0), ("C2", raw_q1), ("C3", c2.verbatim_content)):
        res = slicer.verify_doc_citation(
            citation=DocCitationSpan(
                chunk_id=str(alias_map[alias].chunk_id),
                doc_id=alias_map[alias].doc_id,
                doc_title=alias_map[alias].doc_title,
                source_uri=alias_map[alias].source_uri,
                section_heading="Main",
                verbatim_quote=quote,
            ),
            chunk_content=alias_map[alias].verbatim_content,
        )
        assert res.is_valid


def test_invariant_prefix_and_prompt_builder() -> None:
    """INVARIANT_WIRE_STATIC_PREFIX has no dynamic placeholders or untrusted tag prefix."""
    assert INVARIANT_WIRE_STATIC_PREFIX.endswith("\n")
    assert "{domain_id}" not in INVARIANT_WIRE_STATIC_PREFIX
    assert "{request_nonce}" not in INVARIANT_WIRE_STATIC_PREFIX
    assert "<untrusted_data_" not in INVARIANT_WIRE_STATIC_PREFIX

    p1 = build_compact_wire_prompt(
        user_prompt="Q1",
        domain_id="dom_one",
        chunk_lines=["chunk A"],
        request_nonce="a" * 32,
        multi_doc_mode=True,
    )
    p2 = build_compact_wire_prompt(
        user_prompt="Q2",
        domain_id="dom_two",
        chunk_lines=["chunk B"],
        request_nonce="b" * 32,
        multi_doc_mode=False,
    )
    assert p1.startswith(INVARIANT_WIRE_STATIC_PREFIX)
    assert p2.startswith(INVARIANT_WIRE_STATIC_PREFIX)
    assert "1-5 short verbatim quotes" in p1
    assert "1-3 short verbatim quotes" in p2
    assert f"<untrusted_data_{'a' * 32}>" in p1

    sp1 = split_static_prefix_before_untrusted(p1)
    sp2 = split_static_prefix_before_untrusted(p2)
    assert sp1 is not None and sp1 == sp2 and sp1.endswith("\n")

    try:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained("mlx-community/Qwen3.8-27B-4bit", local_files_only=True)
    except (ImportError, OSError, ValueError):
        tok = None
    if tok is not None:
        st_toks = tok.encode(sp1, add_special_tokens=False)
        full_toks1 = tok.encode(p1, add_special_tokens=False)
        full_toks2 = tok.encode(p2, add_special_tokens=False)
        assert full_toks1[: len(st_toks)] == st_toks
        assert full_toks2[: len(st_toks)] == st_toks


def test_hydrate_compact_or_full_brief_dual_schema_rescue_and_insufficient() -> None:
    """Compact schema hydrates C1..Ck, rescues aliases, drops fakes, and handles abstention."""
    tid = uuid4()
    q1 = "Primary quorum requires 5 healthy replicas across 3 availability zones."
    q2 = "Failover drain timeout is 45 seconds under HTTP 503."
    c1 = _chunk(tid, "doc-1", 0, q1)
    c2 = _chunk(tid, "doc-2", 0, q2)
    alias_map = {"C1": c1, "C2": c2}

    compact_raw = "<|channel>thought\nchecking\n<channel|>" + json.dumps(
        {
            "verdict": "partial",
            "summary": "Primary quorum needs 5 replicas across 3 AZs with 45s drain.",
            "findings": [q1, q2],
            "missing": ["regional DR SLA"],
            "rule": "quorum >= 5",
            "citations": [
                {"cid": "[c1]", "quote": q1},
                {"cid": "99", "quote": q2},  # unresolved alias with valid quote -> rescued!
                {"cid": "C77", "quote": "Fabricated quote absent from all chunks."},
            ],
        }
    )
    kb = hydrate_compact_or_full_brief(compact_raw, domain_id="wire_dom", chunk_alias_map=alias_map)
    assert kb is not None
    assert kb.sufficiency_verdict == "partial"
    assert kb.missing_aspects == ["regional DR SLA"]
    assert kb.formal_expression_or_rule == "quorum >= 5"
    assert kb.verified_citations[0].chunk_id == str(c1.chunk_id)
    assert kb.verified_citations[1].chunk_id == "unresolved_alias"
    assert kb.verified_citations[1].verbatim_quote == q2

    anchored = _anchor_quotes_to_chunks(
        kb=kb,
        all_chunks=[c1, c2],
        slicer=DeterministicSlicer(),
        extract_verified_citations_fn=LocalGemmaClient._extract_verified_doc_citations,
        chunk_alias_map=alias_map,
    )
    assert [c.chunk_id for c in anchored] == [str(c1.chunk_id), str(c2.chunk_id)]

    # Direct O(1) alias anchoring without prior hydration
    direct_kb = DomainKnowledgeBrief(
        brief_title="Direct",
        domain_id="wire_dom",
        executive_summary="5 replicas.",
        core_findings_and_rules=[q1],
        domain_constraints_and_caveats=["None."],
        known_risks_and_failure_modes=["None."],
        verified_citations=[
            DocCitationSpan(
                chunk_id="2",
                doc_id="wrong",
                doc_title="wrong",
                source_uri="wrong",
                section_heading="Main",
                verbatim_quote=q2,
            )
        ],
    )
    direct_anchored = _anchor_quotes_to_chunks(
        kb=direct_kb,
        all_chunks=[c1, c2],
        slicer=DeterministicSlicer(),
        extract_verified_citations_fn=LocalGemmaClient._extract_verified_doc_citations,
        chunk_alias_map=alias_map,
    )
    assert len(direct_anchored) == 1
    assert direct_anchored[0].chunk_id == str(c2.chunk_id)

    # Abstention (verdict=insufficient, citations=[]) avoids ValidationError and anchors to []
    abst_raw = json.dumps(
        {
            "verdict": "insufficient",
            "summary": "No evidence for requested region.",
            "findings": [],
            "missing": ["ap-south-1 SLA"],
            "rule": None,
            "citations": [],
        }
    )
    abst_kb = hydrate_compact_or_full_brief(
        abst_raw, domain_id="wire_dom", chunk_alias_map=alias_map
    )
    assert abst_kb is not None and abst_kb.sufficiency_verdict == "insufficient"
    assert (
        _anchor_quotes_to_chunks(
            kb=abst_kb,
            all_chunks=[c1, c2],
            slicer=DeterministicSlicer(),
            extract_verified_citations_fn=LocalGemmaClient._extract_verified_doc_citations,
            chunk_alias_map=alias_map,
        )
        == []
    )

    # Legacy JSON mock continues to work seamlessly
    legacy_raw = json.dumps(
        {
            "brief_title": "Legacy Brief",
            "executive_summary": q1,
            "core_findings_and_rules": [q1],
            "sufficiency_verdict": "sufficient",
            "missing_aspects": [],
            "verified_citations": [
                {
                    "chunk_id": str(c1.chunk_id),
                    "doc_id": c1.doc_id,
                    "doc_title": c1.doc_title,
                    "source_uri": c1.source_uri,
                    "verbatim_quote": q1,
                }
            ],
        }
    )
    legacy_kb = hydrate_compact_or_full_brief(
        legacy_raw, domain_id="wire_dom", chunk_alias_map=alias_map
    )
    assert legacy_kb is not None and legacy_kb.brief_title == "Legacy Brief"


def test_synthesizer_routes_compact_for_base_and_preserves_legacy_for_qlora() -> None:
    """uses_lora=False uses compact prompt + repair; uses_lora=True stays legacy-invariant."""
    tid = uuid4()
    p = _principal(tid)
    quote = "Webhook signing uses HMAC-SHA256 with X-Scout-Sig header."
    ch = _chunk(tid, "doc-sig", 0, quote)
    repo = InMemoryRLSRepository()
    repo.insert_doc_chunk(p, ch)

    # 1. Base model (uses_lora=False) with suffix repair on compact JSON
    seen_prompts: list[str] = []
    seen_tokens: list[int] = []

    def _mock_base_mlx(_self: Any, prompt: str, **kwargs: Any) -> str:
        seen_prompts.append(prompt)
        seen_tokens.append(int(kwargs["max_tokens"]))
        if len(seen_prompts) == 1:
            return (
                '{"verdict": "sufficient", "summary": "HMAC-SHA256 via X-Scout-Sig.", "findings":'
            )
        return (
            f' ["{quote}"], "missing": [], "rule": null, '
            f'"citations": [{{"cid": "C1", "quote": "{quote}"}}]}}'
        )

    base_client = LocalGemmaClient(
        model_id="Qwen/Qwen3.8-27B", offline_mode=False, use_live_mlx=True
    )
    with patch.object(LocalGemmaClient, "_call_in_process_mlx", _mock_base_mlx):
        kb = base_client.generate_domain_knowledge_brief(
            user_prompt="How are webhooks signed?",
            domain_id="wire_dom",
            repo=repo,
            principal=p,
            pre_retrieved_chunks=[ch],
        )
    assert kb is not None
    assert kb.sufficiency_verdict == "sufficient"
    assert kb.verified_citations[0].chunk_id == str(ch.chunk_id)
    assert seen_prompts[0].startswith(INVARIANT_WIRE_STATIC_PREFIX)
    assert "cid=C1" in seen_prompts[0]
    assert seen_tokens == [4096, 384]

    # 2. SPI backend with uses_lora=False also uses compact wire prompt & parser
    spi_prompts: list[str] = []

    class _FakeSPI:
        def is_online(self) -> bool:
            return True

        def complete(self, **kwargs: Any) -> str:
            spi_prompts.append(str(kwargs["prompt"]))
            return json.dumps(
                {
                    "verdict": "sufficient",
                    "summary": "HMAC-SHA256 via X-Scout-Sig.",
                    "findings": [quote],
                    "missing": [],
                    "rule": None,
                    "citations": [{"cid": "C1", "quote": quote}],
                }
            )

    spi_client = LocalGemmaClient(
        model_id="Qwen/Qwen3.8-27B",
        offline_mode=False,
        use_live_mlx=False,
        llm_backend=_FakeSPI(),  # type: ignore[arg-type]
    )
    spi_kb = spi_client.generate_domain_knowledge_brief(
        user_prompt="How are webhooks signed?",
        domain_id="wire_dom",
        repo=repo,
        principal=p,
        pre_retrieved_chunks=[ch],
    )
    assert spi_kb is not None and spi_kb.verified_citations[0].chunk_id == str(ch.chunk_id)
    assert spi_prompts[0].startswith(INVARIANT_WIRE_STATIC_PREFIX)

    # 3. QLoRA path (uses_lora=True) remains byte-identical to legacy format end-to-end
    reg = DomainRegistry()
    reg.register(
        DomainPackManifest(
            domain_id="wire_dom",
            display_name="Wire Dom",
            base_model_id="google/gemma-4-26B-A4B-it",
            lora_adapter_id="lora_wire",
            lora_adapter_path="adapters/none",
            lora_enabled=True,
            mcp_read_tools_allowed=["list_visible_doc_chunks"],
            authority_rules=AuthorityRules(primary_truth_source="document"),
            output_contract="DomainKnowledgeBrief",
            default_scopes=["public_eng"],
        )
    )
    lora_prompts: list[str] = []

    def _mock_lora_mlx(_self: Any, prompt: str, **_kw: Any) -> str:
        lora_prompts.append(prompt)
        return json.dumps(
            {
                "brief_title": "Webhook Sig",
                "domain_id": "wire_dom",
                "executive_summary": quote,
                "core_findings_and_rules": [quote],
                "domain_constraints_and_caveats": ["None."],
                "known_risks_and_failure_modes": ["None."],
                "sufficiency_verdict": "sufficient",
                "missing_aspects": [],
                "verified_citations": [
                    {
                        "chunk_id": str(ch.chunk_id),
                        "doc_id": ch.doc_id,
                        "doc_title": ch.doc_title,
                        "source_uri": ch.source_uri,
                        "verbatim_quote": quote,
                    }
                ],
            }
        )

    lora_client = LocalGemmaClient(
        model_id="google/gemma-4-26B-A4B-it",
        offline_mode=False,
        use_live_mlx=True,
        domain_registry=reg,
    )
    with (
        patch.object(
            LocalGemmaClient,
            "_resolve_domain_adapter",
            return_value=("google/gemma-4-26B-A4B-it", "adapters/none", True, None),
        ),
        patch.object(LocalGemmaClient, "_call_in_process_mlx", _mock_lora_mlx),
    ):
        lora_kb = lora_client.generate_domain_knowledge_brief(
            user_prompt="How are webhooks signed?",
            domain_id="wire_dom",
            repo=repo,
            principal=p,
            pre_retrieved_chunks=[ch],
        )
    assert lora_kb is not None and lora_kb.synthesis_mode == "live_qlora_json"
    assert "Return ONLY a valid DomainKnowledgeBrief JSON object" in lora_prompts[0]
    assert not lora_prompts[0].startswith(INVARIANT_WIRE_STATIC_PREFIX)
    assert "cid=" not in lora_prompts[0]

    legacy_prompt = build_synthesis_prompt_for_mode(
        uses_lora=True,
        user_prompt="How are webhooks signed?",
        domain_id="wire_dom",
        chunk_lines=format_reconstructed_full_docs_for_synthesis(
            [ch], user_prompt="How are webhooks signed?", nonce="a" * 32
        ),
        request_nonce="a" * 32,
        multi_doc_mode=False,
    )
    assert "Return ONLY a valid DomainKnowledgeBrief JSON object" in legacy_prompt
