"""PR-4 tests: margin-adaptive synthesis, fuzzy citation repair, overflow MR & suffix repair."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from typing import Any
from unittest.mock import patch
from uuid import uuid4

from context_scout.agents.domain_registry import DomainRegistry
from context_scout.agents.workflow_pkg.doc_brief_synthesizer import BRIEF_SYNTHESIS_MAX_TOKENS
from context_scout.agents.workflow_pkg.full_doc_mapreduce import (
    _anchor_quotes_to_chunks,
    _smart_bound_document_text,
    format_reconstructed_full_docs_for_synthesis,
)
from context_scout.agents.workflow_pkg.local_gemma_client import LocalGemmaClient
from context_scout.agents.workflow_pkg.synthesis_prompt_repair import (
    JSON_FULL_FALLBACK_REPAIR_MAX_TOKENS,
    JSON_SUFFIX_REPAIR_MAX_TOKENS,
    build_json_suffix_repair_prompt,
    build_synthesis_grounding_rules,
    resolve_adaptive_single_max_docs,
    should_use_overflow_mapreduce,
)
from context_scout.agents.workflow_pkg.workflow_runner import ScoutWorkflow
from context_scout.ast_engine.deterministic_slicer import DeterministicSlicer
from context_scout.db.repositories import DocChunkRecord, InMemoryRLSRepository
from context_scout.evals.enterprise_rag_bench.fast_loop_subsets import (
    CachedLayerAEntry,
    resolve_prompt_fed_doc_ids,
    select_export_document_ids,
)
from context_scout.schemas.contracts import (
    AuthorityRules,
    DocCitationSpan,
    DomainKnowledgeBrief,
    DomainPackManifest,
    PrincipalContext,
    RoleType,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _chunk(
    tenant_id: Any,
    doc_id: str,
    content: str,
    *,
    ordinal: int = 0,
    domain_id: str = "enterprise_docs_scout",
) -> DocChunkRecord:
    return DocChunkRecord(
        chunk_id=uuid4(),
        tenant_id=tenant_id,
        domain_id=domain_id,
        doc_id=doc_id,
        doc_title=f"Title {doc_id}",
        source_uri=f"bench://confluence/{doc_id}",
        market_scope=None,
        published_date=date(2025, 5, 1),
        authority_weight=1.0,
        section_heading="Main",
        contextual_header=f"[confluence | 2025-05-01 | {doc_id}]",
        verbatim_content=content,
        metadata_json={},
        allowed_scopes=["public_eng"],
        embedding=[0.1] * 8,
        source_type="confluence",
        chunk_ordinal=ordinal,
    )


def _registry(domain_id: str, model_id: str = "Qwen/Qwen3.8-27B") -> DomainRegistry:
    reg = DomainRegistry(REPO_ROOT / "domains")
    reg.register(
        DomainPackManifest(
            domain_id=domain_id,
            display_name="PR4 Test Docs",
            base_model_id=model_id,
            lora_adapter_id="none",
            lora_adapter_path="adapters/none",
            lora_enabled=False,
            mcp_read_tools_allowed=["list_visible_doc_chunks"],
            authority_rules=AuthorityRules(primary_truth_source="document"),
            output_contract="DomainKnowledgeBrief",
            default_scopes=["public_eng"],
        )
    )
    return reg


def test_margin_adaptive_single_max_docs_and_fast_loop_export_parity() -> None:
    """V2 M0a: single-doc always hydrates 10 docs (14 multi-doc); verified export never pads."""
    ultra_sharp = {f"d{i:02d}": 0.94 - (0.045 * i if i >= 5 else 0.01 * i) for i in range(12)}
    assert resolve_adaptive_single_max_docs(ultra_sharp, model_id="Qwen/Qwen3.8-27B") == 10

    moderate_sharp = {f"d{i:02d}": 0.90 - 0.03 * i for i in range(12)}
    assert resolve_adaptive_single_max_docs(moderate_sharp, model_id="Qwen/Qwen3.8-27B") == 10

    very_flat = {f"d{i:02d}": 0.85 - 0.008 * i for i in range(12)}
    assert resolve_adaptive_single_max_docs(very_flat, model_id="Qwen/Qwen3.8-27B") == 10
    assert (
        resolve_adaptive_single_max_docs(
            very_flat, model_id="Qwen/Qwen3.8-27B", multi_doc_mode=True
        )
        == 14
    )
    assert (
        resolve_adaptive_single_max_docs(
            very_flat, model_id="mlx-community/gemma-4-26b-a4b-it-4bit"
        )
        == 10
    )

    tid = uuid4()
    chunks = [_chunk(tid, f"d{i:02d}", f"Content {i}") for i in range(12)]
    ultra_sharp_tail = {
        "d00": 0.94,
        "d01": 0.86,
        "d02": 0.84,
        "d03": 0.83,
        "d04": 0.82,
        "d05": 0.74,
        "d06": 0.73,
        "d07": 0.72,
        "d08": 0.71,
        "d09": 0.70,
    }
    entry = CachedLayerAEntry("q", [c.doc_id for c in chunks], ultra_sharp_tail, chunks, False)
    fed = resolve_prompt_fed_doc_ids(entry, multi_doc_mode=False, model_id="Qwen/Qwen3.8-27B")
    assert fed == [f"d{i:02d}" for i in range(10)]
    exported = select_export_document_ids(
        abstained=False,
        verified_citation_doc_ids=["d00"],
        supporting_doc_ids=["d00", "d01"],
        retriever_doc_scores=ultra_sharp_tail,
        prompt_fed_doc_ids=fed,
        multi_doc_mode=False,
    )
    assert "d08" not in exported and "d09" not in exported

    # V2 M0a: verified citation stops uncited score-padding even when multi_doc_mode=True
    md_scores = {"d00": 0.90, "d01": 0.80, "d02": 0.77, "d03": 0.70, "d04": 0.65, "d05": 0.50}
    md_export = select_export_document_ids(
        abstained=False,
        verified_citation_doc_ids=["d00"],
        supporting_doc_ids=list(md_scores),
        retriever_doc_scores=md_scores,
        multi_doc_mode=True,
    )
    assert md_export == ["d00"]


def test_grounding_rules_supersession_qualifiers_and_citation_caps() -> None:
    """PR-1 bullets preserved verbatim; 1-5 only on multi_doc_mode=True; no prior drafts."""
    md_rules = build_synthesis_grounding_rules(multi_doc_mode=True)
    sd_rules = build_synthesis_grounding_rules(multi_doc_mode=False)
    assert "1-5 short verbatim quotes (<= 180 chars each; 1 per distinct matching doc)" in md_rules
    assert "1-3 short verbatim quotes (<= 180 chars each)" in sd_rules
    assert ">= 1 per distinct matching doc" not in sd_rules
    assert "prior drafts" not in md_rules and "prior drafts" not in sd_rules
    assert "HTTP header/metric/function/CLI names, JSON/code shapes" in sd_rules
    assert "preserve scope, tier/region/env/cohort conditions" in sd_rules
    assert "PipesHub" not in md_rules


def test_fuzzy_uuid_and_doc_id_citation_repair_requires_verbatim_match() -> None:
    """Fuzzy chunk_id/doc_id repair succeeds ONLY when quote verifies verbatim against chunk."""
    tid = uuid4()
    quote_alpha = "Primary rotation window is 30 days for EU-West production clusters."
    c1 = _chunk(tid, "doc-alpha-01", quote_alpha)
    c2 = _chunk(
        tid,
        "doc-beta-02",
        "Secondary cache TTL is 900 seconds in staging.",
    )
    cid1 = str(c1.chunk_id)
    mangled_cid = cid1[:-4] + ("0000" if cid1[-4:] != "0000" else "1111")

    kb_ok = DomainKnowledgeBrief(
        brief_title="Rotation",
        domain_id="enterprise_docs_scout",
        executive_summary="30 days.",
        core_findings_and_rules=["30 days."],
        domain_constraints_and_caveats=["EU-West only."],
        known_risks_and_failure_modes=["None."],
        sufficiency_verdict="sufficient",
        verified_citations=[
            DocCitationSpan(
                chunk_id=mangled_cid,
                doc_id="doc-alpha-02",  # typoed doc_id
                doc_title="Wrong",
                source_uri="bench://wrong",
                section_heading="Main",
                verbatim_quote=quote_alpha,
            )
        ],
    )
    anchored = _anchor_quotes_to_chunks(
        kb=kb_ok,
        all_chunks=[c1, c2],
        slicer=DeterministicSlicer(),
        extract_verified_citations_fn=LocalGemmaClient._extract_verified_doc_citations,
    )
    assert len(anchored) == 1
    assert anchored[0].chunk_id == cid1
    assert anchored[0].doc_id == "doc-alpha-01"

    kb_fake = DomainKnowledgeBrief(
        brief_title="Fake",
        domain_id="enterprise_docs_scout",
        executive_summary="Fabricated.",
        core_findings_and_rules=["Fabricated."],
        domain_constraints_and_caveats=["None."],
        known_risks_and_failure_modes=["None."],
        sufficiency_verdict="sufficient",
        verified_citations=[
            DocCitationSpan(
                chunk_id=mangled_cid,
                doc_id="doc-alpha-02",
                doc_title="Wrong",
                source_uri="bench://wrong",
                section_heading="Main",
                verbatim_quote="Completely fabricated sentence absent from all chunks.",
            )
        ],
    )
    anchored_fake = _anchor_quotes_to_chunks(
        kb=kb_fake,
        all_chunks=[c1, c2],
        slicer=DeterministicSlicer(),
        extract_verified_citations_fn=LocalGemmaClient._extract_verified_doc_citations,
    )
    assert anchored_fake == []


def test_ecs292_smart_bound_respects_3800_budget_and_14_doc_proportional_fit() -> None:
    """ECS-292: _smart_bound_document_text honors <12k budgets so 14 docs fit inside 66k."""
    tid = uuid4()
    long_body = (
        ("Alpha header detail. " * 250) + " TARGET_ANCHOR_99 " + ("Beta tail detail. " * 250)
    )
    bounded = _smart_bound_document_text(
        long_body, max_chars=3_800, query_terms=["TARGET_ANCHOR_99"]
    )
    assert len(bounded) <= 3_900
    assert "TARGET_ANCHOR_99" in bounded

    chunks = [_chunk(tid, f"doc_{i:02d}", ("X " * 4_500) + f"FACT_{i:02d}") for i in range(14)]
    scores = {f"doc_{i:02d}": 0.95 - 0.01 * i for i in range(14)}
    lines = format_reconstructed_full_docs_for_synthesis(
        chunks,
        user_prompt="FACT_13",
        doc_scores=scores,
        max_docs=14,
        top_doc_count=3,
        max_chars_top_docs=6_500,
        max_chars_later_docs=3_600,
        max_total_chars=66_000,
    )
    assert len(lines) == 14
    assert sum(len(x) for x in lines) <= 66_000
    assert not should_use_overflow_mapreduce(
        target_doc_ids=[f"doc_{i:02d}" for i in range(14)],
        rendered_lines=lines,
    )
    # Overflow triggers only when rendered_lines drops docs or > 14 target docs
    assert should_use_overflow_mapreduce(
        target_doc_ids=[f"doc_{i:02d}" for i in range(14)],
        rendered_lines=lines[:13],
    )


def test_overflow_only_mapreduce_and_single_shot_dispatch() -> None:
    """Single-shot handles 14 docs <=66k; Map-Reduce runs strictly when docs overflow."""
    tid = uuid4()
    principal = PrincipalContext(
        user_id="mr_tester", role=RoleType.ENGINEER, allowed_scopes=["public_eng"], tenant_id=tid
    )
    repo = InMemoryRLSRepository()
    chunks = [_chunk(tid, f"d{i:02d}", f"Doc {i:02d} enforces rule R{i:02d}.") for i in range(14)]
    for ch in chunks:
        repo.insert_doc_chunk(principal, ch)

    seen_prompts: list[str] = []

    def _single_shot_mlx(_self: Any, prompt: str, **_kw: Any) -> str:
        seen_prompts.append(prompt)
        return json.dumps(
            {
                "brief_title": "Single Shot",
                "executive_summary": "All 14 docs fitted.",
                "core_findings_and_rules": ["Rule R00."],
                "sufficiency_verdict": "sufficient",
                "missing_aspects": [],
                "verified_citations": [
                    {
                        "chunk_id": str(chunks[0].chunk_id),
                        "doc_id": chunks[0].doc_id,
                        "doc_title": chunks[0].doc_title,
                        "source_uri": chunks[0].source_uri,
                        "verbatim_quote": chunks[0].verbatim_content,
                    }
                ],
            }
        )

    client = LocalGemmaClient(model_id="Qwen/Qwen3.8-27B", offline_mode=False, use_live_mlx=True)
    wf = ScoutWorkflow(registry=_registry("enterprise_docs_scout"), repo=repo, local_client=client)
    with patch.object(LocalGemmaClient, "_call_in_process_mlx", _single_shot_mlx):
        res = wf.run(
            user_prompt="What rule does d00 enforce?",
            principal=principal,
            domain_id="enterprise_docs_scout",
            pre_retrieved_chunks=chunks[:10],
            multi_doc_mode=False,
        )
    assert len(seen_prompts) == 1  # single-shot on <=10 docs <=34k chars when multi_doc_mode=False
    assert getattr(res, "synthesis_mode", "") == "live_base_gemma4_json"

    # When overflow helper triggers, synthesize_mapreduce_domain_brief is invoked.
    with (
        patch(
            "context_scout.agents.workflow_pkg.doc_brief_synthesizer.should_use_overflow_mapreduce",
            return_value=True,
        ),
        patch(
            "context_scout.agents.workflow_pkg.full_doc_mapreduce.synthesize_mapreduce_domain_brief",
            return_value=(
                DomainKnowledgeBrief(
                    brief_title="MR Overflow",
                    domain_id="enterprise_docs_scout",
                    executive_summary="Overflow synthesized.",
                    core_findings_and_rules=["Rule R00."],
                    domain_constraints_and_caveats=["None."],
                    known_risks_and_failure_modes=["None."],
                    sufficiency_verdict="sufficient",
                    verified_citations=[
                        DocCitationSpan(
                            chunk_id=str(chunks[0].chunk_id),
                            doc_id=chunks[0].doc_id,
                            doc_title=chunks[0].doc_title,
                            source_uri=chunks[0].source_uri,
                            section_heading="Main",
                            verbatim_quote=chunks[0].verbatim_content,
                        )
                    ],
                ),
                14,
                {"d00": 0.99},
            ),
        ) as mock_mr,
    ):
        res_mr = wf.run(
            user_prompt="Summarize all rules across docs",
            principal=principal,
            domain_id="enterprise_docs_scout",
            pre_retrieved_chunks=chunks,
            multi_doc_mode=True,
        )
    assert mock_mr.called
    assert getattr(res_mr, "domain_knowledge_brief", None) is not None


def test_suffix_json_repair_uses_384_with_prefix_and_1536_without_prefix() -> None:
    """Suffix repair uses max_tokens=384 when JSON prefix exists, else 1536 fallback."""
    tid = uuid4()
    principal = PrincipalContext(
        user_id="rep_tester", role=RoleType.ENGINEER, allowed_scopes=["public_eng"], tenant_id=tid
    )
    repo = InMemoryRLSRepository()
    quote = "Token TTL is strictly 900 seconds across all clusters."
    ch = _chunk(tid, "doc-ttl", quote)
    repo.insert_doc_chunk(principal, ch)

    prefix_raw = (
        '<|channel>thought\ndraft\n<channel|>{"brief_title": "Token TTL", '
        '"executive_summary": "Token TTL is 900 seconds.", '
        '"core_findings_and_rules": ["Token TTL is strictly 900 seconds across all clusters."], '
        '"sufficiency_verdict": "suff'
    )
    repair_prompt, extracted_prefix, tok_with_prefix = build_json_suffix_repair_prompt(
        "BASE", prefix_raw
    )
    assert extracted_prefix is not None
    assert tok_with_prefix == JSON_SUFFIX_REPAIR_MAX_TOKENS == 384
    assert '"brief_title": "Token TTL"' in repair_prompt

    _, no_prefix, tok_no_prefix = build_json_suffix_repair_prompt("BASE", "No JSON brace at all.")
    assert no_prefix is None
    assert tok_no_prefix == JSON_FULL_FALLBACK_REPAIR_MAX_TOKENS == 1536

    caps: list[int] = []
    suffix_tail = (
        'icient", "missing_aspects": [], "verified_citations": '
        + json.dumps(
            [
                {
                    "chunk_id": str(ch.chunk_id),
                    "doc_id": ch.doc_id,
                    "doc_title": ch.doc_title,
                    "source_uri": ch.source_uri,
                    "verbatim_quote": quote,
                }
            ]
        )
        + "}"
    )

    def _mock_mlx(_self: Any, _prompt: str, **kwargs: Any) -> str:
        caps.append(int(kwargs["max_tokens"]))
        return prefix_raw if len(caps) == 1 else suffix_tail

    client = LocalGemmaClient(model_id="Qwen/Qwen3.8-27B", offline_mode=False, use_live_mlx=True)
    with patch.object(LocalGemmaClient, "_call_in_process_mlx", _mock_mlx):
        kb = client.generate_domain_knowledge_brief(
            user_prompt="What is the token TTL?",
            domain_id="enterprise_docs_scout",
            repo=repo,
            principal=principal,
            pre_retrieved_chunks=[ch],
        )
    assert kb is not None and kb.brief_title == "Token TTL"
    assert caps == [BRIEF_SYNTHESIS_MAX_TOKENS, 384]

    # Also verify non-prefix fallback uses 1536
    caps_no_prefix: list[int] = []

    def _mock_mlx_no_prefix(_self: Any, _prompt: str, **kwargs: Any) -> str:
        caps_no_prefix.append(int(kwargs["max_tokens"]))
        if len(caps_no_prefix) == 1:
            return "Pure prose without any JSON brace"
        return json.dumps(
            {
                "brief_title": "Recovered Full",
                "executive_summary": "900 seconds.",
                "core_findings_and_rules": [quote],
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

    with patch.object(LocalGemmaClient, "_call_in_process_mlx", _mock_mlx_no_prefix):
        kb2 = client.generate_domain_knowledge_brief(
            user_prompt="What is the token TTL?",
            domain_id="enterprise_docs_scout",
            repo=repo,
            principal=principal,
            pre_retrieved_chunks=[ch],
        )
    assert kb2 is not None and kb2.brief_title == "Recovered Full"
    assert caps_no_prefix == [BRIEF_SYNTHESIS_MAX_TOKENS, 1536]


def test_pr4_loc_guards() -> None:
    """Enforces <=160 LOC on synthesis_prompt_repair, <=1100 on synthesizer, <=1200 owned."""
    spr_loc = len(
        (REPO_ROOT / "src/context_scout/agents/workflow_pkg/synthesis_prompt_repair.py")
        .read_text(encoding="utf-8")
        .splitlines()
    )
    assert spr_loc <= 160, f"synthesis_prompt_repair.py exceeded 160 LOC ({spr_loc})"
    dbs_loc = len(
        (REPO_ROOT / "src/context_scout/agents/workflow_pkg/doc_brief_synthesizer.py")
        .read_text(encoding="utf-8")
        .splitlines()
    )
    assert dbs_loc <= 1100, f"doc_brief_synthesizer.py exceeded 1100 LOC ({dbs_loc})"
    for rel in (
        "src/context_scout/agents/workflow_pkg/full_doc_mapreduce.py",
        "src/context_scout/evals/enterprise_rag_bench/fast_loop_subsets.py",
        "tests/test_pr4_adaptive_synthesis_and_citation_repair.py",
    ):
        loc = len((REPO_ROOT / rel).read_text(encoding="utf-8").splitlines())
        assert loc <= 1200, f"{rel} exceeded 1200 LOC ({loc})"


def test_single_doc_hydration_budget_stays_below_mapreduce_overflow_threshold() -> None:
    """10 V2-sized single-doc chunks stay below MAPREDUCE_HYDRATED_CHAR_THRESHOLD."""
    from context_scout.agents.workflow_pkg.doc_brief_synthesizer import _single_doc_hydration_budget
    from context_scout.agents.workflow_pkg.full_doc_mapreduce import (
        format_reconstructed_full_docs_for_synthesis,
    )
    from context_scout.agents.workflow_pkg.synthesis_prompt_repair import (
        MAPREDUCE_HYDRATED_CHAR_THRESHOLD,
    )

    tid = uuid4()
    doc_ids = [f"v2doc_{i:02d}" for i in range(10)]
    scores = {did: 0.90 - i * 0.02 for i, did in enumerate(doc_ids)}
    chunks = [_chunk(tid, did, ("Detail clause " * 400)[:6000]) for did in doc_ids]
    max_d, top_c, later_c, total_c = _single_doc_hydration_budget(
        "Qwen/Qwen3.8-27B", doc_scores=scores
    )
    lines = format_reconstructed_full_docs_for_synthesis(
        chunks,
        user_prompt="What is the detail clause?",
        doc_scores=scores,
        max_docs=max_d,
        top_doc_count=3,
        max_chars_top_docs=top_c,
        max_chars_later_docs=later_c,
        max_total_chars=total_c,
        nonce="0123456789abcdef0123456789abcdef",
    )
    hydrated_chars = sum(len(x) for x in lines)
    assert len(lines) == 10
    assert hydrated_chars <= MAPREDUCE_HYDRATED_CHAR_THRESHOLD
    assert not should_use_overflow_mapreduce(
        target_doc_ids=doc_ids,
        rendered_lines=lines,
        multi_doc_mode=False,
        hydrated_chars=hydrated_chars,
    )
