"""Regression tests: retrieval gate must not discard LLM-verified answers; generation cap."""

from __future__ import annotations

from context_scout.agents.workflow_pkg.graph1_phase_b_gate import _retrieval_gate_overridden
from context_scout.config import DomainConfig

_ONLY_RRF_FAILED = {
    "check_1_syntax": True,
    "check_2_closure": True,
    "check_3_rrf": False,
    "check_4_scope": True,
    "check_5_provenance": True,
    "check_6_freshness": True,
}


def _call(**overrides: object) -> bool:
    kwargs: dict[str, object] = {
        "check_results": _ONLY_RRF_FAILED,
        "llm_verified_sufficient": True,
        "doc_only": True,
        "enabled": True,
    }
    kwargs.update(overrides)
    return _retrieval_gate_overridden(**kwargs)  # type: ignore[arg-type]


def test_domain_config_override_flag_defaults_on() -> None:
    assert DomainConfig().llm_verdict_overrides_retrieval_gate is True


def test_low_retrieval_score_alone_is_overridden_by_llm_verified_sufficiency() -> None:
    assert _call() is True


def test_other_failed_checks_are_never_overridden() -> None:
    for failed in ("check_4_scope", "check_5_provenance", "check_6_freshness", "check_2_closure"):
        results = {**_ONLY_RRF_FAILED, failed: False}
        assert _call(check_results=results) is False, failed


def test_override_requires_llm_verified_sufficiency_doc_only_intent_and_flag() -> None:
    assert _call(llm_verified_sufficient=False) is False
    assert _call(doc_only=False) is False
    assert _call(enabled=False) is False


def test_fully_passed_report_needs_no_override() -> None:
    passed = {k: True for k in _ONLY_RRF_FAILED}
    assert _call(check_results=passed) is False


def test_brief_synthesis_generation_cap_is_not_the_old_2560_for_both_attempts() -> None:
    import json
    from datetime import date
    from unittest.mock import patch
    from uuid import uuid4

    from context_scout.agents.workflow_pkg.doc_brief_synthesizer import (
        BRIEF_SYNTHESIS_MAX_TOKENS,
    )
    from context_scout.agents.workflow_pkg.local_gemma_client import LocalGemmaClient
    from context_scout.db.repositories import DocChunkRecord, InMemoryRLSRepository
    from context_scout.schemas.contracts import PrincipalContext, RoleType

    assert BRIEF_SYNTHESIS_MAX_TOKENS >= 4096
    tenant_id = uuid4()
    principal = PrincipalContext(
        user_id="cap_test",
        role=RoleType.ENGINEER,
        allowed_scopes=["public_eng"],
        tenant_id=tenant_id,
    )
    repo = InMemoryRLSRepository()
    quote = "Audit logs must be retained for 365 days in immutable storage."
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
        verbatim_content=quote,
        metadata_json={},
        allowed_scopes=["public_eng"],
        embedding=[0.2] * 768,
        source_type="confluence",
        chunk_ordinal=0,
    )
    repo.insert_doc_chunk(principal, ch)
    caps: list[int] = []

    def _fake_mlx(self_obj: object, prompt: str, **kwargs: object) -> str:
        caps.append(int(kwargs["max_tokens"]))  # type: ignore[call-overload]
        if len(caps) == 1:
            return '{"brief_title": "Audit", "executive_summary": "Audit logs are ret'
        return json.dumps(
            {
                "brief_title": "Audit Log Retention Policy",
                "executive_summary": "Audit logs are retained for 365 days.",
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
    assert kb is not None
    assert len(caps) == 2
    assert all(c == BRIEF_SYNTHESIS_MAX_TOKENS for c in caps)
