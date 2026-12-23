"""Unit tests for context_scout.retrieval_v3.contracts and prompt hygiene."""

from __future__ import annotations

import dataclasses
from pathlib import Path

import pytest
from pydantic import ValidationError


def test_rule_constants_include_colliding_and_anti_hedging_guard() -> None:
    from context_scout.retrieval_v3.contracts import (
        COLLIDING_RECORD_RULE,
        DEFAULT_TOPK,
        HEAVY_MULTIDOC_RAW_TOKEN_THRESHOLD,
        INFO_NOT_FOUND_RULE,
        MULTI_BASE_TOPK,
        P57_SYSTEM_PROMPT,
        P57C_DOC_TOKEN_BUDGET,
        P57C_HEAVY_SYSTEM_PROMPT,
        P57C_RULE_5,
    )

    assert "COLLIDING UPSTREAM RECORD 1 OF 2" in COLLIDING_RECORD_RULE
    assert "NEVER blend" in COLLIDING_RECORD_RULE
    assert "first sentence of <answer>" in INFO_NOT_FOUND_RULE
    # Anti-hedging guard: warn against claiming missing info when canonical design answers it
    lower_inf = INFO_NOT_FOUND_RULE.lower()
    assert "do not claim" in lower_inf and "missing" in lower_inf
    assert "canonical" in lower_inf and "design" in lower_inf
    assert "1,200 tokens" in P57C_RULE_5 or "1200" in P57C_RULE_5
    assert "canonical" in P57C_RULE_5.lower()
    assert COLLIDING_RECORD_RULE in P57_SYSTEM_PROMPT
    assert INFO_NOT_FOUND_RULE in P57_SYSTEM_PROMPT
    assert COLLIDING_RECORD_RULE in P57C_HEAVY_SYSTEM_PROMPT
    assert INFO_NOT_FOUND_RULE in P57C_HEAVY_SYSTEM_PROMPT
    assert P57C_RULE_5 in P57C_HEAVY_SYSTEM_PROMPT
    assert DEFAULT_TOPK == 15
    assert MULTI_BASE_TOPK == 25
    assert HEAVY_MULTIDOC_RAW_TOKEN_THRESHOLD == 36_000
    assert P57C_DOC_TOKEN_BUDGET == 54_000


def test_pipeline_config_forbids_gold_labels_and_question_type() -> None:
    from context_scout.retrieval_v3.contracts import PipelineConfig

    cfg = PipelineConfig(
        domain_id_v1="bench_redwood_512k",
        domain_id_v2="bench_redwood_512k_v2",
        whole_doc_domain_id="bench_redwood_512k_v3",
    )
    assert cfg.single_top_k == 15
    assert cfg.multi_base_top_k == 25
    assert cfg.heavy_doc_token_budget == 54_000
    assert cfg.heavy_raw_token_threshold == 36_000

    for forbidden in ("question_type", "expected_doc_ids", "gold_answer", "answer_facts"):
        assert forbidden not in PipelineConfig.model_fields
        with pytest.raises(ValidationError):
            PipelineConfig(
                domain_id_v1="d1",
                domain_id_v2="d2",
                whole_doc_domain_id="d3",
                **{forbidden: "secret_label"},  # type: ignore[arg-type]
            )


def test_migrations_never_hardcode_benchmark_domain() -> None:
    mig_dir = Path("src/context_scout/db/migrations/versions")
    for path in mig_dir.glob("003[67]_*.py"):
        text = path.read_text(encoding="utf-8")
        assert "bench_redwood_512k" not in text, f"Hardcoded benchmark domain in {path}"
        assert "squawk-ignore" not in text.lower(), f"Prohibited squawk-ignore in {path}"


def test_llm_backend_protocol_and_dataclasses_have_no_fake_defaults() -> None:
    from context_scout.retrieval_v3.contracts import (
        HydratedContext,
        PipelineResult,
        QueryView,
        RouterPrior,
        VerificationRecord,
    )

    view = QueryView(paraphrases=["p1", "p2", "p3"], keyword_query="alpha beta")
    assert len(view.paraphrases) == 3
    prior = RouterPrior(probabilities={"gmail": 0.7, "jira": 0.3})
    assert prior.probabilities["gmail"] == pytest.approx(0.7)
    ver = VerificationRecord(doc_id="d1", b3_relevant=None, error="backend_offline")
    assert ver.b3_relevant is None and ver.b3_quote_grounded is False
    assert not dataclasses.is_dataclass(HydratedContext)
    assert "abstention_signal" in PipelineResult.model_fields
