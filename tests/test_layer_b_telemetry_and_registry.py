"""Unit tests for Layer B synthesis timing telemetry and gpt-oss model governance."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch
from uuid import uuid4

from context_scout.agents.workflow_pkg.mlx_streaming_cache import stream_mlx_with_cache
from context_scout.agents.workflow_pkg.mlx_synthesis_telemetry import (
    get_mlx_synthesis_telemetry,
    reset_mlx_synthesis_telemetry,
)
from context_scout.config import ModelGovernancePolicy
from context_scout.db.schema import DocChunkRecord
from context_scout.evals.enterprise_rag_bench import hf_runner
from context_scout.evals.enterprise_rag_bench.fast_loop_subsets import CachedLayerAEntry
from context_scout.schemas.contracts import (
    DocCitationSpan,
    DomainKnowledgeBrief,
    ImplementationContextPack,
    PreFlightValidationReport,
)

REQUIRED_TELEMETRY_KEYS = (
    "layer_a_retrieval_ms",
    "prompt_chars",
    "prompt_tokens",
    "output_tokens",
    "ttft_ms",
    "prefill_tps",
    "decode_tps",
    "synthesis_total_ms",
    "e2e_estimated_ms",
    "model_id",
    "peak_metal_mb",
)


def _fake_mlx_lm_modules() -> dict[str, Any]:
    """Linux-safe sys.modules stubs for mlx_lm.models.cache when mlx-lm is absent."""
    fake_cache_mod = SimpleNamespace(
        can_trim_prompt_cache=lambda *_a, **_kw: False,
        trim_prompt_cache=lambda *_a, **_kw: None,
    )
    fake_models_mod = SimpleNamespace(cache=fake_cache_mod)
    return {
        "mlx_lm": SimpleNamespace(models=fake_models_mod),
        "mlx_lm.models": fake_models_mod,
        "mlx_lm.models.cache": fake_cache_mod,
    }


def _fake_kv_prefix_store() -> Any:
    return SimpleNamespace(
        ensure_global_static_prefix=lambda *_a, **_kw: None,
        checkout=lambda *_a, **_kw: (None, [1, 2, 3], "cold"),
        store=lambda *_a, **_kw: None,
    )


def test_model_governance_approves_gpt_oss_and_qwen35() -> None:
    """Verify ModelGovernancePolicy approves gpt-oss and Qwen3.5 MLX/vLLM IDs."""
    policy = ModelGovernancePolicy.default()
    assert policy.validate_local_model_id("mlx-community/gpt-oss-20b-MXFP4-Q8") == (
        "mlx-community/gpt-oss-20b-MXFP4-Q8"
    )
    assert policy.validate_local_model_id("openai/gpt-oss-20b") == "openai/gpt-oss-20b"
    assert policy.validate_local_model_id("mlx-community/Qwen3.5-35B-A3B-4bit") == (
        "mlx-community/Qwen3.5-35B-A3B-4bit"
    )


def test_stream_mlx_with_cache_records_synthesis_telemetry() -> None:
    """Verify stream_mlx_with_cache populates per-query MLX timing and Metal memory telemetry."""
    reset_mlx_synthesis_telemetry()

    @dataclass
    class _FakeResp:
        text: str
        prompt_tokens: int
        prompt_tps: float
        generation_tokens: int
        generation_tps: float
        peak_memory: float

    def _fake_stream_generate(*_args: Any, **_kwargs: Any) -> Any:
        yield _FakeResp(
            text='{"answer": ',
            prompt_tokens=1200,
            prompt_tps=1850.5,
            generation_tokens=1,
            generation_tps=52.0,
            peak_memory=18.25,
        )
        yield _FakeResp(
            text='"ok"}',
            prompt_tokens=1200,
            prompt_tps=1850.5,
            generation_tokens=42,
            generation_tps=54.3,
            peak_memory=18.5,
        )

    fake_tok = SimpleNamespace(bos_token=None, encode=lambda s, **_kw: list(range(len(s.split()))))
    with (
        patch.dict("sys.modules", _fake_mlx_lm_modules()),
        patch(
            "context_scout.agents.workflow_pkg.mlx_streaming_cache.get_kv_prefix_store",
            side_effect=_fake_kv_prefix_store,
        ),
    ):
        out = stream_mlx_with_cache(
            model=object(),
            tokenizer=fake_tok,
            formatted_prompt="user prompt text here",
            mlx_model_id="mlx-community/Qwen3.5-35B-A3B-4bit",
            adapter_path=None,
            domain_id="bench_redwood_512k",
            principal=None,
            max_tokens=128,
            max_kv_size=4096,
            stream_generate_fn=_fake_stream_generate,
        )

    assert out == '{"answer": "ok"}'
    telem = get_mlx_synthesis_telemetry()
    assert telem["model_id"] == "mlx-community/Qwen3.5-35B-A3B-4bit"
    assert telem["prompt_chars"] == len("user prompt text here")
    assert telem["prompt_tokens"] == 1200
    assert telem["output_tokens"] == 42
    assert telem["prefill_tps"] == 1850.5
    assert telem["decode_tps"] == 54.3
    assert telem["peak_metal_mb"] == round(18.5 * 1024.0, 2)
    assert telem["ttft_ms"] >= 0.0
    assert telem["synthesis_total_ms"] >= telem["ttft_ms"]
    reset_mlx_synthesis_telemetry()
    assert get_mlx_synthesis_telemetry()["prompt_tokens"] == 0


def test_run_layer_b_live_eval_emits_timing_telemetry(tmp_path: Path) -> None:
    """Verify run_layer_b_live_eval writes all 11 timing telemetry fields to JSONL."""
    cache_dir = tmp_path / "cache"
    reports_dir = cache_dir / "reports"
    reports_dir.mkdir(parents=True)
    (cache_dir / "split_manifest_30_70.json").write_text(
        json.dumps({"dev_ids": ["q1"], "test_ids": []}), encoding="utf-8"
    )
    q_rec = SimpleNamespace(
        query_id="q1",
        query="What is the SLA?",
        category="basic",
        expected_abstain=False,
        answer_facts=("99.9% uptime",),
        gold_answer="99.9% uptime",
    )
    cid = uuid4()
    tid = uuid4()
    chunk = DocChunkRecord(
        chunk_id=cid,
        tenant_id=tid,
        domain_id="bench_redwood_512k",
        doc_id="doc_1",
        doc_title="SLA",
        source_uri="doc://sla",
        market_scope=None,
        published_date=None,
        authority_weight=1.0,
        section_heading="Uptime",
        contextual_header="",
        verbatim_content="99.9% uptime",
        metadata_json={},
        allowed_scopes=["public_docs"],
        embedding=[],
    )
    cached = CachedLayerAEntry(
        query_id="q1",
        ranked_doc_ids=["doc_1"],
        doc_scores={"doc_1": 0.95},
        chunks=[chunk],
        multi_doc_mode=False,
        layer_a_retrieval_ms=412.5,
    )
    cit = DocCitationSpan(
        chunk_id=str(cid),
        doc_id="doc_1",
        doc_title="SLA",
        source_uri="doc://sla",
        section_heading="Uptime",
        verbatim_quote="99.9% uptime",
    )
    pack = ImplementationContextPack(
        trace_id=str(uuid4()),
        domain_id="bench_redwood_512k",
        user_task="What is the SLA?",
        architectural_execution_plan=["Check SLA."],
        is_abstention=False,
        local_tokens_consumed=10,
        pack_token_count=40,
        supporting_doc_citations=[cit],
        domain_knowledge_brief=DomainKnowledgeBrief(
            brief_title="SLA",
            domain_id="bench_redwood_512k",
            executive_summary="The SLA guarantees 99.9% uptime.",
            core_findings_and_rules=["99.9% uptime"],
            domain_constraints_and_caveats=["None."],
            known_risks_and_failure_modes=["None."],
            verified_citations=[cit],
            synthesis_mode="live_base_gemma4_json",
        ),
        preflight_report=PreFlightValidationReport(
            passed=True, normalized_rrf_score=0.95, citations_verified_100_pct=True
        ),
    )

    def _fake_run_workflow(*_args: Any, **_kwargs: Any) -> ImplementationContextPack:
        from context_scout.agents.workflow_pkg.mlx_synthesis_telemetry import (
            record_mlx_synthesis_telemetry,
        )

        record_mlx_synthesis_telemetry(
            model_id="mlx-community/Qwen3.5-35B-A3B-4bit",
            prompt_chars=4200,
            prompt_tokens=980,
            output_tokens=64,
            ttft_ms=850.0,
            prefill_tps=1150.0,
            decode_tps=48.0,
            synthesis_total_ms=2183.0,
            peak_metal_mb=20480.0,
        )
        return pack

    fake_workflow = SimpleNamespace(
        local_client=SimpleNamespace(model_id="mlx-community/Qwen3.5-35B-A3B-4bit")
    )
    with (
        patch.object(
            hf_runner,
            "download_enterprise_rag_bench",
            return_value=(Path("q.parquet"), Path("c.parquet")),
        ),
        patch.object(hf_runner, "load_and_lock_questions", return_value=([q_rec], [])),
        patch.object(hf_runner, "create_bench_rls_manager", return_value=MagicMock()),
        patch.object(hf_runner, "build_bench_workflow", return_value=(fake_workflow, "", False)),
        patch.object(hf_runner, "load_layer_a_retrieval_cache", return_value={"q1": cached}),
        patch.object(hf_runner, "run_bench_workflow_query", side_effect=_fake_run_workflow),
        patch.object(hf_runner, "release_accelerator_memory"),
    ):
        summary = hf_runner.run_layer_b_live_eval(
            bench_app_url="postgresql://localhost:54330/db",
            cache_dir=cache_dir,
            scale="512k",
            split="dev",
            run_tag="telem_test",
            reuse_layer_a_cache=True,
        )

    assert summary["queries_evaluated"] == 1
    gen_path = reports_dir / "layer_b_generations_512k_dev_telem_test.jsonl"
    rows = [json.loads(line) for line in gen_path.read_text(encoding="utf-8").splitlines() if line]
    assert len(rows) == 1
    row = rows[0]
    for key in REQUIRED_TELEMETRY_KEYS:
        assert key in row, f"Missing telemetry field: {key}"
    assert row["layer_a_retrieval_ms"] == 412.5
    assert row["prompt_chars"] == 4200
    assert row["prompt_tokens"] == 980
    assert row["output_tokens"] == 64
    assert row["ttft_ms"] == 850.0
    assert row["prefill_tps"] == 1150.0
    assert row["decode_tps"] == 48.0
    assert row["synthesis_total_ms"] == 2183.0
    assert row["e2e_estimated_ms"] == 2595.5
    assert row["model_id"] == "mlx-community/Qwen3.5-35B-A3B-4bit"
    assert row["peak_metal_mb"] == 20480.0


def test_stream_mlx_with_cache_logs_debug_when_peak_metal_query_unavailable(
    caplog: Any,
) -> None:
    """Narrowed exception handler logs debug and falls back to 0.0 when Metal query fails."""
    import logging

    reset_mlx_synthesis_telemetry()

    @dataclass
    class _ZeroMemResp:
        text: str
        prompt_tokens: int
        prompt_tps: float
        generation_tokens: int
        generation_tps: float
        peak_memory: float

    def _fake_stream_generate(*_args: Any, **_kwargs: Any) -> Any:
        yield _ZeroMemResp(
            text="ok",
            prompt_tokens=10,
            prompt_tps=100.0,
            generation_tokens=1,
            generation_tps=50.0,
            peak_memory=0.0,
        )

    fake_tok = SimpleNamespace(bos_token=None, encode=lambda s, **_kw: list(range(len(s.split()))))
    fake_mx = SimpleNamespace(
        get_peak_memory=MagicMock(side_effect=RuntimeError("metal device unavailable"))
    )
    with (
        caplog.at_level(
            logging.DEBUG,
            logger="context_scout.agents.workflow_pkg.mlx_synthesis_telemetry",
        ),
        patch.dict(
            "sys.modules",
            {
                "mlx": SimpleNamespace(core=fake_mx),
                "mlx.core": fake_mx,
                **_fake_mlx_lm_modules(),
            },
        ),
        patch(
            "context_scout.agents.workflow_pkg.mlx_streaming_cache.get_kv_prefix_store",
            side_effect=_fake_kv_prefix_store,
        ),
    ):
        out = stream_mlx_with_cache(
            model=object(),
            tokenizer=fake_tok,
            formatted_prompt="hello",
            mlx_model_id="mlx-community/Qwen3.5-35B-A3B-4bit",
            adapter_path=None,
            domain_id="bench_redwood_512k",
            principal=None,
            max_tokens=16,
            max_kv_size=1024,
            stream_generate_fn=_fake_stream_generate,
        )

    assert out == "ok"
    assert get_mlx_synthesis_telemetry()["peak_metal_mb"] == 0.0
    assert any("Peak Metal memory query unavailable (RuntimeError)" in m for m in caplog.messages)


def test_seeded_public_docs_avoid_b_rand_03_decoy_token_collision() -> None:
    """Prevents prose edits in seed-demo Markdown docs from triggering B-RAND-03 FTS false hits."""
    import re

    from context_scout.cli_pkg.seed_helpers import _discover_public_demo_docs

    repo_root = Path(__file__).resolve().parents[1]
    decoy_terms = re.compile(r"\b(?:fifa|qatar|shootout)\b", re.IGNORECASE)
    for md_path in _discover_public_demo_docs(repo_root):
        text = md_path.read_text(encoding="utf-8")
        # Strip markdown link targets so underscore report filenames stay allowed.
        prose = re.sub(r"\]\([^)]+\)", "]()", text)
        matches = decoy_terms.findall(prose)
        assert matches == [], (
            f"{md_path.relative_to(repo_root)} contains B-RAND-03 decoy terms {matches}"
        )
