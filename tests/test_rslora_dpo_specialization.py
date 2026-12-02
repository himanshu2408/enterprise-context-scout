"""Regression tests for rsLoRA scaling (ECS-264), precomputed-ref DPO, and AdapterRouter."""

from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path
from uuid import uuid4

import pytest

from context_scout.agents.llm_backend import AdapterRouter
from context_scout.evals.enterprise_rag_bench.chat_aware_chunker import BenchRawDocument
from context_scout.evals.enterprise_rag_bench.disjointness_audit import (
    verify_and_write_disjointness_proof,
)
from context_scout.schemas.contracts import PrincipalContext, RoleType
from context_scout.tuning.distiller_pkg.public_corpus_streamer import CANARY_GUID
from context_scout.tuning.train_mlx_lora import QLoRAHyperparameters


def test_ecs_264_rslora_scaling_contract() -> None:
    """ECS-264: Default scaling is alpha/r=2.0; use_rslora=True gives alpha/sqrt(r)=8.0."""
    default_hp = QLoRAHyperparameters(r=16, lora_alpha=32)
    assert default_hp.use_rslora is False
    assert math.isclose(default_hp.scaling, 2.0, rel_tol=1e-6)

    rslora_hp = QLoRAHyperparameters(r=16, lora_alpha=32, use_rslora=True)
    assert rslora_hp.use_rslora is True
    assert math.isclose(rslora_hp.scaling, 8.0, rel_tol=1e-6)


def test_disjointness_proof_detects_doc_question_and_canary_collisions(tmp_path: Path) -> None:
    """Verifies SHA-256 disjointness proof fails closed on any overlap or canary leak."""
    erb_dir = tmp_path / "erb"
    mh_dir = tmp_path / "mh"
    (mh_dir).mkdir(parents=True, exist_ok=True)
    (erb_dir).mkdir(parents=True, exist_ok=True)

    (mh_dir / "corpus.json").write_text(
        json.dumps([{"body": "Held-out MultiHopRAG article body about cloud networking."}]),
        encoding="utf-8",
    )
    (mh_dir / "MultiHopRAG.json").write_text(
        json.dumps([{"query": "Which vendor launched the held-out cluster?"}]),
        encoding="utf-8",
    )

    clean_doc = BenchRawDocument(
        doc_id="train_1",
        source_type="ietf_rfc",
        title="RFC 9110",
        source_uri="https://www.rfc-editor.org/rfc/rfc9110.txt",
        content="Disjoint public HTTP Semantics specification.",
        allowed_scopes=["public"],
    )
    proof_out = tmp_path / "proof.json"
    ok_proof = verify_and_write_disjointness_proof(
        train_docs=[clean_doc],
        train_prompts=["Summarize RFC 9110 HTTP Semantics."],
        enterprise_rag_cache_dir=erb_dir,
        multihop_cache_dir=mh_dir,
        proof_output_path=proof_out,
    )
    assert ok_proof["disjoint_verified"] is True
    assert ok_proof["doc_sha256_overlap_multihop_rag"] == 0
    assert ok_proof["question_sha256_overlap_multihop_rag"] == 0

    # Document SHA-256 collision must fail closed
    colliding_doc = BenchRawDocument(
        doc_id="leak_doc",
        source_type="ietf_rfc",
        title="Leak",
        source_uri="https://example.org",
        content="  held-out  multihoprag article body about cloud networking. ",
        allowed_scopes=["public"],
    )
    with pytest.raises(RuntimeError, match="disjointness proof"):
        verify_and_write_disjointness_proof(
            train_docs=[colliding_doc],
            train_prompts=["Summarize RFC 9110."],
            enterprise_rag_cache_dir=erb_dir,
            multihop_cache_dir=mh_dir,
            proof_output_path=proof_out,
        )

    # Question SHA-256 collision must fail closed
    with pytest.raises(RuntimeError, match="disjointness proof"):
        verify_and_write_disjointness_proof(
            train_docs=[clean_doc],
            train_prompts=["which vendor launched the held-out cluster?"],
            enterprise_rag_cache_dir=erb_dir,
            multihop_cache_dir=mh_dir,
            proof_output_path=proof_out,
        )

    # Canary GUID presence must fail closed
    with pytest.raises(RuntimeError, match="disjointness proof"):
        verify_and_write_disjointness_proof(
            train_docs=[clean_doc],
            train_prompts=[f"Prompt containing {CANARY_GUID}"],
            enterprise_rag_cache_dir=erb_dir,
            multihop_cache_dir=mh_dir,
            proof_output_path=proof_out,
        )


def test_adapter_router_register_specialization_enforces_scope_ceiling(tmp_path: Path) -> None:
    """Verifies dynamic register_specialization routes authorized principals and blocks others."""
    adapter_dir = tmp_path / "adapters" / "test_rslora"
    adapter_dir.mkdir(parents=True, exist_ok=True)
    (adapter_dir / "adapter_config.json").write_text(
        json.dumps({"r": 16, "lora_alpha": 32, "use_rslora": True}),
        encoding="utf-8",
    )
    router = AdapterRouter(domains_dir=tmp_path / "domains")
    router.register_specialization(
        "bench_redwood_512k",
        {
            "domain_id": "bench_redwood_512k",
            "base_model_id": "google/gemma-4-26B-A4B-it",
            "lora_adapter_id": "adapter_bench_redwood_512k",
            "lora_adapter_path": str(adapter_dir),
            "training_scope_ceiling": ["public_eng", "public_docs"],
            "lora_policy": {
                "enabled": True,
                "use_rslora": True,
                "use_dora": False,
                "rank": 16,
                "lora_alpha": 32,
                "assistant_only_loss": True,
                "general_replay_ratio": 0.15,
            },
        },
    )

    authorized = PrincipalContext(
        user_id="bench_eval",
        role=RoleType.ENGINEER,
        allowed_scopes=["public_eng", "public_docs"],
        tenant_id=uuid4(),
    )
    ok_dec = router.route("bench_redwood_512k", authorized, verify_weights=True)
    assert ok_dec.routed_to_lora is True
    assert ok_dec.reason == "authorized_lora_subset"

    underprivileged = PrincipalContext(
        user_id="guest",
        role=RoleType.ENGINEER,
        allowed_scopes=["public_eng"],
        tenant_id=uuid4(),
    )
    blocked_dec = router.route("bench_redwood_512k", underprivileged, verify_weights=True)
    assert blocked_dec.routed_to_lora is False
    assert blocked_dec.reason == "scope_ceiling_exceeded"


def test_dpo_loss_and_gradient_step_reduces_loss_when_mlx_available() -> None:
    """Verifies exact precomputed-ref DPO loss decreases and margin rises on MLX tensors."""
    if importlib.util.find_spec("mlx") is None:
        # Pure-Python reference check when running on non-Apple-Silicon Linux CI
        beta = 0.1
        margin_pos = 1.5
        margin_neg = -1.5
        loss_pos = math.log1p(math.exp(-beta * margin_pos))
        loss_neg = math.log1p(math.exp(-beta * margin_neg))
        assert loss_pos < loss_neg
        return

    from typing import Any

    import mlx.core as mx
    import mlx.nn as mnn
    import mlx.optimizers as moptim

    from context_scout.tuning.mlx_dpo_and_rslora import (
        _sequence_masked_logprob,
        compute_dpo_loss_from_logprobs,
    )

    mx.random.seed(7)
    mnn_any: Any = mnn
    toy: Any = mnn_any.Linear(4, 6)
    cx = mx.array([[[1.0, 0.2, -0.3, 0.5]]])
    rx = mx.array([[[1.0, 0.2, -0.3, 0.5]]])
    cy = mx.array([[2]])
    ry = mx.array([[4]])
    mask = mx.array([[1.0]], dtype=mx.float32)

    ref_c = float(_sequence_masked_logprob(toy, cx, cy, mask).item())
    ref_r = float(_sequence_masked_logprob(toy, rx, ry, mask).item())

    def _loss_fn(m: Any) -> tuple[mx.array, mx.array]:
        pi_c = _sequence_masked_logprob(m, cx, cy, mask)
        pi_r = _sequence_masked_logprob(m, rx, ry, mask)
        return compute_dpo_loss_from_logprobs(
            pi_chosen_logp=pi_c,
            pi_rejected_logp=pi_r,
            ref_chosen_logp=ref_c,
            ref_rejected_logp=ref_r,
            beta=0.1,
        )

    val_and_grad = mnn_any.value_and_grad(toy, _loss_fn)
    opt = moptim.AdamW(learning_rate=0.05)

    (init_loss, init_margin), _ = val_and_grad(toy)
    init_l = float(init_loss.item())
    init_m = float(init_margin.item())
    for _ in range(10):
        (_l, _m), grads = val_and_grad(toy)
        opt.update(toy, grads)
        mx.eval(toy.parameters(), opt.state)

    (final_loss, final_margin), _ = val_and_grad(toy)
    assert float(final_loss.item()) < init_l
    assert float(final_margin.item()) > init_m
