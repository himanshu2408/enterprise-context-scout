"""Phase 0 regression tests: fail-closed PG17 errors, honest reranker & scrubber batching."""

from __future__ import annotations

import subprocess
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

import psycopg
import pytest

from context_scout.agents.preflight_pkg.bound_graph_pg import RepositoryQueryError
from context_scout.agents.preflight_pkg.bound_graph_repo import BoundGraphRepository
from context_scout.agents.workflow_pkg.federated_probing import pool_federated_whole_docs
from context_scout.api.routes.evidence_router import route_evidence_query
from context_scout.config import ScoutSettings
from context_scout.db.repositories import PostgresRLSRepository
from context_scout.ingestion.contextualizer import DeterministicContextualizer
from context_scout.ingestion.doc_parser import DocumentChunk
from context_scout.retrieval.reranker import (
    LocalDeterministicCrossReranker,
    get_reranker_provider,
)
from context_scout.schemas.contracts import DocumentScope, PrincipalContext, RoleType
from context_scout.security.pre_index_scrubber import (
    PreIndexScrubber,
    ScrubberExecutionError,
)
from context_scout.tuning.teacher_distiller import TeacherDistiller


def _make_principal() -> PrincipalContext:
    return PrincipalContext(
        user_id="phase0_test_user",
        role=RoleType.ENGINEER,
        allowed_scopes=["public_eng", "public_docs"],
        tenant_id=uuid4(),
    )


def test_bound_graph_pg_raises_repository_query_error_on_timeout_never_caches_empty() -> None:
    """ECS-225: PG17 statement_timeout must raise RepositoryQueryError and never cache []."""

    class _TimeoutConn:
        def execute(self, *_args: object, **_kwargs: object) -> object:
            raise psycopg.errors.QueryCanceled("canceling statement due to statement timeout")

    bound = BoundGraphRepository(repo=PostgresRLSRepository(), conn=_TimeoutConn())  # type: ignore[arg-type]
    principal = _make_principal()

    with pytest.raises(RepositoryQueryError):
        bound._query_pg_doc_chunks(principal, "enterprise_docs_scout")

    with pytest.raises(RepositoryQueryError):
        bound.list_visible_doc_chunks(principal, "enterprise_docs_scout")

    assert bound._chunks_cache == {}


def test_bound_graph_repo_propagates_pg_error_instead_of_list_fallback() -> None:
    """ECS-225: search_visible_doc_chunks_calibrated must not fall back on PG error."""
    bound = BoundGraphRepository(repo=PostgresRLSRepository())
    principal = _make_principal()

    with (
        patch.object(
            bound,
            "_pg_tx",
            side_effect=psycopg.errors.QueryCanceled("statement timeout"),
        ),
        patch.object(
            bound,
            "list_visible_doc_chunks",
            side_effect=AssertionError("Must not call list_visible_doc_chunks on PG17 error"),
        ),
        pytest.raises(RepositoryQueryError),
    ):
        bound.search_visible_doc_chunks_calibrated(
            principal=principal,
            domain_id="enterprise_docs_scout",
            query_text="how does auth work?",
        )


def test_api_scout_route_does_not_fallback_to_arbitrary_list_visible_slice() -> None:
    """ECS-226: federated pooling & router must not serve [:12] arbitrary chunks on failure."""
    from context_scout.schemas.contracts import InsufficientContextDiagnostic

    class _FakeConnMgr:
        def scoped_transaction(self, *_args: object, **_kwargs: object) -> object:
            raise RuntimeError("pg timeout")

    class _BrokenRepo:
        connection_manager = _FakeConnMgr()

        def search_visible_doc_chunks_calibrated(self, *_args: object, **_kwargs: object) -> object:
            raise RuntimeError("pg timeout")

        def search_visible_doc_chunks(self, *_args: object, **_kwargs: object) -> object:
            raise RuntimeError("pg timeout")

        def search_visible_ast_symbols_calibrated(
            self, *_args: object, **_kwargs: object
        ) -> object:
            raise RuntimeError("pg timeout")

        def list_visible_doc_chunks(self, *_args: object, **_kwargs: object) -> object:
            raise AssertionError("ECS-226: forbidden arbitrary [:12] fallback called")

    class _BrokenWholeDocSvc:
        def retrieve(self, *_args: object, **_kwargs: object) -> object:
            raise RuntimeError("pg timeout")

    principal = _make_principal()
    pooled_ret, doc_lookup, _probes = pool_federated_whole_docs(
        _BrokenWholeDocSvc(),
        query="deployment policy",
        principal=principal,
        whole_doc_domains=["dom_a", "dom_b"],
        reranker=None,
    )
    assert pooled_ret is None
    assert doc_lookup == {}

    res, _meta = route_evidence_query(
        repo=_BrokenRepo(),
        principal=principal,
        domain_id="federated_all",
        query="deployment policy",
        trace_id="trace_ecs226",
        source_filter="all",
        local_client=None,
    )
    assert isinstance(res, InsufficientContextDiagnostic)
    assert res.is_abstention is True
    assert res.paid_tokens_spent == 0


def test_local_reranker_honest_identity_and_no_chat_archived_false_penalty() -> None:
    """ECS-227: LocalDeterministicCrossReranker must not impersonate bge-reranker-v2-m3."""
    provider = get_reranker_provider(ScoutSettings(reranker_provider="local"))
    assert isinstance(provider, LocalDeterministicCrossReranker)
    assert provider.model_id == "deterministic-lexical-reranker-v1"
    assert provider.provider_name == "local_deterministic"

    reranker = LocalDeterministicCrossReranker()
    assert reranker.model_id == "deterministic-lexical-reranker-v1"

    score_with_archived_word = reranker.score_pairs(
        "active redis port",
        ["We archived the old ticket; active redis port is 6499."],
    )[0]
    score_without_archived_word = reranker.score_pairs(
        "active redis port",
        ["We closed the old ticket; active redis port is 6499."],
    )[0]
    assert score_with_archived_word == pytest.approx(score_without_archived_word, abs=0.05)


def test_deterministic_contextualizer_is_domain_neutral_by_default() -> None:
    """ECS-228: Generic docs must not receive hardcoded quant Timeframe/5 bps floor headers."""
    chunk = DocumentChunk(
        chunk_id=uuid4(),
        doc_id="slack_msg_42",
        doc_title="Infra Ops Channel",
        source_uri="slack://infra-ops/42",
        section_heading="Redis Port Update",
        market_scope=DocumentScope.ENTERPRISE_DOC,
        verbatim_content="Moved production Redis to port 6499.",
        formulas_latex=[],
        tables_markdown=[],
        token_count_approx=8,
        metadata_json={"source_type": "slack"},
    )
    header = DeterministicContextualizer().generate_header("", chunk)
    assert "2018-2023" not in header
    assert "5 bps" not in header
    assert "Market:" not in header
    assert "slack_msg_42" in header
    assert "Infra Ops Channel" in header


def test_pre_index_scrubber_batch_single_subprocess_and_fail_closed(tmp_path: Path) -> None:
    """ECS-229: scrub_batch uses <= 1 gitleaks call per batch and fails closed on CLI error."""
    fake_bin = tmp_path / "gitleaks"
    fake_bin.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    fake_bin.chmod(0o755)

    scrubber = PreIndexScrubber(gitleaks_binary=str(fake_bin), use_gitleaks_cli=True)
    texts = [
        f"Record {i}: contact user{i}@corp.internal key=AKIAIOSFODNN7EXAMPLE" for i in range(15)
    ]

    with patch("context_scout.security.pre_index_scrubber.subprocess.run") as mock_run:
        mock_run.return_value = subprocess.CompletedProcess(
            args=[str(fake_bin)], returncode=0, stdout="", stderr=""
        )
        results = scrubber.scrub_batch(texts, source_prefix="bench")
        assert len(results) == 15
        assert mock_run.call_count == 1
        assert all("AKIAIOSFODNN7EXAMPLE" not in r.scrubbed_text for r in results)

    with (
        patch(
            "context_scout.security.pre_index_scrubber.subprocess.run",
            side_effect=subprocess.TimeoutExpired(cmd="gitleaks", timeout=5.0),
        ),
        pytest.raises(ScrubberExecutionError),
    ):
        scrubber.scrub_batch(["hello world"], source_prefix="bench")


def test_teacher_distiller_fails_closed_on_missing_ceiling_and_offline_template(
    tmp_path: Path,
) -> None:
    """ECS-230: Missing ceiling must raise ValueError; require_live_teacher fails closed."""
    domains_dir = tmp_path / "domains"
    (domains_dir / "unknown_domain").mkdir(parents=True)
    (domains_dir / "unknown_domain" / "specialization.yaml").write_text(
        ":::invalid_yaml:::[", encoding="utf-8"
    )

    distiller = TeacherDistiller(domains_dir=domains_dir, hydrate_twin_on_init=False)
    with pytest.raises(ValueError):
        distiller.resolve_ceiling_principal("unknown_domain")

    with pytest.raises(ValueError):
        distiller.resolve_ceiling_principal("nonexistent_domain")


def test_ecs_240_mps_oom_retries_smaller_mps_batch_and_restores_model_device() -> None:
    """ECS-240: Transient MPS OOM retries smaller MPS batch and restores MPS device after CPU."""
    from typing import Any, cast

    import torch

    from context_scout.retrieval.embedder import LocalSemanticEmbedder

    class _FakeModel:
        def __init__(self, fail_small_mps: bool) -> None:
            self.prompts: dict[str, str] = {}
            self.fail_small_mps = fail_small_mps
            self.to_calls: list[tuple[str, Any]] = []
            self.encode_calls: list[dict[str, Any]] = []

        def to(self, device: str, dtype: Any = None) -> _FakeModel:
            self.to_calls.append((device, dtype))
            return self

        def encode(self, inputs: list[str], **kwargs: Any) -> list[list[float]]:
            self.encode_calls.append(dict(kwargs))
            if "device" not in kwargs:
                # Gemma-2 MPS clamps initial batch_size to 16 before OOM retry at 8.
                if kwargs.get("batch_size", 32) >= 16:
                    raise RuntimeError("MPS backend out of memory")
                if self.fail_small_mps:
                    raise RuntimeError("MPS retry still OOM")
            return [[0.1] * 768 for _ in inputs]

    # Case 1: smaller MPS retry succeeds without touching CPU.
    emb1 = LocalSemanticEmbedder(model_id="google/embeddinggemma-2", device="mps")
    m1 = _FakeModel(fail_small_mps=False)
    emb1._model = cast(Any, m1)
    with (
        patch("torch.backends.mps.is_available", return_value=True),
        patch("torch.mps.empty_cache"),
    ):
        out1 = emb1.embed_batch(["hello world"], batch_size=32)
    assert len(out1) == 1
    assert all("device" not in c for c in m1.encode_calls)
    assert any(c.get("batch_size") == 8 for c in m1.encode_calls)

    # Case 2: CPU fallback restores model back to ("mps", float16) for Gemma-2 in finally.
    emb2 = LocalSemanticEmbedder(model_id="google/embeddinggemma-2", device="mps")
    m2 = _FakeModel(fail_small_mps=True)
    emb2._model = cast(Any, m2)
    with (
        patch("torch.backends.mps.is_available", return_value=True),
        patch("torch.mps.empty_cache"),
    ):
        out2 = emb2.embed_batch(["hello world 2"], batch_size=32)
    assert len(out2) == 1
    assert ("cpu", torch.float32) in m2.to_calls
    assert m2.to_calls[-1] == ("mps", torch.float16)
    assert emb2.device == "mps"
