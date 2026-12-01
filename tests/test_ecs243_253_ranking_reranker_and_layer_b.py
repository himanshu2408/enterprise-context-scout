"""Regression tests for ECS-243, ECS-244, and ECS-249 through ECS-253."""

from __future__ import annotations

import uuid
from contextlib import contextmanager
from typing import Any
from unittest.mock import MagicMock

from context_scout.agents.domain_registry import DomainRegistry
from context_scout.agents.scout_workflow import LocalGemmaClient, ScoutWorkflow
from context_scout.db.repos.types_and_helpers import _compute_calibrated_relevance
from context_scout.db.repositories import DocChunkRecord, PostgresRLSRepository
from context_scout.evals.enterprise_rag_bench.evaluator import (
    BenchQueryCase,
    evaluate_layer_a_retrieval,
)
from context_scout.evals.enterprise_rag_bench.hf_runner import _score_fact_grounding
from context_scout.retrieval.reranker import SentenceTransformersRerankerProvider
from context_scout.schemas.contracts import (
    AuthorityRules,
    DocCitationSpan,
    DomainPackManifest,
    ImplementationContextPack,
    PrincipalContext,
    RoleType,
)


def test_ecs_243_high_cosine_zero_lexical_paraphrase_not_penalized_at_068() -> None:
    """ECS-243: high-cosine semantic paraphrase (>=0.70) uses 0.88 cap instead of 0.68."""
    score, lex_cov, is_boiler = _compute_calibrated_relevance(
        query_text="How do we keep stop-and-go chat sessions cheap without replaying history?",
        title="KV Cache Prefix Eviction",
        section="TTL Policy",
        content="Prefix cache entries expire after 600s idle window in SSD tier.",
        cosine_similarity=0.80,
        bm25_score=0.0,
        trigram_score=0.0,
        raw_rrf_score=0.5,
        authority_weight=1.0,
    )
    assert is_boiler is False
    assert lex_cov == 0.0
    # Previously capped at 0.80 * 0.68 = 0.544; now 0.58 * 0.80 + 0.10 * 0.5 = 0.514 -> >= 0.51
    # And with high RRF + authority=1.2 it can reach 0.80 * 0.88 = 0.704 instead of 0.544.
    score_high_rrf, _, _ = _compute_calibrated_relevance(
        query_text="How do we keep stop-and-go chat sessions cheap without replaying history?",
        title="KV Cache Prefix Eviction",
        section="TTL Policy",
        content="Prefix cache entries expire after 600s idle window in SSD tier.",
        cosine_similarity=0.80,
        bm25_score=0.0,
        trigram_score=0.0,
        raw_rrf_score=1.0,
        authority_weight=1.5,
    )
    assert score > 0.50
    assert score_high_rrf > 0.60


def test_ecs_243_per_doc_diversification_caps_primary_chunks_per_doc() -> None:
    """ECS-243: search_doc_chunks_hybrid_rrf caps primary hits at 2 chunks/doc before overflow."""
    repo = PostgresRLSRepository()
    doc_a_ids = [uuid.uuid4() for _ in range(4)]
    doc_b_id = uuid.uuid4()
    doc_c_id = uuid.uuid4()
    fake_rows = [
        (
            cid,
            "Doc A",
            f"Sec {idx}",
            1,
            1,
            1,
            1.0,
            1.0,
            0.90 - idx * 0.01,
            0.5,
            "alpha beta",
            "GLOBAL",
            "doc_a",
        )
        for idx, cid in enumerate(doc_a_ids)
    ] + [
        (doc_b_id, "Doc B", "Sec 0", 5, 5, 5, 1.0, 0.5, 0.75, 0.2, "alpha beta", "GLOBAL", "doc_b"),
        (doc_c_id, "Doc C", "Sec 0", 6, 6, 6, 1.0, 0.4, 0.72, 0.2, "alpha beta", "GLOBAL", "doc_c"),
    ]
    conn = MagicMock()
    conn.execute.return_value.fetchall.return_value = fake_rows
    hits = repo.search_doc_chunks_hybrid_rrf(
        conn=conn,
        domain_id="d_test",
        query_text="alpha beta",
        query_embedding=[0.1] * 128,
        top_k=4,
    )
    assert len(hits) == 4
    returned_ids = [h.item_id for h in hits]
    assert doc_b_id in returned_ids
    assert doc_c_id in returned_ids
    assert sum(1 for cid in returned_ids if cid in doc_a_ids) == 2


def test_ecs_252_cross_encoder_score_pairs_monotonic_logit_mapping() -> None:
    """ECS-252: raw CrossEncoder logits in [0, 1] and outside [0, 1] map strictly monotonically."""
    provider = SentenceTransformersRerankerProvider(model_id="BAAI/bge-reranker-v2-m3")
    fake_model = MagicMock()
    fake_model.predict.return_value = [-3.0, 0.1, 0.99, 3.5]
    provider._get_model = lambda: fake_model  # type: ignore[method-assign]
    scores = provider.score_pairs("query", ["d1", "d2", "d3", "d4"])
    assert len(scores) == 4
    assert scores[0] < scores[1] < scores[2] < scores[3]
    assert 0.5 < scores[1] < scores[2] < 0.75


def test_ecs_253_evaluator_requires_abstention_when_forbidden_docs_empty() -> None:
    """ECS-253: info_not_found (forbidden_doc_ids=()) only counts TP when predicted_abstain=True."""
    principal = PrincipalContext(
        user_id="u1",
        role=RoleType.ENGINEER,
        allowed_scopes=["public_eng"],
        tenant_id=uuid.uuid4(),
    )
    chunk_id = uuid.uuid4()
    fake_hit = MagicMock()
    fake_hit.item_id = chunk_id
    fake_hit.calibrated_score = 0.80
    fake_hit.normalized_rrf_score = 0.80
    fake_chunk = DocChunkRecord(
        chunk_id=chunk_id,
        tenant_id=principal.tenant_id,
        domain_id="d_eval",
        doc_id="doc_unrelated",
        doc_title="Unrelated",
        source_uri="bench://slack/u",
        market_scope="ENTERPRISE_DOC",
        published_date=None,
        authority_weight=1.0,
        section_heading="S",
        contextual_header="H",
        verbatim_content="Unrelated content",
        metadata_json={},
        allowed_scopes=["public_eng"],
        embedding=[0.1] * 768,
    )

    class _FakeRepo:
        def search_doc_chunks_hybrid_rrf(self, **kwargs: object) -> list[Any]:
            return [fake_hit]

        def get_doc_chunks_by_ids(
            self, conn: object, domain_id: str, chunk_ids: list[uuid.UUID]
        ) -> list[DocChunkRecord]:
            return [fake_chunk]

    class _FakeMgr:
        @contextmanager
        def scoped_transaction(
            self, principal: PrincipalContext, enable_hnsw_iterative_scan: bool = True
        ) -> Any:
            yield MagicMock()

    case = BenchQueryCase(
        query_id="q_inf",
        category="info_not_found",
        query="What is the secret unicorn budget?",
        gold_doc_ids=(),
        query_embedding=[0.1] * 768,
        forbidden_doc_ids=(),
        expected_abstain=True,
    )
    rep_fail = evaluate_layer_a_retrieval(
        conn_mgr=_FakeMgr(),  # type: ignore[arg-type]
        pg_repo=_FakeRepo(),  # type: ignore[arg-type]
        principal=principal,
        domain_id="d_eval",
        cases=[case],
        abstention_score_floor=0.25,
    )
    assert rep_fail.abstention_recall == 0.0

    rep_pass = evaluate_layer_a_retrieval(
        conn_mgr=_FakeMgr(),  # type: ignore[arg-type]
        pg_repo=_FakeRepo(),  # type: ignore[arg-type]
        principal=principal,
        domain_id="d_eval",
        cases=[case],
        abstention_score_floor=0.90,
    )
    assert rep_pass.abstention_recall == 1.0


def test_ecs_250_score_fact_grounding_requires_substance_and_numbers() -> None:
    """ECS-250: rejects 1-generic-word overlap and enforces numeric grounding."""
    fact = "Typical restore time from snapshots is 30 minutes."
    assert _score_fact_grounding(fact, "What restore time is typical?") is False
    assert (
        _score_fact_grounding(fact, "Typical restore time from snapshots is 90 minutes.") is False
    )
    assert _score_fact_grounding(fact, "Snapshot restore typically takes 30 minutes.") is True


def test_ecs_251_document_truth_domain_routes_api_query_to_docs() -> None:
    """ECS-251: primary_truth_source='document' with 0 code files does not abstain on API terms."""
    tenant_id = uuid.uuid4()
    principal = PrincipalContext(
        user_id="u_doc",
        role=RoleType.ENGINEER,
        allowed_scopes=["public_docs"],
        tenant_id=tenant_id,
    )
    doc_chunk = DocChunkRecord(
        chunk_id=uuid.uuid4(),
        tenant_id=tenant_id,
        domain_id="doc_only_api",
        doc_id="api_spec_1",
        doc_title="OpenAI-Compatible Multipart Upload Limits",
        source_uri="bench://slack/api_spec_1",
        market_scope="ENTERPRISE_DOC",
        published_date=None,
        authority_weight=1.0,
        section_heading="Upload Limits",
        contextual_header="OpenAI-compatible API endpoints multipart upload limits",
        verbatim_content=(
            "Default file upload limit is 25 MB and total request size limit is 100 MB "
            "for OpenAI-compatible API endpoints."
        ),
        metadata_json={},
        allowed_scopes=["public_docs"],
        embedding=[0.1] * 768,
    )

    class _DocOnlyRepo:
        def list_visible_code_files(self, p: PrincipalContext, d: str) -> list[Any]:
            return []

        def list_visible_ast_symbols(self, p: PrincipalContext, d: str) -> list[Any]:
            return []

        def list_visible_ast_edges(self, p: PrincipalContext, d: str) -> list[Any]:
            return []

        def count_visible_doc_chunks(
            self, p: PrincipalContext, d: str, *, max_scan_rows: int | None = None
        ) -> tuple[int, int]:
            return (1, 0)

        def list_visible_doc_chunks(
            self, p: PrincipalContext, d: str, *args: Any, **kwargs: Any
        ) -> list[DocChunkRecord]:
            return [doc_chunk]

        def search_visible_doc_chunks(
            self, p: PrincipalContext, d: str, query_text: str = "", **kwargs: Any
        ) -> list[DocChunkRecord]:
            return [doc_chunk]

        def search_visible_doc_chunks_calibrated(
            self, p: PrincipalContext, d: str, query_text: str = "", **kwargs: Any
        ) -> tuple[list[DocChunkRecord], list[Any]]:
            hit = MagicMock()
            hit.item_id = doc_chunk.chunk_id
            hit.calibrated_score = 0.82
            hit.normalized_rrf_score = 0.82
            return [doc_chunk], [hit]

    reg = DomainRegistry()
    reg.register(
        DomainPackManifest(
            domain_id="doc_only_api",
            display_name="Doc Only API",
            base_model_id="google/gemma-4-26B-A4B-it",
            lora_adapter_id="adapter_doc_only_api",
            lora_adapter_path="adapters/none",
            mcp_read_tools_allowed=["list_visible_doc_chunks"],
            authority_rules=AuthorityRules(primary_truth_source="document"),
            output_contract="ImplementationContextPack",
            default_scopes=["public_docs"],
        )
    )

    def _fake_brief(*args: Any, **kwargs: Any) -> str:
        return (
            '{"brief_title": "Upload Limits", "domain_id": "doc_only_api", '
            '"executive_summary": '
            '"Default file upload limit is 25 MB and total request size limit is 100 MB.", '
            '"core_findings_and_rules": ["File upload limit is 25 MB."], '
            '"domain_constraints_and_caveats": ["Applies to OpenAI-compatible API endpoints."], '
            '"known_risks_and_failure_modes": ["Requests above 100 MB fail."], '
            '"sufficiency_verdict": "sufficient", "missing_aspects": []}'
        )

    wf = ScoutWorkflow(
        registry=reg,
        repo=_DocOnlyRepo(),
        local_client=LocalGemmaClient(offline_mode=True, completion_fixture=_fake_brief),
    )
    res = wf.run(
        user_prompt=(
            "What are the default size limits for file uploads and total request size "
            "on the OpenAI-compatible API endpoints?"
        ),
        principal=principal,
        domain_id="doc_only_api",
    )
    assert isinstance(res, ImplementationContextPack)
    assert isinstance(
        DocCitationSpan(
            chunk_id=res.supporting_doc_citations[0].chunk_id,
            doc_id=res.supporting_doc_citations[0].doc_id,
            doc_title=res.supporting_doc_citations[0].doc_title,
            source_uri=res.supporting_doc_citations[0].source_uri,
            section_heading=res.supporting_doc_citations[0].section_heading,
            verbatim_quote=res.supporting_doc_citations[0].verbatim_quote,
        ),
        DocCitationSpan,
    )
    assert res.supporting_doc_citations[0].doc_id == "api_spec_1"


def test_ecs_254_citation_gate_only_enforces_rest_page_id_on_rest_provenance() -> None:
    """ECS-254: URLs containing 'confluence' validate generically unless REST metadata exists."""
    from context_scout.agents.citation_gate import DocumentCitationGate

    gate = DocumentCitationGate(min_overlap_ratio=1.0)
    tid = uuid.uuid4()
    c_export_id = uuid.uuid4()
    c_rest_id = uuid.uuid4()

    export_chunk = DocChunkRecord(
        chunk_id=c_export_id,
        tenant_id=tid,
        domain_id="d_cit",
        doc_id="dsid_abc",
        doc_title="Runbook",
        source_uri="bench://confluence/dsid_abc",
        market_scope="ENTERPRISE_DOC",
        published_date=None,
        authority_weight=1.0,
        section_heading="Rollback",
        contextual_header="Rollback steps",
        verbatim_content="Runbook step 1: snapshot database before upgrade.",
        metadata_json={},
        allowed_scopes=["public_docs"],
        embedding=[0.1] * 768,
    )
    export_cit = DocCitationSpan(
        chunk_id=str(c_export_id),
        doc_id="dsid_abc",
        doc_title="Runbook",
        source_uri="bench://confluence/dsid_abc",
        section_heading="Rollback",
        verbatim_quote="Runbook step 1: snapshot database before upgrade.",
    )
    res_ok = gate.verify_citations([export_cit], [export_chunk], domain_id="d_cit")
    assert res_ok.passed is True

    rest_chunk = DocChunkRecord(
        chunk_id=c_rest_id,
        tenant_id=tid,
        domain_id="d_cit",
        doc_id="confluence:12345",
        doc_title="REST Page",
        source_uri="https://acme.atlassian.net/wiki/spaces/ENG/pages/12345",
        market_scope="ENTERPRISE_DOC",
        published_date=None,
        authority_weight=1.0,
        section_heading="Auth",
        contextual_header="Auth",
        verbatim_content="Use mTLS for service-to-service traffic.",
        metadata_json={"page_id": "12345", "version": 2},
        allowed_scopes=["public_docs"],
        embedding=[0.1] * 768,
    )
    rest_cit_bad = DocCitationSpan(
        chunk_id=str(c_rest_id),
        doc_id="confluence:12345",
        doc_title="REST Page",
        source_uri="https://acme.atlassian.net/wiki/spaces/ENG/pages/12345",
        section_heading="Auth",
        verbatim_quote="Use mTLS for service-to-service traffic.",
    )
    res_bad = gate.verify_citations([rest_cit_bad], [rest_chunk], domain_id="d_cit")
    assert res_bad.passed is False


def test_ecs_255_mcp_search_visible_doc_chunks_fail_closed_and_websearch_tsquery() -> None:
    """ECS-255: preserves 'market', uses websearch_to_tsquery for 'not', returns [] on stopwords."""
    import psycopg

    from context_scout.config import ScoutSettings
    from context_scout.mcp_servers.common import PostgresScoutGraphAdapter

    fake_conn = MagicMock()
    fake_conn.execute.return_value.fetchall.return_value = []

    class _FakeMgr:
        @contextmanager
        def scoped_transaction(self, principal: PrincipalContext, **kwargs: Any) -> Any:
            yield fake_conn

    adapter = PostgresScoutGraphAdapter(
        _FakeMgr(),  # type: ignore[arg-type]
        settings=ScoutSettings(db_app_url="postgresql://u:p@127.0.0.1:54329/db"),
    )
    p = PrincipalContext(
        user_id="u1", role=RoleType.ENGINEER, allowed_scopes=["public"], tenant_id=uuid.uuid4()
    )
    assert adapter.search_visible_doc_chunks(p, "d1", "the and for") == []
    fake_conn.execute.assert_not_called()

    adapter.search_visible_doc_chunks(p, "d1", "why not market oauth")
    sql_call, params_call = fake_conn.execute.call_args[0]
    assert "websearch_to_tsquery" in sql_call
    assert "market" in params_call[0]

    fake_conn.execute.side_effect = psycopg.OperationalError("pg down")
    import pytest

    with pytest.raises(psycopg.OperationalError):
        adapter.search_visible_doc_chunks(p, "d1", "oauth")


def test_ecs_256_bound_graph_pg_caps_unfiltered_doc_chunk_scan() -> None:
    """ECS-256: _query_pg_doc_chunks appends LIMIT when chunk_ids is None."""
    from context_scout.agents.preflight_gate import BoundGraphRepository

    fake_conn = MagicMock()
    fake_conn.execute.return_value.fetchall.return_value = []
    bound = BoundGraphRepository(None, conn=fake_conn)
    p = PrincipalContext(
        user_id="u1", role=RoleType.ENGINEER, allowed_scopes=["public"], tenant_id=uuid.uuid4()
    )
    bound._query_pg_doc_chunks(p, "d_large", max_rows=1234)
    sql_call, params_call = fake_conn.execute.call_args[0]
    assert "LIMIT %s" in sql_call
    assert params_call[-1] == 1234


def test_ecs_258_chitchat_filter_allows_berlin_holiday_status_and_blocks_cake() -> None:
    """ECS-258: business/city nouns pass relevance check while baking canary still abstains."""
    from context_scout.agents.preflight_gate import BoundGraphRepository
    from context_scout.agents.workflow_pkg.models_and_parsing import (
        _evaluate_query_domain_relevance,
    )

    p = PrincipalContext(
        user_id="u1", role=RoleType.ENGINEER, allowed_scopes=["public"], tenant_id=uuid.uuid4()
    )
    bound = BoundGraphRepository(MagicMock())
    assert (
        _evaluate_query_domain_relevance("What is our Berlin holiday status?", "d1", bound, p)
        is None
    )
    assert (
        _evaluate_query_domain_relevance(
            "What is the best recipe for baking a chocolate cake today?", "d1", bound, p
        )
        is not None
    )


def test_ecs_259_preflight_validator_honors_cross_encoder_score() -> None:
    """ECS-259: Check 3 passes when cross_encoder_score >= 0.60 even if RRF < 0.65."""
    from context_scout.agents.preflight_gate import PreFlightValidator

    val = PreFlightValidator()
    rep = val.validate(
        code_slices=[],
        user_prompt="How does prefix cache eviction work?",
        supporting_doc_citations=[],
        normalized_rrf_score=0.44,
        cross_encoder_score=0.92,
        domain_id="d1",
    )
    assert rep.check_results["check_3_rrf"] is True
