"""Regression & negative-control tests for synthesizer, workflow passes, and tuning security."""

from __future__ import annotations

import inspect
import json
import math
import uuid
from datetime import date
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

from context_scout.agents.domain_registry import DomainRegistry
from context_scout.agents.workflow_pkg.agentic_doc_retriever import AgenticRetrievalResult
from context_scout.agents.workflow_pkg.doc_brief_synthesizer import DocBriefSynthesizerMixin
from context_scout.agents.workflow_pkg.local_gemma_client import LocalGemmaClient
from context_scout.agents.workflow_pkg.workflow_runner import ScoutWorkflow
from context_scout.db.repositories import DocChunkRecord, InMemoryRLSRepository
from context_scout.evals.unseen_repo_dataset import FROZEN_DOC_ADAPTER_SHA256
from context_scout.schemas.contracts import (
    AuthorityRules,
    DomainPackManifest,
    InsufficientContextDiagnostic,
    PrincipalContext,
    RoleType,
)
from context_scout.tuning import mlx_dpo_and_rslora
from context_scout.tuning.distiller_pkg import public_corpus_streamer

REPO_ROOT = Path(__file__).resolve().parents[1]

OWNED_FILES: tuple[str, ...] = (
    "src/context_scout/agents/workflow_pkg/doc_brief_synthesizer.py",
    "src/context_scout/agents/workflow_pkg/graph1_phase_a_retrieval.py",
    "src/context_scout/agents/workflow_pkg/graph1_phase_b_gate.py",
    "src/context_scout/agents/workflow_pkg/local_gemma_client.py",
    "src/context_scout/agents/workflow_pkg/workflow_runner.py",
    "src/context_scout/schemas/contracts.py",
    "src/context_scout/tuning/distiller_pkg/public_corpus_streamer.py",
    "src/context_scout/tuning/mlx_dpo_and_rslora.py",
    "src/context_scout/evals/unseen_repo_dataset.py",
    "tests/test_no_hacks_synthesizer_and_security.py",
)


def _make_doc_chunk(
    *,
    doc_id: str,
    title: str,
    content: str,
    domain_id: str = "enterprise_docs_scout",
    pub_date: date = date(2025, 6, 15),
    ordinal: int = 0,
    scopes: list[str] | None = None,
) -> DocChunkRecord:
    return DocChunkRecord(
        chunk_id=uuid.uuid4(),
        domain_id=domain_id,
        doc_id=doc_id,
        doc_title=title,
        source_uri=f"https://docs.internal.example/{doc_id}",
        market_scope="GLOBAL",
        published_date=pub_date,
        authority_weight=1.0,
        section_heading="Specification",
        contextual_header=f"[confluence | {pub_date.isoformat()}]",
        verbatim_content=content,
        metadata_json={"source_type": "confluence"},
        allowed_scopes=scopes or ["public", "public_docs", "public_eng"],
        embedding=[0.25] * 768,
        source_type="confluence",
        chunk_ordinal=ordinal,
    )


def _make_doc_registry(domain_id: str = "enterprise_docs_scout") -> DomainRegistry:
    reg = DomainRegistry()
    reg.register(
        DomainPackManifest(
            domain_id=domain_id,
            display_name="Enterprise Docs Test",
            base_model_id="google/gemma-4-26B-A4B-it",
            lora_adapter_id=f"adapter_{domain_id}",
            lora_adapter_path="adapters/none",
            mcp_read_tools_allowed=["list_visible_doc_chunks"],
            authority_rules=AuthorityRules(primary_truth_source="document"),
            output_contract="ImplementationContextPack",
            default_scopes=["public", "public_docs", "public_eng"],
        )
    )
    return reg


def test_bug_a_abstention_with_empty_citations_not_hijacked_to_extractive_fallback() -> None:
    """Bug A (qst_0481, mh_0291): LLM insufficient verdict with [] citations must abstain at $0."""
    domain_id = "enterprise_docs_scout"
    principal = PrincipalContext(
        user_id="bug_a_tester",
        role=RoleType.ENGINEER,
        allowed_scopes=["public", "public_docs", "public_eng"],
    )
    repo = InMemoryRLSRepository()
    decoy_chunk = _make_doc_chunk(
        doc_id="fin_gl_overview",
        title="Finance Tagging Policy",
        content=(
            "Finance owns the final mapping of department cost tags to GL codes during "
            "quarterly close, reviewed by Corporate Accounting."
        ),
        domain_id=domain_id,
    )
    repo.insert_doc_chunk(principal, decoy_chunk)

    abstain_json = json.dumps(
        {
            "brief_title": "Insufficient Evidence for GL Mapping Table",
            "domain_id": domain_id,
            "executive_summary": (
                "The retrieved documents state that Finance owns GL tag mapping, "
                "but the specific GL code mapping table requested is absent."
            ),
            "core_findings_and_rules": [
                "No specific GL code mapping table is present in the indexed corpus."
            ],
            "domain_constraints_and_caveats": ["Abstaining due to missing mapping table."],
            "known_risks_and_failure_modes": ["Cannot fabricate missing GL codes."],
            "sufficiency_verdict": "insufficient",
            "missing_aspects": ["Complete GL code mapping table"],
            "verified_citations": [],
        }
    )

    client = LocalGemmaClient(offline_mode=False, use_live_mlx=True)
    wf = ScoutWorkflow(
        registry=_make_doc_registry(domain_id),
        repo=repo,
        local_client=client,
    )
    with patch.object(LocalGemmaClient, "_call_in_process_mlx", return_value=abstain_json):
        kb = client.generate_domain_knowledge_brief(
            user_prompt="Provide the complete Finance GL code mapping table for department tags.",
            domain_id=domain_id,
            repo=repo,
            principal=principal,
            pre_retrieved_chunks=[decoy_chunk],
        )
        assert kb is not None
        assert kb.sufficiency_verdict == "insufficient"
        assert kb.verified_citations == []
        assert kb.synthesis_mode in {"live_base_gemma4_json", "live_qlora_json"}

        wf_res = wf.run(
            user_prompt="Provide the complete Finance GL code mapping table for department tags.",
            principal=principal,
            domain_id=domain_id,
            pre_retrieved_chunks=[decoy_chunk],
        )

    assert isinstance(wf_res, InsufficientContextDiagnostic), (
        f"Expected InsufficientContextDiagnostic abstention, got {type(wf_res).__name__}: {wf_res}"
    )
    assert wf_res.paid_tokens_spent == 0


def test_fail_closed_citations_never_keep_ungrounded_or_substitute_extractive() -> None:
    """Synthesizer must drop ungrounded citations and never force completeness_ratio=1.0."""
    domain_id = "enterprise_docs_scout"
    principal = PrincipalContext(
        user_id="cit_gate_tester",
        role=RoleType.ENGINEER,
        allowed_scopes=["public", "public_docs", "public_eng"],
    )
    repo = InMemoryRLSRepository()
    real_chunk = _make_doc_chunk(
        doc_id="traffic_escrow_spec",
        title="Canary Deployment Traffic Control",
        content=(
            "TrafficEscrow holds back full production user routing until automated smoke "
            "canary metrics remain green for thirty minutes."
        ),
        domain_id=domain_id,
    )
    repo.insert_doc_chunk(principal, real_chunk)
    client = LocalGemmaClient(offline_mode=False, use_live_mlx=True)

    # 1. Insufficient verdict with hallucinated citation must clear verified_citations to []
    ungrounded_insufficient = json.dumps(
        {
            "brief_title": "Insufficient",
            "domain_id": domain_id,
            "executive_summary": "Topic not covered in corpus.",
            "core_findings_and_rules": ["Not covered."],
            "domain_constraints_and_caveats": ["None."],
            "known_risks_and_failure_modes": ["None."],
            "sufficiency_verdict": "insufficient",
            "missing_aspects": ["quantum photonic router"],
            "verified_citations": [
                {
                    "chunk_id": "00000000-0000-0000-0000-000000000999",
                    "doc_id": "ghost_doc",
                    "doc_title": "Ghost",
                    "source_uri": "https://ghost.invalid",
                    "section_heading": "Ghost",
                    "verbatim_quote": "Completely fabricated quote.",
                }
            ],
        }
    )
    with patch.object(
        LocalGemmaClient, "_call_in_process_mlx", return_value=ungrounded_insufficient
    ):
        kb_insuff = client.generate_domain_knowledge_brief(
            user_prompt="How does the quantum photonic router work?",
            domain_id=domain_id,
            repo=repo,
            principal=principal,
            pre_retrieved_chunks=[real_chunk],
        )
    assert kb_insuff is not None
    assert kb_insuff.sufficiency_verdict == "insufficient"
    assert kb_insuff.verified_citations == []

    # 2. Sufficient verdict with ONLY ungrounded citations must NOT substitute extractive citations
    ungrounded_sufficient = json.dumps(
        {
            "brief_title": "Hallucinated Answer",
            "domain_id": domain_id,
            "executive_summary": "The release blocker is SmokeRewind.",
            "core_findings_and_rules": ["SmokeRewind blocks traffic."],
            "domain_constraints_and_caveats": ["None."],
            "known_risks_and_failure_modes": ["None."],
            "sufficiency_verdict": "sufficient",
            "missing_aspects": [],
            "verified_citations": [
                {
                    "chunk_id": str(real_chunk.chunk_id),
                    "doc_id": real_chunk.doc_id,
                    "doc_title": real_chunk.doc_title,
                    "source_uri": real_chunk.source_uri,
                    "section_heading": "Specification",
                    "verbatim_quote": "SmokeRewind blocks ninety nine percent of packets.",
                }
            ],
        }
    )
    with patch.object(LocalGemmaClient, "_call_in_process_mlx", return_value=ungrounded_sufficient):
        kb_ungrounded = client.generate_domain_knowledge_brief(
            user_prompt="Which mechanism gates production user routing during smoke canary runs?",
            domain_id=domain_id,
            repo=repo,
            principal=principal,
            pre_retrieved_chunks=[real_chunk],
        )
    assert kb_ungrounded is not None
    assert kb_ungrounded.sufficiency_verdict == "insufficient"
    assert kb_ungrounded.verified_citations == []

    # 3. Grounded semantic paraphrase with zero lexical facet hits must NOT fake completeness=1.0
    paraphrase_grounded = json.dumps(
        {
            "brief_title": "TrafficEscrow Mechanism",
            "domain_id": domain_id,
            "executive_summary": "TrafficEscrow prevents unverified builds from taking live load.",
            "core_findings_and_rules": [
                "TrafficEscrow holds back full production user routing until automated smoke "
                "canary metrics remain green for thirty minutes."
            ],
            "domain_constraints_and_caveats": ["Requires 30-minute green window."],
            "known_risks_and_failure_modes": ["Premature promotion if disabled."],
            "sufficiency_verdict": "sufficient",
            "missing_aspects": [],
            "verified_citations": [
                {
                    "chunk_id": str(real_chunk.chunk_id),
                    "doc_id": real_chunk.doc_id,
                    "doc_title": real_chunk.doc_title,
                    "source_uri": real_chunk.source_uri,
                    "section_heading": "Specification",
                    "verbatim_quote": (
                        "TrafficEscrow holds back full production user routing until automated "
                        "smoke canary metrics remain green for thirty minutes."
                    ),
                }
            ],
        }
    )
    with patch.object(LocalGemmaClient, "_call_in_process_mlx", return_value=paraphrase_grounded):
        kb_para = client.generate_domain_knowledge_brief(
            user_prompt="Which safeguard stops an untested artifact from receiving live requests?",
            domain_id=domain_id,
            repo=repo,
            principal=principal,
            pre_retrieved_chunks=[real_chunk],
        )
    assert kb_para is not None
    assert len(kb_para.verified_citations) == 1
    assert kb_para.completeness_ratio == 0.0


def test_bug_c_no_missing_from_indexed_corpus_banner_in_executive_summary() -> None:
    """Bug C (qst_0440, mh_0487): executive_summary must never append missing-aspect banners."""
    domain_id = "enterprise_docs_scout"
    principal = PrincipalContext(
        user_id="bug_c_tester",
        role=RoleType.ENGINEER,
        allowed_scopes=["public", "public_docs", "public_eng"],
    )
    repo = InMemoryRLSRepository()
    chunk = _make_doc_chunk(
        doc_id="audit_export_sop",
        title="Customer Audit Log Export SOP",
        content=(
            "Customer-managed audit log exports stream signed JSONL batches every 15 minutes "
            "to the tenant S3 bucket using KMS envelope encryption."
        ),
        domain_id=domain_id,
    )
    repo.insert_doc_chunk(principal, chunk)

    clean_summary = (
        "Audit log exports stream signed JSONL batches every 15 minutes using KMS encryption."
    )
    llm_json = json.dumps(
        {
            "brief_title": "Audit Log Export SOP",
            "domain_id": domain_id,
            "executive_summary": clean_summary,
            "core_findings_and_rules": [
                "Signed JSONL batches stream every 15 minutes with KMS envelope encryption."
            ],
            "domain_constraints_and_caveats": ["Tenant S3 bucket required."],
            "known_risks_and_failure_modes": ["KMS key revocation halts export."],
            "sufficiency_verdict": "sufficient",
            "missing_aspects": ["hipaa baa addendum retention schedule"],
            "verified_citations": [
                {
                    "chunk_id": str(chunk.chunk_id),
                    "doc_id": chunk.doc_id,
                    "doc_title": chunk.doc_title,
                    "source_uri": chunk.source_uri,
                    "section_heading": "Specification",
                    "verbatim_quote": (
                        "Customer-managed audit log exports stream signed JSONL batches every "
                        "15 minutes to the tenant S3 bucket using KMS envelope encryption."
                    ),
                }
            ],
        }
    )

    client = LocalGemmaClient(offline_mode=False, use_live_mlx=True)
    with patch.object(LocalGemmaClient, "_call_in_process_mlx", return_value=llm_json):
        kb = client.generate_domain_knowledge_brief(
            user_prompt=(
                "How do customer audit log exports stream to S3 and what is the "
                "HIPAA BAA addendum retention schedule?"
            ),
            domain_id=domain_id,
            repo=repo,
            principal=principal,
            pre_retrieved_chunks=[chunk],
        )

    assert kb is not None
    assert kb.executive_summary == clean_summary
    assert "Missing from indexed corpus" not in kb.executive_summary
    assert len(kb.missing_aspects) >= 1
    assert len(kb.missing_or_unverified_aspects) >= 1


def test_temporal_supersession_bias_removed_and_capacity_raised() -> None:
    """Verifies neutral temporal guidance, 14-doc/28-chunk retrieval, and 24-chunk formatting."""
    domain_id = "enterprise_docs_scout"
    principal = PrincipalContext(
        user_id="temporal_tester",
        role=RoleType.ENGINEER,
        allowed_scopes=["public", "public_docs", "public_eng"],
    )
    chunks = [
        _make_doc_chunk(
            doc_id=f"doc_{idx:02d}",
            title=f"Architecture Decision {idx:02d}",
            content=(
                f"Document {idx:02d} records event milestone {idx} with concrete "
                f"operational metrics and rollout verification gates."
            ),
            domain_id=domain_id,
            pub_date=date(2024 + (idx % 3), (idx % 12) + 1, 10),
            ordinal=ord_i,
        )
        for idx in range(14)
        for ord_i in range(2)
    ]

    formatted = DocBriefSynthesizerMixin._format_full_chunks_for_synthesis(
        chunks, max_chunks=24, max_per_doc=3, max_total_chars=36_000
    )
    assert len(formatted) == 24
    joined_formatted = "\n".join(formatted)
    assert "NEWER EVIDENCE SUPERSEDES OLDER" not in joined_formatted
    # At least 12 of the 14 documents must be represented in the 24 formatted chunks
    docs_in_prompt = {
        f"doc_{idx:02d}" for idx in range(14) if f"doc_id=doc_{idx:02d}" in joined_formatted
    }
    assert len(docs_in_prompt) >= 12

    captured_retriever_kwargs: dict[str, Any] = {}
    captured_prompts: list[str] = []

    class _PgLikeRepo:
        def search_doc_chunks_hybrid_rrf(self, *_a: Any, **_kw: Any) -> list[DocChunkRecord]:
            return chunks[:4]

        def search_doc_chunks_lexical_exact(self, *_a: Any, **_kw: Any) -> list[DocChunkRecord]:
            return chunks[:4]

        def list_visible_doc_chunks(self, *_a: Any, **_kw: Any) -> list[DocChunkRecord]:
            return chunks

        def search_visible_doc_chunks(self, *_a: Any, **_kw: Any) -> list[DocChunkRecord]:
            return chunks

    class _SpyAgenticRetriever:
        def __init__(
            self,
            repo: Any,
            reranker: Any = None,
            embed_fn: Any = None,
            max_hops: int = 3,
            llm_complete_fn: Any = None,
        ) -> None:
            captured_retriever_kwargs["init_llm_complete_fn"] = llm_complete_fn
            captured_retriever_kwargs["max_hops"] = max_hops

        def retrieve(
            self,
            *,
            principal: PrincipalContext,
            domain_id: str,
            query: str,
            top_docs: int = 14,
            max_chunks_total: int = 28,
            llm_complete_fn: Any = None,
        ) -> AgenticRetrievalResult:
            captured_retriever_kwargs["top_docs"] = top_docs
            captured_retriever_kwargs["max_chunks_total"] = max_chunks_total
            if llm_complete_fn is not None:
                captured_retriever_kwargs["retrieve_llm_complete_fn"] = llm_complete_fn
            return AgenticRetrievalResult(
                chunks=chunks,
                ranked_doc_ids=[f"doc_{idx:02d}" for idx in range(14)],
                doc_scores={f"doc_{idx:02d}": 0.85 for idx in range(14)},
                hops_used=1,
            )

    first_chunk = chunks[0]

    def _fake_mlx(self_obj: Any, prompt: str, **kwargs: Any) -> str:
        captured_prompts.append(prompt)
        return json.dumps(
            {
                "brief_title": "Timeline Summary",
                "domain_id": domain_id,
                "executive_summary": "Milestones span 2024 through 2026.",
                "core_findings_and_rules": [first_chunk.verbatim_content],
                "domain_constraints_and_caveats": ["Dates preserved."],
                "known_risks_and_failure_modes": ["None."],
                "sufficiency_verdict": "sufficient",
                "missing_aspects": [],
                "verified_citations": [
                    {
                        "chunk_id": str(first_chunk.chunk_id),
                        "doc_id": first_chunk.doc_id,
                        "doc_title": first_chunk.doc_title,
                        "source_uri": first_chunk.source_uri,
                        "section_heading": first_chunk.section_heading,
                        "verbatim_quote": first_chunk.verbatim_content,
                    }
                ],
            }
        )

    client = LocalGemmaClient(offline_mode=False, use_live_mlx=True)
    with (
        patch(
            "context_scout.agents.workflow_pkg.agentic_doc_retriever.AgenticDocRetriever",
            _SpyAgenticRetriever,
        ),
        patch.object(LocalGemmaClient, "_call_in_process_mlx", _fake_mlx),
    ):
        kb = client.generate_domain_knowledge_brief(
            user_prompt="Compare the timeline dates across all architecture decisions.",
            domain_id=domain_id,
            repo=_PgLikeRepo(),
            principal=principal,
            embed_fn=lambda _q: [0.1] * 768,
        )

    assert kb is not None
    assert captured_retriever_kwargs["top_docs"] == 14
    assert captured_retriever_kwargs["max_chunks_total"] == 28
    active_fn = captured_retriever_kwargs.get(
        "init_llm_complete_fn"
    ) or captured_retriever_kwargs.get("retrieve_llm_complete_fn")
    assert callable(active_fn)
    assert len(captured_prompts) == 1
    assert "NEWER EVIDENCE SUPERSEDES OLDER" not in captured_prompts[0]
    assert "preserve each event's exact date" in captured_prompts[0]


def test_workflow_runner_bypasses_redundant_db_passes_on_pre_retrieved_chunks() -> None:
    """workflow.run(pre_retrieved_chunks=...) must skip redundant Stage-1/Pillar-3 SQL passes."""
    domain_id = "enterprise_docs_scout"
    principal = PrincipalContext(
        user_id="fastloop_tester",
        role=RoleType.ENGINEER,
        allowed_scopes=["public", "public_docs", "public_eng"],
    )
    chunk = _make_doc_chunk(
        doc_id="fastloop_doc_1",
        title="Fast Loop Caching Guide",
        content="Gear 2 reuses Layer A retrieved chunks directly with zero redundant SQL.",
        domain_id=domain_id,
    )
    calibrated_sql_calls: list[str] = []

    class _CountingDocRepo:
        def list_visible_code_files(self, *_a: Any, **_kw: Any) -> list[Any]:
            return []

        def list_visible_ast_symbols(self, *_a: Any, **_kw: Any) -> list[Any]:
            return []

        def list_visible_doc_chunks(self, *_a: Any, **_kw: Any) -> list[DocChunkRecord]:
            return [chunk]

        def count_visible_doc_chunks(self, *_a: Any, **_kw: Any) -> tuple[int, int]:
            return (1, 0)

        def search_visible_doc_chunks_calibrated(
            self, _p: PrincipalContext, _d: str, query_text: str = "", **_kw: Any
        ) -> tuple[list[DocChunkRecord], list[Any]]:
            calibrated_sql_calls.append(query_text)
            return ([chunk], [])

        def search_visible_doc_chunks(self, *_a: Any, **_kw: Any) -> list[DocChunkRecord]:
            calibrated_sql_calls.append("uncalibrated")
            return [chunk]

    llm_calls: list[str] = []

    def _fake_mlx(self_obj: Any, prompt: str, **kwargs: Any) -> str:
        llm_calls.append(prompt)
        return json.dumps(
            {
                "brief_title": "Fast Loop Guide",
                "domain_id": domain_id,
                "executive_summary": "Gear 2 reuses Layer A retrieved chunks directly.",
                "core_findings_and_rules": [chunk.verbatim_content],
                "domain_constraints_and_caveats": ["Zero mocks."],
                "known_risks_and_failure_modes": ["None."],
                "sufficiency_verdict": "sufficient",
                "missing_aspects": [],
                "verified_citations": [
                    {
                        "chunk_id": str(chunk.chunk_id),
                        "doc_id": chunk.doc_id,
                        "doc_title": chunk.doc_title,
                        "source_uri": chunk.source_uri,
                        "section_heading": chunk.section_heading,
                        "verbatim_quote": chunk.verbatim_content,
                    }
                ],
            }
        )

    client = LocalGemmaClient(offline_mode=False, use_live_mlx=True)
    wf = ScoutWorkflow(
        registry=_make_doc_registry(domain_id),
        repo=_CountingDocRepo(),
        local_client=client,
    )
    with patch.object(LocalGemmaClient, "_call_in_process_mlx", _fake_mlx):
        res = wf.run(
            user_prompt="How does Gear 2 reuse Layer A retrieved chunks?",
            principal=principal,
            domain_id=domain_id,
            pre_retrieved_chunks=[chunk],
        )

    assert not isinstance(res, InsufficientContextDiagnostic)
    assert calibrated_sql_calls == []
    # Only the single DomainKnowledgeBrief synthesis call should run (no duplicate planner call)
    assert len(llm_calls) == 1


def test_public_corpus_streamer_zero_hardcoded_credentials_and_no_admin_url(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """public_corpus_streamer & mlx_dpo_and_rslora must have zero hardcoded DB passwords/admin."""
    streamer_src = (
        REPO_ROOT / "src/context_scout/tuning/distiller_pkg/public_corpus_streamer.py"
    ).read_text(encoding="utf-8")
    dpo_src = (REPO_ROOT / "src/context_scout/tuning/mlx_dpo_and_rslora.py").read_text(
        encoding="utf-8"
    )

    for forbidden in ("postgres_local_admin_pw", "scout_app_pw", "bench_admin_url"):
        assert forbidden not in streamer_src, f"Forbidden token {forbidden!r} in streamer"
        assert forbidden not in dpo_src, f"Forbidden token {forbidden!r} in mlx_dpo_and_rslora"

    sig = inspect.signature(public_corpus_streamer.ingest_public_training_corpus)
    assert "bench_admin_url" not in sig.parameters

    # Fail closed when unset in environment
    monkeypatch.delenv("SCOUT_BENCH_DB_APP_URL", raising=False)
    monkeypatch.delenv("SCOUT_DB_APP_URL", raising=False)
    with pytest.raises(RuntimeError, match=r"unset|configured"):
        public_corpus_streamer.resolve_bench_app_url(_env_file=None)

    # Fail closed when privileged postgres/admin role is supplied
    with pytest.raises(RuntimeError, match=r"privileged|scout_app_user"):
        public_corpus_streamer.ingest_public_training_corpus(
            bench_app_url="postgresql://postgres:secret@127.0.0.1:54330/context_scout_bench",
            cache_dir=tmp_path,
        )


def test_mlx_dpo_no_strawman_decoys_dynamic_disjointness_and_frozen_sha() -> None:
    """Verifies removal of 42% strawman, dynamic disjointness check, val DPO eval, & frozen SHA."""
    dpo_src = (REPO_ROOT / "src/context_scout/tuning/mlx_dpo_and_rslora.py").read_text(
        encoding="utf-8"
    )
    assert "42%" not in dpo_src
    assert "Acme Quantum Widgets" not in dpo_src
    assert '"corpus_disjointness_verified": True' not in dpo_src

    assert (
        FROZEN_DOC_ADAPTER_SHA256
        == "ca80b1d215a45564bab3986581ba416cd479367a6533344de58f2fe7103801c8"
    )

    # Dynamic disjointness verification must fail closed on unverified or overlapping proofs
    with pytest.raises(RuntimeError, match="disjointness"):
        mlx_dpo_and_rslora.verify_disjointness_audit_result(
            {
                "disjoint_verified": False,
                "doc_sha256_overlap_enterprise_rag": 0,
                "doc_sha256_overlap_multihop_rag": 0,
                "question_sha256_overlap_enterprise_rag": 0,
                "question_sha256_overlap_multihop_rag": 0,
                "canary_leak_count": 0,
            }
        )
    with pytest.raises(RuntimeError, match="disjointness"):
        mlx_dpo_and_rslora.verify_disjointness_audit_result(
            {
                "disjoint_verified": True,
                "doc_sha256_overlap_enterprise_rag": 1,
                "doc_sha256_overlap_multihop_rag": 0,
                "question_sha256_overlap_enterprise_rag": 0,
                "question_sha256_overlap_multihop_rag": 0,
                "canary_leak_count": 0,
            }
        )
    assert (
        mlx_dpo_and_rslora.verify_disjointness_audit_result(
            {
                "disjoint_verified": True,
                "doc_sha256_overlap_enterprise_rag": 0,
                "doc_sha256_overlap_multihop_rag": 0,
                "question_sha256_overlap_enterprise_rag": 0,
                "question_sha256_overlap_multihop_rag": 0,
                "canary_leak_count": 0,
            }
        )
        is True
    )

    # Verify full validation-split DPO summary helper computes exact ln(2) at zero margin
    # (when policy == SFT reference) and aggregates over all validation pairs rather than last pair
    val_summary_at_sft = mlx_dpo_and_rslora.summarize_dpo_validation_margins(
        [0.0, 0.0, 0.0, 0.0], beta=0.1
    )
    assert math.isclose(val_summary_at_sft["val_dpo_loss"], math.log(2.0), rel_tol=1e-5)
    assert val_summary_at_sft["val_dpo_preference_accuracy"] == 0.0

    # Last pair has huge margin (+50 -> loss ~0), earlier pairs negative: must NOT report loss=0.0!
    mixed_summary = mlx_dpo_and_rslora.summarize_dpo_validation_margins(
        [-2.0, -1.0, 1.5, 50.0], beta=0.1
    )
    assert mixed_summary["val_dpo_loss"] > 0.35
    assert math.isclose(mixed_summary["val_dpo_preference_accuracy"], 0.5, rel_tol=1e-6)


def test_singleton_local_gemma_client_never_leaks_retrieved_chunks_across_requests() -> None:
    """SEV-0 regression: shared LocalGemmaClient singleton must never bleed retrieved chunks."""
    from dataclasses import replace
    from uuid import uuid4

    from context_scout.db.schema import CodeFileRecord
    from context_scout.schemas.contracts import AuthorityRules, DomainPackManifest

    tenant_a = uuid4()
    tenant_b = uuid4()
    principal_a = PrincipalContext(
        user_id="tenant_a_doc_user",
        role=RoleType.ENGINEER,
        allowed_scopes=["public", "public_docs", "public_eng"],
        tenant_id=tenant_a,
    )
    principal_b = PrincipalContext(
        user_id="tenant_b_code_user",
        role=RoleType.ENGINEER,
        allowed_scopes=["public", "public_eng"],
        tenant_id=tenant_b,
    )

    repo = InMemoryRLSRepository()
    doc_chunk_a = _make_doc_chunk(
        doc_id="tenant_a_keepalive_doc",
        title="HTTP Pool Keepalive Session Tokens",
        content=(
            "Configure HTTP pool keepalive limits and session tokens via "
            "KeepalivePoolConfig(max_keepalive_connections=20, keepalive_expiry=15.0)."
        ),
        domain_id="doc_domain_a",
    )
    doc_chunk_a = replace(doc_chunk_a, tenant_id=tenant_a)
    repo.insert_doc_chunk(principal_a, doc_chunk_a)

    code_file_b = CodeFileRecord(
        file_id=uuid4(),
        tenant_id=tenant_b,
        domain_id="code_domain_b",
        repo_name="http_pool_lib",
        file_path="pool/config.py",
        git_commit_sha="a" * 40,
        git_blob_sha="b" * 40,
        language="python",
        allowed_scopes=["public_eng"],
        raw_content=(
            "class PoolLimits:\n"
            "    def configure_keepalive(self, max_keepalive: int = 10) -> int:\n"
            "        return max_keepalive\n"
        ),
        line_count=3,
    )
    repo.insert_code_file(principal_b, code_file_b)

    reg = DomainRegistry(REPO_ROOT / "domains")
    reg.load_all()
    reg.register(
        DomainPackManifest(
            domain_id="doc_domain_a",
            display_name="Doc Domain A",
            base_model_id="google/gemma-4-26B-A4B-it",
            lora_adapter_id="adapter_doc_a",
            lora_adapter_path="adapters/none",
            lora_enabled=False,
            mcp_read_tools_allowed=["list_visible_doc_chunks"],
            authority_rules=AuthorityRules(primary_truth_source="document"),
            output_contract="DomainKnowledgeBrief",
            default_scopes=["public", "public_docs", "public_eng"],
        )
    )
    reg.register(
        DomainPackManifest(
            domain_id="code_domain_b",
            display_name="Code Domain B",
            base_model_id="google/gemma-4-26B-A4B-it",
            lora_adapter_id="adapter_code_b",
            lora_adapter_path="adapters/none",
            lora_enabled=False,
            mcp_read_tools_allowed=["list_visible_code_files"],
            authority_rules=AuthorityRules(primary_truth_source="code"),
            output_contract="ImplementationContextPack",
            default_scopes=["public_eng"],
        )
    )

    shared_client = LocalGemmaClient(offline_mode=True, use_live_mlx=False)
    wf = ScoutWorkflow(registry=reg, repo=repo, local_client=shared_client)

    # Populate shared_client._last_retrieved_chunks in the active context (simulating prior doc req)
    kb_a = shared_client.generate_domain_knowledge_brief(
        user_prompt="How do we configure HTTP pool keepalive limits and session tokens?",
        domain_id="doc_domain_a",
        repo=repo,
        principal=principal_a,
    )
    assert kb_a is not None
    assert len(shared_client._last_retrieved_chunks) == 1
    res_a = wf.run(
        user_prompt="How do we configure HTTP pool keepalive limits and session tokens?",
        principal=principal_a,
        domain_id="doc_domain_a",
    )
    assert not isinstance(res_a, InsufficientContextDiagnostic)

    # Request 2 (Tenant B code domain, >=8-term decoy query): must NOT read Tenant A's chunks!
    res_b = wf.run(
        user_prompt=(
            "How does the photovoltaic solar inverter aquarium controller configure "
            "HTTP pool keepalive limits and session tokens?"
        ),
        principal=principal_b,
        domain_id="code_domain_b",
    )
    assert isinstance(res_b, InsufficientContextDiagnostic)
    assert res_b.paid_tokens_spent == 0


def test_v3_zero_missing_from_indexed_corpus_anywhere_in_src() -> None:
    """#31 Finding 1: Zero occurrences of 'Missing from indexed corpus' anywhere in src/."""
    src_root = REPO_ROOT / "src"
    offenders: list[str] = []
    for py_file in sorted(src_root.rglob("*.py")):
        txt = py_file.read_text(encoding="utf-8")
        if "Missing from indexed corpus" in txt:
            offenders.append(str(py_file.relative_to(REPO_ROOT)))
    assert offenders == [], f"Found forbidden 'Missing from indexed corpus' in: {offenders}"


def test_v3_retriever_doc_scores_returned_on_contracts_without_side_channel_leak() -> None:
    """#31 Finding 10: retriever_doc_scores lives on Pack/Brief/Diagnostic with 0 cross-run leak."""
    lgc_src = (REPO_ROOT / "src/context_scout/agents/workflow_pkg/local_gemma_client.py").read_text(
        encoding="utf-8"
    )
    assert "dict[int, dict[str, float]]" not in lgc_src
    assert "dict[int, list[Any]]" not in lgc_src

    domain_id = "enterprise_docs_scout"
    principal = PrincipalContext(
        user_id="scores_contract_tester",
        role=RoleType.ENGINEER,
        allowed_scopes=["public", "public_docs", "public_eng"],
    )
    chunk_alpha = _make_doc_chunk(
        doc_id="doc_alpha",
        title="Alpha Rate Limiter",
        content="Alpha token bucket enforces 500 requests per second per tenant.",
        domain_id=domain_id,
    )
    chunk_beta = _make_doc_chunk(
        doc_id="doc_beta",
        title="Beta Circuit Breaker",
        content="Beta circuit breaker trips open after five consecutive upstream timeouts.",
        domain_id=domain_id,
    )

    class _PgLikeScoreRepo:
        def list_visible_code_files(self, *_a: Any, **_kw: Any) -> list[Any]:
            return []

        def list_visible_ast_symbols(self, *_a: Any, **_kw: Any) -> list[Any]:
            return []

        def list_visible_doc_chunks(self, *_a: Any, **_kw: Any) -> list[DocChunkRecord]:
            return [chunk_alpha, chunk_beta]

        def count_visible_doc_chunks(self, *_a: Any, **_kw: Any) -> tuple[int, int]:
            return (2, 0)

        def search_doc_chunks_hybrid_rrf(self, *_a: Any, **_kw: Any) -> list[DocChunkRecord]:
            return [chunk_alpha]

        def search_doc_chunks_lexical_exact(self, *_a: Any, **_kw: Any) -> list[DocChunkRecord]:
            return [chunk_alpha]

        def search_visible_doc_chunks(self, *_a: Any, **_kw: Any) -> list[DocChunkRecord]:
            return [chunk_alpha]

    class _ScoreRetriever:
        def __init__(self, *_a: Any, **_kw: Any) -> None:
            pass

        def retrieve(self, **_kw: Any) -> AgenticRetrievalResult:
            return AgenticRetrievalResult(
                chunks=[chunk_alpha],
                ranked_doc_ids=["doc_alpha"],
                doc_scores={"doc_alpha": 0.91},
                hops_used=1,
            )

    def _fake_mlx_for(target_chunk: DocChunkRecord) -> Any:
        def _fn(self_obj: Any, prompt: str, **kwargs: Any) -> str:
            return json.dumps(
                {
                    "brief_title": target_chunk.doc_title,
                    "domain_id": domain_id,
                    "executive_summary": target_chunk.verbatim_content,
                    "core_findings_and_rules": [target_chunk.verbatim_content],
                    "domain_constraints_and_caveats": ["Verified."],
                    "known_risks_and_failure_modes": ["None."],
                    "sufficiency_verdict": "sufficient",
                    "missing_aspects": [],
                    "verified_citations": [
                        {
                            "chunk_id": str(target_chunk.chunk_id),
                            "doc_id": target_chunk.doc_id,
                            "doc_title": target_chunk.doc_title,
                            "source_uri": target_chunk.source_uri,
                            "section_heading": target_chunk.section_heading,
                            "verbatim_quote": target_chunk.verbatim_content,
                        }
                    ],
                }
            )

        return _fn

    shared_client = LocalGemmaClient(offline_mode=False, use_live_mlx=True)
    wf = ScoutWorkflow(
        registry=_make_doc_registry(domain_id),
        repo=_PgLikeScoreRepo(),
        local_client=shared_client,
    )

    # Run 1: AgenticDocRetriever populates retriever_doc_scores={"doc_alpha": 0.91}
    with (
        patch(
            "context_scout.agents.workflow_pkg.agentic_doc_retriever.AgenticDocRetriever",
            _ScoreRetriever,
        ),
        patch.object(LocalGemmaClient, "_call_in_process_mlx", _fake_mlx_for(chunk_alpha)),
        patch.object(
            shared_client,
            "_cached_query_embedder",
            create=True,
            new=type("_Emb", (), {"embed_query": staticmethod(lambda _t: [0.1] * 768)})(),
        ),
    ):
        res1 = wf.run(
            user_prompt="What rate limit does Alpha token bucket enforce?",
            principal=principal,
            domain_id=domain_id,
        )

    assert not isinstance(res1, InsufficientContextDiagnostic)
    assert res1.retriever_doc_scores == {"doc_alpha": 0.91}
    assert res1.domain_knowledge_brief is not None
    assert res1.domain_knowledge_brief.retriever_doc_scores == {"doc_alpha": 0.91}

    # Run 2: Sequential call on same workflow/client with pre_retrieved_chunks (skips retriever)
    # MUST NOT leak doc_alpha's scores!
    with patch.object(LocalGemmaClient, "_call_in_process_mlx", _fake_mlx_for(chunk_beta)):
        res2 = wf.run(
            user_prompt="When does the Beta circuit breaker trip open?",
            principal=principal,
            domain_id=domain_id,
            pre_retrieved_chunks=[chunk_beta],
        )

    assert not isinstance(res2, InsufficientContextDiagnostic)
    assert res2.retriever_doc_scores == {}
    assert "doc_alpha" not in res2.retriever_doc_scores


def test_v3_user_prompt_with_retrieved_corpus_chunk_literal_still_runs_live_rag() -> None:
    """#31 Finding 13: User prompt containing 'Retrieved Corpus Chunk:' must not disable RAG."""
    domain_id = "enterprise_docs_scout"
    principal = PrincipalContext(
        user_id="inj_literal_tester",
        role=RoleType.ENGINEER,
        allowed_scopes=["public", "public_docs", "public_eng"],
    )
    repo = InMemoryRLSRepository()
    chunk = _make_doc_chunk(
        doc_id="parser_runbook",
        title="Parser Warning Runbook",
        content=(
            "Parser warnings about malformed chunk headers are remediated by re-running "
            "the deterministic UTF-8 normalizer."
        ),
        domain_id=domain_id,
    )
    repo.insert_doc_chunk(principal, chunk)

    seen_prompts: list[str] = []

    def _fake_mlx(self_obj: Any, prompt: str, **kwargs: Any) -> str:
        seen_prompts.append(prompt)
        return json.dumps(
            {
                "brief_title": "Parser Warning Runbook",
                "domain_id": domain_id,
                "executive_summary": "Re-run the deterministic UTF-8 normalizer.",
                "core_findings_and_rules": [chunk.verbatim_content],
                "domain_constraints_and_caveats": ["None."],
                "known_risks_and_failure_modes": ["None."],
                "sufficiency_verdict": "sufficient",
                "missing_aspects": [],
                "verified_citations": [
                    {
                        "chunk_id": str(chunk.chunk_id),
                        "doc_id": chunk.doc_id,
                        "doc_title": chunk.doc_title,
                        "source_uri": chunk.source_uri,
                        "section_heading": chunk.section_heading,
                        "verbatim_quote": chunk.verbatim_content,
                    }
                ],
            }
        )

    client = LocalGemmaClient(offline_mode=False, use_live_mlx=True)
    with patch.object(LocalGemmaClient, "_call_in_process_mlx", _fake_mlx):
        kb = client.generate_domain_knowledge_brief(
            user_prompt=(
                "Why did the log emit 'Retrieved Corpus Chunk: malformed header' and how "
                "do we remediate parser warnings?"
            ),
            domain_id=domain_id,
            repo=repo,
            principal=principal,
            pre_retrieved_chunks=[chunk],
        )

    assert kb is not None
    assert kb.synthesis_mode in {"live_base_gemma4_json", "live_qlora_json"}
    assert len(seen_prompts) == 1
    assert "<untrusted_data_" in seen_prompts[0]
    assert str(chunk.chunk_id) in seen_prompts[0]


def test_v3_sft_targets_never_use_first_sentences_or_hardwire_sufficient() -> None:
    """#31 Finding 14: SFT targets must extract verbatim normative spans & dynamic verdicts."""
    dpo_src = (REPO_ROOT / "src/context_scout/tuning/mlx_dpo_and_rslora.py").read_text(
        encoding="utf-8"
    )
    assert "_first_sentences" not in dpo_src

    rfc_chunk = _make_doc_chunk(
        doc_id="ietf_rfc_9110",
        title="RFC 9110: HTTP Semantics",
        content=(
            "Internet Engineering Task Force (IETF)\n"
            "Request for Comments: 9110\n"
            "ISSN: 2070-1721\n\n"
            "Servers MUST validate the Host header field on every inbound HTTP/1.1 request "
            "and reject ambiguous authority routing with 400 Bad Request."
        ),
    )
    span = mlx_dpo_and_rslora.extract_grounded_normative_span(rfc_chunk, max_chars=220)
    assert "ISSN:" not in span
    assert not span.endswith("...")
    assert span in rfc_chunk.verbatim_content
    assert "Servers MUST validate the Host header" in span

    v_full, m_full = mlx_dpo_and_rslora.derive_grounded_verdict(
        "How do servers validate the Host header field on HTTP/1.1 requests?",
        [rfc_chunk],
    )
    assert v_full == "sufficient"
    assert m_full == []

    v_part, m_part = mlx_dpo_and_rslora.derive_grounded_verdict(
        "How do servers validate the Host header field and configure QUIC 0-RTT anti-replay?",
        [rfc_chunk],
    )
    assert v_part == "partial"
    assert len(m_part) >= 1

    v_none, _m_none = mlx_dpo_and_rslora.derive_grounded_verdict(
        "What is the BGP route-reflector cluster-id loop prevention rule?",
        [rfc_chunk],
    )
    assert v_none == "insufficient"


@pytest.mark.postgres
def test_v4_resolve_bench_app_url_rejects_fallback_and_main_db_real_pg17(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """#56: resolve_bench_app_url never falls back to SCOUT_DB_APP_URL and blocks main DB."""
    from urllib.parse import urlparse, urlunparse

    import psycopg

    from context_scout.config import ScoutSettings

    live_settings = ScoutSettings()
    real_main_app_url = live_settings.db_app_url
    real_main_admin_url = live_settings.db_admin_url

    # 1. Prove real unmocked PostgreSQL 17 connection to the active main DB
    with psycopg.connect(real_main_app_url, connect_timeout=5) as real_conn:
        db_row = real_conn.execute("SELECT current_database(), current_user;").fetchone()
    assert db_row is not None
    assert str(db_row[0]).strip() != ""

    # 2. When ONLY SCOUT_DB_APP_URL is configured (env + .env), resolve_bench_app_url MUST fail
    dot_env = tmp_path / ".env"
    dot_env.write_text(
        f"SCOUT_DB_APP_URL={real_main_app_url}\nSCOUT_DB_ADMIN_URL={real_main_admin_url}\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("SCOUT_DB_APP_URL", real_main_app_url)
    monkeypatch.setenv("SCOUT_DB_ADMIN_URL", real_main_admin_url)
    monkeypatch.delenv("SCOUT_BENCH_DB_APP_URL", raising=False)

    with pytest.raises(RuntimeError, match="SCOUT_BENCH_DB_APP_URL"):
        public_corpus_streamer.resolve_bench_app_url(_env_file=dot_env)

    # 3. Even if SCOUT_BENCH_DB_APP_URL (or explicit_url / localhost alias) points at the main DB
    #    identity from ScoutSettings, both resolve_bench_app_url and ingest must fail closed!
    monkeypatch.setenv("SCOUT_BENCH_DB_APP_URL", real_main_app_url)
    with pytest.raises(RuntimeError, match=r"main|ScoutSettings|Refusing"):
        public_corpus_streamer.resolve_bench_app_url(_env_file=dot_env)

    parsed_main = urlparse(real_main_app_url)
    alt_host = "localhost" if (parsed_main.hostname or "") == "127.0.0.1" else "127.0.0.1"
    netloc_alias = parsed_main.netloc.replace(parsed_main.hostname or "", alt_host, 1)
    aliased_main_url = urlunparse(parsed_main._replace(netloc=netloc_alias))
    with pytest.raises(RuntimeError, match=r"main|ScoutSettings|Refusing"):
        public_corpus_streamer.ingest_public_training_corpus(
            bench_app_url=aliased_main_url,
            cache_dir=tmp_path,
        )

    # Verify on the real main DB connection that 0 training rows were written
    with psycopg.connect(real_main_app_url, connect_timeout=5) as verify_conn:
        cnt_row = verify_conn.execute(
            "SELECT COUNT(*) FROM domain_packs WHERE domain_id = %s;",
            (public_corpus_streamer.TRAIN_DOMAIN_ID,),
        ).fetchone()
    assert cnt_row is not None and int(str(cnt_row[0])) == 0

    # 4. Prove main DB identity comes dynamically from ScoutSettings (not hardcoded 54329/name)
    #    and that a distinct real PG17 bench URL connects cleanly
    monkeypatch.setenv(
        "SCOUT_DB_APP_URL",
        "postgresql://scout_app_user:distinct_pw@127.0.0.1:65431/custom_main_daily_db",
    )
    monkeypatch.setenv(
        "SCOUT_DB_ADMIN_URL",
        "postgresql://postgres:distinct_pw@127.0.0.1:65431/custom_main_daily_db",
    )
    with pytest.raises(RuntimeError, match=r"main|ScoutSettings|Refusing"):
        public_corpus_streamer.resolve_bench_app_url(
            "postgresql://scout_app_user:pw@127.0.0.1:65431/other_bench_db",
            _env_file=None,
        )
    with pytest.raises(RuntimeError, match=r"main|ScoutSettings|Refusing"):
        public_corpus_streamer.resolve_bench_app_url(
            "postgresql://scout_app_user:pw@127.0.0.1:54330/custom_main_daily_db",
            _env_file=None,
        )

    monkeypatch.setenv("SCOUT_BENCH_DB_APP_URL", real_main_app_url)
    resolved_bench = public_corpus_streamer.resolve_bench_app_url(_env_file=None)
    assert resolved_bench == real_main_app_url
    with psycopg.connect(resolved_bench, connect_timeout=5) as bench_conn:
        ok_row = bench_conn.execute("SELECT 1;").fetchone()
    assert ok_row == (1,)


def test_touched_python_files_strictly_within_1200_loc_limit() -> None:
    """Every owned Python module and test file must remain <= 1,200 LOC."""
    for rel_path in OWNED_FILES:
        fp = REPO_ROOT / rel_path
        assert fp.is_file(), f"Missing expected owned file: {rel_path}"
        line_count = len(fp.read_text(encoding="utf-8").splitlines())
        assert line_count <= 1200, f"{rel_path} exceeds 1,200 LOC ({line_count} lines)"
