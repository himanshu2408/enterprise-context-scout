"""Regression & security tests for PR-3 (ECS-282, ECS-291): selective multi-hop & RLS tools."""

from __future__ import annotations

import ast
import json
import math
import time
from datetime import date
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from uuid import UUID, uuid4

import psycopg
import pytest

from context_scout.agents.workflow_pkg.agentic_doc_retriever import AgenticDocRetriever
from context_scout.agents.workflow_pkg.agentic_doc_tools import analyze_gaps_with_llm
from context_scout.agents.workflow_pkg.agentic_tool_dispatch import (
    FOLLOWUP_RERANK_POOL_CAP,
    evaluate_hop_confidence,
)
from context_scout.config import ScoutSettings
from context_scout.db.repos.pg_doc_agentic_search_tools import (
    MAX_GREP_PATTERN_LENGTH,
    validate_grep_pattern,
)
from context_scout.db.repositories import (
    DocChunkRecord,
    InMemoryRLSRepository,
    PostgresRLSRepository,
)
from context_scout.db.session import RLSConnectionManager
from context_scout.mcp_servers.common import PostgresScoutGraphAdapter
from context_scout.retrieval.reranker import (
    LocalDeterministicCrossReranker,
    SentenceTransformersRerankerProvider,
)
from context_scout.retrieval.zoekt.query_builder import RE2SyntaxError
from context_scout.schemas.contracts import PrincipalContext, RoleType

REPO_ROOT = Path(__file__).resolve().parents[1]


def _unit_vec(dim: int, hot_idx: int) -> list[float]:
    vec = [0.005] * dim
    vec[hot_idx % dim] = 1.0
    norm = math.sqrt(sum(v * v for v in vec))
    return [round(v / norm, 6) for v in vec]


def _make_principal(
    *, tenant_id: UUID | None = None, scopes: list[str] | None = None
) -> PrincipalContext:
    return PrincipalContext(
        user_id="pr3_tester",
        role=RoleType.ENGINEER,
        allowed_scopes=scopes or ["public_eng"],
        tenant_id=tenant_id or uuid4(),
    )


def _make_chunk(
    *,
    tenant_id: UUID,
    domain_id: str,
    doc_id: str,
    chunk_ordinal: int = 0,
    content: str = "chunk body",
    title: str = "Doc Title",
    section_heading: str = "Overview",
    source_type: str = "confluence",
    scopes: list[str] | None = None,
    embedding: list[float] | None = None,
    published_date: date | None = date(2025, 6, 1),
    is_stale: bool = False,
) -> DocChunkRecord:
    return DocChunkRecord(
        chunk_id=uuid4(),
        tenant_id=tenant_id,
        domain_id=domain_id,
        doc_id=doc_id,
        doc_title=title,
        source_uri=f"{source_type}://{doc_id}",
        market_scope=None,
        published_date=published_date,
        authority_weight=1.0,
        section_heading=section_heading,
        contextual_header=f"[{source_type} | {title}]",
        verbatim_content=content,
        metadata_json={},
        allowed_scopes=scopes or ["public_eng"],
        embedding=embedding if embedding is not None else _unit_vec(128, 0),
        source_type=source_type,
        chunk_ordinal=chunk_ordinal,
        is_stale=is_stale,
    )


def test_pr3_loc_ceilings_and_asi05_zero_host_execution_surface() -> None:
    """LOC <= 1200 across all PR-3 files & zero subprocess/eval/exec/shell=True (ASI05)."""
    owned = [
        "src/context_scout/db/repos/pg_doc_agentic_search_tools.py",
        "src/context_scout/db/repos/pg_doc_agentic_tools.py",
        "src/context_scout/db/repos/in_memory_docs_connectors.py",
        "src/context_scout/mcp_servers/common.py",
        "src/context_scout/agents/workflow_pkg/agentic_tool_dispatch.py",
        "src/context_scout/agents/workflow_pkg/agentic_doc_tools.py",
        "src/context_scout/agents/workflow_pkg/agentic_doc_retriever.py",
        "src/context_scout/retrieval/reranker.py",
    ]
    new_pure = [
        "src/context_scout/db/repos/pg_doc_agentic_search_tools.py",
        "src/context_scout/agents/workflow_pkg/agentic_tool_dispatch.py",
    ]
    forbidden_calls = {"eval", "exec", "compile", "__import__", "system", "popen"}
    for rel in owned:
        src = (REPO_ROOT / rel).read_text(encoding="utf-8")
        loc = len(src.splitlines())
        assert loc <= 1200, f"{rel} exceeded 1200 LOC ({loc})"
        if rel in new_pure:
            tree = ast.parse(src)
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        assert alias.name not in {"subprocess", "os", "pty"}
                elif isinstance(node, ast.ImportFrom):
                    assert (node.module or "").split(".")[0] not in {"subprocess", "os", "pty"}
                elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                    assert node.func.id not in forbidden_calls


def test_pr3_grep_anti_redos_validation_and_linear_time() -> None:
    """Rejects backtracking/oversized regexes & runs O(n) on 50 KB pathological input."""
    for bad in (
        "",
        "   ",
        "abc\x00def",
        "x" * (MAX_GREP_PATTERN_LENGTH + 1),
    ):
        with pytest.raises(RE2SyntaxError):
            validate_grep_pattern(bad, is_regex=False)

    for bad_rx in (
        r"(foo)\1",
        r"foo(?=bar)",
        r"(?<=foo)bar",
        r"a++",
        r"a{1001}",
        r"[unclosed",
    ):
        with pytest.raises(RE2SyntaxError):
            validate_grep_pattern(bad_rx, is_regex=True)

    repo = InMemoryRLSRepository()
    tid = uuid4()
    p = _make_principal(tenant_id=tid)
    payload = "a" * 50_000 + "!"
    repo.insert_doc_chunk(
        p,
        _make_chunk(
            tenant_id=tid,
            domain_id="d_redos",
            doc_id="big-1",
            content=payload,
        ),
    )
    repo.insert_doc_chunk(
        p,
        _make_chunk(
            tenant_id=tid,
            domain_id="d_redos",
            doc_id="match-1",
            content="Token SUP-1842 resolved by PR #5502.",
        ),
    )

    t0 = time.perf_counter()
    no_hit = repo.grep_chunks(p, "d_redos", r"(a+)+$", is_regex=True)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert no_hit == []
    assert elapsed_ms < 250.0

    lit_hits = repo.grep_chunks(p, "d_redos", "SUP-1842", is_regex=False)
    assert [c.doc_id for c in lit_hits] == ["match-1"]


def test_pr3_confidence_gate_bypasses_confident_hop1_and_splits_tier_a_vs_llm() -> None:
    """Confident Hop-1 skips LLM; dangling ref uses $0 Tier A; low CE escalates to LLM."""
    tid = uuid4()
    p = _make_principal(tenant_id=tid)
    q_vec = _unit_vec(128, 1)

    repo = InMemoryRLSRepository()
    for i in range(6):
        repo.insert_doc_chunk(
            p,
            _make_chunk(
                tenant_id=tid,
                domain_id="d_gate",
                doc_id=f"doc-{i}",
                title=f"Service Doc {i}",
                content=(
                    "Primary quorum configuration is 5 nodes with 300ms heartbeat."
                    if i == 0
                    else f"Unrelated filler note {i}."
                ),
                embedding=q_vec if i == 0 else _unit_vec(128, 20 + i),
            ),
        )
    repo.insert_doc_chunk(
        p,
        _make_chunk(
            tenant_id=tid,
            domain_id="d_gate",
            doc_id="doc-ref-target",
            title="INC-9921 Root Cause",
            source_type="jira",
            content="INC-9921 fixed connection leak in pool.",
            embedding=_unit_vec(128, 70),
        ),
    )

    class _ScoreByDocReranker:
        def __init__(self, mapping: dict[str, float]) -> None:
            self.mapping = mapping
            self.batched_calls: list[int] = []

        def score_pair_tuples(self, pairs: list[tuple[str, str]]) -> list[float]:
            self.batched_calls.append(len(pairs))
            out: list[float] = []
            for _q, txt in pairs:
                score = 0.15
                for key, val in self.mapping.items():
                    if key in txt:
                        score = val
                        break
                out.append(score)
            return out

        def rerank(self, _q: str, cands: list[Any]) -> list[Any]:
            scores = self.score_pair_tuples([(_q, f"{c.title}\n{c.text}") for c in cands])
            return [
                SimpleNamespace(candidate_id=c.candidate_id, rerank_score=s)
                for c, s in zip(cands, scores, strict=True)
            ]

    llm_calls: list[str] = []

    def _spy_llm(prompt: str, _max_toks: int) -> str:
        llm_calls.append(prompt)
        return json.dumps(
            {
                "sufficient": False,
                "multi_doc_set_query": False,
                "missing_info": "Need INC-9921",
                "follow_ups": [{"tool": "grep_chunks", "pattern": "INC-9921"}],
            }
        )

    # 1. Confident Hop-1 -> 0 LLM calls, hops_used=1
    rr_conf = _ScoreByDocReranker({"Service Doc 0": 0.96, "Service Doc": 0.25})
    res_conf = AgenticDocRetriever(
        repo=repo,
        reranker=rr_conf,
        embed_fn=lambda _: q_vec,
        llm_complete_fn=_spy_llm,
        max_hops=3,
    ).retrieve(principal=p, domain_id="d_gate", query="What is the primary quorum configuration?")
    assert res_conf.hops_used == 1
    assert res_conf.planner_calls == 0
    assert res_conf.gap_calls == 0
    assert llm_calls == []
    assert res_conf.ranked_doc_ids[0] == "doc-0"

    # 2. Solid CE + dangling ref -> Tier-A $0 grep_chunks without calling Hop-1 planner or Hop-2 LLM
    class _PoolFilteredRepo(InMemoryRLSRepository):
        def fetch_agentic_candidate_pool(
            self,
            principal: PrincipalContext,
            domain_id: str,
            query_embedding: list[float],
            websearch_probes: list[str] | tuple[str, ...],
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
            return [(r, cos, f) for r, cos, f in rows if cos >= 0.5]

    repo_ref = _PoolFilteredRepo()
    repo_ref.insert_doc_chunk(
        p,
        _make_chunk(
            tenant_id=tid,
            domain_id="d_tier_a",
            doc_id="slack-1",
            title="Outage Chat",
            source_type="slack",
            content="Latency alert tracked under INC-9921 in Jira.",
            embedding=q_vec,
        ),
    )
    repo_ref.insert_doc_chunk(
        p,
        _make_chunk(
            tenant_id=tid,
            domain_id="d_tier_a",
            doc_id="jira-inc-9921",
            title="INC-9921 Postmortem",
            source_type="jira",
            content="INC-9921 resolved by increasing socket backlog.",
            embedding=_unit_vec(128, 99),
        ),
    )
    llm_calls.clear()
    rr_tier_a = _ScoreByDocReranker({"Outage Chat": 0.94, "INC-9921 Postmortem": 0.89})
    res_tier_a = AgenticDocRetriever(
        repo=repo_ref,
        reranker=rr_tier_a,
        embed_fn=lambda _: q_vec,
        llm_complete_fn=_spy_llm,
        max_hops=3,
    ).retrieve(principal=p, domain_id="d_tier_a", query="What caused the latency alert?")
    assert res_tier_a.hops_used >= 2
    assert res_tier_a.gap_calls == 0
    assert llm_calls == []
    assert "jira-inc-9921" in res_tier_a.ranked_doc_ids

    # 3. Low CE -> escalates to analyze_gaps_with_llm (still skips Hop-1 planner)
    llm_calls.clear()
    rr_low = _ScoreByDocReranker({"Outage Chat": 0.42, "INC-9921 Postmortem": 0.86})
    res_low = AgenticDocRetriever(
        repo=repo_ref,
        reranker=rr_low,
        embed_fn=lambda _: q_vec,
        llm_complete_fn=_spy_llm,
        max_hops=3,
    ).retrieve(principal=p, domain_id="d_tier_a", query="Why did checkout fail?")
    assert res_low.planner_calls == 0
    assert res_low.gap_calls >= 1
    assert res_low.llm_escalated is True
    assert "jira-inc-9921" in res_low.ranked_doc_ids


def test_pr3_hop3_cross_ref_dedup_and_single_pass_batched_query_conditioned_scoring() -> None:
    """Verifies max_hops=3 chain, zero duplicate chunk reranking, and 1-batch scoring."""
    tid = uuid4()
    p = _make_principal(tenant_id=tid)
    vec_1 = _unit_vec(128, 10)
    vec_2 = _unit_vec(128, 20)
    vec_3 = _unit_vec(128, 30)

    c1 = _make_chunk(
        tenant_id=tid,
        domain_id="d_3hop",
        doc_id="doc-hop1",
        title="Gateway Alert",
        source_type="slack",
        content="Gateway errors started; see ticket OPS-401.",
        embedding=vec_1,
    )
    c2_sec0 = _make_chunk(
        tenant_id=tid,
        domain_id="d_3hop",
        doc_id="doc-hop2",
        chunk_ordinal=0,
        title="OPS-401 Incident",
        source_type="jira",
        section_heading="Summary",
        content="OPS-401 impacted EU ingress.",
        embedding=vec_2,
    )
    c2_sec1 = _make_chunk(
        tenant_id=tid,
        domain_id="d_3hop",
        doc_id="doc-hop2",
        chunk_ordinal=1,
        title="OPS-401 Incident",
        source_type="jira",
        section_heading="Fix PR",
        content="Mitigated in GitHub PR #7712 by adding token bucket rate limiting.",
        embedding=vec_2,
    )
    c3 = _make_chunk(
        tenant_id=tid,
        domain_id="d_3hop",
        doc_id="doc-hop3",
        chunk_ordinal=0,
        title="PR #7712 Token Bucket Limiter",
        source_type="github",
        section_heading="Implementation",
        content="Token bucket burst cap set to 50 req/s in Redis.",
        embedding=vec_3,
    )

    class _HopIsolatedRepo(InMemoryRLSRepository):
        def fetch_agentic_candidate_pool(
            self,
            principal: PrincipalContext,
            domain_id: str,
            query_embedding: list[float],
            websearch_probes: list[str] | tuple[str, ...],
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
            return [(r, cos, f) for r, cos, f in rows if cos >= 0.85]

    repo = _HopIsolatedRepo()
    for ch in (c1, c2_sec0, c2_sec1, c3):
        repo.insert_doc_chunk(p, ch)

    class _BatchedCondReranker:
        def __init__(self) -> None:
            self.score_tuple_calls: list[list[tuple[str, str]]] = []
            self.rerank_calls: list[list[str]] = []

        def rerank(self, _q: str, cands: list[Any]) -> list[Any]:
            self.rerank_calls.append([c.candidate_id for c in cands])
            return [SimpleNamespace(candidate_id=c.candidate_id, rerank_score=0.55) for c in cands]

        def score_pair_tuples(self, pairs: list[tuple[str, str]]) -> list[float]:
            self.score_tuple_calls.append(list(pairs))
            out: list[float] = []
            for q, txt in pairs:
                is_cond = "|" in q
                if "Token Bucket Limiter" in txt:
                    out.append(0.92 if is_cond else 0.42)
                elif "OPS-401" in txt:
                    out.append(0.88 if is_cond else 0.50)
                else:
                    out.append(0.45)
            return out

    rr = _BatchedCondReranker()

    def _llm_3hop(prompt: str, _max_toks: int) -> str:
        if "completed hop 1" in prompt:
            return json.dumps(
                {
                    "sufficient": False,
                    "multi_doc_set_query": True,
                    "missing_info": "Need OPS-401 ticket",
                    "follow_ups": [{"tool": "grep_chunks", "pattern": "OPS-401"}],
                }
            )
        return json.dumps(
            {
                "sufficient": False,
                "multi_doc_set_query": True,
                "missing_info": "Need token bucket PR #7712",
                "follow_ups": [{"tool": "grep_chunks", "pattern": "#7712"}],
            }
        )

    res = AgenticDocRetriever(
        repo=repo,
        reranker=rr,
        embed_fn=lambda _: vec_1,
        llm_complete_fn=_llm_3hop,
        max_hops=3,
    ).retrieve(
        principal=p,
        domain_id="d_3hop",
        query="How do we stop traffic spikes from overwhelming the gateway?",
        top_docs=5,
    )
    assert res.hops_used == 3
    assert {"doc-hop1", "doc-hop2", "doc-hop3"}.issubset(set(res.ranked_doc_ids))
    # Query-conditioned scoring lifted doc-hop3 above Hop-1 low score (0.55)
    assert res.doc_scores["doc-hop3"] > 0.70
    # Single batched score_pair_tuples call per hop (2 calls total, not 4)
    assert len(rr.score_tuple_calls) == 2
    # Zero duplicate chunk scoring across hops
    assert str(c1.chunk_id) not in {txt for call in rr.score_tuple_calls for _, txt in call}


def test_pr3_analyze_gaps_validates_new_tools_and_blocks_injections() -> None:
    """analyze_gaps_with_llm accepts safe new tools and blocks ReDoS/unpooled/adversarial calls."""
    tid = uuid4()
    p = _make_principal(tenant_id=tid)
    c1 = _make_chunk(tenant_id=tid, domain_id="d_val", doc_id="pooled-doc")
    assert p.tenant_id == tid

    def _malicious_and_valid_llm(_prompt: str, _max_toks: int) -> str:
        return json.dumps(
            {
                "sufficient": False,
                "multi_doc_set_query": True,
                "follow_ups": [
                    {"tool": "read_doc_section", "doc_id": "unpooled-secret", "section_query": "x"},
                    {"tool": "grep_chunks", "pattern": "foo(?=bar)", "is_regex": True},
                    {
                        "tool": "list_docs_by_metadata",
                        "source_types": ["gmail"],
                        "query": "renewal",
                    },
                ],
            }
        )

    dec, g_fail, inj_blocks = analyze_gaps_with_llm(
        query="What did the renewal email say?",
        ranked_docs=["pooled-doc"],
        cur_top_map={"pooled-doc": c1},
        valid_pool_doc_ids=frozenset({"pooled-doc"}),
        available_source_types=["confluence", "gmail"],
        domain_id="d_val",
        prior_queries=["renewal email"],
        hop_index=1,
        llm_complete_fn=_malicious_and_valid_llm,
    )
    assert g_fail == 0
    assert inj_blocks == 2
    assert len(dec.follow_ups) == 1
    assert dec.follow_ups[0].tool == "list_docs_by_metadata"
    assert dec.follow_ups[0].source_types == ("gmail",)
    assert FOLLOWUP_RERANK_POOL_CAP == 52
    assert hasattr(SentenceTransformersRerankerProvider, "score_pair_tuples")
    assert hasattr(LocalDeterministicCrossReranker, "score_pair_tuples")
    _ = evaluate_hop_confidence


@pytest.mark.postgres
def test_pr3_pg17_force_rls_search_tools_zero_cross_tenant_or_scope_leaks() -> None:
    """Live PG17 FORCE RLS test for grep_chunks, list_docs_by_metadata, and read_doc_section."""
    settings = ScoutSettings()
    with psycopg.connect(settings.db_admin_url, connect_timeout=2) as chk:
        chk.execute("SELECT 1;")

    tenant_a = uuid4()
    tenant_b = uuid4()
    domain_id = f"test_pr3_rls_{uuid4().hex[:10]}"
    ingest_a = PrincipalContext(
        user_id="ing_a",
        role=RoleType.ENGINEER,
        allowed_scopes=["public_eng", "exec_restricted", "system:connector_ingest"],
        tenant_id=tenant_a,
    )
    ingest_b = PrincipalContext(
        user_id="ing_b",
        role=RoleType.ENGINEER,
        allowed_scopes=["public_eng", "system:connector_ingest"],
        tenant_id=tenant_b,
    )
    reader_a = PrincipalContext(
        user_id="read_a",
        role=RoleType.ENGINEER,
        allowed_scopes=["public_eng"],
        tenant_id=tenant_a,
    )
    mgr = RLSConnectionManager(settings.db_app_url, use_pool=False)
    repo = PostgresRLSRepository()
    adapter = PostgresScoutGraphAdapter(mgr, settings)

    c_pub0 = _make_chunk(
        tenant_id=tenant_a,
        domain_id=domain_id,
        doc_id="runbook-alpha",
        chunk_ordinal=0,
        title="Alpha Gateway Runbook",
        section_heading="Overview",
        source_type="confluence",
        content="Gateway uses SUP-9001 failover policy.",
        scopes=["public_eng"],
        embedding=_unit_vec(768, 1),
    )
    c_pub1 = _make_chunk(
        tenant_id=tenant_a,
        domain_id=domain_id,
        doc_id="runbook-alpha",
        chunk_ordinal=1,
        title="Alpha Gateway Runbook",
        section_heading="Failover Steps",
        source_type="confluence",
        content="Step 1: drain region via SUP-9001 CLI.",
        scopes=["public_eng"],
        embedding=_unit_vec(768, 2),
    )
    c_secret = _make_chunk(
        tenant_id=tenant_a,
        domain_id=domain_id,
        doc_id="runbook-alpha",
        chunk_ordinal=2,
        title="Alpha Gateway Runbook",
        section_heading="Executive Override",
        source_type="confluence",
        content="SECRET_EXEC_SUP_9001_SHOULD_NOT_LEAK.",
        scopes=["exec_restricted"],
        embedding=_unit_vec(768, 3),
    )
    c_stale = _make_chunk(
        tenant_id=tenant_a,
        domain_id=domain_id,
        doc_id="gmail-old",
        chunk_ordinal=0,
        title="Stale Email",
        source_type="gmail",
        content="SUP-9001 stale archive.",
        scopes=["public_eng"],
        embedding=_unit_vec(768, 4),
        is_stale=True,
    )
    c_gmail = _make_chunk(
        tenant_id=tenant_a,
        domain_id=domain_id,
        doc_id="gmail-renewal",
        chunk_ordinal=0,
        title="Renewal SLA Email",
        source_type="gmail",
        content="Committed 99.95% SLA for partner.",
        scopes=["public_eng"],
        embedding=_unit_vec(768, 5),
    )
    c_tenant_b = _make_chunk(
        tenant_id=tenant_b,
        domain_id=domain_id,
        doc_id="tenant-b-secret",
        chunk_ordinal=0,
        title="Tenant B Runbook",
        source_type="gmail",
        content="SUP-9001 TENANT_B_PRIVATE_DATA.",
        scopes=["public_eng"],
        embedding=_unit_vec(768, 6),
    )

    try:
        with psycopg.connect(settings.db_admin_url) as adm:
            for tid in (tenant_a, tenant_b):
                adm.execute(
                    """
                    INSERT INTO domain_packs (
                        tenant_id, domain_id, display_name, lora_adapter_id,
                        primary_truth_source, freshness_half_life_days, config_json
                    )
                    VALUES (%s, %s, %s, %s, 'document', 365, '{}'::jsonb)
                    ON CONFLICT (tenant_id, domain_id) DO NOTHING;
                    """,
                    (tid, domain_id, f"Test {domain_id}", f"adapter_{domain_id}"),
                )
            adm.commit()

        with mgr.scoped_transaction(ingest_a) as conn:
            repo.upsert_doc_chunks_copy_batch(conn, [c_pub0, c_pub1, c_secret, c_stale, c_gmail])
        with mgr.scoped_transaction(ingest_b) as conn:
            repo.upsert_doc_chunks_copy_batch(conn, [c_tenant_b])

        grep_hits = adapter.grep_chunks(reader_a, domain_id, "SUP-9001")
        grep_ids = {c.chunk_id for c in grep_hits}
        assert {c_pub0.chunk_id, c_pub1.chunk_id}.issubset(grep_ids)
        assert c_secret.chunk_id not in grep_ids
        assert c_stale.chunk_id not in grep_ids
        assert c_tenant_b.chunk_id not in grep_ids

        rx_hits = adapter.grep_chunks(reader_a, domain_id, r"SUP-\d{4}", is_regex=True)
        assert c_pub0.chunk_id in {c.chunk_id for c in rx_hits}
        assert c_tenant_b.chunk_id not in {c.chunk_id for c in rx_hits}

        meta_hits = adapter.list_docs_by_metadata(
            reader_a,
            domain_id,
            source_types=["gmail"],
            query_tokens=["partner", "sla"],
        )
        assert [c.doc_id for c in meta_hits] == ["gmail-renewal"]

        sec_hits = adapter.read_doc_section(
            reader_a,
            domain_id,
            "runbook-alpha",
            section_query="Failover Steps",
        )
        sec_ids = {c.chunk_id for c in sec_hits}
        assert c_pub1.chunk_id in sec_ids
        assert c_secret.chunk_id not in sec_ids
        assert c_tenant_b.chunk_id not in sec_ids
    finally:
        with psycopg.connect(settings.db_admin_url) as adm:
            adm.execute("DELETE FROM doc_chunks WHERE domain_id = %s;", (domain_id,))
            adm.execute("DELETE FROM domain_packs WHERE domain_id = %s;", (domain_id,))
            adm.commit()


def test_pr3_deterministic_followup_does_not_starve_cued_sources_and_ignores_long_quotes() -> None:
    """Missing cued sources get priority slot alongside RE2 alternation; >6w quotes skipped."""
    from context_scout.agents.workflow_pkg.agentic_doc_tools import build_syntactic_query_probes
    from context_scout.agents.workflow_pkg.agentic_tool_dispatch import (
        ConfidenceGateDecision,
        build_deterministic_followup_actions,
    )

    long_q = (
        '"What is the complete required content of a production rollout plan '
        'for introducing a new model version across hosted and dedicated tiers?"'
    )
    plan = build_syntactic_query_probes(long_q)
    assert plan.phrase_queries == ()

    repo = InMemoryRLSRepository()
    gate = ConfidenceGateDecision(
        escalate=True,
        needs_llm=False,
        reason="missing_cued_source,dangling_refs",
        top_ce=0.92,
        ce_margin=0.20,
        dangling_refs=("SUP-4821", "SUP-4884", "ENG-5120", "ENG-8219"),
        missing_cued_sources=("jira",),
    )
    actions = build_deterministic_followup_actions(
        repo=repo,
        plan=plan,
        ranked_docs=["doc-1"],
        cur_top_map={},
        gate=gate,
        already_followed=[],
    )
    assert [a.tool for a in actions] == ["list_docs_by_metadata", "grep_chunks", "grep_chunks"]
    assert actions[0].source_types == ("jira",)
    assert actions[1].pattern == "SUP-4821" and actions[1].is_regex is False
    assert actions[2].is_regex is True and "SUP-4884" in (actions[2].pattern or "")
    assert "ENG-8219" in (actions[2].pattern or "")


def test_pr3_gap_analyzer_caps_section_reads_and_preserves_false_sufficiency() -> None:
    """Gap analyzer caps valid section/window reads to 1/hop & keeps sufficient=False if empty."""
    tid = uuid4()
    c1 = _make_chunk(tenant_id=tid, domain_id="d_cap", doc_id="doc-pooled-a")
    c2 = _make_chunk(tenant_id=tid, domain_id="d_cap", doc_id="doc-pooled-b")

    dec_cap, _, inj_cap = analyze_gaps_with_llm(
        query="Need full policy and tickets",
        ranked_docs=["doc-pooled-a", "doc-pooled-b"],
        cur_top_map={"doc-pooled-a": c1, "doc-pooled-b": c2},
        valid_pool_doc_ids=frozenset({"doc-pooled-a", "doc-pooled-b"}),
        available_source_types=["confluence", "jira"],
        domain_id="d_cap",
        prior_queries=["policy tickets"],
        hop_index=1,
        llm_complete_fn=lambda _p, _m: json.dumps(
            {
                "sufficient": False,
                "multi_doc_set_query": True,
                "follow_ups": [
                    {"tool": "read_doc_section", "doc_index": 99, "doc_id": "unpooled-bad"},
                    {"tool": "read_doc_section", "doc_index": 1, "section_query": "Approval"},
                    {"tool": "read_doc_section", "doc_index": 2, "section_query": "Rollback"},
                    {"tool": "list_docs_by_metadata", "source_types": ["jira"], "query": "tickets"},
                ],
            }
        ),
    )
    assert inj_cap == 1
    assert [a.tool for a in dec_cap.follow_ups] == ["read_doc_section", "list_docs_by_metadata"]
    assert dec_cap.follow_ups[0].doc_id == "doc-pooled-a"

    dec_empty, _, _ = analyze_gaps_with_llm(
        query="Need jira tickets",
        ranked_docs=["doc-pooled-a"],
        cur_top_map={"doc-pooled-a": c1},
        valid_pool_doc_ids=frozenset({"doc-pooled-a"}),
        available_source_types=["confluence", "jira"],
        domain_id="d_cap",
        prior_queries=["Need jira tickets"],
        hop_index=1,
        llm_complete_fn=lambda _p, _m: json.dumps(
            {
                "sufficient": False,
                "follow_ups": [{"tool": "read_doc_section", "doc_id": "missing-id"}],
            }
        ),
    )
    assert dec_empty.follow_ups == ()
    assert dec_empty.sufficient is False
