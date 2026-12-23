"""Unit & PG17 two-tenant FORCE RLS tests for Alembic 0035, graph tools, purge & Wave-1 polish."""

from __future__ import annotations

import ast
import json
import math
import time
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any
from unittest.mock import patch
from uuid import UUID, uuid4

import psycopg
import pytest

from context_scout.agents.workflow_pkg.agentic_doc_tools import build_syntactic_query_probes
from context_scout.agents.workflow_pkg.doc_brief_synthesizer import (
    BRIEF_SYNTHESIS_MAX_TOKENS,
    MULTI_DOC_BRIEF_SYNTHESIS_MAX_TOKENS,
    resolve_brief_synthesis_max_tokens,
)
from context_scout.agents.workflow_pkg.evidence_conditioned_escalation import (
    is_record_escalation_query,
)
from context_scout.agents.workflow_pkg.local_gemma_client import LocalGemmaClient
from context_scout.config import ScoutSettings
from context_scout.db.migrations_runner import (
    run_alembic_upgrade,
    verify_migrations_with_squawk,
)
from context_scout.db.repos.pg_doc_graph_tools import (
    build_doc_recency_metadata_map,
    compute_doc_recency_ranks,
    extract_toc_ordinal_windows,
    format_effective_date_recency_header,
)
from context_scout.db.repositories import (
    DocChunkRecord,
    InMemoryRLSRepository,
    PostgresRLSRepository,
)
from context_scout.db.rls_catalog_audit import (
    V2_SUMMARY_ENTITY_GRAPH_TABLES,
    audit_rls_catalog,
)
from context_scout.db.session import RLSConnectionManager
from context_scout.schemas.contracts import (
    AuthorityRules,
    DocumentScope,
    DomainPackManifest,
    PrincipalContext,
    RoleType,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _unit_vec(dim: int, hot_idx: int) -> list[float]:
    vec = [0.005] * dim
    vec[hot_idx % dim] = 1.0
    norm = math.sqrt(sum(v * v for v in vec))
    return [round(v / norm, 6) for v in vec]


def _make_principal(
    *,
    tenant_id: UUID,
    scopes: list[str],
    user_id: str = "v2_0035_tester",
) -> PrincipalContext:
    return PrincipalContext(
        user_id=user_id,
        role=RoleType.ENGINEER,
        allowed_scopes=scopes,
        tenant_id=tenant_id,
    )


def _make_chunk(
    *,
    tenant_id: UUID,
    domain_id: str,
    doc_id: str,
    chunk_ordinal: int = 0,
    title: str = "Doc Title",
    section_heading: str = "Overview",
    content: str = "Chunk body.",
    source_type: str = "confluence",
    scopes: list[str] | None = None,
    embedding: list[float] | None = None,
    published_date: date | None = date(2026, 1, 15),
) -> DocChunkRecord:
    return DocChunkRecord(
        chunk_id=uuid4(),
        tenant_id=tenant_id,
        domain_id=domain_id,
        doc_id=doc_id,
        doc_title=title,
        source_uri=f"{source_type}://{doc_id}",
        market_scope=DocumentScope.ENTERPRISE_DOC,
        published_date=published_date,
        authority_weight=1.0,
        section_heading=section_heading,
        contextual_header=f"[{source_type} | {title}]",
        verbatim_content=content,
        metadata_json={},
        allowed_scopes=scopes or ["public_eng"],
        embedding=embedding if embedding is not None else _unit_vec(768, 0),
        embedding_space_id="embeddinggemma-2-768",
        source_type=source_type,
        chunk_ordinal=chunk_ordinal,
    )


def test_0035_loc_ceilings_purity_and_no_squawk_ignore() -> None:
    """Enforces <=1200/1185/1100 LOC, ASI05 purity, and zero squawk-ignore in 0035."""
    caps = {
        "src/context_scout/db/rls_catalog_audit.py": 1200,
        "src/context_scout/db/repos/pg_embedding_purge.py": 1200,
        "src/context_scout/db/repos/pg_doc_agentic_search_tools.py": 1185,
        "src/context_scout/db/repos/pg_doc_graph_tools.py": 1200,
        "src/context_scout/agents/workflow_pkg/evidence_conditioned_escalation.py": 1200,
        "src/context_scout/agents/workflow_pkg/doc_brief_synthesizer.py": 1100,
    }
    pure_modules = {
        "src/context_scout/db/repos/pg_doc_agentic_search_tools.py",
        "src/context_scout/db/repos/pg_doc_graph_tools.py",
        "src/context_scout/agents/workflow_pkg/evidence_conditioned_escalation.py",
    }
    forbidden_calls = {"eval", "exec", "compile", "__import__", "system", "popen"}
    for rel, cap in caps.items():
        src = (REPO_ROOT / rel).read_text(encoding="utf-8")
        loc = len(src.splitlines())
        assert loc <= cap, f"{rel} exceeded {cap} LOC ({loc})"
        if rel in pure_modules:
            tree = ast.parse(src)
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        assert alias.name not in {"subprocess", "os", "pty"}
                elif isinstance(node, ast.ImportFrom):
                    assert (node.module or "").split(".")[0] not in {"subprocess", "os", "pty"}
                elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                    assert node.func.id not in forbidden_calls

    mig_0035 = (
        REPO_ROOT
        / "src"
        / "context_scout"
        / "db"
        / "migrations"
        / "versions"
        / "0035_v2_doc_summaries_and_entity_graph_force_rls.py"
    ).read_text(encoding="utf-8")
    assert "squawk-ignore" not in mig_0035.lower()
    assert "ENABLE ROW LEVEL SECURITY" in mig_0035
    assert "FORCE ROW LEVEL SECURITY" in mig_0035


def test_wave1_polish_project_related_escalation_cues() -> None:
    """Generic project/workstream/status/cross-source cues widen Stage-2 28->44."""
    positive_queries = (
        "What is the current status and blockers for the API gateway migration workstream?",
        "Summarize progress, milestones, and cross-team dependencies on the search rewrite project",
        "What updates were shared across channels regarding the Q3 rollout roadmap?",
        "What are the action items and project status updates for the billing service?",
    )
    for q in positive_queries:
        plan = build_syntactic_query_probes(q)
        assert is_record_escalation_query(q, plan) is True, f"Expected escalation for {q!r}"

    negative_queries = (
        "What is the token TTL?",
        "Why did the Redwood outage happen?",
        "What is the Redis Cluster sentinel timeout in confluence?",
    )
    for q in negative_queries:
        plan = build_syntactic_query_probes(q)
        assert is_record_escalation_query(q, plan) is False, f"Unexpected escalation for {q!r}"


def test_wave1_polish_multi_doc_stage_r_6144_max_tokens() -> None:
    """BRIEF_SYNTHESIS_MAX_TOKENS stays 4096 while multi_doc_mode=True raises Stage-R to 6144."""
    assert BRIEF_SYNTHESIS_MAX_TOKENS == 4096
    assert MULTI_DOC_BRIEF_SYNTHESIS_MAX_TOKENS == 6144
    assert resolve_brief_synthesis_max_tokens(True) == 6144
    assert resolve_brief_synthesis_max_tokens(False) == 4096
    assert resolve_brief_synthesis_max_tokens(None) == 4096

    tid = uuid4()
    p = _make_principal(tenant_id=tid, scopes=["public_eng"])
    repo = InMemoryRLSRepository()
    docs = [
        _make_chunk(
            tenant_id=tid,
            domain_id="d_tok",
            doc_id=f"d{i}",
            chunk_ordinal=0,
            content=f"Limit for service d{i} is {10 + i} req/s.",
        )
        for i in range(8)
    ]
    for ch in docs:
        repo.insert_doc_chunk(p, ch)

    observed_max_tokens: list[tuple[bool, int]] = []

    def _mock_mlx(_self: Any, prompt: str, **kwargs: Any) -> str:
        mt = int(kwargs["max_tokens"])
        is_stage_r = "Retrieved Evidence:" in prompt or "Verified Document Evidence" in prompt
        observed_max_tokens.append((is_stage_r, mt))
        if not is_stage_r:
            return json.dumps(
                {
                    "documents": [
                        {
                            "doc_id": "d0",
                            "relevance": "exact",
                            "reason": "limit stated",
                            "extracted_facts": ["Limit for service d0 is 10 req/s."],
                            "exact_quotes": ["Limit for service d0 is 10 req/s."],
                        }
                    ]
                }
            )
        return json.dumps(
            {
                "doc_evidence": [
                    {
                        "doc_id": "D1",
                        "cid": "C1",
                        "relevance": "exact",
                        "facts": ["Limit for service d0 is 10 req/s."],
                        "quote": "Limit for service d0 is 10 req/s.",
                    }
                ],
                "summary": "Service d0 limit is 10 req/s.",
                "findings": ["Limit for service d0 is 10 req/s."],
                "rule": None,
                "missing": [],
                "verdict": "sufficient",
            }
        )

    client = LocalGemmaClient(
        model_id="mlx-community/Qwen3.8-27B-4bit", offline_mode=False, use_live_mlx=True
    )
    with patch.object(LocalGemmaClient, "_call_in_process_mlx", _mock_mlx):
        kb = client.generate_domain_knowledge_brief(
            user_prompt="List all service limits",
            domain_id="d_tok",
            repo=repo,
            principal=p,
            pre_retrieved_chunks=docs,
            pre_retrieved_doc_scores={f"d{i}": 0.9 - 0.01 * i for i in range(8)},
            multi_doc_mode=True,
        )
    assert kb is not None
    stage_r_caps = [mt for is_r, mt in observed_max_tokens if is_r]
    assert stage_r_caps == [6144]


def test_effective_date_recency_rank_helper_and_toc_windows() -> None:
    """Verifies [EFFECTIVE_DATE | RECENCY_RANK: 1=LATEST] formatting and TOC window lookup."""
    tid = uuid4()
    c_old = _make_chunk(
        tenant_id=tid,
        domain_id="d_rec",
        doc_id="doc-old",
        published_date=date(2025, 4, 1),
    )
    c_new = _make_chunk(
        tenant_id=tid,
        domain_id="d_rec",
        doc_id="doc-new",
        published_date=date(2026, 3, 15),
    )
    c_nodate = _make_chunk(
        tenant_id=tid,
        domain_id="d_rec",
        doc_id="doc-nodate",
        published_date=None,
    )
    ranks = compute_doc_recency_ranks([c_old, c_new, c_nodate])
    assert ranks == {"doc-new": 1, "doc-old": 2}
    meta_map = build_doc_recency_metadata_map([c_old, c_new, c_nodate])
    assert meta_map["doc-new"] == "[EFFECTIVE_DATE: 2026-03-15 | RECENCY_RANK: 1=LATEST]"
    assert meta_map["doc-old"] == "[EFFECTIVE_DATE: 2025-04-01 | RECENCY_RANK: 2]"
    assert meta_map["doc-nodate"] == "[EFFECTIVE_DATE: UNKNOWN | RECENCY_RANK: UNRANKED]"
    assert (
        format_effective_date_recency_header(date(2026, 3, 15), recency_rank=1)
        == "[EFFECTIVE_DATE: 2026-03-15 | RECENCY_RANK: 1=LATEST]"
    )

    toc = [
        {"section_heading": "Overview", "start_ordinal": 0, "end_ordinal": 3},
        {"section_heading": "Failover Playbook", "start_ordinal": 72, "end_ordinal": 74},
    ]
    assert extract_toc_ordinal_windows(toc, "Failover Playbook", radius=1) == [(71, 75)]


def test_rls_catalog_audit_requires_acl_column_on_v2_graph_tables() -> None:
    """audit_rls_catalog verifies acl_allow_principals TEXT[] NOT NULL & required v2 tables."""

    class _FakeConn:
        def __init__(self, *, include_v2: bool, missing_acl: bool = False) -> None:
            self.include_v2 = include_v2
            self.missing_acl = missing_acl

        def __enter__(self) -> _FakeConn:
            return self

        def __exit__(self, *args: object) -> None:
            return None

        def execute(self, query: Any, params: Any = None) -> Any:
            sql_txt = str(query)

            class _Res:
                def __init__(self, rows: list[tuple[object, ...]]) -> None:
                    self._rows = rows

                def fetchall(self) -> list[tuple[object, ...]]:
                    return self._rows

                def fetchone(self) -> tuple[object, ...] | None:
                    return self._rows[0] if self._rows else None

            if "FROM pg_class" in sql_txt:
                base: list[tuple[object, ...]] = [(100, "doc_chunks", True, True)]
                if self.include_v2:
                    base.extend(
                        [
                            (101, "doc_summaries", True, True),
                            (102, "doc_entities", True, True),
                            (103, "doc_edges", True, True),
                        ]
                    )
                return _Res(base)
            if "FROM pg_attribute" in sql_txt and "acl_allow_principals" in sql_txt:
                return _Res([] if self.missing_acl else [(True, "text[]")])
            if "FROM pg_attribute" in sql_txt:
                return _Res([(True, "uuid")])
            if "FROM pg_policy" in sql_txt:
                return _Res([(1,)])
            if "FROM pg_roles" in sql_txt:
                return _Res([(False, False, False, False, False)])
            return _Res([])

    with patch(
        "context_scout.db.rls_catalog_audit.psycopg.connect",
        return_value=_FakeConn(include_v2=True),
    ):
        rc, msgs = audit_rls_catalog(
            "postgresql://postgres@127.0.0.1:5432/context_scout",
            required_tables=V2_SUMMARY_ENTITY_GRAPH_TABLES,
        )
        assert rc == 0, msgs

    with patch(
        "context_scout.db.rls_catalog_audit.psycopg.connect",
        return_value=_FakeConn(include_v2=False),
    ):
        rc, _msgs = audit_rls_catalog(
            "postgresql://postgres@127.0.0.1:5432/context_scout",
            required_tables=V2_SUMMARY_ENTITY_GRAPH_TABLES,
        )
        assert rc == 1

    with patch(
        "context_scout.db.rls_catalog_audit.psycopg.connect",
        return_value=_FakeConn(include_v2=True, missing_acl=True),
    ):
        rc, _msgs = audit_rls_catalog(
            "postgresql://postgres@127.0.0.1:5432/context_scout",
            required_tables=V2_SUMMARY_ENTITY_GRAPH_TABLES,
        )
        assert rc == 1


@pytest.mark.postgres
def test_pg17_0035_two_tenant_force_rls_graph_search_and_purge() -> None:
    """Live PG17: 0035 squawk+migration, 2-tenant FORCE RLS, neighbor re-join & <60s purge."""
    checked = verify_migrations_with_squawk()
    assert "0035_v2_summaries_graph_rls" in checked

    settings = ScoutSettings()
    run_alembic_upgrade(settings.db_admin_url)
    rc, audit_msgs = audit_rls_catalog(
        settings.db_admin_url, required_tables=V2_SUMMARY_ENTITY_GRAPH_TABLES
    )
    assert rc == 0, "\n".join(audit_msgs)

    with psycopg.connect(settings.db_admin_url) as adm:
        idx_rows = adm.execute(
            """
            SELECT indexname
            FROM pg_indexes
            WHERE schemaname = 'public'
              AND tablename IN ('doc_summaries', 'doc_entities', 'doc_edges');
            """
        ).fetchall()
        idx_names = {str(r[0]) for r in idx_rows}
        for expected_idx in (
            "idx_doc_summaries_halfvec_768",
            "idx_doc_summaries_halfvec_1024",
            "idx_doc_summaries_summary_fts",
            "idx_doc_entities_lookup",
            "idx_doc_edges_src",
            "idx_doc_edges_dst",
        ):
            assert expected_idx in idx_names, f"Missing expected index: {expected_idx}"

    tenant_a = uuid4()
    tenant_b = uuid4()
    domain_id = f"test_v2_0035_{uuid4().hex[:10]}"

    ingest_a = _make_principal(
        tenant_id=tenant_a, scopes=["system:connector_ingest"], user_id="ing_a"
    )
    ingest_b = _make_principal(
        tenant_id=tenant_b, scopes=["system:connector_ingest"], user_id="ing_b"
    )
    pub_a = _make_principal(tenant_id=tenant_a, scopes=["public_eng"], user_id="pub_a")
    exec_a = _make_principal(
        tenant_id=tenant_a, scopes=["public_eng", "exec_restricted"], user_id="exec_a"
    )
    pub_b = _make_principal(tenant_id=tenant_b, scopes=["public_eng"], user_id="pub_b")

    mgr = RLSConnectionManager(settings.db_app_url)
    repo = PostgresRLSRepository()

    def _seed_domain() -> DomainPackManifest:
        return DomainPackManifest(
            domain_id=domain_id,
            display_name="V2 0035 Test Domain",
            base_model_id="mlx-community/gemma-4-26b-a4b-it-4bit",
            lora_adapter_id="none",
            lora_adapter_path="adapters/none",
            lora_enabled=False,
            mcp_read_tools_allowed=["list_visible_doc_chunks"],
            authority_rules=AuthorityRules(primary_truth_source="document"),
            output_contract="DomainKnowledgeBrief",
            default_scopes=["public_eng"],
        )

    vec_target = _unit_vec(768, 5)
    vec_neighbor = _unit_vec(768, 6)
    vec_other = _unit_vec(768, 40)

    try:
        # Fail-closed check when tenant_id/principal_scopes are unset under scout_app_user
        with psycopg.connect(settings.db_app_url) as raw_app_conn:
            for tbl in V2_SUMMARY_ENTITY_GRAPH_TABLES:
                assert raw_app_conn.execute(f"SELECT COUNT(*) FROM {tbl};").fetchone() == (0,)
            with pytest.raises(psycopg.errors.InsufficientPrivilege):
                raw_app_conn.execute(
                    """
                    INSERT INTO doc_entities (
                        tenant_id, domain_id, doc_id, entity_norm, entity_kind, acl_allow_principals
                    ) VALUES (%s, %s, 'x', 'y', 'service', ARRAY['public_eng']);
                    """,
                    (tenant_a, domain_id),
                )
                raw_app_conn.commit()
            raw_app_conn.rollback()

        with mgr.scoped_transaction(ingest_a) as conn:
            repo.upsert_domain_pack(conn, _seed_domain())
            repo.upsert_doc_chunks_copy_batch(
                conn,
                [
                    _make_chunk(
                        tenant_id=tenant_a,
                        domain_id=domain_id,
                        doc_id="doc-pub-1",
                        chunk_ordinal=0,
                        title="Gateway Architecture",
                        section_heading="Overview",
                        content="Gateway v2 overview referencing gateway-v2.",
                        scopes=["public_eng"],
                        embedding=vec_target,
                        published_date=date(2025, 5, 1),
                    ),
                    _make_chunk(
                        tenant_id=tenant_a,
                        domain_id=domain_id,
                        doc_id="doc-pub-1",
                        chunk_ordinal=73,
                        title="Gateway Architecture",
                        section_heading="Failover Playbook",
                        content="Deep section at ordinal 73: trigger active-passive failover.",
                        scopes=["public_eng"],
                        embedding=vec_target,
                        published_date=date(2025, 5, 1),
                    ),
                    _make_chunk(
                        tenant_id=tenant_a,
                        domain_id=domain_id,
                        doc_id="doc-pub-2",
                        chunk_ordinal=0,
                        title="Gateway Rollout Update",
                        section_heading="Status",
                        content="Latest status for gateway-v2 migration.",
                        scopes=["public_eng"],
                        embedding=vec_neighbor,
                        published_date=date(2026, 2, 15),
                    ),
                    _make_chunk(
                        tenant_id=tenant_a,
                        domain_id=domain_id,
                        doc_id="doc-secret",
                        chunk_ordinal=0,
                        title="Confidential Postmortem",
                        section_heading="Secrets",
                        content="Restricted gateway-v2 key rotation details.",
                        scopes=["exec_restricted"],
                        embedding=vec_target,
                        published_date=date(2026, 3, 1),
                    ),
                ],
            )
            repo.upsert_doc_summary(
                conn,
                tenant_id=tenant_a,
                domain_id=domain_id,
                doc_id="doc-pub-1",
                source_type="confluence",
                doc_title="Gateway Architecture",
                published_date=datetime(2025, 5, 1, tzinfo=UTC),
                summary_text="Architecture summary for gateway-v2 and failover playbook.",
                toc_json=[
                    {"section_heading": "Overview", "start_ordinal": 0, "end_ordinal": 0},
                    {
                        "section_heading": "Failover Playbook",
                        "start_ordinal": 73,
                        "end_ordinal": 73,
                    },
                ],
                embedding=vec_target,
                acl_allow_principals=["public_eng"],
            )
            repo.upsert_doc_summary(
                conn,
                tenant_id=tenant_a,
                domain_id=domain_id,
                doc_id="doc-pub-2",
                source_type="slack",
                doc_title="Gateway Rollout Update",
                published_date=datetime(2026, 2, 15, tzinfo=UTC),
                summary_text="Latest rollout summary for gateway-v2 migration.",
                toc_json=[{"section_heading": "Status", "start_ordinal": 0, "end_ordinal": 0}],
                embedding=vec_neighbor,
                acl_allow_principals=["public_eng"],
            )
            repo.upsert_doc_summary(
                conn,
                tenant_id=tenant_a,
                domain_id=domain_id,
                doc_id="doc-secret",
                source_type="jira",
                doc_title="Confidential Postmortem",
                published_date=datetime(2026, 3, 1, tzinfo=UTC),
                summary_text="Restricted gateway-v2 incident summary.",
                toc_json=[],
                embedding=vec_target,
                acl_allow_principals=["exec_restricted"],
            )
            repo.upsert_doc_entities(
                conn,
                tenant_id=tenant_a,
                domain_id=domain_id,
                entities=[
                    {
                        "doc_id": "doc-pub-1",
                        "entity_norm": "gateway-v2",
                        "entity_kind": "service",
                        "mention_count": 3,
                        "acl_allow_principals": ["public_eng"],
                    },
                    {
                        "doc_id": "doc-pub-2",
                        "entity_norm": "gateway-v2",
                        "entity_kind": "service",
                        "mention_count": 2,
                        "acl_allow_principals": ["public_eng"],
                    },
                    # Permissive entity/edge ACL pointing to ACL-restricted doc-secret:
                    # expand_entity_neighbors MUST still block doc-secret via RLS doc re-join!
                    {
                        "doc_id": "doc-secret",
                        "entity_norm": "gateway-v2",
                        "entity_kind": "service",
                        "mention_count": 4,
                        "acl_allow_principals": ["public_eng"],
                    },
                ],
            )
            repo.upsert_doc_edges(
                conn,
                tenant_id=tenant_a,
                domain_id=domain_id,
                edges=[
                    {
                        "src_doc_id": "doc-pub-1",
                        "dst_doc_id": "doc-pub-2",
                        "edge_kind": "FOLLOWS_UP",
                        "weight": 1.5,
                        "acl_allow_principals": ["public_eng"],
                    },
                    {
                        "src_doc_id": "doc-pub-1",
                        "dst_doc_id": "doc-secret",
                        "edge_kind": "REFERENCES",
                        "weight": 2.0,
                        "acl_allow_principals": ["public_eng"],
                    },
                ],
            )

        with mgr.scoped_transaction(ingest_b) as conn:
            repo.upsert_domain_pack(conn, _seed_domain())
            repo.upsert_doc_chunks_copy_batch(
                conn,
                [
                    _make_chunk(
                        tenant_id=tenant_b,
                        domain_id=domain_id,
                        doc_id="doc-tb-1",
                        chunk_ordinal=0,
                        title="Tenant B Gateway",
                        content="Tenant B gateway-v2 record.",
                        scopes=["public_eng"],
                        embedding=vec_target,
                        published_date=date(2026, 3, 10),
                    )
                ],
            )
            repo.upsert_doc_summary(
                conn,
                tenant_id=tenant_b,
                domain_id=domain_id,
                doc_id="doc-tb-1",
                source_type="confluence",
                doc_title="Tenant B Gateway",
                published_date=datetime(2026, 3, 10, tzinfo=UTC),
                summary_text="Tenant B gateway-v2 summary.",
                embedding=vec_target,
                acl_allow_principals=["public_eng"],
            )
            repo.upsert_doc_entities(
                conn,
                tenant_id=tenant_b,
                domain_id=domain_id,
                entities=[
                    {
                        "doc_id": "doc-tb-1",
                        "entity_norm": "gateway-v2",
                        "entity_kind": "service",
                        "mention_count": 5,
                        "acl_allow_principals": ["public_eng"],
                    }
                ],
            )

        with mgr.scoped_transaction(pub_a) as conn:
            sum_hits = repo.search_docs_by_summary_vec(conn, domain_id, vec_target, top_k=10)
            sum_ids = [h.doc_id for h in sum_hits]
            assert "doc-pub-1" in sum_ids and "doc-pub-2" in sum_ids
            assert "doc-secret" not in sum_ids
            assert "doc-tb-1" not in sum_ids
            by_id = {h.doc_id: h for h in sum_hits}
            assert by_id["doc-pub-2"].recency_rank == 1
            assert (
                by_id["doc-pub-2"].recency_header
                == "[EFFECTIVE_DATE: 2026-02-15 | RECENCY_RANK: 1=LATEST]"
            )
            assert by_id["doc-pub-1"].recency_rank == 2

            meta_sum = repo.list_doc_summaries_by_metadata(
                conn, domain_id, query_tokens=["gateway"]
            )
            assert {h.doc_id for h in meta_sum} == {"doc-pub-1", "doc-pub-2"}

            neighbors = repo.expand_entity_neighbors(conn, domain_id, ["doc-pub-1"], top_k=10)
            assert [n.doc_id for n in neighbors] == ["doc-pub-2"]
            assert neighbors[0].shared_entities == ("gateway-v2",)
            assert neighbors[0].recency_rank == 1

            sec_chunks = repo.read_doc_section(
                conn, domain_id, "doc-pub-1", section_query="Failover Playbook"
            )
            assert any(c.chunk_ordinal == 73 for c in sec_chunks)

            # Non-matching vector still only returns tenant_a visible docs
            far_hits = repo.search_docs_by_summary_vec(conn, domain_id, vec_other, top_k=5)
            assert all(h.tenant_id == tenant_a for h in far_hits)

        with mgr.scoped_transaction(exec_a) as conn:
            exec_sum = repo.search_docs_by_summary_vec(conn, domain_id, vec_target, top_k=10)
            assert "doc-secret" in {h.doc_id for h in exec_sum}
            exec_nbrs = repo.expand_entity_neighbors(conn, domain_id, ["doc-pub-1"], top_k=10)
            assert {"doc-pub-2", "doc-secret"} == {n.doc_id for n in exec_nbrs}

        # <60s purge removes doc-pub-1 across doc_chunks, doc_summaries, doc_entities, doc_edges
        t0 = time.perf_counter()
        with mgr.scoped_transaction(ingest_a) as conn:
            purge_counts = repo.purge_domain_artifacts(conn, domain_id, doc_id="doc-pub-1")
        purge_elapsed_s = time.perf_counter() - t0
        assert purge_elapsed_s < 60.0
        assert purge_counts["doc_chunks"] == 2
        assert purge_counts["doc_summaries"] == 1
        assert purge_counts["doc_entities"] == 1
        assert purge_counts["doc_edges"] == 2

        # Canary: tenant_b data completely untouched by tenant_a purge
        with mgr.scoped_transaction(pub_b) as conn:
            tb_hits = repo.search_docs_by_summary_vec(conn, domain_id, vec_target, top_k=10)
            assert [h.doc_id for h in tb_hits] == ["doc-tb-1"]
    finally:
        with psycopg.connect(settings.db_admin_url) as adm:
            for tbl in (
                "doc_edges",
                "doc_entities",
                "doc_summaries",
                "doc_chunk_lexical",
                "doc_term_stats",
                "doc_corpus_stats",
                "doc_chunks",
                "embedding_spaces",
                "domain_packs",
            ):
                adm.execute(
                    f"DELETE FROM {tbl} WHERE tenant_id = ANY(%s) AND domain_id = %s;",
                    ([tenant_a, tenant_b], domain_id),
                )
            adm.commit()


@pytest.mark.postgres
def test_expand_entity_neighbors_suppresses_high_df_megahub_and_preserves_rls() -> None:
    """Suppresses df>120 mega-hub noise in implicit expansion while keeping rare shared entities."""
    settings = ScoutSettings()
    run_alembic_upgrade(settings.db_admin_url)
    tenant_id = uuid4()
    domain_id = f"test_v2_hub_{uuid4().hex[:10]}"
    ingest_p = _make_principal(
        tenant_id=tenant_id, scopes=["system:connector_ingest"], user_id="ing_hub"
    )
    pub_p = _make_principal(tenant_id=tenant_id, scopes=["public_eng"], user_id="pub_hub")
    mgr = RLSConnectionManager(settings.db_app_url)
    repo = PostgresRLSRepository()
    vec = _unit_vec(768, 3)

    try:
        with psycopg.connect(settings.db_admin_url) as adm:
            adm.execute("SELECT set_config('app.tenant_id', %s, true);", (str(tenant_id),))
            adm.execute(
                """
                INSERT INTO domain_packs (
                    tenant_id, domain_id, display_name, lora_adapter_id,
                    primary_truth_source, freshness_half_life_days, config_json
                )
                VALUES (%s, %s, %s, %s, 'document', 365, '{}'::jsonb)
                ON CONFLICT (tenant_id, domain_id) DO NOTHING;
                """,
                (tenant_id, domain_id, "MegaHub Test", f"adapter_{domain_id}"),
            )
            adm.commit()

        with mgr.scoped_transaction(ingest_p) as conn:
            docs = ["doc-seed", "doc-rare"] + [f"doc-hub-{i:03d}" for i in range(125)]
            chunks = [
                DocChunkRecord(
                    chunk_id=uuid4(),
                    tenant_id=tenant_id,
                    domain_id=domain_id,
                    doc_id=did,
                    doc_title=f"Title {did}",
                    source_uri=f"bench://slack/{did}",
                    market_scope=DocumentScope.ENTERPRISE_DOC,
                    published_date=None,
                    authority_weight=1.0,
                    section_heading="Main",
                    contextual_header=f"[{did}]",
                    verbatim_content=f"Body for {did}",
                    metadata_json={},
                    allowed_scopes=["public_eng"],
                    embedding=vec,
                )
                for did in docs
            ]
            repo.upsert_doc_chunks_copy_batch(conn, chunks)
            for did in docs:
                conn.execute(
                    """
                    INSERT INTO doc_entities (
                        tenant_id, domain_id, doc_id, entity_norm, entity_kind,
                        mention_count, acl_allow_principals
                    )
                    VALUES (%s, %s, %s, 'mega_hub_user', 'handle', 3, %s)
                    ON CONFLICT DO NOTHING;
                    """,
                    (tenant_id, domain_id, did, ["public_eng"]),
                )
            for did in ("doc-seed", "doc-rare"):
                conn.execute(
                    """
                    INSERT INTO doc_entities (
                        tenant_id, domain_id, doc_id, entity_norm, entity_kind,
                        mention_count, acl_allow_principals
                    )
                    VALUES (%s, %s, %s, 'ENG-9912', 'ticket_or_pr', 2, %s)
                    ON CONFLICT DO NOTHING;
                    """,
                    (tenant_id, domain_id, did, ["public_eng"]),
                )

        with mgr.scoped_transaction(pub_p) as conn:
            hits = repo.expand_entity_neighbors(conn, domain_id, ["doc-seed"], top_k=10)
            hit_ids = [h.doc_id for h in hits]
            assert hit_ids == ["doc-rare"]
    finally:
        with psycopg.connect(settings.db_admin_url) as adm:
            for tbl in ("doc_entities", "doc_chunk_lexical", "doc_chunks", "domain_packs"):
                adm.execute(
                    f"DELETE FROM {tbl} WHERE tenant_id = %s AND domain_id = %s;",
                    (tenant_id, domain_id),
                )
            adm.commit()
