"""Regression tests for streaming TeacherDistiller, Obsoletes DPO & enterprise_rag_bench."""

from __future__ import annotations

import dataclasses
import math
import re
import uuid
from datetime import date
from pathlib import Path
from unittest.mock import patch

import psycopg
import pytest

from context_scout.ast_engine.deterministic_slicer import DeterministicSlicer
from context_scout.config import ScoutSettings
from context_scout.db.repositories import (
    DocChunkRecord,
    PostgresRLSRepository,
    deterministic_doc_chunk_uuid,
)
from context_scout.db.session import RLSConnectionManager
from context_scout.evals.enterprise_rag_bench.bulk_loader import (
    BenchTargetGuardError,
    DiskEmbeddingCache,
    bulk_ingest_chunks_isolated,
    validate_isolated_bench_target,
)
from context_scout.evals.enterprise_rag_bench.chat_aware_chunker import (
    BenchRawDocument,
    chunk_enterprise_document,
)
from context_scout.evals.enterprise_rag_bench.evaluator import (
    BenchQueryCase,
    compute_cohens_kappa,
    evaluate_layer_a_retrieval,
)
from context_scout.evals.enterprise_rag_bench.exact_knn_oracle import (
    evaluate_hnsw_vs_exact_knn,
)
from context_scout.evals.enterprise_rag_bench.split_manifest import (
    build_acl_negative_queries,
    build_stratified_dev_test_split,
)
from context_scout.schemas.contracts import (
    DEFAULT_TENANT_ID,
    DocCitationSpan,
    DocumentScope,
    DomainKnowledgeBrief,
    PrincipalContext,
    RoleType,
)
from context_scout.security.pre_index_scrubber import PreIndexScrubber
from context_scout.tuning.distiller_pkg.doc_distiller import (
    mutate_research_example_counterfactually,
)
from context_scout.tuning.distiller_pkg.dpo_miner import (
    IetfRfcDocument,
    IetfRfcObsoletesMiner,
)
from context_scout.tuning.teacher_distiller import TeacherDistiller

REPO_ROOT = Path(__file__).resolve().parents[1]


def _unit_vec(dim: int, hot_idx: int) -> list[float]:
    vec = [0.001] * dim
    vec[hot_idx % dim] = 1.0
    norm = math.sqrt(sum(v * v for v in vec))
    return [v / norm for v in vec]


def _bootstrap_domain(db_admin_url: str, tenant_id: uuid.UUID, domain_id: str) -> None:
    with psycopg.connect(db_admin_url) as conn:
        conn.execute("SELECT set_config('app.tenant_id', %s, true);", (str(tenant_id),))
        conn.execute(
            """
            INSERT INTO domain_packs (
                tenant_id, domain_id, display_name, lora_adapter_id,
                primary_truth_source, freshness_half_life_days, config_json
            )
            VALUES (%s, %s, %s, %s, 'document', 365, '{}'::jsonb)
            ON CONFLICT (tenant_id, domain_id) DO NOTHING;
            """,
            (tenant_id, domain_id, domain_id, f"adapter_{domain_id}"),
        )
        conn.commit()


def _cleanup_tenant(db_admin_url: str, tenant_id: uuid.UUID) -> None:
    with psycopg.connect(db_admin_url) as conn:
        conn.execute("SELECT set_config('app.tenant_id', %s, true);", (str(tenant_id),))
        conn.execute("DELETE FROM doc_chunks WHERE tenant_id = %s;", (tenant_id,))
        conn.execute("DELETE FROM domain_packs WHERE tenant_id = %s;", (tenant_id,))
        conn.commit()


@pytest.mark.postgres
def test_teacher_distiller_streaming_and_lazy_twin_pg17() -> None:
    """ECS-234: iter_doc_chunks_streaming keyset-streams without SELECT * or eager twin load."""
    settings = ScoutSettings()
    tenant_id = uuid.uuid4()
    domain_id = f"eval_stream_{uuid.uuid4().hex[:8]}"
    _bootstrap_domain(settings.db_admin_url, tenant_id, domain_id)
    mgr = RLSConnectionManager(settings.db_app_url, use_pool=False)
    pg_repo = PostgresRLSRepository()
    ingest_p = PrincipalContext(
        user_id="stream_ingest",
        role=RoleType.ENGINEER,
        allowed_scopes=["public_docs", "system:connector_ingest"],
        tenant_id=tenant_id,
    )
    try:
        records: list[DocChunkRecord] = []
        for doc_idx in range(3):
            for ord_idx in range(4):
                records.append(
                    DocChunkRecord(
                        chunk_id=deterministic_doc_chunk_uuid(
                            tenant_id, domain_id, f"doc_{doc_idx:02d}", ord_idx
                        ),
                        tenant_id=tenant_id,
                        domain_id=domain_id,
                        doc_id=f"doc_{doc_idx:02d}",
                        doc_title=f"Doc {doc_idx}",
                        source_uri=f"doc://test/{doc_idx}",
                        market_scope=DocumentScope.ENTERPRISE_DOC,
                        published_date=date(2026, 11, 1),
                        authority_weight=1.0,
                        section_heading=f"Section {ord_idx}",
                        contextual_header=f"[doc_{doc_idx}]",
                        verbatim_content=f"Streaming body doc={doc_idx} ord={ord_idx}.",
                        metadata_json={},
                        allowed_scopes=["public_docs"],
                        embedding=_unit_vec(768, doc_idx * 10 + ord_idx),
                        source_type="enterprise_doc",
                        chunk_ordinal=ord_idx,
                    )
                )
        with mgr.scoped_transaction(ingest_p, enable_hnsw_iterative_scan=False) as conn:
            pg_repo.upsert_doc_chunks_copy_batch(conn, records)

        with patch.object(
            TeacherDistiller,
            "get_in_memory_twin_repo",
            side_effect=AssertionError("get_in_memory_twin_repo must not be called!"),
        ):
            distiller = TeacherDistiller(
                settings=settings,
                research_domain_id="enterprise_docs_scout",
                tenant_id=tenant_id,
                hydrate_twin_on_init=False,
                scrubber=PreIndexScrubber(use_gitleaks_cli=False),
            )
            streamed = list(
                distiller.iter_doc_chunks_streaming(
                    domain_id=domain_id,
                    max_chunks_per_doc=2,
                    batch_size=2,
                    principal=ingest_p,
                )
            )
        assert len(streamed) == 6
        assert [(c.doc_id, c.chunk_ordinal) for c in streamed] == [
            ("doc_00", 0),
            ("doc_00", 1),
            ("doc_01", 0),
            ("doc_01", 1),
            ("doc_02", 0),
            ("doc_02", 1),
        ]
    finally:
        _cleanup_tenant(settings.db_admin_url, tenant_id)


def test_counterfactual_entity_mutation_preserves_verbatim_citation() -> None:
    """Counterfactual SFT mutates entities identically in chunk and brief while passing VAL-02."""
    chunk = DocChunkRecord(
        chunk_id=uuid.uuid4(),
        tenant_id=DEFAULT_TENANT_ID,
        domain_id="enterprise_docs_scout",
        doc_id="runbook_redis",
        doc_title="Redis Failover Runbook",
        source_uri="runbook://redis",
        market_scope=DocumentScope.ENTERPRISE_DOC,
        published_date=date(2026, 10, 1),
        authority_weight=1.0,
        section_heading="Ports & SLA",
        contextual_header="[runbook | Redis]",
        verbatim_content=(
            "Primary cluster listens on port 6379 under v2.4.1 with 99.95% availability SLA."
        ),
        metadata_json={},
        allowed_scopes=["public_docs"],
        embedding=_unit_vec(768, 1),
        chunk_ordinal=0,
    )
    brief = DomainKnowledgeBrief(
        domain_id="enterprise_docs_scout",
        brief_title="Redis Failover Summary",
        executive_summary=(
            "Primary cluster listens on port 6379 under v2.4.1 with 99.95% availability SLA."
        ),
        core_findings_and_rules=["Port 6379 on v2.4.1 targets 99.95% availability SLA."],
        domain_constraints_and_caveats=["Applies to primary cluster."],
        known_risks_and_failure_modes=["Port mismatch causes connection refusal."],
        sufficiency_verdict="sufficient",
        completeness_ratio=1.0,
        verified_citations=[
            DocCitationSpan(
                chunk_id=str(chunk.chunk_id),
                doc_id=chunk.doc_id,
                doc_title=chunk.doc_title,
                source_uri=chunk.source_uri,
                section_heading=chunk.section_heading,
                verbatim_quote=(
                    "Primary cluster listens on port 6379 under v2.4.1 "
                    "with 99.95% availability SLA."
                ),
            )
        ],
    )
    mut_chunk, mut_brief, replacements = mutate_research_example_counterfactually(
        chunk, brief, seed=7
    )
    assert replacements, "Expected deterministic entity substitutions"
    assert "6379" not in mut_chunk.verbatim_content
    assert "6379" not in mut_brief.verified_citations[0].verbatim_quote
    slicer = DeterministicSlicer()
    res = slicer.verify_doc_citation(mut_brief.verified_citations[0], mut_chunk.verbatim_content)
    assert res.is_valid is True


def test_ietf_rfc_obsoletes_miner_ignores_updates_headers() -> None:
    """IETF RFC miner emits DPO pairs ONLY from Obsoletes: and strictly ignores Updates:."""
    rfc_old = IetfRfcDocument(
        rfc_number=5246,
        title="The Transport Layer Security (TLS) Protocol Version 1.2",
        published_year=2008,
        obsoletes=(),
        updates=(),
        abstract="Specifies TLS Version 1.2.",
    )
    rfc_new = IetfRfcDocument(
        rfc_number=8446,
        title="The Transport Layer Security (TLS) Protocol Version 1.3",
        published_year=2018,
        obsoletes=(5246,),
        updates=(),
        abstract="Specifies TLS Version 1.3, obsoleting RFC 5246.",
    )
    rfc_amend_only = IetfRfcDocument(
        rfc_number=6818,
        title="Updates to the Internet X.509 Public Key Infrastructure",
        published_year=2013,
        obsoletes=(),
        updates=(5280,),
        abstract="Updates RFC 5280 without obsoleting it.",
    )
    rfc_5280 = IetfRfcDocument(
        rfc_number=5280,
        title="Internet X.509 Public Key Infrastructure Certificate Profile",
        published_year=2008,
        obsoletes=(),
        updates=(),
        abstract="Base X.509 certificate profile.",
    )
    miner = IetfRfcObsoletesMiner(scrubber=PreIndexScrubber(use_gitleaks_cli=False))
    pairs = miner.mine_obsoletes_pairs([rfc_old, rfc_new, rfc_amend_only, rfc_5280])
    assert len(pairs) == 1
    assert "8446" in pairs[0]["chosen"]
    assert "5246" in pairs[0]["rejected"]
    assert pairs[0]["metadata"]["dpo_source"] == "ietf_rfc_obsoletes"
    assert all("6818" not in p["chosen"] and "5280" not in p["rejected"] for p in pairs)


def test_split_manifest_and_acl_negative_queries() -> None:
    """Stratified 30/70 dev/test split locks SHA-256 and produces ACL-denied negative queries."""
    questions = [
        {
            "query_id": f"q_{i:03d}",
            "category": f"cat_{i % 10}",
            "query": f"Question {i}?",
            "gold_doc_ids": [f"doc_{i:03d}"],
        }
        for i in range(500)
    ]
    manifest = build_stratified_dev_test_split(questions, dev_ratio=0.30, seed=42)
    assert len(manifest.dev_ids) == 150
    assert len(manifest.test_ids) == 350
    assert not set(manifest.dev_ids).intersection(manifest.test_ids)
    manifest_2 = build_stratified_dev_test_split(questions, dev_ratio=0.30, seed=42)
    assert manifest.manifest_sha256 == manifest_2.manifest_sha256

    neg = build_acl_negative_queries(
        [
            {
                "query_id": "q_sec",
                "query": "What is the exec bonus pool?",
                "doc_id": "doc_exec_1",
                "required_scope": "exec_restricted",
            }
        ],
        caller_scopes=["public_eng"],
    )
    assert len(neg) == 1
    assert neg[0].expected_abstain is True
    assert neg[0].forbidden_doc_ids == ("doc_exec_1",)


def test_chat_aware_chunker_source_formats() -> None:
    """Chunker preserves chat speaker/timestamp turns and assigns sequential chunk_ordinal."""
    tenant_id = uuid.uuid4()
    slack_doc = BenchRawDocument(
        doc_id="slack_thread_1",
        source_type="slack",
        title="#ops-incident",
        source_uri="slack://ops-incident/1",
        content="\n".join(
            f"[2026-11-01T10:{i:02d}:00Z] @alice: Step {i} diagnostic payload " + ("x" * 120)
            for i in range(20)
        ),
        allowed_scopes=["public_eng"],
    )
    chunks = chunk_enterprise_document(
        slack_doc, tenant_id=tenant_id, domain_id="eval_bench_test", max_chars=700
    )
    assert len(chunks) >= 2
    assert [c.chunk_ordinal for c in chunks] == list(range(len(chunks)))
    assert all(c.source_type == "slack" for c in chunks)
    assert all("@alice:" in c.verbatim_content for c in chunks)
    assert chunks[0].chunk_id == deterministic_doc_chunk_uuid(
        tenant_id, "eval_bench_test", "slack_thread_1", 0
    )


@pytest.mark.postgres
def test_isolated_bench_harness_oracle_cache_and_layer_a_pg17(tmp_path: Path) -> None:
    """End-to-end mini-slice on PG17: DB guard, sha256 disk cache, kNN oracle >=0.98, Layer A."""
    settings = ScoutSettings()
    with pytest.raises(BenchTargetGuardError):
        validate_isolated_bench_target(
            db_url=settings.db_app_url,
            tenant_id=DEFAULT_TENANT_ID,
            domain_id="enterprise_docs_scout",
            allow_ephemeral_test_domain=False,
        )

    with psycopg.connect(settings.db_admin_url) as conn:
        baseline_before = conn.execute(
            "SELECT COUNT(*) FROM doc_chunks WHERE tenant_id = %s;", (DEFAULT_TENANT_ID,)
        ).fetchone()
    assert baseline_before is not None

    tenant_id = uuid.uuid4()
    domain_id = f"eval_bench_{uuid.uuid4().hex[:8]}"
    _bootstrap_domain(settings.db_admin_url, tenant_id, domain_id)
    cache = DiskEmbeddingCache(cache_dir=tmp_path / "emb_cache", dim=768)
    mgr = RLSConnectionManager(settings.db_app_url, use_pool=False)
    pg_repo = PostgresRLSRepository()

    try:
        docs = [
            BenchRawDocument(
                doc_id=f"bench_doc_{i:02d}",
                source_type="confluence" if i % 2 == 0 else "slack",
                title=f"Service Runbook {i}",
                source_uri=f"bench://doc/{i}",
                content=(
                    f"Runbook {i} specifies port {6400 + i} and codename Kestrel-{i} for failover."
                ),
                allowed_scopes=["public_eng"] if i < 18 else ["exec_restricted"],
            )
            for i in range(20)
        ]
        all_chunks: list[DocChunkRecord] = []
        for d in docs:
            all_chunks.extend(
                chunk_enterprise_document(d, tenant_id=tenant_id, domain_id=domain_id)
            )

        embed_calls = 0

        def _fake_embed_fn(texts: list[str]) -> list[list[float]]:
            nonlocal embed_calls
            embed_calls += len(texts)
            return [_unit_vec(768, sum(ord(ch) for ch in t) % 700) for t in texts]

        vecs_first = cache.embed_with_cache(all_chunks, embed_fn=_fake_embed_fn)
        assert embed_calls == len(all_chunks)
        vecs_second = cache.embed_with_cache(all_chunks, embed_fn=_fake_embed_fn)
        assert embed_calls == len(all_chunks), "Second pass must achieve 100% disk cache hit rate"
        assert len(vecs_first) == len(vecs_second) == len(all_chunks)

        hydrated = [
            dataclasses.replace(c, embedding=v) for c, v in zip(all_chunks, vecs_first, strict=True)
        ]
        ingest_p = PrincipalContext(
            user_id="bench_ingest",
            role=RoleType.ENGINEER,
            allowed_scopes=["public_eng", "exec_restricted", "system:connector_ingest"],
            tenant_id=tenant_id,
        )
        inserted = bulk_ingest_chunks_isolated(
            db_url=settings.db_app_url,
            tenant_id=tenant_id,
            domain_id=domain_id,
            chunks=hydrated,
            principal=ingest_p,
            allow_ephemeral_test_domain=True,
        )
        assert inserted == len(hydrated)

        query_p = PrincipalContext(
            user_id="bench_eval",
            role=RoleType.ENGINEER,
            allowed_scopes=["public_eng"],
            tenant_id=tenant_id,
        )
        oracle_res = evaluate_hnsw_vs_exact_knn(
            conn_mgr=mgr,
            principal=query_p,
            domain_id=domain_id,
            query_vectors=[hydrated[0].embedding, hydrated[3].embedding],
            top_k=10,
        )
        assert oracle_res.recall_at_k >= 0.98

        eval_cases = [
            BenchQueryCase(
                query_id="q_pos_0",
                category="Completeness",
                query="What port and codename does Runbook 0 use?",
                gold_doc_ids=("bench_doc_00",),
                query_embedding=hydrated[0].embedding,
            ),
            BenchQueryCase(
                query_id="q_neg_acl",
                category="ACL Negative",
                query="What port does Runbook 19 use?",
                gold_doc_ids=(),
                forbidden_doc_ids=("bench_doc_19",),
                expected_abstain=True,
                query_embedding=hydrated[19].embedding,
            ),
        ]
        layer_a = evaluate_layer_a_retrieval(
            conn_mgr=mgr,
            pg_repo=pg_repo,
            principal=query_p,
            domain_id=domain_id,
            cases=eval_cases,
        )
        assert layer_a.cross_tenant_or_acl_leaks == 0
        assert layer_a.doc_recall_at_10 is not None and layer_a.doc_recall_at_10 >= 0.99
        assert layer_a.abstention_recall >= 0.99
        assert compute_cohens_kappa([1, 1, 0, 0], [1, 1, 0, 0]) == 1.0
    finally:
        _cleanup_tenant(settings.db_admin_url, tenant_id)

    with psycopg.connect(settings.db_admin_url) as conn:
        baseline_after = conn.execute(
            "SELECT COUNT(*) FROM doc_chunks WHERE tenant_id = %s;", (DEFAULT_TENANT_ID,)
        ).fetchone()
    assert baseline_after == baseline_before


def test_hf_parquet_manifest_stratified_sampling_and_test_guard(tmp_path: Path) -> None:
    """Parquet loader locks 30/70 split, samples stratified docs, and blocks test on subset."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    from context_scout.evals.enterprise_rag_bench.hf_runner import (
        load_and_lock_questions,
        run_oracle_and_layer_a,
        select_doc_ids_for_scale,
    )

    q_path = tmp_path / "questions.parquet"
    d_path = tmp_path / "documents.parquet"
    q_table = pa.table(
        {
            "question_id": [f"q_{i:03d}" for i in range(20)],
            "question_type": ["Basic" if i % 2 == 0 else "Info Not Found" for i in range(20)],
            "question": [f"Question {i}?" for i in range(20)],
            "expected_doc_ids": [[f"dsid_{i:03d}"] if i % 2 == 0 else [] for i in range(20)],
            "gold_answer": [f"Answer {i}" for i in range(20)],
            "answer_facts": [[f"fact_{i}"] for i in range(20)],
        }
    )
    pq.write_table(q_table, q_path)

    d_table = pa.table(
        {
            "doc_id": [f"dsid_{i:03d}" for i in range(100)],
            "source_type": ["slack" if i < 60 else "confluence" for i in range(100)],
            "title": [f"Doc {i}" for i in range(100)],
            "content": [f"Body {i}" for i in range(100)],
        }
    )
    pq.write_table(d_table, d_path)

    qs, manifest = load_and_lock_questions(q_path, tmp_path / "lock.json")
    assert len(qs) == 20
    assert len(manifest.dev_ids) == 6
    assert len(manifest.test_ids) == 14

    gold_ids = {did for q in qs for did in q.gold_doc_ids}
    selected, restricted = select_doc_ids_for_scale(
        d_path, all_gold_doc_ids=gold_ids, target_docs=50, restricted_count=5
    )
    assert selected is not None
    assert len(selected) == 50
    assert gold_ids.issubset(selected)
    assert len(restricted) == 5 and restricted.issubset(selected)

    with pytest.raises(ValueError, match="held-out 'test' split"):
        run_oracle_and_layer_a(
            bench_app_url="postgresql://scout_app_user:scout_app_pw@127.0.0.1:54330/context_scout_bench",
            cache_dir=tmp_path,
            scale="50k",
            split="test",
        )


def test_core_src_and_sql_are_benchmark_blind() -> None:
    """Permanent neutrality guard: zero benchmark identifiers in core src/ or sql/."""
    forbidden = re.compile(
        r"(enterpriserag|redwood_inference|dsid_|legalbench|brightretrieval)",
        re.IGNORECASE,
    )
    violations: list[str] = []
    for root_dir in (REPO_ROOT / "src", REPO_ROOT / "sql"):
        for path in sorted(root_dir.rglob("*")):
            if not path.is_file() or path.suffix not in {".py", ".sql"}:
                continue
            rel = path.relative_to(REPO_ROOT).as_posix()
            if rel.startswith("src/context_scout/evals/"):
                continue
            text = path.read_text(encoding="utf-8", errors="ignore")
            m = forbidden.search(text)
            if m:
                violations.append(f"{rel}: matched {m.group(0)!r}")
    assert not violations, f"Benchmark contamination in core code: {violations}"


def test_ecs_245_exact_knn_oracle_raises_local_timeout_only_for_brute_force_scan() -> None:
    """ECS-245: exact-kNN oracle keeps HNSW under session timeout and sets 180s for seq scan."""
    from contextlib import contextmanager
    from types import SimpleNamespace
    from typing import Any

    from context_scout.evals.enterprise_rag_bench.exact_knn_oracle import (
        evaluate_hnsw_vs_exact_knn,
    )

    executed_sql: list[str] = []

    class _FakeResult:
        def __init__(self, rows: list[tuple[str]]) -> None:
            self._rows = rows

        def fetchall(self) -> list[tuple[str]]:
            return self._rows

    class _FakeConn:
        def execute(self, sql: str, params: object = None) -> _FakeResult:
            executed_sql.append(" ".join(sql.split()))
            if "SELECT chunk_id" in sql:
                return _FakeResult([("00000000-0000-0000-0000-000000000001",)])
            return _FakeResult([])

    class _FakeMgr:
        @contextmanager
        def scoped_transaction(
            self, principal: PrincipalContext, enable_hnsw_iterative_scan: bool = True
        ) -> Any:
            yield _FakeConn()

    principal = PrincipalContext(
        user_id="u1",
        role=RoleType.ENGINEER,
        allowed_scopes=["public_eng"],
        tenant_id=uuid.uuid4(),
    )
    rep = evaluate_hnsw_vs_exact_knn(
        conn_mgr=_FakeMgr(),  # type: ignore[arg-type]
        principal=principal,
        domain_id="bench_redwood_512k",
        query_vectors=[[0.1] * 4],
        top_k=5,
    )
    assert rep.recall_at_k == 1.0
    assert any("SET LOCAL statement_timeout = '180s'" in s for s in executed_sql)
    idx_hnsw = next(i for i, s in enumerate(executed_sql) if "SELECT chunk_id" in s)
    idx_timeout = next(
        i for i, s in enumerate(executed_sql) if "SET LOCAL statement_timeout = '180s'" in s
    )
    idx_seq_off = next(i for i, s in enumerate(executed_sql) if "enable_indexscan = off" in s)
    assert idx_hnsw < idx_timeout < idx_seq_off
    assert SimpleNamespace(queries=rep.queries_evaluated).queries == 1


def test_ecs_246_ingest_resume_noop_preserves_summary_and_skips_valid_hnsw_drop(
    tmp_path: Path,
) -> None:
    """ECS-246: 0-doc resume preserves ingest_summary_*.json and does not drop a valid HNSW."""
    import json
    from unittest.mock import MagicMock

    import pyarrow as pa
    import pyarrow.parquet as pq

    from context_scout.evals.enterprise_rag_bench import hf_runner

    q_path = tmp_path / "questions.parquet"
    d_path = tmp_path / "documents.parquet"
    pq.write_table(
        pa.table(
            {
                "question_id": ["q_0"],
                "question_type": ["Basic"],
                "question": ["What is X?"],
                "expected_doc_ids": [["dsid_0"]],
                "gold_answer": ["X is Y"],
                "answer_facts": [["Y"]],
            }
        ),
        q_path,
    )
    pq.write_table(
        pa.table(
            {
                "doc_id": ["dsid_0"],
                "source_type": ["slack"],
                "title": ["Doc 0"],
                "content": ["X is Y"],
            }
        ),
        d_path,
    )
    summary_path = tmp_path / "ingest_summary_1k.json"
    orig_summary = {
        "scale": "1k",
        "domain_id": "bench_redwood_1k",
        "docs_ingested": 1000,
        "chunks_ingested": 4200,
        "cache_hits": 0,
        "cache_misses": 4200,
        "hnsw_build_seconds": 12.5,
        "total_elapsed_seconds": 99.0,
    }
    summary_path.write_text(json.dumps(orig_summary), encoding="utf-8")

    executed: list[str] = []

    class _FakePgConn:
        def __enter__(self) -> _FakePgConn:
            return self

        def __exit__(self, *args: object) -> None:
            return None

        def execute(self, sql: str, params: object = None) -> MagicMock:
            executed.append(sql)
            m = MagicMock()
            m.fetchall.return_value = [("dsid_0",)]
            return m

    with (
        patch.object(hf_runner, "download_enterprise_rag_bench", return_value=(q_path, d_path)),
        patch.object(hf_runner, "run_alembic_upgrade"),
        patch.object(hf_runner, "_ensure_bench_domain"),
        patch.object(hf_runner, "_check_hnsw_768_index_state", return_value=(True, True)),
        patch("psycopg.connect", return_value=_FakePgConn()),
    ):
        res = hf_runner.ingest_enterprise_rag_bench(
            bench_admin_url="postgresql://postgres:pw@127.0.0.1:54330/context_scout_bench",
            bench_app_url="postgresql://scout_app_user:pw@127.0.0.1:54330/context_scout_bench",
            cache_dir=tmp_path,
            scale="1k",
            reset_domain=False,
            resume=True,
        )

    assert res["resumed_noop"] is True
    assert res["docs_ingested"] == 1000
    assert json.loads(summary_path.read_text(encoding="utf-8")) == orig_summary
    assert not any("DROP INDEX" in s or "CREATE INDEX" in s for s in executed)


def test_ecs_247_count_visible_doc_chunks_max_scan_rows_live_pg17() -> None:
    """ECS-247: count_visible_doc_chunks(max_scan_rows=...) bounds PG17 scan under FORCE RLS."""
    from context_scout.agents.preflight_gate import BoundGraphRepository
    from context_scout.mcp_servers.common import PostgresScoutGraphAdapter

    settings = ScoutSettings()
    tenant_id = uuid.uuid4()
    domain_id = f"ecs247_{uuid.uuid4().hex[:8]}"
    principal = PrincipalContext(
        user_id="ecs247_user",
        role=RoleType.ENGINEER,
        allowed_scopes=["public_eng", "system:connector_ingest"],
        tenant_id=tenant_id,
    )
    repo = PostgresRLSRepository()
    _bootstrap_domain(settings.db_admin_url, tenant_id, domain_id)
    try:
        with RLSConnectionManager(settings.db_app_url, use_pool=False) as mgr:
            with mgr.scoped_transaction(principal) as conn:
                for i in range(8):
                    repo.insert_doc_chunk(
                        conn,
                        DocChunkRecord(
                            chunk_id=deterministic_doc_chunk_uuid(
                                tenant_id, domain_id, f"d_{i}", 0
                            ),
                            tenant_id=tenant_id,
                            domain_id=domain_id,
                            doc_id=f"d_{i}",
                            doc_title=f"Doc {i}",
                            source_uri=f"bench://doc/{i}",
                            market_scope=DocumentScope.ENTERPRISE_DOC,
                            published_date=date(2026, 1, 1),
                            authority_weight=1.0,
                            section_heading="Body",
                            contextual_header=f"Doc {i}",
                            verbatim_content=f"Content row {i} for bounded count test.",
                            metadata_json={},
                            allowed_scopes=["public_eng"],
                            embedding=[0.01] * 768,
                            source_type="enterprise_doc",
                            chunk_ordinal=0,
                        ),
                    )
            adapter = PostgresScoutGraphAdapter(mgr, settings=settings)
            assert adapter.count_visible_doc_chunks(principal, domain_id) == (8, 0)
            assert adapter.count_visible_doc_chunks(principal, domain_id, max_scan_rows=5) == (
                5,
                0,
            )
            bound = BoundGraphRepository(adapter)
            assert bound.count_visible_doc_chunks(principal, domain_id, max_scan_rows=5) == (5, 0)
    finally:
        _cleanup_tenant(settings.db_admin_url, tenant_id)


def test_ecs_248_layer_b_extracts_brief_rules_and_honors_pack_is_abstention(
    tmp_path: Path,
) -> None:
    """ECS-248: Layer B scores DomainKnowledgeBrief rules & honors pack.is_abstention."""
    import json
    from unittest.mock import MagicMock

    import pyarrow as pa
    import pyarrow.parquet as pq

    from context_scout.evals.enterprise_rag_bench import hf_runner
    from context_scout.schemas.contracts import (
        DocCitationSpan,
        DomainKnowledgeBrief,
        ImplementationContextPack,
        InsufficientContextDiagnostic,
        PreFlightValidationReport,
    )

    q_path = tmp_path / "questions.parquet"
    d_path = tmp_path / "documents.parquet"
    pq.write_table(
        pa.table(
            {
                "question_id": ["q_abstain", "q_grounded"],
                "question_type": ["Basic", "Basic"],
                "question": ["Q1?", "Q2?"],
                "expected_doc_ids": [["d1"], ["d2"]],
                "gold_answer": ["A1", "Retention is 90 days"],
                "answer_facts": [["A1"], ["90 days"]],
            }
        ),
        q_path,
    )
    pq.write_table(
        pa.table({"doc_id": ["d1"], "source_type": ["slack"], "title": ["T"], "content": ["C"]}),
        d_path,
    )
    hf_runner.load_and_lock_questions(q_path, tmp_path / "split_manifest_30_70.json")
    manifest = json.loads((tmp_path / "split_manifest_30_70.json").read_text(encoding="utf-8"))
    manifest["dev_ids"] = ["q_abstain", "q_grounded"]
    (tmp_path / "split_manifest_30_70.json").write_text(json.dumps(manifest), encoding="utf-8")

    preflight = PreFlightValidationReport(
        passed=True,
        normalized_rrf_score=0.9,
        citations_verified_100_pct=True,
    )
    pack_abstain = InsufficientContextDiagnostic(
        trace_id=str(uuid.uuid4()),
        domain_id="bench_redwood_1k",
        reason="Insufficient context",
        missing_symbols=[],
        partial_candidate_files=[],
        paid_tokens_spent=0,
    )
    cit = DocCitationSpan(
        chunk_id=str(uuid.uuid4()),
        doc_id="d2",
        doc_title="Retention Policy",
        source_uri="bench://slack/d2",
        section_heading="Policy",
        verbatim_quote="Logs expire automatically.",
    )
    pack_grounded = ImplementationContextPack(
        trace_id=str(uuid.uuid4()),
        domain_id="bench_redwood_1k",
        user_task="Q2?",
        architectural_execution_plan=["Apply 90 days TTL."],
        is_abstention=False,
        local_tokens_consumed=10,
        pack_token_count=50,
        supporting_doc_citations=[cit],
        domain_knowledge_brief=DomainKnowledgeBrief(
            brief_title="Retention",
            domain_id="bench_redwood_1k",
            executive_summary="See policy rules.",
            formal_expression_or_rule="TTL = 90 days",
            core_findings_and_rules=["Retention window is 90 days."],
            domain_constraints_and_caveats=["Applies to production logs."],
            known_risks_and_failure_modes=["Purge is irreversible after TTL."],
            verified_citations=[cit],
        ),
        preflight_report=preflight,
    )

    fake_wf = MagicMock()
    fake_wf.run.side_effect = [pack_abstain, pack_grounded]

    with (
        patch.object(hf_runner, "download_enterprise_rag_bench", return_value=(q_path, d_path)),
        patch("context_scout.agents.scout_workflow.ScoutWorkflow", return_value=fake_wf),
        patch("context_scout.agents.scout_workflow.LocalGemmaClient"),
    ):
        summary = hf_runner.run_layer_b_live_eval(
            bench_app_url="postgresql://scout_app_user:pw@127.0.0.1:54330/context_scout_bench",
            cache_dir=tmp_path,
            scale="1k",
            split="dev",
        )

    assert summary["queries_evaluated"] == 2
    assert summary["answer_correctness"] == 0.5
    lines = [
        json.loads(line)
        for line in (tmp_path / "reports" / "layer_b_generations_1k_dev.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    assert lines[0]["abstained"] is True and lines[0]["answer_correct"] == 0
    assert lines[1]["abstained"] is False and lines[1]["answer_correct"] == 1
    assert lines[1]["cited_doc_ids"] == ["d2"]
    assert "90 days" in lines[1]["answer_excerpt"]
