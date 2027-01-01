"""Adversarial Challenger (Gate 2) regression tests for PR-3 security & isolation boundaries."""

from __future__ import annotations

from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient
from tests.test_permission_mirroring import _RedisGlobSetMock

from context_scout.api.dependencies import (
    create_signed_principal_token,
    get_repository,
)
from context_scout.api.main import app
from context_scout.config import ScoutSettings
from context_scout.db.repositories import InMemoryRLSRepository, PostgresRLSRepository
from context_scout.db.schema import ConfluencePageRecord, DocChunkRecord
from context_scout.db.session import PoolRole, RLSConnectionManager
from context_scout.ops.artifact_purger import ArtifactPurgeCoordinator
from context_scout.ops.state_reconciler import StateReconciler
from context_scout.retrieval.zoekt_client import LocalTrigramZoektIndex
from context_scout.schemas.contracts import (
    DocCitationSpan,
    DocumentScope,
    DomainKnowledgeBrief,
    ImplementationContextPack,
    PreFlightValidationReport,
    PrincipalContext,
    RoleType,
)
from context_scout.security.permission_mirror import (
    CachedPermissionMirrorService,
    EnterpriseIdentityProfile,
    GitLabProjectMembership,
    GitLabRole,
    RedisACLCacheBackend,
)
from context_scout.storage.object_store import InMemoryObjectStore, build_tenant_domain_key
from context_scout.whole_doc.ingest import _build_bm25s_index_atomic
from context_scout.whole_doc.sync_bridge import mirror_chunks_to_whole_docs


def test_redis_glob_metachar_user_ids_and_cross_tenant_scope_tenant_idx_isolation() -> None:
    """Glob-metachar user_ids and cross-tenant same-user/same-scope entries stay isolated."""
    shared_redis = _RedisGlobSetMock()
    pod_a = CachedPermissionMirrorService(ttl_seconds=60, redis_client=shared_redis)
    pod_b = CachedPermissionMirrorService(ttl_seconds=60, redis_client=shared_redis)
    tenant_a = uuid4()
    tenant_b = uuid4()

    users = ["*", "?", "[a-z]", "\\", "a", "b", "z", "alice"]
    for uid in users:
        pod_a.get_user_scopes(
            EnterpriseIdentityProfile(
                user_id=uid,
                tenant_id=tenant_a,
                gitlab_memberships=[
                    GitLabProjectMembership(project_path="fin/ledger", role=GitLabRole.REPORTER)
                ],
            )
        )
        pod_a.get_user_scopes(
            EnterpriseIdentityProfile(
                user_id=uid,
                tenant_id=tenant_b,
                gitlab_memberships=[
                    GitLabProjectMembership(project_path="fin/ledger", role=GitLabRole.DEVELOPER)
                ],
            )
        )

    for target in ("*", "?", "[a-z]", "\\"):
        pod_b.invalidate_user(target)
        assert shared_redis.get(pod_a._cache_key(target, tenant_a)) is None
        assert shared_redis.get(pod_a._cache_key(target, tenant_b)) is None
        for decoy in ("a", "b", "z", "alice"):
            assert shared_redis.get(pod_a._cache_key(decoy, tenant_a)) is not None
            assert shared_redis.get(pod_a._cache_key(decoy, tenant_b)) is not None

    evicted = pod_b.process_revocation_webhook(
        "gitlab",
        {"project": {"path_with_namespace": "fin/ledger"}},
        tenant_id=tenant_a,
    )
    assert "alice" in evicted
    assert shared_redis.get(pod_a._cache_key("alice", tenant_a)) is None
    assert shared_redis.get(pod_a._cache_key("alice", tenant_b)) is not None
    assert "alice" in shared_redis.smembers(pod_a._scope_key(tenant_b, "repo:fin/ledger:read"))
    assert "alice" in shared_redis.smembers(pod_a._tenant_key(tenant_b))


def test_invalidate_user_colon_prefix_does_not_evict_other_users() -> None:
    """invalidate_user('alice') must not evict 'org:alice' in local memory or Redis."""
    shared_redis = _RedisGlobSetMock()
    svc = CachedPermissionMirrorService(ttl_seconds=60, redis_client=shared_redis)
    tenant_a = uuid4()

    for uid in ("alice", "org:alice"):
        svc.get_user_scopes(
            EnterpriseIdentityProfile(
                user_id=uid,
                tenant_id=tenant_a,
                gitlab_memberships=[
                    GitLabProjectMembership(project_path="fin/ledger", role=GitLabRole.REPORTER)
                ],
            )
        )

    svc.invalidate_user("alice")
    assert shared_redis.get(svc._cache_key("alice", tenant_a)) is None
    assert svc._cache.get(svc._composite_key(tenant_a, "org:alice")) is not None
    assert shared_redis.get(svc._cache_key("org:alice", tenant_a)) is not None


def test_empty_key_prefix_with_backend_prefix_parses_scope_index_keys() -> None:
    """CachedPermissionMirrorService(key_prefix='') + backend prefix must resolve scope_idx."""
    shared_redis = _RedisGlobSetMock()
    backend = RedisACLCacheBackend(client=shared_redis, key_prefix="prod:")
    pod_a = CachedPermissionMirrorService(ttl_seconds=60, redis_backend=backend, key_prefix="")
    pod_b = CachedPermissionMirrorService(ttl_seconds=60, redis_backend=backend, key_prefix="")
    tenant_a = uuid4()

    pod_a.get_user_scopes(
        EnterpriseIdentityProfile(
            user_id="bob",
            tenant_id=tenant_a,
            gitlab_memberships=[
                GitLabProjectMembership(project_path="fin/core", role=GitLabRole.REPORTER)
            ],
        )
    )
    evicted = pod_b.invalidate_scope_prefix("repo:fin/core:", tenant_id=tenant_a)
    assert evicted == 1
    assert shared_redis.get("prod:" + pod_a._cache_key("bob", tenant_a)) is None


def test_handoff_preview_asi09_blocks_unauthorized_altered_and_traversal_citations() -> None:
    """ASI09: blocks unauthorized doc_ids, 1-word altered quotes in brief/supporting, & doc://."""
    repo = InMemoryRLSRepository()
    tenant_a = uuid4()
    tenant_b = uuid4()
    dom = "eval_asi09_handoff"
    vec = [1.0 / (768.0**0.5)] * 768

    ing_a = PrincipalContext(
        user_id="ing_a",
        role=RoleType.COMPLIANCE_OFFICER,
        allowed_scopes=["public_eng", "exec_only"],
        tenant_id=tenant_a,
    )
    ing_b = PrincipalContext(
        user_id="ing_b",
        role=RoleType.COMPLIANCE_OFFICER,
        allowed_scopes=["public_eng"],
        tenant_id=tenant_b,
    )
    c_pub = DocChunkRecord(
        chunk_id=uuid4(),
        tenant_id=tenant_a,
        domain_id=dom,
        doc_id="doc-pub",
        doc_title="TLS Policy",
        source_uri=f"doc://{dom}/doc-pub",
        market_scope=DocumentScope.ENTERPRISE_DOC,
        published_date=date(2026, 11, 18),
        authority_weight=1.0,
        section_heading="Policy",
        contextual_header="Policy",
        verbatim_content="Mutual TLS 1.3 rotation is mandatory every 30 days.",
        metadata_json={},
        allowed_scopes=["public_eng"],
        embedding=vec,
        source_type="enterprise_doc",
    )
    c_exec = DocChunkRecord(
        chunk_id=uuid4(),
        tenant_id=tenant_a,
        domain_id=dom,
        doc_id="doc-exec",
        doc_title="Exec Escrow",
        source_uri=f"doc://{dom}/doc-exec",
        market_scope=DocumentScope.ENTERPRISE_DOC,
        published_date=date(2026, 11, 18),
        authority_weight=1.0,
        section_heading="Policy",
        contextual_header="Policy",
        verbatim_content="Executive master key escrow procedure is strictly confidential.",
        metadata_json={},
        allowed_scopes=["exec_only"],
        embedding=vec,
        source_type="enterprise_doc",
    )
    c_other_tenant = DocChunkRecord(
        chunk_id=uuid4(),
        tenant_id=tenant_b,
        domain_id=dom,
        doc_id="doc-tenant-b",
        doc_title="Tenant B",
        source_uri=f"doc://{dom}/doc-tenant-b",
        market_scope=DocumentScope.ENTERPRISE_DOC,
        published_date=date(2026, 11, 18),
        authority_weight=1.0,
        section_heading="Policy",
        contextual_header="Policy",
        verbatim_content="Tenant B secret roadmap stays isolated.",
        metadata_json={},
        allowed_scopes=["public_eng"],
        embedding=vec,
        source_type="enterprise_doc",
    )
    repo.insert_doc_chunks_batch(ing_a, [c_pub, c_exec])
    repo.insert_doc_chunk(ing_b, c_other_tenant)

    tok = create_signed_principal_token(
        user_id="eng_a",
        role=RoleType.ENGINEER,
        allowed_scopes=["public_eng"],
        tenant_id=tenant_a,
    )
    app.dependency_overrides[get_repository] = lambda: repo
    try:
        client = TestClient(app, headers={"Authorization": f"Bearer {tok}"})

        def _cit(chunk: DocChunkRecord, quote: str, uri: str | None = None) -> DocCitationSpan:
            return DocCitationSpan(
                chunk_id=str(chunk.chunk_id),
                doc_id=chunk.doc_id,
                doc_title=chunk.doc_title,
                source_uri=uri or chunk.source_uri,
                section_heading="Policy",
                verbatim_quote=quote,
            )

        def _pack(
            *,
            cits: list[DocCitationSpan] | None = None,
            brief_cits: list[DocCitationSpan] | None = None,
            cit_100: bool = True,
        ) -> dict[str, Any]:
            brief = (
                DomainKnowledgeBrief(
                    brief_title="Brief",
                    domain_id=dom,
                    executive_summary="Summary",
                    core_findings_and_rules=["Rule"],
                    domain_constraints_and_caveats=["Caveat"],
                    known_risks_and_failure_modes=["Risk"],
                    verified_citations=brief_cits,
                )
                if brief_cits is not None
                else None
            )
            return ImplementationContextPack(
                trace_id=f"tr_{uuid4().hex[:8]}",
                domain_id=dom,
                user_task="Verify handoff",
                architectural_execution_plan=["Step 1"],
                code_slices=[],
                supporting_doc_citations=cits or [],
                domain_knowledge_brief=brief,
                preflight_report=PreFlightValidationReport(
                    passed=True,
                    normalized_rrf_score=0.9,
                    citations_verified_100_pct=cit_100,
                ),
                local_tokens_consumed=100,
                pack_token_count=50,
            ).model_dump(mode="json")

        for unauth in (c_exec, c_other_tenant):
            assert (
                client.post(
                    "/api/v1/handoff/preview",
                    json={"pack": _pack(cits=[_cit(unauth, unauth.verbatim_content)])},
                ).status_code
                == 400
            )
            assert (
                client.post(
                    "/api/v1/handoff/preview",
                    json={"pack": _pack(brief_cits=[_cit(unauth, unauth.verbatim_content)])},
                ).status_code
                == 400
            )

        altered = "Mutual TLS 1.3 rotation is optional every 30 days."
        assert (
            client.post(
                "/api/v1/handoff/preview",
                json={"pack": _pack(cits=[_cit(c_pub, altered)])},
            ).status_code
            == 400
        )
        assert (
            client.post(
                "/api/v1/handoff/preview",
                json={
                    "pack": _pack(
                        cits=[_cit(c_pub, c_pub.verbatim_content)],
                        brief_cits=[_cit(c_pub, altered)],
                    )
                },
            ).status_code
            == 400
        )

        # doc:// path traversal must sanitize cleanly to CONTEXT_BRIEF.md
        trav_res = client.post(
            "/api/v1/handoff/preview",
            json={
                "pack": _pack(
                    cits=[_cit(c_pub, c_pub.verbatim_content, uri="doc://domain/../../etc/passwd")]
                )
            },
        )
        assert trav_res.status_code == 200
        assert trav_res.json()["target_files"] == ["CONTEXT_BRIEF.md"]
    finally:
        app.dependency_overrides.pop(get_repository, None)


def test_handoff_preview_rejects_unverified_flag_with_brief_citations_only() -> None:
    """ASI09: citations_verified_100_pct=False must fail even if only brief has citations."""
    repo = InMemoryRLSRepository()
    tenant_a = uuid4()
    dom = "eval_asi09_brief_flag"
    vec = [1.0 / (768.0**0.5)] * 768
    ing = PrincipalContext(
        user_id="ing_a",
        role=RoleType.COMPLIANCE_OFFICER,
        allowed_scopes=["public_eng"],
        tenant_id=tenant_a,
    )
    chunk = DocChunkRecord(
        chunk_id=uuid4(),
        tenant_id=tenant_a,
        domain_id=dom,
        doc_id="doc-pub",
        doc_title="TLS Policy",
        source_uri=f"doc://{dom}/doc-pub",
        market_scope=DocumentScope.ENTERPRISE_DOC,
        published_date=date(2026, 11, 18),
        authority_weight=1.0,
        section_heading="Policy",
        contextual_header="Policy",
        verbatim_content="Mutual TLS 1.3 rotation is mandatory every 30 days.",
        metadata_json={},
        allowed_scopes=["public_eng"],
        embedding=vec,
        source_type="enterprise_doc",
    )
    repo.insert_doc_chunk(ing, chunk)
    tok = create_signed_principal_token(
        user_id="eng_a",
        role=RoleType.ENGINEER,
        allowed_scopes=["public_eng"],
        tenant_id=tenant_a,
    )
    app.dependency_overrides[get_repository] = lambda: repo
    try:
        client = TestClient(app, headers={"Authorization": f"Bearer {tok}"})
        pack = ImplementationContextPack(
            trace_id=f"tr_{uuid4().hex[:8]}",
            domain_id=dom,
            user_task="Verify brief citations flag",
            architectural_execution_plan=["Step 1"],
            code_slices=[],
            supporting_doc_citations=[],
            domain_knowledge_brief=DomainKnowledgeBrief(
                brief_title="Brief",
                domain_id=dom,
                executive_summary="Summary",
                core_findings_and_rules=["Rule"],
                domain_constraints_and_caveats=["Caveat"],
                known_risks_and_failure_modes=["Risk"],
                verified_citations=[
                    DocCitationSpan(
                        chunk_id=str(chunk.chunk_id),
                        doc_id=chunk.doc_id,
                        doc_title=chunk.doc_title,
                        source_uri=chunk.source_uri,
                        section_heading="Policy",
                        verbatim_quote=chunk.verbatim_content,
                    )
                ],
            ),
            preflight_report=PreFlightValidationReport(
                passed=True,
                normalized_rrf_score=0.9,
                citations_verified_100_pct=False,
            ),
            local_tokens_consumed=100,
            pack_token_count=50,
        )
        res = client.post(
            "/api/v1/handoff/preview",
            json={"pack": pack.model_dump(mode="json"), "model_id": "gemini-3.8-flash"},
        )
        assert res.status_code == 400
    finally:
        app.dependency_overrides.pop(get_repository, None)


@pytest.mark.postgres
def test_confluence_edge_acl_intersects_neighbor_scopes_on_update(
    ephemeral_pg_domain: str,
) -> None:
    """Narrowing/changing Confluence page ACL must intersect doc_edges with neighbor ACLs."""
    settings = ScoutSettings()
    ingest_mgr = RLSConnectionManager(settings.db_app_url, pool_role=PoolRole.INGESTION)
    read_mgr = RLSConnectionManager(settings.db_app_url)
    pg_repo = PostgresRLSRepository()

    alice_scope = "confluence:space:ENG:principal:alice:read"
    bob_scope = "confluence:space:ENG:principal:bob:read"
    carol_scope = "confluence:space:ENG:principal:carol:read"
    vec = [1.0 / (768.0**0.5)] * 768
    now = datetime(2026, 11, 18, 12, 0, tzinfo=UTC)

    ingest_principal = PrincipalContext(
        user_id="conf-edge-ingest",
        role=RoleType.ENGINEER,
        allowed_scopes=["system:connector_ingest", alice_scope, bob_scope, carol_scope],
    )
    carol_principal = PrincipalContext(
        user_id="carol",
        role=RoleType.ENGINEER,
        allowed_scopes=[carol_scope],
    )
    bob_principal = PrincipalContext(
        user_id="bob",
        role=RoleType.ENGINEER,
        allowed_scopes=[bob_scope],
    )

    with ingest_mgr.scoped_transaction(ingest_principal, enable_hnsw_iterative_scan=False) as conn:
        for pid in ("cf-e1", "cf-e2"):
            pg_repo.insert_confluence_page(
                conn,
                ConfluencePageRecord(
                    page_id=uuid4(),
                    domain_id=ephemeral_pg_domain,
                    confluence_page_id=pid,
                    space_key="ENG",
                    title=f"Page {pid}",
                    version_number=1,
                    author_username="auth",
                    source_url=f"https://mock.atlassian.net/wiki/spaces/ENG/pages/{pid}",
                    allowed_scopes=[alice_scope, bob_scope],
                    last_modified_at=now,
                ),
            )
        chunks = [
            DocChunkRecord(
                chunk_id=uuid4(),
                domain_id=ephemeral_pg_domain,
                doc_id="confluence:cf-e1",
                doc_title="Page cf-e1",
                source_uri="https://mock.atlassian.net/wiki/spaces/ENG/pages/cf-e1",
                market_scope=DocumentScope.ENTERPRISE_DOC,
                published_date=date(2026, 11, 18),
                authority_weight=1.0,
                section_heading="Overview",
                contextual_header="Page cf-e1",
                verbatim_content="Confluence edge test source page cf-e1.",
                metadata_json={},
                allowed_scopes=[alice_scope, bob_scope],
                embedding=vec,
                source_type="confluence",
            ),
            DocChunkRecord(
                chunk_id=uuid4(),
                domain_id=ephemeral_pg_domain,
                doc_id="confluence:cf-e2",
                doc_title="Page cf-e2",
                source_uri="https://mock.atlassian.net/wiki/spaces/ENG/pages/cf-e2",
                market_scope=DocumentScope.ENTERPRISE_DOC,
                published_date=date(2026, 11, 18),
                authority_weight=1.0,
                section_heading="Overview",
                contextual_header="Page cf-e2",
                verbatim_content="Confluence edge test restricted neighbor page cf-e2.",
                metadata_json={},
                allowed_scopes=[alice_scope, bob_scope],
                embedding=vec,
                source_type="confluence",
            ),
        ]
        pg_repo.insert_doc_chunks_batch(conn, chunks)
        mirror_chunks_to_whole_docs(conn, chunks)
        pg_repo.upsert_doc_edges(
            conn,
            tenant_id=ingest_principal.tenant_id,
            domain_id=ephemeral_pg_domain,
            edges=[
                {
                    "src_doc_id": "confluence:cf-e1",
                    "dst_doc_id": "confluence:cf-e2",
                    "edge_kind": "REFERENCES",
                    "weight": 1.0,
                    "acl_allow_principals": [alice_scope, bob_scope],
                }
            ],
        )

        # Grant carol_scope on cf-e1 while cf-e2 remains [alice_scope, bob_scope]
        pg_repo.update_confluence_allowed_scopes(
            conn, ephemeral_pg_domain, "cf-e1", [bob_scope, carol_scope]
        )

    with read_mgr.scoped_transaction(carol_principal, enable_hnsw_iterative_scan=False) as c_conn:
        carol_edges = c_conn.execute(
            "SELECT src_doc_id, dst_doc_id FROM doc_edges WHERE domain_id = %s;",
            (ephemeral_pg_domain,),
        ).fetchall()
        assert carol_edges == [], (
            f"Carol must not see edge to unauthorized cf-e2, got {carol_edges}"
        )

    with read_mgr.scoped_transaction(bob_principal, enable_hnsw_iterative_scan=False) as b_conn:
        bob_edge = b_conn.execute(
            "SELECT acl_allow_principals FROM doc_edges WHERE domain_id = %s;",
            (ephemeral_pg_domain,),
        ).fetchone()
        assert bob_edge == ([bob_scope],)


def test_artifact_purger_bm25s_traversal_and_state_reconciler_cross_tenant_canary(
    tmp_path: Path,
) -> None:
    """Path traversal/symlink in domain_id never touches outside bm25s; reconciler keeps canary."""
    domains_dir = tmp_path / "domains"
    domains_dir.mkdir(parents=True)
    victim_dir = tmp_path / "victim"
    victim_bm25s = victim_dir / "whole_doc_bm25s"
    _build_bm25s_index_atomic(
        index_dir=victim_bm25s,
        doc_ids=["secret-doc"],
        contents=["Victim index outside domains_dir must remain untouched."],
    )
    (domains_dir / "symlink_dom").symlink_to(victim_dir)

    mem_repo = InMemoryRLSRepository()
    tenant_a = uuid4()
    tenant_b = uuid4()
    p_a = PrincipalContext(
        user_id="purge_a",
        role=RoleType.COMPLIANCE_OFFICER,
        allowed_scopes=["public"],
        tenant_id=tenant_a,
    )
    p_b = PrincipalContext(
        user_id="canary_b",
        role=RoleType.COMPLIANCE_OFFICER,
        allowed_scopes=["public"],
        tenant_id=tenant_b,
    )
    purger = ArtifactPurgeCoordinator(
        repository=mem_repo,
        object_store=InMemoryObjectStore(),
        domains_dir=domains_dir,
    )
    purger.purge(p_a, "../victim", purge_domain=True)
    assert victim_bm25s.exists()
    with pytest.raises(ValueError, match="untrusted"):
        purger.purge(p_a, "symlink_dom", purge_domain=True)
    assert victim_bm25s.exists()

    # Cross-tenant canary isolation in StateReconciler (InMemory + bm25s + Zoekt + ObjectStore)
    vec = [1.0 / (768.0**0.5)] * 768
    mem_repo.insert_doc_chunk(
        p_b,
        DocChunkRecord(
            chunk_id=uuid4(),
            tenant_id=tenant_b,
            domain_id="dom_canary_b",
            doc_id="doc-canary-b",
            doc_title="Canary B",
            source_uri="doc://dom_canary_b/doc-canary-b",
            market_scope=DocumentScope.ENTERPRISE_DOC,
            published_date=date(2026, 11, 18),
            authority_weight=1.0,
            section_heading="Overview",
            contextual_header="Canary B",
            verbatim_content="Tenant B canary document.",
            metadata_json={},
            allowed_scopes=["public"],
            embedding=vec,
            source_type="enterprise_doc",
        ),
    )
    bm25s_b = domains_dir / "dom_canary_b" / "whole_doc_bm25s"
    _build_bm25s_index_atomic(
        index_dir=bm25s_b,
        doc_ids=["doc-canary-b"],
        contents=["Tenant B canary document."],
    )
    obj_store = InMemoryObjectStore()
    canary_obj = build_tenant_domain_key(tenant_b, "dom_canary_b", "manifests/sync_manifest.json")
    obj_store.put_bytes(canary_obj, b'{"canary": true}', expected_tenant_id=tenant_b)
    zoekt = LocalTrigramZoektIndex()
    zoekt.index_file(
        tenant_id=tenant_b,
        domain_id="dom_canary_b",
        repo_name="canary-repo",
        file_path="canary.py",
        content="CANARY = 1",
        allowed_scopes=["public"],
        checksum="a" * 40,
    )

    reconciler = StateReconciler(
        repository=mem_repo,
        zoekt_index=zoekt,
        default_object_store=obj_store,
        domains_dir=domains_dir,
    )
    report = reconciler.reconcile(p_a, "dom_a")
    assert report.healed is True
    assert bm25s_b.exists()
    assert obj_store.exists(canary_obj, expected_tenant_id=tenant_b)
    hits = zoekt.search(principal=p_b, domain_id="dom_canary_b", query="CANARY").file_matches
    assert len(hits) == 1
