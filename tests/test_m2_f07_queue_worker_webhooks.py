"""Tests for Milestone 2 Feature F07: Event-Driven Task Queue, Indexing Worker, and Webhooks."""

import hashlib
import hmac
from collections.abc import Iterator
from datetime import UTC, datetime

import psycopg
import pytest
from starlette.testclient import TestClient

from context_scout.api.main import create_app
from context_scout.api.routes.webhooks import set_task_queue
from context_scout.config import ScoutSettings
from context_scout.db.repositories import InMemoryRLSRepository
from context_scout.queue.indexing_worker import IndexingWorker
from context_scout.queue.task_queue import (
    InMemoryTaskQueue,
    PostgresTaskQueue,
    compute_backoff_delay,
)


@pytest.fixture
def in_memory_queue() -> Iterator[InMemoryTaskQueue]:
    queue = InMemoryTaskQueue()
    set_task_queue(queue)
    try:
        yield queue
    finally:
        set_task_queue(None)


@pytest.fixture
def app_client(in_memory_queue: InMemoryTaskQueue) -> TestClient:
    app = create_app()
    return TestClient(app)


def test_f07_equal_jitter_backoff() -> None:
    """Verifies that exponential backoff computes Equal Jitter within valid bounds."""
    for attempt in range(1, 6):
        delay = compute_backoff_delay(attempt, base_delay_seconds=2.0, max_delay_seconds=300.0)
        max_possible = min(300.0, 2.0 * (2 ** (attempt - 1)))
        min_possible = max_possible / 2.0
        assert min_possible <= delay <= max_possible


def test_f07_in_memory_queue_claim_and_dlq(in_memory_queue: InMemoryTaskQueue) -> None:
    """Verifies atomic claim, concurrent skip, and DLQ routing on max attempts."""
    domain_id = "code_architecture_scout"
    payload = {"repo_name": "order-service", "before_sha": "0" * 40, "after_sha": "a" * 40}

    # 1. Enqueue task
    task_id = in_memory_queue.enqueue_task(
        domain_id=domain_id,
        event_type="gitlab_push",
        payload=payload,
        priority=10,
        max_attempts=2,
    )
    assert task_id is not None

    # 2. Worker 1 claims task
    task = in_memory_queue.fetch_next_task(worker_id="worker_1")
    assert task is not None
    assert task.task_id == task_id
    assert task.status == "PROCESSING"
    assert task.worker_id == "worker_1"

    # 3. Worker 2 attempts concurrent claim -> row is locked/claimed, returns None
    second_claim = in_memory_queue.fetch_next_task(worker_id="worker_2")
    assert second_claim is None

    # 4. Fail task (attempt 1) -> backoff delay rescheduled
    in_memory_queue.fail_task(
        task_id=task_id,
        error_message="Simulated git timeout",
        stack_trace="Traceback: timeout in git fetch",
    )

    # Task is now pending again with attempts == 1.
    # Manually reset scheduled_at to past to test attempt 2
    in_memory_queue._tasks[task_id] = in_memory_queue._tasks[task_id].__class__(
        task_id=task.task_id,
        domain_id=task.domain_id,
        event_type=task.event_type,
        payload=task.payload,
        priority=task.priority,
        status="PENDING",
        worker_id=None,
        attempts=1,
        max_attempts=2,
        error_message="Simulated git timeout",
        scheduled_at=datetime.now(UTC),
        created_at=task.created_at,
    )

    # 5. Worker 1 claims for attempt 2
    task_retry = in_memory_queue.fetch_next_task(worker_id="worker_1")
    assert task_retry is not None
    assert task_retry.attempts == 2

    # 6. Fail task (attempt 2 >= max_attempts 2) -> routes to DLQ
    in_memory_queue.fail_task(
        task_id=task_id,
        error_message="Permanent poison pill payload",
        stack_trace="Traceback: cannot parse corrupted git blob",
    )

    dlqs = in_memory_queue.list_dead_letter_records()
    assert len(dlqs) == 1
    assert dlqs[0].task_id == task_id
    assert dlqs[0].failure_reason == "Permanent poison pill payload"

    # 7. Retry from DLQ
    re_enqueued = in_memory_queue.retry_dead_letter_task(dlqs[0].task_id)
    assert re_enqueued is True
    assert len(in_memory_queue.list_dead_letter_records()) == 0

    reclaimed = in_memory_queue.fetch_next_task(worker_id="worker_1")
    assert reclaimed is not None
    assert reclaimed.task_id == task_id
    assert reclaimed.attempts == 1

    in_memory_queue.complete_task(task_id)
    assert in_memory_queue.fetch_next_task(worker_id="worker_1") is None


def test_f07_indexing_worker_run_once(in_memory_queue: InMemoryTaskQueue) -> None:
    """Verifies IndexingWorker fails fast unconfigured and dispatches configured tasks cleanly."""
    unconfigured = IndexingWorker(
        task_queue=in_memory_queue,
        worker_id="test_worker_unconfigured",
    )
    with pytest.raises(RuntimeError, match="requires a configured repository"):
        unconfigured.run_once()

    repo = InMemoryRLSRepository()
    worker = IndexingWorker(
        task_queue=in_memory_queue,
        worker_id="test_worker_unit",
        repository=repo,
    )

    in_memory_queue.enqueue_task(
        domain_id="code_architecture_scout",
        event_type="cross_repo_relink",
        payload={"domain_id": "code_architecture_scout", "repo_name": "pricing-service"},
        priority=10,
    )

    processed = worker.run_once()
    assert processed is True
    # Queue is now empty
    assert worker.run_once() is False


@pytest.mark.postgres
def test_f07_webhook_endpoints_hmac_and_ingress(
    app_client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    ephemeral_pg_domain: str,
) -> None:
    """Verifies webhook ingress routes with constant-time HMAC validation."""
    gitlab_secret = "test_gitlab_secret_key"
    github_secret = "test_github_secret_key"
    monkeypatch.setenv("SCOUT_WEBHOOK_GITLAB_SECRET", gitlab_secret)
    monkeypatch.setenv("SCOUT_WEBHOOK_GITHUB_SECRET", github_secret)

    payload = {
        "event_type": "push",
        "domain_id": ephemeral_pg_domain,
        "repository": {"name": "routing-engine"},
        "before": "0" * 40,
        "after": "c" * 40,
    }

    # 1. GitLab Webhook - Missing/Bad Secret Token -> 401
    resp_bad = app_client.post(
        "/api/v1/webhooks/gitlab",
        json=payload,
        headers={"X-Gitlab-Token": "invalid_token"},
    )
    assert resp_bad.status_code == 401

    # 2. GitLab Webhook - Valid Token -> 200/202 Queued
    resp_ok = app_client.post(
        "/api/v1/webhooks/gitlab",
        json=payload,
        headers={"X-Gitlab-Token": gitlab_secret},
    )
    assert resp_ok.status_code == 200
    data = resp_ok.json()
    assert data["status"] == "queued"
    assert "task_id" in data

    # 3. GitHub Webhook - HMAC-SHA256 signature verification
    raw_body = f'{{"ref": "refs/heads/main", "domain_id": "{ephemeral_pg_domain}"}}'.encode()
    valid_sig = "sha256=" + hmac.new(github_secret.encode(), raw_body, hashlib.sha256).hexdigest()

    resp_gh = app_client.post(
        "/api/v1/webhooks/github",
        content=raw_body,
        headers={
            "X-Hub-Signature-256": valid_sig,
            "Content-Type": "application/json",
        },
    )
    assert resp_gh.status_code == 200
    data_gh = resp_gh.json()
    assert data_gh["status"] == "queued"

    # GitHub Webhook - Bad signature -> 401
    resp_gh_bad = app_client.post(
        "/api/v1/webhooks/github",
        content=raw_body,
        headers={
            "X-Hub-Signature-256": "sha256=" + "0" * 64,
            "Content-Type": "application/json",
        },
    )
    assert resp_gh_bad.status_code == 401


@pytest.mark.postgres
def test_f07_live_postgres_task_queue(ephemeral_pg_domain: str) -> None:
    """Verifies concurrent 2-connection PostgreSQL 17 SKIP LOCKED claims on live database."""
    from context_scout.schemas.contracts import DEFAULT_TENANT_ID

    settings = ScoutSettings()
    pg_queue = PostgresTaskQueue(db_url=settings.db_app_url)
    domain_id = ephemeral_pg_domain

    # Clear any stale pending test tasks for this ephemeral domain and enqueue a task
    t_id = pg_queue.enqueue_task(
        domain_id=domain_id,
        event_type="cross_repo_relink",
        payload={"domain_id": domain_id},
        priority=1,
    )
    assert t_id is not None

    try:
        # Hold row lock inside uncommitted connection 1 and prove connection 2 skips it live
        claim_sql = """
            SELECT task_id
            FROM indexing_queue
            WHERE domain_id = %s
              AND task_id = %s
              AND status = 'PENDING'
            FOR UPDATE SKIP LOCKED;
        """
        with (
            psycopg.connect(settings.db_app_url) as conn1,
            psycopg.connect(settings.db_app_url) as conn2,
            conn1.transaction(),
        ):
            conn1.execute(
                "SELECT set_config('app.tenant_id', %s, TRUE);",
                (str(DEFAULT_TENANT_ID),),
            )
            row1 = conn1.execute(claim_sql, (domain_id, t_id)).fetchone()
            assert row1 is not None and row1[0] == t_id

            with conn2.transaction():
                conn2.execute(
                    "SELECT set_config('app.tenant_id', %s, TRUE);",
                    (str(DEFAULT_TENANT_ID),),
                )
                row2 = conn2.execute(claim_sql, (domain_id, t_id)).fetchone()
                assert row2 is None

        task = pg_queue.fetch_next_task(worker_id="pg_worker_1")
        assert task is not None
        assert task.task_id == t_id
        assert task.status == "PROCESSING"
        pg_queue.complete_task(t_id)
    finally:
        with psycopg.connect(settings.db_admin_url, autocommit=True) as admin_conn:
            admin_conn.execute("DELETE FROM indexing_queue WHERE task_id = %s;", (t_id,))


@pytest.mark.postgres
def test_f07_tier1_jira_webhook_mirrors_chunks_to_whole_documents(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Tier-1 Jira webhook upsert mirrors updated chunks into whole_documents under RLS."""
    import uuid
    from uuid import UUID

    from context_scout.db.repositories import PostgresRLSRepository
    from context_scout.db.session import PoolRole, RLSConnectionManager
    from context_scout.plugins.connectors.jira import JiraConnectorPlugin
    from context_scout.queue.task_queue import QueueTask
    from context_scout.schemas.contracts import (
        AuthorityRules,
        DomainPackManifest,
        PrincipalContext,
        RoleType,
    )

    settings = ScoutSettings()
    tenant_id = uuid.uuid4()
    domain_id = f"jira_wh_{uuid.uuid4().hex[:8]}"
    issue_key = "SEC-904"
    scopes = ["public", "jira:project:SEC"]

    ing_principal = PrincipalContext(
        user_id="test_jira_wh_seeder",
        role=RoleType.COMPLIANCE_OFFICER,
        allowed_scopes=[*scopes, "system:connector_ingest"],
        tenant_id=tenant_id,
    )
    ing_mgr = RLSConnectionManager(
        settings.db_app_url, use_pool=False, pool_role=PoolRole.INGESTION
    )

    class _UnitEmbedder:
        def embed_text(self, text: str, is_query: bool = False) -> list[float]:
            _ = (text, is_query)
            vec = [0.0] * 768
            vec[0] = 1.0
            return vec

    monkeypatch.setattr(
        "context_scout.plugins.connectors.jira.get_embedding_provider",
        lambda **_kw: _UnitEmbedder(),
    )
    monkeypatch.setattr(
        "context_scout.plugins.connectors.jira.JiraConnectorPlugin.resolve_issue_allowed_scopes",
        lambda _self, _dto: list(scopes),
    )

    try:
        with ing_mgr.scoped_transaction(ing_principal, enable_hnsw_iterative_scan=False) as conn:
            PostgresRLSRepository().upsert_domain_pack(
                conn,
                DomainPackManifest(
                    domain_id=domain_id,
                    display_name=domain_id,
                    base_model_id="google/gemma-4-26B-A4B-it",
                    lora_adapter_id=f"gemma4_26b_{domain_id}",
                    lora_adapter_path=f"domains/{domain_id}/adapters/gemma4_26b_{domain_id}",
                    lora_enabled=False,
                    default_scopes=scopes,
                    modalities=["issues", "document"],
                    authority_rules=AuthorityRules(primary_truth_source="document"),
                    mcp_read_tools_allowed=["doc_corpus_mcp:search_hybrid_rrf"],
                    output_contract="ImplementationContextPack",
                    description="Jira webhook test domain",
                ),
            )
        task = QueueTask(
            task_id=uuid.uuid4(),
            tenant_id=tenant_id,
            domain_id=domain_id,
            event_type="jira_update",
            payload={
                "domain_id": domain_id,
                "project_key": "SEC",
                "issue_key": issue_key,
                "issue": {
                    "id": "90401",
                    "key": issue_key,
                    "fields": {
                        "project": {"key": "SEC"},
                        "summary": "Rotate webhook signing secret",
                        "issuetype": {"name": "Story"},
                        "status": {"name": "In Progress"},
                        "resolution": None,
                        "assignee": {"displayName": "Alice"},
                        "reporter": {"displayName": "Bob"},
                        "created": "2026-05-01T10:00:00Z",
                        "updated": "2026-05-02T12:00:00Z",
                        "description": (
                            "Tier-1 Jira webhook updates must mirror into whole_documents."
                        ),
                        "issuelinks": [],
                        "comment": {"comments": []},
                    },
                },
            },
            priority=10,
            status="PROCESSING",
            worker_id="test_worker",
            attempts=1,
            max_attempts=3,
            error_message=None,
            scheduled_at=datetime.now(UTC),
            created_at=datetime.now(UTC),
        )
        worker = IndexingWorker(
            task_queue=InMemoryTaskQueue(),
            worker_id="test_jira_wh_worker",
            repository=PostgresRLSRepository(),
            connection_manager=ing_mgr,
            jira_connector=JiraConnectorPlugin(),
            allowed_scopes=[*scopes, "system:connector_ingest"],
        )
        worker._handle_jira_update(task)

        with ing_mgr.scoped_transaction(ing_principal, enable_hnsw_iterative_scan=False) as conn:
            row = conn.execute(
                "SELECT doc_id, content FROM whole_documents "
                "WHERE tenant_id = %s AND domain_id = %s AND doc_id = %s;",
                (UUID(str(tenant_id)), domain_id, f"jira:{issue_key}"),
            ).fetchone()
        assert row is not None, (
            "Tier-1 Jira webhook must mirror updated ticket into whole_documents"
        )
        assert "Tier-1 Jira webhook updates must mirror into whole_documents." in str(row[1])
    finally:
        with ing_mgr.scoped_transaction(ing_principal, enable_hnsw_iterative_scan=False) as conn:
            conn.execute("DELETE FROM whole_documents WHERE domain_id = %s;", (domain_id,))
            conn.execute("DELETE FROM doc_chunks WHERE domain_id = %s;", (domain_id,))
            conn.execute("DELETE FROM jira_issues WHERE domain_id = %s;", (domain_id,))
            conn.execute(
                "DELETE FROM connector_sync_watermarks WHERE domain_id = %s;", (domain_id,)
            )
            conn.execute("DELETE FROM domain_packs WHERE domain_id = %s;", (domain_id,))
        ing_mgr.close()
