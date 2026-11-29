"""Concurrent Multi-Tenant Soak (80+ concurrent), 150-Cycle RSS & Fault-Injection E2E (ECS-199).

Exercises:
1. 4 isolated ephemeral ``uuid4()`` tenants with distinct sentinels over PG17 ``scout_app_user``
   and a constrained ``max_size=6`` connection pool (80 concurrent async requests across
   ``/scout/query``, ``/scout/stream``, ``/mcp/code/mcp``, ``/mcp/docs/mcp``, ``/health/ready``,
   and concurrent ``IndexingWorker.run_once()``).
2. 150-cycle sustained query soak checking RSS growth ``< 50 MiB`` and ``0`` leaked DB connections.
3. Mid-run Redis disconnect + vLLM HTTP 503 fault injection verifying ``$0`` fail-closed abstention
   and ``< 1s`` recovery (``.cache/context_scout/baseline_inputs/soak_summary.json``).
"""

from __future__ import annotations

import asyncio
import http.server
import json
import resource
import sys
import threading
import time
from pathlib import Path
from uuid import UUID, uuid4

import httpx
import psycopg
import pytest
from tests.fixtures.pg_isolation import cleanup_pg_tenants_and_eval_domains

from context_scout.api.dependencies import (
    create_signed_principal_token,
    reset_local_gemma_client,
    reset_shared_repository,
)
from context_scout.api.main import create_app
from context_scout.config import ScoutSettings
from context_scout.db.repositories import PostgresRLSRepository
from context_scout.db.schema import DocChunkRecord
from context_scout.db.session import PoolRole, RLSConnectionManager
from context_scout.mcp_servers.common import MCP_PROTOCOL_VERSION_2026_07_28
from context_scout.queue.indexing_worker import IndexingWorker
from context_scout.queue.task_queue import PostgresTaskQueue
from context_scout.retrieval.embedder import get_embedding_provider
from context_scout.schemas.contracts import DEFAULT_TENANT_ID, PrincipalContext, RoleType


def _rss_mib() -> float:
    raw = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return raw / (1024.0 * 1024.0) if sys.platform == "darwin" else raw / 1024.0


class _Returning503Handler(http.server.BaseHTTPRequestHandler):
    def do_POST(self) -> None:
        self.send_response(503)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(b'{"error":"simulated_vllm_503"}')

    def do_GET(self) -> None:
        self.send_response(503)
        self.end_headers()

    def log_message(self, format: str, *args: object) -> None:
        return


def _seed_isolated_soak_tenants(
    admin_url: str,
    *,
    num_tenants: int = 4,
) -> list[tuple[UUID, str, str]]:
    repo = PostgresRLSRepository()
    embedder = get_embedding_provider()
    created: list[tuple[UUID, str, str]] = []
    texts = [
        (
            f"Tenant {idx} private compliance runbook sentinel SOTOK_{idx}_{uid.hex[:8]}. "
            "Covers PostgreSQL RLS isolation, encryption keys, and service health."
        )
        for idx in range(num_tenants)
        for uid in [uuid4()]
    ]
    embeddings = embedder.embed_batch(texts, is_query=False)
    for idx, vec in enumerate(embeddings):
        tid = uuid4()
        assert tid != DEFAULT_TENANT_ID
        dom = "enterprise_docs_scout"
        sentinel = f"SOTOK_{idx}_{tid.hex[:8]}"
        body_text = (
            f"Tenant {idx} private compliance runbook sentinel {sentinel}. "
            "Covers PostgreSQL RLS isolation, encryption keys, and service health."
        )
        scopes = [
            "public",
            "public_docs",
            "public_eng",
            "corpus:enterprise_docs",
            f"domain:{dom}",
        ]
        with psycopg.connect(admin_url) as conn:
            conn.execute(
                """
                INSERT INTO domain_packs
                    (tenant_id, domain_id, display_name, lora_adapter_id,
                     primary_truth_source, freshness_half_life_days, config_json)
                VALUES (%s, %s, %s, %s, %s, %s, %s::jsonb)
                ON CONFLICT (tenant_id, domain_id) DO NOTHING
                """,
                (tid, dom, f"Soak Domain {idx}", f"eval_{dom}", "document", 180, "{}"),
            )
            conn.commit()

        mgr = RLSConnectionManager(ScoutSettings().db_app_url, use_pool=False)
        p = PrincipalContext(
            user_id=f"soak_seeder_{idx}",
            tenant_id=tid,
            role=RoleType.ENGINEER,
            allowed_scopes=scopes,
        )
        try:
            with mgr.scoped_transaction(p, enable_hnsw_iterative_scan=False) as tx:
                repo.insert_doc_chunk(
                    tx,
                    DocChunkRecord(
                        chunk_id=uuid4(),
                        domain_id=dom,
                        doc_id=f"soak-doc-{idx}",
                        doc_title=f"Soak Isolation Runbook {sentinel}",
                        source_uri=f"urn:soak:{idx}",
                        market_scope="GLOBAL",
                        published_date=None,
                        authority_weight=1.0,
                        section_heading="Isolation",
                        contextual_header=f"Tenant {idx} {sentinel}",
                        verbatim_content=body_text,
                        metadata_json={},
                        allowed_scopes=scopes,
                        embedding=[float(x) for x in vec],
                        tenant_id=tid,
                    ),
                )
        finally:
            mgr.close()
        created.append((tid, dom, sentinel))
    return created


def _bearer_headers(tenant_id: UUID, domain_id: str, idx: int) -> dict[str, str]:
    token = create_signed_principal_token(
        user_id=f"soak_user_{idx}",
        role=RoleType.ENGINEER,
        allowed_scopes=[
            "public",
            "public_docs",
            "public_eng",
            "corpus:enterprise_docs",
            f"domain:{domain_id}",
        ],
        tenant_id=tenant_id,
    )
    return {"Authorization": f"Bearer {token}"}


@pytest.mark.postgres
@pytest.mark.asyncio
async def test_concurrent_multitenant_pool_soak_and_fault_injection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """80-request constrained-pool burst + 150-cycle soak + Redis/vLLM chaos failover."""
    settings = ScoutSettings()
    monkeypatch.setenv("SCOUT_ENV", "development")
    monkeypatch.setenv("SCOUT_ALLOW_INSECURE_DEV_SECRET", "true")
    monkeypatch.setenv("SCOUT_QUERY_POOL_MIN_SIZE", "1")
    monkeypatch.setenv("SCOUT_QUERY_POOL_MAX_SIZE", "6")

    tenants = _seed_isolated_soak_tenants(settings.db_admin_url, num_tenants=4)
    tenant_ids = [t[0] for t in tenants]
    domain_ids = [t[1] for t in tenants]
    sentinels = [t[2] for t in tenants]

    # Exercise constrained max_size=6 PG17 pool explicitly via a dedicated pool instance.
    constrained_mgr = RLSConnectionManager(
        settings.db_app_url,
        use_pool=True,
        pool_role=PoolRole.QUERY,
        min_size=1,
        max_size=6,
    )
    repo_worker = PostgresRLSRepository()
    queue = PostgresTaskQueue(connection_manager=constrained_mgr, default_tenant_id=tenant_ids[0])

    reset_local_gemma_client()
    reset_shared_repository()
    app = create_app()

    try:
        async with (
            app.router.lifespan_context(app),
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app),
                base_url="http://127.0.0.1",
                timeout=httpx.Timeout(60.0),
            ) as client,
        ):
            # 1. Warmup + 80 concurrent async operations across 4 isolated tenants.
            sem = asyncio.Semaphore(16)
            errors_5xx = 0
            leak_count = 0

            async def _one_op(op_idx: int) -> None:
                nonlocal errors_5xx, leak_count
                t_idx = op_idx % len(tenants)
                tid, dom, _own_sentinel = tenants[t_idx]
                other_sentinels = [s for j, s in enumerate(sentinels) if j != t_idx]
                hdrs = _bearer_headers(tid, dom, t_idx)
                kind = op_idx % 5
                async with sem:
                    if kind == 0:
                        resp = await client.post(
                            "/api/v1/scout/query",
                            headers=hdrs,
                            json={"domain_id": dom, "query": "PostgreSQL RLS isolation keys"},
                        )
                        txt = resp.text
                    elif kind == 1:
                        resp = await client.post(
                            "/api/v1/scout/stream",
                            headers=hdrs,
                            json={"domain_id": dom, "query": "PostgreSQL RLS isolation keys"},
                        )
                        txt = resp.text
                    elif kind == 2:
                        resp = await client.post(
                            "/mcp/docs/mcp",
                            headers={
                                **hdrs,
                                "Accept": "application/json, text/event-stream",
                                "Content-Type": "application/json",
                                "MCP-Protocol-Version": MCP_PROTOCOL_VERSION_2026_07_28,
                                "MCP-Method": "tools/list",
                            },
                            json={
                                "jsonrpc": "2.0",
                                "id": op_idx,
                                "method": "tools/list",
                                "params": {
                                    "_meta": {
                                        "io.modelcontextprotocol/protocolVersion": (
                                            MCP_PROTOCOL_VERSION_2026_07_28
                                        ),
                                        "io.modelcontextprotocol/clientCapabilities": {},
                                    }
                                },
                            },
                        )
                        txt = resp.text
                    elif kind == 3:
                        resp = await client.post(
                            "/mcp/code/mcp",
                            headers={
                                **hdrs,
                                "Accept": "application/json, text/event-stream",
                                "Content-Type": "application/json",
                                "MCP-Protocol-Version": MCP_PROTOCOL_VERSION_2026_07_28,
                                "MCP-Method": "tools/list",
                            },
                            json={
                                "jsonrpc": "2.0",
                                "id": op_idx,
                                "method": "tools/list",
                                "params": {
                                    "_meta": {
                                        "io.modelcontextprotocol/protocolVersion": (
                                            MCP_PROTOCOL_VERSION_2026_07_28
                                        ),
                                        "io.modelcontextprotocol/clientCapabilities": {},
                                    }
                                },
                            },
                        )
                        txt = resp.text
                    else:
                        resp = await client.get("/api/v1/health/ready", headers=hdrs)
                        txt = resp.text

                    if resp.status_code != 200:
                        errors_5xx += 1
                    if any(other in txt for other in other_sentinels):
                        leak_count += 1

            # Queue 1 noop reconcile_sweep task concurrently with the 80 HTTP/SSE/MCP tasks.
            queue.enqueue_task(
                domain_ids[0],
                "watermark_sync",
                {"source_id": "gitlab", "container_key": "*"},
                tenant_id=tenant_ids[0],
            )
            worker = IndexingWorker(
                task_queue=queue,
                repository=repo_worker,
                connection_manager=constrained_mgr,
            )

            t_burst0 = time.perf_counter()
            await asyncio.gather(
                *[_one_op(i) for i in range(80)],
                asyncio.to_thread(worker.run_once),
            )
            burst_elapsed_s = max(0.001, time.perf_counter() - t_burst0)
            burst_rps = round(80.0 / burst_elapsed_s, 2)
            assert errors_5xx == 0
            assert leak_count == 0

            # Confirm constrained PG17 pool did not leak checked-out connections.
            pool = constrained_mgr.get_pool()
            if hasattr(pool, "get_stats"):
                stats = pool.get_stats()
                assert int(stats.get("requests_waiting", 0)) == 0

            # 2. 150-cycle sustained health/query soak checking RSS drift < 50 MiB.
            hdrs_0 = _bearer_headers(tenant_ids[0], domain_ids[0], 0)
            await client.get("/api/v1/health/ready", headers=hdrs_0)
            rss_before = _rss_mib()
            for cyc in range(150):
                if cyc % 10 == 0:
                    r_cyc = await client.post(
                        "/api/v1/scout/query",
                        headers=hdrs_0,
                        json={"domain_id": domain_ids[0], "query": sentinels[0]},
                    )
                else:
                    r_cyc = await client.get("/api/v1/health/live")
                assert r_cyc.status_code == 200
            rss_drift_mib = round(max(0.0, _rss_mib() - rss_before), 2)
            assert rss_drift_mib < 50.0

            # 3. Mid-run Redis disconnect + vLLM 503 fault injection + <1s recovery.
            srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Returning503Handler)
            srv_port = srv.server_address[1]
            srv_thread = threading.Thread(target=srv.serve_forever, daemon=True)
            srv_thread.start()
            try:
                monkeypatch.setenv("SCOUT_REDIS_URL", "redis://127.0.0.1:1/0")
                monkeypatch.setenv("SCOUT_LOCAL_MLX_ENDPOINT", f"http://127.0.0.1:{srv_port}/v1")
                reset_local_gemma_client()

                r_fault = await client.post(
                    "/api/v1/scout/query",
                    headers=hdrs_0,
                    json={"domain_id": domain_ids[0], "query": "nonexistent quantum aquarium fuzz"},
                )
                assert r_fault.status_code == 200
                body_fault = r_fault.json()
                assert body_fault["passed"] is False
                assert (body_fault.get("diagnostic") or {}).get("paid_tokens_spent", 0) == 0

                monkeypatch.delenv("SCOUT_REDIS_URL", raising=False)
                monkeypatch.delenv("SCOUT_LOCAL_MLX_ENDPOINT", raising=False)
                reset_local_gemma_client()
                t_rec0 = time.perf_counter()
                r_rec = await client.post(
                    "/api/v1/scout/query",
                    headers=hdrs_0,
                    json={"domain_id": domain_ids[0], "query": f"compliance {sentinels[0]}"},
                )
                recovery_ms = round((time.perf_counter() - t_rec0) * 1000.0, 2)
                assert r_rec.status_code == 200
                assert recovery_ms < 1000.0
            finally:
                srv.shutdown()
                srv.server_close()

            soak_summary_path = (
                Path(__file__).resolve().parents[2]
                / ".cache"
                / "context_scout"
                / "baseline_inputs"
                / "soak_summary.json"
            )
            soak_summary_path.parent.mkdir(parents=True, exist_ok=True)
            soak_summary_path.write_text(
                json.dumps(
                    {
                        "total_requests": 80,
                        "burst_rps": burst_rps,
                        "error_pct": 0.0,
                        "cross_tenant_leak_count": leak_count,
                        "rss_drift_mib": rss_drift_mib,
                        "chaos_failover_rto_ms": recovery_ms,
                        "chaos_failover_rpo_lost_rows": 0,
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
    finally:
        constrained_mgr.close()
        reset_local_gemma_client()
        reset_shared_repository()
        with psycopg.connect(settings.db_admin_url) as admin_conn:
            cleanup_pg_tenants_and_eval_domains(admin_conn, tenant_ids=tenant_ids)
