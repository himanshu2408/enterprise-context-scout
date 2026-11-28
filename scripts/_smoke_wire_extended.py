"""Extended live-wire and headless browser smoke checks for Nginx->Uvicorn->Redis->PG17."""

from __future__ import annotations

import contextlib
import hashlib
import hmac
import json
import subprocess
import time
import uuid
from datetime import date
from pathlib import Path
from typing import Any

import httpx
import psycopg
from scripts._smoke_browser_cdp import run_browser_ui_smoke
from tests.fixtures.pg_isolation import cleanup_pg_tenants_and_eval_domains

from context_scout.config import ScoutSettings
from context_scout.db.repositories import PostgresRLSRepository
from context_scout.db.schema import DocChunkRecord
from context_scout.db.session import PoolRole, RLSConnectionManager
from context_scout.plugins.base import SyncResult
from context_scout.queue.indexing_worker import IndexingWorker
from context_scout.queue.task_queue import PostgresTaskQueue
from context_scout.retrieval.embedder import get_embedding_provider
from context_scout.schemas.contracts import PrincipalContext, RoleType


class _FakeRateLimiter:
    def check_or_raise(self, *_args: object, **_kwargs: object) -> None:
        return None

    def record_rate_limit(self, *_args: object, **_kwargs: object) -> float:
        return 1.0


class _DocWebhookSmokeConnector:
    """Deterministic GitLab push handler indexing an ephemeral sentinel doc chunk into PG17."""

    def __init__(self, *, doc_content: str, embedding: list[float]) -> None:
        self._doc_content = doc_content
        self._embedding = embedding

    def process_push_webhook(
        self,
        task: Any,
        repository: Any,
        *,
        conn: Any = None,
        principal: Any = None,
        **_kwargs: object,
    ) -> SyncResult:
        domain_id = str(task.domain_id)
        tenant_id = task.tenant_id
        scopes = (
            list(principal.allowed_scopes)
            if principal is not None
            else ["public", "public_docs", "public_eng", f"domain:{domain_id}"]
        )
        doc_rec = DocChunkRecord(
            chunk_id=uuid.uuid4(),
            domain_id=domain_id,
            doc_id="wire-smoke-webhook-doc",
            doc_title="Webhook Worker Sentinel Architecture Runbook",
            source_uri="urn:wire_smoke:webhook_worker_sentinel",
            market_scope="ENTERPRISE_DOC",
            published_date=date(2026, 2, 1),
            authority_weight=1.0,
            section_heading="Webhook Worker Pipeline",
            contextual_header=(
                "Webhook Worker Sentinel Architecture Runbook | Webhook Worker Pipeline"
            ),
            verbatim_content=self._doc_content,
            metadata_json={"source": "webhook_worker_smoke"},
            allowed_scopes=scopes,
            embedding=list(self._embedding),
            tenant_id=tenant_id,
        )
        target = conn if conn is not None else principal
        repository.insert_doc_chunk(target, doc_rec)
        return SyncResult(
            source_id="gitlab",
            source_type="gitlab",
            items_scanned=1,
            items_synced=1,
            items_indexed=1,
            new_checkpoint=str(task.payload.get("after") or "a" * 40),
        )


def _mint_tenant_token(
    client: httpx.Client,
    *,
    user_id: str,
    role: str,
    allowed_scopes: list[str],
    tenant_id: uuid.UUID,
) -> str:
    resp = client.post(
        "/api/v1/auth/session",
        json={
            "user_id": user_id,
            "role": role,
            "allowed_scopes": allowed_scopes,
            "tenant_id": str(tenant_id),
        },
    )
    if resp.status_code != 200:
        raise RuntimeError(f"POST /api/v1/auth/session failed: {resp.status_code} {resp.text}")
    return str(resp.json()["access_token"])


def _seed_tenant_domain_row(admin_url: str, *, tenant_id: uuid.UUID, domain_id: str) -> None:
    with psycopg.connect(admin_url) as conn:
        conn.execute(
            """
            INSERT INTO domain_packs
                (tenant_id, domain_id, display_name, lora_adapter_id,
                 primary_truth_source, freshness_half_life_days, config_json)
            VALUES (%s, %s, %s, %s, %s, %s, %s::jsonb)
            ON CONFLICT (tenant_id, domain_id) DO NOTHING;
            """,
            (
                tenant_id,
                domain_id,
                "Enterprise Docs Smoke Isolation",
                "docs-adapter",
                "document",
                180,
                "{}",
            ),
        )
        conn.commit()


def _extract_mcp_hits(resp: httpx.Response) -> list[dict[str, Any]]:
    """Parses JSON/SSE MCP tools/call response and returns structured result hits."""
    raw_text = resp.text.strip()
    if raw_text.startswith("event:") or "\ndata:" in raw_text or raw_text.startswith("data:"):
        data_lines = [
            ln[5:].strip()
            for ln in raw_text.splitlines()
            if ln.startswith("data:") and ln[5:].strip()
        ]
        rpc = json.loads(data_lines[-1])
    else:
        rpc = resp.json()
    result = rpc["result"]
    if isinstance(result.get("structuredContent"), dict):
        hits = result["structuredContent"].get("hits") or []
        return [dict(h) for h in hits if isinstance(h, dict)]
    content_items = result.get("content") or []
    for item in content_items:
        if isinstance(item, dict) and item.get("type") == "text":
            parsed = json.loads(str(item["text"]))
            if isinstance(parsed, dict) and isinstance(parsed.get("hits"), list):
                return [dict(h) for h in parsed["hits"] if isinstance(h, dict)]
    return []


def run_extended_wire_and_browser_smoke(
    *,
    client: httpx.Client,
    base_url: str,
    repo_root: Path,
    settings: ScoutSettings,
    redis_name: str,
    docker_bin: str,
    gitlab_secret: str,
    scim_token: str,
    trace_ids_to_clean: list[uuid.UUID],
) -> dict[str, Any]:
    """Runs extended cross-tenant, RBAC, webhook+worker, SCIM, negative wire, and CDP checks."""
    domain_id = "enterprise_docs_scout"
    tenant_a = uuid.uuid4()
    tenant_b = uuid.uuid4()
    sentinel_a = "SENTINEL_ALPHA_WIRE_991 PostgreSQL 17 RLS isolation calibration token."
    sentinel_b = "SENTINEL_BETA_WIRE_992 Secondary isolated tenant retrieval token."
    sentinel_wk = "SENTINEL_WEBHOOK_WORKER_777 live queue worker indexing verification."

    embedder = get_embedding_provider(dimensions=768)
    vec_a, vec_b, vec_wk = embedder.embed_batch(
        [sentinel_a, sentinel_b, sentinel_wk], is_query=False
    )

    mgr_ing = RLSConnectionManager(
        settings.db_app_url, use_pool=False, pool_role=PoolRole.INGESTION
    )
    repo = PostgresRLSRepository()
    checks_passed = 0

    try:
        for tid in (tenant_a, tenant_b):
            _seed_tenant_domain_row(settings.db_admin_url, tenant_id=tid, domain_id=domain_id)

        p_a_seed = PrincipalContext(
            user_id="wire_seed_a",
            role=RoleType.ENGINEER,
            allowed_scopes=["public", "public_docs", f"domain:{domain_id}"],
            tenant_id=tenant_a,
        )
        p_b_seed = PrincipalContext(
            user_id="wire_seed_b",
            role=RoleType.ENGINEER,
            allowed_scopes=["public", "public_docs", f"domain:{domain_id}"],
            tenant_id=tenant_b,
        )
        with mgr_ing.scoped_transaction(p_a_seed, enable_hnsw_iterative_scan=False) as conn:
            repo.insert_doc_chunk(
                conn,
                DocChunkRecord(
                    chunk_id=uuid.uuid4(),
                    domain_id=domain_id,
                    doc_id="wire-alpha-doc",
                    doc_title="Tenant Alpha Wire Isolation Spec",
                    source_uri="urn:wire_smoke:alpha",
                    market_scope="ENTERPRISE_DOC",
                    published_date=date(2026, 2, 1),
                    authority_weight=1.0,
                    section_heading="Alpha Isolation",
                    contextual_header="Tenant Alpha Wire Isolation Spec | Alpha Isolation",
                    verbatim_content=sentinel_a,
                    metadata_json={"tenant": "alpha"},
                    allowed_scopes=["public", "public_docs", f"domain:{domain_id}"],
                    embedding=[float(x) for x in vec_a],
                    tenant_id=tenant_a,
                ),
            )
        with mgr_ing.scoped_transaction(p_b_seed, enable_hnsw_iterative_scan=False) as conn:
            repo.insert_doc_chunk(
                conn,
                DocChunkRecord(
                    chunk_id=uuid.uuid4(),
                    domain_id=domain_id,
                    doc_id="wire-beta-doc",
                    doc_title="Tenant Beta Wire Isolation Spec",
                    source_uri="urn:wire_smoke:beta",
                    market_scope="ENTERPRISE_DOC",
                    published_date=date(2026, 2, 1),
                    authority_weight=1.0,
                    section_heading="Beta Isolation",
                    contextual_header="Tenant Beta Wire Isolation Spec | Beta Isolation",
                    verbatim_content=sentinel_b,
                    metadata_json={"tenant": "beta"},
                    allowed_scopes=["public", "public_docs", f"domain:{domain_id}"],
                    embedding=[float(x) for x in vec_b],
                    tenant_id=tenant_b,
                ),
            )
        checks_passed += 1

        scopes_iso = ["public", "public_docs", "public_eng", f"domain:{domain_id}"]
        tok_a = _mint_tenant_token(
            client,
            user_id="wire_user_a",
            role="engineer",
            allowed_scopes=scopes_iso,
            tenant_id=tenant_a,
        )
        tok_b = _mint_tenant_token(
            client,
            user_id="wire_user_b",
            role="engineer",
            allowed_scopes=scopes_iso,
            tenant_id=tenant_b,
        )
        hdr_a = {"Authorization": f"Bearer {tok_a}"}
        hdr_b = {"Authorization": f"Bearer {tok_b}"}

        # 1. Cross-tenant wire isolation over Nginx MCP & REST/SSE query
        mcp_meta = {
            "io.modelcontextprotocol/protocolVersion": "2026-07-28",
            "io.modelcontextprotocol/clientCapabilities": {},
        }
        mcp_a = client.post(
            "/mcp/docs/mcp",
            headers={
                **hdr_a,
                "Accept": "application/json, text/event-stream",
                "Content-Type": "application/json",
                "MCP-Protocol-Version": "2026-07-28",
                "MCP-Method": "tools/call",
                "MCP-Name": "search_hybrid_rrf",
            },
            json={
                "jsonrpc": "2.0",
                "id": 101,
                "method": "tools/call",
                "params": {
                    "name": "search_hybrid_rrf",
                    "arguments": {
                        "domain_id": domain_id,
                        "query": "SENTINEL_ALPHA_WIRE_991 SENTINEL_BETA_WIRE_992 isolation",
                        "top_k": 5,
                    },
                    "_meta": mcp_meta,
                },
            },
        )
        assert mcp_a.status_code == 200, mcp_a.text
        hits_a = _extract_mcp_hits(mcp_a)
        hits_a_json = json.dumps(hits_a)
        assert "SENTINEL_ALPHA_WIRE_991" in hits_a_json, hits_a_json[:400]
        assert "SENTINEL_BETA_WIRE_992" not in hits_a_json, hits_a_json[:400]
        assert "wire-beta-doc" not in mcp_a.text
        checks_passed += 1

        mcp_b = client.post(
            "/mcp/docs/mcp",
            headers={
                **hdr_b,
                "Accept": "application/json, text/event-stream",
                "Content-Type": "application/json",
                "MCP-Protocol-Version": "2026-07-28",
                "MCP-Method": "tools/call",
                "MCP-Name": "search_hybrid_rrf",
            },
            json={
                "jsonrpc": "2.0",
                "id": 102,
                "method": "tools/call",
                "params": {
                    "name": "search_hybrid_rrf",
                    "arguments": {
                        "domain_id": domain_id,
                        "query": "SENTINEL_ALPHA_WIRE_991 SENTINEL_BETA_WIRE_992 isolation",
                        "top_k": 5,
                    },
                    "_meta": mcp_meta,
                },
            },
        )
        assert mcp_b.status_code == 200, mcp_b.text
        hits_b = _extract_mcp_hits(mcp_b)
        hits_b_json = json.dumps(hits_b)
        assert "SENTINEL_BETA_WIRE_992" in hits_b_json, hits_b_json[:400]
        assert "SENTINEL_ALPHA_WIRE_991" not in hits_b_json, hits_b_json[:400]
        assert "wire-alpha-doc" not in mcp_b.text
        checks_passed += 1

        sse_trace = f"wire_iso_{uuid.uuid4().hex[:10]}"
        trace_ids_to_clean.append(uuid.uuid5(uuid.NAMESPACE_OID, sse_trace))
        with client.stream(
            "POST",
            "/api/v1/scout/stream",
            headers=hdr_a,
            json={
                "domain_id": domain_id,
                "query": "Inspect SENTINEL_ALPHA_WIRE_991 PostgreSQL 17 RLS isolation",
                "trace_id": sse_trace,
            },
        ) as sse_a:
            assert sse_a.status_code == 200
            raw_sse = sse_a.read().decode("utf-8", errors="replace")
        assert "SENTINEL_BETA_WIRE_992" not in raw_sse
        checks_passed += 1

        # 2. 4-role RBAC matrix over Nginx
        for role_name in ("engineer", "domain_researcher", "product_manager"):
            rtok = _mint_tenant_token(
                client,
                user_id=f"rbac_{role_name}",
                role=role_name,
                allowed_scopes=["public"],
                tenant_id=tenant_a,
            )
            rh = {"Authorization": f"Bearer {rtok}"}
            assert client.get("/api/v1/auth/me", headers=rh).status_code == 200
            assert client.get("/api/v1/admin/audit/verify", headers=rh).status_code == 403
            purge_r = client.post(
                "/api/v1/admin/purge",
                headers=rh,
                json={"domain_id": domain_id, "doc_id": "wire-alpha-doc"},
            )
            assert purge_r.status_code == 403
            checks_passed += 1

        comp_tok = _mint_tenant_token(
            client,
            user_id="rbac_compliance",
            role="compliance_officer",
            allowed_scopes=["public", "audit:compliance"],
            tenant_id=tenant_a,
        )
        comp_audit = client.get(
            "/api/v1/admin/audit/verify", headers={"Authorization": f"Bearer {comp_tok}"}
        )
        assert comp_audit.status_code == 200 and comp_audit.json()["valid"] is True
        checks_passed += 1

        # 3. Signed GitLab webhook -> Redis replay 409 -> worker --once -> query hit
        event_uuid = str(uuid.uuid4())
        wh_payload = json.dumps(
            {
                "object_kind": "push",
                "domain_id": domain_id,
                "after": "b" * 40,
                "project": {"path_with_namespace": "sec/wire-smoke-repo"},
            }
        ).encode("utf-8")
        wh_sig = (
            "sha256="
            + hmac.new(gitlab_secret.encode("utf-8"), wh_payload, hashlib.sha256).hexdigest()
        )
        wh_headers = {
            "Content-Type": "application/json",
            "X-Gitlab-Signature-256": wh_sig,
            "X-Gitlab-Event-UUID": event_uuid,
            "X-Scout-Webhook-Timestamp": f"{time.time():.3f}",
            "X-Scout-Tenant-Id": str(tenant_a),
        }
        wh_ok = client.post("/api/v1/webhooks/gitlab", headers=wh_headers, content=wh_payload)
        assert wh_ok.status_code == 200, wh_ok.text
        assert wh_ok.json()["status"] == "queued"
        checks_passed += 1

        wh_replay = client.post("/api/v1/webhooks/gitlab", headers=wh_headers, content=wh_payload)
        assert wh_replay.status_code == 409, wh_replay.text
        nonce_check = subprocess.run(
            [
                docker_bin,
                "exec",
                "-e",
                "REDISCLI_AUTH=smoke_redis_pw",
                redis_name,
                "redis-cli",
                "KEYS",
                f"*{event_uuid}*",
            ],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            check=True,
        )
        assert event_uuid in nonce_check.stdout
        checks_passed += 1

        queue = PostgresTaskQueue(connection_manager=mgr_ing, default_tenant_id=tenant_a)
        worker = IndexingWorker(
            task_queue=queue,
            repository=repo,
            connection_manager=mgr_ing,
            gitlab_connector=_DocWebhookSmokeConnector(
                doc_content=sentinel_wk, embedding=[float(x) for x in vec_wk]
            ),
            rate_limiter=_FakeRateLimiter(),  # type: ignore[arg-type]
            build_repo_wiki=False,
            allowed_scopes=scopes_iso,
        )
        assert worker.run_once() is True
        q_trace = f"wire_wk_{uuid.uuid4().hex[:10]}"
        trace_ids_to_clean.append(uuid.uuid5(uuid.NAMESPACE_OID, q_trace))
        wk_query = client.post(
            "/api/v1/scout/query",
            headers=hdr_a,
            json={
                "domain_id": domain_id,
                "query": "Inspect SENTINEL_WEBHOOK_WORKER_777 webhook worker indexing",
                "trace_id": q_trace,
            },
        )
        assert wk_query.status_code == 200, wk_query.text
        assert "SENTINEL_WEBHOOK_WORKER_777" in wk_query.text
        checks_passed += 1

        # 4. SCIM 2.0 User/Group provisioning & active=false immediate Bearer revocation (ECS-210)
        scim_hdrs = {
            "Authorization": f"Bearer {scim_token}",
            "X-Scout-Tenant-Id": str(tenant_a),
        }
        scim_uid = f"wire-scim-{tenant_a.hex[:8]}"
        u_resp = client.post(
            "/api/v1/scim/v2/Users",
            headers=scim_hdrs,
            json={
                "id": scim_uid,
                "userName": scim_uid,
                "emails": [{"value": f"{scim_uid}@tenant-a.local", "primary": True}],
                "active": True,
            },
        )
        assert u_resp.status_code == 201, u_resp.text
        g_resp = client.post(
            "/api/v1/scim/v2/Groups",
            headers=scim_hdrs,
            json={
                "id": f"grp-{tenant_a.hex[:8]}",
                "displayName": "Wire Smoke Engineers",
                "members": [{"value": scim_uid, "type": "User"}],
                "mappedScopes": scopes_iso,
            },
        )
        assert g_resp.status_code == 201, g_resp.text
        scim_user_tok = _mint_tenant_token(
            client, user_id=scim_uid, role="engineer", allowed_scopes=scopes_iso, tenant_id=tenant_a
        )
        scim_user_hdrs = {"Authorization": f"Bearer {scim_user_tok}"}
        assert client.get("/api/v1/auth/me", headers=scim_user_hdrs).status_code == 200
        checks_passed += 1

        patch_deprov = client.patch(
            f"/api/v1/scim/v2/Users/{scim_uid}",
            headers=scim_hdrs,
            json={"Operations": [{"op": "replace", "path": "active", "value": False}]},
        )
        assert patch_deprov.status_code == 200 and patch_deprov.json()["active"] is False
        assert client.get("/api/v1/auth/me", headers=scim_user_hdrs).status_code == 403
        assert (
            client.post(
                "/api/v1/scout/query",
                headers=scim_user_hdrs,
                json={"domain_id": domain_id, "query": "Test revoked access"},
            ).status_code
            == 403
        )
        checks_passed += 2

        # 5. Negative wire resilience: bad Host, oversized body, bad bearer, aborted SSE
        bad_host = client.post(
            "/mcp/code/mcp",
            headers={**hdr_a, "Host": "evil.attacker.invalid", "Content-Type": "application/json"},
            content=b'{"jsonrpc":"2.0","id":1,"method":"tools/list"}',
        )
        assert bad_host.status_code in {400, 421}, bad_host.text[:200]
        checks_passed += 1

        oversized = client.post(
            "/api/v1/scout/query",
            headers={**hdr_a, "Content-Type": "application/json"},
            content=json.dumps({"domain_id": domain_id, "query": "x" * 1_600_000}).encode("utf-8"),
        )
        assert oversized.status_code in {413, 422}, oversized.status_code
        checks_passed += 1

        assert (
            client.get(
                "/api/v1/domains", headers={"Authorization": "Bearer malformed.invalid.tok"}
            ).status_code
            == 401
        )
        with client.stream(
            "POST",
            "/api/v1/scout/stream",
            headers=hdr_a,
            json={"domain_id": domain_id, "query": "Inspect SENTINEL_ALPHA_WIRE_991 isolation"},
        ) as partial_sse:
            assert partial_sse.status_code == 200
            for _line in partial_sse.iter_lines():
                break
        assert client.get("/api/v1/health/ready").status_code == 200
        checks_passed += 2

        # 6. Headless Chrome CDP UI smoke (zero console/page errors, zero egress, CSP, 4+ tabs)
        t_ui = time.perf_counter()
        ui_res = run_browser_ui_smoke(base_url)
        browser_ms = round((time.perf_counter() - t_ui) * 1000.0, 2)
        assert ui_res.get("skipped") is False, f"Headless Chrome missing: {ui_res}"
        assert ui_res["console_errors"] == [], f"Console errors: {ui_res['console_errors']}"
        assert ui_res["page_errors"] == [], f"Page errors: {ui_res['page_errors']}"
        assert ui_res["external_egress_urls"] == [], (
            f"External browser egress detected: {ui_res['external_egress_urls']}"
        )
        assert ui_res["csp_present"] is True
        assert len(ui_res["tabs_verified"]) >= 4
        checks_passed += 3

        return {
            "extended_checks_passed": checks_passed,
            "external_egress_requests": len(ui_res["external_egress_urls"]),
            "tabs_verified": ui_res["tabs_verified"],
            "browser_sse_render_ms": browser_ms,
        }
    finally:
        with contextlib.suppress(Exception):
            mgr_ing.close()
        with psycopg.connect(settings.db_admin_url) as admin_conn:
            cleanup_pg_tenants_and_eval_domains(admin_conn, tenant_ids=(tenant_a, tenant_b))
