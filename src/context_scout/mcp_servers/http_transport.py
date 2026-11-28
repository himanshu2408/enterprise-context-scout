"""Stateless MCP HTTP ASGI transport, OAuth protected resource metadata, and Host/Origin checks."""

from __future__ import annotations

import base64
import json
import logging
import os
import re
from collections.abc import Mapping, Sequence
from typing import Any, Final

from fastapi import HTTPException
from mcp.server.mcpserver import MCPServer
from mcp.server.streamable_http_manager import StreamableHTTPSessionManager
from mcp.server.transport_security import TransportSecuritySettings
from mcp_types.version import HANDSHAKE_PROTOCOL_VERSIONS, MODERN_PROTOCOL_VERSIONS
from starlette.responses import JSONResponse, Response
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from context_scout.config import ScoutSettings
from context_scout.schemas.contracts import PrincipalContext
from context_scout.security.betrvg_privacy import pseudonymize_actor_if_enabled
from context_scout.security.rbac import (
    FORBIDDEN_TOOL_ARGUMENTS,
    bind_session_principal,
)
from context_scout.telemetry import (
    ATTR_SCOUT_PRINCIPAL_ID,
    ScoutTelemetryTracer,
    extract_trace_context,
    inject_trace_context,
)

logger = logging.getLogger(__name__)


MCP_PROTOCOL_VERSION_2026_07_28: Final[str] = "2026-07-28"
SUPPORTED_MCP_PROTOCOL_VERSIONS: Final[tuple[str, ...]] = (
    *MODERN_PROTOCOL_VERSIONS,
    *reversed(HANDSHAKE_PROTOCOL_VERSIONS),
)
_CLOUD_TRACE_RE: Final[re.Pattern[str]] = re.compile(
    r"^\s*([0-9a-fA-F]{32})/([0-9]+)(?:;o=([01]))?\s*$"
)
_DEFAULT_ALLOWED_MCP_HOSTS: Final[list[str]] = [
    "127.0.0.1",
    "127.0.0.1:*",
    "localhost",
    "localhost:*",
    "[::1]",
    "[::1]:*",
    "testserver",
    "testserver:*",
    "context-scout-api",
    "context-scout-api:*",
    "*.svc.cluster.local",
    "*.svc.cluster.local:*",
]
_DEFAULT_ALLOWED_MCP_ORIGINS: Final[list[str]] = [
    "http://127.0.0.1",
    "http://127.0.0.1:*",
    "http://localhost",
    "http://localhost:*",
    "http://[::1]",
    "http://[::1]:*",
    "http://testserver",
    "http://context-scout-api",
    "http://context-scout-api:*",
]


def _host_matches_pattern(host: str | None, allowed_hosts: Sequence[str]) -> bool:
    """Validates Host header against exact, `:*` port, and leading `*.` wildcard patterns."""
    if not host:
        return False
    clean_host = host.strip().lower()
    if not clean_host:
        return False

    def _split_host_port(val: str) -> tuple[str, str | None]:
        if val.startswith("["):
            end_br = val.find("]")
            if end_br != -1:
                h_part = val[: end_br + 1]
                rest = val[end_br + 1 :]
                return h_part, rest[1:] if rest.startswith(":") else None
        if ":" in val:
            h_part, p_part = val.rsplit(":", 1)
            return h_part, p_part
        return val, None

    req_name, req_port = _split_host_port(clean_host)
    for raw_pat in allowed_hosts:
        pat = raw_pat.strip().lower()
        if not pat:
            continue
        if pat == clean_host:
            return True
        pat_name, pat_port = _split_host_port(pat)
        port_ok = (pat_port == "*" and req_port is not None) or (pat_port == req_port)
        if not port_ok:
            continue
        if pat_name == req_name:
            return True
        if pat_name.startswith("*.") and len(pat_name) > 2:
            suffix = pat_name[1:]  # '.svc.cluster.local'
            if req_name.endswith(suffix) and len(req_name) > len(suffix):
                return True
    return False


def _origin_matches_pattern(origin: str | None, allowed_origins: Sequence[str]) -> bool:
    """Validates Origin header against exact and `:*` port patterns (empty Origin allowed)."""
    if not origin:
        return True
    clean = origin.strip().lower()
    for raw_pat in allowed_origins:
        pat = raw_pat.strip().lower()
        if not pat:
            continue
        if pat == clean:
            return True
        if pat.endswith(":*") and clean.startswith(pat[:-2] + ":"):
            return True
    return False


def _request_origin_from_scope(scope: Scope) -> str:
    scheme = str(scope.get("scheme") or "http")
    host = ""
    for k, v in scope.get("headers", ()):
        if k.lower() == b"host":
            host = v.decode("latin-1").strip()
            break
    if not host:
        server_info = scope.get("server")
        if isinstance(server_info, tuple) and server_info:
            srv_host = str(server_info[0])
            srv_port = server_info[1] if len(server_info) > 1 else None
            host = f"{srv_host}:{srv_port}" if srv_port else srv_host
        else:
            host = "127.0.0.1"
    return f"{scheme}://{host}"


def _extract_bearer_token_claims(headers: Mapping[str, str]) -> dict[str, Any]:
    """Decodes JSON claims from an already-verified Bearer token (JWT or HMAC payload.sig)."""
    auth = ""
    for k, v in headers.items():
        if k.lower() == "authorization":
            auth = v.strip()
            break
    if not auth.lower().startswith("bearer "):
        return {}
    token = auth[7:].strip()
    if not token:
        return {}
    parts = token.split(".")
    payload_b64 = parts[1] if len(parts) == 3 else (parts[0] if len(parts) == 2 else "")
    if not payload_b64:
        return {}
    try:
        padded = payload_b64 + "=" * (-len(payload_b64) % 4)
        decoded = json.loads(base64.urlsafe_b64decode(padded.encode("ascii")).decode("utf-8"))
        return decoded if isinstance(decoded, dict) else {}
    except Exception:
        return {}


def _token_matches_expected_resource(claims: Mapping[str, Any], expected_resource: str) -> bool:
    """Checks RFC 8707 `resource` or `aud` claim matches the configured expected resource URI."""
    target = expected_resource.strip().rstrip("/")
    if not target:
        return True
    for claim_key in ("resource", "aud"):
        val = claims.get(claim_key)
        if isinstance(val, str) and val.strip().rstrip("/") == target:
            return True
        if (
            isinstance(val, Sequence)
            and not isinstance(val, (str, bytes))
            and any(isinstance(item, str) and item.strip().rstrip("/") == target for item in val)
        ):
            return True
    return False


def build_oauth_protected_resource_metadata(
    request_origin: str,
    *,
    settings: ScoutSettings | None = None,
    resource_path: str = "/mcp",
) -> dict[str, Any]:
    """Builds RFC 9728 OAuth 2.0 Protected Resource Metadata for stateless MCP endpoints."""
    cfg = settings or ScoutSettings()
    expected = (cfg.mcp_expected_resource or "").strip()
    resource_id = expected or f"{request_origin.rstrip('/')}{resource_path}"
    issuer = (
        os.environ.get("SCOUT_OIDC_ISSUER", "").strip()
        or getattr(cfg, "oidc_issuer", None)
        or request_origin.rstrip("/")
    )
    return {
        "resource": resource_id,
        "authorization_servers": [str(issuer).rstrip("/")],
        "bearer_methods_supported": ["header"],
        "scopes_supported": ["mcp:tools:read", "public_eng", "public_docs"],
    }


def parse_cloud_trace_to_traceparent(cloud_trace: str | None) -> str | None:
    """Converts GCP X-Cloud-Trace-Context (<trace_hex>/<span_dec>;o=<0|1>) to W3C traceparent."""
    if not cloud_trace or not cloud_trace.strip():
        return None
    m = _CLOUD_TRACE_RE.match(cloud_trace)
    if m is None:
        return None
    trace_hex = m.group(1).lower()
    span_dec = int(m.group(2))
    if span_dec <= 0 or trace_hex == "0" * 32:
        return None
    span_hex = f"{span_dec & 0xFFFFFFFFFFFFFFFF:016x}"
    if span_hex == "0" * 16:
        span_hex = "0000000000000001"
    sampled = "01" if (m.group(3) in (None, "1")) else "00"
    return f"00-{trace_hex}-{span_hex}-{sampled}"


def resolve_traceparent_from_headers(
    headers: Mapping[str, str],
    body_payload: Mapping[str, Any] | None = None,
) -> str | None:
    """Extracts W3C traceparent from HTTP headers, Cloud Trace header, or JSON-RPC _meta."""
    for k, v in headers.items():
        if k.lower() == "traceparent" and v.strip():
            return v.strip()
    for k, v in headers.items():
        if k.lower() == "x-cloud-trace-context":
            converted = parse_cloud_trace_to_traceparent(v)
            if converted:
                return converted
    if isinstance(body_payload, Mapping):
        params = body_payload.get("params")
        if isinstance(params, Mapping):
            meta = params.get("_meta")
            if isinstance(meta, Mapping) and isinstance(meta.get("traceparent"), str):
                tp = str(meta["traceparent"]).strip()
                if tp:
                    return tp
    return None


def build_mcp_well_known_metadata(
    server: MCPServer,
    *,
    endpoint_path: str = "/mcp",
    server_name: str | None = None,
    include_tool_schemas: bool = True,
    resource_metadata_url: str = "/.well-known/oauth-protected-resource",
) -> dict[str, Any]:
    """Builds SEP-2243 /.well-known/mcp discovery metadata for stateless MCP 2026-07-28."""
    resolved_name = server_name or getattr(server, "name", None) or "enterprise-context-scout"
    tools_desc: list[dict[str, Any]] = []
    tool_names: list[str] = []
    tool_mgr = getattr(server, "_tool_manager", None)
    if tool_mgr is not None and hasattr(tool_mgr, "list_tools"):
        for tool in tool_mgr.list_tools():
            tool_names.append(tool.name)
            if not include_tool_schemas:
                continue
            raw_props = (
                dict(tool.parameters.get("properties", {}))
                if isinstance(getattr(tool, "parameters", None), dict)
                else {}
            )
            sanitized_props = {
                k: v for k, v in raw_props.items() if k.lower() not in FORBIDDEN_TOOL_ARGUMENTS
            }
            tools_desc.append(
                {
                    "name": tool.name,
                    "description": tool.description or "",
                    "inputSchema": {
                        "type": "object",
                        "properties": sanitized_props,
                    },
                }
            )
    payload: dict[str, Any] = {
        "server": resolved_name,
        "protocolVersion": MCP_PROTOCOL_VERSION_2026_07_28,
        "supportedProtocolVersions": list(SUPPORTED_MCP_PROTOCOL_VERSIONS),
        "transport": {
            "type": "streamable-http",
            "stateless": True,
            "endpoint": endpoint_path,
            "sep": "SEP-2575",
        },
        "discovery": {"sep": "SEP-2243"},
        "capabilities": {
            "tools": {"listChanged": False},
            "tracing": {
                "sep": "SEP-2663",
                "w3cTraceContext": True,
                "cloudTraceCompatible": True,
            },
        },
        "authentication": {
            "outOfBandOnly": True,
            "schemes": ["CloudIAP", "OIDC_JWKS_Bearer", "HMAC_Bearer"],
            "resourceMetadataUrl": resource_metadata_url,
        },
        "schemasRedacted": not include_tool_schemas,
        "toolCount": len(tool_names),
        "tools": tools_desc,
    }
    if not include_tool_schemas:
        payload["toolNames"] = tool_names
    return payload


_SINGLE_AUTH_HEADERS: Final[frozenset[str]] = frozenset(
    {"authorization", "x-goog-iap-jwt-assertion"}
)
_SINGLE_CONTEXT_HEADERS: Final[frozenset[str]] = frozenset(
    {
        "x-principal-tenant-id",
        "x-scout-tenant-id",
        "x-principal-user-id",
        "x-principal-role",
        "x-principal-scopes",
        "mcp-session-id",
        "mcp-protocol-version",
    }
)


def _rewrite_headers(
    raw_headers: Sequence[tuple[bytes, bytes]],
    updates: Mapping[str, str],
) -> list[tuple[bytes, bytes]]:
    lower_updates = {k.lower().encode("latin-1"): v.encode("latin-1") for k, v in updates.items()}
    out: list[tuple[bytes, bytes]] = [
        (k, v) for k, v in raw_headers if k.lower() not in lower_updates
    ]
    for k_bytes, v_bytes in lower_updates.items():
        out.append((k_bytes, v_bytes))
    return out


class _StatelessMCPHTTPASGIApp:
    """ASGI wrapper enforcing SEP-2575 stateless MCP 2026-07-28, SEP-2243, SEP-2663, and SEC-04."""

    def __init__(
        self,
        server: MCPServer,
        *,
        streamable_http_path: str = "/mcp",
        json_response: bool = True,
        allowed_hosts: Sequence[str] | None = None,
        allowed_origins: Sequence[str] | None = None,
        require_auth: bool = True,
        settings: ScoutSettings | None = None,
    ) -> None:
        self.server = server
        self.streamable_http_path = streamable_http_path
        self.json_response = json_response
        self.require_auth = require_auth
        self._explicit_settings = settings
        cfg = settings or ScoutSettings()
        resolved_hosts = (
            list(allowed_hosts)
            if allowed_hosts is not None
            else (list(cfg.mcp_allowed_hosts) or list(_DEFAULT_ALLOWED_MCP_HOSTS))
        )
        resolved_origins = (
            list(allowed_origins)
            if allowed_origins is not None
            else (list(cfg.mcp_allowed_origins) or list(_DEFAULT_ALLOWED_MCP_ORIGINS))
        )
        self._allowed_hosts_patterns = resolved_hosts
        self._allowed_origins_patterns = resolved_origins
        self.security_settings = TransportSecuritySettings(
            enable_dns_rebinding_protection=True,
            allowed_hosts=resolved_hosts,
            allowed_origins=resolved_origins,
        )
        self.starlette_app = server.streamable_http_app(
            streamable_http_path=streamable_http_path,
            json_response=json_response,
            stateless_http=True,
            transport_security=self.security_settings,
        )

    def _active_settings(self) -> ScoutSettings:
        return self._explicit_settings if self._explicit_settings is not None else ScoutSettings()

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.starlette_app(scope, receive, send)
            return

        path = str(scope.get("path") or "").rstrip("/") or "/"
        method = str(scope.get("method") or "GET").upper()
        req_origin = _request_origin_from_scope(scope)
        resource_meta_url = f"{req_origin}/.well-known/oauth-protected-resource"
        www_auth_value = f'Bearer resource_metadata="{resource_meta_url}"'

        raw_headers = list(scope.get("headers", ()))
        folded_headers: dict[str, str] = {}
        seen_keys: set[str] = set()
        for raw_k, raw_v in raw_headers:
            k_lower = raw_k.decode("latin-1").lower()
            v_str = raw_v.decode("latin-1")
            if k_lower in _SINGLE_AUTH_HEADERS and k_lower in seen_keys:
                err_resp = JSONResponse(
                    {"error": f"Duplicate authentication header '{k_lower}' is not permitted."},
                    status_code=401,
                    headers={"WWW-Authenticate": www_auth_value},
                )
                await err_resp(scope, receive, send)
                return
            if k_lower in _SINGLE_CONTEXT_HEADERS and k_lower in seen_keys:
                err_resp = JSONResponse(
                    {"error": f"Duplicate header '{k_lower}' is not permitted."},
                    status_code=400,
                )
                await err_resp(scope, receive, send)
                return
            seen_keys.add(k_lower)
            folded_headers.setdefault(k_lower, v_str)

        # Enforce configurable Host/Origin protection (ECS-001) across exact, :*, and *.suffix rules
        req_host = folded_headers.get("host")
        if self.security_settings.enable_dns_rebinding_protection:
            if not _host_matches_pattern(req_host, self._allowed_hosts_patterns):
                resp421 = Response("Invalid Host header", status_code=421)
                await resp421(scope, receive, send)
                return
            req_origin_hdr = folded_headers.get("origin")
            if not _origin_matches_pattern(req_origin_hdr, self._allowed_origins_patterns):
                resp403 = Response("Invalid Origin header", status_code=403)
                await resp403(scope, receive, send)
                return

        active_settings = self._active_settings()

        # RFC 9728 OAuth 2.0 Protected Resource Metadata
        if method == "GET" and (
            path == "/.well-known/oauth-protected-resource"
            or "/.well-known/oauth-protected-resource" in path
        ):
            prm = build_oauth_protected_resource_metadata(
                req_origin,
                settings=active_settings,
                resource_path=self.streamable_http_path,
            )
            resp = JSONResponse(prm, headers={"Cache-Control": "no-store"})
            await resp(scope, receive, send)
            return

        # SEP-2243 capability discovery (schema exposure gated on auth or setting)
        if method == "GET" and (
            path in {"/.well-known/mcp", "/.well-known/mcp.json"}
            or path.endswith("/.well-known/mcp")
            or path.endswith("/.well-known/mcp.json")
        ):
            env_pub = os.environ.get("SCOUT_MCP_PUBLIC_TOOL_SCHEMAS", "").strip().lower()
            include_schemas = bool(active_settings.mcp_public_tool_schemas) or env_pub in {
                "1",
                "true",
                "yes",
            }
            if not include_schemas and (
                "authorization" in folded_headers or "x-goog-iap-jwt-assertion" in folded_headers
            ):
                from context_scout.api.dependencies import authenticate_headers

                try:
                    authenticate_headers(folded_headers)
                    include_schemas = True
                except HTTPException:
                    include_schemas = False
            metadata = build_mcp_well_known_metadata(
                self.server,
                endpoint_path=self.streamable_http_path,
                include_tool_schemas=include_schemas,
                resource_metadata_url="/.well-known/oauth-protected-resource",
            )
            resp = JSONResponse(metadata, headers={"Cache-Control": "no-store"})
            await resp(scope, receive, send)
            return

        # SEP-2575 strict stateless check: prohibit sticky session state
        if "mcp-session-id" in folded_headers:
            err_resp = JSONResponse(
                {
                    "jsonrpc": "2.0",
                    "id": None,
                    "error": {
                        "code": -32600,
                        "message": (
                            "Stateless MCP 2026-07-28 (SEP-2575) prohibits sticky "
                            "Mcp-Session-Id headers."
                        ),
                    },
                },
                status_code=400,
            )
            await err_resp(scope, receive, send)
            return

        # Out-of-band auth (Cloud IAP / OIDC JWKS / HMAC Bearer) + RFC 8707 aud/resource check
        principal: PrincipalContext | None = None
        if self.require_auth:
            from context_scout.api.dependencies import authenticate_headers

            try:
                principal = authenticate_headers(folded_headers)
            except HTTPException as exc:
                hdrs = {"WWW-Authenticate": www_auth_value} if exc.status_code == 401 else {}
                err_resp = JSONResponse(
                    {"error": str(exc.detail)},
                    status_code=exc.status_code,
                    headers=hdrs,
                )
                await err_resp(scope, receive, send)
                return

            expected_res = (
                os.environ.get("SCOUT_MCP_EXPECTED_RESOURCE")
                or active_settings.mcp_expected_resource
                or ""
            ).strip()
            if expected_res:
                claims = _extract_bearer_token_claims(folded_headers)
                if not _token_matches_expected_resource(claims, expected_res):
                    err_resp = JSONResponse(
                        {
                            "error": (
                                "Bearer token aud/resource claim does not match "
                                f"expected MCP resource '{expected_res}'."
                            )
                        },
                        status_code=401,
                        headers={"WWW-Authenticate": www_auth_value},
                    )
                    await err_resp(scope, receive, send)
                    return

        if method == "GET":
            err_resp = JSONResponse(
                {
                    "jsonrpc": "2.0",
                    "id": None,
                    "error": {
                        "code": -32600,
                        "message": (
                            "Method Not Allowed: Stateless MCP 2026-07-28 (SEP-2575) does not "
                            "support standalone GET SSE streams; use POST."
                        ),
                    },
                },
                status_code=405,
                headers={"Allow": "POST"},
            )
            await err_resp(scope, receive, send)
            return

        # Read HTTP body once for SEP-2663 _meta traceparent inspection & replay
        body_chunks: list[bytes] = []
        if method == "POST":
            while True:
                msg = await receive()
                if msg["type"] != "http.request":
                    break
                body_chunks.append(msg.get("body", b""))
                if not msg.get("more_body", False):
                    break
        body_bytes = b"".join(body_chunks)

        decoded_body: dict[str, Any] | None = None
        if body_bytes:
            try:
                parsed = json.loads(body_bytes.decode("utf-8"))
                if isinstance(parsed, dict):
                    decoded_body = parsed
            except (UnicodeDecodeError, ValueError, RecursionError):
                decoded_body = None

        inbound_tp = resolve_traceparent_from_headers(folded_headers, decoded_body)
        parent_ctx = extract_trace_context({"traceparent": inbound_tp}) if inbound_tp else None

        rpc_method = str(decoded_body.get("method") or "") if isinstance(decoded_body, dict) else ""
        rpc_params = decoded_body.get("params") if isinstance(decoded_body, dict) else None
        tool_name = (
            str(rpc_params.get("name") or "")
            if isinstance(rpc_params, dict) and rpc_params.get("name")
            else ""
        )
        req_proto = folded_headers.get("mcp-protocol-version") or (
            str(rpc_params.get("_meta", {}).get("io.modelcontextprotocol/protocolVersion") or "")
            if isinstance(rpc_params, dict) and isinstance(rpc_params.get("_meta"), dict)
            else ""
        )

        tracer = ScoutTelemetryTracer.get_instance()
        span_name = f"mcp.http.{rpc_method or method.lower()}"
        with tracer.tracer.start_as_current_span(span_name, context=parent_ctx) as span:
            span.set_attribute("mcp.stateless", True)
            if rpc_method:
                span.set_attribute("mcp.method.name", rpc_method)
            if req_proto:
                span.set_attribute("mcp.protocol.version", req_proto)
            if tool_name:
                span.set_attribute("gen_ai.tool.name", tool_name)
            if principal is not None:
                safe_pid = pseudonymize_actor_if_enabled(principal.user_id, principal.tenant_id)
                span.set_attribute(ATTR_SCOUT_PRINCIPAL_ID, safe_pid)

            carrier = inject_trace_context({})
            active_tp = carrier.get("traceparent") or inbound_tp or ""

            # Propagate traceparent into body params._meta for mcp.server._otel middleware
            forwarded_body = body_bytes
            if (
                active_tp
                and isinstance(decoded_body, dict)
                and isinstance(decoded_body.get("params"), dict)
                and isinstance(decoded_body["params"].get("_meta"), dict)
                and not decoded_body["params"]["_meta"].get("traceparent")
            ):
                decoded_body["params"]["_meta"]["traceparent"] = active_tp
                forwarded_body = json.dumps(decoded_body).encode("utf-8")

            header_updates: dict[str, str] = {}
            if active_tp:
                header_updates["traceparent"] = active_tp
            if forwarded_body is not body_bytes:
                header_updates["content-length"] = str(len(forwarded_body))

            modified_scope = dict(scope)
            if header_updates:
                modified_scope["headers"] = _rewrite_headers(raw_headers, header_updates)

            body_sent = False

            async def replay_receive() -> Message:
                nonlocal body_sent
                if not body_sent:
                    body_sent = True
                    return {"type": "http.request", "body": forwarded_body, "more_body": False}
                return await receive()

            active_receive = replay_receive if method == "POST" else receive

            async def wrapped_send(message: Message) -> None:
                if message["type"] == "http.response.start":
                    resp_headers = list(message.get("headers", ()))
                    extra: dict[str, str] = {}
                    if active_tp:
                        extra["traceparent"] = active_tp
                    if req_proto == MCP_PROTOCOL_VERSION_2026_07_28:
                        extra["mcp-protocol-version"] = MCP_PROTOCOL_VERSION_2026_07_28
                    if extra:
                        message = {
                            **message,
                            "headers": _rewrite_headers(resp_headers, extra),
                        }
                await send(message)

            async def _dispatch() -> None:
                effective_security = self.security_settings
                if req_host and req_host not in effective_security.allowed_hosts:
                    effective_security = TransportSecuritySettings(
                        enable_dns_rebinding_protection=effective_security.enable_dns_rebinding_protection,
                        allowed_hosts=[*effective_security.allowed_hosts, req_host],
                        allowed_origins=list(effective_security.allowed_origins),
                    )
                session_mgr = getattr(self.server._lowlevel_server, "_session_manager", None)
                if (
                    session_mgr is not None
                    and getattr(session_mgr, "_task_group", None) is not None
                    and effective_security is self.security_settings
                ):
                    await self.starlette_app(modified_scope, active_receive, wrapped_send)
                    return
                # Stateless fallback when ASGI runs without lifespan startup or wildcard host
                per_req_mgr = StreamableHTTPSessionManager(
                    app=self.server._lowlevel_server,
                    json_response=self.json_response,
                    stateless=True,
                    security_settings=effective_security,
                )
                async with per_req_mgr.run():
                    await per_req_mgr.handle_request(modified_scope, active_receive, wrapped_send)

            if principal is not None:
                with bind_session_principal(principal):
                    await _dispatch()
            else:
                await _dispatch()


def create_stateless_mcp_http_app(
    server: MCPServer,
    *,
    streamable_http_path: str = "/mcp",
    json_response: bool = True,
    allowed_hosts: Sequence[str] | None = None,
    allowed_origins: Sequence[str] | None = None,
    require_auth: bool = True,
    settings: ScoutSettings | None = None,
) -> ASGIApp:
    """Wraps an MCPServer in stateless Streamable HTTP 2026-07-28 ASGI transport."""
    return _StatelessMCPHTTPASGIApp(
        server,
        streamable_http_path=streamable_http_path,
        json_response=json_response,
        allowed_hosts=allowed_hosts,
        allowed_origins=allowed_origins,
        require_auth=require_auth,
        settings=settings,
    )
