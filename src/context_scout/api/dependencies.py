"""FastAPI dependencies: Out-of-band principal extraction (SEC-04), registries, and stores."""

from __future__ import annotations

import ast
import base64
import hashlib
import hmac
import json
import logging
import os
import re
import threading
import time
import uuid
from collections.abc import Mapping
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any, Final

from fastapi import Depends, Header, HTTPException
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

if TYPE_CHECKING:
    from context_scout.agents.scout_workflow import LocalGemmaClient

from context_scout.agents.domain_registry import DomainRegistry
from context_scout.api.singletons import (
    get_reranker_singleton,
    get_session_manager_singleton,
    get_workflow_singleton,
    init_app_singletons,
    reset_app_singletons,
    shutdown_app_singletons,
)
from context_scout.config import (
    ScoutSettings,
    get_normalized_environment,
    get_storage_backend,
)
from context_scout.db.repositories import (
    ASTSymbolRecord,
    CodeFileRecord,
    InMemoryRLSRepository,
)
from context_scout.db.session import get_query_pool
from context_scout.plugins.registry import PluginRegistry
from context_scout.retrieval.embedder import get_embedding_provider
from context_scout.schemas.contracts import (
    DEFAULT_TENANT_ID,
    ImplementationContextPack,
    PrincipalContext,
    RoleType,
)
from context_scout.security.betrvg_privacy import BetrVGPrivacyGuard
from context_scout.security.oidc_iap_auth import (
    AuthVerificationError,
    CloudIAPVerifier,
    OIDCJWKSVerifier,
    build_iap_verifier_from_env,
    build_oidc_verifier_from_env,
)
from context_scout.security.permission_mirror import _StdlibRESP2Client
from context_scout.security.rbac import _CURRENT_PRINCIPAL
from context_scout.telemetry import ScoutTelemetryTracer

logger = logging.getLogger(__name__)

_REQUEST_PRINCIPAL_SLOT: Final[ContextVar[list[PrincipalContext] | None]] = ContextVar(
    "scout_request_principal_slot",
    default=None,
)


def _record_authenticated_principal(principal: PrincipalContext) -> None:
    """Binds authenticated principal into ContextVar and per-request mutable holder."""
    _CURRENT_PRINCIPAL.set(principal)
    slot = _REQUEST_PRINCIPAL_SLOT.get()
    if slot is not None:
        slot.clear()
        slot.append(principal)


DEFAULT_ROLE_SCOPES: Final[dict[RoleType, list[str]]] = {
    RoleType.ENGINEER: [
        "public",
        "public_eng",
        "public_docs",
        "public_de",
        "public_polyglot",
        "repo:code_architecture_scout",
        "repo:polyglot_code_scout",
        "domain:data_engineering",
        "domain:data_engineering_scout",
        "domain:code_architecture_scout",
        "domain:enterprise_docs_scout",
    ],
    RoleType.DOMAIN_RESEARCHER: [
        "public",
        "public_docs",
        "public_de",
        "docs_restricted",
        "corpus:enterprise_docs",
        "domain:data_engineering",
        "domain:data_engineering_scout",
        "domain:enterprise_docs_scout",
    ],
    RoleType.PRODUCT_MANAGER: [
        "public",
        "public_eng",
        "public_docs",
        "public_de",
        "public_polyglot",
        "domain:data_engineering",
        "domain:data_engineering_scout",
        "domain:code_architecture_scout",
        "domain:enterprise_docs_scout",
    ],
    RoleType.COMPLIANCE_OFFICER: [
        "public",
        "public_eng",
        "public_docs",
        "public_de",
        "public_polyglot",
        "docs_restricted",
        "audit:compliance",
        "domain:data_engineering",
        "domain:data_engineering_scout",
        "domain:code_architecture_scout",
        "domain:enterprise_docs_scout",
    ],
}


DEFAULT_AUTH_HMAC_SECRET: Final[str] = "scout-dev-hmac-secret-override-in-prod-sec04"

INSECURE_DEFAULT_SECRETS: Final[frozenset[str]] = frozenset(
    {
        "scout-dev-hmac-secret-override-in-prod-sec04",
        "scout-dev-secret-key-change-in-production",
        "changeme",
        "secret",
        "dev-secret",
        "insecure-default-secret",
    }
)


def is_development_environment() -> bool:
    """Returns True strictly when running in development/local/test mode."""
    return get_normalized_environment() == "development"


def is_production_environment() -> bool:
    """Detects whether context-scout is operating in a non-development environment."""
    return not is_development_environment()


def _resolve_auth_secret(secret_key: str | None = None) -> bytes:
    """Resolves HMAC secret key with absolute fail-closed safety enforcement.

    Implements SEC-VULN-01 / Critical B fail-closed authentication.

    Fails closed by default:
    - In production (is_production_environment() is True), SCOUT_ALLOW_INSECURE_DEV_SECRET
      is strictly IGNORED. Any unset secret, secret in INSECURE_DEFAULT_SECRETS, or
      secret shorter than 32 characters (whether from SCOUT_AUTH_HMAC_SECRET or an
      explicit secret_key) unconditionally raises a fatal RuntimeError.
    - In non-production environments:
      - If an explicit non-empty secret_key argument is passed (e.g., for testing or
        crafting adversarial test tokens), it is accepted directly and logs a warning
        when matching INSECURE_DEFAULT_SECRETS.
      - Otherwise, SCOUT_AUTH_HMAC_SECRET must be >=32 characters and not in
        INSECURE_DEFAULT_SECRETS; if unset, empty, weak (<32 characters), or in
        INSECURE_DEFAULT_SECRETS, it raises RuntimeError unless
        SCOUT_ALLOW_INSECURE_DEV_SECRET is explicitly set to 'true' ('1', 'true', 'yes').
    """
    is_prod = is_production_environment()
    allow_insecure = not is_prod and os.environ.get(
        "SCOUT_ALLOW_INSECURE_DEV_SECRET", "false"
    ).strip().lower() in {"1", "true", "yes"}

    # 1. Caller passed an explicit secret_key (e.g. testing or programmatic injection)
    if secret_key is not None and len(secret_key) > 0:
        raw_key = secret_key
        if is_prod and (raw_key in INSECURE_DEFAULT_SECRETS or len(raw_key) < 32):
            raise RuntimeError(
                "Insecure default or weak HMAC secret detected in production environment. "
                "A cryptographically secure SCOUT_AUTH_HMAC_SECRET (minimum 32 characters) "
                "must be configured in production (SEC-VULN-01)."
            )
        if raw_key in INSECURE_DEFAULT_SECRETS:
            logger.warning(
                "Using known insecure development HMAC secret key. "
                "This is insecure and strictly prohibited in production environments."
            )
        return raw_key.encode("utf-8")

    # 2. Check environment variable SCOUT_AUTH_HMAC_SECRET
    env_secret = os.environ.get("SCOUT_AUTH_HMAC_SECRET")
    if env_secret is None or not env_secret.strip():
        # In production, dev override is banned: unconditionally fail closed
        if is_prod:
            raise RuntimeError(
                "Insecure default or weak HMAC secret detected in production environment. "
                "A cryptographically secure SCOUT_AUTH_HMAC_SECRET (minimum 32 characters) "
                "must be configured in production (SEC-VULN-01)."
            )
        # In non-production, allow insecure dev secret only if explicitly opted in
        if allow_insecure:
            logger.warning(
                "Using default development HMAC secret for SCOUT_AUTH_HMAC_SECRET because "
                "SCOUT_ALLOW_INSECURE_DEV_SECRET is explicitly set. "
                "This is insecure and strictly prohibited in production environments."
            )
            return DEFAULT_AUTH_HMAC_SECRET.encode("utf-8")

        raise RuntimeError(
            "SCOUT_AUTH_HMAC_SECRET is unset or empty. Context Scout enforces fail-closed "
            "authentication: you must configure a cryptographically secure secret "
            "(minimum 32 characters) via SCOUT_AUTH_HMAC_SECRET, or explicitly set "
            "SCOUT_ALLOW_INSECURE_DEV_SECRET='true' for local development."
        )

    # 3. Environment secret is present: validate length and insecurity
    raw_env = env_secret.strip()
    if is_prod and (raw_env in INSECURE_DEFAULT_SECRETS or len(raw_env) < 32):
        raise RuntimeError(
            "Insecure default or weak HMAC secret detected in production environment. "
            "A cryptographically secure SCOUT_AUTH_HMAC_SECRET (minimum 32 characters) "
            "must be configured in production (SEC-VULN-01)."
        )

    if (
        not is_prod
        and not allow_insecure
        and (raw_env in INSECURE_DEFAULT_SECRETS or len(raw_env) < 32)
    ):
        raise RuntimeError(
            "Insecure or weak HMAC secret detected in SCOUT_AUTH_HMAC_SECRET "
            "(minimum 32 characters). Context Scout enforces fail-closed "
            "authentication unless SCOUT_ALLOW_INSECURE_DEV_SECRET='true' "
            "is explicitly configured."
        )

    if raw_env in INSECURE_DEFAULT_SECRETS:
        logger.warning(
            "Using default development HMAC secret for SCOUT_AUTH_HMAC_SECRET. "
            "This is insecure and strictly prohibited in production environments."
        )

    return raw_env.encode("utf-8")


def validate_auth_secret() -> bytes:
    """Validates application HMAC authentication configuration fail-closed on startup."""
    has_external_idp = bool(
        os.environ.get("SCOUT_IAP_EXPECTED_AUDIENCE", "").strip()
        or os.environ.get("SCOUT_OIDC_ISSUER", "").strip()
        or os.environ.get("SCOUT_OIDC_JWKS_URL", "").strip()
    )
    has_hmac_env = bool(os.environ.get("SCOUT_AUTH_HMAC_SECRET", "").strip())
    if has_external_idp and not has_hmac_env:
        return b""
    return _resolve_auth_secret()


def create_signed_principal_token(
    user_id: str,
    role: str | RoleType,
    allowed_scopes: list[str],
    secret_key: str | None = None,
    ttl_seconds: int = 3600,
    max_session_paid_tokens: int = 50_000,
    tenant_id: uuid.UUID | str = DEFAULT_TENANT_ID,
) -> str:
    """Create an HMAC-SHA256 signed principal attestation token (SEC-04)."""
    role_val = role.value if isinstance(role, RoleType) else str(role).strip().lower()
    tenant_uuid = tenant_id if isinstance(tenant_id, uuid.UUID) else uuid.UUID(str(tenant_id))
    now_ts = int(time.time())
    payload = {
        "sub": user_id.strip(),
        "role": role_val,
        "scopes": list(allowed_scopes),
        "tid": str(tenant_uuid),
        "max_tokens": max_session_paid_tokens,
        "iat": now_ts,
        "exp": now_ts + ttl_seconds,
    }
    payload_bytes = json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8")
    b64_payload = base64.urlsafe_b64encode(payload_bytes).decode("ascii").rstrip("=")
    sig = hmac.new(
        _resolve_auth_secret(secret_key),
        b64_payload.encode("ascii"),
        hashlib.sha256,
    ).hexdigest()
    return f"{b64_payload}.{sig}"


def verify_signed_principal_token(
    token: str,
    secret_key: str | None = None,
) -> PrincipalContext:
    """Verify an HMAC-SHA256 signed principal token and return PrincipalContext (SEC-04)."""
    parts = token.strip().split(".")
    if len(parts) != 2 or not parts[0] or not parts[1]:
        raise HTTPException(
            status_code=401,
            detail="Malformed signed principal token (expected '<payload>.<hmac_sha256>').",
        )
    b64_payload, provided_sig = parts
    expected_sig = hmac.new(
        _resolve_auth_secret(secret_key),
        b64_payload.encode("ascii"),
        hashlib.sha256,
    ).hexdigest()
    if not hmac.compare_digest(provided_sig, expected_sig):
        raise HTTPException(
            status_code=401,
            detail="Invalid HMAC-SHA256 signature on principal token (SEC-04).",
        )
    pad = "=" * (-len(b64_payload) % 4)
    try:
        raw_json = base64.urlsafe_b64decode((b64_payload + pad).encode("ascii"))
        data = json.loads(raw_json.decode("utf-8"))
    except Exception:
        raise HTTPException(
            status_code=401,
            detail="Invalid base64/JSON payload in signed principal token.",
        ) from None

    exp = int(data.get("exp", 0))
    if time.time() > exp:
        raise HTTPException(
            status_code=401,
            detail="Signed principal token has expired (SEC-04).",
        )
    try:
        role = RoleType(str(data.get("role", "")).lower())
    except ValueError:
        raise HTTPException(
            status_code=401,
            detail="Invalid role inside signed principal token.",
        ) from None

    scopes_raw = data.get("scopes")
    scopes = (
        [str(s).strip() for s in scopes_raw if str(s).strip()]
        if isinstance(scopes_raw, list) and scopes_raw
        else list(DEFAULT_ROLE_SCOPES[role])
    )
    raw_tid = data.get("tid")
    try:
        tenant_uuid = uuid.UUID(str(raw_tid)) if raw_tid else DEFAULT_TENANT_ID
    except ValueError:
        raise HTTPException(
            status_code=401,
            detail="Invalid tenant_id inside signed principal token.",
        ) from None

    principal = PrincipalContext(
        user_id=str(data.get("sub") or "authenticated_user").strip(),
        role=role,
        allowed_scopes=scopes,
        tenant_id=tenant_uuid,
        max_session_paid_tokens=int(data.get("max_tokens", 50_000)),
    )
    if "\x00" in principal.user_id or any("\x00" in s for s in principal.allowed_scopes):
        raise HTTPException(
            status_code=401,
            detail="Invalid NUL byte inside signed principal token.",
        )
    if any(s.strip().lower().startswith("system:") for s in principal.allowed_scopes):
        raise HTTPException(
            status_code=403,
            detail="Reserved internal 'system:*' scopes are forbidden on bearer tokens (ASI03).",
        )
    from context_scout.security.scim import get_scim_directory_service

    if get_scim_directory_service().is_user_deactivated(principal.tenant_id, principal.user_id):
        raise HTTPException(
            status_code=403,
            detail="Principal has been deactivated via SCIM 2.0 (ASI03).",
        )
    return BetrVGPrivacyGuard().apply_to_principal(principal)


def _header_get(headers: Mapping[str, str], target: str) -> str | None:
    target_l = target.lower()
    for k, v in headers.items():
        if k.lower() == target_l:
            return v
    return None


def _parse_optional_tenant_id(raw_tid: str | None) -> uuid.UUID | None:
    if not raw_tid or not raw_tid.strip():
        return None
    try:
        return uuid.UUID(raw_tid.strip())
    except ValueError:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid X-Principal-Tenant-Id UUID: {raw_tid!r}.",
        ) from None


def _authenticate_principal_components(
    *,
    x_principal_user_id: str | None = "demo_engineer",
    x_principal_role: str | None = "engineer",
    x_principal_scopes: str | None = None,
    authorization: str | None = None,
    x_goog_iap_jwt_assertion: str | None = None,
    x_principal_tenant_id: str | None = None,
    iap_verifier: CloudIAPVerifier | None = None,
    oidc_verifier: OIDCJWKSVerifier | None = None,
) -> PrincipalContext:
    # 1. Google Cloud IAP ES256 assertion takes precedence (never falls back on failure)
    # Never trust untrusted X-Principal-Tenant-Id header when authenticating via IAP/OIDC (ASI03).
    if x_goog_iap_jwt_assertion and x_goog_iap_jwt_assertion.strip():
        verifier = iap_verifier or build_iap_verifier_from_env()
        try:
            principal = verifier.verify(
                x_goog_iap_jwt_assertion.strip(),
            )
        except AuthVerificationError as exc:
            raise HTTPException(status_code=exc.status_code, detail=exc.detail) from None
        _record_authenticated_principal(principal)
        return principal

    # 2. Signed Bearer token (3-part OIDC JWKS JWT or 2-part HMAC attestation token)
    if authorization and authorization.strip():
        auth_val = authorization.strip()
        if not auth_val.lower().startswith("bearer "):
            raise HTTPException(
                status_code=401,
                detail="Authorization header must use 'Bearer <signed_token>' scheme.",
            )
        raw_token = auth_val[7:].strip()
        if raw_token.count(".") == 2:
            verifier_oidc = oidc_verifier or build_oidc_verifier_from_env()
            if verifier_oidc is None:
                raise HTTPException(
                    status_code=401,
                    detail="OIDC Bearer JWT rejected: OIDC JWKS issuer is not configured.",
                )
            try:
                principal = verifier_oidc.verify(raw_token)
            except AuthVerificationError as exc:
                raise HTTPException(status_code=exc.status_code, detail=exc.detail) from None
            _record_authenticated_principal(principal)
            return principal

        principal = verify_signed_principal_token(raw_token)
        _record_authenticated_principal(principal)
        return principal

    # 3. Unsigned header fallback strictly disabled unless dev opt-out is explicit
    raw_require = os.environ.get("SCOUT_REQUIRE_SIGNED_AUTH")
    if raw_require is None or not raw_require.strip():
        require_signed = True
    else:
        require_signed = raw_require.strip().lower() not in {
            "0",
            "false",
            "no",
            "off",
            "disable",
            "disabled",
        }

    if require_signed or not is_development_environment():
        iap_enabled = os.environ.get("SCOUT_IAP_ENABLED", "").strip().lower() in {
            "1",
            "true",
            "yes",
        }
        detail_msg = (
            "Cloud IAP x-goog-iap-jwt-assertion or Signed Authorization Bearer token is required."
            if iap_enabled
            else "Signed Authorization Bearer token is required."
        )
        raise HTTPException(status_code=401, detail=detail_msg)

    tenant_override = _parse_optional_tenant_id(x_principal_tenant_id)

    user_id = (x_principal_user_id or "demo_engineer").strip()
    raw_role = (x_principal_role or "engineer").strip().lower()
    if (
        "\x00" in user_id
        or "\x00" in raw_role
        or (x_principal_scopes is not None and "\x00" in x_principal_scopes)
    ):
        raise HTTPException(
            status_code=400,
            detail="Principal headers must not contain NUL bytes.",
        )

    try:
        role = RoleType(raw_role)
    except ValueError:
        valid_roles = [r.value for r in RoleType]
        raise HTTPException(
            status_code=400,
            detail=f"Invalid principal role '{raw_role}'. Must be one of: {valid_roles}",
        ) from None

    if x_principal_scopes and x_principal_scopes.strip():
        scopes = [s.strip() for s in x_principal_scopes.split(",") if s.strip()]
        if any(s.lower().startswith("system:") for s in scopes):
            raise HTTPException(
                status_code=403,
                detail="Reserved internal 'system:*' scopes cannot be supplied via headers.",
            )
    else:
        scopes = list(DEFAULT_ROLE_SCOPES[role])

    principal = PrincipalContext(
        user_id=user_id,
        role=role,
        allowed_scopes=scopes,
        tenant_id=tenant_override or DEFAULT_TENANT_ID,
        max_session_paid_tokens=50_000,
    )
    principal = BetrVGPrivacyGuard().apply_to_principal(principal)
    _record_authenticated_principal(principal)
    return principal


def authenticate_headers(
    headers: Mapping[str, str],
    *,
    iap_verifier: CloudIAPVerifier | None = None,
    oidc_verifier: OIDCJWKSVerifier | None = None,
) -> PrincipalContext:
    """Authenticates raw HTTP/ASGI headers into PrincipalContext and binds ContextVar."""
    return _authenticate_principal_components(
        x_principal_user_id=_header_get(headers, "x-principal-user-id") or "demo_engineer",
        x_principal_role=_header_get(headers, "x-principal-role") or "engineer",
        x_principal_scopes=_header_get(headers, "x-principal-scopes"),
        authorization=_header_get(headers, "authorization"),
        x_goog_iap_jwt_assertion=_header_get(headers, "x-goog-iap-jwt-assertion"),
        x_principal_tenant_id=_header_get(headers, "x-principal-tenant-id"),
        iap_verifier=iap_verifier,
        oidc_verifier=oidc_verifier,
    )


_HTTP_BEARER = HTTPBearer(auto_error=False)


def get_principal_context(
    x_principal_user_id: Annotated[str | None, Header()] = "demo_engineer",
    x_principal_role: Annotated[str | None, Header()] = "engineer",
    x_principal_scopes: Annotated[str | None, Header()] = None,
    authorization: Annotated[str | None, Header(include_in_schema=False)] = None,
    bearer_credentials: Annotated[
        HTTPAuthorizationCredentials | None, Depends(_HTTP_BEARER)
    ] = None,
    x_goog_iap_jwt_assertion: Annotated[
        str | None, Header(alias="X-Goog-IAP-JWT-Assertion")
    ] = None,
    x_principal_tenant_id: Annotated[str | None, Header(alias="X-Principal-Tenant-Id")] = None,
) -> PrincipalContext:
    """Extracts immutable PrincipalContext out-of-band from IAP/OIDC/HMAC tokens (SEC-04)."""
    effective_auth = authorization or (
        f"{bearer_credentials.scheme} {bearer_credentials.credentials}"
        if bearer_credentials is not None
        else None
    )
    return _authenticate_principal_components(
        x_principal_user_id=x_principal_user_id,
        x_principal_role=x_principal_role,
        x_principal_scopes=x_principal_scopes,
        authorization=effective_auth,
        x_goog_iap_jwt_assertion=x_goog_iap_jwt_assertion,
        x_principal_tenant_id=x_principal_tenant_id,
    )


def reset_current_principal(token: Any = None) -> None:
    """Explicitly resets the session principal ContextVar (SEC-04)."""
    if token is not None:
        _CURRENT_PRINCIPAL.reset(token)
    else:
        _CURRENT_PRINCIPAL.set(None)


@dataclass
class TokenRecord:
    """Preview confirmation token record."""

    token: str
    pack: ImplementationContextPack
    patch_diff: str
    target_files: list[str]
    model_id: str
    principal: PrincipalContext
    created_at: float
    ttl_seconds: int = 3600


_CONSUME_TOKEN_LUA = (
    "local raw = redis.call('GET', KEYS[1])\n"
    "if not raw then return 0 end\n"
    "local obj = cjson.decode(raw)\n"
    "if tostring(obj.tenant_id) ~= tostring(ARGV[1]) "
    "or tostring(obj.user_id) ~= tostring(ARGV[2]) then\n"
    "  return -1\n"
    "end\n"
    "redis.call('DEL', KEYS[1])\n"
    "return 1\n"
)


class ConfirmationTokenStore:
    """Thread-safe in-memory or Redis-backed store for handoff confirmation tokens."""

    def __init__(
        self,
        default_ttl_seconds: int = 3600,
        *,
        redis_url: str | None = None,
        redis_client: Any | None = None,
        key_prefix: str = "scout:confirm_token:",
    ) -> None:
        self._lock = threading.Lock()
        self._records: dict[str, TokenRecord] = {}
        self._default_ttl_seconds = default_ttl_seconds
        self._explicit_redis_url = redis_url
        self._explicit_redis_client = redis_client
        self._cached_default_redis_url: str | None = None
        self._cached_redis_url: str | None = None
        self._cached_redis_client: Any | None = None
        self._key_prefix = key_prefix

    def _get_redis_client(self) -> Any | None:
        if self._explicit_redis_client is not None:
            return self._explicit_redis_client
        if self._explicit_redis_url is not None:
            url = self._explicit_redis_url.strip()
        else:
            env_url = os.environ.get("SCOUT_REDIS_URL")
            if env_url is not None:
                url = env_url.strip()
            elif self._cached_default_redis_url is not None:
                url = self._cached_default_redis_url
            else:
                url = (ScoutSettings().redis_url or "").strip()
                with self._lock:
                    self._cached_default_redis_url = url
        if not url:
            return None
        if self._cached_redis_client is not None and self._cached_redis_url == url:
            return self._cached_redis_client
        with self._lock:
            if self._cached_redis_client is not None and self._cached_redis_url == url:
                return self._cached_redis_client
            if self._cached_redis_client is not None and hasattr(
                self._cached_redis_client, "close"
            ):
                self._cached_redis_client.close()
            self._cached_redis_client = _StdlibRESP2Client(url)
            self._cached_redis_url = url
            return self._cached_redis_client

    def _redis_key(self, token: str) -> str:
        return f"{self._key_prefix}{token}"

    @staticmethod
    def _serialize_record(rec: TokenRecord) -> str:
        payload = {
            "token": rec.token,
            "pack": rec.pack.model_dump(mode="json"),
            "patch_diff": rec.patch_diff,
            "target_files": rec.target_files,
            "model_id": rec.model_id,
            "principal": rec.principal.model_dump(mode="json"),
            "tenant_id": str(rec.principal.tenant_id),
            "user_id": rec.principal.user_id,
            "created_at": rec.created_at,
            "ttl_seconds": rec.ttl_seconds,
        }
        return json.dumps(payload, separators=(",", ":"), sort_keys=True)

    @staticmethod
    def _deserialize_record(raw: str) -> TokenRecord:
        obj = json.loads(raw)
        return TokenRecord(
            token=str(obj["token"]),
            pack=ImplementationContextPack.model_validate(obj["pack"]),
            patch_diff=str(obj["patch_diff"]),
            target_files=[str(p) for p in obj.get("target_files", [])],
            model_id=str(obj["model_id"]),
            principal=PrincipalContext.model_validate(obj["principal"]),
            created_at=float(obj["created_at"]),
            ttl_seconds=int(obj["ttl_seconds"]),
        )

    def save(
        self,
        token: str,
        pack: ImplementationContextPack,
        patch_diff: str,
        target_files: list[str],
        model_id: str,
        principal: PrincipalContext,
        ttl_seconds: int | None = None,
    ) -> TokenRecord:
        now = time.time()
        effective_ttl = max(1, int(ttl_seconds or self._default_ttl_seconds))
        rec = TokenRecord(
            token=token,
            pack=pack,
            patch_diff=patch_diff,
            target_files=target_files,
            model_id=model_id,
            principal=principal,
            created_at=now,
            ttl_seconds=effective_ttl,
        )
        client = self._get_redis_client()
        if client is not None:
            serialized = self._serialize_record(rec)
            r_key = self._redis_key(token)
            if hasattr(client, "setex"):
                client.setex(r_key, effective_ttl, serialized)
            else:
                client.set(r_key, serialized, ex=effective_ttl)
            return rec

        with self._lock:
            expired_keys = [
                k for k, v in self._records.items() if now - v.created_at > v.ttl_seconds
            ]
            for k in expired_keys:
                del self._records[k]
            self._records[token] = rec
            return rec

    def get(self, token: str) -> TokenRecord | None:
        client = self._get_redis_client()
        if client is not None:
            raw = client.get(self._redis_key(token))
            if raw is None:
                return None
            rec = self._deserialize_record(raw.decode("utf-8") if isinstance(raw, bytes) else raw)
            if time.time() - rec.created_at > rec.ttl_seconds:
                client.delete(self._redis_key(token))
                return None
            return rec

        with self._lock:
            mem_rec = self._records.get(token)
            if mem_rec is None:
                return None
            if time.time() - mem_rec.created_at > mem_rec.ttl_seconds:
                del self._records[token]
                return None
            return mem_rec

    def invalidate(self, token: str) -> None:
        client = self._get_redis_client()
        if client is not None:
            client.delete(self._redis_key(token))
            return
        with self._lock:
            self._records.pop(token, None)

    def consume(
        self,
        token: str,
        principal: PrincipalContext,
        *,
        pre_commit_check: Any | None = None,
    ) -> TokenRecord:
        """Atomically verifies tenant + user ownership and consumes the confirmation token."""
        client = self._get_redis_client()
        if client is not None:
            r_key = self._redis_key(token)
            raw = client.get(r_key)
            if raw is None:
                raise KeyError("Invalid or expired confirmation token.")
            rec = self._deserialize_record(raw.decode("utf-8") if isinstance(raw, bytes) else raw)
            if time.time() - rec.created_at > rec.ttl_seconds:
                client.delete(r_key)
                raise KeyError("Invalid or expired confirmation token.")
            if (
                rec.principal.tenant_id != principal.tenant_id
                or rec.principal.user_id != principal.user_id
            ):
                raise PermissionError(
                    "Confirmation token belongs to a different principal or tenant (SEC-04)."
                )
            if callable(pre_commit_check):
                pre_commit_check(rec)

            used_lua = False
            eval_fn = getattr(client, "eval_script", None) or getattr(client, "eval", None)
            if callable(eval_fn):
                try:
                    lua_res = eval_fn(
                        _CONSUME_TOKEN_LUA,
                        1,
                        r_key,
                        str(principal.tenant_id),
                        principal.user_id,
                    )
                    used_lua = True
                except RuntimeError as exc:
                    if "unknown command" not in str(exc).lower() and "eval" not in str(exc).lower():
                        raise
                if used_lua:
                    code = int(lua_res)
                    if code == 0:
                        raise KeyError("Invalid or expired confirmation token.")
                    if code == -1:
                        raise PermissionError(
                            "Confirmation token belongs to a different principal "
                            "or tenant (SEC-04)."
                        )
                    return rec

            with self._lock:
                raw_check = client.get(r_key)
                if raw_check is None:
                    raise KeyError("Invalid or expired confirmation token.")
                rec_check = self._deserialize_record(
                    raw_check.decode("utf-8") if isinstance(raw_check, bytes) else raw_check
                )
                if (
                    rec_check.principal.tenant_id != principal.tenant_id
                    or rec_check.principal.user_id != principal.user_id
                ):
                    raise PermissionError(
                        "Confirmation token belongs to a different principal or tenant (SEC-04)."
                    )
                deleted = int(client.delete(r_key) or 0)
                if deleted != 1:
                    raise KeyError("Invalid or expired confirmation token.")
                return rec_check

        with self._lock:
            mem_rec = self._records.get(token)
            if mem_rec is None:
                raise KeyError("Invalid or expired confirmation token.")
            if time.time() - mem_rec.created_at > mem_rec.ttl_seconds:
                del self._records[token]
                raise KeyError("Invalid or expired confirmation token.")
            if (
                mem_rec.principal.tenant_id != principal.tenant_id
                or mem_rec.principal.user_id != principal.user_id
            ):
                raise PermissionError(
                    "Confirmation token belongs to a different principal or tenant (SEC-04)."
                )
            if callable(pre_commit_check):
                pre_commit_check(mem_rec)
            del self._records[token]
            return mem_rec


_token_store = ConfirmationTokenStore()


def get_confirmation_token_store() -> ConfirmationTokenStore:
    """Provides singleton ConfirmationTokenStore dependency."""
    return _token_store


def get_repo_root() -> Path:
    """Resolves enterprise-context-scout root directory."""
    # From src/context_scout/api/dependencies.py up 4 levels to root
    return Path(__file__).resolve().parents[3]


_domain_registry: DomainRegistry | None = None
_domain_registry_lock = threading.Lock()


def get_domain_registry() -> DomainRegistry:
    """Provides pre-loaded DomainRegistry singleton."""
    global _domain_registry
    if _domain_registry is None:
        with _domain_registry_lock:
            if _domain_registry is None:
                domains_dir = get_repo_root() / "domains"
                registry = DomainRegistry(domains_dir)
                registry.load_all()
                _domain_registry = registry
    return _domain_registry


_shared_repo: Any = None
_shared_repo_key: tuple[str, str] | None = None
_shared_repo_lock = threading.Lock()


def _populate_in_memory_repository(repo_root: Path) -> InMemoryRLSRepository:
    """Populates an in-memory repository with real codebase files, AST symbols, and doc chunks."""
    repo = InMemoryRLSRepository()
    admin_principal = PrincipalContext(
        user_id="api_bootstrapper",
        role=RoleType.ENGINEER,
        allowed_scopes=[
            "public",
            "public_eng",
            "public_docs",
            "docs_restricted",
            "audit:compliance",
            "repo:code_architecture_scout",
            "corpus:enterprise_docs",
            "domain:code_architecture_scout",
            "domain:enterprise_docs_scout",
        ],
    )
    primary_plugin = PluginRegistry.get_primary_domain_plugin()
    code_domain_id = (
        primary_plugin.get_role_domain_ids().get("code", "default")
        if primary_plugin is not None
        else "default"
    )

    src_dir = repo_root / "src" / "context_scout"
    if src_dir.exists():
        for py_file in sorted(src_dir.rglob("*.py")):
            try:
                content = py_file.read_text(encoding="utf-8")
            except Exception as exc:
                logger.debug(
                    "Skipping unreadable file %s during in-memory bootstrap (%s): %s",
                    py_file,
                    type(exc).__name__,
                    exc,
                )
                continue
            rel_path = str(py_file.relative_to(repo_root))
            lines = content.splitlines()
            f_id = uuid.uuid4()
            rec = CodeFileRecord(
                file_id=f_id,
                domain_id=code_domain_id,
                repo_name="enterprise-context-scout",
                file_path=rel_path,
                git_commit_sha="c0ffee123456",
                git_blob_sha="b10b123456",
                language="python",
                allowed_scopes=["public_eng"],
                raw_content=content,
                line_count=len(lines),
            )
            repo.insert_code_file(admin_principal, rec)

            module_parts = py_file.relative_to(repo_root / "src").with_suffix("").parts
            mod_dotted = ".".join(module_parts)

            try:
                tree = ast.parse(content)
                for node in ast.walk(tree):
                    if isinstance(node, ast.ClassDef):
                        cls_name = node.name
                        q_name = f"{mod_dotted}.{cls_name}"
                        repo.insert_ast_symbol(
                            admin_principal,
                            ASTSymbolRecord(
                                symbol_id=uuid.uuid4(),
                                file_id=f_id,
                                domain_id=code_domain_id,
                                qualified_name=q_name,
                                symbol_kind="class",
                                start_line=node.lineno,
                                end_line=node.end_lineno or min(node.lineno + 50, len(lines)),
                                signature_skeleton=f"class {cls_name}:",
                                contextual_summary=f"Class definition for {cls_name}",
                                allowed_scopes=["public_eng"],
                                embedding=get_embedding_provider().embed_text(
                                    f"class {cls_name}: Class definition for {cls_name}",
                                    is_query=False,
                                ),
                            ),
                        )
            except Exception as exc:
                logger.debug(
                    "AST parse failed for %s, falling back to regex class scan (%s): %s",
                    rel_path,
                    type(exc).__name__,
                    exc,
                )
                for idx, line in enumerate(lines, start=1):
                    cls_match = re.match(r"^class\s+([A-Za-z0-9_]+)", line)
                    if cls_match:
                        cls_name = cls_match.group(1)
                        q_name = f"{mod_dotted}.{cls_name}"
                        repo.insert_ast_symbol(
                            admin_principal,
                            ASTSymbolRecord(
                                symbol_id=uuid.uuid4(),
                                file_id=f_id,
                                domain_id=code_domain_id,
                                qualified_name=q_name,
                                symbol_kind="class",
                                start_line=idx,
                                end_line=min(idx + 50, len(lines)),
                                signature_skeleton=f"class {cls_name}:",
                                contextual_summary=f"Class definition for {cls_name}",
                                allowed_scopes=["public_eng"],
                                embedding=get_embedding_provider().embed_text(
                                    f"class {cls_name}: Class definition for {cls_name}",
                                    is_query=False,
                                ),
                            ),
                        )

    for domain_plugin in PluginRegistry.list_domain_plugins():
        seed_payload = domain_plugin.get_demo_seed_payloads()
        for doc_rec in seed_payload.get("doc_chunks", []):
            repo.insert_doc_chunk(admin_principal, doc_rec)
    return repo


def get_repository() -> Any:
    """Provides shared repository configured by storage_backend without silent fallback."""
    global _shared_repo, _shared_repo_key
    backend = get_storage_backend()
    settings = ScoutSettings()
    desired_key = (backend, settings.db_app_url if backend == "postgres" else "memory")
    if _shared_repo is not None and _shared_repo_key == desired_key:
        return _shared_repo
    with _shared_repo_lock:
        if _shared_repo is not None and _shared_repo_key == desired_key:
            return _shared_repo
        if backend == "memory":
            _shared_repo = _populate_in_memory_repository(get_repo_root())
        else:
            from context_scout.mcp_servers.common import PostgresScoutGraphAdapter

            conn_mgr = get_query_pool(settings)
            _shared_repo = PostgresScoutGraphAdapter(conn_mgr, settings)
        _shared_repo_key = desired_key
    return _shared_repo


def get_telemetry_tracer() -> ScoutTelemetryTracer:
    """Provides ScoutTelemetryTracer singleton."""
    return ScoutTelemetryTracer.get_instance()


_local_gemma_client: LocalGemmaClient | None = None
_local_gemma_lock = threading.Lock()


def reset_shared_repository() -> None:
    """Clears the cached shared repository singleton (for runtime mode switches/tests)."""
    global _shared_repo, _shared_repo_key
    with _shared_repo_lock:
        _shared_repo = None
        _shared_repo_key = None


def reset_local_gemma_client() -> None:
    """Clears the cached LocalGemmaClient singleton (for live/offline MLX switches)."""
    global _local_gemma_client
    with _local_gemma_lock:
        _local_gemma_client = None


def get_local_gemma_client() -> LocalGemmaClient:
    """Provides a shared LocalGemmaClient so loaded MLX weights stay warm across requests."""
    global _local_gemma_client
    if _local_gemma_client is None:
        with _local_gemma_lock:
            if _local_gemma_client is None:
                from context_scout.agents.scout_workflow import LocalGemmaClient

                settings = ScoutSettings()
                registry = get_domain_registry()
                _local_gemma_client = LocalGemmaClient(
                    endpoint_url=settings.local_mlx_endpoint,
                    model_id=settings.primary_model_id,
                    max_kv_size=min(settings.local_max_kv_tokens, 32_768),
                    adapter_pool=registry.adapter_pool,
                    timeout_seconds=settings.local_mlx_timeout_seconds,
                    use_live_mlx=settings.use_live_mlx,
                    domain_registry=registry,
                )
    return _local_gemma_client


__all__ = [
    "get_reranker_singleton",
    "get_session_manager_singleton",
    "get_workflow_singleton",
    "init_app_singletons",
    "reset_app_singletons",
    "shutdown_app_singletons",
]
