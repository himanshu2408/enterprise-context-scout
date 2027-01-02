"""RBAC & RLS-Scoped Admin Purge & Audit Chain Verification/Export Routes (M5-01)."""

from __future__ import annotations

import logging
import threading
from typing import Annotated, Any, Literal, Self
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query, status
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel, Field, field_validator, model_validator

from context_scout.agents.domain_registry import DomainRegistry
from context_scout.api.dependencies import (
    get_domain_registry,
    get_principal_context,
    get_repo_root,
    get_repository,
)
from context_scout.api.schemas import (
    _reject_nul_or_surrogate_str,
    reject_nul_and_surrogates_recursive,
)
from context_scout.config import ScoutSettings
from context_scout.db.repositories import InMemoryRLSRepository, PostgresRLSRepository
from context_scout.db.session import get_ingestion_pool
from context_scout.ops.artifact_purger import ArtifactPurgeCoordinator
from context_scout.schemas.contracts import PrincipalContext, RoleType
from context_scout.security.audit_chain import (
    AuditChainVerificationReport,
    get_audit_chain_service,
)
from context_scout.security.permission_mirror import CachedPermissionMirrorService
from context_scout.storage.object_store import get_artifact_object_store

router = APIRouter(prefix="/admin", tags=["Admin"])
logger = logging.getLogger(__name__)

_ADMIN_PERM_CACHE_LOCK = threading.Lock()
_ADMIN_PERM_CACHE: CachedPermissionMirrorService | None = None
_ADMIN_PERM_CACHE_REDIS_URL: str | None = None


def _get_admin_permission_cache(settings: ScoutSettings) -> CachedPermissionMirrorService:
    global _ADMIN_PERM_CACHE, _ADMIN_PERM_CACHE_REDIS_URL
    redis_url = (settings.redis_url or "").strip() or None
    with _ADMIN_PERM_CACHE_LOCK:
        if _ADMIN_PERM_CACHE is not None and redis_url == _ADMIN_PERM_CACHE_REDIS_URL:
            return _ADMIN_PERM_CACHE
        _ADMIN_PERM_CACHE = CachedPermissionMirrorService(redis_url=redis_url)
        _ADMIN_PERM_CACHE_REDIS_URL = redis_url
        return _ADMIN_PERM_CACHE


class AdminPurgeRequest(BaseModel):
    """Request payload for <60s multi-store secret & artifact purge."""

    domain_id: str = Field(min_length=1, max_length=128)
    tenant_id: str | None = None
    repo_name: str | None = None
    file_path: str | None = None
    commit_sha: str | None = None
    blob_sha: str | None = None
    doc_id: str | None = None
    confluence_page_id: str | None = None
    jira_issue_key: str | None = None
    object_keys: list[str] = Field(default_factory=list)
    include_derived_wiki: bool = True
    purge_domain: bool = False

    @field_validator(
        "domain_id",
        "tenant_id",
        "repo_name",
        "file_path",
        "commit_sha",
        "blob_sha",
        "doc_id",
        "confluence_page_id",
        "jira_issue_key",
    )
    @classmethod
    def _validate_no_nul_str(cls, v: str | None, info: Any) -> str | None:
        return _reject_nul_or_surrogate_str(v, info.field_name or "selector")

    @field_validator("object_keys")
    @classmethod
    def _validate_no_nul_object_keys(cls, v: list[str]) -> list[str]:
        for key in v:
            _reject_nul_or_surrogate_str(key, "object_keys")
        return v

    @model_validator(mode="after")
    def _validate_no_nul_or_surrogates_recursive(self) -> Self:
        reject_nul_and_surrogates_recursive(self, "AdminPurgeRequest")
        return self


class AdminPurgeResponse(BaseModel):
    """Verified cross-store purge telemetry response."""

    domain_id: str
    tenant_id: str
    selectors: dict[str, Any]
    pg17_deleted: dict[str, int]
    zoekt_deleted: int
    object_store_deleted: list[str]
    permission_cache_invalidated: bool
    residue_found: int
    residue_details: dict[str, int]
    elapsed_seconds: float
    sla_seconds: float
    sla_met: bool
    warnings: list[str] = Field(default_factory=list)
    whole_doc_bm25s_action: str = "none"


def _require_compliance_or_purge_rbac(
    principal: PrincipalContext, *, require_purge_perm: bool = False
) -> None:
    allowed = (
        principal.role == RoleType.COMPLIANCE_OFFICER
        or "audit:compliance" in principal.allowed_scopes
        or (require_purge_perm and "admin:purge" in principal.allowed_scopes)
    )
    if not allowed:
        get_audit_chain_service().record_event(
            principal=principal,
            event_type="admin.rbac.deny",
            severity="WARNING",
            resource_uri="/api/v1/admin/purge" if require_purge_perm else "/api/v1/admin/audit",
            outcome="deny",
            payload={"role": principal.role.value},
        )
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=(
                "Administrative compliance endpoint restricted to Compliance Officer "
                "or audit:compliance / admin:purge principals."
            ),
        )


def get_admin_purge_coordinator(
    repo: Annotated[Any, Depends(get_repository)],
) -> ArtifactPurgeCoordinator:
    """Builds an RLS-scoped ArtifactPurgeCoordinator (never uses db_admin_url)."""
    # Always read fresh settings so cached repo singletons never mask updated store/cache env.
    settings = ScoutSettings()
    object_store = get_artifact_object_store(settings)
    permission_cache = _get_admin_permission_cache(settings)
    if isinstance(repo, InMemoryRLSRepository):
        return ArtifactPurgeCoordinator(
            repository=repo,
            object_store=object_store,
            permission_cache=permission_cache,
            domains_dir=settings.domains_dir,
            settings=settings,
        )
    ingestion_mgr = get_ingestion_pool(settings)
    zoekt_client: Any = None
    zoekt_ep = (settings.zoekt_endpoint or "").strip()
    if zoekt_ep:
        from context_scout.retrieval.zoekt_client import ZoektGrpcJsonClient

        zoekt_client = ZoektGrpcJsonClient(
            zoekt_ep,
            protocol=settings.zoekt_protocol,
            timeout_seconds=settings.zoekt_timeout_seconds,
            connection_manager=ingestion_mgr,
        )
    return ArtifactPurgeCoordinator(
        repository=PostgresRLSRepository(),
        connection_manager=ingestion_mgr,
        zoekt_index=zoekt_client,
        object_store=object_store,
        permission_cache=permission_cache,
        domains_dir=settings.domains_dir,
        settings=settings,
    )


@router.post("/purge", response_model=AdminPurgeResponse)
def purge_artifacts(
    request: AdminPurgeRequest,
    principal: Annotated[PrincipalContext, Depends(get_principal_context)],
    coordinator: Annotated[ArtifactPurgeCoordinator, Depends(get_admin_purge_coordinator)],
) -> AdminPurgeResponse:
    """Executes RBAC + RLS-scoped <60s multi-store purge with zero-residue verification."""
    _require_compliance_or_purge_rbac(principal, require_purge_perm=True)
    if request.tenant_id is not None and request.tenant_id.strip():
        try:
            requested_tid = UUID(request.tenant_id.strip())
        except ValueError:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Invalid tenant_id UUID format.",
            ) from None
        if requested_tid != principal.tenant_id:
            get_audit_chain_service().record_event(
                principal=principal,
                domain_id=request.domain_id,
                event_type="admin.purge.cross_tenant_deny",
                severity="WARNING",
                resource_uri="/api/v1/admin/purge",
                outcome="deny",
                payload={"requested_tenant_id": str(requested_tid)},
            )
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=(
                    "Cross-tenant purge denied: request tenant_id does not match "
                    "authenticated principal tenant."
                ),
            )
    try:
        report = coordinator.purge(
            principal=principal,
            domain_id=request.domain_id,
            repo_name=request.repo_name,
            file_path=request.file_path,
            commit_sha=request.commit_sha,
            blob_sha=request.blob_sha,
            doc_id=request.doc_id,
            confluence_page_id=request.confluence_page_id,
            jira_issue_key=request.jira_issue_key,
            object_keys=request.object_keys,
            include_derived_wiki=request.include_derived_wiki,
            purge_domain=request.purge_domain,
        )
    except PermissionError as exc:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=str(exc),
        ) from None
    except ValueError as exc:
        msg = str(exc)
        code = (
            status.HTTP_403_FORBIDDEN
            if ("tenant" in msg.lower() or "cross-tenant" in msg.lower())
            else status.HTTP_400_BAD_REQUEST
        )
        raise HTTPException(status_code=code, detail=msg) from None

    get_audit_chain_service().record_event(
        principal=principal,
        domain_id=report.domain_id,
        event_type="admin.purge",
        severity="NOTICE",
        resource_uri="/api/v1/admin/purge",
        outcome="success" if report.residue_found == 0 else "failure",
        payload={
            "pg17_deleted": report.pg17_deleted,
            "zoekt_deleted": report.zoekt_deleted,
            "residue_found": report.residue_found,
            "elapsed_seconds": report.elapsed_seconds,
        },
    )
    return AdminPurgeResponse(**report.to_dict())


@router.get("/audit/verify", response_model=AuditChainVerificationReport)
def verify_audit_chain(
    principal: Annotated[PrincipalContext, Depends(get_principal_context)],
) -> AuditChainVerificationReport:
    """Verifies SHA-256 hash-chain integrity across tenant-scoped audit_events under RLS."""
    _require_compliance_or_purge_rbac(principal, require_purge_perm=False)
    return get_audit_chain_service().verify_chain_integrity(principal)


@router.get(
    "/audit/export",
    response_class=PlainTextResponse,
    responses={
        200: {
            "description": "Audit events exported as NDJSON",
            "content": {"application/x-ndjson": {"schema": {"type": "string"}}},
        }
    },
)
def export_audit_events(
    principal: Annotated[PrincipalContext, Depends(get_principal_context)],
    fmt: Annotated[Literal["gcp_logging", "ndjson"], Query(alias="format")] = "gcp_logging",
    domain_id: Annotated[str | None, Query(max_length=128)] = None,
    limit: Annotated[int, Query(ge=1, le=5000)] = 500,
) -> PlainTextResponse:
    """Exports tenant-scoped audit_events as GCP Cloud Logging structured JSON or NDJSON."""
    _require_compliance_or_purge_rbac(principal, require_purge_perm=False)
    if domain_id is not None and "\x00" in domain_id:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="domain_id must not contain NUL bytes.",
        )
    lines = get_audit_chain_service().export_ndjson_lines(
        principal,
        fmt=fmt,
        domain_id=domain_id,
        limit=limit,
    )
    body = ("\n".join(lines) + "\n") if lines else ""
    return PlainTextResponse(content=body, media_type="application/x-ndjson")


class AdapterValidationRequest(BaseModel):
    """Optional parameters for real backend adapter & sidecar validation."""

    probe_sidecar: bool = True


class AdapterValidationResponse(BaseModel):
    """Honest adapter artifact & live sidecar probe response (never simulates PASS)."""

    domain_id: str
    status: Literal[
        "verified_live",
        "config_valid_sidecar_offline",
        "config_valid_sidecar_unprobed",
        "failed",
    ]
    config_valid: bool
    lora_enabled: bool
    lora_rank: int | None = None
    safetensors_bytes: int = 0
    adapter_valid: bool = False
    sidecar_probed: bool = False
    sidecar_online: bool = False
    sidecar_endpoint: str | None = None
    summary: str
    checks: list[str] = Field(default_factory=list)


@router.post("/adapters/{domain_id}/validate", response_model=AdapterValidationResponse)
def validate_domain_adapter(
    domain_id: str,
    principal: Annotated[PrincipalContext, Depends(get_principal_context)],
    registry: Annotated[DomainRegistry, Depends(get_domain_registry)],
    body: AdapterValidationRequest | None = None,
) -> AdapterValidationResponse:
    """Validates on-disk adapter config/weights and optionally probes the live inference sidecar.

    Returns explicit `config_valid_sidecar_offline` or `config_valid_sidecar_unprobed` when
    no live sidecar responds — never fabricates a passing live check.
    """
    _ = _reject_nul_or_surrogate_str(domain_id, "domain_id")
    probe_sidecar = body.probe_sidecar if body is not None else True
    repo_root = get_repo_root()
    try:
        manifest = registry.get(domain_id, principal=principal)
    except KeyError:
        try:
            manifest = registry.get(domain_id)
        except KeyError:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Domain '{domain_id}' not found in DomainRegistry.",
            ) from None

    adapter_info: dict[str, Any] = registry.adapter_pool.verify_adapter(
        domain_id, base_dir=repo_root
    )
    adapter_valid = bool(adapter_info.get("is_valid", False))
    safetensors_bytes = int(adapter_info.get("safetensors_bytes") or 0)
    raw_rank = adapter_info.get("rank")
    rank_val = int(raw_rank) if isinstance(raw_rank, (int, float)) else None
    is_zero_shot = not bool(manifest.lora_enabled) and adapter_valid
    rank_ok = (
        (rank_val is None or rank_val <= 32)
        if is_zero_shot
        else (rank_val is not None and 0 < rank_val <= 32)
    )
    weights_ok = is_zero_shot or safetensors_bytes > 0
    config_valid = rank_ok and weights_ok and adapter_valid

    checks = [
        f"adapter_verified (is_valid): {adapter_valid}",
        f"rank_bound (r <= 32): {rank_val if rank_val is not None else 'n/a'} "
        f"({'OK' if rank_ok else 'INVALID'})",
        f"safetensors_bytes: {safetensors_bytes} ({'OK' if weights_ok else 'MISSING'})",
    ]

    cfg = ScoutSettings()
    sidecar_endpoint = (cfg.local_mlx_endpoint or "").strip().rstrip("/") or None
    sidecar_probed = False
    sidecar_online = False
    if probe_sidecar and sidecar_endpoint:
        import httpx

        sidecar_probed = True
        try:
            resp = httpx.get(f"{sidecar_endpoint}/models", timeout=2.0)
            sidecar_online = resp.status_code == 200
            checks.append(
                f"live_sidecar ({sidecar_endpoint}/models): "
                f"{'ONLINE (HTTP 200)' if sidecar_online else f'OFFLINE (HTTP {resp.status_code})'}"
            )
        except Exception as exc:
            sidecar_online = False
            logger.warning(
                "Adapter validation sidecar probe failed for '%s' (%s): %s",
                domain_id,
                type(exc).__name__,
                exc,
            )
            checks.append(
                f"live_sidecar ({sidecar_endpoint}/models): OFFLINE ({type(exc).__name__})"
            )
    elif not probe_sidecar:
        checks.append("live_sidecar: UNPROBED (probe_sidecar=false)")
    else:
        checks.append("live_sidecar: UNPROBED (no sidecar endpoint configured)")

    if not config_valid:
        verdict: Literal[
            "verified_live",
            "config_valid_sidecar_offline",
            "config_valid_sidecar_unprobed",
            "failed",
        ] = "failed"
        summary = f"FAILED: Adapter validation failed for '{domain_id}'."
    elif sidecar_probed and sidecar_online:
        verdict = "verified_live"
        summary = f"VERIFIED LIVE: Adapter config valid and sidecar online for '{domain_id}'."
    elif sidecar_probed:
        verdict = "config_valid_sidecar_offline"
        summary = (
            f"OFFLINE (Config Valid): On-disk config valid for '{domain_id}', "
            "but live inference sidecar is offline/unreachable."
        )
    else:
        verdict = "config_valid_sidecar_unprobed"
        summary = (
            f"UNPROBED (Config Valid): On-disk config valid for '{domain_id}'; "
            "live inference sidecar was not probed."
        )

    return AdapterValidationResponse(
        domain_id=domain_id,
        status=verdict,
        config_valid=config_valid,
        lora_enabled=bool(manifest.lora_enabled),
        lora_rank=rank_val,
        safetensors_bytes=safetensors_bytes,
        adapter_valid=adapter_valid,
        sidecar_probed=sidecar_probed,
        sidecar_online=sidecar_online,
        sidecar_endpoint=sidecar_endpoint,
        summary=summary,
        checks=checks,
    )


__all__ = [
    "AdapterValidationRequest",
    "AdapterValidationResponse",
    "AdminPurgeRequest",
    "AdminPurgeResponse",
    "get_admin_purge_coordinator",
    "router",
    "validate_domain_adapter",
]
