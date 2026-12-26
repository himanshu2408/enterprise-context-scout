"""Read-only governed model pricing catalog endpoint (`GET /api/v1/models/pricing`)."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends
from pydantic import BaseModel, Field

from context_scout.api.dependencies import get_principal_context
from context_scout.schemas.contracts import PrincipalContext
from context_scout.telemetry.cost_governance import get_governed_frontier_rate_table

router = APIRouter(prefix="/models", tags=["Models"])


class ModelPricingEntry(BaseModel):
    """Single governed model rate entry from `config/model_pricing.yaml`."""

    model_id: str
    display_name: str
    provider: str
    input_usd_per_1m: float = Field(ge=0.0)
    output_usd_per_1m: float = Field(ge=0.0)
    input_usd_per_1m_low: float = Field(ge=0.0)
    input_usd_per_1m_high: float = Field(ge=0.0)
    output_usd_per_1m_low: float = Field(ge=0.0)
    output_usd_per_1m_high: float = Field(ge=0.0)
    self_hosted: bool = False
    effective_until: str | None = None
    note: str | None = None


class ModelPricingCatalogResponse(BaseModel):
    """Single-source-of-truth pricing catalog for UI & API clients."""

    schema_version: str
    verified_date: str
    currency: str = "USD"
    unit: str = "per_1m_tokens"
    frontier_models: list[ModelPricingEntry] = Field(default_factory=list)
    local_models: list[ModelPricingEntry] = Field(default_factory=list)


@router.get("/pricing", response_model=ModelPricingCatalogResponse)
def get_model_pricing(
    principal: Annotated[PrincipalContext, Depends(get_principal_context)],
) -> ModelPricingCatalogResponse:
    """Returns governed frontier & local $0 model rates from `config/model_pricing.yaml`."""
    del principal
    raw = get_governed_frontier_rate_table()
    return ModelPricingCatalogResponse.model_validate(raw)


__all__ = ["ModelPricingCatalogResponse", "ModelPricingEntry", "router"]
