"""Google ADK 2.x Scout Workflow, Local Gemma Client, and Federated Scout Coordinator.

Thin facade delegating modular components to `context_scout.agents.workflow_pkg` while
preserving 100% of public and internal imports cleanly.
"""

from __future__ import annotations

from context_scout.agents.llm_backend import (
    AdapterRouteDecision,
    AdapterRouter,
    GPUOverloadError,
    GPUPriorityClass,
    LLMBackendSPI,
    RedisGPUQuotaManager,
    compute_adaptive_complexity_budget,
)
from context_scout.agents.session_compactor import ScoutSessionManager, SessionPreflightResult
from context_scout.agents.workflow_pkg.cross_domain_coordinator import FederatedScoutCoordinator
from context_scout.agents.workflow_pkg.local_gemma_client import LocalGemmaClient
from context_scout.agents.workflow_pkg.models_and_parsing import (
    _PROCESS_MLX_CACHE as _PROCESS_MLX_CACHE,
)
from context_scout.agents.workflow_pkg.models_and_parsing import (
    _PROCESS_MLX_CACHE_LOCK as _PROCESS_MLX_CACHE_LOCK,
)
from context_scout.agents.workflow_pkg.models_and_parsing import (
    CONVERSATIONAL_AND_GENERIC_WORDS as CONVERSATIONAL_AND_GENERIC_WORDS,
)
from context_scout.agents.workflow_pkg.models_and_parsing import (
    DEFAULT_LOCAL_GEMMA_MODEL,
    MAX_SAFE_KV_SIZE,
    ModelUnavailableError,
    ModelUnavailableException,
    clear_process_mlx_cache,
)
from context_scout.agents.workflow_pkg.models_and_parsing import (
    HAS_GOOGLE_ADK as HAS_GOOGLE_ADK,
)
from context_scout.agents.workflow_pkg.models_and_parsing import (
    MAX_LOADED_MLX_MODELS as MAX_LOADED_MLX_MODELS,
)
from context_scout.agents.workflow_pkg.models_and_parsing import (
    _decode_gemma4_json as _decode_gemma4_json,
)
from context_scout.agents.workflow_pkg.models_and_parsing import (
    _evaluate_query_domain_relevance as _evaluate_query_domain_relevance,
)
from context_scout.agents.workflow_pkg.models_and_parsing import (
    _hydrate_missing_files_for_paths as _hydrate_missing_files_for_paths,
)
from context_scout.agents.workflow_pkg.models_and_parsing import (
    _normalize_gemma4_citations as _normalize_gemma4_citations,
)
from context_scout.agents.workflow_pkg.models_and_parsing import (
    _parse_gemma4_domain_knowledge_brief as _parse_gemma4_domain_knowledge_brief,
)
from context_scout.agents.workflow_pkg.models_and_parsing import (
    _resolve_code_pointer_against_candidates as _resolve_code_pointer_against_candidates,
)
from context_scout.agents.workflow_pkg.models_and_parsing import (
    _resolve_default_domain as _resolve_default_domain,
)
from context_scout.agents.workflow_pkg.models_and_parsing import (
    _resolve_role_domains as _resolve_role_domains,
)
from context_scout.agents.workflow_pkg.models_and_parsing import (
    _run_coro_sync as _run_coro_sync,
)
from context_scout.agents.workflow_pkg.models_and_parsing import (
    _strip_gemma4_control_tokens as _strip_gemma4_control_tokens,
)
from context_scout.agents.workflow_pkg.models_and_parsing import (
    _strip_gemma4_thought_blocks as _strip_gemma4_thought_blocks,
)
from context_scout.agents.workflow_pkg.stage_citations_and_budget import (
    _extract_hybrid_doc_citations as _extract_hybrid_doc_citations,
)
from context_scout.agents.workflow_pkg.stage_citations_and_budget import (
    _should_route_graph_2 as _should_route_graph_2,
)
from context_scout.agents.workflow_pkg.workflow_runner import ScoutWorkflow

__all__ = [
    "DEFAULT_LOCAL_GEMMA_MODEL",
    "MAX_SAFE_KV_SIZE",
    "AdapterRouteDecision",
    "AdapterRouter",
    "FederatedScoutCoordinator",
    "GPUOverloadError",
    "GPUPriorityClass",
    "LLMBackendSPI",
    "LocalGemmaClient",
    "ModelUnavailableError",
    "ModelUnavailableException",
    "RedisGPUQuotaManager",
    "ScoutSessionManager",
    "ScoutWorkflow",
    "SessionPreflightResult",
    "clear_process_mlx_cache",
    "compute_adaptive_complexity_budget",
]
