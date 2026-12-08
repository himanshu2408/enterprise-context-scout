"""Process/app.state singleton registry for reranker, session manager, and workflows."""

from __future__ import annotations

import threading
from typing import TYPE_CHECKING, Any, cast

from context_scout.config import ScoutSettings

if TYPE_CHECKING:
    from fastapi import FastAPI, Request

    from context_scout.agents.domain_registry import DomainRegistry
    from context_scout.agents.scout_workflow import LocalGemmaClient, ScoutSessionManager
    from context_scout.retrieval.reranker import RerankerProviderSPI

_singleton_lock = threading.Lock()
_shared_reranker: RerankerProviderSPI | None = None
_shared_session_manager: ScoutSessionManager | None = None
_shared_workflow_cache: dict[tuple[Any, ...], Any] = {}


def _resolve_app_state(http_request: Request | None) -> Any | None:
    app = getattr(http_request, "app", None)
    return getattr(app, "state", None) if app is not None else None


def _build_reranker() -> RerankerProviderSPI:
    from context_scout.retrieval.reranker import get_reranker_provider

    return get_reranker_provider(ScoutSettings())


def _build_session_manager() -> ScoutSessionManager:
    from context_scout.agents.session_compactor import ScoutSessionManager

    return ScoutSessionManager()


def _get_singleton(
    http_request: Request | None, attr: str, fallback_attr: str, factory: Any
) -> Any:
    state = _resolve_app_state(http_request)
    if state is not None and (val := getattr(state, attr, None)) is not None:
        return val
    with _singleton_lock:
        if state is not None:
            if getattr(state, attr, None) is None:
                setattr(state, attr, factory())
            return getattr(state, attr)
        if globals()[fallback_attr] is None:
            globals()[fallback_attr] = factory()
        return globals()[fallback_attr]


def get_reranker_singleton(http_request: Request | None = None) -> RerankerProviderSPI:
    """Returns process/app.state singleton RerankerProviderSPI."""
    return cast(
        "RerankerProviderSPI",
        _get_singleton(http_request, "reranker_provider", "_shared_reranker", _build_reranker),
    )


def get_session_manager_singleton(http_request: Request | None = None) -> ScoutSessionManager:
    """Returns process/app.state singleton ScoutSessionManager."""
    return cast(
        "ScoutSessionManager",
        _get_singleton(
            http_request, "session_manager", "_shared_session_manager", _build_session_manager
        ),
    )


def get_workflow_singleton(
    workflow_cls: type[Any],
    *,
    http_request: Request | None = None,
    registry: DomainRegistry,
    repo: Any,
    local_client: LocalGemmaClient,
    **extra_kwargs: Any,
) -> Any:
    """Caches workflow/coordinator keyed by class and dependency identity (ECS-284)."""
    reranker = get_reranker_singleton(http_request)
    session_manager = get_session_manager_singleton(http_request)
    state = _resolve_app_state(http_request)
    cache_key = (
        workflow_cls,
        id(registry),
        id(repo),
        id(local_client),
        id(reranker),
        id(session_manager),
        tuple(sorted(extra_kwargs.items())),
    )
    with _singleton_lock:
        if state is not None:
            cache: dict[tuple[Any, ...], Any] = getattr(state, "workflow_cache", None) or {}
            state.workflow_cache = cache
        else:
            cache = _shared_workflow_cache
        instance = cache.get(cache_key)
        if instance is None:
            instance = workflow_cls(
                registry=registry,
                repo=repo,
                local_client=local_client,
                reranker=reranker,
                session_manager=session_manager,
                **extra_kwargs,
            )
            cache[cache_key] = instance
        return instance


def init_app_singletons(app: FastAPI) -> None:
    """Initializes shared reranker, session manager, and workflow cache on app.state."""
    with _singleton_lock:
        app.state.reranker_provider = _build_reranker()
        app.state.session_manager = _build_session_manager()
        app.state.workflow_cache = {}


def shutdown_app_singletons(app: FastAPI) -> None:
    """Clears app.state workflow caches cleanly on FastAPI lifespan exit."""
    with _singleton_lock:
        if isinstance(cache := getattr(app.state, "workflow_cache", None), dict):
            cache.clear()
        app.state.reranker_provider = None
        app.state.session_manager = None


def reset_app_singletons() -> None:
    """Clears module-level singleton fallbacks (for tests)."""
    global _shared_reranker, _shared_session_manager
    with _singleton_lock:
        _shared_reranker = None
        _shared_session_manager = None
        _shared_workflow_cache.clear()
