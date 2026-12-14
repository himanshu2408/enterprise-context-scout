"""PostgreSQL 17 transaction-scoped FORCE RLS session manager and isolated pools."""

from __future__ import annotations

import atexit
import os
import threading
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from enum import StrEnum
from pathlib import Path
from typing import TYPE_CHECKING

import psycopg
import psycopg_pool
from psycopg import Connection

from context_scout.schemas.contracts import PrincipalContext

if TYPE_CHECKING:
    from context_scout.config import ScoutSettings


class PoolRole(StrEnum):
    """Dedicated database connection pool profile."""

    QUERY = "query"
    INGESTION = "ingestion"


_POOL_LOCK = threading.Lock()
_SHARED_POOLS: dict[
    tuple[str, PoolRole, int, float],
    psycopg_pool.ConnectionPool[Connection[tuple[object, ...]]],
] = {}


def _resolve_connect_timeout_s(explicit: int | None) -> int:
    if explicit is not None:
        return max(1, int(explicit))
    raw = os.environ.get("SCOUT_PG_CONNECT_TIMEOUT", "3").strip()
    try:
        return max(1, int(raw))
    except ValueError:
        return 3


def _resolve_pool_timeout_s(connect_timeout_s: int) -> float:
    raw_pool = os.environ.get("SCOUT_PG_POOL_TIMEOUT", "").strip()
    if raw_pool:
        try:
            return max(1.0, float(raw_pool))
        except ValueError:
            return 5.0
    if "SCOUT_PG_CONNECT_TIMEOUT" in os.environ:
        return float(max(1, connect_timeout_s))
    return min(5.0, float(max(2, connect_timeout_s + 1)))


def _close_all_shared_pools() -> None:
    with _POOL_LOCK:
        for pool in _SHARED_POOLS.values():
            with suppress(Exception):
                pool.close()
        _SHARED_POOLS.clear()


atexit.register(_close_all_shared_pools)


def apply_schema_ddl(admin_db_url: str, sql_path: Path) -> None:
    """Applies a DDL SQL file using an administrative connection."""
    ddl_sql = sql_path.read_text(encoding="utf-8")
    with psycopg.connect(admin_db_url, autocommit=True) as conn:
        conn.execute(ddl_sql)


class RLSConnectionManager:
    """Manages pooled PostgreSQL connections bound to PrincipalContext inside atomic transactions.

    Guarantees:
    1. Connects via `scout_app_user` (`NOBYPASSRLS NOINHERIT`) using isolated query/ingestion pools.
    2. Wraps every operation in an explicit `with conn.transaction():` block (OPS-01).
    3. Sets `app.tenant_id`, `app.principal_scopes`, and timeouts transaction-locally.
       All GUC mutations use `set_config(..., is_local=true)`.
    4. Enables `hnsw.iterative_scan = 'relaxed_order'` on query sessions to preserve HNSW recall.
    """

    def __init__(
        self,
        app_db_url: str,
        use_pool: bool = True,
        max_size: int | None = None,
        *,
        pool_role: PoolRole = PoolRole.QUERY,
        min_size: int = 1,
        statement_timeout_ms: int | None = None,
        lock_timeout_ms: int | None = None,
        idle_tx_timeout_ms: int | None = None,
        connect_timeout_s: int | None = None,
        hnsw_ef_search: int = 160,
        hnsw_max_scan_tuples: int = 80_000,
    ) -> None:
        self._app_db_url = app_db_url
        self._use_pool = use_pool
        self._pool_role = pool_role
        self._min_size = max(1, min_size)
        self._connect_timeout_s = _resolve_connect_timeout_s(connect_timeout_s)
        self._pool_timeout_s = _resolve_pool_timeout_s(self._connect_timeout_s)
        env_ef = (os.environ.get("SCOUT_HNSW_EF_SEARCH") or "").strip()
        eff_ef = int(env_ef) if (hnsw_ef_search == 160 and env_ef.isdigit()) else hnsw_ef_search
        self._hnsw_ef_search = max(10, eff_ef)
        self._hnsw_max_scan_tuples = max(1000, hnsw_max_scan_tuples)
        if pool_role == PoolRole.INGESTION:
            self._max_size = max_size if max_size is not None else 8
            self._statement_timeout_ms = (
                statement_timeout_ms if statement_timeout_ms is not None else 300_000
            )
            self._lock_timeout_ms = lock_timeout_ms if lock_timeout_ms is not None else 10_000
            self._idle_tx_timeout_ms = (
                idle_tx_timeout_ms if idle_tx_timeout_ms is not None else 300_000
            )
        else:
            self._max_size = max_size if max_size is not None else 16
            self._statement_timeout_ms = (
                statement_timeout_ms if statement_timeout_ms is not None else 5_000
            )
            self._lock_timeout_ms = lock_timeout_ms if lock_timeout_ms is not None else 2_000
            self._idle_tx_timeout_ms = (
                idle_tx_timeout_ms if idle_tx_timeout_ms is not None else 10_000
            )

    @property
    def pool_role(self) -> PoolRole:
        return self._pool_role

    @property
    def statement_timeout_ms(self) -> int:
        return self._statement_timeout_ms

    @property
    def lock_timeout_ms(self) -> int:
        return self._lock_timeout_ms

    def get_pool(self) -> psycopg_pool.ConnectionPool[Connection[tuple[object, ...]]]:
        pool_key = (
            self._app_db_url,
            self._pool_role,
            self._connect_timeout_s,
            self._pool_timeout_s,
        )
        pool = _SHARED_POOLS.get(pool_key)
        if pool is None or (pool.closed and getattr(pool, "_scout_opened", False)):
            with _POOL_LOCK:
                pool = _SHARED_POOLS.get(pool_key)
                if pool is None or (pool.closed and getattr(pool, "_scout_opened", False)):
                    pool = psycopg_pool.ConnectionPool(
                        self._app_db_url,
                        min_size=min(self._min_size, self._max_size),
                        max_size=self._max_size,
                        timeout=self._pool_timeout_s,
                        kwargs={"connect_timeout": self._connect_timeout_s},
                        open=False,
                    )
                    pool._scout_opened = False  # type: ignore[attr-defined]
                    _SHARED_POOLS[pool_key] = pool
        return pool

    def _ensure_pool_open(
        self, pool: psycopg_pool.ConnectionPool[Connection[tuple[object, ...]]]
    ) -> None:
        if not getattr(pool, "_scout_opened", False):
            with _POOL_LOCK:
                if not getattr(pool, "_scout_opened", False):
                    pool.open(wait=False)
                    pool._scout_opened = True  # type: ignore[attr-defined]

    _get_pool = get_pool

    def _apply_tx_session_guards(
        self,
        conn: Connection[tuple[object, ...]],
        principal: PrincipalContext,
        enable_hnsw_iterative_scan: bool,
    ) -> None:
        if enable_hnsw_iterative_scan:
            conn.execute(
                """
                SELECT
                    set_config('app.tenant_id', %s, true),
                    set_config('app.principal_scopes', %s, true),
                    set_config('statement_timeout', %s, true),
                    set_config('lock_timeout', %s, true),
                    set_config('idle_in_transaction_session_timeout', %s, true),
                    set_config('hnsw.iterative_scan', 'relaxed_order', true),
                    set_config('hnsw.ef_search', %s, true),
                    set_config('hnsw.max_scan_tuples', %s, true)
                """,
                (
                    str(principal.tenant_id),
                    principal.to_postgres_scope_csv(),
                    f"{self._statement_timeout_ms}ms",
                    f"{self._lock_timeout_ms}ms",
                    f"{self._idle_tx_timeout_ms}ms",
                    str(self._hnsw_ef_search),
                    str(self._hnsw_max_scan_tuples),
                ),
            )
        else:
            conn.execute(
                """
                SELECT
                    set_config('app.tenant_id', %s, true),
                    set_config('app.principal_scopes', %s, true),
                    set_config('statement_timeout', %s, true),
                    set_config('lock_timeout', %s, true),
                    set_config('idle_in_transaction_session_timeout', %s, true)
                """,
                (
                    str(principal.tenant_id),
                    principal.to_postgres_scope_csv(),
                    f"{self._statement_timeout_ms}ms",
                    f"{self._lock_timeout_ms}ms",
                    f"{self._idle_tx_timeout_ms}ms",
                ),
            )

    @contextmanager
    def scoped_transaction(
        self,
        principal: PrincipalContext,
        enable_hnsw_iterative_scan: bool | None = None,
    ) -> Iterator[Connection[tuple[object, ...]]]:
        use_hnsw = (
            (self._pool_role == PoolRole.QUERY)
            if enable_hnsw_iterative_scan is None
            else enable_hnsw_iterative_scan
        )
        if self._use_pool:
            pool = self.get_pool()
            self._ensure_pool_open(pool)
            with pool.connection(timeout=self._pool_timeout_s) as conn, conn.transaction():
                self._apply_tx_session_guards(conn, principal, use_hnsw)
                yield conn
        else:
            with (
                psycopg.connect(self._app_db_url, connect_timeout=self._connect_timeout_s) as conn,
                conn.transaction(),
            ):
                self._apply_tx_session_guards(conn, principal, use_hnsw)
                yield conn

    def close(self) -> None:
        """Closes and removes any shared connection pool associated with this manager."""
        if not self._use_pool:
            return
        pool_key = (
            self._app_db_url,
            self._pool_role,
            self._connect_timeout_s,
            self._pool_timeout_s,
        )
        with _POOL_LOCK:
            pool = _SHARED_POOLS.pop(pool_key, None)
            if pool is not None and not pool.closed:
                pool.close()
            elif pool is not None:
                with suppress(Exception):
                    pool.close()

    def __enter__(self) -> RLSConnectionManager:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    scoped_session = scoped_transaction


def get_query_pool(settings: ScoutSettings | None = None) -> RLSConnectionManager:
    """Returns the interactive query-pool RLSConnectionManager (5s statement_timeout)."""
    from context_scout.config import ScoutSettings

    cfg = settings or ScoutSettings()
    return RLSConnectionManager(
        cfg.db_app_url,
        use_pool=True,
        pool_role=PoolRole.QUERY,
        min_size=cfg.query_pool_min_size,
        max_size=cfg.query_pool_max_size,
        statement_timeout_ms=cfg.query_statement_timeout_ms,
        lock_timeout_ms=cfg.query_lock_timeout_ms,
        idle_tx_timeout_ms=cfg.query_idle_tx_timeout_ms,
    )


def get_ingestion_pool(settings: ScoutSettings | None = None) -> RLSConnectionManager:
    """Returns the background ingestion-pool RLSConnectionManager (300s statement_timeout)."""
    from context_scout.config import ScoutSettings

    cfg = settings or ScoutSettings()
    return RLSConnectionManager(
        cfg.db_app_url,
        use_pool=True,
        pool_role=PoolRole.INGESTION,
        min_size=cfg.ingestion_pool_min_size,
        max_size=cfg.ingestion_pool_max_size,
        statement_timeout_ms=cfg.ingestion_statement_timeout_ms,
        lock_timeout_ms=cfg.ingestion_lock_timeout_ms,
        idle_tx_timeout_ms=cfg.ingestion_idle_tx_timeout_ms,
    )
