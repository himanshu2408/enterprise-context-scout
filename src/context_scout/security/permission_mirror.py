"""Enterprise Permission Mirroring and PostgreSQL RLS Scope Resolution (SEC-02, F02, M1-05)."""

from __future__ import annotations

import builtins
import contextlib
import json
import os
import re
import socket
import ssl
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from enum import IntEnum, StrEnum
from pathlib import Path
from typing import Any, Final, Protocol, runtime_checkable
from urllib.parse import parse_qs, unquote, urlparse
from uuid import UUID

from pydantic import BaseModel, Field, field_validator

from context_scout.schemas.contracts import DEFAULT_TENANT_ID, PrincipalContext, RoleType

DEFAULT_ACL_CACHE_TTL_SECONDS: Final[int] = 60
MAX_ACL_CACHE_TTL_SECONDS: Final[int] = 60


class GitLabRole(IntEnum):
    """GitLab project access levels."""

    NO_ACCESS = 0
    MINIMAL_ACCESS = 5
    GUEST = 10
    REPORTER = 20
    DEVELOPER = 30
    MAINTAINER = 40
    OWNER = 50


class GitHubPermission(StrEnum):
    """GitHub repository / GitHub App permission levels."""

    NONE = "none"
    PULL = "pull"
    TRIAGE = "triage"
    PUSH = "push"
    MAINTAIN = "maintain"
    ADMIN = "admin"


class ConfluencePermission(StrEnum):
    """Confluence space permission types."""

    READ = "read"
    WRITE = "write"
    ADMIN = "admin"


class JiraPermission(StrEnum):
    """Jira project permission types."""

    BROWSE = "browse"
    WRITE = "write"
    ADMIN = "admin"


_SCOPE_CHAR_PATTERN: Final[re.Pattern[str]] = re.compile(r"^[a-zA-Z0-9_\-\./:]+$")


def sanitize_scope_identifier(raw: str) -> str:
    """Sanitizes workspace/repo/space/project identifiers against scope injection."""
    cleaned = raw.strip()
    if not cleaned:
        raise ValueError("Scope identifier cannot be empty")
    if not _SCOPE_CHAR_PATTERN.match(cleaned):
        raise ValueError(
            f"Invalid characters detected in scope identifier '{raw}'. "
            "Must match ^[a-zA-Z0-9_\\-\\./:]+$ (no commas, semicolons, or spaces)."
        )
    return cleaned


class GitLabProjectMembership(BaseModel):
    project_path: str = Field(min_length=1)  # e.g. "gitlab-org/gitlab"
    role: GitLabRole
    read_code: bool | None = None
    repository_access_level: str = "enabled"

    @field_validator("project_path")
    @classmethod
    def _validate_path(cls, v: str) -> str:
        return sanitize_scope_identifier(v)


class GitHubRepoMembership(BaseModel):
    repo_full_name: str = Field(min_length=1)  # e.g. "org/repo"
    permission: GitHubPermission | str = GitHubPermission.PULL
    team_slugs: list[str] = Field(default_factory=list)
    installation_id: int | str | None = None
    read_contents: bool = True

    @field_validator("repo_full_name")
    @classmethod
    def _validate_repo(cls, v: str) -> str:
        return sanitize_scope_identifier(v)

    @field_validator("team_slugs")
    @classmethod
    def _validate_teams(cls, v: list[str]) -> list[str]:
        return [sanitize_scope_identifier(slug) for slug in v]


class ConfluenceSpaceMembership(BaseModel):
    space_key: str = Field(min_length=1)  # e.g. "ENG", "PROD"
    permissions: list[ConfluencePermission] = Field(min_length=1)

    @field_validator("space_key")
    @classmethod
    def _validate_key(cls, v: str) -> str:
        return sanitize_scope_identifier(v)


class JiraProjectMembership(BaseModel):
    project_key: str = Field(min_length=1)  # e.g. "CORE", "TRAD"
    permissions: list[JiraPermission] = Field(min_length=1)

    @field_validator("project_key")
    @classmethod
    def _validate_key(cls, v: str) -> str:
        return sanitize_scope_identifier(v)


class EnterpriseIdentityProfile(BaseModel):
    """Aggregated enterprise identity containing all provider memberships."""

    user_id: str = Field(min_length=1)
    tenant_id: UUID = Field(default=DEFAULT_TENANT_ID)
    gitlab_memberships: list[GitLabProjectMembership] = Field(default_factory=list)
    github_memberships: list[GitHubRepoMembership] = Field(default_factory=list)
    confluence_memberships: list[ConfluenceSpaceMembership] = Field(default_factory=list)
    jira_memberships: list[JiraProjectMembership] = Field(default_factory=list)
    custom_scopes: list[str] = Field(default_factory=list)


class PermissionMirror:
    """Translates enterprise identity profiles into canonical PostgreSQL RLS allowed_scopes."""

    @staticmethod
    def map_gitlab_role_to_scopes(
        project_path: str,
        role: GitLabRole,
        *,
        read_code: bool | None = None,
        repository_access_level: str = "enabled",
    ) -> list[str]:
        """Maps GitLab project roles to repo scopes with GitLab 18.7+ :read_code support.

        Security Invariant:
        - Disabled repository_access_level or explicit read_code=False fails closed ([]).
        - NO_ACCESS (0) and MINIMAL_ACCESS (5) always return [].
        - Guest (10) returns [] by default; ONLY if read_code is explicitly True
          (GitLab 18.7+ custom role granting :read_code), grants read-only scope.
        - Reporter (20) receives read-only access.
        - Developer (30) receives read and write access.
        - Maintainer (40) / Owner (50) receive read, write, and admin access.
        """
        clean_path = sanitize_scope_identifier(project_path)
        if repository_access_level.strip().lower() == "disabled" or read_code is False:
            return []
        if role <= GitLabRole.MINIMAL_ACCESS:
            return []
        if role == GitLabRole.GUEST:
            if read_code is True:
                return [f"repo:{clean_path}:read"]
            return []
        if role == GitLabRole.REPORTER:
            return [f"repo:{clean_path}:read"]
        if role == GitLabRole.DEVELOPER:
            return [f"repo:{clean_path}:read", f"repo:{clean_path}:write"]
        # Maintainer (40) and Owner (50)
        return [
            f"repo:{clean_path}:read",
            f"repo:{clean_path}:write",
            f"repo:{clean_path}:admin",
        ]

    @staticmethod
    def map_github_permissions_to_scopes(
        repo_full_name: str,
        permission: GitHubPermission | str,
        *,
        team_slugs: Sequence[str] = (),
        installation_id: int | str | None = None,
        read_contents: bool = True,
    ) -> list[str]:
        """Maps GitHub Enterprise / GitHub App repository and team permissions to scopes."""
        del installation_id  # Validated on membership; not emitted as a wildcard scope.
        clean_repo = sanitize_scope_identifier(repo_full_name)
        if not read_contents:
            return []

        perm = str(permission).strip().lower()
        scopes: set[str] = set()
        if perm in {"pull", "triage", "read"}:
            scopes.add(f"repo:{clean_repo}:read")
        elif perm in {"push", "write"}:
            scopes.add(f"repo:{clean_repo}:read")
            scopes.add(f"repo:{clean_repo}:write")
        elif perm in {"maintain", "admin"}:
            scopes.add(f"repo:{clean_repo}:read")
            scopes.add(f"repo:{clean_repo}:write")
            scopes.add(f"repo:{clean_repo}:admin")
        else:
            return []

        for slug in team_slugs:
            clean_slug = sanitize_scope_identifier(slug)
            scopes.add(f"github:team:{clean_slug}:read")

        return sorted(scopes)

    @staticmethod
    def map_confluence_permissions_to_scopes(
        space_key: str, permissions: Sequence[ConfluencePermission | str]
    ) -> list[str]:
        """Maps Confluence space permissions to space scopes."""
        clean_key = sanitize_scope_identifier(space_key)
        scopes: set[str] = set()
        perm_set = {str(p).lower() for p in permissions}
        if "read" in perm_set or "view" in perm_set:
            scopes.add(f"confluence:space:{clean_key}:read")
        if "write" in perm_set or "edit" in perm_set:
            scopes.add(f"confluence:space:{clean_key}:read")
            scopes.add(f"confluence:space:{clean_key}:write")
        if "admin" in perm_set:
            scopes.add(f"confluence:space:{clean_key}:read")
            scopes.add(f"confluence:space:{clean_key}:write")
            scopes.add(f"confluence:space:{clean_key}:admin")
        return sorted(scopes)

    @staticmethod
    def intersect_confluence_ancestor_scopes(
        space_key: str,
        user_principals: Sequence[str],
        ancestor_restrictions: Sequence[Sequence[str]],
        page_restrictions: Sequence[str] = (),
    ) -> list[str]:
        """Evaluates Confluence V2 recursive ancestor & page VIEW_RESTRICTED intersections.

        Every non-empty restriction list in the ancestor chain (or on the target page)
        must contain at least one principal held by the user; otherwise fails closed ([]).
        """
        clean_space = sanitize_scope_identifier(space_key)
        user_set = {sanitize_scope_identifier(p) for p in user_principals if p.strip()}

        all_levels: list[Sequence[str]] = list(ancestor_restrictions)
        if page_restrictions:
            all_levels.append(page_restrictions)

        for level_principals in all_levels:
            allowed = {sanitize_scope_identifier(r) for r in level_principals if r.strip()}
            if allowed and not user_set.intersection(allowed):
                return []

        return [f"confluence:space:{clean_space}:read"]

    @staticmethod
    def map_jira_permissions_to_scopes(
        project_key: str, permissions: Sequence[JiraPermission | str]
    ) -> list[str]:
        """Maps Jira project permissions to project scopes."""
        clean_key = sanitize_scope_identifier(project_key)
        scopes: set[str] = set()
        perm_set = {str(p).lower() for p in permissions}
        if "browse" in perm_set or "read" in perm_set or "view" in perm_set:
            scopes.add(f"jira:project:{clean_key}:read")
        if "write" in perm_set or "create" in perm_set or "edit" in perm_set:
            scopes.add(f"jira:project:{clean_key}:read")
            scopes.add(f"jira:project:{clean_key}:write")
        if "admin" in perm_set:
            scopes.add(f"jira:project:{clean_key}:read")
            scopes.add(f"jira:project:{clean_key}:write")
            scopes.add(f"jira:project:{clean_key}:admin")
        return sorted(scopes)

    @staticmethod
    def resolve_jira_issue_scopes(
        project_key: str,
        project_permissions: Sequence[JiraPermission | str],
        *,
        user_security_levels: Sequence[str] = (),
        issue_security_level: str | None = None,
    ) -> list[str]:
        """Resolves Jira issue scopes enforcing BROWSE + Issue Security Level."""
        base_scopes = PermissionMirror.map_jira_permissions_to_scopes(
            project_key, project_permissions
        )
        if not base_scopes:
            return []

        if issue_security_level is not None and issue_security_level.strip():
            clean_level = sanitize_scope_identifier(issue_security_level)
            user_levels = {
                sanitize_scope_identifier(lvl) for lvl in user_security_levels if lvl.strip()
            }
            if clean_level not in user_levels:
                return []
            return sorted([*base_scopes, f"jira:security_level:{clean_level}:read"])

        return base_scopes

    @staticmethod
    def resolve_jira_comment_scopes(
        project_key: str,
        project_permissions: Sequence[JiraPermission | str],
        *,
        user_roles: Sequence[str] = (),
        user_groups: Sequence[str] = (),
        comment_visibility_type: str | None = None,
        comment_visibility_value: str | None = None,
        user_security_levels: Sequence[str] = (),
        issue_security_level: str | None = None,
    ) -> list[str]:
        """Resolves Jira comment visibility (role/group) on top of issue security scopes."""
        issue_scopes = PermissionMirror.resolve_jira_issue_scopes(
            project_key,
            project_permissions,
            user_security_levels=user_security_levels,
            issue_security_level=issue_security_level,
        )
        if not issue_scopes:
            return []

        if comment_visibility_type is not None and comment_visibility_type.strip():
            vis_type = comment_visibility_type.strip().lower()
            if comment_visibility_value is None or not comment_visibility_value.strip():
                return []
            vis_val = sanitize_scope_identifier(comment_visibility_value)
            if vis_type == "role":
                roles = {sanitize_scope_identifier(r) for r in user_roles if r.strip()}
                if vis_val not in roles:
                    return []
            elif vis_type == "group":
                groups = {sanitize_scope_identifier(g) for g in user_groups if g.strip()}
                if vis_val not in groups:
                    return []
            else:
                return []

        return issue_scopes

    @classmethod
    def resolve_allowed_scopes(cls, profile: EnterpriseIdentityProfile) -> list[str]:
        """Resolves the complete, deduplicated set of RLS allowed_scopes for an enterprise user."""
        all_scopes: set[str] = set()

        for gl in profile.gitlab_memberships:
            all_scopes.update(
                cls.map_gitlab_role_to_scopes(
                    gl.project_path,
                    gl.role,
                    read_code=gl.read_code,
                    repository_access_level=gl.repository_access_level,
                )
            )

        for gh in profile.github_memberships:
            all_scopes.update(
                cls.map_github_permissions_to_scopes(
                    gh.repo_full_name,
                    gh.permission,
                    team_slugs=gh.team_slugs,
                    installation_id=gh.installation_id,
                    read_contents=gh.read_contents,
                )
            )

        for conf in profile.confluence_memberships:
            all_scopes.update(
                cls.map_confluence_permissions_to_scopes(conf.space_key, conf.permissions)
            )

        for jira in profile.jira_memberships:
            all_scopes.update(
                cls.map_jira_permissions_to_scopes(jira.project_key, jira.permissions)
            )

        for custom in profile.custom_scopes:
            clean_custom = sanitize_scope_identifier(custom)
            all_scopes.add(clean_custom)

        return sorted(all_scopes)

    @classmethod
    def create_principal_context(
        cls,
        profile: EnterpriseIdentityProfile,
        role: RoleType = RoleType.ENGINEER,
        max_session_paid_tokens: int = 16_000,
    ) -> PrincipalContext:
        """Constructs an authenticated PrincipalContext.

        Fail-Closed Security:
        If user holds zero permitted scopes, populates a dummy unprivileged scope
        that matches 0 rows in PostgreSQL RLS.
        """
        scopes = cls.resolve_allowed_scopes(profile)
        if not scopes:
            # Provide an unprivileged isolation scope so PrincipalContext passes validation
            # while guaranteeing 0 rows match in RLS.
            scopes = [f"unprivileged:user:{profile.user_id}"]

        return PrincipalContext(
            user_id=profile.user_id,
            tenant_id=profile.tenant_id,
            role=role,
            allowed_scopes=scopes,
            max_session_paid_tokens=max_session_paid_tokens,
        )


@runtime_checkable
class ACLCacheBackend(Protocol):
    """Protocol for distributed ACL cache backends (e.g. Redis / GCP Memorystore)."""

    def get(self, key: str) -> list[str] | None: ...

    def set(self, key: str, scopes: Sequence[str], ttl_seconds: int) -> None: ...

    def delete(self, key: str) -> None: ...

    def delete_prefix(self, prefix: str) -> int: ...

    def clear(self) -> None: ...


class _StdlibRESP2Client:
    """Thread-safe zero-dependency stdlib socket/ssl RESP2 client for Redis / Memorystore."""

    def __init__(
        self,
        redis_url: str,
        *,
        timeout: float = 2.0,
        ssl_context: ssl.SSLContext | None = None,
    ) -> None:
        parsed = urlparse(redis_url)
        if parsed.scheme not in {"redis", "rediss"}:
            raise ValueError(f"Unsupported Redis URL scheme: '{parsed.scheme}'")
        self._host = parsed.hostname or "localhost"
        self._port = parsed.port or 6379
        self._use_tls = parsed.scheme == "rediss"
        self._username = unquote(parsed.username) if parsed.username else None
        self._password = unquote(parsed.password) if parsed.password else None
        db_str = parsed.path.lstrip("/")
        self._db = int(db_str) if db_str else 0
        self._timeout = timeout
        self._ssl_context = ssl_context
        query_params = parse_qs(parsed.query)
        ca_certs_vals = query_params.get("ssl_ca_certs", [])
        url_ca_certs = ca_certs_vals[0] if ca_certs_vals else None
        env_ca_certs = os.environ.get("SCOUT_REDIS_CA_CERT_PATH")
        raw_ca_path = url_ca_certs if url_ca_certs else env_ca_certs
        self._ca_cert_path: str | None = (
            raw_ca_path.strip() if raw_ca_path and raw_ca_path.strip() else None
        )
        self._lock = threading.RLock()
        self._sock: socket.socket | None = None
        self._reader: Any = None

    def _build_ssl_context(self) -> ssl.SSLContext:
        if self._ssl_context is not None:
            return self._ssl_context
        if self._ca_cert_path is not None:
            ca_path = Path(self._ca_cert_path)
            if not ca_path.is_file():
                raise FileNotFoundError(
                    f"Redis CA certificate file not found: {self._ca_cert_path}"
                )
            ctx = ssl.create_default_context(cafile=str(ca_path))
        else:
            ctx = ssl.create_default_context()
        ctx.minimum_version = ssl.TLSVersion.TLSv1_2
        return ctx

    def _connect(self) -> None:
        raw_sock = socket.create_connection((self._host, self._port), timeout=self._timeout)
        if self._use_tls:
            ctx = self._build_ssl_context()
            raw_sock = ctx.wrap_socket(raw_sock, server_hostname=self._host)
        self._sock = raw_sock
        self._reader = raw_sock.makefile("rb")
        if self._password is not None:
            if self._username:
                self._execute_unlocked("AUTH", self._username, self._password)
            else:
                self._execute_unlocked("AUTH", self._password)
        if self._db != 0:
            self._execute_unlocked("SELECT", str(self._db))

    def _ensure_connected(self) -> None:
        if self._sock is None or self._reader is None:
            self._connect()

    def _read_line(self) -> bytes:
        line = self._reader.readline()
        if not line or not line.endswith(b"\r\n"):
            raise ConnectionError("Unexpected EOF from Redis server")
        return bytes(line[:-2])

    def _read_response(self) -> Any:
        line = self._read_line()
        prefix = line[:1]
        payload = line[1:]
        if prefix == b"+":
            return payload.decode("utf-8", errors="replace")
        if prefix == b"-":
            raise RuntimeError(f"Redis error: {payload.decode('utf-8', errors='replace')}")
        if prefix == b":":
            return int(payload)
        if prefix == b"$":
            length = int(payload)
            if length == -1:
                return None
            data = self._reader.read(length)
            crlf = self._reader.read(2)
            if len(data) != length or crlf != b"\r\n":
                raise ConnectionError("Truncated RESP2 bulk string")
            return bytes(data).decode("utf-8")
        if prefix == b"*":
            count = int(payload)
            if count == -1:
                return None
            return [self._read_response() for _ in range(count)]
        raise RuntimeError(f"Invalid RESP2 type prefix: {prefix!r}")

    def _execute_unlocked(self, *args: str) -> Any:
        self._ensure_connected()
        encoded_parts = [f"*{len(args)}\r\n".encode("ascii")]
        for arg in args:
            raw = arg.encode("utf-8")
            encoded_parts.append(f"${len(raw)}\r\n".encode("ascii"))
            encoded_parts.append(raw + b"\r\n")
        assert self._sock is not None
        self._sock.sendall(b"".join(encoded_parts))
        return self._read_response()

    def _execute(self, *args: str) -> Any:
        with self._lock:
            try:
                return self._execute_unlocked(*args)
            except (OSError, ConnectionError):
                self.close()
                self._connect()
                return self._execute_unlocked(*args)

    def get(self, key: str) -> str | None:
        res = self._execute("GET", key)
        return str(res) if res is not None else None

    def set(self, key: str, value: str, *, ex: int | None = None) -> Any:
        if ex is not None:
            return self.setex(key, int(ex), value)
        return self._execute("SET", key, value)

    def set_nx_ex(self, key: str, value: str, ttl_seconds: int) -> bool:
        """Atomically sets key only if absent with TTL; returns True if acquired."""
        ttl = max(1, int(ttl_seconds))
        res = self._execute("SET", key, value, "EX", str(ttl), "NX")
        if res is None:
            return False
        if isinstance(res, bool):
            return res
        return str(res).upper() == "OK"

    def eval_script(self, script: str, numkeys: int, *keys_and_args: str | int) -> Any:
        """Executes a Lua script via Redis EVAL using standard (script, numkeys, *args) form."""
        return self._execute("EVAL", script, str(int(numkeys)), *(str(a) for a in keys_and_args))

    def setex(self, key: str, ttl_seconds: int, value: str) -> Any:
        return self._execute("SETEX", key, str(ttl_seconds), value)

    def incrby(self, key: str, amount: int = 1) -> int:
        return int(self._execute("INCRBY", key, str(int(amount))) or 0)

    def expire(self, key: str, ttl_seconds: int) -> int:
        return int(self._execute("EXPIRE", key, str(max(1, int(ttl_seconds)))) or 0)

    def ping(self) -> str:
        return str(self._execute("PING") or "")

    def flushdb(self) -> str:
        return str(self._execute("FLUSHDB") or "")

    def flushall(self) -> str:
        return str(self._execute("FLUSHALL") or "")

    def delete(self, *keys: str) -> int:
        if not keys:
            return 0
        return int(self._execute("DEL", *keys) or 0)

    def sadd(self, key: str, *members: str) -> int:
        if not members:
            return 0
        return int(self._execute("SADD", key, *members) or 0)

    def srem(self, key: str, *members: str) -> int:
        if not members:
            return 0
        return int(self._execute("SREM", key, *members) or 0)

    def smembers(self, key: str) -> builtins.set[str]:
        res = self._execute("SMEMBERS", key)
        if isinstance(res, list):
            return {str(item) for item in res}
        return builtins.set()

    def scan_iter(self, match: str = "*", count: int = 100) -> list[str]:
        cursor = "0"
        collected: list[str] = []
        while True:
            res = self._execute("SCAN", cursor, "MATCH", match, "COUNT", str(count))
            if not isinstance(res, list) or len(res) != 2:
                break
            next_cursor, batch = res[0], res[1]
            cursor = str(next_cursor)
            if isinstance(batch, list):
                collected.extend(str(item) for item in batch)
            if cursor == "0":
                break
        return collected

    def keys(self, pattern: str = "*") -> list[str]:
        res = self._execute("KEYS", pattern)
        if isinstance(res, list):
            return [str(item) for item in res]
        return []

    def close(self) -> None:
        with self._lock:
            if self._reader is not None:
                with contextlib.suppress(OSError):
                    self._reader.close()
                self._reader = None
            if self._sock is not None:
                with contextlib.suppress(OSError):
                    self._sock.close()
                self._sock = None


class RedisACLCacheBackend:
    """Redis / GCP Memorystore ACL cache backend with <= 60s clamped TTL."""

    def __init__(
        self,
        client: Any | None = None,
        redis_url: str | None = None,
        *,
        key_prefix: str = "",
        socket_timeout: float = 2.0,
        ssl_context: ssl.SSLContext | None = None,
    ) -> None:
        if client is None and redis_url is None:
            raise ValueError("Either client or redis_url must be provided")
        self.key_prefix = key_prefix
        self._client: Any = (
            client
            if client is not None
            else _StdlibRESP2Client(
                redis_url,  # type: ignore[arg-type]
                timeout=socket_timeout,
                ssl_context=ssl_context,
            )
        )

    def _full_key(self, key: str) -> str:
        if self.key_prefix and not key.startswith(self.key_prefix):
            return f"{self.key_prefix}{key}"
        return key

    def get(self, key: str) -> list[str] | None:
        raw = self._client.get(self._full_key(key))
        if raw is None:
            return None
        if isinstance(raw, bytes):
            raw = raw.decode("utf-8")
        decoded = json.loads(raw)
        if not isinstance(decoded, list):
            return None
        return [str(item) for item in decoded]

    def set(self, key: str, scopes: Sequence[str], ttl_seconds: int) -> None:
        clamped_ttl = max(1, min(int(ttl_seconds), MAX_ACL_CACHE_TTL_SECONDS))
        payload = json.dumps([str(s) for s in scopes])
        full_key = self._full_key(key)
        if hasattr(self._client, "setex"):
            self._client.setex(full_key, clamped_ttl, payload)
        else:
            self._client.set(full_key, payload, ex=clamped_ttl)

    def delete(self, key: str) -> None:
        self._client.delete(self._full_key(key))

    def delete_prefix(self, prefix: str) -> int:
        matched = _scan_client_keys(self._client, f"{_escape_redis_glob(self._full_key(prefix))}*")
        return int(self._client.delete(*matched) or 0) if matched else 0

    def clear(self) -> None:
        self.delete_prefix(self.key_prefix)


def _escape_redis_glob(value: str) -> str:
    """Escapes Redis SCAN MATCH / KEYS glob metacharacters (\\, *, ?, [, ])."""
    return "".join(f"\\{ch}" if ch in {"\\", "*", "?", "[", "]"} else ch for ch in value)


def _scan_client_keys(client: Any, pattern: str) -> list[str]:
    if client is None:
        return []
    raw = (
        client.scan_iter(match=pattern)
        if hasattr(client, "scan_iter")
        else client.keys(pattern)
        if hasattr(client, "keys")
        else ()
    )
    return [k.decode("utf-8") if isinstance(k, bytes) else str(k) for k in raw]


def _extract_str(mapping: Mapping[str, Any], *keys: str) -> str | None:
    for k in keys:
        val = mapping.get(k)
        if isinstance(val, str) and val.strip():
            return val.strip()
        if isinstance(val, int):
            return str(val)
    return None


class CachedPermissionMirrorService:
    """Thread-safe caching service with <= 60s TTL, Redis backend, and webhook invalidation."""

    def __init__(
        self,
        ttl_seconds: int = DEFAULT_ACL_CACHE_TTL_SECONDS,
        *,
        clock: Callable[[], float] = time.monotonic,
        redis_backend: ACLCacheBackend | None = None,
        redis_client: Any | None = None,
        redis_url: str | None = None,
        key_prefix: str = "scout:acl:",
    ) -> None:
        if ttl_seconds <= 0:
            raise ValueError("ttl_seconds must be positive")
        self.ttl_seconds: int = min(int(ttl_seconds), MAX_ACL_CACHE_TTL_SECONDS)
        self._clock = clock
        self._lock = threading.RLock()
        self._cache: dict[str, tuple[float, list[str]]] = {}
        self._scope_to_users: dict[str, set[str]] = {}
        self.key_prefix = key_prefix
        if redis_backend is not None:
            self._backend: ACLCacheBackend | None = redis_backend
        elif redis_client is not None or redis_url is not None:
            self._backend = RedisACLCacheBackend(client=redis_client, redis_url=redis_url)
        else:
            self._backend = None

    @staticmethod
    def _composite_key(tenant_id: UUID, user_id: str) -> str:
        return f"{tenant_id}:{user_id}"

    def _cache_key(self, user_id: str, tenant_id: UUID = DEFAULT_TENANT_ID) -> str:
        return f"{self.key_prefix}{tenant_id}:{user_id}"

    def _index_prefix(self) -> str:
        return self.key_prefix.rstrip(":")

    def _idx_key(self, kind: str, tenant_id: UUID, scope: str | None = None) -> str:
        base = self._index_prefix()
        head = f"{base}:{kind}:{tenant_id}" if base else f"{kind}:{tenant_id}"
        return f"{head}:{scope}" if scope is not None else head

    def _full_key(self, key: str) -> str:
        if self._backend is not None and hasattr(self._backend, "_full_key"):
            return str(self._backend._full_key(key))
        return key

    def _backend_client(self) -> Any | None:
        return getattr(self._backend, "_client", None) if self._backend is not None else None

    def _run_set_op(self, client: Any, op: str, key: str, *members: str) -> Any:
        fn = getattr(client, op, None) if client is not None else None
        if fn is None:
            return None
        try:
            res = fn(key, *members)
            if op == "sadd" and hasattr(client, "expire"):
                client.expire(key, self.ttl_seconds)
            elif op == "srem" and hasattr(client, "smembers") and not client.smembers(key):
                client.delete(key)
            return res
        except (AttributeError, NotImplementedError):
            return None
        except RuntimeError as exc:
            err = str(exc).lower()
            if "unknown command" in err or "unsupported command" in err:
                return None
            raise

    @staticmethod
    def _split_tenant_suffix(full_key: str, marker: str) -> tuple[UUID, str] | None:
        if not full_key.startswith(marker):
            return None
        rem = full_key[len(marker) :]
        if rem.startswith(("scope_idx:", "tenant_idx:")):
            return None
        tid_str, sep, tail = rem.partition(":")
        if not sep or not tail:
            return None
        try:
            return (UUID(tid_str), tail)
        except ValueError:
            return None

    def _idx_marker(self, kind: str) -> str:
        base = self._index_prefix()
        return self._full_key(f"{base}:{kind}:" if base else f"{kind}:")

    def _parse_user_cache_key(self, full_key: str) -> tuple[UUID, str] | None:
        return self._split_tenant_suffix(full_key, self._full_key(self.key_prefix))

    def _parse_scope_index_key(self, full_key: str) -> tuple[UUID, str] | None:
        return self._split_tenant_suffix(full_key, self._idx_marker("scope_idx"))

    def _scope_key(self, tenant_id: UUID, scope: str) -> str:
        return self._full_key(self._idx_key("scope_idx", tenant_id, scope))

    def _tenant_key(self, tenant_id: UUID) -> str:
        return self._full_key(self._idx_key("tenant_idx", tenant_id))

    def _sync_redis_indexes_on_write(
        self, tid: UUID, uid: str, new_scopes: Sequence[str], old_scopes: Sequence[str]
    ) -> None:
        client = self._backend_client()
        if client is None or self._run_set_op(client, "sadd", self._tenant_key(tid), uid) is None:
            return
        new_set = set(new_scopes)
        for old_scope in set(old_scopes) - new_set:
            self._run_set_op(client, "srem", self._scope_key(tid, old_scope), uid)
        for scope in new_set:
            self._run_set_op(client, "sadd", self._scope_key(tid, scope), uid)

    def _cleanup_redis_indexes_on_evict(self, tid: UUID, uid: str, scopes: Sequence[str]) -> None:
        client = self._backend_client()
        if client is None:
            return
        for scope in set(scopes):
            self._run_set_op(client, "srem", self._scope_key(tid, scope), uid)
        self._run_set_op(client, "srem", self._tenant_key(tid), uid)

    def _evict_backend_entry(self, tid: UUID, uid: str, mem_scopes: list[str] | None) -> int:
        if self._backend is None:
            return 1 if mem_scopes is not None else 0
        ckey = self._cache_key(uid, tid)
        b_scopes = self._backend.get(ckey)
        self._backend.delete(ckey)
        self._cleanup_redis_indexes_on_evict(
            tid, uid, mem_scopes if mem_scopes is not None else (b_scopes or ())
        )
        return 1 if (mem_scopes is not None or b_scopes is not None) else 0

    def _remove_user_from_reverse_index(self, composite_key: str) -> list[str] | None:
        entry = self._cache.pop(composite_key, None)
        if entry is None:
            return None
        for scope in entry[1]:
            if (members := self._scope_to_users.get(scope)) is not None:
                members.discard(composite_key)
                if not members:
                    self._scope_to_users.pop(scope, None)
        return list(entry[1])

    def _store_in_memory(self, composite_key: str, ts: float, scopes: Sequence[str]) -> list[str]:
        self._remove_user_from_reverse_index(composite_key)
        copied = list(scopes)
        self._cache[composite_key] = (ts, copied)
        for scope in copied:
            self._scope_to_users.setdefault(scope, set()).add(composite_key)
        return list(copied)

    def get_user_scopes(
        self, profile: EnterpriseIdentityProfile, force_refresh: bool = False
    ) -> list[str]:
        with self._lock:
            now = self._clock()
            comp_key = self._composite_key(profile.tenant_id, profile.user_id)
            cache_key = self._cache_key(profile.user_id, profile.tenant_id)
            prior = self._cache.get(comp_key)
            old_scopes: list[str] = list(prior[1]) if prior is not None else []
            if not force_refresh:
                if prior is not None:
                    if now - prior[0] < self.ttl_seconds:
                        return list(prior[1])
                    self._remove_user_from_reverse_index(comp_key)
                if self._backend is not None:
                    backend_scopes = self._backend.get(cache_key)
                    if backend_scopes is not None:
                        return self._store_in_memory(comp_key, now, backend_scopes)
            elif prior is None and self._backend is not None:
                old_scopes = self._backend.get(cache_key) or []
            stored = self._store_in_memory(
                comp_key, now, PermissionMirror.resolve_allowed_scopes(profile)
            )
            if self._backend is not None:
                self._backend.set(cache_key, stored, self.ttl_seconds)
                self._sync_redis_indexes_on_write(
                    profile.tenant_id, profile.user_id, stored, old_scopes
                )
            return list(stored)

    def _invalidate_user_locked(self, user_id: str, tenant_id: UUID | None = None) -> int:
        if tenant_id is not None:
            mem_scopes = self._remove_user_from_reverse_index(
                self._composite_key(tenant_id, user_id)
            )
            return self._evict_backend_entry(tenant_id, user_id, mem_scopes)
        evicted = 0
        matching_keys: list[str] = []
        for k in self._cache:
            _tid_part, sep, uid_part = k.partition(":")
            if (sep and uid_part == user_id) or (not sep and k == user_id):
                matching_keys.append(k)
        for ck in matching_keys:
            tid_str, sep, uid = ck.partition(":")
            mem_scopes = self._remove_user_from_reverse_index(ck)
            if sep:
                with contextlib.suppress(ValueError):
                    evicted += self._evict_backend_entry(UUID(tid_str), uid, mem_scopes)
            elif mem_scopes is not None:
                evicted += 1
        if self._backend is not None:
            evicted += self._evict_backend_entry(DEFAULT_TENANT_ID, user_id, None)
            client = self._backend_client()
            if client is not None:
                esc_pfx = _escape_redis_glob(self._full_key(self.key_prefix))
                esc_uid = _escape_redis_glob(user_id)
                for full_key in _scan_client_keys(client, f"{esc_pfx}*:{esc_uid}"):
                    parsed = self._parse_user_cache_key(full_key)
                    if (
                        parsed is not None
                        and parsed[1] == user_id
                        and parsed[0] != DEFAULT_TENANT_ID
                    ):
                        evicted += self._evict_backend_entry(parsed[0], parsed[1], None)
        return evicted

    def invalidate_user(self, user_id: str, tenant_id: UUID | None = None) -> None:
        """Called upon receiving GitLab/GitHub/Confluence/Jira/SCIM change webhooks."""
        with self._lock:
            self._invalidate_user_locked(user_id, tenant_id=tenant_id)

    def invalidate_tenant(self, tenant_id: UUID | str) -> int:
        """Evicts all cached user entries for tenant_id across local memory and Redis pods."""
        tid = tenant_id if isinstance(tenant_id, UUID) else UUID(str(tenant_id).strip())
        with self._lock:
            tid_prefix = f"{tid}:"
            user_ids = {ck[len(tid_prefix) :] for ck in self._cache if ck.startswith(tid_prefix)}
            client = self._backend_client()
            if client is not None:
                indexed = self._run_set_op(client, "smembers", self._tenant_key(tid))
                if isinstance(indexed, set):
                    user_ids.update(
                        m.decode("utf-8") if isinstance(m, bytes) else str(m) for m in indexed
                    )
                esc_pfx = _escape_redis_glob(self._full_key(self.key_prefix))
                esc_tid = _escape_redis_glob(str(tid))
                for full_key in _scan_client_keys(client, f"{esc_pfx}{esc_tid}:*"):
                    parsed = self._parse_user_cache_key(full_key)
                    if parsed is not None and parsed[0] == tid:
                        user_ids.add(parsed[1])
            evicted = sum(
                self._invalidate_user_locked(uid, tenant_id=tid) for uid in sorted(user_ids)
            )
            if client is not None:
                client.delete(self._tenant_key(tid))
                esc_marker = _escape_redis_glob(self._idx_marker("scope_idx"))
                esc_tid = _escape_redis_glob(str(tid))
                rem_idx = _scan_client_keys(client, f"{esc_marker}{esc_tid}:*")
                if rem_idx:
                    client.delete(*rem_idx)
            return evicted

    def _collect_scope_prefix_targets(
        self, scope_prefix: str, *, tenant_id: UUID | None = None
    ) -> set[tuple[UUID, str]]:
        targets: set[tuple[UUID, str]] = set()
        for scope, members in self._scope_to_users.items():
            if scope.startswith(scope_prefix):
                for ck in members:
                    parsed = self._split_tenant_suffix(ck, "")
                    if parsed is not None and (tenant_id is None or parsed[0] == tenant_id):
                        targets.add(parsed)
        client = self._backend_client()
        if client is not None and self._backend is not None:
            esc_marker = _escape_redis_glob(self._idx_marker("scope_idx"))
            esc_scope = _escape_redis_glob(scope_prefix)
            tid_pat = _escape_redis_glob(str(tenant_id)) if tenant_id is not None else "*"
            idx_pat = f"{esc_marker}{tid_pat}:{esc_scope}*"
            sets_available = hasattr(client, "smembers")
            if sets_available:
                for idx_key in _scan_client_keys(client, idx_pat):
                    p_idx = self._parse_scope_index_key(idx_key)
                    if (
                        p_idx is None
                        or (tenant_id is not None and p_idx[0] != tenant_id)
                        or not p_idx[1].startswith(scope_prefix)
                    ):
                        continue
                    members_res = self._run_set_op(client, "smembers", idx_key)
                    if not isinstance(members_res, set):
                        sets_available = False
                        break
                    for m in members_res:
                        uid_str = m.decode("utf-8") if isinstance(m, bytes) else str(m)
                        targets.add((p_idx[0], uid_str))
            if not sets_available:
                esc_pfx = _escape_redis_glob(self._full_key(self.key_prefix))
                user_pat = (
                    f"{esc_pfx}{_escape_redis_glob(str(tenant_id))}:*"
                    if tenant_id is not None
                    else f"{esc_pfx}*"
                )
                for full_key in _scan_client_keys(client, user_pat):
                    p_user = self._parse_user_cache_key(full_key)
                    if p_user is None or (tenant_id is not None and p_user[0] != tenant_id):
                        continue
                    scopes = self._backend.get(self._cache_key(p_user[1], p_user[0]))
                    if scopes and any(s.startswith(scope_prefix) for s in scopes):
                        targets.add(p_user)
        return targets

    def invalidate_scope_prefix(
        self, scope_prefix: str, *, tenant_id: UUID | str | None = None
    ) -> int:
        """Evicts all cached users holding any scope matching scope_prefix across pods."""
        target_tid: UUID | None = None
        if tenant_id is not None:
            target_tid = tenant_id if isinstance(tenant_id, UUID) else UUID(str(tenant_id).strip())
        with self._lock:
            targets = self._collect_scope_prefix_targets(scope_prefix, tenant_id=target_tid)
            evicted = 0
            for tid, uid in sorted(targets, key=lambda item: (str(item[0]), item[1])):
                evicted += self._invalidate_user_locked(uid, tenant_id=tid)
            return evicted

    def process_revocation_webhook(
        self,
        source_type: str,
        payload: Mapping[str, Any],
        *,
        tenant_id: UUID | str | None = None,
    ) -> list[str]:
        """Processes membership/permission/restriction revocation webhooks across providers."""
        src = source_type.strip().lower()
        supported = {
            "gitlab",
            "gitlab_enterprise",
            "github",
            "github_app",
            "github_enterprise",
            "ghe",
            "confluence",
            "confluence_cloud",
            "confluence_dc",
            "jira",
            "jira_cloud",
            "jira_dc",
        }
        if src not in supported:
            raise ValueError(f"Unsupported revocation webhook source_type: '{source_type}'")

        raw_tid: str | UUID | None = tenant_id
        if raw_tid is None:
            raw_tid = _extract_str(payload, "tenant_id", "tenantId")
            if raw_tid is None and isinstance(payload.get("tenant"), Mapping):
                raw_tid = _extract_str(payload["tenant"], "tenant_id", "id")
        target_tid: UUID | None = None
        if raw_tid is not None:
            target_tid = raw_tid if isinstance(raw_tid, UUID) else UUID(str(raw_tid).strip())

        with self._lock:
            invalidated: set[str] = set()
            scope_prefixes: list[str] = []

            direct_user = _extract_str(
                payload, "user_id", "user_username", "username", "account_id"
            )
            if direct_user:
                invalidated.add(direct_user)

            user_obj = payload.get("user")
            if isinstance(user_obj, Mapping):
                nested_user = _extract_str(
                    user_obj, "user_id", "username", "login", "accountId", "name"
                )
                if nested_user:
                    invalidated.add(nested_user)

            if src in {"gitlab", "gitlab_enterprise"}:
                project_path = _extract_str(payload, "project_path", "path_with_namespace")
                if not project_path and isinstance(payload.get("project"), Mapping):
                    project_path = _extract_str(payload["project"], "path_with_namespace", "path")
                if project_path:
                    scope_prefixes.append(f"repo:{sanitize_scope_identifier(project_path)}:")

                group_path = _extract_str(payload, "group_path", "full_path")
                if group_path:
                    scope_prefixes.append(f"repo:{sanitize_scope_identifier(group_path)}/")

            elif src in {"github", "github_app", "github_enterprise", "ghe"}:
                member_obj = payload.get("member")
                if isinstance(member_obj, Mapping):
                    member_login = _extract_str(member_obj, "login", "username")
                    if member_login:
                        invalidated.add(member_login)
                membership_obj = payload.get("membership")
                if isinstance(membership_obj, Mapping) and isinstance(
                    membership_obj.get("user"), Mapping
                ):
                    m_login = _extract_str(membership_obj["user"], "login", "username")
                    if m_login:
                        invalidated.add(m_login)

                repo_name = _extract_str(payload, "repo_full_name", "repository_full_name")
                if not repo_name and isinstance(payload.get("repository"), Mapping):
                    repo_name = _extract_str(payload["repository"], "full_name")
                if repo_name:
                    scope_prefixes.append(f"repo:{sanitize_scope_identifier(repo_name)}:")

                removed_repos = payload.get("repositories_removed")
                if isinstance(removed_repos, Sequence) and not isinstance(removed_repos, str):
                    for item in removed_repos:
                        if isinstance(item, Mapping):
                            r_name = _extract_str(item, "full_name")
                            if r_name:
                                scope_prefixes.append(f"repo:{sanitize_scope_identifier(r_name)}:")
                        elif isinstance(item, str) and item.strip():
                            scope_prefixes.append(f"repo:{sanitize_scope_identifier(item)}:")

                team_obj = payload.get("team")
                if isinstance(team_obj, Mapping):
                    team_slug = _extract_str(team_obj, "slug")
                    if team_slug:
                        scope_prefixes.append(
                            f"github:team:{sanitize_scope_identifier(team_slug)}:"
                        )

            elif src in {"confluence", "confluence_cloud", "confluence_dc"}:
                space_key = _extract_str(payload, "space_key", "spaceKey")
                if not space_key and isinstance(payload.get("space"), Mapping):
                    space_key = _extract_str(payload["space"], "key")
                if space_key:
                    scope_prefixes.append(
                        f"confluence:space:{sanitize_scope_identifier(space_key)}:"
                    )

            elif src in {"jira", "jira_cloud", "jira_dc"}:
                project_key = _extract_str(payload, "project_key", "projectKey")
                if not project_key and isinstance(payload.get("project"), Mapping):
                    project_key = _extract_str(payload["project"], "key")
                if project_key:
                    scope_prefixes.append(f"jira:project:{sanitize_scope_identifier(project_key)}:")

            invalidated_targets: set[tuple[str, UUID | None]] = {
                (uid, target_tid) for uid in invalidated
            }

            for prefix in scope_prefixes:
                targets = self._collect_scope_prefix_targets(prefix, tenant_id=target_tid)
                for p_tid, p_uid in targets:
                    invalidated_targets.add((p_uid, p_tid))

            for uid, resolved_tid in invalidated_targets:
                self._invalidate_user_locked(uid, tenant_id=resolved_tid)

            return sorted({uid for uid, _ in invalidated_targets})

    def clear(self) -> None:
        with self._lock:
            self._cache.clear()
            self._scope_to_users.clear()
            if self._backend is not None:
                self._backend.clear()
