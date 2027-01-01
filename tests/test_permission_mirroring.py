r"""Permanent test suite for Enterprise Permission Mirroring & Provenance Tracking (M1 F02, F04).

Verifies:
1. GitLab role mapping hierarchy: Guest (zero read scopes), Reporter (read-only),
   Developer (read/write), Maintainer/Owner (admin/write/read).
2. Confluence space permission mapping: read, write, admin canonical scopes.
3. Jira project permission mapping: browse/read, write, admin canonical scopes.
4. Scope injection prevention: strict regex ^[a-zA-Z0-9_\-\./:]+$ rejects SQL injection.
5. Fail-closed security: users with no permissions receive unprivileged scope.
6. Webhook-driven cache invalidation and TTL expiration in CachedPermissionMirrorService.
7. Complete provenance enforcement on CodeSlicePointer, DocCitationSpan, and ContextPack.
"""

from __future__ import annotations

import builtins

import pytest
from pydantic import ValidationError

from context_scout.schemas.contracts import (
    CodeSlicePointer,
    DocCitationSpan,
    ImplementationContextPack,
    ModificationIntent,
    PreFlightValidationReport,
    VerbatimCodeSlice,
)
from context_scout.security.permission_mirror import (
    MAX_ACL_CACHE_TTL_SECONDS,
    CachedPermissionMirrorService,
    ConfluencePermission,
    ConfluenceSpaceMembership,
    EnterpriseIdentityProfile,
    GitHubPermission,
    GitHubRepoMembership,
    GitLabProjectMembership,
    GitLabRole,
    JiraPermission,
    JiraProjectMembership,
    PermissionMirror,
    sanitize_scope_identifier,
)


def test_gitlab_role_mapping_hierarchy() -> None:
    """F02: Verifies GitLab role mapping, specifically that Guest gets 0 read scopes."""
    repo = "enterprise/trading-core"

    # Guest (< Reporter) gets zero access to private repo code
    guest_scopes = PermissionMirror.map_gitlab_role_to_scopes(repo, GitLabRole.GUEST)
    assert guest_scopes == [], "GitLab Guest must receive 0 read scopes to private repositories"

    minimal_scopes = PermissionMirror.map_gitlab_role_to_scopes(repo, GitLabRole.MINIMAL_ACCESS)
    assert minimal_scopes == []

    # Reporter gets read-only
    reporter_scopes = PermissionMirror.map_gitlab_role_to_scopes(repo, GitLabRole.REPORTER)
    assert reporter_scopes == ["repo:enterprise/trading-core:read"]

    # Developer gets read and write
    dev_scopes = PermissionMirror.map_gitlab_role_to_scopes(repo, GitLabRole.DEVELOPER)
    assert dev_scopes == [
        "repo:enterprise/trading-core:read",
        "repo:enterprise/trading-core:write",
    ]

    # Maintainer & Owner get full administrative scopes
    maintainer_scopes = PermissionMirror.map_gitlab_role_to_scopes(repo, GitLabRole.MAINTAINER)
    assert maintainer_scopes == [
        "repo:enterprise/trading-core:read",
        "repo:enterprise/trading-core:write",
        "repo:enterprise/trading-core:admin",
    ]

    owner_scopes = PermissionMirror.map_gitlab_role_to_scopes(repo, GitLabRole.OWNER)
    assert owner_scopes == maintainer_scopes


def test_confluence_permission_mapping() -> None:
    """F02: Verifies Confluence space permission mapping."""
    space = "QUANT"

    read_scopes = PermissionMirror.map_confluence_permissions_to_scopes(
        space, [ConfluencePermission.READ]
    )
    assert read_scopes == ["confluence:space:QUANT:read"]

    write_scopes = PermissionMirror.map_confluence_permissions_to_scopes(
        space, [ConfluencePermission.WRITE]
    )
    assert write_scopes == ["confluence:space:QUANT:read", "confluence:space:QUANT:write"]

    admin_scopes = PermissionMirror.map_confluence_permissions_to_scopes(
        space, [ConfluencePermission.ADMIN]
    )
    assert admin_scopes == [
        "confluence:space:QUANT:admin",
        "confluence:space:QUANT:read",
        "confluence:space:QUANT:write",
    ]


def test_jira_permission_mapping() -> None:
    """F02: Verifies Jira project permission mapping."""
    project = "RISK"

    browse_scopes = PermissionMirror.map_jira_permissions_to_scopes(
        project, [JiraPermission.BROWSE]
    )
    assert browse_scopes == ["jira:project:RISK:read"]

    write_scopes = PermissionMirror.map_jira_permissions_to_scopes(project, [JiraPermission.WRITE])
    assert write_scopes == ["jira:project:RISK:read", "jira:project:RISK:write"]

    admin_scopes = PermissionMirror.map_jira_permissions_to_scopes(project, [JiraPermission.ADMIN])
    assert admin_scopes == [
        "jira:project:RISK:admin",
        "jira:project:RISK:read",
        "jira:project:RISK:write",
    ]


@pytest.mark.parametrize(
    "malicious_identifier",
    [
        "repo_name; DROP TABLE code_files; --",
        "space_key' OR 1=1 --",
        "project,with,commas",
        "project with spaces",
        "space\nnewline",
        "",
        "   ",
    ],
)
def test_scope_injection_prevention(malicious_identifier: str) -> None:
    """F02: Verifies regex sanitization rejects SQL/RLS injection attempts."""
    with pytest.raises(ValueError):
        sanitize_scope_identifier(malicious_identifier)


def test_enterprise_identity_profile_resolution() -> None:
    """F02: Verifies end-to-end scope aggregation and deduplication."""
    profile = EnterpriseIdentityProfile(
        user_id="user_senior_eng",
        gitlab_memberships=[
            GitLabProjectMembership(project_path="org/alpha", role=GitLabRole.DEVELOPER),
            GitLabProjectMembership(project_path="org/beta", role=GitLabRole.GUEST),
        ],
        confluence_memberships=[
            ConfluenceSpaceMembership(
                space_key="ENG", permissions=[ConfluencePermission.READ, ConfluencePermission.WRITE]
            )
        ],
        jira_memberships=[
            JiraProjectMembership(project_key="ALPHA", permissions=[JiraPermission.BROWSE])
        ],
        custom_scopes=["audit:viewer"],
    )

    scopes = PermissionMirror.resolve_allowed_scopes(profile)
    assert "repo:org/alpha:read" in scopes
    assert "repo:org/alpha:write" in scopes
    # Guest on beta must have no repo:org/beta scopes
    assert not any("org/beta" in s for s in scopes)
    assert "confluence:space:ENG:read" in scopes
    assert "confluence:space:ENG:write" in scopes
    assert "jira:project:ALPHA:read" in scopes
    assert "audit:viewer" in scopes


def test_fail_closed_zero_permissions_isolation() -> None:
    """F02: A user holding 0 permissions receives an isolated unprivileged scope."""
    empty_profile = EnterpriseIdentityProfile(
        user_id="unprivileged_guest",
        gitlab_memberships=[
            GitLabProjectMembership(project_path="org/secret-repo", role=GitLabRole.GUEST)
        ],
    )
    principal = PermissionMirror.create_principal_context(empty_profile)
    assert principal.user_id == "unprivileged_guest"
    assert principal.allowed_scopes == ["unprivileged:user:unprivileged_guest"]


def test_cached_permission_mirror_service_ttl_and_invalidation() -> None:
    """F02: Verifies cache service TTL and webhook invalidation."""
    service = CachedPermissionMirrorService(ttl_seconds=1)
    profile = EnterpriseIdentityProfile(
        user_id="alice",
        gitlab_memberships=[
            GitLabProjectMembership(project_path="org/repo-a", role=GitLabRole.REPORTER)
        ],
    )

    scopes_1 = service.get_user_scopes(profile)
    assert scopes_1 == ["repo:org/repo-a:read"]

    # Mutate profile to add write access
    profile.gitlab_memberships[0].role = GitLabRole.DEVELOPER

    # Should still return cached read-only scope before invalidation
    cached_scopes = service.get_user_scopes(profile)
    assert cached_scopes == ["repo:org/repo-a:read"]

    # Webhook invalidation triggers re-resolution
    service.invalidate_user("alice")
    fresh_scopes = service.get_user_scopes(profile)
    assert "repo:org/repo-a:write" in fresh_scopes

    # Clear drops everything
    service.clear()
    assert len(service._cache) == 0


def test_provenance_tracking_contracts() -> None:
    """F04: Verifies provenance fields on CodeSlicePointer and DocCitationSpan."""
    ptr = CodeSlicePointer(
        repo_name="org/repo",
        file_path="src/main.py",
        start_line=10,
        end_line=20,
        qualified_symbol="app.main",
        selection_reason="Target symbol",
        modification_intent=ModificationIntent.MODIFY_TARGET,
        git_commit_sha="a" * 40,
    )
    assert ptr.git_commit_sha == "a" * 40

    span = DocCitationSpan(
        chunk_id="chk_1",
        doc_id="12345",
        doc_title="API Reference",
        source_uri="https://confluence.example.com/pages/viewpage.action?pageId=12345",
        section_heading="Authentication",
        verbatim_quote="Bearer tokens are required for all API routes.",
        version="2.1",
    )
    assert span.version == "2.1"
    # Auto-extracted page_id from numeric doc_id for Confluence URI
    assert span.page_id == "12345"

    jira_span = DocCitationSpan(
        chunk_id="chk_jira_1",
        doc_id="CORE-456",
        doc_title="Fix Memory Leak",
        source_uri="https://jira.example.com/browse/CORE-456",
        section_heading="Description",
        verbatim_quote="Fix leak in event buffer.",
    )
    assert jira_span.ticket_key == "CORE-456"
    assert jira_span.version == "1.0"


def test_context_pack_provenance_validation() -> None:
    """F04: ImplementationContextPack validates code slice and doc citation provenance."""
    valid_slice = VerbatimCodeSlice(
        repo_name="org/repo",
        file_path="src/main.py",
        start_line=1,
        end_line=5,
        qualified_symbol="main",
        selection_reason="main entry",
        modification_intent=ModificationIntent.MODIFY_TARGET,
        git_commit_sha="c0ffee123456",
        git_blob_sha="deadbeef1234",
        verbatim_code_with_lines="1 | def main(): pass",
    )
    valid_citation = DocCitationSpan(
        chunk_id="chk_1",
        doc_id="doc_1",
        doc_title="Doc",
        source_uri="https://docs.internal/1",
        section_heading="Overview",
        verbatim_quote="Verbatim quote here",
        version="1.0",
    )

    pack = ImplementationContextPack(
        trace_id="tr_1",
        domain_id="code_architecture_scout",
        user_task="Implement feature",
        architectural_execution_plan=["Step 1"],
        code_slices=[valid_slice],
        supporting_doc_citations=[valid_citation],
        preflight_report=PreFlightValidationReport(
            passed=True,
            normalized_rrf_score=0.95,
            citations_verified_100_pct=True,
        ),
        local_tokens_consumed=100,
        pack_token_count=200,
    )
    assert len(pack.code_slices) == 1
    assert len(pack.supporting_doc_citations) == 1

    # Incomplete code slice provenance must be rejected by ImplementationContextPack
    invalid_slice = VerbatimCodeSlice.model_construct(
        repo_name="",
        file_path="src/main.py",
        start_line=1,
        end_line=5,
        qualified_symbol="main",
        selection_reason="main entry",
        modification_intent=ModificationIntent.MODIFY_TARGET,
        git_commit_sha="c0ffee123456",
        git_blob_sha="deadbeef1234",
        verbatim_code_with_lines="1 | def main(): pass",
    )
    with pytest.raises(ValidationError, match="incomplete provenance"):
        ImplementationContextPack(
            trace_id="tr_2",
            domain_id="code_architecture_scout",
            user_task="Task",
            architectural_execution_plan=["Step 1"],
            code_slices=[invalid_slice],
            preflight_report=PreFlightValidationReport(
                passed=True,
                normalized_rrf_score=0.95,
                citations_verified_100_pct=True,
            ),
            local_tokens_consumed=10,
            pack_token_count=20,
        )


def test_gitlab_18_7_read_code_and_repository_access_level() -> None:
    """M1-05: GitLab 18.7+ :read_code grants Guest read only when explicitly True."""
    repo = "org/custom-role-repo"
    assert PermissionMirror.map_gitlab_role_to_scopes(repo, GitLabRole.GUEST, read_code=True) == [
        "repo:org/custom-role-repo:read"
    ]
    assert (
        PermissionMirror.map_gitlab_role_to_scopes(repo, GitLabRole.DEVELOPER, read_code=False)
        == []
    )
    assert (
        PermissionMirror.map_gitlab_role_to_scopes(
            repo, GitLabRole.OWNER, repository_access_level="disabled"
        )
        == []
    )


def test_github_app_and_transitive_confluence_jira_helpers() -> None:
    """M1-05: Verifies GitHub App, Confluence ancestor, and Jira issue/comment ACLs."""
    profile = EnterpriseIdentityProfile(
        user_id="bob",
        github_memberships=[
            GitHubRepoMembership(
                repo_full_name="acme/core",
                permission=GitHubPermission.PUSH,
                team_slugs=["platform-eng"],
                installation_id=42,
            ),
            GitHubRepoMembership(
                repo_full_name="acme/blocked",
                permission=GitHubPermission.ADMIN,
                read_contents=False,
            ),
        ],
    )
    scopes = PermissionMirror.resolve_allowed_scopes(profile)
    assert "repo:acme/core:read" in scopes
    assert "repo:acme/core:write" in scopes
    assert "github:team:platform-eng:read" in scopes
    assert not any("acme/blocked" in s for s in scopes)

    # Confluence ancestor VIEW_RESTRICTED fails closed when an ancestor excludes user
    assert (
        PermissionMirror.intersect_confluence_ancestor_scopes(
            "ENG",
            user_principals=["bob", "group:eng"],
            ancestor_restrictions=[["group:eng"], ["group:exec"]],
        )
        == []
    )
    assert PermissionMirror.intersect_confluence_ancestor_scopes(
        "ENG",
        user_principals=["bob", "group:eng"],
        ancestor_restrictions=[["group:eng"], []],
        page_restrictions=["bob"],
    ) == ["confluence:space:ENG:read"]

    # Jira Issue Security Level + Comment visibility
    assert (
        PermissionMirror.resolve_jira_issue_scopes(
            "SEC",
            [JiraPermission.BROWSE],
            user_security_levels=["internal"],
            issue_security_level="restricted",
        )
        == []
    )
    assert PermissionMirror.resolve_jira_comment_scopes(
        "SEC",
        [JiraPermission.BROWSE],
        user_roles=["Developers"],
        comment_visibility_type="role",
        comment_visibility_value="Developers",
        user_security_levels=["restricted"],
        issue_security_level="restricted",
    ) == ["jira:project:SEC:read", "jira:security_level:restricted:read"]


def test_cache_ttl_clamped_to_60s() -> None:
    """M1-05: Cache TTL > 60s is clamped to MAX_ACL_CACHE_TTL_SECONDS."""
    svc = CachedPermissionMirrorService(ttl_seconds=300)
    assert svc.ttl_seconds == MAX_ACL_CACHE_TTL_SECONDS == 60


class _RedisGlobSetMock:
    """In-memory Redis mock supporting Sets (SADD/SREM/SMEMBERS) and escaped glob MATCH."""

    def __init__(self) -> None:
        self.kv: dict[str, str] = {}
        self.sets: dict[str, builtins.set[str]] = {}
        self.ttls: dict[str, int] = {}

    @staticmethod
    def _redis_glob_to_regex(pattern: str) -> str:
        import re as _re

        out: list[str] = ["^"]
        i = 0
        n = len(pattern)
        while i < n:
            ch = pattern[i]
            if ch == "\\" and i + 1 < n:
                out.append(_re.escape(pattern[i + 1]))
                i += 2
            elif ch == "*":
                out.append(".*")
                i += 1
            elif ch == "?":
                out.append(".")
                i += 1
            elif ch == "[":
                j = i + 1
                if j < n and pattern[j] == "]":
                    j += 1
                while j < n and pattern[j] != "]":
                    j += 1
                if j >= n:
                    out.append(_re.escape(ch))
                    i += 1
                else:
                    out.append(pattern[i : j + 1])
                    i = j + 1
            else:
                out.append(_re.escape(ch))
                i += 1
        out.append("$")
        return "".join(out)

    def get(self, key: str) -> str | None:
        return self.kv.get(key)

    def set(self, key: str, value: str, ex: int | None = None) -> bool:
        self.kv[key] = value
        if ex is not None:
            self.ttls[key] = ex
        return True

    def setex(self, key: str, ttl_seconds: int, value: str) -> bool:
        self.kv[key] = value
        self.ttls[key] = ttl_seconds
        return True

    def expire(self, key: str, ttl_seconds: int) -> int:
        if key in self.kv or key in self.sets:
            self.ttls[key] = ttl_seconds
            return 1
        return 0

    def delete(self, *keys: str) -> int:
        deleted = 0
        for k in keys:
            if k in self.kv:
                del self.kv[k]
                deleted += 1
            if k in self.sets:
                del self.sets[k]
                deleted += 1
        return deleted

    def sadd(self, key: str, *members: str) -> int:
        bucket = self.sets.setdefault(key, set())
        before = len(bucket)
        for m in members:
            bucket.add(str(m))
        return len(bucket) - before

    def srem(self, key: str, *members: str) -> int:
        bucket = self.sets.get(key)
        if not bucket:
            return 0
        removed = 0
        for m in members:
            if str(m) in bucket:
                bucket.discard(str(m))
                removed += 1
        return removed

    def smembers(self, key: str) -> builtins.set[str]:
        return set(self.sets.get(key, set()))

    def scan_iter(self, match: str = "*") -> list[str]:
        import re as _re

        rx = _re.compile(self._redis_glob_to_regex(match))
        all_keys = set(self.kv) | set(self.sets)
        return sorted(k for k in all_keys if rx.match(k))

    def keys(self, pattern: str = "*") -> list[str]:
        return self.scan_iter(match=pattern)


def test_multi_pod_redis_reverse_scope_index_revocation_with_tenant_id() -> None:
    """Pod B with empty _scope_to_users evicts Pod A's cached user via Redis scope_idx."""
    import uuid

    shared_redis = _RedisGlobSetMock()
    pod_a = CachedPermissionMirrorService(ttl_seconds=60, redis_client=shared_redis)
    pod_b = CachedPermissionMirrorService(ttl_seconds=60, redis_client=shared_redis)
    pod_c = CachedPermissionMirrorService(ttl_seconds=60, redis_client=shared_redis)

    tenant_a = uuid.uuid4()
    tenant_b = uuid.uuid4()

    prof_a_alice = EnterpriseIdentityProfile(
        user_id="alice",
        tenant_id=tenant_a,
        gitlab_memberships=[
            GitLabProjectMembership(project_path="fin/ledger", role=GitLabRole.DEVELOPER)
        ],
    )
    prof_b_alice = EnterpriseIdentityProfile(
        user_id="alice",
        tenant_id=tenant_b,
        gitlab_memberships=[
            GitLabProjectMembership(project_path="fin/ledger", role=GitLabRole.REPORTER)
        ],
    )
    prof_a_carol = EnterpriseIdentityProfile(
        user_id="carol",
        tenant_id=tenant_a,
        gitlab_memberships=[
            GitLabProjectMembership(project_path="other/svc", role=GitLabRole.REPORTER)
        ],
    )

    assert pod_a.get_user_scopes(prof_a_alice) == ["repo:fin/ledger:read", "repo:fin/ledger:write"]
    assert pod_a.get_user_scopes(prof_b_alice) == ["repo:fin/ledger:read"]
    assert pod_a.get_user_scopes(prof_a_carol) == ["repo:other/svc:read"]
    assert any("scope_idx" in k for k in shared_redis.sets)

    # Pod B has ZERO local cache or _scope_to_users entries
    assert pod_b._cache == {}
    assert pod_b._scope_to_users == {}

    evicted = pod_b.process_revocation_webhook(
        "gitlab",
        {"project": {"path_with_namespace": "fin/ledger"}},
        tenant_id=tenant_a,
    )
    assert "alice" in evicted
    # Tenant A alice evicted from Redis; Tenant B alice and Tenant A carol untouched
    assert shared_redis.get(pod_a._cache_key("alice", tenant_a)) is None
    assert shared_redis.get(pod_a._cache_key("alice", tenant_b)) is not None
    assert shared_redis.get(pod_a._cache_key("carol", tenant_a)) is not None

    # Pod C (cold) observes mutated permissions for Tenant A alice without stale Redis hit
    prof_a_alice.gitlab_memberships[0].role = GitLabRole.GUEST
    assert pod_c.get_user_scopes(prof_a_alice) == []
    assert PermissionMirror.create_principal_context(prof_a_alice).allowed_scopes == [
        "unprivileged:user:alice"
    ]

    # Cross-pod invalidate_scope_prefix and invalidate_tenant also evict Redis entries
    evicted_prefix = pod_b.invalidate_scope_prefix("repo:other/svc:", tenant_id=tenant_a)
    assert evicted_prefix >= 1
    assert shared_redis.get(pod_a._cache_key("carol", tenant_a)) is None
    assert shared_redis.get(pod_a._cache_key("alice", tenant_b)) is not None

    evicted_tenant = pod_b.invalidate_tenant(tenant_b)
    assert evicted_tenant >= 1
    assert shared_redis.get(pod_a._cache_key("alice", tenant_b)) is None


def test_invalidate_user_escapes_redis_glob_metacharacters() -> None:
    """user_id containing *, ?, [, ], \\ must not match or evict unrelated users in Redis."""
    import uuid

    shared_redis = _RedisGlobSetMock()
    svc = CachedPermissionMirrorService(ttl_seconds=60, redis_client=shared_redis)
    tid = uuid.uuid4()

    user_ids = [
        "alice_2",
        "alice_admin",
        "alice*",
        "bob?1",
        "bobX1",
        "carol[1]",
        "carol1",
        "dave\\1",
        "dave1",
    ]
    for uid in user_ids:
        svc.get_user_scopes(
            EnterpriseIdentityProfile(
                user_id=uid,
                tenant_id=tid,
                gitlab_memberships=[
                    GitLabProjectMembership(project_path="acme/core", role=GitLabRole.REPORTER)
                ],
            )
        )

    svc.invalidate_user("alice*")
    assert shared_redis.get(svc._cache_key("alice*", tid)) is None
    assert shared_redis.get(svc._cache_key("alice_2", tid)) is not None
    assert shared_redis.get(svc._cache_key("alice_admin", tid)) is not None

    svc.invalidate_user("bob?1")
    assert shared_redis.get(svc._cache_key("bob?1", tid)) is None
    assert shared_redis.get(svc._cache_key("bobX1", tid)) is not None

    svc.invalidate_user("carol[1]")
    assert shared_redis.get(svc._cache_key("carol[1]", tid)) is None
    assert shared_redis.get(svc._cache_key("carol1", tid)) is not None

    svc.invalidate_user("dave\\1")
    assert shared_redis.get(svc._cache_key("dave\\1", tid)) is None
    assert shared_redis.get(svc._cache_key("dave1", tid)) is not None
