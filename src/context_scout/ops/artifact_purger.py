"""<60s Multi-Store Secret & Artifact Purge Coordinator (PG17 + Zoekt + GCS/S3)."""

from __future__ import annotations

import contextlib
import inspect
import logging
import os
import shutil
import time
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any
from uuid import UUID

from context_scout.config import ScoutSettings
from context_scout.db.repositories import (
    NormalizedPurgeSelectors,
    PostgresRLSRepository,
    normalize_purge_selectors,
)
from context_scout.db.session import RLSConnectionManager
from context_scout.schemas.contracts import PrincipalContext
from context_scout.security.permission_mirror import sanitize_scope_identifier
from context_scout.storage.object_store import ArtifactObjectStore, validate_object_key
from context_scout.whole_doc.channels import clear_bm25s_channel_cache
from context_scout.whole_doc.ingest import _build_bm25s_index_atomic

logger = logging.getLogger(__name__)

_DOMAIN_SCOPED_TABLES: tuple[str, ...] = (
    "side_effects",
    "overlay_file_deltas",
    "ref_snapshots",
    "ast_edges",
    "ast_symbols",
    "code_files",
    "repositories",
    "doc_summaries",
    "doc_entities",
    "doc_edges",
    "whole_documents",
    "doc_chunks",
    "confluence_pages",
    "jira_issues",
    "connector_sync_watermarks",
    "domain_sync_manifests",
    "embedding_spaces",
    "indexing_queue",
    "indexing_dead_letter",
    "scout_sessions",
    "model_artifacts",
    "execution_telemetry",
)


@dataclass(frozen=True)
class ArtifactPurgeReport:
    """Verified cross-store purge telemetry proving zero residue within <60s SLA."""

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
    warnings: list[str] = field(default_factory=list)
    whole_doc_bm25s_action: str = "none"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class ArtifactPurgeCoordinator:
    """Executes coordinated <60s secret/artifact purge + zero-residue verification."""

    def __init__(
        self,
        *,
        repository: Any | None = None,
        connection_manager: RLSConnectionManager | None = None,
        zoekt_index: Any | None = None,
        object_store: ArtifactObjectStore | None = None,
        permission_cache: Any | None = None,
        domains_dir: Path | str | None = None,
        settings: ScoutSettings | None = None,
        sla_seconds: float = 60.0,
    ) -> None:
        self.repository = repository
        self.connection_manager = connection_manager
        self.zoekt_index = zoekt_index
        self.object_store = object_store
        self.permission_cache = permission_cache
        self._settings = settings or ScoutSettings()
        self.domains_dir: Path = (
            Path(domains_dir) if domains_dir is not None else self._settings.domains_dir
        )
        self.sla_seconds = float(sla_seconds)

    def purge(
        self,
        principal: PrincipalContext,
        domain_id: str,
        *,
        repo_name: str | None = None,
        file_path: str | None = None,
        commit_sha: str | None = None,
        blob_sha: str | None = None,
        doc_id: str | None = None,
        confluence_page_id: str | None = None,
        jira_issue_key: str | None = None,
        object_keys: Sequence[str] = (),
        include_derived_wiki: bool = True,
        purge_domain: bool = False,
    ) -> ArtifactPurgeReport:
        """Purge target artifacts across PG17, Zoekt, BM25s, & Object Store and verify 0 residue."""
        if isinstance(object_keys, (str, bytes)):
            raise ValueError("object_keys must be a sequence of object key strings")
        clean_obj_keys: list[str] = []
        for k in object_keys:
            if not isinstance(k, str) or not k.strip():
                raise ValueError("object_keys entries must not be empty or whitespace")
            clean_obj_keys.append(validate_object_key(k, expected_tenant_id=principal.tenant_id))

        if purge_domain:
            clean_domain = domain_id.strip()
            if not clean_domain:
                raise ValueError("domain_id is required for artifact purge")
            if any(
                x is not None
                for x in (
                    repo_name,
                    file_path,
                    commit_sha,
                    blob_sha,
                    doc_id,
                    confluence_page_id,
                    jira_issue_key,
                )
            ):
                raise ValueError(
                    "Ambiguous purge selectors: purge_domain cannot be combined with item selectors"
                )
            norm = NormalizedPurgeSelectors(domain_id=clean_domain)
        else:
            norm = normalize_purge_selectors(
                domain_id,
                doc_id=doc_id,
                confluence_page_id=confluence_page_id,
                jira_issue_key=jira_issue_key,
                repo_name=repo_name,
                file_path=file_path,
                commit_sha=commit_sha,
                blob_sha=blob_sha,
                has_object_keys=bool(clean_obj_keys),
            )
        clean_domain = norm.domain_id
        clean_repo = norm.repo_name
        clean_file = norm.file_path
        clean_commit = norm.commit_sha
        clean_blob = norm.blob_sha
        clean_doc = norm.doc_id
        clean_cf = norm.confluence_page_id
        clean_jira = norm.jira_issue_key

        t0 = time.perf_counter()
        warnings: list[str] = []
        pg17_deleted: dict[str, int] = {}
        zoekt_deleted = 0
        object_store_deleted: list[str] = []
        perm_invalidated = False
        bm25s_action = "none"

        is_pg = isinstance(self.repository, PostgresRLSRepository) or (
            self.connection_manager is not None
        )

        # Capture file/repo hints for commit_sha or blob_sha before DB rows are erased.
        pre_commit_files: list[tuple[str, str]] = []
        if (clean_commit or clean_blob) and self.repository is not None:
            pre_commit_files = self._collect_matching_repo_files(
                principal,
                clean_domain,
                is_pg=is_pg,
                commit_sha=clean_commit,
                blob_sha=clean_blob,
            )

        # 1. PostgreSQL 17 / Repository Purge
        has_db_selectors = any(
            (clean_doc, clean_cf, clean_jira, clean_repo, clean_file, clean_commit, clean_blob)
        )
        if purge_domain and self.repository is not None:
            if is_pg:
                if self.connection_manager is None:
                    raise RuntimeError("PostgresRLSRepository purge requires RLSConnectionManager")
                with self.connection_manager.scoped_transaction(principal) as tx_conn:
                    pg17_deleted = self._purge_domain_pg(tx_conn, clean_domain)
            else:
                pg17_deleted = self._purge_domain_mem(principal, clean_domain)
        elif (
            has_db_selectors
            and self.repository is not None
            and hasattr(self.repository, "purge_domain_artifacts")
        ):
            if is_pg:
                if self.connection_manager is None:
                    raise RuntimeError("PostgresRLSRepository purge requires RLSConnectionManager")
                with self.connection_manager.scoped_transaction(principal) as tx_conn:
                    pg17_deleted = self.repository.purge_domain_artifacts(
                        tx_conn,
                        clean_domain,
                        doc_id=clean_doc,
                        confluence_page_id=clean_cf,
                        jira_issue_key=clean_jira,
                        repo_name=clean_repo,
                        file_path=clean_file,
                        commit_sha=clean_commit,
                        blob_sha=clean_blob,
                        include_derived_wiki=include_derived_wiki,
                    )
            else:
                pg17_deleted = self.repository.purge_domain_artifacts(
                    principal,
                    clean_domain,
                    doc_id=clean_doc,
                    confluence_page_id=clean_cf,
                    jira_issue_key=clean_jira,
                    repo_name=clean_repo,
                    file_path=clean_file,
                    commit_sha=clean_commit,
                    blob_sha=clean_blob,
                    include_derived_wiki=include_derived_wiki,
                )

        # 1b. On-disk <domains_dir>/<domain_id>/whole_doc_bm25s purge / atomic rebuild
        bm25s_dir = self._resolve_safe_bm25s_dir(clean_domain)
        bm25s_existed = bm25s_dir is not None and bm25s_dir.exists()
        if bm25s_existed and bm25s_dir is not None:
            bm25s_action = self._sync_or_remove_bm25s(
                principal=principal,
                norm=norm,
                idx_dir=bm25s_dir,
                is_pg=is_pg,
                purge_domain=purge_domain,
                include_derived_wiki=include_derived_wiki,
                warnings=warnings,
            )

        # 2. Zoekt Trigram Index & ACL Bitmap Purge
        if self.zoekt_index is not None:
            if purge_domain:
                zoekt_deleted += self._purge_zoekt_domain(principal.tenant_id, clean_domain)
            else:
                zoekt_deleted += self._purge_zoekt(
                    principal.tenant_id,
                    clean_domain,
                    repo_name=clean_repo,
                    file_path=clean_file,
                    blob_sha=clean_blob,
                    commit_files=pre_commit_files,
                )

        # 3. Object Store (GCS / S3 / MinIO / InMemory) Purge
        if self.object_store is not None:
            keys_to_delete = list(dict.fromkeys(clean_obj_keys))
            domain_prefix = f"tenants/{principal.tenant_id}/domains/{clean_domain}/"
            try:
                listed = self.object_store.list_keys(
                    domain_prefix,
                    expected_tenant_id=principal.tenant_id,
                )
            except (OSError, ValueError, RuntimeError) as exc:
                warnings.append(f"object_store.list_keys failed ({type(exc).__name__}): {exc}")
                listed = []

            for k in listed:
                if (purge_domain or self._object_key_matches(k, norm)) and k not in keys_to_delete:
                    keys_to_delete.append(k)

            for k in keys_to_delete:
                try:
                    self.object_store.delete(k, expected_tenant_id=principal.tenant_id)
                    object_store_deleted.append(k)
                except (OSError, ValueError, RuntimeError) as exc:
                    warnings.append(
                        f"object_store.delete({k}) failed ({type(exc).__name__}): {exc}"
                    )

        # 4. Permission Mirror Cache Invalidation (multi-pod, fail-closed)
        if self.permission_cache is not None:
            perm_invalidated = self._invalidate_permission_cache(principal=principal, norm=norm)

        # 5. Deterministic Post-Purge Zero-Residue Verification across all stores
        residue_details = self._verify_zero_residue(
            principal=principal,
            norm=norm,
            is_pg=is_pg,
            checked_object_keys=object_store_deleted,
            commit_files=pre_commit_files,
            include_derived_wiki=include_derived_wiki,
            purge_domain=purge_domain,
            bm25s_dir=bm25s_dir,
            bm25s_existed=bm25s_existed,
        )
        residue_found = sum(residue_details.values())
        elapsed_seconds = round(time.perf_counter() - t0, 4)
        sla_met = elapsed_seconds < self.sla_seconds and residue_found == 0

        return ArtifactPurgeReport(
            domain_id=clean_domain,
            tenant_id=str(principal.tenant_id),
            selectors={
                "repo_name": clean_repo,
                "file_path": clean_file,
                "commit_sha": clean_commit,
                "blob_sha": clean_blob,
                "doc_id": clean_doc,
                "confluence_page_id": clean_cf,
                "jira_issue_key": clean_jira,
                "object_keys": clean_obj_keys,
                "include_derived_wiki": include_derived_wiki,
                "purge_domain": purge_domain,
            },
            pg17_deleted=pg17_deleted,
            zoekt_deleted=zoekt_deleted,
            object_store_deleted=object_store_deleted,
            permission_cache_invalidated=perm_invalidated,
            residue_found=residue_found,
            residue_details=residue_details,
            elapsed_seconds=elapsed_seconds,
            sla_seconds=self.sla_seconds,
            sla_met=sla_met,
            warnings=warnings,
            whole_doc_bm25s_action=bm25s_action,
        )

    def _resolve_safe_bm25s_dir(self, domain_id: str) -> Path | None:
        clean = domain_id.strip()
        if not clean or "/" in clean or "\\" in clean or "\x00" in clean or clean in {".", ".."}:
            return None
        base_real = os.path.realpath(str(self.domains_dir))
        raw_target = os.path.join(base_real, clean, "whole_doc_bm25s")
        if Path(raw_target).is_symlink():
            raise ValueError(f"Refusing symlinked whole_doc_bm25s directory for '{clean}'.")
        idx_real = os.path.realpath(raw_target)
        if not idx_real.startswith(base_real + os.sep):
            raise ValueError(f"Refusing untrusted whole_doc_bm25s path for '{clean}'.")
        return Path(idx_real)

    def _sync_or_remove_bm25s(
        self,
        *,
        principal: PrincipalContext,
        norm: NormalizedPurgeSelectors,
        idx_dir: Path,
        is_pg: bool,
        purge_domain: bool,
        include_derived_wiki: bool,
        warnings: list[str],
    ) -> str:
        should_update = purge_domain or bool(
            norm.doc_id
            or norm.confluence_page_id
            or norm.jira_issue_key
            or (norm.repo_name and not norm.file_path and include_derived_wiki)
        )
        if not should_update:
            return "none"

        if purge_domain:
            shutil.rmtree(idx_dir, ignore_errors=False)
            clear_bm25s_channel_cache()
            return "removed"

        remaining_docs: list[tuple[str, str]] = []
        if is_pg and self.connection_manager is not None:
            with self.connection_manager.scoped_transaction(principal) as tx_conn:
                rows = tx_conn.execute(
                    "SELECT doc_id, content FROM whole_documents "
                    "WHERE domain_id = %s ORDER BY doc_id;",
                    (norm.domain_id,),
                ).fetchall()
                remaining_docs = [(str(r[0]), str(r[1] or "")) for r in rows]
        elif self.repository is not None and hasattr(self.repository, "_docs"):
            grouped: dict[str, list[Any]] = defaultdict(list)
            for d in self.repository._docs.values():
                if (
                    d.tenant_id == principal.tenant_id
                    and d.domain_id == norm.domain_id
                    and not d.is_stale
                ):
                    grouped[d.doc_id].append(d)
            for did in sorted(grouped):
                ordered = sorted(grouped[did], key=lambda c: (c.chunk_ordinal, str(c.chunk_id)))
                body = "\n\n".join(
                    c.verbatim_content for c in ordered if c.verbatim_content
                ).strip()
                if body:
                    remaining_docs.append((did, body))

        if not remaining_docs:
            shutil.rmtree(idx_dir, ignore_errors=False)
            clear_bm25s_channel_cache()
            return "removed"

        try:
            _build_bm25s_index_atomic(
                index_dir=idx_dir,
                doc_ids=[d for d, _ in remaining_docs],
                contents=[c for _, c in remaining_docs],
            )
            clear_bm25s_channel_cache()
            return "rebuilt"
        except Exception as exc:
            warnings.append(
                f"whole_doc_bm25s rebuild failed ({type(exc).__name__}); "
                "removing stale index fail-closed."
            )
            shutil.rmtree(idx_dir, ignore_errors=True)
            clear_bm25s_channel_cache()
            return "removed"

    def _invalidate_permission_cache(
        self,
        *,
        principal: PrincipalContext,
        norm: NormalizedPurgeSelectors,
    ) -> bool:
        cache = self.permission_cache
        if cache is None:
            return False
        invalidated_any = False
        if hasattr(cache, "invalidate_scope_prefix"):
            prefixes: list[str] = [f"domain:{norm.domain_id}"]
            if norm.repo_name:
                repo_tokens: list[str] = [norm.repo_name, norm.repo_name.replace("/", "_")]
                with contextlib.suppress(ValueError):
                    repo_tokens.append(sanitize_scope_identifier(norm.repo_name))
                for tok in dict.fromkeys(repo_tokens):
                    prefixes.append(f"repo:{tok}:")
            if norm.confluence_page_id:
                prefixes.append("confluence:")
            if norm.jira_issue_key:
                prefixes.append("jira:")

            try:
                params = inspect.signature(cache.invalidate_scope_prefix).parameters
                accepts_tid = "tenant_id" in params or any(
                    p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
                )
            except (TypeError, ValueError):
                accepts_tid = False

            for pfx in dict.fromkeys(prefixes):
                if accepts_tid:
                    cache.invalidate_scope_prefix(pfx, tenant_id=principal.tenant_id)
                else:
                    cache.invalidate_scope_prefix(pfx)
            invalidated_any = True

        if hasattr(cache, "invalidate_tenant"):
            cache.invalidate_tenant(principal.tenant_id)
            invalidated_any = True
        elif not invalidated_any and hasattr(cache, "invalidate_user"):
            try:
                u_params = inspect.signature(cache.invalidate_user).parameters
                u_tid = "tenant_id" in u_params or any(
                    p.kind == inspect.Parameter.VAR_KEYWORD for p in u_params.values()
                )
            except (TypeError, ValueError):
                u_tid = False
            if u_tid:
                cache.invalidate_user(principal.user_id, tenant_id=principal.tenant_id)
            else:
                cache.invalidate_user(principal.user_id)
            invalidated_any = True
        elif not invalidated_any and hasattr(cache, "clear"):
            cache.clear()
            invalidated_any = True
        return invalidated_any

    @staticmethod
    def _purge_domain_pg(conn: Any, domain_id: str) -> dict[str, int]:
        from context_scout.db.repos.pg_lexical_bm25 import purge_lexical_for_domain

        counts: dict[str, int] = {"doc_chunk_lexical": purge_lexical_for_domain(conn, domain_id)}
        counts["repo_commits"] = max(
            conn.execute(
                "DELETE FROM repo_commits WHERE repo_id IN ("
                "SELECT repo_id FROM repositories WHERE domain_id = %s);",
                (domain_id,),
            ).rowcount
            or 0,
            0,
        )
        for tbl in _DOMAIN_SCOPED_TABLES:
            cur = conn.execute(f"DELETE FROM {tbl} WHERE domain_id = %s;", (domain_id,))
            counts[tbl] = max(cur.rowcount or 0, 0)
        return counts

    def _purge_domain_mem(self, principal: PrincipalContext, domain_id: str) -> dict[str, int]:
        repo = self.repository
        assert repo is not None
        counts: dict[str, int] = {}
        tid = principal.tenant_id
        with repo._lock:
            rid_set = {
                k for k, v in repo._repos.items() if v.tenant_id == tid and v.domain_id == domain_id
            }
            for store_name, attr in (
                ("code_files", "_files"),
                ("ast_symbols", "_symbols"),
                ("ast_edges", "_edges"),
                ("doc_chunks", "_docs"),
                ("repositories", "_repos"),
                ("confluence_pages", "_confluence"),
                ("jira_issues", "_jira"),
                ("ref_snapshots", "_ref_snapshots"),
                ("side_effects", "_side_effects"),
                ("execution_telemetry", "_telemetry"),
            ):
                mapping = getattr(repo, attr, {})
                del_keys = [
                    k
                    for k, v in mapping.items()
                    if v.tenant_id == tid and getattr(v, "domain_id", None) == domain_id
                ]
                for k in del_keys:
                    mapping.pop(k, None)
                counts[store_name] = len(del_keys)
            c_del = [
                k
                for k, v in getattr(repo, "_commits", {}).items()
                if v.tenant_id == tid and v.repo_id in rid_set
            ]
            for k in c_del:
                repo._commits.pop(k, None)
            counts["repo_commits"] = len(c_del)
            for attr in ("_overlay_deltas", "_sessions"):
                m = getattr(repo, attr, {})
                for k in [
                    dk
                    for dk, dv in m.items()
                    if (dk[0] if attr == "_sessions" else dv.tenant_id) == tid
                    and dv.domain_id == domain_id
                ]:
                    m.pop(k, None)
            for attr in ("_model_artifacts", "_watermarks", "_embedding_spaces"):
                m = getattr(repo, attr, {})
                for k in [mk for mk in m if mk[0] == tid and mk[1] == domain_id]:
                    m.pop(k, None)
            repo._sync_manifests.pop((tid, domain_id), None)
        return counts

    def _purge_zoekt_domain(self, tenant_id: UUID, domain_id: str) -> int:
        zoekt = self.zoekt_index
        if zoekt is None:
            return 0
        repos: set[str] = set()
        if hasattr(zoekt, "_docs") and hasattr(zoekt, "_lock"):
            with zoekt._lock:
                repos = {
                    doc.repo_name
                    for doc in zoekt._docs.values()
                    if doc.tenant_id == tenant_id and doc.domain_id == domain_id
                }
        deleted = 0
        for rname in sorted(repos):
            deleted += self._purge_zoekt(
                tenant_id,
                domain_id,
                repo_name=rname,
                file_path=None,
                blob_sha=None,
                commit_files=(),
            )
        return deleted

    def _collect_matching_repo_files(
        self,
        principal: PrincipalContext,
        domain_id: str,
        *,
        is_pg: bool,
        commit_sha: str | None,
        blob_sha: str | None,
    ) -> list[tuple[str, str]]:
        repo = self.repository
        if repo is None:
            return []
        files: list[Any] = []
        try:
            if is_pg and self.connection_manager is not None:
                with self.connection_manager.scoped_transaction(principal) as tx_conn:
                    if hasattr(repo, "list_visible_code_file_records"):
                        files = repo.list_visible_code_file_records(tx_conn, domain_id)
            elif hasattr(repo, "list_visible_code_file_records"):
                files = repo.list_visible_code_file_records(principal, domain_id)
            elif hasattr(repo, "_files"):
                files = [
                    f
                    for f in repo._files.values()
                    if f.tenant_id == principal.tenant_id and f.domain_id == domain_id
                ]
        except Exception as exc:
            logger.debug("Pre-purge file scan skipped (%s): %s", type(exc).__name__, exc)
            return []

        matches: list[tuple[str, str]] = []
        for f in files:
            commit_hit = bool(commit_sha and getattr(f, "git_commit_sha", None) == commit_sha)
            blob_hit = bool(blob_sha and getattr(f, "git_blob_sha", None) == blob_sha)
            if commit_hit or blob_hit:
                matches.append((f.repo_name, f.file_path))
        return list(dict.fromkeys(matches))

    def _purge_zoekt(
        self,
        tenant_id: UUID,
        domain_id: str,
        *,
        repo_name: str | None,
        file_path: str | None,
        blob_sha: str | None,
        commit_files: Sequence[tuple[str, str]],
    ) -> int:
        zoekt = self.zoekt_index
        if zoekt is None:
            return 0
        deleted = 0
        repo_variants = (
            list(dict.fromkeys([repo_name, repo_name.replace("/", "_")])) if repo_name else []
        )
        if repo_variants and file_path:
            for rvar in repo_variants:
                if hasattr(zoekt, "delete_file_all_branches"):
                    deleted += int(
                        zoekt.delete_file_all_branches(
                            tenant_id=tenant_id,
                            domain_id=domain_id,
                            repo_name=rvar,
                            file_path=file_path,
                        )
                    )
                elif hasattr(zoekt, "delete_file") and zoekt.delete_file(
                    tenant_id=tenant_id, domain_id=domain_id, repo_name=rvar, file_path=file_path
                ):
                    deleted += 1
        elif repo_variants:
            for rvar in repo_variants:
                if hasattr(zoekt, "purge_repo"):
                    deleted += int(
                        zoekt.purge_repo(tenant_id=tenant_id, domain_id=domain_id, repo_name=rvar)
                    )
                elif hasattr(zoekt, "delete_repo_files"):
                    deleted += int(
                        zoekt.delete_repo_files(
                            tenant_id=tenant_id, domain_id=domain_id, repo_name=rvar
                        )
                    )
                    if hasattr(zoekt, "acl_registry"):
                        zoekt.acl_registry.remove_repo(tenant_id, domain_id, rvar)
        if blob_sha and hasattr(zoekt, "purge_by_checksum"):
            deleted += int(
                zoekt.purge_by_checksum(tenant_id=tenant_id, domain_id=domain_id, checksum=blob_sha)
            )
        for rname, fpath in commit_files:
            if hasattr(zoekt, "delete_file_all_branches"):
                deleted += int(
                    zoekt.delete_file_all_branches(
                        tenant_id=tenant_id, domain_id=domain_id, repo_name=rname, file_path=fpath
                    )
                )
        return deleted

    @staticmethod
    def _object_key_matches(key: str, norm: NormalizedPurgeSelectors) -> bool:
        if norm.repo_name and norm.file_path:
            rv = {norm.repo_name, norm.repo_name.replace("/", "_")}
            if any(f"/{r}/" in key or f"repos/{r}/" in key for r in rv) and (
                key.endswith(f"/{norm.file_path}") or f"/{norm.file_path}" in key
            ):
                return True
        elif norm.repo_name:
            rv = {norm.repo_name, norm.repo_name.replace("/", "_")}
            if any(f"/{r}/" in key or key.endswith(f"/{r}") or f"repos/{r}" in key for r in rv):
                return True
        return bool(
            (norm.commit_sha and norm.commit_sha in key)
            or (norm.blob_sha and norm.blob_sha in key)
            or (norm.doc_id and norm.doc_id in key)
            or (norm.confluence_page_id and f"confluence/{norm.confluence_page_id}" in key)
            or (norm.jira_issue_key and f"jira/{norm.jira_issue_key}" in key)
        )

    def _verify_zero_residue(
        self,
        *,
        principal: PrincipalContext,
        norm: NormalizedPurgeSelectors,
        is_pg: bool,
        checked_object_keys: Sequence[str],
        commit_files: Sequence[tuple[str, str]],
        include_derived_wiki: bool = True,
        purge_domain: bool = False,
        bm25s_dir: Path | None = None,
        bm25s_existed: bool = False,
    ) -> dict[str, int]:
        db_residue = 0
        zoekt_residue = 0
        object_residue = 0
        bm25s_residue = 0
        if self.repository is not None:
            if is_pg and self.connection_manager is not None:
                with self.connection_manager.scoped_transaction(principal) as tx_conn:
                    db_residue = self._count_pg_residue(
                        tx_conn,
                        domain_id=norm.domain_id,
                        repo_name=norm.repo_name,
                        file_path=norm.file_path,
                        commit_sha=norm.commit_sha,
                        blob_sha=norm.blob_sha,
                        doc_id=norm.doc_id,
                        confluence_page_id=norm.confluence_page_id,
                        jira_issue_key=norm.jira_issue_key,
                        include_derived_wiki=include_derived_wiki,
                        purge_domain=purge_domain,
                    )
            elif not is_pg and hasattr(self.repository, "_files"):
                db_residue = self._count_mem_residue(
                    principal,
                    domain_id=norm.domain_id,
                    repo_name=norm.repo_name,
                    file_path=norm.file_path,
                    commit_sha=norm.commit_sha,
                    blob_sha=norm.blob_sha,
                    doc_id=norm.doc_id,
                    confluence_page_id=norm.confluence_page_id,
                    jira_issue_key=norm.jira_issue_key,
                    include_derived_wiki=include_derived_wiki,
                    purge_domain=purge_domain,
                )

        if self.zoekt_index is not None and hasattr(self.zoekt_index, "_docs"):
            r_variants = (
                {norm.repo_name, norm.repo_name.replace("/", "_")} if norm.repo_name else set()
            )
            with self.zoekt_index._lock:
                for doc in self.zoekt_index._docs.values():
                    if doc.tenant_id != principal.tenant_id or doc.domain_id != norm.domain_id:
                        continue
                    if (
                        purge_domain
                        or (
                            r_variants
                            and norm.file_path
                            and doc.repo_name in r_variants
                            and doc.file_path == norm.file_path
                        )
                        or (r_variants and not norm.file_path and doc.repo_name in r_variants)
                        or (norm.blob_sha and doc.checksum == norm.blob_sha)
                        or (commit_files and (doc.repo_name, doc.file_path) in commit_files)
                    ):
                        zoekt_residue += 1
                if r_variants and not norm.file_path and hasattr(self.zoekt_index, "acl_registry"):
                    for rv in r_variants:
                        if (
                            self.zoekt_index.acl_registry.get_repo_id(
                                principal.tenant_id, norm.domain_id, rv
                            )
                            is not None
                        ):
                            zoekt_residue += 1

        if self.object_store is not None:
            for k in checked_object_keys:
                try:
                    if self.object_store.exists(k, expected_tenant_id=principal.tenant_id):
                        object_residue += 1
                except (OSError, ValueError, RuntimeError):
                    object_residue += 1

        if bm25s_dir is not None and bm25s_dir.exists():
            bm25s_residue = self._count_bm25s_residue(
                bm25s_dir,
                norm=norm,
                include_derived_wiki=include_derived_wiki,
                purge_domain=purge_domain,
            )

        details = {"pg17": db_residue, "zoekt": zoekt_residue, "object_store": object_residue}
        if bm25s_existed or bm25s_residue > 0:
            details["whole_doc_bm25s"] = bm25s_residue
        return details

    @staticmethod
    def _count_bm25s_residue(
        idx_dir: Path,
        *,
        norm: NormalizedPurgeSelectors,
        include_derived_wiki: bool,
        purge_domain: bool,
    ) -> int:
        import json as _json

        doc_ids_path = idx_dir / "doc_ids.json"
        if doc_ids_path.is_symlink() or not doc_ids_path.is_file():
            return 1 if purge_domain else 0
        try:
            raw_ids = _json.loads(doc_ids_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return 1
        if not isinstance(raw_ids, list):
            return 1
        ids = [str(x) for x in raw_ids]
        if purge_domain:
            return max(len(ids), 1)
        tgt_doc = norm.doc_id or (
            f"confluence:{norm.confluence_page_id}"
            if norm.confluence_page_id
            else f"jira:{norm.jira_issue_key}"
            if norm.jira_issue_key
            else None
        )
        if tgt_doc:
            return sum(1 for d in ids if d == tgt_doc)
        if norm.repo_name and not norm.file_path and include_derived_wiki:
            prefixes = (
                f"repo_wiki:{norm.repo_name}",
                f"repo_wiki:{norm.repo_name.replace('/', '_')}",
            )
            return sum(
                1 for d in ids if d in prefixes or any(d.startswith(f"{p}:") for p in prefixes)
            )
        return 0

    def _count_pg_residue(
        self,
        conn: Any,
        *,
        domain_id: str,
        repo_name: str | None,
        file_path: str | None,
        commit_sha: str | None,
        blob_sha: str | None,
        doc_id: str | None,
        confluence_page_id: str | None,
        jira_issue_key: str | None,
        include_derived_wiki: bool = True,
        purge_domain: bool = False,
    ) -> int:
        def _cnt(sql: str, params: tuple[Any, ...]) -> int:
            row = conn.execute(sql, params).fetchone()
            return int(str(row[0])) if row else 0

        residue = 0
        if purge_domain:
            for tbl in (
                "doc_chunk_lexical",
                "doc_term_stats",
                "doc_corpus_stats",
                *_DOMAIN_SCOPED_TABLES,
            ):
                residue += _cnt(f"SELECT COUNT(*) FROM {tbl} WHERE domain_id = %s;", (domain_id,))
            residue += _cnt(
                "SELECT COUNT(*) FROM repo_commits "
                "WHERE repo_id IN (SELECT repo_id FROM repositories WHERE domain_id = %s);",
                (domain_id,),
            )
            return residue

        if doc_id or confluence_page_id or jira_issue_key:
            tgt_doc = doc_id or (
                f"confluence:{confluence_page_id}"
                if confluence_page_id
                else f"jira:{jira_issue_key}"
            )
            for tbl in ("doc_chunks", "doc_summaries", "doc_entities", "whole_documents"):
                residue += _cnt(
                    f"SELECT COUNT(*) FROM {tbl} WHERE domain_id = %s AND doc_id = %s;",
                    (domain_id, tgt_doc),
                )
            residue += _cnt(
                "SELECT COUNT(*) FROM doc_chunk_lexical WHERE domain_id = %s AND chunk_id IN ("
                "SELECT chunk_id FROM doc_chunks WHERE domain_id = %s AND doc_id = %s);",
                (domain_id, domain_id, tgt_doc),
            )
            residue += _cnt(
                "SELECT COUNT(*) FROM doc_edges WHERE domain_id = %s "
                "AND (src_doc_id = %s OR dst_doc_id = %s);",
                (domain_id, tgt_doc, tgt_doc),
            )
            residue += _cnt(
                "SELECT COUNT(*) FROM doc_term_stats WHERE domain_id = %s AND doc_freq <= 0;",
                (domain_id,),
            )
        if confluence_page_id:
            residue += _cnt(
                "SELECT COUNT(*) FROM confluence_pages "
                "WHERE domain_id = %s AND confluence_page_id = %s;",
                (domain_id, confluence_page_id),
            )
        if jira_issue_key:
            residue += _cnt(
                "SELECT COUNT(*) FROM jira_issues WHERE domain_id = %s AND issue_key = %s;",
                (domain_id, jira_issue_key),
            )
        if repo_name and file_path:
            rv = [repo_name, repo_name.replace("/", "_")]
            f_sub = (
                "SELECT file_id FROM code_files "
                "WHERE domain_id = %s AND repo_name = ANY(%s::text[]) AND file_path = %s"
            )
            s_sub = (
                f"SELECT symbol_id FROM ast_symbols WHERE domain_id = %s AND file_id IN ({f_sub})"
            )
            for tbl in ("code_files", "side_effects"):
                residue += _cnt(
                    f"SELECT COUNT(*) FROM {tbl} "
                    "WHERE domain_id = %s AND repo_name = ANY(%s::text[]) AND file_path = %s;",
                    (domain_id, rv, file_path),
                )
            residue += _cnt(
                "SELECT COUNT(*) FROM overlay_file_deltas "
                "WHERE domain_id = %s AND repo_name = ANY(%s::text[]) "
                "AND (file_path = %s OR previous_file_path = %s);",
                (domain_id, rv, file_path, file_path),
            )
            residue += _cnt(
                f"SELECT COUNT(*) FROM ast_symbols WHERE domain_id = %s AND file_id IN ({f_sub});",
                (domain_id, domain_id, rv, file_path),
            )
            residue += _cnt(
                f"SELECT COUNT(*) FROM ast_edges WHERE domain_id = %s "
                f"AND (source_symbol_id IN ({s_sub}) OR target_symbol_id IN ({s_sub}));",
                (
                    domain_id,
                    domain_id,
                    domain_id,
                    rv,
                    file_path,
                    domain_id,
                    domain_id,
                    rv,
                    file_path,
                ),
            )
        elif repo_name:
            clean_repo = repo_name.replace("/", "_")
            rv = [repo_name, clean_repo]
            for tbl in (
                "code_files",
                "side_effects",
                "repositories",
                "overlay_file_deltas",
                "ref_snapshots",
            ):
                residue += _cnt(
                    f"SELECT COUNT(*) FROM {tbl} "
                    "WHERE domain_id = %s AND repo_name = ANY(%s::text[]);",
                    (domain_id, rv),
                )
            residue += _cnt(
                "SELECT COUNT(*) FROM repo_commits WHERE repo_id IN ("
                "SELECT repo_id FROM repositories "
                "WHERE domain_id = %s AND repo_name = ANY(%s::text[]));",
                (domain_id, rv),
            )
            sym_cond = (
                "domain_id = %s AND ("
                "file_id IN (SELECT file_id FROM code_files "
                "WHERE domain_id = %s AND repo_name = ANY(%s::text[])) "
                "OR repo_id IN (SELECT repo_id FROM repositories "
                "WHERE domain_id = %s AND repo_name = ANY(%s::text[])) "
                "OR split_part(qualified_name, '::', 1) = ANY(%s::text[]))"
            )
            sym_p = (domain_id, domain_id, rv, domain_id, rv, rv)
            residue += _cnt(f"SELECT COUNT(*) FROM ast_symbols WHERE {sym_cond};", sym_p)
            residue += _cnt(
                f"SELECT COUNT(*) FROM ast_edges WHERE domain_id = %s AND ("
                f"source_symbol_id IN (SELECT symbol_id FROM ast_symbols WHERE {sym_cond}) "
                f"OR target_symbol_id IN (SELECT symbol_id FROM ast_symbols WHERE {sym_cond}));",
                (domain_id, *sym_p, *sym_p),
            )
            if include_derived_wiki:
                w1, w1_p = f"repo_wiki:{repo_name}", f"repo_wiki:{repo_name}:%"
                w2, w2_p = f"repo_wiki:{clean_repo}", f"repo_wiki:{clean_repo}:%"
                w_match = "(doc_id = %s OR doc_id LIKE %s OR doc_id = %s OR doc_id LIKE %s)"
                w_p = (domain_id, w1, w1_p, w2, w2_p)
                residue += _cnt(
                    f"SELECT COUNT(*) FROM doc_chunks WHERE domain_id = %s "
                    f"AND source_type = 'repo_wiki' AND {w_match};",
                    w_p,
                )
                for g_tbl in ("doc_summaries", "doc_entities", "whole_documents"):
                    residue += _cnt(
                        f"SELECT COUNT(*) FROM {g_tbl} WHERE domain_id = %s AND {w_match};",
                        w_p,
                    )
                residue += _cnt(
                    f"SELECT COUNT(*) FROM doc_edges WHERE domain_id = %s AND ("
                    f"{w_match.replace('doc_id', 'src_doc_id')} OR "
                    f"{w_match.replace('doc_id', 'dst_doc_id')});",
                    (domain_id, w1, w1_p, w2, w2_p, w1, w1_p, w2, w2_p),
                )
                residue += _cnt(
                    "SELECT COUNT(*) FROM doc_term_stats WHERE domain_id = %s AND doc_freq <= 0;",
                    (domain_id,),
                )
        elif commit_sha:
            for q_sql, q_p in (
                (
                    "SELECT COUNT(*) FROM code_files WHERE domain_id = %s AND git_commit_sha = %s;",
                    (domain_id, commit_sha),
                ),
                (
                    "SELECT COUNT(*) FROM repo_commits WHERE commit_sha = %s "
                    "AND repo_id IN (SELECT repo_id FROM repositories WHERE domain_id = %s);",
                    (commit_sha, domain_id),
                ),
                (
                    "SELECT COUNT(*) FROM ref_snapshots WHERE domain_id = %s "
                    "AND (head_commit_sha = %s OR base_commit_sha = %s);",
                    (domain_id, commit_sha, commit_sha),
                ),
                (
                    "SELECT COUNT(*) FROM overlay_file_deltas WHERE snapshot_id IN ("
                    "SELECT snapshot_id FROM ref_snapshots WHERE domain_id = %s "
                    "AND (head_commit_sha = %s OR base_commit_sha = %s));",
                    (domain_id, commit_sha, commit_sha),
                ),
            ):
                residue += _cnt(q_sql, q_p)
        elif blob_sha:
            residue += _cnt(
                "SELECT COUNT(*) FROM code_files WHERE domain_id = %s AND git_blob_sha = %s;",
                (domain_id, blob_sha),
            )
            residue += _cnt(
                "SELECT COUNT(*) FROM overlay_file_deltas WHERE domain_id = %s "
                "AND (overlay_blob_sha = %s OR base_blob_sha = %s);",
                (domain_id, blob_sha, blob_sha),
            )
        return residue

    def _count_mem_residue(
        self,
        principal: PrincipalContext,
        *,
        domain_id: str,
        repo_name: str | None,
        file_path: str | None,
        commit_sha: str | None,
        blob_sha: str | None,
        doc_id: str | None,
        confluence_page_id: str | None,
        jira_issue_key: str | None,
        include_derived_wiki: bool = True,
        purge_domain: bool = False,
    ) -> int:
        repo = self.repository
        assert repo is not None
        tid = principal.tenant_id

        def _mcnt(mapping: Any, pred: Any = None) -> int:
            return sum(
                1
                for item in mapping.values()
                if item.tenant_id == tid
                and item.domain_id == domain_id
                and (pred is None or pred(item))
            )

        if purge_domain:
            return sum(
                _mcnt(m)
                for m in (
                    repo._docs,
                    repo._confluence,
                    repo._jira,
                    repo._files,
                    repo._side_effects,
                    repo._repos,
                    getattr(repo, "_symbols", {}),
                    getattr(repo, "_edges", {}),
                    getattr(repo, "_ref_snapshots", {}),
                    getattr(repo, "_overlay_deltas", {}),
                )
            )
        residue = 0
        tgt_doc = doc_id or (
            f"confluence:{confluence_page_id}"
            if confluence_page_id
            else f"jira:{jira_issue_key}"
            if jira_issue_key
            else None
        )
        if tgt_doc:
            residue += _mcnt(repo._docs, lambda d: d.doc_id == tgt_doc)
        if confluence_page_id:
            residue += _mcnt(repo._confluence, lambda p: p.confluence_page_id == confluence_page_id)
        if jira_issue_key:
            residue += _mcnt(repo._jira, lambda j: j.issue_key == jira_issue_key)
        rv = {repo_name, repo_name.replace("/", "_")} if repo_name else set()
        if rv and file_path:
            fids = {
                f.file_id
                for f in repo._files.values()
                if f.tenant_id == tid
                and f.domain_id == domain_id
                and f.repo_name in rv
                and f.file_path == file_path
            }
            residue += len(fids)
            residue += _mcnt(
                repo._side_effects, lambda s: s.repo_name in rv and s.file_path == file_path
            )
            residue += _mcnt(
                getattr(repo, "_overlay_deltas", {}),
                lambda d: (
                    d.repo_name in rv
                    and (d.file_path == file_path or d.previous_file_path == file_path)
                ),
            )
            residue += _mcnt(getattr(repo, "_symbols", {}), lambda sym: sym.file_id in fids)
        elif rv:
            fids = {
                f.file_id
                for f in repo._files.values()
                if f.tenant_id == tid and f.domain_id == domain_id and f.repo_name in rv
            }
            rids = {
                r.repo_id
                for r in repo._repos.values()
                if r.tenant_id == tid and r.domain_id == domain_id and r.repo_name in rv
            }
            residue += len(fids) + len(rids)
            residue += _mcnt(repo._side_effects, lambda s: s.repo_name in rv)
            residue += _mcnt(getattr(repo, "_overlay_deltas", {}), lambda d: d.repo_name in rv)
            residue += _mcnt(getattr(repo, "_ref_snapshots", {}), lambda sn: sn.repo_name in rv)
            residue += _mcnt(
                getattr(repo, "_symbols", {}),
                lambda sym: (
                    sym.file_id in fids
                    or (sym.repo_id is not None and sym.repo_id in rids)
                    or sym.qualified_name.split("::", 1)[0] in rv
                ),
            )
            if include_derived_wiki and repo_name:
                wp = (f"repo_wiki:{repo_name}", f"repo_wiki:{repo_name.replace('/', '_')}")
                residue += _mcnt(
                    repo._docs,
                    lambda d: (
                        d.source_type == "repo_wiki"
                        and (d.doc_id in wp or any(d.doc_id.startswith(f"{p}:") for p in wp))
                    ),
                )
        elif commit_sha:
            residue += _mcnt(repo._files, lambda f: f.git_commit_sha == commit_sha)
        elif blob_sha:
            residue += _mcnt(repo._files, lambda f: f.git_blob_sha == blob_sha)
        return residue


__all__ = ["ArtifactPurgeCoordinator", "ArtifactPurgeReport"]
