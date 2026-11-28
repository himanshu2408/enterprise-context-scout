"""GitMerkleIndexer coordinator and in-memory tracked repo re-sync."""

from __future__ import annotations

import logging
import time
import weakref
from collections import defaultdict
from dataclasses import replace as dc_replace
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

from psycopg import Connection

from context_scout.ast_engine.extractor import ASTExtractor
from context_scout.ast_engine.models import ParsedEdge, ParsedSymbol
from context_scout.db.repositories import (
    ASTEdgeRecord,
    ASTSymbolRecord,
    CodeFileRecord,
    InMemoryRLSRepository,
    PostgresRLSRepository,
)
from context_scout.ingestion.merkle_pkg.ast_file_processor import (
    _MerkleASTOwnershipOverlayMixin,
)
from context_scout.ingestion.merkle_pkg.blob_differ import (
    MerkleSyncStats,
    _MerkleTreeDifferMixin,
)
from context_scout.ingestion.merkle_pkg.push_sync import _MerklePushSyncMixin
from context_scout.ingestion.ownership_graph import CATALOG_INFO_FILENAMES, CODEOWNERS_FILENAMES
from context_scout.schemas.contracts import PrincipalContext

logger = logging.getLogger(__name__)

_TRACKED_IN_MEMORY_REPOS: dict[
    tuple[int, str, str],
    tuple[weakref.ReferenceType[InMemoryRLSRepository], Path, list[str], str],
] = {}


class GitMerkleIndexer(
    _MerkleTreeDifferMixin,
    _MerkleASTOwnershipOverlayMixin,
    _MerklePushSyncMixin,
):
    """Git Blob-SHA Merkle incremental indexer with Tree-Sitter AST extraction."""

    def __init__(
        self,
        extractor: ASTExtractor | None = None,
        embedder: Any | None = None,
        use_semantic_embeddings: bool = True,
        include_working_tree: bool = True,
    ) -> None:
        self.extractor = extractor or ASTExtractor()
        self.embedder = embedder
        self.use_semantic_embeddings = use_semantic_embeddings
        self.include_working_tree = include_working_tree

    def sync_in_memory(
        self,
        repo_dir: Path,
        repo: InMemoryRLSRepository,
        principal: PrincipalContext,
        domain_id: str,
        repo_name: str,
        allowed_scopes: list[str] | None = None,
        ref: str = "HEAD",
        isolate_by_commit: bool = False,
        include_working_tree: bool | None = None,
    ) -> MerkleSyncStats:
        """Incrementally indexes git repository into InMemoryRLSRepository."""
        start_time = time.perf_counter()
        use_wt = (
            (self.include_working_tree if include_working_tree is None else include_working_tree)
            and ref == "HEAD"
            and not isolate_by_commit
        )
        commit_sha, current_tree = self.get_git_tree(repo_dir, ref, include_working_tree=use_wt)
        effective_repo_name = f"{repo_name}@{commit_sha[:12]}" if isolate_by_commit else repo_name
        effective_scopes = list(allowed_scopes or principal.allowed_scopes)
        if ref == "HEAD" and not isolate_by_commit:
            _TRACKED_IN_MEMORY_REPOS[(id(repo), domain_id, effective_repo_name)] = (
                weakref.ref(repo),
                repo_dir.resolve(),
                effective_scopes,
                commit_sha,
            )
        existing_hashes = repo.get_file_blob_hashes(principal, domain_id, effective_repo_name)
        existing_map = {path: blob_sha for path, (_, blob_sha) in existing_hashes.items()}

        unchanged, new, modified, deleted = self.diff_merkle_tree(current_tree, existing_map)

        if not new and not modified and not deleted:
            duration_ms = round((time.perf_counter() - start_time) * 1000, 2)
            return MerkleSyncStats(
                total_files_scanned=len(current_tree),
                unchanged_files_skipped=len(unchanged),
                new_files_indexed=0,
                modified_files_reindexed=0,
                deleted_files_removed=0,
                total_symbols_stored=0,
                total_edges_stored=0,
                duration_ms=duration_ms,
                commit_sha=commit_sha,
                cache_hit=True,
            )

        for d in deleted:
            if d in existing_hashes:
                file_id, _ = existing_hashes[d]
                repo.delete_code_file(principal, file_id)

        for m in modified:
            if m in existing_hashes:
                file_id, _ = existing_hashes[m]
                repo.delete_code_file(principal, file_id)

        attr_matcher, manifest_files = self._build_attr_matcher_and_manifests(
            repo_dir, current_tree, ref, prefer_working_tree=use_wt
        )
        if any(p.rsplit("/", 1)[-1] == ".gitattributes" for p in (new | modified | deleted)):
            for fid, cf in list(repo._files.items()):
                if (
                    cf.tenant_id == principal.tenant_id
                    and cf.domain_id == domain_id
                    and cf.repo_name == effective_repo_name
                    and cf.file_path in unchanged
                ):
                    cls_res = self._classify_path(attr_matcher, cf.file_path)
                    repo._files[fid] = dc_replace(
                        cf,
                        ranking_weight=cls_res.ranking_weight,
                        is_generated=cls_res.is_generated,
                        is_vendored=cls_res.is_vendored,
                    )

        scopes = allowed_scopes or principal.allowed_scopes
        to_index = sorted(new | modified)

        total_symbols = 0
        total_edges = 0

        parsed_files_data: list[
            tuple[CodeFileRecord, list[ParsedSymbol], list[ParsedEdge], dict[str, UUID]]
        ] = []
        global_symbol_map: dict[str, UUID] = {}
        short_name_map: dict[str, list[UUID]] = defaultdict(list)

        for s in repo.list_visible_ast_symbols(principal, domain_id):
            global_symbol_map[s.qualified_name] = s.symbol_id
            short_name_map[s.qualified_name.split(".")[-1]].append(s.symbol_id)

        pre_parsed_inmem: dict[
            str, tuple[str, str | None, list[ParsedSymbol], list[ParsedEdge]]
        ] = {}
        batch_emb_items: list[tuple[str, list[ParsedSymbol]]] = []
        for file_path in to_index:
            blob_sha = current_tree[file_path]
            raw_content = self._read_blob_or_disk(
                repo_dir, file_path, blob_sha, ref, prefer_working_tree=use_wt
            )
            if raw_content is None:
                continue
            lang = self._detect_language(file_path)
            if lang:
                symbols, edges = self.extractor.parse_source(raw_content, lang, file_path=file_path)
                batch_emb_items.append((blob_sha, symbols))
            else:
                symbols, edges = [], []
            pre_parsed_inmem[file_path] = (raw_content, lang, symbols, edges)

        self._batch_prepopulate_symbol_embeddings(batch_emb_items)

        for file_path in to_index:
            parsed_entry = pre_parsed_inmem.get(file_path)
            if parsed_entry is None:
                continue
            blob_sha = current_tree[file_path]
            raw_content, lang, symbols, edges = parsed_entry
            lines = raw_content.splitlines()
            file_id = uuid4()
            cls_res = self._classify_path(attr_matcher, file_path)

            file_rec = CodeFileRecord(
                file_id=file_id,
                domain_id=domain_id,
                repo_name=effective_repo_name,
                file_path=file_path,
                git_commit_sha=commit_sha,
                git_blob_sha=blob_sha,
                language=lang or "text",
                allowed_scopes=scopes,
                raw_content=raw_content,
                line_count=len(lines),
                tenant_id=principal.tenant_id,
                ranking_weight=cls_res.ranking_weight,
                is_generated=cls_res.is_generated,
                is_vendored=cls_res.is_vendored,
            )
            repo.insert_code_file(principal, file_rec)

            if not lang:
                continue

            file_symbol_map: dict[str, UUID] = {}
            symbol_embeddings = self._compute_symbol_embeddings(symbols, blob_sha=blob_sha)

            for parsed_sym, emb in zip(symbols, symbol_embeddings, strict=True):
                sym_id = uuid4()
                sym_rec = ASTSymbolRecord(
                    symbol_id=sym_id,
                    file_id=file_id,
                    domain_id=domain_id,
                    qualified_name=parsed_sym.qualified_name,
                    symbol_kind=parsed_sym.symbol_kind,
                    start_line=parsed_sym.start_line,
                    end_line=parsed_sym.end_line,
                    signature_skeleton=parsed_sym.signature_skeleton,
                    contextual_summary=parsed_sym.contextual_summary,
                    allowed_scopes=scopes,
                    embedding=emb,
                    repo_qualified_id=parsed_sym.repo_qualified_id,
                    bare_name=parsed_sym.bare_name or parsed_sym.name,
                    tenant_id=principal.tenant_id,
                )
                repo.insert_ast_symbol(principal, sym_rec)
                file_symbol_map[parsed_sym.qualified_name] = sym_id
                global_symbol_map[parsed_sym.qualified_name] = sym_id
                short_name_map[parsed_sym.name].append(sym_id)
                total_symbols += 1

            parsed_files_data.append((file_rec, symbols, edges, file_symbol_map))

        for file_rec, _symbols, edges, file_symbol_map in parsed_files_data:
            for edge in edges:
                src_id = file_symbol_map.get(edge.source_qualified_name)
                if not src_id:
                    src_id = global_symbol_map.get(edge.source_qualified_name)
                if not src_id:
                    src_short = edge.source_qualified_name.split(".")[-1]
                    src_matches = short_name_map.get(src_short, [])
                    if src_matches:
                        src_id = src_matches[0]
                if not src_id:
                    continue

                target_id = global_symbol_map.get(edge.target_qualified_name)
                if not target_id:
                    target_short = edge.target_qualified_name.split(".")[-1]
                    matches = short_name_map.get(target_short, [])
                    if len(matches) == 1:
                        target_id = matches[0]

                edge_rec = ASTEdgeRecord(
                    edge_id=uuid4(),
                    domain_id=domain_id,
                    source_symbol_id=src_id,
                    target_qualified_name=edge.target_qualified_name,
                    target_symbol_id=target_id,
                    edge_kind=edge.edge_kind,
                    allowed_scopes=file_rec.allowed_scopes,
                    tenant_id=principal.tenant_id,
                )
                repo.insert_ast_edge(principal, edge_rec)
                total_edges += 1

        if manifest_files and any(
            p in CODEOWNERS_FILENAMES or p.rsplit("/", 1)[-1] in CATALOG_INFO_FILENAMES
            for p in manifest_files
        ):
            extra_syms, extra_edges = self._sync_ownership_in_memory(
                repo=repo,
                principal=principal,
                domain_id=domain_id,
                repo_name=effective_repo_name,
                current_tree=current_tree,
                manifest_files=manifest_files,
                allowed_scopes=scopes,
            )
            total_symbols += extra_syms
            total_edges += extra_edges

        duration_ms = round((time.perf_counter() - start_time) * 1000, 2)
        return MerkleSyncStats(
            total_files_scanned=len(current_tree),
            unchanged_files_skipped=len(unchanged),
            new_files_indexed=len(new),
            modified_files_reindexed=len(modified),
            deleted_files_removed=len(deleted),
            total_symbols_stored=total_symbols,
            total_edges_stored=total_edges,
            duration_ms=duration_ms,
            commit_sha=commit_sha,
            cache_hit=False,
        )

    def sync_postgres(
        self,
        repo_dir: Path,
        conn: Connection[tuple[object, ...]],
        repo: PostgresRLSRepository,
        principal: PrincipalContext,
        domain_id: str,
        repo_name: str,
        allowed_scopes: list[str] | None = None,
        ref: str = "HEAD",
        isolate_by_commit: bool = False,
        include_working_tree: bool | None = None,
    ) -> MerkleSyncStats:
        """Incrementally indexes git repository into live PostgreSQL 17 under Forced RLS."""
        start_time = time.perf_counter()
        use_wt = (
            (self.include_working_tree if include_working_tree is None else include_working_tree)
            and ref == "HEAD"
            and not isolate_by_commit
        )
        commit_sha, current_tree = self.get_git_tree(repo_dir, ref, include_working_tree=use_wt)
        effective_repo_name = f"{repo_name}@{commit_sha[:12]}" if isolate_by_commit else repo_name
        existing_hashes = repo.get_file_blob_hashes(conn, domain_id, effective_repo_name)
        existing_map = {path: blob_sha for path, (_, blob_sha) in existing_hashes.items()}

        unchanged, new, modified, deleted = self.diff_merkle_tree(current_tree, existing_map)

        if not new and not modified and not deleted:
            duration_ms = round((time.perf_counter() - start_time) * 1000, 2)
            return MerkleSyncStats(
                total_files_scanned=len(current_tree),
                unchanged_files_skipped=len(unchanged),
                new_files_indexed=0,
                modified_files_reindexed=0,
                deleted_files_removed=0,
                total_symbols_stored=0,
                total_edges_stored=0,
                duration_ms=duration_ms,
                commit_sha=commit_sha,
                cache_hit=True,
            )

        for d in deleted:
            if d in existing_hashes:
                file_id, _ = existing_hashes[d]
                repo.delete_code_file(conn, file_id)

        for m in modified:
            if m in existing_hashes:
                file_id, _ = existing_hashes[m]
                repo.delete_code_file(conn, file_id)

        attr_matcher, manifest_files = self._build_attr_matcher_and_manifests(
            repo_dir, current_tree, ref, prefer_working_tree=use_wt
        )
        if any(p.rsplit("/", 1)[-1] == ".gitattributes" for p in (new | modified | deleted)):
            for u_path in unchanged:
                cls_res = self._classify_path(attr_matcher, u_path)
                conn.execute(
                    """
                    UPDATE code_files
                    SET ranking_weight = %s, is_generated = %s, is_vendored = %s
                    WHERE domain_id = %s AND repo_name = %s AND file_path = %s;
                    """,
                    (
                        cls_res.ranking_weight,
                        cls_res.is_generated,
                        cls_res.is_vendored,
                        domain_id,
                        effective_repo_name,
                        u_path,
                    ),
                )

        scopes = allowed_scopes or principal.allowed_scopes
        to_index = sorted(new | modified)

        total_symbols = 0
        total_edges = 0

        parsed_files_data: list[
            tuple[CodeFileRecord, list[ParsedSymbol], list[ParsedEdge], dict[str, UUID]]
        ] = []
        global_symbol_map: dict[str, UUID] = {}
        short_name_map: dict[str, list[UUID]] = defaultdict(list)

        existing_sym_rows = conn.execute(
            "SELECT symbol_id, qualified_name FROM ast_symbols WHERE domain_id = %s;",
            (domain_id,),
        ).fetchall()
        for s_row in existing_sym_rows:
            s_id = UUID(str(s_row[0]))
            s_qual = str(s_row[1])
            global_symbol_map[s_qual] = s_id
            short_name_map[s_qual.split(".")[-1]].append(s_id)

        pre_parsed_pg: dict[str, tuple[str, str | None, list[ParsedSymbol], list[ParsedEdge]]] = {}
        batch_emb_items_pg: list[tuple[str, list[ParsedSymbol]]] = []
        for file_path in to_index:
            blob_sha = current_tree[file_path]
            raw_content = self._read_blob_or_disk(
                repo_dir, file_path, blob_sha, ref, prefer_working_tree=use_wt
            )
            if raw_content is None:
                continue
            lang = self._detect_language(file_path)
            if lang:
                symbols, edges = self.extractor.parse_source(raw_content, lang, file_path=file_path)
                batch_emb_items_pg.append((blob_sha, symbols))
            else:
                symbols, edges = [], []
            pre_parsed_pg[file_path] = (raw_content, lang, symbols, edges)

        self._batch_prepopulate_symbol_embeddings(
            batch_emb_items_pg,
            heartbeat_fn=lambda: conn.execute("SELECT 1;"),
        )

        for file_path in to_index:
            parsed_entry_pg = pre_parsed_pg.get(file_path)
            if parsed_entry_pg is None:
                continue
            blob_sha = current_tree[file_path]
            raw_content, lang, symbols, edges = parsed_entry_pg
            lines = raw_content.splitlines()
            file_id = uuid4()
            cls_res = self._classify_path(attr_matcher, file_path)

            file_rec = CodeFileRecord(
                file_id=file_id,
                domain_id=domain_id,
                repo_name=effective_repo_name,
                file_path=file_path,
                git_commit_sha=commit_sha,
                git_blob_sha=blob_sha,
                language=lang or "text",
                allowed_scopes=scopes,
                raw_content=raw_content,
                line_count=len(lines),
                tenant_id=principal.tenant_id,
                ranking_weight=cls_res.ranking_weight,
                is_generated=cls_res.is_generated,
                is_vendored=cls_res.is_vendored,
            )
            repo.insert_code_file(conn, file_rec)

            if not lang:
                continue

            file_symbol_map: dict[str, UUID] = {}
            symbol_embeddings = self._compute_symbol_embeddings(symbols, blob_sha=blob_sha)

            for parsed_sym, emb in zip(symbols, symbol_embeddings, strict=True):
                sym_id = uuid4()
                sym_rec = ASTSymbolRecord(
                    symbol_id=sym_id,
                    file_id=file_id,
                    domain_id=domain_id,
                    qualified_name=parsed_sym.qualified_name,
                    symbol_kind=parsed_sym.symbol_kind,
                    start_line=parsed_sym.start_line,
                    end_line=parsed_sym.end_line,
                    signature_skeleton=parsed_sym.signature_skeleton,
                    contextual_summary=parsed_sym.contextual_summary,
                    allowed_scopes=scopes,
                    embedding=emb,
                    repo_qualified_id=parsed_sym.repo_qualified_id,
                    bare_name=parsed_sym.bare_name or parsed_sym.name,
                    tenant_id=principal.tenant_id,
                )
                repo.insert_ast_symbol(conn, sym_rec)
                file_symbol_map[parsed_sym.qualified_name] = sym_id
                global_symbol_map[parsed_sym.qualified_name] = sym_id
                short_name_map[parsed_sym.name].append(sym_id)
                total_symbols += 1

            parsed_files_data.append((file_rec, symbols, edges, file_symbol_map))

        for file_rec, _symbols, edges, file_symbol_map in parsed_files_data:
            for edge in edges:
                src_id = file_symbol_map.get(edge.source_qualified_name)
                if not src_id:
                    src_id = global_symbol_map.get(edge.source_qualified_name)
                if not src_id:
                    src_short = edge.source_qualified_name.split(".")[-1]
                    src_matches = short_name_map.get(src_short, [])
                    if src_matches:
                        src_id = src_matches[0]
                if not src_id:
                    continue

                target_id = global_symbol_map.get(edge.target_qualified_name)
                if not target_id:
                    target_short = edge.target_qualified_name.split(".")[-1]
                    matches = short_name_map.get(target_short, [])
                    if len(matches) == 1:
                        target_id = matches[0]

                edge_rec = ASTEdgeRecord(
                    edge_id=uuid4(),
                    domain_id=domain_id,
                    source_symbol_id=src_id,
                    target_qualified_name=edge.target_qualified_name,
                    target_symbol_id=target_id,
                    edge_kind=edge.edge_kind,
                    allowed_scopes=file_rec.allowed_scopes,
                    tenant_id=principal.tenant_id,
                )
                repo.insert_ast_edge(conn, edge_rec)
                total_edges += 1

        if manifest_files and any(
            p in CODEOWNERS_FILENAMES or p.rsplit("/", 1)[-1] in CATALOG_INFO_FILENAMES
            for p in manifest_files
        ):
            extra_syms, extra_edges = self._sync_ownership_postgres(
                conn=conn,
                repo=repo,
                principal=principal,
                domain_id=domain_id,
                repo_name=effective_repo_name,
                current_tree=current_tree,
                manifest_files=manifest_files,
                allowed_scopes=scopes,
            )
            total_symbols += extra_syms
            total_edges += extra_edges

        duration_ms = round((time.perf_counter() - start_time) * 1000, 2)
        return MerkleSyncStats(
            total_files_scanned=len(current_tree),
            unchanged_files_skipped=len(unchanged),
            new_files_indexed=len(new),
            modified_files_reindexed=len(modified),
            deleted_files_removed=len(deleted),
            total_symbols_stored=total_symbols,
            total_edges_stored=total_edges,
            duration_ms=duration_ms,
            commit_sha=commit_sha,
            cache_hit=False,
        )


def sync_tracked_in_memory_repos(
    repo: Any, principal: PrincipalContext, domain_id: str
) -> list[MerkleSyncStats]:
    """Automatically re-syncs tracked InMemoryRLSRepository Git repos on HEAD/WT change."""
    if not isinstance(repo, InMemoryRLSRepository):
        return []
    matching_keys = [
        k for k in list(_TRACKED_IN_MEMORY_REPOS.keys()) if k[0] == id(repo) and k[1] == domain_id
    ]
    if not matching_keys:
        return []
    indexer = GitMerkleIndexer()
    results: list[MerkleSyncStats] = []
    for key in matching_keys:
        _repo_id, _dom_id, repo_name = key
        entry = _TRACKED_IN_MEMORY_REPOS.get(key)
        if entry is None:
            continue
        repo_ref, repo_dir, allowed_scopes, _last_sha = entry
        if repo_ref() is not repo:
            _TRACKED_IN_MEMORY_REPOS.pop(key, None)
            continue
        if not repo_dir.exists() or not (repo_dir / ".git").exists():
            continue
        try:
            st = indexer.sync_in_memory(
                repo_dir=repo_dir,
                repo=repo,
                principal=principal,
                domain_id=domain_id,
                repo_name=repo_name,
                allowed_scopes=allowed_scopes,
                ref="HEAD",
                isolate_by_commit=False,
            )
            results.append(st)
        except Exception as exc:
            logger.warning(
                "Incremental repo sync skipped %s (%s): %s",
                repo_dir,
                type(exc).__name__,
                exc,
            )
    return results
