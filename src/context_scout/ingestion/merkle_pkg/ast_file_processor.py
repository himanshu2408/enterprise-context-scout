"""AST embedding helpers, ownership graph syncing, and CoW branch/MR overlays."""

from __future__ import annotations

import logging
import os
import subprocess
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace as dc_replace
from pathlib import Path
from typing import Any, Literal
from uuid import NAMESPACE_URL, UUID, uuid4, uuid5

from psycopg import Connection

from context_scout.ast_engine.extractor import ASTExtractor
from context_scout.ast_engine.models import ParsedEdge, ParsedSymbol
from context_scout.db.repositories import (
    ASTEdgeRecord,
    ASTSymbolRecord,
    CodeFileRecord,
    InMemoryRLSRepository,
    OverlayFileDeltaRecord,
    PostgresRLSRepository,
    RefSnapshotRecord,
)
from context_scout.ingestion.merkle_pkg.blob_differ import (
    _SYMBOL_EMBEDDING_CACHE,
    _SYMBOL_EMBEDDING_CACHE_MAX_ENTRIES,
    LANG_MAP,
    MerkleBlobDiff,
    _lru_get,
    _lru_set,
    _resolve_commit_sha,
    _resolve_git_executable,
)
from context_scout.ingestion.ownership_graph import (
    CATALOG_INFO_FILENAMES,
    CODEOWNERS_FILENAMES,
    FileWeightClassification,
    GitAttributesMatcher,
    OwnershipGraphExtractor,
    has_ownership_or_attr_files,
    normalize_rel_path,
)
from context_scout.schemas.contracts import PrincipalContext

logger = logging.getLogger(__name__)


class _MerkleASTOwnershipOverlayMixin:
    """Blob reading, symbol embedding, ownership graph extraction, and branch overlay sync."""

    extractor: ASTExtractor
    embedder: Any | None

    def get_git_tree(
        self,
        repo_dir: Path,
        ref: str = "HEAD",
        include_working_tree: bool | None = None,
    ) -> tuple[str, dict[str, str]]:
        raise NotImplementedError

    def diff_commit_blobs(
        self,
        repo_dir: Path,
        before_sha: str,
        after_sha: str,
        *,
        detect_renames: bool = False,
        use_cache: bool = True,
    ) -> MerkleBlobDiff:
        raise NotImplementedError

    def _compute_symbol_embeddings(
        self,
        symbols: list[ParsedSymbol],
        blob_sha: str = "",
        *,
        git_blob_sha: str = "",
    ) -> list[list[float]]:
        blob_sha = blob_sha or git_blob_sha
        if not symbols:
            return []
        active_embedder = self.embedder
        if active_embedder is None:
            from context_scout.retrieval.embedder import get_embedding_provider

            active_embedder = get_embedding_provider()
        results: list[list[float] | None] = [None] * len(symbols)
        missing_indices: list[int] = []
        missing_texts: list[str] = []
        for idx, s in enumerate(symbols):
            cache_key = (blob_sha, s.qualified_name)
            cached_vec = _lru_get(_SYMBOL_EMBEDDING_CACHE, cache_key) if blob_sha else None
            if cached_vec is not None:
                results[idx] = cached_vec
            else:
                missing_indices.append(idx)
                missing_texts.append(
                    f"{s.qualified_name} {s.signature_skeleton} {s.contextual_summary}".strip()
                )
        if missing_texts:
            batch_vecs = active_embedder.embed_batch(missing_texts, is_query=False)
            if len(batch_vecs) != len(missing_indices):
                raise RuntimeError(
                    f"Embedder returned {len(batch_vecs)} vectors "
                    f"for {len(missing_indices)} symbols."
                )
            for m_idx, vec in zip(missing_indices, batch_vecs, strict=True):
                flt_vec = [float(x) for x in vec]
                results[m_idx] = flt_vec
                if blob_sha:
                    _lru_set(
                        _SYMBOL_EMBEDDING_CACHE,
                        (blob_sha, symbols[m_idx].qualified_name),
                        flt_vec,
                        _SYMBOL_EMBEDDING_CACHE_MAX_ENTRIES,
                    )
        return [r for r in results if r is not None]

    def _batch_prepopulate_symbol_embeddings(
        self,
        items: Sequence[tuple[str, list[ParsedSymbol]]],
        *,
        heartbeat_fn: Callable[[], object] | None = None,
        chunk_size: int = 128,
    ) -> None:
        """Pre-populates `_SYMBOL_EMBEDDING_CACHE` for uncached (blob_sha, symbol) pairs."""
        pending_keys: list[tuple[str, str]] = []
        pending_texts: list[str] = []
        seen: set[tuple[str, str]] = set()
        for blob_sha, symbols in items:
            if not blob_sha or not symbols:
                continue
            for sym in symbols:
                cache_key = (blob_sha, sym.qualified_name)
                if cache_key in _SYMBOL_EMBEDDING_CACHE or cache_key in seen:
                    continue
                seen.add(cache_key)
                pending_keys.append(cache_key)
                raw_text = (
                    f"{sym.qualified_name} {sym.signature_skeleton} {sym.contextual_summary}"
                ).strip()
                pending_texts.append(raw_text)
        if not pending_texts:
            return
        active_embedder = self.embedder
        if active_embedder is None:
            from context_scout.retrieval.embedder import get_embedding_provider

            active_embedder = get_embedding_provider()
        step = max(1, chunk_size)
        for offset in range(0, len(pending_texts), step):
            if heartbeat_fn is not None:
                heartbeat_fn()
            slice_keys = pending_keys[offset : offset + step]
            slice_texts = pending_texts[offset : offset + step]
            batch_vecs = active_embedder.embed_batch(slice_texts, is_query=False)
            if len(batch_vecs) != len(slice_keys):
                raise RuntimeError(
                    f"Embedder returned {len(batch_vecs)} vectors for {len(slice_keys)} symbols."
                )
            for cache_key, vec in zip(slice_keys, batch_vecs, strict=True):
                _lru_set(
                    _SYMBOL_EMBEDDING_CACHE,
                    cache_key,
                    [float(x) for x in vec],
                    _SYMBOL_EMBEDDING_CACHE_MAX_ENTRIES,
                )

    def _detect_language(self, file_path: str) -> str | None:
        for ext, lang in LANG_MAP.items():
            if file_path.endswith(ext):
                return lang
        return None

    @staticmethod
    def _read_blob_or_disk(
        repo_dir: Path,
        file_path: str,
        blob_sha: str,
        ref: str = "HEAD",
        prefer_working_tree: bool = False,
    ) -> str | None:
        """Read immutable Git blob content via git cat-file or live working-tree file."""
        _ = ref
        disk_file = repo_dir / file_path
        if prefer_working_tree and disk_file.is_file():
            try:
                return disk_file.read_text(encoding="utf-8", errors="replace").replace("\x00", "")
            except Exception as exc:
                logger.debug(
                    "Working-tree read failed for %s (%s): %s; falling back to git cat-file",
                    file_path,
                    type(exc).__name__,
                    exc,
                )
        if blob_sha:
            proc = subprocess.run(
                [
                    _resolve_git_executable(),
                    "--no-optional-locks",
                    "-C",
                    str(repo_dir),
                    "cat-file",
                    "-p",
                    blob_sha,
                ],
                capture_output=True,
                check=False,
                close_fds=(os.name != "posix"),
            )
            if proc.returncode == 0:
                return proc.stdout.decode("utf-8", errors="replace").replace("\x00", "")
        if not disk_file.exists():
            return None
        return disk_file.read_text(encoding="utf-8", errors="replace").replace("\x00", "")

    @staticmethod
    def _is_attr_or_ownership_path(file_path: str) -> bool:
        norm = normalize_rel_path(file_path)
        base = norm.rsplit("/", 1)[-1]
        return (
            base == ".gitattributes"
            or norm in CODEOWNERS_FILENAMES
            or base in CATALOG_INFO_FILENAMES
        )

    def _build_attr_matcher_and_manifests(
        self,
        repo_dir: Path,
        tree: Mapping[str, str],
        ref: str,
        *,
        prefer_working_tree: bool,
    ) -> tuple[GitAttributesMatcher | None, dict[str, str]]:
        """Loads .gitattributes, CODEOWNERS, and catalog-info.y*ml only if present in tree."""
        if not has_ownership_or_attr_files(tree):
            return None, {}
        attr_files: dict[str, str] = {}
        manifest_files: dict[str, str] = {}
        for rel_path, blob_sha in tree.items():
            if not self._is_attr_or_ownership_path(rel_path):
                continue
            content = self._read_blob_or_disk(
                repo_dir, rel_path, blob_sha, ref, prefer_working_tree=prefer_working_tree
            )
            if content is None:
                continue
            manifest_files[rel_path] = content
            norm = normalize_rel_path(rel_path)
            if norm == ".gitattributes" or norm.endswith("/.gitattributes"):
                attr_files[norm] = content
        matcher = GitAttributesMatcher.from_repo_files(attr_files) if attr_files else None
        return matcher, manifest_files

    @staticmethod
    def _classify_path(
        matcher: GitAttributesMatcher | None, file_path: str
    ) -> FileWeightClassification:
        if matcher is None:
            return FileWeightClassification(
                file_path=file_path, ranking_weight=1.0, is_generated=False, is_vendored=False
            )
        return matcher.classify_file(file_path)

    def _serialize_delta_symbols_edges(
        self,
        *,
        domain_id: str,
        repo_name: str,
        file_path: str,
        symbols: Sequence[ParsedSymbol],
        edges: Sequence[ParsedEdge],
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        sym_dicts: list[dict[str, Any]] = []
        for s in symbols:
            det_id = uuid5(
                NAMESPACE_URL,
                f"overlay:{domain_id}:{repo_name}:{file_path}:{s.qualified_name}:{s.start_line}",
            )
            sym_dicts.append(
                {
                    "symbol_id": str(det_id),
                    "qualified_name": s.qualified_name,
                    "symbol_kind": s.symbol_kind,
                    "start_line": s.start_line,
                    "end_line": s.end_line,
                    "signature_skeleton": s.signature_skeleton,
                    "contextual_summary": s.contextual_summary,
                    "repo_qualified_id": s.repo_qualified_id or f"{repo_name}::{s.qualified_name}",
                    "bare_name": s.bare_name or s.name,
                }
            )
        edge_dicts: list[dict[str, Any]] = [
            {
                "source_qualified_name": e.source_qualified_name,
                "target_qualified_name": e.target_qualified_name,
                "edge_kind": e.edge_kind,
                "target_repo_qualified_id": e.target_repo_qualified_id,
                "is_cross_repo": e.is_cross_repo,
            }
            for e in edges
        ]
        return sym_dicts, edge_dicts

    def _build_ownership_records(
        self,
        *,
        domain_id: str,
        repo_name: str,
        tenant_id: UUID,
        allowed_scopes: list[str],
        current_tree: Mapping[str, str],
        manifest_files: Mapping[str, str],
        code_files_by_path: Mapping[str, CodeFileRecord],
        code_symbols: Sequence[ASTSymbolRecord],
    ) -> tuple[list[ASTSymbolRecord], list[ASTEdgeRecord]]:
        file_id_to_path = {cf.file_id: cf.file_path for cf in code_files_by_path.values()}
        code_symbols_by_path: dict[str, list[str]] = defaultdict(list)
        symbol_ids_by_qn: dict[str, UUID] = {}
        for sym in code_symbols:
            symbol_ids_by_qn[sym.qualified_name] = sym.symbol_id
            if sym.symbol_kind in {"team", "system", "component", "api"}:
                continue
            f_path = file_id_to_path.get(sym.file_id)
            if f_path is not None:
                code_symbols_by_path[f_path].append(sym.qualified_name)

        extract_input: dict[str, str] = {p: manifest_files.get(p, "") for p in current_tree}
        graph = OwnershipGraphExtractor().extract(
            repo_name=repo_name,
            files=extract_input,
            code_symbols_by_path=code_symbols_by_path,
        )
        if not graph.symbols and not graph.edges:
            return [], []

        host_file: CodeFileRecord | None = None
        for p in sorted(manifest_files):
            base = p.rsplit("/", 1)[-1]
            if base in CATALOG_INFO_FILENAMES and p in code_files_by_path:
                host_file = code_files_by_path[p]
                break
        if host_file is None:
            for p in CODEOWNERS_FILENAMES:
                if p in code_files_by_path:
                    host_file = code_files_by_path[p]
                    break
        if host_file is None and code_files_by_path:
            host_file = next(iter(code_files_by_path.values()))
        if host_file is None:
            return [], []

        new_symbols: list[ASTSymbolRecord] = []
        pending_parsed: list[ParsedSymbol] = []
        for p_sym in graph.symbols:
            if p_sym.qualified_name in symbol_ids_by_qn:
                continue
            pending_parsed.append(p_sym)

        if pending_parsed:
            embs = self._compute_symbol_embeddings(pending_parsed, blob_sha=host_file.git_blob_sha)
            for p_sym, emb in zip(pending_parsed, embs, strict=True):
                sid = uuid4()
                symbol_ids_by_qn[p_sym.qualified_name] = sid
                new_symbols.append(
                    ASTSymbolRecord(
                        symbol_id=sid,
                        file_id=host_file.file_id,
                        domain_id=domain_id,
                        qualified_name=p_sym.qualified_name,
                        symbol_kind=p_sym.symbol_kind,
                        start_line=p_sym.start_line,
                        end_line=p_sym.end_line,
                        signature_skeleton=p_sym.signature_skeleton,
                        contextual_summary=p_sym.contextual_summary,
                        allowed_scopes=list(allowed_scopes),
                        embedding=emb,
                        repo_qualified_id=p_sym.repo_qualified_id,
                        bare_name=p_sym.bare_name or p_sym.name,
                        tenant_id=tenant_id,
                    )
                )

        new_edges: list[ASTEdgeRecord] = []
        for p_edge in graph.edges:
            src_id = symbol_ids_by_qn.get(p_edge.source_qualified_name)
            tgt_id = symbol_ids_by_qn.get(p_edge.target_qualified_name)
            if src_id is None:
                continue
            new_edges.append(
                ASTEdgeRecord(
                    edge_id=uuid4(),
                    domain_id=domain_id,
                    source_symbol_id=src_id,
                    target_qualified_name=p_edge.target_qualified_name,
                    target_symbol_id=tgt_id,
                    edge_kind=p_edge.edge_kind,
                    allowed_scopes=list(allowed_scopes),
                    target_repo_qualified_id=p_edge.target_repo_qualified_id,
                    is_cross_repo=False,
                    tenant_id=tenant_id,
                )
            )
        return new_symbols, new_edges

    def _sync_ownership_in_memory(
        self,
        *,
        repo: InMemoryRLSRepository,
        principal: PrincipalContext,
        domain_id: str,
        repo_name: str,
        current_tree: Mapping[str, str],
        manifest_files: Mapping[str, str],
        allowed_scopes: list[str],
    ) -> tuple[int, int]:
        code_files_by_path = {
            cf.file_path: cf
            for cf in repo.list_visible_code_files(principal, domain_id)
            if cf.repo_name == repo_name
        }
        repo_file_ids = {cf.file_id for cf in code_files_by_path.values()}
        ownership_sym_ids = {
            s.symbol_id
            for s in repo.list_visible_ast_symbols(principal, domain_id)
            if s.file_id in repo_file_ids
            and s.symbol_kind in {"team", "system", "component", "api"}
        }
        for e_id, e in list(repo._edges.items()):
            src_sym = repo._symbols.get(e.source_symbol_id)
            if (
                e.tenant_id == principal.tenant_id
                and e.domain_id == domain_id
                and e.edge_kind in {"OWNED_BY_TEAM", "PART_OF_SYSTEM"}
                and (
                    e.source_symbol_id in ownership_sym_ids
                    or e.target_symbol_id in ownership_sym_ids
                    or (src_sym is not None and src_sym.file_id in repo_file_ids)
                )
            ):
                repo._edges.pop(e_id, None)
        for sid in ownership_sym_ids:
            repo._symbols.pop(sid, None)

        repo_syms = [
            s
            for s in repo.list_visible_ast_symbols(principal, domain_id)
            if s.file_id in repo_file_ids
        ]
        new_syms, new_edges = self._build_ownership_records(
            domain_id=domain_id,
            repo_name=repo_name,
            tenant_id=principal.tenant_id,
            allowed_scopes=allowed_scopes,
            current_tree=current_tree,
            manifest_files=manifest_files,
            code_files_by_path=code_files_by_path,
            code_symbols=repo_syms,
        )
        for sym in new_syms:
            repo.insert_ast_symbol(principal, sym)
        for edge in new_edges:
            repo.insert_ast_edge(principal, edge)
        return len(new_syms), len(new_edges)

    def _sync_ownership_postgres(
        self,
        *,
        conn: Connection[tuple[object, ...]],
        repo: PostgresRLSRepository,
        principal: PrincipalContext,
        domain_id: str,
        repo_name: str,
        current_tree: Mapping[str, str],
        manifest_files: Mapping[str, str],
        allowed_scopes: list[str],
    ) -> tuple[int, int]:
        code_files_by_path = {
            cf.file_path: cf
            for cf in repo.get_code_files_by_paths(conn, domain_id, list(current_tree.keys()))
            if cf.repo_name == repo_name
        }
        repo_file_ids = [cf.file_id for cf in code_files_by_path.values()]
        if not repo_file_ids:
            return 0, 0

        conn.execute(
            """
            DELETE FROM ast_edges
            WHERE domain_id = %s
              AND edge_kind IN ('OWNED_BY_TEAM', 'PART_OF_SYSTEM')
              AND source_symbol_id IN (
                  SELECT symbol_id FROM ast_symbols
                  WHERE domain_id = %s AND file_id = ANY(%s::uuid[])
              );
            """,
            (domain_id, domain_id, repo_file_ids),
        )
        conn.execute(
            """
            DELETE FROM ast_symbols
            WHERE domain_id = %s
              AND file_id = ANY(%s::uuid[])
              AND symbol_kind IN ('team', 'system', 'component', 'api');
            """,
            (domain_id, repo_file_ids),
        )

        sym_rows = conn.execute(
            """
            SELECT symbol_id, file_id, domain_id, qualified_name, symbol_kind,
                   start_line, end_line, signature_skeleton, contextual_summary,
                   allowed_scopes, repo_qualified_id, bare_name, tenant_id
            FROM ast_symbols
            WHERE domain_id = %s AND file_id = ANY(%s::uuid[]);
            """,
            (domain_id, repo_file_ids),
        ).fetchall()
        repo_syms = [
            ASTSymbolRecord(
                symbol_id=UUID(str(r[0])),
                file_id=UUID(str(r[1])),
                domain_id=str(r[2]),
                qualified_name=str(r[3]),
                symbol_kind=str(r[4]),
                start_line=int(str(r[5])),
                end_line=int(str(r[6])),
                signature_skeleton=str(r[7]),
                contextual_summary=str(r[8]),
                allowed_scopes=[str(s) for s in r[9]] if isinstance(r[9], list) else [],
                embedding=[],
                repo_qualified_id=str(r[10]) if r[10] is not None else None,
                bare_name=str(r[11]) if r[11] is not None else None,
                tenant_id=UUID(str(r[12])),
            )
            for r in sym_rows
        ]
        new_syms, new_edges = self._build_ownership_records(
            domain_id=domain_id,
            repo_name=repo_name,
            tenant_id=principal.tenant_id,
            allowed_scopes=allowed_scopes,
            current_tree=current_tree,
            manifest_files=manifest_files,
            code_files_by_path=code_files_by_path,
            code_symbols=repo_syms,
        )
        for sym in new_syms:
            repo.insert_ast_symbol(conn, sym)
        for edge in new_edges:
            repo.insert_ast_edge(conn, edge)
        return len(new_syms), len(new_edges)

    def _build_overlay_snapshot_and_deltas(
        self,
        repo_dir: Path,
        *,
        principal: PrincipalContext,
        domain_id: str,
        repo_name: str,
        ref_name: str,
        base_ref: str,
        head_ref: str,
        ref_kind: Literal["base_branch", "feature_branch", "merge_request", "pull_request"],
        mr_iid: str | None,
        base_snapshot_id: UUID | None,
        state: Literal["active", "open", "merged", "closed"],
        scopes: list[str],
        metadata_json: dict[str, Any] | None,
    ) -> tuple[RefSnapshotRecord, list[OverlayFileDeltaRecord]]:
        base_sha = _resolve_commit_sha(repo_dir, base_ref)
        head_sha = _resolve_commit_sha(repo_dir, head_ref)
        diff = self.diff_commit_blobs(repo_dir, base_sha, head_sha, detect_renames=True)

        _, head_tree = self.get_git_tree(repo_dir, head_sha, include_working_tree=False)
        attr_matcher, _ = self._build_attr_matcher_and_manifests(
            repo_dir, head_tree, head_sha, prefer_working_tree=False
        )

        snapshot = RefSnapshotRecord(
            snapshot_id=uuid5(
                NAMESPACE_URL, f"snapshot:{principal.tenant_id}:{domain_id}:{repo_name}:{ref_name}"
            ),
            domain_id=domain_id,
            repo_name=repo_name,
            ref_name=ref_name,
            ref_kind=ref_kind,
            mr_iid=mr_iid,
            base_snapshot_id=base_snapshot_id,
            base_commit_sha=base_sha,
            head_commit_sha=head_sha,
            state=state,
            allowed_scopes=scopes,
            metadata_json=metadata_json or {},
            tenant_id=principal.tenant_id,
        )

        deltas: list[OverlayFileDeltaRecord] = []
        for path, old_blob in sorted(diff.deleted.items()):
            lang = self._detect_language(path) or "text"
            deltas.append(
                OverlayFileDeltaRecord(
                    delta_id=uuid4(),
                    snapshot_id=snapshot.snapshot_id,
                    domain_id=domain_id,
                    repo_name=repo_name,
                    file_path=path,
                    change_type="deleted",
                    base_blob_sha=old_blob,
                    overlay_blob_sha=None,
                    language=lang,
                    raw_content=None,
                    line_count=0,
                    allowed_scopes=scopes,
                    tenant_id=principal.tenant_id,
                )
            )

        upserted_specs: list[
            tuple[str, str | None, Literal["added", "modified", "renamed"], str | None, str]
        ] = []
        for path, blob_sha in sorted(diff.added.items()):
            upserted_specs.append((path, None, "added", None, blob_sha))
        for path, (old_blob, new_blob) in sorted(diff.modified.items()):
            upserted_specs.append((path, None, "modified", old_blob, new_blob))
        for old_path, new_path, old_blob, new_blob in sorted(diff.renamed):
            upserted_specs.append((new_path, old_path, "renamed", old_blob, new_blob))

        for new_path, prev_path, change_type, base_blob, overlay_blob in upserted_specs:
            raw_content = self._read_blob_or_disk(
                repo_dir, new_path, overlay_blob, head_sha, prefer_working_tree=False
            )
            if raw_content is None:
                continue
            detected_lang = self._detect_language(new_path)
            cls_res = self._classify_path(attr_matcher, new_path)
            sym_dicts: list[dict[str, Any]] = []
            edge_dicts: list[dict[str, Any]] = []
            if detected_lang:
                parsed_syms, parsed_edges = self.extractor.parse_source(
                    raw_content, detected_lang, file_path=new_path, repo_name=repo_name
                )
                sym_dicts, edge_dicts = self._serialize_delta_symbols_edges(
                    domain_id=domain_id,
                    repo_name=repo_name,
                    file_path=new_path,
                    symbols=parsed_syms,
                    edges=parsed_edges,
                )

            deltas.append(
                OverlayFileDeltaRecord(
                    delta_id=uuid4(),
                    snapshot_id=snapshot.snapshot_id,
                    domain_id=domain_id,
                    repo_name=repo_name,
                    file_path=new_path,
                    previous_file_path=prev_path,
                    change_type=change_type,
                    base_blob_sha=base_blob,
                    overlay_blob_sha=overlay_blob,
                    language=detected_lang or "text",
                    raw_content=raw_content,
                    line_count=len(raw_content.splitlines()),
                    ranking_weight=cls_res.ranking_weight,
                    is_generated=cls_res.is_generated,
                    is_vendored=cls_res.is_vendored,
                    symbols_json=sym_dicts,
                    edges_json=edge_dicts,
                    allowed_scopes=scopes,
                    tenant_id=principal.tenant_id,
                )
            )
        return snapshot, deltas

    def sync_overlay_postgres(
        self,
        repo_dir: Path,
        conn: Connection[tuple[object, ...]],
        repo: PostgresRLSRepository,
        principal: PrincipalContext,
        domain_id: str,
        repo_name: str,
        *,
        ref_name: str,
        base_ref: str = "HEAD",
        head_ref: str,
        ref_kind: Literal["base_branch", "feature_branch", "merge_request", "pull_request"] = (
            "merge_request"
        ),
        mr_iid: str | None = None,
        base_snapshot_id: UUID | None = None,
        state: Literal["active", "open", "merged", "closed"] = "open",
        allowed_scopes: list[str] | None = None,
        metadata_json: dict[str, Any] | None = None,
    ) -> tuple[RefSnapshotRecord, list[OverlayFileDeltaRecord]]:
        """Computes branch/MR diff and stores CoW overlay_file_deltas in PG17 under RLS."""
        scopes = list(allowed_scopes or principal.allowed_scopes)
        snapshot, deltas = self._build_overlay_snapshot_and_deltas(
            repo_dir,
            principal=principal,
            domain_id=domain_id,
            repo_name=repo_name,
            ref_name=ref_name,
            base_ref=base_ref,
            head_ref=head_ref,
            ref_kind=ref_kind,
            mr_iid=mr_iid,
            base_snapshot_id=base_snapshot_id,
            state=state,
            scopes=scopes,
            metadata_json=metadata_json,
        )
        stored_snap = repo.upsert_ref_snapshot(conn, snapshot)
        active_paths = [d.file_path for d in deltas]
        conn.execute(
            """
            DELETE FROM overlay_file_deltas
            WHERE domain_id = %s AND snapshot_id = %s
              AND NOT (file_path = ANY(%s::text[]));
            """,
            (domain_id, stored_snap.snapshot_id, active_paths),
        )
        stored_deltas = [
            repo.upsert_overlay_file_delta(conn, dc_replace(d, snapshot_id=stored_snap.snapshot_id))
            for d in deltas
        ]
        return stored_snap, stored_deltas

    def sync_overlay_in_memory(
        self,
        repo_dir: Path,
        repo: InMemoryRLSRepository,
        principal: PrincipalContext,
        domain_id: str,
        repo_name: str,
        *,
        ref_name: str,
        base_ref: str = "HEAD",
        head_ref: str,
        ref_kind: Literal["base_branch", "feature_branch", "merge_request", "pull_request"] = (
            "merge_request"
        ),
        mr_iid: str | None = None,
        base_snapshot_id: UUID | None = None,
        state: Literal["active", "open", "merged", "closed"] = "open",
        allowed_scopes: list[str] | None = None,
        metadata_json: dict[str, Any] | None = None,
    ) -> tuple[RefSnapshotRecord, list[OverlayFileDeltaRecord]]:
        """Computes branch/MR diff and stores CoW overlay_file_deltas in InMemoryRLSRepository."""
        scopes = list(allowed_scopes or principal.allowed_scopes)
        snapshot, deltas = self._build_overlay_snapshot_and_deltas(
            repo_dir,
            principal=principal,
            domain_id=domain_id,
            repo_name=repo_name,
            ref_name=ref_name,
            base_ref=base_ref,
            head_ref=head_ref,
            ref_kind=ref_kind,
            mr_iid=mr_iid,
            base_snapshot_id=base_snapshot_id,
            state=state,
            scopes=scopes,
            metadata_json=metadata_json,
        )
        stored_snap = repo.upsert_ref_snapshot(principal, snapshot)
        active_paths = {d.file_path for d in deltas}
        for key in list(repo._overlay_deltas.keys()):
            if (
                key[0] == principal.tenant_id
                and key[1] == stored_snap.snapshot_id
                and key[2] not in active_paths
            ):
                repo._overlay_deltas.pop(key, None)
        stored_deltas = [
            repo.upsert_overlay_file_delta(
                principal, dc_replace(d, snapshot_id=stored_snap.snapshot_id)
            )
            for d in deltas
        ]
        return stored_snap, stored_deltas
