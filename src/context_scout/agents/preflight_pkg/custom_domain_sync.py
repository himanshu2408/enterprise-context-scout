"""Merkle-hashed incremental PG17 corpus synchronization for custom domains."""

from __future__ import annotations

import hashlib
import json
import logging
import os
from pathlib import Path
from typing import Any
from uuid import NAMESPACE_URL, UUID, uuid5

from context_scout.agents.preflight_pkg.bound_graph_repo import BoundGraphRepository
from context_scout.agents.preflight_pkg.constants_and_state import (
    _EFFECTIVE_EXTRA_EXTENSIONS,
    _FILE_STAT_BLOB_CACHE,
    _SAFE_DOMAIN_SLUG_RE,
    _SYNC_SKIP_DIRS,
    CUSTOM_DOC_EXTENSIONS,
    _build_sync_principal,
    _normalize_pg_symbol_kind,
    _pf_override,
    _resolve_custom_corpus_index_path,
    _should_skip_sync_parts,
    _tenant_uuid_prefix,
    _trusted_manifest_prefixes,
    build_custom_doc_chunk_records,
    derive_custom_repo_name,
    embed_custom_domain_texts,
    extract_document_text,
    is_multi_repo_source_dir,
    read_custom_sync_manifest,
)
from context_scout.agents.preflight_pkg.custom_domain_pg import (
    persist_custom_domain_to_pg,
    write_custom_sync_manifest,
)
from context_scout.config import ScoutSettings
from context_scout.db.repositories import (
    ASTEdgeRecord,
    ASTSymbolRecord,
    CodeFileRecord,
    PostgresRLSRepository,
)
from context_scout.db.session import get_ingestion_pool, get_query_pool
from context_scout.schemas.contracts import DEFAULT_TENANT_ID

logger = logging.getLogger(__name__)


def sync_custom_domain_corpus_if_needed(
    domain_id: str,
    index_path: Path | None = None,
    force: bool = False,
    *,
    tenant_id: UUID = DEFAULT_TENANT_ID,
    require_manifest: bool = False,
) -> dict[str, Any] | None:
    """Incrementally syncs custom domain working-tree files into PostgreSQL 17."""
    _ = force
    from context_scout.ast_engine.contract_linker import CrossBoundaryContractLinker
    from context_scout.ast_engine.extractor import ASTExtractor
    from context_scout.ingestion.git_merkle_indexer import (
        CODE_EXTENSIONS,
        LANG_MAP,
    )

    if not _SAFE_DOMAIN_SLUG_RE.fullmatch(domain_id) or ".." in domain_id:
        return None
    settings = ScoutSettings()
    allowed_prefixes = _trusted_manifest_prefixes()
    raw_cand = index_path or _resolve_custom_corpus_index_path(domain_id)
    real_cand: str | None = None
    if raw_cand is not None:
        resolved_raw = os.path.realpath(str(raw_cand))
        if not resolved_raw.startswith(allowed_prefixes):
            return None
        real_cand = resolved_raw

    cand: Path | None = Path(real_cand) if real_cand is not None else None
    sync_principal = _build_sync_principal(domain_id, tenant_id=tenant_id)
    manifest_data = (
        _pf_override("read_custom_sync_manifest", read_custom_sync_manifest)(
            domain_id, principal=sync_principal
        )
        or {}
    )
    if require_manifest and not manifest_data:
        return None

    yaml_cfg: dict[str, Any] = {}
    has_domain_yaml = False
    yaml_dir = (
        os.path.dirname(real_cand)
        if real_cand is not None
        else str(settings.domains_dir / domain_id)
    )
    real_manifest_yaml = os.path.realpath(os.path.join(yaml_dir, "domain.yaml"))
    if not real_manifest_yaml.startswith(allowed_prefixes) or not os.path.exists(
        real_manifest_yaml
    ):
        fallback_yaml = os.path.realpath(str(settings.domains_dir / domain_id / "domain.yaml"))
        if fallback_yaml.startswith(allowed_prefixes) and os.path.exists(fallback_yaml):
            real_manifest_yaml = fallback_yaml
    if real_manifest_yaml.startswith(allowed_prefixes) and os.path.exists(real_manifest_yaml):
        has_domain_yaml = True
        try:
            import yaml

            with open(real_manifest_yaml, encoding="utf-8") as mf:
                yaml_cfg = yaml.safe_load(mf) or {}
        except Exception as exc:
            logger.warning(
                "Failed loading domain.yaml for '%s' (%s): %s",
                domain_id,
                type(exc).__name__,
                exc,
            )

    pg_pack_cfg: dict[str, Any] = {}
    if not has_domain_yaml:
        try:
            query_mgr = _pf_override("get_query_pool", get_query_pool)(settings)
            with query_mgr.scoped_transaction(
                sync_principal, enable_hnsw_iterative_scan=False
            ) as qconn:
                pg_pack = PostgresRLSRepository().get_domain_pack(qconn, domain_id)
                if pg_pack is not None:
                    pg_pack_cfg = pg_pack.model_dump(mode="json")
                else:
                    raw_row = qconn.execute(
                        "SELECT config_json FROM domain_packs WHERE domain_id = %s",
                        (domain_id,),
                    ).fetchone()
                    if raw_row is not None:
                        raw_cfg = raw_row[0]
                        if isinstance(raw_cfg, dict):
                            pg_pack_cfg = dict(raw_cfg)
                        elif isinstance(raw_cfg, str):
                            loaded_cfg = json.loads(raw_cfg)
                            if isinstance(loaded_cfg, dict):
                                pg_pack_cfg = loaded_cfg
        except Exception as exc:
            logger.debug(
                "PG17 domain_packs fallback skipped for '%s' (%s): %s",
                domain_id,
                type(exc).__name__,
                exc,
            )

    if not manifest_data and not has_domain_yaml and not pg_pack_cfg:
        return None

    effective_cfg = yaml_cfg or pg_pack_cfg
    source_dir_str = str(
        manifest_data.get("source_dir") or effective_cfg.get("source_dir") or ""
    ).strip()
    kind = str(manifest_data.get("kind", "")).strip()
    if not kind and effective_cfg:
        raw_kind = str(effective_cfg.get("kind", "")).strip()
        if raw_kind:
            kind = raw_kind
        elif "output_contract" in effective_cfg:
            kind = (
                "code"
                if effective_cfg.get("output_contract") == "ImplementationContextPack"
                else "knowledge"
            )
    if not kind:
        kind = "code"
    yaml_cfg = effective_cfg

    mgr = _pf_override("get_ingestion_pool", get_ingestion_pool)(settings)

    with mgr.scoped_transaction(sync_principal) as conn:
        cf_meta_rows = conn.execute(
            "SELECT file_id, repo_name, file_path, git_blob_sha"
            " FROM code_files WHERE domain_id = %s",
            (domain_id,),
        ).fetchall()
        sym_row = conn.execute(
            "SELECT COUNT(*) FROM ast_symbols WHERE domain_id = %s", (domain_id,)
        ).fetchone()
        sym_cnt = int(str(sym_row[0])) if sym_row is not None else 0
        edge_row = conn.execute(
            "SELECT COUNT(*) FROM ast_edges WHERE domain_id = %s", (domain_id,)
        ).fetchone()
        edge_cnt = int(str(edge_row[0])) if edge_row is not None else 0
        doc_rows = conn.execute(
            "SELECT chunk_id::text, "
            "coalesce(metadata_json->>'rel_path', metadata_json->>'filename', ''), "
            "coalesce(metadata_json->>'blob_sha', ''), "
            "CASE WHEN coalesce(metadata_json->>'blob_sha', '') = '' "
            "THEN verbatim_content ELSE '' END "
            "FROM doc_chunks WHERE domain_id = %s",
            (domain_id,),
        ).fetchall()

    repo_root = Path(__file__).resolve().parents[4]
    resolved_source_dir = Path(source_dir_str) if source_dir_str else Path("")
    if (
        source_dir_str
        and not resolved_source_dir.is_absolute()
        and not resolved_source_dir.is_dir()
    ):
        repo_relative = repo_root / resolved_source_dir
        if repo_relative.is_dir():
            resolved_source_dir = repo_relative

    if not source_dir_str or not resolved_source_dir.is_dir():
        return {
            "synced": False,
            "added": 0,
            "modified": 0,
            "deleted": 0,
            "unchanged": len(cf_meta_rows) or len(doc_rows),
            "files_indexed": len(cf_meta_rows) or len(doc_rows),
            "symbols_indexed": sym_cnt,
            "edges_indexed": edge_cnt,
        }

    source_dir = resolved_source_dir
    if kind != "code":
        raw_empty_shas = manifest_data.get("empty_doc_shas")
        empty_doc_shas: dict[str, str] = (
            {str(k): str(v) for k, v in raw_empty_shas.items()}
            if isinstance(raw_empty_shas, dict)
            else {}
        )
        raw_repo_shas = manifest_data.get("repo_commit_shas")
        existing_repo_shas: dict[str, str] = (
            {str(k): str(v) for k, v in raw_repo_shas.items()}
            if isinstance(raw_repo_shas, dict)
            else {}
        )
        existing_doc_by_rel: dict[str, list[tuple[str, str, str]]] = {}
        for dr in doc_rows:
            rel_k = str(dr[1])
            if rel_k:
                existing_doc_by_rel.setdefault(rel_k, []).append(
                    (str(dr[0]), str(dr[2]), str(dr[3]))
                )

        live_docs: dict[str, Path] = {}
        doc_added: list[str] = []
        doc_modified: list[str] = []
        doc_unchanged = 0
        src_str = str(source_dir)
        for walk_root, dir_names, file_names in os.walk(src_str):
            rel_root = os.path.relpath(walk_root, src_str)
            parent_is_src = os.path.basename(walk_root) == "src"
            dir_names[:] = sorted(
                d for d in dir_names if d not in _SYNC_SKIP_DIRS and (d != "build" or parent_is_src)
            )
            for fn in sorted(file_names):
                _, ext = os.path.splitext(fn)
                if ext.lower() not in CUSTOM_DOC_EXTENSIONS:
                    continue
                rel_p = fn if rel_root == "." else f"{rel_root}/{fn}"
                p = Path(walk_root) / fn
                try:
                    st = p.stat()
                    cached_blob = _FILE_STAT_BLOB_CACHE.get(p)
                    if (
                        cached_blob is not None
                        and cached_blob[0] == st.st_mtime_ns
                        and cached_blob[1] == st.st_size
                    ):
                        blob_sha = cached_blob[2]
                    else:
                        blob_sha = hashlib.sha1(p.read_bytes()).hexdigest()
                        _FILE_STAT_BLOB_CACHE[p] = (st.st_mtime_ns, st.st_size, blob_sha)
                except Exception as exc:
                    logger.debug(
                        "Skipping unreadable doc file %s (%s): %s", p, type(exc).__name__, exc
                    )
                    continue
                live_docs[rel_p] = p
                old_chunks = existing_doc_by_rel.get(rel_p) or existing_doc_by_rel.get(fn)
                if not old_chunks:
                    if empty_doc_shas.get(rel_p) == blob_sha:
                        doc_unchanged += 1
                    else:
                        doc_added.append(rel_p)
                elif old_chunks[0][1] and old_chunks[0][1] != blob_sha:
                    doc_modified.append(rel_p)
                elif not old_chunks[0][1]:
                    new_txt = extract_document_text(p)
                    if new_txt and new_txt != old_chunks[0][2]:
                        doc_modified.append(rel_p)
                    else:
                        doc_unchanged += 1
                else:
                    doc_unchanged += 1

        live_names = {os.path.basename(lp) for lp in live_docs}
        doc_deleted_keys = {
            k for k in existing_doc_by_rel if k not in live_docs and k not in live_names
        }
        stale_empty_keys = [k for k in empty_doc_shas if k not in live_docs]
        if not doc_added and not doc_modified and not doc_deleted_keys and not stale_empty_keys:
            return {
                "synced": False,
                "added": 0,
                "modified": 0,
                "deleted": 0,
                "unchanged": doc_unchanged,
                "files_indexed": len(doc_rows),
                "symbols_indexed": 0,
                "edges_indexed": 0,
            }

        del_doc_ids: list[UUID] = []
        seen_del_ids: set[str] = set()
        for k in doc_deleted_keys:
            for entry in existing_doc_by_rel[k]:
                if entry[0] not in seen_del_ids:
                    seen_del_ids.add(entry[0])
                    del_doc_ids.append(UUID(entry[0]))
        for rel_p in doc_modified:
            matched_entries = (
                existing_doc_by_rel.get(rel_p) or existing_doc_by_rel.get(Path(rel_p).name) or []
            )
            for entry in matched_entries:
                if entry[0] not in seen_del_ids:
                    seen_del_ids.add(entry[0])
                    del_doc_ids.append(UUID(entry[0]))

        updated_empty_shas = {k: v for k, v in empty_doc_shas.items() if k in live_docs}
        doc_file_entries: list[tuple[Path, str, str, bytes, str]] = []
        for rel_p in sorted(doc_added + doc_modified):
            disk_p = live_docs[rel_p]
            raw_doc_bytes = disk_p.read_bytes()
            cached_info = _FILE_STAT_BLOB_CACHE.get(disk_p)
            blob_sha = (
                cached_info[2]
                if cached_info is not None
                else hashlib.sha1(raw_doc_bytes).hexdigest()
            )
            text = extract_document_text(disk_p)
            if not text.strip():
                updated_empty_shas[rel_p] = blob_sha
                continue
            updated_empty_shas.pop(rel_p, None)
            doc_file_entries.append((disk_p, rel_p, text, raw_doc_bytes, blob_sha))

        if not doc_file_entries and not del_doc_ids:
            if updated_empty_shas != empty_doc_shas:
                _pf_override("write_custom_sync_manifest", write_custom_sync_manifest)(
                    manifest_path=cand,
                    domain_id=domain_id,
                    kind=kind,
                    source_dir=str(source_dir.resolve()),
                    repo_commit_shas=existing_repo_shas,
                    code_files_indexed=len(cf_meta_rows),
                    ast_symbols_indexed=sym_cnt,
                    ast_edges_indexed=edge_cnt,
                    doc_chunks_indexed=len(doc_rows),
                    empty_doc_shas=updated_empty_shas,
                    tenant_id=tenant_id,
                )
            return {
                "synced": False,
                "added": 0,
                "modified": 0,
                "deleted": 0,
                "unchanged": doc_unchanged + len(doc_added),
                "files_indexed": len(doc_rows),
                "symbols_indexed": 0,
                "edges_indexed": 0,
            }

        new_doc_records = build_custom_doc_chunk_records(
            domain_id=domain_id,
            file_entries=doc_file_entries,
            batch_size=64,
            tenant_id=tenant_id,
        )
        persist_fn = _pf_override("persist_custom_domain_to_pg", persist_custom_domain_to_pg)
        cf_cnt, sym_cnt, edge_cnt, doc_cnt = persist_fn(
            domain_id=domain_id,
            display_name=str(yaml_cfg.get("display_name", domain_id)),
            kind=kind,
            manifest_config=yaml_cfg,
            code_files=[],
            ast_symbols=[],
            ast_edges=[],
            doc_chunks=new_doc_records,
            deleted_doc_ids=del_doc_ids,
            tenant_id=tenant_id,
        )
        _pf_override("write_custom_sync_manifest", write_custom_sync_manifest)(
            manifest_path=cand,
            domain_id=domain_id,
            kind=kind,
            source_dir=str(source_dir.resolve()),
            repo_commit_shas=existing_repo_shas,
            code_files_indexed=cf_cnt,
            ast_symbols_indexed=sym_cnt,
            ast_edges_indexed=edge_cnt,
            doc_chunks_indexed=doc_cnt,
            empty_doc_shas=updated_empty_shas,
            tenant_id=tenant_id,
        )
        return {
            "synced": True,
            "added": len(doc_file_entries),
            "modified": len(doc_modified),
            "deleted": len(doc_deleted_keys),
            "unchanged": doc_unchanged,
            "files_indexed": doc_cnt,
            "symbols_indexed": 0,
            "edges_indexed": 0,
        }

    # Code domain incremental Merkle sync directly against PG17
    effective_exts = set(CODE_EXTENSIONS) | set(_EFFECTIVE_EXTRA_EXTENSIONS.keys())
    effective_langs = {**LANG_MAP, **_EFFECTIVE_EXTRA_EXTENSIONS}
    existing_by_path: dict[str, tuple[UUID, str, str]] = {
        str(r[2]): (UUID(str(r[0])), str(r[1]), str(r[3])) for r in cf_meta_rows
    }
    is_multi = is_multi_repo_source_dir(source_dir)

    live_files_meta: dict[str, tuple[Path, str, str]] = {}
    added_paths: list[str] = []
    modified_paths: list[str] = []
    unchanged_count = 0

    for p in source_dir.rglob("*"):
        if not p.is_file() or p.suffix.lower() not in effective_exts:
            continue
        rel_parts = p.relative_to(source_dir).parts
        if _should_skip_sync_parts(rel_parts, is_multi):
            continue
        rel_path = str(p.relative_to(source_dir))
        repo_n = derive_custom_repo_name(p, source_dir, domain_id)
        try:
            st = p.stat()
            cached_blob = _FILE_STAT_BLOB_CACHE.get(p)
            if (
                cached_blob is not None
                and cached_blob[0] == st.st_mtime_ns
                and cached_blob[1] == st.st_size
            ):
                blob_sha = cached_blob[2]
            else:
                raw_b = p.read_bytes()
                header = f"blob {len(raw_b)}\x00".encode("ascii")
                blob_sha = hashlib.sha1(header + raw_b).hexdigest()
                _FILE_STAT_BLOB_CACHE[p] = (st.st_mtime_ns, st.st_size, blob_sha)
        except Exception as exc:
            logger.debug("Skipping unreadable code file %s (%s): %s", p, type(exc).__name__, exc)
            continue
        live_files_meta[rel_path] = (p, repo_n, blob_sha)
        old_entry = existing_by_path.get(rel_path)
        if old_entry is None:
            added_paths.append(rel_path)
        elif old_entry[2] != blob_sha:
            modified_paths.append(rel_path)
        else:
            unchanged_count += 1

    changed_or_new = added_paths + modified_paths
    deleted_paths = set(existing_by_path.keys()) - set(live_files_meta.keys())

    if not changed_or_new and not deleted_paths:
        return {
            "synced": False,
            "added": 0,
            "modified": 0,
            "deleted": 0,
            "unchanged": unchanged_count,
            "files_indexed": len(cf_meta_rows),
            "symbols_indexed": sym_cnt,
            "edges_indexed": edge_cnt,
        }

    del_file_ids = [existing_by_path[p][0] for p in deleted_paths if p in existing_by_path]
    extractor = ASTExtractor()
    new_code_files: list[CodeFileRecord] = []
    new_ast_symbols: list[ASTSymbolRecord] = []
    pending_edges: list[tuple[str, str, str, str, list[str]]] = []
    qual_to_sym_id: dict[str, UUID] = {}
    repo_sym_to_id: dict[tuple[str, str], UUID] = {}
    short_to_sym_ids: dict[str, list[UUID]] = {}
    repo_commit_shas: dict[str, str] = dict(manifest_data.get("repo_commit_shas") or {})

    # Preload kept symbols for edge target resolution
    with mgr.scoped_transaction(sync_principal) as conn:
        kept_sym_rows = conn.execute(
            """
            SELECT s.symbol_id, s.qualified_name, f.repo_name
            FROM ast_symbols s
            JOIN code_files f ON s.file_id = f.file_id
            WHERE s.domain_id = %s
            """,
            (domain_id,),
        ).fetchall()
    mutated_file_id_set = {
        existing_by_path[p][0] for p in set(changed_or_new) | deleted_paths if p in existing_by_path
    }
    for sr in kept_sym_rows:
        sid = UUID(str(sr[0]))
        qn = str(sr[1])
        rn = str(sr[2])
        qual_to_sym_id[qn] = sid
        repo_sym_to_id[(rn, qn)] = sid
        repo_sym_to_id[(rn, qn.split(".")[-1])] = sid
        short_to_sym_ids.setdefault(qn.split(".")[-1], []).append(sid)

    uuid_ns = _tenant_uuid_prefix(domain_id, tenant_id)
    for rel_path in sorted(changed_or_new):
        disk_p, repo_n, blob_sha = live_files_meta[rel_path]
        try:
            raw_text = disk_p.read_text(encoding="utf-8", errors="replace").replace("\x00", "")
        except Exception as exc:
            logger.debug(
                "Skipping unreadable changed file %s (%s): %s", disk_p, type(exc).__name__, exc
            )
            continue
        file_uuid = (
            existing_by_path[rel_path][0]
            if rel_path in existing_by_path
            else uuid5(NAMESPACE_URL, f"{uuid_ns}:file:{rel_path}")
        )
        commit_sha = hashlib.sha256(f"{domain_id}:{rel_path}:{blob_sha}".encode()).hexdigest()[:40]
        repo_commit_shas[repo_n] = commit_sha
        lang = effective_langs.get(disk_p.suffix.lower(), "python")
        file_scopes = ["public_eng", f"domain:{domain_id}", f"repo:{repo_n}"]
        repo_uuid = uuid5(NAMESPACE_URL, f"{uuid_ns}:repo:{repo_n}")
        new_code_files.append(
            CodeFileRecord(
                file_id=file_uuid,
                domain_id=domain_id,
                repo_name=repo_n,
                file_path=rel_path,
                git_commit_sha=commit_sha,
                git_blob_sha=blob_sha,
                language=lang,
                allowed_scopes=file_scopes,
                raw_content=raw_text,
                line_count=max(1, len(raw_text.splitlines())),
                repo_id=repo_uuid,
                tenant_id=tenant_id,
            )
        )
        sub_rel = (
            str(disk_p.relative_to(source_dir / repo_n))
            if (is_multi and (source_dir / repo_n).exists())
            else rel_path
        )
        try:
            parsed_syms, parsed_edges = extractor.parse_source(raw_text, lang, file_path=sub_rel)
        except Exception as exc:
            logger.warning(
                "AST extraction failed for %s (%s): %s", sub_rel, type(exc).__name__, exc
            )
            parsed_syms, parsed_edges = [], []

        sym_texts_for_file = [
            f"{ps.qualified_name}\n{ps.signature_skeleton}\n"
            f"{ps.contextual_summary or ps.docstring or ps.signature_skeleton or ps.signature}"
            for ps in parsed_syms
        ]
        sym_vecs_for_file = (
            embed_custom_domain_texts(sym_texts_for_file) if sym_texts_for_file else []
        )
        for sym_idx, ps in enumerate(parsed_syms):
            sym_uuid = uuid5(
                NAMESPACE_URL,
                f"{uuid_ns}:sym:{rel_path}:{ps.qualified_name}:{ps.start_line}:{sym_idx}",
            )
            qual_to_sym_id[ps.qualified_name] = sym_uuid
            repo_sym_to_id[(repo_n, ps.qualified_name)] = sym_uuid
            repo_sym_to_id[(repo_n, ps.name)] = sym_uuid
            short_to_sym_ids.setdefault(ps.name, []).append(sym_uuid)
            summary = ps.contextual_summary or ps.docstring or ps.signature_skeleton or ps.signature
            new_ast_symbols.append(
                ASTSymbolRecord(
                    symbol_id=sym_uuid,
                    file_id=file_uuid,
                    domain_id=domain_id,
                    qualified_name=ps.qualified_name,
                    symbol_kind=_normalize_pg_symbol_kind(ps.symbol_kind),
                    start_line=ps.start_line,
                    end_line=max(ps.start_line, ps.end_line),
                    signature_skeleton=ps.signature_skeleton,
                    contextual_summary=summary,
                    allowed_scopes=file_scopes,
                    embedding=sym_vecs_for_file[sym_idx],
                    repo_id=repo_uuid,
                    repo_qualified_id=f"{repo_n}::{ps.qualified_name}",
                    bare_name=ps.bare_name or ps.name,
                    tenant_id=tenant_id,
                )
            )
        for pe in parsed_edges:
            pending_edges.append(
                (
                    repo_n,
                    pe.source_qualified_name,
                    pe.target_qualified_name,
                    pe.edge_kind,
                    file_scopes,
                )
            )

    new_ast_edges: list[ASTEdgeRecord] = []
    for edge_idx, (e_repo, src_q, tgt_q, e_kind, e_scopes) in enumerate(pending_edges):
        src_uuid = repo_sym_to_id.get((e_repo, src_q)) or qual_to_sym_id.get(src_q)
        if src_uuid is None:
            s_cands = short_to_sym_ids.get(src_q.split(".")[-1], [])
            if s_cands:
                src_uuid = s_cands[0]
        if src_uuid is None:
            continue
        tgt_uuid = repo_sym_to_id.get((e_repo, tgt_q)) or repo_sym_to_id.get(
            (e_repo, tgt_q.split(".")[-1])
        )
        new_ast_edges.append(
            ASTEdgeRecord(
                edge_id=uuid5(
                    NAMESPACE_URL,
                    f"{uuid_ns}:edge:sync:{src_uuid}:{tgt_q}:{e_kind}:{edge_idx}",
                ),
                domain_id=domain_id,
                source_symbol_id=src_uuid,
                target_qualified_name=tgt_q,
                target_symbol_id=tgt_uuid,
                edge_kind=e_kind,
                allowed_scopes=e_scopes,
                is_cross_repo=False,
                tenant_id=tenant_id,
            )
        )

    persist_fn = _pf_override("persist_custom_domain_to_pg", persist_custom_domain_to_pg)
    cf_cnt, sym_cnt, edge_cnt, doc_cnt = persist_fn(
        domain_id=domain_id,
        display_name=str(yaml_cfg.get("display_name", domain_id)),
        kind=kind,
        manifest_config=yaml_cfg,
        code_files=new_code_files,
        ast_symbols=new_ast_symbols,
        ast_edges=new_ast_edges,
        doc_chunks=[],
        deleted_file_ids=del_file_ids,
        repo_commit_shas=repo_commit_shas,
        tenant_id=tenant_id,
    )

    # Recompute cross-boundary contracts over PG17 visible symbols/files for this domain
    bound = BoundGraphRepository(PostgresRLSRepository())
    all_dom_files = bound.list_visible_code_files(sync_principal, domain_id)
    all_dom_syms = bound.list_visible_ast_symbols(sync_principal, domain_id)
    cross_edges = CrossBoundaryContractLinker().link_contracts(
        domain_id=domain_id,
        symbols=all_dom_syms,
        code_files=all_dom_files,
        tenant_id=tenant_id,
    )
    if cross_edges:
        persist_fn = _pf_override("persist_custom_domain_to_pg", persist_custom_domain_to_pg)
        cf_cnt, sym_cnt, edge_cnt, doc_cnt = persist_fn(
            domain_id=domain_id,
            display_name=str(yaml_cfg.get("display_name", domain_id)),
            kind=kind,
            manifest_config=yaml_cfg,
            code_files=[],
            ast_symbols=[],
            ast_edges=cross_edges,
            doc_chunks=[],
            repo_commit_shas=repo_commit_shas,
            tenant_id=tenant_id,
        )
    _ = mutated_file_id_set

    _pf_override("write_custom_sync_manifest", write_custom_sync_manifest)(
        manifest_path=cand,
        domain_id=domain_id,
        kind=kind,
        source_dir=str(source_dir.resolve()),
        repo_commit_shas=repo_commit_shas,
        code_files_indexed=cf_cnt,
        ast_symbols_indexed=sym_cnt,
        ast_edges_indexed=edge_cnt,
        doc_chunks_indexed=doc_cnt,
        tenant_id=tenant_id,
    )
    return {
        "synced": True,
        "added": len(added_paths),
        "modified": len(modified_paths),
        "deleted": len(deleted_paths),
        "unchanged": unchanged_count,
        "files_indexed": cf_cnt,
        "symbols_indexed": sym_cnt,
        "edges_indexed": edge_cnt,
    }
