"""PostgreSQL 17 persistence and sync-manifest writers for custom domains."""

from __future__ import annotations

import datetime
import json
import logging
import os
from pathlib import Path
from typing import Any
from uuid import NAMESPACE_URL, UUID, uuid5

from context_scout.agents.preflight_pkg.constants_and_state import (
    _DOMAIN_SYNC_EPOCHS,
    _IN_MEMORY_SYNC_MANIFESTS,
    _PG_STORAGE_BACKEND,
    _SYNC_MANIFEST_FILENAME,
    _SYNC_MANIFEST_LOCK,
    _build_sync_principal,
    _format_pg_vector_and_halfvec,
    _normalize_pg_edge_kind,
    _normalize_pg_market_scope,
    _normalize_pg_symbol_kind,
    _pf_override,
    _tenant_uuid_prefix,
    _trusted_manifest_prefixes,
    _validate_domain_slug,
    register_custom_corpus_index,
)
from context_scout.config import ScoutSettings
from context_scout.db.repos.pg_lexical_bm25 import (
    purge_lexical_for_doc_ids,
    purge_lexical_for_domain,
)
from context_scout.db.repositories import (
    ASTEdgeRecord,
    ASTSymbolRecord,
    CodeFileRecord,
    DocChunkRecord,
    DomainSyncManifestRecord,
    PostgresRLSRepository,
    RepositoryRecord,
)
from context_scout.db.session import get_ingestion_pool
from context_scout.schemas.contracts import (
    DEFAULT_TENANT_ID,
    AuthorityRules,
    DomainPackManifest,
)
from context_scout.storage.object_store import build_tenant_domain_key, get_artifact_object_store

logger = logging.getLogger(__name__)


def write_custom_sync_manifest(
    *,
    manifest_path: Path | None = None,
    domain_id: str,
    kind: str,
    source_dir: str,
    repo_commit_shas: dict[str, str],
    code_files_indexed: int,
    ast_symbols_indexed: int,
    ast_edges_indexed: int,
    doc_chunks_indexed: int,
    empty_doc_shas: dict[str, str] | None = None,
    tenant_id: UUID = DEFAULT_TENANT_ID,
) -> Path:
    """Persists stateless sync manifest metadata to PG17 + ArtifactObjectStore (zero disk I/O)."""
    safe_domain = _validate_domain_slug(domain_id)
    settings = ScoutSettings()
    if manifest_path is not None:
        allowed_prefixes = _trusted_manifest_prefixes()
        real_manifest = os.path.realpath(str(manifest_path))
        if not real_manifest.startswith(allowed_prefixes):
            raise ValueError(f"Refusing untrusted sync manifest path: {manifest_path}")
        safe_manifest = Path(real_manifest)
    else:
        safe_manifest = Path(
            os.path.realpath(str(settings.domains_dir / safe_domain / _SYNC_MANIFEST_FILENAME))
        )

    repo_root = Path(__file__).resolve().parents[4]
    portable_source_dir = source_dir
    if source_dir:
        try:
            resolved_src = Path(source_dir).resolve()
            if resolved_src.is_relative_to(repo_root):
                portable_source_dir = resolved_src.relative_to(repo_root).as_posix()
        except OSError:
            portable_source_dir = source_dir

    now_dt = datetime.datetime.now(datetime.UTC)
    payload: dict[str, Any] = {
        "tenant_id": str(tenant_id),
        "domain_id": safe_domain,
        "kind": kind,
        "source_dir": portable_source_dir,
        "synced_at": now_dt.isoformat(),
        "repo_commit_shas": dict(repo_commit_shas),
        "code_files_indexed": code_files_indexed,
        "ast_symbols_indexed": ast_symbols_indexed,
        "ast_edges_indexed": ast_edges_indexed,
        "doc_chunks_indexed": doc_chunks_indexed,
        "storage_backend": _PG_STORAGE_BACKEND,
    }
    if empty_doc_shas:
        payload["empty_doc_shas"] = dict(sorted(empty_doc_shas.items()))

    store = get_artifact_object_store(settings)
    obj_key = build_tenant_domain_key(tenant_id, safe_domain, _SYNC_MANIFEST_FILENAME)
    payload_bytes = json.dumps(payload, indent=2, sort_keys=True).encode("utf-8")
    obj_meta = store.put_bytes(
        obj_key,
        payload_bytes,
        content_type="application/json",
        expected_tenant_id=tenant_id,
    )
    payload["s3_manifest_uri"] = obj_meta.uri
    payload["manifest_sha256"] = obj_meta.sha256

    with _SYNC_MANIFEST_LOCK:
        _IN_MEMORY_SYNC_MANIFESTS[(tenant_id, safe_domain)] = dict(payload)

    try:
        sync_principal = _build_sync_principal(safe_domain, tenant_id=tenant_id)
        mgr = _pf_override("get_ingestion_pool", get_ingestion_pool)(settings)
        repo_helper = PostgresRLSRepository()
        sync_record = DomainSyncManifestRecord(
            domain_id=safe_domain,
            kind=kind,
            source_dir=portable_source_dir,
            repo_commit_shas=dict(repo_commit_shas),
            empty_doc_shas=dict(sorted((empty_doc_shas or {}).items())),
            code_files_indexed=code_files_indexed,
            ast_symbols_indexed=ast_symbols_indexed,
            ast_edges_indexed=ast_edges_indexed,
            doc_chunks_indexed=doc_chunks_indexed,
            tenant_id=tenant_id,
            s3_manifest_uri=obj_meta.uri,
            manifest_sha256=obj_meta.sha256,
            synced_at=now_dt,
        )
        with mgr.scoped_transaction(sync_principal, enable_hnsw_iterative_scan=False) as conn:
            conn.execute(
                """
                INSERT INTO domain_packs (
                    tenant_id, domain_id, display_name, lora_adapter_id,
                    primary_truth_source, config_json
                )
                VALUES (%s, %s, %s, %s, %s, %s::jsonb)
                ON CONFLICT (tenant_id, domain_id) DO NOTHING
                """,
                (
                    tenant_id,
                    safe_domain,
                    safe_domain,
                    f"gemma4_26b_{safe_domain}",
                    "code" if kind == "code" else "document",
                    json.dumps({"kind": kind, "storage_backend": _PG_STORAGE_BACKEND}),
                ),
            )
            repo_helper.upsert_domain_sync_manifest(conn, sync_record)
    except Exception as exc:
        logger.debug(
            "PG17 domain_sync_manifests write skipped (%s): %s",
            type(exc).__name__,
            exc,
        )

    register_custom_corpus_index(safe_domain, safe_manifest)
    return safe_manifest


def persist_custom_domain_to_pg(
    *,
    domain_id: str,
    display_name: str,
    kind: str,
    manifest_config: dict[str, Any],
    code_files: list[CodeFileRecord],
    ast_symbols: list[ASTSymbolRecord],
    ast_edges: list[ASTEdgeRecord],
    doc_chunks: list[DocChunkRecord],
    deleted_file_ids: list[UUID] | None = None,
    deleted_doc_ids: list[UUID] | None = None,
    repo_commit_shas: dict[str, str] | None = None,
    reset_domain_rows: bool = False,
    tenant_id: UUID = DEFAULT_TENANT_ID,
) -> tuple[int, int, int, int]:
    """Persists custom domain records directly into PostgreSQL 17 under FORCE RLS."""
    all_scopes: list[str] = []
    for rec_scopes in [
        *[f.allowed_scopes for f in code_files],
        *[s.allowed_scopes for s in ast_symbols],
        *[e.allowed_scopes for e in ast_edges],
        *[d.allowed_scopes for d in doc_chunks],
    ]:
        for sc in rec_scopes:
            if sc not in all_scopes:
                all_scopes.append(sc)
    for rname in {f.repo_name for f in code_files}:
        rscope = f"repo:{rname}"
        if rscope not in all_scopes:
            all_scopes.append(rscope)

    principal = _build_sync_principal(domain_id, all_scopes, tenant_id=tenant_id)
    settings = ScoutSettings()
    mgr = _pf_override("get_ingestion_pool", get_ingestion_pool)(settings)
    primary_truth = "code" if kind == "code" else "document"
    repo_helper = PostgresRLSRepository()

    with mgr.scoped_transaction(principal, enable_hnsw_iterative_scan=False) as conn:
        raw_auth = manifest_config.get("authority_rules")
        auth_dict = dict(raw_auth) if isinstance(raw_auth, dict) else {}
        auth_rules = AuthorityRules(
            primary_truth_source="code" if primary_truth == "code" else "document",
            require_out_of_sample_check=bool(auth_dict.get("require_out_of_sample_check", False)),
            require_transaction_cost_check=bool(
                auth_dict.get("require_transaction_cost_check", False)
            ),
            freshness_half_life_days=int(
                auth_dict.get("freshness_half_life_days", 90 if kind == "code" else 365)
            ),
        )
        raw_tools = manifest_config.get("mcp_read_tools_allowed")
        tools_list = (
            [str(t) for t in raw_tools]
            if isinstance(raw_tools, list) and raw_tools
            else ["get_symbol_neighborhood", "hybrid_doc_search", "read_verbatim_file_slice"]
        )
        raw_contract = str(
            manifest_config.get(
                "output_contract",
                "ImplementationContextPack" if kind == "code" else "DomainKnowledgeBrief",
            )
        )
        if raw_contract not in {
            "ImplementationContextPack",
            "DomainKnowledgeBrief",
        }:
            raw_contract = "ImplementationContextPack" if kind == "code" else "DomainKnowledgeBrief"
        repo_helper.upsert_domain_pack(
            conn,
            DomainPackManifest(
                domain_id=domain_id,
                display_name=display_name,
                base_model_id=str(
                    manifest_config.get("base_model_id", "google/gemma-4-26B-A4B-it")
                ),
                contextualizer_model_id=str(
                    manifest_config.get("contextualizer_model_id", "google/gemma-4-E4B-it")
                ),
                lora_adapter_id=str(
                    manifest_config.get("lora_adapter_id", f"gemma4_26b_{domain_id}")
                ),
                lora_adapter_path=str(
                    manifest_config.get(
                        "lora_adapter_path", f"domains/{domain_id}/lora_adapter/adapter_model"
                    )
                ),
                embedding_model_id=str(
                    manifest_config.get("embedding_model_id", "google/embeddinggemma-2")
                ),
                embedding_dimensions=int(manifest_config.get("embedding_dimensions", 768)),
                mcp_read_tools_allowed=tools_list,
                authority_rules=auth_rules,
                output_contract=raw_contract,  # type: ignore[arg-type]
            ),
            tenant_id=tenant_id,
        )

        if reset_domain_rows:
            conn.execute("DELETE FROM ast_edges WHERE domain_id = %s", (domain_id,))
            conn.execute("DELETE FROM ast_symbols WHERE domain_id = %s", (domain_id,))
            conn.execute("DELETE FROM code_files WHERE domain_id = %s", (domain_id,))
            purge_lexical_for_domain(conn, domain_id)
            conn.execute("DELETE FROM doc_chunks WHERE domain_id = %s", (domain_id,))
            from context_scout.whole_doc.sync_bridge import delete_domain_whole_doc_records

            delete_domain_whole_doc_records(conn, domain_id)
            conn.execute("DELETE FROM repositories WHERE domain_id = %s", (domain_id,))

        if deleted_file_ids:
            conn.execute(
                "DELETE FROM code_files WHERE domain_id = %s AND file_id = ANY(%s)",
                (domain_id, deleted_file_ids),
            )
        if deleted_doc_ids:
            purge_lexical_for_doc_ids(conn, domain_id, chunk_ids=deleted_doc_ids)
            removed_rows = conn.execute(
                "DELETE FROM doc_chunks WHERE domain_id = %s AND chunk_id = ANY(%s) "
                "RETURNING doc_id;",
                (domain_id, deleted_doc_ids),
            ).fetchall()
            if removed_rows:
                from context_scout.whole_doc.sync_bridge import delete_whole_doc_records

                affected_doc_ids = sorted({str(r[0]) for r in removed_rows if r and r[0]})
                still_present_rows = conn.execute(
                    "SELECT DISTINCT doc_id FROM doc_chunks "
                    "WHERE domain_id = %s AND doc_id = ANY(%s::text[]) AND NOT is_stale;",
                    (domain_id, affected_doc_ids),
                ).fetchall()
                still_present = {str(r[0]) for r in still_present_rows if r and r[0]}
                gone_doc_ids = [d for d in affected_doc_ids if d not in still_present]
                if gone_doc_ids:
                    delete_whole_doc_records(conn, domain_id, gone_doc_ids)

        repo_id_by_name: dict[str, UUID] = {}
        repo_scopes_by_name: dict[str, list[str]] = {}
        for cf in code_files:
            repo_scopes_by_name.setdefault(cf.repo_name, [])
            for sc in cf.allowed_scopes:
                if sc not in repo_scopes_by_name[cf.repo_name]:
                    repo_scopes_by_name[cf.repo_name].append(sc)
        if not repo_scopes_by_name and repo_commit_shas:
            for rname in repo_commit_shas:
                repo_scopes_by_name[rname] = list(principal.allowed_scopes)

        uuid_ns = _tenant_uuid_prefix(domain_id, tenant_id)
        for rname, rscopes in repo_scopes_by_name.items():
            rid = uuid5(NAMESPACE_URL, f"{uuid_ns}:repo:{rname}")
            repo_id_by_name[rname] = rid
            head_sha = (repo_commit_shas or {}).get(rname, "custom_head")
            repo_helper.insert_repository(
                conn,
                RepositoryRecord(
                    repo_id=rid,
                    domain_id=domain_id,
                    repo_name=rname,
                    source_type="local_git",
                    remote_url=f"local://{domain_id}/{rname}",
                    default_branch="main",
                    head_commit_sha=head_sha,
                    allowed_scopes=rscopes or list(principal.allowed_scopes),
                    metadata_json={"storage_backend": _PG_STORAGE_BACKEND},
                    tenant_id=tenant_id,
                ),
            )

        existing_repo_rows = conn.execute(
            "SELECT repo_name, repo_id FROM repositories WHERE domain_id = %s",
            (domain_id,),
        ).fetchall()
        for rr in existing_repo_rows:
            repo_id_by_name.setdefault(str(rr[0]), UUID(str(rr[1])))

        if code_files:
            if not reset_domain_rows:
                conn.execute(
                    "DELETE FROM ast_symbols WHERE domain_id = %s AND file_id = ANY(%s)",
                    (domain_id, [cf.file_id for cf in code_files]),
                )
            with conn.cursor() as cur:
                cur.executemany(
                    """
                    INSERT INTO code_files (
                        file_id, tenant_id, domain_id, repo_id, repo_name, file_path,
                        git_commit_sha, git_blob_sha, language, allowed_scopes,
                        raw_content, line_count
                    ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                    ON CONFLICT (tenant_id, domain_id, repo_name, file_path) DO UPDATE SET
                        file_id = EXCLUDED.file_id,
                        repo_id = EXCLUDED.repo_id,
                        git_commit_sha = EXCLUDED.git_commit_sha,
                        git_blob_sha = EXCLUDED.git_blob_sha,
                        language = EXCLUDED.language,
                        allowed_scopes = EXCLUDED.allowed_scopes,
                        raw_content = EXCLUDED.raw_content,
                        line_count = EXCLUDED.line_count,
                        indexed_at = NOW()
                    """,
                    [
                        (
                            cf.file_id,
                            tenant_id,
                            domain_id,
                            cf.repo_id or repo_id_by_name.get(cf.repo_name),
                            cf.repo_name,
                            cf.file_path,
                            cf.git_commit_sha,
                            cf.git_blob_sha,
                            cf.language,
                            cf.allowed_scopes,
                            cf.raw_content,
                            cf.line_count,
                        )
                        for cf in code_files
                    ],
                )

        file_to_repo_id = {
            cf.file_id: (cf.repo_id or repo_id_by_name.get(cf.repo_name)) for cf in code_files
        }
        file_to_repo_name = {cf.file_id: cf.repo_name for cf in code_files}

        if ast_symbols:
            sym_params = []
            for sym in ast_symbols:
                vec_lit, hv_lit = _format_pg_vector_and_halfvec(sym.embedding, sym.qualified_name)
                sym_params.append(
                    (
                        sym.symbol_id,
                        tenant_id,
                        sym.file_id,
                        domain_id,
                        sym.repo_id or file_to_repo_id.get(sym.file_id),
                        sym.qualified_name,
                        sym.repo_qualified_id
                        or (
                            f"{file_to_repo_name[sym.file_id]}::{sym.qualified_name}"
                            if sym.file_id in file_to_repo_name
                            else sym.qualified_name
                        ),
                        sym.bare_name or sym.qualified_name.rsplit(".", 1)[-1],
                        _normalize_pg_symbol_kind(sym.symbol_kind),
                        sym.start_line,
                        max(sym.start_line, sym.end_line),
                        sym.signature_skeleton,
                        sym.contextual_summary,
                        sym.allowed_scopes,
                        vec_lit,
                        sym.embedding_space_id,
                        hv_lit,
                    )
                )
            with conn.cursor() as cur:
                cur.executemany(
                    """
                    INSERT INTO ast_symbols (
                        symbol_id, tenant_id, file_id, domain_id, repo_id, qualified_name,
                        repo_qualified_id, bare_name, symbol_kind, start_line, end_line,
                        signature_skeleton, contextual_summary, allowed_scopes,
                        embedding, embedding_space_id, embedding_halfvec
                    ) VALUES (
                        %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s,
                        %s::vector, %s, %s::halfvec
                    )
                    ON CONFLICT (symbol_id) DO UPDATE SET
                        repo_id = EXCLUDED.repo_id,
                        qualified_name = EXCLUDED.qualified_name,
                        repo_qualified_id = EXCLUDED.repo_qualified_id,
                        bare_name = EXCLUDED.bare_name,
                        symbol_kind = EXCLUDED.symbol_kind,
                        start_line = EXCLUDED.start_line,
                        end_line = EXCLUDED.end_line,
                        signature_skeleton = EXCLUDED.signature_skeleton,
                        contextual_summary = EXCLUDED.contextual_summary,
                        allowed_scopes = EXCLUDED.allowed_scopes,
                        embedding = EXCLUDED.embedding,
                        embedding_space_id = EXCLUDED.embedding_space_id,
                        embedding_halfvec = EXCLUDED.embedding_halfvec
                    """,
                    sym_params,
                )

        if ast_edges:
            visible_sym_rows = conn.execute(
                "SELECT symbol_id FROM ast_symbols WHERE domain_id = %s",
                (domain_id,),
            ).fetchall()
            valid_sym_ids = {UUID(str(r[0])) for r in visible_sym_rows}
            edge_params: list[tuple[Any, ...]] = []
            for edge in ast_edges:
                if edge.source_symbol_id not in valid_sym_ids:
                    continue
                norm_kind = _normalize_pg_edge_kind(edge.edge_kind)
                if norm_kind is None:
                    continue
                tgt_id = edge.target_symbol_id if edge.target_symbol_id in valid_sym_ids else None
                edge_params.append(
                    (
                        edge.edge_id,
                        tenant_id,
                        domain_id,
                        edge.source_symbol_id,
                        edge.target_qualified_name,
                        tgt_id,
                        norm_kind,
                        edge.allowed_scopes,
                        edge.target_repo_qualified_id,
                        bool(edge.is_cross_repo),
                    )
                )
            if edge_params:
                with conn.cursor() as cur:
                    cur.executemany(
                        """
                        INSERT INTO ast_edges (
                            edge_id, tenant_id, domain_id, source_symbol_id, target_qualified_name,
                            target_symbol_id, edge_kind, allowed_scopes,
                            target_repo_qualified_id, is_cross_repo
                        ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                        ON CONFLICT (edge_id) DO UPDATE SET
                            target_qualified_name = EXCLUDED.target_qualified_name,
                            target_symbol_id = EXCLUDED.target_symbol_id,
                            edge_kind = EXCLUDED.edge_kind,
                            allowed_scopes = EXCLUDED.allowed_scopes,
                            target_repo_qualified_id = EXCLUDED.target_repo_qualified_id,
                            is_cross_repo = EXCLUDED.is_cross_repo
                        """,
                        edge_params,
                    )

        if doc_chunks:
            doc_params = []
            for chk in doc_chunks:
                vec_lit, hv_lit = _format_pg_vector_and_halfvec(chk.embedding, chk.doc_title)
                doc_params.append(
                    (
                        chk.chunk_id,
                        tenant_id,
                        domain_id,
                        chk.doc_id,
                        chk.doc_title,
                        chk.source_uri,
                        _normalize_pg_market_scope(chk.market_scope),
                        chk.published_date,
                        float(chk.authority_weight),
                        chk.section_heading,
                        chk.contextual_header,
                        chk.verbatim_content,
                        json.dumps(chk.metadata_json),
                        chk.allowed_scopes,
                        vec_lit,
                        chk.embedding_space_id,
                        hv_lit,
                        chk.source_type,
                        chk.version_str,
                        bool(chk.is_stale),
                        chk.stale_reason,
                    )
                )
            with conn.cursor() as cur:
                cur.executemany(
                    """
                    INSERT INTO doc_chunks (
                        chunk_id, tenant_id, domain_id, doc_id, doc_title, source_uri,
                        market_scope, published_date, authority_weight, section_heading,
                        contextual_header, verbatim_content, metadata_json, allowed_scopes,
                        embedding, embedding_space_id, embedding_halfvec,
                        source_type, version_str, is_stale, stale_reason
                    ) VALUES (
                        %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s::jsonb, %s,
                        %s::vector, %s, %s::halfvec, %s, %s, %s, %s
                    )
                    ON CONFLICT (chunk_id) DO UPDATE SET
                        doc_title = EXCLUDED.doc_title,
                        source_uri = EXCLUDED.source_uri,
                        market_scope = EXCLUDED.market_scope,
                        published_date = EXCLUDED.published_date,
                        authority_weight = EXCLUDED.authority_weight,
                        section_heading = EXCLUDED.section_heading,
                        contextual_header = EXCLUDED.contextual_header,
                        verbatim_content = EXCLUDED.verbatim_content,
                        metadata_json = EXCLUDED.metadata_json,
                        allowed_scopes = EXCLUDED.allowed_scopes,
                        embedding = EXCLUDED.embedding,
                        embedding_space_id = EXCLUDED.embedding_space_id,
                        embedding_halfvec = EXCLUDED.embedding_halfvec,
                        source_type = EXCLUDED.source_type,
                        version_str = EXCLUDED.version_str,
                        is_stale = EXCLUDED.is_stale,
                        stale_reason = EXCLUDED.stale_reason
                    """,
                    doc_params,
                )
            from context_scout.whole_doc.sync_bridge import mirror_chunks_to_whole_docs

            mirror_chunks_to_whole_docs(conn, doc_chunks, tenant_id=tenant_id)

        cf_row = conn.execute(
            "SELECT COUNT(*) FROM code_files WHERE domain_id = %s", (domain_id,)
        ).fetchone()
        cf_cnt = int(str(cf_row[0])) if cf_row is not None else 0
        sym_row = conn.execute(
            "SELECT COUNT(*) FROM ast_symbols WHERE domain_id = %s", (domain_id,)
        ).fetchone()
        sym_cnt = int(str(sym_row[0])) if sym_row is not None else 0
        edge_row = conn.execute(
            "SELECT COUNT(*) FROM ast_edges WHERE domain_id = %s", (domain_id,)
        ).fetchone()
        edge_cnt = int(str(edge_row[0])) if edge_row is not None else 0
        doc_row = conn.execute(
            "SELECT COUNT(*) FROM doc_chunks WHERE domain_id = %s", (domain_id,)
        ).fetchone()
        doc_cnt = int(str(doc_row[0])) if doc_row is not None else 0
    epoch_key = (tenant_id, domain_id)
    _DOMAIN_SYNC_EPOCHS[epoch_key] = _DOMAIN_SYNC_EPOCHS.get(epoch_key, 0) + 1
    return cf_cnt, sym_cnt, edge_cnt, doc_cnt
