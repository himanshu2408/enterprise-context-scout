"""Generic FORCE-RLS whole-document ingestion into `whole_documents` (+ optional `doc_chunks`).

Runs strictly through `SCOUT_DB_APP_URL` (`NOBYPASSRLS` role `scout_app_user`); never uses
`db_admin_url` at runtime. Keeps zero domain/source hardcoding.
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import json
import logging
import os
import tempfile
import time
import uuid
from collections import defaultdict
from pathlib import Path
from typing import Any
from uuid import UUID

from context_scout.agents.preflight_pkg.constants_and_state import (
    CUSTOM_DOC_EXTENSIONS,
    _should_skip_sync_parts,
    _validate_domain_slug,
    extract_document_text,
)
from context_scout.config import ScoutSettings
from context_scout.db.migrations_runner import run_alembic_upgrade
from context_scout.db.repos.pg_lexical_bm25 import purge_lexical_for_domain
from context_scout.db.repositories import PostgresRLSRepository
from context_scout.db.schema import DocChunkRecord, DomainSyncManifestRecord
from context_scout.db.session import PoolRole, RLSConnectionManager
from context_scout.ingestion.doc_parser import chunk_custom_domain_document
from context_scout.retrieval.embedder import (
    get_embedding_provider,
    resolve_onboarding_embedding_model,
)
from context_scout.schemas.contracts import (
    DEFAULT_TENANT_ID,
    AuthorityRules,
    DomainPackManifest,
    PrincipalContext,
    RoleType,
)
from context_scout.whole_doc.hydrate import merge_duplicate_rows

logger = logging.getLogger(__name__)


def _discover_doc_files(source_path: Path) -> tuple[Path, list[Path]]:
    resolved = source_path.resolve()
    if resolved.is_file():
        return resolved.parent, [resolved]
    if not resolved.is_dir():
        raise FileNotFoundError(f"Source path does not exist: {source_path}")
    files = sorted(
        p
        for p in resolved.rglob("*")
        if p.is_file()
        and not p.name.startswith(".")
        and p.suffix.lower() in CUSTOM_DOC_EXTENSIONS
        and ".git" not in p.parts
        and not _should_skip_sync_parts(p.relative_to(resolved).parts[:-1], is_multi_repo=False)
    )
    return resolved, files


def compute_adaptive_bm25_params(doc_char_lengths: list[int]) -> tuple[str, float, float]:
    """Selects domain-neutral BM25 method/k1/b from unlabeled corpus length distribution.

    Short-passage corpora (median < 2,000 chars) are over-penalized by b=0.75;
    long-article corpora need stronger length normalization (b=0.75).
    """
    if not doc_char_lengths:
        return ("robertson", 1.2, 0.75)
    ordered = sorted(max(0, int(n)) for n in doc_char_lengths)
    mid = len(ordered) // 2
    p50 = ordered[mid] if len(ordered) % 2 == 1 else (ordered[mid - 1] + ordered[mid]) / 2.0
    if p50 < 2000.0:
        return ("robertson", 0.9, 0.40)
    return ("robertson", 1.2, 0.75)


def _build_bm25s_index_atomic(
    *,
    index_dir: Path,
    doc_ids: list[str],
    contents: list[str],
    method: str | None = None,
    k1: float | None = None,
    b: float | None = None,
) -> dict[str, Any]:
    """Builds an atomic mmap-ready bm25s index for whole-doc lexical search."""
    try:
        import bm25s
        import Stemmer
    except ImportError as exc:
        raise RuntimeError(
            "bm25s and PyStemmer are required for --build-bm25s. "
            "Install with: uv sync --extra lexical-bm25"
        ) from exc

    auto_method, auto_k1, auto_b = compute_adaptive_bm25_params([len(c) for c in contents])
    use_method = method or auto_method
    use_k1 = float(k1) if k1 is not None else auto_k1
    use_b = float(b) if b is not None else auto_b

    stemmer = Stemmer.Stemmer("english")
    corpus_tokens = bm25s.tokenize(
        contents,
        stopwords="en",
        lower=True,
        stemmer=stemmer,
        show_progress=False,
    )
    retriever = bm25s.BM25(k1=use_k1, b=use_b, method=use_method)
    retriever.index(corpus_tokens, show_progress=False)

    index_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=str(index_dir.parent), prefix=".whole_doc_bm25s_") as tmp:
        tmp_path = Path(tmp)
        retriever.save(str(tmp_path), corpus=None)
        (tmp_path / "doc_ids.json").write_text(json.dumps(doc_ids), encoding="utf-8")
        backup_dir = index_dir.with_name(f".{index_dir.name}.old")
        if backup_dir.exists():
            import shutil

            shutil.rmtree(backup_dir)
        if index_dir.exists():
            index_dir.rename(backup_dir)
        try:
            os.replace(tmp_path, index_dir)
        except OSError:
            if backup_dir.exists() and not index_dir.exists():
                backup_dir.rename(index_dir)
            raise
        if backup_dir.exists():
            import shutil

            shutil.rmtree(backup_dir)
    return {
        "index_dir": str(index_dir),
        "doc_count": len(doc_ids),
        "method": use_method,
        "k1": use_k1,
        "b": use_b,
    }


def _batch_embed(embedder: Any, texts: list[str], *, batch_size: int = 64) -> list[list[float]]:
    if not texts:
        return []
    indexed = sorted(enumerate(texts), key=lambda item: len(item[1]))
    out: list[list[float]] = [[] for _ in texts]
    for start in range(0, len(indexed), batch_size):
        chunk = indexed[start : start + batch_size]
        vecs = embedder.embed_batch(
            [txt for _, txt in chunk], is_query=False, batch_size=batch_size
        )
        for (orig_idx, _), vec in zip(chunk, vecs, strict=True):
            out[orig_idx] = [float(x) for x in vec]
    return out


def ingest_whole_docs(
    source_path: Path | str,
    *,
    domain_id: str,
    tenant_id: UUID | str | None = None,
    allowed_scopes: list[str] | None = None,
    source_type: str = "enterprise_doc",
    replace_domain: bool = False,
    skip_migrations: bool = False,
    create_domain: bool = True,
    write_chunks: bool = True,
    build_bm25s: bool = False,
    domains_dir: Path | None = None,
    embedding_model_id: str | None = None,
    embedding_dimensions: int | None = None,
    settings: ScoutSettings | None = None,
    embedder_override: Any | None = None,
    batch_size: int = 64,
) -> dict[str, Any]:
    """Extracts, merges, and loads documents into FORCE-RLS `whole_documents` (+ `doc_chunks`)."""
    t0 = time.perf_counter()
    clean_domain = _validate_domain_slug(domain_id.strip())

    cfg = settings or ScoutSettings()
    resolved_tid = UUID(str(tenant_id)) if tenant_id else DEFAULT_TENANT_ID
    scopes = list(
        dict.fromkeys(
            [
                str(s).strip()
                for s in (allowed_scopes or ["public", "public_docs", f"domain:{clean_domain}"])
                if str(s).strip()
            ]
        )
    )
    if not scopes:
        raise ValueError("allowed_scopes must be non-empty (fail-closed RLS)")

    source_root, doc_files = _discover_doc_files(Path(source_path))
    if not doc_files:
        raise ValueError(
            f"No supported document files ({', '.join(CUSTOM_DOC_EXTENSIONS)}) "
            f"found under {source_path}"
        )

    if not skip_migrations:
        run_alembic_upgrade(cfg.db_admin_url, target_revision="head", app_db_url=cfg.db_app_url)

    # Extract clean whole documents and collect chunks if enabled.
    raw_by_doc_id: dict[str, list[dict[str, Any]]] = defaultdict(list)
    parsed_chunks: list[Any] = []
    chunk_embed_inputs: list[str] = []
    skipped_files = 0
    for df in doc_files:
        try:
            raw_bytes = df.read_bytes()
            text = extract_document_text(df)
        except Exception as exc:
            logger.debug("Skipping unreadable doc %s (%s): %s", df, type(exc).__name__, exc)
            skipped_files += 1
            continue
        cleaned = text.replace("\x00", "").strip()
        if not cleaned:
            skipped_files += 1
            continue
        rel_doc = (
            df.relative_to(source_root).as_posix() if df.is_relative_to(source_root) else df.name
        )
        doc_id = f"{clean_domain}:{rel_doc}"
        title = df.stem.replace("_", " ").replace("-", " ").strip() or rel_doc
        raw_by_doc_id[doc_id].append(
            {
                "doc_id": doc_id,
                "source_type": source_type,
                "title": title,
                "content": cleaned,
                "rel_path": rel_doc,
            }
        )
        if write_chunks:
            blob_sha = hashlib.sha1(raw_bytes).hexdigest()
            chunks = chunk_custom_domain_document(
                file_path=df,
                text=cleaned,
                raw_bytes=raw_bytes,
                domain_id=clean_domain,
                rel_path=rel_doc,
                blob_sha=blob_sha,
                tenant_id=resolved_tid,
            )
            for chk in chunks:
                parsed_chunks.append(chk)
                chunk_embed_inputs.append(
                    f"{chk.doc_title}\n{chk.section_heading}\n{chk.verbatim_content[:1200]}"
                )

    if not raw_by_doc_id:
        raise ValueError(f"No non-empty text could be extracted from {source_path}")

    merged_docs: list[dict[str, Any]] = []
    merged_dups = 0
    for did in sorted(raw_by_doc_id):
        group = raw_by_doc_id[did]
        if len(group) > 1:
            merged_dups += 1
        merged_docs.append(merge_duplicate_rows(group))

    # Resolve embedding model & explicit 768d default for vector(768) targets.
    emb_model_id: str | None = None
    emb_dims: int | None = None
    emb_space_id: str | None = None
    chunk_records: list[DocChunkRecord] = []
    if write_chunks and parsed_chunks:
        if embedder_override is not None:
            embedder = embedder_override
            emb_model_id = str(getattr(embedder, "model_id", "custom"))
            emb_dims = int(getattr(embedder, "dimensions", 768))
            from context_scout.retrieval.embedder import derive_embedding_space_id

            emb_space_id = derive_embedding_space_id(emb_model_id, emb_dims)
        else:
            req_model = embedding_model_id or (
                cfg.embedding_model_id if "embedding_model_id" in cfg.model_fields_set else None
            )
            req_dim = embedding_dimensions or (
                cfg.embedding_dimensions if "embedding_dimensions" in cfg.model_fields_set else None
            )
            emb_model_id, emb_dims, emb_space_id = resolve_onboarding_embedding_model(
                req_model,
                req_dim,
                force_vector_768=True,
            )
            embedder = get_embedding_provider(
                settings=cfg,
                model_id=emb_model_id,
                dimensions=emb_dims,
            )
        vecs = _batch_embed(embedder, chunk_embed_inputs, batch_size=batch_size)
        for chk, vec in zip(parsed_chunks, vecs, strict=True):
            chunk_records.append(
                DocChunkRecord(
                    chunk_id=uuid.uuid5(
                        uuid.NAMESPACE_URL, f"{resolved_tid}:{clean_domain}:chunk:{chk.chunk_id}"
                    ),
                    domain_id=clean_domain,
                    doc_id=chk.doc_id,
                    doc_title=chk.doc_title,
                    source_uri=chk.source_uri,
                    market_scope="ENTERPRISE_DOC",
                    published_date=_dt.date(2026, 1, 1),
                    authority_weight=1.0,
                    section_heading=chk.section_heading,
                    contextual_header=f"{chk.doc_title} — {chk.section_heading}",
                    verbatim_content=chk.verbatim_content,
                    metadata_json={
                        **dict(chk.metadata_json),
                        "retrieval_engine": "whole_doc_hybrid",
                    },
                    allowed_scopes=list(scopes),
                    embedding=vec,
                    embedding_space_id=emb_space_id,
                    source_type=source_type,
                    tenant_id=resolved_tid,
                )
            )

    ing_scopes = list(dict.fromkeys([*scopes, "system:connector_ingest"]))
    ing_principal = PrincipalContext(
        user_id="cli:ingest-docs",
        role=RoleType.COMPLIANCE_OFFICER,
        allowed_scopes=ing_scopes,
        tenant_id=resolved_tid,
    )
    # Strictly NOBYPASSRLS scout_app_user — never db_admin_url at runtime.
    conn_mgr = RLSConnectionManager(cfg.db_app_url, use_pool=False, pool_role=PoolRole.INGESTION)
    pg_repo = PostgresRLSRepository()
    try:
        with conn_mgr.scoped_transaction(ing_principal, enable_hnsw_iterative_scan=False) as conn:
            if create_domain:
                pg_repo.upsert_domain_pack(
                    conn,
                    DomainPackManifest(
                        domain_id=clean_domain,
                        display_name=clean_domain.replace("_", " ").title(),
                        base_model_id=cfg.primary_model_id,
                        contextualizer_model_id=cfg.contextualizer_model_id,
                        lora_adapter_id=f"gemma4_26b_{clean_domain}",
                        lora_adapter_path=f"domains/{clean_domain}/adapters/gemma4_26b_{clean_domain}",
                        lora_enabled=False,
                        embedding_model_id=emb_model_id or "Qwen/Qwen3-Embedding-0.6B",
                        embedding_dimensions=emb_dims or 768,
                        default_scopes=list(scopes),
                        mcp_read_tools_allowed=[
                            "doc_corpus_mcp:search_hybrid_rrf",
                            "doc_corpus_mcp:verify_citation_quote",
                            "doc_corpus_mcp:get_document_section",
                        ],
                        authority_rules=AuthorityRules(
                            primary_truth_source="document",
                            require_out_of_sample_check=False,
                            require_transaction_cost_check=False,
                            freshness_half_life_days=365,
                        ),
                        output_contract="DomainKnowledgeBrief",
                        modalities=["document"],
                    ),
                    tenant_id=resolved_tid,
                )
            if replace_domain:
                conn.execute("DELETE FROM whole_documents WHERE domain_id = %s;", (clean_domain,))
                if write_chunks:
                    purge_lexical_for_domain(conn, clean_domain)
                    conn.execute("DELETE FROM doc_chunks WHERE domain_id = %s;", (clean_domain,))

            # Upsert whole documents into whole_documents (body_fts auto-synced by PG17 trigger).
            for doc in merged_docs:
                content = str(doc["content"])
                sha = hashlib.sha256(content.encode("utf-8")).hexdigest()
                conn.execute(
                    """
                    INSERT INTO whole_documents (
                        tenant_id, domain_id, doc_id, source_type, doc_title, date_hint,
                        content, merged_row_count, content_sha256, doc_len_tokens, allowed_scopes
                    ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                    ON CONFLICT (tenant_id, domain_id, doc_id) DO UPDATE SET
                        source_type = EXCLUDED.source_type,
                        doc_title = EXCLUDED.doc_title,
                        date_hint = EXCLUDED.date_hint,
                        content = EXCLUDED.content,
                        merged_row_count = EXCLUDED.merged_row_count,
                        content_sha256 = EXCLUDED.content_sha256,
                        doc_len_tokens = EXCLUDED.doc_len_tokens,
                        allowed_scopes = EXCLUDED.allowed_scopes;
                    """,
                    (
                        resolved_tid,
                        clean_domain,
                        str(doc["doc_id"]),
                        str(doc.get("source_type") or source_type),
                        str(doc.get("title") or ""),
                        str(doc.get("date_hint") or ""),
                        content,
                        int(doc.get("merged_row_count", 1)),
                        sha,
                        len(content.split()),
                        scopes,
                    ),
                )

            if chunk_records:
                for start in range(0, len(chunk_records), 500):
                    pg_repo.insert_doc_chunks_batch(conn, chunk_records[start : start + 500])

            pg_repo.upsert_domain_sync_manifest(
                conn,
                DomainSyncManifestRecord(
                    domain_id=clean_domain,
                    kind="document",
                    source_dir=str(source_root.name),
                    repo_commit_shas={},
                    code_files_indexed=0,
                    ast_symbols_indexed=0,
                    ast_edges_indexed=0,
                    doc_chunks_indexed=len(chunk_records),
                    tenant_id=resolved_tid,
                    synced_at=_dt.datetime.now(_dt.UTC),
                ),
            )
    finally:
        conn_mgr.close()

    bm25s_info: dict[str, Any] | None = None
    if build_bm25s:
        target_domains_dir = Path(domains_dir) if domains_dir is not None else cfg.domains_dir
        base_real = os.path.realpath(str(target_domains_dir))
        idx_real = os.path.realpath(os.path.join(base_real, clean_domain, "whole_doc_bm25s"))
        if not idx_real.startswith(base_real + os.sep):
            raise ValueError(f"Refusing untrusted BM25s index path for domain '{clean_domain}'.")
        idx_dir = Path(idx_real)
        bm25s_info = _build_bm25s_index_atomic(
            index_dir=idx_dir,
            doc_ids=[str(d["doc_id"]) for d in merged_docs],
            contents=[str(d["content"]) for d in merged_docs],
        )

    return {
        "status": "ok",
        "domain_id": clean_domain,
        "tenant_id": str(resolved_tid),
        "source_type": source_type,
        "allowed_scopes": scopes,
        "docs_loaded": len(merged_docs),
        "merged_duplicates": merged_dups,
        "files_skipped": skipped_files,
        "chunks_indexed": len(chunk_records),
        "embedding_model_id": emb_model_id,
        "embedding_dimensions": emb_dims,
        "embedding_space_id": emb_space_id,
        "bm25s": bm25s_info,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }


__all__ = ["ingest_whole_docs"]
