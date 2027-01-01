"""Corpus discovery, AST extraction, embedding, and PG bulk-insert helpers for `seed-demo`."""

from __future__ import annotations

import logging
import uuid
from pathlib import Path
from typing import Any
from uuid import UUID

from context_scout.agents.preflight_gate import extract_document_text
from context_scout.ast_engine.contract_linker import CrossBoundaryContractLinker
from context_scout.ast_engine.extractor import ASTExtractor
from context_scout.db.repositories import (
    ASTEdgeRecord,
    ASTSymbolRecord,
    CodeFileRecord,
    DocChunkRecord,
)
from context_scout.ingestion.git_merkle_indexer import LANG_MAP, compute_git_blob_sha

logger = logging.getLogger(__name__)


def _discover_public_demo_docs(repo_root: Path) -> list[Path]:
    """Lists tracked public architecture/governance Markdown docs (excluding phase build logs)."""
    import subprocess

    root_candidates = ("README.md", "ARCHITECTURE_BLUEPRINT.md", "TEST_INFRA.md")
    if (repo_root / ".git").exists():
        proc = subprocess.run(
            ["git", "-C", str(repo_root), "ls-files", *root_candidates, "docs"],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode == 0:
            tracked = [
                repo_root / rel
                for rel in sorted(proc.stdout.splitlines())
                if rel.strip().endswith(".md")
                and not rel.strip().startswith("docs/phase_reports/")
                and (repo_root / rel).is_file()
            ]
            if tracked:
                return tracked

    found: list[Path] = [
        repo_root / name for name in root_candidates if (repo_root / name).is_file()
    ]
    docs_dir = repo_root / "docs"
    allowlist = (
        "ARCHITECTURE_DEEP_DIVE.md",
        "BENCHMARKS_AND_ENGINEERING_LOG.md",
        "CUSTOM_DOMAINS_AND_TRAINING.md",
        "ABSTENTION_AND_CLAIM_VERIFICATION.md",
        "PLUGIN_CONNECTOR_AUTHORING_GUIDE.md",
        "SECURITY_AND_GOVERNANCE.md",
    )
    found.extend(docs_dir / name for name in allowlist if (docs_dir / name).is_file())
    return found


def _batch_embed_sorted(
    embedder: Any,
    texts: list[str],
    *,
    batch_size: int = 64,
) -> list[list[float]]:
    """Sorts texts by length before batched GPU/MPS embedding to minimize padding waste."""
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


def _collect_code_domain_records(
    *,
    domain_id: str,
    file_entries: list[tuple[Path, str, str]],
    allowed_scopes: list[str],
    tenant_id: UUID,
    head_commit_sha: str,
    embedder: Any,
    extract_side_effects: bool = False,
    batch_size: int = 64,
) -> tuple[
    list[CodeFileRecord],
    list[ASTSymbolRecord],
    list[ASTEdgeRecord],
    list[Any],
    dict[str, UUID],
]:
    """Parses source files into CodeFile/ASTSymbol/ASTEdge/(optional)SideEffect records."""
    from context_scout.ast_engine.side_effect_extractor import SideEffectExtractor

    extractor = ASTExtractor()
    se_extractor = SideEffectExtractor() if extract_side_effects else None

    code_file_records: list[CodeFileRecord] = []
    pending_symbols: list[tuple[ASTSymbolRecord, str]] = []
    pending_edges: list[tuple[str, str, str, list[str]]] = []
    sym_name_to_id: dict[str, uuid.UUID] = {}
    side_effect_records: list[Any] = []
    repo_id_by_name: dict[str, uuid.UUID] = {}

    for cf_path, repo_name, rel_path in file_entries:
        try:
            raw_bytes = cf_path.read_bytes()
        except OSError as exc:
            logger.debug(
                "Skipping unreadable source file %s (%s): %s", cf_path, type(exc).__name__, exc
            )
            continue
        if b"\x00" in raw_bytes[:8192]:
            continue
        text = raw_bytes.decode("utf-8", errors="replace").replace("\x00", "")
        if not text.strip() and cf_path.name != "__init__.py":
            continue
        lang = LANG_MAP.get(cf_path.suffix.lower(), cf_path.suffix.lstrip(".") or "text")
        blob_sha = compute_git_blob_sha(raw_bytes)
        repo_uuid = repo_id_by_name.setdefault(
            repo_name,
            uuid.uuid5(uuid.NAMESPACE_URL, f"{tenant_id}:{domain_id}:repo:{repo_name}"),
        )
        file_uuid = uuid.uuid5(
            uuid.NAMESPACE_URL, f"{tenant_id}:{domain_id}:file:{repo_name}:{rel_path}"
        )
        cf_rec = CodeFileRecord(
            file_id=file_uuid,
            domain_id=domain_id,
            repo_name=repo_name,
            file_path=rel_path,
            git_commit_sha=head_commit_sha,
            git_blob_sha=blob_sha,
            language=lang,
            allowed_scopes=list(allowed_scopes),
            raw_content=text,
            line_count=max(1, len(text.splitlines())),
            repo_id=repo_uuid,
            tenant_id=tenant_id,
        )
        code_file_records.append(cf_rec)

        try:
            parsed_syms, parsed_edges = extractor.parse_source(
                code=text,
                language=lang,
                file_path=rel_path,
            )
        except Exception as exc:
            logger.debug("AST parse skipped for %s (%s): %s", rel_path, type(exc).__name__, exc)
            parsed_syms, parsed_edges = [], []

        file_sym_records: list[ASTSymbolRecord] = []
        for ps in parsed_syms:
            sym_uuid = uuid.uuid5(
                uuid.NAMESPACE_DNS,
                f"{tenant_id}:{domain_id}:sym:{repo_name}:{rel_path}:{ps.qualified_name}:{ps.start_line}",
            )
            sym_name_to_id[ps.qualified_name] = sym_uuid
            sym_name_to_id.setdefault(ps.name, sym_uuid)
            summary = ps.contextual_summary or ps.docstring or ps.signature_skeleton or ps.signature
            embed_input = f"{ps.qualified_name} {ps.signature_skeleton} {summary}".strip()[:256]
            sym_rec = ASTSymbolRecord(
                symbol_id=sym_uuid,
                file_id=file_uuid,
                domain_id=domain_id,
                qualified_name=ps.qualified_name,
                symbol_kind=ps.symbol_kind,
                start_line=ps.start_line,
                end_line=max(ps.start_line, ps.end_line),
                signature_skeleton=ps.signature_skeleton,
                contextual_summary=summary,
                allowed_scopes=list(allowed_scopes),
                embedding=[],
                repo_id=repo_uuid,
                repo_qualified_id=f"{repo_name}::{ps.qualified_name}",
                bare_name=ps.bare_name or ps.name,
                tenant_id=tenant_id,
            )
            file_sym_records.append(sym_rec)
            pending_symbols.append((sym_rec, embed_input))

        for pe in parsed_edges:
            pending_edges.append(
                (
                    pe.source_qualified_name,
                    pe.target_qualified_name,
                    pe.edge_kind,
                    list(allowed_scopes),
                )
            )

        if se_extractor is not None:
            side_effect_records.extend(
                se_extractor.extract_from_code_file(cf_rec, symbols=file_sym_records)
            )

    embed_vecs = _batch_embed_sorted(
        embedder,
        [txt for _, txt in pending_symbols],
        batch_size=batch_size,
    )
    from context_scout.retrieval.embedder import derive_embedding_space_id

    emb_model_id = str(getattr(embedder, "model_id", "") or "google/embeddinggemma-2")
    emb_dims = int(
        getattr(embedder, "dimensions", 0) or (len(embed_vecs[0]) if embed_vecs else 768)
    )
    space_id = derive_embedding_space_id(emb_model_id, emb_dims)
    ast_symbol_records: list[ASTSymbolRecord] = [
        ASTSymbolRecord(
            symbol_id=sym_rec.symbol_id,
            file_id=sym_rec.file_id,
            domain_id=sym_rec.domain_id,
            qualified_name=sym_rec.qualified_name,
            symbol_kind=sym_rec.symbol_kind,
            start_line=sym_rec.start_line,
            end_line=sym_rec.end_line,
            signature_skeleton=sym_rec.signature_skeleton,
            contextual_summary=sym_rec.contextual_summary,
            allowed_scopes=sym_rec.allowed_scopes,
            embedding=vec,
            embedding_space_id=space_id,
            repo_id=sym_rec.repo_id,
            repo_qualified_id=sym_rec.repo_qualified_id,
            bare_name=sym_rec.bare_name,
            tenant_id=sym_rec.tenant_id,
        )
        for (sym_rec, _), vec in zip(pending_symbols, embed_vecs, strict=True)
    ]

    ast_edge_records: list[ASTEdgeRecord] = []
    for idx_e, (src_q, tgt_q, e_kind, e_scopes) in enumerate(pending_edges):
        src_id = sym_name_to_id.get(src_q) or sym_name_to_id.get(src_q.rsplit(".", 1)[-1])
        if src_id is None:
            continue
        tgt_id = sym_name_to_id.get(tgt_q) or sym_name_to_id.get(tgt_q.rsplit(".", 1)[-1])
        edge_uuid = uuid.uuid5(
            uuid.NAMESPACE_DNS,
            f"{tenant_id}:{domain_id}:edge:{idx_e}:{src_q}:{tgt_q}:{e_kind}",
        )
        ast_edge_records.append(
            ASTEdgeRecord(
                edge_id=edge_uuid,
                domain_id=domain_id,
                source_symbol_id=src_id,
                target_qualified_name=tgt_q,
                target_symbol_id=tgt_id,
                edge_kind=e_kind,
                allowed_scopes=e_scopes,
                is_cross_repo=False,
                tenant_id=tenant_id,
            )
        )

    cross_edges = CrossBoundaryContractLinker().link_contracts(
        domain_id=domain_id,
        symbols=ast_symbol_records,
        code_files=code_file_records,
        doc_chunks=[],
    )
    for ce in cross_edges:
        ast_edge_records.append(
            ASTEdgeRecord(
                edge_id=ce.edge_id,
                domain_id=ce.domain_id,
                source_symbol_id=ce.source_symbol_id,
                target_qualified_name=ce.target_qualified_name,
                target_symbol_id=ce.target_symbol_id,
                edge_kind=ce.edge_kind,
                allowed_scopes=ce.allowed_scopes,
                target_repo_qualified_id=ce.target_repo_qualified_id,
                is_cross_repo=ce.is_cross_repo,
                tenant_id=tenant_id,
            )
        )

    return (
        code_file_records,
        ast_symbol_records,
        ast_edge_records,
        side_effect_records,
        repo_id_by_name,
    )


def _bulk_insert_code_domain_pg(
    conn: Any,
    *,
    domain_id: str,
    tenant_id: UUID,
    code_files: list[CodeFileRecord],
    ast_symbols: list[ASTSymbolRecord],
    ast_edges: list[ASTEdgeRecord],
    batch_size: int = 500,
) -> None:
    """High-throughput batched executemany insert for PG17 FORCE RLS code tables."""
    from context_scout.agents.preflight_gate import (
        _format_pg_vector_and_halfvec,
        _normalize_pg_edge_kind,
        _normalize_pg_symbol_kind,
    )

    if code_files:
        for start in range(0, len(code_files), batch_size):
            batch = code_files[start : start + batch_size]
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
                        indexed_at = NOW();
                    """,
                    [
                        (
                            cf.file_id,
                            tenant_id,
                            domain_id,
                            cf.repo_id,
                            cf.repo_name,
                            cf.file_path,
                            cf.git_commit_sha,
                            cf.git_blob_sha,
                            cf.language,
                            cf.allowed_scopes,
                            cf.raw_content,
                            cf.line_count,
                        )
                        for cf in batch
                    ],
                )

    if ast_symbols:
        for start in range(0, len(ast_symbols), batch_size):
            sym_batch = ast_symbols[start : start + batch_size]
            sym_params = []
            for sym in sym_batch:
                vec_lit, hv_lit = _format_pg_vector_and_halfvec(sym.embedding, sym.qualified_name)
                sym_params.append(
                    (
                        sym.symbol_id,
                        tenant_id,
                        sym.file_id,
                        domain_id,
                        sym.repo_id,
                        sym.qualified_name,
                        sym.repo_qualified_id or sym.qualified_name,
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
                        qualified_name = EXCLUDED.qualified_name,
                        start_line = EXCLUDED.start_line,
                        end_line = EXCLUDED.end_line,
                        signature_skeleton = EXCLUDED.signature_skeleton,
                        contextual_summary = EXCLUDED.contextual_summary,
                        allowed_scopes = EXCLUDED.allowed_scopes,
                        embedding = EXCLUDED.embedding,
                        embedding_halfvec = EXCLUDED.embedding_halfvec;
                    """,
                    sym_params,
                )

    if ast_edges:
        valid_sym_ids = {s.symbol_id for s in ast_symbols}
        edge_params = []
        for e in ast_edges:
            if e.source_symbol_id not in valid_sym_ids:
                continue
            norm_kind = _normalize_pg_edge_kind(e.edge_kind)
            if norm_kind is None:
                continue
            tgt_id = e.target_symbol_id if e.target_symbol_id in valid_sym_ids else None
            edge_params.append(
                (
                    e.edge_id,
                    tenant_id,
                    domain_id,
                    e.source_symbol_id,
                    e.target_qualified_name,
                    tgt_id,
                    e.target_repo_qualified_id,
                    norm_kind,
                    e.allowed_scopes,
                    e.is_cross_repo,
                )
            )
        for start in range(0, len(edge_params), batch_size):
            edge_batch = edge_params[start : start + batch_size]
            with conn.cursor() as cur:
                cur.executemany(
                    """
                    INSERT INTO ast_edges (
                        edge_id, tenant_id, domain_id, source_symbol_id, target_qualified_name,
                        target_symbol_id, target_repo_qualified_id, edge_kind, allowed_scopes,
                        is_cross_repo
                    ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                    ON CONFLICT (edge_id) DO NOTHING;
                    """,
                    edge_batch,
                )


def _chunk_and_embed_docs(
    *,
    domain_id: str,
    doc_paths: list[Path],
    source_root: Path,
    allowed_scopes: list[str],
    tenant_id: UUID,
    embedder: Any,
    batch_size: int = 64,
) -> tuple[int, list[DocChunkRecord]]:
    """Extracts, chunks, and MPS/GPU-embeds real documentation files into DocChunkRecords."""
    import datetime as _dt
    import hashlib

    from context_scout.ingestion.doc_parser import chunk_custom_domain_document

    parsed_chunks: list[Any] = []
    embed_inputs: list[str] = []
    files_extracted = 0

    for df in doc_paths:
        try:
            raw_bytes = df.read_bytes()
            text = extract_document_text(df)
        except Exception as exc:
            logger.debug("Skipping unreadable doc %s (%s): %s", df, type(exc).__name__, exc)
            continue
        if not text.strip():
            continue
        files_extracted += 1
        rel_doc = (
            df.relative_to(source_root).as_posix() if df.is_relative_to(source_root) else df.name
        )
        doc_blob_sha = hashlib.sha1(raw_bytes).hexdigest()
        chunks = chunk_custom_domain_document(
            file_path=df,
            text=text,
            raw_bytes=raw_bytes,
            domain_id=domain_id,
            rel_path=rel_doc,
            blob_sha=doc_blob_sha,
            tenant_id=tenant_id,
        )
        for chk in chunks:
            parsed_chunks.append(chk)
            embed_inputs.append(
                f"{chk.doc_title}\n{chk.section_heading}\n{chk.verbatim_content[:1200]}"
            )

    if not parsed_chunks:
        return (files_extracted, [])

    from context_scout.retrieval.embedder import derive_embedding_space_id

    vecs = _batch_embed_sorted(embedder, embed_inputs, batch_size=batch_size)
    emb_model_id = str(getattr(embedder, "model_id", "") or "google/embeddinggemma-2")
    emb_dims = int(getattr(embedder, "dimensions", 0) or (len(vecs[0]) if vecs else 768))
    space_id = derive_embedding_space_id(emb_model_id, emb_dims)
    records: list[DocChunkRecord] = [
        DocChunkRecord(
            chunk_id=uuid.uuid5(
                uuid.NAMESPACE_URL, f"{tenant_id}:{domain_id}:chunk:{chk.chunk_id}"
            ),
            domain_id=domain_id,
            doc_id=chk.doc_id,
            doc_title=chk.doc_title,
            source_uri=chk.source_uri,
            market_scope="ENTERPRISE_DOC",
            published_date=_dt.date(2026, 1, 1),
            authority_weight=(
                1.2
                if (
                    "/foundational/" in f"/{chk.source_uri}"
                    or chk.source_uri.endswith(("glossary.sgml", "mvcc.sgml", "wal.sgml"))
                )
                else 1.0
            ),
            section_heading=chk.section_heading,
            contextual_header=f"{chk.doc_title} — {chk.section_heading}",
            verbatim_content=chk.verbatim_content,
            metadata_json=dict(chk.metadata_json),
            allowed_scopes=list(allowed_scopes),
            embedding=vec,
            embedding_space_id=space_id,
            tenant_id=tenant_id,
        )
        for chk, vec in zip(parsed_chunks, vecs, strict=True)
    ]
    return (files_extracted, records)
