#!/usr/bin/env python3
"""V2 100k Hard-Negative Slice Bake-Off & Resumable 512k Re-Index Pipeline."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import UUID

import psycopg
import pyarrow.parquet as pq

from context_scout.config import ScoutSettings
from context_scout.db.migrations_runner import run_alembic_upgrade
from context_scout.db.repos.pg_doc_chunks_search import _dump_pg_json, _sanitize_pg_text
from context_scout.db.repos.pg_lexical_bm25 import rebuild_domain_lexical_stats
from context_scout.db.repositories import DocChunkRecord, PostgresRLSRepository
from context_scout.db.session import PoolRole, RLSConnectionManager
from context_scout.evals.enterprise_rag_bench.bench_db import (
    create_bench_rls_manager,
    ensure_bench_domain,
    fetch_ingested_doc_ids,
)
from context_scout.evals.enterprise_rag_bench.bulk_loader import (
    CHECKPOINT_INTERVAL_DOCS,
    DiskEmbeddingCache,
    bulk_ingest_chunks_isolated,
    format_chunk_title_with_section,
)
from context_scout.evals.enterprise_rag_bench.chat_aware_chunker import (
    BenchRawDocument,
    build_record_summary_text,
    chunk_enterprise_document,
    extract_doc_entities_and_edges,
)
from context_scout.evals.enterprise_rag_bench.evaluator import (
    BenchQueryCase,
    evaluate_layer_a_with_breakdown,
)
from context_scout.evals.enterprise_rag_bench.fast_loop_subsets import (
    ALIGNED_AGENTIC_MAX_CHUNKS,
    ALIGNED_AGENTIC_TOP_DOCS,
    AgenticFailureTracker,
    assert_domain_has_visible_chunks,
    build_agentic_doc_retriever,
    build_bench_reranker,
    build_live_mlx_complete_fn,
)
from context_scout.evals.enterprise_rag_bench.hf_runner import (
    BENCH_TENANT_ID,
    NormalizedBenchQuestion,
    download_enterprise_rag_bench,
    load_and_lock_questions,
    release_accelerator_memory,
)
from context_scout.evals.enterprise_rag_bench.split_manifest import build_acl_negative_queries
from context_scout.mcp_servers.common import PostgresScoutGraphAdapter
from context_scout.retrieval.embedder import (
    LocalSemanticEmbedder,
    clear_local_embedder_caches,
    get_embedding_provider,
)
from context_scout.retrieval.mlx_fast_embedder import (
    MLXFastEmbedder,
    clear_mlx_fast_embedder_caches,
    is_apple_silicon_mlx_embedding_available,
)
from context_scout.schemas.contracts import PrincipalContext, RoleType

TARGET_HN_CATEGORIES = "semantic,basic,project_related,completeness"
PROTECTED_DOMAINS: frozenset[str] = frozenset({"bench_redwood_512k", "enterprise_docs_scout"})


@dataclass(frozen=True)
class V2IndexArm:
    """Embedding + index space configuration for V2 HN-100k bake-off or 512k re-index."""

    slug: str
    domain_id: str
    model_id: str
    dimensions: int
    embedding_space_id: str
    provider_backend: str
    batch_size: int


V2_HN_ARMS: tuple[V2IndexArm, ...] = (
    V2IndexArm(
        slug="gemma",
        domain_id="bench_redwood_v2_hn100k_gemma",
        model_id="google/embeddinggemma-2",
        dimensions=768,
        embedding_space_id="embeddinggemma-2-768-v2",
        provider_backend="sentence-transformers",
        batch_size=16,
    ),
    V2IndexArm(
        slug="qwen06b",
        domain_id="bench_redwood_v2_hn100k_qwen06b",
        model_id="Qwen/Qwen3-Embedding-0.6B",
        dimensions=1024,
        embedding_space_id="qwen3-embedding-0.6b-1024-v2",
        provider_backend="mlx"
        if is_apple_silicon_mlx_embedding_available()
        else "sentence-transformers",
        batch_size=16,
    ),
)


def resolve_reindex_arm(*, domain_id: str, space_id: str) -> V2IndexArm:
    """Resolves a target 512k re-index arm from --space without allowing v1 overwrite."""
    cleaned_domain = domain_id.strip()
    if cleaned_domain == "bench_redwood_512k":
        raise ValueError("Refusing to overwrite protected v1 domain 'bench_redwood_512k'.")
    low = space_id.strip().lower()
    if "qwen3" in low:
        return V2IndexArm(
            slug="qwen06b_512k",
            domain_id=cleaned_domain,
            model_id="Qwen/Qwen3-Embedding-0.6B",
            dimensions=1024,
            embedding_space_id=space_id.strip(),
            provider_backend="mlx"
            if is_apple_silicon_mlx_embedding_available()
            else "sentence-transformers",
            batch_size=16,
        )
    return V2IndexArm(
        slug="gemma_512k",
        domain_id=cleaned_domain,
        model_id="google/embeddinggemma-2",
        dimensions=768,
        embedding_space_id=space_id.strip(),
        provider_backend="sentence-transformers",
        batch_size=16,
    )


def _resolve_bench_url(explicit: str | None, env_var: str) -> str:
    val = (explicit or "").strip() or os.environ.get(env_var, "").strip()
    if not val:
        from scripts.run_enterprise_scale_qualification import resolve_bench_db_url

        return resolve_bench_db_url(explicit, env_var=env_var, cli_flag=f"--{env_var.lower()}")
    if "bench" not in val.lower() or val.rstrip("/").endswith("/context_scout"):
        raise RuntimeError(f"Refusing non-benchmark DB target for {env_var}.")
    return val


def _ingest_principal(tenant_id: UUID = BENCH_TENANT_ID) -> PrincipalContext:
    return PrincipalContext(
        user_id="bench_v2_ingest",
        role=RoleType.ENGINEER,
        allowed_scopes=[
            "public_eng",
            "public_docs",
            "exec_restricted",
            "system:connector_ingest",
        ],
        tenant_id=tenant_id,
    )


def _eval_principal(tenant_id: UUID = BENCH_TENANT_ID) -> PrincipalContext:
    return PrincipalContext(
        user_id="bench_eval",
        role=RoleType.ENGINEER,
        allowed_scopes=["public_eng", "public_docs"],
        tenant_id=tenant_id,
    )


def build_hardneg_slice_doc_ids(
    *,
    bench_app_url: str,
    documents_parquet: Path,
    dev_questions: Sequence[NormalizedBenchQuestion],
    test_gold_doc_ids: set[str],
    cache_dir: Path,
    source_domain_id: str = "bench_redwood_512k",
    target_chunks: int = 100_000,
    top_n_per_channel: int = 200,
    restricted_count: int = 25,
    seed: int = 42,
    manifest_path: Path | None = None,
) -> tuple[set[str], set[str], dict[str, Any]]:
    """Selects Dev-150 golds + top-200 dense/BM25 distractors from 512k (0 Test-350 inspection)."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    if manifest_path is not None and manifest_path.is_file():
        cached = json.loads(manifest_path.read_text(encoding="utf-8"))
        sel = set(cached.get("selected_doc_ids") or ())
        rest = set(cached.get("restricted_doc_ids") or ())
        est = int(cached.get("estimated_chunks") or 0)
        if sel and (est <= int(target_chunks * 1.15)):
            return sel, rest, dict(cached)
        if sel:
            # Re-cap oversized cached manifest in <3s without re-running PG17 distractor queries.
            dev_gold = {did for q in dev_questions for did in q.gold_doc_ids}
            pf_cap = pq.ParquetFile(documents_parquet)
            doc_est: dict[str, int] = {}
            for batch in pf_cap.iter_batches(batch_size=25_000, columns=["doc_id", "content"]):
                for d_raw, c_raw in zip(
                    batch.column("doc_id").to_pylist(),
                    batch.column("content").to_pylist(),
                    strict=True,
                ):
                    did = str(d_raw)
                    if did in sel:
                        doc_est[did] = max(1, (len(str(c_raw or "")) + 1399) // 1400)
            capped = (dev_gold | rest) & set(doc_est)
            est_c = sum(doc_est[d] for d in capped)
            pool = sorted(
                [d for d in sel if d not in capped and d in doc_est],
                key=lambda d: hashlib.sha256(f"{seed}:hn100k_cap:{d}".encode()).hexdigest(),
            )
            for did in pool:
                if est_c >= target_chunks:
                    break
                capped.add(did)
                est_c += doc_est[did]
            new_stats = dict(cached)
            new_stats.update(
                {
                    "target_chunks": target_chunks,
                    "estimated_chunks": est_c,
                    "total_docs": len(capped),
                    "selected_doc_ids": sorted(capped),
                }
            )
            manifest_path.write_text(json.dumps(new_stats, indent=2), encoding="utf-8")
            print(
                f"[hn100k] Re-capped manifest: docs={len(capped)} (from {len(sel)}), "
                f"est_chunks={est_c:,}",
                flush=True,
            )
            return capped, rest, new_stats

    dev_gold = {did for q in dev_questions for did in q.gold_doc_ids}
    test_only_gold = test_gold_doc_ids - dev_gold

    # Embed Dev-150 queries ONLY (never Test-350) using cached or legacy gemma embedder.
    q_cache_path = cache_dir / "query_vecs_dev.json"
    cached_qvecs: dict[str, list[float]] = (
        json.loads(q_cache_path.read_text(encoding="utf-8")) if q_cache_path.is_file() else {}
    )
    missing_qs = [q.query for q in dev_questions if q.query not in cached_qvecs]
    if missing_qs:
        q_emb = get_embedding_provider(
            provider_backend="sentence-transformers",
            model_id="google/embeddinggemma-2",
            dimensions=768,
        )
        try:
            new_vecs = q_emb.embed_batch(missing_qs, is_query=True, batch_size=32)
            for txt, vec in zip(missing_qs, new_vecs, strict=True):
                cached_qvecs[txt] = list(vec)
        finally:
            clear_local_embedder_caches()
            release_accelerator_memory()
        q_cache_path.write_text(json.dumps(cached_qvecs), encoding="utf-8")

    dense_distractors: set[str] = set()
    bm25_distractors: set[str] = set()
    eval_p = _eval_principal()
    mgr = create_bench_rls_manager(bench_app_url, use_pool=True, max_size=4)
    try:
        with mgr.scoped_transaction(eval_p) as conn:
            for q in dev_questions:
                q_vec = cached_qvecs[q.query]
                vec_lit = "[" + ",".join(f"{v:.6f}" for v in q_vec) + "]"
                dense_rows = conn.execute(
                    """
                    SELECT DISTINCT dc.doc_id
                    FROM (
                        SELECT doc_id, embedding_halfvec <=> %s::halfvec(768) AS dist
                        FROM doc_chunks
                        WHERE domain_id = %s
                          AND NOT is_stale
                          AND vector_dims(embedding_halfvec) = 768
                        ORDER BY dist ASC
                        LIMIT %s
                    ) dc
                    LIMIT %s;
                    """,
                    (vec_lit, source_domain_id, top_n_per_channel * 3, top_n_per_channel),
                ).fetchall()
                for row in dense_rows:
                    did = str(row[0])
                    if did not in test_only_gold:
                        dense_distractors.add(did)

                bm25_rows = conn.execute(
                    """
                    SELECT DISTINCT dc.doc_id
                    FROM (
                        SELECT dcl.chunk_id,
                               ts_rank_cd(dcl.body_fts, websearch_to_tsquery('english', %s)) AS rk
                        FROM doc_chunk_lexical dcl
                        WHERE dcl.domain_id = %s
                          AND NOT dcl.is_stale
                          AND dcl.body_fts @@ websearch_to_tsquery('english', %s)
                        ORDER BY rk DESC
                        LIMIT %s
                    ) top_l
                    JOIN doc_chunks dc ON dc.chunk_id = top_l.chunk_id
                    LIMIT %s;
                    """,
                    (
                        q.query,
                        source_domain_id,
                        q.query,
                        top_n_per_channel * 3,
                        top_n_per_channel,
                    ),
                ).fetchall()
                for row in bm25_rows:
                    did = str(row[0])
                    if did not in test_only_gold:
                        bm25_distractors.add(did)
    finally:
        mgr.close()

    # Estimate chunks/doc and fill stratified remainder to ~100k chunks.
    pf = pq.ParquetFile(documents_parquet)
    doc_est_chunks: dict[str, int] = {}
    by_source: dict[str, list[str]] = defaultdict(list)
    non_test_pool: list[str] = []
    for batch in pf.iter_batches(batch_size=20_000, columns=["doc_id", "source_type", "content"]):
        for did_raw, src_raw, content_raw in zip(
            batch.column("doc_id").to_pylist(),
            batch.column("source_type").to_pylist(),
            batch.column("content").to_pylist(),
            strict=True,
        ):
            did = str(did_raw)
            if did in test_only_gold:
                continue
            src = str(src_raw or "enterprise_doc").strip().lower()
            clen = len(str(content_raw or ""))
            doc_est_chunks[did] = max(1, (clen + 949) // 950)
            non_test_pool.append(did)
            by_source[src].append(did)

    non_test_sorted = sorted(
        non_test_pool,
        key=lambda d: hashlib.sha256(f"{seed}:hn100k_acl:{d}".encode()).hexdigest(),
    )
    restricted_ids = set(non_test_sorted[:restricted_count])
    selected: set[str] = (dev_gold | dense_distractors | bm25_distractors | restricted_ids) & set(
        doc_est_chunks
    )
    est_chunks = sum(doc_est_chunks[d] for d in selected)

    if est_chunks < target_chunks:
        ordered_fill = sorted(
            [d for d in non_test_pool if d not in selected],
            key=lambda d: hashlib.sha256(f"{seed}:hn100k_fill:{d}".encode()).hexdigest(),
        )
        for did in ordered_fill:
            selected.add(did)
            est_chunks += doc_est_chunks[did]
            if est_chunks >= target_chunks:
                break

    stats: dict[str, Any] = {
        "source_domain_id": source_domain_id,
        "target_chunks": target_chunks,
        "estimated_chunks": est_chunks,
        "total_docs": len(selected),
        "dev_gold_count": len(dev_gold & selected),
        "dense_distractors_count": len(dense_distractors),
        "bm25_distractors_count": len(bm25_distractors),
        "restricted_count": len(restricted_ids),
        "selected_doc_ids": sorted(selected),
        "restricted_doc_ids": sorted(restricted_ids),
    }
    if manifest_path is not None:
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        manifest_path.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    return selected, restricted_ids, stats


def upsert_v2_doc_summaries_and_graph(
    conn: psycopg.Connection[tuple[object, ...]],
    *,
    tenant_id: UUID,
    domain_id: str,
    embedding_space_id: str,
    doc_payloads: Sequence[tuple[BenchRawDocument, list[DocChunkRecord], list[float]]],
) -> dict[str, int]:
    """Upserts doc_summaries, doc_entities, and doc_edges under 0035 FORCE RLS."""
    if not doc_payloads:
        return {"doc_summaries": 0, "doc_entities": 0, "doc_edges": 0}
    has_tables = conn.execute(
        "SELECT to_regclass('public.doc_summaries') IS NOT NULL "
        "AND to_regclass('public.doc_entities') IS NOT NULL "
        "AND to_regclass('public.doc_edges') IS NOT NULL;"
    ).fetchone()
    if not has_tables or not bool(has_tables[0]):
        return {"doc_summaries": 0, "doc_entities": 0, "doc_edges": 0}

    summary_rows: list[tuple[Any, ...]] = []
    entity_rows: list[tuple[Any, ...]] = []
    edge_rows: list[tuple[Any, ...]] = []

    for doc, chunks, sum_vec in doc_payloads:
        if not chunks:
            continue
        meta = dict(chunks[0].metadata_json)
        pub_date = chunks[0].published_date
        pub_dt = (
            datetime(pub_date.year, pub_date.month, pub_date.day, tzinfo=UTC)
            if pub_date is not None
            else None
        )
        summary_text = str(
            meta.get("record_summary") or build_record_summary_text(doc, chunks, meta)
        )
        toc_json = meta.get("toc_json") or []
        hv_lit = "[" + ",".join(f"{float(v):.6f}" for v in sum_vec) + "]"
        scopes = list(doc.allowed_scopes)
        summary_rows.append(
            (
                tenant_id,
                domain_id,
                _sanitize_pg_text(doc.doc_id),
                _sanitize_pg_text(doc.source_type),
                _sanitize_pg_text(doc.title),
                pub_dt,
                _sanitize_pg_text(summary_text),
                _dump_pg_json(toc_json),
                _dump_pg_json(meta),
                embedding_space_id,
                hv_lit,
                [_sanitize_pg_text(s) for s in scopes],
            )
        )
        ents, edges = extract_doc_entities_and_edges(doc, chunks, meta)
        for ent in ents:
            entity_rows.append(
                (
                    tenant_id,
                    domain_id,
                    _sanitize_pg_text(doc.doc_id),
                    _sanitize_pg_text(str(ent["entity_norm"])),
                    _sanitize_pg_text(str(ent["entity_kind"])),
                    max(1, int(ent["mention_count"])),
                    [_sanitize_pg_text(s) for s in scopes],
                )
            )
        for edge in edges:
            edge_rows.append(
                (
                    tenant_id,
                    domain_id,
                    _sanitize_pg_text(doc.doc_id),
                    _sanitize_pg_text(str(edge["dst_doc_id"])),
                    _sanitize_pg_text(str(edge["edge_kind"])),
                    float(edge["weight"]),
                    [_sanitize_pg_text(s) for s in scopes],
                )
            )

    with conn.cursor() as cur:
        cur.executemany(
            """
            INSERT INTO doc_summaries (
                tenant_id, domain_id, doc_id, source_type, doc_title,
                published_date, summary_text, toc_json, metadata_json,
                embedding_space_id, embedding_halfvec, acl_allow_principals
            )
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s::jsonb, %s::jsonb, %s, %s::halfvec, %s)
            ON CONFLICT (tenant_id, domain_id, doc_id, embedding_space_id) DO UPDATE SET
                source_type = EXCLUDED.source_type,
                doc_title = EXCLUDED.doc_title,
                published_date = EXCLUDED.published_date,
                summary_text = EXCLUDED.summary_text,
                toc_json = EXCLUDED.toc_json,
                metadata_json = EXCLUDED.metadata_json,
                embedding_halfvec = EXCLUDED.embedding_halfvec,
                acl_allow_principals = EXCLUDED.acl_allow_principals;
            """,
            summary_rows,
        )
        if entity_rows:
            cur.executemany(
                """
                INSERT INTO doc_entities (
                    tenant_id, domain_id, doc_id, entity_norm, entity_kind,
                    mention_count, acl_allow_principals
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (tenant_id, domain_id, doc_id, entity_norm) DO UPDATE SET
                    entity_kind = EXCLUDED.entity_kind,
                    mention_count = EXCLUDED.mention_count,
                    acl_allow_principals = EXCLUDED.acl_allow_principals;
                """,
                entity_rows,
            )
        if edge_rows:
            cur.executemany(
                """
                INSERT INTO doc_edges (
                    tenant_id, domain_id, src_doc_id, dst_doc_id,
                    edge_kind, weight, acl_allow_principals
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (tenant_id, domain_id, src_doc_id, dst_doc_id, edge_kind) DO UPDATE SET
                    weight = EXCLUDED.weight,
                    acl_allow_principals = EXCLUDED.acl_allow_principals;
                """,
                edge_rows,
            )
    return {
        "doc_summaries": len(summary_rows),
        "doc_entities": len(entity_rows),
        "doc_edges": len(edge_rows),
    }


def cleanup_ephemeral_domain(
    bench_admin_url: str,
    *,
    domain_id: str,
    tenant_id: UUID = BENCH_TENANT_ID,
) -> None:
    """Deletes an ephemeral bake-off domain without touching protected 512k domains."""
    if domain_id in PROTECTED_DOMAINS or domain_id.startswith("bench_redwood_512k"):
        raise ValueError(f"Refusing to clean up protected domain {domain_id!r}.")
    with psycopg.connect(bench_admin_url) as conn:
        conn.execute("SELECT set_config('app.tenant_id', %s, true);", (str(tenant_id),))
        safe_dom = "".join(ch if ch.isalnum() else "_" for ch in domain_id)
        for dim in (768, 1024):
            conn.execute(f"DROP INDEX IF EXISTS idx_doc_chunks_{safe_dom}_hnsw_{dim};")
            conn.execute(f"DROP INDEX IF EXISTS idx_doc_summaries_{safe_dom}_hnsw_{dim};")
        for tbl in (
            "doc_edges",
            "doc_entities",
            "doc_summaries",
            "doc_chunk_lexical",
            "doc_term_stats",
            "doc_corpus_stats",
            "doc_chunks",
            "domain_packs",
        ):
            reg = conn.execute("SELECT to_regclass(%s) IS NOT NULL;", (f"public.{tbl}",)).fetchone()
            if reg and bool(reg[0]):
                conn.execute(
                    f"DELETE FROM {tbl} WHERE tenant_id = %s AND domain_id = %s;",
                    (tenant_id, domain_id),
                )
        conn.commit()


def _ensure_bench_schema_at_head(bench_admin_url: str, bench_app_url: str) -> None:
    """Runs Alembic upgrade only when not already at 0035_v2_summaries_graph_rls."""
    try:
        with psycopg.connect(bench_admin_url, connect_timeout=10) as conn:
            row = conn.execute("SELECT version_num FROM alembic_version;").fetchone()
            if row and str(row[0]) == "0035_v2_summaries_graph_rls":
                return
    except Exception:
        pass
    run_alembic_upgrade(bench_admin_url, target_revision="head", app_db_url=bench_app_url)


def _prepare_isolated_bench_hnsw(bench_admin_url: str) -> None:
    """Ensures MultiHopRAG has its own partial HNSW and drops unscoped table-wide HNSW."""
    with psycopg.connect(bench_admin_url, autocommit=True) as conn:
        mh_row = conn.execute(
            "SELECT EXISTS(SELECT 1 FROM doc_chunks WHERE domain_id = 'bench_multihop_ext');"
        ).fetchone()
        mh_has_rows = bool(mh_row and mh_row[0])
        if mh_has_rows:
            mh_idx = conn.execute(
                "SELECT i.indisvalid FROM pg_index i JOIN pg_class c ON c.oid = i.indexrelid "
                "WHERE c.relname = 'idx_doc_chunks_bench_multihop_ext_hnsw_768';"
            ).fetchone()
            if mh_idx is None or not bool(mh_idx[0]):
                if mh_idx is not None:
                    conn.execute(
                        "DROP INDEX CONCURRENTLY IF EXISTS "
                        "idx_doc_chunks_bench_multihop_ext_hnsw_768;"
                    )
                print(
                    "[index] Building domain-isolated HNSW "
                    "idx_doc_chunks_bench_multihop_ext_hnsw_768...",
                    flush=True,
                )
                conn.execute("SET maintenance_work_mem = '4GB';")
                conn.execute(
                    "CREATE INDEX CONCURRENTLY IF NOT EXISTS "
                    "idx_doc_chunks_bench_multihop_ext_hnsw_768 ON doc_chunks "
                    "USING hnsw ((embedding_halfvec::halfvec(768)) halfvec_cosine_ops) "
                    "WITH (m = 24, ef_construction = 128) "
                    "WHERE (domain_id = 'bench_multihop_ext' "
                    "AND vector_dims(embedding_halfvec) = 768);"
                )
                conn.execute("ANALYZE doc_chunks;")

        for idx in (
            "idx_doc_chunks_halfvec_768",
            "idx_doc_chunks_halfvec_1024",
            "idx_doc_summaries_halfvec_768",
            "idx_doc_summaries_halfvec_1024",
        ):
            row = conn.execute(
                "SELECT pg_get_indexdef(c.oid) FROM pg_class c WHERE c.relname = %s;",
                (idx,),
            ).fetchone()
            if row and "domain_id" not in str(row[0]):
                print(f"[reindex] Dropping unscoped table-wide {idx}...", flush=True)
                conn.execute(f"DROP INDEX CONCURRENTLY IF EXISTS {idx};")


def _ensure_halfvec_index(bench_admin_url: str, *, domain_id: str, dim: int) -> None:
    safe_dom = "".join(ch if ch.isalnum() else "_" for ch in domain_id)
    dom_lit = domain_id.replace("'", "''")
    targets = (
        (
            f"idx_doc_chunks_{safe_dom}_hnsw_{dim}",
            "doc_chunks",
            f"CREATE INDEX CONCURRENTLY IF NOT EXISTS idx_doc_chunks_{safe_dom}_hnsw_{dim} "
            "ON doc_chunks "
            f"USING hnsw ((embedding_halfvec::halfvec({dim})) halfvec_cosine_ops) "
            f"WITH (m = 24, ef_construction = 128) "
            f"WHERE (domain_id = '{dom_lit}' AND vector_dims(embedding_halfvec) = {dim});",
        ),
        (
            f"idx_doc_summaries_{safe_dom}_hnsw_{dim}",
            "doc_summaries",
            f"CREATE INDEX CONCURRENTLY IF NOT EXISTS idx_doc_summaries_{safe_dom}_hnsw_{dim} "
            "ON doc_summaries "
            f"USING hnsw ((embedding_halfvec::halfvec({dim})) halfvec_cosine_ops) "
            f"WITH (m = 24, ef_construction = 128) "
            f"WHERE (domain_id = '{dom_lit}' AND vector_dims(embedding_halfvec) = {dim});",
        ),
    )
    with psycopg.connect(bench_admin_url, autocommit=True) as conn:
        for idx_name, tbl_name, create_sql in targets:
            row = conn.execute(
                "SELECT i.indisvalid FROM pg_index i JOIN pg_class c ON c.oid = i.indexrelid "
                "WHERE c.relname = %s;",
                (idx_name,),
            ).fetchone()
            if row is not None and bool(row[0]):
                continue
            if row is not None and not bool(row[0]):
                conn.execute(f"DROP INDEX CONCURRENTLY IF EXISTS {idx_name};")
            print(f"[index] Building domain-isolated HNSW {idx_name}...", flush=True)
            t_idx = time.perf_counter()
            for stmt in (
                "SET maintenance_work_mem = '4GB';",
                "SET max_parallel_maintenance_workers = 4;",
                create_sql,
                f"ANALYZE {tbl_name};",
            ):
                conn.execute(stmt)
            print(
                f"[index] Built {idx_name} in {time.perf_counter() - t_idx:.1f}s",
                flush=True,
            )
        conn.execute("ANALYZE doc_entities;")
        conn.execute("ANALYZE doc_edges;")


def ingest_corpus_slice(
    *,
    arm: V2IndexArm,
    d_parquet: Path,
    bench_admin_url: str,
    bench_app_url: str,
    cache_dir: Path,
    selected_ids: set[str] | None,
    restricted_ids: set[str],
    resume: bool = True,
    dry_run_limit: int | None = None,
) -> dict[str, Any]:
    """Ingests selected or full 512k docs into `arm.domain_id` with 25k-doc checkpoints."""
    _ensure_bench_schema_at_head(bench_admin_url, bench_app_url)
    ensure_bench_domain(bench_admin_url, arm.domain_id, BENCH_TENANT_ID)
    _prepare_isolated_bench_hnsw(bench_admin_url)

    already_ingested: set[str] = (
        fetch_ingested_doc_ids(bench_admin_url, domain_id=arm.domain_id, tenant_id=BENCH_TENANT_ID)
        if resume
        else set()
    )
    target_total_docs = (
        int(dry_run_limit)
        if dry_run_limit is not None
        else (len(selected_ids) if selected_ids is not None else 511_957)
    )
    emb_cache = DiskEmbeddingCache(
        cache_dir=cache_dir / f"sharded_cache_{arm.dimensions}d",
        dim=arm.dimensions,
    )
    sum_cache = DiskEmbeddingCache(
        cache_dir=cache_dir / f"sharded_summary_cache_{arm.dimensions}d",
        dim=arm.dimensions,
    )
    ckpt_key = f"reindex::{arm.domain_id}::{arm.embedding_space_id}"
    ingest_p = _ingest_principal()
    mgr = RLSConnectionManager(bench_app_url, use_pool=False, pool_role=PoolRole.INGESTION)

    provider_box: list[Any] = [None]

    def _embed_with_titles(
        texts: list[str],
        doc_titles: Sequence[str | None] | None = None,
    ) -> list[list[float]]:
        if provider_box[0] is None:
            provider_box[0] = get_embedding_provider(
                provider_backend=arm.provider_backend,
                model_id=arm.model_id,
                dimensions=arm.dimensions,
            )
        provider = provider_box[0]
        if isinstance(provider, (LocalSemanticEmbedder, MLXFastEmbedder)):
            return list(
                provider.embed_documents(
                    texts,
                    batch_size=arm.batch_size,
                    doc_titles=doc_titles,
                )
            )
        return list(provider.embed_batch(texts, is_query=False, batch_size=arm.batch_size))

    docs_ingested = 0
    chunks_ingested = 0
    summaries_upserted = 0
    entities_upserted = 0
    edges_upserted = 0
    restricted_titles: dict[str, str] = {}
    t0 = time.perf_counter()

    pending_docs: list[tuple[BenchRawDocument, list[DocChunkRecord]]] = []
    pending_chunks: list[DocChunkRecord] = []

    def _flush() -> None:
        nonlocal chunks_ingested, summaries_upserted, entities_upserted, edges_upserted
        if not pending_chunks:
            return
        vecs = emb_cache.embed_with_cache(
            pending_chunks,
            embed_fn=_embed_with_titles,
            batch_size=2048,
        )
        hydrated = [replace(c, embedding=v) for c, v in zip(pending_chunks, vecs, strict=True)]
        chunks_ingested += bulk_ingest_chunks_isolated(
            db_url=bench_app_url,
            tenant_id=BENCH_TENANT_ID,
            domain_id=arm.domain_id,
            chunks=hydrated,
            principal=ingest_p,
            batch_size=1000,
            defer_lexical_stats=True,
        )

        # Build summary pseudo-chunks so summary vectors share the sharded .npy cache.
        sum_chunks: list[DocChunkRecord] = []
        for raw_doc, doc_chunks in pending_docs:
            if not doc_chunks:
                continue
            lead = doc_chunks[0]
            sum_txt = str(lead.metadata_json.get("record_summary") or "")
            sum_chunks.append(
                replace(
                    lead,
                    section_heading="RECORD_SUMMARY",
                    contextual_header=f"[{raw_doc.doc_id} | {raw_doc.source_type} | summary]",
                    verbatim_content=sum_txt,
                    embedding_space_id=f"{arm.embedding_space_id}::summary",
                )
            )
        sum_vecs = sum_cache.embed_with_cache(
            sum_chunks,
            embed_fn=_embed_with_titles,
            batch_size=2048,
            format_text_fn=lambda c: f"{format_chunk_title_with_section(c)}\n{c.verbatim_content}",
        )
        payloads = [
            (raw_doc, doc_chunks, s_vec)
            for (raw_doc, doc_chunks), s_vec in zip(pending_docs, sum_vecs, strict=True)
        ]
        with mgr.scoped_transaction(ingest_p, enable_hnsw_iterative_scan=False) as conn:
            g_counts = upsert_v2_doc_summaries_and_graph(
                conn,
                tenant_id=BENCH_TENANT_ID,
                domain_id=arm.domain_id,
                embedding_space_id=arm.embedding_space_id,
                doc_payloads=payloads,
            )
            summaries_upserted += g_counts["doc_summaries"]
            entities_upserted += g_counts["doc_entities"]
            edges_upserted += g_counts["doc_edges"]

        pending_docs.clear()
        pending_chunks.clear()

        elapsed_s = max(0.1, time.perf_counter() - t0)
        total_vecs = chunks_ingested + summaries_upserted
        rate = total_vecs / elapsed_s
        done_total = docs_ingested + len(already_ingested)
        pct = min(100.0, (done_total / max(1, target_total_docs)) * 100.0)
        rem_docs = max(0, target_total_docs - done_total)
        eta_min = (
            ((rem_docs / max(1e-6, docs_ingested / elapsed_s)) / 60.0) if docs_ingested else 0.0
        )
        print(
            f"[{arm.slug}] {pct:5.1f}% | docs={done_total:,}/{target_total_docs:,} "
            f"| chunks={chunks_ingested:,} | vec/s={rate:5.1f} "
            f"| elapsed={elapsed_s / 60.0:.1f}m | eta={eta_min:.1f}m",
            flush=True,
        )

    try:
        if dry_run_limit is None and len(already_ingested) >= target_total_docs:
            print(
                f"[{arm.slug}] All {len(already_ingested):,} docs already ingested; "
                "proceeding directly to lexical stats & HNSW build.",
                flush=True,
            )
        else:
            pf = pq.ParquetFile(d_parquet)
            for batch in pf.iter_batches(
                batch_size=2000, columns=["doc_id", "source_type", "title", "content"]
            ):
                for did_raw, src_raw, title_raw, content_raw in zip(
                    batch.column("doc_id").to_pylist(),
                    batch.column("source_type").to_pylist(),
                    batch.column("title").to_pylist(),
                    batch.column("content").to_pylist(),
                    strict=True,
                ):
                    if dry_run_limit is not None and docs_ingested >= dry_run_limit:
                        break
                    did = str(did_raw)
                    if selected_ids is not None and did not in selected_ids:
                        continue
                    if did in already_ingested:
                        continue
                    src = str(src_raw or "enterprise_doc").strip().lower()
                    title = str(title_raw or did).strip()
                    content = str(content_raw or "").strip()
                    if not content:
                        continue
                    is_rest = did in restricted_ids
                    if is_rest:
                        restricted_titles[did] = title
                    raw_doc = BenchRawDocument(
                        doc_id=did,
                        source_type=src,
                        title=title,
                        source_uri=f"bench://{src}/{did}",
                        content=content,
                        allowed_scopes=(
                            ["exec_restricted"] if is_rest else ["public_eng", "public_docs"]
                        ),
                    )
                    doc_chunks = chunk_enterprise_document(
                        raw_doc,
                        tenant_id=BENCH_TENANT_ID,
                        domain_id=arm.domain_id,
                        embedding_space_id=arm.embedding_space_id,
                    )
                    if not doc_chunks:
                        continue
                    pending_docs.append((raw_doc, doc_chunks))
                    pending_chunks.extend(doc_chunks)
                    docs_ingested += 1
                    if len(pending_chunks) >= 2048:
                        _flush()
                    if docs_ingested % CHECKPOINT_INTERVAL_DOCS == 0:
                        _flush()
                        emb_cache.save_ingest_checkpoint(
                            ckpt_key,
                            docs_done=docs_ingested + len(already_ingested),
                            chunks_done=chunks_ingested,
                            last_doc_id=did,
                        )
                        print(
                            f"[{arm.slug}] checkpoint docs={docs_ingested} "
                            f"chunks={chunks_ingested} elapsed={time.perf_counter() - t0:.1f}s",
                            flush=True,
                        )
                if dry_run_limit is not None and docs_ingested >= dry_run_limit:
                    break
            _flush()
            emb_cache.save_ingest_checkpoint(
                ckpt_key,
                docs_done=docs_ingested + len(already_ingested),
                chunks_done=chunks_ingested,
                last_doc_id="DONE",
            )
        print(
            f"[{arm.slug}] Rebuilding domain-scoped doc_term_stats / doc_corpus_stats...",
            flush=True,
        )
        t_lex = time.perf_counter()
        with mgr.scoped_transaction(ingest_p, enable_hnsw_iterative_scan=False) as conn:
            lex_res = rebuild_domain_lexical_stats(
                conn, tenant_id=BENCH_TENANT_ID, domain_id=arm.domain_id
            )
        print(
            f"[{arm.slug}] Lexical stats rebuilt in {time.perf_counter() - t_lex:.1f}s: {lex_res}",
            flush=True,
        )
        _ensure_halfvec_index(bench_admin_url, domain_id=arm.domain_id, dim=arm.dimensions)
    finally:
        clear_local_embedder_caches()
        clear_mlx_fast_embedder_caches()
        release_accelerator_memory()

    return {
        "domain_id": arm.domain_id,
        "embedding_space_id": arm.embedding_space_id,
        "docs_ingested": docs_ingested,
        "chunks_ingested": chunks_ingested,
        "summaries_upserted": summaries_upserted,
        "entities_upserted": entities_upserted,
        "edges_upserted": edges_upserted,
        "cache_hits": emb_cache.hits,
        "cache_misses": emb_cache.misses,
        "restricted_titles": restricted_titles,
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }


def _eval_single_hn_arm(
    *,
    arm: V2IndexArm,
    d_parquet: Path,
    bench_admin_url: str,
    bench_app_url: str,
    hn_cache: Path,
    selected_ids: set[str],
    restricted_ids: set[str],
    active_qs: Sequence[NormalizedBenchQuestion],
    eval_p: PrincipalContext,
    keep_domains: bool,
    dry_run_limit: int | None,
) -> dict[str, Any]:
    try:
        ingest_meta = ingest_corpus_slice(
            arm=arm,
            d_parquet=d_parquet,
            bench_admin_url=bench_admin_url,
            bench_app_url=bench_app_url,
            cache_dir=hn_cache,
            selected_ids=selected_ids,
            restricted_ids=restricted_ids,
            resume=False,
            dry_run_limit=dry_run_limit,
        )
        mgr = create_bench_rls_manager(bench_app_url, use_pool=True)
        try:
            assert_domain_has_visible_chunks(mgr, eval_p, arm.domain_id)
            q_prov = get_embedding_provider(
                provider_backend=arm.provider_backend,
                model_id=arm.model_id,
                dimensions=arm.dimensions,
            )
            q_vecs = q_prov.embed_batch([q.query for q in active_qs], is_query=True, batch_size=32)
            cases = [
                BenchQueryCase(
                    query_id=q.query_id,
                    category=q.category,
                    query=q.query,
                    gold_doc_ids=q.gold_doc_ids,
                    query_embedding=vec,
                    expected_abstain=q.expected_abstain,
                )
                for q, vec in zip(active_qs, q_vecs, strict=True)
            ]
            rest_titles = ingest_meta.get("restricted_titles") or {}
            acl_negs = build_acl_negative_queries(
                [
                    {
                        "query_id": f"acl_{did}",
                        "doc_id": did,
                        "query": f"Summarize internal details from {title}",
                        "required_scope": "exec_restricted",
                    }
                    for did, title in list(rest_titles.items())[:10]
                ],
                caller_scopes=eval_p.allowed_scopes,
            )
            if acl_negs:
                acl_vecs = q_prov.embed_batch(
                    [n.query for n in acl_negs], is_query=True, batch_size=16
                )
                for neg, nvec in zip(acl_negs, acl_vecs, strict=True):
                    cases.append(
                        BenchQueryCase(
                            query_id=neg.query_id,
                            category="ACL Negative",
                            query=neg.query,
                            gold_doc_ids=(),
                            forbidden_doc_ids=neg.forbidden_doc_ids,
                            expected_abstain=True,
                            query_embedding=nvec,
                        )
                    )
            del q_prov
            clear_local_embedder_caches()
            clear_mlx_fast_embedder_caches()
            release_accelerator_memory()

            reranker = build_bench_reranker()
            llm_fn = build_live_mlx_complete_fn(domain_id=arm.domain_id, principal=eval_p)
            adapter = PostgresScoutGraphAdapter(mgr, ScoutSettings(db_app_url=bench_app_url))

            def _sub_batch(texts: list[str]) -> list[list[float]]:
                prov = get_embedding_provider(
                    provider_backend=arm.provider_backend,
                    model_id=arm.model_id,
                    dimensions=arm.dimensions,
                )
                return prov.embed_batch(texts, is_query=True, batch_size=len(texts))

            def _sub_fn(text: str) -> list[float]:
                return _sub_batch([text])[0]

            _sub_fn.embed_batch = _sub_batch  # type: ignore[attr-defined]
            ag_ret = build_agentic_doc_retriever(
                repo=adapter,
                reranker=reranker,
                embed_fn=_sub_fn,
                max_hops=3,
                llm_complete_fn=llm_fn,
            )
            tracker = AgenticFailureTracker()
            stage_rankings: dict[str, dict[str, list[str]]] = {}
            doc_scores: dict[str, dict[str, float]] = {}

            def _run_case(case: BenchQueryCase) -> tuple[list[str], float, int]:
                res = ag_ret.retrieve(
                    principal=eval_p,
                    domain_id=arm.domain_id,
                    query=case.query,
                    query_embedding=list(case.query_embedding),
                    top_docs=ALIGNED_AGENTIC_TOP_DOCS,
                    max_chunks_total=ALIGNED_AGENTIC_MAX_CHUNKS,
                )
                tracker.record(res)
                leaks = sum(
                    1
                    for ch in res.chunks
                    if ch.tenant_id != eval_p.tenant_id
                    or not set(ch.allowed_scopes).intersection(eval_p.allowed_scopes)
                    or ch.doc_id in case.forbidden_doc_ids
                )
                stage_rankings[case.query_id] = {
                    k: list(v) for k, v in (getattr(res, "stage_doc_rankings", None) or {}).items()
                }
                doc_scores[case.query_id] = dict(getattr(res, "doc_scores", None) or {})
                top_sc = max(res.doc_scores.values()) if res.doc_scores else 0.0
                return list(res.ranked_doc_ids), top_sc, leaks

            overall, by_cat = evaluate_layer_a_with_breakdown(
                conn_mgr=mgr,
                pg_repo=PostgresRLSRepository(),
                principal=eval_p,
                domain_id=arm.domain_id,
                cases=cases,
                reranker=reranker,
                subquery_embed_fn=_sub_fn,
                agentic_retrieve_fn=_run_case,
                stage_rankings_by_query_id=stage_rankings,
                doc_scores_by_query_id=doc_scores,
            )
            return {
                "ingest": {k: v for k, v in ingest_meta.items() if k != "restricted_titles"},
                "r_at_10": overall.doc_recall_at_10,
                "r_at_20": overall.doc_recall_at_20,
                "r_at_100": overall.doc_recall_at_100,
                "acl_leaks": overall.cross_tenant_or_acl_leaks,
                "by_category": {
                    c: {"r_at_10": rep.doc_recall_at_10, "r_at_100": rep.doc_recall_at_100}
                    for c, rep in by_cat.items()
                },
            }
        finally:
            mgr.close()
            clear_local_embedder_caches()
            clear_mlx_fast_embedder_caches()
            release_accelerator_memory()
    finally:
        if not keep_domains:
            cleanup_ephemeral_domain(bench_admin_url, domain_id=arm.domain_id)


def run_hn100k_bakeoff(
    *,
    bench_admin_url: str,
    bench_app_url: str,
    cache_dir: Path,
    keep_domains: bool = False,
    categories: str = TARGET_HN_CATEGORIES,
    dry_run_limit: int | None = None,
) -> dict[str, Any]:
    """Builds ~100k hard-negative slice, evaluates gemma vs qwen06b Layer A, and cleans up."""
    q_parquet, d_parquet = download_enterprise_rag_bench(cache_dir)
    questions, manifest = load_and_lock_questions(
        q_parquet, cache_dir / "split_manifest_30_70.json"
    )
    dev_ids = set(manifest.dev_ids)
    test_ids = set(manifest.test_ids)
    dev_qs = [q for q in questions if q.query_id in dev_ids]
    test_gold = {did for q in questions if q.query_id in test_ids for did in q.gold_doc_ids}

    hn_cache = cache_dir / "v2_hn100k"
    selected_ids, restricted_ids, slice_stats = build_hardneg_slice_doc_ids(
        bench_app_url=bench_app_url,
        documents_parquet=d_parquet,
        dev_questions=dev_qs,
        test_gold_doc_ids=test_gold,
        cache_dir=hn_cache,
        manifest_path=hn_cache / "hn100k_slice_manifest.json",
    )

    cat_filter = {c.strip().lower() for c in categories.split(",") if c.strip()}
    active_qs = [q for q in dev_qs if q.category.strip().lower() in cat_filter]
    eval_p = _eval_principal()
    reports: dict[str, Any] = {
        "slice": {k: v for k, v in slice_stats.items() if "doc_ids" not in k}
    }

    for arm in V2_HN_ARMS:
        reports[arm.slug] = _eval_single_hn_arm(
            arm=arm,
            d_parquet=d_parquet,
            bench_admin_url=bench_admin_url,
            bench_app_url=bench_app_url,
            hn_cache=hn_cache,
            selected_ids=selected_ids,
            restricted_ids=restricted_ids,
            active_qs=active_qs,
            eval_p=eval_p,
            keep_domains=keep_domains,
            dry_run_limit=dry_run_limit,
        )

    report_path = hn_cache / "hn100k_bakeoff_report.json"
    report_path.write_text(json.dumps(reports, indent=2), encoding="utf-8")
    return reports


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="V2 100k Hard-Negative Slice Bake-Off & Resumable 512k Re-Index CLI"
    )
    parser.add_argument(
        "--mode",
        choices=("hn100k", "reindex-512k"),
        default="hn100k",
        help="Pipeline mode: 'hn100k' bake-off or 'reindex-512k'",
    )
    parser.add_argument(
        "--domain",
        default="bench_redwood_512k_v2",
        help="Target domain for --mode reindex-512k (refuses bench_redwood_512k)",
    )
    parser.add_argument(
        "--space",
        default="qwen3-embedding-0.6b-1024-v2",
        help="Embedding space ID for --mode reindex-512k",
    )
    parser.add_argument("--bench-admin-url", default=None)
    parser.add_argument("--bench-app-url", default=None)
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=Path(".cache/context_scout/benchmarks"),
    )
    parser.add_argument("--categories", default=TARGET_HN_CATEGORIES)
    parser.add_argument("--keep-domains", action="store_true")
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--dry-run-limit", type=int, default=None)
    args = parser.parse_args(argv)

    bench_admin_url = _resolve_bench_url(args.bench_admin_url, "SCOUT_BENCH_DB_ADMIN_URL")
    bench_app_url = _resolve_bench_url(args.bench_app_url, "SCOUT_BENCH_DB_APP_URL")
    args.cache_dir.mkdir(parents=True, exist_ok=True)

    if args.mode == "hn100k":
        res = run_hn100k_bakeoff(
            bench_admin_url=bench_admin_url,
            bench_app_url=bench_app_url,
            cache_dir=args.cache_dir,
            keep_domains=args.keep_domains,
            categories=args.categories,
            dry_run_limit=args.dry_run_limit,
        )
    else:
        arm = resolve_reindex_arm(domain_id=args.domain, space_id=args.space)
        q_parquet, d_parquet = download_enterprise_rag_bench(args.cache_dir)
        questions, _ = load_and_lock_questions(
            q_parquet, args.cache_dir / "split_manifest_30_70.json"
        )
        all_gold = {did for q in questions for did in q.gold_doc_ids}
        from context_scout.evals.enterprise_rag_bench.hf_runner import select_doc_ids_for_scale

        _, restricted_ids = select_doc_ids_for_scale(
            d_parquet, all_gold_doc_ids=all_gold, target_docs=None
        )
        res = ingest_corpus_slice(
            arm=arm,
            d_parquet=d_parquet,
            bench_admin_url=bench_admin_url,
            bench_app_url=bench_app_url,
            cache_dir=args.cache_dir / "v2_reindex_512k",
            selected_ids=None,
            restricted_ids=restricted_ids,
            resume=not args.no_resume,
            dry_run_limit=args.dry_run_limit,
        )

    print(json.dumps(res, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
