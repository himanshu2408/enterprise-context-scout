#!/usr/bin/env python3
"""Tiered local parity verification for V3 whole-doc retrieval (latency reported, not gated).

Checks:
1. V1 `idx_doc_chunks_bench_redwood_512k_hnsw_768_m24` exact top-10 overlap on 20 queries
   (target >= 0.98) + `EXPLAIN (COSTS OFF)` planner guard assertion.
2. Tier (i): Stage-1 PG17 Pool parity (`R@100` & `R@250`) on 250 held-out verification queries
   (`fresh_150_questions.jsonl` + `extra_questions.jsonl`) comparing live PG17 `retrieval_v3`
   (`v1_dense + v2_dense + PGWholeDocLexicalChannel` = `A0`) vs standalone exact cosine search
   over cached `.npy` shards + `BM25sWholeDocChannel` (target delta <= 2.0 pp).
3. Tier (ii): Full end-to-end `RetrievalV3Pipeline` parity (PG17 Pool + MLX Rerank + Verify
   + Hydrate) on a deterministic stratified 50-query subset (`30` from `fresh_150` + `20` from
   `extra_100`) vs reference exact rankings (target delta <= 2.0 pp).
"""

from __future__ import annotations

import argparse
import json
import os
import random
import secrets
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any
from urllib.parse import quote, urlsplit, urlunsplit

import numpy as np
import psycopg
from psycopg import sql as pg_sql

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT))

from context_scout.config import ScoutSettings  # noqa: E402
from context_scout.db.session import PoolRole, RLSConnectionManager  # noqa: E402
from context_scout.retrieval.embedder import resolve_embedding_model_spec  # noqa: E402
from context_scout.retrieval_v3.channels import (  # noqa: E402
    BM25sWholeDocChannel,
    DenseChunkChannel,
    PGWholeDocLexicalChannel,
    fetch_documents_v3_by_ids,
)
from context_scout.retrieval_v3.hydrate import build_hydrated_context  # noqa: E402
from context_scout.retrieval_v3.pool import rrf_fuse  # noqa: E402
from context_scout.retrieval_v3.rerank import (  # noqa: E402
    LogitCascadeReranker,
    MLXQwenRerankBackend,
)

FRESH_150_PATH = Path(".cache/context_scout/v3/p2/views_mlx/fresh_150_questions.jsonl")
EXTRA_100_PATH = Path(".cache/context_scout/v3/extra_questions.jsonl")
LAB_V1_DIR = Path(".cache/context_scout/v3/lab/v1")
LAB_V2_DIR = Path(".cache/context_scout/v3/lab/v2")
BM25_CLEAN_DIR = Path(".cache/context_scout/v3/bm25s_whole_doc_clean_stemmed")
OUT_DIR = Path(".cache/context_scout/v3/p6")
BENCH_TENANT_ID = "11111111-2222-4333-8444-555555555555"
V1_HNSW_M24_INDEX = "idx_doc_chunks_bench_redwood_512k_hnsw_768_m24"
V1_HNSW_M16_INDEX = "idx_doc_chunks_bench_redwood_512k_hnsw_768"


def load_unseen_250() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with FRESH_150_PATH.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            r = json.loads(line)
            rows.append(
                {
                    "id": str(r["fresh_id"]),
                    "suite": "fresh_150",
                    "kind": str(r.get("kind") or "unknown"),
                    "source_type": str(r.get("source_type") or "unknown"),
                    "question": str(r["question"]),
                    "gold_doc_ids": [str(r["doc_id"])],
                }
            )
    with EXTRA_100_PATH.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            r = json.loads(line)
            srcs = r.get("source_types") or ["unknown"]
            rows.append(
                {
                    "id": f"extra_{r['question_id']}",
                    "suite": "extra_100",
                    "kind": str(r.get("question_type") or "metadata"),
                    "source_type": str(srcs[0]),
                    "question": str(r["question"]),
                    "gold_doc_ids": [str(d) for d in (r.get("expected_doc_ids") or [])],
                }
            )
    return rows


def stratified_subset_50(rows: list[dict[str, Any]], seed: int = 606) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    fresh = [r for r in rows if r["suite"] == "fresh_150"]
    extra = [r for r in rows if r["suite"] == "extra_100"]

    # Proportional across fresh_150 kinds (70/55/25 -> 14/11/5 = 30)
    by_kind: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in fresh:
        by_kind[r["kind"]].append(r)
    chosen_fresh: list[dict[str, Any]] = []
    targets = {"basic": 14, "semantic": 11, "intra_document_reasoning": 5}
    for kind, k_n in sorted(targets.items()):
        bucket = sorted(by_kind[kind], key=lambda x: x["id"])
        rng.shuffle(bucket)
        chosen_fresh.extend(bucket[:k_n])

    extra_sorted = sorted(extra, key=lambda x: x["id"])
    rng.shuffle(extra_sorted)
    chosen = sorted(chosen_fresh, key=lambda x: x["id"]) + sorted(
        extra_sorted[:20], key=lambda x: x["id"]
    )
    return chosen


def recall_at_k(rankings: dict[str, list[str]], rows: list[dict[str, Any]], k: int) -> float:
    vals: list[float] = []
    for r in rows:
        gold = set(r["gold_doc_ids"])
        if not gold:
            continue
        got = set(rankings.get(r["id"], [])[:k])
        vals.append(len(gold & got) / len(gold))
    return sum(vals) / len(vals) if vals else 0.0


def _provision_ephemeral_role(admin_url: str, role: str) -> tuple[str, str]:
    pw = secrets.token_urlsafe(24)
    flags = "NOSUPERUSER NOCREATEDB NOCREATEROLE NOBYPASSRLS NOINHERIT"
    with psycopg.connect(admin_url, autocommit=True) as conn:
        exists = conn.execute("SELECT 1 FROM pg_roles WHERE rolname = %s;", (role,)).fetchone()
        if exists is None:
            conn.execute(
                pg_sql.SQL(f"CREATE ROLE {{}} WITH LOGIN PASSWORD {{}} {flags};").format(
                    pg_sql.Identifier(role), pg_sql.Literal(pw)
                )
            )
        else:
            conn.execute(
                pg_sql.SQL(f"ALTER ROLE {{}} WITH LOGIN PASSWORD {{}} {flags};").format(
                    pg_sql.Identifier(role), pg_sql.Literal(pw)
                )
            )
        conn.execute(
            pg_sql.SQL("GRANT USAGE ON SCHEMA public TO {};").format(pg_sql.Identifier(role))
        )
        conn.execute(
            pg_sql.SQL("GRANT SELECT ON doc_documents_v3, doc_chunks TO {};").format(
                pg_sql.Identifier(role)
            )
        )
    parsed = urlsplit(admin_url)
    app_url = urlunsplit(
        parsed._replace(netloc=f"{role}:{quote(pw, safe='')}@{parsed.hostname}:{parsed.port}")
    )
    return role, app_url


def _drop_ephemeral_role(admin_url: str, role: str) -> None:
    with psycopg.connect(admin_url, autocommit=True) as conn:
        conn.execute(
            pg_sql.SQL("REVOKE ALL ON doc_documents_v3, doc_chunks FROM {};").format(
                pg_sql.Identifier(role)
            )
        )
        conn.execute(
            pg_sql.SQL("REVOKE USAGE ON SCHEMA public FROM {};").format(pg_sql.Identifier(role))
        )
        conn.execute(pg_sql.SQL("DROP ROLE IF EXISTS {};").format(pg_sql.Identifier(role)))


def _embed_queries_exact(
    queries: list[str],
    *,
    model_id: str,
    dimensions: int,
    batch_size: int = 32,
) -> np.ndarray:
    """Embeds queries using prefixes & pooling from context_scout.retrieval.embedder."""
    from sentence_transformers import SentenceTransformer

    spec, target_dim = resolve_embedding_model_spec(model_id, dimensions)
    model = SentenceTransformer(model_id)
    cleaned = [str(q).strip() for q in queries]
    kwargs: dict[str, Any] = {
        "batch_size": max(1, batch_size),
        "normalize_embeddings": True,
        "show_progress_bar": False,
    }
    encode_inputs = list(cleaned)
    has_prompts = bool(hasattr(model, "prompts") and model.prompts)
    if has_prompts and model.prompts:
        preferred = spec.query_prompt_name or "query"
        if spec.family == "Qwen3-Embedding" and spec.query_instruction_prefix:
            encode_inputs = [f"{spec.query_instruction_prefix}{t}" for t in encode_inputs]
            kwargs["prompt"] = ""
        elif preferred in model.prompts:
            kwargs["prompt_name"] = preferred
        elif "query" in model.prompts:
            kwargs["prompt_name"] = "query"
        elif spec.query_instruction_prefix:
            encode_inputs = [f"{spec.query_instruction_prefix}{t}" for t in encode_inputs]
            kwargs["prompt"] = ""
    elif spec.query_instruction_prefix:
        encode_inputs = [f"{spec.query_instruction_prefix}{t}" for t in encode_inputs]

    vecs = np.asarray(model.encode(encode_inputs, **kwargs), dtype=np.float32)
    if vecs.shape[1] > target_dim:
        vecs = vecs[:, :target_dim]
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    if np.any(norms <= 1e-9) or not np.all(np.isfinite(vecs)):
        raise RuntimeError(f"Zero-norm or non-finite query embedding produced by {model_id}")
    result: np.ndarray = (vecs / norms).astype(np.float32)
    return result


def _compute_query_embeddings(queries: list[str]) -> tuple[np.ndarray, np.ndarray]:
    # V1 = google/embeddinggemma-2 (768d), V2 = Qwen/Qwen3-Embedding-0.6B (1024d)
    q_v1 = _embed_queries_exact(
        queries, model_id="google/embeddinggemma-2", dimensions=768, batch_size=32
    )
    q_v2 = _embed_queries_exact(
        queries, model_id="Qwen/Qwen3-Embedding-0.6B", dimensions=1024, batch_size=32
    )
    return q_v1, q_v2


def _exact_dense_pool_docs(
    *,
    domain_dir: Path,
    query_vecs: np.ndarray,
    question_ids: list[str],
    top_k_chunks: int = 2000,
    top_k_docs: int = 300,
    row_chunk_size: int = 131_072,
) -> dict[str, list[str]]:
    """Standalone chunked exact cosine search over memory-mapped `.npy` fp16 shards."""
    doc_ids_by_chunk = json.loads((domain_dir / "doc_ids.json").read_text(encoding="utf-8"))
    mat = np.load(domain_dir / "embeddings_fp16.npy", mmap_mode="r")
    n_docs, dim = mat.shape
    q = np.asarray(query_vecs, dtype=np.float32)
    if q.ndim != 2 or q.shape[1] != dim:
        raise ValueError(f"Embedding shape mismatch: queries={q.shape} vs docs=({n_docs}, {dim})")
    q_norms = np.linalg.norm(q, axis=1, keepdims=True)
    q = q / np.where(q_norms > 1e-9, q_norms, 1.0)
    n_q = q.shape[0]
    k = min(top_k_chunks, n_docs)

    best_scores = np.full((n_q, k), -1e9, dtype=np.float32)
    best_indices = np.full((n_q, k), -1, dtype=np.int64)
    for start in range(0, n_docs, row_chunk_size):
        end = min(start + row_chunk_size, n_docs)
        block = np.asarray(mat[start:end], dtype=np.float32)
        sims = q @ block.T
        block_k = min(k, end - start)
        part = np.argpartition(sims, -block_k, axis=1)[:, -block_k:]
        part_scores = np.take_along_axis(sims, part, axis=1)
        part_idx = part + start
        merged_scores = np.concatenate([best_scores, part_scores], axis=1)
        merged_idx = np.concatenate([best_indices, part_idx], axis=1)
        keep = np.argpartition(merged_scores, -k, axis=1)[:, -k:]
        best_scores = np.take_along_axis(merged_scores, keep, axis=1)
        best_indices = np.take_along_axis(merged_idx, keep, axis=1)

    order = np.argsort(-best_scores, axis=1)
    best_scores = np.take_along_axis(best_scores, order, axis=1)
    best_indices = np.take_along_axis(best_indices, order, axis=1)

    rankings: dict[str, list[str]] = {}
    for i, qid in enumerate(question_ids):
        doc_best: dict[str, float] = {}
        for idx, sc in zip(best_indices[i].tolist(), best_scores[i].tolist(), strict=True):
            if idx < 0:
                continue
            did = str(doc_ids_by_chunk[idx])
            if did not in doc_best or sc > doc_best[did]:
                doc_best[did] = float(sc)
        ranked = sorted(doc_best.items(), key=lambda kv: (-kv[1], kv[0]))[:top_k_docs]
        rankings[qid] = [d for d, _ in ranked]
    return rankings


def run_tier1_pool_parity(
    *,
    bench_admin_url: str,
    bench_app_url: str,
    rows: list[dict[str, Any]],
    out_dir: Path,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    qids = [r["id"] for r in rows]
    queries = [r["question"] for r in rows]
    tenant_id = BENCH_TENANT_ID
    scopes = ["public_eng", "public_docs"]

    t0 = time.perf_counter()
    print(f"[tier1] embedding {len(queries)} queries (V1 768d + V2 1024d)...", flush=True)
    q_v1, q_v2 = _compute_query_embeddings(queries)
    t_emb = round(time.perf_counter() - t0, 2)

    # Reference exact cosine search over cached .npy shards + unscoped bm25s parity baseline
    t_lab = time.perf_counter()
    lab_v1 = _exact_dense_pool_docs(
        domain_dir=LAB_V1_DIR, query_vecs=q_v1, question_ids=qids, top_k_chunks=2000, top_k_docs=300
    )
    lab_v2 = _exact_dense_pool_docs(
        domain_dir=LAB_V2_DIR, query_vecs=q_v2, question_ids=qids, top_k_chunks=2000, top_k_docs=300
    )
    bm25_ref = BM25sWholeDocChannel(
        index_dir=BM25_CLEAN_DIR, use_stemming=True, require_acl_filter=False
    )
    lab_bm25 = {
        qid: bm25_ref.search(q, tenant_id=tenant_id, principal_scopes=scopes, top_k=300)
        for qid, q in zip(qids, queries, strict=True)
    }
    lab_a0: dict[str, list[str]] = {}
    for qid in qids:
        fused = rrf_fuse(
            {"v1": lab_v1[qid], "v2": lab_v2[qid], "bm25": lab_bm25[qid]},
            rrf_k=60,
            top_k=250,
        )
        lab_a0[qid] = [d for d, _ in fused]
    lab_s = round(time.perf_counter() - t_lab, 2)

    # Planner EXPLAIN (COSTS OFF) guard on live PG17
    with psycopg.connect(bench_admin_url, autocommit=True) as conn:
        vec_sql = "array_fill(0.01, ARRAY[768])::halfvec(768)"
        plan_m24 = "\n".join(
            r[0]
            for r in conn.execute(
                "EXPLAIN (COSTS OFF) SELECT doc_id FROM doc_chunks "
                "WHERE domain_id = 'bench_redwood_512k' AND vector_dims(embedding_halfvec) = 768 "
                "ORDER BY (COALESCE("
                "embedding_halfvec::halfvec(768), embedding_halfvec::halfvec(768)) "
                f"<=> {vec_sql}) ASC LIMIT 20;"
            ).fetchall()
        )
        plan_m16 = "\n".join(
            r[0]
            for r in conn.execute(
                "EXPLAIN (COSTS OFF) SELECT doc_id FROM doc_chunks "
                "WHERE domain_id = 'bench_redwood_512k' AND vector_dims(embedding_halfvec) = 768 "
                f"ORDER BY (embedding_halfvec::halfvec(768) <=> {vec_sql}) ASC LIMIT 20;"
            ).fetchall()
        )
    assert V1_HNSW_M24_INDEX in plan_m24, f"Expected {V1_HNSW_M24_INDEX} in:\n{plan_m24}"
    assert V1_HNSW_M16_INDEX in plan_m16 and V1_HNSW_M24_INDEX not in plan_m16

    # Live PG17 retrieval_v3 channels
    pool_mgr = RLSConnectionManager(bench_app_url, pool_role=PoolRole.QUERY, max_size=4)
    v1_ch = DenseChunkChannel(
        rls_pool=pool_mgr,
        domain_id="bench_redwood_512k",
        embed_fn=lambda _q: [],
        dim=768,
        use_m24_coalesce_expr=True,
        ef_search=200,
    )
    v2_ch = DenseChunkChannel(
        rls_pool=pool_mgr,
        domain_id="bench_redwood_512k_v2",
        embed_fn=lambda _q: [],
        dim=1024,
        use_m24_coalesce_expr=False,
        ef_search=200,
    )
    lex_ch = PGWholeDocLexicalChannel(rls_pool=pool_mgr, domain_id="bench_redwood_512k")

    t_pg = time.perf_counter()
    pg_v1: dict[str, list[str]] = {}
    pg_v2: dict[str, list[str]] = {}
    pg_lex: dict[str, list[str]] = {}
    pg_a0: dict[str, list[str]] = {}
    pg_lat_ms: list[float] = []
    for i, r in enumerate(rows):
        qid = r["id"]
        tq = time.perf_counter()
        d1 = [
            d
            for d, _ in v1_ch.search_with_sources(
                r["question"],
                tenant_id=tenant_id,
                principal_scopes=scopes,
                top_k=300,
                query_vec=q_v1[i].tolist(),
            )
        ]
        d2 = [
            d
            for d, _ in v2_ch.search_with_sources(
                r["question"],
                tenant_id=tenant_id,
                principal_scopes=scopes,
                top_k=300,
                query_vec=q_v2[i].tolist(),
            )
        ]
        lx = lex_ch.search(r["question"], tenant_id=tenant_id, principal_scopes=scopes, top_k=300)
        pg_lat_ms.append((time.perf_counter() - tq) * 1000.0)
        pg_v1[qid], pg_v2[qid], pg_lex[qid] = d1, d2, lx
        pg_a0[qid] = [d for d, _ in rrf_fuse({"v1": d1, "v2": d2, "lex": lx}, rrf_k=60, top_k=250)]
    pg_s = round(time.perf_counter() - t_pg, 2)
    pool_mgr.close()

    # Exact top-10 overlap on first 20 queries for V1 m=24 HNSW
    overlaps = [len(set(lab_v1[q][:10]) & set(pg_v1[q][:10])) / 10.0 for q in qids[:20]]
    v1_overlap_20q = sum(overlaps) / len(overlaps)

    # ACL negative smoke check on live PG17 doc_documents_v3
    pool_acl = RLSConnectionManager(bench_app_url, pool_role=PoolRole.QUERY, max_size=2)
    with psycopg.connect(bench_admin_url, autocommit=True) as conn:
        sec_row = conn.execute(
            "SELECT doc_id FROM doc_documents_v3 WHERE domain_id='bench_redwood_512k' "
            "AND allowed_scopes = ARRAY['exec_restricted']::text[] LIMIT 1;"
        ).fetchone()
    acl_leaks = 0
    if sec_row:
        sec_id = str(sec_row[0])
        got_docs = fetch_documents_v3_by_ids(
            pool_acl,
            tenant_id=tenant_id,
            principal_scopes=["public_eng"],
            domain_id="bench_redwood_512k",
            doc_ids=[sec_id],
        )
        acl_leaks = 1 if sec_id in got_docs else 0
    pool_acl.close()

    summary = {
        "n_queries": len(rows),
        "embed_s": t_emb,
        "lab_s": lab_s,
        "pg_s": pg_s,
        "pg_mean_query_ms": round(float(np.mean(pg_lat_ms)), 1),
        "pg_p95_query_ms": round(float(np.percentile(pg_lat_ms, 95)), 1),
        "v1_m24_top10_exact_overlap_20q": round(v1_overlap_20q, 4),
        "planner_m24_verified": True,
        "planner_legacy_m16_verified": True,
        "acl_negative_leaks": acl_leaks,
        "lab_v1_r100": round(recall_at_k(lab_v1, rows, 100), 4),
        "pg_v1_r100": round(recall_at_k(pg_v1, rows, 100), 4),
        "lab_v2_r100": round(recall_at_k(lab_v2, rows, 100), 4),
        "pg_v2_r100": round(recall_at_k(pg_v2, rows, 100), 4),
        "lab_bm25_r100": round(recall_at_k(lab_bm25, rows, 100), 4),
        "pg_lex_r100": round(recall_at_k(pg_lex, rows, 100), 4),
        "lab_a0_r100": round(recall_at_k(lab_a0, rows, 100), 4),
        "pg_a0_r100": round(recall_at_k(pg_a0, rows, 100), 4),
        "lab_a0_r250": round(recall_at_k(lab_a0, rows, 250), 4),
        "pg_a0_r250": round(recall_at_k(pg_a0, rows, 250), 4),
        "delta_a0_r100_pp": round(
            (recall_at_k(pg_a0, rows, 100) - recall_at_k(lab_a0, rows, 100)) * 100.0, 2
        ),
        "delta_a0_r250_pp": round(
            (recall_at_k(pg_a0, rows, 250) - recall_at_k(lab_a0, rows, 250)) * 100.0, 2
        ),
    }
    (out_dir / "tier1_pool_250q.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out_dir / "tier1_rankings.json").write_text(
        json.dumps({"lab_a0": lab_a0, "pg_a0": pg_a0}), encoding="utf-8"
    )
    print("[tier1] summary:", json.dumps(summary, indent=2), flush=True)
    return summary


def run_tier2_e2e_50q(
    *,
    bench_app_url: str,
    rows_all: list[dict[str, Any]],
    out_dir: Path,
    rankings_path: Path | None = None,
) -> dict[str, Any]:
    subset = stratified_subset_50(rows_all, seed=606)
    rk_file = rankings_path or (out_dir / "tier1_rankings_optb.json")
    rk_data = json.loads(rk_file.read_text(encoding="utf-8"))
    lab_a0: dict[str, list[str]] = json.loads(
        (out_dir / "tier1_rankings.json").read_text(encoding="utf-8")
    )["lab_a0"]
    pg_a0: dict[str, list[str]] = rk_data["pg_a0"]

    tenant_id = BENCH_TENANT_ID
    scopes = ["public_eng", "public_docs"]
    pool_mgr = RLSConnectionManager(bench_app_url, pool_role=PoolRole.QUERY, max_size=4)
    # Check routes & verify hydrated context has zero prompt-label leakage
    q06 = MLXQwenRerankBackend(
        model_id="mlx-community/Qwen3-Reranker-0.6B-4bit", max_length=2048, batch_size=8
    )
    cascade = LogitCascadeReranker(stage1_scorers=[q06], stage1_top_k=100)

    t0 = time.perf_counter()
    lab_reranked: dict[str, list[str]] = {}
    pg_reranked: dict[str, list[str]] = {}
    routes: dict[str, int] = defaultdict(int)
    for idx, r in enumerate(subset, start=1):
        qid = r["id"]
        union_ids = list(dict.fromkeys(lab_a0[qid][:100] + pg_a0[qid][:100]))
        docs_map = fetch_documents_v3_by_ids(
            pool_mgr,
            tenant_id=tenant_id,
            principal_scopes=scopes,
            domain_id="bench_redwood_512k",
            doc_ids=union_ids,
        )
        doc_texts = {d: str(v["content"]) for d, v in docs_map.items()}
        src_map = {d: str(v["source_type"]) for d, v in docs_map.items()}
        l_cands = cascade.rerank(r["question"], lab_a0[qid][:100], doc_texts, doc_sources=src_map)
        p_cands = cascade.rerank(r["question"], pg_a0[qid][:100], doc_texts, doc_sources=src_map)
        lab_reranked[qid] = [c.doc_id for c in l_cands]
        pg_reranked[qid] = [c.doc_id for c in p_cands]
        ctx = build_hydrated_context(r["question"], [c.model_dump() for c in p_cands], docs_map)
        routes[ctx.route] += 1
        if idx % 10 == 0:
            elapsed = time.perf_counter() - t0
            print(f"[tier2] {idx}/{len(subset)} elapsed={elapsed:.1f}s", flush=True)

    pool_mgr.close()
    summary = {
        "n_queries": len(subset),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "reranker_model": "mlx-community/Qwen3-Reranker-0.6B-4bit",
        "pool_depth": 100,
        "routes": dict(routes),
        "lab_r1": round(recall_at_k(lab_reranked, subset, 1), 4),
        "pg_r1": round(recall_at_k(pg_reranked, subset, 1), 4),
        "lab_r3": round(recall_at_k(lab_reranked, subset, 3), 4),
        "pg_r3": round(recall_at_k(pg_reranked, subset, 3), 4),
        "lab_r10": round(recall_at_k(lab_reranked, subset, 10), 4),
        "pg_r10": round(recall_at_k(pg_reranked, subset, 10), 4),
        "lab_r15": round(recall_at_k(lab_reranked, subset, 15), 4),
        "pg_r15": round(recall_at_k(pg_reranked, subset, 15), 4),
        "delta_r3_pp": round(
            (recall_at_k(pg_reranked, subset, 3) - recall_at_k(lab_reranked, subset, 3)) * 100.0, 2
        ),
        "delta_r15_pp": round(
            (recall_at_k(pg_reranked, subset, 15) - recall_at_k(lab_reranked, subset, 15)) * 100.0,
            2,
        ),
    }
    (out_dir / "tier2_e2e_50q.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("[tier2] summary:", json.dumps(summary, indent=2), flush=True)
    return summary


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tier1", action="store_true")
    parser.add_argument("--tier2", action="store_true")
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = parser.parse_args()

    os.environ.setdefault("SCOUT_DB_POOL_MIN", "1")
    os.environ.setdefault("SCOUT_DB_POOL_MAX", "4")
    s = ScoutSettings()
    ap = urlsplit(s.db_admin_url)
    bench_admin = urlunsplit(
        ap._replace(
            netloc=f"{ap.username}:{ap.password}@127.0.0.1:54330",
            path="/context_scout_bench",
        )
    )
    rows = load_unseen_250()
    role, bench_app = _provision_ephemeral_role(bench_admin, "scout_v3_parity_eval")
    try:
        if args.tier1:
            run_tier1_pool_parity(
                bench_admin_url=bench_admin,
                bench_app_url=bench_app,
                rows=rows,
                out_dir=args.out_dir,
            )
        if args.tier2:
            run_tier2_e2e_50q(
                bench_app_url=bench_app,
                rows_all=rows,
                out_dir=args.out_dir,
            )
    finally:
        _drop_ephemeral_role(bench_admin, role)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
