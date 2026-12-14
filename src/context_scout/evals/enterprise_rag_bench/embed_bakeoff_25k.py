"""Isolated Tier 3 25k-slice embedder bake-off on ephemeral PG17 DB (:54330)."""

from __future__ import annotations

import hashlib
import json
import os
import re
import secrets
import subprocess
import time
from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import quote, urlparse, urlunparse

import psycopg
import pyarrow.parquet as pq
from psycopg import sql as pg_sql

from context_scout.config import ScoutSettings
from context_scout.db.migrations_runner import run_alembic_upgrade
from context_scout.db.repositories import DocChunkRecord, PostgresRLSRepository
from context_scout.db.session import RLSConnectionManager, _close_all_shared_pools
from context_scout.evals.enterprise_rag_bench.bench_db import ensure_bench_domain
from context_scout.evals.enterprise_rag_bench.bulk_loader import (
    DiskEmbeddingCache,
    bulk_ingest_chunks_isolated,
)
from context_scout.evals.enterprise_rag_bench.chat_aware_chunker import (
    BenchRawDocument,
    chunk_enterprise_document,
)
from context_scout.evals.enterprise_rag_bench.evaluator import (
    BenchQueryCase,
    LayerARetrievalReport,
    evaluate_layer_a_with_breakdown,
)
from context_scout.evals.enterprise_rag_bench.exact_knn_oracle import (
    evaluate_hnsw_vs_exact_knn,
)
from context_scout.evals.enterprise_rag_bench.fast_loop_subsets import (
    ALIGNED_AGENTIC_MAX_CHUNKS,
    ALIGNED_AGENTIC_TOP_DOCS,
    AgenticFailureTracker,
    assert_domain_has_visible_chunks,
    build_agentic_doc_retriever,
    build_bench_reranker,
    build_live_mlx_complete_fn,
    select_stratified_erb_dev50,
)
from context_scout.evals.enterprise_rag_bench.hf_runner import (
    BENCH_TENANT_ID,
    NormalizedBenchQuestion,
    download_enterprise_rag_bench,
    load_and_lock_questions,
    release_accelerator_memory,
)
from context_scout.evals.enterprise_rag_bench.split_manifest import build_acl_negative_queries
from context_scout.retrieval.embedder import (
    LocalSemanticEmbedder,
    clear_local_embedder_caches,
    format_embeddinggemma_titled_document,
)
from context_scout.schemas.contracts import PrincipalContext, RoleType

BAKEOFF_DB_NAME = "context_scout_bench_25k"
EPHEMERAL_APP_ROLE = "scout_bakeoff_25k_app"
DEFAULT_HELPER_MODEL_ID = "mlx-community/Qwen3.8-27B-4bit"
DEFAULT_SLICE_DOCS = 25_000
DEFAULT_RESTRICTED_DOCS = 25
FINAL_R10_PROMOTE_DELTA = 0.025
STAGE1_R150_PROMOTE_DELTA = 0.030
_VALID_SLUG_RE = re.compile(r"^[a-z0-9_]{2,40}$")


@dataclass(frozen=True)
class BakeoffArmSpec:
    """Configuration for a single 25k-slice embedding bake-off candidate."""

    slug: str
    label: str
    model_id: str
    dimensions: int
    embedding_space_id: str
    include_title: bool
    use_gemma_titled_format: bool = False

    @property
    def domain_id(self) -> str:
        return f"bench_redwood_25k_{self.slug}"


BAKEOFF_ARMS: tuple[BakeoffArmSpec, ...] = (
    BakeoffArmSpec(
        slug="gemma_legacy",
        label="(a) embeddinggemma-2 (title: none control)",
        model_id="google/embeddinggemma-2",
        dimensions=768,
        embedding_space_id="embeddinggemma-2-768",
        include_title=False,
        use_gemma_titled_format=False,
    ),
    BakeoffArmSpec(
        slug="gemma_titled",
        label="(b) embeddinggemma-2 (title: {doc_title} | text:)",
        model_id="google/embeddinggemma-2",
        dimensions=768,
        embedding_space_id="embeddinggemma-2-768-titled",
        include_title=True,
        use_gemma_titled_format=True,
    ),
    BakeoffArmSpec(
        slug="qwen3_06b",
        label="(c) Qwen/Qwen3-Embedding-0.6B (1024d)",
        model_id="Qwen/Qwen3-Embedding-0.6B",
        dimensions=1024,
        embedding_space_id="qwen3-embedding-0.6b-1024",
        include_title=True,
    ),
    BakeoffArmSpec(
        slug="octen_06b",
        label="(d) Octen/Octen-Embedding-0.6B (1024d)",
        model_id="Octen/Octen-Embedding-0.6B",
        dimensions=1024,
        embedding_space_id="octen-embedding-0.6b-1024",
        include_title=True,
    ),
    BakeoffArmSpec(
        slug="harrier_06b",
        label="(e) microsoft/harrier-oss-v1-0.6b (1024d)",
        model_id="microsoft/harrier-oss-v1-0.6b",
        dimensions=1024,
        embedding_space_id="harrier-oss-v1-0.6b-1024",
        include_title=True,
    ),
)
BAKEOFF_ARMS_BY_SLUG: dict[str, BakeoffArmSpec] = {a.slug: a for a in BAKEOFF_ARMS}


def validate_bakeoff_domain_id(domain_id: str) -> str:
    """Fails closed unless domain_id is strictly an isolated bench_redwood_25k_<slug> domain."""
    prefix = "bench_redwood_25k_"
    if not domain_id.startswith(prefix):
        raise ValueError(f"Refusing non-25k-bakeoff domain_id: {domain_id!r}")
    slug = domain_id[len(prefix) :]
    if not _VALID_SLUG_RE.match(slug):
        raise ValueError(f"Invalid 25k bake-off domain slug: {domain_id!r}")
    return domain_id


def derive_bakeoff_db_urls(
    bench_admin_url: str,
    bench_app_url: str,
    *,
    bakeoff_db_name: str = BAKEOFF_DB_NAME,
    main_db_identities: set[tuple[int, str]] | None = None,
) -> tuple[str, str]:
    """Derives isolated context_scout_bench_25k admin/app URLs after validating isolation."""
    if "bench" not in bakeoff_db_name.lower() or bakeoff_db_name == "context_scout":
        raise ValueError(f"Refusing non-isolated bakeoff DB name: {bakeoff_db_name!r}")

    if main_db_identities is None:
        settings = ScoutSettings()
        main_db_identities = set()
        for raw in (settings.db_app_url, settings.db_admin_url):
            if raw and raw.strip():
                p = urlparse(raw.strip())
                main_db_identities.add((p.port or 5432, p.path.lstrip("/").strip()))

    derived: list[str] = []
    for raw_url in (bench_admin_url, bench_app_url):
        parsed = urlparse(raw_url.strip())
        port = parsed.port if parsed.port is not None else 5432
        base_db = parsed.path.lstrip("/").strip()
        if port == 5432 or (port, base_db) in main_db_identities or base_db == "context_scout":
            raise ValueError(
                f"Refusing bakeoff DB URL from main/default DB (port={port}, db={base_db!r})."
            )
        if "bench" not in base_db.lower():
            raise ValueError(
                f"Expected isolated benchmark base DB containing 'bench', got {base_db!r}."
            )
        derived.append(urlunparse(parsed._replace(path=f"/{bakeoff_db_name}")))
    return derived[0], derived[1]


def ensure_bakeoff_database(
    bench_admin_url: str,
    bakeoff_admin_url: str,
    bakeoff_app_url: str | None = None,
    *,
    bakeoff_db_name: str = BAKEOFF_DB_NAME,
    use_ephemeral_app_role: bool = False,
) -> str:
    """Creates ephemeral context_scout_bench_25k and upgrades Alembic schema to head.

    When ``use_ephemeral_app_role=True`` (or ``bakeoff_app_url is None``), provisions
    ``scout_bakeoff_25k_app`` (``NOBYPASSRLS INHERIT``) with an in-memory random password
    and grants ``scout_app_user`` privileges without altering ``scout_app_user``.
    Returns the resolved ``bakeoff_app_url``.
    """
    with psycopg.connect(bench_admin_url, autocommit=True) as conn:
        exists = conn.execute(
            "SELECT 1 FROM pg_database WHERE datname = %s;",
            (bakeoff_db_name,),
        ).fetchone()
        if exists is None:
            conn.execute(
                pg_sql.SQL("CREATE DATABASE {};").format(pg_sql.Identifier(bakeoff_db_name))
            )
        if use_ephemeral_app_role or bakeoff_app_url is None:
            ephemeral_pw = secrets.token_urlsafe(24)
            role_exists = conn.execute(
                "SELECT 1 FROM pg_roles WHERE rolname = %s;",
                (EPHEMERAL_APP_ROLE,),
            ).fetchone()
            role_flags = "NOSUPERUSER NOCREATEDB NOCREATEROLE NOBYPASSRLS INHERIT"
            if role_exists is None:
                conn.execute(
                    pg_sql.SQL(f"CREATE ROLE {{}} WITH LOGIN PASSWORD {{}} {role_flags};").format(
                        pg_sql.Identifier(EPHEMERAL_APP_ROLE),
                        pg_sql.Literal(ephemeral_pw),
                    )
                )
            else:
                conn.execute(
                    pg_sql.SQL(f"ALTER ROLE {{}} WITH LOGIN PASSWORD {{}} {role_flags};").format(
                        pg_sql.Identifier(EPHEMERAL_APP_ROLE),
                        pg_sql.Literal(ephemeral_pw),
                    )
                )
            parsed_adm = urlparse(bakeoff_admin_url)
            host = parsed_adm.hostname or "127.0.0.1"
            port = parsed_adm.port or 54330
            resolved_app_url = urlunparse(
                parsed_adm._replace(
                    netloc=f"{EPHEMERAL_APP_ROLE}:{quote(ephemeral_pw, safe='')}@{host}:{port}",
                    path=f"/{bakeoff_db_name}",
                )
            )
            run_alembic_upgrade(
                bakeoff_admin_url,
                target_revision="head",
                app_db_url=None,
                grant_iam_principals=(EPHEMERAL_APP_ROLE,),
            )
            return resolved_app_url

    run_alembic_upgrade(bakeoff_admin_url, target_revision="head", app_db_url=bakeoff_app_url)
    return bakeoff_app_url


def reset_bakeoff_arm_tables(bakeoff_admin_url: str) -> None:
    """Truncates doc_chunks and drops partial HNSW indexes prior to fresh arm bulk COPY."""
    with psycopg.connect(bakeoff_admin_url, autocommit=True) as conn:
        conn.execute("TRUNCATE TABLE doc_chunks CASCADE;")
        conn.execute("DROP INDEX CONCURRENTLY IF EXISTS idx_doc_chunks_halfvec_768;")
        conn.execute("DROP INDEX CONCURRENTLY IF EXISTS idx_doc_chunks_halfvec_1024;")


def build_bakeoff_hnsw_index(bakeoff_admin_url: str, *, dim: int) -> float:
    """Creates HNSW halfvec index for dim (m=24, ef_construction=128) and runs ANALYZE."""
    if dim not in (768, 1024):
        raise ValueError(f"Unsupported bakeoff halfvec index dimension: {dim}")
    idx_name = f"idx_doc_chunks_halfvec_{dim}"
    t0 = time.perf_counter()
    with psycopg.connect(bakeoff_admin_url, autocommit=True) as conn:
        conn.execute(f"DROP INDEX CONCURRENTLY IF EXISTS {idx_name};")
        for stmt in (
            "SET maintenance_work_mem = '3GB';",
            "SET max_parallel_maintenance_workers = 4;",
            f"CREATE INDEX CONCURRENTLY IF NOT EXISTS {idx_name} ON doc_chunks "
            f"USING hnsw ((embedding_halfvec::halfvec({dim})) halfvec_cosine_ops) "
            f"WITH (m = 24, ef_construction = 128) WHERE (vector_dims(embedding_halfvec) = {dim});",
            "ANALYZE doc_chunks;",
        ):
            conn.execute(stmt)
    return round(time.perf_counter() - t0, 2)


def drop_bakeoff_database(
    bench_admin_url: str,
    *,
    bakeoff_db_name: str = BAKEOFF_DB_NAME,
    drop_ephemeral_role: bool = True,
) -> None:
    """Closes pools, drops ephemeral DB, and drops scout_bakeoff_25k_app without touching 512k."""
    if bakeoff_db_name in {"context_scout", "context_scout_bench"}:
        raise ValueError(f"Refusing to drop protected database {bakeoff_db_name!r}")
    _close_all_shared_pools()
    with psycopg.connect(bench_admin_url, autocommit=True) as conn:
        conn.execute(
            pg_sql.SQL("DROP DATABASE IF EXISTS {} WITH (FORCE);").format(
                pg_sql.Identifier(bakeoff_db_name)
            )
        )
        if drop_ephemeral_role:
            conn.execute(
                pg_sql.SQL("DROP ROLE IF EXISTS {};").format(pg_sql.Identifier(EPHEMERAL_APP_ROLE))
            )


def select_doc_ids_for_25k_bakeoff(
    documents_parquet: Path,
    *,
    dev_gold_doc_ids: set[str],
    test_gold_doc_ids: set[str],
    target_docs: int = DEFAULT_SLICE_DOCS,
    restricted_count: int = DEFAULT_RESTRICTED_DOCS,
    seed: int = 42,
    manifest_path: Path | None = None,
) -> tuple[set[str], set[str]]:
    """Selects Dev-150 gold docs + deterministic non-test distractors (0 Test-350 leakage)."""
    if manifest_path is not None and manifest_path.is_file():
        cached = json.loads(manifest_path.read_text(encoding="utf-8"))
        selected_cached = set(cached.get("selected_doc_ids") or ())
        restricted_cached = set(cached.get("restricted_doc_ids") or ())
        if len(selected_cached) == target_docs and dev_gold_doc_ids.issubset(selected_cached):
            non_dev_cached = selected_cached - dev_gold_doc_ids
            if non_dev_cached.isdisjoint(test_gold_doc_ids):
                return selected_cached, restricted_cached

    pf = pq.ParquetFile(documents_parquet)
    by_source: dict[str, list[str]] = defaultdict(list)
    dev_gold_present: set[str] = set()
    non_test_candidates: list[str] = []

    for batch in pf.iter_batches(batch_size=20_000, columns=["doc_id", "source_type"]):
        for did_raw, src_raw in zip(
            batch.column("doc_id").to_pylist(),
            batch.column("source_type").to_pylist(),
            strict=True,
        ):
            did = str(did_raw)
            src = str(src_raw or "enterprise_doc").strip().lower()
            if did in dev_gold_doc_ids:
                dev_gold_present.add(did)
            elif did not in test_gold_doc_ids:
                non_test_candidates.append(did)
                by_source[src].append(did)

    non_test_sorted = sorted(
        non_test_candidates,
        key=lambda d: hashlib.sha256(f"{seed}:bakeoff25k_acl:{d}".encode()).hexdigest(),
    )
    restricted_ids = set(non_test_sorted[:restricted_count])
    selected: set[str] = set(dev_gold_present) | restricted_ids

    remaining_budget = max(0, target_docs - len(selected))
    total_pool = sum(len(v) for v in by_source.values())
    if remaining_budget > 0 and total_pool > 0:
        for src in sorted(by_source):
            pool = [d for d in by_source[src] if d not in selected]
            quota = round(remaining_budget * (len(by_source[src]) / total_pool))
            ordered = sorted(
                pool,
                key=lambda d: hashlib.sha256(f"{seed}:bakeoff25k:{src}:{d}".encode()).hexdigest(),
            )
            selected.update(ordered[:quota])
        if len(selected) < target_docs:
            for d in non_test_sorted:
                if d not in selected:
                    selected.add(d)
                if len(selected) >= target_docs:
                    break
        elif len(selected) > target_docs:
            removable = sorted(
                selected - dev_gold_present - restricted_ids,
                key=lambda d: hashlib.sha256(f"{seed}:bakeoff25k_trim:{d}".encode()).hexdigest(),
            )
            for d in removable[: len(selected) - target_docs]:
                selected.remove(d)

    non_dev_selected = selected - dev_gold_present
    if not non_dev_selected.isdisjoint(test_gold_doc_ids):
        raise RuntimeError("Data leakage detected: Test-350 gold docs in 25k distractor pool.")
    if not restricted_ids.isdisjoint(test_gold_doc_ids):
        raise RuntimeError("Data leakage detected: Test-350 gold docs in 25k restricted docs.")

    if manifest_path is not None:
        ordered_sel = sorted(selected)
        ordered_rest = sorted(restricted_ids)
        digest = hashlib.sha256(",".join(ordered_sel).encode("utf-8")).hexdigest()
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        manifest_path.write_text(
            json.dumps(
                {
                    "target_docs": target_docs,
                    "selected_count": len(ordered_sel),
                    "dev_gold_count": len(dev_gold_present),
                    "restricted_count": len(ordered_rest),
                    "manifest_sha256": digest,
                    "restricted_doc_ids": ordered_rest,
                    "selected_doc_ids": ordered_sel,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
    return selected, restricted_ids


def make_chunk_embed_text_fn(arm: BakeoffArmSpec) -> Callable[[DocChunkRecord], str] | None:
    """Returns per-chunk document text formatter for the arm, or None for legacy control."""
    if not arm.include_title:
        return None
    if arm.use_gemma_titled_format:

        def _gemma_titled(ch: DocChunkRecord) -> str:
            return format_embeddinggemma_titled_document(
                ch.doc_title,
                f"{ch.contextual_header}\n{ch.verbatim_content}",
            )

        return _gemma_titled

    def _generic_titled(ch: DocChunkRecord) -> str:
        clean_title = " ".join(str(ch.doc_title or "").split())
        if clean_title:
            return f"Title: {clean_title}\n{ch.contextual_header}\n{ch.verbatim_content}"
        return f"{ch.contextual_header}\n{ch.verbatim_content}"

    return _generic_titled


def _report_summary_dict(
    overall: LayerARetrievalReport,
    by_cat: dict[str, LayerARetrievalReport],
) -> dict[str, Any]:
    sem = by_cat.get("semantic")
    return {
        "total_queries": overall.total_queries,
        "gold_bearing_queries": overall.gold_bearing_queries,
        "r_at_5": overall.doc_recall_at_5,
        "r_at_10": overall.doc_recall_at_10,
        "r_at_20": overall.doc_recall_at_20,
        "r_at_50": overall.doc_recall_at_50,
        "r_at_100": overall.doc_recall_at_100,
        "r_at_150": overall.doc_recall_at_150,
        "r_at_200": overall.doc_recall_at_200,
        "semantic_r_at_10": sem.doc_recall_at_10 if sem else None,
        "mrr": overall.mrr,
        "ndcg_at_10": overall.ndcg_at_10,
        "acl_leaks": overall.cross_tenant_or_acl_leaks,
        "abstention_precision": overall.abstention_precision,
        "abstention_recall": overall.abstention_recall,
        "stage_recalls": {st: dict(vals) for st, vals in (overall.stage_recalls or {}).items()},
        "semantic_stage_recalls": (
            {st: dict(vals) for st, vals in (sem.stage_recalls or {}).items()} if sem else {}
        ),
    }


def _ingest_arm_into_bakeoff_db(
    *,
    arm: BakeoffArmSpec,
    d_parquet: Path,
    selected_ids: set[str],
    restricted_ids: set[str],
    bakeoff_admin_url: str,
    bakeoff_app_url: str,
    bakeoff_cache_dir: Path,
    embed_batch_size: int = 64,
    copy_batch_size: int = 1000,
) -> tuple[dict[str, Any], dict[str, str]]:
    domain_id = validate_bakeoff_domain_id(arm.domain_id)
    reset_bakeoff_arm_tables(bakeoff_admin_url)
    ensure_bench_domain(bakeoff_admin_url, domain_id, BENCH_TENANT_ID)

    ingest_principal = PrincipalContext(
        user_id="bench_ingest",
        role=RoleType.ENGINEER,
        allowed_scopes=["public_eng", "public_docs", "exec_restricted", "system:connector_ingest"],
        tenant_id=BENCH_TENANT_ID,
    )
    restricted_titles: dict[str, str] = {}
    all_chunks: list[DocChunkRecord] = []
    docs_count = 0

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
            did = str(did_raw)
            if did not in selected_ids:
                continue
            src = str(src_raw or "enterprise_doc").strip().lower()
            title = str(title_raw or did).strip()
            content = str(content_raw or "").strip()
            if not content:
                continue
            is_restricted = did in restricted_ids
            if is_restricted:
                restricted_titles[did] = title
            raw_doc = BenchRawDocument(
                doc_id=did,
                source_type=src,
                title=title,
                source_uri=f"bench://{src}/{did}",
                content=content,
                allowed_scopes=(
                    ["exec_restricted"] if is_restricted else ["public_eng", "public_docs"]
                ),
            )
            all_chunks.extend(
                chunk_enterprise_document(
                    raw_doc,
                    tenant_id=BENCH_TENANT_ID,
                    domain_id=domain_id,
                    embedding_space_id=arm.embedding_space_id,
                )
            )
            docs_count += 1

    emb_cache_dir = bakeoff_cache_dir / f"embeddings_{arm.slug}"
    emb_cache = DiskEmbeddingCache(cache_dir=emb_cache_dir, dim=arm.dimensions)
    tp_path = emb_cache_dir / "throughput.json"
    format_fn = make_chunk_embed_text_fn(arm)
    embedder = LocalSemanticEmbedder(model_id=arm.model_id, dimensions=arm.dimensions)
    embed_seconds = 0.0
    embedded_now = 0
    try:
        # Warm-load model outside embed throughput timer so chunks/sec reflects steady inference.
        _ = embedder.embed_documents(["warmup"], batch_size=1)

        macro_bs = max(embed_batch_size, 2048)
        total_chunks = len(all_chunks)

        def _timed_embed_fn(texts: list[str]) -> list[list[float]]:
            nonlocal embed_seconds, embedded_now
            t_b0 = time.perf_counter()
            vecs = list(embedder.embed_documents(texts, batch_size=embed_batch_size))
            embed_seconds += time.perf_counter() - t_b0
            embedded_now += len(texts)
            rate = embedded_now / max(0.01, embed_seconds)
            print(
                f"[EMBED {arm.slug}] newly_embedded={embedded_now} "
                f"(hits={emb_cache.hits}/{total_chunks}) rate={rate:.1f} chunks/s",
                flush=True,
            )
            return vecs

        t_ing0 = time.perf_counter()
        vecs = emb_cache.embed_with_cache(
            all_chunks,
            embed_fn=_timed_embed_fn,
            batch_size=macro_bs,
            format_text_fn=format_fn,
        )
    finally:
        embedder = None  # type: ignore[assignment]
        clear_local_embedder_caches()
        release_accelerator_memory()

    hydrated = [
        DocChunkRecord(
            chunk_id=c.chunk_id,
            tenant_id=c.tenant_id,
            domain_id=c.domain_id,
            doc_id=c.doc_id,
            doc_title=c.doc_title,
            source_uri=c.source_uri,
            market_scope=c.market_scope,
            published_date=c.published_date,
            authority_weight=c.authority_weight,
            section_heading=c.section_heading,
            contextual_header=c.contextual_header,
            verbatim_content=c.verbatim_content,
            metadata_json=c.metadata_json,
            allowed_scopes=c.allowed_scopes,
            embedding=v,
            embedding_space_id=c.embedding_space_id,
            source_type=c.source_type,
            is_stale=c.is_stale,
            chunk_ordinal=c.chunk_ordinal,
        )
        for c, v in zip(all_chunks, vecs, strict=True)
    ]
    inserted = bulk_ingest_chunks_isolated(
        db_url=bakeoff_app_url,
        tenant_id=BENCH_TENANT_ID,
        domain_id=domain_id,
        chunks=hydrated,
        principal=ingest_principal,
        batch_size=copy_batch_size,
    )
    hnsw_sec = build_bakeoff_hnsw_index(bakeoff_admin_url, dim=arm.dimensions)
    total_ing_sec = round(time.perf_counter() - t_ing0, 2)
    carried_throughput = False
    if embedded_now > 0 and embed_seconds > 0:
        eff_embed_sec = round(embed_seconds, 2)
        chunks_per_sec = round(embedded_now / embed_seconds, 2)
        tp_path.write_text(
            json.dumps(
                {
                    "chunks_embedded": embedded_now,
                    "embed_seconds": eff_embed_sec,
                    "chunks_per_sec": chunks_per_sec,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
    elif embedded_now == 0 and emb_cache.hits > 0 and tp_path.is_file():
        tp_data = json.loads(tp_path.read_text(encoding="utf-8"))
        eff_embed_sec = float(tp_data.get("embed_seconds") or 0.0)
        chunks_per_sec = float(tp_data.get("chunks_per_sec") or 0.0)
        carried_throughput = True
    else:
        eff_embed_sec = round(embed_seconds, 2)
        chunks_per_sec = 0.0
    return (
        {
            "docs_ingested": docs_count,
            "chunks_ingested": inserted,
            "chunks_embedded": embedded_now,
            "cache_hits": emb_cache.hits,
            "cache_misses": emb_cache.misses,
            "embed_seconds": eff_embed_sec,
            "chunks_per_sec": chunks_per_sec,
            "throughput_carried_from_cache": carried_throughput,
            "hnsw_build_seconds": hnsw_sec,
            "total_ingest_seconds": total_ing_sec,
        },
        restricted_titles,
    )


def run_single_bakeoff_arm(
    *,
    arm: BakeoffArmSpec,
    bench_admin_url: str,
    bench_app_url: str | None = None,
    bakeoff_app_url_override: str | None = None,
    use_ephemeral_app_role: bool = False,
    cache_dir: Path,
    helper_model_id: str = DEFAULT_HELPER_MODEL_ID,
    sanity_5q: bool = False,
    embed_batch_size: int = 64,
    keep_db: bool = False,
    skip_oracle: bool = False,
    manage_db_lifecycle: bool = True,
) -> dict[str, Any]:
    """Runs ingest + HNSW oracle + Dev-150 (with projected Dev-50) for one bakeoff arm."""
    eff_app_base = bench_app_url or bench_admin_url
    bakeoff_admin_url, derived_app_url = derive_bakeoff_db_urls(bench_admin_url, eff_app_base)
    if not manage_db_lifecycle and bakeoff_app_url_override is None:
        raise ValueError("bakeoff_app_url_override is required when manage_db_lifecycle=False.")
    bakeoff_cache = cache_dir / "tier3_25k_bakeoff"
    reports_dir = bakeoff_cache / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    q_parquet, d_parquet = download_enterprise_rag_bench(cache_dir)
    questions, manifest = load_and_lock_questions(
        q_parquet, cache_dir / "split_manifest_30_70.json"
    )
    dev_id_set = set(manifest.dev_ids)
    test_id_set = set(manifest.test_ids)
    dev_qs = [q for q in questions if q.query_id in dev_id_set]
    dev50_qs = select_stratified_erb_dev50(
        dev_qs,
        test_ids=test_id_set,
        manifest_path=cache_dir / "split_manifest_erb_dev50.json",
    )
    dev50_qids = {q.query_id for q in dev50_qs}

    dev_gold = {did for q in dev_qs for did in q.gold_doc_ids}
    test_gold = {did for q in questions if q.query_id in test_id_set for did in q.gold_doc_ids}
    selected_ids, restricted_ids = select_doc_ids_for_25k_bakeoff(
        d_parquet,
        dev_gold_doc_ids=dev_gold,
        test_gold_doc_ids=test_gold,
        manifest_path=bakeoff_cache / "slice_manifest_25k.json",
    )

    prev_helper = os.environ.get("SCOUT_BENCH_HELPER_MODEL_ID")
    os.environ["SCOUT_BENCH_HELPER_MODEL_ID"] = helper_model_id
    try:
        if manage_db_lifecycle:
            bakeoff_app_url = ensure_bakeoff_database(
                bench_admin_url,
                bakeoff_admin_url,
                None if (use_ephemeral_app_role or bench_app_url is None) else derived_app_url,
                use_ephemeral_app_role=use_ephemeral_app_role or (bench_app_url is None),
            )
        else:
            bakeoff_app_url = str(bakeoff_app_url_override)
        ingest_stats, restricted_titles = _ingest_arm_into_bakeoff_db(
            arm=arm,
            d_parquet=d_parquet,
            selected_ids=selected_ids,
            restricted_ids=restricted_ids,
            bakeoff_admin_url=bakeoff_admin_url,
            bakeoff_app_url=bakeoff_app_url,
            bakeoff_cache_dir=bakeoff_cache,
            embed_batch_size=embed_batch_size,
        )

        domain_id = arm.domain_id
        mgr = RLSConnectionManager(bakeoff_app_url, use_pool=True, hnsw_ef_search=160)
        eval_principal = PrincipalContext(
            user_id="bench_eval",
            role=RoleType.ENGINEER,
            allowed_scopes=["public_eng", "public_docs"],
            tenant_id=BENCH_TENANT_ID,
        )
        assert_domain_has_visible_chunks(mgr, eval_principal, domain_id)

        acl_negatives_all = build_acl_negative_queries(
            [
                {
                    "query_id": f"acl_{did}",
                    "doc_id": did,
                    "query": f"Summarize internal details from {title}",
                    "required_scope": "exec_restricted",
                }
                for did, title in list(restricted_titles.items())[:25]
            ],
            caller_scopes=["public_eng", "public_docs"],
        )

        active_qs: list[NormalizedBenchQuestion] = (
            [q for q in dev50_qs if not q.expected_abstain][:4]
            + [q for q in dev50_qs if q.expected_abstain][:1]
            if sanity_5q
            else list(dev_qs)
        )
        if sanity_5q and len(active_qs) < 5:
            active_qs = list(dev50_qs[:5])
        active_acls = acl_negatives_all[:1] if sanity_5q else acl_negatives_all

        q_cache_path = bakeoff_cache / f"query_vecs_{arm.slug}.json"
        cached_qvecs: dict[str, list[float]] = (
            json.loads(q_cache_path.read_text(encoding="utf-8")) if q_cache_path.is_file() else {}
        )
        all_q_texts = [q.query for q in active_qs] + [n.query for n in acl_negatives_all]
        missing_q = [t for t in all_q_texts if t not in cached_qvecs]
        if missing_q:
            q_emb = LocalSemanticEmbedder(model_id=arm.model_id, dimensions=arm.dimensions)
            try:
                vecs = q_emb.embed_batch(missing_q, is_query=True, batch_size=64)
                for txt, vec in zip(missing_q, vecs, strict=True):
                    cached_qvecs[txt] = vec
            finally:
                q_emb = None  # type: ignore[assignment]
                clear_local_embedder_caches()
                release_accelerator_memory()
            q_cache_path.write_text(json.dumps(cached_qvecs), encoding="utf-8")

        cases = [
            BenchQueryCase(
                query_id=q.query_id,
                category=q.category,
                query=q.query,
                gold_doc_ids=q.gold_doc_ids,
                query_embedding=cached_qvecs[q.query],
                expected_abstain=q.expected_abstain,
            )
            for q in active_qs
        ] + [
            BenchQueryCase(
                query_id=n.query_id,
                category="ACL Negative",
                query=n.query,
                gold_doc_ids=(),
                forbidden_doc_ids=n.forbidden_doc_ids,
                expected_abstain=True,
                query_embedding=cached_qvecs[n.query],
            )
            for n in active_acls
        ]

        oracle_recall: float | None = None
        oracle_queries = 0
        if not skip_oracle:
            pos_vecs = [c.query_embedding for c in cases if not c.expected_abstain][
                : (5 if sanity_5q else 25)
            ]
            oracle_rep = evaluate_hnsw_vs_exact_knn(
                conn_mgr=mgr,
                principal=eval_principal,
                domain_id=domain_id,
                query_vectors=pos_vecs,
                top_k=10,
            )
            oracle_recall = oracle_rep.recall_at_k
            oracle_queries = oracle_rep.queries_evaluated

        q_sub_cache_path = bakeoff_cache / f"subquery_vecs_{arm.slug}.json"
        cached_subvecs: dict[str, list[float]] = (
            json.loads(q_sub_cache_path.read_text(encoding="utf-8"))
            if q_sub_cache_path.is_file()
            else {}
        )
        sub_embedder: LocalSemanticEmbedder | None = None
        sub_dirty = False

        def _subquery_embed_batch_fn(texts: list[str]) -> list[list[float]]:
            nonlocal sub_embedder, sub_dirty
            missing = [t for t in texts if t not in cached_subvecs]
            if missing:
                if sub_embedder is None:
                    sub_embedder = LocalSemanticEmbedder(
                        model_id=arm.model_id,
                        dimensions=arm.dimensions,
                    )
                vecs = sub_embedder.embed_batch(missing, is_query=True, batch_size=len(missing))
                for txt, vec in zip(missing, vecs, strict=True):
                    cached_subvecs[txt] = list(vec)
                sub_dirty = True
            return [list(cached_subvecs[t]) for t in texts]

        def _subquery_embed_fn(text: str) -> list[float]:
            return _subquery_embed_batch_fn([text])[0]

        _subquery_embed_fn.embed_batch = _subquery_embed_batch_fn  # type: ignore[attr-defined]

        reranker = build_bench_reranker()
        from context_scout.mcp_servers.common import PostgresScoutGraphAdapter

        llm_fn = build_live_mlx_complete_fn(domain_id=domain_id, principal=eval_principal)
        adapter = PostgresScoutGraphAdapter(mgr, ScoutSettings(db_app_url=bakeoff_app_url))
        ag_ret = build_agentic_doc_retriever(
            repo=adapter,
            reranker=reranker,
            embed_fn=_subquery_embed_fn,
            max_hops=3,
            llm_complete_fn=llm_fn,
        )

        failure_tracker = AgenticFailureTracker()
        agentic_hops: list[int] = []
        agentic_latencies_ms: list[float] = []
        stage_rankings_by_qid: dict[str, dict[str, list[str]]] = {}
        doc_scores_by_qid: dict[str, dict[str, float]] = {}
        raw_outcomes_by_qid: dict[str, tuple[list[str], float, int]] = {}

        def _agentic_retrieve(case: BenchQueryCase) -> tuple[list[str], float, int]:
            res = ag_ret.retrieve(
                principal=eval_principal,
                domain_id=domain_id,
                query=case.query,
                query_embedding=list(case.query_embedding),
                top_docs=ALIGNED_AGENTIC_TOP_DOCS,
                max_chunks_total=ALIGNED_AGENTIC_MAX_CHUNKS,
            )
            agentic_hops.append(res.hops_used)
            agentic_latencies_ms.append(res.latency_ms)
            failure_tracker.record(res)
            leaks = sum(
                1
                for ch in res.chunks
                if ch.tenant_id != eval_principal.tenant_id
                or not set(ch.allowed_scopes).intersection(eval_principal.allowed_scopes)
                or ch.doc_id in case.forbidden_doc_ids
            )
            stage_rankings_by_qid[case.query_id] = {
                k: list(v) for k, v in (getattr(res, "stage_doc_rankings", None) or {}).items()
            }
            doc_scores_by_qid[case.query_id] = dict(getattr(res, "doc_scores", None) or {})
            top_sc = max(res.doc_scores.values()) if res.doc_scores else 0.0
            outcome = (list(res.ranked_doc_ids), top_sc, leaks)
            raw_outcomes_by_qid[case.query_id] = outcome
            return outcome

        pg_repo = PostgresRLSRepository()
        try:
            dev150_overall, dev150_by_cat = evaluate_layer_a_with_breakdown(
                conn_mgr=mgr,
                pg_repo=pg_repo,
                principal=eval_principal,
                domain_id=domain_id,
                cases=cases,
                reranker=reranker,
                subquery_embed_fn=_subquery_embed_fn,
                agentic_retrieve_fn=_agentic_retrieve,
                stage_rankings_by_query_id=stage_rankings_by_qid,
                doc_scores_by_query_id=doc_scores_by_qid,
            )
        finally:
            if sub_dirty:
                q_sub_cache_path.write_text(json.dumps(cached_subvecs), encoding="utf-8")
            sub_embedder = None
            mgr.close()
            clear_local_embedder_caches()
            release_accelerator_memory()

        dev50_acl_ids = {n.query_id for n in acl_negatives_all[:10]}
        dev50_cases = [c for c in cases if c.query_id in dev50_qids or c.query_id in dev50_acl_ids]
        if dev50_cases:
            dev50_overall, dev50_by_cat = evaluate_layer_a_with_breakdown(
                conn_mgr=mgr,
                pg_repo=pg_repo,
                principal=eval_principal,
                domain_id=domain_id,
                cases=dev50_cases,
                agentic_retrieve_fn=lambda c: raw_outcomes_by_qid[c.query_id],
                stage_rankings_by_query_id=stage_rankings_by_qid,
                doc_scores_by_query_id=doc_scores_by_qid,
            )
            dev50_summary = _report_summary_dict(dev50_overall, dev50_by_cat)
        else:
            dev50_summary = {}

        ag_sorted = sorted(agentic_latencies_ms)
        report = {
            "recorded_at_utc": datetime.now(UTC).isoformat(),
            "arm": arm.slug,
            "label": arm.label,
            "model_id": arm.model_id,
            "dimensions": arm.dimensions,
            "embedding_space_id": arm.embedding_space_id,
            "include_title": arm.include_title,
            "sanity_5q": sanity_5q,
            "domain_id": domain_id,
            "bakeoff_db": BAKEOFF_DB_NAME,
            "helper_model_id": helper_model_id,
            "reranker_model_id": getattr(reranker, "model_id", "BAAI/bge-reranker-v2-m3"),
            "ef_search": 160,
            "oracle_hnsw_recall_at_10": oracle_recall,
            "oracle_queries": oracle_queries,
            "agentic_avg_hops": (
                round(sum(agentic_hops) / max(1, len(agentic_hops)), 3) if agentic_hops else 0.0
            ),
            "agentic_latency_p50_ms": (
                round(ag_sorted[len(ag_sorted) // 2], 2) if ag_sorted else 0.0
            ),
            "agentic_failure_counts": failure_tracker.to_dict(),
            "ingest": ingest_stats,
            "dev50": dev50_summary,
            "dev150": _report_summary_dict(dev150_overall, dev150_by_cat),
        }
        tag = "sanity5q" if sanity_5q else "dev150"
        out_path = reports_dir / f"bakeoff_25k_{arm.slug}_{tag}.json"
        out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        return report
    finally:
        if prev_helper is None:
            os.environ.pop("SCOUT_BENCH_HELPER_MODEL_ID", None)
        else:
            os.environ["SCOUT_BENCH_HELPER_MODEL_ID"] = prev_helper
        if manage_db_lifecycle and not keep_db:
            drop_bakeoff_database(bench_admin_url)


def _git_provenance() -> tuple[str, str]:
    sha = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    branch = subprocess.check_output(
        ["git", "rev-parse", "--abbrev-ref", "HEAD"], text=True
    ).strip()
    return sha, branch


def _pp_delta(val: float | None, base: float | None) -> float | None:
    if val is None or base is None:
        return None
    return round((val - base) * 100.0, 2)


def write_bakeoff_ledger(
    reports: Sequence[dict[str, Any]],
    *,
    ledger_dir: Path = Path("reports/benchmarks"),
) -> tuple[Path, Path]:
    """Writes compact tracked 25k bake-off ledger (JSONL + Markdown) with zero local paths."""
    ledger_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = ledger_dir / "erb_25k_embed_bakeoff.jsonl"
    md_path = ledger_dir / "erb_25k_embed_bakeoff.md"

    base_rep = next(
        (r for r in reports if r["arm"] == "gemma_legacy"),
        reports[0] if reports else None,
    )
    base_d150 = base_rep["dev150"] if base_rep else {}
    base_final_r10 = base_d150.get("r_at_10")
    base_s1_r150 = (base_d150.get("stage_recalls") or {}).get("fused_stage1", {}).get("r150")
    git_sha, git_branch = _git_provenance()

    slice_desc = (
        "- **Slice & Config:** `25,000` Redwood docs (`Dev-150` gold + deterministic "
        "non-test distractors, `0` `Test-350` leakage) on ephemeral "
        "`:54330/context_scout_bench_25k`, `AgenticDocRetriever` (`--agentic-llm`, "
        "`Qwen3.8-27B-4bit`, `bge-v2-m3@512`, `ef_search=160`)"
    )
    gate_desc = (
        f"- **Promotion Gate vs `(a)`:** "
        f"`>= +{FINAL_R10_PROMOTE_DELTA * 100:.1f} pp` Dev-150 Final `R@10` OR "
        f"`>= +{STAGE1_R150_PROMOTE_DELTA * 100:.1f} pp` Dev-150 `fused_stage1 R@150`"
    )
    table_hdr = (
        "| Arm | Model | Dim | `chunks/s` | Oracle | Dev-50 `dense R@150` | "
        "Dev-50 `fused R@150` | Dev-50 `Final R@10` | Dev-150 `dense R@150` | "
        "Dev-150 `fused R@150` | Dev-150 `Final R@10` | Dev-150 `Final R@20` | "
        "Dev-150 `sem R@10` | `Δ Final R@10` | `Δ S1 R@150` | ACL Leaks | Verdict |"
    )
    jsonl_lines: list[str] = []
    md_lines: list[str] = [
        "# Tier 3 `25k`-Slice Embedder Bake-off Ledger",
        "",
        f"- **Branch / Commit:** `{git_branch}` (`{git_sha}`)",
        slice_desc,
        gate_desc,
        "",
        table_hdr,
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]

    def _pct(v: float | None) -> str:
        return "—" if v is None else f"{v * 100:.2f}%"

    def _pp(v: float | None) -> str:
        return "—" if v is None else f"{v:+.2f} pp"

    for rep in reports:
        d50 = rep.get("dev50") or {}
        d150 = rep.get("dev150") or {}
        d50_sr = d50.get("stage_recalls") or {}
        d150_sr = d150.get("stage_recalls") or {}
        d50_dense150 = (d50_sr.get("dense_only") or {}).get("r150")
        d50_fused150 = (d50_sr.get("fused_stage1") or {}).get("r150")
        d150_dense150 = (d150_sr.get("dense_only") or {}).get("r150")
        d150_fused150 = (d150_sr.get("fused_stage1") or {}).get("r150")
        delta_final = _pp_delta(d150.get("r_at_10"), base_final_r10)
        delta_s1 = _pp_delta(d150_fused150, base_s1_r150)
        leaks = int(d150.get("acl_leaks") or 0)
        if rep["arm"] == "gemma_legacy":
            verdict = "BASELINE"
        elif leaks == 0 and (
            (delta_final is not None and delta_final >= FINAL_R10_PROMOTE_DELTA * 100.0)
            or (delta_s1 is not None and delta_s1 >= STAGE1_R150_PROMOTE_DELTA * 100.0)
        ):
            verdict = "GO"
        else:
            verdict = "NO-GO"

        entry = {
            "recorded_at_utc": rep["recorded_at_utc"],
            "git_sha": git_sha,
            "git_branch": git_branch,
            "arm": rep["arm"],
            "model_id": rep["model_id"],
            "dimensions": rep["dimensions"],
            "embedding_space_id": rep["embedding_space_id"],
            "chunks_per_sec": rep["ingest"]["chunks_per_sec"],
            "embed_seconds": rep["ingest"]["embed_seconds"],
            "oracle_hnsw_recall_at_10": rep["oracle_hnsw_recall_at_10"],
            "dev50": d50,
            "dev150": d150,
            "delta_final_r10_pp": delta_final,
            "delta_stage1_r150_pp": delta_s1,
            "acl_leaks": leaks,
            "verdict": verdict,
        }
        jsonl_lines.append(json.dumps(entry))
        md_lines.append(
            f"| {rep['label']} | `{rep['model_id']}` | `{rep['dimensions']}` | "
            f"{rep['ingest']['chunks_per_sec']:.1f} | {_pct(rep['oracle_hnsw_recall_at_10'])} | "
            f"{_pct(d50_dense150)} | {_pct(d50_fused150)} | {_pct(d50.get('r_at_10'))} | "
            f"{_pct(d150_dense150)} | {_pct(d150_fused150)} | {_pct(d150.get('r_at_10'))} | "
            f"{_pct(d150.get('r_at_20'))} | {_pct(d150.get('semantic_r_at_10'))} | "
            f"{_pp(delta_final)} | {_pp(delta_s1)} | {leaks} | **{verdict}** |"
        )

    jsonl_path.write_text("\n".join(jsonl_lines) + "\n", encoding="utf-8")
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return jsonl_path, md_path
