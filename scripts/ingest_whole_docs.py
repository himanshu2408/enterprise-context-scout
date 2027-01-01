#!/usr/bin/env python3
"""Whole-doc loader (`whole_documents`) + non-destructive V1 HNSW m=24 builder.

Never hardcodes benchmark domain names inside Alembic migrations; all benchmark-specific
index construction lives here so production migrations stay strictly generic.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any
from uuid import UUID

import psycopg
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from context_scout.config import ScoutSettings
from context_scout.db.migrations_runner import run_alembic_upgrade
from context_scout.db.session import PoolRole, RLSConnectionManager
from context_scout.schemas.contracts import PrincipalContext, RoleType
from context_scout.whole_doc.hydrate import merge_duplicate_rows

UPSTREAM_COLLIDING_DOC_IDS: frozenset[str] = frozenset(
    {
        "dsid_6df52fdb96ae4edcb76464738bca3340",
        "dsid_feb1e9063ebb4947bb4f935393c01f0f",
        "dsid_8a0c5430bac64f8da21c2cee5a7f4df5",
        "dsid_f292876dbb47462d85997383af306490",
    }
)

DEFAULT_CLEAN_PARQUET = Path(".cache/context_scout/v3/lab/corpus/clean_whole_docs.parquet")
V1_BENCH_DOMAIN = "bench_redwood_512k"
BENCH_TENANT_ID = "11111111-2222-4333-8444-555555555555"
V1_HNSW_M24_INDEX = "idx_doc_chunks_bench_redwood_512k_hnsw_768_m24"
V1_HNSW_M16_INDEX = "idx_doc_chunks_bench_redwood_512k_hnsw_768"


def _escape_copy_text(val: str) -> str:
    return (
        val.replace("\x00", "")
        .replace("\\", "\\\\")
        .replace("\t", "\\t")
        .replace("\n", "\\n")
        .replace("\r", "\\r")
    )


def _format_pg_text_array(items: list[str]) -> str:
    escaped = ['"' + s.replace("\\", "\\\\").replace('"', '\\"') + '"' for s in items]
    return "{" + ",".join(escaped) + "}"


def _load_doc_acl_map(admin_url: str, *, tenant_id: str, domain_id: str) -> dict[str, list[str]]:
    """Reads per-doc allowed_scopes from doc_chunks so restricted ACL docs stay restricted."""
    acl_map: dict[str, list[str]] = {}
    with psycopg.connect(admin_url, autocommit=False) as conn:
        conn.execute("SET LOCAL statement_timeout = '0';")
        conn.execute(
            "SELECT set_config('app.tenant_id', %s, true), "
            "set_config('app.principal_scopes', 'system:connector_ingest', true);",
            (tenant_id,),
        )
        rows = conn.execute(
            "SELECT doc_id, allowed_scopes FROM doc_chunks "
            "WHERE tenant_id = %s AND domain_id = %s AND NOT is_stale "
            "GROUP BY doc_id, allowed_scopes;",
            (tenant_id, domain_id),
        ).fetchall()
    for did, scopes in rows:
        ds = str(did)
        sc = [str(s) for s in (scopes or [])]
        # Prefer the most restrictive non-empty scope list if duplicate rows ever differ
        if ds not in acl_map or len(sc) < len(acl_map[ds]):
            acl_map[ds] = sc
    return acl_map


def load_whole_docs(
    *,
    parquet_path: Path,
    tenant_id: str,
    domain_id: str,
    default_scopes: list[str],
    mirror_acl_from_domain: str | None = None,
    truncate_domain: bool = False,
    batch_size: int = 5000,
) -> dict[str, Any]:
    """Merges duplicate doc_ids deterministically and COPY-loads into whole_documents."""
    t0 = time.perf_counter()
    settings = ScoutSettings()
    acl_map: dict[str, list[str]] = {}
    if mirror_acl_from_domain:
        print(
            f"[ingest-whole-doc] mirroring ACL scopes from {mirror_acl_from_domain}...", flush=True
        )
        acl_map = _load_doc_acl_map(
            settings.db_admin_url, tenant_id=tenant_id, domain_id=mirror_acl_from_domain
        )
        non_pub = sum(1 for sc in acl_map.values() if "public_eng" not in sc)
        print(
            f"[ingest-whole-doc] acl_map={len(acl_map)} docs (restricted={non_pub})",
            flush=True,
        )

    if truncate_domain:
        with psycopg.connect(settings.db_admin_url, autocommit=True) as aconn:
            aconn.execute("SET statement_timeout = 0;")
            aconn.execute(
                "DELETE FROM whole_documents WHERE tenant_id = %s AND domain_id = %s;",
                (tenant_id, domain_id),
            )

    pool = RLSConnectionManager(settings.db_app_url, pool_role=PoolRole.INGESTION)
    ing_scopes = list(dict.fromkeys([*default_scopes, "system:connector_ingest"]))
    ing_principal = PrincipalContext(
        user_id="ingest_whole_docs",
        role=RoleType.DOMAIN_RESEARCHER,
        allowed_scopes=ing_scopes,
        tenant_id=UUID(str(tenant_id)),
    )

    pf = pq.ParquetFile(parquet_path)
    counts: dict[str, int] = defaultdict(int)
    for batch in pf.iter_batches(batch_size=32768, columns=["doc_id"]):
        for did in batch.column("doc_id").to_pylist():
            counts[str(did)] += 1
    dup_ids = {d for d, c in counts.items() if c > 1}
    print(
        f"[ingest-whole-doc] total_rows={sum(counts.values())} unique_docs={len(counts)} "
        f"dup_doc_ids={len(dup_ids)}",
        flush=True,
    )

    dup_buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
    loaded = 0
    buf_rows: list[dict[str, Any]] = []

    def _flush(conn: psycopg.Connection[Any], rows: list[dict[str, Any]]) -> int:
        if not rows:
            return 0
        c_tid: list[str] = []
        c_dom: list[str] = []
        c_did: list[str] = []
        c_src: list[str] = []
        c_ttl: list[str] = []
        c_dh: list[str] = []
        c_txt: list[str] = []
        c_mrc: list[int] = []
        c_sha: list[str] = []
        c_len: list[int] = []
        c_sc: list[str] = []
        def_csv = ",".join(default_scopes)
        for r in rows:
            ds = str(r["doc_id"])
            content = str(r["content"]).replace("\x00", "")
            c_tid.append(tenant_id)
            c_dom.append(domain_id)
            c_did.append(ds)
            c_src.append(str(r.get("source_type") or "enterprise_doc").replace("\x00", ""))
            c_ttl.append(str(r.get("title") or "").replace("\x00", ""))
            c_dh.append(str(r.get("date_hint") or "").replace("\x00", ""))
            c_txt.append(content)
            c_mrc.append(int(r.get("merged_row_count", 1)))
            c_sha.append(hashlib.sha256(content.encode("utf-8")).hexdigest())
            c_len.append(len(content.split()))
            scopes = acl_map.get(ds)
            c_sc.append(",".join(scopes) if scopes else def_csv)
        conn.execute(
            "INSERT INTO whole_documents "
            "(tenant_id, domain_id, doc_id, source_type, doc_title, date_hint, content, "
            " merged_row_count, content_sha256, doc_len_tokens, allowed_scopes) "
            "SELECT u.tid::uuid, u.dom, u.did, u.src, u.ttl, u.dh, u.txt, u.mrc, u.sha, u.dlen, "
            "       string_to_array(u.sc_csv, ',') "
            "FROM unnest("
            "  %s::text[], %s::text[], %s::text[], %s::text[], %s::text[], %s::text[], "
            "  %s::text[], %s::int[], %s::text[], %s::int[], %s::text[]"
            ") AS u(tid, dom, did, src, ttl, dh, txt, mrc, sha, dlen, sc_csv) "
            "ON CONFLICT (tenant_id, domain_id, doc_id) DO NOTHING;",
            (c_tid, c_dom, c_did, c_src, c_ttl, c_dh, c_txt, c_mrc, c_sha, c_len, c_sc),
        )
        return len(rows)

    with pool.scoped_transaction(ing_principal, enable_hnsw_iterative_scan=False) as conn:
        conn.execute("SET LOCAL statement_timeout = '0';")
        conn.execute("SET LOCAL synchronous_commit = 'off';")
        cols = ["doc_id", "source_type", "title", "content"]
        for batch in pf.iter_batches(batch_size=16384, columns=cols):
            d_col = batch.column("doc_id").to_pylist()
            s_col = batch.column("source_type").to_pylist()
            t_col = batch.column("title").to_pylist()
            c_col = batch.column("content").to_pylist()
            for did, src, title, content in zip(d_col, s_col, t_col, c_col, strict=True):
                ds = str(did)
                row = {
                    "doc_id": ds,
                    "source_type": str(src or ""),
                    "title": str(title or ""),
                    "content": str(content or ""),
                }
                if ds in dup_ids:
                    dup_buckets[ds].append(row)
                else:
                    buf_rows.append(merge_duplicate_rows([row]))
                    if len(buf_rows) >= batch_size:
                        loaded += _flush(conn, buf_rows)
                        buf_rows.clear()
                        if loaded % 100000 == 0:
                            elapsed = time.perf_counter() - t0
                            print(
                                f"[ingest-whole-doc] loaded={loaded} elapsed={elapsed:.1f}s",
                                flush=True,
                            )
        for ds in sorted(dup_buckets):
            buf_rows.append(merge_duplicate_rows(dup_buckets[ds]))
        if buf_rows:
            loaded += _flush(conn, buf_rows)
            buf_rows.clear()

    with psycopg.connect(settings.db_admin_url, autocommit=True) as aconn:
        aconn.execute("SET statement_timeout = 0;")
        t_an = time.perf_counter()
        aconn.execute("ANALYZE whole_documents;")
        print(f"[ingest-whole-doc] ANALYZE done in {time.perf_counter() - t_an:.1f}s", flush=True)
        coll_rows = aconn.execute(
            "SELECT doc_id, merged_row_count FROM whole_documents "
            "WHERE tenant_id = %s AND domain_id = %s AND doc_id = ANY(%s::text[]) "
            "ORDER BY doc_id;",
            (tenant_id, domain_id, sorted(UPSTREAM_COLLIDING_DOC_IDS)),
        ).fetchall()
        acl_dist = aconn.execute(
            "SELECT allowed_scopes, count(*) FROM whole_documents "
            "WHERE tenant_id = %s AND domain_id = %s GROUP BY 1 ORDER BY 2 DESC;",
            (tenant_id, domain_id),
        ).fetchall()
    pool.close()
    return {
        "loaded_unique_docs": loaded,
        "dup_doc_ids": len(dup_ids),
        "colliding_verified": [(str(r[0]), int(r[1])) for r in coll_rows],
        "acl_distribution": [(list(r[0]), int(r[1])) for r in acl_dist],
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }


def build_v1_hnsw_m24_and_verify_planner() -> dict[str, Any]:
    """Builds non-destructive V1 halfvec(768) m=24 HNSW with COALESCE planner guard."""
    settings = ScoutSettings()
    t0 = time.perf_counter()
    with psycopg.connect(settings.db_admin_url, autocommit=True) as conn:
        conn.execute("SET statement_timeout = 0;")
        conn.execute("SET maintenance_work_mem = '6GB';")
        conn.execute("SET max_parallel_maintenance_workers = 4;")
        print(f"[hnsw-m24] building {V1_HNSW_M24_INDEX} CONCURRENTLY...", flush=True)
        conn.execute(
            f"CREATE INDEX CONCURRENTLY IF NOT EXISTS {V1_HNSW_M24_INDEX} "
            "ON doc_chunks USING hnsw ("
            "(COALESCE(embedding_halfvec::halfvec(768), embedding_halfvec::halfvec(768))) "
            "halfvec_cosine_ops) "
            "WITH (m = 24, ef_construction = 128) "
            f"WHERE domain_id = '{V1_BENCH_DOMAIN}' AND vector_dims(embedding_halfvec) = 768;"
        )
        conn.execute("ANALYZE doc_chunks;")
        build_s = round(time.perf_counter() - t0, 2)
        idx_sz = conn.execute(
            "SELECT pg_size_pretty(pg_relation_size(%s::regclass));",
            (V1_HNSW_M24_INDEX,),
        ).fetchone()
        vec_expr_sql = "array_fill(0.01, ARRAY[768])::halfvec(768)"
        plan_m24 = "\n".join(
            r[0]
            for r in conn.execute(
                "EXPLAIN (COSTS OFF) SELECT doc_id FROM doc_chunks "
                f"WHERE domain_id = '{V1_BENCH_DOMAIN}' AND vector_dims(embedding_halfvec) = 768 "
                "ORDER BY (COALESCE("
                "embedding_halfvec::halfvec(768), embedding_halfvec::halfvec(768)) "
                f"<=> {vec_expr_sql}) ASC LIMIT 20;"
            ).fetchall()
        )
        plan_m16 = "\n".join(
            r[0]
            for r in conn.execute(
                "EXPLAIN (COSTS OFF) SELECT doc_id FROM doc_chunks "
                f"WHERE domain_id = '{V1_BENCH_DOMAIN}' AND vector_dims(embedding_halfvec) = 768 "
                f"ORDER BY (embedding_halfvec::halfvec(768) <=> {vec_expr_sql}) ASC LIMIT 20;"
            ).fetchall()
        )
    uses_m24 = V1_HNSW_M24_INDEX in plan_m24
    uses_m16 = V1_HNSW_M16_INDEX in plan_m16 and V1_HNSW_M24_INDEX not in plan_m16
    sz = idx_sz[0] if idx_sz else "?"
    print(
        f"[hnsw-m24] built in {build_s}s size={sz} uses_m24={uses_m24} old_uses_m16={uses_m16}",
        flush=True,
    )
    if not uses_m24:
        raise RuntimeError(f"PG17 planner did NOT select {V1_HNSW_M24_INDEX}:\n{plan_m24}")
    return {
        "index_name": V1_HNSW_M24_INDEX,
        "index_size": str(sz),
        "build_s": build_s,
        "plan_m24_uses_m24": uses_m24,
        "plan_m16_uses_m16": uses_m16,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--parquet", type=Path, default=DEFAULT_CLEAN_PARQUET)
    parser.add_argument("--tenant-id", default=BENCH_TENANT_ID)
    parser.add_argument("--domain-id", default=V1_BENCH_DOMAIN)
    parser.add_argument("--mirror-acl-from", default=V1_BENCH_DOMAIN)
    parser.add_argument("--scopes", default="public_eng,public_docs")
    parser.add_argument("--migrate", action="store_true")
    parser.add_argument("--load-docs", action="store_true")
    parser.add_argument("--truncate-domain", action="store_true")
    parser.add_argument("--build-v1-hnsw-m24", action="store_true")
    args = parser.parse_args(argv)

    os.environ.setdefault("SCOUT_DB_POOL_MIN", "1")
    os.environ.setdefault("SCOUT_DB_POOL_MAX", "4")

    if args.migrate:
        s = ScoutSettings()
        run_alembic_upgrade(s.db_admin_url, target_revision="head", app_db_url=s.db_app_url)
        print("[migrate] alembic upgrade head complete", flush=True)

    if args.load_docs:
        scopes = [x.strip() for x in args.scopes.split(",") if x.strip()]
        res = load_whole_docs(
            parquet_path=args.parquet,
            tenant_id=args.tenant_id,
            domain_id=args.domain_id,
            default_scopes=scopes,
            mirror_acl_from_domain=args.mirror_acl_from or None,
            truncate_domain=args.truncate_domain,
        )
        print("[ingest-whole-doc] result:", res, flush=True)

    if args.build_v1_hnsw_m24:
        res_idx = build_v1_hnsw_m24_and_verify_planner()
        print("[hnsw-m24] result:", res_idx, flush=True)

    if not (args.migrate or args.load_docs or args.build_v1_hnsw_m24):
        parser.error("Specify --migrate, --load-docs, and/or --build-v1-hnsw-m24")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
