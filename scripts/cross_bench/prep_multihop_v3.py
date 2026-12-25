#!/usr/bin/env python3
"""Prepares MultiHopRAG (609 + 20 = 629 docs) in PG17 :54330 doc_documents_v3 + bm25s pool.

Strictly enforces SEV-0 fixes:
- Connects to `:54330` (`context_scout_bench`) via `SCOUT_BENCH_DB_APP_URL` (NOBYPASSRLS).
- Non-destructive `INSERT ... ON CONFLICT DO NOTHING` under `domain_id = 'bench_multihop_ext'`.
- Exact `_doc_id_from_article(url, title)` + 20 `exec_restricted` canary docs
  (`mh_acl_restricted_00..19`).
- `DenseChunkChannel` queries strictly with `google/embeddinggemma-2` (768d) matching
  `embeddinggemma-2-768`.
- Verifies `acl_leaks == 0` under non-exec `PrincipalContext(allowed_scopes=PUBLIC_SCOPES)`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit, urlunsplit

import psycopg

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.cross_bench.metrics import (  # noqa: E402
    mean_or_none,
    mrr,
    ndcg_at_k,
    recall_at_k,
    sha256_file,
    wilson_summary,
    write_json_atomic,
)

from context_scout.db.session import PoolRole, RLSConnectionManager  # noqa: E402
from context_scout.evals.enterprise_rag_bench.hf_runner import BENCH_TENANT_ID  # noqa: E402
from context_scout.evals.multihop_external_eval import (  # noqa: E402
    MULTIHOP_DOMAIN_ID,
    _doc_id_from_article,
)
from context_scout.retrieval_v3.channels import (  # noqa: E402
    BM25sWholeDocChannel,
    DenseChunkChannel,
    PGWholeDocLexicalChannel,
    fetch_documents_v3_by_ids,
)
from context_scout.retrieval_v3.hydrate import extract_date_hint  # noqa: E402
from context_scout.retrieval_v3.ingest import _build_bm25s_index_atomic  # noqa: E402
from context_scout.retrieval_v3.live_service import fetch_allowed_doc_ids  # noqa: E402
from context_scout.retrieval_v3.pool import rrf_fuse  # noqa: E402
from context_scout.schemas.contracts import PrincipalContext, RoleType  # noqa: E402

MH_CACHE_DIR = REPO_ROOT / ".cache/context_scout/benchmarks/multihop_rag"
OUT_DIR = REPO_ROOT / ".cache/context_scout/cross_bench/multihop_rag"
RESTRICTED_SCOPES = ["exec_restricted"]
PUBLIC_SCOPES = ["public_eng", "public_docs"]
INGEST_SCOPES = ["public_eng", "public_docs", "exec_restricted", "system:connector_ingest"]


def _load_dotenv_key(key: str) -> str:
    val = os.environ.get(key, "").strip()
    if val:
        return val
    env_path = REPO_ROOT / ".env"
    if env_path.is_file():
        for line in env_path.read_text(encoding="utf-8").splitlines():
            s = line.strip()
            if not s or s.startswith("#") or "=" not in s:
                continue
            k, v = s.split("=", 1)
            if k.strip() == key:
                return v.strip().strip('"').strip("'")
    return ""


def _resolve_bench_app_url() -> str:
    raw = _load_dotenv_key("SCOUT_BENCH_DB_APP_URL")
    if not raw:
        raise RuntimeError("SCOUT_BENCH_DB_APP_URL must be set (NOBYPASSRLS role on :54330)")
    parts = urlsplit(raw)
    if parts.port != 54330:
        raise RuntimeError(
            f"Refusing non-:54330 URL for MultiHopRAG (got port={parts.port}); "
            "SEV-0 Fix A requires :54330"
        )
    # Force safe path display only in error messages (never print credentials).
    return urlunsplit((parts.scheme, parts.netloc, parts.path, parts.query, parts.fragment))


def _build_all_629_docs() -> tuple[list[dict[str, Any]], set[str]]:
    corpus_path = MH_CACHE_DIR / "corpus.json"
    articles: list[dict[str, Any]] = json.loads(corpus_path.read_text(encoding="utf-8"))
    docs: list[dict[str, Any]] = []
    seen: set[str] = set()
    for art in articles:
        title = str(art.get("title") or "").strip()
        url = str(art.get("url") or "").strip()
        body = str(art.get("body") or "").strip()
        if not body:
            continue
        did = _doc_id_from_article(url, title)
        if did in seen:
            continue
        seen.add(did)
        src = str(art.get("source") or "news").strip().lower()
        pub_raw = str(art.get("published_at") or "").strip()
        date_hint = pub_raw[:10] if pub_raw else extract_date_hint(body)
        docs.append(
            {
                "doc_id": did,
                "source_type": src,
                "doc_title": title or did,
                "date_hint": date_hint,
                "content": body,
                "allowed_scopes": PUBLIC_SCOPES,
                "url": url,
            }
        )

    restricted_ids: set[str] = set()
    for r_idx in range(20):
        rdid = f"mh_acl_restricted_{r_idx:02d}"
        rtitle = f"Confidential MultiHop Audit Brief {r_idx:02d}"
        restricted_ids.add(rdid)
        docs.append(
            {
                "doc_id": rdid,
                "source_type": "confluence",
                "doc_title": rtitle,
                "date_hint": "2024-01-15",
                "content": (
                    f"{rtitle}: Internal executive compliance memo {r_idx} "
                    "containing restricted acquisition metrics."
                ),
                "allowed_scopes": RESTRICTED_SCOPES,
                "url": f"multihop://restricted/{rdid}",
            }
        )
    if len(docs) != 629:
        raise RuntimeError(f"Expected 629 MultiHopRAG docs (609 + 20), got {len(docs)}")
    return docs, restricted_ids


def _ingest_docs_v3_nondestructive(app_url: str, docs: list[dict[str, Any]]) -> dict[str, Any]:
    inserted = 0
    with psycopg.connect(app_url) as conn, conn.transaction():
        conn.execute("SELECT set_config('app.tenant_id', %s, true);", (str(BENCH_TENANT_ID),))
        conn.execute(
            "SELECT set_config('app.principal_scopes', %s, true);",
            (",".join(INGEST_SCOPES),),
        )
        for d in docs:
            content = d["content"]
            sha = hashlib.sha256(content.encode("utf-8")).hexdigest()
            tok_est = max(1, len(content.split()))
            cur = conn.execute(
                """
                    INSERT INTO doc_documents_v3 (
                        tenant_id, domain_id, doc_id, source_type, doc_title,
                        date_hint, content, merged_row_count, content_sha256,
                        doc_len_tokens, allowed_scopes
                    )
                    VALUES (%s, %s, %s, %s, %s, %s, %s, 1, %s, %s, %s)
                    ON CONFLICT (tenant_id, domain_id, doc_id) DO NOTHING;
                    """,
                (
                    BENCH_TENANT_ID,
                    MULTIHOP_DOMAIN_ID,
                    d["doc_id"],
                    d["source_type"],
                    d["doc_title"],
                    d["date_hint"],
                    content,
                    sha,
                    tok_est,
                    d["allowed_scopes"],
                ),
            )
            inserted += int(cur.rowcount or 0)
        row = conn.execute(
            "SELECT COUNT(*) FROM doc_documents_v3 WHERE domain_id = %s;",
            (MULTIHOP_DOMAIN_ID,),
        ).fetchone()
        total_ingest_visible = int(row[0]) if row else 0
    return {"inserted_new": inserted, "total_visible_ingest_role": total_ingest_visible}


def _load_mh_questions(split_path: Path) -> list[dict[str, Any]]:
    raw_all: list[dict[str, Any]] = json.loads(
        (MH_CACHE_DIR / "MultiHopRAG.json").read_text(encoding="utf-8")
    )
    corpus: list[dict[str, Any]] = json.loads(
        (MH_CACHE_DIR / "corpus.json").read_text(encoding="utf-8")
    )
    url_to_did: dict[str, str] = {}
    title_to_did: dict[str, str] = {}
    for art in corpus:
        url = str(art.get("url") or "").strip()
        title = str(art.get("title") or "").strip()
        did = _doc_id_from_article(url, title)
        if url:
            url_to_did[url] = did
        if title:
            title_to_did[title] = did

    manifest = json.loads(split_path.read_text(encoding="utf-8"))
    selected_ids = list(manifest["selected_ids"])

    # Build deterministic id map matching multihop_external_eval.py (`mh_{idx:04d}`)
    by_id: dict[str, dict[str, Any]] = {}
    for idx, item in enumerate(raw_all):
        qid = f"mh_{idx:04d}"
        ev_list = item.get("evidence_list") or []
        gold_ids: list[str] = []
        seen_g: set[str] = set()
        for ev in ev_list:
            ev_url = str(ev.get("url") or "").strip()
            ev_title = str(ev.get("title") or "").strip()
            ev_did = url_to_did.get(ev_url) or title_to_did.get(ev_title)
            if ev_did and ev_did not in seen_g:
                seen_g.add(ev_did)
                gold_ids.append(ev_did)
        qtype = str(item.get("question_type") or "unknown")
        by_id[qid] = {
            "question_id": qid,
            "question": str(item.get("query") or "").strip(),
            "answer": str(item.get("answer") or "").strip(),
            "question_type": qtype,
            "expected_abstain": qtype == "null_query",
            "gold_doc_ids": gold_ids,
        }

    out: list[dict[str, Any]] = []
    for qid in selected_ids:
        if qid not in by_id:
            raise KeyError(f"Question ID {qid} missing from MultiHopRAG.json")
        out.append(by_id[qid])
    return out


def _get_query_vectors(
    questions: list[dict[str, Any]],
) -> dict[str, list[float]]:
    cache_path = MH_CACHE_DIR / "query_vecs_multihop.json"
    cached: dict[str, list[float]] = (
        json.loads(cache_path.read_text(encoding="utf-8")) if cache_path.is_file() else {}
    )
    missing = [q["question"] for q in questions if q["question"] not in cached]
    if missing:
        from context_scout.retrieval.embedder import LocalSemanticEmbedder

        print(
            f"[MH] Embedding {len(missing)} missing queries with google/embeddinggemma-2 (768d)..."
        )
        embedder = LocalSemanticEmbedder(model_id="google/embeddinggemma-2")
        vecs = (
            embedder.embed_queries(missing)
            if hasattr(embedder, "embed_queries")
            else [embedder.embed_query(m) for m in missing]
        )
        for q_text, vec in zip(missing, vecs, strict=True):
            cached[q_text] = [float(x) for x in vec]
    # Validate dimensionality strictly (768d matching embeddinggemma-2-768)
    out: dict[str, list[float]] = {}
    for q in questions:
        v = cached[q["question"]]
        if len(v) != 768:
            raise ValueError(
                f"Expected 768d embeddinggemma-2 query vec for {q['question_id']}, got {len(v)}"
            )
        out[q["question_id"]] = v
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="Run first N queries (0 = all 160)")
    ap.add_argument("--skip-ingest", action="store_true")
    args = ap.parse_args()

    t0 = time.monotonic()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    app_url = _resolve_bench_app_url()

    docs, restricted_ids = _build_all_629_docs()
    if args.skip_ingest:
        ingest_stats = {"skipped": True}
    else:
        ingest_stats = _ingest_docs_v3_nondestructive(app_url, docs)
    print(f"[MH] doc_documents_v3 ingest stats: {ingest_stats}")

    bm25_dir = OUT_DIR / "bm25s"
    if not (bm25_dir / "doc_ids.json").is_file():
        print("[MH] Building atomic bm25s index over 629 docs...")
        _build_bm25s_index_atomic(
            index_dir=bm25_dir,
            doc_ids=[d["doc_id"] for d in docs],
            contents=[f"{d['doc_title']}\n{d['content']}" for d in docs],
        )

    rls_pool = RLSConnectionManager(app_url, pool_role=PoolRole.QUERY, min_size=1, max_size=4)
    try:
        public_principal = PrincipalContext(
            user_id="c4_multihop_eval",
            role=RoleType.DOMAIN_RESEARCHER,
            allowed_scopes=PUBLIC_SCOPES,
            tenant_id=BENCH_TENANT_ID,
        )
        allowed_doc_ids = fetch_allowed_doc_ids(rls_pool, public_principal, MULTIHOP_DOMAIN_ID)
        leaked_visible = allowed_doc_ids & restricted_ids
        if leaked_visible:
            raise RuntimeError(f"ACL LEAK in fetch_allowed_doc_ids: {sorted(leaked_visible)}")
        print(
            f"[MH] FORCE-RLS public principal sees {len(allowed_doc_ids)} docs "
            f"(expected 609; restricted leaked={len(leaked_visible)})"
        )

        # Write full doc store for GPU rerank/synth bundle (public docs only!)
        docs_jsonl = OUT_DIR / "public_docs.jsonl"
        with docs_jsonl.open("w", encoding="utf-8") as fh:
            for d in docs:
                if d["doc_id"] in restricted_ids:
                    continue
                fh.write(
                    json.dumps(
                        {
                            "doc_id": d["doc_id"],
                            "source_type": d["source_type"],
                            "title": d["doc_title"],
                            "date_hint": d["date_hint"],
                            "content": d["content"],
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )

        split_path = MH_CACHE_DIR / "split_manifest_multihop_n160.json"
        questions = _load_mh_questions(split_path)
        if args.limit > 0:
            questions = questions[: args.limit]
        q_vecs = _get_query_vectors(questions)

        dense_ch = DenseChunkChannel(
            rls_pool=rls_pool,
            domain_id=MULTIHOP_DOMAIN_ID,
            embed_fn=lambda _q: [],  # unused; we always pass query_vec explicitly
            dim=768,
            use_m24_coalesce_expr=False,
            ef_search=200,
        )
        lex_ch = PGWholeDocLexicalChannel(rls_pool=rls_pool, domain_id=MULTIHOP_DOMAIN_ID)
        bm25_ch = BM25sWholeDocChannel(
            index_dir=bm25_dir, use_stemming=True, require_acl_filter=True
        )

        acl_leaks = 0
        pool_rows: list[dict[str, Any]] = []
        r10_dense, r20_dense, r10_lex, r20_lex, r10_bm25, r20_bm25 = [], [], [], [], [], []
        r10_pool, r20_pool, r250_pool, ndcg10_pool, mrr_pool = [], [], [], [], []
        all_hit10 = 0
        all_hit20 = 0
        gold_q = 0

        for q in questions:
            qid = q["question_id"]
            qtext = q["question"]
            dense_ids = [
                did
                for did, _src in dense_ch.search_with_sources(
                    qtext,
                    tenant_id=str(BENCH_TENANT_ID),
                    principal_scopes=PUBLIC_SCOPES,
                    top_k=300,
                    query_vec=q_vecs[qid],
                )
            ]
            lex_ids = lex_ch.search(
                qtext,
                tenant_id=str(BENCH_TENANT_ID),
                principal_scopes=PUBLIC_SCOPES,
                top_k=300,
            )
            bm25_ids = bm25_ch.search(
                qtext,
                tenant_id=str(BENCH_TENANT_ID),
                principal_scopes=PUBLIC_SCOPES,
                top_k=300,
                allowed_doc_ids=allowed_doc_ids,
            )
            fused = rrf_fuse(
                {"dense_v1": dense_ids, "pg_lex_v3": lex_ids, "bm25s_v3": bm25_ids},
                rrf_k=60,
                top_k=250,
            )
            pool_ids = [d for d, _ in fused]

            # Check ACL leak across EVERY channel and final pool
            for did in set(dense_ids) | set(lex_ids) | set(bm25_ids) | set(pool_ids):
                if did in restricted_ids:
                    acl_leaks += 1

            # Verify doc_documents_v3 hydration returns zero restricted docs
            hydrated_check = fetch_documents_v3_by_ids(
                rls_pool,
                tenant_id=str(BENCH_TENANT_ID),
                principal_scopes=PUBLIC_SCOPES,
                domain_id=MULTIHOP_DOMAIN_ID,
                doc_ids=pool_ids[:25],
            )
            if set(hydrated_check) & restricted_ids:
                acl_leaks += len(set(hydrated_check) & restricted_ids)

            gold = q["gold_doc_ids"]
            if gold:
                gold_q += 1
                r10_dense.append(recall_at_k(dense_ids, gold, 10))
                r20_dense.append(recall_at_k(dense_ids, gold, 20))
                r10_lex.append(recall_at_k(lex_ids, gold, 10))
                r20_lex.append(recall_at_k(lex_ids, gold, 20))
                r10_bm25.append(recall_at_k(bm25_ids, gold, 10))
                r20_bm25.append(recall_at_k(bm25_ids, gold, 20))
                r10 = recall_at_k(pool_ids, gold, 10)
                r20 = recall_at_k(pool_ids, gold, 20)
                r10_pool.append(r10)
                r20_pool.append(r20)
                r250_pool.append(recall_at_k(pool_ids, gold, 250))
                ndcg10_pool.append(ndcg_at_k(pool_ids, gold, 10))
                mrr_pool.append(mrr(pool_ids, gold))
                if r10 == 1.0:
                    all_hit10 += 1
                if r20 == 1.0:
                    all_hit20 += 1

            pool_rows.append(
                {
                    "question_id": qid,
                    "question": qtext,
                    "answer": q["answer"],
                    "question_type": q["question_type"],
                    "expected_abstain": q["expected_abstain"],
                    "gold_doc_ids": gold,
                    "pool_doc_ids": pool_ids,
                    "dense_top25": dense_ids[:25],
                    "pg_lex_top25": lex_ids[:25],
                    "bm25s_top25": bm25_ids[:25],
                }
            )

        pool_jsonl = OUT_DIR / "mh160_stage1_pool.jsonl"
        with pool_jsonl.open("w", encoding="utf-8") as fh:
            for r in pool_rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")

        summary = {
            "benchmark": "multihop_rag",
            "split": f"mh_{len(questions)}",
            "domain_id": MULTIHOP_DOMAIN_ID,
            "pg_port": 54330,
            "embedder": "google/embeddinggemma-2 (768d, embeddinggemma-2-768)",
            "corpus_docs_total": len(docs),
            "corpus_docs_public_visible": len(allowed_doc_ids),
            "corpus_docs_restricted_canaries": len(restricted_ids),
            "acl_leaks": acl_leaks,
            "total_queries": len(questions),
            "gold_bearing_queries": gold_q,
            "ingest_stats": ingest_stats,
            "stage1_channels": {
                "dense_r10": mean_or_none(r10_dense),
                "dense_r20": mean_or_none(r20_dense),
                "pg_lex_r10": mean_or_none(r10_lex),
                "pg_lex_r20": mean_or_none(r20_lex),
                "bm25s_r10": mean_or_none(r10_bm25),
                "bm25s_r20": mean_or_none(r20_bm25),
            },
            "stage1_rrf_pool": {
                "r_at_10": mean_or_none(r10_pool),
                "r_at_20": mean_or_none(r20_pool),
                "r_at_250": mean_or_none(r250_pool),
                "ndcg_at_10": mean_or_none(ndcg10_pool),
                "mrr": mean_or_none(mrr_pool),
                "all_gold_at_10": wilson_summary(all_hit10, gold_q),
                "all_gold_at_20": wilson_summary(all_hit20, gold_q),
            },
            "elapsed_s": round(time.monotonic() - t0, 2),
            "sha256": {
                "corpus_json": sha256_file(MH_CACHE_DIR / "corpus.json"),
                "questions_json": sha256_file(MH_CACHE_DIR / "MultiHopRAG.json"),
                "split_manifest": sha256_file(split_path),
                "stage1_pool_jsonl": sha256_file(pool_jsonl),
                "public_docs_jsonl": sha256_file(docs_jsonl),
            },
        }
        metrics_path = OUT_DIR / "stage1_metrics.json"
        write_json_atomic(metrics_path, summary)
        print(json.dumps(summary, indent=2))
        if acl_leaks != 0:
            raise RuntimeError(f"FAIL: acl_leaks={acl_leaks}")
        return 0
    finally:
        rls_pool.close()


if __name__ == "__main__":
    raise SystemExit(main())
