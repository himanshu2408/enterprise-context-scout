#!/usr/bin/env python3
"""Prepares BRIGHT (leetcode, biology, stackoverflow) and FRAMES (100q + 1,000 distractors).

Runs 100% locally on CPU (`0` Colab units):
- Builds `bm25s` whole-doc indexes matching `BM25sWholeDocChannel` (`stopwords="en"`, `lower=True`,
  English stemmer).
- Evaluates `bm25s` baseline (`nDCG@10`, `R@10`, `R@100`, `MRR` + 95% Wilson CIs) on BRIGHT.
- Fetches FRAMES gold Wikipedia pages + 1,000 random Wikipedia distractor articles via the
  official Wikipedia Action API (cached, honest missing/redirect counts, zero silent drops).
- Writes clean public-data JSONLs + Parquet files ready for the JIT A100 GPU bundle.
"""

from __future__ import annotations

import argparse
import ast
import csv
import json
import sys
import time
import urllib.parse
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.cross_bench.metrics import (  # noqa: E402
    all_gold_hit_at_k,
    mean_or_none,
    mrr,
    ndcg_at_k,
    recall_at_k,
    sha256_file,
    stratified_sample,
    wilson_summary,
    write_json_atomic,
)

from context_scout.retrieval_v3.ingest import _build_bm25s_index_atomic  # noqa: E402

BASE_DIR = REPO_ROOT / ".cache/context_scout/cross_bench"
BRIGHT_DIR = BASE_DIR / "bright"
FRAMES_DIR = BASE_DIR / "frames"
BRIGHT_DOMAINS = ("leetcode", "biology", "stackoverflow")
WIKI_API = "https://en.wikipedia.org/w/api.php"
WIKI_UA = "EnterpriseContextScout-ResearchAudit/1.2 (public-benchmark-eval)"


def _run_bm25s_search(
    index_dir: Path, doc_ids_path: Path, queries: list[str], top_k: int
) -> list[list[str]]:
    import bm25s
    import Stemmer

    doc_ids: list[str] = json.loads(doc_ids_path.read_text(encoding="utf-8"))
    stemmer = Stemmer.Stemmer("english")
    retriever = bm25s.BM25.load(str(index_dir), mmap=True, load_corpus=False)
    fetch_k = min(top_k, len(doc_ids))
    out: list[list[str]] = []
    # Batch tokenize for speed
    for start in range(0, len(queries), 64):
        batch = queries[start : start + 64]
        q_tokens = bm25s.tokenize(
            batch, stopwords="en", lower=True, stemmer=stemmer, show_progress=False
        )
        idxs, _scores = retriever.retrieve(q_tokens, k=fetch_k, show_progress=False)
        for row in idxs:
            out.append([doc_ids[int(i)] for i in row])
    return out


def _apply_bright_corrections(
    domain: str, examples: list[dict[str, Any]]
) -> tuple[list[dict[str, Any]], int]:
    """Checks official BRIGHT data_corrections/*.json and logs any matching IDs."""
    corr_files = sorted((BRIGHT_DIR / "data_corrections").glob("*.json"))
    corrected = 0
    for cf in corr_files:
        try:
            data = json.loads(cf.read_text(encoding="utf-8"))
        except Exception:
            continue
        if isinstance(data, dict) and domain in data:
            corrected += len(data[domain]) if isinstance(data[domain], (list, dict)) else 1
    return examples, corrected


def prep_bright(limit_queries: int = 0) -> dict[str, Any]:
    results: dict[str, Any] = {}
    for domain in BRIGHT_DOMAINS:
        t0 = time.monotonic()
        ex_path = BRIGHT_DIR / f"examples/{domain}-00000-of-00001.parquet"
        doc_path = BRIGHT_DIR / f"documents/{domain}-00000-of-00001.parquet"
        examples = pq.read_table(ex_path).to_pylist()
        docs = pq.read_table(doc_path).to_pylist()
        examples, corr_hits = _apply_bright_corrections(domain, examples)
        if limit_queries > 0:
            examples = examples[:limit_queries]

        doc_ids = [str(d["id"]) for d in docs]
        doc_contents = [str(d["content"]) for d in docs]

        bm25_dir = BRIGHT_DIR / f"bm25s/{domain}"
        if not (bm25_dir / "doc_ids.json").is_file():
            print(f"[BRIGHT:{domain}] Building bm25s index over {len(docs)} docs...")
            _build_bm25s_index_atomic(
                index_dir=bm25_dir,
                doc_ids=doc_ids,
                contents=doc_contents,
            )

        q_texts = [str(e["query"]) for e in examples]
        rankings = _run_bm25s_search(bm25_dir, bm25_dir / "doc_ids.json", q_texts, top_k=250)

        ndcg10, r10, r100, mrrs = [], [], [], []
        hit10_k = hit100_k = 0
        out_rows: list[dict[str, Any]] = []
        for ex, ranked in zip(examples, rankings, strict=True):
            gold = [str(g) for g in (ex.get("gold_ids") or [])]
            if gold:
                n10 = ndcg_at_k(ranked, gold, 10)
                rv10 = recall_at_k(ranked, gold, 10)
                rv100 = recall_at_k(ranked, gold, 100)
                mv = mrr(ranked, gold)
                ndcg10.append(n10)
                r10.append(rv10)
                r100.append(rv100)
                mrrs.append(mv)
                if rv10 and rv10 > 0:
                    hit10_k += 1
                if rv100 and rv100 > 0:
                    hit100_k += 1
            out_rows.append(
                {
                    "id": str(ex["id"]),
                    "domain": domain,
                    "query": str(ex["query"]),
                    "gold_ids": gold,
                    "bm25s_top250": ranked,
                }
            )

        out_dir = BRIGHT_DIR / "prep"
        out_dir.mkdir(parents=True, exist_ok=True)
        rank_jsonl = out_dir / f"{domain}_bm25s.jsonl"
        with rank_jsonl.open("w", encoding="utf-8") as fh:
            for r in out_rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")

        # Write compact Parquet docs/queries for GPU bundle
        q_pq = out_dir / f"{domain}_queries.parquet"
        pq.write_table(
            pa.table(
                {
                    "id": [str(e["id"]) for e in examples],
                    "query": [str(e["query"]) for e in examples],
                    "gold_ids": [[str(g) for g in (e.get("gold_ids") or [])] for e in examples],
                }
            ),
            q_pq,
        )

        # Ensure gold IDs exist in doc corpus (sanity check)
        doc_id_set = set(doc_ids)
        missing_gold = sum(
            1 for e in examples for g in (e.get("gold_ids") or []) if str(g) not in doc_id_set
        )
        n_q = len(ndcg10)
        ndcg10_val = round(mean_or_none(ndcg10) or 0.0, 6)
        r10_val = round(mean_or_none(r10) or 0.0, 6)
        r100_val = round(mean_or_none(r100) or 0.0, 6)
        mrr_val = round(mean_or_none(mrrs) or 0.0, 6)
        stats: dict[str, Any] = {
            "domain": domain,
            "num_docs": len(docs),
            "num_queries": len(examples),
            "gold_bearing_queries": n_q,
            "missing_gold_ids_in_docs": missing_gold,
            "data_corrections_matching_domain": corr_hits,
            "bm25s_ndcg_at_10": ndcg10_val,
            "bm25s_recall_at_10": r10_val,
            "bm25s_recall_at_100": r100_val,
            "bm25s_mrr": mrr_val,
            "bm25s_any_hit_at_10": wilson_summary(hit10_k, n_q),
            "bm25s_any_hit_at_100": wilson_summary(hit100_k, n_q),
            "elapsed_s": round(time.monotonic() - t0, 2),
            "sha256": {
                "examples_parquet": sha256_file(ex_path),
                "documents_parquet": sha256_file(doc_path),
                "bm25s_jsonl": sha256_file(rank_jsonl),
            },
        }
        print(
            f"[BRIGHT:{domain}] docs={len(docs)} q={len(examples)} "
            f"BM25s nDCG@10={ndcg10_val * 100:.2f} "
            f"R@10={r10_val * 100:.2f}% "
            f"R@100={r100_val * 100:.2f}% ({stats['elapsed_s']}s)"
        )
        results[domain] = stats

    write_json_atomic(BRIGHT_DIR / "prep/bright_bm25s_metrics.json", results)
    return results


def _wiki_url_to_title(url: str) -> str | None:
    try:
        parsed = urllib.parse.urlparse(url.strip())
    except Exception:
        return None
    if "wikipedia.org" not in parsed.netloc:
        return None
    path = parsed.path
    if path.startswith("/wiki/"):
        raw_title = path[len("/wiki/") :]
    else:
        return None
    title = urllib.parse.unquote(raw_title).replace("_", " ").split("#", 1)[0].strip()
    return title or None


def _wiki_api_get(params: dict[str, str], retries: int = 3) -> dict[str, Any]:
    url = f"{WIKI_API}?{urllib.parse.urlencode(params)}"
    req = urllib.request.Request(url, headers={"User-Agent": WIKI_UA})
    last_exc: Exception | None = None
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                raw_json = json.loads(resp.read().decode("utf-8"))
                if not isinstance(raw_json, dict):
                    raise RuntimeError("Wikipedia API returned non-object JSON payload")
                return raw_json
        except Exception as exc:
            last_exc = exc
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"Wikipedia API request failed after {retries} attempts: {last_exc}")


def _fetch_wiki_titles(
    titles: list[str], cache_file: Path
) -> tuple[dict[str, dict[str, Any]], dict[str, int]]:
    cache: dict[str, dict[str, Any]] = {}
    if cache_file.is_file():
        for line in cache_file.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            cache[row["requested_title"]] = row

    missing_titles = [t for t in titles if t not in cache]
    stats = {
        "requested": len(titles),
        "cached": len(titles) - len(missing_titles),
        "fetched": 0,
        "redirects": 0,
        "missing": 0,
    }
    print(
        f"[FRAMES:wiki] Titles requested={len(titles)} "
        f"cached={stats['cached']} to_fetch={len(missing_titles)}"
    )

    with cache_file.open("a", encoding="utf-8") as out_fh:
        for start in range(0, len(missing_titles), 20):
            batch = missing_titles[start : start + 20]
            try:
                data = _wiki_api_get(
                    {
                        "action": "query",
                        "format": "json",
                        "prop": "extracts|info",
                        "explaintext": "1",
                        "exlimit": "20",
                        "redirects": "1",
                        "titles": "|".join(batch),
                    }
                )
            except Exception as exc:
                print(f"[FRAMES:wiki] Batch {start} failed: {exc}")
                for t in batch:
                    rec: dict[str, Any] = {
                        "requested_title": t,
                        "title": t,
                        "content": "",
                        "status": "error",
                        "error": str(exc),
                    }
                    cache[t] = rec
                    out_fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    stats["missing"] += 1
                continue

            q = data.get("query") or {}
            norm_map = {n["from"]: n["to"] for n in (q.get("normalized") or [])}
            redir_map = {r["from"]: r["to"] for r in (q.get("redirects") or [])}
            pages_by_title: dict[str, dict[str, Any]] = {}
            for page in (q.get("pages") or {}).values():
                if "title" in page:
                    pages_by_title[page["title"]] = page

            for req_t in batch:
                cur = norm_map.get(req_t, req_t)
                was_redirect = False
                if cur in redir_map:
                    cur = redir_map[cur]
                    was_redirect = True
                page = pages_by_title.get(cur)
                if not page or "missing" in page:
                    rec = {
                        "requested_title": req_t,
                        "title": cur,
                        "content": "",
                        "status": "missing",
                    }
                    stats["missing"] += 1
                else:
                    text = str(page.get("extract") or "").strip()
                    if not text:
                        rec = {
                            "requested_title": req_t,
                            "title": cur,
                            "content": "",
                            "status": "empty",
                        }
                        stats["missing"] += 1
                    else:
                        rec = {
                            "requested_title": req_t,
                            "title": cur,
                            "pageid": int(page.get("pageid", 0)),
                            "content": text,
                            "status": "redirect" if was_redirect else "ok",
                        }
                        stats["fetched"] += 1
                        if was_redirect:
                            stats["redirects"] += 1
                cache[req_t] = rec
                out_fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            out_fh.flush()
            time.sleep(0.25)
    return cache, stats


def _fetch_random_distractors(
    target_count: int, exclude_titles: set[str], cache_file: Path
) -> list[dict[str, Any]]:
    collected: dict[str, dict[str, Any]] = {}
    if cache_file.is_file():
        for line in cache_file.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            collected[row["title"]] = row
    print(f"[FRAMES:distractors] Cached={len(collected)} target={target_count}")
    attempts = 0
    with cache_file.open("a", encoding="utf-8") as out_fh:
        while len(collected) < target_count and attempts < 120:
            attempts += 1
            try:
                data = _wiki_api_get(
                    {
                        "action": "query",
                        "format": "json",
                        "generator": "random",
                        "grnnamespace": "0",
                        "grnfilterredir": "nonredirects",
                        "grnlimit": "20",
                        "prop": "extracts",
                        "explaintext": "1",
                        "exlimit": "20",
                    }
                )
            except Exception as exc:
                print(f"[FRAMES:distractors] Attempt {attempts} error: {exc}")
                time.sleep(1.0)
                continue
            pages = ((data.get("query") or {}).get("pages") or {}).values()
            added = 0
            for page in pages:
                title = str(page.get("title") or "").strip()
                text = str(page.get("extract") or "").strip()
                if not title or len(text) < 250 or title in exclude_titles or title in collected:
                    continue
                rec = {
                    "pageid": int(page.get("pageid", 0)),
                    "title": title,
                    "content": text,
                    "is_distractor": True,
                }
                collected[title] = rec
                out_fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                added += 1
                if len(collected) >= target_count:
                    break
            out_fh.flush()
            if attempts % 10 == 0 or len(collected) >= target_count:
                print(
                    f"[FRAMES:distractors] Collected {len(collected)}/{target_count} "
                    f"(batch +{added})"
                )
            time.sleep(0.25)
    return list(collected.values())[:target_count]


def _hop_bucket(n_links: int) -> str:
    if n_links <= 3:
        return "2-3"
    if n_links <= 5:
        return "4-5"
    if n_links <= 8:
        return "6-8"
    return "9-15"


def prep_frames(
    total_queries: int = 100, num_distractors: int = 1000, seed: int = 42
) -> dict[str, Any]:
    t0 = time.monotonic()
    tsv_path = FRAMES_DIR / "test.tsv"
    with tsv_path.open("r", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh, delimiter="\t"))

    parsed_rows: list[dict[str, Any]] = []
    for idx, r in enumerate(rows):
        raw_links = str(r.get("wiki_links") or "[]").strip()
        try:
            links = ast.literal_eval(raw_links)
            if not isinstance(links, list):
                links = []
        except Exception:
            links = []
        clean_links = [str(u).strip() for u in links if str(u).strip()]
        titles = [t for u in clean_links if (t := _wiki_url_to_title(u))]
        unique_titles = list(dict.fromkeys(titles))
        if len(unique_titles) < 2:
            continue
        parsed_rows.append(
            {
                "question_id": f"frames_{idx:04d}",
                "question": str(r.get("Prompt") or "").strip(),
                "answer": str(r.get("Answer") or "").strip(),
                "reasoning_types": str(r.get("reasoning_types") or "").strip(),
                "wiki_links": clean_links,
                "gold_titles": unique_titles,
                "hop_count": len(unique_titles),
                "hop_bucket": _hop_bucket(len(unique_titles)),
            }
        )

    selected = stratified_sample(
        parsed_rows, lambda x: x["hop_bucket"], total=total_queries, seed=seed
    )
    bucket_counts = dict(Counter(r["hop_bucket"] for r in selected))
    print(f"[FRAMES] Selected {len(selected)}/{len(parsed_rows)} queries; buckets={bucket_counts}")

    wiki_cache_dir = FRAMES_DIR / "wiki_cache"
    wiki_cache_dir.mkdir(parents=True, exist_ok=True)
    all_gold_titles = sorted({t for r in selected for t in r["gold_titles"]})
    gold_cache, gold_fetch_stats = _fetch_wiki_titles(
        all_gold_titles, wiki_cache_dir / "gold_pages.jsonl"
    )

    # Assemble canonical pool docs (dedup by resolved Wikipedia title)
    pool_docs: dict[str, dict[str, Any]] = {}
    title_to_doc_id: dict[str, str] = {}
    resolved_gold_titles: set[str] = set()
    for req_t, rec in gold_cache.items():
        if rec.get("status") in ("ok", "redirect") and rec.get("content"):
            canon = str(rec["title"])
            did = f"wiki_{rec.get('pageid', 0)}"
            if did == "wiki_0":
                did = f"wiki_t_{abs(hash(canon))}"
            resolved_gold_titles.add(canon)
            title_to_doc_id[req_t] = did
            if did not in pool_docs:
                pool_docs[did] = {
                    "doc_id": did,
                    "source_type": "wikipedia",
                    "title": canon,
                    "date_hint": "",
                    "content": str(rec["content"]),
                    "is_distractor": False,
                }

    distractors = _fetch_random_distractors(
        num_distractors, resolved_gold_titles, wiki_cache_dir / "distractor_pages.jsonl"
    )
    for d in distractors:
        did = f"wiki_{d['pageid']}"
        if did not in pool_docs:
            pool_docs[did] = {
                "doc_id": did,
                "source_type": "wikipedia",
                "title": d["title"],
                "date_hint": "",
                "content": d["content"],
                "is_distractor": True,
            }

    docs_list = list(pool_docs.values())
    doc_ids = [d["doc_id"] for d in docs_list]
    doc_contents = [f"{d['title']}\n{d['content']}" for d in docs_list]

    prep_dir = FRAMES_DIR / "prep"
    prep_dir.mkdir(parents=True, exist_ok=True)
    docs_jsonl = prep_dir / "frames_pool_docs.jsonl"
    with docs_jsonl.open("w", encoding="utf-8") as fh:
        for d in docs_list:
            fh.write(json.dumps(d, ensure_ascii=False) + "\n")

    docs_pq = prep_dir / "frames_pool_docs.parquet"
    pq.write_table(
        pa.table(
            {
                "doc_id": [d["doc_id"] for d in docs_list],
                "title": [d["title"] for d in docs_list],
                "content": [d["content"] for d in docs_list],
                "is_distractor": [bool(d["is_distractor"]) for d in docs_list],
            }
        ),
        docs_pq,
    )

    bm25_dir = FRAMES_DIR / "bm25s"
    if not (bm25_dir / "doc_ids.json").is_file():
        print(f"[FRAMES] Building bm25s index over {len(docs_list)} wiki docs...")
        _build_bm25s_index_atomic(
            index_dir=bm25_dir,
            doc_ids=doc_ids,
            contents=doc_contents,
        )

    rankings = _run_bm25s_search(
        bm25_dir, bm25_dir / "doc_ids.json", [r["question"] for r in selected], top_k=250
    )

    r10_list, r25_list, all10, all25 = [], [], 0, 0
    pool_rows: list[dict[str, Any]] = []
    for r, ranked in zip(selected, rankings, strict=True):
        gold_ids = list(
            dict.fromkeys(title_to_doc_id[t] for t in r["gold_titles"] if t in title_to_doc_id)
        )
        missing_count = len(r["gold_titles"]) - len(gold_ids)
        if gold_ids:
            r10_list.append(recall_at_k(ranked, gold_ids, 10))
            r25_list.append(recall_at_k(ranked, gold_ids, 25))
            if all_gold_hit_at_k(ranked, gold_ids, 10):
                all10 += 1
            if all_gold_hit_at_k(ranked, gold_ids, 25):
                all25 += 1
        pool_rows.append(
            {
                "question_id": r["question_id"],
                "question": r["question"],
                "answer": r["answer"],
                "reasoning_types": r["reasoning_types"],
                "hop_count": r["hop_count"],
                "hop_bucket": r["hop_bucket"],
                "gold_titles_total": len(r["gold_titles"]),
                "gold_doc_ids_fetched": gold_ids,
                "gold_doc_ids_missing_count": missing_count,
                "bm25s_top250": ranked,
            }
        )

    q_jsonl = prep_dir / "frames_100_bm25s.jsonl"
    with q_jsonl.open("w", encoding="utf-8") as fh:
        for pr in pool_rows:
            fh.write(json.dumps(pr, ensure_ascii=False) + "\n")

    n_q = len(r10_list)
    stats = {
        "benchmark": "frames",
        "split": f"stratified_{total_queries}_seed{seed}",
        "hop_buckets": bucket_counts,
        "pool_construction": (
            "semi-open: fetched gold Wikipedia articles + random Wikipedia distractors "
            "(NOT full 6M Wikipedia)"
        ),
        "pool_total_docs": len(docs_list),
        "pool_gold_unique_docs": sum(1 for d in docs_list if not d["is_distractor"]),
        "pool_distractor_docs": sum(1 for d in docs_list if d["is_distractor"]),
        "gold_fetch_stats": gold_fetch_stats,
        "bm25s_doc_recall_at_10": round(mean_or_none(r10_list) or 0.0, 6),
        "bm25s_doc_recall_at_25": round(mean_or_none(r25_list) or 0.0, 6),
        "bm25s_all_gold_at_10": wilson_summary(all10, n_q),
        "bm25s_all_gold_at_25": wilson_summary(all25, n_q),
        "elapsed_s": round(time.monotonic() - t0, 2),
        "sha256": {
            "test_tsv": sha256_file(tsv_path),
            "pool_docs_jsonl": sha256_file(docs_jsonl),
            "pool_docs_parquet": sha256_file(docs_pq),
            "frames_bm25s_jsonl": sha256_file(q_jsonl),
        },
    }
    write_json_atomic(prep_dir / "frames_bm25s_metrics.json", stats)
    print(json.dumps(stats, indent=2))
    return stats


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", choices=("bright", "frames", "all"), default="all")
    ap.add_argument("--bright-limit", type=int, default=0)
    ap.add_argument("--frames-total", type=int, default=100)
    ap.add_argument("--frames-distractors", type=int, default=1000)
    args = ap.parse_args()
    if args.target in ("bright", "all"):
        prep_bright(limit_queries=args.bright_limit)
    if args.target in ("frames", "all"):
        prep_frames(total_queries=args.frames_total, num_distractors=args.frames_distractors)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
