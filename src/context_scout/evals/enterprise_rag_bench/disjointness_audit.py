"""SHA-256 disjointness proof audit between training corpora and held-out benchmarks."""

from __future__ import annotations

import json
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

from context_scout.evals.enterprise_rag_bench.chat_aware_chunker import BenchRawDocument
from context_scout.tuning.distiller_pkg.public_corpus_streamer import (
    CANARY_GUID,
    TENANT_TRAIN_ID,
    TRAIN_DOMAIN_ID,
    sha256_normalized,
)


def verify_and_write_disjointness_proof(
    *,
    train_docs: Sequence[BenchRawDocument],
    train_prompts: Sequence[str],
    enterprise_rag_cache_dir: Path,
    multihop_cache_dir: Path,
    proof_output_path: Path,
) -> dict[str, Any]:
    """Proves zero SHA-256 document & question overlap against all held-out benchmarks."""
    train_doc_hashes = {sha256_normalized(d.content): d.doc_id for d in train_docs if d.content}
    train_q_hashes = {sha256_normalized(q): q[:120] for q in train_prompts if q.strip()}

    canary_hits = sum(1 for d in train_docs if CANARY_GUID in d.content) + sum(
        1 for q in train_prompts if CANARY_GUID in q
    )

    # 1. EnterpriseRAG-Bench (511,957 docs + 500 questions)
    erb_doc_overlap: list[str] = []
    erb_docs_scanned = 0
    erb_doc_parquet = (
        enterprise_rag_cache_dir / "hf_dataset" / "data" / "documents" / "test.parquet"
    )
    if erb_doc_parquet.is_file():
        pf = pq.ParquetFile(erb_doc_parquet)
        for batch in pf.iter_batches(batch_size=8192, columns=["content"]):
            for content in batch.column("content").to_pylist():
                erb_docs_scanned += 1
                if not content:
                    continue
                digest = sha256_normalized(str(content))
                if digest in train_doc_hashes:
                    erb_doc_overlap.append(train_doc_hashes[digest])

    erb_q_overlap: list[str] = []
    erb_qs_scanned = 0
    erb_q_parquet = enterprise_rag_cache_dir / "hf_dataset" / "data" / "questions" / "test.parquet"
    if erb_q_parquet.is_file():
        q_table = pq.read_table(erb_q_parquet)
        for row in q_table.to_pylist():
            q_txt = str(row.get("question") or row.get("query") or "").strip()
            if not q_txt:
                continue
            erb_qs_scanned += 1
            digest = sha256_normalized(q_txt)
            if digest in train_q_hashes:
                erb_q_overlap.append(digest)

    # 2. MultiHopRAG (609 docs + 2,556 questions)
    mh_doc_overlap: list[str] = []
    mh_docs_scanned = 0
    mh_corpus_json = multihop_cache_dir / "corpus.json"
    if mh_corpus_json.is_file():
        articles = json.loads(mh_corpus_json.read_text(encoding="utf-8"))
        for art in articles:
            body = str(art.get("body") or "").strip()
            if not body:
                continue
            mh_docs_scanned += 1
            digest = sha256_normalized(body)
            if digest in train_doc_hashes:
                mh_doc_overlap.append(train_doc_hashes[digest])

    mh_q_overlap: list[str] = []
    mh_qs_scanned = 0
    mh_q_json = multihop_cache_dir / "MultiHopRAG.json"
    if mh_q_json.is_file():
        mhq = json.loads(mh_q_json.read_text(encoding="utf-8"))
        for item in mhq:
            q_txt = str(item.get("query") or item.get("question") or "").strip()
            if not q_txt:
                continue
            mh_qs_scanned += 1
            digest = sha256_normalized(q_txt)
            if digest in train_q_hashes:
                mh_q_overlap.append(digest)

    proof = {
        "generated_at": datetime.now(UTC).isoformat(),
        "train_tenant_id": str(TENANT_TRAIN_ID),
        "train_domain_id": TRAIN_DOMAIN_ID,
        "train_docs_checked": len(train_doc_hashes),
        "train_prompts_checked": len(train_q_hashes),
        "enterprise_rag_docs_scanned": erb_docs_scanned,
        "enterprise_rag_questions_scanned": erb_qs_scanned,
        "multihop_rag_docs_scanned": mh_docs_scanned,
        "multihop_rag_questions_scanned": mh_qs_scanned,
        "doc_sha256_overlap_enterprise_rag": len(erb_doc_overlap),
        "doc_sha256_overlap_multihop_rag": len(mh_doc_overlap),
        "question_sha256_overlap_enterprise_rag": len(erb_q_overlap),
        "question_sha256_overlap_multihop_rag": len(mh_q_overlap),
        "canary_guid_present": canary_hits > 0,
        "disjoint_verified": (
            len(erb_doc_overlap) == 0
            and len(mh_doc_overlap) == 0
            and len(erb_q_overlap) == 0
            and len(mh_q_overlap) == 0
            and canary_hits == 0
        ),
    }
    proof_output_path.parent.mkdir(parents=True, exist_ok=True)
    proof_output_path.write_text(json.dumps(proof, indent=2), encoding="utf-8")

    if not proof["disjoint_verified"]:
        raise RuntimeError(f"Training corpus failed SHA-256 disjointness proof: {proof}")
    return proof
