"""Unit & parity tests for V2 connector-aware chunker, slicer, sharded cache & MLX embedder."""

from __future__ import annotations

import json
import math
import struct
import sys
from datetime import date
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch
from uuid import uuid4

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from scripts.run_v2_hardneg100k_and_reindex import (
    build_hardneg_slice_doc_ids,
    cleanup_ephemeral_domain,
    resolve_reindex_arm,
)

from context_scout.ast_engine.deterministic_slicer import DeterministicSlicer
from context_scout.ast_engine.models import SlicerErrorCode
from context_scout.db.repos.pg_lexical_bm25 import sync_lexical_for_chunks
from context_scout.db.schema import DocChunkRecord
from context_scout.evals.enterprise_rag_bench.bulk_loader import (
    CHECKPOINT_INTERVAL_DOCS,
    DiskEmbeddingCache,
)
from context_scout.evals.enterprise_rag_bench.chat_aware_chunker import (
    BenchRawDocument,
    build_record_summary_text,
    chunk_enterprise_document,
    decode_message_list,
    extract_doc_entities_and_edges,
)
from context_scout.evals.enterprise_rag_bench.hf_runner import NormalizedBenchQuestion
from context_scout.retrieval.embedder import (
    LocalSemanticEmbedder,
    clear_local_embedder_caches,
    resolve_embedding_model_spec,
)
from context_scout.retrieval.mlx_fast_embedder import (
    MLXFastEmbedder,
    clear_mlx_fast_embedder_caches,
    is_apple_silicon_mlx_embedding_available,
)
from context_scout.schemas.contracts import DocCitationSpan


def test_gmail_json_decode_split_headers_and_slicer_roundtrip() -> None:
    """Gmail JSON arrays decode cleanly, prepend [From | To | Date | Subject], and verify 1:1."""
    tid = uuid4()
    msg1 = (
        "From: Alyssa Chen <alyssa@acme.test>\n"
        "To: Markus Klein <markus@acme.test>\n"
        "Date: Wed, May 14, 2025 at 9:12 AM\n"
        "Subject: Upgrade Rollback SLA\n\n"
        + (
            "The rollback SLA for private VPC clusters is strictly 15 minutes with zero data loss. "
            * 14
        )
    )
    msg2 = (
        "From: Markus Klein <markus@acme.test>\n"
        "To: Alyssa Chen <alyssa@acme.test>\n"
        "Date: Wed, May 14, 2025 at 10:05 AM\n"
        "Subject: Re: Upgrade Rollback SLA\n\n"
        "Confirmed. Preflight ticket ENG-412 tracks the automated snapshot gate before rollout."
    )
    raw_json = json.dumps([msg1, msg2])
    decoded = decode_message_list(raw_json)
    assert len(decoded) == 2
    assert "rollback SLA" in decoded[0]
    assert "ENG-412" in decoded[1]

    # Also verifies literal double-escaped \n unescaping
    escaped = (
        '["From: a@x.test\\nTo: b@x.test\\nDate: 2025-01-12\\n'
        'Subject: S\\n\\nBody line 1\\nBody line 2"]'
    )
    unescaped = decode_message_list(escaped)
    assert len(unescaped) == 1
    assert "\n" in unescaped[0]
    assert "\\n" not in unescaped[0]

    raw_doc = BenchRawDocument(
        doc_id="dsid_gmail_1",
        source_type="gmail",
        title="Upgrade Rollback SLA",
        source_uri="bench://gmail/dsid_gmail_1",
        content=raw_json,
        allowed_scopes=["public_eng"],
    )
    chunks = chunk_enterprise_document(
        raw_doc, tenant_id=tid, domain_id="dom_v2", max_chars=950, overlap_chars=150
    )
    assert len(chunks) >= 2
    assert chunks[0].published_date == date(2025, 5, 14)
    for ch in chunks:
        assert ch.verbatim_content.startswith("[")
        assert "|" in ch.verbatim_content.splitlines()[0]
        assert "Upgrade Rollback SLA" in ch.verbatim_content.splitlines()[0]
    assert chunks[0].metadata_json["total_chunks"] == len(chunks)
    ticket_ids = chunks[0].metadata_json["ticket_or_pr_ids"]
    assert isinstance(ticket_ids, list) and "ENG-412" in ticket_ids
    participants = chunks[0].metadata_json["participants"]
    assert isinstance(participants, list) and "Alyssa Chen <alyssa@acme.test>" in participants

    slicer = DeterministicSlicer()
    citation = DocCitationSpan(
        chunk_id=str(chunks[0].chunk_id),
        doc_id=chunks[0].doc_id,
        doc_title=chunks[0].doc_title,
        source_uri=chunks[0].source_uri,
        section_heading=chunks[0].section_heading,
        verbatim_quote=(
            "The rollback SLA for private VPC clusters is strictly 15 minutes with zero data loss."
        ),
    )
    res = slicer.verify_doc_citation(citation, chunks[0].verbatim_content)
    assert res.is_valid is True


def test_confluence_wiki_and_gdrive_headings_toc_and_microfragment_merge() -> None:
    """Parses h1.-h4., underline, bold, Drive headings into toc_json; merges <80ch fragments."""
    tid = uuid4()
    wiki_content = (
        "h1. Purpose\n"
        "Short.\n\n"
        "h2. Always notify\n"
        "Any Dedicated or Private VPC customer impacted by a rollout "
        "MUST be notified 72 hours ahead.\n\n"
        "Setext Section\n"
        "--------------\n"
        "All staging rollouts validate Prometheus alerts and audit logs before promotion.\n\n"
        "**Checklist**\n"
        "Confirm preflight health checks pass across all control-plane nodes without drift."
    )
    doc = BenchRawDocument(
        doc_id="dsid_conf_1",
        source_type="confluence",
        title="Rollout Communications Policy",
        source_uri="bench://confluence/dsid_conf_1",
        content=wiki_content,
        allowed_scopes=["public_docs"],
    )
    chunks = chunk_enterprise_document(doc, tenant_id=tid, domain_id="dom_v2", max_chars=950)
    assert len(chunks) >= 1
    assert all(len(c.verbatim_content) >= 80 for c in chunks)
    toc = chunks[0].metadata_json["toc_json"]
    assert isinstance(toc, list) and len(toc) >= 1
    headings_seen = [entry["heading"] for entry in toc]
    assert any("Always notify" in h for h in headings_seen)

    gdrive_content = (
        "Purpose\n"
        "This architecture note documents the multi-region routing policy engine "
        "and failover SLAs.\n\n"
        "Scope\n"
        "Covers routing-policy-service, control-plane-api, and edge sidecars "
        "in eu-west-1 and us-east-1."
    )
    gdoc = BenchRawDocument(
        doc_id="dsid_gd_1",
        source_type="google_drive",
        title="Routing Architecture",
        source_uri="bench://google_drive/dsid_gd_1",
        content=gdrive_content,
        allowed_scopes=["public_eng"],
    )
    gchunks = chunk_enterprise_document(gdoc, tenant_id=tid, domain_id="dom_v2", max_chars=120)
    assert [c.section_heading for c in gchunks] == ["Purpose", "Scope"]


def test_slack_fireflies_windows_ticket_dedup_entities_and_bm25_title_prepended() -> None:
    """Slack/Fireflies windowing, ticket dedup, and BM25 title+section FTS indexing."""
    tid = uuid4()
    slack_doc = BenchRawDocument(
        doc_id="dsid_sl_1",
        source_type="slack",
        title="#eng-runtime",
        source_uri="bench://slack/dsid_sl_1",
        content=(
            "[2026-06-01T10:00:00Z] @alice: Seeing Triton p99 spike on prod-us-west for PROJ-77.\n"
            "[2026-06-01T10:03:00Z] @bob: Checking KV cache evictions on node-pool-8. "
            + ("details " * 25)
            + "\n[2026-06-01T12:00:00Z] @carol: Mitigated via driver rollback; see PR #4523."
        ),
        allowed_scopes=["public_eng"],
    )
    s_chunks = chunk_enterprise_document(
        slack_doc, tenant_id=tid, domain_id="dom_v2", max_chars=950
    )
    assert len(s_chunks) >= 2
    assert s_chunks[0].published_date == date(2026, 6, 1)
    assert s_chunks[0].contextual_header.startswith("[#eng-runtime | 2026-06-01 |")
    s_parts = s_chunks[0].metadata_json["participants"]
    assert isinstance(s_parts, list) and "@alice" in s_parts

    ticket_doc = BenchRawDocument(
        doc_id="dsid_jira_1",
        source_type="jira",
        title="High P95 tail latency on quantization profile",
        source_uri="bench://jira/dsid_jira_1",
        content=(
            "description:\nIssue summary:\nCustomer deployed qp-2026-03-13-v3 "
            "and saw P95 jump from 120ms to 620ms."
        ),
        allowed_scopes=["public_eng"],
    )
    t_chunks = chunk_enterprise_document(ticket_doc, tenant_id=tid, domain_id="dom_v2")
    assert len(t_chunks) == 1
    assert not t_chunks[0].verbatim_content.startswith("[jira |")
    assert t_chunks[0].section_heading != ticket_doc.title

    ents, edges = extract_doc_entities_and_edges(slack_doc, s_chunks)
    assert any(e["entity_kind"] == "ticket_or_pr" for e in ents)
    assert any(ed["edge_kind"] in {"REFERENCES_TICKET", "MENTIONS_ENTITY"} for ed in edges)
    summary = build_record_summary_text(slack_doc, s_chunks)
    assert summary.startswith("RECORD_SUMMARY | source=slack |")

    # Verify sync_lexical_for_chunks includes doc_title + section_heading in title & body FTS
    captured_rows: list[tuple[Any, ...]] = []
    fake_copy = MagicMock()
    fake_copy.__enter__.return_value = fake_copy
    fake_copy.write_row.side_effect = captured_rows.append
    fake_cur = MagicMock()
    fake_cur.__enter__.return_value = fake_cur
    fake_cur.copy.return_value = fake_copy
    fake_conn = MagicMock()
    fake_conn.cursor.return_value = fake_cur
    fake_conn.execute.return_value.fetchall.return_value = []

    sync_lexical_for_chunks(fake_conn, t_chunks)
    assert len(captured_rows) == 1
    title_raw = str(captured_rows[0][9])
    body_raw = str(captured_rows[0][10])
    assert "quantization" in title_raw.lower()
    assert "quantization" in body_raw.lower()


def test_deterministic_slicer_whitespace_fallback_preserves_strict_rejections() -> None:
    """O(n) whitespace fallback rescues spacing/markdown without weakening strict checks."""
    slicer = DeterministicSlicer()
    source = "The gateway SLA guarantees **99.95%** uptime in eu-west-1 (Tier-1) as of 2025-03-01."

    assert slicer.verify_quote(
        "guarantees 99.95% uptime in eu-west-1 ( Tier-1 )",
        source,
        is_doc_prose=True,
    ).is_valid
    assert slicer.verify_quote(
        "as of 2025 - 03 - 01.",
        source,
        is_doc_prose=True,
    ).is_valid
    assert (
        slicer.verify_quote(
            "guarantees 99.99% uptime in eu-west-1 (Tier-1)",
            source,
            is_doc_prose=True,
        ).error_code
        == SlicerErrorCode.HALLUCINATED_QUOTE
    )
    assert (
        slicer.verify_quote(
            "if (x != y) return true",
            "if (x == y) return true",
            is_doc_prose=False,
        ).error_code
        == SlicerErrorCode.HALLUCINATED_QUOTE
    )


def test_embedder_qwen3_instruction_and_gemma_mps_optimization() -> None:
    """Qwen3 uses domain-neutral instruction; Gemma MPS uses float16, bs=16, length-sorted."""
    clear_local_embedder_caches()
    spec_q, dim_q = resolve_embedding_model_spec("Qwen/Qwen3-Embedding-0.6B")
    assert dim_q == 1024
    assert spec_q.query_instruction_prefix is not None
    assert "Given a search query, retrieve relevant passages" in spec_q.query_instruction_prefix
    assert "workplace" not in spec_q.query_instruction_prefix
    assert "code symbols" not in spec_q.query_instruction_prefix

    calls: list[tuple[list[str], dict[str, Any]]] = []

    class _FakeQwenST:
        def __init__(self) -> None:
            self.prompts = {"query": "Instruct: web search\nQuery:", "document": ""}

        def encode(self, inputs: list[str], **kwargs: Any) -> list[list[float]]:
            calls.append((list(inputs), dict(kwargs)))
            return [[0.1] * 1024 for _ in inputs]

    q_emb = LocalSemanticEmbedder(model_id="Qwen/Qwen3-Embedding-0.6B", device="cpu")
    with patch.object(q_emb, "_load_model", return_value=_FakeQwenST()):
        q_emb.embed_query("What is the rollback SLA?")
        assert calls[-1][0][0].startswith("Instruct: Given a search query")
        assert calls[-1][1].get("prompt") == ""

    import torch

    gemma_mps = LocalSemanticEmbedder(model_id="google/embeddinggemma-2", device="mps")
    assert gemma_mps._preferred_torch_dtype(torch) == torch.float16
    calls.clear()

    class _FakeGemmaST:
        def __init__(self) -> None:
            self.prompts = {
                "document": "title: none | text: ",
                "query": "task: search result | query: ",
            }

        def encode(self, inputs: list[str], **kwargs: Any) -> list[list[float]]:
            calls.append((list(inputs), dict(kwargs)))
            return [[0.2] * 768 for _ in inputs]

    with patch.object(gemma_mps, "_load_model", return_value=_FakeGemmaST()):
        out = gemma_mps.embed_documents(
            ["long " * 40, "short"],
            batch_size=32,
            doc_titles=["Doc Long", "Doc Short"],
        )
        assert len(out) == 2
        assert calls[-1][1]["batch_size"] == 16
        # Length-sorted inside macro_batch: shorter titled input comes first to model.encode
        assert len(calls[-1][0][0]) < len(calls[-1][0][1])
    clear_local_embedder_caches()


def _verify_mlx_fast_embedder_non_apple_contract_and_pooling() -> None:
    """Verifies fail-closed non-Apple error and right-padded last_pos pooling via numpy MLX stub."""
    import context_scout.retrieval.mlx_fast_embedder as mfe_mod

    clear_mlx_fast_embedder_caches()
    with (
        patch.dict(sys.modules, {"mlx": None, "mlx.core": None, "mlx_lm": None}),
        patch.object(mfe_mod, "is_apple_silicon_mlx_embedding_available", return_value=False),
        pytest.raises(RuntimeError, match="requires Apple Silicon macOS"),
    ):
        MLXFastEmbedder(model_id="Qwen/Qwen3-Embedding-0.6B", dimensions=1024).embed_query("test")

    fake_mx = ModuleType("mlx.core")
    fake_mx.int32 = np.int32  # type: ignore[attr-defined]
    fake_mx.float32 = np.float32  # type: ignore[attr-defined]
    fake_mx.array = lambda data, dtype=None: np.asarray(data, dtype=dtype)  # type: ignore[attr-defined]
    fake_mx.arange = lambda n, dtype=None: np.arange(n, dtype=dtype)  # type: ignore[attr-defined]
    fake_mx.maximum = np.maximum  # type: ignore[attr-defined]
    fake_mx.eval = lambda *_a, **_kw: None  # type: ignore[attr-defined]
    fake_mx.clear_cache = lambda: None  # type: ignore[attr-defined]
    fake_mx.set_cache_limit = lambda _n: None  # type: ignore[attr-defined]
    fake_mx.linalg = SimpleNamespace(  # type: ignore[attr-defined]
        norm=lambda x, axis=-1, keepdims=False: np.linalg.norm(x, axis=axis, keepdims=keepdims)
    )
    fake_mlx_pkg = ModuleType("mlx")
    fake_mlx_pkg.core = fake_mx  # type: ignore[attr-defined]

    dim = 1024
    rng = np.random.default_rng(7)
    vocab_table = rng.standard_normal((128, dim)).astype(np.float32)

    class _FakeTok:
        pad_token_id = 0
        eos_token_id = 1

        def __call__(self, texts: list[str], **_kw: Any) -> dict[str, list[list[int]]]:
            return {"input_ids": [[(ord(ch) % 126) + 2 for ch in t[:64]] or [1] for t in texts]}

    class _FakeModel:
        def __init__(self) -> None:
            self.model = lambda inp: vocab_table[np.asarray(inp, dtype=np.int32)]

    fake_tok = _FakeTok()
    fake_model = _FakeModel()
    docs = ["Long document text " * 3, "Hi", "Medium length PG17 RLS text."]
    titles = ["Title A", "T", "PG17"]
    query = "Which document covers RLS?"
    mlx_emb = MLXFastEmbedder(model_id="Qwen/Qwen3-Embedding-0.6B", dimensions=dim, batch_size=2)
    try:
        with patch.dict(sys.modules, {"mlx": fake_mlx_pkg, "mlx.core": fake_mx}):
            mfe_mod._MLX_MODEL_CACHE["Qwen/Qwen3-Embedding-0.6B"] = (fake_model, fake_tok)
            got_docs = mlx_emb.embed_documents(docs, doc_titles=titles)
            got_q = mlx_emb.embed_query(query)
    finally:
        mfe_mod._MLX_MODEL_CACHE.clear()

    prepared_docs = [
        f"Title: {title}\n{doc.strip()}" for title, doc in zip(titles, docs, strict=True)
    ]
    spec, _ = resolve_embedding_model_spec("Qwen/Qwen3-Embedding-0.6B", requested_dimensions=dim)
    expected_vecs: list[np.ndarray[Any, Any]] = []
    for text in [*prepared_docs, f"{spec.query_instruction_prefix or ''}{query}"]:
        ids = fake_tok([text])["input_ids"][0]
        v = vocab_table[ids[-1]].astype(np.float64)
        expected_vecs.append(v / max(float(np.linalg.norm(v)), 1e-12))

    for got, exp in zip([*got_docs, got_q], expected_vecs, strict=True):
        got_arr = np.asarray(got, dtype=np.float64)
        cos = float(np.dot(got_arr, exp) / (np.linalg.norm(got_arr) * np.linalg.norm(exp)))
        assert cos >= 0.999999, f"Expected exact right-padded last_pos pooling, got cos={cos:.6f}"


def test_mlx_fast_embedder_parity_vs_pytorch() -> None:
    """Native MLX bf16 Qwen3-Embedding-0.6B matches PyTorch SentenceTransformer (cos >= 0.999)."""
    if not is_apple_silicon_mlx_embedding_available():
        _verify_mlx_fast_embedder_non_apple_contract_and_pooling()
        return

    clear_local_embedder_caches()
    clear_mlx_fast_embedder_caches()

    mlx_emb = MLXFastEmbedder(model_id="Qwen/Qwen3-Embedding-0.6B", dimensions=1024, batch_size=16)
    pt_emb = LocalSemanticEmbedder(model_id="Qwen/Qwen3-Embedding-0.6B", device="cpu")

    docs = [
        "Rollback SLA for private VPC clusters is 15 minutes with automated snapshot validation.",
        "Short note.",
        "PostgreSQL 17 FORCE ROW LEVEL SECURITY isolates tenants under NOBYPASSRLS roles.",
    ]
    titles = ["Runbook Rollback", "Note", "PG17 RLS"]
    query = "What is the rollback SLA for private VPC clusters?"

    mlx_doc_vecs = mlx_emb.embed_documents(docs, doc_titles=titles)
    pt_doc_vecs = pt_emb.embed_documents(docs, doc_titles=titles)
    mlx_q_vec = mlx_emb.embed_query(query)
    pt_q_vec = pt_emb.embed_query(query)

    for u, v in [*zip(mlx_doc_vecs, pt_doc_vecs, strict=True), (mlx_q_vec, pt_q_vec)]:
        dot = sum(a * b for a, b in zip(u, v, strict=True))
        nu = math.sqrt(sum(a * a for a in u))
        nv = math.sqrt(sum(b * b for b in v))
        cos = dot / (nu * nv)
        assert cos >= 0.999, f"MLX vs PyTorch cosine parity dropped to {cos:.6f}"

    clear_local_embedder_caches()
    clear_mlx_fast_embedder_caches()
    _verify_mlx_fast_embedder_non_apple_contract_and_pooling()


def test_sharded_npy_sqlite_cache_legacy_compat_and_checkpoints(tmp_path: Path) -> None:
    """Sharded .npy + SQLite cache reads legacy .f16, passes doc_titles & 25k checkpoints."""
    tid = uuid4()
    cache = DiskEmbeddingCache(cache_dir=tmp_path / "sharded", dim=4, shard_capacity=2)
    c_leg = DocChunkRecord(
        chunk_id=uuid4(),
        tenant_id=tid,
        domain_id="d",
        doc_id="doc_leg",
        doc_title="Legacy Title",
        source_uri="bench://confluence/doc_leg",
        market_scope=None,
        published_date=None,
        authority_weight=1.0,
        section_heading="Main",
        contextual_header="[doc_leg | confluence | Main]",
        verbatim_content="legacy body",
        metadata_json={},
        allowed_scopes=["public_eng"],
        embedding=[],
        embedding_space_id="embeddinggemma-2-768",
    )
    leg_key = DiskEmbeddingCache.chunk_text_key(c_leg)
    leg_file = (tmp_path / "sharded") / leg_key[:2] / f"{leg_key}.f16"
    leg_file.parent.mkdir(parents=True, exist_ok=True)
    leg_file.write_bytes(struct.pack("<4e", 0.5, 0.5, 0.5, 0.5))

    c_v2_a = DocChunkRecord(
        chunk_id=uuid4(),
        tenant_id=tid,
        domain_id="d",
        doc_id="doc_a",
        doc_title="Title A",
        source_uri="bench://confluence/doc_a",
        market_scope=None,
        published_date=None,
        authority_weight=1.0,
        section_heading="Section One",
        contextual_header="[doc_a]",
        verbatim_content="body alpha",
        metadata_json={},
        allowed_scopes=["public_eng"],
        embedding=[],
        embedding_space_id="qwen3-embedding-0.6b-1024-v2",
    )
    c_v2_b = DocChunkRecord(
        chunk_id=uuid4(),
        tenant_id=tid,
        domain_id="d",
        doc_id="doc_b",
        doc_title="Title B",
        source_uri="bench://confluence/doc_b",
        market_scope=None,
        published_date=None,
        authority_weight=1.0,
        section_heading="Section Two",
        contextual_header="[doc_b]",
        verbatim_content="body beta",
        metadata_json={},
        allowed_scopes=["public_eng"],
        embedding=[],
        embedding_space_id="qwen3-embedding-0.6b-1024-v2",
    )

    seen_titles: list[str | None] = []

    def _embed(texts: list[str], doc_titles: list[str | None] | None = None) -> list[list[float]]:
        if doc_titles:
            seen_titles.extend(doc_titles)
        return [[0.5, -0.5, 0.5, -0.5] for _ in texts]

    vecs_1 = cache.embed_with_cache([c_leg, c_v2_a, c_v2_b], embed_fn=_embed)
    assert len(vecs_1) == 3
    assert cache.hits == 1
    assert cache.misses == 2
    assert seen_titles == ["Title A | Section One", "Title B | Section Two"]
    assert (tmp_path / "sharded" / "shards" / "shard_00000.npy").is_file()
    arr = np.load(tmp_path / "sharded" / "shards" / "shard_00000.npy")
    assert arr.shape == (2, 4)

    vecs_2 = cache.embed_with_cache([c_leg, c_v2_a, c_v2_b], embed_fn=_embed)
    assert len(vecs_2) == 3
    assert cache.hits == 4
    assert cache.misses == 2

    cache.save_ingest_checkpoint(
        "ckpt_512k",
        docs_done=CHECKPOINT_INTERVAL_DOCS,
        chunks_done=65_000,
        last_doc_id="doc_25000",
    )
    ckpt = cache.load_ingest_checkpoint("ckpt_512k")
    assert ckpt is not None
    assert ckpt["docs_done"] == 25_000
    assert ckpt["last_doc_id"] == "doc_25000"


def test_hn100k_slice_zero_test_leakage_and_reindex_guards(tmp_path: Path) -> None:
    """HN-100k slice excludes Test-350-only golds and reindex/cleanup guards protect 512k."""
    with pytest.raises(ValueError, match="protected v1 domain"):
        resolve_reindex_arm(domain_id="bench_redwood_512k", space_id="qwen3-embedding-0.6b-1024-v2")
    arm = resolve_reindex_arm(
        domain_id="bench_redwood_512k_v2", space_id="qwen3-embedding-0.6b-1024-v2"
    )
    assert arm.dimensions == 1024
    with pytest.raises(ValueError, match="protected domain"):
        cleanup_ephemeral_domain(
            "postgresql://postgres:pw@127.0.0.1:54330/bench", domain_id="bench_redwood_512k"
        )

    doc_pq = tmp_path / "docs.parquet"
    pq.write_table(
        pa.table(
            {
                "doc_id": ["d_dev", "d_test_only", "d_dense", "d_bm25", "d_fill_1", "d_fill_2"],
                "source_type": ["confluence"] * 6,
                "content": ["x" * 1800] * 6,
            }
        ),
        doc_pq,
    )
    q_cache = tmp_path / "query_vecs_dev.json"
    q_cache.write_text(json.dumps({"Dev query?": [0.1] * 768}), encoding="utf-8")

    fake_conn = MagicMock()
    fake_conn.execute.return_value.fetchall.side_effect = [
        [("d_dense",), ("d_test_only",)],
        [("d_bm25",), ("d_test_only",)],
    ]
    fake_mgr = MagicMock()
    fake_mgr.scoped_transaction.return_value.__enter__.return_value = fake_conn

    with patch(
        "scripts.run_v2_hardneg100k_and_reindex.create_bench_rls_manager", return_value=fake_mgr
    ):
        sel, rest, stats = build_hardneg_slice_doc_ids(
            bench_app_url="postgresql://app:pw@127.0.0.1:54330/context_scout_bench",
            documents_parquet=doc_pq,
            dev_questions=[
                NormalizedBenchQuestion(
                    query_id="q_dev",
                    category="semantic",
                    query="Dev query?",
                    gold_doc_ids=("d_dev",),
                    gold_answer="ok",
                    answer_facts=(),
                    expected_abstain=False,
                )
            ],
            test_gold_doc_ids={"d_test_only"},
            cache_dir=tmp_path,
            target_chunks=4,
            restricted_count=1,
        )
    assert "d_dev" in sel
    assert "d_dense" in sel
    assert "d_bm25" in sel
    assert "d_test_only" not in sel
    assert "d_test_only" not in rest
    assert stats["dev_gold_count"] == 1


def test_build_query_embedder_selects_mlx_for_qwen3_and_local_for_gemma() -> None:
    """Uses MLXFastEmbedder for Qwen3-Embedding on Apple Silicon and LocalSemantic for Gemma."""
    from context_scout.evals.enterprise_rag_bench.hf_runner import _build_query_embedder
    from context_scout.retrieval.embedder import LocalSemanticEmbedder
    from context_scout.retrieval.mlx_fast_embedder import MLXFastEmbedder

    with patch(
        "context_scout.retrieval.mlx_fast_embedder.is_apple_silicon_mlx_embedding_available",
        return_value=True,
    ):
        q_emb = _build_query_embedder("Qwen/Qwen3-Embedding-0.6B")
        g_emb = _build_query_embedder("google/embeddinggemma-2")
    assert isinstance(q_emb, MLXFastEmbedder)
    assert isinstance(g_emb, LocalSemanticEmbedder)


def test_nul_byte_in_record_summary_and_metadata_json_sanitized_for_pg_jsonb() -> None:
    """Strips raw NUL bytes so PG17 jsonb never sees \\u0000 while keeping literal \\\\u0000."""
    import re

    from context_scout.db.repos.pg_doc_chunks_search import _dump_pg_json

    doc = BenchRawDocument(
        doc_id="dsid_7d23a0ebe8144b3aba227c333ea87a5e",
        source_type="slack",
        title="Slack \x00 ingest bug",
        source_uri="bench://slack/dsid_7d23a0ebe8144b3aba227c333ea87a5e",
        content=(
            "maya: numeric->string flips, and occasional \x00 before closing brace "
            "plus literal \\u0000 token"
        ),
        allowed_scopes=["public_eng"],
        metadata_json={"custom\x00key": "val\x001", "nested": ["ok\x00"]},
    )
    chunks = chunk_enterprise_document(doc, tenant_id=uuid4(), domain_id="dom_v2")
    assert len(chunks) >= 1
    assert "\x00" not in chunks[0].doc_title
    assert "\x00" not in chunks[0].verbatim_content
    dumped_meta = json.dumps(chunks[0].metadata_json)
    assert re.search(r"(?<!\\)\\u0000", dumped_meta) is None
    assert "\\\\u0000" in dumped_meta

    dumped_repo = _dump_pg_json({"raw": "bad \x00 nul", "lit": r"\u0000"})
    assert re.search(r"(?<!\\)\\u0000", dumped_repo) is None
    assert "\\\\u0000" in dumped_repo


def test_rebuild_domain_lexical_stats_resets_statement_timeout_and_uses_ts_stat() -> None:
    """Sets statement_timeout=0 and uses PostgreSQL ts_stat per scope group."""
    from context_scout.db.repos.pg_lexical_bm25 import rebuild_domain_lexical_stats

    executed: list[str] = []

    class _FakeResult:
        def __init__(self, rows: list[Any]) -> None:
            self._rows = rows

        def fetchall(self) -> list[Any]:
            return self._rows

        def fetchone(self) -> Any:
            return self._rows[0] if self._rows else None

    class _FakeConn:
        encoding = "utf-8"

        def execute(self, query: Any, params: Any = None) -> _FakeResult:
            q_str = str(query)
            executed.append(q_str)
            if "RETURNING scope_signature" in q_str:
                return _FakeResult([("public_docs|public_eng", ["public_docs", "public_eng"])])
            if "SELECT COUNT(*)" in q_str:
                return _FakeResult([(1,)])
            return _FakeResult([])

    res = rebuild_domain_lexical_stats(_FakeConn(), tenant_id=uuid4(), domain_id="dom_v2")  # type: ignore[arg-type]
    assert res == {"corpus_rows": 1, "term_rows": 1}
    assert any("statement_timeout = 0" in sql for sql in executed)
    assert any("ts_stat(" in sql for sql in executed)


def test_decode_message_list_single_quoted_repr_and_nested_escaped_newlines() -> None:
    """Regression: P0.5 found 56,703 single-quoted Gmail repr lists & nested \\\\n unescaped."""
    single_repr = repr(
        [
            "From: Alice <a@acme.test>\nTo: Bob <b@acme.test>\nDate: 2026-07-01\n"
            "Subject: Pilot terms\n\nWe need a 14-day pilot.",
            "From: Bob <b@acme.test>\nTo: Alice <a@acme.test>\n\nApproved for 14 days.",
        ]
    )
    decoded = decode_message_list(single_repr)
    assert len(decoded) == 2
    assert not decoded[0].startswith(("['", '["'))
    assert "From: Alice <a@acme.test>\nTo: Bob <b@acme.test>" in decoded[0]
    assert decoded[1].startswith("From: Bob <b@acme.test>")
    assert "\\n" not in decoded[0]

    # Double-escaped newlines inside a Python list repr (seen in Gmail thread exports)
    double_escaped = (
        "['From: Carol <c@acme.test>\\\\nTo: Dan <d@acme.test>\\\\n\\\\nLine 1\\\\nLine 2']"
    )
    decoded_de = decode_message_list(double_escaped)
    assert len(decoded_de) == 1
    assert not decoded_de[0].startswith(("['", '["'))
    assert "\\n" not in decoded_de[0]
    assert "Line 1\nLine 2" in decoded_de[0]


def test_chunk_enterprise_document_unescapes_literal_newlines_for_non_gmail_sources() -> None:
    """Regression: P0.5 found literal \\n left in Confluence/Drive/Jira/Slack/Fireflies chunks."""
    tid = uuid4()
    for src in ("confluence", "google_drive", "jira", "slack", "fireflies"):
        raw_content = (
            "Overview:\\n\\nEnvironment: prod\\nImpact: elevated 5xx\\n"
            "Observed: timeout spikes\\nStarting: 2026-03-12"
        )
        doc = BenchRawDocument(
            doc_id=f"dsid_{src}_nl",
            source_type=src,
            title="Incident Notes",
            source_uri=f"bench://{src}/dsid_{src}_nl",
            content=raw_content,
            allowed_scopes=["public_docs"],
        )
        chunks = chunk_enterprise_document(doc, tenant_id=tid, domain_id="dom_v3")
        assert chunks, f"Expected chunks for {src}"
        joined = "\n".join(ch.verbatim_content for ch in chunks)
        assert "\\n" not in joined, f"Literal \\\\n survived chunking for {src}: {joined!r}"
        assert "\nImpact: elevated 5xx" in joined, f"Expected unescaped newline for {src}"
