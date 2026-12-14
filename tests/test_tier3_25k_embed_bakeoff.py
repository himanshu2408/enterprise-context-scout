"""Unit & isolation guard tests for Tier 3 25k-slice embedder bake-off."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any
from unittest.mock import patch
from uuid import UUID, uuid4

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from context_scout.config import ModelGovernancePolicy
from context_scout.db.schema import DocChunkRecord
from context_scout.evals.enterprise_rag_bench.bulk_loader import DiskEmbeddingCache
from context_scout.evals.enterprise_rag_bench.embed_bakeoff_25k import (
    BAKEOFF_ARMS_BY_SLUG,
    EPHEMERAL_APP_ROLE,
    _ingest_arm_into_bakeoff_db,
    derive_bakeoff_db_urls,
    drop_bakeoff_database,
    ensure_bakeoff_database,
    make_chunk_embed_text_fn,
    select_doc_ids_for_25k_bakeoff,
    validate_bakeoff_domain_id,
    write_bakeoff_ledger,
)
from context_scout.retrieval.embedder import (
    LocalSemanticEmbedder,
    clear_local_embedder_caches,
    format_embeddinggemma_titled_document,
    resolve_embedding_model_spec,
)


def _make_chunk(
    *,
    doc_id: str = "d1",
    doc_title: str = "Incident Postmortem 42",
    embedding_space_id: str = "embeddinggemma-2-768",
) -> DocChunkRecord:
    return DocChunkRecord(
        chunk_id=uuid4(),
        tenant_id=UUID("11111111-2222-4333-8444-555555555555"),
        domain_id="bench_redwood_25k_test",
        doc_id=doc_id,
        doc_title=doc_title,
        source_uri=f"bench://confluence/{doc_id}",
        market_scope=None,
        published_date=None,
        authority_weight=1.0,
        section_heading="Root Cause",
        contextual_header="[d1 | confluence | 2026-01-01 | Root Cause]",
        verbatim_content="Database connection pool exhausted at 10:15 UTC.",
        metadata_json={},
        allowed_scopes=["public_eng"],
        embedding=[],
        source_type="confluence",
        version_str="1",
        is_stale=False,
        stale_reason=None,
        embedding_space_id=embedding_space_id,
        chunk_ordinal=0,
        is_low_signal=False,
    )


def test_registry_and_specs_approve_06b_candidates_fail_closed_safetensors() -> None:
    policy = ModelGovernancePolicy.default()
    for mid, expected_dim, expected_q_prompt in (
        ("google/embeddinggemma-2", 768, "query"),
        ("Qwen/Qwen3-Embedding-0.6B", 1024, "query"),
        ("Octen/Octen-Embedding-0.6B", 1024, "query"),
        ("microsoft/harrier-oss-v1-0.6b", 1024, "web_search_query"),
    ):
        assert policy.validate_local_model_id(mid) == mid
        spec, dim = resolve_embedding_model_spec(mid)
        assert dim == expected_dim
        assert spec.query_prompt_name == expected_q_prompt

    assert policy.validate_weights_safety(["model.safetensors"], trust_remote_code=False) == [
        "model.safetensors"
    ]
    with pytest.raises(ValueError, match="auto_map"):
        policy.validate_weights_safety(
            ["model.safetensors"],
            config_payload={"auto_map": {"AutoModel": "remote.Model"}},
        )


def test_disk_embedding_cache_legacy_key_unchanged_and_new_spaces_include_title(
    tmp_path: Path,
) -> None:
    c_leg_a = _make_chunk(doc_title="Alpha", embedding_space_id="embeddinggemma-2-768")
    c_leg_b = _make_chunk(doc_title="Beta", embedding_space_id="embeddinggemma-2-768")
    expected_legacy_payload = (
        f"embeddinggemma-2-768\n{c_leg_a.contextual_header}\n{c_leg_a.verbatim_content}"
    )
    expected_legacy_key = hashlib.sha256(expected_legacy_payload.encode("utf-8")).hexdigest()
    assert DiskEmbeddingCache.chunk_text_key(c_leg_a) == expected_legacy_key
    assert DiskEmbeddingCache.chunk_text_key(c_leg_b) == expected_legacy_key

    c_new_a = _make_chunk(doc_title="Alpha", embedding_space_id="embeddinggemma-2-768-titled")
    c_new_b = _make_chunk(doc_title="Beta", embedding_space_id="embeddinggemma-2-768-titled")
    assert DiskEmbeddingCache.chunk_text_key(c_new_a) != DiskEmbeddingCache.chunk_text_key(c_new_b)

    c_oct_a = _make_chunk(doc_title="Alpha", embedding_space_id="octen-embedding-0.6b-1024")
    c_oct_b = _make_chunk(doc_title="Beta", embedding_space_id="octen-embedding-0.6b-1024")
    assert DiskEmbeddingCache.chunk_text_key(c_oct_a) != DiskEmbeddingCache.chunk_text_key(c_oct_b)

    cache = DiskEmbeddingCache(cache_dir=tmp_path / "emb", dim=4)
    seen_texts: list[str] = []

    def _fake_embed(texts: list[str]) -> list[list[float]]:
        seen_texts.extend(texts)
        return [[0.5, 0.5, 0.5, 0.5] for _ in texts]

    titled_fn = make_chunk_embed_text_fn(BAKEOFF_ARMS_BY_SLUG["gemma_titled"])
    assert titled_fn is not None
    cache.embed_with_cache([c_new_a, c_new_b], embed_fn=_fake_embed, format_text_fn=titled_fn)
    assert seen_texts[0].startswith("title: Alpha | text: ")
    assert seen_texts[1].startswith("title: Beta | text: ")


def test_embedder_prevents_gemma_double_prefix_and_routes_harrier_and_octen_prompts() -> None:
    clear_local_embedder_caches()
    calls: list[tuple[list[str], dict[str, Any]]] = []

    class _FakeSTModel:
        def __init__(self, prompts: dict[str, str]) -> None:
            self.prompts = prompts

        def encode(self, inputs: list[str], **kwargs: Any) -> list[list[float]]:
            calls.append((list(inputs), dict(kwargs)))
            is_gemma = "document" in self.prompts and "title:" in self.prompts["document"]
            dim = 768 if is_gemma else 1024
            return [[0.1] * dim for _ in inputs]

    # 1. google/embeddinggemma-2 titled vs untitled
    gemma_model = _FakeSTModel(
        {"document": "title: none | text: ", "query": "task: search result | query: "}
    )
    gemma_emb = LocalSemanticEmbedder(model_id="google/embeddinggemma-2", device="cpu")
    with patch.object(gemma_emb, "_load_model", return_value=gemma_model):
        gemma_emb.embed_documents(["raw body untitled"])
        assert calls[-1][0] == ["raw body untitled"]
        assert calls[-1][1].get("prompt_name") == "document"

        gemma_emb.embed_documents(["body with title"], doc_titles=["Doc Alpha"])
        assert calls[-1][0] == ["title: Doc Alpha | text: body with title"]
        assert calls[-1][1].get("prompt") == ""
        assert "prompt_name" not in calls[-1][1]

        pre = format_embeddinggemma_titled_document("Doc Beta", "preformatted body")
        gemma_emb.embed_documents([pre])
        assert calls[-1][0] == ["title: Doc Beta | text: preformatted body"]
        assert calls[-1][1].get("prompt") == ""
        assert "prompt_name" not in calls[-1][1]

    # 2. Octen keeps prompt_name="document" on is_query=False
    octen_model = _FakeSTModel({"query": "Instruct: ...", "document": " "})
    octen_emb = LocalSemanticEmbedder(model_id="Octen/Octen-Embedding-0.6B", device="cpu")
    with patch.object(octen_emb, "_load_model", return_value=octen_model):
        octen_emb.embed_documents(["title: Not Gemma | text: keeps document prompt"])
        assert calls[-1][1].get("prompt_name") == "document"
        octen_emb.embed_query("find incident")
        assert calls[-1][1].get("prompt_name") == "query"

    # 3. Harrier uses web_search_query for is_query=True and omits prompt on documents
    harrier_model = _FakeSTModel({"web_search_query": "Instruct: ...\nQuery: "})
    harrier_emb = LocalSemanticEmbedder(model_id="microsoft/harrier-oss-v1-0.6b", device="cpu")
    with patch.object(harrier_emb, "_load_model", return_value=harrier_model):
        harrier_emb.embed_query("search latency")
        assert calls[-1][1].get("prompt_name") == "web_search_query"
        harrier_emb.embed_documents(["passage text"])
        assert "prompt_name" not in calls[-1][1]
        assert "prompt" not in calls[-1][1]
    clear_local_embedder_caches()


def test_bakeoff_db_guards_and_25k_slice_zero_test_leakage(tmp_path: Path) -> None:
    assert validate_bakeoff_domain_id("bench_redwood_25k_gemma_legacy") == (
        "bench_redwood_25k_gemma_legacy"
    )
    with pytest.raises(ValueError, match="non-25k-bakeoff"):
        validate_bakeoff_domain_id("bench_redwood_512k")
    with pytest.raises(ValueError, match="Refusing to drop protected"):
        drop_bakeoff_database(
            "postgresql://postgres:pw@127.0.0.1:54330/context_scout_bench",
            bakeoff_db_name="context_scout_bench",
        )

    with pytest.raises(ValueError, match="main/default DB"):
        derive_bakeoff_db_urls(
            "postgresql://postgres:pw@127.0.0.1:5432/context_scout",
            "postgresql://scout_app_user:pw@127.0.0.1:5432/context_scout",
            main_db_identities={(5432, "context_scout")},
        )
    adm, app = derive_bakeoff_db_urls(
        "postgresql://postgres:pw@127.0.0.1:54330/context_scout_bench",
        "postgresql://scout_app_user:pw@127.0.0.1:54330/context_scout_bench",
        main_db_identities={(54329, "context_scout")},
    )
    assert adm.endswith("/context_scout_bench_25k")
    assert app.endswith("/context_scout_bench_25k")

    doc_pq = tmp_path / "documents.parquet"
    doc_ids = [f"d_{i}" for i in range(60)]
    srcs = ["confluence" if i % 2 == 0 else "slack" for i in range(60)]
    pq.write_table(pa.table({"doc_id": doc_ids, "source_type": srcs}), doc_pq)

    dev_gold = {"d_0", "d_1", "d_2"}
    test_gold = {"d_2", "d_3", "d_4", "d_5"}  # d_2 overlaps; d_3..d_5 are test-only
    sel, rest = select_doc_ids_for_25k_bakeoff(
        doc_pq,
        dev_gold_doc_ids=dev_gold,
        test_gold_doc_ids=test_gold,
        target_docs=25,
        restricted_count=4,
        manifest_path=tmp_path / "slice.json",
    )
    assert len(sel) == 25
    assert dev_gold.issubset(sel)
    assert len(rest) == 4
    assert (sel - dev_gold).isdisjoint(test_gold)
    assert rest.isdisjoint(test_gold)

    # Ledger writer keeps paths repo-relative and computes deltas cleanly
    fake_reports = [
        {
            "recorded_at_utc": "2026-12-14T01:00:00Z",
            "arm": "gemma_legacy",
            "label": "(a)",
            "model_id": "google/embeddinggemma-2",
            "dimensions": 768,
            "embedding_space_id": "embeddinggemma-2-768",
            "oracle_hnsw_recall_at_10": 1.0,
            "ingest": {"chunks_per_sec": 300.0, "embed_seconds": 10.0},
            "dev50": {
                "r_at_10": 0.80,
                "stage_recalls": {"dense_only": {"r150": 0.75}, "fused_stage1": {"r150": 0.83}},
            },
            "dev150": {
                "r_at_10": 0.78,
                "r_at_20": 0.82,
                "semantic_r_at_10": 0.65,
                "acl_leaks": 0,
                "stage_recalls": {"dense_only": {"r150": 0.74}, "fused_stage1": {"r150": 0.83}},
            },
        },
        {
            "recorded_at_utc": "2026-12-14T01:10:00Z",
            "arm": "harrier_06b",
            "label": "(e)",
            "model_id": "microsoft/harrier-oss-v1-0.6b",
            "dimensions": 1024,
            "embedding_space_id": "harrier-oss-v1-0.6b-1024",
            "oracle_hnsw_recall_at_10": 1.0,
            "ingest": {"chunks_per_sec": 220.0, "embed_seconds": 15.0},
            "dev50": {
                "r_at_10": 0.85,
                "stage_recalls": {"dense_only": {"r150": 0.84}, "fused_stage1": {"r150": 0.90}},
            },
            "dev150": {
                "r_at_10": 0.81,
                "r_at_20": 0.85,
                "semantic_r_at_10": 0.72,
                "acl_leaks": 0,
                "stage_recalls": {"dense_only": {"r150": 0.83}, "fused_stage1": {"r150": 0.89}},
            },
        },
    ]
    with patch(
        "context_scout.evals.enterprise_rag_bench.embed_bakeoff_25k._git_provenance",
        return_value=("abc1234", "feat/tier3-25k-embed-bakeoff"),
    ):
        j_p, m_p = write_bakeoff_ledger(fake_reports, ledger_dir=tmp_path / "ledgers")
    assert j_p.is_file() and m_p.is_file()
    md_txt = m_p.read_text(encoding="utf-8")
    assert "/Users/" not in md_txt
    assert "**GO**" in md_txt


def test_ephemeral_role_provisioning_and_throughput_sidecar_carryover(tmp_path: Path) -> None:
    import json
    from unittest.mock import MagicMock

    executed_sql: list[str] = []

    class _FakeConn:
        def __enter__(self) -> _FakeConn:
            return self

        def __exit__(self, *args: object) -> None:
            return None

        def execute(self, stmt: Any, params: object = None) -> MagicMock:
            _ = params
            executed_sql.append(str(stmt))
            m = MagicMock()
            m.fetchone.return_value = None
            return m

    with (
        patch("psycopg.connect", return_value=_FakeConn()),
        patch(
            "context_scout.evals.enterprise_rag_bench.embed_bakeoff_25k.run_alembic_upgrade"
        ) as mock_upg,
    ):
        app_url = ensure_bakeoff_database(
            "postgresql://postgres:pw@127.0.0.1:54330/context_scout_bench",
            "postgresql://postgres:pw@127.0.0.1:54330/context_scout_bench_25k",
            None,
            use_ephemeral_app_role=True,
        )
        assert f"{EPHEMERAL_APP_ROLE}:" in app_url
        assert app_url.endswith("/context_scout_bench_25k")
        mock_upg.assert_called_once()
        assert mock_upg.call_args.kwargs["app_db_url"] is None
        assert mock_upg.call_args.kwargs["grant_iam_principals"] == (EPHEMERAL_APP_ROLE,)
        assert any("NOBYPASSRLS INHERIT" in s for s in executed_sql)

        executed_sql.clear()
        drop_bakeoff_database("postgresql://postgres:pw@127.0.0.1:54330/context_scout_bench")
        assert any("DROP DATABASE IF EXISTS" in s for s in executed_sql)
        assert any("DROP ROLE IF EXISTS" in s for s in executed_sql)

    # Verify throughput.json sidecar carries chunks_per_sec across 100% cache-hit re-runs
    doc_pq = tmp_path / "docs.parquet"
    pq.write_table(
        pa.table(
            {
                "doc_id": ["d_0"],
                "source_type": ["confluence"],
                "title": ["Doc Zero"],
                "content": ["A short enterprise note for chunk throughput carryover."],
            }
        ),
        doc_pq,
    )
    arm = BAKEOFF_ARMS_BY_SLUG["gemma_legacy"]
    emb_dir = tmp_path / "embeddings_gemma_legacy"
    emb_dir.mkdir(parents=True, exist_ok=True)
    (emb_dir / "throughput.json").write_text(
        json.dumps({"chunks_embedded": 100, "embed_seconds": 0.25, "chunks_per_sec": 400.0}),
        encoding="utf-8",
    )

    class _FakeEmbedder:
        def __init__(self, **_kw: Any) -> None:
            pass

        def embed_documents(self, texts: list[str], batch_size: int = 32) -> list[list[float]]:
            _ = batch_size
            return [[0.1] * 768 for _ in texts]

    # Seed the single chunk vector on disk so run hits 100% cache
    from context_scout.evals.enterprise_rag_bench.chat_aware_chunker import (
        BenchRawDocument,
        chunk_enterprise_document,
    )

    raw_doc = BenchRawDocument(
        doc_id="d_0",
        source_type="confluence",
        title="Doc Zero",
        source_uri="bench://confluence/d_0",
        content="A short enterprise note for chunk throughput carryover.",
        allowed_scopes=["public_eng", "public_docs"],
    )
    ch = chunk_enterprise_document(
        raw_doc,
        tenant_id=UUID("11111111-2222-4333-8444-555555555555"),
        domain_id=arm.domain_id,
        embedding_space_id=arm.embedding_space_id,
    )[0]
    DiskEmbeddingCache(cache_dir=emb_dir, dim=768).embed_with_cache(
        [ch],
        embed_fn=lambda ts: [[0.1] * 768 for _ in ts],
    )

    with (
        patch(
            "context_scout.evals.enterprise_rag_bench.embed_bakeoff_25k.reset_bakeoff_arm_tables"
        ),
        patch("context_scout.evals.enterprise_rag_bench.embed_bakeoff_25k.ensure_bench_domain"),
        patch(
            "context_scout.evals.enterprise_rag_bench.embed_bakeoff_25k.LocalSemanticEmbedder",
            _FakeEmbedder,
        ),
        patch(
            "context_scout.evals.enterprise_rag_bench.embed_bakeoff_25k.bulk_ingest_chunks_isolated",
            return_value=1,
        ),
        patch(
            "context_scout.evals.enterprise_rag_bench.embed_bakeoff_25k.build_bakeoff_hnsw_index",
            return_value=0.1,
        ),
    ):
        stats, _ = _ingest_arm_into_bakeoff_db(
            arm=arm,
            d_parquet=doc_pq,
            selected_ids={"d_0"},
            restricted_ids=set(),
            bakeoff_admin_url="postgresql://postgres:pw@127.0.0.1:54330/context_scout_bench_25k",
            bakeoff_app_url="postgresql://scout_bakeoff_25k_app:pw@127.0.0.1:54330/context_scout_bench_25k",
            bakeoff_cache_dir=tmp_path,
        )
    assert stats["cache_hits"] == 1
    assert stats["chunks_embedded"] == 0
    assert stats["chunks_per_sec"] == 400.0
    assert stats["throughput_carried_from_cache"] is True
