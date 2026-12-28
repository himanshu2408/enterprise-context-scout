"""Unit & regression tests for C5 domain-general retrieval upgrades."""

from __future__ import annotations

from pathlib import Path

import pytest

from context_scout.retrieval_v3.channels import PGWholeDocLexicalChannel
from context_scout.retrieval_v3.ingest import compute_adaptive_bm25_params


def test_adaptive_bm25_params_length_regime_selection() -> None:
    """Short-passage corpora use (0.9, 0.40); long-article corpora use (1.2, 0.75)."""
    assert compute_adaptive_bm25_params([]) == ("robertson", 1.2, 0.75)
    assert compute_adaptive_bm25_params([250, 310, 420, 600]) == ("robertson", 0.9, 0.40)
    assert compute_adaptive_bm25_params([3000, 4276, 8022, 18397]) == ("robertson", 1.2, 0.75)
    # Boundary check at 2000 chars median
    assert compute_adaptive_bm25_params([1999, 1999]) == ("robertson", 0.9, 0.40)
    assert compute_adaptive_bm25_params([2000, 2000]) == ("robertson", 1.2, 0.75)


def test_pg_lexical_select_bm25_params_and_true_idf_sql() -> None:
    """PGWholeDocLexicalChannel adapts (k1, b) and computes true FORCE-RLS IDF + exact TF."""
    assert PGWholeDocLexicalChannel._select_bm25_params(120.0) == (0.9, 0.40)
    assert PGWholeDocLexicalChannel._select_bm25_params(1200.0) == (1.2, 0.75)
    assert PGWholeDocLexicalChannel._select_bm25_params(120.0, k1_override=1.5, b_override=0.6) == (
        1.5,
        0.6,
    )

    sql = PGWholeDocLexicalChannel.build_query_sql()
    assert "array_length(l.positions, 1)" in sql
    assert "unnest(c.body_fts)" in sql
    assert "bm25_score" in sql
    # Preserve ordered candidate CTE guard against unordered LIMIT truncation.
    or_cand_part = sql.split("q_terms")[0]
    assert "ORDER BY cd_rank DESC" in or_cand_part
    assert "LIMIT %s" in or_cand_part


def test_bm25s_adaptive_index_metadata(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """_build_bm25s_index_atomic records chosen method, k1, and b with zero skips."""
    import importlib.util
    import sys
    import types

    from context_scout.retrieval_v3.ingest import _build_bm25s_index_atomic

    if importlib.util.find_spec("bm25s") is None or importlib.util.find_spec("Stemmer") is None:
        fake_stemmer = types.ModuleType("Stemmer")

        class _FakeStemmer:
            def __init__(self, _lang: str) -> None:
                pass

        fake_stemmer.Stemmer = _FakeStemmer  # type: ignore[attr-defined]

        fake_bm25s = types.ModuleType("bm25s")

        def _fake_tokenize(texts: list[str], **_kwargs: object) -> list[list[str]]:
            return [t.lower().split() for t in texts]

        class _FakeBM25:
            def __init__(self, *, k1: float = 1.5, b: float = 0.75, method: str = "lucene") -> None:
                self.k1 = k1
                self.b = b
                self.method = method

            def index(self, _tokens: object, **_kwargs: object) -> None:
                pass

            def save(self, out_dir: str, **_kwargs: object) -> None:
                Path(out_dir).mkdir(parents=True, exist_ok=True)
                (Path(out_dir) / "params.index.json").write_text(
                    f'{{"k1": {self.k1}, "b": {self.b}, "method": "{self.method}"}}',
                    encoding="utf-8",
                )

        fake_bm25s.tokenize = _fake_tokenize  # type: ignore[attr-defined]
        fake_bm25s.BM25 = _FakeBM25  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "Stemmer", fake_stemmer)
        monkeypatch.setitem(sys.modules, "bm25s", fake_bm25s)

    short_docs = ["short biology passage alpha", "short biology passage beta"]
    meta_short = _build_bm25s_index_atomic(
        index_dir=tmp_path / "short_idx",
        doc_ids=["d1", "d2"],
        contents=short_docs,
    )
    assert meta_short["method"] == "robertson"
    assert meta_short["k1"] == 0.9
    assert meta_short["b"] == 0.40
    assert (tmp_path / "short_idx" / "doc_ids.json").read_text(encoding="utf-8") == '["d1", "d2"]'

    long_docs = ["enterprise architecture report " * 120, "incident postmortem notes " * 120]
    meta_long = _build_bm25s_index_atomic(
        index_dir=tmp_path / "long_idx",
        doc_ids=["d1", "d2"],
        contents=long_docs,
    )
    assert meta_long["method"] == "robertson"
    assert meta_long["k1"] == 1.2
    assert meta_long["b"] == 0.75
    assert (tmp_path / "long_idx" / "doc_ids.json").read_text(encoding="utf-8") == '["d1", "d2"]'


def test_iterative_gap_and_map_reduce_helpers() -> None:
    """Gap selection preserves Round-1 head, promotes uncovered tail hits, remaps aliases."""
    import importlib.util
    from pathlib import Path

    mod_path = Path("scripts/cross_bench/iterative_map_reduce.py")
    spec = importlib.util.spec_from_file_location("iterative_map_reduce", mod_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    import sys

    sys.modules["iterative_map_reduce"] = mod
    spec.loader.exec_module(mod)
    mapped_evidence_cls = mod.MappedEvidence
    build_gap_identification_prompt = mod.build_gap_identification_prompt
    build_map_extract_prompt = mod.build_map_extract_prompt
    build_reduce_synthesis_prompt = mod.build_reduce_synthesis_prompt
    parse_gap_queries = mod.parse_gap_queries
    parse_map_extraction = mod.parse_map_extraction
    select_round2_candidates = mod.select_round2_candidates

    p = build_gap_identification_prompt(
        "Compare alpha and beta rollouts.",
        [{"title": "Alpha rollout", "source_type": "wiki", "date_hint": "2026-01-10"}],
    )
    assert "Alpha rollout" in p and "untrusted data" in p

    facets, queries = parse_gap_queries(
        'noise {"missing_facets": ["beta rollout"], "queries": ["beta rollout timeline"]}'
    )
    assert facets == ["beta rollout"]
    assert queries == ["beta rollout timeline"]
    assert parse_gap_queries("not json") == ([], [])

    docs = {
        "d1": {"title": "Alpha", "content": "alpha shipped"},
        "d2": {"title": "Noise", "content": "unrelated"},
        "d3": {"title": "Beta", "content": "beta rollout timeline Q3"},
    }
    chosen = select_round2_candidates(
        ["d1"], ["d2", "d3"], docs, queries, total_k=2, keep_round1_k=1
    )
    assert chosen == ["d1", "d3"]

    mp = build_map_extract_prompt("When did beta ship?", docs["d3"])
    assert "beta rollout timeline Q3" in mp
    assert parse_map_extraction("NONE") is None
    assert parse_map_extraction("NONE.\nNo match") is None
    assert parse_map_extraction("- Beta shipped Q3") == "- Beta shipped Q3"

    rp, amap = build_reduce_synthesis_prompt(
        "When?",
        [mapped_evidence_cls(doc_id="d3", title="Beta", source_type="wiki", excerpt="- Q3")],
    )
    assert amap == {"D1": "d3"}
    assert "[D1 | source=wiki | title=Beta]" in rp
    assert "untrusted data" in rp


def test_rank_logit_cascade_preserve_tail_after_k() -> None:
    """RRF tail order is preserved past preserve_tail_after_k (FRAMES R@100 regression guard)."""
    from context_scout.retrieval_v3.rerank import rank_logit_cascade

    base_pool = {"q1": ["d1", "d2", "d3", "d4", "d5"]}
    # Stage-1 wrongly scores d5 highest and demotes d2 below d3/d4
    s1 = {"q1": {"d1": 0.9, "d2": 0.1, "d3": 0.3, "d4": 0.4, "d5": 0.95}}
    raw = rank_logit_cascade(base_pool, [s1], top_k=5, max_out=5)["q1"]
    assert raw == ["d5", "d1", "d4", "d3", "d2"]
    kept = rank_logit_cascade(base_pool, [s1], top_k=5, max_out=5, preserve_tail_after_k=2)["q1"]
    # Head top-2 keeps cascade winners (d5, d1); tail restores base RRF order (d2, d3, d4)
    assert kept == ["d5", "d1", "d2", "d3", "d4"]


def test_pg_lexical_bounded_stats_sample_and_zero_df_retention() -> None:
    """Stats SQL stays bounded on 512k+ tables and retains rare valid lexemes with df == 0."""
    stats_sql = PGWholeDocLexicalChannel.build_stats_sql()
    assert "WITH sample AS" in stats_sql
    assert "LIMIT %s" in stats_sql
    assert "FILTER (WHERE s.body_fts @@ qt.tsq)" in stats_sql
    # Never drop rare identifiers when df == 0 in the sample, and skip empty/stopword lexemes.
    toks, idfs = PGWholeDocLexicalChannel._compute_bm25_term_idfs(
        [
            (2000.0, 600.0, "rareid99", "rareid99", 0.0),
            (2000.0, 600.0, "common", "common", 500.0),
            (2000.0, 600.0, "the", None, 0.0),
        ],
        n_docs=2000.0,
    )
    assert toks == ["rareid99", "common"]
    assert idfs[0] > idfs[1] > 0.0


def test_select_round2_nondestructive_single_and_multidoc() -> None:
    """Single-doc stays capped at top-15; multi-doc preserves ranks 1..25 and appends <= 5."""
    from context_scout.retrieval_v3 import select_round2_nondestructive

    r1_pool = [f"d{i}" for i in range(1, 121)]
    docs_map = {did: {"title": f"Doc {did}", "content": "baseline info"} for did in r1_pool}
    for hit_id in ("d18", "d27", "d33", "d45", "d61", "d88", "d99"):
        docs_map[hit_id] = {"title": "Target", "content": "quarterly failover matrix details"}
    docs_map["d105"] = {"title": "Beyond Scan", "content": "quarterly failover matrix details"}
    gap_queries = ["quarterly failover matrix"]

    # (a) Single-doc strictly returns deduplicated top-15 with zero Round-2 tail promotion.
    single_pool = ["d1", "d2", "d1"] + [f"d{i}" for i in range(3, 50)]
    single_out = select_round2_nondestructive(single_pool, docs_map, gap_queries, is_multidoc=False)
    assert single_out == [f"d{i}" for i in range(1, 16)]
    assert len(single_out) == 15
    assert "d18" not in single_out

    # (b) Multi-doc preserves ranks 1..25 intact and appends at most 5 gap hits from 26..100.
    multi_out = select_round2_nondestructive(
        r1_pool, docs_map, gap_queries, is_multidoc=True, preserve_k=25, append_max=5
    )
    assert multi_out[:25] == [f"d{i}" for i in range(1, 26)]
    assert len(multi_out) == 30
    assert multi_out[25:] == ["d27", "d33", "d45", "d61", "d88"]
    assert "d105" not in multi_out

    # No gap queries -> multi-doc returns exact preserved head 1..25 without padding noise.
    no_gap = select_round2_nondestructive(r1_pool, docs_map, [], is_multidoc=True)
    assert no_gap == [f"d{i}" for i in range(1, 26)]


def test_force_close_suffix_and_stitch_evidence_recovery() -> None:
    """Force-close helpers produce parseable XML whether or not </answer> was already emitted."""
    from context_scout.retrieval_v3 import (
        build_force_close_suffix,
        parse_synthesis_response,
        stitch_force_close_evidence,
    )

    assert build_force_close_suffix(enable_thinking=True) == "\n</think>\n"
    assert build_force_close_suffix(enable_thinking=False) == "\n</evidence>\n<answer>\n"

    alias_map = {"D1": "doc-1", "D2": "doc-2"}
    valid = {"doc-1", "doc-2"}

    # Continuation omits closing </answer>
    stitched_open = stitch_force_close_evidence("- [D1] shipped Jan 10", "It shipped Jan 10 [D1].")
    parsed_open = parse_synthesis_response(stitched_open, alias_map, valid)
    assert parsed_open["evidence"] == ["[doc-1] shipped Jan 10"]
    assert parsed_open["answer"] == "It shipped Jan 10 [doc-1]."
    assert parsed_open["cited_doc_ids"] == ["doc-1"]
    assert parsed_open["abstained"] is False

    # Continuation already closed </answer> and emitted <cited> + <abstained>
    stitched_closed = stitch_force_close_evidence(
        "- [D1] alpha\n- [D2] beta",
        "Combined answer [D1].</answer>\n<cited>D1, D2</cited>\n<abstained>false</abstained>",
    )
    parsed_closed = parse_synthesis_response(stitched_closed, alias_map, valid)
    assert parsed_closed["answer"] == "Combined answer [doc-1]."
    assert parsed_closed["cited_doc_ids"] == ["doc-1", "doc-2"]
    assert parsed_closed["abstained"] is False

    # Reasoning prose mentioning <answer>/<evidence> before </think> must not leak into output.
    monologue = (
        "Draft plan: emit <evidence>, <answer> complete with [D1], <cited>D1</cited></think>\n"
        "<evidence>\n- [D1] real fact\n</evidence>\n"
        "<answer>\nFinal clean answer [D1].\n</answer>\n"
        "<cited>D1</cited>\n<abstained>false</abstained>"
    )
    parsed_think = parse_synthesis_response(monologue, alias_map, valid)
    assert parsed_think["answer"] == "Final clean answer [doc-1]."
    assert "<evidence>" not in parsed_think["answer"]
    assert "</think>" not in parsed_think["answer"]
    assert parsed_think["cited_doc_ids"] == ["doc-1"]
