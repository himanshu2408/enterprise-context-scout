"""Unit tests for cross-benchmark metrics, diff parsing, stratification, and canary guards."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.cross_bench.metrics import (  # noqa: E402
    all_gold_hit_at_k,
    assert_canary_disjoint,
    mrr,
    ndcg_at_k,
    parse_unified_diff_modified_lines,
    recall_at_k,
    stratified_sample,
    wilson_ci,
)


def test_wilson_ci_bounds_and_edge_cases() -> None:
    assert wilson_ci(0, 0) == (0.0, 0.0)
    lo0, hi0 = wilson_ci(0, 100)
    assert lo0 == 0.0 and 0.03 < hi0 < 0.05
    lo1, hi1 = wilson_ci(100, 100)
    assert 0.95 < lo1 < 0.97 and hi1 == 1.0
    lo, hi = wilson_ci(50, 100)
    assert 0.39 < lo < 0.41 and 0.59 < hi < 0.61


def test_ranking_metrics_deduplicate_candidates() -> None:
    ranked = ["a", "a", "b", "c"]
    assert recall_at_k(ranked, ["a", "c"], k=2) == 0.5
    assert recall_at_k(ranked, ["a", "c"], k=3) == 1.0
    assert all_gold_hit_at_k(ranked, ["a", "b"], k=2) is True
    assert all_gold_hit_at_k(ranked, ["a", "c"], k=2) is False
    assert mrr(["x", "x", "b"], ["b"]) == 0.5
    ndcg = ndcg_at_k(["a", "a", "b"], ["b"], k=2)
    assert ndcg is not None and abs(ndcg - (1.0 / (math.log2(3.0)))) < 1e-9
    assert recall_at_k(["a"], [], k=5) is None
    assert ndcg_at_k(["a"], [], k=5) is None


def test_stratified_sample_deterministic_and_balanced() -> None:
    items = [(f"g{g}_{i}", f"g{g}") for g in range(4) for i in range(25)]
    s1 = stratified_sample(items, lambda x: x[1], total=20, seed=42)
    s2 = stratified_sample(items, lambda x: x[1], total=20, seed=42)
    assert s1 == s2
    assert len(s1) == 20
    counts = {f"g{g}": sum(1 for _, grp in s1 if grp == f"g{g}") for g in range(4)}
    assert counts == {"g0": 5, "g1": 5, "g2": 5, "g3": 5}


def test_parse_unified_diff_modified_lines_handles_mod_and_insert() -> None:
    diff = "\n".join(
        [
            "diff --git a/pkg/foo.py b/pkg/foo.py",
            "--- a/pkg/foo.py",
            "+++ b/pkg/foo.py",
            "@@ -10,4 +10,5 @@ def bar():",
            " ctx1",
            "-old_line",
            "+new_line_1",
            "+new_line_2",
            " ctx2",
            "diff --git a/pkg/baz.py b/pkg/baz.py",
            "--- a/pkg/baz.py",
            "+++ b/pkg/baz.py",
            "@@ -20,0 +21,2 @@ def qux():",
            "+inserted_1",
            "+inserted_2",
        ]
    )
    parsed = parse_unified_diff_modified_lines(diff)
    assert parsed["pkg/foo.py"] == {11}
    assert parsed["pkg/baz.py"] == {20}


def test_assert_canary_disjoint_detects_collision(tmp_path: Path) -> None:
    train = tmp_path / "train.jsonl"
    q = "What is the unique benchmark question used strictly for testing canary detection?"
    train.write_text(json.dumps({"prompt": q}) + "\n", encoding="utf-8")
    hit = assert_canary_disjoint([q], [train])
    assert hit["clean"] is False and hit["collisions"] == 1
    clean = assert_canary_disjoint(
        ["Completely unrelated question that never appears in training data."], [train]
    )
    assert clean["clean"] is True and clean["collisions"] == 0
