"""Regression tests for Task U2 AST error inspection, symbol ranker, and SEV-1 cleanups."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import tree_sitter_hcl
import tree_sitter_python
import tree_sitter_typescript
from tree_sitter import Language, Node, Parser

from context_scout.ast_engine.extractor_types import inspect_tree_errors
from context_scout.ast_engine.symbol_ranker import (
    RankableEdge,
    RankableSymbol,
    rank_symbols,
    resolve_dotted_module_paths,
)
from context_scout.retrieval_v3.live_service import LiveV3DocumentService


def _full_dfs_counts(root: Node) -> tuple[bool, int, int]:
    """Unpruned reference walk across the entire tree-sitter AST."""
    if not root.has_error:
        return False, 0, 0
    errors = 0
    missing = 0
    stack: list[Node] = [root]
    while stack:
        node = stack.pop()
        if node.is_error or node.type == "ERROR":
            errors += 1
        if node.is_missing:
            missing += 1
        stack.extend(reversed(node.children))
    return True, errors, missing


@pytest.mark.parametrize(
    ("lang", "snippet"),
    [
        ("python", b"def f():\n    x = 1\x00\n    return x\n"),
        ("python", b"def f():\n    if x\n        pass\n"),
        ("python", b"def f(\n    x = 1\n"),
        ("typescript", b"function f() { return 1;\x00 }\n"),
        ("typescript", b"function f(a: number { return a; }\n"),
        ("hcl", b'resource "a" "b" { x = 1\x00 }\n'),
        ("hcl", b'resource "a" "b" {\n  x = 1\n'),
        ("python", b"def ok(x: int) -> int:\n    return x + 1\n"),
    ],
)
def test_inspect_tree_errors_matches_full_dfs(lang: str, snippet: bytes) -> None:
    """inspect_tree_errors must never skip nested ERROR/MISSING nodes across Python/TS/HCL."""
    if lang == "python":
        parser = Parser(Language(tree_sitter_python.language()))
    elif lang == "typescript":
        parser = Parser(Language(tree_sitter_typescript.language_typescript()))
    else:
        parser = Parser(Language(tree_sitter_hcl.language()))
    tree = parser.parse(snippet)
    assert inspect_tree_errors(tree.root_node) == _full_dfs_counts(tree.root_node)


def test_symbol_ranker_prevents_unranked_file_def_idf_inversion() -> None:
    """An exact short-name hit in an unranked file cannot outrank #1 file's matching method."""
    syms_by_file = {
        "pkg/core.py": [
            RankableSymbol(
                symbol_id="pkg/core.py::Engine.run",
                short_name="run",
                qualified_name="Engine.run",
                kind="method",
                file_path="pkg/core.py",
                start_line=10,
                end_line=40,
                signature="def run(self, query_plan: Plan) -> Result:",
                docstring="Execute query plan normalization and return rows.",
            )
        ],
        "pkg/unrelated_helper.py": [
            RankableSymbol(
                symbol_id="pkg/unrelated_helper.py::query_plan",
                short_name="query_plan",
                qualified_name="query_plan",
                kind="function",
                file_path="pkg/unrelated_helper.py",
                start_line=1,
                end_line=10,
            )
        ],
    }
    ranked = rank_symbols(
        ranked_files=[("pkg/core.py", 20.0)],
        symbols_by_file=syms_by_file,
        matched_lines_by_file={"pkg/core.py": [(18, 4.0), (22, 4.0)]},
        query_terms=["query_plan"],
        exact_def_idf={"pkg/unrelated_helper.py::query_plan": 9.5},
        top_k_files=1,
    )
    assert ranked
    assert ranked[0].symbol_id == "pkg/core.py::Engine.run"


def test_symbol_ranker_class_body_fallback_and_no_in_func_scores_gate() -> None:
    """Class-body hits map to __init__; docstring/signature overlap works without exact def hit."""
    syms_by_file = {
        "pkg/model.py": [
            RankableSymbol(
                symbol_id="pkg/model.py::Widget",
                short_name="Widget",
                qualified_name="Widget",
                kind="class",
                file_path="pkg/model.py",
                start_line=1,
                end_line=60,
            ),
            RankableSymbol(
                symbol_id="pkg/model.py::Widget.__init__",
                short_name="__init__",
                qualified_name="Widget.__init__",
                kind="method",
                file_path="pkg/model.py",
                start_line=10,
                end_line=20,
                signature="def __init__(self, timeout: int = 30):",
            ),
            RankableSymbol(
                symbol_id="pkg/model.py::Widget.render_badge",
                short_name="render_badge",
                qualified_name="Widget.render_badge",
                kind="method",
                file_path="pkg/model.py",
                start_line=22,
                end_line=45,
                signature="def render_badge(self, label: str) -> str:",
                docstring="Formats HTML escape tokens for widget badge rendering.",
            ),
            RankableSymbol(
                symbol_id="pkg/model.py::Widget.noop",
                short_name="noop",
                qualified_name="Widget.noop",
                kind="method",
                file_path="pkg/model.py",
                start_line=47,
                end_line=55,
            ),
        ]
    }
    # Executable class-body line 58 (past header+8, outside methods) routes to Widget.__init__.
    ranked_init = rank_symbols(
        ranked_files=[("pkg/model.py", 12.0)],
        symbols_by_file=syms_by_file,
        matched_lines_by_file={"pkg/model.py": [(58, 5.0)]},
        query_terms=[],
        include_classes=False,
    )
    assert ranked_init[0].symbol_id == "pkg/model.py::Widget.__init__"
    assert ranked_init[0].line_score > 0.0

    # Class header line 5 distributes across all methods rather than hijacking __init__.
    ranked_hdr = rank_symbols(
        ranked_files=[("pkg/model.py", 12.0)],
        symbols_by_file=syms_by_file,
        matched_lines_by_file={"pkg/model.py": [(5, 5.0)]},
        query_terms=[],
        include_classes=False,
    )
    hdr_by_id = {r.symbol_id: r for r in ranked_hdr}
    assert hdr_by_id["pkg/model.py::Widget.render_badge"].line_score > 0.0
    assert hdr_by_id["pkg/model.py::Widget.noop"].line_score > 0.0

    # No matched lines and no exact_def_idf -> render_badge still ranks #1 via docstring/signature.
    ranked_doc = rank_symbols(
        ranked_files=[("pkg/model.py", 12.0)],
        symbols_by_file=syms_by_file,
        query_terms=["escape", "badge", "label"],
        include_classes=False,
    )
    assert ranked_doc[0].symbol_id == "pkg/model.py::Widget.render_badge"
    assert ranked_doc[0].text_score > 0.0


def test_symbol_ranker_1hop_ast_edge_propagation() -> None:
    """CALLS/USES_TYPE/INHERITS edges boost 1-hop neighbors over unconnected siblings."""
    syms_by_file = {
        "pkg/flow.py": [
            RankableSymbol(
                symbol_id="pkg/flow.py::seed",
                short_name="seed",
                qualified_name="seed",
                kind="function",
                file_path="pkg/flow.py",
                start_line=1,
                end_line=10,
            ),
            RankableSymbol(
                symbol_id="pkg/flow.py::callee",
                short_name="callee",
                qualified_name="callee",
                kind="function",
                file_path="pkg/flow.py",
                start_line=12,
                end_line=22,
            ),
            RankableSymbol(
                symbol_id="pkg/flow.py::isolated",
                short_name="isolated",
                qualified_name="isolated",
                kind="function",
                file_path="pkg/flow.py",
                start_line=24,
                end_line=34,
            ),
        ]
    }
    edges = [
        RankableEdge(
            source_id="pkg/flow.py::seed",
            target_id="pkg/flow.py::callee",
            edge_kind="CALLS",
        )
    ]
    ranked = rank_symbols(
        ranked_files=[("pkg/flow.py", 10.0)],
        symbols_by_file=syms_by_file,
        edges=edges,
        matched_lines_by_file={"pkg/flow.py": [(5, 6.0)]},
    )
    ids = [r.symbol_id for r in ranked]
    assert ids.index("pkg/flow.py::callee") < ids.index("pkg/flow.py::isolated")
    by_id = {r.symbol_id: r for r in ranked}
    assert by_id["pkg/flow.py::callee"].graph_score > 0.0


def test_symbol_ranker_saturates_line_hits_and_caps_graph_hubs() -> None:
    """Repeated line hits and 1-hop hub edges cannot swamp #1 file or zero-hit bounds."""
    syms_by_file = {
        "pkg/top.py": [
            RankableSymbol(
                symbol_id="pkg/top.py::target_fn",
                short_name="target_fn",
                qualified_name="target_fn",
                kind="function",
                file_path="pkg/top.py",
                start_line=1,
                end_line=20,
            )
        ],
        "pkg/hub.py": [
            RankableSymbol(
                symbol_id="pkg/hub.py::noisy_save",
                short_name="noisy_save",
                qualified_name="noisy_save",
                kind="method",
                file_path="pkg/hub.py",
                start_line=1,
                end_line=120,
            ),
            RankableSymbol(
                symbol_id="pkg/hub.py::zero_hit_hub",
                short_name="zero_hit_hub",
                qualified_name="zero_hit_hub",
                kind="method",
                file_path="pkg/hub.py",
                start_line=122,
                end_line=140,
            ),
        ],
    }
    edges = [
        RankableEdge("pkg/hub.py::noisy_save", "pkg/hub.py::zero_hit_hub", "CALLS"),
        RankableEdge("pkg/top.py::target_fn", "pkg/hub.py::zero_hit_hub", "CALLS"),
    ]
    ranked = rank_symbols(
        ranked_files=[("pkg/top.py", 30.0), ("pkg/hub.py", 12.0)],
        symbols_by_file=syms_by_file,
        edges=edges,
        matched_lines_by_file={
            "pkg/top.py": [(5, 5.0), (8, 5.0)],
            "pkg/hub.py": [(ln, 5.0) for ln in range(2, 62)],
        },
        query_terms=["target_fn"],
    )
    by_id = {r.symbol_id: r for r in ranked}
    assert by_id["pkg/hub.py::zero_hit_hub"].graph_score <= 3.5
    assert ranked[0].symbol_id == "pkg/top.py::target_fn"


def test_symbol_ranker_class_header_no_init_hijack_and_class_def_propagation() -> None:
    """Class header hits distribute across methods; class exact_def_idf boosts enclosed methods."""
    syms_by_file = {
        "pkg/ops.py": [
            RankableSymbol(
                symbol_id="pkg/ops.py::Window",
                short_name="Window",
                qualified_name="Window",
                kind="class",
                file_path="pkg/ops.py",
                start_line=10,
                end_line=80,
            ),
            RankableSymbol(
                symbol_id="pkg/ops.py::Window.__init__",
                short_name="__init__",
                qualified_name="Window.__init__",
                kind="method",
                file_path="pkg/ops.py",
                start_line=25,
                end_line=35,
            ),
            RankableSymbol(
                symbol_id="pkg/ops.py::Window.as_sql",
                short_name="as_sql",
                qualified_name="Window.as_sql",
                kind="method",
                file_path="pkg/ops.py",
                start_line=37,
                end_line=60,
            ),
            RankableSymbol(
                symbol_id="pkg/ops.py::unrelated_fn",
                short_name="unrelated_fn",
                qualified_name="unrelated_fn",
                kind="function",
                file_path="pkg/ops.py",
                start_line=85,
                end_line=95,
            ),
        ]
    }
    # Match on class header line 10 boosts __init__ and as_sql equally (no __init__ hijack).
    ranked = rank_symbols(
        ranked_files=[("pkg/ops.py", 15.0)],
        symbols_by_file=syms_by_file,
        matched_lines_by_file={"pkg/ops.py": [(10, 8.0)]},
        exact_def_idf={"pkg/ops.py::Window": 5.0},
    )
    by_id = {r.symbol_id: r for r in ranked}
    assert by_id["pkg/ops.py::Window.as_sql"].def_score > 0.0
    assert by_id["pkg/ops.py::Window.as_sql"].line_score > 0.0
    assert by_id["pkg/ops.py::Window.as_sql"].score > by_id["pkg/ops.py::unrelated_fn"].score


def test_symbol_ranker_dunder_and_case_sensitive_short_identifiers() -> None:
    """Dunder __str__ and verbatim 1-2 char symbols (Y vs y) must preserve matching signal."""
    syms_by_file = {
        "pkg/fmt.py": [
            RankableSymbol(
                symbol_id="pkg/fmt.py::Fmt.__str__",
                short_name="__str__",
                qualified_name="Fmt.__str__",
                kind="method",
                file_path="pkg/fmt.py",
                start_line=1,
                end_line=10,
            ),
            RankableSymbol(
                symbol_id="pkg/fmt.py::Fmt.Y",
                short_name="Y",
                qualified_name="Fmt.Y",
                kind="method",
                file_path="pkg/fmt.py",
                start_line=12,
                end_line=20,
            ),
            RankableSymbol(
                symbol_id="pkg/fmt.py::Fmt.y",
                short_name="y",
                qualified_name="Fmt.y",
                kind="method",
                file_path="pkg/fmt.py",
                start_line=22,
                end_line=30,
            ),
            RankableSymbol(
                symbol_id="pkg/fmt.py::Fmt.other",
                short_name="other",
                qualified_name="Fmt.other",
                kind="method",
                file_path="pkg/fmt.py",
                start_line=32,
                end_line=40,
            ),
        ]
    }
    ranked_str = rank_symbols(
        ranked_files=[("pkg/fmt.py", 10.0)],
        symbols_by_file=syms_by_file,
        query_terms=["__str__"],
    )
    assert ranked_str[0].symbol_id == "pkg/fmt.py::Fmt.__str__"

    ranked_y = rank_symbols(
        ranked_files=[("pkg/fmt.py", 10.0)],
        symbols_by_file=syms_by_file,
        query_terms=["Fmt.Y"],
    )
    assert ranked_y[0].symbol_id == "pkg/fmt.py::Fmt.Y"


def test_symbol_ranker_steep_diversity_after_top2_per_file() -> None:
    """After top-2 undamped symbols from file #1, file #2's top method beats file #1's #3."""
    f1_syms = [
        RankableSymbol(f"f1.py::m{i}", f"m{i}", f"m{i}", "function", "f1.py", i * 10, i * 10 + 5)
        for i in range(1, 5)
    ]
    f2_syms = [RankableSymbol("f2.py::best", "best", "best", "function", "f2.py", 1, 10)]
    ranked = rank_symbols(
        ranked_files=[("f1.py", 20.0), ("f2.py", 14.0)],
        symbols_by_file={"f1.py": f1_syms, "f2.py": f2_syms},
        max_per_file_undamped=2,
    )
    ids = [r.symbol_id for r in ranked]
    assert ids.index("f2.py::best") < ids.index("f1.py::m3")


def test_resolve_dotted_module_paths_generic() -> None:
    """Dotted Python module/symbol references resolve to module files generically."""
    files = ["pkg/sub/utils.py", "pkg/other/__init__.py", "src/alpha/beta.py"]
    hits = resolve_dotted_module_paths(
        ["pkg.sub.utils.format_item", "pkg.other.helper", "alpha.beta.run"],
        files,
    )
    assert hits["pkg/sub/utils.py"] > 0.0
    assert hits["pkg/other/__init__.py"] > 0.0
    assert hits["src/alpha/beta.py"] > 0.0


def test_resolve_bm25s_dir_rejects_nul_and_symlinked_doc_ids(tmp_path: Path) -> None:
    """SEV-1 guard: override must reject NUL bytes and symlinked doc_ids.json."""
    svc = LiveV3DocumentService(rls_pool=None, domains_dir=tmp_path)  # type: ignore[arg-type]

    real_dir = tmp_path / "idx_ok"
    real_dir.mkdir()
    target_json = tmp_path / "secret.json"
    target_json.write_text('["d1"]', encoding="utf-8")
    (real_dir / "doc_ids.json").write_text('["d1"]', encoding="utf-8")
    assert svc._resolve_bm25s_dir("dom", real_dir) == real_dir.resolve()

    nul_path = Path(f"{real_dir}\x00evil")
    assert svc._resolve_bm25s_dir("dom", nul_path) is None

    sym_dir = tmp_path / "idx_sym"
    sym_dir.mkdir()
    (sym_dir / "doc_ids.json").symlink_to(target_json)
    assert svc._resolve_bm25s_dir("dom", sym_dir) is None

    # Ensure mypy keeps typing happy when mocking/passing Any
    _unused: Any = svc
    assert _unused is not None
