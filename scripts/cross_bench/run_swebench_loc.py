#!/usr/bin/env python3
"""Local zero-shot SWE-bench Verified Localization audit ($0 API, 0 Colab units).

Indexes each issue's repo at `base_commit` using our real code engine:
- `LocalTrigramZoektIndex` (in-process trigram inverted index + O(n) RE2)
- `PluginRegistry` / `PythonPlugin` (tree-sitter AST symbol extraction)

SEV-1 Tightening:
- Gold function/method targets are computed strictly by intersecting unified-diff modified
  line numbers at `base_commit` with AST symbol `[start_line, end_line]` spans.
- Zero host execution (ASI05): never runs repo code or tests.
"""

from __future__ import annotations

import argparse
import io
import json
import math
import re
import subprocess
import sys
import tarfile
import time
from collections import defaultdict
from pathlib import Path
from typing import Any
from uuid import UUID

import pyarrow.parquet as pq

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.cross_bench.metrics import (  # noqa: E402
    all_gold_hit_at_k,
    mean_or_none,
    parse_unified_diff_modified_lines,
    recall_at_k,
    sha256_file,
    stratified_sample,
    wilson_summary,
    write_json_atomic,
)

from context_scout.ast_engine.symbol_ranker import (  # noqa: E402
    RankableEdge,
    RankableSymbol,
    rank_symbols,
    resolve_dotted_module_paths,
)
from context_scout.plugins.registry import PluginRegistry  # noqa: E402
from context_scout.retrieval.zoekt.local_trigram_index import LocalTrigramZoektIndex  # noqa: E402
from context_scout.schemas.contracts import PrincipalContext, RoleType  # noqa: E402

CACHE_DIR = REPO_ROOT / ".cache/context_scout/cross_bench/swebench"
REPOS_DIR = CACHE_DIR / "repos"
OUT_DIR = CACHE_DIR / "results"
TENANT_ID = UUID("00000000-0000-0000-0000-00000000c404")
DOMAIN_ID = "bench_swebench_loc"
SCOPES = ["public_eng"]
MAX_FILE_BYTES = 512_000
MAX_FILES_PER_REPO = 8000

_STOPWORDS = frozenset(
    {
        "the",
        "and",
        "for",
        "with",
        "that",
        "this",
        "from",
        "are",
        "was",
        "were",
        "have",
        "has",
        "had",
        "not",
        "but",
        "what",
        "which",
        "who",
        "when",
        "where",
        "why",
        "how",
        "all",
        "any",
        "can",
        "will",
        "about",
        "into",
        "their",
        "there",
        "does",
        "did",
        "been",
        "being",
        "than",
        "then",
        "also",
        "more",
        "some",
        "such",
        "should",
        "would",
        "could",
        "using",
        "used",
        "use",
        "like",
        "just",
        "only",
        "error",
        "issue",
        "bug",
        "fix",
        "code",
        "file",
        "line",
        "test",
        "tests",
        "python",
        "true",
        "false",
        "none",
        "self",
        "return",
        "def",
        "class",
        "import",
        "traceback",
        "most",
        "recent",
        "call",
        "last",
        "exception",
        "value",
        "type",
        "while",
        "after",
        "before",
        "instead",
        "expected",
        "actual",
        "result",
    }
)
_FILE_PATH_RE = re.compile(r"\b([A-Za-z0-9_./-]+\.(?:py|pyi))\b")
_IDENT_RE = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]{2,}(?:\.[A-Za-z_][A-Za-z0-9_]*)*)\b")
_BACKTICK_RE = re.compile(r"`([^`\n]{2,120})`")
_SKIP_DIR_PARTS = frozenset(
    {
        ".git",
        "__pycache__",
        "node_modules",
        "docs",
        "doc",
        "examples",
        "benchmarks",
        "build",
        "dist",
    }
)


def _extract_query_terms(problem_statement: str) -> dict[str, list[str]]:
    """Extracts strictly zero-shot identifiers, dotted paths, file paths, and rare tokens."""
    text = problem_statement or ""
    paths: list[str] = []
    seen_p: set[str] = set()
    for m in _FILE_PATH_RE.findall(text):
        norm = m.strip("./")
        if norm and norm not in seen_p:
            seen_p.add(norm)
            paths.append(norm)

    symbols: list[str] = []
    seen_s: set[str] = set()
    # Prioritize backticked code spans, CamelCase, snake_case, and dotted names.
    for span in _BACKTICK_RE.findall(text):
        for tok in _IDENT_RE.findall(span):
            parts = tok.split(".")
            for cand in ([tok] if len(parts) > 1 else []) + parts:
                if len(cand) >= 3 and cand.lower() not in _STOPWORDS and cand not in seen_s:
                    seen_s.add(cand)
                    symbols.append(cand)
    for tok in _IDENT_RE.findall(text):
        low = tok.lower()
        if low in _STOPWORDS or len(tok) < 3:
            continue
        is_code_like = (
            "_" in tok
            or "." in tok
            or (any(c.isupper() for c in tok[1:]) and any(c.islower() for c in tok))
        )
        if is_code_like and tok not in seen_s:
            seen_s.add(tok)
            symbols.append(tok)

    # Also capture verbatim 1-2 char dotted/backticked identifiers (e.g. DateFormat.Y vs .y).
    for m_short in re.finditer(r"(?:\.([A-Za-z][A-Za-z0-9]?)\b|`([A-Za-z][A-Za-z0-9]?)`)", text):
        st = m_short.group(1) or m_short.group(2)
        if (
            st
            and st not in seen_s
            and st.lower()
            not in {
                "py",
                "id",
                "in",
                "is",
                "or",
                "if",
                "to",
                "of",
                "on",
                "at",
                "by",
                "as",
                "an",
                "no",
                "be",
                "do",
                "it",
                "we",
                "me",
            }
        ):
            seen_s.add(st)
            symbols.append(st)

    # Also collect top rare prose tokens as lower-weight backup.
    rare_tokens: list[str] = []
    seen_r: set[str] = set()
    for tok in _IDENT_RE.findall(text):
        low = tok.lower()
        if len(low) >= 4 and low not in _STOPWORDS and tok not in seen_s and low not in seen_r:
            seen_r.add(low)
            rare_tokens.append(low)

    return {
        "paths": paths[:16],
        "symbols": symbols[:28],
        "rare_tokens": rare_tokens[:20],
    }


def _ensure_bare_clone(repo: str, commit: str) -> Path:
    slug = repo.replace("/", "__")
    bare_dir = REPOS_DIR / f"{slug}.git"
    REPOS_DIR.mkdir(parents=True, exist_ok=True)
    if not bare_dir.is_dir():
        url = f"https://github.com/{repo}.git"
        print(f"[SWE] Cloning bare blobless repo {repo} ...")
        subprocess.run(
            ["git", "clone", "--bare", "--filter=blob:none", url, str(bare_dir)],
            check=True,
            capture_output=True,
            text=True,
            timeout=300,
        )
    # Verify commit exists locally; fetch if missing.
    chk = subprocess.run(
        ["git", "--git-dir", str(bare_dir), "cat-file", "-e", f"{commit}^{{commit}}"],
        capture_output=True,
        text=True,
    )
    if chk.returncode != 0:
        print(f"[SWE] Fetching commit {commit[:10]} for {repo} ...")
        subprocess.run(
            ["git", "--git-dir", str(bare_dir), "fetch", "--depth=1", "origin", commit],
            check=True,
            capture_output=True,
            text=True,
            timeout=180,
        )
    return bare_dir


def _load_repo_py_files_at_commit(bare_dir: Path, commit: str) -> dict[str, str]:
    """Reads all Python source files at `commit` without checking out to disk (ASI05 safe)."""
    proc = subprocess.run(
        ["git", "--git-dir", str(bare_dir), "archive", "--format=tar", commit],
        check=True,
        capture_output=True,
        timeout=180,
    )
    files: dict[str, str] = {}
    with tarfile.open(fileobj=io.BytesIO(proc.stdout), mode="r:") as tf:
        for member in tf.getmembers():
            if not member.isfile() or member.size == 0 or member.size > MAX_FILE_BYTES:
                continue
            rel = member.name.lstrip("./")
            if not rel.endswith((".py", ".pyi")):
                continue
            parts = Path(rel).parts
            if any(p in _SKIP_DIR_PARTS for p in parts[:-1]):
                continue
            fh = tf.extractfile(member)
            if fh is None:
                continue
            try:
                files[rel] = fh.read().decode("utf-8", errors="replace")
            except Exception:
                continue
            if len(files) >= MAX_FILES_PER_REPO:
                break
    return files


def _read_single_file_at_commit(bare_dir: Path, commit: str, rel_path: str) -> str | None:
    proc = subprocess.run(
        ["git", "--git-dir", str(bare_dir), "show", f"{commit}:{rel_path}"],
        capture_output=True,
        timeout=30,
    )
    if proc.returncode != 0:
        return None
    return proc.stdout.decode("utf-8", errors="replace")


def _extract_symbols_and_edges_for_file(
    rel_path: str, content: str
) -> tuple[list[dict[str, Any]], list[RankableEdge]]:
    plugin = PluginRegistry.get_language_plugin("python")
    if plugin is None or not plugin.can_handle(rel_path):
        return [], []
    try:
        symbols, edges = plugin.extract_ast(content, rel_path)
    except Exception:
        return [], []
    out_syms: list[dict[str, Any]] = []
    for sym in symbols:
        kind = str(getattr(sym, "symbol_kind", "") or "")
        if kind not in ("function", "method", "class", "async_function"):
            continue
        short_name = str(getattr(sym, "name", "") or "")
        qname = str(getattr(sym, "qualified_name", "") or short_name)
        out_syms.append(
            {
                "symbol_id": f"{rel_path}::{qname}",
                "short_name": short_name,
                "qualified_name": qname,
                "kind": kind,
                "start_line": int(sym.start_line),
                "end_line": int(sym.end_line),
                "file_path": rel_path,
                "signature": str(
                    getattr(sym, "signature_skeleton", "") or getattr(sym, "signature", "") or ""
                ),
                "docstring": str(getattr(sym, "docstring", "") or ""),
            }
        )
    out_edges: list[RankableEdge] = []
    for ed in edges:
        src_q = str(getattr(ed, "source_qualified_name", "") or "")
        tgt_q = str(getattr(ed, "target_qualified_name", "") or "")
        ekind = str(getattr(ed, "edge_kind", "") or "CALLS")
        if src_q and tgt_q:
            out_edges.append(
                RankableEdge(
                    source_id=f"{rel_path}::{src_q}",
                    target_id=tgt_q,
                    edge_kind=ekind,
                )
            )
    return out_syms, out_edges


def _gold_functions_by_ast_intersection(
    bare_dir: Path,
    commit: str,
    diff_lines_by_file: dict[str, set[int]],
    file_symbols_cache: dict[str, list[dict[str, Any]]],
    repo_files: dict[str, str],
) -> tuple[list[str], list[str]]:
    """Computes gold files + gold function/method IDs via AST line-span intersection."""
    gold_files = sorted(f for f in diff_lines_by_file if f.endswith((".py", ".pyi")))
    gold_funcs: set[str] = set()
    for fpath in gold_files:
        mod_lines = diff_lines_by_file.get(fpath) or set()
        if not mod_lines:
            continue
        syms = file_symbols_cache.get(fpath)
        if syms is None:
            content = repo_files.get(fpath) or _read_single_file_at_commit(bare_dir, commit, fpath)
            if content is None:
                continue
            syms, _ = _extract_symbols_and_edges_for_file(fpath, content)
            file_symbols_cache[fpath] = syms

        # Prefer innermost function/method spanning each modified line; fall back to class.
        func_syms = [s for s in syms if s["kind"] in ("function", "method", "async_function")]
        for ln in mod_lines:
            covering = [s for s in func_syms if s["start_line"] <= ln <= s["end_line"]]
            if covering:
                innermost = min(covering, key=lambda s: s["end_line"] - s["start_line"])
                gold_funcs.add(innermost["symbol_id"])
    return gold_files, sorted(gold_funcs)


def _rank_files_and_functions(
    *,
    zoekt: LocalTrigramZoektIndex,
    principal: PrincipalContext,
    repo: str,
    query_terms: dict[str, list[str]],
    symbols_by_name: dict[str, list[dict[str, Any]]],
    all_files: list[str],
    symbols_by_file: dict[str, list[dict[str, Any]]],
    ast_edges: list[RankableEdge],
) -> tuple[list[str], list[str]]:
    file_scores: dict[str, float] = defaultdict(float)
    exact_def_idf: dict[str, float] = defaultdict(float)
    term_idf_map: dict[str, float] = {}

    n_files = max(len(all_files), 1)
    # Track ALL matched line numbers per file (no :16 truncation).
    matched_lines: dict[str, list[tuple[int, float]]] = defaultdict(list)

    # 1. Explicit file path mentions in problem_statement
    for qpath in query_terms["paths"]:
        qnorm = qpath.lower()
        qbase = Path(qnorm).name
        for fpath in all_files:
            fl = fpath.lower()
            if fl.endswith(qnorm):
                file_scores[fpath] += 18.0
            elif Path(fl).name == qbase and qbase != "__init__.py":
                file_scores[fpath] += 7.0

    # 1b. Domain-general dotted module/symbol path resolution
    dotted_hits = resolve_dotted_module_paths(query_terms["symbols"], all_files)
    for fpath, w_dot in dotted_hits.items():
        pen = 0.25 if _is_test_path(fpath) else 1.0
        file_scores[fpath] += w_dot * pen

    # 2. Zoekt trigram search for extracted code identifiers & symbols
    for sym_idx, term in enumerate(query_terms["symbols"]):
        search_term = term
        w_base = 3.5 if sym_idx < 10 else 2.2
        if len(search_term) < 3:
            continue
        resp = zoekt.search(
            re.escape(search_term),
            principal=principal,
            domain_id=DOMAIN_ID,
            repo_names=[repo],
            limit=120,
        )
        df = len(resp.file_matches)
        if df == 0:
            continue
        idf = math.log((n_files + 1.0) / (df + 1.0)) + 1.0
        term_idf_map[term.split(".")[-1].lower()] = max(
            term_idf_map.get(term.split(".")[-1].lower(), 0.0), idf
        )
        for fm in resp.file_matches:
            fpath = fm.file_path
            pen = 0.25 if _is_test_path(fpath) else 1.0
            hit_boost = min(len(fm.line_matches), 8) * 0.25 + 1.0
            sc = w_base * idf * hit_boost * pen
            file_scores[fpath] += sc
            for lm in fm.line_matches:
                matched_lines[fpath].append((lm.line_number, w_base * idf * pen))

        # Exact AST symbol definition evidence (fed to file-rank-anchored symbol_ranker)
        short = term.split(".")[-1]
        def_hits = symbols_by_name.get(short, [])
        if def_hits:
            def_idf = math.log((n_files + 1.0) / (len(def_hits) + 1.0)) + 1.0
            for sym in def_hits[:40]:
                pen = 0.25 if _is_test_path(sym["file_path"]) else 1.0
                file_scores[sym["file_path"]] += 2.8 * def_idf * pen
                if sym["kind"] in ("function", "method", "async_function", "class"):
                    exact_def_idf[sym["symbol_id"]] = max(
                        exact_def_idf.get(sym["symbol_id"], 0.0), def_idf * pen
                    )

    # 3. Rare prose tokens via Zoekt (lower weight)
    for term in query_terms["rare_tokens"]:
        resp = zoekt.search(
            re.escape(term),
            principal=principal,
            domain_id=DOMAIN_ID,
            repo_names=[repo],
            limit=80,
        )
        df = len(resp.file_matches)
        if df == 0 or df > max(120, int(n_files * 0.25)):
            continue
        idf = math.log((n_files + 1.0) / (df + 1.0)) + 1.0
        term_idf_map[term.lower()] = max(term_idf_map.get(term.lower(), 0.0), idf)
        for fm in resp.file_matches:
            pen = 0.25 if _is_test_path(fm.file_path) else 1.0
            file_scores[fm.file_path] += 0.8 * idf * pen
            for lm in fm.line_matches:
                matched_lines[fm.file_path].append((lm.line_number, 0.8 * idf * pen))

    # 4. Path-segment token overlap bonus
    sym_lows = {s.split(".")[-1].lower() for s in query_terms["symbols"] if len(s) >= 4}
    for fpath in all_files:
        fl = fpath.lower()
        for tok in sym_lows:
            if tok in fl:
                file_scores[fpath] += 1.2 * (0.25 if _is_test_path(fpath) else 1.0)

    ranked_file_pairs = sorted(file_scores.items(), key=lambda x: (-x[1], x[0]))
    ranked_files = [f for f, _s in ranked_file_pairs]

    # 5. Domain-general intra-file & 1-hop AST symbol ranking anchored to top-25 files
    top_file_set = {f for f, _ in ranked_file_pairs[:25]}
    rankable_by_file: dict[str, list[RankableSymbol]] = {}
    for fpath in top_file_set:
        rankable_by_file[fpath] = [
            RankableSymbol(
                symbol_id=s["symbol_id"],
                short_name=s["short_name"],
                qualified_name=s["qualified_name"],
                kind=s["kind"],
                file_path=s["file_path"],
                start_line=s["start_line"],
                end_line=s["end_line"],
                signature=s.get("signature", ""),
                docstring=s.get("docstring", ""),
            )
            for s in symbols_by_file.get(fpath, ())
        ]
    # Keep edges whose source or target touches top-ranked files for fast 1-hop propagation.
    top_edges = [e for e in ast_edges if e.source_id.split("::", 1)[0] in top_file_set]
    all_qterms = [*query_terms["symbols"], *query_terms["rare_tokens"]]
    ranked_sym_scores = rank_symbols(
        ranked_files=ranked_file_pairs,
        symbols_by_file=rankable_by_file,
        edges=top_edges,
        matched_lines_by_file=matched_lines,
        query_terms=all_qterms,
        exact_def_idf=exact_def_idf,
        term_idf=term_idf_map,
        top_k_files=25,
        include_classes=False,
        max_results=50,
    )
    ranked_funcs = [rs.symbol_id for rs in ranked_sym_scores]
    return ranked_files, ranked_funcs


def _is_test_path(path: str) -> bool:
    parts = [p.lower() for p in Path(path).parts]
    return any(p in ("test", "tests", "testing") for p in parts[:-1]) or parts[-1].startswith(
        "test_"
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--total", type=int, default=100)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-tag", type=str, default="")
    args = ap.parse_args()

    t0 = time.monotonic()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    parquet_path = CACHE_DIR / "data/test-00000-of-00001.parquet"
    table = pq.read_table(parquet_path)
    all_rows = table.to_pylist()

    # Stratify by (repo, single_vs_multi_file)
    def _stratum(row: dict[str, Any]) -> str:
        diff_files = parse_unified_diff_modified_lines(row.get("patch") or "")
        py_files = [f for f in diff_files if f.endswith((".py", ".pyi"))]
        kind = "multi" if len(py_files) > 1 else "single"
        return f"{row['repo']}|{kind}"

    selected = stratified_sample(all_rows, _stratum, total=args.total, seed=args.seed)
    # Process grouped by repo to reuse bare clones and keep memory bounded.
    selected.sort(key=lambda r: (r["repo"], r["instance_id"]))

    principal = PrincipalContext(
        user_id="c4_swebench_loc",
        role=RoleType.DOMAIN_RESEARCHER,
        allowed_scopes=SCOPES,
        tenant_id=TENANT_ID,
    )

    records: list[dict[str, Any]] = []
    per_repo_stats: dict[str, dict[str, Any]] = defaultdict(
        lambda: {"n": 0, "file_r5": [], "file_r10": [], "func_n": 0, "func_r5": [], "func_r10": []}
    )
    f_r5_all, f_r10_all, fn_r5_all, fn_r10_all = [], [], [], []
    f_hit5_k = f_hit10_k = fn_hit5_k = fn_hit10_k = fn_denom = 0
    f_all5_k = f_all10_k = 0
    f_mrr_all, fn_mrr_all = [], []

    for idx, row in enumerate(selected, start=1):
        iid = row["instance_id"]
        repo = row["repo"]
        commit = row["base_commit"]
        patch = row.get("patch") or ""
        problem = row.get("problem_statement") or ""
        it0 = time.monotonic()

        try:
            bare_dir = _ensure_bare_clone(repo, commit)
            repo_files = _load_repo_py_files_at_commit(bare_dir, commit)
        except Exception as exc:
            print(f"[SWE] [{idx}/{len(selected)}] ERROR {iid}: {exc}")
            records.append(
                {
                    "instance_id": iid,
                    "repo": repo,
                    "base_commit": commit,
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )
            continue

        # Index with LocalTrigramZoektIndex + AST plugins
        zoekt = LocalTrigramZoektIndex()
        zoekt.register_repository(
            tenant_id=TENANT_ID,
            domain_id=DOMAIN_ID,
            repo_name=repo,
            allowed_scopes=SCOPES,
        )
        symbols_by_file: dict[str, list[dict[str, Any]]] = {}
        symbols_by_name: dict[str, list[dict[str, Any]]] = defaultdict(list)
        all_ast_edges: list[RankableEdge] = []

        for rel_path, content in repo_files.items():
            zoekt.index_file(
                tenant_id=TENANT_ID,
                domain_id=DOMAIN_ID,
                repo_name=repo,
                file_path=rel_path,
                content=content,
                allowed_scopes=SCOPES,
                language="python",
            )
            syms, edges = _extract_symbols_and_edges_for_file(rel_path, content)
            symbols_by_file[rel_path] = syms
            all_ast_edges.extend(edges)
            for s in syms:
                if s["short_name"]:
                    symbols_by_name[s["short_name"]].append(s)

        diff_lines = parse_unified_diff_modified_lines(patch)
        gold_files, gold_funcs = _gold_functions_by_ast_intersection(
            bare_dir, commit, diff_lines, symbols_by_file, repo_files
        )

        q_terms = _extract_query_terms(problem)
        ranked_files, ranked_funcs = _rank_files_and_functions(
            zoekt=zoekt,
            principal=principal,
            repo=repo,
            query_terms=q_terms,
            symbols_by_name=symbols_by_name,
            all_files=sorted(repo_files.keys()),
            symbols_by_file=symbols_by_file,
            ast_edges=all_ast_edges,
        )

        fr5 = recall_at_k(ranked_files, gold_files, 5)
        fr10 = recall_at_k(ranked_files, gold_files, 10)
        fa5 = all_gold_hit_at_k(ranked_files, gold_files, 5)
        fa10 = all_gold_hit_at_k(ranked_files, gold_files, 10)
        fnr5 = recall_at_k(ranked_funcs, gold_funcs, 5) if gold_funcs else None
        fnr10 = recall_at_k(ranked_funcs, gold_funcs, 10) if gold_funcs else None

        f_r5_all.append(fr5)
        f_r10_all.append(fr10)
        if fr5 is not None and fr5 > 0:
            f_hit5_k += 1
        if fr10 is not None and fr10 > 0:
            f_hit10_k += 1
        if fa5:
            f_all5_k += 1
        if fa10:
            f_all10_k += 1
        f_mrr_all.append(
            next((1.0 / r for r, f in enumerate(ranked_files, 1) if f in set(gold_files)), 0.0)
        )

        if gold_funcs:
            fn_denom += 1
            fn_r5_all.append(fnr5)
            fn_r10_all.append(fnr10)
            if fnr5 is not None and fnr5 > 0:
                fn_hit5_k += 1
            if fnr10 is not None and fnr10 > 0:
                fn_hit10_k += 1
            fn_mrr_all.append(
                next((1.0 / r for r, f in enumerate(ranked_funcs, 1) if f in set(gold_funcs)), 0.0)
            )

        pr = per_repo_stats[repo]
        pr["n"] += 1
        pr["file_r5"].append(fr5)
        pr["file_r10"].append(fr10)
        if gold_funcs:
            pr["func_n"] += 1
            pr["func_r5"].append(fnr5)
            pr["func_r10"].append(fnr10)

        elapsed_i = round(time.monotonic() - it0, 2)
        print(
            f"[SWE] [{idx}/{len(selected)}] {iid} files={len(repo_files)} "
            f"gold_f={len(gold_files)} gold_fn={len(gold_funcs)} "
            f"F@5={fr5:.2f} F@10={fr10:.2f} "
            f"FN@5={(f'{fnr5:.2f}' if fnr5 is not None else 'n/a')} "
            f"FN@10={(f'{fnr10:.2f}' if fnr10 is not None else 'n/a')} ({elapsed_i}s)"
        )
        records.append(
            {
                "instance_id": iid,
                "repo": repo,
                "base_commit": commit,
                "indexed_py_files": len(repo_files),
                "gold_files": gold_files,
                "gold_functions": gold_funcs,
                "top10_files": ranked_files[:10],
                "top10_functions": ranked_funcs[:10],
                "file_recall_at_5": fr5,
                "file_recall_at_10": fr10,
                "file_all_at_5": fa5,
                "file_all_at_10": fa10,
                "func_recall_at_5": fnr5,
                "func_recall_at_10": fnr10,
                "query_terms": q_terms,
                "elapsed_s": elapsed_i,
            }
        )

    suffix = f"_{args.out_tag.strip()}" if args.out_tag.strip() else ""
    out_jsonl = OUT_DIR / f"swebench_loc_{len(selected)}{suffix}.jsonl"
    with out_jsonl.open("w", encoding="utf-8") as fh:
        for r in records:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    n_ok = len(f_r5_all)
    repo_summary = {
        r: {
            "n": st["n"],
            "file_r5": mean_or_none(st["file_r5"]),
            "file_r10": mean_or_none(st["file_r10"]),
            "func_n": st["func_n"],
            "func_r5": mean_or_none(st["func_r5"]),
            "func_r10": mean_or_none(st["func_r10"]),
        }
        for r, st in sorted(per_repo_stats.items())
    }
    summary = {
        "benchmark": "swebench_verified_localization",
        "split": f"stratified_{args.total}_seed{args.seed}",
        "api_spend_usd": 0.0,
        "engine": "LocalTrigramZoektIndex + PluginRegistry(python tree-sitter AST)",
        "total_selected": len(selected),
        "total_succeeded": n_ok,
        "total_errors": len(selected) - n_ok,
        "file_level": {
            "mean_recall_at_5": mean_or_none(f_r5_all),
            "mean_recall_at_10": mean_or_none(f_r10_all),
            "any_hit_at_5": wilson_summary(f_hit5_k, n_ok),
            "any_hit_at_10": wilson_summary(f_hit10_k, n_ok),
            "all_gold_at_5": wilson_summary(f_all5_k, n_ok),
            "all_gold_at_10": wilson_summary(f_all10_k, n_ok),
            "mrr": mean_or_none(f_mrr_all),
        },
        "function_level_ast_intersection": {
            "issues_with_ast_gold_funcs": fn_denom,
            "mean_recall_at_5": mean_or_none(fn_r5_all),
            "mean_recall_at_10": mean_or_none(fn_r10_all),
            "any_hit_at_5": wilson_summary(fn_hit5_k, fn_denom),
            "any_hit_at_10": wilson_summary(fn_hit10_k, fn_denom),
            "mrr": mean_or_none(fn_mrr_all),
        },
        "by_repo": repo_summary,
        "elapsed_s": round(time.monotonic() - t0, 2),
        "sha256": {
            "dataset_parquet": sha256_file(parquet_path),
            "results_jsonl": sha256_file(out_jsonl),
        },
    }
    metrics_path = OUT_DIR / f"swebench_loc_{len(selected)}{suffix}_metrics.json"
    write_json_atomic(metrics_path, summary)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
