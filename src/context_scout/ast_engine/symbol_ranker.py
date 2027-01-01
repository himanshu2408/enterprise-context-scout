"""Domain-general intra-file symbol and 1-hop AST graph ranker.

Combines enclosing file-rank anchoring, full matched-line density with class-body
fallback attribution, IDF-weighted exact definition matches (scaled by file anchor
to prevent unranked-file scoring inversion), signature/docstring identifier overlap,
and damped 1-hop CALLS/USES_TYPE/INHERITS propagation over AST edges.
"""

from __future__ import annotations

import math
import re
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Final

_CAMEL_SPLIT_1 = re.compile(r"([a-z0-9])([A-Z])")
_CAMEL_SPLIT_2 = re.compile(r"([A-Z]+)([A-Z][a-z])")
_TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")

_FUNC_KINDS: Final[frozenset[str]] = frozenset({"function", "method", "async_function"})
_CLASS_KINDS: Final[frozenset[str]] = frozenset({"class"})
_EDGE_KIND_WEIGHTS: Final[dict[str, float]] = {
    "CALLS": 1.0,
    "INHERITS": 0.8,
    "IMPLEMENTS": 0.75,
    "USES_TYPE": 0.5,
}
_DUNDER_CORE: Final[frozenset[str]] = frozenset(
    {
        "str",
        "iter",
        "repr",
        "eq",
        "ne",
        "lt",
        "le",
        "gt",
        "ge",
        "len",
        "call",
        "hash",
        "bool",
        "add",
        "sub",
        "mul",
        "getitem",
        "setitem",
        "delitem",
        "contains",
        "enter",
        "exit",
        "new",
        "init",
    }
)
_NOISE_PARTS: Final[frozenset[str]] = frozenset(
    {
        "self",
        "cls",
        "args",
        "kwargs",
        "none",
        "true",
        "false",
        "def",
        "class",
        "return",
        "int",
        "float",
        "list",
        "dict",
        "set",
        "tuple",
        "optional",
        "any",
    }
)


@dataclass(frozen=True)
class RankableSymbol:
    """Minimal language-agnostic symbol record accepted by the ranker."""

    symbol_id: str
    short_name: str
    qualified_name: str
    kind: str
    file_path: str
    start_line: int
    end_line: int
    signature: str = ""
    docstring: str = ""


@dataclass(frozen=True)
class RankableEdge:
    """Minimal directed AST edge record accepted by the ranker."""

    source_id: str
    target_id: str
    edge_kind: str = "CALLS"


@dataclass(frozen=True)
class RankedSymbolScore:
    """Ranked symbol output with transparent score decomposition."""

    symbol_id: str
    score: float
    file_path: str
    file_anchor: float
    line_score: float
    def_score: float
    text_score: float
    graph_score: float


def split_identifier_tokens(text: str) -> set[str]:
    """Splits text into lowercase exact identifiers and camel/snake sub-tokens."""
    if not text:
        return set()
    out: set[str] = set()
    for raw in _TOKEN_RE.findall(text):
        low = raw.lower()
        if len(low) >= 3 and low not in _NOISE_PARTS:
            out.add(low)
        expanded = _CAMEL_SPLIT_2.sub(r"\1 \2", _CAMEL_SPLIT_1.sub(r"\1 \2", raw))
        for part in expanded.replace("_", " ").split():
            p = part.lower()
            if len(p) >= 3 and p not in _NOISE_PARTS:
                out.add(p)
    return out


def resolve_dotted_module_paths(
    dotted_terms: Sequence[str],
    all_files: Sequence[str],
) -> dict[str, float]:
    """Resolves generic dotted module/symbol references to matching source file paths.

    Example: ``pkg.sub.mod.func`` checks ``pkg/sub/mod.py`` and
    ``pkg/sub/mod/__init__.py`` without any repository-specific rules.
    """
    if not dotted_terms or not all_files:
        return {}
    lower_to_orig: dict[str, str] = {f.replace("\\", "/").lower(): f for f in all_files}
    hits: dict[str, float] = {}
    for term in dotted_terms:
        if "." not in term:
            continue
        parts = [p.strip().lower() for p in term.split(".") if p.strip()]
        if len(parts) < 2:
            continue
        for prefix_len in (len(parts), len(parts) - 1):
            if prefix_len < 2:
                continue
            rel = "/".join(parts[:prefix_len])
            weight = 14.0 if prefix_len == len(parts) else 12.0
            for cand in (f"{rel}.py", f"{rel}/__init__.py", f"{rel}.pyi"):
                matched = lower_to_orig.get(cand)
                if matched is not None and weight > hits.get(matched, 0.0):
                    hits[matched] = weight
                # Also handle src/-prefixed repository layouts generically.
                src_matched = lower_to_orig.get(f"src/{cand}")
                if src_matched is not None and (weight - 0.5) > hits.get(src_matched, 0.0):
                    hits[src_matched] = weight - 0.5
    return hits


def _span_norm(weight: float, start_line: int, end_line: int) -> float:
    span = max(end_line - start_line, 0)
    return weight / (1.0 + 0.08 * math.log1p(span))


def _class_init_map(
    symbols: Sequence[RankableSymbol],
) -> dict[str, str]:
    """Maps each class symbol_id to its enclosing ``__init__`` method symbol_id if present."""
    classes = [s for s in symbols if s.kind in _CLASS_KINDS]
    inits = [s for s in symbols if s.kind in _FUNC_KINDS and s.short_name == "__init__"]
    mapping: dict[str, str] = {}
    for cls in classes:
        best: RankableSymbol | None = None
        for init_sym in inits:
            if (
                cls.start_line <= init_sym.start_line
                and init_sym.end_line <= cls.end_line
                and (
                    best is None
                    or (init_sym.end_line - init_sym.start_line) < (best.end_line - best.start_line)
                )
            ):
                best = init_sym
        if best is not None:
            mapping[cls.symbol_id] = best.symbol_id
    return mapping


def _build_adjacency(
    edges: Sequence[RankableEdge],
    candidate_ids: set[str],
    qname_to_ids: Mapping[str, list[str]],
    short_to_ids: Mapping[str, list[str]],
) -> dict[str, list[tuple[str, float]]]:
    """Builds undirected weighted 1-hop adjacency restricted to candidate symbols."""
    adj: dict[str, list[tuple[str, float]]] = defaultdict(list)

    def _resolve(raw: str) -> list[str]:
        if raw in candidate_ids:
            return [raw]
        if raw in qname_to_ids:
            return qname_to_ids[raw]
        tail = raw.split("::")[-1].split(".")[-1]
        hits = short_to_ids.get(tail)
        # Skip overly ambiguous bare names to avoid synthetic hub edges.
        if hits and len(hits) <= 4:
            return hits
        return []

    seen_pairs: set[tuple[str, str]] = set()
    for edge in edges:
        w = _EDGE_KIND_WEIGHTS.get(edge.edge_kind.upper(), 0.3)
        srcs = _resolve(edge.source_id)
        tgts = _resolve(edge.target_id)
        if not srcs or not tgts:
            continue
        for s_id in srcs:
            for t_id in tgts:
                if s_id == t_id:
                    continue
                pair = (s_id, t_id)
                if pair not in seen_pairs:
                    seen_pairs.add(pair)
                    adj[s_id].append((t_id, w))
                    adj[t_id].append((s_id, w))
    return adj


def rank_symbols(
    *,
    ranked_files: Sequence[tuple[str, float]],
    symbols_by_file: Mapping[str, Sequence[RankableSymbol]],
    edges: Sequence[RankableEdge] = (),
    matched_lines_by_file: Mapping[str, Sequence[tuple[int, float]]] | None = None,
    query_terms: Sequence[str] = (),
    exact_def_idf: Mapping[str, float] | None = None,
    term_idf: Mapping[str, float] | None = None,
    top_k_files: int = 25,
    include_classes: bool = False,
    file_anchor_weight: float = 5.5,
    graph_alpha: float = 0.20,
    max_per_file_undamped: int = 2,
    max_results: int = 50,
) -> list[RankedSymbolScore]:
    """Ranks candidate symbols anchored strictly to upstream file rank/score."""
    if not ranked_files or not symbols_by_file:
        return []

    top_files = list(ranked_files[: max(1, top_k_files)])
    max_file_score = max((max(sc, 0.0) for _, sc in top_files), default=1.0) or 1.0

    file_anchor: dict[str, float] = {}
    for rank_idx, (fpath, fscore) in enumerate(top_files):
        f_norm = max(fscore, 0.0) / max_file_score
        f_rr = 1.0 / (rank_idx + 1.0)
        file_anchor[fpath] = 0.65 * f_norm + 0.35 * f_rr

    matched_map: Mapping[str, Sequence[tuple[int, float]]] = matched_lines_by_file or {}
    def_idf_map: Mapping[str, float] = exact_def_idf or {}
    term_idf_map: Mapping[str, float] = term_idf or {}

    q_exact: set[str] = set()
    q_exact_raw_short: set[str] = set()
    q_sub: set[str] = set()
    for term in query_terms:
        stripped = term.strip()
        if not stripped:
            continue
        raw_tail = stripped.split(".")[-1]
        if 1 <= len(raw_tail) <= 2 and raw_tail.isalpha():
            q_exact_raw_short.add(raw_tail)
        low = raw_tail.lower()
        if (len(low) >= 3 and low not in _NOISE_PARTS) or low in _DUNDER_CORE:
            q_exact.add(low)
        q_sub.update(split_identifier_tokens(raw_tail))

    candidates: dict[str, RankableSymbol] = {}
    line_raw: dict[str, float] = defaultdict(float)
    line_distinct: dict[str, set[int]] = defaultdict(set)
    class_def_boost: dict[str, float] = defaultdict(float)
    qname_to_ids: dict[str, list[str]] = defaultdict(list)
    short_to_ids: dict[str, list[str]] = defaultdict(list)

    for fpath, _ in top_files:
        file_syms = symbols_by_file.get(fpath, ())
        if not file_syms:
            continue
        funcs = [s for s in file_syms if s.kind in _FUNC_KINDS]
        classes = [s for s in file_syms if s.kind in _CLASS_KINDS]
        init_map = _class_init_map(file_syms)
        methods_by_cls: dict[str, list[RankableSymbol]] = {}
        for cls in classes:
            methods_by_cls[cls.symbol_id] = [
                f for f in funcs if cls.start_line <= f.start_line and f.end_line <= cls.end_line
            ]

        for sym in file_syms:
            if sym.kind in _FUNC_KINDS or (include_classes and sym.kind in _CLASS_KINDS):
                candidates[sym.symbol_id] = sym
                qname_to_ids[sym.qualified_name].append(sym.symbol_id)
                qname_to_ids[f"{fpath}::{sym.qualified_name}"].append(sym.symbol_id)
                short_to_ids[sym.short_name].append(sym.symbol_id)

        # Propagate exact class definition IDF onto methods enclosed in that class.
        anc_f = file_anchor[fpath]
        for cls in classes:
            c_idf = def_idf_map.get(cls.symbol_id, 0.0)
            if c_idf <= 0.0:
                c_idf = def_idf_map.get(f"{fpath}::{cls.qualified_name}", 0.0)
            if c_idf > 0.0:
                prop = 0.55 * (4.5 * c_idf * (0.35 + 0.65 * anc_f))
                for m_sym in methods_by_cls.get(cls.symbol_id, ()):
                    if prop > class_def_boost[m_sym.symbol_id]:
                        class_def_boost[m_sym.symbol_id] = prop

        # Map every matched line (no :16 truncation) to innermost function, else enclosing class.
        for ln, w in matched_map.get(fpath, ()):
            if w <= 0.0:
                continue
            covering_funcs = [s for s in funcs if s.start_line <= ln <= s.end_line]
            if covering_funcs:
                inner = min(covering_funcs, key=lambda s: s.end_line - s.start_line)
                line_raw[inner.symbol_id] += w
                line_distinct[inner.symbol_id].add(ln)
                continue
            covering_cls = [s for s in classes if s.start_line <= ln <= s.end_line]
            if covering_cls:
                inner_cls = min(covering_cls, key=lambda s: s.end_line - s.start_line)
                cls_methods = methods_by_cls.get(inner_cls.symbol_id, ())
                is_header_or_doc = ln == inner_cls.start_line or ln <= inner_cls.start_line + 8
                if is_header_or_doc and cls_methods:
                    # Distribute class header/docstring relevance across all enclosed methods
                    # instead of hijacking __init__.
                    share = 0.35 * w / math.sqrt(len(cls_methods))
                    for m_sym in cls_methods:
                        if m_sym.symbol_id in candidates:
                            line_raw[m_sym.symbol_id] += share
                            line_distinct[m_sym.symbol_id].add(ln)
                else:
                    init_sid = init_map.get(inner_cls.symbol_id)
                    if init_sid is not None and init_sid in candidates:
                        line_raw[init_sid] += 0.40 * w
                        line_distinct[init_sid].add(ln)
                    if cls_methods:
                        sib_share = 0.15 * w / math.sqrt(len(cls_methods))
                        for m_sym in cls_methods:
                            if m_sym.symbol_id != init_sid and m_sym.symbol_id in candidates:
                                line_raw[m_sym.symbol_id] += sib_share
                if include_classes and inner_cls.symbol_id in candidates:
                    line_raw[inner_cls.symbol_id] += 0.55 * w
                    line_distinct[inner_cls.symbol_id].add(ln)

    if not candidates:
        return []

    line_scores: dict[str, float] = {}
    def_scores: dict[str, float] = {}
    text_scores: dict[str, float] = {}
    base_scores: dict[str, float] = {}

    for sid, sym in candidates.items():
        anc = file_anchor[sym.file_path]

        raw_ln = line_raw.get(sid, 0.0)
        if raw_ln > 0.0:
            n_dist = len(line_distinct.get(sid, ()))
            # True BM25-style asymptotic saturation (bounded <= 7.5 + 2.4 = 9.9) prevents
            # a verbose method with 50+ repeated generic hits from swamping file-rank/def.
            sat_ln = 7.5 * (raw_ln / (raw_ln + 12.0))
            ln_sc = _span_norm(sat_ln, sym.start_line, sym.end_line) + 0.40 * min(n_dist, 6)
        else:
            ln_sc = 0.0
        line_scores[sid] = ln_sc

        # Scale exact definition IDF by file anchor to eliminate unranked-file inversion.
        def_idf = def_idf_map.get(sid, 0.0)
        own_d = (4.5 * def_idf * (0.35 + 0.65 * anc)) if def_idf > 0.0 else 0.0
        d_sc = own_d + class_def_boost.get(sid, 0.0)
        def_scores[sid] = d_sc

        # Signature, symbol-name, and docstring identifier overlap (no `in func_scores` gate).
        name_low = sym.short_name.lower()
        name_sub = split_identifier_tokens(sym.qualified_name)
        sig_sub = split_identifier_tokens(sym.signature)
        doc_sub = split_identifier_tokens(sym.docstring[:800])

        t_sc = 0.0
        if name_low in q_exact:
            t_sc += 2.6 * term_idf_map.get(name_low, 1.0)
        elif sym.short_name.startswith("__") and sym.short_name.endswith("__"):
            dunder_core = sym.short_name.strip("_").lower()
            if dunder_core in _DUNDER_CORE and (
                sym.short_name.lower() in q_exact or dunder_core in q_exact
            ):
                t_sc += 2.4 * term_idf_map.get(sym.short_name.lower(), 1.0)
        # Case-sensitive exact short-identifier bonus (e.g. DateFormat.Y vs DateFormat.y).
        if 1 <= len(sym.short_name) <= 2 and sym.short_name in q_exact_raw_short:
            t_sc += 3.0
        for tok in q_sub:
            w_tok = term_idf_map.get(tok, 1.0)
            if tok in name_sub:
                t_sc += 0.75 * w_tok
            elif tok in sig_sub:
                t_sc += 0.45 * w_tok
            elif tok in doc_sub:
                t_sc += 0.18 * w_tok
        t_sc = min(t_sc, 8.0)
        # Slightly scale lexical/docstring overlap by file anchor so top files lead ties.
        t_sc *= 0.45 + 0.55 * anc
        text_scores[sid] = t_sc

        base_scores[sid] = (file_anchor_weight * (anc**1.2)) + ln_sc + d_sc + t_sc

    # 1-hop AST graph propagation (CALLS / USES_TYPE / INHERITS), strictly hub-bounded.
    graph_scores: dict[str, float] = defaultdict(float)
    if edges and graph_alpha > 0.0:
        adj = _build_adjacency(edges, set(candidates.keys()), qname_to_ids, short_to_ids)
        seed_ranked = sorted(
            (sid for sid, sc in base_scores.items() if sc > 0.0),
            key=lambda s: (-base_scores[s], s),
        )[:16]
        max_seed = base_scores[seed_ranked[0]] if seed_ranked else 0.0
        # Cap graph boost so zero-hit framework hubs cannot hijack top-5 rankings.
        cap = min(3.5, max(1.0, 0.22 * max_seed))
        for seed_id in seed_ranked:
            nbrs = adj.get(seed_id)
            if not nbrs:
                continue
            deg_damp = 1.0 + 0.55 * math.log1p(len(nbrs))
            seed_sc = math.log1p(base_scores[seed_id])
            for nbr_id, ew in nbrs:
                if nbr_id in candidates:
                    graph_scores[nbr_id] = min(
                        cap,
                        graph_scores[nbr_id] + (graph_alpha * ew * seed_sc / deg_damp),
                    )

    results: list[RankedSymbolScore] = []
    for sid, sym in candidates.items():
        anc = file_anchor[sym.file_path]
        g_sc = graph_scores.get(sid, 0.0)
        total = base_scores[sid] + g_sc
        # Slightly prefer concrete methods/functions over container classes on exact ties.
        if sym.kind in _CLASS_KINDS:
            total *= 0.90
        results.append(
            RankedSymbolScore(
                symbol_id=sid,
                score=round(total, 6),
                file_path=sym.file_path,
                file_anchor=round(anc, 6),
                line_score=round(line_scores[sid], 6),
                def_score=round(def_scores[sid], 6),
                text_score=round(text_scores[sid], 6),
                graph_score=round(g_sc, 6),
            )
        )

    results.sort(key=lambda r: (-r.score, r.symbol_id))
    # Stronger per-file diversity damping after top-2 symbols per file so top-6 files
    # each place their best method(s) inside top-10.
    per_file_seen: dict[str, int] = defaultdict(int)
    diversified: list[RankedSymbolScore] = []
    for r in results:
        idx_in_f = per_file_seen[r.file_path]
        per_file_seen[r.file_path] = idx_in_f + 1
        excess = max(0, idx_in_f - max_per_file_undamped + 1)
        damp = 1.0 / (1.0 + 0.85 * (excess**1.35)) if excess > 0 else 1.0
        diversified.append(
            RankedSymbolScore(
                symbol_id=r.symbol_id,
                score=round(r.score * damp, 6),
                file_path=r.file_path,
                file_anchor=r.file_anchor,
                line_score=r.line_score,
                def_score=r.def_score,
                text_score=r.text_score,
                graph_score=r.graph_score,
            )
        )
    diversified.sort(key=lambda r: (-r.score, r.symbol_id))
    return diversified[: max(1, max_results)]


_DOTTED_TERM_RE: Final[re.Pattern[str]] = re.compile(
    r"[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)+"
)


def rank_symbols_with_full_signals(
    *,
    ranked_files: Sequence[tuple[str, float]] | None = None,
    file_scores: Mapping[str, float] | None = None,
    symbols_by_file: Mapping[str, Sequence[RankableSymbol]],
    edges: Sequence[RankableEdge] = (),
    query: str = "",
    query_terms: Sequence[str] = (),
    file_texts: Mapping[str, str] | None = None,
    file_contents: Mapping[str, str] | None = None,
    matched_lines_by_file: Mapping[str, Sequence[tuple[int, float]]] | None = None,
    exact_def_idf: Mapping[str, float] | None = None,
    term_idf: Mapping[str, float] | None = None,
    top_k_files: int = 25,
    include_classes: bool = False,
    file_anchor_weight: float = 5.5,
    graph_alpha: float = 0.20,
    max_per_file_undamped: int = 2,
    max_results: int = 50,
) -> list[RankedSymbolScore]:
    """Ranks symbols with dotted module resolution, line hits, exact_def_idf, and term_idf."""
    if not symbols_by_file:
        return []

    eff_terms: list[str] = []
    seen_terms: set[str] = set()
    for raw in (*query_terms, *([query] if query else ())):
        cleaned = str(raw).strip()
        if cleaned and cleaned not in seen_terms:
            seen_terms.add(cleaned)
            eff_terms.append(cleaned)
        for tok in _TOKEN_RE.findall(cleaned):
            if len(tok) >= 2 and tok not in seen_terms:
                seen_terms.add(tok)
                eff_terms.append(tok)

    dotted_terms: list[str] = []
    for item in eff_terms:
        dotted_terms.extend(_DOTTED_TERM_RE.findall(item))

    eff_file_scores: dict[str, float] = {}
    if ranked_files:
        for fp, sc in ranked_files:
            eff_file_scores[fp] = float(sc)
    if file_scores:
        for fp, sc in file_scores.items():
            eff_file_scores[fp] = float(sc)
    for fp in symbols_by_file:
        eff_file_scores.setdefault(fp, 0.5)

    dotted_hits = resolve_dotted_module_paths(dotted_terms, list(eff_file_scores.keys()))
    for fp, boost in dotted_hits.items():
        eff_file_scores[fp] = eff_file_scores.get(fp, 0.0) + boost

    ordered_files = sorted(eff_file_scores.items(), key=lambda kv: (-kv[1], kv[0]))

    q_tokens: set[str] = set()
    q_names_low: set[str] = set()
    q_full_low: set[str] = set()
    for term in eff_terms:
        q_full_low.add(term.lower())
        tail = term.split("::")[-1].split(".")[-1].lower()
        if len(tail) >= 2 and tail not in _NOISE_PARTS:
            q_names_low.add(tail)
            q_tokens.add(tail)
        q_tokens.update(split_identifier_tokens(term))

    eff_matched_lines: dict[str, list[tuple[int, float]]] = {
        fp: [(int(ln), float(w)) for ln, w in hits]
        for fp, hits in (matched_lines_by_file or {}).items()
    }
    if q_tokens:
        contents_map: dict[str, str] = {}
        if file_contents:
            contents_map.update(file_contents)
        if file_texts:
            contents_map.update(file_texts)
        for fp in eff_file_scores:
            raw_src = contents_map.get(fp)
            if raw_src:
                for line_no, line_txt in enumerate(raw_src.splitlines()[:5000], start=1):
                    line_toks = split_identifier_tokens(line_txt)
                    overlap = len(line_toks & q_tokens)
                    if overlap > 0:
                        eff_matched_lines.setdefault(fp, []).append((line_no, 1.5 * overlap))
            elif fp not in eff_matched_lines:
                for sym in symbols_by_file.get(fp, ()):
                    sym_toks = split_identifier_tokens(
                        f"{sym.qualified_name} {sym.signature} {sym.docstring[:400]}"
                    )
                    overlap = len(sym_toks & q_tokens)
                    if overlap > 0:
                        eff_matched_lines.setdefault(fp, []).append((sym.start_line, 1.5 * overlap))

    all_syms = [sym for syms in symbols_by_file.values() for sym in syms]
    n_syms = max(len(all_syms), 1)
    eff_def_idf: dict[str, float] = dict(exact_def_idf or {})
    if exact_def_idf is None and all_syms:
        name_df: dict[str, int] = defaultdict(int)
        for sym in all_syms:
            name_df[sym.short_name.lower()] += 1
        for sym in all_syms:
            sname_low = sym.short_name.lower()
            qname_low = sym.qualified_name.lower()
            if sname_low in q_names_low or qname_low in q_full_low:
                idf_val = math.log((n_syms + 1.0) / (name_df[sname_low] + 0.5)) + 1.0
                eff_def_idf[sym.symbol_id] = idf_val
                if sym.kind in _CLASS_KINDS:
                    eff_def_idf[f"{sym.file_path}::{sym.qualified_name}"] = idf_val

    eff_term_idf: dict[str, float] = dict(term_idf or {})
    if term_idf is None and all_syms and q_tokens:
        sym_tok_sets = [
            split_identifier_tokens(f"{s.qualified_name} {s.signature} {s.docstring[:400]}")
            | {s.short_name.lower()}
            for s in all_syms
        ]
        for tok in q_tokens:
            df = sum(1 for st in sym_tok_sets if tok in st)
            eff_term_idf[tok] = max(0.5, math.log((n_syms + 1.0) / (df + 0.5)) + 0.5)

    return rank_symbols(
        ranked_files=ordered_files,
        symbols_by_file=symbols_by_file,
        edges=edges,
        matched_lines_by_file=eff_matched_lines,
        query_terms=eff_terms,
        exact_def_idf=eff_def_idf,
        term_idf=eff_term_idf,
        top_k_files=top_k_files,
        include_classes=include_classes,
        file_anchor_weight=file_anchor_weight,
        graph_alpha=graph_alpha,
        max_per_file_undamped=max_per_file_undamped,
        max_results=max_results,
    )
