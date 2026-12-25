"""Pure-Python evaluation metrics, Wilson CIs, stratification, and canary guards."""

from __future__ import annotations

import hashlib
import json
import math
import random
import re
from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any, TypeVar

T = TypeVar("T")

_DIFF_HEADER_RE = re.compile(r"^diff --git a/(.+?) b/(.+?)$")
_HUNK_HEADER_RE = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """Computes the exact two-sided Wilson score confidence interval for k/n."""
    if n <= 0:
        return (0.0, 0.0)
    if k < 0 or k > n:
        raise ValueError(f"Invalid counts for Wilson CI: k={k}, n={n}")
    p = k / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * n)) / n)) / denom
    lo = 0.0 if k == 0 else max(0.0, center - half)
    hi = 1.0 if k == n else min(1.0, center + half)
    return (lo, hi)


def wilson_summary(k: int, n: int) -> dict[str, Any]:
    """Returns raw counts, proportion, and 95% Wilson CI dict."""
    lo, hi = wilson_ci(k, n)
    return {
        "k": int(k),
        "n": int(n),
        "rate": round((k / n) if n > 0 else 0.0, 6),
        "ci95_low": round(lo, 6),
        "ci95_high": round(hi, 6),
    }


def _dedup_preserve_order(items: Sequence[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for raw in items:
        s = str(raw)
        if s not in seen:
            seen.add(s)
            out.append(s)
    return out


def recall_at_k(ranked_ids: Sequence[str], gold_ids: Iterable[str], k: int) -> float | None:
    """Fraction of unique gold_ids found in top-k deduplicated ranked_ids."""
    gold = {str(g) for g in gold_ids}
    if not gold:
        return None
    if k <= 0:
        return 0.0
    top = set(_dedup_preserve_order(ranked_ids)[:k])
    return len(gold & top) / len(gold)


def all_gold_hit_at_k(ranked_ids: Sequence[str], gold_ids: Iterable[str], k: int) -> bool | None:
    """True iff every unique gold_id appears within top-k deduplicated ranked_ids."""
    gold = {str(g) for g in gold_ids}
    if not gold:
        return None
    if k <= 0:
        return False
    top = set(_dedup_preserve_order(ranked_ids)[:k])
    return gold.issubset(top)


def mrr(ranked_ids: Sequence[str], gold_ids: Iterable[str]) -> float | None:
    """Reciprocal rank of the first relevant document in deduplicated ranked_ids."""
    gold = {str(g) for g in gold_ids}
    if not gold:
        return None
    for idx, did in enumerate(_dedup_preserve_order(ranked_ids), start=1):
        if did in gold:
            return 1.0 / idx
    return 0.0


def ndcg_at_k(
    ranked_ids: Sequence[str],
    gold_ids: Iterable[str] | Mapping[str, float],
    k: int = 10,
) -> float | None:
    """Binary or graded nDCG@k over deduplicated ranked_ids."""
    if isinstance(gold_ids, Mapping):
        rel_map = {str(d): float(v) for d, v in gold_ids.items() if float(v) > 0.0}
    else:
        rel_map = {str(d): 1.0 for d in gold_ids}
    if not rel_map:
        return None
    if k <= 0:
        return 0.0

    dcg = 0.0
    for rank, did in enumerate(_dedup_preserve_order(ranked_ids)[:k], start=1):
        rel = rel_map.get(did, 0.0)
        if rel > 0.0:
            dcg += ((2.0**rel) - 1.0) / math.log2(rank + 1.0)

    ideal_rels = sorted(rel_map.values(), reverse=True)[:k]
    idcg = sum(((2.0**rel) - 1.0) / math.log2(rank + 1.0) for rank, rel in enumerate(ideal_rels, 1))
    return (dcg / idcg) if idcg > 0.0 else 0.0


def stratified_sample(
    items: Sequence[T],
    key_fn: Callable[[T], str],
    total: int,
    *,
    seed: int = 42,
) -> list[T]:
    """Deterministic proportional stratified sampling (Hamilton largest remainder)."""
    if total <= 0 or not items:
        return []
    if total >= len(items):
        return list(items)

    rng = random.Random(seed)
    groups: dict[str, list[T]] = defaultdict(list)
    for item in items:
        groups[str(key_fn(item))].append(item)

    sorted_keys = sorted(groups.keys())
    for k in sorted_keys:
        rng.shuffle(groups[k])

    n_total = len(items)
    quotas: dict[str, int] = {}
    remainders: list[tuple[float, str]] = []
    for k in sorted_keys:
        exact = (len(groups[k]) * total) / n_total
        base = min(len(groups[k]), math.floor(exact))
        # Ensure every non-empty stratum gets at least 1 slot when total >= len(groups).
        if base == 0 and len(sorted_keys) <= total:
            base = 1
        quotas[k] = base
        remainders.append((exact - base, k))

    assigned = sum(quotas.values())
    if assigned > total:
        # Trim largest quotas first down to minimum 1.
        for k in sorted(sorted_keys, key=lambda x: (-quotas[x], x)):
            while assigned > total and quotas[k] > 1:
                quotas[k] -= 1
                assigned -= 1
    elif assigned < total:
        for _rem, k in sorted(remainders, key=lambda x: (-x[0], x[1])):
            if assigned >= total:
                break
            if quotas[k] < len(groups[k]):
                quotas[k] += 1
                assigned += 1
        while assigned < total:
            progressed = False
            for k in sorted_keys:
                if quotas[k] < len(groups[k]) and assigned < total:
                    quotas[k] += 1
                    assigned += 1
                    progressed = True
            if not progressed:
                break

    selected: list[T] = []
    for k in sorted_keys:
        selected.extend(groups[k][: quotas[k]])
    return selected


def parse_unified_diff_modified_lines(diff_text: str) -> dict[str, set[int]]:
    """Extracts {repo_rel_path: set_of_base_commit_1indexed_line_numbers} from a git diff.

    For deletions and modifications, records every removed/modified old-file line number.
    For pure-insertion hunks (old_len == 0), records the insertion anchor line (max(1, old_start)).
    """
    result: dict[str, set[int]] = defaultdict(set)
    cur_file: str | None = None
    old_line = 0
    in_hunk = False
    hunk_saw_deletion = False
    hunk_old_start = 0

    def _flush_pure_insert() -> None:
        if cur_file is not None and in_hunk and not hunk_saw_deletion and hunk_old_start >= 0:
            result[cur_file].add(max(1, hunk_old_start))

    for line in diff_text.splitlines():
        dm = _DIFF_HEADER_RE.match(line)
        if dm:
            _flush_pure_insert()
            a_path, b_path = dm.group(1), dm.group(2)
            cur_file = a_path if a_path != "/dev/null" else b_path
            result.setdefault(cur_file, set())
            in_hunk = False
            continue
        hm = _HUNK_HEADER_RE.match(line)
        if hm and cur_file is not None:
            _flush_pure_insert()
            hunk_old_start = int(hm.group(1))
            old_line = hunk_old_start
            in_hunk = True
            hunk_saw_deletion = False
            continue
        if not in_hunk or cur_file is None:
            continue
        if line.startswith("-") and not line.startswith("---"):
            result[cur_file].add(max(1, old_line))
            old_line += 1
            hunk_saw_deletion = True
        elif line.startswith("+") and not line.startswith("+++"):
            # Addition sits immediately before current old_line.
            continue
        elif line.startswith("\\"):
            continue
        else:
            old_line += 1

    _flush_pure_insert()
    return dict(result)


def sha256_file(path: Path) -> str:
    """Streams SHA-256 hex digest for a file."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_text(text: str) -> str:
    """Returns SHA-256 hex digest of UTF-8 text."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def assert_canary_disjoint(
    benchmark_texts: Iterable[str],
    training_paths: Iterable[Path],
    *,
    min_chars: int = 32,
) -> dict[str, Any]:
    """Verifies zero normalized benchmark questions/answers appear in training JSONL files."""
    bench_hashes: set[str] = set()
    for raw in benchmark_texts:
        norm = " ".join(str(raw).lower().split())
        if len(norm) >= min_chars:
            bench_hashes.add(sha256_text(norm))

    scanned_files = 0
    scanned_rows = 0
    collisions = 0
    for tp in training_paths:
        if not tp.is_file():
            continue
        scanned_files += 1
        with tp.open("r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                scanned_rows += 1
                stripped = line.strip()
                if not stripped:
                    continue
                try:
                    obj = json.loads(stripped)
                except json.JSONDecodeError:
                    norm = " ".join(stripped.lower().split())
                    if len(norm) >= min_chars and sha256_text(norm) in bench_hashes:
                        collisions += 1
                    continue
                stack = [obj]
                while stack:
                    cur = stack.pop()
                    if isinstance(cur, str):
                        norm = " ".join(cur.lower().split())
                        if len(norm) >= min_chars and sha256_text(norm) in bench_hashes:
                            collisions += 1
                    elif isinstance(cur, dict):
                        stack.extend(cur.values())
                    elif isinstance(cur, list):
                        stack.extend(cur)
    return {
        "benchmark_canary_count": len(bench_hashes),
        "scanned_files": scanned_files,
        "scanned_rows": scanned_rows,
        "collisions": collisions,
        "clean": collisions == 0,
    }


def write_json_atomic(path: Path, payload: Any) -> str:
    """Writes JSON atomically and returns its SHA-256 hex digest."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    text = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)
    return sha256_file(path)


def mean_or_none(values: Sequence[float | None]) -> float | None:
    """Returns arithmetic mean of non-None values, else None."""
    clean = [float(v) for v in values if v is not None]
    return (sum(clean) / len(clean)) if clean else None
