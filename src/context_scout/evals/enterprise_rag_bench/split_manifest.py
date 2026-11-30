"""Deterministic stratified 30% dev / 70% test split & ACL negative query builder."""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class StratifiedSplitManifest:
    """Immutable stratified dev/test split with SHA-256 integrity lock."""

    dev_ids: tuple[str, ...]
    test_ids: tuple[str, ...]
    category_counts: dict[str, tuple[int, int]]
    manifest_sha256: str


@dataclass(frozen=True)
class AclNegativeQuery:
    """Negative control query where caller lacks required scope and MUST abstain."""

    query_id: str
    query: str
    forbidden_doc_ids: tuple[str, ...]
    required_scope: str
    expected_abstain: bool = True


def build_stratified_dev_test_split(
    questions: Sequence[Mapping[str, Any]],
    *,
    dev_ratio: float = 0.30,
    seed: int = 42,
) -> StratifiedSplitManifest:
    """Partitions questions into deterministic stratified dev (30%) and test (70%) splits."""
    if not (0.0 < dev_ratio < 1.0):
        raise ValueError(f"dev_ratio must be in (0, 1), got {dev_ratio}")

    by_cat: dict[str, list[str]] = defaultdict(list)
    for row in questions:
        qid = str(row.get("query_id") or row.get("id") or "")
        if not qid:
            raise ValueError("Every question row must include 'query_id' or 'id'")
        cat = str(row.get("category") or "uncategorized")
        by_cat[cat].append(qid)

    dev_ids: list[str] = []
    test_ids: list[str] = []
    cat_counts: dict[str, tuple[int, int]] = {}

    for cat in sorted(by_cat):
        ordered = sorted(
            by_cat[cat],
            key=lambda qid: hashlib.sha256(f"{seed}:{cat}:{qid}".encode()).hexdigest(),
        )
        n_dev = max(1, round(len(ordered) * dev_ratio)) if len(ordered) > 1 else 0
        dev_slice = ordered[:n_dev]
        test_slice = ordered[n_dev:]
        dev_ids.extend(dev_slice)
        test_ids.extend(test_slice)
        cat_counts[cat] = (len(dev_slice), len(test_slice))

    dev_sorted = tuple(sorted(dev_ids))
    test_sorted = tuple(sorted(test_ids))
    payload = json.dumps(
        {"dev_ids": dev_sorted, "test_ids": test_sorted, "seed": seed},
        sort_keys=True,
    ).encode("utf-8")
    digest = hashlib.sha256(payload).hexdigest()
    return StratifiedSplitManifest(
        dev_ids=dev_sorted,
        test_ids=test_sorted,
        category_counts=cat_counts,
        manifest_sha256=digest,
    )


def build_acl_negative_queries(
    restricted_items: Sequence[Mapping[str, Any]],
    *,
    caller_scopes: Sequence[str],
) -> list[AclNegativeQuery]:
    """Generates fail-closed ACL negative queries for docs outside caller_scopes."""
    caller_set = set(caller_scopes)
    negatives: list[AclNegativeQuery] = []
    for item in restricted_items:
        req_scope = str(item.get("required_scope") or "").strip()
        if not req_scope or req_scope in caller_set:
            continue
        qid = str(item.get("query_id") or f"acl_neg_{len(negatives)}")
        doc_id = str(item.get("doc_id") or "")
        query_text = str(item.get("query") or "")
        if not doc_id or not query_text:
            continue
        negatives.append(
            AclNegativeQuery(
                query_id=qid,
                query=query_text,
                forbidden_doc_ids=(doc_id,),
                required_scope=req_scope,
                expected_abstain=True,
            )
        )
    return negatives
