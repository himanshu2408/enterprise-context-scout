"""Deterministic zero-leakage fast-loop subsets, Layer A->B chunk cache & export helpers."""

from __future__ import annotations

import hashlib
import inspect
import json
import math
import re
from collections import defaultdict
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any, TypeVar
from uuid import UUID

from context_scout.db.repositories import DocChunkRecord
from context_scout.schemas.contracts import PrincipalContext

T = TypeVar("T")

DEFAULT_LORA_ADAPTER_PATH = "adapters/none"
ALIGNED_AGENTIC_TOP_DOCS = 20
ALIGNED_AGENTIC_MAX_CHUNKS = 32
ALIGNED_AGENTIC_MAX_CHUNKS_TOTAL = ALIGNED_AGENTIC_MAX_CHUNKS


class EmptyBenchmarkDomainError(RuntimeError):
    """Raised when a benchmark domain has 0 visible chunks for the evaluation principal."""


def assert_domain_has_visible_chunks(
    conn_mgr: Any,
    principal: PrincipalContext,
    domain_id: str,
) -> None:
    """Fails closed before Layer A evaluation when the target domain has 0 visible chunks."""
    with conn_mgr.scoped_transaction(principal) as conn:
        row = conn.execute(
            "SELECT 1 FROM doc_chunks WHERE domain_id = %s LIMIT 1;",
            (domain_id,),
        ).fetchone()
    if row is None:
        raise EmptyBenchmarkDomainError(
            f"Benchmark domain {domain_id!r} has 0 visible chunks for principal "
            f"{principal.user_id!r} (tenant={principal.tenant_id}); refusing to emit "
            "a Layer A report against an empty or wrong database."
        )


MULTIHOP_CATEGORIES: tuple[str, ...] = (
    "inference_query",
    "comparison_query",
    "temporal_query",
    "null_query",
)
DEFAULT_EXPORT_DOC_RELEVANCE_FLOOR = 0.35
DEFAULT_EXPORT_DOC_RELATIVE_FLOOR = 0.55
DEFAULT_EXPORT_DOC_MAX_WITH_SCORES = 12
DEFAULT_EXPORT_DOC_MAX_FALLBACK = 3
DEFAULT_EXPORT_SINGLE_DOC_TIE_MARGIN = 0.03
DEFAULT_EXPORT_SINGLE_DOC_MAX = 3
DEFAULT_EXPORT_MULTI_DOC_CITED_FLOOR = 0.62
DEFAULT_EXPORT_MULTI_DOC_CITED_MAX = 5

_FACT_STOPWORDS: frozenset[str] = frozenset(
    {
        "the",
        "and",
        "for",
        "with",
        "that",
        "this",
        "from",
        "into",
        "when",
        "where",
        "which",
        "what",
        "how",
        "are",
        "was",
        "were",
        "has",
        "have",
        "had",
        "not",
        "but",
        "can",
        "will",
        "would",
        "should",
        "could",
        "they",
        "their",
        "them",
        "there",
        "these",
        "those",
        "also",
        "about",
        "after",
        "before",
        "between",
        "under",
        "over",
        "only",
    }
)
_WORD_NUMBERS: dict[str, str] = {
    "0": "zero",
    "1": "one",
    "2": "two",
    "3": "three",
    "4": "four",
    "5": "five",
    "6": "six",
    "7": "seven",
    "8": "eight",
    "9": "nine",
    "10": "ten",
}


def normalize_lora_adapter_path(lora_adapter_path: str | None) -> tuple[str, bool]:
    """Returns (normalized_path, lora_enabled); defaults to disabled 'adapters/none'."""
    cleaned = (lora_adapter_path or "").strip()
    if not cleaned or cleaned.lower() in {"none", "adapters/none", "null", "off"}:
        return DEFAULT_LORA_ADAPTER_PATH, False
    return cleaned, True


def score_fact_grounding(fact: str, answer_text: str) -> bool:
    """ECS-250: requires >=50% substantive token coverage plus numeric grounding if present."""
    low_ans = answer_text.lower()
    if not low_ans.strip():
        return False
    nums = re.findall(r"\b\d[\d.,:%/-]*\b", fact.lower())
    if nums:
        num_hit = any(
            n in low_ans or (_WORD_NUMBERS.get(n, "") != "" and _WORD_NUMBERS[n] in low_ans)
            for n in nums
        )
        if not num_hit:
            return False
    raw_toks = re.findall(r"[a-z0-9]{3,}", fact.lower())
    substantive = [t for t in raw_toks if t not in _FACT_STOPWORDS and not t.isdigit()]
    if not substantive:
        return bool(nums) or fact.strip().lower() in low_ans
    matched = 0
    for tok in substantive:
        if re.search(rf"\b{re.escape(tok)}\b", low_ans) or (
            len(tok) >= 6 and re.search(rf"\b{re.escape(tok[:5])}[a-z0-9]*\b", low_ans)
        ):
            matched += 1
    return (matched / len(substantive)) >= 0.5


def _extract_field(item: Any, *names: str) -> Any:
    if isinstance(item, Mapping):
        for name in names:
            if name in item and item[name] is not None:
                return item[name]
        return None
    for name in names:
        if hasattr(item, name):
            val = getattr(item, name)
            if val is not None:
                return val
    return None


def _extract_qid(item: Any) -> str:
    return str(_extract_field(item, "query_id", "question_id") or "").strip()


def _extract_category(item: Any) -> str:
    return str(_extract_field(item, "category", "question_type") or "uncategorized").strip()


def _extract_primary_source_type(item: Any) -> str:
    raw = _extract_field(item, "primary_source_type", "source_types")
    if isinstance(raw, str):
        return raw.strip().lower() or "none"
    if isinstance(raw, Sequence) and raw:
        return str(raw[0]).strip().lower() or "none"
    return "none"


def _compute_proportional_quotas(
    category_sizes: Mapping[str, int],
    target_size: int,
) -> dict[str, int]:
    total = sum(category_sizes.values())
    if total <= 0 or target_size <= 0:
        return {cat: 0 for cat in category_sizes}
    if total <= target_size:
        return dict(category_sizes)

    cats = sorted(category_sizes)
    exact = {cat: target_size * (category_sizes[cat] / total) for cat in cats}
    quotas = {cat: math.floor(exact[cat]) for cat in cats}
    if len(cats) <= target_size:
        for cat in cats:
            if category_sizes[cat] > 0 and quotas[cat] == 0:
                quotas[cat] = 1

    allocated = sum(quotas.values())
    if allocated < target_size:
        remainders = sorted(
            [cat for cat in cats if quotas[cat] < category_sizes[cat]],
            key=lambda c: (-(exact[c] - quotas[c]), -category_sizes[c], c),
        )
        for cat in remainders[: target_size - allocated]:
            quotas[cat] += 1
    elif allocated > target_size:
        reducible = sorted(
            [cat for cat in cats if quotas[cat] > 1],
            key=lambda c: (exact[c] - quotas[c], category_sizes[c], c),
        )
        for cat in reducible[: allocated - target_size]:
            quotas[cat] -= 1
    return quotas


def select_stratified_erb_dev50(
    dev_questions: Sequence[T],
    *,
    test_ids: Collection[str] | None = None,
    target_size: int = 50,
    manifest_path: Path | None = None,
) -> list[T]:
    """Selects deterministic score-blind 2-way (question_type, primary_source_type) dev-50 slice."""
    by_qid: dict[str, T] = {}
    ordered_dev: list[T] = []
    for item in dev_questions:
        qid = _extract_qid(item)
        if not qid or qid in by_qid:
            continue
        by_qid[qid] = item
        ordered_dev.append(item)

    test_id_set = {str(x).strip() for x in (test_ids or ()) if str(x).strip()}
    if test_id_set:
        overlap = set(by_qid).intersection(test_id_set)
        if overlap:
            raise ValueError(
                f"Data leakage detected: dev_questions overlaps test_ids ({sorted(overlap)[:5]})"
            )

    by_cat: dict[str, list[T]] = defaultdict(list)
    for item in ordered_dev:
        by_cat[_extract_category(item)].append(item)

    quotas = _compute_proportional_quotas(
        {cat: len(items) for cat, items in by_cat.items()}, target_size=target_size
    )
    selected: list[T] = []
    category_counts: dict[str, int] = {}

    for cat in sorted(by_cat):
        quota = quotas.get(cat, 0)
        if quota <= 0:
            continue
        by_src: dict[str, list[T]] = defaultdict(list)
        for item in by_cat[cat]:
            by_src[_extract_primary_source_type(item)].append(item)
        for src in by_src:
            by_src[src].sort(key=_extract_qid)
        src_order = sorted(by_src, key=lambda s: (-len(by_src[s]), s))

        picked: list[T] = []
        round_idx = 0
        while len(picked) < quota:
            progressed = False
            for src in src_order:
                bucket = by_src[src]
                if round_idx < len(bucket):
                    picked.append(bucket[round_idx])
                    progressed = True
                    if len(picked) >= quota:
                        break
            if not progressed:
                break
            round_idx += 1
        selected.extend(picked)
        category_counts[cat] = len(picked)

    selected.sort(key=_extract_qid)
    selected_ids = [_extract_qid(item) for item in selected]
    if test_id_set and not set(selected_ids).isdisjoint(test_id_set):
        raise ValueError("Data leakage detected: dev50 overlaps held-out test_ids.")

    if manifest_path is not None:
        digest = hashlib.sha256(",".join(selected_ids).encode("utf-8")).hexdigest()
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        manifest_path.write_text(
            json.dumps(
                {
                    "target_size": target_size,
                    "selected_count": len(selected_ids),
                    "category_counts": category_counts,
                    "manifest_sha256": digest,
                    "selected_ids": selected_ids,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
    return selected


def select_disjoint_multihop_dev40(
    all_mh_questions: Sequence[T],
    holdout_160_ids: Collection[str],
    *,
    per_category: int = 10,
    seed: int = 42,
    manifest_path: Path | None = None,
) -> list[T]:
    """Selects deterministic SHA-256 40-question MultiHopRAG dev slice disjoint from holdout-160."""
    holdout_set = {str(x).strip() for x in holdout_160_ids if str(x).strip()}
    by_qid: dict[str, T] = {}
    by_cat: dict[str, list[str]] = defaultdict(list)
    for item in all_mh_questions:
        qid = _extract_qid(item)
        if not qid or qid in by_qid:
            continue
        by_qid[qid] = item
        if qid not in holdout_set:
            by_cat[_extract_category(item)].append(qid)

    if manifest_path is not None and manifest_path.is_file():
        existing = json.loads(manifest_path.read_text(encoding="utf-8"))
        existing_ids = [str(x).strip() for x in (existing.get("selected_ids") or []) if str(x)]
        if not set(existing_ids).isdisjoint(holdout_set):
            raise ValueError(
                f"Existing MultiHop dev40 manifest at {manifest_path} overlaps holdout_160_ids!"
            )
        if existing_ids and all(qid in by_qid for qid in existing_ids):
            return [by_qid[qid] for qid in existing_ids]

    selected_ids: list[str] = []
    category_counts: dict[str, int] = {}
    for cat in MULTIHOP_CATEGORIES:
        pool = by_cat.get(cat, [])

        def _sort_key(qid: str, cat_name: str = cat) -> str:
            return hashlib.sha256(f"{seed}:mh_dev40:{cat_name}:{qid}".encode()).hexdigest()

        ordered = sorted(pool, key=_sort_key)
        chosen = ordered[:per_category]
        selected_ids.extend(chosen)
        category_counts[cat] = len(chosen)

    if not set(selected_ids).isdisjoint(holdout_set):
        raise ValueError("Data leakage detected: multihop dev40 overlaps holdout_160_ids.")

    if manifest_path is not None:
        digest = hashlib.sha256(",".join(selected_ids).encode("utf-8")).hexdigest()
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        manifest_path.write_text(
            json.dumps(
                {
                    "seed": seed,
                    "per_category": per_category,
                    "holdout_excluded_count": len(holdout_set),
                    "category_counts": category_counts,
                    "manifest_sha256": digest,
                    "selected_ids": selected_ids,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
    return [by_qid[qid] for qid in selected_ids]


def select_export_document_ids(
    *,
    abstained: bool,
    verified_citation_doc_ids: Sequence[str],
    supporting_doc_ids: Sequence[str],
    retriever_doc_scores: Mapping[str, float] | None = None,
    prompt_fed_doc_ids: Sequence[str] | None = None,
    multi_doc_mode: bool = False,
    relevance_floor: float = DEFAULT_EXPORT_DOC_RELEVANCE_FLOOR,
    relative_floor_ratio: float = DEFAULT_EXPORT_DOC_RELATIVE_FLOOR,
    single_doc_tie_margin: float = DEFAULT_EXPORT_SINGLE_DOC_TIE_MARGIN,
    max_docs_single_cited: int = DEFAULT_EXPORT_SINGLE_DOC_MAX,
    multi_doc_cited_floor: float = DEFAULT_EXPORT_MULTI_DOC_CITED_FLOOR,
    max_docs_multi_cited: int = DEFAULT_EXPORT_MULTI_DOC_CITED_MAX,
    max_docs_with_scores: int = DEFAULT_EXPORT_DOC_MAX_WITH_SCORES,
    max_docs_without_scores: int = DEFAULT_EXPORT_DOC_MAX_FALLBACK,
    doc_evidence: Sequence[Mapping[str, Any]] | None = None,
    answer_text: str = "",
) -> list[str]:
    """Selects non-abstained export document_ids from citations, doc_evidence, and scores."""
    if abstained:
        return []

    verified = list(dict.fromkeys(str(d).strip() for d in verified_citation_doc_ids if str(d)))
    ev_exact: list[str] = []
    ev_supp: list[str] = []
    ans_clean = answer_text.strip()
    if doc_evidence and ans_clean:
        for item in doc_evidence:
            rel = str(item.get("relevance") or "").strip().lower()
            if rel not in {"exact", "supporting"}:
                continue
            did = str(item.get("doc_id") or "").strip()
            if not did or did == "unresolved_alias" or did.startswith("abstention_"):
                continue
            facts = [str(f).strip() for f in (item.get("facts") or ()) if str(f).strip()]
            probe = facts or ([str(item.get("quote") or "").strip()] if item.get("quote") else [])
            if probe and any(score_fact_grounding(f, ans_clean) for f in probe):
                (ev_exact if rel == "exact" else ev_supp).append(did)
    evidence_verified = list(dict.fromkeys([*ev_exact, *ev_supp]))
    supporting = list(dict.fromkeys(str(d).strip() for d in supporting_doc_ids if str(d)))
    prompt_fed = list(dict.fromkeys(str(d).strip() for d in (prompt_fed_doc_ids or ()) if str(d)))
    out: list[str] = list(dict.fromkeys([*verified, *evidence_verified]))[:max_docs_with_scores]
    seen = set(out)
    has_verified = bool(verified or evidence_verified)

    if has_verified:
        return out

    if retriever_doc_scores:
        allowed_fed = set(supporting) | set(prompt_fed) if prompt_fed else None
        valid_scores = {
            str(did).strip(): float(sc)
            for did, sc in retriever_doc_scores.items()
            if str(did).strip() and (allowed_fed is None or str(did).strip() in allowed_fed)
        }
        if valid_scores:
            top_score = max(valid_scores.values())
            threshold = max(relevance_floor, relative_floor_ratio * top_score)
            cap = max(max_docs_with_scores, len(out))
            supporting_set = set(supporting)
            candidate_pool = list(dict.fromkeys([*supporting, *prompt_fed, *valid_scores]))
            ranked_candidates = sorted(
                candidate_pool,
                key=lambda did: (valid_scores.get(did, -1.0), 1 if did in supporting_set else 0),
                reverse=True,
            )
            for did in ranked_candidates:
                if len(out) >= cap:
                    break
                if did in seen:
                    continue
                if valid_scores.get(did, 0.0) >= threshold:
                    out.append(did)
                    seen.add(did)
            if out:
                return out

    cap_fallback = max(max_docs_without_scores, len(out))
    for did in supporting:
        if len(out) >= cap_fallback:
            break
        if did not in seen:
            out.append(did)
            seen.add(did)
    return out


def resolve_prompt_fed_doc_ids(
    cached_entry: CachedLayerAEntry | None,
    *,
    multi_doc_mode: bool,
    single_max_docs: int = 10,
    model_id: str | None = None,
) -> list[str] | None:
    """Returns distinct doc_ids fed into synthesis (margin-adaptive single-doc, 16 multi-doc)."""
    if cached_entry is None:
        return None
    from context_scout.agents.workflow_pkg.synthesis_prompt_repair import (
        resolve_adaptive_single_max_docs,
    )

    eff_single = resolve_adaptive_single_max_docs(
        cached_entry.doc_scores,
        model_id=model_id or "",
        multi_doc_mode=False,
        default_unscored=single_max_docs,
    )
    max_docs = 14 if multi_doc_mode else max(1, int(eff_single))
    seen_order: list[str] = []
    seen: set[str] = set()
    for chk in cached_entry.chunks:
        did = str(getattr(chk, "doc_id", "") or "").strip()
        if did and did not in seen:
            seen.add(did)
            seen_order.append(did)
    if cached_entry.doc_scores:
        first_idx = {did: idx for idx, did in enumerate(seen_order)}
        ordered = sorted(
            seen_order,
            key=lambda did: (-float(cached_entry.doc_scores.get(did, 0.0)), first_idx[did]),
        )
        return ordered[:max_docs]
    return seen_order[:max_docs]


def resolve_erb_layer_a_cache_path(
    reports_dir: Path,
    scale: str,
    split: str,
    subset: str,
    run_tag: str | None,
    layer_a_cache_tag: str | None = None,
) -> Path:
    """Resolves ERB Layer A cache JSONL path, supporting cross-run --layer-a-cache-tag reuse."""
    subset_suffix = f"_{subset}" if subset != "full" else ""
    effective_tag = layer_a_cache_tag if layer_a_cache_tag is not None else run_tag
    tag_suffix = f"_{effective_tag}" if effective_tag else ""
    primary = reports_dir / f"layer_a_chunks_{scale}_{split}{subset_suffix}{tag_suffix}.jsonl"
    fallback = reports_dir / f"layer_a_chunks_{scale}_{split}{tag_suffix}.jsonl"
    if primary.is_file():
        return primary
    if fallback.is_file():
        return fallback
    if layer_a_cache_tag is not None:
        raise FileNotFoundError(
            f"Explicit layer_a_cache_tag={layer_a_cache_tag!r} missing at {primary} or {fallback}"
        )
    return primary


def resolve_multihop_layer_a_cache_paths(
    reports_dir: Path,
    *,
    tag: str,
    subset: str,
    layer_a_cache_tag: str | None = None,
) -> tuple[Path, Path]:
    """Resolves (chunks_jsonl, report_json) for MultiHopRAG Layer A cache reuse."""
    if layer_a_cache_tag is None:
        return (
            reports_dir / f"multihop_{tag}_layer_a_chunks.jsonl",
            reports_dir / f"multihop_{tag}_layer_a.json",
        )
    for cand_tag in (layer_a_cache_tag, f"{layer_a_cache_tag}_{subset}"):
        chunks_p = reports_dir / f"multihop_{cand_tag}_layer_a_chunks.jsonl"
        report_p = reports_dir / f"multihop_{cand_tag}_layer_a.json"
        if chunks_p.is_file():
            return chunks_p, report_p
    raise FileNotFoundError(
        f"Explicit layer_a_cache_tag={layer_a_cache_tag!r} missing under {reports_dir}"
    )


def _promote_cached_multi_doc(
    cached_entry: CachedLayerAEntry,
    user_prompt: str | None = None,
) -> bool:
    """Promotes cached Layer A multi_doc_mode via PR-C cues or post-retrieval diversity."""
    if bool(cached_entry.multi_doc_mode):
        return True
    from context_scout.agents.workflow_pkg.agentic_doc_tools import detect_multi_doc_cues
    from context_scout.agents.workflow_pkg.synthesis_prompt_repair import (
        should_promote_post_retrieval_multi_doc,
    )

    if user_prompt and detect_multi_doc_cues(user_prompt):
        return True
    return should_promote_post_retrieval_multi_doc(cached_entry.doc_scores, cached_entry.chunks)


def resolve_multi_doc_mode(
    res: Any,
    *,
    cached_entry: CachedLayerAEntry | None = None,
    user_prompt: str | None = None,
) -> bool:
    """Resolves multi_doc_mode from Layer A cache (with PR-C promotion) or workflow pack/brief."""
    if cached_entry is not None and _promote_cached_multi_doc(cached_entry, user_prompt):
        return True
    pack_flag = getattr(res, "multi_doc_mode", None)
    if isinstance(pack_flag, bool):
        return pack_flag
    brief_obj = getattr(res, "domain_knowledge_brief", None)
    if brief_obj is not None:
        brief_flag = getattr(brief_obj, "multi_doc_mode", None)
        if isinstance(brief_flag, bool):
            return brief_flag
        meta = getattr(brief_obj, "structured_metadata", None)
        if isinstance(meta, Mapping) and isinstance(meta.get("multi_doc_mode"), bool):
            return bool(meta["multi_doc_mode"])
    return False


def run_bench_workflow_query(
    workflow: Any,
    *,
    user_prompt: str,
    principal: PrincipalContext,
    domain_id: str,
    cached_entry: CachedLayerAEntry | None = None,
) -> Any:
    """Runs workflow.run, forwarding pre_retrieved_chunks and promoted multi_doc_mode safely."""
    kwargs: dict[str, Any] = {
        "user_prompt": user_prompt,
        "principal": principal,
        "domain_id": domain_id,
    }
    if cached_entry is not None:
        kwargs["pre_retrieved_chunks"] = list(cached_entry.chunks)
        try:
            sig = inspect.signature(workflow.run)
            accepts_mdm = "multi_doc_mode" in sig.parameters or any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
            )
        except (TypeError, ValueError):
            accepts_mdm = False
            accepts_scores = False
        else:
            accepts_scores = "pre_retrieved_doc_scores" in sig.parameters or any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
            )
        if accepts_mdm:
            kwargs["multi_doc_mode"] = _promote_cached_multi_doc(cached_entry, user_prompt)
        if accepts_scores and cached_entry.doc_scores:
            kwargs["pre_retrieved_doc_scores"] = dict(cached_entry.doc_scores)
    return workflow.run(**kwargs)


def resolve_retriever_doc_scores(
    res: Any,
    *,
    cached_entry: CachedLayerAEntry | None = None,
    local_client: Any = None,
) -> dict[str, float] | None:
    """Reads retriever_doc_scores from returned pack/brief first, then cache/legacy fallback."""
    pack_scores = getattr(res, "retriever_doc_scores", None)
    if isinstance(pack_scores, Mapping) and pack_scores:
        return {str(k): float(v) for k, v in pack_scores.items() if str(k).strip()}

    brief_obj = getattr(res, "domain_knowledge_brief", None)
    brief_scores = (
        getattr(brief_obj, "retriever_doc_scores", None) if brief_obj is not None else None
    )
    if isinstance(brief_scores, Mapping) and brief_scores:
        return {str(k): float(v) for k, v in brief_scores.items() if str(k).strip()}

    if cached_entry is not None and cached_entry.doc_scores:
        return {str(k): float(v) for k, v in cached_entry.doc_scores.items() if str(k).strip()}

    if brief_obj is not None and local_client is not None:
        legacy_scores = getattr(local_client, "_last_doc_scores", None)
        if isinstance(legacy_scores, Mapping) and legacy_scores:
            return {str(k): float(v) for k, v in legacy_scores.items() if str(k).strip()}
    return None


def build_agentic_doc_retriever(
    *,
    repo: Any,
    reranker: Any | None = None,
    embed_fn: Callable[[str], list[float]] | None = None,
    max_hops: int = 3,
    llm_complete_fn: Callable[[str, int], str] | None = None,
    aux_pool_fn: Callable[..., Sequence[Any]] | None = None,
) -> Any:
    """Instantiates AgenticDocRetriever, forwarding llm_complete_fn when supported."""
    from context_scout.agents.workflow_pkg.agentic_doc_retriever import AgenticDocRetriever

    kwargs: dict[str, Any] = {
        "repo": repo,
        "reranker": reranker,
        "embed_fn": embed_fn,
        "max_hops": max_hops,
    }
    sig = inspect.signature(AgenticDocRetriever.__init__)
    accepts_llm = "llm_complete_fn" in sig.parameters or any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
    )
    if accepts_llm and llm_complete_fn is not None:
        kwargs["llm_complete_fn"] = llm_complete_fn
    if "aux_pool_fn" in sig.parameters and aux_pool_fn is not None:
        kwargs["aux_pool_fn"] = aux_pool_fn
    return AgenticDocRetriever(**kwargs)


@dataclass(frozen=True)
class CachedLayerAEntry:
    """Persisted Layer A retrieval outputs reused by streamlined Gear-2 Layer B."""

    query_id: str
    ranked_doc_ids: list[str]
    doc_scores: dict[str, float]
    chunks: list[DocChunkRecord]
    multi_doc_mode: bool = False
    layer_a_retrieval_ms: float = 0.0


def serialize_doc_chunk(chunk: DocChunkRecord) -> dict[str, Any]:
    """Serializes DocChunkRecord for Layer A->B fast-loop cache (omits raw float vectors)."""
    return {
        "chunk_id": str(chunk.chunk_id),
        "tenant_id": str(chunk.tenant_id),
        "domain_id": chunk.domain_id,
        "doc_id": chunk.doc_id,
        "doc_title": chunk.doc_title,
        "source_uri": chunk.source_uri,
        "market_scope": str(chunk.market_scope) if chunk.market_scope is not None else None,
        "published_date": chunk.published_date.isoformat() if chunk.published_date else None,
        "authority_weight": float(chunk.authority_weight),
        "section_heading": chunk.section_heading,
        "contextual_header": chunk.contextual_header,
        "verbatim_content": chunk.verbatim_content,
        "metadata_json": dict(chunk.metadata_json),
        "allowed_scopes": list(chunk.allowed_scopes),
        "source_type": chunk.source_type,
        "version_str": chunk.version_str,
        "is_stale": bool(chunk.is_stale),
        "stale_reason": chunk.stale_reason,
        "embedding_space_id": chunk.embedding_space_id,
        "chunk_ordinal": int(chunk.chunk_ordinal),
        "is_low_signal": bool(chunk.is_low_signal),
    }


def deserialize_doc_chunk(raw: Mapping[str, Any]) -> DocChunkRecord:
    """Reconstructs a DocChunkRecord from serialized JSONL cache data."""
    pub_raw = raw.get("published_date")
    pub_date = date.fromisoformat(str(pub_raw)) if pub_raw else None
    raw_meta = raw.get("metadata_json")
    meta_dict: dict[str, object] = dict(raw_meta) if isinstance(raw_meta, Mapping) else {}
    return DocChunkRecord(
        chunk_id=UUID(str(raw["chunk_id"])),
        tenant_id=UUID(str(raw["tenant_id"])),
        domain_id=str(raw["domain_id"]),
        doc_id=str(raw["doc_id"]),
        doc_title=str(raw["doc_title"]),
        source_uri=str(raw["source_uri"]),
        market_scope=str(raw["market_scope"]) if raw.get("market_scope") is not None else None,
        published_date=pub_date,
        authority_weight=float(raw.get("authority_weight", 1.0)),
        section_heading=str(raw.get("section_heading", "")),
        contextual_header=str(raw.get("contextual_header", "")),
        verbatim_content=str(raw.get("verbatim_content", "")),
        metadata_json=meta_dict,
        allowed_scopes=[str(s) for s in (raw.get("allowed_scopes") or [])],
        embedding=[],
        source_type=str(raw.get("source_type", "enterprise_doc")),
        version_str=str(raw.get("version_str", "1")),
        is_stale=bool(raw.get("is_stale", False)),
        stale_reason=str(raw["stale_reason"]) if raw.get("stale_reason") is not None else None,
        embedding_space_id=str(raw.get("embedding_space_id", "embeddinggemma-2-768")),
        chunk_ordinal=int(raw.get("chunk_ordinal", 0)),
        is_low_signal=bool(raw.get("is_low_signal", False)),
    )


def save_layer_a_retrieval_cache(
    entries: Mapping[str, CachedLayerAEntry],
    cache_path: Path,
) -> Path:
    """Writes per-query Layer A retrieved chunks and doc_scores to JSONL for Gear-2 reuse."""
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with cache_path.open("w", encoding="utf-8") as fh:
        for qid in sorted(entries):
            entry = entries[qid]
            payload = {
                "query_id": entry.query_id,
                "ranked_doc_ids": list(entry.ranked_doc_ids),
                "doc_scores": {str(k): float(v) for k, v in entry.doc_scores.items()},
                "multi_doc_mode": bool(entry.multi_doc_mode),
                "chunks": [serialize_doc_chunk(c) for c in entry.chunks],
            }
            fh.write(json.dumps(payload, ensure_ascii=False) + "\n")
    return cache_path


def load_layer_a_retrieval_cache(
    cache_path: Path,
    *,
    principal: PrincipalContext,
) -> dict[str, CachedLayerAEntry]:
    """Loads Layer A chunk cache while enforcing principal tenant & scope visibility."""
    if not cache_path.is_file():
        return {}
    allowed_set = set(principal.allowed_scopes)
    out: dict[str, CachedLayerAEntry] = {}
    for line in cache_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        qid = str(rec.get("query_id") or "").strip()
        if not qid:
            continue
        raw_chunks = rec.get("chunks") or []
        visible_chunks: list[DocChunkRecord] = []
        for raw_c in raw_chunks:
            ch = deserialize_doc_chunk(raw_c)
            if ch.tenant_id != principal.tenant_id:
                continue
            if not set(ch.allowed_scopes).intersection(allowed_set):
                continue
            visible_chunks.append(ch)
        visible_doc_ids = {c.doc_id for c in visible_chunks}
        raw_scores = rec.get("doc_scores") or {}
        doc_scores = {
            str(k): float(v)
            for k, v in raw_scores.items()
            if not visible_doc_ids or str(k) in visible_doc_ids
        }
        ranked = [
            str(d)
            for d in (rec.get("ranked_doc_ids") or [])
            if not visible_doc_ids or str(d) in visible_doc_ids
        ]
        out[qid] = CachedLayerAEntry(
            query_id=qid,
            ranked_doc_ids=ranked,
            doc_scores=doc_scores,
            chunks=visible_chunks,
            multi_doc_mode=bool(rec.get("multi_doc_mode", False)),
            layer_a_retrieval_ms=float(rec.get("layer_a_retrieval_ms", 0.0) or 0.0),
        )
    return out


def build_live_mlx_complete_fn(
    *,
    domain_id: str,
    principal: PrincipalContext,
) -> Callable[[str, int], str]:
    """Creates a live local MLX completion callback for AgenticDocRetriever."""
    import os

    from context_scout.agents.scout_workflow import LocalGemmaClient

    client = LocalGemmaClient(
        offline_mode=False,
        use_live_mlx=True,
        require_live_llm=True,
        timeout_seconds=120.0,
    )
    helper_override = (os.environ.get("SCOUT_BENCH_HELPER_MODEL_ID") or "").strip() or None

    def _complete(prompt: str, max_tokens: int = 256) -> str:
        use_helper = bool(helper_override) and max_tokens <= 512
        return str(
            client._call_in_process_mlx(
                prompt,
                domain_id=domain_id,
                max_tokens=max_tokens,
                principal=principal,
                use_helper_model=use_helper,
                model_id_override=helper_override if use_helper else None,
            )
        )

    return _complete


def build_bench_workflow(
    *,
    domain_id: str,
    display_name: str,
    adapter: Any,
    reranker: Any,
    lora_adapter_path: str | None = DEFAULT_LORA_ADAPTER_PATH,
    base_model_id: str | None = None,
) -> tuple[Any, str, bool]:
    """Builds a benchmark ScoutWorkflow with LoRA disabled unless explicitly configured."""
    import os

    from context_scout.agents.domain_registry import DomainRegistry
    from context_scout.agents.scout_workflow import LocalGemmaClient, ScoutWorkflow
    from context_scout.schemas.contracts import AuthorityRules, DomainPackManifest

    eff_base_model = (
        base_model_id or os.environ.get("SCOUT_BENCH_BASE_MODEL_ID") or "google/gemma-4-26B-A4B-it"
    ).strip()
    resolved_lora_path, lora_enabled = normalize_lora_adapter_path(lora_adapter_path)
    registry = DomainRegistry(Path("domains"))
    registry.load_all()
    registry.register(
        DomainPackManifest(
            domain_id=domain_id,
            display_name=display_name,
            base_model_id=eff_base_model,
            lora_adapter_id=f"adapter_{domain_id}",
            lora_adapter_path=resolved_lora_path,
            lora_enabled=lora_enabled,
            mcp_read_tools_allowed=["list_visible_doc_chunks"],
            authority_rules=AuthorityRules(primary_truth_source="document"),
            output_contract="DomainKnowledgeBrief",
            default_scopes=["public_eng", "public_docs"],
        )
    )
    workflow = ScoutWorkflow(
        registry=registry,
        repo=adapter,
        local_client=LocalGemmaClient(
            model_id=eff_base_model,
            offline_mode=False,
            use_live_mlx=True,
            require_live_llm=True,
            timeout_seconds=120.0,
        ),
        reranker=reranker,
    )
    if lora_enabled:
        workflow.adapter_router.register_specialization(
            domain_id,
            {
                "domain_id": domain_id,
                "base_model_id": "google/gemma-4-26B-A4B-it",
                "lora_adapter_id": f"adapter_{domain_id}",
                "lora_adapter_path": resolved_lora_path,
                "training_scope_ceiling": ["public_eng", "public_docs"],
                "lora_policy": {
                    "enabled": True,
                    "use_rslora": True,
                    "use_dora": False,
                    "rank": 16,
                    "lora_alpha": 32,
                    "assistant_only_loss": True,
                    "general_replay_ratio": 0.15,
                },
            },
        )
    return workflow, resolved_lora_path, lora_enabled


@dataclass
class AgenticFailureTracker:
    """Tracks AgenticRetrievalResult failure counters so silent degradation is surfaced."""

    planner_failures: int = 0
    gap_failures: int = 0
    reranker_failures: int = 0
    multi_doc_mode_queries: int = 0

    def record(self, result: Any) -> None:
        self.planner_failures += int(getattr(result, "planner_failures", 0) or 0)
        self.gap_failures += int(getattr(result, "gap_failures", 0) or 0)
        self.reranker_failures += int(getattr(result, "reranker_failures", 0) or 0)
        self.multi_doc_mode_queries += int(bool(getattr(result, "multi_doc_mode", False)))

    def to_dict(self) -> dict[str, int]:
        total = self.planner_failures + self.gap_failures + self.reranker_failures
        return {
            "planner_failures": self.planner_failures,
            "gap_failures": self.gap_failures,
            "reranker_failures": self.reranker_failures,
            "total_failures": total,
            "multi_doc_mode_queries": self.multi_doc_mode_queries,
        }


def extract_layer_b_pack_result(
    res: Any,
    *,
    retriever_doc_scores: Mapping[str, float] | None = None,
    prompt_fed_doc_ids: Sequence[str] | None = None,
    multi_doc_mode: bool = False,
    include_caveats: bool = False,
) -> tuple[bool, str, list[str], str]:
    """Extracts (abstained, answer_text, document_ids, synthesis_mode) from workflow output."""
    from context_scout.schemas.contracts import (
        ImplementationContextPack,
        InsufficientContextDiagnostic,
    )

    brief_obj = res.domain_knowledge_brief if isinstance(res, ImplementationContextPack) else None
    is_live_insufficient = (
        isinstance(res, ImplementationContextPack)
        and brief_obj is not None
        and brief_obj.sufficiency_verdict == "insufficient"
        and (
            brief_obj.synthesis_mode in {"live_base_gemma4_json", "live_qlora_json"}
            or not res.supporting_doc_citations
        )
    )
    abstained = (
        isinstance(res, InsufficientContextDiagnostic)
        or bool(getattr(res, "is_abstention", False))
        or is_live_insufficient
    )
    if abstained or not isinstance(res, ImplementationContextPack):
        return True, "", [], "abstained"

    cit_by_chunk = {str(c.chunk_id): c.doc_id for c in res.supporting_doc_citations if c.doc_id}
    supporting_doc_ids = list(
        dict.fromkeys(c.doc_id for c in res.supporting_doc_citations if c.doc_id)
    )
    known_doc_ids = set(supporting_doc_ids) | set(cit_by_chunk.values())
    synthesis_mode: str
    if brief_obj is not None:
        synthesis_mode = str(brief_obj.synthesis_mode)
        verified_docs = [
            cit_by_chunk.get(str(vc.chunk_id), "")
            or (vc.doc_id if vc.doc_id in known_doc_ids else "")
            for vc in brief_obj.verified_citations
        ]
        parts = [
            brief_obj.executive_summary,
            brief_obj.formal_expression_or_rule or "",
            "\n".join(brief_obj.core_findings_and_rules),
        ]
        if include_caveats:
            parts.append("\n".join(brief_obj.domain_constraints_and_caveats))
        ans_text = "\n".join(p for p in parts if p and p.strip())
        doc_ev_items: list[dict[str, Any]] | None = None
        raw_ev_json = (brief_obj.structured_metadata or {}).get("_doc_evidence_json")
        if isinstance(raw_ev_json, str) and raw_ev_json.strip():
            try:
                loaded_ev = json.loads(raw_ev_json)
                if isinstance(loaded_ev, list):
                    doc_ev_items = [x for x in loaded_ev if isinstance(x, dict)]
            except (json.JSONDecodeError, TypeError, ValueError):
                doc_ev_items = None
        is_live_llm_brief = synthesis_mode in {"live_base_gemma4_json", "live_qlora_json"}
        doc_ids = select_export_document_ids(
            abstained=False,
            verified_citation_doc_ids=verified_docs if is_live_llm_brief else [],
            supporting_doc_ids=(
                supporting_doc_ids
                if is_live_llm_brief
                else list(dict.fromkeys([*verified_docs, *supporting_doc_ids]))
            ),
            retriever_doc_scores=retriever_doc_scores,
            prompt_fed_doc_ids=prompt_fed_doc_ids,
            multi_doc_mode=multi_doc_mode,
            doc_evidence=doc_ev_items if is_live_llm_brief else None,
            answer_text=ans_text,
        )
    else:
        synthesis_mode = res.synthesis_mode
        doc_ids = select_export_document_ids(
            abstained=False,
            verified_citation_doc_ids=[],
            supporting_doc_ids=supporting_doc_ids,
            retriever_doc_scores=retriever_doc_scores,
            prompt_fed_doc_ids=prompt_fed_doc_ids,
            multi_doc_mode=multi_doc_mode,
        )
        ans_text = " ".join(c.verbatim_quote for c in res.supporting_doc_citations[:4])
    return False, ans_text, doc_ids, synthesis_mode


def build_bench_reranker() -> Any:
    """Resolves benchmark reranker from env overrides or locked PR-B default."""
    import os

    from context_scout.retrieval.mlx_qwen_reranker import (
        DEFAULT_LOCKED_WINNER_STAGE2_MODEL,
        DEFAULT_MLX_QWEN3_RERANKER_MODEL,
        DEFAULT_STAGE2_MAX_LENGTH,
        DEFAULT_STAGE2_TOP_N,
        MLXQwen3CausalRerankerProvider,
        TwoStageCascadeRerankerProvider,
        is_apple_silicon_mlx_available,
    )
    from context_scout.retrieval.rerank_utils import resolve_stage1_reranker_config
    from context_scout.retrieval.reranker import SentenceTransformersRerankerProvider

    mode = (os.environ.get("SCOUT_BENCH_RERANKER_MODE") or "auto").strip().lower()
    s1_model, s1_max_len = resolve_stage1_reranker_config()
    stage1 = SentenceTransformersRerankerProvider(model_id=s1_model, max_length=s1_max_len)
    s2_env = (os.environ.get("SCOUT_RERANKER_STAGE2_MODEL_ID") or "").strip()
    target_s2 = s2_env or DEFAULT_LOCKED_WINNER_STAGE2_MODEL
    if (
        mode != "bge_only"
        and (mode == "cascade" or (mode == "auto" and target_s2))
        and is_apple_silicon_mlx_available()
    ):
        eff_model = target_s2 or DEFAULT_MLX_QWEN3_RERANKER_MODEL
        w_dir = (os.environ.get("SCOUT_RERANKER_STAGE2_WEIGHTS_DIR") or "").strip() or None
        top_n_raw = os.environ.get("SCOUT_RERANKER_STAGE2_TOP_N", "").strip()
        max_len_raw = os.environ.get("SCOUT_RERANKER_STAGE2_MAX_LENGTH", "").strip()
        stage2 = MLXQwen3CausalRerankerProvider(
            model_id=eff_model,
            max_length=int(max_len_raw) if max_len_raw.isdigit() else DEFAULT_STAGE2_MAX_LENGTH,
            local_weights_dir=w_dir,
        )
        return TwoStageCascadeRerankerProvider(
            stage1=stage1,
            stage2=stage2,
            stage2_top_n=int(top_n_raw) if top_n_raw.isdigit() else DEFAULT_STAGE2_TOP_N,
        )
    return stage1


def build_layer_b_telemetry_fields(
    *,
    cached_entry: CachedLayerAEntry | None,
    fallback_model_id: str | None = None,
    config_fingerprint: str | None = None,
) -> dict[str, Any]:
    """Builds per-query Layer B timing, Metal memory, and batch telemetry fields."""
    from context_scout.agents.workflow_pkg.mlx_synthesis_telemetry import (
        get_mlx_synthesis_telemetry,
    )

    telem = get_mlx_synthesis_telemetry()
    layer_a_ms = (
        round(float(cached_entry.layer_a_retrieval_ms), 3) if cached_entry is not None else 0.0
    )
    synth_ms = round(float(telem["synthesis_total_ms"]), 3)
    fields: dict[str, Any] = {
        "layer_a_retrieval_ms": layer_a_ms,
        "prompt_chars": int(telem["prompt_chars"]),
        "prompt_tokens": int(telem["prompt_tokens"]),
        "output_tokens": int(telem["output_tokens"]),
        "ttft_ms": float(telem["ttft_ms"]),
        "prefill_tps": float(telem["prefill_tps"]),
        "decode_tps": float(telem["decode_tps"]),
        "synthesis_total_ms": synth_ms,
        "e2e_estimated_ms": round(layer_a_ms + synth_ms, 3),
        "model_id": str(telem["model_id"] or fallback_model_id or ""),
        "peak_metal_mb": float(telem["peak_metal_mb"]),
        "llm_calls": int(telem.get("llm_calls", 0)),
        "used_overflow_mapreduce": bool(telem.get("used_overflow_mapreduce", False)),
        "truncated_max_tokens": bool(telem.get("truncated_max_tokens", False)),
        "batch_size": int(telem.get("batch_size", 1)),
        "batch_wall_ms": float(telem.get("batch_wall_ms", 0.0)),
    }
    if config_fingerprint is not None:
        fields["config_fingerprint"] = config_fingerprint
    return fields
