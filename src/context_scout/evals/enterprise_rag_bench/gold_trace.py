"""Per-query gold document diagnostic tracer and targeted slice filters for ERB evals."""

from __future__ import annotations

import json
import os
import re
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, TypeVar

T = TypeVar("T")


@dataclass(frozen=True)
class GoldDocTraceEntry:
    """Stage-by-stage retrieval & hydration trace for a single gold document."""

    query_id: str
    category: str
    doc_id: str
    dense_rank: int | None
    dense_score: float | None
    bm25_rank: int | None
    bm25_score: float | None
    fused_stage1_rank: int | None
    stage2a_rank: int | None
    stage2a_score: float | None
    stage2b_rank: int | None
    stage2b_score: float | None
    final_rank: int | None
    agentic_tool_source: str | None
    hydrated_char_count: int
    hydrated_chunk_count: int
    drop_stage: str

    def to_dict(self) -> dict[str, Any]:
        """Serializes this gold document trace entry into a JSON-safe dictionary."""
        return asdict(self)


@dataclass(frozen=True)
class QueryGoldTrace:
    """Diagnostic trace across all gold documents for a single evaluation query."""

    query_id: str
    category: str
    gold_doc_ids: tuple[str, ...]
    doc_traces: tuple[GoldDocTraceEntry, ...]
    drops_by_stage: dict[str, int]

    def to_dict(self) -> dict[str, Any]:
        """Serializes this query-level gold trace into a JSON-safe dictionary."""
        return {
            "query_id": self.query_id,
            "category": self.category,
            "gold_doc_ids": list(self.gold_doc_ids),
            "drops_by_stage": dict(self.drops_by_stage),
            "docs": [d.to_dict() for d in self.doc_traces],
        }


def _rank_map(doc_ids: Sequence[str] | None) -> dict[str, int]:
    ranks: dict[str, int] = {}
    if not doc_ids:
        return ranks
    pos = 0
    for raw in doc_ids:
        did = str(raw).strip()
        if not did or did in ranks:
            continue
        pos += 1
        ranks[did] = pos
    return ranks


def _classify_drop_stage(
    *,
    final_rank: int | None,
    hydrated_char_count: int,
    has_hydrated_chunks: bool,
    stage2b_rank: int | None,
    stage2a_rank: int | None,
    fused_stage1_rank: int | None,
    dense_rank: int | None,
    bm25_rank: int | None,
) -> str:
    if final_rank is not None:
        if has_hydrated_chunks and hydrated_char_count == 0:
            return "dropped_hydration"
        return "retained"
    if stage2b_rank is not None:
        return "dropped_final_topk"
    if stage2a_rank is not None:
        return "dropped_stage2b"
    if fused_stage1_rank is not None:
        return "dropped_stage2a"
    if dense_rank is not None or bm25_rank is not None:
        return "dropped_before_fusion"
    return "missed_stage1"


def _round_opt(val: float | None) -> float | None:
    if val is None:
        return None
    return round(float(val), 6)


def trace_query_gold_docs(
    *,
    query_id: str,
    category: str,
    gold_doc_ids: Sequence[str],
    stage_doc_rankings: Mapping[str, Sequence[str]] | None = None,
    ranked_doc_ids: Sequence[str] | None = None,
    chunks: Sequence[Any] | None = None,
    dense_scores: Mapping[str, float] | None = None,
    bm25_scores: Mapping[str, float] | None = None,
    bm25_ranks: Mapping[str, int] | None = None,
    stage2a_scores: Mapping[str, float] | None = None,
    stage2b_scores: Mapping[str, float] | None = None,
    doc_scores: Mapping[str, float] | None = None,
    agentic_tool_sources: Mapping[str, str] | None = None,
    hop_discovered_doc_ids: Sequence[str] = (),
) -> QueryGoldTrace:
    """Computes per-gold-doc stage ranks, scores, hydration chars, and drop stage."""
    stages = stage_doc_rankings or {}
    dense_ranks = _rank_map(stages.get("dense_only"))
    lex_ranks = _rank_map(stages.get("lexical_only"))
    fused_ranks = _rank_map(stages.get("fused_stage1"))
    s2a_ranks = _rank_map(stages.get("stage2a"))
    s2b_ranks = _rank_map(stages.get("stage2b"))
    final_ranks = _rank_map(ranked_doc_ids if ranked_doc_ids is not None else stages.get("stage2b"))

    char_counts: Counter[str] = Counter()
    chunk_counts: Counter[str] = Counter()
    has_chunks = bool(chunks)
    for ch in chunks or ():
        did = str(getattr(ch, "doc_id", "") or "").strip()
        if not did:
            continue
        hdr = str(getattr(ch, "contextual_header", "") or "")
        body = str(getattr(ch, "verbatim_content", "") or "")
        char_counts[did] += len(hdr) + len(body)
        chunk_counts[did] += 1

    hop_discovered = {str(d).strip() for d in hop_discovered_doc_ids if str(d).strip()}
    s2b_score_map = stage2b_scores if stage2b_scores is not None else doc_scores
    traces: list[GoldDocTraceEntry] = []
    drop_counts: Counter[str] = Counter()

    for raw_did in dict.fromkeys(str(d).strip() for d in gold_doc_ids if str(d).strip()):
        d_rank = dense_ranks.get(raw_did)
        b_rank = (
            int(bm25_ranks[raw_did])
            if bm25_ranks is not None and raw_did in bm25_ranks
            else lex_ranks.get(raw_did)
        )
        f_rank = fused_ranks.get(raw_did)
        a_rank = s2a_ranks.get(raw_did)
        b2_rank = s2b_ranks.get(raw_did)
        fin_rank = final_ranks.get(raw_did)
        h_chars = int(char_counts.get(raw_did, 0))
        h_chunks = int(chunk_counts.get(raw_did, 0))

        if agentic_tool_sources and raw_did in agentic_tool_sources:
            tool_src: str | None = str(agentic_tool_sources[raw_did])
        elif raw_did in hop_discovered:
            tool_src = "hop_discovered"
        elif f_rank is not None or d_rank is not None or b_rank is not None:
            tool_src = "hop1"
        else:
            tool_src = None

        drop_stage = _classify_drop_stage(
            final_rank=fin_rank,
            hydrated_char_count=h_chars,
            has_hydrated_chunks=has_chunks,
            stage2b_rank=b2_rank,
            stage2a_rank=a_rank,
            fused_stage1_rank=f_rank,
            dense_rank=d_rank,
            bm25_rank=b_rank,
        )
        drop_counts[drop_stage] += 1
        traces.append(
            GoldDocTraceEntry(
                query_id=query_id,
                category=category,
                doc_id=raw_did,
                dense_rank=d_rank,
                dense_score=_round_opt(dense_scores.get(raw_did) if dense_scores else None),
                bm25_rank=b_rank,
                bm25_score=_round_opt(bm25_scores.get(raw_did) if bm25_scores else None),
                fused_stage1_rank=f_rank,
                stage2a_rank=a_rank,
                stage2a_score=_round_opt(stage2a_scores.get(raw_did) if stage2a_scores else None),
                stage2b_rank=b2_rank,
                stage2b_score=_round_opt(s2b_score_map.get(raw_did) if s2b_score_map else None),
                final_rank=fin_rank,
                agentic_tool_source=tool_src,
                hydrated_char_count=h_chars,
                hydrated_chunk_count=h_chunks,
                drop_stage=drop_stage,
            )
        )

    return QueryGoldTrace(
        query_id=query_id,
        category=category,
        gold_doc_ids=tuple(t.doc_id for t in traces),
        doc_traces=tuple(traces),
        drops_by_stage=dict(sorted(drop_counts.items())),
    )


def trace_from_agentic_result(
    *,
    query_id: str,
    category: str,
    gold_doc_ids: Sequence[str],
    result: Any,
) -> QueryGoldTrace:
    """Extracts stage rankings, scores, tool provenance, and chunk hydration from result."""
    return trace_query_gold_docs(
        query_id=query_id,
        category=category,
        gold_doc_ids=gold_doc_ids,
        stage_doc_rankings=getattr(result, "stage_doc_rankings", None),
        ranked_doc_ids=getattr(result, "ranked_doc_ids", None),
        chunks=getattr(result, "chunks", None),
        dense_scores=getattr(result, "dense_scores_by_doc", None),
        bm25_scores=getattr(result, "bm25_scores_by_doc", None),
        bm25_ranks=getattr(result, "bm25_ranks_by_doc", None),
        stage2a_scores=getattr(result, "stage2a_scores_by_doc", None),
        stage2b_scores=getattr(result, "stage2b_scores_by_doc", None),
        doc_scores=getattr(result, "doc_scores", None),
        agentic_tool_sources=(
            getattr(result, "tool_recovery_sources", None)
            or getattr(result, "doc_recovery_sources", None)
        ),
        hop_discovered_doc_ids=getattr(result, "hop_discovered_doc_ids", None) or (),
    )


class GoldTraceRecorder:
    """Accumulates QueryGoldTrace records and exports summary/JSONL diagnostics."""

    def __init__(self) -> None:
        self._traces: list[QueryGoldTrace] = []

    @property
    def entries(self) -> list[QueryGoldTrace]:
        """Returns recorded per-query traces."""
        return list(self._traces)

    def record_query(
        self,
        *,
        query_id: str,
        category: str,
        gold_doc_ids: Sequence[str],
        **kwargs: Any,
    ) -> QueryGoldTrace | None:
        """Records a query gold trace when gold_doc_ids is non-empty."""
        if not any(str(d).strip() for d in gold_doc_ids):
            return None
        trace = trace_query_gold_docs(
            query_id=query_id,
            category=category,
            gold_doc_ids=gold_doc_ids,
            **kwargs,
        )
        self._traces.append(trace)
        return trace

    def record_agentic_result(
        self,
        *,
        query_id: str,
        category: str,
        gold_doc_ids: Sequence[str],
        result: Any,
    ) -> QueryGoldTrace | None:
        """Records a gold trace directly from an AgenticRetrievalResult."""
        if not any(str(d).strip() for d in gold_doc_ids):
            return None
        trace = trace_from_agentic_result(
            query_id=query_id,
            category=category,
            gold_doc_ids=gold_doc_ids,
            result=result,
        )
        self._traces.append(trace)
        return trace

    def summarize(self) -> dict[str, Any]:
        """Aggregates drop-stage, tool-source, and retained-char statistics."""
        drop_counts: Counter[str] = Counter()
        tool_counts: Counter[str] = Counter()
        by_category: dict[str, Counter[str]] = {}
        retained_chars: list[int] = []
        total_gold = 0

        for qt in self._traces:
            cat_c = by_category.setdefault(qt.category, Counter())
            for dt in qt.doc_traces:
                total_gold += 1
                drop_counts[dt.drop_stage] += 1
                cat_c[dt.drop_stage] += 1
                if dt.agentic_tool_source:
                    tool_counts[dt.agentic_tool_source] += 1
                if dt.drop_stage == "retained":
                    retained_chars.append(dt.hydrated_char_count)

        return {
            "queries_traced": len(self._traces),
            "gold_docs_traced": total_gold,
            "drops_by_stage": dict(sorted(drop_counts.items())),
            "tool_sources": dict(sorted(tool_counts.items())),
            "retained_hydrated_chars_avg": (
                round(sum(retained_chars) / len(retained_chars), 1) if retained_chars else 0.0
            ),
            "by_category": {
                cat: dict(sorted(cnt.items())) for cat, cnt in sorted(by_category.items())
            },
        }

    def write_jsonl(self, output_path: Path) -> Path:
        """Writes one JSON line per traced query."""
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w", encoding="utf-8") as fh:
            for qt in self._traces:
                fh.write(json.dumps(qt.to_dict(), ensure_ascii=False) + "\n")
        return output_path

    def attach_to_report(self, report: dict[str, Any], output_path: Path) -> Path | None:
        """Writes JSONL if any queries were traced and attaches path + summary to report."""
        if not self._traces:
            return None
        written = self.write_jsonl(output_path)
        report["gold_trace_path"] = str(written)
        report["gold_trace_summary"] = self.summarize()
        return written


def parse_csv_filter(raw: str | Sequence[str] | None) -> tuple[str, ...]:
    """Parses comma-separated CLI filter strings or sequences into deduplicated tuples."""
    if raw is None:
        return ()
    items = [raw] if isinstance(raw, str) else list(raw)
    out: list[str] = []
    seen: set[str] = set()
    for item in items:
        for part in str(item).split(","):
            val = part.strip()
            if val and val not in seen:
                seen.add(val)
                out.append(val)
    return tuple(out)


def filter_bench_questions(
    questions: Sequence[T],
    *,
    categories: str | Sequence[str] | None = None,
    question_ids: str | Sequence[str] | None = None,
) -> list[T]:
    """Filters normalized ERB/MultiHop questions by category and/or question ID; fails closed."""
    cat_vals = {c.lower() for c in parse_csv_filter(categories)}
    qid_vals = set(parse_csv_filter(question_ids))
    if not cat_vals and not qid_vals:
        return list(questions)

    filtered: list[T] = []
    for item in questions:
        if isinstance(item, Mapping):
            qid = str(item.get("query_id") or item.get("question_id") or "").strip()
            cat = str(item.get("category") or item.get("question_type") or "").strip().lower()
        else:
            qid = str(
                getattr(item, "query_id", None) or getattr(item, "question_id", None) or ""
            ).strip()
            cat = (
                str(getattr(item, "category", None) or getattr(item, "question_type", None) or "")
                .strip()
                .lower()
            )
        if cat_vals and cat not in cat_vals:
            continue
        if qid_vals and qid not in qid_vals:
            continue
        filtered.append(item)

    if not filtered:
        raise ValueError(
            f"Question filter matched 0 questions (categories={sorted(cat_vals)}, "
            f"question_ids={sorted(qid_vals)})."
        )
    return filtered


def resolve_bench_domain_and_embedder(scale: str) -> tuple[str, str, str]:
    """Resolves (domain_id, embedder_model_id, vec_cache_suffix) for ERB Layer A/B."""
    domain_id = os.environ.get("SCOUT_BENCH_DOMAIN_ID", "").strip() or f"bench_redwood_{scale}"
    embed_model = (
        os.environ.get("SCOUT_BENCH_EMBEDDER_MODEL_ID", "").strip() or "google/embeddinggemma-2"
    )
    vec_suffix = (
        f"_{re.sub(r'[^a-z0-9]+', '_', embed_model.lower()).strip('_')}"
        if embed_model != "google/embeddinggemma-2"
        else ""
    )
    return domain_id, embed_model, vec_suffix
