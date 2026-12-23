"""Append-only per-benchmark run ledgers and matched-subset projections."""

from __future__ import annotations

import json
import logging
import os
import re
import subprocess
from collections.abc import Iterable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Final, Literal

from pydantic import BaseModel, ConfigDict, field_validator

logger = logging.getLogger(__name__)

BenchmarkFamily = Literal[
    "erb_512k_layer_a",
    "erb_512k_layer_b",
    "multihop_rag",
    "core_and_domain_suites",
]
EntryKind = Literal["direct_run", "matched_subset_projection"]
StageKind = Literal["layer_a", "layer_b_stage0", "layer_b_official", "e2e"]
RubricKind = Literal["retrieval", "stage0_fact", "onyx_2stage", "compact", "suite_gate"]

LEDGER_FILES: Final[dict[BenchmarkFamily, str]] = {
    "erb_512k_layer_a": "erb_512k_layer_a",
    "erb_512k_layer_b": "erb_512k_layer_b",
    "multihop_rag": "multihop_rag",
    "core_and_domain_suites": "core_and_domain_suites",
}
SPLIT_DISPLAY_ORDER: Final[dict[BenchmarkFamily, tuple[str, ...]]] = {
    "erb_512k_layer_a": ("dev50", "dev50_subset", "dev150", "dev150_subset", "test350_blind"),
    "erb_512k_layer_b": (
        "dev50",
        "dev50_subset",
        "dev50_timing15",
        "dev150",
        "dev150_subset",
        "test350_blind",
    ),
    "multihop_rag": ("mh_dev40", "mh_160_blind"),
    "core_and_domain_suites": (
        "m6_pg17",
        "wiki_10k",
        "polyglot_50repo",
        "unseen_30pr",
        "de_holdout_40",
        "m7_rslora_metal",
    ),
}
_HOST_PATH_RE: Final[re.Pattern[str]] = re.compile(r"(?:/Users/|/home/|[A-Za-z]:\\)")
_SECRET_RE: Final[re.Pattern[str]] = re.compile(
    r"(?:AIza[0-9A-Za-z_-]{10,}|ghp_[0-9A-Za-z]{10,}|github_pat_|BEGIN .*PRIVATE KEY)"
)


class BenchmarkLedgerEntry(BaseModel):
    """Single immutable benchmark run or matched-subset projection entry."""

    model_config = ConfigDict(extra="forbid")

    entry_id: str
    recorded_at_utc: str
    git_sha: str = "unknown"
    git_branch: str = "unknown"
    git_dirty: bool = False
    git_tag: str | None = None
    pr_or_mr: str | None = None
    verdict: str | None = None
    what_and_why: str | None = None
    run_tag: str
    entry_kind: EntryKind = "direct_run"
    is_blind_holdout: bool = False
    source_artifact: str

    benchmark_id: BenchmarkFamily
    split_id: str
    stage: StageKind
    rubric: RubricKind
    manifest_sha256: str | None = None
    total_queries: int | None = None
    gold_bearing_queries: int | None = None

    embedder_model: str | None = None
    reranker_config: str | None = None
    agentic_retriever: bool | None = None
    agentic_helper_model: str | None = None
    synthesis_model: str | None = None
    judge_model: str | None = None
    lora_enabled: bool | None = None
    layer_a_cache_tag: str | None = None

    r_at_5: float | None = None
    r_at_10: float | None = None
    r_at_20: float | None = None
    mrr: float | None = None
    ndcg_at_10: float | None = None
    semantic_r_at_10: float | None = None
    completeness_r_at_10: float | None = None
    project_r_at_10: float | None = None
    overall_score: float | None = None
    correctness: float | None = None
    completeness: float | None = None
    cited_doc_recall: float | None = None
    invalid_extra_docs: float | None = None
    live_syntheses: int | None = None
    fallbacks: int | None = None
    acl_leaks: int | None = None
    agentic_failures: int | None = None
    non_agentic_p50_ms: float | None = None
    agentic_p50_ms: float | None = None
    agentic_p95_ms: float | None = None
    avg_hops: float | None = None
    prompt_chars_p50: float | None = None
    prompt_tokens_p50: float | None = None
    output_tokens_p50: float | None = None
    ttft_p50_ms: float | None = None
    ttft_p95_ms: float | None = None
    synth_p50_ms: float | None = None
    synth_p95_ms: float | None = None
    prefill_tps_p50: float | None = None
    decode_tps_p50: float | None = None
    peak_metal_mb: float | None = None
    notes: str | None = None

    @field_validator("source_artifact", "notes", "pr_or_mr", "what_and_why")
    @classmethod
    def _reject_host_paths_and_secrets(cls, v: str | None) -> str | None:
        if v is None:
            return None
        if _HOST_PATH_RE.search(v) or _SECRET_RE.search(v):
            raise ValueError(f"Disallowed host path or secret pattern in ledger field: {v!r}")
        return v


def make_entry_id(
    *,
    benchmark_id: str,
    split_id: str,
    stage: str,
    rubric: str,
    run_tag: str,
    entry_kind: EntryKind,
) -> str:
    """Builds deterministic deduplication key for a benchmark ledger row."""
    return f"{benchmark_id}:{split_id}:{stage}:{rubric}:{run_tag}:{entry_kind}"


def repo_relative_artifact(path: Path | str, repo_root: Path | None = None) -> str:
    """Normalizes an artifact path to a safe repo-relative POSIX string."""
    raw = str(path).replace("\\", "/")
    root = (repo_root or Path(__file__).resolve().parents[3]).resolve()
    try:
        rel = Path(path).resolve().relative_to(root).as_posix()
        return rel
    except Exception as exc:
        logger.debug("Artifact path %s not under %s (%s)", raw, root, type(exc).__name__)
    for marker in (".cache/context_scout/", "reports/"):
        if marker in raw:
            return raw[raw.index(marker) :]
    return Path(raw).name


def get_git_provenance(repo_root: Path | None = None) -> tuple[str, str, bool]:
    """Returns (short_sha, branch_name, is_dirty) safely."""
    cwd = repo_root or Path(__file__).resolve().parents[3]
    try:
        sha = subprocess.check_output(
            ["git", "rev-parse", "--short=8", "HEAD"],
            cwd=cwd,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        branch = subprocess.check_output(
            ["git", "branch", "--show-current"], cwd=cwd, text=True, stderr=subprocess.DEVNULL
        ).strip()
        dirty = bool(
            subprocess.check_output(
                ["git", "status", "--short"], cwd=cwd, text=True, stderr=subprocess.DEVNULL
            ).strip()
        )
        return sha or "unknown", branch or "detached", dirty
    except Exception as exc:
        logger.debug("Git provenance lookup skipped (%s): %s", type(exc).__name__, exc)
        return "unknown", "unknown", False


def should_auto_record_to_ledger(
    artifact_path: Path,
    explicit_ledger_dir: Path | None = None,
    repo_root: Path | None = None,
) -> bool:
    """Blocks pytest tmp runs from writing into tracked reports/benchmarks/ unless explicit."""
    if (
        explicit_ledger_dir is not None
        or (os.environ.get("SCOUT_BENCHMARK_LEDGER_DIR") or "").strip()
    ):
        return True
    if os.environ.get("PYTEST_CURRENT_TEST"):
        return False
    root = (repo_root or Path(__file__).resolve().parents[3]).resolve()
    try:
        artifact_path.resolve().relative_to(root)
        return True
    except ValueError:
        return False


def resolve_live_run_provenance(repo_root: Path | None = None) -> dict[str, Any]:
    """Resolves git sha/branch/dirty/tag plus PR/MR, verdict, and why from git & env."""
    cwd = repo_root or Path(__file__).resolve().parents[3]
    sha, branch, dirty = get_git_provenance(cwd)
    git_tag: str | None = None
    commit_subj = ""
    try:
        exact = subprocess.check_output(
            ["git", "describe", "--tags", "--exact-match", "HEAD"],
            cwd=cwd,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        git_tag = exact or None
    except (subprocess.SubprocessError, OSError) as exc:
        logger.debug("Exact git tag lookup skipped (%s)", type(exc).__name__)
        try:
            nearest = subprocess.check_output(
                ["git", "describe", "--tags", "--abbrev=0", "HEAD"],
                cwd=cwd,
                text=True,
                stderr=subprocess.DEVNULL,
            ).strip()
            git_tag = f"{nearest}+" if nearest else None
        except (subprocess.SubprocessError, OSError) as exc2:
            logger.debug("Nearest git tag lookup skipped (%s)", type(exc2).__name__)
            git_tag = None
    try:
        commit_subj = subprocess.check_output(
            ["git", "log", "-1", "--format=%s", "HEAD"],
            cwd=cwd,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (subprocess.SubprocessError, OSError) as exc:
        logger.debug("Git commit subject lookup skipped (%s)", type(exc).__name__)
        commit_subj = ""

    env_pr = (os.environ.get("SCOUT_BENCH_PR") or "").strip()
    if env_pr:
        pr_or_mr: str | None = env_pr
    elif m := re.search(r"\(#(\d+)\)", commit_subj):
        pr_or_mr = f"PR #{m.group(1)}"
    elif branch not in ("main", "master", "unknown", "detached"):
        pr_or_mr = f"branch:{branch}"
    elif branch in ("main", "master"):
        pr_or_mr = branch
    else:
        pr_or_mr = None

    verdict = (os.environ.get("SCOUT_BENCH_VERDICT") or "").strip() or None
    env_why = (
        os.environ.get("SCOUT_BENCH_WHY") or os.environ.get("SCOUT_BENCH_NOTE") or ""
    ).strip()
    if env_why:
        what_and_why: str | None = env_why
    elif commit_subj:
        suffix = " [dirty]" if dirty else ""
        what_and_why = f"HEAD: {commit_subj}"[: 140 - len(suffix)] + suffix
    else:
        what_and_why = None
    return {
        "git_sha": sha,
        "git_branch": branch,
        "git_dirty": dirty,
        "git_tag": git_tag,
        "pr_or_mr": pr_or_mr,
        "verdict": verdict,
        "what_and_why": what_and_why,
    }


def resolve_ledger_dir(explicit_dir: Path | None = None, repo_root: Path | None = None) -> Path:
    """Resolves target ledger directory, honoring SCOUT_BENCHMARK_LEDGER_DIR."""
    if explicit_dir is not None:
        return explicit_dir
    env_dir = (os.environ.get("SCOUT_BENCHMARK_LEDGER_DIR") or "").strip()
    if env_dir:
        return Path(env_dir)
    root = repo_root or Path(__file__).resolve().parents[3]
    return root / "reports" / "benchmarks"


def _pct(values: Sequence[float], q: float) -> float | None:
    if not values:
        return None
    s = sorted(values)
    return round(float(s[int(q * (len(s) - 1))]), 2)


def _fmt(val: float | int | bool | None, *, pct: bool = False, dec: int = 2) -> str:
    if val is None:
        return "—"
    if isinstance(val, bool):
        return "yes" if val else "no"
    if isinstance(val, int):
        return f"{val}"
    if pct:
        return f"{val * 100.0:.{dec}f}%"
    return f"{val:.{dec}f}"


def load_ledger_entries(jsonl_path: Path) -> list[BenchmarkLedgerEntry]:
    """Reads all valid entries from a ledger JSONL file."""
    if not jsonl_path.is_file():
        return []
    out: list[BenchmarkLedgerEntry] = []
    for line in jsonl_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            out.append(BenchmarkLedgerEntry.model_validate_json(line))
    return out


def _esc_md(text: str | None) -> str:
    if not text:
        return "—"
    return text.replace("|", "\\|").replace("\n", " ").strip() or "—"


def _fmt_utc(iso_str: str) -> str:
    try:
        dt = datetime.fromisoformat(iso_str.replace("Z", "+00:00"))
        return dt.astimezone(UTC).strftime("%Y-%m-%d %H:%MZ")
    except ValueError:
        return iso_str[:16]


def _fmt_prov(r: BenchmarkLedgerEntry) -> str:
    sha = f"`{r.git_sha}{'*' if r.git_dirty else ''}`"
    parts = [sha]
    if r.pr_or_mr:
        parts.append(_esc_md(r.pr_or_mr))
    if r.git_tag:
        parts.append(f"`{_esc_md(r.git_tag)}`")
    return " · ".join(parts)


def _fmt_layer_a_cfg(r: BenchmarkLedgerEntry) -> str:
    rr = (
        (r.reranker_config or r.embedder_model or "—")
        .replace("BAAI/bge-reranker-v2-m3", "bge-v2-m3")
        .replace("Alibaba-NLP/gte-reranker-modernbert-base", "gte-modernbert")
        .replace("mlx-community/", "")
    )
    if r.agentic_retriever is False:
        mode = "single-shot"
    elif r.agentic_helper_model:
        helper = r.agentic_helper_model.removeprefix("mlx-community/")
        mode = f"agentic+LLM ({helper})"
    elif r.agentic_retriever:
        mode = "agentic"
    else:
        mode = ""
    return _esc_md(f"{rr} · {mode}" if mode else rr)


def render_ledger_markdown(family: BenchmarkFamily, entries: Sequence[BenchmarkLedgerEntry]) -> str:
    """Renders split-partitioned Markdown tables from append-only JSONL entries."""
    by_split: dict[str, list[BenchmarkLedgerEntry]] = {}
    for entry in entries:
        by_split.setdefault(entry.split_id, []).append(entry)

    ordered_splits = [s for s in SPLIT_DISPLAY_ORDER.get(family, ()) if s in by_split]
    for s in sorted(by_split):
        if s not in ordered_splits:
            ordered_splits.append(s)

    lines = [
        f"# Benchmark Ledger — `{family}`",
        "",
        "Append-only ledger generated from `.jsonl` runs. Each `split_id` sits in its own table "
        "so subsets (`dev50`, `dev150`, `test350_blind`) are never mixed.",
        "",
    ]
    for split_id in ordered_splits:
        rows = by_split[split_id]
        lines.append(f"## Split: `{split_id}` (`{len(rows)}` runs)")
        lines.append("")
        if family == "erb_512k_layer_a":
            lines.append(
                "| Date (UTC) | Run Tag | Kind | Git / PR / Tag | Reranker & Mode | "
                "R@5 | R@10 | R@20 | Sem R@10 | Comp R@10 | Ag P50 ms | Ag P95 ms | "
                "Fail/ACL | Verdict | What Changed & Why |"
            )
            lines.append("|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|")
            for r in rows:
                f_s = str(r.agentic_failures) if r.agentic_failures is not None else "—"
                a_s = str(r.acl_leaks) if r.acl_leaks is not None else "—"
                why = _esc_md(r.what_and_why or r.notes)
                lines.append(
                    f"| {_fmt_utc(r.recorded_at_utc)} | `{r.run_tag}` | `{r.entry_kind}` | "
                    f"{_fmt_prov(r)} | `{_fmt_layer_a_cfg(r)}` | "
                    f"{_fmt(r.r_at_5, pct=True)} | {_fmt(r.r_at_10, pct=True)} | "
                    f"{_fmt(r.r_at_20, pct=True)} | {_fmt(r.semantic_r_at_10, pct=True)} | "
                    f"{_fmt(r.completeness_r_at_10, pct=True)} | {_fmt(r.agentic_p50_ms, dec=1)} | "
                    f"{_fmt(r.agentic_p95_ms, dec=1)} | {f_s} / {a_s} | "
                    f"`{_esc_md(r.verdict)}` | {why} |"
                )
        elif family == "erb_512k_layer_b":
            lines.append(
                "| Date (UTC) | Run Tag | Kind | Git / PR / Tag | LA Cache | Rubric | "
                "Synth / Judge | Overall | Corr | Comp | Doc Rec | Extra | "
                "Chars P50 | TTFT s | Synth s | FB | Verdict | What Changed & Why |"
            )
            lines.append(
                "|---|---|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|"
            )
            for r in rows:
                sj = f"{r.synthesis_model or '—'} / {r.judge_model or 'stage0'}"
                ttft_s = _fmt(r.ttft_p50_ms / 1000.0 if r.ttft_p50_ms else None, dec=2)
                syn_s = _fmt(r.synth_p50_ms / 1000.0 if r.synth_p50_ms else None, dec=2)
                ch_p50 = f"{round(r.prompt_chars_p50):,}" if r.prompt_chars_p50 else "—"
                la_c = f"`{_esc_md(r.layer_a_cache_tag)}`" if r.layer_a_cache_tag else "—"
                why = _esc_md(r.what_and_why or r.notes)
                lines.append(
                    f"| {_fmt_utc(r.recorded_at_utc)} | `{r.run_tag}` | `{r.entry_kind}` | "
                    f"{_fmt_prov(r)} | {la_c} | `{r.rubric}` | `{_esc_md(sj)}` | "
                    f"{_fmt(r.overall_score, pct=True)} | {_fmt(r.correctness, pct=True)} | "
                    f"{_fmt(r.completeness, pct=True)} | {_fmt(r.cited_doc_recall, pct=True)} | "
                    f"{_fmt(r.invalid_extra_docs, dec=3)} | {ch_p50} | {ttft_s} | {syn_s} | "
                    f"{_fmt(r.fallbacks)} | `{_esc_md(r.verdict)}` | {why} |"
                )
        elif family == "multihop_rag":
            lines.append(
                "| Date (UTC) | Run Tag | Git / PR / Tag | Rubric | Synth / Judge | "
                "R@10 | R@20 | Overall | Corr | Comp | Doc Rec | Extra | FB/ACL | "
                "Verdict | What Changed & Why |"
            )
            lines.append("|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|")
            for r in rows:
                sj = f"{r.synthesis_model or '—'} / {r.judge_model or '—'}"
                fb_s = str(r.fallbacks) if r.fallbacks is not None else "—"
                ac_s = str(r.acl_leaks) if r.acl_leaks is not None else "—"
                why = _esc_md(r.what_and_why or r.notes)
                lines.append(
                    f"| {_fmt_utc(r.recorded_at_utc)} | `{r.run_tag}` | {_fmt_prov(r)} | "
                    f"`{r.rubric}` | `{_esc_md(sj)}` | {_fmt(r.r_at_10, pct=True)} | "
                    f"{_fmt(r.r_at_20, pct=True)} | {_fmt(r.overall_score, pct=True)} | "
                    f"{_fmt(r.correctness, pct=True)} | {_fmt(r.completeness, pct=True)} | "
                    f"{_fmt(r.cited_doc_recall, pct=True)} | "
                    f"{_fmt(r.invalid_extra_docs, dec=3)} | {fb_s} / {ac_s} | "
                    f"`{_esc_md(r.verdict)}` | {why} |"
                )
        else:
            lines.append(
                "| Date (UTC) | Run Tag | Git / PR / Tag | Stage | Verdict | "
                "Key Metrics & What/Why | Source Artifact |"
            )
            lines.append("|---|---|---|---|---|---|---|")
            for r in rows:
                why = _esc_md(r.what_and_why or r.notes)
                lines.append(
                    f"| {_fmt_utc(r.recorded_at_utc)} | `{r.run_tag}` | {_fmt_prov(r)} | "
                    f"`{r.stage}` | `{_esc_md(r.verdict)}` | {why} | `{r.source_artifact}` |"
                )
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def render_ledger_index_markdown(ledger_dir: Path) -> str:
    """Writes reports/benchmarks/README.md summarizing all 4 ledger files."""
    lines = [
        "# Enterprise Context Scout — Benchmark Ledgers",
        "",
        "Append-only JSONL + split-partitioned Markdown ledgers. Runners auto-append after "
        "evaluations so subset comparisons (`dev50`, `dev50_timing15`, `dev150`) stay clean.",
        "",
        "| Ledger | Scope | Files |",
        "|---|---|---|",
    ]
    for fam in LEDGER_FILES:
        entries = load_ledger_entries(ledger_dir / f"{fam}.jsonl")
        lines.append(
            f"| `{fam}` | `{len(entries)}` recorded entries | "
            f"[`{fam}.md`](./{fam}.md), [`{fam}.jsonl`](./{fam}.jsonl) |"
        )
    lines.append("")
    return "\n".join(lines)


def append_ledger_entries(
    family: BenchmarkFamily,
    new_entries: Iterable[BenchmarkLedgerEntry],
    *,
    ledger_dir: Path | None = None,
) -> Path:
    """Idempotently appends/updates entries in `<family>.jsonl` and regenerates `<family>.md`."""
    target_dir = resolve_ledger_dir(ledger_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = target_dir / f"{family}.jsonl"
    md_path = target_dir / f"{family}.md"

    existing = load_ledger_entries(jsonl_path)
    merged: dict[str, BenchmarkLedgerEntry] = {e.entry_id: e for e in existing}
    for entry in new_entries:
        prior = merged.get(entry.entry_id)
        if prior is not None and (
            prior.git_sha != entry.git_sha or prior.recorded_at_utc != entry.recorded_at_utc
        ):
            raise ValueError(
                f"entry_id {entry.entry_id!r} already recorded by a different run "
                f"(git_sha/recorded_at_utc differ); use a distinct run_tag"
            )
        merged[entry.entry_id] = entry

    ordered = sorted(merged.values(), key=lambda e: (e.recorded_at_utc, e.entry_id))
    jsonl_path.write_text(
        "".join(e.model_dump_json() + "\n" for e in ordered),
        encoding="utf-8",
    )
    md_path.write_text(render_ledger_markdown(family, ordered), encoding="utf-8")
    (target_dir / "README.md").write_text(
        render_ledger_index_markdown(target_dir), encoding="utf-8"
    )
    return jsonl_path


def project_erb_layer_a_dev50(
    *,
    chunks_jsonl: Path,
    questions_by_id: Mapping[str, Any],
    dev50_ids: Sequence[str],
    run_tag: str,
    git_sha: str,
    git_branch: str,
    git_dirty: bool,
    recorded_at_utc: str,
    git_tag: str | None = None,
    pr_or_mr: str | None = None,
    verdict: str | None = None,
    what_and_why: str | None = None,
    manifest_sha256: str | None = None,
    reranker_config: str | None = None,
    agentic_helper_model: str | None = None,
    repo_root: Path | None = None,
) -> BenchmarkLedgerEntry | None:
    """Slices a Dev-150 Layer A chunk cache to the locked 50-query Dev-50 subset."""
    if not chunks_jsonl.is_file() or not dev50_ids:
        return None
    by_qid = {
        str(rec["query_id"]): rec
        for rec in (
            json.loads(ln) for ln in chunks_jsonl.read_text(encoding="utf-8").splitlines() if ln
        )
    }
    dev50_set = set(dev50_ids)
    r5, r10, r20, sem10, comp10, proj10 = [], [], [], [], [], []
    for qid in dev50_set:
        rec = by_qid.get(qid)
        q = questions_by_id.get(qid)
        golds = set(getattr(q, "gold_doc_ids", ()) or ())
        if rec is None or not golds:
            continue
        ranked = [str(d) for d in (rec.get("ranked_doc_ids") or ())]
        v5 = len(golds & set(ranked[:5])) / len(golds)
        v10 = len(golds & set(ranked[:10])) / len(golds)
        v20 = len(golds & set(ranked[:20])) / len(golds)
        r5.append(v5)
        r10.append(v10)
        r20.append(v20)
        cat = str(getattr(q, "category", "") or "")
        if cat == "semantic":
            sem10.append(v10)
        elif cat == "completeness":
            comp10.append(v10)
        elif cat == "project_related":
            proj10.append(v10)
    if not r10:
        return None
    return BenchmarkLedgerEntry(
        entry_id=make_entry_id(
            benchmark_id="erb_512k_layer_a",
            split_id="dev50",
            stage="layer_a",
            rubric="retrieval",
            run_tag=run_tag,
            entry_kind="matched_subset_projection",
        ),
        recorded_at_utc=recorded_at_utc,
        git_sha=git_sha,
        git_branch=git_branch,
        git_dirty=git_dirty,
        git_tag=git_tag,
        pr_or_mr=pr_or_mr,
        verdict=verdict,
        what_and_why=what_and_why,
        run_tag=run_tag,
        entry_kind="matched_subset_projection",
        source_artifact=repo_relative_artifact(chunks_jsonl, repo_root),
        benchmark_id="erb_512k_layer_a",
        split_id="dev50",
        stage="layer_a",
        rubric="retrieval",
        manifest_sha256=manifest_sha256,
        total_queries=len(dev50_set),
        gold_bearing_queries=len(r10),
        embedder_model="google/embeddinggemma-2",
        reranker_config=reranker_config,
        agentic_retriever=True,
        agentic_helper_model=agentic_helper_model,
        r_at_5=round(sum(r5) / len(r5), 6),
        r_at_10=round(sum(r10) / len(r10), 6),
        r_at_20=round(sum(r20) / len(r20), 6),
        semantic_r_at_10=round(sum(sem10) / len(sem10), 6) if sem10 else None,
        completeness_r_at_10=round(sum(comp10) / len(comp10), 6) if comp10 else None,
        project_r_at_10=round(sum(proj10) / len(proj10), 6) if proj10 else None,
        notes=f"Matched {len(r10)} gold Dev-50 queries sliced from Dev-150 {run_tag}",
    )


def project_erb_layer_b_subsets(
    *,
    generations_jsonl: Path,
    run_tag: str,
    git_sha: str,
    git_branch: str,
    git_dirty: bool,
    recorded_at_utc: str,
    synthesis_model: str | None,
    git_tag: str | None = None,
    pr_or_mr: str | None = None,
    verdict: str | None = None,
    what_and_why: str | None = None,
    layer_a_cache_tag: str | None = None,
    dev50_ids: Sequence[str] = (),
    timing15_ids: Sequence[str] = (),
    include_dev50_projection: bool = False,
    repo_root: Path | None = None,
) -> list[BenchmarkLedgerEntry]:
    """Projects Stage-0 accuracy on Dev-50 and matched 15-query timing from generations JSONL."""
    if not generations_jsonl.is_file():
        return []
    rows = {
        str(r["query_id"]): r
        for r in (
            json.loads(ln)
            for ln in generations_jsonl.read_text(encoding="utf-8").splitlines()
            if ln
        )
    }
    entries: list[BenchmarkLedgerEntry] = []
    if include_dev50_projection and dev50_ids and set(dev50_ids).issubset(rows):
        sub = [rows[qid] for qid in dev50_ids]
        n = len(sub)
        entries.append(
            BenchmarkLedgerEntry(
                entry_id=make_entry_id(
                    benchmark_id="erb_512k_layer_b",
                    split_id="dev50",
                    stage="layer_b_stage0",
                    rubric="stage0_fact",
                    run_tag=run_tag,
                    entry_kind="matched_subset_projection",
                ),
                recorded_at_utc=recorded_at_utc,
                git_sha=git_sha,
                git_branch=git_branch,
                git_dirty=git_dirty,
                run_tag=run_tag,
                entry_kind="matched_subset_projection",
                source_artifact=repo_relative_artifact(generations_jsonl, repo_root),
                benchmark_id="erb_512k_layer_b",
                split_id="dev50",
                stage="layer_b_stage0",
                rubric="stage0_fact",
                total_queries=n,
                synthesis_model=synthesis_model,
                layer_a_cache_tag=layer_a_cache_tag,
                overall_score=round(
                    sum(float(r["answer_correct"]) * float(r["completeness"]) for r in sub) / n, 6
                ),
                correctness=round(sum(int(r["answer_correct"]) for r in sub) / n, 6),
                completeness=round(sum(float(r["completeness"]) for r in sub) / n, 6),
                fallbacks=sum(1 for r in sub if "fallback" in str(r.get("synthesis_mode", ""))),
                notes=f"Matched Dev-50 ({n}q) sliced from Dev-150 {run_tag}",
            )
        )
    if timing15_ids and set(timing15_ids).issubset(rows):
        sub15 = [rows[qid] for qid in timing15_ids if float(rows[qid].get("ttft_ms") or 0) > 0]
        if len(sub15) == len(timing15_ids):
            n15 = len(sub15)
            entries.append(
                BenchmarkLedgerEntry(
                    entry_id=make_entry_id(
                        benchmark_id="erb_512k_layer_b",
                        split_id="dev50_timing15",
                        stage="layer_b_stage0",
                        rubric="stage0_fact",
                        run_tag=run_tag,
                        entry_kind="matched_subset_projection",
                    ),
                    recorded_at_utc=recorded_at_utc,
                    git_sha=git_sha,
                    git_branch=git_branch,
                    git_dirty=git_dirty,
                    run_tag=run_tag,
                    entry_kind="matched_subset_projection",
                    source_artifact=repo_relative_artifact(generations_jsonl, repo_root),
                    benchmark_id="erb_512k_layer_b",
                    split_id="dev50_timing15",
                    stage="layer_b_stage0",
                    rubric="stage0_fact",
                    total_queries=n15,
                    synthesis_model=synthesis_model,
                    layer_a_cache_tag=layer_a_cache_tag,
                    overall_score=round(
                        sum(float(r["answer_correct"]) * float(r["completeness"]) for r in sub15)
                        / n15,
                        6,
                    ),
                    correctness=round(sum(int(r["answer_correct"]) for r in sub15) / n15, 6),
                    completeness=round(sum(float(r["completeness"]) for r in sub15) / n15, 6),
                    prompt_chars_p50=_pct([float(r["prompt_chars"]) for r in sub15], 0.5),
                    prompt_tokens_p50=_pct([float(r["prompt_tokens"]) for r in sub15], 0.5),
                    output_tokens_p50=_pct([float(r["output_tokens"]) for r in sub15], 0.5),
                    ttft_p50_ms=_pct([float(r["ttft_ms"]) for r in sub15], 0.5),
                    ttft_p95_ms=_pct([float(r["ttft_ms"]) for r in sub15], 0.95),
                    synth_p50_ms=_pct([float(r["synthesis_total_ms"]) for r in sub15], 0.5),
                    synth_p95_ms=_pct([float(r["synthesis_total_ms"]) for r in sub15], 0.95),
                    prefill_tps_p50=_pct([float(r["prefill_tps"]) for r in sub15], 0.5),
                    decode_tps_p50=_pct([float(r["decode_tps"]) for r in sub15], 0.5),
                    peak_metal_mb=max(float(r.get("peak_metal_mb") or 0.0) for r in sub15),
                    notes=f"Matched {n15}q timing_anchor_15 slice",
                )
            )
    return entries


def record_erb_layer_a_run(
    *,
    report: Mapping[str, Any],
    report_path: Path,
    cache_dir: Path,
    questions_by_id: Mapping[str, Any] | None = None,
    ledger_dir: Path | None = None,
) -> None:
    """Auto-appends an EnterpriseRAG-Bench Layer A run (and Dev-50 slice if Dev-150)."""
    if not should_auto_record_to_ledger(report_path, ledger_dir):
        return
    scale = str(report.get("scale") or "")
    split = str(report.get("split") or "")
    subset = str(report.get("subset") or "full")
    if scale != "512k":
        return
    ov = report.get("overall") or {}
    total_q = ov.get("total_queries")
    is_filtered = bool(report.get("is_filtered_subset")) or (
        total_q is not None and int(total_q) not in {50, 150, 350}
    )
    if split == "test":
        split_id = "test350_blind"
    elif subset == "dev50":
        split_id = "dev50_subset" if is_filtered else "dev50"
    else:
        split_id = "dev150_subset" if is_filtered else "dev150"
    run_tag = str(report.get("run_tag") or report_path.stem)
    prov = resolve_live_run_provenance()
    now_utc = datetime.now(UTC).isoformat()
    cats = report.get("by_category") or {}
    fail = report.get("agentic_failure_counts") or {}
    entry = BenchmarkLedgerEntry(
        entry_id=make_entry_id(
            benchmark_id="erb_512k_layer_a",
            split_id=split_id,
            stage="layer_a",
            rubric="retrieval",
            run_tag=run_tag,
            entry_kind="direct_run",
        ),
        recorded_at_utc=now_utc,
        git_sha=prov["git_sha"],
        git_branch=prov["git_branch"],
        git_dirty=prov["git_dirty"],
        git_tag=prov["git_tag"],
        pr_or_mr=prov["pr_or_mr"],
        verdict=prov["verdict"],
        what_and_why=prov["what_and_why"],
        run_tag=run_tag,
        entry_kind="direct_run",
        is_blind_holdout=(split_id == "test350_blind"),
        source_artifact=repo_relative_artifact(report_path),
        benchmark_id="erb_512k_layer_a",
        split_id=split_id,
        stage="layer_a",
        rubric="retrieval",
        manifest_sha256=report.get("manifest_sha256"),
        total_queries=ov.get("total_queries"),
        gold_bearing_queries=ov.get("gold_bearing_queries"),
        embedder_model="google/embeddinggemma-2",
        reranker_config=str(report.get("reranker_model_id") or "").strip()
        or os.environ.get("SCOUT_RERANKER_STAGE2_MODEL_ID")
        or os.environ.get("SCOUT_RERANKER_STAGE1_MODEL_ID")
        or os.environ.get("SCOUT_RERANKER_MODEL_ID")
        or "BAAI/bge-reranker-v2-m3",
        agentic_retriever=bool(report.get("use_agentic_retriever")),
        agentic_helper_model=os.environ.get("SCOUT_BENCH_HELPER_MODEL_ID") or None,
        r_at_5=ov.get("doc_recall_at_5"),
        r_at_10=ov.get("doc_recall_at_10"),
        r_at_20=ov.get("doc_recall_at_20"),
        mrr=ov.get("mrr"),
        ndcg_at_10=ov.get("ndcg_at_10"),
        semantic_r_at_10=(cats.get("semantic") or {}).get("doc_recall_at_10"),
        completeness_r_at_10=(cats.get("completeness") or {}).get("doc_recall_at_10"),
        project_r_at_10=(cats.get("project_related") or {}).get("doc_recall_at_10"),
        invalid_extra_docs=ov.get("invalid_extra_docs_avg"),
        acl_leaks=ov.get("cross_tenant_or_acl_leaks"),
        agentic_failures=fail.get("total_failures"),
        non_agentic_p50_ms=report.get("latency_p50_ms"),
        agentic_p50_ms=report.get("agentic_latency_p50_ms"),
        agentic_p95_ms=report.get("agentic_latency_p95_ms"),
        avg_hops=report.get("agentic_avg_hops"),
    )
    to_write = [entry]
    m50_p = cache_dir / "split_manifest_erb_dev50.json"
    chunks_raw = report.get("layer_a_cache_path")
    if split_id == "dev150" and m50_p.is_file() and chunks_raw and questions_by_id:
        dev50_ids = json.loads(m50_p.read_text(encoding="utf-8")).get("selected_ids") or []
        proj = project_erb_layer_a_dev50(
            chunks_jsonl=Path(str(chunks_raw)),
            questions_by_id=questions_by_id,
            dev50_ids=dev50_ids,
            run_tag=run_tag,
            git_sha=prov["git_sha"],
            git_branch=prov["git_branch"],
            git_dirty=prov["git_dirty"],
            git_tag=prov["git_tag"],
            pr_or_mr=prov["pr_or_mr"],
            verdict=prov["verdict"],
            what_and_why=prov["what_and_why"],
            recorded_at_utc=now_utc,
            manifest_sha256=report.get("manifest_sha256"),
            reranker_config=entry.reranker_config,
            agentic_helper_model=entry.agentic_helper_model,
        )
        if proj is not None:
            to_write.append(proj)
    append_ledger_entries("erb_512k_layer_a", to_write, ledger_dir=ledger_dir)


def record_erb_layer_b_stage0_run(
    *,
    summary: Mapping[str, Any],
    summary_path: Path,
    generations_jsonl: Path,
    rows_out: Sequence[Mapping[str, Any]],
    run_tag: str | None,
    cache_dir: Path,
    ledger_dir: Path | None = None,
) -> None:
    """Auto-appends a Layer B Stage-0 run plus dev50 / dev50_timing15 projections."""
    if not should_auto_record_to_ledger(summary_path, ledger_dir):
        return
    scale = str(summary.get("scale") or "")
    split = str(summary.get("split") or "")
    subset = str(summary.get("subset") or "full")
    if scale != "512k":
        return
    q_eval = summary.get("queries_evaluated")
    is_filtered = bool(summary.get("is_filtered_subset")) or (
        q_eval is not None and int(q_eval) not in {50, 150, 350}
    )
    if split == "test":
        split_id = "test350_blind"
    elif subset == "dev50":
        split_id = "dev50_subset" if is_filtered else "dev50"
    else:
        split_id = "dev150_subset" if is_filtered else "dev150"
    tag = run_tag or summary_path.stem
    prov = resolve_live_run_provenance()
    now_utc = datetime.now(UTC).isoformat()
    live_rows = [r for r in rows_out if float(r.get("ttft_ms") or 0) > 0]
    synth_model = next((str(r.get("model_id")) for r in live_rows if r.get("model_id")), None)
    entry = BenchmarkLedgerEntry(
        entry_id=make_entry_id(
            benchmark_id="erb_512k_layer_b",
            split_id=split_id,
            stage="layer_b_stage0",
            rubric="stage0_fact",
            run_tag=tag,
            entry_kind="direct_run",
        ),
        recorded_at_utc=now_utc,
        git_sha=prov["git_sha"],
        git_branch=prov["git_branch"],
        git_dirty=prov["git_dirty"],
        git_tag=prov["git_tag"],
        pr_or_mr=prov["pr_or_mr"],
        verdict=prov["verdict"],
        what_and_why=prov["what_and_why"],
        run_tag=tag,
        entry_kind="direct_run",
        is_blind_holdout=(split_id == "test350_blind"),
        source_artifact=repo_relative_artifact(summary_path),
        benchmark_id="erb_512k_layer_b",
        split_id=split_id,
        stage="layer_b_stage0",
        rubric="stage0_fact",
        total_queries=summary.get("queries_evaluated"),
        synthesis_model=synth_model,
        lora_enabled=bool(summary.get("lora_enabled", False)),
        layer_a_cache_tag=summary.get("layer_a_cache_tag"),
        overall_score=summary.get("overall_score"),
        correctness=summary.get("answer_correctness"),
        completeness=summary.get("answer_completeness"),
        live_syntheses=summary.get("live_mlx_syntheses"),
        fallbacks=sum(1 for r in rows_out if "fallback" in str(r.get("synthesis_mode", ""))),
        prompt_chars_p50=_pct([float(r["prompt_chars"]) for r in live_rows], 0.5),
        prompt_tokens_p50=_pct([float(r["prompt_tokens"]) for r in live_rows], 0.5),
        output_tokens_p50=_pct([float(r["output_tokens"]) for r in live_rows], 0.5),
        ttft_p50_ms=_pct([float(r["ttft_ms"]) for r in live_rows], 0.5),
        ttft_p95_ms=_pct([float(r["ttft_ms"]) for r in live_rows], 0.95),
        synth_p50_ms=_pct([float(r["synthesis_total_ms"]) for r in live_rows], 0.5),
        synth_p95_ms=_pct([float(r["synthesis_total_ms"]) for r in live_rows], 0.95),
        prefill_tps_p50=_pct([float(r["prefill_tps"]) for r in live_rows], 0.5),
        decode_tps_p50=_pct([float(r["decode_tps"]) for r in live_rows], 0.5),
        peak_metal_mb=max((float(r.get("peak_metal_mb") or 0) for r in live_rows), default=None),
    )
    m50_p = cache_dir / "split_manifest_erb_dev50.json"
    t15_p = (
        cache_dir / "reports" / "layer_b_generations_512k_dev_dev50_timing_anchor_15_qwen38.jsonl"
    )
    dev50_ids = (
        json.loads(m50_p.read_text(encoding="utf-8")).get("selected_ids") or []
        if m50_p.is_file()
        else []
    )
    t15_ids = (
        [
            str(json.loads(ln)["query_id"])
            for ln in t15_p.read_text(encoding="utf-8").splitlines()
            if ln
        ]
        if t15_p.is_file()
        else []
    )
    projs = project_erb_layer_b_subsets(
        generations_jsonl=generations_jsonl,
        run_tag=tag,
        git_sha=prov["git_sha"],
        git_branch=prov["git_branch"],
        git_dirty=prov["git_dirty"],
        git_tag=prov["git_tag"],
        pr_or_mr=prov["pr_or_mr"],
        verdict=prov["verdict"],
        what_and_why=prov["what_and_why"],
        recorded_at_utc=now_utc,
        synthesis_model=synth_model,
        layer_a_cache_tag=summary.get("layer_a_cache_tag"),
        dev50_ids=dev50_ids,
        timing15_ids=t15_ids,
        include_dev50_projection=(split_id == "dev150"),
    )
    append_ledger_entries("erb_512k_layer_b", [entry, *projs], ledger_dir=ledger_dir)


def record_erb_official_eval_run(
    *,
    result: Mapping[str, Any],
    output_path: Path,
    answers_path: Path,
    rubric: RubricKind,
    judge_model: str | None,
    ledger_dir: Path | None = None,
) -> None:
    """Auto-appends an official cross-family judge result (onyx_2stage or compact)."""
    if not should_auto_record_to_ledger(output_path, ledger_dir):
        return
    ov = result.get("overall") or {}
    n = int(ov.get("count") or ov.get("questions_scored") or 0)
    out_name = output_path.name.lower()
    ans_name = answers_path.name.lower()
    if (
        "test350" in out_name
        or "test350" in ans_name
        or "_test_" in out_name
        or "_test_" in ans_name
        or "512k_test" in out_name
        or "512k_test" in ans_name
        or n >= 300
    ):
        split_id = "test350_blind"
    elif "dev50" in out_name or "dev50" in ans_name or n == 50:
        split_id = "dev50"
    else:
        split_id = "dev150"
    prov = resolve_live_run_provenance()
    run_tag = output_path.stem.removeprefix("official_eval_v2_").removeprefix("official_")
    target_dir = resolve_ledger_dir(ledger_dir)
    existing_lb = load_ledger_entries(target_dir / "erb_512k_layer_b.jsonl")
    cand_tag = (
        answers_path.stem.removeprefix("answers_512k_dev_dev50_")
        .removeprefix("answers_512k_dev_")
        .removeprefix("answers_512k_test_")
    )
    comp = next(
        (
            e
            for e in existing_lb
            if e.entry_kind == "direct_run"
            and e.stage == "layer_b_stage0"
            and e.run_tag == cand_tag
        ),
        None,
    )
    synthesis_model = (
        comp.synthesis_model
        if comp and comp.synthesis_model
        else ("mlx-community/Qwen3.8-27B-4bit" if "qwen38" in cand_tag else None)
    )
    layer_a_cache_tag = comp.layer_a_cache_tag if comp else None
    recorded_at_utc = datetime.now(UTC).isoformat()
    entry = BenchmarkLedgerEntry(
        entry_id=make_entry_id(
            benchmark_id="erb_512k_layer_b",
            split_id=split_id,
            stage="layer_b_official",
            rubric=rubric,
            run_tag=run_tag,
            entry_kind="direct_run",
        ),
        recorded_at_utc=recorded_at_utc,
        git_sha=prov["git_sha"],
        git_branch=prov["git_branch"],
        git_dirty=prov["git_dirty"],
        git_tag=prov["git_tag"],
        pr_or_mr=prov["pr_or_mr"],
        verdict=prov["verdict"],
        what_and_why=prov["what_and_why"],
        run_tag=run_tag,
        entry_kind="direct_run",
        is_blind_holdout=(split_id == "test350_blind"),
        source_artifact=repo_relative_artifact(output_path),
        benchmark_id="erb_512k_layer_b",
        split_id=split_id,
        stage="layer_b_official",
        rubric=rubric,
        total_queries=n or None,
        synthesis_model=synthesis_model,
        judge_model=judge_model,
        layer_a_cache_tag=layer_a_cache_tag,
        overall_score=ov.get("overall_score"),
        correctness=ov.get("correctness")
        if ov.get("correctness") is not None
        else ov.get("answer_correctness"),
        completeness=ov.get("completeness")
        if ov.get("completeness") is not None
        else ov.get("answer_completeness"),
        cited_doc_recall=ov.get("doc_recall"),
        invalid_extra_docs=ov.get("invalid_extra_docs_avg"),
        notes=f"Answers: {repo_relative_artifact(answers_path)}",
    )
    to_append = [entry]
    if split_id == "dev150" and len(answers_path.parents) > 1:
        m50_path = answers_path.parents[1] / "split_manifest_erb_dev50.json"
        if m50_path.is_file():
            dev50_ids = set(
                json.loads(m50_path.read_text(encoding="utf-8")).get("selected_ids") or ()
            )
            pq_50 = [
                x for x in (result.get("per_question") or ()) if x.get("question_id") in dev50_ids
            ]
            if dev50_ids and len(pq_50) == len(dev50_ids):
                n50 = len(pq_50)
                rec50 = [float(x["doc_recall"]) for x in pq_50 if x.get("doc_recall") is not None]
                ex50 = [
                    float(x["invalid_extra_docs"])
                    for x in pq_50
                    if x.get("invalid_extra_docs") is not None
                ]
                to_append.append(
                    BenchmarkLedgerEntry(
                        entry_id=make_entry_id(
                            benchmark_id="erb_512k_layer_b",
                            split_id="dev50",
                            stage="layer_b_official",
                            rubric=rubric,
                            run_tag=run_tag,
                            entry_kind="matched_subset_projection",
                        ),
                        recorded_at_utc=recorded_at_utc,
                        git_sha=prov["git_sha"],
                        git_branch=prov["git_branch"],
                        git_dirty=prov["git_dirty"],
                        git_tag=prov["git_tag"],
                        pr_or_mr=prov["pr_or_mr"],
                        verdict=prov["verdict"],
                        what_and_why=prov["what_and_why"],
                        run_tag=run_tag,
                        entry_kind="matched_subset_projection",
                        is_blind_holdout=False,
                        source_artifact=repo_relative_artifact(output_path),
                        benchmark_id="erb_512k_layer_b",
                        split_id="dev50",
                        stage="layer_b_official",
                        rubric=rubric,
                        total_queries=n50,
                        synthesis_model=synthesis_model,
                        judge_model=judge_model,
                        layer_a_cache_tag=layer_a_cache_tag,
                        overall_score=round(sum(float(x["overall"]) for x in pq_50) / n50, 6),
                        correctness=round(sum(int(x["correctness"]) for x in pq_50) / n50, 6),
                        completeness=round(sum(float(x["completeness"]) for x in pq_50) / n50, 6),
                        cited_doc_recall=(round(sum(rec50) / len(rec50), 6) if rec50 else None),
                        invalid_extra_docs=(round(sum(ex50) / len(ex50), 6) if ex50 else None),
                        notes=f"Matched Dev-50 ({n50}q) sliced from Dev-150 {run_tag}",
                    )
                )
    append_ledger_entries("erb_512k_layer_b", to_append, ledger_dir=ledger_dir)


def record_multihop_run(
    *,
    summary: Mapping[str, Any],
    run_tag: str,
    reports_dir: Path,
    ledger_dir: Path | None = None,
) -> None:
    """Auto-appends MultiHopRAG runs (mh_dev40 or mh_160_blind)."""
    if not should_auto_record_to_ledger(reports_dir, ledger_dir):
        return
    subset = str(summary.get("subset") or "")
    ov0 = summary.get("official_eval") or summary.get("official_eval_compact") or {}
    n0 = int(ov0.get("count") or ov0.get("questions_scored") or 0)
    split_id = "mh_160_blind" if (subset in {"holdout_160", "full"} or n0 >= 100) else "mh_dev40"
    prov = resolve_live_run_provenance()
    now_utc = datetime.now(UTC).isoformat()
    la = summary.get("layer_a") or {}
    la_ov = la.get("overall") or {}
    to_write: list[BenchmarkLedgerEntry] = []
    rubric_pairs: tuple[tuple[RubricKind, str, str], ...] = (
        ("onyx_2stage", "official_eval", f"multihop_{run_tag}_official_eval.json"),
        ("compact", "official_eval_compact", f"multihop_{run_tag}_official_eval_compact.json"),
    )
    for rubric_key, field_name, eval_fname in rubric_pairs:
        ov = summary.get(field_name) or {}
        if not ov:
            continue
        to_write.append(
            BenchmarkLedgerEntry(
                entry_id=make_entry_id(
                    benchmark_id="multihop_rag",
                    split_id=split_id,
                    stage="e2e",
                    rubric=rubric_key,
                    run_tag=run_tag,
                    entry_kind="direct_run",
                ),
                recorded_at_utc=now_utc,
                git_sha=prov["git_sha"],
                git_branch=prov["git_branch"],
                git_dirty=prov["git_dirty"],
                git_tag=prov["git_tag"],
                pr_or_mr=prov["pr_or_mr"],
                verdict=prov["verdict"],
                what_and_why=prov["what_and_why"],
                run_tag=run_tag,
                entry_kind="direct_run",
                is_blind_holdout=(split_id == "mh_160_blind"),
                source_artifact=repo_relative_artifact(reports_dir / eval_fname),
                benchmark_id="multihop_rag",
                split_id=split_id,
                stage="e2e",
                rubric=rubric_key,
                total_queries=(ov.get("count") or ov.get("questions_scored")),
                synthesis_model=summary.get("base_model_id"),
                judge_model=summary.get("judge_model_id"),
                lora_enabled=bool(summary.get("lora_enabled", False)),
                r_at_10=la_ov.get("doc_recall_at_10"),
                r_at_20=la_ov.get("doc_recall_at_20"),
                overall_score=ov.get("overall_score"),
                correctness=ov.get("correctness")
                if ov.get("correctness") is not None
                else ov.get("answer_correctness"),
                completeness=ov.get("completeness")
                if ov.get("completeness") is not None
                else ov.get("answer_completeness"),
                cited_doc_recall=ov.get("doc_recall"),
                invalid_extra_docs=ov.get("invalid_extra_docs_avg"),
                acl_leaks=la_ov.get("cross_tenant_or_acl_leaks"),
                fallbacks=ov.get("extractive_fallbacks"),
            )
        )
    if to_write:
        append_ledger_entries("multihop_rag", to_write, ledger_dir=ledger_dir)
