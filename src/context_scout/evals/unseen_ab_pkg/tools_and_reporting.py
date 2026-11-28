"""Benchmark DTOs, metrics, repo tools, shared LLM backend, and Markdown formatter."""

from __future__ import annotations

import logging
import os
import re
import subprocess
import time
from pathlib import Path
from typing import Any, Final, Literal

from pydantic import BaseModel, ConfigDict, Field

logger = logging.getLogger(__name__)

# Verified October 2026 Gemini 3.8 Flash pricing ($0.75 / 1M input, $3.75 / 1M output)
GEMINI_FLASH_INPUT_USD_PER_1M: Final[float] = 0.75
GEMINI_FLASH_OUTPUT_USD_PER_1M: Final[float] = 3.75
MAX_BENCHMARK_BUDGET_USD: Final[float] = 3.00
MAX_TOOL_OUTPUT_CHARS: Final[int] = 14000
MAX_ARM_A_TURNS: Final[int] = 6


class ToolCallTrace(BaseModel):
    """Per-turn tool call and token accounting trace in Arm A or Arm B."""

    model_config = ConfigDict(extra="forbid")

    turn_index: int = Field(..., ge=1)
    tool_name: Literal[
        "list_repo_files",
        "grep_repo",
        "read_file_lines",
        "submit_localization",
        "one_shot_context_pack_execution",
    ]
    tool_args: dict[str, Any] = Field(default_factory=dict)
    tool_output_chars: int = Field(default=0, ge=0)
    prompt_tokens: int = Field(..., ge=0)
    completion_tokens: int = Field(..., ge=0)
    latency_ms: float = Field(..., ge=0.0)


class ArmExecutionResult(BaseModel):
    """Measured metrics for a single task under either Arm A or Arm B."""

    model_config = ConfigDict(extra="forbid")

    arm: Literal["A_direct_exploration", "B_context_scout"]
    task_id: str
    repo_slug: str
    execution_model_id: str
    token_accounting_source: Literal[
        "google_genai_usage_metadata",
        "mlx_tokenizer_exact_bpe",
    ]
    turns_used: int = Field(..., ge=1)
    input_tokens: int = Field(..., ge=0)
    output_tokens: int = Field(..., ge=0)
    total_tokens: int = Field(..., ge=0)
    estimated_frontier_cost_usd: float = Field(..., ge=0.0)
    wall_clock_latency_ms: float = Field(..., ge=0.0)
    scout_indexing_and_preflight_ms: float = Field(default=0.0, ge=0.0)
    frozen_qlora_json_valid: bool | None = None
    frozen_qlora_latency_ms: float = Field(default=0.0, ge=0.0)
    localized_files: list[str] = Field(default_factory=list)
    localized_symbols: list[str] = Field(default_factory=list)
    file_recall_at_5: bool
    symbol_recall_at_5: bool
    preflight_gate_passed: bool
    auto_attached_1hop_slices: int = Field(default=0, ge=0)
    generated_patch_diff: str = ""
    pytest_verified: bool | None = None
    pytest_output_summary: str = ""
    tool_traces: list[ToolCallTrace] = Field(default_factory=list)
    failure_category: str | None = None


class TaskABComparison(BaseModel):
    """Side-by-side comparison of Arm A and Arm B on a single unseen PR task."""

    model_config = ConfigDict(extra="forbid")

    task_id: str
    repo_slug: str
    pr_number: int
    pr_url: str
    title: str
    ground_truth_files: list[str]
    ground_truth_symbols: list[str]
    arm_a: ArmExecutionResult
    arm_b: ArmExecutionResult
    input_token_savings_pct: float
    total_token_savings_pct: float
    outcome_classification: Literal[
        "BOTH_HIT",
        "ARM_B_ONLY_HIT",
        "ARM_A_ONLY_HIT",
        "BOTH_MISSED",
    ]


class DistributionStats(BaseModel):
    """Non-parametric and parametric summary statistics across N tasks."""

    model_config = ConfigDict(extra="forbid")

    median: float
    iqr_25: float
    iqr_75: float
    iqr_span: float
    mean: float
    min_val: float
    max_val: float


class UnseenRepoABReport(BaseModel):
    """Complete two-arm unseen-repository A/B benchmark report."""

    model_config = ConfigDict(extra="forbid")

    benchmark_id: str
    generated_at_utc: str
    sample_size_n: int
    repos_evaluated: list[str]
    frozen_code_adapter_sha256: str
    frozen_qlora_json_valid_count: int
    frozen_qlora_json_valid_pct: float
    execution_model_id: str
    token_accounting_source: str
    postgres_rls_verified: bool
    arm_a_input_tokens: DistributionStats
    arm_b_input_tokens: DistributionStats
    arm_a_total_tokens: DistributionStats
    arm_b_total_tokens: DistributionStats
    input_token_savings_pct: DistributionStats
    total_token_savings_pct: DistributionStats
    arm_a_latency_ms: DistributionStats
    arm_b_latency_ms: DistributionStats
    arm_a_file_recall_at_5_count: int
    arm_a_file_recall_at_5_pct: float
    arm_b_file_recall_at_5_count: int
    arm_b_file_recall_at_5_pct: float
    arm_a_symbol_recall_at_5_count: int
    arm_a_symbol_recall_at_5_pct: float
    arm_b_symbol_recall_at_5_count: int
    arm_b_symbol_recall_at_5_pct: float
    arm_a_pytest_pass_count: int
    arm_b_pytest_pass_count: int
    pytest_subset_size: int
    arm_a_total_cost_usd: float
    arm_b_total_cost_usd: float
    honest_losses_and_failures: list[dict[str, Any]]
    task_comparisons: list[TaskABComparison]


def compute_distribution_stats(values: list[float]) -> DistributionStats:
    """Compute median, 25th/75th percentile (IQR), mean, min, and max."""
    if not values:
        return DistributionStats(
            median=0.0,
            iqr_25=0.0,
            iqr_75=0.0,
            iqr_span=0.0,
            mean=0.0,
            min_val=0.0,
            max_val=0.0,
        )
    sorted_vals = sorted(float(v) for v in values)
    n = len(sorted_vals)

    def _percentile(p: float) -> float:
        pos = (n - 1) * p
        lower = int(pos)
        upper = min(lower + 1, n - 1)
        weight = pos - lower
        return sorted_vals[lower] * (1.0 - weight) + sorted_vals[upper] * weight

    med = round(_percentile(0.50), 2)
    q25 = round(_percentile(0.25), 2)
    q75 = round(_percentile(0.75), 2)
    return DistributionStats(
        median=med,
        iqr_25=q25,
        iqr_75=q75,
        iqr_span=round(q75 - q25, 2),
        mean=round(sum(sorted_vals) / n, 2),
        min_val=round(sorted_vals[0], 2),
        max_val=round(sorted_vals[-1], 2),
    )


def compute_frontier_cost_usd(input_tokens: int, output_tokens: int) -> float:
    """Calculate USD cost at Gemini 3.8 Flash rates ($0.75/1M in, $3.75/1M out)."""
    in_cost = (input_tokens / 1_000_000.0) * GEMINI_FLASH_INPUT_USD_PER_1M
    out_cost = (output_tokens / 1_000_000.0) * GEMINI_FLASH_OUTPUT_USD_PER_1M
    return round(in_cost + out_cost, 6)


def check_file_recall(localized_files: list[str], ground_truth_files: tuple[str, ...]) -> bool:
    """Return True if any ground-truth file appears in top-5 localized files."""
    top5 = set(localized_files[:5])
    return any(gf in top5 for gf in ground_truth_files)


def check_symbol_recall(
    localized_symbols: list[str], ground_truth_symbols: tuple[str, ...]
) -> bool:
    """Return True if any ground-truth symbol (or enclosing/child symbol) is in top-5."""
    top5 = localized_symbols[:5]
    for gs in ground_truth_symbols:
        for ls in top5:
            if ls == gs or ls.startswith(gs + ".") or gs.startswith(ls + "."):
                return True
    return False


class RepoExplorationTools:
    """Bounded read-only repository exploration tools for Arm A baseline."""

    def __init__(self, repo_dir: Path, source_subdir: str) -> None:
        self.repo_dir = repo_dir
        self.source_subdir = source_subdir

    def list_repo_files(self) -> str:
        """List production Python source files in the repository with line counts."""
        out_lines: list[str] = []
        base = self.repo_dir / self.source_subdir
        if not base.exists():
            base = self.repo_dir
        for py_file in sorted(base.rglob("*.py")):
            rel = py_file.relative_to(self.repo_dir).as_posix()
            if rel.startswith(("tests/", "examples/", "docs/")):
                continue
            try:
                line_cnt = len(py_file.read_text(encoding="utf-8", errors="replace").splitlines())
            except OSError as exc:
                logger.debug(
                    "Unable to count lines in %s (%s): %s",
                    py_file,
                    type(exc).__name__,
                    exc,
                )
                line_cnt = 0
            out_lines.append(f"{rel} ({line_cnt} lines)")
        result = "\n".join(out_lines)
        return result[:MAX_TOOL_OUTPUT_CHARS]

    def grep_repo(self, pattern: str) -> str:
        """Search production Python files for a regex/literal pattern with line numbers."""
        if not pattern.strip():
            return "Empty pattern."
        cmd = [
            "git",
            "-C",
            str(self.repo_dir),
            "grep",
            "-n",
            "-I",
            "-E",
            "-e",
            pattern,
            "--",
            self.source_subdir,
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        output = proc.stdout.strip()
        if not output:
            cmd_i = [
                "git",
                "-C",
                str(self.repo_dir),
                "grep",
                "-n",
                "-i",
                "-I",
                "-E",
                "-e",
                pattern,
                "--",
                self.source_subdir,
            ]
            proc_i = subprocess.run(cmd_i, capture_output=True, text=True, check=False)
            output = proc_i.stdout.strip() or f"No matches for pattern: {pattern}"
        return output[:MAX_TOOL_OUTPUT_CHARS]

    def read_file_lines(self, file_path: str, start_line: int = 1, end_line: int = 160) -> str:
        """Read numbered lines from a file in the repository (capped at MAX_TOOL_OUTPUT_CHARS)."""
        clean_rel = file_path.strip().lstrip("/")
        full_path = (self.repo_dir / clean_rel).resolve()
        if not full_path.is_relative_to(self.repo_dir.resolve()) or not full_path.is_file():
            return f"File not found: {clean_rel}"
        lines = full_path.read_text(encoding="utf-8", errors="replace").splitlines()
        s_idx = max(1, start_line)
        e_idx = min(len(lines), max(s_idx, end_line))
        numbered = [f"{ln_no:4d} | {lines[ln_no - 1]}" for ln_no in range(s_idx, e_idx + 1)]
        return "\n".join(numbered)[:MAX_TOOL_OUTPUT_CHARS]


class SharedExecutionBackend:
    """Unified execution backend supporting live Gemini API or local MLX Gemma 4 26B."""

    def __init__(
        self,
        prefer_gemini_api: bool = True,
        gemini_model_id: str = "gemini-3.8-flash",
        mlx_model_id: str = "mlx-community/gemma-4-26b-a4b-it-4bit",
    ) -> None:
        self.gemini_api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        self.use_gemini_api = bool(prefer_gemini_api and self.gemini_api_key)
        self.gemini_model_id = gemini_model_id
        self.mlx_model_id = mlx_model_id
        self.cumulative_cost_usd: float = 0.0
        self._mlx_model: Any = None
        self._mlx_tokenizer: Any = None

    @property
    def active_model_id(self) -> str:
        return self.gemini_model_id if self.use_gemini_api else self.mlx_model_id

    @property
    def accounting_source(
        self,
    ) -> Literal["google_genai_usage_metadata", "mlx_tokenizer_exact_bpe"]:
        return "google_genai_usage_metadata" if self.use_gemini_api else "mlx_tokenizer_exact_bpe"

    def _ensure_mlx_loaded(self) -> tuple[Any, Any]:
        if self._mlx_model is None or self._mlx_tokenizer is None:
            import mlx_lm

            loaded: Any = mlx_lm.load(self.mlx_model_id)
            self._mlx_model, self._mlx_tokenizer = loaded[0], loaded[1]
        return self._mlx_model, self._mlx_tokenizer

    def generate(
        self,
        prompt: str,
        max_output_tokens: int = 128,
    ) -> tuple[str, int, int, float]:
        """Execute LLM generation and return (text, in_tokens, out_tokens, latency_ms)."""
        if self.cumulative_cost_usd >= MAX_BENCHMARK_BUDGET_USD:
            raise RuntimeError(
                f"Benchmark circuit breaker triggered: cumulative cost "
                f"${self.cumulative_cost_usd:.4f} >= ${MAX_BENCHMARK_BUDGET_USD:.2f}"
            )

        t0 = time.perf_counter()
        if self.use_gemini_api:
            from google import genai
            from google.genai import types

            client = genai.Client(api_key=self.gemini_api_key)
            resp = client.models.generate_content(
                model=self.gemini_model_id,
                contents=prompt,
                config=types.GenerateContentConfig(
                    temperature=0.0,
                    max_output_tokens=max_output_tokens,
                ),
            )
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            text = str(resp.text or "")
            usage = getattr(resp, "usage_metadata", None)
            in_tok = int(getattr(usage, "prompt_token_count", 0) or 0)
            out_tok = int(getattr(usage, "candidates_token_count", 0) or 0)
            self.cumulative_cost_usd += compute_frontier_cost_usd(in_tok, out_tok)
            return text, in_tok, out_tok, latency_ms

        import mlx_lm

        from context_scout.tuning.train_mlx_lora import GPUMutualExclusionLock

        model, tokenizer = self._ensure_mlx_loaded()
        try:
            formatted = tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        except TypeError as exc:
            logger.debug(
                "Tokenizer chat template without enable_thinking (%s)",
                type(exc).__name__,
            )
            formatted = tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=False,
                add_generation_prompt=True,
            )

        in_tok = len(tokenizer.encode(formatted))
        with GPUMutualExclusionLock(timeout_seconds=120.0):
            raw_out = str(
                mlx_lm.generate(
                    model,
                    tokenizer,
                    prompt=formatted,
                    max_tokens=max_output_tokens,
                    verbose=False,
                )
            )
        clean_out = raw_out.replace("<eos>", "").replace("<end_of_turn>", "").strip()
        out_tok = max(1, len(tokenizer.encode(clean_out)))
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return clean_out, in_tok, out_tok, latency_ms


def _extract_unified_diff(raw_text: str) -> str:
    """Extract a clean unified diff block from LLM output, stripping 'NNNN | ' slice prefixes."""
    fenced = re.findall(r"```(?:diff|patch)?\s*\n(.*?)```", raw_text, flags=re.DOTALL)
    candidates = [*fenced, raw_text]
    for block in candidates:
        lines = block.splitlines()
        start_idx: int | None = None
        for idx, ln in enumerate(lines):
            if ln.startswith("--- "):
                start_idx = idx
                break
        if start_idx is None:
            continue
        cleaned_lines: list[str] = []
        has_plus_header = False
        has_hunk = False
        has_mod_line = False
        for ln in lines[start_idx:]:
            if ln.startswith("+++ "):
                has_plus_header = True
                cleaned_lines.append(ln)
            elif ln.startswith("--- ") or ln.startswith("@@"):
                if ln.startswith("@@"):
                    has_hunk = True
                cleaned_lines.append(ln)
            elif ln.startswith(("+", "-", " ")):
                prefix_char = ln[0]
                rest = re.sub(r"^\s*\d+\s*\|\s?", "", ln[1:])
                if prefix_char in ("+", "-") and rest.strip():
                    has_mod_line = True
                cleaned_lines.append(f"{prefix_char}{rest}")
            elif ln.startswith("diff --git "):
                cleaned_lines.append(ln)
        if has_plus_header and has_hunk and has_mod_line:
            return "\n".join(cleaned_lines) + "\n"
    return ""


def format_unseen_ab_markdown_report(report: UnseenRepoABReport) -> str:
    """Render a Markdown report from an UnseenRepoABReport."""
    a_in = report.arm_a_input_tokens
    b_in = report.arm_b_input_tokens
    a_tot = report.arm_a_total_tokens
    b_tot = report.arm_b_total_tokens
    sav_in = report.input_token_savings_pct
    sav_tot = report.total_token_savings_pct
    a_lat = report.arm_a_latency_ms
    b_lat = report.arm_b_latency_ms
    n = report.sample_size_n

    f_delta_pct = report.arm_b_file_recall_at_5_pct - report.arm_a_file_recall_at_5_pct
    f_delta_cnt = report.arm_b_file_recall_at_5_count - report.arm_a_file_recall_at_5_count
    s_delta_pct = report.arm_b_symbol_recall_at_5_pct - report.arm_a_symbol_recall_at_5_pct
    s_delta_cnt = report.arm_b_symbol_recall_at_5_count - report.arm_a_symbol_recall_at_5_count
    py_sub = report.pytest_subset_size
    py_delta = report.arm_b_pytest_pass_count - report.arm_a_pytest_pass_count
    lat_speedup = ((a_lat.median - b_lat.median) / a_lat.median * 100.0) if a_lat.median else 0.0
    cost_saved = report.arm_a_total_cost_usd - report.arm_b_total_cost_usd

    lines = [
        "# Unseen-Repository Two-Arm A/B Benchmark Report",
        "",
        f"- **Generated (UTC):** `{report.generated_at_utc}`",
        (
            f"- **Sample Size ($N$):** `{n}` real merged bug-fix PRs "
            "(`15` `encode/httpx`, `15` `pallets/click`)"
        ),
        (
            f"- **Frozen Code Adapter SHA-256:** `{report.frozen_code_adapter_sha256}` "
            "(zero retraining on unseen repos)"
        ),
        (
            "- **Frozen QLoRA Schema Validity on Unseen Repos:** "
            f"`{report.frozen_qlora_json_valid_count} / {n}` "
            f"(`{report.frozen_qlora_json_valid_pct:.2f}%`)"
        ),
        f"- **Execution Model (Both Arms):** `{report.execution_model_id}`",
        f"- **Token Accounting Method:** `{report.token_accounting_source}`",
        (
            "- **PostgreSQL 17 `FORCE RLS` Verified on Unseen Repo:** "
            f"`{report.postgres_rls_verified}`"
        ),
        "",
        "## 1. Executive Summary Table ($N=30$ Unseen PRs)",
        "",
        (
            "| Metric | Arm A: Direct Exploration (Multi-Turn `grep`/`read_file`) | "
            "Arm B: Enterprise Context Scout + 1-Shot Execution | Delta / Improvement |"
        ),
        "| :--- | :--- | :--- | :--- |",
        (
            f"| **Input Tokens (Median / IQR)** | "
            f"`{a_in.median:,.0f}` (IQR `{a_in.iqr_25:,.0f}`-`{a_in.iqr_75:,.0f}`, "
            f"mean `{a_in.mean:,.0f}`) | "
            f"`{b_in.median:,.0f}` (IQR `{b_in.iqr_25:,.0f}`-`{b_in.iqr_75:,.0f}`, "
            f"mean `{b_in.mean:,.0f}`) | "
            f"**`{sav_in.median:.2f}%` median savings** "
            f"(IQR `{sav_in.iqr_25:.2f}%`-`{sav_in.iqr_75:.2f}%`) |"
        ),
        (
            f"| **Total Tokens (Median / IQR)** | "
            f"`{a_tot.median:,.0f}` (IQR `{a_tot.iqr_25:,.0f}`-`{a_tot.iqr_75:,.0f}`, "
            f"mean `{a_tot.mean:,.0f}`) | "
            f"`{b_tot.median:,.0f}` (IQR `{b_tot.iqr_25:,.0f}`-`{b_tot.iqr_75:,.0f}`, "
            f"mean `{b_tot.mean:,.0f}`) | "
            f"**`{sav_tot.median:.2f}%` median savings** "
            f"(IQR `{sav_tot.iqr_25:.2f}%`-`{sav_tot.iqr_75:.2f}%`) |"
        ),
        (
            f"| **File `Recall@5`** | "
            f"`{report.arm_a_file_recall_at_5_count} / {n}` "
            f"(`{report.arm_a_file_recall_at_5_pct:.2f}%`) | "
            f"`{report.arm_b_file_recall_at_5_count} / {n}` "
            f"(`{report.arm_b_file_recall_at_5_pct:.2f}%`) | "
            f"`{f_delta_pct:+.2f}%` (`{f_delta_cnt:+d}` tasks) |"
        ),
        (
            f"| **Symbol `Recall@5`** | "
            f"`{report.arm_a_symbol_recall_at_5_count} / {n}` "
            f"(`{report.arm_a_symbol_recall_at_5_pct:.2f}%`) | "
            f"`{report.arm_b_symbol_recall_at_5_count} / {n}` "
            f"(`{report.arm_b_symbol_recall_at_5_pct:.2f}%`) | "
            f"`{s_delta_pct:+.2f}%` (`{s_delta_cnt:+d}` tasks) |"
        ),
        (
            "| **Frozen QLoRA `CodeSlicePointer` Schema Validity** | N/A (Direct Tool Loop) | "
            f"`{report.frozen_qlora_json_valid_count} / {n}` "
            f"(`{report.frozen_qlora_json_valid_pct:.2f}%`) | "
            "Zero retraining on unseen repos |"
        ),
        (
            f"| **Worktree `pytest` Verification ($n={py_sub}$)** | "
            f"`{report.arm_a_pytest_pass_count} / {py_sub}` | "
            f"`{report.arm_b_pytest_pass_count} / {py_sub}` | "
            f"`{py_delta:+d}` tasks |"
        ),
        (
            f"| **Wall-Clock Latency (Median / IQR)** | "
            f"`{a_lat.median:,.1f} ms` (IQR `{a_lat.iqr_25:,.1f}`-`{a_lat.iqr_75:,.1f} ms`) | "
            f"`{b_lat.median:,.1f} ms` (IQR `{b_lat.iqr_25:,.1f}`-`{b_lat.iqr_75:,.1f} ms`) | "
            f"`{lat_speedup:.1f}%` faster median |"
        ),
        (
            "| **Cumulative Cost at Gemini 3.8 Flash Rates (`$0.75`/`$3.75` per 1M)** | "
            f"`${report.arm_a_total_cost_usd:.4f}` | `${report.arm_b_total_cost_usd:.4f}` | "
            f"`${cost_saved:.4f}` saved across {n} tasks |"
        ),
        "",
        "## 2. Honest Losses & Failure Taxonomy (Where Arm B Missed File or Symbol `Recall@5`)",
        "",
    ]

    if not report.honest_losses_and_failures:
        lines.append("No File or Symbol Recall@5 misses recorded.")
    else:
        lines.extend(
            [
                (
                    "| Task ID | Repo & PR | Ground-Truth File / Symbol | "
                    "Arm A File Hit | Arm B File Hit | Arm B Symbol Hit | Failure Mode |"
                ),
                "| :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
            ]
        )
        for loss in report.honest_losses_and_failures:
            gt_f = ", ".join(f"`{x}`" for x in loss["ground_truth_files"])
            gt_s = ", ".join(f"`{x}`" for x in loss["ground_truth_symbols"][:2])
            lines.append(
                f"| `{loss['task_id']}` | `{loss['repo_slug']}#{loss['pr_number']}` | "
                f"{gt_f} ({gt_s}) | `{loss['arm_a_file_hit']}` | "
                f"`{loss['arm_b_file_hit']}` | `{loss['arm_b_symbol_hit']}` | "
                f"`{loss['failure_category']}` |"
            )

    lines.extend(
        [
            "",
            "## 3. Per-Task Breakdown ($N=30$)",
            "",
            (
                "| Task ID | Repo & PR | Arm A Tokens (In / Total) | "
                "Arm B Tokens (In / Total) | Input Savings | Arm A Recall (F / S) | "
                "Arm B Recall (F / S) | Worktree `pytest` (A / B) | Outcome |"
            ),
            "| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
        ]
    )
    for c in report.task_comparisons:
        py_str = (
            f"`{c.arm_a.pytest_verified}` / `{c.arm_b.pytest_verified}`"
            if c.arm_b.pytest_verified is not None
            else "—"
        )
        lines.append(
            f"| `{c.task_id}` | [{c.repo_slug}#{c.pr_number}]({c.pr_url}) | "
            f"`{c.arm_a.input_tokens:,}` / `{c.arm_a.total_tokens:,}` | "
            f"`{c.arm_b.input_tokens:,}` / `{c.arm_b.total_tokens:,}` | "
            f"`{c.input_token_savings_pct:.1f}%` | "
            f"`{c.arm_a.file_recall_at_5}` / `{c.arm_a.symbol_recall_at_5}` | "
            f"`{c.arm_b.file_recall_at_5}` / `{c.arm_b.symbol_recall_at_5}` | "
            f"{py_str} | `{c.outcome_classification}` |"
        )

    lines.append("")
    return "\n".join(lines)
