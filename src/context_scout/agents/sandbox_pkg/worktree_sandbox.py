"""Isolated GitWorktreeSandbox and search/replace hunk applier."""

from __future__ import annotations

import ast
import logging
import os
import re
import shutil
import subprocess
import sys
import tempfile
import uuid
from pathlib import Path
from typing import Any

from context_scout.telemetry.cost_governance import (
    BudgetExceededError as BudgetExceededError,
)

logger = logging.getLogger(__name__)


def apply_search_replace_or_hunk_blocks(
    raw_patch_text: str,
    worktree_dir: Path,
    default_files: list[str] | None = None,
) -> tuple[bool, str]:
    """Apply SEARCH/REPLACE blocks or hunk-content matching when git apply fails on line numbers."""

    def _strip_line_num_prefix(line: str) -> str:
        return re.sub(r"^\s*\d+\s*\|\s?", "", line)

    def _replace_subsequence(
        file_lines: list[str], before: list[str], after: list[str]
    ) -> list[str] | None:
        if not before or before == after:
            return None
        n_f = len(file_lines)
        n_b = len(before)
        if n_b > n_f:
            return None
        # 1. Exact line match
        for i in range(n_f - n_b + 1):
            if file_lines[i : i + n_b] == before:
                return file_lines[:i] + after + file_lines[i + n_b :]
        # 2. Whitespace-normalized match with indentation preservation
        before_stripped = [b.strip() for b in before]
        non_empty_cnt = sum(1 for b in before_stripped if b)
        if non_empty_cnt == 0 or (
            non_empty_cnt == 1 and len(next(b for b in before_stripped if b)) < 12
        ):
            return None
        file_stripped = [fl.strip() for fl in file_lines]
        for i in range(n_f - n_b + 1):
            if file_stripped[i : i + n_b] == before_stripped:
                first_f_ln = next((fl for fl in file_lines[i : i + n_b] if fl.strip()), "")
                first_b_ln = next((bl for bl in before if bl.strip()), "")
                f_indent = len(first_f_ln) - len(first_f_ln.lstrip(" "))
                b_indent = len(first_b_ln) - len(first_b_ln.lstrip(" "))
                indent_delta = max(0, f_indent - b_indent)
                adj_after = [
                    (" " * indent_delta + al) if (al.strip() and indent_delta > 0) else al
                    for al in after
                ]
                return file_lines[:i] + adj_after + file_lines[i + n_b :]
        return None

    fallback_file = default_files[0] if default_files else None
    applied_any = False

    # Case 1: Explicit <<<<<<< SEARCH ... ======= ... >>>>>>> REPLACE blocks
    sr_pattern = re.compile(
        r"(?:(?:###\s*File:\s*|--- a/|\+\+\+ b/)([^\n`]+)\n)?.*?"
        r"<<<<<<< SEARCH\n(.*?)\n=======\n(.*?)\n>>>>>>> REPLACE",
        re.DOTALL,
    )
    for match in sr_pattern.finditer(raw_patch_text):
        f_rel = (match.group(1) or fallback_file or "").strip()
        if not f_rel:
            continue
        target_path = (worktree_dir / f_rel).resolve()
        if not target_path.is_relative_to(worktree_dir.resolve()) or not target_path.is_file():
            continue
        s_lines = [_strip_line_num_prefix(ln) for ln in match.group(2).splitlines()]
        r_lines = [_strip_line_num_prefix(ln) for ln in match.group(3).splitlines()]
        orig_lines = target_path.read_text(encoding="utf-8", errors="replace").splitlines()
        updated = _replace_subsequence(orig_lines, s_lines, r_lines)
        if updated is not None:
            target_path.write_text("\n".join(updated) + "\n", encoding="utf-8")
            applied_any = True

    if applied_any:
        return (True, "Applied via SEARCH/REPLACE block.")

    # Case 2: Unified diff hunk content matching when @@ line numbers drifted
    if "<<<<<<<" in raw_patch_text or ">>>>>>>" in raw_patch_text:
        return (False, "Patch contains unresolved merge conflict markers")

    fenced = re.findall(r"```(?:diff|patch)?\s*\n(.*?)```", raw_patch_text, flags=re.DOTALL)
    blocks = [*fenced, raw_patch_text]
    for block in blocks:
        plus_m = re.search(r"^\+\+\+\s+b/([^\s\n]+)", block, flags=re.MULTILINE)
        f_rel = plus_m.group(1).strip() if plus_m else (fallback_file or "")
        if not f_rel:
            continue
        target_path = (worktree_dir / f_rel).resolve()
        if not target_path.is_relative_to(worktree_dir.resolve()) or not target_path.is_file():
            continue

        hunks: list[tuple[list[str], list[str]]] = []
        before_lines: list[str] = []
        after_lines: list[str] = []
        in_hunk = False
        for ln in block.splitlines():
            if ln.startswith(("--- ", "+++ ", "diff --git ")):
                continue
            m_malformed_ctx = re.match(r"^@@\s*-\d+\s*\|\s?(.*)$", ln)
            if m_malformed_ctx:
                if before_lines and before_lines != after_lines:
                    hunks.append((before_lines, after_lines))
                before_lines = []
                after_lines = []
                in_hunk = True
                code_ln = m_malformed_ctx.group(1)
                before_lines.append(code_ln)
                after_lines.append(code_ln)
                continue
            if ln.startswith("@@"):
                if before_lines and before_lines != after_lines:
                    hunks.append((before_lines, after_lines))
                before_lines = []
                after_lines = []
                in_hunk = True
                continue
            if not in_hunk:
                continue
            if ln.startswith("-"):
                before_lines.append(_strip_line_num_prefix(ln[1:]))
            elif ln.startswith("+"):
                after_lines.append(_strip_line_num_prefix(ln[1:]))
            elif ln.startswith(" ") or ln == "":
                ctx = _strip_line_num_prefix(ln[1:] if ln.startswith(" ") else "")
                before_lines.append(ctx)
                after_lines.append(ctx)

        if before_lines and before_lines != after_lines:
            hunks.append((before_lines, after_lines))

        if hunks:
            orig_lines = target_path.read_text(encoding="utf-8", errors="replace").splitlines()
            any_hunk_applied = False
            for h_before, h_after in hunks:
                updated = _replace_subsequence(orig_lines, h_before, h_after)
                if updated is None:
                    common_prefix = 0
                    while (
                        common_prefix < len(h_before)
                        and common_prefix < len(h_after)
                        and h_before[common_prefix] == h_after[common_prefix]
                    ):
                        common_prefix += 1
                    common_suffix = 0
                    while (
                        common_suffix < (len(h_before) - common_prefix)
                        and common_suffix < (len(h_after) - common_prefix)
                        and h_before[len(h_before) - 1 - common_suffix]
                        == h_after[len(h_after) - 1 - common_suffix]
                    ):
                        common_suffix += 1
                    trim_lead = max(0, common_prefix - 3)
                    trim_tail = max(0, common_suffix - 3)
                    b_end = len(h_before) - trim_tail if trim_tail > 0 else len(h_before)
                    a_end = len(h_after) - trim_tail if trim_tail > 0 else len(h_after)
                    b_local = h_before[trim_lead:b_end]
                    a_local = h_after[trim_lead:a_end]
                    if len(b_local) >= 1 and b_local != a_local:
                        updated = _replace_subsequence(orig_lines, b_local, a_local)
                if updated is not None:
                    orig_lines = updated
                    any_hunk_applied = True
            if any_hunk_applied:
                target_path.write_text("\n".join(orig_lines) + "\n", encoding="utf-8")
                return (True, "Applied via AST/hunk SEARCH/REPLACE fallback.")

    return (False, "git apply and SEARCH/REPLACE fallback could not match target lines")


SANDBOX_ENV_ALLOWLIST: frozenset[str] = frozenset(
    {
        "PATH",
        "LANG",
        "LC_ALL",
        "LC_CTYPE",
        "TMPDIR",
        "TEMP",
        "TMP",
        "HOME",
        "SYSTEMROOT",
        "PYTHONPATH",
        "VIRTUAL_ENV",
        "PYTHONDONTWRITEBYTECODE",
    }
)


class GitWorktreeSandbox:
    """Isolates patch application and verification inside a temporary git worktree."""

    def __init__(
        self,
        repo_root: Path,
        require_confirmation: bool = True,
        sandbox_parent_dir: Path | None = None,
    ) -> None:
        self.repo_root = repo_root.resolve()
        self.require_confirmation = require_confirmation
        self.sandbox_parent_dir = sandbox_parent_dir
        self.worktree_dir: Path | None = None
        self.branch_name: str | None = None
        self._target_branch: str | None = None
        self._base_commit_sha: str | None = None
        self._is_active: bool = False
        self._is_standalone_clone: bool = False
        self._merged_or_kept: bool = False

    def __enter__(self) -> GitWorktreeSandbox:
        self.branch_name = f"scout-wt-{uuid.uuid4().hex[:8]}"
        sym_res = subprocess.run(
            ["git", "symbolic-ref", "--short", "HEAD"],
            cwd=self.repo_root,
            capture_output=True,
            text=True,
        )
        if sym_res.returncode == 0 and sym_res.stdout.strip():
            self._target_branch = sym_res.stdout.strip()
        sha_res = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=self.repo_root,
            capture_output=True,
            text=True,
        )
        if sha_res.returncode == 0 and sha_res.stdout.strip():
            self._base_commit_sha = sha_res.stdout.strip()

        temp_dir = tempfile.mkdtemp(prefix="scout_wt_", dir=self.sandbox_parent_dir)
        self.worktree_dir = Path(temp_dir).resolve()

        res = subprocess.run(
            ["git", "worktree", "add", "-b", self.branch_name, str(self.worktree_dir), "HEAD"],
            cwd=self.repo_root,
            capture_output=True,
            text=True,
        )
        if res.returncode != 0:
            # Fallback for environments where git worktree is unsupported (e.g. shallow clone)
            clone_res = subprocess.run(
                [
                    "git",
                    "clone",
                    "--local",
                    "--no-hardlinks",
                    str(self.repo_root),
                    str(self.worktree_dir),
                ],
                capture_output=True,
                text=True,
            )
            if clone_res.returncode == 0:
                self._is_standalone_clone = True
                subprocess.run(
                    ["git", "checkout", "-b", self.branch_name],
                    cwd=self.worktree_dir,
                    capture_output=True,
                )
            else:
                raise RuntimeError(
                    f"Failed to create git worktree sandbox: {res.stderr or clone_res.stderr}"
                )
        self._is_active = True
        return self

    def apply_patch(
        self, patch_diff: str, default_files: list[str] | None = None
    ) -> tuple[bool, str]:
        """Applies a unified diff patch to the worktree using git apply --whitespace=fix."""
        if not self._is_active or self.worktree_dir is None:
            raise RuntimeError("Sandbox is not active")

        patch_file = self.worktree_dir / "patch.diff"
        patch_file.write_text(patch_diff, encoding="utf-8")
        try:
            res = subprocess.run(
                ["git", "apply", "--whitespace=fix", str(patch_file)],
                cwd=self.worktree_dir,
                capture_output=True,
                text=True,
            )
        finally:
            patch_file.unlink(missing_ok=True)
        if res.returncode == 0:
            return (True, "Patch applied successfully.")
        sr_ok, sr_msg = apply_search_replace_or_hunk_blocks(
            patch_diff, self.worktree_dir, default_files=default_files
        )
        if sr_ok:
            return (True, sr_msg)
        return (False, res.stderr or res.stdout or "git apply failed")

    @staticmethod
    def _sanitize_env(extra: dict[str, str] | None = None) -> dict[str, str]:
        """Builds a strict allowlisted subprocess environment (ECS-017 / ECS-105)."""
        env = {k: v for k, v in os.environ.items() if k in SANDBOX_ENV_ALLOWLIST}
        if extra:
            env.update(extra)
        return env

    @staticmethod
    def _assert_no_pytest_command(cmd: list[str] | None) -> None:
        if not cmd:
            return
        disallowed_modules = {"pytest", "py.test", "unittest"}
        shell_runners = {"sh", "bash", "zsh", "dash", "ksh", "fish"}
        inline_pattern = re.compile(r"\b(?:pytest|py\.test|unittest)\b", flags=re.IGNORECASE)
        for idx, arg in enumerate(cmd):
            arg_clean = arg.strip().lower()
            name = Path(arg).name.lower()
            if (
                name in disallowed_modules
                or name.startswith(("pytest-", "py.test-"))
                or arg_clean in {"pytest", "py.test", "unittest", "-mpytest", "-munittest"}
                or arg_clean.startswith(("-mpytest", "-munittest"))
            ):
                raise PermissionError(
                    "Subprocess test runner execution is prohibited (OWASP ASI05)."
                )
            if (
                arg == "-m"
                and idx + 1 < len(cmd)
                and cmd[idx + 1].strip().lower() in disallowed_modules
            ):
                mod = cmd[idx + 1].strip()
                raise PermissionError(
                    f"Subprocess 'python -m {mod}' execution is prohibited (OWASP ASI05)."
                )
            if arg in {"-c", "-lc"} and idx + 1 < len(cmd) and inline_pattern.search(cmd[idx + 1]):
                raise PermissionError(
                    "Inline subprocess pytest/unittest invocation is prohibited (OWASP ASI05)."
                )
            if name in shell_runners:
                remainder = " ".join(cmd[idx + 1 :])
                if inline_pattern.search(remainder):
                    raise PermissionError(
                        "Shell wrapper pytest/unittest execution is prohibited (OWASP ASI05)."
                    )

    @staticmethod
    def _run_in_process_ast_syntax_check(worktree_dir: Path) -> tuple[bool, str]:
        checked = 0
        errors: list[str] = []
        for py_path in sorted(worktree_dir.rglob("*.py")):
            if any(part in {".git", "__pycache__", ".venv"} for part in py_path.parts):
                continue
            if not py_path.is_file():
                continue
            checked += 1
            try:
                source = py_path.read_text(encoding="utf-8")
                ast.parse(source, filename=str(py_path.relative_to(worktree_dir)))
            except SyntaxError as exc:
                errors.append(f"{py_path.relative_to(worktree_dir)}:{exc.lineno}: {exc.msg}")
        if errors:
            return (False, "Static AST syntax errors:\n" + "\n".join(errors))
        return (True, f"Static in-process AST syntax check passed ({checked} files).")

    def run_verification(
        self,
        lint_cmd: list[str] | None = None,
        test_cmd: list[str] | None = None,
    ) -> tuple[bool, bool, str]:
        """Runs lint and static/non-pytest verification inside isolated worktree (no pytest)."""
        if not self._is_active or self.worktree_dir is None:
            raise RuntimeError("Sandbox is not active")

        self._assert_no_pytest_command(lint_cmd)
        self._assert_no_pytest_command(test_cmd)

        env = self._sanitize_env()
        venv_bin = self.repo_root / ".venv" / "bin"
        if not venv_bin.exists():
            venv_bin = Path(sys.executable).resolve().parent
        if venv_bin.exists():
            env["PATH"] = f"{venv_bin}:{env.get('PATH', '')}"
            if (self.repo_root / ".venv").exists():
                env["VIRTUAL_ENV"] = str(self.repo_root / ".venv")
        env["PYTHONPATH"] = (
            f"{self.worktree_dir}:{self.worktree_dir / 'src'}:{env.get('PYTHONPATH', '')}"
        )

        # 1. Lint Verification
        lint_args = lint_cmd
        if lint_args is None:
            if (self.worktree_dir / "src").exists():
                lint_args = ["ruff", "check", "src"]
            else:
                lint_args = ["ruff", "check"]

        lint_res = subprocess.run(
            lint_args,
            cwd=self.worktree_dir,
            env=env,
            capture_output=True,
            text=True,
        )
        lint_passed = lint_res.returncode == 0

        # 2. Static AST Verification (or explicit non-pytest command for isolated sandboxes)
        if test_cmd is None:
            tests_passed, test_out = self._run_in_process_ast_syntax_check(self.worktree_dir)
        else:
            test_res = subprocess.run(
                test_cmd,
                cwd=self.worktree_dir,
                env=env,
                capture_output=True,
                text=True,
            )
            tests_passed = test_res.returncode == 0
            test_out = test_res.stdout or test_res.stderr

        details = (
            f"Lint ({'PASS' if lint_passed else 'FAIL'}):\n"
            f"{lint_res.stdout or lint_res.stderr}\n"
            f"Tests ({'PASS' if tests_passed else 'FAIL'}):\n"
            f"{test_out}"
        )
        return (lint_passed, tests_passed, details)

    def confirm_and_merge(self, confirmed: bool) -> tuple[bool, str]:
        """Enforces human approval and merges verified worktree changes onto repo_root."""
        if not self._is_active or self.worktree_dir is None:
            raise RuntimeError("Sandbox is not active")
        if self.require_confirmation and not confirmed:
            return (False, "Human confirmation required before merge.")

        (self.worktree_dir / "patch.diff").unlink(missing_ok=True)
        subprocess.run(["git", "add", "-A"], cwd=self.worktree_dir, capture_output=True)
        res = subprocess.run(
            [
                "git",
                "-c",
                "user.name=Context Scout",
                "-c",
                "user.email=scout@localhost",
                "commit",
                "-m",
                "Scout implementation: automated verified patch",
            ],
            cwd=self.worktree_dir,
            capture_output=True,
            text=True,
        )
        nothing_to_commit = "nothing to commit" in (res.stdout + res.stderr)
        if res.returncode != 0 and not nothing_to_commit:
            return (False, f"Commit failed: {res.stderr or res.stdout}")

        wt_sha_res = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=self.worktree_dir,
            capture_output=True,
            text=True,
        )
        wt_sha = wt_sha_res.stdout.strip() if wt_sha_res.returncode == 0 else ""

        if wt_sha and wt_sha != (self._base_commit_sha or ""):
            if self._is_standalone_clone and self.branch_name:
                fetch_res = subprocess.run(
                    ["git", "fetch", str(self.worktree_dir), self.branch_name],
                    cwd=self.repo_root,
                    capture_output=True,
                    text=True,
                )
                if fetch_res.returncode != 0:
                    err = fetch_res.stderr or fetch_res.stdout
                    return (
                        False,
                        f"Failed to fetch standalone sandbox commit: {err}",
                    )
                merge_target = "FETCH_HEAD"
            else:
                merge_target = self.branch_name or wt_sha

            if self._target_branch:
                subprocess.run(
                    ["git", "checkout", self._target_branch],
                    cwd=self.repo_root,
                    capture_output=True,
                )
            merge_res = subprocess.run(
                ["git", "merge", "--ff-only", merge_target],
                cwd=self.repo_root,
                capture_output=True,
                text=True,
            )
            if merge_res.returncode != 0:
                cp_res = subprocess.run(
                    [
                        "git",
                        "-c",
                        "user.name=Context Scout",
                        "-c",
                        "user.email=scout@localhost",
                        "cherry-pick",
                        merge_target,
                    ],
                    cwd=self.repo_root,
                    capture_output=True,
                    text=True,
                )
                if cp_res.returncode != 0:
                    subprocess.run(
                        ["git", "cherry-pick", "--abort"],
                        cwd=self.repo_root,
                        capture_output=True,
                    )
                    err = cp_res.stderr or merge_res.stderr
                    return (
                        False,
                        f"Merge/cherry-pick onto target branch failed: {err}",
                    )

        self._merged_or_kept = True
        target_desc = self._target_branch or "HEAD"
        return (
            True,
            f"Changes approved and committed on {self.branch_name} and merged onto {target_desc}",
        )

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: Any,
    ) -> None:
        if self._is_active and self.worktree_dir is not None:
            if not self._is_standalone_clone:
                subprocess.run(
                    ["git", "worktree", "remove", "--force", str(self.worktree_dir)],
                    cwd=self.repo_root,
                    capture_output=True,
                )
            if self.worktree_dir.exists():
                shutil.rmtree(self.worktree_dir, ignore_errors=True)
            if not self._is_standalone_clone:
                subprocess.run(
                    ["git", "worktree", "prune"],
                    cwd=self.repo_root,
                    capture_output=True,
                )
                if self.branch_name:
                    subprocess.run(
                        ["git", "branch", "-D", self.branch_name],
                        cwd=self.repo_root,
                        capture_output=True,
                    )
            self._is_active = False
