"""Permanent CI guard preventing internal scratch, billing, credential, or competitor leaks."""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

# Construct forbidden tokens via concatenation so this guard never self-matches.
_LOCAL_USER_PATH_RE = re.compile(r"/Users/(?!\{)[A-Za-z0-9_.-]+/")
_PERSONAL_EMAIL_RE = re.compile(
    r"[A-Za-z0-9._%+-]+@(?:"
    + "|".join(("gmail\\.com", "yahoo\\.com", "outlook\\.com", "proton"))
    + r")",
    re.IGNORECASE,
)
_GCP_SA_RE = re.compile(r"[A-Za-z0-9._%+-]+@([A-Za-z0-9._-]+)\.iam\.gserviceaccount\.com")
_KEY_TOKEN_RE = re.compile(
    r"(?:"
    + "|".join(
        (
            r"AIza[0-9A-Za-z_-]{16,}",
            r"AKIA[0-9A-Z]{16}",
            r"ghp_[0-9A-Za-z]{20,}",
            r"github_pat_[0-9A-Za-z_]{20,}",
            r"BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY",
        )
    )
    + r")"
)

_INFRA_SCRATCH_TOKENS: tuple[str, ...] = (
    "google" + ".colab",
    "colab " + "new",
    "colab " + "exec",
    "colab " + "stop",
    "compute " + "unit",
    "gpu-a100-" + "s-",
    "gpu-l4-" + "s-",
    "gpu-t4-" + "s-",
    "google " + "one",
    "1Ml" + "ElQh",
    "1PO" + "d6p",
    "1jg" + "Kkk",
    "MyDrive/" + "enterprise-context-scout",
)

_COMPETITOR_TOKENS: tuple[str, ...] = (
    "tor" + "yx",
    "syn" + "tel",
    "haiku" + ".rag",
    "haiku" + "_rag",
    "cod" + "os",
)

# Strictly allowlisted synthetic/template GCP service-account domains in IaC/tests.
_ALLOWED_SA_DOMAINS: frozenset[str] = frozenset(
    {
        "PROJECT_ID",
        "test-project",
        "example",
        "proj",
        "container-engine-robot",
        "gcp-sa-cloud-sql",
        "cloud-redis",
        "gs-project-accounts",
        "gcp-sa-artifactregistry",
    }
)

# Files whose source explicitly defines regex patterns or redaction tests for secrets/paths.
_SELF_SKIP_FILES: frozenset[str] = frozenset(
    {
        "uv.lock",
        "tests/test_public_oss_hygiene_guard.py",
    }
)
# Files whose source defines regex patterns or synthetic dummy redaction-test fixtures.
_KEY_SCAN_EXEMPT_FILES: frozenset[str] = frozenset(
    {
        "src/context_scout/security/guardrails_pkg/secret_redactor.py",
        "src/context_scout/evals/benchmark_run_ledger.py",
        "tests/test_release_readiness_and_seed_demo.py",
        "examples/quant_dogfood/golden_dataset.py",
        "src/context_scout/evals/golden_dataset.py",
        "tests/test_phase0_fail_closed_and_hygiene.py",
    }
)
_BINARY_SUFFIXES: frozenset[str] = frozenset(
    {".png", ".jpg", ".jpeg", ".gif", ".webp", ".ico", ".woff", ".woff2", ".pdf", ".parquet"}
)


def _tracked_files() -> list[str]:
    proc = subprocess.run(
        ["git", "ls-files"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    return [line.strip() for line in proc.stdout.splitlines() if line.strip()]


def test_public_oss_hygiene_guard() -> None:
    """Asserts zero internal diary, cloud billing, credential, path, or competitor leaks."""
    violations: list[str] = []
    for rel in _tracked_files():
        if rel in _SELF_SKIP_FILES:
            continue
        p = REPO_ROOT / rel
        if not p.is_file() or p.suffix.lower() in _BINARY_SUFFIXES:
            continue
        try:
            text = p.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        low = text.lower()

        for m in _LOCAL_USER_PATH_RE.finditer(text):
            violations.append(f"{rel}: local user path '{m.group(0)}'")

        for m in _PERSONAL_EMAIL_RE.finditer(text):
            violations.append(f"{rel}: personal email '{m.group(0)}'")

        for m in _GCP_SA_RE.finditer(text):
            dom = m.group(1)
            # Allow Terraform interpolation referencing google project number on managed robots.
            if dom not in _ALLOWED_SA_DOMAINS:
                violations.append(f"{rel}: non-placeholder service account '{m.group(0)}'")

        if rel not in _KEY_SCAN_EXEMPT_FILES:
            for m in _KEY_TOKEN_RE.finditer(text):
                violations.append(f"{rel}: potential key/token '{m.group(0)[:24]}...'")

        for tok in _INFRA_SCRATCH_TOKENS:
            if tok.lower() in low:
                violations.append(f"{rel}: forbidden infra/scratch token '{tok}'")

        for tok in _COMPETITOR_TOKENS:
            if tok.lower() in low:
                violations.append(f"{rel}: forbidden competitor token '{tok}'")

    assert not violations, "Public OSS hygiene violations:\n" + "\n".join(violations[:40])


def test_no_quarantined_scratch_dirs_tracked() -> None:
    """Asserts internal research/notebook directories remain completely untracked."""
    forbidden_prefixes = (
        ".learn" + "ing/",
        "colab/",
        "lab/",
        "docs/v3/",
        "scripts/v3/",
    )
    leaked = [
        rel
        for rel in _tracked_files()
        if rel.startswith(forbidden_prefixes) or rel.startswith("tests/test_v3_")
    ]
    assert not leaked, f"Quarantined V3 scratch paths still tracked: {leaked}"
