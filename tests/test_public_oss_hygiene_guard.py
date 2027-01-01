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
    {
        ".png",
        ".jpg",
        ".jpeg",
        ".gif",
        ".webp",
        ".ico",
        ".woff",
        ".woff2",
        ".pdf",
        ".parquet",
        ".safetensors",
    }
)

_SCAFFOLDING_SCAN_ROOT_FILES: frozenset[str] = frozenset(
    {
        "Makefile",
        "pyproject.toml",
        "README.md",
        "ARCHITECTURE_BLUEPRINT.md",
        "TEST_INFRA.md",
    }
)
_SCAFFOLDING_SCAN_PREFIXES: tuple[str, ...] = (
    "src/",
    "sql/",
    "deploy/",
    ".github/",
    "web-ui/",
    "scripts/",
    "domains/",
    "docs/",
)
_HISTORICAL_MIGRATION_RE = re.compile(
    r"^src/context_scout/db/migrations/versions/00(?:0[1-9]|[12][0-9]|3[0-8])_"
)
_SCAFFOLDING_EXACT_TOKENS: tuple[str, ...] = (
    "retrieval" + "_v3",
    "retrieval" + "-v3",
    "doc_documents" + "_v3",
    "v3_" + "bm25s",
    "v3" + "://",
    "scout_v3_" + "bridge",
    "polyglot_unseen_" + "v2",
    "M4_" + "DESIGN",
    "v3_" + "route",
    "v3_" + "channels",
    "v3_" + "docs_retrieved",
    "v3_" + "whole_doc",
    "v3_" + "documents_count",
)
_SCAFFOLDING_P57_U2_RE = re.compile(
    r"(?:\b"
    + r"P5\.?7[bc]?"
    + r"\b|"
    + r"U2_"
    + r"gap54k|"
    + r"U2_"
    + r"r2|\b"
    + r"u2b\b|\b"
    + r"u2c\b)",
    re.IGNORECASE,
)
_SCAFFOLDING_P57C_PREFIX_RE = re.compile(r"P57c" + r"_")
_SCAFFOLDING_MODE_RE = re.compile(r"\bmode\s*=\s*[\"']" + r"v[23]" + r"[\"']")
_SCAFFOLDING_ITER_TAG_RE = re.compile(r"\b(?:" + "|".join(("C4", "C5", "M4", "U2")) + r")\b")
_UUID_TOKEN_RE = re.compile(r"\b[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}\b")
_HEX_TOKEN_RE = re.compile(r"\b[0-9a-fA-F]{10,}\b")
_LEGITIMATE_EXEMPTIONS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b" + r"C4\s+plants\b", re.IGNORECASE),
    re.compile(r"DeepSeek-" + r"V3", re.IGNORECASE),
    re.compile(r"BAAI/bge-reranker-" + r"v2-m3", re.IGNORECASE),
    re.compile(r"googleapis\.com/oauth2/" + r"v3/certs", re.IGNORECASE),
    re.compile(r"Apache\s+Iceberg\s+" + r"v2(?:/" + r"v3)?", re.IGNORECASE),
    re.compile(r"Pydantic\s+" + r"v2", re.IGNORECASE),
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
        "docs/" + "v3/",
        "scripts/" + "v3/",
    )
    leaked = [
        rel
        for rel in _tracked_files()
        if rel.startswith(forbidden_prefixes) or rel.startswith("tests/test_" + "v3_")
    ]
    assert not leaked, f"Quarantined internal scratch paths still tracked: {leaked}"


def _is_scaffolding_scan_target(rel: str, p: Path) -> bool:
    if rel in _SELF_SKIP_FILES or _HISTORICAL_MIGRATION_RE.match(rel):
        return False
    if p.suffix.lower() == ".jsonl" or p.suffix.lower() in _BINARY_SUFFIXES:
        return False
    if rel in _SCAFFOLDING_SCAN_ROOT_FILES or rel.startswith(_SCAFFOLDING_SCAN_PREFIXES):
        return True
    return rel.startswith("reports/") and p.suffix.lower() == ".md"


def _strip_exempt_iteration_contexts(text: str) -> str:
    cleaned = _UUID_TOKEN_RE.sub(" ", text)
    cleaned = _HEX_TOKEN_RE.sub(" ", cleaned)
    for pat in _LEGITIMATE_EXEMPTIONS:
        cleaned = pat.sub(" ", cleaned)
    return cleaned


def test_no_iteration_scaffolding_labels() -> None:
    """Permanent CI guard forbidding legacy iteration scaffolding labels across code and docs."""
    violations: list[str] = []
    for rel in _tracked_files():
        p = REPO_ROOT / rel
        if not _is_scaffolding_scan_target(rel, p):
            continue
        rel_low = rel.lower()
        for tok in _SCAFFOLDING_EXACT_TOKENS:
            if tok.lower() in rel_low:
                violations.append(f"{rel}: forbidden iteration scaffolding path token '{tok}'")
        if not p.is_file():
            continue
        try:
            text = p.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        low = text.lower()
        for tok in _SCAFFOLDING_EXACT_TOKENS:
            if tok.lower() in low:
                violations.append(f"{rel}: forbidden iteration scaffolding token '{tok}'")
        for m in _SCAFFOLDING_P57_U2_RE.finditer(text):
            violations.append(f"{rel}: forbidden iteration tag '{m.group(0)}'")
        for m in _SCAFFOLDING_P57C_PREFIX_RE.finditer(text):
            violations.append(f"{rel}: forbidden iteration tag '{m.group(0)}'")
        for m in _SCAFFOLDING_MODE_RE.finditer(text):
            violations.append(f"{rel}: forbidden legacy mode flag '{m.group(0)}'")
        scrubbed = _strip_exempt_iteration_contexts(text)
        for m in _SCAFFOLDING_ITER_TAG_RE.finditer(scrubbed):
            violations.append(f"{rel}: forbidden iteration tag '{m.group(0)}'")

    assert not violations, "Iteration scaffolding hygiene violations:\n" + "\n".join(
        violations[:50]
    )
