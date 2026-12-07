"""Regression tests for PR-0 acceleration, Zoekt cache safety, and gate invariants."""

from __future__ import annotations

import importlib.util
import sys
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pytest

from context_scout.db.schema import CodeFileRecord
from context_scout.retrieval.zoekt_cache import (
    build_zoekt_cache_key,
    clear_zoekt_index_cache,
    get_or_build_zoekt_index,
)
from context_scout.schemas.contracts import PrincipalContext, RoleType

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_script_module(rel_path: str, name: str) -> Any:
    script_path = REPO_ROOT / rel_path
    spec = importlib.util.spec_from_file_location(name, script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _make_code_file(
    *,
    tenant_id: uuid.UUID,
    domain_id: str = "code_architecture_scout",
    file_path: str = "src/mod.py",
    raw_content: str = "def hello_world() -> int:\n    return 1\n",
    git_blob_sha: str | None = "deadbeef1234",
    allowed_scopes: list[str] | None = None,
    language: str = "python",
    ranking_weight: float = 1.0,
    is_generated: bool = False,
    is_vendored: bool = False,
) -> CodeFileRecord:
    return CodeFileRecord(
        file_id=uuid.uuid4(),
        tenant_id=tenant_id,
        domain_id=domain_id,
        repo_name="repo-a",
        file_path=file_path,
        git_commit_sha="c0ffee",
        git_blob_sha=git_blob_sha or "",
        language=language,
        allowed_scopes=allowed_scopes if allowed_scopes is not None else ["public_eng"],
        raw_content=raw_content,
        line_count=max(1, len(raw_content.splitlines())),
        ranking_weight=ranking_weight,
        is_generated=is_generated,
        is_vendored=is_vendored,
    )


def test_zoekt_cache_hit_acl_isolation_and_none_blob_sha_content_hashing() -> None:
    """Zoekt cache reuses identical snapshots and hashes raw_content when git_blob_sha is empty."""
    clear_zoekt_index_cache()
    tid_a = uuid.uuid4()
    tid_b = uuid.uuid4()

    f1 = _make_code_file(
        tenant_id=tid_a,
        raw_content="def alpha_token_fn() -> str:\n    return 'alpha'\n",
        git_blob_sha=None,
    )
    f1_same = _make_code_file(
        tenant_id=tid_a,
        raw_content="def alpha_token_fn() -> str:\n    return 'alpha'\n",
        git_blob_sha=None,
    )
    f2_diff_content = _make_code_file(
        tenant_id=tid_a,
        raw_content="def beta_token_fn() -> str:\n    return 'beta'\n",
        git_blob_sha=None,
    )
    f3_diff_scope = _make_code_file(
        tenant_id=tid_a,
        raw_content="def alpha_token_fn() -> str:\n    return 'alpha'\n",
        git_blob_sha=None,
        allowed_scopes=["private_sec"],
    )
    f4_diff_lang = _make_code_file(
        tenant_id=tid_a,
        raw_content="def alpha_token_fn() -> str:\n    return 'alpha'\n",
        git_blob_sha=None,
        language="typescript",
    )
    f5_diff_weight = _make_code_file(
        tenant_id=tid_a,
        raw_content="def alpha_token_fn() -> str:\n    return 'alpha'\n",
        git_blob_sha=None,
        ranking_weight=0.25,
    )
    f6_diff_flags = _make_code_file(
        tenant_id=tid_a,
        raw_content="def alpha_token_fn() -> str:\n    return 'alpha'\n",
        git_blob_sha=None,
        is_generated=True,
        is_vendored=True,
    )
    f_tenant_b = _make_code_file(
        tenant_id=tid_b,
        raw_content="def alpha_token_fn() -> str:\n    return 'alpha'\n",
        git_blob_sha=None,
    )

    idx1 = get_or_build_zoekt_index(tid_a, "code_architecture_scout", [f1])
    idx1_hit = get_or_build_zoekt_index(tid_a, "code_architecture_scout", [f1_same])
    assert idx1 is idx1_hit

    idx2 = get_or_build_zoekt_index(tid_a, "code_architecture_scout", [f2_diff_content])
    assert idx2 is not idx1

    p_public = PrincipalContext(
        user_id="u_pub",
        role=RoleType.ENGINEER,
        allowed_scopes=["public_eng"],
        tenant_id=tid_a,
    )
    dom = "code_architecture_scout"
    assert len(idx1.search("alpha_token_fn", p_public, domain_id=dom).file_matches) == 1
    assert len(idx2.search("beta_token_fn", p_public, domain_id=dom).file_matches) == 1
    assert len(idx2.search("alpha_token_fn", p_public, domain_id=dom).file_matches) == 0

    for variant in (f3_diff_scope, f4_diff_lang, f5_diff_weight, f6_diff_flags):
        assert build_zoekt_cache_key(tid_a, dom, [variant]) != build_zoekt_cache_key(
            tid_a, dom, [f1]
        )

    idx_b = get_or_build_zoekt_index(tid_b, dom, [f_tenant_b])
    assert idx_b is not idx1
    assert len(idx_b.search("alpha_token_fn", p_public, domain_id=dom).file_matches) == 0


def test_zoekt_cache_thread_safety_under_concurrent_search() -> None:
    """Concurrent get_or_build_zoekt_index and search calls remain race-free."""
    clear_zoekt_index_cache()
    tid = uuid.uuid4()
    files = [
        _make_code_file(
            tenant_id=tid,
            file_path=f"src/mod_{i}.py",
            raw_content=f"def symbol_worker_{i:02d}_fn() -> int:\n    return {i}\n",
            git_blob_sha=f"sha_{i}",
        )
        for i in range(12)
    ]
    principal = PrincipalContext(
        user_id="u_conc",
        role=RoleType.ENGINEER,
        allowed_scopes=["public_eng"],
        tenant_id=tid,
    )

    def _query(idx: int) -> int:
        z = get_or_build_zoekt_index(tid, "code_architecture_scout", files)
        resp = z.search(
            f"symbol_worker_{idx % 12:02d}_fn",
            principal,
            domain_id="code_architecture_scout",
        )
        return len(resp.file_matches)

    with ThreadPoolExecutor(max_workers=8) as pool:
        hits = list(pool.map(_query, range(32)))
    assert hits == [1] * 32


def test_run_test_batches_fails_closed_on_skipped_tests(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """run_test_batches.py must fail closed when any batch reports skipped tests."""
    rtb = _load_script_module("scripts/run_test_batches.py", "pr0_run_test_batches")
    skip_test = tmp_path / "test_skip_probe.py"
    skip_test.write_text(
        "import pytest\n\ndef test_skipped_probe() -> None:\n    pytest.skip('forced')\n",
        encoding="utf-8",
    )

    monkeypatch.setattr(rtb, "_save_duration_cache", lambda *_args, **_kwargs: None)
    rc = rtb.main(["--mode", "files", "--workers", "1", str(skip_test)])
    assert rc == 1


def test_ci_pytest_shard_covers_100_percent_and_loc_budgets_hold() -> None:
    """All discovered test modules are tracked in MEASURED_UBUNTU_CI_SECONDS and LOC caps hold."""
    shard_mod = _load_script_module("scripts/ci_pytest_shard.py", "pr0_ci_pytest_shard")
    discovered = set(shard_mod.discover_test_files(REPO_ROOT))
    missing = sorted(discovered - set(shard_mod.MEASURED_UBUNTU_CI_SECONDS.keys()))
    assert missing == [], f"Missing modules in MEASURED_UBUNTU_CI_SECONDS: {missing}"

    zoekt_cache_loc = len(
        (REPO_ROOT / "src/context_scout/retrieval/zoekt_cache.py")
        .read_text(encoding="utf-8")
        .splitlines()
    )
    assert zoekt_cache_loc <= 120, f"zoekt_cache.py exceeded 120 LOC ({zoekt_cache_loc})"

    for rel in (
        "src/context_scout/agents/workflow_pkg/workflow_runner.py",
        "src/context_scout/agents/workflow_pkg/graph2_mixin.py",
    ):
        loc = len((REPO_ROOT / rel).read_text(encoding="utf-8").splitlines())
        assert loc <= 1200, f"{rel} exceeded 1200 LOC ({loc})"

    hf_loc = len(
        (REPO_ROOT / "src/context_scout/evals/enterprise_rag_bench/hf_runner.py")
        .read_text(encoding="utf-8")
        .splitlines()
    )
    assert hf_loc < 1050, f"hf_runner.py exceeded 1050 LOC ({hf_loc})"
