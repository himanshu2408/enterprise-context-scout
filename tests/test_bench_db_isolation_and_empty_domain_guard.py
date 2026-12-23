"""SEV-0 regression tests (#50/#51): bench DB isolation, main-DB guard & real-PG17 empty-domain."""

from __future__ import annotations

from pathlib import Path

import pytest
import scripts.run_enterprise_scale_qualification as cli

from context_scout.config import ScoutSettings
from context_scout.db.session import RLSConnectionManager
from context_scout.evals.enterprise_rag_bench import hf_runner
from context_scout.evals.enterprise_rag_bench.fast_loop_subsets import (
    EmptyBenchmarkDomainError,
    assert_domain_has_visible_chunks,
)
from context_scout.evals.multihop_external_eval import MULTIHOP_DOMAIN_ID
from context_scout.schemas.contracts import DEFAULT_TENANT_ID, PrincipalContext, RoleType


def test_resolve_bench_db_url_never_falls_back_to_scout_db_vars(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """#50/#51: SCOUT_DB_* in env or .env MUST NOT be used when SCOUT_BENCH_DB_* is unset."""
    monkeypatch.delenv("SCOUT_BENCH_DB_APP_URL", raising=False)
    monkeypatch.delenv("SCOUT_BENCH_DB_ADMIN_URL", raising=False)
    monkeypatch.setenv(
        "SCOUT_DB_APP_URL", "postgresql://scout_app_user@127.0.0.1:54329/context_scout"
    )
    monkeypatch.setenv("SCOUT_DB_ADMIN_URL", "postgresql://postgres@127.0.0.1:54329/context_scout")

    dotenv_only_main = tmp_path / ".env"
    dotenv_only_main.write_text(
        "SCOUT_DB_APP_URL=postgresql://scout_app_user@127.0.0.1:54329/context_scout\n"
        "SCOUT_DB_ADMIN_URL=postgresql://postgres@127.0.0.1:54329/context_scout\n",
        encoding="utf-8",
    )

    with pytest.raises(cli.BenchmarkDatabaseConfigError, match="SCOUT_BENCH_DB_APP_URL"):
        cli.resolve_bench_db_url(
            None,
            env_var="SCOUT_BENCH_DB_APP_URL",
            cli_flag="--bench-app-url",
            env_file=dotenv_only_main,
        )

    with pytest.raises(cli.BenchmarkDatabaseConfigError, match="SCOUT_BENCH_DB_ADMIN_URL"):
        cli.resolve_bench_db_url(
            None,
            env_var="SCOUT_BENCH_DB_ADMIN_URL",
            cli_flag="--bench-admin-url",
            env_file=dotenv_only_main,
        )

    # eval-multihop and eval-layer-a must both fail closed without touching any DB
    monkeypatch.chdir(tmp_path)
    for stage in ("eval-layer-a", "eval-multihop", "ingest"):
        with pytest.raises(cli.BenchmarkDatabaseConfigError):
            cli.main([stage, "--cache-dir", str(tmp_path / "cache")])


def test_resolve_bench_db_url_rejects_main_daily_driver_db_identity_from_settings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """#51: main-DB guard dynamically reads ScoutSettings and blocks targeting the main DB."""
    settings = ScoutSettings(_env_file=None)  # type: ignore[call-arg]
    main_app_url = settings.db_app_url
    main_admin_url = settings.db_admin_url

    monkeypatch.setenv("SCOUT_BENCH_DB_APP_URL", main_app_url)
    with pytest.raises(cli.BenchmarkDatabaseConfigError, match="main daily-driver database"):
        cli.resolve_bench_db_url(
            None,
            env_var="SCOUT_BENCH_DB_APP_URL",
            cli_flag="--bench-app-url",
            env_file=tmp_path / "no.env",
        )

    with pytest.raises(cli.BenchmarkDatabaseConfigError, match="main daily-driver database"):
        cli.resolve_bench_db_url(
            main_admin_url,
            env_var="SCOUT_BENCH_DB_ADMIN_URL",
            cli_flag="--bench-admin-url",
            env_file=tmp_path / "no.env",
        )

    # Non-bench DB name on a different port must also be rejected
    with pytest.raises(cli.BenchmarkDatabaseConfigError, match="non-benchmark database name"):
        cli.resolve_bench_db_url(
            "postgresql://scout_app_user@127.0.0.1:54399/prod_app_db",
            env_var="SCOUT_BENCH_DB_APP_URL",
            cli_flag="--bench-app-url",
            env_file=tmp_path / "no.env",
        )

    # Distinct isolated benchmark DB passes cleanly
    valid_bench = "postgresql://scout_app_user@127.0.0.1:54330/context_scout_bench"
    assert (
        cli.resolve_bench_db_url(
            valid_bench,
            env_var="SCOUT_BENCH_DB_APP_URL",
            cli_flag="--bench-app-url",
            env_file=tmp_path / "no.env",
        )
        == valid_bench
    )


def test_empty_domain_guard_raises_against_real_pg17_and_writes_no_report(tmp_path: Path) -> None:
    """#50/#51: real PG17 connection (0 mocks) fails closed on 0-chunk bench domains."""
    settings = ScoutSettings()
    mgr = RLSConnectionManager(settings.db_app_url, use_pool=False)

    bench_principal = PrincipalContext(
        user_id="bench_eval",
        role=RoleType.ENGINEER,
        allowed_scopes=["public_eng", "public_docs"],
        tenant_id=hf_runner.BENCH_TENANT_ID,
    )

    # Real PG17 (:54329 main DB) has 0 chunks for bench_redwood_512k & bench_multihop_ext
    with pytest.raises(EmptyBenchmarkDomainError, match="bench_redwood_512k"):
        assert_domain_has_visible_chunks(mgr, bench_principal, "bench_redwood_512k")

    with pytest.raises(EmptyBenchmarkDomainError, match=MULTIHOP_DOMAIN_ID):
        assert_domain_has_visible_chunks(mgr, bench_principal, MULTIHOP_DOMAIN_ID)

    # Full run_oracle_and_layer_a entry point fails closed and writes 0 Layer A report files
    with pytest.raises(EmptyBenchmarkDomainError, match="bench_redwood_512k"):
        hf_runner.run_oracle_and_layer_a(
            bench_app_url=settings.db_app_url,
            cache_dir=tmp_path,
            scale="512k",
            split="dev",
            subset="dev50",
            run_oracle=False,
            use_agentic_retriever=True,
            run_tag="should_not_exist",
        )
    assert not (tmp_path / "reports").exists()

    # Positive control on the SAME real PG17 connection: a populated domain passes cleanly
    default_principal = PrincipalContext(
        user_id="pg_check",
        role=RoleType.ENGINEER,
        allowed_scopes=["public_eng", "public_docs"],
        tenant_id=DEFAULT_TENANT_ID,
    )
    assert_domain_has_visible_chunks(mgr, default_principal, "enterprise_docs_scout")


def test_bench_rls_manager_defaults_to_60s_statement_timeout() -> None:
    """512k benchmark RLSConnectionManager defaults to 60s query timeout (not 5s interactive)."""
    from context_scout.evals.enterprise_rag_bench.bench_db import create_bench_rls_manager

    mgr = create_bench_rls_manager(
        "postgresql://u:p@127.0.0.1:54330/context_scout_bench",
        use_pool=False,
    )
    assert mgr.statement_timeout_ms == 60_000
