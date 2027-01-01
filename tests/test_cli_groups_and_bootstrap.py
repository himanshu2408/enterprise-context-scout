"""Regression tests for U3 5-command CLI grouping, legacy aliases, and single bootstrap path."""

from __future__ import annotations

from pathlib import Path

import pytest

from context_scout.cli_pkg.parser import build_cli_parser

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_cli_help_shows_five_grouped_commands_and_60_case_count() -> None:
    parser = build_cli_parser()
    top_help = parser.format_help()
    assert "{init,index,query,ops,lora}" in top_help
    for hidden_alias in ("seed-demo", "ingest-docs", "verify-backend", "migrate-base-model"):
        assert hidden_alias not in top_help

    import argparse

    assert parser._subparsers is not None
    sub_action = next(
        a for a in parser._subparsers._group_actions if isinstance(a, argparse._SubParsersAction)
    )
    ops_help = sub_action.choices["ops"].format_help()
    assert "60-case" in ops_help
    assert "48-case" not in ops_help


def test_cli_grouped_commands_and_hidden_legacy_aliases_parse() -> None:
    parser = build_cli_parser()

    assert parser.parse_args(["init", "--quick", "--skip-hardware"]).command == "init"
    assert parser.parse_args(["index", "docs", "docs", "--domain", "d"]).index_command == "docs"
    assert parser.parse_args(["index", "repo", "--domain-id", "d", "--sync"]).sync is True
    assert (
        parser.parse_args(
            ["index", "bundle", "--domain-id", "d", "--bundle-path", "b.tar.gz"]
        ).index_command
        == "bundle"
    )
    assert parser.parse_args(["query", "--domain-id", "d", "--prompt", "hi"]).command == "query"
    assert parser.parse_args(["ops", "verify", "--no-postgres"]).ops_command == "verify"
    assert parser.parse_args(["ops", "db", "upgrade"]).db_command == "upgrade"
    assert parser.parse_args(["ops", "worker", "--once"]).once is True
    assert parser.parse_args(["ops", "benchmark", "--domain-id", "d"]).ops_command == "benchmark"
    assert parser.parse_args(["ops", "purge", "--domain-id", "d"]).ops_command == "purge"
    assert parser.parse_args(["ops", "reconcile", "--domain-id", "d"]).ops_command == "reconcile"
    assert parser.parse_args(["lora", "distill", "--domain-id", "d"]).lora_command == "distill"
    assert parser.parse_args(["lora", "train", "--domain-id", "d"]).lora_command == "train"
    assert (
        parser.parse_args(["lora", "migrate", "--target-base-model-id", "m"]).lora_command
        == "migrate"
    )

    # Hidden legacy flat aliases remain functional
    assert parser.parse_args(["hardware"]).command == "hardware"
    assert parser.parse_args(["seed-demo", "--quick"]).quick is True
    assert parser.parse_args(["ingest-docs", "docs", "--domain", "d"]).command == "ingest-docs"
    assert parser.parse_args(["verify-backend", "--no-postgres"]).command == "verify-backend"
    assert parser.parse_args(["init-domain", "--domain-id", "d"]).command == "init-domain"
    assert parser.parse_args(["sync", "--domain-id", "d"]).command == "sync"
    assert parser.parse_args(["benchmark-domain", "--domain-id", "d"]).command == "benchmark-domain"
    assert parser.parse_args(["db", "upgrade"]).command == "db"
    assert (
        parser.parse_args(
            ["import-bundle", "--domain-id", "d", "--bundle-path", "b.tar.gz"]
        ).command
        == "import-bundle"
    )
    assert parser.parse_args(["purge-artifact", "--domain-id", "d"]).command == "purge-artifact"
    assert parser.parse_args(["reconcile-state", "--domain-id", "d"]).command == "reconcile-state"
    assert (
        parser.parse_args(["migrate-base-model", "--target-base-model-id", "m"]).command
        == "migrate-base-model"
    )


def test_compose_uses_alembic_only_and_makefile_installs_lexical_bm25() -> None:
    compose_text = (REPO_ROOT / "docker-compose.yml").read_text(encoding="utf-8")
    assert "docker-entrypoint-initdb.d" not in compose_text
    assert "001_init_schema.sql" not in compose_text
    assert "002_production_enterprise_schema.sql" not in compose_text

    makefile_text = (REPO_ROOT / "Makefile").read_text(encoding="utf-8")
    assert "uv sync --extra dev --extra lexical-bm25" in makefile_text
    assert "SCOUT_EMBEDDING_DEVICE=cpu uv run context-scout seed-demo" in makefile_text


def test_documented_scout_curl_payloads_match_request_schema() -> None:
    """Every documented curl JSON payload for /api/v1/scout/(query|stream) validates cleanly."""
    import re

    from context_scout.api.schemas import ScoutStreamRequest

    curl_re = re.compile(
        r"curl\b[^\n]*?/api/v1/scout/(?:query|stream)\b"
        r"(?:\\\n|[^\n])*?\n(?:\s+-[^\n]*\n)*?\s+-d\s+'(\{[^']*\})'",
    )
    md_files = [REPO_ROOT / "README.md", *sorted((REPO_ROOT / "docs").glob("*.md"))]
    validated_count = 0
    for md_path in md_files:
        text = md_path.read_text(encoding="utf-8")
        for match in curl_re.finditer(text):
            raw_json = match.group(1)
            parsed = ScoutStreamRequest.model_validate_json(raw_json)
            assert parsed.query
            validated_count += 1
    assert validated_count >= 1


def test_ast_symbol_explicit_ident_bonus_ranks_exact_class_above_regex_const() -> None:
    """Explicit CamelCase/snake_case symbol matches outrank generic regex constants."""
    from context_scout.db.repos.types_and_helpers import _compute_calibrated_relevance

    query = (
        "Audit RLSConnectionManager tenant isolation using PostgreSQL 17 "
        "FORCE ROW LEVEL SECURITY architecture documentation"
    )
    rls_cal, _, rls_bp = _compute_calibrated_relevance(
        query_text=query,
        title="context_scout.db.session.RLSConnectionManager",
        section="class",
        content="class RLSConnectionManager: manages FORCE ROW LEVEL SECURITY tenant sessions.",
        cosine_similarity=0.6922,
        bm25_score=0.20,
        trigram_score=0.2016,
        raw_rrf_score=0.50,
        is_code_symbol=True,
    )
    enclosing_cal, _, enc_bp = _compute_calibrated_relevance(
        query_text=query,
        title="context_scout.db.session.RLSConnectionManager.scoped_transaction",
        section="method",
        content="def scoped_transaction(self, principal): sets local tenant scope.",
        cosine_similarity=0.6600,
        bm25_score=0.20,
        trigram_score=0.18,
        raw_rrf_score=0.45,
        is_code_symbol=True,
    )
    regex_cal, _, reg_bp = _compute_calibrated_relevance(
        query_text=query,
        title="context_scout.plugins.languages.sql_dbt._PG_ALTER_RLS_RE",
        section="constant",
        content="_PG_ALTER_RLS_RE = re.compile(r'ALTER TABLE .* FORCE ROW LEVEL SECURITY')",
        cosine_similarity=0.6332,
        bm25_score=1.00,
        trigram_score=0.14,
        raw_rrf_score=0.50,
        is_code_symbol=True,
    )
    assert not rls_bp and not enc_bp and not reg_bp
    assert rls_cal >= 0.62
    assert rls_cal > regex_cal
    assert enclosing_cal > 0.0


@pytest.mark.postgres
def test_federated_probing_retains_code_domain_for_enclosing_class_match() -> None:
    """FederatedScoutCoordinator keeps code_architecture_scout alongside enterprise_docs_scout."""
    from context_scout.agents.domain_registry import DomainRegistry
    from context_scout.agents.workflow_pkg.cross_domain_coordinator import (
        FederatedScoutCoordinator,
    )
    from context_scout.api.dependencies import DEFAULT_ROLE_SCOPES
    from context_scout.config import ScoutSettings
    from context_scout.db.session import RLSConnectionManager
    from context_scout.mcp_servers.common import PostgresScoutGraphAdapter
    from context_scout.schemas.contracts import (
        ImplementationContextPack,
        PrincipalContext,
        RoleType,
    )

    settings = ScoutSettings()
    registry = DomainRegistry(domains_dir=REPO_ROOT / "domains")
    registry.load_all()
    principal = PrincipalContext(
        user_id="u3_fed_reg",
        role=RoleType.ENGINEER,
        allowed_scopes=[*DEFAULT_ROLE_SCOPES[RoleType.ENGINEER], "public_docs", "public_eng"],
    )
    with RLSConnectionManager(settings.db_app_url) as conn_mgr:
        adapter = PostgresScoutGraphAdapter(conn_mgr)
        coordinator = FederatedScoutCoordinator(
            registry=registry,
            repo=adapter,
            per_domain_probe_timeout_seconds=15.0,
        )
        pack = coordinator.run(
            user_prompt=(
                "Audit RLSConnectionManager tenant isolation using PostgreSQL 17 "
                "FORCE ROW LEVEL SECURITY architecture documentation"
            ),
            principal=principal,
        )
    assert isinstance(pack, ImplementationContextPack)
    assert pack.domain_id == "federated_all"
    assert len(pack.code_slices) >= 1
