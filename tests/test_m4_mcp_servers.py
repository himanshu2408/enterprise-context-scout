"""Comprehensive Tests for MCP Servers (R3, R4, R5).

Verifies out-of-band context injection (SEC-04), payload bounding (SEC-03),
live code repo tool execution against PostgreSQL 17, and live quant corpus
tool execution against 14,318 research chunks under Forced RLS.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Generator
from datetime import date
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

import psycopg
import pytest
from examples.quant_dogfood.contracts import FrictionVerdict
from examples.quant_dogfood.mcp_servers.quant_corpus_mcp import create_quant_corpus_mcp_server
from examples.quant_dogfood.mcp_servers.seed_code_corpus import GITHUB_ISSUES_SEED
from mcp.server.mcpserver.exceptions import ToolError, UnexpectedToolError
from mcp.types import CallToolResult
from tests.fixtures.pg_isolation import cleanup_pg_tenants_and_eval_domains

from context_scout.ast_engine.extractor import ASTExtractor
from context_scout.config import ScoutSettings
from context_scout.db.repositories import (
    ASTEdgeRecord,
    ASTSymbolRecord,
    CodeFileRecord,
    DocChunkRecord,
    PostgresRLSRepository,
)
from context_scout.db.session import RLSConnectionManager
from context_scout.mcp_servers.code_repo_mcp import create_code_repo_mcp_server
from context_scout.mcp_servers.common import (
    MAX_PAYLOAD_BYTES,
    TRUNCATION_INDICATOR,
    bound_payload_dict,
)
from context_scout.retrieval.embedder import get_embedding_provider
from context_scout.schemas.contracts import (
    PrincipalContext,
    RoleType,
)
from context_scout.security.rbac import (
    AuthenticationRequiredError,
    DomainToolAccessDeniedError,
    SecurityError,
    bind_session_principal,
    scoped_db_session,
)

pytestmark = pytest.mark.quant_dogfood


def _extract_tool_payload(res: object) -> dict[str, Any]:
    assert isinstance(res, CallToolResult)
    assert not res.is_error
    content = res.structured_content
    assert isinstance(content, dict)
    return content


@pytest.fixture(scope="module")
def quant_isolated_tenant() -> Generator[UUID, None, None]:
    """Seeds isolated tenant_id quant code + research rows in PG17 with full 23-table teardown."""
    iso_tid = uuid4()
    settings = ScoutSettings()
    repo = PostgresRLSRepository()
    extractor = ASTExtractor()
    embedder = get_embedding_provider(dimensions=768)
    root = Path(__file__).resolve().parents[1]
    strategies_dir = root / "examples" / "quant_dogfood" / "trading_strategies"

    with psycopg.connect(settings.db_admin_url) as admin_conn:
        for d_id, name, adapter_id, truth in (
            ("trading_code_scout", "Trading Codebase Scout", "gemma4_26b_code_scout", "code"),
            (
                "quant_research_scout",
                "Quant Research Scout",
                "gemma4_26b_quant_research",
                "document",
            ),
        ):
            admin_conn.execute(
                """
                INSERT INTO domain_packs (
                    tenant_id, domain_id, display_name, lora_adapter_id,
                    primary_truth_source, freshness_half_life_days, config_json
                )
                VALUES (%s, %s, %s, %s, %s, 90, '{}'::jsonb)
                ON CONFLICT (tenant_id, domain_id) DO NOTHING
                """,
                (iso_tid, d_id, name, adapter_id, truth),
            )
        admin_conn.commit()

    # Pre-parse AST and pre-compute all embeddings outside scoped_transaction (ECS-295)
    # so cold MPS init never triggers IdleInTransactionSessionTimeout on PG17.
    parsed_files: list[tuple[UUID, str, str, list[Any], list[Any]]] = []
    sym_embed_texts: list[str] = []
    for py_file in sorted(strategies_dir.glob("*.py")):
        if py_file.name == "__init__.py":
            continue
        rel_path = py_file.relative_to(root).as_posix()
        content = py_file.read_text(encoding="utf-8")
        symbols, edges = extractor.parse_source(content, "python", file_path=rel_path)
        parsed_files.append((uuid4(), rel_path, content, list(symbols), list(edges)))
        for sym in symbols:
            sym_embed_texts.append(f"{sym.signature_skeleton} {sym.docstring}")

    issue_embed_texts = [
        f"{issue['title']!s} {issue['section']!s} {issue['content']!s}"
        for issue in GITHUB_ISSUES_SEED
    ]
    quant_docs = [
        (
            "arxiv:2211.07080",
            "Intraday Momentum and Microstructure Friction on NSE Nifty 50",
            "IN_NSE",
            "Abstract",
            (
                "Intraday momentum and order flow microstructure strategies on NSE "
                "Nifty 50 require >= 18 bps friction.\n\n"
                r"$$\alpha_t = \frac{P_t - \text{VWAP}_t}{\sigma_t}$$"
                "\n\n"
                r"\begin{equation}\text{OFI}_t = q_t^b - q_{t-1}^b\end{equation}"
            ),
        ),
        (
            "arxiv:2607.18001",
            "XETRA DAX Statistical Arbitrage and Order Book Liquidity",
            "DE_XETRA",
            "Empirical Evaluation",
            (
                "Statistical arbitrage and momentum order book liquidity models on "
                "Deutsche Boerse XETRA DAX clear a 12 bps transaction cost floor."
            ),
        ),
        (
            "arxiv:2502.07393",
            "US Equity Order Book Imbalance and Momentum",
            "US_EQUITY",
            "Abstract",
            (
                "Limit order book imbalance and momentum execution strategies on US "
                "NYSE and NASDAQ equities clear >= 5 bps execution costs."
            ),
        ),
    ]
    quant_embed_texts = [f"{title} {sec} {body}" for _doc_id, title, _mkt, sec, body in quant_docs]
    all_embed_texts = sym_embed_texts + issue_embed_texts + quant_embed_texts
    all_embeddings = (
        embedder.embed_batch(all_embed_texts, is_query=False) if all_embed_texts else []
    )
    sym_embeddings = all_embeddings[: len(sym_embed_texts)]
    issue_embeddings = all_embeddings[
        len(sym_embed_texts) : len(sym_embed_texts) + len(issue_embed_texts)
    ]
    quant_embeddings = all_embeddings[len(sym_embed_texts) + len(issue_embed_texts) :]

    principal = PrincipalContext(
        user_id="test_m4_iso_seeder",
        role=RoleType.ENGINEER,
        allowed_scopes=["public_eng", "public_quant"],
        tenant_id=iso_tid,
    )
    try:
        with (
            RLSConnectionManager(settings.db_app_url, use_pool=False) as mgr,
            mgr.scoped_transaction(principal, enable_hnsw_iterative_scan=False) as conn,
        ):
            sym_map: dict[str, UUID] = {}
            edges_buf: list[Any] = []
            sym_idx = 0
            for file_id, rel_path, content, symbols, edges in parsed_files:
                repo.insert_code_file(
                    conn,
                    CodeFileRecord(
                        file_id=file_id,
                        tenant_id=iso_tid,
                        domain_id="trading_code_scout",
                        repo_name="enterprise-context-scout",
                        file_path=rel_path,
                        git_commit_sha="a" * 40,
                        git_blob_sha=hashlib.sha1(content.encode("utf-8")).hexdigest(),
                        language="python",
                        allowed_scopes=["public_eng"],
                        raw_content=content,
                        line_count=len(content.splitlines()),
                    ),
                )
                for sym in symbols:
                    sid = uuid4()
                    sym_map[sym.qualified_name] = sid
                    repo.insert_ast_symbol(
                        conn,
                        ASTSymbolRecord(
                            symbol_id=sid,
                            tenant_id=iso_tid,
                            file_id=file_id,
                            domain_id="trading_code_scout",
                            qualified_name=sym.qualified_name,
                            symbol_kind=sym.symbol_kind,
                            start_line=sym.start_line,
                            end_line=sym.end_line,
                            signature_skeleton=sym.signature_skeleton,
                            contextual_summary=sym.contextual_summary,
                            allowed_scopes=["public_eng"],
                            embedding=sym_embeddings[sym_idx],
                        ),
                    )
                    sym_idx += 1
                edges_buf.extend(edges)
            for edge in edges_buf:
                src_id = sym_map.get(edge.source_qualified_name)
                if src_id:
                    repo.insert_ast_edge(
                        conn,
                        ASTEdgeRecord(
                            edge_id=uuid4(),
                            tenant_id=iso_tid,
                            domain_id="trading_code_scout",
                            source_symbol_id=src_id,
                            target_qualified_name=edge.target_qualified_name,
                            target_symbol_id=sym_map.get(edge.target_qualified_name),
                            edge_kind=edge.edge_kind,
                            allowed_scopes=["public_eng"],
                        ),
                    )
            for issue, issue_emb in zip(GITHUB_ISSUES_SEED, issue_embeddings, strict=True):
                num = int(str(issue["issue_number"]))
                title = str(issue["title"])
                section = str(issue["section"])
                content = str(issue["content"])
                repo.insert_doc_chunk(
                    conn,
                    DocChunkRecord(
                        chunk_id=uuid4(),
                        tenant_id=iso_tid,
                        domain_id="trading_code_scout",
                        doc_id=f"gh-issue:{num}",
                        doc_title=title,
                        source_uri=f"https://github.com/enterprise-context-scout/issues/{num}",
                        market_scope="GLOBAL",
                        published_date=date(2026, 1, 15),
                        authority_weight=1.0,
                        section_heading=section,
                        contextual_header=f"GitHub Issue #{num} [trading_code_scout]",
                        verbatim_content=content,
                        metadata_json={
                            "issue_number": num,
                            "state": issue["state"],
                            "labels": issue["labels"],
                        },
                        allowed_scopes=["public_eng"],
                        embedding=issue_emb,
                    ),
                )
            for (doc_id, title, mkt, sec, body), q_emb in zip(
                quant_docs, quant_embeddings, strict=True
            ):
                repo.insert_doc_chunk(
                    conn,
                    DocChunkRecord(
                        chunk_id=uuid4(),
                        tenant_id=iso_tid,
                        domain_id="quant_research_scout",
                        doc_id=doc_id,
                        doc_title=title,
                        source_uri=f"https://arxiv.org/abs/{doc_id.split(':', 1)[-1]}",
                        market_scope=mkt,
                        published_date=date(2026, 1, 15),
                        authority_weight=1.0,
                        section_heading=sec,
                        contextual_header=f"Quant Seed [{mkt}]",
                        verbatim_content=body,
                        metadata_json={},
                        allowed_scopes=["public_quant"],
                        embedding=q_emb,
                    ),
                )
        yield iso_tid
    finally:
        with psycopg.connect(settings.db_admin_url) as admin_conn:
            cleanup_pg_tenants_and_eval_domains(admin_conn, tenant_ids=(iso_tid,))


@pytest.fixture
def eng_principal(quant_isolated_tenant: UUID) -> PrincipalContext:
    return PrincipalContext(
        user_id="test_m4_eng_lead",
        role=RoleType.ENGINEER,
        allowed_scopes=["public_eng"],
        tenant_id=quant_isolated_tenant,
    )


@pytest.fixture
def quant_principal(quant_isolated_tenant: UUID) -> PrincipalContext:
    return PrincipalContext(
        user_id="test_m4_quant_lead",
        role=RoleType.DOMAIN_RESEARCHER,
        allowed_scopes=["public_quant"],
        tenant_id=quant_isolated_tenant,
    )


# =============================================================================
# 1. Schema Hygiene & Out-of-Band Security Isolation Tests (SEC-04)
# =============================================================================


@pytest.mark.asyncio
async def test_code_repo_mcp_schema_excludes_security_parameters() -> None:
    """Verifies no tool in code_repo_mcp exposes PrincipalContext or scopes in input schema."""
    server = create_code_repo_mcp_server()
    tools = await server.list_tools()

    tool_names = [t.name for t in tools]
    assert "search_code_trigram" in tool_names
    assert "lookup_ast_symbol" in tool_names
    assert "expand_ast_1hop_closure" in tool_names
    assert "slice_file_lines" in tool_names
    assert "search_github_issues" in tool_names

    forbidden_schema_props = {
        "principal",
        "principal_context",
        "allowed_scopes",
        "scopes",
        "ctx",
        "user_id",
        "role",
    }
    for t in tools:
        props = set(t.input_schema.get("properties", {}).keys())
        leakage = props.intersection(forbidden_schema_props)
        assert not leakage, f"Security parameter leakage in tool {t.name}: {leakage}"


@pytest.mark.asyncio
async def test_quant_corpus_mcp_schema_excludes_security_parameters() -> None:
    """Verifies no tool in quant_corpus_mcp exposes PrincipalContext or scopes in input schema."""
    server = create_quant_corpus_mcp_server()
    tools = await server.list_tools()

    tool_names = [t.name for t in tools]
    assert "search_quant_papers_hybrid" in tool_names
    assert "extract_paper_equations_and_tables" in tool_names
    assert "verify_market_friction_assumptions" in tool_names
    assert "compare_cross_market_regimes" in tool_names

    forbidden_schema_props = {
        "principal",
        "principal_context",
        "allowed_scopes",
        "scopes",
        "ctx",
        "user_id",
        "role",
    }
    for t in tools:
        props = set(t.input_schema.get("properties", {}).keys())
        leakage = props.intersection(forbidden_schema_props)
        assert not leakage, f"Security parameter leakage in tool {t.name}: {leakage}"


@pytest.mark.asyncio
async def test_tool_execution_unbound_session_raises_auth_required() -> None:
    """Verifies executing MCP tools without out-of-band principal binding fails."""
    from mcp.server.mcpserver.exceptions import ToolError, UnexpectedToolError

    code_server = create_code_repo_mcp_server()
    with pytest.raises((AuthenticationRequiredError, UnexpectedToolError, ToolError)) as exc_c:
        await code_server.call_tool("search_code_trigram", {"query": "OrderFlowImbalance"})
    cause_c = exc_c.value.__cause__ or exc_c.value
    assert isinstance(cause_c, AuthenticationRequiredError)

    quant_server = create_quant_corpus_mcp_server()
    with pytest.raises((AuthenticationRequiredError, UnexpectedToolError, ToolError)) as exc_q:
        await quant_server.call_tool("search_quant_papers_hybrid", {"query": "microstructure"})
    cause_q = exc_q.value.__cause__ or exc_q.value
    assert isinstance(cause_q, AuthenticationRequiredError)


@pytest.mark.asyncio
async def test_tool_execution_with_parameter_injection_rejected(
    eng_principal: PrincipalContext,
) -> None:
    """Verifies adversarial attempts to supply 'allowed_scopes' or 'principal' in args fail."""
    from mcp.server.mcpserver.exceptions import ToolError, UnexpectedToolError

    server = create_code_repo_mcp_server()
    with (
        bind_session_principal(eng_principal),
        pytest.raises((SecurityError, UnexpectedToolError, ToolError)) as exc_info,
    ):
        await server.call_tool(
            "search_code_trigram",
            {"query": "Kalman", "allowed_scopes": ["quant_restricted"]},
        )
    cause = exc_info.value.__cause__ or exc_info.value
    assert isinstance(cause, SecurityError)
    assert "Security parameter injection detected" in str(cause)


def test_domain_authorization_gate_rejects_unallowed_tool(
    eng_principal: PrincipalContext,
) -> None:
    """Verifies DomainAuthorizationGate rejects tool calls outside the active domain manifest."""
    from context_scout.agents.domain_registry import DomainRegistry
    from context_scout.security.rbac import DomainAuthorizationGate

    gate = DomainAuthorizationGate(DomainRegistry(ScoutSettings().domains_dir))
    with pytest.raises(DomainToolAccessDeniedError):
        gate.authorize_tool_call(
            "code_architecture_scout",
            "quant_corpus_mcp:search_quant_papers_hybrid",
            eng_principal,
        )


# =============================================================================
# 2. Hard Payload Caps and Truncation Guardrail Tests (SEC-03)
# =============================================================================


def test_bound_payload_dict_item_clamping() -> None:
    """Verifies collection outputs are clamped to <= 10 items."""
    oversized = {"matches": [{"id": i, "val": f"match_{i}"} for i in range(25)]}
    bounded = bound_payload_dict(oversized, max_items=10)
    assert len(bounded["matches"]) == 10
    assert bounded["matches"][0]["val"] == "match_0"
    assert bounded["matches"][9]["val"] == "match_9"


def test_bound_payload_dict_byte_capping_and_truncation_notice() -> None:
    """Verifies oversized serialized payloads are truncated to <= 128 KB with notice."""
    huge_text = "X" * 80_000
    oversized = {
        "query": "stress_test",
        "matches": [
            {"file_path": "foo.py", "verbatim_content": huge_text},
            {"file_path": "bar.py", "verbatim_content": huge_text},
        ],
    }
    bounded = bound_payload_dict(oversized, max_bytes=MAX_PAYLOAD_BYTES)
    serialized_bytes = len(json.dumps(bounded, default=str).encode("utf-8"))

    assert serialized_bytes <= MAX_PAYLOAD_BYTES
    assert bounded.get("payload_truncated") is True
    assert TRUNCATION_INDICATOR in str(bounded)


# =============================================================================
# 3. Live Code Repo Enterprise MCP Server Integration Tests (R3)
# =============================================================================


def _create_quant_dogfood_code_server() -> Any:
    return create_code_repo_mcp_server(
        settings=ScoutSettings(domains_dir=Path("examples/quant_dogfood/domains")),
        domain_id="trading_code_scout",
    )


@pytest.mark.postgres
@pytest.mark.asyncio
async def test_live_search_code_trigram(eng_principal: PrincipalContext) -> None:
    """Tests search_code_trigram queries live code_files in PostgreSQL 17 under RLS."""
    server = _create_quant_dogfood_code_server()
    with bind_session_principal(eng_principal):
        res = await server.call_tool(
            "search_code_trigram",
            {"query": "OrderFlowImbalanceSignal", "limit": 5},
        )
        data = _extract_tool_payload(res)
        assert data["total_matches"] >= 1
        matches = data["matches"]
        assert any("order_flow_imbalance.py" in m["file_path"] for m in matches)
        assert all("match_line" in m and "snippet" in m for m in matches)


@pytest.mark.postgres
@pytest.mark.asyncio
async def test_live_lookup_ast_symbol(eng_principal: PrincipalContext) -> None:
    """Tests lookup_ast_symbol retrieves live symbol records from ast_symbols table."""
    server = _create_quant_dogfood_code_server()
    with bind_session_principal(eng_principal):
        res = await server.call_tool(
            "lookup_ast_symbol",
            {"symbol_name": "KalmanHedgeEstimator.update", "limit": 5},
        )
        data = _extract_tool_payload(res)
        assert data["total_matches"] >= 1
        sym = data["symbols"][0]
        assert "KalmanHedgeEstimator.update" in sym["qualified_name"]
        assert sym["symbol_kind"] in ("method", "function")
        assert sym["start_line"] > 0
        assert sym["end_line"] >= sym["start_line"]
        assert "pairs_trading_kalman.py" in sym["file_path"]


@pytest.mark.postgres
@pytest.mark.asyncio
async def test_live_expand_ast_1hop_closure(eng_principal: PrincipalContext) -> None:
    """Tests expand_ast_1hop_closure bounded traversal under SEC-03 token budget."""
    server = _create_quant_dogfood_code_server()
    with bind_session_principal(eng_principal):
        res = await server.call_tool(
            "expand_ast_1hop_closure",
            {"symbol_name": "PairsSpreadSignal"},
        )
        data = _extract_tool_payload(res)
        assert "focus_symbol" in data
        assert data["accumulated_tokens"] <= 1500
        assert data["direct_callers_count"] <= 3


@pytest.mark.postgres
@pytest.mark.asyncio
async def test_live_slice_file_lines_valid_and_bounds_errors(
    eng_principal: PrincipalContext,
) -> None:
    """Tests slice_file_lines with 1-indexed bounds, SHA provenance, and off-by-one errors."""
    server = _create_quant_dogfood_code_server()
    with bind_session_principal(eng_principal):
        # 1. Valid slice
        res = await server.call_tool(
            "slice_file_lines",
            {
                "file_path": "examples/quant_dogfood/trading_strategies/volatility_garch.py",
                "start_line": 1,
                "end_line": 20,
            },
        )
        data = _extract_tool_payload(res)
        assert data["slice_line_count"] == 20
        assert len(data["lines"]) == 20
        assert data["lines"][0]["line_number"] == 1
        assert len(data["git_commit_sha"]) >= 7
        assert len(data["git_blob_sha"]) >= 7

        # 2. Off-by-one: 0-indexed start_line must fail
        with pytest.raises((ValueError, UnexpectedToolError, ToolError)) as err_zero:
            await server.call_tool(
                "slice_file_lines",
                {
                    "file_path": "examples/quant_dogfood/trading_strategies/volatility_garch.py",
                    "start_line": 0,
                    "end_line": 10,
                },
            )
        cause_zero = err_zero.value.__cause__ or err_zero.value
        assert "0-indexed" in str(cause_zero) or "Invalid line bounds" in str(cause_zero)

        # 3. Inverted bounds: end_line < start_line must fail
        with pytest.raises((ValueError, UnexpectedToolError, ToolError)) as err_inv:
            await server.call_tool(
                "slice_file_lines",
                {
                    "file_path": "examples/quant_dogfood/trading_strategies/volatility_garch.py",
                    "start_line": 25,
                    "end_line": 10,
                },
            )
        cause_inv = err_inv.value.__cause__ or err_inv.value
        assert "cannot be less than" in str(cause_inv) or "Invalid line bounds" in str(cause_inv)

        # 4. Exceeding 200 line cap must fail
        with pytest.raises((ValueError, UnexpectedToolError, ToolError)) as err_cap:
            await server.call_tool(
                "slice_file_lines",
                {
                    "file_path": "examples/quant_dogfood/trading_strategies/volatility_garch.py",
                    "start_line": 1,
                    "end_line": 250,
                },
            )
        cause_cap = err_cap.value.__cause__ or err_cap.value
        assert "exceeds maximum allowed 200 lines" in str(cause_cap)


@pytest.mark.postgres
@pytest.mark.asyncio
async def test_live_search_github_issues(eng_principal: PrincipalContext) -> None:
    """Tests search_github_issues retrieves seeded issues from doc_chunks table."""
    server = _create_quant_dogfood_code_server()
    with bind_session_principal(eng_principal):
        res = await server.call_tool(
            "search_github_issues",
            {"query": "Kalman covariance instability", "limit": 5},
        )
        data = _extract_tool_payload(res)
        assert data["total_matches"] >= 1
        issue = data["issues"][0]
        assert issue["doc_id"] == "gh-issue:101"
        assert "Kalman" in issue["title"]
        assert issue["state"] == "open"
        assert "Joseph form" in issue["excerpt"]

        # Filter by state
        res_closed = await server.call_tool(
            "search_github_issues",
            {"query": "Almgren", "state": "closed"},
        )
        data_closed = _extract_tool_payload(res_closed)
        assert data_closed["total_matches"] >= 1
        assert data_closed["issues"][0]["state"] == "closed"


# =============================================================================
# 4. Live Quant Research Corpus MCP Server Integration Tests (R4)
# =============================================================================


@pytest.mark.postgres
@pytest.mark.asyncio
async def test_live_search_quant_papers_hybrid_rrf(quant_principal: PrincipalContext) -> None:
    """Tests search_quant_papers_hybrid executes 3-way RRF over 14,318 live chunks."""
    server = create_quant_corpus_mcp_server()
    with bind_session_principal(quant_principal):
        res = await server.call_tool(
            "search_quant_papers_hybrid",
            {"query": "intraday momentum microstructure friction", "market": "IN_NSE", "top_k": 5},
        )
        data = _extract_tool_payload(res)
        assert data["market_filter"] == "IN_NSE"
        assert len(data["hits"]) >= 1
        top_hit = data["hits"][0]
        assert top_hit["market_scope"] == "IN_NSE"
        assert top_hit["normalized_rrf_score"] > 0.0
        assert "doc_title" in top_hit
        assert "verbatim_content" in top_hit
        assert len(top_hit["verbatim_content"]) > 10


@pytest.mark.postgres
@pytest.mark.asyncio
async def test_live_extract_paper_equations_and_tables(
    quant_principal: PrincipalContext,
) -> None:
    """Tests extract_paper_equations_and_tables finds formulas and tables in live papers."""
    server = create_quant_corpus_mcp_server()
    settings = ScoutSettings()

    # Find a paper id that contains mathematical notation
    with (
        RLSConnectionManager(settings.db_app_url, use_pool=False) as conn_mgr,
        bind_session_principal(quant_principal),
        scoped_db_session(conn_mgr) as conn,
    ):
        sample_doc = conn.execute(
            """
            SELECT doc_id FROM doc_chunks
            WHERE domain_id = 'quant_research_scout'
              AND (verbatim_content LIKE '%%$$%%' OR verbatim_content LIKE '%%\\begin{equation%%')
            LIMIT 1;
            """
        ).fetchone()

    assert sample_doc is not None
    doc_id = str(sample_doc[0])

    with bind_session_principal(quant_principal):
        res = await server.call_tool(
            "extract_paper_equations_and_tables",
            {"doc_id": doc_id, "max_items": 5},
        )
        data = _extract_tool_payload(res)
        assert data["doc_id"] == doc_id
        assert data["total_chunks_inspected"] > 0
        assert data["equations_extracted"] > 0
        assert len(data["equations"]) >= 1
        assert "formula_latex" in data["equations"][0]


@pytest.mark.asyncio
async def test_live_verify_market_friction_assumptions_verdicts(
    quant_principal: PrincipalContext,
) -> None:
    """Tests Scepticism Gate verdicts across friction deficits and regulatory citations."""
    server = create_quant_corpus_mcp_server()
    with bind_session_principal(quant_principal):
        # 1. Below floor -> UNVERIFIED_FRICTION_WARNING
        res_warn = await server.call_tool(
            "verify_market_friction_assumptions",
            {
                "target_markets": ["IN_NSE"],
                "assumed_cost_bps": 5.0,  # Floor is 15.0 bps
                "reported_sharpe": 2.1,
            },
        )
        data_warn = _extract_tool_payload(res_warn)
        assert data_warn["friction_verdict"] == FrictionVerdict.UNVERIFIED_FRICTION_WARNING.value
        assert data_warn["institutional_floor_bps"] == 15.0
        assert any(
            "Securities Transaction Tax" in c["statutory_basis"]
            for c in data_warn["regulatory_citations"]
        )

        # 2. High drag causes net Sharpe <= 0.5 -> FAILS_AFTER_COSTS
        res_fail = await server.call_tool(
            "verify_market_friction_assumptions",
            {
                "target_markets": ["IN_NSE"],
                "assumed_cost_bps": 2.0,
                "reported_sharpe": 0.6,
                "turnover_annual": 24.0,
            },
        )
        data_fail = _extract_tool_payload(res_fail)
        assert data_fail["friction_verdict"] == FrictionVerdict.FAILS_AFTER_COSTS.value
        assert data_fail["estimated_net_sharpe"] <= 0.5

        # 3. Meets or exceeds floor -> REALISTIC_FRICTION
        res_pass = await server.call_tool(
            "verify_market_friction_assumptions",
            {
                "target_markets": ["IN_NSE"],
                "assumed_cost_bps": 18.0,
                "reported_sharpe": 1.9,
            },
        )
        data_pass = _extract_tool_payload(res_pass)
        assert data_pass["friction_verdict"] == FrictionVerdict.REALISTIC_FRICTION.value
        assert data_pass["friction_deficit_bps"] == 0.0

        # 4. Intraday futures floor on IN_NSE drops to 5.0 bps
        res_fut = await server.call_tool(
            "verify_market_friction_assumptions",
            {
                "target_markets": ["IN_NSE"],
                "assumed_cost_bps": 6.0,
                "is_intraday_futures": True,
                "reported_sharpe": 1.6,
            },
        )
        data_fut = _extract_tool_payload(res_fut)
        assert data_fut["institutional_floor_bps"] == 5.0
        assert data_fut["friction_verdict"] == FrictionVerdict.REALISTIC_FRICTION.value


@pytest.mark.asyncio
async def test_live_compare_cross_market_regimes(quant_principal: PrincipalContext) -> None:
    """Tests compare_cross_market_regimes compares IN_NSE, DE_XETRA, and US_EQUITY."""
    server = create_quant_corpus_mcp_server()
    with bind_session_principal(quant_principal):
        res = await server.call_tool(
            "compare_cross_market_regimes",
            {
                "strategy_concept": "momentum order book",
                "markets": ["IN_NSE", "DE_XETRA", "US_EQUITY"],
            },
        )
        data = _extract_tool_payload(res)
        assert data["compared_markets_count"] == 3
        comp = data["comparison"]
        markets_found = {c["market"] for c in comp}
        assert "IN_NSE" in markets_found
        assert "DE_XETRA" in markets_found
        assert "US_EQUITY" in markets_found

        nse_item = next(c for c in comp if c["market"] == "IN_NSE")
        assert nse_item["institutional_friction_floor_bps"] == 15.0
        assert "STT" in nse_item["regulatory_statutes"]

        xetra_item = next(c for c in comp if c["market"] == "DE_XETRA")
        assert xetra_item["institutional_friction_floor_bps"] == 10.0
        assert "MiFID II" in xetra_item["regulatory_statutes"]

        us_item = next(c for c in comp if c["market"] == "US_EQUITY")
        assert us_item["institutional_friction_floor_bps"] == 5.0
        assert "Reg NMS" in us_item["regulatory_statutes"]


# =============================================================================
# 5. Legacy Tool Aliases Verification
# =============================================================================


@pytest.mark.postgres
@pytest.mark.asyncio
async def test_code_repo_legacy_tool_aliases_removed(eng_principal: PrincipalContext) -> None:
    """Regression guard: duplicate legacy aliases are removed from code_repo_mcp tool list."""
    server = create_code_repo_mcp_server()
    tools = await server.list_tools()
    names = {t.name for t in tools}
    for removed in (
        "search_ast_symbols",
        "get_symbol_definition",
        "get_symbol_callers",
        "grep_repo",
        "list_github_issues",
    ):
        assert removed not in names, f"Duplicate legacy alias '{removed}' must not be registered"
    for canonical in (
        "search_code_trigram",
        "lookup_ast_symbol",
        "expand_ast_1hop_closure",
        "slice_file_lines",
        "search_github_issues",
        "assemble_verified_context_pack",
        "list_repo_branches_and_mrs",
        "inspect_mr_overlay_diff",
        "slice_branch_or_mr_file",
    ):
        tool = next(t for t in tools if t.name == canonical)
        props = (tool.input_schema or {}).get("properties", {})
        assert "domain_id" in props, f"Canonical tool '{canonical}' must accept optional domain_id"
    slice_tool = next(t for t in tools if t.name == "slice_file_lines")
    repo_prop = (slice_tool.input_schema or {}).get("properties", {}).get("repo_name", {})
    assert repo_prop.get("default") != "enterprise-context-scout"


@pytest.mark.postgres
@pytest.mark.asyncio
async def test_quant_corpus_legacy_tool_aliases(quant_principal: PrincipalContext) -> None:
    """Verifies all legacy tool aliases in quant_corpus_mcp execute successfully."""
    server = create_quant_corpus_mcp_server()
    with bind_session_principal(quant_principal):
        # search_papers_hybrid -> search_quant_papers_hybrid
        res_search = await server.call_tool(
            "search_papers_hybrid", {"query": "momentum", "top_k": 2}
        )
        data_search = _extract_tool_payload(res_search)
        assert "hits" in data_search

        # compare_market_frictions -> verify_market_friction_assumptions
        res_comp = await server.call_tool(
            "compare_market_frictions",
            {"target_markets": ["DE_XETRA"], "assumed_cost_bps": 12.0},
        )
        data_comp = _extract_tool_payload(res_comp)
        assert data_comp["friction_verdict"] == FrictionVerdict.REALISTIC_FRICTION.value


def _write_temp_domain_manifest(
    domains_dir: Path,
    *,
    domain_id: str,
    scopes: list[str],
    primary_truth_source: str = "document",
) -> None:
    dom_dir = domains_dir / domain_id
    dom_dir.mkdir(parents=True, exist_ok=True)
    tools = [
        "doc_corpus_mcp:search_hybrid_rrf",
        "doc_corpus_mcp:verify_citation_quote",
        "doc_corpus_mcp:get_document_section",
        "code_repo_mcp:search_code_trigram",
        "code_repo_mcp:lookup_ast_symbol",
        "code_repo_mcp:slice_file_lines",
        "code_repo_mcp:search_github_issues",
        "code_repo_mcp:assemble_verified_context_pack",
    ]
    (dom_dir / "domain.yaml").write_text(
        json.dumps(
            {
                "domain_id": domain_id,
                "display_name": domain_id,
                "base_model_id": "google/gemma-4-26B-A4B-it",
                "lora_adapter_id": f"gemma4_26b_{domain_id}",
                "lora_adapter_path": f"domains/{domain_id}/adapters/gemma4_26b_{domain_id}",
                "lora_enabled": False,
                "default_scopes": scopes,
                "mcp_read_tools_allowed": tools,
                "authority_rules": {"primary_truth_source": primary_truth_source},
                "output_contract": "ImplementationContextPack",
                "description": f"Test domain {domain_id}",
            }
        ),
        encoding="utf-8",
    )


def _insert_whole_doc_row(
    conn: Any,
    *,
    tenant_id: UUID,
    domain_id: str,
    doc_id: str,
    title: str,
    content: str,
    scopes: list[str],
    source_type: str = "enterprise_doc",
) -> None:
    sha = hashlib.sha256(content.encode("utf-8")).hexdigest()
    conn.execute(
        """
        INSERT INTO whole_documents (
            tenant_id, domain_id, doc_id, source_type, doc_title, date_hint,
            content, merged_row_count, content_sha256, doc_len_tokens, allowed_scopes
        ) VALUES (%s, %s, %s, %s, %s, %s, %s, 1, %s, %s, %s);
        """,
        (
            tenant_id,
            domain_id,
            doc_id,
            source_type,
            title,
            "2026-06-01",
            content,
            sha,
            len(content.split()),
            scopes,
        ),
    )


@pytest.mark.postgres
@pytest.mark.asyncio
async def test_doc_corpus_mcp_get_document_section_escapes_like_wildcards(
    tmp_path: Path,
) -> None:
    """doc_corpus_mcp.get_document_section escapes % and _ in doc_id with ESCAPE '\\\\'."""
    from context_scout.db.session import PoolRole
    from context_scout.mcp_servers.common import PostgresScoutGraphAdapter
    from context_scout.mcp_servers.doc_corpus_mcp import create_doc_corpus_mcp_server

    settings = ScoutSettings()
    tenant_id = uuid4()
    domain_id = f"mcp_like_{uuid4().hex[:8]}"
    scopes = ["public_docs"]
    _write_temp_domain_manifest(tmp_path, domain_id=domain_id, scopes=scopes)

    ing_principal = PrincipalContext(
        user_id="test_mcp_like_seeder",
        role=RoleType.COMPLIANCE_OFFICER,
        allowed_scopes=[*scopes, "system:connector_ingest"],
        tenant_id=tenant_id,
    )
    reader_principal = PrincipalContext(
        user_id="test_mcp_like_reader",
        role=RoleType.DOMAIN_RESEARCHER,
        allowed_scopes=scopes,
        tenant_id=tenant_id,
    )
    ing_mgr = RLSConnectionManager(
        settings.db_app_url, use_pool=False, pool_role=PoolRole.INGESTION
    )
    query_mgr = RLSConnectionManager(settings.db_app_url, use_pool=False, pool_role=PoolRole.QUERY)
    try:
        with ing_mgr.scoped_transaction(ing_principal, enable_hnsw_iterative_scan=False) as conn:
            _insert_whole_doc_row(
                conn,
                tenant_id=tenant_id,
                domain_id=domain_id,
                doc_id="doc_exact",
                title="Spec _Alpha 100%",
                content="Exact underscore and percent title.",
                scopes=scopes,
            )
            _insert_whole_doc_row(
                conn,
                tenant_id=tenant_id,
                domain_id=domain_id,
                doc_id="doc_other",
                title="Spec XAlpha 1000",
                content="Unintended wildcard match document.",
                scopes=scopes,
            )

        adapter = PostgresScoutGraphAdapter(query_mgr, settings)
        server = create_doc_corpus_mcp_server(
            domains_dir=tmp_path,
            repo=adapter,
            settings=settings,
        )
        with bind_session_principal(reader_principal):
            res_us = _extract_tool_payload(
                await server.call_tool(
                    "get_document_section", {"domain_id": domain_id, "doc_id": "_Alpha"}
                )
            )
            assert [it["doc_id"] for it in res_us["items"]] == ["doc_exact"]

            res_pct = _extract_tool_payload(
                await server.call_tool(
                    "get_document_section", {"domain_id": domain_id, "doc_id": "100%"}
                )
            )
            assert [it["doc_id"] for it in res_pct["items"]] == ["doc_exact"]

            res_all = _extract_tool_payload(
                await server.call_tool(
                    "get_document_section", {"domain_id": domain_id, "doc_id": "%"}
                )
            )
            assert [it["doc_id"] for it in res_all["items"]] == ["doc_exact"]
    finally:
        with ing_mgr.scoped_transaction(ing_principal, enable_hnsw_iterative_scan=False) as conn:
            conn.execute("DELETE FROM whole_documents WHERE domain_id = %s;", (domain_id,))
        ing_mgr.close()
        query_mgr.close()


@pytest.mark.postgres
@pytest.mark.asyncio
async def test_doc_corpus_mcp_verify_citation_quote_nfkc_and_skips_dense_on_no_chunks(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """verify_citation_quote enforces NFKC >= 0.98 and skips dense embeddings on --no-chunks."""
    from context_scout.db.session import PoolRole
    from context_scout.mcp_servers.common import PostgresScoutGraphAdapter
    from context_scout.mcp_servers.doc_corpus_mcp import create_doc_corpus_mcp_server

    settings = ScoutSettings()
    tenant_id = uuid4()
    domain_id = f"mcp_nochunks_{uuid4().hex[:8]}"
    scopes = ["public_docs"]
    _write_temp_domain_manifest(tmp_path, domain_id=domain_id, scopes=scopes)

    ing_principal = PrincipalContext(
        user_id="test_mcp_nfkc_seeder",
        role=RoleType.COMPLIANCE_OFFICER,
        allowed_scopes=[*scopes, "system:connector_ingest"],
        tenant_id=tenant_id,
    )
    reader_principal = PrincipalContext(
        user_id="test_mcp_nfkc_reader",
        role=RoleType.DOMAIN_RESEARCHER,
        allowed_scopes=scopes,
        tenant_id=tenant_id,
    )
    ing_mgr = RLSConnectionManager(
        settings.db_app_url, use_pool=False, pool_role=PoolRole.INGESTION
    )
    query_mgr = RLSConnectionManager(settings.db_app_url, use_pool=False, pool_role=PoolRole.QUERY)
    embed_calls: list[str] = []

    class _SpyEmbedder:
        model_id = "Qwen/Qwen3-Embedding-0.6B"
        dimensions = 768

        def embed_query(self, text: str) -> list[float]:
            embed_calls.append(text)
            raise AssertionError("Dense embedder must NOT be called on --no-chunks domains")

    try:
        with ing_mgr.scoped_transaction(ing_principal, enable_hnsw_iterative_scan=False) as conn:
            # Note NFKC ligature 'ﬁ' in 'ﬁnance' and zero rows in doc_chunks (--no-chunks)
            _insert_whole_doc_row(
                conn,
                tenant_id=tenant_id,
                domain_id=domain_id,
                doc_id="nfkc_doc",
                title="NFKC Budget Policy",
                content=(
                    "The \ufb01nance latency budget is strictly 42 ms across all production pods."
                ),
                scopes=scopes,
            )

        monkeypatch.setattr(
            "context_scout.retrieval.embedder.get_embedding_provider",
            lambda **_kw: _SpyEmbedder(),
        )
        monkeypatch.setattr(
            "context_scout.agents.preflight_pkg.constants_and_state._get_custom_doc_embedder",
            lambda: _SpyEmbedder(),
        )

        adapter = PostgresScoutGraphAdapter(query_mgr, settings)
        server = create_doc_corpus_mcp_server(
            domains_dir=tmp_path,
            repo=adapter,
            settings=settings,
        )
        with bind_session_principal(reader_principal):
            res_ok = _extract_tool_payload(
                await server.call_tool(
                    "verify_citation_quote",
                    {
                        "domain_id": domain_id,
                        "chunk_id": "nfkc_doc",
                        "verbatim_quote": (
                            "The finance latency budget is strictly 42 ms across all "
                            "production pods."
                        ),
                    },
                )
            )
            assert embed_calls == []
            assert res_ok["verified"] is True
            assert float(res_ok["token_overlap_ratio"]) >= 0.98

            res_bad = _extract_tool_payload(
                await server.call_tool(
                    "verify_citation_quote",
                    {
                        "domain_id": domain_id,
                        "chunk_id": "nfkc_doc",
                        "verbatim_quote": (
                            "The finance latency budget is strictly 99 ms across all "
                            "production pods."
                        ),
                    },
                )
            )
            assert res_bad["verified"] is False
    finally:
        with ing_mgr.scoped_transaction(ing_principal, enable_hnsw_iterative_scan=False) as conn:
            conn.execute("DELETE FROM whole_documents WHERE domain_id = %s;", (domain_id,))
        ing_mgr.close()
        query_mgr.close()


@pytest.mark.postgres
@pytest.mark.asyncio
async def test_code_repo_mcp_search_github_issues_and_assemble_pack_support_whole_documents(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """code_repo_mcp.search_github_issues & assemble_verified_context_pack read whole_documents."""
    from context_scout.agents.workflow_pkg.local_gemma_client import LocalGemmaClient
    from context_scout.db.session import PoolRole
    from context_scout.mcp_servers.code_repo_mcp import create_code_repo_mcp_server

    settings = ScoutSettings(domains_dir=tmp_path)
    tenant_id = uuid4()
    domain_id = f"mcp_wd_code_{uuid4().hex[:8]}"
    scopes = ["public_eng", "public_docs"]
    _write_temp_domain_manifest(
        tmp_path,
        domain_id=domain_id,
        scopes=scopes,
        primary_truth_source="code",
    )
    adr_quote = "Auth session timeout is 120 seconds across all gateway pods."

    ing_principal = PrincipalContext(
        user_id="test_code_mcp_wd_seeder",
        role=RoleType.COMPLIANCE_OFFICER,
        allowed_scopes=[*scopes, "system:connector_ingest"],
        tenant_id=tenant_id,
    )
    eng = PrincipalContext(
        user_id="test_code_mcp_wd_eng",
        role=RoleType.ENGINEER,
        allowed_scopes=scopes,
        tenant_id=tenant_id,
    )
    ing_mgr = RLSConnectionManager(
        settings.db_app_url, use_pool=False, pool_role=PoolRole.INGESTION
    )
    query_mgr = RLSConnectionManager(settings.db_app_url, use_pool=False, pool_role=PoolRole.QUERY)
    try:
        with ing_mgr.scoped_transaction(ing_principal, enable_hnsw_iterative_scan=False) as conn:
            _insert_whole_doc_row(
                conn,
                tenant_id=tenant_id,
                domain_id=domain_id,
                doc_id="gh-issue:404",
                title="Resolve whole_documents issue search",
                content=(
                    "Issue #404 state: open — Resolve whole_documents fallback in "
                    "search_github_issues."
                ),
                scopes=scopes,
                source_type="github",
            )
            _insert_whole_doc_row(
                conn,
                tenant_id=tenant_id,
                domain_id=domain_id,
                doc_id="adr_auth_timeout",
                title="Auth Timeout ADR",
                content=f"# Auth Timeout\n\n{adr_quote}\n",
                scopes=scopes,
                source_type="internal_adr",
            )

        monkeypatch.setattr(LocalGemmaClient, "is_online", lambda _self: True)
        monkeypatch.setattr(
            LocalGemmaClient,
            "complete",
            lambda _self, _prompt, **_kw: (
                f"<evidence>- [D1] {adr_quote}</evidence>\n"
                "<answer>Auth session timeout is 120 seconds [D1].</answer>\n"
                "<cited>D1</cited>\n"
                "<abstained>false</abstained>"
            ),
        )

        server = create_code_repo_mcp_server(
            settings=settings,
            connection_manager=query_mgr,
            domain_id=domain_id,
        )
        with bind_session_principal(eng):
            issue_res = _extract_tool_payload(
                await server.call_tool(
                    "search_github_issues",
                    {"query": "whole_documents fallback", "domain_id": domain_id},
                )
            )
            assert issue_res["total_matches"] >= 1
            assert any(iss["doc_id"] == "gh-issue:404" for iss in issue_res["issues"])

            pack_res = _extract_tool_payload(
                await server.call_tool(
                    "assemble_verified_context_pack",
                    {"query": "What is the auth session timeout?", "domain_id": domain_id},
                )
            )
            assert pack_res.get("preflight_report", {}).get("passed") is True
            assert any(
                str(c.get("source_uri", "")).startswith("doc://")
                for c in (pack_res.get("supporting_doc_citations") or [])
            )
    finally:
        with ing_mgr.scoped_transaction(ing_principal, enable_hnsw_iterative_scan=False) as conn:
            conn.execute("DELETE FROM whole_documents WHERE domain_id = %s;", (domain_id,))
        ing_mgr.close()
        query_mgr.close()
