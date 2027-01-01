"""Clean-checkout PG17 seed parity helpers for the full 60-case authenticity suite (ECS-214)."""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Any
from uuid import NAMESPACE_URL, UUID, uuid4, uuid5

import psycopg

from context_scout.cli_pkg.seed_helpers import (
    _chunk_and_embed_docs,
    _discover_public_demo_docs,
)
from context_scout.db.repositories import PostgresRLSRepository
from context_scout.db.schema import (
    ASTEdgeRecord,
    ASTSymbolRecord,
    CodeFileRecord,
    DocChunkRecord,
)
from context_scout.ingestion.git_merkle_indexer import compute_git_blob_sha
from context_scout.retrieval.embedder import get_embedding_provider
from context_scout.schemas.contracts import DEFAULT_TENANT_ID


def seed_clean_checkout_enterprise_docs(
    conn: psycopg.Connection[tuple[object, ...]],
    repo: PostgresRLSRepository,
    repo_root: Path,
) -> None:
    """Indexes tracked public Markdown docs and 5-stage gate overview for clean CI checkouts."""
    domain_id = "enterprise_docs_scout"
    existing_rows = conn.execute(
        "SELECT chunk_id, doc_id FROM doc_chunks WHERE domain_id = %s",
        (domain_id,),
    ).fetchall()
    existing_chunk_ids: set[UUID] = {
        r[0] if isinstance(r[0], UUID) else UUID(str(r[0])) for r in existing_rows
    }
    existing_doc_ids: set[str] = {str(r[1]) for r in existing_rows}

    embedder = get_embedding_provider(dimensions=768)
    scopes = [
        "public",
        "public_eng",
        "public_docs",
        "corpus:enterprise_docs",
        "domain:enterprise_docs_scout",
    ]
    doc_paths = _discover_public_demo_docs(repo_root)
    _files_extracted, doc_records = _chunk_and_embed_docs(
        domain_id=domain_id,
        doc_paths=doc_paths,
        source_root=repo_root,
        allowed_scopes=scopes,
        tenant_id=DEFAULT_TENANT_ID,
        embedder=embedder,
    )
    for rec in doc_records:
        if rec.chunk_id not in existing_chunk_ids:
            repo.insert_doc_chunk(conn, rec)
            existing_chunk_ids.add(rec.chunk_id)
            existing_doc_ids.add(rec.doc_id)

    gate_doc_id = "doc-preflight-5stage-validation"
    if gate_doc_id not in existing_doc_ids:
        title = "Five-Stage Pre-Flight Validation Gate and Anti-Hallucination Controls"
        heading = "5-Stage Pre-Flight Citation & AST Verification"
        content = (
            "The 5-stage Pre-Flight Validation Gate prevents hallucinated code and fabricated "
            "citations before any synthesis response or handoff pack is emitted: "
            "(1) Tree-sitter AST syntax verification (0 syntax errors), "
            "(2) AST symbol resolution and closure verification, "
            "(3) calibrated 3-way RRF hybrid relevance threshold check, "
            "(4) kernel RBAC/RLS scope containment check, and "
            "(5) verbatim citation NFKC quote overlap plus ClaimVerifier anchoring. "
            "Whenever evidence is missing or checks fail after $0 local bounce-back, the "
            "pipeline must abstain deterministically with paid_tokens_spent=0."
        )
        emb = [
            float(x) for x in embedder.embed_text(f"{title} {heading} {content}", is_query=False)
        ]
        repo.insert_doc_chunk(
            conn,
            DocChunkRecord(
                chunk_id=uuid5(NAMESPACE_URL, f"{domain_id}:{gate_doc_id}"),
                domain_id=domain_id,
                doc_id=gate_doc_id,
                doc_title=title,
                source_uri="urn:enterprise_docs_scout:doc-preflight-5stage-validation",
                market_scope="ENTERPRISE_DOC",
                published_date=date(2026, 2, 1),
                authority_weight=1.1,
                section_heading=heading,
                contextual_header=f"{title} | {heading}",
                verbatim_content=content,
                metadata_json={"seeded_by": "clean_checkout_parity"},
                allowed_scopes=scopes,
                embedding=emb,
            ),
        )


def seed_clean_checkout_data_engineering(
    conn: psycopg.Connection[tuple[object, ...]],
    repo: PostgresRLSRepository,
) -> None:
    """Seeds missing data engineering technical reference chunks on clean CI checkouts."""
    domain_id = "data_engineering_scout"
    existing_doc_ids = {
        str(row[0])
        for row in conn.execute(
            "SELECT doc_id FROM doc_chunks WHERE domain_id = %s",
            (domain_id,),
        ).fetchall()
    }
    specs: list[tuple[str, str, str, str, str]] = [
        (
            "de-iceberg-delete-compaction",
            "Apache Iceberg Delete Files, Merge-on-Read, and Compaction",
            "urn:data_engineering_scout:iceberg-delete-compaction",
            "Equality Deletes, Position Deletes & Rewrite Compaction",
            (
                "Apache Iceberg supports row-level updates and deletes via merge-on-read delete "
                "files: position deletes pinpoint exact data file paths and row positions, while "
                "equality deletes match rows by specified column keys across files. Accumulating "
                "equality and position delete files slows merge-on-read scans because readers must "
                "anti-join deletes at query time; running rewrite_data_files compaction merges "
                "base Parquet files with pending delete files into clean compacted snapshots."
            ),
        ),
        (
            "de-delta-protocol-acid-log",
            "Delta Lake Transaction Log Protocol and Optimistic Concurrency",
            "urn:data_engineering_scout:delta-protocol-acid-log",
            "Transaction Log Protocol & ACID Commits",
            (
                "Delta Lake enforces ACID transactions and serializable optimistic concurrency "
                "control through its ordered JSON transaction log under _delta_log/. Readers "
                "reconstruct consistent table snapshots from atomic commit log versions and "
                "Parquet checkpoints, while concurrent writers detect conflicting file actions "
                "during commit validation and retry safely without corrupting table isolation."
            ),
        ),
        (
            "de-dbt-incremental-schema-merge",
            "dbt Incremental Models, Merge Strategies, and on_schema_change",
            "urn:data_engineering_scout:dbt-incremental-schema-merge",
            "is_incremental(), unique_key, & Schema Evolution",
            (
                "dbt incremental models use the Jinja macro is_incremental() to filter source rows "
                "to new or updated records after the initial full refresh. Configuring unique_key "
                "controls whether dbt executes a merge upsert strategy or partition-level "
                "insert_overwrite strategy, while on_schema_change (such as append_new_columns "
                "or sync_all_columns) governs how target warehouse columns evolve safely."
            ),
        ),
        (
            "de-spark-flink-streaming-watermarks",
            "Spark Structured Streaming and Apache Flink Event-Time Watermarks",
            "urn:data_engineering_scout:spark-flink-streaming-watermarks",
            "Watermarking & Bounded Window State",
            (
                "Both Spark Structured Streaming (withWatermark) and Apache Flink "
                "(WatermarkStrategy) track event-time progress using watermarks equal to max "
                "observed event time minus a lateness threshold. Watermarks decide when stateful "
                "tumbling or sliding windows can emit final results and evict old intermediate "
                "state so late-arriving events are handled cleanly while operator state bounds."
            ),
        ),
        (
            "de-postgres-debezium-replication-wal-slot",
            "PostgreSQL Logical Replication Slots, pg_wal Retention, and Debezium CDC",
            "urn:data_engineering_scout:postgres-debezium-replication-wal-slot",
            "pg_wal Growth, Replication Slots & MVCC WAL Retention",
            (
                "Debezium PostgreSQL CDC connectors consume changes from a durable logical "
                "replication slot tracked in pg_replication_slots. If a Debezium consumer stops "
                "reading or acknowledging confirmed_flush_lsn, Postgres retains every unconsumed "
                "WAL segment in pg_wal indefinitely and holds back MVCC catalogxmin cleanup, "
                "filling primary disk until the slot advances or an inactive slot is dropped."
            ),
        ),
        (
            "de-iceberg-vs-delta-snapshot-metadata",
            "Comparing Apache Iceberg vs Delta Lake Transaction Logs and Metadata Layout",
            "urn:data_engineering_scout:iceberg-vs-delta-snapshot-metadata",
            "Snapshot Metadata Layout Comparison",
            (
                "Apache Iceberg organizes table snapshots hierarchically across metadata.json "
                "files pointing to manifest lists and per-file manifest files tracking column "
                "statistics and partition bounds, whereas Delta Lake records ordered "
                "append/remove actions as JSON files inside _delta_log/ periodically compacted "
                "into Parquet checkpoints. Both metadata layouts provide ACID snapshot isolation."
            ),
        ),
        (
            "de-pacelc-cap-extension",
            "CAP Theorem and PACELC Latency vs Consistency Extensions",
            "urn:data_engineering_scout:pacelc-cap-extension",
            "PACELC Trade-Offs Under Normal Operation",
            (
                "While the CAP theorem states that during a network Partition (P) a distributed "
                "store trades Availability (A) against linearizable Consistency (C), the PACELC "
                "extension adds the Else clause: during normal partition-free operation (E), "
                "distributed databases still trade low Latency (L) against strict Consistency (C)."
            ),
        ),
    ]
    missing = [s for s in specs if s[0] not in existing_doc_ids]
    if not missing:
        return
    embedder = get_embedding_provider(dimensions=768)
    vecs = [
        [float(x) for x in v]
        for v in embedder.embed_batch(
            [f"{title} {heading} {content}" for _id, title, _uri, heading, content in missing],
            is_query=False,
        )
    ]
    scopes = [
        "public",
        "public_docs",
        "public_eng",
        "domain:data_engineering",
        "domain:data_engineering_scout",
    ]
    for (doc_id, title, uri, heading, content), vec in zip(missing, vecs, strict=True):
        repo.insert_doc_chunk(
            conn,
            DocChunkRecord(
                chunk_id=uuid5(NAMESPACE_URL, f"{domain_id}:{doc_id}"),
                domain_id=domain_id,
                doc_id=doc_id,
                doc_title=title,
                source_uri=uri,
                market_scope="ENTERPRISE_DOC",
                published_date=date(2026, 2, 1),
                authority_weight=1.1,
                section_heading=heading,
                contextual_header=f"{title} | {heading}",
                verbatim_content=content,
                metadata_json={"seeded_by": "clean_checkout_parity"},
                allowed_scopes=scopes,
                embedding=vec,
            ),
        )


def seed_clean_checkout_polyglot(
    conn: psycopg.Connection[tuple[object, ...]],
    repo: PostgresRLSRepository,
) -> None:
    """Seeds watchfiles (Rust), ky (TypeScript), httpx Limits (Python), and Go+SQL RLS fixtures."""
    domain_id = "polyglot_code_scout"
    existing_files = {
        (str(row[0]), str(row[1]))
        for row in conn.execute(
            "SELECT repo_name, file_path FROM code_files WHERE domain_id = %s",
            (domain_id,),
        ).fetchall()
    }
    commit_sha = "a1b2c3d4e5f6a1b2c3d4e5f6a1b2c3d4e5f6a1b2"
    scopes = ["public", "public_eng"]
    embedder = get_embedding_provider(dimensions=768)

    sym_lookup: dict[str, UUID] = {}

    def _add_file_with_symbols(
        *,
        repo_name: str,
        file_path: str,
        language: str,
        raw_content: str,
        symbols: list[tuple[str, str, int, int, str, str, str]],
    ) -> None:
        if (repo_name, file_path) in existing_files:
            return
        file_id = uuid5(NAMESPACE_URL, f"{domain_id}:{repo_name}:{file_path}")
        repo.insert_code_file(
            conn,
            CodeFileRecord(
                file_id=file_id,
                domain_id=domain_id,
                repo_name=repo_name,
                file_path=file_path,
                git_commit_sha=commit_sha,
                git_blob_sha=compute_git_blob_sha(raw_content.encode("utf-8")),
                language=language,
                allowed_scopes=scopes,
                raw_content=raw_content,
                line_count=len(raw_content.splitlines()),
            ),
        )
        vecs = [
            [float(x) for x in v]
            for v in embedder.embed_batch(
                [emb_txt for *_rest, emb_txt in symbols],
                is_query=False,
            )
        ]
        for (qname, kind, s_line, e_line, skel, summary, _emb_txt), vec in zip(
            symbols, vecs, strict=True
        ):
            sid = uuid5(NAMESPACE_URL, f"{domain_id}:{repo_name}:{qname}")
            sym_lookup[qname] = sid
            repo.insert_ast_symbol(
                conn,
                ASTSymbolRecord(
                    symbol_id=sid,
                    file_id=file_id,
                    domain_id=domain_id,
                    qualified_name=qname,
                    symbol_kind=kind,
                    start_line=s_line,
                    end_line=e_line,
                    signature_skeleton=skel,
                    contextual_summary=summary,
                    allowed_scopes=scopes,
                    embedding=vec,
                ),
            )

    # 1. Rust watchfiles src/lib.rs (A-POLY-02)
    rust_src = (
        "pub struct RustNotify {\n"
        "    pub paths: Vec<String>,\n"
        "}\n\n"
        "pub fn map_watch_error(err: &str) -> String {\n"
        '    format!("PyErr(notify::Error): {}", err)\n'
        "}\n\n"
        "pub fn watch(path: &str) -> Result<Vec<String>, String> {\n"
        "    if path.is_empty() {\n"
        '        return Err(map_watch_error("empty watch path"));\n'
        "    }\n"
        "    Ok(vec![path.to_string()])\n"
        "}\n"
    )
    _add_file_with_symbols(
        repo_name="samuelcolvin/watchfiles",
        file_path="src/lib.rs",
        language="rust",
        raw_content=rust_src,
        symbols=[
            (
                "watchfiles.RustNotify",
                "class",
                1,
                3,
                "pub struct RustNotify",
                "Rust notify watcher struct streaming filesystem events to Python.",
                "watchfiles src/lib.rs RustNotify notify watch filesystem events",
            ),
            (
                "watchfiles.map_watch_error",
                "function",
                5,
                7,
                "pub fn map_watch_error(err: &str) -> String",
                "Translates notify::Error values into Python PyErr error strings.",
                "watchfiles src/lib.rs map_watch_error notify::Error PyErr translate",
            ),
            (
                "watchfiles.watch",
                "function",
                9,
                14,
                "pub fn watch(path: &str) -> Result<Vec<String>, String>",
                "Streams filesystem change batches and maps notify errors via map_watch_error.",
                "watchfiles src/lib.rs watch stream filesystem events to Python",
            ),
        ],
    )
    if "watchfiles.watch" in sym_lookup and "watchfiles.map_watch_error" in sym_lookup:
        repo.insert_ast_edge(
            conn,
            ASTEdgeRecord(
                edge_id=uuid4(),
                domain_id=domain_id,
                source_symbol_id=sym_lookup["watchfiles.watch"],
                target_qualified_name="watchfiles.map_watch_error",
                target_symbol_id=sym_lookup["watchfiles.map_watch_error"],
                edge_kind="CALLS",
                allowed_scopes=scopes,
            ),
        )

    # 2. TypeScript ky source/core/Ky.ts (A-POLY-03)
    ky_src = (
        "export interface RetryOptions {\n"
        "  limit: number;\n"
        "  delayMs: number;\n"
        "}\n\n"
        "export class Ky {\n"
        "  public calculateRetryDelay(attempt: number, options: RetryOptions): number {\n"
        "    return Math.min(options.delayMs * Math.pow(2, attempt), 30000);\n"
        "  }\n\n"
        "  public async executeWithRetry(url: string, options: RetryOptions): Promise<string> {\n"
        "    let attempt = 0;\n"
        "    while (attempt < options.limit) {\n"
        "      const delay = this.calculateRetryDelay(attempt, options);\n"
        '      if (delay >= 0 && url.startsWith("http")) {\n'
        "        return url;\n"
        "      }\n"
        "      attempt += 1;\n"
        "    }\n"
        '    throw new Error("timeout retry limit exceeded");\n'
        "  }\n"
        "}\n"
    )
    _add_file_with_symbols(
        repo_name="sindresorhus/ky",
        file_path="source/core/Ky.ts",
        language="typescript",
        raw_content=ky_src,
        symbols=[
            (
                "source.core.Ky.Ky",
                "class",
                6,
                22,
                "export class Ky",
                "TypeScript Ky HTTP fetch client with exponential retry timing and timeout guard.",
                "TypeScript ky source/core/Ky.ts Ky class retry delay timeout fetch",
            ),
        ],
    )

    # 3. Python httpx httpx/_config.py (A-POLY-04)
    httpx_cfg_src = (
        "class Limits:\n"
        '    """Connection pool configuration limits for HTTPX transports."""\n\n'
        "    def __init__(\n"
        "        self,\n"
        "        *,\n"
        "        max_connections: int | None = None,\n"
        "        max_keepalive_connections: int | None = None,\n"
        "        keepalive_expiry: float | None = 5.0,\n"
        "    ) -> None:\n"
        "        self.max_connections = max_connections\n"
        "        self.max_keepalive_connections = max_keepalive_connections\n"
        "        self.keepalive_expiry = keepalive_expiry\n"
    )
    _add_file_with_symbols(
        repo_name="encode/httpx",
        file_path="httpx/_config.py",
        language="python",
        raw_content=httpx_cfg_src,
        symbols=[
            (
                "httpx._config.Limits",
                "class",
                1,
                13,
                "class Limits:",
                "Configures max_connections, max_keepalive_connections, and keepalive_expiry.",
                "httpx/_config.py Limits max_connections max_keepalive_connections keepalive",
            ),
        ],
    )

    # 4. Go gateway + SQL RLS (A-POLY-06)
    go_src = (
        "package services\n\n"
        "type GatewayConfig struct {\n"
        "    ProjectID string\n"
        "    MaxTokens int\n"
        "}\n\n"
        "type GatewayServer struct {\n"
        "    Config GatewayConfig\n"
        "}\n\n"
        "func NewGatewayServer(cfg GatewayConfig) *GatewayServer {\n"
        "    return &GatewayServer{Config: cfg}\n"
        "}\n\n"
        "func (s *GatewayServer) VerifyPrincipalScope(scope string) bool {\n"
        "    return len(scope) > 0 && s.Config.MaxTokens > 0\n"
        "}\n"
    )
    sql_src = (
        "CREATE TABLE tenant_accounts (\n"
        "    account_id UUID PRIMARY KEY,\n"
        "    tenant_scope TEXT NOT NULL,\n"
        "    max_daily_notional_usd NUMERIC(18, 2) NOT NULL\n"
        ");\n\n"
        "CREATE TABLE execution_orders (\n"
        "    order_id UUID PRIMARY KEY,\n"
        "    account_id UUID NOT NULL REFERENCES tenant_accounts(account_id),\n"
        "    instrument_symbol TEXT NOT NULL,\n"
        "    order_qty NUMERIC(18, 4) NOT NULL\n"
        ");\n\n"
        "CREATE OR REPLACE FUNCTION verify_tenant_margin(p_account_id UUID, p_notional NUMERIC)\n"
        "RETURNS BOOLEAN LANGUAGE plpgsql AS $$\n"
        "BEGIN\n"
        "    RETURN p_notional <= 1000000.0;\n"
        "END;\n"
        "$$;\n\n"
        "CREATE POLICY tenant_isolation_policy ON execution_orders\n"
        "    USING (account_id IS NOT NULL);\n"
    )
    _add_file_with_symbols(
        repo_name="enterprise_gitlab_ops",
        file_path="services/gateway.go",
        language="go",
        raw_content=go_src,
        symbols=[
            (
                "services.GatewayServer",
                "class",
                8,
                10,
                "type GatewayServer struct",
                "Go gateway server enforcing tenant and principal scope authorization.",
                "enterprise_gitlab_ops services/gateway.go GatewayServer scope tenant",
            ),
            (
                "services.NewGatewayServer",
                "function",
                12,
                14,
                "func NewGatewayServer(cfg GatewayConfig) *GatewayServer",
                "Constructs a GatewayServer bound to a GatewayConfig.",
                "enterprise_gitlab_ops services/gateway.go NewGatewayServer",
            ),
            (
                "services.GatewayServer.VerifyPrincipalScope",
                "method",
                16,
                18,
                "func (s *GatewayServer) VerifyPrincipalScope(scope string) bool",
                "Validates principal scope aligned with tenant_accounts RLS.",
                "enterprise_gitlab_ops services/gateway.go VerifyPrincipalScope tenant scope RLS",
            ),
        ],
    )
    _add_file_with_symbols(
        repo_name="enterprise_gitlab_ops",
        file_path="schema/ledger_rls.sql",
        language="sql",
        raw_content=sql_src,
        symbols=[
            (
                "schema.ledger_rls.tenant_accounts",
                "type_alias",
                1,
                22,
                "CREATE TABLE tenant_accounts (account_id UUID, tenant_scope TEXT, ...)",
                "PostgreSQL RLS policy enforcing tenant isolation on tenant_accounts.",
                (
                    "enterprise_gitlab_ops schema/ledger_rls.sql "
                    "tenant_accounts tenant_isolation_policy RLS"
                ),
            ),
        ],
    )
    if (
        "services.GatewayServer.VerifyPrincipalScope" in sym_lookup
        and "schema.ledger_rls.tenant_accounts" in sym_lookup
    ):
        edge_kwargs: dict[str, Any] = {
            "edge_id": uuid4(),
            "domain_id": domain_id,
            "source_symbol_id": sym_lookup["services.GatewayServer.VerifyPrincipalScope"],
            "target_qualified_name": "schema.ledger_rls.tenant_accounts",
            "target_symbol_id": sym_lookup["schema.ledger_rls.tenant_accounts"],
            "edge_kind": "CALLS",
            "allowed_scopes": scopes,
            "is_cross_repo": False,
        }
        repo.insert_ast_edge(conn, ASTEdgeRecord(**edge_kwargs))
