# Enterprise Context Scout

[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.11%E2%80%933.13-3776AB.svg)](pyproject.toml)
[![PostgreSQL](https://img.shields.io/badge/PostgreSQL%2017-30%2F30%20FORCE%20RLS-336791.svg)](docs/SECURITY_AND_GOVERNANCE.md)
[![MCP](https://img.shields.io/badge/MCP-Stateless%20HTTP%202026--07--28-6B4FBB.svg)](https://github.com/himanshu2408/enterprise-context-scout/wiki/MCP-and-API-Integration)
[![OWASP](https://img.shields.io/badge/OWASP%20Agentic-ASI01%E2%80%93ASI10%20Verified-2E8540.svg)](reports/v1_ga_release_scorecard.md)

**Enterprise Context Scout** is a self-hosted, permission-aware context server that lets coding agents, IDE MCP clients, and internal engineering assistants search polyglot codebases, Confluence wikis, Jira issues, and local documentation without sending your data to third-party RAG services or burning frontier API tokens on multi-turn grep loops. Built for platform, security, and engineering teams operating in private VPCs or air-gapped Kubernetes clusters (`v1.3.0`), it enforces tenant and ACL permissions inside PostgreSQL 17, verifies every cited file slice and document quote before returning context, and abstains at `$0.00` external API spend when evidence is missing.

![Seeded React Workbench executing a 4-stage federated query with zero external network egress](docs/assets/workbench-query.png)
![Air-gapped inline SVG Architecture Dependency Map rendered from PostgreSQL 17 AST edges](docs/assets/workbench-architecture.png)

*Real screenshots captured locally against the seeded PostgreSQL 17 demo corpora (`0` external requests, `0` console errors).*

---

## Zero-Key 3-Command Quickstart

**Prerequisites:** [`uv`](https://docs.astral.sh/uv/), Python `3.11–3.13`, Node.js `20+`, and Docker.

The default `.env.example` pairs **`SCOUT_EMBEDDING_MODEL_ID=Qwen/Qwen3-Embedding-0.6B`** with **`SCOUT_EMBEDDING_DIMENSIONS=768`** (Apache-2.0, `768d` MRL, real neural embeddings — **no Hugging Face login required**).

```bash
# 1. Install dependencies and copy default local configuration
uv sync --extra dev --extra retrieval-v3 && npm --prefix web-ui ci && cp .env.example .env

# 2. Start PostgreSQL 17 (:54329), apply migrations (0001–0037), and seed 4 demo corpora
docker compose up -d postgres && uv run context-scout seed-demo

# 3. Start the FastAPI + Stateless Streamable HTTP MCP server (:8080)
uv run uvicorn context_scout.api.main:app --env-file .env --host 127.0.0.1 --port 8080
```

- **Optional UI:** Run `npm --prefix web-ui run dev` in a second terminal and open `http://127.0.0.1:5173`.
- **Optional `google/embeddinggemma-2` (`768d`):** Accept its Hugging Face license, run `uv run hf auth login` (or export `HF_TOKEN`), and set `SCOUT_EMBEDDING_MODEL_ID=google/embeddinggemma-2` with `SCOUT_EMBEDDING_DIMENSIONS=768`.

---

## Index Your Own Repo or Docs Folder in 60 Seconds

```bash
# Index a folder or single file of docs (.md, .pdf, .html, .txt, ...) into whole-doc hybrid search
uv run context-scout ingest-docs ./examples/sample_corpora/data_engineering --domain my_docs_v3

# Or register and incrementally index a local code repository (Git Merkle + polyglot AST)
uv run context-scout init-domain --domain-id my_service --kind code --source-dir /path/to/repo
uv run context-scout sync --domain-id my_service
```

*(Add `--build-bm25s` to `ingest-docs` for the optional SQL-scoped `bm25s` lexical channel, or `--scope` to override default ACL scopes.)*

### Connect Cursor, Claude Code, or VS Code via MCP (`2026-07-28`)

Add both Stateless Streamable HTTP MCP endpoints to `.cursor/mcp.json`, `.mcp.json` (Claude Code), or `.vscode/mcp.json`:

```json
{
  "mcpServers": {
    "context-scout-code": {
      "type": "http",
      "url": "http://127.0.0.1:8080/mcp/code/mcp",
      "headers": { "Authorization": "Bearer ${CONTEXT_SCOUT_TOKEN}" }
    },
    "context-scout-docs": {
      "type": "http",
      "url": "http://127.0.0.1:8080/mcp/docs/mcp",
      "headers": { "Authorization": "Bearer ${CONTEXT_SCOUT_TOKEN}" }
    }
  }
}
```

<details>
<summary>Mint a local development Bearer token & run a grounded query</summary>

```bash
curl -sf http://127.0.0.1:8080/api/v1/health/ready

export CONTEXT_SCOUT_TOKEN=$(curl -sf -X POST http://127.0.0.1:8080/api/v1/auth/session \
  -H "Content-Type: application/json" \
  -d '{"user_id":"local_dev","role":"engineer","allowed_scopes":["public","public_eng","public_docs","domain:code_architecture_scout","domain:enterprise_docs_scout"]}' \
  | python3 -c "import sys,json; print(json.load(sys.stdin)['access_token'])")

curl -sf -X POST http://127.0.0.1:8080/api/v1/scout/query \
  -H "Authorization: Bearer ${CONTEXT_SCOUT_TOKEN}" \
  -H "Content-Type: application/json" \
  -d '{"domain_id":"code_architecture_scout","prompt":"How does RLSConnectionManager enforce PostgreSQL 17 FORCE RLS?"}'
```

</details>

---

## Measured Results Snapshot

| Benchmark | Headline Result | Scope & Disclosure | Details |
| :--- | :--- | :--- | :--- |
| **Unseen Multi-Repo PR A/B** | **`81.96%` median input token savings** (`4,898` vs `26,509`); **`30/30`** File & Symbol `Recall@5` | `N=30` real merged PRs (`httpx`, `click`), `0` repo overlap with training | [`unseen_repo_ab_report.md`](reports/unseen_repo_ab_report.md) |
| **Enterprise RAG at `512k` Scale** | **`76.99%` raw / `75.18%` adj** (All-500); **`0` live ACL leaks** | `EnterpriseRAG-Bench` public `N=500` (not blind), `511,958` PG17 docs, GPU synthesis | [`BENCHMARKS_AND_ENGINEERING_LOG.md`](docs/BENCHMARKS_AND_ENGINEERING_LOG.md) |
| **10,000-Page Enterprise Wiki** | **`10/10`** conflicts; **`27/27`** freshness supersession; **`0/51`** wrongful refusals; **`12/12`** RBAC zero-leak (`541.16 ms` p50) | `N=71` queries across 4 roles over `10,000` PG17 pages (`67,270` sections, `76` tables) | [`enterprise_wiki_10k_qualification.md`](reports/enterprise_wiki_10k_qualification.md) |
| **Security & Zero-Skip Gates** | **`30/30`** PG17 `FORCE RLS`; **`21/21`** OWASP `ASI01–ASI10`; **`1,307/1,307`** `pytest` (`0` skipped); **`84/84`** live `vitest` | `HEAD` Alembic `0001–0037`; live `npm --prefix web-ui test` (`83/83` in frozen `v1.1.1` scorecard) | [`v1_ga_release_scorecard.md`](reports/v1_ga_release_scorecard.md) |

Full per-category tables, 95% Wilson confidence intervals, blind holdout scores (`Test-350`, `MultiHopRAG`), frontier cost savings projections, and Apple Silicon vs. GPU `vLLM` trade-offs live in **[`docs/BENCHMARKS_AND_ENGINEERING_LOG.md`](docs/BENCHMARKS_AND_ENGINEERING_LOG.md)** and **[`reports/v1_ga_release_scorecard.md`](reports/v1_ga_release_scorecard.md)**.

---

## Architecture at a Glance

```mermaid
flowchart LR
  Clients["IDE MCP · REST/SSE · React UI"] --> Auth["Auth, RBAC & Prompt Guardrails"]
  Auth --> Workflow["Query Planner & Multi-Hop Orchestrator"]
  Sources["GitHub · GitLab · Confluence · Jira · Local Git · Offline Bundles"] --> Store["PostgreSQL 17 (30/30 FORCE RLS) + Code Graph + Hybrid Search"]
  Workflow <--> Store
  Workflow <--> Models["Local or BYO Open-Weights Models (mlx-lm / vLLM / SGLang)"]
  Workflow --> Gate{"Citation & Evidence Gate"}
  Gate -->|"Verified quotes & slices"| Output["Grounded Context Pack"]
  Gate -->|"Missing or stale evidence"| Abstain["Abstain ($0.00 Cloud API Spend)"]
```

---

## What It Is / What It Isn't

| What It Is | What It Isn't |
| :--- | :--- |
| A **self-hosted context control plane** with kernel-level `FORCE RLS` tenant & ACL isolation across code and docs | Not a hosted SaaS RAG product or vector-DB-only wrapper |
| **Model-agnostic:** zero-key `Qwen3-Embedding-0.6B` default, `Gemma 4` defaults, and BYO `Qwen3`, `Devstral`, `DeepSeek`, `Llama 4`, `Phi-4`, `Granite`, or `bge-m3` | Not an inline sub-200ms IDE autocomplete (FIM) engine or greenfield code generator |
| **Built-in connectors:** GitHub / GitHub Enterprise, GitLab, Confluence, Jira, local Git, offline air-gap bundles, and local docs (`ingest-docs`) | Not a Slack, Gmail, Linear, Google Drive, or SharePoint connector suite |
| **Fail-closed verification:** abstains at `$0.00` external API spend when evidence is missing or unverified | Never executes untrusted patches or `pytest` on the API host (`OWASP ASI05`) |

---

## Documentation & Known Limits

- **Key limits:** Long-context V3 synthesis (`54k` doc budget) targets NVIDIA GPU (`vLLM`), whereas Apple Silicon (`mlx-lm`) runs retrieval, reranking, verification, and hydration locally. Prose `rsLoRA` remains quarantined (`lora_enabled: false`) after an out-of-domain regression; code-pointer `rsLoRA` is supported for structured JSON domains. See [`docs/ROADMAP_AND_KNOWN_LIMITS.md`](docs/ROADMAP_AND_KNOWN_LIMITS.md) for the full list.
- **Operational Wiki:** [Getting Started](https://github.com/himanshu2408/enterprise-context-scout/wiki/Getting-Started) · [Local Models & BYO Open Weights](https://github.com/himanshu2408/enterprise-context-scout/wiki/Local-Models-and-BYO-Open-Weights) · [Custom Domains & `rsLoRA`](https://github.com/himanshu2408/enterprise-context-scout/wiki/Custom-Domains-and-rsLoRA-Training) · [MCP & API Integration](https://github.com/himanshu2408/enterprise-context-scout/wiki/MCP-and-API-Integration) · [Operations, Deployment & DR](https://github.com/himanshu2408/enterprise-context-scout/wiki/Operations-Deployment-and-DR) · [Troubleshooting](https://github.com/himanshu2408/enterprise-context-scout/wiki/Troubleshooting-and-FAQ)

| Document | Purpose |
| :--- | :--- |
| [`ARCHITECTURE_BLUEPRINT.md`](ARCHITECTURE_BLUEPRINT.md) | Full architecture, 30-table PG17 schema (`0001`–`0037`), and deployment topology |
| [`docs/SECURITY_AND_GOVERNANCE.md`](docs/SECURITY_AND_GOVERNANCE.md) | Out-of-band auth, `FORCE RLS`, `OWASP ASI01–ASI10`, `<60s` secret purge, WORM audit |
| [`docs/BENCHMARKS_AND_ENGINEERING_LOG.md`](docs/BENCHMARKS_AND_ENGINEERING_LOG.md) | Complete benchmark tables, Wilson CIs, cost savings, trade-offs, and Stage 1–11 log |
| [`docs/CUSTOM_DOMAINS_AND_TRAINING.md`](docs/CUSTOM_DOMAINS_AND_TRAINING.md) | Custom domain manifests, `ingest-docs`, distillation, and `rsLoRA` training |
| [`docs/ARCHITECTURE_DEEP_DIVE.md`](docs/ARCHITECTURE_DEEP_DIVE.md) | Pipeline internals, AST closure, hybrid retrieval, and local GPU memory design |
| [`docs/PLUGIN_CONNECTOR_AUTHORING_GUIDE.md`](docs/PLUGIN_CONNECTOR_AUTHORING_GUIDE.md) | Writing custom `LanguagePlugin`, `DomainPlugin`, and `SourceConnectorPlugin` extensions |
| [`docs/M4_DESIGN.md`](docs/M4_DESIGN.md) | Deterministic abstention and claim-verification design spec |
| [`docs/ROADMAP_AND_KNOWN_LIMITS.md`](docs/ROADMAP_AND_KNOWN_LIMITS.md) | Product scope, operational boundaries, and post-GA roadmap (`< 5 KB`) |
| [`TEST_INFRA.md`](TEST_INFRA.md) | Dual-track test architecture, statistical bounds, and verification gates |
| [`reports/v1_ga_release_scorecard.md`](reports/v1_ga_release_scorecard.md) | Release qualification scorecard (`L1`–`L12`) and environment disclosures |

---

## License

Copyright 2026 Himanshu Singh. Licensed under the [Apache License, Version 2.0](LICENSE) (see [`NOTICE`](NOTICE)).
