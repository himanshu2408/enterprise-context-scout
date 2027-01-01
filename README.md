# Enterprise Context Scout

[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.11%E2%80%933.13-3776AB.svg)](pyproject.toml)
[![PostgreSQL](https://img.shields.io/badge/PostgreSQL%2017-30%2F30%20FORCE%20RLS-336791.svg)](docs/SECURITY_AND_GOVERNANCE.md)
[![MCP](https://img.shields.io/badge/MCP-Stateless%20HTTP%202026--07--28-6B4FBB.svg)](https://github.com/himanshu2408/enterprise-context-scout/wiki/MCP-and-API-Integration)
[![OWASP](https://img.shields.io/badge/OWASP%20Agentic-ASI01%E2%80%93ASI10%20Verified-2E8540.svg)](reports/v1_ga_release_scorecard.md)

**Enterprise Context Scout** is a self-hosted, permission-aware context server that lets coding agents, IDE MCP clients, and internal engineering assistants search polyglot codebases, Confluence wikis, Jira issues, and local documentation without sending data to third-party RAG services or burning frontier API tokens on multi-turn grep loops. Built for platform, security, and engineering teams operating in private VPCs or air-gapped Kubernetes clusters (`v1.3.0`), it enforces tenant and ACL permissions inside PostgreSQL 17, verifies every cited file slice and document quote before returning context, and abstains at `$0.00` external API spend when evidence is missing.

![Seeded React Workbench executing a 4-stage federated query with zero external network egress](docs/assets/workbench-query.png)
![Air-gapped inline SVG Architecture Dependency Map rendered from PostgreSQL 17 AST edges](docs/assets/workbench-architecture.png)

*Real screenshots captured locally against the seeded PostgreSQL 17 demo corpora (`0` external requests, `0` console errors).*

---

## Zero-Key 3-Command Quickstart

**Prerequisites:** [`uv`](https://docs.astral.sh/uv/), Python `3.11–3.13`, Node.js `20+`, and Docker.

The default `.env.example` pairs **`SCOUT_EMBEDDING_MODEL_ID=Qwen/Qwen3-Embedding-0.6B`** with **`SCOUT_EMBEDDING_DIMENSIONS=768`** (Apache-2.0, `768d` MRL, real neural embeddings — **no Hugging Face login required**).

```bash
# 1. Install dependencies and copy default local configuration
uv sync --extra dev --extra lexical-bm25 && npm --prefix web-ui ci && cp .env.example .env

# 2. Start PostgreSQL 17 (:54329), apply Alembic 0001–0039, and seed 4 demo corpora
docker compose up -d postgres && uv run context-scout init

# 3. Start the FastAPI + Stateless Streamable HTTP MCP server (:8080)
uv run uvicorn context_scout.api.main:app --env-file .env --host 127.0.0.1 --port 8080
```

- **Optional UI:** Run `npm --prefix web-ui run dev` in a second terminal and open `http://127.0.0.1:5173`.
- **Optional `google/embeddinggemma-2` (`768d`):** Accept its Hugging Face license, run `uv run hf auth login` (or export `HF_TOKEN`), and set `SCOUT_EMBEDDING_MODEL_ID=google/embeddinggemma-2` with `SCOUT_EMBEDDING_DIMENSIONS=768`.

---

## 5-Command CLI (`context-scout`)

```bash
uv run context-scout init                                                         # Hardware check + Alembic 0001–0039 + seed demo
uv run context-scout index docs ./examples/sample_corpora/data_engineering --domain my_docs
uv run context-scout index repo --domain-id my_service --kind code --source-dir /path/to/repo --sync
uv run context-scout query --domain-id code_architecture_scout --prompt "How is FORCE RLS enforced?"
uv run context-scout ops verify --postgres                                        # 60-case authenticity suite (also: worker, db, benchmark, purge, reconcile)
uv run context-scout lora distill --domain-id my_service                          # Also: train, migrate
```

*(Add `--build-bm25s` to `index docs` for the optional SQL-scoped `bm25s` lexical channel. Legacy flat aliases such as `seed-demo` and `ingest-docs` remain supported as hidden aliases.)*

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
  -d '{"domain_id":"code_architecture_scout","query":"How does RLSConnectionManager enforce PostgreSQL 17 FORCE RLS?"}'
```

</details>

---

## Measured Results (`v1.3.0` Unified Evaluation Matrix)

| Benchmark | Headline Result | Scope & Disclosure | Details |
| :--- | :--- | :--- | :--- |
| **`EnterpriseRAG-Bench`** | **`True-Tail Hybrid` `500q`: `79.40%` raw / `77.59%` adj** (`+2.41 pp`, `57W/33L/410T`, `95% CI [+0.09, +4.80] pp`, `p_non_pos=0.0196`, `Test-350`: `80.50%` / `78.69%`, `0/500` parse errors) vs. `v1.2.0` `Dense-27B Token-Routed`: `76.99%` / `75.18%` | `511,962` docs, `public-500` **NOT blind**; `B1[:25]+B0_tail[25:100]` (`228` reused + `272` GPU), `+/- 3.54 pp` LOSO RMSE | [`v1_3_0_unified_eval.md`](reports/benchmarks/v1_3_0_unified_eval.md) |
| **`SWE-bench Verified`** | File `R@5 = 70.33%`, `R@10 = 80.17%`, `MRR = 0.5805`; **AST Func `R@5 = 38.79%` (`+9.55 pp`), `R@10 = 44.51%` (`+7.51 pp`), `any@10 = 53.1%` (`51/96`), `MRR = 0.3484` (`+51.9%` rel)** | `100q`, `$0` zero-LLM local Zoekt + Tree-Sitter AST + 1-hop graph | [`v1_3_0_unified_eval.md`](reports/benchmarks/v1_3_0_unified_eval.md) |
| **`BRIGHT`** | **`biology = 23.39`** (`+3.24`), **`stackoverflow = 22.05`** (`+2.53`, pre-rerank RRF `24.82`), **`leetcode = 36.44`** (`+0.50`) | `362q` official splits, unified `768d` MRL + adaptive `robertson` `bm25s` + neutral `0.6B+4B` cascade | [`v1_3_0_unified_eval.md`](reports/benchmarks/v1_3_0_unified_eval.md) |
| **`FRAMES-100`** | **`nDCG@10 = 90.71`**, `R@10 = 91.06%`, `R@25 = 93.13%`, `R@100 = 97.50%`, `all@25 = 84/100`, `MRR = 0.9758` | `2,521`-doc pre-`2024-09-19` snap, `768d` MRL `2m_t25` | [`v1_3_0_unified_eval.md`](reports/benchmarks/v1_3_0_unified_eval.md) |
| **`MultiHopRAG` (`MH-160`)** | **`nDCG@10 = 76.88`**, `R@10 = 83.89%`, `R@20 = 97.15%`, `R@100 = 99.58%`, `all@25 = 112/120`, `MRR = 0.8740` | `120` gold / `609` docs, `768d` MRL `2m_t25` (PG17 `:54330` BM25 `R@10 = 76.39%`, `0` ACL leaks) | [`v1_3_0_unified_eval.md`](reports/benchmarks/v1_3_0_unified_eval.md) |
| **Security & Zero-Skip Gates** | **`30/30`** PG17 `FORCE RLS`; **`21/21`** OWASP `ASI01–ASI10`; **`0`** fixable `HIGH`/`CRITICAL` CVEs; `138` `pytest` / `12` `vitest` zero-skip suites | `HEAD` Alembic `0001–0039` (`whole_documents`); Debian 13 distroless images (`< 2.0 GiB`) | [`v1_ga_release_scorecard.md`](reports/v1_ga_release_scorecard.md) |

Full methodology, SHA-256 manifests, and 5 engineering failure-mode lessons (including `2-Stage 54k Map-Reduce Ablation` `NO-GO`) live in **[`docs/BENCHMARKS_AND_ENGINEERING_LOG.md`](docs/BENCHMARKS_AND_ENGINEERING_LOG.md)** and **[`reports/v1_ga_release_scorecard.md`](reports/v1_ga_release_scorecard.md)**.

---

## Architecture at a Glance

```mermaid
flowchart LR
  Clients["IDE MCP · REST/SSE · React UI (Light/Dark)"] --> Auth["Auth, RBAC & Prompt Guardrails"]
  Auth --> Workflow["Query Planner & Multi-Hop Orchestrator"]
  Sources["GitHub · GitLab · Confluence · Jira · Local Git · Offline Bundles"] --> Store["PostgreSQL 17 (30/30 FORCE RLS) + Code Graph + Hybrid Search"]
  Workflow <--> Store
  Workflow <--> Models["Local or BYO Open-Weights Models (mlx-lm / vLLM / SGLang)"]
  Workflow --> Gate{"Citation & Evidence Gate"}
  Gate -->|"Verified quotes & slices"| Output["Grounded Context Pack"]
  Gate -->|"Missing or stale evidence"| Abstain["Abstain ($0.00 Cloud API Spend)"]
```

- **Database Kernel Security:** Every table (`30/30`, including `whole_documents`) enforces `tenant_id UUID NOT NULL`, `ENABLE` + `FORCE ROW LEVEL SECURITY` under `NOBYPASSRLS` (`0001`–`0039`).
- **Evidence-Driven Post-Retrieval Routing:** `evidence_router.py` retrieves across both AST/code and `whole_doc/` (`whole_documents` + `[lexical-bm25]`) before routing post-retrieval above `CALIBRATED_RELEVANCE_FLOOR` (`0.34`) in a single pass.
- **Fail-Closed Grounding:** Exact Unicode NFKC normalized substring quote checks (`claim_verifier.py`), byte-exact AST code slicing (`git_commit_sha` + `git_blob_sha`), and `$0.00` abstention on weak or missing evidence.
- **No Vendor Lock-In:** Default zero-key `Qwen/Qwen3-Embedding-0.6B` (`768d` MRL), optional `google/embeddinggemma-2` & `gemma-4-*`, plus governed BYO open-weights (`Qwen3`, `Mistral`/`Devstral`, `DeepSeek`, `Llama 4`, `Phi-4`, `IBM Granite`, `BAAI/bge-m3`).

---

## Scope & Documentation

| What it IS | What it is NOT |
| :--- | :--- |
| **Built-in connectors:** GitHub / GitHub Enterprise, GitLab, Confluence, Jira, local Git, offline air-gap bundles, and local docs (`index docs`) | Not a Slack, Gmail, Linear, Google Drive, or SharePoint connector suite |
| **Polyglot AST (`15` built-in plugins):** Python, TS/JS, React/Redux, Storybook, C#, Java/Spring, Kotlin, Go, Rust, SQL/dbt, Terraform/HCL, OpenAPI/GraphQL, Protobuf/gRPC, Templates/i18n, SCIP | Not a host code-execution sandbox (`OWASP ASI05`: zero host repo edits or `pytest` runs) |

| Document | Contents |
| :--- | :--- |
| [`ARCHITECTURE_BLUEPRINT.md`](ARCHITECTURE_BLUEPRINT.md) | System blueprint, 30-table PG17 schema (`0001`–`0039`), and deployment topology |
| [`docs/ARCHITECTURE_DEEP_DIVE.md`](docs/ARCHITECTURE_DEEP_DIVE.md) | Evidence-driven post-retrieval router, `whole_doc/` + 14 Tree-sitter grammars + SCIP, Light/Dark UI |
| [`docs/BENCHMARKS_AND_ENGINEERING_LOG.md`](docs/BENCHMARKS_AND_ENGINEERING_LOG.md) | Unified `v1.3.0` benchmark matrix and 5 engineering failure-mode lessons |
| [`docs/CUSTOM_DOMAINS_AND_TRAINING.md`](docs/CUSTOM_DOMAINS_AND_TRAINING.md) | Custom domain manifests, `index docs`/`repo`, distillation, and `rsLoRA` training |
| [`docs/SECURITY_AND_GOVERNANCE.md`](docs/SECURITY_AND_GOVERNANCE.md) | `FORCE RLS`, OWASP `ASI01`–`ASI10`, purge SLA, and threat model |
| [`docs/ROADMAP_AND_KNOWN_LIMITS.md`](docs/ROADMAP_AND_KNOWN_LIMITS.md) | Concise product scope, operational limits, and roadmap |
| [`docs/ABSTENTION_AND_CLAIM_VERIFICATION.md`](docs/ABSTENTION_AND_CLAIM_VERIFICATION.md) | Deterministic abstention, 6-check Pre-Flight gate, and exact claim verification |
| [`docs/PLUGIN_CONNECTOR_AUTHORING_GUIDE.md`](docs/PLUGIN_CONNECTOR_AUTHORING_GUIDE.md) | Authoring custom source connectors and AST language plugins |
| [`TEST_INFRA.md`](TEST_INFRA.md) | Dual-track test infrastructure (`138` `pytest` modules, `12` `vitest` files) |
| [`SECURITY.md`](SECURITY.md) | Supported versions and vulnerability reporting policy |

## License

Licensed under the [Apache License, Version 2.0](LICENSE).
