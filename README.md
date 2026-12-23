# Enterprise Context Scout

[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.11%E2%80%933.13-3776AB.svg)](pyproject.toml)
[![PostgreSQL](https://img.shields.io/badge/PostgreSQL%2017-30%2F30%20FORCE%20RLS-336791.svg)](docs/SECURITY_AND_GOVERNANCE.md)
[![MCP](https://img.shields.io/badge/MCP-Stateless%20HTTP%202026--07--28-6B4FBB.svg)](https://github.com/himanshu2408/enterprise-context-scout/wiki/MCP-and-API-Integration)
[![OWASP](https://img.shields.io/badge/OWASP%20Agentic-ASI01%E2%80%93ASI10%20Verified-2E8540.svg)](reports/v1_ga_release_scorecard.md)

**Enterprise Context Scout** is a 100% self-hosted, permission-aware **Context & Knowledge Control Plane** for coding agents, IDE MCP clients, and internal engineering assistants across polyglot codebases and enterprise knowledge sources (Slack, Gmail, Confluence, Jira, GitHub, GitLab, Linear, and Google Drive). Built for private VPCs and air-gapped Kubernetes clusters (`v1.2.0 GA` — V3 whole-doc hybrid retrieval, `30/30` `FORCE RLS` & token-routed synthesis), it runs retrieval, AST call-graph closure, and local open-weights synthesis at `$0` inference API cost—cutting 80–92% of multi-turn frontier grep-loop token burn while preventing broken code call-graphs and cross-tenant RAG leaks, and abstaining at `$0.00` when indexed evidence is insufficient.

- **Kernel-Level Tenant & ACL Isolation:** Every PostgreSQL 17 table (`30/30`) enforces `FORCE ROW LEVEL SECURITY` under a non-bypassable database role—permissions live in the storage kernel, never in LLM prompts.
- **Polyglot Code Graph + Hybrid Document Retrieval:** Combines trigram search and uncommitted branch overlays, 15 Tree-sitter/SCIP language plugins, `pgvector` semantic search, and `LEAKPROOF` full-text search across millions of chunks.
- **Zero-Cost Local Models + BYO Open-Weights:** Defaults to Apache-2.0 `Gemma 4` and `EmbeddingGemma-2` on Apple Silicon (`mlx-lm`) or `vLLM`/`SGLang`, with policy-governed BYO support for `Qwen3`/`Qwen3.8`, `Devstral`, `DeepSeek`, `Llama 4`, `Phi-4`, `IBM Granite`, and `BAAI/bge-m3`.
- **Deterministic Citation & Abstention Gate:** Verifies every AST symbol, line slice, and verbatim document quote before emitting context—and fails closed with `$0.00` external API spend when evidence is missing or stale.
- **Stateless Streamable HTTP MCP & Air-Gapped UI:** Exposes `/mcp/code/mcp` and `/mcp/docs/mcp` endpoints (`MCP 2026-07-28`) alongside a zero-egress React Workbench (`0` external requests, self-hosted fonts, WCAG 2.2 AA).
- **Multi-Cloud & Air-Gapped Production Ready:** Ships hardened distroless containers, Helm charts, 4-cloud Terraform overlays (`GKE` Workload Identity, `EKS`, `AKS`, `On-Prem`), `<60s` cross-store secret purge, and a signed CycloneDX 1.6 AI-BOM.

### Why Scout? (15-Second Comparison)

| Scenario | Without Scout (Raw Agent Grep Loop / Naive RAG) | With Enterprise Context Scout |
| :--- | :--- | :--- |
| **Multi-repo code refactor** | Burns 5–10 search turns (`~26.5K` input tokens/PR median) and misses 2-hop callers, SQL schemas, or uncommitted diffs | Resolves exact AST call graphs, contract edges, and byte-exact slices in 1 shot (`81.96%` median input token savings, `30/30` File & Symbol `Recall@5` on `N=30` unseen PRs) |
| **Cross-source Slack / Jira / Confluence** | Vector top-K splits tables and returns stale drafts or single-hop noise | Multi-hop retrieval + metadata timestamps + conflict detection (`10/10` conflicts and `27/27` freshness supersession on `10K`-page wiki, `N=71`) |
| **Restricted repos & tenant docs** | Prompt-level filtering or shared vector indexes risk leaking restricted workspaces | PostgreSQL 17 `30/30` `FORCE RLS` + `<60s` transitive ACL sync & purge (`0` cross-tenant leaks across all security & `512k` ACL evaluations) |
| **Unanswerable or out-of-domain query** | Bills full frontier input/output tokens and guesses from stale pretraining weights | Fails closed at `$0.00` external API spend with structured missing-facet diagnostics |

**Example Queries Resolved End-to-End:**
- **Code Call-Graph Query:** *"Trace `RLSConnectionManager` scope binding across `db/session.py`, its PostgreSQL `CREATE POLICY` definitions, and all API callers before modifying timeout handling."* -> Returns byte-exact file slices, 2-hop SQL/AST dependencies, and verified commit SHAs.
- **Cross-Source Knowledge Query:** *"Which auth service timeout decision superseded the legacy Q2 Confluence draft across Slack engineering threads, Jira tickets, and GitHub PRs?"* -> Runs multi-hop hybrid retrieval with timestamp ordering and cites exact verified document chunks with `0` cross-ACL leaks.

---

## 5-Command Quickstart & IDE MCP Config

**Prerequisites:** [`uv`](https://docs.astral.sh/uv/), Python `3.11–3.13`, Node.js `20+`, and Docker.

> **Zero-Token Default Embeddings (`Qwen/Qwen3-Embedding-0.6B`, 768d MRL, Apache-2.0):** `seed-demo` and `ingest-docs` compute real neural embeddings (never zero vectors or PRNG hashes) with **zero Hugging Face token required**.
> - `.env.example` sets both `SCOUT_EMBEDDING_MODEL_ID=Qwen/Qwen3-Embedding-0.6B` and `SCOUT_EMBEDDING_DIMENSIONS=768` so `vector(768)` columns and `idx_doc_chunks_halfvec_768` match losslessly.
> - **Optional `google/embeddinggemma-2` (768d):** Accept its license on Hugging Face, run `uv run hf auth login` once (or export `HF_TOKEN`), and set `SCOUT_EMBEDDING_MODEL_ID=google/embeddinggemma-2`.
> - **Ingest your own docs into V3 whole-doc hybrid retrieval (`doc_documents_v3`):**
>   `uv run context-scout ingest-docs ./examples/sample_corpora/data_engineering --domain my_docs_v3`

```bash
# 1. Install backend & UI dependencies (add --extra retrieval-v3 for optional SQL-scoped bm25s)
uv sync --extra dev --extra retrieval-v3 && npm --prefix web-ui ci

# 2. Configure local environment and start PostgreSQL 17 (:54329)
cp .env.example .env && docker compose up -d postgres

# 3. Apply Alembic migrations (0001–0037) and seed 4 demo corpora + branch overlay under FORCE RLS
uv run context-scout seed-demo

# 4. Start the FastAPI + Stateless HTTP MCP server (:8080)
uv run uvicorn context_scout.api.main:app --env-file .env --host 127.0.0.1 --port 8080

# 5. Start the Air-Gapped React Workbench (:5173) in a second terminal
npm --prefix web-ui run dev
```

### Connect Cursor, Claude Code, or VS Code via MCP (`2026-07-28`)

Add both Stateless Streamable HTTP MCP endpoints (`/mcp/code/mcp` for AST/trigram code graphs and `/mcp/docs/mcp` for hybrid enterprise documents) to `.cursor/mcp.json`, `.mcp.json` (Claude Code), or `.vscode/mcp.json`:

```json
{
  "mcpServers": {
    "context-scout-code": {
      "type": "http",
      "url": "http://127.0.0.1:8080/mcp/code/mcp",
      "headers": {
        "Authorization": "Bearer ${CONTEXT_SCOUT_TOKEN}"
      }
    },
    "context-scout-docs": {
      "type": "http",
      "url": "http://127.0.0.1:8080/mcp/docs/mcp",
      "headers": {
        "Authorization": "Bearer ${CONTEXT_SCOUT_TOKEN}"
      }
    }
  }
}
```

<details>
<summary>Mint a local development token & run a grounded query via curl</summary>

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

## System Architecture

```mermaid
flowchart TD
  Clients["Clients: IDE MCP (/mcp/code/mcp, /mcp/docs/mcp) · REST/SSE · Air-Gapped React UI"] --> Security
  Security["Zero-Trust Auth, Prompt-Injection Guardrails & Audit\n(Cloud IAP/OIDC + SCIM 2.0 · Nonce Framing · Secret Redaction · WORM Audit)"] --> Orchestrator
  Orchestrator["3-Graph Context Orchestrator\n(Session & Commit-Drift -> Multi-Hop Retrieval & Rerank -> Citation Gate)"]
  Orchestrator <--> Retrieval["5-Pillar Code & PG17 30/30 FORCE RLS Retrieval\n(Zoekt Trigram + Overlays · 15 AST/SCIP Plugins · V3 Whole-Doc Hybrid + 4-Model Logit Cascade + Token-Routed Packing)"]
  Sync["3-Tier Connectors & <60s Purge\n(GitLab · GitHub · Confluence · Jira · Air-Gap Bundle)"] --> Retrieval
  Orchestrator <--> Models["$0 Local or BYO Model Plane\n(Gemma 4 / Qwen3.8 via mlx-lm or vLLM/SGLang · ACL-Safe Code rsLoRA)"]
  Orchestrator --> Gate{"Deterministic Citation Verifier & $0 Abstention"}
  Gate -->|"Insufficient or unverified evidence"| Abstain["Abstain Cleanly ($0.00 Cloud API Spend)"]
  Gate -->|"100% verified symbols & quotes"| Output["Verified Context Pack (IDE MCP Export / Optional Keyless Vertex AI Handoff)"]
```

---

## Measured Benchmarks & Cost Savings

Full per-category JSON breakdowns, 95% Wilson confidence intervals, historical progression logs, and reproduction commands live in **[`reports/v1_ga_release_scorecard.md`](reports/v1_ga_release_scorecard.md)** and **[`docs/BENCHMARKS_AND_ENGINEERING_LOG.md`](docs/BENCHMARKS_AND_ENGINEERING_LOG.md)**.

### Table A — Enterprise Document & Multi-Hop RAG

| Evaluation Split | $N$ & Corpus Scale | Synthesis / Judge | Retrieval-Only (`R@10` / `R@20` / Latency) | End-to-End Score & Grounding | ACL Leaks / Failures |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **V3 Whole-Doc Hybrid + Token-Routed Reader** *(`EnterpriseRAG-Bench` `500`)* | `N=500` All-500 (`Test-350` subset `N=350`) across `511,958` merged PG17 docs (`doc_documents_v3`) | `Qwen/Qwen3.8-27B-FP8` (NVIDIA A100 GPU, `vLLM`) / frozen `Qwen/Qwen3.5-35B-A3B-GPTQ-Int4` primary + `Gemma-4-26B` secondary (`334` `bf16` + `166` MLX `4bit` disclosed) | `B1_deep_logit`: **`aR@10 = 90.32%`**, **`aR@15 = 91.09%`**, **`aR@25 = 91.59%`**, `sR@3 = 88.89%`; PG17 `250q` Option B parity: `A0 R@100 = 83.20%` / `R@250 = 86.00%` (**`0.00 pp`** delta) | **All-500: `76.99%` raw / `75.18%` bias-adjusted** (`+/- 3.54 pp` LOSO RMSE; `Gemma-4` secondary **`84.37%`**, `91.20%` agree; `89.09%` macro cited recall, `79.89%` micro, `2.70` mean cited). **`Test-350`: `77.23%` raw / `75.42%` adj** (`+23.28 pp` vs `v131`) | **`0` live ACL leaks**, `0/500` parse errors |
| **Pre-Hardening `512k` Dev Baseline** | `N=50` `Dev-50` E2E / `N=150` `Dev-150` FTS across `2,105,629` chunks (`0` overlap) | `Gemma-4-26B-A4B-4bit` (`3.8B` active) / `Qwen3-8B-4bit` | `R@10 = 83.01%` (`Dev-50`; `77.17%` `Dev-150`), `p95 = 61.09s` (unindexed FTS) | **`54.56%`** (`2-stage rubric` on `Dev-50`, `1.82` avg extra docs) | **`0/25` ACL leaks**, `0/100` agentic failures |
| **Blind `512k` `Test-350`** *(frozen holdout)* | `N=350` (`375` w/ ACL traps) across `511,957` PG17 docs / `2,105,629` chunks (`0` overlap) | `Qwen3.8-27B-4bit` / `Gemma-4-26B` | `R@10 = 72.42%`, `R@20 = 75.77%`, `p50 = 5.97s` | **`67.24%`** (`2-stage rubric`) / `66.02%` (`compact`); `corr = 71.14%`, `comp = 75.24%`, `doc_recall = 63.98%`, `info_not_found = 92.86%`, `0.869` avg extra docs | **`0/25` ACL leaks**, `0` agentic failures, `1/350` fallback |
| **`512k` `Dev-150` (Retrieval-Only Quorum FTS)** | `N=150` gold-bearing (`175` total) across `2,105,629` chunks (`0` overlap) | PG17 Quorum FTS + `LEAKPROOF RLS` + Title GIN | **`R@10 = 80.50%`**, **`R@20 = 83.52%`**, `semantic R@10 = 68.42%`, **`p50 = 4.71s`**, **`p95 = 17.31s`** | **`3.53x` faster `p95`** (`61.09s -> 17.31s`) vs. pre-hardening unindexed FTS | **`0` `QueryCanceled`**, **`0/25` ACL leaks** |
| **`512k` `Dev-150` (End-to-End Synthesis)** | `N=150` (`0` overlap) | `Qwen3.8-27B-4bit` / `Gemma-4-26B` | Uses `80.22%`–`80.50%` `R@10` cache | **`75.59%`** (`2-stage rubric`, **`+21.03 pp`** vs. `54.56%`, `corr = 82.00%`, `comp = 79.92%`); **`74.68%`** Deterministic Fact-Grounding (`0.532` avg extra docs) | **`0` ACL leaks**, `0` agentic failures |
| **`MultiHopRAG` Disjoint `MH-dev-40`** | `N=40` (`0` overlap with `MH-160`) across `629` PG17 docs / `5,502` chunks | `Qwen3.8-27B-4bit` / `Gemma-4-26B` | `R@10 = 92.50%`, `R@20 = 95.83%` | **`82.50%`** (`33/40` on both `2-stage rubric` & `compact`), `doc_recall = 58.33%`, `0.833` extra docs | **`0` ACL leaks**, `0` failures |
| **`MultiHopRAG` Blind `MH-160`** | `N=160` unseen holdout (`0` overlap) | `Gemma-4-26B` / `Qwen3.8-27B-4bit` | **`R@10 = 90.35%`**, **`R@20 = 97.92%`** | **`73.75%`** (`corr = 73.75%`, `comp = 74.38%`, `null = 100.0%`, `0.467` avg extra docs) | **`0` ACL leaks**, `0/160` fallbacks |

### Table B — Code Graph, 10K Enterprise Wiki & Kernel Security Verification

| Verification Scope | Measured Result (Raw Counts) | $N$, Method & Corpus Overlap Disclosure | Artifact |
| :--- | :--- | :--- | :--- |
| **Unseen Multi-Repo PR A/B (`httpx` & `click`)** | **`81.96%` median input savings** (`4,898` vs `26,509` tokens); **`30/30`** File & Symbol `Recall@5` (`vs 27/30 & 6/30`); **`29/30`** frozen code `rsLoRA` schema validity | $N=30$ real merged PRs at `parent_commit_sha`; exact BPE on `mlx-community/gemma-4-26b-a4b-it-4bit`; **`0` repo overlap** with training | [`reports/unseen_repo_ab_report.md`](reports/unseen_repo_ab_report.md) |
| **Senior-Engineer Live `Gemini 3.8 Flash` A/B** | **`91.35%` median input savings** (`1,949` vs `17,473` tokens); **`0` vs `111`** search turns; `27/30` initial blind -> **`30/30` post-fix** (`vs 29/30` multi-turn) | $N=30$ tasks across 28 repos & 7 languages; live two-arm A/B; `30/30` re-measured on same 30 tasks after 3 context-shape fixes | [`reports/senior_eng_30_e2e_ab_report.md`](reports/senior_eng_30_e2e_ab_report.md) |
| **Live PG17 E2E Harness & Verbatim Grounding** | **`91.89%` token savings** (`91.58%` initial PG17); **`7/7`** sufficiency; **`5/5`** Recall@5; **`100.0%`** verbatim faithfulness (`0` missing `chunk_id`) | Live PostgreSQL 17 `FORCE RLS` harness (`CODE-01..05`, `FED-01..02`); own-repo corpus (`6/6` harness gates pass) | [`reports/v1_ga_release_scorecard.md`](reports/v1_ga_release_scorecard.md) |
| **10,000-Page Enterprise Wiki Lifecycle** | **`10/10`** 2026-vs-2023 conflicts; **`27/27`** v3 freshness supersession; **`0/51`** wrongful refusals; **`12/12`** noise rejection; **`12/12`** RBAC zero-leak (`541.16 ms` p50) | $N=71$ queries across 4 roles over `10,000` PG17 pages (`67,270` real sections, `76` tables, `google/embeddinggemma-2`) | [`reports/enterprise_wiki_10k_qualification.md`](reports/enterprise_wiki_10k_qualification.md) |
| **Kernel `FORCE RLS` & Alembic Migrations** | **`30/30`** public tables enforce `tenant_id` + `ENABLE`/`FORCE RLS` (`NOBYPASSRLS`); **`0`** cross-tenant leaks (`22/22` RBAC, `50/50` concurrent SSE+MCP) | Live PG17 `pg_class`/`pg_roles` catalog audit + `squawk` across Alembic `0001..0037` (`0` lock violations) | [`docs/SECURITY_AND_GOVERNANCE.md`](docs/SECURITY_AND_GOVERNANCE.md) |
| **Polyglot AST/SCIP & Anti-ReDoS** | **`15/15`** built-in `LanguagePlugin`s (`6` Tree-sitter + `9` structural/contract/SCIP); **`24.74 ms`** on `100 KB` HCL (`< 250 ms` bound); fail-closed syntax abstention | Verified across Python, TS/TSX, JS, C#, HCL, Go, Rust, Java, SQL, YAML, OpenAPI/Protobuf & SCIP | [`docs/ARCHITECTURE_DEEP_DIVE.md`](docs/ARCHITECTURE_DEEP_DIVE.md) |
| **Zero-Skip Test, Fuzz & Mutation Suites** | **`1,307/1,307`** `pytest` (`109` modules, `0` failed, `0` skipped); **`84/84`** `vitest` (`11` suites); **`21/21`** OWASP `ASI01`–`ASI10`; **`62/62`** Schemathesis (`0` 5xx); **`430/486` (`88.48%`)** AST mutation kill (`529/529` isolated `mutmut`) | Full sharded `pytest` + live PG17 + `web-ui` + OpenAPI fuzz + mutation suites (run via `run_compact_gates.sh --scope all`) | [`TEST_INFRA.md`](TEST_INFRA.md) |

### Table C — Frontier Model Cost Savings Comparison (per 1,000 Code-Resolution Tasks)

Measured from exact BPE token medians on `N=30` unseen PRs (`reports/unseen_repo_ab_report.md`):
- **Raw Multi-Turn Grep Loop:** `26,509` median input + `251` output tokens per task.
- **Scout Local Pre-Resolution + 1-Shot Frontier Handoff:** `4,898` median input + `174` output tokens per task (**`81.96%` median input reduction**).
- **Scout Self-Hosted Only / Unanswerable Abstention:** **`$0.00`** cloud API spend (`paid_tokens_spent = 0`).

*(Pricing snapshot verified `2026-12-11` against published vendor API rate cards, USD per 1M input / output tokens.)*

| Frontier Model | Verified API Rate (`In / Out` per 1M) | Raw Grep Loop (`/ 1K tasks`) | Scout + 1-Shot Handoff (`/ 1K tasks`) | Savings vs. Raw Loop | Scout Self-Hosted / Abstention |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`Gemini 3.8 Flash`** *(Dec 2026 promo; `$1.50/$7.50` Jan 2027)* | `$0.75 / $3.75` | `$20.82` | **`$4.33`** | **`79.2%`** (`$16.49` saved) | **`$0.00`** (`100%`) |
| **`Claude Sonnet 5.5`** | `$2.00 / $10.00` | `$55.53` | **`$11.54`** | **`79.2%`** (`$43.99` saved) | **`$0.00`** (`100%`) |
| **`Gemini 4 Argon`** | `$4.00 / $20.00` | `$111.06` | **`$23.07`** | **`79.2%`** (`$87.99` saved) | **`$0.00`** (`100%`) |
| **`Claude Opus 5.5`** | `$4.00 / $20.00` | `$111.06` | **`$23.07`** | **`79.2%`** (`$87.99` saved) | **`$0.00`** (`100%`) |
| **`GPT-5.6 Sol`** *(standard; `$4/$20` initial promo)* | `$5.00 / $30.00` | `$140.07` | **`$29.71`** | **`78.8%`** (`$110.36` saved) | **`$0.00`** (`100%`) |
| **`GPT-6 Astra`** *(`<= 272K` context)* | `$10.00 / $50.00` | `$277.64` | **`$57.68`** | **`79.2%`** (`$219.96` saved) | **`$0.00`** (`100%`) |

---

## Setup Tracks, BYO Models & Verification

Detailed walkthroughs for every hardware tier live in the **[GitHub Wiki](https://github.com/himanshu2408/enterprise-context-scout/wiki)**:

| Track | What You Get Running | Minimum Hardware | Model Downloads & Auth | Deep-Dive Guide |
| :--- | :--- | :--- | :--- | :--- |
| **Track 1: Retrieval & Control Plane Sandbox** *(Start here)* | PG17 `30/30` `FORCE RLS`, `seed-demo` (4 domains + branch overlay), `ingest-docs` (V3 whole-doc), `:8080` API & MCP, React Workbench `:5173` | macOS / Linux (`8 GB+ RAM`), Docker, Python `3.11–3.13`, Node `20+` | Embedder only: ungated `Qwen/Qwen3-Embedding-0.6B` (`768d` MRL, Apache-2.0, zero token) **or** `google/embeddinggemma-2` (`hf auth login`) | [Wiki: Getting Started](https://github.com/himanshu2408/enterprise-context-scout/wiki/Getting-Started) |
| **Track 2: Live Local Open-Weights LLM (`mlx-lm` or `vLLM` / `SGLang`)** | Track 1 + `$0` local generation (`Gemma 4` default or BYO `Qwen3`/`Qwen3.8`/`Devstral`/`Llama 4`/`DeepSeek`/`Phi-4`/`Granite`) | Apple Silicon (`32–48 GB` for `26B-A4B-4bit`, `16 GB` for `E4B-4bit`) **or** CUDA GPU (`24 GB+ VRAM`, CUDA `12.8`) | `~14–15 GB` (`26B-4bit`) or `~4–5 GB` (`E4B-4bit`) or BYO `.safetensors` weights | [Wiki: Local Models & BYO Open Weights](https://github.com/himanshu2408/enterprise-context-scout/wiki/Local-Models-and-BYO-Open-Weights) |
| **Track 3: Custom Repos/Docs & `rsLoRA` Training** | Declarative `DomainPack` onboarding (`init-domain` -> `sync` -> `distill` -> `train`), 3-way SHA-256 split audit, base-model migration | Apple Silicon `32–48 GB` (`--mlx-native`) **or** CUDA GPU (`--extra cu128 --extra gpu-train`) **or** Vertex AI | Base weights + distilled JSONL trajectories (`use_rslora=True`, `0/10` canary gate) | [Wiki: Custom Domains & rsLoRA](https://github.com/himanshu2408/enterprise-context-scout/wiki/Custom-Domains-and-rsLoRA-Training) |
| **Track 4: Enterprise Compose & Multi-Cloud K8s** | 4-image hardened Compose (`Nginx -> Uvicorn -> Redis 7.4 -> PG17 -> Zoekt -> vLLM`) or GKE/EKS/AKS/On-Prem K8s + DR | Docker Compose `v2` or Kubernetes `1.29+` | Pre-staged offline HF cache (`HF_HUB_OFFLINE=1`) | [Wiki: Operations, Deployment & DR](https://github.com/himanshu2408/enterprise-context-scout/wiki/Operations-Deployment-and-DR) |

**Linux Install Variants & Built-In Verification Suites:**
```bash
# Linux CPU-only:                     uv sync --extra api --extra worker --extra cpu
# Linux NVIDIA CUDA 12.8 + training:  uv sync --extra api --extra worker --extra cu128 --extra gpu-train

# 60-case headless backend & Stateless HTTP MCP middleware authenticity suite (add --live-mlx on Apple Silicon)
make verify-backend

# Full 4-image container + headless Chromium CDP live stack smoke (Nginx -> Uvicorn -> Redis 7.4 -> PG17)
uv run python scripts/smoke_e2e_live_stack.py

# Full zero-skip quality gates (ruff, mypy --strict, squawk, 1,307 pytest across 109 modules, 83 vitest) & baseline check
GATE_PYTEST_WORKERS=6 bash .agents/skills/gate-verify/scripts/run_compact_gates.sh --scope all
make baseline-compare
```

---

## Production Deployment Matrix

| Target Platform | IaC / Manifest Path | Key Capabilities |
| :--- | :--- | :--- |
| **Google Cloud GKE** *(Primary Reference + Live Verified)* | [`deploy/terraform/gcp-gke/`](deploy/terraform/gcp-gke/main.tf) + [`deploy/helm/context-scout/values-gcp-gke.yaml`](deploy/helm/context-scout/values-gcp-gke.yaml) | Keyless GKE Workload Identity (`0` SA keys), Cloud SQL PG17 over PSC (`--auto-iam-authn`, `23/23 FORCE RLS`), Memorystore Redis TLS (`:6378`), CMEK GCS (`gs://`), Cloud Armor, Cloud IAP, optional Vertex AI ([Live GKE Qualification](reports/gcp_gke_live_deployment_qualification.md)) |
| **AWS EKS / Azure AKS / On-Prem K8s** | [`deploy/terraform/aws-eks/`](deploy/terraform/aws-eks/main.tf), [`deploy/terraform/azure-aks/`](deploy/terraform/azure-aks/main.tf), [`deploy/terraform/onprem-k8s/`](deploy/terraform/onprem-k8s/main.tf) + [`deploy/helm/context-scout/values.yaml`](deploy/helm/context-scout/values.yaml) | Portable IRSA / Azure Workload Identity / air-gapped K8s overlays with `s3://` object storage, KEDA autoscaling, `NetworkPolicies`, and `vllm-statefulset` + Cosign `AdapterSyncSidecar` |
| **Single-Host Enterprise Compose** | [`docker-compose.enterprise.yml`](docker-compose.enterprise.yml) + [`deploy/docker/`](deploy/docker/) | Slim `<2.0 GiB` distroless non-root (`uid=65532`) Python containers (`api`, `worker`, `sidecar`), Alpine nginx air-gapped `webui`, one-shot `db-migrate`, zero `SCOUT_DB_ADMIN_URL` in runtime services |
| **Isolated Domain Dogfooding** | [`examples/quant_dogfood/`](examples/quant_dogfood/) | Reference domain plugin demonstrating custom contracts, harvesters, and evaluation datasets strictly isolated from core `src/`, `sql/`, `domains/`, and `web-ui/` (`FINANCE_PLUGIN_ALLOWLIST == frozenset()`) |

---

## Known Limitations & Trade-Offs

1. **Apple Silicon Latency vs. GPU `vLLM`:** Running dense 4-bit `27B` synthesis (`Qwen3.8-27B-4bit`) alongside `2.1M` chunks on Apple Silicon (`48–51.5 GB` unified memory, `mlx-lm`) yields `p50 = 5.97s` / `p95 = 64.27s` on `512k` retrieval (`p95 = 17.31s` on tuned `Dev-150` Retrieval-Only) and `76.90 s` synthesis `p50` (`471.4` prefill / `16.0` decode `tok/s`) on `Dev-50`. Fast `3B–4B`-active MoEs cut synthesis `p50` by `3.15x–5.09x`, but hit an `~8.6–13.7 pp` multi-doc synthesis ceiling (`NO-GO` on `Dev-50` Funnel Gate; `Qwen3.8-27B-4bit` remains default—see [`reports/layer_b_latency_and_model_shootout_report.md`](reports/layer_b_latency_and_model_shootout_report.md)). V3 whole-doc retrieval & reranking parity runs locally on PG17 (`30/30 FORCE RLS`), while long-context V3 synthesis (`Qwen/Qwen3.8-27B-FP8`, `54k` doc budget) targets NVIDIA A100 GPU (`vLLM`).
2. **Prose `rsLoRA` OOD Quarantine vs. Code `rsLoRA`:** Structured code-pointer `rsLoRA` adapters lift zero-shot schema validity from `0% -> 100%` (`96.67%–98.33%` on unseen repos), whereas our experimental 54-row prose `rsLoRA`+DPO cartridge regressed out-of-domain `MultiHopRAG` by `-10.00 pp` (`80.63% -> 70.63%`) and remains quarantined (`lora_enabled: false` / frozen base open-weights default on prose domains).
3. **768d Embedding Lexical-Gap Ceiling:** `google/embeddinggemma-2` (`768d`) paired with `PG17` FTS achieves strong constrained (`77.17%`), conflict (`81.60%`), and intra-doc (`85.42%`) `Test-350` scores, but lags on zero-lexical-overlap `semantic` (`42.34%`) and broad multi-doc `completeness` (`42.65%`) queries, as well as `Gemma-4-26B` `temporal_query` abstentions on `MultiHopRAG`.
4. **Local Cross-Family Judge Variance:** All `$0` offline `512k` scores use a local `Gemma-4-26B` cross-family judge rather than `GPT-5.4` (a standalone external DeepSeek cross-judge calibration run is staged on the saved `350` blind answers).
5. **Upstream Distroless Base OS CVEs:** All 4 release images ship with **`0` Python/webui library CVEs** and **`0` secrets**; immutable upstream `gcr.io/distroless/python3-debian12:nonroot` (`debian 12.13`) OS-layer CVEs are formally disclosed and tracked for zero-CVE base migration in `v1.2.0` (see [`reports/v1_ga_release_scorecard.md`](reports/v1_ga_release_scorecard.md)).

---

## Documentation & Wiki Index

### Operational Handbook ([GitHub Wiki](https://github.com/himanshu2408/enterprise-context-scout/wiki))

| Wiki Guide | Contents |
| :--- | :--- |
| **[Getting Started](https://github.com/himanshu2408/enterprise-context-scout/wiki/Getting-Started)** | Hardware matrix, OS-specific `uv` extras, Hugging Face auth vs. ungated `BAAI/bge-m3`, Track 1 walkthrough, dev Bearer tokens |
| **[Local Models & BYO Open Weights](https://github.com/himanshu2408/enterprise-context-scout/wiki/Local-Models-and-BYO-Open-Weights)** | Apple Silicon `mlx-lm` singleton cache, Linux GPU `vLLM`/`SGLang`, `model_registry.yaml`, blue/green `embedding_spaces`, keyless Vertex AI |
| **[Custom Domains & `rsLoRA` Training](https://github.com/himanshu2408/enterprise-context-scout/wiki/Custom-Domains-and-rsLoRA-Training)** | Declarative `DomainPack` manifests, Git Merkle + Docling sync, distillation, MLX & CUDA PEFT `rsLoRA`, split/canary audits, base-model migration |
| **[MCP & API Integration](https://github.com/himanshu2408/enterprise-context-scout/wiki/MCP-and-API-Integration)** | IDE Stateless Streamable HTTP MCP (`2026-07-28`) config, REST/SSE endpoints, Cloud IAP/OIDC/SCIM 2.0 auth, HITL handoff |
| **[Operations, Deployment & DR](https://github.com/himanshu2408/enterprise-context-scout/wiki/Operations-Deployment-and-DR)** | Single-host `docker-compose.enterprise.yml`, GKE/EKS/AKS/On-Prem K8s, air-gap bundles, `<60s` purge, PITR `reconcile-state`, 10-dimension baselines |
| **[Troubleshooting & FAQ](https://github.com/himanshu2408/enterprise-context-scout/wiki/Troubleshooting-and-FAQ)** | HF gating, Apple Silicon memory tuning, `ModelUnavailableError`, `$0` abstention, MCP headers, distroless base OS disclosure |

### Architecture, Security & Benchmarks (Repository)

| Document | Contents |
| :--- | :--- |
| **[`ARCHITECTURE_BLUEPRINT.md`](ARCHITECTURE_BLUEPRINT.md)** | Full architecture, 30-table Alembic PG17 schema (`0001`–`0037`), Pydantic v2 contracts, 5-pillar retrieval, V3 whole-doc hybrid cascade, 3-graph ADK & BYO-LLM/rsLoRA design |
| **[`docs/SECURITY_AND_GOVERNANCE.md`](docs/SECURITY_AND_GOVERNANCE.md)** | Zero-trust Cloud IAP/OIDC/SCIM 2.0 auth, PG17 `FORCE RLS`, `OWASP ASI01`–`ASI10` controls, `<60s` secret purge, WORM audit chain, deployment topology |
| **[`reports/v1_ga_release_scorecard.md`](reports/v1_ga_release_scorecard.md)** | Authoritative verification scorecard (`L1`–`L12`) with Wilson CIs, `512k` & `MultiHopRAG` holdouts, empirical Metal GPU M7 metrics, and environment disclosures |
| **[`docs/BENCHMARKS_AND_ENGINEERING_LOG.md`](docs/BENCHMARKS_AND_ENGINEERING_LOG.md)** | Full A/B benchmark ledger, run-tag provenance, confidence intervals, and Stage 1–11 engineering progression log |
| **[`reports/layer_b_latency_and_model_shootout_report.md`](reports/layer_b_latency_and_model_shootout_report.md)** | Apple Silicon (`48 GB`, `mlx-lm`) Layer B timing telemetry (`TTFT`, `tok/s`, Peak Metal) and 6-arm `Dev-50` MoE/cascade comparison (`NO-GO` gate) |
| **[`reports/gcp_gke_live_deployment_qualification.md`](reports/gcp_gke_live_deployment_qualification.md)** | Live ephemeral GKE + Cloud SQL PG17 (`23/23 FORCE RLS`, `--auto-iam-authn --psc`) + Memorystore TLS `:6378` & `0`-orphan teardown proof |
| **[`reports/baselines/LATEST_BASELINE_COMPARISON.md`](reports/baselines/LATEST_BASELINE_COMPARISON.md)** | 10-dimension longitudinal baseline comparison & hard SLA gate ledger |
| **[`docs/ARCHITECTURE_DEEP_DIVE.md`](docs/ARCHITECTURE_DEEP_DIVE.md)** | Deep dive into internal pipeline stages, AST closure, multi-hop document retrieval, and SSE streaming |
| **[`docs/CUSTOM_DOMAINS_AND_TRAINING.md`](docs/CUSTOM_DOMAINS_AND_TRAINING.md)** | In-repo reference for declarative `domains/<id>/{domain,specialization,glossary}.yaml` packs, distillation, and `rsLoRA` training |
| **[`docs/PLUGIN_CONNECTOR_AUTHORING_GUIDE.md`](docs/PLUGIN_CONNECTOR_AUTHORING_GUIDE.md)** | Implementing custom `LanguagePlugin`, `DomainPlugin`, and `SourceConnectorPlugin` extensions |
| **[`TEST_INFRA.md`](TEST_INFRA.md)** | Dual-track E2E test architecture (`109` Python modules / `1,307` tests + `83` Vitest), statistical bounds, and verification gates |
| **[`docs/ROADMAP_AND_KNOWN_LIMITS.md`](docs/ROADMAP_AND_KNOWN_LIMITS.md)** | Concise product scope, operational boundaries, and post-GA engineering roadmap |

---

## License

Copyright 2026 Himanshu Singh. Licensed under the [Apache License, Version 2.0](LICENSE) (see [`NOTICE`](NOTICE)).
