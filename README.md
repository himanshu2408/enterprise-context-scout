# Enterprise Context Scout (`v1.1.1`)

[![Release](https://img.shields.io/github/v/release/himanshu2408/enterprise-context-scout?label=release)](https://github.com/himanshu2408/enterprise-context-scout/releases/tag/v1.1.1)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.11%E2%80%933.13-3776AB.svg)](pyproject.toml)
[![PostgreSQL](https://img.shields.io/badge/PostgreSQL%2017-23%2F23%20FORCE%20RLS-336791.svg)](docs/SECURITY_AND_GOVERNANCE.md)
[![MCP](https://img.shields.io/badge/MCP-Stateless%20HTTP%202026--07--28-6B4FBB.svg)](https://github.com/himanshu2408/enterprise-context-scout/wiki/MCP-and-API-Integration)
[![OWASP](https://img.shields.io/badge/OWASP%20Agentic-ASI01%E2%80%93ASI10%20Verified-2E8540.svg)](reports/v1_ga_release_scorecard.md)

**Enterprise Context Scout** is a 100% self-hosted, cloud- and model-agnostic **Enterprise Context Control Plane** for private VPCs and air-gapped Kubernetes clusters. It sits in front of coding agents, IDE MCP clients, and internal engineering assistants to resolve multi-repository codebases and enterprise wikis locally at `$0` API cost—enforcing tenant and document ACLs inside the PostgreSQL 17 kernel, verifying every symbol and citation deterministically before synthesis, and abstaining at `$0.00` paid tokens when indexed evidence is insufficient.

[Why Scout](#why-enterprise-context-scout) · [Architecture](#system-architecture) · [Setup Tracks](#getting-started-choose-your-setup-track) · [Deployment](#production-deployment-guide) · [Verified Scorecard](#measured-verification-scorecard-l1l12) · [Wiki & Docs](#documentation--wiki-index)

---

## Why Enterprise Context Scout?

| Failure Mode | Naive Vector RAG / Raw Frontier Context Dump | Enterprise Context Scout (`v1.1.1`) |
| :--- | :--- | :--- |
| **Token Economics** | Multi-turn agent loops burn 75–92% of paid input tokens scanning directories and chasing imports—and still bill full API rates when the answer isn't indexed | **`91.89%`** PG17 frontier token savings (`81.96%` median on `N=30` unseen PRs); **`$0.00`** paid tokens on out-of-domain/unanswerable abstention |
| **Code Graph Precision** | Fixed-size chunking severs functions from imported types, callers, and cross-service contracts; breaks on bulk renames and unmerged MRs | **5-Pillar Retrieval:** Zoekt RE2 trigram + CoW MR overlays, **15-plugin** Tree-sitter/SCIP call graphs, `halfvec(D)` HNSW, BM25+Docling tables, AST side-effects & RFC drift detection |
| **Tenant & ACL Security** | Prompt-level RBAC or shared vector indexes leak restricted repos, Confluence subtrees, and LoRA-memorized tenant data | **`23/23` PostgreSQL 17 `FORCE RLS`** (`NOBYPASSRLS`), `<60s` transitive ACL sync & secret purge, **`OWASP ASI01`–`ASI10`**, `ASI05` **zero host RCE**, `ASI06` `training_scope_ceiling` + `0/10` canary gate |
| **Model & Cloud Lock-In** | Hardcoded to one cloud LLM, fixed embedding dimension, or proprietary cloud runtime | **`$0` Gemma 4 defaults** + governed BYO open-weights (`Qwen3`/`Devstral`/`DeepSeek`/`Llama 4`/`Phi-4`/`Granite`/`bge-m3`) via `vLLM`/`SGLang`/`mlx-lm`; zero-downtime `embedding_spaces` migrations; GKE/EKS/AKS/On-Prem IaC |
| **Verification & Grounding** | Silent hallucinations, stale doc answers, or fabricated prose when upstream models degrade | Deterministic `PreFlightValidator` + exact NFKC `ClaimVerifier` (`100%` citation faithfulness, `0%` missing `chunk_id`); honest `degraded_extractive_reranked` fallback or fail-closed abstention |

---

## System Architecture

```mermaid
flowchart TD
  Client["Clients: IDE Stateless HTTP MCP (2026-07-28) / Enterprise Chatbots (REST & SSE) / Air-Gapped React Workbench / CLI"] --> Edge

  subgraph Edge["Zero-Trust Perimeter (OWASP ASI01–ASI10)"]
    Auth["Cloud IAP (ES256) / OIDC + SCIM 2.0 -> Out-of-Band PrincipalContext (ContextVar)"]
    Guard["GuardrailProviderSPI: 128-bit XML Nonces + WHATWG HTML5 O(n) Anti-ReDoS + SecretRedactor"]
    Audit["WORM Hash-Chained AuditEventChainService -> PG17 + SIEM / Cloud Logging + EU BetrVG"]
    Auth --> Guard --> Audit
  end

  Guard --> Orch

  subgraph Orch["3-Graph google-adk Orchestrator"]
    G0["Graph 0: Multi-Turn Session Compactor & Git Commit-Drift Detector"]
    G1["Graph 1: Intent Planner & 5-Pillar Federated Retrieval + Cross-Encoder Reranker"]
    G2["Graph 2: Deterministic Pre-Flight Gate + ClaimVerifier + $0 Abstention / Handoff"]
    G0 --> G1 --> G2
  end

  subgraph Retrieval["5-Pillar Code + Document Retrieval (PostgreSQL 17 23/23 FORCE RLS)"]
    P1["Pillar 1: Zoekt RE2 Trigram Search (Tenant Shards) + CoW MR/PR Overlays"]
    P2["Pillar 2: 15-Plugin Tree-sitter & SCIP Call Graph + CODEOWNERS / Backstage"]
    P3["Pillar 3: PG17 halfvec(D) Blue/Green HNSW (embedding_spaces)"]
    P4["Pillar 4: BM25 tsvector + pg_trgm + glossary.yaml + Docling Tables"]
    P5["Pillar 5: AST Side-Effects & Living Repo Wiki + ConflictDetector"]
  end

  subgraph Models["Local & Self-Hosted Model Plane ($0 Default + Governed BYO)"]
    Base["$0 Defaults: Gemma 4 + EmbeddingGemma-2 + ShieldGemma-2\nBYO Open-Weights: Qwen3, Mistral/Devstral, DeepSeek, Llama 4, Phi-4, Granite (vLLM/SGLang/mlx-lm)"]
    LoRA["ACL AdapterRouter (OWASP ASI06 training_scope_ceiling)\nrsLoRA + 0/10 CanaryMemorizationGate + Per-Pod AdapterSyncSidecar (gs:// & s3://)"]
    Quota["RedisGPUQuotaManager (P0/P1/P2 Fair-Share) + Degraded Extractive Fallback"]
    Base --> LoRA --> Quota
  end

  subgraph Sync["Connector & DR Plane (<60s Transitive ACLs & Purge)"]
    Conn["GitLab 18.7+ / GitHub App / Confluence / Jira / Air-Gapped Bundle (3-Tier Sync)"]
    Purge["<60s ArtifactPurgeCoordinator + PITR StateReconciler (PG17 / Zoekt / GCS-S3)"]
  end

  G1 <--> Retrieval
  G1 <--> Models
  Sync --> Retrieval
  G2 -->|"Fail after local $0 retry"| Abstain["InsufficientContextDiagnostic (paid_tokens_spent = 0)"]
  G2 -->|"Verified ContextPack"| Out["5-Format IDE Export / Optional Keyless Vertex AI Handoff (Zero Host RCE)"]
```

### Core Engineering Pillars

1. **5-Pillar Retrieval & 3-Graph `google-adk` Orchestration:** Tenant-namespaced Zoekt RE2 trigram search (`{tenant_id}::{repo_name}`) + Copy-on-Write MR overlays (`ref_snapshots`, `overlay_file_deltas`); **15 built-in `LanguagePlugin`s** (`6` Tree-sitter grammars + `9` structural/contract/SCIP extractors, fail-closed on syntax errors, `<250 ms` anti-ReDoS); PG17 `halfvec(D)` blue/green `embedding_spaces` (`768d <-> 1024d/2560d`); BM25 + `pg_trgm` + disjunctive `glossary.yaml` + Docling/LaTeX tables; Pillar-5 AST `side_effects` + living repo wiki + `ConflictDetector`; deterministic `PreFlightValidator` + NFKC `ClaimVerifier`.
2. **PostgreSQL 17 `23/23` `FORCE RLS` & `<60s` Transitive ACL / Purge Engine:** All `23/23` public tables across `squawk`-clean Alembic `0001`–`0028` (`27` forward revisions `0002`–`0028`, including `LEAKPROOF` FTS pushdown & concurrent natural-lookup/title GIN indexes) enforce `tenant_id UUID NOT NULL` + `ENABLE`/`FORCE ROW LEVEL SECURITY` under `scout_app_user` (`NOSUPERUSER NOBYPASSRLS NOINHERIT`); runtime services and distillation jobs never receive `db_admin_url`. 3-tier connector sync (webhooks + watermark poll + reconcile with `429` Retry-After backoff) mirrors GitLab `18.7+`, GitHub App, Confluence ancestor, and Jira security ACLs, paired with `<60s` `ArtifactPurgeCoordinator` and PITR `StateReconciler`.
3. **`$0` Gemma 4 Defaults, Governed BYO Open-Weights & ACL-Safe `rsLoRA`:** `ModelGovernancePolicy` (`config/model_registry.yaml`) enforces `.safetensors`-only weights, `trust_remote_code=False`, SPDX allowlists, and `allow_external_cloud_egress=false`. `SpecializationCompiler` compiles declarative `domains/<id>/{domain,specialization,glossary}.yaml` packs (`use_rslora=True`, `use_dora=False`, frozen MoE routers, 3-way SHA-256 disjoint splits, `0/10` `CanaryMemorizationGate`, `OWASP ASI06` `AdapterRouter`, Cosign `AdapterSyncSidecar`). On Apple Silicon, `ProcessMLXModelCache` cuts live MLX SSE TTFE by **`-65.72%`**.
4. **`OWASP ASI01`–`ASI10`, Stateless HTTP MCP & Air-Gapped UI:** 128-bit XML nonces + $O(n)$ 11-state WHATWG HTML5 scanner (`<= 31 ms` on `130 KB` payloads), `0` `shell=True` calls and `custom_patch`/host-`pytest` blocked (`ASI05`), Cloud IAP (`ES256`)/OIDC + SCIM 2.0 immediate `active=false` Bearer revocation, WORM hash-chained SIEM audit + EU `BetrVG §87`, CycloneDX `1.6` AI-BOM (`539` components), Stateless Streamable HTTP MCP (`2026-07-28`), and an air-gapped 3-persona React Workbench (`0` external requests, `5/5` self-hosted `.woff2`, WCAG 2.2 AA).

---

## Getting Started: Choose Your Setup Track

Enterprise Context Scout runs a real PostgreSQL 17 `FORCE RLS` control plane, neural embeddings, optional local/VPC open-weights LLMs, and optional `rsLoRA` training pipelines. Choose the track that matches your hardware and goal—detailed walkthroughs for every track live in the **[GitHub Wiki](https://github.com/himanshu2408/enterprise-context-scout/wiki)**:

| Track | What You Get Running | Minimum Hardware | Model Downloads & Auth | Realistic First-Run Time | Deep-Dive Guide |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Track 1: Retrieval & Control Plane Sandbox** *(Start here)* | PG17 `23/23` `FORCE RLS`, `seed-demo` (4 real domains + CoW MR overlay), FastAPI `:8080`, Stateless HTTP MCP, Air-Gapped React Workbench `:5173` | macOS / Linux (`8 GB+ RAM`), Docker, Python `3.11–3.13`, Node `20+` | Embedder only: `google/embeddinggemma-2` (~1.2 GB, needs `hf auth login`) **or** ungated `BAAI/bge-m3` (~2.2 GB, zero token) | **`~10–15 min`** | [Wiki: Getting Started](https://github.com/himanshu2408/enterprise-context-scout/wiki/Getting-Started) |
| **Track 2: Live Local Open-Weights LLM (`mlx-lm` or `vLLM` / `SGLang`)** | Track 1 + live `$0` local generation (`Gemma 4` default or BYO `Qwen3`/`Devstral`/`Llama 4`/`DeepSeek`/`Phi-4`/`Granite`) + optional keyless Vertex AI handoff | Apple Silicon (`32–48 GB` for `26B-A4B-4bit`, `16 GB` for `E4B-4bit`) **or** Linux NVIDIA GPU (`24 GB+ VRAM`, CUDA `12.8`) | `~14–15 GB` (`26B-A4B-4bit`) or `~4–5 GB` (`E4B-4bit`) or BYO weights | **`~20–60 min`** *(bandwidth-bound)* | [Wiki: Local Models & BYO Open Weights](https://github.com/himanshu2408/enterprise-context-scout/wiki/Local-Models-and-BYO-Open-Weights) |
| **Track 3: Onboard Your Own Repo/Docs & Train `rsLoRA`** | Scaffold a declarative `DomainPack`, index your Git repos/docs (`sync` / `import-bundle`), distill verified JSONL, train & audit `rsLoRA` adapters | Apple Silicon `32–48 GB` (`--mlx-native`) **or** CUDA GPU (`--extra cu128 --extra gpu-train`) **or** Vertex AI | Base weights + distilled trajectories | **`30–90 min`** | [Wiki: Custom Domains & rsLoRA](https://github.com/himanshu2408/enterprise-context-scout/wiki/Custom-Domains-and-rsLoRA-Training) |
| **Track 4: Enterprise Compose, Air-Gapped & Multi-Cloud K8s** | Full 4-image hardened Compose stack (`Nginx -> Uvicorn -> Redis 7.4 -> PG17 -> Zoekt -> vLLM`) or GKE/EKS/AKS/On-Prem K8s + Day-2 DR | Docker Compose `v2` or Kubernetes `1.29+` | Pre-staged offline HF cache (`HF_HUB_OFFLINE=1`) | **`15–30 min`** | [Wiki: Operations, Deployment & DR](https://github.com/himanshu2408/enterprise-context-scout/wiki/Operations-Deployment-and-DR) |

### Track 1 Quickstart: Local Control Plane & Retrieval Sandbox (`~10–15 min`, CPU-Only)

**Prerequisites:** [`uv`](https://docs.astral.sh/uv/), Python `3.11–3.13`, Node.js `20+`, and Docker.

> **Before Step 3 (`seed-demo`):** `seed-demo` computes real semantic embeddings (never zero vectors or PRNG hashes).
> - **Default (`google/embeddinggemma-2`, 768d):** Accept the Gemma license on Hugging Face and run `uv run hf auth login` once (or export `HF_TOKEN`).
> - **Zero-Token Ungated Option:** Set `SCOUT_EMBEDDING_MODEL_ID=BAAI/bge-m3` and `SCOUT_EMBEDDING_DIMENSIONS=1024` in `.env` right after Step 2.

```bash
# 1. Install backend & frontend dependencies
#    macOS Apple Silicon (includes api, worker, local-mlx, dev tools):
uv sync --extra dev
#    Linux CPU-only alternative: uv sync --extra api --extra worker --extra cpu
#    Linux NVIDIA CUDA 12.8 + LoRA training: uv sync --extra api --extra worker --extra cu128 --extra gpu-train
npm --prefix web-ui ci

# 2. Configure local environment, inspect detected hardware, and start PostgreSQL 17 (:54329)
cp .env.example .env
uv run context-scout hardware
docker compose up -d postgres

# 3. Apply Alembic migrations (0001–0028) and seed all 4 demo corpora + CoW MR overlay under FORCE RLS
uv run context-scout seed-demo

# 4. Start the FastAPI + Stateless HTTP MCP backend (:8080) and Air-Gapped React Workbench (:5173)
uv run uvicorn context_scout.api.main:app --env-file .env --host 127.0.0.1 --port 8080
npm --prefix web-ui run dev
```

**Verify Health, Mint a Local Dev Token & Run Your First Grounded Query:**
```bash
curl -sf http://127.0.0.1:8080/api/v1/health/ready

TOKEN=$(curl -sf -X POST http://127.0.0.1:8080/api/v1/auth/session \
  -H "Content-Type: application/json" \
  -d '{"user_id":"local_dev","role":"engineer","allowed_scopes":["public","public_eng","public_docs","domain:code_architecture_scout","domain:enterprise_docs_scout"]}' \
  | python3 -c "import sys,json; print(json.load(sys.stdin)['access_token'])")

curl -sf -X POST http://127.0.0.1:8080/api/v1/scout/query \
  -H "Authorization: Bearer ${TOKEN}" \
  -H "Content-Type: application/json" \
  -d '{"domain_id":"code_architecture_scout","prompt":"How does RLSConnectionManager enforce PostgreSQL 17 FORCE RLS?"}'
```

### Next: Live LLMs, IDE MCP, Custom Training & Verification

- **Attach Apple Silicon `mlx-lm` or GPU `vLLM` / `SGLang` (Track 2):** See **[Local Models & BYO Open Weights](https://github.com/himanshu2408/enterprise-context-scout/wiki/Local-Models-and-BYO-Open-Weights)** for 16 GB vs 32–48 GB Apple Silicon sizing, `vllm serve` `xgrammar` + `--enable-lora` flags, `config/model_registry.yaml` governance, and optional keyless GCP Vertex AI handoff.
- **Connect Cursor / Claude Desktop / VS Code via MCP:** See **[MCP & API Integration](https://github.com/himanshu2408/enterprise-context-scout/wiki/MCP-and-API-Integration)** for Stateless Streamable HTTP MCP (`2026-07-28`) config snippets (`/mcp/code/mcp`, `/mcp/docs/mcp`), SSE streaming, and Cloud IAP / OIDC / SCIM 2.0 auth.
- **Index Your Own Repo/Docs & Train `rsLoRA` (Track 3):** See **[Custom Domains & rsLoRA Training](https://github.com/himanshu2408/enterprise-context-scout/wiki/Custom-Domains-and-rsLoRA-Training)** (`init-domain` -> `sync` -> `distill` -> `train` -> `check_splits_and_ceiling.py` -> `benchmark-domain` -> `migrate-base-model`).

**Run the Built-In Verification & Baseline Suites:**
```bash
# 60-case headless backend & Stateless HTTP MCP middleware authenticity suite (add --live-mlx on Apple Silicon)
make verify-backend

# Full 4-image container + headless Chromium CDP live stack smoke (Nginx -> Uvicorn -> Redis 7.4 -> PG17)
uv run python scripts/smoke_e2e_live_stack.py

# Zero-skip quality gates (ruff, mypy --strict, squawk, 1,225+ pytest, 83 vitest) & 10-dimension baseline SLA check
bash .agents/skills/gate-verify/scripts/run_compact_gates.sh --scope all
make baseline-compare
```

---

## Production Deployment Guide

| Target Platform | IaC / Manifest Path | Key Capabilities |
| :--- | :--- | :--- |
| **Google Cloud GKE** *(Primary Reference)* | [`deploy/terraform/gcp-gke/`](deploy/terraform/gcp-gke/main.tf) + [`deploy/helm/context-scout/values-gcp-gke.yaml`](deploy/helm/context-scout/values-gcp-gke.yaml) | Keyless GKE Workload Identity (`0` SA keys), Cloud SQL PG17 over Private Service Connect (`autoIamAuthn`), Memorystore Redis, CMEK GCS (`gs://`), Cloud Armor, Cloud IAP, optional keyless Vertex AI handoff |
| **AWS EKS / Azure AKS / On-Prem K8s** | [`deploy/terraform/aws-eks/`](deploy/terraform/aws-eks/main.tf), [`deploy/terraform/azure-aks/`](deploy/terraform/azure-aks/main.tf), [`deploy/terraform/onprem-k8s/`](deploy/terraform/onprem-k8s/main.tf) + [`deploy/helm/context-scout/values.yaml`](deploy/helm/context-scout/values.yaml) | Portable IRSA / Azure Workload Identity / air-gapped K8s overlays with `s3://` object storage, KEDA autoscaling, `NetworkPolicies`, and `vllm-statefulset` + Cosign `AdapterSyncSidecar` |
| **Single-Host Enterprise Compose** | [`docker-compose.enterprise.yml`](docker-compose.enterprise.yml) + [`deploy/docker/`](deploy/docker/) | Slim `<2.0 GiB` distroless non-root (`uid=65532`) Python containers (`api`, `worker`, `sidecar`), Alpine nginx air-gapped `webui`, one-shot `db-migrate`, zero `SCOUT_DB_ADMIN_URL` in runtime services |
| **Isolated Domain Dogfooding** | [`examples/quant_dogfood/`](examples/quant_dogfood/) | Reference domain plugin demonstrating custom contracts, harvesters, and evaluation datasets strictly isolated from core `src/`, `sql/`, `domains/`, and `web-ui/` (`FINANCE_PLUGIN_ALLOWLIST == frozenset()`) |

---

## Measured Verification Scorecard (`L1`–`L12`)

Full empirical evidence, 95% Wilson confidence intervals, environment disclosures, and reproducible commands are published in **[`reports/v1_ga_release_scorecard.md`](reports/v1_ga_release_scorecard.md)** and **[`reports/baselines/LATEST_BASELINE_COMPARISON.md`](reports/baselines/LATEST_BASELINE_COMPARISON.md)**.

| Gate | Verification Scope | Measured Result (`v1.1.1`) | Status |
| :--- | :--- | :--- | :---: |
| **L1: Static, Types & Modularity** | `ruff`, `mypy --strict`, `web-ui` lint/tsc/build, `<=1,200 LOC` cap, domain neutrality | `0` errors across `441` strict mypy files & `web-ui` TS; `src_max_file_loc = 1,199` (`305` `src/` files); `0` open Dependabot CVEs; `FINANCE_PLUGIN_ALLOWLIST == frozenset()` | **PASS** |
| **L2: Zero-Skip Test Suite** | Full `pytest` (`99` modules, incl. PG17 / Testcontainers) + live Metal MLX & `vitest` | `1,225/1,225` `-m "not live"` `pytest` (`99` modules, `0` failed, `0` skipped) + `90/90` live Metal GPU & open-access arXiv tests; `83/83` `vitest` (`11` suites) | **PASS** |
| **L3: Kernel `FORCE RLS` & Alembic** | `squawk` PG17 DDL lint + catalog audit (`pg_class`/`pg_roles`) | `27` forward migrations (`0002`–`0028`) `0` violations; `23/23` tables `FORCE RLS` (`scout_app_user` `NOBYPASSRLS NOINHERIT`) | **PASS** |
| **L4: Transitive ACLs & `<60s` Purge** | GitLab `18.7+`, GitHub App, Confluence, Jira, air-gap bundle, purge | `100%` pass across all connector ACL, `429` Retry-After backoff, and `<60s` multi-store purge + cross-tenant `403` suites | **PASS** |
| **L5: Polyglot AST/SCIP & Overlays** | 15-plugin AST/SCIP, anti-ReDoS `<250 ms`, CoW MR overlays, Docling | `100%` pass across `15` `LanguagePlugin`s (`6` Tree-sitter + `9` structural/contract/SCIP); `100 KB` HCL `24.74 ms`; syntax errors fail closed | **PASS** |
| **L6: Retrieval, 10K Wiki & Economics** | PG17 eval harness, 60-case live Metal `verify-backend`, `10,000`-page wiki (`N=71`) | Sufficiency `100.0%` (`7/7`), Recall@5 `100.0%` (`5/5`), Faithfulness `100.0%`, PG17 Token Savings `91.89%`; 10K Wiki Conflicts `10/10`, Freshness `27/27`, Refusals `0/51`; `60/60` live Metal `verify-backend` PASS (`$0.00` cloud spend) | **PASS** |
| **L7: OWASP `ASI01`–`ASI10` & Fuzzing** | Security matrix, Schemathesis + Hypothesis fuzzing, mutation gates | `21/21` OWASP matrix; `62/62` Schemathesis subtests (`31` ops, `0` 5xx); `5/5` Hypothesis invariants; `88.71%` (`432/487`) AST & `100%` (`529/529`) `mutmut` kill | **PASS** |
| **L8: BYO-LLM, Agentic `512k` & Multi-LoRA Safety** | Empirical Metal GPU `rsLoRA` M7 (`N=12`), `512k` (`2.1M`-chunk) & `MultiHopRAG` (`Qwen3-8B-4bit v2` judge, `Gemma-4 26B-A4B-4bit`, `lora=none`), `0/10` canary | Empirical code M7 PASS: `0.0% -> 100.0%` zero-shot schema, `-91.97%` prompt tokens, `67.67 tok/s`; `PR #101` (`lora=none`, `PR #90` 54-row adapter quarantined after `-10 pp` OOD `MultiHopRAG` `80.63% -> 70.63%` & `22.6%` fallback): `512k Dev-50` (`N=50`) `R@10 = 83.01%` (`dev-150`: `77.17%`), `completeness = 79.45%`, `doc_recall = 71.31%`, `extra_docs = 1.82`, `overall = 54.56%` (`Stage-0: 26.00%`, `PR #89: 56.09%`, locked `Test-350` deferred); disjoint `MH-dev-40` (`N=40`) `R@10 = 94.44%`, `R@20 = 97.78%`, **`overall = 82.50%`**, `extra_docs = 1.125`; `4/4` packs pass split audit | **PASS** |
| **L9: Concurrency & Chaos DR** | `50` mixed-tenant SSE+MCP, concurrent PG17 soak + chaos failover, PITR DR | `50/50` (`25` SSE + `25` MCP) `0` leaks; `80/80` soak (`20.12 rps`, `0%` err, `151.39 ms` chaos RTO, `0` RPO loss); `1.55–1.60 MB/s` air-gap bundle | **PASS** |
| **L10: Air-Gapped UI & WCAG 2.2 AA** | Vitest + axe WCAG 2.2 AA + live 4-container Nginx/Chrome CDP smoke | `83/83` Vitest, `5/5` self-hosted `.woff2`, `41/41` live Nginx+Chrome CDP checks (`0` external requests, `4` tabs, `2,729 ms` SSE, `0` console/CSP errors) | **PASS** |
| **L11a: IaC, AI-BOM & Slim Containers** | Helm, 4-cloud Terraform, 4 slim images (`v1.1.1`), CycloneDX `1.6` AI-BOM | All images `<2.0 GiB` (`api` `1896.41`, `worker` `1871.67`, `sidecar` `349.18`, `webui` `96.55 MiB`, `uid=65532`); `539`-component Cosign-verified AI-BOM; `0` app/webui CVEs | **PASS** |
| **L11b: Distroless Base OS Image** | Upstream `gcr.io/distroless/python3-debian12:nonroot` OS layer | `0` Python/webui CVEs; immutable upstream Debian 12.13 OS-layer CVEs formally risk-accepted (`v1.2.0` zero-CVE base migration tracked) | **DOCUMENTED** |
| **L12: Baseline Ledger & Scorecard** | Tracked-file hygiene, 10-dimension baseline comparison, `v1.1.1` parity | `0` internal scaffolding identifiers across `git ls-files`; `v1.0.1->v1.1.1` live MLX TTFE `-65.72%`; `0` baseline SLA violations; `1.1.1` parity across 7 manifests | **PASS** |

---

## Documentation & Wiki Index

### Operational Handbook ([GitHub Wiki](https://github.com/himanshu2408/enterprise-context-scout/wiki))

| Wiki Guide | Contents |
| :--- | :--- |
| **[Getting Started](https://github.com/himanshu2408/enterprise-context-scout/wiki/Getting-Started)** | Hardware matrix, OS-specific `uv` extras, Hugging Face auth vs. ungated `BAAI/bge-m3`, Track 1 walkthrough, dev Bearer tokens |
| **[Local Models & BYO Open Weights](https://github.com/himanshu2408/enterprise-context-scout/wiki/Local-Models-and-BYO-Open-Weights)** | Apple Silicon `mlx-lm` (`ProcessMLXModelCache`), Linux GPU `vLLM v0.34.0+`/`SGLang`, `model_registry.yaml`, blue/green `embedding_spaces`, keyless Vertex AI |
| **[Custom Domains & `rsLoRA` Training](https://github.com/himanshu2408/enterprise-context-scout/wiki/Custom-Domains-and-rsLoRA-Training)** | Declarative `DomainPack` manifests, Git Merkle + Docling sync, distillation, MLX & CUDA PEFT `rsLoRA`, `ASI06` split/canary audits, base-model migration |
| **[MCP & API Integration](https://github.com/himanshu2408/enterprise-context-scout/wiki/MCP-and-API-Integration)** | IDE Stateless Streamable HTTP MCP (`2026-07-28`) config, REST/SSE endpoints, Cloud IAP/OIDC/SCIM 2.0 auth, `ASI05`-safe HITL handoff |
| **[Operations, Deployment & DR](https://github.com/himanshu2408/enterprise-context-scout/wiki/Operations-Deployment-and-DR)** | Single-host `docker-compose.enterprise.yml`, GKE/EKS/AKS/On-Prem K8s, air-gap bundles, `<60s` purge, PITR `reconcile-state`, 10-dimension baselines |
| **[Troubleshooting & FAQ](https://github.com/himanshu2408/enterprise-context-scout/wiki/Troubleshooting-and-FAQ)** | HF gating, Apple Silicon memory tuning, `ModelUnavailableError`, `$0` abstention, MCP headers, `L11b` distroless disclosure |

### Architecture, Security & Benchmarks (Repository)

| Document | Contents |
| :--- | :--- |
| **[`ARCHITECTURE_BLUEPRINT.md`](ARCHITECTURE_BLUEPRINT.md)** | Full `v1.1.1` architecture, 23-table Alembic PG17 schema (`0001`–`0028`), Pydantic v2 contracts, 5-pillar retrieval, 3-graph ADK & BYO-LLM/rsLoRA design |
| **[`docs/SECURITY_AND_GOVERNANCE.md`](docs/SECURITY_AND_GOVERNANCE.md)** | Zero-trust Cloud IAP/OIDC/SCIM 2.0 auth, PG17 `FORCE RLS`, `OWASP ASI01`–`ASI10` controls, `<60s` secret purge, WORM audit chain, deployment topology |
| **[`reports/v1_ga_release_scorecard.md`](reports/v1_ga_release_scorecard.md)** | Authoritative `v1.1.1` `L1`–`L12` verification scorecard with Wilson CIs, empirical Metal GPU M7 metrics, and environment disclosures |
| **[`reports/baselines/LATEST_BASELINE_COMPARISON.md`](reports/baselines/LATEST_BASELINE_COMPARISON.md)** | 10-dimension longitudinal baseline comparison & hard SLA gate ledger |
| **[`docs/ARCHITECTURE_DEEP_DIVE.md`](docs/ARCHITECTURE_DEEP_DIVE.md)** | Deep dive into internal pipeline stages, AST closure, contextual document indexing, and SSE streaming |
| **[`docs/CUSTOM_DOMAINS_AND_TRAINING.md`](docs/CUSTOM_DOMAINS_AND_TRAINING.md)** | In-repo reference for declarative `domains/<id>/{domain,specialization,glossary}.yaml` packs, distillation, and `rsLoRA` training |
| **[`docs/PLUGIN_CONNECTOR_AUTHORING_GUIDE.md`](docs/PLUGIN_CONNECTOR_AUTHORING_GUIDE.md)** | Implementing custom `LanguagePlugin`, `DomainPlugin`, and `SourceConnectorPlugin` extensions |
| **[`TEST_INFRA.md`](TEST_INFRA.md)** | Dual-track E2E test architecture, statistical evaluation bounds (Clopper-Pearson / Wilson), and verification gates |
| **[`docs/BENCHMARKS_AND_ENGINEERING_LOG.md`](docs/BENCHMARKS_AND_ENGINEERING_LOG.md)** | Historical A/B benchmark ledger, confidence intervals, and engineering progression log |

---

## License

Copyright 2026 Himanshu Singh. Licensed under the [Apache License, Version 2.0](LICENSE) (see [`NOTICE`](NOTICE)).
