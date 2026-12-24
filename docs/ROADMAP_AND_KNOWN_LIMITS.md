# Enterprise Context Scout — Roadmap & Known Limits (`v1.2.0`)

> Concise roadmap and operational boundaries for **Enterprise Context Scout**.

## 1. Product Scope & Supported Sources
- **Source Code & VCS:** GitHub / GitHub Enterprise, GitLab / Self-Managed GitLab, Local Git, and offline Air-Gap Bundles (`deploy/airgap/create_airgap_bundle.sh`).
- **Engineering Knowledge & Tracking:** Atlassian Confluence and Jira (epic/parent links, MR/PR cross-links).
- **Polyglot AST & Contracts (`15` built-in plugins):** Python, TypeScript/JavaScript, React/Redux, Storybook, C#, Java/Spring, Kotlin, Go, Rust, SQL/dbt, Terraform/HCL, OpenAPI/AsyncAPI/GraphQL, Protobuf/gRPC, Templates/i18n, and SCIP indexes.

Non-engineering suites (Slack, Google Drive, SharePoint) are intentionally out of scope.

## 2. Operational Boundaries & Known Limits
1. **Zero-Key Onboarding & Air-Gapped Serving:** Default local embeddings use ungated `Qwen/Qwen3-Embedding-0.6B` (`768d` MRL, Apache-2.0) paired with `SCOUT_EMBEDDING_DIMENSIONS=768` (no HF token required; `google/embeddinggemma-2` is optional with `HF_TOKEN`). Load local docs directly via `uv run context-scout ingest-docs <path> --domain <id>`. Pre-stage embedder/LLM weights for air-gapped serving; `SCOUT_USE_HASH_EMBEDDINGS_FOR_TESTS` fails closed in `production`, `prod`, `staging`, and `qa`.
2. **Container Footprint vs. GPU:** Default `api`/`worker` images target `< 2.0 GiB` with CPU PyTorch (`ARG TORCH_BACKEND=cpu`). GPU QLoRA and `vLLM` multi-LoRA serving require `gpu-train`/`cu128` extras on CUDA 12.8.
3. **Database Schema & Migrations:** `sql/001_init_schema.sql`, `sql/002_production_enterprise_schema.sql`, `src/context_scout/db/schema.py`, and Alembic `0001..0037` enforce **30-table** PG17 `FORCE RLS` under `NOBYPASSRLS` (`0025`–`0030`: `LEAKPROOF` FTS/`arrayoverlap` pushdown, `chunk_ordinal`, nullable `embedding`, lookup/title indexes; `0036`–`0037`: generic `doc_documents_v3` whole-doc storage with `body_fts` and concurrent GIN/BTREE indexes).
4. **Remote Zoekt Multi-Tenancy:** Shards are namespaced `{tenant_id}::{repo_name}` across search, reconciliation, and purge.
5. **Prose `rsLoRA` OOD Trade-Off & Synthesis Scope:** Code `rsLoRA` hits `98.3%–100%` schema validity, whereas the 54-row prose `rsLoRA`+DPO adapter regressed `MultiHopRAG` `-10.00 pp` (`80.63% -> 70.63%`) and stays quarantined (`lora=none`). Long-context V3 synthesis (`Qwen/Qwen3.8-27B-FP8`, `54k` doc budget) stays **GPU-only**; local Apple Silicon (`mlx-lm`) verifies retrieval, reranking, verification, and hydration parity only.

## 3. Post-GA Engineering Roadmap
- **V3 Whole-Doc Hybrid Retrieval & Token-Routed Reader (`v1.2.0`, `PR #141`):** Productionized `src/context_scout/retrieval_v3/`, generic Alembic `0036`/`0037` (`30/30` `FORCE RLS`), optional `[retrieval-v3]` SQL-scoped `bm25s`, `COALESCE` `m=24` V1 HNSW planner guard (`0.985` overlap), 4-model equal-weight `LOGIT` cascade (`B1_deep_logit`: `aR@10=90.32%`, `aR@15=91.09%`, `aR@25=91.59%`, `sR@3=88.89%`), and token-routed `54k` GPU reader. **Public-500:** All-500 **`76.99%` raw / `75.18%` adj**, `Test-350` **`77.23%` raw / `75.42%` adj** (`+23.28 pp` vs `v131`), secondary `Gemma-4-26B` `84.37%` (`334` `bf16` + `166` MLX `4bit` disclosed), `89.09%` macro cited recall, `0` live ACL leaks; PG17 `250q` Option B parity `0.00 pp` delta.
- **Earlier `v1.1.1` Milestones (`PR #122`–`#130`):** Shipped Pool-200 + `0030` `LEAKPROOF` Quorum FTS (`Dev-150` `R@10=80.50%`, `p95=17.31s` `3.53x` faster), Option-1 multi-doc promotion (`MH-dev-40` `82.50%`), hit-ordinal hydration, and `Test-350` `v120` (`67.24%` cached local judge) / `MH-160` (`73.75%`).
- **External Benchmark & CI Expansion:** Expand `unseen_ab_benchmark.py` across Rust/Go/monorepos and add container-backed `S3` + `Zoekt` CI tests.
- **Supply Chain & Release Hardening:** Maintain CycloneDX AI-BOM (`scripts/generate_aibom.py`), Trivy/kubeconform gates, zero-CVE distroless base (`v1.2.0`), and SLSA provenance (`release-supply-chain.yml`).
- **Longitudinal Baselines:** Track 10-dimension release deltas (`scripts/enterprise_baseline.py` -> `reports/baselines/`) and `ProcessMLXModelCache`.
