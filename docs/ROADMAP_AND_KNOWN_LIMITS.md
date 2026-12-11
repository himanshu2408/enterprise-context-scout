# Enterprise Context Scout — Roadmap & Known Limits (`v1.1.1`)

> Concise engineering roadmap and known system boundaries for **Enterprise Context Scout (`v1.1.1`)**, replacing archived milestone logs previously under `docs/phase_reports/`.

## 1. Product Scope & Supported Sources
Enterprise Context Scout focuses strictly on enterprise engineering stack sources:
- **Source Code & VCS:** GitHub / GitHub Enterprise, GitLab / Self-Managed GitLab, Local Git, and offline Air-Gap Bundles (`deploy/airgap/create_airgap_bundle.sh`).
- **Engineering Knowledge & Tracking:** Atlassian Confluence and Jira (with hierarchical epic/parent links and MR/PR cross-links).
- **Polyglot AST & Contracts (`15` built-in plugins):** Python, TypeScript/JavaScript, React/Redux, Storybook, C#, Java/Spring, Kotlin, Go, Rust, SQL/dbt, Terraform/HCL, OpenAPI/AsyncAPI/GraphQL, Protobuf/gRPC, Templates/i18n, and SCIP indexes.

Non-engineering suites (Slack, Google Drive, SharePoint) are intentionally out of scope.

## 2. Operational Boundaries & Known Limits
1. **Air-Gapped Serving:** Production deployments pre-stage `google/embeddinggemma-2` (or approved local embedders) and base LLM weights offline; `SCOUT_USE_HASH_EMBEDDINGS_FOR_TESTS` fails closed in `production`, `prod`, `staging`, and `qa`.
2. **Container Footprint vs. GPU Specialization:** Default `api` and `worker` runtime images target `< 2.0 GiB` using the CPU PyTorch backend (`ARG TORCH_BACKEND=cpu`). GPU QLoRA distillation and `vLLM` multi-LoRA serving require installing the `gpu-train` / `cu128` extras on CUDA 12.8 nodes.
3. **Database Schema & Migrations:** `sql/001_init_schema.sql`, `sql/002_production_enterprise_schema.sql`, `src/context_scout/db/schema.py`, and Alembic `0001..0030` enforce 23-table PG17 `FORCE RLS` under `NOBYPASSRLS` (`0025`–`0030` add `LEAKPROOF` FTS/`arrayoverlap` pushdown, `chunk_ordinal`, nullable `embedding`, and concurrent lookup/title/`source_type` indexes).
4. **Remote Zoekt Multi-Tenancy:** Shared remote Zoekt shards are namespaced strictly as `{tenant_id}::{repo_name}` across search queries, reconciliation, and artifact purge operations.
5. **Prose `rsLoRA` OOD Trade-Off & `512k` Retrieval Ceiling (`PR #90`–`#130`):** Code `rsLoRA` hits `98.3%–100%` schema validity, whereas the 54-row prose `rsLoRA`+DPO adapter (`PR #90`) regressed `MultiHopRAG` `-10.00 pp` (`80.63% -> 70.63%`) and stays quarantined (`lora=none`). PR-6 `[Context: ...]` prefixes & Hop-2 entity expansion regressed `Dev-150` and were abandoned. Residual `Test-350` gaps sit in `semantic`, `completeness`, and Gemma-4 `MH-160` `temporal_query` abstentions; `Dev-150` Layer B (`prc_dev150_qwen38_v2`, pre-`ECS-307`) lifted Stage-0 (`0.7243 -> 0.7468`) and cut `extra_docs` `-40.5%` (`0.894 -> 0.532`), while `$0` Gemma-4 `onyx_2stage` scored `0.7386` vs PR-4 `0.7559` (blind re-sweep deferred).

## 3. Post-GA Engineering Roadmap
- **PR-0..PR-5 Hardening & `$0` Blind Holdout (`main @ 57b09284`, `PR #122`–`#126`):** Shipped gate acceleration (`PR-0`), `onyx_2stage` parity (`PR-1`), Pool-200 + PG17 FTS (`PR-2`), selective 3-hop + RLS tools (`PR-3`), margin-adaptive synthesis (`PR-4`), and SSE `token_delta` + KV cache (`PR-5`). Frozen `Test-350` (`v120_final_qwen38`, `Qwen3.8-27B-4bit`, `$0` `Gemma-4-26B` judge, `0` leaks): `R@10=72.42%`, `R@20=75.77%`, `p50=5.97s`, **`onyx_2stage=67.24%`**, **`compact=66.02%`**. Frozen `MH-160` (`Gemma-4-26B`, `Qwen3.8-27B` judge): `R@10=90.35%`, `R@20=97.92%`, `overall=73.75%`. DeepSeek cross-judge queued on `.cache/context_scout/benchmarks/reports/answers_512k_test_v120_final_qwen38.jsonl`.
- **PR-A..PR-D (`PR #128`–`#130` + `PR-D`):** `PR-A` fixed Linux `mlx_lm` init (`ECS-298`) and stateless KV + helper routing (`p95` `61.09s -> 19.00s`). `PR-B` shipped Quorum FTS + `0030` `LEAKPROOF` (`Dev-150` `prb_dev150_winner`: `R@10=80.50%`, `R@20=83.52%`, `semantic R@10=68.42%` `+5.26 pp`, `p50=4.71s`, `p95=17.31s` `3.53x` faster, `0` leaks) + opt-in MLX `Qwen3-Reranker` cascade. `PR-C`/`PR-D` shipped Option-1 multi-doc promotion (`MH-dev-40` `prd_mh_dev40_qwen38` **`82.50%`** `+2.50 pp`), hit-ordinal hydration, `ECS-306` Ubuntu CI fixes, and `ECS-307` same-entity supersession restore.
- **External Open-Source Benchmark Expansion:** Expand `src/context_scout/evals/unseen_ab_benchmark.py` across Rust, Go, and multi-service monorepos.
- **Live PostgreSQL CI Coverage Extension:** Expand container-backed `S3` + `Zoekt` integration tests using ephemeral Testcontainers/Docker Compose.
- **Supply-Chain & Release Hardening:** Maintain AI-BOM (`scripts/generate_aibom.py`), Trivy/kubeconform gates, zero-CVE distroless base (`v1.2.0`), and SLSA provenance (`release-supply-chain.yml`).
- **Longitudinal Baseline & MLX Serving Efficiency:** Track 10-dimension release deltas (`scripts/enterprise_baseline.py` -> `reports/baselines/`) and `ProcessMLXModelCache`.
