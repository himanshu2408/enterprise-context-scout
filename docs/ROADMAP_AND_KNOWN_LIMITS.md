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
3. **Database Schema & Migrations:** `sql/001_init_schema.sql`, `sql/002_production_enterprise_schema.sql`, `src/context_scout/db/schema.py`, and Alembic `0001..0028` maintain 23-table PostgreSQL 17 `FORCE ROW LEVEL SECURITY` parity under `NOBYPASSRLS` (with `0025`–`0028` adding `LEAKPROOF` FTS pushdown, `chunk_ordinal`, nullable float32 `embedding`, and concurrent `idx_doc_chunks_natural_lookup` & `idx_doc_chunks_title_fts`).
4. **Remote Zoekt Multi-Tenancy:** Shared remote Zoekt shards are namespaced strictly as `{tenant_id}::{repo_name}` across search queries, reconciliation, and artifact purge operations.
5. **Small-Dataset Prose `rsLoRA` OOD Trade-Off & `3.8B`-Active Synthesis Ceiling (`PR #90` / `PR #101`):** While code-pointer `rsLoRA` adapters (`N=12` M7 & 50-repo polyglot) achieve `98.3%–100%` schema validity, our 54-row (`34`-RFC) prose `rsLoRA`+DPO experiment (`PR #90`) regressed unseen `MultiHopRAG` (`N=160`) by `-10.00 pp` (`80.63% -> 70.63%`, `22.6%` fallback rate) and is quarantined (`lora=none` default). With `Gemma-4 26B-A4B-4bit` (`3.8B` active parameters, `lora=none`) under the strict `Qwen3-8B-4bit v2` judge (`PR #101`), `512k` retrieval hits `83.01%` `R@10` (`Dev-50`) / `77.17%` (`dev-150`) with `79.45%` answer completeness and `71.31%` doc recall, while binary strictness on dense company docs caps `Dev-50` `overall_score` at `54.56%` (`Stage-0 v2: 26.00%`, `PR #89 v2: 56.09%`); locked `Test-350` re-qualification is deferred until pairing `AgenticDocRetriever` with a stronger dense BYO open-weights synthesizer (`Qwen3-32B` / `Llama-4` / Vertex handoff).

## 3. Post-GA Engineering Roadmap
- **Tier-1 Agentic Multi-Hop Recall & `Qwen3-8B v2` Official Evaluation (`PR #88`–`PR #90` & `PR #101`):** Shipped PG17 `LEAKPROOF` FTS `0025`–`0028` (`4,110 MB` `halfvec(768)` HNSW across `2,105,629` chunks / `511,957` indexed docs [`511,962` raw HF]), bounded LLM `AgenticDocRetriever` (`max_hops=3`, `MATERIALIZED` `query_fts_gin_scan_limit=3000` + `plainto_tsquery` GIN fix, `0` SQL timeouts, `0/100` agentic failures), fail-closed `:54330` bench DB isolation, and `Qwen3-8B-4bit v2` judging—achieving **`82.50%` overall** (`R@10 = 94.44%`, `R@20 = 97.78%`, `extra_docs = 1.125`) on disjoint `MultiHopRAG` `MH-dev-40` (`N=40`, `629` indexed / `609` raw HF docs) and **`83.01%` `R@10` / `79.45%` completeness / `71.31%` doc recall / `1.82` `extra_docs` / `54.56%` overall** on `512k Dev-50` (`N=50`, `lora=none`).
- **External Open-Source Benchmark Expansion:** Expand `src/context_scout/evals/unseen_ab_benchmark.py` with additional pinned public-repo evaluations across Rust, Go, and multi-service monorepos.
- **Live PostgreSQL CI Coverage Extension:** Expand container-backed `S3` + `Zoekt` integration tests using ephemeral Testcontainers/Docker Compose services.
- **Supply-Chain & Release Hardening:** Maintain SBOM (`scripts/generate_aibom.py`), Trivy CRITICAL library/IaC gates, kubeconform strict manifest checks, zero-CVE distroless base migration (`v1.2.0`), and SLSA build provenance attestations (`release-supply-chain.yml`).
- **Longitudinal Baseline & MLX Serving Efficiency:** Track 10-dimension release deltas (`scripts/enterprise_baseline.py` -> `reports/baselines/`) and process-singleton Metal GPU caching (`ProcessMLXModelCache`).
