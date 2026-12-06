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
5. **Prose `rsLoRA` OOD Trade-Off & Multi-Doc Retrieval Ceiling (`PR #90`–`#104`):** Code-pointer `rsLoRA` hits `98.3%–100%` schema validity, whereas our 54-row prose `rsLoRA`+DPO adapter (`PR #90`) regressed `MultiHopRAG` (`N=160`) `-10.00 pp` (`80.63% -> 70.63%`) and stays quarantined (`lora=none`). Dense BYO `Qwen3.8-27B-4bit` (`PR #102`/`#104`, Gemma-4 judge) clears `Gemma-4`'s `54.56%` `Dev-50` ceiling (`Dev-150: 71.44%`, blind `Test-350: 64.53%` no-LLM / `65.51%` LLM-hop); multi-doc `completeness` (`R@10=41.77%`) and `semantic` (`41.38%`) remain the `v1.2.0` retrieval/embedder targets.

## 3. Post-GA Engineering Roadmap
- **Tier-1 Agentic Recall, Full-Doc Synthesis & `512k` `Test-350` (`PR #88`–`#104`):** Shipped PG17 `LEAKPROOF` FTS `0025`–`0028` (`2,105,629` chunks / `511,957` docs), bounded `AgenticDocRetriever` (`0` SQL timeouts, `0` ACL leaks), full-doc Map-Reduce, source-modality routing, stratified reranking, and adaptive hydration (`PR #102`/`#104`). `MH-dev-40` (`N=40`, `Qwen3-8B v2` judge) hits **`82.50%` overall** (`R@10=94.44%`); `512k` (`Qwen3.8-27B-4bit`, Gemma-4 judge) hits **`71.44%` `Dev-150`** (`corr=72.67%`, `comp=77.00%`, `doc_recall=67.73%`, `extra_docs=0.873`, `0/150` fallbacks; `Dev-175` no-LLM `R@20=79.92%` `p50=3.45s` vs LLM-hop `80.52%` `18.26s`) and blind **`Test-350` `64.53%` no-LLM** (`R@10=68.28%`, `p50=3.66s`, `1/350` fallbacks, `extra_docs=0.949`, `info_not_found=100%`) vs **`65.51%` LLM-hop** (`R@10=71.57%`, `p50=18.41s`, `24/350` fallbacks, `extra_docs=1.994`).
- **External Open-Source Benchmark Expansion:** Expand `src/context_scout/evals/unseen_ab_benchmark.py` with additional pinned public-repo evaluations across Rust, Go, and multi-service monorepos.
- **Live PostgreSQL CI Coverage Extension:** Expand container-backed `S3` + `Zoekt` integration tests using ephemeral Testcontainers/Docker Compose services.
- **Supply-Chain & Release Hardening:** Maintain SBOM (`scripts/generate_aibom.py`), Trivy CRITICAL library/IaC gates, kubeconform strict manifest checks, zero-CVE distroless base migration (`v1.2.0`), and SLSA build provenance attestations (`release-supply-chain.yml`).
- **Longitudinal Baseline & MLX Serving Efficiency:** Track 10-dimension release deltas (`scripts/enterprise_baseline.py` -> `reports/baselines/`) and process-singleton Metal GPU caching (`ProcessMLXModelCache`).
