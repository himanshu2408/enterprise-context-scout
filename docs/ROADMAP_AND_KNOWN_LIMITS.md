# Enterprise Context Scout — Roadmap & Known Limits (`v1.3.0`)

> Concise roadmap and operational boundaries for **Enterprise Context Scout**.

## 1. Product Scope & Supported Sources
- **Source Code & VCS:** GitHub / GitHub Enterprise, GitLab / Self-Managed GitLab, Local Git, and offline Air-Gap Bundles (`deploy/airgap/create_airgap_bundle.sh`).
- **Engineering Knowledge & Tracking:** Atlassian Confluence and Jira (epic/parent links, MR/PR cross-links).
- **Polyglot AST & Contracts (`15` built-in plugins):** Python, TypeScript/JavaScript, React/Redux, Storybook, C#, Java/Spring, Kotlin, Go, Rust, SQL/dbt, Terraform/HCL, OpenAPI/AsyncAPI/GraphQL, Protobuf/gRPC, Templates/i18n, and SCIP indexes.

Non-engineering suites (Slack, Google Drive, SharePoint) are intentionally out of scope.

## 2. Operational Boundaries & Known Limits
1. **Zero-Key Onboarding & Air-Gapped Serving:** Default local embeddings use ungated `Qwen/Qwen3-Embedding-0.6B` (`768d` MRL, Apache-2.0) paired with `ScoutSettings.embedding_dimensions=768` (no HF token required; `google/embeddinggemma-2` is optional with `HF_TOKEN`). Load local docs via `uv run context-scout index docs <path> --domain <id>`. Pre-stage weights for air-gapped serving; `SCOUT_USE_HASH_EMBEDDINGS_FOR_TESTS` fails closed in `production`, `prod`, `staging`, and `qa`.
2. **Container Footprint vs. GPU:** Default `api`/`worker` images use Debian 13 Trixie distroless (`< 2.0 GiB`, `0` fixable `HIGH`/`CRITICAL` Trivy CVEs, `ARG TORCH_BACKEND=cpu`). GPU QLoRA and `vLLM` multi-LoRA require `gpu-train`/`cu128` extras on CUDA 12.8.
3. **Database Schema & Migrations:** Single Alembic bootstrap path (`0001`–`0039`; `docker-compose.yml` no longer mounts competing `/docker-entrypoint-initdb.d/` SQL files) enforcing **30/30** PG17 `FORCE RLS` tables under `NOBYPASSRLS` (`0036`–`0039`: generic `whole_documents` whole-doc storage with `body_fts` and concurrent GIN/BTREE indexes).
4. **Remote Zoekt Multi-Tenancy:** Shards are namespaced `{tenant_id}::{repo_name}` across search, reconciliation, and purge.
5. **Prose `rsLoRA` Quarantine & Long-Context Scope:** Code `rsLoRA` hits `98.3%–100%` schema validity; the 54-row prose `rsLoRA`+DPO adapter regressed `MultiHopRAG` `-10.00 pp` (`80.63% -> 70.63%`) and stays quarantined (`lora=none`). Long-context whole-document synthesis (`Qwen/Qwen3.8-27B-FP8`, `54k` budget) stays **GPU-only**.
6. **Zero-LLM Code Localization Headroom:** On `SWE-bench Verified` (`100q`, `$0` local), AST Func `R@10` reached `44.51%` (`any@10 = 53.1%`, `MRR = 0.3484`). Because `81/96` gold functions live inside top-10 retrieved files, closing the remaining gap without dataset heuristics likely requires a neural code reranker over method bodies.
7. **Evaluation Scope:** `EnterpriseRAG-Bench` `True-Tail Hybrid` (`79.40%` raw / `77.59%` adj, `+2.41 pp`, `p_non_pos=0.0196`, `0/500` parse errors) & `Dense-27B Token-Routed` (`76.99%` / `75.18%`) are on `public-500` (not blind; `228` reused `Dense-27B Token-Routed` + `272` GPU rows). `FRAMES-100` uses a semi-open `2,521`-doc pre-`2024-09-19` Wikipedia snapshot.

## 3. Post-`v1.3.0` Engineering Roadmap
- **Neural Code Method Reranking:** Evaluate local Apache-2.0 code rerankers over AST candidate method bodies to close the `SWE-bench` `R@10` gap (`44.51% -> 60%+`).
- **True-Tail Hybrid & `<think>` Strip Hardening:** `ERB-500` `True-Tail Hybrid` reached `79.40%` raw / `77.59%` adj (`+2.41 pp` vs `Dense-27B Token-Routed`, `0/500` parse errors); re-parse the `7` `light_md_think` rows with `<think>` tag leaks using the patched `parse_synthesis_response`.
- **External Benchmark & CI Expansion:** Expand AST localization across Rust/Go/monorepos and add container-backed `S3` + `Zoekt` CI tests.
- **Supply Chain & Longitudinal Baselines:** Maintain CycloneDX AI-BOM (`scripts/generate_aibom.py`), Trivy/kubeconform gates, SLSA provenance (`release-supply-chain.yml`), and 10-dimension release deltas (`scripts/enterprise_baseline.py` -> `reports/baselines/`).
