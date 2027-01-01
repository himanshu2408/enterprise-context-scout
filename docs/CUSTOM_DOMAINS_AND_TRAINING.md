# Custom Domains, Ingestion & QLoRA Cartridge Training Guide

**Enterprise Context Scout** is built around declarative `DomainPack` manifests. Engineers can onboard a new codebase (e.g., platform infrastructure, microservices) or knowledge corpus (e.g., legal/compliance policies, biotech protocols, internal runbooks) **with zero edits to core Python (`src/`) or React (`web-ui/`) code**.

For custom language parsers (`LanguagePlugin`) or upstream SaaS connectors (`SourceConnectorPlugin`), see [PLUGIN_CONNECTOR_AUTHORING_GUIDE.md](./PLUGIN_CONNECTOR_AUTHORING_GUIDE.md).

---

## 0. Fast Path: Whole-Document Ingestion (`whole_documents`)

To ingest a local folder of Markdown, PDF, HTML, DOCX, PPTX, or text files directly into PostgreSQL 17 `FORCE RLS` whole-document hybrid retrieval (`whole_documents` + linked dense `doc_chunks`) with **zero Hugging Face token**:

```bash
# Ingest into PG17 under NOBYPASSRLS scout_app_user (add --build-bm25s if lexical-bm25 extra is installed)
uv run context-scout index docs ./examples/sample_corpora/data_engineering --domain my_docs

# Start API (:8080) and React Workbench (:5173)
uv run uvicorn context_scout.api.main:app --env-file .env --host 127.0.0.1 --port 8080
```

- **Auto-routing:** `/api/v1/scout/query`, `/api/v1/scout/stream`, and `/mcp/docs/mcp` (`search_hybrid_rrf` with `strategy="auto"|"chunk"|"whole_doc"`) automatically detect `whole_documents`-populated domains under the caller's `FORCE RLS` scopes.
- **Offline synthesis transparency:** When no local LLM (`CONTEXT_SCOUT_USE_LIVE_MLX=1` or vLLM/SGLang endpoint) is online, `/api/v1/scout/query` fails closed (`is_abstention=true`, `paid_tokens_spent=0`, `failure_check="MODEL_UNAVAILABLE"`) and lists the retrieved `doc_id`s rather than fabricating an answer. `/mcp/docs/mcp` works end-to-end without any synthesis LLM.
- **Lexical safety:** `PGWholeDocLexicalChannel` always runs fused alongside optional `BM25sWholeDocChannel(require_acl_filter=True)` so restricted-scope callers never suffer post-filter starvation on large corpora.

---

## 1. Declarative `domains/<domain_id>/domain.yaml` Schema

Create a directory `domains/<your_domain>/` containing `domain.yaml`. On startup or request, `DomainRegistry` (`src/context_scout/agents/domain_registry.py`) validates it against `DomainPackManifest` (`src/context_scout/schemas/contracts.py`), and `GET /api/v1/workspace-config` + `federated_all` automatically expose it to the API and React workbench.

### Annotated Example (`domains/platform_infra_scout/domain.yaml`)

```yaml
domain_id: platform_infra_scout
display_name: "Platform Infrastructure & Terraform Scout"
description: "Kubernetes manifests, Terraform modules, Helm charts, and SRE runbooks."

# Model governance enforced by ModelGovernancePolicy (config/model_registry.yaml: $0 Gemma 4 defaults + BYO open-weights)
base_model_id: "google/gemma-4-26B-A4B-it"
contextualizer_model_id: "google/gemma-4-E4B-it"
embedding_model_id: "Qwen/Qwen3-Embedding-0.6B" # ungated Apache-2.0, 768d MRL (or google/embeddinggemma-2 with HF_TOKEN)
embedding_dimensions: 768

# Set lora_enabled: true for structured CodeSlicePointer JSON domains;
# set lora_enabled: false for prose/document synthesis domains (uses base Gemma-4).
lora_enabled: true
lora_adapter_id: "gemma4_26b_platform_infra"
lora_adapter_path: "domains/platform_infra_scout/adapters/gemma4_26b_platform_infra"

# Modalities indexed in this domain: any subset of ["code", "document", "issues"]
modalities:
  - "code"
  - "document"

# PostgreSQL 17 FORCE RLS scopes granted to this domain by default
default_scopes:
  - "public_eng"
  - "domain:platform_infra_scout"

# Explicit read-only MCP tool allow-list (enforced by DomainAuthorizationGate)
mcp_read_tools_allowed:
  - "code_repo_mcp:assemble_verified_context_pack"
  - "code_repo_mcp:search_code_trigram"
  - "code_repo_mcp:lookup_ast_symbol"
  - "code_repo_mcp:expand_ast_1hop_closure"
  - "code_repo_mcp:slice_file_lines"
  - "doc_corpus_mcp:search_hybrid_rrf"
  - "doc_corpus_mcp:verify_citation_quote"
  - "doc_corpus_mcp:get_document_section"

# Truth hierarchy & freshness rules
authority_rules:
  primary_truth_source: "code"          # "code" | "document"
  require_out_of_sample_check: false    # true only for quant backtest domains
  require_transaction_cost_check: false # true only for quant backtest domains
  freshness_half_life_days: 180

# Output schema contract: "ImplementationContextPack" | "DomainKnowledgeBrief" | custom JSON schema contract
output_contract: "ImplementationContextPack"

# Optional source directory for CLI index repo --sync / ops benchmark
source_dir: "data/platform_infra"

# Surfaced dynamically in GET /api/v1/workspace-config as quick-pick prompts
sample_queries:
  - "How are EKS node group IAM roles and VPC subnets wired in Terraform?"
  - "Which runbook steps govern PostgreSQL failover recovery?"
```

### How Auto-Discovery Works
1. **`GET /api/v1/workspace-config`** loads all valid `domains/*/domain.yaml` manifests via `DomainRegistry.load_all()`, queries live PostgreSQL 17 `FORCE RLS` counts for the caller's `PrincipalContext`, and populates the UI domain selector and sample queries dynamically.
2. **`federated_all` Routing:** When a query targets `federated_all`, `ScoutWorkflow` probes every domain in `DomainRegistry` that the caller's `allowed_scopes` authorize, ranks domains by calibrated relevance score (`>= CALIBRATED_RELEVANCE_FLOOR`), and routes to the best matching domain(s)—never hardcoding domain IDs.

---

## 2. CLI & Ingestion Workflows (`uv run context-scout`)

The CLI (`src/context_scout/cli.py`) manages hardware inspection, domain scaffolding, Git Merkle / multi-format ingestion, distillation, QLoRA training, querying, and benchmarking.

```bash
# 0. Inspect host RAM/VRAM, quantization backend, and safe KV-cache budget
uv run context-scout hardware

# 1. Scaffold a new DomainPack (--domain-type code | knowledge | document | research)
uv run context-scout index repo \
  --domain-id platform_infra_scout \
  --domain-type code \
  --display-name "Platform Infrastructure Scout" \
  --source-dir /path/to/your/repos-or-docs
```

### 2.1 Codebase Ingestion (Git Merkle + Polyglot AST / Structural Extractors)
`uv run context-scout sync --domain-id <domain_id>` invokes `GitMerkleIndexer` (`src/context_scout/ingestion/git_merkle_indexer.py`):
- Diffs `git ls-tree -r HEAD` blob SHAs against `code_files.git_blob_sha` and skips unchanged files.
- Overlays uncommitted edits (`M`), untracked files (`??`), and deletions (`D`) via `git --no-optional-locks status --porcelain -unormal` in `<50 ms`.
- Parses changed files with `ASTExtractor` (full `tree-sitter` grammars for Python, TypeScript/TSX, JS/JSX, C#, and Terraform HCL; lightweight regex/block extractors for Go, Rust, Java, SQL, YAML, and Markdown) and links cross-service contracts via `CrossBoundaryContractLinker`.

### 2.2 Multi-Format Document Ingestion & Corpus Hygiene
`context-scout sync` and `src/context_scout/ingestion/doc_parser.py` ingest `.pdf`, `.md`, `.mdx`, `.adoc`, `.sgml`, `.tex`, `.rst`, `.json`, `.csv`, and `.html` files into PostgreSQL 17 `doc_chunks`:
- Preserves LaTeX math environments and Markdown/HTML tables intact (`LatexDocParser`, `MarkdownTableChunker`).
- Prepends situated breadcrumb/metadata headers (`DeterministicContextualizer` by default; optional `google/gemma-4-E4B-it` HTTP contextualizer) and embeds with 768-d `Qwen/Qwen3-Embedding-0.6B` (`SCOUT_EMBEDDING_DIMENSIONS=768`, zero HF token; or optional `google/embeddinggemma-2`; keep `SCOUT_EMBEDDING_DEVICE=cpu` alongside MLX).
- **Corpus Hygiene & Enrichment (`scripts/clean_and_enrich_corpus.py`):** Scrubs raw `.tex` proof noise, SGML/DocBook markup, and license/stub boilerplate from `doc_chunks`, and can ingest clean open-source foundational reference pages before re-indexing:
  ```bash
  uv run python scripts/clean_and_enrich_corpus.py --clean --enrich --verify
  ```

---

## 3. Teacher-Student Distillation & `rsLoRA` Cartridge Training

### 3.1 Core Invariants (No Memorization, No Regex Self-Distillation, `OWASP ASI06`)
1. **Never Train Weights on Dynamic Facts:** `rsLoRA` adapters (`use_rslora=True`, `use_dora=False`, `r in {8, 16, 32}`, `assistant_only_loss=True`) learn **task behavior**—compact `CodeSlicePointer` JSON formatting, AST skeleton localization, and bounce-back recovery—never raw repository contents or static document facts (which live in PostgreSQL 17 under `FORCE RLS`).
2. **Never Distill from Regex/Template Scrapers:** `TeacherDistiller` (`src/context_scout/tuning/teacher_distiller.py`) generates candidate trajectories using a real reasoning teacher (`gemini-4-hydrogen`, `gemini-3.8-flash`, or `google/gemma-4-31B-it`) grounded in **full `verbatim_content` chunks** across `sufficient`, `partial`, and `insufficient` regimes, querying PostgreSQL strictly through `ingestion_pool` (`NOBYPASSRLS`) capped at `training_scope_ceiling`.
3. **Deterministic Rejection Sampling & Replay:** Every candidate trajectory must pass `PreFlightValidator` before entering `train.jsonl` / `valid.jsonl`, with 15–20% multi-turn bounce-back recovery examples and a `15%` general replay buffer.
4. **3-Way SHA-256 Disjoint Splits & `0/10` Canary Gate:** `train.jsonl`, `valid.jsonl`, and `eval.jsonl` are stratified by module prefix (code) or `doc_id` (documents) with SHA-256 disjointness enforced by `.agents/skills/byo-lora-dryrun/scripts/check_splits_and_ceiling.py`, and `CanaryMemorizationGate` blocks promotion if even `1/10` injected canaries leak post-training.
5. **When to Enable `rsLoRA` (`lora_enabled`):** Enable LoRA (`lora_enabled: true`) on **code pointer / structured JSON domains**—in our `v1.1.1` empirical Metal GPU M7 benchmark (`reports/m7_qlora_benchmark_report.md`, `N=12` on `mlx-community/gemma-4-26b-a4b-it-4bit`), zero-shot Pydantic schema adherence rose from **`0.0%` to `100.0%`** while cutting prompt tokens by **`-91.97%`** (`2,018.0 -> 162.0`, `-1,856.0` tokens saved, `67.67 tok/s`, `9.51 MiB` adapter, `0.018 ms` swap). Conversely, keep **open-ended prose synthesis domains on `lora_enabled: false` (`adapters/none` / `base_open_weights`)** unless verified non-regressive on out-of-domain multi-hop holdouts: our `PR #90` 54-row (`34`-RFC) `rsLoRA` (`r=16, alpha=32, scale=8.0`) + precomputed-reference DPO experiment (`mlx_dpo_and_rslora.py`, `0` SHA-256 overlap, `0/10` canary leaks) lifted `512k test` (`v1`) `0.4754 -> 0.5365` yet regressed unseen `MultiHopRAG` (`N=160`) `-10.00 pp` vs Stage-0 (`80.63% -> 70.63%`) with a `22.6%` fallback rate, so those weights remain quarantined (`lora=none`). Running `lora=none` post-`PR #131` with `Qwen3.8-27B-4bit` (`$0` offline) achieves **`67.24%`** (`compact = 66.02%`, `R@10 = 72.42%`, `R@20 = 75.77%`, `0/25` ACL leaks) on blind `512k Test-350` (`N=350`), **`80.50%` Layer A `R@10`** (`75.59%` `PR-4` / `74.68%` `PR-C` Stage-0) on `512k Dev-150` (`N=150`), **`82.50%`** (`R@10 = 92.50%`, `R@20 = 95.83%`) on disjoint `MH-dev-40` (`N=40`), and **`73.75%`** (`Gemma-4-26B` / `Qwen3.8-27B` judge, `R@20 = 97.92%`, `0` leaks) on blind `MH-160` (`N=160`).

### 3.2 Distill, Train, Audit & Migrate

```bash
# 2. Distill leakage-free JSONL datasets with PreFlightValidator rejection sampling
uv run context-scout distill \
  --domain-id platform_infra_scout \
  --source-dir /path/to/your/repos \
  --num-samples 200

# 3a. Train locally on Apple Silicon (48 GB unified memory) via mlx-lm (freezes all 128 MoE router.proj gates)
uv run context-scout train \
  --domain-id platform_infra_scout \
  --steps 400 \
  --mlx-native

# 3b. Train on Linux NVIDIA CUDA 12.8 via PEFTRsLoRATrainer (requires cu128 + gpu-train extras)
uv sync --extra api --extra worker --extra cu128 --extra gpu-train
uv run context-scout train \
  --domain-id platform_infra_scout \
  --steps 400

# 3c. Or build / dispatch a GCP Vertex AI Hugging Face PEFT job (NVIDIA L4 / A100)
uv run python -m context_scout.tuning.train_vertex_peft --dry-run

# 4. Audit 3-way SHA-256 split disjointness, rsLoRA policy & ASI06 training_scope_ceiling
uv run python .agents/skills/byo-lora-dryrun/scripts/check_splits_and_ceiling.py

# 5. Query locally ($0) via mlx-lm or governed BYO vLLM endpoint (zero host code execution)
uv run context-scout query \
  --domain-id platform_infra_scout \
  --prompt "Localize the Terraform VPC peering module and check CIDR validation"

# 6. Run the multi-tier domain readiness benchmark
uv run context-scout ops benchmark \
  --domain-id platform_infra_scout \
  --max-queries 60 \
  --output-json reports/platform_infra_benchmark.json \
  --output-md reports/platform_infra_benchmark.md

# 7. Replay distillation/rsLoRA DAG when upgrading to a new governed base model
uv run context-scout lora migrate \
  --target-base-model-id Qwen/Qwen3-Coder-30B-A3B-Instruct \
  --domain-id platform_infra_scout \
  --steps 16 --dpo-steps 4 --min-eval-f1 0.85 --activate
```

- **Local MLX Training (`src/context_scout/tuning/train_mlx_lora.py`):** Applies rank-16 LoRA exclusively to shared attention (`q/k/v/o_proj`) and shared MLP (`gate/up/down_proj`) layers while freezing all 128 MoE `router.proj` gates, acquiring `/tmp/context_scout_gpu.lock` to avoid Metal collisions, and saving `adapters.safetensors` (`~9.51 MiB`).
- **Cloud Vertex AI PEFT (`src/context_scout/tuning/train_vertex_peft.py`):** Generates `CustomJob` specs (`LoraConfig(r=16, lora_alpha=32, use_rslora=True)`, `g2-standard-12` + `NVIDIA_L4` in `europe-west3` by default) with GCS adapter export.
