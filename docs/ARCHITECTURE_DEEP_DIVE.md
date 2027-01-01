# System Architecture Deep Dive: Evidence-Driven Routing, Dual Retrieval Engines & Inference Topology

This document details the internal architecture of **Enterprise Context Scout**: evidence-driven post-retrieval routing (`src/context_scout/api/routes/evidence_router.py`), unified whole-document (`src/context_scout/whole_doc/`) + 14-grammar Tree-sitter/SCIP discovery and verification, local Apple Silicon / GPU inference memory management, and the FastAPI SSE + Light/Dark React workbench.

---

## 1. End-to-End 4-Stage Pipeline, Evidence-Driven Router & Optional Stage 5 Handoff

```mermaid
flowchart TD
    Req["User Query + Signed Bearer Session (API / CLI / MCP)"] --> S1["Stage 1: Auth, Guardrail & Query Plan"]
    S1 -->|"RBAC empty or injection"| Block["Abstain / Block ($0 paid tokens)"]
    S1 -->|"Authorized QueryPlan"| S2["Stage 2: Dual-Engine Retrieval (AST/Code + whole_documents/doc_chunks)"]
    S2 -->|"source_filter != wiki"| CodePath["Code Engine: Zoekt / pg_trgm + 14 Tree-Sitter Grammars + SCIP + 1-Hop Ranker"]
    S2 -->|"source_filter != code"| DocPath["Doc Engine: whole_documents + 768d MRL + Adaptive bm25s / True-IDF PG17 BM25"]
    CodePath --> Router{"evidence_router.py: Calibrated Evidence >= 0.34?"}
    DocPath --> Router
    Router -->|"Code + Whole-Doc / Single-Pass Federated"| S3["Stage 3: Unified Local Synthesis & Facet Grounding"]
    Router -->|"Code-Only or Doc-Only"| S3
    Router -->|"Neither passes floor"| Abstain["InsufficientContextDiagnostic ($0 paid tokens)"]
    S3 -->|"Full-chunk / whole-doc evidence"| S4{"Stage 4: Pre-Flight Sufficiency & Claim Gate"}
    S4 -->|"Fail (retry 0 -> 1)"| Bounce["$0 Local Bounce-Back to Stage 3"]
    Bounce --> S3
    S4 -->|"Fail after retries / below floor"| Abstain
    S4 -->|"Pass"| Ready["SSE context_pack_ready (ImplementationContextPack)"]
    Ready -->|"Optional Implementation Handoff (Zero Host RCE)"| S5["Stage 5: IDE / MCP Export or Opt-In Vertex AI Handoff (HITL Confirmation)"]
```

### 1.1 Stage-by-Stage Execution & `StageExecutionTrace` Telemetry

Every query emits structured `StageExecutionTrace` and `StageConfidence` objects (`src/context_scout/schemas/contracts.py`) across both SSE streams and final packs:

1. **Stage 1 — Auth, Guardrail & Query Plan (`Auth, Guardrail & Query Plan`):**
   - **Principal Binding:** Extracts `PrincipalContext` out-of-band (`user_id`, `role`, `allowed_scopes`, `max_session_paid_tokens`) and binds it to PostgreSQL 17 via `RLSConnectionManager` (`SET LOCAL app.principal_scopes`).
   - **Input Guardrail:** Screens the raw query through `PromptInjectionSanitizer` and `SecretRedactor` via `ShieldGemmaGuardrail.evaluate_deterministic_fallback()` (`src/context_scout/security/guardrails.py`). Note: local runtime executes deterministic regex/Unicode/secret rules (`used_fallback=True`) rather than live neural `ShieldGemma 2` weights; novel paraphrased injections rely on SQL `FORCE RLS` and `<untrusted_retrieved_data>` framing.
   - **Structured Query Planning:** Decomposes multi-part queries (`"top N"`, multi-entity comparisons, acronyms) into `query_type`, `core_subject`, `required_facets`, and candidate `target_domains`. Fails closed at `$0` if `allowed_scopes` is empty or an injection payload is detected.
2. **Stage 2 — Evidence-Driven Dual-Engine Retrieval & Post-Retrieval Routing (`src/context_scout/api/routes/evidence_router.py`, `src/context_scout/whole_doc/`):**
   - Eliminates pre-retrieval `domain_id` / `primary_truth_source` / `llm_backend is None` forks: unless restricted by `source_filter`, retrieves from BOTH AST/code (`code_files`/`ast_symbols`) AND `whole_documents`/`doc_chunks` hybrid retrieval across the target domain (or pooled across all authorized domains in a single pass when `domain_id="federated_all"`, eliminating serial per-domain LLM synthesis loops).
   - Evaluates calibrated evidence scores against `CALIBRATED_RELEVANCE_FLOOR` (`0.34`): when both engines pass, synthesizes verified `VerbatimCodeSlice` blocks, `ConflictDetector` warnings, and `doc://` citations in ONE synthesis/verification pass; routes to code-only or whole-doc-only when only one passes; abstains fail-closed at `$0` (`InsufficientContextDiagnostic(paid_tokens_spent=0)`) when neither passes.
   - Records per-domain `DomainProbeTrace` and per-hit `RetrievalHitTrace` telemetry (`cosine_similarity`, `bm25_score`, `trigram_score`, `calibrated_score`, `accepted`, `rejection_reason`), drops boilerplate/license stubs, and expands code hits with 1-hop and 2-hop `ASTDependencyExpander` edges (`ast_one_hop_count`, `ast_two_hop_count`) and cross-service `CrossBoundaryContractLinker` edges.
3. **Stage 3 — Local Gemma-4 Synthesis & Facet Grounding (`Local Gemma-4 Synthesis & Facet Grounding`):**
   - Feeds **full retrieved chunks** (`verbatim_content`, not 1-sentence snippets) and byte-exact `VerbatimCodeSlice` blocks to local `google/gemma-4-26B-A4B-it` (`AdapterPool` hot-swaps a QLoRA adapter when `lora_enabled: true`, or runs base Gemma-4 when `lora_enabled: false`).
   - Scores cohesive per-facet grounding (`evaluate_facet_grounding`) and emits `sufficiency_verdict` (`"sufficient" | "partial" | "insufficient"`), `grounded_facets`, `total_facets`, and `missing_or_unverified_aspects`.
4. **Stage 4 — Pre-Flight Sufficiency Gate (`Pre-Flight Sufficiency Gate`):**
   - `PreFlightValidator` (`src/context_scout/agents/preflight_gate.py`) executes deterministic checks recorded in `StageExecutionTrace.checks` (`PreFlightCheckLedgerItem`):
     - **Check 1 (Internal Symbol Resolution):** All referenced internal symbols in `code_slices` must resolve in the AST symbol graph.
     - **Check 2 (Target Identifier Grounding):** Target modification symbols must exist in the indexed repository AST.
     - **Check 3 (Retrieval Quality Floor):** Requires `normalized_rrf_score >= 0.65` (`PreFlightValidator.DEFAULT_MIN_RRF_SCORE` / `ScoutSettings.min_retrieval_confidence`) and calibrated retrieval score `>= CALIBRATED_RELEVANCE_FLOOR` (`0.34`), with zero hardcoded API request defaults.
     - **Check 4 (Exact Verbatim Quote Faithfulness):** Every `DocCitationSpan.verbatim_quote` must pass exact Unicode NFKC + whitespace-normalized substring matching in `src/context_scout/agents/claim_verifier.py` (case-sensitive, zero fuzzy tolerance; homoglyph spoofing rejected).
     - **Freshness & Scepticism Checks:** Rejects superseded Confluence pages, terminal Jira resolutions (`Won't Fix`, `Duplicate`), and pluggable domain-plugin validation checks (for example, isolated extensions under `examples/`).
   - **Bounce-Back & Abstention:** On failure, bounces structured remediation feedback back to Stage 3 (`max_bounce_backs = 1` local retry turn at `$0`). If still insufficient or ungrounded, emits `InsufficientContextDiagnostic(paid_tokens_spent=0)` and `final_decision="abstain_zero_paid"`.
5. **Optional Stage 5 — Single-Shot Export & Opt-In Cloud Handoff (`src/context_scout/agents/gemini_executor.py`):**
   - Triggered only on explicit user action (`POST /api/v1/handoff/preview` -> `POST /api/v1/handoff/apply`, requiring atomic single-consume tenant+user confirmation token and `confirmed=True`).
   - Enforces `OWASP ASI05` zero host code execution: `custom_patch` is blocked (`HTTP 400`), and host-side `pytest` invocation or arbitrary host repository patching is strictly prohibited. Optional cloud handoff requires explicit `allow_external_cloud_egress=true` and keyless Vertex AI ADC (`vertexai=True`).

### 1.2 Confidence Calibration (`StageConfidence`)

Each stage computes a `StageConfidence` (`confidence_score` in `[0.0, 1.0]`, `confidence_band`: `"high"` for `>= 0.80`, `"medium"` for `>= 0.55`, `"low"` for `< 0.55`, plus a `signals` breakdown dict):
- **Stage 1:** Reflects guardrail pass, scope count, and facet clarity.
- **Stage 2:** Reflects top calibrated retrieval score, margin over `CALIBRATED_RELEVANCE_FLOOR`, and AST closure completeness.
- **Stage 3:** Reflects `grounded_facets / total_facets` and `sufficiency_verdict`.
- **Stage 4:** Reflects deterministic Pre-Flight ledger pass rate; any failed gate or abstention forces Stage 4 confidence low/blocked so downstream UI never displays false `HIGH` confidence on ungrounded output.

---

## 2. Code Engine (`code_architecture_scout`, `polyglot_code_scout`)

```mermaid
flowchart LR
    Git["Git Repo + Working Tree"] --> Merkle["GitMerkleIndexer (<50ms Blob-SHA Diff)"]
    Merkle -->|"Changed files only"| AST["ASTExtractor (14/14 Real Tree-Sitter Grammars + SCIP)"]
    AST --> Linker["CrossBoundaryContractLinker (Routes, DTOs, SQL, CI/TF)"]
    AST --> PG["PostgreSQL 17 (code_files, ast_symbols, ast_edges)"]
    Linker --> PG
    Query["Query Identifiers"] --> Decomp["CamelCase / snake_case Decomposition + Stemming"]
    Decomp --> PG
    PG --> Expand["ASTDependencyExpander (1-Hop & 2-Hop <= 8 Callers, <= 10K Tok)"]
    Expand --> Slicer["DeterministicSlicer (Byte-Exact, >450L Skeletonize)"]
```

- **Git Blob-SHA Merkle Sync (`src/context_scout/ingestion/git_merkle_indexer.py`):** Compares `git ls-tree -r HEAD` blob SHAs against `code_files.git_blob_sha` and overlays uncommitted working-tree edits (`M`), untracked files (`??`), and deletions (`D`) via `git --no-optional-locks status --porcelain -unormal` in `<50 ms` (`~22 ms` warm in-memory, `~37.4 ms` live PG17). Supports `isolate_by_commit=True` using `git cat-file -p <commit>:<path>` for historical PR benchmarking without checkout collisions.
- **Polyglot AST & SCIP Extraction (`src/context_scout/ast_engine/extractor.py` & `src/context_scout/plugins/languages/`):** Extracts `function`, `class`, `method`, `interface`, and `type_alias` nodes plus directed edges (`CALLS`, `IMPORTS`, `USES_TYPE`, `INHERITS`, `TESTED_BY`). All **14/14 language plugins** (`Python`, `TypeScript/JS`, `React/Redux`, `Storybook`, `C#`, `Java/Spring`, `Kotlin`, `Go`, `Rust`, `SQL/dbt`, `Terraform/HCL`, `OpenAPI/AsyncAPI/GraphQL`, `Protobuf/gRPC`, `Templates/i18n`) run real `tree-sitter` grammars using per-thread `ThreadLocalParserState` (`threading.local()` `Parser` instances, `_active_tree`, and `last_parse_diagnostics` over shared immutable `Language` singletons) with unpruned fail-closed `inspect_tree_errors` syntax-error abstention, paired with `SCIPIndexPlugin` (`scip_ingestor.py`, `15` built-in plugins total).
- **Symbol & 1-Hop Ranker (`src/context_scout/ast_engine/symbol_ranker.py`):** Computes enclosing-file-anchored exact definition IDF, asymptotic BM25 line-hit saturation, `resolve_dotted_module_paths`, and hub-bounded 1-hop propagation across both `graph1_phase_a_retrieval.py` and `code_repo_mcp.py`.
- **Identifier Word Decomposition & Stemming:** Splits `camelCase` and `snake_case` identifiers into sub-tokens alongside morphological stem expansion so conceptual queries match compound symbol names without dense-vector smearing.
- **1-Hop & 2-Hop `ASTDependencyExpander` (`src/context_scout/ast_engine/dependency_expander.py`):** Configured via `ContextCompletenessConfig` (`src/context_scout/ast_engine/models.py`):
  - `MAX_DIRECT_CALLERS_PER_SYMBOL = 8` diverse callers across distinct files.
  - `MAX_EXPANSION_TOKEN_BUDGET = 10_000` expansion budget and `max_pack_token_budget = 18_000` adaptive pack ceiling.
  - Selective 2-hop `USES_TYPE` / `INHERITS` closure (e.g., tracing an order service method -> SQLAlchemy/DTO model -> foreign-key table schema) via indexed PG17 CTEs (`<1 ms` over `291,090` edges).
- **`CrossBoundaryContractLinker` (`src/context_scout/ast_engine/contract_linker.py`):** Connects backend API routes, frontend TypeScript SDK callers, shared DTO schemas, SQL tables, and Terraform/CI targets across polyglot repositories.
- **Byte-Exact `DeterministicSlicer` (`src/context_scout/ast_engine/deterministic_slicer.py`):** The local model emits `CodeSlicePointer` coordinates only; Python slices UTF-8 bytes verbatim with `git_commit_sha` and `git_blob_sha` provenance, coalesces ascending-line ranges, attaches top-of-file import headers (`L1..last_import_line`), and skeletonizes only classes exceeding `DEFAULT_SKELETONIZE_CLASS_LINE_THRESHOLD = 450` lines (never skeletonizing query-matched methods).

---

## 3. Document Engine (`data_engineering_scout`, `enterprise_docs_scout`)

- **Lossless Multi-Format Parsing (`src/context_scout/ingestion/doc_parser.py`):**
  - `LatexDocParser`: Resolves `\input`/`\include`/`\subfile` includes and keeps display/inline math (`equation`, `align`, `gather`, `multline`, `$$...$$`) and `table`/`tabular` floats intact as atomic chunks while tracking `\section`/`\subsection` breadcrumbs.
  - `PdfDocParser`: `pypdf` extraction with NUL-byte sanitization and section heading detection.
  - `MarkdownTableChunker` & Markup Strippers: Preserves GitHub-flavored Markdown tables with fenced code-block guards, plus clean parsing for `.md`, `.mdx`, `.adoc`, `.sgml`, `.rst`, `.html`, `.json`, and `.csv`.
- **Contextual Headers (`src/context_scout/ingestion/contextualizer.py`):** Supports an optional HTTP `google/gemma-4-E4B-it` 50-token header client, while the indexed local PostgreSQL 17 corpora (`data_engineering_scout`, `enterprise_docs_scout`) use `DeterministicContextualizer` section/metadata breadcrumbs before 768-d embedding.
- **3-Way Hybrid RRF (`src/context_scout/db/repositories.py`, `bm25.py`):** Fuses 768-dim `SCOUT_EMBEDDING_MODEL_ID` vectors (`Qwen/Qwen3-Embedding-0.6B` zero-key default with `SCOUT_EMBEDDING_DIMENSIONS=768`, or optional `google/embeddinggemma-2`) cosine similarity (`embedding <=> %s::vector`), PostgreSQL `tsvector` BM25 (`websearch_to_tsquery` + `ts_rank_cd`), and `pg_trgm` (`word_similarity`) weighted by `authority_weight`, `market_scope`, and `doc_title`, normalized to `[0.0, 1.0]` (`k = 60`).
- **Calibrated Relevance Filtering:** `CALIBRATED_RELEVANCE_FLOOR = 0.34` filters weak cosine/BM25 noise before Stage 3 synthesis; license headers and boilerplate chunks (`is_license_or_stub_text`) are rejected deterministically.
- **Confluence Version Supersession & `ConflictDetector` (`src/context_scout/agents/conflict_detector.py`):** Enforces monotonic `version_number` supersession (older versions marked `is_stale=True` with `superseded_by` links) and flags contradictions between current code/AST implementations and stale RFCs or deprecated wiki pages.
- **Domain-Specific Validators (Isolated Extensions):** Custom domain validation gates (for example, the finance/quant friction gate isolated under `examples/quant_dogfood/ingestion/scepticism_gate.py`) plug in through `DomainPlugin` without coupling into core `src/`.

---

## 4. Local Inference & Memory Architecture

- **Primary Local Model:** `mlx-community/gemma-4-26b-a4b-it-4bit` (`google/gemma-4-26B-A4B-it`), a sparse Mixture-of-Experts model with **25.2B total / 3.8B active parameters** per token (`~17.1 GB` 4-bit footprint, streaming `~2.2 GB` active weights per token).
- **Single-Slot GPU Cache & POSIX Lock (`src/context_scout/agents/mlx_process_cache.py`):**
  - `MAX_LOADED_MLX_MODELS = 1` enforces a process-shared single-slot `OrderedDict` cache (`ProcessMLXModelCache`) with `mlx.core.clear_cache()` on eviction, preventing 15 GB+ Metal weight duplication across concurrent requests.
  - `detect_hardware_profile()` (`src/context_scout/config.py`) clamps `--max-kv-size` dynamically (`8,192` for `<24 GB`, `16,384` for `24–35 GB`, `32,768` for `>= 36 GB` such as Apple Silicon with 48 GB unified memory).
  - `/tmp/context_scout_gpu.lock` serializes GPU access between inference and QLoRA training.
- **Metal Race Prevention (`src/context_scout/retrieval/embedder.py`):** `SCOUT_EMBEDDING_DEVICE=cpu` pins the PyTorch 768-d embedder (`Qwen/Qwen3-Embedding-0.6B` default or optional `google/embeddinggemma-2`) to CPU when running alongside MLX Metal inference so concurrent Metal command buffers never contend.
- **`AdapterPool` & `lora_enabled` Policy (`src/context_scout/agents/domain_registry.py`):**
  - Pins rank-16 QLoRA adapters (`~9.97 MB`, 54 tensors, MoE `router.proj` gates frozen) in memory for `0.018 ms` pointer switching.
  - **Code pointer domains** (`code_architecture_scout`, `polyglot_code_scout`) set `lora_enabled: true` (with `use_rslora=True`, `training_scope_ceiling` subset routing under `OWASP ASI06`) to enforce compact `CodeSlicePointer` JSON emission.
  - **Prose / documentation domains** (`data_engineering_scout`, `enterprise_docs_scout`) run base `Gemma-4-26B-A4B-it` or approved BYO open-weights models over full retrieved `verbatim_content` chunks.

---

## 5. FastAPI SSE Backend & Light/Dark React Workbench (`web-ui/`)

- **`GET /api/v1/workspace-config` (`src/context_scout/api/routes/workspace.py`):** Dynamically returns all registered `DomainPack`s, live PostgreSQL 17 RLS document/symbol counts per domain, `federated_all` auto-route metadata, role presets (`DEFAULT_ROLE_SCOPES`), and the 4 `PipelineStageSpec` definitions.
- **`POST /api/v1/auth/session` & `GET /api/v1/auth/me` (`src/context_scout/api/routes/auth.py`):** Mints short-lived (`3600s`) HMAC-SHA256 Bearer tokens bound to `PrincipalContext` in non-production environments (returns `HTTP 403` when `is_production_environment()` is true).
- **`POST /api/v1/scout/stream` (`src/context_scout/api/routes/scout.py`):** Streams typed Server-Sent Events:
  - `stage_update`: Emits per-stage `StageConfidence` and expandable `StageExecutionTrace` telemetry (query plan, domain probe scores, AST hop counts, chunks fed, Pre-Flight ledger).
  - `bounce_back`: Emits `$0` local retry diagnostics when Stage 4 returns feedback to Stage 3.
  - `context_pack_ready`: Delivers the final `ImplementationContextPack` (answer synthesis, byte-exact `code_slices`, `research_citations`, `query_facets`, `missing_or_unverified_aspects`, or `$0` abstention diagnostic).
  - `error`: Emits structured guardrail, auth, or runtime errors.
- **`GET /api/v1/health` (`src/context_scout/api/routes/health.py`):** Probes live PostgreSQL 17 connectivity, `AdapterPool` integrity, `lora_enabled` slot count, host CPU/memory hardware profile, and active runtime mode.
- **Light/Dark React Workbench (`web-ui/`):** Strict TypeScript (`"strict": true`, zero `any`) Light/Dark-mode UI driven entirely by `/api/v1/workspace-config` and `/api/v1/scout/stream`—no mock stream fallbacks in production components.

---

## 6. Whole-Document Hybrid Retrieval (`src/context_scout/whole_doc/`)

- **Schema (`0038_whole_documents_force_rls`–`0039_whole_documents_conc_idx`):** Generic `whole_documents` table (`30/30` PG17 `FORCE RLS` tables under `NOBYPASSRLS`, `tenant_id UUID NOT NULL`, `allowed_scopes TEXT[]`, `body_fts` trigger, concurrent GIN/BTREE indexes) storing deterministically merged whole documents (`\n\n---\n\n` with `[COLLIDING UPSTREAM RECORD X OF Y]` banners on duplicate upstream `doc_id`s).
- **Multi-Channel Pool & Planner Guard (`channels.py`, `pool.py`):** Fuses `DenseChunkChannel` (PG17 `halfvec` 768d MRL default using `COALESCE(x, x)` so PG17 selects the non-destructive `m=24, ef_construction=128` HNSW index, plus optional 1024d `m=24`) with `PGWholeDocLexicalChannel` (rare-term weighted `OR`, ordered before `LIMIT`) or the optional `[lexical-bm25]` `BM25sLexicalChannel` (`<domains_dir>/<domain_id>/whole_doc_bm25s`, cached by `(index_dir, mtime_ns)`) gated fail-closed by SQL `FORCE RLS` `allowed_doc_ids`. Equal-weight RRF (`k=60`) and optional soft source-router boosting (`A5`, never hard-filters) build a 250-doc pool (`A0 R@100=83.20%`, `R@250=86.00%` on the 250-query parity set, `0.00 pp` delta vs exact numpy reference).
- **4-Model Equal-Weight `LOGIT` Cascade (`rerank.py`):** Replaces saturated raw-probability averaging with parameter-free `logit(p) = log(clip(p, 1e-6, 1-1e-6)/(1-clip(p, 1e-6, 1-1e-6)))` across `Qwen3-Reranker-0.6B` + `BGE-M3` -> `Qwen3-Reranker-4B` -> `Qwen3-Reranker-8B` backed by a thread-safe bounded `OrderedDict` LRU (`16,384` cap), default `preserve_tail_after_k=25`, and optional `rrf_prior_weight`, eliminating alphabetical tail-sort bias.
- **Quote-Grounded Verifier & Token-Routed Hydration (`verify.py`, `hydrate.py`, `packing.py`):** Pointwise verification (`MLXLLMBackend` via `get_process_mlx_cache()` + `GPUMutualExclusionLock`, or `OpenAICompatibleLLMBackend` / `LLMBackendSPI`) enforces verbatim quote grounding and fail-closed abstention (`b3_relevant=None` on backend error never triggers false abstention). `parse_synthesis_response` strips closed and unclosed `<think>` tags before `<answer>` extraction. Token-routed packing sends single-doc queries to `single_15` (`nothink`), compact multi-doc (`<36k` raw tokens) to `compact_multi` (`<think>`), and heavy multi-doc (`>=36k`) to `heavy_54k` (`<=54,000` doc tokens, `nothink`, bracketed `[D#]` citation resolution) to avoid both `28k` body truncation and `84k` attention dilution.

---

## 7. Tier-1 Agentic Multi-Hop Recall, Cross-Family Official Evaluation & `rsLoRA` Quarantine (`PR #88`–`#150`)

- **`AgenticDocRetriever` (`src/context_scout/agents/workflow_pkg/agentic_doc_retriever.py`, `agentic_doc_tools.py`, `pg_doc_agentic_tools.py`):** Bounded iterative retrieval (`max_hops=3`, `top_docs=20`, `max_chunks_total=32`) combining LLM Hop-1 probe planning (`plan_hop1_probes_with_llm`, `max_tokens=384`) and Hop-1/2 gap analysis (`analyze_gaps_with_llm`, `max_tokens=512`, thought-stripped JSON parsing, `0/100` parser/gap/reranker failures) with Quorum Anchor-Conjunction PG17 FTS (`MATERIALIZED` `plainto_tsquery` `query_fts_gin_scan_limit=3000`, Alembic `0029` `source_type` index & `0030_m8_leakproof_arrayoverlap`) + HNSW `UNION ALL` candidate pooling (`fetch_agentic_candidate_pool`), deterministic cross-document reference extraction (`[A-Z]{2,10}-\d+`, `#PR`, URLs, thread/parent links), `FORCE RLS` sibling-window & hit-ordinal hydration (`fetch_doc_chunk_windows` on `idx_doc_chunks_natural_lookup`), Option-1 multi-doc promotion, metadata timestamps, `ECS-307` same-entity supersession, `BAAI/bge-reranker-v2-m3` / opt-in 4-bit MLX `Qwen3-Reranker` cascade (`reranker_provider="mlx-cascade"`), and 3-way `(CE, Vec, Lex)` score fusion.
- **Official Onyx Parity & Cross-Family Local Judge (`official_bench_exporter.py`, `fast_loop_subsets.py`, `multihop_external_eval.py`):** Fail-closed `:54330` benchmark DB guard (`EmptyBenchmarkDomainError`), Onyx `answers.jsonl` export (`multi_doc_mode`-gated `select_export_document_ids`), and independent cross-family local judging (`Qwen3.8-27B-4bit` synthesis judged by `$0` `Gemma-4-26B` on `512k`, and `Gemma-4-26B` synthesis judged by `Qwen3.8-27B-4bit` on `MH-160`, never same-family self-judging) across `EnterpriseRAG-Bench` `512k` (`511,962` raw HF / `511,957` PG17 indexed docs, `2,105,629` chunks, `4,110 MB` HNSW) and unseen `yixuantt/MultiHopRAG` (`609` raw HF / `629` PG17 indexed docs, `5,502` chunks).
- **Quarantined Prose `rsLoRA` (`PR #90`) & Verified Post-GA Results (`lora=none`, `$0` Offline):** `PR #90`'s 54-row (`34`-RFC) `rsLoRA`+DPO adapter regressed out-of-domain `MultiHopRAG` (`N=160`) `-10.00 pp` vs Stage-0 (`80.63% -> 70.63%`) with a `22.6%` fallback rate, so it remains quarantined out of default serving (`adapters/none` / `base_open_weights`). Post-`PR #122`–`#131` verified `$0` offline results:
  - **Blind `512k` `Test-350` (`v120_final_qwen38`, `N=350`, `Qwen3.8-27B-4bit`, `$0` `Gemma-4-26B` judge, `0` leaks, `0` agentic failures):** Layer A `R@10 = 72.42%`, `R@20 = 75.77%`, `p50 = 5.97s`; **`onyx_2stage = 67.24%`** (`corr = 71.14%`, `comp = 75.24%`, `doc_recall = 63.98%`, `extra_docs = 0.869`, `info_not_found = 92.86%`), **`compact = 66.02%`**.
  - **`512k` `Dev-150` (`N=150`):** Layer A (`prb_dev150_winner`) **`R@10 = 80.50%`**, **`R@20 = 83.52%`**, `semantic R@10 = 68.42%`, `p50 = 4.71s`, `p95 = 17.31s` (`3.53x` faster), `0` `QueryCanceled`, `0` ACL leaks; Layer B `75.59%` (`PR-4` `onyx_2stage`) / `74.68%` deterministic Stage-0 fact grounding (`0.532` avg extra docs, `PR-C` pre-`ECS-307`).
  - **`MultiHopRAG` (`0` overlap):** Disjoint `MH-dev-40` (`N=40`, `prd_mh_dev40_qwen38`) **`82.50%`** (`33/40`, `R@10 = 92.50%`, `R@20 = 95.83%`); Blind `MH-160` (`N=160`, `v120_final_mh160`) **`73.75%`** (`R@10 = 90.35%`, `R@20 = 97.92%`, `0` leaks).
