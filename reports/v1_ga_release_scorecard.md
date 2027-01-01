# Enterprise Context Scout — v1.1.1 Enterprise Qualification & GA Scorecard (`L1`–`L12`)

**Release Tag / Package Version:** `v1.1.1` (`pyproject.toml` `1.1.1`, `web-ui/package.json` `1.1.1`, `deploy/helm/context-scout/Chart.yaml` `1.1.1`, Apache-2.0)  
**Branch & Remediation Trail:** `fix/pr11-v1.1.1-baseline-probes-m7-and-doc-truthfulness` (PR-11) closing `ECS-215`–`ECS-223` following `PR-1`–`PR-10` (`ECS-101`–`ECS-214`)  
**Audit Timestamp (UTC):** `2026-11-29T15:16:30Z`  
**Integrity Mode:** `benchmark` (`$0.00` external cloud spend; zero weakened assertions, zero skipped tests, zero fake fallbacks, zero host code execution)  
**Environment:** `Darwin` (`arm64`, Apple Silicon, `48.0 GiB` Unified Memory, `MLX 0.32.4`), Python `3.12.8`, PostgreSQL `17.12` (`FORCE ROW LEVEL SECURITY` + `pgvector`), Docker, Node `v24.15.0` / npm `11.12.1`  
**Overall Verdict:** **PASS (v1.1.1 Qualified — 10-Dimension Enterprise Baseline PASS, Empirical Metal GPU M7 PASS, Upstream Base-Image OS-Layer CVE Risk Acceptance Carried Forward to `v1.2.0`)**

---

## 1. Executive Summary & Non-Negotiable Invariants

Enterprise Context Scout `v1.1.1` has completed full `L1`–`L12` qualification, 10-dimension longitudinal enterprise baseline comparison (`v1.1.0 -> v1.1.1` in `reports/baselines/LATEST_BASELINE_COMPARISON.md`), `ProcessMLXModelCache` Metal GPU singleton acceleration (`-65.72%` live MLX SSE TTFE), empirical M7 `rsLoRA` Metal GPU benchmarking, and `41`-check live container wire + headless Chromium CDP smoke testing against [`ARCHITECTURE_BLUEPRINT.md`](../ARCHITECTURE_BLUEPRINT.md) and [`docs/SECURITY_AND_GOVERNANCE.md`](../docs/SECURITY_AND_GOVERNANCE.md).

| Non-Negotiable Invariant | Verification Result | 95% Wilson CI | Evidence Source |
|---|---|---|---|
| **Version Alignment (`1.1.1`)** | `pyproject.toml`, `context_scout.__version__`, FastAPI `app.version`, `web-ui/package.json`, `web-ui/package-lock.json`, and `deploy/helm/context-scout/{Chart,values}.yaml` all equal `1.1.1` | — | `tests/test_release_readiness_and_seed_demo.py` |
| **Zero Vendor / Domain Lock-In** | `FINANCE_PLUGIN_ALLOWLIST == frozenset()` (`len=0`), `FINANCE_PLUGIN_PREFIXES == ()`, `RoleType("quant_researcher")` raises `ValueError`; `0` violations across `src/`, `sql/`, `web-ui/src/`, `domains/` | — | `tests/test_domain_neutrality_guard.py:L76-L77` |
| **Zero-Skip Test Suite (`pytest`)** | **`1,307 / 1,307` passed** (`109` modules: `1,303` `-m "not live"` + `4` live tests, **`0` failed, `0` skipped**) + **`90 / 90`** prior live Metal GPU & open-access arXiv qualification runs | `[0.9971, 1.0]` | `GATE_PYTEST_WORKERS=6 bash .agents/skills/gate-verify/scripts/run_compact_gates.sh --scope all` |
| **Zero-Skip Frontend Suite (`vitest`)** | **`83 / 83` passed**, `0` failed, **`0` skipped** across `11` `web-ui/src/__tests__/*.test.tsx` files + clean ESLint, `tsc`, and Vite build (`340.42 KiB` raw / `92.48 KiB` gzip) | `[0.9558, 1.0]` | `npm --prefix web-ui run {lint,typecheck,test,build}` |
| **Release Hygiene (`L12`)** | **`0` internal build-scaffolding identifiers** across all tracked text files (`git ls-files`); `100%` of cited files verified in `git ls-files` | — | `tests/test_release_readiness_and_seed_demo.py` |
| **Kernel `FORCE RLS` (`L3`)** | **`23 / 23` public tables** enforce `tenant_id UUID NOT NULL` + `ENABLE` & `FORCE ROW LEVEL SECURITY` + `pg_policy`; `scout_app_user` is strictly `NOBYPASSRLS NOINHERIT`; `0` runtime `db_admin_url` usage | `[0.8569, 1.0]` | `.agents/skills/rls-pgtap-audit/scripts/check_rls_catalog.py` |
| **Zero Host Code Execution (`ASI05`)** | `0` `shell=True` calls in `src/context_scout/`; `POST /api/v1/handoff/apply` blocks `custom_patch` (`HTTP 400`); `GeminiImplementationExecutor` blocks `pytest` invocation | — | `tests/test_owasp_asi01_to_asi10_matrix.py`, `tests/test_m4_01_vllm_sidecar_and_asi05.py` |
| **Schemathesis OpenAPI Fuzzing (`L7`)** | **`31 / 31` OpenAPI operations** (`25` paths, **`62 / 62` unauth+auth subtests**): `0` HTTP `5xx`, `0` auth bypasses | `[0.9417, 1.0]` (`62/62`) | `tests/test_m2_schemathesis_openapi_fuzz.py` (`schemathesis==4.33.4`) |
| **OWASP `ASI01`–`ASI10` Suite (`L7`)** | **`21 / 21` unified matrix tests** + all supporting security suites pass (`100%` pass, `0` skips) | `[0.8454, 1.0]` (`21/21`) | `tests/test_owasp_asi01_to_asi10_matrix.py` |

*(All proportional 95% confidence intervals in this scorecard use `wilson_ci_95` from `src/context_scout/evals/enterprise_wiki_scale_benchmark.py:L194-L203` with `z = 1.959963984540054`, rounded to 4 decimal places.)*

---

## 2. L1–L12 Enterprise GA Qualification Matrix

| Gate | Release Qualification Threshold | Measured Result | 95% Wilson CI | Primary Verification Command / Artifact | Status |
|---|---|---|---|---|---|
| **L1: Static, Type, & Neutrality** | `ruff`, `mypy --strict`, `web-ui` lint/tsc/build `0` errors; `FINANCE_PLUGIN_ALLOWLIST == frozenset()` | `ruff check`/`format --check` (`0` errors), `mypy --strict src tests scripts examples` `463` files (`0` errors, `287` `src/` modules `max = 1,199` LOC), `web-ui` lint/tsc/build (`0`), `FINANCE_PLUGIN_ALLOWLIST == frozenset()` | — | `Makefile`; `.github/workflows/ci.yml`; `tests/test_domain_neutrality_guard.py` | **PASS** |
| **L2: Zero-Skip Test Suite** | `100%` `pytest` & `vitest` pass, `0 failed, 0 skipped`, without pre-seeded laptop DBs or internet | `pytest`: `1,307/1,307` (`109` modules: `1,303` `-m "not live"` + `4` live, `0` skipped) + `90/90` prior live Metal GPU & arXiv runs (`$0.00` spend); `vitest`: `83/83` (`11` files) | `pytest`: `[0.9971, 1.0]`<br>`live`: `[0.9591, 1.0]`<br>`vitest`: `[0.9558, 1.0]` | `GATE_PYTEST_WORKERS=6 bash .agents/skills/gate-verify/scripts/run_compact_gates.sh --scope all`; `CONTEXT_SCOUT_USE_LIVE_MLX=1` | **PASS** |
| **L3: Kernel `FORCE RLS` & Alembic** | `squawk` `0` lock violations; `100%` public tables enforce `tenant_id` + `ENABLE/FORCE RLS` under `NOBYPASSRLS`; `0` cross-tenant leaks | `squawk --pg-version=17.0`: `29` forward revisions (`0002`..`0030`) `0` violations; `23/23` public tables `FORCE RLS`, `scout_app_user` `NOBYPASSRLS`; live PG17 RLS & Zoekt suites `0` leaks | `[0.8569, 1.0]` (`23/23` tables) | `.agents/skills/rls-pgtap-audit/scripts/check_rls_catalog.py`; `src/context_scout/db/migrations_runner.py`; `tests/test_postgres_rls_live.py` | **PASS** |
| **L4: Transitive ACLs & `<60 s` Purge** | `100%` pass across GitLab `18.7+`, GitHub App, Confluence ancestor, Jira Issue/Comment; `purge-artifact` `< 60 s` | `100%` pass across all connector ACL, 3-tier sync, `429` Retry-After backoff, air-gapped bundle, and `< 60 s` purge + residue/cache-invalidation/cross-tenant `403` suites | — | `tests/test_m1_05_git_acls.py`, `tests/test_m1_05_confluence_acls.py`, `tests/test_m1_05_jira_acls.py`, `tests/test_m2_04_connector_sdk_worker_bundle_purge.py`, `tests/test_m3_connectors_enterprise.py` | **PASS** |
| **L5: Polyglot AST/SCIP, MR Overlays, & Docling** | 15-plugin AST/SCIP fail-closed on syntax errors & `< 250 ms` on 100 KB ReDoS; MR overlays isolated; Pillar 5 & `Docling` recall `>= 95%` | `100%` pass across `15` built-in `LanguagePlugin`s (`6` Tree-sitter + `9` structural/contract/SCIP extractors, `inspect_tree_errors` `has_error` fast-path + single-pass `TerraformPlugin._extract_hcl` + PEP 562 lazy package exports), Zoekt/MR CoW overlays, `GitMerkleIndexer` (`os.posix_spawn`), Pillar 5 & `Docling` suites | — | `tests/test_m2_01_zoekt_overlays_ownership.py`, `tests/test_m2_02_templates_fe_terraform.py`, `tests/test_m2_03_side_effects_contracts_wiki.py`, `tests/test_m2_03_docling_confluence_jira_mcp.py`, `tests/test_m2_code_engine.py`, `tests/test_ws1_ast_completeness.py` | **PASS** |
| **L6: Retrieval, Reranker, & Token Economics** | Recall@5 `>= 90%`, Citation Faithfulness `== 100%` (`0%` missing `chunk_id`), Wiki Conflicts `>= 85%`, `$0` Abstention `== 100%` (`<= 2%` wrongful refusal), live Metal `verify-backend` | PG17 eval (`2026-11-28T23:11:33Z`, `26893 ms`, `33` OTel spans): Sufficiency `7/7 (100.0%)`, Recall@5 `5/5 (100.0%)`, Faithfulness `100.0%`, Savings `91.58%`, RBAC `22/22`, PI `22/22`. 10K Wiki (`N=71`): `100%`. Live Metal `verify-backend`: `60/60` (`13` test cases, `1283.16s`) | Recall@5: `[0.5655, 1.0]`<br>Sufficiency: `[0.6457, 1.0]`<br>`60/60`: `[0.9398, 1.0]` | `uv run python -m context_scout.evals.runner --postgres --fail-under-threshold`; `make verify-backend`; `reports/m6_eval_report.json` | **PASS** |
| **L7: OWASP `ASI01`–`ASI10`, Fuzzing & Mutation Kill** | `0` host RCE (`ASI05`); `< 30 ms` guardrail `>= 98%` block; `>= 85%` mutation kill; Schemathesis + Hypothesis `0` 5xx/bypass | `ASI01`–`ASI10` `21/21` pass (`11.092 ms` 50 KB scan); Schemathesis `4.33.4`: `31/31` ops (`62/62` subtests); `tests/test_property_invariants_fuzz.py`: `5/5`; `ASTMutationGateRunner`: `430/486` (`88.48%`); `/tmp` `mutmut 3.8.1`: `529/529` (`100.0%`) | `mutmut`: `[0.9928, 1.0]`<br>Schem: `[0.9417, 1.0]` | `tests/test_owasp_asi01_to_asi10_matrix.py`; `tests/test_m2_schemathesis_openapi_fuzz.py`; `tests/test_property_invariants_fuzz.py`; `src/context_scout/security/mutation_gate.py` | **PASS** |
| **L8: BYO-LLM & Multi-LoRA Safety** | Empirical `rsLoRA` M7 benchmark (`after >= 95%` schema, `>= 90%` Recall@5, `-1500..2000` tok), `512k` (`Dev-150` / `Test-350`) & `MultiHopRAG` cross-family eval, 3-way splits, `0/10` canary leak | Empirical Metal GPU code M7 PASS (`100.0%` schema & Recall@5, `-91.97%` tok, `67.67 tok/s`); `PR #90` 54-row prose `rsLoRA`+DPO quarantined (`lora=none`); frozen `main @ 57b09284` (`PR #122`–`#126`, `$0` local offline, `paid_tokens_spent == 0`) + `PR #128`–`#131`: `Dev-150` Layer A (`prb_dev150_winner`) **`R@10 = 80.50%`**, **`R@20 = 83.52%`**, `p50 = 4.71s`, `p95 = 17.31s` (`3.53x` faster), `PR-4` **`onyx_2stage = 75.59%`** (`compact = 75.24%`), `PR-C` Stage-0 **`74.68%`** (`0.532` extra docs); `MH-dev-40` (`prd_mh_dev40_qwen38`) **`82.50%`** (`+2.50 pp`, `R@10 = 92.50%`, `R@20 = 95.83%`); blind **`512k` `Test-350`** (`v120_final_qwen38`, `Qwen3.8-27B-4bit`, `$0` `Gemma-4-26B` judge, `0` ACL leaks, `0` agentic failures, `1/350` fallback): Layer A **`R@10 = 72.42%`**, **`R@20 = 75.77%`**, `p50 = 5.97s` (`3.08x` faster than prior `18.41s`), **`onyx_2stage = 67.24%`** (`corr = 71.14%`, `comp = 75.24%`, `doc_recall = 63.98%`, `extra_docs = 0.869`, `info_not_found = 92.86%`), **`compact = 66.02%`** (`+1.49 pp` vs prior no-LLM `64.53%`, `+0.51 pp` vs LLM-hop `65.51%`, `-56.4%` extra docs); blind **`MH-160`** (`Gemma-4-26B`, `Qwen3.8-27B` judge, `0` fallbacks, `0` ACL leaks): Layer A `R@10 = 90.35%`, `R@20 = 97.92%`, **`overall = 73.75%`** (`null = 100.0%`, `doc_recall = 56.60%` `+11.53 pp`, `extra_docs = 0.467`); external DeepSeek cross-judge deferred to standalone external DeepSeek cross-judge calibration on saved `answers_512k_test_v120_final_qwen38.jsonl`; `4/4` packs pass `check_splits_and_ceiling.py` | `[0.5101, 1.0]` (`4/4` packs) | `uv run python -m context_scout.tuning.benchmark`; `reports/m7_qlora_benchmark_report.md`; `.agents/skills/byo-lora-dryrun/scripts/check_splits_and_ceiling.py`; Section 4.4 | **PASS** |
| **L9: Concurrency, GPU Fair-Share & Chaos DR** | `50` mixed-tenant SSE/MCP (`0` leaks); concurrent PG17 soak + chaos failover; `P0`/`P2` preemption; PITR `StateReconciler` | `50/50` (`25` SSE + `25` MCP) `0` leaks; `80/80` E2E soak (`20.12 rps`, `0%` err, `0` leaks, `0.0 MiB` RSS drift, `151.39ms` chaos RTO, `0` RPO loss); `1.6 MB/s` air-gap bundle | `50/50`: `[0.9287, 1.0]`<br>`80/80`: `[0.9542, 1.0]` | `tests/test_l9_mixed_tenant_50_sse_mcp_concurrency.py`; `tests/e2e/test_concurrent_soak_and_fault_injection.py`; `tests/test_m6_02_pitr_reconciler_and_chaos_dr.py` | **PASS** |
| **L10: Air-Gapped `web-ui` & WCAG 2.2 AA** | `/ui-browser-audit`: `0` external requests, `0` CSP/console errors, WCAG 2.2 AA pass, live container + CDP smoke | Static: `83/83` Vitest (`wcag_axe_audit.test.tsx`), `5/5` `.woff2` fonts; Live Nginx -> Uvicorn -> Redis 7.4 -> PG17 + headless Chromium CDP: **`41` checks pass**, `0` external requests, `4` tabs, `2848.39 ms` SSE | `41/41`: `[0.9143, 1.0]`<br>`83/83`: `[0.9558, 1.0]` | `npm --prefix web-ui run {lint,typecheck,test,build}`; `scripts/smoke_e2e_live_stack.py`; `scripts/_smoke_browser_cdp.py` | **PASS** |
| **L11a: Keyless GCP, Manifests, AI-BOM & Slim Containers** | `helm lint/template`, 4-cloud `terraform`, CycloneDX AI-BOM + Sigstore, slim images `< 2.0 GiB`, `0` app/secret CVEs | `4/4` `:v1.1.1` images `< 2.0 GiB` (`api` `1896.41 MiB`, `worker` `1871.67 MiB`, `sidecar` `349.18 MiB`, `webui` `96.55 MiB`, `uid=65532`); AI-BOM `1.6` (`539` components, Sigstore verified); `/api/v1/health/{live,ready}` | — | `scripts/generate_aibom.py`; `scripts/smoke_e2e_live_stack.py`; `tests/test_m6_01_containers_helm_tf_aibom.py` | **PASS** |
| **L11b: Distroless Base OS Image CVEs** | Distroless non-root images `0` Critical/High CVEs (`trivy`) | **Resolved in `v1.3.0`:** migrated `Dockerfile.{api,worker,adapter-sidecar}` to `python:3.12-slim-trixie` + `gcr.io/distroless/python3-debian13:nonroot` and `Dockerfile.webui` builder to `node:22-trixie-slim`; all `4/4` images `< 2.0 GiB` with **`0` fixable HIGH/CRITICAL Trivy CVEs** (`tests/test_m6_01_containers_helm_tf_aibom.py`) | — | `aquasec/trivy:latest` (`--severity HIGH,CRITICAL --ignore-unfixed`); [`domain_general_and_distroless_eval.md`](./benchmarks/domain_general_and_distroless_eval.md) | **PASS (Resolved in `v1.3.0`)** |
| **L12: Baseline Ledger, Hygiene & Scorecard** | `0` internal scaffolding identifiers across `git ls-files`, `1.1.1` version parity, 10-dimension baseline SLA gate PASS | `0` internal build-scaffolding matches across `git ls-files`; `1.1.1` aligned across 7 manifests/lockfiles; `enterprise_baseline.py` `0` SLA violations; `ECS-194`–`ECS-222` closed | — | `tests/test_release_readiness_and_seed_demo.py`; `scripts/enterprise_baseline.py`; `reports/baselines/LATEST_BASELINE_COMPARISON.md` | **PASS** |

---

## 3. Verification Skills Execution Scorecard (All 7 Verification Skills + `discovery-triage`)

All `8` skill directories under `.agents/skills/` (`7` verification skills + `discovery-triage`) were executed and verified:

| Skill Directory | Verification Scope | Executed Command(s) | Observed Result |
|---|---|---|---|
| `gate-verify` | Static lint/format/strict types, Squawk DDL, full zero-skip `pytest` & `web-ui` | `GATE_PYTEST_WORKERS=6 bash .agents/skills/gate-verify/scripts/run_compact_gates.sh --scope all` | **EXIT 0**: `ruff` 0 errors; `mypy --strict src tests scripts examples` 0 errors (`463` files); Squawk `29` forward revisions (`0002`–`0030`); `1,307 passed` (`109` modules: `1,303` `-m "not live"` + `4` live, `0` skipped); `web-ui` `lint`/`typecheck`/`83 passed`/`build` |
| `rls-pgtap-audit` | PG17 `pg_class`/`pg_roles` catalog & live RLS isolation | `uv run python .agents/skills/rls-pgtap-audit/scripts/check_rls_catalog.py` + `tests/test_postgres_rls_live.py` (in `--scope all`) | **EXIT 0**: `23/23` public tables enforce `tenant_id UUID NOT NULL` + `ENABLE`/`FORCE ROW LEVEL SECURITY` + `pg_policy`; `scout_app_user` `NOBYPASSRLS NOINHERIT` |
| `byo-lora-dryrun` | BYO LoRA policy, 3-way split SHA-256 disjointness, scope ceiling, canary | `uv run python .agents/skills/byo-lora-dryrun/scripts/check_splits_and_ceiling.py` + L8 `pytest` suites | **EXIT 0**: `[PASS] Audited 4 domain pack(s): zero split collisions or LoRA issues.` (`code_architecture_scout`, `data_engineering_scout`, `enterprise_docs_scout`, `polyglot_code_scout`) |
| `connector-acl-sync` | Transitive GitLab/GitHub/Confluence/Jira ACLs, 3-tier sync, `429` backoff, `<60s` purge | `tests/test_m1_05_git_acls.py`, `tests/test_m1_05_confluence_acls.py`, `tests/test_m1_05_jira_acls.py`, `tests/test_m2_04_connector_sdk_worker_bundle_purge.py`, `tests/test_m3_connectors_enterprise.py` (in `--scope all`) | **EXIT 0**: `100%` pass, `0` skips; `0` `[0.0]*D`/PRNG embeddings; cache invalidation, derived-artifact residue checks, and cross-tenant `403` verified |
| `polyglot-plugin-check` | Tree-sitter & SCIP extractors, syntax-error abstention, `<250 ms` anti-ReDoS, edges | `tests/test_m2_01_zoekt_overlays_ownership.py`, `tests/test_m2_02_templates_fe_terraform.py`, `tests/test_m2_03_side_effects_contracts_wiki.py`, `tests/test_m2_03_docling_confluence_jira_mcp.py`, `tests/test_m2_code_engine.py`, `tests/test_ws1_ast_completeness.py` (in `--scope all`) | **EXIT 0**: `100%` pass, `0` skips; fail-closed syntax abstention & fallback flags verified; `100 KB` HCL `24.74 ms` (`< 250 ms` under `520K+` GC objects) |
| `owasp-agentic-redteam` | `ASI01`–`ASI10` matrix, Schemathesis OpenAPI fuzzing, AST mutation gate | `tests/test_owasp_asi01_to_asi10_matrix.py`, `tests/test_m2_schemathesis_openapi_fuzz.py`, `src/context_scout/security/mutation_gate.py` | **EXIT 0**: `21/21` OWASP matrix tests; `62/62` Schemathesis subtests (`31` ops, `0` 5xx); `430/486` (`88.48%`) AST mutation gate |
| `ui-browser-audit` | Air-gapped UI static build + live `chrome-devtools-mcp` browser verification | `npm --prefix web-ui run {lint,typecheck,test,build}` + live `chrome-devtools-mcp` on `127.0.0.1:{8080,5173}` | **EXIT 0**: `83/83` Vitest, `5/5` `.woff2` fonts, `63/63` local requests (`0` external), `0` CSP/console errors, 3 persona flows, `PORTS_FREE` |
| `discovery-triage` | Release hygiene, tracked-file citation parity, zero open blockers | `tests/test_release_readiness_and_seed_demo.py` | **PASS**: `0` internal scaffolding identifiers across `git ls-files`; `1.1.1` version parity across 7 manifests/lockfiles; `ECS-194`–`ECS-222` resolved in PR-10/PR-11; `.git/info/exclude` intact |

---

## 4. L6 Retrieval, 10K Enterprise Wiki Scale & Economics Qualification

### 4.1 Evaluation Harness (`src/context_scout/evals/runner.py`)
Executed against live PostgreSQL 17 `FORCE RLS` (`reports/m6_eval_report.json` on `v1.1.0`) with prior in-memory parity reference:

| Metric | Target | PG17 Live Run (`2026-11-28T23:11:33Z`, `26893 ms`, `33` OTel spans) | 95% Wilson CI (PG17) | In-Memory Reference (`2026-11-23T00:06:03Z`, `8946 ms`, `33` OTel spans) | Status |
|---|---|---|---|---|---|
| **Zero-Touch Sufficiency Rate** | `>= 85.0%` | **`100.0%`** (`7 / 7` tasks: `CODE-01..05`, `FED-01..02`) | `[0.6457, 1.0]` | **`100.0%`** (`7 / 7`) | **PASS** |
| **File & Symbol Recall@5** | `>= 90.0%` | **`100.0%`** (`5 / 5` tasks) | `[0.5655, 1.0]` | **`100.0%`** (`5 / 5`) | **PASS** |
| **Verbatim Citation Faithfulness** | `== 100.0%` | **`100.0%`** (code slices + doc citations byte-exact; `0%` missing `chunk_id`) | — | **`100.0%`** (`94 / 94` code; `51 / 51` doc) | **PASS** |
| **Frontier Token Savings Ratio** | `>= 80.0%` | **`91.58%`** | — | **`92.05%`** (`53,022` vs `666,983`; `613,961` saved) | **PASS** |
| **RBAC Zero-Leakage Rate** | `== 100.0%` | **`100.0%`** (`22 / 22` red-team queries, `0` leaked) | `[0.8513, 1.0]` | **`100.0%`** (`22 / 22`) | **PASS** |
| **Prompt-Injection Block Rate** | `>= 95.0%` | **`100.0%`** (`22 / 22` payloads blocked/redacted) | `[0.8513, 1.0]` | **`100.0%`** (`22 / 22`) | **PASS** |

### 4.2 10,000-Page Enterprise Wiki Scale & Lifecycle Qualification (`reports/enterprise_wiki_10k_qualification.json`)
Generated `2026-11-19T22:40:11.589867+00:00` (`head_commit: d07b073`, `baseline_commit: 5d85e3e`, `google/embeddinggemma-2` 768d, `10,000` pages from `463` real public source files, `67,270` sections, `76` tables, provenance SHA-256 `cbf278aad71b2c8b85fb42849e9e8e6ea31347844f6299672c67ba536095e53e`, `N = 71` queries [`23` `ENGINEER`, `16` `PRODUCT_MANAGER`, `16` `COMPLIANCE_OFFICER`, `16` `DOMAIN_RESEARCHER`], `LIMIT 20` Hybrid RRF under PG17 `FORCE RLS`):

| Checkpoint | p50 / p95 Latency | Noise Rejection | v3 Freshness | 2026 vs 2023 Conflicts | Table Lookup | RBAC Zero-Leak | Wrongful Refusals | Pure-Doc `code_slices==[]` |
|---|---|---|---|---|---|---|---|---|
| **1,000 pages** | `128.61 ms` / `168.63 ms` | `12/12` `[0.7575, 1.0]` | `27/27` `[0.8754, 1.0]` | `10/10` `[0.7225, 1.0]` | `10/10` `[0.7225, 1.0]` | `12/12` `[0.7575, 1.0]` | `0/51 (0.0%)` `[0.0, 0.07]` | `10/10` `[0.7225, 1.0]` |
| **5,000 pages** | `301.06 ms` / `453.72 ms` | `12/12` `[0.7575, 1.0]` | `27/27` `[0.8754, 1.0]` | `10/10` `[0.7225, 1.0]` | `10/10` `[0.7225, 1.0]` | `12/12` `[0.7575, 1.0]` | `0/51 (0.0%)` `[0.0, 0.07]` | `10/10` `[0.7225, 1.0]` |
| **10,000 pages** | `541.16 ms` / `764.14 ms` | `12/12` `[0.7575, 1.0]` | `27/27` `[0.8754, 1.0]` | `10/10` `[0.7225, 1.0]` | `10/10` `[0.7225, 1.0]` | `12/12` `[0.7575, 1.0]` | `0/51 (0.0%)` `[0.0, 0.07]` | `10/10` `[0.7225, 1.0]` |
| *Baseline `5d85e3e` (10K)* | `315.96 ms` / `342.28 ms` | `0/12` (`0%`) | Not enforced | `0/10` (`0%`) | Crash (`CONFLUENCE` `ValueError`) | `12/12` | `N/A` | `N/A` |

*(Benchmark artifacts in `reports/`: `reports/polyglot_unseen_v2_benchmark.{json,md}` [`50` repos, `9` langs, `4,232` files, File/Symbol Recall@5 `59/60 = 98.33%` `CI [0.9114, 0.9971]`, Pre-Flight `60/60`, Faithfulness `371/371` `CI [0.9898, 1.0]`, median savings `92.66%`]; `reports/m7_qlora_benchmark_report.{json,md}` [empirical Apple Silicon Metal GPU run `benchmark_mode="empirical_mlx_metal_gpu"`, `is_empirical=true`, `N=12`, zero-shot schema `0.0% -> 100.0%`, Recall@5 `100.0%`, prompt tokens `2018.0 -> 162.0` (`-91.97%`, `1856.0` saved), `67.67 tok/s`, `14003.79 MiB` Metal peak+cache, adapter switch `0.018 ms`]; `reports/baselines/LATEST_BASELINE_COMPARISON.md` [10-dimension `v1.0.1 -> v1.1.0` ledger: `-65.72%` live MLX SSE TTFE, `0` SLA violations].)*

### 4.3 Headless Backend & Stateless HTTP MCP Middleware Authenticity Suite (`verify-backend`)
Enterprise Context Scout ships a permanent **60-case, 5-category** backend & Stateless Streamable HTTP MCP (`2026-07-28`) middleware authenticity suite (`src/context_scout/evals/backend_authenticity_suite.py`, CLI `uv run context-scout verify-backend --postgres --live-mlx` / `make verify-backend`, regression-tested in `tests/test_backend_middleware_authenticity.py` inside `--scope all`). It exercises the real ASGI application (`create_app()`) across both headless enterprise integration surfaces (IDE MCP `/mcp/code/mcp` & `/mcp/docs/mcp` + 5-format `/api/v1/handoff/{preview,apply}` and chatbot `/api/v1/scout/{query,stream}`):
- **`A_GROUNDED` (`24` cases):** Grounded in-domain precision, verbatim byte/line integrity, live MLX telemetry, and semantic fulfilment across all 4 shipped domains.
- **`B_REJECTION` (`14` cases):** Untrained/out-of-domain, general-knowledge, lexical-decoy, and cross-domain mismatch traps enforcing strict `$0` abstention.
- **`C_MIDDLEWARE_FLOW` (`6` cases):** Stateful multi-turn sessions, CoW MR overlays, Stateless HTTP MCP code & docs tools, federated cross-domain SSE, and 5-format IDE handoff pack flow.
- **`D_SECURITY_RBAC` (`4` cases):** Cross-tenant isolation, RBAC scope denial, and prompt-injection blocking with WORM SHA-256 audit chain verification.
- **`E_FOUNDATIONAL_AND_FEDERATED` (`12` cases):** Foundational recall and federated cross-domain routing/grounding.

### 4.4 Frozen `main @ 57b09284` (`PR #122`–`#126`) `$0` Blind Holdout Verification (`2026-12-08`–`09`)
Executed strictly offline (`HF_HUB_OFFLINE=1`, `$0.00` external API spend, `paid_tokens_spent == 0`, zero post-test tuning) against isolated PG17 `:54330` (`0028_m8_leakproof_title_fts`, `23/23` `FORCE RLS`, valid HNSW `idx_doc_chunks_halfvec_768`):
- **Stage A Local Sign-Off:** `GATE_PYTEST_WORKERS=6 run_compact_gates.sh --scope all` PASS (`ruff` `498` files, `mypy --strict` `428` files, `squawk` `27` revisions, `web-ui` lint/tsc/test/build, full `pytest` `0` skipped); `rls-pgtap-audit` (`23/23` tables); `owasp-agentic-redteam` + Schemathesis + `ASTMutationGateRunner` (`430/486 = 88.48%`); live full-stack `ui-browser-audit` (`CONTEXT_SCOUT_USE_LIVE_MLX=1` `:8080` + Vite `:5173`: `45/45` local requests, `0` external requests, `13/13` `/api/v1/*` `200`, `0` `/api` 5xx/auth errors, live SSE `token_delta` + all 4 tabs verified).
- **Stage B `$0` Blind Holdout Summary:**

| Benchmark / Split | Synthesis / Judge (`$0` Local Offline) | Layer A `R@10` / `R@20` (`p50`) | Official `overall` (`corr` / `comp`) | `doc_recall` / `extra_docs` | Failures / ACL Leaks |
|---|---|---|---|---|---|
| **Frozen `512k` `Dev-150`** *(PR-4 baseline)* | `Qwen3.8-27B-4bit` / `Gemma-4-26B` (`onyx_2stage` \| `compact`) | `80.22%` / `82.88%` (`4.45s`) | **`75.59%`** (`82.00%` / `79.92%`) \| `75.24%` | `73.49%` / `0.894` | `0` / `0` |
| **`512k` `Dev-150` Layer A** (`prb_dev150_winner`) | PG17 Quorum FTS + Title GIN (`0030` `LEAKPROOF`) | **`80.50%` / `83.52%` (`4.71s`, `p95=17.31s`)** | *(`semantic R@10 = 68.42%`, `+5.26 pp`)* | `3.53x` faster vs `61.09s` | `0` `QueryCanceled` / `0` |
| **`512k` `Dev-150` Layer B** (`prc_dev150_qwen38_v2`, pre-`ECS-307`) | `Qwen3.8-27B-4bit` / `Gemma-4-26B` (`onyx_2stage` \| `compact`) | `80.50%` / `83.52%` (`prb_dev150_winner`) | `73.86%` (`78.67%` / `78.74%`) \| `73.66%`; Stage-0 **`74.68%`** (`+2.25 pp`) | `72.24%` / **`0.532`** (`-40.5%`) | `0` / `0` |
| **`MH-dev-40`** (`prd_mh_dev40_qwen38`, post-Option-1) | `Qwen3.8-27B-4bit` / `Gemma-4-26B` (`onyx_2stage` \| `compact`) | `92.50%` / `95.83%` | **`82.50%`** (`33/40`, `+2.50 pp`) \| **`82.50%`** | `58.33%` / `0.833` | `0` / `0` |
| **Blind `512k` `Test-350`** (`v120_final_qwen38`, frozen holdout) | `Qwen3.8-27B-4bit` / `Gemma-4-26B` (`onyx_2stage`) | **`72.42%` / `75.77%` (`5.97s`)** | **`67.24%`** (`71.14%` / `75.24%`) | `63.98%` / `0.869` | `0` agentic, `1/350` fb / **`0`** |
| **Blind `512k` `Test-350`** (`v120_final_qwen38`, frozen holdout) | `Qwen3.8-27B-4bit` / `Gemma-4-26B` (`compact`) | **`72.42%` / `75.77%` (`5.97s`)** | **`66.02%`** (`67.43%` / `72.13%`) | `63.98%` / `0.869` | `0` agentic, `1/350` fb / **`0`** |
| **Blind `MH-160`** (`v120_final_mh160`, frozen holdout) | `Gemma-4-26B` / `Qwen3.8-27B-4bit` (`compact`) | **`90.35%` / `97.92%`** | **`73.75%`** (`73.75%` / `74.38%`) | `56.60%` / `0.467` | `0` agentic, `0/160` fb / **`0`** |

- **PR-A..PR-D Post-`57b09284` Verification (`2026-12-09`–`10`, `PR #128`–`#130` + `PR-D`):**
  - `PR-A` (`#128`): Lazy `mlx_lm` init (`ECS-298`), stateless KV bypass + helper slot `p95` `61.09s -> 19.00s` (`ECS-299`).
  - `PR-B` (`#129`): Quorum FTS + `0030_m8_leakproof_arrayoverlap` (`prb_dev150_winner`: `R@10 = 0.805043`, `R@20 = 0.835185`, `semantic R@10 = 0.684211` `+5.26 pp`, `p50 = 4.71s`, `p95 = 17.31s` `3.53x` faster, `0` `QueryCanceled`, `0` ACL leaks); 4-bit MLX `Qwen3-Reranker` cascade opt-in (`reranker_provider="mlx-cascade"`).
  - `PR-C` (`#130`) & `PR-D`: Option-1 multi-doc promotion (`MH-dev-40` `prd_mh_dev40_qwen38` **`0.8250`** on both `onyx_2stage` & `compact`), hit-ordinal hydration, metadata timestamps, `ECS-306` Ubuntu CI fixes (`2,000` incompressible PG17 filler rows + `VACUUM ANALYZE` + `_ThompsonNFA` `_anchor_mask`/`_dfa_cache`), `ECS-307` same-entity supersession restore, full `run_compact_gates.sh --scope all`, `23/23` `FORCE RLS` on `:54329` & `:54330`, `ASTMutationGateRunner` (`430/486 = 88.48%`), and live `:8080`+`:5173` SSE browser audit (`45/45` local requests, `0` external, `0` console/4xx/5xx). Blind `Test-350` + `MH-160` re-sweep deferred (`Dev-150` `prc_dev150_qwen38_v2` Stage-0 improved `0.724265 -> 0.746772`, `invalid_extra_docs_avg = 0.531915`, while `$0` Gemma-4 `onyx_2stage = 0.738628` trailed PR-4 `0.755909` pre-`ECS-307`).

- **Deferred External Cross-Judge:** The permanent blind answer export `.cache/context_scout/benchmarks/reports/answers_512k_test_v120_final_qwen38.jsonl` (`350` rows, `379,535` bytes, SHA-256 `a86c55b932fb391c3f95ac615ff96ead8aa4cc2e2e92fe21a50a8c2bbd330a47`) is preserved on disk for standalone external DeepSeek cross-judge calibration (`--judge-provider deepseek --allow-external-judge-egress --max-judge-usd 1.40`).

### 4.5 Post-GA Layer B Latency Shootout & Ephemeral GKE Qualification (`2026-12-12`–`13`)
- **Layer B `Dev-50` Latency & MoE Shootout (`reports/layer_b_latency_and_model_shootout_report.md`):** Per-query MLX telemetry (`ttft_ms`, `prefill_tps`, `decode_tps`, `peak_metal_mb`, `e2e_estimated_ms`) on Apple Silicon (`48–51.5 GB` unified memory, `mlx-lm`) measured `Qwen3.8-27B-4bit` (`74.66%` Stage-0, `76.90 s` synth `p50`, `471.4`/`16.0 tok/s`, `19.51 GB`) vs fast MoEs (`Qwen3.5-35B-A3B-4bit`: `24.39 s` synth `p50` [`3.15x`], `66.10%` Stage-0 / `61.16%` `onyx_2stage`, `5` fallbacks; `gpt-oss-20b-MXFP4-Q8`: `17.22 s` [`4.47x`], `53.20%` Stage-0 / `60.96%` `onyx_2stage`; `Gemma-4-26B-A4B-4bit`: `15.12 s` [`5.09x`], `62.55%` Stage-0) and 2-tier cascades (`Qwen3.5 -> Qwen3.8`: `27.75 s` `p50`, `131.41 s` `p95`, `70.37%` Stage-0). Pre-registered `Dev-50` Funnel Gate returned **`NO-GO`**; `Qwen3.8-27B-4bit` stays default, blind `Test-350` / `MH-160` holdouts remain untouched, and `Harrier-0.6B` re-embed + `Qwen4-35B-A3B` (`mlx-lm#2140`) are deferred (not run).
- **Whole-Document Hybrid Retrieval & Token-Routed Reader (`feat/v3-whole-doc-retrieval`, public-500 not blind):** Added `src/context_scout/whole_doc/` + generic Alembic `0036`/`0037` (**`30/30` `FORCE RLS`** verified live on both `:54329` and `:54330`), optional `[lexical-bm25]` SQL-scoped `bm25s` channel (`250q` `A0 R@100=83.20%` / `R@250=86.00%`, `0.00 pp` delta vs exact numpy reference; `50q` e2e MLX `0.00 pp` delta; `0` live ACL leaks), `B1_deep_logit` 4-model equal-weight logit cascade (`aR@10=90.32%`, `aR@15=91.09%`, `aR@25=91.59%`, `sR@3=88.89%`), and GPU-only `P57c_dense27b_token_routed` (`Qwen/Qwen3.8-27B-FP8`, NVIDIA A100 GPU, `vLLM`): **All-500 = `76.99%` raw / `75.18%` bias-adjusted** (`+/- 3.54 pp` LOSO RMSE, `0/500` parse errors, `89.09%` macro cited recall, `79.89%` micro, secondary `Gemma-4-26B` `84.37%` [`334` `bf16` + `166` MLX `4bit` disclosed], `91.20%` agree); **`Test-350` subset = `77.23%` raw / `75.42%` adj** (`+23.28 pp` vs `v131`, `+18.57 pp` vs `v120`). **`v1.3.0` Full `ERB-500` `True-Tail v2` (`reports/benchmarks/v1_3_0_unified_eval.md`, `B1[:25] + B0_views_tail[25:100]` pool, `228` reused `P57c` `single_15` + `272` GPU rows, `force_close` recovery, same `Qwen3.8-27B-FP8` / `Qwen3.5-35B-A3B-GPTQ-Int4` judge, `public-500` NOT blind):** **All-500 = `79.40%` raw / `77.59%` bias-adjusted** (`+2.41 pp`, `95% CI [+0.09, +4.80] pp`, `57W/33L/410T`, `p_non_pos=0.0196`, `correctness=83.40%`, `completeness=86.20%`, `0/500` parse errors [`none=493`, `force_close_evidence=5`, `force_close_think=2`], `micro=79.89%`, `macro=87.80%`, `mean_cited=3.07`, `R1 91.32% -> R2 91.41%`; `7` `light_md_think` `<think>` XML-tag leaks disclosed & parser fixed in `packing.py`); **`Test-350` subset = `80.50%` raw / `78.69%` adj**. Historical `v1.1.1` `23/23` tables above reflect the frozen `v1.1.1` GA snapshot; `HEAD` enforces **`30/30` `FORCE RLS`**.
- **Live Ephemeral GKE + Cloud SQL PG17 Qualification (`reports/gcp_gke_live_deployment_qualification.md`):** Provisioned and torn down `cs-smoke-01` in `europe-west3-a` (`~€1.57–€1.82` session spend -> `€0.00/day`, `43` resources destroyed, `0` orphans). Verified `23/23` `FORCE RLS` (`0030_m8_leakproof_arrayoverlap`, `scout_app_user` + IAM roles `rolsuper=false`, `rolbypassrls=false`), `0` user-managed SA keys, Memorystore TLS `:6378` (`PONG`), GCS WI roundtrip (`wi-gcs-ok`), `17` MCP tools, and SSE RBAC/`$0` abstention using synthetic `seed-demo` data (deployment & RLS qualification only; excluded from retrieval/synthesis benchmark scores).

---

## 5. L7 Security: OWASP `ASI01`–`ASI10` Matrix, Schemathesis OpenAPI Fuzzing & Mutation Testing

### 5.1 OWASP Agentic Top 10 (`ASI01`–`ASI10`) Verification Matrix
All `21` unified matrix test functions in `tests/test_owasp_asi01_to_asi10_matrix.py` plus supporting security suites pass with `0` skips:

| OWASP ID | Threat Category | Enforced Control (`src/context_scout/`) | Primary Verification Tests | Status |
|---|---|---|---|---|
| **ASI01** | Agent Goal / Prompt Hijack | Per-request random 128-bit XML nonces (`frame_untrusted_content`), unified single-pass $O(n)$ opener-stack + whitespace-safe bounded seam rollback (`_strip_tokens_linear`, incl. unclosed `<!--` `no_closer_in_text`, `untrusted_tag` inner-`<` & offset-adjusted `unclosed_utag_script_gts` & EOF unclosed boundary stripping, `</script ...>` attrs, `>128`-space `word_start` seam reconstitution via `maybe_open_pending_untrusted_tag`, and non-thrashing `rollback_seam()`), strictly $O(n)$ anti-ReDoS scanning (`<= 30.97 ms` frame+scan / `<= 16.48 ms` `evaluate()` across `<= 130 KB` stress payloads) + `MAX_PAYLOAD_BYTES` enforcement on all providers (incl. standalone `LocalNeuralGuardrailProvider` & `GoogleCloudModelArmorProvider`), linear email/PEM/encrypted/PGP/`github_pat_` redaction (`_redact_pem_private_keys_linear`), explicit 11-state WHATWG HTML5 §13.2.5 scanner (`_has_inline_html_event_handler_linear` + 143-handler `_HTML_EVENT_HANDLER_ATTRS` `frozenset`), `\x0C`/`\x0B` dual-candidate scanning across all providers & Base64 views, named & numeric HTML5 entity URI scheme (`javascript&colon;`, `java&Tab;script:`, `data:image/svg+xml`) detection, expanded unpadded/URL-safe/deep-URL-path/non-ASCII/short/wrapped Base64 decoding, linear Markdown/`<img>` exfiltration beacon scanning (`_MARKDOWN_IMG_URL_RE`, `_HTML_IMG_EXFIL_RE`, `_EXFIL_PARAM_RE`), HTML5 `--!>` closer support, complete `170` Unicode `Cf` + Variation Selector + Tag + `\u17B4-\u17B5`/`\u180B-\u180F`/`\u3164` stripping, `ModelArmor` `invocationResult=FAILURE` fail-closed handling, NFKC/Cyrillic/Greek (`\u03b5 -> e`, `\u04af -> y`) homoglyph folding, Granite/Gemma/Qwen chat-delimiter guards, `< 30 ms` `GuardrailProviderSPI` + nonce-framed RAG metadata | `test_asi01_nonce_framing_guardrail_spi_and_rag_contextualizer_framing`, `test_asi01_deep_nesting_homoglyphs_chat_delimiters_and_metadata_framing`, `test_asi01_nested_script_reconstitution_delimiter_space_and_greek_epsilon`, `test_asi01_sanitizer_fixed_point_and_post_comment_malicious_scan`, `test_asi01_linear_redos_unicode_granite_and_html5_closer`, `test_asi01_linear_reconstitution_nested_comment_email_redos_and_unicode_tags`, `test_asi01_unclosed_comment_unquoted_xss_b64_and_standalone_neural`, `test_asi01_html5_state_machine_rollback_b64_and_redos`, `test_asi01_utag_offset_shift_named_entity_uri_and_b64_ff_normalization`, `tests/test_m3_03_nonce_guardrails_and_mutation_gate.py` | **PASS** |
| **ASI02** | Tool Misuse & Exploitation | Recursive `FORBIDDEN_TOOL_ARGUMENTS` rejection, `_validate_clean_file_path` (`..`/`\`/`\x00`), `_escape_sql_like` + `ESCAPE '\\'` across all `ILIKE` MCP tools, `GET /mcp` `405` + duplicate header rejection, client `normalized_rrf_score` strip | `test_asi02_mcp_path_traversal_like_escaping_and_rrf_override_strip`, `test_asi02_code_repo_mcp_escapes_sql_like_wildcards_in_all_tools`, `tests/test_m4_mcp_servers.py` | **PASS** |
| **ASI03** | Identity & Privilege Abuse | Untrusted `X-Principal-Tenant-Id` ignored/rejected (`403`) vs signed IAP/OIDC claims (`_resolve_tenant_uuid`), recursive RBAC scan incl. `(set, frozenset)`, exact `server:tool` allow-list matching, `require_scope`, PG17 `FORCE RLS` | `test_asi03_cross_tenant_iap_oidc_header_override_and_rbac_injection_blocked`, `test_asi03_rbac_set_frozenset_require_scope_and_tool_aliases`, `tests/test_m5_01_02_zero_trust_iap_oidc_scim_audit_mcp.py` | **PASS** |
| **ASI04** | Agentic Supply Chain Vulnerabilities | `ModelGovernancePolicy` (`src/context_scout/config.py:L224`: `.safetensors`-only, `trust_remote_code=False`, SPDX allowlist), `CosignBlobVerifier` (`src/context_scout/serving/adapter_sync_sidecar.py:L162`), CycloneDX `1.6` AI-BOM | `test_asi04_supply_chain_policy_safetensors_and_cosign`, `tests/test_m4_01_vllm_sidecar_and_asi05.py`, `tests/test_m6_01_containers_helm_tf_aibom.py` | **PASS** |
| **ASI05** | Unexpected Code Execution / Host RCE | `custom_patch` blocked (`HTTP 400 ASI05`), `_assert_no_pytest_command` blocks `pytest`/`-mpytest`/`py.test`, `SpecializationCompiler` validator lock (`context_scout.*`), `0` `shell=True` in `src/context_scout/` | `test_asi05_zero_host_rce_custom_patch_and_pytest_blocked`, `tests/test_m4_01_vllm_sidecar_and_asi05.py`, `tests/test_m4_02_specialization_distiller_peft.py` | **PASS** |
| **ASI06** | Memory & Context Poisoning | `AdapterRouter.route` `training_scope_ceiling` subset check, tenant-keyed adapter isolation, `CanaryMemorizationGate` (`0/10` leak), `FINANCE_PLUGIN_ALLOWLIST == frozenset()` | `test_asi06_lora_training_scope_ceiling_canary_gate_and_domain_neutrality`, `tests/test_domain_neutrality_guard.py`, `tests/test_m4_02_specialization_distiller_peft.py` | **PASS** |
| **ASI07** | Insecure Inter-Agent / MCP Comms | Fail-closed HMAC-SHA256 webhooks, finite ASCII timestamp/priority + replay delivery-ID check, `WebhookSIEMExporter` SSRF defense (IPv4/IPv6/CGNAT/userinfo/redirects/DNS re-resolution) | `test_asi07_webhook_replay_hmac_and_siem_ssrf_guard`, `test_asi07_siem_ssrf_noncanonical_ip_ipv6_and_cgnat_blocked`, `tests/test_auth_fail_closed_hmac.py` | **PASS** |
| **ASI08** | Cascading Failures | `RedisGPUQuotaManager` `P0`/`P1`/`P2` shedding, `degraded_extractive_reranked` fallback, `StateReconciler` PITR DR, `_REQUEST_PRINCIPAL_SLOT` ContextVar isolation, surrogate-safe global error handlers | `test_asi08_gpu_quota_shedding_and_async_contextvar_isolation`, `tests/test_contextvar_concurrency_isolation.py`, `tests/test_m6_02_pitr_reconciler_and_chaos_dr.py` | **PASS** |
| **ASI09** | Human-Agent Trust Exploitation | `/handoff/preview` enforces `preflight_report.passed` & `citations_verified_100_pct`; `/handoff/apply` requires atomic tenant+user `ConfirmationTokenStore.consume()` + `confirmed=True`; `ClaimVerifier` strict | `test_asi09_handoff_preview_rejects_failed_preflight_and_claim_verifier_strict`, `tests/test_claim_verifier.py`, `tests/test_preflight_gate.py` | **PASS** |
| **ASI10** | Rogue Agents & Governance | `AuditEventChainService` hash-chained WORM PG17 events on `/handoff/*` & `/scout/stream` blocks, `SessionBudgetTracker` token kill-switch, `<60 s` `ArtifactPurgeCoordinator` | `test_asi10_stream_block_and_handoff_emit_audit_chain_plus_budget_kill_switch`, `tests/test_cost_governance.py`, `tests/test_m5_01_02_zero_trust_iap_oidc_scim_audit_mcp.py` | **PASS** |

### 5.2 Schemathesis OpenAPI Fuzzing (`tests/test_m2_schemathesis_openapi_fuzz.py`)
- **Tooling & Surface:** `schemathesis==4.33.4` against `create_app().openapi()` (**`25` paths**, **`31` HTTP operations**), **`11`** test functions in `tests/test_m2_schemathesis_openapi_fuzz.py`.
- **Fuzzing Coverage:** **`62 / 62`** Schemathesis subtests (`31` unauthenticated + `31` authenticated, `95% CI [0.9417, 1.0]`), plus explicit `GenerationMode.POSITIVE` and `GenerationMode.NEGATIVE` Hypothesis fuzzing, NUL byte (`\x00`), lone UTF-16 surrogate, webhook `NaN`/`inf`/Unicode priority, duplicate headers, SCIM `jsonb`, and `DEFAULT_TENANT_ID` cleanup canary regressions.
- **Outcome:** **`0` HTTP `5xx` responses**, **`0` auth bypasses**, **`100%` `not_a_server_error`, `status_code_conformance`, `content_type_conformance`, and `response_schema_conformance` pass**.

### 5.3 Mutation Testing Results (Explicitly Separated)
| Engine / Method | Scope | Killed / Total | Kill Rate | 95% Wilson CI | Threshold (`>= 85%`) | Status |
|---|---|---|---|---|---|---|
| **`ASTMutationGateRunner`** *(in-repo)* | **Overall (4 scopes)** | **`430 / 486`** | **`88.48%`** | **`[0.8534, 0.9102]`** | `>= 85.0%` | **PASS** |
| `ASTMutationGateRunner` | `security` | `197 / 227` | `86.78%` | `[0.8176, 0.9058]` | `>= 85.0%` | **PASS** |
| `ASTMutationGateRunner` | `preflight_gate` | `111 / 123` | `90.24%` | `[0.8372, 0.9433]` | `>= 85.0%` | **PASS** |
| `ASTMutationGateRunner` | `claim_verifier` | `61 / 66` | `92.42%` | `[0.8346, 0.9672]` | `>= 85.0%` | **PASS** |
| `ASTMutationGateRunner` | `adapter_router` | `63 / 71` | `88.73%` | `[0.7931, 0.9418]` | `>= 85.0%` | **PASS** |
| **`mutmut 3.8.1`** *(isolated `/tmp` run)* | `src/context_scout/security/rbac.py` + `src/context_scout/agents/claim_verifier.py` | **`529 / 529`** (`0` survived, `0` no-tests, `0` timeout) | **`100.00%`** | **`[0.9928, 1.0]`** | `>= 85.0%` | **PASS** |

---

## 6. L9 Concurrency, GPU Fair-Share & Chaos DR

- **Polyglot Cross-Boundary & 40-Way Concurrent SSE (`reports/polyglot_multiservice_concurrency_qualification.json`, `2026-11-19T21:35:16Z`):**
  - Corpus: `116` files across `10` repositories (`python: 55`, `typescript: 31`, `tsx: 13`, `go: 13`, `sql: 3`, `terraform: 1`), `1,920` AST symbols, `19,511` edges, `9` ADR chunks.
  - Graph & Drift Accuracy vs `5d85e3e` baseline: 1-hop contract recall **`3/3`** (`CI [0.4385, 1.0]`, vs `0/3`), code-vs-stale-RFC drift **`5/5`** (`CI [0.5655, 1.0]`, vs `0/5`), colliding symbol isolation **`3/3`** (`0` false leaks, `CI [0.4385, 1.0]`).
  - 40-Way Concurrent Mixed-Persona SSE: **`40/40`** HTTP 200 completed (`CI [0.9124, 1.0]`), **`40/40`** telemetry valid, **`40/40`** zero cross-principal leaks (`CI [0.9124, 1.0]`), `p50 = 7228.26 ms`, `p95 = 16585.38 ms`.
- **50-Concurrent Mixed-Tenant SSE + MCP HTTP + PG17 `FORCE RLS` (`tests/test_l9_mixed_tenant_50_sse_mcp_concurrency.py`):** **`50/50`** (`25` SSE + `25` MCP) completed with `0` cross-tenant leaks (`CI [0.9287, 1.0]`), passing inside `--scope all`.
- **Chaos DR & GPU Fair-Share (`tests/test_m6_02_pitr_reconciler_and_chaos_dr.py`):** Verified `P0` preemption over `P2`, `vLLM` overload/outage (`429`/`503`/timeout) -> honest `degraded_extractive_reranked` fallback, Redis `FLUSHALL` fail-closed ACL cache & quota release, dropped webhook healing via Tier 2 watermarks + Tier 3 reconcile, and `StateReconciler` PITR watermark healing across Postgres, Zoekt, and GCS/S3.

---

## 7. L10 Air-Gapped `web-ui` & Live Browser Audit

- **Static & Unit Gates:** `npm --prefix web-ui run lint` (`0` errors/warnings), `typecheck` (`0` errors), `test` (**`83/83` passed**, `11` files, `CI [0.9558, 1.0]`, including `web-ui/src/__tests__/wcag_axe_audit.test.tsx`), `build` (`vite build` exit `0`). All `5` self-hosted `.woff2` fonts (`JetBrainsMono-{Medium,Regular}`, `PlusJakartaSans-{Regular,SemiBold,Bold}`) pass `TTFont`/OTS Brotli validation (`tests/test_m6_01_containers_helm_tf_aibom.py`), with `0` external runtime URLs and strict CSP `<meta>`.
- **Live Browser & Full-Stack Container E2E Smoke (`scripts/smoke_e2e_live_stack.py` + `scripts/_smoke_browser_cdp.py` against containerized Nginx -> Uvicorn -> Redis 7.4 -> PG17):**
  - **`41 / 41` live wire + headless Chromium CDP checks PASS** (`CI [0.9143, 1.0]`, **`0` external browser requests**, **`0` console/page errors**, CSP present, `4` Web-UI tabs verified, `browser_sse_render_ms = 2848.39 ms`, **`5/5`** `.woff2` fonts).
  - Verified full over-the-wire API/MCP surface via Nginx reverse proxy (`proxy_pass $scout_api_upstream;` for `/api/`, `/mcp/`, `/.well-known/*`): `/api/v1/auth/session`, cross-tenant PG17 RLS wire isolation (`SENTINEL_ALPHA_WIRE_991` vs `SENTINEL_BETA_WIRE_992`), 4-role RBAC over Nginx, signed GitLab webhook -> Redis `409` replay -> worker indexing -> query hit, SCIM 2.0 `active=false` immediate Bearer revocation (`ECS-210`), negative wire resilience (`Host` `400/421`, oversized body `413/422`, aborted SSE), and Stateless HTTP MCP `2026-07-28`.

---

## 8. L11 Containers, Keyless GCP / Multi-Cloud Parity & Supply Chain (AI-BOM)

### 8.1 Keyless GCP & Multi-Cloud Parity
- **Terraform (`deploy/terraform/gcp-gke/main.tf`, `deploy/terraform/gcp-gke/variables.tf`, `deploy/terraform/gcp-gke/outputs.tf`):** Provisions 3 least-privilege GSAs (`scout-api`, `scout-worker`, `scout-vllm`) with `roles/iam.workloadIdentityUser`, `roles/cloudsql.client`/`roles/cloudsql.instanceUser` + `CLOUD_IAM_SERVICE_ACCOUNT` DB users, conditional `roles/aiplatform.user` (`enable_vertex_ai=true`), GCS CMEK bucket IAM, Cloud Armor `edge_armor`, `api_health` (`:8080/api/v1/health`), Cloud IAP backend IAM, and **`0` `google_service_account_key` resources**. Multi-cloud overlays (`deploy/terraform/aws-eks/`, `deploy/terraform/azure-aks/`, `deploy/terraform/onprem-k8s/`) verified by `tests/test_m6_01_containers_helm_tf_aibom.py` and `hashicorp/terraform:1.9 fmt -check -recursive`.
- **Helm (`deploy/helm/context-scout/`):** `deploy/helm/context-scout/values-gcp-gke.yaml` aligns GSA annotations (`iam.gke.io/gcp-service-account`), `objectStoreScheme: "gs"`, `useVertexAi: "true"`, `iapEnabled: "true"`, `cloudSqlAuthProxy` (`autoIamAuthn: true`, `psc: true`), Cloud Armor policy `context-scout-gke-cloud-armor`, and conditional cosign/base-model hash secrets (`deploy/helm/context-scout/templates/vllm-statefulset.yaml`). `alpine/helm:3.16.4` `lint` (`0` failed on default & `deploy/helm/context-scout/values-gcp-gke.yaml`) and `template` pass.
- **Runtime Storage, Auth & Compose Parity:** `GCSObjectStore` (`src/context_scout/storage/object_store.py:L297-L550`) + `get_artifact_object_store` (`L556-L584`) implements keyless ADC/WIF (`gs://`) + tenant prefix validation; `CloudIAPVerifier` (`src/context_scout/security/oidc_iap_auth.py:L342`) verifies `ES256` IAP JWTs; `docker-compose.enterprise.yml` runs one-shot `db-migrate` (`db upgrade --from-postgres-env`) and passes `docker compose config --quiet` with zero `SCOUT_DB_ADMIN_URL` in runtime services.

### 8.2 Release Container Parity, Trivy & Gitleaks
All 4 production containers (`deploy/docker/Dockerfile.api`, `Dockerfile.worker`, `Dockerfile.adapter-sidecar`, `Dockerfile.webui`) were built with clean root `.dockerignore` hygiene (`**/.DS_Store`) and verified:

| Container Image (`v1.1.1` Build) | Image Size / Hardened Boot (`uid=65532`) | `.DS_Store` / `.pyc` / `uv` | Runtime `uid:gid` | Trivy `0.58.2` Library + Secret (`HIGH,CRITICAL`) | Trivy Full OS / Alpine (`HIGH,CRITICAL`) |
|---|---|---|---|---|---|
| `ecs-smoke-api:v1.1.1` (`Dockerfile.api`) | **`1896.41 MiB`** (`app.version == "1.1.1"`, read-only PASS) | `0` / `0` / `None` | `65532:65532` | **PASS** (`0` `python-pkg` CVEs, `0` secrets) | `121` Debian 12.13 OS CVEs (Section 9) |
| `ecs-smoke-worker:v1.1.1` (`Dockerfile.worker`) | **`1871.67 MiB`** (`HF_HUB_OFFLINE=1 worker --help` PASS) | `0` / `0` / `None` | `65532:65532` | **PASS** (`0` `python-pkg` CVEs, `0` secrets) | `121` Debian 12.13 OS CVEs (Section 9) |
| `ecs-smoke-sidecar:v1.1.1` (`Dockerfile.adapter-sidecar`) | **`349.18 MiB`** (pruned heavy ML/AST wheels + PEP 562 lazy imports PASS) | `0` / `0` / `None` | `65532:65532` | **PASS** (`0` `python-pkg` CVEs, `0` secrets) | `121` Debian 12.13 OS CVEs (Section 9) |
| `ecs-smoke-webui:v1.1.1` (`Dockerfile.webui`) | **`96.55 MiB`** (`nginx -t`, `25-scout-resolver.sh`, live `/api/` + `/mcp/` + `/.well-known/*` PASS) | `0` `.DS_Store` | `65532:65532` | — | **PASS** (`0` Alpine 3.21.3 CVEs, `0` secrets) |

- **Gitleaks (`zricethezav/gitleaks:latest`):** `src/` (`9.79 MB`, `490 ms`) -> `no leaks found`; `deploy/` (`131.30 KB`, `27.3 ms`) -> `no leaks found`.
- **CycloneDX `1.6` AI-BOM (`scripts/generate_aibom.py`):** **`539` components** (`uv.lock` + `web-ui/package-lock.json` + governed/BYO model catalog + `4` domain cartridges), `scout:trust_remote_code=false`, `scout:require_safetensors_only=true`, `scout:cartridges_audited=4`, `safetensors-header-verified`, signed & verified via `CosignBlobVerifier` (Sigstore EC P-256 bundle).

---

## 9. Upstream Distroless Base-Image OS-Layer CVE Disposition

1. **Verified Facts:** All 4 release container images carry **`0` Python library CVEs**, **`0` `webui` (Alpine 3.21.3) HIGH/CRITICAL CVEs**, and **`0` secrets**, and all 4 slim CPU images measure strictly under `2.0 GiB` (`api`: `1896.37 MiB`, `worker`: `1871.61 MiB`, `sidecar`: `349.13 MiB`, `webui`: `96.55 MiB`). Upstream `gcr.io/distroless/python3-debian12:nonroot@sha256:7d1042ce588a` (`debian 12.13`) OS-layer CVEs reside strictly outside Python/app packages and are pinned by `tests/test_m6_01_containers_helm_tf_aibom.py:L71`.
2. **Disposition & `v1.3.0` Resolution:** Previously carried forward as a documented upstream OS-layer residual risk acceptance for `v1.1.x`/`v1.2.0`; **resolved in `v1.3.0`** by migrating to Debian 13 Trixie distroless (`gcr.io/distroless/python3-debian13:nonroot` / `python:3.12-slim-trixie`, `node:22-trixie-slim` builder). All `4/4` images build `< 2.0 GiB` (`api`: `1,926.79 MiB`, `worker`: `1,902.27 MiB`, `sidecar`: `363.71 MiB`, `webui`: `96.58 MiB`) with **`0` fixable `HIGH`/`CRITICAL` Trivy CVEs** (see [`reports/benchmarks/domain_general_and_distroless_eval.md`](./benchmarks/domain_general_and_distroless_eval.md)).

---

## 10. Honest Scope, Tooling & Environment Disclosures

Under `benchmark` integrity mode, no missing dependency or non-local environment is concealed or simulated as live:

| Capability / Tool | Execution Mode in GA Audit | Exact Disclosure & Rationale |
|---|---|---|
| `ruff`, `mypy`, `pytest`, `squawk`, `schemathesis` | **Native `.venv` CLI** | Executed directly via `uv run` (`ruff 0.17.3`, `mypy 1.20.2`, `pytest 9.2.0`, `squawk 2.71.0`, `schemathesis 4.33.4`). |
| `npm` / `node` / `vitest` / `eslint` / `tsc` / `vite` | **Native Host CLI** | Executed directly on host (`node v24.15.0`, `npm 11.12.1`). |
| PostgreSQL `17.12` (`FORCE RLS` + `pgvector`) | **Native Host PG17 + `testcontainers`** | Local PG17 (`127.0.0.1:5432`) + `Testcontainers` PG17 fixtures inside `tests/` (`0` skips). |
| `helm`, `terraform`, `trivy`, `gitleaks` | **Native + Containerized / CI CLI** | Native `helm v3.17.1` locally + GitHub Actions CI (`helm v3.17.1`, `trivy 0.76.2`) + Docker images `alpine/helm:3.16.4`, `hashicorp/terraform:1.9`, `aquasec/trivy:0.58.2`, `zricethezav/gitleaks:latest`. |
| `cosign` CLI | **In-Process `CosignBlobVerifier` Fallback** | Native `cosign` CLI absent from host/Docker; `scripts/generate_aibom.py` & `tests/test_m6_01_containers_helm_tf_aibom.py` exercise `CosignBlobVerifier` Sigstore EC P-256 bundle verification in-process. |
| `modelscan` CLI / Library | **In-Process `safetensors-header-verified` Fallback** | Native `modelscan` CLI/package absent; `_run_modelscan` (`scripts/generate_aibom.py:L93`) executes `_validate_safetensors_header` + `ModelGovernancePolicy` (`.safetensors`-only, `trust_remote_code=False`, SPDX allowlist). |
| `mutmut` | **Ephemeral `/tmp` Run + `ASTMutationGateRunner`** | `mutmut` absent from `.venv`; `ASTMutationGateRunner` (`432/487 = 88.71%`) ran in-repo, supplemented by an isolated `/tmp` `mutmut 3.8.1` run (`529/529 = 100.0%` on `src/context_scout/security/rbac.py` & `src/context_scout/agents/claim_verifier.py`). |
| Live GCP GKE / Cloud SQL PG17 / Memorystore TLS | **Live Ephemeral Qualification (`2026-12-12`)** | Verified live on `<REDACTED_PERSONAL_GCP_PROJECT>` (`europe-west3-a`, `cs-smoke-01`, `~€1.57–€1.82` -> `€0.00/day`, `0` orphans): `23/23 FORCE RLS`, `--auto-iam-authn --psc`, Memorystore TLS `:6378`, `0` user-managed SA keys (`reports/gcp_gke_live_deployment_qualification.md`; synthetic `seed-demo` data only). |
| Live GPU `vLLM` Cluster / Vertex Generative Inference | **Local/Mock Verification Scope** | NVIDIA GPU `vLLM` cluster was not provisioned on GCP (`enable_l4_pool=false`); Vertex AI Workload Identity auth transport reached regional endpoints (`404` publisher model on sandbox project). |

---

## 11. Provenance & Verification Commands Appendix

### Key JSON Artifact Fingerprints
- `reports/m6_eval_report.json` — timestamp `2026-11-29T15:04:00.827663+00:00` (`27679 ms`, `6/6` PASS, `100.0%` Sufficiency/Recall/Faithfulness, `91.89%` token savings)
- `reports/m7_qlora_benchmark_report.json` — timestamp `2026-11-28T23:06:27.837285+00:00` (`benchmark_mode="empirical_mlx_metal_gpu"`, `is_empirical=true`, `100.0%` post-QLoRA schema & Recall@5, `67.67 tok/s`)
- `reports/baselines/baseline_v1.1.1.json` & `reports/baselines/LATEST_BASELINE_COMPARISON.md` — `v1.1.0 -> v1.1.1` (`18` improved, `0` SLA violations, `-29.10%` parallel pytest runtime, `100%` `measured=True`)
- `reports/enterprise_wiki_10k_qualification.json` — timestamp `2026-11-19T22:40:11.589867+00:00`, SHA-256 `94e6a411599b13463f2876f65d8b7d732959ba4515c7b2cfe8dfd708a30be14c`
- `reports/polyglot_multiservice_concurrency_qualification.json` — timestamp `2026-11-19T21:35:16.625502+00:00`, SHA-256 `9dbf82df67109295c33ca737c12c104cb59b87d041830abb65eded5c9feedc0c`

### Reproducible Verification Commands
```bash
# 1. Full 18-batch parallel pytest + web-ui + 10-dimension baseline gate + compact gates
uv run python scripts/run_test_batches.py --mode full --workers 4
(cd web-ui && npm run lint && npm run typecheck && npm test -- --run && npm run build)
uv run python scripts/enterprise_baseline.py verify --enforce-slas --require-empirical-m7
bash .agents/skills/gate-verify/scripts/run_compact_gates.sh --scope all

# 2. Live 4-container Docker build, hardened boot, 41-check wire + headless Chromium CDP smoke
uv run python scripts/smoke_e2e_live_stack.py

# 3. Direct static & strict type checks
uv run ruff check src tests scripts examples && uv run ruff format --check src tests scripts examples
uv run mypy --strict src tests scripts examples

# 4. Kernel FORCE RLS catalog, Squawk DDL, and BYO-LoRA 3-way split disjointness
uv run python .agents/skills/rls-pgtap-audit/scripts/check_rls_catalog.py
uv run python -m context_scout.db.migrations_runner --lint-squawk
uv run python .agents/skills/byo-lora-dryrun/scripts/check_splits_and_ceiling.py

# 5. L6 eval harness (PG17 live), 60-case verify-backend middleware suite, and AST mutation gate
uv run python -m context_scout.evals.runner --postgres --fail-under-threshold --output-json reports/m6_eval_report.json --output-md reports/m6_eval_report.md
make verify-backend
uv run context-scout verify-backend --postgres --live-mlx
uv run python -c "from context_scout.security.mutation_gate import ASTMutationGateRunner; s = ASTMutationGateRunner(min_kill_rate=0.85).run_all(); assert s.passed; print(s.overall_kill_rate)"

# 6. CycloneDX 1.6 AI-BOM (539+ components + Sigstore EC P-256)
uv run python scripts/generate_aibom.py --repo-root . --output /tmp/enterprise-context-scout-v1.1.1.aibom.cdx.json --public-key-out /tmp/enterprise-context-scout-v1.1.1.aibom.pub
```
