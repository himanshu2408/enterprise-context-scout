# Enterprise Context Scout — Benchmarks & Engineering Log (`v1.3.0`)

Every result below comes from reproducible local or single-GPU runs against real public corpora with zero dataset-specific hacks, zero hardcoded domain priors, and zero cloud API spend. All `v1.3.0` retrieval runs use the **default `768d` MRL** embedding space (`Qwen/Qwen3-Embedding-0.6B`, Apache-2.0, matching PG17 `halfvec(768)`), adaptive `robertson` `bm25s`, and neutral reranker instructions.

- **Detailed `v1.3.0` artifact & SHA-256 manifest:** [`reports/benchmarks/v1_3_0_unified_eval.md`](../reports/benchmarks/v1_3_0_unified_eval.md)
- **Live GKE deployment qualification:** [`reports/gcp_gke_live_deployment_qualification.md`](../reports/gcp_gke_live_deployment_qualification.md)
- **Distroless Debian 13 & domain-general eval:** [`reports/benchmarks/domain_general_and_distroless_eval.md`](../reports/benchmarks/domain_general_and_distroless_eval.md)
- **Release scorecard (`L1`–`L12`):** [`reports/v1_ga_release_scorecard.md`](../reports/v1_ga_release_scorecard.md)

---

## 1. Unified `v1.3.0` External & Scale Benchmark Matrix

| Benchmark | Split, Pool & Hardware | Metric Highlights | Scope & Honesty Disclosure | Artifact |
| :--- | :--- | :--- | :--- | :--- |
| **`EnterpriseRAG-Bench`** | `511,962` docs (`public-500` **NOT blind**); `B1[:25] + B0_tail[25:100]` pool (`228` reused `Dense-27B Token-Routed` `single_15` + `272` GPU), `Qwen/Qwen3.8-27B-FP8` reader + `Qwen/Qwen3.5-35B-A3B-GPTQ-Int4` `onyx_2stage` judge | **`v1.3.0` `True-Tail Hybrid` `500q`: `79.40%` raw / `77.59%` adj** (`+/- 3.54 pp` LOSO RMSE; `Test-350`: `80.50%` / `78.69%`; **`+2.41 pp`**, `57W/33L/410T`, `95% CI [+0.09, +4.80] pp`, `p_non_pos=0.0196`, `0/500` parse errors) vs. `v1.2.0` `Dense-27B Token-Routed`: `76.99%` / `75.18%` | `public-500` **NOT blind**; `7` `light_md_think` rows leaked `<think>` XML tags (parser fixed in `packing.py`) | [`v1_3_0_unified_eval.md`](../reports/benchmarks/v1_3_0_unified_eval.md), [`erb_512k_layer_b.md`](../reports/benchmarks/erb_512k_layer_b.md) |
| **`SWE-bench Verified`** | `100q` (`seed=42`), **`$0` zero-LLM local** Zoekt + Tree-Sitter AST + 1-hop `CALLS`/`USES_TYPE`/`INHERITS` ranker | **File:** `R@5 = 70.33%`, `R@10 = 80.17%`, `MRR = 0.5805`. **AST Func:** **`R@5 = 38.79%`** (`+9.55 pp`), **`R@10 = 44.51%`** (`+7.51 pp`), **`any@10 = 53.1%`** (`51/96`), **`MRR = 0.3484`** (`+51.9%` rel) | Zero neural code reranker; `81/96` gold functions live inside top-10 retrieved files | [`v1_3_0_unified_eval.md`](../reports/benchmarks/v1_3_0_unified_eval.md) |
| **`BRIGHT`** | `362q` official short-doc splits (`578,372` docs, `excluded_ids` masked); unified `768d` MRL + adaptive `robertson` `bm25s` + neutral `0.6B+4B` cascade (`2m_t25`) | **`biology`: `nDCG@10 = 23.39`** (`+3.24`); **`stackoverflow`: `22.05`** (`+2.53`, pre-rerank RRF `24.82`); **`leetcode`: `36.44`** (`+0.50`) | Post-rerank beats Cross-Benchmark Baseline on all 3 splits; on Q&A-style `stackoverflow`, pre-rerank hybrid RRF (`24.82`) stayed ahead of neutral reranking | [`v1_3_0_unified_eval.md`](../reports/benchmarks/v1_3_0_unified_eval.md) |
| **`FRAMES-100`** | `100q`, `2,521`-doc pre-`2024-09-19` Wikipedia snap (`khoaguin/frames-wikipedia-2024-09-19`); `768d` MRL `2m_t25` | **`nDCG@10 = 90.71`**, `R@10 = 91.06%`, `R@25 = 93.13%`, **`R@100 = 97.50%`**, `all@25 = 84/100`, **`MRR = 0.9758`** | Semi-open pre-`2024-09-19` snapshot, not full 6M Wikipedia | [`v1_3_0_unified_eval.md`](../reports/benchmarks/v1_3_0_unified_eval.md) |
| **`MultiHopRAG` (`MH-160`)** | `120` gold / `609` docs; `768d` MRL `2m_t25` | **`nDCG@10 = 76.88`**, `R@10 = 83.89%`, **`R@20 = 97.15%`**, `R@100 = 99.58%`, `all@25 = 112/120`, `MRR = 0.8740`. Live PG17 `:54330` true-IDF BM25: `R@10 = 76.39%`, `0` ACL leaks | Live PG17 `:54330` numbers verified in Domain-General Retrieval Suite (not re-queried when `SCOUT_BENCH_DB_APP_URL` is unset) | [`v1_3_0_unified_eval.md`](../reports/benchmarks/v1_3_0_unified_eval.md), [`multihop_rag.md`](../reports/benchmarks/multihop_rag.md) |

---

## 2. Five Key Engineering Failure-Mode Lessons

1. **`2-Stage 54k Map-Reduce Ablation` `NO-GO` (-10.96 pp collapse -> +2.41 pp statistically significant on `500/500`):**
   Destructive Round-2 replacement inside the `54k`-token reader budget evicted valid Round-1 evidence and collapsed `ERB Pilot-100` by **`-10.96 pp`**. Combining `B1[:25] + B0_tail[25:100]`, **`select_round2_nondestructive`** (single-doc `top-15`; multi-doc `preserve_k=25, append_max=5`), and **`force_close` continuation recovery** eliminated all `6` parse errors and lifted All-500 to **`79.40%` raw / `77.59%` adj** (`+2.41 pp`, `95% CI [+0.09, +4.80] pp`, `p_non_pos=0.0196`, `57W/33L/410T`; `R1 91.32% -> R2 91.41%`).
2. **Silent `enable_thinking=False` drop via `chat_template_kwargs`:**
   Passing `chat_template_kwargs={"enable_thinking": False}` to `transformers`'s `tok.apply_chat_template(...)` was silently absorbed by `**kwargs`, leaking `<think>` tokens into judge prompts. Passing `enable_thinking=False` directly plus a fail-closed assertion (`"</think>" in rendered`) on Qwen tokenizers eliminated the silent bug.
3. **Unranked-file AST `+5.5 * def_idf` inversion & nested error pruning:**
   In zero-LLM `SWE-bench` localization, boosting exact definition IDF unconditionally let low-ranked files outscore symbols inside the top-1 file, while `if not node.has_error: continue` pruned child `ERROR`/`MISSING` nodes inside broken parent subtrees. Anchoring symbol scores by enclosing file rank, adding asymptotic BM25 line-hit saturation, hub-bounding 1-hop graph propagation, and fixing unpruned error inspection lifted **AST Func `R@5` `+9.55 pp`**, **`R@10` `+7.51 pp`**, and **`MRR` `+51.9%` relative**.
4. **Prose `rsLoRA` OOD regression (quarantined to `lora=none`):**
   While code-pointer `rsLoRA` reached `98.3%–100%` JSON schema validity, a 54-row prose `rsLoRA`+DPO adapter regressed out-of-domain `MultiHopRAG` by **`-10.00 pp`** (`80.63% -> 70.63%`). Prose and documentation synthesis stay on base open-weights (`lora=none`) until an adapter passes a disjoint multi-corpus gate.
5. **Embedding dimension drift when `SCOUT_EMBEDDING_DIMENSIONS` is unset:**
   Clean CI containers (no `.env`) bypassed `cfg.embedding_dimensions` (`768`) and loaded `Qwen/Qwen3-Embedding-0.6B` at native `1024d`, colliding with PG17 `halfvec(768)` fixtures across 24 shards. `embedder.py` now uses `cfg.embedding_dimensions` whenever `model_id is None` (or `settings.embedding_dimensions` is explicitly set) while preserving native `1024d` for explicit `model_id` calls without `dimensions`.

---

## 3. Verification & Supply-Chain Baseline (`v1.3.0`)

- **Database Kernel Security:** `30/30` PostgreSQL 17 tables enforce `tenant_id UUID NOT NULL`, `ENABLE` + `FORCE ROW LEVEL SECURITY` under `NOBYPASSRLS` (single Alembic bootstrap path `0001`–`0039`, including `whole_documents`).
- **Container Footprint & CVEs:** All `4/4` production images (`api`, `worker`, `sidecar`, `webui`) migrated to Debian 13 Trixie distroless (`< 2.0 GiB`, **`0` fixable `HIGH`/`CRITICAL` Trivy CVEs**).
- **Test Suites:** `138` `pytest` modules + `12` `vitest` files (`0` React `act(...)` / jsdom stderr warnings, zero-skip release gates).
- **OWASP Agentic Coverage:** `21/21` checks verified across `ASI01`–`ASI10` (see [`reports/v1_ga_release_scorecard.md`](../reports/v1_ga_release_scorecard.md)).
