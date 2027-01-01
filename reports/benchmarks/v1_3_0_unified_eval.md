# Unified `v1.3.0` Evaluation Report (AST Localization, Cross-Benchmark `768d` MRL, & `ERB-500 True-Tail Hybrid`)

- **Date:** `2026-12-28`
- **Base Commit:** `main` @ `9b5a36b3` (initial AST/Cross-Benchmark/`Pilot-100` runs from `e77e659a`; full `ERB-500 True-Tail Hybrid` added on `v1.3.0`)
- **Honesty & Scope Disclosure:**
  - Zero dataset-specific hacks, zero hardcoded repo/symbol priors, and zero finance/domain hardcoding in `src/`, `sql/`, or `web-ui/src/`.
  - `EnterpriseRAG-Bench` (`ERB`) results are on **`public-500` / `Pilot-100` (NOT a blind holdout)**. The `v1.2.0` `Dense-27B Token-Routed` single-pass baseline (`76.99%` raw / `75.18%` bias-adjusted, `Test-350`: `77.23%` / `75.42%`) and the **`v1.3.0` full `500/500` `True-Tail Hybrid` run (`79.40%` raw / `77.59%` bias-adjusted, `Test-350`: `80.50%` / `78.69%`)** use the identical frozen `Qwen/Qwen3.8-27B-FP8` reader + `Qwen/Qwen3.5-35B-A3B-GPTQ-Int4` `onyx_2stage` judge (`+1.81 pp` global bias, `+/- 3.54 pp` LOSO RMSE). Paired `True-Tail Hybrid` vs `Dense-27B Token-Routed` delta is **`+2.41 pp` (`95% CI [+0.09, +4.80] pp`, `p_non_pos = 0.0196`, `57W / 33L / 410T`)**.
  - `BRIGHT` uses the full official short-doc splits (`362/362` queries, `578,372` docs, `excluded_ids` masked per `arXiv:2407.12883` Table 2). `FRAMES-100` uses the semi-open `2,521`-doc pre-`2024-09-19` Wikipedia snapshot (`khoaguin/frames-wikipedia-2024-09-19`), not full 6M Wikipedia.
  - All Cross-Benchmark Suite unified retrieval runs use the **production `768d` MRL default** (`ScoutSettings.embedding_dimensions=768`, matching PG17 `halfvec(768)`), neutral `Qwen3-Embedding` & `Qwen3-Reranker` instructions, adaptive `robertson` `bm25s`, and `preserve_tail_after_k=25`.
  - Live PG17 `:54330` `MH-160` true-IDF BM25 was not re-queried in this non-interactive shell because `SCOUT_BENCH_DB_APP_URL` was unset; verified Domain-General Retrieval Suite live PG17 `:54330` results remain `nDCG@10 = 63.47`, `R@10 = 76.39%`, `R@20 = 90.00%`, `R@100 = 98.33%`, `0` ACL leaks.

---

## 1. Part 1 — Production AST Error Fix & Symbol / 1-Hop Ranker (`$0` Local)

### 1.1 Fixes Shipped
1. **`src/context_scout/ast_engine/extractor_types.py` (`inspect_tree_errors`):** Fixed nested error-skip bug where `if not node.has_error: continue` dropped child `ERROR`/`MISSING` nodes whose parent had `has_error=True` (verified parity vs. unpruned DFS across Python, TypeScript, and HCL `MISSING` and `UNEXPECTED '\0'` trees).
2. **`src/context_scout/ast_engine/symbol_ranker.py` (new, exported lazily in `ast_engine/__init__.py`):** Reusable, domain-general intra-file & 1-hop `CALLS`/`USES_TYPE`/`INHERITS` ranker wired into `code_repo_mcp.lookup_ast_symbol`, `graph1_phase_a_retrieval.py`, and `scripts/cross_bench/run_swebench_loc.py`:
   - Eliminates the `run_swebench_loc.py` `+5.5 * def_idf` unranked-file scoring inversion (anchors exact definition IDF by enclosing file rank).
   - Removes `line_matches[:16]` truncation and `if sym["symbol_id"] in func_scores` gate.
   - True asymptotic BM25 line-hit saturation (`7.5 * raw / (raw + 12.0)`) and hub-bounded 1-hop graph propagation (`<= 3.5` / `0.22 * max_seed`).
   - Class header/docstring lines distribute across enclosed methods (no `__init__` hijack); executable class-body lines route to `__init__` (`0.40x`).
   - Propagates exact `class` definition IDF (`0.55x`) onto enclosed methods.
   - Preserves dunder (`__str__`, `__iter__`, etc.) and verbatim case-sensitive 1–2 char identifier signals (`DateFormat.Y` vs. `y`).
   - Per-file diversity damping past top-2 symbols per file (`max_per_file_undamped=2`, decay `1 / (1 + 0.85 * excess^1.35)`).
   - Generic dotted-module → file-path resolution (`resolve_dotted_module_paths`).
3. **Additional `SEV-1` cleanups closed with regression tests:**
   - `src/context_scout/whole_doc/live_service.py` (`_resolve_bm25s_dir`): rejects NUL bytes and symlinked `doc_ids.json` on `override`.
   - `tests/test_pr_b_quorum_fts_and_mlx_qwen_reranker.py`: clears `SCOUT_RERANKER_{MODEL_ID,PROVIDER,ENDPOINT_URL}` via `monkeypatch.delenv`.
   - `scripts/ci_pytest_shard.py`: registered `tests/test_ast_error_and_symbol_ranker.py`.

### 1.2 `SWE-bench Verified` Localization (`100q`, `seed=42`, `$0` Local)

| Metric | Cross-Benchmark Baseline | AST Ranker Step 1 | BM25 Sat + Hub Cap | **AST Ranker Final** | Delta vs. Baseline |
| --- | ---: | ---: | ---: | ---: | ---: |
| File `R@5` | `70.33%` | `70.33%` | `70.33%` | **`70.33%`** | `0.00 pp` |
| File `R@10` | `80.17%` | `80.17%` | `80.17%` | **`80.17%`** | `0.00 pp` |
| File `MRR` | `0.5804` | `0.5805` | `0.5805` | **`0.5805`** | `+0.0001` |
| AST Func `R@5` | `29.24%` | `28.41%` | `37.25%` | **`38.79%`** | **`+9.55 pp`** |
| AST Func `R@10` | `37.00%` | `35.55%` | `41.28%` | **`44.51%`** | **`+7.51 pp`** |
| AST Func `any@5` (`95%` Wilson CI) | `33/96` (`34.4% [25.6%, 44.3%]`) | `32/96` | `42/96` | **`44/96` (`45.8% [36.2%, 55.8%]`)** | **`+11` issues** |
| AST Func `any@10` (`95%` Wilson CI) | `42/96` (`43.8% [34.3%, 53.7%]`) | `40/96` | `47/96` | **`51/96` (`53.1% [43.2%, 62.8%]`)** | **`+9` issues** |
| AST Func `MRR` | `0.2293` | `0.2650` | `0.3324` | **`0.3484`** | **`+0.1190` (`+51.9%` rel)** |

Per-repo `Func R@10` (`Baseline → Final`): `django` (`n=43`) `46.5% → 50.0%` (`R@5`: `39.0% → 44.8%`), `sympy` (`n=12`) `16.7% → 35.0%`, `sphinx` (`n=8`) `20.8% → 30.2%`, `scikit-learn` (`n=7`) `45.1% → 51.1%`, `astropy` (`n=5`) `40.0% → 50.0%`, `xarray` (`n=4`) `50.0% → 91.7%`, `seaborn` (`n=2`) `50.0% → 75.0%`, `flask` (`n=1`) `0.0% → 100.0%`, `matplotlib` (`n=7`) `35.7% → 31.0%`, `pylint` (`n=2`) `50.0% → 0.0%`, `pytest` (`n=4`) `5.0% → 5.0%`, `requests` (`n=1`) `0.0% → 0.0%`.

*(Honest gap note: zero-LLM `Func R@10` reached `44.51%`, short of `58–68%`. Because `81/96` gold functions reside in top-10 retrieved files, closing the remaining gap without dataset heuristics likely requires a semantic/neural code reranker over candidate method bodies.)*

---

## 2. Part 2 — Unified `v1.3.0` Cross-Benchmark `768d` MRL & `ERB Pilot-100` Evaluations

### 2.1 Hardware & Precision Disclosure
- **Embeddings (`embed768`):** `Qwen/Qwen3-Embedding-0.6B` (`bf16` SDPA, neutral instruction, **`768d` MRL** truncated + L2-renormalized).
- **Rerankers (`rerank_gen`):** `Qwen/Qwen3-Reranker-0.6B` (`top-100`) and `Qwen/Qwen3-Reranker-4B` (`top-40`) via pure PyTorch SDPA (`bf16`, last-token `lm_head`, neutral instruction) on `NVIDIA A100-SXM4-80GB`.
- **Reader (`ERB Pilot-100`):** `Qwen/Qwen3.8-27B-FP8` (`vLLM`, FlashAttention-2, `NVIDIA A100-SXM4-80GB`), true 3-way `Dense-27B Token-Routed` `<think>` router (`single_no_think` `6144`, `light_md_think` `8192`, `heavy_54k` `6144`, all `repetition_penalty=1.05`), Fix A non-destructive Round-2 tail append (`preserve_k=25, append_max=5`).
- **Judge (`ERB Pilot-100`):** `Qwen/Qwen3.5-35B-A3B-GPTQ-Int4` (exact frozen `onyx_2stage` rubric, `correct * completeness`, citation stripping, `enable_thinking=False` on **judge only**, `max_tokens=512`).

### 2.2 External Cross-Benchmark Suite — Unified `v1.3.0` (`768d` MRL) vs. Baseline

| Benchmark | Split & Pool | `bm25s` Adaptive (`robertson`) | Dense `gen768` (Neutral) | Hybrid RRF (`768d`) | Post-Cascade `2m_t25` (`0.6B+4B`, `tail=25`) | Cross-Benchmark Baseline (`wp768` + `lucene` + `wp` rr) |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| **`BRIGHT biology`** | `103q`, `57,359` docs | `nDCG@10 = 18.22` | `12.62` (`+0.68`) | `17.02` (`R@100 = 51.28%`) | **`nDCG@10 = 23.39`**, **`R@10 = 26.64%`**, **`R@100 = 51.28%`**, **`MRR = 0.3339`** | `20.15` (`R@10 = 24.40%`, `R@100 = 41.26%`) |
| **`BRIGHT stackoverflow`** | `117q`, `107,081` docs | `18.16` | `12.60` (`+0.13`) | **`24.82`** (`R@100 = 54.52%`) | **`nDCG@10 = 22.05`**, **`R@10 = 29.89%`**, `R@100 = 54.52%`, **`MRR = 0.2481`** | `19.52` *(RRF `21.58`)* (`R@10 = 25.05%`) |
| **`BRIGHT leetcode`** | `142q`, `413,932` docs | `26.06` | `25.21` (`+0.99`) | `27.12` (`R@100 = 62.99%`) | **`nDCG@10 = 36.44`**, **`R@10 = 47.58%`**, **`R@100 = 62.99%`**, **`MRR = 0.4140`** | `35.94` (`R@10 = 45.55%`, `R@100 = 60.53%`) |
| **`FRAMES-100`** | `100q`, `2,521`-doc snap | `68.98` | `80.02` (`+1.30`) | `78.17` (`R@100 = 97.50%`) | **`nDCG@10 = 90.71`**, `R@10 = 91.06%`, `R@25 = 93.13%`, **`R@100 = 97.50%`**, `all@25 = 84/100`, **`MRR = 0.9758`** | `91.72` *(3-model incl. `8B`)* (`R@100 = 95.42%`, `all@25 = 81/100`) |
| **`MultiHopRAG MH-160`** | `120` gold, `609` docs | `70.22` | `65.81` (`+1.27`) | `69.33` (`R@100 = 99.58%`) | **`nDCG@10 = 76.88`**, `R@10 = 83.89%`, **`R@20 = 97.15%`**, `R@100 = 99.58%`, `all@25 = 112/120`, `MRR = 0.8740` | `78.16` *(2-model + PG lex)* / `81.15` *(4-model incl. `BGE-M3` + `8B`)* |

*(Note: `BRIGHT leetcode` `36.44` exceeds `arXiv:2407.12883` Table 2 BM25 `24.4`, Qwen `7B` `25.5`, GritLM `7B` `29.9`, and Voyage `30.6`. On `BRIGHT stackoverflow`, neutral reranking improved post-rerank `+2.53` [`19.52 → 22.05`] over Cross-Benchmark Baseline, though pre-rerank hybrid RRF remained higher [`24.82`], showing reranking still carries a mild penalty on Q&A-style queries.)*

### 2.3 `ERB Pilot-100` (`n=100`, public-500 subset, NOT blind) — Fix A + Fix B vs. `Dense-27B Token-Routed`
- **Root-cause bug caught & fixed in local worker before Pilot-100:** Passing `chat_template_kwargs={"enable_thinking": False}` to `transformers`'s `tok.apply_chat_template(...)` was silently ignored via `**kwargs` (production `src/context_scout/whole_doc/verify.py:211` and `official_bench_exporter.py:614` were already passing `enable_thinking=False` directly). Added a fail-closed assertion (`"</think>" in rendered`) on Qwen tokenizers.
- **5-query smoke check (`Gemma-4-26B` `onyx_2stage` judge):** **`51.07%`** vs. `Dense-27B Token-Routed` `38.57%` (`+12.50 pp`; `qst_0445` `heavy_54k`: `0.0% → 62.5%`).
- **Paired `ERB Pilot-100` (`n=100`, `Qwen/Qwen3.5-35B-A3B-GPTQ-Int4` `onyx_2stage`, `10,000` bootstrap resamples):**
  - `parse_ok = 99/100`; routes: `single_no_think = 64`, `light_md_think = 5`, `heavy_54k = 31`
  - **Retrieval recall (Fix A non-destructive append past rank 25):** `R1 = 90.26% → R2 = 91.13%` (`+0.87 pp`, zero eviction)
  - **Score:** `Dense-27B Token-Routed = 73.42%` → **`Round-2 Lexical Gap Ablation = 74.75%`** (**`delta = +1.33 pp`, `95% CI [-7.27, +9.78]`, `16W / 17L / 67T`, `p_non_pos = 0.3825`**)
  - **Comparison vs. prior `2-Stage 54k Map-Reduce Ablation` collapse (`-10.96 pp`):** `project_related` (`n=8`): `28.20% → 43.07%` (`+14.87 pp`); `high_level` (`n=2`): `50.00% → 100.00%` (`+50.00 pp`); `info_not_found` (`n=4`): `100.00% → 100.00%`; `semantic` (`n=25`): `70.33% → 74.00%` (`+3.67 pp`); `basic` (`n=35`): `77.76% → 77.29%` (`-0.48 pp`); `constrained` (`n=6`): `81.01% → 66.67%` (`-14.34 pp`); `conflicting_info` (`n=4`): `62.50% → 50.00%` (`-12.50 pp`).
  - **Decision:** Reversed the Domain-General Retrieval Suite regression (`-10.96 → +1.33 pp` swing) with positive point estimate, though CI crosses `0` at `n=100`. Followed by the full `500/500` `True-Tail Hybrid` evaluation below (Section 2.4).

### 2.4 Full `ERB-500 True-Tail Hybrid` (`n=500`, `public-500`, NOT blind) vs. `Dense-27B Token-Routed` Baseline
- **Setup:** `NVIDIA A100-SXM4-80GB` (`85.1 GB` VRAM), `B1_deep_logit[:25] + B0_views_tail[25:100]` true `preserve_tail_after_k=25` pool (`erb_true_tail_500q.jsonl.gz`), full production hydration (`select_round2_nondestructive`), and `force_close_evidence`/`force_close_think` recovery (`src/context_scout/whole_doc/packing.py`). Combines **`228` bit-identical reused `Dense-27B Token-Routed` `single_15` rows** + **`272` freshly executed `True-Tail Hybrid` GPU rows** on the same reader (`Qwen/Qwen3.8-27B-FP8`) and frozen judge (`Qwen/Qwen3.5-35B-A3B-GPTQ-Int4`, `onyx_2stage`, `+1.81 pp` bias, `+/- 3.54 pp` LOSO RMSE).
- **Headline Scores (`n=500`, `10,000` paired bootstrap resamples):**
  - **All-500 (`n=500`):** **`79.40%` raw** (`79.3997%`, `#22/51`) / **`77.59%` bias-adjusted** (`77.5897%`, `#23/51`; `+/- 3.54 pp` LOSO RMSE interval `[74.05%, 81.13%]`, `#27/51` to `#18/51`) vs. `v1.2.0` `Dense-27B Token-Routed` `76.99%` raw / `75.18%` adj (**`+2.41 pp`, `95% CI [+0.09, +4.80] pp`, `57W / 33L / 410T`, `p_non_pos = 0.0196`**). Also `+1.17 pp` over interim `Selective-R2` (`78.23%` / `76.42%`, `95% CI [-1.50, +3.78] pp`, `59W / 54L / 387T`, `p_non_pos = 0.1926`).
  - `correctness = 83.40%` (vs `81.80%`), `completeness = 86.20%` (vs `84.53%`), `micro_cited_recall = 79.89%` (`592/741`), `macro_cited_recall = 87.80%` (`n=470`), `mean_cited = 3.07`, `R1 = 91.32% -> R2 = 91.41%`.
  - **`Test-350` subset (`n=350`, public, not blind):** **`80.50%` raw / `78.69%` adj** (vs `Dense-27B Token-Routed` `77.23%` / `75.42%`, **`+3.27 pp`**; `corr = 84.57%`, `comp = 87.44%`, `micro = 79.61%` [`410/515`], `macro = 87.94%` [`n=329`], `mean_cited = 3.16`, `R1 = 91.25% -> R2 = 91.33%`).
  - **`Dev-150` subset (`n=150`):** `76.84%` raw / `75.03%` adj (vs `Dense-27B Token-Routed` `76.44%`, `+0.40 pp`; `corr = 80.67%`, `comp = 83.31%`, `micro = 80.53%` [`182/226`], `macro = 87.48%` [`n=141`], `mean_cited = 2.87`, `R1 = 91.50% -> R2 = 91.58%`).
  - **Parse errors & recovery (`parse_errors = 0/500`, `empty_answers = 0/500`):** `none = 493`, `force_close_evidence = 5`, `force_close_think = 2`.
  - **Independent audit note — `7/500` `<think>` XML-tag leaks:** Seven `light_md_think` rows (`qst_0060`, `qst_0072`, `qst_0160`, `qst_0253`, `qst_0325`, `qst_0326`, `qst_0332`) contained `<evidence>...</evidence>` and `<answer>` tags leaked from `<think>` reasoning prose (`4` also contain `</think>`) because `parse_synthesis_response` did not skip past `</think>` before regex-matching `<answer>`. Fixed in `src/context_scout/whole_doc/packing.py` with a permanent regression test; the frozen exported JSONL retains exact judged parity (`sha256=497de7d5...`).
- **By Route (`True-Tail Hybrid` vs. `Dense-27B Token-Routed`):** `single_no_think` (`n=336`): `78.71% -> 81.12%` (`+2.40 pp`); `light_md_think` (`n=25`): `79.00% -> 89.43%` (`+10.43 pp`); `heavy_54k` (`n=139`): `72.47% -> 73.45%` (`+0.98 pp`).
- **Per-Category Breakdown (`True-Tail Hybrid` vs. `Dense-27B Token-Routed`):**

| Category | `n` | `Dense-27B Token-Routed` Raw | `True-Tail Hybrid` Raw | Delta | Correctness | Completeness | Micro Cited | Macro Cited | Mean Cited |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `basic` | `175` | `87.44%` | **`89.54%`** | `+2.10 pp` | `91.43%` | `91.86%` | `96.00%` | `96.00%` | `1.70` |
| `completeness` | `20` | `39.23%` | **`46.24%`** | `+7.01 pp` | `55.00%` | `67.44%` | `50.77%` | `56.46%` | `8.55` |
| `conflicting_info` | `20` | `81.42%` | **`84.56%`** | `+3.14 pp` | `95.00%` | `85.18%` | `71.79%` | `72.50%` | `1.85` |
| `constrained` | `30` | `78.30%` | **`85.03%`** | `+6.73 pp` | `90.00%` | `90.74%` | `95.35%` | `95.00%` | `2.87` |
| `high_level` | `10` | `80.00%` | **`80.00%`** | `+0.00 pp` | `80.00%` | `100.00%` | `—` | `—` | `12.20` |
| `info_not_found` | `20` | `100.00%` | **`95.00%`** | `-5.00 pp` | `95.00%` | `95.00%` | `—` | `—` | `4.85` |
| `intra_document_reasoning` | `40` | `92.92%` | **`95.06%`** | `+2.14 pp` | `97.50%` | `96.31%` | `97.50%` | `97.50%` | `0.97` |
| `miscellaneous` | `20` | `90.00%` | **`90.00%`** | `+0.00 pp` | `95.00%` | `92.50%` | `100.00%` | `100.00%` | `1.10` |
| `project_related` | `40` | `34.49%` | **`46.28%`** | `+11.78 pp` | `57.50%` | `75.69%` | `78.11%` | `83.42%` | `8.38` |
| `semantic` | `125` | `69.88%` | **`69.68%`** | `-0.20 pp` | `73.60%` | `76.97%` | `78.40%` | `78.40%` | `2.64` |
| **ALL-500** | **`500`** | **`76.99%`** | **`79.40%`** | **`+2.41 pp`** | **`83.40%`** | **`86.20%`** | **`79.89%`** | **`87.80%`** | **`3.07`** |

*(Supersedes the interim `Selective-R2` `78.23%` / `76.42%` run above; `True-Tail Hybrid` fixes the tail pool, restores `semantic` from `-3.89 pp` to `-0.20 pp`, raises `completeness` `+7.01 pp`, eliminates all `6` parse errors, and clears `p_non_pos = 0.0196`.)*

---

## 3. SHA-256 Artifact Manifest (Local Evaluation Cache)

| Artifact | SHA-256 |
| --- | --- |
| `swebench_loc_100.jsonl` (Cross-Benchmark baseline) | `d4bb45ba67f8ca3f11414e63736acf37f7ecb201824efd02411b6ab38d51eaf7` |
| `swebench_loc_100_u2c.jsonl` (AST Ranker final) | `fb006a44f3c7fc21c3887a00cca11d365a5eca6678a97a0528d2228a4f4f51d2` |
| `mh160_dense_gen768.jsonl.gz` | `4b45b5764da538eebc3a6a0adf67c5ebb5f58baf9169b4a33fe7e6bbdb65e4a8` |
| `frames_dense_gen768.jsonl.gz` | `cfc552991f245ea4669d25e2ab2218edce4b8ea28657a400c2dcf2e333a0a7ff` |
| `bright_biology_dense_gen768.jsonl.gz` | `9947ab78e65fc1331def795f175ccaee66741293a898a774d8dea449db63c277` |
| `bright_stackoverflow_dense_gen768.jsonl.gz` | `629f0b1493fb9fe77326139c7a89bc77491d37e2b9ae903b4d6b2fc318d64516` |
| `bright_leetcode_dense_gen768.jsonl.gz` | `f7d7d34d21fbfea75cbc515bb088bdcb1ad78c9e56658d8791f9edeb3a76efcc` |
| `c4_u2_pairs_pool.jsonl.gz` | `7bc136649b54bf1bb43e5402184c0917df7da822f38fdc8936d248267679f416` |
| `c4_rr_gen_q06.jsonl.gz` | `519f06a899f6298b142eb6328cbb9190c93a26c16bb747beb664f8a173c61343` |
| `c4_rr_gen_q4b.jsonl.gz` | `7698e851d1a1985f9e9a44e359649eade0bfd27159489d1c7fa548ab22a9192e` |
| `smoke5_v2_ans.jsonl.gz` | `aa13e598eca7abdfb31084d466d967472459c47843d219d87f07a239d3eb8301` |
| `smoke5_v2_judged.jsonl.gz` | `a375c088e5219938b0b319490e22e56ea6dfbc22ba325f440d4332f5158f45e6` |
| `pilot100_u2r2_ans.jsonl.gz` | `a35bc5f42851f68b6b4b720b772812df58f8eb9a48697242a6a207d8a7e9993f` |
| `pilot100_u2r2_judged.jsonl.gz` | `f199c0eddc8210d687fab8018faa0b18ffb640b1bf2964dba062fc4dbfc0b3c0` |
| `erb_true_tail_500q.jsonl.gz` | `886568277fa082a0a85cbad532b5a3de6e823a56dbdfd3ac735c6ffdc05cc943` |
| `erb500_true_tail_v2_ans.jsonl.gz` | `97b4c42cbb3c89c2ec77722d9c14ed74d509b952ec00ac88f0b98685f91e38b8` |
| `erb500_true_tail_v2_judged.jsonl.gz` | `f0cf0e3454423d1a8f6f061459ba56198e92ddd544134c67a059206b70c7d99d` |
| `answers_enterprise_context_scout_true_tail_v2.jsonl` | `497de7d5a3642196fc257d88ccdea29e224c13f1593bd46c947cbecf76574d06` |
| `erb500_true_tail_v2_summary.json` | `97faf3b63a11088d7549508d11ad18965210703e2468b738db5046a37e86987d` |
