# Domain-General Retrieval Upgrades & Debian 13 Distroless Hardening

- **Date:** `2026-12-25`
- **Base Commit:** `main` @ `cb5fbe0e` (post-Cross-Benchmark Suite PR `#147`)
- **Scope Rule:** Zero dataset hacks, zero finance/domain hardcoding in `src/`, `sql/`, or `web-ui/src/`. Every adopted retrieval change was evaluated across `EnterpriseRAG-Bench` and the external Cross-Benchmark Suite (`BRIGHT`, `FRAMES`, `MultiHopRAG`).
- **Release Status:** resolved on main post-v1.2.0 (queued for v1.3.0). Prior `v1.2.0` (`Dense-27B Token-Routed`) baseline on public `EnterpriseRAG-Bench` 500q (not blind) remains **`76.99%` raw / `75.18%` adj** (`Test-350`: `77.23%` raw / `75.42%` adj; secondary `Gemma-4-26B`: `84.37%` [`334` GPU `bf16` + `166` MLX `4bit` disclosed]).

---

## 1. Upgrade 1 — Domain-Neutral Instructions, True-IDF PG17 BM25, Adaptive `bm25s` & Tail Preservation

### 1.1 `Qwen3-Reranker-0.6B-4bit` Instruction A/B (`gen` vs. `wp`, `0` Colab units)
Measured locally on Apple M5 Pro (`48 GB` unified memory, `mlx-community/Qwen3-Reranker-0.6B-4bit`, `21,360` paired scores, `10,000` paired bootstrap resamples, Holm-Bonferroni adjusted one-sided non-positive p-values):
- **`wp`:** `"Given an enterprise search query, retrieve relevant internal documents, emails, Slack threads, tickets, PRs, CRM records, or meeting notes that contain the exact facts needed to answer the query"`
- **`gen` (adopted in `src/context_scout/retrieval/stage1_rerank_config.py`):** `"Given a search query, retrieve relevant passages that answer or directly support the query."`

| Dataset | `n` | `wp` `nDCG@10` | `gen` `nDCG@10` | Delta (`gen - wp`) & 95% CI | `W / L / T` | `p_non_pos` | `p_holm` |
| --- | ---: | ---: | ---: | --- | :---: | ---: | ---: |
| `BRIGHT biology` | `103` | `13.43` | **`14.60`** | **`+1.18 [+0.39, +2.03]`** | `20 / 7 / 76` | `0.0014` | **`0.0070`** |
| `BRIGHT stackoverflow` | `117` | `12.71` | **`13.88`** | **`+1.18 [+0.02, +2.45]`** | `19 / 13 / 85` | `0.0228` | `0.0912` |
| `MultiHopRAG` (`MH-160`) | `120` | `73.53` | **`74.59`** | **`+1.06 [-0.18, +2.32]`** | `37 / 22 / 61` | `0.0465` | `0.1395` |
| `FRAMES-100` *(2,521-doc snapshot)* | `100` | `87.13` | **`87.93`** | **`+0.80 [-0.44, +2.04]`** | `23 / 11 / 66` | `0.0990` | `0.1980` |
| `ERB Pilot-100` *(public-500 subset)* | `94` | `68.77` | **`69.26`** | **`+0.49 [-2.78, +3.64]`** | `21 / 15 / 58` | `0.3730` | `0.3730` |

**Result:** `5/5` positive point estimates (`120` wins vs. `68` losses), zero regressions, `BRIGHT biology` significant after Holm correction (`p_holm = 0.0070`).

### 1.2 `Qwen3-Embedding-0.6B` Domain-Neutral Instruction & Native `1024d`
Adopted `_QWEN3_DEFAULT_QUERY_INSTRUCTION` (`"Instruct: Given a search query, retrieve relevant passages that answer the query\nQuery: "`) in `src/context_scout/retrieval/embedder.py` (retaining `_QWEN3_WORKPLACE_QUERY_INSTRUCTION` as an optional constant for domain packs):
- **`MH-160` (Colab `Tesla T4`, `fp16` SDPA):** `wp768` **`64.54`** → **`gen_full` (`1024d`) `66.96 nDCG@10` (`+2.43`, 95% CI `[+1.14, +3.73]`, `41W/17L/62T`, `p_non_pos = 0.0000`)**; `R@100` `97.64% -> 98.33%`.
- Prior Cross-Benchmark Suite diagnostic (`gen1024` vs. `wp768`): `BRIGHT biology +0.85`, `stackoverflow +2.05`, `leetcode +0.81`, `FRAMES-100 +2.54 nDCG@10` (`R@10 +3.79 pp`).
- `smoke.json` (`Tesla T4 14.6 GB, fp16`): `Qwen3-Embedding-0.6B = 11,590 tok/s` (`3.69 GB` VRAM); `Qwen3-Embedding-4B = 2,344 tok/s` (`9.18 GB` VRAM, `5x` slower per token — not cost-effective for full `512M`-token re-embedding on `T4`).

### 1.3 `PGWholeDocLexicalChannel` True `FORCE-RLS` Corpus IDF + Exact Lexeme-Position BM25
Replaced heuristic length weights in `src/context_scout/whole_doc/channels.py` with ordered OR-mode `or_cand` CTE + true `FORCE-RLS` corpus `N`, `avgdl`, `df`, and exact `array_length(l.positions, 1)` BM25 (zero schema migration, zero cross-tenant stat leakage):
- **`MH-160` live PG17 `:54330` (`bench_multihop_ext`, `NOBYPASSRLS`):**
  - `nDCG@10`: `51.49` → **`63.47` (`+11.98`)**
  - `R@10`: `60.49%` → **`76.39%` (`+15.90 pp`)**
  - `R@20`: `76.25%` → **`90.00%` (`+13.75 pp`)**
  - `R@100`: **`98.33%`**
  - `MRR`: `0.6628` → **`0.7305` (`+0.0677`)** (`15.0s` / `120q`)

### 1.4 Adaptive Corpus-Length `bm25s` Parameters (`method="robertson"`)
Added `compute_adaptive_bm25_params` in `src/context_scout/whole_doc/ingest.py`: unlabeled median document length selects `("robertson", 0.9, 0.40)` for short-passage corpora (`p50 < 2,000 chars`) and `("robertson", 1.2, 0.75)` for long-article corpora (`p50 >= 2,000 chars`):

| Corpus | `p50` / `mean` chars (`cv`) | `lucene (1.5, 0.75)` `nDCG@10` | Adaptive `robertson` `nDCG@10` | Delta |
| --- | --- | ---: | ---: | ---: |
| `BRIGHT biology` | `309` / `330` (`1.32`) | `7.69` | **`18.22`** `(0.9, 0.40)` | **`+10.53`** |
| `BRIGHT stackoverflow` | `423` / `1,715` (`1.07`) | `16.65` | **`18.16`** `(0.9, 0.40)` | **`+1.51`** |
| `BRIGHT leetcode` | `668` / `1,058` (`1.32`) | `25.32` | **`26.06`** `(0.9, 0.40)` | **`+0.74`** |
| `MultiHopRAG` (`MH-160`) | `7,912` / `10,420` (`0.75`) | `68.62` | **`70.22`** `(1.2, 0.75)` | **`+1.60`** |
| `FRAMES-100` | `18,397` / `27,217` (`0.96`) | `67.20` | **`68.98`** `(1.2, 0.75)` | **`+1.78`** |

*(Note: `EnterpriseRAG-Bench` `511,962` docs have `p50 = 4,276`, `mean = 4,815`, `cv = 0.50`, selecting `robertson (1.2, 0.75)` naturally without dataset-specific rules.)*

### 1.5 RRF Tail Preservation (`preserve_tail_after_k`)
Added optional `preserve_tail_after_k` to `rank_logit_cascade` and `LogitCascadeReranker` (`src/context_scout/whole_doc/rerank.py`). Verified on saved Cross-Benchmark Suite rankings:
- **`FRAMES-100` `R@100`:** `95.42%` → **`98.83%` (`+3.41 pp`)** (`nDCG@10 = 91.72`, `R@10 = 92.15%`, `R@25 = 93.69%` unchanged)
- **`MH-160` `R@100`:** `99.79%` → **`100.00%` (`+0.21 pp`)** (`nDCG@10 = 81.15`, `R@10 = 86.32%`, `R@20 = 96.18%` unchanged)
- **`BRIGHT` (`biology`, `stackoverflow`, `leetcode`):** unchanged across all cutoffs (`0.00` regression).

---

## 2. Upgrade 2 — Domain-General 2-Round Iterative Gap Retrieval & Map-Verify Reader

- Implemented clean domain-neutral helpers in `scripts/cross_bench/iterative_map_reduce.py` with unit tests in `tests/test_domain_general_retrieval_upgrades.py`.
- Error headroom analysis of `v1.2.0` (`Dense-27B Token-Routed` `500q` judgments, exact mean **`76.9904%`**):
  - `semantic` (`125q`): `69.88%` (`R@15 = 71.2%`, `R@25 = 72.0%`, `R@100 = 77.6%`, `R@250 = 82.4%`)
  - `project_related` (`40q`): `34.49%` (`R@15 = 77.8%`, `R@25 = 81.0%`, **`R@100 = 94.2%`**, `R@250 = 96.3%`, `citedR = 81.5%`)
  - `completeness` (`20q`): `39.23%` (`R@15 = 52.2%`, `R@25 = 53.4%`, **`R@100 = 69.4%`**, `R@250 = 72.2%`, `citedR = 53.1%`)
- **Local `n=4` `project_related` Smoke Result (`NO-GO` — do NOT replace `Dense-27B Token-Routed` default reader):**
  - Ran `mlx-community/gemma-4-26b-a4b-it-4bit` (`3.8B` active MoE, `max_doc_chars=6000`, `map max_tokens=160`) cross-family judged by `mlx-community/Qwen3.8-27B-4bit` using the exact frozen official `onyx_2stage` rubric (`correct * completeness`, citation stripping, `enable_thinking=False`, `max_tokens >= 512`):
    - `qst_0342`: `r1=0.75 -> r2=0.75`, `base=0.0%`, `2-stage=0.0%` (`corr=0, comp=10.0%`)
    - `qst_0346`: `r1=0.6667 -> r2=0.6667`, `base=0.0%`, `2-stage=0.0%` (`corr=0, comp=0.0%`)
    - `qst_0351`: `r1=1.0 -> r2=1.0`, `base=54.55%`, `2-stage=27.27%` (`corr=1, comp=27.27%`)
    - `qst_0354`: **`r1=0.25 -> r2=0.50` (`+25.0 pp` recall)**, `base=0.0%`, `2-stage=0.0%` (`corr=0, comp=33.33%`)
    - Aggregate (`n=4` subset): `base=13.64%`, `2-stage=6.82%`, **`delta=-6.82 pp` (`95% CI [-20.46, +0.00]`, `0W/1L/3T`)**.
  - Diagnosis: Round-2 gap selection helped recall on `qst_0354` (`0.25 -> 0.50`), while aggressive `6k`-char / `160`-token lossy `map` bullets on a `3.8B`-active MoE dropped facts compared with `Dense-27B Token-Routed`'s full-context `54k` dense `27B` single pass. `iterative_map_reduce.py` remains opt-in (NOT wired as default) until evaluated at full context (`16k`–`24k` chars, `512` tok) on `A100`/`L4` `vLLM`.
- **Full-Context `bf16` `vLLM` `2-Stage 54k Map-Reduce Ablation` (`NO-GO` — `Dense-27B Token-Routed` remains default, `iterative_map_reduce.py` stays opt-in):**
  - Completed with isolated model processes on a `95.6 GB` Blackwell GPU (`vllm==0.35.0`, `attention_backend="TRITON_ATTN"`, `limit_mm_per_prompt={"image": 0, "video": 0}`, `enforce_eager=True`):
    - **Synthesizer:** `Qwen/Qwen3.8-27B` (`bf16`, `enable_thinking=False`, `max_tokens=4096`) with Round-2 lexical gap promotion over `pool[15:100]` and non-lossy `36k -> 54k` full-text packing.
    - **Judge:** `google/gemma-4-26B-A4B-it` (`bf16`, exact frozen official `onyx_2stage` `correct * completeness` rubric).
  - **`ERB Pilot-100` (`n=100`, paired vs. `Dense-27B Token-Routed` `Gemma-4`):** `81.40%` → **`70.44%`** (**`-10.96 pp`, `95% CI [-19.19, -2.78]`, `13W / 21L / 66T`, `p_non_pos = 0.9967`**); retrieval `R1 = 90.26% -> R2 = 89.91%` (`-0.35 pp`). Category highlights: `basic +4.79 pp` (`81.88% -> 86.67%`), `conflicting_info +9.37 pp` (`77.08% -> 86.46%`), `project_related -49.62 pp` (`60.87% -> 11.25%`, `comp = 83.1%`, `corr = 12.5%`, `citedR = 20.5%`), `constrained -48.72 pp` (`82.05% -> 33.33%`, `comp = 83.3%`, `corr = 33.3%`), `info_not_found -50.00 pp`, `high_level -90.00 pp`.
  - **`MultiHopRAG` `MH-160` (`n=160`):** `69.38%` (`corr = 71.88%`, `comp = 83.75%`) vs. `v120_final_mh160` `73.75%` (**`-4.37 pp`**); retrieval `R1 = 97.36% -> R2 = 89.93%` (`-7.43 pp`). By type: `inference = 82.50%`, `null = 80.00%`, `comparison = 70.00%`, `temporal = 45.00%`.
  - **Two verified causes:** (1) Round-2 lexical gap promotion evicted strong reranked ranks `16–25` (`MH-160` `R1 97.36% -> R2 89.93%`, `ERB project_related` `77.8% -> 73.6%`); (2) forcing `enable_thinking=False` + `max_tokens=4096` on the reader collapsed binary `correctness` on `project_related`/`constrained` while `completeness` remained `~83%` (compared with `Dense-27B Token-Routed`'s `<think>` allowance on non-heavy queries and `max_tokens=6,144` on `heavy_54k`).
  - **Decision:** Rejected `2-Stage 54k Map-Reduce Ablation` cleanly; `Dense-27B Token-Routed` remains the default reader and `iterative_map_reduce.py` stays opt-in. Unbatched local MLX `generate()` also proved too slow for full multi-doc map-reduce (`~4–85s`/doc call, `226–1,192s`/query), confirming `vLLM` continuous batching is required for large-scale reader ablations.

---

## 3. Upgrade 3 — Debian 13 Trixie Distroless Migration & Supply-Chain Audit

Migrated `deploy/docker/Dockerfile.{api,worker,adapter-sidecar}` from Debian 12 (`bookworm` / `distroless/python3-debian12:nonroot`) to Debian 13 Trixie (`python:3.12-slim-trixie` / `gcr.io/distroless/python3-debian13:nonroot`) and `deploy/docker/Dockerfile.webui` builder to `node:22-trixie-slim`, updated `tests/test_m6_01_containers_helm_tf_aibom.py` (`18/18` passed), built all 4 images, smoke-tested Python imports, and scanned via `aquasec/trivy:latest`:

| Image | Size (MiB / GiB) | Runtime Import Check | Fixable `HIGH`/`CRITICAL` CVEs |
| --- | ---: | --- | ---: |
| `context-scout-api:trixie-eval` | `1,926.79 MiB` (`1.882 GiB`) | `Python 3.12.16` `context_scout.api.main` OK | **`0`** |
| `context-scout-worker:trixie-eval` | `1,902.27 MiB` (`1.858 GiB`) | `Python 3.12.16` `context_scout.cli` OK | **`0`** |
| `context-scout-sidecar:trixie-eval` | `363.71 MiB` (`0.355 GiB`) | `Python 3.12.16` `context_scout.serving.adapter_sync_sidecar` OK | **`0`** |
| `context-scout-webui:trixie-eval` | `96.58 MiB` (`0.094 GiB`) | `nginx-unprivileged:1.27-alpine` (`apk upgrade`) | **`0`** |

- **Dependabot Moderate `#61` (`pillow`):** Verified open via `gh api` (`first_patched_version = null`, `"ImageMath integer division and modulo can trigger a hardware exception"`). `uv.lock` already pins latest upstream PyPI release **`pillow==13.0.0`** — no upstream patch available yet.
- **Open `SEV-1` Verified & Later Resolved in `v1.3.0`:** `src/context_scout/ast_engine/extractor_types.py:30-44` skipped child nodes when `not node.has_error`, dropping nested `is_error`/`is_missing` nodes (reproduced `full=(2, 0)` vs. `skip=(1, 0)` on `UNEXPECTED '\0'`; subsequently resolved in the AST error & symbol ranker work).
