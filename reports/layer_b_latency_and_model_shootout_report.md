# Layer B Latency Telemetry & `Dev-50` Open-Weights MoE Shootout Report

**Date:** `2026-12-13` (Europe/Berlin)  
**Branch:** `feat/layer-b-latency-and-shootout`  
**Hardware & Runtime:** Apple Mac M5 Pro (`51.5 GB` unified memory, `40.2 GB` Metal working-set limit), `mlx 0.32.4`, `mlx-lm 0.32.2`  
**Cost & Blindness Policy:** `$0.00` cloud spend (`paid_tokens_spent == 0`), `0` external API egress, strict holdout blindness (`Test-350` and `MH-160` untouched).  
**Layer A Retrieval Input (Identical Across All Arms):** `layer_a_chunks_512k_dev_dev50_pipeshub_v1.jsonl` (`layer_a_512k_dev_dev50_pipeshub_v1.json`: non-agentic `p50 = 665.44 ms`, `p95 = 1,032.58 ms`; agentic `p50 = 17,808.18 ms`, `p95 = 22,758.36 ms`).

---

## 1. Executive Summary & Pre-Registered `Dev-50` Funnel Gate Verdict

> [!IMPORTANT]
> **Dev-50 Funnel Gate Verdict: `NO-GO` (Keep `Qwen3.8-27B-4bit` Default; `Dev-150` & `Test-350` Re-Sweep Skipped)**
>
> Pre-registered promotion criteria required **`>= 2.0x` lower synthesis `p50` latency** than `Qwen3.8-27B-4bit` (`76.90 s`) **AND** **`>= 72.5%` `overall`** (within `~2.2 pp` of `Qwen3.8-27B-4bit`'s `74.66%`), with `0` ACL leaks and no increase in extractive fallbacks:
> - **Best standalone fast MoE (`Qwen3.5-35B-A3B-4bit`):** `3.15x` faster synthesis `p50` (`24.39 s` vs `76.90 s`), but scored **`66.10%` Stage-0 / `61.16%` `onyx_2stage`** (`-8.56 pp` below `Qwen3.8-27B-4bit`) with `5` extractive fallbacks.
> - **`gpt-oss-20b-MXFP4-Q8`:** `4.47x` faster synthesis `p50` (`17.22 s`) and `0` fallbacks, but scored **`53.20%` Stage-0 / `60.96%` `onyx_2stage`**.
> - **Best 2-tier cascade (`Qwen3.5-35B-A3B` -> `Qwen3.8-27B`):** `2.77x` faster synthesis `p50` (`27.75 s`), `26.0%` (`13/50`) escalation rate, `3` fallbacks, **`70.37%` Stage-0 `overall`** (`-4.29 pp` vs `Qwen3.8-27B-4bit`, below the `72.5%` gate) and worse `p95` tail latency (`131.41 s` vs `115.68 s`).
>
> **Decision:** Keep `Qwen3.8-27B-4bit` unchanged as the default synthesis model. `Dev-150` and blind `Test-350` re-evaluation were intentionally skipped to preserve strict holdout discipline.

---

## 2. `Dev-50` Latency, Metal Memory, and Accuracy Results (`pipeshub_v1`)

| Model / Cascade Arm | Queries | `TTFT` `p50` / `p95` | Synth `p50` / `p95` | E2E Est. `p50` *(Synth + `17.81 s` Layer A)* | Speedup vs `Qwen3.8` Synth `p50` | Prefill / Decode `tok/s` | Peak Metal (GB) | Stage-0 `overall` (`corr` / `comp`) | `onyx_2stage` `overall` (`corr` / `comp`) | Fallbacks / ACL Leaks |
|---|---|---|---|---|---|---|---|---|---|---|
| **`Qwen3.8-27B-4bit`** *(Incumbent, `62k`)* | `15q` timing / `50q` acc | `36.15 s` / `42.60 s` | `76.90 s` / `115.68 s` | `94.71 s` | `1.00x` | `471.4` / `16.0` | `19.51 GB` | **`74.66%`** (`78.0%` / `77.01%`) | — | `0` / `0` |
| **`Gemma-4-26B-A4B-4bit`** *(Incumbent, `42k`)* | `15q` timing / `50q` acc | `5.27 s` / `6.07 s` | `15.12 s` / `22.03 s` | `32.93 s` | **`5.09x`** | `2,226.5` / `57.0` | `16.28 GB` | `62.55%` (`70.0%` / `65.46%`) | — | `5` / `0` |
| **`Qwen3.5-35B-A3B-4bit`** *(Challenger, `42k`)* | `50q` | **`4.87 s`** / `18.87 s` | `24.39 s` / `59.82 s` | `42.20 s` | **`3.15x`** | `2,562.3` / **`87.6`** | `21.93 GB` | `66.10%` (`72.0%` / `71.12%`) | `61.16%` (`64.0%` / `68.79%`) | `5` / `0` |
| **`gpt-oss-20b-MXFP4-Q8`** *(Challenger, `62k`)* | `50q` | `5.97 s` / `7.29 s` | `17.22 s` / `42.52 s` | `35.03 s` | **`4.47x`** | **`2,715.2`** / `67.7` | **`13.38 GB`** | `53.20%` (`60.0%` / `57.73%`) | `60.96%` (`64.0%` / `68.99%`) | `0` / `0` |
| **Cascade: `Qwen3.5-35B-A3B -> Qwen3.8-27B`** | `50q` (`26.0%` esc) | — | `27.75 s` / `131.41 s` | `45.56 s` | **`2.77x`** | — | `21.93 GB` seq. | `70.37%` (`76.0%` / `74.59%`) | — | `3` / `0` |
| **Cascade: `Gemma-4-26B-A4B -> Qwen3.8-27B`** | `50q` (`34.0%` esc) | — | `15.12 s` / `92.02 s` | `32.93 s` | **`5.09x`** | — | `19.51 GB` seq. | `64.75%` (`70.0%` / `67.66%`) | — | `2` / `0` |

*(Notes: `1 GB = 1024 MB`. `Qwen3.5-35B-A3B-4bit` and `gpt-oss-20b-MXFP4-Q8` were judged sequentially in separate processes by `$0` cross-family `mlx-community/gemma-4-26b-a4b-it-4bit` under `onyx_2stage`: `doc_recall = 71.67%` / `invalid_extra_docs_avg = 1.766` for `Qwen3.5-35B-A3B`, and `doc_recall = 61.74%` / `invalid_extra_docs_avg = 0.979` for `gpt-oss-20b`. `gpt-oss-20b` passed its 5-query JSON schema check `5/5` cleanly.)*

---

## 3. Root-Cause Diagnosis: Why Fast `3B–4B`-Active MoEs & Heuristic Cascades Lost

1. **Multi-Doc Synthesis Capacity Ceiling (`~8.6–13.7 pp` Stage-0 gap):**
   - On identical `pipeshub_v1` Layer A evidence, sparse `3B–4B`-active MoEs (`Qwen3.5-35B-A3B-4bit` at `66.10%` Stage-0 / `61.16%` `onyx_2stage`; `Gemma-4-26B-A4B-4bit` at `62.55%`; `gpt-oss-20b-MXFP4-Q8` at `53.20%` Stage-0 / `60.96%` `onyx_2stage`) lag dense `27B` `Qwen3.8-27B-4bit` (`74.66%` Stage-0) by `8.56–12.11 pp` (and up to `21.46 pp` for `gpt-oss-20b` Stage-0) when reconciling multi-document facts and avoiding over-citation (`invalid_extra_docs_avg = 1.766` for `Qwen3.5-35B-A3B`).
   - Fast MoEs also triggered `5` extractive fallbacks (`0` on `Qwen3.8-27B-4bit`), whereas `Qwen3.8-27B`'s latency bottleneck (`36.15 s` `TTFT` `p50`, `471.4 tok/s` prefill, `16.0 tok/s` decode) is compute-bound dense prefill/decode on Apple Silicon Metal—pointing toward quantized GPU `vLLM`/`SGLang` serving rather than shrinking active parameters.
2. **Why Heuristic 2-Tier Cascades Missed Fluent Wrong Answers & Degraded `p95` Tail Latency:**
   - The deterministic escalation trigger (abstention with non-empty candidates, multi-doc queries, or `< 1` valid citation) only fires on structural or refusal failures (`26.0%` / `13/50` queries for `Qwen3.5-35B-A3B -> Qwen3.8-27B`; `34.0%` / `17/50` for `Gemma-4-26B-A4B -> Qwen3.8-27B`).
   - When a fast MoE emits a **structurally valid, well-cited, but semantically incomplete or subtly wrong answer**, the deterministic heuristic does not escalate—capping cascade accuracy at `70.37%` (`-4.29 pp` below `Qwen3.8-27B-4bit`).
   - Meanwhile, escalated queries pay **Pass 1 + Pass 2 sequentially**, pushing `Qwen3.5 -> Qwen3.8` `p95` synthesis latency to **`131.41 s`** (worse than standalone `Qwen3.8-27B-4bit` at `115.68 s`).

---

## 4. Telemetry & Governance Changes Landed

- **`config/model_registry.yaml`:** Added Apache-2.0 `gpt-oss` family (`openai/gpt-oss-*`, `mlx-community/gpt-oss-*`, runtimes `vllm`, `sglang`, `mlx-lm`).
- **`src/context_scout/agents/workflow_pkg/mlx_streaming_cache.py` & `local_gemma_client.py`:** Instrumented per-query MLX timing (`ttft_ms`, `prefill_tps`, `decode_tps`, `synthesis_total_ms`, `prompt_chars`, `prompt_tokens`, `output_tokens`, `peak_metal_mb`, `model_id`) via thread-safe `record_mlx_synthesis_telemetry` / `get_mlx_synthesis_telemetry`, narrowed Peak Metal exception handling with debug logging, and added `reasoning_effort="low"` support for `gpt-oss`.
- **`src/context_scout/evals/enterprise_rag_bench/fast_loop_subsets.py` & `hf_runner.py`:** Added `layer_a_retrieval_ms`, `e2e_estimated_ms`, and the 9 MLX synthesis telemetry fields to every `layer_b_generations_*.jsonl` row via `build_layer_b_telemetry_fields`.
- **`tests/test_layer_b_telemetry_and_registry.py`:** Added permanent unit tests covering `ModelGovernancePolicy` approval of `gpt-oss` & `Qwen3.5`, `stream_mlx_with_cache` telemetry recording, narrowed Metal peak-memory exception fallback, and `run_layer_b_live_eval` JSONL telemetry emission.

---

## 5. Explicitly Deferred Items

- **`Harrier-0.6B` / `2.1M`-chunk `:54331` full corpus re-embed:** **deferred (not run)** (`~694M` tokens across `2,111,431` chunks; `:54330` already achieves `80.50%` `R@10` / `83.52%` `R@20` on `Dev-150`).
- **`Qwen4-35B-A3B` on MLX:** **deferred (not run)** pending upstream `ml-explore/mlx-lm#2140` (`qwen4_moe` unmerged in `mlx-lm 0.32.2`).
- **Blind `Test-350` / `MH-160` re-evaluation:** **deferred (not run)** per the pre-registered `Dev-50` `NO-GO` gate; existing blind holdout scores remain unchanged.
