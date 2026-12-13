# Benchmark Ledger — `erb_512k_layer_b`

Append-only ledger generated from `.jsonl` runs. Each `split_id` sits in its own table so subsets (`dev50`, `dev150`, `test350_blind`) are never mixed.

## Split: `dev50` (`41` runs)

| Run Tag | Kind | Rubric | Synth / Judge | Overall | Corr | Comp | Doc Recall | Extra Docs | Chars P50 | TTFT P50 s | Synth P50 s | FB |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `layer_b_512k_dev` | `matched_subset_projection` | `stage0_fact` | `— / stage0` | 50.43% | 58.00% | 55.66% | — | — | — | — | — | 7 |
| `pr2_agentic` | `matched_subset_projection` | `stage0_fact` | `— / stage0` | 61.85% | 68.00% | 65.58% | — | — | — | — | — | 3 |
| `pr3_rslora` | `matched_subset_projection` | `stage0_fact` | `— / stage0` | 62.26% | 70.00% | 66.23% | — | — | — | — | — | 13 |
| `pr91_v4` | `direct_run` | `stage0_fact` | `— / stage0` | 48.17% | 52.00% | 53.49% | — | — | — | — | — | 5 |
| `stage0_512k_dev_dev50` | `direct_run` | `compact` | `— / mlx-community/Qwen3-8B-4bit` | 26.00% | 26.00% | 45.19% | 37.94% | 3.160 | — | — | — | — |
| `pr2_agentic_512k_dev_dev50` | `direct_run` | `compact` | `— / mlx-community/Qwen3-8B-4bit` | 56.09% | 60.00% | 74.49% | 64.40% | 1.380 | — | — | — | — |
| `pr91_v4_512k_dev_dev50` | `direct_run` | `compact` | `— / mlx-community/Qwen3-8B-4bit` | 42.56% | 46.00% | 68.97% | 65.99% | 6.140 | — | — | — | — |
| `pr91_v5` | `direct_run` | `stage0_fact` | `— / stage0` | 56.99% | 64.00% | 61.67% | — | — | — | — | — | 2 |
| `pr91_v5_512k_dev_dev50` | `direct_run` | `compact` | `— / mlx-community/Qwen3-8B-4bit` | 54.56% | 58.00% | 79.45% | 71.31% | 2.780 | — | — | — | — |
| `pr91_v6` | `direct_run` | `stage0_fact` | `— / stage0` | 54.59% | 58.00% | 60.78% | — | — | — | — | — | 1 |
| `pr91_v6_512k_dev_dev50` | `direct_run` | `compact` | `— / mlx-community/Qwen3-8B-4bit` | 50.56% | 54.00% | 79.15% | 69.54% | 1.320 | — | — | — | — |
| `v3_stage0` | `direct_run` | `compact` | `— / mlx-community/Qwen3-8B-4bit` | 28.00% | 28.00% | 66.40% | 37.94% | 3.160 | — | — | — | — |
| `v3_pr2_agentic` | `direct_run` | `compact` | `— / mlx-community/Qwen3-8B-4bit` | 61.60% | 62.00% | 90.00% | 64.40% | 1.380 | — | — | — | — |
| `v3_pr91_v5` | `direct_run` | `compact` | `— / mlx-community/Qwen3-8B-4bit` | 64.00% | 64.00% | 88.00% | 71.31% | 2.780 | — | — | — | — |
| `v3_pr91_v6` | `direct_run` | `compact` | `— / mlx-community/Qwen3-8B-4bit` | 57.75% | 58.00% | 90.75% | 69.54% | 1.320 | — | — | — | — |
| `mapreduce_v3` | `direct_run` | `stage0_fact` | `— / stage0` | 56.68% | 64.00% | 62.23% | — | — | — | — | — | 0 |
| `v3_mapreduce_v3` | `direct_run` | `compact` | `— / mlx-community/Qwen3-8B-4bit` | 64.00% | 64.00% | 94.00% | 68.12% | 1.420 | — | — | — | — |
| `gemma4_fulldoc_v4` | `direct_run` | `stage0_fact` | `Gemma-4-26B-A4B / stage0` | 57.08% | 66.00% | 61.96% | — | — | — | — | — | 1 |
| `qwen38_stage0` | `direct_run` | `compact` | `— / mlx-community/Qwen3.8-27B-4bit` | 26.00% | 26.00% | 41.91% | 37.94% | 3.160 | — | — | — | — |
| `qwen38_pr2_agentic` | `direct_run` | `compact` | `— / mlx-community/Qwen3.8-27B-4bit` | 54.00% | 54.00% | 68.26% | 64.40% | 1.380 | — | — | — | — |
| `qwen38_pr91_v5` | `direct_run` | `compact` | `— / mlx-community/Qwen3.8-27B-4bit` | 52.00% | 52.00% | 67.91% | 71.31% | 2.780 | — | — | — | — |
| `qwen38_pr91_v6` | `direct_run` | `compact` | `— / mlx-community/Qwen3.8-27B-4bit` | 55.88% | 56.00% | 67.78% | 69.54% | 1.320 | — | — | — | — |
| `qwen38_mapreduce_v3` | `direct_run` | `compact` | `— / mlx-community/Qwen3.8-27B-4bit` | 56.00% | 56.00% | 66.87% | 68.12% | 1.420 | — | — | — | — |
| `qwen38_gemma4_fulldoc_v4` | `direct_run` | `compact` | `— / mlx-community/Qwen3.8-27B-4bit` | 57.88% | 58.00% | 70.96% | 71.31% | 1.960 | — | — | — | — |
| `qwen38_fulldoc_v4` | `direct_run` | `stage0_fact` | `Qwen3.8-27B-4bit / stage0` | 67.00% | 70.00% | 69.98% | — | — | — | — | — | 2 |
| `gemma4judge_qwen38_fulldoc_v4` | `direct_run` | `compact` | `— / mlx-community/gemma-4-26b-a4b-it-4bit` | 71.50% | 72.00% | 73.60% | 69.18% | 1.560 | — | — | — | — |
| `pipeshub_v1_gemma4` | `direct_run` | `stage0_fact` | `Gemma-4-26B-A4B / stage0` | 62.55% | 70.00% | 65.46% | — | — | — | — | — | 5 |
| `qwen38_pipeshub_v1_gemma4` | `direct_run` | `compact` | `— / mlx-community/Qwen3.8-27B-4bit` | 51.58% | 52.00% | 63.58% | 69.18% | 2.160 | — | — | — | — |
| `pipeshub_v1_qwen38` | `direct_run` | `stage0_fact` | `Qwen3.8-27B-4bit / stage0` | 74.66% | 78.00% | 77.01% | — | — | — | — | — | 0 |
| `gemma4judge_pipeshub_v1_qwen38` | `direct_run` | `compact` | `— / mlx-community/gemma-4-26b-a4b-it-4bit` | 77.70% | 78.00% | 77.70% | 73.44% | 1.440 | — | — | — | — |
| `devfull_concise_qwen38` | `matched_subset_projection` | `stage0_fact` | `Qwen3.8-27B-4bit / stage0` | 67.98% | 72.00% | 71.84% | — | — | — | — | — | 0 |
| `pr1_head_dev150_qwen38` | `matched_subset_projection` | `stage0_fact` | `Qwen3.8-27B-4bit / stage0` | 68.75% | 72.00% | 72.56% | — | — | — | — | — | 0 |
| `pr4_dev150_qwen38` | `matched_subset_projection` | `stage0_fact` | `Qwen3.8-27B-4bit / stage0` | 64.80% | 70.00% | 69.84% | — | — | — | — | — | 0 |
| `pr4_v2_dev150_qwen38` | `matched_subset_projection` | `stage0_fact` | `Qwen3.8-27B-4bit / stage0` | 63.89% | 70.00% | 68.07% | — | — | — | — | — | 0 |
| `prc_dev150_qwen38` | `matched_subset_projection` | `stage0_fact` | `Qwen3.8-27B-4bit / stage0` | 74.37% | 80.00% | 78.49% | — | — | — | — | — | 0 |
| `prc_dev150_qwen38_v2` | `matched_subset_projection` | `stage0_fact` | `Qwen3.8-27B-4bit / stage0` | 71.25% | 78.00% | 75.97% | — | — | — | — | — | 0 |
| `pipeshub_v1_qwen35_a3b` | `direct_run` | `stage0_fact` | `mlx-community/Qwen3.5-35B-A3B-4bit / stage0` | 66.10% | 72.00% | 71.12% | — | — | 41,668 | 4.87 | 24.03 | 5 |
| `pipeshub_v1_gpt_oss_20b` | `direct_run` | `stage0_fact` | `mlx-community/gpt-oss-20b-MXFP4-Q8 / stage0` | 53.20% | 60.00% | 57.73% | — | — | 62,835 | 5.96 | 17.14 | 0 |
| `pipeshub_v1_qwen35_a3b_512k_dev_dev50` | `direct_run` | `compact` | `— / mlx-community/gemma-4-26b-a4b-it-4bit` | 61.16% | 64.00% | 68.79% | 71.67% | 1.766 | — | — | — | — |
| `pipeshub_v1_gpt_oss_20b_512k_dev_dev50` | `direct_run` | `compact` | `— / mlx-community/gemma-4-26b-a4b-it-4bit` | 60.96% | 64.00% | 68.99% | 61.74% | 0.979 | — | — | — | — |
| `tier1a_dev50` | `direct_run` | `stage0_fact` | `mlx-community/Qwen3.8-27B-4bit / stage0` | 76.04% | 82.00% | 79.86% | — | — | 25,174 | 15.57 | 74.67 | 0 |

## Split: `dev50_timing15` (`5` runs)

| Run Tag | Kind | Rubric | Synth / Judge | Overall | Corr | Comp | Doc Recall | Extra Docs | Chars P50 | TTFT P50 s | Synth P50 s | FB |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `timing_anchor_15_qwen38` | `direct_run` | `stage0_fact` | `mlx-community/Qwen3.8-27B-4bit / stage0` | 89.78% | 93.33% | 91.11% | — | — | 58,940 | 36.15 | 76.90 | 0 |
| `timing_anchor_15_gemma4` | `direct_run` | `stage0_fact` | `mlx-community/gemma-4-26b-a4b-it-4bit / stage0` | 79.78% | 86.67% | 82.00% | — | — | 41,134 | 5.27 | 15.12 | 0 |
| `pipeshub_v1_qwen35_a3b` | `matched_subset_projection` | `stage0_fact` | `mlx-community/Qwen3.5-35B-A3B-4bit / stage0` | 86.44% | 93.33% | 87.78% | — | — | 41,137 | 4.33 | 16.94 | — |
| `pipeshub_v1_gpt_oss_20b` | `matched_subset_projection` | `stage0_fact` | `mlx-community/gpt-oss-20b-MXFP4-Q8 / stage0` | 73.44% | 80.00% | 74.78% | — | — | 59,171 | 6.26 | 14.08 | — |
| `tier1a_dev50` | `matched_subset_projection` | `stage0_fact` | `mlx-community/Qwen3.8-27B-4bit / stage0` | 90.44% | 93.33% | 91.78% | — | — | 26,022 | 14.32 | 69.66 | — |

## Split: `dev150` (`24` runs)

| Run Tag | Kind | Rubric | Synth / Judge | Overall | Corr | Comp | Doc Recall | Extra Docs | Chars P50 | TTFT P50 s | Synth P50 s | FB |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `layer_b_512k_dev` | `direct_run` | `stage0_fact` | `— / stage0` | 60.91% | 68.67% | 65.21% | — | — | — | — | — | 17 |
| `eval_stage0_512k_dev` | `direct_run` | `compact` | `— / mlx-community/Qwen3-8B-4bit` | 31.83% | 33.33% | 49.80% | 42.05% | 3.207 | — | — | — | — |
| `pr2_agentic` | `direct_run` | `stage0_fact` | `— / stage0` | 64.58% | 74.00% | 68.39% | — | — | — | — | — | 11 |
| `eval_pr2_512k_dev` | `direct_run` | `compact` | `— / mlx-community/Qwen3-8B-4bit` | 43.50% | 46.00% | 70.62% | 60.97% | 1.240 | — | — | — | — |
| `pr3_rslora` | `direct_run` | `stage0_fact` | `— / stage0` | 68.94% | 77.33% | 71.92% | — | — | — | — | — | 38 |
| `eval_pr3_512k_dev` | `direct_run` | `compact` | `— / mlx-community/Qwen3-8B-4bit` | 47.57% | 50.67% | 69.87% | 62.33% | 1.700 | — | — | — | — |
| `devfull_concise_qwen38` | `direct_run` | `stage0_fact` | `Qwen3.8-27B-4bit / stage0` | 68.13% | 73.33% | 72.75% | — | — | — | — | — | 0 |
| `gemma4judge_devfull_concise_qwen38` | `direct_run` | `compact` | `— / mlx-community/gemma-4-26b-a4b-it-4bit` | 71.44% | 72.67% | 77.00% | 67.73% | 0.873 | — | — | — | — |
| `pr1_head_dev150_qwen38` | `direct_run` | `stage0_fact` | `Qwen3.8-27B-4bit / stage0` | 70.04% | 76.00% | 74.34% | — | — | — | — | — | 0 |
| `pr1_head_dev150_compact_gemma4` | `direct_run` | `compact` | `— / mlx-community/gemma-4-26b-a4b-it-4bit` | 72.53% | 74.00% | 78.12% | 69.78% | 0.887 | — | — | — | — |
| `pr1_head_dev150_onyx2stage_gemma4` | `direct_run` | `onyx_2stage` | `— / mlx-community/gemma-4-26b-a4b-it-4bit` | 72.44% | 76.67% | 77.09% | 69.78% | 0.887 | — | — | — | — |
| `pr4_dev150_qwen38` | `direct_run` | `stage0_fact` | `Qwen3.8-27B-4bit / stage0` | 69.02% | 76.00% | 74.36% | — | — | — | — | — | 0 |
| `pr4_dev150_onyx2stage_gemma4` | `direct_run` | `onyx_2stage` | `— / mlx-community/gemma-4-26b-a4b-it-4bit` | 70.32% | 76.67% | 76.96% | 72.66% | 1.092 | — | — | — | — |
| `pr4_dev150_compact_gemma4` | `direct_run` | `compact` | `— / mlx-community/gemma-4-26b-a4b-it-4bit` | 70.90% | 73.33% | 77.80% | 72.66% | 1.092 | — | — | — | — |
| `pr4_v2_dev150_qwen38` | `direct_run` | `stage0_fact` | `Qwen3.8-27B-4bit / stage0` | 72.43% | 79.33% | 76.39% | — | — | — | — | — | 0 |
| `pr4_v2_dev150_onyx2stage_gemma4` | `direct_run` | `onyx_2stage` | `— / mlx-community/gemma-4-26b-a4b-it-4bit` | 75.59% | 82.00% | 79.92% | 73.49% | 0.894 | — | — | — | — |
| `pr4_v2_dev150_compact_gemma4` | `direct_run` | `compact` | `— / mlx-community/gemma-4-26b-a4b-it-4bit` | 75.24% | 76.67% | 81.85% | 73.49% | 0.894 | — | — | — | — |
| `prc_dev150_qwen38` | `direct_run` | `stage0_fact` | `Qwen3.8-27B-4bit / stage0` | 74.76% | 81.33% | 79.32% | — | — | — | — | — | 0 |
| `prc_dev150_onyx2stage_gemma4` | `direct_run` | `onyx_2stage` | `— / mlx-community/gemma-4-26b-a4b-it-4bit` | 73.93% | 80.00% | 79.04% | 74.64% | 1.879 | — | — | — | — |
| `prc_dev150_compact_gemma4` | `direct_run` | `compact` | `— / mlx-community/gemma-4-26b-a4b-it-4bit` | 72.57% | 75.33% | 78.71% | 74.64% | 1.879 | — | — | — | — |
| `prc_dev150_qwen38_v2` | `direct_run` | `stage0_fact` | `Qwen3.8-27B-4bit / stage0` | 74.68% | 80.67% | 78.69% | — | — | — | — | — | 0 |
| `prc_dev150_v2_onyx2stage_gemma4` | `direct_run` | `onyx_2stage` | `— / mlx-community/gemma-4-26b-a4b-it-4bit` | 73.86% | 78.67% | 78.74% | 72.24% | 0.532 | — | — | — | — |
| `prc_dev150_v2_compact_gemma4` | `direct_run` | `compact` | `— / mlx-community/gemma-4-26b-a4b-it-4bit` | 73.66% | 75.33% | 77.36% | 72.24% | 0.532 | — | — | — | — |
| `telem_test` | `direct_run` | `stage0_fact` | `mlx-community/Qwen3.5-35B-A3B-4bit / stage0` | 100.00% | 100.00% | 100.00% | — | — | 4,200 | 0.85 | 2.18 | 0 |

## Split: `test350_blind` (`13` runs)

| Run Tag | Kind | Rubric | Synth / Judge | Overall | Corr | Comp | Doc Recall | Extra Docs | Chars P50 | TTFT P50 s | Synth P50 s | FB |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `layer_b_512k_test` | `direct_run` | `stage0_fact` | `— / stage0` | 59.84% | 69.71% | 63.24% | — | — | — | — | — | 39 |
| `eval_stage0_512k_test` | `direct_run` | `compact` | `— / mlx-community/Qwen3-8B-4bit` | 28.39% | 29.43% | 46.45% | 42.75% | 3.746 | — | — | — | — |
| `pr2_agentic` | `direct_run` | `stage0_fact` | `— / stage0` | 65.02% | 74.86% | 68.14% | — | — | — | — | — | 23 |
| `eval_pr2_512k_test` | `direct_run` | `compact` | `— / mlx-community/Qwen3-8B-4bit` | 47.54% | 49.43% | 68.24% | 54.61% | 1.209 | — | — | — | — |
| `pr3_rslora` | `direct_run` | `stage0_fact` | `— / stage0` | 68.41% | 77.43% | 71.20% | — | — | — | — | — | 79 |
| `eval_pr3_512k_test` | `direct_run` | `compact` | `— / mlx-community/Qwen3-8B-4bit` | 53.65% | 55.14% | 68.46% | 56.74% | 1.649 | — | — | — | — |
| `pipeshub_v1_test350_qwen38` | `direct_run` | `stage0_fact` | `Qwen3.8-27B-4bit / stage0` | 71.59% | 78.86% | 72.89% | — | — | — | — | — | 24 |
| `gemma4judge_pipeshub_v1_test350_qwen38` | `direct_run` | `compact` | `— / mlx-community/gemma-4-26b-a4b-it-4bit` | 65.51% | 66.57% | 70.11% | 65.08% | 1.994 | — | — | — | — |
| `nollm_gatefix_test350_qwen38` | `direct_run` | `stage0_fact` | `Qwen3.8-27B-4bit / stage0` | 65.51% | 72.86% | 69.09% | — | — | — | — | — | 1 |
| `gemma4judge_nollm_gatefix_test350_qwen38` | `direct_run` | `compact` | `— / mlx-community/gemma-4-26b-a4b-it-4bit` | 64.53% | 66.29% | 69.65% | 62.19% | 0.949 | — | — | — | — |
| `v120_final_qwen38` | `direct_run` | `stage0_fact` | `Qwen3.8-27B-4bit / stage0` | 68.51% | 76.86% | 71.78% | — | — | — | — | — | 1 |
| `v120_final_test350_onyx2stage_gemma4` | `direct_run` | `onyx_2stage` | `— / mlx-community/gemma-4-26b-a4b-it-4bit` | 67.24% | 71.14% | 75.24% | 63.98% | 0.869 | — | — | — | — |
| `v120_final_test350_compact_gemma4` | `direct_run` | `compact` | `— / mlx-community/gemma-4-26b-a4b-it-4bit` | 66.02% | 67.43% | 72.13% | 63.98% | 0.869 | — | — | — | — |
