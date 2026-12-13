# Benchmark Ledger — `erb_512k_layer_a`

Append-only ledger generated from `.jsonl` runs. Each `split_id` sits in its own table so subsets (`dev50`, `dev150`, `test350_blind`) are never mixed.

## Split: `dev50` (`33` runs)

| Run Tag | Kind | Git | Reranker / Config | R@5 | R@10 | R@20 | Semantic R@10 | Comp R@10 | Ag P50 ms | Ag P95 ms | Fail / ACL |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `pr91_iter1` | `matched_subset_projection` | `hist` | `BAAI/bge-reranker-v2-m3` | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | — | — | — / — |
| `pr91_v4` | `matched_subset_projection` | `hist` | `BAAI/bge-reranker-v2-m3` | 76.28% | 80.89% | 80.89% | 53.85% | 55.00% | — | — | — / — |
| `pr91_v5` | `direct_run` | `unknown` | `BAAI/bge-reranker-v2-m3` | 76.28% | 83.01% | 83.01% | 61.54% | 55.00% | 15655.1 | 19927.5 | 0 / 0 |
| `mapreduce_v1` | `direct_run` | `unknown` | `BAAI/bge-reranker-v2-m3` | 75.74% | 80.35% | 80.35% | 53.85% | 55.00% | 11658.6 | 24719.0 | 3 / 0 |
| `mapreduce_v2` | `direct_run` | `unknown` | `BAAI/bge-reranker-v2-m3` | 75.74% | 80.35% | 80.35% | 53.85% | 55.00% | 9750.1 | 20727.4 | 0 / 0 |
| `pipeshub_v1` | `direct_run` | `unknown` | `BAAI/bge-reranker-v2-m3` | 76.28% | 80.89% | 80.89% | 53.85% | 55.00% | 17808.2 | 22758.4 | 0 / 0 |
| `ablate_nollm_dev50` | `direct_run` | `unknown` | `BAAI/bge-reranker-v2-m3` | 77.87% | 78.23% | 80.89% | 46.15% | 55.00% | 3581.0 | 5702.7 | 0 / 0 |
| `ablate_nollm_devfull` | `matched_subset_projection` | `hist` | `BAAI/bge-reranker-v2-m3` | 77.87% | 78.23% | 80.89% | 46.15% | 55.00% | — | — | — / — |
| `ablate_llm_devfull` | `matched_subset_projection` | `hist` | `BAAI/bge-reranker-v2-m3` | 78.40% | 83.01% | 83.01% | 61.54% | 55.00% | — | — | — / — |
| `pr1_head_dev150` | `matched_subset_projection` | `hist` | `BAAI/bge-reranker-v2-m3` | 77.87% | 78.23% | 80.89% | 46.15% | 55.00% | — | — | — / — |
| `pr2_dev150_cap96` | `matched_subset_projection` | `hist` | `BAAI/bge-reranker-v2-m3` | 80.00% | 80.35% | 80.89% | 53.85% | 55.00% | — | — | — / — |
| `pr2_dev150_cap180` | `matched_subset_projection` | `hist` | `BAAI/bge-reranker-v2-m3` | 77.87% | 80.35% | 80.89% | 53.85% | 55.00% | — | — | — / — |
| `pr2_dev150_cap96_v2` | `matched_subset_projection` | `hist` | `BAAI/bge-reranker-v2-m3` | 75.74% | 78.23% | 79.47% | 46.15% | 55.00% | — | — | — / — |
| `pr2_dev150_cap180_v2` | `matched_subset_projection` | `hist` | `BAAI/bge-reranker-v2-m3` | 75.74% | 78.23% | 81.60% | 53.85% | 55.00% | — | — | — / — |
| `pr2_dev150_cap128` | `matched_subset_projection` | `hist` | `BAAI/bge-reranker-v2-m3` | 75.74% | 78.23% | 80.89% | 53.85% | 55.00% | — | — | — / — |
| `pr2_dev150_cap180_ps4` | `matched_subset_projection` | `hist` | `BAAI/bge-reranker-v2-m3` | 80.00% | 80.35% | 80.89% | 53.85% | 55.00% | — | — | — / — |
| `pr3_dev150_selective` | `matched_subset_projection` | `hist` | `BAAI/bge-reranker-v2-m3` | 75.96% | 80.57% | 81.10% | 53.85% | 60.00% | — | — | — / — |
| `pr3_dev150_v2` | `matched_subset_projection` | `hist` | `BAAI/bge-reranker-v2-m3` | 74.68% | 77.38% | 81.10% | 53.85% | 60.00% | — | — | — / — |
| `pr3_dev150_v3` | `matched_subset_projection` | `hist` | `BAAI/bge-reranker-v2-m3` | 77.87% | 82.69% | 83.23% | 61.54% | 60.00% | — | — | — / — |
| `pr3_dev150_v4` | `matched_subset_projection` | `hist` | `BAAI/bge-reranker-v2-m3` | 75.96% | 82.69% | 83.23% | 61.54% | 60.00% | — | — | — / — |
| `pr6_dev150_v1` | `matched_subset_projection` | `hist` | `BAAI/bge-reranker-v2-m3` | 75.74% | 78.23% | 78.76% | 46.15% | 55.00% | — | — | — / — |
| `pr6_restore_nollm_verify` | `matched_subset_projection` | `hist` | `BAAI/bge-reranker-v2-m3` | 78.09% | 80.78% | 83.44% | 53.85% | 65.00% | — | — | — / — |
| `pra_dev150_e4b_gap` | `matched_subset_projection` | `hist` | `BAAI/bge-reranker-v2-m3` | 77.87% | 78.23% | 80.89% | 46.15% | 55.00% | — | — | — / — |
| `pra_dev150_26b_gap` | `matched_subset_projection` | `hist` | `BAAI/bge-reranker-v2-m3` | 75.74% | 80.35% | 80.89% | 53.85% | 55.00% | — | — | — / — |
| `prb_dev150_fts_only` | `matched_subset_projection` | `hist` | `BAAI/bge-reranker-v2-m3` | 80.00% | 82.48% | 83.01% | 61.54% | 55.00% | — | — | — / — |
| `prb_dev150_qwen3_rr_06b` | `matched_subset_projection` | `hist` | `Qwen3-Reranker-0.6B` | 69.86% | 72.34% | 72.87% | 53.85% | 50.00% | — | — | — / — |
| `prb_dev150_qwen3_rr_06b_v2` | `matched_subset_projection` | `hist` | `Qwen3-Reranker-0.6B` | 83.19% | 86.74% | 87.98% | 76.92% | 55.00% | — | — | — / — |
| `prb_dev150_fts_only_v3` | `matched_subset_projection` | `hist` | `BAAI/bge-reranker-v2-m3` | 81.06% | 85.67% | 87.27% | 76.92% | 55.00% | — | — | — / — |
| `prb_dev150_fts_only_v5` | `matched_subset_projection` | `hist` | `BAAI/bge-reranker-v2-m3` | 83.19% | 85.67% | 87.27% | 76.92% | 55.00% | — | — | — / — |
| `tier1a_dev50` | `direct_run` | `unknown` | `BAAI/bge-reranker-v2-m3` | 81.28% | 83.97% | 85.57% | 69.23% | 65.00% | 4343.4 | 12433.5 | 1 / 0 |
| `tier1a_dev150` | `matched_subset_projection` | `hist` | `BAAI/bge-reranker-v2-m3` | 81.28% | 81.84% | 87.70% | 61.54% | 65.00% | — | — | — / — |
| `tier1a_optb_dev50` | `direct_run` | `unknown` | `BAAI/bge-reranker-v2-m3` | 81.28% | 83.97% | 87.70% | 69.23% | 65.00% | 4338.5 | 12450.0 | 0 / 0 |
| `tier1a_optb_dev150` | `matched_subset_projection` | `hist` | `BAAI/bge-reranker-v2-m3` | 81.28% | 83.97% | 87.70% | 69.23% | 65.00% | — | — | — / — |

## Split: `dev150` (`29` runs)

| Run Tag | Kind | Git | Reranker / Config | R@5 | R@10 | R@20 | Semantic R@10 | Comp R@10 | Ag P50 ms | Ag P95 ms | Fail / ACL |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `dev_zeroshot` | `direct_run` | `unknown` | `BAAI/bge-reranker-v2-m3` | 42.84% | 49.60% | 50.84% | 15.79% | 44.44% | — | — | — / 0 |
| `dev` | `direct_run` | `unknown` | `BAAI/bge-reranker-v2-m3` | 57.77% | 62.48% | 63.98% | 34.21% | 58.61% | — | — | — / 0 |
| `pr2_agentic` | `direct_run` | `unknown` | `BAAI/bge-reranker-v2-m3` | 68.74% | 76.37% | 77.24% | 63.16% | 62.78% | 2459.2 | 4902.6 | — / 0 |
| `pr91_iter1` | `direct_run` | `unknown` | `BAAI/bge-reranker-v2-m3` | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 1871.3 | 2237.3 | 0 / 0 |
| `pr91_v4` | `direct_run` | `unknown` | `BAAI/bge-reranker-v2-m3` | 70.72% | 77.17% | 77.26% | 57.89% | 53.06% | 13197.5 | 19930.1 | 8 / 0 |
| `ablate_nollm_devfull` | `direct_run` | `unknown` | `BAAI/bge-reranker-v2-m3` | 72.01% | 75.46% | 79.92% | 57.89% | 58.61% | 3448.3 | 4480.0 | 0 / 0 |
| `ablate_llm_devfull` | `direct_run` | `unknown` | `BAAI/bge-reranker-v2-m3` | 70.78% | 78.46% | 80.52% | 60.53% | 53.06% | 18257.1 | 23601.5 | 0 / 0 |
| `pr1_head_dev150` | `direct_run` | `unknown` | `BAAI/bge-reranker-v2-m3` | 72.01% | 75.46% | 79.92% | 57.89% | 58.61% | 3388.0 | 4592.7 | 0 / 0 |
| `pr2_dev150_cap96` | `direct_run` | `unknown` | `BAAI/bge-reranker-v2-m3` | 70.06% | 73.09% | 74.14% | 55.26% | 57.92% | 1967.0 | 3387.3 | 0 / 0 |
| `pr2_dev150_cap180` | `direct_run` | `unknown` | `BAAI/bge-reranker-v2-m3` | 71.43% | 77.41% | 80.52% | 60.53% | 62.78% | 3096.5 | 4057.8 | 0 / 0 |
| `pr2_dev150_cap96_v2` | `direct_run` | `unknown` | `BAAI/bge-reranker-v2-m3` | 69.43% | 73.28% | 74.61% | 52.63% | 60.69% | 1868.9 | 2729.7 | 0 / 0 |
| `pr2_dev150_cap180_v2` | `direct_run` | `unknown` | `BAAI/bge-reranker-v2-m3` | 72.22% | 76.91% | 81.12% | 60.53% | 62.78% | 3034.8 | 8031.4 | 0 / 0 |
| `pr2_dev150_cap128` | `direct_run` | `unknown` | `BAAI/bge-reranker-v2-m3` | 71.56% | 75.68% | 78.28% | 60.53% | 58.61% | 2687.5 | 4313.5 | 0 / 0 |
| `pr2_dev150_cap180_ps4` | `direct_run` | `unknown` | `BAAI/bge-reranker-v2-m3` | 73.28% | 77.67% | 80.79% | 60.53% | 60.69% | 3149.4 | 4316.8 | 0 / 0 |
| `pr3_dev150_selective` | `direct_run` | `unknown` | `BAAI/bge-reranker-v2-m3` | 72.64% | 78.54% | 81.55% | 60.53% | 64.44% | 14098.6 | 22512.3 | 0 / 0 |
| `pr3_dev150_v2` | `direct_run` | `unknown` | `BAAI/bge-reranker-v2-m3` | 71.56% | 77.64% | 80.86% | 60.53% | 60.28% | 4283.8 | 19160.9 | 0 / 0 |
| `pr3_dev150_v3` | `direct_run` | `unknown` | `BAAI/bge-reranker-v2-m3` | 72.93% | 78.80% | 81.54% | 63.16% | 64.44% | 4696.3 | 17993.1 | 0 / 0 |
| `pr3_dev150_v4` | `direct_run` | `unknown` | `BAAI/bge-reranker-v2-m3` | 73.00% | 80.22% | 82.88% | 63.16% | 64.44% | 4446.5 | 17048.1 | 0 / 0 |
| `pr6_dev150_v1` | `direct_run` | `unknown` | `BAAI/bge-reranker-v2-m3` | 71.51% | 77.31% | 80.84% | 57.89% | 62.78% | 6122.9 | 61091.2 | 0 / 0 |
| `pr6_restore_nollm_verify` | `direct_run` | `unknown` | `BAAI/bge-reranker-v2-m3` | 73.14% | 78.16% | 82.24% | 60.53% | 66.11% | 3844.0 | 5315.9 | 0 / 0 |
| `pra_dev150_e4b_gap` | `direct_run` | `unknown` | `BAAI/bge-reranker-v2-m3` | 73.07% | 77.31% | 80.68% | 57.89% | 62.78% | 4655.9 | 13139.2 | 0 / 0 |
| `pra_dev150_26b_gap` | `direct_run` | `unknown` | `BAAI/bge-reranker-v2-m3` | 73.78% | 79.44% | 82.10% | 60.53% | 62.78% | 4707.1 | 19002.6 | 0 / 0 |
| `prb_dev150_fts_only` | `direct_run` | `unknown` | `BAAI/bge-reranker-v2-m3` | 74.61% | 79.97% | 82.81% | 63.16% | 58.61% | 4646.6 | 18239.2 | 0 / 0 |
| `prb_dev150_qwen3_rr_06b` | `direct_run` | `unknown` | `Qwen3-Reranker-0.6B` | 57.61% | 61.76% | 63.94% | 44.74% | 16.67% | 8613.6 | 52628.5 | 0 / 0 |
| `prb_dev150_qwen3_rr_06b_v2` | `direct_run` | `unknown` | `Qwen3-Reranker-0.6B` | 75.56% | 79.47% | 82.78% | 65.79% | 60.69% | 6300.9 | 24132.1 | 0 / 0 |
| `prb_dev150_fts_only_v3` | `direct_run` | `unknown` | `BAAI/bge-reranker-v2-m3` | 74.70% | 80.50% | 83.52% | 68.42% | 62.78% | 4596.0 | 18353.3 | 0 / 0 |
| `prb_dev150_fts_only_v5` | `direct_run` | `unknown` | `BAAI/bge-reranker-v2-m3` | 74.70% | 80.50% | 83.52% | 68.42% | 62.78% | 4712.0 | 17310.1 | 0 / 0 |
| `tier1a_dev150` | `direct_run` | `unknown` | `BAAI/bge-reranker-v2-m3` | 74.06% | 77.72% | 82.86% | 65.79% | 64.03% | 7807.2 | 22105.0 | 2 / 0 |
| `tier1a_optb_dev150` | `direct_run` | `unknown` | `BAAI/bge-reranker-v2-m3` | 73.35% | 78.43% | 82.15% | 65.79% | 64.03% | 5026.5 | 14736.3 | 0 / 0 |

## Split: `test350_blind` (`6` runs)

| Run Tag | Kind | Git | Reranker / Config | R@5 | R@10 | R@20 | Semantic R@10 | Comp R@10 | Ag P50 ms | Ag P95 ms | Fail / ACL |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `test_zeroshot` | `direct_run` | `unknown` | `BAAI/bge-reranker-v2-m3` | 41.62% | 48.11% | 51.66% | 16.09% | 27.62% | — | — | — / 0 |
| `test` | `direct_run` | `unknown` | `BAAI/bge-reranker-v2-m3` | 59.64% | 63.33% | 67.04% | 31.03% | 32.70% | — | — | — / 0 |
| `pr2_agentic` | `direct_run` | `unknown` | `BAAI/bge-reranker-v2-m3` | 63.45% | 68.29% | 72.49% | 41.38% | 32.70% | 2537.2 | 4292.2 | — / 0 |
| `pipeshub_v1_test350` | `direct_run` | `unknown` | `BAAI/bge-reranker-v2-m3` | 67.48% | 71.57% | 75.95% | 44.83% | 47.09% | 18413.3 | 23169.9 | 2 / 0 |
| `nollm_gatefix_test350` | `direct_run` | `unknown` | `BAAI/bge-reranker-v2-m3` | 65.48% | 68.28% | 72.25% | 41.38% | 41.77% | 3660.4 | 4875.8 | 0 / 0 |
| `v120_final_qwen38` | `direct_run` | `unknown` | `BAAI/bge-reranker-v2-m3` | 68.25% | 72.42% | 75.77% | 48.28% | 46.23% | 5971.3 | 64274.7 | 0 / 0 |
