# Benchmark Ledger — `multihop_rag`

Append-only ledger generated from `.jsonl` runs. Each `split_id` sits in its own table so subsets (`dev50`, `dev150`, `test350_blind`) are never mixed.

## Split: `mh_dev40` (`10` runs)

| Run Tag | Rubric | Synth / Judge | R@10 | R@20 | Overall | Doc Recall | Extra Docs | FB / ACL |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `pr91_v4_dev40` | `onyx_2stage` | `— / mlx-community/Qwen3-8B-4bit` | — | — | 80.00% | 71.67% | 1.275 | — / — |
| `pr91_v5_dev40` | `onyx_2stage` | `— / mlx-community/Qwen3-8B-4bit` | — | — | 82.50% | 71.11% | 1.125 | — / — |
| `pr91_v6_dev40` | `onyx_2stage` | `— / mlx-community/Qwen3-8B-4bit` | — | — | 80.00% | 63.06% | 0.450 | — / — |
| `fulldoc_v4` | `onyx_2stage` | `— / mlx-community/Qwen3.8-27B-4bit` | — | — | 72.50% | 61.67% | 1.225 | — / — |
| `pipeshub_v1_mh40` | `onyx_2stage` | `— / mlx-community/Qwen3.8-27B-4bit` | — | — | 72.50% | 60.00% | 1.175 | — / — |
| `v120_final_mh40` | `onyx_2stage` | `— / mlx-community/Qwen3.8-27B-4bit` | — | — | 80.00% | 61.94% | 0.433 | — / — |
| `prc_mh_dev40_qwen38` | `onyx_2stage` | `— / mlx-community/gemma-4-26b-a4b-it-4bit` | — | — | 82.50% | 64.44% | 0.600 | — / — |
| `prc_mh_dev40_qwen38` | `compact` | `— / mlx-community/gemma-4-26b-a4b-it-4bit` | — | — | 82.50% | 64.44% | 0.600 | — / — |
| `prd_mh_dev40_qwen38` | `onyx_2stage` | `— / mlx-community/gemma-4-26b-a4b-it-4bit` | — | — | 82.50% | 58.33% | 0.833 | — / — |
| `prd_mh_dev40_qwen38` | `compact` | `— / mlx-community/gemma-4-26b-a4b-it-4bit` | — | — | 82.50% | 58.33% | 0.833 | — / — |

## Split: `mh_160_blind` (`4` runs)

| Run Tag | Rubric | Synth / Judge | R@10 | R@20 | Overall | Doc Recall | Extra Docs | FB / ACL |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `stage0` | `onyx_2stage` | `— / mlx-community/Qwen3-8B-4bit` | — | — | 80.62% | 52.99% | 1.006 | — / — |
| `pr2_agentic` | `onyx_2stage` | `— / mlx-community/Qwen3-8B-4bit` | — | — | 76.88% | 45.07% | 0.469 | — / — |
| `pr3_rslora` | `onyx_2stage` | `— / mlx-community/Qwen3-8B-4bit` | — | — | 70.62% | 46.74% | 0.619 | — / — |
| `v120_final_mh160` | `onyx_2stage` | `— / mlx-community/Qwen3.8-27B-4bit` | — | — | 73.75% | 56.60% | 0.467 | — / — |
