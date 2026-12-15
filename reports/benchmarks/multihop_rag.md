# Benchmark Ledger — `multihop_rag`

Append-only ledger generated from `.jsonl` runs. Each `split_id` sits in its own table so subsets (`dev50`, `dev150`, `test350_blind`) are never mixed.

## Split: `mh_dev40` (`10` runs)

| Date (UTC) | Run Tag | Git / PR / Tag | Rubric | Synth / Judge | R@10 | R@20 | Overall | Corr | Comp | Doc Rec | Extra | FB/ACL | Verdict | What Changed & Why |
|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| 2026-12-03 12:06Z | `pr91_v4_dev40` | `473e4567` · PR #101 · `v1.1.1+` | `onyx_2stage` | `Gemma-4-26B-A4B / mlx-community/Qwen3-8B-4bit` | 94.44% | 96.67% | 80.00% | 80.00% | 80.00% | 71.67% | 1.275 | — / 0 | `ABLATION` | Bounded-LLM AgenticDocRetriever + MATERIALIZED GIN scan limit=3000 |
| 2026-12-03 13:41Z | `pr91_v5_dev40` | `473e4567` · PR #101 · `v1.1.1+` | `onyx_2stage` | `Gemma-4-26B-A4B / mlx-community/Qwen3-8B-4bit` | 94.44% | 97.78% | 82.50% | 82.50% | 85.00% | 71.11% | 1.125 | — / 0 | `ABLATION` | Bounded-LLM AgenticDocRetriever + MATERIALIZED GIN scan limit=3000 |
| 2026-12-03 14:33Z | `pr91_v6_dev40` | `473e4567` · PR #101 · `v1.1.1+` | `onyx_2stage` | `Gemma-4-26B-A4B / mlx-community/Qwen3-8B-4bit` | — | — | 80.00% | 80.00% | 87.50% | 63.06% | 0.450 | — / — | `ABLATION` | Bounded-LLM AgenticDocRetriever + MATERIALIZED GIN scan limit=3000 |
| 2026-12-04 02:10Z | `fulldoc_v4` | `5965a817` · PR #102 · `v1.1.1+` | `onyx_2stage` | `Qwen3.8-27B-4bit / mlx-community/Qwen3.8-27B-4bit` | 87.50% | 93.61% | 72.50% | 72.50% | 72.50% | 61.67% | 1.225 | — / 0 | `PROMOTED` | Full-document envelope hydration + Qwen3.8-27B-4bit BYO & Gemma-4 judge |
| 2026-12-04 10:51Z | `pipeshub_v1_mh40` | `e83d14eb` · PR #104 · `v1.1.1+` | `onyx_2stage` | `Qwen3.8-27B-4bit / mlx-community/Qwen3.8-27B-4bit` | 93.61% | 96.94% | 72.50% | 72.50% | 72.50% | 60.00% | 1.175 | — / 0 | `PROMOTED` | Source-modality routing, stratified rerank pool & adaptive hydration |
| 2026-12-08 16:04Z | `v120_final_mh40` | `57b09284` · PR #126/#127 · `v1.1.1+` | `onyx_2stage` | `Qwen3.8-27B-4bit / mlx-community/Qwen3.8-27B-4bit` | 92.50% | 96.94% | 80.00% | 80.00% | 80.00% | 61.94% | 0.433 | — / 0 | `PASS_GATE` | Frozen 57b09284 post-PR-5 SSE/KV-cache $0 qualification (blind Test-350 / MH) |
| 2026-12-10 08:03Z | `prc_mh_dev40_qwen38` | `1c7d3ba2` · PR #130 (PR-C) · `v1.1.1+` | `onyx_2stage` | `Qwen3.8-27B-4bit / mlx-community/gemma-4-26b-a4b-it-4bit` | 92.50% | 95.83% | 82.50% | 82.50% | 82.50% | 64.44% | 0.600 | — / 0 | `PROMOTED` | PR-C multi-doc promotion, hit-ordinal hydration & metadata timestamps |
| 2026-12-10 08:04Z | `prc_mh_dev40_qwen38` | `1c7d3ba2` · PR #130 (PR-C) · `v1.1.1+` | `compact` | `Qwen3.8-27B-4bit / mlx-community/gemma-4-26b-a4b-it-4bit` | 92.50% | 95.83% | 82.50% | 82.50% | 82.50% | 64.44% | 0.600 | — / 0 | `PROMOTED` | PR-C multi-doc promotion, hit-ordinal hydration & metadata timestamps |
| 2026-12-10 19:43Z | `prd_mh_dev40_qwen38` | `46d72880` · PR #131 (PR-D) · `v1.1.1+` | `onyx_2stage` | `Qwen3.8-27B-4bit / mlx-community/gemma-4-26b-a4b-it-4bit` | 92.50% | 95.83% | 82.50% | 82.50% | 82.50% | 58.33% | 0.833 | — / 0 | `PROMOTED` | PR-D ECS-307 same-entity supersession, Ubuntu CI & post-GA scorecard sync |
| 2026-12-10 19:44Z | `prd_mh_dev40_qwen38` | `46d72880` · PR #131 (PR-D) · `v1.1.1+` | `compact` | `Qwen3.8-27B-4bit / mlx-community/gemma-4-26b-a4b-it-4bit` | 92.50% | 95.83% | 82.50% | 82.50% | 82.50% | 58.33% | 0.833 | — / 0 | `PROMOTED` | PR-D ECS-307 same-entity supersession, Ubuntu CI & post-GA scorecard sync |

## Split: `mh_160_blind` (`6` runs)

| Date (UTC) | Run Tag | Git / PR / Tag | Rubric | Synth / Judge | R@10 | R@20 | Overall | Corr | Comp | Doc Rec | Extra | FB/ACL | Verdict | What Changed & Why |
|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| 2026-12-02 02:34Z | `stage0` | `9743c69c` · PR #88 · `v1.1.1+` | `onyx_2stage` | `Gemma-4-26B-A4B / mlx-community/Qwen3-8B-4bit` | 88.75% | 94.51% | 80.62% | 80.62% | 90.00% | 52.99% | 1.006 | — / 0 | `BASELINE` | 512k (2.1M-chunk) PG17 LEAKPROOF FTS + HNSW Stage-0 baseline |
| 2026-12-02 11:11Z | `pr2_agentic` | `371d9a25` · PR #89 · `v1.1.1+` | `onyx_2stage` | `Gemma-4-26B-A4B / mlx-community/Qwen3-8B-4bit` | 90.07% | 98.61% | 76.88% | 76.88% | 87.50% | 45.07% | 0.469 | — / 0 | `PROMOTED` | Tier-1 deterministic AgenticDocRetriever multi-hop recall + Onyx exporter |
| 2026-12-02 21:25Z | `pr3_rslora` | `dca56044` · PR #90 · `v1.1.1+` | `onyx_2stage` | `Gemma-4-26B-A4B / mlx-community/Qwen3-8B-4bit` | 90.07% | 98.61% | 70.62% | 70.62% | 81.25% | 46.74% | 0.619 | — / 0 | `REJECTED` | 54-row prose rsLoRA+DPO; quarantined due to -10.0pp MultiHopRAG OOD drop |
| 2026-12-09 08:54Z | `v120_final_mh160` | `57b09284` · PR #126/#127 · `v1.1.1+` | `onyx_2stage` | `Qwen3.8-27B-4bit / mlx-community/Qwen3.8-27B-4bit` | 90.35% | 97.92% | 73.75% | 73.75% | 74.38% | 56.60% | 0.467 | — / 0 | `SEALED_HOLDOUT` | Frozen 57b09284 post-PR-5 SSE/KV-cache $0 qualification (blind Test-350 / MH) |
| 2026-12-15 03:23Z | `v131_post138_blind_mh160` | `3dd59732` · PR #138 · `v1.1.1+` | `compact` | `mlx-community/Qwen3.8-27B-4bit / mlx-community/gemma-4-26b-a4b-it-4bit` | 90.00% | 97.64% | 70.00% | 70.00% | 70.62% | 42.99% | 0.425 | — / 0 | `SEALED_HOLDOUT` | Post-PR #138 sealed blind MultiHopRAG-160 qualification (Tier 1A+1B+2 + B=6 compact wire) |
| 2026-12-15 03:23Z | `v131_post138_blind_mh160` | `3dd59732` · PR #138 · `v1.1.1+` | `onyx_2stage` | `mlx-community/Qwen3.8-27B-4bit / mlx-community/gemma-4-26b-a4b-it-4bit` | 90.00% | 97.64% | 68.12% | 70.00% | 68.12% | 42.99% | 0.425 | — / 0 | `SEALED_HOLDOUT` | Post-PR #138 sealed blind MultiHopRAG-160 qualification (Tier 1A+1B+2 + B=6 compact wire) |
