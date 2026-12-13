# Benchmark Ledger — `core_and_domain_suites`

Append-only ledger generated from `.jsonl` runs. Each `split_id` sits in its own table so subsets (`dev50`, `dev150`, `test350_blind`) are never mixed.

## Split: `m6_pg17` (`1` runs)

| Run Tag | Stage | Notes / Key Metrics | Source Artifact |
|---|---|---|---|
| `m6_eval_report` | `e2e` | PG17 6-gate eval (Sufficiency 100%, Recall@5 100%, RBAC 22/22, PI 22/22) | `reports/m6_eval_report.json` |

## Split: `wiki_10k` (`1` runs)

| Run Tag | Stage | Notes / Key Metrics | Source Artifact |
|---|---|---|---|
| `enterprise_wiki_10k_qualification` | `e2e` | 10K Enterprise Wiki (noise 12/12, v3 27/27, conflict 10/10, RBAC 12/12) | `reports/enterprise_wiki_10k_qualification.json` |

## Split: `polyglot_50repo` (`1` runs)

| Run Tag | Stage | Notes / Key Metrics | Source Artifact |
|---|---|---|---|
| `polyglot_unseen_v2_benchmark` | `e2e` | 50-repo polyglot scale (Recall@5 59/60 = 98.33%, 92.66% token savings) | `reports/polyglot_unseen_v2_benchmark.json` |

## Split: `unseen_30pr` (`1` runs)

| Run Tag | Stage | Notes / Key Metrics | Source Artifact |
|---|---|---|---|
| `unseen_repo_ab_report` | `e2e` | 30-PR unseen repo A/B (File & Symbol Recall@5 30/30, 81.96% token savings) | `reports/unseen_repo_ab_report.json` |

## Split: `de_holdout_40` (`1` runs)

| Run Tag | Stage | Notes / Key Metrics | Source Artifact |
|---|---|---|---|
| `data_engineering_scout_benchmark` | `e2e` | Data engineering holdout (Recall@5 37/40 = 92.50%, 99.81% token savings) | `reports/data_engineering_scout_benchmark.json` |

## Split: `m7_rslora_metal` (`1` runs)

| Run Tag | Stage | Notes / Key Metrics | Source Artifact |
|---|---|---|---|
| `m7_qlora_benchmark_report` | `e2e` | Empirical Metal GPU M7 rsLoRA (schema 100%, Recall@5 100%, 67.67 tok/s) | `reports/m7_qlora_benchmark_report.json` |
