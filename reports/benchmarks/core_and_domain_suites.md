# Benchmark Ledger — `core_and_domain_suites`

Append-only ledger generated from `.jsonl` runs. Each `split_id` sits in its own table so subsets (`dev50`, `dev150`, `test350_blind`) are never mixed.

## Split: `m6_pg17` (`1` runs)

| Date (UTC) | Run Tag | Git / PR / Tag | Stage | Verdict | Key Metrics & What/Why | Source Artifact |
|---|---|---|---|---|---|---|
| 2026-11-29 16:06Z | `m6_eval_report` | `fb086003` · PR #86 · `v1.1.1` | `e2e` | `PROMOTED` | PG17 6-gate eval (Sufficiency 100%, Recall@5 100%, RBAC 22/22, PI 22/22) | `reports/m6_eval_report.json` |

## Split: `wiki_10k` (`1` runs)

| Date (UTC) | Run Tag | Git / PR / Tag | Stage | Verdict | Key Metrics & What/Why | Source Artifact |
|---|---|---|---|---|---|---|
| 2026-12-02 22:32Z | `enterprise_wiki_10k_qualification` | `dca56044` · PR #90 · `v1.1.1+` | `e2e` | `PROMOTED` | 10K Enterprise Wiki (noise 12/12, v3 27/27, conflict 10/10, RBAC 12/12) | `reports/enterprise_wiki_10k_qualification.json` |

## Split: `polyglot_50repo` (`1` runs)

| Date (UTC) | Run Tag | Git / PR / Tag | Stage | Verdict | Key Metrics & What/Why | Source Artifact |
|---|---|---|---|---|---|---|
| 2026-11-08 00:13Z | `polyglot_unseen_v2_benchmark` | `43b1c463` · PR #54 · `v1.0.0` | `e2e` | `PROMOTED` | 50-repo polyglot scale (Recall@5 59/60 = 98.33%, 92.66% token savings) | `reports/polyglot_unseen_v2_benchmark.json` |

## Split: `unseen_30pr` (`1` runs)

| Date (UTC) | Run Tag | Git / PR / Tag | Stage | Verdict | Key Metrics & What/Why | Source Artifact |
|---|---|---|---|---|---|---|
| 2026-11-07 21:49Z | `unseen_repo_ab_report` | `43b1c463` · PR #54 · `v1.0.0` | `e2e` | `PROMOTED` | 30-PR unseen httpx/click A/B (File & Symbol Recall@5 30/30, 81.96% token savings) | `reports/unseen_repo_ab_report.json` |

## Split: `de_holdout_40` (`1` runs)

| Date (UTC) | Run Tag | Git / PR / Tag | Stage | Verdict | Key Metrics & What/Why | Source Artifact |
|---|---|---|---|---|---|---|
| 2026-11-14 18:02Z | `data_engineering_scout_benchmark` | `43b1c463` · PR #54 · `v1.0.0` | `e2e` | `PROMOTED` | Data engineering holdout (Recall@5 37/40 = 92.50%, 99.81% token savings) | `reports/data_engineering_scout_benchmark.json` |

## Split: `m7_rslora_metal` (`1` runs)

| Date (UTC) | Run Tag | Git / PR / Tag | Stage | Verdict | Key Metrics & What/Why | Source Artifact |
|---|---|---|---|---|---|---|
| 2026-11-29 16:06Z | `m7_qlora_benchmark_report` | `fb086003` · PR #86 · `v1.1.1` | `e2e` | `PROMOTED` | Empirical Metal GPU M7 rsLoRA (schema 100%, Recall@5 100%, 67.67 tok/s) | `reports/m7_qlora_benchmark_report.json` |
