# Enterprise Context Scout — Longitudinal Baseline Comparison (`v1.1.1`)

- **Current Snapshot:** `v1.1.1` (`v1.1.1`, `8195fb06`)
- **Reference Snapshot:** `v1.1.0`
- **Captured At (UTC):** `2026-11-29T15:16:29.800468+00:00`
- **Host Profile:** `Apple M5 Pro` | `48.0 GiB RAM` | `PostgreSQL 17.12` | `MLX=0.32.4`
- **Summary vs `v1.1.0`:** `18` improved, `0` measured, `41` unchanged, `17` regressed
- **Hard SLA Gate:** `PASS (0 violations)`

## 1. Quality & Grounding

| Metric | Unit | Initial | Before | After | Delta | % Change | Verdict | SLA |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- | :--- |
| `m6_sufficiency_pct` | `%` | `100.0` | `100.0` | `100.0` | `+0` | `+0.00%` | `UNCHANGED` | PASS (`>= 85.0`) |
| `file_recall_at_5_pct` | `%` | `100.0` | `100.0` | `100.0` | `+0` | `+0.00%` | `UNCHANGED` | PASS (`>= 90.0`) |
| `symbol_recall_at_5_pct` | `%` | `100.0` | `100.0` | `100.0` | `+0` | `+0.00%` | `UNCHANGED` | PASS (`>= 90.0`) |
| `citation_faithfulness_pct` | `%` | `100.0` | `100.0` | `100.0` | `+0` | `+0.00%` | `UNCHANGED` | PASS (`>= 100.0`) |
| `unscripted_eval_pass_pct` | `%` | `100.0` | `100.0` | `100.0` | `+0` | `+0.00%` | `UNCHANGED` | PASS (`>= 100.0`) |
| `authenticity_suite_pass_pct` | `%` | `100.0` | `100.0` | `100.0` | `+0` | `+0.00%` | `UNCHANGED` | PASS (`>= 100.0`) |
| `wiki_10k_table_lookup_pct` | `%` | `100.0` | `100.0` | `100.0` | `+0` | `+0.00%` | `UNCHANGED` | PASS (`>= 95.0`) |
| `wiki_10k_noise_rejection_pct` | `%` | `100.0` | `100.0` | `100.0` | `+0` | `+0.00%` | `UNCHANGED` | PASS (`>= 95.0`) |
| `wiki_10k_rbac_precision_pct` | `%` | `100.0` | `100.0` | `100.0` | `+0` | `+0.00%` | `UNCHANGED` | PASS (`>= 100.0`) |

## 2. Security & Governance

| Metric | Unit | Initial | Before | After | Delta | % Change | Verdict | SLA |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- | :--- |
| `eval01_zero_spend_abstention_pct` | `%` | `100.0` | `100.0` | `100.0` | `+0` | `+0.00%` | `UNCHANGED` | PASS (`>= 100.0`) |
| `eval01_clopper_pearson_95_lower_pct` | `%` | `99.0064` | `99.0064` | `99.0064` | `+0` | `+0.00%` | `UNCHANGED` | PASS (`>= 98.5`) |
| `eval04_wrongful_refusal_pct` | `%` | `0.0` | `0.0` | `0.0` | `+0` | — | `UNCHANGED` | PASS (`<= 1.0`) |
| `pg17_force_rls_tables` | `count` | `23.0` | `23.0` | `23.0` | `+0` | `+0.00%` | `UNCHANGED` | PASS (`>= 23.0`) |
| `prompt_injection_block_pct` | `%` | `100.0` | `100.0` | `100.0` | `+0` | `+0.00%` | `UNCHANGED` | PASS (`>= 100.0`) |
| `ast_mutation_kill_rate_pct` | `%` | `88.67` | `88.71` | `88.71` | `+0` | `+0.00%` | `UNCHANGED` | PASS (`>= 85.0`) |
| `open_dependabot_cves` | `count` | `0.0` | `0.0` | `0.0` | `+0` | — | `UNCHANGED` | PASS (`<= 0.0`) |

## 3. Latency SLAs (ms)

| Metric | Unit | Initial | Before | After | Delta | % Change | Verdict | SLA |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- | :--- |
| `health_live_p50_ms` | `ms` | `1.268` | `1.23` | `1.297` | `+0.067` | `+5.45%` | `REGRESSED` | PASS (`<= 50.0`) |
| `health_live_p95_ms` | `ms` | `3.689` | `3.618` | `3.813` | `+0.195` | `+5.39%` | `REGRESSED` | PASS (`<= 100.0`) |
| `health_ready_p50_ms` | `ms` | `5.591` | `5.523` | `5.777` | `+0.254` | `+4.60%` | `REGRESSED` | PASS (`<= 100.0`) |
| `health_ready_p95_ms` | `ms` | `21.652` | `11.291` | `11.187` | `-0.104` | `-0.92%` | `IMPROVED` | PASS (`<= 250.0`) |
| `pg17_hybrid_rrf_p50_ms` | `ms` | `60.743` | `66.394` | `68.331` | `+1.937` | `+2.92%` | `REGRESSED` | PASS |
| `pg17_hybrid_rrf_p95_ms` | `ms` | `75.915` | `77.944` | `87.241` | `+9.297` | `+11.93%` | `REGRESSED` | PASS (`<= 350.0`) |
| `pg17_hybrid_rrf_p99_ms` | `ms` | `83.239` | `83.999` | `100.829` | `+16.83` | `+20.04%` | `REGRESSED` | PASS (`<= 500.0`) |
| `pg17_2hop_ast_cte_p50_ms` | `ms` | `3.085` | `3.306` | `3.397` | `+0.091` | `+2.75%` | `REGRESSED` | PASS |
| `pg17_2hop_ast_cte_p95_ms` | `ms` | `5.217` | `4.903` | `5.268` | `+0.365` | `+7.44%` | `REGRESSED` | PASS (`<= 200.0`) |
| `pg17_2hop_ast_cte_p99_ms` | `ms` | `5.853` | `4.953` | `5.579` | `+0.626` | `+12.64%` | `REGRESSED` | PASS (`<= 200.0`) |
| `git_merkle_diff_p50_ms` | `ms` | `5.018` | `4.925` | `5.799` | `+0.874` | `+17.75%` | `REGRESSED` | PASS |
| `git_merkle_diff_p95_ms` | `ms` | `24.458` | `17.988` | `17.101` | `-0.887` | `-4.93%` | `IMPROVED` | PASS (`<= 50.0`) |
| `git_merkle_diff_p99_ms` | `ms` | `42.378` | `29.874` | `27.244` | `-2.63` | `-8.80%` | `IMPROVED` | PASS (`<= 100.0`) |
| `guardrail_50kb_scan_ms` | `ms` | `11.539` | `11.092` | `12.249` | `+1.157` | `+10.43%` | `REGRESSED` | PASS (`<= 250.0`) |
| `offline_sse_ttfe_ms` | `ms` | `827.383` | `197.978` | `172.78` | `-25.198` | `-12.73%` | `IMPROVED` | PASS (`<= 500.0`) |
| `offline_sse_full_pack_ms` | `ms` | `2583.427` | `2211.101` | `2046.192` | `-164.909` | `-7.46%` | `IMPROVED` | PASS (`<= 5000.0`) |
| `live_mlx_sse_ttfe_ms` | `ms` | `5671.207` | `1944.36` | `2018.616` | `+74.256` | `+3.82%` | `REGRESSED` | PASS |
| `live_mlx_sse_full_pack_ms` | `ms` | `16315.398` | `10639.972` | `10422.594` | `-217.378` | `-2.04%` | `IMPROVED` | PASS |

## 4. Concurrency & Throughput

| Metric | Unit | Initial | Before | After | Delta | % Change | Verdict | SLA |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- | :--- |
| `concurrent_multitenant_burst_rps` | `rps` | `119.37` | `17.38` | `17.88` | `+0.5` | `+2.88%` | `IMPROVED` | PASS (`>= 5.0`) |
| `concurrent_error_pct` | `%` | `0.0` | `0.0` | `0.0` | `+0` | — | `UNCHANGED` | PASS (`<= 0.0`) |
| `cross_tenant_leak_count` | `count` | `0.0` | `0.0` | `0.0` | `+0` | — | `UNCHANGED` | PASS (`<= 0.0`) |
| `pg17_pool_checkout_wait_p95_ms` | `ms` | `1.289` | `1.233` | `1.348` | `+0.115` | `+9.33%` | `REGRESSED` | PASS (`<= 500.0`) |
| `indexing_worker_files_per_sec` | `files/s` | `1604.16` | `1542.99` | `1628.82` | `+85.83` | `+5.56%` | `IMPROVED` | PASS (`>= 5.0`) |
| `indexing_worker_chunks_per_sec` | `chunks/s` | `3208.32` | `3085.97` | `3257.64` | `+171.67` | `+5.56%` | `IMPROVED` | PASS (`>= 10.0`) |

## 5. FinOps & Token Economics

| Metric | Unit | Initial | Before | After | Delta | % Change | Verdict | SLA |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- | :--- |
| `frontier_token_savings_pct` | `%` | `91.36` | `91.58` | `91.89` | `+0.31` | `+0.34%` | `IMPROVED` | PASS (`>= 80.0`) |
| `median_context_pack_tokens` | `tokens` | `11604.9` | `11860.3` | `11896.1` | `+35.8` | `+0.30%` | `REGRESSED` | PASS (`<= 18000.0`) |
| `paid_tokens_on_abstention` | `tokens` | `0.0` | `0.0` | `0.0` | `+0` | — | `UNCHANGED` | PASS (`<= 0.0`) |
| `estimated_frontier_usd_per_1k_queries` | `USD` | `10.623` | `10.815` | `10.842` | `+0.027` | `+0.25%` | `REGRESSED` | PASS |

## 6. Resource & Container Footprint

| Metric | Unit | Initial | Before | After | Delta | % Change | Verdict | SLA |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- | :--- |
| `docker_api_image_mib` | `MiB` | `1896.16` | `1896.37` | `1896.41` | `+0.04` | `+0.00%` | `UNCHANGED` | PASS (`<= 2048.0`) |
| `docker_worker_image_mib` | `MiB` | `1871.42` | `1871.61` | `1871.67` | `+0.06` | `+0.00%` | `UNCHANGED` | PASS (`<= 2048.0`) |
| `docker_sidecar_image_mib` | `MiB` | `348.92` | `349.13` | `349.18` | `+0.05` | `+0.01%` | `UNCHANGED` | PASS (`<= 1024.0`) |
| `docker_webui_image_mib` | `MiB` | `96.55` | `96.55` | `96.55` | `+0` | `+0.00%` | `UNCHANGED` | PASS (`<= 512.0`) |
| `python_peak_rss_mib` | `MiB` | `13139.73` | `1367.2` | `1367.88` | `+0.68` | `+0.05%` | `REGRESSED` | PASS (`<= 4096.0`) |
| `metal_gpu_active_plus_cache_peak_mib` | `MiB` | `14336.8` | `14003.79` | `14003.79` | `+0` | `+0.00%` | `UNCHANGED` | PASS (`<= 24576.0`) |
| `metal_gpu_tokens_per_sec` | `tok/s` | `0.0` | `67.67` | `67.67` | `+0` | `+0.00%` | `UNCHANGED` | PASS |

## 7. Resilience & Disaster Recovery

| Metric | Unit | Initial | Before | After | Delta | % Change | Verdict | SLA |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- | :--- |
| `state_reconciler_items_per_sec` | `items/s` | `2929.53` | `1168.08` | `1509.37` | `+341.29` | `+29.22%` | `IMPROVED` | PASS (`>= 20.0`) |
| `alembic_downgrade_upgrade_ms` | `ms` | `96.67` | `90.26` | `90.25` | `-0.01` | `-0.01%` | `IMPROVED` | PASS (`<= 15000.0`) |
| `worm_audit_verify_events_per_sec` | `events/s` | `185528.79` | `44344.66` | `51285.34` | `+6940.68` | `+15.65%` | `IMPROVED` | PASS (`>= 500.0`) |
| `chaos_failover_rto_ms` | `ms` | `25.0` | `159.79` | `151.75` | `-8.04` | `-5.03%` | `IMPROVED` | PASS (`<= 1000.0`) |
| `chaos_failover_rpo_lost_rows` | `rows` | `0.0` | `0.0` | `0.0` | `+0` | — | `UNCHANGED` | PASS (`<= 0.0`) |
| `airgap_bundle_throughput_mb_s` | `MB/s` | `1.0` | `1.6` | `1.55` | `-0.05` | `-3.13%` | `REGRESSED` | PASS (`>= 1.0`) |

## 8. Empirical Model & rsLoRA

| Metric | Unit | Initial | Before | After | Delta | % Change | Verdict | SLA |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- | :--- |
| `is_empirical_metal_gpu` | `flag` | `0.0` | `1.0` | `1.0` | `+0` | `+0.00%` | `UNCHANGED` | PASS |
| `base_zero_shot_json_validity_pct` | `%` | `16.67` | `0.0` | `0.0` | `+0` | — | `UNCHANGED` | PASS |
| `rslora_zero_shot_json_validity_pct` | `%` | `100.0` | `100.0` | `100.0` | `+0` | `+0.00%` | `UNCHANGED` | PASS (`>= 95.0`) |
| `rslora_grounding_recall_at_5_pct` | `%` | `100.0` | `100.0` | `100.0` | `+0` | `+0.00%` | `UNCHANGED` | PASS (`>= 90.0`) |
| `rslora_latency_p50_ms` | `ms` | `11.57` | `5104.84` | `5104.84` | `+0` | `+0.00%` | `UNCHANGED` | PASS |
| `rslora_latency_p95_ms` | `ms` | `11.57` | `6487.94` | `6487.94` | `+0` | `+0.00%` | `UNCHANGED` | PASS |
| `adapter_size_mib` | `MiB` | `9.506` | `9.506` | `9.506` | `+0` | `+0.00%` | `UNCHANGED` | PASS (`<= 64.0`) |

> **Post-v1.1.1 Scale & Tier-1 Agentic Hardening Addendum (`PR #88`–`PR #131`, `512k` / `2.1M` Chunks & `MultiHopRAG`):** Scaled PG17 `FORCE RLS` (`0001`–`0030`, `29` forward revisions, `4,110 MB` `halfvec(768)` HNSW) across `511,957` indexed `EnterpriseRAG-Bench` docs (`511,962` raw HF, `2,105,629` chunks) and `629` indexed `MultiHopRAG` docs (`609` raw HF, `5,502` chunks). `PR #90`'s experimental 54-row prose `rsLoRA`+DPO adapter regressed out-of-domain `MultiHopRAG` (`N=160`) `-10.00 pp` (`80.63% -> 70.63%`, `22.6%` fallback) and remains quarantined (`lora=none`). Following `PR #122`–`#131` (`Qwen3.8-27B-4bit` synthesis judged cross-family by `$0` `Gemma-4-26B` on `512k`, `0` SQL timeouts, `0` ACL leaks, `0` agentic failures): **Blind `512k Test-350` (`v120_final_qwen38`, `N=350`)** achieved **`onyx_2stage = 67.24%`** (`compact = 66.02%`), Layer A `R@10 = 72.42%`, `R@20 = 75.77%`, `p50 = 5.97s`, `0/25` ACL leaks; **`512k Dev-150`** (`prb_dev150_winner`) achieved Layer A **`R@10 = 80.50%`**, **`R@20 = 83.52%`**, `semantic R@10 = 68.42%`, `p50 = 4.71s`, **`p95 = 17.31s` (`3.53x` faster)**, with Layer B **`75.59%`** (`PR-4` `onyx_2stage`) / **`74.68%`** deterministic Stage-0 fact grounding (`0.532` avg extra docs, `PR-C` pre-`ECS-307`); **disjoint `MH-dev-40` (`N=40`)** reached **`82.50%`** (`33/40`, `R@10 = 92.50%`, `R@20 = 95.83%`); and **blind `MH-160` (`N=160`)** reached **`73.75%`** (`R@10 = 90.35%`, `R@20 = 97.92%`, `0` leaks). *(Note: `1,225` in Section 10 below reflects the `2026-11-29` `v1.1.1` JSON snapshot; post-`PR #131` full collection is `1,307` `pytest` across `109` modules + `83` `vitest`.)*

## 9. Web-UI & UX

| Metric | Unit | Initial | Before | After | Delta | % Change | Verdict | SLA |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- | :--- |
| `vite_bundle_raw_kib` | `KiB` | `340.42` | `340.42` | `340.42` | `+0` | `+0.00%` | `UNCHANGED` | PASS (`<= 1024.0`) |
| `vite_bundle_gzip_kib` | `KiB` | `92.48` | `92.48` | `92.48` | `+0` | `+0.00%` | `UNCHANGED` | PASS (`<= 350.0`) |
| `external_egress_requests` | `count` | `0.0` | `0.0` | `0.0` | `+0` | — | `UNCHANGED` | PASS (`<= 0.0`) |
| `wcag_22_aa_pass_count` | `count` | `10.0` | `10.0` | `10.0` | `+0` | `+0.00%` | `UNCHANGED` | PASS (`>= 10.0`) |
| `browser_sse_render_ms` | `ms` | `0.0` | `2848.39` | `2729.1` | `-119.29` | `-4.19%` | `IMPROVED` | PASS (`<= 5000.0`) |

## 10. Engineering & Supply Chain

| Metric | Unit | Initial | Before | After | Delta | % Change | Verdict | SLA |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- | :--- |
| `src_file_count` | `files` | `259.0` | `260.0` | `260.0` | `+0` | `+0.00%` | `UNCHANGED` | PASS |
| `src_max_file_loc` | `LOC` | `1185.0` | `1185.0` | `1185.0` | `+0` | `+0.00%` | `UNCHANGED` | PASS (`<= 1200.0`) |
| `strict_mypy_file_count` | `files` | `402.0` | `408.0` | `409.0` | `+1` | `+0.25%` | `IMPROVED` | PASS (`>= 390.0`) |
| `signed_aibom_component_count` | `components` | `539.0` | `539.0` | `539.0` | `+0` | `+0.00%` | `UNCHANGED` | PASS (`>= 500.0`) |
| `total_automated_tests` | `tests` | `83.0` | `1219.0` | `1225.0` | `+6` | `+0.49%` | `IMPROVED` | PASS (`>= 1180.0`) |
| `full_parallel_pytest_runtime_s` | `s` | `0.0` | `463.75` | `328.82` | `-134.93` | `-29.10%` | `IMPROVED` | PASS (`<= 900.0`) |
| `live_wire_smoke_checks_passed` | `checks` | `16.0` | `41.0` | `41.0` | `+0` | `+0.00%` | `UNCHANGED` | PASS (`>= 15.0`) |
