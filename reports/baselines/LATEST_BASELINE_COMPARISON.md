# Enterprise Context Scout — Longitudinal Baseline Comparison (`v1.1.0`)

- **Current Snapshot:** `v1.1.0` (`v1.1.0`, `83024b8f`)
- **Reference Snapshot:** `v1.0.1_83024b8f`
- **Captured At (UTC):** `2026-11-28T23:42:02.504589+00:00`
- **Host Profile:** `Apple M5 Pro` | `48.0 GiB RAM` | `PostgreSQL 17.12` | `MLX=0.32.4`
- **Summary vs `v1.0.1_83024b8f`:** `27` improved, `29` unchanged, `20` regressed
- **Hard SLA Gate:** `PASS (0 violations)`

## 1. Quality & Grounding

| Metric | Unit | Before | After | Delta | % Change | Verdict | SLA |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- | :--- |
| `m6_sufficiency_pct` | `%` | `100.0` | `100.0` | `+0` | `+0.00%` | `UNCHANGED` | PASS (`>= 85.0`) |
| `file_recall_at_5_pct` | `%` | `100.0` | `100.0` | `+0` | `+0.00%` | `UNCHANGED` | PASS (`>= 90.0`) |
| `symbol_recall_at_5_pct` | `%` | `100.0` | `100.0` | `+0` | `+0.00%` | `UNCHANGED` | PASS (`>= 90.0`) |
| `citation_faithfulness_pct` | `%` | `100.0` | `100.0` | `+0` | `+0.00%` | `UNCHANGED` | PASS (`>= 100.0`) |
| `unscripted_eval_pass_pct` | `%` | `100.0` | `100.0` | `+0` | `+0.00%` | `UNCHANGED` | PASS (`>= 100.0`) |
| `authenticity_suite_pass_pct` | `%` | `100.0` | `100.0` | `+0` | `+0.00%` | `UNCHANGED` | PASS (`>= 100.0`) |
| `wiki_10k_table_lookup_pct` | `%` | `100.0` | `100.0` | `+0` | `+0.00%` | `UNCHANGED` | PASS (`>= 95.0`) |
| `wiki_10k_noise_rejection_pct` | `%` | `100.0` | `100.0` | `+0` | `+0.00%` | `UNCHANGED` | PASS (`>= 95.0`) |
| `wiki_10k_rbac_precision_pct` | `%` | `100.0` | `100.0` | `+0` | `+0.00%` | `UNCHANGED` | PASS (`>= 100.0`) |

## 2. Security & Governance

| Metric | Unit | Before | After | Delta | % Change | Verdict | SLA |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- | :--- |
| `eval01_zero_spend_abstention_pct` | `%` | `100.0` | `100.0` | `+0` | `+0.00%` | `UNCHANGED` | PASS (`>= 100.0`) |
| `eval01_clopper_pearson_95_lower_pct` | `%` | `99.0064` | `99.0064` | `+0` | `+0.00%` | `UNCHANGED` | PASS (`>= 98.5`) |
| `eval04_wrongful_refusal_pct` | `%` | `0.0` | `0.0` | `+0` | — | `UNCHANGED` | PASS (`<= 1.0`) |
| `pg17_force_rls_tables` | `count` | `23.0` | `23.0` | `+0` | `+0.00%` | `UNCHANGED` | PASS (`>= 23.0`) |
| `prompt_injection_block_pct` | `%` | `100.0` | `100.0` | `+0` | `+0.00%` | `UNCHANGED` | PASS (`>= 100.0`) |
| `ast_mutation_kill_rate_pct` | `%` | `88.67` | `88.71` | `+0.04` | `+0.05%` | `IMPROVED` | PASS (`>= 85.0`) |
| `open_dependabot_cves` | `count` | `0.0` | `0.0` | `+0` | — | `UNCHANGED` | PASS (`<= 0.0`) |

## 3. Latency SLAs (ms)

| Metric | Unit | Before | After | Delta | % Change | Verdict | SLA |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- | :--- |
| `health_live_p50_ms` | `ms` | `1.268` | `1.23` | `-0.038` | `-3.00%` | `IMPROVED` | PASS (`<= 50.0`) |
| `health_live_p95_ms` | `ms` | `3.689` | `3.618` | `-0.071` | `-1.92%` | `IMPROVED` | PASS (`<= 100.0`) |
| `health_ready_p50_ms` | `ms` | `5.591` | `5.523` | `-0.068` | `-1.22%` | `IMPROVED` | PASS (`<= 100.0`) |
| `health_ready_p95_ms` | `ms` | `21.652` | `11.291` | `-10.361` | `-47.85%` | `IMPROVED` | PASS (`<= 250.0`) |
| `pg17_hybrid_rrf_p50_ms` | `ms` | `60.743` | `66.394` | `+5.651` | `+9.30%` | `REGRESSED` | PASS |
| `pg17_hybrid_rrf_p95_ms` | `ms` | `75.915` | `77.944` | `+2.029` | `+2.67%` | `REGRESSED` | PASS (`<= 350.0`) |
| `pg17_hybrid_rrf_p99_ms` | `ms` | `83.239` | `83.999` | `+0.76` | `+0.91%` | `REGRESSED` | PASS (`<= 500.0`) |
| `pg17_2hop_ast_cte_p50_ms` | `ms` | `3.085` | `3.306` | `+0.221` | `+7.16%` | `REGRESSED` | PASS |
| `pg17_2hop_ast_cte_p95_ms` | `ms` | `5.217` | `4.903` | `-0.314` | `-6.02%` | `IMPROVED` | PASS (`<= 200.0`) |
| `pg17_2hop_ast_cte_p99_ms` | `ms` | `5.853` | `4.953` | `-0.9` | `-15.38%` | `IMPROVED` | PASS (`<= 200.0`) |
| `git_merkle_diff_p50_ms` | `ms` | `5.018` | `4.925` | `-0.093` | `-1.85%` | `IMPROVED` | PASS |
| `git_merkle_diff_p95_ms` | `ms` | `24.458` | `17.988` | `-6.47` | `-26.45%` | `IMPROVED` | PASS (`<= 50.0`) |
| `git_merkle_diff_p99_ms` | `ms` | `42.378` | `29.874` | `-12.504` | `-29.51%` | `IMPROVED` | PASS (`<= 100.0`) |
| `guardrail_50kb_scan_ms` | `ms` | `11.539` | `11.092` | `-0.447` | `-3.87%` | `IMPROVED` | PASS (`<= 250.0`) |
| `offline_sse_ttfe_ms` | `ms` | `827.383` | `197.978` | `-629.405` | `-76.07%` | `IMPROVED` | PASS (`<= 500.0`) |
| `offline_sse_full_pack_ms` | `ms` | `2583.427` | `2211.101` | `-372.326` | `-14.41%` | `IMPROVED` | PASS (`<= 5000.0`) |
| `live_mlx_sse_ttfe_ms` | `ms` | `5671.207` | `1944.36` | `-3726.85` | `-65.72%` | `IMPROVED` | PASS |
| `live_mlx_sse_full_pack_ms` | `ms` | `16315.398` | `10639.972` | `-5675.43` | `-34.79%` | `IMPROVED` | PASS |

## 4. Concurrency & Throughput

| Metric | Unit | Before | After | Delta | % Change | Verdict | SLA |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- | :--- |
| `concurrent_multitenant_burst_rps` | `rps` | `119.37` | `17.38` | `-101.99` | `-85.44%` | `REGRESSED` | PASS (`>= 5.0`) |
| `concurrent_error_pct` | `%` | `0.0` | `0.0` | `+0` | — | `UNCHANGED` | PASS (`<= 0.0`) |
| `cross_tenant_leak_count` | `count` | `0.0` | `0.0` | `+0` | — | `UNCHANGED` | PASS (`<= 0.0`) |
| `pg17_pool_checkout_wait_p95_ms` | `ms` | `1.289` | `1.233` | `-0.056` | `-4.34%` | `IMPROVED` | PASS (`<= 500.0`) |
| `indexing_worker_files_per_sec` | `files/s` | `1604.16` | `1542.99` | `-61.17` | `-3.81%` | `REGRESSED` | PASS (`>= 5.0`) |
| `indexing_worker_chunks_per_sec` | `chunks/s` | `3208.32` | `3085.97` | `-122.35` | `-3.81%` | `REGRESSED` | PASS (`>= 10.0`) |

## 5. FinOps & Token Economics

| Metric | Unit | Before | After | Delta | % Change | Verdict | SLA |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- | :--- |
| `frontier_token_savings_pct` | `%` | `91.36` | `91.58` | `+0.22` | `+0.24%` | `IMPROVED` | PASS (`>= 80.0`) |
| `median_context_pack_tokens` | `tokens` | `11604.9` | `11860.3` | `+255.4` | `+2.20%` | `REGRESSED` | PASS (`<= 18000.0`) |
| `paid_tokens_on_abstention` | `tokens` | `0.0` | `0.0` | `+0` | — | `UNCHANGED` | PASS (`<= 0.0`) |
| `estimated_frontier_usd_per_1k_queries` | `USD` | `10.623` | `10.815` | `+0.192` | `+1.81%` | `REGRESSED` | PASS |

## 6. Resource & Container Footprint

| Metric | Unit | Before | After | Delta | % Change | Verdict | SLA |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- | :--- |
| `docker_api_image_mib` | `MiB` | `1896.16` | `1896.37` | `+0.21` | `+0.01%` | `REGRESSED` | PASS (`<= 2048.0`) |
| `docker_worker_image_mib` | `MiB` | `1871.42` | `1871.61` | `+0.19` | `+0.01%` | `REGRESSED` | PASS (`<= 2048.0`) |
| `docker_sidecar_image_mib` | `MiB` | `348.92` | `349.13` | `+0.21` | `+0.06%` | `REGRESSED` | PASS (`<= 1024.0`) |
| `docker_webui_image_mib` | `MiB` | `96.55` | `96.55` | `+0` | `+0.00%` | `UNCHANGED` | PASS (`<= 512.0`) |
| `python_peak_rss_mib` | `MiB` | `13139.73` | `1367.2` | `-11772.5` | `-89.59%` | `IMPROVED` | PASS (`<= 4096.0`) |
| `metal_gpu_active_plus_cache_peak_mib` | `MiB` | `14336.8` | `14003.79` | `-333.01` | `-2.32%` | `IMPROVED` | PASS (`<= 24576.0`) |
| `metal_gpu_tokens_per_sec` | `tok/s` | `0.0` | `67.67` | `+67.67` | — | `IMPROVED` | PASS |

## 7. Resilience & Disaster Recovery

| Metric | Unit | Before | After | Delta | % Change | Verdict | SLA |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- | :--- |
| `state_reconciler_items_per_sec` | `items/s` | `2929.53` | `1168.08` | `-1761.45` | `-60.13%` | `REGRESSED` | PASS (`>= 20.0`) |
| `alembic_downgrade_upgrade_ms` | `ms` | `96.67` | `90.26` | `-6.41` | `-6.63%` | `IMPROVED` | PASS (`<= 15000.0`) |
| `worm_audit_verify_events_per_sec` | `events/s` | `185528.79` | `44344.66` | `-141184` | `-76.10%` | `REGRESSED` | PASS (`>= 500.0`) |
| `chaos_failover_rto_ms` | `ms` | `25.0` | `159.79` | `+134.79` | `+539.16%` | `REGRESSED` | PASS (`<= 1000.0`) |
| `chaos_failover_rpo_lost_rows` | `rows` | `0.0` | `0.0` | `+0` | — | `UNCHANGED` | PASS (`<= 0.0`) |
| `airgap_bundle_throughput_mb_s` | `MB/s` | `1.0` | `1.6` | `+0.6` | `+60.00%` | `IMPROVED` | PASS (`>= 1.0`) |

## 8. Empirical Model & rsLoRA

| Metric | Unit | Before | After | Delta | % Change | Verdict | SLA |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- | :--- |
| `is_empirical_metal_gpu` | `flag` | `0.0` | `1.0` | `+1` | — | `IMPROVED` | PASS |
| `base_zero_shot_json_validity_pct` | `%` | `16.67` | `0.0` | `-16.67` | `-100.00%` | `REGRESSED` | PASS |
| `rslora_zero_shot_json_validity_pct` | `%` | `100.0` | `100.0` | `+0` | `+0.00%` | `UNCHANGED` | PASS (`>= 95.0`) |
| `rslora_grounding_recall_at_5_pct` | `%` | `100.0` | `100.0` | `+0` | `+0.00%` | `UNCHANGED` | PASS (`>= 90.0`) |
| `rslora_latency_p50_ms` | `ms` | `11.57` | `5104.84` | `+5093.27` | `+44021.35%` | `REGRESSED` | PASS |
| `rslora_latency_p95_ms` | `ms` | `11.57` | `6487.94` | `+6476.37` | `+55975.54%` | `REGRESSED` | PASS |
| `adapter_size_mib` | `MiB` | `9.506` | `9.506` | `+0` | `+0.00%` | `UNCHANGED` | PASS (`<= 64.0`) |

## 9. Web-UI & UX

| Metric | Unit | Before | After | Delta | % Change | Verdict | SLA |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- | :--- |
| `vite_bundle_raw_kib` | `KiB` | `340.42` | `340.42` | `+0` | `+0.00%` | `UNCHANGED` | PASS (`<= 1024.0`) |
| `vite_bundle_gzip_kib` | `KiB` | `92.48` | `92.48` | `+0` | `+0.00%` | `UNCHANGED` | PASS (`<= 350.0`) |
| `external_egress_requests` | `count` | `0.0` | `0.0` | `+0` | — | `UNCHANGED` | PASS (`<= 0.0`) |
| `wcag_22_aa_pass_count` | `count` | `10.0` | `10.0` | `+0` | `+0.00%` | `UNCHANGED` | PASS (`>= 10.0`) |
| `browser_sse_render_ms` | `ms` | `0.0` | `2848.39` | `+2848.39` | — | `REGRESSED` | PASS (`<= 5000.0`) |

## 10. Engineering & Supply Chain

| Metric | Unit | Before | After | Delta | % Change | Verdict | SLA |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- | :--- |
| `src_file_count` | `files` | `259.0` | `260.0` | `+1` | `+0.39%` | `IMPROVED` | PASS |
| `src_max_file_loc` | `LOC` | `1185.0` | `1185.0` | `+0` | `+0.00%` | `UNCHANGED` | PASS (`<= 1200.0`) |
| `strict_mypy_file_count` | `files` | `402.0` | `408.0` | `+6` | `+1.49%` | `IMPROVED` | PASS (`>= 390.0`) |
| `signed_aibom_component_count` | `components` | `539.0` | `539.0` | `+0` | `+0.00%` | `UNCHANGED` | PASS (`>= 500.0`) |
| `total_automated_tests` | `tests` | `83.0` | `1219.0` | `+1136` | `+1368.67%` | `IMPROVED` | PASS (`>= 1180.0`) |
| `full_parallel_pytest_runtime_s` | `s` | `0.0` | `463.75` | `+463.75` | — | `REGRESSED` | PASS (`<= 900.0`) |
| `live_wire_smoke_checks_passed` | `checks` | `16.0` | `41.0` | `+25` | `+156.25%` | `IMPROVED` | PASS (`>= 15.0`) |
