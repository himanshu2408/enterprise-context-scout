#!/usr/bin/env python3
"""Deterministic Longest-Processing-Time (LPT) pytest shard allocator for CI.

Partitions 100% of ``tests/**/test_*.py`` across ``N`` balanced CI shards using
empirical Ubuntu GitHub Actions CPU durations and in-process embedding-cache
affinity groups while guaranteeing zero missed or duplicated test modules.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Final

DEFAULT_FILE_WEIGHT_SECONDS: Final[int] = 6

# Empirical pure-test durations (in seconds) measured directly via pytest --durations
# on GitHub Actions ubuntu-latest (4-vCPU x86_64 CPU).
MEASURED_UBUNTU_CI_SECONDS: Final[dict[str, int]] = {
    "tests/test_m6_eval_harness.py": 180,
    "tests/test_m0_02_governance_and_eval_fixes.py": 140,
    "tests/test_release_readiness_and_seed_demo.py": 150,
    "tests/test_backend_middleware_authenticity.py": 140,
    "tests/test_zero_spend_abstention.py": 110,
    "tests/test_m2_schemathesis_openapi_fuzz.py": 90,
    "tests/test_m5_01_02_zero_trust_iap_oidc_scim_audit_mcp.py": 75,
    "tests/test_m8_fastapi_sse.py": 65,
    "tests/test_unseen_repo_ab_benchmark.py": 60,
    "tests/test_m4_02_specialization_distiller_peft.py": 55,
    "tests/test_step2_3_intent_federated_routing.py": 55,
    "tests/test_m6_01_containers_helm_tf_aibom.py": 45,
    "tests/test_m7_teacher_distiller.py": 30,
    "tests/test_ws1_facets_partial_miss_confidence.py": 28,
    "tests/test_stage9_multidomain_and_abstention_regression.py": 26,
    "tests/test_tier5_scale_statistical_adversarial.py": 25,
    "tests/test_live_unscripted_semantic_eval.py": 25,
    "tests/test_m2_code_engine.py": 22,
    "tests/test_m5_adk_workflow.py": 20,
    "tests/test_model_unavailable_abstention.py": 20,
    "tests/test_real_paper_harvest_live.py": 20,
    "tests/test_adversarial_ast_rls.py": 18,
    "tests/test_data_engineering_domain_plugin.py": 18,
    "tests/test_permission_mirroring.py": 18,
    "tests/test_m6_02_pitr_reconciler_and_chaos_dr.py": 18,
    "tests/test_owasp_asi01_to_asi10_matrix.py": 16,
    "tests/test_l9_mixed_tenant_50_sse_mcp_concurrency.py": 16,
    "tests/test_m1_alembic_rls_pools.py": 16,
    "tests/test_m2_02_contracts_data.py": 15,
    "tests/test_m2_01_zoekt_overlays_ownership.py": 15,
    "tests/test_live_stack_e2e_smoke.py": 15,
    "tests/test_sec_vuln_01_regression.py": 14,
    "tests/test_m2_02_registry_integration.py": 14,
    "tests/e2e/test_concurrent_soak_and_fault_injection.py": 14,
    "tests/test_m3_03_nonce_guardrails_and_mutation_gate.py": 12,
    "tests/test_m1_05_jira_acls.py": 12,
    "tests/test_contextvar_concurrency_isolation.py": 12,
    "tests/test_step3_enterprise_qualification.py": 12,
    "tests/test_m7_qlora_tuning.py": 12,
    "tests/test_m3_connectors_enterprise.py": 10,
    "tests/test_end_to_end_feature_build.py": 10,
    "tests/test_property_invariants_fuzz.py": 10,
    "tests/test_step2_2_confluence_lifecycle.py": 10,
    "tests/e2e/test_cli_and_worker_live_e2e.py": 10,
    "tests/test_deterministic_slicer.py": 10,
    "tests/test_vertex_residency.py": 10,
    "tests/test_m1_05_git_acls.py": 10,
    "tests/test_m4_01_vllm_sidecar_and_asi05.py": 10,
    "tests/test_pr3_runtime_mcp_security_regressions.py": 8,
    "tests/test_pr3_challenger_regressions.py": 10,
    "tests/test_pr4_challenger_regressions.py": 10,
    "tests/test_gemini_executor.py": 8,
    "tests/test_enterprise_baseline_ledger.py": 8,
    "tests/test_auth_fail_closed_hmac.py": 8,
    "tests/test_benchmark_run_ledger.py": 6,
    "tests/test_m1_03_gcs_embedder_halfvec.py": 8,
    "tests/test_cost_governance.py": 8,
    "tests/test_m4_security.py": 8,
    "tests/test_claim_verifier.py": 8,
    "tests/test_m1_foundation.py": 6,
    "tests/test_m2_04_connector_sdk_worker_bundle_purge.py": 6,
    "tests/test_m3_quant_engine.py": 6,
    "tests/test_m4_mcp_servers.py": 6,
    "tests/test_m2_f07_queue_worker_webhooks.py": 6,
    "tests/test_critical_c_treesitter_parsers.py": 6,
    "tests/test_m1_05_permission_mirror.py": 6,
    "tests/test_m2_02_systems_go_rust_csharp.py": 6,
    "tests/test_m1_05_confluence_acls.py": 6,
    "tests/test_step2_4_pg_domains_and_contracts.py": 6,
    "tests/test_m3_01_02_reranker_and_three_graph_adk.py": 6,
    "tests/test_m3_plugins_polyglot.py": 6,
    "tests/test_postgres_rls_live.py": 6,
    "tests/test_tier5_adversarial_coverage.py": 6,
    "tests/test_m2_03_docling_confluence_jira_mcp.py": 6,
    "tests/test_pg_isolation_fixture_canary.py": 6,
    "tests/test_dependency_expander.py": 6,
    "tests/test_m2_02_templates_fe_terraform.py": 6,
    "tests/test_enterprise_doc_market_scope_regression.py": 6,
    "tests/test_ws1_ast_completeness.py": 6,
    "tests/test_m2_f05_f06_postgres_cte.py": 6,
    "tests/test_scout_workflow.py": 6,
    "tests/test_domain_agnostic_citation_gate.py": 6,
    "tests/test_m2_f08_f09_merkle_push_disambiguation.py": 6,
    "tests/test_custom_plugin_and_multi_tenant_jira_config.py": 6,
    "tests/test_domain_neutrality_guard.py": 6,
    "tests/test_preflight_gate.py": 6,
    "tests/test_m2_03_side_effects_contracts_wiki.py": 6,
    "tests/test_m2_02_scip_jvm.py": 6,
    "tests/test_postgres_m2_live.py": 6,
    "tests/test_adversarial_security.py": 6,
    "tests/test_postgres_m3_live.py": 6,
    "tests/test_telemetry_otel.py": 6,
    "tests/test_agentic_doc_retriever_and_official_eval.py": 12,
    "tests/test_bench_db_isolation_and_empty_domain_guard.py": 10,
    "tests/test_ecs243_253_ranking_reranker_and_layer_b.py": 12,
    "tests/test_fast_loop_and_official_scorer_fixes.py": 10,
    "tests/test_full_doc_mapreduce_and_envelope.py": 8,
    "tests/test_gate_override_and_generation_cap.py": 8,
    "tests/test_layer_b_telemetry_and_registry.py": 6,
    "tests/test_no_hacks_sql_and_agentic_retriever.py": 10,
    "tests/test_no_hacks_synthesizer_and_security.py": 8,
    "tests/test_phase0_fail_closed_and_hygiene.py": 8,
    "tests/test_pr0_acceleration_and_gates.py": 6,
    "tests/test_pr1_eval_parity_and_fixes.py": 8,
    "tests/test_pr2_retrieval_and_pg17_fts.py": 8,
    "tests/test_pr3_selective_multihop_and_rls_tools.py": 8,
    "tests/test_pr4_adaptive_synthesis_and_citation_repair.py": 8,
    "tests/test_pr5_sse_streaming_and_kv_cache.py": 8,
    "tests/test_pr_b_quorum_fts_and_mlx_qwen_reranker.py": 8,
    "tests/test_pr_c_multidoc_hydration_and_grounding.py": 8,
    "tests/test_rslora_dpo_specialization.py": 10,
    "tests/test_scale_hardening_rls_fts_and_bounds.py": 12,
    "tests/test_streaming_distiller_and_bench_harness.py": 12,
    "tests/test_tier1a_pruning_eviction_and_enumerate.py": 8,
    "tests/test_tier1b_stage1_and_reranker.py": 8,
    "tests/test_tier2_pg17_bm25_and_compound_fts.py": 8,
    "tests/test_tier3_25k_embed_bakeoff.py": 8,
    "tests/test_compact_wire_and_frame_budget.py": 6,
    "tests/test_layer_b_microbatch_and_kv_prefix.py": 6,
    "tests/test_v2_chunker_slicer_and_fast_embed.py": 8,
    "tests/test_v2_eval_parity_and_stat_gate.py": 8,
    "tests/test_v2_layer_a_cascade_and_escalation.py": 10,
    "tests/test_v2_layer_b_evidence_first.py": 8,
    "tests/test_v2_rls_0035_summaries_and_entities.py": 10,
    "tests/test_whole_doc_contracts.py": 2,
    "tests/test_whole_doc_pool_rerank.py": 2,
    "tests/test_whole_doc_hydrate.py": 2,
    "tests/test_whole_doc_security.py": 2,
    "tests/test_public_oss_hygiene_guard.py": 2,
    "tests/test_whole_doc_product_wiring_and_onboarding.py": 8,
    "tests/test_evidence_router_and_llmspi.py": 12,
    "tests/test_security_acl_purge_reconciler_handoff.py": 14,
    "tests/test_concurrency_thread_safety_and_infra.py": 8,
    "tests/test_whole_doc_sync_bridge.py": 12,
    "tests/test_domain_general_retrieval_upgrades.py": 2,
    "tests/test_cross_bench_metrics.py": 2,
    "tests/test_ast_error_and_symbol_ranker.py": 4,
    "tests/test_cli_groups_and_bootstrap.py": 2,
}

# Co-located module groups that share large in-RAM embedding caches (_SYMBOL_EMBEDDING_CACHE
# or _TEXT_VECTOR_CACHE), eliminating duplicate cold CPU re-embedding across shards.
CACHE_AFFINITY_GROUPS: Final[tuple[tuple[str, ...], ...]] = (
    (
        "tests/test_m0_02_governance_and_eval_fixes.py",
        "tests/test_zero_spend_abstention.py",
    ),
)


def discover_test_files(repo_root: Path) -> list[str]:
    """Discovers all pytest test modules under tests/ in deterministic sorted order."""
    tests_dir = repo_root / "tests"
    if not tests_dir.is_dir():
        raise FileNotFoundError(f"Tests directory not found: {tests_dir}")
    discovered = sorted(
        {p.relative_to(repo_root).as_posix() for p in tests_dir.rglob("test_*.py") if p.is_file()}
    )
    if not discovered:
        raise RuntimeError(f"No test_*.py files discovered under {tests_dir}")
    return discovered


def estimate_weight_seconds(rel_path: str) -> int:
    """Returns estimated Ubuntu CI execution time in seconds for a test module."""
    return MEASURED_UBUNTU_CI_SECONDS.get(rel_path, DEFAULT_FILE_WEIGHT_SECONDS)


def compute_shards(
    repo_root: Path,
    total_shards: int,
) -> tuple[list[list[str]], list[int]]:
    """Partitions all discovered test modules across ``total_shards`` via LPT bin-packing."""
    all_files = discover_test_files(repo_root)
    all_set = set(all_files)
    if total_shards < 1 or total_shards > len(all_files):
        raise ValueError(f"total_shards must be in [1, {len(all_files)}], got {total_shards}")

    grouped_members: set[str] = set()
    units: list[tuple[int, tuple[str, ...]]] = []
    for grp in CACHE_AFFINITY_GROUPS:
        present = tuple(p for p in grp if p in all_set and p not in grouped_members)
        if present:
            grouped_members.update(present)
            units.append((sum(estimate_weight_seconds(p) for p in present), present))

    for rel_path in all_files:
        if rel_path not in grouped_members:
            units.append((estimate_weight_seconds(rel_path), (rel_path,)))

    units.sort(key=lambda item: (-item[0], item[1]))

    bins: list[list[str]] = [[] for _ in range(total_shards)]
    loads: list[int] = [0 for _ in range(total_shards)]

    for unit_weight, unit_paths in units:
        target_idx = min(
            range(total_shards),
            key=lambda idx: (loads[idx], len(bins[idx]), idx),
        )
        bins[target_idx].extend(unit_paths)
        loads[target_idx] += unit_weight

    for shard_files in bins:
        shard_files.sort()

    seen: set[str] = set()
    for idx, shard_files in enumerate(bins, start=1):
        if not shard_files:
            raise AssertionError(f"Shard {idx}/{total_shards} was assigned 0 test files.")
        overlap = seen.intersection(shard_files)
        if overlap:
            raise AssertionError(f"Duplicate test assignment across shards: {sorted(overlap)}")
        seen.update(shard_files)

    if seen != all_set:
        missing = sorted(all_set - seen)
        extra = sorted(seen - all_set)
        raise AssertionError(f"Shard partition mismatch: missing={missing}, extra={extra}")

    return bins, loads


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Compute balanced LPT pytest shards.")
    parser.add_argument("--total-shards", type=int, default=6)
    parser.add_argument("--shard", type=int, default=None, help="1-based shard index to emit.")
    parser.add_argument(
        "--summary",
        action="store_true",
        help="Print human-readable shard balance summary and verify partition invariants.",
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
    )
    args = parser.parse_args(argv)

    bins, loads = compute_shards(args.repo_root.resolve(), args.total_shards)

    if args.summary:
        total_files = sum(len(b) for b in bins)
        total_sec = sum(loads)
        print(
            f"Verified {total_files} test modules across {args.total_shards} shards "
            f"(estimated total={total_sec / 60:.1f}m, max={max(loads) / 60:.1f}m, "
            f"min={min(loads) / 60:.1f}m):"
        )
        for idx, (shard_files, load_sec) in enumerate(zip(bins, loads, strict=True), start=1):
            heavy = sorted(
                shard_files,
                key=lambda p: (-estimate_weight_seconds(p), p),
            )[:3]
            heavy_desc = ", ".join(f"{Path(p).name}({estimate_weight_seconds(p)}s)" for p in heavy)
            print(
                f"  Shard {idx}/{args.total_shards}: {len(shard_files):2d} files | "
                f"~{load_sec:4d}s ({load_sec / 60:4.1f}m) | top: {heavy_desc}"
            )

    if args.shard is not None:
        if args.shard < 1 or args.shard > args.total_shards:
            raise SystemExit(f"--shard must be between 1 and {args.total_shards}, got {args.shard}")
        print(" ".join(bins[args.shard - 1]))

    if not args.summary and args.shard is None:
        parser.error("Specify --shard <1..N> and/or --summary.")

    return 0


if __name__ == "__main__":
    sys.exit(main())
