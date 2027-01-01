# Enterprise Context Scout — Benchmark Ledgers

Append-only JSONL + split-partitioned Markdown ledgers. Runners auto-append after evaluations so subset comparisons (`dev50`, `dev50_timing15`, `dev150`) stay clean.

| Ledger | Scope | Files |
|---|---|---|
| `erb_512k_layer_a` | `120` recorded entries | [`erb_512k_layer_a.md`](./erb_512k_layer_a.md), [`erb_512k_layer_a.jsonl`](./erb_512k_layer_a.jsonl) |
| `erb_512k_layer_b` | `117` recorded entries | [`erb_512k_layer_b.md`](./erb_512k_layer_b.md), [`erb_512k_layer_b.jsonl`](./erb_512k_layer_b.jsonl) |
| `multihop_rag` | `16` recorded entries | [`multihop_rag.md`](./multihop_rag.md), [`multihop_rag.jsonl`](./multihop_rag.jsonl) |
| `v1_3_0_unified_eval` | Unified `v1.3.0` (`768d` MRL, `BRIGHT`, `FRAMES-100`, `MultiHopRAG`, `SWE-bench`, `ERB Pilot-100`) | [`v1_3_0_unified_eval.md`](./v1_3_0_unified_eval.md), [`v1_3_0_unified_eval.jsonl`](./v1_3_0_unified_eval.jsonl) |
| `domain_general_and_distroless_eval` | Domain-general retrieval upgrades & Debian 13 Trivy scan | [`domain_general_and_distroless_eval.md`](./domain_general_and_distroless_eval.md) |
