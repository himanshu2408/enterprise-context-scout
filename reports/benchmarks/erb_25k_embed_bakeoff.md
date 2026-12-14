# Tier 3 `25k`-Slice Embedder Bake-off Ledger

- **Branch / Commit:** `feat/tier3-25k-embed-bakeoff` (`d4a65ef8`)
- **Slice & Config:** `25,000` Redwood docs (`Dev-150` gold + deterministic non-test distractors, `0` `Test-350` leakage) on ephemeral `:54330/context_scout_bench_25k`, `AgenticDocRetriever` (`--agentic-llm`, `Qwen3.8-27B-4bit`, `bge-v2-m3@512`, `ef_search=160`)
- **Promotion Gate vs `(a)`:** `>= +2.5 pp` Dev-150 Final `R@10` OR `>= +3.0 pp` Dev-150 `fused_stage1 R@150`

| Arm | Model | Dim | `chunks/s` | Oracle | Dev-50 `dense R@150` | Dev-50 `fused R@150` | Dev-50 `Final R@10` | Dev-150 `dense R@150` | Dev-150 `fused R@150` | Dev-150 `Final R@10` | Dev-150 `Final R@20` | Dev-150 `sem R@10` | `Δ Final R@10` | `Δ S1 R@150` | ACL Leaks | Verdict |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| (a) embeddinggemma-2 (title: none control) | `google/embeddinggemma-2` | `768` | 24.2 | 98.40% | 92.77% | 92.13% | 87.34% | 92.69% | 94.15% | 91.06% | 92.25% | 81.58% | +0.00 pp | +0.00 pp | 0 | **BASELINE** |
| (b) embeddinggemma-2 (title: {doc_title} | text:) | `google/embeddinggemma-2` | `768` | 16.7 | 98.40% | 91.06% | 92.98% | 91.06% | 91.80% | 93.88% | 92.41% | 92.98% | 86.84% | +1.35 pp | -0.27 pp | 0 | **NO-GO** |
| (c) Qwen/Qwen3-Embedding-0.6B (1024d) | `Qwen/Qwen3-Embedding-0.6B` | `1024` | 12.1 | 99.20% | 86.81% | 90.00% | 92.13% | 89.84% | 91.14% | 90.57% | 91.05% | 81.58% | -0.49 pp | -3.01 pp | 0 | **NO-GO** |
| (d) Octen/Octen-Embedding-0.6B (1024d) | `Octen/Octen-Embedding-0.6B` | `1024` | 14.2 | 99.60% | 90.00% | 91.91% | 91.60% | 91.88% | 93.73% | 90.36% | 91.01% | 81.58% | -0.69 pp | -0.43 pp | 0 | **NO-GO** |
| (e) microsoft/harrier-oss-v1-0.6b (1024d) | `microsoft/harrier-oss-v1-0.6b` | `1024` | 23.2 | 99.20% | 93.72% | 93.72% | 91.60% | 94.15% | 93.80% | 92.16% | 92.82% | 84.21% | +1.10 pp | -0.35 pp | 0 | **NO-GO** |
