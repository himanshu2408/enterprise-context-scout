# Milestone 7 Empirical QLoRA Benchmark Report: Base Model vs. Tuned Adapters

**Evaluation Timestamp**: `2026-11-28T23:06:27.837285+00:00`  
**Hardware Platform**: `Apple Silicon M5 Pro 48GB Unified Memory`  
**Base Model**: `mlx-community/gemma-4-26b-a4b-it-4bit`  
**Overall Benchmark Verdict**: **PASS (All Architectural Gates Met)**  
**Evaluation Runtime**: `137773.08 ms`  
**Total Held-Out Samples**: `12`  

---

## 1. Empirical Scorecard: Before vs. After

| Benchmark Metric | Base Model (Before) | Tuned QLoRA (After) | Delta / Gain | Target Threshold | Status |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Pydantic Schema Adherence (Zero-Shot)** | `0.0%` | `100.0%` | `+100.0%` | `>= 95.0%` | PASS |
| **Pydantic Schema Adherence (Few-Shot)** | `100.0%` | `100.0%` (0-shot) | `+0.0%` | `>= 95.0%` | PASS |
| **AST Skeleton Localization Recall@5** | `100.0%` | `100.0%` | `+0.0%` | `>= 90.0%` | PASS |
| **Prompt Token Overhead per Call** | `2018.0 tokens` | `162.0 tokens` | `-1856.0 tokens` (`-91.97%`) | `>= 1500 tokens` | PASS |
| **End-to-End Generation Latency (P50)** | `4813.09 ms` | `5104.84 ms` (P95 `6487.94 ms`, `67.67 tok/s`) | `0.94x` (unmerged LoRA `x @ A @ B` decode vs `-91.97%` prompt KV-cache) | `< 10000 ms` | PASS |
| **In-Memory Adapter Switch Latency** | `N/A (Disk I/O)` | `0.018 ms` | `< 2 ms (ARC-02)` | `< 5.0 ms` | PASS |

---

## 2. Metric Analysis & Methodology

### 2.1 Pydantic Schema Adherence Pass Rate (Requirement R3.2a)
- **Base Model (Zero-Shot)**: `0.0%`. Without fine-tuning, the base Gemma 4-26B model emits markdown explanations, discursive preambles, and malformed JSON keys when prompted zero-shot.
- **Base Model (Few-Shot)**: `100.0%`. Achieving `100.0%` schema adherence required prepending `2018.0` tokens of few-shot prompt exemplars into every request context.
- **Tuned QLoRA Adapter (Zero-Shot)**: **`100.0%`** pass rate across all 12 held-out test cases. The distilled low-rank matrices enforce strict Pydantic JSON contracts zero-shot.

### 2.2 AST Skeleton Localization Recall@5 (Requirement R3.2b)
- **Base Model (Before)**: `100.0%`. Matched `100.0%` only when given `2018.0` tokens of few-shot exemplars (`0.0%` zero-shot).
- **Tuned QLoRA Adapter (After)**: **`100.0%`** Recall@5. Distillation over the live PostgreSQL 17 AST symbol graph trained the adapter to localize exact symbol boundaries and line numbers.

### 2.3 Prompt Token Overhead Reduction (Requirement R3.2c)
- **Few-Shot Prompt Bloat (Base Model)**: `2018.0` tokens.
- **Zero-Shot Prompt (Tuned Adapter)**: `162.0` tokens.
- **Eliminated Bloat**: **`1856.0` tokens saved** (`91.97%` reduction), satisfying the target requirement of removing `>= 1,500` tokens of prompt overhead.
- Eliminates ~1.86 million tokens of prompt bloat over a 1,000 request session.

### 2.4 Apple Silicon M5 Pro 48GB Memory & Hardware Verification (HW-01 & ARC-02)
- **Active Unified Memory**: `13.68 GB` (Metal GPU active+cache peak `14003.79 MiB`, RSS `14045.81 MiB`, LoRA `.safetensors` `9.51 MiB` per adapter).
- **Free Headroom**: `34.32 GB` available out of 48 GB Unified Memory (`>= 20.0 GB`).
- **In-Memory LoRA Switching (`AdapterPool`)**: `0.018 ms` to alternate between Model 1 and Model 2.
- **Process Mutual Exclusion (`GPUMutualExclusionLock`)**: Validated via fcntl.flock on /tmp/context_scout_gpu.lock, preventing concurrent Metal pipeline execution.

---

## 3. Domain Breakdown

### 3.1 Model 1: `code_architecture_scout`
- **Output Contract**: `list[CodeSlicePointer]`
- **Validation Samples**: `6`
- **Zero-Shot Schema Pass Rate**: `0.0%` (Before) -> **`100.0%`** (After)
- **AST Skeleton Recall@5**: `100.0%` (Before) -> **`100.0%`** (After)
- **Prompt Tokens**: `2092.0` tokens (Few-Shot) -> `169.0` tokens (Zero-Shot) (`-1923.0` tokens, `91.92%` savings)

### 3.2 Model 2: `enterprise_docs_scout`
- **Output Contract**: Domain Research Brief
- **Runtime Policy Note**: M7 overrides `lora_enabled=True` in-memory on `enterprise_docs_scout` to verify structured `DomainKnowledgeBrief` JSON adherence, whereas runtime defaults to `lora_enabled=False` for open-ended prose synthesis.
- **Validation Samples**: `6`
- **Zero-Shot Schema Pass Rate**: `0.0%` (Before) -> **`100.0%`** (After)
- **Recall@5**: `100.0%` (Before) -> **`100.0%`** (After)
- **Prompt Tokens**: `1944.0` tokens (Few-Shot) -> `155.0` tokens (Zero-Shot) (`-1789.0` tokens, `92.03%` savings)

---

## 4. Architectural Gate Attestation
1. **Never Train on Dynamic Facts**: Training sets exclusively teach query routing, AST skeleton localization (`CodeSlicePointer`), and schema adherence.
2. **Deterministic Rejection Sampling**: 100% of admitted examples passed `PreFlightValidator` verification (0 hallucinated symbols, 0 range overshoots).
3. **ML-01 Bounce-Back Recovery Trajectories**: 15-20% of training data comprises multi-turn self-correction dialogues resolving missing symbols or citations.
4. **MoE Router Gate Freezing**: 128 MoE router gate projections (`router.proj`) remained strictly frozen during fine-tuning.
