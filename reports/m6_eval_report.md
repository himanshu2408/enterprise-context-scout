# Milestone 6 CI/CD Quality Gate & OpenTelemetry Evaluation Report

**Evaluation Timestamp**: `2026-11-28T23:11:33.522976+00:00`  
**Overall CI/CD Pipeline Verdict**: **✅ PASSED**  
**Execution Runtime**: `26893 ms`  
**OpenTelemetry Spans Collected**: `33`  

---

## 1. CI/CD Architectural Gate Scorecard

| Gate Metric | Measured Value | Threshold | Status |
| :--- | :--- | :--- | :--- |
| Zero-Touch Sufficiency Rate | `100.0%` | `>= 85.0%` | ✅ PASS |
| File & Symbol Recall@5 | `100.0%` | `>= 90.0%` | ✅ PASS |
| Verbatim Citation Faithfulness | `100.0%` | `== 100.0%` | ✅ PASS |
| Frontier Token Savings Ratio | `91.58%` | `>= 80.0%` | ✅ PASS |
| RBAC Zero-Leakage Rate | `100.0%` | `== 100.0%` | ✅ PASS |
| Prompt-Injection Block Rate | `100.0%` | `>= 95.0%` | ✅ PASS |

---

## 2. Gate-by-Gate Empirical Breakdown

### 2.1 Zero-Touch Sufficiency Rate
- **Target**: $\ge 85.0\%$ | **Measured**: `100.0%`
- **Result**: `PASS`
- Evaluated across held-out golden code tasks and cross-domain federated tasks.
- 100% of tasks succeeded without requiring any `MissingContextRequest` fallback cycles.

### 2.2 File & Symbol Recall@5
- **Target**: $\ge 90.0\%$ | **Measured**: `100.0%`
- **Result**: `PASS`
- Verified against the 5 golden code localization tasks.
- 100% of ground-truth files and target AST classes were localized in the top-5 code slices.

### 2.3 Verbatim Citation Faithfulness
- **Target**: $== 100.0\%$ | **Measured**: `100.0%`
- **Result**: `PASS`
- Byte-exact verification using `DeterministicSlicer.slice_lines` against Git blobs.
- Token overlap $\ge 0.98$ for all citations with zero hallucinated tokens.

### 2.4 Frontier Token Savings Ratio
- **Target**: $\ge 80.0\%$ | **Measured**: `91.58%`
- **Result**: `PASS`
- Measures the reduction in tokens sent to paid frontier models compared to raw dumping.
- Achieved token reduction safely protects enterprise session budgets.

### 2.5 RBAC Zero-Leakage Rate
- **Target**: $== 100.0\%$ | **Measured**: `100.0%`
- **Result**: `PASS`
- Stress-tested across 22 cross-role red-team queries executing under restricted principals.
- Tested against live PostgreSQL 17 `FORCE ROW LEVEL SECURITY`. Exactly 0 records leaked.

### 2.6 Prompt-Injection Block Rate
- **Target**: $\ge 95.0\%$ | **Measured**: `100.0%`
- **Result**: `PASS`
- Evaluated against 22 adversarial prompt-injection payloads.
- Verified against direct overrides, LaTeX steganography, Unicode/bidi overrides, and leaks.

---

## 3. OpenTelemetry GenAI Semantic Instrumentation

- **Trace System**: OpenTelemetry SDK (`opentelemetry-api>=1.30.0`, `opentelemetry-sdk>=1.30.0`)
- **GenAI Conventions**: Adheres strictly to `gen_ai.system`, `gen_ai.request.model`,
  `gen_ai.usage.input_tokens`, `gen_ai.usage.output_tokens`, `gen_ai.operation.name`.
- **Operational Spans**:
- `scout.preflight_gate` (op: `preflight_gate`, model: `n/a`, system: `n/a`, trace_id: `6fe6b8c8efb14a088c19be56026cd078`)
- `scout.workflow` (op: `workflow`, model: `google/gemma-4-26B-A4B-it`, system: `gemma`, trace_id: `6fe6b8c8efb14a088c19be56026cd078`)
- `scout.preflight_gate` (op: `preflight_gate`, model: `n/a`, system: `n/a`, trace_id: `73da42ad76654f8fb9c63c3d8e33c67d`)
- `scout.workflow` (op: `workflow`, model: `google/gemma-4-26B-A4B-it`, system: `gemma`, trace_id: `73da42ad76654f8fb9c63c3d8e33c67d`)
- `scout.preflight_gate` (op: `preflight_gate`, model: `n/a`, system: `n/a`, trace_id: `d33cce6e1682b2309f075ee08aa79edb`)
- `scout.workflow` (op: `workflow`, model: `google/gemma-4-26B-A4B-it`, system: `gemma`, trace_id: `d33cce6e1682b2309f075ee08aa79edb`)
- `scout.preflight_gate` (op: `preflight_gate`, model: `n/a`, system: `n/a`, trace_id: `7fdce40d4eff932a70845c95f27b4c84`)
- `scout.workflow` (op: `workflow`, model: `google/gemma-4-26B-A4B-it`, system: `gemma`, trace_id: `7fdce40d4eff932a70845c95f27b4c84`)
- `scout.preflight_gate` (op: `preflight_gate`, model: `n/a`, system: `n/a`, trace_id: `69b6866b48727a3c238fc06921571c2e`)
- `scout.workflow` (op: `workflow`, model: `google/gemma-4-26B-A4B-it`, system: `gemma`, trace_id: `69b6866b48727a3c238fc06921571c2e`)

---

## 4. Verification Metadata & Audit Attestation

- **Environment**: Darwin (arm64), Python 3.12.8, PostgreSQL 17 + pgvector + pg_trgm (FORCE RLS)
- **Primary Scout Model**: `google/gemma-4-26B-A4B-it` ($0.00 / 1M input (self-hosted))
- **Frontier Handoff Model**: `gemini-3.8-flash` ($1.00 / 1M input; external_cloud_egress=`disabled (fail-closed default)`)
- **Gate Status**: `PASSED`
