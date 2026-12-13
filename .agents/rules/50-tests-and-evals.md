---
trigger: glob
description: "Self-contained Testcontainers fixtures, zero laptop DB count assumptions, real BPE tokenizers, and negative-control mutation proofs."
globs: "**/tests/**, **/evals/**, **/src/context_scout/evals/**"
---
# Tests, Benchmarks, & Evaluation Harness Rules

1. **Self-Contained Fixtures:** Seed isolated test data via `Testcontainers` or
   `ephemeral_pg_domain`. Never assert hardcoded laptop row counts (`>= 14318`,
   `>= 30000`) or `~/.cache/huggingface` snapshots.
2. **Non-Tautological Gate Verification:** Missing `chunk_id`s in `EvaluationHarness`
   MUST score `0%` (never verify `quote` against `quote`). Include negative-control
   mutation proofs on security and abstention gates.
3. **Honest Token & Recall Accounting:** Measure token savings with real BPE tokenizers
   (`AutoTokenizer`) and never label mocked generator tests as empirical benchmarks.
4. **Git Worktree Isolation & Repo Guards:** In linked `git worktree` checkouts (where
   `.venv` and `.env` are absent), reuse `UV_PROJECT_ENVIRONMENT` (or `uv sync --extra dev`),
   force isolated `Testcontainers` PG17 instead of falling back to `127.0.0.1:5432`, and
   run `tests/test_domain_neutrality_guard.py` alongside new tests so AST guards (such as
   `test_no_silent_broad_except_handlers`) never regress.
