#!/usr/bin/env bash
set -euo pipefail

export CI=true
export GIT_TERMINAL_PROMPT=0
export CONTEXT_SCOUT_USE_LIVE_MLX="${CONTEXT_SCOUT_USE_LIVE_MLX:-0}"

SCOPE="all"
PYTEST_TARGET="tests/"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --scope) SCOPE="$2"; shift 2 ;;
    --pytest-target) PYTEST_TARGET="$2"; shift 2 ;;
    *) echo "Unknown arg: $1" >&2; exit 2 ;;
  esac
done

STEP_TIMEOUT="${GATE_STEP_TIMEOUT:-900}"
if [[ "$SCOPE" == "fast" ]]; then
  STEP_TIMEOUT="${GATE_STEP_TIMEOUT:-180}"
fi

run_step() {
  local label="$1"
  shift
  local tmp_out
  tmp_out="$(mktemp "${TMPDIR:-/tmp}/gate_verify.XXXXXX")"
  echo "[RUN ] ${label} ..."
  set +e
  python3 - "$STEP_TIMEOUT" "$tmp_out" "$@" <<'PY'
import os
import selectors
import signal
import subprocess
import sys
import time

timeout = int(sys.argv[1])
out_path = sys.argv[2]
cmd = sys.argv[3:]

with open(out_path, "w", encoding="utf-8", errors="replace") as f:
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
        start_new_session=True,
    )
    assert proc.stdout is not None
    sel = selectors.DefaultSelector()
    sel.register(proc.stdout, selectors.EVENT_READ)
    deadline = time.monotonic() + timeout
    try:
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise subprocess.TimeoutExpired(cmd, timeout)
            events = sel.select(timeout=min(remaining, 1.0))
            if events:
                line = proc.stdout.readline()
                if line:
                    f.write(line)
                    f.flush()
                    stripped = line.lstrip()
                    if stripped.startswith("[PROG]") or stripped.startswith("[BATCH "):
                        sys.stdout.write(line)
                        sys.stdout.flush()
                    continue
                if proc.poll() is not None:
                    break
            elif proc.poll() is not None:
                break
        for tail_line in proc.stdout:
            f.write(tail_line)
            f.flush()
            stripped = tail_line.lstrip()
            if stripped.startswith("[PROG]") or stripped.startswith("[BATCH "):
                sys.stdout.write(tail_line)
                sys.stdout.flush()
        sys.exit(proc.wait())
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGTERM)
            proc.wait(timeout=5)
        except (ProcessLookupError, subprocess.TimeoutExpired):
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.wait()
        f.write(f"\n[TIMEOUT] Command exceeded {timeout}s and was killed.\n")
        sys.exit(124)
PY
  local rc=$?
  set -e
  if [[ $rc -eq 0 ]]; then
    local summary
    summary="$(tail -n 3 "$tmp_out" | tr '\n' ' ' | cut -c1-140)"
    echo "[PASS] ${label} :: ${summary}"
    rm -f "$tmp_out"
  else
    echo "[FAIL] ${label} (exit ${rc}) — last 45 lines:"
    tail -n 45 "$tmp_out"
    rm -f "$tmp_out"
    exit "$rc"
  fi
}

echo "=== Compact Gate Runner (scope=${SCOPE}) ==="

if git check-ignore -q AGENTS.md 2>/dev/null; then
  echo "[FAIL] gitignore-hygiene :: AGENTS.md is ignored by .gitignore!"
  exit 1
else
  echo "[PASS] gitignore-hygiene :: AGENTS.md is tracked cleanly"
fi

if [[ "$SCOPE" == "all" && "$PYTEST_TARGET" == "tests/" ]]; then
  if [[ -z "${GATE_PYTEST_WORKERS:-}" ]]; then
    _cpus="$(sysctl -n hw.ncpu 2>/dev/null || nproc 2>/dev/null || echo 6)"
    if (( _cpus >= 16 )); then
      PY_WORKERS=8
    elif (( _cpus >= 8 )); then
      PY_WORKERS=6
    else
      PY_WORKERS=4
    fi
  else
    PY_WORKERS="$GATE_PYTEST_WORKERS"
  fi
  lane_pids=()
  lane_names=()

  (
    run_step "pytest-full (${PY_WORKERS}w)" uv run python scripts/run_test_batches.py --mode full --include-live --workers "$PY_WORKERS"
  ) &
  lane_pids+=("$!")
  lane_names+=("pytest-full")

  (
    run_step "ruff-check" uv run ruff check .
    run_step "ruff-format-check" uv run ruff format --check .
    if grep -q "\[tool.mypy\]" pyproject.toml 2>/dev/null && uv run mypy --version >/dev/null 2>&1; then
      run_step "mypy-src" uv run mypy --strict src tests
    fi
    run_step "squawk-migrations" uv run python -m context_scout.db.migrations_runner --lint-squawk
  ) &
  lane_pids+=("$!")
  lane_names+=("python-static")

  if [[ -d "web-ui" && -f "web-ui/package.json" ]]; then
    (
      run_step "web-ui:lint" npm --prefix web-ui run lint
      run_step "web-ui:typecheck" npm --prefix web-ui run typecheck
      run_step "web-ui:test" npm --prefix web-ui run test
      run_step "web-ui:build" npm --prefix web-ui run build
    ) &
    lane_pids+=("$!")
    lane_names+=("web-ui")
  fi

  if command -v gitleaks >/dev/null 2>&1; then
    (
      run_step "gitleaks" gitleaks detect --no-banner --redact
    ) &
    lane_pids+=("$!")
    lane_names+=("gitleaks")
  fi

  lane_failed=0
  for idx in "${!lane_pids[@]}"; do
    pid="${lane_pids[$idx]}"
    lname="${lane_names[$idx]}"
    rc=0
    wait "$pid" || rc=$?
    if [[ $rc -ne 0 ]]; then
      echo "[FAIL] parallel-lane:${lname} exited with ${rc}" >&2
      lane_failed="$rc"
    fi
  done
  if [[ $lane_failed -ne 0 ]]; then
    exit "$lane_failed"
  fi
  echo "=== ALL REQUESTED GATES PASSED ==="
  exit 0
fi

if [[ "$SCOPE" == "all" || "$SCOPE" == "py" || "$SCOPE" == "fast" ]]; then
  run_step "ruff-check" uv run ruff check .
  run_step "ruff-format-check" uv run ruff format --check .
  if grep -q "\[tool.mypy\]" pyproject.toml 2>/dev/null && uv run mypy --version >/dev/null 2>&1; then
    run_step "mypy-src" uv run mypy --strict src tests
  fi
  run_step "squawk-migrations" uv run python -m context_scout.db.migrations_runner --lint-squawk
  if [[ "$SCOPE" == "fast" ]]; then
    local_batch_timeout="$STEP_TIMEOUT"
    STEP_TIMEOUT="${GATE_FAST_TOTAL_TIMEOUT:-900}"
    FAST_PY_CODE="$(cat <<'PY'
import os
import re
import signal
import subprocess
import sys

batch_timeout = int(sys.argv[1])
target = sys.argv[2]

ignore_args = [
    "--ignore-glob=tests/e2e/*.py",
    "--ignore-glob=tests/test_live_*.py",
    "--ignore-glob=tests/test_step*.py",
    "--ignore-glob=tests/test_ws1_*.py",
    "--ignore-glob=tests/test_real_paper_*.py",
    "--ignore-glob=tests/test_zero_spend_*.py",
    "--ignore-glob=tests/test_postgres_*.py",
]

collect = subprocess.run(
    ["uv", "run", "pytest", target, *ignore_args, "--collect-only", "-q"],
    capture_output=True,
    text=True,
    check=False,
)
if collect.returncode != 0:
    sys.stdout.write(collect.stdout)
    sys.stderr.write(collect.stderr)
    sys.exit(collect.returncode)

node_files: list[str] = []
seen: set[str] = set()
for line in collect.stdout.splitlines():
    stripped = line.strip()
    fpath = ""
    if "::" in stripped:
        fpath = stripped.split("::", 1)[0].strip()
    elif re.match(r"^[^:\s]+\.py:\s*\d+$", stripped):
        fpath = stripped.rsplit(":", 1)[0].strip()
    if fpath and fpath not in seen:
        seen.add(fpath)
        node_files.append(fpath)

if not node_files:
    print("No test files collected for fast scope.", flush=True)
    sys.exit(1)

batch_size = 10
batches = [node_files[i : i + batch_size] for i in range(0, len(node_files), batch_size)]
totals = {"passed": 0, "failed": 0, "skipped": 0, "errors": 0}
summary_re = re.compile(r"(\d+)\s+(passed|failed|skipped|errors?)\b")
print(
    f"[PROG] pytest-fast: collected {len(node_files)} files in {len(batches)} batches ({len(batches)} pending)",
    flush=True,
)

for b_idx, batch in enumerate(batches, start=1):
    cmd = ["uv", "run", "pytest", *batch, "-v", "-rs", "--tb=short", "--maxfail=5"]
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        start_new_session=True,
    )
    try:
        out, _ = proc.communicate(timeout=batch_timeout)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGTERM)
            proc.wait(timeout=5)
        except (ProcessLookupError, subprocess.TimeoutExpired):
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.wait()
        print(f"[TIMEOUT] pytest-fast batch {b_idx}/{len(batches)} exceeded {batch_timeout}s: {batch}", flush=True)
        sys.exit(124)

    lines = [ln.strip() for ln in out.splitlines() if ln.strip()]
    tail = lines[-1] if lines else f"exit={proc.returncode}"
    for n_str, kind in summary_re.findall(tail):
        key = "errors" if kind.startswith("error") else kind
        totals[key] += int(n_str)

    if proc.returncode != 0:
        print(f"[FAIL] pytest-fast batch {b_idx}/{len(batches)} ({batch[0]}..{batch[-1]}):", flush=True)
        print("\n".join(out.splitlines()[-45:]), flush=True)
        sys.exit(proc.returncode)

    pending_batches = len(batches) - b_idx
    print(f"[BATCH {b_idx}/{len(batches)}] {len(batch)} files ({pending_batches} batches pending) :: {tail}", flush=True)

if totals["failed"] > 0 or totals["errors"] > 0 or totals["skipped"] > 0 or totals["passed"] == 0:
    print(f"[FAIL] pytest-fast totals violated zero-fail/zero-skip gate: {totals}", flush=True)
    sys.exit(1)

print(
    f"{totals['passed']} passed, {totals['failed']} failed, "
    f"{totals['skipped']} skipped, {totals['errors']} errors across {len(node_files)} files",
    flush=True,
)
PY
)"
    run_step "pytest-fast (${PYTEST_TARGET})" env PYTHONUNBUFFERED=1 python3 -c "$FAST_PY_CODE" "$local_batch_timeout" "$PYTEST_TARGET"
    STEP_TIMEOUT="$local_batch_timeout"
  else
    ALL_PY_CODE="$(cat <<'PY'
import os
import re
import subprocess
import sys
import time

target = sys.argv[1]
progress_interval = float(os.environ.get("GATE_PROGRESS_INTERVAL_S", "15"))

collect = subprocess.run(
    ["uv", "run", "pytest", target, "--collect-only", "-q"],
    capture_output=True,
    text=True,
    check=False,
)
total_tests = 0
collected_files: set[str] = set()
count_re = re.compile(r"^([^:\s]+\.py):\s*(\d+)$")
if collect.returncode == 0:
    for line in collect.stdout.splitlines():
        stripped = line.strip()
        m_cnt = count_re.match(stripped)
        if m_cnt:
            collected_files.add(m_cnt.group(1))
            total_tests += int(m_cnt.group(2))
        elif "::" in stripped:
            total_tests += 1
            collected_files.add(stripped.split("::", 1)[0].strip())
    if total_tests > 0:
        print(
            f"[PROG] pytest: collected {total_tests} tests across {len(collected_files)} files ({total_tests} pending)",
            flush=True,
        )

ansi_re = re.compile(r"\x1b\[[0-9;]*m")
case_re = re.compile(r"^([^\s:]+\.py)::.*\s(PASSED|FAILED|SKIPPED|ERROR|XFAIL|XPASS)(?:\s|$)")

proc = subprocess.Popen(
    ["uv", "run", "pytest", target, "-o", "addopts=--strict-markers", "-v", "-rs", "--tb=short", "--maxfail=5"],
    stdout=subprocess.PIPE,
    stderr=subprocess.STDOUT,
    text=True,
    encoding="utf-8",
    errors="replace",
    bufsize=1,
)
assert proc.stdout is not None

all_lines: list[str] = []
done = 0
live_passed = 0
live_failed = 0
started_at = time.monotonic()
last_emit = 0.0

for raw_line in proc.stdout:
    all_lines.append(raw_line)
    sys.stdout.write(raw_line)
    clean_line = ansi_re.sub("", raw_line).strip()
    match = case_re.match(clean_line)
    if match:
        current_file, status = match.group(1), match.group(2)
        done += 1
        if status in ("PASSED", "XFAIL", "XPASS"):
            live_passed += 1
        elif status in ("FAILED", "ERROR"):
            live_failed += 1
        elapsed = time.monotonic() - started_at
        should_emit = (
            done == 1
            or (total_tests > 0 and done == total_tests)
            or status in ("FAILED", "ERROR")
            or done % 100 == 0
            or (elapsed - last_emit) >= progress_interval
        )
        if should_emit:
            pending: int | str = max(total_tests - done, 0) if total_tests > 0 else "?"
            total_disp: int | str = total_tests if total_tests > 0 else "?"
            print(
                f"[PROG] pytest: {done}/{total_disp} done ({pending} pending, {live_passed} passed, {live_failed} failed, {elapsed:.1f}s) | {current_file}",
                flush=True,
            )
            last_emit = elapsed

rc = proc.wait()
sys.stdout.flush()
if rc != 0:
    sys.exit(rc)

summary_re = re.compile(r"(\d+)\s+(passed|failed|skipped|errors?)\b")
lines = [
    ln.strip()
    for ln in all_lines
    if ln.strip() and not ln.lstrip().startswith("[PROG]")
]
tail = lines[-1] if lines else ""
counts = {"passed": 0, "failed": 0, "skipped": 0, "errors": 0}
for n_str, kind in summary_re.findall(tail):
    key = "errors" if kind.startswith("error") else kind
    counts[key] += int(n_str)

if counts["failed"] > 0 or counts["errors"] > 0 or counts["skipped"] > 0 or counts["passed"] == 0:
    print(f"[FAIL] pytest zero-skip/zero-fail enforcement failed: {counts}", file=sys.stderr, flush=True)
    sys.exit(1)

print(
    f"{counts['passed']} passed, {counts['failed']} failed, "
    f"{counts['skipped']} skipped, {counts['errors']} errors",
    flush=True,
)
PY
)"
    run_step "pytest (${PYTEST_TARGET})" env PYTHONUNBUFFERED=1 python3 -c "$ALL_PY_CODE" "$PYTEST_TARGET"
  fi
fi

if [[ "$SCOPE" == "all" || "$SCOPE" == "ui" || "$SCOPE" == "fast" ]]; then
  if [[ -d "web-ui" && -f "web-ui/package.json" ]]; then
    run_step "web-ui:lint" npm --prefix web-ui run lint
    run_step "web-ui:typecheck" npm --prefix web-ui run typecheck
    run_step "web-ui:test" npm --prefix web-ui run test
    run_step "web-ui:build" npm --prefix web-ui run build
  fi
fi

if command -v gitleaks >/dev/null 2>&1; then
  run_step "gitleaks" gitleaks detect --no-banner --redact
fi

echo "=== ALL REQUESTED GATES PASSED ==="
