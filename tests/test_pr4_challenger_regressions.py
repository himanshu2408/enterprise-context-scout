"""Adversarial Challenger (Gate 2) regression tests for PR-4 concurrency & infra fixes."""

from __future__ import annotations

import concurrent.futures
import contextlib
import math
import os
import socket
import stat
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any
from urllib.parse import quote
from uuid import uuid4

import pytest
import yaml

from context_scout.agents.mlx_process_cache import ProcessMLXModelCache
from context_scout.ast_engine.extractor import ASTExtractor
from context_scout.ast_engine.side_effect_extractor import SideEffectExtractor
from context_scout.plugins.languages.go import GoPlugin
from context_scout.plugins.languages.java_spring import JavaSpringPlugin
from context_scout.plugins.languages.kotlin import KotlinPlugin
from context_scout.plugins.languages.rust import RustPlugin
from context_scout.plugins.languages.sql_dbt import SqlDbtPlugin
from context_scout.plugins.languages.typescript_lang import TypeScriptPlugin
from context_scout.retrieval.rerank_utils import GPUContentionError, GPUMutualExclusionLock
from context_scout.retrieval.reranker import SentenceTransformersRerankerProvider
from context_scout.serving.sidecar_cosign_and_cli import (
    DEFAULT_VLLM_ADMIN_ENDPOINT,
    parse_vllm_endpoints_from_env,
)
from context_scout.whole_doc.rerank import LogitCascadeReranker

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_pr4_concurrent_treesitter_stress_no_cross_thread_contamination() -> None:
    """10 threads x 24 mixed valid/invalid files keep diagnostics and _active_tree isolated."""
    extractor = ASTExtractor()
    se_extractor = SideEffectExtractor()
    plugins: dict[str, Any] = {
        "go": GoPlugin(),
        "rust": RustPlugin(),
        "kotlin": KotlinPlugin(),
        "java_spring": JavaSpringPlugin(),
        "typescript_lang": TypeScriptPlugin(),
        "sql_dbt": SqlDbtPlugin(),
    }
    cases: list[tuple[str, str, str, str, bool]] = [
        (
            "go",
            "pkg/good.go",
            "package main\nfunc Add(a int, b int) int { return a + b }\n",
            "go",
            False,
        ),
        ("go", "pkg/bad.go", "package main\nfunc Broken(a int { return a }\n", "go", True),
        ("rust", "src/good.rs", "pub fn add(a: i32, b: i32) -> i32 { a + b }\n", "rust", False),
        ("rust", "src/bad.rs", "pub fn broken(a: i32 { a }\n", "rust", True),
        (
            "kotlin",
            "src/Good.kt",
            "class Good {\n    fun add(a: Int, b: Int): Int {\n        return a + b\n    }\n}\n",
            "kotlin",
            False,
        ),
        ("kotlin", "src/Bad.kt", "class Bad { fun broken(a: Int { return a }\n", "kotlin", True),
        (
            "java_spring",
            "src/Good.java",
            "public class Good { public int add(int a, int b) { return a + b; } }\n",
            "java",
            False,
        ),
        (
            "java_spring",
            "src/Bad.java",
            "public class Bad { public int broken(int a { return a; } }\n",
            "java",
            True,
        ),
        (
            "typescript_lang",
            "src/good.ts",
            "export function add(a: number, b: number): number { return a + b; }\n",
            "typescript",
            False,
        ),
        (
            "typescript_lang",
            "src/bad.ts",
            "export function broken(a: number { return a; }\n",
            "typescript",
            True,
        ),
        (
            "sql_dbt",
            "models/good.sql",
            "SELECT id, total FROM orders WHERE status = 'paid';\n",
            "sql",
            False,
        ),
        ("sql_dbt", "models/bad.sql", "SELECT FROM WHERE GROUP BY (((\n", "sql", True),
    ]
    se_cases: list[tuple[str, str, str, bool]] = [
        (
            "python",
            "good.py",
            "import requests\n"
            "def send():\n"
            "    requests.post('https://hooks.slack.com/services/T/B/X', json={})\n",
            False,
        ),
        (
            "python",
            "bad.py",
            "def send(\n    requests.post('https://hooks.slack.com/services/T/B/X'\n",
            True,
        ),
        ("go", "good.go", 'package main\nfunc send() {\n    sendEmail("a@b.com")\n}\n', False),
        ("go", "bad.go", "package main\nfunc send( {\n", True),
        ("rust", "good.rs", 'fn send() { send_email("a@b.com"); }\n', False),
        ("rust", "bad.rs", "fn send( {\n", True),
        ("kotlin", "Good.kt", 'fun send() { sendEmail("a@b.com") }\n', False),
        ("kotlin", "Bad.kt", "fun send( {\n", True),
    ]

    n_threads = 10
    steps = 24
    barrier = threading.Barrier(n_threads, timeout=15.0)
    errors: list[str] = []
    tid = uuid4()

    def _worker(t_idx: int) -> None:
        try:
            barrier.wait()
            for step in range(steps):
                p_name, fpath, code, lang_alias, expect_err = cases[(t_idx + step) % len(cases)]
                plugin = plugins[p_name]
                syms, _ = plugin.extract_ast(code, file_path=fpath)
                diag = plugin.last_parse_diagnostics
                if (
                    diag is None
                    or bool(diag.has_parse_error) != expect_err
                    or bool(diag.abstained) != expect_err
                ):
                    errors.append(
                        f"T{t_idx} step {step} {p_name}: expected err={expect_err}, got {diag}"
                    )
                    return
                if expect_err and syms:
                    errors.append(f"T{t_idx} step {step} {p_name}: non-empty syms on error")
                    return

                py_bad = (t_idx + step) % 2 == 1
                py_code = (
                    "def broken(\n x=1\n" if py_bad else "def ok(x: int) -> int:\n    return x\n"
                )
                b_syms, _ = extractor._parse_source_builtin(py_code, "python", file_path="m.py")
                b_diag = extractor.last_parse_diagnostics
                tree = extractor._active_tree
                if b_diag is None or tree is None:
                    errors.append(f"T{t_idx} step {step} builtin missing diag or _active_tree")
                    return
                if (
                    bool(b_diag.has_parse_error) != py_bad
                    or bool(tree.root_node.has_error) != py_bad
                ):
                    errors.append(
                        f"T{t_idx} step {step} builtin race: py_bad={py_bad}, diag={b_diag}"
                    )
                    return
                if not py_bad and not b_syms:
                    errors.append(f"T{t_idx} step {step} builtin valid parse returned empty syms")
                    return

                ps_syms, _ = extractor.parse_source(code, lang_alias, file_path=fpath)
                ps_diag = extractor.last_parse_diagnostics
                if ps_diag is None or bool(ps_diag.has_parse_error) != expect_err:
                    errors.append(
                        f"T{t_idx} step {step} parse_source({fpath}): "
                        f"expected err={expect_err}, got {ps_diag}"
                    )
                    return
                if expect_err and ps_syms:
                    errors.append(
                        f"T{t_idx} step {step} parse_source({fpath}): non-empty syms on err"
                    )
                    return

                se_lang, se_path, se_code, se_err = se_cases[(t_idx + step) % len(se_cases)]
                recs = se_extractor.extract_from_source(
                    code=se_code,
                    language=se_lang,
                    file_path=se_path,
                    domain_id="test_domain",
                    repo_name="repo",
                    allowed_scopes=["public"],
                    tenant_id=tid,
                )
                se_diag = se_extractor.last_parse_diagnostics
                if (
                    se_diag is None
                    or bool(se_diag.has_parse_error) != se_err
                    or bool(se_diag.abstained) != se_err
                ):
                    errors.append(
                        f"T{t_idx} step {step} SideEffect({se_path}): "
                        f"expected err={se_err}, got {se_diag}"
                    )
                    return
                if se_err and recs:
                    errors.append(
                        f"T{t_idx} step {step} SideEffect({se_path}): non-empty recs on err"
                    )
                    return
        except BaseException as exc:
            errors.append(f"T{t_idx} raised {type(exc).__name__}: {exc}")

    threads = [threading.Thread(target=_worker, args=(i,)) for i in range(n_threads)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=60.0)
        assert not t.is_alive()
    assert not errors, f"Concurrent Tree-sitter errors: {errors[:5]}"


def test_pr4_gpu_lock_hardening_and_cpu_slots_model_serialization(tmp_path: Path) -> None:
    """GPUMutualExclusionLock tightens 0o666->0o600, rejects symlinks/FIFOs, serializes CPU."""
    perm_lock = tmp_path / "perm.lock"
    perm_lock.touch()
    os.chmod(perm_lock, 0o666)
    with GPUMutualExclusionLock(lock_path=perm_lock, timeout_seconds=2.0) as lk:
        assert lk.is_locked()
        assert stat.S_IMODE(os.stat(perm_lock).st_mode) == 0o600

    dangling_sym = tmp_path / "dangling.lock"
    dangling_sym.symlink_to(tmp_path / "nonexistent")
    with pytest.raises(PermissionError):
        GPUMutualExclusionLock(lock_path=dangling_sym, timeout_seconds=1.0).acquire()

    fifo_lock = tmp_path / "fifo.lock"
    os.mkfifo(fifo_lock)
    with pytest.raises(PermissionError):
        GPUMutualExclusionLock(lock_path=fifo_lock, timeout_seconds=1.0).acquire()

    contend_lock = tmp_path / "contend.lock"
    holder_ready = threading.Event()
    release_holder = threading.Event()

    def _hold() -> None:
        with GPUMutualExclusionLock(lock_path=contend_lock, timeout_seconds=5.0):
            holder_ready.set()
            release_holder.wait(timeout=3.0)

    t_hold = threading.Thread(target=_hold)
    t_hold.start()
    assert holder_ready.wait(timeout=3.0)
    with pytest.raises(GPUContentionError):
        GPUMutualExclusionLock(
            lock_path=contend_lock, timeout_seconds=0.1, poll_interval=0.01, non_blocking=True
        ).acquire()
    release_holder.set()
    t_hold.join(timeout=5.0)

    class _SlotsCPUModel:
        __slots__ = ("_active", "_lk", "device", "max_conc")

        def __init__(self) -> None:
            self.device = "cpu"
            self._lk = threading.Lock()
            self._active = 0
            self.max_conc = 0

        def predict(self, pairs: list[tuple[str, str]], **kwargs: Any) -> list[float]:
            _ = kwargs
            with self._lk:
                self._active += 1
                self.max_conc = max(self.max_conc, self._active)
                assert self._active == 1
            try:
                time.sleep(0.01)
                return [0.1 for _ in pairs]
            finally:
                with self._lk:
                    self._active -= 1

    slots_model = _SlotsCPUModel()
    prov = SentenceTransformersRerankerProvider(model_id="BAAI/bge-reranker-v2-m3")
    prov._get_model = lambda: slots_model  # type: ignore[method-assign]
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        results = list(
            pool.map(
                lambda i: prov.score_pair_tuples([(f"q{i}", "d0"), (f"q{i}", "d1")]),
                range(8),
            )
        )
    assert len(results) == 8
    assert slots_model.max_conc == 1


def test_pr4_mlx_process_cache_lease_contention_stress() -> None:
    """ProcessMLXModelCache never evicts leased models and releases leases cleanly under churn."""
    cache = ProcessMLXModelCache(max_models=2)

    def _loader(model_id: str, **kwargs: Any) -> tuple[str, str]:
        _ = kwargs
        time.sleep(0.002)
        return f"m:{model_id}", f"t:{model_id}"

    errors: list[str] = []
    barrier = threading.Barrier(10, timeout=10.0)
    models = ["m0", "m1", "m2", "m3"]

    def _worker(tid: int) -> None:
        try:
            barrier.wait()
            for step in range(30):
                mid = models[(tid + step) % len(models)]
                op = step % 5
                if op == 0:
                    with (
                        contextlib.suppress(RuntimeError),
                        cache.acquire_lease(mid, loader_fn=_loader),
                    ):
                        assert cache.evict(mid) is False
                elif op == 1:
                    with cache.hold_lease(mid):
                        time.sleep(0.001)
                elif op == 2:
                    with contextlib.suppress(RuntimeError):
                        cache.get_or_load(mid, loader_fn=_loader)
                elif op == 3:
                    cache.evict(mid)
                else:
                    cache.clear()
                st = cache.stats()
                assert len(st["loaded_keys"]) <= cache.max_models
        except BaseException as exc:
            errors.append(f"T{tid}: {type(exc).__name__}: {exc}")

    threads = [threading.Thread(target=_worker, args=(i,)) for i in range(10)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=30.0)
        assert not t.is_alive()
    assert not errors, f"MLX cache errors: {errors[:5]}"
    assert cache.stats()["active_lease_count"] == 0


def test_ecs319_mlx_cache_clear_does_not_increment_evictions() -> None:
    """ECS-319: ProcessMLXModelCache.clear() resets unleased entries without bumping evictions."""
    from context_scout.agents.mlx_process_cache import (
        clear_all_process_mlx_caches,
        get_helper_mlx_cache,
    )

    helper = get_helper_mlx_cache()
    prior_evictions = helper.evictions
    helper.get_or_load("mlx-community/dummy-helper", loader_fn=lambda m, **_kw: (m, "tok"))
    cleared = clear_all_process_mlx_caches()
    assert cleared >= 1
    assert helper.evictions == prior_evictions
    assert helper.entries == {}


def test_pr4_logit_cascade_lru_bound_and_extreme_prior_blending() -> None:
    """LogitCascadeReranker bounds LRU at <=16,384 across threads and handles 0.0/1.0 priors."""

    class _MockScorer:
        def __init__(self, model_id: str, fn: Any = None) -> None:
            self.model_id = model_id
            self.calls = 0
            self._fn = fn or (lambda did: 0.5)

        def score_pairs(self, query: str, docs: list[tuple[str, str]]) -> dict[str, float]:
            _ = query
            self.calls += 1
            return {did: float(self._fn(did)) for did, _ in docs}

    reranker = LogitCascadeReranker(stage1_scorers=[_MockScorer("m1")], stage1_top_k=500)
    pool_ids = [f"d{i}" for i in range(400)]
    doc_texts = {d: f"txt {d}" for d in pool_ids}

    def _run(t_idx: int) -> None:
        for q_i in range(6):
            reranker.rerank(f"q_{t_idx}_{q_i}", pool_ids, doc_texts)

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(_run, range(8)))
    assert len(reranker._cache) == 16_384

    s_ext = _MockScorer("ext", fn=lambda did: 0.0 if did.startswith("zero") else 1.0)
    for weight in (0.0, 0.25, 1.0, 5.0):
        r_ext = LogitCascadeReranker(
            stage1_scorers=[s_ext],
            rrf_prior_weight=weight,
            preserve_tail_after_k=None,
        )
        refs = r_ext.rerank(
            "q",
            ["zero_hi", "zero_lo", "one_lo", "one_hi"],
            {"zero_hi": "t", "zero_lo": "t", "one_lo": "t", "one_hi": "t"},
            prior_scores={"zero_hi": 1.0, "zero_lo": 0.0, "one_lo": 0.0, "one_hi": 1.0},
        )
        for ref in refs:
            assert ref.logit_score is not None and math.isfinite(ref.logit_score)


def _run_redis7_semantics_resp_server(
    expected_pw: str | None,
) -> tuple[int, threading.Thread, list[list[str]]]:
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("127.0.0.1", 0))
    srv.listen(4)
    srv.settimeout(5.0)
    port = int(srv.getsockname()[1])
    cmds: list[list[str]] = []

    def _read_cmd(conn: socket.socket, buf: bytearray) -> list[str] | None:
        while b"\r\n" not in buf:
            chunk = conn.recv(4096)
            if not chunk:
                return None
            buf.extend(chunk)
        idx = buf.index(b"\r\n")
        first = bytes(buf[:idx]).decode("utf-8", errors="replace")
        del buf[: idx + 2]
        argc = int(first[1:])
        parts: list[str] = []
        for _ in range(argc):
            while b"\r\n" not in buf:
                chunk = conn.recv(4096)
                if not chunk:
                    return None
                buf.extend(chunk)
            l_idx = buf.index(b"\r\n")
            hdr = bytes(buf[:l_idx]).decode("utf-8", errors="replace")
            del buf[: l_idx + 2]
            blen = int(hdr[1:])
            while len(buf) < blen + 2:
                chunk = conn.recv(4096)
                if not chunk:
                    return None
                buf.extend(chunk)
            parts.append(bytes(buf[:blen]).decode("utf-8", errors="replace"))
            del buf[: blen + 2]
        return parts

    def _serve() -> None:
        try:
            conn, _ = srv.accept()
            with conn:
                conn.settimeout(5.0)
                buf = bytearray()
                authed = not expected_pw
                while True:
                    cmd = _read_cmd(conn, buf)
                    if not cmd:
                        break
                    cmds.append(cmd)
                    op = cmd[0].upper()
                    if op == "AUTH":
                        if not expected_pw:
                            conn.sendall(
                                b"-ERR AUTH <password> called without any password configured\r\n"
                            )
                        elif cmd[-1] == expected_pw:
                            authed = True
                            conn.sendall(b"+OK\r\n")
                        else:
                            conn.sendall(b"-WRONGPASS invalid username-password pair\r\n")
                    elif op == "PING":
                        conn.sendall(b"+PONG\r\n" if authed else b"-NOAUTH Auth required.\r\n")
                    else:
                        conn.sendall(b"-ERR unknown command\r\n")
        finally:
            srv.close()

    t = threading.Thread(target=_serve, daemon=True)
    t.start()
    return port, t, cmds


def test_compose_resp_healthcheck_empty_and_edge_passwords() -> None:
    """Compose worker RESP healthcheck handles @, %, :, and empty passwords (redis://:@host)."""
    compose_data = yaml.safe_load(
        (REPO_ROOT / "docker-compose.enterprise.yml").read_text(encoding="utf-8")
    )
    hc_test = compose_data["services"]["context-scout-worker"]["healthcheck"]["test"]
    hc_script = hc_test[hc_test.index("-c") + 1]

    for pw in ("p@ss@word", "100%pass%20", "pa:ss:word", "p@ss:100%word!"):
        port, t, cmds = _run_redis7_semantics_resp_server(pw)
        env = os.environ.copy()
        env["SCOUT_REDIS_URL"] = f"redis://:{quote(pw, safe='')}@127.0.0.1:{port}/0"
        proc = subprocess.run(
            [sys.executable, "-c", hc_script],
            env=env,
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        t.join(timeout=5.0)
        assert proc.returncode == 0, f"Password {pw!r} failed: {proc.stderr}"
        assert cmds == [["AUTH", pw], ["PING"]]

    # Regression: empty password URL `redis://:@host:port/0` must skip AUTH like RedisACLCache
    port_empty, t_empty, cmds_empty = _run_redis7_semantics_resp_server(None)
    env_empty = os.environ.copy()
    env_empty["SCOUT_REDIS_URL"] = f"redis://:@127.0.0.1:{port_empty}/0"
    proc_empty = subprocess.run(
        [sys.executable, "-c", hc_script],
        env=env_empty,
        capture_output=True,
        text=True,
        timeout=5,
        check=False,
    )
    t_empty.join(timeout=5.0)
    assert proc_empty.returncode == 0, (
        f"Empty password `redis://:@host` failed healthcheck: {proc_empty.stderr}"
    )
    assert cmds_empty == [["PING"]]

    assert parse_vllm_endpoints_from_env({}) == (DEFAULT_VLLM_ADMIN_ENDPOINT,)
    assert parse_vllm_endpoints_from_env(
        {
            "SCOUT_VLLM_ADMIN_ENDPOINT": "http://127.0.0.1:8001",
            "SCOUT_VLLM_ENDPOINTS": "http://vllm-0:8001,http://vllm-1:8001",
        }
    ) == ("http://127.0.0.1:8001",)
