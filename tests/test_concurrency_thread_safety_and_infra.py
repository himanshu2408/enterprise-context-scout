"""Wave 2c permanent regression tests: thread-local Tree-sitter, locks, Compose, Helm & Trivy."""

from __future__ import annotations

import concurrent.futures
import os
import re
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any
from uuid import uuid4

import pytest
import yaml

from context_scout.ast_engine.extractor import ASTExtractor
from context_scout.ast_engine.side_effect_extractor import SideEffectExtractor
from context_scout.plugins.languages.api_specs import ApiSpecsPlugin
from context_scout.plugins.languages.csharp import CSharpPlugin
from context_scout.plugins.languages.go import GoPlugin
from context_scout.plugins.languages.java_spring import JavaSpringPlugin
from context_scout.plugins.languages.kotlin import KotlinPlugin
from context_scout.plugins.languages.protobuf_grpc import ProtobufGrpcPlugin
from context_scout.plugins.languages.python_lang import PythonPlugin
from context_scout.plugins.languages.react_redux import ReactReduxPlugin
from context_scout.plugins.languages.rust import RustPlugin
from context_scout.plugins.languages.sql_dbt import SqlDbtPlugin
from context_scout.plugins.languages.storybook import StorybookPlugin
from context_scout.plugins.languages.templates_i18n import TemplatesI18nPlugin
from context_scout.plugins.languages.terraform import TerraformPlugin
from context_scout.plugins.languages.typescript_lang import TypeScriptPlugin
from context_scout.retrieval.rerank_utils import GPUMutualExclusionLock
from context_scout.retrieval.reranker import SentenceTransformersRerankerProvider
from context_scout.serving.sidecar_cosign_and_cli import parse_vllm_endpoints_from_env

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_ast_extractor_thread_local_parsers_and_diagnostics_isolation() -> None:
    """ASTExtractor isolates Parser, _active_tree, and last_parse_diagnostics per thread."""
    extractor = ASTExtractor()
    barrier_after_parse = threading.Barrier(2, timeout=10.0)
    barrier_before_exit = threading.Barrier(2, timeout=10.0)
    results: dict[str, dict[str, Any]] = {}
    errors: list[BaseException] = []

    def _run_bad() -> None:
        try:
            py_id = id(extractor.py_parser)
            ts_id = id(extractor.ts_parser)
            tsx_id = id(extractor.tsx_parser)
            syms, edges = extractor._parse_source_builtin(
                "def broken(\n    x = 1\n",
                "python",
                file_path="pkg/bad.py",
            )
            barrier_after_parse.wait()
            diag = extractor.last_parse_diagnostics
            tree = extractor._active_tree
            barrier_before_exit.wait()
            results["bad"] = {
                "py_id": py_id,
                "ts_id": ts_id,
                "tsx_id": tsx_id,
                "py_lang": extractor.py_lang,
                "syms": syms,
                "edges": edges,
                "diag": diag,
                "tree_has_error": getattr(getattr(tree, "root_node", None), "has_error", None),
            }
        except BaseException as exc:
            errors.append(exc)

    def _run_good() -> None:
        try:
            py_id = id(extractor.py_parser)
            ts_id = id(extractor.ts_parser)
            tsx_id = id(extractor.tsx_parser)
            syms, edges = extractor._parse_source_builtin(
                "def ok(x: int) -> int:\n    return x + 1\n",
                "python",
                file_path="pkg/ok.py",
            )
            barrier_after_parse.wait()
            diag = extractor.last_parse_diagnostics
            tree = extractor._active_tree
            barrier_before_exit.wait()
            results["good"] = {
                "py_id": py_id,
                "ts_id": ts_id,
                "tsx_id": tsx_id,
                "py_lang": extractor.py_lang,
                "syms": syms,
                "edges": edges,
                "diag": diag,
                "tree_has_error": getattr(getattr(tree, "root_node", None), "has_error", None),
            }
        except BaseException as exc:
            errors.append(exc)

    t_bad = threading.Thread(target=_run_bad)
    t_good = threading.Thread(target=_run_good)
    t_bad.start()
    t_good.start()
    t_bad.join(timeout=15.0)
    t_good.join(timeout=15.0)

    assert not errors, f"Worker thread raised: {errors}"
    assert results["bad"]["py_id"] != results["good"]["py_id"]
    assert results["bad"]["ts_id"] != results["good"]["ts_id"]
    assert results["bad"]["tsx_id"] != results["good"]["tsx_id"]
    assert results["bad"]["py_lang"] is results["good"]["py_lang"]

    assert results["bad"]["syms"] == []
    assert results["bad"]["diag"] is not None
    assert results["bad"]["diag"].has_parse_error is True
    assert results["bad"]["diag"].abstained is True
    assert results["bad"]["tree_has_error"] is True

    assert len(results["good"]["syms"]) == 1
    assert results["good"]["diag"] is not None
    assert results["good"]["diag"].has_parse_error is False
    assert results["good"]["diag"].abstained is False
    assert results["good"]["tree_has_error"] is False


def test_side_effect_extractor_thread_local_parsers_and_diagnostics_isolation() -> None:
    """SideEffectExtractor isolates Parser and last_parse_diagnostics across concurrent threads."""
    se_extractor = SideEffectExtractor()
    barrier = threading.Barrier(2, timeout=10.0)
    results: dict[str, tuple[int, Any]] = {}
    errors: list[BaseException] = []
    tid = uuid4()

    def _worker(tag: str, code: str, file_path: str) -> None:
        try:
            records = se_extractor.extract_from_source(
                code=code,
                language="python",
                file_path=file_path,
                domain_id="code_architecture_scout",
                repo_name="svc",
                allowed_scopes=["public"],
                tenant_id=tid,
            )
            barrier.wait()
            results[tag] = (len(records), se_extractor.last_parse_diagnostics)
        except BaseException as exc:
            errors.append(exc)

    t1 = threading.Thread(
        target=_worker,
        args=("bad", "def notify(\n    requests.post('https://hook.example.com'\n", "bad.py"),
    )
    t2 = threading.Thread(
        target=_worker,
        args=(
            "good",
            "import requests\n"
            "def notify():\n"
            "    requests.post('https://hooks.slack.com/services/T0/B0/X', json={})\n",
            "good.py",
        ),
    )
    t1.start()
    t2.start()
    t1.join(timeout=15.0)
    t2.join(timeout=15.0)

    assert not errors, f"Worker thread raised: {errors}"
    bad_count, bad_diag = results["bad"]
    good_count, good_diag = results["good"]
    assert bad_count == 0
    assert bad_diag is not None
    assert bad_diag.has_parse_error is True
    assert bad_diag.abstained is True

    assert good_count >= 1
    assert good_diag is not None
    assert good_diag.has_parse_error is False
    assert good_diag.abstained is False


_PLUGIN_CASES: list[tuple[str, type[Any], str, str, str, str]] = [
    (
        "python_lang",
        PythonPlugin,
        "pkg/bad.py",
        "def broken(\n    x = 1\n",
        "pkg/good.py",
        "def ok(x: int) -> int:\n    return x + 1\n",
    ),
    (
        "typescript_lang",
        TypeScriptPlugin,
        "src/bad.ts",
        "export function broken(x: number { return x; }\n",
        "src/good.ts",
        "export function ok(x: number): number { return x + 1; }\n",
    ),
    (
        "go",
        GoPlugin,
        "pkg/bad.go",
        "package main\nfunc Broken(x int { return x }\n",
        "pkg/good.go",
        "package main\nfunc Ok(x int) int { return x + 1 }\n",
    ),
    (
        "rust",
        RustPlugin,
        "src/bad.rs",
        "pub fn broken(x: i32 { x }\n",
        "src/good.rs",
        "pub fn ok(x: i32) -> i32 { x + 1 }\n",
    ),
    (
        "java_spring",
        JavaSpringPlugin,
        "src/Bad.java",
        "public class Bad { public int broken(int x { return x; } }\n",
        "src/Good.java",
        "public class Good { public int ok(int x) { return x + 1; } }\n",
    ),
    (
        "kotlin",
        KotlinPlugin,
        "src/Bad.kt",
        "class Bad { fun broken(x: Int { return x }\n",
        "src/Good.kt",
        "class Good {\n    fun ok(x: Int): Int {\n        return x + 1\n    }\n}\n",
    ),
    (
        "csharp",
        CSharpPlugin,
        "src/Bad.cs",
        "public class Bad { public int Broken(int x { return x; } }\n",
        "src/Good.cs",
        "public class Good { public int Ok(int x) { return x + 1; } }\n",
    ),
    (
        "react_redux",
        ReactReduxPlugin,
        "src/Bad.tsx",
        "export function BadBtn( { return <button>; }\n",
        "src/Good.tsx",
        "export function OkBtn() { return <button>Ok</button>; }\n",
    ),
    (
        "terraform",
        TerraformPlugin,
        "infra/bad.tf",
        'resource "null_resource" "bad" {\n  triggers = \n',
        "infra/good.tf",
        'resource "null_resource" "ok" {\n  triggers = { a = "1" }\n}\n',
    ),
    (
        "sql_dbt",
        SqlDbtPlugin,
        "models/bad.sql",
        "SELECT FROM WHERE GROUP BY (((\n",
        "models/good.sql",
        "SELECT id, name FROM users WHERE active = TRUE;\n",
    ),
    (
        "api_specs",
        ApiSpecsPlugin,
        "schema/bad.graphql",
        "type Query { health: \n",
        "schema/good.graphql",
        "type Query { health: String! }\n",
    ),
    (
        "protobuf_grpc",
        ProtobufGrpcPlugin,
        "proto/bad.proto",
        'syntax = "proto3";\nmessage Broken { string id = ;\n',
        "proto/good.proto",
        'syntax = "proto3";\nmessage Ping { string id = 1; }\n',
    ),
    (
        "storybook",
        StorybookPlugin,
        "src/Bad.stories.tsx",
        'export default { title: "Bad" ;\nexport const Broken = ( => <div;\n',
        "src/Good.stories.tsx",
        'export default { title: "Good" };\nexport const Primary = () => <div />;\n',
    ),
    (
        "templates_i18n",
        TemplatesI18nPlugin,
        "templates/bad.mjml",
        "<mjml><mj-body><mj-section></mjml>",
        "templates/good.mjml",
        "<mjml><mj-body><mj-section><mj-column><mj-text>Hi</mj-text></mj-column></mj-section></mj-body></mjml>",
    ),
]


@pytest.mark.parametrize(
    ("plugin_name", "plugin_cls", "bad_path", "bad_code", "good_path", "good_code"),
    _PLUGIN_CASES,
    ids=[case[0] for case in _PLUGIN_CASES],
)
def test_all_14_language_plugins_thread_local_diagnostics_isolation(
    plugin_name: str,
    plugin_cls: type[Any],
    bad_path: str,
    bad_code: str,
    good_path: str,
    good_code: str,
) -> None:
    """Syntax errors on Thread A never corrupt Thread B's diagnostics across 14 plugins."""
    plugin = plugin_cls()
    barrier = threading.Barrier(2, timeout=10.0)
    diags: dict[str, Any] = {}
    errors: list[BaseException] = []

    def _run(tag: str, code: str, fpath: str) -> None:
        try:
            plugin.extract_ast(code, file_path=fpath)
            barrier.wait()
            diags[tag] = plugin.last_parse_diagnostics
        except BaseException as exc:
            errors.append(exc)

    t_bad = threading.Thread(target=_run, args=("bad", bad_code, bad_path))
    t_good = threading.Thread(target=_run, args=("good", good_code, good_path))
    t_bad.start()
    t_good.start()
    t_bad.join(timeout=15.0)
    t_good.join(timeout=15.0)

    assert not errors, f"{plugin_name} thread raised: {errors}"
    bad_diag = diags["bad"]
    good_diag = diags["good"]
    assert bad_diag is not None and bad_diag.has_parse_error is True, (
        f"{plugin_name} bad thread lost has_parse_error: {bad_diag}"
    )
    assert bad_diag.abstained is True, f"{plugin_name} bad thread lost abstained: {bad_diag}"
    assert good_diag is not None and good_diag.has_parse_error is False, (
        f"{plugin_name} good thread corrupted by bad thread: {good_diag}"
    )
    assert good_diag.abstained is False, (
        f"{plugin_name} good thread abstained due to bad thread: {good_diag}"
    )


def test_cpu_cross_encoder_predict_serialized_by_per_model_lock(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Concurrent CPU CrossEncoder.predict calls must serialize via per-model threading.Lock."""

    class _OverlapDetectingCPUCrossEncoder:
        def __init__(self) -> None:
            self.device = "cpu"
            self._state_lock = threading.Lock()
            self._active_calls = 0
            self.max_concurrent = 0

        def predict(
            self,
            pairs: list[tuple[str, str]],
            *,
            batch_size: int = 32,
            show_progress_bar: bool = False,
        ) -> list[float]:
            _ = (batch_size, show_progress_bar)
            with self._state_lock:
                self._active_calls += 1
                if self._active_calls > self.max_concurrent:
                    self.max_concurrent = self._active_calls
                if self._active_calls > 1:
                    raise AssertionError("Overlapping CPU CrossEncoder.predict detected")
            try:
                time.sleep(0.025)
                return [0.5 for _ in pairs]
            finally:
                with self._state_lock:
                    self._active_calls -= 1

    fake_model = _OverlapDetectingCPUCrossEncoder()
    provider = SentenceTransformersRerankerProvider(model_id="BAAI/bge-reranker-v2-m3")
    monkeypatch.setattr(provider, "_get_model", lambda: fake_model)

    def _call(idx: int) -> list[float]:
        return provider.score_pairs(f"query {idx}", [f"doc {idx} a", f"doc {idx} b"])

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        outputs = list(pool.map(_call, range(6)))

    assert len(outputs) == 6
    assert fake_model.max_concurrent == 1


def test_gpu_mutual_exclusion_lock_mode_0600_and_refuses_symlinks_and_wrong_uid(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """GPUMutualExclusionLock creates 0o600 files and refuses symlinks (O_NOFOLLOW) & wrong UID."""
    lock_file = tmp_path / "gpu.lock"
    lock = GPUMutualExclusionLock(lock_path=lock_file, timeout_seconds=2.0)
    with lock:
        assert lock.is_locked() is True
        st = os.stat(lock_file)
        assert (st.st_mode & 0o777) == 0o600, f"Expected mode 0o600, got {oct(st.st_mode & 0o777)}"
    assert lock.is_locked() is False

    # Symlink refusal (O_NOFOLLOW)
    target = tmp_path / "target.txt"
    target.write_text("do_not_touch", encoding="utf-8")
    sym_lock = tmp_path / "sym.lock"
    sym_lock.symlink_to(target)
    with pytest.raises((OSError, PermissionError, RuntimeError)):
        GPUMutualExclusionLock(lock_path=sym_lock, timeout_seconds=1.0).acquire()
    assert target.read_text(encoding="utf-8") == "do_not_touch"

    # Wrong-UID refusal
    foreign_lock = tmp_path / "foreign.lock"
    foreign_lock.write_text("", encoding="utf-8")
    foreign_lock.chmod(0o600)
    target_ino = os.stat(foreign_lock).st_ino
    real_fstat = os.fstat
    real_lstat = os.lstat

    def _spoof_uid(stat_res: os.stat_result) -> os.stat_result:
        if stat_res.st_ino != target_ino:
            return stat_res
        vals = list(stat_res)
        vals[4] = os.getuid() + 1  # st_uid
        return os.stat_result(vals)

    monkeypatch.setattr(os, "fstat", lambda fd: _spoof_uid(real_fstat(fd)))
    monkeypatch.setattr(os, "lstat", lambda p, *a, **kw: _spoof_uid(real_lstat(p, *a, **kw)))
    with pytest.raises((OSError, PermissionError, RuntimeError)):
        GPUMutualExclusionLock(lock_path=foreign_lock, timeout_seconds=1.0).acquire()


def _run_resp_server_once(
    expected_password: str,
    *,
    auth_ok: bool = True,
    ping_ok: bool = True,
) -> tuple[int, threading.Thread, list[str]]:
    """Starts a real loopback TCP socket server speaking Redis RESP2 for one connection."""
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("127.0.0.1", 0))
    srv.listen(4)
    srv.settimeout(5.0)
    port = int(srv.getsockname()[1])
    seen_commands: list[str] = []

    def _read_resp_command(conn: socket.socket, buf: bytearray) -> list[str] | None:
        while b"\r\n" not in buf:
            chunk = conn.recv(4096)
            if not chunk:
                return None
            buf.extend(chunk)
        idx = buf.index(b"\r\n")
        first = bytes(buf[:idx]).decode("utf-8", errors="replace")
        del buf[: idx + 2]
        if first.startswith("*"):
            argc = int(first[1:])
            parts: list[str] = []
            for _ in range(argc):
                while b"\r\n" not in buf:
                    chunk = conn.recv(4096)
                    if not chunk:
                        return None
                    buf.extend(chunk)
                l_idx = buf.index(b"\r\n")
                header = bytes(buf[:l_idx]).decode("utf-8", errors="replace")
                del buf[: l_idx + 2]
                if not header.startswith("$"):
                    raise ValueError(f"Expected bulk string header, got {header!r}")
                blen = int(header[1:])
                while len(buf) < blen + 2:
                    chunk = conn.recv(4096)
                    if not chunk:
                        return None
                    buf.extend(chunk)
                parts.append(bytes(buf[:blen]).decode("utf-8", errors="replace"))
                del buf[: blen + 2]
            return parts
        return first.split()

    def _serve() -> None:
        try:
            conn, _ = srv.accept()
            with conn:
                conn.settimeout(5.0)
                buf = bytearray()
                authed = False
                while True:
                    cmd = _read_resp_command(conn, buf)
                    if not cmd:
                        break
                    op = cmd[0].upper()
                    seen_commands.append(op)
                    if op == "AUTH":
                        if auth_ok and len(cmd) >= 2 and cmd[1] == expected_password:
                            authed = True
                            conn.sendall(b"+OK\r\n")
                        else:
                            conn.sendall(b"-ERR invalid password\r\n")
                    elif op == "PING":
                        if not authed:
                            conn.sendall(b"-NOAUTH Authentication required.\r\n")
                        elif ping_ok:
                            conn.sendall(b"+PONG\r\n")
                        else:
                            conn.sendall(b"-ERR ping failed\r\n")
                    elif op == "QUIT":
                        conn.sendall(b"+OK\r\n")
                        break
                    else:
                        conn.sendall(b"-ERR unknown command\r\n")
        finally:
            srv.close()

    t = threading.Thread(target=_serve, daemon=True)
    t.start()
    return port, t, seen_commands


def test_compose_worker_healthcheck_uses_stdlib_socket_resp_and_no_latest_tags() -> None:
    """Compose worker healthcheck uses stdlib socket RESP AUTH+PING and pins all image tags."""
    compose_data = yaml.safe_load(
        (REPO_ROOT / "docker-compose.enterprise.yml").read_text(encoding="utf-8")
    )
    services = compose_data["services"]

    # Zero :latest tags in docker-compose.enterprise.yml
    for svc_name, svc_cfg in services.items():
        img = str(svc_cfg.get("image") or "")
        if img:
            assert not img.endswith(":latest"), f"Compose service {svc_name} uses :latest ({img})"

    # Zero :latest tags in Helm values.yaml
    values_data = yaml.safe_load(
        (REPO_ROOT / "deploy" / "helm" / "context-scout" / "values.yaml").read_text(
            encoding="utf-8"
        )
    )

    def _walk_images(node: Any, path: str = "") -> None:
        if isinstance(node, dict):
            if "repository" in node and "tag" in node:
                assert str(node["tag"]).strip() != "latest", (
                    f"Helm values.yaml {path}.tag must not be :latest"
                )
            for k, v in node.items():
                _walk_images(v, f"{path}.{k}" if path else str(k))
        elif isinstance(node, list):
            for idx, item in enumerate(node):
                _walk_images(item, f"{path}[{idx}]")

    _walk_images(values_data)

    # Extract actual worker healthcheck script from docker-compose.enterprise.yml
    hc_test = services["context-scout-worker"]["healthcheck"]["test"]
    assert isinstance(hc_test, list) and hc_test[0] == "CMD"
    assert "-c" in hc_test
    hc_script = hc_test[hc_test.index("-c") + 1]
    assert "import redis" not in hc_script
    assert "redis.from_url" not in hc_script
    assert "socket" in hc_script

    # Positive test against real loopback TCP RESP2 server
    from urllib.parse import quote

    pw = "resp_pw_#1!"
    port, srv_thread, seen_ok = _run_resp_server_once(pw, auth_ok=True, ping_ok=True)
    env_ok = os.environ.copy()
    env_ok["SCOUT_REDIS_URL"] = f"redis://:{quote(pw, safe='')}@127.0.0.1:{port}/0"
    proc_ok = subprocess.run(
        [sys.executable, "-c", hc_script],
        env=env_ok,
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
    srv_thread.join(timeout=5.0)
    assert proc_ok.returncode == 0, f"Worker healthcheck failed: {proc_ok.stderr}"
    assert "AUTH" in seen_ok and "PING" in seen_ok

    # Negative test: RESP auth failure must exit non-zero
    port_bad, srv_bad, _ = _run_resp_server_once(pw, auth_ok=False, ping_ok=True)
    env_bad = os.environ.copy()
    env_bad["SCOUT_REDIS_URL"] = f"redis://:wrong@127.0.0.1:{port_bad}/0"
    proc_bad = subprocess.run(
        [sys.executable, "-c", hc_script],
        env=env_bad,
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
    srv_bad.join(timeout=5.0)
    assert proc_bad.returncode != 0


def test_ci_trivy_scans_require_os_library_and_high_critical() -> None:
    """CI Trivy config & image scans require --pkg-types os,library and --severity HIGH,CRITICAL."""
    ci_text = (REPO_ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    trivy_lines = [
        ln.strip() for ln in ci_text.splitlines() if re.search(r"\btrivy\s+(?:config|image)\b", ln)
    ]
    assert len(trivy_lines) >= 2, "Expected both trivy config and trivy image steps in ci.yml"
    for ln in trivy_lines:
        assert "--severity HIGH,CRITICAL" in ln, f"Trivy scan missing HIGH,CRITICAL: {ln}"
        if re.search(r"\btrivy\s+image\b", ln):
            assert "--pkg-types os,library" in ln, (
                f"Trivy image missing --pkg-types os,library: {ln}"
            )
        assert not re.search(r"--severity\s+CRITICAL(?:\s|$)", ln), (
            f"Legacy CRITICAL-only Trivy severity found: {ln}"
        )


def test_sidecar_endpoint_precedence_prioritizes_admin_endpoint() -> None:
    """SCOUT_VLLM_ADMIN_ENDPOINT overrides ConfigMap SCOUT_VLLM_ENDPOINTS when both are set."""
    assert parse_vllm_endpoints_from_env(
        {
            "SCOUT_VLLM_ADMIN_ENDPOINT": "http://127.0.0.1:8001",
            "SCOUT_VLLM_ENDPOINTS": "http://vllm-0.headless:8001,http://vllm-1.headless:8001",
        }
    ) == ("http://127.0.0.1:8001",)
    assert parse_vllm_endpoints_from_env(
        {
            "SCOUT_VLLM_ADMIN_ENDPOINT": "   ",
            "SCOUT_VLLM_ENDPOINTS": "http://vllm-0.headless:8001,http://vllm-1.headless:8001",
        }
    ) == ("http://vllm-0.headless:8001", "http://vllm-1.headless:8001")
