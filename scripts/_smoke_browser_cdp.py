"""Stdlib-only Headless Chrome DevTools Protocol (CDP) multi-journey UI smoke helper."""

from __future__ import annotations

import base64
import contextlib
import hashlib
import json
import os
import shutil
import socket
import struct
import subprocess
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

_WS_GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"
_DEFAULT_CHROME_PATHS: tuple[str, ...] = (
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    "/Applications/Chromium.app/Contents/MacOS/Chromium",
)


def find_chrome_binary() -> Path | None:
    """Finds a Chrome/Chromium executable if installed locally."""
    env_bin = os.environ.get("SCOUT_CHROME_BIN", "").strip()
    if env_bin and Path(env_bin).is_file():
        return Path(env_bin)
    for raw in _DEFAULT_CHROME_PATHS:
        if Path(raw).is_file():
            return Path(raw)
    for name in ("google-chrome", "chromium", "chromium-browser"):
        resolved = shutil.which(name)
        if resolved:
            return Path(resolved)
    return None


class _StdlibCDPClient:
    """Minimal RFC 6455 WebSocket CDP client using Python stdlib sockets only."""

    def __init__(self, ws_url: str, timeout: float = 15.0) -> None:
        parsed = urlparse(ws_url)
        host = parsed.hostname or "127.0.0.1"
        port = parsed.port or 80
        path = parsed.path or "/"
        if parsed.query:
            path = f"{path}?{parsed.query}"

        self._sock = socket.create_connection((host, port), timeout=timeout)
        self._sock.settimeout(timeout)
        key = base64.b64encode(os.urandom(16)).decode("ascii")
        req = (
            f"GET {path} HTTP/1.1\r\n"
            f"Host: {host}:{port}\r\n"
            "Upgrade: websocket\r\n"
            "Connection: Upgrade\r\n"
            f"Sec-WebSocket-Key: {key}\r\n"
            "Sec-WebSocket-Version: 13\r\n\r\n"
        )
        self._sock.sendall(req.encode("ascii"))
        buf = b""
        while b"\r\n\r\n" not in buf:
            chunk = self._sock.recv(4096)
            if not chunk:
                raise ConnectionError("CDP WebSocket handshake closed unexpectedly")
            buf += chunk
        hdr_end = buf.index(b"\r\n\r\n") + 4
        headers_raw = buf[:hdr_end].decode("latin1")
        if "101 " not in headers_raw.splitlines()[0]:
            raise ConnectionError(f"CDP WebSocket handshake failed: {headers_raw[:200]}")
        expected_accept = base64.b64encode(
            hashlib.sha1(f"{key}{_WS_GUID}".encode("ascii")).digest()
        ).decode("ascii")
        if expected_accept not in headers_raw:
            raise ConnectionError("CDP Sec-WebSocket-Accept mismatch")

        self._rx_buf = bytearray(buf[hdr_end:])
        self._next_id = 1
        self.events: list[dict[str, Any]] = []

    def close(self) -> None:
        with contextlib.suppress(OSError):
            self._sock.close()

    def _recv_exact(self, n: int) -> bytes:
        while len(self._rx_buf) < n:
            chunk = self._sock.recv(65536)
            if not chunk:
                raise ConnectionError("CDP WebSocket EOF")
            self._rx_buf.extend(chunk)
        out = bytes(self._rx_buf[:n])
        del self._rx_buf[:n]
        return out

    def _send_text(self, payload: str) -> None:
        data = payload.encode("utf-8")
        mask = os.urandom(4)
        header = bytearray([0x81])
        length = len(data)
        if length < 126:
            header.append(0x80 | length)
        elif length < 65536:
            header.append(0x80 | 126)
            header.extend(struct.pack("!H", length))
        else:
            header.append(0x80 | 127)
            header.extend(struct.pack("!Q", length))
        header.extend(mask)
        masked = bytes(b ^ mask[i % 4] for i, b in enumerate(data))
        self._sock.sendall(bytes(header) + masked)

    def _read_message(self) -> dict[str, Any]:
        chunks: list[bytes] = []
        while True:
            b1, b2 = self._recv_exact(2)
            fin = (b1 & 0x80) != 0
            opcode = b1 & 0x0F
            length = b2 & 0x7F
            if length == 126:
                length = struct.unpack("!H", self._recv_exact(2))[0]
            elif length == 127:
                length = struct.unpack("!Q", self._recv_exact(8))[0]
            if (b2 & 0x80) != 0:
                mask = self._recv_exact(4)
                raw = self._recv_exact(length)
                body = bytes(b ^ mask[i % 4] for i, b in enumerate(raw))
            else:
                body = self._recv_exact(length)
            if opcode == 0x8:
                raise ConnectionError("CDP closed connection")
            if opcode == 0x9:
                # Pong with masked empty/echo frame
                continue
            chunks.append(body)
            if fin:
                break
        return dict(json.loads(b"".join(chunks).decode("utf-8")))

    def call(self, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        msg_id = self._next_id
        self._next_id += 1
        self._send_text(json.dumps({"id": msg_id, "method": method, "params": params or {}}))
        while True:
            msg = self._read_message()
            if msg.get("id") == msg_id:
                if "error" in msg:
                    raise RuntimeError(f"CDP error for {method}: {msg['error']}")
                res = msg.get("result")
                return dict(res) if isinstance(res, dict) else {}
            if "method" in msg:
                self.events.append(msg)

    def drain_events(self, duration_s: float = 0.5) -> None:
        deadline = time.monotonic() + duration_s
        prev_timeout = self._sock.gettimeout()
        self._sock.settimeout(0.1)
        try:
            while time.monotonic() < deadline:
                try:
                    msg = self._read_message()
                    if "method" in msg:
                        self.events.append(msg)
                except TimeoutError:
                    continue
        finally:
            self._sock.settimeout(prev_timeout)


def run_browser_ui_smoke(base_url: str, *, timeout_s: float = 25.0) -> dict[str, Any]:
    """Drives the React Web UI via headless Chrome CDP and verifies zero errors / egress."""
    chrome = find_chrome_binary()
    if chrome is None:
        return {
            "skipped": True,
            "reason": "chrome_binary_not_found",
            "console_errors": [],
            "page_errors": [],
            "external_egress_urls": [],
            "tabs_verified": [],
        }

    with tempfile.TemporaryDirectory(prefix="ecs_cdp_") as user_dir:
        port_file = Path(user_dir) / "DevToolsActivePort"
        proc = subprocess.Popen(
            [
                str(chrome),
                "--headless=new",
                "--disable-gpu",
                "--no-sandbox",
                "--disable-dev-shm-usage",
                "--remote-debugging-port=0",
                f"--user-data-dir={user_dir}",
                "about:blank",
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        client: _StdlibCDPClient | None = None
        try:
            deadline = time.monotonic() + timeout_s
            debug_port: int | None = None
            while time.monotonic() < deadline:
                if port_file.is_file():
                    raw_port_txt = port_file.read_text(encoding="utf-8", errors="ignore")
                    lines = [ln.strip() for ln in raw_port_txt.splitlines() if ln.strip()]
                    if lines and lines[0].isdigit():
                        debug_port = int(lines[0])
                        break
                time.sleep(0.15)
            if debug_port is None:
                raise RuntimeError("Headless Chrome did not write DevToolsActivePort")

            target_ws: str | None = None
            while time.monotonic() < deadline:
                with urllib.request.urlopen(
                    f"http://127.0.0.1:{debug_port}/json/list", timeout=2.0
                ) as resp:
                    targets = json.loads(resp.read().decode("utf-8"))
                page_target = next(
                    (
                        t
                        for t in targets
                        if isinstance(t, dict)
                        and t.get("type") == "page"
                        and t.get("webSocketDebuggerUrl")
                    ),
                    None,
                )
                if page_target is not None:
                    target_ws = str(page_target["webSocketDebuggerUrl"])
                    break
                time.sleep(0.15)
            if target_ws is None:
                raise RuntimeError("Headless Chrome exposed no page WebSocket debugger URL")

            client = _StdlibCDPClient(target_ws, timeout=timeout_s)
            client.call("Page.enable")
            client.call("Runtime.enable")
            client.call("Log.enable")
            client.call("Network.enable")
            client.call("Page.navigate", {"url": f"{base_url.rstrip('/')}/"})

            # Wait for React root & navigation tabs to render.
            tabs_ready = False
            while time.monotonic() < deadline:
                ev = client.call(
                    "Runtime.evaluate",
                    {
                        "expression": (
                            "Boolean(document.querySelector('[data-testid=\"view-tab-workbench\"]')"
                            " && document.body && document.body.innerText.length > 40)"
                        ),
                        "returnByValue": True,
                    },
                )
                if ev.get("result", {}).get("value") is True:
                    tabs_ready = True
                    break
                client.drain_events(0.15)
            if not tabs_ready:
                raise RuntimeError("Web UI did not hydrate workbench tabs before timeout")

            tabs_verified: list[str] = []
            for tab_id in (
                "view-tab-workbench",
                "view-tab-product-truth",
                "view-tab-architecture-map",
                "view-tab-specialization-admin",
                "view-tab-workbench",
            ):
                res = client.call(
                    "Runtime.evaluate",
                    {
                        "expression": (
                            f"(() => {{ const el = document.querySelector("
                            f"'[data-testid=\"{tab_id}\"]'); if (!el) return false; "
                            f"el.click(); return true; }})()"
                        ),
                        "returnByValue": True,
                    },
                )
                if res.get("result", {}).get("value") is True:
                    tabs_verified.append(tab_id)
                client.drain_events(0.25)

            client.drain_events(0.5)
            console_errors: list[str] = []
            page_errors: list[str] = []
            external_egress: list[str] = []
            csp_headers: list[str] = []

            for ev in client.events:
                method = ev.get("method")
                params = ev.get("params") or {}
                if method == "Runtime.consoleAPICalled" and params.get("type") == "error":
                    console_errors.append(json.dumps(params.get("args", [])))
                elif method == "Log.entryAdded":
                    entry = params.get("entry") or {}
                    if entry.get("level") == "error":
                        console_errors.append(str(entry.get("text") or "log error"))
                elif method == "Runtime.exceptionThrown":
                    page_errors.append(json.dumps(params.get("exceptionDetails", {})))
                elif method == "Network.requestWillBeSent":
                    req_url = str((params.get("request") or {}).get("url") or "")
                    parsed = urlparse(req_url)
                    if parsed.scheme in {"http", "https"} and parsed.hostname not in {
                        "127.0.0.1",
                        "localhost",
                        "::1",
                    }:
                        external_egress.append(req_url)
                elif method == "Network.responseReceived" and params.get("type") == "Document":
                    hdrs = {
                        str(k).lower(): str(v)
                        for k, v in ((params.get("response") or {}).get("headers") or {}).items()
                    }
                    if "content-security-policy" in hdrs:
                        csp_headers.append(hdrs["content-security-policy"])

            return {
                "skipped": False,
                "tabs_verified": tabs_verified,
                "console_errors": console_errors,
                "page_errors": page_errors,
                "external_egress_urls": external_egress,
                "csp_present": bool(csp_headers),
            }
        finally:
            if client is not None:
                client.close()
            proc.terminate()
            try:
                proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                proc.kill()
