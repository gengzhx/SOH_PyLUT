"""云端 Wokwi CLI 无头仿真、HTTP 代理 WebSocket 桥接、配额熔断与哈希缓存。"""

from __future__ import annotations

import base64
import contextlib
import hashlib
import json
import os
from pathlib import Path
import select
import shutil
import socket
import ssl
import subprocess
import threading
from typing import Any, Mapping
from urllib.parse import unquote, urlsplit

from soh_pylut.deployment.protocol import parse_mcu_serial_log
from soh_pylut.deployment.targets import get_target_profile

WOKWI_DEFAULT_SERVER = "wss://wokwi.com/api/ws/beta"
PROXY_ENV_NAMES = ("https_proxy", "HTTPS_PROXY", "http_proxy", "HTTP_PROXY")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _find_wokwi_cli(explicit: str | None = None) -> str | None:
    if explicit:
        return explicit if Path(explicit).is_file() else shutil.which(explicit)
    return shutil.which("wokwi-cli") or (
        "/home/gengzhx/bin/wokwi-cli" if Path("/home/gengzhx/bin/wokwi-cli").is_file() else None
    )


def _proxy_url_from_environ(environ: Mapping[str, str]) -> str | None:
    for name in PROXY_ENV_NAMES:
        value = environ.get(name, "").strip()
        if not value:
            continue
        parsed = urlsplit(value)
        if parsed.scheme in {"http", "https"} and parsed.hostname:
            return value
    return None


def _redact_sensitive(text: str, environ: Mapping[str, str]) -> str:
    redacted = text
    for name in ("WOKWI_CLI_TOKEN", *PROXY_ENV_NAMES):
        value = environ.get(name, "")
        if value:
            redacted = redacted.replace(value, f"<{name.lower()}-redacted>")
    return redacted


def _recv_headers(stream: socket.socket, *, limit: int = 64 * 1024) -> tuple[bytes, bytes]:
    buf = bytearray()
    while b"\r\n\r\n" not in buf:
        chunk = stream.recv(4096)
        if not chunk:
            raise ConnectionError("connection closed before HTTP headers completed")
        buf.extend(chunk)
        if len(buf) > limit:
            raise ValueError("HTTP headers exceed relay limit")
    header, rem = bytes(buf).split(b"\r\n\r\n", 1)
    return header + b"\r\n\r\n", rem


def _rewrite_websocket_request(request: bytes, *, host: str, port: int) -> bytes:
    lines = request.decode("latin-1").split("\r\n")
    authority = host if port == 443 else f"{host}:{port}"
    out = [lines[0]]
    for line in lines[1:]:
        low = line.lower()
        if low.startswith("host:"):
            out.append(f"Host: {authority}")
        elif low.startswith("origin:"):
            out.append(f"Origin: https://{authority}")
        else:
            out.append(line)
    return "\r\n".join(out).encode("latin-1")


class _LocalWebSocketProxyBridge:
    """将 wokwi-cli 的 ws:// 连接通过 HTTP CONNECT 代理隧道转发至 wss://wokwi.com。"""

    def __init__(self, *, proxy_url: str, upstream_url: str) -> None:
        self.proxy_url = proxy_url
        self.upstream_url = upstream_url
        self.listen_port: int | None = None
        self._ready = threading.Event()
        self._stop = threading.Event()
        self._listener: socket.socket | None = None
        self._handlers: list[threading.Thread] = []
        self._thread = threading.Thread(target=self._serve, daemon=True)

    @property
    def local_server_url(self) -> str:
        assert self.listen_port is not None
        up = urlsplit(self.upstream_url)
        path = up.path or "/"
        if up.query:
            path += f"?{up.query}"
        return f"ws://127.0.0.1:{self.listen_port}{path}"

    def start(self) -> None:
        self._thread.start()
        if not self._ready.wait(timeout=5):
            raise TimeoutError("proxy bridge did not bind within 5s")

    def close(self) -> None:
        self._stop.set()
        if self._listener is not None:
            with contextlib.suppress(OSError):
                self._listener.close()
        self._thread.join(timeout=2)
        for h in self._handlers:
            h.join(timeout=1)

    def _serve(self) -> None:
        listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        listener.bind(("127.0.0.1", 0))
        listener.listen(8)
        listener.settimeout(0.2)
        self._listener = listener
        self.listen_port = int(listener.getsockname()[1])
        self._ready.set()
        while not self._stop.is_set():
            try:
                client, _ = listener.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            t = threading.Thread(target=self._handle, args=(client,), daemon=True)
            self._handlers.append(t)
            t.start()

    def _handle(self, client: socket.socket) -> None:
        proxy_s: socket.socket | None = None
        up_s: ssl.SSLSocket | None = None
        try:
            proxy = urlsplit(self.proxy_url)
            up = urlsplit(self.upstream_url)
            up_port = up.port or 443
            proxy_port = proxy.port or (443 if proxy.scheme == "https" else 80)
            proxy_s = socket.create_connection((str(proxy.hostname), proxy_port), timeout=10)
            if proxy.scheme == "https":
                proxy_s = ssl.create_default_context().wrap_socket(
                    proxy_s, server_hostname=str(proxy.hostname)
                )
            auth = f"{up.hostname}:{up_port}"
            lines = [f"CONNECT {auth} HTTP/1.1", f"Host: {auth}", "Proxy-Connection: Keep-Alive"]
            if proxy.username is not None:
                creds = f"{unquote(proxy.username)}:{unquote(proxy.password or '')}".encode("utf-8")
                lines.append(f"Proxy-Authorization: Basic {base64.b64encode(creds).decode('ascii')}")
            proxy_s.sendall(("\r\n".join(lines) + "\r\n\r\n").encode("ascii"))
            resp, rem = _recv_headers(proxy_s)
            status_parts = resp.split(b"\r\n", 1)[0].split()
            if len(status_parts) < 2 or status_parts[1] != b"200" or rem:
                return
            up_s = ssl.create_default_context().wrap_socket(proxy_s, server_hostname=up.hostname)
            proxy_s = None
            client.settimeout(10)
            req, req_rem = _recv_headers(client)
            up_s.sendall(_rewrite_websocket_request(req, host=str(up.hostname), port=up_port))
            if req_rem:
                up_s.sendall(req_rem)
            client.settimeout(None)
            up_s.settimeout(None)
            while not self._stop.is_set():
                readable, _, _ = select.select((client, up_s), (), (), 0.2)
                for src in readable:
                    dst = up_s if src is client else client
                    data = src.recv(64 * 1024)
                    if not data:
                        return
                    dst.sendall(data)
        except Exception:
            pass
        finally:
            for s in (up_s, proxy_s, client):
                if s is not None:
                    with contextlib.suppress(OSError):
                        s.close()


def _quota_refused(text: str) -> bool:
    low = text.lower()
    return "monthly ci minute quota" in low or ("quota" in low and "upgrade" in low)


def run_wokwi_simulation(
    case_dir: str | Path,
    *,
    target: str,
    repeats: int,
    inner_iters: int,
    input_count: int,
    timeout_ms: int = 15000,
    wokwi_cli: str | None = None,
    skip_existing: bool = True,
    tolerance: float = 5e-3,
) -> dict[str, Any]:
    """运行单次 Wokwi 云端仿真并解析串口单样本推理耗时，支持缓存与配额熔断。"""
    cdir = Path(case_dir).resolve()
    meta = json.loads((cdir / "meta.json").read_text(encoding="utf-8"))
    case_id = str(meta["case_id"])
    payload_sha = str(meta["payload_sha256"])
    result_path = cdir / "wokwi_result.json"
    serial_log = cdir / "wokwi_serial.log"

    elf_path = cdir / "firmware.elf"
    cache_key = _sha256_file(elf_path) if elf_path.is_file() else payload_sha

    if skip_existing and result_path.is_file():
        old = json.loads(result_path.read_text(encoding="utf-8"))
        if old.get("cache_key") == cache_key and old.get("status") == "SUCCESS":
            return old | {"cached": True}

    cli = _find_wokwi_cli(wokwi_cli)
    if not cli:
        return {"case_id": case_id, "status": "SKIPPED_CLI_MISSING", "reason": "wokwi-cli not found"}
    if not os.environ.get("WOKWI_CLI_TOKEN"):
        return {
            "case_id": case_id,
            "status": "SKIPPED_TOKEN_MISSING",
            "reason": "WOKWI_CLI_TOKEN is not set",
        }

    done_marker = f"SOH_MCU_DONE:{case_id}:{payload_sha}"
    cmd = [
        cli,
        "--timeout",
        str(int(timeout_ms)),
        "--serial-log-file",
        str(serial_log),
        "--expect-text",
        done_marker,
        "--quiet",
        str(cdir),
    ]

    base_env = dict(os.environ)
    upstream = base_env.get("WOKWI_CLI_SERVER", WOKWI_DEFAULT_SERVER).strip()
    proxy_url = _proxy_url_from_environ(base_env)
    bridge: _LocalWebSocketProxyBridge | None = None
    child_env = dict(base_env)

    try:
        if proxy_url and urlsplit(upstream).scheme == "wss":
            bridge = _LocalWebSocketProxyBridge(proxy_url=proxy_url, upstream_url=upstream)
            bridge.start()
            child_env["WOKWI_CLI_SERVER"] = bridge.local_server_url
        proc = subprocess.run(
            cmd,
            cwd=str(cdir),
            env=child_env,
            capture_output=True,
            text=True,
            check=False,
            timeout=max(30, timeout_ms // 1000 * 5),
        )
        cli_out = _redact_sensitive((proc.stdout or "") + "\n" + (proc.stderr or ""), base_env)
        rc = proc.returncode
    except subprocess.TimeoutExpired:
        cli_out = "host_timeout"
        rc = -1
    finally:
        if bridge is not None:
            bridge.close()

    (cdir / "wokwi_cli.log").write_text(cli_out, encoding="utf-8", errors="replace")

    if rc == 0 and serial_log.is_file():
        parsed = parse_mcu_serial_log(
            serial_log.read_text(encoding="utf-8", errors="replace"),
            expected_case_id=case_id,
            expected_payload_sha256=payload_sha,
            expected_target=target,
            expected_repeats=repeats,
            expected_inner_iters=inner_iters,
            expected_input_count=input_count,
            tolerance=tolerance,
        )
    elif _quota_refused(cli_out):
        parsed = {"status": "QUOTA_REFUSED", "reason": "wokwi_monthly_quota_exhausted"}
    elif rc == 42:
        parsed = {"status": "FAILED_TIMEOUT", "reason": "wokwi_simulation_timeout"}
    else:
        parsed = {"status": "FAILED_SIMULATION", "reason": f"cli_returncode_{rc}"}

    profile = get_target_profile(target)
    result = {
        **parsed,
        "case_id": case_id,
        "target": target,
        "clock_hz": profile["clock_hz"],
        "cache_key": cache_key,
        "evidence_class": "WOKWI_SIMULATOR_VIRTUAL_TIME",
    }
    result_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result
