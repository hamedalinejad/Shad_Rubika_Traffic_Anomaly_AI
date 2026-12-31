from __future__ import annotations

import base64
import gzip
import json
import os
import re
import subprocess
import sys
import threading
import time
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse, unquote

WEB_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = WEB_DIR.parent if WEB_DIR.name.casefold() != "dist" else WEB_DIR.parent.parent
if not (PROJECT_ROOT / "collector_v4" / "registry.json").is_file():
    raise RuntimeError("Collector V4 registry not found; dashboard requires the V4-only project layout")
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
DIST_DIR = WEB_DIR if WEB_DIR.name.casefold() == "dist" else WEB_DIR / "dist"
if str(WEB_DIR) not in sys.path:
    sys.path.insert(0, str(WEB_DIR))

from dashboard_api.security import authorize_api_request, validate_remote_security

HOST = os.environ.get("DASHBOARD_HOST", "127.0.0.1")
PORT = int(os.environ.get("DASHBOARD_PORT", "8765"))
API_TOKEN = os.environ.get("DASHBOARD_API_TOKEN", "").strip()
ALLOWED_ORIGINS = {x.strip().rstrip("/") for x in os.environ.get("DASHBOARD_ALLOWED_ORIGINS", "").split(",") if x.strip()}


class DashboardServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True
    request_queue_size = 16

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._capacity = threading.BoundedSemaphore(8)

    def process_request(self, request, client_address):
        # Bound threads before spawning: slow refreshes otherwise pile up
        # while the browser starts a new request after cancellation.
        if not self._capacity.acquire(timeout=.25):
            try:
                request.settimeout(.25)
                request.sendall(b"HTTP/1.1 503 Service Unavailable\r\nRetry-After: 5\r\n"
                                b"Connection: close\r\nContent-Length: 0\r\n\r\n")
            except OSError:
                pass
            finally:
                self.shutdown_request(request)
            return
        try:
            super().process_request(request, client_address)
        except BaseException:
            self._capacity.release()
            raise

    def process_request_thread(self, request, client_address):
        try:
            super().process_request_thread(request, client_address)
        finally:
            self._capacity.release()


class DashboardHandler(SimpleHTTPRequestHandler):
    # Bound the lifetime of sockets abandoned during a chart refresh.
    timeout = 30

    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(DIST_DIR), **kwargs)

    def translate_path(self, path: str) -> str:
        requested = unquote(urlparse(path).path).strip("/")
        if requested == "_server-assets" or requested.startswith("_server-assets/"):
            return str(DIST_DIR / "__blocked_server_asset__")
        return super().translate_path(path)

    def handle(self) -> None:
        # Navigation or a zoom change may cancel an in-flight chart request.
        try:
            super().handle()
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass

    def log_message(self, fmt: str, *args) -> None:
        message = fmt % args
        print(f"[Dashboard] {self.address_string()} - {message}")
        try:
            if "/api/" not in message:
                return
            from system_log import log_event
            match = re.search(r'"\s+(\d{3})\s', message)
            status = int(match.group(1)) if match else 200
            level = "warning" if status >= 400 or "error" in message.lower() else "info"
            log_event("dashboard_http", source="dashboard_http", level=level,
                      message=f"{self.address_string()} {message}"[:500],
                      http_status=status)
        except Exception:
            pass

    def end_headers(self) -> None:
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Referrer-Policy", "strict-origin-when-cross-origin")
        self.send_header("Permissions-Policy", "camera=(), microphone=(), geolocation=()")
        path = urlparse(self.path).path
        if path.startswith("/api/"):
            self.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
        elif path.startswith("/assets/"):
            self.send_header("Cache-Control", "public, max-age=31536000, immutable")
        elif path == "/" or path.endswith(".html"):
            self.send_header("Cache-Control", "no-cache")
        else:
            self.send_header("Cache-Control", "public, max-age=300")
        super().end_headers()

    def send_json(self, status_code: int, payload: dict) -> None:
        try:
            self._write_json(status_code, payload)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, TimeoutError):
            self.close_connection = True

    def _write_json(self, status_code: int, payload: dict) -> None:
        body = json.dumps(payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False, default=str).encode("utf-8")
        compressed = False
        if "gzip" in str(self.headers.get("Accept-Encoding") or "").casefold() and len(body) >= 2048:
            packed = gzip.compress(body, compresslevel=4)
            if len(packed) < len(body):
                body, compressed = packed, True
        self.send_response(status_code)
        if compressed:
            self.send_header("Content-Encoding", "gzip")
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Vary", "Accept-Encoding")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _authorize(self, path: str, write: bool = False) -> bool:
        return authorize_api_request(self, path, write=write, host=HOST, api_token=API_TOKEN, allowed_origins=ALLOWED_ORIGINS)

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path.rstrip("/") or "/"
        if not self._authorize(path):
            return
        if path == "/api/ai/episodes":
            from dashboard_api.episodes import query
            try:
                payload = query(PROJECT_ROOT, parsed.query)
            except (ValueError, OverflowError):
                self.send_json(400, {"error":"Invalid signal or window"})
            except Exception:
                self.send_json(503, {"error":"Historical reference unavailable"})
            else:
                self.send_json(200, payload)
            return
        if path == "/api/ai/quality":
            from ai_engine.adaptive import quality
            self.send_json(200,list(quality(PROJECT_ROOT)))
            return
        if path == "/api/ai/foundation":
            from dashboard_api.foundation import curves
            try:
                self.send_json(200, curves(PROJECT_ROOT, parsed.query))
            except (KeyError, ValueError, OverflowError):
                self.send_json(400, {"error": "Invalid series or range"})
            return
        from dashboard_api.system_logs import handle_system_logs_get
        if handle_system_logs_get(self, path, parsed):
            return
        from dashboard_api.history_sync import handle_history_sync_get
        if handle_history_sync_get(self, path, parsed):
            return
        from dashboard_api.source_dashboard import handle_source_dashboard_get
        if handle_source_dashboard_get(self, path, parsed, {}):
            return
        from dashboard_api.ai_engine import handle_ai_get
        if handle_ai_get(self, path, parsed):
            return
        if path.startswith("/api/"):
            self.send_json(404, {"ok": False, "error": "unknown_endpoint", "path": path,
                                 "available": ["/api/network-monitor", "/api/source-dashboard", "/api/source-dashboard-overview", "/api/health", "/api/logs", "/api/logs/summary", "/api/ai/status", "/api/ai/train/start", "/api/ai/train/stop", "/api/ai/worker/start", "/api/ai/worker/stop", "/api/ai/shadow-curves", "/api/ai/forecast-curves", "/api/formula-v3/shadow-curves"]})
            return
        super().do_GET()

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path.rstrip("/") or "/"
        if not self._authorize(path, write=True):
            return
        if path == "/api/system/shutdown":
            try:
                self.send_json(202, _shutdown_services())
            except Exception as exc:
                self.send_json(503, {"ok": False, "error": f"{type(exc).__name__}: {exc}"})
            return
        from dashboard_api.history_sync import handle_history_sync_post
        if handle_history_sync_post(self, path, parsed):
            return
        from dashboard_api.ai_engine import handle_ai_post
        if handle_ai_post(self, path, parsed):
            return
        from dashboard_api.formula_v3_shadow import handle_formula_v3_post
        if handle_formula_v3_post(self, path, parsed):
            return
        self.send_json(404, {"ok": False, "error": "unknown_endpoint", "path": path})


def _shutdown_services() -> dict:
    if os.name != "nt":
        raise RuntimeError("Service shutdown is supported only on Windows hosts")
    root_literal = str(PROJECT_ROOT).replace("'", "''")
    script = r"""
$root = '__PROJECT_ROOT__'.ToLowerInvariant()
$self = __DASHBOARD_PID__
$targets = Get-CimInstance Win32_Process | Where-Object {
  $_.ProcessId -ne $self -and $_.ProcessId -ne $PID -and $_.CommandLine -and
  $_.CommandLine.ToLowerInvariant().Contains($root.TrimEnd('\') + '\') -and
  $_.CommandLine -match '(?i)run_ai_training_job[.]py|run_ai_walkforward_replay[.]py|run_history_sync[.]py|run_foundation[.]py|run_collector_v4\.py|run_ai_worker\.py|run_ai_dual_worker\.py|ai_engine[.]dual_worker|run_dashboard\.py|run_collector_v4_loop\.bat|run_ai_worker\.bat|run_ai_dual_worker\.bat'
}
$ids = @($targets | ForEach-Object { [int]$_.ProcessId })
foreach ($id in $ids) { & taskkill.exe /PID $id /T 2>$null | Out-Null }
Start-Sleep -Seconds 2
foreach ($id in $ids) { if (Get-Process -Id $id -ErrorAction SilentlyContinue) { & taskkill.exe /PID $id /T /F 2>$null | Out-Null } }
@{ stopped_process_ids = $ids } | ConvertTo-Json -Compress
""".replace("__PROJECT_ROOT__", root_literal).replace("__DASHBOARD_PID__", str(os.getpid()))
    encoded = base64.b64encode(script.encode("utf-16le")).decode("ascii")
    result = subprocess.run(["powershell.exe", "-NoProfile", "-NonInteractive", "-EncodedCommand", encoded], capture_output=True, text=True, timeout=25, check=False)
    if result.returncode:
        raise RuntimeError((result.stderr or result.stdout or "PowerShell process query failed")[:500])
    payload = json.loads(result.stdout.strip() or "{}")
    def stop_server():
        time.sleep(1)
        server = globals().get("_HTTP_SERVER")
        if server:
            server.shutdown()
    threading.Thread(target=stop_server, daemon=True).start()
    return {"ok": True, "stopping": True, "stopped_process_ids": payload.get("stopped_process_ids", [])}


def main() -> None:
    validate_remote_security(HOST, API_TOKEN, ALLOWED_ORIGINS)
    if not (DIST_DIR / "index.html").is_file():
        raise SystemExit(f"React build not found: {DIST_DIR / 'index.html'}")
    server = DashboardServer((HOST, PORT), DashboardHandler)
    globals()["_HTTP_SERVER"] = server
    print("=" * 64)
    print("Shad / Rubika Network Intelligence")
    print(f"Project : {PROJECT_ROOT}")
    print(f"Address : http://{HOST}:{PORT}/")
    print("Source  : Collector V4 Hot/Cold SQLite")
    print("AI API  : /api/ai/status · /api/ai/shadow-curves")
    print("Logs    : /api/logs · /api/logs/summary")
    print("=" * 64)
    try:
        from system_log import log_event
        log_event("dashboard_started", source="dashboard_server",
                  message="Dashboard server started", host=HOST, port=PORT)
    except Exception:
        pass
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        try:
            from system_log import log_event
            log_event("dashboard_stopped", source="dashboard_server",
                      message="Dashboard server stopped")
        except Exception:
            pass
        server.server_close()


if __name__ == "__main__":
    main()
