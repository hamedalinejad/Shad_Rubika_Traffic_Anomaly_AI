# -*- coding: utf-8 -*-
"""Start the TrafficWatch web dashboard (stdlib server + built React dist).

Usage (project root):
  bin\\python\\python.exe run_dashboard.py
  bin\\python\\python.exe run_dashboard.py --port 8766
  bin\\python\\python.exe run_dashboard.py 8766
  bin\\python\\python.exe run_dashboard.py --host 0.0.0.0 --port 8766 --auto-port

Environment (optional):
  DASHBOARD_HOST   default 127.0.0.1
  DASHBOARD_PORT   default 8765
"""

from __future__ import annotations
# Embedded Python may exclude the script directory and installed packages.
import sys, sysconfig
from pathlib import Path
for directory in (str(Path(__file__).resolve().parent), sysconfig.get_path("purelib")):
    if directory not in sys.path:
        sys.path.insert(0, directory)


import argparse
import os
import socket
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

WEB = ROOT / "web-dashboard"
DIST = WEB / "dist"


def _can_bind(host: str, port: int) -> bool:
    """Return True if we can bind the port (more reliable than connect_ex on Windows)."""
    bind_host = host if host not in ("",) else "0.0.0.0"
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            # Required on Windows so a TIME_WAIT from a previous run does not block forever.
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            sock.bind((bind_host, int(port)))
            return True
    except OSError:
        return False


def _find_free_port(host: str, start: int, tries: int = 30) -> int | None:
    for port in range(int(start), int(start) + int(tries)):
        if _can_bind(host, port):
            return port
    return None


def main() -> None:
    env_host = os.environ.get("DASHBOARD_HOST", "127.0.0.1")
    try:
        env_port = int(os.environ.get("DASHBOARD_PORT", "8765"))
    except ValueError:
        env_port = 8765

    parser = argparse.ArgumentParser(
        description="Start SHAD/RUBIKA web dashboard",
        epilog="Example: bin\\python\\python.exe run_dashboard.py --port 8766 --auto-port",
    )
    parser.add_argument(
        "--host",
        default=env_host,
        help="Bind address (127.0.0.1 = local only; 0.0.0.0 = all interfaces)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=None,
        help="TCP port (default from DASHBOARD_PORT or 8765)",
    )
    parser.add_argument(
        "port_positional",
        nargs="?",
        type=int,
        default=None,
        help="Optional port as positional arg, e.g. run_dashboard.py 8766",
    )
    parser.add_argument(
        "--auto-port",
        action="store_true",
        help="If requested port is busy, automatically try the next free ports",
    )
    args = parser.parse_args()

    requested_port = args.port if args.port is not None else args.port_positional
    if requested_port is None:
        requested_port = env_port
    host = str(args.host)
    port = int(requested_port)
    if not 1 <= port <= 65535:
        print(f"ERROR: Invalid TCP port {port}; expected a value between 1 and 65535.")
        raise SystemExit(2)

    print(f"Requested bind: host={host}  port={port}")
    if os.environ.get("DASHBOARD_PORT"):
        print(f"  (DASHBOARD_PORT env is set to {os.environ.get('DASHBOARD_PORT')})")

    if not DIST.is_dir() or not (DIST / "index.html").is_file():
        print("ERROR: React build not found.")
        print(f"  Expected: {DIST / 'index.html'}")
        print("  Build once on a machine with Node, then copy dist/ to the server:")
        print("    cd web-dashboard")
        print("    npm run build")
        raise SystemExit(2)

    if not _can_bind(host, port):
        if args.auto_port:
            free = _find_free_port(host, port + 1)
            if free is None:
                print(f"ERROR: Port {port} busy and no free port found in the next 30 ports.")
                raise SystemExit(3)
            print(f"WARN: Port {port} is busy — switching to free port {free}")
            port = free
        else:
            print(f"ERROR: Cannot bind {host}:{port} (already in use or not permitted).")
            print("  Another process is using this port, OR Windows denied the bind.")
            print("  Try exactly:")
            print(f"    bin\\python\\python.exe run_dashboard.py --host {host} --port {port + 1}")
            print("  Or auto-pick a free port:")
            print(f"    bin\\python\\python.exe run_dashboard.py --host {host} --port {port} --auto-port")
            print("  To see who holds 8765 on Windows:")
            print("    netstat -ano | findstr :8765")
            raise SystemExit(3)

    os.environ["DASHBOARD_HOST"] = host
    os.environ["DASHBOARD_PORT"] = str(port)

    server_py = WEB / "server.py"
    if not server_py.is_file():
        alt = DIST / "server.py"
        if alt.is_file():
            server_py = alt
        else:
            print(f"ERROR: server.py not found at {WEB / 'server.py'}")
            raise SystemExit(2)

    print("=" * 64)
    print("TrafficWatch dashboard launcher")
    print(f"  Project : {ROOT}")
    print(f"  Dist    : {DIST}")
    print(f"  Server  : {server_py}")
    print(f"  URL     : http://{host}:{port}/")
    if host == "127.0.0.1":
        print("  Note    : localhost only. For remote access use --host 0.0.0.0")
    print("=" * 64)

    import runpy

    # Keep launcher args out of server.py argv.
    sys.argv = [str(server_py)]
    os.chdir(ROOT)
    runpy.run_path(str(server_py), run_name="__main__")


if __name__ == "__main__":
    main()
