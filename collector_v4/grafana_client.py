"""
Grafana HTTP client (Basic Auth) for /api/ds/query.
Multi-endpoint. Classifies timeout / unauthorized / network / reset.
"""

from __future__ import annotations

import base64
import http.client
import json
import os
import re
import socket
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Optional
def resolve_query_file_path(query_file: str | Path) -> Path:
    """Resolve a safe project-relative Collector V4 query file."""
    raw = str(query_file or "").strip().replace(chr(92), "/")
    if not raw or raw.startswith("/") or re.match(r"^[A-Za-z]:", raw) or ".." in raw.split("/"):
        raise ValueError("query_file must be a safe repository-relative path")
    if raw.startswith("config/queries/"):
        relative = raw[len("config/queries/"):]
    elif raw.startswith("queries/"):
        relative = raw[len("queries/"):]
    elif "/" not in raw:
        relative = raw
    else:
        raise ValueError("query_file must be under config/queries/")
    if not relative.lower().endswith(".json"):
        raise ValueError("query_file must identify a .json query")
    root = (ROOT / "config" / "queries").resolve()
    resolved = (root / relative).resolve()
    try:
        resolved.relative_to(root)
    except ValueError as exc:
        raise ValueError("query_file resolves outside config/queries") from exc
    if not resolved.is_file():
        raise FileNotFoundError(resolved)
    return resolved


ROOT = Path(__file__).resolve().parent.parent
SECRETS_CANDIDATES = [
    ROOT / "config" / "secrets.json",
    ROOT / "config" / "secrets.local.json",
]


class GrafanaClientError(Exception):
    def __init__(self, message: str, kind: str = "generic", status: int | None = None):
        super().__init__(message)
        self.kind = kind
        self.status = status


def load_secrets_file() -> dict[str, str]:
    for path in SECRETS_CANDIDATES:
        if not path.exists():
            continue
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            if not isinstance(data, dict):
                continue
            return {
                "user": str(
                    data.get("grafana_user")
                    or data.get("username")
                    or data.get("user")
                    or ""
                ).strip(),
                "password": str(
                    data.get("grafana_password")
                    or data.get("password")
                    or data.get("pass")
                    or ""
                ).strip(),
            }
        except Exception:
            continue
    return {"user": "", "password": ""}


def resolve_credentials(endpoint_cfg: dict[str, Any]) -> tuple[str, str]:
    user_env = endpoint_cfg.get("username_env") or "GRAFANA_USER"
    pass_env = endpoint_cfg.get("password_env") or "GRAFANA_PASSWORD"
    username = os.environ.get(user_env, "").strip()
    password = os.environ.get(pass_env, "").strip()
    if username and password:
        return username, password
    file_creds = load_secrets_file()
    username = username or file_creds.get("user", "")
    password = password or file_creds.get("password", "")
    if username and password:
        return username, password
    raise GrafanaClientError(
        "Missing Grafana credentials. Set env or config/secrets.json",
        kind="config",
    )


def _is_connection_reset(exc: BaseException) -> bool:
    """WinError 10054 / ConnectionResetError / forcibly closed."""
    if isinstance(exc, ConnectionResetError):
        return True
    if isinstance(exc, ConnectionAbortedError):
        return True
    msg = str(exc).lower()
    markers = (
        "10054",
        "forcibly closed",
        "connection reset",
        "connection aborted",
        "broken pipe",
        "10053",
        "10058",
    )
    return any(m in msg for m in markers)


class GrafanaClient:
    def __init__(
        self,
        base_url: str,
        username: str,
        password: str,
        timeout_seconds: float = 30.0,
        verify_tls: bool = True,
        endpoint_name: str = "default",
        max_response_bytes: int = 32 * 1024 * 1024,
    ):
        self.base_url = base_url.rstrip("/")
        self.timeout = float(timeout_seconds)
        self.verify_tls = bool(verify_tls)
        self.endpoint_name = endpoint_name
        if isinstance(max_response_bytes, bool) or int(max_response_bytes) < 1024:
            raise ValueError("max_response_bytes must be an integer >= 1024")
        self.max_response_bytes = int(max_response_bytes)
        self._username = username
        self._password = password
        self._set_auth(username, password)

    def _set_auth(self, username: str, password: str) -> None:
        token = base64.b64encode(f"{username}:{password}".encode("utf-8")).decode("ascii")
        self._auth_header = f"Basic {token}"

    @classmethod
    def from_endpoint(cls, endpoint_cfg: dict[str, Any]) -> "GrafanaClient":
        username, password = resolve_credentials(endpoint_cfg)
        base_url = (endpoint_cfg.get("base_url") or "").strip()
        if not base_url:
            raise GrafanaClientError("base_url is empty for endpoint", kind="config")
        return cls(
            base_url=base_url,
            username=username,
            password=password,
            timeout_seconds=float(endpoint_cfg.get("timeout_seconds") or 30),
            verify_tls=bool(endpoint_cfg.get("verify_tls", True)),
            endpoint_name=str(endpoint_cfg.get("_endpoint_name") or "default"),
            max_response_bytes=int(endpoint_cfg.get("max_response_bytes") or 32 * 1024 * 1024),
        )

    def rebuild(self) -> "GrafanaClient":
        return GrafanaClient(
            base_url=self.base_url,
            username=self._username,
            password=self._password,
            timeout_seconds=self.timeout,
            verify_tls=self.verify_tls,
            endpoint_name=self.endpoint_name,
            max_response_bytes=self.max_response_bytes,
        )

    def _request_json(
        self,
        method: str,
        path: str,
        body: Optional[dict[str, Any]] = None,
    ) -> Any:
        url = path if path.startswith("http") else f"{self.base_url}{path}"
        data = None
        headers = {
            "Authorization": self._auth_header,
            "Accept": "application/json",
            "Connection": "close",  # avoid stale keep-alive after server reset
        }
        if body is not None:
            data = json.dumps(body).encode("utf-8")
            headers["Content-Type"] = "application/json"

        req = urllib.request.Request(url, data=data, headers=headers, method=method)
        ctx = None
        if url.startswith("https") and not self.verify_tls:
            import ssl
            ctx = ssl._create_unverified_context()

        try:
            with urllib.request.urlopen(req, timeout=self.timeout, context=ctx) as resp:
                content_length = resp.headers.get("Content-Length")
                if content_length:
                    try:
                        if int(content_length) > self.max_response_bytes:
                            raise GrafanaClientError(
                                f"Grafana response exceeded the {self.max_response_bytes}-byte safety limit on {method} {path}",
                                kind="payload_too_large",
                            )
                    except ValueError:
                        # An invalid Content-Length is ignored; the streamed read remains bounded.
                        pass
                raw_bytes = resp.read(self.max_response_bytes + 1)
                if len(raw_bytes) > self.max_response_bytes:
                    raise GrafanaClientError(
                        f"Grafana response exceeded the {self.max_response_bytes}-byte safety limit on {method} {path}",
                        kind="payload_too_large",
                    )
                if not raw_bytes:
                    return None
                raw = raw_bytes.decode("utf-8", errors="replace")
                return json.loads(raw)
        except socket.timeout as e:
            raise GrafanaClientError(
                f"Timeout after {self.timeout}s on {method} {path}",
                kind="timeout",
            ) from e
        except TimeoutError as e:
            raise GrafanaClientError(f"Timeout on {method} {path}", kind="timeout") from e
        except urllib.error.HTTPError as e:
            try:
                # Bound error-body reads just like successful responses. An
                # oversized Grafana error page must not bypass the response
                # memory limit or allocate an unbounded buffer in a worker.
                detail_bytes = e.read(501)
                detail = detail_bytes[:500].decode("utf-8", errors="replace")
                if len(detail_bytes) > 500:
                    detail += "…"
            except Exception:
                detail = ""
            kind = "unauthorized" if e.code in (401, 403) else "http"
            raise GrafanaClientError(
                f"HTTP {e.code} on {method} {path}: {detail}",
                kind=kind,
                status=e.code,
            ) from e
        except urllib.error.URLError as e:
            reason = getattr(e, "reason", e)
            # nested OSError / WinError 10054 often sits in reason
            if _is_connection_reset(e) or _is_connection_reset(reason):
                raise GrafanaClientError(
                    f"Connection reset by Grafana on {method} {path} "
                    f"(WinError/reset) — will retry",
                    kind="network",
                ) from e
            reason_s = str(reason)
            kind = "timeout" if "timed out" in reason_s.lower() else "network"
            raise GrafanaClientError(
                f"Network error on {method} {path}: {reason_s}",
                kind=kind,
            ) from e
        except (ConnectionResetError, ConnectionAbortedError, BrokenPipeError) as e:
            raise GrafanaClientError(
                f"Connection closed by remote on {method} {path}: {e}",
                kind="network",
            ) from e
        except http.client.HTTPException as e:
            # IncompleteRead, RemoteDisconnected variants and malformed HTTP
            # response framing can escape urllib's URLError wrapper. Treat
            # these as transient transport failures so the series enters the
            # deferred retry queue instead of being misclassified as a worker
            # boundary exception.
            raise GrafanaClientError(
                f"Invalid or incomplete HTTP response from Grafana on {method} {path}: {e}",
                kind="network",
            ) from e
        except OSError as e:
            # Windows: WinError 10054 etc.
            if _is_connection_reset(e):
                raise GrafanaClientError(
                    f"Connection reset (OS) on {method} {path}: {e}",
                    kind="network",
                ) from e
            raise GrafanaClientError(
                f"OS network error on {method} {path}: {e}",
                kind="network",
            ) from e
        except json.JSONDecodeError as e:
            raise GrafanaClientError(f"Invalid JSON from {path}: {e}", kind="json") from e

    def ping(self) -> dict[str, Any]:
        result = self._request_json("GET", "/api/org")
        if not isinstance(result, dict):
            raise GrafanaClientError("ping returned non-object", kind="json")
        return result

    def query(self, body: dict[str, Any]) -> dict[str, Any]:
        result = self._request_json("POST", "/api/ds/query", body=body)
        if not isinstance(result, dict):
            raise GrafanaClientError("ds/query returned non-object JSON", kind="json")
        return result

    @staticmethod
    def load_query_body(series: dict[str, Any]) -> dict[str, Any]:
        if isinstance(series.get("query"), dict):
            return series["query"]
        qf = series.get("query_file")
        if not qf:
            raise GrafanaClientError(
                f"{series.get('series_id')}: need query_file or inline query",
                kind="config",
            )
        try:
            path = resolve_query_file_path(str(qf))
        except (TypeError, ValueError, OSError) as exc:
            raise GrafanaClientError(
                f"{series.get('series_id')}: invalid query_file {qf!r}: {exc}",
                kind="config",
            ) from exc
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, dict):
            raise GrafanaClientError(f"Query file must be object: {path}", kind="config")
        # Internal History Collector metadata is not part of the Grafana ds/query payload.
        data.pop("history", None)
        return data
