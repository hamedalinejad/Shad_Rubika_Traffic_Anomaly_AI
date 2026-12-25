"""HTTP API authentication and CSRF/Origin validation helpers."""
from __future__ import annotations
import hmac
import ipaddress
from urllib.parse import urlparse

def is_loopback_host(host: str) -> bool:
    value = str(host or "").strip().strip("[]").split("%", 1)[0].lower()
    if value == "localhost":
        return True
    try:
        return ipaddress.ip_address(value).is_loopback
    except ValueError:
        return False

def is_loopback_address(address: str) -> bool:
    try:
        return ipaddress.ip_address(str(address).split("%", 1)[0]).is_loopback
    except ValueError:
        return False

def origin_is_allowed(origin: str | None, request_host: str, allowed: set[str], *, allow_missing: bool) -> bool:
    if not origin:
        return bool(allow_missing)
    candidate = str(origin).strip().rstrip("/")
    if candidate in allowed:
        return True
    parsed = urlparse(candidate)
    if parsed.scheme not in ("http", "https") or not parsed.netloc or parsed.username or parsed.password:
        return False
    return parsed.netloc.casefold() == str(request_host or "").strip().casefold()

def validate_remote_security(host: str, api_token: str, allowed_origins: set[str]) -> None:
    """Fail closed for non-loopback binds without a strong token and exact HTTPS origins."""
    protected_access = not is_loopback_host(host) or bool(api_token)
    if not protected_access:
        return
    if len(str(api_token or "")) < 32:
        raise ValueError("Network/reverse-proxy dashboard access requires DASHBOARD_API_TOKEN with at least 32 characters.")
    if not allowed_origins:
        raise ValueError("Network/reverse-proxy dashboard access requires explicit DASHBOARD_ALLOWED_ORIGINS.")
    for origin in allowed_origins:
        parsed = urlparse(str(origin))
        if (
            parsed.scheme != "https"
            or not parsed.netloc
            or parsed.username
            or parsed.password
            or parsed.path not in ("", "/")
            or parsed.query
            or parsed.fragment
        ):
            raise ValueError(f"Invalid trusted dashboard origin {origin!r}; use an exact HTTPS origin without a path.")


def authorize_api_request(handler, path: str, *, write: bool, host: str, api_token: str, allowed_origins: set[str]) -> bool:
    """Authorize Core/History API routes and protect browser write requests."""
    if not path.startswith("/api/"):
        return True
    auth_required = bool(api_token) or not is_loopback_host(host)
    # A remote/reverse-proxy deployment (or an explicitly token-protected
    # local deployment) must authenticate every API route, including telemetry
    # reads such as /api/series and /api/points. Origin checks below are CSRF
    # protection for writes, not a substitute for bearer authentication.
    token_required = True
    if token_required and auth_required:
        header = str(handler.headers.get("Authorization") or "")
        supplied = header[7:].strip() if header.lower().startswith("bearer ") else ""
        if not api_token or not hmac.compare_digest(supplied, api_token):
            handler.send_json(401, {"ok": False, "error": "Dashboard API token required or invalid."})
            return False
    if write:
        content_type = str(handler.headers.get("Content-Type") or "").split(";", 1)[0].strip().lower()
        if content_type != "application/json":
            handler.send_json(415, {"ok": False, "error": "POST API requests must use application/json."})
            return False
        origin = handler.headers.get("Origin")
        client_ip = handler.client_address[0] if handler.client_address else ""
        allow_missing = is_loopback_host(host) and is_loopback_address(client_ip)
        strict_origin = not is_loopback_host(host) or bool(api_token)
        if strict_origin:
            # A remote/reverse-proxy deployment must use an exact configured
            # HTTPS Origin. Matching Host alone is not sufficient: it can
            # accidentally trust an HTTP sibling origin behind a TLS proxy.
            origin_ok = bool(origin and str(origin).strip().rstrip("/") in allowed_origins)
        else:
            origin_ok = origin_is_allowed(
                origin, handler.headers.get("Host", ""), allowed_origins,
                allow_missing=allow_missing,
            )
        if not origin_ok:
            handler.send_json(403, {"ok": False, "error": "Request origin rejected by CSRF protection."})
            return False
    return True
