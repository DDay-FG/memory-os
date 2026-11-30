"""Loopback-only review server shared by the owner-run review pages.

Security (preserve this paragraph verbatim in anything you write): never print
or transmit credentials, memory bodies, archive passwords, or private session
text in any channel, file, or team message; report stable reason tokens and
counts only.

The class here carries the transport rules that every owner-run review page
needs and nothing about what a page reviews:

- it binds 127.0.0.1 and closes itself if the bound address is not loopback;
- it mints one random token per run, embeds it in the page, and requires it as
  a header on every ``/api/`` request;
- it requires a loopback ``Host`` on every request, and a loopback ``Origin``
  plus a same-origin ``Sec-Fetch-Site`` on every POST;
- it bounds and types JSON request bodies;
- it marks every response ``no-store`` and sends a deny-by-default content
  security policy;
- its request handler logs nothing: no request line, no body, no error detail;
- it counts request failures so a run can report how many it saw.

A subclass supplies the page and the routes through ``staticResponse``,
``handleGet``, and ``handlePost``. The private text a page serves stays in the
subclass and never reaches this module's logs, headers, or error bodies.
"""

from __future__ import annotations

import ipaddress
import json
import secrets
import socketserver
import threading
from collections.abc import Mapping
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Final
from urllib.parse import parse_qs, urlsplit

BIND_HOST: Final = "127.0.0.1"
MAX_REQUEST_BODY_BYTES: Final = 64 * 1024
LOOPBACK_HOSTNAMES: Final = frozenset({"127.0.0.1", "localhost"})
CACHE_CONTROL: Final = "no-store, no-cache, must-revalidate, max-age=0"
CONTENT_SECURITY_POLICY: Final = (
    "default-src 'none'; script-src 'self'; style-src 'self'; connect-src 'self'; "
    "img-src 'none'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'"
)
JSON_CONTENT_TYPE: Final = "application/json; charset=utf-8"


class LoopbackBindError(RuntimeError):
    """The server bound an address that is not loopback and closed itself."""


class Response:
    __slots__ = ("body", "contentType", "status")

    def __init__(self, status: int, contentType: str, body: bytes) -> None:
        self.status = status
        self.contentType = contentType
        self.body = body


def jsonResponse(status: int, payload: Mapping[str, object]) -> Response:
    body = json.dumps(
        payload, ensure_ascii=False, separators=(",", ":"), sort_keys=True
    ).encode("utf-8")
    return Response(status, JSON_CONTENT_TYPE, body)


def errorResponse(status: int, code: str) -> Response:
    return jsonResponse(status, {"error": code, "status": "error"})


class LoopbackRequestHandler(BaseHTTPRequestHandler):
    """Silent handler: it hands every method to the server and logs nothing."""

    server: LoopbackReviewServer
    server_version = "loopbackReview"
    sys_version = ""

    def log_message(self, format: str, *args: object) -> None:
        return

    def log_error(self, format: str, *args: object) -> None:
        return

    def log_request(self, code: object = "-", size: object = "-") -> None:
        return

    def do_GET(self) -> None:
        self._handle("GET")

    def do_POST(self) -> None:
        self._handle("POST")

    def do_HEAD(self) -> None:
        self._handle("HEAD")

    def do_PUT(self) -> None:
        self._handle("PUT")

    def do_DELETE(self) -> None:
        self._handle("DELETE")

    def do_OPTIONS(self) -> None:
        self._handle("OPTIONS")

    def do_PATCH(self) -> None:
        self._handle("PATCH")

    def _handle(self, method: str) -> None:
        try:
            response = self.server.dispatch(self, method)
        except Exception:  # noqa: BLE001 - never leak details to the client or logs
            self.server.handle_error(None, self.client_address)
            response = errorResponse(500, "internal_error")
        self._write(response, includeBody=method != "HEAD")

    def _write(self, response: Response, *, includeBody: bool = True) -> None:
        try:
            self.send_response_only(response.status)
            self.send_header("Content-Type", response.contentType)
            self.send_header("Content-Length", str(len(response.body)))
            self.send_header("Cache-Control", CACHE_CONTROL)
            self.send_header("Pragma", "no-cache")
            self.send_header("Expires", "0")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header("X-Frame-Options", "DENY")
            self.send_header("Content-Security-Policy", CONTENT_SECURITY_POLICY)
            self.send_header("Connection", "close")
            self.end_headers()
            if includeBody:
                self.wfile.write(response.body)
            self.wfile.flush()
        except OSError:
            self.close_connection = True

    def send_error(
        self, code: int, message: str | None = None, explain: str | None = None
    ) -> None:
        self._write(errorResponse(code, "request_rejected"))
        self.close_connection = True


class LoopbackReviewServer(ThreadingHTTPServer):
    """Loopback-only HTTP server for one owner-run review session."""

    daemon_threads = True
    allow_reuse_address = False
    tokenHeader: str = "X-Loopback-Token"

    def __init__(
        self,
        *,
        port: int,
        bindHost: str = BIND_HOST,
        handlerClass: type[BaseHTTPRequestHandler] = LoopbackRequestHandler,
    ) -> None:
        if (
            not isinstance(port, int)
            or isinstance(port, bool)
            or not 0 <= port <= 65535
        ):
            raise ValueError("port is outside the allowed range")
        self._bindHost = str(bindHost)
        self._token = secrets.token_urlsafe(32)
        self._thread: threading.Thread | None = None
        self._errorCount = 0
        self._lock = threading.Lock()
        super().__init__((self._bindHost, port), handlerClass)
        try:
            loopback = ipaddress.ip_address(str(self.server_address[0])).is_loopback
        except ValueError:
            loopback = False
        if not loopback:
            self.server_close()
            raise LoopbackBindError("review server must bind a loopback address")

    def server_bind(self) -> None:
        # Skip HTTPServer.server_bind's reverse DNS lookup of the bound host.
        socketserver.TCPServer.server_bind(self)
        host, port = self.socket.getsockname()[:2]
        self.server_name = str(host)
        self.server_port = int(port)

    def handle_error(self, request: object, client_address: object) -> None:
        with self._lock:
            self._errorCount += 1

    @property
    def token(self) -> str:
        return self._token

    @property
    def port(self) -> int:
        return int(self.server_address[1])

    @property
    def url(self) -> str:
        return f"http://{self._bindHost}:{self.port}/"

    @property
    def errorCount(self) -> int:
        with self._lock:
            return self._errorCount

    def start(self) -> None:
        if self._thread is not None:
            return
        self._thread = threading.Thread(
            target=self.serve_forever, kwargs={"poll_interval": 0.2}, daemon=True
        )
        self._thread.start()

    def stop(self) -> None:
        if self._thread is not None:
            self.shutdown()
            self._thread.join(timeout=10)
            self._thread = None
        self.server_close()

    # ------------------------------------------------------------------
    # Subclass surface
    # ------------------------------------------------------------------

    def staticResponse(self, path: str) -> Response | None:
        """Return the page or an asset for a GET outside ``/api/``."""
        return None

    def handleGet(self, path: str, query: Mapping[str, list[str]]) -> Response:
        """Answer a token-checked GET under ``/api/``."""
        return errorResponse(404, "not_found")

    def handlePost(self, path: str, handler: BaseHTTPRequestHandler) -> Response:
        """Answer a token- and origin-checked POST under ``/api/``.

        The subclass routes first and calls ``readJsonBody`` only for a path it
        serves, so an unknown path never consumes a body.
        """
        return errorResponse(404, "not_found")

    # ------------------------------------------------------------------
    # Transport gates
    # ------------------------------------------------------------------

    def _hostAllowed(self, hostHeader: str | None) -> bool:
        if not hostHeader:
            return False
        try:
            parsed = urlsplit(f"//{hostHeader}")
            hostname = parsed.hostname
            port = parsed.port
        except ValueError:
            return False
        if hostname not in LOOPBACK_HOSTNAMES:
            return False
        return port == self.port or (port is None and self.port == 80)

    def _originAllowed(self, origin: str | None) -> bool:
        if not origin:
            return False
        try:
            parsed = urlsplit(origin)
            port = parsed.port
        except ValueError:
            return False
        if parsed.scheme != "http" or parsed.hostname not in LOOPBACK_HOSTNAMES:
            return False
        if parsed.path not in ("", "/") or parsed.query or parsed.fragment:
            return False
        return port == self.port or (port is None and self.port == 80)

    def _tokenAllowed(self, header: str | None) -> str | None:
        if header is None:
            return "token_required"
        if not secrets.compare_digest(
            header.encode("utf-8"), self._token.encode("utf-8")
        ):
            return "token_rejected"
        return None

    def dispatch(self, handler: BaseHTTPRequestHandler, method: str) -> Response:
        clientHost = handler.client_address[0]
        try:
            if not ipaddress.ip_address(str(clientHost)).is_loopback:
                return errorResponse(403, "client_rejected")
        except ValueError:
            return errorResponse(403, "client_rejected")
        if not self._hostAllowed(handler.headers.get("Host")):
            return errorResponse(403, "host_rejected")
        parts = urlsplit(handler.path)
        path = parts.path
        if method == "GET":
            static = self.staticResponse(path)
            if static is not None:
                return static
            if not path.startswith("/api/"):
                return errorResponse(404, "not_found")
            tokenError = self._tokenAllowed(handler.headers.get(self.tokenHeader))
            if tokenError is not None:
                return errorResponse(403, tokenError)
            return self.handleGet(path, parse_qs(parts.query))
        if method != "POST":
            return errorResponse(405, "method_not_allowed")
        if not path.startswith("/api/"):
            return errorResponse(404, "not_found")
        tokenError = self._tokenAllowed(handler.headers.get(self.tokenHeader))
        if tokenError is not None:
            return errorResponse(403, tokenError)
        if not self._originAllowed(handler.headers.get("Origin")):
            return errorResponse(403, "origin_rejected")
        fetchSite = handler.headers.get("Sec-Fetch-Site")
        if fetchSite is not None and fetchSite.strip().lower() != "same-origin":
            return errorResponse(403, "origin_rejected")
        return self.handlePost(path, handler)

    @staticmethod
    def readJsonBody(handler: BaseHTTPRequestHandler) -> dict[str, object] | Response:
        contentType = handler.headers.get("Content-Type", "")
        if contentType.split(";", 1)[0].strip().lower() != "application/json":
            return errorResponse(415, "json_required")
        if handler.headers.get("Transfer-Encoding"):
            return errorResponse(411, "length_required")
        lengthHeader = handler.headers.get("Content-Length")
        if lengthHeader is None:
            return errorResponse(411, "length_required")
        try:
            length = int(lengthHeader)
        except ValueError:
            return errorResponse(400, "invalid_length")
        if length < 0 or length > MAX_REQUEST_BODY_BYTES:
            return errorResponse(413, "body_too_large")
        raw = handler.rfile.read(length) if length else b""
        if len(raw) != length:
            return errorResponse(400, "invalid_body")
        try:
            body = json.loads(raw.decode("utf-8")) if raw else {}
        except (UnicodeDecodeError, ValueError):
            return errorResponse(400, "invalid_json")
        if not isinstance(body, dict):
            return errorResponse(400, "invalid_json")
        return body


__all__ = [
    "BIND_HOST",
    "CACHE_CONTROL",
    "CONTENT_SECURITY_POLICY",
    "JSON_CONTENT_TYPE",
    "LOOPBACK_HOSTNAMES",
    "MAX_REQUEST_BODY_BYTES",
    "LoopbackBindError",
    "LoopbackRequestHandler",
    "LoopbackReviewServer",
    "Response",
    "errorResponse",
    "jsonResponse",
]
