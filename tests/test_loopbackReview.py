from __future__ import annotations

import http.client
import io
import json
import unittest
from contextlib import redirect_stderr, redirect_stdout

from memoryOs.loopbackReview import (
    MAX_REQUEST_BODY_BYTES,
    LoopbackBindError,
    LoopbackReviewServer,
    Response,
    errorResponse,
    jsonResponse,
)


class _ProbeServer(LoopbackReviewServer):
    """Smallest subclass that exercises every base-class gate."""

    tokenHeader = "X-Probe-Token"

    def __init__(self, *, port: int = 0, bindHost: str = "127.0.0.1") -> None:
        self.failNext = False
        super().__init__(port=port, bindHost=bindHost)

    def staticResponse(self, path: str) -> Response | None:
        if path == "/":
            body = f'<meta name="probe-token" content="{self.token}">'
            return Response(200, "text/html; charset=utf-8", body.encode("utf-8"))
        return None

    def handleGet(self, path: str, query: dict[str, list[str]]) -> Response:
        if path == "/api/state":
            if self.failNext:
                raise RuntimeError("probe failure")
            return jsonResponse(200, {"status": "ok", "keys": sorted(query)})
        return errorResponse(404, "not_found")

    def handlePost(self, path: str, handler: object) -> Response:
        if path != "/api/echo":
            return errorResponse(404, "not_found")
        body = self.readJsonBody(handler)
        if isinstance(body, Response):
            return body
        return jsonResponse(200, {"status": "ok", "fields": sorted(body)})


class _FakeHeaders(dict):
    def get(self, name: str, default: object = None) -> object:
        for key, value in self.items():
            if key.lower() == name.lower():
                return value
        return default


class _FakeHandler:
    def __init__(self, clientHost: str, path: str, headers: dict[str, str]) -> None:
        self.client_address = (clientHost, 51234)
        self.path = path
        self.headers = _FakeHeaders(headers)


class _Client:
    def __init__(self, server: LoopbackReviewServer) -> None:
        self.token = server.token
        self.port = server.port

    def request(
        self,
        method: str,
        path: str,
        body: object | None = None,
        *,
        token: str | None = "valid",
        origin: str | None = "valid",
        host: str | None = None,
        rawBody: bytes | None = None,
        contentType: str | None = "application/json",
        extraHeaders: dict[str, str] | None = None,
    ) -> tuple[int, dict[str, str], object]:
        connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        headers: dict[str, str] = {}
        if token == "valid":
            headers["X-Probe-Token"] = self.token
        elif token is not None:
            headers["X-Probe-Token"] = token
        if method == "POST":
            if origin == "valid":
                headers["Origin"] = f"http://127.0.0.1:{self.port}"
            elif origin is not None:
                headers["Origin"] = origin
        if host is not None:
            headers["Host"] = host
        if extraHeaders:
            headers.update(extraHeaders)
        payload = rawBody
        if body is not None:
            payload = json.dumps(body).encode("utf-8")
        if payload is not None and contentType is not None:
            headers["Content-Type"] = contentType
        connection.request(method, path, body=payload, headers=headers)
        response = connection.getresponse()
        raw = response.read()
        responseHeaders = {name.lower(): value for name, value in response.getheaders()}
        connection.close()
        decoded: object = raw
        kind = responseHeaders.get("content-type", "")
        if kind.startswith("application/json"):
            decoded = json.loads(raw.decode("utf-8"))
        elif kind.startswith("text/"):
            decoded = raw.decode("utf-8")
        return response.status, responseHeaders, decoded


class LoopbackBindTests(unittest.TestCase):
    def test_a_non_loopback_bind_is_refused(self) -> None:
        with self.assertRaises(LoopbackBindError):
            _ProbeServer(port=0, bindHost="0.0.0.0")

    def test_a_non_loopback_client_is_refused_before_any_route(self) -> None:
        server = _ProbeServer()
        try:
            handler = _FakeHandler(
                "203.0.113.9",
                "/api/state",
                {"Host": f"127.0.0.1:{server.port}", "X-Probe-Token": server.token},
            )
            response = server.dispatch(handler, "GET")
            self.assertEqual(response.status, 403)
            self.assertIn(b"client_rejected", response.body)
        finally:
            server.stop()

    def test_the_port_must_be_a_bounded_integer(self) -> None:
        for port in (-1, 70000, True, "8080"):
            with self.subTest(port=port), self.assertRaises(ValueError):
                _ProbeServer(port=port)  # type: ignore[arg-type]


class LoopbackGateTests(unittest.TestCase):
    def setUp(self) -> None:
        self.server = _ProbeServer()
        self.server.start()
        self.addCleanup(self.server.stop)
        self.client = _Client(self.server)

    def test_the_page_carries_the_token_and_no_store_headers(self) -> None:
        status, headers, page = self.client.request("GET", "/", token=None)
        self.assertEqual(status, 200)
        assert isinstance(page, str)
        self.assertIn(self.server.token, page)
        self.assertGreaterEqual(len(self.server.token), 32)
        self.assertIn("no-store", headers["cache-control"])
        self.assertIn("default-src 'none'", headers["content-security-policy"])
        self.assertEqual(headers["x-content-type-options"], "nosniff")
        self.assertEqual(headers["referrer-policy"], "no-referrer")
        self.assertEqual(headers["x-frame-options"], "DENY")

    def test_every_api_call_requires_the_run_token(self) -> None:
        status, _, payload = self.client.request("GET", "/api/state", token=None)
        self.assertEqual(status, 403)
        self.assertEqual(payload, {"error": "token_required", "status": "error"})
        status, _, payload = self.client.request("GET", "/api/state", token="x" * 43)
        self.assertEqual(status, 403)
        self.assertEqual(payload, {"error": "token_rejected", "status": "error"})
        status, _, payload = self.client.request("GET", "/api/state")
        self.assertEqual(status, 200)
        status, _, payload = self.client.request("POST", "/api/echo", {}, token=None)
        self.assertEqual(status, 403)

    def test_a_post_requires_a_loopback_origin_and_same_site_fetch(self) -> None:
        status, _, payload = self.client.request("POST", "/api/echo", {}, origin=None)
        self.assertEqual(status, 403)
        self.assertEqual(payload, {"error": "origin_rejected", "status": "error"})
        for origin in (
            "http://evil.example",
            "http://127.0.0.1:1",
            f"https://127.0.0.1:{self.server.port}",
            "null",
        ):
            with self.subTest(origin=origin):
                status, _, _ = self.client.request(
                    "POST", "/api/echo", {}, origin=origin
                )
                self.assertEqual(status, 403)
        status, _, _ = self.client.request(
            "POST", "/api/echo", {}, extraHeaders={"Sec-Fetch-Site": "cross-site"}
        )
        self.assertEqual(status, 403)
        status, _, payload = self.client.request(
            "POST",
            "/api/echo",
            {"b": 1, "a": 2},
            origin=f"http://localhost:{self.server.port}",
        )
        self.assertEqual(status, 200)
        assert isinstance(payload, dict)
        self.assertEqual(payload["fields"], ["a", "b"])

    def test_a_foreign_host_header_is_refused(self) -> None:
        status, _, payload = self.client.request(
            "GET", "/api/state", host="evil.example"
        )
        self.assertEqual(status, 403)
        self.assertEqual(payload, {"error": "host_rejected", "status": "error"})
        status, _, _ = self.client.request(
            "GET", "/api/state", host=f"localhost:{self.server.port}"
        )
        self.assertEqual(status, 200)

    def test_json_bodies_are_bounded_and_typed(self) -> None:
        status, _, payload = self.client.request(
            "POST", "/api/echo", rawBody=b"{}", contentType="text/plain"
        )
        self.assertEqual(status, 415)
        self.assertEqual(payload, {"error": "json_required", "status": "error"})
        status, _, payload = self.client.request("POST", "/api/echo", rawBody=b"{")
        self.assertEqual(status, 400)
        self.assertEqual(payload, {"error": "invalid_json", "status": "error"})
        status, _, payload = self.client.request("POST", "/api/echo", rawBody=b"[]")
        self.assertEqual(status, 400)
        oversized = b"0" * (MAX_REQUEST_BODY_BYTES + 1)
        status, _, payload = self.client.request("POST", "/api/echo", rawBody=oversized)
        self.assertEqual(status, 413)
        self.assertEqual(payload, {"error": "body_too_large", "status": "error"})

    def test_unknown_routes_and_methods_stay_bounded(self) -> None:
        status, _, _ = self.client.request("GET", "/api/missing")
        self.assertEqual(status, 404)
        status, _, _ = self.client.request("GET", "/missing")
        self.assertEqual(status, 404)
        status, _, _ = self.client.request("PUT", "/api/echo")
        self.assertEqual(status, 405)

    def test_a_handler_failure_is_counted_and_never_logged(self) -> None:
        stdout = io.StringIO()
        stderr = io.StringIO()
        self.server.failNext = True
        with redirect_stdout(stdout), redirect_stderr(stderr):
            status, _, payload = self.client.request("GET", "/api/state")
            self.assertEqual(status, 500)
            self.assertEqual(payload, {"error": "internal_error", "status": "error"})
            self.client.request("GET", "/api/missing")
        self.server.failNext = False
        self.assertEqual(self.server.errorCount, 1)
        self.assertEqual(stdout.getvalue(), "")
        self.assertEqual(stderr.getvalue(), "")


if __name__ == "__main__":
    unittest.main()
