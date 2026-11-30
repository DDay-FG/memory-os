"""Tests for the stdlib stdio-to-Streamable-HTTP MCP bridge (memoryOs/hindsightMcpBridge.py).

All server responses are served by a local loopback HTTP stub. No test opens a
connection to another host or reads real credentials.
"""

from __future__ import annotations

import ast
import contextlib
import io
import json
import sys
import tempfile
import threading
import unittest
from collections.abc import Callable, Iterator
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any, Self

from memoryOs import hindsightMcpBridge

_PLACEHOLDER_KEY = "placeholderBridgeApiKeyNotReal"
_PLACEHOLDER_BANK = "placeholderBank"

HandlerFn = Callable[[BaseHTTPRequestHandler, bytes, "_Stub"], None]


class _Stub:
    def __init__(self, respond: HandlerFn) -> None:
        self.requests: list[tuple[str, dict[str, str], bytes]] = []
        stub = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                body = self.rfile.read(length) if length > 0 else b""
                stub.requests.append((self.path, dict(self.headers.items()), body))
                respond(self, body, stub)

            def log_message(self, *args: object) -> None:
                pass

        self._server = HTTPServer(("127.0.0.1", 0), Handler)
        self.baseUrl = f"http://127.0.0.1:{self._server.server_address[1]}"

    def __enter__(self) -> Self:
        self._thread = threading.Thread(
            target=self._server.serve_forever, args=(0.01,), daemon=True
        )
        self._thread.start()
        return self

    def __exit__(self, *args: object) -> None:
        self._server.shutdown()
        self._thread.join(timeout=2)
        self._server.server_close()


def _writeHome(home: Path, baseUrl: str, *, key: str | None = _PLACEHOLDER_KEY) -> None:
    directory = home / ".config" / "memoryCapture"
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "config.toml").write_text(
        'sender = "hindsight"\n'
        "excludedPaths = []\n"
        "\n"
        "[hindsight]\n"
        f'baseUrl = "{baseUrl}"\n'
        f'bankId = "{_PLACEHOLDER_BANK}"\n'
        'apiKeyFile = "~/.config/memoryCapture/hindsightApiKey"\n',
        encoding="utf-8",
    )
    keyFile = directory / "hindsightApiKey"
    keyFile.unlink(missing_ok=True)
    if key is not None:
        keyFile.write_text(key + "\n", encoding="utf-8")


def _sseRespond(
    handler: BaseHTTPRequestHandler, body: bytes, stub: _Stub
) -> None:
    req = json.loads(body)
    method = req.get("method")
    if method == "initialize":
        reply = {
            "jsonrpc": "2.0",
            "id": req["id"],
            "result": {"protocolVersion": "2025-03-26", "serverInfo": {"name": "stub"}},
        }
        payload = f"event: message\ndata: {json.dumps(reply)}\n\n".encode()
        handler.send_response(200)
        handler.send_header("Content-Type", "text/event-stream")
        handler.send_header("Mcp-Session-Id", "sess-abc-123")
        handler.send_header("Content-Length", str(len(payload)))
        handler.end_headers()
        handler.wfile.write(payload)
        return
    if method == "notifications/initialized":
        handler.send_response(202)
        handler.send_header("Content-Length", "0")
        handler.end_headers()
        return
    if method == "tools/list":
        reply = {
            "jsonrpc": "2.0",
            "id": req["id"],
            "result": {"tools": [{"name": "recall"}]},
        }
        payload = f"event: message\r\ndata: {json.dumps(reply)}\r\n\r\n".encode()
        handler.send_response(200)
        handler.send_header("Content-Type", "text/event-stream")
        handler.send_header("Content-Length", str(len(payload)))
        handler.end_headers()
        handler.wfile.write(payload)
        return
    # JSON response path
    reply = {"jsonrpc": "2.0", "id": req.get("id"), "result": {"ok": True}}
    payload = json.dumps(reply).encode()
    handler.send_response(200)
    handler.send_header("Content-Type", "application/json")
    handler.send_header("Content-Length", str(len(payload)))
    handler.end_headers()
    handler.wfile.write(payload)


class HindsightMcpBridgeTests(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.home = Path(tmp.name)

    @contextlib.contextmanager
    def _stub(
        self, respond: HandlerFn, *, key: str | None = _PLACEHOLDER_KEY
    ) -> Iterator[_Stub]:
        with _Stub(respond) as server:
            _writeHome(self.home, server.baseUrl, key=key)
            yield server

    def _run(self, messages: list[str]) -> tuple[int, list[dict[str, Any]], str]:
        stdin = io.StringIO("\n".join(messages) + "\n")
        stdout, stderr = io.StringIO(), io.StringIO()
        code = hindsightMcpBridge.main(
            [], stdin=stdin, stdout=stdout, stderr=stderr, home=self.home
        )
        outLines = [
            json.loads(line)
            for line in stdout.getvalue().splitlines()
            if line.strip()
        ]
        return code, outLines, stderr.getvalue()

    def test_bridgesInitializeNotificationToolsListAndJsonCall(self) -> None:
        with self._stub(_sseRespond) as server:
            code, outputs, stderr = self._run(
                [
                    json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}}),
                    json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}),
                    json.dumps({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}}),
                    json.dumps({"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "recall"}}),
                ]
            )
        self.assertEqual(code, 0)
        self.assertEqual(stderr, "")
        self.assertEqual([o["id"] for o in outputs], [1, 2, 3])
        self.assertEqual(outputs[0]["result"]["serverInfo"]["name"], "stub")
        self.assertEqual(outputs[1]["result"]["tools"], [{"name": "recall"}])
        self.assertEqual(outputs[2]["result"], {"ok": True})

        # Verify path, Bearer header, and Mcp-Session-Id propagation
        self.assertEqual(len(server.requests), 4)
        for path, headers, _ in server.requests:
            self.assertEqual(path, f"/mcp/{_PLACEHOLDER_BANK}/")
            self.assertEqual(headers["Authorization"], f"Bearer {_PLACEHOLDER_KEY}")
        self.assertNotIn("Mcp-Session-Id", server.requests[0][1])
        self.assertEqual(server.requests[1][1]["Mcp-Session-Id"], "sess-abc-123")
        self.assertEqual(server.requests[2][1]["Mcp-Session-Id"], "sess-abc-123")

    def test_httpErrorReturnsJsonRpcErrorAndNeverLeaksKey(self) -> None:
        def fail500(handler: BaseHTTPRequestHandler, body: bytes, stub: _Stub) -> None:
            raw = f"error body {_PLACEHOLDER_KEY}".encode()
            handler.send_response(500)
            handler.send_header("Content-Length", str(len(raw)))
            handler.end_headers()
            handler.wfile.write(raw)

        with self._stub(fail500):
            code, outputs, stderr = self._run(
                [json.dumps({"jsonrpc": "2.0", "id": 9, "method": "tools/list"})]
            )
        self.assertEqual(code, 0)
        self.assertEqual(len(outputs), 1)
        self.assertEqual(outputs[0]["id"], 9)
        self.assertIn("error", outputs[0])
        self.assertNotIn(_PLACEHOLDER_KEY, json.dumps(outputs))
        self.assertNotIn(_PLACEHOLDER_KEY, stderr)

    def test_missingKeyFileReturnsJsonRpcErrorWithoutCallingServer(self) -> None:
        with self._stub(_sseRespond, key=None) as server:
            code, outputs, stderr = self._run(
                [json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize"})]
            )
        self.assertEqual(code, 0)
        self.assertEqual(server.requests, [])
        self.assertEqual(len(outputs), 1)
        self.assertIn("error", outputs[0])
        self.assertEqual(stderr, "")

    def test_invalidJsonEmitsParseErrorAndContinues(self) -> None:
        with self._stub(_sseRespond):
            code, outputs, _ = self._run(
                [
                    "not-json",
                    json.dumps({"jsonrpc": "2.0", "id": 5, "method": "tools/list"}),
                ]
            )
        self.assertEqual(code, 0)
        self.assertEqual(outputs[0]["error"]["code"], -32700)
        self.assertEqual(outputs[1]["id"], 5)

    def test_moduleImportsTheStandardLibraryOnly(self) -> None:
        source = Path(hindsightMcpBridge.__file__).read_text(encoding="utf-8")
        imported: set[str] = set()
        for node in ast.walk(ast.parse(source)):
            if isinstance(node, ast.Import):
                imported.update(alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom):
                self.assertEqual(node.level, 0, "relative import")
                imported.add((node.module or "").split(".")[0])
        self.assertEqual(imported - set(sys.stdlib_module_names), set())


if __name__ == "__main__":
    unittest.main()
