from __future__ import annotations

import json
import socket
import unittest
from typing import Self
from unittest import mock

from scripts import honcho_mcp


class _Response:
    def __init__(
        self,
        payload: object | None = None,
        *,
        body: bytes | None = None,
        headers: dict[str, str] | None = None,
    ) -> None:
        self._body = body if body is not None else json.dumps(payload).encode("utf-8")
        self.headers = headers or {}

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *args: object) -> None:
        return None

    def raise_for_status(self) -> None:
        return None

    def iter_bytes(self):
        yield self._body


class _Client:
    def __init__(self, response: _Response) -> None:
        self.response = response
        self.calls: list[tuple[str, str, dict[str, object]]] = []

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *args: object) -> None:
        return None

    def stream(self, method: str, url: str, **kwargs: object) -> _Response:
        self.calls.append((method, url, kwargs))
        return self.response


class HonchoMcpTests(unittest.TestCase):
    def setUp(self) -> None:
        socketGuards = (
            mock.patch.object(
                socket.socket,
                "connect",
                side_effect=AssertionError("socket connections are forbidden in tests"),
            ),
            mock.patch.object(
                socket.socket,
                "connect_ex",
                side_effect=AssertionError("socket connections are forbidden in tests"),
            ),
            mock.patch.object(
                socket,
                "create_connection",
                side_effect=AssertionError("socket connections are forbidden in tests"),
            ),
        )
        for guard in socketGuards:
            guard.start()
            self.addCleanup(guard.stop)

    def test_context_returns_local_peer_representation(self) -> None:
        client = _Client(
            _Response({"representation": "Owner prefers verified, exact execution."})
        )
        with (
            mock.patch.object(
                honcho_mcp.httpx, "Client", return_value=client
            ) as client_factory,
            mock.patch.object(
                honcho_mcp.httpx,
                "get",
                side_effect=AssertionError("module-level HTTP call is forbidden"),
            ) as get,
        ):
            result = honcho_mcp.get_user_context("How should I work?")

        self.assertIn("verified, exact execution", result)
        client_factory.assert_called_once_with(
            trust_env=False,
            follow_redirects=False,
        )
        self.assertEqual(client.calls[0][0], "GET")
        self.assertEqual(
            client.calls[0][1],
            "http://127.0.0.1:8000/v3/workspaces/default/peers/owner/context",
        )
        self.assertEqual(
            client.calls[0][2]["params"]["search_query"], "How should I work?"
        )
        get.assert_not_called()

    def test_context_failure_is_visible_but_bounded(self) -> None:
        with (
            mock.patch.object(
                honcho_mcp.httpx, "Client", side_effect=RuntimeError("offline")
            ),
            mock.patch.object(
                honcho_mcp.httpx,
                "get",
                side_effect=AssertionError("module-level HTTP call is forbidden"),
            ) as get,
        ):
            result = honcho_mcp.get_user_context("question")

        self.assertEqual(result, "Honcho is unavailable; continue without it.")
        get.assert_not_called()

    def test_context_rejects_non_loopback_and_ambiguous_base_urls(self) -> None:
        invalid_urls = (
            "https://127.0.0.1:8000/v3",
            "http://example.test:8000/v3",
            "http://user@127.0.0.1:8000/v3",
            "http://127.0.0.1:8000/v3?target=elsewhere",
            "http://127.0.0.1:8000/v3#fragment",
        )
        for base_url in invalid_urls:
            with self.subTest(base_url=base_url):
                with (
                    mock.patch.object(honcho_mcp, "BASE_URL", base_url),
                    mock.patch.object(honcho_mcp.httpx, "Client") as client_factory,
                    mock.patch.object(
                        honcho_mcp.httpx,
                        "get",
                        side_effect=AssertionError(
                            "module-level HTTP call is forbidden"
                        ),
                    ) as get,
                ):
                    result = honcho_mcp.get_user_context("question")

                self.assertEqual(result, "Honcho is unavailable; continue without it.")
                client_factory.assert_not_called()
                get.assert_not_called()

    def test_context_rejects_oversized_stream_without_content_length(self) -> None:
        client = _Client(_Response(body=b"x" * (honcho_mcp.MAX_RESPONSE_BYTES + 1)))
        with (
            mock.patch.object(honcho_mcp.httpx, "Client", return_value=client),
            mock.patch.object(
                honcho_mcp.httpx,
                "get",
                side_effect=AssertionError("module-level HTTP call is forbidden"),
            ) as get,
        ):
            result = honcho_mcp.get_user_context("question")

        self.assertEqual(result, "Honcho is unavailable; continue without it.")
        get.assert_not_called()

    def test_context_rejects_declared_oversized_response(self) -> None:
        client = _Client(
            _Response(
                {"representation": "small"},
                headers={"content-length": str(honcho_mcp.MAX_RESPONSE_BYTES + 1)},
            )
        )
        with (
            mock.patch.object(honcho_mcp.httpx, "Client", return_value=client),
            mock.patch.object(
                honcho_mcp.httpx,
                "get",
                side_effect=AssertionError("module-level HTTP call is forbidden"),
            ) as get,
        ):
            result = honcho_mcp.get_user_context("question")

        self.assertEqual(result, "Honcho is unavailable; continue without it.")
        get.assert_not_called()

    def test_context_output_remains_compact(self) -> None:
        client = _Client(
            _Response({"representation": "x" * (honcho_mcp.MAX_CONTEXT_CHARS + 1)})
        )
        with (
            mock.patch.object(honcho_mcp.httpx, "Client", return_value=client),
            mock.patch.object(
                honcho_mcp.httpx,
                "get",
                side_effect=AssertionError("module-level HTTP call is forbidden"),
            ) as get,
        ):
            result = honcho_mcp.get_user_context("question")

        self.assertEqual(
            result,
            f"{'x' * honcho_mcp.MAX_CONTEXT_CHARS}\n[truncated]",
        )
        get.assert_not_called()


if __name__ == "__main__":
    unittest.main()
