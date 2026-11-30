"""Stdlib stdio-to-Streamable-HTTP MCP bridge for Hindsight.

Reads the Hindsight ``[hindsight]`` table from ``~/.config/memoryCapture/config.toml``
and loads the bearer token from ``apiKeyFile`` on each request, so client config files
(``~/.gemini/config/mcp_config.json``, ``~/.grok/config.toml``) never store an API key.

Uses ``http.client`` directly so proxy environment variables are ignored and redirects
are never followed: the bearer token goes only to the configured Hindsight host.
"""

from __future__ import annotations

import argparse
import http.client
import json
import sys
import tomllib
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, TextIO
from urllib.parse import quote, urlsplit

DEFAULT_TIMEOUT_SECONDS: Final = 120.0
_MAX_REPLY_BYTES: Final = 16 * 1024 * 1024


class BridgeConfigError(Exception):
    """Configuration or key file error; message never includes secret material."""


@dataclass(frozen=True, slots=True)
class BridgeSettings:
    baseUrl: str
    bankId: str
    apiKeyFile: Path


def loadBridgeSettings(
    home: Path, configPath: Path | None = None
) -> BridgeSettings:
    target = (
        configPath
        if configPath is not None
        else home / ".config" / "memoryCapture" / "config.toml"
    )
    try:
        with target.open("rb") as handle:
            table = tomllib.load(handle).get("hindsight")
    except (OSError, ValueError):
        raise BridgeConfigError("unreadable Hindsight config") from None
    if not isinstance(table, dict):
        raise BridgeConfigError("missing [hindsight] config table")
    baseUrl, bankId, apiKeyFile = (
        table.get(key) for key in ("baseUrl", "bankId", "apiKeyFile")
    )
    if not all(
        isinstance(value, str) and value for value in (baseUrl, bankId, apiKeyFile)
    ):
        raise BridgeConfigError("incomplete [hindsight] config table")
    parts = urlsplit(baseUrl)
    if parts.scheme not in {"http", "https"} or not parts.netloc:
        raise BridgeConfigError("invalid Hindsight baseUrl")
    resolvedKey = (
        home / apiKeyFile[2:] if apiKeyFile.startswith("~/") else Path(apiKeyFile)
    )
    return BridgeSettings(
        baseUrl=baseUrl.rstrip("/"),
        bankId=bankId,
        apiKeyFile=resolvedKey,
    )


def _readApiKey(path: Path) -> str:
    try:
        key = path.read_text(encoding="utf-8").strip()
    except (OSError, ValueError):
        raise BridgeConfigError("Hindsight API key file unreadable") from None
    if not key:
        raise BridgeConfigError("Hindsight API key file is empty")
    return key


def _parseSseEvents(raw: bytes) -> Iterator[str]:
    """Yield each non-empty ``data:`` JSON payload from an SSE response body."""
    text = raw.decode("utf-8", errors="replace").replace("\r\n", "\n")
    dataLines: list[str] = []
    for line in text.split("\n"):
        if line == "":
            if dataLines:
                payload = "\n".join(dataLines).strip()
                if payload:
                    yield payload
                dataLines = []
            continue
        if line.startswith("data:"):
            value = line[5:]
            if value.startswith(" "):
                value = value[1:]
            dataLines.append(value)
    if dataLines:
        payload = "\n".join(dataLines).strip()
        if payload:
            yield payload


def _extractJsonPayloads(contentType: str, body: bytes) -> list[str]:
    if not body or not body.strip():
        return []
    media = contentType.split(";", 1)[0].strip().lower()
    if media == "text/event-stream":
        results: list[str] = []
        for eventText in _parseSseEvents(body):
            parsed = json.loads(eventText)
            if isinstance(parsed, list):
                results.extend(json.dumps(item) for item in parsed)
            else:
                results.append(json.dumps(parsed))
        return results
    parsed = json.loads(body.decode("utf-8"))
    if isinstance(parsed, list):
        return [json.dumps(item) for item in parsed]
    return [json.dumps(parsed)]


def _errorReply(requestId: Any, code: int, message: str) -> str:
    return json.dumps(
        {"jsonrpc": "2.0", "id": requestId, "error": {"code": code, "message": message}}
    )


class _StreamableHttpSession:
    def __init__(
        self,
        settings: BridgeSettings,
        *,
        timeoutSeconds: float = DEFAULT_TIMEOUT_SECONDS,
    ) -> None:
        self._settings = settings
        self._timeoutSeconds = timeoutSeconds
        self._parts = urlsplit(
            f"{settings.baseUrl}/mcp/{quote(settings.bankId, safe='')}/"
        )
        self._sessionId: str | None = None

    def send(self, payloadBytes: bytes) -> list[str]:
        apiKey = _readApiKey(self._settings.apiKeyFile)
        headers = {
            "Authorization": f"Bearer {apiKey}",
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
        }
        if self._sessionId:
            headers["Mcp-Session-Id"] = self._sessionId
        connectionType = (
            http.client.HTTPSConnection
            if self._parts.scheme == "https"
            else http.client.HTTPConnection
        )
        connection = connectionType(self._parts.netloc, timeout=self._timeoutSeconds)
        try:
            connection.request("POST", self._parts.path, body=payloadBytes, headers=headers)
            response = connection.getresponse()
            sessionHeader = response.getheader("Mcp-Session-Id")
            if sessionHeader:
                self._sessionId = sessionHeader
            contentType = response.getheader("Content-Type") or "application/json"
            body = response.read(_MAX_REPLY_BYTES + 1)
            status = response.status
        finally:
            connection.close()
        if len(body) > _MAX_REPLY_BYTES:
            raise ValueError("Hindsight MCP response exceeded size limit")
        if status in (202, 204):
            return []
        if status < 200 or status >= 300:
            raise RuntimeError(f"HTTP {status}")
        return _extractJsonPayloads(contentType, body)


def main(
    argv: Sequence[str] | None = None,
    *,
    stdin: TextIO | None = None,
    stdout: TextIO | None = None,
    stderr: TextIO | None = None,
    home: Path | None = None,
    timeoutSeconds: float = DEFAULT_TIMEOUT_SECONDS,
) -> int:
    parser = argparse.ArgumentParser(
        prog="hindsightMcpBridge",
        description="Stdio-to-Streamable-HTTP MCP bridge for Hindsight.",
    )
    parser.add_argument("--config", type=Path, default=None)
    args = parser.parse_args([] if argv is None else list(argv))

    inStream = stdin if stdin is not None else sys.stdin
    outStream = stdout if stdout is not None else sys.stdout
    resolvedHome = home if home is not None else Path.home()

    session: _StreamableHttpSession | None = None
    initError: str | None = None
    try:
        settings = loadBridgeSettings(resolvedHome, args.config)
        session = _StreamableHttpSession(settings, timeoutSeconds=timeoutSeconds)
    except BridgeConfigError as error:
        initError = str(error)

    for rawLine in inStream:
        line = rawLine.strip()
        if not line:
            continue
        try:
            message = json.loads(line)
        except ValueError:
            outStream.write(_errorReply(None, -32700, "Invalid JSON") + "\n")
            outStream.flush()
            continue

        hasId = isinstance(message, dict) and "id" in message
        requestId = message.get("id") if hasId else None

        if session is None:
            if hasId:
                outStream.write(
                    _errorReply(
                        requestId,
                        -32000,
                        f"Hindsight MCP bridge configuration error: {initError}",
                    )
                    + "\n"
                )
                outStream.flush()
            continue

        try:
            replies = session.send(line.encode("utf-8"))
        except BridgeConfigError as error:
            if hasId:
                outStream.write(_errorReply(requestId, -32000, str(error)) + "\n")
                outStream.flush()
            continue
        except (OSError, http.client.HTTPException, RuntimeError, ValueError) as error:
            if hasId:
                detail = (
                    str(error)
                    if isinstance(error, RuntimeError)
                    else type(error).__name__
                )
                outStream.write(
                    _errorReply(
                        requestId, -32000, f"Hindsight MCP request failed ({detail})"
                    )
                    + "\n"
                )
                outStream.flush()
            continue

        for reply in replies:
            outStream.write(reply + "\n")
        if replies:
            outStream.flush()

    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
