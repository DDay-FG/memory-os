#!/usr/bin/env python3
"""Minimal local-only Honcho MCP surface for Codex active recall."""

from __future__ import annotations

import json
import os
from urllib.parse import quote, urlparse

import httpx
from mcp.server.fastmcp import FastMCP

BASE_URL = os.environ.get("HONCHO_BASE_URL", "http://127.0.0.1:8000/v3").rstrip("/")
WORKSPACE = os.environ.get("HONCHO_WORKSPACE", "default")
USER_PEER = os.environ.get("MEMORY_OS_USER_PEER", "owner")
MAX_CONTEXT_CHARS = 6_000
MAX_RESPONSE_BYTES = 1024 * 1024

mcp = FastMCP(
    "honcho-local",
    instructions=(
        "Local, private recall for the configured user Honcho model. Results are "
        "proposals, not authority; verify action-sensitive claims against live sources."
    ),
)


def _validatedBaseUrl(baseUrl: str) -> str:
    parsed = urlparse(baseUrl)
    if (
        parsed.scheme != "http"
        or parsed.hostname not in {"127.0.0.1", "localhost"}
        or parsed.username is not None
        or parsed.password is not None
        or parsed.query
        or parsed.fragment
    ):
        raise ValueError("HONCHO_BASE_URL must be loopback HTTP without credentials")
    try:
        _ = parsed.port
    except ValueError as error:
        raise ValueError("HONCHO_BASE_URL has an invalid port") from error
    return baseUrl.rstrip("/")


def _getContextPayload(query: str) -> object:
    baseUrl = _validatedBaseUrl(BASE_URL)
    workspace = quote(WORKSPACE, safe="")
    userPeer = quote(USER_PEER, safe="")
    with (
        httpx.Client(trust_env=False, follow_redirects=False) as client,
        client.stream(
            "GET",
            f"{baseUrl}/workspaces/{workspace}/peers/{userPeer}/context",
            params={
                "search_query": query[:4_000],
                "search_top_k": 8,
                "max_conclusions": 12,
                "include_most_frequent": "true",
            },
            timeout=4.0,
        ) as response,
    ):
        response.raise_for_status()
        contentLength = response.headers.get("content-length")
        if contentLength is not None and int(contentLength) > MAX_RESPONSE_BYTES:
            raise ValueError("Honcho response exceeds the byte limit")
        body = bytearray()
        for chunk in response.iter_bytes():
            if len(body) + len(chunk) > MAX_RESPONSE_BYTES:
                raise ValueError("Honcho response exceeds the byte limit")
            body.extend(chunk)
    return json.loads(body)


@mcp.tool()
def get_user_context(query: str) -> str:
    """Recall prompt-relevant preferences and patterns about the user from local Honcho."""
    try:
        payload = _getContextPayload(query)
        representation = (
            payload.get("representation", "") if isinstance(payload, dict) else ""
        )
        if not isinstance(representation, str) or not representation.strip():
            return "Honcho has no relevant representation yet."
        context = representation.strip()
        if len(context) > MAX_CONTEXT_CHARS:
            context = f"{context[:MAX_CONTEXT_CHARS].rstrip()}\n[truncated]"
        return context
    except Exception:  # noqa: BLE001 - a memory outage must not block Codex
        return "Honcho is unavailable; continue without it."


if __name__ == "__main__":
    mcp.run(transport="stdio")
