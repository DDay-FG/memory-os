#!/usr/bin/env python3
"""FastMCP commands backed by the local memory coordinator.

Destructive verbs (forgetMemory, correctMemory) require a short-lived owner
confirmation token per the owner's Q7 decision; remember and recall stay
direct. See scripts/confirmationTokens.py for the trust model.

Doctrine approval is deliberately NOT an MCP verb. The owner's Q3 decision
(docs/phase3/p3PromotionPolicyAndLabelDecision.md) is that nothing writes the
plaintext Hindsight `doctrine` bank except an owner action, so `approve` and
`reject` exist only as owner-run commands in scripts/memoryGateway.py, each
gated by a single-use confirmation token. Agents, Discord, Telegram, and any
other MCP client can only read the content-free queue through
`pendingDoctrine`; they can never approve or reject a candidate. Do not add
an approval or rejection tool here.
"""

from __future__ import annotations

import threading
from collections.abc import Mapping

from mcp.server.fastmcp import FastMCP

# The private validator imports deliberately reuse the gateway's own pure
# request checks so the MCP boundary and the gateway cannot drift apart;
# the strict-invalid-string tests pin both sides together.
from memoryOs.memoryGateway import (
    _HINDSIGHT_BANKS,
    CompletedTurn,
    MemoryGateway,
    _validateCompletedAt,
    _validateMetadataIdentifier,
    buildDefaultGateway,
    correctionKeyFor,
    turnKeyFor,
)
from scripts.confirmationTokens import (
    ConfirmationTokenError,
    consumeConfirmationToken,
)

MAX_MCP_TEXT_BYTES = 128 * 1024
MAX_MCP_QUERY_CHARS = 4_000
MAX_PENDING_DOCTRINE_LIMIT = 1_000

mcp = FastMCP(
    "memory-gateway-local",
    instructions=(
        "Local memory commands. Recall results are leads. Verify claims against "
        "current source files before action."
    ),
)
_gateway: MemoryGateway | None = None
_gatewayLock = threading.Lock()


def _coordinator() -> MemoryGateway:
    global _gateway
    if _gateway is None:
        with _gatewayLock:
            if _gateway is None:
                _gateway = buildDefaultGateway()
    return _gateway


def _confirmationFailure(confirmationToken: object) -> dict[str, object] | None:
    """Bounded, content-free gate for the destructive verbs.

    The valid token is consumed here, immediately before the gateway call,
    so argument validation failures never burn the owner's confirmation.
    """
    if not isinstance(confirmationToken, str) or not confirmationToken:
        return {"status": "error", "error": "confirmation_required"}
    try:
        consumeConfirmationToken(confirmationToken)
    except ConfirmationTokenError:
        return {"status": "error", "error": "confirmation_rejected"}
    except Exception:  # noqa: BLE001 - gate errors must remain content-free
        return {"status": "error", "error": "confirmation_rejected"}
    return None


def _validateCorrectionRequest(
    correctionId: str,
    bank: str,
    memoryId: str,
    correctedText: str,
    sessionId: str | None,
    completedAt: str | None,
) -> None:
    """Run the gateway's pure correction validation before token consumption.

    Raises on every string class the gateway would later reject, so a
    strict-invalid request can never consume the owner's confirmation.
    """
    correctionKeyFor(bank, memoryId, correctionId)
    if not correctedText.strip():
        raise ValueError("correctedText must be non-empty text")
    if sessionId is not None:
        _validateMetadataIdentifier("sessionId", sessionId)
    if completedAt is not None:
        _validateCompletedAt(completedAt)


def _validateForgetRequest(turnId: str, agentPeer: str, bank: str | None) -> None:
    """Run the gateway's pure forget validation before token consumption.

    A non-null bank outside the Hindsight bank set can never name stored
    data, so it is refused here; matching a given bank against the
    persisted receipt stays with the gateway.
    """
    turnKeyFor(agentPeer, turnId)
    if bank is not None and bank not in _HINDSIGHT_BANKS:
        raise ValueError("bank is unsupported")


@mcp.tool()
def rememberCompletedTurn(turn: object = None) -> dict[str, object]:
    """Filter and store one completed direct user-agent turn."""
    try:
        if not isinstance(turn, Mapping):
            raise TypeError("turn must be an object")
        validated = CompletedTurn.fromMapping(turn)
        if any(
            len(text.encode("utf-8")) > MAX_MCP_TEXT_BYTES
            for text in (validated.userText, validated.assistantText)
        ):
            raise ValueError("turn text is too large")
        return _coordinator().rememberCompletedTurn(validated)
    except Exception:  # noqa: BLE001 - MCP errors must never echo submitted content
        return {"status": "error", "error": "request_rejected"}


@mcp.tool()
def recall(query: object = None) -> dict[str, object]:
    """Recall bounded, separate Hindsight and Honcho sections."""
    try:
        if not isinstance(query, str) or not query or len(query) > MAX_MCP_QUERY_CHARS:
            raise TypeError("query must be bounded text")
        return _coordinator().recall(query)
    except Exception:  # noqa: BLE001 - MCP errors must remain content-free
        return {"status": "error", "error": "request_rejected"}


@mcp.tool()
def correctMemory(
    correctionId: object = None,
    bank: object = None,
    memoryId: object = None,
    correctedText: object = None,
    sessionId: object = None,
    completedAt: object = None,
    confirmationToken: object = None,
) -> dict[str, object]:
    """Correct a Hindsight fact; requires a fresh owner confirmation token."""
    try:
        required = (correctionId, bank, memoryId, correctedText)
        if not all(isinstance(value, str) and value for value in required):
            raise TypeError("correction fields must be text")
        if not all(
            value is None or isinstance(value, str)
            for value in (sessionId, completedAt)
        ):
            raise TypeError("optional correction fields must be text")
        if len(correctedText.encode("utf-8")) > MAX_MCP_TEXT_BYTES:
            raise ValueError("corrected text is too large")
        _validateCorrectionRequest(
            correctionId, bank, memoryId, correctedText, sessionId, completedAt
        )
        failure = _confirmationFailure(confirmationToken)
        if failure is not None:
            return failure
        return _coordinator().correctMemory(
            correctionId=correctionId,
            bank=bank,
            memoryId=memoryId,
            correctedText=correctedText,
            sessionId=sessionId,
            completedAt=completedAt,
        )
    except Exception:  # noqa: BLE001 - MCP errors must never echo corrections
        return {"status": "error", "error": "request_rejected"}


@mcp.tool()
def forgetMemory(
    turnId: object = None,
    agentPeer: object = None,
    bank: object = None,
    confirmationToken: object = None,
) -> dict[str, object]:
    """Delete local and Hindsight data; requires a fresh owner confirmation token."""
    try:
        if not isinstance(turnId, str) or not isinstance(agentPeer, str):
            raise TypeError("forget identifiers must be text")
        if bank is not None and not isinstance(bank, str):
            raise TypeError("bank must be text")
        _validateForgetRequest(turnId, agentPeer, bank)
        failure = _confirmationFailure(confirmationToken)
        if failure is not None:
            return failure
        return _coordinator().forgetMemory(
            turnId=turnId, agentPeer=agentPeer, bank=bank
        )
    except Exception:  # noqa: BLE001 - MCP errors must remain content-free
        return {"status": "error", "error": "request_rejected"}


@mcp.tool()
def pendingDoctrine(limit: object = None) -> dict[str, object]:
    """List doctrine candidates awaiting the owner's decision (read-only).

    Returns receipt metadata only: turn key, document id, bank, class, and
    queue time. Approval and rejection are owner-run CLI commands and are
    intentionally unreachable from MCP.
    """
    try:
        if limit is None:
            limit = 100
        if (
            not isinstance(limit, int)
            or isinstance(limit, bool)
            or not 1 <= limit <= MAX_PENDING_DOCTRINE_LIMIT
        ):
            raise ValueError("limit must be a bounded positive integer")
        return {
            "status": "ok",
            "candidates": _coordinator().listDoctrineCandidates(limit),
        }
    except Exception:  # noqa: BLE001 - MCP errors must remain content-free
        return {"status": "error", "error": "request_rejected"}


if __name__ == "__main__":
    mcp.run(transport="stdio")
