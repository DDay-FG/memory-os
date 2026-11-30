#!/usr/bin/env python3
"""Content-safe command line entry point for the local memory gateway.

The owner-only doctrine approval commands (`pending-doctrine`, `approve`,
`reject`) live here and nowhere else: approval and rejection are gated by a
single-use Q7 confirmation token issued by `issue-confirmation`, and neither
verb is exposed over MCP. See docs/phase3/doctrineApprovalConsumer.md.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import re
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Final, Protocol, TextIO

_REPOSITORY_ROOT = str(Path(__file__).resolve().parents[1])
if _REPOSITORY_ROOT not in sys.path:
    sys.path.insert(0, _REPOSITORY_ROOT)

# The private validator import deliberately reuses the gateway's own pure
# turn-key check so this boundary and the gateway cannot drift apart.
from memoryOs.memoryGateway import (
    _validateTurnKey,
    buildDefaultGateway,
    doctrineCandidatesFrom,
)
from memoryOs.receiptStore import (
    DEFAULT_RECEIPT_PATH,
    DOCTRINE_REJECTION_REASONS,
    JOURNAL_RECONCILE_EVIDENCE,
    ReceiptConflictError,
    ReceiptNotFoundError,
    ReceiptStore,
    ReceiptStoreError,
)
from scripts.confirmationTokens import (
    DEFAULT_CONFIRMATION_TTL_SECONDS,
    ConfirmationTokenError,
    consumeConfirmationToken,
    issueConfirmationToken,
)

MAX_INPUT_CHARS = 300_000
_CONFIRMATION_TOKEN_PATTERN: Final = re.compile(r"[0-9a-f]{64}\Z")

# D15 operator resolutions. Each entry maps a verified backend state change to
# the exact evidence token the operator must assert after the documented
# owner-run server-side verification for that outcome. Anything outside this
# table is refused: every confirmation_required row belongs to the doctrine
# approval consumer (`approve` / `reject` below), and every owner_rejected row
# is terminal. Presence and retain-presence transitions
# (honcho attempted_unconfirmed to stored or unsupported_exactly, hindsight
# upsert_unconfirmed or unavailable to stored) are disabled: the gateway
# persists no vendor-verifiable correlation or idempotency value for those
# writes, so the operator cannot tie an observed server row to the exact
# attempt. Delete absence stays: a delete that lands later removes data and
# cannot add any, so absence verified after a delete is terminal.
_RESOLVE_EVIDENCE: Final = {
    ("hindsight", "delete_unconfirmed", "deleted"): "hindsight_document_absent",
}


class GatewayProtocol(Protocol):
    def rememberCompletedTurn(self, turn: dict[str, object]) -> dict[str, object]: ...
    def recall(self, query: object) -> dict[str, object]: ...
    def correctMemory(self, **kwargs: object) -> dict[str, object]: ...
    def forgetMemory(self, **kwargs: object) -> dict[str, object]: ...
    def listDoctrineCandidates(self, limit: int = 100) -> list[dict[str, object]]: ...
    def approveDoctrineCandidate(self, turnKey: str) -> dict[str, object]: ...
    def rejectDoctrineCandidate(
        self, turnKey: str, reasonCode: str
    ) -> dict[str, object]: ...


class _OperatorCommandError(RuntimeError):
    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="memoryGateway")
    subparsers = parser.add_subparsers(dest="command", required=True)
    for command in ("remember", "recall", "correct", "forget"):
        commandParser = subparsers.add_parser(command)
        commandParser.add_argument(
            "input",
            nargs="?",
            default="-",
            help="JSON file path, or - for stdin",
        )
    statusParser = subparsers.add_parser(
        "status", help="List receipts by state, content-free"
    )
    statusParser.add_argument("--state", default=None)
    statusParser.add_argument("--backend-state", dest="backendState", default=None)
    statusParser.add_argument("--limit", type=int, default=100)
    statusParser.add_argument(
        "--newest-first",
        dest="newestFirst",
        action="store_true",
        help="list the most recently updated receipts first",
    )
    statusParser.add_argument("--hash-preview", action="store_true")
    statusParser.add_argument("--store", default=None)
    resolveParser = subparsers.add_parser(
        "resolve",
        help="Apply an operator-verified transition to a stuck receipt",
        epilog=(
            "Verify server-side first (owner-run; see"
            " docs/phase3/p6DurabilityTooling.md), then assert the matching"
            " evidence token. --reconcile-only clears the turn's pending"
            " journal_append mutation row and requires --process-ended, the"
            " attestation that the process owning the attempt has exited;"
            " remote mutation rows clear only through an in-store confirmed"
            " backend result."
        ),
    )
    resolveParser.add_argument("turnKey")
    resolveParser.add_argument("--backend", choices=("honcho", "hindsight"))
    resolveParser.add_argument(
        "--to",
        dest="target",
        choices=("stored", "unsupported_exactly", "deleted"),
    )
    resolveParser.add_argument("--evidence", default=None)
    resolveParser.add_argument(
        "--reconcile-only", dest="reconcileOnly", action="store_true"
    )
    resolveParser.add_argument(
        "--process-ended", dest="processEnded", action="store_true"
    )
    resolveParser.add_argument("--store", default=None)
    issueParser = subparsers.add_parser(
        "issue-confirmation",
        help="Owner-run: issue a short-lived token for destructive MCP verbs",
    )
    issueParser.add_argument(
        "--ttl-seconds",
        dest="ttlSeconds",
        type=float,
        default=DEFAULT_CONFIRMATION_TTL_SECONDS,
    )
    issueParser.add_argument("--token-path", dest="tokenPath", default=None)
    pendingParser = subparsers.add_parser(
        "pending-doctrine",
        help="List doctrine candidates awaiting owner approval, content-free",
    )
    pendingParser.add_argument("--limit", type=int, default=100)
    pendingParser.add_argument("--store", default=None)
    for command, helpText in (
        (
            "approve",
            "Owner-run: write one queued doctrine candidate to Hindsight",
        ),
        (
            "reject",
            "Owner-run: decline one queued doctrine candidate; the journal keeps it",
        ),
    ):
        doctrineParser = subparsers.add_parser(
            command,
            help=helpText,
            epilog=(
                "Run `issue-confirmation` first and present that single-use"
                " token here; arguments are validated before the token is"
                " consumed. The turn key comes from `pending-doctrine`."
            ),
        )
        doctrineParser.add_argument("turnKey")
        if command == "reject":
            doctrineParser.add_argument(
                "--reason",
                default=None,
                help=f"one of: {', '.join(sorted(DOCTRINE_REJECTION_REASONS))}",
            )
        doctrineParser.add_argument(
            "--confirmation-token", dest="confirmationToken", default=None
        )
        doctrineParser.add_argument("--token-path", dest="tokenPath", default=None)
    return parser


def _issueConfirmationCommand(args: argparse.Namespace) -> dict[str, object]:
    try:
        token, expiresAt = issueConfirmationToken(
            path=Path(args.tokenPath) if args.tokenPath else None,
            ttlSeconds=args.ttlSeconds,
        )
    except (ConfirmationTokenError, ValueError) as error:
        raise _OperatorCommandError("invalid_request") from error
    return {
        "status": "issued",
        "confirmationToken": token,
        "expiresAt": expiresAt,
    }


def _openStore(storePath: str | None) -> ReceiptStore:
    try:
        return ReceiptStore(Path(storePath) if storePath else DEFAULT_RECEIPT_PATH)
    except (ReceiptStoreError, ValueError) as error:
        raise _OperatorCommandError("store_unavailable") from error


def _statusCommand(args: argparse.Namespace) -> dict[str, object]:
    store = _openStore(args.store)
    try:
        counts = store.statusCounts()
        summaries = store.listByStatus(
            args.state,
            backendStatus=args.backendState,
            limit=args.limit,
            newestFirst=args.newestFirst,
            includeContentHashPreview=args.hash_preview,
        )
    except ValueError as error:
        raise _OperatorCommandError("invalid_request") from error
    except ReceiptStoreError as error:
        raise _OperatorCommandError("store_unavailable") from error
    receipts = []
    for summary in summaries:
        row = dataclasses.asdict(summary)
        row["turnKey"] = row.pop("turnId")
        row["backends"] = [dict(backend) for backend in row["backends"]]
        receipts.append(row)
    return {"status": "ok", "counts": counts, "receipts": receipts}


def _resolveCommand(args: argparse.Namespace) -> dict[str, object]:
    backendMode = args.backend is not None or args.target is not None
    if args.reconcileOnly:
        if backendMode or args.evidence is not None or not args.processEnded:
            raise _OperatorCommandError("invalid_request")
    elif (
        args.backend is None
        or args.target is None
        or args.evidence is None
        or args.processEnded
    ):
        # Process-exit evidence settles nothing in backend mode; refusing the
        # flag keeps the operator from believing it cleared a mutation row.
        raise _OperatorCommandError("invalid_request")
    store = _openStore(args.store)
    stage = "correct" if args.turnKey.startswith("correction:") else "mutate"
    try:
        claimToken = store.claimStage(args.turnKey, stage)
    except ReceiptNotFoundError as error:
        raise _OperatorCommandError("not_found") from error
    except (ReceiptStoreError, ValueError) as error:
        raise _OperatorCommandError("invalid_request") from error
    if claimToken is None:
        raise _OperatorCommandError("in_progress")
    try:
        if args.reconcileOnly:
            return _reconcilePendingRow(store, args.turnKey, stage, claimToken)
        return _resolveBackendRow(store, args, stage, claimToken)
    except ReceiptNotFoundError as error:
        raise _OperatorCommandError("not_found") from error
    except ReceiptConflictError as error:
        raise _OperatorCommandError("conflict") from error
    except (ReceiptStoreError, ValueError) as error:
        raise _OperatorCommandError("invalid_request") from error
    finally:
        store.releaseStage(args.turnKey, stage, claimToken)


def _reconcilePendingRow(
    store: ReceiptStore, turnKey: str, stage: str, claimToken: str
) -> dict[str, object]:
    pending = store.pendingMutation(turnKey)
    if pending is None:
        raise _OperatorCommandError("not_found")
    if pending.operation != "journal_append":
        # Process exit settles only local journal writes. A remote server can
        # accept work and commit it after the client dies, so a remote row
        # clears only through an in-store confirmed backend result.
        raise _OperatorCommandError("resolve_unsupported")
    store.reconcileMutation(
        turnKey,
        pending.attemptId,
        stage=stage,
        claimToken=claimToken,
        evidence=JOURNAL_RECONCILE_EVIDENCE,
    )
    return {
        "status": "resolved",
        "turnKey": turnKey,
        "operation": pending.operation,
        "mutation": "reconciled",
    }


def _resolveBackendRow(
    store: ReceiptStore,
    args: argparse.Namespace,
    stage: str,
    claimToken: str,
) -> dict[str, object]:
    receipt = store.get(args.turnKey)
    if receipt is None:
        raise _OperatorCommandError("not_found")
    backendRow = next(
        (backend for backend in receipt.backends if backend.backend == args.backend),
        None,
    )
    if backendRow is None:
        raise _OperatorCommandError("not_found")
    expectedEvidence = _RESOLVE_EVIDENCE.get(
        (args.backend, backendRow.status, args.target)
    )
    if expectedEvidence is None:
        raise _OperatorCommandError("resolve_unsupported")
    if args.evidence != expectedEvidence:
        raise _OperatorCommandError("evidence_mismatch")
    if store.pendingMutation(args.turnKey) is not None:
        # The one supported transition asserts absence after a delete; a
        # pending mutation row means an attempt whose outcome is still open,
        # and its confirmed result must land before any operator assertion.
        raise _OperatorCommandError("conflict")
    store.recordBackend(
        args.turnKey,
        args.backend,
        backendRow.backendId,
        args.target,
        bank=backendRow.bank,
        stage=stage,
        claimToken=claimToken,
    )
    return {
        "status": "resolved",
        "turnKey": args.turnKey,
        "backend": args.backend,
        "from": backendRow.status,
        "to": args.target,
        "mutation": "none",
    }


def _pendingDoctrineCommand(args: argparse.Namespace) -> dict[str, object]:
    """Content-free queue listing straight from the receipt store.

    Needs neither the journal key nor a vendor client; the listing is receipt
    metadata only (turn key, document id, bank, class, queue time).
    """
    store = _openStore(args.store)
    try:
        counts = store.backendStatusCounts("hindsight")
        candidates = doctrineCandidatesFrom(store, args.limit)
    except ValueError as error:
        raise _OperatorCommandError("invalid_request") from error
    except ReceiptStoreError as error:
        raise _OperatorCommandError("store_unavailable") from error
    return {"status": "ok", "counts": counts, "candidates": candidates}


def _doctrineDecisionCommand(
    args: argparse.Namespace, gateway: GatewayProtocol | None
) -> dict[str, object]:
    """Owner approve or reject, gated by a single-use confirmation token.

    Order matters (the P6 lesson): every pure argument check runs first, the
    gateway is built next, and the token is consumed last, immediately before
    the gateway call, so a malformed request or an unavailable store never
    burns the owner's confirmation. After consumption the gateway's own
    content-free refusals (not_pending, deleted, policy_mismatch, ...) are
    reported as the printed status; the token is spent exactly as it is for
    an MCP forget of an already-deleted turn.
    """
    try:
        _validateTurnKey(args.turnKey)
    except ValueError as error:
        raise _OperatorCommandError("invalid_request") from error
    reason = getattr(args, "reason", None)
    if args.command == "reject" and reason not in DOCTRINE_REJECTION_REASONS:
        raise _OperatorCommandError("invalid_request")
    token = args.confirmationToken
    if not isinstance(token, str) or not token:
        raise _OperatorCommandError("confirmation_required")
    if not _CONFIRMATION_TOKEN_PATTERN.fullmatch(token):
        raise _OperatorCommandError("confirmation_rejected")
    try:
        coordinator = gateway or buildDefaultGateway()
    except Exception as error:
        raise _OperatorCommandError("request_rejected") from error
    try:
        consumeConfirmationToken(
            token, path=Path(args.tokenPath) if args.tokenPath else None
        )
    except Exception as error:
        raise _OperatorCommandError("confirmation_rejected") from error
    try:
        if args.command == "approve":
            return coordinator.approveDoctrineCandidate(args.turnKey)
        return coordinator.rejectDoctrineCandidate(args.turnKey, reason)
    except Exception as error:
        raise _OperatorCommandError("request_rejected") from error


def _readJson(path: str, stdin: TextIO) -> dict[str, object]:
    if path == "-":
        raw = stdin.read(MAX_INPUT_CHARS + 1)
    else:
        with Path(path).open(encoding="utf-8") as file:
            raw = file.read(MAX_INPUT_CHARS + 1)
    if len(raw) > MAX_INPUT_CHARS:
        raise ValueError("input is too large")
    payload = json.loads(raw)
    if not isinstance(payload, dict):
        raise TypeError("input must be a JSON object")
    return payload


def main(
    argv: Sequence[str] | None = None,
    *,
    gateway: GatewayProtocol | None = None,
    stdin: TextIO = sys.stdin,
    stdout: TextIO = sys.stdout,
    stderr: TextIO = sys.stderr,
) -> int:
    args = _parser().parse_args(argv)
    if args.command in {
        "status",
        "resolve",
        "issue-confirmation",
        "pending-doctrine",
        "approve",
        "reject",
    }:
        handlers = {
            "status": _statusCommand,
            "resolve": _resolveCommand,
            "issue-confirmation": _issueConfirmationCommand,
            "pending-doctrine": _pendingDoctrineCommand,
            "approve": lambda args: _doctrineDecisionCommand(args, gateway),
            "reject": lambda args: _doctrineDecisionCommand(args, gateway),
        }
        try:
            result = handlers[args.command](args)
        except _OperatorCommandError as error:
            json.dump({"status": "error", "error": error.reason}, stderr)
            stderr.write("\n")
            return 1
        except Exception:  # noqa: BLE001 - operator errors stay content-free
            json.dump({"status": "error", "error": "request_rejected"}, stderr)
            stderr.write("\n")
            return 1
        json.dump(result, stdout, separators=(",", ":"))
        stdout.write("\n")
        return 0
    try:
        payload = _readJson(args.input, stdin)
        coordinator = gateway or buildDefaultGateway()
        if args.command == "remember":
            result = coordinator.rememberCompletedTurn(payload)
        elif args.command == "recall":
            result = coordinator.recall(payload["query"])
        elif args.command == "correct":
            result = coordinator.correctMemory(**payload)
        else:
            result = coordinator.forgetMemory(**payload)
    except Exception:  # noqa: BLE001 - never print input or dependency error details
        json.dump({"status": "error", "error": "request_rejected"}, stderr)
        stderr.write("\n")
        return 1
    json.dump(result, stdout, separators=(",", ":"))
    stdout.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
