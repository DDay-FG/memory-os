#!/usr/bin/env python3
"""Owner-run loopback page for deciding queued doctrine candidates.

Subcommands:

- ``serve``: a loopback-only, cache-free, token-gated single page that shows
  one queued candidate at a time and sends the owner's approve or reject
  decision straight to ``MemoryGateway``.
- ``status``: content-free counts of the doctrine queue as one JSON line.

Security (preserve this paragraph verbatim in anything you write): never print
or transmit credentials, memory bodies, archive passwords, or private session
text in any channel, file, or team message; report stable reason tokens and
counts only.

The bounded sentence that approval would retain is shown on this page and
nowhere else. Every line the program prints is content-free: counts, codes,
turn keys, and the loopback url. The page is served to 127.0.0.1 only, so the
sentence reaches the owner's browser on this Mac and no other process.

Trust model: the per-run page token is the owner's confirmation, exactly as it
is on the adjudication page (``scripts/adjudicateTrainingCandidates.py``). The
token is minted at start-up, embedded in the page, required as a header on
every ``/api/`` request, and dies with the process; a decision therefore comes
from a browser the owner opened at the url this command printed on this
terminal. The Q7 single-use CLI token (``scripts/confirmationTokens.py``) is
NOT used here: it gates the ``approve`` and ``reject`` verbs of
``scripts/memoryGateway.py``, and issuing one per candidate would add friction
without adding a boundary, since both protocols run as the same macOS user.
See docs/phase3/doctrineApprovalConsumer.md section 6.

Approve requires the encrypted journal record for the turn: the gateway
re-reads it, re-runs the filter and the promotion policy, and retains only the
sentence those select. A candidate whose record is not in the selected journal
is shown as ``record_unavailable`` with no text, and the page offers reject
only.
"""

from __future__ import annotations

import argparse
import html
import json
import sys
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from typing import Final, Protocol, TextIO

from memoryOs.contentFilter import ContentFilter
from memoryOs.encryptedJournal import EncryptedJournal, resolveJournalLocation
from memoryOs.loopbackReview import (
    BIND_HOST,
    LoopbackRequestHandler,
    LoopbackReviewServer,
    Response,
    errorResponse,
    jsonResponse,
)

# The private imports deliberately reuse the gateway's own pure turn-key
# check, timestamp check, and promotion policy so the page and the mutation it
# calls cannot drift apart: what the page shows is what approve re-verifies.
from memoryOs.memoryGateway import (
    DOCTRINE_KINDS,
    _promotionCandidateFor,
    _validateCompletedAt,
    _validateTurnKey,
    buildDefaultGateway,
    doctrineCandidatesFrom,
    documentIdFor,
    turnKeyFor,
)
from memoryOs.receiptStore import (
    DEFAULT_RECEIPT_PATH,
    DOCTRINE_REJECTION_REASONS,
    ReceiptStore,
    ReceiptStoreError,
)

TOKEN_HEADER: Final = "X-Doctrine-Token"
DEFAULT_PORT: Final = 8766
DEFAULT_LIMIT: Final = 100
REASON_CODES: Final = tuple(sorted(DOCTRINE_REJECTION_REASONS))
# Gateway outcome codes that mean the decision landed. Anything else the
# gateway returns is a refusal, counted separately and shown beside the
# candidate.
_APPROVED_OUTCOMES: Final = frozenset({"stored", "retained", "already_stored"})
_REJECTED_OUTCOMES: Final = frozenset(
    {"owner_rejected", "rejected", "already_rejected"}
)
_DECISIONS: Final = ("approve", "reject")

_PAGE_HTML: Final = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="doctrine-token" content="__TOKEN__">
<title>Doctrine approval</title>
<link rel="stylesheet" href="/app.css">
</head>
<body>
<header>
  <div id="progress">loading</div>
  <div id="journal"></div>
  <div id="queuePosition"></div>
</header>
<main>
  <section class="candidate">
    <div id="meta" class="meta"></div>
    <div id="state"></div>
    <pre id="sentence"></pre>
    <div id="outcome"></div>
  </section>
  <section class="controls">
    <div class="buttons">
      <button type="button" data-key="a">a approve</button>
      <button type="button" data-key="x">x reject</button>
      <button type="button" data-key="s">s skip</button>
      <button type="button" data-key="k">k previous</button>
      <button type="button" data-key="j">j next</button>
    </div>
    <label for="reason">rejection reason</label>
    <select id="reason"><option value="">choose a reason</option>__REASONS__</select>
  </section>
  <div id="status"></div>
</main>
<script src="/app.js"></script>
</body>
</html>
"""

_PAGE_CSS: Final = """
:root { color-scheme: light dark; font-family: -apple-system, Helvetica, Arial, sans-serif; }
body { margin: 0; padding: 0 1rem 2rem; max-width: 60rem; margin-inline: auto; line-height: 1.45; }
header { display: flex; flex-wrap: wrap; gap: 1rem; align-items: center; padding: 0.75rem 0; border-bottom: 1px solid #8884; position: sticky; top: 0; background: Canvas; }
#progress { font-weight: 600; }
#queuePosition { margin-left: auto; }
.meta { font-size: 0.85rem; opacity: 0.8; margin: 1rem 0 0.35rem; }
#state { font-weight: 600; margin-bottom: 0.5rem; }
#state.blocked { color: #b45; }
pre#sentence { white-space: pre-wrap; word-break: break-word; border: 1px solid #8884; border-radius: 6px; padding: 0.9rem; min-height: 3rem; font-size: 1rem; }
#outcome { font-size: 0.9rem; margin-top: 0.5rem; opacity: 0.9; }
.buttons { display: flex; flex-wrap: wrap; gap: 0.4rem; margin: 1rem 0 0.6rem; }
button { font: inherit; padding: 0.35rem 0.7rem; border-radius: 6px; border: 1px solid #8886; background: transparent; color: inherit; cursor: pointer; }
button:hover { background: #8882; }
label { font-size: 0.85rem; opacity: 0.8; margin-right: 0.4rem; }
select { font: inherit; padding: 0.25rem; }
#status { margin-top: 1rem; padding: 0.5rem 0.75rem; border-radius: 6px; background: #8881; min-height: 1.4rem; white-space: pre-wrap; }
#status.error { background: #d332; }
"""

_PAGE_JS: Final = r"""
(function () {
  "use strict";
  var token = document.querySelector('meta[name="doctrine-token"]').getAttribute("content");
  var state = { queue: [], position: 0, current: null, decided: {}, busy: false };
  function el(id) { return document.getElementById(id); }
  function setStatus(message, isError) {
    var node = el("status");
    node.textContent = message;
    node.className = isError ? "error" : "";
  }
  function api(path, method, body) {
    var options = { method: method, cache: "no-store", credentials: "omit", redirect: "error",
                    headers: { "X-Doctrine-Token": token, "Accept": "application/json" } };
    if (body !== undefined) {
      options.headers["Content-Type"] = "application/json";
      options.body = JSON.stringify(body);
    }
    return fetch(path, options).then(function (response) {
      return response.json().then(function (payload) {
        if (!response.ok) { throw new Error(payload && payload.error ? payload.error : "request_failed"); }
        return payload;
      });
    });
  }
  function renderCounts(counts) {
    el("progress").textContent = "pending " + counts.pendingCount +
      " | approved " + counts.approvedCount + " | rejected " + counts.rejectedCount +
      " | refused " + counts.refusedCount + " | left " + counts.remainingCount;
  }
  function renderCandidate(candidate) {
    state.current = candidate;
    el("meta").textContent = candidate.bank + " | " + (candidate.kind || "no class") +
      " | " + (candidate.agentPeer || "unknown peer") + " | " + (candidate.recordedAt || "") +
      " | " + candidate.turnKey;
    el("state").textContent = candidate.state === "ready"
      ? "ready: approve retains the sentence below"
      : candidate.state + ": approve is unavailable, reject only";
    el("state").className = candidate.state === "ready" ? "" : "blocked";
    el("sentence").textContent = candidate.sentence || "(no text; the journal record is not readable here)";
    el("outcome").textContent = candidate.outcome
      ? "decided: " + candidate.decision + " -> " + candidate.outcome
      : "not decided in this session";
    el("queuePosition").textContent = "candidate " + (state.position + 1) + " / " + state.queue.length;
  }
  function show(index) {
    if (!state.queue.length) { setStatus("no candidates are waiting", false); return Promise.resolve(); }
    state.position = ((index % state.queue.length) + state.queue.length) % state.queue.length;
    var key = state.queue[state.position];
    return api("/api/candidate?key=" + encodeURIComponent(key), "GET").then(renderCandidate)
      .catch(function (error) { setStatus("load failed: " + error.message, true); });
  }
  function nextUndecided(from) {
    var count = state.queue.length;
    for (var step = 1; step <= count; step += 1) {
      var index = ((from + step) % count + count) % count;
      if (!state.decided[state.queue[index]]) { return index; }
    }
    return -1;
  }
  function advance() {
    var index = nextUndecided(state.position);
    if (index === -1) { setStatus("every candidate has a decision", false); return show(state.position); }
    return show(index);
  }
  function decide(decision) {
    if (state.busy || !state.current) { return; }
    var body = { turnKey: state.current.turnKey, decision: decision };
    if (decision === "reject") {
      var reason = el("reason").value;
      if (!reason) { setStatus("choose a rejection reason first", true); return; }
      body.reason = reason;
    }
    if (decision === "approve" && !state.current.approvable) {
      setStatus("approve needs the journal record; reject instead", true);
      return;
    }
    state.busy = true;
    api("/api/decision", "POST", body).then(function (payload) {
      state.decided[payload.turnKey] = true;
      el("reason").value = "";
      renderCounts(payload.counts);
      setStatus(payload.decision + " -> " + payload.outcome, false);
      return advance();
    }).catch(function (error) { setStatus("not recorded: " + error.message, true); })
      .then(function () { state.busy = false; });
  }
  function skip() {
    var index = nextUndecided(state.position);
    if (index === -1) { setStatus("nothing left to skip to", false); return; }
    show(index);
  }
  function handleKey(key) {
    switch (key) {
      case "a": decide("approve"); return true;
      case "x": decide("reject"); return true;
      case "s": skip(); return true;
      case "j": show(state.position + 1); return true;
      case "k": show(state.position - 1); return true;
      default: return false;
    }
  }
  Array.prototype.forEach.call(document.querySelectorAll("button[data-key]"), function (button) {
    button.addEventListener("click", function () { handleKey(button.getAttribute("data-key")); });
  });
  document.addEventListener("keydown", function (event) {
    var tag = event.target && event.target.tagName;
    if (tag === "SELECT" || tag === "INPUT" || tag === "TEXTAREA" || event.metaKey || event.ctrlKey || event.altKey) { return; }
    if (handleKey(event.key)) { event.preventDefault(); }
  });
  api("/api/state", "GET").then(function (payload) {
    state.queue = payload.queue;
    renderCounts(payload.counts);
    el("journal").textContent = "journal: " + payload.journalLocation;
    return show(0);
  }).catch(function (error) { setStatus("state load failed: " + error.message, true); });
})();
"""


def _renderPage(token: str) -> bytes:
    reasons = "".join(f"<option>{html.escape(code)}</option>" for code in REASON_CODES)
    page = _PAGE_HTML.replace("__TOKEN__", html.escape(token, quote=True)).replace(
        "__REASONS__", reasons
    )
    return page.encode("utf-8")


class GatewayProtocol(Protocol):
    def approveDoctrineCandidate(self, turnKey: str) -> dict[str, object]: ...
    def rejectDoctrineCandidate(
        self, turnKey: str, reasonCode: str
    ) -> dict[str, object]: ...


class JournalProtocol(Protocol):
    def get(self, recordId: str) -> dict[str, object] | None: ...


class ReceiptsProtocol(Protocol):
    def listByStatus(
        self,
        status: str | None = None,
        *,
        backendStatus: str | None = None,
        limit: int = 100,
        includeContentHashPreview: bool = False,
    ) -> object: ...

    def backendStatusCounts(self, backend: str) -> dict[str, int]: ...


class _CommandError(RuntimeError):
    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


def _preview(
    candidate: Mapping[str, object],
    agentPeer: object,
    journal: JournalProtocol,
    scanner: ContentFilter,
) -> tuple[str, str, str | None]:
    """Recompute what approve would retain, exactly as the gateway does.

    Returns the page state, the journal-read outcome, and the bounded
    sentence. Only a ``ready`` state carries text; every refusal returns the
    gateway's own code with no text at all.
    """
    turnKey = candidate["turnKey"]
    documentId = candidate.get("documentId")
    bank = candidate.get("bank")
    kind = candidate.get("kind")
    if (
        not isinstance(turnKey, str)
        or not isinstance(documentId, str)
        or bank != "doctrine"
        or kind not in DOCTRINE_KINDS
    ):
        # A queue row without a persisted doctrine class can be rejected but
        # never approved; the journal is not read for it.
        return ("policy_mismatch", "not_read", None)
    try:
        record = journal.get(turnKey)
    except Exception:  # noqa: BLE001 - key or mount failure stays content-free
        return ("record_unavailable", "journal_error", None)
    if record is None:
        return ("record_unavailable", "record_missing", None)
    recordPeer = record.get("agentPeer")
    recordTurnId = record.get("turnId")
    completedAt = record.get("completedAt")
    userText = record.get("userText")
    try:
        recordMatches = (
            isinstance(recordPeer, str)
            and isinstance(recordTurnId, str)
            and agentPeer in {None, recordPeer}
            and turnKeyFor(recordPeer, recordTurnId) == turnKey
            and documentIdFor(recordPeer, recordTurnId) == documentId
            and _validateCompletedAt(completedAt) == completedAt
        )
    except (TypeError, ValueError):
        recordMatches = False
    if not recordMatches or not isinstance(userText, str):
        return ("record_mismatch", "record_present", None)
    scanned = scanner.scan(userText)
    if not scanned.accepted or scanned.text is None:
        return ("filter_rejected", "record_present", None)
    promotion = _promotionCandidateFor(scanned.text)
    if promotion is None or promotion.bank != bank or promotion.kind != kind:
        return ("policy_mismatch", "record_present", None)
    if scanner.hasEmbeddedCredentialValue(promotion.text):
        return ("secret_bearing", "record_present", None)
    return ("ready", "record_present", promotion.text)


def buildCandidates(
    receipts: ReceiptsProtocol,
    journal: JournalProtocol,
    contentFilter: ContentFilter | None = None,
    limit: int = DEFAULT_LIMIT,
) -> list[dict[str, object]]:
    """Queued doctrine candidates with the sentence approve would retain."""
    scanner = ContentFilter() if contentFilter is None else contentFilter
    peers = {
        getattr(summary, "turnId", None): getattr(summary, "agentPeer", None)
        for summary in receipts.listByStatus(
            backendStatus="confirmation_required", limit=limit
        )
    }
    candidates: list[dict[str, object]] = []
    for row in doctrineCandidatesFrom(receipts, limit):
        agentPeer = peers.get(row["turnKey"])
        state, journalStatus, sentence = _preview(row, agentPeer, journal, scanner)
        candidates.append(
            {
                "turnKey": row["turnKey"],
                "documentId": row["documentId"],
                "bank": row["bank"],
                "kind": row["kind"],
                "recordedAt": row["recordedAt"],
                "agentPeer": agentPeer,
                "state": state,
                "journalStatus": journalStatus,
                "sentence": sentence,
                "approvable": state == "ready",
            }
        )
    return candidates


class _RequestHandler(LoopbackRequestHandler):
    server: DoctrineReviewServer
    server_version = "doctrineReview"


class DoctrineReviewServer(LoopbackReviewServer):
    """Loopback-only HTTP server for one doctrine review session.

    The transport rules live in memoryOs.loopbackReview. This class adds the
    page, the bounded candidate reads, and the one mutating route, which calls
    the gateway and reports the code it returns.
    """

    tokenHeader = TOKEN_HEADER

    def __init__(
        self,
        candidates: Sequence[Mapping[str, object]],
        *,
        gateway: GatewayProtocol,
        port: int,
        journalLocation: str,
        bindHost: str = BIND_HOST,
    ) -> None:
        self._candidates = {
            str(candidate["turnKey"]): dict(candidate) for candidate in candidates
        }
        self._queue = [str(candidate["turnKey"]) for candidate in candidates]
        self._gateway = gateway
        self._journalLocation = journalLocation
        self._decisions: dict[str, dict[str, str]] = {}
        self._decisionLock = threading.Lock()
        super().__init__(port=port, bindHost=bindHost, handlerClass=_RequestHandler)

    @property
    def decisionCounts(self) -> dict[str, int]:
        return self._counts()

    def staticResponse(self, path: str) -> Response | None:
        if path == "/":
            return Response(200, "text/html; charset=utf-8", _renderPage(self.token))
        if path == "/app.js":
            return Response(
                200, "text/javascript; charset=utf-8", _PAGE_JS.encode("utf-8")
            )
        if path == "/app.css":
            return Response(200, "text/css; charset=utf-8", _PAGE_CSS.encode("utf-8"))
        return None

    def handleGet(self, path: str, query: Mapping[str, list[str]]) -> Response:
        if path == "/api/state":
            return jsonResponse(
                200,
                {
                    "status": "ok",
                    "queue": list(self._queue),
                    "counts": self._counts(),
                    "journalLocation": self._journalLocation,
                    "reasons": list(REASON_CODES),
                },
            )
        if path == "/api/candidate":
            return self._candidate(query)
        if path == "/api/decision":
            return errorResponse(405, "method_not_allowed")
        return errorResponse(404, "not_found")

    def handlePost(self, path: str, handler: BaseHTTPRequestHandler) -> Response:
        if path in ("/api/state", "/api/candidate"):
            return errorResponse(405, "method_not_allowed")
        if path != "/api/decision":
            return errorResponse(404, "not_found")
        body = self.readJsonBody(handler)
        if isinstance(body, Response):
            return body
        return self._decide(body)

    def _counts(self) -> dict[str, int]:
        with self._decisionLock:
            decisions = list(self._decisions.values())
        approved = sum(
            1
            for decision in decisions
            if decision["decision"] == "approve"
            and decision["outcome"] in _APPROVED_OUTCOMES
        )
        rejected = sum(
            1
            for decision in decisions
            if decision["decision"] == "reject"
            and decision["outcome"] in _REJECTED_OUTCOMES
        )
        return {
            "pendingCount": len(self._queue),
            "recordAvailableCount": sum(
                1
                for candidate in self._candidates.values()
                if candidate["journalStatus"] == "record_present"
            ),
            "approvableCount": sum(
                1 for candidate in self._candidates.values() if candidate["approvable"]
            ),
            "approvedCount": approved,
            "rejectedCount": rejected,
            "refusedCount": len(decisions) - approved - rejected,
            "remainingCount": len(self._queue) - len(decisions),
        }

    def _candidate(self, query: Mapping[str, list[str]]) -> Response:
        values = query.get("key", [])
        if len(values) != 1:
            return errorResponse(400, "invalid_candidate")
        try:
            turnKey = _validateTurnKey(values[0])
        except ValueError:
            return errorResponse(400, "invalid_candidate")
        candidate = self._candidates.get(turnKey)
        if candidate is None:
            return errorResponse(404, "unknown_candidate")
        payload = dict(candidate)
        payload["queueIndex"] = self._queue.index(turnKey)
        with self._decisionLock:
            decision = self._decisions.get(turnKey)
        payload["decision"] = None if decision is None else decision["decision"]
        payload["outcome"] = None if decision is None else decision["outcome"]
        return jsonResponse(200, payload)

    def _decide(self, body: Mapping[str, object]) -> Response:
        try:
            turnKey = _validateTurnKey(body.get("turnKey"))
        except ValueError:
            return errorResponse(400, "invalid_request")
        decision = body.get("decision")
        if decision not in _DECISIONS:
            return errorResponse(400, "invalid_request")
        candidate = self._candidates.get(turnKey)
        if candidate is None:
            return errorResponse(404, "unknown_candidate")
        reason = body.get("reason")
        if decision == "reject" and (
            not isinstance(reason, str) or reason not in DOCTRINE_REJECTION_REASONS
        ):
            return errorResponse(400, "invalid_reason")
        if decision == "approve" and not candidate["approvable"]:
            # Approve re-reads the journal record; without it the gateway
            # would refuse, so the page never sends the call.
            return errorResponse(409, "record_required")
        try:
            if decision == "approve":
                result = self._gateway.approveDoctrineCandidate(turnKey)
            else:
                assert isinstance(reason, str)
                result = self._gateway.rejectDoctrineCandidate(turnKey, reason)
        except Exception:  # noqa: BLE001 - the page never sees gateway detail
            return errorResponse(500, "gateway_error")
        outcome = result.get("status") if isinstance(result, Mapping) else None
        if not isinstance(outcome, str):
            outcome = "unknown"
        with self._decisionLock:
            self._decisions[turnKey] = {"decision": str(decision), "outcome": outcome}
        return jsonResponse(
            200,
            {
                "status": "decided",
                "turnKey": turnKey,
                "decision": decision,
                "outcome": outcome,
                "counts": self._counts(),
            },
        )


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="reviewDoctrineCandidates")
    subparsers = parser.add_subparsers(dest="command", required=True)

    def addCommonOptions(subparser: argparse.ArgumentParser) -> None:
        subparser.add_argument(
            "--journal-location",
            dest="journalLocation",
            default=None,
            help="named journal location (local or external); default: the environment",
        )
        subparser.add_argument("--store", default=None, help="receipt database path")
        subparser.add_argument(
            "--limit", type=int, default=DEFAULT_LIMIT, help="queue rows to read"
        )

    serve = subparsers.add_parser("serve", help="run the loopback approval page")
    serve.add_argument("--port", type=int, default=DEFAULT_PORT, help="loopback port")
    addCommonOptions(serve)

    status = subparsers.add_parser("status", help="content-free doctrine queue counts")
    addCommonOptions(status)
    return parser


def _openStore(storePath: str | None) -> ReceiptStore:
    try:
        return ReceiptStore(Path(storePath) if storePath else DEFAULT_RECEIPT_PATH)
    except (ReceiptStoreError, ValueError) as error:
        raise _CommandError("store_unavailable") from error


def _openJournal(location: object) -> EncryptedJournal:
    try:
        return EncryptedJournal(
            path=location.path,  # type: ignore[attr-defined]
            headStorePath=location.headStorePath,  # type: ignore[attr-defined]
            storageMountPath=location.storageMountPath,  # type: ignore[attr-defined]
        )
    except Exception as error:
        raise _CommandError("journal_unavailable") from error


def _resolveLocation(name: str | None) -> object:
    try:
        return resolveJournalLocation(name)
    except ValueError as error:
        raise _CommandError("invalid_request") from error


def _collect(
    args: argparse.Namespace,
    receipts: ReceiptsProtocol | None,
    journal: JournalProtocol | None,
    contentFilter: ContentFilter | None,
) -> tuple[object, dict[str, int], list[dict[str, object]]]:
    if not isinstance(args.limit, int) or args.limit < 1:
        raise _CommandError("invalid_request")
    location = _resolveLocation(args.journalLocation)
    store = _openStore(args.store) if receipts is None else receipts
    opened = _openJournal(location) if journal is None else journal
    try:
        counts = store.backendStatusCounts("hindsight")
        candidates = buildCandidates(store, opened, contentFilter, args.limit)
    except _CommandError:
        raise
    except Exception as error:
        raise _CommandError("store_unavailable") from error
    return location, counts, candidates


def _statusCommand(
    args: argparse.Namespace,
    receipts: ReceiptsProtocol | None,
    journal: JournalProtocol | None,
    contentFilter: ContentFilter | None,
) -> dict[str, object]:
    location, counts, candidates = _collect(args, receipts, journal, contentFilter)
    return {
        "status": "ok",
        "journalLocation": getattr(location, "name", None),
        "pendingCount": len(candidates),
        "recordAvailableCount": sum(
            1
            for candidate in candidates
            if candidate["journalStatus"] == "record_present"
        ),
        "approvableCount": sum(
            1 for candidate in candidates if candidate["approvable"]
        ),
        "journalErrorCount": sum(
            1
            for candidate in candidates
            if candidate["journalStatus"] == "journal_error"
        ),
        "recordMissingCount": sum(
            1
            for candidate in candidates
            if candidate["journalStatus"] == "record_missing"
        ),
        "queueCounts": counts,
    }


def _waitForInterrupt() -> None:
    try:
        while True:
            time.sleep(3600)
    except KeyboardInterrupt:
        return


def _serveCommand(
    args: argparse.Namespace,
    gateway: GatewayProtocol | None,
    receipts: ReceiptsProtocol | None,
    journal: JournalProtocol | None,
    contentFilter: ContentFilter | None,
    serveHook: Callable[[DoctrineReviewServer], None] | None,
    stdout: TextIO,
) -> dict[str, object]:
    location, _counts, candidates = _collect(args, receipts, journal, contentFilter)
    if gateway is None:
        try:
            coordinator: GatewayProtocol = buildDefaultGateway()
        except Exception as error:
            raise _CommandError("request_rejected") from error
    else:
        coordinator = gateway
    locationName = str(getattr(location, "name", ""))
    server = DoctrineReviewServer(
        candidates,
        gateway=coordinator,
        port=args.port,
        journalLocation=locationName,
    )
    server.start()
    try:
        opening = server.decisionCounts
        json.dump(
            {
                "status": "serving",
                "url": server.url,
                "port": server.port,
                "journalLocation": locationName,
                "pendingCount": opening["pendingCount"],
                "recordAvailableCount": opening["recordAvailableCount"],
                "approvableCount": opening["approvableCount"],
            },
            stdout,
            separators=(",", ":"),
            sort_keys=True,
        )
        stdout.write("\n")
        stdout.flush()
        if serveHook is not None:
            serveHook(server)
        else:
            _waitForInterrupt()
    finally:
        server.stop()
    final = server.decisionCounts
    return {
        "status": "stopped",
        "approvedCount": final["approvedCount"],
        "rejectedCount": final["rejectedCount"],
        "refusedCount": final["refusedCount"],
        "remainingCount": final["remainingCount"],
        "requestErrorCount": server.errorCount,
    }


def main(
    argv: Sequence[str] | None = None,
    *,
    gateway: GatewayProtocol | None = None,
    receipts: ReceiptsProtocol | None = None,
    journal: JournalProtocol | None = None,
    contentFilter: ContentFilter | None = None,
    serveHook: Callable[[DoctrineReviewServer], None] | None = None,
    stdout: TextIO = sys.stdout,
    stderr: TextIO = sys.stderr,
) -> int:
    args = _parser().parse_args(argv)
    try:
        if args.command == "status":
            result = _statusCommand(args, receipts, journal, contentFilter)
        else:
            result = _serveCommand(
                args, gateway, receipts, journal, contentFilter, serveHook, stdout
            )
    except _CommandError as error:
        json.dump(
            {"error": error.reason, "status": "error"},
            stderr,
            separators=(",", ":"),
            sort_keys=True,
        )
        stderr.write("\n")
        return 1
    except Exception:  # noqa: BLE001 - never expose candidate text or detail
        json.dump(
            {"error": "request_rejected", "status": "error"},
            stderr,
            separators=(",", ":"),
            sort_keys=True,
        )
        stderr.write("\n")
        return 1
    json.dump(result, stdout, separators=(",", ":"), sort_keys=True)
    stdout.write("\n")
    return 0


__all__ = [
    "REASON_CODES",
    "TOKEN_HEADER",
    "DoctrineReviewServer",
    "buildCandidates",
    "main",
]


if __name__ == "__main__":
    raise SystemExit(main())
