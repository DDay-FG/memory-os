#!/usr/bin/env python3
"""Export, adjudicate, and build human-labeled write-policy training splits.

Subcommands:

- ``export``: snapshot the warehouse, filter candidates, and write the
  encrypted candidate journal with policy and optional local-model proposals.
- ``serve``: a loopback-only, cache-free, token-gated single-page UI for
  keyboard-driven human decisions; ``Finish`` builds the splits.
- ``build``: headless split build from approved decisions.
- ``status``: content-free counts from the plaintext index (no key needed).

Every line this program prints is content-free JSON: counts, hashes, paths,
versions, and status codes. Candidate text is served only to the loopback
page and never written outside the encrypted journals.
"""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import random
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from typing import Final, TextIO

from memoryOs.adjudication import (
    CANDIDATES_JOURNAL_NAME,
    DEFAULT_MODEL_NAME,
    DEFAULT_OLLAMA_URL,
    REASON_CODES,
    AdjudicationError,
    AdjudicationInputError,
    AdjudicationStorageError,
    AdjudicationStore,
    Candidate,
    LocalModelProposer,
    ModelProposer,
    buildAdjudicatedSplits,
    exportCandidates,
    readIndexCounts,
)
from memoryOs.encryptedJournal import (
    DEFAULT_KEYCHAIN_ACCOUNT,
    TRAINING_DATA_KEY_ID,
    FileKeyProvider,
    JournalError,
    KeychainKeyProvider,
    KeyProvider,
    KeyUnavailableError,
    StorageUnavailableError,
    keychainServiceForKeyId,
)
from memoryOs.loopbackReview import (
    LoopbackBindError,
    LoopbackRequestHandler,
    LoopbackReviewServer,
    Response,
    errorResponse,
    jsonResponse,
)
from memoryOs.trainingData import TrainingDataError, TrainingDataStorageError

BIND_HOST: Final = "127.0.0.1"
DEFAULT_PORT: Final = 8765
QUEUE_ORDERS: Final = ("balanced", "sequential", "disagreements")
TOKEN_HEADER: Final = "X-Adjudication-Token"
_CANDIDATE_ID_LENGTH: Final = 64

_PAGE_HTML: Final = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="adjudication-token" content="__TOKEN__">
<title>Memory OS adjudication</title>
<link rel="stylesheet" href="/app.css">
</head>
<body>
<header>
  <div id="progress">loading</div>
  <div id="classCounts"></div>
  <div id="order"></div>
  <div id="queuePosition"></div>
  <button id="finish" type="button">Finish: build splits</button>
</header>
<main>
  <section class="candidate">
    <div id="meta" class="meta"></div>
    <pre id="text"></pre>
  </section>
  <section class="proposals">
    <div class="proposal"><h2>Policy proposal</h2><div id="policy"></div></div>
    <div class="proposal"><h2>Model proposal</h2><div id="model"></div></div>
  </section>
  <section class="sentences">
    <h2>Sentence span (click a sentence or highlight text)</h2>
    <ol id="sentenceList"></ol>
    <div id="selected"></div>
    <div id="prefill"></div>
  </section>
  <section class="controls">
    <div class="buttons">
      <button type="button" data-key="1">1 preference</button>
      <button type="button" data-key="2">2 rule</button>
      <button type="button" data-key="3">3 correction</button>
      <button type="button" data-key="0">0 / i ignore</button>
      <button type="button" data-key="a">a accept proposal</button>
      <button type="button" data-key="x">x reject (exclude)</button>
      <button type="button" data-key="s">s skip</button>
      <button type="button" data-key="u">u undo last</button>
      <button type="button" data-key="k">k previous</button>
      <button type="button" data-key="j">j next</button>
    </div>
    <label for="reason">reason code (optional, for ignore or reject)</label>
    <select id="reason"><option value="">none</option>__REASONS__</select>
  </section>
  <div id="status"></div>
</main>
<script src="/app.js"></script>
</body>
</html>
"""

_PAGE_CSS: Final = """
:root { color-scheme: light dark; font-family: -apple-system, Helvetica, Arial, sans-serif; }
body { margin: 0; padding: 0 1rem 2rem; max-width: 72rem; margin-inline: auto; line-height: 1.4; }
header { display: flex; flex-wrap: wrap; gap: 1rem; align-items: center; padding: 0.75rem 0; border-bottom: 1px solid #8884; position: sticky; top: 0; background: Canvas; }
#progress { font-weight: 600; }
#finish { margin-left: auto; }
h2 { font-size: 0.85rem; text-transform: uppercase; letter-spacing: 0.05em; margin: 1rem 0 0.4rem; opacity: 0.75; }
.meta { font-size: 0.85rem; opacity: 0.8; margin: 0.75rem 0 0.25rem; }
pre#text { white-space: pre-wrap; word-break: break-word; border: 1px solid #8884; border-radius: 6px; padding: 0.75rem; max-height: 22rem; overflow: auto; font-size: 0.95rem; }
.proposals { display: grid; grid-template-columns: 1fr 1fr; gap: 1rem; }
.proposal .label { font-weight: 600; }
.proposal .span { font-family: ui-monospace, Menlo, monospace; font-size: 0.85rem; opacity: 0.9; white-space: pre-wrap; }
#sentenceList { padding-left: 1.5rem; }
#sentenceList button { text-align: left; white-space: pre-wrap; font: inherit; padding: 0.15rem 0.4rem; margin: 0.1rem 0; border: 1px solid #8886; border-radius: 4px; background: transparent; color: inherit; cursor: pointer; }
#sentenceList button.selected { border-color: #2b7; background: #2b72; }
#selected, #prefill { font-size: 0.85rem; opacity: 0.85; margin-top: 0.4rem; white-space: pre-wrap; }
.buttons { display: flex; flex-wrap: wrap; gap: 0.4rem; margin: 0.75rem 0; }
button { font: inherit; padding: 0.35rem 0.6rem; border-radius: 6px; border: 1px solid #8886; background: transparent; color: inherit; cursor: pointer; }
button:hover { background: #8882; }
#status { margin-top: 1rem; padding: 0.5rem 0.75rem; border-radius: 6px; background: #8881; min-height: 1.4rem; white-space: pre-wrap; }
#status.error { background: #d332; }
"""

_PAGE_JS: Final = r"""
(function () {
  "use strict";
  var token = document.querySelector('meta[name="adjudication-token"]').getAttribute("content");
  var state = { queue: [], decided: {}, position: 0, current: null, selected: null,
                lastDecided: null, counts: null, order: "", busy: false };
  function el(id) { return document.getElementById(id); }
  function setStatus(message, isError) {
    var node = el("status");
    node.textContent = message;
    node.className = isError ? "error" : "";
  }
  function api(path, method, body) {
    var options = { method: method, cache: "no-store", credentials: "omit", redirect: "error",
                    headers: { "X-Adjudication-Token": token, "Accept": "application/json" } };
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
  function labelText(proposal) {
    if (!proposal || !proposal.action) { return "none"; }
    if (proposal.action === "ignore") { return "ignore"; }
    return "remember / " + proposal["class"] + " -> " + proposal.bank;
  }
  function renderCounts(counts) {
    state.counts = counts;
    el("progress").textContent = "decided " + counts.decidedCount + " / " + counts.candidateCount +
      " (approved " + counts.approvedCount + ", rejected " + counts.rejectedCount + ")";
    var labels = counts.labelCounts || {};
    el("classCounts").textContent = ["remember:preference", "remember:rule", "remember:correction", "ignore"]
      .map(function (key) { return key + " " + (labels[key] || 0); }).join(" | ");
  }
  function prefilled(candidate) {
    var policy = candidate.policyProposal, model = candidate.modelProposal;
    if (policy && policy.action === "remember") { return policy; }
    if (model && model.action === "remember") { return model; }
    return { action: "ignore", bank: null, "class": null, sentence: null };
  }
  function renderProposal(id, proposal) {
    var node = el(id);
    node.textContent = "";
    var label = document.createElement("div");
    label.className = "label";
    label.textContent = labelText(proposal);
    node.appendChild(label);
    if (proposal && proposal.sentence) {
      var span = document.createElement("div");
      span.className = "span";
      span.textContent = proposal.sentence;
      node.appendChild(span);
    }
  }
  function renderSentences(candidate) {
    var list = el("sentenceList");
    list.textContent = "";
    candidate.sentences.forEach(function (sentence) {
      var item = document.createElement("li");
      var button = document.createElement("button");
      button.type = "button";
      button.textContent = sentence;
      if (sentence === state.selected) { button.className = "selected"; }
      button.addEventListener("click", function () { selectSentence(sentence); });
      item.appendChild(button);
      list.appendChild(item);
    });
    el("selected").textContent = state.selected ? "span: " + state.selected : "span: (none selected)";
  }
  function selectSentence(sentence) {
    state.selected = sentence;
    if (state.current) { renderSentences(state.current); }
  }
  function renderCandidate(candidate) {
    state.current = candidate;
    var pre = prefilled(candidate);
    state.selected = pre.sentence || null;
    var decided = "";
    if (candidate.decision) {
      decided = " | decided: " + (candidate.decision.reviewerDecision === "rejected" ? "rejected" : labelText(candidate.decision));
    }
    el("meta").textContent = "#" + (candidate.ordinal + 1) + " | " + (candidate.sourceHarness || "?") + " | " +
      (candidate.tsUtc || "") + " | " + candidate.byteLength + " bytes | " + candidate.filterAction +
      (candidate.disagreement ? " | DISAGREEMENT" : "") + decided;
    el("text").textContent = candidate.text;
    renderProposal("policy", candidate.policyProposal);
    renderProposal("model", candidate.modelProposal);
    el("prefill").textContent = "a = accept: " + labelText(pre) + (pre.sentence ? " [" + pre.sentence + "]" : "");
    renderSentences(candidate);
    el("queuePosition").textContent = "queue " + (state.position + 1) + " / " + state.queue.length;
  }
  function show(index) {
    if (!state.queue.length) { setStatus("no candidates", false); return Promise.resolve(); }
    state.position = ((index % state.queue.length) + state.queue.length) % state.queue.length;
    var id = state.queue[state.position];
    return api("/api/candidate?id=" + encodeURIComponent(id), "GET").then(renderCandidate)
      .catch(function (error) { setStatus("load failed: " + error.message, true); });
  }
  function nextUndecided(from) {
    var n = state.queue.length;
    for (var step = 1; step <= n; step += 1) {
      var index = ((from + step) % n + n) % n;
      if (!state.decided[state.queue[index]]) { return index; }
    }
    return -1;
  }
  function advance() {
    var index = nextUndecided(state.position);
    if (index === -1) {
      setStatus("every candidate is decided; press Finish to build the splits", false);
      return show(state.position);
    }
    return show(index);
  }
  function submitDecision(body) {
    if (state.busy || !state.current) { return; }
    state.busy = true;
    body.candidateId = state.current.candidateId;
    var reason = el("reason").value;
    if (reason) { body.reasonCode = reason; }
    api("/api/decision", "POST", body).then(function (payload) {
      state.decided[body.candidateId] = true;
      state.lastDecided = body.candidateId;
      el("reason").value = "";
      renderCounts(payload.counts);
      var recorded = payload.decision || body;
      setStatus("recorded " + (recorded.reviewerDecision === "rejected" ? "rejected" : labelText(recorded)), false);
      return advance();
    }).catch(function (error) { setStatus("not recorded: " + error.message, true); })
      .then(function () { state.busy = false; });
  }
  function decide(action, cls) {
    if (!state.current) { return; }
    if (action === "remember" && !state.selected) {
      setStatus("select the exact sentence span first (click a sentence or highlight text)", true);
      return;
    }
    submitDecision({ action: action, "class": cls, sentence: action === "remember" ? state.selected : null,
                     reviewerDecision: "approved" });
  }
  function accept() {
    if (!state.current) { return; }
    var pre = prefilled(state.current);
    if (pre.action === "remember" && pre.sentence) { state.selected = pre.sentence; }
    decide(pre.action, pre["class"]);
  }
  function reject() {
    submitDecision({ action: null, "class": null, sentence: null, reviewerDecision: "rejected" });
  }
  function skip() {
    var index = nextUndecided(state.position);
    if (index === -1) { setStatus("nothing left to skip to", false); return; }
    show(index);
  }
  function undo() {
    if (!state.lastDecided || state.busy) { setStatus("nothing to undo in this session", false); return; }
    state.busy = true;
    var id = state.lastDecided;
    api("/api/undo", "POST", { candidateId: id }).then(function (payload) {
      delete state.decided[id];
      state.lastDecided = null;
      renderCounts(payload.counts);
      setStatus("decision withdrawn", false);
      var index = state.queue.indexOf(id);
      if (index >= 0) { return show(index); }
    }).catch(function (error) { setStatus("undo failed: " + error.message, true); })
      .then(function () { state.busy = false; });
  }
  function finish() {
    if (!window.confirm("Build train/valid/test splits from the approved decisions now?")) { return; }
    setStatus("building splits", false);
    api("/api/finish", "POST", {}).then(function (payload) {
      var receipt = payload.receipt;
      setStatus("built: train " + receipt.splitCounts.train + ", valid " + receipt.splitCounts.valid +
        ", test " + receipt.splitCounts.test + " -> " + receipt.outputPaths.train, false);
    }).catch(function (error) { setStatus("build failed: " + error.message, true); });
  }
  function handleKey(key) {
    switch (key) {
      case "1": decide("remember", "preference"); return true;
      case "2": decide("remember", "rule"); return true;
      case "3": decide("remember", "correction"); return true;
      case "0": case "i": decide("ignore", null); return true;
      case "a": accept(); return true;
      case "x": reject(); return true;
      case "s": skip(); return true;
      case "u": undo(); return true;
      case "j": show(state.position + 1); return true;
      case "k": show(state.position - 1); return true;
      default: return false;
    }
  }
  el("text").addEventListener("mouseup", function () {
    var selection = window.getSelection ? String(window.getSelection()).trim() : "";
    if (selection && state.current && state.current.text.indexOf(selection) !== -1) { selectSentence(selection); }
  });
  el("finish").addEventListener("click", finish);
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
    state.order = payload.order;
    payload.decidedIds.forEach(function (id) { state.decided[id] = true; });
    renderCounts(payload.counts);
    el("order").textContent = "order: " + payload.order;
    var first = nextUndecided(-1);
    if (first === -1) { first = 0; setStatus("every candidate is decided; press Finish to build the splits", false); }
    return show(first);
  }).catch(function (error) { setStatus("state load failed: " + error.message, true); });
})();
"""


def _renderPage(token: str) -> bytes:
    reasons = "".join(f"<option>{html.escape(code)}</option>" for code in REASON_CODES)
    page = _PAGE_HTML.replace("__TOKEN__", html.escape(token, quote=True)).replace(
        "__REASONS__", reasons
    )
    return page.encode("utf-8")


def buildQueue(candidates: Sequence[Candidate], order: str, *, seed: int) -> list[str]:
    """Order candidate identifiers for review.

    balanced: disagreements first, then every other policy- or model-positive
    candidate in export order, each interleaved with one random negative;
    remaining negatives follow. sequential: export order. disagreements:
    disagreements first, then export order.
    """
    if order not in QUEUE_ORDERS:
        raise ValueError("order must be balanced, sequential, or disagreements")
    ordered = sorted(candidates, key=lambda candidate: candidate.ordinal)
    if order == "sequential":
        return [candidate.candidateId for candidate in ordered]
    disagreements = [candidate for candidate in ordered if candidate.disagreement]
    if order == "disagreements":
        rest = [candidate for candidate in ordered if not candidate.disagreement]
        return [candidate.candidateId for candidate in [*disagreements, *rest]]
    positives = [
        candidate
        for candidate in ordered
        if not candidate.disagreement and candidate.positive
    ]
    negatives = [
        candidate
        for candidate in ordered
        if not candidate.disagreement and not candidate.positive
    ]
    random.Random(seed).shuffle(negatives)
    queue: list[str] = []
    negativeIndex = 0
    for candidate in [*disagreements, *positives]:
        queue.append(candidate.candidateId)
        if negativeIndex < len(negatives):
            queue.append(negatives[negativeIndex].candidateId)
            negativeIndex += 1
    queue.extend(candidate.candidateId for candidate in negatives[negativeIndex:])
    return queue


class AdjudicationServer(LoopbackReviewServer):
    """Loopback-only HTTP server for one adjudication session.

    The transport rules live in memoryOs.loopbackReview: loopback bind and
    client, per-run token on every API request, loopback Origin on mutating
    requests, no-store responses, and a handler that logs nothing. This class
    adds the adjudication page and its routes.
    """

    tokenHeader = TOKEN_HEADER

    def __init__(
        self,
        store: AdjudicationStore,
        *,
        port: int,
        order: str,
        buildSplits: Callable[[], object],
    ) -> None:
        if (
            not isinstance(port, int)
            or isinstance(port, bool)
            or not 0 <= port <= 65535
        ):
            raise ValueError("port is outside the allowed range")
        if order not in QUEUE_ORDERS:
            raise ValueError("order must be balanced, sequential, or disagreements")
        if not callable(buildSplits):
            raise TypeError("buildSplits must be callable")
        self._store = store
        self._order = order
        self._buildSplits = buildSplits
        try:
            super().__init__(
                port=port, bindHost=BIND_HOST, handlerClass=_RequestHandler
            )
        except LoopbackBindError as error:
            raise AdjudicationStorageError(
                "adjudication server must bind a loopback address"
            ) from error
        seedMaterial = str(store.manifest.get("snapshotDatabaseSha256", ""))
        seed = int(hashlib.sha256(seedMaterial.encode("utf-8")).hexdigest()[:16], 16)
        self._queue = buildQueue(store.candidates, order, seed=seed)

    @property
    def order(self) -> str:
        return self._order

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
            return self._state()
        if path == "/api/candidate":
            return self._candidate(query)
        if path in ("/api/decision", "/api/undo", "/api/finish"):
            return errorResponse(405, "method_not_allowed")
        return errorResponse(404, "not_found")

    def handlePost(self, path: str, handler: BaseHTTPRequestHandler) -> Response:
        if path in ("/api/state", "/api/candidate"):
            return errorResponse(405, "method_not_allowed")
        if path not in ("/api/decision", "/api/undo", "/api/finish"):
            return errorResponse(404, "not_found")
        body = self.readJsonBody(handler)
        if isinstance(body, Response):
            return body
        if path == "/api/decision":
            return self._decide(body)
        if path == "/api/undo":
            return self._undo(body)
        return self._finish()

    def _manifestSummary(self) -> dict[str, object]:
        manifest = self._store.manifest
        return {
            name: manifest.get(name)
            for name in (
                "exportId",
                "snapshotDatabaseSha256",
                "sqlVersion",
                "filterVersion",
                "policyVersion",
                "adjudicationVersion",
                "candidateCount",
                "modelName",
                "createdAt",
            )
        }

    def _state(self) -> Response:
        return jsonResponse(
            200,
            {
                "order": self._order,
                "queue": list(self._queue),
                "decidedIds": self._store.decidedIds(),
                "counts": self._store.counts(),
                "manifest": self._manifestSummary(),
            },
        )

    def _candidate(self, query: Mapping[str, list[str]]) -> Response:
        values = query.get("id", [])
        if len(values) != 1:
            return errorResponse(400, "invalid_candidate")
        candidateId = values[0]
        if len(candidateId) != _CANDIDATE_ID_LENGTH or any(
            character not in "0123456789abcdef" for character in candidateId
        ):
            return errorResponse(400, "invalid_candidate")
        candidate = self._store.candidate(candidateId)
        if candidate is None:
            return errorResponse(404, "unknown_candidate")
        decision = self._store.decisionFor(candidateId)
        payload = candidate.toApiDict()
        payload["decision"] = None if decision is None else decision.toApiDict()
        try:
            payload["queueIndex"] = self._queue.index(candidateId)
        except ValueError:
            payload["queueIndex"] = None
        return jsonResponse(200, payload)

    def _decide(self, body: Mapping[str, object]) -> Response:
        try:
            decision = self._store.recordDecision(
                candidateId=body.get("candidateId"),
                action=body.get("action"),
                labelClass=body.get("class"),
                sentence=body.get("sentence"),
                bank=body.get("bank"),
                reviewerDecision=body.get("reviewerDecision", "approved"),
                reasonCode=body.get("reasonCode"),
            )
        except AdjudicationInputError:
            return errorResponse(400, "invalid_decision")
        except (AdjudicationStorageError, JournalError, OSError):
            return errorResponse(500, "storage_error")
        return jsonResponse(
            200,
            {
                "status": "recorded",
                "decision": decision.toApiDict(),
                "counts": self._store.counts(),
            },
        )

    def _undo(self, body: Mapping[str, object]) -> Response:
        try:
            withdrawn = self._store.withdrawDecision(body.get("candidateId"))
        except AdjudicationInputError:
            return errorResponse(400, "invalid_candidate")
        except (AdjudicationStorageError, JournalError, OSError):
            return errorResponse(500, "storage_error")
        if not withdrawn:
            return errorResponse(409, "no_decision")
        return jsonResponse(
            200, {"status": "withdrawn", "counts": self._store.counts()}
        )

    def _finish(self) -> Response:
        try:
            receipt = self._buildSplits()
        except AdjudicationInputError:
            return errorResponse(409, "input_error")
        except (
            AdjudicationStorageError,
            TrainingDataStorageError,
            JournalError,
            KeyUnavailableError,
            OSError,
        ):
            return errorResponse(500, "storage_error")
        except (AdjudicationError, TrainingDataError, TypeError, ValueError):
            return errorResponse(409, "input_error")
        except Exception:  # noqa: BLE001 - never expose details to the page
            return errorResponse(500, "internal_error")
        toDict = getattr(receipt, "toDict", None)
        payload = toDict() if callable(toDict) else {}
        return jsonResponse(200, {"status": "built", "receipt": payload})


class _RequestHandler(LoopbackRequestHandler):
    server: AdjudicationServer
    server_version = "adjudication"


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="adjudicateTrainingCandidates")
    subparsers = parser.add_subparsers(dest="command", required=True)

    def addKeyOptions(subparser: argparse.ArgumentParser) -> None:
        keySource = subparser.add_mutually_exclusive_group()
        keySource.add_argument(
            "--keychain-service",
            default=keychainServiceForKeyId(TRAINING_DATA_KEY_ID),
            help="macOS Keychain service for the training-data encryption key",
        )
        keySource.add_argument(
            "--key-file",
            dest="keyFile",
            default=None,
            help=(
                "owner-only file holding the same base64 key value, for a host "
                "without a Keychain (the Linux rig)"
            ),
        )
        subparser.add_argument(
            "--keychain-account",
            default=DEFAULT_KEYCHAIN_ACCOUNT,
            help="optional macOS Keychain account for the encryption key",
        )
        subparser.add_argument(
            "--storage-mount",
            dest="storageMount",
            default=None,
            help=(
                "approved storage mount that must contain the adjudication "
                "directory (default: the external storage mount)"
            ),
        )

    export = subparsers.add_parser(
        "export", help="export filtered candidates with proposals for review"
    )
    export.add_argument("databasePath", help="immutable corpus SQLite path")
    export.add_argument("destination", help="mounted adjudication directory")
    export.add_argument(
        "--model", default=DEFAULT_MODEL_NAME, help="local Ollama model name"
    )
    export.add_argument(
        "--no-model", action="store_true", help="skip local-model proposals"
    )
    export.add_argument(
        "--ollama-url", default=DEFAULT_OLLAMA_URL, help="loopback Ollama chat URL"
    )
    export.add_argument(
        "--resume",
        action="store_true",
        help="continue an interrupted export of the same snapshot",
    )
    addKeyOptions(export)

    serve = subparsers.add_parser("serve", help="run the loopback adjudication UI")
    serve.add_argument("destination", help="mounted adjudication directory")
    serve.add_argument("--port", type=int, default=DEFAULT_PORT, help="loopback port")
    serve.add_argument("--order", choices=QUEUE_ORDERS, default="balanced")
    serve.add_argument(
        "--output",
        default=None,
        help="root for Finish builds (default: <destination>/splits/<timestamp>)",
    )
    addKeyOptions(serve)

    build = subparsers.add_parser("build", help="build admissible splits headlessly")
    build.add_argument("destination", help="mounted adjudication directory")
    build.add_argument("outputDir", help="mounted output directory for the splits")
    addKeyOptions(build)

    status = subparsers.add_parser("status", help="content-free counts from the index")
    status.add_argument("destination", help="adjudication directory")
    return parser


def _waitForInterrupt() -> None:
    try:
        while True:
            time.sleep(3600)
    except KeyboardInterrupt:
        return


def _serve(
    args: argparse.Namespace,
    provider: KeyProvider,
    mountOptions: Mapping[str, object],
    serveHook: Callable[[AdjudicationServer], None] | None,
    stdout: TextIO,
) -> dict[str, object]:
    store = AdjudicationStore(args.destination, provider, **mountOptions)
    store.load()
    try:
        outputRoot = (
            Path(args.output)
            if args.output is not None
            else store.destination / "splits"
        )

        def buildSplits() -> object:
            stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
            return store.buildSplits(outputRoot / stamp)

        server = AdjudicationServer(
            store, port=args.port, order=args.order, buildSplits=buildSplits
        )
        server.start()
        try:
            counts = store.counts()
            json.dump(
                {
                    "status": "serving",
                    "url": server.url,
                    "port": server.port,
                    "order": args.order,
                    "candidateCount": counts["candidateCount"],
                    "decidedCount": counts["decidedCount"],
                    "outputRoot": str(outputRoot),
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
        final = store.counts()
        return {
            "status": "stopped",
            "candidateCount": final["candidateCount"],
            "decidedCount": final["decidedCount"],
            "approvedCount": final["approvedCount"],
            "rejectedCount": final["rejectedCount"],
            "undecidedCount": final["undecidedCount"],
            "labelCounts": final["labelCounts"],
            "requestErrorCount": server.errorCount,
        }
    finally:
        store.close()


def main(
    argv: Sequence[str] | None = None,
    *,
    keyProvider: KeyProvider | None = None,
    proposer: ModelProposer | None = None,
    storageMountPath: Path | str | None = None,
    mountValidator: Callable[[Path], bool] | None = None,
    serveHook: Callable[[AdjudicationServer], None] | None = None,
    stdout: TextIO = sys.stdout,
    stderr: TextIO = sys.stderr,
) -> int:
    args = _parser().parse_args(argv)
    result: Mapping[str, object]
    try:
        mountOptions: dict[str, object] = {}
        if storageMountPath is not None:
            mountOptions["storageMountPath"] = storageMountPath
        elif getattr(args, "storageMount", None):
            mountOptions["storageMountPath"] = Path(args.storageMount)
        if mountValidator is not None:
            mountOptions["mountValidator"] = mountValidator
        if args.command == "status":
            result = readIndexCounts(args.destination)
        else:
            if keyProvider is not None:
                provider: KeyProvider = keyProvider
            elif args.keyFile:
                provider = FileKeyProvider(args.keyFile)
            else:
                provider = KeychainKeyProvider(
                    service=args.keychain_service, account=args.keychain_account
                )
            if args.command == "export":
                selectedProposer = proposer
                ownedProposer: LocalModelProposer | None = None
                if selectedProposer is None and not args.no_model:
                    ownedProposer = LocalModelProposer(
                        url=args.ollama_url, model=args.model
                    )
                    selectedProposer = ownedProposer
                try:
                    result = exportCandidates(
                        args.databasePath,
                        args.destination,
                        provider,
                        proposer=selectedProposer,
                        resume=args.resume,
                        **mountOptions,
                    ).toDict()
                finally:
                    if ownedProposer is not None:
                        ownedProposer.close()
            elif args.command == "build":
                result = buildAdjudicatedSplits(
                    args.destination, provider, args.outputDir, **mountOptions
                ).toDict()
            else:
                result = _serve(args, provider, mountOptions, serveHook, stdout)
    except (
        AdjudicationStorageError,
        TrainingDataStorageError,
        StorageUnavailableError,
        KeyUnavailableError,
        OSError,
    ):
        errorCode = "storage_error"
    except (AdjudicationError, TrainingDataError, JournalError, TypeError, ValueError):
        errorCode = "input_error"
    except Exception:  # noqa: BLE001 - never expose candidate text or key details
        errorCode = "internal_error"

    if "errorCode" in locals():
        json.dump(
            {"error": errorCode, "status": "error"},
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
    "CANDIDATES_JOURNAL_NAME",
    "AdjudicationServer",
    "buildQueue",
    "main",
]


if __name__ == "__main__":
    raise SystemExit(main())
