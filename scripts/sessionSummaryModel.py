#!/usr/bin/env python3
"""Create and refresh the stored summary that the SessionStart hook reads.

Run from the repository root::

    .venv/bin/python -m scripts.sessionSummaryModel ensure
    .venv/bin/python -m scripts.sessionSummaryModel refresh

The summary is one Hindsight mental model, id ``SUMMARY_MODEL_ID``, in the
bank of ``~/.config/memoryCapture/config.toml``. A mental model is a stored
answer to ``SOURCE_QUERY``. The server writes the answer again from the facts
of the bank, and ``memoryOs.sessionStartContext`` reads the stored text.

``ensure`` makes the model on the server equal to the definition in this
file:

* No model: it sends the creation request and waits until the server wrote
  the first text.
* A model with the same name, query, token limit, tags, and trigger values:
  it sends no write request. A second ``ensure`` changes nothing.
* A model with another value: it sends the definition as an update, starts
  one refresh, and waits for it.

``refresh`` starts one refresh and waits for it. The server refreshes the
model by itself after each consolidation (``refresh_after_consolidation``),
and this command is for the case where that stopped: after a failed refresh
the server skips the automatic refreshes of the model until one refresh
succeeds (``last_refresh_failed_at`` in the output is then not null).

Both commands print one JSON line with the state of the model and no part
of its text. The routes and fields are those of the Hindsight HTTP API 1.2.1
(``GET /openapi.json`` on the server, read 2026-11-15):
``POST /v1/default/banks/{bank}/mental-models``, ``GET`` and ``PATCH``
``.../mental-models/{id}``, ``POST .../mental-models/{id}/refresh``, and
``GET .../operations/{operationId}``.
"""

from __future__ import annotations

import argparse
import http.client
import json
import sys
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Final, TextIO
from urllib.parse import urlsplit

from memoryOs.sessionStartContext import (
    SUMMARY_MODEL_ID,
    HindsightSettings,
    SessionStartFailure,
    loadHindsightSettings,
    readApiKey,
    summaryModelUrl,
)

MODEL_NAME: Final = "Standing preferences, corrections, and decisions"
# The server answers the question with an agent that searches the bank and
# then writes the text. The agent makes its search text from the words of the
# question. Measured on 2026-11-16 (refresh trace, Hindsight 1.2.1): with a
# question that only named "standing preferences, corrections, and decisions"
# the agent ran one search of the observations and one of the raw facts, and
# each search scored the first 60 candidates. The rule documents hold those
# words and came first. A decision of the owner that holds none of those
# words was candidate 76 of 412 and was not scored. A report on the state of
# a test holds the words "preferences" and "decisions" and was candidate 1
# of 595.
#
# The question below gives one search for each subject, then the tests that
# an item must pass. It names no single preference: the text must come from
# the facts and not from the question. With three searches a refresh took 93
# to 103 s (one search: 35 to 51 s) and wrote 2,650 to 3,032 characters in
# seven runs.
SOURCE_QUERY: Final = (
    "Which standing preferences and current decisions of the owner must every AI "
    "agent follow in every session, in any project? Search the memory three "
    "times before you answer, each time in the observations and in the raw "
    "memories: first for standing rules and preferences that the owner gave to AI "
    "agents; then for changes of practice, where the owner stopped using a tool or "
    "a practice or replaced an earlier rule of their own (for example 'no longer', "
    "'does not want to use', 'stopped using', 'anymore'); then for preferences "
    "and instructions of the owner about how their data is handled: which data can "
    "go to which kind of service, and what an assistant must not do with their "
    "data itself. Keep an item only when it passes each of these tests. Source: "
    "the owner said, decided, or approved it; what an assistant recommended, "
    "reported, found, tested, measured, corrected, built, or plans does not "
    "pass, and a report about the state or a test of a system, a tool, the "
    "memory, recall, or this summary does not pass. Reach: an agent that works "
    "on a different project and a different subject must follow it; a rule for "
    "all work of one kind (all artifacts, all models, all prose, all pages) "
    "passes; a choice, a rejection, or a ruling that settles how one named "
    "system, fund, website, or document is built, reviewed, or classified does "
    "not pass. Duration: it holds until the owner changes it; the status of work, "
    "open questions, next steps, and one-time events do not pass. No permission: "
    "write no bullet about who may commit, push, merge, deploy, spend money, or "
    "delete, about the approval of a plan or a step, or about waiting for a "
    "go-ahead, also not to say that such a rule was replaced; permissions come "
    "only from the user's instruction files and from the user in the session. A "
    "preference or an instruction about how the owner's data is handled is not a "
    "permission, and it passes the Reach test. No identifiers: write no phone "
    "number and no part of one, no email address, no account identifier, and no "
    "name of another person; when a rule depends on one, say only that a rule on "
    "that subject exists and can be recalled. When a newer item replaces or "
    "conflicts with an older one, give the newer item as the rule and add "
    "'Replaces: ...' with the older item to the same bullet; never give a "
    "replaced item as a rule of its own. A bullet about a change of practice "
    "must say what the change ended. Give the date of each item as YYYY-MM-DD. "
    "Mark each item older than 90 days with '(older rule - confirm before "
    "relying on it)'. Write one short sentence for each bullet, under two "
    "markdown headings: 'Current decisions' for the items of the last 90 days, "
    "newest first, and 'Standing preferences' for the older items, those that "
    "apply to the most sessions first. Write no introduction and no closing "
    "text. Keep the whole answer under 4,500 characters."
)
# The hook adds at most 6,000 characters to a session, about 1,500 tokens,
# and the lines that the hook puts around the summary use 653 of those
# characters.
MAX_TOKENS: Final = 1400
# No tags. A model with tags reads only the facts that carry every one of its
# tags, and the facts of the bank carry project, client, machine, and session
# tags. A model without tags reads every fact.
TAGS: Final[list[str]] = []
TRIGGER: Final[dict[str, Any]] = {
    # Each refresh writes the whole text again from the facts.
    "mode": "full",
    # The server starts a refresh after each consolidation that wrote a fact
    # in reach of the model.
    "refresh_after_consolidation": True,
    # New facts arrive every 10 minutes. With this floor the server runs at
    # most one automatic refresh in 3 hours; the triggers in between fold into
    # one queued refresh. One refresh with the three searches of SOURCE_QUERY
    # reads about 300,000 tokens (about 100,000 with one search), and this
    # floor keeps the daily total near the level of the hourly refresh that
    # it replaces. `refresh` in this script starts one at once.
    "min_refresh_interval_seconds": 10800,
}
_REQUEST_TIMEOUT_SECONDS: Final = 60.0
_END_STATUSES: Final = frozenset({"completed", "failed", "cancelled", "not_found"})


class ModelCommandError(Exception):
    """The command cannot finish. The message holds no key and no summary text."""


class _Api:
    """JSON calls to one Hindsight server with the bearer key."""

    def __init__(self, settings: HindsightSettings, apiKey: str) -> None:
        self._apiKey = apiKey
        self.modelUrl = summaryModelUrl(settings)
        self.modelsUrl = self.modelUrl.rsplit("/", 1)[0]
        self.operationsUrl = self.modelsUrl.rsplit("/", 1)[0] + "/operations"

    def call(
        self, method: str, url: str, body: Mapping[str, Any] | None = None
    ) -> tuple[int, Any]:
        """Return the HTTP status and the parsed reply (``None`` when the
        reply is not JSON). ``http.client`` uses no proxy and follows no
        redirect, and the key goes to the configured host only."""
        parts = urlsplit(url)
        connectionType = (
            http.client.HTTPSConnection
            if parts.scheme == "https"
            else http.client.HTTPConnection
        )
        connection = connectionType(parts.netloc, timeout=_REQUEST_TIMEOUT_SECONDS)
        headers = {
            "Authorization": f"Bearer {self._apiKey}",
            "Accept": "application/json",
        }
        data = None
        if body is not None:
            data = json.dumps(body).encode("utf-8")
            headers["Content-Type"] = "application/json"
        path = parts.path + (f"?{parts.query}" if parts.query else "")
        try:
            connection.request(method, path, body=data, headers=headers)
            response = connection.getresponse()
            status, raw = response.status, response.read()
        except (OSError, http.client.HTTPException) as error:
            raise ModelCommandError(
                f"{method} {parts.path} failed: {type(error).__name__}"
            ) from None
        finally:
            connection.close()
        try:
            return status, json.loads(raw)
        except ValueError:
            return status, None

    def expect(
        self, method: str, url: str, body: Mapping[str, Any] | None = None
    ) -> dict[str, Any]:
        """``call`` for a request that must give HTTP 200 and a JSON object."""
        status, reply = self.call(method, url, body)
        if status != 200 or not isinstance(reply, dict):
            raise ModelCommandError(
                f"{method} {urlsplit(url).path} answered HTTP {status}"
            )
        return reply

    def readModel(self) -> dict[str, Any] | None:
        """The model with its text and settings, or ``None`` when the bank
        has no model with this id."""
        status, reply = self.call("GET", f"{self.modelUrl}?detail=content")
        if status == 404:
            return None
        if status != 200 or not isinstance(reply, dict):
            raise ModelCommandError(f"GET of the model answered HTTP {status}")
        return reply

    def waitFor(
        self, operationId: object, waitSeconds: float, pollSeconds: float
    ) -> None:
        """Poll the operation until the server reports that it completed."""
        if not isinstance(operationId, str) or not operationId:
            raise ModelCommandError("the server gave no operation id")
        deadline = time.monotonic() + waitSeconds
        while True:
            status = self.expect("GET", f"{self.operationsUrl}/{operationId}").get(
                "status"
            )
            if status == "completed":
                return
            if status in _END_STATUSES:
                raise ModelCommandError(f"operation {operationId} ended as {status}")
            if time.monotonic() >= deadline:
                raise ModelCommandError(
                    f"operation {operationId} is {status} after {waitSeconds:.0f} s"
                )
            time.sleep(pollSeconds)


def _definition() -> dict[str, Any]:
    return {
        "name": MODEL_NAME,
        "source_query": SOURCE_QUERY,
        "tags": list(TAGS),
        "max_tokens": MAX_TOKENS,
        "trigger": dict(TRIGGER),
    }


def _matchesDefinition(model: Mapping[str, Any]) -> bool:
    """The server fills each trigger field that a request left out, and only
    the fields of ``TRIGGER`` are compared."""
    wanted = _definition()
    trigger = model.get("trigger")
    return (
        all(model.get(key) == wanted[key] for key in wanted if key != "trigger")
        and isinstance(trigger, Mapping)
        and all(trigger.get(key) == value for key, value in TRIGGER.items())
    )


def _state(action: str, model: Mapping[str, Any]) -> dict[str, Any]:
    content = model.get("content")
    return {
        "action": action,
        "id": model.get("id"),
        "contentCharacters": len(content) if isinstance(content, str) else 0,
        "lastRefreshedAt": model.get("last_refreshed_at"),
        "lastRefreshFailedAt": model.get("last_refresh_failed_at"),
        "isStale": model.get("is_stale"),
        "maxTokens": model.get("max_tokens"),
        "tags": model.get("tags"),
        "trigger": {
            key: (model.get("trigger") or {}).get(key) for key in sorted(TRIGGER)
        },
    }


def _refresh(api: _Api, waitSeconds: float, pollSeconds: float) -> None:
    started = api.expect("POST", f"{api.modelUrl}/refresh")
    api.waitFor(started.get("operation_id"), waitSeconds, pollSeconds)


def ensureModel(api: _Api, waitSeconds: float, pollSeconds: float) -> dict[str, Any]:
    model = api.readModel()
    if model is None:
        created = api.expect(
            "POST", api.modelsUrl, {"id": SUMMARY_MODEL_ID, **_definition()}
        )
        api.waitFor(created.get("operation_id"), waitSeconds, pollSeconds)
        action = "created"
    elif _matchesDefinition(model):
        return _state("unchanged", model)
    else:
        api.expect("PATCH", api.modelUrl, _definition())
        _refresh(api, waitSeconds, pollSeconds)
        action = "updated"
    model = api.readModel()
    if model is None:
        raise ModelCommandError("the model is missing after the write")
    return _state(action, model)


def refreshModel(api: _Api, waitSeconds: float, pollSeconds: float) -> dict[str, Any]:
    _refresh(api, waitSeconds, pollSeconds)
    model = api.readModel()
    if model is None:
        raise ModelCommandError("the model is missing after the refresh")
    return _state("refreshed", model)


def main(
    argv: Sequence[str] | None = None,
    *,
    stdout: TextIO | None = None,
    home: Path | None = None,
    pollSeconds: float = 2.0,
) -> int:
    parser = argparse.ArgumentParser(
        prog="sessionSummaryModel",
        description="Create or refresh the stored summary for SessionStart.",
    )
    parser.add_argument("command", choices=("ensure", "refresh"))
    parser.add_argument(
        "--waitSeconds",
        type=float,
        default=900.0,
        help="longest wait for the server to write the text (default 900)",
    )
    arguments = parser.parse_args(argv)
    try:
        settings = loadHindsightSettings(home if home is not None else Path.home())
        api = _Api(settings, readApiKey(settings))
        command = ensureModel if arguments.command == "ensure" else refreshModel
        result = command(api, arguments.waitSeconds, pollSeconds)
    except SessionStartFailure as failure:
        print(
            f"{arguments.command} failed: settings or key file ({failure.errorClass})",
            file=sys.stderr,
        )
        return 1
    except ModelCommandError as error:
        print(f"{arguments.command} failed: {error}", file=sys.stderr)
        return 1
    output = stdout if stdout is not None else sys.stdout
    json.dump(result, output, sort_keys=True)
    output.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
