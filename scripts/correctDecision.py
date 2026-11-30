#!/usr/bin/env python3
"""Correct an outdated decision in the Hindsight memory bank.

An AI agent on this machine runs this command when the owner changes or
resolves a decision. Recall ranks facts by text match and gives age almost no
weight. An old statement stays in the results until its facts are marked
invalid::

    .venv/bin/python scripts/correctDecision.py find QUESTION [--term TEXT]...
        [--json] [--bank ID]
    .venv/bin/python scripts/correctDecision.py apply --invalidate ID...
        --reason TEXT --current TEXT --slug SLUG [--when TIME]
        [--check QUESTION] [--preview] [--bank ID]
    .venv/bin/python scripts/correctDecision.py revert ID... [--bank ID]
    .venv/bin/python scripts/correctDecision.py log [--last N]

The agent that runs the command decides which facts carry the outdated
claim. The command calls no language model.

1. ``find`` sends one recall for the question with all three fact types, and
   for each ``--term`` it lists the valid and the invalidated units whose
   text holds the term. It prints one line per unit: short id, type, date,
   state, and the text cut to ``TEXT_WIDTH`` characters. An observation line
   also has the short ids of its source facts. ``--json`` prints full ids
   and full text.
2. ``apply`` resolves each id first. An id is a full id or its first 8
   characters. An id that matches no unit or more than one unit stops the
   command before any write. So does an observation: the server lets a
   client change world and experience facts only, and the message gives the
   source facts of the observation.
3. ``apply --preview`` sends no write. It prints the whole text of each fact
   it would invalidate and the facts that the server would extract from
   ``--current`` (``POST .../memories/dry-run-extract``).
4. ``apply`` marks each fact invalid (``PATCH .../memories/{id}``). It skips
   a fact that is already invalidated. It then retains ``--current`` as the
   document ``correction:<slug>`` with ``update_mode`` ``replace``: a later
   ``apply`` with the same slug replaces that document. It stops with status
   1 when the server extracted no fact from ``--current``. The server deletes
   each observation that it built from an invalidated fact and consolidates
   again. The command polls ``GET .../stats`` until ``pending_consolidation``
   is 0. With ``--check`` it then prints the top results of that question
   from the recall in use (``RECALL_IN_USE``).
5. ``revert`` sets facts back to valid. The server builds the observations
   of those facts again; their ids and their number can differ from before.
6. The command sends one write at a time. It waits ``WRITE_WAIT_SECONDS``
   before each write, and it sends a write again after HTTP 500 until the
   write has had ``WRITE_ATTEMPTS`` attempts. The server runs background
   jobs after each change. A write that arrives during those jobs can lose a
   database deadlock, and the server then answers HTTP 500.
7. Each write adds one JSON line to ``<stateDirectory>/corrections.jsonl``.
   The line holds ids, states, and the reason. It holds no fact text and no
   ``--current`` text. ``log`` prints the last lines.

The base URL, the API key file, the bank, and the state directory come from
the settings of ``memoryOs.timerCapture`` (``~/.config/memoryCapture/config.toml``).
The command reads the key file for each request. The key goes into the
``Authorization`` header only.

Request shapes: checked on 2026-11-15 against ``/openapi.json`` of the
Hindsight HTTP API 1.2.1 (operations ``recall_memories``, ``list_memories``,
``get_memory``, ``update_memory``, ``retain_memories``,
``dry_run_extract_memories``, ``get_document``, ``get_agent_stats``).

Exit status: 0 when the command completes. 1 when a request fails, the
retain gives no fact, or consolidation does not finish in
``CONSOLIDATION_LIMIT_SECONDS``. 2 when the arguments, the ids, the settings,
or the log file cannot be used.
"""

from __future__ import annotations

import argparse
import http.client
import json
import os
import re
import socket
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Final, TextIO
from urllib.parse import quote, urlencode

REPOSITORY: Final = Path(__file__).resolve().parents[1]
LOG_FILE_NAME: Final = "corrections.jsonl"
# A synchronous retain waits for fact extraction on the memory host.
REQUEST_TIMEOUT_SECONDS: Final = 300.0
STATES: Final = ("valid", "invalidated")
# The recall in use: RECALL_SETTINGS in workers/recallConnector/src/recall.ts.
RECALL_IN_USE: Final[dict[str, Any]] = {
    "budget": "low",
    "max_tokens": 800,
    "types": ["world", "observation"],
}
# `find` searches as the recall in use does, adds experience facts, and reads
# more of the ranking.
FIND_RECALL: Final[dict[str, Any]] = {
    "budget": "low",
    "max_tokens": 4096,
    "types": ["world", "experience", "observation"],
}
CHECK_TOP: Final = 5
TEXT_WIDTH: Final = 160
# Units per list request. Not Final: a test sets a small page.
LIST_PAGE = 1000
SHORT_ID_LENGTH: Final = 8
WRITE_WAIT_SECONDS: Final = 20
WRITE_ATTEMPTS: Final = 5
POLL_SECONDS: Final = 5
CONSOLIDATION_LIMIT_SECONDS: Final = 600
RETAIN_CONTEXT: Final = "Correction approved by the owner. It replaces outdated facts."
_SLUG: Final = re.compile(r"[a-z][A-Za-z0-9]*")

Call = Callable[[str, str, Mapping[str, Any] | None], Any]
Sleep = Callable[[float], object]
Say = Callable[[str], None]


class ServerError(Exception):
    """A request got no usable answer. ``status`` is the HTTP status, if any."""

    def __init__(self, status: int | None, message: str) -> None:
        super().__init__(message)
        self.status = status


class UsageError(Exception):
    """The arguments, the ids, or the settings cannot be used."""


@dataclass(frozen=True, slots=True)
class Unit:
    """One memory unit: a world fact, an experience fact, or an observation."""

    id: str
    type: str | None
    date: str | None
    state: str
    text: str
    sources: tuple[str, ...] = ()
    invalidationReason: str | None = None


# --- Requests -----------------------------------------------------------------


def httpCall(baseUrl: str, apiKeyFile: Path) -> Call:
    """Return the function that sends one JSON request to the server."""

    def call(method: str, path: str, body: Mapping[str, Any] | None) -> Any:
        try:
            apiKey = apiKeyFile.read_text(encoding="utf-8").strip()
        except OSError as error:
            raise ServerError(
                None, f"api key file unreadable: {type(error).__name__}"
            ) from error
        request = urllib.request.Request(
            baseUrl.rstrip("/") + path,
            data=None if body is None else json.dumps(body).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {apiKey}",
                "Content-Type": "application/json",
            },
            method=method,
        )
        try:
            with urllib.request.urlopen(
                request, timeout=REQUEST_TIMEOUT_SECONDS
            ) as response:
                return json.load(response)
        except urllib.error.HTTPError as error:
            raise ServerError(
                error.code,
                f"{method} {path} got HTTP {error.code}{_detail(error, apiKey)}",
            ) from error
        except (OSError, ValueError, http.client.HTTPException) as error:
            raise ServerError(
                None, f"{method} {path} failed: {type(error).__name__}"
            ) from error

    return call


def _detail(error: urllib.error.HTTPError, apiKey: str) -> str:
    """The reason the server gave for an HTTP error, without the key."""
    try:
        detail = json.loads(error.read()).get("detail")
    except (OSError, ValueError, AttributeError):
        return ""
    if detail is None:
        return ""
    return ": " + str(detail).replace(apiKey, "[REDACTED]")[:200]


def _bankPath(bank: str, rest: str) -> str:
    return f"/v1/default/banks/{quote(bank, safe='')}/{rest}"


def _documentPath(bank: str, documentId: str) -> str:
    return _bankPath(bank, f"documents/{quote(documentId, safe='')}")


def _day(item: Mapping[str, Any]) -> str | None:
    """The day a fact was said or written, or the day its event started."""
    value = item.get("mentioned_at") or item.get("occurred_start")
    return value[:10] if isinstance(value, str) else None


def listUnits(call: Call, bank: str, state: str, term: str | None = None) -> list[Unit]:
    """Read every page of the units in ``state``; ``term`` filters by text."""
    units: list[Unit] = []
    while True:
        query: dict[str, Any] = {
            "state": state,
            "limit": LIST_PAGE,
            "offset": len(units),
        }
        if term is not None:
            query["q"] = term
        reply = call("GET", _bankPath(bank, f"memories/list?{urlencode(query)}"), None)
        items = reply["items"]
        units.extend(
            Unit(
                id=item["id"],
                type=item.get("fact_type"),
                date=_day(item),
                state=item.get("state", state),
                text=item.get("text", ""),
                sources=tuple(item.get("source_memory_ids") or ()),
                invalidationReason=item.get("invalidation_reason"),
            )
            for item in items
        )
        if not items or len(units) >= reply["total"]:
            return units


def findUnits(call: Call, bank: str, question: str, terms: Sequence[str]) -> list[Unit]:
    """Step 1: the recall results, then the units that only a term found."""
    reply = call(
        "POST", _bankPath(bank, "memories/recall"), {"query": question, **FIND_RECALL}
    )
    units: dict[str, Unit] = {}
    for item in reply["results"]:
        sources: tuple[str, ...] = ()
        if item.get("type") == "observation":
            # A recall result has no source ids unless the request asks for
            # the source facts as a whole.
            detail = call("GET", _bankPath(bank, f"memories/{item['id']}"), None)
            sources = tuple(detail.get("source_memory_ids") or ())
        units.setdefault(
            item["id"],
            Unit(
                id=item["id"],
                type=item.get("type"),
                date=_day(item),
                state="valid",
                text=item.get("text", ""),
                sources=sources,
            ),
        )
    for term in terms:
        for state in STATES:
            for unit in listUnits(call, bank, state, term):
                units.setdefault(unit.id, unit)
    return list(units.values())


def resolveUnits(call: Call, bank: str, given: Sequence[str]) -> list[Unit]:
    """Step 2: the one unit for each given id, in the given order.

    Raises ``UsageError`` when an id is shorter than 8 characters, matches no
    unit, or matches more than one unit.
    """
    short = [value for value in given if len(value) < SHORT_ID_LENGTH]
    if short:
        raise UsageError(
            f"an id needs its first {SHORT_ID_LENGTH} characters or more:"
            f" {' '.join(short)}"
        )
    units = [unit for state in STATES for unit in listUnits(call, bank, state)]
    resolved: dict[str, Unit] = {}
    problems: list[str] = []
    for value in given:
        matches = [unit for unit in units if unit.id.startswith(value.lower())]
        if not matches:
            problems.append(f"no unit has the id {value}")
        elif len(matches) > 1:
            ids = " ".join(unit.id for unit in matches)
            problems.append(f"{value} matches {len(matches)} units: {ids}")
        else:
            resolved.setdefault(matches[0].id, matches[0])
    if problems:
        raise UsageError("; ".join(problems))
    return list(resolved.values())


def factsOnly(units: Sequence[Unit]) -> Sequence[Unit]:
    """Step 2: raise ``UsageError`` when a unit is an observation."""
    problems = [
        f"{_short(unit.id)} is an observation and the server changes facts only;"
        f" give its source facts: {' '.join(_short(source) for source in unit.sources)}"
        for unit in units
        if unit.type == "observation"
    ]
    if problems:
        raise UsageError("; ".join(problems))
    return units


def sendWrite(
    call: Call, sleep: Sleep, method: str, path: str, body: Mapping[str, Any]
) -> tuple[Any, int]:
    """Step 6: send one write; return the reply and the number of attempts."""
    attempt = 0
    while True:
        attempt += 1
        sleep(WRITE_WAIT_SECONDS)
        try:
            return call(method, path, body), attempt
        except ServerError as error:
            if error.status != 500 or attempt == WRITE_ATTEMPTS:
                raise


def setState(
    call: Call, sleep: Sleep, bank: str, unit: Unit, state: str, reason: str | None
) -> int:
    """Set the state of one fact; return the number of attempts."""
    body = {"state": state} if reason is None else {"state": state, "reason": reason}
    reply, attempts = sendWrite(
        call, sleep, "PATCH", _bankPath(bank, f"memories/{unit.id}"), body
    )
    if not isinstance(reply, Mapping) or reply.get("state") != state:
        raise ServerError(
            None, f"the server did not confirm the state {state} of {_short(unit.id)}"
        )
    return attempts


def waitForConsolidation(call: Call, sleep: Sleep, bank: str) -> int:
    """Poll the stats until no fact waits; return the seconds waited."""
    waited = 0
    while True:
        # Without `refresh` the server can answer from its cache.
        stats = call("GET", _bankPath(bank, "stats?refresh=true"), None)
        pending = stats.get("pending_consolidation")
        if pending == 0:
            return waited
        if waited >= CONSOLIDATION_LIMIT_SECONDS:
            raise ServerError(
                None,
                f"consolidation is not done after {waited} s"
                f" (pending_consolidation {pending}); recall again later",
            )
        sleep(POLL_SECONDS)
        waited += POLL_SECONDS


# --- The log --------------------------------------------------------------------


def openLog(path: Path) -> None:
    """Make the log file, readable by the user only, before the first write."""
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    os.close(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600))


def appendLog(path: Path, bank: str, entry: Mapping[str, Any]) -> None:
    """Step 7: append one JSON line with the time and the bank."""
    line = {
        **entry,
        "at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "bank": bank,
    }
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    with os.fdopen(descriptor, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(line, ensure_ascii=False) + "\n")


def showLog(path: Path, last: int, say: Say) -> None:
    lines = path.read_text(encoding="utf-8").splitlines() if path.exists() else []
    if not lines:
        say("no correction in the log")
    for line in lines[-last:]:
        entry = json.loads(line)
        parts = [entry.get("at"), entry.get("bank"), entry.get("action")]
        if "memoryId" in entry:
            parts += [
                _short(entry["memoryId"]),
                entry.get("type"),
                f"{entry.get('stateBefore')}->{entry.get('stateAfter')}",
            ]
        else:
            parts.append(entry.get("documentId"))
        reason = f" | {entry['reason']}" if entry.get("reason") else ""
        say(" ".join(str(part) for part in parts) + reason)


# --- Output ---------------------------------------------------------------------


def _short(unitId: str) -> str:
    return unitId[:SHORT_ID_LENGTH]


def _oneLine(text: str, *, cut: bool) -> str:
    line = " ".join(text.split())
    if cut and len(line) > TEXT_WIDTH:
        return line[: TEXT_WIDTH - 3] + "..."
    return line


def formatUnit(unit: Unit, *, cut: bool = True) -> str:
    sources = ""
    if unit.sources:
        sources = f"sources {' '.join(_short(source) for source in unit.sources)} "
    return (
        f"{_short(unit.id)} {unit.type or '-':<11} {unit.date or '-':<10}"
        f" {unit.state:<11} {sources}| {_oneLine(unit.text, cut=cut)}"
    )


def _attempts(count: int) -> str:
    return "" if count == 1 else f" after {count} attempts"


# --- The commands -----------------------------------------------------------------


def find(call: Call, bank: str, arguments: argparse.Namespace, say: Say) -> None:
    units = findUnits(call, bank, arguments.question, arguments.term)
    if arguments.json:
        say(
            json.dumps(
                [
                    {
                        "id": unit.id,
                        "type": unit.type,
                        "date": unit.date,
                        "state": unit.state,
                        "text": unit.text,
                        "sources": list(unit.sources),
                    }
                    for unit in units
                ],
                ensure_ascii=False,
                indent=1,
            )
        )
        return
    if not units:
        say("no unit found")
    for unit in units:
        say(formatUnit(unit))


def retainItem(current: str, slug: str, when: str | None) -> dict[str, Any]:
    """Build the retain item of the current decision.

    Raises ``UsageError`` for a slug that is not camelCase and for a time
    that is not ISO 8601 with a UTC offset.
    """
    if _SLUG.fullmatch(slug) is None:
        raise UsageError(f"--slug: {slug!r} is not camelCase, for example apiKeyChoice")
    if when is None:
        when = datetime.now(UTC).isoformat(timespec="seconds")
    else:
        try:
            hasOffset = datetime.fromisoformat(when).utcoffset() is not None
        except ValueError:
            hasOffset = False
        if not hasOffset:
            raise UsageError(
                f"--when: {when!r} is not an ISO 8601 time with a UTC offset,"
                " for example 2026-01-31T18:00:00Z"
            )
    host = re.sub(r"[^A-Za-z0-9._-]+", "-", socket.gethostname()).strip("-")
    return {
        "content": current,
        "timestamp": when,
        "context": RETAIN_CONTEXT,
        "document_id": f"correction:{slug}",
        "tags": ["correction", f"machine:{host or 'unknown'}"],
        "update_mode": "replace",
    }


def preview(
    call: Call, bank: str, units: Sequence[Unit], item: Mapping[str, Any], say: Say
) -> None:
    """Step 3: show what ``apply`` would change. Sends no write."""
    say(f"preview on bank {bank}: no write sent")
    for unit in units:
        if unit.state == "invalidated":
            say(f"would skip {_short(unit.id)}: already invalidated")
        else:
            say(f"would invalidate {formatUnit(unit, cut=False)}")
    documentId = item["document_id"]
    try:
        document = call("GET", _documentPath(bank, documentId), None)
    except ServerError as error:
        if error.status != 404:
            raise
    else:
        say(
            f"note: {documentId} exists with {document.get('memory_unit_count')}"
            " units; apply replaces it"
        )
    reply = call(
        "POST",
        _bankPath(bank, "memories/dry-run-extract"),
        {key: item[key] for key in ("content", "context", "timestamp")},
    )
    facts = reply.get("facts") or []
    say(f"would retain {documentId}, time {item['timestamp']}")
    say(f"dry-run extraction: {len(facts)} fact{'' if len(facts) == 1 else 's'}")
    for fact in facts:
        say(f"- {fact.get('fact_type')} | {_oneLine(fact.get('text', ''), cut=False)}")


def apply(
    call: Call,
    sleep: Sleep,
    bank: str,
    logPath: Path,
    arguments: argparse.Namespace,
    say: Say,
) -> None:
    """Steps 2 to 4 and 6 to 7."""
    item = retainItem(arguments.current, arguments.slug, arguments.when)
    units = factsOnly(resolveUnits(call, bank, arguments.invalidate))
    if arguments.preview:
        preview(call, bank, units, item, say)
        return
    openLog(logPath)
    for unit in units:
        if unit.state == "invalidated":
            say(f"skipped {_short(unit.id)}: already invalidated")
            continue
        attempts = setState(call, sleep, bank, unit, "invalidated", arguments.reason)
        appendLog(
            logPath,
            bank,
            {
                "action": "invalidate",
                "memoryId": unit.id,
                "type": unit.type,
                "stateBefore": unit.state,
                "stateAfter": "invalidated",
                "reason": arguments.reason,
                "undo": {"state": "valid"},
            },
        )
        say(f"invalidated {_short(unit.id)} {unit.type}{_attempts(attempts)}")
    reply, attempts = sendWrite(
        call,
        sleep,
        "POST",
        _bankPath(bank, "memories"),
        {"items": [item], "async": False},
    )
    if not isinstance(reply, Mapping) or reply.get("success") is not True:
        raise ServerError(None, "the server did not confirm the retain")
    appendLog(
        logPath,
        bank,
        {
            "action": "retain",
            "documentId": item["document_id"],
            "tags": item["tags"],
            "reason": arguments.reason,
            "result": reply,
        },
    )
    document = call("GET", _documentPath(bank, item["document_id"]), None)
    count = document.get("memory_unit_count")
    say(
        f"retained {item['document_id']} with {count} fact{'' if count == 1 else 's'}"
        f"{_attempts(attempts)}"
    )
    if not count:
        raise ServerError(
            None,
            "the server extracted no fact from --current; write it as plain"
            " statements, look at apply --preview, and run apply again",
        )
    say(f"consolidation done after {waitForConsolidation(call, sleep, bank)} s")
    if arguments.check is None:
        return
    reply = call(
        "POST",
        _bankPath(bank, "memories/recall"),
        {"query": arguments.check, **RECALL_IN_USE},
    )
    say(f"check: {arguments.check}")
    if not reply["results"]:
        say("no result")
    for rank, result in enumerate(reply["results"][:CHECK_TOP], 1):
        say(
            f"{rank} {_short(result['id'])} {result.get('type') or '-':<11}"
            f" {_day(result) or '-':<10} | {_oneLine(result.get('text', ''), cut=True)}"
        )


def revert(
    call: Call,
    sleep: Sleep,
    bank: str,
    logPath: Path,
    arguments: argparse.Namespace,
    say: Say,
) -> None:
    """Step 5."""
    units = resolveUnits(call, bank, arguments.ids)
    openLog(logPath)
    for unit in units:
        if unit.state == "valid":
            say(f"skipped {_short(unit.id)}: already valid")
            continue
        attempts = setState(call, sleep, bank, unit, "valid", None)
        appendLog(
            logPath,
            bank,
            {
                "action": "revert",
                "memoryId": unit.id,
                "type": unit.type,
                "stateBefore": unit.state,
                "stateAfter": "valid",
                "reason": None,
                "undo": {"state": unit.state, "reason": unit.invalidationReason},
            },
        )
        say(f"reverted {_short(unit.id)} {unit.type}{_attempts(attempts)}")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="correctDecision",
        description=(
            "Replace an outdated decision in the memory bank. Use it when the"
            " owner changes or resolves a decision."
        ),
        epilog=(
            "Procedure: 1. find the units that carry the outdated claim."
            " 2. apply --preview with the ids of the world and experience"
            " facts (for an observation, the ids of its source facts)."
            " 3. apply. Each write waits 20 s."
        ),
    )
    bank = argparse.ArgumentParser(add_help=False)
    bank.add_argument(
        "--bank",
        metavar="ID",
        help="use this bank in place of the bank in the settings",
    )
    commands = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")
    findParser = commands.add_parser(
        "find",
        parents=[bank],
        help="list the units that can carry the outdated claim",
        description=(
            "Print one line per unit: short id, type, date, state, and text."
            " An observation line also has the short ids of its source facts."
        ),
    )
    findParser.add_argument("question", help="the question that recall answers wrong")
    findParser.add_argument(
        "--term",
        action="append",
        default=[],
        metavar="TEXT",
        help="also list the units whose text holds TEXT; repeat for more terms",
    )
    findParser.add_argument(
        "--json", action="store_true", help="print full ids and full text as JSON"
    )
    applyParser = commands.add_parser(
        "apply",
        parents=[bank],
        help="mark facts invalid and store the current decision",
        description=(
            "Mark each fact invalid, retain the current decision as the document"
            " correction:<SLUG>, and wait for consolidation."
        ),
    )
    applyParser.add_argument(
        "--invalidate",
        nargs="+",
        required=True,
        metavar="ID",
        help="world or experience facts: full ids or their first 8 characters",
    )
    applyParser.add_argument(
        "--reason", required=True, metavar="TEXT", help="why the facts are outdated"
    )
    applyParser.add_argument(
        "--current",
        required=True,
        metavar="TEXT",
        help="the current decision in plain sentences, with who decided and when",
    )
    applyParser.add_argument(
        "--slug",
        required=True,
        help="camelCase name of the decision; the same slug replaces its document",
    )
    applyParser.add_argument(
        "--when",
        metavar="TIME",
        help="ISO 8601 time of the decision with a UTC offset (default: now)",
    )
    applyParser.add_argument(
        "--check",
        metavar="QUESTION",
        help="after consolidation, print the top 5 results of the recall in use",
    )
    applyParser.add_argument(
        "--preview",
        action="store_true",
        help="send no write: print the facts and the dry-run extraction",
    )
    revertParser = commands.add_parser(
        "revert", parents=[bank], help="set invalidated facts back to valid"
    )
    revertParser.add_argument(
        "ids", nargs="+", metavar="ID", help="full ids or their first 8 characters"
    )
    logParser = commands.add_parser("log", help="print the last corrections")
    logParser.add_argument(
        "--last", type=int, default=10, metavar="N", help="number of lines (default 10)"
    )
    return parser


def _captureConfig() -> Any:
    """Load the settings of ``memoryOs.timerCapture`` from this checkout."""
    if str(REPOSITORY) not in sys.path:
        sys.path.insert(0, str(REPOSITORY))
    from memoryOs import timerCapture

    return timerCapture.loadConfig(None)


def main(
    argv: Sequence[str] | None = None,
    *,
    stdout: TextIO | None = None,
    call: Call | None = None,
    sleep: Sleep = time.sleep,
    config: Any = None,
) -> int:
    arguments = _parser().parse_args(argv)
    output = stdout if stdout is not None else sys.stdout

    def say(line: str) -> None:
        print(line, file=output, flush=True)

    try:
        if config is None:
            config = _captureConfig()
        logPath = config.stateDirectory / LOG_FILE_NAME
        if arguments.command == "log":
            if arguments.last < 1:
                raise UsageError("--last: must be 1 or more")
            showLog(logPath, arguments.last, say)
            return 0
        bank = arguments.bank or config.hindsightBankId
        if bank is None or (
            call is None
            and (config.hindsightBaseUrl is None or config.hindsightApiKeyFile is None)
        ):
            raise UsageError(
                "config: [hindsight] needs baseUrl, bankId, and apiKeyFile"
            )
        if call is None:
            call = httpCall(config.hindsightBaseUrl, config.hindsightApiKeyFile)
        if arguments.command == "find":
            find(call, bank, arguments, say)
        elif arguments.command == "apply":
            apply(call, sleep, bank, logPath, arguments, say)
        else:
            revert(call, sleep, bank, logPath, arguments, say)
    except (UsageError, OSError, ValueError, TypeError) as error:
        print(f"correctDecision: {error}", file=sys.stderr)
        return 2
    except ServerError as error:
        print(f"correctDecision: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
