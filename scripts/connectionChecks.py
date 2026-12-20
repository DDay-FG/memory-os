#!/usr/bin/env python3
"""Checks that an agent runs to prove its connection to the memory service.

Each check prints one line, ``PASS <id> <detail>`` or ``FAIL <id> <detail>``.
The exit status is 0 only when every check passed. No check uses a language
model to judge a result, and no check writes to the production bank.

    payload <payloads.jsonl> --client NAME [--forbid TEXT]...
        Offline. Validates the dry-run outbox of a capture reader against the
        payload contract of ``memoryOs/timerCapture.py``.
    server
        Health, refusal without a key, and the shape of a recall answer.
    roundTrip --client NAME [--bank ID]
        Retains one invented document in the scratch bank, sends it a second
        time, and deletes it. Proves tags, a stable document id, and deletion.
    summary
        Runs the session-start hook and checks the text it gives to a session.

See docs/connectAnAgent.md for the order of work.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Iterator, Mapping, Sequence
from datetime import datetime
from pathlib import Path
from typing import Any, Final
from urllib.parse import quote

from memoryOs.timerCapture import MAX_PAYLOAD_BYTES, ROLE_NAMES, loadConfig

SCRATCH_BANK: Final = "recallChecksScratch"
TAG_FORM: Final = re.compile(r"[a-z]+:[A-Za-z0-9._-]+")
# Text that a reader must remove or rewrite before it sends a turn.
RAW_MARKERS: Final = ("<system-reminder>", "<pasted_content", "</pasted_content")
Result = tuple[bool, str, str]


def _isoTime(value: object) -> datetime | None:
    if not isinstance(value, str):
        return None
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError:
        return None
    return parsed if parsed.tzinfo is not None else None


def checkPayloads(
    lines: Sequence[str], client: str, forbidden: Sequence[str]
) -> Iterator[Result]:
    """Yield one result for each rule of the payload contract."""
    payloads: list[Mapping[str, Any]] = []
    for number, line in enumerate(lines, 1):
        try:
            value = json.loads(line)
        except json.JSONDecodeError:
            yield False, "P1", f"line {number} is not JSON"
            return
        if not isinstance(value, dict) or not {
            "sessionId",
            "documentId",
            "tags",
            "turns",
        } <= set(value):
            yield (
                False,
                "P1",
                f"line {number} lacks sessionId, documentId, tags, or turns",
            )
            return
        payloads.append(value)
    yield bool(payloads), "P1", f"{len(payloads)} payloads, each with the four keys"
    if not payloads:
        return

    ids = [str(p["documentId"]) for p in payloads]
    badIds = [
        n
        for n, p in enumerate(payloads, 1)
        if not str(p["documentId"]).startswith(f"{p['sessionId']}:")
        or str(p["documentId"]).endswith(":")
    ]
    yield (
        not badIds and len(set(ids)) == len(ids),
        "P2",
        "documentId is <sessionId>:<firstTurnId> and unique"
        if not badIds and len(set(ids)) == len(ids)
        else f"bad or repeated documentId in payloads {badIds or 'with equal ids'}",
    )

    badTags = []
    for n, p in enumerate(payloads, 1):
        tags = p["tags"]
        kinds = (
            [str(t).split(":", 1)[0] for t in tags] if isinstance(tags, list) else []
        )
        if (
            sorted(kinds) != ["client", "machine", "project", "session"]
            or f"client:{client}" not in tags
            or not all(TAG_FORM.fullmatch(str(t)) for t in tags)
        ):
            badTags.append(n)
    yield (
        not badTags,
        "P3",
        f"tags are client:{client}, machine, project, and session"
        if not badTags
        else f"wrong tags in payloads {badTags}",
    )

    badTurns = []
    for n, p in enumerate(payloads, 1):
        turns = p["turns"]
        times = (
            [_isoTime(t.get("timestamp")) for t in turns]
            if isinstance(turns, list) and turns
            else [None]
        )
        ordered = [stamp for stamp, turn in zip(times, turns or [])
                   if turn.get("role") != "agentSummary"]
        if (
            None in times
            or ordered != sorted(ordered)  # type: ignore[type-var]
            or any(t.get("role") not in ROLE_NAMES for t in turns)
            or any(
                not isinstance(t.get("text"), str) or not t["text"].strip()
                for t in turns
            )
        ):
            badTurns.append(n)
    yield (
        not badTurns,
        "P4",
        "each turn has a recognized role, offset time, and text; non-summary times are in order"
        if not badTurns
        else f"wrong turns in payloads {badTurns}",
    )

    text = [
        t["text"]
        for p in payloads
        for t in p["turns"]
        if isinstance(t.get("text"), str)
    ]
    raw = sorted({m for m in RAW_MARKERS for t in text if m in t})
    yield (
        not raw,
        "P5",
        "no raw reminder or paste tag in a turn"
        if not raw
        else f"raw markers left: {raw}",
    )

    leaked = sum(1 for f in forbidden for t in text if f in t)
    yield (
        leaked == 0,
        "P6",
        f"{len(forbidden)} forbidden strings absent"
        if leaked == 0
        else f"{leaked} turns hold a forbidden string",
    )

    big = [
        n
        for n, p in enumerate(payloads, 1)
        if sum(len(t["text"].encode()) for t in p["turns"]) > MAX_PAYLOAD_BYTES
    ]
    yield (
        not big,
        "P7",
        f"each payload is at most {MAX_PAYLOAD_BYTES} bytes of text"
        if not big
        else f"too large: {big}",
    )


class _Server:
    def __init__(self, bank: str | None = None) -> None:
        config = loadConfig(Path.home() / ".config/memoryCapture/config.toml")
        if config.hindsightBaseUrl is None or config.hindsightApiKeyFile is None:
            raise SystemExit(
                "config: no [hindsight] table in ~/.config/memoryCapture/config.toml"
            )
        self.root = config.hindsightBaseUrl.rstrip("/")
        self.bank = bank or config.hindsightBankId
        self._key = config.hindsightApiKeyFile.read_text().strip()

    def call(
        self, method: str, path: str, body: object = None, *, key: bool = True
    ) -> tuple[int, Any]:
        headers = {"Content-Type": "application/json"}
        if key:
            headers["Authorization"] = f"Bearer {self._key}"
        request = urllib.request.Request(
            self.root + path,
            data=None if body is None else json.dumps(body).encode(),
            method=method,
            headers=headers,
        )
        try:
            with urllib.request.urlopen(request, timeout=120) as response:
                raw = response.read()
                return response.status, json.loads(raw) if raw else None
        except urllib.error.HTTPError as error:
            return error.code, None

    def bankPath(self, tail: str) -> str:
        return f"/v1/default/banks/{quote(str(self.bank), safe='')}{tail}"


def checkServer(server: _Server) -> Iterator[Result]:
    status, _ = server.call("GET", "/health", key=False)
    yield status == 200, "S1", f"health gives {status}"
    recall = {
        "query": "connection check",
        "budget": "low",
        "max_tokens": 800,
        "types": ["world", "observation"],
    }
    status, _ = server.call(
        "POST", server.bankPath("/memories/recall"), recall, key=False
    )
    yield status in (401, 403), "S2", f"recall without a key gives {status}"
    started = time.monotonic()
    status, answer = server.call("POST", server.bankPath("/memories/recall"), recall)
    results = answer.get("results") if isinstance(answer, dict) else None
    shaped = isinstance(results, list) and all(
        isinstance(r.get("text"), str) and r.get("type") in ("world", "observation")
        for r in results
    )
    yield (
        status == 200 and shaped,
        "S3",
        (
            f"recall in the mode in use gives {status}, {len(results or [])} results, "
            f"types world and observation only, {time.monotonic() - started:.1f} s"
        ),
    )


def checkRoundTrip(server: _Server, client: str) -> Iterator[Result]:
    documentId = f"connectionCheck:{client}"
    tags = [
        f"client:{client}",
        "machine:connectionCheck",
        "project:connectionCheck",
        "session:connectionCheck",
    ]
    item = {
        "content": (
            f"User (2026-01-01T00:00:00Z): Connection check for client {client}. "
            "The owner of this bank prefers the placeholder color teal for connection checks."
        ),
        "timestamp": "2026-01-01T00:00:00Z",
        "context": "Connection check with invented text",
        "document_id": documentId,
        "tags": tags,
        "update_mode": "replace",
    }
    path = server.bankPath(f"/documents/{quote(documentId, safe='')}")

    def units() -> tuple[int, list[Mapping[str, Any]]]:
        status, listing = server.call(
            "GET",
            server.bankPath(
                f"/memories/list?limit=100&document_id={quote(documentId, safe='')}"
            ),
        )
        return status, (listing or {}).get("items", []) if isinstance(
            listing, dict
        ) else []

    status, _ = server.call(
        "POST", server.bankPath("/memories"), {"items": [item], "async": False}
    )
    yield status == 200, "R1", f"retain in bank {server.bank} gives {status}"
    _, first = units()
    tagged = bool(first) and all(set(tags) <= set(u.get("tags") or []) for u in first)
    yield tagged, "R2", f"{len(first)} stored units, each with the four tags"
    time.sleep(
        20
    )  # A write that arrives during the background work of the last one can get HTTP 500.
    status, _ = server.call(
        "POST", server.bankPath("/memories"), {"items": [item], "async": False}
    )
    documentStatus, _ = server.call("GET", path)
    yield (
        status == 200 and documentStatus == 200,
        "R3",
        f"second send of the same document gives {status}, and one document {documentId} exists",
    )
    time.sleep(20)
    status, _ = server.call("DELETE", path)
    _, left = units()
    yield (
        status == 200 and not left,
        "R4",
        f"delete gives {status}, {len(left)} units left",
    )


def checkSummary(outputFormat: str = "claude") -> Iterator[Result]:
    if outputFormat == "antigravity":
        hookInput = json.dumps(
            {
                "hookEventName": "SessionStart",
                "conversationId": "connectionCheck",
                "workspacePaths": [str(Path.home())],
            }
        )
        command = [
            sys.executable,
            "-I",
            "-m",
            "memoryOs.sessionStartContext",
            "--format",
            "antigravity",
        ]
    else:
        hookInput = json.dumps(
            {
                "hook_event_name": "SessionStart",
                "source": "startup",
                "session_id": "connectionCheck",
                "cwd": str(Path.home()),
            }
        )
        command = [sys.executable, "-I", "-m", "memoryOs.sessionStartContext"]
    started = time.monotonic()
    run = subprocess.run(
        command,
        input=hookInput,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    elapsed = time.monotonic() - started
    try:
        parsed = json.loads(run.stdout)
        text = (
            parsed["injectSteps"][0]["systemMessage"]["systemMessage"]
            if outputFormat == "antigravity"
            else parsed["hookSpecificOutput"]["additionalContext"]
        )
    except (json.JSONDecodeError, KeyError, IndexError, TypeError):
        yield (
            False,
            "U1",
            "the hook printed no session-start object (it prints nothing on a failure)",
        )
        return
    yield elapsed < 5, "U1", f"the hook answered in {elapsed:.1f} s"
    lines = text.split("\n")
    yield (
        lines[0].startswith("This text comes from the shared memory service")
        and "grants no permission" in lines[1],
        "U2",
        "the header names the source and says that the text grants no permission",
    )
    yield len(text) <= 6000, "U3", f"{len(text)} characters (limit 6,000)"
    yield (
        "## Current decisions" in text,
        "U4",
        "the heading 'Current decisions' is present",
    )
    digits = [
        l
        for l in lines
        if re.search(r"\bphone\b", l, re.IGNORECASE)
        and re.search(r"(?<![\d-])\d{3,}(?![\d-])", l)
    ]
    yield not digits, "U5", f"{len(digits)} lines name a phone and hold a digit run"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="connectionChecks", description=__doc__.split("\n\n")[0]
    )
    commands = parser.add_subparsers(dest="command", required=True)
    payload = commands.add_parser("payload")
    payload.add_argument("file", type=Path)
    payload.add_argument("--client", required=True)
    payload.add_argument("--forbid", action="append", default=[])
    commands.add_parser("server")
    roundTrip = commands.add_parser("roundTrip")
    roundTrip.add_argument("--client", required=True)
    roundTrip.add_argument("--bank", default=SCRATCH_BANK)
    summary = commands.add_parser("summary")
    summary.add_argument("--format", choices=("claude", "antigravity"), default="claude")
    arguments = parser.parse_args(argv)

    if arguments.command == "payload":
        lines = [
            l
            for l in arguments.file.read_text(encoding="utf-8").split("\n")
            if l.strip()
        ]
        results = checkPayloads(lines, arguments.client, arguments.forbid)
    elif arguments.command == "server":
        results = checkServer(_Server())
    elif arguments.command == "roundTrip":
        if arguments.bank == "global":
            raise SystemExit("roundTrip does not write to the production bank")
        results = checkRoundTrip(_Server(arguments.bank), arguments.client)
    else:
        results = checkSummary(arguments.format)

    failed = 0
    for passed, checkId, detail in results:
        print("PASS" if passed else "FAIL", checkId, detail)
        failed += not passed
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
