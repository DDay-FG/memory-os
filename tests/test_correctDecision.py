"""Tests for the correction command (scripts/correctDecision.py).

Every id, fact text, reason, question, and slug below is a labelled
placeholder; no fact of the live bank is in this file. No test reaches the
memory host: ``main`` gets a fake ``call``, a fake ``sleep``, and settings
whose state directory is a temporary folder, and ``httpCall`` talks to a
server on 127.0.0.1.
"""

from __future__ import annotations

import contextlib
import io
import json
import re
import stat
import tempfile
import threading
import unittest
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, unquote

from memoryOs.timerCapture import CaptureConfig
from scripts import correctDecision
from scripts.correctDecision import ServerError, httpCall

_BANK = "placeholderBank"
_FACT_A = "aaaaaaaa-0000-4000-8000-000000000001"
_FACT_B = "bbbbbbbb-0000-4000-8000-000000000002"
_FACT_B_TWIN = "bbbbbbbb-0000-4000-8000-000000000003"
_FACT_RETIRED = "cccccccc-0000-4000-8000-000000000004"
_OBSERVATION = "dddddddd-0000-4000-8000-000000000005"
_REASON = "[PLACEHOLDER REASON]"
_CURRENT = "[PLACEHOLDER CURRENT DECISION]"
_SLUG = "placeholderSlug"
_WHEN = "2026-01-02T03:04:05Z"


def _unit(unitId: str, factType: str = "world", **fields: Any) -> dict[str, Any]:
    return {
        "id": unitId,
        "text": f"[PLACEHOLDER FACT {unitId[:8]}]",
        "fact_type": factType,
        "mentioned_at": "2026-01-01T00:00:00+00:00",
        "state": "valid",
        "invalidation_reason": None,
        "source_memory_ids": [],
        **fields,
    }


def _bankUnits() -> list[dict[str, Any]]:
    return [
        _unit(_FACT_A),
        _unit(_FACT_B, "experience"),
        _unit(
            _FACT_RETIRED,
            state="invalidated",
            invalidation_reason="[PLACEHOLDER OLD REASON]",
        ),
        _unit(_OBSERVATION, "observation", source_memory_ids=[_FACT_A, _FACT_B]),
    ]


class _FakeServer:
    """Stands in for the HTTP caller and records every request."""

    def __init__(self, units: list[dict[str, Any]] | None = None) -> None:
        units = _bankUnits() if units is None else units
        self.units = {unit["id"]: unit for unit in units}
        self.requests: list[tuple[str, str, Any]] = []
        # What the next write requests get, one entry per request: an HTTP
        # error status, or None for a normal reply.
        self.writeFailures: list[int | None] = []
        self.pending = [3, 1, 0]
        self.recallResults: list[dict[str, Any]] = []
        self.extracted = [
            {"text": "[PLACEHOLDER EXTRACTED FACT]", "fact_type": "world"}
        ]
        self.documents: dict[str, dict[str, Any]] = {}

    def __call__(self, method: str, path: str, body: Any) -> Any:
        self.requests.append((method, path, body))
        route, _, query = path.partition("?")
        prefix = f"/v1/default/banks/{_BANK}/"
        if not route.startswith(prefix):
            raise AssertionError(f"request outside the bank: {method} {path}")
        rest = route.removeprefix(prefix)
        isWrite = method == "PATCH" or (method, rest) == ("POST", "memories")
        if isWrite and self.writeFailures:
            status = self.writeFailures.pop(0)
            if status is not None:
                raise ServerError(status, f"placeholder got HTTP {status}")
        if (method, rest) == ("GET", "memories/list"):
            return self._list(parse_qs(query))
        if (method, rest) == ("POST", "memories/recall"):
            return {"results": self.recallResults}
        if (method, rest) == ("POST", "memories/dry-run-extract"):
            return {"facts": self.extracted}
        if (method, rest) == ("POST", "memories"):
            self.documents[body["items"][0]["document_id"]] = {
                "memory_unit_count": len(self.extracted)
            }
            return {"success": True, "items_count": 1}
        if (method, rest) == ("GET", "stats"):
            pending = self.pending.pop(0) if len(self.pending) > 1 else self.pending[0]
            return {"pending_consolidation": pending}
        if rest.startswith("documents/"):
            documentId = unquote(rest.removeprefix("documents/"))
            if documentId not in self.documents:
                raise ServerError(404, "placeholder document not found")
            return self.documents[documentId]
        unit = self.units.get(rest.removeprefix("memories/"))
        if unit is None:
            raise ServerError(404, "placeholder unit not found")
        if method == "GET":
            return {**unit, "type": unit["fact_type"]}
        if method == "PATCH":
            if unit["fact_type"] == "observation":
                raise ServerError(400, "placeholder: observations are derived")
            unit["state"] = body["state"]
            unit["invalidation_reason"] = body.get("reason")
            return {**unit, "type": unit["fact_type"]}
        raise AssertionError(f"unexpected request {method} {path}")

    def _list(self, query: dict[str, list[str]]) -> dict[str, Any]:
        state = query.get("state", ["valid"])[0]
        term = query.get("q", [""])[0].lower()
        limit = int(query.get("limit", ["100"])[0])
        offset = int(query.get("offset", ["0"])[0])
        found = [
            unit
            for unit in self.units.values()
            if unit["state"] == state and term in unit["text"].lower()
        ]
        return {
            "items": [dict(unit) for unit in found[offset : offset + limit]],
            "total": len(found),
            "limit": limit,
            "offset": offset,
        }

    def writes(self) -> list[tuple[str, str, Any]]:
        return [
            request
            for request in self.requests
            if request[0] == "PATCH" or request[:2] == ("POST", self.path("memories"))
        ]

    @staticmethod
    def path(rest: str) -> str:
        return f"/v1/default/banks/{_BANK}/{rest}"


class _CommandTests(unittest.TestCase):
    """Run ``main`` with the fake server, a fake sleep, and temporary state."""

    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)
        self.log = self.directory / "state" / "corrections.jsonl"
        self.config = CaptureConfig(
            projectsRoot=self.directory / "projects",
            stateDirectory=self.directory / "state",
            outboxDirectory=self.directory / "outbox",
            sender="hindsight",
            hindsightBaseUrl="http://placeholder.invalid",
            hindsightBankId=_BANK,
            hindsightApiKeyFile=self.directory / "placeholderKeyFile",
        )
        self.server = _FakeServer()
        self.sleeps: list[float] = []

    def run_(self, *arguments: str) -> tuple[int, str, str]:
        output, errors = io.StringIO(), io.StringIO()
        with contextlib.redirect_stderr(errors):
            status = correctDecision.main(
                list(arguments),
                stdout=output,
                call=self.server,
                sleep=self.sleeps.append,
                config=self.config,
            )
        return status, output.getvalue(), errors.getvalue()

    def apply(self, *ids: str, extra: tuple[str, ...] = ()) -> tuple[int, str, str]:
        return self.run_(
            "apply",
            "--invalidate",
            *ids,
            "--reason",
            _REASON,
            "--current",
            _CURRENT,
            "--slug",
            _SLUG,
            "--when",
            _WHEN,
            *extra,
        )

    def logLines(self) -> list[dict[str, Any]]:
        if not self.log.exists():
            return []
        lines = self.log.read_text(encoding="utf-8").splitlines()
        return [json.loads(line) for line in lines]


class FindTests(_CommandTests):
    def test_printsOneLinePerUnitFromRecallAndFromEachTerm(self) -> None:
        self.server.recallResults = [
            {
                "id": _OBSERVATION,
                "type": "observation",
                "text": "[PLACEHOLDER OBSERVATION]",
                "mentioned_at": "2026-01-03T00:00:00+00:00",
            },
            {
                "id": _FACT_A,
                "type": "world",
                "text": "[PLACEHOLDER FACT aaaaaaaa]",
                "mentioned_at": "2026-01-01T00:00:00+00:00",
            },
        ]
        status, output, errors = self.run_(
            "find", "[PLACEHOLDER QUESTION]", "--term", "cccccccc", "--term", "FACT"
        )
        self.assertEqual((status, errors), (0, ""))
        lines = output.splitlines()
        # Recall order first, then the units that only a term found. A unit
        # that both gave has one line.
        self.assertEqual(
            [line.split()[0] for line in lines],
            ["dddddddd", "aaaaaaaa", "cccccccc", "bbbbbbbb"],
        )
        self.assertRegex(
            lines[0],
            r"^dddddddd observation 2026-01-03 valid +sources aaaaaaaa bbbbbbbb \|"
            r" \[PLACEHOLDER OBSERVATION\]$",
        )
        self.assertRegex(lines[1], r"^aaaaaaaa world +2026-01-01 valid +\| \[PLACE")
        self.assertRegex(lines[2], r"^cccccccc world +2026-01-01 invalidated +\| ")
        self.assertRegex(lines[3], r"^bbbbbbbb experience +2026-01-01 valid +\| ")
        recallBody = next(
            body for _, path, body in self.server.requests if path.endswith("/recall")
        )
        self.assertEqual(recallBody["query"], "[PLACEHOLDER QUESTION]")
        self.assertEqual(recallBody["types"], ["world", "experience", "observation"])
        self.assertEqual(self.server.writes(), [])
        self.assertEqual(self.logLines(), [])

    def test_cutsTheTextToAFixedWidthOnOneLine(self) -> None:
        long = "[PLACEHOLDER LONG FACT]\n" + "x" * 500
        self.server.recallResults = [{"id": _FACT_A, "type": "world", "text": long}]
        _, output, _ = self.run_("find", "[PLACEHOLDER QUESTION]")
        (line,) = output.splitlines()
        text = line.split(" | ", 1)[1]
        self.assertEqual(len(text), correctDecision.TEXT_WIDTH)
        self.assertTrue(text.startswith("[PLACEHOLDER LONG FACT] xxx"))
        self.assertTrue(text.endswith("..."))

    def test_jsonGivesFullIdsTextAndSources(self) -> None:
        long = "[PLACEHOLDER LONG FACT] " + "x" * 500
        self.server.recallResults = [
            {"id": _OBSERVATION, "type": "observation", "text": long}
        ]
        status, output, _ = self.run_("find", "[PLACEHOLDER QUESTION]", "--json")
        self.assertEqual(status, 0)
        self.assertEqual(
            json.loads(output),
            [
                {
                    "id": _OBSERVATION,
                    "type": "observation",
                    "date": None,
                    "state": "valid",
                    "text": long,
                    "sources": [_FACT_A, _FACT_B],
                }
            ],
        )

    def test_saysWhenNoUnitMatches(self) -> None:
        status, output, _ = self.run_("find", "[PLACEHOLDER QUESTION]", "--term", "zz")
        self.assertEqual((status, output), (0, "no unit found\n"))


class ResolveTests(_CommandTests):
    def test_prefixAndFullIdResolveToTheSameFact(self) -> None:
        for given in ("aaaaaaaa", _FACT_A):
            with self.subTest(given=given):
                self.setUp()
                status, _, errors = self.apply(given)
                self.assertEqual((status, errors), (0, ""))
                patches = [r for r in self.server.writes() if r[0] == "PATCH"]
                self.assertEqual(
                    [path for _, path, _ in patches],
                    [self.server.path(f"memories/{_FACT_A}")],
                )

    def test_prefixThatMatchesNoUnitStopsBeforeAnyWrite(self) -> None:
        status, _, errors = self.apply("aaaaaaaa", "eeeeeeee")
        self.assertEqual(status, 2)
        self.assertIn("eeeeeeee", errors)
        self.assertIn("no unit", errors)
        self.assertEqual(self.server.writes(), [])
        self.assertEqual(self.logLines(), [])
        self.assertEqual(self.sleeps, [])

    def test_prefixThatMatchesTwoUnitsStopsBeforeAnyWrite(self) -> None:
        self.server = _FakeServer([*_bankUnits(), _unit(_FACT_B_TWIN)])
        status, _, errors = self.apply("aaaaaaaa", "bbbbbbbb")
        self.assertEqual(status, 2)
        self.assertIn(_FACT_B, errors)
        self.assertIn(_FACT_B_TWIN, errors)
        self.assertEqual(self.server.writes(), [])
        self.assertEqual(self.logLines(), [])
        # The full id still names one of the two.
        status, _, _ = self.apply(_FACT_B_TWIN)
        self.assertEqual(status, 0)

    def test_idShorterThanEightCharactersIsRefused(self) -> None:
        status, _, errors = self.apply("aaaaaaa")
        self.assertEqual(status, 2)
        self.assertIn("8 characters", errors)
        self.assertEqual(self.server.requests, [])

    def test_resolutionReadsEveryPageOfBothStates(self) -> None:
        original = correctDecision.LIST_PAGE
        self.addCleanup(setattr, correctDecision, "LIST_PAGE", original)
        correctDecision.LIST_PAGE = 2
        # The observation is on the second page of the valid units.
        status, _, errors = self.apply("dddddddd")
        self.assertEqual(status, 2)
        self.assertIn("observation", errors)
        lists = [
            parse_qs(path.partition("?")[2])
            for method, path, _ in self.server.requests
            if "/memories/list" in path
        ]
        self.assertEqual(
            [(query["state"][0], query["offset"][0]) for query in lists],
            [("valid", "0"), ("valid", "2"), ("invalidated", "0")],
        )

    def test_observationIsRefusedWithItsSourceFacts(self) -> None:
        status, _, errors = self.apply("aaaaaaaa", "dddddddd")
        self.assertEqual(status, 2)
        self.assertIn("dddddddd is an observation", errors)
        self.assertRegex(errors, r"source facts[^\n]*aaaaaaaa bbbbbbbb")
        self.assertEqual(self.server.writes(), [])
        self.assertEqual(self.logLines(), [])


class ApplyTests(_CommandTests):
    def test_sendsEachWriteAloneThenRetainsAndWaitsForConsolidation(self) -> None:
        status, output, errors = self.apply("aaaaaaaa", "bbbbbbbb")
        self.assertEqual((status, errors), (0, ""))
        writes = self.server.writes()
        self.assertEqual(
            writes[:2],
            [
                (
                    "PATCH",
                    self.server.path(f"memories/{_FACT_A}"),
                    {"state": "invalidated", "reason": _REASON},
                ),
                (
                    "PATCH",
                    self.server.path(f"memories/{_FACT_B}"),
                    {"state": "invalidated", "reason": _REASON},
                ),
            ],
        )
        method, path, body = writes[2]
        self.assertEqual((method, path), ("POST", self.server.path("memories")))
        self.assertIs(body["async"], False)
        (item,) = body["items"]
        self.assertEqual(item["content"], _CURRENT)
        self.assertEqual(item["timestamp"], _WHEN)
        self.assertEqual(item["document_id"], f"correction:{_SLUG}")
        self.assertEqual(item["update_mode"], "replace")
        self.assertIn("correction", item["tags"])
        self.assertTrue(item["context"])
        self.assertEqual(len(writes), 3)
        # One wait before each write, then the polls of the stats.
        wait, poll = correctDecision.WRITE_WAIT_SECONDS, correctDecision.POLL_SECONDS
        self.assertEqual(self.sleeps, [wait, wait, wait, poll, poll])
        statsCalls = [r for r in self.server.requests if "/stats" in r[1]]
        self.assertEqual(len(statsCalls), 3)
        self.assertLess(
            self.server.requests.index(writes[2]),
            self.server.requests.index(statsCalls[0]),
        )
        self.assertRegex(
            output,
            r"(?s)^invalidated aaaaaaaa world\ninvalidated bbbbbbbb experience\n"
            r"retained correction:placeholderSlug with 1 fact\nconsolidation done",
        )

    def test_stopsWhenTheServerExtractsNoFactFromTheCurrentText(self) -> None:
        self.server.extracted = []
        status, output, errors = self.apply(
            "aaaaaaaa", extra=("--check", "[PLACEHOLDER CHECK QUESTION]")
        )
        self.assertEqual(status, 1)
        self.assertIn("retained correction:placeholderSlug with 0 facts", output)
        self.assertIn("no fact from --current", errors)
        self.assertNotIn("check:", output)
        self.assertEqual(
            [line["action"] for line in self.logLines()], ["invalidate", "retain"]
        )

    def test_whenDefaultsToNowWithAnOffset(self) -> None:
        status, _, _ = self.run_(
            "apply",
            "--invalidate",
            "aaaaaaaa",
            "--reason",
            _REASON,
            "--current",
            _CURRENT,
            "--slug",
            _SLUG,
        )
        self.assertEqual(status, 0)
        item = self.server.writes()[-1][2]["items"][0]
        self.assertIsNotNone(datetime.fromisoformat(item["timestamp"]).utcoffset())

    def test_waitsAndRetriesAWriteThatGetsHttp500(self) -> None:
        self.server.writeFailures = [500, 500]
        status, output, errors = self.apply("aaaaaaaa")
        self.assertEqual((status, errors), (0, ""))
        writes = self.server.writes()
        self.assertEqual([w[0] for w in writes], ["PATCH", "PATCH", "PATCH", "POST"])
        wait = correctDecision.WRITE_WAIT_SECONDS
        self.assertEqual(self.sleeps[:4], [wait, wait, wait, wait])
        self.assertIn("invalidated aaaaaaaa world after 3 attempts", output)
        self.assertEqual(
            [line["action"] for line in self.logLines()], ["invalidate", "retain"]
        )

    def test_stopsAfterFiveHttp500AndKeepsTheLogOfTheWritesDone(self) -> None:
        self.server.writeFailures = [None, 500, 500, 500, 500, 500]
        status, output, errors = self.apply("bbbbbbbb", "aaaaaaaa")
        self.assertEqual(status, 1)
        self.assertIn("HTTP 500", errors)
        self.assertEqual(len(self.server.writes()), 6)
        self.assertEqual(self.sleeps, [correctDecision.WRITE_WAIT_SECONDS] * 6)
        self.assertEqual([line["memoryId"] for line in self.logLines()], [_FACT_B])
        self.assertNotIn("retained", output)
        # A second run skips the fact that is done and completes the rest.
        status, output, _ = self.apply("bbbbbbbb", "aaaaaaaa")
        self.assertEqual(status, 0)
        self.assertIn("skipped bbbbbbbb: already invalidated", output)
        self.assertEqual(
            [line["action"] for line in self.logLines()],
            ["invalidate", "invalidate", "retain"],
        )

    def test_doesNotRetryAnotherStatusAndSendsNoLaterWrite(self) -> None:
        self.server.writeFailures = [503]
        status, _, errors = self.apply("aaaaaaaa", "bbbbbbbb")
        self.assertEqual(status, 1)
        self.assertIn("503", errors)
        self.assertEqual(len(self.server.writes()), 1)
        self.assertEqual(self.sleeps, [correctDecision.WRITE_WAIT_SECONDS])
        self.assertEqual(self.logLines(), [])

    def test_skipsAFactThatIsAlreadyInvalidated(self) -> None:
        status, output, errors = self.apply("cccccccc", "aaaaaaaa")
        self.assertEqual((status, errors), (0, ""))
        self.assertIn("skipped cccccccc: already invalidated", output)
        patched = [
            path for method, path, _ in self.server.writes() if method == "PATCH"
        ]
        self.assertEqual(patched, [self.server.path(f"memories/{_FACT_A}")])
        self.assertEqual(
            [line.get("memoryId") for line in self.logLines()], [_FACT_A, None]
        )

    def test_everyWriteAddsOneLogLineInTheExistingFormat(self) -> None:
        status, _, _ = self.apply("aaaaaaaa")
        self.assertEqual(status, 0)
        invalidate, retain = self.logLines()
        at = invalidate.pop("at")
        self.assertRegex(at, r"^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ$")
        self.assertEqual(
            invalidate,
            {
                "action": "invalidate",
                "memoryId": _FACT_A,
                "type": "world",
                "stateBefore": "valid",
                "stateAfter": "invalidated",
                "reason": _REASON,
                "undo": {"state": "valid"},
                "bank": _BANK,
            },
        )
        self.assertRegex(retain.pop("at"), r"Z$")
        self.assertEqual(
            retain,
            {
                "action": "retain",
                "documentId": f"correction:{_SLUG}",
                "tags": self.server.writes()[-1][2]["items"][0]["tags"],
                "reason": _REASON,
                "result": {"success": True, "items_count": 1},
                "bank": _BANK,
            },
        )
        self.assertEqual(stat.S_IMODE(self.log.stat().st_mode), 0o600)
        raw = self.log.read_text(encoding="utf-8")
        self.assertNotIn(_CURRENT, raw)
        self.assertNotIn("PLACEHOLDER FACT", raw)

    def test_logLinesGoAfterTheLinesAlreadyInTheFile(self) -> None:
        self.log.parent.mkdir(parents=True)
        self.log.write_text('{"action": "placeholderEarlier"}\n', encoding="utf-8")
        self.apply("aaaaaaaa")
        self.assertEqual(
            [line["action"] for line in self.logLines()],
            ["placeholderEarlier", "invalidate", "retain"],
        )

    def test_checkPrintsTheTopFiveOfTheRecallInUse(self) -> None:
        self.server.recallResults = [
            {
                "id": f"{index:08d}-0000-4000-8000-000000000000",
                "type": "world",
                "text": f"[PLACEHOLDER RESULT {index}]",
                "mentioned_at": "2026-01-04T00:00:00+00:00",
            }
            for index in range(1, 8)
        ]
        status, output, _ = self.apply(
            "aaaaaaaa", extra=("--check", "[PLACEHOLDER CHECK QUESTION]")
        )
        self.assertEqual(status, 0)
        lines = output.split("check: [PLACEHOLDER CHECK QUESTION]\n", 1)[1].splitlines()
        self.assertEqual(len(lines), 5)
        self.assertRegex(
            lines[0], r"^1 00000001 world +2026-01-04 \| \[PLACEHOLDER RESULT 1\]$"
        )
        self.assertTrue(lines[4].startswith("5 00000005 "))
        method, path, body = self.server.requests[-1]
        self.assertEqual((method, path), ("POST", self.server.path("memories/recall")))
        self.assertEqual(
            body,
            {
                "query": "[PLACEHOLDER CHECK QUESTION]",
                "budget": "low",
                "max_tokens": 800,
                "types": ["world", "observation"],
            },
        )

    def test_stopsWhenConsolidationDoesNotFinish(self) -> None:
        self.server.pending = [4]
        status, output, errors = self.apply(
            "aaaaaaaa", extra=("--check", "[PLACEHOLDER CHECK QUESTION]")
        )
        self.assertEqual(status, 1)
        self.assertIn("retained correction:placeholderSlug", output)
        self.assertIn("consolidation", errors)
        self.assertNotIn("check:", output)
        polls = [
            value for value in self.sleeps if value == correctDecision.POLL_SECONDS
        ]
        self.assertEqual(
            len(polls) * correctDecision.POLL_SECONDS,
            correctDecision.CONSOLIDATION_LIMIT_SECONDS,
        )

    def test_argumentsThatCannotBeUsedStopBeforeAnyRequest(self) -> None:
        cases = {
            "slug with a hyphen": ("--slug", "placeholder-slug"),
            "slug that starts with a capital": ("--slug", "PlaceholderSlug"),
            "time without an offset": ("--when", "2026-01-02T03:04:05"),
            "time that is not ISO": ("--when", "placeholder"),
        }
        for name, extra in cases.items():
            with self.subTest(name), contextlib.redirect_stderr(io.StringIO()):
                self.setUp()
                # argparse keeps the last value of a repeated option.
                status, _, _ = self.apply("aaaaaaaa", extra=extra)
                self.assertEqual(status, 2)
                self.assertEqual(self.server.requests, [])

    def test_bankFlagReplacesTheBankOfTheSettings(self) -> None:
        requests: list[str] = []

        def call(method: str, path: str, body: Any) -> Any:
            requests.append(path)
            return {"results": []}

        output = io.StringIO()
        status = correctDecision.main(
            ["find", "[PLACEHOLDER QUESTION]", "--bank", "placeholderOtherBank"],
            stdout=output,
            call=call,
            sleep=self.sleeps.append,
            config=self.config,
        )
        self.assertEqual(status, 0)
        self.assertEqual(
            requests, ["/v1/default/banks/placeholderOtherBank/memories/recall"]
        )


class PreviewTests(_CommandTests):
    def test_previewSendsNoWriteAndShowsTheFactsAndTheExtraction(self) -> None:
        long = "[PLACEHOLDER LONG FACT] " + "x" * 500
        self.server.units[_FACT_A]["text"] = long
        self.server.extracted = [
            {"text": "[PLACEHOLDER EXTRACTED FACT 1]", "fact_type": "world"},
            {"text": "[PLACEHOLDER EXTRACTED FACT 2]", "fact_type": "experience"},
        ]
        status, output, errors = self.apply(
            "aaaaaaaa", "cccccccc", extra=("--preview", "--check", "[PLACEHOLDER Q]")
        )
        self.assertEqual((status, errors), (0, ""))
        self.assertEqual(self.server.writes(), [])
        self.assertEqual(self.logLines(), [])
        self.assertEqual(self.sleeps, [])
        self.assertFalse(any("/recall" in r[1] for r in self.server.requests))
        self.assertIn("no write", output.splitlines()[0])
        # The whole text of a fact to invalidate: the outdated claim can be
        # at its end.
        self.assertRegex(
            output, rf"aaaaaaaa world +2026-01-01 valid +\| {re.escape(long)}\n"
        )
        self.assertIn("would skip cccccccc: already invalidated", output)
        self.assertIn("- world | [PLACEHOLDER EXTRACTED FACT 1]\n", output)
        self.assertIn("- experience | [PLACEHOLDER EXTRACTED FACT 2]\n", output)
        self.assertIn(f"correction:{_SLUG}", output)
        dryRun = next(
            body
            for _, path, body in self.server.requests
            if path.endswith("/memories/dry-run-extract")
        )
        self.assertEqual(set(dryRun), {"content", "context", "timestamp"})
        self.assertEqual((dryRun["content"], dryRun["timestamp"]), (_CURRENT, _WHEN))

    def test_previewSaysWhenTheDocumentOfTheSlugExists(self) -> None:
        self.server.documents[f"correction:{_SLUG}"] = {"memory_unit_count": 3}
        _, output, _ = self.apply("aaaaaaaa", extra=("--preview",))
        self.assertRegex(
            output, r"correction:placeholderSlug exists[^\n]*3 units[^\n]*replace"
        )
        self.setUp()
        _, output, _ = self.apply("aaaaaaaa", extra=("--preview",))
        self.assertNotIn("exists", output)

    def test_previewRefusesAnObservationToo(self) -> None:
        status, _, errors = self.apply("dddddddd", extra=("--preview",))
        self.assertEqual(status, 2)
        self.assertIn("observation", errors)
        self.assertFalse(any("dry-run" in r[1] for r in self.server.requests))


class RevertTests(_CommandTests):
    def test_setsAFactBackToValidAndWritesTheLogLine(self) -> None:
        status, output, errors = self.run_("revert", "cccccccc", "aaaaaaaa")
        self.assertEqual((status, errors), (0, ""))
        self.assertEqual(
            self.server.writes(),
            [
                (
                    "PATCH",
                    self.server.path(f"memories/{_FACT_RETIRED}"),
                    {"state": "valid"},
                )
            ],
        )
        self.assertEqual(self.sleeps, [correctDecision.WRITE_WAIT_SECONDS])
        self.assertEqual(
            output, "reverted cccccccc world\nskipped aaaaaaaa: already valid\n"
        )
        (line,) = self.logLines()
        self.assertRegex(line.pop("at"), r"Z$")
        self.assertEqual(
            line,
            {
                "action": "revert",
                "memoryId": _FACT_RETIRED,
                "type": "world",
                "stateBefore": "invalidated",
                "stateAfter": "valid",
                "reason": None,
                "undo": {"state": "invalidated", "reason": "[PLACEHOLDER OLD REASON]"},
                "bank": _BANK,
            },
        )

    def test_revertRetriesHttp500AndResolvesBeforeAnyWrite(self) -> None:
        self.server.writeFailures = [500]
        status, output, _ = self.run_("revert", _FACT_RETIRED)
        self.assertEqual(status, 0)
        self.assertIn("reverted cccccccc world after 2 attempts", output)
        self.setUp()
        status, _, errors = self.run_("revert", "cccccccc", "eeeeeeee")
        self.assertEqual(status, 2)
        self.assertIn("eeeeeeee", errors)
        self.assertEqual(self.server.writes(), [])

    def test_applyThenRevertRestoresTheState(self) -> None:
        self.apply("aaaaaaaa")
        self.assertEqual(self.server.units[_FACT_A]["state"], "invalidated")
        status, _, _ = self.run_("revert", "aaaaaaaa")
        self.assertEqual(status, 0)
        self.assertEqual(self.server.units[_FACT_A]["state"], "valid")
        self.assertEqual(self.logLines()[-1]["undo"]["reason"], _REASON)


class LogTests(_CommandTests):
    def test_printsTheLastLinesNewFormatAndTheRetainLineOfTheFirstScript(self) -> None:
        self.log.parent.mkdir(parents=True)
        earlier = {
            "action": "retain",
            "documentId": "correction:placeholderEarlier",
            "tags": ["correction"],
            "result": {"success": True},
            "at": "2026-01-01T00:00:00Z",
            "bank": _BANK,
        }
        self.log.write_text(json.dumps(earlier) + "\n", encoding="utf-8")
        self.apply("aaaaaaaa")
        self.run_("revert", "aaaaaaaa")
        status, output, errors = self.run_("log")
        self.assertEqual((status, errors), (0, ""))
        lines = output.splitlines()
        self.assertEqual(len(lines), 4)
        self.assertEqual(
            lines[0],
            f"2026-01-01T00:00:00Z {_BANK} retain correction:placeholderEarlier",
        )
        self.assertRegex(
            lines[1],
            rf"^\S+Z {_BANK} invalidate aaaaaaaa world valid->invalidated"
            r" \| \[PLACEHOLDER REASON\]$",
        )
        self.assertRegex(
            lines[2],
            rf"^\S+Z {_BANK} retain correction:placeholderSlug \| \[PLACEHOLDER REASON\]$",
        )
        self.assertRegex(
            lines[3], rf"^\S+Z {_BANK} revert aaaaaaaa world invalidated->valid$"
        )
        requestCount = len(self.server.requests)
        status, output, _ = self.run_("log", "--last", "2")
        self.assertEqual(output.splitlines(), lines[2:])
        self.assertEqual(len(self.server.requests), requestCount)

    def test_logWithoutAFileSaysSoAndSendsNoRequest(self) -> None:
        status, output, _ = self.run_("log")
        self.assertEqual((status, output), (0, "no correction in the log\n"))
        self.assertEqual(self.server.requests, [])


class SettingsTests(unittest.TestCase):
    def test_missingServerSettingsExitTwo(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            config = CaptureConfig(
                projectsRoot=Path(name),
                stateDirectory=Path(name),
                outboxDirectory=Path(name),
            )
            errors = io.StringIO()
            with contextlib.redirect_stderr(errors):
                status = correctDecision.main(
                    ["find", "[PLACEHOLDER QUESTION]"], config=config
                )
        self.assertEqual(status, 2)
        self.assertIn("[hindsight]", errors.getvalue())

    def test_httpCallReadsTheKeyFileAndReportsTheStatusWithoutTheKey(self) -> None:
        seen: list[tuple[str, str, str, bytes]] = []

        class Handler(BaseHTTPRequestHandler):
            def _answer(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                seen.append(
                    (
                        self.command,
                        self.path,
                        self.headers["Authorization"],
                        self.rfile.read(length),
                    )
                )
                accepted = self.headers["Authorization"] == "Bearer placeholderKey"
                status = 200 if accepted else 401
                if self.path == "/deadlock":
                    status = 500
                body = b'{"detail": "placeholder detail"}'
                if self.path == "/echo":
                    status = 400
                    echoed = {"detail": f"saw {self.headers['Authorization']}"}
                    body = json.dumps(echoed).encode()
                self.send_response(status)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            do_GET = do_PATCH = do_POST = _answer

            def log_message(self, *arguments: Any) -> None:
                return

        with tempfile.TemporaryDirectory() as name:
            keyFile = Path(name) / "placeholderKeyFile"
            keyFile.write_text("placeholderKey\n", encoding="utf-8")
            server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                baseUrl = f"http://127.0.0.1:{server.server_address[1]}/"
                call = httpCall(baseUrl, keyFile)
                self.assertEqual(
                    call("PATCH", "/placeholder", {"a": 1}),
                    {"detail": "placeholder detail"},
                )
                self.assertEqual(
                    seen[0],
                    ("PATCH", "/placeholder", "Bearer placeholderKey", b'{"a": 1}'),
                )
                with self.assertRaises(ServerError) as deadlock:
                    call("PATCH", "/deadlock", {"a": 1})
                self.assertEqual(deadlock.exception.status, 500)
                # The message gives the reason the server gave.
                self.assertIn("HTTP 500: placeholder detail", str(deadlock.exception))
                with self.assertRaises(ServerError) as echoed:
                    call("GET", "/echo", None)
                self.assertIn("HTTP 400: saw Bearer", str(echoed.exception))
                self.assertNotIn("placeholderKey", str(echoed.exception))
                # The command reads the key file for each request.
                keyFile.write_text("placeholderWrongKey\n", encoding="utf-8")
                with self.assertRaises(ServerError) as rejected:
                    call("GET", "/placeholder", None)
                self.assertEqual(rejected.exception.status, 401)
                self.assertNotIn("placeholderWrongKey", str(rejected.exception))
            finally:
                server.shutdown()
                server.server_close()
                thread.join()
            with self.assertRaises(ServerError) as refused:
                call("GET", "/placeholder", None)
            self.assertIsNone(refused.exception.status)
            self.assertNotIn("placeholderWrongKey", str(refused.exception))
            keyFile.unlink()
            with self.assertRaises(ServerError) as unreadable:
                call("GET", "/placeholder", None)
            self.assertIsNone(unreadable.exception.status)


if __name__ == "__main__":
    unittest.main()
