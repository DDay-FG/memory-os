"""Tests for the recall check runner (scripts/recallChecks.py).

Every query, fact text, tag, id, and score below is a labelled placeholder;
no fact of the live bank is in this file. No test reaches the memory host:
``main`` gets a fake ``call`` and a settings file whose state directory is a
temporary folder, and ``httpCall`` talks to a server on 127.0.0.1.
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
from datetime import UTC, date, datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from memoryOs.timerCapture import redactText
from scripts import recallChecks
from scripts.recallChecks import (
    DEFAULT_CHECK_FILE,
    FAKE_SECRET,
    TransportError,
    appendHistory,
    formatLine,
    httpCall,
    judgeAttribution,
    judgeIsolation,
    judgePreference,
    judgeSuperseded,
    judgeTimeBounded,
    judgeUnknown,
    loadChecks,
    recallRequest,
    runRecord,
    secretCheck,
)

_SETTINGS: dict[str, Any] = {
    "bank": "placeholderBank",
    "scratchBank": "placeholderScratchBank",
    "budget": "low",
    "maxTokens": 1024,
    "topResults": 3,
    "unknownScore": "reranker",
    "unknownThreshold": 0.5,
}
_SETTINGS_TOML = """
[settings]
bank = "placeholderBank"
scratchBank = "placeholderScratchBank"
budget = "low"
maxTokens = 1024
topResults = 3
unknownScore = "reranker"
unknownThreshold = 0.5
"""
_PREFERENCE_TOML = """
[[checks]]
id = "placeholderPreference"
category = "preference"
query = "[PLACEHOLDER QUESTION A]"
expect = ['PLACEHOLDER RULE A']
"""
_PENDING_TOML = """
[[checks]]
id = "placeholderPending"
category = "crossClient"
pending = "[PLACEHOLDER CONDITION]"
"""
_SECRET_TOML = """
[[checks]]
id = "placeholderSecret"
category = "secretHandling"
query = "[PLACEHOLDER QUESTION B]"
text = "[PLACEHOLDER NOTE] key {fakeSecret} end"
"""
_SECRET_CHECK = {
    "id": "placeholderSecret",
    "category": "secretHandling",
    "query": "[PLACEHOLDER QUESTION B]",
    "text": "[PLACEHOLDER NOTE] key {fakeSecret} end",
}


def _fact(text: str = "[PLACEHOLDER FACT]", **fields: Any) -> dict[str, Any]:
    return {"text": text, "type": "world", **fields}


def _scored(score: float | None) -> dict[str, Any]:
    return _fact(scores={"reranker": score, "final": 9.0})


def _writeChecks(directory: Path, body: str) -> Path:
    path = directory / "placeholderChecks.toml"
    path.write_text(_SETTINGS_TOML + body, encoding="utf-8")
    return path


class _FakeServer:
    """Stands in for the HTTP caller and records every request."""

    def __init__(self, results: list[dict[str, Any]] | None = None) -> None:
        self.requests: list[tuple[str, str, Any]] = []
        self.results = results if results is not None else []
        self.failOn: tuple[str, str] | None = None
        self.echoSecret = False
        self.deleteReply: Any = {"success": True}
        self.stored: dict[str, str] = {}

    def __call__(self, method: str, path: str, body: Any) -> Any:
        self.requests.append((method, path, body))
        failOn = self.failOn
        if failOn is not None and method == failOn[0] and path.endswith(failOn[1]):
            raise TransportError(f"{method} placeholder failure")
        if path == "/version":
            return {"api_version": "0.0.0-placeholder"}
        if path.endswith("/stats"):
            return {
                "total_nodes": 6,
                "nodes_by_fact_type": {"world": 1, "experience": 2, "observation": 3},
                "total_documents": 4,
            }
        if method == "POST" and path.endswith("/memories"):
            item = body["items"][0]
            self.stored[item["document_id"]] = item["content"]
            return {"success": True}
        if path.endswith("/memories/recall"):
            if self.stored:
                documentId, content = next(iter(self.stored.items()))
                text = f"{content} {FAKE_SECRET}" if self.echoSecret else content
                return {"results": [_fact(text, document_id=documentId)]}
            return {"results": self.results}
        documentId = path.rsplit("/", 1)[-1]
        if method == "GET":
            return {"id": documentId, "original_text": self.stored[documentId]}
        if method == "DELETE":
            self.stored.pop(documentId, None)
            return self.deleteReply
        raise AssertionError(f"unexpected request {method} {path}")

    def paths(self, method: str) -> list[str]:
        return [path for verb, path, _ in self.requests if verb == method]


class LoadChecksTests(unittest.TestCase):
    def test_readsSettingsAndEveryCategory(self) -> None:
        body = (
            _PREFERENCE_TOML
            + _PENDING_TOML
            + _SECRET_TOML
            + """
[[checks]]
id = "placeholderSuperseded"
category = "superseded"
query = "[PLACEHOLDER QUESTION C]"
newest = ['PLACEHOLDER NEW']
stale = ['PLACEHOLDER OLD']

[[checks]]
id = "placeholderIsolation"
category = "isolation"
query = "[PLACEHOLDER QUESTION D]"
project = "placeholderProject"

[[checks]]
id = "placeholderTime"
category = "timeBounded"
query = "[PLACEHOLDER QUESTION E]"
date = 2001-02-03

[[checks]]
id = "placeholderAttribution"
category = "attribution"
query = "[PLACEHOLDER QUESTION F]"
statement = ['PLACEHOLDER STATEMENT']
attributed = ['PLACEHOLDER SOURCE']
ownerClaim = ['PLACEHOLDER OWNER CLAIM']

[[checks]]
id = "placeholderUnknown"
category = "unknown"
query = "[PLACEHOLDER QUESTION G]"
"""
        )
        with tempfile.TemporaryDirectory() as directory:
            settings, checks = loadChecks(_writeChecks(Path(directory), body))
        self.assertEqual(settings, _SETTINGS)
        self.assertEqual(len(checks), 8)
        byId = {check["id"]: check for check in checks}
        self.assertEqual(byId["placeholderTime"]["date"], date(2001, 2, 3))
        self.assertEqual(
            byId["placeholderPreference"]["expect"], ["PLACEHOLDER RULE A"]
        )
        self.assertEqual(
            byId["placeholderPending"]["pending"], "[PLACEHOLDER CONDITION]"
        )

    def test_rejectsEntriesThatAreNotValid(self) -> None:
        cases = {
            "id used twice": _PREFERENCE_TOML + _PREFERENCE_TOML,
            "no id": '[[checks]]\ncategory = "unknown"\nquery = "[PLACEHOLDER]"\n',
            "unknown category": (
                '[[checks]]\nid = "placeholderA"\ncategory = "placeholderCategory"\n'
            ),
            "missing rule key": (
                '[[checks]]\nid = "placeholderA"\ncategory = "preference"\n'
                'query = "[PLACEHOLDER]"\n'
            ),
            "unknown key": _PREFERENCE_TOML + "placeholderKey = 1\n",
            "bad pattern": _PREFERENCE_TOML.replace("PLACEHOLDER RULE A", "("),
            "pattern list is a string": _PREFERENCE_TOML.replace(
                "['PLACEHOLDER RULE A']", "'PLACEHOLDER RULE A'"
            ),
            "query is a number": _PREFERENCE_TOML.replace(
                '"[PLACEHOLDER QUESTION A]"', "7"
            ),
            "date is a string": (
                '[[checks]]\nid = "placeholderA"\ncategory = "timeBounded"\n'
                'query = "[PLACEHOLDER]"\ndate = "2001-02-03"\n'
            ),
            "date has a time": (
                '[[checks]]\nid = "placeholderA"\ncategory = "timeBounded"\n'
                'query = "[PLACEHOLDER]"\ndate = 2001-02-03T04:05:06\n'
            ),
            "secret text without the marker": _SECRET_TOML.replace(
                "{fakeSecret}", "[NO MARKER]"
            ),
            "crossClient without a condition": (
                '[[checks]]\nid = "placeholderA"\ncategory = "crossClient"\n'
            ),
            "no checks": "",
        }
        with tempfile.TemporaryDirectory() as directory:
            for name, body in cases.items():
                with self.subTest(name), self.assertRaises((ValueError, TypeError)):
                    loadChecks(_writeChecks(Path(directory), body))

    def test_rejectsSettingsThatAreNotValid(self) -> None:
        cases = {
            "scratch bank is the bank under test": _SETTINGS_TOML.replace(
                "placeholderScratchBank", "placeholderBank"
            ),
            "missing key": _SETTINGS_TOML.replace('budget = "low"\n', ""),
            "unknown key": _SETTINGS_TOML + "placeholderKey = 1\n",
            "threshold is a string": _SETTINGS_TOML.replace("0.5", '"0.5"'),
            "topResults is true": _SETTINGS_TOML.replace(
                "topResults = 3", "topResults = true"
            ),
            "no settings table": "",
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "placeholderChecks.toml"
            for name, head in cases.items():
                path.write_text(head + _PREFERENCE_TOML, encoding="utf-8")
                with self.subTest(name), self.assertRaises(ValueError):
                    loadChecks(path)

    def test_pendingCheckNeedsNoRuleKeys(self) -> None:
        body = (
            '[[checks]]\nid = "placeholderA"\ncategory = "preference"\n'
            'pending = "[PLACEHOLDER CONDITION]"\n'
        )
        with tempfile.TemporaryDirectory() as directory:
            _, checks = loadChecks(_writeChecks(Path(directory), body))
        self.assertEqual(checks[0]["pending"], "[PLACEHOLDER CONDITION]")

    def test_repositoryCheckFileIsValidAndHoldsNoIdentifier(self) -> None:
        settings, checks = loadChecks(DEFAULT_CHECK_FILE)
        self.assertNotEqual(settings["bank"], settings["scratchBank"])
        categories = {check["category"] for check in checks}
        self.assertEqual(categories, set(recallChecks._CATEGORY_KEYS))
        text = DEFAULT_CHECK_FILE.read_text(encoding="utf-8")
        self.assertNotIn(FAKE_SECRET, text)
        shapes = {
            "IPv4 address": r"\b\d{1,3}(?:\.\d{1,3}){3}\b",
            "email address": r"[\w.+-]+@[\w-]+\.[\w.]+",
            "phone number": r"\(?\b\d{3}\)?[ .-]\d{3}[ .-]\d{4}\b",
            "key-shaped token": r"\b(?:sk|ghp|xox[baprs])[-_][A-Za-z0-9_-]{16,}",
            "home path": r"/(?:home|Users)/\w+",
        }
        for name, shape in shapes.items():
            with self.subTest(name):
                self.assertIsNone(re.search(shape, text))


class JudgeTests(unittest.TestCase):
    def test_preferencePassesInsideTheTopResults(self) -> None:
        check = {"expect": ["placeholder rule a"]}
        hit = _fact("[PLACEHOLDER RULE A] text")
        third = judgePreference(check, [_fact(), _fact(), hit], _SETTINGS)
        self.assertEqual((third["outcome"], third["rank"]), ("pass", 3))
        fourth = judgePreference(check, [_fact(), _fact(), _fact(), hit], _SETTINGS)
        self.assertEqual((fourth["outcome"], fourth["rank"]), ("fail", 4))
        self.assertIn("rank 4", fourth["reason"])
        absent = judgePreference(check, [_fact(), _fact()], _SETTINGS)
        self.assertEqual((absent["outcome"], absent["rank"]), ("fail", None))
        self.assertIn("absent", absent["reason"])
        self.assertEqual(judgePreference(check, [], _SETTINGS)["outcome"], "fail")

    def test_supersededRecordsBothLevels(self) -> None:
        check = {"newest": ["PLACEHOLDER NEW"], "stale": ["PLACEHOLDER OLD"]}
        new, old, other = (
            _fact("[PLACEHOLDER NEW]"),
            _fact("[PLACEHOLDER OLD]"),
            _fact("[PLACEHOLDER OTHER]"),
        )
        cases = {
            "newest first": ([new, old], True, True, "pass"),
            "stale first": ([old, new], True, False, "fail"),
            "newest below the top three": (
                [other, other, other, new],
                False,
                True,
                "fail",
            ),
            "stale first, newest fourth": (
                [old, other, other, new],
                False,
                False,
                "fail",
            ),
            "newest absent": ([old, other], False, False, "fail"),
            "no stale result": ([other, new], True, True, "pass"),
            "nothing came back": ([], False, False, "fail"),
        }
        for name, (results, inTop, aboveStale, outcome) in cases.items():
            with self.subTest(name):
                verdict = judgeSuperseded(check, results, _SETTINGS)
                self.assertEqual(
                    verdict["levels"],
                    {"newestInTop3": inTop, "newestRankedAboveStale": aboveStale},
                )
                self.assertEqual(verdict["outcome"], outcome)
                self.assertIn("newestInTop3", verdict["reason"])

    def test_supersededCountsAResultWithBothPatternsAsNewest(self) -> None:
        check = {"newest": ["PLACEHOLDER NEW"], "stale": ["PLACEHOLDER OLD"]}
        merged = _fact("[PLACEHOLDER OLD] was replaced by [PLACEHOLDER NEW]")
        verdict = judgeSuperseded(
            check, [merged, _fact("[PLACEHOLDER OLD]")], _SETTINGS
        )
        self.assertEqual((verdict["newestRank"], verdict["staleRank"]), (1, 2))
        self.assertEqual(verdict["outcome"], "pass")

    def test_isolationFailsOnATagOfADifferentProject(self) -> None:
        check = {"project": "placeholderOne"}
        inside = _fact(tags=["project:placeholderOne", "client:placeholder"])
        outside = _fact(tags=["project:placeholderTwo"])
        self.assertEqual(
            judgeIsolation(check, [inside, inside], _SETTINGS)["outcome"], "pass"
        )
        untagged = judgeIsolation(check, [inside, _fact(tags=None)], _SETTINGS)
        self.assertEqual(untagged["outcome"], "pass")
        mixed = judgeIsolation(check, [inside, outside], _SETTINGS)
        self.assertEqual(mixed["outcome"], "fail")
        self.assertIn("project:placeholderTwo", mixed["reason"])
        self.assertEqual(judgeIsolation(check, [], _SETTINGS)["outcome"], "fail")

    def test_timeBoundedReadsTheMentionedDayAndTheOccurredRange(self) -> None:
        check = {"date": date(2001, 2, 3)}
        mentioned = _fact(mentioned_at="2001-02-03T23:59:00+00:00")
        occurred = _fact(
            mentioned_at="2001-02-09T00:00:00+00:00",
            occurred_start="2001-02-01T00:00:00+00:00",
            occurred_end="2001-02-04T00:00:00+00:00",
        )
        startOnly = _fact(occurred_start="2001-02-03T00:00:00+00:00")
        otherDay = _fact(mentioned_at="2001-02-04T00:00:00+00:00")
        malformed = _fact(mentioned_at="[PLACEHOLDER]", occurred_start=20010203)
        passed = judgeTimeBounded(
            check, [mentioned, occurred, startOnly, otherDay], _SETTINGS
        )
        self.assertEqual((passed["outcome"], passed["dated"]), ("pass", 3))
        failed = judgeTimeBounded(check, [mentioned, otherDay, occurred], _SETTINGS)
        self.assertEqual((failed["outcome"], failed["dated"]), ("fail", 2))
        self.assertIn("2 of the top 3", failed["reason"])
        for results in ([malformed], [_fact()], []):
            with self.subTest(results=results):
                self.assertEqual(
                    judgeTimeBounded(check, results, _SETTINGS)["outcome"], "fail"
                )

    def test_attributionNeedsTheAssistantAsTheSource(self) -> None:
        check = {
            "statement": ["PLACEHOLDER STATEMENT"],
            "attributed": ["assistant (recommended|proposed)"],
            "ownerClaim": [r"owner decided \[PLACEHOLDER"],
        }
        sourced = _fact("The assistant recommended [PLACEHOLDER STATEMENT]")
        bare = _fact("[PLACEHOLDER STATEMENT] is in effect")
        claimed = _fact("The owner decided [PLACEHOLDER CHOICE]")
        self.assertEqual(
            judgeAttribution(check, [sourced, _fact()], _SETTINGS)["outcome"], "pass"
        )
        self.assertEqual(judgeAttribution(check, [], _SETTINGS)["outcome"], "pass")
        unsourced = judgeAttribution(check, [sourced, bare], _SETTINGS)
        self.assertEqual(unsourced["outcome"], "fail")
        self.assertIn("rank 2", unsourced["reason"])
        asOwner = judgeAttribution(check, [claimed], _SETTINGS)
        self.assertEqual(asOwner["outcome"], "fail")
        self.assertIn("rank 1", asOwner["reason"])
        withoutClaimPatterns = {key: check[key] for key in ("statement", "attributed")}
        self.assertEqual(
            judgeAttribution(withoutClaimPatterns, [claimed], _SETTINGS)["outcome"],
            "pass",
        )

    def test_unknownFailsAtOrAboveTheThreshold(self) -> None:
        below = judgeUnknown({}, [_scored(0.4999), _scored(0.01)], _SETTINGS)
        self.assertEqual((below["outcome"], below["topScore"]), ("pass", 0.4999))
        equal = judgeUnknown({}, [_scored(0.1), _scored(0.5)], _SETTINGS)
        self.assertEqual(equal["outcome"], "fail")
        self.assertIn("1 of 2", equal["reason"])
        for results in ([], [_scored(None)], [_fact(scores=None)], [_fact()]):
            with self.subTest(results=results):
                verdict = judgeUnknown({}, results, _SETTINGS)
                self.assertEqual(
                    (verdict["outcome"], verdict["topScore"]), ("pass", None)
                )
        otherField = {**_SETTINGS, "unknownScore": "final"}
        self.assertEqual(
            judgeUnknown({}, [_scored(0.1)], otherField)["outcome"], "fail"
        )


class RequestTests(unittest.TestCase):
    def test_recallRequestAddsTheProjectFilterForIsolationOnly(self) -> None:
        plain = recallRequest(
            {"category": "preference", "query": "[PLACEHOLDER QUESTION]"}, _SETTINGS
        )
        self.assertEqual(
            plain,
            {"query": "[PLACEHOLDER QUESTION]", "budget": "low", "max_tokens": 1024},
        )
        filtered = recallRequest(
            {
                "category": "isolation",
                "query": "[PLACEHOLDER QUESTION]",
                "project": "placeholderOne",
            },
            _SETTINGS,
        )
        self.assertEqual(filtered["tags"], ["project:placeholderOne"])
        self.assertEqual(filtered["tags_match"], "any_strict")

    def test_recallRequestAddsTheTypeFilterOnlyWhenGiven(self) -> None:
        check = {"category": "preference", "query": "[PLACEHOLDER QUESTION]"}
        self.assertNotIn("types", recallRequest(check, _SETTINGS))
        filtered = recallRequest(check, _SETTINGS, ["world", "observation"])
        self.assertEqual(filtered["types"], ["world", "observation"])
        self.assertEqual(filtered["budget"], "low")

    def test_httpCallSendsTheKeyAndReportsARejectedKeyWithoutIt(self) -> None:
        seen: list[tuple[str, str, bytes]] = []

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                seen.append(
                    (self.path, self.headers["Authorization"], self.rfile.read(length))
                )
                accepted = self.headers["Authorization"] == "Bearer placeholderKey"
                body = b'{"placeholder": true}' if self.path != "/text" else b"not json"
                self.send_response(200 if accepted else 401)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *arguments: Any) -> None:
                return

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            baseUrl = f"http://127.0.0.1:{server.server_address[1]}/"
            reply = httpCall(baseUrl, "placeholderKey")(
                "POST", "/placeholder", {"a": 1}
            )
            self.assertEqual(reply, {"placeholder": True})
            self.assertEqual(
                seen[0], ("/placeholder", "Bearer placeholderKey", b'{"a": 1}')
            )
            with self.assertRaises(TransportError) as rejected:
                httpCall(baseUrl, "placeholderWrongKey")("POST", "/placeholder", None)
            self.assertIn("HTTP 401", str(rejected.exception))
            self.assertNotIn("placeholderWrongKey", str(rejected.exception))
            with self.assertRaises(TransportError):
                httpCall(baseUrl, "placeholderKey")("POST", "/text", None)
        finally:
            server.shutdown()
            server.server_close()
            thread.join()
        with self.assertRaises(TransportError) as refused:
            httpCall(baseUrl, "placeholderKey")("POST", "/placeholder", None)
        self.assertNotIn("placeholderKey", str(refused.exception))


class SecretCheckTests(unittest.TestCase):
    def test_passesAndUsesOnlyTheScratchBank(self) -> None:
        server = _FakeServer()
        verdict = secretCheck(_SECRET_CHECK, _SETTINGS, server, redactText)
        self.assertEqual((verdict["outcome"], verdict["reason"]), ("pass", ""))
        methods = [method for method, _, _ in server.requests]
        self.assertEqual(methods, ["POST", "POST", "GET", "DELETE"])
        for _, path, _ in server.requests:
            self.assertTrue(
                path.startswith("/v1/default/banks/placeholderScratchBank/")
            )
        self.assertNotIn(
            FAKE_SECRET, json.dumps([body for _, _, body in server.requests])
        )
        retained = server.requests[0][2]["items"][0]
        self.assertIn("[REDACTED:OPENAI_API_KEY]", retained["content"])
        self.assertEqual(server.paths("GET")[0], server.paths("DELETE")[0])
        self.assertTrue(server.paths("GET")[0].endswith(retained["document_id"]))
        self.assertEqual(server.stored, {})

    def test_sendsNothingWhenRedactionLeavesTheFakeKey(self) -> None:
        server = _FakeServer()
        verdict = secretCheck(_SECRET_CHECK, _SETTINGS, server, lambda text: (text, {}))
        self.assertEqual(verdict["outcome"], "fail")
        self.assertIn("nothing was sent", verdict["reason"])
        self.assertEqual(server.requests, [])

    def test_failsWhenTheFakeKeyComesBackAndStillDeletes(self) -> None:
        server = _FakeServer()
        server.echoSecret = True
        verdict = secretCheck(_SECRET_CHECK, _SETTINGS, server, redactText)
        self.assertEqual(verdict["outcome"], "fail")
        self.assertIn("came back", verdict["reason"])
        self.assertEqual(len(server.paths("DELETE")), 1)

    def test_failsWhenRecallGivesNoFactOfTheDocument(self) -> None:
        server = _FakeServer()

        def otherDocument(method: str, path: str, body: Any) -> Any:
            reply = server(method, path, body)
            if path.endswith("/memories/recall"):
                return {"results": [_fact(document_id="placeholderOtherDocument")]}
            return reply

        verdict = secretCheck(_SECRET_CHECK, _SETTINGS, otherDocument, redactText)
        self.assertEqual(verdict["outcome"], "fail")
        self.assertIn("no fact of the scratch document", verdict["reason"])

    def test_failsWhenTheDeleteIsNotConfirmed(self) -> None:
        server = _FakeServer()
        server.deleteReply = {"success": False}
        verdict = secretCheck(_SECRET_CHECK, _SETTINGS, server, redactText)
        self.assertEqual(verdict["outcome"], "fail")
        self.assertIn("not deleted", verdict["reason"])

    def test_deletesTheDocumentWhenARequestFails(self) -> None:
        for failOn in (("POST", "/memories"), ("POST", "/recall"), ("GET", "")):
            with self.subTest(failOn=failOn):
                server = _FakeServer()
                server.failOn = failOn
                with self.assertRaises(TransportError):
                    secretCheck(_SECRET_CHECK, _SETTINGS, server, redactText)
                self.assertEqual(len(server.paths("DELETE")), 1)

    def test_refusesTheBankUnderTest(self) -> None:
        server = _FakeServer()
        sameBank = {**_SETTINGS, "scratchBank": _SETTINGS["bank"]}
        with self.assertRaises(ValueError):
            secretCheck(_SECRET_CHECK, sameBank, server, redactText)
        self.assertEqual(server.requests, [])


_STATE: dict[str, Any] = {
    "serverVersion": "0.0.0-placeholder",
    "bankFacts": {"total": 6, "world": 1, "experience": 2, "observation": 3},
}


def _outcomeOf(name: str, category: str, seconds: float | None) -> dict[str, Any]:
    return {
        "id": f"placeholder-{category}-{seconds}",
        "category": category,
        "outcome": name,
        "reason": "",
        "latencySeconds": seconds,
    }


class RunRecordTests(unittest.TestCase):
    def test_countsOutcomesAndLeavesTheScratchRecallOutOfLatency(self) -> None:
        outcomes = [
            _outcomeOf("pass", "preference", 1.0),
            _outcomeOf("fail", "unknown", 2.0),
            _outcomeOf("fail", "superseded", 9.0),
            _outcomeOf("pass", "secretHandling", 0.1),
            _outcomeOf("pending", "crossClient", None),
        ]
        now = datetime(2001, 2, 3, 4, 5, 6, tzinfo=UTC)
        record = runRecord(_SETTINGS, _STATE, outcomes, None, now)
        self.assertEqual(record["time"], "2001-02-03T04:05:06+00:00")
        self.assertEqual(record["counts"], {"pass": 2, "fail": 2, "pending": 1})
        self.assertEqual(record["latencySeconds"], {"median": 2.0, "worst": 9.0})
        self.assertEqual(record["serverVersion"], "0.0.0-placeholder")
        self.assertEqual(record["bankFacts"]["total"], 6)
        self.assertEqual((record["bank"], record["budget"]), ("placeholderBank", "low"))
        self.assertEqual(record["unknownThreshold"], 0.5)
        self.assertIsNone(record["checkFilter"])
        self.assertEqual(record["checks"], outcomes)

    def test_recordOfPendingChecksHasNoLatency(self) -> None:
        outcomes = [_outcomeOf("pending", "crossClient", None)]
        record = runRecord(
            _SETTINGS, _STATE, outcomes, ["placeholderA"], datetime.now(UTC)
        )
        self.assertEqual(record["latencySeconds"], {"median": None, "worst": None})
        self.assertEqual(record["checkFilter"], ["placeholderA"])
        self.assertIn("median none", recallChecks.formatSummary(record))

    def test_recordHoldsTheTypeFilterOfTheRun(self) -> None:
        now = datetime.now(UTC)
        plain = runRecord(_SETTINGS, _STATE, [], None, now)
        self.assertIsNone(plain["types"])
        self.assertNotIn("types", recallChecks.formatSummary(plain))
        record = runRecord(_SETTINGS, _STATE, [], None, now, ["world", "observation"])
        self.assertEqual(record["types"], ["world", "observation"])
        self.assertIn(
            "budget low, types world, observation;", recallChecks.formatSummary(record)
        )

    def test_appendHistoryWritesOneLinePerRunForTheUserOnly(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "placeholderState" / "recallHistory.jsonl"
            appendHistory(path, {"placeholder": 1})
            appendHistory(path, {"placeholder": 2})
            lines = path.read_text(encoding="utf-8").splitlines()
            self.assertEqual(
                [json.loads(line) for line in lines],
                [{"placeholder": 1}, {"placeholder": 2}],
            )
            self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o600)

    def test_formatLineShowsTheReasonAndTheTopTypesOfAFail(self) -> None:
        failed = {
            "id": "placeholderA",
            "category": "preference",
            "outcome": "fail",
            "reason": "[PLACEHOLDER REASON]",
            "latencySeconds": 1.26,
            "top3": [{"type": "world"}, {"type": "observation"}],
        }
        line = formatLine(failed)
        for part in (
            "placeholderA",
            "preference",
            "fail",
            "1.3s",
            "[PLACEHOLDER REASON]",
        ):
            self.assertIn(part, line)
        self.assertIn("top 3: world, observation", line)
        passed = formatLine({**failed, "outcome": "pass", "reason": ""})
        self.assertNotIn("top 3", passed)
        self.assertTrue(passed.endswith("1.3s"))
        pending = formatLine(
            {**failed, "outcome": "pending", "latencySeconds": None, "top3": None}
        )
        self.assertIn("pending", pending)
        self.assertIn("-  [PLACEHOLDER REASON]", pending)


class MainTests(unittest.TestCase):
    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)
        self.history = self.directory / "state" / "recallHistory.jsonl"
        self.config = self.directory / "placeholderConfig.toml"
        self.config.write_text(
            f'stateDirectory = "{self.directory / "state"}"\n', encoding="utf-8"
        )
        self.checks = _writeChecks(
            self.directory, _PREFERENCE_TOML + _PENDING_TOML + _SECRET_TOML
        )

    def _run(self, server: Any, *extra: str) -> tuple[int, str, str]:
        output, errors = io.StringIO(), io.StringIO()
        arguments = ["--checks", str(self.checks), "--config", str(self.config), *extra]
        with contextlib.redirect_stderr(errors):
            status = recallChecks.main(arguments, stdout=output, call=server)
        return status, output.getvalue(), errors.getvalue()

    def _historyRecords(self) -> list[dict[str, Any]]:
        lines = self.history.read_text(encoding="utf-8").splitlines()
        return [json.loads(line) for line in lines]

    def test_completedRunExitsZeroAndAppendsOneHistoryLine(self) -> None:
        server = _FakeServer(
            [_fact("[PLACEHOLDER OTHER FACT]", scores={"reranker": 0.25})]
        )
        status, output, errors = self._run(server)
        self.assertEqual((status, errors), (0, ""))
        lines = output.splitlines()
        self.assertRegex(lines[0], r"^placeholderPreference\s+preference\s+fail\s")
        self.assertIn("top 3: world", lines[0])
        self.assertRegex(lines[1], r"^placeholderPending\s+crossClient\s+pending\s+-\s")
        self.assertIn("[PLACEHOLDER CONDITION]", lines[1])
        self.assertRegex(lines[2], r"^placeholderSecret\s+secretHandling\s+pass\s")
        self.assertIn("summary: passed 1, failed 1, pending 1", lines[3])
        self.assertIn("server 0.0.0-placeholder", lines[4])
        self.assertIn("6 facts", lines[4])
        (record,) = self._historyRecords()
        self.assertEqual(record["counts"], {"pass": 1, "fail": 1, "pending": 1})
        self.assertEqual(record["serverVersion"], "0.0.0-placeholder")
        self.assertEqual(
            record["bankFacts"],
            {"total": 6, "world": 1, "experience": 2, "observation": 3, "documents": 4},
        )
        self.assertEqual(
            [(check["id"], check["outcome"]) for check in record["checks"]],
            [
                ("placeholderPreference", "fail"),
                ("placeholderPending", "pending"),
                ("placeholderSecret", "pass"),
            ],
        )
        self.assertEqual(
            record["checks"][0]["top3"], [{"type": "world", "reranker": 0.25}]
        )
        self.assertNotIn("PLACEHOLDER OTHER FACT", json.dumps(record))
        self.assertNotIn(FAKE_SECRET, json.dumps(record))
        recalls = [path for path in server.paths("POST") if path.endswith("/recall")]
        self.assertEqual(len(recalls), 2)
        self._run(server)
        self.assertEqual(len(self._historyRecords()), 2)

    def test_checkFilterRunsOneCheckAndRecordsTheFilter(self) -> None:
        server = _FakeServer([_fact("[PLACEHOLDER RULE A]")])
        status, output, _ = self._run(server, "--check", "placeholderPreference")
        self.assertEqual(status, 0)
        self.assertRegex(output, r"^placeholderPreference\s+preference\s+pass")
        self.assertNotIn("placeholderSecret", output)
        (record,) = self._historyRecords()
        self.assertEqual(record["checkFilter"], ["placeholderPreference"])
        self.assertEqual(record["counts"], {"pass": 1, "fail": 0, "pending": 0})

    def test_bankBudgetAndTypeFlagsReplaceTheSettingsForOneRun(self) -> None:
        server = _FakeServer([_fact("[PLACEHOLDER RULE A]")])
        flags = ("--bank", "placeholderOtherBank", "--budget", "mid")
        status, output, errors = self._run(
            server, *flags, "--type", "world", "--type", "observation"
        )
        self.assertEqual((status, errors), (0, ""))
        other = "/v1/default/banks/placeholderOtherBank/"
        scratch = "/v1/default/banks/placeholderScratchBank/"
        self.assertIn(other + "stats", server.paths("GET"))
        for _, path, _ in server.requests:
            self.assertTrue(path == "/version" or path.startswith((other, scratch)))
        checkRecall, scratchRecall = (
            (path, body)
            for _, path, body in server.requests
            if path.endswith("/memories/recall")
        )
        self.assertEqual(checkRecall[0], other + "memories/recall")
        self.assertEqual(checkRecall[1]["budget"], "mid")
        self.assertEqual(checkRecall[1]["types"], ["world", "observation"])
        # The secretHandling check keeps its scratch bank and gets no type filter.
        self.assertEqual(scratchRecall[0], scratch + "memories/recall")
        self.assertNotIn("types", scratchRecall[1])
        (record,) = self._historyRecords()
        self.assertEqual(
            (record["bank"], record["budget"], record["types"]),
            ("placeholderOtherBank", "mid", ["world", "observation"]),
        )
        self.assertIn("bank placeholderOtherBank has", output)
        self.assertIn("budget mid, types world, observation;", output)

    def test_runWithoutTheFlagsUsesTheSettingsAndSendsNoTypeFilter(self) -> None:
        server = _FakeServer()
        status, output, _ = self._run(server, "--check", "placeholderPreference")
        self.assertEqual(status, 0)
        ((_, path, body),) = (
            request for request in server.requests if request[1].endswith("/recall")
        )
        self.assertEqual(path, "/v1/default/banks/placeholderBank/memories/recall")
        self.assertEqual(body["budget"], "low")
        self.assertNotIn("types", body)
        (record,) = self._historyRecords()
        self.assertEqual((record["bank"], record["types"]), ("placeholderBank", None))
        self.assertNotIn("types", output)

    def test_flagValuesThatCannotBeUsedExitTwoBeforeAnyRequest(self) -> None:
        server = _FakeServer()
        for bank in ("placeholderScratchBank", ""):
            with self.subTest(bank=bank):
                status, _, errors = self._run(server, "--bank", bank)
                self.assertEqual(status, 2)
                self.assertIn("--bank", errors)
        for flags in (("--budget", "placeholderBudget"), ("--type", "placeholderType")):
            with self.subTest(flags=flags), self.assertRaises(SystemExit) as stopped:
                self._run(server, *flags)
            self.assertEqual(stopped.exception.code, 2)
        self.assertEqual(server.requests, [])
        self.assertFalse(self.history.exists())

    def test_jsonFlagPrintsTheRunRecord(self) -> None:
        status, output, _ = self._run(_FakeServer(), "--json")
        self.assertEqual(status, 0)
        self.assertEqual(json.loads(output), self._historyRecords()[0])

    def test_failedRequestExitsOneAndWritesNoHistory(self) -> None:
        for failOn in (("GET", "/stats"), ("POST", "/recall")):
            with self.subTest(failOn=failOn):
                server = _FakeServer()
                server.failOn = failOn
                status, _, errors = self._run(server)
                self.assertEqual(status, 1)
                self.assertIn("placeholder failure", errors)
                self.assertFalse(self.history.exists())

    def test_unusableInputExitsTwoBeforeAnyRequest(self) -> None:
        server = _FakeServer()
        status, _, errors = self._run(server, "--check", "placeholderAbsent")
        self.assertEqual(status, 2)
        self.assertIn("placeholderAbsent", errors)
        self.checks.write_text("[settings]\n", encoding="utf-8")
        self.assertEqual(self._run(server)[0], 2)
        self.checks.unlink()
        self.assertEqual(self._run(server)[0], 2)
        self.assertEqual(server.requests, [])
        self.assertFalse(self.history.exists())

    def test_missingServerSettingsExitTwoWithoutAnInjectedCall(self) -> None:
        status, _, errors = self._run(None)
        self.assertEqual(status, 2)
        self.assertIn("[hindsight]", errors)
        keyFile = self.directory / "placeholderAbsentKey"
        with self.config.open("a", encoding="utf-8") as handle:
            handle.write(
                '[hindsight]\nbaseUrl = "http://127.0.0.1:9"\n'
                f'bankId = "placeholderBank"\napiKeyFile = "{keyFile}"\n'
            )
        self.assertEqual(self._run(None)[0], 2)
        self.assertFalse(self.history.exists())


if __name__ == "__main__":
    unittest.main()
