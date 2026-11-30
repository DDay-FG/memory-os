"""Tests for scripts/sessionSummaryModel.py.

A local stub HTTP server keeps one mental model in memory and answers the
five Hindsight 1.2.1 routes that the script calls. Every key, id, and text
is a labelled placeholder.
"""

from __future__ import annotations

import contextlib
import io
import json
import re
import tempfile
import threading
import unittest
from datetime import UTC, datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Self

from memoryOs.sessionStartContext import (
    MAX_CONTEXT_CHARACTERS,
    SUMMARY_MODEL_ID,
    buildContext,
)
from scripts import sessionSummaryModel
from scripts.sessionSummaryModel import main

_PLACEHOLDER_KEY = "placeholderApiKeyNotARealKey"
_PLACEHOLDER_BANK = "placeholderBank"
_MODELS = f"/v1/default/banks/{_PLACEHOLDER_BANK}/mental-models"
_MODEL = f"{_MODELS}/{SUMMARY_MODEL_ID}"
_OPERATIONS = f"/v1/default/banks/{_PLACEHOLDER_BANK}/operations"
# The server fills every trigger field that a request leaves out.
_TRIGGER_DEFAULTS: dict[str, Any] = {
    "budget": None,
    "mode": "full",
    "refresh_after_consolidation": False,
    "refresh_cron": None,
    "full_refresh_cron": None,
    "min_refresh_interval_seconds": None,
    "fact_types": None,
    "exclude_mental_models": False,
    "keep_trace": False,
}


class _Bank:
    """One bank of the stub: at most one mental model, and its operations."""

    def __init__(self, *, operationStatuses: tuple[str, ...] = ("completed",)) -> None:
        self.model: dict[str, Any] | None = None
        self.requests: list[tuple[str, str, Any]] = []
        self.authorizations: set[str | None] = set()
        self._operationStatuses = operationStatuses
        self._polls: dict[str, int] = {}
        bank = self

        class Handler(BaseHTTPRequestHandler):
            def _answer(self) -> None:
                length = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(length)) if length else None
                bank.requests.append((self.command, self.path, body))
                bank.authorizations.add(self.headers.get("Authorization"))
                status, reply = bank.answer(self.command, self.path, body)
                data = json.dumps(reply).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            do_GET = do_POST = do_PATCH = _answer

            def log_message(self, *arguments: object) -> None:
                pass

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._server.daemon_threads = True
        self.baseUrl = f"http://127.0.0.1:{self._server.server_address[1]}"

    def __enter__(self) -> Self:
        threading.Thread(
            target=self._server.serve_forever, args=(0.01,), daemon=True
        ).start()
        return self

    def __exit__(self, *arguments: object) -> None:
        self._server.shutdown()
        self._server.server_close()

    def _operation(self) -> dict[str, Any]:
        operationId = f"placeholder-operation-{len(self._polls) + 1}"
        self._polls[operationId] = 0
        return {"operation_id": operationId, "status": "queued"}

    def answer(self, method: str, path: str, body: Any) -> tuple[int, Any]:
        if method == "GET" and path == f"{_MODEL}?detail=content":
            if self.model is None:
                return 404, {"detail": "[PLACEHOLDER NOT FOUND]"}
            return 200, self.model
        if method == "POST" and path == _MODELS:
            if self.model is not None:
                return 409, {"detail": "[PLACEHOLDER ALREADY EXISTS]"}
            self.model = {
                "id": body["id"],
                "bank_id": _PLACEHOLDER_BANK,
                "name": body["name"],
                "source_query": body["source_query"],
                "content": "[PLACEHOLDER SUMMARY]",
                "tags": body["tags"],
                "max_tokens": body["max_tokens"],
                "trigger": {**_TRIGGER_DEFAULTS, **body["trigger"]},
                "last_refreshed_at": "2026-01-01T00:00:00+00:00",
                "last_refresh_failed_at": None,
                "is_stale": False,
            }
            return 200, {"mental_model_id": body["id"], **self._operation()}
        if method == "PATCH" and path == _MODEL and self.model is not None:
            trigger = {**self.model["trigger"], **body.pop("trigger", {})}
            self.model.update(body, trigger=trigger)
            return 200, self.model
        if method == "POST" and path == f"{_MODEL}/refresh":
            if self.model is None:
                return 404, {"detail": "[PLACEHOLDER NOT FOUND]"}
            return 200, self._operation()
        if method == "GET" and path.startswith(f"{_OPERATIONS}/"):
            operationId = path.rsplit("/", 1)[1]
            index = min(self._polls[operationId], len(self._operationStatuses) - 1)
            self._polls[operationId] += 1
            return 200, {
                "operation_id": operationId,
                "status": self._operationStatuses[index],
                "error_message": None,
            }
        return 500, {"detail": "[PLACEHOLDER UNEXPECTED REQUEST]"}

    def writes(self) -> list[tuple[str, str]]:
        return [(method, path) for method, path, _ in self.requests if method != "GET"]


class _ScriptCase(unittest.TestCase):
    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.home = Path(temporary.name)

    def run_(self, bank: _Bank, command: str) -> tuple[int, dict[str, Any], str]:
        directory = self.home / ".config" / "memoryCapture"
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "config.toml").write_text(
            f'[hindsight]\nbaseUrl = "{bank.baseUrl}"\n'
            f'bankId = "{_PLACEHOLDER_BANK}"\n'
            'apiKeyFile = "~/.config/memoryCapture/hindsightApiKey"\n',
            encoding="utf-8",
        )
        (directory / "hindsightApiKey").write_text(_PLACEHOLDER_KEY, encoding="utf-8")
        stdout, stderr = io.StringIO(), io.StringIO()
        with contextlib.redirect_stderr(stderr):
            status = main([command], stdout=stdout, home=self.home, pollSeconds=0.01)
        printed = stdout.getvalue() + stderr.getvalue()
        self.assertNotIn(_PLACEHOLDER_KEY, printed)
        self.assertNotIn("PLACEHOLDER SUMMARY", printed)
        result = json.loads(stdout.getvalue()) if stdout.getvalue() else {}
        return status, result, stderr.getvalue()


class EnsureTests(_ScriptCase):
    def test_createsTheModelWhenTheBankHasNone(self) -> None:
        with _Bank(operationStatuses=("pending", "processing", "completed")) as bank:
            status, result, _ = self.run_(bank, "ensure")
        self.assertEqual(status, 0)
        self.assertEqual(result["action"], "created")
        self.assertEqual(result["id"], SUMMARY_MODEL_ID)
        self.assertEqual(result["contentCharacters"], len("[PLACEHOLDER SUMMARY]"))
        self.assertEqual(result["lastRefreshedAt"], "2026-01-01T00:00:00+00:00")
        self.assertEqual(bank.writes(), [("POST", _MODELS)])
        created = next(body for method, _, body in bank.requests if method == "POST")
        self.assertEqual(
            created,
            {
                "id": SUMMARY_MODEL_ID,
                "name": sessionSummaryModel.MODEL_NAME,
                "source_query": sessionSummaryModel.SOURCE_QUERY,
                "tags": [],
                "max_tokens": sessionSummaryModel.MAX_TOKENS,
                "trigger": sessionSummaryModel.TRIGGER,
            },
        )
        self.assertIs(created["trigger"]["refresh_after_consolidation"], True)
        # One refresh reads about 300,000 tokens. At most one automatic
        # refresh in 3 hours keeps the daily total near the earlier level.
        self.assertEqual(created["trigger"]["min_refresh_interval_seconds"], 10800)
        self.assertEqual(bank.authorizations, {f"Bearer {_PLACEHOLDER_KEY}"})
        operationPolls = [
            path for _, path, _ in bank.requests if "/operations/" in path
        ]
        self.assertEqual(len(operationPolls), 3)

    def test_secondRunSendsNoWrite(self) -> None:
        with _Bank() as bank:
            self.run_(bank, "ensure")
            before = json.dumps(bank.model, sort_keys=True)
            del bank.requests[:]
            status, result, _ = self.run_(bank, "ensure")
            self.assertEqual(status, 0)
            self.assertEqual(result["action"], "unchanged")
            self.assertEqual(bank.writes(), [])
            self.assertEqual(json.dumps(bank.model, sort_keys=True), before)

    def test_changedDefinitionIsWrittenAndRefreshed(self) -> None:
        with _Bank() as bank:
            self.run_(bank, "ensure")
            assert bank.model is not None
            bank.model["source_query"] = "[PLACEHOLDER OLD SOURCE QUERY]"
            bank.model["trigger"]["refresh_after_consolidation"] = False
            del bank.requests[:]
            status, result, _ = self.run_(bank, "ensure")
            self.assertEqual(status, 0)
            self.assertEqual(result["action"], "updated")
            self.assertEqual(
                bank.writes(), [("PATCH", _MODEL), ("POST", f"{_MODEL}/refresh")]
            )
            self.assertEqual(
                bank.model["source_query"], sessionSummaryModel.SOURCE_QUERY
            )
            self.assertIs(bank.model["trigger"]["refresh_after_consolidation"], True)
            del bank.requests[:]
            self.assertEqual(self.run_(bank, "ensure")[1]["action"], "unchanged")
            self.assertEqual(bank.writes(), [])

    def test_failedCreationGivesStatus1(self) -> None:
        with _Bank(operationStatuses=("processing", "failed")) as bank:
            status, result, stderr = self.run_(bank, "ensure")
        self.assertEqual(status, 1)
        self.assertEqual(result, {})
        self.assertIn("failed", stderr)


class RefreshTests(_ScriptCase):
    def test_refreshStartsOneRefreshAndWaitsForIt(self) -> None:
        with _Bank(operationStatuses=("processing", "completed")) as bank:
            self.run_(bank, "ensure")
            del bank.requests[:]
            status, result, _ = self.run_(bank, "refresh")
            self.assertEqual(status, 0)
            self.assertEqual(result["action"], "refreshed")
            self.assertEqual(bank.writes(), [("POST", f"{_MODEL}/refresh")])
            self.assertEqual(
                [body for method, _, body in bank.requests if method == "POST"], [None]
            )

    def test_refreshWithoutAModelGivesStatus1(self) -> None:
        with _Bank() as bank:
            status, result, stderr = self.run_(bank, "refresh")
        self.assertEqual(status, 1)
        self.assertEqual(result, {})
        self.assertIn("404", stderr)

    def test_serverDownGivesStatus1(self) -> None:
        with _Bank() as bank:
            pass
        status, result, stderr = self.run_(bank, "ensure")
        self.assertEqual(status, 1)
        self.assertEqual(result, {})
        self.assertNotEqual(stderr, "")


if __name__ == "__main__":
    unittest.main()


class SourceQueryTests(unittest.TestCase):
    """The stored summary reaches every session. Its question keeps
    permissions, contact details, single-project rules, and status reports
    out of it, and it makes the server search for a decision that replaced an
    older rule."""

    def test_question_leaves_out_permissions_to_act(self) -> None:
        query = sessionSummaryModel.SOURCE_QUERY
        self.assertIn("No permission: write no bullet about who may", query)
        for action in ("commit", "push", "merge", "deploy", "go-ahead"):
            self.assertIn(action, query)

    def test_question_leaves_out_contact_details_and_other_people(self) -> None:
        query = sessionSummaryModel.SOURCE_QUERY
        self.assertIn("no phone number and no part of one", query)
        self.assertIn("no name of another person", query)

    def test_question_marks_old_items(self) -> None:
        self.assertIn("older than 90 days", sessionSummaryModel.SOURCE_QUERY)

    def test_question_asks_for_one_search_for_each_subject(self) -> None:
        """One search with the words of the question finds the old rule
        documents and misses a decision that has none of those words."""
        query = sessionSummaryModel.SOURCE_QUERY
        self.assertIn("Search the memory three times", query)
        for subject in (
            "standing rules and preferences",
            "changes of practice",
            "how their data is handled",
        ):
            self.assertIn(subject, query)

    def test_question_leaves_out_reports_of_assistant_work_and_of_tests(self) -> None:
        query = sessionSummaryModel.SOURCE_QUERY
        self.assertIn("what an assistant recommended, reported", query)
        self.assertIn("a report about the state or a test of a system", query)

    def test_question_gives_a_replaced_item_only_with_its_replacement(self) -> None:
        query = sessionSummaryModel.SOURCE_QUERY
        self.assertIn("'Replaces: ...'", query)
        self.assertIn("never give a replaced item as a rule of its own", query)
        self.assertIn("must say what the change ended", query)

    def test_question_holds_general_rules_and_no_single_preference(self) -> None:
        """A subject that the question names always gets a line. The question
        gives the tests for an item and names no item."""
        query = sessionSummaryModel.SOURCE_QUERY.lower()
        for subject in ("hardware_token", "typeface", "font", "provider", "message"):
            self.assertNotIn(subject, query)

    def test_answer_limit_of_the_question_fits_the_hook(self) -> None:
        """The hook cuts a summary that is longer than its room."""
        frame = len(buildContext("x", datetime(2026, 1, 1, tzinfo=UTC))) - 1
        room = MAX_CONTEXT_CHARACTERS - frame
        limit = re.search(
            r"whole answer under ([\d,]+) characters", sessionSummaryModel.SOURCE_QUERY
        )
        assert limit is not None
        self.assertLessEqual(int(limit.group(1).replace(",", "")), room)
