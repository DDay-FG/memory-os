from __future__ import annotations

import http.client
import io
import json
import unittest
from contextlib import redirect_stderr, redirect_stdout

from memoryOs.loopbackReview import LoopbackBindError
from memoryOs.memoryGateway import documentIdFor, turnKeyFor
from memoryOs.receiptStore import BackendStatusSummary, ReceiptStatusSummary
from scripts import reviewDoctrineCandidates as cli

CANARY = "CANARY-DOCTRINE-9b21"
PEER = "codex"
RECORDED_AT = "2026-09-01T18:04:11+00:00"

PREFERENCE_TEXT = f"I prefer {CANARY} in every answer."
RULE_TEXT = "Never rewrite my commit messages."


def _turnKey(turnId: str) -> str:
    return turnKeyFor(PEER, turnId)


def _summary(
    turnId: str,
    *,
    kind: str | None = "preference",
    bank: str | None = "doctrine",
    backendStatus: str = "confirmation_required",
    deletionState: str = "active",
    peer: str | None = PEER,
) -> ReceiptStatusSummary:
    return ReceiptStatusSummary(
        turnId=_turnKey(turnId),
        agentPeer=peer,
        status="stored_journal_only",
        deletionState=deletionState,
        createdAt=RECORDED_AT,
        updatedAt=RECORDED_AT,
        pendingOperation=None,
        pendingAttemptId=None,
        backends=(
            BackendStatusSummary(
                backend="hindsight",
                status=backendStatus,
                bank=bank,
                operationId=None,
                createdAt=RECORDED_AT,
                updatedAt=RECORDED_AT,
                backendId=documentIdFor(PEER, turnId),
                kind=kind,
                rejectionReason=None,
            ),
        ),
        contentHashPreview=None,
    )


def _record(turnId: str, userText: str) -> dict[str, object]:
    return {
        "recordId": _turnKey(turnId),
        "turnId": turnId,
        "agentPeer": PEER,
        "userText": userText,
        "assistantText": "acknowledged",
        "completedAt": RECORDED_AT,
    }


class _FakeReceiptStore:
    def __init__(self, summaries: tuple[ReceiptStatusSummary, ...]) -> None:
        self._summaries = summaries
        self.listCalls: list[tuple[str | None, int]] = []

    def listByStatus(
        self,
        status: str | None = None,
        *,
        backendStatus: str | None = None,
        limit: int = 100,
        includeContentHashPreview: bool = False,
    ) -> tuple[ReceiptStatusSummary, ...]:
        self.listCalls.append((backendStatus, limit))
        rows = [
            summary
            for summary in self._summaries
            if backendStatus is None
            or any(row.status == backendStatus for row in summary.backends)
        ]
        return tuple(rows[:limit])

    def backendStatusCounts(self, backend: str) -> dict[str, int]:
        counts: dict[str, int] = {}
        for summary in self._summaries:
            for row in summary.backends:
                if row.backend == backend:
                    counts[row.status] = counts.get(row.status, 0) + 1
        return counts


class _FakeJournal:
    def __init__(self, records: dict[str, object]) -> None:
        self._records = records
        self.calls: list[str] = []

    def get(self, recordId: str) -> dict[str, object] | None:
        self.calls.append(recordId)
        record = self._records.get(recordId)
        if isinstance(record, Exception):
            raise record
        return record  # type: ignore[return-value]


class _FakeGateway:
    def __init__(self, outcomes: dict[str, str] | None = None) -> None:
        self.approved: list[str] = []
        self.rejected: list[tuple[str, str]] = []
        self._outcomes = outcomes or {}

    def approveDoctrineCandidate(self, turnKey: str) -> dict[str, object]:
        self.approved.append(turnKey)
        return {
            "turnKey": turnKey,
            "status": self._outcomes.get(turnKey, "stored"),
            "bank": "doctrine",
            "kind": "preference",
        }

    def rejectDoctrineCandidate(
        self, turnKey: str, reasonCode: str
    ) -> dict[str, object]:
        self.rejected.append((turnKey, reasonCode))
        return {
            "turnKey": turnKey,
            "status": "owner_rejected",
            "bank": "doctrine",
            "kind": "preference",
            "reason": reasonCode,
        }


class _Client:
    def __init__(self, server: cli.DoctrineReviewServer) -> None:
        self.token = server.token
        self.port = server.port

    def request(
        self,
        method: str,
        path: str,
        body: object | None = None,
        *,
        token: str | None = "valid",
        origin: str | None = "valid",
    ) -> tuple[int, dict[str, str], object]:
        connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        headers: dict[str, str] = {}
        if token == "valid":
            headers[cli.TOKEN_HEADER] = self.token
        elif token is not None:
            headers[cli.TOKEN_HEADER] = token
        if method == "POST" and origin == "valid":
            headers["Origin"] = f"http://127.0.0.1:{self.port}"
        elif method == "POST" and origin is not None:
            headers["Origin"] = origin
        payload = None
        if body is not None:
            payload = json.dumps(body).encode("utf-8")
            headers["Content-Type"] = "application/json"
        connection.request(method, path, body=payload, headers=headers)
        response = connection.getresponse()
        raw = response.read()
        responseHeaders = {name.lower(): value for name, value in response.getheaders()}
        connection.close()
        decoded: object = raw
        kind = responseHeaders.get("content-type", "")
        if kind.startswith("application/json"):
            decoded = json.loads(raw.decode("utf-8"))
        elif kind.startswith("text/"):
            decoded = raw.decode("utf-8")
        return response.status, responseHeaders, decoded


def _fixture() -> tuple[_FakeReceiptStore, _FakeJournal]:
    summaries = (
        _summary("turn-present"),
        _summary("turn-absent"),
        _summary("turn-unreadable"),
        _summary("turn-rule", kind="rule"),
        _summary("turn-deleting", deletionState="deletion_pending"),
        _summary("turn-stored", backendStatus="stored"),
    )
    records: dict[str, object] = {
        _turnKey("turn-present"): _record("turn-present", PREFERENCE_TEXT),
        _turnKey("turn-rule"): _record("turn-rule", RULE_TEXT),
        _turnKey("turn-unreadable"): RuntimeError("journal is unavailable"),
    }
    return _FakeReceiptStore(summaries), _FakeJournal(records)


def _buildCandidates() -> list[dict[str, object]]:
    receipts, journal = _fixture()
    return cli.buildCandidates(receipts, journal)


class CandidateListingTests(unittest.TestCase):
    def test_the_sentence_is_carried_only_for_a_present_record(self) -> None:
        candidates = _buildCandidates()
        byKey = {candidate["turnKey"]: candidate for candidate in candidates}
        self.assertEqual(len(candidates), 4)
        self.assertNotIn(_turnKey("turn-deleting"), byKey)
        self.assertNotIn(_turnKey("turn-stored"), byKey)

        present = byKey[_turnKey("turn-present")]
        self.assertEqual(present["state"], "ready")
        self.assertEqual(present["sentence"], f"I prefer {CANARY} in every answer.")
        self.assertEqual(present["journalStatus"], "record_present")
        self.assertEqual(present["bank"], "doctrine")
        self.assertEqual(present["kind"], "preference")
        self.assertEqual(present["agentPeer"], PEER)
        self.assertEqual(present["recordedAt"], RECORDED_AT)
        self.assertTrue(present["approvable"])

        absent = byKey[_turnKey("turn-absent")]
        self.assertEqual(absent["state"], "record_unavailable")
        self.assertIsNone(absent["sentence"])
        self.assertEqual(absent["journalStatus"], "record_missing")
        self.assertFalse(absent["approvable"])

        unreadable = byKey[_turnKey("turn-unreadable")]
        self.assertEqual(unreadable["state"], "record_unavailable")
        self.assertIsNone(unreadable["sentence"])
        self.assertEqual(unreadable["journalStatus"], "journal_error")
        self.assertFalse(unreadable["approvable"])

        rule = byKey[_turnKey("turn-rule")]
        self.assertEqual(rule["state"], "ready")
        self.assertEqual(rule["kind"], "rule")
        self.assertEqual(rule["sentence"], RULE_TEXT)

    def test_a_class_the_policy_no_longer_selects_is_not_approvable(self) -> None:
        receipts = _FakeReceiptStore((_summary("turn-present", kind="rule"),))
        journal = _FakeJournal(
            {_turnKey("turn-present"): _record("turn-present", PREFERENCE_TEXT)}
        )
        candidate = cli.buildCandidates(receipts, journal)[0]
        self.assertEqual(candidate["state"], "policy_mismatch")
        self.assertIsNone(candidate["sentence"])
        self.assertFalse(candidate["approvable"])

    def test_a_queue_row_without_a_class_is_not_approvable(self) -> None:
        receipts = _FakeReceiptStore((_summary("turn-present", kind=None),))
        journal = _FakeJournal(
            {_turnKey("turn-present"): _record("turn-present", PREFERENCE_TEXT)}
        )
        candidate = cli.buildCandidates(receipts, journal)[0]
        self.assertEqual(candidate["state"], "policy_mismatch")
        self.assertIsNone(candidate["sentence"])
        self.assertEqual(journal.calls, [])

    def test_a_record_for_another_turn_is_a_mismatch(self) -> None:
        receipts = _FakeReceiptStore((_summary("turn-present"),))
        journal = _FakeJournal(
            {_turnKey("turn-present"): _record("turn-other", PREFERENCE_TEXT)}
        )
        candidate = cli.buildCandidates(receipts, journal)[0]
        self.assertEqual(candidate["state"], "record_mismatch")
        self.assertIsNone(candidate["sentence"])


class ServerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.gateway = _FakeGateway()
        self.server = cli.DoctrineReviewServer(
            _buildCandidates(),
            gateway=self.gateway,
            port=0,
            journalLocation="local",
        )
        self.server.start()
        self.addCleanup(self.server.stop)
        self.client = _Client(self.server)

    def test_a_non_loopback_bind_is_refused(self) -> None:
        with self.assertRaises(LoopbackBindError):
            cli.DoctrineReviewServer(
                [],
                gateway=self.gateway,
                port=0,
                journalLocation="local",
                bindHost="0.0.0.0",
            )

    def test_the_page_carries_the_token_and_no_candidate_text(self) -> None:
        status, headers, page = self.client.request("GET", "/", token=None)
        self.assertEqual(status, 200)
        assert isinstance(page, str)
        self.assertIn(self.server.token, page)
        self.assertNotIn(CANARY, page)
        self.assertIn("no-store", headers["cache-control"])
        self.assertIn("default-src 'none'", headers["content-security-policy"])
        status, _, script = self.client.request("GET", "/app.js", token=None)
        self.assertEqual(status, 200)
        assert isinstance(script, str)
        self.assertNotIn(CANARY, script)
        self.assertNotIn(self.server.token, script)

    def test_every_api_call_requires_the_token(self) -> None:
        status, _, payload = self.client.request("GET", "/api/state", token=None)
        self.assertEqual(status, 403)
        self.assertEqual(payload, {"error": "token_required", "status": "error"})
        status, _, payload = self.client.request("GET", "/api/state", token="x" * 43)
        self.assertEqual(status, 403)
        key = _turnKey("turn-present")
        status, _, _ = self.client.request(
            "GET", f"/api/candidate?key={key}", token=None
        )
        self.assertEqual(status, 403)
        status, _, _ = self.client.request(
            "POST",
            "/api/decision",
            {"turnKey": key, "decision": "reject", "reason": "other"},
            token=None,
        )
        self.assertEqual(status, 403)
        self.assertEqual(self.gateway.rejected, [])

    def test_a_post_requires_a_loopback_origin(self) -> None:
        key = _turnKey("turn-present")
        body = {"turnKey": key, "decision": "reject", "reason": "other"}
        status, _, payload = self.client.request(
            "POST", "/api/decision", body, origin=None
        )
        self.assertEqual(status, 403)
        self.assertEqual(payload, {"error": "origin_rejected", "status": "error"})
        status, _, _ = self.client.request(
            "POST", "/api/decision", body, origin="http://evil.example"
        )
        self.assertEqual(status, 403)
        self.assertEqual(self.gateway.rejected, [])

    def test_state_and_candidate_reads_are_bounded(self) -> None:
        status, _, payload = self.client.request("GET", "/api/state")
        self.assertEqual(status, 200)
        assert isinstance(payload, dict)
        self.assertEqual(len(payload["queue"]), 4)
        self.assertEqual(payload["counts"]["pendingCount"], 4)
        self.assertEqual(payload["counts"]["recordAvailableCount"], 2)
        self.assertEqual(payload["counts"]["approvableCount"], 2)
        self.assertEqual(payload["journalLocation"], "local")
        self.assertNotIn(CANARY, json.dumps(payload))

        key = _turnKey("turn-present")
        status, _, payload = self.client.request("GET", f"/api/candidate?key={key}")
        self.assertEqual(status, 200)
        assert isinstance(payload, dict)
        self.assertEqual(payload["sentence"], f"I prefer {CANARY} in every answer.")
        self.assertEqual(payload["queueIndex"], 0)
        status, _, payload = self.client.request("GET", "/api/candidate?key=bad")
        self.assertEqual(status, 400)
        status, _, payload = self.client.request(
            "GET", f"/api/candidate?key={_turnKey('turn-unknown')}"
        )
        self.assertEqual(status, 404)

    def test_approve_calls_the_gateway_once_and_surfaces_the_status(self) -> None:
        key = _turnKey("turn-present")
        status, _, payload = self.client.request(
            "POST", "/api/decision", {"turnKey": key, "decision": "approve"}
        )
        self.assertEqual(status, 200)
        assert isinstance(payload, dict)
        self.assertEqual(payload["outcome"], "stored")
        self.assertEqual(payload["counts"]["approvedCount"], 1)
        self.assertEqual(payload["counts"]["remainingCount"], 3)
        self.assertEqual(self.gateway.approved, [key])
        self.assertEqual(self.gateway.rejected, [])
        self.assertNotIn(CANARY, json.dumps(payload))

        status, _, payload = self.client.request("GET", f"/api/candidate?key={key}")
        self.assertEqual(payload["outcome"], "stored")

    def test_reject_calls_the_gateway_once_with_the_reason(self) -> None:
        key = _turnKey("turn-absent")
        status, _, payload = self.client.request(
            "POST",
            "/api/decision",
            {"turnKey": key, "decision": "reject", "reason": "not_durable"},
        )
        self.assertEqual(status, 200)
        assert isinstance(payload, dict)
        self.assertEqual(payload["outcome"], "owner_rejected")
        self.assertEqual(payload["counts"]["rejectedCount"], 1)
        self.assertEqual(self.gateway.rejected, [(key, "not_durable")])
        self.assertEqual(self.gateway.approved, [])

    def test_reject_validates_the_reason_code(self) -> None:
        key = _turnKey("turn-present")
        for reason in (None, "", "made_up", 7):
            with self.subTest(reason=reason):
                status, _, payload = self.client.request(
                    "POST",
                    "/api/decision",
                    {"turnKey": key, "decision": "reject", "reason": reason},
                )
                self.assertEqual(status, 400)
                self.assertEqual(
                    payload, {"error": "invalid_reason", "status": "error"}
                )
        self.assertEqual(self.gateway.rejected, [])

    def test_approve_is_refused_for_a_record_that_is_not_available(self) -> None:
        for turnId in ("turn-absent", "turn-unreadable"):
            with self.subTest(turnId=turnId):
                status, _, payload = self.client.request(
                    "POST",
                    "/api/decision",
                    {"turnKey": _turnKey(turnId), "decision": "approve"},
                )
                self.assertEqual(status, 409)
                self.assertEqual(
                    payload, {"error": "record_required", "status": "error"}
                )
        self.assertEqual(self.gateway.approved, [])

    def test_a_malformed_decision_is_refused(self) -> None:
        key = _turnKey("turn-present")
        cases = [
            ({"turnKey": "bad", "decision": "approve"}, "invalid_request"),
            ({"turnKey": key, "decision": "maybe"}, "invalid_request"),
            (
                {"turnKey": _turnKey("turn-unknown"), "decision": "approve"},
                "unknown_candidate",
            ),
        ]
        for body, code in cases:
            with self.subTest(body=body):
                status, _, payload = self.client.request("POST", "/api/decision", body)
                self.assertIn(status, (400, 404))
                self.assertEqual(payload["error"], code)
        self.assertEqual(self.gateway.approved, [])

    def test_a_gateway_failure_stays_content_free(self) -> None:
        class _FailingGateway:
            def approveDoctrineCandidate(self, turnKey: str) -> dict[str, object]:
                raise RuntimeError(f"boom {CANARY}")

            def rejectDoctrineCandidate(
                self, turnKey: str, reasonCode: str
            ) -> dict[str, object]:
                raise RuntimeError(f"boom {CANARY}")

        server = cli.DoctrineReviewServer(
            _buildCandidates(),
            gateway=_FailingGateway(),
            port=0,
            journalLocation="local",
        )
        server.start()
        try:
            client = _Client(server)
            status, _, payload = client.request(
                "POST",
                "/api/decision",
                {"turnKey": _turnKey("turn-present"), "decision": "approve"},
            )
            self.assertEqual(status, 500)
            self.assertEqual(payload, {"error": "gateway_error", "status": "error"})
        finally:
            server.stop()


class CommandTests(unittest.TestCase):
    def test_status_prints_content_free_counts_without_a_key(self) -> None:
        receipts, journal = _fixture()
        stdout = io.StringIO()
        stderr = io.StringIO()
        code = cli.main(
            ["status"],
            receipts=receipts,
            journal=journal,
            stdout=stdout,
            stderr=stderr,
        )
        self.assertEqual(code, 0, stderr.getvalue())
        payload = json.loads(stdout.getvalue())
        self.assertEqual(payload["status"], "ok")
        self.assertEqual(payload["pendingCount"], 4)
        self.assertEqual(payload["recordAvailableCount"], 2)
        self.assertEqual(payload["approvableCount"], 2)
        self.assertEqual(payload["journalErrorCount"], 1)
        self.assertEqual(payload["queueCounts"]["confirmation_required"], 5)
        self.assertNotIn(CANARY, stdout.getvalue())
        self.assertEqual(stderr.getvalue(), "")

    def test_status_reports_pending_rows_when_the_journal_cannot_open(self) -> None:
        receipts, _ = _fixture()
        stdout = io.StringIO()
        stderr = io.StringIO()

        class _DeadJournal:
            def get(self, recordId: str) -> dict[str, object] | None:
                raise RuntimeError("key is unavailable")

        code = cli.main(
            ["status"],
            receipts=receipts,
            journal=_DeadJournal(),
            stdout=stdout,
            stderr=stderr,
        )
        self.assertEqual(code, 0, stderr.getvalue())
        payload = json.loads(stdout.getvalue())
        self.assertEqual(payload["pendingCount"], 4)
        self.assertEqual(payload["recordAvailableCount"], 0)
        self.assertEqual(payload["journalErrorCount"], 4)

    def test_serve_prints_content_free_json_and_uses_the_hook(self) -> None:
        receipts, journal = _fixture()
        gateway = _FakeGateway()
        stdout = io.StringIO()
        stderr = io.StringIO()
        seen: list[str] = []

        def hook(server: cli.DoctrineReviewServer) -> None:
            client = _Client(server)
            _status, _, payload = client.request("GET", "/api/state")
            assert isinstance(payload, dict)
            seen.append(payload["counts"]["pendingCount"])
            client.request(
                "POST",
                "/api/decision",
                {
                    "turnKey": _turnKey("turn-absent"),
                    "decision": "reject",
                    "reason": "duplicate",
                },
            )

        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            code = cli.main(
                ["serve", "--port", "0"],
                gateway=gateway,
                receipts=receipts,
                journal=journal,
                serveHook=hook,
                stdout=stdout,
                stderr=stderr,
            )
        self.assertEqual(code, 0, stderr.getvalue())
        lines = stdout.getvalue().strip().splitlines()
        self.assertEqual(len(lines), 2)
        serving = json.loads(lines[0])
        self.assertEqual(serving["status"], "serving")
        self.assertTrue(serving["url"].startswith("http://127.0.0.1:"))
        self.assertEqual(serving["pendingCount"], 4)
        self.assertEqual(serving["recordAvailableCount"], 2)
        stopped = json.loads(lines[1])
        self.assertEqual(stopped["status"], "stopped")
        self.assertEqual(stopped["approvedCount"], 0)
        self.assertEqual(stopped["rejectedCount"], 1)
        self.assertEqual(stopped["remainingCount"], 3)
        self.assertEqual(stopped["requestErrorCount"], 0)
        self.assertEqual(seen, [4])
        self.assertEqual(gateway.rejected, [(_turnKey("turn-absent"), "duplicate")])
        self.assertNotIn(CANARY, stdout.getvalue())
        self.assertEqual(stderr.getvalue(), "")

    def test_errors_are_bounded_content_free_codes(self) -> None:
        stdout = io.StringIO()
        stderr = io.StringIO()

        class _DeadStore:
            def listByStatus(self, *args: object, **kwargs: object) -> object:
                raise RuntimeError(f"store is gone {CANARY}")

            def backendStatusCounts(self, backend: str) -> dict[str, int]:
                raise RuntimeError(f"store is gone {CANARY}")

        code = cli.main(
            ["status"],
            receipts=_DeadStore(),
            journal=_FakeJournal({}),
            stdout=stdout,
            stderr=stderr,
        )
        self.assertEqual(code, 1)
        self.assertEqual(stdout.getvalue(), "")
        self.assertEqual(
            json.loads(stderr.getvalue()),
            {"error": "store_unavailable", "status": "error"},
        )

    def test_an_unknown_journal_location_is_refused(self) -> None:
        stdout = io.StringIO()
        stderr = io.StringIO()
        code = cli.main(
            ["status", "--journal-location", "elsewhere"],
            stdout=stdout,
            stderr=stderr,
        )
        self.assertEqual(code, 1)
        self.assertEqual(stdout.getvalue(), "")
        self.assertEqual(
            json.loads(stderr.getvalue()),
            {"error": "invalid_request", "status": "error"},
        )


if __name__ == "__main__":
    unittest.main()
