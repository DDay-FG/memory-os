from __future__ import annotations

import dataclasses
import hashlib
import io
import json
import os
import tempfile
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
from typing import Self
from unittest import mock

import anyio
import httpx
from mcp import ClientSession

from memoryOs.contentFilter import ContentFilter
from memoryOs.encryptedJournal import EncryptedJournal
from memoryOs.memoryGateway import (
    CompletedTurn,
    HindsightClient,
    HonchoClient,
    MemoryGateway,
    MemoryNotFoundError,
    MemoryRejectedError,
    MemoryServiceError,
    MemoryUnconfirmedError,
    ResponseLimitError,
    _promotionCandidateFor,
    correctionKeyFor,
    documentIdFor,
    turnKeyFor,
)
from memoryOs.receiptStore import ReceiptConflictError, ReceiptStore
from scripts import memoryGateway as gatewayCli
from scripts import memoryGatewayMcp as gatewayMcp
from scripts.confirmationTokens import issueConfirmationToken


class _Response:
    def __init__(
        self, payload: object, *, statusError: Exception | None = None
    ) -> None:
        self._payload = payload
        self._statusError = statusError
        self.headers: dict[str, str] = {}

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *args: object) -> None:
        return None

    def raise_for_status(self) -> None:
        if self._statusError is not None:
            raise self._statusError

    def json(self) -> object:
        return self._payload

    def iter_bytes(self) -> object:
        yield json.dumps(self._payload).encode()


class _RecordingHttp:
    def __init__(self, *responses: _Response) -> None:
        self.responses = list(responses)
        self.requests: list[dict[str, object]] = []

    def stream(self, method: str, url: str, **kwargs: object) -> _Response:
        self.requests.append({"method": method, "url": url, **kwargs})
        return self.responses.pop(0)


class _Journal:
    def __init__(self) -> None:
        self.records: list[dict[str, object]] = []
        self.forgotten: list[str] = []
        self.events: list[str] = []
        self.appendFailures = 0
        self.failAfterAppend = False
        self.purgeFailures = 0
        self.tombstoneFailures = 0

    def append(self, record: dict[str, object]) -> str:
        self.events.append("journal.append")
        if self.appendFailures:
            self.appendFailures -= 1
            raise RuntimeError("journal unavailable")
        self.records.append(record)
        if self.failAfterAppend:
            self.failAfterAppend = False
            raise RuntimeError("crash after journal write")
        return str(record["recordId"])

    def get(self, recordId: str) -> dict[str, object] | None:
        return next(
            (record for record in self.records if record["recordId"] == recordId),
            None,
        )

    def tombstone(self, recordId: str) -> bool:
        self.events.append("journal.tombstone")
        if self.tombstoneFailures:
            self.tombstoneFailures -= 1
            raise RuntimeError("journal unavailable")
        return self.get(recordId) is not None

    def purge(self, recordId: str) -> bool:
        self.events.append("journal.purge")
        if self.purgeFailures:
            self.purgeFailures -= 1
            raise RuntimeError("purge interrupted")
        before = len(self.records)
        self.records = [
            record for record in self.records if record["recordId"] != recordId
        ]
        return len(self.records) != before or before == 0

    def forget(self, recordId: str) -> bool:
        self.forgotten.append(recordId)
        return True


class _Store:
    def __init__(self) -> None:
        self.reservations: list[tuple[str, str, dict[str, object]]] = []
        self.statuses: list[tuple[str, str]] = []
        self.backendCalls: list[tuple[str, str, str, str | None, str]] = []
        self.backendKinds: list[tuple[str, str, str | None, str | None]] = []
        self.deletions: list[tuple[str, str]] = []
        self._reserved: set[str] = set()
        self._statuses: dict[str, str] = {}
        self.events: list[str] = []
        self._claims: set[tuple[str, str]] = set()
        self.beforeClaim = None
        self.attempts: list[SimpleNamespace] = []

    def reserve(self, turnId: str, contentHash: str, **metadata: object) -> bool:
        self.reservations.append((turnId, contentHash, metadata))
        if turnId in self._reserved:
            return False
        self._reserved.add(turnId)
        self._statuses[turnId] = "reserved"
        return True

    def setStatus(
        self,
        turnId: str,
        status: str,
        *,
        stage: str,
        claimToken: str,
    ) -> None:
        self.statuses.append((turnId, status))
        self._statuses[turnId] = status

    def recordBackend(
        self,
        turnId: str,
        backend: str,
        backendId: str,
        status: str,
        *,
        bank: str | None = None,
        stage: str,
        claimToken: str,
        operationId: str | None = None,
        kind: str | None = None,
        rejectionReason: str | None = None,
    ) -> None:
        self.backendCalls.append((turnId, backend, backendId, bank, status))
        self.backendKinds.append((turnId, backend, kind, rejectionReason))

    def markDeletion(
        self,
        turnId: str,
        deletionState: str,
        *,
        stage: str,
        claimToken: str,
    ) -> None:
        self.deletions.append((turnId, deletionState))
        self._statuses[turnId] = deletionState
        self.events.append(f"receipt.{deletionState}")

    def get(self, turnId: str) -> object | None:
        latest: dict[str, SimpleNamespace] = {}
        kinds: dict[str, str | None] = {}
        for storedTurnId, backend, kind, _reason in self.backendKinds:
            if storedTurnId == turnId and kind is not None:
                kinds.setdefault(backend, kind)
        for storedTurnId, backend, backendId, bank, status in self.backendCalls:
            if storedTurnId == turnId:
                latest[backend] = SimpleNamespace(
                    backend=backend,
                    backendId=backendId,
                    bank=bank,
                    status=status,
                    kind=kinds.get(backend),
                )
        return (
            SimpleNamespace(
                backends=tuple(latest.values()),
                status=self._statuses[turnId],
                deletionState=self._statuses[turnId],
            )
            if turnId in self._reserved
            else None
        )

    def claimStage(self, turnId: str, stage: str) -> str | None:
        if self.beforeClaim is not None:
            hook = self.beforeClaim
            self.beforeClaim = None
            hook()
        key = (turnId, stage)
        if key in self._claims:
            return None
        self._claims.add(key)
        return "claim-token"

    def releaseStage(self, turnId: str, stage: str, claimToken: str) -> None:
        self._claims.discard((turnId, stage))

    def renewStage(
        self,
        turnId: str,
        stage: str,
        claimToken: str,
        *,
        leaseSeconds: float = 30.0,
    ) -> bool:
        return (turnId, stage) in self._claims

    def beginMutation(
        self, turnId: str, operation: str, *, stage: str, claimToken: str
    ) -> str:
        if (turnId, stage) not in self._claims:
            raise ReceiptConflictError("stage claim is stale or inactive")
        if any(attempt.turnId == turnId for attempt in self.attempts):
            raise ReceiptConflictError("turn has an unresolved mutation")
        attemptId = f"attempt-{len(self.attempts)}"
        self.attempts.append(
            SimpleNamespace(
                turnId=turnId,
                operation=operation,
                attemptId=attemptId,
                claimToken=claimToken,
            )
        )
        return attemptId

    def completeMutation(
        self,
        turnId: str,
        attemptId: str,
        *,
        stage: str,
        claimToken: str,
    ) -> None:
        for index, attempt in enumerate(self.attempts):
            if (
                attempt.turnId == turnId
                and attempt.attemptId == attemptId
                and attempt.claimToken == claimToken
                and (turnId, stage) in self._claims
            ):
                self.attempts.pop(index)
                return
        raise ReceiptConflictError("mutation attempt is not completable")

    def pendingMutation(self, turnId: str) -> SimpleNamespace | None:
        return next(
            (
                SimpleNamespace(
                    operation=attempt.operation,
                    attemptId=attempt.attemptId,
                )
                for attempt in self.attempts
                if attempt.turnId == turnId
            ),
            None,
        )


class _Hindsight:
    retainTimeoutSeconds = 30.0

    def __init__(self) -> None:
        self.retained: list[dict[str, object]] = []
        self.corrected: list[tuple[str, str, str]] = []
        self.deleted: list[tuple[str, str]] = []
        self.recallFailureBank: str | None = None
        self.retainFailures = 0
        self.deleteFailures = 0
        self.events: list[str] = []
        self.beforeRetain: object | None = None
        self.notFoundDeletes = 0
        self.notFoundCorrections = 0
        self.rejectedCorrections = 0
        self.rejectedRetains = 0
        self.recallUnconfirmedBank: str | None = None
        self.recalledBanks: list[str] = []
        self.recallHoldSeconds = 0.0
        self.peakInFlightRecalls = 0
        self._inFlightRecalls = 0
        self._recallLock = threading.Lock()

    def retain(self, **kwargs: object) -> None:
        if self.beforeRetain is not None:
            self.beforeRetain()  # type: ignore[operator]
        self.retained.append(kwargs)
        if self.retainFailures:
            self.retainFailures -= 1
            raise RuntimeError("retain timeout")
        if self.rejectedRetains:
            self.rejectedRetains -= 1
            raise MemoryRejectedError("retain refused")

    def recall(self, bank: str, query: str) -> list[dict[str, str]]:
        with self._recallLock:
            self.recalledBanks.append(bank)
            self._inFlightRecalls += 1
            self.peakInFlightRecalls = max(
                self.peakInFlightRecalls, self._inFlightRecalls
            )
        try:
            if self.recallHoldSeconds:
                time.sleep(self.recallHoldSeconds)
            if bank == self.recallFailureBank:
                raise RuntimeError("service leaked detail")
            if bank == self.recallUnconfirmedBank:
                raise MemoryUnconfirmedError("memory request timed out")
            return [{"sourceId": f"{bank}-1", "text": f"{bank} result"}]
        finally:
            with self._recallLock:
                self._inFlightRecalls -= 1

    def correct(self, bank: str, memoryId: str, correctedText: str) -> None:
        self.corrected.append((bank, memoryId, correctedText))
        if self.notFoundCorrections:
            self.notFoundCorrections -= 1
            raise MemoryNotFoundError("not found")
        if self.rejectedCorrections:
            self.rejectedCorrections -= 1
            raise MemoryRejectedError("curation refused")

    def deleteDocument(self, bank: str, documentId: str) -> None:
        self.events.append("hindsight.delete")
        self.deleted.append((bank, documentId))
        if self.deleteFailures:
            self.deleteFailures -= 1
            raise RuntimeError("delete timeout")
        if self.notFoundDeletes:
            self.notFoundDeletes -= 1
            raise MemoryNotFoundError("not found")


class _Honcho:
    authenticated = True

    def __init__(self) -> None:
        self.turns: list[dict[str, object]] = []
        self.corrections: list[dict[str, object]] = []
        self.turnFailures = 0
        self.correctionFailures = 0
        self.beforeAddTurn: object | None = None

    def addTurn(self, **kwargs: object) -> list[str]:
        if self.beforeAddTurn is not None:
            self.beforeAddTurn()  # type: ignore[operator]
        self.turns.append(kwargs)
        if self.turnFailures:
            self.turnFailures -= 1
            raise RuntimeError("uncertain timeout")
        return ["message-user", "message-agent"]

    def addCorrection(self, **kwargs: object) -> list[str]:
        self.corrections.append(kwargs)
        if self.correctionFailures:
            self.correctionFailures -= 1
            raise RuntimeError("uncertain correction timeout")
        return ["message-correction"]

    def recall(self, query: str) -> list[dict[str, str]]:
        return [{"sourceId": "honcho:owner", "text": "peer context"}]


class _StaticKeyProvider:
    def getKey(self) -> bytes:
        return b"k" * 32


def _turn(**changes: str) -> CompletedTurn:
    values = {
        "turnId": "turn-1",
        "sessionId": "session-1",
        "project": "memoryOs",
        "agentPeer": "codex",
        "userText": "Summarize the local system.",
        "assistantText": "The local system stores accepted turns.",
        "completedAt": "2026-08-29T10:30:00+00:00",
    }
    values.update(changes)
    return CompletedTurn(**values)


class CompletedTurnTests(unittest.TestCase):
    def test_mapping_requires_exact_structured_completed_turn_fields(self) -> None:
        valid = {
            "turnId": "turn-1",
            "sessionId": "session-1",
            "project": "memoryOs",
            "agentPeer": "codex",
            "userText": "Please keep this local.",
            "assistantText": "I will use the local gateway.",
            "completedAt": "2026-08-29T10:30:00+00:00",
        }

        turn = CompletedTurn.fromMapping(valid)

        self.assertEqual(turn.turnId, "turn-1")
        for invalid in (
            {key: value for key, value in valid.items() if key != "userText"},
            {**valid, "toolOutput": "sensitive tool result"},
            {**valid, "attachments": ["private.pdf"]},
        ):
            with self.subTest(fields=tuple(invalid)), self.assertRaises(ValueError):
                CompletedTurn.fromMapping(invalid)

    def test_unknown_agent_peer_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            CompletedTurn(
                turnId="turn-1",
                sessionId="session-1",
                project="memoryOs",
                agentPeer="unknown-agent",
                userText="Remember this.",
                assistantText="Acknowledged.",
                completedAt="2026-08-29T10:30:00+00:00",
            )


class LocalHttpClientTests(unittest.TestCase):
    def test_clients_reject_non_loopback_or_non_http_endpoints(self) -> None:
        invalid = (
            "https://127.0.0.1:8888",
            "http://192.168.1.8:8888",
            "http://example.com",
            "http://127.0.0.1.evil.test",
        )

        for baseUrl in invalid:
            with self.subTest(baseUrl=baseUrl):
                with self.assertRaises(ValueError):
                    HindsightClient(baseUrl=baseUrl)
                with self.assertRaises(ValueError):
                    HonchoClient(baseUrl=baseUrl)

    def test_default_http_client_ignores_proxy_environment_and_redirects(self) -> None:
        with (
            mock.patch.dict(
                "os.environ", {"HTTP_PROXY": "http://127.0.0.1:9"}, clear=False
            ),
            mock.patch("memoryOs.memoryGateway.httpx.Client") as clientFactory,
        ):
            HindsightClient()

        clientFactory.assert_called_once_with(
            trust_env=False,
            follow_redirects=False,
        )

    def test_http_response_is_rejected_before_oversized_json_parsing(self) -> None:
        response = _Response({"results": [{"id": "fact", "text": "x" * 256}]})
        client = HindsightClient(http=_RecordingHttp(response), maxResponseBytes=64)

        with self.assertRaises(ResponseLimitError):
            client.recall("doctrine", "query")

    def test_hindsight_requests_use_real_routes_fixed_timeout_and_bearer_header(
        self,
    ) -> None:
        http = _RecordingHttp(
            _Response({"success": True, "items_count": 1}),
            _Response({"results": [{"id": "fact-1", "text": "A preference"}]}),
            _Response({"id": "fact-1", "text": "Corrected"}),
            _Response({"success": True}),
        )
        client = HindsightClient(
            baseUrl="http://127.0.0.1:8888", token="hindsight-secret", http=http
        )

        client.retain(
            bank="doctrine",
            text="I prefer exact paths.",
            documentId="gateway:codex:abc",
            timestamp="2026-08-29T10:30:00+00:00",
            tags=["automatic", "preference"],
        )
        recalled = client.recall("doctrine", "paths")
        client.correct("doctrine", "fact-1", "Use exact paths.")
        client.deleteDocument("doctrine", "gateway:codex:abc")

        self.assertEqual(recalled, [{"sourceId": "fact-1", "text": "A preference"}])
        self.assertEqual(
            [request["method"] for request in http.requests],
            ["POST", "POST", "PATCH", "DELETE"],
        )
        self.assertEqual(
            [request["url"] for request in http.requests],
            [
                "http://127.0.0.1:8888/v1/default/banks/doctrine/memories",
                "http://127.0.0.1:8888/v1/default/banks/doctrine/memories/recall",
                "http://127.0.0.1:8888/v1/default/banks/doctrine/memories/fact-1",
                "http://127.0.0.1:8888/v1/default/banks/doctrine/documents/gateway%3Acodex%3Aabc",
            ],
        )
        self.assertEqual(
            http.requests[0]["json"],
            {
                "items": [
                    {
                        "content": "I prefer exact paths.",
                        "document_id": "gateway:codex:abc",
                        "tags": ["automatic", "preference"],
                        "timestamp": "2026-08-29T10:30:00+00:00",
                        "update_mode": "replace",
                    }
                ],
                "async": False,
            },
        )
        expectedTimeouts = (30.0, 4.0, 4.0, 4.0)
        for request, expectedTimeout in zip(http.requests, expectedTimeouts):
            self.assertEqual(request["timeout"], expectedTimeout)
            self.assertEqual(
                request["headers"], {"Authorization": "Bearer hindsight-secret"}
            )
            self.assertNotIn("hindsight-secret", str(request["url"]))
            self.assertNotIn("hindsight-secret", str(request.get("json")))

    def test_retain_uses_configurable_timeout_and_other_routes_keep_default(
        self,
    ) -> None:
        http = _RecordingHttp(
            _Response({"success": True, "items_count": 1}),
            _Response({"results": []}),
        )
        client = HindsightClient(http=http)

        client.retain(
            bank="doctrine",
            text="I prefer exact paths.",
            documentId="gateway:codex:abc",
            timestamp="2026-08-29T10:30:00+00:00",
            tags=["automatic", "preference"],
        )
        client.recall("doctrine", "paths")

        self.assertEqual(http.requests[0]["timeout"], 30.0)
        self.assertEqual(http.requests[1]["timeout"], 4.0)

        custom = HindsightClient(
            http=_RecordingHttp(_Response({"success": True})),
            retainTimeoutSeconds=12.5,
        )
        custom.retain(
            bank="doctrine",
            text="I prefer exact paths.",
            documentId="gateway:codex:abc",
            timestamp="2026-08-29T10:30:00+00:00",
            tags=["automatic"],
        )
        self.assertEqual(custom._http.requests[0]["timeout"], 12.5)

        for invalid in (0, -1.0):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                HindsightClient(retainTimeoutSeconds=invalid)

    def test_default_gateway_wires_retain_timeout_from_environment(self) -> None:
        with (
            mock.patch.dict(
                "os.environ",
                {"MEMORY_OS_HINDSIGHT_RETAIN_TIMEOUT": "45"},
                clear=False,
            ),
            mock.patch("memoryOs.memoryGateway.HindsightClient") as hindsightFactory,
            mock.patch("memoryOs.memoryGateway.HonchoClient"),
            mock.patch("memoryOs.memoryGateway.EncryptedJournal"),
            mock.patch("memoryOs.memoryGateway.ReceiptStore"),
            mock.patch("memoryOs.memoryGateway.MemoryGateway"),
        ):
            from memoryOs.memoryGateway import buildDefaultGateway

            buildDefaultGateway()

        self.assertEqual(
            hindsightFactory.call_args.kwargs["retainTimeoutSeconds"], 45.0
        )

    def test_correction_patch_maps_absent_404_and_observation_400(self) -> None:
        cases = ((404, MemoryNotFoundError), (400, MemoryRejectedError))

        for statusCode, expectedError in cases:
            response = _Response(
                {},
                statusError=httpx.HTTPStatusError(
                    str(statusCode),
                    request=mock.Mock(),
                    response=SimpleNamespace(status_code=statusCode),
                ),
            )
            client = HindsightClient(http=_RecordingHttp(response))
            with (
                self.subTest(statusCode=statusCode),
                self.assertRaises(expectedError),
            ):
                client.correct("doctrine", "fact-1", "Corrected text.")

    def test_honcho_batch_preserves_user_and_agent_peer_roles(self) -> None:
        http = _RecordingHttp(
            _Response([{"id": "message-user"}, {"id": "message-agent"}]),
            _Response({"representation": "Owner prefers exact paths."}),
        )
        client = HonchoClient(
            baseUrl="http://localhost:8000/v3",
            workspace="default",
            token="honcho-secret",
            http=http,
        )

        ids = client.addTurn(
            sessionId="session-1",
            agentPeer="claude-code",
            userText="Use exact paths.",
            assistantText="I will.",
            completedAt="2026-08-29T10:30:00+00:00",
        )
        context = client.recall("paths")

        self.assertEqual(ids, ["message-user", "message-agent"])
        self.assertEqual(
            context,
            [{"sourceId": "honcho:owner", "text": "Owner prefers exact paths."}],
        )
        self.assertEqual(
            http.requests[0]["url"],
            "http://localhost:8000/v3/workspaces/default/sessions/session-1/messages",
        )
        self.assertEqual(
            http.requests[0]["json"],
            {
                "messages": [
                    {
                        "content": "Use exact paths.",
                        "peer_id": "owner",
                        "created_at": "2026-08-29T10:30:00+00:00",
                    },
                    {
                        "content": "I will.",
                        "peer_id": "claude-code",
                        "created_at": "2026-08-29T10:30:00+00:00",
                    },
                ]
            },
        )
        self.assertEqual(http.requests[0]["timeout"], 4.0)
        self.assertEqual(
            http.requests[0]["headers"], {"Authorization": "Bearer honcho-secret"}
        )


class HonchoResponseContractTests(unittest.TestCase):
    """C2: a successful Honcho body must match the expected batch shape."""

    def _client(self, *responses: _Response) -> tuple[HonchoClient, _RecordingHttp]:
        http = _RecordingHttp(*responses)
        client = HonchoClient(
            baseUrl="http://127.0.0.1:8000/v3",
            workspace="default",
            token="honcho-secret",
            http=http,
        )
        return client, http

    def _addTurn(self, client: HonchoClient) -> list[str]:
        return client.addTurn(
            sessionId="session-1",
            agentPeer="codex",
            userText="Use exact paths.",
            assistantText="I will.",
            completedAt="2026-08-29T10:30:00+00:00",
        )

    def test_add_turn_requires_two_unique_non_empty_message_ids(self) -> None:
        client, _ = self._client(
            _Response([{"id": "message-user"}, {"id": "message-agent"}])
        )

        self.assertEqual(self._addTurn(client), ["message-user", "message-agent"])

    def test_add_turn_rejects_malformed_or_partial_success_bodies(self) -> None:
        malformedBodies = (
            {"ok": True},
            [],
            [{"id": "message-user"}],
            [{"id": "message-user"}, {"id": ""}],
            [{"id": "message-user"}, {"noId": "x"}],
            [{"id": "same"}, {"id": "same"}],
            [{"id": "a"}, {"id": "b"}, {"id": "c"}],
            "message-user,message-agent",
        )

        for body in malformedBodies:
            client, _ = self._client(_Response(body))
            with (
                self.subTest(body=body),
                self.assertRaises(MemoryServiceError),
            ):
                self._addTurn(client)

    def test_add_correction_requires_exactly_one_message_id(self) -> None:
        client, _ = self._client(_Response([{"id": "message-correction"}]))

        ids = client.addCorrection(
            sessionId="session-1",
            correctedText="I meant the active checkout.",
            completedAt="2026-08-29T11:00:00+00:00",
        )
        self.assertEqual(ids, ["message-correction"])

        for body in ([], [{"id": "a"}, {"id": "b"}], [{"id": ""}]):
            client, _ = self._client(_Response(body))
            with (
                self.subTest(body=body),
                self.assertRaises(MemoryServiceError),
            ):
                client.addCorrection(
                    sessionId="session-1",
                    correctedText="I meant the active checkout.",
                    completedAt="2026-08-29T11:00:00+00:00",
                )

    def test_gateway_marks_recovery_when_honcho_body_is_malformed(self) -> None:
        journal = _Journal()
        store = _Store()
        hindsight = _Hindsight()

        class _MalformedHoncho(_Honcho):
            def addTurn(self, **kwargs: object) -> list[str]:
                super().addTurn(**kwargs)
                raise MemoryServiceError("memory response is malformed")

        gateway = MemoryGateway(
            contentFilter=ContentFilter(),
            journal=journal,
            receiptStore=store,
            hindsight=hindsight,
            honcho=_MalformedHoncho(),
            honchoCaptureEnabled=True,
        )

        result = gateway.rememberCompletedTurn(_turn())

        self.assertEqual(result["status"], "explicit_recovery_required")
        self.assertEqual(result["honcho"]["status"], "attempted_unconfirmed")


class MemoryGatewayTests(unittest.TestCase):
    def setUp(self) -> None:
        self.journal = _Journal()
        self.store = _Store()
        self.hindsight = _Hindsight()
        self.honcho = _Honcho()

    def gateway(self, *, capture: bool = False) -> MemoryGateway:
        return MemoryGateway(
            contentFilter=ContentFilter(),
            journal=self.journal,
            receiptStore=self.store,
            hindsight=self.hindsight,
            honcho=self.honcho,
            honchoCaptureEnabled=capture,
        )

    def test_safe_non_policy_turn_stays_in_encrypted_journal_only(self) -> None:
        result = self.gateway().rememberCompletedTurn(_turn())

        self.assertEqual(result["status"], "stored_journal_only")
        self.assertEqual(result["turnKey"], turnKeyFor("codex", "turn-1"))
        self.assertNotIn("turnId", result)
        self.assertEqual(self.store.reservations[0][0], turnKeyFor("codex", "turn-1"))
        self.assertEqual(len(self.journal.records), 1)
        self.assertEqual(self.hindsight.retained, [])
        self.assertEqual(self.honcho.turns, [])
        self.assertEqual(self.store.reservations[0][2]["filterAction"], "accepted")

    def test_quarantine_scans_both_texts_and_writes_no_content_backend(self) -> None:
        secret = "Cookie: session=secret-cookie-value"
        result = self.gateway(capture=True).rememberCompletedTurn(
            _turn(userText=secret, assistantText="I prefer exact paths.")
        )

        self.assertEqual(result["status"], "quarantined")
        self.assertEqual(self.journal.records, [])
        self.assertEqual(self.hindsight.retained, [])
        self.assertEqual(self.honcho.turns, [])
        self.assertEqual(self.store.reservations[0][2]["findingSummary"], {"cookie": 1})
        self.assertNotIn(secret, json.dumps(result))
        self.assertNotIn(secret, repr(self.store.reservations))

    def test_duplicate_turn_does_not_repeat_journal_or_backend_writes(self) -> None:
        gateway = self.gateway(capture=True)
        turn = _turn(userText="I prefer exact paths.")

        first = gateway.rememberCompletedTurn(turn)
        duplicate = gateway.rememberCompletedTurn(turn)

        self.assertEqual(first["status"], "stored")
        self.assertEqual(duplicate["status"], "duplicate")
        self.assertEqual(len(self.journal.records), 1)
        self.assertEqual(self.hindsight.retained, [])
        self.assertEqual(len(self.honcho.turns), 1)

    def test_matching_retry_resumes_after_journal_failure(self) -> None:
        self.journal.appendFailures = 1
        gateway = self.gateway()

        failed = gateway.rememberCompletedTurn(_turn())
        retried = gateway.rememberCompletedTurn(_turn())

        self.assertEqual(failed["status"], "capture_failed")
        self.assertEqual(retried["status"], "stored_journal_only")
        self.assertEqual(len(self.journal.records), 1)
        self.assertEqual(self.journal.events.count("journal.append"), 2)

    def test_matching_retry_detects_crash_after_journal_without_duplicate_append(
        self,
    ) -> None:
        self.journal.failAfterAppend = True
        gateway = self.gateway()

        failed = gateway.rememberCompletedTurn(_turn())
        retried = gateway.rememberCompletedTurn(_turn())

        self.assertEqual(failed["status"], "capture_failed")
        self.assertEqual(retried["status"], "stored_journal_only")
        self.assertEqual(len(self.journal.records), 1)
        self.assertEqual(self.journal.events.count("journal.append"), 1)

    def test_hindsight_timeout_requires_reconciliation_before_retry(self) -> None:
        self.hindsight.retainFailures = 1
        gateway = self.gateway()
        turn = _turn(userText="Correction: instead use the active checkout.")

        failed = gateway.rememberCompletedTurn(turn)
        retried = gateway.rememberCompletedTurn(turn)

        self.assertEqual(failed["status"], "explicit_recovery_required")
        self.assertEqual(retried["status"], "explicit_recovery_required")
        self.assertEqual(retried["hindsight"]["status"], "upsert_unconfirmed")
        self.assertEqual(len(self.journal.records), 1)
        self.assertEqual(len(self.hindsight.retained), 1)

    def test_hindsight_failure_does_not_record_a_false_honcho_attempt(self) -> None:
        self.hindsight.retainFailures = 1
        gateway = self.gateway(capture=True)
        turnKey = turnKeyFor("codex", "turn-1")

        result = gateway.rememberCompletedTurn(
            _turn(userText="Correction: instead use the active checkout.")
        )

        self.assertEqual(result["status"], "explicit_recovery_required")
        self.assertEqual(self.honcho.turns, [])
        self.assertEqual(
            [
                call
                for call in self.store.backendCalls
                if call[0] == turnKey and call[1] == "honcho"
            ],
            [],
        )

        forgotten = gateway.forgetMemory(turnId="turn-1", agentPeer="codex")

        self.assertEqual(forgotten["status"], "partial_failure")
        self.assertEqual(forgotten["honcho"]["status"], "not_applicable")

    def test_honcho_setup_conflict_is_not_recorded_as_a_remote_attempt(self) -> None:
        class SetupConflictStore(_Store):
            def beginMutation(
                self,
                turnId: str,
                operation: str,
                *,
                stage: str,
                claimToken: str,
            ) -> str:
                if operation == "honcho_add":
                    raise ReceiptConflictError("injected setup conflict")
                return super().beginMutation(
                    turnId,
                    operation,
                    stage=stage,
                    claimToken=claimToken,
                )

        store = SetupConflictStore()
        gateway = MemoryGateway(
            contentFilter=ContentFilter(),
            journal=self.journal,
            receiptStore=store,
            hindsight=self.hindsight,
            honcho=self.honcho,
            honchoCaptureEnabled=True,
        )

        with self.assertRaises(ReceiptConflictError):
            gateway.rememberCompletedTurn(_turn())

        self.assertEqual(self.honcho.turns, [])
        self.assertEqual(
            [call for call in store.backendCalls if call[1] == "honcho"], []
        )

    def test_honcho_uncertain_timeout_is_not_retried_automatically(self) -> None:
        self.honcho.turnFailures = 1
        gateway = self.gateway(capture=True)
        turn = _turn(userText="I prefer exact paths.")

        failed = gateway.rememberCompletedTurn(turn)
        retried = gateway.rememberCompletedTurn(turn)

        self.assertEqual(failed["status"], "explicit_recovery_required")
        self.assertEqual(retried["status"], "explicit_recovery_required")
        self.assertEqual(retried["honcho"]["status"], "attempted_unconfirmed")
        self.assertEqual(len(self.honcho.turns), 1)
        self.assertEqual(len(self.journal.records), 1)

    def test_explicit_preferences_and_rules_wait_for_doctrine_confirmation(
        self,
    ) -> None:
        cases = (
            ("I prefer exact paths.", "preference"),
            ("Never send memory to a hosted service.", "rule"),
            ("You must keep memory local.", "rule"),
            ("I want you to always use exact paths.", "rule"),
        )
        for index, (userText, kind) in enumerate(cases, start=1):
            with self.subTest(kind=kind):
                turn = _turn(turnId=f"turn-{index}", userText=userText)
                result = self.gateway().rememberCompletedTurn(turn)
                self.assertEqual(result["status"], "stored_journal_only")
                self.assertEqual(
                    result["hindsight"],
                    {
                        "status": "confirmation_required",
                        "documentId": (
                            "gateway:codex:"
                            f"{hashlib.sha256(f'turn-{index}'.encode()).hexdigest()}"
                        ),
                        "bank": "doctrine",
                        "kind": kind,
                    },
                )
                self.assertNotIn(userText, json.dumps(result))
                self.assertEqual(
                    self.store.backendCalls[-1][-1],
                    "confirmation_required",
                )
                # The class is persisted content-free so the approval consumer
                # can compare it against the class the policy recomputes.
                self.assertEqual(self.store.backendKinds[-1][2], kind)
        self.assertEqual(self.hindsight.retained, [])

    def test_forget_cancels_unapproved_doctrine_without_hindsight_delete(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            store = ReceiptStore(root / "receipts.sqlite3")
            gateway = MemoryGateway(
                contentFilter=ContentFilter(),
                journal=EncryptedJournal(
                    path=root / "journal.jsonl", keyProvider=_StaticKeyProvider()
                ),
                receiptStore=store,
                hindsight=self.hindsight,
            )
            captured = gateway.rememberCompletedTurn(
                _turn(userText="I prefer exact paths.")
            )
            queued = store.get(turnKeyFor("codex", "turn-1"))

            forgotten = gateway.forgetMemory(turnId="turn-1", agentPeer="codex")
            final = store.get(turnKeyFor("codex", "turn-1"))

        self.assertEqual(captured["hindsight"]["status"], "confirmation_required")
        assert queued is not None
        self.assertEqual(queued.backends[0].status, "confirmation_required")
        self.assertEqual(forgotten["status"], "deletion_recorded")
        self.assertEqual(forgotten["hindsight"]["status"], "not_applicable")
        self.assertEqual(self.hindsight.deleted, [])
        assert final is not None
        self.assertEqual(final.deletionState, "deleted")
        self.assertEqual(final.backends[0].status, "target_absent")

    def test_forget_retry_keeps_cancelled_doctrine_out_of_hindsight(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            store = ReceiptStore(root / "receipts.sqlite3")
            journal = _Journal()
            journal.purgeFailures = 1
            gateway = MemoryGateway(
                contentFilter=ContentFilter(),
                journal=journal,
                receiptStore=store,
                hindsight=self.hindsight,
            )
            captured = gateway.rememberCompletedTurn(
                _turn(userText="I prefer exact paths.")
            )

            interrupted = gateway.forgetMemory(turnId="turn-1", agentPeer="codex")
            pending = store.get(turnKeyFor("codex", "turn-1"))
            retried = gateway.forgetMemory(turnId="turn-1", agentPeer="codex")
            final = store.get(turnKeyFor("codex", "turn-1"))

        self.assertEqual(captured["hindsight"]["status"], "confirmation_required")
        self.assertEqual(interrupted["status"], "partial_failure")
        self.assertEqual(interrupted["hindsight"]["status"], "not_applicable")
        assert pending is not None
        self.assertEqual(pending.deletionState, "deletion_pending")
        self.assertEqual(pending.backends[0].status, "target_absent")
        self.assertEqual(retried["status"], "deletion_recorded")
        self.assertEqual(retried["hindsight"]["status"], "not_applicable")
        self.assertEqual(self.hindsight.deleted, [])
        self.assertEqual(journal.events.count("journal.purge"), 2)
        assert final is not None
        self.assertEqual(final.deletionState, "deleted")
        self.assertEqual(final.backends[0].status, "target_absent")

    def test_promotion_extracts_only_the_explicit_policy_sentence(self) -> None:
        userText = (
            "This background is only for the current task. "
            "I prefer exact paths. "
            "This final sentence is unrelated."
        )

        promotion = _promotionCandidateFor(userText)

        assert promotion is not None
        self.assertEqual(promotion.text, "I prefer exact paths.")
        self.assertEqual(promotion.kind, "preference")

    def test_promotion_rejects_keyword_only_false_positives(self) -> None:
        cases = (
            "Why does this test always fail?",
            "I must have missed something.",
            "We never received the result.",
            "Remember that the build completed yesterday.",
            "Never mind, use the default for this task.",
            "I want you to check the logs.",
            "I need you to review this PR today.",
        )

        for index, userText in enumerate(cases, start=20):
            with self.subTest(userText=userText):
                self.gateway().rememberCompletedTurn(
                    _turn(turnId=f"turn-{index}", userText=userText)
                )

        self.assertEqual(self.hindsight.retained, [])

    def test_candidate_with_embedded_credential_value_stays_journal_only(
        self,
    ) -> None:
        value = "aZ9+3kLm7Qx2vNp8Rb4Tc6Wd1Yf0HsJ"
        cases = (
            f"Always use password {value}.",
            f"Never deploy without key {value}.",
            f"I prefer token {value}.",
            f"I need you to always use password {value}.",
        )

        for index, userText in enumerate(cases, start=40):
            with self.subTest(userText=userText):
                result = self.gateway(capture=True).rememberCompletedTurn(
                    _turn(turnId=f"turn-{index}", userText=userText)
                )

                self.assertEqual(result["status"], "stored_journal_only")

        self.assertEqual(len(self.journal.records), len(cases))
        self.assertEqual(self.hindsight.retained, [])
        self.assertEqual(self.honcho.turns, [])

    def test_rule_that_names_a_key_without_a_value_still_queues(self) -> None:
        userText = "Always keep API key names out of logs."

        result = self.gateway(capture=True).rememberCompletedTurn(
            _turn(userText=userText)
        )

        self.assertEqual(result["status"], "stored")
        self.assertEqual(result["hindsight"]["status"], "confirmation_required")
        self.assertEqual(result["hindsight"]["kind"], "rule")
        self.assertEqual(self.hindsight.retained, [])
        self.assertEqual(len(self.honcho.turns), 1)

    def test_redacted_known_value_queues_without_raw_value(self) -> None:
        token = "ghp_0123456789abcdefghijklmnopqrstuvwxyz"

        result = self.gateway(capture=True).rememberCompletedTurn(
            _turn(userText=f"Always use token {token}.")
        )

        self.assertEqual(result["status"], "stored")
        self.assertEqual(result["hindsight"]["status"], "confirmation_required")
        self.assertEqual(self.hindsight.retained, [])
        serializedHoncho = json.dumps(self.honcho.turns)
        self.assertIn("[REDACTED:GITHUB_TOKEN]", serializedHoncho)
        self.assertNotIn(token, serializedHoncho)

    def test_overlong_policy_sentence_stays_in_the_encrypted_journal_only(self) -> None:
        userText = "Always use " + "local-memory " * 600

        result = self.gateway().rememberCompletedTurn(_turn(userText=userText))

        self.assertEqual(result["status"], "stored_journal_only")
        self.assertEqual(self.hindsight.retained, [])
        self.assertEqual(len(self.journal.records), 1)

    def test_natural_language_credential_blocks_policy_promotion(self) -> None:
        userText = "Remember that my database password is sample-passphrase"

        result = self.gateway().rememberCompletedTurn(_turn(userText=userText))

        self.assertEqual(result["status"], "quarantined")
        self.assertEqual(self.journal.records, [])
        self.assertEqual(self.hindsight.retained, [])

    def test_explicit_correction_promotes_to_experiences_with_correction_tag(
        self,
    ) -> None:
        self.gateway().rememberCompletedTurn(
            _turn(
                userText=(
                    "The earlier response used an archived path. "
                    "Correction: instead use the active checkout. "
                    "The rest is background."
                )
            )
        )

        retained = self.hindsight.retained[0]
        self.assertEqual(retained["bank"], "experiences")
        self.assertEqual(
            retained["text"], "Correction: instead use the active checkout."
        )
        self.assertIn("correction", retained["tags"])

    def test_intended_hindsight_bank_is_persisted_before_retain_call(self) -> None:
        observed: list[tuple[str | None, str]] = []

        def inspectReceipt() -> None:
            receipt = self.store.get(turnKeyFor("codex", "turn-1"))
            assert receipt is not None
            backend = next(
                item for item in receipt.backends if item.backend == "hindsight"
            )
            observed.append((backend.bank, backend.status))

        self.hindsight.beforeRetain = inspectReceipt

        self.gateway().rememberCompletedTurn(
            _turn(userText="Correction: instead use the active checkout.")
        )

        self.assertEqual(observed, [("experiences", "intended")])

    def test_unexpected_exception_releases_stage_claim_in_finally(self) -> None:
        def interrupt() -> None:
            raise KeyboardInterrupt

        self.hindsight.beforeRetain = interrupt

        with self.assertRaises(KeyboardInterrupt):
            self.gateway().rememberCompletedTurn(
                _turn(userText="Correction: instead use the active checkout.")
            )

        self.assertEqual(self.store._claims, set())

    def test_capture_requires_an_authenticated_honcho_client(self) -> None:
        unauthenticated = SimpleNamespace(authenticated=False)

        with self.assertRaises(ValueError):
            MemoryGateway(
                contentFilter=ContentFilter(),
                journal=self.journal,
                receiptStore=self.store,
                hindsight=self.hindsight,
                honcho=unauthenticated,
                honchoCaptureEnabled=True,
            )

    def test_recall_keeps_banks_and_honcho_separate_during_partial_failure(
        self,
    ) -> None:
        self.hindsight.recallFailureBank = "world"

        result = self.gateway().recall("What does the owner prefer?")

        self.assertEqual(result["hindsight"]["doctrine"]["error"], None)
        self.assertEqual(
            result["hindsight"]["doctrine"]["results"][0]["sourceId"],
            "doctrine-1",
        )
        self.assertEqual(result["hindsight"]["world"]["results"], [])
        self.assertEqual(result["hindsight"]["world"]["error"], "unavailable")
        self.assertEqual(result["hindsight"]["experiences"]["error"], None)
        self.assertEqual(result["honcho"]["results"][0]["sourceId"], "honcho:owner")
        self.assertNotIn("service leaked detail", json.dumps(result))

    def test_recall_sends_hindsight_banks_one_request_at_a_time(self) -> None:
        # 2026-09-01 activation canary: three concurrent first-use recalls
        # raced inside Hindsight's local model path, hung, and later crashed
        # the service. The gateway must never hold two Hindsight requests
        # open at once, while Honcho still runs beside them.
        self.hindsight.recallHoldSeconds = 0.05

        result = self.gateway().recall("What does the owner prefer?")

        self.assertEqual(self.hindsight.peakInFlightRecalls, 1)
        self.assertEqual(
            self.hindsight.recalledBanks, ["doctrine", "world", "experiences"]
        )
        for bank in ("doctrine", "world", "experiences"):
            self.assertEqual(result["hindsight"][bank]["error"], None)
            self.assertEqual(
                result["hindsight"][bank]["results"][0]["sourceId"], f"{bank}-1"
            )
        self.assertEqual(result["honcho"]["error"], None)

    def test_recall_stops_hindsight_fan_out_after_an_unconfirmed_request(
        self,
    ) -> None:
        # A timed-out request may still be running on the server; sending the
        # next bank behind it would recreate the concurrent-model trigger, so
        # the remaining banks are reported unavailable without a request.
        self.hindsight.recallUnconfirmedBank = "doctrine"

        result = self.gateway().recall("What does the owner prefer?")

        self.assertEqual(self.hindsight.recalledBanks, ["doctrine"])
        for bank in ("doctrine", "world", "experiences"):
            self.assertEqual(result["hindsight"][bank]["results"], [])
            self.assertEqual(result["hindsight"][bank]["error"], "unavailable")
        self.assertEqual(result["honcho"]["results"][0]["sourceId"], "honcho:owner")
        self.assertNotIn("timed out", json.dumps(result))

    def test_correct_updates_hindsight_and_optional_honcho_as_owner(self) -> None:
        result = self.gateway(capture=True).correctMemory(
            correctionId="correction-1",
            bank="experiences",
            memoryId="fact-7",
            correctedText="I meant the active checkout.",
            sessionId="session-1",
            completedAt="2026-08-29T11:00:00+00:00",
        )

        self.assertEqual(result["status"], "stored")
        self.assertEqual(
            result["correctionKey"],
            correctionKeyFor("experiences", "fact-7", "correction-1"),
        )
        self.assertNotIn("correctionId", result)
        self.assertEqual(
            self.hindsight.corrected,
            [("experiences", "fact-7", "I meant the active checkout.")],
        )
        self.assertEqual(
            self.honcho.corrections[0],
            {
                "sessionId": "session-1",
                "correctedText": "I meant the active checkout.",
                "completedAt": "2026-08-29T11:00:00+00:00",
            },
        )

    def test_empty_or_whitespace_correction_text_is_rejected_before_any_action(
        self,
    ) -> None:
        gateway = self.gateway(capture=True)

        for correctedText in ("", "   ", "\n\t"):
            with (
                self.subTest(correctedText=repr(correctedText)),
                self.assertRaises(ValueError),
            ):
                gateway.correctMemory(
                    correctionId="correction-empty",
                    bank="experiences",
                    memoryId="fact-7",
                    correctedText=correctedText,
                    sessionId="session-1",
                    completedAt="2026-08-29T11:00:00+00:00",
                )

        self.assertEqual(self.hindsight.corrected, [])
        self.assertEqual(self.honcho.corrections, [])
        self.assertEqual(self.store.reservations, [])

    def test_correct_rejects_unsafe_session_or_timestamp_before_backend_calls(
        self,
    ) -> None:
        gateway = self.gateway(capture=True)
        invalidValues = (
            {"sessionId": "password-secret", "completedAt": None},
            {"sessionId": "session-1", "completedAt": "not-a-timestamp"},
            {"sessionId": "session-1", "completedAt": "2026-08-29T11:00:00"},
        )

        for index, values in enumerate(invalidValues):
            with self.subTest(values=values), self.assertRaises(ValueError):
                gateway.correctMemory(
                    correctionId=f"correction-invalid-{index}",
                    bank="experiences",
                    memoryId="fact-7",
                    correctedText="I meant the active checkout.",
                    **values,
                )

        self.assertEqual(self.hindsight.corrected, [])
        self.assertEqual(self.honcho.corrections, [])

    def test_explicit_credential_is_quarantined_before_receipt_or_backends_fail(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            gateway = MemoryGateway(
                contentFilter=ContentFilter(),
                journal=EncryptedJournal(
                    path=root / "journal.jsonl", keyProvider=_StaticKeyProvider()
                ),
                receiptStore=ReceiptStore(root / "receipts.sqlite3"),
                hindsight=self.hindsight,
                honcho=self.honcho,
                honchoCaptureEnabled=True,
            )

            result = gateway.rememberCompletedTurn(
                _turn(userText='{"password":"short-value"}')
            )

        self.assertEqual(result["status"], "quarantined")
        self.assertEqual(result["findingSummary"], {"explicit_credential": 1})
        self.assertEqual(self.hindsight.retained, [])
        self.assertEqual(self.honcho.turns, [])

    def test_correction_keys_bind_bank_and_memory_target(self) -> None:
        material = json.dumps(
            ["experiences", "fact-7", "correction-1"], separators=(",", ":")
        )
        expected = hashlib.sha256(material.encode("utf-8")).hexdigest()

        self.assertEqual(
            correctionKeyFor("experiences", "fact-7", "correction-1"),
            f"correction:{expected}",
        )
        self.assertNotEqual(
            correctionKeyFor("experiences", "fact-7", "correction-1"),
            correctionKeyFor("doctrine", "fact-7", "correction-1"),
        )
        self.assertNotEqual(
            correctionKeyFor("experiences", "fact-7", "correction-1"),
            correctionKeyFor("experiences", "fact-8", "correction-1"),
        )
        with self.assertRaises(ValueError):
            correctionKeyFor("badbank", "fact-7", "correction-1")
        with self.assertRaises(ValueError):
            correctionKeyFor("experiences", "", "correction-1")

    def test_same_correction_id_for_different_targets_does_not_collide(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            gateway = MemoryGateway(
                contentFilter=ContentFilter(),
                journal=EncryptedJournal(
                    path=root / "journal.jsonl", keyProvider=_StaticKeyProvider()
                ),
                receiptStore=ReceiptStore(root / "receipts.sqlite3"),
                hindsight=self.hindsight,
                honcho=self.honcho,
            )

            first = gateway.correctMemory(
                correctionId="correction-1",
                bank="experiences",
                memoryId="fact-7",
                correctedText="I meant the active checkout.",
            )
            second = gateway.correctMemory(
                correctionId="correction-1",
                bank="doctrine",
                memoryId="fact-9",
                correctedText="I meant the exact path.",
            )

        self.assertEqual(first["status"], "stored")
        self.assertEqual(second["status"], "stored")
        self.assertNotEqual(first["correctionKey"], second["correctionKey"])
        self.assertEqual(len(self.hindsight.corrected), 2)

    def test_correction_404_lands_in_final_absent_target_state(self) -> None:
        self.hindsight.notFoundCorrections = 1
        gateway = self.gateway()
        request = {
            "correctionId": "correction-1",
            "bank": "experiences",
            "memoryId": "fact-observation-7",
            "correctedText": "I meant the active checkout.",
        }

        result = gateway.correctMemory(**request)

        self.assertEqual(result["hindsight"]["status"], "target_absent")
        self.assertEqual(result["status"], "stored_with_backend_errors")
        self.assertEqual(
            [
                call[4]
                for call in self.store.backendCalls
                if call[1] == "hindsight_correction"
            ],
            ["intended", "target_absent"],
        )

    def test_correction_400_lands_in_final_hard_rejected_state(self) -> None:
        self.hindsight.rejectedCorrections = 1
        gateway = self.gateway()
        request = {
            "correctionId": "correction-1",
            "bank": "experiences",
            "memoryId": "fact-observation-7",
            "correctedText": "I meant the active checkout.",
        }

        first = gateway.correctMemory(**request)
        retried = gateway.correctMemory(**request)

        self.assertEqual(first["hindsight"]["status"], "hard_rejected")
        self.assertEqual(first["status"], "stored_with_backend_errors")
        self.assertEqual(retried["hindsight"]["status"], "hard_rejected")
        self.assertEqual(len(self.hindsight.corrected), 1)
        self.assertEqual(
            [
                call[4]
                for call in self.store.backendCalls
                if call[1] == "hindsight_correction"
            ],
            ["intended", "hard_rejected"],
        )

    def test_repeated_correction_does_not_recall_absent_target(self) -> None:
        self.hindsight.notFoundCorrections = 1
        gateway = self.gateway()
        request = {
            "correctionId": "correction-1",
            "bank": "experiences",
            "memoryId": "fact-observation-7",
            "correctedText": "I meant the active checkout.",
        }

        first = gateway.correctMemory(**request)
        retried = gateway.correctMemory(**request)

        self.assertEqual(first["hindsight"]["status"], "target_absent")
        self.assertEqual(retried["hindsight"]["status"], "target_absent")
        self.assertEqual(len(self.hindsight.corrected), 1)

    def test_correction_timeout_persists_honcho_stage_and_never_retries_it(
        self,
    ) -> None:
        self.honcho.correctionFailures = 1
        gateway = self.gateway(capture=True)
        request = {
            "correctionId": "correction-1",
            "bank": "experiences",
            "memoryId": "fact-7",
            "correctedText": "I meant the active checkout.",
            "sessionId": "session-1",
            "completedAt": "2026-08-29T11:00:00+00:00",
        }

        failed = gateway.correctMemory(**request)
        retried = gateway.correctMemory(**request)

        self.assertEqual(failed["status"], "explicit_recovery_required")
        self.assertEqual(retried["status"], "explicit_recovery_required")
        self.assertEqual(len(self.honcho.corrections), 1)
        self.assertEqual(len(self.hindsight.corrected), 1)

    def test_forget_deletes_document_and_journal_but_reports_honcho_limit(self) -> None:
        gateway = self.gateway(capture=True)
        turn = _turn(userText="Correction: instead use the active checkout.")
        gateway.rememberCompletedTurn(turn)

        result = gateway.forgetMemory(turnId="turn-1", agentPeer="codex")

        expectedDocumentId = documentIdFor("codex", "turn-1")
        self.assertEqual(self.hindsight.deleted, [("experiences", expectedDocumentId)])
        self.assertEqual(
            self.journal.events[-2:], ["journal.tombstone", "journal.purge"]
        )
        self.assertEqual(
            self.store.deletions[0], (turnKeyFor("codex", "turn-1"), "deletion_pending")
        )
        self.assertEqual(
            self.store.deletions[-1], (turnKeyFor("codex", "turn-1"), "deleted")
        )
        self.assertEqual(result["honcho"]["status"], "unsupported_exactly")
        self.assertNotIn("full", json.dumps(result).lower())

    def test_forget_skips_hindsight_when_turn_had_no_promotion(self) -> None:
        gateway = self.gateway()
        gateway.rememberCompletedTurn(_turn())

        result = gateway.forgetMemory(turnId="turn-1", agentPeer="codex")

        self.assertEqual(self.hindsight.deleted, [])
        self.assertEqual(result["hindsight"]["status"], "not_applicable")

    def test_forget_keeps_persisted_bank_pending_after_retain_timeout(self) -> None:
        self.hindsight.retainFailures = 1
        gateway = self.gateway()
        gateway.rememberCompletedTurn(
            _turn(userText="Correction: instead use the active checkout.")
        )

        result = gateway.forgetMemory(turnId="turn-1", agentPeer="codex")

        self.assertEqual(result["status"], "partial_failure")
        self.assertEqual(result["hindsight"]["status"], "upsert_unconfirmed")
        self.assertEqual(result["hindsight"]["bank"], "experiences")
        self.assertEqual(self.hindsight.deleted, [])

    def test_unconfirmed_upsert_keeps_deletion_pending_until_resolved(self) -> None:
        self.hindsight.retainFailures = 1
        gateway = self.gateway()
        gateway.rememberCompletedTurn(
            _turn(userText="Correction: instead use the active checkout.")
        )

        first = gateway.forgetMemory(turnId="turn-1", agentPeer="codex")
        second = gateway.forgetMemory(turnId="turn-1", agentPeer="codex")

        self.assertEqual(first["status"], "partial_failure")
        self.assertEqual(first["hindsight"]["status"], "upsert_unconfirmed")
        self.assertEqual(second["status"], "partial_failure")
        self.assertEqual(self.hindsight.deleted, [])
        receipt = self.store.get(turnKeyFor("codex", "turn-1"))
        assert receipt is not None
        self.assertEqual(receipt.deletionState, "deletion_pending")

    def test_legacy_unresolved_backend_rows_block_deletion_without_attempts(
        self,
    ) -> None:
        turnKey = turnKeyFor("codex", "turn-1")
        self.store._reserved.add(turnKey)
        self.store._statuses[turnKey] = "explicit_recovery_required"
        self.store.backendCalls.append(
            (turnKey, "honcho", f"batch:{turnKey}", None, "attempted_unconfirmed")
        )

        result = self.gateway(capture=True).forgetMemory(
            turnId="turn-1", agentPeer="codex"
        )

        self.assertEqual(result["status"], "partial_failure")
        self.assertEqual(result["honcho"]["status"], "attempted_unconfirmed")
        self.assertNotIn(
            (turnKey, "honcho", f"batch:{turnKey}", None, "unsupported_exactly"),
            self.store.backendCalls,
        )

    def test_legacy_intended_hindsight_receipt_blocks_final_deletion(self) -> None:
        turnKey = turnKeyFor("codex", "turn-1")
        self.store._reserved.add(turnKey)
        self.store._statuses[turnKey] = "journaled"
        self.store.backendCalls.append(
            (
                turnKey,
                "hindsight",
                documentIdFor("codex", "turn-1"),
                "doctrine",
                "intended",
            )
        )

        result = self.gateway().forgetMemory(turnId="turn-1", agentPeer="codex")

        self.assertEqual(result["status"], "partial_failure")
        self.assertEqual(result["hindsight"]["status"], "intended")
        self.assertEqual(self.hindsight.deleted, [])
        self.assertEqual(self.store._statuses[turnKey], "deletion_pending")

    def test_forget_rejects_wrong_peer_and_uses_persisted_document_id(self) -> None:
        gateway = self.gateway()
        gateway.rememberCompletedTurn(_turn(userText="I prefer exact paths."))

        with self.assertRaises(ValueError):
            gateway.forgetMemory(turnId="turn-1", agentPeer="hermes")

        self.assertEqual(self.hindsight.deleted, [])

    def test_hindsight_not_found_after_delete_timeout_completes_deletion(self) -> None:
        gateway = self.gateway()
        gateway.rememberCompletedTurn(
            _turn(userText="Correction: instead use the active checkout.")
        )
        self.hindsight.deleteFailures = 1
        first = gateway.forgetMemory(turnId="turn-1", agentPeer="codex")
        self.hindsight.notFoundDeletes = 1

        retried = gateway.forgetMemory(turnId="turn-1", agentPeer="codex")

        self.assertEqual(first["status"], "partial_failure")
        self.assertEqual(retried["status"], "deletion_recorded")

    def test_real_store_and_journal_allow_one_concurrent_capture_writer(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            store = ReceiptStore(root / "receipts.sqlite3")
            journal = EncryptedJournal(
                path=root / "journal.jsonl", keyProvider=_StaticKeyProvider()
            )
            gateway = MemoryGateway(
                contentFilter=ContentFilter(),
                journal=journal,
                receiptStore=store,
                hindsight=self.hindsight,
                honcho=self.honcho,
            )
            barrier = threading.Barrier(2)

            def capture() -> dict[str, object]:
                barrier.wait()
                return gateway.rememberCompletedTurn(_turn())

            with ThreadPoolExecutor(max_workers=2) as executor:
                results = list(executor.map(lambda _: capture(), range(2)))

            self.assertEqual(len((root / "journal.jsonl").read_text().splitlines()), 1)
            self.assertEqual(store.count(), 1)
            statuses = {result["status"] for result in results}
            self.assertIn("stored_journal_only", statuses)
            self.assertTrue(
                statuses <= {"stored_journal_only", "duplicate", "in_progress"}
            )

    def test_forget_orders_tombstone_delete_purge_then_final_receipt(self) -> None:
        events: list[str] = []
        self.journal.events = events
        self.hindsight.events = events
        self.store.events = events
        gateway = self.gateway()
        gateway.rememberCompletedTurn(
            _turn(userText="Correction: instead use the active checkout.")
        )
        events.clear()

        gateway.forgetMemory(turnId="turn-1", agentPeer="codex")

        self.assertEqual(
            events,
            [
                "receipt.deletion_pending",
                "journal.tombstone",
                "hindsight.delete",
                "journal.purge",
                "receipt.deleted",
            ],
        )

    def test_forget_retry_resumes_after_hindsight_delete_interruption(self) -> None:
        gateway = self.gateway()
        gateway.rememberCompletedTurn(
            _turn(userText="Correction: instead use the active checkout.")
        )
        self.hindsight.deleteFailures = 1

        interrupted = gateway.forgetMemory(turnId="turn-1", agentPeer="codex")

        self.assertEqual(interrupted["status"], "partial_failure")
        self.assertNotIn("journal.purge", self.journal.events)
        receipt = self.store.get(turnKeyFor("codex", "turn-1"))
        assert receipt is not None
        self.assertEqual(receipt.deletionState, "deletion_pending")

        resumed = gateway.forgetMemory(turnId="turn-1", agentPeer="codex")

        self.assertEqual(resumed["status"], "deletion_recorded")
        self.assertEqual(len(self.hindsight.deleted), 2)
        self.assertIn("journal.purge", self.journal.events)

    def test_forget_retry_skips_completed_delete_after_purge_interruption(self) -> None:
        gateway = self.gateway()
        gateway.rememberCompletedTurn(
            _turn(userText="Correction: instead use the active checkout.")
        )
        self.journal.purgeFailures = 1

        interrupted = gateway.forgetMemory(turnId="turn-1", agentPeer="codex")
        resumed = gateway.forgetMemory(turnId="turn-1", agentPeer="codex")

        self.assertEqual(interrupted["status"], "partial_failure")
        self.assertEqual(resumed["status"], "deletion_recorded")
        self.assertEqual(len(self.hindsight.deleted), 1)
        self.assertEqual(self.journal.events.count("journal.purge"), 2)

    def test_honcho_backend_id_derives_from_turn_key_not_content(self) -> None:
        gateway = self.gateway(capture=True)
        turn = _turn()
        contentDigest = hashlib.sha256(
            json.dumps(
                asdict(turn), sort_keys=True, separators=(",", ":"), ensure_ascii=False
            ).encode("utf-8")
        ).hexdigest()

        gateway.rememberCompletedTurn(turn)

        honchoIds = [
            backendId
            for _, backend, backendId, _, _ in self.store.backendCalls
            if backend == "honcho"
        ]
        self.assertEqual(honchoIds, [f"batch:{turnKeyFor('codex', 'turn-1')}"] * 2)
        self.assertNotIn(contentDigest, "".join(honchoIds))

    def test_forget_and_remember_contend_on_one_mutation_claim(self) -> None:
        gateway = self.gateway()
        gateway.rememberCompletedTurn(_turn())
        turnKey = turnKeyFor("codex", "turn-1")
        self.store._claims.add((turnKey, "mutate"))

        blockedForget = gateway.forgetMemory(turnId="turn-1", agentPeer="codex")
        blockedRemember = gateway.rememberCompletedTurn(_turn())

        self.assertEqual(blockedForget, {"turnKey": turnKey, "status": "in_progress"})
        self.assertEqual(blockedRemember["status"], "in_progress")
        self.assertEqual(self.store.deletions, [])

    def test_remember_rechecks_deletion_state_after_acquiring_the_claim(
        self,
    ) -> None:
        gateway = self.gateway()
        gateway.rememberCompletedTurn(_turn())
        self.assertEqual(len(self.journal.records), 1)
        self.store.beforeClaim = lambda: gateway.forgetMemory(
            turnId="turn-1", agentPeer="codex"
        )

        replay = gateway.rememberCompletedTurn(_turn())

        self.assertEqual(
            replay,
            {"turnKey": turnKeyFor("codex", "turn-1"), "status": "deleted"},
        )
        self.assertEqual(self.journal.records, [])
        self.assertEqual(
            self.store.deletions[-1], (turnKeyFor("codex", "turn-1"), "deleted")
        )

    def test_forget_rechecks_deletion_state_after_acquiring_the_claim(self) -> None:
        gateway = self.gateway()
        gateway.rememberCompletedTurn(_turn())
        turnKey = turnKeyFor("codex", "turn-1")
        self.store.beforeClaim = lambda: gateway.forgetMemory(
            turnId="turn-1", agentPeer="codex"
        )

        second = gateway.forgetMemory(turnId="turn-1", agentPeer="codex")

        self.assertEqual(second["status"], "deletion_recorded")
        self.assertEqual(second["hindsight"]["status"], "already_processed")
        self.assertEqual(
            self.store.deletions,
            [(turnKey, "deletion_pending"), (turnKey, "deleted")],
        )

    def test_remember_replay_after_forget_stays_deleted_without_new_writes(
        self,
    ) -> None:
        gateway = self.gateway(capture=True)
        turn = _turn(userText="Correction: instead use the active checkout.")
        gateway.rememberCompletedTurn(turn)
        forgotten = gateway.forgetMemory(turnId="turn-1", agentPeer="codex")
        self.assertEqual(forgotten["status"], "deletion_recorded")
        self.assertEqual(self.journal.records, [])
        appendsBefore = self.journal.events.count("journal.append")
        retainedBefore = len(self.hindsight.retained)
        honchoBefore = len(self.honcho.turns)

        replay = gateway.rememberCompletedTurn(turn)

        self.assertEqual(
            replay,
            {"turnKey": turnKeyFor("codex", "turn-1"), "status": "deleted"},
        )
        self.assertEqual(self.journal.records, [])
        self.assertEqual(self.journal.events.count("journal.append"), appendsBefore)
        self.assertEqual(len(self.hindsight.retained), retainedBefore)
        self.assertEqual(len(self.honcho.turns), honchoBefore)

    def test_remember_replay_during_pending_deletion_returns_deleted(self) -> None:
        gateway = self.gateway()
        turn = _turn(userText="Correction: instead use the active checkout.")
        gateway.rememberCompletedTurn(turn)
        self.hindsight.deleteFailures = 1
        interrupted = gateway.forgetMemory(turnId="turn-1", agentPeer="codex")
        self.assertEqual(interrupted["status"], "partial_failure")
        recordsBefore = list(self.journal.records)

        replay = gateway.rememberCompletedTurn(turn)

        self.assertEqual(replay["status"], "deleted")
        self.assertEqual(self.journal.records, recordsBefore)
        self.assertEqual(len(self.hindsight.retained), 1)

    def test_promotion_skips_retain_when_persisted_backend_shows_deletion(
        self,
    ) -> None:
        turnKey = turnKeyFor("codex", "turn-1")
        self.store._reserved.add(turnKey)
        self.store._statuses[turnKey] = "stored"
        self.store.backendCalls.append(
            (
                turnKey,
                "hindsight",
                documentIdFor("codex", "turn-1"),
                "doctrine",
                "deleted",
            )
        )

        result = self.gateway().rememberCompletedTurn(
            _turn(userText="I prefer exact paths.")
        )

        self.assertEqual(result["status"], "deleted")
        self.assertEqual(self.hindsight.retained, [])

    def test_forget_of_quarantined_turn_completes_deletion(self) -> None:
        gateway = self.gateway(capture=True)
        captured = gateway.rememberCompletedTurn(
            _turn(userText="Cookie: session=secret-cookie-value")
        )
        self.assertEqual(captured["status"], "quarantined")
        self.assertEqual(self.journal.records, [])

        result = gateway.forgetMemory(turnId="turn-1", agentPeer="codex")

        self.assertEqual(result["status"], "deletion_recorded")
        self.assertEqual(result["journal"]["status"], "not_found")
        self.assertEqual(result["hindsight"]["status"], "not_applicable")
        self.assertEqual(result["honcho"]["status"], "not_applicable")
        self.assertEqual(
            self.store.deletions[-1], (turnKeyFor("codex", "turn-1"), "deleted")
        )
        self.assertEqual(self.hindsight.deleted, [])
        self.assertEqual(
            [call for call in self.store.backendCalls if call[1] == "honcho"], []
        )

        retried = gateway.forgetMemory(turnId="turn-1", agentPeer="codex")

        self.assertEqual(retried["status"], "deletion_recorded")
        self.assertEqual(retried["honcho"]["status"], "not_applicable")

    def test_forget_of_capture_failed_turn_without_journal_record_completes(
        self,
    ) -> None:
        self.journal.appendFailures = 1
        gateway = self.gateway()
        failed = gateway.rememberCompletedTurn(_turn())
        self.assertEqual(failed["status"], "capture_failed")
        self.assertEqual(self.journal.records, [])

        result = gateway.forgetMemory(turnId="turn-1", agentPeer="codex")

        self.assertEqual(result["status"], "deletion_recorded")
        self.assertEqual(result["journal"]["status"], "not_found")
        self.assertEqual(
            self.store.deletions[-1], (turnKeyFor("codex", "turn-1"), "deleted")
        )

    def test_forget_keeps_partial_failure_while_journal_is_unavailable(self) -> None:
        gateway = self.gateway()
        gateway.rememberCompletedTurn(_turn())
        self.journal.tombstoneFailures = 1

        unavailable = gateway.forgetMemory(turnId="turn-1", agentPeer="codex")
        recovered = gateway.forgetMemory(turnId="turn-1", agentPeer="codex")

        self.assertEqual(unavailable["status"], "partial_failure")
        self.assertEqual(unavailable["journal"]["status"], "not_started")
        self.assertEqual(recovered["status"], "deletion_recorded")
        self.assertEqual(recovered["journal"]["status"], "deleted")

    def test_changed_content_replay_after_forget_stays_deleted(self) -> None:
        gateway = self.gateway()
        gateway.rememberCompletedTurn(
            _turn(userText="Correction: instead use the active checkout.")
        )
        gateway.forgetMemory(turnId="turn-1", agentPeer="codex")

        replay = gateway.rememberCompletedTurn(
            _turn(userText="Entirely different content.")
        )

        self.assertEqual(
            replay,
            {"turnKey": turnKeyFor("codex", "turn-1"), "status": "deleted"},
        )
        self.assertEqual(self.journal.records, [])
        self.assertEqual(len(self.hindsight.retained), 1)

    def test_quarantined_forget_completes_end_to_end_with_real_store(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            store = ReceiptStore(root / "receipts.sqlite3")
            gateway = MemoryGateway(
                contentFilter=ContentFilter(),
                journal=EncryptedJournal(
                    path=root / "journal.jsonl", keyProvider=_StaticKeyProvider()
                ),
                receiptStore=store,
                hindsight=self.hindsight,
                honcho=self.honcho,
                honchoCaptureEnabled=True,
            )
            captured = gateway.rememberCompletedTurn(
                _turn(userText='{"password":"short-value"}')
            )
            self.assertEqual(captured["status"], "quarantined")

            result = gateway.forgetMemory(turnId="turn-1", agentPeer="codex")
            receipt = store.get(turnKeyFor("codex", "turn-1"))

        self.assertEqual(result["status"], "deletion_recorded")
        self.assertEqual(result["journal"]["status"], "not_found")
        assert receipt is not None
        self.assertEqual(receipt.deletionState, "deleted")
        self.assertIsNone(receipt.contentHash)
        self.assertEqual(receipt.findingSummary, ())

    def test_replay_after_forget_stays_deleted_end_to_end_with_real_store(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            journalPath = root / "journal.jsonl"
            store = ReceiptStore(root / "receipts.sqlite3")
            gateway = MemoryGateway(
                contentFilter=ContentFilter(),
                journal=EncryptedJournal(
                    path=journalPath, keyProvider=_StaticKeyProvider()
                ),
                receiptStore=store,
                hindsight=self.hindsight,
                honcho=self.honcho,
            )
            turn = _turn(userText="Correction: instead use the active checkout.")
            gateway.rememberCompletedTurn(turn)
            gateway.forgetMemory(turnId="turn-1", agentPeer="codex")
            linesAfterForget = journalPath.read_text().splitlines()

            matchingReplay = gateway.rememberCompletedTurn(turn)
            changedReplay = gateway.rememberCompletedTurn(
                _turn(userText="Entirely different content.")
            )
            linesAfterReplay = journalPath.read_text().splitlines()
            tombstone = store.get(turnKeyFor("codex", "turn-1"))

        expected = {"turnKey": turnKeyFor("codex", "turn-1"), "status": "deleted"}
        self.assertEqual(matchingReplay, expected)
        self.assertEqual(changedReplay, expected)
        self.assertEqual(len(self.hindsight.retained), 1)
        self.assertEqual(linesAfterReplay, linesAfterForget)
        assert tombstone is not None
        self.assertEqual(tombstone.deletionState, "deleted")
        self.assertIsNone(tombstone.contentHash)

    def test_turn_keys_are_namespaced_by_agent_peer(self) -> None:
        expected = hashlib.sha256(b"codex:turn-1").hexdigest()

        self.assertEqual(turnKeyFor("codex", "turn-1"), f"turn:{expected}")
        self.assertNotEqual(
            turnKeyFor("codex", "turn-1"), turnKeyFor("hermes", "turn-1")
        )
        with self.assertRaises(ValueError):
            turnKeyFor("unknown-agent", "turn-1")

    def test_cross_agent_turn_id_collision_captures_both_with_real_store(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            gateway = MemoryGateway(
                contentFilter=ContentFilter(),
                journal=EncryptedJournal(
                    path=root / "journal.jsonl", keyProvider=_StaticKeyProvider()
                ),
                receiptStore=ReceiptStore(root / "receipts.sqlite3"),
                hindsight=self.hindsight,
                honcho=self.honcho,
            )

            first = gateway.rememberCompletedTurn(_turn(agentPeer="codex"))
            second = gateway.rememberCompletedTurn(_turn(agentPeer="claude-code"))
            journalLines = (root / "journal.jsonl").read_text().splitlines()

        self.assertEqual(first["status"], "stored_journal_only")
        self.assertEqual(second["status"], "stored_journal_only")
        self.assertNotEqual(first["turnKey"], second["turnKey"])
        self.assertEqual(len(journalLines), 2)


class _BlockingRenewStore:
    """Delegate to a real store, pausing one renew so a forget can interleave."""

    def __init__(self, store: ReceiptStore, targetRenewCall: int) -> None:
        self._store = store
        self._target = targetRenewCall
        self._count = 0
        self.renewResults: list[bool] = []
        self.reached = threading.Event()
        self.release = threading.Event()

    def __getattr__(self, name: str) -> object:
        return getattr(self._store, name)

    def renewStage(
        self,
        turnId: str,
        stage: str,
        claimToken: str,
        *,
        leaseSeconds: float = 30.0,
    ) -> bool:
        self._count += 1
        if self._count == self._target:
            self.reached.set()
            if not self.release.wait(timeout=10):
                raise RuntimeError("race test release timed out")
        result = self._store.renewStage(
            turnId, stage, claimToken, leaseSeconds=leaseSeconds
        )
        self.renewResults.append(result)
        return result


class _BlockingAppendJournal:
    def __init__(self, journal: EncryptedJournal) -> None:
        self._journal = journal
        self.reached = threading.Event()
        self.release = threading.Event()

    def __getattr__(self, name: str) -> object:
        return getattr(self._journal, name)

    def append(self, record: dict[str, object]) -> str:
        self.reached.set()
        if not self.release.wait(timeout=10):
            raise RuntimeError("race test release timed out")
        return self._journal.append(record)


class PostDeleteRaceTests(unittest.TestCase):
    """After deletion_recorded, a released blocked remember must write nothing."""

    def setUp(self) -> None:
        self.hindsight = _Hindsight()
        self.honcho = _Honcho()

    def _runRace(
        self, *, userText: str, capture: bool, targetRenewCall: int
    ) -> tuple[object, object, object]:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            realStore = ReceiptStore(root / "receipts.sqlite3")
            store = _BlockingRenewStore(realStore, targetRenewCall)
            journal = EncryptedJournal(
                path=root / "journal.jsonl", keyProvider=_StaticKeyProvider()
            )
            gateway = MemoryGateway(
                contentFilter=ContentFilter(),
                journal=journal,
                receiptStore=store,
                hindsight=self.hindsight,
                honcho=self.honcho,
                honchoCaptureEnabled=capture,
            )
            clock = [1000.0]
            turnKey = turnKeyFor("codex", "turn-1")
            with (
                mock.patch(
                    "memoryOs.receiptStore.time.time",
                    side_effect=lambda: clock[0],
                ),
                ThreadPoolExecutor(max_workers=1) as executor,
            ):
                blocked = executor.submit(
                    gateway.rememberCompletedTurn, _turn(userText=userText)
                )
                try:
                    self.assertTrue(store.reached.wait(timeout=10))

                    first = gateway.forgetMemory(turnId="turn-1", agentPeer="codex")
                    if first["status"] == "in_progress":
                        clock[0] = 2000.0
                        final = gateway.forgetMemory(turnId="turn-1", agentPeer="codex")
                    else:
                        final = first
                    self.assertEqual(final["status"], "deletion_recorded")
                finally:
                    store.release.set()
                with self.assertRaises((ReceiptConflictError, RuntimeError)):
                    blocked.result(timeout=10)
            liveRecord = journal.get(turnKey)
            receipt = realStore.get(turnKey)
        return liveRecord, receipt, final

    def test_released_remember_cannot_reappend_journal_after_deletion(self) -> None:
        liveRecord, receipt, final = self._runRace(
            userText="Summarize the local system.",
            capture=False,
            targetRenewCall=1,
        )

        self.assertIsNone(liveRecord)
        self.assertEqual(final["journal"]["status"], "not_found")
        assert receipt is not None
        self.assertEqual(receipt.deletionState, "deleted")
        self.assertIsNone(receipt.contentHash)

    def test_released_remember_cannot_write_hindsight_after_deletion(self) -> None:
        liveRecord, receipt, _ = self._runRace(
            userText="Correction: instead use the active checkout.",
            capture=False,
            targetRenewCall=3,
        )

        self.assertEqual(self.hindsight.retained, [])
        self.assertEqual(self.hindsight.deleted, [])
        self.assertIsNone(liveRecord)
        assert receipt is not None
        self.assertEqual(receipt.deletionState, "deleted")

    def test_released_remember_cannot_write_honcho_after_deletion(self) -> None:
        liveRecord, receipt, _ = self._runRace(
            userText="Summarize the local system.",
            capture=True,
            targetRenewCall=3,
        )

        self.assertEqual(self.honcho.turns, [])
        self.assertIsNone(liveRecord)
        assert receipt is not None
        self.assertEqual(receipt.deletionState, "deleted")

    def test_forget_stays_pending_while_journal_append_can_land_after_expiry(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            realStore = ReceiptStore(root / "receipts.sqlite3")
            store = _BlockingRenewStore(realStore, targetRenewCall=999)
            realJournal = EncryptedJournal(
                path=root / "journal.jsonl", keyProvider=_StaticKeyProvider()
            )
            journal = _BlockingAppendJournal(realJournal)
            gateway = MemoryGateway(
                contentFilter=ContentFilter(),
                journal=journal,
                receiptStore=store,
                hindsight=self.hindsight,
            )
            clock = [1000.0]
            turnKey = turnKeyFor("codex", "turn-1")
            with (
                mock.patch(
                    "memoryOs.receiptStore.time.time",
                    side_effect=lambda: clock[0],
                ),
                ThreadPoolExecutor(max_workers=1) as executor,
            ):
                blocked = executor.submit(gateway.rememberCompletedTurn, _turn())
                try:
                    self.assertTrue(journal.reached.wait(timeout=10))
                    self.assertEqual(store.renewResults, [True])
                    clock[0] = 2000.0

                    result = gateway.forgetMemory(turnId="turn-1", agentPeer="codex")

                    self.assertEqual(result["status"], "partial_failure")
                finally:
                    journal.release.set()
                with self.assertRaises(ReceiptConflictError):
                    blocked.result(timeout=10)

            receipt = realStore.get(turnKey)
            pending = realStore.pendingMutation(turnKey)
            liveRecord = realJournal.get(turnKey)

        assert receipt is not None
        self.assertEqual(receipt.deletionState, "deletion_pending")
        assert pending is not None
        self.assertEqual(pending.operation, "journal_append")
        self.assertIsNotNone(liveRecord)

    def test_forget_stays_pending_while_hindsight_retain_can_land_after_expiry(
        self,
    ) -> None:
        reached = threading.Event()
        release = threading.Event()

        def blockRetain() -> None:
            reached.set()
            if not release.wait(timeout=10):
                raise RuntimeError("race test release timed out")

        self.hindsight.beforeRetain = blockRetain
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            realStore = ReceiptStore(root / "receipts.sqlite3")
            store = _BlockingRenewStore(realStore, targetRenewCall=999)
            journal = EncryptedJournal(
                path=root / "journal.jsonl", keyProvider=_StaticKeyProvider()
            )
            gateway = MemoryGateway(
                contentFilter=ContentFilter(),
                journal=journal,
                receiptStore=store,
                hindsight=self.hindsight,
            )
            clock = [1000.0]
            turnKey = turnKeyFor("codex", "turn-1")
            with (
                mock.patch(
                    "memoryOs.receiptStore.time.time",
                    side_effect=lambda: clock[0],
                ),
                ThreadPoolExecutor(max_workers=1) as executor,
            ):
                blocked = executor.submit(
                    gateway.rememberCompletedTurn,
                    _turn(userText="Correction: instead use the active checkout."),
                )
                try:
                    self.assertTrue(reached.wait(timeout=10))
                    self.assertTrue(store.renewResults[-1])
                    clock[0] = 2000.0

                    result = gateway.forgetMemory(turnId="turn-1", agentPeer="codex")

                    self.assertEqual(result["status"], "partial_failure")
                finally:
                    release.set()
                with self.assertRaises(ReceiptConflictError):
                    blocked.result(timeout=10)

            receipt = realStore.get(turnKey)
            pending = realStore.pendingMutation(turnKey)

        assert receipt is not None
        self.assertEqual(receipt.deletionState, "deletion_pending")
        assert pending is not None
        self.assertEqual(pending.operation, "hindsight_retain")
        self.assertEqual(len(self.hindsight.retained), 1)
        self.assertEqual(self.hindsight.deleted, [])

    def test_live_hindsight_retain_cannot_be_reconciled_during_takeover(
        self,
    ) -> None:
        reached = threading.Event()
        release = threading.Event()

        def blockRetain() -> None:
            reached.set()
            if not release.wait(timeout=10):
                raise RuntimeError("race test release timed out")

        self.hindsight.beforeRetain = blockRetain
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            realStore = ReceiptStore(root / "receipts.sqlite3")
            store = _BlockingRenewStore(realStore, targetRenewCall=999)
            journal = EncryptedJournal(
                path=root / "journal.jsonl", keyProvider=_StaticKeyProvider()
            )
            gateway = MemoryGateway(
                contentFilter=ContentFilter(),
                journal=journal,
                receiptStore=store,
                hindsight=self.hindsight,
            )
            clock = [1000.0]
            turnKey = turnKeyFor("codex", "turn-1")
            documentId = documentIdFor("codex", "turn-1")
            with (
                mock.patch(
                    "memoryOs.receiptStore.time.time",
                    side_effect=lambda: clock[0],
                ),
                ThreadPoolExecutor(max_workers=1) as executor,
            ):
                blocked = executor.submit(
                    gateway.rememberCompletedTurn,
                    _turn(userText="Correction: instead use the active checkout."),
                )
                self.assertTrue(reached.wait(timeout=10))
                pending = realStore.pendingMutation(turnKey)
                assert pending is not None
                self.assertEqual(pending.operation, "hindsight_retain")
                clock[0] = 2000.0

                first = gateway.forgetMemory(turnId="turn-1", agentPeer="codex")
                self.assertEqual(first["status"], "partial_failure")

                takeoverClaim = realStore.claimStage(turnKey, "mutate")
                assert takeoverClaim is not None
                try:
                    with self.assertRaises(ReceiptConflictError):
                        realStore.reconcileMutation(
                            turnKey,
                            pending.attemptId,
                            stage="mutate",
                            claimToken=takeoverClaim,
                        )
                except BaseException:
                    release.set()
                    raise
                finally:
                    realStore.releaseStage(turnKey, "mutate", takeoverClaim)

                repeated = gateway.forgetMemory(turnId="turn-1", agentPeer="codex")
                self.assertEqual(repeated["status"], "partial_failure")

                release.set()
                with self.assertRaises(ReceiptConflictError):
                    blocked.result(timeout=10)
                self.assertEqual(len(self.hindsight.retained), 1)

                recoveryClaim = realStore.claimStage(turnKey, "mutate")
                assert recoveryClaim is not None
                try:
                    realStore.recordBackend(
                        turnKey,
                        "hindsight",
                        documentId,
                        "stored",
                        bank="experiences",
                        stage="mutate",
                        claimToken=recoveryClaim,
                    )
                    realStore.reconcileMutation(
                        turnKey,
                        pending.attemptId,
                        stage="mutate",
                        claimToken=recoveryClaim,
                    )
                finally:
                    realStore.releaseStage(turnKey, "mutate", recoveryClaim)

                final = gateway.forgetMemory(turnId="turn-1", agentPeer="codex")
                writesAtDeletion = len(self.hindsight.retained)

            receipt = realStore.get(turnKey)

        self.assertEqual(final["status"], "deletion_recorded")
        self.assertEqual(len(self.hindsight.retained), writesAtDeletion)
        assert receipt is not None
        self.assertEqual(receipt.deletionState, "deleted")

    def test_later_delete_does_not_confirm_a_live_hindsight_retain(self) -> None:
        reached = threading.Event()
        release = threading.Event()

        def blockRetain() -> None:
            reached.set()
            if not release.wait(timeout=10):
                raise RuntimeError("race test release timed out")

        self.hindsight.beforeRetain = blockRetain
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            realStore = ReceiptStore(root / "receipts.sqlite3")
            store = _BlockingRenewStore(realStore, targetRenewCall=999)
            gateway = MemoryGateway(
                contentFilter=ContentFilter(),
                journal=EncryptedJournal(
                    path=root / "journal.jsonl", keyProvider=_StaticKeyProvider()
                ),
                receiptStore=store,
                hindsight=self.hindsight,
            )
            clock = [1000.0]
            turnKey = turnKeyFor("codex", "turn-1")
            documentId = documentIdFor("codex", "turn-1")
            with (
                mock.patch(
                    "memoryOs.receiptStore.time.time",
                    side_effect=lambda: clock[0],
                ),
                ThreadPoolExecutor(max_workers=1) as executor,
            ):
                blocked = executor.submit(
                    gateway.rememberCompletedTurn,
                    _turn(userText="Correction: instead use the active checkout."),
                )
                self.assertTrue(reached.wait(timeout=10))
                pending = realStore.pendingMutation(turnKey)
                assert pending is not None
                clock[0] = 2000.0

                first = gateway.forgetMemory(turnId="turn-1", agentPeer="codex")
                self.assertEqual(first["status"], "partial_failure")

                takeoverClaim = realStore.claimStage(turnKey, "mutate")
                assert takeoverClaim is not None
                try:
                    realStore.recordBackend(
                        turnKey,
                        "hindsight",
                        documentId,
                        "deleted",
                        bank="experiences",
                        stage="mutate",
                        claimToken=takeoverClaim,
                    )
                    with self.assertRaises(ReceiptConflictError):
                        realStore.reconcileMutation(
                            turnKey,
                            pending.attemptId,
                            stage="mutate",
                            claimToken=takeoverClaim,
                        )
                except BaseException:
                    release.set()
                    raise
                finally:
                    realStore.releaseStage(turnKey, "mutate", takeoverClaim)

                repeated = gateway.forgetMemory(turnId="turn-1", agentPeer="codex")
                self.assertEqual(repeated["status"], "partial_failure")

                release.set()
                with self.assertRaises(ReceiptConflictError):
                    blocked.result(timeout=10)
                afterRelease = gateway.forgetMemory(turnId="turn-1", agentPeer="codex")

            receipt = realStore.get(turnKey)
            stillPending = realStore.pendingMutation(turnKey)

        self.assertEqual(afterRelease["status"], "partial_failure")
        self.assertEqual(len(self.hindsight.retained), 1)
        assert stillPending is not None
        assert receipt is not None
        self.assertEqual(receipt.deletionState, "deletion_pending")

    def test_forget_stays_pending_while_honcho_add_can_land_after_expiry(
        self,
    ) -> None:
        reached = threading.Event()
        release = threading.Event()

        def blockAdd() -> None:
            reached.set()
            if not release.wait(timeout=10):
                raise RuntimeError("race test release timed out")

        self.honcho.beforeAddTurn = blockAdd
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            realStore = ReceiptStore(root / "receipts.sqlite3")
            store = _BlockingRenewStore(realStore, targetRenewCall=999)
            journal = EncryptedJournal(
                path=root / "journal.jsonl", keyProvider=_StaticKeyProvider()
            )
            gateway = MemoryGateway(
                contentFilter=ContentFilter(),
                journal=journal,
                receiptStore=store,
                hindsight=self.hindsight,
                honcho=self.honcho,
                honchoCaptureEnabled=True,
            )
            clock = [1000.0]
            turnKey = turnKeyFor("codex", "turn-1")
            with (
                mock.patch(
                    "memoryOs.receiptStore.time.time",
                    side_effect=lambda: clock[0],
                ),
                ThreadPoolExecutor(max_workers=1) as executor,
            ):
                blocked = executor.submit(gateway.rememberCompletedTurn, _turn())
                try:
                    self.assertTrue(reached.wait(timeout=10))
                    self.assertTrue(store.renewResults[-1])
                    clock[0] = 2000.0

                    result = gateway.forgetMemory(turnId="turn-1", agentPeer="codex")

                    self.assertEqual(result["status"], "partial_failure")
                    self.assertEqual(
                        result["honcho"]["status"], "attempted_unconfirmed"
                    )
                finally:
                    release.set()
                with self.assertRaises(ReceiptConflictError):
                    blocked.result(timeout=10)

            receipt = realStore.get(turnKey)
            pending = realStore.pendingMutation(turnKey)

        assert receipt is not None
        self.assertEqual(receipt.deletionState, "deletion_pending")
        assert pending is not None
        self.assertEqual(pending.operation, "honcho_add")
        self.assertEqual(len(self.honcho.turns), 1)


class _BlockingTombstoneJournal:
    """Delegate to a fake journal, pausing inside tombstone for a race test."""

    def __init__(self, journal: _Journal) -> None:
        self._journal = journal
        self.reached = threading.Event()
        self.release = threading.Event()

    def __getattr__(self, name: str) -> object:
        return getattr(self._journal, name)

    def tombstone(self, recordId: str) -> bool:
        self.reached.set()
        if not self.release.wait(timeout=10):
            raise RuntimeError("race test release timed out")
        return self._journal.tombstone(recordId)


class _UnavailableJournal(_Journal):
    def get(self, recordId: str) -> dict[str, object] | None:
        raise RuntimeError("journal unavailable")


_DOCTRINE_RULE = "Always keep the ledger notes local."
_DOCTRINE_PREFERENCE = "I prefer exact paths."


class DoctrineApprovalTests(unittest.TestCase):
    """Owner doctrine approval consumer over a real receipt store."""

    def setUp(self) -> None:
        self.hindsight = _Hindsight()
        self.honcho = _Honcho()
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.storePath = self.root / "receipts.sqlite3"
        self.store = ReceiptStore(self.storePath)

    def realJournal(self) -> EncryptedJournal:
        return EncryptedJournal(
            path=self.root / "journal.jsonl", keyProvider=_StaticKeyProvider()
        )

    def gateway(
        self, journal: object = None, *, capture: bool = False
    ) -> MemoryGateway:
        return MemoryGateway(
            contentFilter=ContentFilter(),
            journal=journal if journal is not None else self.realJournal(),
            receiptStore=self.store,
            hindsight=self.hindsight,
            honcho=self.honcho,
            honchoCaptureEnabled=capture,
        )

    def queue(
        self, gateway: MemoryGateway, *, turnId: str = "turn-1", userText: str
    ) -> str:
        result = gateway.rememberCompletedTurn(_turn(turnId=turnId, userText=userText))
        self.assertEqual(result["hindsight"]["status"], "confirmation_required")
        return str(result["turnKey"])

    def hindsightRow(self, turnKey: str) -> object:
        receipt = self.store.get(turnKey)
        assert receipt is not None
        row = next(
            (backend for backend in receipt.backends if backend.backend == "hindsight"),
            None,
        )
        assert row is not None
        return row

    def assertUntouched(self, turnKey: str) -> None:
        row = self.hindsightRow(turnKey)
        self.assertEqual(row.status, "confirmation_required")
        self.assertIsNone(self.store.pendingMutation(turnKey))
        self.assertEqual(self.hindsight.retained, [])
        claim = self.store.claimStage(turnKey, "mutate")
        self.assertIsNotNone(claim)
        assert claim is not None
        self.store.releaseStage(turnKey, "mutate", claim)

    def test_pending_doctrine_lists_content_free_candidates_oldest_first(self) -> None:
        journal = _Journal()
        journal.purgeFailures = 1
        gateway = self.gateway(journal)
        ruleKey = self.queue(gateway, turnId="turn-1", userText=_DOCTRINE_RULE)
        preferenceKey = self.queue(
            gateway, turnId="turn-2", userText=_DOCTRINE_PREFERENCE
        )
        gateway.rememberCompletedTurn(
            _turn(turnId="turn-3", userText="Correction: instead use port 8888.")
        )
        gateway.rememberCompletedTurn(_turn(turnId="turn-4"))

        candidates = gateway.listDoctrineCandidates()

        self.assertEqual(
            candidates,
            [
                {
                    "turnKey": ruleKey,
                    "documentId": documentIdFor("codex", "turn-1"),
                    "bank": "doctrine",
                    "kind": "rule",
                    "recordedAt": self.hindsightRow(ruleKey).createdAt,
                },
                {
                    "turnKey": preferenceKey,
                    "documentId": documentIdFor("codex", "turn-2"),
                    "bank": "doctrine",
                    "kind": "preference",
                    "recordedAt": self.hindsightRow(preferenceKey).createdAt,
                },
            ],
        )
        serialized = json.dumps(candidates)
        self.assertNotIn("ledger", serialized)
        self.assertNotIn("exact paths", serialized)
        self.assertEqual(
            [item["turnKey"] for item in gateway.listDoctrineCandidates(limit=1)],
            [ruleKey],
        )
        for badLimit in (0, -1, 1001, True, "10"):
            with self.subTest(limit=badLimit), self.assertRaises(ValueError):
                gateway.listDoctrineCandidates(badLimit)  # type: ignore[arg-type]

        # A turn whose deletion has started is no longer a candidate even
        # though its backend row may still read confirmation_required.
        interrupted = gateway.forgetMemory(turnId="turn-2", agentPeer="codex")
        self.assertEqual(interrupted["status"], "partial_failure")
        self.assertEqual(
            [item["turnKey"] for item in gateway.listDoctrineCandidates()],
            [ruleKey],
        )

    def test_approve_retains_only_the_bounded_sentence_under_claim_and_row(
        self,
    ) -> None:
        journal = self.realJournal()
        gateway = self.gateway(journal)
        userText = (
            "This background sentence is only context. "
            f"{_DOCTRINE_RULE} "
            "This trailing sentence is unrelated."
        )
        turnKey = self.queue(gateway, userText=userText)
        documentId = documentIdFor("codex", "turn-1")
        observed: list[tuple[object, object, object, object]] = []

        def inspect() -> None:
            pending = self.store.pendingMutation(turnKey)
            row = self.hindsightRow(turnKey)
            observed.append(
                (
                    getattr(pending, "operation", None),
                    row.status,
                    row.kind,
                    self.store.claimStage(turnKey, "mutate"),
                )
            )

        self.hindsight.beforeRetain = inspect

        result = gateway.approveDoctrineCandidate(turnKey)

        self.assertEqual(
            result,
            {
                "turnKey": turnKey,
                "status": "stored",
                "documentId": documentId,
                "bank": "doctrine",
                "kind": "rule",
            },
        )
        # The mutation row and the intended transition precede the vendor
        # call, and the mutate claim is held throughout.
        self.assertEqual(observed, [("hindsight_retain", "intended", "rule", None)])
        self.assertEqual(
            self.hindsight.retained,
            [
                {
                    "bank": "doctrine",
                    "text": _DOCTRINE_RULE,
                    "documentId": documentId,
                    "timestamp": "2026-08-29T10:30:00+00:00",
                    "tags": ["owner-approved", "rule", "agent:codex"],
                }
            ],
        )
        row = self.hindsightRow(turnKey)
        self.assertEqual(
            (row.status, row.bank, row.kind), ("stored", "doctrine", "rule")
        )
        self.assertIsNone(self.store.pendingMutation(turnKey))
        receipt = self.store.get(turnKey)
        assert receipt is not None
        self.assertEqual(receipt.status, "stored")
        self.assertEqual(receipt.deletionState, "active")
        self.assertIsNotNone(journal.get(turnKey))
        self.assertEqual(gateway.listDoctrineCandidates(), [])
        claim = self.store.claimStage(turnKey, "mutate")
        self.assertIsNotNone(claim)
        assert claim is not None
        self.store.releaseStage(turnKey, "mutate", claim)

        repeated = gateway.approveDoctrineCandidate(turnKey)

        self.assertEqual(
            repeated,
            {
                "turnKey": turnKey,
                "status": "already_stored",
                "documentId": documentId,
                "bank": "doctrine",
                "kind": "rule",
            },
        )
        self.assertEqual(len(self.hindsight.retained), 1)
        duplicate = gateway.rememberCompletedTurn(_turn(userText=userText))
        self.assertEqual(duplicate["status"], "duplicate")
        self.assertEqual(len(self.hindsight.retained), 1)

    def test_approve_is_refused_once_a_forget_has_started(self) -> None:
        journal = _Journal()
        journal.purgeFailures = 1
        gateway = self.gateway(journal)
        turnKey = self.queue(gateway, userText=_DOCTRINE_RULE)

        interrupted = gateway.forgetMemory(turnId="turn-1", agentPeer="codex")
        pendingApproval = gateway.approveDoctrineCandidate(turnKey)
        pendingRejection = gateway.rejectDoctrineCandidate(turnKey, "other")
        completed = gateway.forgetMemory(turnId="turn-1", agentPeer="codex")
        deletedApproval = gateway.approveDoctrineCandidate(turnKey)

        self.assertEqual(interrupted["status"], "partial_failure")
        self.assertEqual(pendingApproval["status"], "deleted")
        self.assertEqual(pendingRejection["status"], "deleted")
        self.assertEqual(completed["status"], "deletion_recorded")
        self.assertEqual(deletedApproval["status"], "deleted")
        self.assertEqual(self.hindsight.retained, [])
        self.assertEqual(self.hindsight.deleted, [])
        self.assertEqual(self.hindsightRow(turnKey).status, "target_absent")

    def test_forget_racing_an_approve_waits_behind_the_mutate_claim(self) -> None:
        reached = threading.Event()
        release = threading.Event()

        def blockRetain() -> None:
            reached.set()
            if not release.wait(timeout=10):
                raise RuntimeError("race test release timed out")

        self.hindsight.beforeRetain = blockRetain
        gateway = self.gateway()
        turnKey = self.queue(gateway, userText=_DOCTRINE_RULE)
        documentId = documentIdFor("codex", "turn-1")
        with ThreadPoolExecutor(max_workers=1) as executor:
            approval = executor.submit(gateway.approveDoctrineCandidate, turnKey)
            try:
                self.assertTrue(reached.wait(timeout=10))
                blocked = gateway.forgetMemory(turnId="turn-1", agentPeer="codex")
                self.assertEqual(blocked, {"turnKey": turnKey, "status": "in_progress"})
                self.assertEqual(self.hindsight.deleted, [])
            finally:
                release.set()
            self.assertEqual(approval.result(timeout=10)["status"], "stored")

        forgotten = gateway.forgetMemory(turnId="turn-1", agentPeer="codex")

        self.assertEqual(forgotten["status"], "deletion_recorded")
        self.assertEqual(forgotten["hindsight"]["status"], "deleted")
        self.assertEqual(self.hindsight.deleted, [("doctrine", documentId)])

    def test_approve_racing_a_forget_waits_behind_the_mutate_claim(self) -> None:
        journal = _BlockingTombstoneJournal(_Journal())
        gateway = self.gateway(journal)
        turnKey = self.queue(gateway, userText=_DOCTRINE_RULE)
        with ThreadPoolExecutor(max_workers=1) as executor:
            deletion = executor.submit(
                gateway.forgetMemory, turnId="turn-1", agentPeer="codex"
            )
            try:
                self.assertTrue(journal.reached.wait(timeout=10))
                blocked = gateway.approveDoctrineCandidate(turnKey)
                self.assertEqual(blocked, {"turnKey": turnKey, "status": "in_progress"})
                blockedRejection = gateway.rejectDoctrineCandidate(turnKey, "other")
                self.assertEqual(blockedRejection["status"], "in_progress")
            finally:
                journal.release.set()
            self.assertEqual(deletion.result(timeout=10)["status"], "deletion_recorded")

        self.assertEqual(gateway.approveDoctrineCandidate(turnKey)["status"], "deleted")
        self.assertEqual(self.hindsight.retained, [])

    def test_approve_timeout_leaves_recovery_required_until_reconciled(self) -> None:
        self.hindsight.retainFailures = 1
        gateway = self.gateway()
        turnKey = self.queue(gateway, userText=_DOCTRINE_RULE)
        documentId = documentIdFor("codex", "turn-1")

        failed = gateway.approveDoctrineCandidate(turnKey)
        retried = gateway.approveDoctrineCandidate(turnKey)
        rejected = gateway.rejectDoctrineCandidate(turnKey, "other")

        self.assertEqual(failed["status"], "upsert_unconfirmed")
        self.assertEqual(failed["documentId"], documentId)
        self.assertEqual(retried["status"], "explicit_recovery_required")
        self.assertEqual(rejected["status"], "explicit_recovery_required")
        self.assertEqual(len(self.hindsight.retained), 1)
        pending = self.store.pendingMutation(turnKey)
        assert pending is not None
        self.assertEqual(pending.operation, "hindsight_retain")
        self.assertEqual(self.hindsightRow(turnKey).status, "upsert_unconfirmed")
        receipt = self.store.get(turnKey)
        assert receipt is not None
        self.assertEqual(receipt.status, "explicit_recovery_required")
        self.assertEqual(gateway.listDoctrineCandidates(), [])

        forgotten = gateway.forgetMemory(turnId="turn-1", agentPeer="codex")

        self.assertEqual(forgotten["status"], "partial_failure")
        self.assertEqual(self.hindsight.deleted, [])

        # Only an in-store confirmed backend result releases the row; the
        # forget then removes the owner-approved document.
        claim = self.store.claimStage(turnKey, "mutate")
        assert claim is not None
        self.store.recordBackend(
            turnKey,
            "hindsight",
            documentId,
            "stored",
            bank="doctrine",
            stage="mutate",
            claimToken=claim,
        )
        self.store.reconcileMutation(
            turnKey, pending.attemptId, stage="mutate", claimToken=claim
        )
        self.store.releaseStage(turnKey, "mutate", claim)

        completed = gateway.forgetMemory(turnId="turn-1", agentPeer="codex")

        self.assertEqual(completed["status"], "deletion_recorded")
        self.assertEqual(self.hindsight.deleted, [("doctrine", documentId)])

    def test_approve_hard_rejection_completes_the_mutation_row(self) -> None:
        self.hindsight.rejectedRetains = 1
        gateway = self.gateway(capture=True)
        turnKey = self.queue(gateway, userText=_DOCTRINE_RULE)
        before = self.store.get(turnKey)
        assert before is not None
        self.assertEqual(before.status, "stored")

        result = gateway.approveDoctrineCandidate(turnKey)
        repeated = gateway.approveDoctrineCandidate(turnKey)

        self.assertEqual(result["status"], "hard_rejected")
        self.assertEqual(repeated["status"], "not_pending")
        self.assertEqual(len(self.hindsight.retained), 1)
        self.assertIsNone(self.store.pendingMutation(turnKey))
        self.assertEqual(self.hindsightRow(turnKey).status, "hard_rejected")
        after = self.store.get(turnKey)
        assert after is not None
        self.assertEqual(after.status, "stored_with_backend_errors")
        self.assertEqual(
            gateway.forgetMemory(turnId="turn-1", agentPeer="codex")["status"],
            "deletion_recorded",
        )

    def test_approve_refusals_make_zero_vendor_calls_and_change_nothing(
        self,
    ) -> None:
        journal = _Journal()
        gateway = self.gateway(journal)
        turnKey = self.queue(gateway, userText=_DOCTRINE_PREFERENCE)
        record = journal.records[0]
        credential = "".join(("aZ9+3kLm7", "Qx2vNp8Rb4", "Tc6Wd1Yf0HsJ"))
        cases: tuple[tuple[str, dict[str, object], str], ...] = (
            (
                "no_candidate",
                {"userText": "Summarize the local system."},
                "policy_mismatch",
            ),
            ("kind_differs", {"userText": _DOCTRINE_RULE}, "policy_mismatch"),
            (
                "bank_differs",
                {"userText": "Correction: instead use the active checkout."},
                "policy_mismatch",
            ),
            ("empty_text", {"userText": ""}, "policy_mismatch"),
            ("non_text", {"userText": None}, "record_mismatch"),
            (
                "secret_bearing",
                {"userText": f"I prefer token {credential}."},
                "secret_bearing",
            ),
            (
                "filter_rejected",
                {"userText": "Cookie: session=secret-cookie-value"},
                "filter_rejected",
            ),
            ("turn_id_differs", {"turnId": "turn-2"}, "record_mismatch"),
            ("peer_differs", {"agentPeer": "hermes"}, "record_mismatch"),
            (
                "completed_at_naive",
                {"completedAt": "2026-08-29T10:30:00"},
                "record_mismatch",
            ),
        )
        for label, changes, expected in cases:
            with self.subTest(case=label):
                journal.records = [{**record, **changes}]
                result = gateway.approveDoctrineCandidate(turnKey)
                self.assertEqual(
                    result,
                    {
                        "turnKey": turnKey,
                        "status": expected,
                        "documentId": documentIdFor("codex", "turn-1"),
                        "bank": "doctrine",
                        "kind": "preference",
                    },
                )
                self.assertNotIn(credential, json.dumps(result))
                self.assertUntouched(turnKey)
        journal.records = []
        self.assertEqual(
            gateway.approveDoctrineCandidate(turnKey)["status"],
            "journal_record_missing",
        )
        self.assertUntouched(turnKey)
        unavailable = self.gateway(_UnavailableJournal())
        self.assertEqual(
            unavailable.approveDoctrineCandidate(turnKey)["status"],
            "journal_unavailable",
        )
        self.assertUntouched(turnKey)
        self.assertEqual(
            [item["turnKey"] for item in gateway.listDoctrineCandidates()],
            [turnKey],
        )

        journal.records = [record]
        self.assertEqual(gateway.approveDoctrineCandidate(turnKey)["status"], "stored")
        self.assertEqual(self.hindsight.retained[0]["text"], _DOCTRINE_PREFERENCE)

    def test_reject_records_owner_rejected_and_keeps_the_journal_record(
        self,
    ) -> None:
        journal = self.realJournal()
        gateway = self.gateway(journal)
        turnKey = self.queue(gateway, userText=_DOCTRINE_RULE)
        documentId = documentIdFor("codex", "turn-1")

        for badReason in ("because", "", "WRONG_CLASS", None, 3):
            with self.subTest(reason=badReason), self.assertRaises(ValueError):
                gateway.rejectDoctrineCandidate(turnKey, badReason)  # type: ignore[arg-type]
        self.assertUntouched(turnKey)

        result = gateway.rejectDoctrineCandidate(turnKey, "wrong_class")

        self.assertEqual(
            result,
            {
                "turnKey": turnKey,
                "status": "owner_rejected",
                "documentId": documentId,
                "bank": "doctrine",
                "kind": "rule",
                "reason": "wrong_class",
            },
        )
        row = self.hindsightRow(turnKey)
        self.assertEqual(row.status, "owner_rejected")
        self.assertEqual(row.rejectionReason, "wrong_class")
        self.assertIsNone(self.store.pendingMutation(turnKey))
        receipt = self.store.get(turnKey)
        assert receipt is not None
        self.assertEqual(receipt.status, "stored_journal_only")
        self.assertEqual(receipt.deletionState, "active")
        self.assertIsNotNone(journal.get(turnKey))
        self.assertEqual(gateway.listDoctrineCandidates(), [])
        self.assertEqual(self.hindsight.retained, [])

        self.assertEqual(
            gateway.rejectDoctrineCandidate(turnKey, "other")["status"],
            "already_rejected",
        )
        self.assertEqual(
            gateway.approveDoctrineCandidate(turnKey)["status"], "already_rejected"
        )
        self.assertEqual(self.hindsightRow(turnKey).rejectionReason, "wrong_class")
        # A repeated capture of the rejected turn must not fall through to an
        # automatic doctrine write.
        duplicate = gateway.rememberCompletedTurn(_turn(userText=_DOCTRINE_RULE))
        self.assertEqual(duplicate["status"], "duplicate")
        self.assertEqual(self.hindsight.retained, [])
        self.assertEqual(self.hindsightRow(turnKey).status, "owner_rejected")

        forgotten = gateway.forgetMemory(turnId="turn-1", agentPeer="codex")

        self.assertEqual(forgotten["status"], "deletion_recorded")
        self.assertEqual(forgotten["hindsight"]["status"], "not_applicable")
        self.assertEqual(self.hindsight.deleted, [])
        self.assertIsNone(journal.get(turnKey))
        final = self.store.get(turnKey)
        assert final is not None
        self.assertEqual(final.deletionState, "deleted")
        self.assertEqual(self.hindsightRow(turnKey).status, "owner_rejected")

    def test_doctrine_results_and_receipt_store_bytes_are_content_free(self) -> None:
        marker = "zeta-ledger-marker"
        gateway = self.gateway()
        approvedKey = self.queue(
            gateway, turnId="turn-1", userText=f"Always keep the {marker} notes local."
        )
        rejectedKey = self.queue(
            gateway, turnId="turn-2", userText=f"I prefer the {marker} layout."
        )
        outputs = [
            gateway.listDoctrineCandidates(),
            gateway.approveDoctrineCandidate(approvedKey),
            gateway.rejectDoctrineCandidate(rejectedKey, "not_durable"),
            gateway.approveDoctrineCandidate(approvedKey),
            gateway.listDoctrineCandidates(),
            [dataclasses.asdict(row) for row in self.store.listByStatus()],
        ]

        serialized = json.dumps(outputs, default=str)
        self.assertNotIn(marker, serialized)
        self.assertNotIn(marker.encode(), self.storePath.read_bytes())
        self.assertNotIn(b"notes local", self.storePath.read_bytes())
        # The approved sentence reaches Hindsight and nothing else does.
        self.assertEqual(
            [item["text"] for item in self.hindsight.retained],
            [f"Always keep the {marker} notes local."],
        )

    def test_approve_releases_the_claim_on_an_unexpected_exception(self) -> None:
        def interrupt() -> None:
            raise KeyboardInterrupt

        self.hindsight.beforeRetain = interrupt
        gateway = self.gateway()
        turnKey = self.queue(gateway, userText=_DOCTRINE_RULE)

        with self.assertRaises(KeyboardInterrupt):
            gateway.approveDoctrineCandidate(turnKey)

        claim = self.store.claimStage(turnKey, "mutate")
        self.assertIsNotNone(claim)
        # The attempt stays open, so the outcome is treated as uncertain
        # until reconciled, exactly like an interrupted automatic retain.
        pending = self.store.pendingMutation(turnKey)
        assert pending is not None
        self.assertEqual(pending.operation, "hindsight_retain")
        self.assertEqual(self.hindsightRow(turnKey).status, "intended")
        assert claim is not None
        self.store.releaseStage(turnKey, "mutate", claim)
        self.assertEqual(
            gateway.approveDoctrineCandidate(turnKey)["status"],
            "explicit_recovery_required",
        )

    def test_candidate_without_a_persisted_class_cannot_be_approved(self) -> None:
        journal = _Journal()
        gateway = self.gateway(journal)
        turnKey = turnKeyFor("codex", "turn-1")
        journal.append({**asdict(_turn(userText=_DOCTRINE_RULE)), "recordId": turnKey})
        self.store.reserve(turnKey, "a" * 64, agentPeer="codex")
        claim = self.store.claimStage(turnKey, "mutate")
        assert claim is not None
        self.store.setStatus(turnKey, "journaled", stage="mutate", claimToken=claim)
        self.store.setStatus(
            turnKey, "explicit_recovery_required", stage="mutate", claimToken=claim
        )
        self.store.recordBackend(
            turnKey,
            "hindsight",
            documentIdFor("codex", "turn-1"),
            "confirmation_required",
            bank="doctrine",
            stage="mutate",
            claimToken=claim,
        )
        self.store.releaseStage(turnKey, "mutate", claim)
        listed = gateway.listDoctrineCandidates()
        self.assertEqual(
            [(item["turnKey"], item["kind"]) for item in listed], [(turnKey, None)]
        )

        refused = gateway.approveDoctrineCandidate(turnKey)

        self.assertEqual(refused["status"], "policy_mismatch")
        self.assertUntouched(turnKey)

        rejected = gateway.rejectDoctrineCandidate(turnKey, "wrong_class")

        self.assertEqual(rejected["status"], "owner_rejected")
        self.assertEqual(self.hindsightRow(turnKey).status, "owner_rejected")
        # A label the store cannot advance is left alone (P6 section 6.1).
        receipt = self.store.get(turnKey)
        assert receipt is not None
        self.assertEqual(receipt.status, "explicit_recovery_required")

    def test_approve_keeps_a_recovery_label_the_store_cannot_advance(self) -> None:
        journal = _Journal()
        gateway = self.gateway(journal)
        turnKey = self.queue(gateway, userText=_DOCTRINE_RULE)
        claim = self.store.claimStage(turnKey, "mutate")
        assert claim is not None
        self.store.setStatus(
            turnKey, "explicit_recovery_required", stage="mutate", claimToken=claim
        )
        self.store.releaseStage(turnKey, "mutate", claim)

        result = gateway.approveDoctrineCandidate(turnKey)

        self.assertEqual(result["status"], "stored")
        self.assertEqual(self.hindsightRow(turnKey).status, "stored")
        self.assertIsNone(self.store.pendingMutation(turnKey))
        receipt = self.store.get(turnKey)
        assert receipt is not None
        self.assertEqual(receipt.status, "explicit_recovery_required")

    def test_turn_key_validation_and_unknown_or_busy_keys(self) -> None:
        gateway = self.gateway()
        for badKey in ("", "turn-1", "turn:" + "g" * 64, "turn:" + "a" * 63, None, 7):
            with self.subTest(turnKey=badKey):
                with self.assertRaises(ValueError):
                    gateway.approveDoctrineCandidate(badKey)  # type: ignore[arg-type]
                with self.assertRaises(ValueError):
                    gateway.rejectDoctrineCandidate(badKey, "other")  # type: ignore[arg-type]
        unknown = turnKeyFor("codex", "turn-unknown")
        self.assertEqual(
            gateway.approveDoctrineCandidate(unknown),
            {"turnKey": unknown, "status": "not_found"},
        )
        self.assertEqual(
            gateway.rejectDoctrineCandidate(unknown, "other"),
            {"turnKey": unknown, "status": "not_found"},
        )
        plainKey = str(gateway.rememberCompletedTurn(_turn(turnId="turn-9"))["turnKey"])
        self.assertEqual(
            gateway.approveDoctrineCandidate(plainKey),
            {"turnKey": plainKey, "status": "not_pending"},
        )
        self.assertEqual(
            gateway.rejectDoctrineCandidate(plainKey, "other"),
            {"turnKey": plainKey, "status": "not_pending"},
        )
        turnKey = self.queue(gateway, userText=_DOCTRINE_RULE)
        liveClaim = self.store.claimStage(turnKey, "mutate")
        assert liveClaim is not None
        try:
            self.assertEqual(
                gateway.approveDoctrineCandidate(turnKey),
                {"turnKey": turnKey, "status": "in_progress"},
            )
            self.assertEqual(
                gateway.rejectDoctrineCandidate(turnKey, "other"),
                {"turnKey": turnKey, "status": "in_progress"},
            )
        finally:
            self.store.releaseStage(turnKey, "mutate", liveClaim)
        self.assertEqual(self.hindsight.retained, [])
        self.assertEqual(self.hindsightRow(turnKey).status, "confirmation_required")


class _CliGateway:
    def __init__(self) -> None:
        self.remembered: list[object] = []

    def rememberCompletedTurn(self, turn: object) -> dict[str, str]:
        self.remembered.append(turn)
        return {
            "turnKey": turnKeyFor("codex", "turn-1"),
            "status": "stored_journal_only",
        }


class MemoryGatewayCliTests(unittest.TestCase):
    def test_remember_accepts_stdin_json_delegates_policy_and_does_not_echo_text(
        self,
    ) -> None:
        secretMarker = "PRIVATE-MESSAGE-MARKER"
        payload = {
            "turnId": "turn-1",
            "sessionId": "session-1",
            "project": "memoryOs",
            "agentPeer": "codex",
            "userText": secretMarker,
            "assistantText": "stored response",
            "completedAt": "2026-08-29T10:30:00+00:00",
        }
        gateway = _CliGateway()
        stdout = io.StringIO()
        stderr = io.StringIO()

        exitCode = gatewayCli.main(
            ["remember", "-"],
            gateway=gateway,
            stdin=io.StringIO(json.dumps(payload)),
            stdout=stdout,
            stderr=stderr,
        )

        self.assertEqual(exitCode, 0)
        self.assertEqual(gateway.remembered, [payload])
        self.assertEqual(
            json.loads(stdout.getvalue()),
            {"turnKey": turnKeyFor("codex", "turn-1"), "status": "stored_journal_only"},
        )
        self.assertNotIn(secretMarker, stdout.getvalue())
        self.assertNotIn(secretMarker, stderr.getvalue())

    def test_remember_accepts_json_file_without_printing_file_content(self) -> None:
        marker = "FILE-MESSAGE-MARKER"
        payload = {
            "turnId": "turn-1",
            "sessionId": "session-1",
            "project": "memoryOs",
            "agentPeer": "codex",
            "userText": marker,
            "assistantText": "response",
            "completedAt": "2026-08-29T10:30:00+00:00",
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "turn.json"
            path.write_text(json.dumps(payload))
            stdout = io.StringIO()
            stderr = io.StringIO()

            exitCode = gatewayCli.main(
                ["remember", str(path)],
                gateway=_CliGateway(),
                stdout=stdout,
                stderr=stderr,
            )

        self.assertEqual(exitCode, 0)
        self.assertNotIn(marker, stdout.getvalue())
        self.assertNotIn(marker, stderr.getvalue())


class _CliForgetGateway:
    def __init__(self) -> None:
        self.forgotten: list[dict[str, object]] = []

    def forgetMemory(
        self, *, turnId: str, agentPeer: str, bank: str | None = None
    ) -> dict[str, str]:
        self.forgotten.append({"turnId": turnId, "agentPeer": agentPeer, "bank": bank})
        return {
            "turnKey": turnKeyFor("codex", "turn-1"),
            "status": "deletion_recorded",
        }


class MemoryGatewayCliForgetTests(unittest.TestCase):
    def test_forget_carries_agent_peer_through_to_the_gateway(self) -> None:
        gateway = _CliForgetGateway()
        stdout = io.StringIO()
        stderr = io.StringIO()

        exitCode = gatewayCli.main(
            ["forget", "-"],
            gateway=gateway,
            stdin=io.StringIO(json.dumps({"turnId": "turn-1", "agentPeer": "codex"})),
            stdout=stdout,
            stderr=stderr,
        )

        self.assertEqual(exitCode, 0)
        self.assertEqual(
            gateway.forgotten,
            [{"turnId": "turn-1", "agentPeer": "codex", "bank": None}],
        )
        self.assertEqual(
            json.loads(stdout.getvalue()),
            {
                "turnKey": turnKeyFor("codex", "turn-1"),
                "status": "deletion_recorded",
            },
        )

    def test_forget_without_agent_peer_is_rejected_without_echoing_input(self) -> None:
        marker = "CLI-FORGET-PRIVATE-MARKER"
        gateway = _CliForgetGateway()
        stdout = io.StringIO()
        stderr = io.StringIO()

        exitCode = gatewayCli.main(
            ["forget", "-"],
            gateway=gateway,
            stdin=io.StringIO(json.dumps({"turnId": marker})),
            stdout=stdout,
            stderr=stderr,
        )

        self.assertEqual(exitCode, 1)
        self.assertEqual(gateway.forgotten, [])
        self.assertEqual(
            json.loads(stderr.getvalue()),
            {"status": "error", "error": "request_rejected"},
        )
        self.assertNotIn(marker, stdout.getvalue())
        self.assertNotIn(marker, stderr.getvalue())


class MemoryGatewayCliOperatorTests(unittest.TestCase):
    """D15 status and resolve subcommands over a real temporary store."""

    def _seedStuckHonchoTurn(self, root: Path) -> tuple[ReceiptStore, Path, str, str]:
        storePath = root / "receipts.sqlite3"
        store = ReceiptStore(storePath)
        turnKey = turnKeyFor("codex", "turn-1")
        store.reserve(turnKey, "a" * 64, agentPeer="codex")
        claim = store.claimStage(turnKey, "mutate")
        assert claim is not None
        store.setStatus(turnKey, "journaled", stage="mutate", claimToken=claim)
        store.setStatus(
            turnKey,
            "explicit_recovery_required",
            stage="mutate",
            claimToken=claim,
        )
        store.recordBackend(
            turnKey,
            "honcho",
            "honcho:" + "b" * 57,
            "attempted_unconfirmed",
            stage="mutate",
            claimToken=claim,
        )
        attemptId = store.beginMutation(
            turnKey, "honcho_add", stage="mutate", claimToken=claim
        )
        store.releaseStage(turnKey, "mutate", claim)
        return store, storePath, turnKey, attemptId

    def test_status_lists_receipts_content_free(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _store, storePath, turnKey, attemptId = self._seedStuckHonchoTurn(root)
            stdout = io.StringIO()
            stderr = io.StringIO()

            exitCode = gatewayCli.main(
                ["status", "--store", str(storePath)],
                stdout=stdout,
                stderr=stderr,
            )

            self.assertEqual(exitCode, 0)
            payload = json.loads(stdout.getvalue())
            self.assertEqual(payload["status"], "ok")
            self.assertEqual(payload["counts"], {"explicit_recovery_required": 1})
            self.assertEqual(len(payload["receipts"]), 1)
            row = payload["receipts"][0]
            self.assertEqual(row["turnKey"], turnKey)
            self.assertEqual(row["status"], "explicit_recovery_required")
            self.assertEqual(row["pendingOperation"], "honcho_add")
            self.assertEqual(row["pendingAttemptId"], attemptId)
            self.assertEqual(row["backends"][0]["status"], "attempted_unconfirmed")
            serialized = stdout.getvalue()
            self.assertNotIn("a" * 64, serialized)

            filtered = io.StringIO()
            exitCode = gatewayCli.main(
                [
                    "status",
                    "--store",
                    str(storePath),
                    "--state",
                    "deleted",
                ],
                stdout=filtered,
                stderr=stderr,
            )
            self.assertEqual(exitCode, 0)
            self.assertEqual(json.loads(filtered.getvalue())["receipts"], [])

            badState = io.StringIO()
            exitCode = gatewayCli.main(
                ["status", "--store", str(storePath), "--state", "novel"],
                stdout=io.StringIO(),
                stderr=badState,
            )
            self.assertEqual(exitCode, 1)
            self.assertEqual(
                json.loads(badState.getvalue()),
                {"status": "error", "error": "invalid_request"},
            )

    def _seedStuckHindsightRetain(self, root: Path) -> tuple[ReceiptStore, Path, str]:
        storePath = root / "receipts.sqlite3"
        store = ReceiptStore(storePath)
        turnKey = turnKeyFor("codex", "turn-hs")
        store.reserve(turnKey, "d" * 64, agentPeer="codex")
        claim = store.claimStage(turnKey, "mutate")
        assert claim is not None
        store.setStatus(turnKey, "journaled", stage="mutate", claimToken=claim)
        store.setStatus(
            turnKey,
            "explicit_recovery_required",
            stage="mutate",
            claimToken=claim,
        )
        store.recordBackend(
            turnKey,
            "hindsight",
            documentIdFor("codex", "turn-hs"),
            "upsert_unconfirmed",
            bank="experiences",
            stage="mutate",
            claimToken=claim,
        )
        store.beginMutation(
            turnKey, "hindsight_retain", stage="mutate", claimToken=claim
        )
        store.releaseStage(turnKey, "mutate", claim)
        return store, storePath, turnKey

    def _seedUnconfirmedHindsightDelete(
        self, root: Path, *, withMutationRow: bool = False
    ) -> tuple[ReceiptStore, Path, str]:
        storePath = root / "receipts.sqlite3"
        store = ReceiptStore(storePath)
        turnKey = turnKeyFor("codex", "turn-del")
        store.reserve(turnKey, "e" * 64, agentPeer="codex")
        claim = store.claimStage(turnKey, "mutate")
        assert claim is not None
        store.setStatus(turnKey, "journaled", stage="mutate", claimToken=claim)
        store.recordBackend(
            turnKey,
            "hindsight",
            documentIdFor("codex", "turn-del"),
            "stored",
            bank="experiences",
            stage="mutate",
            claimToken=claim,
        )
        store.recordBackend(
            turnKey,
            "hindsight",
            documentIdFor("codex", "turn-del"),
            "delete_unconfirmed",
            bank="experiences",
            stage="mutate",
            claimToken=claim,
        )
        store.markDeletion(
            turnKey, "deletion_pending", stage="mutate", claimToken=claim
        )
        if withMutationRow:
            store.beginMutation(
                turnKey, "journal_append", stage="mutate", claimToken=claim
            )
        store.releaseStage(turnKey, "mutate", claim)
        return store, storePath, turnKey

    def test_resolve_refuses_disabled_remote_presence_transitions(self) -> None:
        # No outbound Honcho or Hindsight write carries a persisted
        # vendor-verifiable correlation value, so operator presence and
        # absence assertions cannot be tied to the exact attempt; every
        # such transition is disabled until they can.
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            store, storePath, turnKey, _attemptId = self._seedStuckHonchoTurn(root)
            (root / "hs").mkdir(mode=0o700)
            hsStore, hsStorePath, hsTurnKey = self._seedStuckHindsightRetain(
                root / "hs"
            )
            cases = (
                (storePath, turnKey, "honcho", "stored", "honcho_turn_present"),
                (
                    storePath,
                    turnKey,
                    "honcho",
                    "unsupported_exactly",
                    "honcho_turn_absent",
                ),
                (
                    hsStorePath,
                    hsTurnKey,
                    "hindsight",
                    "stored",
                    "hindsight_document_present",
                ),
            )
            for path, key, backend, target, evidence in cases:
                stderr = io.StringIO()
                with self.subTest(backend=backend, target=target):
                    exitCode = gatewayCli.main(
                        [
                            "resolve",
                            key,
                            "--backend",
                            backend,
                            "--to",
                            target,
                            "--evidence",
                            evidence,
                            "--store",
                            str(path),
                        ],
                        stdout=io.StringIO(),
                        stderr=stderr,
                    )
                    self.assertEqual(exitCode, 1)
                    self.assertEqual(
                        json.loads(stderr.getvalue()),
                        {"status": "error", "error": "resolve_unsupported"},
                    )
            receipt = store.get(turnKey)
            assert receipt is not None
            self.assertEqual(receipt.backends[0].status, "attempted_unconfirmed")
            self.assertIsNotNone(store.pendingMutation(turnKey))
            hsReceipt = hsStore.get(hsTurnKey)
            assert hsReceipt is not None
            self.assertEqual(hsReceipt.backends[0].status, "upsert_unconfirmed")
            self.assertIsNotNone(hsStore.pendingMutation(hsTurnKey))

    def test_resolve_applies_verified_hindsight_delete_absence(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            store, storePath, turnKey = self._seedUnconfirmedHindsightDelete(root)
            stdout = io.StringIO()

            exitCode = gatewayCli.main(
                [
                    "resolve",
                    turnKey,
                    "--backend",
                    "hindsight",
                    "--to",
                    "deleted",
                    "--evidence",
                    "hindsight_document_absent",
                    "--store",
                    str(storePath),
                ],
                stdout=stdout,
                stderr=io.StringIO(),
            )

            self.assertEqual(exitCode, 0)
            payload = json.loads(stdout.getvalue())
            self.assertEqual(payload["status"], "resolved")
            self.assertEqual(payload["turnKey"], turnKey)
            self.assertEqual(payload["backend"], "hindsight")
            self.assertEqual(payload["from"], "delete_unconfirmed")
            self.assertEqual(payload["to"], "deleted")
            self.assertEqual(payload["mutation"], "none")
            receipt = store.get(turnKey)
            assert receipt is not None
            self.assertEqual(receipt.backends[0].status, "deleted")
            followUpClaim = store.claimStage(turnKey, "mutate")
            self.assertIsNotNone(followUpClaim)

    def test_resolve_delete_absence_refuses_a_pending_mutation_row(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            store, storePath, turnKey = self._seedUnconfirmedHindsightDelete(
                root, withMutationRow=True
            )
            stderr = io.StringIO()

            exitCode = gatewayCli.main(
                [
                    "resolve",
                    turnKey,
                    "--backend",
                    "hindsight",
                    "--to",
                    "deleted",
                    "--evidence",
                    "hindsight_document_absent",
                    "--store",
                    str(storePath),
                ],
                stdout=io.StringIO(),
                stderr=stderr,
            )

            self.assertEqual(exitCode, 1)
            self.assertEqual(
                json.loads(stderr.getvalue()),
                {"status": "error", "error": "conflict"},
            )
            receipt = store.get(turnKey)
            assert receipt is not None
            self.assertEqual(receipt.backends[0].status, "delete_unconfirmed")
            self.assertIsNotNone(store.pendingMutation(turnKey))

    def test_resolve_rejects_wrong_evidence_and_unsupported_transitions(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            store, storePath, turnKey = self._seedUnconfirmedHindsightDelete(root)

            wrongEvidence = io.StringIO()
            exitCode = gatewayCli.main(
                [
                    "resolve",
                    turnKey,
                    "--backend",
                    "hindsight",
                    "--to",
                    "deleted",
                    "--evidence",
                    "hindsight_document_present",
                    "--store",
                    str(storePath),
                ],
                stdout=io.StringIO(),
                stderr=wrongEvidence,
            )
            self.assertEqual(exitCode, 1)
            self.assertEqual(
                json.loads(wrongEvidence.getvalue()),
                {"status": "error", "error": "evidence_mismatch"},
            )
            receipt = store.get(turnKey)
            assert receipt is not None
            self.assertEqual(receipt.backends[0].status, "delete_unconfirmed")

            confirmationKey = turnKeyFor("codex", "turn-queued")
            store.reserve(confirmationKey, "c" * 64, agentPeer="codex")
            claim = store.claimStage(confirmationKey, "mutate")
            assert claim is not None
            store.recordBackend(
                confirmationKey,
                "hindsight",
                documentIdFor("codex", "turn-queued"),
                "confirmation_required",
                bank="doctrine",
                stage="mutate",
                claimToken=claim,
            )
            store.releaseStage(confirmationKey, "mutate", claim)
            unsupported = io.StringIO()
            exitCode = gatewayCli.main(
                [
                    "resolve",
                    confirmationKey,
                    "--backend",
                    "hindsight",
                    "--to",
                    "stored",
                    "--evidence",
                    "hindsight_document_present",
                    "--store",
                    str(storePath),
                ],
                stdout=io.StringIO(),
                stderr=unsupported,
            )
            self.assertEqual(exitCode, 1)
            self.assertEqual(
                json.loads(unsupported.getvalue()),
                {"status": "error", "error": "resolve_unsupported"},
            )
            queued = store.get(confirmationKey)
            assert queued is not None
            self.assertEqual(queued.backends[0].status, "confirmation_required")

    def test_resolve_reconcile_only_refuses_remote_operations(self) -> None:
        # Local process exit proves nothing about work a remote server has
        # already accepted; a remote mutation row survives the attestation.
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            store, storePath, turnKey, _attemptId = self._seedStuckHonchoTurn(root)
            (root / "hs").mkdir(mode=0o700)
            hsStore, hsStorePath, hsTurnKey = self._seedStuckHindsightRetain(
                root / "hs"
            )

            for path, key, keyStore in (
                (storePath, turnKey, store),
                (hsStorePath, hsTurnKey, hsStore),
            ):
                stderr = io.StringIO()
                with self.subTest(turnKey=key):
                    exitCode = gatewayCli.main(
                        [
                            "resolve",
                            key,
                            "--reconcile-only",
                            "--process-ended",
                            "--store",
                            str(path),
                        ],
                        stdout=io.StringIO(),
                        stderr=stderr,
                    )
                    self.assertEqual(exitCode, 1)
                    self.assertEqual(
                        json.loads(stderr.getvalue()),
                        {"status": "error", "error": "resolve_unsupported"},
                    )
                    self.assertIsNotNone(keyStore.pendingMutation(key))

    def test_resolve_reconcile_only_clears_a_journal_append_row(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            storePath = root / "receipts.sqlite3"
            store = ReceiptStore(storePath)
            turnKey = turnKeyFor("codex", "turn-journal")
            store.reserve(turnKey, "f" * 64, agentPeer="codex")
            claim = store.claimStage(turnKey, "mutate")
            assert claim is not None
            store.beginMutation(
                turnKey, "journal_append", stage="mutate", claimToken=claim
            )
            store.releaseStage(turnKey, "mutate", claim)

            stdout = io.StringIO()
            exitCode = gatewayCli.main(
                [
                    "resolve",
                    turnKey,
                    "--reconcile-only",
                    "--process-ended",
                    "--store",
                    str(storePath),
                ],
                stdout=stdout,
                stderr=io.StringIO(),
            )
            self.assertEqual(exitCode, 0)
            payload = json.loads(stdout.getvalue())
            self.assertEqual(payload["mutation"], "reconciled")
            self.assertEqual(payload["operation"], "journal_append")
            self.assertIsNone(store.pendingMutation(turnKey))

    def test_resolve_backend_mode_rejects_the_process_ended_flag(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            store, storePath, turnKey = self._seedUnconfirmedHindsightDelete(root)
            stderr = io.StringIO()

            exitCode = gatewayCli.main(
                [
                    "resolve",
                    turnKey,
                    "--backend",
                    "hindsight",
                    "--to",
                    "deleted",
                    "--evidence",
                    "hindsight_document_absent",
                    "--process-ended",
                    "--store",
                    str(storePath),
                ],
                stdout=io.StringIO(),
                stderr=stderr,
            )

            self.assertEqual(exitCode, 1)
            self.assertEqual(
                json.loads(stderr.getvalue()),
                {"status": "error", "error": "invalid_request"},
            )
            receipt = store.get(turnKey)
            assert receipt is not None
            self.assertEqual(receipt.backends[0].status, "delete_unconfirmed")

    def _acceptedRemoteWorkGateway(
        self, store: ReceiptStore, *, honchoFailures: int = 0, retainFailures: int = 0
    ) -> tuple[MemoryGateway, _Hindsight, _Honcho]:
        hindsight = _Hindsight()
        hindsight.retainFailures = retainFailures
        honcho = _Honcho()
        honcho.turnFailures = honchoFailures
        gateway = MemoryGateway(
            contentFilter=ContentFilter(),
            journal=_Journal(),
            receiptStore=store,
            hindsight=hindsight,
            honcho=honcho,
            honchoCaptureEnabled=True,
        )
        return gateway, hindsight, honcho

    def test_accepted_honcho_work_blocks_deletion_until_confirmed(self) -> None:
        # The Honcho server accepted the batch but the local call failed, so
        # the remote outcome is unknown. Local process exit must leave the
        # mutation row, forget must stay partial_failure, and only an
        # in-store confirmed result may release the row; after
        # deletion_recorded no released remote work can be recorded.
        with tempfile.TemporaryDirectory() as directory:
            store = ReceiptStore(Path(directory) / "receipts.sqlite3")
            gateway, _hindsight, _honcho = self._acceptedRemoteWorkGateway(
                store, honchoFailures=1
            )
            first = gateway.rememberCompletedTurn(_turn())
            self.assertEqual(first["status"], "explicit_recovery_required")
            turnKey = str(first["turnKey"])
            pending = store.pendingMutation(turnKey)
            assert pending is not None
            self.assertEqual(pending.operation, "honcho_add")

            # Local process exit: the operator attestation cannot clear the row.
            claim = store.claimStage(turnKey, "mutate")
            assert claim is not None
            with self.assertRaises(ReceiptConflictError):
                store.reconcileMutation(
                    turnKey,
                    pending.attemptId,
                    stage="mutate",
                    claimToken=claim,
                    evidence="owner_process_ended",
                )
            store.releaseStage(turnKey, "mutate", claim)
            self.assertIsNotNone(store.pendingMutation(turnKey))

            forgotten = gateway.forgetMemory(turnId="turn-1", agentPeer="codex")
            self.assertEqual(forgotten["status"], "partial_failure")
            receipt = store.get(turnKey)
            assert receipt is not None
            self.assertNotEqual(receipt.deletionState, "deleted")

            # The remote work later commits; the in-store confirmed result is
            # what releases the mutation row.
            claim = store.claimStage(turnKey, "mutate")
            assert claim is not None
            store.recordBackend(
                turnKey,
                "honcho",
                f"batch:{turnKey}",
                "stored",
                stage="mutate",
                claimToken=claim,
            )
            store.reconcileMutation(
                turnKey, pending.attemptId, stage="mutate", claimToken=claim
            )
            store.releaseStage(turnKey, "mutate", claim)
            self.assertIsNone(store.pendingMutation(turnKey))

            completed = gateway.forgetMemory(turnId="turn-1", agentPeer="codex")
            self.assertEqual(completed["status"], "deletion_recorded")
            deleted = store.get(turnKey)
            assert deleted is not None
            self.assertEqual(deleted.deletionState, "deleted")

            # Released remote work cannot land after deletion_recorded.
            claim = store.claimStage(turnKey, "mutate")
            assert claim is not None
            with self.assertRaises(ReceiptConflictError):
                store.recordBackend(
                    turnKey,
                    "honcho",
                    f"batch:{turnKey}",
                    "stored",
                    stage="mutate",
                    claimToken=claim,
                )
            store.releaseStage(turnKey, "mutate", claim)

    def test_accepted_hindsight_work_blocks_deletion_until_confirmed(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            store = ReceiptStore(Path(directory) / "receipts.sqlite3")
            gateway, _hindsight, _honcho = self._acceptedRemoteWorkGateway(
                store, retainFailures=1
            )
            promoted = _turn(userText="Correction: the local service uses port 8888.")
            first = gateway.rememberCompletedTurn(promoted)
            self.assertEqual(first["status"], "explicit_recovery_required")
            turnKey = str(first["turnKey"])
            pending = store.pendingMutation(turnKey)
            assert pending is not None
            self.assertEqual(pending.operation, "hindsight_retain")

            claim = store.claimStage(turnKey, "mutate")
            assert claim is not None
            with self.assertRaises(ReceiptConflictError):
                store.reconcileMutation(
                    turnKey,
                    pending.attemptId,
                    stage="mutate",
                    claimToken=claim,
                    evidence="owner_process_ended",
                )
            store.releaseStage(turnKey, "mutate", claim)

            forgotten = gateway.forgetMemory(turnId="turn-1", agentPeer="codex")
            self.assertEqual(forgotten["status"], "partial_failure")

            claim = store.claimStage(turnKey, "mutate")
            assert claim is not None
            store.recordBackend(
                turnKey,
                "hindsight",
                documentIdFor("codex", "turn-1"),
                "stored",
                bank="experiences",
                stage="mutate",
                claimToken=claim,
            )
            store.reconcileMutation(
                turnKey, pending.attemptId, stage="mutate", claimToken=claim
            )
            store.releaseStage(turnKey, "mutate", claim)
            self.assertIsNone(store.pendingMutation(turnKey))

            completed = gateway.forgetMemory(turnId="turn-1", agentPeer="codex")
            self.assertEqual(completed["status"], "deletion_recorded")
            deleted = store.get(turnKey)
            assert deleted is not None
            self.assertEqual(deleted.deletionState, "deleted")

    def test_resolve_reconcile_only_requires_process_ended_attestation(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _store, storePath, turnKey, _attemptId = self._seedStuckHonchoTurn(root)
            stderr = io.StringIO()

            exitCode = gatewayCli.main(
                [
                    "resolve",
                    turnKey,
                    "--reconcile-only",
                    "--store",
                    str(storePath),
                ],
                stdout=io.StringIO(),
                stderr=stderr,
            )

            self.assertEqual(exitCode, 1)
            self.assertEqual(
                json.loads(stderr.getvalue()),
                {"status": "error", "error": "invalid_request"},
            )

    def test_resolve_waits_behind_a_live_gateway_claim(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            store, storePath, turnKey, _attemptId = self._seedStuckHonchoTurn(root)
            liveClaim = store.claimStage(turnKey, "mutate")
            assert liveClaim is not None
            stderr = io.StringIO()

            exitCode = gatewayCli.main(
                [
                    "resolve",
                    turnKey,
                    "--backend",
                    "honcho",
                    "--to",
                    "stored",
                    "--evidence",
                    "honcho_turn_present",
                    "--store",
                    str(storePath),
                ],
                stdout=io.StringIO(),
                stderr=stderr,
            )

            self.assertEqual(exitCode, 1)
            self.assertEqual(
                json.loads(stderr.getvalue()),
                {"status": "error", "error": "in_progress"},
            )
            receipt = store.get(turnKey)
            assert receipt is not None
            self.assertEqual(receipt.backends[0].status, "attempted_unconfirmed")


class _CliDoctrineGateway:
    def __init__(self) -> None:
        self.approved: list[str] = []
        self.rejected: list[tuple[str, str]] = []
        self.listed: list[int] = []
        self.approveStatus = "stored"

    def listDoctrineCandidates(self, limit: int = 100) -> list[dict[str, object]]:
        self.listed.append(limit)
        return [
            {
                "turnKey": turnKeyFor("codex", "turn-1"),
                "documentId": documentIdFor("codex", "turn-1"),
                "bank": "doctrine",
                "kind": "rule",
                "recordedAt": "2026-08-31T00:00:00+00:00",
            }
        ]

    def approveDoctrineCandidate(self, turnKey: str) -> dict[str, object]:
        self.approved.append(turnKey)
        return {
            "turnKey": turnKey,
            "status": self.approveStatus,
            "documentId": documentIdFor("codex", "turn-1"),
            "bank": "doctrine",
            "kind": "rule",
        }

    def rejectDoctrineCandidate(
        self, turnKey: str, reasonCode: str
    ) -> dict[str, object]:
        self.rejected.append((turnKey, reasonCode))
        return {
            "turnKey": turnKey,
            "status": "owner_rejected",
            "documentId": documentIdFor("codex", "turn-1"),
            "bank": "doctrine",
            "kind": "rule",
            "reason": reasonCode,
        }


class MemoryGatewayCliDoctrineTests(unittest.TestCase):
    """Owner commands: pending-doctrine, approve, reject (token-gated)."""

    def _seedQueue(self, root: Path) -> tuple[ReceiptStore, Path, str, str]:
        storePath = root / "receipts.sqlite3"
        store = ReceiptStore(storePath)
        queuedKey = turnKeyFor("codex", "turn-queued")
        rejectedKey = turnKeyFor("codex", "turn-rejected")
        for turnKey, turnId in (
            (queuedKey, "turn-queued"),
            (rejectedKey, "turn-rejected"),
        ):
            store.reserve(turnKey, "c" * 64, agentPeer="codex")
            claim = store.claimStage(turnKey, "mutate")
            assert claim is not None
            store.setStatus(turnKey, "journaled", stage="mutate", claimToken=claim)
            store.setStatus(
                turnKey, "stored_journal_only", stage="mutate", claimToken=claim
            )
            store.recordBackend(
                turnKey,
                "hindsight",
                documentIdFor("codex", turnId),
                "confirmation_required",
                bank="doctrine",
                kind="rule",
                stage="mutate",
                claimToken=claim,
            )
            if turnKey == rejectedKey:
                store.recordBackend(
                    turnKey,
                    "hindsight",
                    documentIdFor("codex", turnId),
                    "owner_rejected",
                    bank="doctrine",
                    rejectionReason="duplicate",
                    stage="mutate",
                    claimToken=claim,
                )
            store.releaseStage(turnKey, "mutate", claim)
        return store, storePath, queuedKey, rejectedKey

    def _run(self, argv: list[str], gateway: object = None) -> tuple[int, str, str]:
        stdout = io.StringIO()
        stderr = io.StringIO()
        exitCode = gatewayCli.main(argv, gateway=gateway, stdout=stdout, stderr=stderr)
        return exitCode, stdout.getvalue(), stderr.getvalue()

    def test_pending_doctrine_lists_the_queue_content_free(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _store, storePath, queuedKey, rejectedKey = self._seedQueue(root)

            exitCode, stdout, stderr = self._run(
                ["pending-doctrine", "--store", str(storePath)]
            )

            self.assertEqual(exitCode, 0)
            payload = json.loads(stdout)
            self.assertEqual(payload["status"], "ok")
            self.assertEqual(
                payload["counts"], {"confirmation_required": 1, "owner_rejected": 1}
            )
            self.assertEqual(len(payload["candidates"]), 1)
            candidate = payload["candidates"][0]
            self.assertEqual(candidate["turnKey"], queuedKey)
            self.assertEqual(
                candidate["documentId"], documentIdFor("codex", "turn-queued")
            )
            self.assertEqual(candidate["bank"], "doctrine")
            self.assertEqual(candidate["kind"], "rule")
            self.assertIn("recordedAt", candidate)
            self.assertNotIn(rejectedKey, stdout)
            self.assertNotIn("c" * 64, stdout)
            self.assertEqual(stderr, "")

            for badLimit in ("0", "-5", "1001"):
                with self.subTest(limit=badLimit):
                    exitCode, stdout, stderr = self._run(
                        [
                            "pending-doctrine",
                            "--store",
                            str(storePath),
                            "--limit",
                            badLimit,
                        ]
                    )
                    self.assertEqual(exitCode, 1)
                    self.assertEqual(
                        json.loads(stderr),
                        {"status": "error", "error": "invalid_request"},
                    )

            exitCode, stdout, stderr = self._run(
                [
                    "status",
                    "--store",
                    str(storePath),
                    "--backend-state",
                    "owner_rejected",
                ]
            )
            self.assertEqual(exitCode, 0)
            rows = json.loads(stdout)["receipts"]
            self.assertEqual([row["turnKey"] for row in rows], [rejectedKey])
            self.assertEqual(rows[0]["backends"][0]["status"], "owner_rejected")
            self.assertEqual(rows[0]["backends"][0]["rejectionReason"], "duplicate")

    def test_resolve_keeps_refusing_queue_and_rejected_rows(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            store, storePath, queuedKey, rejectedKey = self._seedQueue(root)
            for turnKey, target in (
                (queuedKey, "stored"),
                (rejectedKey, "stored"),
                (rejectedKey, "deleted"),
            ):
                with self.subTest(turnKey=turnKey, target=target):
                    exitCode, _stdout, stderr = self._run(
                        [
                            "resolve",
                            turnKey,
                            "--backend",
                            "hindsight",
                            "--to",
                            target,
                            "--evidence",
                            "hindsight_document_absent",
                            "--store",
                            str(storePath),
                        ]
                    )
                    self.assertEqual(exitCode, 1)
                    self.assertEqual(
                        json.loads(stderr),
                        {"status": "error", "error": "resolve_unsupported"},
                    )
            queued = store.get(queuedKey)
            rejected = store.get(rejectedKey)
            assert queued is not None and rejected is not None
            self.assertEqual(queued.backends[0].status, "confirmation_required")
            self.assertEqual(rejected.backends[0].status, "owner_rejected")

    def test_approve_consumes_a_fresh_token_only_after_validation(self) -> None:
        turnKey = turnKeyFor("codex", "turn-1")
        with tempfile.TemporaryDirectory() as directory:
            tokenPath = Path(directory) / "destructiveConfirmation.json"
            gateway = _CliDoctrineGateway()

            exitCode, stdout, stderr = self._run(["approve", turnKey], gateway)
            self.assertEqual(exitCode, 1)
            self.assertEqual(
                json.loads(stderr),
                {"status": "error", "error": "confirmation_required"},
            )

            token, _expiresAt = issueConfirmationToken(path=tokenPath, ttlSeconds=60)
            exitCode, stdout, stderr = self._run(
                [
                    "approve",
                    turnKey,
                    "--confirmation-token",
                    "0" * 64,
                    "--token-path",
                    str(tokenPath),
                ],
                gateway,
            )
            self.assertEqual(exitCode, 1)
            self.assertEqual(
                json.loads(stderr),
                {"status": "error", "error": "confirmation_rejected"},
            )
            self.assertTrue(tokenPath.exists())

            for badKey in ("turn-1", "turn:" + "g" * 64, "correction:" + "a" * 64):
                with self.subTest(turnKey=badKey):
                    exitCode, stdout, stderr = self._run(
                        [
                            "approve",
                            badKey,
                            "--confirmation-token",
                            token,
                            "--token-path",
                            str(tokenPath),
                        ],
                        gateway,
                    )
                    self.assertEqual(exitCode, 1)
                    self.assertEqual(
                        json.loads(stderr),
                        {"status": "error", "error": "invalid_request"},
                    )
                    self.assertTrue(tokenPath.exists())
            self.assertEqual(gateway.approved, [])

            exitCode, stdout, stderr = self._run(
                [
                    "approve",
                    turnKey,
                    "--confirmation-token",
                    token,
                    "--token-path",
                    str(tokenPath),
                ],
                gateway,
            )
            self.assertEqual(exitCode, 0)
            self.assertEqual(json.loads(stdout)["status"], "stored")
            self.assertEqual(json.loads(stdout)["turnKey"], turnKey)
            self.assertEqual(gateway.approved, [turnKey])
            self.assertFalse(tokenPath.exists())

            exitCode, stdout, stderr = self._run(
                [
                    "approve",
                    turnKey,
                    "--confirmation-token",
                    token,
                    "--token-path",
                    str(tokenPath),
                ],
                gateway,
            )
            self.assertEqual(exitCode, 1)
            self.assertEqual(
                json.loads(stderr),
                {"status": "error", "error": "confirmation_rejected"},
            )
            self.assertEqual(gateway.approved, [turnKey])

    def test_reject_validates_the_reason_before_consuming_the_token(self) -> None:
        turnKey = turnKeyFor("codex", "turn-1")
        with tempfile.TemporaryDirectory() as directory:
            tokenPath = Path(directory) / "destructiveConfirmation.json"
            token, _expiresAt = issueConfirmationToken(path=tokenPath, ttlSeconds=60)
            gateway = _CliDoctrineGateway()

            for badReason in ("because", "WRONG_CLASS", ""):
                with self.subTest(reason=badReason):
                    exitCode, _stdout, stderr = self._run(
                        [
                            "reject",
                            turnKey,
                            "--reason",
                            badReason,
                            "--confirmation-token",
                            token,
                            "--token-path",
                            str(tokenPath),
                        ],
                        gateway,
                    )
                    self.assertEqual(exitCode, 1)
                    self.assertEqual(
                        json.loads(stderr),
                        {"status": "error", "error": "invalid_request"},
                    )
                    self.assertTrue(tokenPath.exists())
            exitCode, _stdout, stderr = self._run(
                [
                    "reject",
                    turnKey,
                    "--confirmation-token",
                    token,
                    "--token-path",
                    str(tokenPath),
                ],
                gateway,
            )
            self.assertEqual(exitCode, 1)
            self.assertEqual(
                json.loads(stderr), {"status": "error", "error": "invalid_request"}
            )
            self.assertTrue(tokenPath.exists())
            self.assertEqual(gateway.rejected, [])

            exitCode, stdout, _stderr = self._run(
                [
                    "reject",
                    turnKey,
                    "--reason",
                    "wrong_class",
                    "--confirmation-token",
                    token,
                    "--token-path",
                    str(tokenPath),
                ],
                gateway,
            )
            self.assertEqual(exitCode, 0)
            payload = json.loads(stdout)
            self.assertEqual(payload["status"], "owner_rejected")
            self.assertEqual(payload["reason"], "wrong_class")
            self.assertEqual(gateway.rejected, [(turnKey, "wrong_class")])
            self.assertFalse(tokenPath.exists())

    def test_expired_token_and_gateway_failures_stay_bounded(self) -> None:
        turnKey = turnKeyFor("codex", "turn-1")
        with tempfile.TemporaryDirectory() as directory:
            tokenPath = Path(directory) / "destructiveConfirmation.json"
            expired, _expiresAt = issueConfirmationToken(
                path=tokenPath, ttlSeconds=60, now=lambda: 1000.0
            )
            gateway = _CliDoctrineGateway()
            exitCode, _stdout, stderr = self._run(
                [
                    "approve",
                    turnKey,
                    "--confirmation-token",
                    expired,
                    "--token-path",
                    str(tokenPath),
                ],
                gateway,
            )
            self.assertEqual(exitCode, 1)
            self.assertEqual(
                json.loads(stderr),
                {"status": "error", "error": "confirmation_rejected"},
            )
            self.assertEqual(gateway.approved, [])
            self.assertFalse(tokenPath.exists())

            # The default gateway is built before the token is consumed, so
            # a construction failure keeps the owner's confirmation intact.
            token, _expiresAt = issueConfirmationToken(path=tokenPath, ttlSeconds=60)
            with mock.patch.object(
                gatewayCli, "buildDefaultGateway", side_effect=RuntimeError("no store")
            ):
                exitCode, _stdout, stderr = self._run(
                    [
                        "approve",
                        turnKey,
                        "--confirmation-token",
                        token,
                        "--token-path",
                        str(tokenPath),
                    ]
                )
            self.assertEqual(exitCode, 1)
            self.assertEqual(
                json.loads(stderr), {"status": "error", "error": "request_rejected"}
            )
            self.assertTrue(tokenPath.exists())

            # A gateway refusal after consumption is reported as its bounded
            # status; the token is spent exactly as it is for MCP forget.
            gateway.approveStatus = "not_pending"
            exitCode, stdout, _stderr = self._run(
                [
                    "approve",
                    turnKey,
                    "--confirmation-token",
                    token,
                    "--token-path",
                    str(tokenPath),
                ],
                gateway,
            )
            self.assertEqual(exitCode, 0)
            self.assertEqual(json.loads(stdout)["status"], "not_pending")
            self.assertFalse(tokenPath.exists())

            # The environment override selects the token file when no path
            # is given, matching the MCP consumer.
            envToken, _expiresAt = issueConfirmationToken(path=tokenPath, ttlSeconds=60)
            with mock.patch.dict(
                os.environ, {"MEMORY_OS_MCP_CONFIRMATION_PATH": str(tokenPath)}
            ):
                exitCode, stdout, _stderr = self._run(
                    ["approve", turnKey, "--confirmation-token", envToken], gateway
                )
            self.assertEqual(exitCode, 0)
            self.assertFalse(tokenPath.exists())


class McpPendingDoctrineTests(unittest.TestCase):
    """Only a read-only queue listing is reachable over MCP."""

    def test_pending_doctrine_is_read_only_and_content_free(self) -> None:
        gateway = _CliDoctrineGateway()
        with mock.patch.object(gatewayMcp, "_gateway", gateway):
            listed = gatewayMcp.pendingDoctrine()
            limited = gatewayMcp.pendingDoctrine(limit=5)
            for badLimit in (0, -1, 1001, True, "5", 2.5):
                with self.subTest(limit=badLimit):
                    self.assertEqual(
                        gatewayMcp.pendingDoctrine(limit=badLimit),
                        {"status": "error", "error": "request_rejected"},
                    )

        self.assertEqual(listed["status"], "ok")
        self.assertEqual(
            listed["candidates"][0]["turnKey"], turnKeyFor("codex", "turn-1")
        )
        self.assertEqual(listed["candidates"][0]["kind"], "rule")
        self.assertEqual(limited["status"], "ok")
        self.assertEqual(gateway.listed, [100, 5])

        class FailingGateway:
            def listDoctrineCandidates(
                self, limit: int = 100
            ) -> list[dict[str, object]]:
                raise RuntimeError("store detail that must not leak")

        with mock.patch.object(gatewayMcp, "_gateway", FailingGateway()):
            failed = gatewayMcp.pendingDoctrine()
        self.assertEqual(failed, {"status": "error", "error": "request_rejected"})

    def test_mcp_exposes_no_approve_or_reject_verb(self) -> None:
        async def exchange() -> list[str]:
            clientSend, serverReceive = anyio.create_memory_object_stream(10)
            serverSend, clientReceive = anyio.create_memory_object_stream(10)
            options = gatewayMcp.mcp._mcp_server.create_initialization_options()
            async with anyio.create_task_group() as tasks:
                tasks.start_soon(
                    gatewayMcp.mcp._mcp_server.run,
                    serverReceive,
                    serverSend,
                    options,
                )
                async with ClientSession(clientReceive, clientSend) as session:
                    await session.initialize()
                    tools = await session.list_tools()
                tasks.cancel_scope.cancel()
            return [tool.name for tool in tools.tools]

        names = anyio.run(exchange)

        self.assertEqual(
            set(names),
            {
                "rememberCompletedTurn",
                "recall",
                "correctMemory",
                "forgetMemory",
                "pendingDoctrine",
            },
        )
        for forbidden in ("approve", "reject"):
            self.assertFalse(any(forbidden in name.lower() for name in names), names)


class _McpDestructiveGateway:
    def __init__(self) -> None:
        self.forgotten: list[dict[str, object]] = []
        self.corrected: list[dict[str, object]] = []
        self.remembered: list[object] = []

    def forgetMemory(
        self, *, turnId: str, agentPeer: str, bank: str | None = None
    ) -> dict[str, object]:
        self.forgotten.append({"turnId": turnId, "agentPeer": agentPeer, "bank": bank})
        return {"status": "deletion_recorded"}

    def correctMemory(self, **kwargs: object) -> dict[str, object]:
        self.corrected.append(dict(kwargs))
        return {"status": "stored"}

    def rememberCompletedTurn(self, turn: object) -> dict[str, object]:
        self.remembered.append(turn)
        return {"status": "stored_journal_only"}


class McpDestructiveConfirmationTests(unittest.TestCase):
    """Q7 token gate: destructive MCP verbs need a fresh owner confirmation."""

    def _tokenPath(self, directory: str) -> Path:
        return Path(directory) / "destructiveConfirmation.json"

    def test_forget_without_token_is_refused_before_the_gateway(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            gateway = _McpDestructiveGateway()
            with (
                mock.patch.dict(
                    os.environ,
                    {
                        "MEMORY_OS_MCP_CONFIRMATION_PATH": str(
                            self._tokenPath(directory)
                        )
                    },
                ),
                mock.patch.object(gatewayMcp, "_gateway", gateway),
            ):
                result = gatewayMcp.forgetMemory(turnId="turn-1", agentPeer="codex")

            self.assertEqual(
                result, {"status": "error", "error": "confirmation_required"}
            )
            self.assertEqual(gateway.forgotten, [])

    def test_forget_consumes_a_valid_token_and_rejects_replay(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            tokenPath = self._tokenPath(directory)
            token, _expiresAt = issueConfirmationToken(path=tokenPath, ttlSeconds=60)
            gateway = _McpDestructiveGateway()
            with (
                mock.patch.dict(
                    os.environ,
                    {"MEMORY_OS_MCP_CONFIRMATION_PATH": str(tokenPath)},
                ),
                mock.patch.object(gatewayMcp, "_gateway", gateway),
            ):
                wrong = gatewayMcp.forgetMemory(
                    turnId="turn-1",
                    agentPeer="codex",
                    confirmationToken="0" * 64,
                )
                self.assertEqual(
                    wrong, {"status": "error", "error": "confirmation_rejected"}
                )
                self.assertTrue(tokenPath.exists())

                accepted = gatewayMcp.forgetMemory(
                    turnId="turn-1",
                    agentPeer="codex",
                    confirmationToken=token,
                )
                self.assertEqual(accepted, {"status": "deletion_recorded"})
                self.assertFalse(tokenPath.exists())

                replayed = gatewayMcp.forgetMemory(
                    turnId="turn-1",
                    agentPeer="codex",
                    confirmationToken=token,
                )
                self.assertEqual(
                    replayed,
                    {"status": "error", "error": "confirmation_rejected"},
                )

            self.assertEqual(len(gateway.forgotten), 1)

    def test_correct_requires_token_and_remember_stays_direct(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            tokenPath = self._tokenPath(directory)
            gateway = _McpDestructiveGateway()
            with (
                mock.patch.dict(
                    os.environ,
                    {"MEMORY_OS_MCP_CONFIRMATION_PATH": str(tokenPath)},
                ),
                mock.patch.object(gatewayMcp, "_gateway", gateway),
            ):
                refused = gatewayMcp.correctMemory(
                    correctionId="correction-1",
                    bank="experiences",
                    memoryId="fact-7",
                    correctedText="I meant the active checkout.",
                )
                self.assertEqual(
                    refused,
                    {"status": "error", "error": "confirmation_required"},
                )
                self.assertEqual(gateway.corrected, [])

                confirmationTtl = 60
                token, _expiresAt = issueConfirmationToken(
                    path=tokenPath, ttlSeconds=confirmationTtl
                )
                corrected = gatewayMcp.correctMemory(
                    correctionId="correction-1",
                    bank="experiences",
                    memoryId="fact-7",
                    correctedText="I meant the active checkout.",
                    confirmationToken=token,
                )
                self.assertEqual(corrected, {"status": "stored"})
                self.assertEqual(len(gateway.corrected), 1)

                remembered = gatewayMcp.rememberCompletedTurn(
                    {
                        "turnId": "turn-1",
                        "sessionId": "session-1",
                        "project": "memoryOs",
                        "agentPeer": "codex",
                        "userText": "plain text",
                        "assistantText": "reply",
                        "completedAt": "2026-08-29T10:30:00+00:00",
                    }
                )
                self.assertEqual(remembered, {"status": "stored_journal_only"})

    def test_expired_token_is_rejected_before_the_gateway(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            tokenPath = self._tokenPath(directory)
            token, _expiresAt = issueConfirmationToken(
                path=tokenPath, ttlSeconds=60, now=lambda: 1000.0
            )
            gateway = _McpDestructiveGateway()
            with (
                mock.patch.dict(
                    os.environ,
                    {"MEMORY_OS_MCP_CONFIRMATION_PATH": str(tokenPath)},
                ),
                mock.patch.object(gatewayMcp, "_gateway", gateway),
            ):
                result = gatewayMcp.forgetMemory(
                    turnId="turn-1",
                    agentPeer="codex",
                    confirmationToken=token,
                )

            self.assertEqual(
                result, {"status": "error", "error": "confirmation_rejected"}
            )
            self.assertEqual(gateway.forgotten, [])
            self.assertFalse(tokenPath.exists())

    def test_invalid_arguments_refuse_before_consuming_the_token(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            tokenPath = self._tokenPath(directory)
            token, _expiresAt = issueConfirmationToken(path=tokenPath, ttlSeconds=60)
            gateway = _McpDestructiveGateway()
            with (
                mock.patch.dict(
                    os.environ,
                    {"MEMORY_OS_MCP_CONFIRMATION_PATH": str(tokenPath)},
                ),
                mock.patch.object(gatewayMcp, "_gateway", gateway),
            ):
                result = gatewayMcp.forgetMemory(
                    turnId=None, agentPeer="codex", confirmationToken=token
                )

            self.assertEqual(result, {"status": "error", "error": "request_rejected"})
            self.assertTrue(tokenPath.exists())
            self.assertEqual(gateway.forgotten, [])

    def test_strict_invalid_forget_strings_never_consume_the_token(self) -> None:
        # The gateway applies strict identifier and peer validation after the
        # MCP type checks; every string class it would reject must fail here
        # before the token is consumed and before any gateway call.
        invalidRequests = {
            "empty_turn_id": {"turnId": "", "agentPeer": "codex"},
            "whitespace_turn_id": {"turnId": "turn one", "agentPeer": "codex"},
            "secret_like_turn_id": {
                "turnId": "password-rotation-1",
                "agentPeer": "codex",
            },
            "oversize_turn_id": {"turnId": "t" * 200, "agentPeer": "codex"},
            "unsupported_peer": {"turnId": "turn-1", "agentPeer": "intruder"},
            "empty_peer": {"turnId": "turn-1", "agentPeer": ""},
            "unsupported_bank": {
                "turnId": "turn-1",
                "agentPeer": "codex",
                "bank": "unsupported-bank",
            },
        }
        with tempfile.TemporaryDirectory() as directory:
            tokenPath = self._tokenPath(directory)
            token, _expiresAt = issueConfirmationToken(path=tokenPath, ttlSeconds=60)
            gateway = _McpDestructiveGateway()
            with (
                mock.patch.dict(
                    os.environ,
                    {"MEMORY_OS_MCP_CONFIRMATION_PATH": str(tokenPath)},
                ),
                mock.patch.object(gatewayMcp, "_gateway", gateway),
            ):
                for label, request in invalidRequests.items():
                    with self.subTest(request=label):
                        result = gatewayMcp.forgetMemory(
                            **request, confirmationToken=token
                        )
                        self.assertEqual(
                            result,
                            {"status": "error", "error": "request_rejected"},
                        )
                        self.assertTrue(tokenPath.exists())
                        self.assertEqual(gateway.forgotten, [])

                accepted = gatewayMcp.forgetMemory(
                    turnId="turn-1", agentPeer="codex", confirmationToken=token
                )
                self.assertEqual(accepted, {"status": "deletion_recorded"})
                self.assertFalse(tokenPath.exists())

    def test_strict_invalid_correction_strings_never_consume_the_token(self) -> None:
        validRequest = {
            "correctionId": "correction-1",
            "bank": "experiences",
            "memoryId": "fact-7",
            "correctedText": "I meant the active checkout.",
            "sessionId": "session-1",
            "completedAt": "2026-08-29T10:30:00+00:00",
        }
        invalidRequests = {
            "unsupported_bank": {**validRequest, "bank": "novel-bank"},
            "whitespace_correction_id": {
                **validRequest,
                "correctionId": "correction one",
            },
            "secret_like_correction_id": {
                **validRequest,
                "correctionId": "api-key-rotation",
            },
            "whitespace_only_text": {**validRequest, "correctedText": "   "},
            "whitespace_session_id": {**validRequest, "sessionId": "session one"},
            "naive_completed_at": {
                **validRequest,
                "completedAt": "2026-08-29T10:30:00",
            },
            "malformed_completed_at": {**validRequest, "completedAt": "yesterday"},
        }
        with tempfile.TemporaryDirectory() as directory:
            tokenPath = self._tokenPath(directory)
            token, _expiresAt = issueConfirmationToken(path=tokenPath, ttlSeconds=60)
            gateway = _McpDestructiveGateway()
            with (
                mock.patch.dict(
                    os.environ,
                    {"MEMORY_OS_MCP_CONFIRMATION_PATH": str(tokenPath)},
                ),
                mock.patch.object(gatewayMcp, "_gateway", gateway),
            ):
                for label, request in invalidRequests.items():
                    with self.subTest(request=label):
                        result = gatewayMcp.correctMemory(
                            **request, confirmationToken=token
                        )
                        self.assertEqual(
                            result,
                            {"status": "error", "error": "request_rejected"},
                        )
                        self.assertTrue(tokenPath.exists())
                        self.assertEqual(gateway.corrected, [])

                accepted = gatewayMcp.correctMemory(
                    **validRequest, confirmationToken=token
                )
                self.assertEqual(accepted, {"status": "stored"})
                self.assertFalse(tokenPath.exists())


class MemoryGatewayCliIssueConfirmationTests(unittest.TestCase):
    def test_issue_confirmation_writes_owner_only_digest_file(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            tokenPath = Path(directory) / "state" / "destructiveConfirmation.json"
            stdout = io.StringIO()
            stderr = io.StringIO()

            exitCode = gatewayCli.main(
                [
                    "issue-confirmation",
                    "--token-path",
                    str(tokenPath),
                    "--ttl-seconds",
                    "60",
                ],
                stdout=stdout,
                stderr=stderr,
            )

            self.assertEqual(exitCode, 0)
            payload = json.loads(stdout.getvalue())
            self.assertEqual(payload["status"], "issued")
            token = payload["confirmationToken"]
            self.assertEqual(len(token), 64)
            self.assertIn("expiresAt", payload)
            self.assertTrue(tokenPath.exists())
            self.assertNotIn(token, tokenPath.read_text())

            badTtl = io.StringIO()
            exitCode = gatewayCli.main(
                [
                    "issue-confirmation",
                    "--token-path",
                    str(tokenPath),
                    "--ttl-seconds",
                    "0",
                ],
                stdout=io.StringIO(),
                stderr=badTtl,
            )
            self.assertEqual(exitCode, 1)
            self.assertEqual(
                json.loads(badTtl.getvalue()),
                {"status": "error", "error": "invalid_request"},
            )


class MemoryGatewayMcpTests(unittest.TestCase):
    def test_singleton_initialization_is_thread_safe(self) -> None:
        sentinel = object()
        calls = 0
        callsLock = threading.Lock()

        def build() -> object:
            nonlocal calls
            with callsLock:
                calls += 1
            return sentinel

        with (
            mock.patch.object(gatewayMcp, "_gateway", None),
            mock.patch.object(gatewayMcp, "buildDefaultGateway", side_effect=build),
            ThreadPoolExecutor(max_workers=8) as executor,
        ):
            results = list(executor.map(lambda _: gatewayMcp._coordinator(), range(16)))

        self.assertEqual(calls, 1)
        self.assertTrue(all(result is sentinel for result in results))

    def test_malformed_input_raises_without_echoing_content(self) -> None:
        marker = "MCP-PRIVATE-MARKER"

        class RejectingGateway:
            def rememberCompletedTurn(self, turn: object) -> dict[str, object]:
                assert isinstance(turn, dict)
                CompletedTurn.fromMapping(turn)
                return {}

        stdout = io.StringIO()
        stderr = io.StringIO()
        with (
            mock.patch.object(gatewayMcp, "_gateway", RejectingGateway()),
            mock.patch("sys.stdout", stdout),
            mock.patch("sys.stderr", stderr),
        ):
            result = gatewayMcp.rememberCompletedTurn(
                {"turnId": "turn-1", "toolOutput": marker}
            )

        self.assertEqual(result, {"status": "error", "error": "request_rejected"})
        self.assertNotIn(marker, stdout.getvalue())
        self.assertNotIn(marker, stderr.getvalue())

    def test_protocol_serializes_sanitized_malformed_input_response(self) -> None:
        marker = "MCP-PROTOCOL-PRIVATE-MARKER"

        class RejectingGateway:
            def rememberCompletedTurn(self, turn: object) -> dict[str, object]:
                assert isinstance(turn, dict)
                CompletedTurn.fromMapping(turn)
                return {}

        async def exchange() -> str:
            clientSend, serverReceive = anyio.create_memory_object_stream(10)
            serverSend, clientReceive = anyio.create_memory_object_stream(10)
            options = gatewayMcp.mcp._mcp_server.create_initialization_options()
            async with anyio.create_task_group() as tasks:
                tasks.start_soon(
                    gatewayMcp.mcp._mcp_server.run,
                    serverReceive,
                    serverSend,
                    options,
                )
                async with ClientSession(clientReceive, clientSend) as session:
                    await session.initialize()
                    result = await session.call_tool(
                        "rememberCompletedTurn",
                        {"turn": {"turnId": "turn-1", "toolOutput": marker}},
                    )
                tasks.cancel_scope.cancel()
            return result.model_dump_json()

        stderr = io.StringIO()
        with (
            mock.patch.object(gatewayMcp, "_gateway", RejectingGateway()),
            mock.patch("sys.stderr", stderr),
        ):
            serialized = anyio.run(exchange)

        self.assertIn("request_rejected", serialized)
        self.assertNotIn(marker, serialized)
        self.assertNotIn(marker, stderr.getvalue())

    def test_forget_requires_agent_peer_and_delegates_with_it(self) -> None:
        class ForgetGateway:
            def __init__(self) -> None:
                self.forgotten: list[dict[str, object]] = []

            def forgetMemory(self, **kwargs: object) -> dict[str, object]:
                self.forgotten.append(kwargs)
                return {"status": "deletion_recorded"}

        gatewayFake = ForgetGateway()
        with tempfile.TemporaryDirectory() as directory:
            tokenPath = Path(directory) / "destructiveConfirmation.json"
            token, _expiresAt = issueConfirmationToken(path=tokenPath, ttlSeconds=60)
            with (
                mock.patch.dict(
                    os.environ,
                    {"MEMORY_OS_MCP_CONFIRMATION_PATH": str(tokenPath)},
                ),
                mock.patch.object(gatewayMcp, "_gateway", gatewayFake),
            ):
                rejected = gatewayMcp.forgetMemory(
                    turnId="turn-1", confirmationToken=token
                )
                accepted = gatewayMcp.forgetMemory(
                    turnId="turn-1", agentPeer="codex", confirmationToken=token
                )

        self.assertEqual(rejected, {"status": "error", "error": "request_rejected"})
        self.assertEqual(accepted, {"status": "deletion_recorded"})
        self.assertEqual(
            gatewayFake.forgotten,
            [{"turnId": "turn-1", "agentPeer": "codex", "bank": None}],
        )

    def test_protocol_boundary_never_serializes_malformed_values(self) -> None:
        markers = {
            "top": "MCP-TOP-TYPE-PRIVATE",
            "scalar": "MCP-SCALAR-TYPE-PRIVATE",
            "missing": "MCP-MISSING-FIELD-PRIVATE",
            "extra": "MCP-EXTRA-FIELD-PRIVATE",
            "oversized": "MCP-OVERSIZED-PRIVATE",
        }

        class RejectingGateway:
            def rememberCompletedTurn(self, turn: object) -> dict[str, object]:
                assert isinstance(turn, dict)
                CompletedTurn.fromMapping(turn)
                return {}

            def recall(self, query: object) -> dict[str, object]:
                if not isinstance(query, str):
                    raise TypeError("query must be text")
                return {}

        valid = {
            "turnId": "turn-1",
            "sessionId": "session-1",
            "project": "memoryOs",
            "agentPeer": "codex",
            "userText": "safe",
            "assistantText": "safe",
            "completedAt": "2026-08-29T10:30:00+00:00",
        }
        calls = (
            ("rememberCompletedTurn", {"turn": [markers["top"]]}),
            ("recall", {"query": {"marker": markers["scalar"]}}),
            (
                "rememberCompletedTurn",
                {"turn": {"turnId": "turn-1", "userText": markers["missing"]}},
            ),
            (
                "rememberCompletedTurn",
                {"turn": {**valid, "toolOutput": markers["extra"]}},
            ),
            (
                "rememberCompletedTurn",
                {
                    "turn": {
                        **valid,
                        "userText": markers["oversized"] * 20_000,
                    }
                },
            ),
        )

        async def exchange() -> list[str]:
            clientSend, serverReceive = anyio.create_memory_object_stream(10)
            serverSend, clientReceive = anyio.create_memory_object_stream(10)
            options = gatewayMcp.mcp._mcp_server.create_initialization_options()
            serialized: list[str] = []
            async with anyio.create_task_group() as tasks:
                tasks.start_soon(
                    gatewayMcp.mcp._mcp_server.run,
                    serverReceive,
                    serverSend,
                    options,
                )
                async with ClientSession(clientReceive, clientSend) as session:
                    await session.initialize()
                    for toolName, arguments in calls:
                        result = await session.call_tool(toolName, arguments)
                        serialized.append(result.model_dump_json())
                tasks.cancel_scope.cancel()
            return serialized

        stderr = io.StringIO()
        with (
            mock.patch.object(gatewayMcp, "_gateway", RejectingGateway()),
            mock.patch("sys.stderr", stderr),
        ):
            responses = anyio.run(exchange)

        for response in responses:
            self.assertIn("request_rejected", response)
            for marker in markers.values():
                self.assertNotIn(marker, response)
        for marker in markers.values():
            self.assertNotIn(marker, stderr.getvalue())


class DefaultGatewayJournalLocationTests(unittest.TestCase):
    """buildDefaultGateway binds the journal to the selected location and
    refuses an unknown one (owner decision 2026-09-02)."""

    def _buildWithEnvironment(self, environment: dict[str, str]) -> mock.MagicMock:
        with (
            mock.patch.dict("os.environ", environment, clear=False),
            mock.patch("memoryOs.memoryGateway.HindsightClient"),
            mock.patch("memoryOs.memoryGateway.HonchoClient"),
            mock.patch("memoryOs.memoryGateway.EncryptedJournal") as journalFactory,
            mock.patch("memoryOs.memoryGateway.ReceiptStore"),
            mock.patch("memoryOs.memoryGateway.MemoryGateway"),
        ):
            from memoryOs.memoryGateway import buildDefaultGateway

            buildDefaultGateway()
        return journalFactory

    def test_default_gateway_uses_the_local_journal_when_nothing_is_selected(
        self,
    ) -> None:
        from memoryOs.encryptedJournal import (
            JOURNAL_LOCATION_VARIABLE,
            LOCAL_JOURNAL_HEAD_PATH,
            LOCAL_JOURNAL_PATH,
        )

        environment = dict(os.environ)
        environment.pop(JOURNAL_LOCATION_VARIABLE, None)
        with mock.patch.dict("os.environ", environment, clear=True):
            journalFactory = self._buildWithEnvironment({})

        self.assertEqual(
            journalFactory.call_args.kwargs,
            {
                "path": LOCAL_JOURNAL_PATH,
                "headStorePath": LOCAL_JOURNAL_HEAD_PATH,
                "storageMountPath": None,
            },
        )

    def test_default_gateway_can_select_the_external_journal(self) -> None:
        from memoryOs.encryptedJournal import (
            DEFAULT_JOURNAL_HEAD_PATH,
            DEFAULT_JOURNAL_PATH,
            DEFAULT_STORAGE_MOUNT,
            JOURNAL_LOCATION_VARIABLE,
        )

        journalFactory = self._buildWithEnvironment({JOURNAL_LOCATION_VARIABLE: "external"})

        self.assertEqual(
            journalFactory.call_args.kwargs,
            {
                "path": DEFAULT_JOURNAL_PATH,
                "headStorePath": DEFAULT_JOURNAL_HEAD_PATH,
                "storageMountPath": DEFAULT_STORAGE_MOUNT,
            },
        )

    def test_default_gateway_refuses_an_unknown_journal_location(self) -> None:
        from memoryOs.encryptedJournal import JOURNAL_LOCATION_VARIABLE

        with self.assertRaises(ValueError):
            self._buildWithEnvironment({JOURNAL_LOCATION_VARIABLE: "elsewhere"})


if __name__ == "__main__":
    unittest.main()
