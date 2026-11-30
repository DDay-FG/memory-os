from __future__ import annotations

import hashlib
import http.client
import io
import json
import sqlite3
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

import httpx

from memoryOs.adjudication import (
    CANDIDATES_JOURNAL_NAME,
    DECISIONS_JOURNAL_NAME,
    AdjudicationInputError,
    AdjudicationStorageError,
    AdjudicationStore,
    Candidate,
    LabelProposal,
    LocalModelProposer,
)
from memoryOs.encryptedJournal import (
    TRAINING_DATA_KEY_ID,
    EncryptedJournal,
    JournalAuthenticationError,
    KeyUnavailableError,
    StorageUnavailableError,
)
from memoryOs.trainingData import TrainingDataInputError, TrainingDataStorageError
from scripts import adjudicateTrainingCandidates as cli

CANARY = "CANARY-PLAINTEXT-7f3a"


class _StaticKeyProvider:
    def getKey(self) -> bytes:
        return b"c" * 32


def _sha256Bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _bodyForBucket(base: bytes, bucket: int) -> bytes:
    for suffix in range(10_000):
        candidate = base + f" [{suffix}]".encode()
        if int(_sha256Bytes(candidate), 16) % 100 == bucket:
            return candidate
    raise RuntimeError("test could not construct requested hash bucket")


def _createWarehouse(path: Path, texts: list[bytes]) -> None:
    database = sqlite3.connect(path)
    database.executescript(
        """
        CREATE TABLE source_files (
          id INTEGER PRIMARY KEY, harness TEXT NOT NULL, status TEXT NOT NULL
        );
        CREATE TABLE sessions (
          id INTEGER PRIMARY KEY, source_file_id INTEGER NOT NULL,
          started_at_utc TEXT, is_sidechain INTEGER NOT NULL, meta_json TEXT
        );
        CREATE TABLE turns (
          id INTEGER PRIMARY KEY, session_id INTEGER NOT NULL,
          source_file_id INTEGER NOT NULL, author_class TEXT NOT NULL,
          content_sha256 TEXT, ts_utc TEXT, meta_json TEXT
        );
        CREATE TABLE user_prompts (
          turn_id INTEGER PRIMARY KEY, text BLOB NOT NULL,
          byte_len INTEGER NOT NULL, has_image INTEGER NOT NULL
        );
        CREATE TABLE nonvoice (turn_id INTEGER PRIMARY KEY);
        CREATE VIEW v_golden_nonvoice AS SELECT turn_id FROM nonvoice;
        INSERT INTO source_files VALUES(1, 'codex', 'ingested');
        INSERT INTO sessions VALUES(1, 1, '2026-01-01T00:00:00+00:00', 0, '{}');
        """
    )
    for turnId, text in enumerate(texts, 1):
        database.execute(
            """
            INSERT INTO turns(
              id, session_id, source_file_id, author_class,
              content_sha256, ts_utc, meta_json
            ) VALUES(?, 1, 1, 'human', ?, '2026-01-01T00:00:00+00:00', '{}')
            """,
            (turnId, _sha256Bytes(text)),
        )
        database.execute(
            "INSERT INTO user_prompts(turn_id, text, byte_len, has_image)"
            " VALUES(?, ?, ?, 0)",
            (turnId, text, len(text)),
        )
    database.commit()
    database.close()


def _fixtureTexts() -> list[tuple[str, bytes]]:
    specs = [
        ("preference", f"I prefer compact answers. Keep {CANARY} in mind.".encode(), 1),
        ("rule", b"Never rewrite my commit messages.", 2),
        ("correction", b"Correction: use the local service.", 3),
        ("ignore", b"Can you inspect the configuration?", 50),
        ("preference", b"I prefer tabs over spaces.", 90),
        ("ignore", b"The deploy must finish before the demo.", 92),
        ("rule", b"Always run the tests first.", 95),
        ("ignore", b"What time is the demo?", 97),
    ]
    return [(label, _bodyForBucket(base, bucket)) for label, base, bucket in specs]


def _exportFixture(root: Path) -> tuple[Path, Path, list[tuple[str, bytes]]]:
    databasePath = root / "corpus.db"
    texts = _fixtureTexts()
    _createWarehouse(databasePath, [text for _, text in texts])
    destination = root / "adjudication"
    stdout = io.StringIO()
    stderr = io.StringIO()
    status = cli.main(
        ["export", str(databasePath), str(destination), "--no-model"],
        keyProvider=_StaticKeyProvider(),
        storageMountPath=root,
        mountValidator=lambda candidate: True,
        stdout=stdout,
        stderr=stderr,
    )
    assert status == 0, stderr.getvalue()
    return databasePath, destination, texts


def _openStore(root: Path, destination: Path) -> AdjudicationStore:
    store = AdjudicationStore(
        destination,
        _StaticKeyProvider(),
        storageMountPath=root,
        mountValidator=lambda candidate: True,
    )
    store.load()
    return store


def _scanForCanary(root: Path) -> list[str]:
    hits: list[str] = []
    for path in sorted(root.rglob("*")):
        if path.is_file() and CANARY.encode() in path.read_bytes():
            hits.append(str(path.relative_to(root)))
    return hits


def _fakeCandidate(
    ordinal: int,
    policyAction: str,
    policyClass: str | None,
    modelAction: str | None,
    modelClass: str | None,
) -> Candidate:
    policy = LabelProposal(
        policyAction,
        None
        if policyClass is None
        else ("experiences" if policyClass == "correction" else "doctrine"),
        policyClass,
        "sentence" if policyAction == "remember" else None,
    )
    model = None
    if modelAction is not None:
        model = LabelProposal(
            modelAction,
            None
            if modelClass is None
            else ("experiences" if modelClass == "correction" else "doctrine"),
            modelClass,
            "sentence" if modelAction == "remember" else None,
        )
    return Candidate(
        candidateId=f"{ordinal:064x}",
        ordinal=ordinal,
        text=f"candidate {ordinal} sentence.",
        sourceHarness="codex",
        tsUtc=None,
        byteLength=10,
        filterAction="accepted",
        policyProposal=policy,
        modelProposal=model,
    )


class _Client:
    def __init__(self, server: cli.AdjudicationServer) -> None:
        self.server = server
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
        host: str | None = None,
        extraHeaders: dict[str, str] | None = None,
    ) -> tuple[int, dict[str, str], object]:
        connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        headers: dict[str, str] = {}
        if token == "valid":
            headers["X-Adjudication-Token"] = self.token
        elif token is not None:
            headers["X-Adjudication-Token"] = token
        if method == "POST":
            if origin == "valid":
                headers["Origin"] = f"http://127.0.0.1:{self.port}"
            elif origin is not None:
                headers["Origin"] = origin
        if host is not None:
            headers["Host"] = host
        if extraHeaders:
            headers.update(extraHeaders)
        payload = None
        if body is not None:
            payload = json.dumps(body).encode("utf-8")
            headers["Content-Type"] = "application/json"
        connection.request(method, path, body=payload, headers=headers)
        response = connection.getresponse()
        raw = response.read()
        responseHeaders = {name.lower(): value for name, value in response.getheaders()}
        connection.close()
        contentType = responseHeaders.get("content-type", "")
        decoded: object = raw
        if contentType.startswith("application/json"):
            decoded = json.loads(raw.decode("utf-8"))
        elif contentType.startswith("text/"):
            decoded = raw.decode("utf-8")
        return response.status, responseHeaders, decoded


class QueueOrderTests(unittest.TestCase):
    def test_balanced_order_front_loads_disagreements_and_positives(self) -> None:
        candidates = [
            _fakeCandidate(0, "ignore", None, "ignore", None),
            _fakeCandidate(1, "remember", "rule", "remember", "rule"),
            _fakeCandidate(2, "ignore", None, "ignore", None),
            _fakeCandidate(3, "ignore", None, "remember", "preference"),
            _fakeCandidate(4, "remember", "preference", "ignore", None),
            _fakeCandidate(5, "ignore", None, "ignore", None),
            _fakeCandidate(6, "ignore", None, None, None),
            _fakeCandidate(7, "remember", "rule", "remember", "preference"),
            _fakeCandidate(8, "remember", "correction", None, None),
        ]
        ids = {candidate.candidateId: candidate.ordinal for candidate in candidates}
        balanced = [
            ids[item] for item in cli.buildQueue(candidates, "balanced", seed=7)
        ]
        self.assertEqual(sorted(balanced), list(range(9)))
        self.assertEqual(balanced[0::2][:5], [3, 4, 7, 1, 8])
        self.assertEqual(sorted(balanced[1::2][:4]), [0, 2, 5, 6])
        sameSeed = [
            ids[item] for item in cli.buildQueue(candidates, "balanced", seed=7)
        ]
        self.assertEqual(balanced, sameSeed)
        sequential = [
            ids[item] for item in cli.buildQueue(candidates, "sequential", seed=7)
        ]
        self.assertEqual(sequential, list(range(9)))
        disagreements = [
            ids[item] for item in cli.buildQueue(candidates, "disagreements", seed=7)
        ]
        self.assertEqual(disagreements[:3], [3, 4, 7])
        self.assertEqual(disagreements[3:], [0, 1, 2, 5, 6, 8])
        with self.assertRaises(ValueError):
            cli.buildQueue(candidates, "random", seed=7)


class ServerSecurityTests(unittest.TestCase):
    def test_server_binds_loopback_sets_no_store_and_gates_every_request(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            _, destination, texts = _exportFixture(root)
            store = _openStore(root, destination)
            server = cli.AdjudicationServer(
                store, port=0, order="balanced", buildSplits=lambda: None
            )
            server.start()
            try:
                self.assertEqual(server.server_address[0], "127.0.0.1")
                self.assertTrue(server.url.startswith("http://127.0.0.1:"))
                self.assertGreaterEqual(len(server.token), 32)
                client = _Client(server)

                status, headers, page = client.request("GET", "/", token=None)
                self.assertEqual(status, 200)
                assert isinstance(page, str)
                self.assertIn(server.token, page)
                self.assertIn("no-store", headers["cache-control"])
                self.assertIn("no-cache", headers["cache-control"])
                self.assertIn("default-src 'none'", headers["content-security-policy"])
                self.assertEqual(headers["x-content-type-options"], "nosniff")
                self.assertEqual(headers["referrer-policy"], "no-referrer")
                self.assertNotIn(CANARY, page)

                status, headers, script = client.request("GET", "/app.js", token=None)
                self.assertEqual(status, 200)
                self.assertIn("no-store", headers["cache-control"])
                self.assertNotIn(server.token, script)

                status, headers, payload = client.request(
                    "GET", "/api/state", token=None
                )
                self.assertEqual(status, 403)
                self.assertIn("no-store", headers["cache-control"])
                self.assertEqual(
                    payload, {"error": "token_required", "status": "error"}
                )
                status, _, payload = client.request("GET", "/api/state", token="x" * 43)
                self.assertEqual(status, 403)
                status, _, payload = client.request("GET", "/api/state")
                self.assertEqual(status, 200)
                assert isinstance(payload, dict)
                self.assertEqual(payload["counts"]["candidateCount"], 8)
                self.assertEqual(len(payload["queue"]), 8)
                self.assertNotIn(CANARY, json.dumps(payload))

                candidateId = _sha256Bytes(texts[3][1])
                decision = {
                    "candidateId": candidateId,
                    "action": "ignore",
                    "class": None,
                    "sentence": None,
                    "reviewerDecision": "approved",
                    "reasonCode": None,
                }
                status, _, payload = client.request(
                    "POST", "/api/decision", decision, token=None
                )
                self.assertEqual(status, 403)
                status, _, payload = client.request(
                    "POST", "/api/decision", decision, origin=None
                )
                self.assertEqual(status, 403)
                self.assertEqual(
                    payload, {"error": "origin_rejected", "status": "error"}
                )
                for origin in (
                    "http://evil.example",
                    "http://127.0.0.1:1",
                    f"https://127.0.0.1:{server.port}",
                    "null",
                ):
                    with self.subTest(origin=origin):
                        status, _, _ = client.request(
                            "POST", "/api/decision", decision, origin=origin
                        )
                        self.assertEqual(status, 403)
                status, _, payload = client.request(
                    "POST", "/api/decision", decision, host="evil.example"
                )
                self.assertEqual(status, 403)
                status, _, payload = client.request(
                    "POST",
                    "/api/decision",
                    decision,
                    extraHeaders={"Sec-Fetch-Site": "cross-site"},
                )
                self.assertEqual(status, 403)
                status, _, payload = client.request(
                    "GET", "/api/state", host=f"localhost:{server.port}"
                )
                self.assertEqual(status, 200)
                status, _, payload = client.request(
                    "POST",
                    "/api/decision",
                    decision,
                    origin=f"http://localhost:{server.port}",
                )
                self.assertEqual(status, 200)
                self.assertEqual(store.counts()["decidedCount"], 1)
                status, _, payload = client.request("GET", "/api/missing")
                self.assertEqual(status, 404)
                status, _, payload = client.request("POST", "/api/state", {})
                self.assertEqual(status, 405)
                connection = http.client.HTTPConnection(
                    "127.0.0.1", server.port, timeout=10
                )
                connection.request(
                    "POST",
                    "/api/decision",
                    body=b"{",
                    headers={
                        "X-Adjudication-Token": server.token,
                        "Origin": f"http://127.0.0.1:{server.port}",
                        "Content-Type": "application/json",
                    },
                )
                response = connection.getresponse()
                self.assertEqual(response.status, 400)
                response.read()
                connection.close()
            finally:
                server.stop()
                store.close()

    def test_decision_flow_undo_finish_and_no_text_in_logs_or_plain_files(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            _, destination, texts = _exportFixture(root)
            stdout = io.StringIO()
            stderr = io.StringIO()
            outputs: list[Path] = []

            def buildSplits():
                from memoryOs.adjudication import buildAdjudicatedSplits

                output = root / "splits"
                outputs.append(output)
                return buildAdjudicatedSplits(
                    destination,
                    _StaticKeyProvider(),
                    output,
                    storageMountPath=root,
                    mountValidator=lambda candidate: True,
                )

            with redirect_stdout(stdout), redirect_stderr(stderr):
                store = _openStore(root, destination)
                server = cli.AdjudicationServer(
                    store, port=0, order="sequential", buildSplits=buildSplits
                )
                server.start()
                try:
                    client = _Client(server)
                    preferenceId = _sha256Bytes(texts[0][1])
                    status, _, candidate = client.request(
                        "GET", f"/api/candidate?id={preferenceId}"
                    )
                    self.assertEqual(status, 200)
                    assert isinstance(candidate, dict)
                    self.assertIn(CANARY, candidate["text"])
                    self.assertEqual(
                        candidate["sentences"][0], "I prefer compact answers."
                    )
                    self.assertEqual(candidate["policyProposal"]["class"], "preference")
                    self.assertIsNone(candidate["modelProposal"])
                    self.assertIsNone(candidate["decision"])
                    status, _, payload = client.request(
                        "GET", "/api/candidate?id=" + "0" * 64
                    )
                    self.assertEqual(status, 404)
                    status, _, payload = client.request("GET", "/api/candidate?id=bad")
                    self.assertEqual(status, 400)

                    status, _, payload = client.request(
                        "POST",
                        "/api/decision",
                        {
                            "candidateId": preferenceId,
                            "action": "remember",
                            "class": "preference",
                            "sentence": "I prefer compact answers.",
                            "reviewerDecision": "approved",
                        },
                    )
                    self.assertEqual(status, 200)
                    assert isinstance(payload, dict)
                    self.assertEqual(payload["status"], "recorded")
                    self.assertEqual(payload["counts"]["decidedCount"], 1)
                    self.assertEqual(payload["decision"]["class"], "preference")
                    status, _, payload = client.request(
                        "POST",
                        "/api/decision",
                        {
                            "candidateId": preferenceId,
                            "action": "remember",
                            "class": "rule",
                            "sentence": "not in the text",
                            "reviewerDecision": "approved",
                        },
                    )
                    self.assertEqual(status, 400)
                    self.assertEqual(
                        payload, {"error": "invalid_decision", "status": "error"}
                    )
                    status, _, payload = client.request(
                        "POST", "/api/undo", {"candidateId": preferenceId}
                    )
                    self.assertEqual(status, 200)
                    self.assertEqual(payload["counts"]["decidedCount"], 0)
                    status, _, payload = client.request(
                        "POST", "/api/undo", {"candidateId": preferenceId}
                    )
                    self.assertEqual(status, 409)

                    for label, raw in texts:
                        candidateId = _sha256Bytes(raw)
                        status, _, detail = client.request(
                            "GET", f"/api/candidate?id={candidateId}"
                        )
                        assert isinstance(detail, dict)
                        if label == "ignore":
                            body = {
                                "candidateId": candidateId,
                                "action": "ignore",
                                "class": None,
                                "sentence": None,
                                "reviewerDecision": "approved",
                                "reasonCode": "not_durable",
                            }
                        else:
                            body = {
                                "candidateId": candidateId,
                                "action": "remember",
                                "class": label,
                                "sentence": detail["sentences"][0],
                                "reviewerDecision": "approved",
                            }
                        status, _, payload = client.request(
                            "POST", "/api/decision", body
                        )
                        self.assertEqual(status, 200, payload)
                    status, _, state = client.request("GET", "/api/state")
                    self.assertEqual(state["counts"]["decidedCount"], 8)
                    self.assertEqual(len(state["decidedIds"]), 8)

                    status, _, payload = client.request("POST", "/api/finish", {})
                    self.assertEqual(status, 200, payload)
                    self.assertEqual(payload["status"], "built")
                    self.assertEqual(
                        payload["receipt"]["splitCounts"],
                        {"train": 4, "valid": 2, "test": 2},
                    )
                    status, _, payload = client.request("POST", "/api/finish", {})
                    self.assertEqual(status, 409)
                    self.assertEqual(payload["error"], "input_error")
                finally:
                    server.stop()
                    store.close()

            self.assertEqual(stdout.getvalue(), "")
            self.assertEqual(stderr.getvalue(), "")
            self.assertEqual(_scanForCanary(destination), [])
            self.assertEqual(_scanForCanary(outputs[0]), [])
            journal = EncryptedJournal(
                path=destination / DECISIONS_JOURNAL_NAME,
                keyProvider=_StaticKeyProvider(),
                primaryKeyId=TRAINING_DATA_KEY_ID,
            )
            events = [record["event"] for record in journal.readAll()]
            self.assertEqual(events.count("withdrawn"), 1)
            self.assertEqual(events.count("decided"), 9)

    def test_server_refuses_a_non_loopback_bind(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            _, destination, _ = _exportFixture(root)
            store = _openStore(root, destination)
            try:
                with (
                    mock.patch.object(cli, "BIND_HOST", "0.0.0.0"),
                    self.assertRaises(AdjudicationStorageError),
                ):
                    cli.AdjudicationServer(
                        store, port=0, order="balanced", buildSplits=lambda: None
                    )
            finally:
                store.close()


class CliTests(unittest.TestCase):
    def test_export_status_build_round_trip_prints_only_content_free_json(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            databasePath = root / "corpus.db"
            texts = _fixtureTexts()
            _createWarehouse(databasePath, [text for _, text in texts])
            destination = root / "adjudication"
            calls: list[str] = []

            def handler(request: httpx.Request) -> httpx.Response:
                calls.append(str(request.url))
                return httpx.Response(
                    200,
                    json={
                        "message": {
                            "role": "assistant",
                            "content": '{"action":"ignore","bank":null,"class":null,"sentence":null}',
                        }
                    },
                )

            proposer = LocalModelProposer(
                model="fake:1b", transport=httpx.MockTransport(handler)
            )
            stdout = io.StringIO()
            stderr = io.StringIO()
            status = cli.main(
                ["export", str(databasePath), str(destination), "--model", "fake:1b"],
                keyProvider=_StaticKeyProvider(),
                proposer=proposer,
                storageMountPath=root,
                mountValidator=lambda candidate: True,
                stdout=stdout,
                stderr=stderr,
            )
            self.assertEqual(status, 0, stderr.getvalue())
            self.assertEqual(stderr.getvalue(), "")
            exportPayload = json.loads(stdout.getvalue())
            self.assertEqual(exportPayload["exportedCount"], 8)
            self.assertEqual(exportPayload["modelName"], "fake:1b")
            self.assertEqual(exportPayload["modelCounts"], {"ignore": 8})
            self.assertEqual(len(calls), 8)
            self.assertNotIn(CANARY, stdout.getvalue())

            statusOut = io.StringIO()
            statusErr = io.StringIO()
            self.assertEqual(
                cli.main(
                    ["status", str(destination)], stdout=statusOut, stderr=statusErr
                ),
                0,
            )
            statusPayload = json.loads(statusOut.getvalue())
            self.assertEqual(statusPayload["candidateCount"], 8)
            self.assertEqual(statusPayload["undecidedCount"], 8)
            self.assertEqual(statusPayload["disagreementCount"], 5)
            self.assertNotIn(CANARY, statusOut.getvalue())

            buildOut = io.StringIO()
            buildErr = io.StringIO()
            status = cli.main(
                ["build", str(destination), str(root / "splits")],
                keyProvider=_StaticKeyProvider(),
                storageMountPath=root,
                mountValidator=lambda candidate: True,
                stdout=buildOut,
                stderr=buildErr,
            )
            self.assertEqual(status, 1)
            self.assertEqual(buildOut.getvalue(), "")
            self.assertEqual(
                json.loads(buildErr.getvalue()),
                {"error": "input_error", "status": "error"},
            )

            store = _openStore(root, destination)
            for label, raw in texts:
                candidateId = _sha256Bytes(raw)
                candidate = store.candidate(candidateId)
                assert candidate is not None
                if label == "ignore":
                    store.recordDecision(
                        candidateId=candidateId,
                        action="ignore",
                        labelClass=None,
                        sentence=None,
                    )
                else:
                    store.recordDecision(
                        candidateId=candidateId,
                        action="remember",
                        labelClass=label,
                        sentence=candidate.sentences[0],
                    )
            store.close()

            buildOut = io.StringIO()
            buildErr = io.StringIO()
            status = cli.main(
                ["build", str(destination), str(root / "splits")],
                keyProvider=_StaticKeyProvider(),
                storageMountPath=root,
                mountValidator=lambda candidate: True,
                stdout=buildOut,
                stderr=buildErr,
            )
            self.assertEqual(status, 0, buildErr.getvalue())
            buildPayload = json.loads(buildOut.getvalue())
            self.assertEqual(
                buildPayload["splitCounts"], {"train": 4, "valid": 2, "test": 2}
            )
            self.assertEqual(buildPayload["labelSource"], "humanAdjudication")
            self.assertNotIn(CANARY, buildOut.getvalue())
            for _, raw in texts:
                self.assertNotIn(raw.decode(), buildOut.getvalue())
            self.assertEqual(_scanForCanary(root / "splits"), [])
            self.assertEqual(_scanForCanary(destination), [])

            statusOut = io.StringIO()
            cli.main(
                ["status", str(destination)], stdout=statusOut, stderr=io.StringIO()
            )
            self.assertEqual(json.loads(statusOut.getvalue())["decidedCount"], 8)

    def test_serve_prints_content_free_json_and_uses_the_hook(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            _, destination, _texts = _exportFixture(root)
            stdout = io.StringIO()
            stderr = io.StringIO()
            seen: dict[str, object] = {}

            def hook(server: cli.AdjudicationServer) -> None:
                client = _Client(server)
                status, _, state = client.request("GET", "/api/state")
                seen["status"] = status
                seen["order"] = state["order"]
                seen["queue"] = state["queue"]
                seen["port"] = server.port

            status = cli.main(
                ["serve", str(destination), "--port", "0", "--order", "disagreements"],
                keyProvider=_StaticKeyProvider(),
                storageMountPath=root,
                mountValidator=lambda candidate: True,
                serveHook=hook,
                stdout=stdout,
                stderr=stderr,
            )
            self.assertEqual(status, 0, stderr.getvalue())
            self.assertEqual(stderr.getvalue(), "")
            lines = [json.loads(line) for line in stdout.getvalue().splitlines()]
            self.assertEqual(lines[0]["status"], "serving")
            self.assertEqual(lines[0]["url"], f"http://127.0.0.1:{seen['port']}/")
            self.assertEqual(lines[0]["candidateCount"], 8)
            self.assertEqual(lines[-1]["status"], "stopped")
            self.assertEqual(seen["status"], 200)
            self.assertEqual(seen["order"], "disagreements")
            self.assertEqual(len(seen["queue"]), 8)
            self.assertNotIn(CANARY, stdout.getvalue())

    def test_cli_maps_errors_to_stable_content_free_codes(self) -> None:
        marker = "BODY-MARKER-MUST-NOT-LEAK"
        cases = (
            (ValueError(marker), "input_error"),
            (TypeError(marker), "input_error"),
            (AdjudicationInputError(marker), "input_error"),
            (TrainingDataInputError(marker), "input_error"),
            (JournalAuthenticationError(marker), "input_error"),
            (AdjudicationStorageError(marker), "storage_error"),
            (TrainingDataStorageError(marker), "storage_error"),
            (StorageUnavailableError(marker), "storage_error"),
            (KeyUnavailableError(marker), "storage_error"),
            (OSError(marker), "storage_error"),
            (RuntimeError(marker), "internal_error"),
        )
        for error, expectedCode in cases:
            with self.subTest(expectedCode=expectedCode, error=type(error).__name__):
                stdout = io.StringIO()
                stderr = io.StringIO()
                with mock.patch.object(cli, "exportCandidates", side_effect=error):
                    status = cli.main(
                        [
                            "export",
                            "source.db",
                            "/Volumes/MEMORY_OS_DATA/adjudication",
                            "--no-model",
                        ],
                        keyProvider=_StaticKeyProvider(),
                        stdout=stdout,
                        stderr=stderr,
                    )
                self.assertEqual(status, 1)
                self.assertEqual(stdout.getvalue(), "")
                self.assertEqual(
                    json.loads(stderr.getvalue()),
                    {"error": expectedCode, "status": "error"},
                )
                self.assertNotIn(marker, stderr.getvalue())

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            stdout = io.StringIO()
            stderr = io.StringIO()
            status = cli.main(
                ["status", str(root / "missing")], stdout=stdout, stderr=stderr
            )
            self.assertEqual(status, 1)
            self.assertEqual(
                json.loads(stderr.getvalue()),
                {"error": "storage_error", "status": "error"},
            )
            stdout = io.StringIO()
            stderr = io.StringIO()
            status = cli.main(
                ["export", str(root / "missing.db"), str(root / "out"), "--no-model"],
                keyProvider=_StaticKeyProvider(),
                storageMountPath=root,
                mountValidator=lambda candidate: True,
                stdout=stdout,
                stderr=stderr,
            )
            self.assertEqual(status, 1)
            self.assertEqual(
                json.loads(stderr.getvalue()),
                {"error": "storage_error", "status": "error"},
            )
            stdout = io.StringIO()
            stderr = io.StringIO()
            status = cli.main(
                [
                    "export",
                    "corpus.db",
                    str(root / "out"),
                    "--ollama-url",
                    "http://example.com/api/chat",
                ],
                keyProvider=_StaticKeyProvider(),
                storageMountPath=root,
                mountValidator=lambda candidate: True,
                stdout=stdout,
                stderr=stderr,
            )
            self.assertEqual(status, 1)
            self.assertEqual(
                json.loads(stderr.getvalue()),
                {"error": "input_error", "status": "error"},
            )

    def test_cli_defaults_use_the_training_data_key_service_and_loopback_model(
        self,
    ) -> None:
        parser = cli._parser()
        args = parser.parse_args(
            ["export", "corpus.db", "/Volumes/MEMORY_OS_DATA/adjudication"]
        )
        self.assertEqual(args.keychain_service, "com.memoryos.trainingData")
        self.assertEqual(args.model, "qwen3.5:9b")
        self.assertEqual(args.ollama_url, "http://127.0.0.1:11434/api/chat")
        self.assertFalse(args.no_model)
        serveArgs = parser.parse_args(["serve", "/Volumes/MEMORY_OS_DATA/adjudication"])
        self.assertEqual(serveArgs.port, 8765)
        self.assertEqual(serveArgs.order, "balanced")
        self.assertEqual(
            Path(cli.CANDIDATES_JOURNAL_NAME).name, CANDIDATES_JOURNAL_NAME
        )


class LinuxOptionsTests(unittest.TestCase):
    """`--key-file` and `--storage-mount` let the owner run the adjudication
    commands on a Linux host where there is no Keychain and external storage is mounted at
    a different path (owner decision 2026-09-02: adjudicate from the rig)."""

    def test_key_file_and_storage_mount_reach_the_build(self) -> None:
        import base64

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            keyFile = root / "trainingData.v1"
            keyFile.write_bytes(base64.b64encode(_StaticKeyProvider().getKey()))
            keyFile.chmod(0o600)
            seen: dict[str, object] = {}

            def fakeBuild(destination, provider, outputDir, **options):
                seen["provider"] = provider
                seen["options"] = options
                return mock.Mock(toDict=lambda: {"status": "ok"})

            with mock.patch.object(cli, "buildAdjudicatedSplits", fakeBuild):
                status = cli.main(
                    [
                        "build",
                        str(root / "export"),
                        str(root / "splits"),
                        "--key-file",
                        str(keyFile),
                        "--storage-mount",
                        str(root),
                    ],
                    mountValidator=lambda candidate: True,
                    stdout=io.StringIO(),
                    stderr=io.StringIO(),
                )

            self.assertEqual(status, 0)
            self.assertIsInstance(seen["provider"], cli.FileKeyProvider)
            self.assertEqual(seen["provider"].getKey(), _StaticKeyProvider().getKey())
            self.assertEqual(seen["options"]["storageMountPath"], root)

    def test_explicit_function_arguments_still_win(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            seen: dict[str, object] = {}

            def fakeBuild(destination, provider, outputDir, **options):
                seen["provider"] = provider
                seen["options"] = options
                return mock.Mock(toDict=lambda: {"status": "ok"})

            with mock.patch.object(cli, "buildAdjudicatedSplits", fakeBuild):
                status = cli.main(
                    [
                        "build",
                        str(root / "export"),
                        str(root / "splits"),
                        "--key-file",
                        str(root / "ignored"),
                        "--storage-mount",
                        str(root / "elsewhere"),
                    ],
                    keyProvider=_StaticKeyProvider(),
                    storageMountPath=root,
                    mountValidator=lambda candidate: True,
                    stdout=io.StringIO(),
                    stderr=io.StringIO(),
                )

            self.assertEqual(status, 0)
            self.assertIsInstance(seen["provider"], _StaticKeyProvider)
            self.assertEqual(seen["options"]["storageMountPath"], root)

    def test_key_file_and_keychain_service_together_are_refused(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            stderr = io.StringIO()
            with self.assertRaises(SystemExit) as raised, redirect_stderr(stderr):
                cli.main(
                    [
                        "build",
                        str(root / "export"),
                        str(root / "splits"),
                        "--key-file",
                        str(root / "key"),
                        "--keychain-service",
                        "com.example.other",
                    ],
                    stdout=io.StringIO(),
                    stderr=stderr,
                )
            self.assertEqual(raised.exception.code, 2)

    def test_unreadable_key_file_is_a_storage_error(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            stderr = io.StringIO()

            def keyReadingBuild(destination, provider, outputDir, **options):
                provider.getKey()
                raise AssertionError("the key read must fail first")

            with mock.patch.object(cli, "buildAdjudicatedSplits", keyReadingBuild):
                status = cli.main(
                    [
                        "build",
                        str(root / "export"),
                        str(root / "splits"),
                        "--key-file",
                        str(root / "absent"),
                        "--storage-mount",
                        str(root),
                    ],
                    mountValidator=lambda candidate: True,
                    stdout=io.StringIO(),
                    stderr=stderr,
                )
            self.assertEqual(status, 1)
            self.assertEqual(
                json.loads(stderr.getvalue()),
                {"error": "storage_error", "status": "error"},
            )


if __name__ == "__main__":
    unittest.main()
