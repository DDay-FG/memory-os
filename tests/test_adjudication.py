from __future__ import annotations

import hashlib
import io
import json
import sqlite3
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

import httpx

import memoryOs.adjudication as adjudicationModule
from memoryOs.adjudication import (
    ADJUDICATION_VERSION,
    CANDIDATES_JOURNAL_NAME,
    DECISIONS_JOURNAL_NAME,
    INDEX_NAME,
    MAX_MODEL_RESPONSE_BYTES,
    REASON_CODES,
    AdjudicationInputError,
    AdjudicationStore,
    LabelProposal,
    LocalModelProposer,
    buildAdjudicatedSplits,
    exportCandidates,
    extractModelProposal,
    policyProposalFor,
    readIndexCounts,
    sentenceCandidatesFor,
    validateLabel,
    validateSentence,
)
from memoryOs.contentFilter import ContentFilter
from memoryOs.encryptedJournal import TRAINING_DATA_KEY_ID, EncryptedJournal
from memoryOs.memoryGateway import POLICY_VERSION
from memoryOs.trainingData import (
    LABEL_SOURCE_HUMAN,
    MAX_CANDIDATE_TEXT_BYTES,
    REVIEWER_DECISION_APPROVED,
    SQL_VERSION,
    SYSTEM_INSTRUCTION,
    prepareTrainingData,
)
from memoryOs.trainingRunner import _loadSplitExamples

CANARY = "CANARY-PLAINTEXT-7f3a"
PREFERENCE_SENTENCE = "I prefer compact technical explanations."
RULE_SENTENCE_RAW = "Never include sk-proj-AAAAAAAAAAAAAAAAAAAAAAAA in a record."
RULE_SENTENCE_FILTERED = "Never include [REDACTED:OPENAI_API_KEY] in a record."
CORRECTION_SENTENCE = "Correction: use the local service."


class _StaticKeyProvider:
    def getKey(self) -> bytes:
        return b"j" * 32


def _sha256Bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _sha256File(path: Path) -> str:
    return _sha256Bytes(path.read_bytes())


def _bodyForBucket(base: bytes, bucket: int) -> bytes:
    for suffix in range(10_000):
        candidate = base + f" [{suffix}]".encode()
        if int(_sha256Bytes(candidate), 16) % 100 == bucket:
            return candidate
    raise RuntimeError("test could not construct requested hash bucket")


_SCHEMA = """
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
INSERT INTO source_files VALUES(2, 'claude', 'failed');
INSERT INTO sessions VALUES(1, 1, '2026-01-01T00:00:00+00:00', 0, '{}');
INSERT INTO sessions VALUES(2, 1, '2026-01-02T00:00:00+00:00', 1, '{}');
INSERT INTO sessions VALUES(3, 1, '2026-01-03T00:00:00+00:00', 0, '{"child": 1}');
"""


def _createWarehouse(path: Path, texts: list[bytes]) -> None:
    """Build a warehouse fixture with the same schema the training builder needs.

    Every entry in texts becomes a structurally eligible direct-human prompt.
    Structurally excluded rows (a sidechain session, a child session, a failed
    source, an image prompt, a nonvoice turn, and a relay author) are added so
    the export must apply the shared filter-first SQL.
    """
    database = sqlite3.connect(path)
    database.executescript(_SCHEMA)
    turnId = 0
    for text in texts:
        turnId += 1
        _insertPrompt(database, turnId, 1, 1, "human", text, "{}", 0)
    excluded = [
        (2, 1, "human", b"sidechain " + CANARY.encode(), "{}", 0),
        (3, 1, "human", b"child " + CANARY.encode(), "{}", 0),
        (1, 2, "human", b"failed source " + CANARY.encode(), "{}", 0),
        (1, 1, "human", b"image " + CANARY.encode(), "{}", 1),
        (1, 1, "human_via_relay", b"relay " + CANARY.encode(), "{}", 0),
        (1, 1, "human", b"replayed " + CANARY.encode(), '{"replayed": 1}', 0),
        (1, 1, "human", b"nonvoice " + CANARY.encode(), "{}", 0),
    ]
    for sessionId, sourceId, authorClass, text, meta, image in excluded:
        turnId += 1
        _insertPrompt(
            database, turnId, sessionId, sourceId, authorClass, text, meta, image
        )
    database.execute("INSERT INTO nonvoice(turn_id) VALUES(?)", (turnId,))
    database.commit()
    database.close()


def _insertPrompt(
    database: sqlite3.Connection,
    turnId: int,
    sessionId: int,
    sourceId: int,
    authorClass: str,
    text: bytes,
    meta: str,
    image: int,
) -> None:
    database.execute(
        """
        INSERT INTO turns(
          id, session_id, source_file_id, author_class,
          content_sha256, ts_utc, meta_json
        ) VALUES(?, ?, ?, ?, ?, '2026-01-01T00:00:00+00:00', ?)
        """,
        (turnId, sessionId, sourceId, authorClass, _sha256Bytes(text), meta),
    )
    database.execute(
        "INSERT INTO user_prompts(turn_id, text, byte_len, has_image)"
        " VALUES(?, ?, ?, ?)",
        (turnId, text, len(text), image),
    )


def _fixtureTexts() -> dict[str, bytes]:
    return {
        "preference": _bodyForBucket(
            f"{PREFERENCE_SENTENCE} Keep {CANARY} in mind.".encode(), 1
        ),
        "rule": _bodyForBucket(RULE_SENTENCE_RAW.encode(), 90),
        "correction": _bodyForBucket(CORRECTION_SENTENCE.encode(), 95),
        "question": _bodyForBucket(b"Can you inspect the configuration?", 2),
        "nearMiss": _bodyForBucket(b"The deploy must finish before the demo.", 3),
        "quarantined": _bodyForBucket(
            b"api_key=ABCDEFGHIJKLMNOPQRSTUVWXYZabcdef1234567890", 4
        ),
    }


def _candidateJournal(path: Path) -> EncryptedJournal:
    return EncryptedJournal(
        path=path,
        keyProvider=_StaticKeyProvider(),
        primaryKeyId=TRAINING_DATA_KEY_ID,
    )


def _export(
    databasePath: Path,
    destination: Path,
    *,
    proposer: object | None = None,
    resume: bool = False,
    flushEvery: int | None = None,
):
    options: dict[str, object] = {}
    if flushEvery is not None:
        options["flushEvery"] = flushEvery
    return exportCandidates(
        databasePath,
        destination,
        _StaticKeyProvider(),
        proposer=proposer,
        resume=resume,
        storageMountPath=destination.parent,
        mountValidator=lambda candidate: True,
        **options,
    )


def _store(destination: Path) -> AdjudicationStore:
    store = AdjudicationStore(
        destination,
        _StaticKeyProvider(),
        storageMountPath=destination.parent,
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


def _okResponse(content: object) -> httpx.Response:
    body = content if isinstance(content, str) else json.dumps(content)
    return httpx.Response(
        200,
        json={
            "model": "fake",
            "message": {"role": "assistant", "content": body},
            "done": True,
        },
    )


class LabelValidationTests(unittest.TestCase):
    def test_label_consistency_is_enforced(self) -> None:
        self.assertEqual(
            validateLabel("remember", None, "preference"),
            ("remember", "doctrine", "preference"),
        )
        self.assertEqual(
            validateLabel("remember", "doctrine", "rule"),
            ("remember", "doctrine", "rule"),
        )
        self.assertEqual(
            validateLabel("remember", None, "correction"),
            ("remember", "experiences", "correction"),
        )
        self.assertEqual(validateLabel("ignore", None, None), ("ignore", None, None))
        invalid = (
            ("remember", "experiences", "rule"),
            ("remember", "doctrine", "correction"),
            ("remember", None, None),
            ("remember", None, "world"),
            ("ignore", "doctrine", None),
            ("ignore", None, "rule"),
            ("forget", None, None),
            (None, None, None),
        )
        for action, bank, labelClass in invalid:
            with (
                self.subTest(action=action, bank=bank, labelClass=labelClass),
                self.assertRaises(AdjudicationInputError),
            ):
                validateLabel(action, bank, labelClass)

    def test_sentence_must_be_a_bounded_exact_substring(self) -> None:
        text = f"{PREFERENCE_SENTENCE} Keep {CANARY} in mind."
        self.assertEqual(
            validateSentence(f"  {PREFERENCE_SENTENCE} ", text), PREFERENCE_SENTENCE
        )
        for sentence in (
            "I prefer compact explanations.",
            "",
            "   ",
            None,
            12,
            "x" * 501,
            "é" * 1001,
        ):
            with (
                self.subTest(sentence=sentence),
                self.assertRaises(AdjudicationInputError),
            ):
                validateSentence(sentence, text + " " + "x" * 501 + "é" * 1001)

    def test_policy_proposal_and_sentence_candidates_follow_the_gateway(self) -> None:
        text = f"{PREFERENCE_SENTENCE} Keep {CANARY} in mind.\nAlways use tabs."
        proposal = policyProposalFor(text)
        self.assertEqual(
            proposal.toDict(),
            {
                "action": "remember",
                "bank": "doctrine",
                "class": "rule",
                "sentence": "Always use tabs.",
            },
        )
        self.assertEqual(
            sentenceCandidatesFor(text),
            [PREFERENCE_SENTENCE, f"Keep {CANARY} in mind.", "Always use tabs."],
        )
        ignored = policyProposalFor("Can you inspect the configuration?")
        self.assertEqual(
            ignored.toDict(),
            {"action": "ignore", "bank": None, "class": None, "sentence": None},
        )
        self.assertNotIn("x" * 501, sentenceCandidatesFor("x" * 501 + ". Short."))


class ModelProposerTests(unittest.TestCase):
    def test_extraction_is_robust_to_thinking_prose_and_snaps_sentences(self) -> None:
        text = f"{PREFERENCE_SENTENCE} Keep {CANARY} in mind."
        wrapped = (
            "<think>some reasoning</think>Here you go:\n"
            '{"action": "remember", "bank": "experiences", "class": "preference", '
            '"sentence": "I prefer   compact technical explanations."} trailing'
        )
        proposal = extractModelProposal(wrapped, text)
        self.assertIsNotNone(proposal)
        assert proposal is not None
        self.assertEqual(
            proposal.toDict(),
            {
                "action": "remember",
                "bank": "doctrine",
                "class": "preference",
                "sentence": PREFERENCE_SENTENCE,
            },
        )
        ignoreProposal = extractModelProposal(
            '{"action":"IGNORE","bank":"doctrine","class":"null","sentence":""}', text
        )
        self.assertEqual(
            ignoreProposal.toDict() if ignoreProposal else None,
            {"action": "ignore", "bank": None, "class": None, "sentence": None},
        )
        mismatch = extractModelProposal(
            '{"action":"remember","bank":null,"class":"rule","sentence":"nope"}',
            text,
        )
        self.assertIsNotNone(mismatch)
        assert mismatch is not None
        self.assertEqual(mismatch.labelClass, "rule")
        self.assertIsNone(mismatch.sentence)
        for invalid in (
            "not json at all",
            '{"action":"remember","bank":null,"class":null,"sentence":"x"}',
            '{"action":"remember","class":"world","sentence":"x"}',
            '["remember"]',
            "",
        ):
            with self.subTest(invalid=invalid):
                self.assertIsNone(extractModelProposal(invalid, text))

    def test_proposer_requires_loopback_and_never_prints_text(self) -> None:
        for url in (
            "http://example.com/api/chat",
            "https://127.0.0.1:11434/api/chat",
            "http://127.0.0.1:11434/api/chat?x=1",
            "http://user:pw@127.0.0.1:11434/api/chat",
        ):
            with self.subTest(url=url), self.assertRaises(ValueError):
                LocalModelProposer(url=url, transport=httpx.MockTransport(_okResponse))
        with self.assertRaises(ValueError):
            LocalModelProposer(
                model="bad model name!", transport=httpx.MockTransport(_okResponse)
            )
        requests: list[httpx.Request] = []

        def handler(request: httpx.Request) -> httpx.Response:
            requests.append(request)
            payload = json.loads(request.content)
            userText = payload["messages"][1]["content"]
            return _okResponse(
                {
                    "action": "remember",
                    "bank": "doctrine",
                    "class": "preference",
                    "sentence": userText.split(" Keep")[0],
                }
            )

        proposer = LocalModelProposer(
            model="qwen3.5:9b", transport=httpx.MockTransport(handler)
        )
        text = f"{PREFERENCE_SENTENCE} Keep {CANARY} in mind."
        stdout = io.StringIO()
        stderr = io.StringIO()
        with redirect_stdout(stdout), redirect_stderr(stderr):
            proposal = proposer.propose(text)
        self.assertEqual(stdout.getvalue(), "")
        self.assertEqual(stderr.getvalue(), "")
        self.assertIsNotNone(proposal)
        assert proposal is not None
        self.assertEqual(proposal.sentence, PREFERENCE_SENTENCE)
        self.assertEqual(len(requests), 1)
        request = requests[0]
        self.assertEqual(str(request.url), "http://127.0.0.1:11434/api/chat")
        payload = json.loads(request.content)
        self.assertEqual(payload["model"], "qwen3.5:9b")
        self.assertIs(payload["stream"], False)
        self.assertEqual(payload["format"], "json")
        self.assertEqual(payload["messages"][1], {"role": "user", "content": text})
        self.assertNotIn(CANARY, payload["messages"][0]["content"])
        self.assertEqual(proposer.counts()["proposals"], 1)
        with self.assertRaises(TypeError):
            proposer.propose(b"bytes")  # type: ignore[arg-type]

    def test_proposer_tolerates_every_failure_and_trips_a_breaker(self) -> None:
        text = f"{PREFERENCE_SENTENCE} Keep {CANARY} in mind."
        cases = (
            lambda request: httpx.Response(500, text="boom"),
            lambda request: httpx.Response(200, text="not json"),
            lambda request: httpx.Response(200, json={"message": {"content": 5}}),
            lambda request: httpx.Response(
                200,
                json={"message": {"content": "x" * (MAX_MODEL_RESPONSE_BYTES + 10)}},
            ),
            lambda request: (_ for _ in ()).throw(httpx.ReadTimeout("slow")),
            lambda request: (_ for _ in ()).throw(RuntimeError(CANARY)),
        )
        for index, handler in enumerate(cases):
            with self.subTest(case=index):
                proposer = LocalModelProposer(transport=httpx.MockTransport(handler))
                stdout = io.StringIO()
                stderr = io.StringIO()
                with redirect_stdout(stdout), redirect_stderr(stderr):
                    self.assertIsNone(proposer.propose(text))
                self.assertEqual(stdout.getvalue() + stderr.getvalue(), "")
                self.assertEqual(proposer.counts()["failures"], 1)

        calls = 0

        def failing(request: httpx.Request) -> httpx.Response:
            nonlocal calls
            calls += 1
            return httpx.Response(503)

        breaker = LocalModelProposer(
            transport=httpx.MockTransport(failing), maxConsecutiveFailures=3
        )
        for _ in range(6):
            self.assertIsNone(breaker.propose(text))
        self.assertEqual(calls, 3)
        counts = breaker.counts()
        self.assertTrue(counts["disabled"])
        self.assertEqual(counts["failures"], 3)
        self.assertEqual(counts["skipped"], 3)

        invalid = LocalModelProposer(
            transport=httpx.MockTransport(lambda request: _okResponse("nope"))
        )
        self.assertIsNone(invalid.propose(text))
        self.assertEqual(invalid.counts()["invalid"], 1)
        self.assertEqual(invalid.counts()["failures"], 0)

    def test_proposer_retries_once_without_think_when_rejected(self) -> None:
        text = f"{PREFERENCE_SENTENCE} Keep {CANARY} in mind."
        payloads: list[dict[str, object]] = []

        def handler(request: httpx.Request) -> httpx.Response:
            payload = json.loads(request.content)
            payloads.append(payload)
            if "think" in payload:
                return httpx.Response(400, json={"error": "unsupported"})
            return _okResponse(
                {"action": "ignore", "bank": None, "class": None, "sentence": None}
            )

        proposer = LocalModelProposer(transport=httpx.MockTransport(handler))
        self.assertEqual(payloads, [])
        first = proposer.propose(text)
        self.assertIsNotNone(first)
        self.assertEqual([("think" in payload) for payload in payloads], [True, False])
        second = proposer.propose(text)
        self.assertIsNotNone(second)
        self.assertEqual(len(payloads), 3)
        self.assertNotIn("think", payloads[2])
        self.assertEqual(proposer.counts()["failures"], 0)
        self.assertEqual(proposer.counts()["proposals"], 2)

        strict = LocalModelProposer(
            transport=httpx.MockTransport(lambda request: httpx.Response(400)),
            think=None,
        )
        self.assertIsNone(strict.propose(text))
        self.assertEqual(strict.counts()["failures"], 1)


class IndexStorageTests(unittest.TestCase):
    def test_index_commits_without_a_rollback_journal_file(self) -> None:
        """The index must not need a second file beside the database.

        The approved storage volume is exFAT. SQLite cannot create the
        rollback journal there and reports every write transaction as
        "attempt to write a readonly database". A directory that accepts no
        new entry reproduces that condition exactly. The index holds no
        unique state, because every load rebuilds it from the encrypted
        journals, so it must commit without one.
        """
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            indexPath = root / INDEX_NAME
            adjudicationModule._openIndex(indexPath).close()
            root.chmod(0o500)
            try:
                connection = adjudicationModule._openIndex(indexPath)
                try:
                    connection.execute("BEGIN")
                    connection.execute(
                        "INSERT INTO manifest(exportId, snapshotDatabaseSha256,"
                        " sqlVersion, filterVersion, policyVersion,"
                        " adjudicationVersion, candidateCount, modelName, createdAt)"
                        " VALUES('export', ?, ?, ?, ?, ?, 0, NULL,"
                        " '2026-01-01T00:00:00Z')",
                        (
                            "a" * 64,
                            SQL_VERSION,
                            ContentFilter.FILTER_VERSION,
                            POLICY_VERSION,
                            ADJUDICATION_VERSION,
                        ),
                    )
                    connection.execute("COMMIT")
                    stored = connection.execute(
                        "SELECT count(*) FROM manifest"
                    ).fetchone()[0]
                finally:
                    connection.close()
            finally:
                root.chmod(0o700)
            self.assertEqual(stored, 1)
            self.assertEqual([path.name for path in root.iterdir()], [INDEX_NAME])


class ExportTests(unittest.TestCase):
    def test_export_writes_encrypted_candidates_and_content_free_index(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            databasePath = root / "corpus.db"
            destination = root / "adjudication"
            texts = _fixtureTexts()
            _createWarehouse(databasePath, list(texts.values()))
            beforeHash = _sha256File(databasePath)
            stdout = io.StringIO()
            stderr = io.StringIO()

            with redirect_stdout(stdout), redirect_stderr(stderr):
                receipt = _export(databasePath, destination)

            self.assertEqual(stdout.getvalue(), "")
            self.assertEqual(stderr.getvalue(), "")
            self.assertEqual(_sha256File(databasePath), beforeHash)
            self.assertEqual(receipt.candidateCount, 6)
            self.assertEqual(receipt.acceptedCount, 4)
            self.assertEqual(receipt.redactedCount, 1)
            self.assertEqual(receipt.quarantinedCount, 1)
            self.assertEqual(receipt.oversizedCount, 0)
            self.assertEqual(receipt.exportedCount, 5)
            self.assertEqual(receipt.resumedCount, 0)
            self.assertEqual(
                receipt.policyCounts,
                {
                    "remember:preference": 1,
                    "remember:rule": 1,
                    "remember:correction": 1,
                    "ignore": 2,
                },
            )
            self.assertIsNone(receipt.modelName)
            self.assertEqual(receipt.modelCounts, {"none": 5})
            self.assertEqual(receipt.sqlVersion, SQL_VERSION)
            self.assertEqual(receipt.filterVersion, ContentFilter.FILTER_VERSION)
            self.assertEqual(receipt.policyVersion, POLICY_VERSION)
            self.assertEqual(receipt.adjudicationVersion, ADJUDICATION_VERSION)
            serialized = json.dumps(receipt.toDict(), sort_keys=True)
            self.assertNotIn(CANARY, serialized)
            for raw in texts.values():
                self.assertNotIn(raw.decode(), serialized)
            self.assertEqual(
                set(receipt.toDict()),
                {
                    "exportId",
                    "snapshotDatabaseSha256",
                    "snapshotDatabaseSizeBytes",
                    "sourceDatabaseDevice",
                    "sourceDatabaseInode",
                    "sourceDatabaseMtimeNs",
                    "sourceDatabaseSizeBytes",
                    "sqlVersion",
                    "filterVersion",
                    "policyVersion",
                    "adjudicationVersion",
                    "candidateCount",
                    "acceptedCount",
                    "redactedCount",
                    "quarantinedCount",
                    "oversizedCount",
                    "exportedCount",
                    "resumedCount",
                    "policyCounts",
                    "modelName",
                    "modelCounts",
                    "proposerCounts",
                    "disagreementCount",
                    "outputPaths",
                    "outputSha256",
                },
            )

            candidatesPath = destination / CANDIDATES_JOURNAL_NAME
            indexPath = destination / INDEX_NAME
            self.assertEqual(
                receipt.outputPaths,
                {"candidates": str(candidatesPath), "index": str(indexPath)},
            )
            self.assertEqual(
                receipt.outputSha256, {"candidates": _sha256File(candidatesPath)}
            )
            self.assertEqual(_scanForCanary(destination), [])
            records = _candidateJournal(candidatesPath).readAll()
            manifest = records[0]
            self.assertEqual(manifest["recordId"], "candidates:manifest")
            self.assertEqual(
                manifest["snapshotDatabaseSha256"], receipt.snapshotDatabaseSha256
            )
            self.assertEqual(manifest["candidateCount"], 6)
            self.assertEqual(manifest["exportId"], receipt.exportId)
            candidates = records[1:]
            self.assertEqual(len(candidates), 5)
            byText = {record["text"]: record for record in candidates}
            self.assertNotIn(texts["quarantined"].decode(), byText)
            preference = byText[texts["preference"].decode()]
            self.assertEqual(
                preference["candidateId"], _sha256Bytes(texts["preference"])
            )
            self.assertEqual(
                preference["recordId"], f"candidate:{preference['candidateId']}"
            )
            self.assertEqual(preference["filterAction"], "accepted")
            self.assertEqual(preference["sourceHarness"], "codex")
            self.assertEqual(preference["tsUtc"], "2026-01-01T00:00:00+00:00")
            self.assertEqual(preference["byteLength"], len(texts["preference"]))
            self.assertEqual(
                preference["policyProposal"],
                {
                    "action": "remember",
                    "bank": "doctrine",
                    "class": "preference",
                    "sentence": PREFERENCE_SENTENCE,
                },
            )
            self.assertIsNone(preference["modelProposal"])
            ruleText = (
                texts["rule"]
                .decode()
                .replace(
                    "sk-proj-AAAAAAAAAAAAAAAAAAAAAAAA", "[REDACTED:OPENAI_API_KEY]"
                )
            )
            rule = byText[ruleText]
            self.assertEqual(rule["filterAction"], "redacted")
            self.assertEqual(rule["candidateId"], _sha256Bytes(texts["rule"]))
            self.assertEqual(rule["policyProposal"]["sentence"], RULE_SENTENCE_FILTERED)
            self.assertEqual(
                [record["ordinal"] for record in candidates], [0, 1, 2, 3, 4]
            )

            index = sqlite3.connect(f"{indexPath.as_uri()}?mode=ro", uri=True)
            columns = {row[1] for row in index.execute("PRAGMA table_info(candidates)")}
            self.assertEqual(
                columns,
                {
                    "candidateId",
                    "ordinal",
                    "byteLength",
                    "harness",
                    "policyAction",
                    "policyClass",
                    "modelAction",
                    "modelClass",
                    "decisionState",
                    "decisionAction",
                    "decisionClass",
                    "decidedAt",
                    "adjudicationVersion",
                },
            )
            rows = index.execute(
                "SELECT candidateId, ordinal, policyAction, policyClass, decisionState"
                " FROM candidates ORDER BY ordinal"
            ).fetchall()
            index.close()
            self.assertEqual(len(rows), 5)
            self.assertEqual(rows[0][0], preference["candidateId"])
            self.assertEqual(rows[0][2:], ("remember", "preference", "undecided"))
            counts = readIndexCounts(destination)
            self.assertEqual(counts["candidateCount"], 5)
            self.assertEqual(counts["undecidedCount"], 5)
            self.assertEqual(counts["decidedCount"], 0)
            self.assertNotIn(CANARY, json.dumps(counts))

            with self.assertRaises(AdjudicationInputError):
                _export(databasePath, destination)

    def test_export_records_model_proposals_and_tolerates_failures(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            databasePath = root / "corpus.db"
            texts = _fixtureTexts()
            _createWarehouse(databasePath, list(texts.values()))
            seen: list[str] = []

            def handler(request: httpx.Request) -> httpx.Response:
                userText = json.loads(request.content)["messages"][1]["content"]
                seen.append(userText)
                if userText.startswith("Can you"):
                    return httpx.Response(500)
                if userText.startswith("The deploy"):
                    return _okResponse(
                        {
                            "action": "remember",
                            "bank": "doctrine",
                            "class": "rule",
                            "sentence": "The deploy must finish before the demo.",
                        }
                    )
                if userText.startswith("Correction"):
                    return _okResponse(
                        {
                            "action": "ignore",
                            "bank": None,
                            "class": None,
                            "sentence": None,
                        }
                    )
                return _okResponse(
                    {
                        "action": "remember",
                        "bank": None,
                        "class": policyProposalFor(userText).labelClass,
                        "sentence": policyProposalFor(userText).sentence,
                    }
                )

            proposer = LocalModelProposer(
                model="fake:1b", transport=httpx.MockTransport(handler)
            )
            receipt = _export(databasePath, root / "adjudication", proposer=proposer)

            self.assertEqual(receipt.modelName, "fake:1b")
            self.assertEqual(len(seen), 5)
            self.assertTrue(all("sk-proj-" not in text for text in seen))
            self.assertEqual(
                receipt.modelCounts,
                {"remember:preference": 1, "remember:rule": 2, "ignore": 1, "none": 1},
            )
            self.assertEqual(receipt.proposerCounts["failures"], 1)
            self.assertEqual(receipt.proposerCounts["proposals"], 4)
            self.assertEqual(receipt.disagreementCount, 2)
            records = _candidateJournal(
                root / "adjudication" / CANDIDATES_JOURNAL_NAME
            ).readAll()
            byText = {record["text"]: record for record in records[1:]}
            self.assertIsNone(byText[texts["question"].decode()]["modelProposal"])
            self.assertEqual(
                byText[texts["nearMiss"].decode()]["modelProposal"],
                {
                    "action": "remember",
                    "bank": "doctrine",
                    "class": "rule",
                    "sentence": "The deploy must finish before the demo.",
                },
            )
            counts = readIndexCounts(root / "adjudication")
            self.assertEqual(counts["modelCounts"], receipt.modelCounts)
            self.assertEqual(counts["disagreementCount"], 2)

    def test_export_resumes_after_interruption_without_duplicates(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            databasePath = root / "corpus.db"
            texts = _fixtureTexts()
            _createWarehouse(databasePath, list(texts.values()))
            destination = root / "adjudication"

            class _Interrupting:
                def __init__(self, interruptAt: int | None = None) -> None:
                    self.calls = 0
                    self.interruptAt = interruptAt

                def propose(self, text: str) -> LabelProposal | None:
                    self.calls += 1
                    if self.calls == self.interruptAt:
                        raise KeyboardInterrupt
                    return LabelProposal("ignore", None, None, None)

                def counts(self) -> dict[str, object]:
                    return {"attempts": self.calls}

                @property
                def modelName(self) -> str:
                    return "fake:1b"

            with self.assertRaises(KeyboardInterrupt):
                _export(
                    databasePath, destination, proposer=_Interrupting(4), flushEvery=2
                )
            partial = _candidateJournal(destination / CANDIDATES_JOURNAL_NAME).readAll()
            self.assertEqual(len(partial), 3)
            with self.assertRaises(AdjudicationInputError):
                _export(databasePath, destination, proposer=_Interrupting())

            with self.assertRaises(AdjudicationInputError):
                _export(databasePath, destination, proposer=None, resume=True)
            continuing = _Interrupting(4)
            resumed = _export(
                databasePath, destination, proposer=continuing, resume=True
            )
            self.assertEqual(continuing.calls, 3)
            self.assertEqual(sum(resumed.policyCounts.values()), 5)
            self.assertEqual(resumed.modelCounts, {"ignore": 5})
            self.assertEqual(resumed.disagreementCount, 3)
            self.assertEqual(resumed.resumedCount, 2)
            self.assertEqual(resumed.exportedCount, 5)
            self.assertEqual(resumed.exportId, partial[0]["exportId"])
            records = _candidateJournal(destination / CANDIDATES_JOURNAL_NAME).readAll()
            self.assertEqual(len(records), 6)
            self.assertEqual(
                [record["ordinal"] for record in records[1:]], [0, 1, 2, 3, 4]
            )
            self.assertEqual(len({record["candidateId"] for record in records[1:]}), 5)
            self.assertEqual(readIndexCounts(destination)["candidateCount"], 5)

            fresh = _export(databasePath, root / "fresh", proposer=_Interrupting())
            freshRecords = _candidateJournal(
                root / "fresh" / CANDIDATES_JOURNAL_NAME
            ).readAll()
            self.assertEqual(
                [(r["candidateId"], r["ordinal"], r["text"]) for r in records[1:]],
                [(r["candidateId"], r["ordinal"], r["text"]) for r in freshRecords[1:]],
            )
            self.assertEqual(fresh.exportedCount, 5)

            other = root / "other.db"
            _createWarehouse(other, [b"Different corpus entirely."])
            with self.assertRaises(AdjudicationInputError):
                _export(other, destination, resume=True)

    def test_export_counts_oversized_without_materializing_and_caps_totals(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            databasePath = root / "corpus.db"
            oversized = b"x" * (MAX_CANDIDATE_TEXT_BYTES + 1)
            _createWarehouse(databasePath, [oversized, b"I prefer short answers."])
            receipt = _export(databasePath, root / "adjudication")
            self.assertEqual(receipt.oversizedCount, 1)
            self.assertEqual(receipt.exportedCount, 1)
            self.assertEqual(receipt.candidateCount, 2)
            with (
                mock.patch.object(adjudicationModule, "MAX_TOTAL_EXAMPLE_BYTES", 8),
                self.assertRaises(AdjudicationInputError),
            ):
                _export(databasePath, root / "capped")
            self.assertFalse((root / "capped" / CANDIDATES_JOURNAL_NAME).exists())

    def test_destination_requires_the_approved_mount(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            databasePath = root / "corpus.db"
            _createWarehouse(databasePath, [b"I prefer short answers."])
            with self.assertRaises(adjudicationModule.TrainingDataStorageError):
                exportCandidates(
                    databasePath,
                    root / "adjudication",
                    _StaticKeyProvider(),
                    storageMountPath=root,
                    mountValidator=lambda candidate: False,
                )
            with self.assertRaises(TypeError):
                exportCandidates(databasePath, root / "x", object())  # type: ignore[arg-type]
            with self.assertRaises(TypeError):
                exportCandidates(
                    databasePath,
                    root / "x",
                    _StaticKeyProvider(),
                    proposer=object(),
                    storageMountPath=root,
                    mountValidator=lambda candidate: True,
                )


class DecisionStoreTests(unittest.TestCase):
    def _exported(self, root: Path) -> tuple[Path, dict[str, bytes]]:
        databasePath = root / "corpus.db"
        texts = _fixtureTexts()
        _createWarehouse(databasePath, list(texts.values()))
        _export(databasePath, root / "adjudication")
        return root / "adjudication", texts

    def test_decisions_are_validated_appended_and_superseded(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            destination, texts = self._exported(root)
            store = _store(destination)
            self.assertEqual(len(store.candidates), 5)
            preferenceId = _sha256Bytes(texts["preference"])
            questionId = _sha256Bytes(texts["question"])
            ruleId = _sha256Bytes(texts["rule"])
            candidate = store.candidate(preferenceId)
            assert candidate is not None
            self.assertIn(CANARY, candidate.text)
            self.assertEqual(candidate.sentences, sentenceCandidatesFor(candidate.text))

            invalidCases = (
                {
                    "candidateId": "0" * 64,
                    "action": "ignore",
                    "labelClass": None,
                    "sentence": None,
                },
                {
                    "candidateId": preferenceId,
                    "action": "remember",
                    "labelClass": "rule",
                    "sentence": "not present",
                },
                {
                    "candidateId": preferenceId,
                    "action": "remember",
                    "labelClass": "rule",
                    "sentence": None,
                },
                {
                    "candidateId": preferenceId,
                    "action": "remember",
                    "labelClass": None,
                    "sentence": PREFERENCE_SENTENCE,
                },
                {
                    "candidateId": preferenceId,
                    "action": "ignore",
                    "labelClass": "rule",
                    "sentence": None,
                },
                {
                    "candidateId": preferenceId,
                    "action": "ignore",
                    "labelClass": None,
                    "sentence": PREFERENCE_SENTENCE,
                },
                {
                    "candidateId": preferenceId,
                    "action": "remember",
                    "labelClass": "rule",
                    "bank": "experiences",
                    "sentence": PREFERENCE_SENTENCE,
                },
                {
                    "candidateId": preferenceId,
                    "action": "ignore",
                    "labelClass": None,
                    "sentence": None,
                    "reasonCode": "because",
                },
                {
                    "candidateId": preferenceId,
                    "action": "ignore",
                    "labelClass": None,
                    "sentence": None,
                    "reviewerDecision": "maybe",
                },
                {
                    "candidateId": preferenceId,
                    "action": "ignore",
                    "labelClass": None,
                    "sentence": None,
                    "reviewerDecision": "rejected",
                },
                {
                    "candidateId": preferenceId,
                    "action": None,
                    "labelClass": None,
                    "sentence": None,
                    "reviewerDecision": "approved",
                },
            )
            for case in invalidCases:
                with (
                    self.subTest(case=case),
                    self.assertRaises(AdjudicationInputError),
                ):
                    store.recordDecision(**case)
            self.assertFalse((destination / DECISIONS_JOURNAL_NAME).exists())

            first = store.recordDecision(
                candidateId=preferenceId,
                action="remember",
                labelClass="preference",
                sentence=f" {PREFERENCE_SENTENCE} ",
            )
            self.assertEqual(first.bank, "doctrine")
            self.assertEqual(first.sentence, PREFERENCE_SENTENCE)
            self.assertEqual(first.reviewerDecision, REVIEWER_DECISION_APPROVED)
            self.assertEqual(first.adjudicationVersion, ADJUDICATION_VERSION)
            self.assertEqual(first.filterVersion, ContentFilter.FILTER_VERSION)
            self.assertEqual(first.policyVersion, POLICY_VERSION)
            self.assertIsNone(first.reasonCode)
            store.recordDecision(
                candidateId=questionId,
                action="ignore",
                labelClass=None,
                sentence=None,
                reasonCode=REASON_CODES[0],
            )
            rejected = store.recordDecision(
                candidateId=ruleId,
                action=None,
                labelClass=None,
                sentence=None,
                reviewerDecision="rejected",
                reasonCode="sensitive",
            )
            self.assertEqual(rejected.reviewerDecision, "rejected")
            self.assertIsNone(rejected.action)
            counts = store.counts()
            self.assertEqual(counts["decidedCount"], 3)
            self.assertEqual(counts["approvedCount"], 2)
            self.assertEqual(counts["rejectedCount"], 1)
            self.assertEqual(counts["undecidedCount"], 2)
            self.assertEqual(
                counts["labelCounts"], {"remember:preference": 1, "ignore": 1}
            )

            superseding = store.recordDecision(
                candidateId=preferenceId,
                action="remember",
                labelClass="rule",
                sentence=f"Keep {CANARY} in mind.",
            )
            current = store.decisionFor(preferenceId)
            assert current is not None
            self.assertEqual(current.recordId, superseding.recordId)
            self.assertEqual(current.labelClass, "rule")
            self.assertTrue(store.withdrawDecision(questionId))
            self.assertIsNone(store.decisionFor(questionId))
            self.assertFalse(store.withdrawDecision(questionId))
            self.assertEqual(store.counts()["decidedCount"], 2)
            store.close()

            reloaded = _store(destination)
            self.assertEqual(reloaded.counts()["decidedCount"], 2)
            replayed = reloaded.decisionFor(preferenceId)
            assert replayed is not None
            self.assertEqual(replayed.labelClass, "rule")
            self.assertIsNone(reloaded.decisionFor(questionId))
            self.assertEqual(reloaded.decisionFor(ruleId).reviewerDecision, "rejected")
            records = _candidateJournal(destination / DECISIONS_JOURNAL_NAME).readAll()
            self.assertEqual(
                [record["event"] for record in records],
                ["decided", "decided", "decided", "decided", "withdrawn"],
            )
            self.assertEqual(len({record["recordId"] for record in records}), 5)
            indexCounts = readIndexCounts(destination)
            self.assertEqual(indexCounts["decidedCount"], 2)
            self.assertEqual(indexCounts["labelCounts"], {"remember:rule": 1})
            self.assertEqual(_scanForCanary(destination), [])
            reloaded.close()

    def test_index_is_rebuilt_from_journals_when_missing(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            destination, texts = self._exported(root)
            store = _store(destination)
            store.recordDecision(
                candidateId=_sha256Bytes(texts["question"]),
                action="ignore",
                labelClass=None,
                sentence=None,
            )
            store.close()
            (destination / INDEX_NAME).unlink()
            reloaded = _store(destination)
            reloaded.close()
            counts = readIndexCounts(destination)
            self.assertEqual(counts["candidateCount"], 5)
            self.assertEqual(counts["decidedCount"], 1)
            self.assertEqual(counts["labelCounts"], {"ignore": 1})


class BuildTests(unittest.TestCase):
    def _buildFixture(self, root: Path) -> tuple[Path, list[tuple[str, bytes]]]:
        databasePath = root / "corpus.db"
        specs = [
            ("preference", b"I prefer compact answers.", 1),
            ("rule", b"Never rewrite my commit messages.", 2),
            ("correction", b"Correction: use the local service.", 3),
            ("ignore", b"Can you inspect the configuration?", 50),
            ("preference", b"I prefer tabs over spaces.", 90),
            ("ignore", b"The deploy must finish before the demo.", 92),
            ("rule", b"Always run the tests first.", 95),
            ("ignore", b"What time is the demo?", 97),
        ]
        texts = [(label, _bodyForBucket(base, bucket)) for label, base, bucket in specs]
        _createWarehouse(databasePath, [text for _, text in texts])
        _export(databasePath, root / "adjudication")
        return databasePath, texts

    def _decideAll(
        self, store: AdjudicationStore, texts: list[tuple[str, bytes]]
    ) -> None:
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

    def test_build_refuses_until_every_split_has_an_approved_example(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            _, texts = self._buildFixture(root)
            destination = root / "adjudication"
            output = root / "splits"
            with self.assertRaises(AdjudicationInputError):
                buildAdjudicatedSplits(
                    destination,
                    _StaticKeyProvider(),
                    output,
                    storageMountPath=root,
                    mountValidator=lambda candidate: True,
                )
            store = _store(destination)
            self._decideAll(store, texts[:4])
            store.close()
            with self.assertRaises(AdjudicationInputError):
                buildAdjudicatedSplits(
                    destination,
                    _StaticKeyProvider(),
                    output,
                    storageMountPath=root,
                    mountValidator=lambda candidate: True,
                )
            self.assertFalse(output.exists() and any(output.iterdir()))

    def test_built_splits_carry_human_labels_and_pass_runner_admission(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            databasePath, texts = self._buildFixture(root)
            destination = root / "adjudication"
            store = _store(destination)
            self._decideAll(store, texts)
            # A human overrules the policy on one candidate: the policy says
            # preference, the human says rule with a different bounded span.
            overruled = _sha256Bytes(texts[4][1])
            store.recordDecision(
                candidateId=overruled,
                action="remember",
                labelClass="rule",
                sentence=store.candidate(overruled).sentences[1],
            )
            # A rejected candidate is excluded from every split.
            rejectedId = _sha256Bytes(texts[3][1])
            store.recordDecision(
                candidateId=rejectedId,
                action=None,
                labelClass=None,
                sentence=None,
                reviewerDecision="rejected",
                reasonCode="ambiguous",
            )
            store.close()
            output = root / "splits"
            stdout = io.StringIO()
            stderr = io.StringIO()

            with redirect_stdout(stdout), redirect_stderr(stderr):
                receipt = buildAdjudicatedSplits(
                    destination,
                    _StaticKeyProvider(),
                    output,
                    storageMountPath=root,
                    mountValidator=lambda candidate: True,
                )

            self.assertEqual(stdout.getvalue() + stderr.getvalue(), "")
            self.assertEqual(receipt.labelSource, LABEL_SOURCE_HUMAN)
            self.assertEqual(receipt.adjudicationVersion, ADJUDICATION_VERSION)
            self.assertEqual(receipt.reviewerDecision, REVIEWER_DECISION_APPROVED)
            self.assertIs(receipt.historicalOnly, False)
            self.assertEqual(receipt.candidateCount, 8)
            self.assertEqual(receipt.decidedCount, 8)
            self.assertEqual(receipt.approvedCount, 7)
            self.assertEqual(receipt.rejectedCount, 1)
            self.assertEqual(receipt.undecidedCount, 0)
            self.assertEqual(receipt.splitCounts, {"train": 3, "valid": 2, "test": 2})
            self.assertEqual(
                receipt.labelCounts,
                {
                    "remember:preference": 1,
                    "remember:rule": 3,
                    "remember:correction": 1,
                    "ignore": 2,
                },
            )
            serialized = json.dumps(receipt.toDict(), sort_keys=True)
            for _, raw in texts:
                self.assertNotIn(raw.decode(), serialized)
            self.assertEqual(
                set(receipt.toDict()),
                {
                    "exportId",
                    "snapshotDatabaseSha256",
                    "sqlVersion",
                    "filterVersion",
                    "policyVersion",
                    "adjudicationVersion",
                    "labelSource",
                    "reviewerDecision",
                    "historicalOnly",
                    "candidateCount",
                    "decidedCount",
                    "approvedCount",
                    "rejectedCount",
                    "undecidedCount",
                    "splitCounts",
                    "labelCounts",
                    "splitLabelCounts",
                    "outputPaths",
                    "outputSha256",
                    "candidatesSha256",
                    "decisionsSha256",
                },
            )
            self.assertEqual(
                receipt.splitLabelCounts,
                {
                    "train": {
                        "remember:preference": 1,
                        "remember:rule": 1,
                        "remember:correction": 1,
                    },
                    "valid": {"remember:rule": 1, "ignore": 1},
                    "test": {"remember:rule": 1, "ignore": 1},
                },
            )
            self.assertEqual(
                receipt.outputSha256,
                {
                    split: _sha256File(Path(path))
                    for split, path in receipt.outputPaths.items()
                },
            )

            # Compare the manifest shape with the deterministic builder's output.
            policyReceipt = prepareTrainingData(
                databasePath,
                root / "policySplits",
                _StaticKeyProvider(),
                storageMountPath=root,
                mountValidator=lambda candidate: True,
            )
            policyManifest = _candidateJournal(
                Path(policyReceipt.outputPaths["train"])
            ).get("split:train:manifest")
            assert policyManifest is not None

            admissions = set()
            seenIds: dict[str, str] = {}
            targetsByText: dict[str, dict[str, object]] = {}
            for split in ("train", "valid", "test"):
                path = Path(receipt.outputPaths[split])
                rawBytes = path.read_bytes()
                for _, raw in texts:
                    self.assertNotIn(raw, rawBytes)
                examples, serializedBytes, admission = _loadSplitExamples(
                    path,
                    split,
                    _StaticKeyProvider(),
                    storageMountPath=root,
                    mountValidator=lambda candidate: True,
                )
                admissions.add(admission)
                self.assertEqual(len(examples), receipt.splitCounts[split])
                self.assertGreater(serializedBytes, 0)
                manifest = _candidateJournal(path).get(f"split:{split}:manifest")
                assert manifest is not None
                self.assertEqual(set(manifest), set(policyManifest))
                self.assertEqual(manifest["labelSource"], LABEL_SOURCE_HUMAN)
                self.assertEqual(manifest["adjudicationVersion"], ADJUDICATION_VERSION)
                self.assertEqual(
                    manifest["reviewerDecision"], REVIEWER_DECISION_APPROVED
                )
                self.assertIs(manifest["historicalOnly"], False)
                self.assertEqual(
                    manifest["snapshotDatabaseSha256"], receipt.snapshotDatabaseSha256
                )
                for name in (
                    "snapshotDatabaseSizeBytes",
                    "sourceDatabaseDevice",
                    "sourceDatabaseInode",
                    "sourceDatabaseSizeBytes",
                    "sqlVersion",
                    "filterVersion",
                    "policyVersion",
                ):
                    self.assertEqual(manifest[name], policyManifest[name], name)
                for example in examples:
                    self.assertEqual(set(example), {"messages"})
                    system, user, assistant = example["messages"]
                    self.assertEqual(
                        system, {"role": "system", "content": SYSTEM_INSTRUCTION}
                    )
                    self.assertEqual(user["role"], "user")
                    target = json.loads(assistant["content"])
                    self.assertEqual(list(target), ["action", "bank", "class"])
                    self.assertEqual(
                        assistant["content"],
                        json.dumps(target, separators=(",", ":"), sort_keys=True),
                    )
                    contentHash = _sha256Bytes(user["content"].encode("utf-8"))
                    self.assertNotIn(contentHash, seenIds)
                    seenIds[contentHash] = split
                    targetsByText[user["content"]] = target
            self.assertEqual(len(admissions), 1)
            admission = admissions.pop()
            self.assertEqual(admission.labelSource, LABEL_SOURCE_HUMAN)
            self.assertEqual(admission.adjudicationVersion, ADJUDICATION_VERSION)
            self.assertEqual(admission.reviewerDecision, REVIEWER_DECISION_APPROVED)
            self.assertEqual(len(targetsByText), 7)
            self.assertNotIn(texts[3][1].decode(), targetsByText)
            self.assertEqual(
                targetsByText[texts[4][1].decode()],
                {"action": "remember", "bank": "doctrine", "class": "rule"},
            )
            self.assertEqual(
                targetsByText[texts[2][1].decode()],
                {"action": "remember", "bank": "experiences", "class": "correction"},
            )
            self.assertEqual(
                targetsByText[texts[5][1].decode()],
                {"action": "ignore", "bank": None, "class": None},
            )
            self.assertEqual(_scanForCanary(root / "adjudication"), [])

            with self.assertRaises(AdjudicationInputError):
                buildAdjudicatedSplits(
                    destination,
                    _StaticKeyProvider(),
                    output,
                    storageMountPath=root,
                    mountValidator=lambda candidate: True,
                )

    def test_build_fails_closed_on_a_decision_that_no_longer_matches(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            _, texts = self._buildFixture(root)
            destination = root / "adjudication"
            store = _store(destination)
            self._decideAll(store, texts)
            store.close()
            decisionsPath = destination / DECISIONS_JOURNAL_NAME
            journal = _candidateJournal(decisionsPath)
            records = journal.readAll()
            forged = dict(records[0])
            forged["recordId"] = "forged-decision"
            forged["sentence"] = "this sentence is not in the candidate"
            forged["decidedAt"] = "2099-01-01T00:00:00+00:00"
            journal.append(forged)
            with self.assertRaises(AdjudicationInputError):
                buildAdjudicatedSplits(
                    destination,
                    _StaticKeyProvider(),
                    root / "splits",
                    storageMountPath=root,
                    mountValidator=lambda candidate: True,
                )
            self.assertFalse((root / "splits" / "train.encrypted.jsonl").exists())


if __name__ == "__main__":
    unittest.main()
