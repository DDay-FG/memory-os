from __future__ import annotations

import hashlib
import io
import json
import os
import sqlite3
import tempfile
import threading
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

import memoryOs.trainingData as trainingDataModule
from memoryOs.encryptedJournal import (
    TRAINING_DATA_KEY_ID,
    EncryptedJournal,
    JournalAuthenticationError,
    StorageUnavailableError,
)
from memoryOs.trainingData import (
    BATCH_MAX_EXAMPLES,
    BATCH_MAX_PLAINTEXT_BYTES,
    LABEL_SOURCE_POLICY_PROPOSAL,
    MAX_CANDIDATE_TEXT_BYTES,
    SYSTEM_INSTRUCTION,
    countTrainingDataCandidates,
    inspectTrainingData,
)
from memoryOs.trainingData import (
    prepareTrainingData as _productionPrepareTrainingData,
)
from scripts import prepareTrainingData as prepareTrainingDataCli


class _StaticKeyProvider:
    def getKey(self) -> bytes:
        return b"t" * 32


class _FalseyKeyProvider(_StaticKeyProvider):
    def __bool__(self) -> bool:
        return False


def prepareTrainingData(
    databasePath: Path,
    destination: Path,
    keyProvider: _StaticKeyProvider,
    *,
    resume: bool = False,
):
    return _productionPrepareTrainingData(
        databasePath,
        destination,
        keyProvider,
        resume=resume,
        storageMountPath=destination.parent,
        mountValidator=lambda candidate: True,
    )


def _splitJournal(
    path: Path | str, keyProvider: _StaticKeyProvider | None = None
) -> EncryptedJournal:
    return EncryptedJournal(
        path=path,
        keyProvider=keyProvider if keyProvider is not None else _StaticKeyProvider(),
        primaryKeyId=TRAINING_DATA_KEY_ID,
    )


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(64 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _sha256Bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _bodyForBucket(base: bytes, bucket: int) -> bytes:
    for suffix in range(10_000):
        candidate = base + f" [{suffix}]".encode()
        if int(_sha256Bytes(candidate), 16) % 100 == bucket:
            return candidate
    raise RuntimeError("test could not construct requested hash bucket")


def _createCorpusFixture(path: Path) -> None:
    database = sqlite3.connect(path)
    database.executescript(
        """
        CREATE TABLE source_files (
          id INTEGER PRIMARY KEY,
          harness TEXT NOT NULL,
          status TEXT NOT NULL
        );
        CREATE TABLE sessions (
          id INTEGER PRIMARY KEY,
          source_file_id INTEGER NOT NULL,
          started_at_utc TEXT,
          is_sidechain INTEGER NOT NULL,
          meta_json TEXT
        );
        CREATE TABLE turns (
          id INTEGER PRIMARY KEY,
          session_id INTEGER NOT NULL,
          source_file_id INTEGER NOT NULL,
          author_class TEXT NOT NULL,
          content_sha256 TEXT,
          ts_utc TEXT,
          meta_json TEXT
        );
        CREATE TABLE user_prompts (
          turn_id INTEGER PRIMARY KEY,
          text BLOB NOT NULL,
          byte_len INTEGER NOT NULL,
          has_image INTEGER NOT NULL
        );
        CREATE TABLE nonvoice (turn_id INTEGER PRIMARY KEY);
        CREATE VIEW v_golden_nonvoice AS SELECT turn_id FROM nonvoice;
        """
    )
    database.executemany(
        "INSERT INTO source_files(id, harness, status) VALUES(?, ?, ?)",
        [(1, "codex", "ingested"), (2, "claude", "failed")],
    )
    database.executemany(
        """
        INSERT INTO sessions(
          id, source_file_id, started_at_utc, is_sidechain, meta_json
        ) VALUES(?, ?, ?, ?, ?)
        """,
        [
            (1, 1, "2026-01-01T00:00:00+00:00", 0, "{}"),
            (2, 1, "2026-01-02T00:00:00+00:00", 0, "{}"),
            (3, 1, "2026-01-03T00:00:00+00:00", 1, "{}"),
            (4, 2, "2026-01-04T00:00:00+00:00", 0, "{}"),
        ],
    )

    duplicateText = b"eligible duplicate"
    rows = [
        # The earlier duplicate is filtered as an image. The later row must survive.
        (1, 1, 1, "human", _sha256Bytes(duplicateText), "{}", duplicateText, 1),
        (2, 2, 1, "human", _sha256Bytes(duplicateText), "{}", duplicateText, 0),
        # A later eligible duplicate must be removed after structural filtering.
        (3, 2, 1, "human", _sha256Bytes(duplicateText), "{}", duplicateText, 0),
        (4, 3, 1, "human", _sha256Bytes(b"sidechain"), "{}", b"sidechain", 0),
        (5, 4, 2, "human", _sha256Bytes(b"failed source"), "{}", b"failed source", 0),
        (6, 2, 1, "human_via_relay", _sha256Bytes(b"relay"), "{}", b"relay", 0),
        (7, 2, 1, "human", _sha256Bytes(b"nonvoice"), "{}", b"nonvoice", 0),
    ]
    for (
        turnId,
        sessionId,
        sourceId,
        authorClass,
        contentHash,
        meta,
        text,
        image,
    ) in rows:
        database.execute(
            """
            INSERT INTO turns(
              id, session_id, source_file_id, author_class,
              content_sha256, ts_utc, meta_json
            ) VALUES(?, ?, ?, ?, ?, '2026-01-01T00:00:00+00:00', ?)
            """,
            (turnId, sessionId, sourceId, authorClass, contentHash, meta),
        )
        database.execute(
            """
            INSERT INTO user_prompts(turn_id, text, byte_len, has_image)
            VALUES(?, ?, ?, ?)
            """,
            (turnId, text, len(text), image),
        )
    database.execute("INSERT INTO nonvoice(turn_id) VALUES(7)")
    database.commit()
    database.close()


def _insertPrompt(
    database: sqlite3.Connection,
    *,
    turnId: int,
    sessionId: int,
    sourceId: int,
    authorClass: str,
    contentHash: str,
    text: bytes,
    turnMeta: str = "{}",
    hasImage: int = 0,
) -> None:
    database.execute(
        """
        INSERT INTO turns(
          id, session_id, source_file_id, author_class,
          content_sha256, ts_utc, meta_json
        ) VALUES(?, ?, ?, ?, ?, '2026-01-01T00:00:00+00:00', ?)
        """,
        (turnId, sessionId, sourceId, authorClass, contentHash, turnMeta),
    )
    database.execute(
        """
        INSERT INTO user_prompts(turn_id, text, byte_len, has_image)
        VALUES(?, ?, ?, ?)
        """,
        (turnId, text, len(text), hasImage),
    )


def _createBuildFixture(path: Path) -> dict[str, bytes]:
    database = sqlite3.connect(path)
    database.executescript(
        """
        CREATE TABLE source_files (
          id INTEGER PRIMARY KEY,
          harness TEXT NOT NULL,
          status TEXT NOT NULL
        );
        CREATE TABLE sessions (
          id INTEGER PRIMARY KEY,
          source_file_id INTEGER NOT NULL,
          started_at_utc TEXT,
          is_sidechain INTEGER NOT NULL,
          meta_json TEXT
        );
        CREATE TABLE turns (
          id INTEGER PRIMARY KEY,
          session_id INTEGER NOT NULL,
          source_file_id INTEGER NOT NULL,
          author_class TEXT NOT NULL,
          content_sha256 TEXT,
          ts_utc TEXT,
          meta_json TEXT
        );
        CREATE TABLE user_prompts (
          turn_id INTEGER PRIMARY KEY,
          text BLOB NOT NULL,
          byte_len INTEGER NOT NULL,
          has_image INTEGER NOT NULL
        );
        CREATE TABLE nonvoice (turn_id INTEGER PRIMARY KEY);
        CREATE VIEW v_golden_nonvoice AS SELECT turn_id FROM nonvoice;
        """
    )
    database.executemany(
        "INSERT INTO source_files(id, harness, status) VALUES(?, ?, ?)",
        [(1, "codex", "ingested"), (2, "claude", "failed")],
    )
    database.executemany(
        """
        INSERT INTO sessions(
          id, source_file_id, started_at_utc, is_sidechain, meta_json
        ) VALUES(?, ?, ?, ?, ?)
        """,
        [
            (1, 1, "2026-01-01T00:00:00+00:00", 0, "{}"),
            (2, 1, "2026-01-02T00:00:00+00:00", 1, "{}"),
            (3, 1, "2026-01-03T00:00:00+00:00", 0, '{"child": 1}'),
            (4, 1, "2026-01-04T00:00:00+00:00", 0, '{"automation": 1}'),
            (5, 2, "2026-01-05T00:00:00+00:00", 0, "{}"),
        ],
    )
    content = {
        "preference": _bodyForBucket(b"I prefer compact technical explanations.", 1),
        "redacted": _bodyForBucket(
            b"Never include sk-proj-AAAAAAAAAAAAAAAAAAAAAAAA in a record.", 90
        ),
        "correction": _bodyForBucket(b"Correction: use the local service.", 95),
        "ignored": _bodyForBucket(b"Can you inspect the configuration?", 2),
        "quarantined": _bodyForBucket(
            b"api_key=ABCDEFGHIJKLMNOPQRSTUVWXYZabcdef1234567890", 3
        ),
    }
    candidates = [
        (1, _sha256Bytes(content["preference"]), content["preference"]),
        (2, _sha256Bytes(content["redacted"]), content["redacted"]),
        (3, _sha256Bytes(content["correction"]), content["correction"]),
        (4, _sha256Bytes(content["ignored"]), content["ignored"]),
        (5, _sha256Bytes(content["quarantined"]), content["quarantined"]),
    ]
    for turnId, contentHash, text in candidates:
        _insertPrompt(
            database,
            turnId=turnId,
            sessionId=1,
            sourceId=1,
            authorClass="human",
            contentHash=contentHash,
            text=text,
        )

    excluded = [
        (10, 2, 1, "human", _sha256Bytes(b"sidechain"), b"sidechain", "{}", 0),
        (11, 3, 1, "human", _sha256Bytes(b"child"), b"child", "{}", 0),
        (12, 4, 1, "human", _sha256Bytes(b"automation"), b"automation", "{}", 0),
        (13, 5, 2, "human", _sha256Bytes(b"failed source"), b"failed source", "{}", 0),
        (14, 1, 1, "human", _sha256Bytes(b"image"), b"image", "{}", 1),
        (15, 1, 1, "subagent", _sha256Bytes(b"subagent"), b"subagent", "{}", 0),
        (
            16,
            1,
            1,
            "human",
            _sha256Bytes(b"replayed"),
            b"replayed",
            '{"replayed": 1}',
            0,
        ),
        (
            17,
            1,
            1,
            "human",
            _sha256Bytes(b"fork context"),
            b"fork context",
            '{"fork_context": 1}',
            0,
        ),
        (18, 1, 1, "human", _sha256Bytes(b"nonvoice"), b"nonvoice", "{}", 0),
    ]
    for values in excluded:
        _insertPrompt(
            database,
            turnId=values[0],
            sessionId=values[1],
            sourceId=values[2],
            authorClass=values[3],
            contentHash=values[4],
            text=values[5],
            turnMeta=values[6],
            hasImage=values[7],
        )
    database.execute("INSERT INTO nonvoice(turn_id) VALUES(18)")
    database.commit()
    database.close()
    return content


def _createBatchFixture(path: Path, *, exampleCount: int) -> list[bytes]:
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
        INSERT INTO sessions VALUES(
          1, 1, '2026-01-01T00:00:00+00:00', 0, '{}'
        );
        """
    )
    texts = [
        _bodyForBucket(f"batch example {index:03d}".encode(), index % 90)
        for index in range(exampleCount)
    ]
    for index, text in enumerate(texts, 1):
        _insertPrompt(
            database,
            turnId=index,
            sessionId=1,
            sourceId=1,
            authorClass="human",
            contentHash=_sha256Bytes(text),
            text=text,
        )
    database.commit()
    database.close()
    return texts


class TrainingDataCountTests(unittest.TestCase):
    def test_source_descriptor_closes_when_post_open_stat_fails(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "source.db"
            path.write_bytes(b"fixture")
            realOpen = os.open
            realClose = os.close
            opened: list[int] = []

            def trackedOpen(*args: object, **kwargs: object) -> int:
                descriptor = realOpen(*args, **kwargs)
                opened.append(descriptor)
                return descriptor

            with (
                mock.patch.object(
                    trainingDataModule.os,
                    "open",
                    side_effect=trackedOpen,
                ),
                mock.patch.object(
                    trainingDataModule.os,
                    "fstat",
                    side_effect=OSError("injected fstat failure"),
                ),
                mock.patch.object(
                    trainingDataModule.os,
                    "close",
                    wraps=realClose,
                ) as close,
                self.assertRaises(RuntimeError),
            ):
                trainingDataModule._openRegularReadOnly(path)

            self.assertEqual(len(opened), 1)
            close.assert_called_once_with(opened[0])
            with self.assertRaises(OSError):
                os.fstat(opened[0])

    def test_descriptor_hash_rejects_limit_plus_one_and_file_growth(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bounded.db"
            path.write_bytes(b"12345678")

            with self.assertRaises(RuntimeError):
                trainingDataModule._sha256RegularFile(path, maxBytes=7)

            realRead = trainingDataModule.os.read
            grew = False

            def readThenGrow(descriptor: int, byteCount: int) -> bytes:
                nonlocal grew
                chunk = realRead(descriptor, byteCount)
                if chunk and not grew:
                    with path.open("ab") as target:
                        target.write(b"9")
                    grew = True
                return chunk

            with (
                mock.patch.object(
                    trainingDataModule.os,
                    "read",
                    side_effect=readThenGrow,
                ),
                self.assertRaises(RuntimeError),
            ):
                trainingDataModule._sha256RegularFile(path, maxBytes=32)

    def test_source_database_symlink_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            databasePath = root / "corpus.db"
            _createCorpusFixture(databasePath)
            linkedPath = root / "linked.db"
            linkedPath.symlink_to(databasePath)

            with self.assertRaises(RuntimeError):
                countTrainingDataCandidates(linkedPath)

    def test_metadata_count_uses_verified_immutable_query_only_filter_first_sql(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as directory:
            databasePath = Path(directory) / "corpus.db"
            _createCorpusFixture(databasePath)
            beforeHash = _sha256(databasePath)
            tracedSql: list[str] = []
            realConnect = sqlite3.connect

            def tracedConnect(*args: object, **kwargs: object) -> sqlite3.Connection:
                connection = realConnect(*args, **kwargs)
                connection.set_trace_callback(tracedSql.append)
                return connection

            with mock.patch(
                "memoryOs.trainingData.sqlite3.connect", side_effect=tracedConnect
            ) as connect:
                count = countTrainingDataCandidates(databasePath)

            self.assertEqual(count, 1)
            connectionTarget = connect.call_args.args[0]
            self.assertIn("mode=ro", connectionTarget)
            self.assertIn("immutable=1", connectionTarget)
            self.assertTrue(connect.call_args.kwargs["uri"])
            self.assertIn("PRAGMA query_only=ON", tracedSql)
            self.assertIn("PRAGMA query_only", tracedSql)
            candidateQueries = [sql for sql in tracedSql if "WITH filtered AS" in sql]
            self.assertEqual(len(candidateQueries), 1)
            self.assertNotIn("up.text", candidateQueries[0])
            self.assertNotIn("fts", candidateQueries[0].lower())
            self.assertLess(
                candidateQueries[0].index("ROW_NUMBER()"),
                candidateQueries[0].index("WHERE rn = 1"),
            )
            self.assertEqual(_sha256(databasePath), beforeHash)
            self.assertFalse(Path(f"{databasePath}-wal").exists())
            self.assertFalse(Path(f"{databasePath}-shm").exists())

    def test_metadata_manifest_is_content_free_and_never_selects_text(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            databasePath = Path(directory) / "corpus.db"
            _createCorpusFixture(databasePath)
            tracedSql: list[str] = []
            realConnect = sqlite3.connect

            def tracedConnect(*args: object, **kwargs: object) -> sqlite3.Connection:
                connection = realConnect(*args, **kwargs)
                connection.set_trace_callback(tracedSql.append)
                return connection

            with mock.patch(
                "memoryOs.trainingData.sqlite3.connect", side_effect=tracedConnect
            ):
                manifest = inspectTrainingData(databasePath)

            self.assertEqual(manifest.candidateCount, 1)
            self.assertRegex(manifest.snapshotDatabaseSha256, r"^[0-9a-f]{64}$")
            self.assertGreater(manifest.snapshotDatabaseSizeBytes, 0)
            self.assertEqual(
                manifest.sourceDatabaseSizeBytes, databasePath.stat().st_size
            )
            candidateQueries = [sql for sql in tracedSql if "WITH filtered AS" in sql]
            self.assertEqual(len(candidateQueries), 1)
            self.assertNotIn("up.text", candidateQueries[0])
            manifestJson = json.dumps(manifest.toDict(), sort_keys=True)
            self.assertNotIn("eligible duplicate", manifestJson)


class TrainingDataKeyArchitectureTests(unittest.TestCase):
    def test_split_envelopes_carry_the_training_data_key_id(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            databasePath = root / "corpus.db"
            _createBatchFixture(databasePath, exampleCount=1)

            receipt = prepareTrainingData(
                databasePath, root / "output", _StaticKeyProvider()
            )

            trainPath = Path(receipt.outputPaths["train"])
            envelopes = [
                json.loads(line) for line in trainPath.read_text().splitlines()
            ]
            self.assertTrue(envelopes)
            for envelope in envelopes:
                self.assertEqual(envelope["version"], 2)
                self.assertEqual(envelope["keyId"], TRAINING_DATA_KEY_ID)

            journalReader = EncryptedJournal(
                path=trainPath, keyProvider=_StaticKeyProvider()
            )
            with self.assertRaises(JournalAuthenticationError):
                journalReader.get("split:train:manifest")

            splitReader = _splitJournal(trainPath)
            self.assertIsNotNone(splitReader.get("split:train:manifest"))

    def test_cli_default_keychain_service_is_the_training_data_service(self) -> None:
        args = prepareTrainingDataCli._parser().parse_args(["corpus.db", "out"])
        self.assertEqual(args.keychain_service, "com.memoryos.trainingData")

    def test_split_manifests_mark_labels_as_policy_proposals(self) -> None:
        # The P3 decision: deterministic policy may propose labels but never
        # assigns final ones. Every built manifest says so in authenticated
        # metadata, and the training runner refuses proposal-labeled splits.
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            databasePath = root / "corpus.db"
            _createBatchFixture(databasePath, exampleCount=1)

            receipt = prepareTrainingData(
                databasePath, root / "output", _StaticKeyProvider()
            )

            for split, outputPath in receipt.outputPaths.items():
                manifest = _splitJournal(outputPath).get(f"split:{split}:manifest")
                self.assertIsNotNone(manifest)
                assert manifest is not None
                self.assertEqual(manifest["labelSource"], LABEL_SOURCE_POLICY_PROPOSAL)
                self.assertIsNone(manifest["adjudicationVersion"])
                self.assertIsNone(manifest["reviewerDecision"])
                self.assertIs(manifest["historicalOnly"], False)


class TrainingDataBuildTests(unittest.TestCase):
    def test_zero_wal_snapshot_matches_source_hash_without_source_mutation(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            databasePath = root / "corpus.db"
            _createBatchFixture(databasePath, exampleCount=1)
            walPath = Path(f"{databasePath}-wal")
            walPath.write_bytes(b"")
            beforeBytes = databasePath.read_bytes()

            receipt = prepareTrainingData(
                databasePath, root / "output", _StaticKeyProvider()
            )

            self.assertEqual(databasePath.read_bytes(), beforeBytes)
            self.assertEqual(walPath.read_bytes(), b"")
            self.assertEqual(
                receipt.snapshotDatabaseSha256,
                hashlib.sha256(beforeBytes).hexdigest(),
            )
            self.assertEqual(receipt.snapshotDatabaseSizeBytes, len(beforeBytes))

    def test_checkpointed_real_wal_database_with_zero_or_absent_wal_succeeds(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            databasePath = root / "corpus.db"
            _createBatchFixture(databasePath, exampleCount=1)
            database = sqlite3.connect(databasePath)
            journalMode = database.execute("PRAGMA journal_mode=WAL").fetchone()[0]
            database.execute("CREATE TABLE wal_probe (id INTEGER PRIMARY KEY)")
            database.execute("INSERT INTO wal_probe(id) VALUES(1)")
            database.commit()
            checkpoint = database.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()
            database.close()
            walPath = Path(f"{databasePath}-wal")

            self.assertEqual(journalMode, "wal")
            self.assertEqual(checkpoint[0], 0)
            self.assertTrue(not walPath.exists() or walPath.stat().st_size == 0)

            receipt = prepareTrainingData(
                databasePath, root / "output", _StaticKeyProvider()
            )

            self.assertEqual(receipt.candidateCount, 1)
            self.assertTrue(not walPath.exists() or walPath.stat().st_size == 0)

    def test_nonzero_source_wal_is_rejected_before_snapshot_copy(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            databasePath = root / "corpus.db"
            _createBatchFixture(databasePath, exampleCount=1)
            Path(f"{databasePath}-wal").write_bytes(b"nonzero-wal")
            destination = root / "output"

            with self.assertRaises(RuntimeError):
                prepareTrainingData(
                    databasePath,
                    destination,
                    _StaticKeyProvider(),
                )

            self.assertEqual(list(destination.glob("*.jsonl")), [])

    def test_hot_source_rollback_journal_is_rejected_before_snapshot_copy(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            databasePath = root / "corpus.db"
            _createBatchFixture(databasePath, exampleCount=1)
            Path(f"{databasePath}-journal").write_bytes(b"hot-rollback-journal")
            destination = root / "output"

            with self.assertRaises(trainingDataModule.TrainingDataStorageError):
                prepareTrainingData(
                    databasePath,
                    destination,
                    _StaticKeyProvider(),
                )

            self.assertEqual(list(destination.glob("*.jsonl")), [])

    def test_zero_byte_rollback_journal_and_symlink_journal_are_handled(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            databasePath = root / "corpus.db"
            _createBatchFixture(databasePath, exampleCount=1)
            journalSidecar = Path(f"{databasePath}-journal")
            journalSidecar.write_bytes(b"")

            receipt = prepareTrainingData(
                databasePath, root / "output", _StaticKeyProvider()
            )
            self.assertEqual(sum(receipt.splitCounts.values()), 1)

            journalSidecar.unlink()
            target = root / "elsewhere-journal"
            target.write_bytes(b"")
            journalSidecar.symlink_to(target)
            with self.assertRaises(trainingDataModule.TrainingDataStorageError):
                prepareTrainingData(
                    databasePath,
                    root / "output-two",
                    _StaticKeyProvider(),
                )

    def test_in_place_source_mutation_during_copy_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            databasePath = root / "corpus.db"
            _createBatchFixture(databasePath, exampleCount=1)
            destination = root / "output"
            realCopy = trainingDataModule._copyDescriptorToSnapshot
            realRead = trainingDataModule.os.read
            mutated = False

            def mutatingCopy(
                sourceDescriptor: int,
                snapshotDescriptor: int,
                *,
                expectedBytes: int,
            ) -> None:
                nonlocal mutated

                def mutateAfterRead(descriptor: int, byteCount: int) -> bytes:
                    nonlocal mutated
                    chunk = realRead(descriptor, byteCount)
                    if descriptor == sourceDescriptor and chunk and not mutated:
                        with databasePath.open("r+b") as source:
                            source.seek(-1, os.SEEK_END)
                            finalByte = source.read(1)
                            source.seek(-1, os.SEEK_END)
                            source.write(bytes([finalByte[0] ^ 1]))
                            source.flush()
                            os.fsync(source.fileno())
                        mutated = True
                    return chunk

                with mock.patch.object(
                    trainingDataModule.os,
                    "read",
                    side_effect=mutateAfterRead,
                ):
                    realCopy(
                        sourceDescriptor,
                        snapshotDescriptor,
                        expectedBytes=expectedBytes,
                    )

            with (
                mock.patch.object(
                    trainingDataModule,
                    "_copyDescriptorToSnapshot",
                    side_effect=mutatingCopy,
                ),
                self.assertRaises(RuntimeError),
            ):
                prepareTrainingData(
                    databasePath,
                    destination,
                    _StaticKeyProvider(),
                )

            self.assertTrue(mutated)
            self.assertEqual(list(destination.glob("*.jsonl")), [])

    def test_snapshot_copy_completes_partial_writes(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            databasePath = root / "corpus.db"
            _createBatchFixture(databasePath, exampleCount=1)
            realWrite = trainingDataModule.os.write

            def partialWrite(descriptor: int, data: bytes) -> int:
                return realWrite(descriptor, data[: max(1, len(data) // 2)])

            with mock.patch.object(
                trainingDataModule.os,
                "write",
                side_effect=partialWrite,
            ):
                receipt = prepareTrainingData(
                    databasePath, root / "output", _StaticKeyProvider()
                )

            self.assertEqual(
                receipt.snapshotDatabaseSha256,
                _sha256(databasePath),
            )

    def test_content_hash_mismatch_fails_before_any_journal_write(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            databasePath = root / "corpus.db"
            _createBatchFixture(databasePath, exampleCount=1)
            database = sqlite3.connect(databasePath)
            database.execute(
                "UPDATE turns SET content_sha256 = ? WHERE id = 1",
                ("0" * 64,),
            )
            database.commit()
            database.close()
            destination = root / "output"

            with self.assertRaises(RuntimeError):
                prepareTrainingData(
                    databasePath,
                    destination,
                    _StaticKeyProvider(),
                )

            self.assertEqual(list(destination.glob("*.jsonl")), [])

    def test_batch_record_limit_fails_before_publication(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            databasePath = root / "corpus.db"
            _createBatchFixture(databasePath, exampleCount=2)
            destination = root / "output"

            with (
                mock.patch.object(trainingDataModule, "BATCH_MAX_EXAMPLES", 1),
                mock.patch.object(
                    trainingDataModule,
                    "MAX_BATCH_RECORDS_PER_SPLIT",
                    1,
                    create=True,
                ),
                self.assertRaises(RuntimeError),
            ):
                prepareTrainingData(
                    databasePath,
                    destination,
                    _StaticKeyProvider(),
                )

            self.assertEqual(list(destination.glob("*.jsonl")), [])

    def test_candidate_and_total_plaintext_caps_fail_before_publication(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            databasePath = root / "corpus.db"
            _createBatchFixture(databasePath, exampleCount=2)

            for limitName, limitValue in (
                ("MAX_CANDIDATES", 1),
                ("MAX_TOTAL_EXAMPLE_BYTES", 1),
            ):
                destination = root / limitName
                with (
                    self.subTest(limitName=limitName),
                    mock.patch.object(trainingDataModule, limitName, limitValue),
                    self.assertRaises(RuntimeError),
                ):
                    prepareTrainingData(
                        databasePath,
                        destination,
                        _StaticKeyProvider(),
                    )
                self.assertEqual(list(destination.glob("*.jsonl")), [])

    def test_destination_requires_an_explicit_approved_mounted_root(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            databasePath = root / "corpus.db"
            _createBatchFixture(databasePath, exampleCount=1)

            with self.assertRaises(RuntimeError):
                _productionPrepareTrainingData(
                    databasePath,
                    root / "outside-external",
                    _StaticKeyProvider(),
                )

    def test_receipt_fingerprints_snapshot_and_original_source_identity(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            databasePath = root / "corpus.db"
            _createBatchFixture(databasePath, exampleCount=1)
            sourceStat = databasePath.stat()

            receipt = prepareTrainingData(
                databasePath, root / "output", _StaticKeyProvider()
            )

            payload = receipt.toDict()
            self.assertIn("snapshotDatabaseSha256", payload)
            self.assertIn("snapshotDatabaseSizeBytes", payload)
            self.assertEqual(payload["sourceDatabaseDevice"], sourceStat.st_dev)
            self.assertEqual(payload["sourceDatabaseInode"], sourceStat.st_ino)
            self.assertEqual(payload["sourceDatabaseMtimeNs"], sourceStat.st_mtime_ns)
            self.assertEqual(payload["sourceDatabaseSizeBytes"], sourceStat.st_size)

    def test_receipt_uses_source_stat_verified_with_copied_bytes(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            databasePath = root / "corpus.db"
            _createBatchFixture(databasePath, exampleCount=1)
            initialMtimeNs = databasePath.stat().st_mtime_ns
            verifiedMtimeNs = initialMtimeNs + 2_000_000_000
            realBackup = trainingDataModule._backupSourceDatabase

            def touchThenCopy(
                sourcePath: Path,
                sourceDescriptor: int,
                snapshotPath: Path,
            ) -> object:
                os.utime(sourcePath, ns=(verifiedMtimeNs, verifiedMtimeNs))
                return realBackup(sourcePath, sourceDescriptor, snapshotPath)

            with mock.patch.object(
                trainingDataModule,
                "_backupSourceDatabase",
                side_effect=touchThenCopy,
            ):
                receipt = prepareTrainingData(
                    databasePath, root / "output", _StaticKeyProvider()
                )

            self.assertNotEqual(initialMtimeNs, verifiedMtimeNs)
            self.assertEqual(databasePath.stat().st_mtime_ns, verifiedMtimeNs)
            self.assertEqual(receipt.sourceDatabaseMtimeNs, verifiedMtimeNs)

    def test_concurrent_source_change_cannot_mix_snapshot_rows(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            databasePath = root / "corpus.db"
            originalTexts = _createBatchFixture(databasePath, exampleCount=1)
            backupComplete = threading.Event()
            sourceChanged = threading.Event()
            realBackup = trainingDataModule._backupSourceDatabase

            def coordinatedBackup(
                sourcePath: Path,
                sourceDescriptor: int,
                snapshotPath: Path,
            ) -> object:
                verifiedSource = realBackup(
                    sourcePath,
                    sourceDescriptor,
                    snapshotPath,
                )
                backupComplete.set()
                if not sourceChanged.wait(5):
                    raise RuntimeError("writer did not update the source fixture")
                return verifiedSource

            def changeSource() -> None:
                if not backupComplete.wait(5):
                    return
                changedText = b"concurrent source replacement"
                database = sqlite3.connect(databasePath)
                database.execute(
                    "UPDATE user_prompts SET text = ?, byte_len = ? WHERE turn_id = 1",
                    (changedText, len(changedText)),
                )
                database.commit()
                database.close()
                sourceChanged.set()

            writer = threading.Thread(target=changeSource)
            writer.start()
            try:
                with mock.patch.object(
                    trainingDataModule,
                    "_backupSourceDatabase",
                    side_effect=coordinatedBackup,
                ):
                    receipt = prepareTrainingData(
                        databasePath, root / "output", _StaticKeyProvider()
                    )
            finally:
                writer.join(5)

            self.assertFalse(writer.is_alive())
            journal = _splitJournal(receipt.outputPaths["train"])
            manifest = journal.get("split:train:manifest")
            self.assertIsNotNone(manifest)
            assert manifest is not None
            batch = journal.get(manifest["batchIds"][0])
            self.assertIsNotNone(batch)
            assert batch is not None
            self.assertEqual(
                batch["examples"][0]["messages"][1]["content"],
                originalTexts[0].decode(),
            )
            source = sqlite3.connect(databasePath)
            try:
                currentText = source.execute(
                    "SELECT text FROM user_prompts WHERE turn_id = 1"
                ).fetchone()[0]
            finally:
                source.close()
            self.assertEqual(currentText, b"concurrent source replacement")

    def test_path_replacement_cannot_redirect_descriptor_bound_backup(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            databasePath = root / "corpus.db"
            originalTexts = _createBatchFixture(databasePath, exampleCount=1)
            replacementPath = root / "replacement.db"
            _createBatchFixture(replacementPath, exampleCount=1)
            replacementText = _bodyForBucket(b"replacement database body", 4)
            replacement = sqlite3.connect(replacementPath)
            replacement.execute(
                "UPDATE user_prompts SET text = ?, byte_len = ? WHERE turn_id = 1",
                (replacementText, len(replacementText)),
            )
            replacement.execute(
                "UPDATE turns SET content_sha256 = ? WHERE id = 1",
                (_sha256Bytes(replacementText),),
            )
            replacement.commit()
            replacement.close()
            originalInode = databasePath.stat().st_ino
            heldOriginal = root / "held-original.db"
            realCopy = trainingDataModule._copyDescriptorToSnapshot
            swapped = False

            def swapPathDuringDescriptorCopy(
                sourceDescriptor: int,
                snapshotDescriptor: int,
                *,
                expectedBytes: int,
            ) -> None:
                nonlocal swapped
                swapped = True
                databasePath.rename(heldOriginal)
                replacementPath.rename(databasePath)
                try:
                    realCopy(
                        sourceDescriptor,
                        snapshotDescriptor,
                        expectedBytes=expectedBytes,
                    )
                finally:
                    databasePath.rename(replacementPath)
                    heldOriginal.rename(databasePath)

            with mock.patch.object(
                trainingDataModule,
                "_copyDescriptorToSnapshot",
                side_effect=swapPathDuringDescriptorCopy,
            ):
                receipt = prepareTrainingData(
                    databasePath, root / "output", _StaticKeyProvider()
                )

            self.assertTrue(swapped)
            self.assertEqual(databasePath.stat().st_ino, originalInode)
            self.assertEqual(receipt.sourceDatabaseInode, originalInode)
            journal = _splitJournal(receipt.outputPaths["train"])
            manifest = journal.get("split:train:manifest")
            self.assertIsNotNone(manifest)
            assert manifest is not None
            batch = journal.get(manifest["batchIds"][0])
            self.assertIsNotNone(batch)
            assert batch is not None
            copiedText = batch["examples"][0]["messages"][1]["content"]
            self.assertEqual(copiedText, originalTexts[0].decode())
            self.assertNotEqual(copiedText, replacementText.decode())

    def test_build_filters_labels_splits_and_encrypts_only_structural_candidates(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            databasePath = root / "corpus.db"
            destination = root / "output"
            content = _createBuildFixture(databasePath)
            beforeHash = _sha256(databasePath)
            stdout = io.StringIO()
            stderr = io.StringIO()

            with redirect_stdout(stdout), redirect_stderr(stderr):
                receipt = prepareTrainingData(
                    databasePath,
                    destination,
                    _StaticKeyProvider(),
                )

            self.assertEqual(receipt.candidateCount, 5)
            self.assertEqual(receipt.acceptedCount, 3)
            self.assertEqual(receipt.redactedCount, 1)
            self.assertEqual(receipt.quarantinedCount, 1)
            self.assertEqual(receipt.oversizedCount, 0)
            self.assertEqual(receipt.splitCounts, {"train": 2, "valid": 1, "test": 1})
            self.assertEqual(stdout.getvalue(), "")
            self.assertEqual(stderr.getvalue(), "")
            self.assertEqual(_sha256(databasePath), beforeHash)

            examples: dict[str, list[dict[str, object]]] = {}
            for split, outputPath in receipt.outputPaths.items():
                path = Path(outputPath)
                self.assertTrue(path.is_file())
                outputBytes = path.read_bytes()
                for rawText in content.values():
                    self.assertNotIn(rawText, outputBytes)
                journal = _splitJournal(path)
                manifest = journal.get(f"split:{split}:manifest")
                self.assertIsNotNone(manifest)
                assert manifest is not None
                splitExamples: list[dict[str, object]] = []
                for batchId in manifest["batchIds"]:
                    batch = journal.get(batchId)
                    self.assertIsNotNone(batch)
                    assert batch is not None
                    splitExamples.extend(batch["examples"])
                examples[split] = splitExamples

            self.assertEqual(
                [len(examples[name]) for name in ("train", "valid", "test")], [2, 1, 1]
            )
            allExamples = examples["train"] + examples["valid"] + examples["test"]
            self.assertTrue(
                all(
                    example["messages"][0]["content"] == SYSTEM_INSTRUCTION
                    for example in allExamples
                )
            )
            targets = [
                json.loads(example["messages"][2]["content"]) for example in allExamples
            ]
            userTexts = [example["messages"][1]["content"] for example in allExamples]
            self.assertTrue(
                any("[REDACTED:OPENAI_API_KEY]" in text for text in userTexts)
            )
            self.assertTrue(all("sk-proj-" not in text for text in userTexts))
            self.assertEqual(
                {tuple(target.keys()) for target in targets},
                {("action", "bank", "class")},
            )
            self.assertIn(
                {"action": "remember", "bank": "doctrine", "class": "preference"},
                targets,
            )
            self.assertIn(
                {"action": "remember", "bank": "doctrine", "class": "rule"},
                targets,
            )
            self.assertIn(
                {"action": "remember", "bank": "experiences", "class": "correction"},
                targets,
            )
            self.assertIn(
                {"action": "ignore", "bank": None, "class": None},
                targets,
            )
            for example, target in zip(allExamples, targets, strict=True):
                userText = example["messages"][1]["content"]
                self.assertNotIn(userText, json.dumps(target, sort_keys=True))
            serializedReceipt = json.dumps(receipt.toDict(), sort_keys=True)
            for rawText in content.values():
                self.assertNotIn(rawText.decode("utf-8"), serializedReceipt)
            self.assertEqual(
                set(receipt.toDict()),
                {
                    "acceptedCount",
                    "candidateCount",
                    "filterVersion",
                    "outputPaths",
                    "outputSha256",
                    "oversizedCount",
                    "policyVersion",
                    "quarantinedCount",
                    "redactedCount",
                    "snapshotDatabaseSha256",
                    "snapshotDatabaseSizeBytes",
                    "sourceDatabaseDevice",
                    "sourceDatabaseInode",
                    "sourceDatabaseMtimeNs",
                    "sourceDatabaseSizeBytes",
                    "splitCounts",
                    "sqlVersion",
                },
            )
            self.assertEqual(
                receipt.outputSha256,
                {
                    split: _sha256(Path(path))
                    for split, path in receipt.outputPaths.items()
                },
            )

    def test_batches_are_bounded_deterministic_complete_and_resume_idempotently(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            databasePath = root / "corpus.db"
            texts = _createBatchFixture(
                databasePath, exampleCount=BATCH_MAX_EXAMPLES + 1
            )
            first = prepareTrainingData(
                databasePath, root / "first", _StaticKeyProvider()
            )
            second = prepareTrainingData(
                databasePath, root / "second", _StaticKeyProvider()
            )
            trainPath = Path(first.outputPaths["train"])
            beforeResume = trainPath.read_bytes()

            resumed = prepareTrainingData(
                databasePath,
                root / "first",
                _StaticKeyProvider(),
                resume=True,
            )

            self.assertEqual(trainPath.read_bytes(), beforeResume)
            self.assertEqual(first.outputSha256, resumed.outputSha256)
            firstJournal = _splitJournal(trainPath)
            secondJournal = _splitJournal(second.outputPaths["train"])
            firstManifest = firstJournal.get("split:train:manifest")
            secondManifest = secondJournal.get("split:train:manifest")
            self.assertIsNotNone(firstManifest)
            self.assertIsNotNone(secondManifest)
            assert firstManifest is not None and secondManifest is not None
            self.assertEqual(firstManifest["batchIds"], secondManifest["batchIds"])
            self.assertEqual(len(firstManifest["batchIds"]), 2)

            recoveredTexts: list[str] = []
            for batchIndex, batchId in enumerate(firstManifest["batchIds"]):
                self.assertRegex(
                    batchId,
                    rf"^split:train:{batchIndex:06d}:[0-9a-f]{{64}}$",
                )
                batch = firstJournal.get(batchId)
                self.assertIsNotNone(batch)
                assert batch is not None
                self.assertLessEqual(len(batch["examples"]), BATCH_MAX_EXAMPLES)
                serialized = json.dumps(
                    batch,
                    ensure_ascii=False,
                    separators=(",", ":"),
                    sort_keys=True,
                ).encode("utf-8")
                self.assertLessEqual(len(serialized), BATCH_MAX_PLAINTEXT_BYTES)
                recoveredTexts.extend(
                    example["messages"][1]["content"] for example in batch["examples"]
                )
            self.assertEqual(recoveredTexts, [text.decode() for text in texts])
            self.assertEqual(firstManifest["exampleCount"], len(texts))

    def test_oversized_candidate_is_counted_without_entering_output(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            databasePath = root / "corpus.db"
            _createBatchFixture(databasePath, exampleCount=0)
            oversized = b"x" * (MAX_CANDIDATE_TEXT_BYTES + 1)
            database = sqlite3.connect(databasePath)
            _insertPrompt(
                database,
                turnId=1,
                sessionId=1,
                sourceId=1,
                authorClass="human",
                contentHash=_sha256Bytes(oversized),
                text=oversized,
            )
            database.commit()
            database.close()

            receipt = prepareTrainingData(
                databasePath, root / "output", _StaticKeyProvider()
            )

            self.assertEqual(receipt.candidateCount, 1)
            self.assertEqual(receipt.oversizedCount, 1)
            self.assertEqual(receipt.splitCounts, {"train": 0, "valid": 0, "test": 0})
            for path in receipt.outputPaths.values():
                self.assertNotIn(oversized[:64], Path(path).read_bytes())

    def test_actual_blob_length_marks_oversized_without_materializing_body(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            databasePath = root / "corpus.db"
            _createBatchFixture(databasePath, exampleCount=0)
            oversized = b"z" * (MAX_CANDIDATE_TEXT_BYTES + 1)
            database = sqlite3.connect(databasePath)
            _insertPrompt(
                database,
                turnId=1,
                sessionId=1,
                sourceId=1,
                authorClass="human",
                contentHash=_sha256Bytes(oversized),
                text=oversized,
            )
            database.execute("UPDATE user_prompts SET byte_len = 1 WHERE turn_id = 1")
            database.commit()
            database.close()

            with mock.patch.object(
                trainingDataModule,
                "_decodeCandidateText",
                side_effect=AssertionError("oversized body reached Python decoding"),
            ) as decode:
                receipt = prepareTrainingData(
                    databasePath, root / "output", _StaticKeyProvider()
                )

            decode.assert_not_called()
            self.assertEqual(receipt.candidateCount, 1)
            self.assertEqual(receipt.oversizedCount, 1)
            self.assertEqual(receipt.splitCounts, {"train": 0, "valid": 0, "test": 0})

    def test_existing_outputs_require_explicit_resume(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            databasePath = root / "corpus.db"
            _createBatchFixture(databasePath, exampleCount=1)
            destination = root / "output"
            prepareTrainingData(databasePath, destination, _StaticKeyProvider())

            with self.assertRaises(RuntimeError):
                prepareTrainingData(databasePath, destination, _StaticKeyProvider())

    def test_resume_rejects_an_encrypted_journal_with_unexpected_records(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            databasePath = root / "corpus.db"
            _createBatchFixture(databasePath, exampleCount=1)
            destination = root / "output"
            receipt = prepareTrainingData(
                databasePath, destination, _StaticKeyProvider()
            )
            trainJournal = _splitJournal(receipt.outputPaths["train"])
            trainJournal.append({"recordId": "unexpected"})

            with self.assertRaisesRegex(
                RuntimeError, "resumed journal has unexpected records"
            ):
                prepareTrainingData(
                    databasePath,
                    destination,
                    _StaticKeyProvider(),
                    resume=True,
                )

    def test_resume_rejects_changed_source_before_modifying_any_journal(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            databasePath = root / "corpus.db"
            _createBatchFixture(databasePath, exampleCount=2)
            destination = root / "output"
            receipt = prepareTrainingData(
                databasePath, destination, _StaticKeyProvider()
            )
            beforeResume = {
                split: Path(path).read_bytes()
                for split, path in receipt.outputPaths.items()
            }
            changedText = b"changed eligible source row"
            database = sqlite3.connect(databasePath)
            database.execute(
                """
                UPDATE turns
                SET content_sha256 = ?
                WHERE id = 1
                """,
                (_sha256Bytes(changedText),),
            )
            database.execute(
                """
                UPDATE user_prompts
                SET text = ?, byte_len = ?
                WHERE turn_id = 1
                """,
                (changedText, len(changedText)),
            )
            database.commit()
            database.close()

            with self.assertRaises(RuntimeError):
                prepareTrainingData(
                    databasePath,
                    destination,
                    _StaticKeyProvider(),
                    resume=True,
                )

            self.assertEqual(
                {
                    split: Path(path).read_bytes()
                    for split, path in receipt.outputPaths.items()
                },
                beforeResume,
            )

    def test_matching_prefix_resume_appends_only_missing_batch_and_manifest(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            databasePath = root / "corpus.db"
            texts = _createBatchFixture(
                databasePath, exampleCount=BATCH_MAX_EXAMPLES + 1
            )
            destination = root / "output"
            receipt = prepareTrainingData(
                databasePath, destination, _StaticKeyProvider()
            )
            trainPath = Path(receipt.outputPaths["train"])
            completeJournal = _splitJournal(trainPath)
            completeManifest = completeJournal.get("split:train:manifest")
            self.assertIsNotNone(completeManifest)
            assert completeManifest is not None
            expectedBatchIds = completeManifest["batchIds"]
            lines = trainPath.read_bytes().splitlines(keepends=True)
            self.assertEqual(len(lines), 3)
            # An interrupted build leaves a complete shorter journal, because
            # every append rewrites the file atomically. A byte-level prefix of
            # a longer journal fails authentication instead of resuming.
            firstBatch = completeJournal.get(expectedBatchIds[0])
            self.assertIsNotNone(firstBatch)
            assert firstBatch is not None
            trainPath.unlink()
            _splitJournal(trainPath).append(firstBatch)
            unchangedOtherSplits = {
                split: Path(path).read_bytes()
                for split, path in receipt.outputPaths.items()
                if split != "train"
            }
            appendedIds: list[str] = []
            realAppend = EncryptedJournal.append

            def trackedAppend(
                journal: EncryptedJournal, record: dict[str, object]
            ) -> str:
                appendedIds.append(record["recordId"])
                return realAppend(journal, record)

            with mock.patch.object(
                EncryptedJournal,
                "append",
                autospec=True,
                side_effect=trackedAppend,
            ):
                resumed = prepareTrainingData(
                    databasePath,
                    destination,
                    _StaticKeyProvider(),
                    resume=True,
                )

            self.assertEqual(
                appendedIds,
                [expectedBatchIds[1], "split:train:manifest"],
            )
            self.assertEqual(
                {
                    split: Path(resumed.outputPaths[split]).read_bytes()
                    for split in unchangedOtherSplits
                },
                unchangedOtherSplits,
            )
            resumedJournal = _splitJournal(resumed.outputPaths["train"])
            resumedManifest = resumedJournal.get("split:train:manifest")
            self.assertIsNotNone(resumedManifest)
            assert resumedManifest is not None
            recoveredTexts: list[str] = []
            for batchId in resumedManifest["batchIds"]:
                batch = resumedJournal.get(batchId)
                self.assertIsNotNone(batch)
                assert batch is not None
                recoveredTexts.extend(
                    example["messages"][1]["content"] for example in batch["examples"]
                )
            self.assertEqual(recoveredTexts, [text.decode() for text in texts])

    def test_two_builders_hold_one_destination_lock_across_all_preflights(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            databasePath = root / "corpus.db"
            _createBatchFixture(databasePath, exampleCount=2)
            destination = root / "output"
            firstEnteredPreflight = threading.Event()
            releaseFirst = threading.Event()
            secondEnteredPreflight = threading.Event()
            errors: list[BaseException] = []
            realPreflight = trainingDataModule._preflightJournal

            def coordinatedPreflight(**kwargs: object) -> int:
                if threading.current_thread().name == "first-builder":
                    if not firstEnteredPreflight.is_set():
                        firstEnteredPreflight.set()
                        if not releaseFirst.wait(5):
                            raise RuntimeError("test did not release first builder")
                else:
                    secondEnteredPreflight.set()
                return realPreflight(**kwargs)

            def build() -> None:
                try:
                    prepareTrainingData(
                        databasePath,
                        destination,
                        _StaticKeyProvider(),
                        resume=True,
                    )
                except BaseException as error:  # noqa: BLE001 - thread handoff
                    errors.append(error)

            with mock.patch.object(
                trainingDataModule,
                "_preflightJournal",
                side_effect=coordinatedPreflight,
            ):
                first = threading.Thread(target=build, name="first-builder")
                second = threading.Thread(target=build, name="second-builder")
                first.start()
                self.assertTrue(firstEnteredPreflight.wait(5))
                second.start()
                try:
                    self.assertFalse(secondEnteredPreflight.wait(0.25))
                finally:
                    releaseFirst.set()
                first.join(5)
                second.join(5)

            self.assertFalse(first.is_alive())
            self.assertFalse(second.is_alive())
            self.assertEqual(errors, [])
            self.assertTrue(secondEnteredPreflight.is_set())


class TrainingDataCliTests(unittest.TestCase):
    def test_cli_reports_missing_required_schema_column_as_input_error(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            databasePath = Path(directory) / "missing-column.db"
            database = sqlite3.connect(databasePath)
            database.executescript(
                """
                CREATE TABLE source_files (
                  id INTEGER PRIMARY KEY, harness TEXT, status TEXT
                );
                CREATE TABLE sessions (
                  id INTEGER PRIMARY KEY, source_file_id INTEGER,
                  started_at_utc TEXT, is_sidechain INTEGER, meta_json TEXT
                );
                CREATE TABLE turns (
                  id INTEGER PRIMARY KEY, session_id INTEGER,
                  source_file_id INTEGER, content_sha256 TEXT,
                  ts_utc TEXT, meta_json TEXT
                );
                CREATE TABLE user_prompts (
                  turn_id INTEGER PRIMARY KEY, text BLOB,
                  byte_len INTEGER, has_image INTEGER
                );
                CREATE TABLE nonvoice (turn_id INTEGER PRIMARY KEY);
                CREATE VIEW v_golden_nonvoice AS
                  SELECT turn_id FROM nonvoice;
                """
            )
            database.commit()
            database.close()
            stdout = io.StringIO()
            stderr = io.StringIO()

            status = prepareTrainingDataCli.main(
                [str(databasePath), "--manifest-only"],
                stdout=stdout,
                stderr=stderr,
            )

            self.assertEqual(status, 1)
            self.assertEqual(stdout.getvalue(), "")
            self.assertEqual(
                json.loads(stderr.getvalue()),
                {"error": "input_error", "status": "error"},
            )

    def test_cli_classifies_real_source_storage_failures(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            invalidDatabase = root / "invalid.db"
            invalidDatabase.write_bytes(b"not a sqlite database")
            walDatabase = root / "wal.db"
            _createCorpusFixture(walDatabase)
            Path(f"{walDatabase}-wal").write_bytes(b"nonzero")
            cases = (
                (root / "missing.db", "storage_error"),
                (invalidDatabase, "input_error"),
                (walDatabase, "storage_error"),
            )
            for sourcePath, expectedError in cases:
                with self.subTest(sourcePath=sourcePath.name):
                    stdout = io.StringIO()
                    stderr = io.StringIO()
                    status = prepareTrainingDataCli.main(
                        [str(sourcePath), "--manifest-only"],
                        stdout=stdout,
                        stderr=stderr,
                    )
                    self.assertEqual(status, 1)
                    self.assertEqual(stdout.getvalue(), "")
                    self.assertEqual(
                        json.loads(stderr.getvalue()),
                        {"error": expectedError, "status": "error"},
                    )
                    self.assertNotIn("sqlite", stderr.getvalue().lower())

    def test_falsey_valid_key_provider_is_used_by_cli_and_journal(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            databasePath = root / "corpus.db"
            _createBatchFixture(databasePath, exampleCount=1)
            stdout = io.StringIO()
            stderr = io.StringIO()

            status = prepareTrainingDataCli.main(
                [str(databasePath), str(root / "output")],
                keyProvider=_FalseyKeyProvider(),
                storageMountPath=root,
                mountValidator=lambda candidate: True,
                stdout=stdout,
                stderr=stderr,
            )

            self.assertEqual(status, 0)
            self.assertEqual(stderr.getvalue(), "")
            payload = json.loads(stdout.getvalue())
            journal = _splitJournal(
                payload["outputPaths"]["train"], keyProvider=_FalseyKeyProvider()
            )
            self.assertIsNotNone(journal.get("split:train:manifest"))

    def test_cli_maps_expected_and_unexpected_errors_without_details(self) -> None:
        marker = "BODY-MARKER-MUST-NOT-LEAK"
        cases = (
            (ValueError(marker), "input_error"),
            (StorageUnavailableError(marker), "storage_error"),
            (FileExistsError(marker), "resume_error"),
            (RuntimeError(marker), "internal_error"),
        )
        for error, expectedCode in cases:
            with self.subTest(expectedCode=expectedCode):
                stdout = io.StringIO()
                stderr = io.StringIO()
                with mock.patch.object(
                    prepareTrainingDataCli,
                    "prepareTrainingData",
                    side_effect=error,
                ):
                    status = prepareTrainingDataCli.main(
                        ["source.db", "/Volumes/MEMORY_OS_DATA/output"],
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

    def test_cli_outputs_only_content_free_json_for_manifest_and_build(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            databasePath = root / "corpus.db"
            content = _createBuildFixture(databasePath)
            manifestOut = io.StringIO()
            manifestErr = io.StringIO()

            manifestStatus = prepareTrainingDataCli.main(
                [str(databasePath), "--manifest-only"],
                stdout=manifestOut,
                stderr=manifestErr,
            )
            buildOut = io.StringIO()
            buildErr = io.StringIO()
            buildStatus = prepareTrainingDataCli.main(
                [str(databasePath), str(root / "output")],
                keyProvider=_StaticKeyProvider(),
                storageMountPath=root,
                mountValidator=lambda candidate: True,
                stdout=buildOut,
                stderr=buildErr,
            )

            self.assertEqual(manifestStatus, 0)
            self.assertEqual(buildStatus, 0)
            self.assertEqual(manifestErr.getvalue(), "")
            self.assertEqual(buildErr.getvalue(), "")
            manifestPayload = json.loads(manifestOut.getvalue())
            buildPayload = json.loads(buildOut.getvalue())
            self.assertEqual(manifestPayload["candidateCount"], 5)
            self.assertEqual(buildPayload["candidateCount"], 5)
            combinedOutput = manifestOut.getvalue() + buildOut.getvalue()
            for rawText in content.values():
                self.assertNotIn(rawText.decode(), combinedOutput)


if __name__ == "__main__":
    unittest.main()
