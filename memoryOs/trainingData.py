from __future__ import annotations

import fcntl
import hashlib
import json
import os
import re
import sqlite3
import stat
import tempfile
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Final

from .contentFilter import ContentFilter, FilterAction
from .encryptedJournal import (
    DEFAULT_STORAGE_MOUNT,
    TRAINING_DATA_KEY_ID,
    EncryptedJournal,
    KeyProvider,
)
from .memoryGateway import POLICY_VERSION, _promotionFor

SQL_VERSION: Final = "1"
# The P3 label decision (state log 2026-08-30T06:28:43Z): human adjudication is
# the only source of final promotion-policy training labels. This builder
# derives targets from the deterministic policy; every split it writes is
# marked as a proposal, and the training runner admits only splits that carry
# an affirmative human adjudication.
LABEL_SOURCE_HUMAN: Final = "humanAdjudication"
LABEL_SOURCE_POLICY_PROPOSAL: Final = "deterministicPolicyProposal"
REVIEWER_DECISION_APPROVED: Final = "approved"
SYSTEM_INSTRUCTION: Final = (
    "Classify direct user text for an experimental local memory write policy. "
    "Reply with JSON only using exactly action, bank, and class. Use action "
    "remember for preference or rule in doctrine and correction in experiences. "
    "Otherwise use action ignore with null bank and class."
)
BATCH_MAX_EXAMPLES: Final = 64
BATCH_MAX_PLAINTEXT_BYTES: Final = 96 * 1024
MAX_CANDIDATE_TEXT_BYTES: Final = 64 * 1024
MAX_CANDIDATES: Final = 100_000
MAX_SOURCE_DATABASE_BYTES: Final = 8 * 1024 * 1024 * 1024
MAX_TOTAL_EXAMPLE_BYTES: Final = 32 * 1024 * 1024
MAX_BATCH_RECORDS_PER_SPLIT: Final = 2_048
MAX_MANIFEST_PLAINTEXT_BYTES: Final = 384 * 1024
MAX_EXPECTED_PLAINTEXT_BYTES: Final = 40 * 1024 * 1024
_BATCH_FORMAT: Final = "memoryOs.writePolicyChatBatch"
_BATCH_VERSION: Final = 1
_SPLITS: Final = ("train", "valid", "test")
_CONTENT_HASH_PATTERN: Final = re.compile(r"[0-9a-fA-F]{64}\Z")

_METADATA_CANDIDATE_COUNT_SQL: Final = """
WITH filtered AS (
  SELECT up.turn_id, up.byte_len, t.content_sha256, t.ts_utc, sf.harness,
    ROW_NUMBER() OVER (
      PARTITION BY t.content_sha256
      ORDER BY s.started_at_utc ASC NULLS LAST, t.id ASC
    ) AS rn
  FROM user_prompts AS up
  JOIN turns AS t ON t.id = up.turn_id
  JOIN sessions AS s ON s.id = t.session_id
  JOIN source_files AS sf ON sf.id = t.source_file_id
  WHERE t.author_class = 'human'
    AND s.is_sidechain = 0
    AND sf.status = 'ingested'
    AND up.has_image = 0
    AND COALESCE(json_extract(s.meta_json, '$.child'), 0) = 0
    AND COALESCE(json_extract(s.meta_json, '$.automation'), 0) = 0
    AND COALESCE(json_extract(t.meta_json, '$.replayed'), 0) = 0
    AND COALESCE(json_extract(t.meta_json, '$.fork_context'), 0) = 0
    AND up.turn_id NOT IN (SELECT turn_id FROM v_golden_nonvoice)
)
SELECT COUNT(*)
FROM filtered
WHERE rn = 1;
"""

_TEXT_CANDIDATE_SQL: Final = """
WITH filtered AS (
  SELECT up.turn_id,
    length(CAST(up.text AS BLOB)) AS actual_byte_len,
    t.content_sha256, t.ts_utc, sf.harness,
    ROW_NUMBER() OVER (
      PARTITION BY t.content_sha256
      ORDER BY s.started_at_utc ASC NULLS LAST, t.id ASC
    ) AS rn
  FROM user_prompts AS up
  JOIN turns AS t ON t.id = up.turn_id
  JOIN sessions AS s ON s.id = t.session_id
  JOIN source_files AS sf ON sf.id = t.source_file_id
  WHERE t.author_class = 'human'
    AND s.is_sidechain = 0
    AND sf.status = 'ingested'
    AND up.has_image = 0
    AND COALESCE(json_extract(s.meta_json, '$.child'), 0) = 0
    AND COALESCE(json_extract(s.meta_json, '$.automation'), 0) = 0
    AND COALESCE(json_extract(t.meta_json, '$.replayed'), 0) = 0
    AND COALESCE(json_extract(t.meta_json, '$.fork_context'), 0) = 0
    AND up.turn_id NOT IN (SELECT turn_id FROM v_golden_nonvoice)
)
SELECT filtered.turn_id,
  CASE WHEN filtered.actual_byte_len <= ? THEN up.text ELSE NULL END AS text,
  filtered.content_sha256, filtered.actual_byte_len,
  filtered.ts_utc, filtered.harness
FROM filtered
JOIN user_prompts AS up ON up.turn_id = filtered.turn_id
WHERE filtered.rn = 1
ORDER BY filtered.turn_id;
"""


class TrainingDataError(RuntimeError):
    pass


class TrainingDataInputError(TrainingDataError):
    pass


class TrainingDataStorageError(TrainingDataError):
    pass


class TrainingDataResumeError(TrainingDataError):
    pass


@dataclass(frozen=True, slots=True)
class TrainingDataManifest:
    snapshotDatabaseSha256: str
    snapshotDatabaseSizeBytes: int
    sourceDatabaseDevice: int
    sourceDatabaseInode: int
    sourceDatabaseMtimeNs: int
    sourceDatabaseSizeBytes: int
    sqlVersion: str
    filterVersion: str
    policyVersion: str
    candidateCount: int

    def toDict(self) -> dict[str, object]:
        return {
            "snapshotDatabaseSha256": self.snapshotDatabaseSha256,
            "snapshotDatabaseSizeBytes": self.snapshotDatabaseSizeBytes,
            "sourceDatabaseDevice": self.sourceDatabaseDevice,
            "sourceDatabaseInode": self.sourceDatabaseInode,
            "sourceDatabaseMtimeNs": self.sourceDatabaseMtimeNs,
            "sourceDatabaseSizeBytes": self.sourceDatabaseSizeBytes,
            "sqlVersion": self.sqlVersion,
            "filterVersion": self.filterVersion,
            "policyVersion": self.policyVersion,
            "candidateCount": self.candidateCount,
        }


@dataclass(frozen=True, slots=True)
class TrainingDataReceipt:
    snapshotDatabaseSha256: str
    snapshotDatabaseSizeBytes: int
    sourceDatabaseDevice: int
    sourceDatabaseInode: int
    sourceDatabaseMtimeNs: int
    sourceDatabaseSizeBytes: int
    sqlVersion: str
    filterVersion: str
    policyVersion: str
    candidateCount: int
    acceptedCount: int
    redactedCount: int
    quarantinedCount: int
    oversizedCount: int
    splitCounts: dict[str, int]
    outputPaths: dict[str, str]
    outputSha256: dict[str, str]

    def toDict(self) -> dict[str, object]:
        return {
            "snapshotDatabaseSha256": self.snapshotDatabaseSha256,
            "snapshotDatabaseSizeBytes": self.snapshotDatabaseSizeBytes,
            "sourceDatabaseDevice": self.sourceDatabaseDevice,
            "sourceDatabaseInode": self.sourceDatabaseInode,
            "sourceDatabaseMtimeNs": self.sourceDatabaseMtimeNs,
            "sourceDatabaseSizeBytes": self.sourceDatabaseSizeBytes,
            "sqlVersion": self.sqlVersion,
            "filterVersion": self.filterVersion,
            "policyVersion": self.policyVersion,
            "candidateCount": self.candidateCount,
            "acceptedCount": self.acceptedCount,
            "redactedCount": self.redactedCount,
            "quarantinedCount": self.quarantinedCount,
            "oversizedCount": self.oversizedCount,
            "splitCounts": dict(self.splitCounts),
            "outputPaths": dict(self.outputPaths),
            "outputSha256": dict(self.outputSha256),
        }


@dataclass(frozen=True, slots=True)
class _StableSnapshot:
    path: Path
    sha256: str
    sizeBytes: int
    sourceDevice: int
    sourceInode: int
    sourceMtimeNs: int
    sourceSizeBytes: int


@contextmanager
def _stableSnapshot(databasePath: Path | str) -> Iterator[_StableSnapshot]:
    sourcePath = _resolvedSourcePath(databasePath)
    descriptor = _openRegularReadOnly(sourcePath)
    try:
        sourceDetails = os.fstat(descriptor)
        if sourceDetails.st_size > MAX_SOURCE_DATABASE_BYTES:
            raise TrainingDataInputError("source database size limit exceeded")
        with tempfile.TemporaryDirectory(prefix="memoryOs-training-") as directory:
            snapshotDirectory = Path(directory)
            os.chmod(snapshotDirectory, 0o700)
            snapshotPath = snapshotDirectory / "corpus.snapshot.db"
            snapshotDescriptor = os.open(
                snapshotPath,
                os.O_RDWR | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
                0o600,
            )
            os.close(snapshotDescriptor)
            sourceDetails = _backupSourceDatabase(
                sourcePath,
                descriptor,
                snapshotPath,
            )
            os.chmod(snapshotPath, 0o600)
            snapshotHash, snapshotDetails = _sha256RegularFile(
                snapshotPath,
                maxBytes=MAX_SOURCE_DATABASE_BYTES,
            )
            _validateSnapshotDatabase(snapshotPath)
            yield _StableSnapshot(
                path=snapshotPath,
                sha256=snapshotHash,
                sizeBytes=snapshotDetails.st_size,
                sourceDevice=sourceDetails.st_dev,
                sourceInode=sourceDetails.st_ino,
                sourceMtimeNs=sourceDetails.st_mtime_ns,
                sourceSizeBytes=sourceDetails.st_size,
            )
    except OSError as error:
        raise TrainingDataStorageError(
            "snapshot temporary storage is unavailable"
        ) from error
    finally:
        os.close(descriptor)


def _backupSourceDatabase(
    sourcePath: Path,
    sourceDescriptor: int,
    snapshotPath: Path,
) -> os.stat_result:
    _verifyPathIdentity(sourcePath, sourceDescriptor)
    _requireZeroWal(sourcePath)
    _requireZeroRollbackJournal(sourcePath)
    sourceBefore = os.fstat(sourceDescriptor)
    sourceHashBefore, hashedBefore = _sha256Descriptor(
        sourceDescriptor,
        maxBytes=MAX_SOURCE_DATABASE_BYTES,
    )
    if _fileIdentity(sourceBefore) != _fileIdentity(hashedBefore):
        raise TrainingDataStorageError("source database changed before copy")
    try:
        snapshotDescriptor = os.open(
            snapshotPath,
            os.O_RDWR | os.O_NOFOLLOW,
        )
    except OSError as error:
        raise TrainingDataStorageError("snapshot file cannot be opened") from error
    try:
        _copyDescriptorToSnapshot(
            sourceDescriptor,
            snapshotDescriptor,
            expectedBytes=sourceBefore.st_size,
        )
        os.fsync(snapshotDescriptor)
        snapshotHash, snapshotDetails = _sha256Descriptor(
            snapshotDescriptor,
            maxBytes=MAX_SOURCE_DATABASE_BYTES,
        )
    except OSError as error:
        raise TrainingDataStorageError("source snapshot copy failed") from error
    finally:
        os.close(snapshotDescriptor)

    sourceHashAfter, sourceAfter = _sha256Descriptor(
        sourceDescriptor,
        maxBytes=MAX_SOURCE_DATABASE_BYTES,
    )
    _requireZeroWal(sourcePath)
    _requireZeroRollbackJournal(sourcePath)
    _verifyPathIdentity(sourcePath, sourceDescriptor)
    if _fileIdentity(sourceBefore) != _fileIdentity(sourceAfter):
        raise TrainingDataStorageError("source database changed during copy")
    if snapshotDetails.st_size != sourceBefore.st_size:
        raise TrainingDataStorageError("snapshot byte count does not match source")
    if not (sourceHashBefore == sourceHashAfter == snapshotHash):
        raise TrainingDataStorageError("source and snapshot hashes do not match")
    return sourceAfter


def _requireZeroWal(sourcePath: Path) -> None:
    walPath = Path(f"{sourcePath}-wal")
    try:
        details = walPath.lstat()
    except FileNotFoundError:
        return
    except OSError as error:
        raise TrainingDataStorageError("source WAL cannot be inspected") from error
    if stat.S_ISLNK(details.st_mode) or not stat.S_ISREG(details.st_mode):
        raise TrainingDataStorageError("source WAL must be a regular file")
    if details.st_size != 0:
        raise TrainingDataStorageError(
            "source WAL is nonzero; refresh or snapshot the warehouse first"
        )


def _requireZeroRollbackJournal(sourcePath: Path) -> None:
    journalPath = Path(f"{sourcePath}-journal")
    try:
        details = journalPath.lstat()
    except FileNotFoundError:
        return
    except OSError as error:
        raise TrainingDataStorageError(
            "source rollback journal cannot be inspected"
        ) from error
    if stat.S_ISLNK(details.st_mode) or not stat.S_ISREG(details.st_mode):
        raise TrainingDataStorageError("source rollback journal must be a regular file")
    if details.st_size != 0:
        raise TrainingDataStorageError(
            "source rollback journal is hot; an interrupted write would make "
            "the snapshot inconsistent; let SQLite recover the warehouse first"
        )


def _copyDescriptorToSnapshot(
    sourceDescriptor: int,
    snapshotDescriptor: int,
    *,
    expectedBytes: int,
) -> None:
    os.lseek(sourceDescriptor, 0, os.SEEK_SET)
    os.lseek(snapshotDescriptor, 0, os.SEEK_SET)
    os.ftruncate(snapshotDescriptor, 0)
    remaining = expectedBytes
    while remaining:
        chunk = os.read(sourceDescriptor, min(1024 * 1024, remaining))
        if not chunk:
            raise TrainingDataStorageError("source ended before expected byte count")
        _writeAll(snapshotDescriptor, chunk)
        remaining -= len(chunk)
    if os.read(sourceDescriptor, 1):
        raise TrainingDataStorageError("source grew during snapshot copy")


def _writeAll(descriptor: int, data: bytes) -> None:
    offset = 0
    while offset < len(data):
        written = os.write(descriptor, data[offset:])
        if written <= 0:
            raise TrainingDataStorageError("snapshot write made no progress")
        offset += written


def _sha256Descriptor(
    descriptor: int,
    *,
    maxBytes: int,
) -> tuple[str, os.stat_result]:
    os.lseek(descriptor, 0, os.SEEK_SET)
    before = os.fstat(descriptor)
    digest = hashlib.sha256()
    totalBytes = 0
    while True:
        remaining = maxBytes + 1 - totalBytes
        if remaining <= 0:
            raise TrainingDataInputError("database file size limit exceeded")
        chunk = os.read(descriptor, min(1024 * 1024, remaining))
        if not chunk:
            break
        totalBytes += len(chunk)
        if totalBytes > maxBytes:
            raise TrainingDataInputError("database file size limit exceeded")
        digest.update(chunk)
    after = os.fstat(descriptor)
    if _fileIdentity(before) != _fileIdentity(after) or totalBytes != after.st_size:
        raise TrainingDataStorageError("database file changed while hashing")
    return digest.hexdigest(), after


def _fileIdentity(details: os.stat_result) -> tuple[int, int, int, int]:
    return (
        details.st_dev,
        details.st_ino,
        details.st_size,
        details.st_mtime_ns,
    )


def _validateSnapshotDatabase(snapshotPath: Path) -> None:
    try:
        with _immutableConnection(snapshotPath) as connection:
            integrity = connection.execute("PRAGMA integrity_check").fetchall()
            if integrity != [("ok",)]:
                raise TrainingDataInputError("snapshot integrity check failed")
            rows = connection.execute(
                """
                SELECT name, type
                FROM sqlite_schema
                WHERE name IN (
                  'source_files', 'sessions', 'turns', 'user_prompts',
                  'v_golden_nonvoice'
                )
                """
            ).fetchall()
            actualTypes = {row[0]: row[1] for row in rows}
            requiredTypes = {
                "source_files": "table",
                "sessions": "table",
                "turns": "table",
                "user_prompts": "table",
                "v_golden_nonvoice": "view",
            }
            if actualTypes != requiredTypes:
                raise TrainingDataInputError("snapshot schema is unsupported")
            requiredColumns = {
                "source_files": {"id", "harness", "status"},
                "sessions": {
                    "id",
                    "source_file_id",
                    "started_at_utc",
                    "is_sidechain",
                    "meta_json",
                },
                "turns": {
                    "id",
                    "session_id",
                    "source_file_id",
                    "author_class",
                    "content_sha256",
                    "ts_utc",
                    "meta_json",
                },
                "user_prompts": {"turn_id", "text", "byte_len", "has_image"},
                "v_golden_nonvoice": {"turn_id"},
            }
            for objectName, expectedColumns in requiredColumns.items():
                columns = {
                    row[1]
                    for row in connection.execute(
                        f'PRAGMA table_info("{objectName}")'
                    ).fetchall()
                }
                if not expectedColumns.issubset(columns):
                    raise TrainingDataInputError(
                        "snapshot schema is missing required columns"
                    )
    except sqlite3.Error as error:
        raise TrainingDataInputError("snapshot database is invalid") from error


def _openRegularReadOnly(path: Path) -> int:
    descriptor = -1
    try:
        descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
        details = os.fstat(descriptor)
        pathDetails = os.stat(path, follow_symlinks=False)
    except OSError as error:
        if descriptor >= 0:
            os.close(descriptor)
        raise TrainingDataStorageError(
            "database file cannot be opened safely"
        ) from error
    if (
        not stat.S_ISREG(details.st_mode)
        or details.st_nlink != 1
        or (details.st_dev, details.st_ino) != (pathDetails.st_dev, pathDetails.st_ino)
    ):
        os.close(descriptor)
        raise TrainingDataStorageError("database file must be one regular file")
    return descriptor


def _verifyPathIdentity(path: Path, descriptor: int) -> None:
    try:
        descriptorDetails = os.fstat(descriptor)
        pathDetails = os.stat(path, follow_symlinks=False)
    except OSError as error:
        raise TrainingDataStorageError(
            "source database identity cannot be verified"
        ) from error
    if (descriptorDetails.st_dev, descriptorDetails.st_ino) != (
        pathDetails.st_dev,
        pathDetails.st_ino,
    ):
        raise TrainingDataStorageError("source database identity changed")


def _sha256RegularFile(path: Path, *, maxBytes: int) -> tuple[str, os.stat_result]:
    descriptor = _openRegularReadOnly(path)
    try:
        before = os.fstat(descriptor)
        digest = hashlib.sha256()
        totalBytes = 0
        while True:
            remaining = maxBytes + 1 - totalBytes
            if remaining <= 0:
                raise TrainingDataInputError("database file size limit exceeded")
            chunk = os.read(descriptor, min(1024 * 1024, remaining))
            if not chunk:
                break
            totalBytes += len(chunk)
            if totalBytes > maxBytes:
                raise TrainingDataInputError("database file size limit exceeded")
            digest.update(chunk)
        after = os.fstat(descriptor)
        if (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns) != (
            after.st_dev,
            after.st_ino,
            after.st_size,
            after.st_mtime_ns,
        ) or totalBytes != after.st_size:
            raise TrainingDataStorageError("database file changed while hashing")
        return digest.hexdigest(), after
    except OSError as error:
        raise TrainingDataStorageError("database hash read failed") from error
    finally:
        os.close(descriptor)


@contextmanager
def _immutableConnection(databasePath: Path | str) -> Iterator[sqlite3.Connection]:
    path = Path(databasePath)
    try:
        resolvedPath = path.resolve(strict=True)
    except OSError as error:
        raise TrainingDataStorageError("source database is unavailable") from error
    if not resolvedPath.is_file():
        raise TrainingDataStorageError("source database must be a regular file")

    try:
        connection = sqlite3.connect(
            f"{resolvedPath.as_uri()}?mode=ro&immutable=1",
            uri=True,
        )
    except sqlite3.Error as error:
        raise TrainingDataStorageError("immutable snapshot open failed") from error
    try:
        connection.execute("PRAGMA query_only=ON")
        queryOnly = connection.execute("PRAGMA query_only").fetchone()
        if queryOnly != (1,):
            raise TrainingDataStorageError(
                "SQLite query-only mode could not be verified"
            )
        yield connection
    finally:
        connection.close()


def countTrainingDataCandidates(databasePath: Path | str) -> int:
    """Return the structural candidate count without selecting prompt text."""
    with _stableSnapshot(databasePath) as snapshot:
        return _countSnapshotCandidates(snapshot.path)


def _countSnapshotCandidates(snapshotPath: Path) -> int:
    with _immutableConnection(snapshotPath) as connection:
        try:
            row = connection.execute(_METADATA_CANDIDATE_COUNT_SQL).fetchone()
        except sqlite3.Error as error:
            raise TrainingDataInputError("candidate count query failed") from error
    if row is None or not isinstance(row[0], int) or row[0] < 0:
        raise TrainingDataInputError("candidate count is invalid")
    return row[0]


def inspectTrainingData(databasePath: Path | str) -> TrainingDataManifest:
    """Return source metadata and candidate count without selecting prompt text."""
    with _stableSnapshot(databasePath) as snapshot:
        candidateCount = _countSnapshotCandidates(snapshot.path)
        if candidateCount > MAX_CANDIDATES:
            raise TrainingDataInputError("candidate count limit exceeded")
        return TrainingDataManifest(
            snapshotDatabaseSha256=snapshot.sha256,
            snapshotDatabaseSizeBytes=snapshot.sizeBytes,
            sourceDatabaseDevice=snapshot.sourceDevice,
            sourceDatabaseInode=snapshot.sourceInode,
            sourceDatabaseMtimeNs=snapshot.sourceMtimeNs,
            sourceDatabaseSizeBytes=snapshot.sourceSizeBytes,
            sqlVersion=SQL_VERSION,
            filterVersion=ContentFilter.FILTER_VERSION,
            policyVersion=POLICY_VERSION,
            candidateCount=candidateCount,
        )


def prepareTrainingData(
    databasePath: Path | str,
    destination: Path | str,
    keyProvider: KeyProvider,
    *,
    resume: bool = False,
    storageMountPath: Path | str = DEFAULT_STORAGE_MOUNT,
    mountValidator: Callable[[Path], bool] = os.path.ismount,
) -> TrainingDataReceipt:
    """Build encrypted, deterministic write-policy chat batches."""
    if not callable(getattr(keyProvider, "getKey", None)):
        raise TypeError("keyProvider must provide getKey")
    if not isinstance(resume, bool):
        raise TypeError("resume must be a boolean")
    with _stableSnapshot(databasePath) as snapshot:
        return _prepareSnapshotTrainingData(
            snapshot,
            destination,
            keyProvider,
            resume=resume,
            storageMountPath=storageMountPath,
            mountValidator=mountValidator,
        )


def _prepareSnapshotTrainingData(
    snapshot: _StableSnapshot,
    destination: Path | str,
    keyProvider: KeyProvider,
    *,
    resume: bool,
    storageMountPath: Path | str,
    mountValidator: Callable[[Path], bool],
) -> TrainingDataReceipt:
    sourcePath = snapshot.path
    sourceHash = snapshot.sha256

    sourceBefore = sourcePath.stat()

    destinationPath, approvedMountPath = _prepareDestination(
        destination,
        storageMountPath=storageMountPath,
        mountValidator=mountValidator,
    )
    outputPaths = {
        split: destinationPath / f"{split}.encrypted.jsonl" for split in _SPLITS
    }
    journals = {
        split: EncryptedJournal(
            path=path,
            keyProvider=keyProvider,
            primaryKeyId=TRAINING_DATA_KEY_ID,
            storageMountPath=approvedMountPath,
            mountValidator=mountValidator,
        )
        for split, path in outputPaths.items()
    }

    candidateCount = _countSnapshotCandidates(sourcePath)
    if candidateCount > MAX_CANDIDATES:
        raise TrainingDataInputError("candidate count limit exceeded")

    contentFilter = ContentFilter(maxInputBytes=MAX_CANDIDATE_TEXT_BYTES)
    splitCounts = {split: 0 for split in _SPLITS}
    batchExamples: dict[str, list[dict[str, object]]] = {split: [] for split in _SPLITS}
    batchRecords: dict[str, list[dict[str, object]]] = {split: [] for split in _SPLITS}
    acceptedCount = redactedCount = quarantinedCount = oversizedCount = 0
    totalExampleBytes = 0
    selectedCount = 0

    def flush(split: str) -> None:
        examples = batchExamples[split]
        if not examples:
            return
        if len(batchRecords[split]) >= MAX_BATCH_RECORDS_PER_SPLIT:
            raise TrainingDataInputError("training batch record limit exceeded")
        batchRecord = _batchRecord(split, len(batchRecords[split]), examples)
        if len(_jsonBytes(batchRecord)) > BATCH_MAX_PLAINTEXT_BYTES:
            raise TrainingDataInputError("training batch size limit exceeded")
        batchRecords[split].append(batchRecord)
        batchExamples[split] = []

    with _immutableConnection(sourcePath) as connection:
        for row in _candidateRows(connection):
            selectedCount += 1
            _, rawText, contentHash, byteLength, _, _ = row
            _validateCandidateMetadata(contentHash, byteLength)
            if byteLength > MAX_CANDIDATE_TEXT_BYTES:
                if rawText is not None:
                    raise RuntimeError("oversized candidate body was materialized")
                oversizedCount += 1
                continue
            text = _decodeCandidateText(rawText, byteLength)
            if hashlib.sha256(text.encode("utf-8")).hexdigest() != contentHash.lower():
                raise TrainingDataInputError(
                    "candidate content hash does not match body"
                )
            filterResult = contentFilter.scan(text)
            if filterResult.action is FilterAction.QUARANTINED:
                quarantinedCount += 1
                continue
            if filterResult.action is FilterAction.REDACTED:
                redactedCount += 1
            else:
                acceptedCount += 1
            if filterResult.text is None:
                raise RuntimeError("accepted candidate has no filtered body")
            split = _splitForHash(contentHash)
            example = _chatRecord(filterResult.text)
            exampleBytes = len(_jsonBytes(example))
            totalExampleBytes += exampleBytes
            if totalExampleBytes > MAX_TOTAL_EXAMPLE_BYTES:
                raise TrainingDataInputError("training data size limit exceeded")

            proposed = [*batchExamples[split], example]
            provisional = _batchRecord(split, len(batchRecords[split]), proposed)
            if batchExamples[split] and (
                len(batchExamples[split]) >= BATCH_MAX_EXAMPLES
                or len(_jsonBytes(provisional)) > BATCH_MAX_PLAINTEXT_BYTES
            ):
                flush(split)
            batchExamples[split].append(example)
            if len(batchExamples[split]) > BATCH_MAX_EXAMPLES:
                raise TrainingDataInputError("training batch example limit exceeded")
            if (
                len(
                    _jsonBytes(
                        _batchRecord(
                            split,
                            len(batchRecords[split]),
                            batchExamples[split],
                        )
                    )
                )
                > BATCH_MAX_PLAINTEXT_BYTES
            ):
                raise TrainingDataInputError(
                    "one training example exceeds the batch limit"
                )
            splitCounts[split] += 1

    if selectedCount != candidateCount:
        raise RuntimeError("candidate count changed during the build")
    expectedRecords: dict[str, list[dict[str, object]]] = {}
    expectedPlaintextBytes = 0
    for split in _SPLITS:
        flush(split)
        batchMetadata = [_batchMetadata(record) for record in batchRecords[split]]
        manifest = {
            "recordId": f"split:{split}:manifest",
            "format": _BATCH_FORMAT,
            "version": _BATCH_VERSION,
            "split": split,
            "batchIds": [metadata["recordId"] for metadata in batchMetadata],
            "batchMetadata": batchMetadata,
            "exampleCount": splitCounts[split],
            "snapshotDatabaseSha256": sourceHash,
            "snapshotDatabaseSizeBytes": sourceBefore.st_size,
            "sourceDatabaseDevice": snapshot.sourceDevice,
            "sourceDatabaseInode": snapshot.sourceInode,
            "sourceDatabaseMtimeNs": snapshot.sourceMtimeNs,
            "sourceDatabaseSizeBytes": snapshot.sourceSizeBytes,
            "sqlVersion": SQL_VERSION,
            "filterVersion": contentFilter.FILTER_VERSION,
            "policyVersion": POLICY_VERSION,
            "labelSource": LABEL_SOURCE_POLICY_PROPOSAL,
            "adjudicationVersion": None,
            "reviewerDecision": None,
            "historicalOnly": False,
        }
        manifestBytes = len(_jsonBytes(manifest))
        if manifestBytes > MAX_MANIFEST_PLAINTEXT_BYTES:
            raise TrainingDataInputError("training manifest size limit exceeded")
        expectedRecords[split] = [*batchRecords[split], manifest]
        expectedPlaintextBytes += manifestBytes + sum(
            len(_jsonBytes(record)) for record in batchRecords[split]
        )
        if expectedPlaintextBytes > MAX_EXPECTED_PLAINTEXT_BYTES:
            raise TrainingDataInputError("expected training plaintext limit exceeded")

    sourceAfter = sourcePath.stat()
    sourceAfterHash, _ = _sha256RegularFile(
        sourcePath,
        maxBytes=MAX_SOURCE_DATABASE_BYTES,
    )
    if (
        sourceBefore.st_size != sourceAfter.st_size
        or sourceBefore.st_mtime_ns != sourceAfter.st_mtime_ns
        or sourceAfterHash != sourceHash
    ):
        raise TrainingDataStorageError("source database changed during the build")

    with _destinationLock(destinationPath):
        existing = [path for path in outputPaths.values() if path.exists()]
        if existing and not resume:
            raise TrainingDataResumeError("training data output already exists")
        existingPrefixLengths = {
            split: _preflightJournal(
                path=outputPaths[split],
                journal=journals[split],
                expectedRecords=expectedRecords[split],
            )
            for split in _SPLITS
        }
        for split in _SPLITS:
            for record in expectedRecords[split][existingPrefixLengths[split] :]:
                journals[split].append(record)
            if _journalLineCount(outputPaths[split]) != len(expectedRecords[split]):
                raise TrainingDataStorageError(
                    "training journal record count is invalid"
                )
        outputHashes = {split: _sha256File(path) for split, path in outputPaths.items()}
    return TrainingDataReceipt(
        snapshotDatabaseSha256=sourceHash,
        snapshotDatabaseSizeBytes=sourceBefore.st_size,
        sourceDatabaseDevice=snapshot.sourceDevice,
        sourceDatabaseInode=snapshot.sourceInode,
        sourceDatabaseMtimeNs=snapshot.sourceMtimeNs,
        sourceDatabaseSizeBytes=snapshot.sourceSizeBytes,
        sqlVersion=SQL_VERSION,
        filterVersion=contentFilter.FILTER_VERSION,
        policyVersion=POLICY_VERSION,
        candidateCount=candidateCount,
        acceptedCount=acceptedCount,
        redactedCount=redactedCount,
        quarantinedCount=quarantinedCount,
        oversizedCount=oversizedCount,
        splitCounts=splitCounts,
        outputPaths={split: str(path) for split, path in outputPaths.items()},
        outputSha256=outputHashes,
    )


def _candidateRows(connection: sqlite3.Connection) -> Iterator[tuple[object, ...]]:
    try:
        cursor = connection.execute(
            _TEXT_CANDIDATE_SQL,
            (MAX_CANDIDATE_TEXT_BYTES,),
        )
        while True:
            row = cursor.fetchone()
            if row is None:
                return
            yield row
    except sqlite3.Error as error:
        raise TrainingDataInputError("candidate body query failed") from error


def _resolvedSourcePath(databasePath: Path | str) -> Path:
    path = Path(databasePath)
    try:
        mode = path.lstat().st_mode
        resolved = path.resolve(strict=True)
    except OSError as error:
        raise TrainingDataStorageError("source database is unavailable") from error
    if stat.S_ISLNK(mode) or not resolved.is_file():
        raise TrainingDataStorageError("source database must be a regular file")
    return resolved


def _prepareDestination(
    destination: Path | str,
    *,
    storageMountPath: Path | str,
    mountValidator: Callable[[Path], bool],
) -> tuple[Path, Path]:
    if not callable(mountValidator):
        raise TypeError("mountValidator must be callable")
    mountPath = Path(storageMountPath)
    if not mountPath.is_absolute():
        raise TrainingDataStorageError("approved storage root must be absolute")
    try:
        if stat.S_ISLNK(mountPath.lstat().st_mode):
            raise TrainingDataStorageError("approved storage root cannot be a symlink")
        resolvedMount = mountPath.resolve(strict=True)
    except TrainingDataError:
        raise
    except OSError as error:
        raise TrainingDataStorageError(
            "approved storage root is unavailable"
        ) from error
    if not resolvedMount.is_dir() or not mountValidator(resolvedMount):
        raise TrainingDataStorageError("approved storage root is not mounted")

    path = Path(destination)
    try:
        unresolved = path.resolve(strict=False)
        if not unresolved.is_relative_to(resolvedMount):
            raise TrainingDataStorageError(
                "training destination is outside approved storage"
            )
        path.mkdir(mode=0o700, parents=True, exist_ok=True)
        if stat.S_ISLNK(path.lstat().st_mode):
            raise TrainingDataStorageError("training destination cannot be a symlink")
        resolved = path.resolve(strict=True)
    except TrainingDataError:
        raise
    except OSError as error:
        raise TrainingDataStorageError("training destination is unavailable") from error
    if not resolved.is_dir():
        raise TrainingDataStorageError("training destination must be a directory")
    if not resolved.is_relative_to(resolvedMount):
        raise TrainingDataStorageError("training destination escapes approved storage")
    return resolved, resolvedMount


@contextmanager
def _destinationLock(destinationPath: Path) -> Iterator[None]:
    directoryDescriptor = -1
    lockDescriptor = -1
    lockName = ".prepareTrainingData.lock"
    try:
        directoryDescriptor = os.open(
            destinationPath,
            os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW,
        )
        directoryDetails = os.fstat(directoryDescriptor)
        pathDetails = destinationPath.stat()
        if not stat.S_ISDIR(directoryDetails.st_mode) or (
            directoryDetails.st_dev,
            directoryDetails.st_ino,
        ) != (pathDetails.st_dev, pathDetails.st_ino):
            raise TrainingDataStorageError("training destination identity changed")
        lockDescriptor = os.open(
            lockName,
            os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW,
            0o600,
            dir_fd=directoryDescriptor,
        )
        lockDetails = os.fstat(lockDescriptor)
        lockPathDetails = os.stat(
            lockName,
            dir_fd=directoryDescriptor,
            follow_symlinks=False,
        )
        if (
            not stat.S_ISREG(lockDetails.st_mode)
            or lockDetails.st_nlink != 1
            or (lockDetails.st_dev, lockDetails.st_ino)
            != (lockPathDetails.st_dev, lockPathDetails.st_ino)
        ):
            raise TrainingDataStorageError("training destination lock is unsafe")
        os.fchmod(lockDescriptor, 0o600)
        fcntl.flock(lockDescriptor, fcntl.LOCK_EX)
    except TrainingDataError:
        if lockDescriptor >= 0:
            os.close(lockDescriptor)
        if directoryDescriptor >= 0:
            os.close(directoryDescriptor)
        raise
    except OSError as error:
        if lockDescriptor >= 0:
            os.close(lockDescriptor)
        if directoryDescriptor >= 0:
            os.close(directoryDescriptor)
        raise TrainingDataStorageError(
            "training destination lock is unavailable"
        ) from error

    try:
        yield
    finally:
        fcntl.flock(lockDescriptor, fcntl.LOCK_UN)
        os.close(lockDescriptor)
        os.close(directoryDescriptor)


def _sha256File(path: Path) -> str:
    digest = hashlib.sha256()
    try:
        with path.open("rb") as source:
            for chunk in iter(lambda: source.read(1024 * 1024), b""):
                digest.update(chunk)
    except OSError as error:
        raise TrainingDataStorageError("file hash could not be calculated") from error
    return digest.hexdigest()


def _jsonBytes(value: object) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")


def _validateCandidateMetadata(contentHash: object, byteLength: object) -> None:
    if not isinstance(contentHash, str) or not _CONTENT_HASH_PATTERN.fullmatch(
        contentHash
    ):
        raise TrainingDataInputError("candidate content hash is invalid")
    if (
        not isinstance(byteLength, int)
        or isinstance(byteLength, bool)
        or byteLength < 0
    ):
        raise TrainingDataInputError("candidate byte length is invalid")


def _decodeCandidateText(rawText: object, expectedBytes: int) -> str:
    if isinstance(rawText, bytes):
        encoded = rawText
        try:
            text = encoded.decode("utf-8")
        except UnicodeDecodeError as error:
            raise TrainingDataInputError("candidate text is not valid UTF-8") from error
    elif isinstance(rawText, str):
        text = rawText
        encoded = text.encode("utf-8")
    else:
        raise TrainingDataInputError("candidate text has an invalid type")
    if len(encoded) != expectedBytes:
        raise TrainingDataInputError("candidate byte length does not match text")
    return text


def _splitForHash(contentHash: str) -> str:
    bucket = int(contentHash, 16) % 100
    if bucket < 90:
        return "train"
    if bucket < 95:
        return "valid"
    return "test"


def _chatRecord(text: str) -> dict[str, object]:
    promotion = _promotionFor(text)
    if promotion is None:
        target: Mapping[str, object] = {
            "action": "ignore",
            "bank": None,
            "class": None,
        }
    else:
        bank, policyClass = promotion
        target = {
            "action": "remember",
            "bank": bank,
            "class": policyClass,
        }
    return _chatRecordForTarget(text, target)


def _chatRecordForTarget(text: str, target: Mapping[str, object]) -> dict[str, object]:
    """Build the chat example shape the runner admits, for any label source."""
    return {
        "messages": [
            {"role": "system", "content": SYSTEM_INSTRUCTION},
            {"role": "user", "content": text},
            {
                "role": "assistant",
                "content": json.dumps(target, separators=(",", ":"), sort_keys=True),
            },
        ]
    }


def _batchRecord(
    split: str, batchIndex: int, examples: list[dict[str, object]]
) -> dict[str, object]:
    payload = {
        "format": _BATCH_FORMAT,
        "version": _BATCH_VERSION,
        "split": split,
        "batchIndex": batchIndex,
        "examples": examples,
    }
    payloadHash = hashlib.sha256(_jsonBytes(payload)).hexdigest()
    return {
        "recordId": f"split:{split}:{batchIndex:06d}:{payloadHash}",
        "payloadSha256": payloadHash,
        **payload,
    }


def _batchMetadata(record: dict[str, object]) -> dict[str, object]:
    examples = record["examples"]
    if not isinstance(examples, list):
        raise TrainingDataInputError("training batch examples are invalid")
    return {
        "recordId": record["recordId"],
        "batchIndex": record["batchIndex"],
        "exampleCount": len(examples),
        "payloadSha256": record["payloadSha256"],
        "serializedBytes": len(_jsonBytes(record)),
    }


def _preflightJournal(
    *,
    path: Path,
    journal: EncryptedJournal,
    expectedRecords: list[dict[str, object]],
) -> int:
    if not path.exists():
        return 0
    actualRecords = _readJournalRecords(journal)
    if len(actualRecords) > len(expectedRecords):
        raise TrainingDataResumeError("resumed journal has unexpected records")
    for index, actualRecord in enumerate(actualRecords):
        if actualRecord != expectedRecords[index]:
            raise TrainingDataResumeError(
                "resumed journal does not match expected prefix"
            )
    return len(actualRecords)


def _readJournalRecords(journal: EncryptedJournal) -> list[dict[str, object]]:
    return journal.readAll()


def _journalLineCount(path: Path) -> int:
    try:
        with path.open("rb") as journal:
            return sum(1 for _ in journal)
    except OSError as error:
        raise TrainingDataStorageError("training journal cannot be verified") from error
