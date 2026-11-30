"""Run bounded MLX LoRA training from encrypted local training journals."""

from __future__ import annotations

import base64
import binascii
import errno
import fcntl
import hashlib
import json
import math
import os
import shutil
import signal
import stat
import subprocess
import tarfile
import tempfile
import time
import uuid
from collections.abc import Callable, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Final, Protocol

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from .encryptedJournal import (
    ADAPTER_KEY_ID,
    DEFAULT_STORAGE_MOUNT,
    TRAINING_DATA_KEY_ID,
    EncryptedJournal,
    JournalError,
    KeyProvider,
    KeyUnavailableError,
)
from .trainingData import (
    LABEL_SOURCE_HUMAN,
    REVIEWER_DECISION_APPROVED,
    _prepareDestination,
    _readJournalRecords,
)

DEFAULT_MLX_EXECUTABLE: Final = Path("/opt/homebrew/bin/mlx_lm.lora")
DEFAULT_TRUSTED_EXECUTABLE_ROOTS: Final = (Path("/opt/homebrew/Cellar/mlx-lm"),)
DEFAULT_SANDBOX_EXECUTABLE: Final = Path("/usr/bin/sandbox-exec")
_DARWIN_USER_DIRECTORY_NAMES: Final = (
    "CS_DARWIN_USER_TEMP_DIR",
    "CS_DARWIN_USER_CACHE_DIR",
)
_SPLITS: Final = ("train", "valid", "test")
_BATCH_FORMAT: Final = "memoryOs.writePolicyChatBatch"
_BATCH_VERSION: Final = 1
_ARTIFACT_FORMAT: Final = "memoryOs.encryptedAdapter"
_ARTIFACT_VERSION_LEGACY: Final = 1
_ARTIFACT_VERSION: Final = 2
_NONCE_BYTES: Final = 12
_KEY_BYTES: Final = 32
MAX_SPLIT_JOURNAL_BYTES: Final = 256 * 1024 * 1024
MAX_BATCH_RECORDS: Final = 2_048
MAX_EXAMPLES: Final = 100_000
MAX_EXAMPLE_BYTES: Final = 96 * 1024
MAX_MATERIALIZED_BYTES: Final = 64 * 1024 * 1024
MAX_EXECUTABLE_BYTES: Final = 64 * 1024 * 1024
MAX_ADAPTER_FILES: Final = 4_096
MAX_ADAPTER_FILE_BYTES: Final = 256 * 1024 * 1024
MAX_ADAPTER_ARCHIVE_BYTES: Final = 512 * 1024 * 1024
MAX_ENCRYPTED_ARTIFACT_BYTES: Final = 700 * 1024 * 1024
_UNSUPPORTED_MODE_ERRNOS: Final = frozenset(
    {
        errno.EPERM,
        getattr(errno, "ENOTSUP", errno.EPERM),
        getattr(errno, "EOPNOTSUPP", errno.EPERM),
    }
)


class TrainingRunnerError(RuntimeError):
    pass


class TrainingInputError(TrainingRunnerError):
    pass


class TrainingStorageError(TrainingRunnerError):
    pass


class TrainingProcessError(TrainingRunnerError):
    pass


class TrainingAuthenticationError(TrainingRunnerError):
    pass


class ProcessResult(Protocol):
    returncode: int


ProcessRunner = Callable[..., ProcessResult]
ProcessFactory = Callable[..., object]


@dataclass(frozen=True, slots=True)
class TrainingOptions:
    iterations: int = 10
    batchSize: int = 1
    numLayers: int = 4
    learningRate: float = 1e-5
    maxSequenceLength: int = 1024
    saveEvery: int = 10
    stepsPerReport: int = 1
    stepsPerEval: int = 5
    validationBatches: int = 2
    testBatches: int = 2
    seed: int = 42
    timeoutSeconds: int = 6 * 60 * 60
    gradientCheckpointing: bool = True

    def __post_init__(self) -> None:
        _boundedInteger("iterations", self.iterations, 1, 10_000)
        _boundedInteger("batchSize", self.batchSize, 1, 16)
        _boundedInteger("numLayers", self.numLayers, 1, 256)
        if (
            not isinstance(self.learningRate, (int, float))
            or isinstance(self.learningRate, bool)
            or not math.isfinite(self.learningRate)
            or not 1e-7 <= self.learningRate <= 1e-2
        ):
            raise TrainingInputError("learningRate is outside the allowed range")
        _boundedInteger("maxSequenceLength", self.maxSequenceLength, 128, 32_768)
        for name, value in (
            ("saveEvery", self.saveEvery),
            ("stepsPerReport", self.stepsPerReport),
            ("stepsPerEval", self.stepsPerEval),
        ):
            _boundedInteger(name, value, 1, self.iterations)
        _boundedInteger("validationBatches", self.validationBatches, 1, 1_024)
        _boundedInteger("testBatches", self.testBatches, 1, 1_024)
        _boundedInteger("seed", self.seed, 0, 2**31 - 1)
        _boundedInteger("timeoutSeconds", self.timeoutSeconds, 30, 86_400)
        if not isinstance(self.gradientCheckpointing, bool):
            raise TrainingInputError("gradientCheckpointing must be a boolean")


@dataclass(frozen=True, slots=True)
class TrainingReceipt:
    status: str
    exampleCounts: dict[str, int]
    iterations: int
    adapterFileCount: int
    adapterArchiveBytes: int
    adapterArchiveSha256: str
    encryptedArtifactBytes: int
    encryptedArtifactSha256: str
    artifactPath: str

    def toDict(self) -> dict[str, object]:
        return {
            "status": self.status,
            "exampleCounts": dict(self.exampleCounts),
            "iterations": self.iterations,
            "adapterFileCount": self.adapterFileCount,
            "adapterArchiveBytes": self.adapterArchiveBytes,
            "adapterArchiveSha256": self.adapterArchiveSha256,
            "encryptedArtifactBytes": self.encryptedArtifactBytes,
            "encryptedArtifactSha256": self.encryptedArtifactSha256,
            "artifactPath": self.artifactPath,
        }


@dataclass(frozen=True, slots=True)
class _ValidatedExecutable:
    path: Path
    trustedRoots: tuple[Path, ...]
    device: int
    inode: int
    sizeBytes: int
    mtimeNs: int
    sha256: str


@dataclass(frozen=True, slots=True)
class _PublishedArtifact:
    path: Path
    device: int
    inode: int
    sizeBytes: int
    mtimeNs: int


@dataclass(frozen=True, slots=True)
class _SplitAdmission:
    """The affirmative human-adjudication evidence a split manifest carries."""

    labelSource: str
    adjudicationVersion: str
    reviewerDecision: str


def _requireAdmissibleSplitManifest(
    manifest: dict[str, object], split: str
) -> _SplitAdmission:
    """Enforce the P3 label decision before any example reaches training.

    Human adjudication is the only source of final training labels. A split
    that is historical-only, derives from content filter v4, lacks the
    admission metadata, or carries labels from any other source is refused
    here, before plaintext reaches the training workspace and before any
    process runs.
    """
    if manifest.get("historicalOnly") is not False:
        raise TrainingInputError(
            "training split is marked historical-only or lacks the "
            "historicalOnly admission field; historical-preservation "
            "artifacts never train or validate the replacement"
        )
    if manifest.get("filterVersion") == "4":
        raise TrainingInputError(
            "training split derives from content filter v4; the P3 decision "
            "keeps filter-v4 splits as historical artifacts that never train "
            "or validate the replacement"
        )
    labelSource = manifest.get("labelSource")
    adjudicationVersion = manifest.get("adjudicationVersion")
    reviewerDecision = manifest.get("reviewerDecision")
    if (
        labelSource != LABEL_SOURCE_HUMAN
        or not isinstance(adjudicationVersion, str)
        or not adjudicationVersion
        or reviewerDecision != REVIEWER_DECISION_APPROVED
    ):
        raise TrainingInputError(
            "training split lacks an affirmative human-adjudicated label "
            "source; deterministic policy output may propose labels and "
            "never assigns final ones"
        )
    return _SplitAdmission(
        labelSource=labelSource,
        adjudicationVersion=adjudicationVersion,
        reviewerDecision=reviewerDecision,
    )


def _runProcessGroup(
    command: Sequence[str],
    *,
    cwd: str,
    env: Mapping[str, str],
    stdin: int,
    stdout: int,
    stderr: int,
    timeout: int,
    processFactory: ProcessFactory = subprocess.Popen,
) -> subprocess.CompletedProcess[str]:
    """Run a command in a new session and stop its full group on interruption."""
    process = processFactory(
        command,
        cwd=cwd,
        env=env,
        stdin=stdin,
        stdout=stdout,
        stderr=stderr,
        shell=False,
        start_new_session=True,
    )
    wait = getattr(process, "wait", None)
    if not callable(wait):
        raise TrainingProcessError("local MLX process handle is invalid")
    try:
        returnCode = wait(timeout=timeout)
    except BaseException as failure:
        try:
            _terminateProcessGroup(process)
        except TrainingProcessError as terminationError:
            raise terminationError from failure
        if isinstance(failure, (KeyboardInterrupt, SystemExit)):
            raise
        if isinstance(failure, subprocess.TimeoutExpired):
            raise TrainingProcessError("local MLX training timed out") from failure
        raise
    if not isinstance(returnCode, int) or isinstance(returnCode, bool):
        raise TrainingProcessError("local MLX training returned an invalid status")
    return subprocess.CompletedProcess(command, returnCode)


def _terminateProcessGroup(process: object) -> None:
    pid = getattr(process, "pid", None)
    wait = getattr(process, "wait", None)
    if (
        not isinstance(pid, int)
        or isinstance(pid, bool)
        or pid <= 1
        or pid == os.getpgrp()
        or not callable(wait)
    ):
        raise TrainingProcessError("local MLX process group is invalid")

    deadline = time.monotonic() + 7.0
    deferredError: OSError | None = None
    _signalProcessGroup(pid, signal.SIGTERM, deadline)
    try:
        wait(timeout=min(2.0, _remainingTerminationTime(deadline)))
    except (KeyboardInterrupt, SystemExit, subprocess.TimeoutExpired):
        pass
    except OSError as error:
        deferredError = error

    _signalProcessGroup(pid, signal.SIGKILL, deadline)

    while True:
        try:
            wait(timeout=_remainingTerminationTime(deadline))
            break
        except (KeyboardInterrupt, SystemExit):
            continue
        except (OSError, subprocess.TimeoutExpired) as error:
            raise TrainingProcessError(
                "local MLX process group termination failed"
            ) from error
    if deferredError is not None:
        raise TrainingProcessError(
            "local MLX process group termination failed"
        ) from deferredError


def _signalProcessGroup(pid: int, sentSignal: int, deadline: float) -> None:
    while True:
        _remainingTerminationTime(deadline)
        try:
            os.killpg(pid, sentSignal)
            return
        except (KeyboardInterrupt, SystemExit):
            continue
        except ProcessLookupError:
            return
        except OSError as error:
            raise TrainingProcessError(
                "local MLX process group termination failed"
            ) from error


def _remainingTerminationTime(deadline: float) -> float:
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TrainingProcessError("local MLX process group termination failed")
    return remaining


def runMemoryPolicyTraining(
    journalPaths: Mapping[str, Path | str],
    destination: Path | str,
    keyProvider: KeyProvider,
    *,
    adapterKeyProvider: KeyProvider,
    modelPath: Path | str,
    executablePath: Path | str = DEFAULT_MLX_EXECUTABLE,
    options: TrainingOptions | None = None,
    processRunner: ProcessRunner | None = None,
    storageMountPath: Path | str = DEFAULT_STORAGE_MOUNT,
    mountValidator: Callable[[Path], bool] = os.path.ismount,
    trustedExecutableRoots: Sequence[Path | str] = DEFAULT_TRUSTED_EXECUTABLE_ROOTS,
    tempRoot: Path | str | None = None,
) -> TrainingReceipt:
    """Train locally, then publish only an authenticated encrypted adapter.

    keyProvider decrypts the split journals (keyId trainingData.v1) and
    adapterKeyProvider encrypts the published adapter (keyId adapter.v1).
    Legacy (pre-keyId) split journals are historical-preservation artifacts
    and are refused here; re-encryption and historical verification read them
    through EncryptedJournal and verifyEncryptedAdapter directly.
    """
    if not callable(getattr(keyProvider, "getKey", None)):
        raise TypeError("keyProvider must provide getKey")
    if not callable(getattr(adapterKeyProvider, "getKey", None)):
        raise TypeError("adapterKeyProvider must provide getKey")
    if processRunner is not None and not callable(processRunner):
        raise TypeError("processRunner must be callable")
    selectedProcessRunner = _runProcessGroup if processRunner is None else processRunner
    selectedOptions = options if options is not None else TrainingOptions()
    if not isinstance(selectedOptions, TrainingOptions):
        raise TypeError("options must be TrainingOptions")

    destinationPath, approvedMount = _prepareDestination(
        destination,
        storageMountPath=storageMountPath,
        mountValidator=mountValidator,
    )
    _requireNoSymlinkComponents(destinationPath, approvedMount)
    executable = _trustedExecutable(executablePath, trustedExecutableRoots)
    sandboxExecutable = _validatedSandboxExecutable()
    model = _validatedModelPath(modelPath)
    inputs = _validatedJournalMapping(journalPaths)

    with _outputLock(destinationPath):
        return _runMemoryPolicyTrainingLocked(
            inputs=inputs,
            destinationPath=destinationPath,
            approvedMount=approvedMount,
            keyProvider=keyProvider,
            adapterKeyProvider=adapterKeyProvider,
            executable=executable,
            sandboxExecutable=sandboxExecutable,
            model=model,
            options=selectedOptions,
            processRunner=selectedProcessRunner,
            mountValidator=mountValidator,
            tempRoot=tempRoot,
        )


def _runMemoryPolicyTrainingLocked(
    *,
    inputs: dict[str, Path],
    destinationPath: Path,
    approvedMount: Path,
    keyProvider: KeyProvider,
    adapterKeyProvider: KeyProvider,
    executable: _ValidatedExecutable,
    sandboxExecutable: _ValidatedExecutable,
    model: Path,
    options: TrainingOptions,
    processRunner: ProcessRunner,
    mountValidator: Callable[[Path], bool],
    tempRoot: Path | str | None,
) -> TrainingReceipt:

    temporaryParent = _validatedTemporaryRoot(tempRoot)
    workspacePath: Path | None = None
    try:
        # Every split is loaded and admitted before any plaintext is written
        # to the workspace; an inadmissible split refuses the whole run
        # with zero training material on disk.
        splitExamples: dict[str, list[dict[str, object]]] = {}
        admissions: dict[str, _SplitAdmission] = {}
        exampleCounts: dict[str, int] = {}
        totalBytes = 0
        for split in _SPLITS:
            examples, serializedBytes, admission = _loadSplitExamples(
                inputs[split],
                split,
                keyProvider,
                storageMountPath=approvedMount,
                mountValidator=mountValidator,
            )
            totalBytes += serializedBytes
            if totalBytes > MAX_MATERIALIZED_BYTES:
                raise TrainingInputError("materialized training data limit exceeded")
            splitExamples[split] = examples
            admissions[split] = admission
            exampleCounts[split] = len(examples)
        if len(set(admissions.values())) != 1:
            raise TrainingInputError(
                "training splits disagree on their adjudication metadata; "
                "refusing to train from a mixed admission set"
            )
        admission = admissions["train"]

        workspacePath = Path(
            tempfile.mkdtemp(prefix="memoryOs-training-runner-", dir=temporaryParent)
        )
        os.chmod(workspacePath, 0o700)
        _requirePrivateDirectory(workspacePath)
        dataPath = _privateDirectory(workspacePath / "data")
        adapterPath = _privateDirectory(workspacePath / "adapter")
        homePath = _privateDirectory(workspacePath / "home")
        processTempPath = _privateDirectory(workspacePath / "tmp")
        for split in _SPLITS:
            _writeMlxJsonl(dataPath / f"{split}.jsonl", splitExamples[split])
        del splitExamples

        mlxCommand = _mlxArguments(
            executable.path,
            model,
            dataPath,
            adapterPath,
            options,
        )
        command = [
            str(sandboxExecutable.path),
            "-p",
            _sandboxProfile(workspacePath),
            *mlxCommand,
        ]
        environment = _subprocessEnvironment(homePath, processTempPath)
        _revalidateExecutable(executable)
        _revalidateExecutable(sandboxExecutable)
        try:
            completed = processRunner(
                command,
                cwd=str(workspacePath),
                env=environment,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=options.timeoutSeconds,
            )
        except (KeyboardInterrupt, SystemExit):
            raise
        except TrainingProcessError:
            raise
        except Exception as error:
            raise TrainingProcessError("local MLX training did not complete") from error
        returnCode = getattr(completed, "returncode", None)
        if not isinstance(returnCode, int) or isinstance(returnCode, bool):
            raise TrainingProcessError("local MLX training returned an invalid status")
        if returnCode != 0:
            raise TrainingProcessError("local MLX training failed")

        archivePath = workspacePath / "adapter.tar"
        archiveSha256, archiveBytes, adapterFileCount = _createAdapterArchive(
            adapterPath, archivePath
        )
        publishedArtifact = _encryptAndPublishAdapter(
            archivePath,
            archiveSha256,
            archiveBytes,
            destinationPath,
            approvedMount,
            adapterKeyProvider,
            mountValidator,
            admission=admission,
        )
        artifactPath = publishedArtifact.path
        try:
            verified = verifyEncryptedAdapter(
                artifactPath,
                adapterKeyProvider,
                storageMountPath=approvedMount,
                mountValidator=mountValidator,
            )
            if (
                verified["archiveSha256"] != archiveSha256
                or verified["archiveBytes"] != archiveBytes
            ):
                raise TrainingAuthenticationError(
                    "encrypted adapter verification failed"
                )
            artifactHash, artifactSize = _hashRegularFile(
                artifactPath, MAX_ENCRYPTED_ARTIFACT_BYTES
            )
        except BaseException as verificationError:
            try:
                _deletePublishedArtifact(publishedArtifact)
            except TrainingStorageError as cleanupError:
                raise cleanupError from verificationError
            raise
        return TrainingReceipt(
            status="trained",
            exampleCounts=exampleCounts,
            iterations=options.iterations,
            adapterFileCount=adapterFileCount,
            adapterArchiveBytes=archiveBytes,
            adapterArchiveSha256=archiveSha256,
            encryptedArtifactBytes=artifactSize,
            encryptedArtifactSha256=artifactHash,
            artifactPath=str(artifactPath),
        )
    finally:
        if workspacePath is not None:
            try:
                shutil.rmtree(workspacePath)
            except FileNotFoundError:
                pass
            except OSError as error:
                raise TrainingStorageError(
                    "private training data cleanup failed"
                ) from error


def verifyEncryptedAdapter(
    artifactPath: Path | str,
    keyProvider: KeyProvider,
    *,
    legacyKeyProvider: KeyProvider | None = None,
    storageMountPath: Path | str = DEFAULT_STORAGE_MOUNT,
    mountValidator: Callable[[Path], bool] = os.path.ismount,
) -> dict[str, object]:
    """Authenticate an adapter artifact in memory without publishing plaintext.

    keyProvider holds the adapter key (keyId adapter.v1). A legacy artifact
    without a keyId verifies only when legacyKeyProvider supplies the shared
    key that encrypted it.
    """
    if not callable(getattr(keyProvider, "getKey", None)):
        raise TypeError("keyProvider must provide getKey")
    if legacyKeyProvider is not None and not callable(
        getattr(legacyKeyProvider, "getKey", None)
    ):
        raise TypeError("legacyKeyProvider must provide getKey")
    path, _ = _validatedMountedFile(
        artifactPath,
        storageMountPath=storageMountPath,
        mountValidator=mountValidator,
        maxBytes=MAX_ENCRYPTED_ARTIFACT_BYTES,
    )
    try:
        payload = _readBoundedRegularFile(path, MAX_ENCRYPTED_ARTIFACT_BYTES)
        envelope = json.loads(payload.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise TrainingInputError("encrypted adapter envelope is malformed") from error
    if not isinstance(envelope, dict):
        raise TrainingInputError("encrypted adapter envelope is malformed")
    version = envelope.get("version")
    baseFields = {
        "algorithm",
        "archiveBytes",
        "archiveSha256",
        "ciphertext",
        "format",
        "nonce",
        "version",
    }
    if version == _ARTIFACT_VERSION_LEGACY:
        expectedFields = baseFields
    elif version == _ARTIFACT_VERSION:
        expectedFields = baseFields | {
            "keyId",
            "labelSource",
            "adjudicationVersion",
            "reviewerDecision",
            "historicalOnly",
        }
    else:
        raise TrainingInputError("encrypted adapter envelope is invalid")
    if set(envelope) != expectedFields:
        raise TrainingInputError("encrypted adapter envelope is malformed")
    archiveHash = envelope.get("archiveSha256")
    archiveBytes = envelope.get("archiveBytes")
    if (
        envelope.get("format") != _ARTIFACT_FORMAT
        or envelope.get("algorithm") != "AES-256-GCM"
        or not isinstance(archiveHash, str)
        or len(archiveHash) != 64
        or any(character not in "0123456789abcdef" for character in archiveHash)
        or not isinstance(archiveBytes, int)
        or isinstance(archiveBytes, bool)
        or not 0 < archiveBytes <= MAX_ADAPTER_ARCHIVE_BYTES
    ):
        raise TrainingInputError("encrypted adapter envelope is invalid")
    metadata: dict[str, object] | None = None
    if version == _ARTIFACT_VERSION_LEGACY:
        if legacyKeyProvider is None:
            raise TrainingInputError(
                "legacy adapter envelope has no keyId; pass the legacy key "
                "provider for the shared journal key or migrate the artifact"
            )
        key = _getKey(legacyKeyProvider)
        associatedData = _artifactAssociatedData(archiveHash, archiveBytes)
    else:
        keyId = envelope.get("keyId")
        if keyId != ADAPTER_KEY_ID:
            raise TrainingAuthenticationError(
                f"encrypted adapter envelope carries keyId '{keyId}' instead "
                f"of '{ADAPTER_KEY_ID}'; refusing to decrypt across purposes"
            )
        labelSource = envelope.get("labelSource")
        adjudicationVersion = envelope.get("adjudicationVersion")
        reviewerDecision = envelope.get("reviewerDecision")
        historicalOnly = envelope.get("historicalOnly")
        if (
            not isinstance(labelSource, str)
            or not labelSource
            or not isinstance(historicalOnly, bool)
            or not (adjudicationVersion is None or isinstance(adjudicationVersion, str))
            or not (reviewerDecision is None or isinstance(reviewerDecision, str))
        ):
            raise TrainingInputError("encrypted adapter envelope is invalid")
        metadata = {
            "labelSource": labelSource,
            "adjudicationVersion": adjudicationVersion,
            "reviewerDecision": reviewerDecision,
            "historicalOnly": historicalOnly,
        }
        key = _getKey(keyProvider)
        associatedData = _artifactAssociatedDataV2(
            archiveHash,
            archiveBytes,
            labelSource=labelSource,
            adjudicationVersion=adjudicationVersion,
            reviewerDecision=reviewerDecision,
            historicalOnly=historicalOnly,
        )
    try:
        nonceValue = envelope["nonce"]
        ciphertextValue = envelope["ciphertext"]
        if not isinstance(nonceValue, str) or not isinstance(ciphertextValue, str):
            raise TypeError
        if len(ciphertextValue) > ((MAX_ADAPTER_ARCHIVE_BYTES + 18) // 3) * 4:
            raise TrainingInputError("encrypted adapter ciphertext limit exceeded")
        nonce = base64.b64decode(nonceValue, validate=True)
        ciphertext = base64.b64decode(ciphertextValue, validate=True)
        if len(nonce) != _NONCE_BYTES:
            raise ValueError
        plaintext = AESGCM(key).decrypt(nonce, ciphertext, associatedData)
    except TrainingRunnerError:
        raise
    except InvalidTag as error:
        raise TrainingAuthenticationError(
            "encrypted adapter authentication failed"
        ) from error
    except (binascii.Error, TypeError, ValueError) as error:
        raise TrainingInputError("encrypted adapter envelope is malformed") from error
    if len(plaintext) != archiveBytes:
        raise TrainingAuthenticationError(
            "encrypted adapter length verification failed"
        )
    if hashlib.sha256(plaintext).hexdigest() != archiveHash:
        raise TrainingAuthenticationError("encrypted adapter hash verification failed")
    result: dict[str, object] = {
        "archiveSha256": archiveHash,
        "archiveBytes": archiveBytes,
    }
    if metadata is not None:
        result.update(metadata)
    return result


def _boundedInteger(name: str, value: int, minimum: int, maximum: int) -> None:
    if (
        not isinstance(value, int)
        or isinstance(value, bool)
        or not minimum <= value <= maximum
    ):
        raise TrainingInputError(f"{name} is outside the allowed range")


def _validatedJournalMapping(
    journalPaths: Mapping[str, Path | str],
) -> dict[str, Path]:
    if not isinstance(journalPaths, Mapping) or set(journalPaths) != set(_SPLITS):
        raise TrainingInputError(
            "training journals must contain train, valid, and test"
        )
    result: dict[str, Path] = {}
    for split in _SPLITS:
        value = journalPaths[split]
        if not isinstance(value, (str, os.PathLike)):
            raise TrainingInputError("training journal path is invalid")
        result[split] = Path(value)
    return result


def _loadSplitExamples(
    journalPath: Path,
    split: str,
    keyProvider: KeyProvider,
    *,
    storageMountPath: Path,
    mountValidator: Callable[[Path], bool],
) -> tuple[list[dict[str, object]], int, _SplitAdmission]:
    path, approvedMount = _validatedMountedFile(
        journalPath,
        storageMountPath=storageMountPath,
        mountValidator=mountValidator,
        maxBytes=MAX_SPLIT_JOURNAL_BYTES,
    )
    # allowLegacyEnvelopes=False: legacy (pre-keyId) split journals are
    # historical-preservation artifacts under the P3 decision and never
    # reach training; the journal layer refuses them before decryption.
    journal = EncryptedJournal(
        path=path,
        keyProvider=keyProvider,
        primaryKeyId=TRAINING_DATA_KEY_ID,
        allowLegacyEnvelopes=False,
        storageMountPath=approvedMount,
        mountValidator=mountValidator,
        maxJournalBytes=MAX_SPLIT_JOURNAL_BYTES,
    )
    try:
        records = _readJournalRecords(journal)
    except KeyUnavailableError:
        raise
    except JournalError as error:
        raise TrainingInputError("encrypted training journal is invalid") from error
    if not 2 <= len(records) <= MAX_BATCH_RECORDS + 1:
        raise TrainingInputError("encrypted training journal has invalid record count")
    manifest = records[-1]
    batches = records[:-1]
    if (
        manifest.get("recordId") != f"split:{split}:manifest"
        or manifest.get("format") != _BATCH_FORMAT
        or manifest.get("version") != _BATCH_VERSION
        or manifest.get("split") != split
    ):
        raise TrainingInputError("encrypted training manifest is invalid")
    admission = _requireAdmissibleSplitManifest(manifest, split)
    batchIds = manifest.get("batchIds")
    batchMetadata = manifest.get("batchMetadata")
    exampleCount = manifest.get("exampleCount")
    if (
        not isinstance(batchIds, list)
        or not isinstance(batchMetadata, list)
        or len(batchIds) != len(batches)
        or len(batchMetadata) != len(batches)
        or not isinstance(exampleCount, int)
        or isinstance(exampleCount, bool)
        or not 1 <= exampleCount <= MAX_EXAMPLES
    ):
        raise TrainingInputError("encrypted training manifest counts are invalid")

    examples: list[dict[str, object]] = []
    serializedBytes = 0
    for index, batch in enumerate(batches):
        expectedMetadata = _validatedBatch(batch, split, index)
        if batchIds[index] != batch.get("recordId"):
            raise TrainingInputError("encrypted training batch order is invalid")
        if batchMetadata[index] != expectedMetadata:
            raise TrainingInputError("encrypted training batch metadata is invalid")
        batchExamples = batch["examples"]
        assert isinstance(batchExamples, list)
        for example in batchExamples:
            serialized = _validatedExample(example)
            serializedBytes += len(serialized) + 1
            if serializedBytes > MAX_MATERIALIZED_BYTES:
                raise TrainingInputError("materialized training data limit exceeded")
            assert isinstance(example, dict)
            examples.append(example)
            if len(examples) > MAX_EXAMPLES:
                raise TrainingInputError("training example count limit exceeded")
    if len(examples) != exampleCount:
        raise TrainingInputError("encrypted training example count does not match")
    return examples, serializedBytes, admission


def _validatedBatch(
    batch: dict[str, object], split: str, expectedIndex: int
) -> dict[str, object]:
    if not isinstance(batch, dict):
        raise TrainingInputError("encrypted training batch is invalid")
    examples = batch.get("examples")
    payloadHash = batch.get("payloadSha256")
    if (
        batch.get("format") != _BATCH_FORMAT
        or batch.get("version") != _BATCH_VERSION
        or batch.get("split") != split
        or batch.get("batchIndex") != expectedIndex
        or not isinstance(examples, list)
        or not examples
        or len(examples) > 64
        or not isinstance(payloadHash, str)
    ):
        raise TrainingInputError("encrypted training batch is invalid")
    payload = {
        "format": _BATCH_FORMAT,
        "version": _BATCH_VERSION,
        "split": split,
        "batchIndex": expectedIndex,
        "examples": examples,
    }
    payloadBytes = _jsonBytes(payload)
    calculatedHash = hashlib.sha256(payloadBytes).hexdigest()
    expectedRecordId = f"split:{split}:{expectedIndex:06d}:{calculatedHash}"
    if payloadHash != calculatedHash or batch.get("recordId") != expectedRecordId:
        raise TrainingInputError("encrypted training batch hash is invalid")
    return {
        "recordId": expectedRecordId,
        "batchIndex": expectedIndex,
        "exampleCount": len(examples),
        "payloadSha256": calculatedHash,
        "serializedBytes": len(_jsonBytes(batch)),
    }


def _validatedExample(example: object) -> bytes:
    if not isinstance(example, dict) or set(example) != {"messages"}:
        raise TrainingInputError("training example is invalid")
    messages = example.get("messages")
    if not isinstance(messages, list) or len(messages) != 3:
        raise TrainingInputError("training example messages are invalid")
    expectedRoles = ("system", "user", "assistant")
    for message, expectedRole in zip(messages, expectedRoles, strict=True):
        if (
            not isinstance(message, dict)
            or set(message) != {"role", "content"}
            or message.get("role") != expectedRole
            or not isinstance(message.get("content"), str)
            or not message["content"]
        ):
            raise TrainingInputError("training example message is invalid")
    serialized = _jsonBytes(example)
    if len(serialized) > MAX_EXAMPLE_BYTES:
        raise TrainingInputError("training example size limit exceeded")
    return serialized


def _writeMlxJsonl(path: Path, examples: list[dict[str, object]]) -> None:
    descriptor = -1
    try:
        descriptor = os.open(
            path,
            os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
            0o600,
        )
        _hardenDescriptorMode(descriptor)
        for example in examples:
            _writeAll(descriptor, _jsonBytes(example) + b"\n")
        os.fsync(descriptor)
    except OSError as error:
        raise TrainingStorageError(
            "private training data could not be written"
        ) from error
    finally:
        if descriptor >= 0:
            os.close(descriptor)


def _mlxArguments(
    executable: Path,
    modelPath: Path,
    dataPath: Path,
    adapterPath: Path,
    options: TrainingOptions,
) -> list[str]:
    command = [
        str(executable),
        "--model",
        str(modelPath),
        "--train",
        "--test",
        "--data",
        str(dataPath),
        "--fine-tune-type",
        "lora",
        "--optimizer",
        "adamw",
        "--mask-prompt",
        "--num-layers",
        str(options.numLayers),
        "--batch-size",
        str(options.batchSize),
        "--iters",
        str(options.iterations),
        "--val-batches",
        str(options.validationBatches),
        "--learning-rate",
        format(options.learningRate, ".12g"),
        "--steps-per-report",
        str(options.stepsPerReport),
        "--steps-per-eval",
        str(options.stepsPerEval),
        "--adapter-path",
        str(adapterPath),
        "--save-every",
        str(options.saveEvery),
        "--test-batches",
        str(options.testBatches),
        "--max-seq-length",
        str(options.maxSequenceLength),
        "--seed",
        str(options.seed),
    ]
    if options.gradientCheckpointing:
        command.append("--grad-checkpoint")
    return command


def _sandboxProfile(workspacePath: Path) -> str:
    """Deny network and all file writes except the named training paths.

    The allow rules follow the deny rules; SBPL applies the last matching
    rule. Writes stay inside the private workspace (data, adapter, HOME, and
    TMPDIR all live under it), the per-user Darwin temp and cache
    directories the Metal and MLX runtime uses, and /dev/null.
    """
    rules = [
        "(version 1)",
        "(allow default)",
        "(deny network*)",
        "(deny file-write*)",
        f'(allow file-write* (subpath "{_sandboxPathText(workspacePath)}"))',
    ]
    for directory in _darwinUserDirectories():
        rules.append(f'(allow file-write* (subpath "{_sandboxPathText(directory)}"))')
    rules.append('(allow file-write* (literal "/dev/null"))')
    return "".join(rules)


def _sandboxPathText(path: Path) -> str:
    text = str(path)
    if '"' in text or "\\" in text or any(ord(char) < 32 for char in text):
        raise TrainingInputError(
            "sandbox path contains characters the profile cannot quote safely"
        )
    return text.rstrip("/") if text != "/" else text


def _darwinUserDirectories() -> list[Path]:
    directories: list[Path] = []
    for name in _DARWIN_USER_DIRECTORY_NAMES:
        if name not in os.confstr_names:
            continue
        try:
            value = os.confstr(name)
        except OSError:
            continue
        if value:
            directories.append(Path(value.rstrip("/")))
    return directories


def _subprocessEnvironment(homePath: Path, tempPath: Path) -> dict[str, str]:
    return {
        "PATH": "/opt/homebrew/bin:/usr/bin:/bin:/usr/sbin:/sbin",
        "HOME": str(homePath),
        "TMPDIR": str(tempPath),
        "LANG": "C.UTF-8",
        "LC_ALL": "C",
        "PYTHONNOUSERSITE": "1",
        "TOKENIZERS_PARALLELISM": "false",
        "WANDB_DISABLED": "true",
        "WANDB_MODE": "disabled",
        "HF_HUB_DISABLE_TELEMETRY": "1",
        "HF_HUB_OFFLINE": "1",
        "HF_DATASETS_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "DO_NOT_TRACK": "1",
        "NO_PROXY": "*",
        "no_proxy": "*",
    }


def _createAdapterArchive(adapterPath: Path, archivePath: Path) -> tuple[str, int, int]:
    files = _adapterFiles(adapterPath)
    descriptor = -1
    try:
        descriptor = os.open(
            archivePath,
            os.O_RDWR | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
            0o600,
        )
        _hardenDescriptorMode(descriptor)
        with os.fdopen(os.dup(descriptor), "w+b") as target:
            with tarfile.open(
                fileobj=target, mode="w", format=tarfile.GNU_FORMAT
            ) as archive:
                for relativePath, sourcePath, expectedDetails in files:
                    sourceDescriptor = os.open(sourcePath, os.O_RDONLY | os.O_NOFOLLOW)
                    try:
                        openedDetails = os.fstat(sourceDescriptor)
                        if (
                            not stat.S_ISREG(openedDetails.st_mode)
                            or openedDetails.st_nlink != 1
                            or _fileIdentity(openedDetails)
                            != _fileIdentity(expectedDetails)
                        ):
                            raise TrainingInputError(
                                "adapter file changed during archive"
                            )
                        info = tarfile.TarInfo(relativePath.as_posix())
                        info.size = openedDetails.st_size
                        info.mode = 0o600
                        info.mtime = 0
                        info.uid = 0
                        info.gid = 0
                        info.uname = ""
                        info.gname = ""
                        with os.fdopen(os.dup(sourceDescriptor), "rb") as source:
                            archive.addfile(info, source)
                        if _fileIdentity(os.fstat(sourceDescriptor)) != _fileIdentity(
                            openedDetails
                        ):
                            raise TrainingInputError(
                                "adapter file changed during archive"
                            )
                    finally:
                        os.close(sourceDescriptor)
            target.flush()
            os.fsync(target.fileno())
        details = os.fstat(descriptor)
        if not 0 < details.st_size <= MAX_ADAPTER_ARCHIVE_BYTES:
            raise TrainingInputError("adapter archive size limit exceeded")
    except TrainingRunnerError:
        raise
    except (OSError, tarfile.TarError) as error:
        raise TrainingStorageError("adapter archive could not be created") from error
    finally:
        if descriptor >= 0:
            os.close(descriptor)
    archiveHash, archiveBytes = _hashRegularFile(archivePath, MAX_ADAPTER_ARCHIVE_BYTES)
    return archiveHash, archiveBytes, len(files)


def _adapterFiles(adapterPath: Path) -> list[tuple[Path, Path, os.stat_result]]:
    files: list[tuple[Path, Path, os.stat_result]] = []
    totalBytes = 0
    for currentRoot, directoryNames, fileNames in os.walk(
        adapterPath, topdown=True, followlinks=False
    ):
        current = Path(currentRoot)
        for name in [*directoryNames, *fileNames]:
            candidate = current / name
            details = candidate.lstat()
            if stat.S_ISLNK(details.st_mode):
                raise TrainingInputError("adapter output cannot contain symlinks")
            if name in directoryNames and not stat.S_ISDIR(details.st_mode):
                raise TrainingInputError("adapter directory entry is invalid")
        for name in fileNames:
            source = current / name
            details = source.lstat()
            if not stat.S_ISREG(details.st_mode) or details.st_nlink != 1:
                raise TrainingInputError("adapter output must contain regular files")
            if details.st_size > MAX_ADAPTER_FILE_BYTES:
                raise TrainingInputError("adapter file size limit exceeded")
            relative = source.relative_to(adapterPath)
            if len(relative.as_posix().encode("utf-8")) > 240:
                raise TrainingInputError("adapter file path is too long")
            totalBytes += details.st_size
            if totalBytes > MAX_ADAPTER_ARCHIVE_BYTES:
                raise TrainingInputError("adapter content size limit exceeded")
            files.append((relative, source, details))
            if len(files) > MAX_ADAPTER_FILES:
                raise TrainingInputError("adapter file count limit exceeded")
    if not files:
        raise TrainingInputError("MLX did not create adapter files")
    files.sort(key=lambda item: item[0].as_posix().encode("utf-8"))
    return files


def _encryptAndPublishAdapter(
    archivePath: Path,
    archiveHash: str,
    archiveBytes: int,
    destinationPath: Path,
    approvedMount: Path,
    keyProvider: KeyProvider,
    mountValidator: Callable[[Path], bool],
    *,
    admission: _SplitAdmission,
) -> _PublishedArtifact:
    plaintext = _readBoundedRegularFile(archivePath, MAX_ADAPTER_ARCHIVE_BYTES)
    if (
        len(plaintext) != archiveBytes
        or hashlib.sha256(plaintext).hexdigest() != archiveHash
    ):
        raise TrainingAuthenticationError("adapter archive changed before encryption")
    nonce = os.urandom(_NONCE_BYTES)
    ciphertext = AESGCM(_getKey(keyProvider)).encrypt(
        nonce,
        plaintext,
        _artifactAssociatedDataV2(
            archiveHash,
            archiveBytes,
            labelSource=admission.labelSource,
            adjudicationVersion=admission.adjudicationVersion,
            reviewerDecision=admission.reviewerDecision,
            historicalOnly=False,
        ),
    )
    envelope = {
        "format": _ARTIFACT_FORMAT,
        "version": _ARTIFACT_VERSION,
        "algorithm": "AES-256-GCM",
        "keyId": ADAPTER_KEY_ID,
        "archiveSha256": archiveHash,
        "archiveBytes": archiveBytes,
        "labelSource": admission.labelSource,
        "adjudicationVersion": admission.adjudicationVersion,
        "reviewerDecision": admission.reviewerDecision,
        "historicalOnly": False,
        "nonce": base64.b64encode(nonce).decode("ascii"),
        "ciphertext": base64.b64encode(ciphertext).decode("ascii"),
    }
    encoded = _jsonBytes(envelope) + b"\n"
    if len(encoded) > MAX_ENCRYPTED_ARTIFACT_BYTES:
        raise TrainingInputError("encrypted adapter size limit exceeded")
    artifactPath = destinationPath / f"memoryPolicyAdapter-{archiveHash}.encrypted.json"
    if not mountValidator(approvedMount):
        raise TrainingStorageError("approved storage root is not mounted")
    return _publishExclusive(artifactPath, encoded)


def _artifactAssociatedData(archiveHash: str, archiveBytes: int) -> bytes:
    return _jsonBytes(
        {
            "format": _ARTIFACT_FORMAT,
            "version": _ARTIFACT_VERSION_LEGACY,
            "algorithm": "AES-256-GCM",
            "archiveSha256": archiveHash,
            "archiveBytes": archiveBytes,
        }
    )


def _artifactAssociatedDataV2(
    archiveHash: str,
    archiveBytes: int,
    *,
    labelSource: str,
    adjudicationVersion: str | None,
    reviewerDecision: str | None,
    historicalOnly: bool,
) -> bytes:
    """Version-2 adapter AAD; the admission metadata is authenticated with it."""
    return _jsonBytes(
        {
            "format": _ARTIFACT_FORMAT,
            "version": _ARTIFACT_VERSION,
            "algorithm": "AES-256-GCM",
            "keyId": ADAPTER_KEY_ID,
            "archiveSha256": archiveHash,
            "archiveBytes": archiveBytes,
            "labelSource": labelSource,
            "adjudicationVersion": adjudicationVersion,
            "reviewerDecision": reviewerDecision,
            "historicalOnly": historicalOnly,
        }
    )


def _getKey(keyProvider: KeyProvider) -> bytes:
    try:
        key = keyProvider.getKey()
    except KeyUnavailableError:
        raise
    except Exception as error:
        raise KeyUnavailableError("journal key is unavailable") from error
    if not isinstance(key, bytes) or len(key) != _KEY_BYTES:
        raise KeyUnavailableError("journal key must contain exactly 32 bytes")
    return key


def _publishExclusive(path: Path, encoded: bytes) -> _PublishedArtifact:
    parentDescriptor = -1
    temporaryDescriptor = -1
    temporaryName = f".{path.name}.{uuid.uuid4().hex}.tmp"
    try:
        parentDescriptor = os.open(
            path.parent, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
        )
        try:
            existing = os.stat(
                path.name, dir_fd=parentDescriptor, follow_symlinks=False
            )
        except FileNotFoundError:
            existing = None
        if existing is not None:
            raise FileExistsError("encrypted adapter output already exists")
        temporaryDescriptor = os.open(
            temporaryName,
            os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
            0o600,
            dir_fd=parentDescriptor,
        )
        _hardenDescriptorMode(temporaryDescriptor)
        _writeAll(temporaryDescriptor, encoded)
        os.fsync(temporaryDescriptor)
        os.close(temporaryDescriptor)
        temporaryDescriptor = -1
        os.replace(
            temporaryName,
            path.name,
            src_dir_fd=parentDescriptor,
            dst_dir_fd=parentDescriptor,
        )
        publishedDetails = os.stat(
            path.name,
            dir_fd=parentDescriptor,
            follow_symlinks=False,
        )
        if (
            not stat.S_ISREG(publishedDetails.st_mode)
            or publishedDetails.st_nlink != 1
            or publishedDetails.st_size != len(encoded)
        ):
            raise TrainingStorageError("encrypted adapter publication is unsafe")
        os.fsync(parentDescriptor)
        return _PublishedArtifact(
            path=path,
            device=publishedDetails.st_dev,
            inode=publishedDetails.st_ino,
            sizeBytes=publishedDetails.st_size,
            mtimeNs=publishedDetails.st_mtime_ns,
        )
    except FileExistsError:
        raise
    except OSError as error:
        raise TrainingStorageError(
            "encrypted adapter could not be published"
        ) from error
    finally:
        if temporaryDescriptor >= 0:
            os.close(temporaryDescriptor)
        if parentDescriptor >= 0:
            try:
                os.unlink(temporaryName, dir_fd=parentDescriptor)
            except FileNotFoundError:
                pass
            except OSError:
                pass
            os.close(parentDescriptor)


@contextmanager
def _outputLock(destinationPath: Path):
    directoryDescriptor = -1
    lockDescriptor = -1
    try:
        directoryDescriptor = os.open(
            destinationPath, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
        )
        lockDescriptor = os.open(
            ".trainMemoryPolicy.lock",
            os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW,
            0o600,
            dir_fd=directoryDescriptor,
        )
        details = os.fstat(lockDescriptor)
        if not stat.S_ISREG(details.st_mode) or details.st_nlink != 1:
            raise TrainingStorageError("training output lock is unsafe")
        _hardenDescriptorMode(lockDescriptor)
        fcntl.flock(lockDescriptor, fcntl.LOCK_EX)
        yield
    except TrainingRunnerError:
        raise
    except OSError as error:
        raise TrainingStorageError("training output lock is unavailable") from error
    finally:
        if lockDescriptor >= 0:
            try:
                fcntl.flock(lockDescriptor, fcntl.LOCK_UN)
            finally:
                os.close(lockDescriptor)
        if directoryDescriptor >= 0:
            os.close(directoryDescriptor)


def _validatedMountedFile(
    pathValue: Path | str,
    *,
    storageMountPath: Path | str,
    mountValidator: Callable[[Path], bool],
    maxBytes: int,
) -> tuple[Path, Path]:
    if not callable(mountValidator):
        raise TypeError("mountValidator must be callable")
    mount = Path(storageMountPath)
    path = Path(pathValue)
    try:
        if not mount.is_absolute() or stat.S_ISLNK(mount.lstat().st_mode):
            raise TrainingInputError("approved storage root is invalid")
        approvedMount = mount.resolve(strict=True)
        if not approvedMount.is_dir() or not mountValidator(approvedMount):
            raise TrainingStorageError("approved storage root is not mounted")
        if not path.is_absolute() or stat.S_ISLNK(path.lstat().st_mode):
            raise TrainingInputError("encrypted input path is invalid")
        resolved = path.resolve(strict=True)
        if not resolved.is_relative_to(approvedMount):
            raise TrainingInputError("encrypted input is outside approved storage")
        _requireNoSymlinkComponents(resolved, approvedMount)
        details = path.stat()
        if not stat.S_ISREG(details.st_mode) or not 0 < details.st_size <= maxBytes:
            raise TrainingInputError("encrypted input file is invalid")
        return resolved, approvedMount
    except TrainingRunnerError:
        raise
    except OSError as error:
        raise TrainingStorageError("encrypted input cannot be inspected") from error


def _requireNoSymlinkComponents(path: Path, anchor: Path) -> None:
    try:
        relativeParts = path.relative_to(anchor).parts
    except ValueError as error:
        raise TrainingInputError("path is outside its approved root") from error
    candidate = anchor
    if stat.S_ISLNK(candidate.lstat().st_mode):
        raise TrainingInputError("approved path cannot contain symlinks")
    for part in relativeParts:
        candidate /= part
        if stat.S_ISLNK(candidate.lstat().st_mode):
            raise TrainingInputError("approved path cannot contain symlinks")


def _trustedExecutable(
    executablePath: Path | str, trustedRoots: Sequence[Path | str]
) -> _ValidatedExecutable:
    path = Path(executablePath)
    if not path.is_absolute() or not trustedRoots:
        raise TrainingInputError("MLX executable path is untrusted")
    try:
        resolved = path.resolve(strict=True)
        roots = tuple(Path(root).resolve(strict=True) for root in trustedRoots)
    except OSError as error:
        raise TrainingInputError("MLX executable path is unavailable") from error
    matchingRoots = tuple(root for root in roots if resolved.is_relative_to(root))
    if not matchingRoots:
        raise TrainingInputError("MLX executable path is untrusted")
    _validateExecutableParents(resolved, matchingRoots)
    details, executableHash = _executableFingerprint(resolved)
    return _ValidatedExecutable(
        path=resolved,
        trustedRoots=matchingRoots,
        device=details.st_dev,
        inode=details.st_ino,
        sizeBytes=details.st_size,
        mtimeNs=details.st_mtime_ns,
        sha256=executableHash,
    )


def _validatedSandboxExecutable(
    executablePath: Path | str | None = None,
) -> _ValidatedExecutable:
    path = (
        Path(executablePath)
        if executablePath is not None
        else DEFAULT_SANDBOX_EXECUTABLE
    )
    if path != Path("/usr/bin/sandbox-exec"):
        raise TrainingInputError("network sandbox executable is untrusted")
    try:
        if stat.S_ISLNK(path.lstat().st_mode):
            raise TrainingInputError("network sandbox executable is untrusted")
        resolvedParent = path.parent.resolve(strict=True)
    except TrainingRunnerError:
        raise
    except OSError as error:
        raise TrainingInputError("network sandbox executable is unavailable") from error
    _validateExecutableParents(path, (resolvedParent,))
    details, executableHash = _executableFingerprint(path)
    return _ValidatedExecutable(
        path=path,
        trustedRoots=(resolvedParent,),
        device=details.st_dev,
        inode=details.st_ino,
        sizeBytes=details.st_size,
        mtimeNs=details.st_mtime_ns,
        sha256=executableHash,
    )


def _revalidateExecutable(executable: _ValidatedExecutable) -> None:
    _validateExecutableParents(executable.path, executable.trustedRoots)
    details, executableHash = _executableFingerprint(executable.path)
    if (
        details.st_dev != executable.device
        or details.st_ino != executable.inode
        or details.st_size != executable.sizeBytes
        or details.st_mtime_ns != executable.mtimeNs
        or executableHash != executable.sha256
    ):
        raise TrainingInputError("MLX executable changed before launch")


def _validateExecutableParents(path: Path, trustedRoots: Sequence[Path]) -> None:
    root = max(trustedRoots, key=lambda candidate: len(candidate.parts))
    try:
        relativeParts = path.parent.relative_to(root).parts
    except ValueError as error:
        raise TrainingInputError("MLX executable path is untrusted") from error
    candidate = root
    for part in (None, *relativeParts):
        if part is not None:
            candidate /= part
        try:
            details = candidate.lstat()
        except OSError as error:
            raise TrainingInputError("MLX executable parent is unavailable") from error
        if (
            stat.S_ISLNK(details.st_mode)
            or not stat.S_ISDIR(details.st_mode)
            or details.st_mode & 0o022
            or details.st_uid not in {0, os.getuid()}
        ):
            raise TrainingInputError("MLX executable parent permissions are unsafe")


def _executableFingerprint(path: Path) -> tuple[os.stat_result, str]:
    descriptor = -1
    try:
        descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
        before = os.fstat(descriptor)
        if (
            not stat.S_ISREG(before.st_mode)
            or before.st_nlink != 1
            or before.st_mode & 0o022
            or not before.st_mode & 0o111
            or not 0 < before.st_size <= MAX_EXECUTABLE_BYTES
        ):
            raise TrainingInputError("MLX executable path is untrusted")
        digest = hashlib.sha256()
        totalBytes = 0
        while True:
            remaining = MAX_EXECUTABLE_BYTES + 1 - totalBytes
            chunk = os.read(descriptor, min(1024 * 1024, remaining))
            if not chunk:
                break
            totalBytes += len(chunk)
            if totalBytes > MAX_EXECUTABLE_BYTES:
                raise TrainingInputError("MLX executable size limit exceeded")
            digest.update(chunk)
        after = os.fstat(descriptor)
        if _fileIdentity(before) != _fileIdentity(after) or totalBytes != after.st_size:
            raise TrainingInputError("MLX executable changed during validation")
        return after, digest.hexdigest()
    except TrainingRunnerError:
        raise
    except OSError as error:
        raise TrainingInputError("MLX executable cannot be validated") from error
    finally:
        if descriptor >= 0:
            os.close(descriptor)


def _validatedModelPath(modelPath: Path | str) -> Path:
    path = Path(modelPath)
    try:
        if not path.is_absolute() or stat.S_ISLNK(path.lstat().st_mode):
            raise TrainingInputError("model path is invalid")
        resolved = path.resolve(strict=True)
        if not resolved.is_dir():
            raise TrainingInputError("model path must be a directory")
        return resolved
    except TrainingRunnerError:
        raise
    except OSError as error:
        raise TrainingInputError("model path is unavailable") from error


def _validatedTemporaryRoot(tempRoot: Path | str | None) -> str | None:
    if tempRoot is None:
        return None
    path = Path(tempRoot)
    try:
        if stat.S_ISLNK(path.lstat().st_mode):
            raise TrainingInputError("temporary root cannot be a symlink")
        resolved = path.resolve(strict=True)
        if not resolved.is_dir():
            raise TrainingInputError("temporary root must be a directory")
        return str(resolved)
    except TrainingRunnerError:
        raise
    except OSError as error:
        raise TrainingStorageError("temporary root is unavailable") from error


def _privateDirectory(path: Path) -> Path:
    try:
        path.mkdir(mode=0o700)
        os.chmod(path, 0o700)
        _requirePrivateDirectory(path)
        return path
    except TrainingRunnerError:
        raise
    except OSError as error:
        raise TrainingStorageError(
            "private training directory is unavailable"
        ) from error


def _requirePrivateDirectory(path: Path) -> None:
    details = path.lstat()
    if stat.S_ISLNK(details.st_mode) or not stat.S_ISDIR(details.st_mode):
        raise TrainingStorageError("private training directory is unsafe")
    if stat.S_IMODE(details.st_mode) != 0o700:
        raise TrainingStorageError("private training directory mode is unsafe")


def _readBoundedRegularFile(path: Path, maxBytes: int) -> bytes:
    descriptor = -1
    try:
        descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
        before = os.fstat(descriptor)
        if (
            not stat.S_ISREG(before.st_mode)
            or before.st_nlink != 1
            or not 0 <= before.st_size <= maxBytes
        ):
            raise TrainingInputError("file is not a bounded regular file")
        chunks: list[bytes] = []
        total = 0
        while True:
            chunk = os.read(descriptor, min(1024 * 1024, maxBytes + 1 - total))
            if not chunk:
                break
            chunks.append(chunk)
            total += len(chunk)
            if total > maxBytes:
                raise TrainingInputError("file size limit exceeded")
        after = os.fstat(descriptor)
        if _fileIdentity(before) != _fileIdentity(after) or total != after.st_size:
            raise TrainingStorageError("file changed while it was read")
        return b"".join(chunks)
    except TrainingRunnerError:
        raise
    except OSError as error:
        raise TrainingStorageError("file could not be read safely") from error
    finally:
        if descriptor >= 0:
            os.close(descriptor)


def _hashRegularFile(path: Path, maxBytes: int) -> tuple[str, int]:
    payload = _readBoundedRegularFile(path, maxBytes)
    return hashlib.sha256(payload).hexdigest(), len(payload)


def _fileIdentity(details: os.stat_result) -> tuple[int, int, int, int]:
    return (details.st_dev, details.st_ino, details.st_size, details.st_mtime_ns)


def _jsonBytes(value: object) -> bytes:
    try:
        return json.dumps(
            value,
            ensure_ascii=False,
            separators=(",", ":"),
            sort_keys=True,
        ).encode("utf-8")
    except (TypeError, ValueError) as error:
        raise TrainingInputError("value must be JSON serializable") from error


def _writeAll(descriptor: int, payload: bytes) -> None:
    offset = 0
    while offset < len(payload):
        written = os.write(descriptor, payload[offset:])
        if written <= 0:
            raise TrainingStorageError("file write made no progress")
        offset += written


def _hardenDescriptorMode(descriptor: int) -> None:
    try:
        os.fchmod(descriptor, 0o600)
    except OSError as error:
        if error.errno not in _UNSUPPORTED_MODE_ERRNOS:
            raise


def _deletePublishedArtifact(artifact: _PublishedArtifact) -> None:
    parentDescriptor = -1
    try:
        parentDescriptor = _openAbsoluteDirectory(artifact.path.parent)
        details = os.stat(
            artifact.path.name,
            dir_fd=parentDescriptor,
            follow_symlinks=False,
        )
        if (
            stat.S_ISLNK(details.st_mode)
            or not stat.S_ISREG(details.st_mode)
            or details.st_nlink != 1
            or (details.st_dev, details.st_ino, details.st_size, details.st_mtime_ns)
            != (
                artifact.device,
                artifact.inode,
                artifact.sizeBytes,
                artifact.mtimeNs,
            )
        ):
            raise TrainingStorageError("encrypted adapter cleanup target changed")
        os.unlink(artifact.path.name, dir_fd=parentDescriptor)
        os.fsync(parentDescriptor)
    except TrainingRunnerError:
        raise
    except OSError as error:
        raise TrainingStorageError("encrypted adapter cleanup failed") from error
    finally:
        if parentDescriptor >= 0:
            os.close(parentDescriptor)


def _openAbsoluteDirectory(path: Path) -> int:
    if not path.is_absolute():
        raise TrainingStorageError("encrypted adapter parent must be absolute")
    descriptor = -1
    try:
        descriptor = os.open("/", os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        for part in path.parts[1:]:
            nextDescriptor = os.open(
                part,
                os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW,
                dir_fd=descriptor,
            )
            os.close(descriptor)
            descriptor = nextDescriptor
        if not stat.S_ISDIR(os.fstat(descriptor).st_mode):
            raise TrainingStorageError("encrypted adapter parent is unsafe")
        return descriptor
    except TrainingRunnerError:
        if descriptor >= 0:
            os.close(descriptor)
        raise
    except OSError as error:
        if descriptor >= 0:
            os.close(descriptor)
        raise TrainingStorageError("encrypted adapter parent is unavailable") from error
