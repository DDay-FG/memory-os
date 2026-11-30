"""Run bounded CUDA policy training inside a networkless bubblewrap process."""

from __future__ import annotations

import hashlib
import os
import shutil
import signal
import stat
import subprocess
import tempfile
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Final

from .encryptedJournal import KeyProvider
from .trainingJobCapability import (
    TrainingJobCapabilityError,
    TrainingJobCapabilityExpectation,
    consumeTrainingJobCapability,
)
from .trainingModelManifest import (
    TrainingModelManifestError,
    VerifiedTrainingModelManifest,
    revalidateTrainingModelManifest,
    verifyTrainingModelManifest,
)
from .trainingRunner import (
    MAX_ENCRYPTED_ARTIFACT_BYTES,
    MAX_MATERIALIZED_BYTES,
    MAX_SPLIT_JOURNAL_BYTES,
    ProcessFactory,
    ProcessRunner,
    TrainingAuthenticationError,
    TrainingInputError,
    TrainingOptions,
    TrainingProcessError,
    TrainingReceipt,
    TrainingRunnerError,
    TrainingStorageError,
    _createAdapterArchive,
    _deletePublishedArtifact,
    _encryptAndPublishAdapter,
    _hashRegularFile,
    _jsonBytes,
    _loadSplitExamples,
    _outputLock,
    _prepareDestination,
    _privateDirectory,
    _requireNoSymlinkComponents,
    _requirePrivateDirectory,
    _revalidateExecutable,
    _trustedExecutable,
    _ValidatedExecutable,
    _validatedJournalMapping,
    _validatedMountedFile,
    _writeMlxJsonl,
    verifyEncryptedAdapter,
)

DEFAULT_BWRAP_EXECUTABLE: Final = Path("/usr/bin/bwrap")
DEFAULT_CUDA_TMPFS_ROOT: Final = Path("/dev/shm")
DEFAULT_CUDA_STORAGE_MOUNT: Final = Path("/mnt/memoryos-data")
DEFAULT_TRUSTED_EXECUTABLE_ROOTS: Final = (
    Path("/usr/bin"),
    Path("/opt/memoryOs/.venvCuda/bin"),
)
_SPLITS: Final = ("train", "valid", "test")
_RESERVED_TRAINING_OPTIONS: Final = frozenset(
    {
        "--model",
        "--train",
        "--valid",
        "--test",
        "--adapter-path",
        "--iterations",
        "--batch-size",
        "--num-layers",
        "--learning-rate",
        "--max-sequence-length",
        "--validation-batches",
        "--test-batches",
        "--seed",
        "--save-every",
        "--steps-per-report",
        "--steps-per-eval",
        "--gradient-checkpointing",
        "--no-gradient-checkpointing",
    }
)


def runMemoryPolicyTraining(
    journalPaths: Mapping[str, Path | str],
    destination: Path | str,
    keyProvider: KeyProvider,
    *,
    adapterKeyProvider: KeyProvider,
    modelPath: Path | str,
    modelManifestPath: Path | str,
    modelManifestSha256: str,
    bwrapPath: Path | str = DEFAULT_BWRAP_EXECUTABLE,
    options: TrainingOptions | None = None,
    processRunner: ProcessRunner | None = None,
    storageMountPath: Path | str = DEFAULT_CUDA_STORAGE_MOUNT,
    mountValidator: Callable[[Path], bool] = os.path.ismount,
    trustedExecutableRoots: Sequence[Path | str] = DEFAULT_TRUSTED_EXECUTABLE_ROOTS,
    tempRoot: Path | str = DEFAULT_CUDA_TMPFS_ROOT,
    tmpfsValidator: Callable[[Path], bool] | None = None,
    capabilityPath: Path | str | None = None,
    capabilityLedgerPath: Path | str | None = None,
    jobId: str | None = None,
    sourceObjectVersions: Mapping[str, Mapping[str, str]] | None = None,
    costCeilingCents: int | None = None,
    attempt: int | None = None,
) -> TrainingReceipt:
    """Train from admitted encrypted journals and publish one encrypted adapter.

    The checked model snapshot and both executables are validated before any
    journal is decrypted. All split journals are admitted before the tmpfs
    workspace is created. The child receives no network namespace and sees a
    read-only host tree with only its private workspace bound writable.
    """
    if not callable(getattr(keyProvider, "getKey", None)):
        raise TypeError("keyProvider must provide getKey")
    if not callable(getattr(adapterKeyProvider, "getKey", None)):
        raise TypeError("adapterKeyProvider must provide getKey")
    if processRunner is not None and not callable(processRunner):
        raise TypeError("processRunner must be callable")
    if tmpfsValidator is not None and not callable(tmpfsValidator):
        raise TypeError("tmpfsValidator must be callable")
    selectedProcessRunner = _runProcessGroup if processRunner is None else processRunner
    selectedOptions = options if options is not None else TrainingOptions()
    if not isinstance(selectedOptions, TrainingOptions):
        raise TypeError("options must be TrainingOptions")

    model = verifyTrainingModelManifest(
        modelManifestPath,
        modelManifestSha256,
        modelPath,
    )
    if selectedOptions.maxSequenceLength > model.maximumContext:
        raise TrainingInputError("maximum sequence length exceeds the checked model")
    _validateApprovedTrainingCommand(model.approvedTrainingCommand)
    trainerExecutable = _trustedExecutable(
        model.approvedTrainingCommand[0], trustedExecutableRoots
    )
    bwrapExecutable = _trustedExecutable(bwrapPath, trustedExecutableRoots)
    inputs = _validatedJournalMapping(journalPaths)
    commandOptionsSha256 = computeTrainingCommandOptionsSha256(
        model.approvedTrainingCommand,
        selectedOptions,
        trainerExecutable.sha256,
        bwrapExecutable.sha256,
    )
    destinationPath, approvedMount = _prepareDestination(
        destination,
        storageMountPath=storageMountPath,
        mountValidator=mountValidator,
    )
    _requireNoSymlinkComponents(destinationPath, approvedMount)
    temporaryRoot = _validatedTmpfsRoot(
        tempRoot,
        validator=isTmpfs if tmpfsValidator is None else tmpfsValidator,
    )

    with _outputLock(destinationPath):
        return _runMemoryPolicyTrainingLocked(
            inputs=inputs,
            destinationPath=destinationPath,
            approvedMount=approvedMount,
            keyProvider=keyProvider,
            adapterKeyProvider=adapterKeyProvider,
            model=model,
            trainerExecutable=trainerExecutable,
            bwrapExecutable=bwrapExecutable,
            options=selectedOptions,
            processRunner=selectedProcessRunner,
            mountValidator=mountValidator,
            temporaryRoot=temporaryRoot,
            commandOptionsSha256=commandOptionsSha256,
            capabilityPath=capabilityPath,
            capabilityLedgerPath=capabilityLedgerPath,
            jobId=jobId,
            sourceObjectVersions=sourceObjectVersions,
            costCeilingCents=costCeilingCents,
            attempt=attempt,
        )


def _runMemoryPolicyTrainingLocked(
    *,
    inputs: dict[str, Path],
    destinationPath: Path,
    approvedMount: Path,
    keyProvider: KeyProvider,
    adapterKeyProvider: KeyProvider,
    model: VerifiedTrainingModelManifest,
    trainerExecutable: _ValidatedExecutable,
    bwrapExecutable: _ValidatedExecutable,
    options: TrainingOptions,
    processRunner: ProcessRunner,
    mountValidator: Callable[[Path], bool],
    temporaryRoot: Path,
    commandOptionsSha256: str,
    capabilityPath: Path | str | None,
    capabilityLedgerPath: Path | str | None,
    jobId: str | None,
    sourceObjectVersions: Mapping[str, Mapping[str, str]] | None,
    costCeilingCents: int | None,
    attempt: int | None,
) -> TrainingReceipt:
    workspacePath: Path | None = None
    publishedArtifact = None
    try:
        splitSetSha256 = computeEncryptedSplitSetSha256(
            inputs,
            storageMountPath=approvedMount,
            mountValidator=mountValidator,
        )
        capabilityFile = _requiredCapabilityPath(capabilityPath)
        ledgerFile = _requiredCapabilityPath(capabilityLedgerPath)
        expectation = TrainingJobCapabilityExpectation(
            jobId=jobId,  # type: ignore[arg-type]
            splitSetSha256=splitSetSha256,
            sourceObjectVersions=sourceObjectVersions,  # type: ignore[arg-type]
            modelManifestSha256=model.manifestSha256,
            commandOptionsSha256=commandOptionsSha256,
            maximumRuntimeSeconds=options.timeoutSeconds,
            costCeilingCents=costCeilingCents,  # type: ignore[arg-type]
            attempt=attempt,  # type: ignore[arg-type]
        )
        consumeTrainingJobCapability(
            capabilityFile,
            ledgerFile,
            expectation,
        )
        splitExamples: dict[str, list[dict[str, object]]] = {}
        admissions = {}
        sourceRecordIds: dict[str, set[str]] = {}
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
            sourceRecordIds[split] = _sourceRecordIds(examples)
            exampleCounts[split] = len(examples)
        if (
            computeEncryptedSplitSetSha256(
                inputs,
                storageMountPath=approvedMount,
                mountValidator=mountValidator,
            )
            != splitSetSha256
        ):
            raise TrainingInputError(
                "encrypted training splits changed after capability consumption"
            )
        if len(set(admissions.values())) != 1:
            raise TrainingInputError(
                "training splits disagree on their adjudication metadata; "
                "refusing to train from a mixed admission set"
            )
        admission = admissions["train"]
        seenSourceRecordIds: set[str] = set()
        for split in _SPLITS:
            if seenSourceRecordIds & sourceRecordIds[split]:
                raise TrainingInputError(
                    "training splits contain overlapping source records"
                )
            seenSourceRecordIds.update(sourceRecordIds[split])

        workspacePath = Path(
            tempfile.mkdtemp(prefix="memoryOs-cuda-training-", dir=temporaryRoot)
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

        trainingCommand = _trainingArguments(
            model.approvedTrainingCommand,
            model.modelPath,
            dataPath,
            adapterPath,
            options,
        )
        environment = _cudaEnvironment(homePath, processTempPath)
        command = _bubblewrapArguments(
            bwrapExecutable.path,
            model.modelPath,
            workspacePath,
            environment,
            trainingCommand,
        )
        revalidateTrainingModelManifest(model)
        _revalidateExecutable(trainerExecutable)
        _revalidateExecutable(bwrapExecutable)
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
            raise TrainingProcessError("CUDA training did not complete") from error
        returnCode = getattr(completed, "returncode", None)
        if not isinstance(returnCode, int) or isinstance(returnCode, bool):
            raise TrainingProcessError("CUDA training returned an invalid status")
        if returnCode != 0:
            raise TrainingProcessError("CUDA training failed")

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
        try:
            verified = verifyEncryptedAdapter(
                publishedArtifact.path,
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
                publishedArtifact.path, MAX_ENCRYPTED_ARTIFACT_BYTES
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
            artifactPath=str(publishedArtifact.path),
        )
    finally:
        if workspacePath is not None:
            try:
                shutil.rmtree(workspacePath)
            except FileNotFoundError:
                pass
            except OSError as error:
                raise TrainingStorageError(
                    "private CUDA training data cleanup failed"
                ) from error


def _validateApprovedTrainingCommand(command: Sequence[str]) -> None:
    if any(
        argument == "--" or argument.partition("=")[0] in _RESERVED_TRAINING_OPTIONS
        for argument in command[1:]
    ):
        raise TrainingModelManifestError(
            "approved training command contains runner-controlled options"
        )


def computeTrainingCommandOptionsSha256(
    approvedCommand: Sequence[str],
    options: TrainingOptions,
    trainerExecutableSha256: str,
    bwrapExecutableSha256: str,
) -> str:
    """Hash checked executables, command prefix, and bounded training options."""
    if not isinstance(options, TrainingOptions):
        raise TypeError("options must be TrainingOptions")
    if (
        not isinstance(trainerExecutableSha256, str)
        or len(trainerExecutableSha256) != 64
        or any(
            character not in "0123456789abcdef" for character in trainerExecutableSha256
        )
    ):
        raise TrainingInputError("trainer executable SHA-256 is invalid")
    if (
        not isinstance(bwrapExecutableSha256, str)
        or len(bwrapExecutableSha256) != 64
        or any(
            character not in "0123456789abcdef" for character in bwrapExecutableSha256
        )
    ):
        raise TrainingInputError("bubblewrap executable SHA-256 is invalid")
    _validateApprovedTrainingCommand(approvedCommand)
    payload = {
        "format": "memoryOs.cudaTrainingCommandOptions",
        "version": 1,
        "trainerExecutableSha256": trainerExecutableSha256,
        "bwrapExecutableSha256": bwrapExecutableSha256,
        "approvedTrainingCommand": list(approvedCommand),
        "options": {
            "iterations": options.iterations,
            "batchSize": options.batchSize,
            "numLayers": options.numLayers,
            "learningRate": options.learningRate,
            "maxSequenceLength": options.maxSequenceLength,
            "saveEvery": options.saveEvery,
            "stepsPerReport": options.stepsPerReport,
            "stepsPerEval": options.stepsPerEval,
            "validationBatches": options.validationBatches,
            "testBatches": options.testBatches,
            "seed": options.seed,
            "timeoutSeconds": options.timeoutSeconds,
            "gradientCheckpointing": options.gradientCheckpointing,
        },
    }
    return hashlib.sha256(_jsonBytes(payload)).hexdigest()


def computeEncryptedSplitSetSha256(
    journalPaths: Mapping[str, Path | str],
    *,
    storageMountPath: Path | str = DEFAULT_CUDA_STORAGE_MOUNT,
    mountValidator: Callable[[Path], bool] = os.path.ismount,
) -> str:
    """Hash the exact three encrypted journal files without decrypting them."""
    inputs = _validatedJournalMapping(journalPaths)
    splits: dict[str, dict[str, object]] = {}
    for split in _SPLITS:
        path, _ = _validatedMountedFile(
            inputs[split],
            storageMountPath=storageMountPath,
            mountValidator=mountValidator,
            maxBytes=MAX_SPLIT_JOURNAL_BYTES,
        )
        fileSha256, sizeBytes = _hashEncryptedSplitFile(path)
        splits[split] = {"sha256": fileSha256, "sizeBytes": sizeBytes}
    return hashlib.sha256(
        _jsonBytes(
            {
                "format": "memoryOs.encryptedTrainingSplitSet",
                "version": 1,
                "splits": splits,
            }
        )
    ).hexdigest()


def _hashEncryptedSplitFile(path: Path) -> tuple[str, int]:
    descriptor = -1
    try:
        descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
        before = os.fstat(descriptor)
        if (
            not stat.S_ISREG(before.st_mode)
            or before.st_nlink != 1
            or not 0 < before.st_size <= MAX_SPLIT_JOURNAL_BYTES
        ):
            raise TrainingInputError("encrypted training split is invalid")
        digest = hashlib.sha256()
        totalBytes = 0
        while True:
            chunk = os.read(descriptor, 1024 * 1024)
            if not chunk:
                break
            totalBytes += len(chunk)
            if totalBytes > MAX_SPLIT_JOURNAL_BYTES:
                raise TrainingInputError("encrypted training split size exceeds limit")
            digest.update(chunk)
        after = os.fstat(descriptor)
        if (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns) != (
            after.st_dev,
            after.st_ino,
            after.st_size,
            after.st_mtime_ns,
        ) or totalBytes != after.st_size:
            raise TrainingStorageError("encrypted training split changed while hashed")
        return digest.hexdigest(), totalBytes
    except TrainingRunnerError:
        raise
    except OSError as error:
        raise TrainingStorageError(
            "encrypted training split cannot be hashed"
        ) from error
    finally:
        if descriptor >= 0:
            os.close(descriptor)


def _requiredCapabilityPath(value: Path | str | None) -> Path:
    if not isinstance(value, (str, os.PathLike)):
        raise TrainingJobCapabilityError("training capability path is required")
    return Path(value)


def _sourceRecordIds(examples: Sequence[dict[str, object]]) -> set[str]:
    """Rebuild adjudication candidate identifiers without retaining content."""
    result: set[str] = set()
    for example in examples:
        messages = example["messages"]
        assert isinstance(messages, list)
        userMessage = messages[1]
        assert isinstance(userMessage, dict)
        content = userMessage["content"]
        assert isinstance(content, str)
        identifier = hashlib.sha256(content.encode("utf-8")).hexdigest()
        if identifier in result:
            raise TrainingInputError("training split repeats a source record")
        result.add(identifier)
    return result


def _trainingArguments(
    approvedCommand: Sequence[str],
    modelPath: Path,
    dataPath: Path,
    adapterPath: Path,
    options: TrainingOptions,
) -> list[str]:
    command = [
        *approvedCommand,
        "--model",
        str(modelPath),
        "--train",
        str(dataPath / "train.jsonl"),
        "--valid",
        str(dataPath / "valid.jsonl"),
        "--test",
        str(dataPath / "test.jsonl"),
        "--adapter-path",
        str(adapterPath),
        "--iterations",
        str(options.iterations),
        "--batch-size",
        str(options.batchSize),
        "--num-layers",
        str(options.numLayers),
        "--learning-rate",
        format(options.learningRate, ".12g"),
        "--max-sequence-length",
        str(options.maxSequenceLength),
        "--validation-batches",
        str(options.validationBatches),
        "--test-batches",
        str(options.testBatches),
        "--seed",
        str(options.seed),
        "--save-every",
        str(options.saveEvery),
        "--steps-per-report",
        str(options.stepsPerReport),
        "--steps-per-eval",
        str(options.stepsPerEval),
    ]
    command.append(
        "--gradient-checkpointing"
        if options.gradientCheckpointing
        else "--no-gradient-checkpointing"
    )
    return command


def _bubblewrapArguments(
    bwrapPath: Path,
    modelPath: Path,
    workspacePath: Path,
    environment: Mapping[str, str],
    trainingCommand: Sequence[str],
) -> list[str]:
    command = [
        str(bwrapPath),
        "--die-with-parent",
        "--unshare-net",
        "--new-session",
        "--ro-bind",
        "/",
        "/",
        "--ro-bind",
        "/dev",
        "/dev",
        "--ro-bind",
        str(modelPath),
        str(modelPath),
        "--bind",
        str(workspacePath),
        str(workspacePath),
        "--chdir",
        str(workspacePath),
        "--clearenv",
    ]
    for name in sorted(environment):
        command.extend(("--setenv", name, environment[name]))
    command.extend(("--", *trainingCommand))
    return command


def _cudaEnvironment(homePath: Path, tempPath: Path) -> dict[str, str]:
    cachePath = homePath / ".cache"
    return {
        "PATH": "/usr/local/bin:/usr/bin:/bin",
        "HOME": str(homePath),
        "TMPDIR": str(tempPath),
        "XDG_CACHE_HOME": str(cachePath),
        "HF_HOME": str(cachePath / "huggingface"),
        "TORCH_HOME": str(cachePath / "torch"),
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


def _validatedTmpfsRoot(
    value: Path | str,
    *,
    validator: Callable[[Path], bool],
) -> Path:
    path = Path(value)
    try:
        if not path.is_absolute() or path.is_symlink():
            raise TrainingStorageError("CUDA temporary root is invalid")
        resolved = path.resolve(strict=True)
        if not resolved.is_dir() or not validator(resolved):
            raise TrainingStorageError("CUDA temporary root is not tmpfs")
        return resolved
    except TrainingRunnerError:
        raise
    except OSError as error:
        raise TrainingStorageError("CUDA temporary root cannot be inspected") from error


def isTmpfs(path: Path | str) -> bool:
    """Return whether Linux mount information places path on tmpfs or ramfs."""
    candidate = Path(path)
    if not candidate.is_absolute() or not Path("/proc/self/mountinfo").is_file():
        return False
    try:
        resolved = candidate.resolve(strict=True)
        selected: tuple[int, str] | None = None
        for line in (
            Path("/proc/self/mountinfo")
            .read_text(encoding="utf-8", errors="strict")
            .splitlines()
        ):
            left, separator, right = line.partition(" - ")
            if not separator:
                return False
            fields = left.split()
            rightFields = right.split()
            if len(fields) < 5 or not rightFields:
                return False
            mountPoint = Path(_unescapeMountInfo(fields[4]))
            try:
                resolved.relative_to(mountPoint)
            except ValueError:
                continue
            match = (len(mountPoint.parts), rightFields[0])
            if selected is None or match[0] > selected[0]:
                selected = match
        return selected is not None and selected[1] in {"tmpfs", "ramfs"}
    except (OSError, UnicodeError):
        return False


def _unescapeMountInfo(value: str) -> str:
    return (
        value.replace("\\040", " ")
        .replace("\\011", "\t")
        .replace("\\012", "\n")
        .replace("\\134", "\\")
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
        raise TrainingProcessError("CUDA process handle is invalid")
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
            raise TrainingProcessError("CUDA training timed out") from failure
        raise
    if not isinstance(returnCode, int) or isinstance(returnCode, bool):
        raise TrainingProcessError("CUDA training returned an invalid status")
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
        raise TrainingProcessError("CUDA process group is invalid")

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
                "CUDA process group termination failed"
            ) from error
    if deferredError is not None:
        raise TrainingProcessError(
            "CUDA process group termination failed"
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
                "CUDA process group termination failed"
            ) from error


def _remainingTerminationTime(deadline: float) -> float:
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TrainingProcessError("CUDA process group termination failed")
    return remaining


__all__ = [
    "DEFAULT_BWRAP_EXECUTABLE",
    "DEFAULT_CUDA_STORAGE_MOUNT",
    "DEFAULT_CUDA_TMPFS_ROOT",
    "DEFAULT_TRUSTED_EXECUTABLE_ROOTS",
    "ProcessRunner",
    "TrainingAuthenticationError",
    "TrainingInputError",
    "TrainingOptions",
    "TrainingProcessError",
    "TrainingReceipt",
    "TrainingRunnerError",
    "TrainingStorageError",
    "isTmpfs",
    "runMemoryPolicyTraining",
]
