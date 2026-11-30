from __future__ import annotations

import base64
import hashlib
import io
import json
import os
import signal
import stat
import subprocess
import sys
import tempfile
import threading
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from unittest import mock

from cryptography.hazmat.primitives.ciphers.aead import AESGCM

import memoryOs.trainingRunner as trainingRunnerModule
from memoryOs.encryptedJournal import (
    ADAPTER_KEY_ID,
    TRAINING_DATA_KEY_ID,
    EncryptedJournal,
)
from memoryOs.trainingData import (
    LABEL_SOURCE_HUMAN,
    LABEL_SOURCE_POLICY_PROPOSAL,
    REVIEWER_DECISION_APPROVED,
    _batchMetadata,
    _batchRecord,
)
from memoryOs.trainingRunner import (
    TrainingAuthenticationError,
    TrainingInputError,
    TrainingOptions,
    TrainingProcessError,
    runMemoryPolicyTraining,
    verifyEncryptedAdapter,
)
from scripts import trainMemoryPolicy as trainMemoryPolicyCli

PRIVATE_SAMPLE = "PRIVATE_SAMPLE_SENTINEL"
LEGACY_KEY_BYTES = b"l" * 32
ADJUDICATION_FIXTURE = "adjudication-fixture-1"


# memoryOs.trainingRunner starts MLX under the macOS sandbox and accepts
# no other sandbox executable. The tests below run that start path.
_requiresSandboxExec = unittest.skipUnless(
    sys.platform == "darwin",
    "requires /usr/bin/sandbox-exec, which exists only on macOS",
)


class _StaticKeyProvider:
    def getKey(self) -> bytes:
        return b"r" * 32


class _AdapterKeyProvider:
    def getKey(self) -> bytes:
        return b"a" * 32


class _LegacyKeyProvider:
    def getKey(self) -> bytes:
        return LEGACY_KEY_BYTES


def _example(split: str) -> dict[str, object]:
    return {
        "messages": [
            {"role": "system", "content": "classify"},
            {"role": "user", "content": f"{PRIVATE_SAMPLE}:{split}"},
            {
                "role": "assistant",
                "content": '{"action":"ignore","bank":null,"class":null}',
            },
        ]
    }


def _splitRecords(
    split: str,
    *,
    manifestOverrides: dict[str, object] | None = None,
    dropManifestFields: tuple[str, ...] = (),
) -> tuple[dict[str, object], list[dict[str, object]]]:
    example = _example(split)
    batch = _batchRecord(split, 0, [example])
    manifest: dict[str, object] = {
        "recordId": f"split:{split}:manifest",
        "format": "memoryOs.writePolicyChatBatch",
        "version": 1,
        "split": split,
        "batchIds": [batch["recordId"]],
        "batchMetadata": [_batchMetadata(batch)],
        "exampleCount": 1,
        "snapshotDatabaseSha256": "a" * 64,
        "snapshotDatabaseSizeBytes": 4096,
        "sourceDatabaseDevice": 1,
        "sourceDatabaseInode": 2,
        "sourceDatabaseMtimeNs": 3,
        "sourceDatabaseSizeBytes": 4096,
        "sqlVersion": "1",
        "filterVersion": "1",
        "policyVersion": "1",
        "labelSource": LABEL_SOURCE_HUMAN,
        "adjudicationVersion": ADJUDICATION_FIXTURE,
        "reviewerDecision": REVIEWER_DECISION_APPROVED,
        "historicalOnly": False,
    }
    if manifestOverrides:
        manifest.update(manifestOverrides)
    for name in dropManifestFields:
        manifest.pop(name, None)
    return example, [batch, manifest]


def _createJournal(
    path: Path,
    split: str,
    *,
    manifestOverrides: dict[str, object] | None = None,
    dropManifestFields: tuple[str, ...] = (),
) -> dict[str, object]:
    example, records = _splitRecords(
        split,
        manifestOverrides=manifestOverrides,
        dropManifestFields=dropManifestFields,
    )
    journal = EncryptedJournal(
        path=path,
        keyProvider=_StaticKeyProvider(),
        primaryKeyId=TRAINING_DATA_KEY_ID,
    )
    for record in records:
        journal.append(record)
    return example


def _forgeLegacyJournalLine(record: dict[str, object], key: bytes) -> bytes:
    plaintext = json.dumps(
        record, ensure_ascii=False, separators=(",", ":"), sort_keys=True
    ).encode("utf-8")
    associatedData = json.dumps(
        {"format": "memoryOs.encryptedJournal", "version": 1},
        separators=(",", ":"),
        sort_keys=True,
    ).encode("ascii")
    nonce = os.urandom(12)
    ciphertext = AESGCM(key).encrypt(nonce, plaintext, associatedData)
    envelope = {
        "format": "memoryOs.encryptedJournal",
        "version": 1,
        "nonce": base64.b64encode(nonce).decode("ascii"),
        "ciphertext": base64.b64encode(ciphertext).decode("ascii"),
    }
    return (
        json.dumps(envelope, separators=(",", ":"), sort_keys=True).encode("utf-8")
        + b"\n"
    )


def _createLegacyJournal(path: Path, split: str, key: bytes) -> dict[str, object]:
    example, records = _splitRecords(split)
    path.write_bytes(
        b"".join(_forgeLegacyJournalLine(record, key) for record in records)
    )
    return example


def _forgeLegacyAdapter(path: Path, key: bytes, payload: bytes) -> str:
    archiveHash = hashlib.sha256(payload).hexdigest()
    associatedData = json.dumps(
        {
            "algorithm": "AES-256-GCM",
            "archiveBytes": len(payload),
            "archiveSha256": archiveHash,
            "format": "memoryOs.encryptedAdapter",
            "version": 1,
        },
        separators=(",", ":"),
        sort_keys=True,
    ).encode("ascii")
    nonce = os.urandom(12)
    ciphertext = AESGCM(key).encrypt(nonce, payload, associatedData)
    envelope = {
        "format": "memoryOs.encryptedAdapter",
        "version": 1,
        "algorithm": "AES-256-GCM",
        "archiveSha256": archiveHash,
        "archiveBytes": len(payload),
        "nonce": base64.b64encode(nonce).decode("ascii"),
        "ciphertext": base64.b64encode(ciphertext).decode("ascii"),
    }
    path.write_text(
        json.dumps(envelope, separators=(",", ":"), sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return archiveHash


def _makeInputs(
    root: Path,
    *,
    manifestOverrides: dict[str, object] | None = None,
    dropManifestFields: tuple[str, ...] = (),
) -> tuple[dict[str, Path], dict[str, dict[str, object]]]:
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    paths: dict[str, Path] = {}
    examples: dict[str, dict[str, object]] = {}
    for split in ("train", "valid", "test"):
        path = root / f"{split}.encrypted.jsonl"
        paths[split] = path
        examples[split] = _createJournal(
            path,
            split,
            manifestOverrides=manifestOverrides,
            dropManifestFields=dropManifestFields,
        )
    return paths, examples


def _makeLegacyInputs(root: Path) -> dict[str, Path]:
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    paths: dict[str, Path] = {}
    for split in ("train", "valid", "test"):
        path = root / f"{split}.encrypted.jsonl"
        paths[split] = path
        _createLegacyJournal(path, split, LEGACY_KEY_BYTES)
    return paths


def _makeExecutable(root: Path) -> Path:
    path = root / "mlx_lm.lora"
    path.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    path.chmod(0o700)
    return path


def _makeModel(root: Path) -> Path:
    path = root / "model"
    path.mkdir(mode=0o700)
    (path / "config.json").write_text("{}", encoding="utf-8")
    return path


class TrainingRunnerTests(unittest.TestCase):
    @_requiresSandboxExec
    def test_destination_lock_blocks_second_process_before_plaintext_workspace(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            inputs, _ = _makeInputs(root)
            executable = _makeExecutable(root)
            model = _makeModel(root)
            firstEntered = threading.Event()
            releaseFirst = threading.Event()
            secondEntered = threading.Event()
            callLock = threading.Lock()
            processCalls = 0
            failures: list[BaseException] = []

            def processRunner(command: list[str], **_: object):
                nonlocal processCalls
                with callLock:
                    processCalls += 1
                    callNumber = processCalls
                if callNumber == 1:
                    firstEntered.set()
                    if not releaseFirst.wait(5):
                        raise RuntimeError("test release timed out")
                else:
                    secondEntered.set()
                adapterPath = Path(command[command.index("--adapter-path") + 1])
                (adapterPath / "adapters.safetensors").write_bytes(b"adapter")
                return subprocess.CompletedProcess(command, 0)

            def run() -> None:
                try:
                    runMemoryPolicyTraining(
                        inputs,
                        root / "output",
                        _StaticKeyProvider(),
                        adapterKeyProvider=_AdapterKeyProvider(),
                        modelPath=model,
                        executablePath=executable,
                        processRunner=processRunner,
                        storageMountPath=root,
                        mountValidator=lambda _: True,
                        trustedExecutableRoots=(root,),
                        tempRoot=root,
                    )
                except (RuntimeError, OSError) as error:
                    failures.append(error)

            first = threading.Thread(target=run)
            second = threading.Thread(target=run)
            first.start()
            self.assertTrue(firstEntered.wait(5))
            second.start()
            try:
                self.assertFalse(secondEntered.wait(0.2))
            finally:
                releaseFirst.set()
                first.join(5)
                second.join(5)
            self.assertFalse(first.is_alive())
            self.assertFalse(second.is_alive())
            self.assertTrue(secondEntered.is_set())
            self.assertEqual(len(failures), 1)

    @_requiresSandboxExec
    def test_cleanup_cannot_silently_ignore_retained_plaintext(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            inputs, _ = _makeInputs(root)
            executable = _makeExecutable(root)
            model = _makeModel(root)
            observedWorkspace: Path | None = None
            realRemoveTree = trainingRunnerModule.shutil.rmtree

            def processRunner(command: list[str], **kwargs: object):
                nonlocal observedWorkspace
                observedWorkspace = Path(str(kwargs["cwd"]))
                adapterPath = Path(command[command.index("--adapter-path") + 1])
                (adapterPath / "adapters.safetensors").write_bytes(b"adapter")
                return subprocess.CompletedProcess(command, 0)

            def revealIgnoredCleanup(path: object, *args: object, **kwargs: object):
                if kwargs.get("ignore_errors"):
                    return None
                return realRemoveTree(path, *args, **kwargs)

            try:
                with mock.patch.object(
                    trainingRunnerModule.shutil,
                    "rmtree",
                    side_effect=revealIgnoredCleanup,
                ):
                    runMemoryPolicyTraining(
                        inputs,
                        root / "output",
                        _StaticKeyProvider(),
                        adapterKeyProvider=_AdapterKeyProvider(),
                        modelPath=model,
                        executablePath=executable,
                        processRunner=processRunner,
                        storageMountPath=root,
                        mountValidator=lambda _: True,
                        trustedExecutableRoots=(root,),
                        tempRoot=root,
                    )
                self.assertIsNotNone(observedWorkspace)
                assert observedWorkspace is not None
                self.assertFalse(observedWorkspace.exists())
            finally:
                if observedWorkspace is not None and observedWorkspace.exists():
                    realRemoveTree(observedWorkspace)

    @_requiresSandboxExec
    def test_materializes_private_mlx_jsonl_and_cleans_workspace(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            inputs, examples = _makeInputs(root)
            executable = _makeExecutable(root)
            model = _makeModel(root)
            observedWorkspace: Path | None = None
            observedCommand: list[str] = []
            observedEnv: dict[str, str] = {}

            def processRunner(command: list[str], **kwargs: object):
                nonlocal observedWorkspace
                observedCommand.extend(command)
                observedWorkspace = Path(str(kwargs["cwd"]))
                observedEnv.update(kwargs["env"])  # type: ignore[arg-type]
                self.assertEqual(stat.S_IMODE(observedWorkspace.stat().st_mode), 0o700)
                dataPath = Path(command[command.index("--data") + 1])
                for split in ("train", "valid", "test"):
                    jsonlPath = dataPath / f"{split}.jsonl"
                    self.assertEqual(stat.S_IMODE(jsonlPath.stat().st_mode), 0o600)
                    lines = jsonlPath.read_text(encoding="utf-8").splitlines()
                    self.assertEqual(len(lines), 1)
                    self.assertEqual(json.loads(lines[0]), examples[split])
                adapterPath = Path(command[command.index("--adapter-path") + 1])
                (adapterPath / "adapters.safetensors").write_bytes(b"adapter")
                return subprocess.CompletedProcess(command, 0)

            receipt = runMemoryPolicyTraining(
                inputs,
                root / "output",
                _StaticKeyProvider(),
                adapterKeyProvider=_AdapterKeyProvider(),
                modelPath=model,
                executablePath=executable,
                processRunner=processRunner,
                storageMountPath=root,
                mountValidator=lambda _: True,
                trustedExecutableRoots=(root,),
                tempRoot=root,
            )

            self.assertIsNotNone(observedWorkspace)
            assert observedWorkspace is not None
            self.assertFalse(observedWorkspace.exists())
            self.assertEqual(receipt.exampleCounts, {"train": 1, "valid": 1, "test": 1})
            self.assertEqual(observedCommand[0], "/usr/bin/sandbox-exec")
            self.assertEqual(observedCommand[1], "-p")
            self.assertEqual(
                observedCommand[2],
                trainingRunnerModule._sandboxProfile(observedWorkspace),
            )
            self.assertEqual(observedCommand[3], str(executable.resolve()))
            self.assertIn("--train", observedCommand)
            self.assertIn("--test", observedCommand)
            self.assertIn("--mask-prompt", observedCommand)
            self.assertNotIn("--report-to", observedCommand)
            self.assertEqual(observedEnv["WANDB_MODE"], "disabled")
            self.assertEqual(observedEnv["HF_HUB_DISABLE_TELEMETRY"], "1")
            self.assertEqual(observedEnv["HF_HUB_OFFLINE"], "1")
            self.assertNotIn("OPENAI_API_KEY", observedEnv)

    def test_network_sandbox_is_fixed_and_unavailable_wrapper_fails_closed(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            inputs, _ = _makeInputs(root)
            executable = _makeExecutable(root)
            model = _makeModel(root)
            processCalls = 0

            def processRunner(_command: list[str], **_: object):
                nonlocal processCalls
                processCalls += 1
                return subprocess.CompletedProcess([], 0)

            with (
                mock.patch.object(
                    trainingRunnerModule,
                    "DEFAULT_SANDBOX_EXECUTABLE",
                    root / "missing-sandbox-exec",
                ),
                self.assertRaises(TrainingInputError),
            ):
                runMemoryPolicyTraining(
                    inputs,
                    root / "output",
                    _StaticKeyProvider(),
                    adapterKeyProvider=_AdapterKeyProvider(),
                    modelPath=model,
                    executablePath=executable,
                    processRunner=processRunner,
                    storageMountPath=root,
                    mountValidator=lambda _: True,
                    trustedExecutableRoots=(root,),
                    tempRoot=root,
                )
            self.assertEqual(processCalls, 0)
            alternateRoot = root / "alternate"
            alternateRoot.mkdir(mode=0o700)
            alternate = _makeExecutable(alternateRoot)
            with self.assertRaises(TrainingInputError):
                trainingRunnerModule._validatedSandboxExecutable(alternate)

    def test_process_group_runner_terminates_group_on_timeout_and_interrupt(
        self,
    ) -> None:
        class FakeProcess:
            pid = 4242

            def __init__(self, failure: BaseException) -> None:
                self.failure = failure
                self.waitCalls = 0

            def wait(self, *, timeout: int) -> int:
                self.waitCalls += 1
                if self.waitCalls == 1:
                    raise self.failure
                return -signal.SIGKILL

        for failure in (
            subprocess.TimeoutExpired(["sandbox-exec"], 30),
            KeyboardInterrupt(PRIVATE_SAMPLE),
        ):
            with self.subTest(failure=type(failure).__name__):
                observedOptions: dict[str, object] = {}
                process = FakeProcess(failure)

                def processFactory(
                    _command: list[str],
                    *,
                    _observedOptions: dict[str, object] = observedOptions,
                    _process: FakeProcess = process,
                    **options: object,
                ) -> FakeProcess:
                    _observedOptions.update(options)
                    return _process

                signals: list[tuple[int, int]] = []

                def recordSignal(
                    pid: int,
                    sent: int,
                    *,
                    _signals: list[tuple[int, int]] = signals,
                ) -> None:
                    _signals.append((pid, sent))

                with mock.patch.object(
                    trainingRunnerModule.os,
                    "killpg",
                    side_effect=recordSignal,
                ):
                    if isinstance(failure, KeyboardInterrupt):
                        with self.assertRaises(KeyboardInterrupt):
                            trainingRunnerModule._runProcessGroup(
                                ["sandbox-exec"],
                                cwd="/private/tmp",
                                env={},
                                stdin=subprocess.DEVNULL,
                                stdout=subprocess.DEVNULL,
                                stderr=subprocess.DEVNULL,
                                timeout=30,
                                processFactory=processFactory,
                            )
                    else:
                        with self.assertRaises(TrainingProcessError):
                            trainingRunnerModule._runProcessGroup(
                                ["sandbox-exec"],
                                cwd="/private/tmp",
                                env={},
                                stdin=subprocess.DEVNULL,
                                stdout=subprocess.DEVNULL,
                                stderr=subprocess.DEVNULL,
                                timeout=30,
                                processFactory=processFactory,
                            )

                self.assertIs(observedOptions["start_new_session"], True)
                self.assertIs(observedOptions["shell"], False)
                self.assertEqual(
                    signals,
                    [(process.pid, signal.SIGTERM), (process.pid, signal.SIGKILL)],
                )

    def test_process_group_cleanup_survives_a_second_interrupt_and_reaps(self) -> None:
        class RepeatedInterruptProcess:
            pid = 4343

            def __init__(self, interruption: type[BaseException]) -> None:
                self.interruption = interruption
                self.waitCalls = 0

            def wait(self, *, timeout: float) -> int:
                self.waitCalls += 1
                if self.waitCalls <= 2:
                    raise self.interruption(PRIVATE_SAMPLE)
                return -signal.SIGKILL

        def verifyCleanup(interruption: type[BaseException]) -> None:
            process = RepeatedInterruptProcess(interruption)
            signals: list[tuple[int, int]] = []

            with (
                mock.patch.object(
                    trainingRunnerModule.os,
                    "killpg",
                    side_effect=lambda pid, sent: signals.append((pid, sent)),
                ),
                self.assertRaises(interruption),
            ):
                trainingRunnerModule._runProcessGroup(
                    ["sandbox-exec"],
                    cwd="/private/tmp",
                    env={},
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=30,
                    processFactory=lambda *_args, **_kwargs: process,
                )

            self.assertEqual(
                signals,
                [(process.pid, signal.SIGTERM), (process.pid, signal.SIGKILL)],
            )
            self.assertEqual(process.waitCalls, 3)

        for interruption in (KeyboardInterrupt, SystemExit):
            with self.subTest(interruption=interruption.__name__):
                verifyCleanup(interruption)

    def test_sandbox_profile_contains_writes_to_named_paths_only(self) -> None:
        workspace = Path("/private/tmp/memoryOs-workspace-fixture")
        profile = trainingRunnerModule._sandboxProfile(workspace)

        self.assertIn("(deny network*)", profile)
        self.assertIn("(deny file-write*)", profile)
        workspaceAllow = f'(allow file-write* (subpath "{workspace}"))'
        self.assertIn(workspaceAllow, profile)
        self.assertIn('(allow file-write* (literal "/dev/null"))', profile)
        self.assertLess(
            profile.index("(deny file-write*)"), profile.index(workspaceAllow)
        )
        for name in ("CS_DARWIN_USER_TEMP_DIR", "CS_DARWIN_USER_CACHE_DIR"):
            if name in os.confstr_names and os.confstr(name):
                directory = os.confstr(name).rstrip("/")
                self.assertIn(f'(subpath "{directory}")', profile)

        for hostile in ('bad"path', "bad\\path", "bad\npath"):
            with (
                self.subTest(hostile=hostile),
                self.assertRaises(TrainingInputError),
            ):
                trainingRunnerModule._sandboxProfile(Path("/private/tmp") / hostile)

    @unittest.skipUnless(sys.platform == "darwin", "requires macOS sandbox-exec")
    def test_sandbox_profile_blocks_network_and_writes_outside_workspace(self) -> None:
        sandbox = trainingRunnerModule._validatedSandboxExecutable()
        with (
            tempfile.TemporaryDirectory() as workspaceDirectory,
            tempfile.TemporaryDirectory(dir="/private/tmp") as outsideDirectory,
        ):
            workspace = Path(workspaceDirectory).resolve()
            adapter = workspace / "adapter.bin"
            leak = Path(outsideDirectory).resolve() / "leak.bin"
            profile = trainingRunnerModule._sandboxProfile(workspace)
            helper = (
                "import errno, pathlib, socket, sys\n"
                "pathlib.Path(sys.argv[1]).write_bytes(b'adapter')\n"
                "leakBlocked = False\n"
                "try:\n"
                "    pathlib.Path(sys.argv[2]).write_bytes(b'leak')\n"
                "except OSError as error:\n"
                "    leakBlocked = error.errno in (errno.EPERM, errno.EACCES)\n"
                "def denied(address):\n"
                "    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)\n"
                "    try:\n"
                "        sock.settimeout(0.2)\n"
                "        sock.connect(address)\n"
                "    except OSError as error:\n"
                "        return error.errno in (errno.EPERM, errno.EACCES)\n"
                "    finally:\n"
                "        sock.close()\n"
                "    return False\n"
                "ok = leakBlocked and denied(('127.0.0.1', 9)) "
                "and denied(('192.0.2.1', 9))\n"
                "raise SystemExit(0 if ok else 7)\n"
            )

            completed = subprocess.run(
                [
                    str(sandbox.path),
                    "-p",
                    profile,
                    sys.executable,
                    "-c",
                    helper,
                    str(adapter),
                    str(leak),
                ],
                check=False,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=15,
            )

            self.assertEqual(completed.returncode, 0)
            self.assertEqual(adapter.read_bytes(), b"adapter")
            self.assertFalse(leak.exists())

    @_requiresSandboxExec
    def test_arguments_are_bounded_and_reject_invalid_options(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            inputs, _ = _makeInputs(root)
            executable = _makeExecutable(root)
            model = _makeModel(root)
            commands: list[list[str]] = []

            def processRunner(command: list[str], **_: object):
                commands.append(command)
                adapterPath = Path(command[command.index("--adapter-path") + 1])
                (adapterPath / "adapter_config.json").write_text("{}")
                return subprocess.CompletedProcess(command, 0)

            options = TrainingOptions(
                iterations=7,
                batchSize=2,
                numLayers=3,
                learningRate=0.00002,
                maxSequenceLength=768,
                saveEvery=7,
                stepsPerReport=1,
                stepsPerEval=7,
                validationBatches=1,
                testBatches=1,
                seed=19,
                timeoutSeconds=90,
            )
            runMemoryPolicyTraining(
                inputs,
                root / "output",
                _StaticKeyProvider(),
                adapterKeyProvider=_AdapterKeyProvider(),
                modelPath=model,
                executablePath=executable,
                options=options,
                processRunner=processRunner,
                storageMountPath=root,
                mountValidator=lambda _: True,
                trustedExecutableRoots=(root,),
                tempRoot=root,
            )

            command = commands[0]
            self.assertEqual(command[command.index("--iters") + 1], "7")
            self.assertEqual(command[command.index("--batch-size") + 1], "2")
            self.assertEqual(command[command.index("--num-layers") + 1], "3")
            self.assertEqual(command[command.index("--seed") + 1], "19")
            with self.assertRaises(TrainingInputError):
                TrainingOptions(iterations=0)
            with self.assertRaises(TrainingInputError):
                TrainingOptions(maxSequenceLength=1_000_000)

    def test_executable_hash_is_rechecked_after_plaintext_materialization(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            inputs, _ = _makeInputs(root)
            executable = _makeExecutable(root)
            model = _makeModel(root)
            originalDetails = executable.stat()
            realWrite = trainingRunnerModule._writeMlxJsonl
            writes = 0
            processCalls = 0

            def writeThenReplace(path: Path, examples: list[dict[str, object]]) -> None:
                nonlocal writes
                realWrite(path, examples)
                writes += 1
                if writes == 3:
                    executable.write_text("#!/bin/sh\nexit 9\n", encoding="utf-8")
                    executable.chmod(0o700)
                    os.utime(
                        executable,
                        ns=(originalDetails.st_atime_ns, originalDetails.st_mtime_ns),
                    )

            def processRunner(command: list[str], **_: object):
                nonlocal processCalls
                processCalls += 1
                adapterPath = Path(command[command.index("--adapter-path") + 1])
                (adapterPath / "adapters.safetensors").write_bytes(b"adapter")
                return subprocess.CompletedProcess(command, 0)

            with (
                mock.patch.object(
                    trainingRunnerModule,
                    "_writeMlxJsonl",
                    side_effect=writeThenReplace,
                ),
                self.assertRaises(TrainingInputError),
            ):
                runMemoryPolicyTraining(
                    inputs,
                    root / "output",
                    _StaticKeyProvider(),
                    adapterKeyProvider=_AdapterKeyProvider(),
                    modelPath=model,
                    executablePath=executable,
                    processRunner=processRunner,
                    storageMountPath=root,
                    mountValidator=lambda _: True,
                    trustedExecutableRoots=(root,),
                    tempRoot=root,
                )
            self.assertEqual(processCalls, 0)

    def test_executable_parent_must_not_be_group_or_world_writable(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            inputs, _ = _makeInputs(root)
            executableParent = root / "unsafe-bin"
            executableParent.mkdir(mode=0o700)
            executableParent.chmod(0o777)
            executable = _makeExecutable(executableParent)
            model = _makeModel(root)

            with self.assertRaises(TrainingInputError):
                runMemoryPolicyTraining(
                    inputs,
                    root / "output",
                    _StaticKeyProvider(),
                    adapterKeyProvider=_AdapterKeyProvider(),
                    modelPath=model,
                    executablePath=executable,
                    processRunner=lambda *_args, **_kwargs: None,
                    storageMountPath=root,
                    mountValidator=lambda _: True,
                    trustedExecutableRoots=(root,),
                    tempRoot=root,
                )

    @_requiresSandboxExec
    def test_process_failure_and_keyboard_interrupt_clean_plaintext(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            inputs, _ = _makeInputs(root)
            executable = _makeExecutable(root)
            model = _makeModel(root)
            workspaces: list[Path] = []

            def failingRunner(command: list[str], **kwargs: object):
                workspaces.append(Path(str(kwargs["cwd"])))
                return subprocess.CompletedProcess(
                    command, 9, PRIVATE_SAMPLE, PRIVATE_SAMPLE
                )

            with self.assertRaises(TrainingProcessError) as failure:
                runMemoryPolicyTraining(
                    inputs,
                    root / "failed-output",
                    _StaticKeyProvider(),
                    adapterKeyProvider=_AdapterKeyProvider(),
                    modelPath=model,
                    executablePath=executable,
                    processRunner=failingRunner,
                    storageMountPath=root,
                    mountValidator=lambda _: True,
                    trustedExecutableRoots=(root,),
                    tempRoot=root,
                )
            self.assertNotIn(PRIVATE_SAMPLE, str(failure.exception))
            self.assertFalse(workspaces[-1].exists())

            def interruptedRunner(_command: list[str], **kwargs: object):
                workspaces.append(Path(str(kwargs["cwd"])))
                raise KeyboardInterrupt(PRIVATE_SAMPLE)

            with self.assertRaises(KeyboardInterrupt):
                runMemoryPolicyTraining(
                    inputs,
                    root / "interrupted-output",
                    _StaticKeyProvider(),
                    adapterKeyProvider=_AdapterKeyProvider(),
                    modelPath=model,
                    executablePath=executable,
                    processRunner=interruptedRunner,
                    storageMountPath=root,
                    mountValidator=lambda _: True,
                    trustedExecutableRoots=(root,),
                    tempRoot=root,
                )
            self.assertFalse(workspaces[-1].exists())

    @_requiresSandboxExec
    def test_encrypts_deterministic_adapter_archive_and_verifies_round_trip(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            inputs, _ = _makeInputs(root)
            executable = _makeExecutable(root)
            model = _makeModel(root)

            def processRunner(command: list[str], **_: object):
                adapterPath = Path(command[command.index("--adapter-path") + 1])
                nested = adapterPath / "nested"
                nested.mkdir()
                first = adapterPath / "adapter_config.json"
                second = nested / "adapters.safetensors"
                first.write_bytes(b'{"rank":8}')
                second.write_bytes(b"adapter-weights")
                os.utime(first, (1_000_000, 1_000_000))
                os.utime(second, (2_000_000, 2_000_000))
                return subprocess.CompletedProcess(command, 0)

            receipts = []
            for suffix in ("one", "two"):
                receipts.append(
                    runMemoryPolicyTraining(
                        inputs,
                        root / suffix,
                        _StaticKeyProvider(),
                        adapterKeyProvider=_AdapterKeyProvider(),
                        modelPath=model,
                        executablePath=executable,
                        processRunner=processRunner,
                        storageMountPath=root,
                        mountValidator=lambda _: True,
                        trustedExecutableRoots=(root,),
                        tempRoot=root,
                    )
                )

            first, second = receipts
            self.assertEqual(first.adapterArchiveSha256, second.adapterArchiveSha256)
            self.assertEqual(first.adapterArchiveBytes, second.adapterArchiveBytes)
            self.assertNotEqual(
                Path(first.artifactPath).read_bytes(),
                Path(second.artifactPath).read_bytes(),
            )
            artifactBytes = Path(first.artifactPath).read_bytes()
            self.assertNotIn(b"adapter-weights", artifactBytes)
            self.assertNotIn(PRIVATE_SAMPLE.encode(), artifactBytes)
            self.assertEqual(
                stat.S_IMODE(Path(first.artifactPath).stat().st_mode), 0o600
            )
            verified = verifyEncryptedAdapter(
                first.artifactPath,
                _AdapterKeyProvider(),
                storageMountPath=root,
                mountValidator=lambda _: True,
            )
            self.assertEqual(verified["archiveSha256"], first.adapterArchiveSha256)
            self.assertEqual(verified["archiveBytes"], first.adapterArchiveBytes)

    @_requiresSandboxExec
    def test_tampering_fails_authenticated_verification(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            inputs, _ = _makeInputs(root)
            executable = _makeExecutable(root)
            model = _makeModel(root)

            def processRunner(command: list[str], **_: object):
                adapterPath = Path(command[command.index("--adapter-path") + 1])
                (adapterPath / "adapters.safetensors").write_bytes(b"weights")
                return subprocess.CompletedProcess(command, 0)

            receipt = runMemoryPolicyTraining(
                inputs,
                root / "output",
                _StaticKeyProvider(),
                adapterKeyProvider=_AdapterKeyProvider(),
                modelPath=model,
                executablePath=executable,
                processRunner=processRunner,
                storageMountPath=root,
                mountValidator=lambda _: True,
                trustedExecutableRoots=(root,),
                tempRoot=root,
            )
            artifact = Path(receipt.artifactPath)
            envelope = json.loads(artifact.read_text(encoding="utf-8"))
            ciphertext = bytearray(base64.b64decode(envelope["ciphertext"]))
            ciphertext[-1] ^= 1
            envelope["ciphertext"] = base64.b64encode(ciphertext).decode("ascii")
            artifact.write_text(json.dumps(envelope), encoding="utf-8")

            with self.assertRaises(TrainingAuthenticationError):
                verifyEncryptedAdapter(
                    artifact,
                    _AdapterKeyProvider(),
                    storageMountPath=root,
                    mountValidator=lambda _: True,
                )

    @_requiresSandboxExec
    def test_verification_failure_cleanup_error_is_chained_and_not_hidden(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            inputs, _ = _makeInputs(root)
            executable = _makeExecutable(root)
            model = _makeModel(root)

            def processRunner(command: list[str], **_: object):
                adapterPath = Path(command[command.index("--adapter-path") + 1])
                (adapterPath / "adapters.safetensors").write_bytes(b"weights")
                return subprocess.CompletedProcess(command, 0)

            verificationFailure = TrainingAuthenticationError(
                "encrypted adapter authentication failed"
            )
            cleanupFailure = trainingRunnerModule.TrainingStorageError(
                "encrypted adapter cleanup failed"
            )
            try:
                with (
                    mock.patch.object(
                        trainingRunnerModule,
                        "verifyEncryptedAdapter",
                        side_effect=verificationFailure,
                    ),
                    mock.patch.object(
                        trainingRunnerModule,
                        "_deletePublishedArtifact",
                        side_effect=cleanupFailure,
                        create=True,
                    ),
                    self.assertRaises(
                        trainingRunnerModule.TrainingStorageError
                    ) as failure,
                ):
                    runMemoryPolicyTraining(
                        inputs,
                        root / "output",
                        _StaticKeyProvider(),
                        adapterKeyProvider=_AdapterKeyProvider(),
                        modelPath=model,
                        executablePath=executable,
                        processRunner=processRunner,
                        storageMountPath=root,
                        mountValidator=lambda _: True,
                        trustedExecutableRoots=(root,),
                        tempRoot=root,
                    )
                self.assertIs(failure.exception.__cause__, verificationFailure)
                artifacts = list((root / "output").glob("*.encrypted.json"))
                self.assertEqual(len(artifacts), 1)
            finally:
                for artifact in (root / "output").glob("*.encrypted.json"):
                    artifact.unlink()

    def test_artifact_cleanup_uses_dir_fd_and_refuses_replaced_target(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            artifactPath = (root / "adapter.encrypted.json").resolve()
            artifactPath.write_bytes(b"encrypted")
            details = artifactPath.stat()
            artifact = trainingRunnerModule._PublishedArtifact(
                path=artifactPath,
                device=details.st_dev,
                inode=details.st_ino,
                sizeBytes=details.st_size,
                mtimeNs=details.st_mtime_ns,
            )
            realUnlink = trainingRunnerModule.os.unlink
            observedDirFds: list[int] = []

            def recordDeletion(path: object, *args: object, **kwargs: object):
                dirFd = kwargs.get("dir_fd")
                if str(path) == artifactPath.name:
                    self.assertIsInstance(dirFd, int)
                    observedDirFds.append(dirFd)  # type: ignore[arg-type]
                return realUnlink(path, *args, **kwargs)

            with mock.patch.object(
                trainingRunnerModule.os,
                "unlink",
                side_effect=recordDeletion,
            ):
                trainingRunnerModule._deletePublishedArtifact(artifact)
            self.assertFalse(artifactPath.exists())
            self.assertEqual(len(observedDirFds), 1)

            artifactPath.write_bytes(b"first")
            original = artifactPath.stat()
            replaced = trainingRunnerModule._PublishedArtifact(
                path=artifactPath,
                device=original.st_dev,
                inode=original.st_ino,
                sizeBytes=original.st_size,
                mtimeNs=original.st_mtime_ns,
            )
            artifactPath.unlink()
            artifactPath.write_bytes(b"other")
            with self.assertRaises(trainingRunnerModule.TrainingStorageError):
                trainingRunnerModule._deletePublishedArtifact(replaced)
            self.assertTrue(artifactPath.exists())

    def test_rejects_symlinks_untrusted_executable_and_output_outside_mount(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            mount = root / "mount"
            mount.mkdir()
            inputs, _ = _makeInputs(mount)
            executable = _makeExecutable(mount)
            model = _makeModel(mount)
            linked = mount / "linked-train.jsonl"
            linked.symlink_to(inputs["train"])
            linkedInputs = {**inputs, "train": linked}

            with self.assertRaises(TrainingInputError):
                runMemoryPolicyTraining(
                    linkedInputs,
                    mount / "linked-output",
                    _StaticKeyProvider(),
                    adapterKeyProvider=_AdapterKeyProvider(),
                    modelPath=model,
                    executablePath=executable,
                    processRunner=lambda *_args, **_kwargs: None,
                    storageMountPath=mount,
                    mountValidator=lambda _: True,
                    trustedExecutableRoots=(mount,),
                    tempRoot=root,
                )

            outsideExecutable = _makeExecutable(root)
            with self.assertRaises(TrainingInputError):
                runMemoryPolicyTraining(
                    inputs,
                    mount / "bad-executable",
                    _StaticKeyProvider(),
                    adapterKeyProvider=_AdapterKeyProvider(),
                    modelPath=model,
                    executablePath=outsideExecutable,
                    processRunner=lambda *_args, **_kwargs: None,
                    storageMountPath=mount,
                    mountValidator=lambda _: True,
                    trustedExecutableRoots=(mount,),
                    tempRoot=root,
                )

            with self.assertRaises(RuntimeError):
                runMemoryPolicyTraining(
                    inputs,
                    root / "outside-output",
                    _StaticKeyProvider(),
                    adapterKeyProvider=_AdapterKeyProvider(),
                    modelPath=model,
                    executablePath=executable,
                    processRunner=lambda *_args, **_kwargs: None,
                    storageMountPath=mount,
                    mountValidator=lambda _: True,
                    trustedExecutableRoots=(mount,),
                    tempRoot=root,
                )

    def test_malformed_journal_and_adapter_symlink_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            inputs, _ = _makeInputs(root)
            executable = _makeExecutable(root)
            model = _makeModel(root)
            malformed = EncryptedJournal(
                path=inputs["valid"],
                keyProvider=_StaticKeyProvider(),
                primaryKeyId=TRAINING_DATA_KEY_ID,
            )
            malformed.append({"recordId": "unexpected"})

            with self.assertRaises(TrainingInputError):
                runMemoryPolicyTraining(
                    inputs,
                    root / "malformed-output",
                    _StaticKeyProvider(),
                    adapterKeyProvider=_AdapterKeyProvider(),
                    modelPath=model,
                    executablePath=executable,
                    processRunner=lambda *_args, **_kwargs: None,
                    storageMountPath=root,
                    mountValidator=lambda _: True,
                    trustedExecutableRoots=(root,),
                    tempRoot=root,
                )

    @_requiresSandboxExec
    def test_oversized_examples_and_adapter_files_fail_before_publication(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            inputs, _ = _makeInputs(root)
            executable = _makeExecutable(root)
            model = _makeModel(root)
            processCalls = 0

            def processRunner(command: list[str], **_: object):
                nonlocal processCalls
                processCalls += 1
                adapterPath = Path(command[command.index("--adapter-path") + 1])
                (adapterPath / "adapters.safetensors").write_bytes(b"oversized")
                return subprocess.CompletedProcess(command, 0)

            with (
                mock.patch.object(trainingRunnerModule, "MAX_EXAMPLE_BYTES", 1),
                self.assertRaises(TrainingInputError),
            ):
                runMemoryPolicyTraining(
                    inputs,
                    root / "oversized-example",
                    _StaticKeyProvider(),
                    adapterKeyProvider=_AdapterKeyProvider(),
                    modelPath=model,
                    executablePath=executable,
                    processRunner=processRunner,
                    storageMountPath=root,
                    mountValidator=lambda _: True,
                    trustedExecutableRoots=(root,),
                    tempRoot=root,
                )
            self.assertEqual(processCalls, 0)

            with (
                mock.patch.object(trainingRunnerModule, "MAX_ADAPTER_FILE_BYTES", 1),
                self.assertRaises(TrainingInputError),
            ):
                runMemoryPolicyTraining(
                    inputs,
                    root / "oversized-adapter",
                    _StaticKeyProvider(),
                    adapterKeyProvider=_AdapterKeyProvider(),
                    modelPath=model,
                    executablePath=executable,
                    processRunner=processRunner,
                    storageMountPath=root,
                    mountValidator=lambda _: True,
                    trustedExecutableRoots=(root,),
                    tempRoot=root,
                )
            self.assertEqual(processCalls, 1)
            self.assertEqual(
                list((root / "oversized-adapter").glob("*.encrypted.json")), []
            )

            inputs, _ = _makeInputs(root / "fresh")

            def symlinkRunner(command: list[str], **_: object):
                adapterPath = Path(command[command.index("--adapter-path") + 1])
                (adapterPath / "outside").symlink_to(root / "secret")
                return subprocess.CompletedProcess(command, 0)

            with self.assertRaises(TrainingInputError):
                runMemoryPolicyTraining(
                    inputs,
                    root / "symlink-output",
                    _StaticKeyProvider(),
                    adapterKeyProvider=_AdapterKeyProvider(),
                    modelPath=model,
                    executablePath=executable,
                    processRunner=symlinkRunner,
                    storageMountPath=root,
                    mountValidator=lambda _: True,
                    trustedExecutableRoots=(root,),
                    tempRoot=root,
                )


class TrainingRunnerKeyArchitectureTests(unittest.TestCase):
    def _train(self, root: Path, inputs: dict[str, Path], **kwargs: object):
        executable = _makeExecutable(root)
        model = _makeModel(root)

        def processRunner(command: list[str], **_: object):
            adapterPath = Path(command[command.index("--adapter-path") + 1])
            (adapterPath / "adapters.safetensors").write_bytes(b"weights")
            return subprocess.CompletedProcess(command, 0)

        return runMemoryPolicyTraining(
            inputs,
            root / "output",
            _StaticKeyProvider(),
            adapterKeyProvider=_AdapterKeyProvider(),
            modelPath=model,
            executablePath=executable,
            processRunner=processRunner,
            storageMountPath=root,
            mountValidator=lambda _: True,
            trustedExecutableRoots=(root,),
            tempRoot=root,
            **kwargs,
        )

    @_requiresSandboxExec
    def test_adapter_envelope_carries_adapter_key_id_and_rejects_cross_keys(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            inputs, _ = _makeInputs(root)

            receipt = self._train(root, inputs)

            artifact = Path(receipt.artifactPath)
            envelope = json.loads(artifact.read_text(encoding="utf-8"))
            self.assertEqual(envelope["version"], 2)
            self.assertEqual(envelope["keyId"], ADAPTER_KEY_ID)

            verified = verifyEncryptedAdapter(
                artifact,
                _AdapterKeyProvider(),
                storageMountPath=root,
                mountValidator=lambda _: True,
            )
            self.assertEqual(verified["archiveSha256"], receipt.adapterArchiveSha256)

            with self.assertRaises(TrainingAuthenticationError):
                verifyEncryptedAdapter(
                    artifact,
                    _StaticKeyProvider(),
                    storageMountPath=root,
                    mountValidator=lambda _: True,
                )

            relabeled = dict(envelope)
            relabeled["keyId"] = "journal.v1"
            artifact.write_text(json.dumps(relabeled), encoding="utf-8")
            with self.assertRaises(TrainingAuthenticationError) as caught:
                verifyEncryptedAdapter(
                    artifact,
                    _AdapterKeyProvider(),
                    storageMountPath=root,
                    mountValidator=lambda _: True,
                )
            self.assertIn(ADAPTER_KEY_ID, str(caught.exception))

    def test_legacy_adapter_envelope_requires_the_legacy_key_provider(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            payload = b"legacy adapter archive bytes"
            artifact = root / "legacyAdapter.encrypted.json"
            archiveHash = _forgeLegacyAdapter(artifact, LEGACY_KEY_BYTES, payload)

            with self.assertRaises(TrainingInputError):
                verifyEncryptedAdapter(
                    artifact,
                    _AdapterKeyProvider(),
                    storageMountPath=root,
                    mountValidator=lambda _: True,
                )

            verified = verifyEncryptedAdapter(
                artifact,
                _AdapterKeyProvider(),
                legacyKeyProvider=_LegacyKeyProvider(),
                storageMountPath=root,
                mountValidator=lambda _: True,
            )
            self.assertEqual(verified["archiveSha256"], archiveHash)
            self.assertEqual(verified["archiveBytes"], len(payload))

    @_requiresSandboxExec
    def test_adapter_envelope_binds_admission_metadata_in_the_aad(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            inputs, _ = _makeInputs(root)

            receipt = self._train(root, inputs)

            artifact = Path(receipt.artifactPath)
            envelope = json.loads(artifact.read_text(encoding="utf-8"))
            self.assertEqual(envelope["labelSource"], LABEL_SOURCE_HUMAN)
            self.assertEqual(envelope["adjudicationVersion"], ADJUDICATION_FIXTURE)
            self.assertEqual(envelope["reviewerDecision"], REVIEWER_DECISION_APPROVED)
            self.assertIs(envelope["historicalOnly"], False)

            verified = verifyEncryptedAdapter(
                artifact,
                _AdapterKeyProvider(),
                storageMountPath=root,
                mountValidator=lambda _: True,
            )
            self.assertEqual(verified["labelSource"], LABEL_SOURCE_HUMAN)
            self.assertIs(verified["historicalOnly"], False)

            for field, forged in (
                ("historicalOnly", True),
                ("labelSource", LABEL_SOURCE_POLICY_PROPOSAL),
                ("reviewerDecision", None),
            ):
                with self.subTest(field=field):
                    tampered = dict(envelope)
                    tampered[field] = forged
                    artifact.write_text(json.dumps(tampered), encoding="utf-8")
                    with self.assertRaises(TrainingAuthenticationError):
                        verifyEncryptedAdapter(
                            artifact,
                            _AdapterKeyProvider(),
                            storageMountPath=root,
                            mountValidator=lambda _: True,
                        )

    def test_historical_adapter_reencryption_is_marked_and_authenticated(
        self,
    ) -> None:
        # The migration re-encrypts the smoke-v4 adapter with these exact
        # fields; its historical-only classification is bound in the AAD.
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            payload = b"historical smoke-v4 adapter archive bytes"
            archiveHash = hashlib.sha256(payload).hexdigest()
            associatedData = trainingRunnerModule._artifactAssociatedDataV2(
                archiveHash,
                len(payload),
                labelSource=LABEL_SOURCE_POLICY_PROPOSAL,
                adjudicationVersion=None,
                reviewerDecision=None,
                historicalOnly=True,
            )
            nonce = os.urandom(12)
            ciphertext = AESGCM(b"a" * 32).encrypt(nonce, payload, associatedData)
            envelope = {
                "format": "memoryOs.encryptedAdapter",
                "version": 2,
                "algorithm": "AES-256-GCM",
                "keyId": ADAPTER_KEY_ID,
                "archiveSha256": archiveHash,
                "archiveBytes": len(payload),
                "labelSource": LABEL_SOURCE_POLICY_PROPOSAL,
                "adjudicationVersion": None,
                "reviewerDecision": None,
                "historicalOnly": True,
                "nonce": base64.b64encode(nonce).decode("ascii"),
                "ciphertext": base64.b64encode(ciphertext).decode("ascii"),
            }
            artifact = root / "historicalAdapter.v2.encrypted.json"
            artifact.write_text(json.dumps(envelope) + "\n", encoding="utf-8")

            verified = verifyEncryptedAdapter(
                artifact,
                _AdapterKeyProvider(),
                storageMountPath=root,
                mountValidator=lambda _: True,
            )
            self.assertEqual(verified["archiveSha256"], archiveHash)
            self.assertIs(verified["historicalOnly"], True)
            self.assertEqual(verified["labelSource"], LABEL_SOURCE_POLICY_PROPOSAL)

            unmarked = dict(envelope)
            unmarked["historicalOnly"] = False
            artifact.write_text(json.dumps(unmarked), encoding="utf-8")
            with self.assertRaises(TrainingAuthenticationError):
                verifyEncryptedAdapter(
                    artifact,
                    _AdapterKeyProvider(),
                    storageMountPath=root,
                    mountValidator=lambda _: True,
                )

    def test_cli_defaults_use_per_purpose_keychain_services(self) -> None:
        args = trainMemoryPolicyCli._parser().parse_args(
            ["train", "valid", "test", "out", "--model", "model"]
        )
        self.assertEqual(args.keychain_service, "com.memoryos.trainingData")
        self.assertEqual(args.adapter_keychain_service, "com.memoryos.adapter")
        self.assertFalse(hasattr(args, "legacy_keychain_service"))
        stderr = io.StringIO()
        with redirect_stderr(stderr), self.assertRaises(SystemExit):
            trainMemoryPolicyCli._parser().parse_args(
                [
                    "train",
                    "valid",
                    "test",
                    "out",
                    "--model",
                    "model",
                    "--legacy-keychain-service",
                    "com.memoryos.journal",
                ]
            )


class TrainingAdmissionTests(unittest.TestCase):
    """The P3 label decision, enforced in code before any training runs."""

    def _refusedBeforeTraining(
        self, root: Path, inputs: dict[str, Path]
    ) -> TrainingInputError:
        executable = _makeExecutable(root)
        model = _makeModel(root)
        processCalls = 0

        def processRunner(command: list[str], **_: object):
            nonlocal processCalls
            processCalls += 1
            return subprocess.CompletedProcess(command, 0)

        with self.assertRaises(TrainingInputError) as caught:
            runMemoryPolicyTraining(
                inputs,
                root / "output",
                _StaticKeyProvider(),
                adapterKeyProvider=_AdapterKeyProvider(),
                modelPath=model,
                executablePath=executable,
                processRunner=processRunner,
                storageMountPath=root,
                mountValidator=lambda _: True,
                trustedExecutableRoots=(root,),
                tempRoot=root,
            )
        self.assertEqual(processCalls, 0)
        self.assertEqual(
            list((root / "output").glob("*.encrypted.json")),
            [],
        )
        return caught.exception

    def test_regex_labeled_split_manifest_is_refused(self) -> None:
        # Exactly what the builder emits today: policy-proposed labels.
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            inputs, _ = _makeInputs(
                root,
                manifestOverrides={
                    "labelSource": LABEL_SOURCE_POLICY_PROPOSAL,
                    "adjudicationVersion": None,
                    "reviewerDecision": None,
                },
            )
            self._refusedBeforeTraining(root, inputs)

    def test_manifest_without_admission_metadata_is_refused(self) -> None:
        # The shape of every split written before the admission fields
        # existed, the rekeyed version-2 filter-v4 splits included.
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            inputs, _ = _makeInputs(
                root,
                dropManifestFields=(
                    "labelSource",
                    "adjudicationVersion",
                    "reviewerDecision",
                    "historicalOnly",
                ),
            )
            self._refusedBeforeTraining(root, inputs)

    @_requiresSandboxExec
    def test_filter_v4_split_is_refused_even_with_forged_human_metadata(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            inputs, _ = _makeInputs(root, manifestOverrides={"filterVersion": "4"})
            error = self._refusedBeforeTraining(root, inputs)
            self.assertIn("filter", str(error))

    def test_historical_only_split_is_refused(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            inputs, _ = _makeInputs(root, manifestOverrides={"historicalOnly": True})
            self._refusedBeforeTraining(root, inputs)

    def test_legacy_split_journals_are_refused_for_training(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            inputs = _makeLegacyInputs(root)
            self._refusedBeforeTraining(root, inputs)

            # The training path no longer accepts a legacy key provider at
            # all; re-encryption and historical verification keep their own.
            with self.assertRaises(TypeError):
                runMemoryPolicyTraining(
                    inputs,
                    root / "output-two",
                    _StaticKeyProvider(),
                    adapterKeyProvider=_AdapterKeyProvider(),
                    legacyKeyProvider=_LegacyKeyProvider(),  # type: ignore[call-arg]
                    modelPath=root,
                    executablePath=root / "mlx_lm.lora",
                )

    @_requiresSandboxExec
    def test_splits_disagreeing_on_adjudication_are_refused(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            root.mkdir(mode=0o700, parents=True, exist_ok=True)
            inputs: dict[str, Path] = {}
            for split, adjudication in (
                ("train", ADJUDICATION_FIXTURE),
                ("valid", "adjudication-fixture-2"),
                ("test", ADJUDICATION_FIXTURE),
            ):
                path = root / f"{split}.encrypted.jsonl"
                inputs[split] = path
                _createJournal(
                    path,
                    split,
                    manifestOverrides={"adjudicationVersion": adjudication},
                )
            error = self._refusedBeforeTraining(root, inputs)
            self.assertIn("disagree", str(error))


class TrainingRunnerCliTests(unittest.TestCase):
    @_requiresSandboxExec
    def test_cli_cleanup_failure_returns_storage_error_and_no_success(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            inputs, _ = _makeInputs(root)
            executable = _makeExecutable(root)
            model = _makeModel(root)
            stdout = io.StringIO()
            stderr = io.StringIO()
            workspace: Path | None = None
            realRemoveTree = trainingRunnerModule.shutil.rmtree

            def processRunner(command: list[str], **kwargs: object):
                nonlocal workspace
                workspace = Path(str(kwargs["cwd"]))
                adapterPath = Path(command[command.index("--adapter-path") + 1])
                (adapterPath / "adapters.safetensors").write_bytes(b"adapter")
                return subprocess.CompletedProcess(command, 0)

            try:
                with mock.patch.object(
                    trainingRunnerModule.shutil,
                    "rmtree",
                    side_effect=PermissionError("cleanup refused"),
                ):
                    result = trainMemoryPolicyCli.main(
                        [
                            str(inputs["train"]),
                            str(inputs["valid"]),
                            str(inputs["test"]),
                            str(root / "output"),
                            "--model",
                            str(model),
                            "--executable",
                            str(executable),
                        ],
                        keyProvider=_StaticKeyProvider(),
                        adapterKeyProvider=_AdapterKeyProvider(),
                        processRunner=processRunner,
                        storageMountPath=root,
                        mountValidator=lambda _: True,
                        trustedExecutableRoots=(root,),
                        tempRoot=root,
                        stdout=stdout,
                        stderr=stderr,
                    )
                self.assertEqual(result, 1)
                self.assertEqual(stdout.getvalue(), "")
                self.assertEqual(
                    json.loads(stderr.getvalue()),
                    {"error": "storage_error", "status": "error"},
                )
                self.assertIsNotNone(workspace)
                assert workspace is not None
                self.assertTrue((workspace / "data" / "train.jsonl").exists())
            finally:
                if workspace is not None and workspace.exists():
                    realRemoveTree(workspace)

    @_requiresSandboxExec
    def test_cli_process_failure_is_content_free_json(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            inputs, _ = _makeInputs(root)
            executable = _makeExecutable(root)
            model = _makeModel(root)
            stdout = io.StringIO()
            stderr = io.StringIO()

            def failingRunner(_command: list[str], **_: object):
                raise RuntimeError(PRIVATE_SAMPLE)

            result = trainMemoryPolicyCli.main(
                [
                    str(inputs["train"]),
                    str(inputs["valid"]),
                    str(inputs["test"]),
                    str(root / "output"),
                    "--model",
                    str(model),
                    "--executable",
                    str(executable),
                ],
                keyProvider=_StaticKeyProvider(),
                adapterKeyProvider=_AdapterKeyProvider(),
                processRunner=failingRunner,
                storageMountPath=root,
                mountValidator=lambda _: True,
                trustedExecutableRoots=(root,),
                tempRoot=root,
                stdout=stdout,
                stderr=stderr,
            )

            self.assertEqual(result, 1)
            self.assertEqual(stdout.getvalue(), "")
            self.assertEqual(
                json.loads(stderr.getvalue()),
                {"error": "training_failed", "status": "error"},
            )
            self.assertNotIn(PRIVATE_SAMPLE, stderr.getvalue())


if __name__ == "__main__":
    unittest.main()
