from __future__ import annotations

import base64
import fcntl
import hashlib
import io
import json
import os
import shutil
import signal
import stat
import subprocess
import sys
import tempfile
import threading
import unittest
import uuid
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from itertools import pairwise
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat

import memoryOs.cudaTrainingRunner as cudaRunnerModule
import memoryOs.trainingJobCapability as capabilityModule
import memoryOs.trainingRunner as baseRunnerModule
from memoryOs.cudaTrainingRunner import (
    TrainingInputError,
    TrainingOptions,
    TrainingProcessError,
    TrainingRunnerError,
    TrainingStorageError,
)
from memoryOs.cudaTrainingRunner import (
    runMemoryPolicyTraining as _runMemoryPolicyTraining,
)
from memoryOs.encryptedJournal import (
    ADAPTER_KEY_ID,
    TRAINING_DATA_KEY_ID,
    EncryptedJournal,
)
from memoryOs.trainingData import (
    LABEL_SOURCE_POLICY_PROPOSAL,
    _batchMetadata,
    _batchRecord,
)
from memoryOs.trainingJobCapability import (
    TrainingJobCapabilityError,
    TrainingJobCapabilityReplayError,
)
from memoryOs.trainingRunner import verifyEncryptedAdapter
from scripts import trainMemoryPolicyCuda as cudaCli
from tests.test_trainingRunner import (
    ADJUDICATION_FIXTURE,
    PRIVATE_SAMPLE,
    _AdapterKeyProvider,
    _createJournal,
    _makeInputs,
    _makeLegacyInputs,
    _splitRecords,
    _StaticKeyProvider,
)

_TEST_CAPABILITY_PRIVATE_KEY = Ed25519PrivateKey.generate()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _executable(path: Path) -> Path:
    path.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    path.chmod(0o700)
    return path


def _modelAndManifest(root: Path) -> tuple[Path, Path, str, Path, Path]:
    model = root / "model"
    model.mkdir(mode=0o700)
    (model / "config.json").write_text("{}", encoding="utf-8")
    (model / "weights.safetensors").write_bytes(b"checked model weights")
    (model / "tokenizer.json").write_text("{}", encoding="utf-8")
    trainer = _executable(root / "python")
    bwrap = _executable(root / "bwrap")
    manifest = {
        "format": "memoryOs.trainingModelManifest",
        "version": 1,
        "repositoryIdentifier": "test/model",
        "revision": "0123456789abcdef0123456789abcdef01234567",
        "licenseIdentifier": "Apache-2.0",
        "architecture": "TestForCausalLM",
        "tokenizerHashes": {"tokenizer.json": _sha256(model / "tokenizer.json")},
        "modelFileHashes": {
            "config.json": _sha256(model / "config.json"),
            "weights.safetensors": _sha256(model / "weights.safetensors"),
        },
        "expectedParameterCount": 7_000_000_000,
        "maximumContext": 4096,
        "approvedTrainingCommand": [
            str(trainer),
            "-m",
            "memoryOs.cudaPolicyTrainer",
        ],
    }
    manifestPath = root / "modelManifest.json"
    manifestPath.write_text(
        json.dumps(manifest, separators=(",", ":"), sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return model, manifestPath, _sha256(manifestPath), trainer, bwrap


def _capabilityArguments(
    root: Path,
    inputs: dict[str, Path],
    manifestPath: Path,
    manifestHash: str,
    *,
    options: TrainingOptions | None = None,
    storageMountPath: Path | None = None,
    mountValidator=lambda _: True,
    recipientKeyId: str = ADAPTER_KEY_ID,
    queue: str = "memory-training-test",
    issuer: str = "test-approval",
    trainerExecutableSha256: str | None = None,
    bwrapExecutableSha256: str | None = None,
) -> dict[str, object]:
    selectedOptions = TrainingOptions() if options is None else options
    selectedMount = root if storageMountPath is None else storageMountPath
    splitSetSha256 = cudaRunnerModule.computeEncryptedSplitSetSha256(
        inputs,
        storageMountPath=selectedMount,
        mountValidator=mountValidator,
    )
    manifest = json.loads(manifestPath.read_text(encoding="utf-8"))
    approvedCommand = manifest["approvedTrainingCommand"]
    selectedTrainerHash = (
        _sha256(Path(approvedCommand[0]))
        if trainerExecutableSha256 is None
        else trainerExecutableSha256
    )
    selectedBwrapHash = (
        _sha256(root / "bwrap")
        if bwrapExecutableSha256 is None
        else bwrapExecutableSha256
    )
    commandOptionsSha256 = cudaRunnerModule.computeTrainingCommandOptionsSha256(
        approvedCommand,
        selectedOptions,
        selectedTrainerHash,
        selectedBwrapHash,
    )
    sourceObjectVersions = {
        "train": {"objectKey": "synthetic/train", "versionId": "version-train"},
        "valid": {
            "objectKey": "synthetic/valid",  # gitleaks:allow - synthetic fixture metadata
            "versionId": "version-valid",
        },
        "test": {"objectKey": "synthetic/test", "versionId": "version-test"},
    }
    authorizationRoot = root.resolve() / f"capability-{uuid.uuid4().hex}"
    authorizationRoot.mkdir(mode=0o700)
    signer = _TEST_CAPABILITY_PRIVATE_KEY
    publicKeyBytes = signer.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw)
    now = datetime.now(UTC).replace(microsecond=0)
    unsigned = {
        "format": "memoryOs.trainingJobCapability",
        "version": 1,
        "purpose": "memoryOs.trainingJob.v1",
        "capabilityId": f"capability-{uuid.uuid4().hex}",
        "jobId": "synthetic-job",
        "splitSetSha256": splitSetSha256,
        "sourceObjectVersions": sourceObjectVersions,
        "modelManifestSha256": manifestHash,
        "commandOptionsSha256": commandOptionsSha256,
        "recipientKeyId": recipientKeyId,
        "queue": queue,
        "maximumRuntimeSeconds": selectedOptions.timeoutSeconds,
        "costCeilingCents": 1,
        "attempt": 1,
        "issuer": issuer,
        "issuedAt": (now - timedelta(seconds=5)).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "expiresAt": (now + timedelta(seconds=295)).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    signature = signer.sign(
        json.dumps(
            unsigned,
            ensure_ascii=False,
            separators=(",", ":"),
            sort_keys=True,
        ).encode("utf-8")
    )
    capabilityPath = authorizationRoot / "capability.json"
    capabilityPath.write_text(
        json.dumps(
            {**unsigned, "signature": base64.b64encode(signature).decode("ascii")},
            ensure_ascii=False,
            separators=(",", ":"),
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    capabilityPath.chmod(0o600)
    return {
        "capabilityPath": capabilityPath,
        "capabilityLedgerPath": authorizationRoot / "consumed.jsonl",
        "jobId": unsigned["jobId"],
        "sourceObjectVersions": sourceObjectVersions,
        "costCeilingCents": unsigned["costCeilingCents"],
        "attempt": unsigned["attempt"],
        "_testPublicKeyBytes": publicKeyBytes,
        "_testPolicyIssuer": "test-approval",
        "_testPolicyQueue": "memory-training-test",
    }


def _capabilityCliArguments(arguments: dict[str, object]) -> list[str]:
    versions = arguments["sourceObjectVersions"]
    assert isinstance(versions, dict)
    result = [
        "--capability",
        str(arguments["capabilityPath"]),
        "--capability-ledger",
        str(arguments["capabilityLedgerPath"]),
        "--job-id",
        str(arguments["jobId"]),
        "--cost-ceiling-cents",
        str(arguments["costCeilingCents"]),
        "--attempt",
        str(arguments["attempt"]),
    ]
    for split in ("train", "valid", "test"):
        value = versions[split]
        assert isinstance(value, dict)
        result.extend(
            (
                f"--{split}-source-object",
                str(value["objectKey"]),
                f"--{split}-source-version",
                str(value["versionId"]),
            )
        )
    return result


@contextmanager
def _fixedPolicy(arguments: dict[str, object]):
    policy = SimpleNamespace(
        publicKeyBytes=arguments["_testPublicKeyBytes"],
        issuer=arguments["_testPolicyIssuer"],
        queue=arguments["_testPolicyQueue"],
        recipientKeyId=ADAPTER_KEY_ID,
    )
    with mock.patch.object(
        capabilityModule,
        "_loadTrainingAuthorizationPolicy",
        return_value=policy,
    ):
        yield


def _runnerCapabilityArguments(arguments: dict[str, object]) -> dict[str, object]:
    return {
        name: value for name, value in arguments.items() if not name.startswith("_test")
    }


def _cudaCliMain(
    policyArguments: dict[str, object], *args: object, **kwargs: object
) -> int:
    with _fixedPolicy(policyArguments):
        return cudaCli.main(*args, **kwargs)  # type: ignore[arg-type]


def runMemoryPolicyTraining(
    journalPaths: dict[str, Path],
    destination: Path,
    keyProvider,
    **kwargs: object,
):
    if "capabilityPath" not in kwargs:
        manifestPath = Path(str(kwargs["modelManifestPath"]))
        storageMountPath = Path(
            str(kwargs.get("storageMountPath", manifestPath.parent))
        )
        mountValidator = kwargs.get("mountValidator", lambda _: True)
        kwargs.update(
            _capabilityArguments(
                manifestPath.parent,
                journalPaths,
                manifestPath,
                str(kwargs["modelManifestSha256"]),
                options=kwargs.get("options")  # type: ignore[arg-type]
                if "options" in kwargs
                else None,
                storageMountPath=storageMountPath,
                mountValidator=mountValidator,  # type: ignore[arg-type]
            )
        )
    policyArguments = {
        name: kwargs.pop(name)
        for name in (
            "_testPublicKeyBytes",
            "_testPolicyIssuer",
            "_testPolicyQueue",
        )
    }
    with _fixedPolicy(policyArguments):
        return _runMemoryPolicyTraining(
            journalPaths, destination, keyProvider, **kwargs
        )


def _createJournalWithUser(path: Path, split: str, userContent: str) -> None:
    example = {
        "messages": [
            {"role": "system", "content": "classify"},
            {"role": "user", "content": userContent},
            {
                "role": "assistant",
                "content": '{"action":"ignore","bank":null,"class":null}',
            },
        ]
    }
    batch = _batchRecord(split, 0, [example])
    _, records = _splitRecords(split)
    manifest = dict(records[-1])
    manifest["batchIds"] = [batch["recordId"]]
    manifest["batchMetadata"] = [_batchMetadata(batch)]
    journal = EncryptedJournal(
        path=path,
        keyProvider=_StaticKeyProvider(),
        primaryKeyId=TRAINING_DATA_KEY_ID,
    )
    journal.append(batch)
    journal.append(manifest)


def _run(
    root: Path,
    inputs: dict[str, Path],
    processRunner,
    *,
    destinationName: str = "output",
    keyProvider=None,
):
    model, manifestPath, manifestHash, _trainer, bwrap = _modelAndManifest(root)
    return runMemoryPolicyTraining(
        inputs,
        root / destinationName,
        keyProvider or _StaticKeyProvider(),
        adapterKeyProvider=_AdapterKeyProvider(),
        modelPath=model,
        modelManifestPath=manifestPath,
        modelManifestSha256=manifestHash,
        bwrapPath=bwrap,
        processRunner=processRunner,
        storageMountPath=root,
        mountValidator=lambda _: True,
        trustedExecutableRoots=(root,),
        tempRoot=root,
        tmpfsValidator=lambda _: True,
    )


class CudaTrainingRunnerTests(unittest.TestCase):
    def test_command_options_hash_requires_and_binds_executable_hashes(self) -> None:
        approvedCommand = ["/trusted/python", "-m", "memoryOs.cudaPolicyTrainer"]
        options = TrainingOptions()

        first = cudaRunnerModule.computeTrainingCommandOptionsSha256(
            approvedCommand,
            options,
            "a" * 64,
            "c" * 64,
        )
        differentTrainer = cudaRunnerModule.computeTrainingCommandOptionsSha256(
            approvedCommand,
            options,
            "b" * 64,
            "c" * 64,
        )
        differentBwrap = cudaRunnerModule.computeTrainingCommandOptionsSha256(
            approvedCommand,
            options,
            "a" * 64,
            "d" * 64,
        )

        self.assertNotEqual(first, differentTrainer)
        self.assertNotEqual(first, differentBwrap)
        for invalidHash in ("a" * 63, "A" * 64, "g" * 64):
            with (
                self.subTest(invalidHash=invalidHash),
                self.assertRaises(TrainingInputError),
            ):
                cudaRunnerModule.computeTrainingCommandOptionsSha256(
                    approvedCommand,
                    options,
                    invalidHash,
                    "c" * 64,
                )
            with (
                self.subTest(invalidBwrapHash=invalidHash),
                self.assertRaises(TrainingInputError),
            ):
                cudaRunnerModule.computeTrainingCommandOptionsSha256(
                    approvedCommand,
                    options,
                    "a" * 64,
                    invalidHash,
                )

    def test_expiry_while_waiting_for_ledger_lock_prevents_consumption_and_decryption(
        self,
    ) -> None:
        class CountingKeyProvider:
            calls = 0

            def getKey(self) -> bytes:
                self.calls += 1
                return b"r" * 32

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            inputs, _ = _makeInputs(root / "inputs")
            model, manifestPath, manifestHash, _trainer, bwrap = _modelAndManifest(root)
            capabilityArguments = _capabilityArguments(
                root, inputs, manifestPath, manifestHash
            )
            capabilityPath = Path(capabilityArguments["capabilityPath"])
            envelope = json.loads(capabilityPath.read_text(encoding="utf-8"))
            beforeExpiry = datetime.strptime(
                envelope["issuedAt"], "%Y-%m-%dT%H:%M:%SZ"
            ).replace(tzinfo=UTC) + timedelta(seconds=1)
            atExpiry = datetime.strptime(
                envelope["expiresAt"], "%Y-%m-%dT%H:%M:%SZ"
            ).replace(tzinfo=UTC)
            clock = [beforeExpiry]
            ledgerPath = Path(capabilityArguments["capabilityLedgerPath"])
            ledgerPath.write_bytes(b"")
            ledgerPath.chmod(0o600)
            ledgerDescriptor = os.open(ledgerPath, os.O_RDWR)
            fcntl.flock(ledgerDescriptor, fcntl.LOCK_EX)
            ledgerAttempted = threading.Event()
            failures: list[BaseException] = []
            provider = CountingKeyProvider()
            processCalls = 0
            realOpenLedger = capabilityModule._openLedger

            def openLedger(*args: object, **kwargs: object):
                result = realOpenLedger(*args, **kwargs)
                ledgerAttempted.set()
                return result

            def processRunner(*_args: object, **_kwargs: object):
                nonlocal processCalls
                processCalls += 1
                return subprocess.CompletedProcess([], 0)

            def run() -> None:
                try:
                    _runMemoryPolicyTraining(
                        inputs,
                        root / "output",
                        provider,
                        adapterKeyProvider=_AdapterKeyProvider(),
                        modelPath=model,
                        modelManifestPath=manifestPath,
                        modelManifestSha256=manifestHash,
                        bwrapPath=bwrap,
                        processRunner=processRunner,
                        storageMountPath=root,
                        mountValidator=lambda _: True,
                        trustedExecutableRoots=(root,),
                        tempRoot=root,
                        tmpfsValidator=lambda _: True,
                        **_runnerCapabilityArguments(capabilityArguments),
                    )
                except (
                    TrainingJobCapabilityError,
                    TrainingRunnerError,
                    OSError,
                ) as error:
                    failures.append(error)

            worker = threading.Thread(target=run)
            try:
                with (
                    _fixedPolicy(capabilityArguments),
                    mock.patch.object(
                        capabilityModule, "_utcNow", side_effect=lambda: clock[0]
                    ),
                    mock.patch.object(
                        capabilityModule, "_openLedger", side_effect=openLedger
                    ),
                ):
                    worker.start()
                    self.assertTrue(ledgerAttempted.wait(5))
                    clock[0] = atExpiry
                    fcntl.flock(ledgerDescriptor, fcntl.LOCK_UN)
                    os.close(ledgerDescriptor)
                    ledgerDescriptor = -1
                    worker.join(5)
            finally:
                if ledgerDescriptor >= 0:
                    fcntl.flock(ledgerDescriptor, fcntl.LOCK_UN)
                    os.close(ledgerDescriptor)
            self.assertFalse(worker.is_alive())
            self.assertEqual(len(failures), 1)
            self.assertIsInstance(
                failures[0], capabilityModule.TrainingJobCapabilityExpiredError
            )
            self.assertEqual(ledgerPath.read_bytes(), b"")
            self.assertTrue(capabilityPath.exists())
            self.assertEqual(provider.calls, 0)
            self.assertEqual(processCalls, 0)

    def test_missing_capability_refuses_before_split_decryption(self) -> None:
        class CountingKeyProvider:
            calls = 0

            def getKey(self) -> bytes:
                self.calls += 1
                return b"r" * 32

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            inputs, _ = _makeInputs(root / "inputs")
            model, manifestPath, manifestHash, _trainer, bwrap = _modelAndManifest(root)
            provider = CountingKeyProvider()
            processCalls = 0

            def processRunner(*_args: object, **_kwargs: object):
                nonlocal processCalls
                processCalls += 1
                return subprocess.CompletedProcess([], 0)

            with self.assertRaises(TrainingJobCapabilityError):
                _runMemoryPolicyTraining(
                    inputs,
                    root / "output",
                    provider,
                    adapterKeyProvider=_AdapterKeyProvider(),
                    modelPath=model,
                    modelManifestPath=manifestPath,
                    modelManifestSha256=manifestHash,
                    bwrapPath=bwrap,
                    processRunner=processRunner,
                    storageMountPath=root,
                    mountValidator=lambda _: True,
                    trustedExecutableRoots=(root,),
                    tempRoot=root,
                    tmpfsValidator=lambda _: True,
                )
            self.assertEqual(provider.calls, 0)
            self.assertEqual(processCalls, 0)

    def test_matching_capability_is_consumed_before_training_success(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            inputs, _ = _makeInputs(root / "inputs")
            model, manifestPath, manifestHash, _trainer, bwrap = _modelAndManifest(root)
            capabilityArguments = _capabilityArguments(
                root, inputs, manifestPath, manifestHash
            )

            def processRunner(command: list[str], **_: object):
                adapterPath = Path(command[command.index("--adapter-path") + 1])
                (adapterPath / "adapter_model.safetensors").write_bytes(b"adapter")
                return subprocess.CompletedProcess(command, 0)

            receipt = runMemoryPolicyTraining(
                inputs,
                root / "output",
                _StaticKeyProvider(),
                adapterKeyProvider=_AdapterKeyProvider(),
                modelPath=model,
                modelManifestPath=manifestPath,
                modelManifestSha256=manifestHash,
                bwrapPath=bwrap,
                processRunner=processRunner,
                storageMountPath=root,
                mountValidator=lambda _: True,
                trustedExecutableRoots=(root,),
                tempRoot=root,
                tmpfsValidator=lambda _: True,
                **capabilityArguments,
            )

            self.assertEqual(receipt.status, "trained")
            self.assertFalse(Path(capabilityArguments["capabilityPath"]).exists())
            self.assertTrue(Path(capabilityArguments["capabilityLedgerPath"]).is_file())

    def test_mismatched_capability_is_not_consumed_or_decrypted(self) -> None:
        class CountingKeyProvider:
            calls = 0

            def getKey(self) -> bytes:
                self.calls += 1
                return b"r" * 32

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            inputs, _ = _makeInputs(root / "inputs")
            model, manifestPath, manifestHash, _trainer, bwrap = _modelAndManifest(root)
            capabilityArguments = _capabilityArguments(
                root, inputs, manifestPath, manifestHash, queue="wrong-queue"
            )
            provider = CountingKeyProvider()
            processCalls = 0

            def processRunner(*_args: object, **_kwargs: object):
                nonlocal processCalls
                processCalls += 1
                return subprocess.CompletedProcess([], 0)

            with self.assertRaises(TrainingJobCapabilityError):
                runMemoryPolicyTraining(
                    inputs,
                    root / "output",
                    provider,
                    adapterKeyProvider=_AdapterKeyProvider(),
                    modelPath=model,
                    modelManifestPath=manifestPath,
                    modelManifestSha256=manifestHash,
                    bwrapPath=bwrap,
                    processRunner=processRunner,
                    storageMountPath=root,
                    mountValidator=lambda _: True,
                    trustedExecutableRoots=(root,),
                    tempRoot=root,
                    tmpfsValidator=lambda _: True,
                    **capabilityArguments,
                )
            self.assertEqual(provider.calls, 0)
            self.assertEqual(processCalls, 0)
            self.assertTrue(Path(capabilityArguments["capabilityPath"]).exists())
            self.assertFalse(Path(capabilityArguments["capabilityLedgerPath"]).exists())

    def test_capability_for_different_trainer_hash_refuses_before_decryption(
        self,
    ) -> None:
        class CountingKeyProvider:
            calls = 0

            def getKey(self) -> bytes:
                self.calls += 1
                return b"r" * 32

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            inputs, _ = _makeInputs(root / "inputs")
            model, manifestPath, manifestHash, trainer, bwrap = _modelAndManifest(root)
            differentTrainerHash = "f" * 64
            self.assertNotEqual(_sha256(trainer), differentTrainerHash)
            capabilityArguments = _capabilityArguments(
                root,
                inputs,
                manifestPath,
                manifestHash,
                trainerExecutableSha256=differentTrainerHash,
            )
            provider = CountingKeyProvider()
            processCalls = 0

            def processRunner(*_args: object, **_kwargs: object):
                nonlocal processCalls
                processCalls += 1
                return subprocess.CompletedProcess([], 0)

            with self.assertRaises(TrainingJobCapabilityError):
                runMemoryPolicyTraining(
                    inputs,
                    root / "output",
                    provider,
                    adapterKeyProvider=_AdapterKeyProvider(),
                    modelPath=model,
                    modelManifestPath=manifestPath,
                    modelManifestSha256=manifestHash,
                    bwrapPath=bwrap,
                    processRunner=processRunner,
                    storageMountPath=root,
                    mountValidator=lambda _: True,
                    trustedExecutableRoots=(root,),
                    tempRoot=root,
                    tmpfsValidator=lambda _: True,
                    **capabilityArguments,
                )
            self.assertEqual(provider.calls, 0)
            self.assertEqual(processCalls, 0)
            self.assertTrue(Path(capabilityArguments["capabilityPath"]).exists())
            self.assertFalse(Path(capabilityArguments["capabilityLedgerPath"]).exists())

    def test_capability_for_different_bwrap_hash_refuses_before_decryption(
        self,
    ) -> None:
        class CountingKeyProvider:
            calls = 0

            def getKey(self) -> bytes:
                self.calls += 1
                return b"r" * 32

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            inputs, _ = _makeInputs(root / "inputs")
            model, manifestPath, manifestHash, _trainer, bwrap = _modelAndManifest(root)
            differentBwrapHash = "f" * 64
            self.assertNotEqual(_sha256(bwrap), differentBwrapHash)
            capabilityArguments = _capabilityArguments(
                root,
                inputs,
                manifestPath,
                manifestHash,
                bwrapExecutableSha256=differentBwrapHash,
            )
            provider = CountingKeyProvider()
            processCalls = 0

            def processRunner(*_args: object, **_kwargs: object):
                nonlocal processCalls
                processCalls += 1
                return subprocess.CompletedProcess([], 0)

            with self.assertRaises(TrainingJobCapabilityError):
                runMemoryPolicyTraining(
                    inputs,
                    root / "output",
                    provider,
                    adapterKeyProvider=_AdapterKeyProvider(),
                    modelPath=model,
                    modelManifestPath=manifestPath,
                    modelManifestSha256=manifestHash,
                    bwrapPath=bwrap,
                    processRunner=processRunner,
                    storageMountPath=root,
                    mountValidator=lambda _: True,
                    trustedExecutableRoots=(root,),
                    tempRoot=root,
                    tmpfsValidator=lambda _: True,
                    **capabilityArguments,
                )
            self.assertEqual(provider.calls, 0)
            self.assertEqual(processCalls, 0)
            self.assertTrue(Path(capabilityArguments["capabilityPath"]).exists())
            self.assertFalse(Path(capabilityArguments["capabilityLedgerPath"]).exists())

    def test_runner_refuses_a_recipient_other_than_adapter_v1(self) -> None:
        class CountingKeyProvider:
            calls = 0

            def getKey(self) -> bytes:
                self.calls += 1
                return b"r" * 32

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            inputs, _ = _makeInputs(root / "inputs")
            model, manifestPath, manifestHash, _trainer, bwrap = _modelAndManifest(root)
            capabilityArguments = _capabilityArguments(
                root,
                inputs,
                manifestPath,
                manifestHash,
                recipientKeyId="different-recipient.v1",
            )
            provider = CountingKeyProvider()
            processCalls = 0

            def processRunner(*_args: object, **_kwargs: object):
                nonlocal processCalls
                processCalls += 1
                return subprocess.CompletedProcess([], 0)

            with self.assertRaises(TrainingJobCapabilityError):
                runMemoryPolicyTraining(
                    inputs,
                    root / "output",
                    provider,
                    adapterKeyProvider=_AdapterKeyProvider(),
                    modelPath=model,
                    modelManifestPath=manifestPath,
                    modelManifestSha256=manifestHash,
                    bwrapPath=bwrap,
                    processRunner=processRunner,
                    storageMountPath=root,
                    mountValidator=lambda _: True,
                    trustedExecutableRoots=(root,),
                    tempRoot=root,
                    tmpfsValidator=lambda _: True,
                    **capabilityArguments,
                )
            self.assertEqual(provider.calls, 0)
            self.assertEqual(processCalls, 0)
            self.assertTrue(Path(capabilityArguments["capabilityPath"]).exists())
            self.assertFalse(Path(capabilityArguments["capabilityLedgerPath"]).exists())

    def test_output_lock_blocks_second_run_before_split_decryption(self) -> None:
        class ObservedKeyProvider:
            def __init__(self, called: threading.Event) -> None:
                self.called = called

            def getKey(self) -> bytes:
                self.called.set()
                return b"r" * 32

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            inputs, _ = _makeInputs(root / "inputs")
            model, manifestPath, manifestHash, _trainer, bwrap = _modelAndManifest(root)
            firstEntered = threading.Event()
            releaseFirst = threading.Event()
            secondDecrypted = threading.Event()
            failures: list[BaseException] = []
            processLock = threading.Lock()
            processCalls = 0
            firstCapability = _capabilityArguments(
                root, inputs, manifestPath, manifestHash
            )
            secondCapability = dict(firstCapability)
            copiedCapabilityPath = (
                Path(firstCapability["capabilityPath"]).parent / "capability-copy.json"
            )
            shutil.copyfile(firstCapability["capabilityPath"], copiedCapabilityPath)
            copiedCapabilityPath.chmod(0o600)
            secondCapability["capabilityPath"] = copiedCapabilityPath

            def processRunner(command: list[str], **_: object):
                nonlocal processCalls
                with processLock:
                    processCalls += 1
                    callNumber = processCalls
                if callNumber == 1:
                    firstEntered.set()
                    if not releaseFirst.wait(5):
                        raise RuntimeError("test release timed out")
                adapterPath = Path(command[command.index("--adapter-path") + 1])
                (adapterPath / "adapter_model.safetensors").write_bytes(b"adapter")
                return subprocess.CompletedProcess(command, 0)

            def run(provider, capabilityArguments: dict[str, object]) -> None:
                try:
                    _runMemoryPolicyTraining(
                        inputs,
                        root / "output",
                        provider,
                        adapterKeyProvider=_AdapterKeyProvider(),
                        modelPath=model,
                        modelManifestPath=manifestPath,
                        modelManifestSha256=manifestHash,
                        bwrapPath=bwrap,
                        processRunner=processRunner,
                        storageMountPath=root,
                        mountValidator=lambda _: True,
                        trustedExecutableRoots=(root,),
                        tempRoot=root,
                        tmpfsValidator=lambda _: True,
                        **_runnerCapabilityArguments(capabilityArguments),
                    )
                except (
                    TrainingJobCapabilityError,
                    TrainingRunnerError,
                    OSError,
                ) as error:
                    failures.append(error)

            first = threading.Thread(
                target=run, args=(_StaticKeyProvider(), firstCapability)
            )
            second = threading.Thread(
                target=run,
                args=(ObservedKeyProvider(secondDecrypted), secondCapability),
            )
            with _fixedPolicy(firstCapability):
                first.start()
                self.assertTrue(firstEntered.wait(5))
                second.start()
                try:
                    self.assertFalse(secondDecrypted.wait(0.2))
                finally:
                    releaseFirst.set()
                    first.join(5)
                    second.join(5)
            self.assertFalse(first.is_alive())
            self.assertFalse(second.is_alive())
            self.assertFalse(secondDecrypted.is_set())
            self.assertEqual(len(failures), 1)
            self.assertIsInstance(failures[0], TrainingJobCapabilityReplayError)

    def test_refuses_source_record_overlap_before_workspace_creation(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            inputRoot = root / "inputs"
            inputRoot.mkdir(mode=0o700)
            inputs: dict[str, Path] = {}
            for split, userContent in (
                ("train", PRIVATE_SAMPLE),
                ("valid", PRIVATE_SAMPLE),
                ("test", "different source record"),
            ):
                path = inputRoot / f"{split}.encrypted.jsonl"
                _createJournalWithUser(path, split, userContent)
                inputs[split] = path
            model, manifestPath, manifestHash, _trainer, bwrap = _modelAndManifest(root)
            processCalls = 0

            def processRunner(*_args: object, **_kwargs: object):
                nonlocal processCalls
                processCalls += 1
                return subprocess.CompletedProcess([], 0)

            with (
                mock.patch.object(
                    cudaRunnerModule.tempfile,
                    "mkdtemp",
                    side_effect=AssertionError("workspace created"),
                ),
                self.assertRaises(TrainingInputError),
            ):
                runMemoryPolicyTraining(
                    inputs,
                    root / "output",
                    _StaticKeyProvider(),
                    adapterKeyProvider=_AdapterKeyProvider(),
                    modelPath=model,
                    modelManifestPath=manifestPath,
                    modelManifestSha256=manifestHash,
                    bwrapPath=bwrap,
                    processRunner=processRunner,
                    storageMountPath=root,
                    mountValidator=lambda _: True,
                    trustedExecutableRoots=(root,),
                    tempRoot=root,
                    tmpfsValidator=lambda _: True,
                )
            self.assertEqual(processCalls, 0)

    def test_forwards_every_cuda_training_option(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            inputs, _ = _makeInputs(root / "inputs")
            model, manifestPath, manifestHash, _trainer, bwrap = _modelAndManifest(root)
            commands: list[list[str]] = []

            def processRunner(command: list[str], **_: object):
                commands.append(command)
                adapterPath = Path(command[command.index("--adapter-path") + 1])
                (adapterPath / "adapter_model.safetensors").write_bytes(b"adapter")
                return subprocess.CompletedProcess(command, 0)

            options = TrainingOptions(
                iterations=7,
                batchSize=2,
                numLayers=3,
                learningRate=0.00002,
                maxSequenceLength=768,
                saveEvery=7,
                stepsPerReport=2,
                stepsPerEval=7,
                validationBatches=1,
                testBatches=1,
                seed=19,
                timeoutSeconds=90,
                gradientCheckpointing=False,
            )
            runMemoryPolicyTraining(
                inputs,
                root / "output",
                _StaticKeyProvider(),
                adapterKeyProvider=_AdapterKeyProvider(),
                modelPath=model,
                modelManifestPath=manifestPath,
                modelManifestSha256=manifestHash,
                bwrapPath=bwrap,
                options=options,
                processRunner=processRunner,
                storageMountPath=root,
                mountValidator=lambda _: True,
                trustedExecutableRoots=(root,),
                tempRoot=root,
                tmpfsValidator=lambda _: True,
            )

            command = commands[0]
            for option, expected in (
                ("--iterations", "7"),
                ("--batch-size", "2"),
                ("--num-layers", "3"),
                ("--learning-rate", "2e-05"),
                ("--max-sequence-length", "768"),
                ("--save-every", "7"),
                ("--steps-per-report", "2"),
                ("--steps-per-eval", "7"),
                ("--validation-batches", "1"),
                ("--test-batches", "1"),
                ("--seed", "19"),
            ):
                self.assertEqual(command[command.index(option) + 1], expected)
            self.assertIn("--no-gradient-checkpointing", command)
            self.assertNotIn("--gradient-checkpointing", command)

    def test_manifest_command_cannot_override_runner_arguments_or_add_separator(
        self,
    ) -> None:
        runnerControlledOptions = (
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
        )
        hostileArguments = (
            "--",
            *runnerControlledOptions,
            *(f"{option}=value" for option in runnerControlledOptions),
        )
        for index, hostileArgument in enumerate(hostileArguments):
            with (
                self.subTest(argument=hostileArgument),
                tempfile.TemporaryDirectory() as directory,
            ):
                root = Path(directory)
                inputs, _ = _makeInputs(root / "inputs")
                model, manifestPath, _manifestHash, trainer, bwrap = _modelAndManifest(
                    root
                )
                manifest = json.loads(manifestPath.read_text(encoding="utf-8"))
                manifest["approvedTrainingCommand"] = [
                    str(trainer),
                    "-m",
                    "memoryOs.cudaPolicyTrainer",
                    hostileArgument,
                ]
                manifestPath.write_text(
                    json.dumps(manifest, separators=(",", ":"), sort_keys=True) + "\n",
                    encoding="utf-8",
                )
                processCalls = 0

                def processRunner(*_args: object, **_kwargs: object):
                    nonlocal processCalls
                    processCalls += 1
                    return subprocess.CompletedProcess([], 0)

                with self.assertRaises(TrainingInputError):
                    runMemoryPolicyTraining(
                        inputs,
                        root / f"output-{index}",
                        _StaticKeyProvider(),
                        adapterKeyProvider=_AdapterKeyProvider(),
                        modelPath=model,
                        modelManifestPath=manifestPath,
                        modelManifestSha256=_sha256(manifestPath),
                        bwrapPath=bwrap,
                        processRunner=processRunner,
                        storageMountPath=root,
                        mountValidator=lambda _: True,
                        trustedExecutableRoots=(root,),
                        tempRoot=root,
                        tmpfsValidator=lambda _: True,
                    )
                self.assertEqual(processCalls, 0)

    def test_checks_manifest_and_every_model_file_before_decrypting_inputs(
        self,
    ) -> None:
        class CountingKeyProvider:
            calls = 0

            def getKey(self) -> bytes:
                self.calls += 1
                return b"r" * 32

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            inputs, _ = _makeInputs(root / "inputs")
            model, manifestPath, manifestHash, _trainer, bwrap = _modelAndManifest(root)
            (model / "weights.safetensors").write_bytes(b"tampered")
            provider = CountingKeyProvider()

            with self.assertRaises(TrainingInputError):
                runMemoryPolicyTraining(
                    inputs,
                    root / "output",
                    provider,
                    adapterKeyProvider=_AdapterKeyProvider(),
                    modelPath=model,
                    modelManifestPath=manifestPath,
                    modelManifestSha256=manifestHash,
                    bwrapPath=bwrap,
                    processRunner=lambda *_args, **_kwargs: None,
                    storageMountPath=root,
                    mountValidator=lambda _: True,
                    trustedExecutableRoots=(root,),
                    tempRoot=root,
                    tmpfsValidator=lambda _: True,
                )

            self.assertEqual(provider.calls, 0)
            self.assertEqual(list(root.glob("memoryOs-cuda-training-*")), [])

    def test_refuses_all_inadmissible_inputs_before_workspace_creation(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            cases: list[tuple[str, dict[str, Path]]] = []
            for name, overrides, dropped in (
                (
                    "proposal",
                    {
                        "labelSource": LABEL_SOURCE_POLICY_PROPOSAL,
                        "adjudicationVersion": None,
                        "reviewerDecision": None,
                    },
                    (),
                ),
                ("filter-v4", {"filterVersion": "4"}, ()),
                ("historical", {"historicalOnly": True}, ()),
                (
                    "missing",
                    {},
                    (
                        "labelSource",
                        "adjudicationVersion",
                        "reviewerDecision",
                        "historicalOnly",
                    ),
                ),
            ):
                inputs, _ = _makeInputs(
                    root / name,
                    manifestOverrides=overrides,
                    dropManifestFields=dropped,
                )
                cases.append((name, inputs))
            cases.append(("legacy", _makeLegacyInputs(root / "legacy")))

            mixedRoot = root / "mixed"
            mixedRoot.mkdir(mode=0o700)
            mixed: dict[str, Path] = {}
            for split, adjudication in (
                ("train", ADJUDICATION_FIXTURE),
                ("valid", "different-adjudication"),
                ("test", ADJUDICATION_FIXTURE),
            ):
                path = mixedRoot / f"{split}.encrypted.jsonl"
                _createJournal(
                    path,
                    split,
                    manifestOverrides={"adjudicationVersion": adjudication},
                )
                mixed[split] = path
            cases.append(("mixed", mixed))

            for name, inputs in cases:
                with self.subTest(name=name):
                    caseRoot = root / f"run-{name}"
                    caseRoot.mkdir(mode=0o700)
                    model, manifestPath, manifestHash, _trainer, bwrap = (
                        _modelAndManifest(caseRoot)
                    )
                    processCalls = 0

                    def processRunner(*_args: object, **_kwargs: object):
                        nonlocal processCalls
                        processCalls += 1
                        return subprocess.CompletedProcess([], 0)

                    with (
                        mock.patch.object(
                            cudaRunnerModule.tempfile,
                            "mkdtemp",
                            side_effect=AssertionError("workspace created"),
                        ),
                        self.assertRaises(TrainingInputError),
                    ):
                        runMemoryPolicyTraining(
                            inputs,
                            caseRoot / "output",
                            _StaticKeyProvider(),
                            adapterKeyProvider=_AdapterKeyProvider(),
                            modelPath=model,
                            modelManifestPath=manifestPath,
                            modelManifestSha256=manifestHash,
                            bwrapPath=bwrap,
                            processRunner=processRunner,
                            storageMountPath=root,
                            mountValidator=lambda _: True,
                            trustedExecutableRoots=(caseRoot,),
                            tempRoot=caseRoot,
                            tmpfsValidator=lambda _: True,
                        )
                    self.assertEqual(processCalls, 0)

    def test_uses_private_tmpfs_and_bwrap_with_read_only_model_and_network_off(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            inputs, examples = _makeInputs(root / "inputs")
            observedWorkspace: Path | None = None
            observedCommand: list[str] = []
            observedEnv: dict[str, str] = {}
            tmpfsChecks: list[Path] = []

            def processRunner(command: list[str], **kwargs: object):
                nonlocal observedWorkspace
                observedCommand.extend(command)
                observedWorkspace = Path(str(kwargs["cwd"]))
                observedEnv.update(kwargs["env"])  # type: ignore[arg-type]
                self.assertEqual(stat.S_IMODE(observedWorkspace.stat().st_mode), 0o700)
                for split in ("train", "valid", "test"):
                    path = observedWorkspace / "data" / f"{split}.jsonl"
                    self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o600)
                    self.assertEqual(json.loads(path.read_text()), examples[split])
                adapterPath = Path(command[command.index("--adapter-path") + 1])
                (adapterPath / "adapter_model.safetensors").write_bytes(b"adapter")
                return subprocess.CompletedProcess(command, 0)

            model, manifestPath, manifestHash, _trainer, bwrap = _modelAndManifest(root)
            receipt = runMemoryPolicyTraining(
                inputs,
                root / "output",
                _StaticKeyProvider(),
                adapterKeyProvider=_AdapterKeyProvider(),
                modelPath=model,
                modelManifestPath=manifestPath,
                modelManifestSha256=manifestHash,
                bwrapPath=bwrap,
                processRunner=processRunner,
                storageMountPath=root,
                mountValidator=lambda _: True,
                trustedExecutableRoots=(root,),
                tempRoot=root,
                tmpfsValidator=lambda path: not tmpfsChecks.append(path),
            )

            self.assertEqual(receipt.status, "trained")
            self.assertEqual(tmpfsChecks, [root.resolve()])
            self.assertIsNotNone(observedWorkspace)
            assert observedWorkspace is not None
            self.assertFalse(observedWorkspace.exists())
            self.assertEqual(observedCommand[0], str(bwrap.resolve()))
            self.assertIn("--unshare-net", observedCommand)
            self.assertIn("--die-with-parent", observedCommand)
            self.assertIn("--clearenv", observedCommand)
            roPairs = list(pairwise(observedCommand))
            self.assertIn(("--ro-bind", "/"), roPairs)
            modelIndex = observedCommand.index(str(model.resolve()))
            self.assertEqual(observedCommand[modelIndex - 1], "--ro-bind")
            self.assertEqual(observedCommand[modelIndex + 1], str(model.resolve()))
            workspaceIndex = observedCommand.index(str(observedWorkspace))
            self.assertEqual(observedCommand[workspaceIndex - 1], "--bind")
            self.assertEqual(
                observedCommand[workspaceIndex + 1], str(observedWorkspace)
            )
            self.assertEqual(observedEnv["HF_HUB_OFFLINE"], "1")
            self.assertEqual(observedEnv["WANDB_MODE"], "disabled")
            self.assertNotIn("AWS_SECRET_ACCESS_KEY", observedEnv)
            self.assertIn("--gradient-checkpointing", observedCommand)
            self.assertNotIn("--no-gradient-checkpointing", observedCommand)

    def test_timeout_and_interrupt_terminate_the_process_group(self) -> None:
        class FakeProcess:
            pid = 4242

            def __init__(self, failure: BaseException) -> None:
                self.failure = failure
                self.waitCalls = 0

            def wait(self, *, timeout: float) -> int:
                self.waitCalls += 1
                if self.waitCalls == 1:
                    raise self.failure
                return -signal.SIGKILL

        for failure in (
            subprocess.TimeoutExpired(["bwrap"], 30),
            KeyboardInterrupt(PRIVATE_SAMPLE),
        ):
            with self.subTest(failure=type(failure).__name__):
                process = FakeProcess(failure)
                options: dict[str, object] = {}

                def processFactory(
                    _command: list[str],
                    *,
                    _options: dict[str, object] = options,
                    _process: FakeProcess = process,
                    **kwargs: object,
                ):
                    _options.update(kwargs)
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
                    cudaRunnerModule.os,
                    "killpg",
                    side_effect=recordSignal,
                ):
                    if isinstance(failure, KeyboardInterrupt):
                        with self.assertRaises(KeyboardInterrupt):
                            cudaRunnerModule._runProcessGroup(
                                ["bwrap"],
                                cwd="/dev/shm/private",
                                env={},
                                stdin=subprocess.DEVNULL,
                                stdout=subprocess.DEVNULL,
                                stderr=subprocess.DEVNULL,
                                timeout=30,
                                processFactory=processFactory,
                            )
                    else:
                        with self.assertRaises(TrainingProcessError):
                            cudaRunnerModule._runProcessGroup(
                                ["bwrap"],
                                cwd="/dev/shm/private",
                                env={},
                                stdin=subprocess.DEVNULL,
                                stdout=subprocess.DEVNULL,
                                stderr=subprocess.DEVNULL,
                                timeout=30,
                                processFactory=processFactory,
                            )
                self.assertIs(options["start_new_session"], True)
                self.assertIs(options["shell"], False)
                self.assertEqual(
                    signals,
                    [(process.pid, signal.SIGTERM), (process.pid, signal.SIGKILL)],
                )

    def test_process_group_reaping_survives_a_second_interrupt(self) -> None:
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

        for interruption in (KeyboardInterrupt, SystemExit):
            with self.subTest(interruption=interruption.__name__):
                process = RepeatedInterruptProcess(interruption)
                signals: list[tuple[int, int]] = []

                def recordSignal(
                    pid: int,
                    sent: int,
                    *,
                    _signals: list[tuple[int, int]] = signals,
                ) -> None:
                    _signals.append((pid, sent))

                with (
                    mock.patch.object(
                        cudaRunnerModule.os,
                        "killpg",
                        side_effect=recordSignal,
                    ),
                    self.assertRaises(interruption),
                ):
                    cudaRunnerModule._runProcessGroup(
                        ["bwrap"],
                        cwd="/dev/shm/private",
                        env={},
                        stdin=subprocess.DEVNULL,
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                        timeout=30,
                        processFactory=lambda *_args, selectedProcess=process, **_kwargs: (
                            selectedProcess
                        ),
                    )
                self.assertEqual(
                    signals,
                    [(process.pid, signal.SIGTERM), (process.pid, signal.SIGKILL)],
                )
                self.assertEqual(process.waitCalls, 3)

    def test_revalidates_model_after_plaintext_materialization(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            inputs, _ = _makeInputs(root / "inputs")
            model, manifestPath, manifestHash, _trainer, bwrap = _modelAndManifest(root)
            realWrite = cudaRunnerModule._writeMlxJsonl
            writes = 0
            processCalls = 0

            def writeThenChangeModel(
                path: Path, examples: list[dict[str, object]]
            ) -> None:
                nonlocal writes
                realWrite(path, examples)
                writes += 1
                if writes == 3:
                    (model / "weights.safetensors").write_bytes(b"changed model")

            def processRunner(*_args: object, **_kwargs: object):
                nonlocal processCalls
                processCalls += 1
                return subprocess.CompletedProcess([], 0)

            with (
                mock.patch.object(
                    cudaRunnerModule,
                    "_writeMlxJsonl",
                    side_effect=writeThenChangeModel,
                ),
                self.assertRaises(TrainingInputError),
            ):
                runMemoryPolicyTraining(
                    inputs,
                    root / "output",
                    _StaticKeyProvider(),
                    adapterKeyProvider=_AdapterKeyProvider(),
                    modelPath=model,
                    modelManifestPath=manifestPath,
                    modelManifestSha256=manifestHash,
                    bwrapPath=bwrap,
                    processRunner=processRunner,
                    storageMountPath=root,
                    mountValidator=lambda _: True,
                    trustedExecutableRoots=(root,),
                    tempRoot=root,
                    tmpfsValidator=lambda _: True,
                )
            self.assertEqual(processCalls, 0)
            self.assertEqual(list(root.glob("memoryOs-cuda-training-*")), [])

    def test_process_failure_and_interrupt_remove_plaintext_workspace(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            inputs, _ = _makeInputs(root / "inputs")
            model, manifestPath, manifestHash, _trainer, bwrap = _modelAndManifest(root)
            workspaces: list[Path] = []

            def runWith(processRunner, destination: str) -> None:
                runMemoryPolicyTraining(
                    inputs,
                    root / destination,
                    _StaticKeyProvider(),
                    adapterKeyProvider=_AdapterKeyProvider(),
                    modelPath=model,
                    modelManifestPath=manifestPath,
                    modelManifestSha256=manifestHash,
                    bwrapPath=bwrap,
                    processRunner=processRunner,
                    storageMountPath=root,
                    mountValidator=lambda _: True,
                    trustedExecutableRoots=(root,),
                    tempRoot=root,
                    tmpfsValidator=lambda _: True,
                )

            def failingRunner(command: list[str], **kwargs: object):
                workspaces.append(Path(str(kwargs["cwd"])))
                return subprocess.CompletedProcess(
                    command, 9, PRIVATE_SAMPLE, PRIVATE_SAMPLE
                )

            with self.assertRaises(TrainingProcessError) as failure:
                runWith(failingRunner, "failed-output")
            self.assertNotIn(PRIVATE_SAMPLE, str(failure.exception))
            self.assertFalse(workspaces[-1].exists())

            def interruptedRunner(_command: list[str], **kwargs: object):
                workspaces.append(Path(str(kwargs["cwd"])))
                raise KeyboardInterrupt(PRIVATE_SAMPLE)

            with self.assertRaises(KeyboardInterrupt):
                runWith(interruptedRunner, "interrupted-output")
            self.assertFalse(workspaces[-1].exists())

    def test_refuses_unsafe_paths_mounts_and_executables(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            mount = root / "mount"
            mount.mkdir(mode=0o700)
            inputs, _ = _makeInputs(mount / "inputs")
            model, manifestPath, manifestHash, _trainer, bwrap = _modelAndManifest(root)
            linked = mount / "linked-train.encrypted.jsonl"
            linked.symlink_to(inputs["train"])

            common = {
                "adapterKeyProvider": _AdapterKeyProvider(),
                "modelPath": model,
                "modelManifestPath": manifestPath,
                "modelManifestSha256": manifestHash,
                "bwrapPath": bwrap,
                "processRunner": lambda *_args, **_kwargs: None,
                "storageMountPath": mount,
                "mountValidator": lambda _: True,
                "trustedExecutableRoots": (root,),
                "tempRoot": root,
                "tmpfsValidator": lambda _: True,
            }
            with self.assertRaises(TrainingInputError):
                runMemoryPolicyTraining(
                    {**inputs, "train": linked},
                    mount / "linked-output",
                    _StaticKeyProvider(),
                    **common,
                )
            with self.assertRaises(RuntimeError):
                runMemoryPolicyTraining(
                    inputs,
                    root / "outside-output",
                    _StaticKeyProvider(),
                    **common,
                )
            with self.assertRaises(RuntimeError):
                runMemoryPolicyTraining(
                    inputs,
                    mount / "unmounted-output",
                    _StaticKeyProvider(),
                    **{**common, "mountValidator": lambda _: False},
                )

            unsafeRoot = root / "unsafe-bin"
            unsafeRoot.mkdir(mode=0o700)
            unsafeRoot.chmod(0o777)
            unsafeBwrap = _executable(unsafeRoot / "bwrap")
            with self.assertRaises(TrainingInputError):
                runMemoryPolicyTraining(
                    inputs,
                    mount / "unsafe-executable-output",
                    _StaticKeyProvider(),
                    **{**common, "bwrapPath": unsafeBwrap},
                )

            with self.assertRaises(TrainingInputError):
                runMemoryPolicyTraining(
                    inputs,
                    mount / "missing-bwrap-output",
                    _StaticKeyProvider(),
                    **{**common, "bwrapPath": root / "missing-bwrap"},
                )

    def test_size_limits_fail_before_adapter_publication(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            inputs, _ = _makeInputs(root / "inputs")
            model, manifestPath, manifestHash, _trainer, bwrap = _modelAndManifest(root)
            processCalls = 0

            def processRunner(command: list[str], **_: object):
                nonlocal processCalls
                processCalls += 1
                adapterPath = Path(command[command.index("--adapter-path") + 1])
                (adapterPath / "adapter_model.safetensors").write_bytes(b"oversized")
                return subprocess.CompletedProcess(command, 0)

            common = {
                "adapterKeyProvider": _AdapterKeyProvider(),
                "modelPath": model,
                "modelManifestPath": manifestPath,
                "modelManifestSha256": manifestHash,
                "bwrapPath": bwrap,
                "processRunner": processRunner,
                "storageMountPath": root,
                "mountValidator": lambda _: True,
                "trustedExecutableRoots": (root,),
                "tempRoot": root,
                "tmpfsValidator": lambda _: True,
            }
            with (
                mock.patch.object(baseRunnerModule, "MAX_EXAMPLE_BYTES", 1),
                self.assertRaises(TrainingInputError),
            ):
                runMemoryPolicyTraining(
                    inputs,
                    root / "oversized-example",
                    _StaticKeyProvider(),
                    **common,
                )
            self.assertEqual(processCalls, 0)

            with (
                mock.patch.object(baseRunnerModule, "MAX_ADAPTER_FILE_BYTES", 1),
                self.assertRaises(TrainingInputError),
            ):
                runMemoryPolicyTraining(
                    inputs,
                    root / "oversized-adapter",
                    _StaticKeyProvider(),
                    **common,
                )
            self.assertEqual(processCalls, 1)
            self.assertEqual(
                list((root / "oversized-adapter").glob("*.encrypted.json")), []
            )

    def test_tampering_fails_authenticated_adapter_verification(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            inputs, _ = _makeInputs(root / "inputs")

            def processRunner(command: list[str], **_: object):
                adapterPath = Path(command[command.index("--adapter-path") + 1])
                (adapterPath / "adapter_model.safetensors").write_bytes(b"adapter")
                return subprocess.CompletedProcess(command, 0)

            receipt = _run(root, inputs, processRunner)
            artifact = Path(receipt.artifactPath)
            envelope = json.loads(artifact.read_text(encoding="utf-8"))
            ciphertext = bytearray(base64.b64decode(envelope["ciphertext"]))
            ciphertext[-1] ^= 1
            envelope["ciphertext"] = base64.b64encode(ciphertext).decode("ascii")
            artifact.write_text(json.dumps(envelope), encoding="utf-8")

            with self.assertRaises(baseRunnerModule.TrainingAuthenticationError):
                verifyEncryptedAdapter(
                    artifact,
                    _AdapterKeyProvider(),
                    storageMountPath=root,
                    mountValidator=lambda _: True,
                )

    def test_verification_failure_removes_published_adapter(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            inputs, _ = _makeInputs(root / "inputs")

            def processRunner(command: list[str], **_: object):
                adapterPath = Path(command[command.index("--adapter-path") + 1])
                (adapterPath / "adapter_model.safetensors").write_bytes(b"adapter")
                return subprocess.CompletedProcess(command, 0)

            with (
                mock.patch.object(
                    cudaRunnerModule,
                    "verifyEncryptedAdapter",
                    side_effect=baseRunnerModule.TrainingAuthenticationError(
                        "verification failed"
                    ),
                ),
                self.assertRaises(baseRunnerModule.TrainingAuthenticationError),
            ):
                _run(root, inputs, processRunner)
            self.assertEqual(list((root / "output").glob("*.encrypted.json")), [])

    def test_cleanup_failure_is_visible(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            inputs, _ = _makeInputs(root / "inputs")
            observedWorkspace: Path | None = None
            realRemoveTree = cudaRunnerModule.shutil.rmtree

            def processRunner(command: list[str], **kwargs: object):
                nonlocal observedWorkspace
                observedWorkspace = Path(str(kwargs["cwd"]))
                adapterPath = Path(command[command.index("--adapter-path") + 1])
                (adapterPath / "adapter_model.safetensors").write_bytes(b"adapter")
                return subprocess.CompletedProcess(command, 0)

            try:
                with (
                    mock.patch.object(
                        cudaRunnerModule.shutil,
                        "rmtree",
                        side_effect=PermissionError("cleanup refused"),
                    ),
                    self.assertRaises(TrainingStorageError),
                ):
                    _run(root, inputs, processRunner)
                self.assertIsNotNone(observedWorkspace)
                assert observedWorkspace is not None
                self.assertTrue((observedWorkspace / "data" / "train.jsonl").exists())
            finally:
                if observedWorkspace is not None and observedWorkspace.exists():
                    realRemoveTree(observedWorkspace)

    def test_archive_is_deterministic_and_encrypted_with_adapter_key(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            inputs, _ = _makeInputs(root / "inputs")

            def processRunner(command: list[str], **_: object):
                adapterPath = Path(command[command.index("--adapter-path") + 1])
                (adapterPath / "adapter_config.json").write_text(
                    '{"rank":8}', encoding="utf-8"
                )
                (adapterPath / "adapter_model.safetensors").write_bytes(b"adapter")
                return subprocess.CompletedProcess(command, 0)

            first = _run(root, inputs, processRunner, destinationName="first")
            model = root / "model"
            for path in [*model.iterdir(), model]:
                if path.is_file():
                    path.unlink()
            model.rmdir()
            (root / "modelManifest.json").unlink()
            (root / "python").unlink()
            (root / "bwrap").unlink()
            second = _run(root, inputs, processRunner, destinationName="second")

            self.assertEqual(first.adapterArchiveSha256, second.adapterArchiveSha256)
            envelope = json.loads(Path(first.artifactPath).read_text(encoding="utf-8"))
            self.assertEqual(envelope["keyId"], ADAPTER_KEY_ID)
            verified = verifyEncryptedAdapter(
                first.artifactPath,
                _AdapterKeyProvider(),
                storageMountPath=root,
                mountValidator=lambda _: True,
            )
            self.assertEqual(verified["archiveSha256"], first.adapterArchiveSha256)

    def test_cli_error_is_content_free(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            inputs, _ = _makeInputs(root / "inputs")
            model, manifestPath, manifestHash, _trainer, bwrap = _modelAndManifest(root)
            capabilityArguments = _capabilityArguments(
                root, inputs, manifestPath, manifestHash
            )
            stdout = io.StringIO()
            stderr = io.StringIO()

            def failingRunner(*_args: object, **_kwargs: object):
                raise RuntimeError(PRIVATE_SAMPLE)

            result = _cudaCliMain(
                capabilityArguments,
                [
                    str(inputs["train"]),
                    str(inputs["valid"]),
                    str(inputs["test"]),
                    str(root / "output"),
                    "--model",
                    str(model),
                    "--model-manifest",
                    str(manifestPath),
                    "--model-manifest-sha256",
                    manifestHash,
                    "--bwrap",
                    str(bwrap),
                    *_capabilityCliArguments(capabilityArguments),
                ],
                keyProvider=_StaticKeyProvider(),
                adapterKeyProvider=_AdapterKeyProvider(),
                processRunner=failingRunner,
                storageMountPath=root,
                mountValidator=lambda _: True,
                trustedExecutableRoots=(root,),
                tempRoot=root,
                tmpfsValidator=lambda _: True,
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

    def test_cli_capability_failure_is_content_free_and_not_consumed(self) -> None:
        class CountingKeyProvider:
            calls = 0

            def getKey(self) -> bytes:
                self.calls += 1
                return b"r" * 32

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            inputs, _ = _makeInputs(root / "inputs")
            model, manifestPath, manifestHash, _trainer, bwrap = _modelAndManifest(root)
            capabilityArguments = _capabilityArguments(
                root,
                inputs,
                manifestPath,
                manifestHash,
                queue=PRIVATE_SAMPLE,
            )
            provider = CountingKeyProvider()
            stdout = io.StringIO()
            stderr = io.StringIO()
            processCalls = 0

            def processRunner(*_args: object, **_kwargs: object):
                nonlocal processCalls
                processCalls += 1
                return subprocess.CompletedProcess([], 0)

            result = _cudaCliMain(
                capabilityArguments,
                [
                    str(inputs["train"]),
                    str(inputs["valid"]),
                    str(inputs["test"]),
                    str(root / f"{PRIVATE_SAMPLE}-output"),
                    "--model",
                    str(model),
                    "--model-manifest",
                    str(manifestPath),
                    "--model-manifest-sha256",
                    manifestHash,
                    "--bwrap",
                    str(bwrap),
                    *_capabilityCliArguments(capabilityArguments),
                ],
                keyProvider=provider,
                adapterKeyProvider=_AdapterKeyProvider(),
                processRunner=processRunner,
                storageMountPath=root,
                mountValidator=lambda _: True,
                trustedExecutableRoots=(root,),
                tempRoot=root,
                tmpfsValidator=lambda _: True,
                stdout=stdout,
                stderr=stderr,
            )

            self.assertEqual(result, 1)
            self.assertEqual(stdout.getvalue(), "")
            self.assertEqual(
                json.loads(stderr.getvalue()),
                {"error": "authorization_error", "status": "error"},
            )
            self.assertNotIn(PRIVATE_SAMPLE, stderr.getvalue())
            self.assertEqual(provider.calls, 0)
            self.assertEqual(processCalls, 0)
            self.assertTrue(Path(capabilityArguments["capabilityPath"]).exists())
            self.assertFalse(Path(capabilityArguments["capabilityLedgerPath"]).exists())

    def test_cli_can_disable_gradient_checkpointing(self) -> None:
        args = cudaCli._parser().parse_args(
            [
                "train",
                "valid",
                "test",
                "destination",
                "--model",
                "model",
                "--model-manifest",
                "manifest",
                "--model-manifest-sha256",
                "0" * 64,
                "--no-gradient-checkpointing",
                "--capability",
                "capability",
                "--capability-ledger",
                "ledger",
                "--job-id",
                "job",
                "--cost-ceiling-cents",
                "1",
                "--attempt",
                "1",
                "--train-source-object",
                "train-object",
                "--train-source-version",
                "train-version",
                "--valid-source-object",
                "valid-object",
                "--valid-source-version",
                "valid-version",
                "--test-source-object",
                "test-object",
                "--test-source-version",
                "test-version",
            ]
        )
        self.assertIs(args.gradient_checkpointing, False)

    def test_cli_success_excludes_the_artifact_path(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            inputs, _ = _makeInputs(root / "inputs")
            model, manifestPath, manifestHash, _trainer, bwrap = _modelAndManifest(root)
            capabilityArguments = _capabilityArguments(
                root, inputs, manifestPath, manifestHash
            )
            destination = root / f"{PRIVATE_SAMPLE}-destination"
            stdout = io.StringIO()
            stderr = io.StringIO()

            def processRunner(command: list[str], **_: object):
                adapterPath = Path(command[command.index("--adapter-path") + 1])
                (adapterPath / "adapter_model.safetensors").write_bytes(b"adapter")
                return subprocess.CompletedProcess(command, 0)

            result = _cudaCliMain(
                capabilityArguments,
                [
                    str(inputs["train"]),
                    str(inputs["valid"]),
                    str(inputs["test"]),
                    str(destination),
                    "--model",
                    str(model),
                    "--model-manifest",
                    str(manifestPath),
                    "--model-manifest-sha256",
                    manifestHash,
                    "--bwrap",
                    str(bwrap),
                    *_capabilityCliArguments(capabilityArguments),
                ],
                keyProvider=_StaticKeyProvider(),
                adapterKeyProvider=_AdapterKeyProvider(),
                processRunner=processRunner,
                storageMountPath=root,
                mountValidator=lambda _: True,
                trustedExecutableRoots=(root,),
                tempRoot=root,
                tmpfsValidator=lambda _: True,
                stdout=stdout,
                stderr=stderr,
            )

            self.assertEqual(result, 0)
            self.assertEqual(stderr.getvalue(), "")
            payload = json.loads(stdout.getvalue())
            self.assertNotIn("artifactPath", payload)
            self.assertNotIn(PRIVATE_SAMPLE, stdout.getvalue())
            self.assertEqual(payload["status"], "trained")

    @unittest.skipUnless(
        sys.platform.startswith("linux")
        and os.environ.get("MEMORY_OS_RUN_LIVE_CUDA_TESTS") == "1",
        "live CUDA host checks run only on the authorized Linux rig",
    )
    def test_live_host_controls_are_operator_gated(self) -> None:
        self.assertTrue(Path("/usr/bin/bwrap").is_file())
        self.assertTrue(Path("/dev/shm").is_dir())
        self.assertTrue(cudaRunnerModule.isTmpfs(Path("/dev/shm")))


if __name__ == "__main__":
    unittest.main()
