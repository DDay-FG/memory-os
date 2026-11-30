from __future__ import annotations

import base64
import hashlib
import json
import multiprocessing
import shutil
import tempfile
import unittest
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat

import memoryOs.trainingJobCapability as capabilityModule
from memoryOs.encryptedJournal import ADAPTER_KEY_ID
from memoryOs.trainingJobCapability import (
    TrainingJobCapabilityAuthenticationError,
    TrainingJobCapabilityError,
    TrainingJobCapabilityExpectation,
    TrainingJobCapabilityExpiredError,
    TrainingJobCapabilityReplayError,
    TrainingJobCapabilityStorageError,
    consumeTrainingJobCapability,
    verifyTrainingJobCapability,
)

FIXED_NOW = datetime(2026, 9, 4, 18, 0, 0, tzinfo=UTC)
ACCEPTED_ISSUER = "owner-approval"
ACCEPTED_QUEUE = "memory-training"


def _canonicalBytes(value: object) -> bytes:
    return json.dumps(
        value, ensure_ascii=False, separators=(",", ":"), sort_keys=True
    ).encode("utf-8")


def _expectation(**overrides: object) -> TrainingJobCapabilityExpectation:
    values: dict[str, object] = {
        "jobId": "job-20260904-001",
        "splitSetSha256": "1" * 64,
        "sourceObjectVersions": {
            "train": {"objectKey": "splits/train", "versionId": "version-train"},
            "valid": {"objectKey": "splits/valid", "versionId": "version-valid"},
            "test": {"objectKey": "splits/test", "versionId": "version-test"},
        },
        "modelManifestSha256": "2" * 64,
        "commandOptionsSha256": "3" * 64,
        "maximumRuntimeSeconds": 3600,
        "costCeilingCents": 250,
        "attempt": 1,
    }
    values.update(overrides)
    return TrainingJobCapabilityExpectation(**values)  # type: ignore[arg-type]


def _writeSignedCapability(
    root: Path,
    expectation: TrainingJobCapabilityExpectation,
    *,
    signerOverride: Ed25519PrivateKey | None = None,
    capabilityName: str = "capability.json",
    overrides: dict[str, object] | None = None,
    extraFields: dict[str, object] | None = None,
) -> tuple[Path, bytes]:
    signer = (
        signerOverride if signerOverride is not None else Ed25519PrivateKey.generate()
    )
    publicBytes = signer.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw)
    unsigned: dict[str, object] = {
        "format": "memoryOs.trainingJobCapability",
        "version": 1,
        "purpose": "memoryOs.trainingJob.v1",
        "capabilityId": "capability-20260904-001",
        "jobId": expectation.jobId,
        "splitSetSha256": expectation.splitSetSha256,
        "sourceObjectVersions": {
            split: dict(value)
            for split, value in expectation.sourceObjectVersions.items()
        },
        "modelManifestSha256": expectation.modelManifestSha256,
        "commandOptionsSha256": expectation.commandOptionsSha256,
        "recipientKeyId": ADAPTER_KEY_ID,
        "queue": ACCEPTED_QUEUE,
        "maximumRuntimeSeconds": expectation.maximumRuntimeSeconds,
        "costCeilingCents": expectation.costCeilingCents,
        "attempt": expectation.attempt,
        "issuer": ACCEPTED_ISSUER,
        "issuedAt": "2026-09-04T17:58:00Z",
        "expiresAt": "2026-09-04T18:03:00Z",
    }
    if overrides:
        unsigned.update(overrides)
    signature = signer.sign(_canonicalBytes(unsigned))
    envelope = {**unsigned, "signature": base64.b64encode(signature).decode("ascii")}
    if extraFields:
        envelope.update(extraFields)
    path = root / capabilityName
    path.write_bytes(_canonicalBytes(envelope) + b"\n")
    path.chmod(0o600)
    return path, publicBytes


def _policy(publicKeyBytes: bytes) -> SimpleNamespace:
    return SimpleNamespace(
        publicKeyBytes=publicKeyBytes,
        issuer=ACCEPTED_ISSUER,
        queue=ACCEPTED_QUEUE,
        recipientKeyId=ADAPTER_KEY_ID,
    )


@contextmanager
def _authorization(publicKeyBytes: bytes, *, now: datetime = FIXED_NOW):
    with (
        mock.patch.object(
            capabilityModule,
            "_loadTrainingAuthorizationPolicy",
            return_value=_policy(publicKeyBytes),
        ),
        mock.patch.object(capabilityModule, "_utcNow", return_value=now),
    ):
        yield


def _consumeInProcess(
    capabilityPath: str,
    ledgerPath: str,
    expectation: TrainingJobCapabilityExpectation,
    publicKeyBytes: bytes,
    start,
    results,
) -> None:
    start.wait(5)
    try:
        with _authorization(publicKeyBytes):
            consumeTrainingJobCapability(capabilityPath, ledgerPath, expectation)
        results.put("consumed")
    except TrainingJobCapabilityReplayError:
        results.put("replay")
    except TrainingJobCapabilityError as error:
        results.put(type(error).__name__)


class TrainingJobCapabilityTests(unittest.TestCase):
    def test_fixed_policy_schema_pins_key_issuer_queue_and_recipient(self) -> None:
        publicBytes = (
            Ed25519PrivateKey.generate()
            .public_key()
            .public_bytes(Encoding.Raw, PublicFormat.Raw)
        )
        publicKeyPath = Path("/etc/memoryOs/trainingAuthorization.ed25519.pub")
        policy = {
            "format": "memoryOs.trainingAuthorizationPolicy",
            "version": 1,
            "publicKeyPath": str(publicKeyPath),
            "publicKeySha256": hashlib.sha256(publicBytes).hexdigest(),
            "issuer": ACCEPTED_ISSUER,
            "queue": ACCEPTED_QUEUE,
            "recipientKeyId": ADAPTER_KEY_ID,
        }
        observed: list[Path] = []

        def readControlled(path: Path, _maximum: int) -> bytes:
            observed.append(path)
            if path == capabilityModule.TRAINING_AUTHORIZATION_POLICY_PATH:
                return _canonicalBytes(policy) + b"\n"
            if path == publicKeyPath:
                return base64.b64encode(publicBytes) + b"\n"
            raise AssertionError("unexpected path")

        with mock.patch.object(
            capabilityModule, "_readRootControlledFile", side_effect=readControlled
        ):
            loaded = capabilityModule._loadTrainingAuthorizationPolicy()
        self.assertEqual(
            observed,
            [capabilityModule.TRAINING_AUTHORIZATION_POLICY_PATH, publicKeyPath],
        )
        self.assertEqual(loaded.publicKeyBytes, publicBytes)
        self.assertEqual(loaded.issuer, ACCEPTED_ISSUER)
        self.assertEqual(loaded.queue, ACCEPTED_QUEUE)
        self.assertEqual(loaded.recipientKeyId, ADAPTER_KEY_ID)

        for field, value in (
            ("publicKeySha256", "0" * 64),
            ("recipientKeyId", "other-recipient"),
        ):
            changed = {**policy, field: value}

            def readChanged(
                path: Path,
                _maximum: int,
                selectedChanged: dict[str, object] = changed,
            ) -> bytes:
                if path == capabilityModule.TRAINING_AUTHORIZATION_POLICY_PATH:
                    return _canonicalBytes(selectedChanged) + b"\n"
                return base64.b64encode(publicBytes) + b"\n"

            with (
                mock.patch.object(
                    capabilityModule,
                    "_readRootControlledFile",
                    side_effect=readChanged,
                ),
                self.assertRaises(TrainingJobCapabilityError),
            ):
                capabilityModule._loadTrainingAuthorizationPolicy()

    def test_verifies_closed_signature_from_fixed_policy_only(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            expectation = _expectation()
            capabilityPath, publicBytes = _writeSignedCapability(root, expectation)
            with _authorization(publicBytes):
                verified = verifyTrainingJobCapability(capabilityPath, expectation)
            self.assertEqual(verified.capabilityId, "capability-20260904-001")

            extraPath, _ = _writeSignedCapability(
                root,
                expectation,
                capabilityName="extra.json",
                signerOverride=Ed25519PrivateKey.generate(),
                extraFields={"unexpected": True},
            )
            with (
                _authorization(publicBytes),
                self.assertRaises(TrainingJobCapabilityError),
            ):
                verifyTrainingJobCapability(extraPath, expectation)

            wrongPublic = (
                Ed25519PrivateKey.generate()
                .public_key()
                .public_bytes(Encoding.Raw, PublicFormat.Raw)
            )
            with (
                _authorization(wrongPublic),
                self.assertRaises(TrainingJobCapabilityAuthenticationError),
            ):
                verifyTrainingJobCapability(capabilityPath, expectation)

    def test_rejects_bound_field_mismatch_without_consuming(self) -> None:
        mismatches: dict[str, object] = {
            "jobId": "other-job",
            "splitSetSha256": "a" * 64,
            "sourceObjectVersions": {
                "train": {"objectKey": "other", "versionId": "version-train"},
                "valid": {"objectKey": "splits/valid", "versionId": "version-valid"},
                "test": {"objectKey": "splits/test", "versionId": "version-test"},
            },
            "modelManifestSha256": "b" * 64,
            "commandOptionsSha256": "c" * 64,
            "recipientKeyId": "other-recipient",
            "queue": "other-queue",
            "maximumRuntimeSeconds": 3599,
            "costCeilingCents": 249,
            "attempt": 2,
            "issuer": "other-issuer",
        }
        for field, value in mismatches.items():
            with tempfile.TemporaryDirectory() as directory:
                root = Path(directory).resolve()
                expectation = _expectation()
                capabilityPath, publicBytes = _writeSignedCapability(
                    root, expectation, overrides={field: value}
                )
                ledgerPath = root / "consumed.jsonl"
                with (
                    _authorization(publicBytes),
                    self.assertRaises(TrainingJobCapabilityError),
                ):
                    consumeTrainingJobCapability(
                        capabilityPath, ledgerPath, expectation
                    )
                self.assertFalse(ledgerPath.exists())
                self.assertTrue(capabilityPath.exists())

    def test_rejects_exact_expiry_future_issue_and_overlong_lifetime(self) -> None:
        cases = (
            {"issuedAt": "2026-09-04T17:57:00Z", "expiresAt": "2026-09-04T18:00:00Z"},
            {"issuedAt": "2026-09-04T18:00:31Z", "expiresAt": "2026-09-04T18:03:00Z"},
            {"issuedAt": "2026-09-04T17:57:59Z", "expiresAt": "2026-09-04T18:03:00Z"},
        )
        for overrides in cases:
            with tempfile.TemporaryDirectory() as directory:
                root = Path(directory).resolve()
                expectation = _expectation()
                capabilityPath, publicBytes = _writeSignedCapability(
                    root, expectation, overrides=overrides
                )
                with (
                    _authorization(publicBytes),
                    self.assertRaises(TrainingJobCapabilityExpiredError),
                ):
                    verifyTrainingJobCapability(capabilityPath, expectation)

    def test_consumption_is_atomic_across_processes_and_blocks_replay(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            expectation = _expectation()
            firstPath, publicBytes = _writeSignedCapability(root, expectation)
            secondPath = root / "secondCapability.json"
            shutil.copyfile(firstPath, secondPath)
            secondPath.chmod(0o600)
            ledgerPath = root / "consumed.jsonl"
            context = multiprocessing.get_context("fork")
            start = context.Event()
            results = context.Queue()
            processes = [
                context.Process(
                    target=_consumeInProcess,
                    args=(
                        str(path),
                        str(ledgerPath),
                        expectation,
                        publicBytes,
                        start,
                        results,
                    ),
                )
                for path in (firstPath, secondPath)
            ]
            for process in processes:
                process.start()
            start.set()
            for process in processes:
                process.join(5)
                self.assertFalse(process.is_alive())
                self.assertEqual(process.exitcode, 0)
            self.assertEqual(
                sorted(results.get(timeout=2) for _ in processes),
                ["consumed", "replay"],
            )
            replayPath = firstPath if firstPath.exists() else secondPath
            with (
                _authorization(publicBytes),
                self.assertRaises(TrainingJobCapabilityReplayError),
            ):
                consumeTrainingJobCapability(replayPath, ledgerPath, expectation)

    def test_replacement_after_ledger_commit_is_visible_and_replay_blocked(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            expectation = _expectation()
            capabilityPath, publicBytes = _writeSignedCapability(root, expectation)
            copiedPath = root / "copiedCapability.json"
            shutil.copyfile(capabilityPath, copiedPath)
            copiedPath.chmod(0o600)
            ledgerPath = root / "consumed.jsonl"
            realRecord = capabilityModule._recordConsumption

            def recordThenReplace(*args: object, **kwargs: object) -> None:
                realRecord(*args, **kwargs)
                capabilityPath.unlink()
                capabilityPath.write_text("replacement", encoding="utf-8")
                capabilityPath.chmod(0o600)

            with (
                _authorization(publicBytes),
                mock.patch.object(
                    capabilityModule,
                    "_recordConsumption",
                    side_effect=recordThenReplace,
                ),
                self.assertRaises(TrainingJobCapabilityStorageError),
            ):
                consumeTrainingJobCapability(capabilityPath, ledgerPath, expectation)
            with (
                _authorization(publicBytes),
                self.assertRaises(TrainingJobCapabilityReplayError),
            ):
                consumeTrainingJobCapability(copiedPath, ledgerPath, expectation)

    def test_root_controlled_and_local_paths_reject_unsafe_files(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            unsafePolicy = root / "policy.json"
            unsafePolicy.write_text("{}", encoding="utf-8")
            unsafePolicy.chmod(0o666)
            with self.assertRaises(TrainingJobCapabilityStorageError):
                capabilityModule._readRootControlledFile(unsafePolicy, 1024)

            unsafeParent = root / "unsafe-parent"
            unsafeParent.mkdir(mode=0o700)
            unsafeParent.chmod(0o777)
            parentFile = unsafeParent / "policy.json"
            parentFile.write_text("{}", encoding="utf-8")
            parentFile.chmod(0o400)
            with self.assertRaises(TrainingJobCapabilityStorageError):
                capabilityModule._readRootControlledFile(parentFile, 1024)

            expectation = _expectation()
            capabilityPath, publicBytes = _writeSignedCapability(root, expectation)
            linkedPath = root / "linkedCapability.json"
            linkedPath.symlink_to(capabilityPath)
            with (
                _authorization(publicBytes),
                self.assertRaises(TrainingJobCapabilityStorageError),
            ):
                verifyTrainingJobCapability(linkedPath, expectation)

            realParent = root / "real-parent"
            realParent.mkdir(mode=0o700)
            parentCapability, parentPublic = _writeSignedCapability(
                realParent, expectation
            )
            linkedParent = root / "linked-parent"
            linkedParent.symlink_to(realParent, target_is_directory=True)
            with (
                _authorization(parentPublic),
                self.assertRaises(TrainingJobCapabilityStorageError),
            ):
                verifyTrainingJobCapability(
                    linkedParent / parentCapability.name, expectation
                )

            ledgerPath = root / "consumed.jsonl"
            ledgerPath.write_text("", encoding="utf-8")
            ledgerPath.chmod(0o644)
            with (
                _authorization(publicBytes),
                self.assertRaises(TrainingJobCapabilityStorageError),
            ):
                consumeTrainingJobCapability(capabilityPath, ledgerPath, expectation)


if __name__ == "__main__":
    unittest.main()
