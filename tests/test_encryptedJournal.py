from __future__ import annotations

import base64
import errno
import fcntl
import hashlib
import json
import multiprocessing
import os
import stat
import sys
import tempfile
import unittest
import uuid
from pathlib import Path
from unittest import mock

from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from memoryOs.encryptedJournal import (
    DEFAULT_JOURNAL_HEAD_PATH,
    DEFAULT_JOURNAL_PATH,
    KEYCHAIN_SERVICES,
    LEGACY_KEY_ID,
    TRAINING_DATA_KEY_ID,
    EncryptedJournal,
    FileKeyProvider,
    JournalAuthenticationError,
    JournalError,
    JournalFormatError,
    JournalMissingError,
    KeychainKeyProvider,
    KeyUnavailableError,
    StorageUnavailableError,
)


class _StaticKeyProvider:
    def __init__(self, key: bytes | None = b"k" * 32) -> None:
        self._key = key

    def getKey(self) -> bytes | None:
        return self._key


def _forgeLegacyLine(record: dict[str, object], key: bytes) -> bytes:
    """Build one journal line in the pre-keyId envelope format (version 1)."""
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


def _alwaysMounted(candidate: Path) -> bool:
    return True


class _BlockingRewriteJournal(EncryptedJournal):
    def __init__(
        self,
        *,
        path: Path,
        rewriteEntered: object,
        continueRewrite: object,
    ) -> None:
        super().__init__(path=path, keyProvider=_StaticKeyProvider())
        self._rewriteEntered = rewriteEntered
        self._continueRewrite = continueRewrite

    def _rewrite(
        self,
        records: list[dict[str, object]],
        key: bytes,
        parentDescriptor: int,
        *,
        journalId: str,
        priorState: dict[str, object] | None,
    ) -> None:
        self._rewriteEntered.set()  # type: ignore[attr-defined]
        if not self._continueRewrite.wait(5):  # type: ignore[attr-defined]
            raise RuntimeError("test timed out before allowing journal rewrite")
        super()._rewrite(
            records, key, parentDescriptor, journalId=journalId, priorState=priorState
        )


class _SwappingTempJournal(EncryptedJournal):
    def __init__(
        self,
        *,
        path: Path,
        mountPath: Path,
        journalParent: Path,
        displacedParent: Path,
        outsideParent: Path,
    ) -> None:
        super().__init__(
            path=path,
            keyProvider=_StaticKeyProvider(),
            storageMountPath=mountPath,
            mountValidator=_alwaysMounted,
        )
        self._journalParent = journalParent
        self._displacedParent = displacedParent
        self._outsideParent = outsideParent
        self.swapOccurred = False

    def _createTemporary(self, parentDescriptor: int) -> tuple[int, str]:
        self._journalParent.rename(self._displacedParent)
        self._journalParent.symlink_to(self._outsideParent, target_is_directory=True)
        self.swapOccurred = True
        return super()._createTemporary(parentDescriptor)


def _forgetInChild(journal: EncryptedJournal, recordId: str) -> None:
    journal.forget(recordId)


def _appendInChild(
    journal: EncryptedJournal,
    appendStarted: object,
    appendCompleted: object,
) -> None:
    appendStarted.set()  # type: ignore[attr-defined]
    journal.append({"recordId": "concurrent", "text": "preserve"})
    appendCompleted.set()  # type: ignore[attr-defined]


class EncryptedJournalTests(unittest.TestCase):
    def test_default_keychain_lookup_is_scoped_to_default_account(self) -> None:
        encodedKey = base64.b64encode(b"k" * 32).decode("ascii")
        completed = mock.Mock(stdout=f"{encodedKey}\n")

        with mock.patch(
            "memoryOs.encryptedJournal.subprocess.run", return_value=completed
        ) as run:
            key = KeychainKeyProvider().getKey()

        self.assertEqual(key, b"k" * 32)
        self.assertEqual(
            run.call_args.args[0],
            [
                "/usr/bin/security",
                "find-generic-password",
                "-a",
                "memoryos",
                "-s",
                "com.memoryos.journal",
                "-w",
            ],
        )

    def test_append_and_get_round_trip_without_plaintext_on_disk(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "journal.jsonl"
            journal = EncryptedJournal(path=path, keyProvider=_StaticKeyProvider())
            record = {"recordId": "turn-1", "text": "private memory"}

            record_id = journal.append(record)

            self.assertEqual(record_id, "turn-1")
            self.assertEqual(journal.get(record_id), record)
            self.assertNotIn(b"private memory", path.read_bytes())

    def test_append_generates_an_id_without_mutating_the_callers_record(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            journal = EncryptedJournal(
                path=Path(directory) / "journal.jsonl",
                keyProvider=_StaticKeyProvider(),
            )
            record = {"text": "memory"}

            record_id = journal.append(record)

            self.assertNotIn("recordId", record)
            self.assertEqual(
                journal.get(record_id), {"recordId": record_id, "text": "memory"}
            )

    def test_each_record_uses_a_distinct_nonce(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "journal.jsonl"
            journal = EncryptedJournal(path=path, keyProvider=_StaticKeyProvider())

            journal.append({"recordId": "one", "text": "same"})
            journal.append({"recordId": "two", "text": "same"})

            envelopes = [json.loads(line) for line in path.read_text().splitlines()]
            self.assertNotEqual(envelopes[0]["nonce"], envelopes[1]["nonce"])

    def test_failed_atomic_append_preserves_previous_journal(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "journal.jsonl"
            journal = EncryptedJournal(path=path, keyProvider=_StaticKeyProvider())
            journal.append({"recordId": "existing", "text": "keep"})
            originalBytes = path.read_bytes()

            with (
                mock.patch(
                    "memoryOs.encryptedJournal.os.replace",
                    side_effect=OSError("injected replace failure"),
                ),
                self.assertRaises(StorageUnavailableError),
            ):
                journal.append({"recordId": "new", "text": "do not tear"})

            self.assertEqual(path.read_bytes(), originalBytes)
            self.assertEqual(
                journal.get("existing"), {"recordId": "existing", "text": "keep"}
            )
            self.assertIsNone(journal.get("new"))

    def test_append_completes_all_partial_writes(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "journal.jsonl"
            journal = EncryptedJournal(path=path, keyProvider=_StaticKeyProvider())
            realWrite = os.write

            def partialWrite(descriptor: int, data: bytes) -> int:
                chunkLength = max(1, len(data) // 2)
                return realWrite(descriptor, data[:chunkLength])

            with mock.patch(
                "memoryOs.encryptedJournal.os.write", side_effect=partialWrite
            ):
                try:
                    journal.append({"recordId": "complete", "text": "keep all bytes"})
                except JournalError:
                    self.fail("append must complete partial filesystem writes")

            self.assertEqual(
                journal.get("complete"),
                {"recordId": "complete", "text": "keep all bytes"},
            )

    def test_append_rejects_incomplete_final_record(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "journal.jsonl"
            journal = EncryptedJournal(path=path, keyProvider=_StaticKeyProvider())
            journal.append({"recordId": "existing", "text": "keep"})
            with path.open("ab") as file:
                file.write(b'{"format":"memoryOs.encryptedJournal"')
            malformedBytes = path.read_bytes()

            with self.assertRaises(JournalFormatError):
                journal.append({"recordId": "new", "text": "after recovery"})

            self.assertEqual(path.read_bytes(), malformedBytes)

    def test_append_rejects_complete_malformed_final_record(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "journal.jsonl"
            journal = EncryptedJournal(path=path, keyProvider=_StaticKeyProvider())
            journal.append({"recordId": "existing", "text": "keep"})
            with path.open("ab") as file:
                file.write(b'{"format":\n')
            malformedBytes = path.read_bytes()

            with self.assertRaises(JournalFormatError):
                journal.append({"recordId": "new", "text": "reject"})

            self.assertEqual(path.read_bytes(), malformedBytes)

    def test_tampered_ciphertext_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "journal.jsonl"
            journal = EncryptedJournal(path=path, keyProvider=_StaticKeyProvider())
            journal.append({"recordId": "turn-1", "text": "memory"})
            envelope = json.loads(path.read_text())
            ciphertext = bytearray(base64.b64decode(envelope["ciphertext"]))
            ciphertext[-1] ^= 1
            envelope["ciphertext"] = base64.b64encode(ciphertext).decode("ascii")
            path.write_text(json.dumps(envelope) + "\n")

            with self.assertRaises(JournalAuthenticationError):
                journal.get("turn-1")

    def test_append_is_idempotent_for_matching_record_id_and_content(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "journal.jsonl"
            journal = EncryptedJournal(path=path, keyProvider=_StaticKeyProvider())
            record = {"recordId": "turn:abc", "text": "memory"}

            journal.append(record)
            journal.append(record)

            self.assertEqual(len(path.read_text().splitlines()), 1)

    def test_append_rejects_reused_record_id_with_different_content(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "journal.jsonl"
            journal = EncryptedJournal(path=path, keyProvider=_StaticKeyProvider())
            journal.append({"recordId": "turn:abc", "text": "first"})

            with self.assertRaises(JournalFormatError):
                journal.append({"recordId": "turn:abc", "text": "different"})

    def test_journal_rejects_configured_size_and_count_limits(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "journal.jsonl"
            writer = EncryptedJournal(path=path, keyProvider=_StaticKeyProvider())
            writer.append({"recordId": "turn-1", "text": "bounded"})
            writer.append({"recordId": "turn-2", "text": "bounded"})

            for kwargs in (
                {"maxJournalBytes": 8},
                {"maxLineBytes": 8},
                {"maxDecryptedRecordBytes": 8},
                {"maxRecordCount": 1},
            ):
                with (
                    self.subTest(kwargs=kwargs),
                    self.assertRaises((JournalFormatError, ValueError)),
                ):
                    EncryptedJournal(
                        path=path,
                        keyProvider=_StaticKeyProvider(),
                        **kwargs,
                    ).get("turn-1")

    def test_new_journal_uses_owner_only_permissions(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "journal.jsonl"

            EncryptedJournal(path=path, keyProvider=_StaticKeyProvider()).append(
                {"recordId": "turn-1"}
            )

            self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o600)

    def test_encryption_remains_required_when_mode_hardening_is_unsupported(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "journal.jsonl"
            journal = EncryptedJournal(path=path, keyProvider=_StaticKeyProvider())
            unsupportedModeError = OSError(
                errno.EPERM, "filesystem ignores ownership modes"
            )

            with (
                mock.patch(
                    "memoryOs.encryptedJournal.os.fchmod",
                    side_effect=unsupportedModeError,
                ),
                mock.patch(
                    "memoryOs.encryptedJournal.os.chmod",
                    side_effect=unsupportedModeError,
                ),
            ):
                try:
                    journal.append(
                        {"recordId": "encrypted", "text": "sensitive memory"}
                    )
                except StorageUnavailableError:
                    self.fail("unsupported mode hardening must not disable encryption")

            self.assertNotIn(b"sensitive memory", path.read_bytes())
            self.assertEqual(
                journal.get("encrypted"),
                {"recordId": "encrypted", "text": "sensitive memory"},
            )

    def test_unexpected_mode_hardening_failure_is_not_ignored(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "journal.jsonl"
            journal = EncryptedJournal(path=path, keyProvider=_StaticKeyProvider())
            unexpectedError = OSError(errno.EIO, "injected I/O failure")

            with (
                mock.patch(
                    "memoryOs.encryptedJournal.os.fchmod",
                    side_effect=unexpectedError,
                ),
                self.assertRaises(StorageUnavailableError) as caught,
            ):
                journal.append({"recordId": "turn-1"})

            self.assertIs(caught.exception.__cause__, unexpectedError)

    def test_append_normalizes_filesystem_failure_with_cause(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "journal.jsonl"
            journal = EncryptedJournal(path=path, keyProvider=_StaticKeyProvider())

            with (
                mock.patch.object(
                    journal,
                    "_createTemporary",
                    side_effect=PermissionError("write denied"),
                ),
                self.assertRaises(StorageUnavailableError) as caught,
            ):
                journal.append({"recordId": "turn-1"})

            self.assertIsInstance(caught.exception.__cause__, PermissionError)

    def test_lock_release_failure_is_normalized_with_cause(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "journal.jsonl"
            journal = EncryptedJournal(path=path, keyProvider=_StaticKeyProvider())
            realFlock = fcntl.flock

            def failUnlock(descriptor: int, operation: int) -> None:
                if operation == fcntl.LOCK_UN:
                    raise PermissionError("unlock denied")
                realFlock(descriptor, operation)

            with mock.patch(
                "memoryOs.encryptedJournal.fcntl.flock", side_effect=failUnlock
            ):
                try:
                    journal.append({"recordId": "turn-1"})
                except StorageUnavailableError as error:
                    self.assertIsInstance(error.__cause__, PermissionError)
                except PermissionError:
                    self.fail("lock failures must use StorageUnavailableError")
                else:
                    self.fail("the injected unlock failure must be visible")

    def test_missing_storage_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "unmounted" / "journal.jsonl"
            journal = EncryptedJournal(path=path, keyProvider=_StaticKeyProvider())

            with self.assertRaises(StorageUnavailableError):
                journal.append({"recordId": "turn-1"})

            self.assertFalse(path.parent.exists())

    def test_existing_storage_directory_without_required_mount_fails_closed(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as directory:
            mountPath = Path(directory) / "MEMORY_OS_DATA"
            journalDirectory = mountPath / "memoryOs"
            journalDirectory.mkdir(parents=True)
            path = journalDirectory / "journal.jsonl"
            try:
                journal = EncryptedJournal(
                    path=path,
                    keyProvider=_StaticKeyProvider(),
                    storageMountPath=mountPath,
                    mountValidator=lambda candidate: False,
                )
            except TypeError:
                self.fail("EncryptedJournal must support injected mount validation")

            with self.assertRaises(StorageUnavailableError):
                journal.append({"recordId": "turn-1"})

            self.assertFalse(path.exists())

    def test_default_storage_validates_the_external_mount_root(self) -> None:
        checkedPaths: list[Path] = []

        def rejectMount(candidate: Path) -> bool:
            checkedPaths.append(candidate)
            return False

        try:
            journal = EncryptedJournal(
                keyProvider=_StaticKeyProvider(), mountValidator=rejectMount
            )
        except TypeError:
            self.fail("EncryptedJournal must validate the production mount")

        with self.assertRaises(StorageUnavailableError):
            journal.append({"recordId": "turn-1"})

        self.assertEqual(checkedPaths, [Path("/Volumes/MEMORY_OS_DATA")])

    def test_symlinked_storage_mount_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            realMount = root / "realMount"
            (realMount / "memoryOs").mkdir(parents=True)
            linkedMount = root / "linkedMount"
            linkedMount.symlink_to(realMount, target_is_directory=True)
            path = linkedMount / "memoryOs/journal.jsonl"
            journal = EncryptedJournal(
                path=path,
                keyProvider=_StaticKeyProvider(),
                storageMountPath=linkedMount,
                mountValidator=_alwaysMounted,
            )

            with self.assertRaises(StorageUnavailableError):
                journal.append({"recordId": "turn-1"})

            self.assertFalse(path.exists())

    def test_symlinked_journal_parent_outside_mount_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            mountPath = root / "mount"
            mountPath.mkdir()
            outsideParent = root / "outside"
            outsideParent.mkdir()
            (mountPath / "memoryOs").symlink_to(outsideParent, target_is_directory=True)
            path = mountPath / "memoryOs/journal.jsonl"
            journal = EncryptedJournal(
                path=path,
                keyProvider=_StaticKeyProvider(),
                storageMountPath=mountPath,
                mountValidator=_alwaysMounted,
            )

            with self.assertRaises(StorageUnavailableError):
                journal.append({"recordId": "turn-1"})

            self.assertFalse((outsideParent / "journal.jsonl").exists())

    def test_symlinked_final_journal_path_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            mountPath = root / "mount"
            journalParent = mountPath / "memoryOs"
            journalParent.mkdir(parents=True)
            target = journalParent / "target.jsonl"
            target.write_bytes(b"")
            path = journalParent / "journal.jsonl"
            path.symlink_to(target)
            journal = EncryptedJournal(
                path=path,
                keyProvider=_StaticKeyProvider(),
                storageMountPath=mountPath,
                mountValidator=_alwaysMounted,
            )

            with self.assertRaises(StorageUnavailableError):
                journal.append({"recordId": "turn-1"})

            self.assertEqual(target.read_bytes(), b"")

    def test_ancestor_swap_before_temp_creation_cannot_redirect_write(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            mountPath = root / "mount"
            journalParent = mountPath / "memoryOs"
            journalParent.mkdir(parents=True)
            displacedParent = mountPath / "displacedMemoryOs"
            outsideParent = root / "outside"
            outsideParent.mkdir()
            path = journalParent / "journal.jsonl"
            journal = _SwappingTempJournal(
                path=path,
                mountPath=mountPath,
                journalParent=journalParent,
                displacedParent=displacedParent,
                outsideParent=outsideParent,
            )

            journal.append({"recordId": "turn-1", "text": "encrypted"})

            self.assertTrue(journal.swapOccurred)
            self.assertEqual(list(outsideParent.iterdir()), [])
            recovered = EncryptedJournal(
                path=displacedParent / "journal.jsonl",
                keyProvider=_StaticKeyProvider(),
                storageMountPath=mountPath,
                mountValidator=_alwaysMounted,
            )
            self.assertEqual(
                recovered.get("turn-1"),
                {"recordId": "turn-1", "text": "encrypted"},
            )

    def test_ancestor_swap_before_replace_uses_validated_parent_descriptor(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            mountPath = root / "mount"
            journalParent = mountPath / "memoryOs"
            journalParent.mkdir(parents=True)
            displacedParent = mountPath / "displacedMemoryOs"
            outsideParent = root / "outside"
            outsideParent.mkdir()
            path = journalParent / "journal.jsonl"
            journal = EncryptedJournal(
                path=path,
                keyProvider=_StaticKeyProvider(),
                storageMountPath=mountPath,
                mountValidator=_alwaysMounted,
            )
            journal.append({"recordId": "existing", "text": "keep"})
            realReplace = os.replace
            descriptorRelative = False
            swapped = False

            def swapBeforeReplace(
                source: str | bytes | os.PathLike[str] | os.PathLike[bytes],
                destination: str | bytes | os.PathLike[str] | os.PathLike[bytes],
                *,
                src_dir_fd: int | None = None,
                dst_dir_fd: int | None = None,
            ) -> None:
                nonlocal descriptorRelative, swapped
                if not swapped:
                    journalParent.rename(displacedParent)
                    journalParent.symlink_to(outsideParent, target_is_directory=True)
                    swapped = True
                descriptorRelative = (
                    not Path(source).is_absolute()
                    and not Path(destination).is_absolute()
                    and src_dir_fd is not None
                    and dst_dir_fd is not None
                )
                realReplace(
                    source,
                    destination,
                    src_dir_fd=src_dir_fd,
                    dst_dir_fd=dst_dir_fd,
                )

            with mock.patch(
                "memoryOs.encryptedJournal.os.replace", side_effect=swapBeforeReplace
            ):
                try:
                    journal.append({"recordId": "new", "text": "preserve"})
                except StorageUnavailableError:
                    pass

            self.assertTrue(descriptorRelative)
            self.assertFalse((outsideParent / "journal.jsonl").exists())
            recovered = EncryptedJournal(
                path=displacedParent / "journal.jsonl",
                keyProvider=_StaticKeyProvider(),
                storageMountPath=mountPath,
                mountValidator=_alwaysMounted,
            )
            self.assertEqual(
                recovered.get("new"), {"recordId": "new", "text": "preserve"}
            )

    def test_missing_or_invalid_key_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "journal.jsonl"

            with self.assertRaises(KeyUnavailableError):
                EncryptedJournal(
                    path=path, keyProvider=_StaticKeyProvider(None)
                ).append({"recordId": "turn-1"})
            with self.assertRaises(KeyUnavailableError):
                EncryptedJournal(
                    path=path, keyProvider=_StaticKeyProvider(b"short")
                ).append({"recordId": "turn-1"})

            self.assertFalse(path.exists())

    def test_forget_physically_removes_record_and_preserves_other_records(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "journal.jsonl"
            journal = EncryptedJournal(path=path, keyProvider=_StaticKeyProvider())
            journal.append({"recordId": "forget-me", "text": "remove"})
            journal.append({"recordId": "keep-me", "text": "keep"})

            forgotten = journal.forget("forget-me")

            self.assertTrue(forgotten)
            self.assertIsNone(journal.get("forget-me"))
            self.assertEqual(
                journal.get("keep-me"), {"recordId": "keep-me", "text": "keep"}
            )
            self.assertEqual(len(path.read_text().splitlines()), 2)

    def test_tombstone_and_purge_are_separate_idempotent_operations(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "journal.jsonl"
            journal = EncryptedJournal(path=path, keyProvider=_StaticKeyProvider())
            journal.append({"recordId": "turn-1", "text": "remove"})

            self.assertTrue(journal.tombstone("turn-1"))
            self.assertTrue(journal.tombstone("turn-1"))
            self.assertIsNone(journal.get("turn-1"))
            self.assertEqual(len(path.read_text().splitlines()), 2)

            self.assertTrue(journal.purge("turn-1"))
            self.assertTrue(journal.purge("turn-1"))
            self.assertIsNone(journal.get("turn-1"))
            self.assertEqual(len(path.read_text().splitlines()), 1)

    def test_purge_never_removes_a_live_record_without_a_tombstone(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "journal.jsonl"
            journal = EncryptedJournal(path=path, keyProvider=_StaticKeyProvider())
            record = {"recordId": "turn-1", "text": "retain"}
            journal.append(record)

            self.assertFalse(journal.purge("turn-1"))

            self.assertEqual(journal.get("turn-1"), record)

    def test_purge_resumes_after_interruption_following_tombstone(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "journal.jsonl"
            journal = EncryptedJournal(path=path, keyProvider=_StaticKeyProvider())
            journal.append({"recordId": "turn-1", "text": "remove"})
            journal.tombstone("turn-1")

            resumed = EncryptedJournal(path=path, keyProvider=_StaticKeyProvider())

            self.assertTrue(resumed.purge("turn-1"))
            self.assertIsNone(resumed.get("turn-1"))

    def test_forget_unknown_record_is_an_idempotent_no_op(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "journal.jsonl"
            journal = EncryptedJournal(path=path, keyProvider=_StaticKeyProvider())

            self.assertFalse(journal.forget("missing"))
            self.assertFalse(path.exists())

    def test_forget_retry_completes_rewrite_after_tombstone_append_failure(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "journal.jsonl"
            journal = EncryptedJournal(path=path, keyProvider=_StaticKeyProvider())
            journal.append({"recordId": "forget-me", "text": "remove"})
            journal.append({"recordId": "keep-me", "text": "keep"})

            realReplace = os.replace
            replaceCount = 0

            def failPhysicalRewrite(
                source: str,
                destination: str,
                *,
                src_dir_fd: int | None = None,
                dst_dir_fd: int | None = None,
            ) -> None:
                nonlocal replaceCount
                replaceCount += 1
                if replaceCount == 2:
                    raise OSError("injected rewrite failure")
                realReplace(
                    source,
                    destination,
                    src_dir_fd=src_dir_fd,
                    dst_dir_fd=dst_dir_fd,
                )

            with (
                mock.patch(
                    "memoryOs.encryptedJournal.os.replace",
                    side_effect=failPhysicalRewrite,
                ),
                self.assertRaises(StorageUnavailableError),
            ):
                journal.forget("forget-me")

            self.assertEqual(len(path.read_text().splitlines()), 3)

            self.assertTrue(journal.forget("forget-me"))
            self.assertIsNone(journal.get("forget-me"))
            self.assertEqual(
                journal.get("keep-me"), {"recordId": "keep-me", "text": "keep"}
            )
            self.assertEqual(len(path.read_text().splitlines()), 2)

    def test_append_waits_for_complete_forget_transaction_across_processes(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "journal.jsonl"
            journal = EncryptedJournal(path=path, keyProvider=_StaticKeyProvider())
            journal.append({"recordId": "forget-me", "text": "remove"})
            journal.append({"recordId": "keep-me", "text": "keep"})
            context = multiprocessing.get_context("fork")
            rewriteEntered = context.Event()
            continueRewrite = context.Event()
            appendStarted = context.Event()
            appendCompleted = context.Event()
            forgettingJournal = _BlockingRewriteJournal(
                path=path,
                rewriteEntered=rewriteEntered,
                continueRewrite=continueRewrite,
            )
            appendingJournal = EncryptedJournal(
                path=path, keyProvider=_StaticKeyProvider()
            )
            forgetProcess = context.Process(
                target=_forgetInChild, args=(forgettingJournal, "forget-me")
            )
            appendProcess = context.Process(
                target=_appendInChild,
                args=(appendingJournal, appendStarted, appendCompleted),
            )

            forgetProcess.start()
            self.assertTrue(rewriteEntered.wait(2))
            appendProcess.start()
            self.assertTrue(appendStarted.wait(2))
            try:
                self.assertFalse(appendCompleted.wait(0.5))
            finally:
                continueRewrite.set()
                forgetProcess.join(5)
                appendProcess.join(5)

            self.assertEqual(forgetProcess.exitcode, 0)
            self.assertEqual(appendProcess.exitcode, 0)
            self.assertIsNone(journal.get("forget-me"))
            self.assertEqual(
                journal.get("concurrent"),
                {"recordId": "concurrent", "text": "preserve"},
            )

    def test_default_path_targets_external(self) -> None:
        self.assertEqual(
            DEFAULT_JOURNAL_PATH,
            Path("/Volumes/MEMORY_OS_DATA/memoryOs/encryptedJournal.jsonl"),
        )


class JournalKeyArchitectureAndIntegrityTests(unittest.TestCase):
    def test_key_registry_names_per_purpose_keychain_services(self) -> None:
        self.assertEqual(
            KEYCHAIN_SERVICES,
            {
                "journal.v1": "com.memoryos.journal",
                "journal.v2": "com.memoryos.journal.v2",
                "trainingData.v1": "com.memoryos.trainingData",
                "adapter.v1": "com.memoryos.adapter",
            },
        )
        self.assertEqual(LEGACY_KEY_ID, "journal.v1")
        self.assertEqual(TRAINING_DATA_KEY_ID, "trainingData.v1")

    def test_envelope_carries_key_id_and_journal_id_but_no_key_material(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "journal.jsonl"
            key = b"k" * 32
            journal = EncryptedJournal(path=path, keyProvider=_StaticKeyProvider(key))

            journal.append({"recordId": "turn-1", "text": "private"})

            envelope = json.loads(path.read_text())
            self.assertEqual(
                set(envelope),
                {"ciphertext", "format", "journalId", "keyId", "nonce", "version"},
            )
            self.assertEqual(envelope["version"], 2)
            self.assertEqual(envelope["keyId"], "journal.v1")
            fileBytes = path.read_bytes()
            self.assertNotIn(key, fileBytes)
            self.assertNotIn(base64.b64encode(key), fileBytes)
            self.assertNotIn(b"private", fileBytes)

    def test_reordering_a_tombstone_before_its_target_is_detected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "journal.jsonl"
            journal = EncryptedJournal(path=path, keyProvider=_StaticKeyProvider())
            journal.append({"recordId": "target", "text": "deleted later"})
            journal.tombstone("target")
            lines = path.read_bytes().splitlines(keepends=True)
            self.assertEqual(len(lines), 2)

            path.write_bytes(lines[1] + lines[0])

            with self.assertRaises(JournalAuthenticationError) as caught:
                journal.get("target")
            self.assertIn("reorder", str(caught.exception))

    def test_line_deletion_and_tail_truncation_are_detected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "journal.jsonl"
            journal = EncryptedJournal(path=path, keyProvider=_StaticKeyProvider())
            for name in ("one", "two", "three"):
                journal.append({"recordId": name, "text": name})
            lines = path.read_bytes().splitlines(keepends=True)

            path.write_bytes(lines[0] + lines[2])
            with self.assertRaises(JournalAuthenticationError):
                journal.get("one")

            path.write_bytes(lines[0] + lines[1])
            with self.assertRaises(JournalAuthenticationError):
                journal.get("one")

    def test_cross_journal_line_splice_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            pathA = root / "journalA.jsonl"
            pathB = root / "journalB.jsonl"
            journalA = EncryptedJournal(path=pathA, keyProvider=_StaticKeyProvider())
            journalB = EncryptedJournal(path=pathB, keyProvider=_StaticKeyProvider())
            for name in ("one", "two"):
                journalA.append({"recordId": f"a-{name}", "text": name})
                journalB.append({"recordId": f"b-{name}", "text": name})
            linesA = pathA.read_bytes().splitlines(keepends=True)
            linesB = pathB.read_bytes().splitlines(keepends=True)

            pathA.write_bytes(linesB[0] + linesA[1])
            with self.assertRaises(JournalAuthenticationError):
                journalA.get("a-two")

            pathA.write_bytes(linesA[0] + linesA[1] + linesB[0])
            with self.assertRaises(JournalAuthenticationError):
                journalA.get("a-one")

    def test_legacy_envelopes_stay_readable_and_upgrade_on_write(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "journal.jsonl"
            key = b"k" * 32
            path.write_bytes(
                _forgeLegacyLine({"recordId": "old-1", "text": "kept"}, key)
                + _forgeLegacyLine({"recordId": "old-2", "text": "also kept"}, key)
            )
            journal = EncryptedJournal(path=path, keyProvider=_StaticKeyProvider(key))

            self.assertEqual(
                journal.get("old-1"), {"recordId": "old-1", "text": "kept"}
            )

            journal.append({"recordId": "new-1", "text": "fresh"})

            envelopes = [json.loads(line) for line in path.read_text().splitlines()]
            self.assertEqual([envelope["version"] for envelope in envelopes], [2, 2, 2])
            journalIds = {envelope["journalId"] for envelope in envelopes}
            self.assertEqual(len(journalIds), 1)
            self.assertEqual(
                {envelope["keyId"] for envelope in envelopes}, {"journal.v1"}
            )
            self.assertEqual(
                journal.get("old-2"), {"recordId": "old-2", "text": "also kept"}
            )
            self.assertEqual(
                journal.get("new-1"), {"recordId": "new-1", "text": "fresh"}
            )

    def test_legacy_envelopes_fail_closed_when_legacy_mode_is_disabled(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "journal.jsonl"
            key = b"k" * 32
            path.write_bytes(_forgeLegacyLine({"recordId": "old-1"}, key))
            journal = EncryptedJournal(
                path=path,
                keyProvider=_StaticKeyProvider(key),
                allowLegacyEnvelopes=False,
            )

            with self.assertRaises(JournalAuthenticationError) as caught:
                journal.get("old-1")
            self.assertIn("legacy", str(caught.exception))

    def test_legacy_read_under_another_purpose_needs_explicit_legacy_key(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "split.jsonl"
            legacyKey = b"L" * 32
            trainingKey = b"T" * 32
            path.write_bytes(_forgeLegacyLine({"recordId": "old-1"}, legacyKey))

            withMapping = EncryptedJournal(
                path=path,
                keyProvider=_StaticKeyProvider(trainingKey),
                primaryKeyId=TRAINING_DATA_KEY_ID,
                legacyKeyProvider=_StaticKeyProvider(legacyKey),
            )
            self.assertEqual(withMapping.get("old-1"), {"recordId": "old-1"})

            withoutMapping = EncryptedJournal(
                path=path,
                keyProvider=_StaticKeyProvider(trainingKey),
                primaryKeyId=TRAINING_DATA_KEY_ID,
            )
            with self.assertRaises(KeyUnavailableError):
                withoutMapping.get("old-1")

    def test_key_id_mismatch_is_rejected_even_with_identical_key_bytes(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "split.jsonl"
            sharedBytes = b"s" * 32
            writer = EncryptedJournal(
                path=path,
                keyProvider=_StaticKeyProvider(sharedBytes),
                primaryKeyId=TRAINING_DATA_KEY_ID,
            )
            writer.append({"recordId": "batch-0"})

            reader = EncryptedJournal(
                path=path, keyProvider=_StaticKeyProvider(sharedBytes)
            )
            with self.assertRaises(JournalAuthenticationError) as caught:
                reader.get("batch-0")
            self.assertIn("trainingData.v1", str(caught.exception))
            self.assertIn("journal.v1", str(caught.exception))

    def test_mixed_envelope_versions_are_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "journal.jsonl"
            key = b"k" * 32
            journal = EncryptedJournal(path=path, keyProvider=_StaticKeyProvider(key))
            journal.append({"recordId": "new-1"})

            with path.open("ab") as file:
                file.write(_forgeLegacyLine({"recordId": "old-1"}, key))

            with self.assertRaises(JournalAuthenticationError):
                journal.get("new-1")

    def test_existing_empty_journal_file_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "journal.jsonl"
            path.write_bytes(b"")
            journal = EncryptedJournal(path=path, keyProvider=_StaticKeyProvider())

            with self.assertRaises(JournalFormatError):
                journal.get("turn-1")

    def test_read_all_returns_records_in_authenticated_order(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "journal.jsonl"
            journal = EncryptedJournal(path=path, keyProvider=_StaticKeyProvider())
            self.assertEqual(journal.readAll(), [])
            journal.append({"recordId": "one"})
            journal.append({"recordId": "two"})

            self.assertEqual(
                journal.readAll(), [{"recordId": "one"}, {"recordId": "two"}]
            )

    def test_equal_count_cross_snapshot_line_mix_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "journal.jsonl"
            journal = EncryptedJournal(path=path, keyProvider=_StaticKeyProvider())
            journal.append({"recordId": "target", "text": "sensitive"})
            journal.append({"recordId": "other", "text": "x"})
            snapshotOne = path.read_bytes().splitlines(keepends=True)
            journal.forget("target")
            snapshotTwo = path.read_bytes().splitlines(keepends=True)
            self.assertEqual(len(snapshotOne), len(snapshotTwo))

            path.write_bytes(snapshotOne[0] + snapshotTwo[1])

            with self.assertRaises(JournalAuthenticationError):
                journal.get("target")


class JournalHeadStoreTests(unittest.TestCase):
    def _journal(self, root: Path) -> tuple[EncryptedJournal, Path, Path]:
        path = root / "journal.jsonl"
        headPath = root / "state" / "journal.head.json"
        journal = EncryptedJournal(
            path=path,
            keyProvider=_StaticKeyProvider(),
            headStorePath=headPath,
        )
        return journal, path, headPath

    def test_default_head_path_engages_only_for_the_default_journal(self) -> None:
        self.assertEqual(
            DEFAULT_JOURNAL_HEAD_PATH,
            Path.home() / ".local/state/memoryOs/encryptedJournal.head.json",
        )
        defaultJournal = EncryptedJournal(keyProvider=_StaticKeyProvider())
        self.assertEqual(defaultJournal._headStorePath, DEFAULT_JOURNAL_HEAD_PATH)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "journal.jsonl"
            plain = EncryptedJournal(path=path, keyProvider=_StaticKeyProvider())
            self.assertIsNone(plain._headStorePath)
            plain.append({"recordId": "one"})
            self.assertEqual(
                [
                    entry.name
                    for entry in Path(directory).rglob("*")
                    if "head" in entry.name
                ],
                [],
            )

    def test_full_rollback_to_an_older_snapshot_is_detected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            journal, path, headPath = self._journal(Path(directory))
            journal.append({"recordId": "target", "text": "sensitive"})
            journal.append({"recordId": "other"})
            oldSnapshot = path.read_bytes()
            journal.forget("target")
            self.assertIsNone(journal.get("target"))
            self.assertTrue(headPath.exists())

            path.write_bytes(oldSnapshot)

            with self.assertRaises(JournalAuthenticationError) as caught:
                journal.get("target")
            self.assertIn("rollback", str(caught.exception))

    @staticmethod
    def _failingJournalReplace(journalName: str):
        """Fail only the journal replacement; head replacements proceed."""
        realReplace = os.replace

        def replace(
            source: str | bytes | os.PathLike[str] | os.PathLike[bytes],
            destination: str | bytes | os.PathLike[str] | os.PathLike[bytes],
            *,
            src_dir_fd: int | None = None,
            dst_dir_fd: int | None = None,
        ) -> None:
            if Path(os.fspath(destination)).name == journalName:
                raise OSError("injected crash at the journal replace")
            realReplace(
                source,
                destination,
                src_dir_fd=src_dir_fd,
                dst_dir_fd=dst_dir_fd,
            )

        return replace

    def test_crash_before_journal_replace_recovers_without_owner_action(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as directory:
            journal, path, _headPath = self._journal(Path(directory))
            journal.append({"recordId": "one"})
            beforeBytes = path.read_bytes()

            with (
                mock.patch(
                    "memoryOs.encryptedJournal.os.replace",
                    side_effect=self._failingJournalReplace(path.name),
                ),
                self.assertRaises(StorageUnavailableError),
            ):
                journal.append({"recordId": "two"})

            self.assertEqual(path.read_bytes(), beforeBytes)
            self.assertEqual(journal.get("one"), {"recordId": "one"})
            journal.append({"recordId": "two"})
            self.assertEqual(journal.get("two"), {"recordId": "two"})

    def test_crash_between_journal_replace_and_head_commit_recovers(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            journal, _path, _headPath = self._journal(Path(directory))
            journal.append({"recordId": "one"})
            realWriteHead = journal._writeHeadFile
            calls = 0

            def commitCrash(payload: dict[str, object], key: bytes) -> None:
                nonlocal calls
                calls += 1
                if calls == 2:
                    raise OSError("injected crash before head commit")
                realWriteHead(payload, key)

            with (
                mock.patch.object(journal, "_writeHeadFile", side_effect=commitCrash),
                self.assertRaises(StorageUnavailableError),
            ):
                journal.append({"recordId": "two"})

            self.assertEqual(calls, 2)
            self.assertEqual(journal.get("two"), {"recordId": "two"})
            journal.append({"recordId": "three"})
            self.assertEqual(journal.get("three"), {"recordId": "three"})

    def test_repeated_interruptions_promote_intent_and_keep_journal_readable(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as directory:
            journal, path, headPath = self._journal(Path(directory))
            journal.append({"recordId": "one"})

            # First interruption: the journal replacement lands, the head
            # commit does not. The journal now matches only the intent entry.
            realWriteHead = journal._writeHeadFile
            calls = 0

            def commitCrash(payload: dict[str, object], key: bytes) -> None:
                nonlocal calls
                calls += 1
                if calls == 2:
                    raise OSError("injected crash before head commit")
                realWriteHead(payload, key)

            with (
                mock.patch.object(journal, "_writeHeadFile", side_effect=commitCrash),
                self.assertRaises(StorageUnavailableError),
            ):
                journal.append({"recordId": "two"})

            # Second interruption: the next write fails at the journal
            # replacement, after its intent is written. The write must first
            # promote the intent-matching current journal to committed.
            with (
                mock.patch(
                    "memoryOs.encryptedJournal.os.replace",
                    side_effect=self._failingJournalReplace(path.name),
                ),
                self.assertRaises(StorageUnavailableError),
            ):
                journal.append({"recordId": "three"})

            head = json.loads(headPath.read_text())
            self.assertEqual(head["committed"]["count"], 2)
            self.assertEqual(head["intent"]["count"], 3)
            self.assertEqual(journal.get("two"), {"recordId": "two"})

            # Third interruption: the same failure again; still readable with
            # no commitHead and no owner action.
            with (
                mock.patch(
                    "memoryOs.encryptedJournal.os.replace",
                    side_effect=self._failingJournalReplace(path.name),
                ),
                self.assertRaises(StorageUnavailableError),
            ):
                journal.append({"recordId": "three"})
            self.assertEqual(journal.get("two"), {"recordId": "two"})

            journal.append({"recordId": "three"})
            self.assertEqual(journal.get("three"), {"recordId": "three"})
            head = json.loads(headPath.read_text())
            self.assertIsNone(head["intent"])
            self.assertEqual(head["committed"]["count"], 3)

    def test_head_writes_fsync_the_head_parent_directory(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            journal, _path, headPath = self._journal(Path(directory))
            journal.append({"recordId": "one"})
            headParentInode = headPath.parent.stat().st_ino
            realFsync = os.fsync
            syncedInodes: list[int] = []

            def recordFsync(descriptor: int) -> None:
                syncedInodes.append(os.fstat(descriptor).st_ino)
                realFsync(descriptor)

            with mock.patch(
                "memoryOs.encryptedJournal.os.fsync", side_effect=recordFsync
            ):
                journal.append({"recordId": "two"})

            # One fsync for the intent replacement and one for the commit.
            self.assertGreaterEqual(syncedInodes.count(headParentInode), 2)

    @staticmethod
    def _journalEvidence(path: Path) -> tuple[str, str]:
        """Out-of-band evidence a backup would supply: file hash and identity."""
        fileHash = hashlib.sha256(path.read_bytes()).hexdigest()
        journalId = json.loads(path.read_text().splitlines()[0])["journalId"]
        return fileHash, journalId

    def test_missing_head_fails_closed_and_commit_head_recovers(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            journal, path, headPath = self._journal(Path(directory))
            journal.append({"recordId": "one"})
            headPath.unlink()

            with self.assertRaises(JournalAuthenticationError) as caught:
                journal.get("one")
            self.assertIn("commitHead", str(caught.exception))

            fileHash, journalId = self._journalEvidence(path)
            journal.commitHead(
                expectedJournalSha256=fileHash, expectedJournalId=journalId
            )
            self.assertEqual(journal.get("one"), {"recordId": "one"})

    def test_commit_head_requires_matching_out_of_band_evidence(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            journal, path, headPath = self._journal(Path(directory))
            journal.append({"recordId": "one"})
            headPath.unlink()
            fileHash, journalId = self._journalEvidence(path)

            with self.assertRaises(TypeError):
                journal.commitHead()  # type: ignore[call-arg]
            with self.assertRaises(ValueError):
                journal.commitHead(
                    expectedJournalSha256="not-a-hash", expectedJournalId=journalId
                )
            with self.assertRaises(ValueError):
                journal.commitHead(
                    expectedJournalSha256=fileHash, expectedJournalId="not-a-uuid"
                )
            with self.assertRaises(JournalAuthenticationError):
                journal.commitHead(
                    expectedJournalSha256="f" * 64, expectedJournalId=journalId
                )
            with self.assertRaises(JournalAuthenticationError):
                journal.commitHead(
                    expectedJournalSha256=fileHash,
                    expectedJournalId=str(uuid.uuid4()),
                )

            # Every rejected call leaves the journal failing closed.
            with self.assertRaises(JournalAuthenticationError):
                journal.get("one")

            journal.commitHead(
                expectedJournalSha256=fileHash, expectedJournalId=journalId
            )
            self.assertEqual(journal.get("one"), {"recordId": "one"})

    def test_commit_head_binds_evidence_to_the_bytes_that_receive_the_head(
        self,
    ) -> None:
        """An older same-identity snapshot swapped in after the evidence
        check must not receive a matching committed head."""
        with tempfile.TemporaryDirectory() as directory:
            journal, path, headPath = self._journal(Path(directory))
            journal.append({"recordId": "one"})
            olderSnapshot = path.read_bytes()
            journal.append({"recordId": "two"})
            currentSnapshot = path.read_bytes()
            fileHash, journalId = self._journalEvidence(path)
            headPath.unlink()

            # Substitute the file directly after commitHead's one read of it,
            # the interval where the retired two-open code re-read the path.
            realRead = journal._readJournalBytes

            def readThenSubstitute(parentDescriptor: int) -> bytes:
                journalBytes = realRead(parentDescriptor)
                path.write_bytes(olderSnapshot)
                return journalBytes

            with mock.patch.object(
                journal, "_readJournalBytes", side_effect=readThenSubstitute
            ):
                journal.commitHead(
                    expectedJournalSha256=fileHash, expectedJournalId=journalId
                )

            # The head must describe the verified bytes, so the substituted
            # older snapshot fails normal head verification.
            with self.assertRaises(JournalAuthenticationError):
                journal.readAll()

            # The snapshot the evidence described reads normally.
            path.write_bytes(currentSnapshot)
            self.assertEqual(len(journal.readAll()), 2)

    def test_migration_rehearsal_preserves_prior_head_and_supports_rollback(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            journalPath = root / "journal.jsonl"
            headPath = root / "state" / "journal.head.json"
            oldProvider = _StaticKeyProvider(b"o" * 32)
            source = EncryptedJournal(
                path=journalPath, keyProvider=oldProvider, headStorePath=headPath
            )
            source.append({"recordId": "one", "text": "memory"})
            source.append({"recordId": "two"})
            priorJournalBytes = journalPath.read_bytes()
            priorHeadBytes = headPath.read_bytes()

            # Re-encrypt to staging names under the new key. The originals
            # stay untouched until the switch-over.
            newProvider = _StaticKeyProvider(b"n" * 32)
            stagedJournal = root / "journal.v2.jsonl"
            stagedHead = root / "state" / "journal.v2.head.json"
            target = EncryptedJournal(
                path=stagedJournal,
                keyProvider=newProvider,
                primaryKeyId="journal.v2",
                headStorePath=stagedHead,
                allowLegacyEnvelopes=False,
            )
            for record in source.readAll():
                target.append(record)
            self.assertEqual(len(target.readAll()), 2)

            # Switch over; the prior journal AND its head move to retired
            # names instead of being overwritten or dropped.
            retiredJournal = root / "journal.legacy-retired.jsonl"
            retiredHead = root / "state" / "journal.head.legacy-retired.json"
            journalPath.rename(retiredJournal)
            headPath.rename(retiredHead)
            stagedJournal.rename(journalPath)
            stagedHead.rename(headPath)
            migrated = EncryptedJournal(
                path=journalPath,
                keyProvider=newProvider,
                primaryKeyId="journal.v2",
                headStorePath=headPath,
                allowLegacyEnvelopes=False,
            )
            self.assertEqual(migrated.get("one"), {"recordId": "one", "text": "memory"})

            # Rollback restores the prior journal and its preserved head, and
            # the prior key reads it with head verification intact.
            journalPath.rename(stagedJournal)
            headPath.rename(stagedHead)
            retiredJournal.rename(journalPath)
            retiredHead.rename(headPath)
            self.assertEqual(journalPath.read_bytes(), priorJournalBytes)
            self.assertEqual(headPath.read_bytes(), priorHeadBytes)
            rolledBack = EncryptedJournal(
                path=journalPath, keyProvider=oldProvider, headStorePath=headPath
            )
            self.assertEqual(
                rolledBack.get("one"), {"recordId": "one", "text": "memory"}
            )

            # Losing the prior head is exactly what the preservation step
            # prevents: without it the rolled-back journal fails closed.
            headPath.unlink()
            with self.assertRaises(JournalAuthenticationError):
                rolledBack.get("one")

    def test_tampered_or_foreign_head_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            journal, _path, headPath = self._journal(Path(directory))
            journal.append({"recordId": "one"})
            head = json.loads(headPath.read_text())
            head["committed"]["count"] = 2
            headPath.write_text(json.dumps(head))

            with self.assertRaises(JournalAuthenticationError):
                journal.get("one")

    def test_missing_journal_with_committed_head_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            journal, path, _headPath = self._journal(Path(directory))
            journal.append({"recordId": "one"})
            path.unlink()

            with self.assertRaises(JournalAuthenticationError):
                journal.get("one")
            with self.assertRaises(JournalAuthenticationError):
                journal.append({"recordId": "two"})

    def test_legacy_file_swapped_under_a_committed_head_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            journal, path, _headPath = self._journal(Path(directory))
            journal.append({"recordId": "one"})

            path.write_bytes(
                _forgeLegacyLine({"recordId": "one", "text": "old"}, b"k" * 32)
            )

            with self.assertRaises(JournalAuthenticationError):
                journal.get("one")


class _PoisonedKeyProvider:
    def getKey(self) -> bytes:
        raise AssertionError("rawSnapshot must not fetch a key")


class RawSnapshotTests(unittest.TestCase):
    """The public locked raw-snapshot API used by the D12 backup tooling."""

    def _seededJournal(self, root: Path) -> tuple[Path, Path]:
        # The head-parent walk follows no symlinked component, so fixtures
        # use the resolved temporary root.
        root = root.resolve()
        journalPath = root / "journal" / "encryptedJournal.jsonl"
        journalPath.parent.mkdir(mode=0o700, parents=True)
        headPath = root / "state" / "encryptedJournal.head.json"
        journal = EncryptedJournal(
            path=journalPath,
            keyProvider=_StaticKeyProvider(),
            headStorePath=headPath,
        )
        journal.append({"recordId": "one", "userText": "seed"})
        return journalPath, headPath

    def _keylessJournal(
        self, journalPath: Path, headPath: Path | None
    ) -> EncryptedJournal:
        return EncryptedJournal(
            path=journalPath,
            keyProvider=_PoisonedKeyProvider(),
            headStorePath=headPath,
        )

    def test_raw_snapshot_returns_exact_pair_without_fetching_a_key(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            journalPath, headPath = self._seededJournal(root)
            journal = self._keylessJournal(journalPath, headPath)

            with mock.patch(
                "memoryOs.encryptedJournal.subprocess.run",
                side_effect=AssertionError("no Keychain command may run"),
            ):
                snapshot = journal.rawSnapshot()

            self.assertEqual(snapshot.journalBytes, journalPath.read_bytes())
            self.assertEqual(snapshot.headBytes, headPath.read_bytes())
            self.assertEqual(snapshot.envelopeVersion, 2)
            self.assertTrue(snapshot.headRequired)
            headRecord = json.loads(headPath.read_text())
            self.assertEqual(snapshot.journalId, headRecord["journalId"])

    def test_raw_snapshot_reads_the_journal_once_under_the_exclusive_lock(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            journalPath, headPath = self._seededJournal(root)
            journal = self._keylessJournal(journalPath, headPath)
            lockModes: list[bool] = []
            originalLock = journal._operationLock
            originalRead = journal._readJournalBytes
            readCalls: list[int] = []

            def recordingLock(*, exclusive: bool) -> object:
                lockModes.append(exclusive)
                return originalLock(exclusive=exclusive)

            def recordingRead(parentDescriptor: int) -> bytes:
                readCalls.append(parentDescriptor)
                return originalRead(parentDescriptor)

            with (
                mock.patch.object(journal, "_operationLock", side_effect=recordingLock),
                mock.patch.object(
                    journal, "_readJournalBytes", side_effect=recordingRead
                ),
            ):
                journal.rawSnapshot()

            self.assertEqual(lockModes, [True])
            self.assertEqual(len(readCalls), 1)

    def test_raw_snapshot_requires_the_version2_head(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            journalPath, headPath = self._seededJournal(root)
            headPath.unlink()
            journal = self._keylessJournal(journalPath, headPath)

            with self.assertRaises(JournalAuthenticationError):
                journal.rawSnapshot()

    def test_raw_snapshot_refuses_unsafe_head_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            journalPath, headPath = self._seededJournal(root)
            journal = self._keylessJournal(journalPath, headPath)

            headPath.chmod(0o644)
            with (
                self.subTest(case="group_readable_mode"),
                self.assertRaises(StorageUnavailableError),
            ):
                journal.rawSnapshot()
            headPath.chmod(0o600)

            hardLink = headPath.with_name("head.hardlink")
            os.link(headPath, hardLink)
            with (
                self.subTest(case="hard_linked_head"),
                self.assertRaises(StorageUnavailableError),
            ):
                journal.rawSnapshot()
            hardLink.unlink()

            headBytes = headPath.read_bytes()
            aside = headPath.with_name("head.aside")
            aside.write_bytes(headBytes)
            aside.chmod(0o600)
            headPath.unlink()
            headPath.symlink_to(aside)
            with (
                self.subTest(case="symlinked_head"),
                self.assertRaises(StorageUnavailableError),
            ):
                journal.rawSnapshot()

    def test_raw_snapshot_keeps_legacy_headless_and_refuses_headless_v2(
        self,
    ) -> None:
        # Headless support exists only for legacy envelopes; a version-2
        # journal without a configured head store would produce a snapshot
        # that cannot be read back after a restore.
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            legacyPath = root / "legacy" / "journal.jsonl"
            legacyPath.parent.mkdir(mode=0o700, parents=True)
            legacyPath.write_bytes(_forgeLegacyLine({"recordId": "old-1"}, b"k" * 32))
            legacyJournal = self._keylessJournal(legacyPath, None)
            legacySnapshot = legacyJournal.rawSnapshot()
            self.assertEqual(legacySnapshot.envelopeVersion, 1)
            self.assertIsNone(legacySnapshot.journalId)
            self.assertIsNone(legacySnapshot.headBytes)
            self.assertFalse(legacySnapshot.headRequired)

            headlessPath = root / "headless" / "journal.jsonl"
            headlessPath.parent.mkdir(mode=0o700, parents=True)
            seeded = EncryptedJournal(
                path=headlessPath, keyProvider=_StaticKeyProvider()
            )
            seeded.append({"recordId": "one"})
            headless = self._keylessJournal(headlessPath, None)
            with self.assertRaises(JournalAuthenticationError):
                headless.rawSnapshot()

    def test_raw_snapshot_refuses_unsafe_head_parents(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            journalPath, headPath = self._seededJournal(root)
            journal = self._keylessJournal(journalPath, headPath)
            stateDir = headPath.parent

            # The symlink sits in an ancestor ABOVE the head parent: the
            # parent itself is a real directory reached through the link.
            indirect = root / "indirect"
            indirect.symlink_to(root)
            redirected = EncryptedJournal(
                path=journalPath,
                keyProvider=_PoisonedKeyProvider(),
                headStorePath=indirect / "state" / headPath.name,
            )
            with (
                self.subTest(case="symlinked_ancestor"),
                self.assertRaises(StorageUnavailableError),
            ):
                redirected.rawSnapshot()
            indirect.unlink()

            stateDir.chmod(0o777)
            with (
                self.subTest(case="broad_parent"),
                self.assertRaises(StorageUnavailableError),
            ):
                journal.rawSnapshot()
            stateDir.chmod(0o700)

            with (
                self.subTest(case="wrong_uid_parent"),
                mock.patch(
                    "memoryOs.encryptedJournal.os.getuid",
                    return_value=os.getuid() + 1,
                ),
                self.assertRaises(StorageUnavailableError),
            ):
                journal.rawSnapshot()

            realRead = os.read
            swapped = False

            def swappingRead(descriptor: int, size: int) -> bytes:
                nonlocal swapped
                payload = realRead(descriptor, size)
                if size == 64 * 1024 + 1 and not swapped:
                    swapped = True
                    os.rename(stateDir, root / "displaced")
                    stateDir.mkdir(mode=0o700)
                return payload

            with (
                self.subTest(case="parent_replacement"),
                mock.patch(
                    "memoryOs.encryptedJournal.os.read", side_effect=swappingRead
                ),
                self.assertRaises(StorageUnavailableError),
            ):
                journal.rawSnapshot()

    def test_raw_snapshot_missing_journal_raises_the_missing_error(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            journalPath = root / "journal" / "encryptedJournal.jsonl"
            journalPath.parent.mkdir(mode=0o700, parents=True)
            journal = self._keylessJournal(journalPath, None)

            with self.assertRaises(JournalMissingError):
                journal.rawSnapshot()


class ReadAllSequencedTests(unittest.TestCase):
    """The replay read: version 2 plus the authenticated head, or nothing."""

    def _seededJournal(self, root: Path) -> tuple[EncryptedJournal, Path]:
        journalPath = root / "journal" / "encryptedJournal.jsonl"
        journalPath.parent.mkdir(mode=0o700, parents=True)
        journal = EncryptedJournal(
            path=journalPath,
            keyProvider=_StaticKeyProvider(),
            headStorePath=root / "state" / "encryptedJournal.head.json",
        )
        journal.append({"recordId": "one", "userText": "seed"})
        return journal, journalPath

    def test_sequenced_read_returns_head_verified_records(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            journal, _journalPath = self._seededJournal(Path(directory))

            records = journal.readAllSequenced()

            self.assertEqual([record["recordId"] for record in records], ["one"])

    def test_sequenced_read_refuses_legacy_envelopes_even_when_allowed(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "journal.jsonl"
            path.write_bytes(_forgeLegacyLine({"recordId": "old-1"}, b"k" * 32))
            journal = EncryptedJournal(
                path=path,
                keyProvider=_StaticKeyProvider(),
                headStorePath=root / "state" / "head.json",
                allowLegacyEnvelopes=True,
            )

            with self.assertRaises(JournalAuthenticationError):
                journal.readAllSequenced()

    def test_sequenced_read_requires_a_configured_head_store(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "journal" / "journal.jsonl"
            path.parent.mkdir(mode=0o700, parents=True)
            journal = EncryptedJournal(path=path, keyProvider=_StaticKeyProvider())
            journal.append({"recordId": "one"})

            with self.assertRaises(JournalAuthenticationError):
                journal.readAllSequenced()

    def test_sequenced_read_refuses_rollback_and_foreign_heads(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            journal, journalPath = self._seededJournal(root)
            staleBytes = journalPath.read_bytes()
            journal.append({"recordId": "two"})

            journalPath.write_bytes(staleBytes)
            with (
                self.subTest(case="rolled_back_snapshot"),
                self.assertRaises(JournalAuthenticationError),
            ):
                journal.readAllSequenced()

            foreignRoot = root / "foreign"
            (foreignRoot / "journal").mkdir(mode=0o700, parents=True)
            foreignHeadPath = foreignRoot / "state" / "head.json"
            foreign = EncryptedJournal(
                path=foreignRoot / "journal" / "journal.jsonl",
                keyProvider=_StaticKeyProvider(),
                headStorePath=foreignHeadPath,
            )
            foreign.append({"recordId": "foreign-one"})
            headPath = root / "state" / "encryptedJournal.head.json"
            headPath.write_bytes(foreignHeadPath.read_bytes())
            with (
                self.subTest(case="foreign_head"),
                self.assertRaises(JournalAuthenticationError),
            ):
                journal.readAllSequenced()


class JournalLocationTests(unittest.TestCase):
    """The journal location selector (owner decision 2026-09-02: the Mac
    journal moves off the external volume to an owner-only local directory until the
    always-on host serves; the external volume location stays selectable)."""

    def test_default_location_is_local_with_owner_only_paths(self) -> None:
        from memoryOs.encryptedJournal import (
            applicationSupportDirectory,
            resolveJournalLocation,
        )

        home = Path("/private/tmp/[TEST_HOME]")
        location = resolveJournalLocation(environment={}, home=home)

        self.assertEqual(location.name, "local")
        self.assertEqual(
            location.path,
            applicationSupportDirectory(home) / "journal/encryptedJournal.jsonl",
        )
        self.assertEqual(
            location.headStorePath,
            home / ".local/state/memoryOs/encryptedJournal.local.head.json",
        )
        self.assertIsNone(location.storageMountPath)

    def test_external_location_keeps_the_reviewed_paths(self) -> None:
        from memoryOs.encryptedJournal import (
            DEFAULT_JOURNAL_PATH,
            DEFAULT_STORAGE_MOUNT,
            resolveJournalLocation,
        )

        home = Path("/private/tmp/[TEST_HOME]")
        location = resolveJournalLocation("external", home=home)

        self.assertEqual(location.name, "external")
        self.assertEqual(location.path, DEFAULT_JOURNAL_PATH)
        self.assertEqual(
            location.headStorePath,
            home / ".local/state/memoryOs/encryptedJournal.head.json",
        )
        self.assertEqual(location.storageMountPath, DEFAULT_STORAGE_MOUNT)

    def test_environment_variable_selects_the_location(self) -> None:
        from memoryOs.encryptedJournal import (
            JOURNAL_LOCATION_VARIABLE,
            resolveJournalLocation,
        )

        self.assertEqual(JOURNAL_LOCATION_VARIABLE, "MEMORY_OS_JOURNAL_LOCATION")
        location = resolveJournalLocation(
            environment={JOURNAL_LOCATION_VARIABLE: "external"},
            home=Path("/private/tmp/[TEST_HOME]"),
        )
        self.assertEqual(location.name, "external")

    def test_explicit_name_outranks_the_environment(self) -> None:
        from memoryOs.encryptedJournal import (
            JOURNAL_LOCATION_VARIABLE,
            resolveJournalLocation,
        )

        location = resolveJournalLocation(
            "local",
            environment={JOURNAL_LOCATION_VARIABLE: "external"},
            home=Path("/private/tmp/[TEST_HOME]"),
        )
        self.assertEqual(location.name, "local")

    def test_unknown_location_fails_closed(self) -> None:
        from memoryOs.encryptedJournal import (
            JOURNAL_LOCATION_VARIABLE,
            resolveJournalLocation,
        )

        home = Path("/private/tmp/[TEST_HOME]")
        for invalid in ("", "LOCAL", "EXTERNAL", "elsewhere", "/tmp/journal.jsonl"):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                resolveJournalLocation(invalid, home=home)
            with self.subTest(environment=invalid), self.assertRaises(ValueError):
                resolveJournalLocation(
                    environment={JOURNAL_LOCATION_VARIABLE: invalid}, home=home
                )

    def test_module_constants_match_the_local_location(self) -> None:
        from memoryOs.encryptedJournal import (
            DEFAULT_JOURNAL_HEAD_PATH,
            DEFAULT_JOURNAL_LOCATION,
            LOCAL_JOURNAL_HEAD_PATH,
            LOCAL_JOURNAL_PATH,
            resolveJournalLocation,
        )

        self.assertEqual(DEFAULT_JOURNAL_LOCATION, "local")
        location = resolveJournalLocation("local")
        self.assertEqual(location.path, LOCAL_JOURNAL_PATH)
        self.assertEqual(location.headStorePath, LOCAL_JOURNAL_HEAD_PATH)
        self.assertNotEqual(LOCAL_JOURNAL_HEAD_PATH, DEFAULT_JOURNAL_HEAD_PATH)
        self.assertEqual(
            LOCAL_JOURNAL_HEAD_PATH.parent, DEFAULT_JOURNAL_HEAD_PATH.parent
        )

    def test_external_copy_location_shares_the_external_head_from_a_local_copy(self) -> None:
        """A byte-identical copy of the external volume journal on the Mac validates against
        the external volume head, so owner tools can read external-era records (the 15 doctrine
        candidates of 2026-09-01) without the drive. Capture never selects it."""
        from memoryOs.encryptedJournal import (
            JOURNAL_LOCATION_VARIABLE,
            applicationSupportDirectory,
            resolveJournalLocation,
        )

        home = Path("/private/tmp/[TEST_HOME]")
        location = resolveJournalLocation("externalCopy", home=home)

        self.assertEqual(location.name, "externalCopy")
        self.assertEqual(
            location.path,
            applicationSupportDirectory(home)
            / "journal/externalCopy/encryptedJournal.jsonl",
        )
        self.assertEqual(
            location.headStorePath,
            resolveJournalLocation("external", home=home).headStorePath,
        )
        self.assertIsNone(location.storageMountPath)
        self.assertEqual(
            resolveJournalLocation(
                environment={JOURNAL_LOCATION_VARIABLE: "externalCopy"}, home=home
            ).name,
            "externalCopy",
        )

    def test_local_journal_gets_its_own_head_store_by_default(self) -> None:
        from memoryOs.encryptedJournal import (
            LOCAL_JOURNAL_HEAD_PATH,
            LOCAL_JOURNAL_PATH,
        )

        journal = EncryptedJournal(
            path=LOCAL_JOURNAL_PATH, keyProvider=_StaticKeyProvider()
        )

        self.assertEqual(journal._headStorePath, LOCAL_JOURNAL_HEAD_PATH)
        self.assertIsNone(journal._storageMountPath)

    def test_macOS_paths_stay_under_application_support(self) -> None:
        from memoryOs.encryptedJournal import journalLocationFor

        home = Path("/private/tmp/[TEST_HOME]")
        with mock.patch.object(sys, "platform", "darwin"):
            local = journalLocationFor("local", home=home)
            copy = journalLocationFor("externalCopy", home=home)

        self.assertEqual(
            local.path,
            home
            / "Library/Application Support/memoryOs/journal/encryptedJournal.jsonl",
        )
        self.assertEqual(
            copy.path,
            home
            / "Library/Application Support/memoryOs/journal/externalCopy"
            / "encryptedJournal.jsonl",
        )

    def test_linux_paths_move_to_the_local_share_directory(self) -> None:
        """The gateway runs the same code on the Linux rig and the EC2 host.
        Only the local journal directory changes; the external volume location keeps the
        macOS volume path, and both heads stay in ~/.local/state."""
        from memoryOs.encryptedJournal import (
            DEFAULT_JOURNAL_PATH,
            DEFAULT_STORAGE_MOUNT,
            journalLocationFor,
        )

        home = Path("/private/tmp/[TEST_HOME]")
        with mock.patch.object(sys, "platform", "linux"):
            local = journalLocationFor("local", home=home)
            copy = journalLocationFor("externalCopy", home=home)
            external = journalLocationFor("external", home=home)

        self.assertEqual(
            local.path, home / ".local/share/memoryOs/journal/encryptedJournal.jsonl"
        )
        self.assertEqual(
            local.headStorePath,
            home / ".local/state/memoryOs/encryptedJournal.local.head.json",
        )
        self.assertEqual(
            copy.path,
            home / ".local/share/memoryOs/journal/externalCopy/encryptedJournal.jsonl",
        )
        self.assertEqual(external.path, DEFAULT_JOURNAL_PATH)
        self.assertEqual(external.storageMountPath, DEFAULT_STORAGE_MOUNT)


class ApplicationSupportDirectoryTests(unittest.TestCase):
    """The per-host application data directory. macOS keeps the reviewed
    Application Support path; other hosts use ~/.local/share, so the gateway
    runs unchanged on the Linux rig and the EC2 instance."""

    def test_darwin_keeps_the_application_support_path(self) -> None:
        from memoryOs.encryptedJournal import applicationSupportDirectory

        home = Path("/private/tmp/[TEST_HOME]")
        for platform in ("darwin", "darwin24"):
            with self.subTest(platform=platform):
                self.assertEqual(
                    applicationSupportDirectory(home, platform=platform),
                    home / "Library/Application Support/memoryOs",
                )

    def test_other_hosts_use_the_local_share_directory(self) -> None:
        from memoryOs.encryptedJournal import applicationSupportDirectory

        home = Path("/private/tmp/[TEST_HOME]")
        for platform in ("linux", "linux2", "freebsd14"):
            with self.subTest(platform=platform):
                self.assertEqual(
                    applicationSupportDirectory(home, platform=platform),
                    home / ".local/share/memoryOs",
                )

    def test_home_and_platform_default_to_the_running_host(self) -> None:
        from memoryOs.encryptedJournal import applicationSupportDirectory

        self.assertEqual(
            applicationSupportDirectory(),
            applicationSupportDirectory(Path.home(), platform=sys.platform),
        )

    def test_the_package_exports_the_directory_helper(self) -> None:
        import memoryOs
        from memoryOs.encryptedJournal import applicationSupportDirectory

        self.assertIs(memoryOs.applicationSupportDirectory, applicationSupportDirectory)
        self.assertIn("applicationSupportDirectory", memoryOs.__all__)


class DefaultKeyProviderTests(unittest.TestCase):
    """The key source that fits the host: the macOS Keychain on the Mac, an
    owner-only key file on a Linux host, delivered over ssh without printing."""

    def test_darwin_uses_the_per_purpose_keychain_service(self) -> None:
        from memoryOs.encryptedJournal import defaultKeyProvider

        for keyId, service in KEYCHAIN_SERVICES.items():
            with self.subTest(keyId=keyId):
                provider = defaultKeyProvider(keyId, platform="darwin")
                self.assertIsInstance(provider, KeychainKeyProvider)
                self.assertEqual(provider._service, service)

    def test_linux_uses_a_key_file_named_for_the_key_id(self) -> None:
        from memoryOs.encryptedJournal import ADAPTER_KEY_ID, defaultKeyProvider

        home = Path("/private/tmp/[TEST_HOME]")
        for keyId in (LEGACY_KEY_ID, TRAINING_DATA_KEY_ID, ADAPTER_KEY_ID):
            with self.subTest(keyId=keyId):
                provider = defaultKeyProvider(keyId, platform="linux", home=home)
                self.assertIsInstance(provider, FileKeyProvider)
                self.assertEqual(provider._path, home / ".config/memoryOs/keys" / keyId)

    def test_the_journal_key_id_is_the_default(self) -> None:
        from memoryOs.encryptedJournal import defaultKeyProvider

        home = Path("/private/tmp/[TEST_HOME]")
        self.assertEqual(
            defaultKeyProvider(platform="linux", home=home)._path,
            home / ".config/memoryOs/keys" / LEGACY_KEY_ID,
        )

    def test_a_malformed_key_id_fails_closed_on_every_host(self) -> None:
        from memoryOs.encryptedJournal import defaultKeyProvider

        home = Path("/private/tmp/[TEST_HOME]")
        for keyId in ("", ".", "../../etc/passwd", "keys/journal.v1", "a key"):
            for platform in ("darwin", "linux"):
                with (
                    self.subTest(keyId=keyId, platform=platform),
                    self.assertRaises(ValueError),
                ):
                    defaultKeyProvider(keyId, platform=platform, home=home)

    def test_darwin_refuses_a_key_id_with_no_registered_service(self) -> None:
        from memoryOs.encryptedJournal import defaultKeyProvider

        with self.assertRaises(ValueError):
            defaultKeyProvider("unregistered.v1", platform="darwin")

    def test_the_journal_builds_the_host_provider_by_default(self) -> None:
        path = Path("/private/tmp/[TEST_HOME]/journal/encryptedJournal.jsonl")

        with mock.patch.object(sys, "platform", "darwin"):
            macJournal = EncryptedJournal(path=path, primaryKeyId=TRAINING_DATA_KEY_ID)
        with mock.patch.object(sys, "platform", "linux"):
            linuxJournal = EncryptedJournal(
                path=path, primaryKeyId=TRAINING_DATA_KEY_ID
            )

        self.assertIsInstance(macJournal._keyProvider, KeychainKeyProvider)
        self.assertEqual(
            macJournal._keyProvider._service, KEYCHAIN_SERVICES[TRAINING_DATA_KEY_ID]
        )
        self.assertIsInstance(linuxJournal._keyProvider, FileKeyProvider)
        self.assertEqual(
            linuxJournal._keyProvider._path,
            Path.home() / ".config/memoryOs/keys" / TRAINING_DATA_KEY_ID,
        )


class FileKeyProviderTests(unittest.TestCase):
    """A key file for hosts without a macOS Keychain (the Linux rig): the
    same base64 value the Keychain item holds, in an owner-only regular file."""

    def _write(
        self, directory: Path, name: str, content: bytes, mode: int = 0o600
    ) -> Path:
        path = directory / name
        path.write_bytes(content)
        path.chmod(mode)
        return path

    def test_reads_a_base64_key_from_an_owner_only_file(self) -> None:
        from memoryOs.encryptedJournal import FileKeyProvider

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            key = os.urandom(32)
            path = self._write(root, "trainingData.v1", base64.b64encode(key) + b"\n")

            self.assertEqual(FileKeyProvider(path).getKey(), key)

    def test_refuses_group_or_world_readable_files(self) -> None:
        from memoryOs.encryptedJournal import FileKeyProvider

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for mode in (0o640, 0o604, 0o644, 0o660):
                path = self._write(
                    root, f"key-{mode:o}", base64.b64encode(os.urandom(32)), mode
                )
                with (
                    self.subTest(mode=oct(mode)),
                    self.assertRaises(KeyUnavailableError),
                ):
                    FileKeyProvider(path).getKey()

    def test_refuses_symlinks_missing_files_and_bad_content(self) -> None:
        from memoryOs.encryptedJournal import FileKeyProvider

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            real = self._write(root, "real", base64.b64encode(os.urandom(32)))
            link = root / "link"
            link.symlink_to(real)
            cases = {
                "symlink": link,
                "missing": root / "absent",
                "short": self._write(root, "short", base64.b64encode(os.urandom(16))),
                "not_base64": self._write(root, "raw", b"not base64 at all!!"),
                "empty": self._write(root, "empty", b""),
                "directory": root,
            }
            for name, path in cases.items():
                with self.subTest(case=name), self.assertRaises(KeyUnavailableError):
                    FileKeyProvider(path).getKey()

    def test_error_messages_never_carry_the_value(self) -> None:
        from memoryOs.encryptedJournal import FileKeyProvider

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            secretLooking = b"SECRETVALUE0123456789abcdef"
            path = self._write(root, "bad", secretLooking)
            with self.assertRaises(KeyUnavailableError) as raised:
                FileKeyProvider(path).getKey()
            self.assertNotIn("SECRETVALUE", str(raised.exception))


if __name__ == "__main__":
    unittest.main()
