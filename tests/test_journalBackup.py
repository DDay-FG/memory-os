from __future__ import annotations

import errno
import hashlib
import io
import json
import os
import stat
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from memoryOs.encryptedJournal import EncryptedJournal, JournalAuthenticationError
from scripts import journalBackup
from scripts.journalBackup import JournalBackupError, backupJournal

_MARKER = "PRIVATE-BACKUP-MARKER"


class _StaticKeyProvider:
    def getKey(self) -> bytes:
        return b"k" * 32


class _PoisonedKeyProvider:
    def getKey(self) -> bytes:
        raise AssertionError("the backup must not fetch a key")


def _makeJournal(
    root: Path, *, journalName: str = "encryptedJournal.jsonl"
) -> tuple[EncryptedJournal, Path, Path]:
    # The snapshot's head-parent walk follows no symlinked component, so
    # fixtures use the resolved temporary root.
    root = root.resolve()
    journalPath = root / "journal" / journalName
    journalPath.parent.mkdir(mode=0o700, parents=True)
    headPath = root / "state" / "encryptedJournal.head.json"
    journal = EncryptedJournal(
        path=journalPath,
        keyProvider=_StaticKeyProvider(),
        headStorePath=headPath,
    )
    journal.append({"userText": _MARKER, "assistantText": "reply"})
    return journal, journalPath, headPath


class JournalBackupTests(unittest.TestCase):
    def test_backup_copies_journal_and_head_with_content_free_manifest(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            journal, journalPath, headPath = _makeJournal(root)
            target = root / "backups"

            result = backupJournal(
                journal=journal,
                targetDirectory=target,
                maxBackups=3,
                now=lambda: 1_775_000_000.0,
            )

            self.assertEqual(result["status"], "ok")
            self.assertTrue(result["headPresent"])
            backupDirectory = Path(str(result["backupDirectory"]))
            self.assertEqual(backupDirectory.parent, target)
            journalCopy = backupDirectory / journalPath.name
            headCopy = backupDirectory / headPath.name
            self.assertEqual(journalCopy.read_bytes(), journalPath.read_bytes())
            self.assertEqual(headCopy.read_bytes(), headPath.read_bytes())
            self.assertEqual(journalCopy.stat().st_mode & 0o777, 0o600)
            self.assertEqual(backupDirectory.stat().st_mode & 0o777, 0o700)
            manifest = json.loads(
                (backupDirectory / journalBackup.MANIFEST_NAME).read_text()
            )
            self.assertEqual(
                manifest["journalSha256"],
                hashlib.sha256(journalPath.read_bytes()).hexdigest(),
            )
            self.assertEqual(
                manifest["headSha256"],
                hashlib.sha256(headPath.read_bytes()).hexdigest(),
            )
            self.assertEqual(manifest["journalBytes"], len(journalPath.read_bytes()))
            serialized = json.dumps(manifest) + json.dumps(result)
            self.assertNotIn(_MARKER, serialized)
            self.assertNotIn(_MARKER, journalCopy.read_bytes().decode("utf-8"))

    def test_backup_runs_under_the_journals_exclusive_lock(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            journal, _journalPath, _headPath = _makeJournal(root)
            recorded: list[bool] = []
            original = journal._operationLock

            def recordingLock(*, exclusive: bool) -> object:
                recorded.append(exclusive)
                return original(exclusive=exclusive)

            with mock.patch.object(
                journal, "_operationLock", side_effect=recordingLock
            ):
                backupJournal(
                    journal=journal,
                    targetDirectory=root / "backups",
                    now=lambda: 1_775_000_000.0,
                )

            self.assertEqual(recorded, [True])

    def test_backup_refuses_a_version2_journal_without_a_head_store(self) -> None:
        # A version-2 copy without its head cannot be read back after a
        # restore, so a custom journal with no configured head store must
        # create no target backup at all.
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            journalPath = root / "journal" / "encryptedJournal.jsonl"
            journalPath.parent.mkdir(mode=0o700, parents=True)
            journal = EncryptedJournal(
                path=journalPath, keyProvider=_StaticKeyProvider()
            )
            journal.append({"userText": _MARKER})
            target = root / "backups"

            with self.assertRaises(JournalAuthenticationError):
                backupJournal(
                    journal=journal,
                    targetDirectory=target,
                    now=lambda: 1_775_000_000.0,
                )

            self.assertFalse(target.exists())

    def test_backup_fails_closed_when_copy_verification_mismatches(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            journal, _journalPath, _headPath = _makeJournal(root)
            target = root / "backups"

            with (
                mock.patch.object(
                    journalBackup,
                    "_readBackBytes",
                    return_value=b"[CORRUPTED COPY PLACEHOLDER]",
                ),
                self.assertRaises(JournalBackupError) as caught,
            ):
                backupJournal(
                    journal=journal,
                    targetDirectory=target,
                    now=lambda: 1_775_000_000.0,
                )

            self.assertEqual(caught.exception.reason, "copy_mismatch")
            self.assertEqual(list(target.iterdir()), [])

    def test_missing_journal_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            journalPath = root / "journal" / "encryptedJournal.jsonl"
            journalPath.parent.mkdir(mode=0o700, parents=True)
            journal = EncryptedJournal(
                path=journalPath, keyProvider=_StaticKeyProvider()
            )

            with self.assertRaises(JournalBackupError) as caught:
                backupJournal(journal=journal, targetDirectory=root / "backups")

            self.assertEqual(caught.exception.reason, "journal_missing")

    def test_rotation_keeps_newest_bounded_copies(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            journal, _journalPath, _headPath = _makeJournal(root)
            target = root / "backups"

            first = backupJournal(
                journal=journal,
                targetDirectory=target,
                maxBackups=2,
                now=lambda: 1_775_000_000.0,
            )
            second = backupJournal(
                journal=journal,
                targetDirectory=target,
                maxBackups=2,
                now=lambda: 1_775_000_060.0,
            )
            third = backupJournal(
                journal=journal,
                targetDirectory=target,
                maxBackups=2,
                now=lambda: 1_775_000_120.0,
            )

            self.assertEqual(first["rotatedOut"], [])
            self.assertEqual(second["rotatedOut"], [])
            firstName = Path(str(first["backupDirectory"])).name
            self.assertEqual(third["rotatedOut"], [firstName])
            remaining = sorted(entry.name for entry in target.iterdir())
            self.assertEqual(
                remaining,
                sorted(
                    Path(str(result["backupDirectory"])).name
                    for result in (second, third)
                ),
            )

    def test_unsafe_targets_are_refused_before_any_copy(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            journal, journalPath, _headPath = _makeJournal(root)

            for label, target in (
                ("inside_journal_directory", journalPath.parent / "backups"),
                ("on_the_storage_mount", Path("/Volumes/MEMORY_OS_DATA/backups")),
                ("relative", Path("relative/backups")),
            ):
                with self.subTest(case=label):
                    with self.assertRaises(JournalBackupError) as caught:
                        backupJournal(journal=journal, targetDirectory=target)
                    self.assertEqual(caught.exception.reason, "unsafe_target")

    def test_cli_backs_up_hermetic_paths_and_reports_content_free_errors(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _journal, journalPath, headPath = _makeJournal(root)
            target = root / "backups"
            stdout = io.StringIO()
            stderr = io.StringIO()

            exitCode = journalBackup.main(
                [
                    "--journal",
                    str(journalPath),
                    "--head",
                    str(headPath),
                    "--target",
                    str(target),
                ],
                stdout=stdout,
                stderr=stderr,
            )

            self.assertEqual(exitCode, 0)
            payload = json.loads(stdout.getvalue())
            self.assertEqual(payload["status"], "ok")
            self.assertNotIn(_MARKER, stdout.getvalue())

            missing = io.StringIO()
            exitCode = journalBackup.main(
                [
                    "--journal",
                    str(root / "absent" / "journal.jsonl"),
                    "--target",
                    str(target),
                ],
                stdout=io.StringIO(),
                stderr=missing,
            )
            self.assertEqual(exitCode, 1)
            self.assertEqual(
                json.loads(missing.getvalue()),
                {"status": "error", "error": "journal_unavailable"},
            )

    def test_backup_uses_the_public_snapshot_and_fetches_no_key(self) -> None:
        # One source acquisition through EncryptedJournal.rawSnapshot under
        # its exclusive lock, with zero key-provider and Keychain use.
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _seed, journalPath, headPath = _makeJournal(root)
            journal = EncryptedJournal(
                path=journalPath,
                keyProvider=_PoisonedKeyProvider(),
                headStorePath=headPath,
            )
            snapshotCalls: list[object] = []
            originalSnapshot = journal.rawSnapshot

            def recordingSnapshot() -> object:
                snapshot = originalSnapshot()
                snapshotCalls.append(snapshot)
                return snapshot

            with (
                mock.patch(
                    "memoryOs.encryptedJournal.subprocess.run",
                    side_effect=AssertionError("no Keychain command may run"),
                ),
                mock.patch.object(
                    journal, "rawSnapshot", side_effect=recordingSnapshot
                ),
            ):
                result = backupJournal(
                    journal=journal,
                    targetDirectory=root / "backups",
                    now=lambda: 1_775_000_000.0,
                )

            self.assertEqual(result["status"], "ok")
            self.assertEqual(len(snapshotCalls), 1)

    def test_backup_fails_when_the_required_head_is_missing(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            journal, _journalPath, headPath = _makeJournal(root)
            headPath.unlink()
            target = root / "backups"

            with self.assertRaises(JournalAuthenticationError):
                backupJournal(
                    journal=journal,
                    targetDirectory=target,
                    now=lambda: 1_775_000_000.0,
                )
            self.assertFalse(target.exists())

    def test_backup_refuses_a_symlinked_ancestor_into_the_journal_directory(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            journal, journalPath, _headPath = _makeJournal(root)
            indirect = root / "indirect"
            indirect.symlink_to(journalPath.parent)

            with self.assertRaises(JournalBackupError) as caught:
                backupJournal(
                    journal=journal,
                    targetDirectory=indirect / "backups",
                    now=lambda: 1_775_000_000.0,
                )

            self.assertEqual(caught.exception.reason, "unsafe_target")
            self.assertEqual(
                sorted(entry.name for entry in journalPath.parent.iterdir()),
                sorted(
                    name
                    for name in os.listdir(journalPath.parent)
                    if name == journalPath.name or name.startswith(".")
                ),
            )

    def test_backup_refuses_group_accessible_target_directories(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            journal, _journalPath, _headPath = _makeJournal(root)
            target = root / "backups"
            target.mkdir(mode=0o750)

            with self.assertRaises(JournalBackupError) as caught:
                backupJournal(
                    journal=journal,
                    targetDirectory=target,
                    now=lambda: 1_775_000_000.0,
                )

            self.assertEqual(caught.exception.reason, "unsafe_target")

    def test_cleanup_after_a_directory_swap_touches_only_run_created_files(
        self,
    ) -> None:
        # A hostile rename during the run must not let cleanup delete
        # unrelated files at the original pathname; only the files this run
        # created, reached through the held descriptor, may be removed.
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            journal, _journalPath, _headPath = _makeJournal(root)
            target = root / "backups"
            stolen = root / "stolen"
            unrelated = root / "unrelated-keep.txt"
            realWrite = journalBackup._writeVerified

            def swappingWrite(
                directoryDescriptor: int, name: str, payload: bytes
            ) -> str:
                if name == journalBackup.MANIFEST_NAME:
                    backupDirectory = next(target.iterdir())
                    os.rename(backupDirectory, stolen)
                    substitute = target / backupDirectory.name
                    substitute.mkdir(mode=0o700)
                    unrelated.write_text("unrelated evidence\n")
                    os.rename(unrelated, substitute / "unrelated-keep.txt")
                    raise JournalBackupError("copy_failed")
                return realWrite(directoryDescriptor, name, payload)

            with (
                mock.patch.object(
                    journalBackup, "_writeVerified", side_effect=swappingWrite
                ),
                self.assertRaises(JournalBackupError),
            ):
                backupJournal(
                    journal=journal,
                    targetDirectory=target,
                    now=lambda: 1_775_000_000.0,
                )

            substitutes = list(target.iterdir())
            self.assertEqual(len(substitutes), 1)
            self.assertEqual(
                [entry.name for entry in substitutes[0].iterdir()],
                ["unrelated-keep.txt"],
            )
            self.assertTrue(stolen.exists())
            self.assertEqual(list(stolen.iterdir()), [])

    def test_backup_fails_on_destination_directory_sync_errors(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            journal, _journalPath, _headPath = _makeJournal(root)
            target = root / "backups"
            realFsync = os.fsync

            def failingDirectoryFsync(descriptor: int) -> None:
                if stat.S_ISDIR(os.fstat(descriptor).st_mode):
                    raise OSError(errno.EIO, "injected directory sync failure")
                realFsync(descriptor)

            with (
                mock.patch.object(
                    journalBackup.os, "fsync", side_effect=failingDirectoryFsync
                ),
                self.assertRaises(JournalBackupError) as caught,
            ):
                backupJournal(
                    journal=journal,
                    targetDirectory=target,
                    now=lambda: 1_775_000_000.0,
                )

            self.assertEqual(caught.exception.reason, "sync_failed")
            self.assertEqual(list(target.iterdir()), [])

    def test_unsupported_directory_sync_reports_a_non_durable_backup(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            journal, _journalPath, _headPath = _makeJournal(root)
            realFsync = os.fsync

            def unsupportedDirectoryFsync(descriptor: int) -> None:
                if stat.S_ISDIR(os.fstat(descriptor).st_mode):
                    raise OSError(errno.EINVAL, "directory sync unsupported")
                realFsync(descriptor)

            with mock.patch.object(
                journalBackup.os, "fsync", side_effect=unsupportedDirectoryFsync
            ):
                result = backupJournal(
                    journal=journal,
                    targetDirectory=root / "backups",
                    now=lambda: 1_775_000_000.0,
                )

            self.assertEqual(result["status"], "ok")
            self.assertFalse(result["durable"])

    def test_directory_syncs_cover_backup_target_and_post_rotation(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            journal, _journalPath, _headPath = _makeJournal(root)
            target = root / "backups"
            backupJournal(
                journal=journal,
                targetDirectory=target,
                maxBackups=1,
                now=lambda: 1_775_000_000.0,
            )
            events: list[str] = []
            realFsync = os.fsync
            realRmdir = os.rmdir

            def recordingFsync(descriptor: int) -> None:
                details = os.fstat(descriptor)
                if stat.S_ISDIR(details.st_mode):
                    targetDetails = os.stat(target)
                    if (details.st_dev, details.st_ino) == (
                        targetDetails.st_dev,
                        targetDetails.st_ino,
                    ):
                        events.append("fsync:target")
                    else:
                        events.append("fsync:directory")
                realFsync(descriptor)

            def recordingRmdir(name: object, *, dir_fd: int | None = None) -> None:
                events.append("rmdir")
                realRmdir(name, dir_fd=dir_fd)

            with (
                mock.patch.object(
                    journalBackup.os, "fsync", side_effect=recordingFsync
                ),
                mock.patch.object(
                    journalBackup.os, "rmdir", side_effect=recordingRmdir
                ),
            ):
                result = backupJournal(
                    journal=journal,
                    targetDirectory=target,
                    maxBackups=1,
                    now=lambda: 1_775_000_060.0,
                )

            self.assertTrue(result["durable"])
            self.assertEqual(len(result["rotatedOut"]), 1)
            self.assertIn("rmdir", events)
            self.assertIn("fsync:directory", events)
            lastRmdir = len(events) - 1 - events[::-1].index("rmdir")
            self.assertIn("fsync:target", events[lastRmdir + 1 :])

    def test_backup_refuses_colliding_artifact_names(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            sameNameJournal, _journalPath, _headPath = _makeJournal(
                root / "same", journalName="encryptedJournal.head.json"
            )
            with self.subTest(case="journal_matches_head_name"):
                with self.assertRaises(JournalBackupError) as caught:
                    backupJournal(
                        journal=sameNameJournal,
                        targetDirectory=root / "backupsA",
                        now=lambda: 1_775_000_000.0,
                    )
                self.assertEqual(caught.exception.reason, "name_collision")

            manifestJournal, _journalPath, _headPath = _makeJournal(
                root / "manifest", journalName=journalBackup.MANIFEST_NAME
            )
            with self.subTest(case="journal_matches_manifest_name"):
                with self.assertRaises(JournalBackupError) as caught:
                    backupJournal(
                        journal=manifestJournal,
                        targetDirectory=root / "backupsB",
                        now=lambda: 1_775_000_000.0,
                    )
                self.assertEqual(caught.exception.reason, "name_collision")

    def test_manifest_records_the_journal_identity(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            journal, _journalPath, headPath = _makeJournal(root)

            result = backupJournal(
                journal=journal,
                targetDirectory=root / "backups",
                now=lambda: 1_775_000_000.0,
            )

            manifest = json.loads(
                (
                    Path(str(result["backupDirectory"])) / journalBackup.MANIFEST_NAME
                ).read_text()
            )
            headRecord = json.loads(headPath.read_text())
            self.assertEqual(manifest["journalId"], headRecord["journalId"])
            self.assertEqual(manifest["envelopeVersion"], 2)

    def test_rotation_refuses_hostile_entries_and_caps_scanning(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            journal, _journalPath, _headPath = _makeJournal(root)
            target = root / "backups"
            first = backupJournal(
                journal=journal,
                targetDirectory=target,
                maxBackups=1,
                now=lambda: 1_775_000_000.0,
            )
            oldBackup = Path(str(first["backupDirectory"]))

            hostile = target / "19990101T000000Z"
            hostile.symlink_to(oldBackup)
            with self.subTest(case="symlinked_backup_entry"):
                with self.assertRaises(JournalBackupError) as caught:
                    backupJournal(
                        journal=journal,
                        targetDirectory=target,
                        maxBackups=1,
                        now=lambda: 1_775_000_060.0,
                    )
                self.assertEqual(caught.exception.reason, "rotation_failed")
                self.assertTrue(oldBackup.exists())
            hostile.unlink()

            nested = target / "19990101T000001Z"
            nested.mkdir(mode=0o700)
            (nested / "inner").mkdir(mode=0o700)
            with self.subTest(case="nested_directory_inside_backup"):
                with self.assertRaises(JournalBackupError) as caught:
                    backupJournal(
                        journal=journal,
                        targetDirectory=target,
                        maxBackups=1,
                        now=lambda: 1_775_000_120.0,
                    )
                self.assertEqual(caught.exception.reason, "rotation_failed")
            (nested / "inner").rmdir()
            nested.rmdir()

            for index in range(journalBackup._MAX_BACKUP_ENTRIES + 1):
                (target / f"2000010{index % 10}T{index:06d}Z").mkdir(mode=0o700)
            with self.subTest(case="scan_cap"):
                with self.assertRaises(JournalBackupError) as caught:
                    backupJournal(
                        journal=journal,
                        targetDirectory=target,
                        maxBackups=1,
                        now=lambda: 1_775_000_180.0,
                    )
                self.assertEqual(caught.exception.reason, "rotation_failed")


if __name__ == "__main__":
    unittest.main()
