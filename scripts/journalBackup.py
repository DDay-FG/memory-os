#!/usr/bin/env python3
"""Consistent encrypted-journal backups for D12; owner-run on the live paths.

One run captures the journal file's exact encrypted bytes together with its
paired head file through the journal's public locked raw-snapshot API
(`EncryptedJournal.rawSnapshot`), writes both into a fresh timestamped
directory under an owner-only target, verifies each copy byte for byte,
records both hashes and the content-free journal identity in a manifest,
syncs the destination directories, and rotates old copies down to a bounded
count. Every destination operation runs against held directory descriptors,
so a renamed or symlinked path cannot redirect writes, verification, or
cleanup; a failed run removes only the files it created. Nothing is
decrypted and no key is read.
"""

from __future__ import annotations

import argparse
import errno
import hashlib
import json
import os
import re
import stat
import sys
import time
import uuid
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Final, TextIO

from memoryOs.encryptedJournal import (
    DEFAULT_STORAGE_MOUNT,
    EncryptedJournal,
    JournalError,
    JournalMissingError,
    resolveJournalLocation,
)

DEFAULT_BACKUP_DIRECTORY: Final = Path.home() / ".local/state/memoryOs/journalBackups"
DEFAULT_MAX_BACKUPS: Final = 7
MANIFEST_NAME: Final = "manifest.json"
_MANIFEST_FORMAT: Final = "memoryOs.journalBackup"
_MANIFEST_VERSION: Final = 2
_BACKUP_DIRECTORY_PATTERN: Final = re.compile(r"\d{8}T\d{6}Z(?:-\d{1,2})?\Z")
_MAX_BACKUP_ENTRIES: Final = 512
_MAX_KEPT_BACKUPS: Final = 365
_DIRECTORY_OPEN_FLAGS: Final = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
# The target is a local FileVault-backed directory where directory fsync
# works; only a filesystem that reports the operation itself as unsupported
# may skip it, and such a run is reported as not crash-durable.
_SYNC_UNSUPPORTED_ERRNOS: Final = frozenset(
    {
        errno.EINVAL,
        getattr(errno, "ENOTSUP", errno.EINVAL),
        getattr(errno, "EOPNOTSUPP", errno.EINVAL),
    }
)


class JournalBackupError(RuntimeError):
    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


def backupJournal(
    *,
    journal: EncryptedJournal | None = None,
    journalPath: Path | str | None = None,
    headStorePath: Path | str | None = None,
    targetDirectory: Path | str = DEFAULT_BACKUP_DIRECTORY,
    maxBackups: int = DEFAULT_MAX_BACKUPS,
    now: Callable[[], float] = time.time,
) -> dict[str, object]:
    if (
        not isinstance(maxBackups, int)
        or isinstance(maxBackups, bool)
        or not 1 <= maxBackups <= _MAX_KEPT_BACKUPS
    ):
        raise ValueError("maxBackups must be a bounded positive integer")
    if journalPath is None:
        # The live journal: follow the selected location and its paired head.
        location = resolveJournalLocation()
        journalPath = location.path
        if headStorePath is None:
            headStorePath = location.headStorePath
    if journal is None:
        journal = EncryptedJournal(path=journalPath, headStorePath=headStorePath)
    sourcePath = journal.journalFilePath
    headPath = journal.headStoreFilePath
    target = Path(targetDirectory)
    realTarget = _resolvedSafeTarget(target, sourcePath, headPath)
    headName = headPath.name if headPath is not None else None
    reserved = {sourcePath.name, MANIFEST_NAME}
    if len(reserved) != 2 or headName in reserved:
        raise JournalBackupError("name_collision")

    try:
        snapshot = journal.rawSnapshot()
    except JournalMissingError as error:
        raise JournalBackupError("journal_missing") from error
    headBytes = snapshot.headBytes
    createdAt = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime(now()))
    with _openValidatedTarget(realTarget) as targetDescriptor:
        backupName, backupDescriptor = _createBackupDirectory(
            targetDescriptor, createdAt
        )
        createdNames: list[str] = []
        try:
            try:
                createdNames.append(sourcePath.name)
                journalSha256 = _writeVerified(
                    backupDescriptor, sourcePath.name, snapshot.journalBytes
                )
                headSha256 = None
                if headBytes is not None:
                    assert headName is not None
                    createdNames.append(headName)
                    headSha256 = _writeVerified(backupDescriptor, headName, headBytes)
                manifest = {
                    "format": _MANIFEST_FORMAT,
                    "version": _MANIFEST_VERSION,
                    "createdAtUtc": createdAt,
                    "journalName": sourcePath.name,
                    "journalSha256": journalSha256,
                    "journalBytes": len(snapshot.journalBytes),
                    "journalId": snapshot.journalId,
                    "envelopeVersion": snapshot.envelopeVersion,
                    "headName": headName if headBytes is not None else None,
                    "headSha256": headSha256,
                    "headBytes": len(headBytes) if headBytes is not None else None,
                    "sourceJournalPath": str(sourcePath),
                    "sourceHeadPath": str(headPath) if headPath is not None else None,
                }
                createdNames.append(MANIFEST_NAME)
                _writeVerified(
                    backupDescriptor,
                    MANIFEST_NAME,
                    json.dumps(manifest, separators=(",", ":"), sort_keys=True).encode(
                        "utf-8"
                    )
                    + b"\n",
                )
                durable = _syncDirectory(backupDescriptor)
                durable = _syncDirectory(targetDescriptor) and durable
            except BaseException:
                _removeCreatedBackup(
                    targetDescriptor, backupDescriptor, backupName, createdNames
                )
                raise
        finally:
            os.close(backupDescriptor)
        rotatedOut = _rotate(targetDescriptor, maxBackups)
        if rotatedOut:
            durable = _syncDirectory(targetDescriptor) and durable
    return {
        "status": "ok",
        "backupDirectory": str(target / backupName),
        "journalSha256": journalSha256,
        "journalBytes": len(snapshot.journalBytes),
        "journalId": snapshot.journalId,
        "envelopeVersion": snapshot.envelopeVersion,
        "headPresent": headBytes is not None,
        "headSha256": headSha256,
        "durable": durable,
        "rotatedOut": rotatedOut,
    }


def _resolvedSafeTarget(target: Path, sourcePath: Path, headPath: Path | None) -> Path:
    """Resolve the target and refuse locations the copy must not live in.

    Resolution exposes where a symlinked ancestor really points, so the
    containment checks below hold for the actual destination: beside the
    single-copy original, on the crash-fragile storage mount, or over the
    head store, a copy does not survive the loss D12 describes.
    """
    if not target.is_absolute():
        raise JournalBackupError("unsafe_target")
    try:
        realTarget = target.resolve()
        realSourceParent = sourcePath.parent.resolve()
        realMount = DEFAULT_STORAGE_MOUNT.resolve()
        realHead = headPath.resolve() if headPath is not None else None
    except OSError as error:
        raise JournalBackupError("unsafe_target") from error
    if (
        realTarget.is_relative_to(realSourceParent)
        or realTarget.is_relative_to(realMount)
        or (realHead is not None and realHead.is_relative_to(realTarget))
    ):
        raise JournalBackupError("unsafe_target")
    return realTarget


@contextmanager
def _openValidatedTarget(realTarget: Path) -> Iterator[int]:
    """Open the resolved target with a no-follow component walk and hold it.

    Missing components are created owner-only. The final directory must be
    owned by the current user with no group or world access, and its held
    descriptor must match the named path, so a swap during the walk fails
    instead of redirecting the run.
    """
    descriptor = -1
    try:
        try:
            descriptor = os.open("/", _DIRECTORY_OPEN_FLAGS)
            for part in realTarget.parts[1:]:
                try:
                    nextDescriptor = os.open(
                        part, _DIRECTORY_OPEN_FLAGS, dir_fd=descriptor
                    )
                except FileNotFoundError:
                    os.mkdir(part, mode=0o700, dir_fd=descriptor)
                    nextDescriptor = os.open(
                        part, _DIRECTORY_OPEN_FLAGS, dir_fd=descriptor
                    )
                os.close(descriptor)
                descriptor = nextDescriptor
            details = os.fstat(descriptor)
            namedDetails = os.stat(realTarget, follow_symlinks=False)
            if (
                not stat.S_ISDIR(details.st_mode)
                or details.st_uid != os.getuid()
                or stat.S_IMODE(details.st_mode) & 0o077
                or (details.st_dev, details.st_ino)
                != (namedDetails.st_dev, namedDetails.st_ino)
            ):
                raise JournalBackupError("unsafe_target")
        except JournalBackupError:
            raise
        except OSError as error:
            raise JournalBackupError("unsafe_target") from error
        yield descriptor
    finally:
        if descriptor >= 0:
            os.close(descriptor)


def _createBackupDirectory(targetDescriptor: int, createdAt: str) -> tuple[str, int]:
    for attempt in range(100):
        name = createdAt if attempt == 0 else f"{createdAt}-{attempt}"
        try:
            os.mkdir(name, mode=0o700, dir_fd=targetDescriptor)
        except FileExistsError:
            continue
        except OSError as error:
            raise JournalBackupError("unsafe_target") from error
        try:
            descriptor = os.open(name, _DIRECTORY_OPEN_FLAGS, dir_fd=targetDescriptor)
        except OSError as error:
            raise JournalBackupError("unsafe_target") from error
        try:
            details = os.fstat(descriptor)
            namedDetails = os.stat(name, dir_fd=targetDescriptor, follow_symlinks=False)
            if (
                not stat.S_ISDIR(details.st_mode)
                or details.st_uid != os.getuid()
                or stat.S_IMODE(details.st_mode) & 0o077
                or (details.st_dev, details.st_ino)
                != (namedDetails.st_dev, namedDetails.st_ino)
            ):
                raise JournalBackupError("unsafe_target")
        except BaseException:
            os.close(descriptor)
            raise
        return name, descriptor
    raise JournalBackupError("unsafe_target")


def _writeVerified(directoryDescriptor: int, name: str, payload: bytes) -> str:
    if not name or "/" in name or "\0" in name or name in {".", ".."}:
        raise JournalBackupError("unsafe_target")
    temporaryName = f".{name}.{uuid.uuid4().hex}.tmp"
    descriptor = -1
    try:
        descriptor = os.open(
            temporaryName,
            os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
            0o600,
            dir_fd=directoryDescriptor,
        )
        os.fchmod(descriptor, 0o600)
        offset = 0
        while offset < len(payload):
            written = os.write(descriptor, payload[offset:])
            if written <= 0:
                raise JournalBackupError("copy_failed")
            offset += written
        os.fsync(descriptor)
        os.close(descriptor)
        descriptor = -1
        os.replace(
            temporaryName,
            name,
            src_dir_fd=directoryDescriptor,
            dst_dir_fd=directoryDescriptor,
        )
    except JournalBackupError:
        raise
    except OSError as error:
        raise JournalBackupError("copy_failed") from error
    finally:
        if descriptor >= 0:
            os.close(descriptor)
        try:
            os.unlink(temporaryName, dir_fd=directoryDescriptor)
        except OSError:
            pass
    if _readBackBytes(directoryDescriptor, name) != payload:
        raise JournalBackupError("copy_mismatch")
    return hashlib.sha256(payload).hexdigest()


def _readBackBytes(directoryDescriptor: int, name: str) -> bytes:
    descriptor = -1
    try:
        descriptor = os.open(
            name, os.O_RDONLY | os.O_NOFOLLOW, dir_fd=directoryDescriptor
        )
        details = os.fstat(descriptor)
        if not stat.S_ISREG(details.st_mode):
            raise JournalBackupError("copy_mismatch")
        chunks: list[bytes] = []
        while True:
            chunk = os.read(descriptor, 1024 * 1024)
            if not chunk:
                return b"".join(chunks)
            chunks.append(chunk)
    except OSError as error:
        raise JournalBackupError("copy_mismatch") from error
    finally:
        if descriptor >= 0:
            os.close(descriptor)


def _syncDirectory(descriptor: int) -> bool:
    """Sync one destination directory; only a documented unsupported errno
    may skip it, and that run is then reported as not crash-durable."""
    try:
        os.fsync(descriptor)
        return True
    except OSError as error:
        if error.errno in _SYNC_UNSUPPORTED_ERRNOS:
            return False
        raise JournalBackupError("sync_failed") from error


def _removeCreatedBackup(
    targetDescriptor: int,
    backupDescriptor: int,
    backupName: str,
    createdNames: list[str],
) -> None:
    """Remove only what this run created, through the held descriptors.

    The held backup descriptor still names the real directory after any
    rename, so the run's files come out of it; the directory entry is
    removed only when the name still points at that same directory, which
    keeps a substituted directory and its contents untouched.
    """
    for name in createdNames:
        try:
            details = os.stat(name, dir_fd=backupDescriptor, follow_symlinks=False)
            if stat.S_ISREG(details.st_mode):
                os.unlink(name, dir_fd=backupDescriptor)
        except OSError:
            continue
    try:
        held = os.fstat(backupDescriptor)
        named = os.stat(backupName, dir_fd=targetDescriptor, follow_symlinks=False)
        if (named.st_dev, named.st_ino) == (held.st_dev, held.st_ino):
            os.rmdir(backupName, dir_fd=targetDescriptor)
    except OSError:
        pass


def _rotate(targetDescriptor: int, maxBackups: int) -> list[str]:
    entries: list[str] = []
    scanned = 0
    try:
        with os.scandir(targetDescriptor) as iterator:
            for entry in iterator:
                scanned += 1
                if scanned > _MAX_BACKUP_ENTRIES:
                    raise JournalBackupError("rotation_failed")
                if _BACKUP_DIRECTORY_PATTERN.fullmatch(entry.name):
                    entries.append(entry.name)
    except JournalBackupError:
        raise
    except OSError as error:
        raise JournalBackupError("rotation_failed") from error
    entries.sort()
    removed: list[str] = []
    for name in entries[: max(0, len(entries) - maxBackups)]:
        _removeBackupDirectory(targetDescriptor, name)
        removed.append(name)
    return removed


def _removeBackupDirectory(targetDescriptor: int, name: str) -> None:
    """Delete one backup directory; refuses anything but plain files inside."""
    descriptor = -1
    try:
        descriptor = os.open(name, _DIRECTORY_OPEN_FLAGS, dir_fd=targetDescriptor)
        details = os.fstat(descriptor)
        namedDetails = os.stat(name, dir_fd=targetDescriptor, follow_symlinks=False)
        if not stat.S_ISDIR(details.st_mode) or (
            details.st_dev,
            details.st_ino,
        ) != (namedDetails.st_dev, namedDetails.st_ino):
            raise JournalBackupError("rotation_failed")
        children: list[str] = []
        with os.scandir(descriptor) as iterator:
            for entry in iterator:
                if len(children) >= _MAX_BACKUP_ENTRIES:
                    raise JournalBackupError("rotation_failed")
                if not entry.is_file(follow_symlinks=False):
                    raise JournalBackupError("rotation_failed")
                children.append(entry.name)
        for child in children:
            os.unlink(child, dir_fd=descriptor)
    except JournalBackupError:
        raise
    except OSError as error:
        raise JournalBackupError("rotation_failed") from error
    finally:
        if descriptor >= 0:
            os.close(descriptor)
    try:
        os.rmdir(name, dir_fd=targetDescriptor)
    except OSError as error:
        raise JournalBackupError("rotation_failed") from error


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="journalBackup",
        description=(
            "Owner-run: copy the encrypted journal and its head file to an"
            " owner-only local directory under the journal lock."
        ),
    )
    parser.add_argument("--journal", default=None)
    parser.add_argument("--head", default=None)
    parser.add_argument("--target", default=None)
    parser.add_argument(
        "--max-backups", dest="maxBackups", type=int, default=DEFAULT_MAX_BACKUPS
    )
    return parser


def main(
    argv: Sequence[str] | None = None,
    *,
    stdout: TextIO = sys.stdout,
    stderr: TextIO = sys.stderr,
) -> int:
    args = _parser().parse_args(argv)
    try:
        result = backupJournal(
            journalPath=Path(args.journal) if args.journal else None,
            headStorePath=Path(args.head) if args.head else None,
            targetDirectory=(
                Path(args.target) if args.target else DEFAULT_BACKUP_DIRECTORY
            ),
            maxBackups=args.maxBackups,
        )
    except JournalBackupError as error:
        json.dump({"status": "error", "error": error.reason}, stderr)
        stderr.write("\n")
        return 1
    except JournalError:
        json.dump({"status": "error", "error": "journal_unavailable"}, stderr)
        stderr.write("\n")
        return 1
    except ValueError:
        json.dump({"status": "error", "error": "invalid_request"}, stderr)
        stderr.write("\n")
        return 1
    except Exception:  # noqa: BLE001 - backup errors must stay content-free
        json.dump({"status": "error", "error": "backup_failed"}, stderr)
        stderr.write("\n")
        return 1
    json.dump(result, stdout, separators=(",", ":"))
    stdout.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
