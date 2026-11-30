"""Encrypted journal storage.

AES-256-GCM provides content confidentiality. Owner-only file modes add local
hardening where the filesystem supports them. Mode changes are best effort on
external filesystems such as exFAT volumes mounted with the macOS ``noowners`` mode.
"""

from __future__ import annotations

import base64
import binascii
import errno
import fcntl
import hashlib
import hmac
import json
import os
import re
import stat
import subprocess
import sys
import uuid
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Final, Protocol

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

DEFAULT_STORAGE_MOUNT: Final = Path("/Volumes/MEMORY_OS_DATA")
DEFAULT_JOURNAL_PATH: Final = DEFAULT_STORAGE_MOUNT / "memoryOs/encryptedJournal.jsonl"
DEFAULT_KEYCHAIN_SERVICE: Final = "com.memoryos.journal"
DEFAULT_KEYCHAIN_ACCOUNT: Final = "memoryos"

# Per-purpose key identifiers. A keyId names a key; it never holds key bytes.
# Envelopes written before keyIds existed carry no keyId and map to
# LEGACY_KEY_ID, the shared key that historically encrypted every artifact.
LEGACY_KEY_ID: Final = "journal.v1"
DEFAULT_JOURNAL_KEY_ID: Final = LEGACY_KEY_ID
TRAINING_DATA_KEY_ID: Final = "trainingData.v1"
ADAPTER_KEY_ID: Final = "adapter.v1"
KEYCHAIN_SERVICES: Final[Mapping[str, str]] = {
    LEGACY_KEY_ID: DEFAULT_KEYCHAIN_SERVICE,
    "journal.v2": "com.memoryos.journal.v2",
    TRAINING_DATA_KEY_ID: "com.memoryos.trainingData",
    ADAPTER_KEY_ID: "com.memoryos.adapter",
}

_ENVELOPE_FORMAT: Final = "memoryOs.encryptedJournal"
_ENVELOPE_VERSION_LEGACY: Final = 1
_ENVELOPE_VERSION: Final = 2
_NONCE_BYTES: Final = 12
_KEY_BYTES: Final = 32
_KEY_ID_PATTERN: Final = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}\Z")
_JOURNAL_ID_PATTERN: Final = re.compile(
    r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\Z"
)

# The head store commits the journal's expected end state (record count and
# hash-chain head) outside the journal file, in the owner-only local state
# directory, which is not writable through an external storage mount. It
# engages automatically for the default journal path; other journals opt in
# through the headStorePath parameter.
DEFAULT_HEAD_STORE_DIRECTORY: Final = Path.home() / ".local/state/memoryOs"
DEFAULT_JOURNAL_HEAD_PATH: Final = (
    DEFAULT_HEAD_STORE_DIRECTORY / "encryptedJournal.head.json"
)

# Journal locations. The external location keeps every rule above. The local
# location keeps the journal in an owner-only local directory and carries its
# own authenticated head so a local journal can never be validated against the
# external journal's head. Selection is by name only: a free-form path from the
# environment could redirect the journal, while a fixed table entry cannot.
JOURNAL_LOCATION_VARIABLE: Final = "MEMORY_OS_JOURNAL_LOCATION"
DEFAULT_JOURNAL_LOCATION: Final = "local"
# "externalCopy" names a byte-identical local copy of the external journal. It
# shares the external head, so a copy matching the latest external write
# validates for read-only inspection while the external volume is unmounted.
_JOURNAL_LOCATION_NAMES: Final = ("external", "local", "externalCopy")


# Application data directory. macOS uses Application Support; Linux and other
# POSIX hosts use the XDG data directory, so one code path serves them all.
def applicationSupportDirectory(
    home: Path | None = None, *, platform: str | None = None
) -> Path:
    """Return the memoryOs application data directory for this host."""
    homeDirectory = Path.home() if home is None else Path(home)
    system = sys.platform if platform is None else platform
    if system.startswith("darwin"):
        return homeDirectory / "Library/Application Support/memoryOs"
    return homeDirectory / ".local/share/memoryOs"


@dataclass(frozen=True, slots=True)
class JournalLocation:
    name: str
    path: Path
    headStorePath: Path
    storageMountPath: Path | None


def journalLocationFor(name: object, *, home: Path | None = None) -> JournalLocation:
    """Return the named location; anything outside the table fails closed."""
    if not isinstance(name, str) or name not in _JOURNAL_LOCATION_NAMES:
        raise ValueError("journal location is unknown")
    homeDirectory = Path.home() if home is None else Path(home)
    headDirectory = homeDirectory / ".local/state/memoryOs"
    if name == "external":
        return JournalLocation(
            name="external",
            path=DEFAULT_JOURNAL_PATH,
            headStorePath=headDirectory / DEFAULT_JOURNAL_HEAD_PATH.name,
            storageMountPath=DEFAULT_STORAGE_MOUNT,
        )
    journalDirectory = applicationSupportDirectory(homeDirectory) / "journal"
    if name == "externalCopy":
        return JournalLocation(
            name="externalCopy",
            path=journalDirectory / "externalCopy/encryptedJournal.jsonl",
            headStorePath=headDirectory / DEFAULT_JOURNAL_HEAD_PATH.name,
            storageMountPath=None,
        )
    return JournalLocation(
        name="local",
        path=journalDirectory / "encryptedJournal.jsonl",
        headStorePath=headDirectory / "encryptedJournal.local.head.json",
        storageMountPath=None,
    )


def resolveJournalLocation(
    name: str | None = None,
    *,
    environment: Mapping[str, str] | None = None,
    home: Path | None = None,
) -> JournalLocation:
    """Return the selected journal location.

    An explicit name wins; otherwise the environment variable selects one,
    and the module default applies when it is absent. Unknown names raise.
    """
    if name is None:
        source = os.environ if environment is None else environment
        name = source.get(JOURNAL_LOCATION_VARIABLE, DEFAULT_JOURNAL_LOCATION)
    return journalLocationFor(name, home=home)


LOCAL_JOURNAL_PATH: Final = journalLocationFor("local").path
LOCAL_JOURNAL_HEAD_PATH: Final = journalLocationFor("local").headStorePath
_HEAD_FORMAT: Final = "memoryOs.journalHead"
_HEAD_VERSION: Final = 1
_HEAD_MAX_BYTES: Final = 64 * 1024
_HEAD_MAC_DOMAIN: Final = b"memoryOs.journalHead.v1|"
_CHAIN_SENTINEL: Final = "0" * 64
_LINE_HASH_PATTERN: Final = re.compile(r"[0-9a-f]{64}\Z")
DEFAULT_MAX_JOURNAL_BYTES: Final = 256 * 1024 * 1024
DEFAULT_MAX_LINE_BYTES: Final = 1024 * 1024
DEFAULT_MAX_RECORD_COUNT: Final = 100_000
DEFAULT_MAX_DECRYPTED_RECORD_BYTES: Final = 512 * 1024
_RECORD_ID_PATTERN: Final = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:/-]{0,127}\Z")
_SECRET_ID_PATTERN: Final = re.compile(
    r"(?:secret|password|passwd|api[_-]?key|authorization|cookie|"
    r"github_pat_|gh[pousr]_|sk-(?:proj-)?|xox[baprs]-)",
    re.IGNORECASE,
)
_UNSUPPORTED_MODE_ERRNOS: Final = frozenset(
    {
        errno.EPERM,
        getattr(errno, "ENOTSUP", errno.EPERM),
        getattr(errno, "EOPNOTSUPP", errno.EPERM),
    }
)


class JournalError(RuntimeError):
    pass


class StorageUnavailableError(JournalError):
    pass


class JournalMissingError(StorageUnavailableError):
    """The journal file is absent where an operation requires it to exist."""


class KeyUnavailableError(JournalError):
    pass


class JournalAuthenticationError(JournalError):
    pass


class JournalFormatError(JournalError):
    pass


class KeyProvider(Protocol):
    def getKey(self) -> bytes | None: ...


def keychainServiceForKeyId(keyId: str) -> str:
    service = KEYCHAIN_SERVICES.get(keyId)
    if service is None:
        raise ValueError("keyId has no registered Keychain service")
    return service


@dataclass(frozen=True, slots=True)
class _JournalContent:
    records: list[dict[str, object]]
    journalId: str | None
    legacy: bool
    lastLineSha256: str | None


@dataclass(frozen=True, slots=True)
class JournalSnapshot:
    """One locked, single-read capture of the journal pair.

    Carries the exact encrypted journal bytes, the head store bytes when a
    head store is configured, and content-free envelope metadata. Produced
    without any key fetch; authentication happens when the pair is read
    back.
    """

    journalBytes: bytes
    headBytes: bytes | None
    envelopeVersion: int
    journalId: str | None
    headRequired: bool


class KeychainKeyProvider:
    """Retrieve the journal key from macOS Keychain without logging it."""

    def __init__(
        self,
        *,
        service: str = DEFAULT_KEYCHAIN_SERVICE,
        account: str | None = DEFAULT_KEYCHAIN_ACCOUNT,
    ) -> None:
        self._service = service
        self._account = account

    def getKey(self) -> bytes:
        command = [
            "/usr/bin/security",
            "find-generic-password",
            "-s",
            self._service,
            "-w",
        ]
        if self._account is not None:
            command[2:2] = ["-a", self._account]
        try:
            completed = subprocess.run(
                command,
                check=True,
                capture_output=True,
                text=True,
                timeout=5,
            )
            key = base64.b64decode(completed.stdout.strip(), validate=True)
        except (
            FileNotFoundError,
            subprocess.CalledProcessError,
            subprocess.TimeoutExpired,
            binascii.Error,
            ValueError,
        ) as error:
            raise KeyUnavailableError(
                f"key is unavailable from Keychain service '{self._service}'"
            ) from error
        if len(key) != _KEY_BYTES:
            raise KeyUnavailableError("journal key must decode to 32 bytes")
        return key


class FileKeyProvider:
    """Retrieve a key from an owner-only file on a host without a Keychain.

    The file holds the same base64 value the macOS Keychain item holds. It
    must be a regular file (never a symlink), owned by the current user, with
    no group or other permission bits. Every failure is content-free.
    """

    def __init__(self, path: Path | str) -> None:
        self._path = Path(path)

    def getKey(self) -> bytes:
        try:
            details = self._path.lstat()
        except OSError as error:
            raise KeyUnavailableError("key file is unavailable") from error
        if stat.S_ISLNK(details.st_mode) or not stat.S_ISREG(details.st_mode):
            raise KeyUnavailableError("key file must be a regular file")
        if details.st_uid != os.getuid() or stat.S_IMODE(details.st_mode) & 0o077:
            raise KeyUnavailableError("key file must be owner-only")
        if details.st_size > 1024:
            raise KeyUnavailableError("key file is too large")
        try:
            descriptor = os.open(self._path, os.O_RDONLY | os.O_NOFOLLOW)
        except OSError as error:
            raise KeyUnavailableError("key file is unavailable") from error
        try:
            raw = os.read(descriptor, 1024)
        finally:
            os.close(descriptor)
        try:
            key = base64.b64decode(raw.strip(), validate=True)
        except (binascii.Error, ValueError) as error:
            raise KeyUnavailableError("key file content is invalid") from error
        if len(key) != _KEY_BYTES:
            raise KeyUnavailableError("key file must decode to 32 bytes")
        return key


# Key files on a host without a Keychain. The directory is owner-only and
# each file is named for the key id it holds.
_KEY_FILE_DIRECTORY: Final = ".config/memoryOs/keys"


def defaultKeyProvider(
    keyId: str = DEFAULT_JOURNAL_KEY_ID,
    *,
    platform: str | None = None,
    home: Path | None = None,
) -> KeyProvider:
    """Return the key source this host provides for keyId.

    macOS reads the per-purpose Keychain item. A host without a Keychain
    reads the same base64 value from an owner-only file named for the key id
    under ~/.config/memoryOs/keys. An unknown key id fails closed on both.
    """
    if not isinstance(keyId, str) or not _KEY_ID_PATTERN.fullmatch(keyId):
        raise ValueError("keyId must be a strict key identifier")
    system = sys.platform if platform is None else platform
    if system.startswith("darwin"):
        return KeychainKeyProvider(service=keychainServiceForKeyId(keyId))
    homeDirectory = Path.home() if home is None else Path(home)
    return FileKeyProvider(homeDirectory / _KEY_FILE_DIRECTORY / keyId)


class EncryptedJournal:
    def __init__(
        self,
        *,
        path: Path | str = DEFAULT_JOURNAL_PATH,
        keyProvider: KeyProvider | None = None,
        primaryKeyId: str = DEFAULT_JOURNAL_KEY_ID,
        legacyKeyProvider: KeyProvider | None = None,
        allowLegacyEnvelopes: bool = True,
        headStorePath: Path | str | None = None,
        storageMountPath: Path | str | None = None,
        mountValidator: Callable[[Path], bool] = os.path.ismount,
        maxJournalBytes: int = DEFAULT_MAX_JOURNAL_BYTES,
        maxLineBytes: int = DEFAULT_MAX_LINE_BYTES,
        maxRecordCount: int = DEFAULT_MAX_RECORD_COUNT,
        maxDecryptedRecordBytes: int = DEFAULT_MAX_DECRYPTED_RECORD_BYTES,
    ) -> None:
        self._path = Path(path)
        if not isinstance(primaryKeyId, str) or not _KEY_ID_PATTERN.fullmatch(
            primaryKeyId
        ):
            raise ValueError("primaryKeyId must be a strict key identifier")
        if not isinstance(allowLegacyEnvelopes, bool):
            raise TypeError("allowLegacyEnvelopes must be a boolean")
        self._primaryKeyId = primaryKeyId
        self._allowLegacyEnvelopes = allowLegacyEnvelopes
        self._legacyKeyProvider = legacyKeyProvider
        if headStorePath is not None:
            self._headStorePath: Path | None = Path(headStorePath)
        elif self._path == DEFAULT_JOURNAL_PATH:
            self._headStorePath = DEFAULT_JOURNAL_HEAD_PATH
        elif self._path == LOCAL_JOURNAL_PATH:
            self._headStorePath = LOCAL_JOURNAL_HEAD_PATH
        else:
            self._headStorePath = None
        if self._headStorePath is not None and self._headStorePath == self._path:
            raise ValueError("headStorePath must differ from the journal path")
        self._keyProvider = (
            keyProvider if keyProvider is not None else defaultKeyProvider(primaryKeyId)
        )
        if self._path.is_relative_to(DEFAULT_STORAGE_MOUNT):
            self._storageMountPath: Path | None = DEFAULT_STORAGE_MOUNT
        elif storageMountPath is not None:
            self._storageMountPath = Path(storageMountPath)
        else:
            self._storageMountPath = None
        if self._storageMountPath is not None and not self._path.is_relative_to(
            self._storageMountPath
        ):
            raise ValueError("journal path must be within its required storage mount")
        if not callable(mountValidator):
            raise TypeError("mountValidator must be callable")
        self._mountValidator = mountValidator
        for name, value in (
            ("maxJournalBytes", maxJournalBytes),
            ("maxLineBytes", maxLineBytes),
            ("maxRecordCount", maxRecordCount),
            ("maxDecryptedRecordBytes", maxDecryptedRecordBytes),
        ):
            if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        self._maxJournalBytes = maxJournalBytes
        self._maxLineBytes = maxLineBytes
        self._maxRecordCount = maxRecordCount
        self._maxDecryptedRecordBytes = maxDecryptedRecordBytes

    def append(self, record: Mapping[str, object]) -> str:
        with self._operationLock(exclusive=True) as parentDescriptor:
            key = self._getKey()
            storedRecord = dict(record)
            recordId = storedRecord.get("recordId")
            if recordId is None:
                recordId = str(uuid.uuid4())
                storedRecord["recordId"] = recordId
            self._validateRecordId(recordId)
            if self._journalExists(parentDescriptor):
                content = self._readJournal(parentDescriptor, primaryKey=key)
            else:
                self._requireAbsentJournalAllowedByHead(key)
                content = _JournalContent(
                    records=[], journalId=None, legacy=False, lastLineSha256=None
                )
            priorState = self._priorHeadState(content)
            records = content.records
            matching = [
                existing
                for existing in records
                if existing.get("journalEvent") != "tombstone"
                and existing.get("recordId") == recordId
            ]
            if matching:
                if matching[-1] == storedRecord and self._isLive(records, recordId):
                    return recordId
                raise JournalFormatError("recordId is already present")
            if len(records) >= self._maxRecordCount:
                raise JournalFormatError("journal record count limit exceeded")
            records.append(storedRecord)
            self._rewrite(
                records,
                key,
                parentDescriptor,
                journalId=self._continuedJournalId(content),
                priorState=priorState,
            )
            return recordId

    def get(self, recordId: str) -> dict[str, object] | None:
        self._validateRecordId(recordId)
        with self._operationLock(exclusive=False) as parentDescriptor:
            key = self._getKey()
            if not self._journalExists(parentDescriptor):
                self._requireAbsentJournalAllowedByHead(key)
                return None

            found: dict[str, object] | None = None
            for record in self._readJournal(parentDescriptor, primaryKey=key).records:
                if record.get("journalEvent") == "tombstone":
                    if record.get("targetRecordId") == recordId:
                        found = None
                    continue
                if record.get("recordId") == recordId:
                    found = record
            return found

    def readAll(self) -> list[dict[str, object]]:
        """Return every record, tombstones included, in authenticated order."""
        with self._operationLock(exclusive=False) as parentDescriptor:
            if not self._journalExists(parentDescriptor):
                self._requireAbsentJournalAllowedByHead(None)
                return []
            return self._readJournal(parentDescriptor).records

    @property
    def journalFilePath(self) -> Path:
        return self._path

    @property
    def headStoreFilePath(self) -> Path | None:
        return self._headStorePath

    def readAllSequenced(self) -> list[dict[str, object]]:
        """Return every record from a version-2 journal verified by its head.

        The replay entry point: refuses legacy envelopes regardless of the
        legacy setting (they carry no order binding, so a reordered
        tombstone could resurrect deleted content) and requires a
        configured head store, so a rolled-back or substituted snapshot
        fails instead of being replayed.
        """
        if self._headStorePath is None:
            raise JournalAuthenticationError(
                "a sequenced read requires the journal's head store; pass "
                "the head path so rollback can be detected"
            )
        with self._operationLock(exclusive=False) as parentDescriptor:
            if not self._journalExists(parentDescriptor):
                self._requireAbsentJournalAllowedByHead(None)
                return []
            content = self._readJournal(parentDescriptor)
            if content.legacy:
                raise JournalAuthenticationError(
                    "legacy envelopes carry no order binding and cannot be "
                    "replayed; migrate the journal to version 2 first"
                )
            return content.records

    def rawSnapshot(self) -> JournalSnapshot:
        """Capture the journal and head bytes under the exclusive lock.

        Fetches no key: the envelope version and journal identity come from
        envelope structure alone, and the head bytes are copied without MAC
        verification. Every version-2 journal must have a configured,
        present, metadata-safe head, or the snapshot is refused: a copy
        without that head cannot be read back after a restore. Headless
        snapshots exist only for legacy envelopes.
        """
        with self._operationLock(exclusive=True) as parentDescriptor:
            if not self._journalExists(parentDescriptor):
                raise JournalMissingError("journal file is absent")
            journalBytes = self._readJournalBytes(parentDescriptor)
            payloads = self._splitEnvelopeLines(journalBytes)
            if not payloads:
                raise JournalFormatError(
                    "journal file exists but holds no records; the file may "
                    "have been truncated"
                )
            envelopes = [self._parseEnvelope(payload) for payload in payloads]
            self._requireRecordCount(len(envelopes))
            versions = {envelope.get("version") for envelope in envelopes}
            if len(versions) > 1:
                raise JournalAuthenticationError(
                    "journal mixes envelope versions; lines may have been "
                    "spliced in from another file"
                )
            if versions == {_ENVELOPE_VERSION_LEGACY}:
                envelopeVersion = _ENVELOPE_VERSION_LEGACY
                journalId: str | None = None
            elif versions == {_ENVELOPE_VERSION}:
                envelopeVersion = _ENVELOPE_VERSION
                candidate = envelopes[0].get("journalId")
                if not isinstance(candidate, str) or not _JOURNAL_ID_PATTERN.fullmatch(
                    candidate
                ):
                    raise JournalFormatError("journal envelope journalId is malformed")
                for envelope in envelopes[1:]:
                    if envelope.get("journalId") != candidate:
                        raise JournalAuthenticationError(
                            "journal lines disagree on journal identity or "
                            "keyId; a line may have been spliced in from "
                            "another journal"
                        )
                journalId = candidate
            else:
                raise JournalFormatError("journal envelope version is unsupported")
            headRequired = envelopeVersion == _ENVELOPE_VERSION
            if headRequired and self._headStorePath is None:
                raise JournalAuthenticationError(
                    "version-2 journal has no configured head store; a "
                    "snapshot without its head cannot be read back; pass the "
                    "head path"
                )
            headBytes = self._readSafeHeadBytes()
            if headRequired and headBytes is None:
                raise JournalAuthenticationError(
                    "version-2 journal has no head store entry; a snapshot "
                    "without the head cannot be read back; verify the journal "
                    "out of band, then run commitHead first"
                )
            return JournalSnapshot(
                journalBytes=journalBytes,
                headBytes=headBytes,
                envelopeVersion=envelopeVersion,
                journalId=journalId,
                headRequired=headRequired,
            )

    def _readSafeHeadBytes(self) -> bytes | None:
        """Read the head store bytes through validated held descriptors.

        The absolute parent is walked one component at a time without
        following links, must be an owner-only directory, and is reopened
        through the same walk after the read; a symlinked ancestor, a
        group- or world-accessible parent, or a parent replaced during the
        read is refused.
        """
        headPath = self._headStorePath
        if headPath is None:
            return None
        if not headPath.is_absolute() or not headPath.name:
            raise StorageUnavailableError("journal head store path is invalid")
        parentDescriptor = -1
        descriptor = -1
        try:
            parentDescriptor = self._openAbsoluteDirectory(headPath.parent)
            parentDetails = os.fstat(parentDescriptor)
            if (
                not stat.S_ISDIR(parentDetails.st_mode)
                or parentDetails.st_uid != os.getuid()
                or stat.S_IMODE(parentDetails.st_mode) & 0o077
            ):
                raise StorageUnavailableError("journal head store parent is unsafe")
            try:
                descriptor = os.open(
                    headPath.name,
                    os.O_RDONLY | os.O_NOFOLLOW,
                    dir_fd=parentDescriptor,
                )
            except FileNotFoundError:
                return None
            details = os.fstat(descriptor)
            namedDetails = os.stat(
                headPath.name, dir_fd=parentDescriptor, follow_symlinks=False
            )
            if (
                not stat.S_ISREG(details.st_mode)
                or details.st_nlink != 1
                or details.st_uid != os.getuid()
                or stat.S_IMODE(details.st_mode) & 0o077
                or details.st_size > _HEAD_MAX_BYTES
                or (details.st_dev, details.st_ino)
                != (namedDetails.st_dev, namedDetails.st_ino)
            ):
                raise StorageUnavailableError("journal head store is unsafe")
            raw = os.read(descriptor, _HEAD_MAX_BYTES + 1)
            if len(raw) != details.st_size:
                raise StorageUnavailableError("journal head store read failed")
            recheckDescriptor = self._openAbsoluteDirectory(headPath.parent)
            try:
                recheckDetails = os.fstat(recheckDescriptor)
                if (recheckDetails.st_dev, recheckDetails.st_ino) != (
                    parentDetails.st_dev,
                    parentDetails.st_ino,
                ):
                    raise StorageUnavailableError(
                        "journal head store parent changed during read"
                    )
            finally:
                os.close(recheckDescriptor)
            return raw
        except FileNotFoundError:
            return None
        except StorageUnavailableError:
            raise
        except OSError as error:
            raise StorageUnavailableError(
                "journal head store cannot be opened"
            ) from error
        finally:
            if descriptor >= 0:
                os.close(descriptor)
            if parentDescriptor >= 0:
                os.close(parentDescriptor)

    def commitHead(self, *, expectedJournalSha256: str, expectedJournalId: str) -> None:
        """Record the current journal as the trusted head.

        Owner-run recovery. Both arguments must come from an out-of-band
        source such as a recorded backup hash, never from the current file:
        expectedJournalSha256 is the SHA-256 of the journal file's exact
        bytes, and expectedJournalId is its journal identity. Both are
        verified under the journal lock before the head is written, and the
        new head is derived from the same single read of the file that the
        hash verified; a journal rolled back or substituted at any point,
        including between verification and decryption, therefore cannot be
        blessed by mistake.
        """
        if self._headStorePath is None:
            raise ValueError("this journal has no head store configured")
        if not isinstance(
            expectedJournalSha256, str
        ) or not _LINE_HASH_PATTERN.fullmatch(expectedJournalSha256.lower()):
            raise ValueError(
                "expectedJournalSha256 must be a 64-character SHA-256 hex digest"
            )
        if not isinstance(expectedJournalId, str) or not _JOURNAL_ID_PATTERN.fullmatch(
            expectedJournalId
        ):
            raise ValueError("expectedJournalId must be a journal UUID string")
        expectedHash = expectedJournalSha256.lower()
        with self._operationLock(exclusive=True) as parentDescriptor:
            key = self._getKey()
            if not self._journalExists(parentDescriptor):
                raise StorageUnavailableError(
                    "commitHead needs an existing journal file"
                )
            journalBytes = self._readJournalBytes(parentDescriptor)
            if hashlib.sha256(journalBytes).hexdigest() != expectedHash:
                raise JournalAuthenticationError(
                    "journal content does not match the expected out-of-band "
                    "hash; refusing to commit the head"
                )
            content = self._parseJournal(
                self._splitEnvelopeLines(journalBytes),
                primaryKey=key,
                verifyHead=False,
            )
            if content.legacy:
                raise JournalFormatError(
                    "legacy journals carry no head; migrate to version 2 first"
                )
            if content.journalId != expectedJournalId:
                raise JournalAuthenticationError(
                    "journal identity does not match the expected out-of-band "
                    "identity; refusing to commit the head"
                )
            self._writeHeadFile(
                self._headPayload(
                    journalId=content.journalId,
                    committed=self._headState(content),
                    intent=None,
                ),
                key,
            )

    def tombstone(self, recordId: str) -> bool:
        """Record deletion intent without physically removing the target record."""
        self._validateRecordId(recordId)
        with self._operationLock(exclusive=True) as parentDescriptor:
            key = self._getKey()
            if not self._journalExists(parentDescriptor):
                self._requireAbsentJournalAllowedByHead(key)
                return False
            content = self._readJournal(parentDescriptor, primaryKey=key)
            priorState = self._priorHeadState(content)
            records = content.records
            tombstoneExists = any(
                record.get("journalEvent") == "tombstone"
                and record.get("targetRecordId") == recordId
                for record in records
            )
            if tombstoneExists:
                return True
            targetExists = any(
                record.get("journalEvent") != "tombstone"
                and record.get("recordId") == recordId
                for record in records
            )
            if not targetExists:
                return False
            records.append(
                {
                    "recordId": str(uuid.uuid4()),
                    "journalEvent": "tombstone",
                    "targetRecordId": recordId,
                    "deletedAt": datetime.now(UTC).isoformat(),
                }
            )
            self._rewrite(
                records,
                key,
                parentDescriptor,
                journalId=self._continuedJournalId(content),
                priorState=priorState,
            )
            return True

    def purge(self, recordId: str) -> bool:
        """Physically remove a target only after its tombstone exists."""
        self._validateRecordId(recordId)
        with self._operationLock(exclusive=True) as parentDescriptor:
            key = self._getKey()
            if not self._journalExists(parentDescriptor):
                self._requireAbsentJournalAllowedByHead(key)
                return False
            content = self._readJournal(parentDescriptor, primaryKey=key)
            priorState = self._priorHeadState(content)
            records = content.records
            tombstoneExists = any(
                record.get("journalEvent") == "tombstone"
                and record.get("targetRecordId") == recordId
                for record in records
            )
            if not tombstoneExists:
                return False
            retained = [
                record
                for record in records
                if not (
                    record.get("journalEvent") != "tombstone"
                    and record.get("recordId") == recordId
                )
            ]
            if len(retained) != len(records):
                self._rewrite(
                    retained,
                    key,
                    parentDescriptor,
                    journalId=self._continuedJournalId(content),
                    priorState=priorState,
                )
            return True

    def forget(self, recordId: str) -> bool:
        self._validateRecordId(recordId)
        with self._operationLock(exclusive=True) as parentDescriptor:
            key = self._getKey()
            if not self._journalExists(parentDescriptor):
                self._requireAbsentJournalAllowedByHead(key)
                return False

            content = self._readJournal(parentDescriptor, primaryKey=key)
            priorState = self._priorHeadState(content)
            records = content.records
            journalId = self._continuedJournalId(content)
            targetExists = any(
                record.get("journalEvent") != "tombstone"
                and record.get("recordId") == recordId
                for record in records
            )
            if not targetExists:
                return False

            if self._isLive(records, recordId):
                tombstone = {
                    "recordId": str(uuid.uuid4()),
                    "journalEvent": "tombstone",
                    "targetRecordId": recordId,
                    "deletedAt": datetime.now(UTC).isoformat(),
                }
                recordsWithTombstone = [*records, tombstone]
                intermediateState = self._rewrite(
                    recordsWithTombstone,
                    key,
                    parentDescriptor,
                    journalId=journalId,
                    priorState=priorState,
                )
            else:
                tombstone = next(
                    record
                    for record in reversed(records)
                    if record.get("journalEvent") == "tombstone"
                    and record.get("targetRecordId") == recordId
                )
                recordsWithTombstone = records
                intermediateState = priorState

            retained = [
                record
                for record in recordsWithTombstone
                if record.get("recordId") != recordId
                and not (
                    record.get("journalEvent") == "tombstone"
                    and record.get("targetRecordId") == recordId
                )
            ]
            retained.append(tombstone)
            self._rewrite(
                retained,
                key,
                parentDescriptor,
                journalId=journalId,
                priorState=intermediateState,
            )
            return True

    def _continuedJournalId(self, content: _JournalContent) -> str:
        """Keep a v2 journal's identity; assign one on first write or upgrade."""
        return content.journalId or str(uuid.uuid4())

    def _getKey(self) -> bytes:
        return self._keyBytesFrom(self._keyProvider)

    def _getLegacyKey(self) -> bytes:
        provider = self._legacyKeyProvider
        if provider is None and self._primaryKeyId == LEGACY_KEY_ID:
            provider = self._keyProvider
        if provider is None:
            raise KeyUnavailableError(
                "legacy envelopes without keyId map to the legacy shared key "
                f"'{LEGACY_KEY_ID}', and this journal has no provider for it; "
                "pass legacyKeyProvider or migrate the journal"
            )
        return self._keyBytesFrom(provider)

    @staticmethod
    def _keyBytesFrom(provider: KeyProvider) -> bytes:
        try:
            key = provider.getKey()
        except KeyUnavailableError:
            raise
        except Exception as error:
            raise KeyUnavailableError("journal key is unavailable") from error
        if not isinstance(key, bytes) or len(key) != _KEY_BYTES:
            raise KeyUnavailableError("journal key must contain exactly 32 bytes")
        return key

    def _requireStorage(self) -> None:
        try:
            resolvedMount: Path | None = None
            if self._storageMountPath is not None:
                if stat.S_ISLNK(self._storageMountPath.lstat().st_mode):
                    raise StorageUnavailableError(
                        "journal storage mount cannot be a symlink"
                    )
                resolvedMount = self._storageMountPath.resolve(strict=True)

            parent = self._path.parent
            if stat.S_ISLNK(parent.lstat().st_mode):
                raise StorageUnavailableError(
                    "journal parent directory cannot be a symlink"
                )
            if not parent.is_dir():
                raise StorageUnavailableError("journal storage is unavailable")

            if self._storageMountPath is not None and resolvedMount is not None:
                candidate = self._storageMountPath
                for part in parent.relative_to(self._storageMountPath).parts:
                    candidate /= part
                    if stat.S_ISLNK(candidate.lstat().st_mode):
                        raise StorageUnavailableError(
                            "journal path cannot contain symlinks"
                        )
                resolvedParent = parent.resolve(strict=True)
                if not resolvedParent.is_relative_to(resolvedMount):
                    raise StorageUnavailableError(
                        "journal path escapes its storage mount"
                    )

            try:
                journalMode = self._path.lstat().st_mode
            except FileNotFoundError:
                return
            if stat.S_ISLNK(journalMode):
                raise StorageUnavailableError("journal path cannot be a symlink")
            if not stat.S_ISREG(journalMode):
                raise StorageUnavailableError("journal path must be a regular file")
        except StorageUnavailableError:
            raise
        except (OSError, ValueError) as error:
            raise StorageUnavailableError(
                "journal storage cannot be validated"
            ) from error

    @contextmanager
    def _operationLock(self, *, exclusive: bool) -> Iterator[int]:
        parentDescriptor = self._openValidatedParent()
        lockName = f".{self._path.name}.lock"
        flags = os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW
        descriptor = -1
        try:
            descriptor = os.open(lockName, flags, 0o600, dir_fd=parentDescriptor)
            details = os.fstat(descriptor)
            if not stat.S_ISREG(details.st_mode) or details.st_nlink != 1:
                raise StorageUnavailableError("journal lock must be a regular file")
            lockPathDetails = os.stat(
                lockName, dir_fd=parentDescriptor, follow_symlinks=False
            )
            if (details.st_dev, details.st_ino) != (
                lockPathDetails.st_dev,
                lockPathDetails.st_ino,
            ):
                raise StorageUnavailableError("journal lock changed during open")
            self._hardenDescriptorMode(descriptor)
            fcntl.flock(descriptor, fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH)
        except StorageUnavailableError:
            if descriptor >= 0:
                os.close(descriptor)
            os.close(parentDescriptor)
            raise
        except OSError as error:
            try:
                if descriptor >= 0:
                    os.close(descriptor)
            except OSError:
                pass
            try:
                os.close(parentDescriptor)
            except OSError:
                pass
            raise StorageUnavailableError("journal lock is unavailable") from error

        try:
            yield parentDescriptor
        finally:
            try:
                fcntl.flock(descriptor, fcntl.LOCK_UN)
            except OSError as error:
                try:
                    os.close(descriptor)
                except OSError:
                    pass
                try:
                    os.close(parentDescriptor)
                except OSError:
                    pass
                raise StorageUnavailableError("journal lock release failed") from error
            try:
                os.close(descriptor)
            except OSError as error:
                try:
                    os.close(parentDescriptor)
                except OSError:
                    pass
                raise StorageUnavailableError("journal lock close failed") from error
            try:
                os.close(parentDescriptor)
            except OSError as error:
                raise StorageUnavailableError("journal parent close failed") from error

    def _openValidatedParent(self) -> int:
        self._requireDescriptorSupport()
        if self._storageMountPath is not None and not self._mountValidator(
            self._storageMountPath
        ):
            raise StorageUnavailableError("journal storage volume is not mounted")
        self._requireStorage()
        try:
            parent = self._path.parent
            if self._storageMountPath is not None:
                anchor = self._storageMountPath.resolve(strict=True)
                relativeParts = parent.relative_to(self._storageMountPath).parts
            else:
                anchor = parent.resolve(strict=True)
                relativeParts = ()

            descriptor = self._openAbsoluteDirectory(anchor)
            try:
                anchorDetails = os.fstat(descriptor)
                lexicalAnchor = self._storageMountPath or parent
                lexicalDetails = os.stat(lexicalAnchor, follow_symlinks=False)
                if not stat.S_ISDIR(lexicalDetails.st_mode) or (
                    anchorDetails.st_dev,
                    anchorDetails.st_ino,
                ) != (lexicalDetails.st_dev, lexicalDetails.st_ino):
                    raise StorageUnavailableError(
                        "journal storage anchor changed during validation"
                    )
                if self._storageMountPath is not None and not self._mountValidator(
                    self._storageMountPath
                ):
                    raise StorageUnavailableError(
                        "journal storage volume is not mounted"
                    )
                for part in relativeParts:
                    nextDescriptor = self._openChildDirectory(descriptor, part)
                    os.close(descriptor)
                    descriptor = nextDescriptor
                if not stat.S_ISDIR(os.fstat(descriptor).st_mode):
                    raise StorageUnavailableError("journal parent must be a directory")
                return descriptor
            except Exception:
                os.close(descriptor)
                raise
        except StorageUnavailableError:
            raise
        except (OSError, ValueError) as error:
            raise StorageUnavailableError(
                "journal parent cannot be opened safely"
            ) from error

    @classmethod
    def _openAbsoluteDirectory(cls, path: Path) -> int:
        if not path.is_absolute():
            raise StorageUnavailableError("journal storage path must be absolute")
        descriptor = os.open("/", cls._directoryOpenFlags())
        try:
            for part in path.parts[1:]:
                nextDescriptor = cls._openChildDirectory(descriptor, part)
                os.close(descriptor)
                descriptor = nextDescriptor
            details = os.fstat(descriptor)
            pathDetails = path.stat()
            if (details.st_dev, details.st_ino) != (
                pathDetails.st_dev,
                pathDetails.st_ino,
            ):
                raise StorageUnavailableError("journal directory changed during open")
            return descriptor
        except Exception:
            os.close(descriptor)
            raise

    @classmethod
    def _openChildDirectory(cls, parentDescriptor: int, name: str) -> int:
        descriptor = os.open(
            name,
            cls._directoryOpenFlags(),
            dir_fd=parentDescriptor,
        )
        if not stat.S_ISDIR(os.fstat(descriptor).st_mode):
            os.close(descriptor)
            raise StorageUnavailableError("journal path component is not a directory")
        return descriptor

    @staticmethod
    def _directoryOpenFlags() -> int:
        return os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW

    @staticmethod
    def _requireDescriptorSupport() -> None:
        if (
            not hasattr(os, "O_DIRECTORY")
            or not hasattr(os, "O_NOFOLLOW")
            or os.open not in os.supports_dir_fd
            or os.unlink not in os.supports_dir_fd
        ):
            raise StorageUnavailableError(
                "safe journal access requires macOS descriptor-relative APIs"
            )

    @staticmethod
    def _validateRecordId(recordId: str) -> None:
        if (
            not isinstance(recordId, str)
            or not _RECORD_ID_PATTERN.fullmatch(recordId)
            or _SECRET_ID_PATTERN.search(recordId)
        ):
            raise ValueError("recordId must be a strict metadata identifier")

    def _encrypt(
        self,
        record: Mapping[str, object],
        key: bytes,
        *,
        journalId: str,
        seq: int,
        count: int,
        prev: str,
    ) -> dict[str, object]:
        try:
            plaintext = json.dumps(
                record,
                ensure_ascii=False,
                separators=(",", ":"),
                sort_keys=True,
            ).encode("utf-8")
        except (TypeError, ValueError) as error:
            raise ValueError("record must be JSON serializable") from error
        if len(plaintext) > self._maxDecryptedRecordBytes:
            raise JournalFormatError("decrypted journal record limit exceeded")
        nonce = os.urandom(_NONCE_BYTES)
        ciphertext = AESGCM(key).encrypt(
            nonce,
            plaintext,
            self._sequencedAssociatedData(
                journalId=journalId,
                keyId=self._primaryKeyId,
                seq=seq,
                count=count,
                prev=prev,
            ),
        )
        return {
            "format": _ENVELOPE_FORMAT,
            "version": _ENVELOPE_VERSION,
            "keyId": self._primaryKeyId,
            "journalId": journalId,
            "nonce": base64.b64encode(nonce).decode("ascii"),
            "ciphertext": base64.b64encode(ciphertext).decode("ascii"),
        }

    def _decodeCipher(self, envelope: dict[str, object]) -> tuple[bytes, bytes]:
        try:
            encodedNonce = envelope["nonce"]
            encodedCiphertext = envelope["ciphertext"]
            if not isinstance(encodedNonce, str) or not isinstance(
                encodedCiphertext, str
            ):
                raise TypeError("nonce and ciphertext must be base64 text")
            maxEncodedBytes = ((self._maxDecryptedRecordBytes + 18) // 3) * 4
            if len(encodedCiphertext) > maxEncodedBytes:
                raise JournalFormatError("decrypted journal record limit exceeded")
            nonce = base64.b64decode(encodedNonce, validate=True)
            ciphertext = base64.b64decode(encodedCiphertext, validate=True)
            if len(nonce) != _NONCE_BYTES:
                raise ValueError("invalid nonce length")
        except JournalFormatError:
            raise
        except (KeyError, TypeError, ValueError, binascii.Error) as error:
            raise JournalFormatError("journal envelope is malformed") from error
        return nonce, ciphertext

    def _openSealed(
        self,
        envelope: dict[str, object],
        key: bytes,
        associatedData: bytes,
        failureMessage: str,
    ) -> dict[str, object]:
        nonce, ciphertext = self._decodeCipher(envelope)
        try:
            plaintext = AESGCM(key).decrypt(nonce, ciphertext, associatedData)
            if len(plaintext) > self._maxDecryptedRecordBytes:
                raise JournalFormatError("decrypted journal record limit exceeded")
            record = json.loads(plaintext)
        except JournalFormatError:
            raise
        except InvalidTag as error:
            raise JournalAuthenticationError(failureMessage) from error
        except (TypeError, ValueError) as error:
            raise JournalFormatError("journal envelope is malformed") from error
        if not isinstance(record, dict):
            raise JournalFormatError("journal record must be an object")
        return record

    def _decryptLegacy(
        self, envelope: dict[str, object], key: bytes
    ) -> dict[str, object]:
        return self._openSealed(
            envelope,
            key,
            self._legacyAssociatedData(),
            "journal record authentication failed",
        )

    def _decryptSequenced(
        self,
        envelope: dict[str, object],
        key: bytes,
        *,
        journalId: str,
        keyId: str,
        seq: int,
        count: int,
        prev: str,
    ) -> dict[str, object]:
        return self._openSealed(
            envelope,
            key,
            self._sequencedAssociatedData(
                journalId=journalId, keyId=keyId, seq=seq, count=count, prev=prev
            ),
            f"journal record at line {seq + 1} does not authenticate against its "
            "position, predecessor, and journal identity; the file may have "
            "suffered line deletion, reordering, truncation, or splicing",
        )

    @staticmethod
    def _legacyAssociatedData() -> bytes:
        return json.dumps(
            {"format": _ENVELOPE_FORMAT, "version": _ENVELOPE_VERSION_LEGACY},
            separators=(",", ":"),
            sort_keys=True,
        ).encode("ascii")

    @staticmethod
    def _sequencedAssociatedData(
        *, journalId: str, keyId: str, seq: int, count: int, prev: str
    ) -> bytes:
        return json.dumps(
            {
                "count": count,
                "format": _ENVELOPE_FORMAT,
                "journalId": journalId,
                "keyId": keyId,
                "prev": prev,
                "seq": seq,
                "version": _ENVELOPE_VERSION,
            },
            separators=(",", ":"),
            sort_keys=True,
        ).encode("ascii")

    def _readJournal(
        self,
        parentDescriptor: int,
        *,
        primaryKey: bytes | None = None,
        verifyHead: bool = True,
    ) -> _JournalContent:
        return self._parseJournal(
            self._readEnvelopeLines(parentDescriptor),
            primaryKey=primaryKey,
            verifyHead=verifyHead,
        )

    def _parseJournal(
        self,
        payloads: list[bytes],
        *,
        primaryKey: bytes | None = None,
        verifyHead: bool = True,
    ) -> _JournalContent:
        if not payloads:
            raise JournalFormatError(
                "journal file exists but holds no records; the file may have "
                "been truncated"
            )
        envelopes = [self._parseEnvelope(payload) for payload in payloads]
        versions = {envelope.get("version") for envelope in envelopes}
        if len(versions) > 1:
            raise JournalAuthenticationError(
                "journal mixes envelope versions; lines may have been spliced "
                "in from another file"
            )
        self._requireRecordCount(len(envelopes))
        if versions == {_ENVELOPE_VERSION_LEGACY}:
            return self._readLegacyJournal(envelopes, primaryKey, verifyHead)
        if versions != {_ENVELOPE_VERSION}:
            raise JournalFormatError("journal envelope version is unsupported")
        key = primaryKey if primaryKey is not None else self._getKey()
        content = self._readSequencedJournal(payloads, envelopes, key)
        if verifyHead and self._headStorePath is not None:
            self._verifyAgainstHead(content, key)
        return content

    def _readLegacyJournal(
        self,
        envelopes: list[dict[str, object]],
        primaryKey: bytes | None,
        verifyHead: bool,
    ) -> _JournalContent:
        if not self._allowLegacyEnvelopes:
            raise JournalAuthenticationError(
                "journal holds legacy envelopes without keyId or order binding "
                "and legacy mode is disabled; migrate the journal before "
                "reading it"
            )
        if verifyHead and self._headStorePath is not None:
            head = self._readHeadFile(
                primaryKey if primaryKey is not None else self._getKey()
            )
            if head is not None and head.get("committed") is not None:
                raise JournalAuthenticationError(
                    "journal holds legacy envelopes but its head store records "
                    "a committed version-2 state; the file may have been "
                    "replaced with a pre-upgrade copy"
                )
        legacyKey = self._getLegacyKey()
        records = [self._decryptLegacy(envelope, legacyKey) for envelope in envelopes]
        return _JournalContent(
            records=records, journalId=None, legacy=True, lastLineSha256=None
        )

    def _readSequencedJournal(
        self,
        payloads: list[bytes],
        envelopes: list[dict[str, object]],
        key: bytes,
    ) -> _JournalContent:
        journalId = envelopes[0].get("journalId")
        keyId = envelopes[0].get("keyId")
        if not isinstance(journalId, str) or not _JOURNAL_ID_PATTERN.fullmatch(
            journalId
        ):
            raise JournalFormatError("journal envelope journalId is malformed")
        if not isinstance(keyId, str) or not _KEY_ID_PATTERN.fullmatch(keyId):
            raise JournalFormatError("journal envelope keyId is malformed")
        for envelope in envelopes[1:]:
            if envelope.get("journalId") != journalId or envelope.get("keyId") != keyId:
                raise JournalAuthenticationError(
                    "journal lines disagree on journal identity or keyId; a "
                    "line may have been spliced in from another journal"
                )
        if keyId != self._primaryKeyId:
            raise JournalAuthenticationError(
                f"journal envelopes carry keyId '{keyId}' but this journal is "
                f"configured for keyId '{self._primaryKeyId}'; refusing to "
                "decrypt across purposes"
            )
        count = len(envelopes)
        records: list[dict[str, object]] = []
        prev = _CHAIN_SENTINEL
        for index, (payload, envelope) in enumerate(
            zip(payloads, envelopes, strict=True)
        ):
            records.append(
                self._decryptSequenced(
                    envelope,
                    key,
                    journalId=journalId,
                    keyId=keyId,
                    seq=index,
                    count=count,
                    prev=prev,
                )
            )
            prev = hashlib.sha256(payload).hexdigest()
        return _JournalContent(
            records=records, journalId=journalId, legacy=False, lastLineSha256=prev
        )

    def _requireRecordCount(self, count: int) -> None:
        if count > self._maxRecordCount:
            raise JournalFormatError("journal record count limit exceeded")

    @staticmethod
    def _headState(content: _JournalContent) -> dict[str, object]:
        return {
            "count": len(content.records),
            "lastLineSha256": content.lastLineSha256,
        }

    @classmethod
    def _priorHeadState(cls, content: _JournalContent) -> dict[str, object] | None:
        """The current journal's head state, or None for legacy or fresh files."""
        if content.legacy or content.lastLineSha256 is None:
            return None
        return cls._headState(content)

    def _headPayload(
        self,
        *,
        journalId: str | None,
        committed: dict[str, object] | None,
        intent: dict[str, object] | None,
    ) -> dict[str, object]:
        return {
            "format": _HEAD_FORMAT,
            "version": _HEAD_VERSION,
            "keyId": self._primaryKeyId,
            "journalId": journalId,
            "committed": committed,
            "intent": intent,
            "updatedAt": datetime.now(UTC).isoformat(),
        }

    @staticmethod
    def _headMac(payload: Mapping[str, object], key: bytes) -> str:
        canonical = json.dumps(payload, separators=(",", ":"), sort_keys=True).encode(
            "utf-8"
        )
        return hmac.new(key, _HEAD_MAC_DOMAIN + canonical, hashlib.sha256).hexdigest()

    def _verifyAgainstHead(self, content: _JournalContent, key: bytes) -> None:
        head = self._readHeadFile(key)
        if head is None:
            raise JournalAuthenticationError(
                "journal head store entry is missing for a version-2 journal; "
                "the head may have been deleted to hide a rollback; verify the "
                "journal out of band, then run commitHead to re-establish it"
            )
        if head.get("journalId") != content.journalId:
            raise JournalAuthenticationError(
                "journal head store describes a different journal identity; "
                "the journal file may have been substituted"
            )
        state = self._headState(content)
        if head.get("committed") == state:
            return
        intent = head.get("intent")
        if intent is not None and intent == state:
            return
        raise JournalAuthenticationError(
            "journal content does not match its recorded head; possible "
            "rollback to an older snapshot or an unrecorded write; verify the "
            "journal out of band, then run commitHead to re-establish the head"
        )

    def _requireAbsentJournalAllowedByHead(self, primaryKey: bytes | None) -> None:
        if self._headStorePath is None:
            return
        try:
            self._headStorePath.lstat()
        except FileNotFoundError:
            return
        except OSError as error:
            raise StorageUnavailableError(
                "journal head store cannot be inspected"
            ) from error
        head = self._readHeadFile(
            primaryKey if primaryKey is not None else self._getKey()
        )
        if head is not None and head.get("committed") is not None:
            raise JournalAuthenticationError(
                "journal file is absent but its head store records a committed "
                "state; the journal may have been deleted or rolled back; "
                "restore it from backup before continuing"
            )

    def _readHeadFile(self, key: bytes) -> dict[str, object] | None:
        headPath = self._headStorePath
        if headPath is None:
            return None
        descriptor = -1
        try:
            descriptor = os.open(headPath, os.O_RDONLY | os.O_NOFOLLOW)
        except FileNotFoundError:
            return None
        except OSError as error:
            raise StorageUnavailableError(
                "journal head store cannot be opened"
            ) from error
        try:
            details = os.fstat(descriptor)
            if not stat.S_ISREG(details.st_mode):
                raise StorageUnavailableError(
                    "journal head store must be a regular file"
                )
            if details.st_size > _HEAD_MAX_BYTES:
                raise JournalAuthenticationError(
                    "journal head store exceeds its size limit; it may have "
                    "been tampered with"
                )
            raw = os.read(descriptor, _HEAD_MAX_BYTES + 1)
        except OSError as error:
            raise StorageUnavailableError("journal head store read failed") from error
        finally:
            try:
                if descriptor >= 0:
                    os.close(descriptor)
            except OSError:
                pass
        try:
            stored = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as error:
            raise JournalAuthenticationError(
                "journal head store is malformed; it may have been tampered "
                "with; verify the journal out of band, then run commitHead"
            ) from error
        if (
            not isinstance(stored, dict)
            or stored.get("format") != _HEAD_FORMAT
            or stored.get("version") != _HEAD_VERSION
            or not isinstance(stored.get("mac"), str)
        ):
            raise JournalAuthenticationError(
                "journal head store is malformed; it may have been tampered "
                "with; verify the journal out of band, then run commitHead"
            )
        payload = {name: value for name, value in stored.items() if name != "mac"}
        if not hmac.compare_digest(self._headMac(payload, key), stored["mac"]):
            raise JournalAuthenticationError(
                "journal head store failed authentication; it may have been "
                "tampered with or written under a different key; verify the "
                "journal out of band, then run commitHead"
            )
        if payload.get("keyId") != self._primaryKeyId:
            raise JournalAuthenticationError(
                "journal head store was written for a different keyId; verify "
                "the journal out of band, then run commitHead"
            )
        for name in ("committed", "intent"):
            state = payload.get(name)
            if state is None:
                continue
            count = state.get("count") if isinstance(state, dict) else None
            lineHash = state.get("lastLineSha256") if isinstance(state, dict) else None
            if (
                not isinstance(count, int)
                or isinstance(count, bool)
                or count < 1
                or not isinstance(lineHash, str)
                or not _LINE_HASH_PATTERN.fullmatch(lineHash)
            ):
                raise JournalAuthenticationError(
                    "journal head store holds an invalid state entry; verify "
                    "the journal out of band, then run commitHead"
                )
        return payload

    def _writeHeadFile(self, payload: dict[str, object], key: bytes) -> None:
        headPath = self._headStorePath
        if headPath is None:
            raise ValueError("this journal has no head store configured")
        stored = {**payload, "mac": self._headMac(payload, key)}
        encoded = (
            json.dumps(stored, separators=(",", ":"), sort_keys=True).encode("utf-8")
            + b"\n"
        )
        temporaryName = f".{headPath.name}.{uuid.uuid4().hex}.tmp"
        parentDescriptor = -1
        descriptor = -1
        try:
            headPath.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            parentDescriptor = os.open(headPath.parent, self._directoryOpenFlags())
            parentDetails = os.fstat(parentDescriptor)
            pathDetails = os.stat(headPath.parent, follow_symlinks=False)
            if not stat.S_ISDIR(parentDetails.st_mode) or (
                parentDetails.st_dev,
                parentDetails.st_ino,
            ) != (pathDetails.st_dev, pathDetails.st_ino):
                raise StorageUnavailableError(
                    "journal head store parent changed during open"
                )
            descriptor = os.open(
                temporaryName,
                os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
                0o600,
                dir_fd=parentDescriptor,
            )
            self._writeAll(descriptor, encoded)
            os.fsync(descriptor)
            os.close(descriptor)
            descriptor = -1
            os.replace(
                temporaryName,
                headPath.name,
                src_dir_fd=parentDescriptor,
                dst_dir_fd=parentDescriptor,
            )
            # A power loss after os.replace but before the directory entry is
            # durable would silently revert a returned head update; the parent
            # is therefore fsynced after every intent and commit replacement.
            self._fsyncDirectory(parentDescriptor)
        except StorageUnavailableError:
            raise
        except OSError as error:
            raise StorageUnavailableError("journal head store write failed") from error
        finally:
            try:
                if descriptor >= 0:
                    os.close(descriptor)
            except OSError:
                pass
            if parentDescriptor >= 0:
                try:
                    os.unlink(temporaryName, dir_fd=parentDescriptor)
                except (FileNotFoundError, OSError):
                    pass
                try:
                    os.close(parentDescriptor)
                except OSError:
                    pass

    @staticmethod
    def _parseEnvelope(payload: bytes) -> dict[str, object]:
        try:
            envelope = json.loads(payload.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as error:
            raise JournalFormatError("journal envelope is malformed") from error
        if not isinstance(envelope, dict):
            raise JournalFormatError("journal envelope must be an object")
        if envelope.get("format") != _ENVELOPE_FORMAT:
            raise JournalFormatError("journal envelope version is unsupported")
        return envelope

    def _readEnvelopeLines(self, parentDescriptor: int) -> list[bytes]:
        return self._splitEnvelopeLines(self._readJournalBytes(parentDescriptor))

    def _readJournalBytes(self, parentDescriptor: int) -> bytes:
        """Read the journal file's exact bytes through one validated open."""
        flags = os.O_RDONLY | os.O_NOFOLLOW
        descriptor = -1
        try:
            descriptor = os.open(self._path.name, flags, dir_fd=parentDescriptor)
            details = os.fstat(descriptor)
            if not stat.S_ISREG(details.st_mode) or details.st_nlink != 1:
                raise StorageUnavailableError("journal must be a regular file")
            if details.st_size > self._maxJournalBytes:
                raise JournalFormatError("journal byte limit exceeded")
            pathDetails = os.stat(
                self._path.name,
                dir_fd=parentDescriptor,
                follow_symlinks=False,
            )
            if (details.st_dev, details.st_ino) != (
                pathDetails.st_dev,
                pathDetails.st_ino,
            ):
                raise StorageUnavailableError("journal path changed during open")
            chunks: list[bytes] = []
            totalBytes = 0
            while True:
                chunk = os.read(descriptor, 64 * 1024)
                if not chunk:
                    break
                totalBytes += len(chunk)
                if totalBytes > self._maxJournalBytes:
                    raise JournalFormatError("journal byte limit exceeded")
                chunks.append(chunk)
        except OSError as error:
            raise StorageUnavailableError("journal storage is unavailable") from error
        finally:
            try:
                if descriptor >= 0:
                    os.close(descriptor)
            except OSError:
                pass
        return b"".join(chunks)

    def _splitEnvelopeLines(self, raw: bytes) -> list[bytes]:
        payloads: list[bytes] = []
        for line in raw.splitlines(keepends=True):
            if len(line) > self._maxLineBytes:
                raise JournalFormatError("journal line limit exceeded")
            complete = line.endswith(b"\n")
            payload = line[:-1] if complete else line
            if payload.endswith(b"\r"):
                payload = payload[:-1]
            if not complete or not payload.strip():
                raise JournalFormatError("journal envelope is malformed")
            payloads.append(payload)
        return payloads

    def _journalExists(self, parentDescriptor: int) -> bool:
        try:
            details = os.stat(
                self._path.name,
                dir_fd=parentDescriptor,
                follow_symlinks=False,
            )
        except FileNotFoundError:
            return False
        except OSError as error:
            raise StorageUnavailableError("journal cannot be inspected") from error
        if stat.S_ISLNK(details.st_mode) or not stat.S_ISREG(details.st_mode):
            raise StorageUnavailableError("journal path must be a regular file")
        return True

    @staticmethod
    def _isLive(records: list[dict[str, object]], recordId: str) -> bool:
        live = False
        for record in records:
            if record.get("journalEvent") == "tombstone":
                if record.get("targetRecordId") == recordId:
                    live = False
            elif record.get("recordId") == recordId:
                live = True
        return live

    def _committedStateForRewrite(
        self,
        existingHead: dict[str, object] | None,
        priorState: dict[str, object] | None,
    ) -> dict[str, object] | None:
        """Choose the committed state to carry into the next intent write.

        When the current journal matches the head's pending intent (a prior
        write was interrupted between its journal replacement and its head
        commit), that intent is promoted to committed here, BEFORE the next
        intent replaces it. Without the promotion a second interruption would
        leave the journal matching neither head entry and strand it.
        """
        committed = existingHead.get("committed") if existingHead is not None else None
        if priorState is None or committed == priorState:
            return committed
        intent = existingHead.get("intent") if existingHead is not None else None
        if intent == priorState:
            return priorState
        raise JournalAuthenticationError(
            "journal content matches neither the committed nor the intent "
            "entry of its head store; refusing to write a new intent over an "
            "unexplained state"
        )

    def _rewrite(
        self,
        records: list[dict[str, object]],
        key: bytes,
        parentDescriptor: int,
        *,
        journalId: str,
        priorState: dict[str, object] | None,
    ) -> dict[str, object]:
        if len(records) > self._maxRecordCount:
            raise JournalFormatError("journal record count limit exceeded")
        if not isinstance(journalId, str) or not _JOURNAL_ID_PATTERN.fullmatch(
            journalId
        ):
            raise ValueError("journalId must be a UUID string")
        temporaryName: str | None = None
        descriptor = -1
        totalBytes = 0
        try:
            descriptor, temporaryName = self._createTemporary(parentDescriptor)
            self._hardenDescriptorMode(descriptor)
            prev = _CHAIN_SENTINEL
            for index, record in enumerate(records):
                envelope = self._encrypt(
                    record,
                    key,
                    journalId=journalId,
                    seq=index,
                    count=len(records),
                    prev=prev,
                )
                payload = json.dumps(
                    envelope, separators=(",", ":"), sort_keys=True
                ).encode("utf-8")
                prev = hashlib.sha256(payload).hexdigest()
                line = payload + b"\n"
                if len(line) > self._maxLineBytes:
                    raise JournalFormatError("journal line limit exceeded")
                totalBytes += len(line)
                if totalBytes > self._maxJournalBytes:
                    raise JournalFormatError("journal byte limit exceeded")
                self._writeAll(descriptor, line)
            os.fsync(descriptor)
            os.close(descriptor)
            descriptor = -1
            # The head is written twice around the atomic journal replace:
            # first as an intent naming the state about to land, then as the
            # committed state. A crash between the two leaves the journal
            # matching exactly one of the head's entries, which the reader
            # accepts; any state matching neither fails closed. When the
            # current journal still matches an outstanding intent from an
            # interrupted commit, that intent is promoted to committed before
            # the new intent overwrites it; repeated interruptions therefore
            # never leave the journal without a matching head entry.
            newState: dict[str, object] = {
                "count": len(records),
                "lastLineSha256": prev,
            }
            if self._headStorePath is not None:
                existingHead = self._readHeadFile(key)
                self._writeHeadFile(
                    self._headPayload(
                        journalId=journalId,
                        committed=self._committedStateForRewrite(
                            existingHead, priorState
                        ),
                        intent=newState,
                    ),
                    key,
                )
            os.replace(
                temporaryName,
                self._path.name,
                src_dir_fd=parentDescriptor,
                dst_dir_fd=parentDescriptor,
            )
            self._hardenJournalMode(parentDescriptor)
            self._fsyncDirectory(parentDescriptor)
            if self._headStorePath is not None:
                self._writeHeadFile(
                    self._headPayload(
                        journalId=journalId, committed=newState, intent=None
                    ),
                    key,
                )
            return newState
        except StorageUnavailableError:
            raise
        except OSError as error:
            raise StorageUnavailableError("journal rewrite failed") from error
        finally:
            try:
                if descriptor >= 0:
                    os.close(descriptor)
            except OSError:
                pass
            try:
                if temporaryName is not None:
                    os.unlink(temporaryName, dir_fd=parentDescriptor)
            except (FileNotFoundError, OSError):
                pass

    def _createTemporary(self, parentDescriptor: int) -> tuple[int, str]:
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW
        for _ in range(100):
            temporaryName = f".{self._path.name}.{uuid.uuid4().hex}.tmp"
            try:
                descriptor = os.open(
                    temporaryName,
                    flags,
                    0o600,
                    dir_fd=parentDescriptor,
                )
            except FileExistsError:
                continue
            details = os.fstat(descriptor)
            if not stat.S_ISREG(details.st_mode) or details.st_nlink != 1:
                os.close(descriptor)
                raise StorageUnavailableError(
                    "temporary journal must be a regular file"
                )
            return descriptor, temporaryName
        raise StorageUnavailableError("temporary journal name is unavailable")

    @staticmethod
    def _writeAll(descriptor: int, data: bytes) -> None:
        offset = 0
        while offset < len(data):
            written = os.write(descriptor, data[offset:])
            if written <= 0:
                raise StorageUnavailableError("journal write was incomplete")
            offset += written

    @staticmethod
    def _fsyncDirectory(parentDescriptor: int) -> None:
        details = os.fstat(parentDescriptor)
        if not stat.S_ISDIR(details.st_mode):
            raise StorageUnavailableError("journal parent must be a directory")
        try:
            os.fsync(parentDescriptor)
        except OSError as error:
            unsupported = {
                errno.EINVAL,
                getattr(errno, "ENOTSUP", errno.EINVAL),
                getattr(errno, "EOPNOTSUPP", errno.EINVAL),
            }
            if error.errno not in unsupported:
                raise

    @staticmethod
    def _hardenDescriptorMode(descriptor: int) -> None:
        try:
            os.fchmod(descriptor, 0o600)
        except OSError as error:
            if error.errno not in _UNSUPPORTED_MODE_ERRNOS:
                raise StorageUnavailableError(
                    "journal mode hardening failed"
                ) from error

    def _hardenJournalMode(self, parentDescriptor: int) -> None:
        descriptor = -1
        try:
            descriptor = os.open(
                self._path.name,
                os.O_RDONLY | os.O_NOFOLLOW,
                dir_fd=parentDescriptor,
            )
            details = os.fstat(descriptor)
            if not stat.S_ISREG(details.st_mode) or details.st_nlink != 1:
                raise StorageUnavailableError("journal must be a regular file")
            self._hardenDescriptorMode(descriptor)
        finally:
            if descriptor >= 0:
                os.close(descriptor)
