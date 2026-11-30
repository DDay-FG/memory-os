"""Verify and atomically consume one-use CUDA training capabilities."""

from __future__ import annotations

import base64
import binascii
import fcntl
import hashlib
import json
import os
import re
import stat
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import MappingProxyType
from typing import Final

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

from .encryptedJournal import ADAPTER_KEY_ID

CAPABILITY_FORMAT: Final = "memoryOs.trainingJobCapability"
CAPABILITY_VERSION: Final = 1
CAPABILITY_PURPOSE: Final = "memoryOs.trainingJob.v1"
CONSUMPTION_FORMAT: Final = "memoryOs.trainingJobConsumption"
CONSUMPTION_VERSION: Final = 1
MAX_CAPABILITY_LIFETIME_SECONDS: Final = 5 * 60
CLOCK_SKEW_SECONDS: Final = 30
TRAINING_AUTHORIZATION_POLICY_PATH: Final = Path(
    "/etc/memoryOs/trainingAuthorization.json"
)
MAX_CAPABILITY_BYTES: Final = 64 * 1024
MAX_PUBLIC_KEY_BYTES: Final = 1024
MAX_POLICY_BYTES: Final = 16 * 1024
MAX_LEDGER_BYTES: Final = 32 * 1024 * 1024
MAX_LEDGER_RECORDS: Final = 100_000
_SPLITS: Final = ("train", "valid", "test")
_SHA256_PATTERN: Final = re.compile(r"[0-9a-f]{64}\Z")
_IDENTIFIER_PATTERN: Final = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:/-]{0,127}\Z")
_CAPABILITY_FIELDS: Final = frozenset(
    {
        "format",
        "version",
        "purpose",
        "capabilityId",
        "jobId",
        "splitSetSha256",
        "sourceObjectVersions",
        "modelManifestSha256",
        "commandOptionsSha256",
        "recipientKeyId",
        "queue",
        "maximumRuntimeSeconds",
        "costCeilingCents",
        "attempt",
        "issuer",
        "issuedAt",
        "expiresAt",
        "signature",
    }
)
_POLICY_FIELDS: Final = frozenset(
    {
        "format",
        "version",
        "publicKeyPath",
        "publicKeySha256",
        "issuer",
        "queue",
        "recipientKeyId",
    }
)
_CONSUMPTION_FIELDS: Final = frozenset(
    {
        "format",
        "version",
        "capabilityId",
        "capabilitySha256",
        "consumedAt",
    }
)


class TrainingJobCapabilityError(RuntimeError):
    pass


class TrainingJobCapabilityAuthenticationError(TrainingJobCapabilityError):
    pass


class TrainingJobCapabilityExpiredError(TrainingJobCapabilityError):
    pass


class TrainingJobCapabilityReplayError(TrainingJobCapabilityError):
    pass


class TrainingJobCapabilityStorageError(TrainingJobCapabilityError):
    pass


@dataclass(frozen=True, slots=True)
class TrainingJobCapabilityExpectation:
    jobId: str
    splitSetSha256: str
    sourceObjectVersions: Mapping[str, Mapping[str, str]]
    modelManifestSha256: str
    commandOptionsSha256: str
    maximumRuntimeSeconds: int
    costCeilingCents: int
    attempt: int

    def __post_init__(self) -> None:
        _checkedIdentifier(self.jobId, "job identifier")
        _checkedSha256(self.splitSetSha256, "split-set hash")
        versions = _checkedSourceObjectVersions(self.sourceObjectVersions)
        _checkedSha256(self.modelManifestSha256, "model-manifest hash")
        _checkedSha256(self.commandOptionsSha256, "command-options hash")
        _checkedInteger(
            self.maximumRuntimeSeconds,
            "maximum runtime",
            minimum=30,
            maximum=86_400,
        )
        _checkedInteger(
            self.costCeilingCents,
            "cost ceiling",
            minimum=0,
            maximum=1_000_000_000,
        )
        _checkedInteger(self.attempt, "attempt", minimum=1, maximum=1_000_000)
        object.__setattr__(self, "sourceObjectVersions", versions)


@dataclass(frozen=True, slots=True)
class _TrainingAuthorizationPolicy:
    publicKeyBytes: bytes
    issuer: str
    queue: str
    recipientKeyId: str


@dataclass(frozen=True, slots=True)
class VerifiedTrainingJobCapability:
    capabilityId: str
    jobId: str
    capabilitySha256: str
    issuedAt: str
    expiresAt: str
    _issuedAtTime: datetime
    _expiresAtTime: datetime
    _file: _ValidatedFile


@dataclass(frozen=True, slots=True)
class TrainingJobCapabilityConsumptionReceipt:
    status: str
    capabilityId: str
    capabilitySha256: str


@dataclass(frozen=True, slots=True)
class _ValidatedFile:
    path: Path
    device: int
    inode: int
    sizeBytes: int
    mtimeNs: int
    sha256: str


def _loadTrainingAuthorizationPolicy() -> _TrainingAuthorizationPolicy:
    policyBytes = _readRootControlledFile(
        TRAINING_AUTHORIZATION_POLICY_PATH, MAX_POLICY_BYTES
    )
    decoded = _decodeJson(policyBytes, "training authorization policy")
    if not isinstance(decoded, dict) or set(decoded) != _POLICY_FIELDS:
        raise TrainingJobCapabilityError(
            "training authorization policy schema is invalid"
        )
    if (
        decoded.get("format") != "memoryOs.trainingAuthorizationPolicy"
        or decoded.get("version") != 1
    ):
        raise TrainingJobCapabilityError(
            "training authorization policy identity is invalid"
        )
    publicKeyPathValue = decoded.get("publicKeyPath")
    if not isinstance(publicKeyPathValue, str):
        raise TrainingJobCapabilityError(
            "training authorization public-key path is invalid"
        )
    publicKeyPath = Path(publicKeyPathValue)
    if not publicKeyPath.is_absolute():
        raise TrainingJobCapabilityError(
            "training authorization public-key path is invalid"
        )
    publicKeySha256 = _checkedSha256(
        decoded.get("publicKeySha256"),
        "training authorization public-key hash",
        authentication=True,
    )
    issuer = _checkedIdentifier(decoded.get("issuer"), "issuer")
    queue = _checkedIdentifier(decoded.get("queue"), "queue")
    recipientKeyId = _checkedIdentifier(
        decoded.get("recipientKeyId"), "recipient key identifier"
    )
    if recipientKeyId != ADAPTER_KEY_ID:
        raise TrainingJobCapabilityError(
            "training authorization recipient key is invalid"
        )
    encodedPublicKey = _readRootControlledFile(publicKeyPath, MAX_PUBLIC_KEY_BYTES)
    try:
        publicKeyBytes = base64.b64decode(encodedPublicKey.strip(), validate=True)
    except (binascii.Error, ValueError) as error:
        raise TrainingJobCapabilityAuthenticationError(
            "training authorization public key is invalid"
        ) from error
    if (
        len(publicKeyBytes) != 32
        or hashlib.sha256(publicKeyBytes).hexdigest() != publicKeySha256
    ):
        raise TrainingJobCapabilityAuthenticationError(
            "training authorization public key does not match its pin"
        )
    return _TrainingAuthorizationPolicy(
        publicKeyBytes=publicKeyBytes,
        issuer=issuer,
        queue=queue,
        recipientKeyId=recipientKeyId,
    )


def _readRootControlledFile(path: Path, maxBytes: int) -> bytes:
    if not path.is_absolute():
        raise TrainingJobCapabilityStorageError("training authorization path is unsafe")
    descriptor = -1
    try:
        _requireRootControlledParents(path.parent)
        if path.is_symlink():
            raise TrainingJobCapabilityStorageError(
                "training authorization path is unsafe"
            )
        descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
        before = os.fstat(descriptor)
        if (
            not stat.S_ISREG(before.st_mode)
            or before.st_nlink != 1
            or before.st_uid != 0
            or stat.S_IMODE(before.st_mode) & 0o022
            or not 0 < before.st_size <= maxBytes
        ):
            raise TrainingJobCapabilityStorageError(
                "training authorization file is unsafe"
            )
        payload = _readDescriptor(descriptor, maxBytes)
        after = os.fstat(descriptor)
        if (
            _fileIdentity(before) != _fileIdentity(after)
            or len(payload) != after.st_size
        ):
            raise TrainingJobCapabilityStorageError(
                "training authorization file changed while read"
            )
        return payload
    except TrainingJobCapabilityError:
        raise
    except OSError as error:
        raise TrainingJobCapabilityStorageError(
            "training authorization file cannot be read"
        ) from error
    finally:
        if descriptor >= 0:
            os.close(descriptor)


def verifyTrainingJobCapability(
    capabilityPath: Path | str,
    expectation: TrainingJobCapabilityExpectation,
) -> VerifiedTrainingJobCapability:
    """Verify one capability without changing it or the consumption ledger."""
    if not isinstance(expectation, TrainingJobCapabilityExpectation):
        raise TypeError("expectation must be a TrainingJobCapabilityExpectation")
    checkedNow = _utcNow()
    policy = _loadTrainingAuthorizationPolicy()
    capabilityFile, capabilityBytes = _readOwnerOnlyFile(
        Path(capabilityPath), MAX_CAPABILITY_BYTES, allowEmpty=False
    )

    envelope = _decodeJson(capabilityBytes, "training capability")
    if not isinstance(envelope, dict) or set(envelope) != _CAPABILITY_FIELDS:
        raise TrainingJobCapabilityError("training capability schema is invalid")
    if (
        envelope.get("format") != CAPABILITY_FORMAT
        or envelope.get("version") != CAPABILITY_VERSION
        or envelope.get("purpose") != CAPABILITY_PURPOSE
    ):
        raise TrainingJobCapabilityError("training capability purpose is invalid")

    capabilityId = _checkedIdentifier(
        envelope.get("capabilityId"), "capability identifier"
    )
    jobId = _checkedIdentifier(envelope.get("jobId"), "job identifier")
    splitSetSha256 = _checkedSha256(envelope.get("splitSetSha256"), "split-set hash")
    sourceObjectVersions = _checkedSourceObjectVersions(
        envelope.get("sourceObjectVersions")
    )
    modelManifestSha256 = _checkedSha256(
        envelope.get("modelManifestSha256"), "model-manifest hash"
    )
    commandOptionsSha256 = _checkedSha256(
        envelope.get("commandOptionsSha256"), "command-options hash"
    )
    recipientKeyId = _checkedIdentifier(
        envelope.get("recipientKeyId"), "recipient key identifier"
    )
    queue = _checkedIdentifier(envelope.get("queue"), "queue")
    maximumRuntimeSeconds = _checkedInteger(
        envelope.get("maximumRuntimeSeconds"),
        "maximum runtime",
        minimum=30,
        maximum=86_400,
    )
    costCeilingCents = _checkedInteger(
        envelope.get("costCeilingCents"),
        "cost ceiling",
        minimum=0,
        maximum=1_000_000_000,
    )
    attempt = _checkedInteger(
        envelope.get("attempt"), "attempt", minimum=1, maximum=1_000_000
    )
    issuer = _checkedIdentifier(envelope.get("issuer"), "issuer")
    issuedAtText = _checkedTimestampText(envelope.get("issuedAt"), "issued time")
    expiresAtText = _checkedTimestampText(envelope.get("expiresAt"), "expiry time")
    issuedAt = _parseTimestamp(issuedAtText)
    expiresAt = _parseTimestamp(expiresAtText)
    signature = _checkedSignature(envelope.get("signature"))

    unsigned = dict(envelope)
    del unsigned["signature"]
    try:
        Ed25519PublicKey.from_public_bytes(policy.publicKeyBytes).verify(
            signature, _canonicalBytes(unsigned)
        )
    except (InvalidSignature, ValueError) as error:
        raise TrainingJobCapabilityAuthenticationError(
            "training capability signature is invalid"
        ) from error

    _requireActiveTimeWindow(issuedAt, expiresAt, checkedNow)

    if (
        jobId != expectation.jobId
        or splitSetSha256 != expectation.splitSetSha256
        or sourceObjectVersions != expectation.sourceObjectVersions
        or modelManifestSha256 != expectation.modelManifestSha256
        or commandOptionsSha256 != expectation.commandOptionsSha256
        or recipientKeyId != policy.recipientKeyId
        or queue != policy.queue
        or maximumRuntimeSeconds != expectation.maximumRuntimeSeconds
        or costCeilingCents != expectation.costCeilingCents
        or attempt != expectation.attempt
        or issuer != policy.issuer
    ):
        raise TrainingJobCapabilityError(
            "training capability fields do not match the requested job"
        )

    return VerifiedTrainingJobCapability(
        capabilityId=capabilityId,
        jobId=jobId,
        capabilitySha256=capabilityFile.sha256,
        issuedAt=issuedAtText,
        expiresAt=expiresAtText,
        _issuedAtTime=issuedAt,
        _expiresAtTime=expiresAt,
        _file=capabilityFile,
    )


def consumeTrainingJobCapability(
    capabilityPath: Path | str,
    ledgerPath: Path | str,
    expectation: TrainingJobCapabilityExpectation,
) -> TrainingJobCapabilityConsumptionReceipt:
    """Verify, durably record, and remove one exact capability file."""
    verified = verifyTrainingJobCapability(capabilityPath, expectation)
    _recordConsumption(Path(ledgerPath), verified)
    _deleteValidatedCapabilityFile(verified._file)
    return TrainingJobCapabilityConsumptionReceipt(
        status="consumed",
        capabilityId=verified.capabilityId,
        capabilitySha256=verified.capabilitySha256,
    )


def _recordConsumption(
    ledgerPath: Path,
    verified: VerifiedTrainingJobCapability,
) -> None:
    if not ledgerPath.is_absolute() or ledgerPath.is_symlink():
        raise TrainingJobCapabilityStorageError(
            "training capability ledger path is unsafe"
        )
    _requireNoSymlinkComponents(ledgerPath.parent)
    parent = _ownerOnlyDirectory(ledgerPath.parent)
    parentDescriptor = -1
    ledgerDescriptor = -1
    created = False
    try:
        parentDescriptor = os.open(parent, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        ledgerDescriptor, created = _openLedger(parentDescriptor, ledgerPath.name)
        fcntl.flock(ledgerDescriptor, fcntl.LOCK_EX)
        details = os.fstat(ledgerDescriptor)
        if (
            not stat.S_ISREG(details.st_mode)
            or details.st_nlink != 1
            or details.st_uid != os.getuid()
            or stat.S_IMODE(details.st_mode) & 0o077
            or details.st_size > MAX_LEDGER_BYTES
        ):
            raise TrainingJobCapabilityStorageError(
                "training capability ledger is unsafe"
            )
        if created:
            os.fchmod(ledgerDescriptor, 0o600)
            os.fsync(parentDescriptor)
        existingBytes = _readDescriptor(ledgerDescriptor, MAX_LEDGER_BYTES)
        records = _validatedLedgerRecords(existingBytes)
        if any(
            record["capabilityId"] == verified.capabilityId
            or record["capabilitySha256"] == verified.capabilitySha256
            for record in records
        ):
            raise TrainingJobCapabilityReplayError(
                "training capability has already been consumed"
            )
        consumedAt = _utcNow()
        _requireActiveTimeWindow(
            verified._issuedAtTime,
            verified._expiresAtTime,
            consumedAt,
        )
        record = {
            "format": CONSUMPTION_FORMAT,
            "version": CONSUMPTION_VERSION,
            "capabilityId": verified.capabilityId,
            "capabilitySha256": verified.capabilitySha256,
            "consumedAt": _formatTimestamp(consumedAt),
        }
        encoded = _canonicalBytes(record) + b"\n"
        if details.st_size + len(encoded) > MAX_LEDGER_BYTES:
            raise TrainingJobCapabilityStorageError(
                "training capability ledger size exceeds limit"
            )
        _writeAll(ledgerDescriptor, encoded)
        os.fsync(ledgerDescriptor)
        os.fsync(parentDescriptor)
    except TrainingJobCapabilityError:
        raise
    except OSError as error:
        raise TrainingJobCapabilityStorageError(
            "training capability ledger update failed"
        ) from error
    finally:
        if ledgerDescriptor >= 0:
            try:
                fcntl.flock(ledgerDescriptor, fcntl.LOCK_UN)
            finally:
                os.close(ledgerDescriptor)
        if parentDescriptor >= 0:
            os.close(parentDescriptor)


def _openLedger(parentDescriptor: int, name: str) -> tuple[int, bool]:
    flags = os.O_RDWR | os.O_APPEND | os.O_NOFOLLOW
    try:
        return os.open(name, flags, dir_fd=parentDescriptor), False
    except FileNotFoundError:
        try:
            return (
                os.open(
                    name,
                    flags | os.O_CREAT | os.O_EXCL,
                    0o600,
                    dir_fd=parentDescriptor,
                ),
                True,
            )
        except FileExistsError:
            return os.open(name, flags, dir_fd=parentDescriptor), False


def _deleteValidatedCapabilityFile(validated: _ValidatedFile) -> None:
    parentDescriptor = -1
    try:
        parentDescriptor = os.open(
            validated.path.parent,
            os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW,
        )
        details = os.stat(
            validated.path.name,
            dir_fd=parentDescriptor,
            follow_symlinks=False,
        )
        if (
            not stat.S_ISREG(details.st_mode)
            or details.st_nlink != 1
            or _fileIdentity(details)
            != (
                validated.device,
                validated.inode,
                validated.sizeBytes,
                validated.mtimeNs,
            )
        ):
            raise TrainingJobCapabilityStorageError(
                "training capability cleanup target changed"
            )
        os.unlink(validated.path.name, dir_fd=parentDescriptor)
        os.fsync(parentDescriptor)
    except TrainingJobCapabilityError:
        raise
    except OSError as error:
        raise TrainingJobCapabilityStorageError(
            "training capability file removal failed"
        ) from error
    finally:
        if parentDescriptor >= 0:
            os.close(parentDescriptor)


def _readOwnerOnlyFile(
    path: Path, maxBytes: int, *, allowEmpty: bool
) -> tuple[_ValidatedFile, bytes]:
    if not path.is_absolute():
        raise TrainingJobCapabilityStorageError("training capability path is unsafe")
    descriptor = -1
    try:
        if path.is_symlink():
            raise TrainingJobCapabilityStorageError(
                "training capability path is unsafe"
            )
        _requireNoSymlinkComponents(path.parent)
        resolved = path.resolve(strict=True)
        _ownerOnlyDirectory(resolved.parent)
        descriptor = os.open(resolved, os.O_RDONLY | os.O_NOFOLLOW)
        before = os.fstat(descriptor)
        minimum = 0 if allowEmpty else 1
        if (
            not stat.S_ISREG(before.st_mode)
            or before.st_nlink != 1
            or before.st_uid != os.getuid()
            or stat.S_IMODE(before.st_mode) & 0o077
            or not minimum <= before.st_size <= maxBytes
        ):
            raise TrainingJobCapabilityStorageError(
                "training capability file is unsafe"
            )
        payload = _readDescriptor(descriptor, maxBytes)
        after = os.fstat(descriptor)
        if (
            _fileIdentity(before) != _fileIdentity(after)
            or len(payload) != after.st_size
        ):
            raise TrainingJobCapabilityStorageError(
                "training capability file changed while read"
            )
        digest = hashlib.sha256(payload).hexdigest()
        return (
            _ValidatedFile(
                path=resolved,
                device=after.st_dev,
                inode=after.st_ino,
                sizeBytes=after.st_size,
                mtimeNs=after.st_mtime_ns,
                sha256=digest,
            ),
            payload,
        )
    except TrainingJobCapabilityError:
        raise
    except OSError as error:
        raise TrainingJobCapabilityStorageError(
            "training capability file cannot be read"
        ) from error
    finally:
        if descriptor >= 0:
            os.close(descriptor)


def _ownerOnlyDirectory(path: Path) -> Path:
    try:
        _requireNoSymlinkComponents(path)
        resolved = path.resolve(strict=True)
        details = resolved.lstat()
        if (
            not stat.S_ISDIR(details.st_mode)
            or stat.S_ISLNK(details.st_mode)
            or details.st_uid != os.getuid()
            or stat.S_IMODE(details.st_mode) & 0o077
        ):
            raise TrainingJobCapabilityStorageError(
                "training capability directory is unsafe"
            )
        return resolved
    except TrainingJobCapabilityError:
        raise
    except OSError as error:
        raise TrainingJobCapabilityStorageError(
            "training capability directory cannot be inspected"
        ) from error


def _requireNoSymlinkComponents(path: Path) -> None:
    if not path.is_absolute():
        raise TrainingJobCapabilityStorageError("training capability path is unsafe")
    candidate = Path("/")
    try:
        for part in path.parts[1:]:
            candidate /= part
            if stat.S_ISLNK(candidate.lstat().st_mode):
                raise TrainingJobCapabilityStorageError(
                    "training capability path contains a link"
                )
    except TrainingJobCapabilityError:
        raise
    except OSError as error:
        raise TrainingJobCapabilityStorageError(
            "training capability path cannot be inspected"
        ) from error


def _requireRootControlledParents(path: Path) -> None:
    if not path.is_absolute():
        raise TrainingJobCapabilityStorageError("training authorization path is unsafe")
    candidate = Path("/")
    try:
        for part in (None, *path.parts[1:]):
            if part is not None:
                candidate /= part
            details = candidate.lstat()
            if (
                stat.S_ISLNK(details.st_mode)
                or not stat.S_ISDIR(details.st_mode)
                or details.st_uid != 0
                or stat.S_IMODE(details.st_mode) & 0o022
            ):
                raise TrainingJobCapabilityStorageError(
                    "training authorization parent directory is unsafe"
                )
    except TrainingJobCapabilityError:
        raise
    except OSError as error:
        raise TrainingJobCapabilityStorageError(
            "training authorization parent directory cannot be inspected"
        ) from error


def _validatedLedgerRecords(payload: bytes) -> list[dict[str, object]]:
    if not payload:
        return []
    lines = payload.splitlines()
    if len(lines) > MAX_LEDGER_RECORDS or any(not line for line in lines):
        raise TrainingJobCapabilityStorageError("training capability ledger is invalid")
    records: list[dict[str, object]] = []
    seenIds: set[str] = set()
    seenDigests: set[str] = set()
    for line in lines:
        decoded = _decodeJson(line, "training capability ledger")
        if not isinstance(decoded, dict) or set(decoded) != _CONSUMPTION_FIELDS:
            raise TrainingJobCapabilityStorageError(
                "training capability ledger is invalid"
            )
        if (
            decoded.get("format") != CONSUMPTION_FORMAT
            or decoded.get("version") != CONSUMPTION_VERSION
        ):
            raise TrainingJobCapabilityStorageError(
                "training capability ledger is invalid"
            )
        capabilityId = _checkedIdentifier(
            decoded.get("capabilityId"), "capability identifier"
        )
        capabilitySha256 = _checkedSha256(
            decoded.get("capabilitySha256"), "capability hash"
        )
        consumedAt = _checkedTimestampText(decoded.get("consumedAt"), "consumed time")
        _parseTimestamp(consumedAt)
        if capabilityId in seenIds or capabilitySha256 in seenDigests:
            raise TrainingJobCapabilityStorageError(
                "training capability ledger is invalid"
            )
        seenIds.add(capabilityId)
        seenDigests.add(capabilitySha256)
        records.append(decoded)
    return records


def _checkedSourceObjectVersions(
    value: object,
) -> Mapping[str, Mapping[str, str]]:
    if not isinstance(value, Mapping) or set(value) != set(_SPLITS):
        raise TrainingJobCapabilityError("source object versions are invalid")
    result: dict[str, Mapping[str, str]] = {}
    for split in _SPLITS:
        entry = value[split]
        if not isinstance(entry, Mapping) or set(entry) != {"objectKey", "versionId"}:
            raise TrainingJobCapabilityError("source object versions are invalid")
        objectKey = _checkedText(entry["objectKey"], "source object key", maximum=1024)
        versionId = _checkedText(entry["versionId"], "source version", maximum=512)
        result[split] = MappingProxyType(
            {"objectKey": objectKey, "versionId": versionId}
        )
    return MappingProxyType(result)


def _checkedIdentifier(value: object, field: str) -> str:
    if not isinstance(value, str) or not _IDENTIFIER_PATTERN.fullmatch(value):
        raise TrainingJobCapabilityError(f"{field} is invalid")
    return value


def _checkedText(value: object, field: str, *, maximum: int) -> str:
    if (
        not isinstance(value, str)
        or not value
        or len(value.encode("utf-8")) > maximum
        or any(ord(character) < 32 for character in value)
    ):
        raise TrainingJobCapabilityError(f"{field} is invalid")
    return value


def _checkedSha256(value: object, field: str, *, authentication: bool = False) -> str:
    if not isinstance(value, str) or not _SHA256_PATTERN.fullmatch(value):
        errorType = (
            TrainingJobCapabilityAuthenticationError
            if authentication
            else TrainingJobCapabilityError
        )
        raise errorType(f"{field} is invalid")
    return value


def _checkedInteger(value: object, field: str, *, minimum: int, maximum: int) -> int:
    if (
        not isinstance(value, int)
        or isinstance(value, bool)
        or not minimum <= value <= maximum
    ):
        raise TrainingJobCapabilityError(f"{field} is invalid")
    return value


def _checkedTimestampText(value: object, field: str) -> str:
    if not isinstance(value, str):
        raise TrainingJobCapabilityExpiredError(f"{field} is invalid")
    _parseTimestamp(value)
    return value


def _parseTimestamp(value: str) -> datetime:
    try:
        parsed = datetime.strptime(value, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=UTC)
    except (TypeError, ValueError) as error:
        raise TrainingJobCapabilityExpiredError(
            "training capability timestamp is invalid"
        ) from error
    if _formatTimestamp(parsed) != value:
        raise TrainingJobCapabilityExpiredError(
            "training capability timestamp is invalid"
        )
    return parsed


def _utcNow() -> datetime:
    return datetime.now(UTC)


def _requireActiveTimeWindow(
    issuedAt: datetime, expiresAt: datetime, checkedAt: datetime
) -> None:
    if checkedAt.tzinfo is None:
        raise RuntimeError("UTC clock returned a naive timestamp")
    now = checkedAt.astimezone(UTC)
    if (
        expiresAt <= issuedAt
        or expiresAt - issuedAt > timedelta(seconds=MAX_CAPABILITY_LIFETIME_SECONDS)
        or issuedAt > now + timedelta(seconds=CLOCK_SKEW_SECONDS)
        or now >= expiresAt
    ):
        raise TrainingJobCapabilityExpiredError(
            "training capability time window is invalid"
        )


def _formatTimestamp(value: datetime) -> str:
    return value.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _checkedSignature(value: object) -> bytes:
    if not isinstance(value, str) or len(value) > 128:
        raise TrainingJobCapabilityAuthenticationError(
            "training capability signature is invalid"
        )
    try:
        signature = base64.b64decode(value, validate=True)
    except (binascii.Error, ValueError) as error:
        raise TrainingJobCapabilityAuthenticationError(
            "training capability signature is invalid"
        ) from error
    if len(signature) != 64:
        raise TrainingJobCapabilityAuthenticationError(
            "training capability signature is invalid"
        )
    return signature


def _decodeJson(payload: bytes, label: str) -> object:
    def rejectDuplicates(pairs: list[tuple[str, object]]) -> dict[str, object]:
        result: dict[str, object] = {}
        for key, value in pairs:
            if key in result:
                raise TrainingJobCapabilityError(f"{label} has duplicate fields")
            result[key] = value
        return result

    try:
        return json.loads(payload.decode("utf-8"), object_pairs_hook=rejectDuplicates)
    except TrainingJobCapabilityError:
        raise
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise TrainingJobCapabilityError(f"{label} is malformed") from error


def _canonicalBytes(value: object) -> bytes:
    try:
        return json.dumps(
            value,
            ensure_ascii=False,
            separators=(",", ":"),
            sort_keys=True,
        ).encode("utf-8")
    except (TypeError, ValueError) as error:
        raise TrainingJobCapabilityError(
            "training capability is not canonicalizable"
        ) from error


def _readDescriptor(descriptor: int, maxBytes: int) -> bytes:
    os.lseek(descriptor, 0, os.SEEK_SET)
    chunks: list[bytes] = []
    total = 0
    while True:
        chunk = os.read(descriptor, min(1024 * 1024, maxBytes + 1 - total))
        if not chunk:
            break
        chunks.append(chunk)
        total += len(chunk)
        if total > maxBytes:
            raise TrainingJobCapabilityStorageError(
                "training capability file size exceeds limit"
            )
    return b"".join(chunks)


def _writeAll(descriptor: int, payload: bytes) -> None:
    offset = 0
    while offset < len(payload):
        written = os.write(descriptor, payload[offset:])
        if written <= 0:
            raise TrainingJobCapabilityStorageError(
                "training capability ledger write made no progress"
            )
        offset += written


def _fileIdentity(details: os.stat_result) -> tuple[int, int, int, int]:
    return (details.st_dev, details.st_ino, details.st_size, details.st_mtime_ns)


__all__ = [
    "CAPABILITY_FORMAT",
    "CAPABILITY_PURPOSE",
    "CAPABILITY_VERSION",
    "CLOCK_SKEW_SECONDS",
    "MAX_CAPABILITY_LIFETIME_SECONDS",
    "TrainingJobCapabilityAuthenticationError",
    "TrainingJobCapabilityConsumptionReceipt",
    "TrainingJobCapabilityError",
    "TrainingJobCapabilityExpectation",
    "TrainingJobCapabilityExpiredError",
    "TrainingJobCapabilityReplayError",
    "TrainingJobCapabilityStorageError",
    "VerifiedTrainingJobCapability",
    "consumeTrainingJobCapability",
    "verifyTrainingJobCapability",
]
