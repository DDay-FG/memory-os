"""Hash-check an exact local model snapshot before CUDA training."""

from __future__ import annotations

import hashlib
import json
import os
import stat
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from types import MappingProxyType
from typing import Final

from .trainingRunner import TrainingInputError

MODEL_MANIFEST_FORMAT: Final = "memoryOs.trainingModelManifest"
MODEL_MANIFEST_VERSION: Final = 1
MAX_MODEL_MANIFEST_BYTES: Final = 1024 * 1024
MAX_MODEL_FILES: Final = 16_384
MAX_MODEL_FILE_BYTES: Final = 64 * 1024 * 1024 * 1024
MAX_MODEL_TOTAL_BYTES: Final = 128 * 1024 * 1024 * 1024
_MANIFEST_FIELDS: Final = frozenset(
    {
        "format",
        "version",
        "repositoryIdentifier",
        "revision",
        "licenseIdentifier",
        "architecture",
        "tokenizerHashes",
        "modelFileHashes",
        "expectedParameterCount",
        "maximumContext",
        "approvedTrainingCommand",
    }
)


class TrainingModelManifestError(TrainingInputError):
    """The selected model snapshot does not match its checked manifest."""


@dataclass(frozen=True, slots=True)
class VerifiedTrainingModelManifest:
    manifestPath: Path
    manifestSha256: str
    modelPath: Path
    repositoryIdentifier: str
    revision: str
    licenseIdentifier: str
    architecture: str
    tokenizerHashes: Mapping[str, str]
    modelFileHashes: Mapping[str, str]
    fileHashes: Mapping[str, str]
    expectedParameterCount: int
    maximumContext: int
    approvedTrainingCommand: tuple[str, ...]


def verifyTrainingModelManifest(
    manifestPath: Path | str,
    expectedManifestSha256: str,
    modelPath: Path | str,
) -> VerifiedTrainingModelManifest:
    """Verify the manifest hash, its closed schema, and each model file hash."""
    expectedHash = _checkedSha256(expectedManifestSha256, "model manifest hash")
    manifest = _absoluteRegularFile(Path(manifestPath), MAX_MODEL_MANIFEST_BYTES)
    payload, actualManifestHash = _readAndHash(manifest, MAX_MODEL_MANIFEST_BYTES)
    if actualManifestHash != expectedHash:
        raise TrainingModelManifestError("model manifest hash does not match")

    try:
        decoded = json.loads(payload.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise TrainingModelManifestError("model manifest is malformed") from error
    if not isinstance(decoded, dict) or set(decoded) != _MANIFEST_FIELDS:
        raise TrainingModelManifestError("model manifest schema is invalid")
    if (
        decoded.get("format") != MODEL_MANIFEST_FORMAT
        or decoded.get("version") != MODEL_MANIFEST_VERSION
    ):
        raise TrainingModelManifestError("model manifest identity is invalid")

    repositoryIdentifier = _checkedText(
        decoded.get("repositoryIdentifier"), "repository identifier"
    )
    revision = _checkedText(decoded.get("revision"), "revision")
    licenseIdentifier = _checkedText(
        decoded.get("licenseIdentifier"), "license identifier"
    )
    architecture = _checkedText(decoded.get("architecture"), "architecture")
    expectedParameterCount = _checkedInteger(
        decoded.get("expectedParameterCount"),
        "expected parameter count",
        minimum=1,
        maximum=10**13,
    )
    maximumContext = _checkedInteger(
        decoded.get("maximumContext"),
        "maximum context",
        minimum=128,
        maximum=10_000_000,
    )
    tokenizerHashes = _checkedFileHashes(
        decoded.get("tokenizerHashes"), "tokenizer hashes"
    )
    modelFileHashes = _checkedFileHashes(
        decoded.get("modelFileHashes"), "model file hashes"
    )
    if not tokenizerHashes or not modelFileHashes:
        raise TrainingModelManifestError("model manifest file inventory is empty")
    if set(tokenizerHashes) & set(modelFileHashes):
        raise TrainingModelManifestError("model manifest file inventory overlaps")
    fileHashes = {**tokenizerHashes, **modelFileHashes}
    if len(fileHashes) > MAX_MODEL_FILES:
        raise TrainingModelManifestError("model manifest file count exceeds limit")
    approvedTrainingCommand = _checkedCommand(decoded.get("approvedTrainingCommand"))

    model = _absoluteDirectory(Path(modelPath))
    observedPaths = _modelFilePaths(model)
    if observedPaths != set(fileHashes):
        raise TrainingModelManifestError(
            "model directory does not match manifest inventory"
        )

    totalBytes = 0
    for relativePath in sorted(fileHashes, key=lambda value: value.encode("utf-8")):
        candidate = model.joinpath(*PurePosixPath(relativePath).parts)
        payloadSize, actualHash = _hashModelFile(candidate)
        totalBytes += payloadSize
        if totalBytes > MAX_MODEL_TOTAL_BYTES:
            raise TrainingModelManifestError("model snapshot size exceeds limit")
        if actualHash != fileHashes[relativePath]:
            raise TrainingModelManifestError("model file hash does not match")

    return VerifiedTrainingModelManifest(
        manifestPath=manifest,
        manifestSha256=actualManifestHash,
        modelPath=model,
        repositoryIdentifier=repositoryIdentifier,
        revision=revision,
        licenseIdentifier=licenseIdentifier,
        architecture=architecture,
        tokenizerHashes=MappingProxyType(tokenizerHashes),
        modelFileHashes=MappingProxyType(modelFileHashes),
        fileHashes=MappingProxyType(fileHashes),
        expectedParameterCount=expectedParameterCount,
        maximumContext=maximumContext,
        approvedTrainingCommand=approvedTrainingCommand,
    )


def revalidateTrainingModelManifest(
    verified: VerifiedTrainingModelManifest,
) -> VerifiedTrainingModelManifest:
    """Repeat all checks immediately before the isolated process starts."""
    if not isinstance(verified, VerifiedTrainingModelManifest):
        raise TypeError("verified must be a VerifiedTrainingModelManifest")
    repeated = verifyTrainingModelManifest(
        verified.manifestPath,
        verified.manifestSha256,
        verified.modelPath,
    )
    if repeated != verified:
        raise TrainingModelManifestError("model manifest changed before launch")
    return repeated


def _absoluteRegularFile(path: Path, maxBytes: int) -> Path:
    try:
        if not path.is_absolute() or stat.S_ISLNK(path.lstat().st_mode):
            raise TrainingModelManifestError("model manifest path is invalid")
        resolved = path.resolve(strict=True)
        details = path.stat()
        if (
            not stat.S_ISREG(details.st_mode)
            or details.st_nlink != 1
            or not 0 < details.st_size <= maxBytes
        ):
            raise TrainingModelManifestError("model manifest file is invalid")
        return resolved
    except TrainingModelManifestError:
        raise
    except OSError as error:
        raise TrainingModelManifestError(
            "model manifest cannot be inspected"
        ) from error


def _absoluteDirectory(path: Path) -> Path:
    try:
        if not path.is_absolute() or stat.S_ISLNK(path.lstat().st_mode):
            raise TrainingModelManifestError("model path is invalid")
        resolved = path.resolve(strict=True)
        if not resolved.is_dir():
            raise TrainingModelManifestError("model path must be a directory")
        return resolved
    except TrainingModelManifestError:
        raise
    except OSError as error:
        raise TrainingModelManifestError("model path cannot be inspected") from error


def _readAndHash(path: Path, maxBytes: int) -> tuple[bytes, str]:
    descriptor = -1
    try:
        descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
        before = os.fstat(descriptor)
        if (
            not stat.S_ISREG(before.st_mode)
            or before.st_nlink != 1
            or not 0 < before.st_size <= maxBytes
        ):
            raise TrainingModelManifestError("model manifest file is invalid")
        payload = bytearray()
        digest = hashlib.sha256()
        while True:
            chunk = os.read(descriptor, min(1024 * 1024, maxBytes + 1 - len(payload)))
            if not chunk:
                break
            payload.extend(chunk)
            digest.update(chunk)
            if len(payload) > maxBytes:
                raise TrainingModelManifestError("model manifest size exceeds limit")
        after = os.fstat(descriptor)
        if _identity(before) != _identity(after) or len(payload) != after.st_size:
            raise TrainingModelManifestError("model manifest changed while checked")
        return bytes(payload), digest.hexdigest()
    except TrainingModelManifestError:
        raise
    except OSError as error:
        raise TrainingModelManifestError("model manifest cannot be read") from error
    finally:
        if descriptor >= 0:
            os.close(descriptor)


def _modelFilePaths(modelPath: Path) -> set[str]:
    result: set[str] = set()
    try:
        for currentRoot, directoryNames, fileNames in os.walk(
            modelPath, topdown=True, followlinks=False
        ):
            current = Path(currentRoot)
            for name in [*directoryNames, *fileNames]:
                candidate = current / name
                details = candidate.lstat()
                if stat.S_ISLNK(details.st_mode):
                    raise TrainingModelManifestError(
                        "model snapshot contains a symlink"
                    )
                if name in directoryNames and not stat.S_ISDIR(details.st_mode):
                    raise TrainingModelManifestError("model directory entry is invalid")
            for name in fileNames:
                candidate = current / name
                details = candidate.lstat()
                if not stat.S_ISREG(details.st_mode) or details.st_nlink != 1:
                    raise TrainingModelManifestError(
                        "model snapshot contains a non-regular file"
                    )
                relative = candidate.relative_to(modelPath).as_posix()
                result.add(relative)
                if len(result) > MAX_MODEL_FILES:
                    raise TrainingModelManifestError(
                        "model snapshot file count exceeds limit"
                    )
        return result
    except TrainingModelManifestError:
        raise
    except OSError as error:
        raise TrainingModelManifestError(
            "model snapshot cannot be inspected"
        ) from error


def _hashModelFile(path: Path) -> tuple[int, str]:
    descriptor = -1
    try:
        descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
        before = os.fstat(descriptor)
        if (
            not stat.S_ISREG(before.st_mode)
            or before.st_nlink != 1
            or not 0 < before.st_size <= MAX_MODEL_FILE_BYTES
        ):
            raise TrainingModelManifestError("model file is invalid")
        digest = hashlib.sha256()
        totalBytes = 0
        while True:
            chunk = os.read(descriptor, 1024 * 1024)
            if not chunk:
                break
            totalBytes += len(chunk)
            if totalBytes > MAX_MODEL_FILE_BYTES:
                raise TrainingModelManifestError("model file size exceeds limit")
            digest.update(chunk)
        after = os.fstat(descriptor)
        if _identity(before) != _identity(after) or totalBytes != after.st_size:
            raise TrainingModelManifestError("model file changed while checked")
        return totalBytes, digest.hexdigest()
    except TrainingModelManifestError:
        raise
    except OSError as error:
        raise TrainingModelManifestError("model file cannot be checked") from error
    finally:
        if descriptor >= 0:
            os.close(descriptor)


def _checkedFileHashes(value: object, field: str) -> dict[str, str]:
    if not isinstance(value, dict):
        raise TrainingModelManifestError(f"{field} are invalid")
    result: dict[str, str] = {}
    for rawPath, rawHash in value.items():
        if not isinstance(rawPath, str) or not _safeRelativePath(rawPath):
            raise TrainingModelManifestError(f"{field} contain an unsafe path")
        result[rawPath] = _checkedSha256(rawHash, field)
    return result


def _safeRelativePath(value: str) -> bool:
    if not value or "\\" in value or "\x00" in value:
        return False
    path = PurePosixPath(value)
    return (
        not path.is_absolute()
        and path.as_posix() == value
        and all(part not in {"", ".", ".."} for part in path.parts)
    )


def _checkedSha256(value: object, field: str) -> str:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise TrainingModelManifestError(f"{field} is invalid")
    return value


def _checkedText(value: object, field: str) -> str:
    if (
        not isinstance(value, str)
        or not value
        or len(value.encode("utf-8")) > 512
        or any(ord(character) < 32 for character in value)
    ):
        raise TrainingModelManifestError(f"{field} is invalid")
    return value


def _checkedInteger(value: object, field: str, *, minimum: int, maximum: int) -> int:
    if (
        not isinstance(value, int)
        or isinstance(value, bool)
        or not minimum <= value <= maximum
    ):
        raise TrainingModelManifestError(f"{field} is invalid")
    return value


def _checkedCommand(value: object) -> tuple[str, ...]:
    if (
        not isinstance(value, list)
        or not 1 <= len(value) <= 128
        or any(
            not isinstance(argument, str)
            or not argument
            or len(argument.encode("utf-8")) > 4096
            or any(ord(character) < 32 for character in argument)
            for argument in value
        )
    ):
        raise TrainingModelManifestError("approved training command is invalid")
    executable = value[0]
    if not Path(executable).is_absolute():
        raise TrainingModelManifestError("approved training executable is not absolute")
    return tuple(value)


def _identity(details: os.stat_result) -> tuple[int, int, int, int]:
    return (details.st_dev, details.st_ino, details.st_size, details.st_mtime_ns)
