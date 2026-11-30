#!/usr/bin/env python3
"""Short-lived owner confirmation tokens for destructive MCP verbs.

Trust model, decided by the owner (state log 2026-08-30T07:12:35Z, Q7):
`forgetMemory` and `correctMemory` over MCP proceed only with a token the
owner issues out of band via `memoryGateway issue-confirmation` and hands to
the agent for that one action. The token file stores a SHA-256 digest and
never the token; reading the file therefore reveals no usable value. A
token is consumed on first successful use and expires on its TTL either
way. Every process here runs as the same user, which makes this a
confirmation protocol without a privilege boundary: it keeps the
deliberate owner step unforgeable in the normal flow, while an agent that
disregards the owner-run rule could run the issuance command itself.
`rememberCompletedTurn` and `recall` stay direct.
"""

from __future__ import annotations

import fcntl
import hashlib
import hmac
import json
import math
import os
import re
import secrets
import stat
import time
import uuid
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Final

DEFAULT_CONFIRMATION_TOKEN_PATH: Final = (
    Path.home() / ".local/state/memoryOs/destructiveConfirmation.json"
)
DEFAULT_CONFIRMATION_TTL_SECONDS: Final = 300.0
MAX_CONFIRMATION_TTL_SECONDS: Final = 3600.0
# The furthest a stored issue time may sit past the consumer's clock; local
# issuance and consumption share one host clock, so anything beyond a small
# skew is a fabricated record.
CONFIRMATION_CLOCK_ALLOWANCE_SECONDS: Final = 5.0
_TOKEN_FORMAT: Final = "memoryOs.destructiveConfirmation"
_TOKEN_VERSION: Final = 1
_MAX_TOKEN_FILE_BYTES: Final = 4096
_TOKEN_PATTERN: Final = re.compile(r"[0-9a-f]{64}\Z")
_STORED_TOKEN_KEYS: Final = frozenset(
    {"format", "version", "tokenSha256", "issuedAt", "expiresAt"}
)


class ConfirmationTokenError(RuntimeError):
    """Raised with content-free messages only; never echoes token material."""


def confirmationTokenPath() -> Path:
    return Path(
        os.environ.get(
            "MEMORY_OS_MCP_CONFIRMATION_PATH",
            str(DEFAULT_CONFIRMATION_TOKEN_PATH),
        )
    )


@contextmanager
def _confirmationLock(target: Path) -> Iterator[int]:
    """Hold the validated owner-only lock that serializes issue and consume.

    Issuance publishes and consumption reads, validates, compares, and
    removes under the same exclusive lock, so a replacement can never land
    between a consumer's read and its unlink. Yields the held parent
    directory descriptor for descriptor-relative operations on the token
    file.
    """
    parentDescriptor = -1
    lockDescriptor = -1
    locked = False
    try:
        try:
            parentDescriptor = os.open(
                target.parent,
                os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC,
            )
            parentDetails = os.fstat(parentDescriptor)
            if (
                not stat.S_ISDIR(parentDetails.st_mode)
                or parentDetails.st_uid != os.getuid()
                or stat.S_IMODE(parentDetails.st_mode) & 0o077
            ):
                raise ConfirmationTokenError("confirmation token directory is unsafe")
            lockName = f".{target.name}.lock"
            lockDescriptor = os.open(
                lockName,
                os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW | os.O_CLOEXEC,
                0o600,
                dir_fd=parentDescriptor,
            )
            lockDetails = os.fstat(lockDescriptor)
            namedLockDetails = os.stat(
                lockName, dir_fd=parentDescriptor, follow_symlinks=False
            )
            if (
                not stat.S_ISREG(lockDetails.st_mode)
                or lockDetails.st_nlink != 1
                or lockDetails.st_uid != os.getuid()
                or (lockDetails.st_dev, lockDetails.st_ino)
                != (namedLockDetails.st_dev, namedLockDetails.st_ino)
            ):
                raise ConfirmationTokenError("confirmation token lock is unsafe")
            os.fchmod(lockDescriptor, 0o600)
            fcntl.flock(lockDescriptor, fcntl.LOCK_EX)
            locked = True
        except ConfirmationTokenError:
            raise
        except OSError as error:
            raise ConfirmationTokenError("confirmation token lock is unsafe") from error
        yield parentDescriptor
    finally:
        if lockDescriptor >= 0:
            if locked:
                try:
                    fcntl.flock(lockDescriptor, fcntl.LOCK_UN)
                except OSError:
                    pass
            os.close(lockDescriptor)
        if parentDescriptor >= 0:
            os.close(parentDescriptor)


def issueConfirmationToken(
    *,
    path: Path | str | None = None,
    ttlSeconds: float = DEFAULT_CONFIRMATION_TTL_SECONDS,
    now: Callable[[], float] = time.time,
) -> tuple[str, float]:
    """Write a fresh owner-only token file and return (token, expiresAt).

    The returned token exists only on the issuing terminal; the file keeps
    its digest. Issuing replaces any earlier unconsumed token.
    """
    if (
        not isinstance(ttlSeconds, (int, float))
        or isinstance(ttlSeconds, bool)
        or not 0 < float(ttlSeconds) <= MAX_CONFIRMATION_TTL_SECONDS
    ):
        raise ValueError("ttlSeconds must be a bounded positive duration")
    target = Path(path) if path is not None else confirmationTokenPath()
    if not target.is_absolute() or not target.name:
        raise ConfirmationTokenError("confirmation token path is invalid")
    token = secrets.token_hex(32)
    issuedAt = float(now())
    expiresAt = issuedAt + float(ttlSeconds)
    payload = (
        json.dumps(
            {
                "format": _TOKEN_FORMAT,
                "version": _TOKEN_VERSION,
                "tokenSha256": hashlib.sha256(token.encode("ascii")).hexdigest(),
                "issuedAt": issuedAt,
                "expiresAt": expiresAt,
            },
            separators=(",", ":"),
            sort_keys=True,
        ).encode("ascii")
        + b"\n"
    )
    temporaryName = f".{target.name}.{uuid.uuid4().hex}.tmp"
    try:
        target.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    except OSError as error:
        raise ConfirmationTokenError("confirmation token write failed") from error
    with _confirmationLock(target) as parentDescriptor:
        descriptor = -1
        try:
            descriptor = os.open(
                temporaryName,
                os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC,
                0o600,
                dir_fd=parentDescriptor,
            )
            os.fchmod(descriptor, 0o600)
            offset = 0
            while offset < len(payload):
                written = os.write(descriptor, payload[offset:])
                if written <= 0:
                    raise ConfirmationTokenError("confirmation token write failed")
                offset += written
            os.fsync(descriptor)
            os.close(descriptor)
            descriptor = -1
            os.replace(
                temporaryName,
                target.name,
                src_dir_fd=parentDescriptor,
                dst_dir_fd=parentDescriptor,
            )
        except ConfirmationTokenError:
            raise
        except OSError as error:
            raise ConfirmationTokenError("confirmation token write failed") from error
        finally:
            if descriptor >= 0:
                os.close(descriptor)
            try:
                os.unlink(temporaryName, dir_fd=parentDescriptor)
            except OSError:
                pass
    return token, expiresAt


def consumeConfirmationToken(
    presented: str,
    *,
    path: Path | str | None = None,
    now: Callable[[], float] = time.time,
) -> None:
    """Verify the presented token against the owner-only file and consume it.

    Runs under the shared exclusive lock, so issuance cannot replace the
    file between the read and the removal, and removal targets only the
    exact file identity that was validated. A match removes the file; each
    issuance therefore authorizes one destructive call. An expired file is
    removed as well. A mismatch leaves the file in place: a wrong guess
    must not burn the owner's pending confirmation.
    """
    target = Path(path) if path is not None else confirmationTokenPath()
    if not isinstance(presented, str) or not _TOKEN_PATTERN.fullmatch(presented):
        raise ConfirmationTokenError("confirmation token is malformed")
    if not target.is_absolute() or not target.name:
        raise ConfirmationTokenError("confirmation token path is invalid")
    with _confirmationLock(target) as parentDescriptor:
        descriptor = -1
        try:
            descriptor = os.open(
                target.name,
                os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC,
                dir_fd=parentDescriptor,
            )
            details = os.fstat(descriptor)
            if (
                not stat.S_ISREG(details.st_mode)
                or details.st_nlink != 1
                or details.st_uid != os.getuid()
                or stat.S_IMODE(details.st_mode) & 0o077
                or details.st_size > _MAX_TOKEN_FILE_BYTES
            ):
                raise ConfirmationTokenError("confirmation token file is unsafe")
            raw = os.read(descriptor, _MAX_TOKEN_FILE_BYTES + 1)
        except FileNotFoundError as error:
            raise ConfirmationTokenError("no confirmation token is issued") from error
        except OSError as error:
            raise ConfirmationTokenError("confirmation token file is unsafe") from error
        finally:
            if descriptor >= 0:
                os.close(descriptor)
        validatedIdentity = (details.st_dev, details.st_ino)
        stored = _validatedStoredToken(raw)
        currentTime = float(now())
        if stored["issuedAt"] > currentTime + CONFIRMATION_CLOCK_ALLOWANCE_SECONDS:
            raise ConfirmationTokenError("confirmation token file is invalid")
        if currentTime >= stored["expiresAt"]:
            _removeValidatedFile(target.name, parentDescriptor, validatedIdentity)
            raise ConfirmationTokenError("confirmation token has expired")
        presentedDigest = hashlib.sha256(presented.encode("ascii")).hexdigest()
        if not hmac.compare_digest(presentedDigest, stored["tokenSha256"]):
            raise ConfirmationTokenError("confirmation token does not match")
        _removeValidatedFile(target.name, parentDescriptor, validatedIdentity)


def _validatedStoredToken(raw: bytes) -> dict[str, float | str]:
    """Parse the stored record and enforce the exact lifetime contract."""
    try:
        stored = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ConfirmationTokenError("confirmation token file is invalid") from error
    if (
        not isinstance(stored, dict)
        or set(stored) != _STORED_TOKEN_KEYS
        or stored["format"] != _TOKEN_FORMAT
        or stored["version"] != _TOKEN_VERSION
    ):
        raise ConfirmationTokenError("confirmation token file is invalid")
    digest = stored["tokenSha256"]
    issuedAt = stored["issuedAt"]
    expiresAt = stored["expiresAt"]
    if (
        not isinstance(digest, str)
        or not _TOKEN_PATTERN.fullmatch(digest)
        or not isinstance(issuedAt, (int, float))
        or isinstance(issuedAt, bool)
        or not isinstance(expiresAt, (int, float))
        or isinstance(expiresAt, bool)
        or not math.isfinite(float(issuedAt))
        or not math.isfinite(float(expiresAt))
        or not 0 < float(expiresAt) - float(issuedAt) <= MAX_CONFIRMATION_TTL_SECONDS
    ):
        raise ConfirmationTokenError("confirmation token file is invalid")
    return {
        "tokenSha256": digest,
        "issuedAt": float(issuedAt),
        "expiresAt": float(expiresAt),
    }


def _removeValidatedFile(
    name: str, parentDescriptor: int, validatedIdentity: tuple[int, int]
) -> None:
    """Unlink the token file only if it is still the validated file."""
    try:
        named = os.stat(name, dir_fd=parentDescriptor, follow_symlinks=False)
        if (named.st_dev, named.st_ino) != validatedIdentity:
            raise ConfirmationTokenError("confirmation token consume failed")
        os.unlink(name, dir_fd=parentDescriptor)
    except ConfirmationTokenError:
        raise
    except OSError as error:
        raise ConfirmationTokenError("confirmation token consume failed") from error
