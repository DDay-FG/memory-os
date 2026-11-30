from __future__ import annotations

import json
import math
import os
import stat
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

from scripts import confirmationTokens
from scripts.confirmationTokens import (
    ConfirmationTokenError,
    confirmationTokenPath,
    consumeConfirmationToken,
    issueConfirmationToken,
)


def _writeStoredToken(path: Path, record: dict[str, object]) -> None:
    payload = json.dumps(record, separators=(",", ":"), sort_keys=True).encode()
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        os.write(descriptor, payload + b"\n")
    finally:
        os.close(descriptor)
    os.chmod(path, 0o600)


class ConfirmationTokenTests(unittest.TestCase):
    def test_issue_writes_owner_only_digest_file_and_consume_is_single_use(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "state" / "destructiveConfirmation.json"

            token, expiresAt = issueConfirmationToken(
                path=path, ttlSeconds=60, now=lambda: 1000.0
            )

            self.assertEqual(expiresAt, 1060.0)
            self.assertEqual(len(token), 64)
            details = path.stat()
            self.assertEqual(stat.S_IMODE(details.st_mode), 0o600)
            self.assertEqual(stat.S_IMODE(path.parent.stat().st_mode) & 0o077, 0)
            stored = json.loads(path.read_text())
            self.assertNotIn(token, path.read_text())
            self.assertEqual(stored["expiresAt"], 1060.0)
            self.assertEqual(len(stored["tokenSha256"]), 64)

            consumeConfirmationToken(token, path=path, now=lambda: 1030.0)
            self.assertFalse(path.exists())
            with self.assertRaises(ConfirmationTokenError):
                consumeConfirmationToken(token, path=path, now=lambda: 1031.0)

    def test_wrong_token_is_rejected_and_keeps_the_pending_confirmation(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "destructiveConfirmation.json"
            token, _expiresAt = issueConfirmationToken(
                path=path, ttlSeconds=60, now=lambda: 1000.0
            )

            with self.assertRaises(ConfirmationTokenError):
                consumeConfirmationToken("0" * 64, path=path, now=lambda: 1001.0)
            self.assertTrue(path.exists())

            for malformed in ("", "short", "Z" * 64, token.upper()):
                with (
                    self.subTest(presented=malformed),
                    self.assertRaises(ConfirmationTokenError),
                ):
                    consumeConfirmationToken(malformed, path=path, now=lambda: 1001.0)
            consumeConfirmationToken(token, path=path, now=lambda: 1002.0)

    def test_expired_token_is_rejected_and_removed(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "destructiveConfirmation.json"
            token, _expiresAt = issueConfirmationToken(
                path=path, ttlSeconds=10, now=lambda: 1000.0
            )

            with self.assertRaises(ConfirmationTokenError):
                consumeConfirmationToken(token, path=path, now=lambda: 1011.0)
            self.assertFalse(path.exists())

    def test_unsafe_token_files_are_refused(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "destructiveConfirmation.json"

            token, _expiresAt = issueConfirmationToken(
                path=path, ttlSeconds=60, now=lambda: 1000.0
            )
            path.chmod(0o644)
            with self.assertRaises(ConfirmationTokenError):
                consumeConfirmationToken(token, path=path, now=lambda: 1001.0)
            path.chmod(0o600)

            linked = root / "linked.json"
            linked.symlink_to(path)
            with self.assertRaises(ConfirmationTokenError):
                consumeConfirmationToken(token, path=linked, now=lambda: 1001.0)
            linked.unlink()

            path.write_text("not-json")
            path.chmod(0o600)
            with self.assertRaises(ConfirmationTokenError):
                consumeConfirmationToken(token, path=path, now=lambda: 1001.0)

            path.write_text(
                json.dumps(
                    {
                        "format": "memoryOs.destructiveConfirmation",
                        "version": 99,
                        "tokenSha256": "0" * 64,
                        "issuedAt": 1000.0,
                        "expiresAt": 2000.0,
                    }
                )
            )
            path.chmod(0o600)
            with self.assertRaises(ConfirmationTokenError):
                consumeConfirmationToken(token, path=path, now=lambda: 1001.0)

    def test_ttl_and_path_validation(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "destructiveConfirmation.json"
            for ttl in (0, -5, 3601, True):
                with self.subTest(ttl=ttl), self.assertRaises(ValueError):
                    issueConfirmationToken(path=path, ttlSeconds=ttl)
            with self.assertRaises(ConfirmationTokenError):
                issueConfirmationToken(path=Path("relative.json"), ttlSeconds=60)

    def test_default_path_honors_environment_override(self) -> None:
        with mock.patch.dict(
            os.environ,
            {"MEMORY_OS_MCP_CONFIRMATION_PATH": "/private/tmp/example.json"},
        ):
            self.assertEqual(confirmationTokenPath(), Path("/private/tmp/example.json"))

    def test_replacement_during_consume_cannot_authorize_the_old_token(self) -> None:
        # A replacement published between the consumer's read and its removal
        # must fail the superseded token and leave the replacement usable; a
        # successful consume may unlink only the exact file it validated.
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "destructiveConfirmation.json"
            staging = root / "staging"
            staging.mkdir(mode=0o700)
            oldToken, _expiresAt = issueConfirmationToken(
                path=path, ttlSeconds=60, now=lambda: 1000.0
            )
            newToken, _newExpiresAt = issueConfirmationToken(
                path=staging / path.name, ttlSeconds=60, now=lambda: 1000.0
            )
            realLoads = json.loads
            swapped = False

            def swappingLoads(raw: object) -> object:
                nonlocal swapped
                if not swapped:
                    swapped = True
                    os.replace(staging / path.name, path)
                return realLoads(raw)  # type: ignore[arg-type]

            with (
                mock.patch.object(
                    confirmationTokens.json, "loads", side_effect=swappingLoads
                ),
                self.assertRaises(ConfirmationTokenError),
            ):
                consumeConfirmationToken(oldToken, path=path, now=lambda: 1001.0)
            self.assertTrue(path.exists())

            consumeConfirmationToken(newToken, path=path, now=lambda: 1002.0)
            self.assertFalse(path.exists())

    def test_simultaneous_consumers_authorize_exactly_one(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "destructiveConfirmation.json"
            token, _expiresAt = issueConfirmationToken(
                path=path, ttlSeconds=60, now=lambda: 1000.0
            )
            barrier = threading.Barrier(2)
            realLoads = json.loads

            def pausingLoads(raw: object) -> object:
                try:
                    barrier.wait(timeout=0.5)
                except threading.BrokenBarrierError:
                    pass
                return realLoads(raw)  # type: ignore[arg-type]

            outcomes: list[str] = []
            outcomeLock = threading.Lock()

            def consume() -> None:
                try:
                    consumeConfirmationToken(token, path=path, now=lambda: 1001.0)
                    result = "consumed"
                except ConfirmationTokenError:
                    result = "refused"
                with outcomeLock:
                    outcomes.append(result)

            with mock.patch.object(
                confirmationTokens.json, "loads", side_effect=pausingLoads
            ):
                workers = [threading.Thread(target=consume) for _ in range(2)]
                for worker in workers:
                    worker.start()
                for worker in workers:
                    worker.join(timeout=5)
            self.assertEqual(sorted(outcomes), ["consumed", "refused"])
            self.assertFalse(path.exists())

    def test_stored_lifetime_contract_is_enforced(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "destructiveConfirmation.json"
            token, _expiresAt = issueConfirmationToken(
                path=path, ttlSeconds=60, now=lambda: 1000.0
            )
            digest = json.loads(path.read_text())["tokenSha256"]
            valid = {
                "format": "memoryOs.destructiveConfirmation",
                "version": 1,
                "tokenSha256": digest,
                "issuedAt": 1000.0,
                "expiresAt": 1060.0,
            }
            missingIssued = {
                key: value for key, value in valid.items() if key != "issuedAt"
            }
            invalidRecords = {
                "missing_issuedAt": missingIssued,
                "extra_field": {**valid, "note": "extra"},
                "nan_issuedAt": {**valid, "issuedAt": math.nan},
                "infinite_expiresAt": {**valid, "expiresAt": math.inf},
                "boolean_issuedAt": {**valid, "issuedAt": True},
                "inverted_times": {**valid, "issuedAt": 1060.0, "expiresAt": 1000.0},
                "zero_lifetime": {**valid, "expiresAt": 1000.0},
                "overlong_lifetime": {**valid, "expiresAt": 1000.0 + 3600.5},
                "future_issue_beyond_allowance": {
                    **valid,
                    "issuedAt": 1101.0,
                    "expiresAt": 1161.0,
                },
            }
            for label, record in invalidRecords.items():
                with self.subTest(record=label):
                    _writeStoredToken(path, record)
                    with self.assertRaises(ConfirmationTokenError):
                        consumeConfirmationToken(token, path=path, now=lambda: 1001.0)
                    self.assertTrue(path.exists())

            _writeStoredToken(path, valid)
            consumeConfirmationToken(token, path=path, now=lambda: 1001.0)
            self.assertFalse(path.exists())

    def test_exact_expiry_instant_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "destructiveConfirmation.json"
            token, expiresAt = issueConfirmationToken(
                path=path, ttlSeconds=60, now=lambda: 1000.0
            )

            with self.assertRaises(ConfirmationTokenError):
                consumeConfirmationToken(token, path=path, now=lambda: expiresAt)
            self.assertFalse(path.exists())


if __name__ == "__main__":
    unittest.main()
