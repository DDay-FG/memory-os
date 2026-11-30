from __future__ import annotations

import dataclasses
import errno
import json
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from memoryOs import receiptStore as receiptStoreModule
from memoryOs.receiptStore import (
    JOURNAL_RECONCILE_EVIDENCE,
    ReceiptConflictError,
    ReceiptStore,
    ReceiptStoreError,
)


class ReceiptStoreTests(unittest.TestCase):
    def test_schema_contains_only_receipt_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "receipts.sqlite3"
            ReceiptStore(path)

            with sqlite3.connect(path) as connection:
                receiptColumns = {
                    row[1] for row in connection.execute("PRAGMA table_info(receipts)")
                }
                backendColumns = {
                    row[1]
                    for row in connection.execute("PRAGMA table_info(backend_receipts)")
                }
                claimColumns = {
                    row[1]
                    for row in connection.execute("PRAGMA table_info(stage_claims)")
                }
                mutationColumns = {
                    row[1]
                    for row in connection.execute(
                        "PRAGMA table_info(mutation_attempts)"
                    )
                }

            self.assertEqual(
                receiptColumns,
                {
                    "turn_id",
                    "agent_peer",
                    "content_hash",
                    "policy_version",
                    "filter_version",
                    "filter_action",
                    "finding_summary",
                    "created_at",
                    "updated_at",
                    "status",
                    "deletion_state",
                    "deleted_at",
                },
            )
            self.assertEqual(
                claimColumns,
                {"turn_id", "stage", "claim_token", "expires_at"},
            )
            self.assertEqual(
                mutationColumns,
                {"turn_id", "operation", "attempt_id", "claim_token"},
            )
            self.assertEqual(
                backendColumns,
                {
                    "turn_id",
                    "backend",
                    "backend_id",
                    "bank",
                    "status",
                    "created_at",
                    "updated_at",
                    "operation_id",
                    "promotion_kind",
                    "rejection_reason",
                },
            )

    def test_corrupt_database_failure_is_normalized_with_cause(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "receipts.sqlite3"
            path.write_bytes(b"not a sqlite database")
            path.chmod(0o600)

            try:
                ReceiptStore(path)
            except ReceiptStoreError as error:
                self.assertIsInstance(error.__cause__, sqlite3.DatabaseError)
            except sqlite3.Error:
                self.fail("SQLite errors must use ReceiptStoreError at public APIs")
            else:
                self.fail("corrupt SQLite storage must fail closed")

    def test_symlink_database_path_is_rejected_without_initializing_target(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            target = root / "target.sqlite3"
            linked = root / "receipts.sqlite3"
            linked.symlink_to(target)

            with self.assertRaises(ReceiptStoreError):
                ReceiptStore(linked)

            self.assertFalse(target.exists())

    def test_receipt_database_requires_private_owned_parent_directory(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            root.chmod(0o755)
            try:
                with self.assertRaises(ReceiptStoreError):
                    ReceiptStore(root / "receipts.sqlite3")
            finally:
                root.chmod(0o700)

    def test_receipt_permission_failure_is_normalized_with_cause(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "receipts.sqlite3"

            with mock.patch(
                "memoryOs.receiptStore.os.chmod",
                side_effect=PermissionError("mode denied"),
            ):
                try:
                    ReceiptStore(path)
                except ReceiptStoreError as error:
                    self.assertIsInstance(error.__cause__, PermissionError)
                except PermissionError:
                    self.fail(
                        "filesystem errors must use ReceiptStoreError at public APIs"
                    )
                else:
                    self.fail("receipt mode failure must fail closed")

    def test_receipt_io_error_during_mode_hardening_is_not_ignored(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "receipts.sqlite3"
            unexpectedError = OSError(errno.EIO, "injected I/O failure")

            with (
                mock.patch(
                    "memoryOs.receiptStore.os.chmod",
                    side_effect=unexpectedError,
                ),
                self.assertRaises(ReceiptStoreError) as caught,
            ):
                ReceiptStore(path)

            self.assertIs(caught.exception.__cause__, unexpectedError)

    def test_duplicate_reservation_is_idempotent(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            store = ReceiptStore(Path(directory) / "receipts.sqlite3")
            contentHash = "a" * 64

            first = store.reserve(
                "turn-1",
                contentHash,
                policyVersion="policy-1",
                filterVersion="filter-1",
            )
            second = store.reserve(
                "turn-1",
                contentHash,
                policyVersion="policy-1",
                filterVersion="filter-1",
            )

            self.assertTrue(first)
            self.assertFalse(second)
            self.assertEqual(store.count(), 1)

    def test_read_only_queries_do_not_rewrite_receipt_database(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "receipts.sqlite3"
            store = ReceiptStore(path)
            store.reserve("turn-1", "a" * 64)
            before = path.stat()

            self.assertIsNotNone(store.get("turn-1"))
            self.assertIsNone(store.get("missing"))
            self.assertEqual(store.count(), 1)

            after = path.stat()
            self.assertEqual(
                (
                    before.st_dev,
                    before.st_ino,
                    before.st_size,
                    before.st_mtime_ns,
                    before.st_ctime_ns,
                ),
                (
                    after.st_dev,
                    after.st_ino,
                    after.st_size,
                    after.st_mtime_ns,
                    after.st_ctime_ns,
                ),
            )

    def test_connection_fails_closed_during_database_path_swap(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            canonical = root / "receipts.sqlite3"
            alternate = root / "alternate.sqlite3"
            displaced = root / "displaced.sqlite3"
            store = ReceiptStore(canonical)
            ReceiptStore(alternate)
            realConnect = sqlite3.connect

            def swapAroundConnect(database: object, *args: object, **kwargs: object):
                canonical.rename(displaced)
                alternate.rename(canonical)
                try:
                    return realConnect(database, *args, **kwargs)
                finally:
                    canonical.rename(alternate)
                    displaced.rename(canonical)

            with (
                mock.patch(
                    "memoryOs.receiptStore.sqlite3.connect",
                    side_effect=swapAroundConnect,
                ),
                self.assertRaises(ReceiptStoreError),
            ):
                store.reserve("turn-1", "a" * 64)

            with realConnect(canonical) as connection:
                canonicalCount = connection.execute(
                    "SELECT COUNT(*) FROM receipts WHERE turn_id = 'turn-1'"
                ).fetchone()[0]
            with realConnect(alternate) as connection:
                alternateCount = connection.execute(
                    "SELECT COUNT(*) FROM receipts WHERE turn_id = 'turn-1'"
                ).fetchone()[0]

            self.assertEqual(canonicalCount, 0)
            self.assertEqual(alternateCount, 0)

    def test_committed_receipt_survives_immediate_process_exit(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            canonical = root / "receipts.sqlite3"
            script = (
                "import os, sys\n"
                "from memoryOs.receiptStore import ReceiptStore\n"
                "store = ReceiptStore(sys.argv[1])\n"
                "assert store.reserve('turn-crash', 'a' * 64)\n"
                "os._exit(0)\n"
            )
            completed = subprocess.run(
                [sys.executable, "-c", script, str(canonical)],
                check=False,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=10,
            )
            self.assertEqual(completed.returncode, 0)

            recovered = ReceiptStore(canonical).get("turn-crash")
            self.assertIsNotNone(recovered)

    def test_failed_atomic_publish_keeps_prior_receipt_database(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            canonical = Path(directory) / "receipts.sqlite3"
            store = ReceiptStore(canonical)
            store.reserve("turn-1", "a" * 64)

            with (
                mock.patch(
                    "memoryOs.receiptStore.os.replace",
                    side_effect=OSError("injected replace failure"),
                ),
                self.assertRaises(ReceiptStoreError),
            ):
                store.reserve("turn-2", "b" * 64)

            reopened = ReceiptStore(canonical)
            self.assertIsNotNone(reopened.get("turn-1"))
            self.assertIsNone(reopened.get("turn-2"))

    def test_filter_summary_persists_across_status_changes(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            store = ReceiptStore(Path(directory) / "receipts.sqlite3")
            try:
                store.reserve(
                    "turn-1",
                    "a" * 64,
                    filterAction="quarantined",
                    findingSummary={"high_entropy_credential": 2},
                )
            except TypeError:
                self.fail("reserve must accept content-free filter metadata")

            claim = store.claimStage("turn-1", "test")
            assert claim is not None
            store.setStatus("turn-1", "filtered", stage="test", claimToken=claim)
            store.markDeletion(
                "turn-1", "deletion_pending", stage="test", claimToken=claim
            )

            receipt = store.get("turn-1")
            self.assertIsNotNone(receipt)
            assert receipt is not None
            self.assertEqual(receipt.filterAction, "quarantined")
            self.assertEqual(
                [(finding.kind, finding.count) for finding in receipt.findingSummary],
                [("high_entropy_credential", 2)],
            )

    def test_completed_deletion_clears_content_hash_and_finding_summary(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "receipts.sqlite3"
            store = ReceiptStore(path)
            contentHash = "ab" * 32
            store.reserve(
                "turn-1",
                contentHash,
                filterAction="quarantined",
                findingSummary={"high_entropy_credential": 2},
            )
            claim = store.claimStage("turn-1", "test")
            assert claim is not None
            store.markDeletion(
                "turn-1", "deletion_pending", stage="test", claimToken=claim
            )
            pending = store.get("turn-1")
            assert pending is not None
            self.assertEqual(pending.contentHash, contentHash)

            store.markDeletion("turn-1", "deleted", stage="test", claimToken=claim)

            receipt = store.get("turn-1")
            self.assertIsNotNone(receipt)
            assert receipt is not None
            self.assertEqual(receipt.status, "deleted")
            self.assertIsNone(receipt.contentHash)
            self.assertEqual(receipt.findingSummary, ())
            self.assertNotIn(contentHash.encode(), path.read_bytes())
            self.assertNotIn(b"high_entropy_credential", path.read_bytes())

    def test_explicit_credential_finding_is_valid_content_free_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            store = ReceiptStore(Path(directory) / "receipts.sqlite3")
            store.reserve(
                "turn-1",
                "a" * 64,
                filterAction="quarantined",
                findingSummary={"explicit_credential": 1},
            )

            receipt = store.get("turn-1")
            self.assertIsNotNone(receipt)
            assert receipt is not None
            self.assertEqual(
                [(finding.kind, finding.count) for finding in receipt.findingSummary],
                [("explicit_credential", 1)],
            )

    def test_raw_match_value_cannot_be_stored_as_a_finding_kind(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "receipts.sqlite3"
            store = ReceiptStore(path)
            rawMatch = "aZ93kLm7Qx2vNp8Rb4Tc6Wd1Yf0HsJ5"

            with self.assertRaises(ValueError):
                store.reserve(
                    "turn-1",
                    "a" * 64,
                    filterAction="quarantined",
                    findingSummary={rawMatch: 1},
                )

            self.assertNotIn(rawMatch.encode(), path.read_bytes())

    def test_raw_match_value_cannot_be_stored_as_filter_action(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "receipts.sqlite3"
            store = ReceiptStore(path)
            rawMatch = "aZ93kLm7Qx2vNp8Rb4Tc6Wd1Yf0HsJ5"

            with self.assertRaises(ValueError):
                store.reserve(
                    "turn-1",
                    "a" * 64,
                    filterAction=rawMatch,
                )

            self.assertNotIn(rawMatch.encode(), path.read_bytes())

    def test_reusing_turn_id_for_different_content_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            store = ReceiptStore(Path(directory) / "receipts.sqlite3")
            store.reserve("turn-1", "a" * 64)
            claim = store.claimStage("turn-1", "test")
            assert claim is not None

            with self.assertRaises(ReceiptConflictError):
                store.reserve("turn-1", "b" * 64)

    def test_duplicate_reservation_rejects_changed_immutable_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            store = ReceiptStore(Path(directory) / "receipts.sqlite3")
            baseline = {
                "policyVersion": "policy-1",
                "filterVersion": "filter-1",
                "filterAction": "quarantined",
                "findingSummary": {"high_entropy_credential": 1},
            }
            store.reserve("turn-1", "a" * 64, **baseline)
            changedValues = (
                {**baseline, "policyVersion": "policy-2"},
                {**baseline, "filterVersion": "filter-2"},
                {**baseline, "filterAction": "redacted"},
                {**baseline, "findingSummary": {"private_key": 1}},
            )

            for changed in changedValues:
                with (
                    self.subTest(changed=changed),
                    self.assertRaises(ReceiptConflictError),
                ):
                    store.reserve("turn-1", "a" * 64, **changed)

    def test_backend_ids_and_statuses_are_recorded_without_content(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            store = ReceiptStore(Path(directory) / "receipts.sqlite3")
            store.reserve("turn-1", "a" * 64)
            claim = store.claimStage("turn-1", "test")
            assert claim is not None

            store.recordBackend(
                "turn-1",
                "hindsight",
                "gateway:codex:abc",
                "intended",
                bank="doctrine",
                stage="test",
                claimToken=claim,
            )
            store.recordBackend(
                "turn-1",
                "honcho",
                "message-42",
                "unsupported_exactly",
                stage="test",
                claimToken=claim,
            )

            receipt = store.get("turn-1")
            self.assertIsNotNone(receipt)
            assert receipt is not None
            self.assertEqual(
                [
                    (item.backend, item.backendId, item.bank, item.status)
                    for item in receipt.backends
                ],
                [
                    ("hindsight", "gateway:codex:abc", "doctrine", "intended"),
                    ("honcho", "message-42", None, "unsupported_exactly"),
                ],
            )

    def test_pending_deletion_has_no_completion_timestamp(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            store = ReceiptStore(Path(directory) / "receipts.sqlite3")
            store.reserve("turn-1", "a" * 64)
            claim = store.claimStage("turn-1", "test")
            assert claim is not None

            store.markDeletion(
                "turn-1", "deletion_pending", stage="test", claimToken=claim
            )

            receipt = store.get("turn-1")
            self.assertIsNotNone(receipt)
            assert receipt is not None
            self.assertEqual(receipt.deletionState, "deletion_pending")
            self.assertIsNone(receipt.deletedAt)

    def test_deletion_state_and_timestamp_are_recorded(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            store = ReceiptStore(Path(directory) / "receipts.sqlite3")
            store.reserve("turn-1", "a" * 64)
            claim = store.claimStage("turn-1", "test")
            assert claim is not None

            store.markDeletion("turn-1", "deleted", stage="test", claimToken=claim)

            receipt = store.get("turn-1")
            self.assertIsNotNone(receipt)
            assert receipt is not None
            self.assertEqual(receipt.status, "deleted")
            self.assertEqual(receipt.deletionState, "deleted")
            self.assertIsNotNone(receipt.deletedAt)

    def test_stage_claim_allows_only_one_holder_until_release(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "receipts.sqlite3"
            firstStore = ReceiptStore(path)
            secondStore = ReceiptStore(path)
            firstStore.reserve("turn:abc", "a" * 64)

            firstClaim = firstStore.claimStage("turn:abc", "journal")
            blockedClaim = secondStore.claimStage("turn:abc", "journal")

            self.assertIsInstance(firstClaim, str)
            self.assertIsNone(blockedClaim)
            assert firstClaim is not None
            firstStore.releaseStage("turn:abc", "journal", firstClaim)
            self.assertIsInstance(secondStore.claimStage("turn:abc", "journal"), str)

    def test_terminal_receipt_and_backend_states_cannot_regress(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            store = ReceiptStore(Path(directory) / "receipts.sqlite3")
            store.reserve("turn:abc", "a" * 64)
            claim = store.claimStage("turn:abc", "test")
            assert claim is not None
            store.setStatus("turn:abc", "journaled", stage="test", claimToken=claim)
            store.setStatus("turn:abc", "stored", stage="test", claimToken=claim)
            store.recordBackend(
                "turn:abc",
                "hindsight",
                "gateway:codex:abc",
                "intended",
                bank="doctrine",
                stage="test",
                claimToken=claim,
            )
            store.recordBackend(
                "turn:abc",
                "hindsight",
                "gateway:codex:abc",
                "stored",
                bank="doctrine",
                stage="test",
                claimToken=claim,
            )

            with self.assertRaises(ReceiptConflictError):
                store.setStatus(
                    "turn:abc", "capture_failed", stage="test", claimToken=claim
                )
            with self.assertRaises(ReceiptConflictError):
                store.recordBackend(
                    "turn:abc",
                    "hindsight",
                    "gateway:codex:abc",
                    "intended",
                    bank="doctrine",
                    stage="test",
                    claimToken=claim,
                )

    def test_identifier_metadata_rejects_secret_like_or_loose_values(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            store = ReceiptStore(Path(directory) / "receipts.sqlite3")

            for turnId in (
                "api_token=supersecretvalue",
                "contains spaces",
                "x" * 129,
            ):
                with self.subTest(turnId=turnId), self.assertRaises(ValueError):
                    store.reserve(turnId, "a" * 64)

    def test_expired_claim_cannot_mutate_after_takeover(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            store = ReceiptStore(Path(directory) / "receipts.sqlite3")
            store.reserve("turn:abc", "a" * 64)
            with mock.patch("memoryOs.receiptStore.time.time", return_value=100.0):
                stale = store.claimStage("turn:abc", "capture", leaseSeconds=10)
            with mock.patch("memoryOs.receiptStore.time.time", return_value=111.0):
                current = store.claimStage("turn:abc", "capture", leaseSeconds=10)
                assert stale is not None and current is not None
                with self.assertRaises(ReceiptConflictError):
                    store.setStatus(
                        "turn:abc",
                        "journaled",
                        stage="capture",
                        claimToken=stale,
                    )
                store.setStatus(
                    "turn:abc",
                    "journaled",
                    stage="capture",
                    claimToken=current,
                )

    def test_pending_mutation_survives_restart_and_blocks_final_deletion(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "receipts.sqlite3"
            store = ReceiptStore(path)
            store.reserve("turn:abc", "a" * 64)
            with mock.patch("memoryOs.receiptStore.time.time", return_value=100.0):
                staleClaim = store.claimStage("turn:abc", "mutate", leaseSeconds=10)
                assert staleClaim is not None
                attemptId = store.beginMutation(
                    "turn:abc",
                    "journal_append",
                    stage="mutate",
                    claimToken=staleClaim,
                )

            restarted = ReceiptStore(path)
            pending = restarted.pendingMutation("turn:abc")
            assert pending is not None
            self.assertEqual(pending.operation, "journal_append")
            self.assertEqual(pending.attemptId, attemptId)

            with mock.patch("memoryOs.receiptStore.time.time", return_value=111.0):
                currentClaim = restarted.claimStage(
                    "turn:abc", "mutate", leaseSeconds=10
                )
                assert currentClaim is not None
                with self.assertRaises(ReceiptConflictError):
                    restarted.completeMutation(
                        "turn:abc",
                        attemptId,
                        stage="mutate",
                        claimToken=staleClaim,
                    )
                restarted.markDeletion(
                    "turn:abc",
                    "deletion_pending",
                    stage="mutate",
                    claimToken=currentClaim,
                )
                with self.assertRaises(ReceiptConflictError):
                    restarted.markDeletion(
                        "turn:abc",
                        "deleted",
                        stage="mutate",
                        claimToken=currentClaim,
                    )

    def test_reconciled_mutation_allows_final_deletion_under_current_claim(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as directory:
            store = ReceiptStore(Path(directory) / "receipts.sqlite3")
            store.reserve("turn:abc", "a" * 64)
            with mock.patch("memoryOs.receiptStore.time.time", return_value=100.0):
                staleClaim = store.claimStage("turn:abc", "mutate", leaseSeconds=10)
                assert staleClaim is not None
                attemptId = store.beginMutation(
                    "turn:abc",
                    "journal_append",
                    stage="mutate",
                    claimToken=staleClaim,
                )

            with mock.patch("memoryOs.receiptStore.time.time", return_value=111.0):
                currentClaim = store.claimStage("turn:abc", "mutate", leaseSeconds=10)
                assert currentClaim is not None
                store.markDeletion(
                    "turn:abc",
                    "deletion_pending",
                    stage="mutate",
                    claimToken=currentClaim,
                )
                store.reconcileMutation(
                    "turn:abc",
                    attemptId,
                    stage="mutate",
                    claimToken=currentClaim,
                    evidence=JOURNAL_RECONCILE_EVIDENCE,
                )
                store.markDeletion(
                    "turn:abc",
                    "deleted",
                    stage="mutate",
                    claimToken=currentClaim,
                )

            self.assertIsNone(store.pendingMutation("turn:abc"))
            receipt = store.get("turn:abc")
            assert receipt is not None
            self.assertEqual(receipt.deletionState, "deleted")

    def test_remote_mutation_completion_requires_confirmed_backend_result(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as directory:
            store = ReceiptStore(Path(directory) / "receipts.sqlite3")
            store.reserve("turn:abc", "a" * 64)
            claim = store.claimStage("turn:abc", "mutate")
            assert claim is not None
            store.recordBackend(
                "turn:abc",
                "hindsight",
                "gateway:codex:abc",
                "intended",
                bank="doctrine",
                stage="mutate",
                claimToken=claim,
            )
            attemptId = store.beginMutation(
                "turn:abc",
                "hindsight_retain",
                stage="mutate",
                claimToken=claim,
            )

            with self.assertRaises(ReceiptConflictError):
                store.completeMutation(
                    "turn:abc",
                    attemptId,
                    stage="mutate",
                    claimToken=claim,
                )

            self.assertIsNotNone(store.pendingMutation("turn:abc"))
            store.recordBackend(
                "turn:abc",
                "hindsight",
                "gateway:codex:abc",
                "stored",
                bank="doctrine",
                stage="mutate",
                claimToken=claim,
            )
            store.completeMutation(
                "turn:abc",
                attemptId,
                stage="mutate",
                claimToken=claim,
            )
            self.assertIsNone(store.pendingMutation("turn:abc"))

    def test_later_delete_or_unsupported_status_does_not_complete_old_call(
        self,
    ) -> None:
        cases = (
            (
                "turn:hindsight",
                "hindsight_retain",
                "hindsight",
                "gateway:codex:abc",
                "doctrine",
                "intended",
                "deleted",
            ),
            (
                "turn:honcho",
                "honcho_add",
                "honcho",
                "batch:turn:honcho",
                None,
                "attempted_unconfirmed",
                "unsupported_exactly",
            ),
        )
        with tempfile.TemporaryDirectory() as directory:
            store = ReceiptStore(Path(directory) / "receipts.sqlite3")
            for (
                turnId,
                operation,
                backend,
                backendId,
                bank,
                initialStatus,
                laterStatus,
            ) in cases:
                with self.subTest(operation=operation):
                    store.reserve(turnId, "a" * 64)
                    claim = store.claimStage(turnId, "mutate")
                    assert claim is not None
                    attemptId = store.beginMutation(
                        turnId,
                        operation,
                        stage="mutate",
                        claimToken=claim,
                    )
                    store.recordBackend(
                        turnId,
                        backend,
                        backendId,
                        initialStatus,
                        bank=bank,
                        stage="mutate",
                        claimToken=claim,
                    )
                    store.recordBackend(
                        turnId,
                        backend,
                        backendId,
                        laterStatus,
                        bank=bank,
                        stage="mutate",
                        claimToken=claim,
                    )

                    with self.assertRaises(ReceiptConflictError):
                        store.completeMutation(
                            turnId,
                            attemptId,
                            stage="mutate",
                            claimToken=claim,
                        )

                    self.assertIsNotNone(store.pendingMutation(turnId))

    def test_intended_backend_receipt_blocks_atomic_final_deletion(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            store = ReceiptStore(Path(directory) / "receipts.sqlite3")
            store.reserve("turn:abc", "a" * 64)
            claim = store.claimStage("turn:abc", "mutate")
            assert claim is not None
            store.setStatus("turn:abc", "journaled", stage="mutate", claimToken=claim)
            store.recordBackend(
                "turn:abc",
                "hindsight",
                "gateway:codex:abc",
                "intended",
                bank="doctrine",
                stage="mutate",
                claimToken=claim,
            )
            store.markDeletion(
                "turn:abc",
                "deletion_pending",
                stage="mutate",
                claimToken=claim,
            )

            with self.assertRaises(ReceiptConflictError):
                store.markDeletion(
                    "turn:abc",
                    "deleted",
                    stage="mutate",
                    claimToken=claim,
                )

            receipt = store.get("turn:abc")
            assert receipt is not None
            self.assertEqual(receipt.deletionState, "deletion_pending")

    def test_legacy_not_null_schema_migrates_and_completes_digest_clearing(
        self,
    ) -> None:
        legacySchema = """
            CREATE TABLE receipts (
                turn_id TEXT PRIMARY KEY,
                agent_peer TEXT,
                content_hash TEXT NOT NULL,
                policy_version TEXT NOT NULL,
                filter_version TEXT NOT NULL,
                filter_action TEXT NOT NULL,
                finding_summary TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                status TEXT NOT NULL,
                deletion_state TEXT NOT NULL,
                deleted_at TEXT
            );
            CREATE TABLE backend_receipts (
                turn_id TEXT NOT NULL,
                backend TEXT NOT NULL,
                backend_id TEXT NOT NULL,
                bank TEXT,
                status TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                PRIMARY KEY (turn_id, backend),
                FOREIGN KEY (turn_id) REFERENCES receipts(turn_id)
                    ON DELETE CASCADE
            );
            CREATE TABLE stage_claims (
                turn_id TEXT NOT NULL,
                stage TEXT NOT NULL,
                claim_token TEXT NOT NULL,
                expires_at REAL NOT NULL,
                PRIMARY KEY (turn_id, stage),
                FOREIGN KEY (turn_id) REFERENCES receipts(turn_id)
                    ON DELETE CASCADE
            );
        """
        contentHash = "cd" * 32
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "receipts.sqlite3"
            with sqlite3.connect(path) as legacy:
                legacy.executescript(legacySchema)
                legacy.execute(
                    """
                    INSERT INTO receipts VALUES
                    ('turn:legacy', 'codex', ?, '1', '1', 'accepted',
                     '{"cookie":2}', 't0', 't0', 'stored', 'active', NULL)
                    """,
                    (contentHash,),
                )
                legacy.execute(
                    """
                    INSERT INTO backend_receipts VALUES
                    ('turn:legacy', 'hindsight', 'gateway:codex:abc', 'doctrine',
                     'stored', 't0', 't0')
                    """
                )
                legacy.execute(
                    """
                    INSERT INTO stage_claims VALUES
                    ('turn:legacy', 'stale', 'token-old', 1.0)
                    """
                )
            path.chmod(0o600)

            store = ReceiptStore(path)

            with sqlite3.connect(path) as inspect:
                nullability = {
                    row[1]: row[3]
                    for row in inspect.execute("PRAGMA table_info(receipts)")
                }
                claimRows = inspect.execute(
                    "SELECT turn_id, stage, claim_token, expires_at FROM stage_claims"
                ).fetchall()
            self.assertEqual(nullability["content_hash"], 0)
            self.assertEqual(nullability["finding_summary"], 0)
            self.assertEqual(nullability["policy_version"], 1)
            self.assertEqual(claimRows, [("turn:legacy", "stale", "token-old", 1.0)])

            migrated = store.get("turn:legacy")
            assert migrated is not None
            self.assertEqual(migrated.contentHash, contentHash)
            self.assertEqual(migrated.status, "stored")
            self.assertEqual(
                [
                    (item.backend, item.backendId, item.bank, item.status)
                    for item in migrated.backends
                ],
                [("hindsight", "gateway:codex:abc", "doctrine", "stored")],
            )

            claim = store.claimStage("turn:legacy", "mutate")
            assert claim is not None
            store.markDeletion(
                "turn:legacy", "deletion_pending", stage="mutate", claimToken=claim
            )
            store.markDeletion(
                "turn:legacy", "deleted", stage="mutate", claimToken=claim
            )

            receipt = store.get("turn:legacy")
            assert receipt is not None
            self.assertEqual(receipt.status, "deleted")
            self.assertIsNone(receipt.contentHash)
            self.assertEqual(receipt.findingSummary, ())
            self.assertEqual(len(receipt.backends), 1)
            self.assertNotIn(contentHash.encode(), path.read_bytes())

    def test_backend_operation_id_is_optional_content_free_and_preserved(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as directory:
            store = ReceiptStore(Path(directory) / "receipts.sqlite3")
            store.reserve("turn:abc", "a" * 64)
            claim = store.claimStage("turn:abc", "capture")
            assert claim is not None

            store.recordBackend(
                "turn:abc",
                "hindsight",
                "gateway:codex:abc",
                "intended",
                bank="doctrine",
                stage="capture",
                claimToken=claim,
                operationId="op-1f2e3d4c",
            )
            withOperation = store.get("turn:abc")
            assert withOperation is not None
            self.assertEqual(withOperation.backends[0].operationId, "op-1f2e3d4c")

            store.recordBackend(
                "turn:abc",
                "hindsight",
                "gateway:codex:abc",
                "stored",
                bank="doctrine",
                stage="capture",
                claimToken=claim,
            )
            preserved = store.get("turn:abc")
            assert preserved is not None
            self.assertEqual(preserved.backends[0].operationId, "op-1f2e3d4c")

            store.recordBackend(
                "turn:abc",
                "honcho",
                "batch:turn:abc",
                "unsupported_exactly",
                stage="capture",
                claimToken=claim,
            )
            absent = store.get("turn:abc")
            assert absent is not None
            self.assertIsNone(absent.backends[1].operationId)

            with self.assertRaises(ValueError):
                store.recordBackend(
                    "turn:abc",
                    "hindsight",
                    "gateway:codex:abc",
                    "stored",
                    bank="doctrine",
                    stage="capture",
                    claimToken=claim,
                    operationId="contains spaces",
                )

    def test_absent_target_backend_state_is_final(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            store = ReceiptStore(Path(directory) / "receipts.sqlite3")
            store.reserve("correction:abc", "a" * 64)
            claim = store.claimStage("correction:abc", "correct")
            assert claim is not None
            store.recordBackend(
                "correction:abc",
                "hindsight_correction",
                "fact-7",
                "intended",
                bank="experiences",
                stage="correct",
                claimToken=claim,
            )

            store.recordBackend(
                "correction:abc",
                "hindsight_correction",
                "fact-7",
                "target_absent",
                bank="experiences",
                stage="correct",
                claimToken=claim,
            )

            receipt = store.get("correction:abc")
            assert receipt is not None
            self.assertEqual(receipt.backends[0].status, "target_absent")
            for regression in ("stored", "upsert_unconfirmed", "intended"):
                with (
                    self.subTest(regression=regression),
                    self.assertRaises(ReceiptConflictError),
                ):
                    store.recordBackend(
                        "correction:abc",
                        "hindsight_correction",
                        "fact-7",
                        regression,
                        bank="experiences",
                        stage="correct",
                        claimToken=claim,
                    )

    def test_backend_identity_is_immutable_after_intent(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            store = ReceiptStore(Path(directory) / "receipts.sqlite3")
            store.reserve("turn:abc", "a" * 64)
            claim = store.claimStage("turn:abc", "capture")
            assert claim is not None
            store.recordBackend(
                "turn:abc",
                "hindsight",
                "gateway:codex:abc",
                "intended",
                bank="doctrine",
                stage="capture",
                claimToken=claim,
            )

            for backendId, bank in (
                ("gateway:codex:different", "doctrine"),
                ("gateway:codex:abc", "experiences"),
            ):
                with (
                    self.subTest(backendId=backendId, bank=bank),
                    self.assertRaises(ReceiptConflictError),
                ):
                    store.recordBackend(
                        "turn:abc",
                        "hindsight",
                        backendId,
                        "stored",
                        bank=bank,
                        stage="capture",
                        claimToken=claim,
                    )


class ReceiptStoreOperatorApiTests(unittest.TestCase):
    """D15 operator tooling: content-free listing and evidence-gated reconcile."""

    def test_status_cli_can_list_the_newest_receipt_first(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "receipts.sqlite3"
            store = ReceiptStore(path)
            store.reserve("turn:oldest", "a" * 64)
            store.reserve("turn:newest", "b" * 64)

            result = subprocess.run(
                [
                    sys.executable,
                    "scripts/memoryGateway.py",
                    "status",
                    "--store",
                    str(path),
                    "--limit",
                    "1",
                    "--newest-first",
                ],
                cwd=Path(__file__).resolve().parents[1],
                capture_output=True,
                text=True,
                check=False,
            )

            self.assertEqual(result.returncode, 0, result.stderr)
            payload = json.loads(result.stdout)
            self.assertEqual(
                [receipt["turnKey"] for receipt in payload["receipts"]],
                ["turn:newest"],
            )

    def test_status_counts_and_list_by_status_are_content_free(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            store = ReceiptStore(Path(directory) / "receipts.sqlite3")
            store.reserve(
                "turn:aaa",
                "a" * 64,
                agentPeer="codex",
                findingSummary={"github_token": 2},
            )
            claim = store.claimStage("turn:aaa", "mutate")
            assert claim is not None
            store.setStatus("turn:aaa", "journaled", stage="mutate", claimToken=claim)
            store.setStatus(
                "turn:aaa",
                "explicit_recovery_required",
                stage="mutate",
                claimToken=claim,
            )
            store.recordBackend(
                "turn:aaa",
                "honcho",
                "honcho:" + "b" * 57,
                "attempted_unconfirmed",
                stage="mutate",
                claimToken=claim,
            )
            attemptId = store.beginMutation(
                "turn:aaa", "honcho_add", stage="mutate", claimToken=claim
            )
            store.releaseStage("turn:aaa", "mutate", claim)
            store.reserve("turn:bbb", "b" * 64)

            counts = store.statusCounts()
            self.assertEqual(counts, {"explicit_recovery_required": 1, "reserved": 1})

            rows = store.listByStatus("explicit_recovery_required")
            self.assertEqual(len(rows), 1)
            row = rows[0]
            self.assertEqual(row.turnId, "turn:aaa")
            self.assertEqual(row.agentPeer, "codex")
            self.assertEqual(row.status, "explicit_recovery_required")
            self.assertEqual(row.deletionState, "active")
            self.assertEqual(row.pendingOperation, "honcho_add")
            self.assertEqual(row.pendingAttemptId, attemptId)
            self.assertEqual(
                [
                    (backend.backend, backend.status, backend.bank)
                    for backend in row.backends
                ],
                [("honcho", "attempted_unconfirmed", None)],
            )
            self.assertIsNone(row.contentHashPreview)
            serialized = json.dumps(
                [dataclasses.asdict(summary) for summary in rows], sort_keys=True
            )
            self.assertNotIn("a" * 64, serialized)
            self.assertNotIn("github_token", serialized)

            previews = store.listByStatus(
                "explicit_recovery_required", includeContentHashPreview=True
            )
            self.assertEqual(previews[0].contentHashPreview, "a" * 8)

            byBackend = store.listByStatus(backendStatus="attempted_unconfirmed")
            self.assertEqual([summary.turnId for summary in byBackend], ["turn:aaa"])

            everything = store.listByStatus()
            self.assertEqual(
                [summary.turnId for summary in everything],
                ["turn:aaa", "turn:bbb"],
            )
            limited = store.listByStatus(limit=1)
            self.assertEqual([summary.turnId for summary in limited], ["turn:aaa"])

    def test_list_by_status_rejects_unknown_states_and_unbounded_limits(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as directory:
            store = ReceiptStore(Path(directory) / "receipts.sqlite3")
            with self.assertRaises(ValueError):
                store.listByStatus("totally-novel-state")
            with self.assertRaises(ValueError):
                store.listByStatus(backendStatus="totally-novel-state")
            for limit in (0, -5, 1001, True):
                with self.subTest(limit=limit), self.assertRaises(ValueError):
                    store.listByStatus(limit=limit)

    def test_reconcile_journal_append_requires_owner_process_evidence(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            store = ReceiptStore(Path(directory) / "receipts.sqlite3")
            store.reserve("turn:abc", "a" * 64)
            with mock.patch("memoryOs.receiptStore.time.time", return_value=100.0):
                staleClaim = store.claimStage("turn:abc", "mutate", leaseSeconds=10)
                assert staleClaim is not None
                attemptId = store.beginMutation(
                    "turn:abc",
                    "journal_append",
                    stage="mutate",
                    claimToken=staleClaim,
                )

            with mock.patch("memoryOs.receiptStore.time.time", return_value=111.0):
                currentClaim = store.claimStage("turn:abc", "mutate", leaseSeconds=10)
                assert currentClaim is not None
                with self.assertRaises(ReceiptConflictError):
                    store.reconcileMutation(
                        "turn:abc",
                        attemptId,
                        stage="mutate",
                        claimToken=currentClaim,
                    )
                with self.assertRaises(ValueError):
                    store.reconcileMutation(
                        "turn:abc",
                        attemptId,
                        stage="mutate",
                        claimToken=currentClaim,
                        evidence="looks_fine_to_me",
                    )
                self.assertIsNotNone(store.pendingMutation("turn:abc"))
                store.reconcileMutation(
                    "turn:abc",
                    attemptId,
                    stage="mutate",
                    claimToken=currentClaim,
                    evidence=JOURNAL_RECONCILE_EVIDENCE,
                )
                self.assertIsNone(store.pendingMutation("turn:abc"))

    def test_reconcile_remote_rows_refuse_owner_process_evidence(self) -> None:
        # Process-exit evidence proves only that the local client ended; a
        # remote server can accept the request and commit it later, so a
        # remote mutation row must survive the attestation and keep final
        # deletion blocked until an in-store confirmed result exists.
        cases = (
            ("hindsight_retain", "hindsight", "gateway:codex:" + "c" * 64),
            ("honcho_add", "honcho", "batch:turn:abc"),
        )
        for operation, backend, backendId in cases:
            with (
                self.subTest(operation=operation),
                tempfile.TemporaryDirectory() as directory,
            ):
                store = ReceiptStore(Path(directory) / "receipts.sqlite3")
                store.reserve("turn:abc", "a" * 64)
                with mock.patch("memoryOs.receiptStore.time.time", return_value=100.0):
                    staleClaim = store.claimStage("turn:abc", "mutate", leaseSeconds=10)
                    assert staleClaim is not None
                    store.recordBackend(
                        "turn:abc",
                        backend,
                        backendId,
                        (
                            "upsert_unconfirmed"
                            if backend == "hindsight"
                            else "attempted_unconfirmed"
                        ),
                        bank="experiences" if backend == "hindsight" else None,
                        stage="mutate",
                        claimToken=staleClaim,
                    )
                    attemptId = store.beginMutation(
                        "turn:abc",
                        operation,
                        stage="mutate",
                        claimToken=staleClaim,
                    )

                with mock.patch("memoryOs.receiptStore.time.time", return_value=111.0):
                    currentClaim = store.claimStage(
                        "turn:abc", "mutate", leaseSeconds=10
                    )
                    assert currentClaim is not None
                    for evidence in (None, JOURNAL_RECONCILE_EVIDENCE):
                        with self.assertRaises(ReceiptConflictError):
                            store.reconcileMutation(
                                "turn:abc",
                                attemptId,
                                stage="mutate",
                                claimToken=currentClaim,
                                evidence=evidence,
                            )
                    self.assertIsNotNone(store.pendingMutation("turn:abc"))
                    store.markDeletion(
                        "turn:abc",
                        "deletion_pending",
                        stage="mutate",
                        claimToken=currentClaim,
                    )
                    with self.assertRaises(ReceiptConflictError):
                        store.markDeletion(
                            "turn:abc",
                            "deleted",
                            stage="mutate",
                            claimToken=currentClaim,
                        )

    def test_reconcile_remote_row_clears_only_after_confirmed_backend_result(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as directory:
            store = ReceiptStore(Path(directory) / "receipts.sqlite3")
            store.reserve("turn:abc", "a" * 64)
            with mock.patch("memoryOs.receiptStore.time.time", return_value=100.0):
                staleClaim = store.claimStage("turn:abc", "mutate", leaseSeconds=10)
                assert staleClaim is not None
                store.recordBackend(
                    "turn:abc",
                    "honcho",
                    "batch:turn:abc",
                    "attempted_unconfirmed",
                    stage="mutate",
                    claimToken=staleClaim,
                )
                attemptId = store.beginMutation(
                    "turn:abc",
                    "honcho_add",
                    stage="mutate",
                    claimToken=staleClaim,
                )

            with mock.patch("memoryOs.receiptStore.time.time", return_value=111.0):
                currentClaim = store.claimStage("turn:abc", "mutate", leaseSeconds=10)
                assert currentClaim is not None
                store.recordBackend(
                    "turn:abc",
                    "honcho",
                    "batch:turn:abc",
                    "stored",
                    stage="mutate",
                    claimToken=currentClaim,
                )
                store.reconcileMutation(
                    "turn:abc",
                    attemptId,
                    stage="mutate",
                    claimToken=currentClaim,
                )
                self.assertIsNone(store.pendingMutation("turn:abc"))


# The receipt and backend transition tables exactly as the P5 integration
# audit and P6 reviews froze them. The doctrine approval consumer may only
# add edges and states; every edge below must still hold.
_REVIEWED_RECEIPT_TRANSITIONS = {
    "reserved": {
        "reserved",
        "filtered",
        "quarantined",
        "capture_failed",
        "journaled",
        "stored_journal_only",
        "stored",
        "stored_with_backend_errors",
        "explicit_recovery_required",
        "deletion_pending",
        "deleted",
    },
    "filtered": {"filtered", "deletion_pending", "deleted"},
    "quarantined": {"quarantined", "deletion_pending", "deleted"},
    "capture_failed": {"capture_failed", "journaled", "deletion_pending"},
    "journaled": {
        "journaled",
        "stored_journal_only",
        "stored",
        "stored_with_backend_errors",
        "explicit_recovery_required",
        "deletion_pending",
    },
    "stored_with_backend_errors": {
        "stored_with_backend_errors",
        "stored",
        "explicit_recovery_required",
        "deletion_pending",
    },
    "explicit_recovery_required": {
        "explicit_recovery_required",
        "deletion_pending",
    },
    "stored": {"stored", "deletion_pending"},
    "stored_journal_only": {"stored_journal_only", "deletion_pending"},
    "deletion_pending": {"deletion_pending", "deleted"},
    "deleted": {"deleted"},
}
_REVIEWED_BACKEND_TRANSITIONS = {
    "confirmation_required": {
        "confirmation_required",
        "intended",
        "stored",
        "hard_rejected",
        "target_absent",
    },
    "intended": {
        "intended",
        "stored",
        "upsert_unconfirmed",
        "hard_rejected",
        "target_absent",
        "delete_unconfirmed",
        "delete_hard_rejected",
        "deleted",
    },
    "upsert_unconfirmed": {
        "upsert_unconfirmed",
        "stored",
        "hard_rejected",
        "target_absent",
        "delete_unconfirmed",
        "delete_hard_rejected",
        "deleted",
    },
    "attempted_unconfirmed": {
        "attempted_unconfirmed",
        "stored",
        "unsupported_exactly",
    },
    "stored": {
        "stored",
        "delete_unconfirmed",
        "delete_hard_rejected",
        "deleted",
        "unsupported_exactly",
    },
    "hard_rejected": {
        "hard_rejected",
        "delete_unconfirmed",
        "delete_hard_rejected",
        "deleted",
    },
    "delete_unconfirmed": {
        "delete_unconfirmed",
        "delete_hard_rejected",
        "deleted",
    },
    "delete_hard_rejected": {"delete_hard_rejected"},
    "target_absent": {"target_absent"},
    "deleted": {"deleted"},
    "unsupported_exactly": {"unsupported_exactly"},
    "unavailable": {"unavailable", "upsert_unconfirmed", "stored", "deleted"},
}
# The only edges the doctrine approval consumer added.
_ADDED_RECEIPT_EDGES = {
    ("stored_journal_only", "stored"),
    ("stored_journal_only", "stored_with_backend_errors"),
    ("stored_journal_only", "explicit_recovery_required"),
    ("stored", "stored_with_backend_errors"),
    ("stored", "explicit_recovery_required"),
}
_ADDED_BACKEND_EDGES = {
    ("confirmation_required", "owner_rejected"),
    ("owner_rejected", "owner_rejected"),
}


class DoctrineApprovalStateTests(unittest.TestCase):
    """Store-level contract for the owner doctrine approval consumer."""

    def _queuedDoctrine(
        self, store: ReceiptStore, turnId: str = "turn:abc"
    ) -> tuple[str, str]:
        store.reserve(turnId, "a" * 64, agentPeer="codex")
        claim = store.claimStage(turnId, "mutate")
        assert claim is not None
        store.setStatus(turnId, "journaled", stage="mutate", claimToken=claim)
        store.setStatus(turnId, "stored_journal_only", stage="mutate", claimToken=claim)
        store.recordBackend(
            turnId,
            "hindsight",
            "gateway:codex:abc",
            "confirmation_required",
            bank="doctrine",
            kind="rule",
            stage="mutate",
            claimToken=claim,
        )
        return turnId, claim

    def test_transition_tables_changed_only_additively(self) -> None:
        for source, targets in _REVIEWED_RECEIPT_TRANSITIONS.items():
            for target in targets:
                with self.subTest(receipt=(source, target)):
                    self.assertTrue(
                        ReceiptStore._receiptTransitionAllowed(source, target)
                    )
        for source, targets in _REVIEWED_BACKEND_TRANSITIONS.items():
            for target in targets:
                with self.subTest(backend=(source, target)):
                    self.assertTrue(
                        ReceiptStore._backendTransitionAllowed(source, target)
                    )
        for source, target in _ADDED_RECEIPT_EDGES:
            self.assertTrue(ReceiptStore._receiptTransitionAllowed(source, target))
        for source, target in _ADDED_BACKEND_EDGES:
            self.assertTrue(ReceiptStore._backendTransitionAllowed(source, target))
        # No edge outside the reviewed table plus the documented additions.
        actualReceiptEdges = {
            (source, target)
            for source, targets in receiptStoreModule._RECEIPT_TRANSITIONS.items()
            for target in targets
        }
        reviewedReceiptEdges = {
            (source, target)
            for source, targets in _REVIEWED_RECEIPT_TRANSITIONS.items()
            for target in targets
        }
        self.assertEqual(
            actualReceiptEdges, reviewedReceiptEdges | _ADDED_RECEIPT_EDGES
        )
        actualBackendEdges = {
            (source, target)
            for source, targets in receiptStoreModule._BACKEND_TRANSITIONS.items()
            for target in targets
        }
        reviewedBackendEdges = {
            (source, target)
            for source, targets in _REVIEWED_BACKEND_TRANSITIONS.items()
            for target in targets
        }
        self.assertEqual(
            actualBackendEdges, reviewedBackendEdges | _ADDED_BACKEND_EDGES
        )
        self.assertEqual(
            set(receiptStoreModule._RECEIPT_STATUSES),
            set(_REVIEWED_RECEIPT_TRANSITIONS),
        )
        self.assertEqual(
            set(receiptStoreModule._BACKEND_STATUSES),
            set(_REVIEWED_BACKEND_TRANSITIONS) | {"owner_rejected"},
        )
        # owner_rejected is terminal and reachable only from the queue.
        self.assertEqual(
            {
                source
                for source in receiptStoreModule._BACKEND_TRANSITIONS
                if ReceiptStore._backendTransitionAllowed(source, "owner_rejected")
            },
            {"confirmation_required", "owner_rejected"},
        )
        self.assertEqual(
            receiptStoreModule._BACKEND_TRANSITIONS["owner_rejected"],
            {"owner_rejected"},
        )

    def test_owner_rejected_is_terminal_and_requires_a_closed_reason(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            store = ReceiptStore(Path(directory) / "receipts.sqlite3")
            turnId, claim = self._queuedDoctrine(store)

            for badReason in (None, "because", "not durable", "x" * 200):
                with self.subTest(reason=badReason), self.assertRaises(ValueError):
                    store.recordBackend(
                        turnId,
                        "hindsight",
                        "gateway:codex:abc",
                        "owner_rejected",
                        bank="doctrine",
                        rejectionReason=badReason,
                        stage="mutate",
                        claimToken=claim,
                    )
            with self.assertRaises(ValueError):
                # A reason only accompanies the owner_rejected state.
                store.recordBackend(
                    turnId,
                    "hindsight",
                    "gateway:codex:abc",
                    "confirmation_required",
                    bank="doctrine",
                    rejectionReason="wrong_class",
                    stage="mutate",
                    claimToken=claim,
                )
            queued = store.get(turnId)
            assert queued is not None
            self.assertEqual(queued.backends[0].status, "confirmation_required")
            self.assertIsNone(queued.backends[0].rejectionReason)

            store.recordBackend(
                turnId,
                "hindsight",
                "gateway:codex:abc",
                "owner_rejected",
                bank="doctrine",
                rejectionReason="wrong_class",
                stage="mutate",
                claimToken=claim,
            )
            rejected = store.get(turnId)
            assert rejected is not None
            self.assertEqual(rejected.backends[0].status, "owner_rejected")
            self.assertEqual(rejected.backends[0].rejectionReason, "wrong_class")
            self.assertEqual(rejected.backends[0].kind, "rule")
            self.assertEqual(rejected.status, "stored_journal_only")

            for regression in (
                "confirmation_required",
                "intended",
                "stored",
                "upsert_unconfirmed",
                "hard_rejected",
                "target_absent",
                "deleted",
                "delete_unconfirmed",
            ):
                with (
                    self.subTest(regression=regression),
                    self.assertRaises(ReceiptConflictError),
                ):
                    store.recordBackend(
                        turnId,
                        "hindsight",
                        "gateway:codex:abc",
                        regression,
                        bank="doctrine",
                        stage="mutate",
                        claimToken=claim,
                    )
            with self.assertRaises(ReceiptConflictError):
                # The recorded reason is immutable.
                store.recordBackend(
                    turnId,
                    "hindsight",
                    "gateway:codex:abc",
                    "owner_rejected",
                    bank="doctrine",
                    rejectionReason="other",
                    stage="mutate",
                    claimToken=claim,
                )

            # A rejected candidate is not an unresolved write: the turn can
            # still be forgotten and its deletion can complete.
            store.markDeletion(
                turnId, "deletion_pending", stage="mutate", claimToken=claim
            )
            store.markDeletion(turnId, "deleted", stage="mutate", claimToken=claim)
            deleted = store.get(turnId)
            assert deleted is not None
            self.assertEqual(deleted.deletionState, "deleted")
            self.assertEqual(deleted.backends[0].status, "owner_rejected")

    def test_owner_rejected_is_unreachable_from_non_queue_states(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            store = ReceiptStore(Path(directory) / "receipts.sqlite3")
            for index, state in enumerate(
                ("intended", "upsert_unconfirmed", "stored", "hard_rejected")
            ):
                turnId = f"turn:{index}"
                store.reserve(turnId, "a" * 64)
                claim = store.claimStage(turnId, "mutate")
                assert claim is not None
                store.recordBackend(
                    turnId,
                    "hindsight",
                    "gateway:codex:abc",
                    state,
                    bank="doctrine",
                    stage="mutate",
                    claimToken=claim,
                )
                with self.subTest(state=state), self.assertRaises(ReceiptConflictError):
                    store.recordBackend(
                        turnId,
                        "hindsight",
                        "gateway:codex:abc",
                        "owner_rejected",
                        bank="doctrine",
                        rejectionReason="other",
                        stage="mutate",
                        claimToken=claim,
                    )

    def test_promotion_kind_is_closed_immutable_and_preserved(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            store = ReceiptStore(Path(directory) / "receipts.sqlite3")
            store.reserve("turn:abc", "a" * 64)
            claim = store.claimStage("turn:abc", "mutate")
            assert claim is not None
            for badKind in ("", "doctrine", "Rule", "rule extra", "x" * 200):
                with self.subTest(kind=badKind), self.assertRaises(ValueError):
                    store.recordBackend(
                        "turn:abc",
                        "hindsight",
                        "gateway:codex:abc",
                        "confirmation_required",
                        bank="doctrine",
                        kind=badKind,
                        stage="mutate",
                        claimToken=claim,
                    )
            store.recordBackend(
                "turn:abc",
                "hindsight",
                "gateway:codex:abc",
                "confirmation_required",
                bank="doctrine",
                kind="preference",
                stage="mutate",
                claimToken=claim,
            )
            with self.assertRaises(ReceiptConflictError):
                store.recordBackend(
                    "turn:abc",
                    "hindsight",
                    "gateway:codex:abc",
                    "intended",
                    bank="doctrine",
                    kind="rule",
                    stage="mutate",
                    claimToken=claim,
                )
            store.recordBackend(
                "turn:abc",
                "hindsight",
                "gateway:codex:abc",
                "intended",
                bank="doctrine",
                stage="mutate",
                claimToken=claim,
            )
            store.recordBackend(
                "turn:abc",
                "hindsight",
                "gateway:codex:abc",
                "stored",
                bank="doctrine",
                kind="preference",
                stage="mutate",
                claimToken=claim,
            )
            receipt = store.get("turn:abc")
            assert receipt is not None
            self.assertEqual(receipt.backends[0].status, "stored")
            self.assertEqual(receipt.backends[0].kind, "preference")
            self.assertIsNone(receipt.backends[0].rejectionReason)

    def test_listing_and_counts_expose_queue_states_content_free(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            store = ReceiptStore(Path(directory) / "receipts.sqlite3")
            queued, queuedClaim = self._queuedDoctrine(store, "turn:queued")
            store.releaseStage(queued, "mutate", queuedClaim)
            rejected, rejectedClaim = self._queuedDoctrine(store, "turn:rejected")
            store.recordBackend(
                rejected,
                "hindsight",
                "gateway:codex:abc",
                "owner_rejected",
                bank="doctrine",
                rejectionReason="duplicate",
                stage="mutate",
                claimToken=rejectedClaim,
            )
            store.releaseStage(rejected, "mutate", rejectedClaim)

            pending = store.listByStatus(backendStatus="confirmation_required")
            self.assertEqual([row.turnId for row in pending], ["turn:queued"])
            backend = pending[0].backends[0]
            self.assertEqual(backend.backendId, "gateway:codex:abc")
            self.assertEqual(backend.kind, "rule")
            self.assertIsNone(backend.rejectionReason)
            rejectedRows = store.listByStatus(backendStatus="owner_rejected")
            self.assertEqual([row.turnId for row in rejectedRows], ["turn:rejected"])
            self.assertEqual(rejectedRows[0].backends[0].rejectionReason, "duplicate")
            self.assertEqual(store.statusCounts(), {"stored_journal_only": 2})
            self.assertEqual(
                store.backendStatusCounts("hindsight"),
                {"confirmation_required": 1, "owner_rejected": 1},
            )
            self.assertEqual(store.backendStatusCounts("honcho"), {})
            with self.assertRaises(ValueError):
                store.backendStatusCounts("not a backend")
            serialized = json.dumps(
                [dataclasses.asdict(row) for row in pending + rejectedRows],
                sort_keys=True,
            )
            self.assertNotIn("a" * 64, serialized)

    def test_legacy_backend_schema_gains_the_content_free_columns(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "receipts.sqlite3"
            with sqlite3.connect(path) as connection:
                connection.executescript(
                    """
                    CREATE TABLE receipts (
                        turn_id TEXT PRIMARY KEY,
                        agent_peer TEXT,
                        content_hash TEXT,
                        policy_version TEXT NOT NULL,
                        filter_version TEXT NOT NULL,
                        filter_action TEXT NOT NULL,
                        finding_summary TEXT,
                        created_at TEXT NOT NULL,
                        updated_at TEXT NOT NULL,
                        status TEXT NOT NULL,
                        deletion_state TEXT NOT NULL,
                        deleted_at TEXT
                    );
                    CREATE TABLE backend_receipts (
                        turn_id TEXT NOT NULL,
                        backend TEXT NOT NULL,
                        backend_id TEXT NOT NULL,
                        bank TEXT,
                        status TEXT NOT NULL,
                        created_at TEXT NOT NULL,
                        updated_at TEXT NOT NULL,
                        operation_id TEXT,
                        PRIMARY KEY (turn_id, backend)
                    );
                    INSERT INTO receipts VALUES (
                        'turn:legacy', 'codex', NULL, '2', '5', 'accepted', NULL,
                        '2026-08-30T00:00:00+00:00', '2026-08-30T00:00:00+00:00',
                        'stored_journal_only', 'active', NULL
                    );
                    INSERT INTO backend_receipts VALUES (
                        'turn:legacy', 'hindsight', 'gateway:codex:legacy',
                        'doctrine', 'confirmation_required',
                        '2026-08-30T00:00:00+00:00', '2026-08-30T00:00:00+00:00',
                        NULL
                    );
                    """
                )
            path.chmod(0o600)

            store = ReceiptStore(path)

            receipt = store.get("turn:legacy")
            assert receipt is not None
            self.assertEqual(receipt.backends[0].status, "confirmation_required")
            self.assertIsNone(receipt.backends[0].kind)
            self.assertIsNone(receipt.backends[0].rejectionReason)
            listed = store.listByStatus(backendStatus="confirmation_required")
            self.assertEqual(listed[0].backends[0].backendId, "gateway:codex:legacy")
            self.assertIsNone(listed[0].backends[0].kind)


class DefaultReceiptPathTests(unittest.TestCase):
    """The receipt database follows the host's application data directory, so
    the same code serves the Mac, the Linux rig, and the EC2 gateway."""

    def test_default_path_follows_the_host_data_directory(self) -> None:
        from memoryOs.encryptedJournal import applicationSupportDirectory

        self.assertEqual(
            receiptStoreModule.DEFAULT_RECEIPT_PATH,
            applicationSupportDirectory() / "receipts.sqlite3",
        )

    def test_each_platform_keeps_its_own_reviewed_path(self) -> None:
        from memoryOs.encryptedJournal import applicationSupportDirectory

        home = Path("/private/tmp/[TEST_HOME]")
        self.assertEqual(
            applicationSupportDirectory(home, platform="darwin") / "receipts.sqlite3",
            home / "Library/Application Support/memoryOs/receipts.sqlite3",
        )
        self.assertEqual(
            applicationSupportDirectory(home, platform="linux") / "receipts.sqlite3",
            home / ".local/share/memoryOs/receipts.sqlite3",
        )


if __name__ == "__main__":
    unittest.main()
