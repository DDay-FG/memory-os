from __future__ import annotations

import fcntl
import json
import os
import re
import sqlite3
import stat
import time
import uuid
from collections.abc import Iterator, Mapping
from contextlib import closing, contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Final

from .encryptedJournal import applicationSupportDirectory

DEFAULT_RECEIPT_PATH: Final = applicationSupportDirectory() / "receipts.sqlite3"
_HASH_PATTERN: Final = re.compile(r"[0-9a-fA-F]{64}\Z")
_TOKEN_PATTERN: Final = re.compile(r"[A-Za-z0-9_.:-]{1,128}\Z")
_IDENTIFIER_PATTERN: Final = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:/-]{0,127}\Z")
_SECRET_LIKE_PATTERN: Final = re.compile(
    r"(?:secret|password|passwd|api[_-]?key|authorization|cookie|"
    r"github_pat_|gh[pousr]_|sk-(?:proj-)?|xox[baprs]-)",
    re.IGNORECASE,
)
_FILTER_ACTIONS: Final = frozenset({"accepted", "redacted", "quarantined"})
_RECEIPT_STATUSES: Final = frozenset(
    {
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
    }
)
_BACKEND_STATUSES: Final = frozenset(
    {
        "confirmation_required",
        "intended",
        "upsert_unconfirmed",
        "attempted_unconfirmed",
        "stored",
        "hard_rejected",
        "delete_unconfirmed",
        "delete_hard_rejected",
        "deleted",
        "target_absent",
        "unsupported_exactly",
        "unavailable",
        "owner_rejected",
    }
)
# Content-free promotion classes a Hindsight backend row may carry; the
# doctrine approval consumer compares the persisted class against the class
# the current policy recomputes from the encrypted journal record.
PROMOTION_KINDS: Final = frozenset({"rule", "preference", "correction"})
# Closed owner vocabulary for declining a queued doctrine candidate. The
# reason is metadata about the decision, never about the candidate text.
DOCTRINE_REJECTION_REASONS: Final = frozenset(
    {"not_durable", "wrong_class", "sensitive", "duplicate", "other"}
)
_DELETION_STATES: Final = frozenset({"active", "deletion_pending", "deleted"})
_DELETION_TRANSITIONS: Final = {
    "active": {"deletion_pending", "deleted"},
    "deletion_pending": {"deletion_pending", "deleted"},
    "deleted": {"deleted"},
}
_RECEIPT_TRANSITIONS: Final = {
    "reserved": _RECEIPT_STATUSES,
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
    # An owner-approved doctrine retain is the only path that advances a
    # settled receipt label: stored on success, stored_with_backend_errors on
    # a hard rejection, explicit_recovery_required on an uncertain outcome.
    "stored": {
        "stored",
        "stored_with_backend_errors",
        "explicit_recovery_required",
        "deletion_pending",
    },
    "stored_journal_only": {
        "stored_journal_only",
        "stored",
        "stored_with_backend_errors",
        "explicit_recovery_required",
        "deletion_pending",
    },
    "deletion_pending": {"deletion_pending", "deleted"},
    "deleted": {"deleted"},
}
_BACKEND_TRANSITIONS: Final = {
    "confirmation_required": {
        "confirmation_required",
        "intended",
        "stored",
        "hard_rejected",
        "target_absent",
        "owner_rejected",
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
    # Terminal: the owner declined the queued candidate. Nothing was written
    # to the backend, so like target_absent it is outside the unresolved-write
    # set and a later forget has no document to delete.
    "owner_rejected": {"owner_rejected"},
}
_FINDING_KINDS: Final = frozenset(
    {
        "aws_access_key_id",
        "cookie",
        "explicit_credential",
        "github_token",
        "high_entropy_credential",
        "input_too_large",
        "openai_api_key",
        "private_key",
        "slack_token",
    }
)
_MAX_RECEIPT_DATABASE_BYTES: Final = 64 * 1024 * 1024
_MAX_STATUS_LIST_LIMIT: Final = 1000
_CONTENT_HASH_PREVIEW_CHARS: Final = 8
# The operator's attestation that the process holding a journal_append
# attempt has exited; only local journal writes are settled by it. It never
# clears a remote attempt: a remote server can accept a request and commit
# it after the local client dies, so remote rows require an in-store
# confirmed backend result. The store cannot verify process state; the
# operator tooling documents how to.
JOURNAL_RECONCILE_EVIDENCE: Final = "owner_process_ended"


class ReceiptStoreError(RuntimeError):
    pass


class ReceiptConflictError(ReceiptStoreError):
    pass


class ReceiptNotFoundError(ReceiptStoreError):
    pass


@dataclass(frozen=True, slots=True)
class BackendReceipt:
    backend: str
    backendId: str
    bank: str | None
    status: str
    createdAt: str
    updatedAt: str
    operationId: str | None = None
    kind: str | None = None
    rejectionReason: str | None = None


@dataclass(frozen=True, slots=True)
class MutationAttempt:
    turnId: str
    operation: str
    attemptId: str


@dataclass(frozen=True, slots=True)
class FilterFindingReceipt:
    kind: str
    count: int


@dataclass(frozen=True, slots=True)
class BackendStatusSummary:
    backend: str
    status: str
    bank: str | None
    operationId: str | None
    createdAt: str
    updatedAt: str
    backendId: str | None = None
    kind: str | None = None
    rejectionReason: str | None = None


@dataclass(frozen=True, slots=True)
class ReceiptStatusSummary:
    turnId: str
    agentPeer: str | None
    status: str
    deletionState: str
    createdAt: str
    updatedAt: str
    pendingOperation: str | None
    pendingAttemptId: str | None
    backends: tuple[BackendStatusSummary, ...]
    contentHashPreview: str | None


@dataclass(frozen=True, slots=True)
class Receipt:
    turnId: str
    agentPeer: str | None
    contentHash: str | None
    policyVersion: str
    filterVersion: str
    filterAction: str
    findingSummary: tuple[FilterFindingReceipt, ...]
    createdAt: str
    updatedAt: str
    status: str
    deletionState: str
    deletedAt: str | None
    backends: tuple[BackendReceipt, ...]


class ReceiptStore:
    """Store content-free capture and backend delivery receipts in SQLite."""

    def __init__(self, path: Path | str = DEFAULT_RECEIPT_PATH) -> None:
        candidate = Path(path)
        try:
            if not candidate.is_absolute() or not candidate.name:
                raise ReceiptStoreError("receipt database path is invalid")
            parent = candidate.parent.resolve(strict=True)
        except OSError as error:
            raise ReceiptStoreError("receipt storage is unavailable") from error
        self._path = parent / candidate.name
        try:
            parentDetails = parent.stat()
        except OSError as error:
            raise ReceiptStoreError("receipt storage is unavailable") from error
        if (
            not stat.S_ISDIR(parentDetails.st_mode)
            or parentDetails.st_uid != os.getuid()
            or stat.S_IMODE(parentDetails.st_mode) & 0o077
        ):
            raise ReceiptStoreError("receipt storage is unavailable")
        self._initialize()

    def reserve(
        self,
        turnId: str,
        contentHash: str,
        *,
        policyVersion: str = "1",
        filterVersion: str = "1",
        filterAction: str = "accepted",
        findingSummary: Mapping[str, int] | None = None,
        agentPeer: str | None = None,
    ) -> bool:
        self._validateIdentifier("turnId", turnId, maxLength=128)
        if not _HASH_PATTERN.fullmatch(contentHash):
            raise ValueError("contentHash must be a SHA-256 hexadecimal digest")
        self._validateToken("policyVersion", policyVersion)
        self._validateToken("filterVersion", filterVersion)
        if filterAction not in _FILTER_ACTIONS:
            raise ValueError("filterAction is unsupported")
        if agentPeer is not None:
            self._validateToken("agentPeer", agentPeer)
        encodedFindingSummary = self._encodeFindingSummary(findingSummary or {})
        now = self._now()

        with self._database() as connection:
            cursor = connection.execute(
                """
                INSERT OR IGNORE INTO receipts (
                    turn_id, agent_peer, content_hash, policy_version, filter_version,
                    filter_action, finding_summary, created_at, updated_at,
                    status, deletion_state, deleted_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'reserved', 'active', NULL)
                """,
                (
                    turnId,
                    agentPeer,
                    contentHash.lower(),
                    policyVersion,
                    filterVersion,
                    filterAction,
                    encodedFindingSummary,
                    now,
                    now,
                ),
            )
            if cursor.rowcount == 1:
                return True
            existing = connection.execute(
                """
                SELECT agent_peer, content_hash, policy_version, filter_version,
                       filter_action, finding_summary
                FROM receipts WHERE turn_id = ?
                """,
                (turnId,),
            ).fetchone()
            expected = (
                agentPeer,
                contentHash.lower(),
                policyVersion,
                filterVersion,
                filterAction,
                encodedFindingSummary,
            )
            if existing is None or existing != expected:
                raise ReceiptConflictError(
                    "turnId is already reserved with different immutable metadata"
                )
            return False

    def recordBackend(
        self,
        turnId: str,
        backend: str,
        backendId: str,
        status: str,
        *,
        bank: str | None = None,
        stage: str,
        claimToken: str,
        operationId: str | None = None,
        kind: str | None = None,
        rejectionReason: str | None = None,
    ) -> None:
        self._validateIdentifier("turnId", turnId, maxLength=128)
        self._validateToken("backend", backend)
        self._validateIdentifier("backendId", backendId, maxLength=1024)
        if status not in _BACKEND_STATUSES:
            raise ValueError("backend status is unsupported")
        if bank is not None:
            self._validateToken("bank", bank)
        if operationId is not None:
            self._validateToken("operationId", operationId)
        if kind is not None and kind not in PROMOTION_KINDS:
            raise ValueError("promotion kind is unsupported")
        if rejectionReason is not None and rejectionReason not in (
            DOCTRINE_REJECTION_REASONS
        ):
            raise ValueError("rejection reason is unsupported")
        if (rejectionReason is None) != (status != "owner_rejected"):
            raise ValueError("rejection reason accompanies exactly owner_rejected")
        now = self._now()
        with self._database() as connection:
            self._requireReceipt(connection, turnId)
            self._requireActiveClaim(connection, turnId, stage, claimToken)
            existing = connection.execute(
                """
                SELECT backend_id, bank, status, promotion_kind, rejection_reason
                FROM backend_receipts WHERE turn_id = ? AND backend = ?
                """,
                (turnId, backend),
            ).fetchone()
            if existing is not None:
                if (
                    existing[0] != backendId
                    or existing[1] != bank
                    or (kind is not None and existing[3] not in {None, kind})
                    or (
                        rejectionReason is not None
                        and existing[4] not in {None, rejectionReason}
                    )
                ):
                    raise ReceiptConflictError("backend identity is immutable")
                if not self._backendTransitionAllowed(existing[2], status):
                    raise ReceiptConflictError(
                        "backend status transition is not allowed"
                    )
            connection.execute(
                """
                INSERT INTO backend_receipts (
                    turn_id, backend, backend_id, bank, status, created_at,
                    updated_at, operation_id, promotion_kind, rejection_reason
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(turn_id, backend) DO UPDATE SET
                    backend_id = excluded.backend_id,
                    bank = COALESCE(excluded.bank, backend_receipts.bank),
                    status = excluded.status,
                    updated_at = excluded.updated_at,
                    operation_id = COALESCE(
                        excluded.operation_id, backend_receipts.operation_id
                    ),
                    promotion_kind = COALESCE(
                        excluded.promotion_kind, backend_receipts.promotion_kind
                    ),
                    rejection_reason = COALESCE(
                        excluded.rejection_reason, backend_receipts.rejection_reason
                    )
                """,
                (
                    turnId,
                    backend,
                    backendId,
                    bank,
                    status,
                    now,
                    now,
                    operationId,
                    kind,
                    rejectionReason,
                ),
            )
            connection.execute(
                "UPDATE receipts SET updated_at = ? WHERE turn_id = ?",
                (now, turnId),
            )

    def setStatus(
        self, turnId: str, status: str, *, stage: str, claimToken: str
    ) -> None:
        self._validateIdentifier("turnId", turnId, maxLength=128)
        if status not in _RECEIPT_STATUSES:
            raise ValueError("receipt status is unsupported")
        now = self._now()
        with self._database() as connection:
            self._requireActiveClaim(connection, turnId, stage, claimToken)
            existing = connection.execute(
                "SELECT status FROM receipts WHERE turn_id = ?", (turnId,)
            ).fetchone()
            if existing is None:
                raise ReceiptNotFoundError("turnId is not reserved")
            if not self._receiptTransitionAllowed(existing[0], status):
                raise ReceiptConflictError("receipt status transition is not allowed")
            cursor = connection.execute(
                "UPDATE receipts SET status = ?, updated_at = ? WHERE turn_id = ?",
                (status, now, turnId),
            )
            if cursor.rowcount != 1:
                raise ReceiptNotFoundError("turnId is not reserved")

    def markDeletion(
        self, turnId: str, deletionState: str, *, stage: str, claimToken: str
    ) -> None:
        self._validateIdentifier("turnId", turnId, maxLength=128)
        if deletionState not in _DELETION_STATES - {"active"}:
            raise ValueError("deletion state is unsupported")
        now = self._now()
        deletedAt = None if deletionState == "deletion_pending" else now
        with self._database() as connection:
            self._requireActiveClaim(connection, turnId, stage, claimToken)
            existing = connection.execute(
                "SELECT deletion_state, status FROM receipts WHERE turn_id = ?",
                (turnId,),
            ).fetchone()
            if existing is None:
                raise ReceiptNotFoundError("turnId is not reserved")
            if deletionState not in _DELETION_TRANSITIONS.get(
                existing[0], frozenset()
            ) or not self._receiptTransitionAllowed(existing[1], deletionState):
                raise ReceiptConflictError("deletion transition is not allowed")
            if deletionState == "deleted":
                unresolved = connection.execute(
                    """
                    SELECT 1 FROM mutation_attempts WHERE turn_id = ?
                    UNION ALL
                    SELECT 1 FROM backend_receipts
                    WHERE turn_id = ?
                      AND status IN (
                          'intended', 'upsert_unconfirmed', 'attempted_unconfirmed'
                      )
                    LIMIT 1
                    """,
                    (turnId, turnId),
                ).fetchone()
                if unresolved is not None:
                    raise ReceiptConflictError(
                        "unresolved mutation prevents completed deletion"
                    )
            if deletionState == "deleted":
                # A completed deletion must not keep a confirmation oracle for
                # the raw turn content or its filter findings.
                cursor = connection.execute(
                    """
                    UPDATE receipts
                    SET status = ?, deletion_state = ?, deleted_at = ?,
                        updated_at = ?, content_hash = NULL, finding_summary = NULL
                    WHERE turn_id = ?
                    """,
                    (deletionState, deletionState, deletedAt, now, turnId),
                )
            else:
                cursor = connection.execute(
                    """
                    UPDATE receipts
                    SET status = ?, deletion_state = ?, deleted_at = ?, updated_at = ?
                    WHERE turn_id = ?
                    """,
                    (deletionState, deletionState, deletedAt, now, turnId),
                )
            if cursor.rowcount != 1:
                raise ReceiptNotFoundError("turnId is not reserved")

    def get(self, turnId: str) -> Receipt | None:
        self._validateIdentifier("turnId", turnId, maxLength=128)
        with self._readDatabase() as connection:
            row = connection.execute(
                """
                SELECT turn_id, agent_peer, content_hash, policy_version, filter_version,
                       filter_action, finding_summary, created_at, updated_at,
                       status, deletion_state, deleted_at
                FROM receipts WHERE turn_id = ?
                """,
                (turnId,),
            ).fetchone()
            if row is None:
                return None
            backendRows = connection.execute(
                """
                SELECT backend, backend_id, bank, status, created_at, updated_at,
                       operation_id, promotion_kind, rejection_reason
                FROM backend_receipts WHERE turn_id = ? ORDER BY backend
                """,
                (turnId,),
            ).fetchall()
        backends = tuple(BackendReceipt(*backendRow) for backendRow in backendRows)
        findingSummary = tuple(
            FilterFindingReceipt(kind, count)
            for kind, count in (
                json.loads(row[6]) if row[6] is not None else {}
            ).items()
        )
        return Receipt(*row[:6], findingSummary, *row[7:], backends)

    def claimStage(
        self, turnId: str, stage: str, *, leaseSeconds: float = 30.0
    ) -> str | None:
        self._validateIdentifier("turnId", turnId, maxLength=128)
        self._validateToken("stage", stage)
        if leaseSeconds <= 0:
            raise ValueError("leaseSeconds must be positive")
        claimToken = uuid.uuid4().hex
        now = time.time()
        with self._database() as connection:
            self._requireReceipt(connection, turnId)
            cursor = connection.execute(
                """
                INSERT INTO stage_claims (turn_id, stage, claim_token, expires_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(turn_id, stage) DO UPDATE SET
                    claim_token = excluded.claim_token,
                    expires_at = excluded.expires_at
                WHERE stage_claims.expires_at <= ?
                """,
                (turnId, stage, claimToken, now + leaseSeconds, now),
            )
        return claimToken if cursor.rowcount == 1 else None

    def releaseStage(self, turnId: str, stage: str, claimToken: str) -> None:
        self._validateIdentifier("turnId", turnId, maxLength=128)
        self._validateToken("stage", stage)
        self._validateToken("claimToken", claimToken)
        with self._database() as connection:
            connection.execute(
                "DELETE FROM stage_claims WHERE turn_id = ? AND stage = ? AND claim_token = ?",
                (turnId, stage, claimToken),
            )

    def renewStage(
        self,
        turnId: str,
        stage: str,
        claimToken: str,
        *,
        leaseSeconds: float = 30.0,
    ) -> bool:
        if leaseSeconds <= 0:
            raise ValueError("leaseSeconds must be positive")
        now = time.time()
        with self._database() as connection:
            cursor = connection.execute(
                """
                UPDATE stage_claims SET expires_at = ?
                WHERE turn_id = ? AND stage = ? AND claim_token = ? AND expires_at > ?
                """,
                (now + leaseSeconds, turnId, stage, claimToken, now),
            )
        return cursor.rowcount == 1

    def beginMutation(
        self,
        turnId: str,
        operation: str,
        *,
        stage: str,
        claimToken: str,
    ) -> str:
        self._validateIdentifier("turnId", turnId, maxLength=128)
        self._validateToken("operation", operation)
        attemptId = uuid.uuid4().hex
        with self._database() as connection:
            self._requireActiveClaim(connection, turnId, stage, claimToken)
            if (
                connection.execute(
                    "SELECT 1 FROM mutation_attempts WHERE turn_id = ?", (turnId,)
                ).fetchone()
                is not None
            ):
                raise ReceiptConflictError("turn has an unresolved mutation")
            connection.execute(
                """
                INSERT INTO mutation_attempts (
                    turn_id, operation, attempt_id, claim_token
                ) VALUES (?, ?, ?, ?)
                """,
                (turnId, operation, attemptId, claimToken),
            )
        return attemptId

    def completeMutation(
        self,
        turnId: str,
        attemptId: str,
        *,
        stage: str,
        claimToken: str,
    ) -> None:
        self._validateIdentifier("turnId", turnId, maxLength=128)
        self._validateToken("attemptId", attemptId)
        with self._database() as connection:
            self._requireActiveClaim(connection, turnId, stage, claimToken)
            attempt = connection.execute(
                """
                SELECT operation, claim_token FROM mutation_attempts
                WHERE turn_id = ? AND attempt_id = ?
                """,
                (turnId, attemptId),
            ).fetchone()
            if attempt is None or attempt[1] != claimToken:
                raise ReceiptConflictError("mutation attempt is not completable")
            self._requireConfirmedMutation(connection, turnId, attempt[0])
            cursor = connection.execute(
                """
                DELETE FROM mutation_attempts
                WHERE turn_id = ? AND attempt_id = ? AND claim_token = ?
                """,
                (turnId, attemptId, claimToken),
            )
            if cursor.rowcount != 1:
                raise ReceiptConflictError("mutation attempt is not completable")

    def reconcileMutation(
        self,
        turnId: str,
        attemptId: str,
        *,
        stage: str,
        claimToken: str,
        evidence: str | None = None,
    ) -> None:
        """Clear another claimant's attempt row once its outcome is settled.

        A journal_append attempt has no in-store outcome and requires the
        explicit JOURNAL_RECONCILE_EVIDENCE attestation that the holding
        process has exited; local writes cannot land after that. A remote
        attempt (hindsight_retain, honcho_add) is settled only by an
        in-store confirmed backend result: process exit proves nothing
        about work the remote server already accepted and may commit
        later, so the attestation never clears a remote row. Without the
        required proof the row stays and keeps final deletion blocked.
        """
        self._validateIdentifier("turnId", turnId, maxLength=128)
        self._validateToken("attemptId", attemptId)
        if evidence is not None and evidence != JOURNAL_RECONCILE_EVIDENCE:
            raise ValueError("evidence must be the owner process-ended attestation")
        with self._database() as connection:
            self._requireActiveClaim(connection, turnId, stage, claimToken)
            attempt = connection.execute(
                """
                SELECT operation FROM mutation_attempts
                WHERE turn_id = ? AND attempt_id = ?
                """,
                (turnId, attemptId),
            ).fetchone()
            if attempt is None:
                raise ReceiptConflictError("mutation attempt is not reconcilable")
            if attempt[0] == "journal_append":
                if evidence is None:
                    raise ReceiptConflictError(
                        "journal reconciliation requires owner evidence"
                    )
            else:
                self._requireConfirmedMutation(connection, turnId, attempt[0])
            cursor = connection.execute(
                """
                DELETE FROM mutation_attempts
                WHERE turn_id = ? AND attempt_id = ?
                """,
                (turnId, attemptId),
            )
            if cursor.rowcount != 1:
                raise ReceiptConflictError("mutation attempt is not reconcilable")

    def pendingMutation(self, turnId: str) -> MutationAttempt | None:
        self._validateIdentifier("turnId", turnId, maxLength=128)
        with self._readDatabase() as connection:
            row = connection.execute(
                """
                SELECT turn_id, operation, attempt_id
                FROM mutation_attempts WHERE turn_id = ?
                """,
                (turnId,),
            ).fetchone()
        return MutationAttempt(*row) if row is not None else None

    def count(self) -> int:
        with self._readDatabase() as connection:
            row = connection.execute("SELECT COUNT(*) FROM receipts").fetchone()
        assert row is not None
        return int(row[0])

    def statusCounts(self) -> dict[str, int]:
        """Receipt counts per status; no content column is read."""
        with self._readDatabase() as connection:
            rows = connection.execute(
                "SELECT status, COUNT(*) FROM receipts GROUP BY status ORDER BY status"
            ).fetchall()
        return {status: int(countValue) for status, countValue in rows}

    def backendStatusCounts(self, backend: str) -> dict[str, int]:
        """Backend-row counts per status for one backend; content-free."""
        self._validateToken("backend", backend)
        with self._readDatabase() as connection:
            rows = connection.execute(
                """
                SELECT status, COUNT(*) FROM backend_receipts
                WHERE backend = ? GROUP BY status ORDER BY status
                """,
                (backend,),
            ).fetchall()
        return {status: int(countValue) for status, countValue in rows}

    def listByStatus(
        self,
        status: str | None = None,
        *,
        backendStatus: str | None = None,
        limit: int = 100,
        newestFirst: bool = False,
        includeContentHashPreview: bool = False,
    ) -> tuple[ReceiptStatusSummary, ...]:
        """List receipts as content-free summaries in the requested order.

        Never returns turn content, finding summaries, or full content
        hashes; a truncated hash preview is available only on request.
        """
        if status is not None and status not in _RECEIPT_STATUSES:
            raise ValueError("receipt status is unsupported")
        if backendStatus is not None and backendStatus not in _BACKEND_STATUSES:
            raise ValueError("backend status is unsupported")
        if (
            not isinstance(limit, int)
            or isinstance(limit, bool)
            or not 1 <= limit <= _MAX_STATUS_LIST_LIMIT
        ):
            raise ValueError("limit must be a bounded positive integer")
        conditions: list[str] = []
        parameters: list[str] = []
        if status is not None:
            conditions.append("status = ?")
            parameters.append(status)
        if backendStatus is not None:
            conditions.append(
                "turn_id IN (SELECT turn_id FROM backend_receipts WHERE status = ?)"
            )
            parameters.append(backendStatus)
        whereClause = f" WHERE {' AND '.join(conditions)}" if conditions else ""
        # The content_hash column is selected only when a preview was asked
        # for; the default query touches no content-derived column at all.
        hashColumn = ", content_hash" if includeContentHashPreview else ""
        orderDirection = " DESC" if newestFirst else ""
        summaries: list[ReceiptStatusSummary] = []
        with self._readDatabase() as connection:
            receiptRows = connection.execute(
                "SELECT turn_id, agent_peer, status, deletion_state, created_at,"
                f" updated_at{hashColumn} FROM receipts"
                f"{whereClause} ORDER BY updated_at{orderDirection},"
                f" turn_id{orderDirection} LIMIT ?",
                (*parameters, limit),
            ).fetchall()
            for receiptRow in receiptRows:
                turnId = receiptRow[0]
                backendRows = connection.execute(
                    """
                    SELECT backend, status, bank, operation_id, created_at,
                           updated_at, backend_id, promotion_kind, rejection_reason
                    FROM backend_receipts WHERE turn_id = ? ORDER BY backend
                    """,
                    (turnId,),
                ).fetchall()
                pending = connection.execute(
                    "SELECT operation, attempt_id FROM mutation_attempts"
                    " WHERE turn_id = ?",
                    (turnId,),
                ).fetchone()
                contentHash = receiptRow[6] if includeContentHashPreview else None
                preview = (
                    contentHash[:_CONTENT_HASH_PREVIEW_CHARS]
                    if contentHash is not None
                    else None
                )
                summaries.append(
                    ReceiptStatusSummary(
                        turnId=turnId,
                        agentPeer=receiptRow[1],
                        status=receiptRow[2],
                        deletionState=receiptRow[3],
                        createdAt=receiptRow[4],
                        updatedAt=receiptRow[5],
                        pendingOperation=pending[0] if pending is not None else None,
                        pendingAttemptId=pending[1] if pending is not None else None,
                        backends=tuple(
                            BackendStatusSummary(*backendRow)
                            for backendRow in backendRows
                        ),
                        contentHashPreview=preview,
                    )
                )
        return tuple(summaries)

    def _initialize(self) -> None:
        with self._database() as connection:
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS receipts (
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

                CREATE TABLE IF NOT EXISTS backend_receipts (
                    turn_id TEXT NOT NULL,
                    backend TEXT NOT NULL,
                    backend_id TEXT NOT NULL,
                    bank TEXT,
                    status TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    operation_id TEXT,
                    promotion_kind TEXT,
                    rejection_reason TEXT,
                    PRIMARY KEY (turn_id, backend),
                    FOREIGN KEY (turn_id) REFERENCES receipts(turn_id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS stage_claims (
                    turn_id TEXT NOT NULL,
                    stage TEXT NOT NULL,
                    claim_token TEXT NOT NULL,
                    expires_at REAL NOT NULL,
                    PRIMARY KEY (turn_id, stage),
                    FOREIGN KEY (turn_id) REFERENCES receipts(turn_id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS mutation_attempts (
                    turn_id TEXT PRIMARY KEY,
                    operation TEXT NOT NULL,
                    attempt_id TEXT NOT NULL UNIQUE,
                    claim_token TEXT NOT NULL,
                    FOREIGN KEY (turn_id) REFERENCES receipts(turn_id) ON DELETE CASCADE
                );
                """
            )
            receiptColumns = {
                row[1] for row in connection.execute("PRAGMA table_info(receipts)")
            }
            if "agent_peer" not in receiptColumns:
                connection.execute("ALTER TABLE receipts ADD COLUMN agent_peer TEXT")
            backendColumns = {
                row[1]
                for row in connection.execute("PRAGMA table_info(backend_receipts)")
            }
            if "bank" not in backendColumns:
                connection.execute("ALTER TABLE backend_receipts ADD COLUMN bank TEXT")
            if "operation_id" not in backendColumns:
                connection.execute(
                    "ALTER TABLE backend_receipts ADD COLUMN operation_id TEXT"
                )
            if "promotion_kind" not in backendColumns:
                connection.execute(
                    "ALTER TABLE backend_receipts ADD COLUMN promotion_kind TEXT"
                )
            if "rejection_reason" not in backendColumns:
                connection.execute(
                    "ALTER TABLE backend_receipts ADD COLUMN rejection_reason TEXT"
                )
            legacyNotNull = self._legacyNotNullColumns(connection)
        if legacyNotNull:
            self._migrateReceiptNullability()
        try:
            os.chmod(self._path, 0o600)
        except OSError as error:
            raise ReceiptStoreError("receipt permissions cannot be secured") from error

    @staticmethod
    def _legacyNotNullColumns(connection: sqlite3.Connection) -> set[str]:
        return {
            row[1]
            for row in connection.execute("PRAGMA table_info(receipts)")
            if row[1] in {"content_hash", "finding_summary"} and row[3]
        }

    def _migrateReceiptNullability(self) -> None:
        # SQLite cannot drop NOT NULL in place; rebuild the table with the
        # nullable definition while foreign keys stay disabled, then verify
        # referential integrity before the atomic publish.
        with self._database(enforceForeignKeys=False) as connection:
            if not self._legacyNotNullColumns(connection):
                return
            columns = (
                "turn_id, agent_peer, content_hash, policy_version, "
                "filter_version, filter_action, finding_summary, created_at, "
                "updated_at, status, deletion_state, deleted_at"
            )
            before = connection.execute("SELECT COUNT(*) FROM receipts").fetchone()
            connection.executescript(
                f"""
                CREATE TABLE receipts_migrated (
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

                INSERT INTO receipts_migrated ({columns})
                    SELECT {columns} FROM receipts;

                DROP TABLE receipts;

                ALTER TABLE receipts_migrated RENAME TO receipts;
                """
            )
            after = connection.execute("SELECT COUNT(*) FROM receipts").fetchone()
            if before != after:
                raise ReceiptStoreError("receipt migration lost rows")
            if connection.execute("PRAGMA foreign_key_check").fetchall():
                raise ReceiptStoreError("receipt migration broke references")
            if self._legacyNotNullColumns(connection):
                raise ReceiptStoreError("receipt migration left constraints")

    @contextmanager
    def _database(
        self, *, enforceForeignKeys: bool = True
    ) -> Iterator[sqlite3.Connection]:
        try:
            with (
                self._validatedDatabaseFile(writable=True, exclusive=True) as (
                    sourceDescriptor,
                    parentDescriptor,
                    expectedIdentity,
                ),
                closing(sqlite3.connect(":memory:", timeout=5)) as connection,
            ):
                self._requireDatabaseIdentity(expectedIdentity)
                serialized = self._readDatabaseBytes(sourceDescriptor)
                if serialized:
                    connection.deserialize(serialized)
                if enforceForeignKeys:
                    connection.execute("PRAGMA foreign_keys = ON")
                connection.execute("PRAGMA secure_delete = ON")
                connection.execute("PRAGMA synchronous = FULL")
                connection.execute("BEGIN IMMEDIATE")
                with connection:
                    yield connection
                updated = connection.serialize()
                if not 0 < len(updated) <= _MAX_RECEIPT_DATABASE_BYTES:
                    raise ReceiptStoreError("receipt database size limit exceeded")
                self._publishDatabase(
                    updated,
                    parentDescriptor=parentDescriptor,
                    expectedIdentity=expectedIdentity,
                )
        except ReceiptStoreError:
            raise
        except (OSError, sqlite3.Error, OverflowError) as error:
            raise ReceiptStoreError("receipt storage operation failed") from error

    @contextmanager
    def _readDatabase(self) -> Iterator[sqlite3.Connection]:
        try:
            with (
                self._validatedDatabaseFile(writable=False, exclusive=False) as (
                    sourceDescriptor,
                    _parentDescriptor,
                    expectedIdentity,
                ),
                closing(sqlite3.connect(":memory:", timeout=5)) as connection,
            ):
                serialized = self._readDatabaseBytes(sourceDescriptor)
                if not serialized:
                    raise ReceiptStoreError("receipt database is empty")
                connection.deserialize(serialized)
                connection.execute("PRAGMA query_only = ON")
                if connection.execute("PRAGMA query_only").fetchone() != (1,):
                    raise ReceiptStoreError("receipt database read mode is unavailable")
                yield connection
                self._requireDatabaseIdentity(expectedIdentity)
        except ReceiptStoreError:
            raise
        except (OSError, sqlite3.Error, OverflowError) as error:
            raise ReceiptStoreError("receipt storage operation failed") from error

    @contextmanager
    def _validatedDatabaseFile(
        self,
        *,
        writable: bool,
        exclusive: bool,
    ) -> Iterator[tuple[int, int, tuple[int, ...]]]:
        descriptor = -1
        parentDescriptor = -1
        lockDescriptor = -1
        locked = False
        try:
            parentDescriptor = os.open(
                self._path.parent,
                os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC,
            )
            parentDetails = os.fstat(parentDescriptor)
            namedParentDetails = os.stat(self._path.parent, follow_symlinks=False)
            if (
                not stat.S_ISDIR(parentDetails.st_mode)
                or parentDetails.st_uid != os.getuid()
                or stat.S_IMODE(parentDetails.st_mode) & 0o077
                or (parentDetails.st_dev, parentDetails.st_ino)
                != (namedParentDetails.st_dev, namedParentDetails.st_ino)
            ):
                raise ReceiptStoreError("receipt database parent is unsafe")
            lockPath = self._path.with_name(f".{self._path.name}.lock")
            lockDescriptor = os.open(
                lockPath.name,
                os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW | os.O_CLOEXEC,
                0o600,
                dir_fd=parentDescriptor,
            )
            lockDetails = os.fstat(lockDescriptor)
            lockNamedDetails = os.stat(
                lockPath.name,
                dir_fd=parentDescriptor,
                follow_symlinks=False,
            )
            if (
                not stat.S_ISREG(lockDetails.st_mode)
                or lockDetails.st_nlink != 1
                or lockDetails.st_uid != os.getuid()
                or (lockDetails.st_dev, lockDetails.st_ino)
                != (lockNamedDetails.st_dev, lockNamedDetails.st_ino)
            ):
                raise ReceiptStoreError("receipt database lock is unsafe")
            os.fchmod(lockDescriptor, 0o600)
            fcntl.flock(
                lockDescriptor,
                fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH,
            )
            locked = True
            databaseFlags = os.O_NOFOLLOW | os.O_CLOEXEC
            if writable:
                databaseFlags |= os.O_RDWR | os.O_CREAT
            else:
                databaseFlags |= os.O_RDONLY
            descriptor = os.open(
                self._path.name,
                databaseFlags,
                0o600,
                dir_fd=parentDescriptor,
            )
            details = os.fstat(descriptor)
            namedDetails = os.stat(
                self._path.name,
                dir_fd=parentDescriptor,
                follow_symlinks=False,
            )
            if (
                not stat.S_ISREG(details.st_mode)
                or details.st_nlink != 1
                or details.st_uid != os.getuid()
                or stat.S_IMODE(details.st_mode) & 0o077
                or stat.S_ISLNK(namedDetails.st_mode)
                or not stat.S_ISREG(namedDetails.st_mode)
                or (details.st_dev, details.st_ino)
                != (namedDetails.st_dev, namedDetails.st_ino)
            ):
                raise ReceiptStoreError("receipt database path is unsafe")
            if writable:
                os.fchmod(descriptor, 0o600)
            identity = self._databaseIdentity(os.fstat(descriptor))
            yield descriptor, parentDescriptor, identity
        except ReceiptStoreError:
            raise
        except OSError as error:
            raise ReceiptStoreError("receipt database path is unsafe") from error
        finally:
            if descriptor >= 0:
                os.close(descriptor)
            if lockDescriptor >= 0:
                if locked:
                    try:
                        fcntl.flock(lockDescriptor, fcntl.LOCK_UN)
                    except OSError as error:
                        os.close(lockDescriptor)
                        raise ReceiptStoreError(
                            "receipt database lock release failed"
                        ) from error
                os.close(lockDescriptor)
            if parentDescriptor >= 0:
                os.close(parentDescriptor)

    def _requireDatabaseIdentity(self, expectedIdentity: tuple[int, ...]) -> None:
        try:
            details = os.stat(self._path, follow_symlinks=False)
        except OSError as error:
            raise ReceiptStoreError("receipt database identity changed") from error
        if (
            stat.S_ISLNK(details.st_mode)
            or not stat.S_ISREG(details.st_mode)
            or details.st_nlink != 1
            or self._databaseIdentity(details) != expectedIdentity
        ):
            raise ReceiptStoreError("receipt database identity changed")

    def _readDatabaseBytes(self, descriptor: int) -> bytes:
        os.lseek(descriptor, 0, os.SEEK_SET)
        before = os.fstat(descriptor)
        if before.st_size > _MAX_RECEIPT_DATABASE_BYTES:
            raise ReceiptStoreError("receipt database size limit exceeded")
        chunks: list[bytes] = []
        total = 0
        while total < before.st_size:
            chunk = os.read(descriptor, min(1024 * 1024, before.st_size - total))
            if not chunk:
                raise ReceiptStoreError("receipt database read was incomplete")
            chunks.append(chunk)
            total += len(chunk)
        after = os.fstat(descriptor)
        if (
            self._databaseIdentity(before) != self._databaseIdentity(after)
            or total != after.st_size
        ):
            raise ReceiptStoreError("receipt database changed while reading")
        return b"".join(chunks)

    def _publishDatabase(
        self,
        payload: bytes,
        *,
        parentDescriptor: int,
        expectedIdentity: tuple[int, ...],
    ) -> None:
        temporaryName = f".{self._path.name}.{uuid.uuid4().hex}.tmp"
        temporaryDescriptor = -1
        try:
            self._requireDatabaseIdentity(expectedIdentity)
            temporaryDescriptor = os.open(
                temporaryName,
                os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
                0o600,
                dir_fd=parentDescriptor,
            )
            os.fchmod(temporaryDescriptor, 0o600)
            offset = 0
            while offset < len(payload):
                written = os.write(temporaryDescriptor, payload[offset:])
                if written <= 0:
                    raise ReceiptStoreError("receipt database write was incomplete")
                offset += written
            os.fsync(temporaryDescriptor)
            os.close(temporaryDescriptor)
            temporaryDescriptor = -1
            self._requireDatabaseIdentity(expectedIdentity)
            os.replace(
                temporaryName,
                self._path.name,
                src_dir_fd=parentDescriptor,
                dst_dir_fd=parentDescriptor,
            )
            os.fsync(parentDescriptor)
            published = os.stat(
                self._path.name,
                dir_fd=parentDescriptor,
                follow_symlinks=False,
            )
            if (
                not stat.S_ISREG(published.st_mode)
                or published.st_nlink != 1
                or published.st_uid != os.getuid()
                or stat.S_IMODE(published.st_mode) & 0o077
                or published.st_size != len(payload)
            ):
                raise ReceiptStoreError("receipt database publish is unsafe")
        except ReceiptStoreError:
            raise
        except OSError as error:
            raise ReceiptStoreError("receipt database publish failed") from error
        finally:
            if temporaryDescriptor >= 0:
                os.close(temporaryDescriptor)
            try:
                os.unlink(temporaryName, dir_fd=parentDescriptor)
            except FileNotFoundError:
                pass
            except OSError:
                pass

    @staticmethod
    def _databaseIdentity(details: os.stat_result) -> tuple[int, ...]:
        return (
            details.st_dev,
            details.st_ino,
            stat.S_IFMT(details.st_mode),
            details.st_nlink,
            details.st_uid,
            details.st_gid,
            stat.S_IMODE(details.st_mode),
            details.st_size,
            details.st_mtime_ns,
            details.st_ctime_ns,
        )

    @staticmethod
    def _requireReceipt(connection: sqlite3.Connection, turnId: str) -> None:
        exists = connection.execute(
            "SELECT 1 FROM receipts WHERE turn_id = ?", (turnId,)
        ).fetchone()
        if exists is None:
            raise ReceiptNotFoundError("turnId is not reserved")

    @staticmethod
    def _requireConfirmedMutation(
        connection: sqlite3.Connection, turnId: str, operation: str
    ) -> None:
        if operation == "journal_append":
            return
        if operation == "hindsight_retain":
            backend = "hindsight"
            confirmed = {"stored", "hard_rejected"}
        elif operation == "honcho_add":
            backend = "honcho"
            confirmed = {"stored"}
        else:
            raise ReceiptConflictError("mutation operation is unsupported")
        row = connection.execute(
            """
            SELECT status FROM backend_receipts
            WHERE turn_id = ? AND backend = ?
            """,
            (turnId, backend),
        ).fetchone()
        if row is None or row[0] not in confirmed:
            raise ReceiptConflictError("remote mutation result is not confirmed")

    @staticmethod
    def _requireActiveClaim(
        connection: sqlite3.Connection,
        turnId: str,
        stage: str,
        claimToken: str,
    ) -> None:
        active = connection.execute(
            """
            SELECT 1 FROM stage_claims
            WHERE turn_id = ? AND stage = ? AND claim_token = ? AND expires_at > ?
            """,
            (turnId, stage, claimToken, time.time()),
        ).fetchone()
        if active is None:
            raise ReceiptConflictError("stage claim is stale or inactive")

    @staticmethod
    def _now() -> str:
        return datetime.now(UTC).isoformat()

    @staticmethod
    def _validateIdentifier(name: str, value: str, *, maxLength: int) -> None:
        if (
            not isinstance(value, str)
            or not value
            or len(value) > min(maxLength, 128)
            or not _IDENTIFIER_PATTERN.fullmatch(value)
            or _SECRET_LIKE_PATTERN.search(value)
        ):
            raise ValueError(f"{name} must be a strict metadata identifier")

    @staticmethod
    def _validateToken(name: str, value: str) -> None:
        if not isinstance(value, str) or not _TOKEN_PATTERN.fullmatch(value):
            raise ValueError(f"{name} must be a bounded metadata token")

    @staticmethod
    def _encodeFindingSummary(findingSummary: Mapping[str, int]) -> str:
        normalized: dict[str, int] = {}
        for kind, count in findingSummary.items():
            if kind not in _FINDING_KINDS:
                raise ValueError("finding kind is unsupported")
            if not isinstance(count, int) or isinstance(count, bool) or count <= 0:
                raise ValueError("finding count must be a positive integer")
            normalized[kind] = count
        return json.dumps(normalized, separators=(",", ":"), sort_keys=True)

    @staticmethod
    def _receiptTransitionAllowed(existing: str, requested: str) -> bool:
        return requested in _RECEIPT_TRANSITIONS.get(existing, frozenset())

    @staticmethod
    def _backendTransitionAllowed(existing: str, requested: str) -> bool:
        return requested in _BACKEND_TRANSITIONS.get(existing, frozenset())
