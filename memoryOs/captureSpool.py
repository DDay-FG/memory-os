"""Encrypted capture spool: turns the gateway could not accept wait locally.

Owner decision 2026-09-02 (Wut 810e2436, spool=yes): when the memory host is
unreachable or the journal is unavailable, a completed turn is not dropped.
It is appended to a small encrypted journal beside the local journal, under
the same journal key and with its own authenticated head, and replayed
through the gateway later: by the completion hook after its next successful
delivery, or by the owner-run ``scripts/captureSpool.py replay`` command.

The spool holds only turns the gateway's own ``CompletedTurn`` validation
accepts, so nothing malformed waits. Message bodies exist only inside the
encrypted records; every count, status, and error this module returns is
content-free.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from memoryOs.encryptedJournal import (
    DEFAULT_JOURNAL_KEY_ID,
    EncryptedJournal,
    KeyProvider,
    resolveJournalLocation,
)
from memoryOs.memoryGateway import CompletedTurn
from memoryOs.timerCapture import stripPeerPrompt

DEFAULT_REPLAY_LIMIT = 20
DEFAULT_MAX_SPOOL_RECORDS = 10_000
# Receipt statuses that mean "try again later": the process did not answer
# (None) or the coordinator could not reach its journal. Every other answer
# is final: stored, quarantined, or a rejection that will not change.
RETRY_STATUSES = frozenset({None, "capture_failed"})
_RECORD_KIND = "capturedTurn"


@dataclass(frozen=True, slots=True)
class SpoolLocation:
    path: Path
    headStorePath: Path
    keyId: str


@dataclass(frozen=True, slots=True)
class SpoolEntry:
    recordId: str
    turn: dict[str, str]


def _withoutPeerMessages(turn: dict[str, str]) -> dict[str, str] | None:
    if turn.get("agentPeer") != "claude-code":
        return turn
    cleaned = stripPeerPrompt(turn["userText"])
    if cleaned == turn["userText"]:
        return turn
    if not cleaned:
        return None
    digest = hashlib.sha256((cleaned + "\x1f" + turn["assistantText"]).encode()).hexdigest()
    return {**turn, "userText": cleaned, "turnId": f"claude-code:{turn['sessionId']}:{digest[:24]}"}


def spoolLocation(*, home: Path | None = None) -> SpoolLocation:
    """The spool sits beside the local journal and shares its key."""
    local = resolveJournalLocation("local", home=home)
    return SpoolLocation(
        path=local.path.parent / "spool" / "captureSpool.jsonl",
        headStorePath=local.headStorePath.parent / "captureSpool.head.json",
        keyId=DEFAULT_JOURNAL_KEY_ID,
    )


class CaptureSpool:
    def __init__(
        self,
        *,
        path: Path | str | None = None,
        headStorePath: Path | str | None = None,
        keyProvider: KeyProvider | None = None,
        maxRecordCount: int = DEFAULT_MAX_SPOOL_RECORDS,
    ) -> None:
        location = spoolLocation()
        self._path = Path(path) if path is not None else location.path
        self._headStorePath = (
            Path(headStorePath) if headStorePath is not None else location.headStorePath
        )
        self._journal = EncryptedJournal(
            path=self._path,
            headStorePath=self._headStorePath,
            keyProvider=keyProvider,
            primaryKeyId=location.keyId,
            allowLegacyEnvelopes=False,
            maxRecordCount=maxRecordCount,
        )

    @property
    def path(self) -> Path:
        return self._path

    def _ensureDirectory(self) -> None:
        directory = self._path.parent
        directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        directory.chmod(0o700)

    def enqueue(self, turn: Mapping[str, object]) -> str | None:
        """Validate the turn the way the gateway does, then store it."""
        validated = CompletedTurn.fromMapping(turn)
        cleaned = _withoutPeerMessages(asdict(validated))
        if cleaned is None:
            return None
        self._ensureDirectory()
        return self._journal.append({"kind": _RECORD_KIND, "turn": cleaned})

    def pending(self, *, limit: int | None = None) -> list[SpoolEntry]:
        """Live spooled turns in append order, oldest first."""
        if not self._path.exists():
            return []
        records = self._journal.readAllSequenced()
        tombstoned = {
            record.get("targetRecordId")
            for record in records
            if record.get("journalEvent") == "tombstone"
        }
        entries: list[SpoolEntry] = []
        for record in records:
            if record.get("journalEvent") == "tombstone":
                continue
            recordId = record.get("recordId")
            if not isinstance(recordId, str) or recordId in tombstoned:
                continue
            turn = record.get("turn")
            if record.get("kind") != _RECORD_KIND or not isinstance(turn, Mapping):
                continue
            entries.append(SpoolEntry(recordId=recordId, turn=dict(turn)))
            if limit is not None and len(entries) >= limit:
                break
        return entries

    def count(self) -> int:
        return len(self.pending())

    def remove(self, recordId: str) -> bool:
        """Tombstone and purge one delivered turn."""
        if not self._path.exists():
            return False
        return self._journal.forget(recordId)


def replaySpool(
    spool: CaptureSpool,
    deliver: Callable[[Mapping[str, str]], Mapping[str, Any] | None],
    *,
    limit: int = DEFAULT_REPLAY_LIMIT,
    heldElsewhere: Callable[[Mapping[str, str]], object] | None = None,
) -> dict[str, int]:
    """Deliver spooled turns oldest first; stop at the first retryable failure.

    ``deliver`` returns the gateway receipt, or None when the gateway did not
    answer. A retryable outcome keeps the turn and every later one in place
    so order is preserved; a final outcome removes the turn.

    ``heldElsewhere`` is asked only about a turn with a retryable outcome and
    answers True when the destination already holds that turn key. A second
    capture of one exchange (same turn id, later ``completedAt``) is refused
    for good by the destination's receipt store, and the refusal carries no
    receipt, so without this question the entry blocks the line for ever
    (2026-09-17). Only the exact answer True removes the turn; any other
    answer, or a raising lookup, keeps it.
    """
    batch = spool.pending(limit=limit)
    replayed = 0
    alreadyHeld = 0
    for index, entry in enumerate(batch):
        turn = _withoutPeerMessages(entry.turn)
        if turn is None:
            spool.remove(entry.recordId)
            continue
        try:
            receipt = deliver(turn)
        except Exception:  # noqa: BLE001 - a failing host keeps the spool intact
            receipt = None
        status = receipt.get("status") if isinstance(receipt, Mapping) else None
        if status in RETRY_STATUSES:
            if heldElsewhere is not None and _answersTrue(heldElsewhere, turn):
                spool.remove(entry.recordId)
                alreadyHeld += 1
                continue
            kept = len(batch) - index
            return {
                "replayed": replayed,
                "alreadyHeld": alreadyHeld,
                "kept": kept,
                "remaining": spool.count(),
            }
        spool.remove(entry.recordId)
        replayed += 1
    return {
        "replayed": replayed,
        "alreadyHeld": alreadyHeld,
        "kept": 0,
        "remaining": spool.count(),
    }


def _answersTrue(
    question: Callable[[Mapping[str, str]], object], turn: Mapping[str, str]
) -> bool:
    try:
        return question(turn) is True
    except Exception:  # noqa: BLE001 - an unanswered question keeps the turn
        return False
