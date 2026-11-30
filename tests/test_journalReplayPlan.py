from __future__ import annotations

import io
import json
import tempfile
import unittest
from pathlib import Path

from memoryOs.encryptedJournal import (
    EncryptedJournal,
    JournalAuthenticationError,
)
from memoryOs.memoryGateway import documentIdFor, turnKeyFor
from scripts import journalReplayPlan
from scripts.journalReplayPlan import ReplayPlanError, buildRetainPlan

_CORRECTION_TEXT = "I meant the active checkout."
_DOCTRINE_TEXT = "I prefer exact paths."
_PLAIN_TEXT = "The build finished in four minutes."
_FORGOTTEN_TEXT = "I meant the previous branch."
_DEMOTED_TEXT = "Always use password aZ9+3kLm7Qx2vNp8Rb4Tc6Wd1Yf0HsJ."


class _StaticKeyProvider:
    def getKey(self) -> bytes:
        return b"k" * 32


def _turnRecord(turnId: str, userText: str) -> dict[str, object]:
    return {
        "recordId": turnKeyFor("codex", turnId),
        "turnId": turnId,
        "sessionId": "session-1",
        "project": "memoryOs",
        "agentPeer": "codex",
        "userPeer": "owner",
        "userText": userText,
        "assistantText": "reply",
        "completedAt": "2026-08-29T10:30:00+00:00",
    }


class JournalReplayPlanTests(unittest.TestCase):
    def _seedJournal(self, root: Path) -> EncryptedJournal:
        journal = EncryptedJournal(
            path=root / "journal" / "encryptedJournal.jsonl",
            keyProvider=_StaticKeyProvider(),
            headStorePath=root / "state" / "encryptedJournal.head.json",
        )
        (root / "journal").mkdir(mode=0o700, exist_ok=True)
        journal.append(_turnRecord("turn-1", _CORRECTION_TEXT))
        journal.append(_turnRecord("turn-2", _DOCTRINE_TEXT))
        journal.append(_turnRecord("turn-3", _PLAIN_TEXT))
        journal.append(_turnRecord("turn-4", _FORGOTTEN_TEXT))
        journal.append(_turnRecord("turn-5", _DEMOTED_TEXT))
        self.assertTrue(journal.tombstone(turnKeyFor("codex", "turn-4")))
        return journal

    def test_plan_enumerates_live_promotions_content_free(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            journal = self._seedJournal(root)

            plan = buildRetainPlan(journal)

            self.assertEqual(plan["journalRecords"], 6)
            self.assertEqual(plan["tombstoneEvents"], 1)
            self.assertEqual(plan["liveTurns"], 4)
            self.assertEqual(
                plan["skipped"],
                {
                    "noPromotion": 1,
                    "credentialDemoted": 1,
                    "unrecognized": 0,
                    "malformed": 0,
                },
            )
            self.assertEqual(
                plan["planned"],
                [
                    {
                        "documentId": documentIdFor("codex", "turn-1"),
                        "bank": "experiences",
                        "kind": "correction",
                        "action": "retain",
                    },
                    {
                        "documentId": documentIdFor("codex", "turn-2"),
                        "bank": "doctrine",
                        "kind": "preference",
                        "action": "requires_confirmation",
                    },
                ],
            )
            serialized = json.dumps(plan, sort_keys=True)
            for text in (
                _CORRECTION_TEXT,
                _DOCTRINE_TEXT,
                _PLAIN_TEXT,
                _FORGOTTEN_TEXT,
                _DEMOTED_TEXT,
                "aZ9+3kLm7Qx2vNp8Rb4Tc6Wd1Yf0HsJ",
            ):
                self.assertNotIn(text, serialized)
            forgottenDocument = documentIdFor("codex", "turn-4")
            self.assertNotIn(forgottenDocument, serialized)

    def test_cli_emits_the_plan_for_an_injected_journal(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            journal = self._seedJournal(root)
            stdout = io.StringIO()
            stderr = io.StringIO()

            exitCode = journalReplayPlan.main(
                [], journal=journal, stdout=stdout, stderr=stderr
            )

            self.assertEqual(exitCode, 0)
            payload = json.loads(stdout.getvalue())
            self.assertEqual(payload["format"], "memoryOs.retainPlan")
            self.assertEqual(len(payload["planned"]), 2)
            self.assertNotIn(_CORRECTION_TEXT, stdout.getvalue())

    def test_cli_reports_unreadable_journals_content_free(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            journalPath = root / "journal" / "encryptedJournal.jsonl"
            journalPath.parent.mkdir(mode=0o700, parents=True)
            journalPath.write_text("not an envelope\n")
            journal = EncryptedJournal(
                path=journalPath, keyProvider=_StaticKeyProvider()
            )
            stderr = io.StringIO()

            exitCode = journalReplayPlan.main(
                [], journal=journal, stdout=io.StringIO(), stderr=stderr
            )

            self.assertEqual(exitCode, 1)
            self.assertEqual(
                json.loads(stderr.getvalue()),
                {"status": "error", "error": "journal_unavailable"},
            )

    def test_plan_refuses_legacy_and_headless_journals(self) -> None:
        # Replay input must be a sequenced version-2 journal paired with its
        # authenticated head; legacy envelopes have no order binding and a
        # headless read accepts a rolled-back snapshot.
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            legacyPath = root / "legacy" / "journal.jsonl"
            legacyPath.parent.mkdir(mode=0o700, parents=True)
            from tests.test_encryptedJournal import _forgeLegacyLine

            tombstone = {
                "recordId": "tomb-1",
                "journalEvent": "tombstone",
                "targetRecordId": turnKeyFor("codex", "turn-1"),
                "deletedAt": "2026-08-29T10:00:00+00:00",
            }
            legacyPath.write_bytes(
                _forgeLegacyLine(tombstone, b"k" * 32)
                + _forgeLegacyLine(_turnRecord("turn-1", _CORRECTION_TEXT), b"k" * 32)
            )
            legacyJournal = EncryptedJournal(
                path=legacyPath,
                keyProvider=_StaticKeyProvider(),
                headStorePath=root / "legacy-state" / "head.json",
            )
            with (
                self.subTest(case="reordered_legacy_tombstone"),
                self.assertRaises(JournalAuthenticationError),
            ):
                buildRetainPlan(legacyJournal)

            headlessPath = root / "headless" / "journal.jsonl"
            headlessPath.parent.mkdir(mode=0o700, parents=True)
            seeded = EncryptedJournal(
                path=headlessPath, keyProvider=_StaticKeyProvider()
            )
            seeded.append(_turnRecord("turn-1", _CORRECTION_TEXT))
            with (
                self.subTest(case="headless_version2"),
                self.assertRaises(JournalAuthenticationError),
            ):
                buildRetainPlan(seeded)

    def test_plan_refuses_a_rolled_back_snapshot(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            journal = self._seedJournal(root)
            journalPath = root / "journal" / "encryptedJournal.jsonl"
            staleBytes = journalPath.read_bytes()
            journal.append(_turnRecord("turn-6", _PLAIN_TEXT))
            journalPath.write_bytes(staleBytes)

            with self.assertRaises(JournalAuthenticationError):
                buildRetainPlan(journal)

    def test_plan_rejects_inconsistent_event_sequences(self) -> None:
        liveRecord = _turnRecord("turn-1", _CORRECTION_TEXT)
        recordId = str(liveRecord["recordId"])

        def tombstoneFor(target: str, tombstoneId: str = "tomb-1") -> dict[str, object]:
            return {
                "recordId": tombstoneId,
                "journalEvent": "tombstone",
                "targetRecordId": target,
                "deletedAt": "2026-08-29T10:00:00+00:00",
            }

        class _StubJournal:
            def __init__(self, records: list[dict[str, object]]) -> None:
                self._records = records

            def readAllSequenced(self) -> list[dict[str, object]]:
                return list(self._records)

        cases = {
            "duplicate_live_id": [liveRecord, dict(liveRecord)],
            "tombstone_before_target": [tombstoneFor(recordId), liveRecord],
            "repeated_tombstone": [
                liveRecord,
                tombstoneFor(recordId),
                tombstoneFor(recordId, "tomb-2"),
            ],
            "invalid_tombstone": [
                liveRecord,
                {"recordId": "tomb-3", "journalEvent": "tombstone"},
            ],
        }
        for label, records in cases.items():
            with self.subTest(case=label), self.assertRaises(ReplayPlanError):
                buildRetainPlan(_StubJournal(records))  # type: ignore[arg-type]

        # A tombstone whose target was purged out of the journal is the
        # normal post-purge state and stays countable, not an error.
        survivable = _StubJournal(
            [tombstoneFor(turnKeyFor("codex", "turn-9")), liveRecord]
        )
        plan = buildRetainPlan(survivable)  # type: ignore[arg-type]
        self.assertEqual(plan["tombstoneEvents"], 1)
        self.assertEqual(plan["liveTurns"], 1)

    def test_plan_keeps_authenticated_event_order(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            journal = EncryptedJournal(
                path=root / "journal" / "encryptedJournal.jsonl",
                keyProvider=_StaticKeyProvider(),
                headStorePath=root / "state" / "encryptedJournal.head.json",
            )
            (root / "journal").mkdir(mode=0o700, exist_ok=True)
            journal.append(_turnRecord("turn-b", _DOCTRINE_TEXT))
            journal.append(_turnRecord("turn-a", _CORRECTION_TEXT))

            plan = buildRetainPlan(journal)

            self.assertEqual(
                [item["documentId"] for item in plan["planned"]],
                [
                    documentIdFor("codex", "turn-b"),
                    documentIdFor("codex", "turn-a"),
                ],
            )

    def test_cli_requires_journal_and_head_arguments_together(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for arguments in (
                ["--journal", str(root / "journal.jsonl")],
                ["--head", str(root / "head.json")],
            ):
                stderr = io.StringIO()
                with self.subTest(arguments=arguments):
                    exitCode = journalReplayPlan.main(
                        arguments, stdout=io.StringIO(), stderr=stderr
                    )
                    self.assertEqual(exitCode, 1)
                    self.assertEqual(
                        json.loads(stderr.getvalue()),
                        {"status": "error", "error": "invalid_request"},
                    )


if __name__ == "__main__":
    unittest.main()
