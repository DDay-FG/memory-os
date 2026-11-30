#!/usr/bin/env python3
"""Content-free Hindsight retain plan from the encrypted journal (D14).

This is the hermetically testable half of the D14 recovery path: it reads
only a sequenced version-2 journal verified against its authenticated head
(legacy envelopes and headless custom paths are refused), validates the
event sequence, applies tombstones in order, recomputes the current
promotion policy over each live turn (including the embedded credential
demotion), and emits the plan an owner-run replay would execute:
document ids, banks, and kinds only, never bodies. Doctrine candidates are
planned as `requires_confirmation` per the owner's confirmQueue decision;
nothing here contacts Hindsight, and the live replay execution itself stays
owner-run and is documented in docs/phase3/p6DurabilityTooling.md. Running
the CLI against the default journal needs the Keychain key and is therefore
owner-run as well; tests inject a journal with a test key provider.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Final, TextIO

from memoryOs.contentFilter import ContentFilter
from memoryOs.encryptedJournal import (
    EncryptedJournal,
    JournalError,
    resolveJournalLocation,
)
from memoryOs.memoryGateway import _promotionCandidateFor, documentIdFor

_PLAN_FORMAT: Final = "memoryOs.retainPlan"
_PLAN_VERSION: Final = 1


class ReplayPlanError(RuntimeError):
    """The authenticated journal holds an event sequence replay must refuse."""


def buildRetainPlan(journal: EncryptedJournal) -> dict[str, object]:
    """Enumerate promoted live records into a content-free retain plan.

    Reads only a sequenced version-2 journal verified against its head
    (`readAllSequenced`), then validates the event sequence: a duplicate
    live id, a repeated or malformed tombstone, or a live record appearing
    after its own tombstone is refused rather than silently reinterpreted.
    A tombstone without any target in the file is the normal post-purge
    state and is only counted.
    """
    records = journal.readAllSequenced()
    live: dict[str, dict[str, object]] = {}
    tombstonedTargets: set[str] = set()
    tombstoneEvents = 0
    malformed = 0
    for record in records:
        if record.get("journalEvent") == "tombstone":
            tombstoneEvents += 1
            target = record.get("targetRecordId")
            if not isinstance(target, str) or not target:
                raise ReplayPlanError("journal tombstone event is malformed")
            if target in tombstonedTargets:
                raise ReplayPlanError("journal tombstone target is repeated")
            tombstonedTargets.add(target)
            live.pop(target, None)
            continue
        recordId = record.get("recordId")
        if not isinstance(recordId, str):
            malformed += 1
            continue
        if recordId in tombstonedTargets:
            raise ReplayPlanError("journal live record follows its tombstone")
        if recordId in live:
            raise ReplayPlanError("journal live record id is duplicated")
        live[recordId] = record
    contentFilter = ContentFilter()
    planned: list[dict[str, str]] = []
    noPromotion = 0
    credentialDemoted = 0
    unrecognized = 0
    for record in live.values():
        agentPeer = record.get("agentPeer")
        turnId = record.get("turnId")
        userText = record.get("userText")
        if (
            not isinstance(agentPeer, str)
            or not isinstance(turnId, str)
            or not isinstance(userText, str)
        ):
            unrecognized += 1
            continue
        try:
            documentId = documentIdFor(agentPeer, turnId)
        except ValueError:
            unrecognized += 1
            continue
        candidate = _promotionCandidateFor(userText)
        if candidate is None:
            noPromotion += 1
            continue
        if contentFilter.hasEmbeddedCredentialValue(candidate.text):
            credentialDemoted += 1
            continue
        planned.append(
            {
                "documentId": documentId,
                "bank": candidate.bank,
                "kind": candidate.kind,
                "action": (
                    "requires_confirmation"
                    if candidate.bank == "doctrine"
                    else "retain"
                ),
            }
        )
    return {
        "format": _PLAN_FORMAT,
        "version": _PLAN_VERSION,
        "journalRecords": len(records),
        "tombstoneEvents": tombstoneEvents,
        "liveTurns": len(live),
        "planned": planned,
        "skipped": {
            "noPromotion": noPromotion,
            "credentialDemoted": credentialDemoted,
            "unrecognized": unrecognized,
            "malformed": malformed,
        },
    }


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="journalReplayPlan",
        description=(
            "Owner-run against the live journal: emit the content-free"
            " Hindsight retain plan a replay would execute."
        ),
    )
    parser.add_argument("--journal", default=None)
    parser.add_argument("--head", default=None)
    return parser


def main(
    argv: Sequence[str] | None = None,
    *,
    journal: EncryptedJournal | None = None,
    stdout: TextIO = sys.stdout,
    stderr: TextIO = sys.stderr,
) -> int:
    args = _parser().parse_args(argv)
    if (args.journal is None) != (args.head is None):
        # A custom journal without its paired head would accept a rolled
        # back snapshot; both come together or the defaults apply.
        json.dump({"status": "error", "error": "invalid_request"}, stderr)
        stderr.write("\n")
        return 1
    try:
        if journal is None:
            location = resolveJournalLocation()
            journal = EncryptedJournal(
                path=Path(args.journal) if args.journal else location.path,
                headStorePath=(
                    Path(args.head) if args.head else location.headStorePath
                ),
                allowLegacyEnvelopes=False,
            )
        plan = buildRetainPlan(journal)
    except JournalError:
        json.dump({"status": "error", "error": "journal_unavailable"}, stderr)
        stderr.write("\n")
        return 1
    except ReplayPlanError:
        json.dump({"status": "error", "error": "journal_inconsistent"}, stderr)
        stderr.write("\n")
        return 1
    except Exception:  # noqa: BLE001 - plan errors must stay content-free
        json.dump({"status": "error", "error": "plan_failed"}, stderr)
        stderr.write("\n")
        return 1
    json.dump(plan, stdout, separators=(",", ":"))
    stdout.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
