"""Payload contract checks of scripts/connectionChecks.py. All text is invented."""

from __future__ import annotations

import json
import unittest

from scripts.connectionChecks import checkPayloads


def _payload(**changes: object) -> dict[str, object]:
    payload: dict[str, object] = {
        "sessionId": "session1",
        "documentId": "session1:turn1",
        "tags": [
            "client:codex",
            "machine:rig",
            "project:placeholder",
            "session:session1",
        ],
        "turns": [
            {
                "role": "user",
                "timestamp": "2026-01-01T00:00:00Z",
                "text": "[PLACEHOLDER PROMPT]",
            },
            {
                "role": "assistant",
                "timestamp": "2026-01-01T00:00:05+00:00",
                "text": "[PLACEHOLDER REPLY]",
            },
        ],
    }
    payload.update(changes)
    return payload


def _failed(
    payloads: list[dict[str, object]], forbidden: tuple[str, ...] = ()
) -> set[str]:
    lines = [json.dumps(p) for p in payloads]
    return {
        checkId
        for passed, checkId, _ in checkPayloads(lines, "codex", forbidden)
        if not passed
    }


class PayloadContractTests(unittest.TestCase):
    def test_aPayloadInTheReferenceShapePassesEveryRule(self) -> None:
        results = list(
            checkPayloads([json.dumps(_payload())], "codex", ["[FORBIDDEN]"])
        )
        self.assertEqual(
            [checkId for _, checkId, _ in results],
            ["P1", "P2", "P3", "P4", "P5", "P6", "P7"],
        )
        self.assertTrue(all(passed for passed, _, _ in results))

    def test_anEmptyOutboxFails(self) -> None:
        self.assertEqual(_failed([]), {"P1"})

    def test_aLineThatIsNotJsonOrLacksAKeyFailsP1(self) -> None:
        self.assertEqual(
            {c for p, c, _ in checkPayloads(["not json"], "codex", []) if not p}, {"P1"}
        )
        self.assertEqual(
            _failed([{"sessionId": "s", "documentId": "s:t", "tags": []}]), {"P1"}
        )

    def test_documentIdMustStartWithTheSessionAndBeUnique(self) -> None:
        self.assertEqual(_failed([_payload(documentId="other:turn1")]), {"P2"})
        self.assertEqual(_failed([_payload(documentId="session1:")]), {"P2"})
        self.assertEqual(_failed([_payload(), _payload()]), {"P2"})

    def test_tagsMustBeTheFourKindsWithTheClientOfTheAgent(self) -> None:
        wrongClient = [
            "client:claude-code",
            "machine:rig",
            "project:placeholder",
            "session:session1",
        ]
        self.assertEqual(_failed([_payload(tags=wrongClient)]), {"P3"})
        self.assertEqual(
            _failed([_payload(tags=["client:codex", "machine:rig"])]), {"P3"}
        )
        withSpace = [
            "client:codex",
            "machine:my rig",
            "project:placeholder",
            "session:session1",
        ]
        self.assertEqual(_failed([_payload(tags=withSpace)]), {"P3"})

    def test_turnsNeedAKnownRoleATimeWithAnOffsetInOrderAndText(self) -> None:
        def turn(**changes: object) -> dict[str, object]:
            return {
                "role": "user",
                "timestamp": "2026-01-01T00:00:00Z",
                "text": "[PLACEHOLDER]",
                **changes,
            }

        for bad in (
            [turn(role="tool")],
            [turn(timestamp="2026-01-01T00:00:00")],
            [turn(timestamp="yesterday")],
            [turn(text="  ")],
            [turn(timestamp="2026-01-02T00:00:00Z"), turn()],
            [],
        ):
            with self.subTest(turns=bad):
                self.assertEqual(_failed([_payload(turns=bad)]), {"P4"})

    def test_compaction_uses_its_original_time_in_file_order(self):
        turns = [
            {"role": "user", "timestamp": "2026-12-02T20:00:05Z", "text": "[PROMPT]"},
            {"role": "agentSummary", "timestamp": "2026-12-01T13:12:05Z", "text": "[SUMMARY]"},
            {"role": "assistant", "timestamp": "2026-12-02T20:00:10Z", "text": "[REPLY]"},
        ]
        self.assertEqual(_failed([_payload(turns=turns)]), set())
        turns[1]["timestamp"] = "no time"
        self.assertEqual(_failed([_payload(turns=turns)]), {"P4"})

    def test_rawReminderAndPasteTagsFailP5(self) -> None:
        for marker in ("<system-reminder>", '<pasted_content id="1">'):
            with self.subTest(marker=marker):
                turns = [
                    {
                        "role": "user",
                        "timestamp": "2026-01-01T00:00:00Z",
                        "text": f"[PLACEHOLDER] {marker}",
                    }
                ]
                self.assertEqual(_failed([_payload(turns=turns)]), {"P5"})

    def test_aForbiddenStringInATurnFailsP6(self) -> None:
        turns = [
            {
                "role": "user",
                "timestamp": "2026-01-01T00:00:00Z",
                "text": "key [FAKE SECRET VALUE]",
            }
        ]
        self.assertEqual(
            _failed([_payload(turns=turns)], ("[FAKE SECRET VALUE]",)), {"P6"}
        )

    def test_aPayloadAboveTheSizeLimitFailsP7(self) -> None:
        turns = [
            {
                "role": "user",
                "timestamp": "2026-01-01T00:00:00Z",
                "text": "a" * (256 * 1024 + 1),
            }
        ]
        self.assertEqual(_failed([_payload(turns=turns)]), {"P7"})


if __name__ == "__main__":
    unittest.main()
