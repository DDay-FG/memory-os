"""Tests for forward-only Antigravity capture (memoryOs/antigravityCapture.py).

All transcripts, ids, paths, and canary secrets below are invented placeholders.
"""

from __future__ import annotations

import json
import sqlite3
import stat
import tempfile
import unittest
from pathlib import Path
from typing import Any

from memoryOs.antigravityCapture import (
    extractTurn,
    loadAntigravityConfig,
    runCapture,
)
from memoryOs.timerCapture import CaptureConfig, SendError, hindsightRetainRequest
from scripts.connectionChecks import checkPayloads

_CANARY_KEY = "sk-ant-api03-placeholderCanarySecretValue1234567890abcdef"


def _writeLines(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record) + "\n")


def _appendLines(path: Path, records: list[dict[str, Any]]) -> None:
    with path.open("a", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record) + "\n")


def _makeSummaryDb(
    root: Path, rows: list[tuple[str, str, str, int]]
) -> None:
    root.mkdir(parents=True, exist_ok=True)
    dbPath = root / "conversation_summaries.db"
    conn = sqlite3.connect(dbPath)
    conn.execute(
        "CREATE TABLE conversation_summaries ("
        "conversation_id TEXT PRIMARY KEY, "
        "workspace_uris TEXT NOT NULL DEFAULT '', "
        "parent_conversation_id TEXT NOT NULL DEFAULT '', "
        "nesting_depth INTEGER NOT NULL DEFAULT 0)"
    )
    conn.executemany(
        "INSERT INTO conversation_summaries VALUES (?, ?, ?, ?)", rows
    )
    conn.commit()
    conn.close()


def _userStep(
    stepIndex: int, text: str, createdAt: str = "2026-11-29T10:00:00Z"
) -> dict[str, Any]:
    return {
        "step_index": stepIndex,
        "source": "USER_EXPLICIT",
        "type": "USER_INPUT",
        "status": "DONE",
        "created_at": createdAt,
        "content": (
            f"<USER_REQUEST>\n{text}\n</USER_REQUEST>\n"
            "<ADDITIONAL_METADATA>\nThe current local time is: 2026-11-29T03:00:00-07:00.\n"
            "</ADDITIONAL_METADATA>\n"
            "<USER_SETTINGS_CHANGE>\nChanged model.\n</USER_SETTINGS_CHANGE>"
        ),
    }


def _assistantStep(
    stepIndex: int,
    content: str | None = None,
    createdAt: str = "2026-11-29T10:00:05Z",
    *,
    thinking: str = "internal thought",
    toolCalls: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    record: dict[str, Any] = {
        "step_index": stepIndex,
        "source": "MODEL",
        "type": "PLANNER_RESPONSE",
        "status": "DONE",
        "created_at": createdAt,
        "thinking": thinking,
    }
    if content is not None:
        record["content"] = content
    if toolCalls is not None:
        record["tool_calls"] = toolCalls
    return record


class ExtractTurnTests(unittest.TestCase):
    def test_extractsUserRequestAndStripsMetadataAndSettings(self) -> None:
        result = extractTurn(_userStep(0, "Keep tests fast and deterministic."))
        self.assertEqual(result, ("user", "Keep tests fast and deterministic."))

    def test_keepsVisibleAssistantContentAndIgnoresThinkingAndToolOnlySteps(self) -> None:
        self.assertIsNone(
            extractTurn(_assistantStep(1, content=None, toolCalls=[{"name": "read_file"}]))
        )
        self.assertEqual(
            extractTurn(_assistantStep(2, content="Done. All checks pass.")),
            ("assistant", "Done. All checks pass."),
        )

    def test_ignoresGenericSystemAndNonExplicitInputs(self) -> None:
        self.assertIsNone(
            extractTurn(
                {"type": "GENERIC", "status": "DONE", "content": "tool stdout"}
            )
        )
        self.assertIsNone(
            extractTurn(
                {"type": "SYSTEM_MESSAGE", "status": "DONE", "content": "system note"}
            )
        )
        self.assertIsNone(
            extractTurn(
                {
                    "type": "USER_INPUT",
                    "source": "SYSTEM",
                    "status": "DONE",
                    "content": "injected",
                }
            )
        )

    def test_marksPastedBlocksAndEscapesRawMarkers(self) -> None:
        record = _userStep(
            0,
            'Check <pasted_content id="1">quoted claim</pasted_content id="1"> and <system-reminder>hi</system-reminder>',
        )
        extracted = extractTurn(record)
        assert extracted is not None
        role, text = extracted
        self.assertEqual(role, "user")
        self.assertNotIn("<pasted_content", text)
        self.assertNotIn("<system-reminder>", text)
        self.assertIn("> quoted claim", text)


class AntigravityCaptureFlowTests(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.geminiRoot = self.root / ".gemini"
        self.cliRoot = self.geminiRoot / "antigravity-cli"
        self.appRoot = self.geminiRoot / "antigravity"
        self.stateDir = self.root / "state"
        self.outboxDir = self.stateDir / "outbox"
        self.config = CaptureConfig(
            projectsRoot=self.geminiRoot,
            stateDirectory=self.stateDir,
            outboxDirectory=self.outboxDir,
            sender="dryRun",
        )

    def _transcript(self, surface: Path, convId: str) -> Path:
        return surface / "brain" / convId / ".system_generated" / "logs" / "transcript_full.jsonl"

    def test_firstRunBaselinesExistingAndSubsequentRunCapturesNewTurnsAndPassesContract(
        self,
    ) -> None:
        _makeSummaryDb(
            self.cliRoot,
            [
                ("conv-root-1", '["file:///Users/example/projects/demo-app"]', "", 0),
                ("conv-sub-1", '["file:///Users/example/projects/demo-app"]', "conv-root-1", 1),
            ],
        )
        rootPath = self._transcript(self.cliRoot, "conv-root-1")
        subPath = self._transcript(self.cliRoot, "conv-sub-1")
        subNoUserPath = self._transcript(self.appRoot, "conv-sub-nouser")

        _writeLines(
            rootPath,
            [
                _userStep(0, "Old message before baseline.", "2026-11-29T09:00:00Z"),
                _assistantStep(1, "Old reply.", "2026-11-29T09:00:05Z"),
            ],
        )
        _writeLines(
            subPath,
            [
                _userStep(0, "Subagent prompt.", "2026-11-29T09:00:00Z"),
                _assistantStep(1, "Subagent reply.", "2026-11-29T09:00:05Z"),
            ],
        )
        _writeLines(
            subNoUserPath,
            [
                {"step_index": 0, "type": "SYSTEM_MESSAGE", "status": "DONE", "created_at": "2026-11-29T09:00:00Z", "content": "subagent init"},
                _assistantStep(1, "Subagent verdict.", "2026-11-29T09:00:05Z"),
            ],
        )

        # First run baselines existing files at EOF and sends nothing.
        hb1 = runCapture(
            self.config, hostname="macbook", now=lambda: "2026-11-29T10:00:00+00:00"
        )
        self.assertEqual(hb1["failures"], 0)
        self.assertEqual(hb1["filesBaselined"], 1)
        self.assertEqual(hb1["subagentFilesSkipped"], 2)
        self.assertEqual(hb1["turnsSent"], 0)
        self.assertFalse((self.outboxDir / "payloads.jsonl").exists())

        # Append new turns (including a canary secret) and add a brand-new conversation.
        _appendLines(
            rootPath,
            [
                _userStep(2, f"Remember key {_CANARY_KEY} stays private.", "2026-11-29T10:05:00Z"),
                _assistantStep(3, None, "2026-11-29T10:05:02Z", toolCalls=[{"name": "run_command"}]),
                _assistantStep(4, "Noted, no keys stored in config.", "2026-11-29T10:05:10Z"),
            ],
        )
        newPath = self._transcript(self.appRoot, "conv-new-2")
        _writeLines(
            newPath,
            [
                _userStep(0, "Brand new desktop conversation.", "2026-11-29T10:06:00Z"),
                _assistantStep(1, "Ready to help.", "2026-11-29T10:06:05Z"),
            ],
        )

        hb2 = runCapture(
            self.config, hostname="macbook", now=lambda: "2026-11-29T10:10:00+00:00"
        )
        self.assertEqual(hb2["failures"], 0)
        self.assertEqual(hb2["payloadsSent"], 2)
        self.assertEqual(hb2["turnsSent"], 4)
        self.assertEqual(hb2["turnsRedacted"], 1)

        outLines = (self.outboxDir / "payloads.jsonl").read_text(encoding="utf-8").splitlines()
        results = list(checkPayloads(outLines, "antigravity", [_CANARY_KEY]))
        self.assertTrue(all(ok for ok, _, _ in results), results)

        payloads = [json.loads(line) for line in outLines]
        self.assertEqual(
            hindsightRetainRequest(payloads[0])["items"][0]["context"],
            "Antigravity session transcript",
        )
        self.assertIn("project:demo-app", payloads[0]["tags"])
        # Cursor file must be owner-only (0600)
        cursorPath = self.stateDir / "cursors-dryRun.json"
        self.assertEqual(stat.S_IMODE(cursorPath.stat().st_mode), 0o600)

    def test_globalGateRequiresAllowGlobal(self) -> None:
        cfg = CaptureConfig(
            projectsRoot=self.geminiRoot,
            stateDirectory=self.stateDir,
            outboxDirectory=self.outboxDir,
            sender="hindsight",
            hindsightBaseUrl="http://127.0.0.1:8888",
            hindsightBankId="global",
            hindsightApiKeyFile=self.root / "key",
        )
        with self.assertRaises(ValueError):
            runCapture(cfg, allowGlobal=False)

    def test_zeroFilesCountsAsFailure(self) -> None:
        hb = runCapture(self.config, now=lambda: "2026-11-29T10:00:00+00:00")
        self.assertEqual(hb["failures"], 1)
        self.assertEqual(hb["filesScanned"], 0)

    def test_failedSendRetriesExactSamePendingPayload(self) -> None:
        path = self._transcript(self.cliRoot, "conv-retry")
        _writeLines(path, [_userStep(0, "Old.", "2026-11-29T09:00:00Z")])
        runCapture(self.config, hostname="macbook", now=lambda: "2026-11-29T10:00:00+00:00")
        _appendLines(path, [_userStep(1, "Retry me.", "2026-11-29T10:05:00Z")])

        sent: list[dict[str, Any]] = []

        class FlakySender:
            def __init__(self) -> None:
                self.fail = True

            def send(self, payload: dict[str, Any]) -> None:
                if self.fail:
                    raise SendError("boom")
                sent.append(payload)

        sender = FlakySender()
        hbFail = runCapture(
            self.config, sender=sender, hostname="macbook", now=lambda: "2026-11-29T10:06:00+00:00"
        )
        self.assertEqual(hbFail["failures"], 1)
        self.assertEqual(sent, [])

        sender.fail = False
        hbOk = runCapture(
            self.config, sender=sender, hostname="macbook", now=lambda: "2026-11-29T10:07:00+00:00"
        )
        self.assertEqual(hbOk["failures"], 0)
        self.assertEqual(len(sent), 1)
        self.assertEqual(sent[0]["documentId"], "conv-retry:step1")

    def test_defaultConfigPointsAtGeminiAndAntigravityState(self) -> None:
        cfg = loadAntigravityConfig(None, home=self.root)
        self.assertEqual(cfg.sender, "dryRun")
        self.assertEqual(cfg.projectsRoot, self.root / ".gemini")
        self.assertEqual(cfg.stateDirectory, self.root / ".local/state/memoryCapture/antigravity")


if __name__ == "__main__":
    unittest.main()
