"""Tests for forward-only Grok CLI capture (memoryOs/grokCapture.py).

All transcripts, ids, paths, and canary secrets below are invented placeholders.
"""

from __future__ import annotations

import json
import stat
import tempfile
import unittest
from pathlib import Path
from typing import Any

from memoryOs.grokCapture import extractTurn, loadGrokConfig, runCapture
from memoryOs.timerCapture import CaptureConfig, SendError, hindsightRetainRequest
from scripts.connectionChecks import checkPayloads

_CANARY_KEY = "sk-ant-api03-placeholderGrokCanarySecret1234567890abcdef"


def _updateLine(
    ts: int, sessionId: str, kind: str, text: str = "", *, timestampUs: int | None = None
) -> dict[str, Any]:
    update: dict[str, Any] = {"sessionUpdate": kind}
    if text:
        update["content"] = {"type": "text", "text": text}
    obj: dict[str, Any] = {
        "timestamp": ts,
        "method": "session/update",
        "params": {"sessionId": sessionId, "update": update},
    }
    if timestampUs is not None:
        obj["timestamp_us"] = timestampUs
    return obj


def _writeSession(
    sessionsRoot: Path,
    encodedCwd: str,
    sessionId: str,
    cwd: str,
    createdAt: str,
    lines: list[dict[str, Any]],
) -> Path:
    sdir = sessionsRoot / encodedCwd / sessionId
    sdir.mkdir(parents=True, exist_ok=True)
    (sdir / "summary.json").write_text(
        json.dumps(
            {
                "info": {"id": sessionId, "cwd": cwd},
                "created_at": createdAt,
            }
        ),
        encoding="utf-8",
    )
    upd = sdir / "updates.jsonl"
    with upd.open("w", encoding="utf-8") as handle:
        for line in lines:
            handle.write(json.dumps(line) + "\n")
    return upd


class GrokExtractTurnTests(unittest.TestCase):
    def test_extractsUserAndAgentChunksAndIgnoresThoughtsToolsAndHooks(self) -> None:
        self.assertEqual(
            extractTurn(_updateLine(1795900000, "s1", "user_message_chunk", "Ship clean code.")),
            ("user", "Ship clean code."),
        )
        self.assertEqual(
            extractTurn(_updateLine(1795900005, "s1", "agent_message_chunk", "Tests are green.")),
            ("assistant", "Tests are green."),
        )
        for ignored in (
            "agent_thought_chunk",
            "tool_call",
            "tool_call_update",
            "hook_execution",
            "turn_completed",
        ):
            self.assertIsNone(extractTurn(_updateLine(1795900005, "s1", ignored, "ignored")))

    def test_sanitizesRawReminderAndPasteMarkers(self) -> None:
        res = extractTurn(
            _updateLine(
                1795900000,
                "s1",
                "user_message_chunk",
                'See <pasted_content id="1">copied text</pasted_content id="1"> <system-reminder>x</system-reminder>',
            )
        )
        assert res is not None
        self.assertEqual(res[0], "user")
        self.assertNotIn("<pasted_content", res[1])
        self.assertNotIn("<system-reminder>", res[1])
        self.assertIn("> copied text", res[1])


class GrokCaptureFlowTests(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.sessionsRoot = self.root / ".grok" / "sessions"
        self.stateDir = self.root / "state"
        self.outboxDir = self.stateDir / "outbox"
        self.config = CaptureConfig(
            projectsRoot=self.sessionsRoot,
            stateDirectory=self.stateDir,
            outboxDirectory=self.outboxDir,
            sender="dryRun",
        )

    def test_baselinesExistingCapturesNewExcludesSubagentsAndPassesContract(self) -> None:
        # 2026-11-29T09:00:00Z = 1795942800; 10:00:00Z = 1795946400; 10:05:00Z = 1795946700
        upd = _writeSession(
            self.sessionsRoot,
            "%2FUsers%2Fexample%2Fprojects%2Fdemo-os",
            "01a227ac-0001",
            "/Users/example/projects/demo-os",
            "2026-11-29T09:00:00Z",
            [
                _updateLine(1795942800, "01a227ac-0001", "user_message_chunk", "Old prompt"),
                _updateLine(1795942805, "01a227ac-0001", "agent_message_chunk", "Old reply"),
            ],
        )
        # Subagent session under subagents/ must be ignored
        subDir = upd.parent / "subagents" / "child-1"
        subDir.mkdir(parents=True)
        (subDir / "updates.jsonl").write_text(
            json.dumps(_updateLine(1795946700, "child-1", "user_message_chunk", "Subagent")) + "\n",
            encoding="utf-8",
        )

        hb1 = runCapture(
            self.config, hostname="macbook", now=lambda: "2026-11-29T10:00:00+00:00"
        )
        self.assertEqual(hb1["failures"], 0)
        self.assertEqual(hb1["filesBaselined"], 1)
        self.assertEqual(hb1["turnsSent"], 0)

        # Append new turns (with canary secret) + create a brand new session
        with upd.open("a", encoding="utf-8") as handle:
            handle.write(
                json.dumps(
                    _updateLine(
                        1795946700,
                        "01a227ac-0001",
                        "user_message_chunk",
                        f"Do not log {_CANARY_KEY} anywhere.",
                    )
                )
                + "\n"
            )
            handle.write(
                json.dumps(
                    _updateLine(
                        1795946702, "01a227ac-0001", "agent_thought_chunk", "internal thinking"
                    )
                )
                + "\n"
            )
            handle.write(
                json.dumps(
                    _updateLine(
                        1795946705,
                        "01a227ac-0001",
                        "agent_message_chunk",
                        "Understood, redacting credentials.",
                    )
                )
                + "\n"
            )

        _writeSession(
            self.sessionsRoot,
            "%2FUsers%2Fexample",
            "01a227ac-0002",
            "/Users/example",
            "2026-11-29T10:06:00Z",
            [
                _updateLine(1795946760, "01a227ac-0002", "user_message_chunk", "Fresh Grok session."),
                _updateLine(1795946765, "01a227ac-0002", "agent_message_chunk", "Ready."),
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
        results = list(checkPayloads(outLines, "grok", [_CANARY_KEY]))
        self.assertTrue(all(ok for ok, _, _ in results), results)
        payloads = [json.loads(l) for l in outLines]
        self.assertEqual(
            hindsightRetainRequest(payloads[0])["items"][0]["context"],
            "Grok CLI session transcript",
        )
        self.assertEqual(stat.S_IMODE((self.stateDir / "cursors-dryRun.json").stat().st_mode), 0o600)

    def test_globalGateRequiresAllowGlobal(self) -> None:
        cfg = CaptureConfig(
            projectsRoot=self.sessionsRoot,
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

    def test_retryPreservesDocumentIdAndText(self) -> None:
        upd = _writeSession(
            self.sessionsRoot,
            "%2FUsers%2Fexample",
            "01a227ac-retry",
            "/Users/example",
            "2026-11-29T09:00:00Z",
            [_updateLine(1795942800, "01a227ac-retry", "user_message_chunk", "Old")],
        )
        runCapture(self.config, hostname="macbook", now=lambda: "2026-11-29T10:00:00+00:00")
        with upd.open("a", encoding="utf-8") as handle:
            handle.write(
                json.dumps(_updateLine(1795946700, "01a227ac-retry", "user_message_chunk", "New"))
                + "\n"
            )

        sent: list[dict[str, Any]] = []

        class Flaky:
            fail = True

            def send(self, payload: dict[str, Any]) -> None:
                if self.fail:
                    raise SendError("down")
                sent.append(payload)

        sender = Flaky()
        self.assertEqual(
            runCapture(self.config, sender=sender, hostname="macbook", now=lambda: "2026-11-29T10:06:00+00:00")["failures"],
            1,
        )
        sender.fail = False
        self.assertEqual(
            runCapture(self.config, sender=sender, hostname="macbook", now=lambda: "2026-11-29T10:07:00+00:00")["failures"],
            0,
        )
        self.assertEqual(len(sent), 1)
        self.assertTrue(sent[0]["documentId"].startswith("01a227ac-retry:"))

    def test_defaultConfigPointsAtGrokSessions(self) -> None:
        cfg = loadGrokConfig(None, home=self.root)
        self.assertEqual(cfg.sender, "dryRun")
        self.assertEqual(cfg.projectsRoot, self.root / ".grok/sessions")
        self.assertEqual(cfg.stateDirectory, self.root / ".local/state/memoryCapture/grok")


if __name__ == "__main__":
    unittest.main()
