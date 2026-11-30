"""Tests for forward-only Grok Bot capture (memoryOs/grokBotCapture.py).

All replica blobs, bot names, ids, and canary secrets below are invented placeholders.
"""

from __future__ import annotations

import base64
import json
import stat
import tempfile
import unittest
from pathlib import Path
from typing import Any

from memoryOs.grokBotCapture import (
    decodeBlobKey,
    extractEntry,
    loadGrokBotConfig,
    runCapture,
)
from memoryOs.timerCapture import CaptureConfig, SendError, hindsightRetainRequest
from scripts.connectionChecks import checkPayloads

_CANARY_KEY = "sk-ant-api03-placeholderGrokBotCanarySecret1234567890abcdef"
_ACCOUNT = "sand.client.slice.account.google-oauth2%7Cuser_placeholder"


def _blobPath(root: Path, key: str) -> Path:
    stem = base64.b32encode(key.encode("utf-8")).decode("ascii").rstrip("=").lower()
    return root / f"{stem}.blob"


def _writeBlob(root: Path, key: str, value: dict[str, Any]) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    path = _blobPath(root, key)
    path.write_text(json.dumps({"schemaVersion": 1, "value": value}), encoding="utf-8")
    return path


class GrokBotExtractTests(unittest.TestCase):
    def test_decodeBlobKeyRoundTripsBase32(self) -> None:
        key = f"{_ACCOUNT}.transcript.replicas.bot-uuid-1"
        path = _blobPath(Path("/tmp"), key)
        self.assertEqual(decodeBlobKey(path), key)

    def test_keepsDirectHumanMessagesAndTextSendMessagesOnly(self) -> None:
        human = {
            "kind": "message",
            "id": "t1u",
            "role": "user",
            "content": "Set target launch date to Jan 1.",
            "isStreaming": False,
            "timestampMs": 1795946700000,
        }
        botReply = {
            "kind": "send-message",
            "id": "t1s0",
            "message": {"type": "text", "content": "Recorded Jan 1 as target."},
            "timestampMs": 1795946705000,
        }
        botToBotIn = {
            "kind": "message",
            "id": "t2u",
            "role": "user",
            "content": "dr eggbot here.",
            "fromAgent": {"id": "other", "name": "dr eggbot"},
            "isStreaming": False,
            "timestampMs": 1795946710000,
        }
        botToBotOut = {
            "kind": "message",
            "id": "agent-outbound-1",
            "role": "assistant",
            "content": "telling other bot",
            "toAgent": {"id": "other"},
            "isStreaming": False,
            "timestampMs": 1795946715000,
        }
        streaming = {
            "kind": "message",
            "id": "t3u",
            "role": "user",
            "content": "partial...",
            "isStreaming": True,
            "timestampMs": 1795946720000,
        }
        widget = {
            "kind": "send-message",
            "id": "t3s0",
            "message": {"type": "widget", "widget": {"prompt": "pick one"}},
            "timestampMs": 1795946725000,
        }

        self.assertEqual(extractEntry(human), ("user", "Set target launch date to Jan 1."))
        self.assertEqual(extractEntry(botReply), ("assistant", "Recorded Jan 1 as target."))
        self.assertIsNone(extractEntry(botToBotIn))
        self.assertIsNone(extractEntry(botToBotOut))
        self.assertIsNone(extractEntry(streaming))
        self.assertIsNone(extractEntry(widget))


class GrokBotCaptureFlowTests(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.persistDir = self.root / "sand-client-persistence"
        self.stateDir = self.root / "state"
        self.outboxDir = self.stateDir / "outbox"
        self.config = CaptureConfig(
            projectsRoot=self.persistDir,
            stateDirectory=self.stateDir,
            outboxDirectory=self.outboxDir,
            sender="dryRun",
        )

    def test_baselinesExistingCapturesNewExcludesBotToBotAndPassesContract(self) -> None:
        _writeBlob(
            self.persistDir,
            f"{_ACCOUNT}.roster.last-roster",
            {
                "rows": [
                    {"id": "bot-1", "name": "dr eggbot"},
                    {"id": "bot-2", "name": "Social Desk"},
                ]
            },
        )
        # 2026-11-29T09:00:00Z = 1795942800000 ms; 10:00:00Z = 1795946400000 ms
        oldEntries = [
            {
                "kind": "message",
                "id": "t0u",
                "role": "user",
                "content": "Old human message",
                "isStreaming": False,
                "timestampMs": 1795942800000,
                "seq": 1,
            },
            {
                "kind": "send-message",
                "id": "t0s0",
                "message": {"type": "text", "content": "Old bot reply"},
                "timestampMs": 1795942805000,
                "seq": 2,
            },
        ]
        _writeBlob(
            self.persistDir,
            f"{_ACCOUNT}.transcript.replicas.bot-1",
            {"entries": oldEntries, "persistedAt": 1795942810000},
        )

        # First run baselines existing entries and sends nothing
        hb1 = runCapture(
            self.config, hostname="macbook", now=lambda: "2026-11-29T10:00:00+00:00"
        )
        self.assertEqual(hb1["failures"], 0)
        self.assertEqual(hb1["filesBaselined"], 1)
        self.assertEqual(hb1["turnsSent"], 0)

        # Update bot-1 blob with new entries (human + bot-to-bot + bot reply + canary)
        newEntries = oldEntries + [
            {
                "kind": "message",
                "id": "t1u",
                "role": "user",
                "content": f"Keep {_CANARY_KEY} secret <system-reminder>x</system-reminder>",
                "isStreaming": False,
                "timestampMs": 1795946700000,
                "seq": 3,
            },
            {
                "kind": "message",
                "id": "t1bot",
                "role": "user",
                "content": "Internal bot chatter",
                "fromAgent": {"id": "bot-2", "name": "Social Desk"},
                "isStreaming": False,
                "timestampMs": 1795946702000,
                "seq": 4,
            },
            {
                "kind": "send-message",
                "id": "t1s0",
                "message": {"type": "text", "content": "Confirmed, never storing keys."},
                "timestampMs": 1795946705000,
                "seq": 5,
            },
        ]
        _writeBlob(
            self.persistDir,
            f"{_ACCOUNT}.transcript.replicas.bot-1",
            {"entries": newEntries, "persistedAt": 1795946710000},
        )
        # Also add a brand-new bot created after initialization
        _writeBlob(
            self.persistDir,
            f"{_ACCOUNT}.transcript.replicas.bot-2",
            {
                "entries": [
                    {
                        "kind": "message",
                        "id": "t0u",
                        "role": "user",
                        "content": "Draft Monday posts.",
                        "isStreaming": False,
                        "timestampMs": 1795946760000,
                        "seq": 1,
                    },
                    {
                        "kind": "send-message",
                        "id": "t0s0",
                        "message": {"type": "text", "content": "Drafting now."},
                        "timestampMs": 1795946765000,
                        "seq": 2,
                    },
                ],
                "persistedAt": 1795946770000,
            },
        )

        hb2 = runCapture(
            self.config, hostname="macbook", now=lambda: "2026-11-29T10:10:00+00:00"
        )
        self.assertEqual(hb2["failures"], 0)
        self.assertEqual(hb2["payloadsSent"], 2)
        self.assertEqual(hb2["turnsSent"], 4)
        self.assertEqual(hb2["turnsRedacted"], 1)

        outLines = (self.outboxDir / "payloads.jsonl").read_text(encoding="utf-8").splitlines()
        results = list(checkPayloads(outLines, "grok-bot", [_CANARY_KEY]))
        self.assertTrue(all(ok for ok, _, _ in results), results)
        payloads = [json.loads(l) for l in outLines]
        self.assertIn("project:dr-eggbot", payloads[0]["tags"])
        self.assertIn("project:Social-Desk", payloads[1]["tags"])
        self.assertEqual(
            hindsightRetainRequest(payloads[0])["items"][0]["context"],
            "Grok Bot session transcript",
        )
        self.assertEqual(stat.S_IMODE((self.stateDir / "cursors-dryRun.json").stat().st_mode), 0o600)

        # Running again with no changes sends 0 turns
        hb3 = runCapture(
            self.config, hostname="macbook", now=lambda: "2026-11-29T10:15:00+00:00"
        )
        self.assertEqual(hb3["failures"], 0)
        self.assertEqual(hb3["turnsSent"], 0)

    def test_globalGateRequiresAllowGlobal(self) -> None:
        cfg = CaptureConfig(
            projectsRoot=self.persistDir,
            stateDirectory=self.stateDir,
            outboxDirectory=self.outboxDir,
            sender="hindsight",
            hindsightBaseUrl="http://127.0.0.1:8888",
            hindsightBankId="global",
            hindsightApiKeyFile=self.root / "key",
        )
        with self.assertRaises(ValueError):
            runCapture(cfg, allowGlobal=False)

    def test_zeroReplicasCountsAsFailure(self) -> None:
        hb = runCapture(self.config, now=lambda: "2026-11-29T10:00:00+00:00")
        self.assertEqual(hb["failures"], 1)

    def test_retryPreservesDocumentId(self) -> None:
        _writeBlob(
            self.persistDir,
            f"{_ACCOUNT}.transcript.replicas.bot-retry",
            {
                "entries": [
                    {
                        "kind": "message",
                        "id": "t0u",
                        "role": "user",
                        "content": "Old",
                        "isStreaming": False,
                        "timestampMs": 1795942800000,
                        "seq": 1,
                    }
                ],
                "persistedAt": 1795942800000,
            },
        )
        runCapture(self.config, hostname="macbook", now=lambda: "2026-11-29T10:00:00+00:00")
        _writeBlob(
            self.persistDir,
            f"{_ACCOUNT}.transcript.replicas.bot-retry",
            {
                "entries": [
                    {
                        "kind": "message",
                        "id": "t0u",
                        "role": "user",
                        "content": "Old",
                        "isStreaming": False,
                        "timestampMs": 1795942800000,
                        "seq": 1,
                    },
                    {
                        "kind": "message",
                        "id": "t1u",
                        "role": "user",
                        "content": "New",
                        "isStreaming": False,
                        "timestampMs": 1795946700000,
                        "seq": 2,
                    },
                ],
                "persistedAt": 1795946700000,
            },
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
        self.assertEqual(sent[0]["documentId"], "bot-retry:t1u")

    def test_defaultConfigPointsAtGrokBotPersistence(self) -> None:
        cfg = loadGrokBotConfig(None, home=self.root)
        self.assertEqual(cfg.sender, "dryRun")
        self.assertEqual(
            cfg.projectsRoot,
            self.root / "Library/Application Support/Grok Bot/sand-client-persistence",
        )
        self.assertEqual(cfg.stateDirectory, self.root / ".local/state/memoryCapture/grokBot")


if __name__ == "__main__":
    unittest.main()
