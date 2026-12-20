from __future__ import annotations

import importlib.util
import json
import os
import stat
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path
from unittest import mock

_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "memoryCaptureHook.py"
_SPEC = importlib.util.spec_from_file_location("memoryCaptureHook", _SCRIPT)
assert _SPEC is not None and _SPEC.loader is not None
hook = importlib.util.module_from_spec(_SPEC)
sys.modules["memoryCaptureHook"] = hook
_SPEC.loader.exec_module(hook)

SECRET_USER = "canary-user-text-4f2a"
SECRET_ASSISTANT = "canary-assistant-text-9c1e"


def _transcriptLine(kind: str, content: object, **extra: object) -> str:
    entry = {"type": kind, "message": {"role": kind, "content": content}, **extra}
    return json.dumps(entry)


class HookTestCase(unittest.TestCase):
    """Base for every hook test: the real capture spool is out of reach.

    ``deliverTurn`` replays the capture spool after an accepted delivery and
    spools the turn after a refused one. A fake gateway that answers
    ``stored`` would purge real spooled turns from the owner's spool (this
    happened on 2026-09-17: one unguarded test consumed 20 real turns). A test
    that needs a spool supplies its own stand-in; any call that falls through
    to the real opener is recorded here and fails the test at cleanup, even
    though the hook swallows spool errors by design.
    """

    def setUp(self) -> None:
        super().setUp()
        self.realSpoolReached: list[str] = []

        def refuseRealSpool() -> object:
            self.realSpoolReached.append(self.id())
            raise AssertionError("a hook test reached the real capture spool")

        patcher = mock.patch.object(hook, "_openSpool", refuseRealSpool)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.addCleanup(
            lambda: self.assertEqual(
                self.realSpoolReached, [], "the test reached the real capture spool"
            )
        )


class RealSpoolGuardTests(HookTestCase):
    def test_the_real_spool_opener_is_replaced_and_every_call_is_recorded(
        self,
    ) -> None:
        with self.assertRaises(AssertionError):
            hook._openSpool()
        self.assertEqual(self.realSpoolReached, [self.id()])
        # This call was the assertion under test; the cleanup check is for the others.
        self.realSpoolReached.clear()

    def test_a_swallowed_guard_error_still_fails_the_test_at_cleanup(self) -> None:
        class _Unguarded(HookTestCase):
            def runTest(self) -> None:
                # The hook swallows spool errors by design, as deliverTurn does.
                hook._replaySpool({})

        result = unittest.TestResult()
        with tempfile.TemporaryDirectory() as directory:
            state = Path(directory) / "state"
            with (
                mock.patch.object(hook, "STATE_DIRECTORY", state),
                mock.patch.object(hook, "LOG_PATH", state / "capture.log"),
            ):
                _Unguarded().run(result)
        self.assertEqual(len(result.failures) + len(result.errors), 1)
        self.assertEqual(self.realSpoolReached, [])


class ClaudeTranscriptTests(HookTestCase):
    def _write(self, lines: list[str]) -> Path:
        directory = Path(tempfile.mkdtemp())
        self.addCleanup(
            lambda: __import__("shutil").rmtree(directory, ignore_errors=True)
        )
        path = directory / "transcript.jsonl"
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return path

    def test_last_human_prompt_and_following_assistant_text(self) -> None:
        path = self._write(
            [
                _transcriptLine("user", "earlier question"),
                _transcriptLine(
                    "assistant", [{"type": "text", "text": "earlier answer"}]
                ),
                _transcriptLine("user", [{"type": "text", "text": SECRET_USER}]),
                _transcriptLine(
                    "assistant",
                    [
                        {"type": "tool_use", "id": "t1", "name": "Bash", "input": {}},
                        {"type": "text", "text": "first part"},
                    ],
                ),
                _transcriptLine(
                    "user",
                    [
                        {
                            "type": "tool_result",
                            "tool_use_id": "t1",
                            "content": "tool output",
                        }
                    ],
                ),
                _transcriptLine(
                    "assistant", [{"type": "text", "text": SECRET_ASSISTANT}]
                ),
                "not json",
                _transcriptLine("user", "sidechain prompt", isSidechain=True),
            ]
        )
        result = hook.turnFromClaudeTranscript(path)
        assert result is not None
        userText, assistantText = result
        self.assertEqual(userText, SECRET_USER)
        self.assertEqual(assistantText, f"first part\n{SECRET_ASSISTANT}")
        self.assertNotIn("tool output", assistantText)

    def test_a_peer_reply_is_never_attached_to_an_earlier_human_prompt(self):
        path = self._write([
            _transcriptLine("user", "[TYPED]"), _transcriptLine("assistant", "[REPLY]"),
            _transcriptLine("user", "<system-reminder>[NOTICE]</system-reminder>"
                                    "<cross-session-message>[PEER]</cross-session-message>"),
            _transcriptLine("assistant", "[REPLY TO PEER]")])
        self.assertEqual(hook.turnFromClaudeTranscript(path), ("[TYPED]", "[REPLY]"))

    def test_meta_and_empty_prompts_are_ignored(self) -> None:
        path = self._write(
            [
                _transcriptLine("user", "real prompt"),
                _transcriptLine("assistant", [{"type": "text", "text": "real answer"}]),
                _transcriptLine("user", "injected", isMeta=True),
                _transcriptLine("user", "   "),
            ]
        )
        result = hook.turnFromClaudeTranscript(path)
        self.assertEqual(result, ("real prompt", "real answer"))

    def test_missing_assistant_text_yields_no_turn(self) -> None:
        path = self._write([_transcriptLine("user", "prompt only")])
        self.assertIsNone(hook.turnFromClaudeTranscript(path))
        self.assertIsNone(hook.turnFromClaudeTranscript(path.parent / "absent.jsonl"))

    def test_hook_payload_builds_a_valid_completed_turn(self) -> None:
        path = self._write(
            [
                _transcriptLine("user", SECRET_USER),
                _transcriptLine(
                    "assistant", [{"type": "text", "text": SECRET_ASSISTANT}]
                ),
            ]
        )
        turn = hook.turnFromClaudeHook(
            {
                "session_id": "abc-123",
                "transcript_path": str(path),
                "cwd": "/Users/example/projects/some project!",
                "hook_event_name": "Stop",
            }
        )
        assert turn is not None
        self.assertEqual(
            set(turn),
            {
                "turnId",
                "sessionId",
                "project",
                "agentPeer",
                "userText",
                "assistantText",
                "completedAt",
            },
        )
        self.assertEqual(turn["agentPeer"], "claude-code")
        self.assertEqual(turn["sessionId"], "abc-123")
        self.assertEqual(turn["project"], "some-project")
        self.assertTrue(turn["turnId"].startswith("claude-code:abc-123:"))
        self.assertRegex(turn["turnId"], r"^[A-Za-z0-9][A-Za-z0-9_.:/-]{0,127}$")
        self.assertIn("+00:00", turn["completedAt"])
        # Deterministic identity: the same turn produces the same turnId.
        again = hook.turnFromClaudeHook(
            {"session_id": "abc-123", "transcript_path": str(path), "cwd": "/tmp/x"}
        )
        assert again is not None
        self.assertEqual(again["turnId"], turn["turnId"])
        self.assertIsNone(
            hook.turnFromClaudeHook(
                {
                    "session_id": "abc",
                    "transcript_path": str(path),
                    "hook_event_name": "Other",
                }
            )
        )

    def test_completed_at_is_the_last_answering_entry_of_the_transcript(self) -> None:
        path = self._write(
            [
                _transcriptLine(
                    "user", "earlier prompt", timestamp="2026-09-15T05:40:00.000Z"
                ),
                _transcriptLine(
                    "assistant",
                    [{"type": "text", "text": "earlier answer"}],
                    timestamp="2026-09-15T05:41:00.000Z",
                ),
                _transcriptLine(
                    "user", SECRET_USER, timestamp="2026-09-15T05:53:01.250Z"
                ),
                _transcriptLine(
                    "assistant",
                    [{"type": "text", "text": "first part"}],
                    timestamp="2026-09-15T05:53:10.123Z",
                ),
                _transcriptLine(
                    "assistant",
                    [{"type": "text", "text": SECRET_ASSISTANT}],
                    timestamp="2026-09-15T07:53:12.900+02:00",
                ),
                _transcriptLine(
                    "assistant",
                    [{"type": "tool_use", "id": "t9", "name": "Bash", "input": {}}],
                    timestamp="2026-09-15T05:59:59.000Z",
                ),
            ]
        )
        turn = hook.turnFromClaudeHook(
            {"session_id": "abc-123", "transcript_path": str(path), "cwd": "/tmp/x"}
        )
        assert turn is not None
        self.assertEqual(turn["completedAt"], "2026-09-15T05:53:12+00:00")

    def test_a_repeated_stop_for_one_exchange_builds_the_identical_turn(self) -> None:
        # Claude Code can fire Stop twice for one exchange (2026-09-15, 4 seconds
        # apart). The turn id is derived from the text, so a clock-based
        # completedAt made the second payload a conflicting copy of the first:
        # the receipt store refused it for good and it blocked the spool.
        path = self._write(
            [
                _transcriptLine(
                    "user", SECRET_USER, timestamp="2026-09-15T05:53:01.250Z"
                ),
                _transcriptLine(
                    "assistant",
                    [{"type": "text", "text": SECRET_ASSISTANT}],
                    timestamp="2026-09-15T05:53:12.900Z",
                ),
            ]
        )
        payload = {
            "session_id": "abc-123",
            "transcript_path": str(path),
            "cwd": "/tmp/x",
        }
        first = hook.turnFromClaudeHook(payload)
        realDatetime = hook.datetime
        with mock.patch.object(hook, "datetime") as clock:
            clock.now.return_value = realDatetime(2030, 1, 1, tzinfo=hook.UTC)
            clock.fromisoformat.side_effect = realDatetime.fromisoformat
            second = hook.turnFromClaudeHook(payload)
        assert first is not None
        self.assertEqual(first, second)
        self.assertEqual(first["completedAt"], "2026-09-15T05:53:12+00:00")

    def test_completed_at_falls_back_to_the_clock_without_a_usable_timestamp(
        self,
    ) -> None:
        for extra in ({}, {"timestamp": "yesterday"}, {"timestamp": 17}):
            with self.subTest(extra=extra):
                path = self._write(
                    [
                        _transcriptLine("user", SECRET_USER),
                        _transcriptLine(
                            "assistant",
                            [{"type": "text", "text": SECRET_ASSISTANT}],
                            **extra,
                        ),
                    ]
                )
                turn = hook.turnFromClaudeHook(
                    {"session_id": "abc", "transcript_path": str(path), "cwd": "/x"}
                )
                assert turn is not None
                parsed = hook.datetime.fromisoformat(turn["completedAt"])
                self.assertIsNotNone(parsed.tzinfo)
                self.assertGreater(parsed.year, 2025)

    def test_a_timestamp_without_an_offset_is_not_trusted(self) -> None:
        path = self._write(
            [
                _transcriptLine("user", SECRET_USER),
                _transcriptLine(
                    "assistant",
                    [{"type": "text", "text": SECRET_ASSISTANT}],
                    timestamp="2001-01-01T00:00:00",
                ),
            ]
        )
        turn = hook.turnFromClaudeHook(
            {"session_id": "abc", "transcript_path": str(path), "cwd": "/x"}
        )
        assert turn is not None
        self.assertFalse(turn["completedAt"].startswith("2001-"))


class CodexPayloadTests(HookTestCase):
    def test_turn_complete_payload(self) -> None:
        turn = hook.turnFromCodexNotify(
            {
                "type": "agent-turn-complete",
                "thread-id": "thread-1",
                "turn-id": "turn-9",
                "cwd": "/Users/example/projects/memoryOs",
                "input-messages": [SECRET_USER, "second line"],
                "last-assistant-message": SECRET_ASSISTANT,
            }
        )
        assert turn is not None
        self.assertEqual(turn["agentPeer"], "codex")
        self.assertEqual(turn["turnId"], "codex:thread-1:turn-9")
        self.assertEqual(turn["project"], "memoryOs")
        self.assertEqual(turn["userText"], f"{SECRET_USER}\nsecond line")
        self.assertEqual(turn["assistantText"], SECRET_ASSISTANT)

    def test_other_events_and_empty_turns_are_dropped(self) -> None:
        self.assertIsNone(hook.turnFromCodexNotify({"type": "something-else"}))
        self.assertIsNone(
            hook.turnFromCodexNotify(
                {
                    "type": "agent-turn-complete",
                    "input-messages": [],
                    "last-assistant-message": "x",
                }
            )
        )
        self.assertIsNone(
            hook.turnFromCodexNotify(
                {
                    "type": "agent-turn-complete",
                    "input-messages": ["q"],
                    "last-assistant-message": "",
                }
            )
        )

    def test_unsafe_identifiers_fall_back(self) -> None:
        turn = hook.turnFromCodexNotify(
            {
                "type": "agent-turn-complete",
                "thread-id": "bad id with spaces",
                "turn-id": "sk-proj-looks-like-a-key",
                "input-messages": ["q"],
                "last-assistant-message": "a",
            }
        )
        assert turn is not None
        self.assertEqual(turn["sessionId"], "unknown")
        self.assertRegex(turn["turnId"], r"^codex:unknown:[0-9a-f]{24}$")


class DeliveryTests(HookTestCase):
    def test_completed_turn_uses_fixed_mac_hook_ssh_transport(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            fakeSsh = root / "ssh"
            identity = root / "home" / ".ssh" / "memoryOs_macHook"
            identity.parent.mkdir(parents=True)
            fakeSsh.write_text(
                textwrap.dedent(
                    f"""\
                    #!{sys.executable}
                    import json, os, sys
                    assert sys.argv[1:] == [
                        "-i", {str(identity)!r},
                        "-o", "BatchMode=yes",
                        "-o", "ConnectTimeout=4",
                        "memory-gateway", "remember", "-",
                    ]
                    payload = json.loads(sys.stdin.read())
                    assert payload["userText"] == {SECRET_USER!r}
                    assert payload["assistantText"] == {SECRET_ASSISTANT!r}
                    assert "MEMORY_OS_HINDSIGHT_TOKEN" not in os.environ
                    assert "MEMORY_OS_HONCHO_TOKEN" not in os.environ
                    print(json.dumps({{"status": "stored", "turnKey": "turn:" + "a" * 64}}))
                    """
                ),
                encoding="utf-8",
            )
            fakeSsh.chmod(0o700)
            state = root / "state"
            spool = _MemorySpool()
            keychainSecret = mock.Mock(return_value="must-not-be-used")
            with (
                mock.patch.object(hook, "MEMORY_OS_TRANSPORT", "ssh"),
                mock.patch.object(hook, "SSH", fakeSsh),
                mock.patch.object(hook, "SSH_IDENTITY", identity),
                mock.patch.object(hook, "PYTHON", fakeSsh),
                mock.patch.object(hook, "GATEWAY_SCRIPT", root / "not-the-ssh-command"),
                mock.patch.object(hook, "STATE_DIRECTORY", state),
                mock.patch.object(hook, "LOG_PATH", state / "capture.log"),
                mock.patch.object(hook, "_keychainSecret", keychainSecret),
                mock.patch.object(hook, "_openSpool", lambda: spool),
                mock.patch.dict(os.environ, {"MEMORY_OS_TRANSPORT": "local"}),
            ):
                hook.deliverTurn(
                    {
                        "turnId": "codex:t:1",
                        "sessionId": "t",
                        "project": "p",
                        "agentPeer": "codex",
                        "userText": SECRET_USER,
                        "assistantText": SECRET_ASSISTANT,
                        "completedAt": "2026-09-01T00:00:00+00:00",
                    }
                )
            keychainSecret.assert_not_called()
            self.assertEqual(spool.count(), 0)
            logText = (state / "capture.log").read_text(encoding="utf-8")
            record = json.loads(logText.strip().splitlines()[-1])
            self.assertEqual(record["status"], "delivered")
            self.assertEqual(record["receiptStatus"], "stored")
            self.assertNotIn(SECRET_USER, logText)
            self.assertNotIn(SECRET_ASSISTANT, logText)

    def test_local_rollback_transport_uses_keychain_credentials_and_logs_content_free(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            fakeGateway = root / "fakeGateway.py"
            fakeGateway.write_text(
                textwrap.dedent(
                    """
                    import json, os, sys
                    payload = json.loads(sys.stdin.read())
                    assert os.environ["MEMORY_OS_HINDSIGHT_TOKEN"] == "hs-token"
                    assert os.environ["MEMORY_OS_HONCHO_TOKEN"] == "hc-token"
                    assert os.environ["MEMORY_OS_HONCHO_CAPTURE"] == "1"
                    assert sys.argv[1:] == ["remember", "-"]
                    print(json.dumps({"status": "stored", "turnKey": "turn:" + "a" * 64,
                                      "hindsight": {"status": "confirmation_required"},
                                      "honcho": {"status": "stored"}}))
                    """
                ),
                encoding="utf-8",
            )
            state = root / "state"
            secrets = {
                "com.memoryos.hindsightTenant": "hs-token",
                "com.memoryos.honchoClient": "hc-token",
            }
            spool = _MemorySpool()
            with (
                mock.patch.object(hook, "MEMORY_OS_TRANSPORT", "local"),
                mock.patch.object(hook, "PYTHON", Path(sys.executable)),
                mock.patch.object(hook, "GATEWAY_SCRIPT", fakeGateway),
                mock.patch.object(hook, "STATE_DIRECTORY", state),
                mock.patch.object(hook, "LOG_PATH", state / "capture.log"),
                mock.patch.object(
                    hook, "_keychainSecret", lambda service: secrets.get(service)
                ),
                mock.patch.object(hook, "_openSpool", lambda: spool),
            ):
                hook.deliverTurn(
                    {
                        "turnId": "codex:t:1",
                        "sessionId": "t",
                        "project": "p",
                        "agentPeer": "codex",
                        "userText": SECRET_USER,
                        "assistantText": SECRET_ASSISTANT,
                        "completedAt": "2026-09-01T00:00:00+00:00",
                    }
                )
            self.assertEqual(spool.count(), 0)
            logText = (state / "capture.log").read_text(encoding="utf-8")
            record = json.loads(logText.strip().splitlines()[-1])
            self.assertEqual(record["status"], "delivered")
            self.assertEqual(record["receiptStatus"], "stored")
            self.assertEqual(record["hindsight"], "confirmation_required")
            self.assertNotIn(SECRET_USER, logText)
            self.assertNotIn(SECRET_ASSISTANT, logText)
            self.assertEqual(
                stat.S_IMODE((state / "capture.log").stat().st_mode), 0o600
            )
            self.assertEqual(stat.S_IMODE(state.stat().st_mode), 0o700)

    def test_missing_credential_skips_delivery(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            state = Path(directory) / "state"
            calls: list[object] = []
            with (
                mock.patch.object(hook, "MEMORY_OS_TRANSPORT", "local"),
                mock.patch.object(hook, "STATE_DIRECTORY", state),
                mock.patch.object(hook, "LOG_PATH", state / "capture.log"),
                mock.patch.object(hook, "_keychainSecret", lambda service: None),
                mock.patch.object(
                    hook.subprocess, "run", lambda *a, **k: calls.append(a)
                ),
            ):
                hook.deliverTurn(
                    {
                        "turnId": "codex:t:1",
                        "sessionId": "t",
                        "project": "p",
                        "agentPeer": "codex",
                        "userText": "u",
                        "assistantText": "a",
                        "completedAt": "2026-09-01T00:00:00+00:00",
                    }
                )
            self.assertEqual(calls, [])
            record = json.loads(
                (state / "capture.log").read_text().strip().splitlines()[-1]
            )
            self.assertEqual(record["status"], "credential_missing")

    def test_main_never_fails_and_honors_the_disable_flag(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            state = Path(directory) / "state"
            state.mkdir(mode=0o700)
            with (
                mock.patch.object(hook, "STATE_DIRECTORY", state),
                mock.patch.object(hook, "LOG_PATH", state / "capture.log"),
                mock.patch.object(hook, "DISABLE_FLAG", state / "capture.disabled"),
                mock.patch.object(
                    hook.sys, "stdin", __import__("io").StringIO("{not json")
                ),
            ):
                self.assertEqual(hook.main([]), 0)
                (state / "capture.disabled").touch()
                self.assertEqual(hook.main(["--codex", "turn-ended", "{}"]), 0)
            self.assertNotIn("delivered", (state / "capture.log").read_text())


class _MemorySpool:
    """In-memory stand-in for memoryOs.captureSpool.CaptureSpool."""

    def __init__(self) -> None:
        self._entries: dict[str, dict[str, str]] = {}
        self._serial = 0

    @property
    def entries(self) -> list[dict[str, str]]:
        return list(self._entries.values())

    def enqueue(self, turn):
        self._serial += 1
        recordId = f"record-{self._serial}"
        self._entries[recordId] = dict(turn)
        return recordId

    def pending(self, *, limit=None):
        from types import SimpleNamespace

        rows = [
            SimpleNamespace(recordId=recordId, turn=dict(turn))
            for recordId, turn in self._entries.items()
        ]
        return rows if limit is None else rows[:limit]

    def count(self):
        return len(self._entries)

    def remove(self, recordId):
        return self._entries.pop(recordId, None) is not None


class SpoolIntegrationTests(HookTestCase):
    def _turn(self, index: int = 1) -> dict[str, str]:
        return {
            "turnId": f"codex:t:{index}",
            "sessionId": "t",
            "project": "p",
            "agentPeer": "codex",
            "userText": SECRET_USER,
            "assistantText": SECRET_ASSISTANT,
            "completedAt": "2026-09-01T00:00:00+00:00",
        }

    def _fakeGateway(self, root: Path, script: str) -> Path:
        path = root / "fakeGateway.py"
        path.write_text(textwrap.dedent(script), encoding="utf-8")
        return path

    def _patches(self, root: Path, gateway: Path, spool: _MemorySpool):
        state = root / "state"
        secrets = {
            "com.memoryos.hindsightTenant": "hs-token",
            "com.memoryos.honchoClient": "hc-token",
        }
        return (
            state,
            (
                mock.patch.object(hook, "MEMORY_OS_TRANSPORT", "local"),
                mock.patch.object(hook, "PYTHON", Path(sys.executable)),
                mock.patch.object(hook, "GATEWAY_SCRIPT", gateway),
                mock.patch.object(hook, "STATE_DIRECTORY", state),
                mock.patch.object(hook, "LOG_PATH", state / "capture.log"),
                mock.patch.object(
                    hook, "_keychainSecret", lambda service: secrets.get(service)
                ),
                mock.patch.object(hook, "_openSpool", lambda: spool),
            ),
        )

    def _lastRecords(self, state: Path) -> list[dict]:
        lines = (state / "capture.log").read_text(encoding="utf-8").strip().splitlines()
        return [json.loads(line) for line in lines]

    def test_a_failed_delivery_spools_the_turn_content_free(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            gateway = self._fakeGateway(
                root,
                """
                import json, sys
                sys.stdin.read()
                print(json.dumps({"status": "capture_failed", "turnKey": "turn:" + "b" * 64}))
                """,
            )
            spool = _MemorySpool()
            state, patches = self._patches(root, gateway, spool)
            with (
                patches[0],
                patches[1],
                patches[2],
                patches[3],
                patches[4],
                patches[5],
                patches[6],
            ):
                hook.deliverTurn(self._turn())
            self.assertEqual(len(spool.entries), 1)
            self.assertEqual(spool.entries[0]["userText"], SECRET_USER)
            records = self._lastRecords(state)
            self.assertEqual(records[-1]["status"], "spooled")
            self.assertEqual(records[-1]["pending"], 1)
            self.assertEqual(records[-2]["receiptStatus"], "capture_failed")
            logText = (state / "capture.log").read_text(encoding="utf-8")
            self.assertNotIn(SECRET_USER, logText)
            self.assertNotIn(SECRET_ASSISTANT, logText)

    def test_a_gateway_crash_spools_the_turn(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            gateway = self._fakeGateway(
                root, "import sys\nsys.stdin.read()\nsys.exit(1)\n"
            )
            spool = _MemorySpool()
            state, patches = self._patches(root, gateway, spool)
            with (
                patches[0],
                patches[1],
                patches[2],
                patches[3],
                patches[4],
                patches[5],
                patches[6],
            ):
                hook.deliverTurn(self._turn())
            self.assertEqual(len(spool.entries), 1)
            records = self._lastRecords(state)
            self.assertEqual(
                [r["status"] for r in records[-2:]], ["gateway_error", "spooled"]
            )

    def test_a_successful_delivery_replays_the_spool(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            counter = root / "calls.txt"
            gateway = self._fakeGateway(
                root,
                f"""
                import json, sys
                turn = json.loads(sys.stdin.read())
                with open({str(counter)!r}, "a") as handle:
                    handle.write(turn["turnId"] + "\\n")
                print(json.dumps({{"status": "stored", "turnKey": "turn:" + "c" * 64}}))
                """,
            )
            spool = _MemorySpool()
            spool.enqueue(self._turn(2))
            spool.enqueue(self._turn(3))
            state, patches = self._patches(root, gateway, spool)
            with (
                patches[0],
                patches[1],
                patches[2],
                patches[3],
                patches[4],
                patches[5],
                patches[6],
            ):
                hook.deliverTurn(self._turn(1))
            self.assertEqual(
                counter.read_text(encoding="utf-8").split(),
                ["codex:t:1", "codex:t:2", "codex:t:3"],
            )
            self.assertEqual(spool.count(), 0)
            records = self._lastRecords(state)
            self.assertEqual(records[-1]["status"], "spool_replayed")
            self.assertEqual(records[-1]["replayed"], 2)
            self.assertEqual(records[-1]["remaining"], 0)

    def test_unreachable_remote_spools_then_next_acceptance_replays_once(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            identity = root / "home" / ".ssh" / "memoryOs_macHook"
            identity.parent.mkdir(parents=True)
            reachable = root / "reachable"
            calls = root / "calls.txt"
            fakeSsh = root / "ssh"
            fakeSsh.write_text(
                textwrap.dedent(
                    f"""\
                    #!{sys.executable}
                    import json, os, sys
                    assert sys.argv[1:] == [
                        "-i", {str(identity)!r},
                        "-o", "BatchMode=yes",
                        "-o", "ConnectTimeout=4",
                        "memory-gateway", "remember", "-",
                    ]
                    turn = json.loads(sys.stdin.read())
                    if not os.path.exists({str(reachable)!r}):
                        raise SystemExit(255)
                    with open({str(calls)!r}, "a", encoding="utf-8") as handle:
                        handle.write(turn["turnId"] + "\\n")
                    print(json.dumps({{"status": "stored", "turnKey": "turn:" + "d" * 64}}))
                    """
                ),
                encoding="utf-8",
            )
            fakeSsh.chmod(0o700)
            spool = _MemorySpool()
            state = root / "state"
            keychainSecret = mock.Mock(return_value="must-not-be-used")
            with (
                mock.patch.object(hook, "MEMORY_OS_TRANSPORT", "ssh"),
                mock.patch.object(hook, "SSH", fakeSsh),
                mock.patch.object(hook, "SSH_IDENTITY", identity),
                mock.patch.object(hook, "PYTHON", fakeSsh),
                mock.patch.object(hook, "GATEWAY_SCRIPT", root / "not-the-ssh-command"),
                mock.patch.object(hook, "STATE_DIRECTORY", state),
                mock.patch.object(hook, "LOG_PATH", state / "capture.log"),
                mock.patch.object(hook, "_keychainSecret", keychainSecret),
                mock.patch.object(hook, "_openSpool", lambda: spool),
            ):
                hook.deliverTurn(self._turn(1))
                self.assertEqual(spool.count(), 1)
                reachable.touch()
                hook.deliverTurn(self._turn(2))
            keychainSecret.assert_not_called()
            self.assertEqual(
                calls.read_text(encoding="utf-8").splitlines(),
                [
                    "codex:t:2",
                    "codex:t:1",
                ],
            )
            self.assertEqual(spool.count(), 0)
            records = self._lastRecords(state)
            self.assertEqual(
                [record["status"] for record in records],
                ["gateway_error", "spooled", "delivered", "spool_replayed"],
            )
            self.assertEqual(records[-1]["replayed"], 1)
            self.assertEqual(records[-1]["remaining"], 0)
            logText = (state / "capture.log").read_text(encoding="utf-8")
            self.assertNotIn(SECRET_USER, logText)
            self.assertNotIn(SECRET_ASSISTANT, logText)

    def _conflictingHost(self, root: Path, identity: Path, held: bool) -> Path:
        """A fake ssh: turn 1 is refused as the host refuses a second capture of
        one exchange (exit 1, error on stderr, no receipt); ``status`` lists the
        turn key of turn 1 as stored when ``held``."""
        from memoryOs.memoryGateway import turnKeyFor

        heldKey = turnKeyFor("codex", "codex:t:1")
        fakeSsh = root / "ssh"
        fakeSsh.write_text(
            textwrap.dedent(
                f"""\
                #!{sys.executable}
                import json, sys
                prefix = ["-i", {str(identity)!r}, "-o", "BatchMode=yes",
                          "-o", "ConnectTimeout=4", "memory-gateway"]
                assert sys.argv[1:8] == prefix, sys.argv
                command = sys.argv[8:]
                with open({str(root / "calls.txt")!r}, "a", encoding="utf-8") as handle:
                    handle.write(" ".join(command) + "\\n")
                if command == ["status", "--newest-first", "--limit", "1000"]:
                    receipts = [{{"turnKey": {heldKey!r}, "status": "stored"}}] if {held!r} else []
                    receipts.append({{"turnKey": "turn:" + "9" * 64, "status": "capture_failed"}})
                    print(json.dumps({{"status": "ok", "counts": {{}}, "receipts": receipts}}))
                    raise SystemExit(0)
                assert command == ["remember", "-"], command
                turn = json.loads(sys.stdin.read())
                if turn["turnId"] == "codex:t:1":
                    sys.stderr.write(json.dumps({{"status": "error", "error": "request_rejected"}}) + "\\n")
                    raise SystemExit(1)
                print(json.dumps({{"status": "stored", "turnKey": "turn:" + "d" * 64}}))
                """
            ),
            encoding="utf-8",
        )
        fakeSsh.chmod(0o700)
        return fakeSsh

    def _deliverThroughFakeSsh(
        self, root: Path, fakeSsh: Path, identity: Path, spool: _MemorySpool
    ) -> list[dict]:
        state = root / "state"
        with (
            mock.patch.object(hook, "MEMORY_OS_TRANSPORT", "ssh"),
            mock.patch.object(hook, "SSH", fakeSsh),
            mock.patch.object(hook, "SSH_IDENTITY", identity),
            mock.patch.object(hook, "STATE_DIRECTORY", state),
            mock.patch.object(hook, "LOG_PATH", state / "capture.log"),
            mock.patch.object(hook, "_openSpool", lambda: spool),
        ):
            hook.deliverTurn(self._turn(3))
        return self._lastRecords(state)

    def test_a_second_capture_the_host_already_holds_is_released(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            identity = root / "home" / ".ssh" / "memoryOs_macHook"
            identity.parent.mkdir(parents=True)
            fakeSsh = self._conflictingHost(root, identity, held=True)
            spool = _MemorySpool()
            spool.enqueue(self._turn(1))
            spool.enqueue(self._turn(2))
            records = self._deliverThroughFakeSsh(root, fakeSsh, identity, spool)
            self.assertEqual(spool.count(), 0)
            self.assertEqual(records[-1]["status"], "spool_replayed")
            self.assertEqual(records[-1]["replayed"], 1)
            self.assertEqual(records[-1]["alreadyHeld"], 1)
            self.assertEqual(records[-1]["remaining"], 0)
            self.assertEqual(
                (root / "calls.txt").read_text(encoding="utf-8").splitlines(),
                [
                    "remember -",
                    "remember -",
                    "status --newest-first --limit 1000",
                    "remember -",
                ],
            )
            logText = (root / "state" / "capture.log").read_text(encoding="utf-8")
            self.assertNotIn(SECRET_USER, logText)
            self.assertNotIn(SECRET_ASSISTANT, logText)

    def test_a_refused_turn_the_host_does_not_hold_stays_in_the_spool(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            identity = root / "home" / ".ssh" / "memoryOs_macHook"
            identity.parent.mkdir(parents=True)
            fakeSsh = self._conflictingHost(root, identity, held=False)
            spool = _MemorySpool()
            spool.enqueue(self._turn(1))
            spool.enqueue(self._turn(2))
            records = self._deliverThroughFakeSsh(root, fakeSsh, identity, spool)
            self.assertEqual(spool.count(), 2, "nothing is dropped on a guess")
            self.assertEqual(records[-1]["status"], "spool_replayed")
            self.assertEqual(records[-1]["replayed"], 0)
            self.assertEqual(records[-1]["alreadyHeld"], 0)
            self.assertEqual(records[-1]["kept"], 2)

    def test_a_receipt_the_host_never_journaled_does_not_count_as_held(self) -> None:
        self.assertNotIn("capture_failed", hook.HELD_ON_HOST_STATES)
        self.assertNotIn("reserved", hook.HELD_ON_HOST_STATES)
        self.assertIn("stored", hook.HELD_ON_HOST_STATES)
        self.assertIn("explicit_recovery_required", hook.HELD_ON_HOST_STATES)

    def test_a_spool_failure_never_raises(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            gateway = self._fakeGateway(
                root, "import sys\nsys.stdin.read()\nsys.exit(1)\n"
            )

            class _Broken:
                def enqueue(self, turn):
                    raise RuntimeError("no key")

                def count(self):
                    return 0

            state, patches = self._patches(root, gateway, _Broken())
            with (
                patches[0],
                patches[1],
                patches[2],
                patches[3],
                patches[4],
                patches[5],
                patches[6],
            ):
                hook.deliverTurn(self._turn())
            records = self._lastRecords(state)
            self.assertEqual(records[-1]["status"], "spool_failed")
            self.assertEqual(records[-1]["error"], "RuntimeError")


if __name__ == "__main__":
    unittest.main()
