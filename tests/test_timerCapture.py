"""Tests for the timer-driven Claude Code capture (memoryOs/timerCapture.py).

Each record builder below copies the key layout of a real Claude Code 2.1.3xx
transcript record found on the Linux workstation. Every text, id, and path is
a labelled placeholder; no conversation content is in this file. The card,
SSN, and routing numbers are published test values, not real accounts.
"""

from __future__ import annotations

import contextlib
import fcntl
import io
import json
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from unittest import mock

from memoryOs.timerCapture import (
    PASTED_LABEL,
    PROGRAM_NOTE,
    SUMMARY_NOTE,
    CaptureConfig,
    DryRunSender,
    HindsightSender,
    SendError,
    extractTurn,
    hindsightRetainRequest,
    loadConfig,
    machineName,
    main,
    projectSlug,
    redactText,
    runCapture,
    startFromEnd,
    stripInjected,
)

_REPOSITORY = Path(__file__).resolve().parents[1]
_SESSION_A = "00000000-0000-4000-8000-00000000000a"
_SESSION_B = "00000000-0000-4000-8000-00000000000b"
_PLACEHOLDER_CWD = "/placeholder/home/placeholderProject"


def _base(
    recordType: str,
    index: int,
    *,
    sessionId: str = _SESSION_A,
    cwd: str = _PLACEHOLDER_CWD,
    sidechain: bool = False,
) -> dict[str, Any]:
    return {
        "parentUuid": None,
        "isSidechain": sidechain,
        "type": recordType,
        "uuid": f"{sessionId[:8]}-0000-4000-9000-{index:012d}",
        "timestamp": f"2026-01-01T00:{index // 60:02d}:{index % 60:02d}.000Z",
        "userType": "external",
        "entrypoint": "cli",
        "cwd": cwd,
        "sessionId": sessionId,
        "version": "2.1.325",
        "gitBranch": "HEAD",
    }


def _humanPrompt(index: int, text: str | None = None, **base: Any) -> dict[str, Any]:
    record = _base("user", index, **base)
    record.update(
        {
            "promptId": "[PLACEHOLDER PROMPT ID]",
            "message": {
                "role": "user",
                "content": text or f"[PLACEHOLDER USER PROMPT {index}]",
            },
            "permissionMode": "auto",
            "origin": {"kind": "human"},
            "promptSource": "typed",
            "turnOrigin": "human",
            "turnPosition": {"promptIndex": 1, "turnIndex": 1},
        }
    )
    return record


def _assistantBlock(index: int, block: dict[str, Any], **base: Any) -> dict[str, Any]:
    record = _base("assistant", index, **base)
    record.update(
        {
            "message": {
                "model": "placeholder-model",
                "id": "[PLACEHOLDER MESSAGE ID]",
                "type": "message",
                "role": "assistant",
                "content": [block],
                "stop_reason": "end_turn",
                "stop_sequence": None,
                "usage": {"input_tokens": 1, "output_tokens": 1},
            },
            "apiBlockIndex": 0,
            "requestId": "[PLACEHOLDER REQUEST ID]",
        }
    )
    return record


def _assistantText(index: int, text: str | None = None, **base: Any) -> dict[str, Any]:
    return _assistantBlock(
        index,
        {"type": "text", "text": text or f"[PLACEHOLDER ASSISTANT REPLY {index}]"},
        **base,
    )


def _assistantThinking(index: int) -> dict[str, Any]:
    return _assistantBlock(
        index,
        {
            "type": "thinking",
            "thinking": "[PLACEHOLDER THINKING]",
            "signature": "[PLACEHOLDER SIGNATURE]",
        },
    )


def _assistantToolUse(index: int) -> dict[str, Any]:
    return _assistantBlock(
        index,
        {
            "type": "tool_use",
            "id": "[PLACEHOLDER TOOL USE ID]",
            "name": "Bash",
            "input": {"command": "[PLACEHOLDER TOOL INPUT]"},
        },
    )


def _syntheticApiError(index: int) -> dict[str, Any]:
    record = _assistantText(index, "[PLACEHOLDER API ERROR TEXT]")
    record["message"]["model"] = "<synthetic>"
    record["isApiErrorMessage"] = True
    record["error"] = "[PLACEHOLDER ERROR KIND]"
    return record


def _toolResult(index: int) -> dict[str, Any]:
    record = _base("user", index)
    record.update(
        {
            "promptId": "[PLACEHOLDER PROMPT ID]",
            "message": {
                "role": "user",
                "content": [
                    {
                        "tool_use_id": "[PLACEHOLDER TOOL USE ID]",
                        "type": "tool_result",
                        "content": "[PLACEHOLDER TOOL RESULT]",
                        "is_error": False,
                    }
                ],
            },
            "toolUseResult": {"stdout": "[PLACEHOLDER TOOL RESULT]", "stderr": ""},
            "sourceToolAssistantUUID": "[PLACEHOLDER UUID]",
        }
    )
    return record


def _toolResultWithText(index: int) -> dict[str, Any]:
    record = _toolResult(index)
    record["message"]["content"].append(
        {"type": "text", "text": "[PLACEHOLDER TEXT BESIDE A TOOL RESULT]"}
    )
    return record


def _metaText(index: int) -> dict[str, Any]:
    record = _base("user", index)
    record.update(
        {
            "promptId": "[PLACEHOLDER PROMPT ID]",
            "message": {
                "role": "user",
                "content": [{"type": "text", "text": "[PLACEHOLDER SKILL TEXT]"}],
            },
            "isMeta": True,
            "turnCompanion": True,
            "sourceToolUseID": "[PLACEHOLDER TOOL USE ID]",
        }
    )
    return record


def _userString(index: int, content: str, **extra: Any) -> dict[str, Any]:
    record = _base("user", index)
    record["promptId"] = "[PLACEHOLDER PROMPT ID]"
    record["message"] = {"role": "user", "content": content}
    record.update(extra)
    return record


def _metaReminder(index: int) -> dict[str, Any]:
    return _userString(
        index,
        "<system-reminder>\n[PLACEHOLDER SYSTEM REMINDER]\n</system-reminder>",
        isMeta=True,
        turnCompanion=True,
    )


_TASK_NOTIFICATION = (
    "<task-notification>\n<task-id>[PLACEHOLDER TASK ID]</task-id>\n"
    "<tool-use-id>[PLACEHOLDER TOOL USE ID]</tool-use-id>\n"
    "<output-file>[PLACEHOLDER OUTPUT FILE]</output-file>\n"
    "<status>completed</status>\n"
    "<summary>[PLACEHOLDER TASK SUMMARY]</summary>\n</task-notification>"
)
_AGENT_MESSAGE = (
    '<agent-message from="[PLACEHOLDER AGENT ID]">'
    "[PLACEHOLDER AGENT MESSAGE]</agent-message>"
)


def _taskNotification(index: int) -> dict[str, Any]:
    return _userString(
        index,
        _TASK_NOTIFICATION,
        origin={
            "kind": "task-notification",
            "producer": "session-task",
            "runId": "[PLACEHOLDER RUN ID]",
        },
        promptSource="system",
        turnOrigin="task_notification",
    )


def _peerMessage(index: int) -> dict[str, Any]:
    return _userString(
        index,
        f"[PLACEHOLDER PEER PREFACE]{_AGENT_MESSAGE}[PLACEHOLDER PEER SUFFIX]",
        isMeta=True,
        origin={
            "kind": "peer",
            "from": "[PLACEHOLDER AGENT ID]",
            "senderTaskId": "[PLACEHOLDER AGENT ID]",
            "name": "general-purpose",
            "body": "[PLACEHOLDER AGENT MESSAGE]",
            "handback": True,
            "handbackReportText": "[PLACEHOLDER AGENT MESSAGE]",
        },
        promptSource="system",
        turnOrigin="peer",
    )


def _slashCommand(index: int, args: str = "") -> dict[str, Any]:
    return _userString(
        index,
        "<command-name>/placeholderCommand</command-name>\n            "
        "<command-message>placeholderCommand</command-message>\n            "
        f"<command-args>{args}</command-args>",
    )


def _localCommandStdout(index: int) -> dict[str, Any]:
    return _userString(
        index,
        "<local-command-stdout>[PLACEHOLDER LOCAL COMMAND OUTPUT]"
        "</local-command-stdout>",
    )


def _localCommandCaveat(index: int) -> dict[str, Any]:
    return _userString(
        index,
        "<local-command-caveat>[PLACEHOLDER CAVEAT]</local-command-caveat>",
        isMeta=True,
    )


def _interrupt(index: int) -> dict[str, Any]:
    record = _base("user", index)
    record["message"] = {
        "role": "user",
        "content": [{"type": "text", "text": "[Request interrupted by user]"}],
    }
    record["interruptedMessageId"] = "[PLACEHOLDER MESSAGE ID]"
    return record


def _queued(index: int, prompt: str, origin: dict[str, Any], **extra: Any) -> dict:
    record = _base("attachment", index)
    record["attachment"] = {
        "type": "queued_command",
        "prompt": prompt,
        "source_uuid": "[PLACEHOLDER UUID]",
        "delivery_id": "[PLACEHOLDER UUID]",
        "commandMode": "prompt",
        "origin": origin,
        "timestamp": record["timestamp"],
        **extra,
    }
    record["rendered"] = [
        {"content": "<system-reminder>[PLACEHOLDER RENDERED]</system-reminder>"}
    ]
    record["renderedRole"] = "system"
    return record


def _queuedHuman(index: int) -> dict[str, Any]:
    return _queued(
        index,
        f"[PLACEHOLDER QUEUED USER PROMPT {index}]",
        {"kind": "human"},
        humanTurn=True,
    )


def _hookAttachment(index: int) -> dict[str, Any]:
    record = _base("attachment", index)
    record["attachment"] = {
        "type": "hook_success",
        "hookName": "SessionStart:startup",
        "hookEvent": "SessionStart",
        "content": "",
        "stdout": "[PLACEHOLDER HOOK OUTPUT]",
        "stderr": "",
        "exitCode": 0,
        "command": "[PLACEHOLDER HOOK COMMAND]",
    }
    return record


def _systemRecord(index: int) -> dict[str, Any]:
    record = _base("system", index)
    record.update(
        {
            "subtype": "local_command",
            "level": "info",
            "content": "[PLACEHOLDER SYSTEM CONTENT]",
            "isMeta": False,
        }
    )
    return record


def _apiRequestBlob() -> dict[str, Any]:
    return {
        "type": "api-request-blob",
        "hash": "[PLACEHOLDER HASH]",
        "sessionId": _SESSION_A,
        "message": {
            "role": "user",
            "content": [{"type": "text", "text": "[PLACEHOLDER API REQUEST BLOB]"}],
        },
    }


def _queueOperation() -> dict[str, Any]:
    return {
        "type": "queue-operation",
        "operation": "enqueue",
        "timestamp": "2026-01-01T00:00:00.000Z",
        "sessionId": _SESSION_A,
        "content": "[PLACEHOLDER QUEUED TEXT]",
    }


def _line(record: dict[str, Any]) -> bytes:
    return json.dumps(record, separators=(",", ":")).encode("utf-8") + b"\n"


def _write(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"".join(_line(record) for record in records))


def _append(path: Path, records: list[dict[str, Any]]) -> None:
    with path.open("ab") as handle:
        for record in records:
            handle.write(_line(record))


class _RecordingSender:
    """Keeps every payload it is given; fails on request."""

    def __init__(self) -> None:
        self.payloads: list[dict[str, Any]] = []
        self.failSessionIds: set[str] = set()
        self.failFromCall: int | None = None
        self.calls = 0
        self.attemptedDocumentIds: list[str] = []

    def send(self, payload: dict[str, Any]) -> None:
        self.calls += 1
        self.attemptedDocumentIds.append(payload["documentId"])
        if payload["sessionId"] in self.failSessionIds:
            raise SendError("placeholder failure")
        if self.failFromCall is not None and self.calls >= self.failFromCall:
            raise SendError("placeholder failure")
        self.payloads.append(payload)

    def texts(self) -> list[str]:
        return [turn["text"] for payload in self.payloads for turn in payload["turns"]]


class _Workspace:
    """Temporary projects root, state directory, and home for one test."""

    def __init__(self, testCase: unittest.TestCase) -> None:
        directory = tempfile.TemporaryDirectory()
        testCase.addCleanup(directory.cleanup)
        self.root = Path(directory.name).resolve()
        self.home = self.root / "home"
        self.projects = self.home / ".claude" / "projects"
        self.state = self.root / "state"
        self.home.mkdir()
        self.sender = _RecordingSender()

    def config(self, **overrides: Any) -> CaptureConfig:
        values: dict[str, Any] = {
            "projectsRoot": self.projects,
            "stateDirectory": self.state,
            "outboxDirectory": self.state / "outbox",
        }
        values.update(overrides)
        return CaptureConfig(**values)

    def sessionFile(self, sessionId: str = _SESSION_A) -> Path:
        return self.projects / "-placeholder-home" / f"{sessionId}.jsonl"

    def run(self, **overrides: Any) -> dict[str, Any]:
        arguments: dict[str, Any] = {
            "sender": self.sender,
            "hostname": "placeholderHost",
            "home": self.home,
        }
        config = overrides.pop("config", None) or self.config()
        arguments.update(overrides)
        return runCapture(config, **arguments)

    def cursor(self, path: Path) -> dict[str, Any] | None:
        statePath = self.state / "cursors-dryRun.json"
        if not statePath.exists():
            return None
        return json.loads(statePath.read_text())["files"].get(str(path))


class ExtractionTests(unittest.TestCase):
    def test_forwarded_peer_banner_drops_the_program_footer(self):
        text = ("Another Claude session sent a message:\n"
                "<teammate-message from='peer'>[PEER]</teammate-message>\nThis came from another Claude session")
        self.assertIsNone(extractTurn(_userString(1, text)))

    def test_standalone_teammate_block_is_dropped(self):
        self.assertIsNone(extractTurn(_userString(1, "<teammate-message id='x'>[PEER]</teammate-message>")))

    def test_human_origin_does_not_make_a_cross_session_message_typed(self):
        self.assertIsNone(extractTurn(_humanPrompt(1, "<cross-session-message>[PEER]</cross-session-message>")))

    def test_typed_words_surrounding_a_peer_block_stay(self):
        self.assertEqual(extractTurn(_humanPrompt(1, "Before<cross-session-message>[PEER]</cross-session-message> after")),
                         ("user", "Before after"))

    def test_typing_the_wrapper_name_keeps_the_sentence(self):
        text = "Explain the words teammate-message and cross-session-message."
        self.assertEqual(extractTurn(_humanPrompt(1, text)), ("user", text))

    def test_recorded_row_without_the_banner_is_dropped(self):
        self.assertIsNone(extractTurn(_userString(1, "[RECORDED DELIVERY]", rowSource="recorded")))

    def test_recorded_row_that_the_client_marks_as_typed_is_kept(self):
        typed = _humanPrompt(1, "[TYPED]") | {"rowSource": "recorded"}
        self.assertEqual(extractTurn(typed), ("user", "[TYPED]"))
        peer = _humanPrompt(2, "<teammate-message>[PEER]</teammate-message>") | {"rowSource": "recorded"}
        self.assertIsNone(extractTurn(peer))

    def test_unknown_turn_origin_is_counted_and_has_an_unverified_author(self):
        workspace = _Workspace(self)
        _write(workspace.sessionFile(), [
            _userString(1, "[PROMPT]", turnOrigin="newSource"),
            _humanPrompt(2, "[TYPED]") | {"turnOrigin": "newSource"}])
        self.assertEqual(workspace.run()["unknownTurnOrigins"], {"newSource": 1})
        prompt, typed = workspace.sender.payloads[0]["turns"]
        self.assertEqual(prompt["role"], "headlessPrompt")
        self.assertIn("the user may have written it", prompt["text"])
        self.assertEqual(typed["role"], "user")

    def test_typed_prompt_and_assistant_reply_are_kept(self) -> None:
        self.assertEqual(
            extractTurn(_humanPrompt(1)), ("user", "[PLACEHOLDER USER PROMPT 1]")
        )
        self.assertEqual(
            extractTurn(_assistantText(2)),
            ("assistant", "[PLACEHOLDER ASSISTANT REPLY 2]"),
        )

    def test_queued_human_prompt_is_kept(self) -> None:
        self.assertEqual(
            extractTurn(_queuedHuman(3)),
            ("user", "[PLACEHOLDER QUEUED USER PROMPT 3]"),
        )

    def test_tool_calls_tool_results_and_thinking_are_dropped(self) -> None:
        for record in (_assistantToolUse(1), _assistantThinking(2), _toolResult(3)):
            self.assertIsNone(extractTurn(record))

    def test_injected_records_are_dropped(self) -> None:
        injected = {
            "system reminder": _metaReminder(1),
            "task notification": _taskNotification(2),
            "peer message": _peerMessage(3),
            "local command output": _localCommandStdout(4),
            "local command caveat": _localCommandCaveat(5),
            "bare slash command": _slashCommand(6),
            "interrupt marker": _interrupt(7),
            "synthetic api error": _syntheticApiError(8),
            "hook output": _hookAttachment(9),
            "system record": _systemRecord(10),
            "api request blob": _apiRequestBlob(),
            "queue operation": _queueOperation(),
            "queued task notification": _queued(
                11, _TASK_NOTIFICATION, {"kind": "task-notification"}
            ),
            "queued peer message": _queued(
                12, _AGENT_MESSAGE, {"kind": "peer"}, isMeta=True
            ),
        }
        for label, record in injected.items():
            with self.subTest(label):
                self.assertIsNone(extractTurn(record))

    def test_program_and_human_submissions_in_one_transcript(self) -> None:
        workspace = _Workspace(self)
        prompt = "[PLACEHOLDER PROMPT]"
        brief = "dgm\n\nYou were started by another agent through teamup.\n" + prompt
        records = [
            _userString(1, brief, entrypoint="sdk-cli"),
            _humanPrompt(2, prompt) | {"entrypoint": "sdk-cli", "promptSource": "sdk"},
            _userString(3, prompt, entrypoint="sdk-ts"),
            _userString(4, prompt, entrypoint="claude-desktop", turnOrigin="host_synthetic"),
            _userString(5, prompt, entrypoint="claude-desktop", turnOrigin="sdk"),
            _userString(6, prompt, entrypoint="claude-desktop", promptSource="sdk"),
        ]
        _write(workspace.sessionFile(), records)
        workspace.run()
        turns = workspace.sender.payloads[0]["turns"]
        self.assertEqual([t["role"] for t in turns], [
            "agentBrief", "user", "headlessPrompt", "headlessPrompt", "headlessPrompt", "user"])
        self.assertEqual(turns[0]["text"], PROGRAM_NOTE +
                         "\n> dgm\n\n> You were started by another agent through teamup.\n> " + prompt)
        self.assertEqual(turns[1]["text"], prompt)

    def test_compaction_note_is_redacted_private_and_written_once(self) -> None:
        workspace = _Workspace(self)
        record = _userString(1, "SSN 123-45-6789", isCompactSummary=True, isMeta=True)
        record["timestamp"] = "2026-01-01T23:01:02-07:00"
        _write(workspace.sessionFile(), [record])
        directory = workspace.root / "notes"
        config = workspace.config(handoffNotesDir=directory)
        result = workspace.run(config=config)
        self.assertEqual(result["handoffNoteFailures"], 0)
        turn = workspace.sender.payloads[0]["turns"][0]
        self.assertEqual(turn["role"], "agentSummary")
        self.assertTrue(turn["text"].startswith(SUMMARY_NOTE))
        path = directory / "2026-01-02" / f"{_SESSION_A}-060102.md"
        self.assertEqual(path.read_text(), turn["text"] + "\n")
        self.assertNotIn("123-45-6789", path.read_text())
        self.assertEqual(path.stat().st_mode & 0o777, 0o600)
        inode = path.stat().st_ino
        self.assertEqual(workspace.run(config=config)["turnsSent"], 0)
        # A second sender has an independent cursor and sees the same summary.
        self.assertEqual(workspace.run(config=workspace.config(
            sender="hindsight", handoffNotesDir=directory))["handoffNoteFailures"], 0)
        self.assertEqual(path.stat().st_ino, inode)

    def test_handoff_note_failure_allows_capture(self) -> None:
        workspace = _Workspace(self)
        _write(workspace.sessionFile(), [_userString(1, "[SUMMARY]", isCompactSummary=True)])
        result = workspace.run(config=workspace.config(handoffNotesDir=workspace.sessionFile()))
        self.assertEqual((result["handoffNoteFailures"], result["failures"], result["turnsSent"]),
                         (1, 0, 1))

    def test_sidechain_records_are_dropped(self) -> None:
        self.assertIsNone(extractTurn(_humanPrompt(1, sidechain=True)))
        self.assertIsNone(extractTurn(_assistantText(2, sidechain=True)))

    def test_each_mark_of_an_injected_record_is_enough_to_drop_it(self) -> None:
        peerWithoutMeta = _peerMessage(1)
        del peerWithoutMeta["isMeta"]
        marked = {
            "origin peer on a user record": peerWithoutMeta,
            "origin peer on a queued prompt": _queued(
                2, "[PLACEHOLDER PEER TEXT]", {"kind": "peer"}
            ),
            "isMeta on a user record": _metaText(3),
            "isMeta on a queued prompt": _queued(
                4, "[PLACEHOLDER META TEXT]", {"kind": "human"}, isMeta=True
            ),
            "tool result beside a text block": _toolResultWithText(5),
            "api error flag": _assistantText(6) | {"isApiErrorMessage": True},
        }
        for label, record in marked.items():
            with self.subTest(label):
                self.assertIsNone(extractTurn(record))

    def test_wrappers_are_stripped_from_a_typed_prompt(self) -> None:
        text = (
            "[PLACEHOLDER USER PROMPT 1]\n"
            "<system-reminder>\n[PLACEHOLDER SYSTEM REMINDER]\n</system-reminder>\n"
            f"{_TASK_NOTIFICATION}\n{_AGENT_MESSAGE}\n"
            "<local-command-stdout>[PLACEHOLDER LOCAL COMMAND OUTPUT]"
            "</local-command-stdout>\n"
            "<user-prompt-submit-hook>[PLACEHOLDER HOOK OUTPUT]"
            "</user-prompt-submit-hook>\n"
            "[PLACEHOLDER USER PROMPT 1 TAIL]"
        )
        self.assertEqual(
            extractTurn(_humanPrompt(1, text)),
            ("user", "[PLACEHOLDER USER PROMPT 1]\n\n[PLACEHOLDER USER PROMPT 1 TAIL]"),
        )

    def test_record_without_origin_keeps_only_text_outside_wrappers(self) -> None:
        older = _userString(
            1,
            "<system-reminder>[PLACEHOLDER SYSTEM REMINDER]</system-reminder>"
            "[PLACEHOLDER USER PROMPT 1]",
        )
        self.assertEqual(extractTurn(older), ("user", "[PLACEHOLDER USER PROMPT 1]"))

    def test_turn_that_is_entirely_injected_is_dropped(self) -> None:
        entirelyInjected = _userString(
            1,
            "<system-reminder>[PLACEHOLDER SYSTEM REMINDER]</system-reminder>\n"
            + _TASK_NOTIFICATION,
        )
        self.assertIsNone(extractTurn(entirelyInjected))

    def test_tag_name_without_a_closed_block_is_kept(self) -> None:
        mention = "[PLACEHOLDER USER PROMPT 1] <system-reminder> [PLACEHOLDER TAIL]"
        self.assertEqual(stripInjected(mention), mention)

    def test_reminder_closed_by_a_tag_with_an_id_is_stripped(self) -> None:
        # Claude Code 2.1.325 also opens a reminder with <system-reminder id="...">
        # and closes it with </system-reminder id="...">.
        reminder = (
            '<system-reminder id="0123456789abcdef">[PLACEHOLDER SYSTEM REMINDER]'
            '</system-reminder id="0123456789abcdef">'
        )
        self.assertEqual(
            extractTurn(_userString(1, reminder + "[PLACEHOLDER USER PROMPT 1]")),
            ("user", "[PLACEHOLDER USER PROMPT 1]"),
        )
        self.assertIsNone(extractTurn(_userString(2, reminder)))

    def test_slash_command_arguments_are_kept(self) -> None:
        self.assertEqual(
            extractTurn(_slashCommand(1, "[PLACEHOLDER COMMAND ARGS 1]")),
            ("user", "/placeholderCommand [PLACEHOLDER COMMAND ARGS 1]"),
        )

    def test_typed_prompt_that_quotes_a_command_wrapper_is_a_prompt(self) -> None:
        quoted = (
            "[PLACEHOLDER USER PROMPT 1] "
            "<command-name>/placeholderCommand</command-name> [PLACEHOLDER TAIL]"
        )
        self.assertEqual(
            extractTurn(_humanPrompt(1, quoted)),
            ("user", "[PLACEHOLDER USER PROMPT 1]  [PLACEHOLDER TAIL]"),
        )

    def test_text_blocks_are_joined_and_other_blocks_ignored(self) -> None:
        record = _humanPrompt(1)
        record["message"]["content"] = [
            {"type": "text", "text": "[PLACEHOLDER USER PROMPT 1]"},
            {"type": "image", "source": {"type": "base64", "data": "[PLACEHOLDER]"}},
            {"type": "text", "text": "[PLACEHOLDER USER PROMPT 1 PART 2]"},
        ]
        self.assertEqual(
            extractTurn(record),
            ("user", "[PLACEHOLDER USER PROMPT 1]\n[PLACEHOLDER USER PROMPT 1 PART 2]"),
        )

    def test_pasted_text_becomes_a_labelled_quote_after_the_typed_words(self) -> None:
        # Claude Code 2.1.325 puts pasted text between <pasted_content id="...">
        # and </pasted_content id="...">, after the typed words and a blank line.
        prompt = (
            "[PLACEHOLDER TYPED LEAD-IN]: \n\n"
            '<pasted_content id="0a1b">\n'
            "[PLACEHOLDER PASTED LINE 1]\n"
            "\n"
            "- [PLACEHOLDER PASTED LINE 3]\n"
            '</pasted_content id="0a1b">\n'
        )
        expected = (
            "[PLACEHOLDER TYPED LEAD-IN]: \n\n"
            f"{PASTED_LABEL}\n"
            "> [PLACEHOLDER PASTED LINE 1]\n"
            "\n"
            "> - [PLACEHOLDER PASTED LINE 3]"
        )
        self.assertEqual(extractTurn(_humanPrompt(1, prompt)), ("user", expected))
        queued = _queued(2, prompt.rstrip("\n"), {"kind": "human"}, humanTurn=True)
        self.assertEqual(extractTurn(queued), ("user", expected))

    def test_typed_words_stay_outside_the_quote_of_a_paste_inside_a_line(self) -> None:
        prompt = (
            '[PLACEHOLDER TYPED A] <pasted_content id="0a1b">[PLACEHOLDER PASTE A]'
            '</pasted_content id="0a1b"> [PLACEHOLDER TYPED B]\n'
            '<pasted_content id="0a1b">\n[PLACEHOLDER PASTE B]\n'
            '</pasted_content id="0a1b">'
        )
        expected = (
            "[PLACEHOLDER TYPED A] \n"
            f"{PASTED_LABEL}\n"
            "> [PLACEHOLDER PASTE A]\n"
            " [PLACEHOLDER TYPED B]\n"
            f"{PASTED_LABEL}\n"
            "> [PLACEHOLDER PASTE B]"
        )
        self.assertEqual(extractTurn(_humanPrompt(1, prompt)), ("user", expected))

    def test_pasted_tag_without_its_closing_tag_is_kept_as_typed(self) -> None:
        for prompt in (
            '[PLACEHOLDER USER PROMPT 1] <pasted_content id="0a1b"> [PLACEHOLDER TAIL]',
            '<pasted_content id="0a1b">[PLACEHOLDER]</pasted_content id="ffff">',
        ):
            with self.subTest(prompt):
                self.assertEqual(extractTurn(_humanPrompt(1, prompt)), ("user", prompt))

    def test_assistant_text_with_the_pasted_tags_is_not_changed(self) -> None:
        reply = '<pasted_content id="0a1b">[PLACEHOLDER]</pasted_content id="0a1b">'
        self.assertEqual(extractTurn(_assistantText(1, reply)), ("assistant", reply))


class RedactionTests(unittest.TestCase):
    def test_luhn_valid_card_numbers_are_replaced(self) -> None:
        for card in (
            "4111111111111111",
            "4111 1111 1111 1111",
            "4242-4242-4242-4242",
            "3782 822463 10005",
        ):
            with self.subTest(card):
                text, counts = redactText(f"[PLACEHOLDER BEFORE] {card} [AFTER]")
                self.assertEqual(text, "[PLACEHOLDER BEFORE] [REDACTED:card] [AFTER]")
                self.assertEqual(counts, {"card": 1})

    def test_luhn_negative_number_is_not_redacted(self) -> None:
        for notCard in ("4111111111111112", "4111 1111 1111 1112"):
            with self.subTest(notCard):
                source = f"[PLACEHOLDER BEFORE] {notCard} [AFTER]"
                self.assertEqual(redactText(source), (source, {}))

    def test_digits_inside_a_longer_token_are_not_a_card(self) -> None:
        source = "[PLACEHOLDER] id-4111111111111111-x 41111111111111110000000"
        self.assertEqual(redactText(source), (source, {}))

    def test_social_security_numbers_are_replaced(self) -> None:
        text, counts = redactText("[PLACEHOLDER] 123-45-6789 and SSN: 123456789")
        self.assertEqual(text, "[PLACEHOLDER] [REDACTED:ssn] and SSN: [REDACTED:ssn]")
        self.assertEqual(counts, {"ssn": 2})

    def test_never_issued_ssn_ranges_are_not_redacted(self) -> None:
        source = "[PLACEHOLDER] 000-45-6789 666-45-6789 900-45-6789 123-00-6789"
        self.assertEqual(redactText(source), (source, {}))

    def test_routing_number_with_valid_checksum_is_replaced(self) -> None:
        text, counts = redactText("[PLACEHOLDER] routing 021000021 [AFTER]")
        self.assertEqual(text, "[PLACEHOLDER] routing [REDACTED:routing] [AFTER]")
        self.assertEqual(counts, {"routing": 1})

    def test_nine_digits_with_bad_routing_checksum_are_not_redacted(self) -> None:
        source = "[PLACEHOLDER] 021000022 and 123456789"
        self.assertEqual(redactText(source), (source, {}))

    def test_labelled_bank_account_number_is_replaced(self) -> None:
        for label in ("account number: ", "Acct # ", "account no. ", "account "):
            with self.subTest(label):
                text, counts = redactText(f"[PLACEHOLDER] {label}000123456789")
                self.assertEqual(text, f"[PLACEHOLDER] {label}[REDACTED:account]")
                self.assertEqual(counts, {"account": 1})

    def test_unlabelled_digits_are_not_an_account_number(self) -> None:
        source = "[PLACEHOLDER] 000123456788 rows, account for 12 items"
        self.assertEqual(redactText(source), (source, {}))

    def test_known_token_format_uses_the_content_filter_placeholder(self) -> None:
        token = "ghp_" + "0123456789abcdefghijklmnopqrstuvwxyz"
        text, counts = redactText(f"[PLACEHOLDER] {token} [AFTER]")
        self.assertEqual(text, "[PLACEHOLDER] [REDACTED:GITHUB_TOKEN] [AFTER]")
        self.assertEqual(counts, {"github_token": 1})

    def test_message_with_a_private_key_becomes_one_typed_marker(self) -> None:
        privateKey = "-----BEGIN PRIVATE KEY-----\n[PLACEHOLDER KEY BODY]"
        self.assertEqual(
            redactText(f"[PLACEHOLDER LINE 1]\n{privateKey}\n[PLACEHOLDER LINE 4]"),
            ("[REDACTED:private_key]", {"private_key": 1}),
        )

    def test_line_the_filter_refuses_is_replaced_and_other_lines_stay(self) -> None:
        token = "ghp_" + "0123456789abcdefghijklmnopqrstuvwxyz"
        text, counts = redactText(
            "[PLACEHOLDER LINE 1]\n"
            "password: placeholderValue\n"
            f"[PLACEHOLDER LINE 3] {token}\n"
            "Cookie: placeholderName=placeholderValue\n"
            "[PLACEHOLDER LINE 5] 4111 1111 1111 1111"
        )
        self.assertEqual(
            text,
            "[PLACEHOLDER LINE 1]\n"
            "[REDACTED:explicit_credential]\n"
            "[PLACEHOLDER LINE 3] [REDACTED:GITHUB_TOKEN]\n"
            "[REDACTED:cookie]\n"
            "[PLACEHOLDER LINE 5] [REDACTED:card]",
        )
        self.assertEqual(
            counts,
            {"explicit_credential": 1, "github_token": 1, "cookie": 1, "card": 1},
        )

    def test_message_above_the_filter_size_limit_becomes_a_marker(self) -> None:
        self.assertEqual(
            redactText("[PLACEHOLDER] " * 12_000),
            ("[REDACTED:input_too_large]", {"input_too_large": 1}),
        )

    def test_several_rules_apply_to_one_message(self) -> None:
        text, counts = redactText(
            "[PLACEHOLDER] 4111111111111111, 123-45-6789, acct 000123456789"
        )
        self.assertEqual(
            text,
            "[PLACEHOLDER] [REDACTED:card], [REDACTED:ssn], acct [REDACTED:account]",
        )
        self.assertEqual(counts, {"card": 1, "ssn": 1, "account": 1})

    def test_card_number_in_unicode_digits_is_replaced(self) -> None:
        for digits in ("０１２３４５６７８９", "٠١٢٣٤٥٦٧٨٩"):
            card = "4111111111111111".translate(str.maketrans("0123456789", digits))
            with self.subTest(card):
                text, counts = redactText(f"[PLACEHOLDER BEFORE] {card} [AFTER]")
                self.assertEqual(text, "[PLACEHOLDER BEFORE] [REDACTED:card] [AFTER]")
                self.assertEqual(counts, {"card": 1})

    def test_other_rules_replace_numbers_in_unicode_digits(self) -> None:
        fullwidth = str.maketrans("0123456789", "０１２３４５６７８９")
        for kind, number in (
            ("ssn", "123-45-6789"),
            ("routing", "021000021"),
            ("account", "000123456789"),
        ):
            with self.subTest(kind):
                label = "account" if kind == "account" else "[PLACEHOLDER]"
                text, counts = redactText(f"{label} {number.translate(fullwidth)}")
                self.assertEqual(text, f"{label} [REDACTED:{kind}]")
                self.assertEqual(counts, {kind: 1})

    def test_card_number_split_by_a_line_break_or_tab_is_replaced(self) -> None:
        for separator in ("\n", "\t", "\u00a0"):
            card = separator.join(("4111", "1111", "1111", "1111"))
            with self.subTest(repr(separator)):
                text, counts = redactText(f"[PLACEHOLDER BEFORE] {card} [AFTER]")
                self.assertEqual(text, "[PLACEHOLDER BEFORE] [REDACTED:card] [AFTER]")
                self.assertEqual(counts, {"card": 1})

    def test_labelled_ssn_written_in_groups_is_replaced(self) -> None:
        text, counts = redactText("[PLACEHOLDER] SSN 123 45 6789 [AFTER]")
        self.assertEqual(text, "[PLACEHOLDER] SSN [REDACTED:ssn] [AFTER]")
        self.assertEqual(counts, {"ssn": 1})

    def test_value_on_the_line_after_a_refused_name_is_replaced(self) -> None:
        for name, kind in (
            ("Authorization:", "explicit_credential"),
            ('"Cookie":', "cookie"),
        ):
            with self.subTest(name):
                text, counts = redactText(
                    "[PLACEHOLDER LINE 1]\n"
                    f"{name}\n"
                    "\n"
                    "  [PLACEHOLDER SECRET VALUE]\n"
                    "[PLACEHOLDER LINE 5]"
                )
                self.assertEqual(
                    text,
                    "[PLACEHOLDER LINE 1]\n"
                    f"[REDACTED:{kind}]\n"
                    "\n"
                    f"[REDACTED:{kind}]\n"
                    "[PLACEHOLDER LINE 5]",
                )
                self.assertEqual(counts, {kind: 1})

    def test_pasted_lines_are_redacted_as_typed_lines_are(self) -> None:
        prompt = (
            "[PLACEHOLDER TYPED LEAD-IN]\n\n"
            '<pasted_content id="0a1b">\n'
            "[PLACEHOLDER PASTED LINE] 4111 1111 1111 1111\n"
            "Authorization:\n"
            "\n"
            "  [PLACEHOLDER SECRET VALUE]\n"
            "[PLACEHOLDER PASTED TAIL]\n"
            '</pasted_content id="0a1b">'
        )
        extracted = extractTurn(_humanPrompt(1, prompt))
        assert extracted is not None
        text, counts = redactText(extracted[1])
        self.assertEqual(
            text,
            "[PLACEHOLDER TYPED LEAD-IN]\n\n"
            f"{PASTED_LABEL}\n"
            "> [PLACEHOLDER PASTED LINE] [REDACTED:card]\n"
            "[REDACTED:explicit_credential]\n"
            "\n"
            "[REDACTED:explicit_credential]\n"
            "> [PLACEHOLDER PASTED TAIL]",
        )
        self.assertEqual(counts, {"card": 1, "explicit_credential": 1})

    def test_the_label_of_pasted_text_is_not_redacted(self) -> None:
        self.assertEqual(redactText(PASTED_LABEL), (PASTED_LABEL, {}))


class ProjectSlugTests(unittest.TestCase):
    def setUp(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.home = Path(directory.name).resolve() / "home"
        self.home.mkdir()

    def test_home_directory_is_global(self) -> None:
        self.assertEqual(projectSlug(str(self.home), self.home), "global")

    def test_directory_inside_a_repository_uses_the_repository_root_name(self) -> None:
        nested = self.home / "placeholderRepo" / "src" / "deep"
        nested.mkdir(parents=True)
        (self.home / "placeholderRepo" / ".git").mkdir()
        self.assertEqual(projectSlug(str(nested), self.home), "placeholderRepo")

    def test_directory_outside_a_repository_uses_the_folder_name(self) -> None:
        folder = self.home / "notes" / "placeholderFolder"
        folder.mkdir(parents=True)
        self.assertEqual(projectSlug(str(folder), self.home), "placeholderFolder")

    def test_linked_worktree_uses_the_main_repository_name(self) -> None:
        main = self.home / "placeholderRepo"
        worktree = main / ".claude" / "worktrees" / "placeholderWorktree"
        worktree.mkdir(parents=True)
        (main / ".git" / "worktrees" / "placeholderWorktree").mkdir(parents=True)
        (worktree / ".git").write_text(
            f"gitdir: {main}/.git/worktrees/placeholderWorktree\n"
        )
        self.assertEqual(projectSlug(str(worktree), self.home), "placeholderRepo")

    def test_home_that_is_a_repository_does_not_name_its_subfolders(self) -> None:
        (self.home / ".git").mkdir()
        folder = self.home / "placeholderFolder"
        folder.mkdir()
        self.assertEqual(projectSlug(str(folder), self.home), "placeholderFolder")
        self.assertEqual(projectSlug(str(self.home), self.home), "global")

    def test_missing_directory_uses_the_folder_name(self) -> None:
        self.assertEqual(
            projectSlug("/placeholder/missing/placeholder folder", self.home),
            "placeholder-folder",
        )


class RunTests(unittest.TestCase):
    def test_backward_reply_time_starts_a_batch_and_keeps_the_original_file_order(self):
        workspace = _Workspace(self)
        records = [_humanPrompt(4), _userString(1, "[SUMMARY]", isCompactSummary=True),
                   _assistantText(2), _humanPrompt(5)]
        _write(workspace.sessionFile(), records)
        self.assertEqual(workspace.run()["turnsSent"], 4)
        self.assertEqual([[t["timestamp"] for t in p["turns"]] for p in workspace.sender.payloads],
                         [[r["timestamp"] for r in records[:2]], [r["timestamp"] for r in records[2:]]])
        self.assertEqual(workspace.run()["turnsSent"], 0)

    def setUp(self) -> None:
        self.workspace = _Workspace(self)

    def _runLogging(self, level: str, **overrides: Any) -> dict[str, Any]:
        """Run once; require a log line at ``level`` that holds no content."""
        with self.assertLogs("memoryOs.timerCapture", level=level) as logs:
            summary = self.workspace.run(**overrides)
        self.assertNotIn("PLACEHOLDER", "\n".join(logs.output))
        return summary

    def test_first_run_sends_one_payload_for_the_session(self) -> None:
        workspace = self.workspace
        path = workspace.sessionFile()
        cwd = str(workspace.home)
        _write(
            path,
            [
                _hookAttachment(1),
                _humanPrompt(2, cwd=cwd),
                _assistantThinking(3),
                _assistantToolUse(4),
                _toolResult(5),
                _assistantText(6, cwd=cwd),
                _systemRecord(7),
            ],
        )

        summary = workspace.run()

        self.assertEqual(
            workspace.sender.payloads,
            [
                {
                    "sessionId": _SESSION_A,
                    "documentId": f"{_SESSION_A}:{_humanPrompt(2)['uuid']}",
                    "tags": [
                        "client:claude-code",
                        "machine:placeholderHost",
                        "project:global",
                        f"session:{_SESSION_A}",
                    ],
                    "turns": [
                        {
                            "role": "user",
                            "timestamp": "2026-01-01T00:00:02.000Z",
                            "text": "[PLACEHOLDER USER PROMPT 2]",
                        },
                        {
                            "role": "assistant",
                            "timestamp": "2026-01-01T00:00:06.000Z",
                            "text": "[PLACEHOLDER ASSISTANT REPLY 6]",
                        },
                    ],
                }
            ],
        )
        self.assertEqual(summary["filesScanned"], 1)
        self.assertEqual(summary["turnsSent"], 2)
        self.assertEqual(summary["turnsRedacted"], 0)
        self.assertEqual(summary["failures"], 0)
        self.assertEqual(
            summary["charactersSent"],
            len("[PLACEHOLDER USER PROMPT 2]") + len("[PLACEHOLDER ASSISTANT REPLY 6]"),
        )
        self.assertEqual(workspace.cursor(path)["offset"], path.stat().st_size)

    def test_project_tag_follows_the_working_directory_of_most_turns(self) -> None:
        workspace = self.workspace
        repository = workspace.home / "placeholderRepo"
        (repository / ".git").mkdir(parents=True)
        (repository / "src").mkdir()
        _write(
            workspace.sessionFile(),
            [
                _humanPrompt(1, cwd=str(workspace.home)),
                _assistantText(2, cwd=str(repository / "src")),
                _humanPrompt(3, cwd=str(repository)),
            ],
        )

        workspace.run()

        self.assertEqual(
            workspace.sender.payloads[0]["tags"],
            [
                "client:claude-code",
                "machine:placeholderHost",
                "project:placeholderRepo",
                f"session:{_SESSION_A}",
            ],
        )

    def test_second_run_reads_only_lines_added_since_the_first(self) -> None:
        workspace = self.workspace
        path = workspace.sessionFile()
        first = _humanPrompt(1)
        _write(path, [first, _assistantText(2)])
        workspace.run()
        self.assertEqual(len(workspace.sender.texts()), 2)

        # Swap the first line for a different prompt of the same byte length.
        # A run that started again from byte 0 would send it as a new turn.
        replacement = _humanPrompt(1, "[PLACEHOLDER USER PROMPT 7]")
        replacement["uuid"] = replacement["uuid"][:-1] + "7"
        self.assertEqual(len(_line(replacement)), len(_line(first)))
        with path.open("r+b") as handle:
            handle.write(_line(replacement))
        _append(path, [_humanPrompt(3)])

        summary = workspace.run()

        self.assertEqual(
            workspace.sender.texts(),
            [
                "[PLACEHOLDER USER PROMPT 1]",
                "[PLACEHOLDER ASSISTANT REPLY 2]",
                "[PLACEHOLDER USER PROMPT 3]",
            ],
        )
        self.assertEqual(summary["turnsSent"], 1)
        self.assertEqual(workspace.cursor(path)["offset"], path.stat().st_size)

    def test_run_without_new_lines_sends_nothing(self) -> None:
        workspace = self.workspace
        _write(workspace.sessionFile(), [_humanPrompt(1)])
        workspace.run()

        summary = workspace.run()

        self.assertEqual(len(workspace.sender.payloads), 1)
        self.assertEqual(summary["turnsSent"], 0)
        self.assertEqual(summary["failures"], 0)

    def test_line_still_being_written_waits_for_the_next_run(self) -> None:
        workspace = self.workspace
        path = workspace.sessionFile()
        _write(path, [_humanPrompt(1)])
        partial = _line(_assistantText(2))
        with path.open("ab") as handle:
            handle.write(partial[:40])

        workspace.run()
        self.assertEqual(workspace.sender.texts(), ["[PLACEHOLDER USER PROMPT 1]"])

        with path.open("ab") as handle:
            handle.write(partial[40:])
        workspace.run()
        self.assertEqual(
            workspace.sender.texts(),
            ["[PLACEHOLDER USER PROMPT 1]", "[PLACEHOLDER ASSISTANT REPLY 2]"],
        )

    def test_truncated_file_resets_the_cursor_without_duplicate_sends(self) -> None:
        workspace = self.workspace
        path = workspace.sessionFile()
        records = [_humanPrompt(1), _assistantText(2), _humanPrompt(3)]
        _write(path, records)
        workspace.run()
        self.assertEqual(len(workspace.sender.texts()), 3)

        _write(path, records[:2])
        summary = self._runLogging("WARNING")
        self.assertEqual(summary["turnsSent"], 0)
        self.assertEqual(summary["failures"], 0)
        self.assertEqual(workspace.cursor(path)["offset"], path.stat().st_size)

        _append(path, [_assistantText(4)])
        workspace.run()
        self.assertEqual(
            workspace.sender.texts(),
            [
                "[PLACEHOLDER USER PROMPT 1]",
                "[PLACEHOLDER ASSISTANT REPLY 2]",
                "[PLACEHOLDER USER PROMPT 3]",
                "[PLACEHOLDER ASSISTANT REPLY 4]",
            ],
        )

    def test_rewritten_file_resets_the_cursor_without_duplicate_sends(self) -> None:
        workspace = self.workspace
        path = workspace.sessionFile()
        records = [_humanPrompt(1), _assistantText(2)]
        _write(path, records)
        workspace.run()

        # The rewrite puts a new prompt first. Every earlier byte offset moves,
        # and the new prompt sits before the saved offset.
        _write(path, [_humanPrompt(3), *records])
        summary = self._runLogging("WARNING")

        self.assertEqual(summary["turnsSent"], 1)
        self.assertEqual(
            workspace.sender.texts(),
            [
                "[PLACEHOLDER USER PROMPT 1]",
                "[PLACEHOLDER ASSISTANT REPLY 2]",
                "[PLACEHOLDER USER PROMPT 3]",
            ],
        )
        self.assertEqual(workspace.cursor(path)["offset"], path.stat().st_size)

    def test_send_failure_leaves_the_cursor_and_reports_the_failure(self) -> None:
        workspace = self.workspace
        pathA = workspace.sessionFile(_SESSION_A)
        pathB = workspace.sessionFile(_SESSION_B)
        _write(pathA, [_humanPrompt(1), _assistantText(2)])
        _write(pathB, [_humanPrompt(1, sessionId=_SESSION_B)])
        workspace.sender.failSessionIds = {_SESSION_B}

        summary = self._runLogging("ERROR")

        self.assertEqual(summary["failures"], 1)
        self.assertEqual(summary["turnsSent"], 2)
        self.assertEqual(workspace.cursor(pathA)["offset"], pathA.stat().st_size)
        self.assertIsNone(workspace.cursor(pathB))

        _append(pathB, [_assistantText(2, sessionId=_SESSION_B)])
        summary = self._runLogging("ERROR")
        self.assertEqual(summary["failures"], 1)
        self.assertIsNone(workspace.cursor(pathB))

    def test_no_duplicate_send_after_a_failure(self) -> None:
        workspace = self.workspace
        pathA = workspace.sessionFile(_SESSION_A)
        pathB = workspace.sessionFile(_SESSION_B)
        _write(pathA, [_humanPrompt(1), _assistantText(2)])
        _write(pathB, [_humanPrompt(1, sessionId=_SESSION_B)])
        workspace.sender.failSessionIds = {_SESSION_B}
        self._runLogging("ERROR")
        self._runLogging("ERROR")

        workspace.sender.failSessionIds = set()
        summary = workspace.run()

        self.assertEqual(summary["failures"], 0)
        self.assertEqual(summary["turnsSent"], 1)
        self.assertEqual(
            [payload["sessionId"] for payload in workspace.sender.payloads],
            [_SESSION_A, _SESSION_B],
        )
        self.assertEqual(
            workspace.sender.texts(),
            [
                "[PLACEHOLDER USER PROMPT 1]",
                "[PLACEHOLDER ASSISTANT REPLY 2]",
                "[PLACEHOLDER USER PROMPT 1]",
            ],
        )
        self.assertEqual(workspace.run()["turnsSent"], 0)

    def test_payloads_stay_within_the_size_limit(self) -> None:
        workspace = self.workspace
        texts = [f"[PLACEHOLDER USER PROMPT {index}]" + "x" * 70 for index in range(5)]
        _write(
            workspace.sessionFile(),
            [_humanPrompt(index, text) for index, text in enumerate(texts)],
        )

        summary = workspace.run(maxPayloadBytes=250)

        self.assertEqual(len(workspace.sender.payloads), 3)
        for payload in workspace.sender.payloads:
            size = sum(len(turn["text"].encode()) for turn in payload["turns"])
            self.assertLessEqual(size, 250)
            self.assertEqual(payload["sessionId"], _SESSION_A)
        documentIds = [payload["documentId"] for payload in workspace.sender.payloads]
        self.assertEqual(len(set(documentIds)), 3)
        self.assertEqual(workspace.sender.texts(), texts)
        self.assertEqual(summary["payloadsSent"], 3)

    def test_failure_on_a_later_payload_keeps_the_earlier_progress(self) -> None:
        workspace = self.workspace
        path = workspace.sessionFile()
        texts = [f"[PLACEHOLDER USER PROMPT {index}]" + "x" * 70 for index in range(5)]
        _write(path, [_humanPrompt(index, text) for index, text in enumerate(texts)])
        workspace.sender.failFromCall = 2

        summary = self._runLogging("ERROR", maxPayloadBytes=250)

        self.assertEqual(summary["failures"], 1)
        self.assertEqual(workspace.sender.texts(), texts[:2])
        self.assertLess(workspace.cursor(path)["offset"], path.stat().st_size)

        workspace.sender.failFromCall = None
        workspace.run(maxPayloadBytes=250)
        self.assertEqual(workspace.sender.texts(), texts)

    def test_subagent_transcripts_are_skipped(self) -> None:
        workspace = self.workspace
        main = workspace.sessionFile()
        _write(
            main,
            [
                _humanPrompt(1),
                _humanPrompt(2, sidechain=True),
                _assistantText(3, sidechain=True),
            ],
        )
        subagent = main.parent / _SESSION_A / "subagents" / "agent-placeholder.jsonl"
        _write(
            subagent,
            [
                _humanPrompt(4, "[PLACEHOLDER SUBAGENT TASK PROMPT]", sidechain=True),
                _assistantText(5, "[PLACEHOLDER SUBAGENT REPLY]", sidechain=True),
            ],
        )

        summary = workspace.run()

        self.assertEqual(workspace.sender.texts(), ["[PLACEHOLDER USER PROMPT 1]"])
        self.assertEqual(summary["filesScanned"], 1)
        self.assertEqual(summary["subagentFilesSkipped"], 1)
        self.assertIsNone(workspace.cursor(subagent))

    def test_excluded_project_directory_is_skipped(self) -> None:
        workspace = self.workspace
        kept = workspace.sessionFile(_SESSION_A)
        byTranscriptPath = (
            workspace.projects / "-placeholder-excludedOne" / f"{_SESSION_B}.jsonl"
        )
        byWorkingPath = (
            workspace.projects / "-placeholder-excluded-two" / f"{_SESSION_B}.jsonl"
        )
        _write(kept, [_humanPrompt(1)])
        _write(byTranscriptPath, [_humanPrompt(2, sessionId=_SESSION_B)])
        _write(byWorkingPath, [_humanPrompt(3, sessionId=_SESSION_B)])
        config = workspace.config(
            excludedPaths=(
                str(byTranscriptPath.parent),
                "/placeholder/excluded.two",
            )
        )

        summary = workspace.run(config=config)

        self.assertEqual(workspace.sender.texts(), ["[PLACEHOLDER USER PROMPT 1]"])
        self.assertEqual(summary["filesScanned"], 1)
        self.assertEqual(summary["excludedFilesSkipped"], 2)

    def test_turns_recorded_inside_an_excluded_path_are_dropped(self) -> None:
        workspace = self.workspace
        _write(
            workspace.sessionFile(),
            [
                _humanPrompt(1),
                _humanPrompt(2, cwd="/placeholder/excluded/nested"),
                _assistantText(3, cwd="/placeholder/excluded"),
                _assistantText(4, cwd="/placeholder/excludedSibling"),
            ],
        )
        config = workspace.config(excludedPaths=("/placeholder/excluded",))

        workspace.run(config=config)

        self.assertEqual(
            workspace.sender.texts(),
            ["[PLACEHOLDER USER PROMPT 1]", "[PLACEHOLDER ASSISTANT REPLY 4]"],
        )

    def test_secrets_are_redacted_before_the_payload_is_sent(self) -> None:
        workspace = self.workspace
        _write(
            workspace.sessionFile(),
            [
                _humanPrompt(1, "[PLACEHOLDER USER PROMPT 1] 4111 1111 1111 1111"),
                _assistantText(2, "[PLACEHOLDER ASSISTANT REPLY 2] 123-45-6789"),
                _assistantText(3),
            ],
        )

        summary = workspace.run()

        self.assertEqual(
            workspace.sender.texts(),
            [
                "[PLACEHOLDER USER PROMPT 1] [REDACTED:card]",
                "[PLACEHOLDER ASSISTANT REPLY 2] [REDACTED:ssn]",
                "[PLACEHOLDER ASSISTANT REPLY 3]",
            ],
        )
        self.assertEqual(summary["turnsRedacted"], 2)
        self.assertEqual(summary["redactionsByRule"], {"card": 1, "ssn": 1})

    def test_malformed_line_is_skipped_and_later_lines_are_read(self) -> None:
        workspace = self.workspace
        path = workspace.sessionFile()
        _write(path, [_humanPrompt(1)])
        with path.open("ab") as handle:
            handle.write(b"[PLACEHOLDER MALFORMED LINE]\n")
        _append(path, [_assistantText(2)])

        summary = self._runLogging("WARNING")

        self.assertEqual(summary["turnsSent"], 2)
        self.assertEqual(summary["failures"], 0)

    def test_heartbeat_records_the_last_successful_run(self) -> None:
        workspace = self.workspace
        _write(workspace.sessionFile(), [_humanPrompt(1), _assistantText(2)])

        workspace.run()

        heartbeat = json.loads((workspace.state / "heartbeat-dryRun.json").read_text())
        self.assertEqual(heartbeat["filesScanned"], 1)
        self.assertEqual(heartbeat["turnsSent"], 2)
        self.assertEqual(heartbeat["turnsRedacted"], 0)
        self.assertEqual(heartbeat["failures"], 0)
        self.assertEqual(heartbeat["lastSuccessAt"], heartbeat["lastRunAt"])
        self.assertTrue(heartbeat["lastSuccessAt"].endswith("+00:00"))

    def test_failed_run_keeps_the_earlier_success_time(self) -> None:
        workspace = self.workspace
        path = workspace.sessionFile()
        _write(path, [_humanPrompt(1)])
        workspace.run(now=lambda: "2026-01-01T00:00:00+00:00")

        _append(path, [_assistantText(2)])
        workspace.sender.failSessionIds = {_SESSION_A}
        self._runLogging("ERROR", now=lambda: "2026-01-01T00:10:00+00:00")

        heartbeat = json.loads((workspace.state / "heartbeat-dryRun.json").read_text())
        self.assertEqual(heartbeat["lastSuccessAt"], "2026-01-01T00:00:00+00:00")
        self.assertEqual(heartbeat["lastRunAt"], "2026-01-01T00:10:00+00:00")
        self.assertEqual(heartbeat["failures"], 1)
        self.assertEqual(heartbeat["turnsSent"], 0)

    def test_a_resent_payload_keeps_its_document_id(self) -> None:
        """A send that failed is repeated under the same document id, and the
        service replaces that document, which stops doubled text."""
        workspace = self.workspace
        path = workspace.sessionFile()
        _write(path, [_humanPrompt(1), _assistantText(2)])
        workspace.sender.failSessionIds = {_SESSION_A}
        self._runLogging("ERROR")

        _append(path, [_humanPrompt(3)])
        workspace.sender.failSessionIds = set()
        workspace.run()

        expected = f"{_SESSION_A}:{_humanPrompt(1)['uuid']}"
        self.assertEqual(workspace.sender.attemptedDocumentIds, [expected, expected])
        self.assertEqual(len(workspace.sender.payloads), 1)
        self.assertEqual(len(workspace.sender.payloads[0]["turns"]), 3)

    def test_dry_run_state_is_separate_from_hindsight_state(self) -> None:
        """Turns that a dry run consumed are still sent by the real sender."""
        workspace = self.workspace
        _write(workspace.sessionFile(), [_humanPrompt(1), _assistantText(2)])
        self.assertEqual(workspace.run()["turnsSent"], 2)

        realSender = _RecordingSender()
        summary = workspace.run(
            sender=realSender,
            config=workspace.config(
                sender="hindsight",
                hindsightBaseUrl="http://placeholder.invalid",
                hindsightBankId="placeholderBank",
                hindsightApiKeyFile=workspace.root / "placeholderKeyFile",
            ),
        )

        self.assertEqual(summary["turnsSent"], 2)
        self.assertEqual(len(realSender.payloads), 1)
        self.assertTrue((workspace.state / "cursors-hindsight.json").exists())
        self.assertTrue((workspace.state / "heartbeat-hindsight.json").exists())

    def test_no_session_transcripts_is_a_failure(self) -> None:
        """An empty projects root means capture is looking in the wrong place."""
        self.workspace.projects.mkdir(parents=True)

        summary = self._runLogging("ERROR")

        self.assertEqual(summary["filesScanned"], 0)
        self.assertEqual(summary["failures"], 1)
        self.assertIsNone(summary["lastSuccessAt"])

    def test_heartbeat_keeps_the_time_of_the_last_sent_turn(self) -> None:
        workspace = self.workspace
        _write(workspace.sessionFile(), [_humanPrompt(1)])
        first = workspace.run(now=lambda: "2026-01-01T00:00:00+00:00")
        second = workspace.run(now=lambda: "2026-01-01T00:10:00+00:00")

        self.assertEqual(first["lastTurnSentAt"], "2026-01-01T00:00:00+00:00")
        self.assertEqual(second["turnsSent"], 0)
        self.assertEqual(second["lastTurnSentAt"], "2026-01-01T00:00:00+00:00")
        self.assertEqual(second["lastSuccessAt"], "2026-01-01T00:10:00+00:00")

    def test_user_records_dropped_for_their_origin_are_counted_by_kind(self) -> None:
        """The heartbeat shows which origin kinds were not captured, so a new
        kind that carries typed prompts does not disappear unseen."""
        workspace = self.workspace
        _write(
            workspace.sessionFile(),
            [_taskNotification(1), _peerMessage(2), _humanPrompt(3), _toolResult(4)],
        )

        summary = workspace.run()

        self.assertEqual(summary["turnsSent"], 1)
        self.assertEqual(
            summary["skippedOriginKinds"], {"peer": 1, "task-notification": 1}
        )

    def test_missing_projects_root_is_a_failure(self) -> None:
        summary = self._runLogging("ERROR")

        self.assertEqual(summary["failures"], 1)
        self.assertIsNone(summary["lastSuccessAt"])

    def test_state_files_are_private(self) -> None:
        workspace = self.workspace
        _write(workspace.sessionFile(), [_humanPrompt(1)])

        workspace.run()

        self.assertEqual(workspace.state.stat().st_mode & 0o777, 0o700)
        for name in ("cursors-dryRun.json", "heartbeat-dryRun.json"):
            self.assertEqual((workspace.state / name).stat().st_mode & 0o777, 0o600)


class MachineNameTests(unittest.TestCase):
    def test_the_network_suffix_of_a_host_name_is_dropped(self) -> None:
        for reported in (
            "placeholderHost.lan",
            "placeholderHost.local",
            "placeholderHost",
        ):
            with (
                self.subTest(reported=reported),
                mock.patch("socket.gethostname", return_value=reported),
            ):
                self.assertEqual(machineName(), "placeholderHost")


class StartFromEndTests(unittest.TestCase):
    """`startFromEnd` marks existing files as read and sends nothing."""

    def setUp(self) -> None:
        self.workspace = _Workspace(self)

    def test_existing_turns_are_not_sent_and_later_turns_are(self) -> None:
        workspace = self.workspace
        path = workspace.sessionFile()
        cwd = str(workspace.home)
        _write(path, [_humanPrompt(1, cwd=cwd), _assistantText(2, cwd=cwd)])

        result = startFromEnd(workspace.config())
        first = workspace.run()
        _append(path, [_humanPrompt(3, cwd=cwd), _assistantText(4, cwd=cwd)])
        second = workspace.run()

        self.assertEqual(result, {"filesMarked": 1, "filesKept": 0})
        self.assertEqual(first["turnsSent"], 0)
        self.assertEqual(second["turnsSent"], 2)
        self.assertEqual(
            [turn["timestamp"] for turn in workspace.sender.payloads[0]["turns"]],
            ["2026-01-01T00:00:03.000Z", "2026-01-01T00:00:04.000Z"],
        )

    def test_a_file_that_has_a_cursor_keeps_it(self) -> None:
        workspace = self.workspace
        path = workspace.sessionFile()
        cwd = str(workspace.home)
        _write(path, [_humanPrompt(1, cwd=cwd), _assistantText(2, cwd=cwd)])
        workspace.run()
        before = workspace.cursor(path)
        _append(path, [_humanPrompt(3, cwd=cwd)])

        result = startFromEnd(workspace.config())

        self.assertEqual(result, {"filesMarked": 0, "filesKept": 1})
        self.assertEqual(workspace.cursor(path), before)

    def test_a_partial_last_line_stays_unread(self) -> None:
        workspace = self.workspace
        path = workspace.sessionFile()
        cwd = str(workspace.home)
        _write(path, [_humanPrompt(1, cwd=cwd)])
        complete = path.stat().st_size
        half = _line(_assistantText(2, cwd=cwd))[:-20]
        with path.open("ab") as handle:
            handle.write(half)

        startFromEnd(workspace.config())

        self.assertEqual(workspace.cursor(path)["offset"], complete)

    def test_a_file_with_no_complete_line_and_a_subagent_file_get_no_cursor(
        self,
    ) -> None:
        workspace = self.workspace
        empty = workspace.sessionFile()
        empty.parent.mkdir(parents=True)
        empty.write_bytes(b"")
        nested = empty.parent / _SESSION_A / "subagents" / "agent-placeholder.jsonl"
        _write(nested, [_humanPrompt(1, cwd=str(workspace.home))])

        result = startFromEnd(workspace.config())

        self.assertEqual(result, {"filesMarked": 0, "filesKept": 0})
        self.assertIsNone(workspace.cursor(empty))
        self.assertIsNone(workspace.cursor(nested))

    def test_the_command_line_runs_it(self) -> None:
        workspace = self.workspace
        path = workspace.sessionFile()
        _write(path, [_humanPrompt(1, cwd=str(workspace.home))])
        configFile = workspace.root / "config.toml"
        configFile.write_text(
            f'projectsRoot = "{workspace.projects}"\n'
            f'stateDirectory = "{workspace.state}"\n'
            f'outboxDirectory = "{workspace.state / "outbox"}"\n'
        )
        output = io.StringIO()

        status = main(["startFromEnd", "--config", str(configFile)], stdout=output)

        self.assertEqual(status, 0)
        self.assertEqual(
            json.loads(output.getvalue()), {"filesMarked": 1, "filesKept": 0}
        )


class SenderTests(unittest.TestCase):
    def setUp(self) -> None:
        self.payload = {
            "sessionId": _SESSION_A,
            "documentId": f"{_SESSION_A}:[PLACEHOLDER TURN ID]",
            "tags": [
                "client:claude-code",
                "machine:placeholderHost",
                "project:global",
                f"session:{_SESSION_A}",
            ],
            "turns": [
                {
                    "role": "user",
                    "timestamp": "2026-01-01T00:00:01.000Z",
                    "text": "[PLACEHOLDER USER PROMPT 1]",
                },
                {
                    "role": "assistant",
                    "timestamp": "2026-01-01T00:00:02.000Z",
                    "text": "[PLACEHOLDER ASSISTANT REPLY 2]",
                },
            ],
        }
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name).resolve()

    def test_dry_run_sender_appends_json_lines_to_the_outbox(self) -> None:
        outbox = self.root / "outbox"
        sender = DryRunSender(outbox)

        sender.send(self.payload)
        sender.send(self.payload)

        files = list(outbox.iterdir())
        self.assertEqual(len(files), 1)
        lines = files[0].read_text().splitlines()
        self.assertEqual([json.loads(line) for line in lines], [self.payload] * 2)
        self.assertEqual(outbox.stat().st_mode & 0o777, 0o700)
        self.assertEqual(files[0].stat().st_mode & 0o777, 0o600)

    def test_retain_request_holds_the_payload_as_one_replaceable_item(self) -> None:
        self.assertEqual(
            hindsightRetainRequest(self.payload),
            {
                "items": [
                    {
                        "content": (
                            "User (2026-01-01T00:00:01.000Z): "
                            "[PLACEHOLDER USER PROMPT 1]\n\n"
                            "Assistant (2026-01-01T00:00:02.000Z): "
                            "[PLACEHOLDER ASSISTANT REPLY 2]"
                        ),
                        "timestamp": "2026-01-01T00:00:02.000Z",
                        "context": "Claude Code session transcript",
                        "document_id": f"{_SESSION_A}:[PLACEHOLDER TURN ID]",
                        "tags": self.payload["tags"],
                        "update_mode": "replace",
                    }
                ],
                "async": False,
            },
        )

    def _server(self, status: int, body: dict[str, Any]) -> tuple[str, list[dict]]:
        received: list[dict[str, Any]] = []

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                length = int(self.headers["Content-Length"])
                received.append(
                    {
                        "path": self.path,
                        "authorization": self.headers.get("Authorization"),
                        "contentType": self.headers.get("Content-Type"),
                        "body": json.loads(self.rfile.read(length)),
                    }
                )
                payload = json.dumps(body).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def log_message(self, *arguments: object) -> None:
                return

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(thread.join)
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        return f"http://127.0.0.1:{server.server_address[1]}", received

    def _keyFile(self) -> Path:
        keyFile = self.root / "placeholderApiKey"
        keyFile.write_text("[PLACEHOLDER API KEY]\n")
        return keyFile

    def test_hindsight_sender_posts_the_retain_request_with_the_file_key(self) -> None:
        baseUrl, received = self._server(
            200,
            {"success": True, "bank_id": "placeholderBank", "items_count": 1},
        )
        sender = HindsightSender(
            baseUrl=baseUrl + "/", bankId="placeholderBank", apiKeyFile=self._keyFile()
        )

        sender.send(self.payload)

        self.assertEqual(
            received,
            [
                {
                    "path": "/v1/default/banks/placeholderBank/memories",
                    "authorization": "Bearer [PLACEHOLDER API KEY]",
                    "contentType": "application/json",
                    "body": hindsightRetainRequest(self.payload),
                }
            ],
        )

    def test_hindsight_sender_fails_on_an_error_status(self) -> None:
        baseUrl, _received = self._server(500, {"detail": "[PLACEHOLDER ERROR]"})
        sender = HindsightSender(
            baseUrl=baseUrl, bankId="placeholderBank", apiKeyFile=self._keyFile()
        )

        with self.assertRaises(SendError):
            sender.send(self.payload)

    def test_hindsight_sender_fails_when_the_reply_does_not_confirm(self) -> None:
        baseUrl, _received = self._server(200, {"success": False})
        sender = HindsightSender(
            baseUrl=baseUrl, bankId="placeholderBank", apiKeyFile=self._keyFile()
        )

        with self.assertRaises(SendError):
            sender.send(self.payload)

    def test_hindsight_sender_fails_when_the_reply_is_cut_short(self) -> None:
        class CutShort(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                self.rfile.read(int(self.headers["Content-Length"]))
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", "64")
                self.end_headers()
                self.wfile.write(b'{"success"')
                self.close_connection = True

            def log_message(self, *arguments: object) -> None:
                return

        server = ThreadingHTTPServer(("127.0.0.1", 0), CutShort)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(thread.join)
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        sender = HindsightSender(
            baseUrl=f"http://127.0.0.1:{server.server_address[1]}",
            bankId="placeholderBank",
            apiKeyFile=self._keyFile(),
        )

        with self.assertRaises(SendError):
            sender.send(self.payload)

    def test_hindsight_sender_fails_without_a_readable_key_file(self) -> None:
        baseUrl, received = self._server(200, {"success": True})
        sender = HindsightSender(
            baseUrl=baseUrl,
            bankId="placeholderBank",
            apiKeyFile=self.root / "missingKeyFile",
        )

        with self.assertRaises(SendError):
            sender.send(self.payload)
        self.assertEqual(received, [])

    def test_hindsight_sender_fails_when_the_server_is_unreachable(self) -> None:
        sender = HindsightSender(
            baseUrl="http://127.0.0.1:9",
            bankId="placeholderBank",
            apiKeyFile=self._keyFile(),
            timeoutSeconds=2,
        )

        with self.assertRaises(SendError):
            sender.send(self.payload)


class ConfigAndCliTests(unittest.TestCase):
    def setUp(self) -> None:
        self.workspace = _Workspace(self)

    def _configFile(self, extra: str = "") -> Path:
        workspace = self.workspace
        path = workspace.root / "config.toml"
        path.write_text(
            f'projectsRoot = "{workspace.projects}"\n'
            f'stateDirectory = "{workspace.state}"\n'
            f'outboxDirectory = "{workspace.root / "outbox"}"\n' + extra
        )
        return path

    def test_missing_default_config_means_dry_run_with_no_exclusions(self) -> None:
        config = loadConfig(None, home=self.workspace.home)

        self.assertEqual(config.sender, "dryRun")
        self.assertEqual(config.excludedPaths, ())
        self.assertEqual(config.projectsRoot, self.workspace.projects)
        self.assertEqual(
            config.stateDirectory,
            self.workspace.home / ".local" / "state" / "memoryCapture",
        )

    def test_config_file_names_the_hindsight_target_and_key_file(self) -> None:
        path = self._configFile(
            'sender = "hindsight"\n'
            'excludedPaths = ["~/placeholderExcluded"]\n'
            "[hindsight]\n"
            'baseUrl = "http://127.0.0.1:8888"\n'
            'bankId = "placeholderBank"\n'
            'apiKeyFile = "~/placeholderKeyFile"\n'
        )

        config = loadConfig(path, home=self.workspace.home)

        self.assertEqual(config.sender, "hindsight")
        self.assertEqual(
            config.excludedPaths, (str(self.workspace.home / "placeholderExcluded"),)
        )
        self.assertEqual(config.hindsightBaseUrl, "http://127.0.0.1:8888")
        self.assertEqual(config.hindsightBankId, "placeholderBank")
        self.assertEqual(
            config.hindsightApiKeyFile, self.workspace.home / "placeholderKeyFile"
        )

    def test_config_rejects_an_unknown_sender_and_an_inline_key(self) -> None:
        for extra in (
            'sender = "placeholderSender"\n',
            'sender = "hindsight"\n[hindsight]\nbaseUrl = "http://127.0.0.1:8888"\n',
            '[hindsight]\napiKey = "[PLACEHOLDER API KEY]"\n',
            'placeholderUnknownKey = "x"\n',
        ):
            with self.subTest(extra), self.assertRaises(ValueError):
                loadConfig(self._configFile(extra), home=self.workspace.home)

    def test_run_command_writes_the_outbox_and_prints_counts_only(self) -> None:
        workspace = self.workspace
        _write(workspace.sessionFile(), [_humanPrompt(1), _assistantText(2)])
        stdout = io.StringIO()

        exitCode = main(["run", "--config", str(self._configFile())], stdout=stdout)

        self.assertEqual(exitCode, 0)
        printed = json.loads(stdout.getvalue())
        self.assertEqual(printed["turnsSent"], 2)
        self.assertNotIn("PLACEHOLDER", stdout.getvalue())
        outboxFiles = list((workspace.root / "outbox").iterdir())
        self.assertEqual(len(outboxFiles), 1)
        payload = json.loads(outboxFiles[0].read_text().splitlines()[0])
        self.assertEqual(payload["sessionId"], _SESSION_A)
        self.assertEqual(len(payload["turns"]), 2)

    def test_run_command_exits_non_zero_when_a_send_fails(self) -> None:
        workspace = self.workspace
        _write(workspace.sessionFile(), [_humanPrompt(1)])
        keyFile = workspace.root / "missingKeyFile"
        configFile = self._configFile(
            'sender = "hindsight"\n[hindsight]\n'
            'baseUrl = "http://127.0.0.1:9"\n'
            'bankId = "placeholderBank"\n'
            f'apiKeyFile = "{keyFile}"\n'
        )
        stdout = io.StringIO()

        with self.assertLogs("memoryOs.timerCapture", level="ERROR") as logs:
            exitCode = main(["run", "--config", str(configFile)], stdout=stdout)

        self.assertEqual(exitCode, 1)
        self.assertEqual(json.loads(stdout.getvalue())["failures"], 1)
        self.assertNotIn("PLACEHOLDER", "\n".join(logs.output))
        self.assertIsNone(workspace.cursor(workspace.sessionFile()))

    def test_status_command_prints_the_heartbeat(self) -> None:
        workspace = self.workspace
        configFile = str(self._configFile())
        stdout = io.StringIO()
        self.assertEqual(main(["status", "--config", configFile], stdout=stdout), 0)
        self.assertEqual(
            json.loads(stdout.getvalue()), {"lastRunAt": None, "lastSuccessAt": None}
        )

        _write(workspace.sessionFile(), [_humanPrompt(1)])
        main(["run", "--config", configFile], stdout=io.StringIO())
        stdout = io.StringIO()
        self.assertEqual(main(["status", "--config", configFile], stdout=stdout), 0)

        status = json.loads(stdout.getvalue())
        self.assertEqual(
            status, json.loads((workspace.state / "heartbeat-dryRun.json").read_text())
        )
        self.assertEqual(status["turnsSent"], 1)
        self.assertEqual(status["failures"], 0)

    def test_api_key_is_not_a_command_line_option(self) -> None:
        with (
            contextlib.redirect_stderr(io.StringIO()),
            self.assertRaises(SystemExit),
        ):
            main(["run", "--api-key", "[PLACEHOLDER API KEY]"], stdout=io.StringIO())

    def test_run_exits_non_zero_while_another_run_holds_the_lock(self) -> None:
        workspace = self.workspace
        _write(workspace.sessionFile(), [_humanPrompt(1)])
        workspace.state.mkdir()
        arguments = ["run", "--config", str(self._configFile())]
        with (workspace.state / "capture.lock").open("w") as lockFile:
            fcntl.flock(lockFile, fcntl.LOCK_EX)
            with self.assertLogs("memoryOs.timerCapture", level="ERROR"):
                exitCode = main(arguments, stdout=io.StringIO())

        self.assertEqual(exitCode, 1)
        self.assertFalse((workspace.root / "outbox").exists())
        self.assertEqual(main(arguments, stdout=io.StringIO()), 0)



if __name__ == "__main__":
    unittest.main()
