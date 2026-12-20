#!/usr/bin/env python3
"""Completion hook that hands one finished agent turn to the memory gateway.

Two producers call this script:

* Claude Code, through a ``Stop`` hook. Claude Code writes the hook payload
  to stdin (``session_id``, ``transcript_path``, ``cwd``); the last human
  prompt and the assistant text that answered it are read from the
  transcript JSONL.
* Codex, through the ``notify`` program. Codex passes the JSON payload as the
  final command-line argument (``agent-turn-complete`` with
  ``input-messages`` and ``last-assistant-message``).

The hook never blocks the agent: it validates and shapes the turn, then
starts a detached child that runs ``memory-gateway remember -`` on the remote
host over ssh, using the dedicated macHook identity, and exits 0 immediately.
The local transport remains as an explicit rollback copy and loads its client
credentials from the macOS Keychain. Every failure is swallowed (fail open);
only a content-free status line reaches
``~/.local/state/memoryOs/capture.log``. Message bodies never reach argv,
logs, or any file other than the gateway's encrypted journal or the encrypted
capture spool.

Spool (owner decision 2026-09-02): a turn the gateway did not accept (no
answer, or a ``capture_failed`` receipt) is appended to the encrypted local
spool instead of being lost, and every successful delivery replays a bounded
batch of spooled turns afterwards. See ``memoryOs/captureSpool.py``.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Final

REPOSITORY: Final = Path(__file__).resolve().parents[1]
if str(REPOSITORY) not in sys.path:
    sys.path.insert(0, str(REPOSITORY))
from memoryOs.timerCapture import stripPeerPrompt

GATEWAY_SCRIPT: Final = REPOSITORY / "scripts" / "memoryGateway.py"
PYTHON: Final = REPOSITORY / ".venv" / "bin" / "python"
MEMORY_OS_TRANSPORT: Final = "ssh"
SSH: Final = Path("/usr/bin/ssh")
SSH_IDENTITY: Final = Path.home() / ".ssh" / "memoryOs_macHook"
SSH_TARGET: Final = "memory-gateway"
SSH_CONNECT_TIMEOUT_SECONDS: Final = 4
STATE_DIRECTORY: Final = Path.home() / ".local/state/memoryOs"
LOG_PATH: Final = STATE_DIRECTORY / "capture.log"
DISABLE_FLAG: Final = STATE_DIRECTORY / "capture.disabled"
MAX_TRANSCRIPT_BYTES: Final = 64 * 1024 * 1024
MAX_TEXT_CHARS: Final = 200_000
MAX_LOG_BYTES: Final = 4 * 1024 * 1024
CHILD_TIMEOUT_SECONDS: Final = 90
SPOOL_REPLAY_LIMIT: Final = 20
STATUS_LOOKUP_LIMIT: Final = 1000
STATUS_LOOKUP_TIMEOUT_SECONDS: Final = 30
# Receipt states that prove the host has handled a turn key for good: its
# journal holds the turn, or its filter or the owner refused it. `reserved`
# and `capture_failed` are absent on purpose: there the host never journaled
# the turn, so the spooled copy is still the only one.
HELD_ON_HOST_STATES: Final = frozenset(
    {
        "filtered",
        "quarantined",
        "journaled",
        "stored_journal_only",
        "stored",
        "stored_with_backend_errors",
        "explicit_recovery_required",
        "deletion_pending",
        "deleted",
    }
)
_IDENTIFIER: Final = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:/-]{0,127}\Z")
# Mirror of the gateway's secret-shaped identifier screen: such values are
# replaced by a digest instead of being rejected downstream.
_SECRET_ID: Final = re.compile(
    r"(?:secret|password|passwd|api[_-]?key|authorization|cookie|"
    r"github_pat_|gh[pousr]_|sk-(?:proj-)?|xox[baprs]-)",
    re.IGNORECASE,
)
_KEYCHAIN_ITEMS: Final = {
    "MEMORY_OS_HINDSIGHT_TOKEN": "com.memoryos.hindsightTenant",
    "MEMORY_OS_HONCHO_TOKEN": "com.memoryos.honchoClient",
}


def _log(status: str, **fields: object) -> None:
    """Append one content-free status line; never raise."""
    try:
        STATE_DIRECTORY.mkdir(mode=0o700, exist_ok=True)
        if LOG_PATH.exists() and LOG_PATH.stat().st_size > MAX_LOG_BYTES:
            LOG_PATH.unlink()
        record = {"at": datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ"), "status": status}
        for key, value in fields.items():
            if isinstance(value, (str, int, float, bool)) or value is None:
                record[key] = value
        descriptor = os.open(LOG_PATH, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
        with os.fdopen(descriptor, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, sort_keys=True, separators=(",", ":")))
            handle.write("\n")
    except Exception:  # noqa: BLE001 - logging is best effort
        return


def _identifier(value: object, fallback: str) -> str:
    if (
        isinstance(value, str)
        and _IDENTIFIER.fullmatch(value)
        and not _SECRET_ID.search(value)
    ):
        return value
    return fallback


def _projectFromCwd(cwd: object) -> str:
    name = ""
    if isinstance(cwd, str) and cwd:
        name = Path(cwd).name
    cleaned = re.sub(r"[^A-Za-z0-9_.:/-]", "-", name).strip("-")
    if not cleaned or not _IDENTIFIER.fullmatch(cleaned):
        return "unknown"
    return cleaned[:128]


def _textBlocks(content: object) -> tuple[str, bool]:
    """Return (joined text, has_tool_result) for a transcript message content."""
    if isinstance(content, str):
        return content, False
    parts: list[str] = []
    hasToolResult = False
    if isinstance(content, list):
        for block in content:
            if not isinstance(block, dict):
                continue
            blockType = block.get("type")
            if blockType == "text" and isinstance(block.get("text"), str):
                parts.append(block["text"])
            elif blockType == "tool_result":
                hasToolResult = True
    return "\n".join(parts), hasToolResult


def _entryTimestamp(entry: dict[str, object]) -> str | None:
    """The transcript entry's own time as ISO 8601 UTC seconds, or None."""
    value = entry.get("timestamp")
    if not isinstance(value, str):
        return None
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        return None
    return parsed.astimezone(UTC).isoformat(timespec="seconds")


def turnFromClaudeTranscript(transcriptPath: Path) -> tuple[str, str] | None:
    """Locate the last human prompt and the assistant text that followed it."""
    exchange = _claudeExchange(transcriptPath)
    return None if exchange is None else exchange[:2]


def _claudeExchange(transcriptPath: Path) -> tuple[str, str, str | None] | None:
    """(user text, assistant text, time of the last answering entry).

    The time comes from the transcript, never from the clock: Claude Code can
    fire ``Stop`` more than once for one exchange, and the turn id is derived
    from the text alone. A clock-based ``completedAt`` made the second payload
    a conflicting copy of the first, which the receipt store refuses for good.
    """
    if (
        not transcriptPath.is_file()
        or transcriptPath.stat().st_size > MAX_TRANSCRIPT_BYTES
    ):
        return None
    entries: list[tuple[str, str, str | None]] = []
    with transcriptPath.open("r", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                entry = json.loads(line)
            except ValueError:
                continue
            if not isinstance(entry, dict) or entry.get("isSidechain"):
                continue
            entryType = entry.get("type")
            message = entry.get("message")
            if entryType not in {"user", "assistant"} or not isinstance(message, dict):
                continue
            text, hasToolResult = _textBlocks(message.get("content"))
            if entryType == "user" and hasToolResult:
                continue
            if entryType == "user":
                origin = entry.get("origin")
                peer = isinstance(origin, dict) and origin.get("kind") == "peer"
                typed = isinstance(origin, dict) and origin.get("kind") == "human"
                cleaned = stripPeerPrompt(
                    text, recorded=entry.get("rowSource") == "recorded" and not typed)
                if peer or (text.strip() and not cleaned.strip()):
                    # The next reply answers this peer, not an earlier human prompt.
                    entries.append(("peer", "", None))
                    continue
                if entry.get("isMeta"):
                    continue
                text = cleaned
            entries.append((entryType, text, _entryTimestamp(entry)))
    lastUser = None
    for index in range(len(entries) - 1, -1, -1):
        if entries[index][0] == "user" and entries[index][1].strip():
            lastUser = index
            break
    if lastUser is None:
        return None
    answering = []
    for kind, text, answeredAt in entries[lastUser + 1:]:
        if kind == "peer":
            break
        if kind == "assistant" and text.strip():
            answering.append((text, answeredAt))
    assistantText = "\n".join(text for text, _ in answering).strip()
    userText = entries[lastUser][1].strip()
    if not userText or not assistantText:
        return None
    return (
        userText[:MAX_TEXT_CHARS],
        assistantText[:MAX_TEXT_CHARS],
        answering[-1][1],
    )


def turnFromClaudeHook(payload: dict[str, object]) -> dict[str, str] | None:
    if payload.get("hook_event_name") not in {None, "Stop"}:
        return None
    transcript = payload.get("transcript_path")
    if not isinstance(transcript, str) or not transcript:
        return None
    exchange = _claudeExchange(Path(transcript).expanduser())
    if exchange is None:
        return None
    userText, assistantText, answeredAt = exchange
    sessionId = _identifier(payload.get("session_id"), "unknown")
    digest = hashlib.sha256(
        (userText + "\x1f" + assistantText).encode("utf-8")
    ).hexdigest()
    return {
        "turnId": f"claude-code:{sessionId}:{digest[:24]}",
        "sessionId": sessionId,
        "project": _projectFromCwd(payload.get("cwd")),
        "agentPeer": "claude-code",
        "userText": userText,
        "assistantText": assistantText,
        "completedAt": answeredAt or datetime.now(UTC).isoformat(timespec="seconds"),
    }


def turnFromCodexNotify(payload: dict[str, object]) -> dict[str, str] | None:
    if payload.get("type") != "agent-turn-complete":
        return None
    messages = payload.get("input-messages")
    userText = ""
    if isinstance(messages, list):
        userText = "\n".join(m for m in messages if isinstance(m, str)).strip()
    elif isinstance(messages, str):
        userText = messages.strip()
    assistantText = payload.get("last-assistant-message")
    if not isinstance(assistantText, str):
        assistantText = ""
    assistantText = assistantText.strip()
    if not userText or not assistantText:
        return None
    sessionId = _identifier(
        payload.get("thread-id") or payload.get("session-id"), "unknown"
    )
    digest = hashlib.sha256(
        (userText + "\x1f" + assistantText).encode("utf-8")
    ).hexdigest()
    turnId = _identifier(payload.get("turn-id"), digest[:24])
    return {
        "turnId": f"codex:{sessionId}:{turnId}",
        "sessionId": sessionId,
        "project": _projectFromCwd(payload.get("cwd")),
        "agentPeer": "codex",
        "userText": userText[:MAX_TEXT_CHARS],
        "assistantText": assistantText[:MAX_TEXT_CHARS],
        "completedAt": datetime.now(UTC).isoformat(timespec="seconds"),
    }


def _keychainSecret(service: str) -> str | None:
    try:
        completed = subprocess.run(
            ["/usr/bin/security", "find-generic-password", "-s", service, "-w"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    value = completed.stdout.strip()
    return value if completed.returncode == 0 and value else None


def _openSpool():  # pragma: no cover - replaced in tests
    """Open the encrypted capture spool from the checkout this hook lives in."""
    if str(REPOSITORY) not in sys.path:
        sys.path.insert(0, str(REPOSITORY))
    from memoryOs.captureSpool import CaptureSpool

    return CaptureSpool()


def _runGateway(
    turn: dict[str, str], environment: dict[str, str]
) -> tuple[str, dict[str, object] | None]:
    """Run ``remember`` once; return (log status, receipt or None)."""
    command = _gatewayCommand("remember", "-")
    if command is None:
        return "transport_invalid", None
    try:
        completed = subprocess.run(
            command,
            input=json.dumps(turn),
            capture_output=True,
            text=True,
            timeout=CHILD_TIMEOUT_SECONDS,
            env=environment,
            cwd=str(REPOSITORY),
            check=False,
        )
    except subprocess.TimeoutExpired:
        return "timeout", None
    except OSError as error:
        return f"spawn_failed:{type(error).__name__}", None
    receipt: dict[str, object] | None = None
    try:
        parsed = (
            json.loads(completed.stdout.strip().splitlines()[-1])
            if completed.stdout.strip()
            else None
        )
        if isinstance(parsed, dict):
            receipt = parsed
    except (ValueError, IndexError):
        receipt = None
    if completed.returncode != 0:
        return "gateway_error", None
    return "delivered", receipt


def _gatewayCommand(*subcommand: str) -> list[str] | None:
    if MEMORY_OS_TRANSPORT == "ssh":
        return [
            str(SSH),
            "-i",
            str(SSH_IDENTITY),
            "-o",
            "BatchMode=yes",
            "-o",
            f"ConnectTimeout={SSH_CONNECT_TIMEOUT_SECONDS}",
            SSH_TARGET,
            *subcommand,
        ]
    if MEMORY_OS_TRANSPORT == "local":
        return [str(PYTHON), str(GATEWAY_SCRIPT), *subcommand]
    return None


def _hostReceiptStates(environment: dict[str, str]) -> dict[str, str] | None:
    """Turn key to receipt state for the host's newest receipts; None if unanswered."""
    command = _gatewayCommand(
        "status", "--newest-first", "--limit", str(STATUS_LOOKUP_LIMIT)
    )
    if command is None:
        return None
    try:
        completed = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=STATUS_LOOKUP_TIMEOUT_SECONDS,
            env=environment,
            cwd=str(REPOSITORY),
            check=False,
        )
        if completed.returncode != 0:
            return None
        listing = json.loads(completed.stdout.strip().splitlines()[-1])
        if not isinstance(listing, dict) or listing.get("status") != "ok":
            return None
        return {
            row["turnKey"]: row["status"]
            for row in listing["receipts"]
            if isinstance(row, dict)
            and isinstance(row.get("turnKey"), str)
            and isinstance(row.get("status"), str)
        }
    except (OSError, subprocess.TimeoutExpired, ValueError, LookupError, TypeError):
        # Unreachable, slow, or an answer in another shape: no answer at all.
        return None


def _heldOnHost(environment: dict[str, str]):
    """Question for ``replaySpool``: does the host already hold this turn key?

    A second capture of one exchange is refused by the host for good and the
    refusal carries no receipt, so it looks like an unreachable host and would
    block the spool for ever. The host's receipt list settles it; the list is
    read at most once for each replay, and only after a delivery failed.
    """
    states: dict[str, dict[str, str] | None] = {}

    def held(turn) -> bool:
        if "host" not in states:
            states["host"] = _hostReceiptStates(environment)
        known = states["host"]
        if known is None:
            return False
        from memoryOs.memoryGateway import turnKeyFor

        turnKey = turnKeyFor(str(turn["agentPeer"]), str(turn["turnId"]))
        return known.get(turnKey) in HELD_ON_HOST_STATES

    return held


def _accepted(receipt: dict[str, object] | None) -> bool:
    return receipt is not None and receipt.get("status") not in (None, "capture_failed")


def _spoolTurn(turn: dict[str, str]) -> None:
    try:
        spool = _openSpool()
        if spool.enqueue(turn) is None:
            return
        _log(
            "spooled",
            peer=turn["agentPeer"],
            project=turn["project"],
            pending=spool.count(),
        )
    except Exception as error:  # noqa: BLE001 - the spool must never raise into the hook
        _log("spool_failed", peer=turn["agentPeer"], error=type(error).__name__)


def _replaySpool(environment: dict[str, str]) -> None:
    try:
        spool = _openSpool()
        if spool.count() == 0:
            return
        from memoryOs.captureSpool import replaySpool

        deliver, heldElsewhere = spoolDelivery(environment)
        counts = replaySpool(
            spool, deliver, limit=SPOOL_REPLAY_LIMIT, heldElsewhere=heldElsewhere
        )
        _log("spool_replayed", **counts)
    except Exception as error:  # noqa: BLE001 - replay is best effort
        _log("spool_replay_failed", error=type(error).__name__)


def deliveryEnvironment() -> tuple[dict[str, str] | None, str | None]:
    """(scrubbed environment for one gateway run, None), or (None, the missing
    credential variable) when the local rollback transport lacks a Keychain item."""
    environment = {
        "PATH": "/usr/bin:/bin:/usr/sbin:/sbin",
        "HOME": str(Path.home()),
        "LANG": "en_US.UTF-8",
        "PYTHONPATH": str(REPOSITORY),
        "MEMORY_OS_HONCHO_CAPTURE": "1",
    }
    if MEMORY_OS_TRANSPORT == "local":
        for variable, service in _KEYCHAIN_ITEMS.items():
            secret = _keychainSecret(service)
            if secret is None:
                return None, variable
            environment[variable] = secret
    return environment, None


def spoolDelivery(environment: dict[str, str]):
    """The (deliver, heldElsewhere) pair that drains the spool through this
    hook's transport: the same destination a fresh turn reaches."""
    return (
        lambda spooled: _runGateway(dict(spooled), environment)[1],
        _heldOnHost(environment),
    )


def deliverTurn(turn: dict[str, str]) -> None:
    """Run the gateway remember command in this (already detached) process."""
    environment, missingVariable = deliveryEnvironment()
    if environment is None:
        _log("credential_missing", peer=turn["agentPeer"], variable=missingVariable)
        return
    status, receipt = _runGateway(turn, environment)
    if status == "timeout":
        _log("timeout", peer=turn["agentPeer"], project=turn["project"])
    elif status.startswith("spawn_failed"):
        _log("spawn_failed", peer=turn["agentPeer"], error=status.split(":", 1)[1])
    else:
        record = receipt or {}
        _log(
            status,
            peer=turn["agentPeer"],
            project=turn["project"],
            returncode=0 if status == "delivered" else 1,
            receiptStatus=record.get("status"),
            turnKey=record.get("turnKey"),
            hindsight=(record.get("hindsight") or {}).get("status")
            if isinstance(record.get("hindsight"), dict)
            else record.get("hindsight"),
            honcho=(record.get("honcho") or {}).get("status")
            if isinstance(record.get("honcho"), dict)
            else record.get("honcho"),
            errorCode=record.get("error"),
        )
    if _accepted(receipt):
        _replaySpool(environment)
    else:
        _spoolTurn(turn)


def _detach(turn: dict[str, str]) -> None:
    """Start a detached copy of this script that delivers the turn."""
    try:
        process = subprocess.Popen(
            [sys.executable, str(Path(__file__).resolve()), "--deliver"],
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
            close_fds=True,
        )
        assert process.stdin is not None
        process.stdin.write(json.dumps(turn).encode("utf-8"))
        process.stdin.close()
    except (OSError, ValueError, AssertionError) as error:
        _log("detach_failed", error=type(error).__name__)


def main(argv: list[str]) -> int:
    if DISABLE_FLAG.exists():
        return 0
    if "--deliver" in argv:
        try:
            turn = json.loads(sys.stdin.read())
        except ValueError:
            _log("deliver_payload_invalid")
            return 0
        if isinstance(turn, dict):
            time.sleep(0.2)
            deliverTurn(turn)
        return 0
    payload: object = None
    source = "claude-code"
    if "--codex" in argv:
        source = "codex"
        candidates = [a for a in argv if a not in {"--codex", "turn-ended"}]
        raw = candidates[-1] if candidates else ""
        try:
            payload = json.loads(raw)
        except ValueError:
            _log("payload_invalid", source=source)
            return 0
    else:
        try:
            payload = json.loads(sys.stdin.read() or "{}")
        except ValueError:
            _log("payload_invalid", source=source)
            return 0
    if not isinstance(payload, dict):
        return 0
    try:
        turn = (
            turnFromCodexNotify(payload)
            if source == "codex"
            else turnFromClaudeHook(payload)
        )
    except Exception as error:  # noqa: BLE001 - never block the agent
        _log("shape_failed", source=source, error=type(error).__name__)
        return 0
    if turn is None:
        _log("no_turn", source=source)
        return 0
    _detach(turn)
    return 0


if __name__ == "__main__":
    try:
        code = main(sys.argv[1:])
    except Exception:  # noqa: BLE001 - hooks must fail open
        code = 0
    raise SystemExit(code)
