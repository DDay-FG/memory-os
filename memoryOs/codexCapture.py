"""Forward-only Codex 0.169 capture, using completed UI message events.

Run ``python -m memoryOs.codexCapture run [--config PATH]``. Defaults are
dry-run, ~/.codex/sessions, and ~/.local/state/memoryCapture/codex. Explicit
configs use timerCapture's TOML keys (projectsRoot means the sessions root).
Never read the Claude config implicitly. Each sender starts independently
at EOF on its first run; a later-discovered old file is also baselined.

Only event_msg/item_completed UserMessage and AgentMessage are captured.
response_item is deliberately ignored: it duplicates UI messages and holds
injected context. These shapes and paste byte ranges were checked against
0.169.0 on the rig and the rust-v0.169.0 upstream protocol/TUI source.
Large pastes have TextElement ranges. Short pastes have no reliable marker;
valid unmarked submissions pass through as typed text. Only malformed paste
metadata causes an uncertain-provenance warning.

Rewritten files are baselined again, never replayed. Pending redacted payloads
are saved before sending so retries retain identical document IDs and text.
No project directories are opened. The state, lock, and heartbeat are separate
from Claude capture. Global sending requires the explicit --allow-global gate.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import sys
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime
from itertools import groupby
from pathlib import Path
from typing import Any, BinaryIO, TextIO

from .timerCapture import (
    HEADLESS_NOTE,
    MAX_PAYLOAD_BYTES,
    PASTED_LABEL,
    PROGRAM_NOTE,
    CaptureBusyError,
    CaptureConfig,
    Sender,
    SendError,
    _batches,
    _LineMark,
    _markPasted,
    _readJson,
    _runLock,
    _senderFor,
    _tagValue,
    _Turn,
    _utcNow,
    _writeJson,
    labelSource,
    loadConfig,
    machineName,
    programRole,
    redactTurn,
    stripInjected,
)

_LOGGER = logging.getLogger(__name__)
UNMARKED_LABEL = (
    "[User-submitted text. Paste provenance unavailable: this may contain words"
    " copied from another source. Do not attribute embedded claims to the user"
    " without confirmation.]"
)


def _quoted(text: str, label: str) -> str:
    return label + "\n" + "\n".join(
        "> " + line if line.strip() else line for line in text.split("\n")
    )


def _userText(block: Mapping[str, Any]) -> str:
    text = block["text"]
    raw = text.encode("utf-8")
    ranges = []
    elements = block.get("text_elements", [])
    if not isinstance(elements, list):
        return _quoted(text, UNMARKED_LABEL)
    for element in elements:
        if not isinstance(element, dict):
            return _quoted(text, UNMARKED_LABEL)
        if not str(element.get("placeholder", "")).startswith("[Pasted Content "):
            continue
        span = element.get("byte_range", {})
        if not isinstance(span, dict):
            return _quoted(text, UNMARKED_LABEL)
        start, end = span.get("start"), span.get("end")
        if type(start) is not int or type(end) is not int or not 0 <= start < end <= len(raw):
            return _quoted(text, UNMARKED_LABEL)
        ranges.append((start, end))
    if not ranges:
        # Also accept explicit Claude-style paste wrappers from cross-client text.
        return _markPasted(text)
    pieces, position = [], 0
    try:
        for start, end in sorted(ranges):
            if start < position:
                return _quoted(text, UNMARKED_LABEL)
            pieces.extend([raw[position:start].decode(), "\n",
                           _quoted(raw[start:end].decode(), PASTED_LABEL), "\n"])
            position = end
        pieces.append(raw[position:].decode())
    except UnicodeDecodeError:
        return _quoted(text, UNMARKED_LABEL)
    return "".join(pieces)


def isExec(metadata: Mapping[str, Any]) -> bool:
    originator = metadata.get("originator")
    return (metadata.get("source") == "exec" or
            bool(originator) and originator not in ("codex-tui", "Codex Desktop", "codex_work_desktop"))


def extractTurn(record: Mapping[str, Any], *, headless: bool = False) -> tuple[str, str] | None:
    """Keep only completed user submissions and visible assistant messages."""
    payload = record.get("payload")
    if (record.get("type") != "event_msg" or not isinstance(payload, dict)
            or payload.get("type") != "item_completed"):
        return None
    item = payload.get("item")
    if not isinstance(item, dict):
        return None
    kind = item.get("type")
    if kind not in {"UserMessage", "AgentMessage"}:
        return None
    if kind == "AgentMessage" and item.get("phase") not in {None, "commentary", "final_answer"}:
        return None
    content = item.get("content")
    if not isinstance(content, list):
        return None
    user = kind == "UserMessage"
    parts = []
    for block in content:
        if (not isinstance(block, dict) or block.get("type") != ("text" if user else "Text")
                or not isinstance(block.get("text"), str) or not block["text"].strip()):
            continue
        if not stripInjected(block["text"]):
            continue
        # Strip wrappers after range expansion so UTF-8 offsets remain correct.
        text = stripInjected(_userText(block) if user else block["text"])
        # Unmatched wrappers may also occur in examples of the transcript format.
        # Keep the text, but never emit raw control markers in a capture payload.
        text = (text.replace("<pasted_content", "&lt;pasted_content")
                .replace("</pasted_content", "&lt;/pasted_content")
                .replace("<system-reminder>", "&lt;system-reminder&gt;"))
        if text:
            parts.append(text)
    if not parts:
        return None
    text = "\n".join(parts)
    if user and headless:
        original = "\n".join(block["text"] for block in content if isinstance(block, dict)
                             and block.get("type") == "text" and isinstance(block.get("text"), str))
        return programRole(stripInjected(original)), text
    return ("user" if user else "assistant", text)


def _time(value: object) -> datetime | None:
    if not isinstance(value, str):
        return None
    try:
        parsed = datetime.fromisoformat(value)
        return parsed if parsed.tzinfo is not None else None
    except ValueError:
        return None


def loadCodexConfig(path: Path | None, *, home: Path | None = None) -> CaptureConfig:
    home = home or Path.home()
    if path is not None:
        return loadConfig(path, home=home)
    state = home / ".local/state/memoryCapture/codex"
    return CaptureConfig(home / ".codex/sessions", state, state / "outbox")


def _metadata(path: Path) -> dict[str, Any]:
    with path.open("rb") as handle:
        return _parseMetadata(handle.readline())


def _parseMetadata(line: bytes) -> dict[str, Any]:
    record = json.loads(line)
    data = record.get("payload") if isinstance(record, dict) else None
    if (not isinstance(record, dict) or record.get("type") != "session_meta" or not isinstance(data, dict)
            or not isinstance(data.get("id"), str) or not data["id"]
            or not isinstance(data.get("cwd"), str) or not data["cwd"]
            or _time(data.get("timestamp")) is None):
        raise ValueError("invalid Codex session metadata")
    return data


def _mark(path: Path, offset: int) -> dict[str, Any]:
    with path.open("rb") as handle:
        handle.seek(max(0, offset - 4096))
        anchor = handle.read(min(offset, 4096))
    stat = path.stat()
    return {"offset": offset, "anchor": hashlib.sha256(anchor).hexdigest(),
            "device": stat.st_dev, "inode": stat.st_ino}


def _baseline(path: Path, metadata: Mapping[str, Any], cutoff: str) -> dict[str, Any]:
    size = path.stat().st_size
    with path.open("rb") as handle:
        handle.seek(max(0, size - 1))
        partial = size > 0 and handle.read(1) != b"\n"
    return {**_mark(path, size), "skipPartial": partial, "cwd": metadata["cwd"],
            "sentIds": [], "lastTimestamp": None, "captureAfter": cutoff}


def _matches(path: Path, cursor: Mapping[str, Any]) -> bool:
    offset = cursor["offset"]
    return path.stat().st_size >= offset and _mark(path, offset) == {
        key: cursor[key] for key in ("offset", "anchor", "device", "inode")
    }


def _readRecords(handle: BinaryIO, cursor: Mapping[str, Any], sessionId: str,
                 *, headless: bool) -> tuple[list[_Turn], dict[str, Any]]:
    position = cursor["offset"]
    cwd, lastTimestamp = cursor["cwd"], cursor["lastTimestamp"]
    seen = set(cursor["sentIds"])
    turns = []
    skipPartial = cursor["skipPartial"]
    for raw in handle:
        if not raw.endswith(b"\n"):
            break
        position += len(raw)
        if skipPartial:
            skipPartial = False
            continue
        try:
            record = json.loads(raw)
        except ValueError:
            continue
        if not isinstance(record, dict):
            continue
        payload = record.get("payload")
        if record.get("type") == "turn_context" and isinstance(payload, dict):
            if isinstance(payload.get("cwd"), str) and payload["cwd"]:
                cwd = payload["cwd"]
            continue
        extracted = extractTurn(record, headless=headless)
        if extracted is None:
            continue
        itemId = payload["item"].get("id")
        timestamp = record.get("timestamp")
        parsed = _time(timestamp)
        started = payload.get("started_at_ms")
        if isinstance(started, (int, float)) and started / 1000 < _time(cursor["captureAfter"]).timestamp():
            continue
        if (not isinstance(itemId, str) or not itemId or itemId in seen or parsed is None
                or parsed < _time(cursor["captureAfter"])
                or (lastTimestamp and parsed < _time(lastTimestamp))):
            continue
        text, redactions = redactTurn(*extracted)
        turns.append(_Turn(itemId, sessionId, cwd, extracted[0], timestamp, text,
                           redactions, _LineMark(position, len(raw), hashlib.sha256(raw).hexdigest())))
        seen.add(itemId)
        lastTimestamp = timestamp
    return turns, {"offset": position, "skipPartial": skipPartial,
                   "cwd": cwd, "sentIds": sorted(seen), "lastTimestamp": lastTimestamp,
                   "captureAfter": cursor["captureAfter"]}


def _readNew(path: Path, cursor: Mapping[str, Any], sessionId: str, *, headless: bool = False) -> tuple[list[_Turn], dict[str, Any]]:
    with path.open("rb") as handle:
        handle.seek(cursor["offset"])
        turns, final = _readRecords(handle, cursor, sessionId, headless=headless)
    return turns, {**final, **_mark(path, final["offset"])}


def _payloads(turns: Sequence[_Turn], machine: str, maxBytes: int) -> list[dict[str, Any]]:
    result = []
    for cwd, sameProject in groupby(turns, key=lambda t: t.cwd):
        for batch in _batches(list(sameProject), maxBytes):
            sessionId = batch[0].sessionId
            result.append({"sessionId": sessionId, "documentId": f"{sessionId}:{batch[0].turnId}",
                "tags": ["client:codex", f"machine:{_tagValue(machine)}",
                         f"project:{_tagValue(Path(cwd).name or 'global')}", f"session:{_tagValue(sessionId)}"],
                "turns": [{"role": t.role, "timestamp": t.timestamp, "text": t.text} for t in batch]})
    return result


def runCapture(
    config: CaptureConfig, *, sender: Sender | None = None, hostname: str | None = None,
    maxPayloadBytes: int = MAX_PAYLOAD_BYTES, now: Callable[[], str] = _utcNow,
    allowGlobal: bool = False,
) -> dict[str, Any]:
    """Run one forward-only pass. No timer installation or implicit live sender."""
    if config.sender == "hindsight" and config.hindsightBankId == "global" and not allowGlobal:
        raise ValueError("global requires the last owner word and --allow-global")
    if not 0 < maxPayloadBytes <= MAX_PAYLOAD_BYTES:
        raise ValueError("invalid payload byte cap")
    sender = sender if sender is not None else _senderFor(config)
    config.stateDirectory.mkdir(mode=0o700, parents=True, exist_ok=True)
    statePath = config.stateDirectory / f"cursors-{config.sender}.json"
    heartbeatPath = config.stateDirectory / f"heartbeat-{config.sender}.json"
    counts = {"filesScanned": 0, "filesBaselined": 0, "subagentFilesSkipped": 0,
                  "payloadsSent": 0, "turnsSent": 0, "turnsRedacted": 0, "failures": 0}
    with _runLock(config.stateDirectory):
        state = _readJson(statePath)
        firstRun = state is None
        if state is None:
            state = {"version": 1, "initializedAt": now(), "files": {}}
        if (state.get("version") != 1 or not isinstance(state.get("files"), dict)
                or _time(state.get("initializedAt")) is None):
            raise ValueError("invalid Codex cursor state")
        # Persist initialization even when discovery finds no files.
        _writeJson(statePath, state)

        def drain(cursor: dict[str, Any], headless: bool) -> None:
            pending = cursor.get("pending")
            if pending is None:
                return
            while pending["next"] < len(pending["payloads"]):
                payload = pending["payloads"][pending["next"]]
                # Pending payloads saved by an older reader can still say "user".
                if headless:
                    for turn in payload["turns"]:
                        if turn["role"] == "user":
                            turn["role"] = programRole(turn["text"])
                            turn["text"] = labelSource(turn["role"], turn["text"])
                        elif turn["role"] == "headlessPrompt" and turn["text"].startswith(PROGRAM_NOTE + "\n"):
                            turn["text"] = HEADLESS_NOTE + turn["text"][len(PROGRAM_NOTE):]
                sender.send(payload)
                pending["next"] += 1
                _writeJson(statePath, state)
                counts["payloadsSent"] += 1
                counts["turnsSent"] += len(payload["turns"])
            final = pending["cursor"]
            cursor.clear()
            cursor.update(final)
            _writeJson(statePath, state)

        paths = sorted(config.projectsRoot.rglob("rollout-*.jsonl")) if config.projectsRoot.is_dir() else []
        if not paths:
            counts["failures"] += 1
        for path in paths:
            if path.is_symlink():
                continue
            counts["filesScanned"] += 1
            try:
                metadata = _metadata(path)
                source = metadata.get("source")
                if source == "subagent" or (isinstance(source, dict) and "subagent" in source):
                    counts["subagentFilesSkipped"] += 1
                    continue
                key = str(path.resolve())
                cursor = state["files"].get(key)
                if cursor is None:
                    if firstRun or _time(metadata["timestamp"]) <= _time(state["initializedAt"]):
                        state["files"][key] = _baseline(path, metadata, now())
                        counts["filesBaselined"] += 1
                        _writeJson(statePath, state)
                        continue
                    cursor = {**_mark(path, 0), "skipPartial": False, "cwd": metadata["cwd"],
                              "sentIds": [], "lastTimestamp": None, "captureAfter": state["initializedAt"]}
                    state["files"][key] = cursor
                drain(cursor, isExec(metadata))
                if not _matches(path, cursor):
                    state["files"][key] = _baseline(path, metadata, now())
                    counts["filesBaselined"] += 1
                    _writeJson(statePath, state)
                    continue
                turns, final = _readNew(path, cursor, metadata["id"], headless=isExec(metadata))
                if any(len(t.text.encode()) > maxPayloadBytes for t in turns):
                    raise ValueError("a turn exceeds the payload byte cap")
                counts["turnsRedacted"] += sum(bool(t.redactions) for t in turns)
                cursor["pending"] = {"payloads": _payloads(turns, hostname or machineName(), maxPayloadBytes),
                                     "next": 0, "cursor": final}
                _writeJson(statePath, state)
                drain(cursor, isExec(metadata))
            except (OSError, ValueError, TypeError, SendError) as error:
                _LOGGER.error("Codex capture failed (%s)", type(error).__name__)
                counts["failures"] += 1
        previous = _readJson(heartbeatPath) or {}
        ranAt = now()
        heartbeat = {**counts, "lastRunAt": ranAt,
                     "lastSuccessAt": ranAt if not counts["failures"] else previous.get("lastSuccessAt"),
                     "lastTurnSentAt": ranAt if counts["turnsSent"] else previous.get("lastTurnSentAt")}
        _writeJson(heartbeatPath, heartbeat)
        return heartbeat


def main(argv: Sequence[str] | None = None, *, stdout: TextIO | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("command", choices=["run", "status"])
    parser.add_argument("--config", type=Path)
    parser.add_argument("--allow-global", action="store_true")
    args = parser.parse_args(argv)
    try:
        config = loadCodexConfig(args.config)
        result = (runCapture(config, allowGlobal=args.allow_global) if args.command == "run"
                  else _readJson(config.stateDirectory / f"heartbeat-{config.sender}.json") or {})
    except (OSError, ValueError, TypeError, KeyError, CaptureBusyError) as error:
        _LOGGER.error("Codex capture failed (%s)", type(error).__name__)
        return 1
    json.dump(result, stdout or sys.stdout, sort_keys=True)
    (stdout or sys.stdout).write("\n")
    return 1 if result.get("failures") else 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    raise SystemExit(main())
