"""Forward-only Grok CLI capture from ~/.grok/sessions/*/*/updates.jsonl.

Run ``python -m memoryOs.grokCapture run [--config PATH]``. Defaults are
dry-run, ``~/.grok/sessions``, and ``~/.local/state/memoryCapture/grok``.

Only ``session/update`` ``user_message_chunk`` and ``agent_message_chunk``
text entries from root sessions (never ``subagents/``) are captured.
Thoughts, tool calls, tool updates, hook executions, and system prompts are
excluded. Reuses ``timerCapture`` redaction, batching, locking, and senders.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import sys
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, TextIO
from urllib.parse import unquote

from .timerCapture import (
    MAX_PAYLOAD_BYTES,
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
    loadConfig,
    machineName,
    redactText,
    stripInjected,
)

_LOGGER = logging.getLogger(__name__)


def _escapeMarkers(text: str) -> str:
    return (
        text.replace("<pasted_content", "&lt;pasted_content")
        .replace("</pasted_content", "&lt;/pasted_content")
        .replace("<system-reminder>", "&lt;system-reminder&gt;")
    )


def extractTurn(record: Mapping[str, Any]) -> tuple[str, str] | None:
    """Keep only user and visible agent text message chunks."""
    if record.get("method") != "session/update":
        return None
    params = record.get("params")
    if not isinstance(params, dict):
        return None
    update = params.get("update")
    if not isinstance(update, dict):
        return None
    kind = update.get("sessionUpdate")
    if kind not in {"user_message_chunk", "agent_message_chunk"}:
        return None
    content = update.get("content")
    if (
        not isinstance(content, dict)
        or content.get("type") != "text"
        or not isinstance(content.get("text"), str)
        or not content["text"].strip()
    ):
        return None
    rawText = content["text"]
    if kind == "user_message_chunk":
        text = _escapeMarkers(stripInjected(_markPasted(rawText))).strip()
        return ("user", text) if text else None
    text = _escapeMarkers(stripInjected(rawText)).strip()
    return ("assistant", text) if text else None


def _time(value: object) -> datetime | None:
    if not isinstance(value, str):
        return None
    try:
        parsed = datetime.fromisoformat(value)
        return parsed if parsed.tzinfo is not None else None
    except ValueError:
        return None


def _recordTimestamp(record: Mapping[str, Any]) -> tuple[str, datetime] | None:
    tsUs = record.get("timestamp_us")
    if isinstance(tsUs, int) and not isinstance(tsUs, bool) and tsUs > 0:
        dt = datetime.fromtimestamp(tsUs / 1_000_000, tz=UTC)
        return dt.isoformat(timespec="microseconds"), dt
    ts = record.get("timestamp")
    if isinstance(ts, (int, float)) and not isinstance(ts, bool) and ts > 0:
        dt = datetime.fromtimestamp(ts, tz=UTC)
        return dt.isoformat(timespec="seconds"), dt
    return None


def loadGrokConfig(path: Path | None, *, home: Path | None = None) -> CaptureConfig:
    home = home or Path.home()
    if path is not None:
        return loadConfig(path, home=home)
    state = home / ".local/state/memoryCapture/grok"
    return CaptureConfig(home / ".grok/sessions", state, state / "outbox")


def _sessionMeta(updatesPath: Path) -> tuple[str, str, datetime]:
    """Return (sessionId, cwd, createdAt) from sibling summary.json or path."""
    sessionDir = updatesPath.parent
    sessionId = sessionDir.name
    cwd = unquote(sessionDir.parent.name)
    createdAt: datetime | None = None
    summaryPath = sessionDir / "summary.json"
    if summaryPath.is_file() and not summaryPath.is_symlink():
        try:
            data = json.loads(summaryPath.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                info = data.get("info")
                if isinstance(info, dict):
                    if isinstance(info.get("id"), str) and info["id"]:
                        sessionId = info["id"]
                    if isinstance(info.get("cwd"), str) and info["cwd"]:
                        cwd = info["cwd"]
                createdAt = _time(data.get("created_at"))
        except (OSError, ValueError):
            pass
    if createdAt is None:
        createdAt = datetime.fromtimestamp(updatesPath.stat().st_mtime, tz=UTC)
    return sessionId, cwd, createdAt


def _mark(path: Path, offset: int) -> dict[str, Any]:
    with path.open("rb") as handle:
        handle.seek(max(0, offset - 4096))
        anchor = handle.read(min(offset, 4096))
    stat = path.stat()
    return {
        "offset": offset,
        "anchor": hashlib.sha256(anchor).hexdigest(),
        "device": stat.st_dev,
        "inode": stat.st_ino,
    }


def _baseline(path: Path, cwd: str, cutoff: str) -> dict[str, Any]:
    size = path.stat().st_size
    with path.open("rb") as handle:
        handle.seek(max(0, size - 1))
        partial = size > 0 and handle.read(1) != b"\n"
    return {
        **_mark(path, size),
        "skipPartial": partial,
        "cwd": cwd,
        "sentIds": [],
        "lastTimestamp": None,
        "captureAfter": cutoff,
    }


def _matches(path: Path, cursor: Mapping[str, Any]) -> bool:
    offset = cursor["offset"]
    return path.stat().st_size >= offset and _mark(path, offset) == {
        key: cursor[key] for key in ("offset", "anchor", "device", "inode")
    }


def _readNew(
    path: Path, cursor: Mapping[str, Any], sessionId: str, cwd: str
) -> tuple[list[_Turn], dict[str, Any]]:
    position = cursor["offset"]
    lastTimestamp = cursor["lastTimestamp"]
    seen = set(cursor["sentIds"])
    turns: list[_Turn] = []
    skipPartial = cursor["skipPartial"]
    captureAfter = _time(cursor["captureAfter"])
    assert captureAfter is not None
    with path.open("rb") as handle:
        handle.seek(position)
        for raw in handle:
            if not raw.endswith(b"\n"):
                break
            lineStart = position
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
            extracted = extractTurn(record)
            if extracted is None:
                continue
            tsPair = _recordTimestamp(record)
            if tsPair is None:
                continue
            timestamp, parsed = tsPair
            turnId = f"o{lineStart}"
            if (
                turnId in seen
                or parsed < captureAfter
                or (lastTimestamp and parsed < _time(lastTimestamp))  # type: ignore[operator]
            ):
                continue
            text, redactions = redactText(extracted[1])
            turns.append(
                _Turn(
                    turnId,
                    sessionId,
                    cwd,
                    extracted[0],
                    timestamp,
                    text,
                    redactions,
                    _LineMark(position, len(raw), hashlib.sha256(raw).hexdigest()),
                )
            )
            seen.add(turnId)
            lastTimestamp = timestamp
    return turns, {
        **_mark(path, position),
        "skipPartial": skipPartial,
        "cwd": cwd,
        "sentIds": sorted(seen),
        "lastTimestamp": lastTimestamp,
        "captureAfter": cursor["captureAfter"],
    }


def _projectForCwd(cwd: str) -> str:
    path = Path(cwd)
    if path == Path.home():
        return "global"
    return _tagValue(path.name or "global")


def _payloads(
    turns: Sequence[_Turn], machine: str, maxBytes: int
) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    for batch in _batches(list(turns), maxBytes):
        sessionId = batch[0].sessionId
        project = _projectForCwd(batch[0].cwd)
        result.append(
            {
                "sessionId": sessionId,
                "documentId": f"{sessionId}:{batch[0].turnId}",
                "tags": [
                    "client:grok",
                    f"machine:{_tagValue(machine)}",
                    f"project:{project}",
                    f"session:{_tagValue(sessionId)}",
                ],
                "turns": [
                    {"role": t.role, "timestamp": t.timestamp, "text": t.text}
                    for t in batch
                ],
            }
        )
    return result


def runCapture(
    config: CaptureConfig,
    *,
    sender: Sender | None = None,
    hostname: str | None = None,
    maxPayloadBytes: int = MAX_PAYLOAD_BYTES,
    now: Callable[[], str] = _utcNow,
    allowGlobal: bool = False,
) -> dict[str, Any]:
    """Run one forward-only Grok CLI capture pass."""
    if (
        config.sender == "hindsight"
        and config.hindsightBankId == "global"
        and not allowGlobal
    ):
        raise ValueError("global requires the last owner word and --allow-global")
    if not 0 < maxPayloadBytes <= MAX_PAYLOAD_BYTES:
        raise ValueError("invalid payload byte cap")
    sender = sender if sender is not None else _senderFor(config)
    config.stateDirectory.mkdir(mode=0o700, parents=True, exist_ok=True)
    statePath = config.stateDirectory / f"cursors-{config.sender}.json"
    heartbeatPath = config.stateDirectory / f"heartbeat-{config.sender}.json"
    counts = {
        "filesScanned": 0,
        "filesBaselined": 0,
        "subagentFilesSkipped": 0,
        "payloadsSent": 0,
        "turnsSent": 0,
        "turnsRedacted": 0,
        "failures": 0,
    }
    with _runLock(config.stateDirectory):
        state = _readJson(statePath)
        firstRun = state is None
        if state is None:
            state = {"version": 1, "initializedAt": now(), "files": {}}
        if (
            state.get("version") != 1
            or not isinstance(state.get("files"), dict)
            or _time(state.get("initializedAt")) is None
        ):
            raise ValueError("invalid Grok cursor state")
        _writeJson(statePath, state)
        initializedAt = _time(state["initializedAt"])
        assert initializedAt is not None

        def drain(cursor: dict[str, Any]) -> None:
            pending = cursor.get("pending")
            if pending is None:
                return
            while pending["next"] < len(pending["payloads"]):
                payload = pending["payloads"][pending["next"]]
                sender.send(payload)
                pending["next"] += 1
                _writeJson(statePath, state)
                counts["payloadsSent"] += 1
                counts["turnsSent"] += len(payload["turns"])
            final = pending["cursor"]
            cursor.clear()
            cursor.update(final)
            _writeJson(statePath, state)

        paths = (
            sorted(config.projectsRoot.rglob("updates.jsonl"))
            if config.projectsRoot.is_dir()
            else []
        )
        rootPaths = []
        for candidate in paths:
            if candidate.is_symlink():
                continue
            relParts = candidate.relative_to(config.projectsRoot).parts
            if "subagents" in relParts:
                counts["subagentFilesSkipped"] += 1
                continue
            if len(relParts) != 3:
                continue
            rootPaths.append(candidate)

        if not rootPaths:
            counts["failures"] += 1

        for path in rootPaths:
            counts["filesScanned"] += 1
            try:
                sessionId, cwd, createdAt = _sessionMeta(path)
                key = str(path.resolve())
                cursor = state["files"].get(key)
                if cursor is None:
                    if firstRun or createdAt <= initializedAt:
                        state["files"][key] = _baseline(path, cwd, now())
                        counts["filesBaselined"] += 1
                        _writeJson(statePath, state)
                        continue
                    cursor = {
                        **_mark(path, 0),
                        "skipPartial": False,
                        "cwd": cwd,
                        "sentIds": [],
                        "lastTimestamp": None,
                        "captureAfter": state["initializedAt"],
                    }
                    state["files"][key] = cursor
                drain(cursor)
                if not _matches(path, cursor):
                    state["files"][key] = _baseline(path, cwd, now())
                    counts["filesBaselined"] += 1
                    _writeJson(statePath, state)
                    continue
                turns, final = _readNew(path, cursor, sessionId, cwd)
                if any(len(t.text.encode()) > maxPayloadBytes for t in turns):
                    raise ValueError("a turn exceeds the payload byte cap")
                counts["turnsRedacted"] += sum(bool(t.redactions) for t in turns)
                cursor["pending"] = {
                    "payloads": _payloads(
                        turns, hostname or machineName(), maxPayloadBytes
                    ),
                    "next": 0,
                    "cursor": final,
                }
                _writeJson(statePath, state)
                drain(cursor)
            except (OSError, ValueError, TypeError, SendError) as error:
                _LOGGER.error("Grok capture failed (%s)", type(error).__name__)
                counts["failures"] += 1

        previous = _readJson(heartbeatPath) or {}
        ranAt = now()
        heartbeat = {
            **counts,
            "lastRunAt": ranAt,
            "lastSuccessAt": (
                ranAt if not counts["failures"] else previous.get("lastSuccessAt")
            ),
            "lastTurnSentAt": (
                ranAt if counts["turnsSent"] else previous.get("lastTurnSentAt")
            ),
        }
        _writeJson(heartbeatPath, heartbeat)
        return heartbeat


def main(argv: Sequence[str] | None = None, *, stdout: TextIO | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("command", choices=["run", "status"])
    parser.add_argument("--config", type=Path)
    parser.add_argument("--allow-global", action="store_true")
    args = parser.parse_args(argv)
    try:
        config = loadGrokConfig(args.config)
        result = (
            runCapture(config, allowGlobal=args.allow_global)
            if args.command == "run"
            else _readJson(config.stateDirectory / f"heartbeat-{config.sender}.json")
            or {}
        )
    except (OSError, ValueError, TypeError, KeyError, CaptureBusyError) as error:
        _LOGGER.error("Grok capture failed (%s)", type(error).__name__)
        return 1
    json.dump(result, stdout or sys.stdout, sort_keys=True)
    (stdout or sys.stdout).write("\n")
    return 1 if result.get("failures") else 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    raise SystemExit(main())
