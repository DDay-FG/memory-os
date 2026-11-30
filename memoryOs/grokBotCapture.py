"""Forward-only Grok Bot capture from local sand-client-persistence replicas.

Run ``python -m memoryOs.grokBotCapture run [--config PATH]``. Defaults are
dry-run, ``~/Library/Application Support/Grok Bot/sand-client-persistence``,
and ``~/.local/state/memoryCapture/grokBot``.

Reads base32-named ``*.transcript.replicas.<botId>.blob`` files and maps bot
names from ``*.roster.last-roster.blob``. Captures only direct human messages
(``kind == "message"``, ``role == "user"``, no ``fromAgent``, not streaming)
and visible text replies to the owner (``kind == "send-message"``,
``message.type == "text"``). Bot-to-bot traffic (``fromAgent`` / ``toAgent``),
widgets, attachments, events, and secret-request cards are excluded.
"""

from __future__ import annotations

import argparse
import base64
import binascii
import hashlib
import json
import logging
import sys
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Final, TextIO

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
_REPLICA_MARKER: Final = ".transcript.replicas."
_ROSTER_SUFFIX: Final = ".roster.last-roster"


def _escapeMarkers(text: str) -> str:
    return (
        text.replace("<pasted_content", "&lt;pasted_content")
        .replace("</pasted_content", "&lt;/pasted_content")
        .replace("<system-reminder>", "&lt;system-reminder&gt;")
    )


def decodeBlobKey(path: Path) -> str | None:
    stem = path.stem.upper()
    if not stem:
        return None
    pad = "=" * ((8 - len(stem) % 8) % 8)
    try:
        return base64.b32decode(stem + pad).decode("utf-8")
    except (binascii.Error, UnicodeDecodeError, ValueError):
        return None


def extractEntry(entry: Mapping[str, Any]) -> tuple[str, str] | None:
    """Keep direct human prompts and text replies sent to the owner."""
    if entry.get("isStreaming") is True:
        return None
    kind = entry.get("kind")
    if kind == "message":
        if entry.get("role") != "user" or entry.get("fromAgent") or entry.get("toAgent"):
            return None
        content = entry.get("content")
        if not isinstance(content, str) or not content.strip():
            return None
        text = _escapeMarkers(stripInjected(_markPasted(content))).strip()
        return ("user", text) if text else None
    if kind == "send-message":
        message = entry.get("message")
        if (
            not isinstance(message, dict)
            or message.get("type") != "text"
            or not isinstance(message.get("content"), str)
            or not message["content"].strip()
        ):
            return None
        text = _escapeMarkers(stripInjected(message["content"])).strip()
        return ("assistant", text) if text else None
    return None


def _isoToMs(value: object) -> int | None:
    if not isinstance(value, str):
        return None
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        return None
    return int(parsed.timestamp() * 1000)


def _msToIso(timestampMs: int) -> str:
    return datetime.fromtimestamp(timestampMs / 1000.0, tz=UTC).isoformat(
        timespec="milliseconds"
    )


def loadGrokBotConfig(
    path: Path | None, *, home: Path | None = None
) -> CaptureConfig:
    home = home or Path.home()
    if path is not None:
        return loadConfig(path, home=home)
    state = home / ".local/state/memoryCapture/grokBot"
    return CaptureConfig(
        home / "Library/Application Support/Grok Bot/sand-client-persistence",
        state,
        state / "outbox",
    )


def _loadRoster(blobs: Sequence[tuple[str, Path]]) -> dict[str, str]:
    roster: dict[str, str] = {}
    for key, path in blobs:
        if not key.endswith(_ROSTER_SUFFIX):
            continue
        try:
            data = json.loads(path.read_bytes())
        except (OSError, ValueError):
            continue
        rows = (
            data.get("value", {}).get("rows", [])
            if isinstance(data, dict) and isinstance(data.get("value"), dict)
            else []
        )
        for row in rows:
            if (
                isinstance(row, dict)
                and isinstance(row.get("id"), str)
                and row["id"]
                and isinstance(row.get("name"), str)
                and row["name"].strip()
            ):
                roster[row["id"]] = row["name"].strip()
    return roster


def _baselineEntries(
    entries: Sequence[Any], cutoffMs: int
) -> dict[str, Any]:
    seen = sorted(
        {
            str(e["id"])
            for e in entries
            if isinstance(e, dict) and isinstance(e.get("id"), str) and e["id"]
        }
    )
    return {
        "seenIds": seen,
        "lastTimestampMs": None,
        "captureAfterMs": cutoffMs,
    }


def _collectNewTurns(
    entries: Sequence[Any],
    cursor: Mapping[str, Any],
    botId: str,
    botName: str,
) -> tuple[list[_Turn], dict[str, Any]]:
    seen = set(cursor["seenIds"])
    captureAfterMs = int(cursor["captureAfterMs"])
    lastTsMs: int | None = cursor.get("lastTimestampMs")

    candidates: list[tuple[int, int, str, str, str]] = []
    for index, entry in enumerate(entries):
        if not isinstance(entry, dict):
            continue
        entryId = entry.get("id")
        tsMs = entry.get("timestampMs")
        if (
            not isinstance(entryId, str)
            or not entryId
            or entryId in seen
            or not isinstance(tsMs, (int, float))
            or isinstance(tsMs, bool)
        ):
            continue
        tsInt = int(tsMs)
        if tsInt < captureAfterMs:
            continue
        extracted = extractEntry(entry)
        if extracted is None:
            continue
        seq = entry.get("seq")
        orderKey = int(seq) if isinstance(seq, int) and not isinstance(seq, bool) else index
        candidates.append((tsInt, orderKey, entryId, extracted[0], extracted[1]))

    candidates.sort(key=lambda item: (item[0], item[1], item[2]))
    turns: list[_Turn] = []
    for tsInt, _order, entryId, role, rawText in candidates:
        if lastTsMs is not None and tsInt < lastTsMs:
            continue
        text, redactions = redactText(rawText)
        tsIso = _msToIso(tsInt)
        digest = hashlib.sha256(f"{botId}:{entryId}:{text}".encode()).hexdigest()
        turns.append(
            _Turn(
                entryId,
                botId,
                botName,
                role,
                tsIso,
                text,
                redactions,
                _LineMark(0, len(text.encode()), digest),
            )
        )
        seen.add(entryId)
        lastTsMs = tsInt

    return turns, {
        "seenIds": sorted(seen),
        "lastTimestampMs": lastTsMs,
        "captureAfterMs": captureAfterMs,
    }


def _payloads(
    turns: Sequence[_Turn], machine: str, maxBytes: int
) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    for batch in _batches(list(turns), maxBytes):
        botId = batch[0].sessionId
        botName = batch[0].cwd or "grok-bot"
        result.append(
            {
                "sessionId": botId,
                "documentId": f"{botId}:{batch[0].turnId}",
                "tags": [
                    "client:grok-bot",
                    f"machine:{_tagValue(machine)}",
                    f"project:{_tagValue(botName)}",
                    f"session:{_tagValue(botId)}",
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
    """Run one forward-only Grok Bot capture pass."""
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
        "payloadsSent": 0,
        "turnsSent": 0,
        "turnsRedacted": 0,
        "failures": 0,
    }
    with _runLock(config.stateDirectory):
        state = _readJson(statePath)
        firstRun = state is None
        if state is None:
            state = {"version": 1, "initializedAt": now(), "bots": {}}
        initializedAtMs = _isoToMs(state.get("initializedAt"))
        if (
            state.get("version") != 1
            or not isinstance(state.get("bots"), dict)
            or initializedAtMs is None
        ):
            raise ValueError("invalid Grok Bot cursor state")
        _writeJson(statePath, state)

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

        decoded: list[tuple[str, Path]] = []
        if config.projectsRoot.is_dir():
            for blob in sorted(config.projectsRoot.glob("*.blob")):
                if blob.is_symlink():
                    continue
                key = decodeBlobKey(blob)
                if key is not None:
                    decoded.append((key, blob))

        roster = _loadRoster(decoded)
        replicas = [
            (key.split(_REPLICA_MARKER, 1)[1], path)
            for key, path in decoded
            if _REPLICA_MARKER in key
        ]
        if not replicas:
            counts["failures"] += 1

        for botId, path in replicas:
            counts["filesScanned"] += 1
            try:
                data = json.loads(path.read_bytes())
                value = data.get("value") if isinstance(data, dict) else None
                entries = value.get("entries") if isinstance(value, dict) else None
                if not isinstance(entries, list):
                    raise ValueError("missing entries list in Grok Bot replica")
                persistedAt = value.get("persistedAt")
                persistedMs = (
                    int(persistedAt)
                    if isinstance(persistedAt, (int, float))
                    and not isinstance(persistedAt, bool)
                    else int(path.stat().st_mtime * 1000)
                )
                botName = roster.get(botId, botId)
                cursor = state["bots"].get(botId)
                if cursor is None:
                    if firstRun or persistedMs <= initializedAtMs:
                        nowMs = _isoToMs(now()) or initializedAtMs
                        state["bots"][botId] = _baselineEntries(entries, nowMs)
                        counts["filesBaselined"] += 1
                        _writeJson(statePath, state)
                        continue
                    cursor = {
                        "seenIds": [],
                        "lastTimestampMs": None,
                        "captureAfterMs": initializedAtMs,
                    }
                    state["bots"][botId] = cursor
                drain(cursor)
                turns, final = _collectNewTurns(entries, cursor, botId, botName)
                if any(len(t.text.encode()) > maxPayloadBytes for t in turns):
                    raise ValueError("a turn exceeds the payload byte cap")
                counts["turnsRedacted"] += sum(bool(t.redactions) for t in turns)
                if turns:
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
                _LOGGER.error("Grok Bot capture failed (%s)", type(error).__name__)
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
        config = loadGrokBotConfig(args.config)
        result = (
            runCapture(config, allowGlobal=args.allow_global)
            if args.command == "run"
            else _readJson(config.stateDirectory / f"heartbeat-{config.sender}.json")
            or {}
        )
    except (OSError, ValueError, TypeError, KeyError, CaptureBusyError) as error:
        _LOGGER.error("Grok Bot capture failed (%s)", type(error).__name__)
        return 1
    json.dump(result, stdout or sys.stdout, sort_keys=True)
    (stdout or sys.stdout).write("\n")
    return 1 if result.get("failures") else 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    raise SystemExit(main())
