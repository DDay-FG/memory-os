"""Forward-only Antigravity capture (CLI, Desktop 2.0, and IDE).

Run ``python -m memoryOs.antigravityCapture run [--config PATH]``. Defaults are
dry-run, ``~/.gemini``, and ``~/.local/state/memoryCapture/antigravity``.

Reads ``<surface>/brain/<conversationId>/.system_generated/logs/transcript_full.jsonl``
across ``antigravity-cli``, ``antigravity``, and ``antigravity-ide`` surfaces.
Subagent conversations (marked in ``conversation_summaries.db`` with a parent or
``nesting_depth > 0``, or containing no ``USER_EXPLICIT`` prompt) are skipped.
Only explicit human requests (stripped of injected metadata wrappers) and
visible ``PLANNER_RESPONSE`` ``content`` text are captured; thinking traces,
tool calls, tool outputs, and system messages are dropped.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import re
import sqlite3
import sys
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Final, TextIO
from urllib.parse import unquote, urlsplit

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
_SURFACES: Final = ("antigravity-cli", "antigravity", "antigravity-ide")
_USER_REQUEST_RE: Final = re.compile(
    r"<USER_REQUEST>\s*(.*?)\s*</USER_REQUEST>", re.DOTALL
)
_WRAPPER_TAGS_RE: Final = re.compile(
    r"<(ADDITIONAL_METADATA|USER_SETTINGS_CHANGE|SYSTEM_MESSAGE)>.*?</\1>",
    re.DOTALL,
)


def _escapeMarkers(text: str) -> str:
    return (
        text.replace("<pasted_content", "&lt;pasted_content")
        .replace("</pasted_content", "&lt;/pasted_content")
        .replace("<system-reminder>", "&lt;system-reminder&gt;")
    )


def _cleanUserContent(raw: str) -> str:
    blocks = [m.strip() for m in _USER_REQUEST_RE.findall(raw) if m.strip()]
    body = "\n\n".join(blocks) if blocks else _WRAPPER_TAGS_RE.sub("", raw).strip()
    if not body:
        return ""
    body = _markPasted(body)
    body = stripInjected(body)
    return _escapeMarkers(body).strip()


def extractTurn(record: Mapping[str, Any]) -> tuple[str, str] | None:
    """Keep only explicit human prompts and visible planner replies."""
    if record.get("status") != "DONE":
        return None
    kind = record.get("type")
    if kind == "USER_INPUT":
        if record.get("source") != "USER_EXPLICIT":
            return None
        content = record.get("content")
        if not isinstance(content, str) or not content.strip():
            return None
        text = _cleanUserContent(content)
        return ("user", text) if text else None
    if kind == "PLANNER_RESPONSE":
        content = record.get("content")
        if not isinstance(content, str) or not content.strip():
            return None
        text = _escapeMarkers(stripInjected(content)).strip()
        return ("assistant", text) if text else None
    return None


def _time(value: object) -> datetime | None:
    if not isinstance(value, str):
        return None
    try:
        parsed = datetime.fromisoformat(value)
        return parsed if parsed.tzinfo is not None else None
    except ValueError:
        return None


def loadAntigravityConfig(
    path: Path | None, *, home: Path | None = None
) -> CaptureConfig:
    home = home or Path.home()
    if path is not None:
        return loadConfig(path, home=home)
    state = home / ".local/state/memoryCapture/antigravity"
    return CaptureConfig(home / ".gemini", state, state / "outbox")


def _surfaceRoots(projectsRoot: Path) -> list[Path]:
    if not projectsRoot.is_dir():
        return []
    roots = [
        projectsRoot / name
        for name in _SURFACES
        if (projectsRoot / name / "brain").is_dir()
    ]
    if (projectsRoot / "brain").is_dir():
        roots.append(projectsRoot)
    return roots


def _loadSurfaceMeta(surface: Path) -> tuple[set[str], dict[str, str]]:
    """Return (subagentIds, projectByConvId) from conversation_summaries.db."""
    subagentIds: set[str] = set()
    projects: dict[str, str] = {}
    dbPath = surface / "conversation_summaries.db"
    if not dbPath.is_file() or dbPath.is_symlink():
        return subagentIds, projects
    conn: sqlite3.Connection | None = None
    try:
        conn = sqlite3.connect(f"file:{dbPath}?mode=ro", uri=True, timeout=2.0)
        tables = {
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).fetchall()
        }
        if "conversation_summaries" in tables:
            query = (
                "SELECT conversation_id, workspace_uris, parent_conversation_id, "
                "nesting_depth FROM conversation_summaries"
            )
            for convId, urisRaw, parentId, depth in conn.execute(query).fetchall():
                if not isinstance(convId, str) or not convId:
                    continue
                if (isinstance(parentId, str) and parentId.strip()) or (
                    isinstance(depth, int) and depth > 0
                ):
                    subagentIds.add(convId)
                project = _projectFromUris(urisRaw)
                if project:
                    projects[convId] = project
        if "conversation_parents" in tables:
            for (convId,) in conn.execute(
                "SELECT conversation_id FROM conversation_parents"
            ).fetchall():
                if isinstance(convId, str) and convId:
                    subagentIds.add(convId)
    except (sqlite3.Error, OSError):
        pass
    finally:
        if conn is not None:
            conn.close()
    return subagentIds, projects


def _projectFromUris(raw: object) -> str:
    if not isinstance(raw, str) or not raw.strip():
        return ""
    try:
        parsed = json.loads(raw)
    except ValueError:
        return ""
    if not isinstance(parsed, list):
        return ""
    homePath = Path.home()
    for entry in parsed:
        if not isinstance(entry, str) or not entry:
            continue
        if entry.startswith("file://"):
            fsPath = Path(unquote(urlsplit(entry).path))
        else:
            fsPath = Path(entry)
        if fsPath == homePath:
            return "global"
        if fsPath.name:
            return _tagValue(fsPath.name)
    return ""


def _inspectTranscriptHeader(path: Path) -> tuple[bool, datetime]:
    """Return (hasExplicitUserInput, createdAt) from the transcript file."""
    hasExplicitUser = False
    firstTimestamp: datetime | None = None
    with path.open("rb") as handle:
        for raw in handle:
            if not raw.endswith(b"\n"):
                break
            try:
                record = json.loads(raw)
            except ValueError:
                continue
            if not isinstance(record, dict):
                continue
            if firstTimestamp is None:
                firstTimestamp = _time(record.get("created_at"))
            if (
                record.get("type") == "USER_INPUT"
                and record.get("source") == "USER_EXPLICIT"
            ):
                hasExplicitUser = True
                break
    if firstTimestamp is None:
        firstTimestamp = datetime.fromtimestamp(path.stat().st_mtime, tz=UTC)
    return hasExplicitUser, firstTimestamp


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


def _baseline(path: Path, project: str, cutoff: str) -> dict[str, Any]:
    size = path.stat().st_size
    with path.open("rb") as handle:
        handle.seek(max(0, size - 1))
        partial = size > 0 and handle.read(1) != b"\n"
    return {
        **_mark(path, size),
        "skipPartial": partial,
        "project": project,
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
    path: Path, cursor: Mapping[str, Any], sessionId: str, project: str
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
            stepIdx = record.get("step_index")
            if stepIdx is None or str(stepIdx) == "":
                continue
            turnId = f"step{stepIdx}"
            timestamp = record.get("created_at")
            parsed = _time(timestamp)
            if (
                turnId in seen
                or parsed is None
                or parsed < captureAfter
                or (lastTimestamp and parsed < _time(lastTimestamp))  # type: ignore[operator]
            ):
                continue
            text, redactions = redactText(extracted[1])
            turns.append(
                _Turn(
                    turnId,
                    sessionId,
                    project,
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
        "project": project,
        "sentIds": sorted(seen),
        "lastTimestamp": lastTimestamp,
        "captureAfter": cursor["captureAfter"],
    }


def _payloads(
    turns: Sequence[_Turn], machine: str, maxBytes: int
) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    for batch in _batches(list(turns), maxBytes):
        sessionId = batch[0].sessionId
        project = batch[0].cwd or "global"
        result.append(
            {
                "sessionId": sessionId,
                "documentId": f"{sessionId}:{batch[0].turnId}",
                "tags": [
                    "client:antigravity",
                    f"machine:{_tagValue(machine)}",
                    f"project:{_tagValue(project)}",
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
    """Run one forward-only Antigravity capture pass."""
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
            raise ValueError("invalid Antigravity cursor state")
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

        discovered: list[tuple[Path, str, set[str], dict[str, str]]] = []
        for surface in _surfaceRoots(config.projectsRoot):
            subagents, projects = _loadSurfaceMeta(surface)
            brainDir = surface / "brain"
            for transcript in sorted(
                brainDir.glob("*/.system_generated/logs/transcript_full.jsonl")
            ):
                if transcript.is_symlink():
                    continue
                convId = transcript.parents[2].name
                discovered.append((transcript, convId, subagents, projects))

        if not discovered:
            counts["failures"] += 1

        for path, convId, subagents, projects in discovered:
            counts["filesScanned"] += 1
            try:
                if convId in subagents:
                    counts["subagentFilesSkipped"] += 1
                    continue
                hasExplicitUser, createdAt = _inspectTranscriptHeader(path)
                if not hasExplicitUser:
                    counts["subagentFilesSkipped"] += 1
                    continue
                project = projects.get(convId) or "global"
                key = str(path.resolve())
                cursor = state["files"].get(key)
                if cursor is None:
                    if firstRun or createdAt <= initializedAt:
                        state["files"][key] = _baseline(path, project, now())
                        counts["filesBaselined"] += 1
                        _writeJson(statePath, state)
                        continue
                    cursor = {
                        **_mark(path, 0),
                        "skipPartial": False,
                        "project": project,
                        "sentIds": [],
                        "lastTimestamp": None,
                        "captureAfter": state["initializedAt"],
                    }
                    state["files"][key] = cursor
                drain(cursor)
                if not _matches(path, cursor):
                    state["files"][key] = _baseline(path, project, now())
                    counts["filesBaselined"] += 1
                    _writeJson(statePath, state)
                    continue
                turns, final = _readNew(path, cursor, convId, project)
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
                _LOGGER.error("Antigravity capture failed (%s)", type(error).__name__)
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
        config = loadAntigravityConfig(args.config)
        result = (
            runCapture(config, allowGlobal=args.allow_global)
            if args.command == "run"
            else _readJson(config.stateDirectory / f"heartbeat-{config.sender}.json")
            or {}
        )
    except (OSError, ValueError, TypeError, KeyError, CaptureBusyError) as error:
        _LOGGER.error("Antigravity capture failed (%s)", type(error).__name__)
        return 1
    json.dump(result, stdout or sys.stdout, sort_keys=True)
    (stdout or sys.stdout).write("\n")
    return 1 if result.get("failures") else 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    raise SystemExit(main())
