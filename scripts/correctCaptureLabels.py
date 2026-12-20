#!/usr/bin/env python3
"""Rebuild stored capture documents with corrected source labels. Dry run by default."""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO
from urllib.parse import quote

import httpx

from memoryOs import codexCapture, timerCapture
from memoryOs.timerCapture import (
    ROLE_NAMES,
    CaptureConfig,
    _Turn,
    hindsightRetainRequest,
)

PROGRAM_ROLES = {"agentBrief", "headlessPrompt"}
EMPTY_DOCUMENT = "[No retained turns.]"


def documents(client: httpx.Client, base: str, tag: str) -> Iterable[dict]:
    offset = 0
    while True:
        response = client.get(base + "/documents", params={
            "tags": tag, "limit": 100, "offset": offset})
        response.raise_for_status()
        rows = response.json()["items"]
        if not rows:
            return
        yield from rows
        offset += len(rows)
        if len(rows) < 100:
            return


def sessionPaths(clientName: str, config: CaptureConfig, wanted: set[str]) -> dict[str, list[Path]]:
    paths: dict[str, list[Path]] = defaultdict(list)
    if clientName == "claude-code":
        for path in config.projectsRoot.glob("*/*.jsonl"):
            if (path.stem in wanted and not path.is_symlink()
                    and not timerCapture._isExcludedProject(path.parent, config.excludedPaths)):
                paths[path.stem].append(path)
    else:
        for path in config.projectsRoot.rglob("rollout-*.jsonl"):
            if path.is_symlink():
                continue
            meta = codexCapture._metadata(path)
            if meta["id"] in wanted:
                paths[meta["id"]].append(path)
        # This Mac compresses closed rollouts in place. Match their filename
        # first, then verify the session id from the decompressed header.
        if shutil.which("zstd"):
            for path in config.projectsRoot.rglob("rollout-*.jsonl.zst"):
                sid = path.name.removesuffix(".jsonl.zst")[-36:]
                if sid in wanted and not path.is_symlink():
                    paths[sid].append(path)
    return paths


def sessionTurns(clientName: str, config: CaptureConfig, path: Path) -> list[_Turn]:
    if clientName == "claude-code":
        turns, _ = timerCapture._newTurns(path, 0, set(), config.excludedPaths, Counter(), includePeerHistory=True)
        return [t for t in turns if t.sessionId == path.stem]
    if path.suffix == ".zst":
        sid = path.name.removesuffix(".jsonl.zst")[-36:]
        with subprocess.Popen(["zstd", "-dc", "--", str(path)], stdout=subprocess.PIPE,
                              stderr=subprocess.DEVNULL) as reader:
            assert reader.stdout is not None
            try:
                turns = readCodex(reader.stdout, sid)
                if turns and reader.wait() != 0:
                    raise ValueError("incomplete compressed transcript")
                return turns
            finally:
                reader.stdout.close()
                if reader.poll() is None:
                    reader.terminate()
    with path.open("rb") as handle:
        return readCodex(handle)


def readCodex(handle: BinaryIO, expectedId: str | None = None) -> list[_Turn]:
    line = handle.readline()
    meta = codexCapture._parseMetadata(line)
    if expectedId is not None and meta["id"] != expectedId:
        raise ValueError("compressed transcript has the wrong session id")
    source = meta.get("source")
    if (not codexCapture.isExec(meta) or source == "subagent"
            or isinstance(source, dict) and "subagent" in source):
        return []
    cursor = {"offset": len(line), "skipPartial": False, "cwd": meta["cwd"],
              "sentIds": [], "lastTimestamp": None, "captureAfter": "1970-01-01T00:00:00Z"}
    turns, _ = codexCapture._readRecords(handle, cursor, meta["id"], headless=True)
    return turns


def rebuild(document: dict, turns: Sequence[_Turn]) -> dict | None:
    """Match the stored text, turn for turn. Never infer its end from the next id."""
    sid, _, first = document["id"].partition(":")
    original = document["original_text"]
    start = next((i for i, t in enumerate(turns) if t.turnId == first and t.sessionId == sid), None)
    if start is None or not original:
        raise ValueError("missing document start")
    if original == EMPTY_DOCUMENT and turns[start].role == "omittedPeer":
        return None
    offset = 0
    matched = []
    for turn in turns[start:]:
        role, text = turn.role, turn.text
        candidates = []
        if role != "omittedPeer":
            header = f"{ROLE_NAMES[role]} ({turn.timestamp}): "
            candidates.append(header + text)
            if role == "headlessPrompt":
                candidates.append(header + timerCapture.PROGRAM_NOTE +
                                  text.removeprefix(timerCapture.HEADLESS_NOTE))
        userHeader = f"User ({turn.timestamp}): "
        if turn.previousUserText is not None:
            candidates.append(userHeader + turn.previousUserText)
        if role in PROGRAM_ROLES and original.startswith(userHeader, offset):
            lineCount = text.count("\n")
            lines = original[offset + len(userHeader):].split("\n", lineCount)
            plain = "\n".join(lines[:lineCount])
            if timerCapture.labelSource(role, plain) == text:
                candidates.append(userHeader + plain)
        # Old peer blocks can follow typed text after a blank line. Match the
        # longer verified form first, so that blank line is not a turn boundary.
        block = next((b for b in sorted(candidates, key=len, reverse=True) if original.startswith(b, offset)
                      and (offset + len(b) == len(original)
                           or original.startswith("\n\n", offset + len(b)))), None)
        if block is None:
            if role == "omittedPeer" or (role == "agentSummary" and offset):
                continue
            raise ValueError("transcript differs from stored document")
        if role != "omittedPeer":
            matched.append({"role": role, "timestamp": turn.timestamp, "text": text})
        offset += len(block)
        if offset == len(original):
            break
        offset += 2
    else:
        raise ValueError("transcript ends before document")
    retained = document.get("retain_params") or {}
    if matched:
        payload = {"sessionId": sid, "documentId": document["id"], "tags": document["tags"],
                   "turns": matched}
        item = hindsightRetainRequest(payload, context=retained.get("context"))["items"][0]
    else:
        # Keep the original document id when every turn was a peer message.
        item = {"document_id": document["id"], "tags": document["tags"], "update_mode": "replace",
                "timestamp": turn.timestamp, "content": EMPTY_DOCUMENT}
        if retained.get("context") is not None:
            item["context"] = retained["context"]
    if item["content"] == original:
        return None
    if retained.get("event_date") is not None:
        item["timestamp"] = retained["event_date"]
    if document.get("document_metadata"):
        item["metadata"] = document["document_metadata"]
    if document.get("observation_scopes") is not None:
        item["observation_scopes"] = document["observation_scopes"]
    return item


@dataclass
class Change:
    clientName: str
    url: str
    oldHash: str
    item: dict


def plan(client: httpx.Client, base: str, clientName: str, config: CaptureConfig,
         sessionId: str | None, counts: Counter) -> list[Change]:
    tag = f"client:{clientName}"
    groups: dict[str, list[dict]] = defaultdict(list)
    for row in documents(client, base, "session:" + sessionId if sessionId else tag):
        sid, sep, first = row["id"].partition(":")
        if (tag in row["tags"] and sep and first and f"session:{sid}" in row["tags"]
                and (sessionId is None or sid == sessionId)):
            groups[sid].append(row)
    changes = []
    paths = sessionPaths(clientName, config, set(groups))
    for sid, rows in groups.items():
        if not paths[sid]:
            counts["missingTranscripts"] += 1
            continue
        copies = [sessionTurns(clientName, config, path) for path in paths[sid]]
        if not any(t.role in PROGRAM_ROLES or t.previousUserText is not None for turns in copies for t in turns):
            continue
        before = len(changes)
        for row in rows:
            url = base + "/documents/" + quote(row["id"], safe="")
            response = client.get(url)
            response.raise_for_status()
            doc = response.json()
            if doc["id"] != row["id"] or tag not in doc["tags"] or f"session:{sid}" not in doc["tags"]:
                raise ValueError("document identity changed")
            for turns in copies:
                try:
                    item = rebuild(doc, turns)
                except ValueError:
                    continue
                if item is not None:
                    changes.append(Change(clientName, url, doc["content_hash"], item))
                break
            else:
                counts["unmatchedDocuments"] += 1
        if len(changes) > before:
            counts["sessions"] += 1
            counts["documents"] += len(changes) - before
    return changes


def runCorrection(client: httpx.Client, bank: str, configs: dict[str, CaptureConfig],
                  sessionId: str | None, *, apply: bool) -> dict:
    base = "/v1/default/banks/" + quote(bank, safe="")
    results = {name: Counter(sessions=0, documents=0, applied=0, unmatchedDocuments=0,
                             missingTranscripts=0) for name in configs}
    changes = []
    applied = 0
    failedId = None
    planned = False
    try:
        for name, config in configs.items():
            changes.extend(plan(client, base, name, config, sessionId, results[name]))
        planned = True
        if apply:
            for change in changes:
                failedId = change.item["document_id"]
                response = client.get(change.url)
                response.raise_for_status()
                current = response.json()
                if current["content_hash"] != change.oldHash or current["tags"] != change.item["tags"]:
                    raise ValueError("stored document changed during preview")
                response = client.post(base + "/memories", json={"items": [change.item], "async": False})
                response.raise_for_status()
                if response.json().get("success") is not True:
                    raise ValueError("retain was not confirmed")
                results[change.clientName]["applied"] += 1
                applied += 1
    except (OSError, ValueError, KeyError, httpx.HTTPError) as error:
        if not planned and isinstance(error, httpx.HTTPError) and error.request is not None:
            path = error.request.url.path
            if "/documents/" in path:
                failedId = path.split("/documents/", 1)[1]
        results["failure"] = {"error": type(error).__name__, "failedDocument": failedId,
                              "applied": applied, "remaining": len(changes) - applied if planned else None}
    return results


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bank", required=True)
    parser.add_argument("--session", help="limit listing and replacement to this session id")
    parser.add_argument("--apply", action="store_true")
    parser.add_argument("--owner-approved", action="store_true",
                        help="the owner explicitly authorized writes to global")
    args = parser.parse_args(argv)
    if args.bank == "global" and args.apply and not args.owner_approved:
        parser.error("writing global requires --owner-approved")
    try:
        config = timerCapture.loadConfig(None)
        if not config.hindsightBaseUrl or not config.hindsightApiKeyFile:
            raise ValueError("missing memory server settings")
        codexPath = Path.home() / ".config/memoryCapture/codex.toml"
        codex = codexCapture.loadCodexConfig(codexPath if codexPath.exists() else None)
        headers = {"Authorization": "Bearer " + config.hindsightApiKeyFile.read_text().strip()}
        with httpx.Client(base_url=config.hindsightBaseUrl, headers=headers, trust_env=False,
                          follow_redirects=False, timeout=300) as client:
            results = runCorrection(client, args.bank, {"claude-code": config, "codex": codex},
                                    args.session, apply=args.apply)
        print(json.dumps(results, sort_keys=True))
        return int("failure" in results or any(r["unmatchedDocuments"] for r in results.values()))
    except (OSError, ValueError, KeyError, httpx.HTTPError) as error:
        print(f"Correction stopped ({type(error).__name__})", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
