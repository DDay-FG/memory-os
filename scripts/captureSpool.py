#!/usr/bin/env python3
"""Owner-run capture spool commands: content-free status and replay.

``status`` prints the number of spooled turns. ``replay`` delivers up to
``--limit`` spooled turns through the completion hook's own transport
(``scripts/memoryCaptureHook.py``), so a replayed turn reaches the same
destination a fresh turn reaches: the memory host over ssh since the cutover
of 2026-09-04, or the local gateway only while the hook's transport constant
says ``local``. A turn the host already holds (a second capture of one
exchange) is released and counted as ``alreadyHeld``. Nothing here prints a
turn.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable, Mapping, Sequence
from typing import Any, TextIO

from memoryOs.captureSpool import DEFAULT_REPLAY_LIMIT, CaptureSpool, replaySpool

MAX_REPLAY_LIMIT = 500


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="captureSpool")
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("status", help="count spooled turns, content-free")
    replay = subparsers.add_parser(
        "replay", help="deliver spooled turns through the gateway"
    )
    replay.add_argument("--limit", type=int, default=DEFAULT_REPLAY_LIMIT)
    return parser


def _hookDelivery() -> tuple[
    Callable[[Mapping[str, str]], Mapping[str, Any] | None],
    Callable[[Mapping[str, str]], object],
]:
    from scripts import memoryCaptureHook

    environment, _missingVariable = memoryCaptureHook.deliveryEnvironment()
    if environment is None:
        raise RuntimeError("the gateway credential is unavailable")
    return memoryCaptureHook.spoolDelivery(environment)


def main(
    argv: Sequence[str] | None = None,
    *,
    spool: CaptureSpool | None = None,
    deliver: Callable[[Mapping[str, str]], Mapping[str, Any] | None] | None = None,
    stdout: TextIO = sys.stdout,
    stderr: TextIO = sys.stderr,
) -> int:
    args = _parser().parse_args(argv)
    try:
        store = spool if spool is not None else CaptureSpool()
        if args.command == "status":
            result: dict[str, object] = {"status": "ok", "pending": store.count()}
        else:
            limit = args.limit
            if not isinstance(limit, int) or not 1 <= limit <= MAX_REPLAY_LIMIT:
                raise ValueError("limit is out of range")
            heldElsewhere = None
            if deliver is None:
                deliver, heldElsewhere = _hookDelivery()
            counts = replaySpool(
                store, deliver, limit=limit, heldElsewhere=heldElsewhere
            )
            result = {"status": "ok", **counts}
    except Exception:  # noqa: BLE001 - never print a turn or a key detail
        json.dump({"status": "error", "error": "spool_unavailable"}, stderr)
        stderr.write("\n")
        return 1
    json.dump(result, stdout, separators=(",", ":"))
    stdout.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
