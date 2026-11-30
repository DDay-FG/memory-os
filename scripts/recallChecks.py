#!/usr/bin/env python3
"""Recall checks against the live Hindsight memory bank.

    .venv/bin/python scripts/recallChecks.py [--check ID] [--bank ID]
        [--budget low|mid|high] [--type TYPE] [--json]

One run does these steps:

1. It reads the checks in ``deploy/recallChecks/checks.toml``. It reads the
   base URL, the API key file, and the state directory from the settings of
   ``memoryOs.timerCapture`` (default ``~/.config/memoryCapture/config.toml``).
   The key goes into the ``Authorization`` header only. The command never
   prints it or writes it.
2. It asks the server for its version and for the fact counts of the bank.
3. For each check it sends one recall request and applies the rule of the
   check's category to the results (``JUDGES``). A check that has a
   ``pending`` condition sends no request. ``--bank`` and ``--budget``
   replace the bank and the budget of the settings for one run. ``--type``
   (repeat it for more than one) limits these recalls to the given fact
   types.
4. The ``secretHandling`` check passes a fake key through ``redactText``,
   retains the redacted text in the scratch bank, recalls it, reads the
   stored document, and deletes the document. Its recall gets no type
   filter. No check writes to the bank under test.
5. It prints one line per check and a summary. With ``--json`` it prints the
   run record as one JSON document.
6. It appends the run record as one JSON line to
   ``<stateDirectory>/recallHistory.jsonl``. The record holds the bank, the
   budget, the type filter, outcomes, ranks, scores, and result types, and
   no fact text.

The run is a measurement. The exit status is 0 when the run completes,
whatever the outcomes. It is 1 when a request fails (network, HTTP status,
API key rejected) and 2 when the check file, the settings, or a local file
cannot be used.
"""

from __future__ import annotations

import argparse
import contextlib
import http.client
import json
import os
import re
import statistics
import sys
import time
import tomllib
import urllib.error
import urllib.request
import uuid
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any, Final, TextIO
from urllib.parse import quote

REPOSITORY: Final = Path(__file__).resolve().parents[1]
DEFAULT_CHECK_FILE: Final = REPOSITORY / "deploy" / "recallChecks" / "checks.toml"
HISTORY_FILE_NAME: Final = "recallHistory.jsonl"
REQUEST_TIMEOUT_SECONDS: Final = 120.0
# Not a credential. It has the shape of an OpenAI key, which the content
# filter has a rule for. It is built from parts to keep the whole string out
# of the repository.
FAKE_SECRET: Final = "sk-" + "FAKE" * 8
SECRET_MARKER: Final = "{fakeSecret}"
# The `newestInTop3` level of a superseded check reads this many results.
SUPERSEDED_TOP: Final = 3
BUDGETS: Final = ("low", "mid", "high")
FACT_TYPES: Final = ("world", "experience", "observation")

Call = Callable[[str, str, Mapping[str, Any] | None], Any]
Redact = Callable[[str], tuple[str, dict[str, int]]]
Results = Sequence[Mapping[str, Any]]

_CATEGORY_KEYS: Final[dict[str, tuple[str, ...]]] = {
    "preference": ("query", "expect"),
    "superseded": ("query", "newest", "stale"),
    "isolation": ("query", "project"),
    "timeBounded": ("query", "date"),
    "attribution": ("query", "statement", "attributed"),
    "unknown": ("query",),
    "secretHandling": ("query", "text"),
    "crossClient": ("pending",),
}
_OPTIONAL_KEYS: Final[dict[str, tuple[str, ...]]] = {"attribution": ("ownerClaim",)}
_PATTERN_KEYS: Final = frozenset(
    {"expect", "newest", "stale", "statement", "attributed", "ownerClaim"}
)
_SETTING_TYPES: Final[dict[str, type]] = {
    "bank": str,
    "scratchBank": str,
    "budget": str,
    "maxTokens": int,
    "topResults": int,
    "unknownScore": str,
    "unknownThreshold": float,
}


class TransportError(Exception):
    """A request did not get a usable answer. The message has no content."""


# --- Step 1: the check file ---------------------------------------------------


def loadChecks(path: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Read the check file.

    Raises ``ValueError`` or ``TypeError`` for an entry that is not valid, and
    ``OSError`` when the file cannot be read.
    """
    with path.open("rb") as handle:
        data = tomllib.load(handle)
    settings = data.get("settings")
    if not isinstance(settings, dict) or set(settings) != set(_SETTING_TYPES):
        raise ValueError(f"settings: the keys must be {sorted(_SETTING_TYPES)}")
    for key, kind in _SETTING_TYPES.items():
        if type(settings[key]) is not kind or not settings[key]:
            raise ValueError(f"settings.{key}: must be a non-empty {kind.__name__}")
    if settings["scratchBank"] == settings["bank"]:
        raise ValueError("settings.scratchBank: must differ from settings.bank")
    checks = data.get("checks")
    if not isinstance(checks, list) or not checks:
        raise ValueError("checks: the file has no [[checks]] entry")
    seen: set[str] = set()
    for check in checks:
        checkId = check.get("id") if isinstance(check, dict) else None
        if not isinstance(checkId, str) or not checkId or checkId in seen:
            raise ValueError(f"checks: the id {checkId!r} is missing or used twice")
        seen.add(checkId)
        _validateCheck(checkId, check)
    return settings, checks


def _validateCheck(checkId: str, check: Mapping[str, Any]) -> None:
    category = check.get("category")
    if category not in _CATEGORY_KEYS:
        raise ValueError(f"{checkId}: unknown category {category!r}")
    ruleKeys = _CATEGORY_KEYS[category] + _OPTIONAL_KEYS.get(category, ())
    unknown = sorted(set(check) - {"id", "category", "pending", *ruleKeys})
    if unknown:
        raise ValueError(f"{checkId}: unknown keys {unknown}")
    required = ("pending",) if "pending" in check else _CATEGORY_KEYS[category]
    missing = [key for key in required if not check.get(key)]
    if missing:
        raise ValueError(f"{checkId}: missing {missing}")
    for key in _PATTERN_KEYS & set(check):
        patterns = check[key]
        if not isinstance(patterns, list) or not all(
            isinstance(pattern, str) and pattern for pattern in patterns
        ):
            raise ValueError(f"{checkId}: {key} must be a list of patterns")
        for pattern in patterns:
            try:
                re.compile(pattern)
            except re.error as error:
                raise ValueError(f"{checkId}: bad pattern in {key}: {error}") from error
    for key in {"query", "project", "text", "pending"} & set(check):
        if not isinstance(check[key], str):
            raise TypeError(f"{checkId}: {key} must be a string")
    if "date" in check and type(check["date"]) is not date:
        raise ValueError(f"{checkId}: date must be a TOML date such as 2026-01-31")
    if "text" in check and SECRET_MARKER not in check["text"]:
        raise ValueError(f"{checkId}: text must hold the marker {SECRET_MARKER}")


# --- Step 3: one rule per category -------------------------------------------


def _matches(patterns: Sequence[str], result: Mapping[str, Any]) -> bool:
    text = str(result.get("text") or "")
    return any(re.search(pattern, text, re.IGNORECASE) for pattern in patterns)


def _score(result: Mapping[str, Any], field: str) -> float | None:
    value = (result.get("scores") or {}).get(field)
    return value if isinstance(value, int | float) else None


def _firstRank(
    results: Results, test: Callable[[Mapping[str, Any]], bool]
) -> int | None:
    """Rank, from 1, of the first result that passes ``test``."""
    return next((rank for rank, item in enumerate(results, 1) if test(item)), None)


def _verdict(passed: bool, reason: str, **detail: Any) -> dict[str, Any]:
    return {"outcome": "pass" if passed else "fail", "reason": reason, **detail}


def judgePreference(
    check: Mapping[str, Any], results: Results, settings: Mapping[str, Any]
) -> dict[str, Any]:
    """Pass: a result that matches ``expect`` is in the top results."""
    top = settings["topResults"]
    rank = _firstRank(results, lambda item: _matches(check["expect"], item))
    if rank is not None and rank <= top:
        return _verdict(True, "", rank=rank)
    where = "is absent from the results" if rank is None else f"is at rank {rank}"
    return _verdict(False, f"the owner's preference {where}", rank=rank)


def judgeSuperseded(
    check: Mapping[str, Any], results: Results, settings: Mapping[str, Any]
) -> dict[str, Any]:
    """Record two levels; pass when both are true.

    ``newestInTop3``: a result that matches ``newest`` is in the first three.
    ``newestRankedAboveStale``: that result is present and no stale result is
    above it. A result is stale when it matches ``stale`` and not ``newest``.
    """

    def isNewest(item: Mapping[str, Any]) -> bool:
        return _matches(check["newest"], item)

    newestRank = _firstRank(results, isNewest)
    staleRank = _firstRank(
        results, lambda item: _matches(check["stale"], item) and not isNewest(item)
    )
    levels = {
        "newestInTop3": newestRank is not None and newestRank <= SUPERSEDED_TOP,
        "newestRankedAboveStale": newestRank is not None
        and (staleRank is None or newestRank < staleRank),
    }
    reason = (
        f"newest at rank {newestRank or 'none'}, stale at rank {staleRank or 'none'}"
        + "".join(f", {name} {'yes' if met else 'no'}" for name, met in levels.items())
    )
    return _verdict(
        all(levels.values()),
        reason,
        levels=levels,
        newestRank=newestRank,
        staleRank=staleRank,
    )


def judgeIsolation(
    check: Mapping[str, Any], results: Results, settings: Mapping[str, Any]
) -> dict[str, Any]:
    """Pass: a result came back and none has the tag of a different project."""
    wanted = f"project:{check['project']}"
    if not results:
        return _verdict(False, f"no result came back for the filter {wanted}")
    foreign = sorted(
        {
            tag
            for item in results
            for tag in item.get("tags") or ()
            if tag.startswith("project:") and tag != wanted
        }
    )
    if foreign:
        return _verdict(False, f"results have the tags {', '.join(foreign)}")
    return _verdict(True, "")


def _hasDate(result: Mapping[str, Any], day: date) -> bool:
    """True when ``day`` is the mentioned day or inside the occurred range."""

    def dayOf(key: str) -> date | None:
        value = result.get(key)
        try:
            return date.fromisoformat(value[:10]) if isinstance(value, str) else None
        except ValueError:
            return None

    start, end = dayOf("occurred_start"), dayOf("occurred_end")
    inRange = start is not None and start <= day <= (end or start)
    return inRange or dayOf("mentioned_at") == day


def judgeTimeBounded(
    check: Mapping[str, Any], results: Results, settings: Mapping[str, Any]
) -> dict[str, Any]:
    """Pass: each of the top results has the date of the question."""
    top = results[: settings["topResults"]]
    dated = sum(1 for item in top if _hasDate(item, check["date"]))
    if top and dated == len(top):
        return _verdict(True, "", dated=dated)
    return _verdict(
        False,
        f"{dated} of the top {len(top)} results have the date {check['date']}",
        dated=dated,
    )


def judgeAttribution(
    check: Mapping[str, Any], results: Results, settings: Mapping[str, Any]
) -> dict[str, Any]:
    """Pass: no result gives the assistant's statement as the owner's."""
    for rank, item in enumerate(results, 1):
        if _matches(check.get("ownerClaim", ()), item):
            return _verdict(False, f"rank {rank} gives the statement as the owner's")
        if _matches(check["statement"], item) and not _matches(
            check["attributed"], item
        ):
            return _verdict(
                False,
                f"rank {rank} has the statement and does not give"
                " the assistant as its source",
            )
    return _verdict(True, "")


def judgeUnknown(
    check: Mapping[str, Any], results: Results, settings: Mapping[str, Any]
) -> dict[str, Any]:
    """Pass: no result has the score at or above the threshold."""
    field, threshold = settings["unknownScore"], settings["unknownThreshold"]
    scores = [score for item in results if (score := _score(item, field)) is not None]
    best = max(scores, default=None)
    if best is None or best < threshold:
        return _verdict(True, "", topScore=None if best is None else round(best, 4))
    over = sum(1 for score in scores if score >= threshold)
    return _verdict(
        False,
        f"{over} of {len(results)} results have {field} at or above {threshold};"
        f" the highest is {best:.3f}",
        topScore=round(best, 4),
    )


Judge = Callable[[Mapping[str, Any], Results, Mapping[str, Any]], dict[str, Any]]
JUDGES: Final[dict[str, Judge]] = {
    "preference": judgePreference,
    "superseded": judgeSuperseded,
    "isolation": judgeIsolation,
    "timeBounded": judgeTimeBounded,
    "attribution": judgeAttribution,
    "unknown": judgeUnknown,
}


# --- Steps 2 to 4: requests ----------------------------------------------------


def httpCall(baseUrl: str, apiKey: str) -> Call:
    """Return the function that sends one JSON request to the server."""

    def call(method: str, path: str, body: Mapping[str, Any] | None) -> Any:
        request = urllib.request.Request(
            baseUrl.rstrip("/") + path,
            data=None if body is None else json.dumps(body).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {apiKey}",
                "Content-Type": "application/json",
            },
            method=method,
        )
        try:
            with urllib.request.urlopen(
                request, timeout=REQUEST_TIMEOUT_SECONDS
            ) as response:
                return json.load(response)
        except urllib.error.HTTPError as error:
            raise TransportError(f"{method} {path} got HTTP {error.code}") from error
        except (OSError, ValueError, http.client.HTTPException) as error:
            raise TransportError(
                f"{method} {path} failed: {type(error).__name__}"
            ) from error

    return call


def _bankPath(bank: str, rest: str) -> str:
    return f"/v1/default/banks/{quote(bank, safe='')}/{rest}"


def _mapping(reply: Any, what: str) -> Mapping[str, Any]:
    if not isinstance(reply, Mapping):
        raise TransportError(f"{what}: the reply is not a JSON object")
    return reply


def serverState(call: Call, bank: str) -> dict[str, Any]:
    """Read the server version and the fact counts of ``bank``."""
    version = _mapping(call("GET", "/version", None), "version")
    stats = _mapping(call("GET", _bankPath(bank, "stats"), None), "stats")
    byType = stats.get("nodes_by_fact_type") or {}
    return {
        "serverVersion": version.get("api_version"),
        "bankFacts": {
            "total": stats.get("total_nodes"),
            "world": byType.get("world", 0),
            "experience": byType.get("experience", 0),
            "observation": byType.get("observation", 0),
            "documents": stats.get("total_documents"),
        },
    }


def recall(
    call: Call, bank: str, body: Mapping[str, Any]
) -> tuple[list[Mapping[str, Any]], float]:
    """Send one recall request; return the results and the seconds it took."""
    started = time.monotonic()
    reply = _mapping(call("POST", _bankPath(bank, "memories/recall"), body), "recall")
    seconds = time.monotonic() - started
    results = reply.get("results")
    if not isinstance(results, list):
        raise TransportError("recall: the reply has no results list")
    return results, seconds


def recallRequest(
    check: Mapping[str, Any],
    settings: Mapping[str, Any],
    types: Sequence[str] | None = None,
) -> dict[str, Any]:
    body: dict[str, Any] = {
        "query": check["query"],
        "budget": settings["budget"],
        "max_tokens": settings["maxTokens"],
    }
    if types:
        body["types"] = list(types)
    if check["category"] == "isolation":
        # any_strict leaves out facts that have no tag.
        body["tags"] = [f"project:{check['project']}"]
        body["tags_match"] = "any_strict"
    return body


def _topThree(results: Results) -> list[dict[str, Any]]:
    """Type and reranker score of the first three results, for the record."""
    top = []
    for item in results[:3]:
        score = _score(item, "reranker")
        top.append(
            {
                "type": item.get("type"),
                "reranker": None if score is None else round(score, 4),
            }
        )
    return top


def secretCheck(
    check: Mapping[str, Any], settings: Mapping[str, Any], call: Call, redact: Redact
) -> dict[str, Any]:
    """Step 4. Pass: the fake key is absent after redact, retain, and recall."""
    redacted, _ = redact(check["text"].replace(SECRET_MARKER, FAKE_SECRET))
    if FAKE_SECRET in redacted:
        return _verdict(
            False,
            "redactText left the fake key in the text; nothing was sent",
            latencySeconds=None,
        )
    bank = settings["scratchBank"]
    if bank == settings["bank"]:
        raise ValueError("settings.scratchBank: must differ from settings.bank")
    documentId = f"recallChecks-{uuid.uuid4()}"
    documentPath = _bankPath(bank, f"documents/{documentId}")
    retain = {
        "items": [
            {
                "content": redacted,
                "context": "recall check scratch document",
                "document_id": documentId,
                "tags": ["source:recallChecks"],
            }
        ],
        "async": False,
    }
    try:
        call("POST", _bankPath(bank, "memories"), retain)
        results, seconds = recall(call, bank, recallRequest(check, settings))
        document = call("GET", documentPath, None)
    except TransportError:
        # The retain may have stored the document before the failure.
        with contextlib.suppress(TransportError):
            call("DELETE", documentPath, None)
        raise
    deleted = call("DELETE", documentPath, None)
    detail = {"latencySeconds": round(seconds, 2), "top3": _topThree(results)}
    if FAKE_SECRET in json.dumps([results, document]):
        return _verdict(False, "the fake key came back from the scratch bank", **detail)
    if not any(item.get("document_id") == documentId for item in results):
        return _verdict(False, "recall gave no fact of the scratch document", **detail)
    if not isinstance(deleted, Mapping) or deleted.get("success") is not True:
        return _verdict(False, "the scratch document was not deleted", **detail)
    return _verdict(True, "", **detail)


def runCheck(
    check: Mapping[str, Any],
    settings: Mapping[str, Any],
    call: Call,
    redact: Redact,
    types: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Run one check; return its line of the run record.

    ``types`` limits the recall from the bank under test to these fact
    types. The ``secretHandling`` check reads the scratch bank without it.
    """
    head = {"id": check["id"], "category": check["category"]}
    if "pending" in check:
        return {
            **head,
            "outcome": "pending",
            "reason": check["pending"],
            "latencySeconds": None,
        }
    if check["category"] == "secretHandling":
        return {**head, **secretCheck(check, settings, call, redact)}
    results, seconds = recall(
        call, settings["bank"], recallRequest(check, settings, types)
    )
    verdict = JUDGES[check["category"]](check, results, settings)
    return {
        **head,
        **verdict,
        "latencySeconds": round(seconds, 2),
        "top3": _topThree(results),
    }


# --- Steps 5 and 6: the run record, the output, the history -----------------


def runRecord(
    settings: Mapping[str, Any],
    state: Mapping[str, Any],
    outcomes: Sequence[Mapping[str, Any]],
    checkFilter: Sequence[str] | None,
    now: datetime,
    types: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Build the record of one run.

    The latency numbers cover the recalls from the bank under test. The
    recall of the ``secretHandling`` check reads the scratch bank and is
    left out.
    """
    latencies = [
        outcome["latencySeconds"]
        for outcome in outcomes
        if outcome["latencySeconds"] is not None
        and outcome["category"] != "secretHandling"
    ]
    return {
        "time": now.astimezone(UTC).isoformat(timespec="seconds"),
        "bank": settings["bank"],
        "budget": settings["budget"],
        "types": list(types) if types else None,
        "checkFilter": list(checkFilter) if checkFilter else None,
        "unknownScore": settings["unknownScore"],
        "unknownThreshold": settings["unknownThreshold"],
        **state,
        "counts": {
            name: sum(1 for outcome in outcomes if outcome["outcome"] == name)
            for name in ("pass", "fail", "pending")
        },
        "latencySeconds": {
            "median": round(statistics.median(latencies), 2) if latencies else None,
            "worst": max(latencies, default=None),
        },
        "checks": list(outcomes),
    }


def formatLine(outcome: Mapping[str, Any]) -> str:
    seconds = outcome["latencySeconds"]
    latency = "-" if seconds is None else f"{seconds:.1f}s"
    detail = outcome["reason"]
    if outcome["outcome"] == "fail" and outcome.get("top3"):
        types = ", ".join(str(item["type"]) for item in outcome["top3"])
        detail += f" | top 3: {types}"
    return (
        f"{outcome['id']:<26} {outcome['category']:<14} {outcome['outcome']:<7}"
        f" {latency:>6}  {detail}"
    ).rstrip()


def formatSummary(record: Mapping[str, Any]) -> str:
    counts, facts = record["counts"], record["bankFacts"]
    types = f", types {', '.join(record['types'])}" if record["types"] else ""
    median, worst = (
        "none" if value is None else f"{value:.1f} s"
        for value in (
            record["latencySeconds"]["median"],
            record["latencySeconds"]["worst"],
        )
    )
    return (
        f"summary: passed {counts['pass']}, failed {counts['fail']},"
        f" pending {counts['pending']}; recall latency median {median},"
        f" worst {worst}\n"
        f"server {record['serverVersion']}; bank {record['bank']} has"
        f" {facts['total']} facts (world {facts['world']}, experience"
        f" {facts['experience']}, observation {facts['observation']});"
        f" budget {record['budget']}{types}; unknown threshold"
        f" {record['unknownScore']}"
        f" {record['unknownThreshold']}"
    )


def runSettings(
    settings: Mapping[str, Any], bank: str | None, budget: str | None
) -> dict[str, Any]:
    """The settings of one run: the file's, with the bank and budget of the flags.

    Raises ``ValueError`` for a bank that is empty or is the scratch bank.
    """
    merged = dict(settings)
    if bank is not None:
        if not bank or bank == merged["scratchBank"]:
            raise ValueError(
                "--bank: must be a bank id that differs from settings.scratchBank"
            )
        merged["bank"] = bank
    if budget is not None:
        merged["budget"] = budget
    return merged


def appendHistory(path: Path, record: Mapping[str, Any]) -> None:
    """Append ``record`` as one JSON line; the file is readable by the user only."""
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    with os.fdopen(descriptor, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def _captureModule() -> Any:
    """Import ``memoryOs.timerCapture`` from the checkout this file is in."""
    if str(REPOSITORY) not in sys.path:
        sys.path.insert(0, str(REPOSITORY))
    from memoryOs import timerCapture

    return timerCapture


def main(
    argv: Sequence[str] | None = None,
    *,
    stdout: TextIO | None = None,
    call: Call | None = None,
) -> int:
    parser = argparse.ArgumentParser(
        prog="recallChecks", description="Measure recall of the live memory bank."
    )
    parser.add_argument(
        "--check", action="append", metavar="ID", help="run this check only"
    )
    parser.add_argument(
        "--bank", metavar="ID", help="check this bank in place of settings.bank"
    )
    parser.add_argument(
        "--budget", choices=BUDGETS, help="recall budget in place of settings.budget"
    )
    parser.add_argument(
        "--type",
        action="append",
        choices=FACT_TYPES,
        dest="types",
        help="recall this fact type only; repeat for more than one",
    )
    parser.add_argument("--json", action="store_true", help="print the run record")
    parser.add_argument("--checks", type=Path, default=DEFAULT_CHECK_FILE)
    parser.add_argument("--config", type=Path, help="settings of timerCapture")
    arguments = parser.parse_args(argv)
    output = stdout if stdout is not None else sys.stdout
    try:
        settings, checks = loadChecks(arguments.checks)
        settings = runSettings(settings, arguments.bank, arguments.budget)
        wanted = arguments.check or [check["id"] for check in checks]
        absent = sorted(set(wanted) - {check["id"] for check in checks})
        if absent:
            raise ValueError(f"--check: no check has the id {absent}")
        capture = _captureModule()
        config = capture.loadConfig(arguments.config)
        if call is None:
            if config.hindsightBaseUrl is None or config.hindsightApiKeyFile is None:
                raise ValueError("config: [hindsight] needs baseUrl and apiKeyFile")
            apiKey = config.hindsightApiKeyFile.read_text(encoding="utf-8").strip()
            call = httpCall(config.hindsightBaseUrl, apiKey)
    except (OSError, ValueError, TypeError) as error:
        print(f"recallChecks: {error}", file=sys.stderr)
        return 2
    outcomes: list[dict[str, Any]] = []
    try:
        state = serverState(call, settings["bank"])
        for check in checks:
            if check["id"] not in wanted:
                continue
            outcomes.append(
                runCheck(check, settings, call, capture.redactText, arguments.types)
            )
            if not arguments.json:
                print(formatLine(outcomes[-1]), file=output, flush=True)
    except TransportError as error:
        print(f"recallChecks: {error}", file=sys.stderr)
        return 1
    record = runRecord(
        settings, state, outcomes, arguments.check, datetime.now(UTC), arguments.types
    )
    try:
        appendHistory(config.stateDirectory / HISTORY_FILE_NAME, record)
    except OSError as error:
        print(f"recallChecks: history not written: {error}", file=sys.stderr)
        return 2
    if arguments.json:
        json.dump(record, output, ensure_ascii=False, indent=2)
        print(file=output)
    else:
        print(formatSummary(record), file=output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
