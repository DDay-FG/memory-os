from __future__ import annotations

import hashlib
import json
import os
import re
from collections import Counter
from collections.abc import Iterator, Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, fields
from datetime import UTC, datetime
from typing import Final, Protocol, Self
from urllib.parse import quote, urlparse

import httpx

from .contentFilter import ContentFilter, FilterAction, FilterResult
from .encryptedJournal import EncryptedJournal, resolveJournalLocation
from .receiptStore import DOCTRINE_REJECTION_REASONS, ReceiptStore

ALLOWED_AGENT_PEERS: Final = frozenset(
    {"codex", "claude-code", "hermes", "opencode", "dsh"}
)
DEFAULT_USER_PEER: Final = "owner"
DEFAULT_HONCHO_WORKSPACE: Final = "default"
# Promotion classes that route to the doctrine bank and therefore wait in the
# owner confirmation queue instead of being written automatically.
DOCTRINE_KINDS: Final = frozenset({"rule", "preference"})
# Receipt labels an owner-approved doctrine retain may advance. A label the
# reviewed transition table cannot move forward (explicit_recovery_required,
# see docs/phase3/p6DurabilityTooling.md section 6.1) is left in place; the
# Hindsight backend row carries the authoritative outcome either way.
_DOCTRINE_LABEL_SOURCES: Final = frozenset(
    {"journaled", "stored_journal_only", "stored", "stored_with_backend_errors"}
)
_TURN_KEY_PATTERN: Final = re.compile(r"turn:[0-9a-f]{64}\Z")
HTTP_TIMEOUT_SECONDS: Final = 4.0
DEFAULT_RETAIN_TIMEOUT_SECONDS: Final = 30.0
MAX_RECALL_RESULTS: Final = 8
MAX_RECALL_TEXT_CHARS: Final = 2_000
MAX_QUERY_CHARS: Final = 4_000
DEFAULT_MAX_HTTP_RESPONSE_BYTES: Final = 1024 * 1024
POLICY_VERSION: Final = "2"
_HINDSIGHT_BANKS: Final = ("doctrine", "world", "experiences")
_MAX_PROMOTION_CHARS: Final = 500
_MAX_PROMOTION_BYTES: Final = 2_000
_EXPLICIT_MEMORY_PREFIX: Final = re.compile(r"^remember[ \t]+that[ \t]+", re.IGNORECASE)
_CORRECTION_CLAUSE_PATTERN: Final = re.compile(
    r"^(?:correction[ \t]*:[ \t]*\S+|"
    r"i[ \t]+meant(?:[ \t]+that|[ \t]+to)?[ \t]+\S+|"
    r"instead,?[ \t]+(?:use|choose|set|keep|replace|remove|add|send|store)"
    r"[ \t]+\S+|"
    r"that[ \t]+is[ \t]+wrong[ \t]*[:;,][ \t]*\S+)",
    re.IGNORECASE,
)
_RULE_CLAUSE_PATTERN: Final = re.compile(
    r"^(?:(?:please[ \t]+)?"
    r"(?:always|never(?![ \t]+mind\b)|do[ \t]+not|don['’]t)[ \t]+\S+|"
    r"(?:you|agents?|assistants?)[ \t]+must[ \t]+\S+|"
    r"i[ \t]+(?:want|need)[ \t]+you[ \t]+to[ \t]+"
    r"(?:always|never|do[ \t]+not|don['’]t)[ \t]+\S+)",
    re.IGNORECASE,
)
_PREFERENCE_CLAUSE_PATTERN: Final = re.compile(
    r"^(?:i[ \t]+(?:really[ \t]+|strongly[ \t]+)?prefer[ \t]+\S+|"
    r"my[ \t]+preference[ \t]+is[ \t]+\S+)",
    re.IGNORECASE,
)
_METADATA_ID_PATTERN: Final = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:/-]{0,127}\Z")
_SECRET_ID_PATTERN: Final = re.compile(
    r"(?:secret|password|passwd|api[_-]?key|authorization|cookie|"
    r"github_pat_|gh[pousr]_|sk-(?:proj-)?|xox[baprs]-)",
    re.IGNORECASE,
)


class MemoryServiceError(RuntimeError):
    pass


class MemoryNotFoundError(MemoryServiceError):
    pass


class MemoryRejectedError(MemoryServiceError):
    pass


class MemoryUnconfirmedError(MemoryServiceError):
    pass


class ResponseLimitError(MemoryServiceError):
    pass


class StreamingResponseProtocol(Protocol):
    headers: Mapping[str, str]

    def __enter__(self) -> Self: ...
    def __exit__(self, *args: object) -> object: ...
    def raise_for_status(self) -> None: ...
    def iter_bytes(self) -> Iterator[bytes]: ...


class HttpClientProtocol(Protocol):
    def stream(
        self,
        method: str,
        url: str,
        *,
        json: object | None,
        params: Mapping[str, object] | None,
        headers: Mapping[str, str],
        timeout: float,
    ) -> StreamingResponseProtocol: ...


class JournalProtocol(Protocol):
    def append(self, record: Mapping[str, object]) -> str: ...
    def get(self, recordId: str) -> dict[str, object] | None: ...
    def tombstone(self, recordId: str) -> bool: ...
    def purge(self, recordId: str) -> bool: ...


class ReceiptStoreProtocol(Protocol):
    def reserve(
        self,
        turnId: str,
        contentHash: str,
        *,
        policyVersion: str = "1",
        filterVersion: str = "1",
        filterAction: str = "accepted",
        findingSummary: Mapping[str, int] | None = None,
        agentPeer: str | None = None,
    ) -> bool: ...
    def get(self, turnId: str) -> object | None: ...
    def setStatus(
        self, turnId: str, status: str, *, stage: str, claimToken: str
    ) -> None: ...
    def recordBackend(
        self,
        turnId: str,
        backend: str,
        backendId: str,
        status: str,
        *,
        bank: str | None = None,
        stage: str,
        claimToken: str,
        operationId: str | None = None,
        kind: str | None = None,
        rejectionReason: str | None = None,
    ) -> None: ...
    def listByStatus(
        self,
        status: str | None = None,
        *,
        backendStatus: str | None = None,
        limit: int = 100,
        newestFirst: bool = False,
        includeContentHashPreview: bool = False,
    ) -> tuple[object, ...]: ...
    def markDeletion(
        self, turnId: str, deletionState: str, *, stage: str, claimToken: str
    ) -> None: ...
    def claimStage(self, turnId: str, stage: str) -> str | None: ...
    def renewStage(
        self,
        turnId: str,
        stage: str,
        claimToken: str,
        *,
        leaseSeconds: float = 30.0,
    ) -> bool: ...
    def releaseStage(self, turnId: str, stage: str, claimToken: str) -> None: ...
    def beginMutation(
        self,
        turnId: str,
        operation: str,
        *,
        stage: str,
        claimToken: str,
    ) -> str: ...
    def completeMutation(
        self,
        turnId: str,
        attemptId: str,
        *,
        stage: str,
        claimToken: str,
    ) -> None: ...
    def pendingMutation(self, turnId: str) -> object | None: ...


class HindsightProtocol(Protocol):
    def retain(
        self,
        *,
        bank: str,
        text: str,
        documentId: str,
        timestamp: str,
        tags: list[str],
    ) -> None: ...
    def recall(self, bank: str, query: str) -> list[dict[str, str]]: ...
    def correct(self, bank: str, memoryId: str, correctedText: str) -> None: ...
    def deleteDocument(self, bank: str, documentId: str) -> None: ...


class HonchoProtocol(Protocol):
    authenticated: bool

    def addTurn(
        self,
        *,
        sessionId: str,
        agentPeer: str,
        userText: str,
        assistantText: str,
        completedAt: str,
    ) -> list[str]: ...
    def addCorrection(
        self,
        *,
        sessionId: str,
        correctedText: str,
        completedAt: str,
    ) -> list[str]: ...
    def recall(self, query: str) -> list[dict[str, str]]: ...


def _validateMetadataIdentifier(name: str, value: object) -> str:
    if (
        not isinstance(value, str)
        or not _METADATA_ID_PATTERN.fullmatch(value)
        or _SECRET_ID_PATTERN.search(value)
    ):
        raise ValueError(f"{name} must be a strict metadata identifier")
    return value


def _validateTurnKey(value: object) -> str:
    """Accept only a key `turnKeyFor` can produce; never echo the value."""
    if not isinstance(value, str) or not _TURN_KEY_PATTERN.fullmatch(value):
        raise ValueError("turnKey must be a gateway turn key")
    return value


def _validateCompletedAt(value: object) -> str:
    if not isinstance(value, str):
        raise TypeError("completedAt must be an ISO 8601 timestamp")
    try:
        completedAt = datetime.fromisoformat(value)
    except ValueError as error:
        raise ValueError("completedAt must be an ISO 8601 timestamp") from error
    if completedAt.tzinfo is None:
        raise ValueError("completedAt must include a UTC offset")
    return value


@dataclass(frozen=True, slots=True)
class CompletedTurn:
    turnId: str
    sessionId: str
    project: str
    agentPeer: str
    userText: str
    assistantText: str
    completedAt: str

    def __post_init__(self) -> None:
        for name in ("turnId", "sessionId", "project"):
            _validateMetadataIdentifier(name, getattr(self, name))
        if self.agentPeer not in ALLOWED_AGENT_PEERS:
            raise ValueError("agentPeer is unsupported")
        for name in ("userText", "assistantText"):
            if not isinstance(getattr(self, name), str):
                raise TypeError(f"{name} must be a string")
        _validateCompletedAt(self.completedAt)

    @classmethod
    def fromMapping(cls, value: Mapping[str, object]) -> CompletedTurn:
        if not isinstance(value, Mapping):
            raise TypeError("completed turn must be an object")
        expected = {field.name for field in fields(cls)}
        if set(value) != expected:
            raise ValueError("completed turn fields do not match the required schema")
        return cls(**value)  # type: ignore[arg-type]


def _validateLoopbackBaseUrl(baseUrl: str) -> str:
    if not isinstance(baseUrl, str):
        raise TypeError("baseUrl must be a loopback HTTP URL")
    parsed = urlparse(baseUrl)
    if (
        parsed.scheme != "http"
        or parsed.hostname not in {"127.0.0.1", "localhost"}
        or parsed.username is not None
        or parsed.password is not None
        or parsed.query
        or parsed.fragment
    ):
        raise ValueError("baseUrl must use HTTP on 127.0.0.1 or localhost")
    try:
        _ = parsed.port
    except ValueError as error:
        raise ValueError("baseUrl has an invalid port") from error
    return baseUrl.rstrip("/")


def _boundedText(value: object) -> str | None:
    if not isinstance(value, str) or not value.strip():
        return None
    normalized = value.strip()
    if len(normalized) > MAX_RECALL_TEXT_CHARS:
        return normalized[:MAX_RECALL_TEXT_CHARS]
    return normalized


class _LocalHttpClient:
    def __init__(
        self,
        *,
        baseUrl: str,
        token: str | None,
        http: HttpClientProtocol | None,
        maxResponseBytes: int,
    ) -> None:
        self._baseUrl = _validateLoopbackBaseUrl(baseUrl)
        if token is not None and (not isinstance(token, str) or not token):
            raise ValueError("token must be a non-empty string when provided")
        self._token = token
        if maxResponseBytes <= 0:
            raise ValueError("maxResponseBytes must be positive")
        self._maxResponseBytes = maxResponseBytes
        self._http = http or httpx.Client(
            trust_env=False,
            follow_redirects=False,
        )

    @property
    def authenticated(self) -> bool:
        return self._token is not None

    def _request(
        self,
        method: str,
        path: str,
        *,
        requestJson: object | None = None,
        requestParams: Mapping[str, object] | None = None,
        timeoutSeconds: float | None = None,
    ) -> object:
        headers = {"Authorization": f"Bearer {self._token}"} if self._token else {}
        try:
            with self._http.stream(
                method,
                f"{self._baseUrl}{path}",
                json=requestJson,
                params=requestParams,
                headers=headers,
                timeout=(
                    HTTP_TIMEOUT_SECONDS if timeoutSeconds is None else timeoutSeconds
                ),
            ) as response:
                response.raise_for_status()
                contentLength = response.headers.get("content-length")
                if (
                    contentLength is not None
                    and int(contentLength) > self._maxResponseBytes
                ):
                    raise ResponseLimitError("memory response byte limit exceeded")
                body = bytearray()
                for chunk in response.iter_bytes():
                    if len(body) + len(chunk) > self._maxResponseBytes:
                        raise ResponseLimitError("memory response byte limit exceeded")
                    body.extend(chunk)
        except ResponseLimitError:
            raise
        except httpx.TimeoutException as error:
            raise MemoryUnconfirmedError("memory request timed out") from error
        except httpx.HTTPStatusError as error:
            if error.response.status_code == 404:
                raise MemoryNotFoundError("memory target was not found") from error
            if 400 <= error.response.status_code < 500:
                raise MemoryRejectedError("memory request was rejected") from error
            raise MemoryUnconfirmedError("memory service response failed") from error
        except (httpx.RequestError, ValueError) as error:
            raise MemoryUnconfirmedError("memory request failed") from error
        try:
            return json.loads(body)
        except json.JSONDecodeError as error:
            raise MemoryServiceError("memory response is malformed") from error


class HindsightClient(_LocalHttpClient):
    def __init__(
        self,
        *,
        baseUrl: str = "http://127.0.0.1:8888",
        token: str | None = None,
        http: HttpClientProtocol | None = None,
        maxResponseBytes: int = DEFAULT_MAX_HTTP_RESPONSE_BYTES,
        retainTimeoutSeconds: float = DEFAULT_RETAIN_TIMEOUT_SECONDS,
    ) -> None:
        super().__init__(
            baseUrl=baseUrl,
            token=token,
            http=http,
            maxResponseBytes=maxResponseBytes,
        )
        if (
            not isinstance(retainTimeoutSeconds, (int, float))
            or isinstance(retainTimeoutSeconds, bool)
            or retainTimeoutSeconds <= 0
        ):
            raise ValueError("retainTimeoutSeconds must be a positive number")
        self._retainTimeoutSeconds = float(retainTimeoutSeconds)

    def retain(
        self,
        *,
        bank: str,
        text: str,
        documentId: str,
        timestamp: str,
        tags: list[str],
    ) -> None:
        # Synchronous retain waits for vendor fact extraction, which has no
        # completion deadline; the write deadline is therefore configurable and
        # longer than the shared request timeout.
        self._request(
            "POST",
            f"/v1/default/banks/{quote(bank, safe='')}/memories",
            requestJson={
                "items": [
                    {
                        "content": text,
                        "document_id": documentId,
                        "tags": tags,
                        "timestamp": timestamp,
                        "update_mode": "replace",
                    }
                ],
                "async": False,
            },
            timeoutSeconds=self._retainTimeoutSeconds,
        )

    def recall(self, bank: str, query: str) -> list[dict[str, str]]:
        payload = self._request(
            "POST",
            f"/v1/default/banks/{quote(bank, safe='')}/memories/recall",
            requestJson={"query": query, "budget": "low", "max_tokens": 2_048},
        )
        rawResults = payload.get("results", []) if isinstance(payload, dict) else []
        results: list[dict[str, str]] = []
        if not isinstance(rawResults, list):
            return results
        for item in rawResults[:MAX_RECALL_RESULTS]:
            if not isinstance(item, Mapping):
                continue
            sourceId = item.get("id")
            text = _boundedText(item.get("text"))
            if isinstance(sourceId, str) and sourceId and text is not None:
                results.append({"sourceId": sourceId, "text": text})
        return results

    def correct(self, bank: str, memoryId: str, correctedText: str) -> None:
        self._request(
            "PATCH",
            f"/v1/default/banks/{quote(bank, safe='')}/memories/"
            f"{quote(memoryId, safe='')}",
            requestJson={
                "text": correctedText,
                "reason": "corrected through local memory gateway",
            },
        )

    def deleteDocument(self, bank: str, documentId: str) -> None:
        self._request(
            "DELETE",
            f"/v1/default/banks/{quote(bank, safe='')}/documents/"
            f"{quote(documentId, safe='')}",
        )


class HonchoClient(_LocalHttpClient):
    def __init__(
        self,
        *,
        baseUrl: str = "http://127.0.0.1:8000/v3",
        workspace: str = DEFAULT_HONCHO_WORKSPACE,
        userPeer: str = DEFAULT_USER_PEER,
        token: str | None = None,
        http: HttpClientProtocol | None = None,
        maxResponseBytes: int = DEFAULT_MAX_HTTP_RESPONSE_BYTES,
    ) -> None:
        super().__init__(
            baseUrl=baseUrl,
            token=token,
            http=http,
            maxResponseBytes=maxResponseBytes,
        )
        if not isinstance(workspace, str) or not workspace:
            raise ValueError("workspace must be a non-empty string")
        if not isinstance(userPeer, str) or not userPeer:
            raise ValueError("userPeer must be a non-empty string")
        self._workspace = workspace
        self._userPeer = userPeer

    def addTurn(
        self,
        *,
        sessionId: str,
        agentPeer: str,
        userText: str,
        assistantText: str,
        completedAt: str,
    ) -> list[str]:
        payload = self._request(
            "POST",
            f"/workspaces/{quote(self._workspace, safe='')}/sessions/"
            f"{quote(sessionId, safe='')}/messages",
            requestJson={
                "messages": [
                    {
                        "content": userText,
                        "peer_id": self._userPeer,
                        "created_at": completedAt,
                    },
                    {
                        "content": assistantText,
                        "peer_id": agentPeer,
                        "created_at": completedAt,
                    },
                ]
            },
        )
        return self._messageIds(payload, 2)

    def addCorrection(
        self,
        *,
        sessionId: str,
        correctedText: str,
        completedAt: str,
    ) -> list[str]:
        payload = self._request(
            "POST",
            f"/workspaces/{quote(self._workspace, safe='')}/sessions/"
            f"{quote(sessionId, safe='')}/messages",
            requestJson={
                "messages": [
                    {
                        "content": correctedText,
                        "peer_id": self._userPeer,
                        "created_at": completedAt,
                        "metadata": {"kind": "correction"},
                    }
                ]
            },
        )
        return self._messageIds(payload, 1)

    def recall(self, query: str) -> list[dict[str, str]]:
        payload = self._request(
            "GET",
            f"/workspaces/{quote(self._workspace, safe='')}/peers/"
            f"{quote(self._userPeer, safe='')}/context",
            requestParams={
                "search_query": query,
                "search_top_k": 8,
                "max_conclusions": 12,
                "include_most_frequent": "true",
            },
        )
        representation = (
            _boundedText(payload.get("representation"))
            if isinstance(payload, dict)
            else None
        )
        if representation is None:
            return []
        return [{"sourceId": f"honcho:{self._userPeer}", "text": representation}]

    @staticmethod
    def _messageIds(payload: object, expectedCount: int) -> list[str]:
        if not isinstance(payload, list) or len(payload) != expectedCount:
            raise MemoryServiceError("memory response does not match the batch")
        messageIds: list[str] = []
        for item in payload:
            if not isinstance(item, Mapping):
                raise MemoryServiceError("memory response does not match the batch")
            messageId = item.get("id")
            if not isinstance(messageId, str) or not messageId:
                raise MemoryServiceError("memory response does not match the batch")
            messageIds.append(messageId)
        if len(set(messageIds)) != expectedCount:
            raise MemoryServiceError("memory response does not match the batch")
        return messageIds


def documentIdFor(agentPeer: str, turnId: str) -> str:
    if agentPeer not in ALLOWED_AGENT_PEERS:
        raise ValueError("agentPeer is unsupported")
    if (
        not isinstance(turnId, str)
        or not _METADATA_ID_PATTERN.fullmatch(turnId)
        or _SECRET_ID_PATTERN.search(turnId)
    ):
        raise ValueError("turnId must be a strict metadata identifier")
    return f"gateway:{agentPeer}:{hashlib.sha256(turnId.encode('utf-8')).hexdigest()}"


def turnKeyFor(agentPeer: str, externalId: str) -> str:
    if agentPeer not in ALLOWED_AGENT_PEERS:
        raise ValueError("agentPeer is unsupported")
    if (
        not isinstance(externalId, str)
        or not _METADATA_ID_PATTERN.fullmatch(externalId)
        or _SECRET_ID_PATTERN.search(externalId)
    ):
        raise ValueError("external identifier must be strict metadata")
    digest = hashlib.sha256(f"{agentPeer}:{externalId}".encode()).hexdigest()
    return f"turn:{digest}"


def correctionKeyFor(bank: str, memoryId: str, correctionId: str) -> str:
    if bank not in _HINDSIGHT_BANKS:
        raise ValueError("bank is unsupported")
    if not isinstance(memoryId, str) or not memoryId:
        raise ValueError("memoryId must be a non-empty string")
    if (
        not isinstance(correctionId, str)
        or not _METADATA_ID_PATTERN.fullmatch(correctionId)
        or _SECRET_ID_PATTERN.search(correctionId)
    ):
        raise ValueError("external identifier must be strict metadata")
    # JSON encoding keeps the three parts unambiguous even when memoryId
    # contains separator characters.
    material = json.dumps([bank, memoryId, correctionId], separators=(",", ":"))
    return f"correction:{hashlib.sha256(material.encode('utf-8')).hexdigest()}"


@dataclass(frozen=True, slots=True)
class _PromotionCandidate:
    bank: str
    kind: str
    text: str


def _sentenceCandidates(text: str) -> Iterator[str]:
    start = 0
    for index, character in enumerate(text):
        if character in "\r\n":
            boundary = True
            end = index
        else:
            boundary = character in ".!?" and (
                index + 1 == len(text) or text[index + 1].isspace()
            )
            end = index + 1
        if not boundary:
            continue
        sentence = text[start:end].strip()
        if sentence:
            yield sentence
        start = index + 1
    sentence = text[start:].strip()
    if sentence:
        yield sentence


def _promotionCandidateFor(text: str) -> _PromotionCandidate | None:
    candidates: dict[int, _PromotionCandidate] = {}
    for sentence in _sentenceCandidates(text):
        if (
            len(sentence) > _MAX_PROMOTION_CHARS
            or len(sentence.encode("utf-8")) > _MAX_PROMOTION_BYTES
        ):
            continue
        clause = _EXPLICIT_MEMORY_PREFIX.sub("", sentence, count=1)
        if _CORRECTION_CLAUSE_PATTERN.search(clause):
            candidates.setdefault(
                0, _PromotionCandidate("experiences", "correction", sentence)
            )
        elif _RULE_CLAUSE_PATTERN.search(clause):
            candidates.setdefault(1, _PromotionCandidate("doctrine", "rule", sentence))
        elif _PREFERENCE_CLAUSE_PATTERN.search(clause):
            candidates.setdefault(
                2, _PromotionCandidate("doctrine", "preference", sentence)
            )
    return candidates[min(candidates)] if candidates else None


def _promotionFor(text: str) -> tuple[str, str] | None:
    candidate = _promotionCandidateFor(text)
    return (candidate.bank, candidate.kind) if candidate is not None else None


def doctrineCandidatesFrom(
    receipts: ReceiptStoreProtocol, limit: int = 100
) -> list[dict[str, object]]:
    """List queued doctrine candidates from receipt metadata alone.

    Reads only the content-free receipt store: no journal decrypt, no key
    access, and no vendor call. A turn whose deletion has started is not a
    candidate even while its backend row still reads confirmation_required,
    because approval is refused for it and forget will cancel the row.
    """
    if not isinstance(limit, int) or isinstance(limit, bool):
        raise ValueError(  # noqa: TRY004 - CLI contract maps ValueError to input_error
            "limit must be a bounded positive integer"
        )
    summaries = receipts.listByStatus(
        backendStatus="confirmation_required", limit=limit
    )
    candidates: list[dict[str, object]] = []
    for summary in summaries:
        if getattr(summary, "deletionState", None) != "active":
            continue
        row = next(
            (
                backend
                for backend in getattr(summary, "backends", ())
                if getattr(backend, "backend", None) == "hindsight"
            ),
            None,
        )
        if (
            row is None
            or getattr(row, "status", None) != "confirmation_required"
            or getattr(row, "bank", None) != "doctrine"
        ):
            continue
        candidates.append(
            {
                "turnKey": summary.turnId,
                "documentId": getattr(row, "backendId", None),
                "bank": "doctrine",
                "kind": getattr(row, "kind", None),
                "recordedAt": getattr(row, "createdAt", None),
            }
        )
    return candidates


class MemoryGateway:
    """Coordinate filtering, encrypted storage, and local memory services."""

    def __init__(
        self,
        *,
        contentFilter: ContentFilter,
        journal: JournalProtocol,
        receiptStore: ReceiptStoreProtocol,
        hindsight: HindsightProtocol,
        honcho: HonchoProtocol | None = None,
        honchoCaptureEnabled: bool = False,
        userPeer: str = DEFAULT_USER_PEER,
    ) -> None:
        if honchoCaptureEnabled and (
            honcho is None or not bool(getattr(honcho, "authenticated", False))
        ):
            raise ValueError("Honcho capture requires an authenticated local client")
        if not isinstance(userPeer, str) or not userPeer:
            raise ValueError("userPeer must be a non-empty string")
        self._filter = contentFilter
        self._journal = journal
        self._receipts = receiptStore
        self._hindsight = hindsight
        self._honcho = honcho
        self._userPeer = userPeer
        self._honchoCaptureEnabled = honchoCaptureEnabled

    def rememberCompletedTurn(
        self, turn: CompletedTurn | Mapping[str, object]
    ) -> dict[str, object]:
        claims: list[tuple[str, str, str]] = []
        try:
            return self._rememberCompletedTurn(turn, claims)
        finally:
            self._releaseClaims(claims)

    def _rememberCompletedTurn(
        self,
        turn: CompletedTurn | Mapping[str, object],
        claims: list[tuple[str, str, str]],
    ) -> dict[str, object]:
        completedTurn = (
            turn if isinstance(turn, CompletedTurn) else CompletedTurn.fromMapping(turn)
        )
        turnKey = turnKeyFor(completedTurn.agentPeer, completedTurn.turnId)
        existingReceipt = self._receipts.get(turnKey)
        if existingReceipt is not None and getattr(
            existingReceipt, "deletionState", None
        ) in {"deletion_pending", "deleted"}:
            return {"turnKey": turnKey, "status": "deleted"}
        userResult = self._filter.scan(completedTurn.userText)
        assistantResult = self._filter.scan(completedTurn.assistantText)
        filterAction = self._combinedAction(userResult, assistantResult)
        findingSummary = self._findingSummary(userResult, assistantResult)
        contentHash = self._contentHash(completedTurn)
        reserved = self._receipts.reserve(
            turnKey,
            contentHash,
            policyVersion=POLICY_VERSION,
            filterVersion=userResult.filterVersion,
            filterAction=filterAction.value,
            findingSummary=findingSummary,
            agentPeer=completedTurn.agentPeer,
        )
        stageReceipt = self._receipts.get(turnKey)
        if stageReceipt is None:
            raise RuntimeError("reserved turn has no receipt")
        claimToken = self._receipts.claimStage(turnKey, "mutate")
        if claimToken is None:
            return {"turnKey": turnKey, "status": "in_progress"}
        claims.append((turnKey, "mutate", claimToken))

        def finish(receipt: dict[str, object]) -> dict[str, object]:
            return receipt

        stageReceipt = self._receipts.get(turnKey)
        if stageReceipt is None:
            raise RuntimeError("claimed turn has no receipt")
        # Re-check under the exclusive mutation claim: a forget may have
        # completed between the pre-claim check and the claim acquisition.
        if getattr(stageReceipt, "deletionState", None) in {
            "deletion_pending",
            "deleted",
        }:
            return finish({"turnKey": turnKey, "status": "deleted"})
        if self._receipts.pendingMutation(turnKey) is not None:
            pendingReceipt: dict[str, object] = {
                "turnKey": turnKey,
                "status": "explicit_recovery_required",
            }
            pendingHindsight = self._backendReceipt(stageReceipt, "hindsight")
            if pendingHindsight is not None:
                pendingReceipt["hindsight"] = {
                    "status": getattr(pendingHindsight, "status", "upsert_unconfirmed"),
                    "documentId": getattr(pendingHindsight, "backendId", ""),
                    "bank": getattr(pendingHindsight, "bank", None),
                }
            pendingHoncho = self._backendReceipt(stageReceipt, "honcho")
            if pendingHoncho is not None:
                pendingReceipt["honcho"] = {
                    "status": getattr(pendingHoncho, "status", "attempted_unconfirmed"),
                    "backendId": getattr(pendingHoncho, "backendId", ""),
                }
            return finish(pendingReceipt)
        initialStatus = stageReceipt.status
        performedWork = reserved

        if filterAction is FilterAction.QUARANTINED:
            if reserved:
                self._receipts.setStatus(
                    turnKey,
                    "quarantined",
                    stage="mutate",
                    claimToken=claimToken,
                )
            return finish(
                {
                    "turnKey": turnKey,
                    "status": "quarantined" if reserved else "duplicate",
                    "filterAction": filterAction.value,
                    "findingSummary": findingSummary,
                }
            )

        assert userResult.text is not None
        assert assistantResult.text is not None
        record = {
            **asdict(completedTurn),
            "recordId": turnKey,
            "userPeer": self._userPeer,
            "userText": userResult.text,
            "assistantText": assistantResult.text,
        }
        try:
            self._renewClaim(turnKey, "mutate", claimToken)
            existingRecord = self._journal.get(turnKey)
            journalAttempt: str | None = None
            if existingRecord is None:
                journalAttempt = self._receipts.beginMutation(
                    turnKey,
                    "journal_append",
                    stage="mutate",
                    claimToken=claimToken,
                )
                try:
                    journalRecordId = self._journal.append(record)
                except Exception:
                    # The local append call has returned. Re-reading the journal
                    # settles whether it committed before the error; either result
                    # proves that this call cannot write later.
                    self._renewClaim(turnKey, "mutate", claimToken)
                    self._journal.get(turnKey)
                    self._receipts.completeMutation(
                        turnKey,
                        journalAttempt,
                        stage="mutate",
                        claimToken=claimToken,
                    )
                    raise
                performedWork = True
            else:
                journalRecordId = turnKey
            self._renewClaim(turnKey, "mutate", claimToken)
            if journalAttempt is not None:
                self._receipts.completeMutation(
                    turnKey,
                    journalAttempt,
                    stage="mutate",
                    claimToken=claimToken,
                )
        except Exception:  # noqa: BLE001 - return a bounded failure to the agent
            self._receipts.setStatus(
                turnKey,
                "capture_failed",
                stage="mutate",
                claimToken=claimToken,
            )
            return finish(
                {
                    "turnKey": turnKey,
                    "status": "capture_failed",
                    "filterAction": filterAction.value,
                }
            )
        if initialStatus in {"reserved", "capture_failed"}:
            self._receipts.setStatus(
                turnKey,
                "journaled",
                stage="mutate",
                claimToken=claimToken,
            )
            performedWork = True

        backendErrors = False
        hindsightRecoveryRequired = False
        promotion = _promotionCandidateFor(userResult.text)
        promotionDemoted = (
            promotion is not None
            and self._filter.hasEmbeddedCredentialValue(promotion.text)
        )
        if promotionDemoted:
            promotion = None
        documentId = documentIdFor(completedTurn.agentPeer, completedTurn.turnId)
        hindsightStatus: dict[str, str] | None = None
        # Set while a doctrine candidate is withheld from Hindsight: queued for
        # the owner, or declined by the owner. Either way nothing left the
        # journal, so the receipt label is computed as if no promotion existed.
        doctrineWithheld = False
        if promotion is not None:
            bank, kind = promotion.bank, promotion.kind
            tags = ["automatic", kind, f"agent:{completedTurn.agentPeer}"]
            hindsightReceipt = self._backendReceipt(stageReceipt, "hindsight")
            if hindsightReceipt is None:
                hindsightState = "new"
            else:
                if hindsightReceipt.bank not in {None, bank}:
                    raise RuntimeError("persisted Hindsight bank does not match policy")
                hindsightState = hindsightReceipt.status
            if hindsightState in {
                "deleted",
                "delete_unconfirmed",
                "delete_hard_rejected",
            }:
                # A concurrent forget reached the backend after the deletion-state
                # check above; never write forgotten content back to Hindsight.
                return finish({"turnKey": turnKey, "status": "deleted"})
            if bank == "doctrine" and hindsightState in {
                "new",
                "confirmation_required",
            }:
                if hindsightReceipt is None:
                    self._receipts.recordBackend(
                        turnKey,
                        "hindsight",
                        documentId,
                        "confirmation_required",
                        bank=bank,
                        kind=kind,
                        stage="mutate",
                        claimToken=claimToken,
                    )
                doctrineWithheld = True
                hindsightStatus = {
                    "status": "confirmation_required",
                    "documentId": documentId,
                    "bank": bank,
                    "kind": kind,
                }
            elif hindsightState == "owner_rejected":
                # The owner declined this candidate through the approval
                # consumer; a repeated capture must never write it automatically.
                doctrineWithheld = True
                hindsightStatus = {
                    "status": "owner_rejected",
                    "documentId": documentId,
                    "bank": bank,
                    "kind": kind,
                }
            elif hindsightState in {"stored", f"stored:{bank}"}:
                hindsightStatus = {
                    "status": "stored",
                    "documentId": documentId,
                    "bank": bank,
                }
            elif hindsightState == "hard_rejected":
                backendErrors = True
                hindsightStatus = {
                    "status": "hard_rejected",
                    "documentId": documentId,
                    "bank": bank,
                }
            else:
                self._renewClaim(turnKey, "mutate", claimToken)
                hindsightAttempt = self._receipts.beginMutation(
                    turnKey,
                    "hindsight_retain",
                    stage="mutate",
                    claimToken=claimToken,
                )
                if hindsightReceipt is None:
                    self._receipts.recordBackend(
                        turnKey,
                        "hindsight",
                        documentId,
                        "intended",
                        bank=bank,
                        stage="mutate",
                        claimToken=claimToken,
                    )
                try:
                    self._hindsight.retain(
                        bank=bank,
                        text=promotion.text,
                        documentId=documentId,
                        timestamp=completedTurn.completedAt,
                        tags=tags,
                    )
                    self._renewClaim(turnKey, "mutate", claimToken)
                    performedWork = True
                    self._receipts.recordBackend(
                        turnKey,
                        "hindsight",
                        documentId,
                        "stored",
                        bank=bank,
                        stage="mutate",
                        claimToken=claimToken,
                    )
                    self._receipts.completeMutation(
                        turnKey,
                        hindsightAttempt,
                        stage="mutate",
                        claimToken=claimToken,
                    )
                    hindsightStatus = {
                        "status": "stored",
                        "documentId": documentId,
                        "bank": bank,
                    }
                except MemoryRejectedError:
                    backendErrors = True
                    self._renewClaim(turnKey, "mutate", claimToken)
                    self._receipts.recordBackend(
                        turnKey,
                        "hindsight",
                        documentId,
                        "hard_rejected",
                        bank=bank,
                        stage="mutate",
                        claimToken=claimToken,
                    )
                    self._receipts.completeMutation(
                        turnKey,
                        hindsightAttempt,
                        stage="mutate",
                        claimToken=claimToken,
                    )
                    hindsightStatus = {
                        "status": "hard_rejected",
                        "documentId": documentId,
                        "bank": bank,
                    }
                except Exception:  # noqa: BLE001 - deterministic upsert may retry
                    backendErrors = True
                    hindsightRecoveryRequired = True
                    self._receipts.recordBackend(
                        turnKey,
                        "hindsight",
                        documentId,
                        "upsert_unconfirmed",
                        bank=bank,
                        stage="mutate",
                        claimToken=claimToken,
                    )
                    hindsightStatus = {
                        "status": "upsert_unconfirmed",
                        "documentId": documentId,
                        "bank": bank,
                    }

        honchoStatus: dict[str, str] | None = None
        honchoRecoveryRequired = False
        honchoCaptureAllowed = self._honchoCaptureEnabled and not promotionDemoted
        if honchoCaptureAllowed and not hindsightRecoveryRequired:
            honchoReceipt = self._backendReceipt(stageReceipt, "honcho")
            if honchoReceipt is not None and honchoReceipt.status == "stored":
                honchoStatus = {
                    "status": "stored",
                    "backendId": honchoReceipt.backendId,
                }
            elif honchoReceipt is not None:
                honchoRecoveryRequired = True
                honchoStatus = {
                    "status": "attempted_unconfirmed",
                    "backendId": honchoReceipt.backendId,
                }
            else:
                backendId = f"batch:{turnKey}"
                self._renewClaim(turnKey, "mutate", claimToken)
                honchoAttempt = self._receipts.beginMutation(
                    turnKey,
                    "honcho_add",
                    stage="mutate",
                    claimToken=claimToken,
                )
                self._receipts.recordBackend(
                    turnKey,
                    "honcho",
                    backendId,
                    "attempted_unconfirmed",
                    stage="mutate",
                    claimToken=claimToken,
                )
                try:
                    messageIds = self._honcho.addTurn(
                        sessionId=completedTurn.sessionId,
                        agentPeer=completedTurn.agentPeer,
                        userText=userResult.text,
                        assistantText=assistantResult.text,
                        completedAt=completedTurn.completedAt,
                    )
                    self._renewClaim(turnKey, "mutate", claimToken)
                    performedWork = True
                    _ = messageIds
                    self._receipts.recordBackend(
                        turnKey,
                        "honcho",
                        backendId,
                        "stored",
                        stage="mutate",
                        claimToken=claimToken,
                    )
                    self._receipts.completeMutation(
                        turnKey,
                        honchoAttempt,
                        stage="mutate",
                        claimToken=claimToken,
                    )
                    honchoStatus = {"status": "stored", "backendId": backendId}
                except Exception:  # noqa: BLE001 - outcome may be uncertain
                    honchoRecoveryRequired = True
                    honchoStatus = {
                        "status": "attempted_unconfirmed",
                        "backendId": backendId,
                    }

        if honchoRecoveryRequired or hindsightRecoveryRequired:
            status = "explicit_recovery_required"
        elif backendErrors:
            status = "stored_with_backend_errors"
        elif (promotion is None or doctrineWithheld) and not honchoCaptureAllowed:
            status = "stored_journal_only"
        else:
            status = "stored"
        if status != initialStatus:
            self._receipts.setStatus(
                turnKey, status, stage="mutate", claimToken=claimToken
            )
        if not performedWork and status in {"stored", "stored_journal_only"}:
            return finish({"turnKey": turnKey, "status": "duplicate"})
        receipt: dict[str, object] = {
            "turnKey": turnKey,
            "status": status,
            "filterAction": filterAction.value,
            "journalRecordId": journalRecordId,
        }
        if hindsightStatus is not None:
            receipt["hindsight"] = hindsightStatus
        if honchoStatus is not None:
            receipt["honcho"] = honchoStatus
        return finish(receipt)

    def recall(self, query: str) -> dict[str, object]:
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be a non-empty string")
        queryResult = self._filter.scan(query[:MAX_QUERY_CHARS])
        if not queryResult.accepted or queryResult.text is None:
            raise ValueError("query did not pass the local content filter")
        safeQuery = queryResult.text
        honchoSection: dict[str, object] = {"results": [], "error": "disabled"}
        # The two services are independent, so they run side by side; the
        # Hindsight banks are one serial job (see _recallHindsightBanks).
        with ThreadPoolExecutor(max_workers=2) as executor:
            hindsightWork = executor.submit(self._recallHindsightBanks, safeQuery)
            honchoWork = (
                executor.submit(self._honcho.recall, safeQuery)
                if self._honcho is not None
                else None
            )
            hindsightSections = hindsightWork.result()
            if honchoWork is not None:
                try:
                    honchoResults: list[dict[str, str]] | None = honchoWork.result()
                except Exception:  # noqa: BLE001 - return only a stable error code
                    honchoResults = None
                honchoSection = {
                    "results": honchoResults or [],
                    "error": None if honchoResults is not None else "unavailable",
                }
        return {"hindsight": hindsightSections, "honcho": honchoSection}

    def _recallHindsightBanks(self, query: str) -> dict[str, dict[str, object]]:
        """Recall every Hindsight bank with at most one request in flight.

        Hindsight runs its local embedding and reranker models on the Metal
        device from a shared thread pool without serializing them. During the
        2026-09-01 activation canary, this gateway's first recall after a
        Hindsight restart fanned three bank recalls out at once; the three
        first-use model calls raced inside PyTorch's MPS shader cache, all
        three hung past the request timeout (every bank came back
        "unavailable"), and the service later died with SIGSEGV. One request
        at a time keeps this gateway from being that trigger.

        A request that ends unconfirmed (timeout, connection failure, or a
        5xx) may still be executing on the server, so the remaining banks are
        reported unavailable instead of being sent behind it. A request the
        server answered with a rejection or a malformed body leaves nothing
        running, so the next bank still proceeds.
        """
        sections: dict[str, dict[str, object]] = {
            bank: {"results": [], "error": "unavailable"} for bank in _HINDSIGHT_BANKS
        }
        for bank in _HINDSIGHT_BANKS:
            try:
                results = self._hindsight.recall(bank, query)
            except MemoryUnconfirmedError:
                break
            except Exception:  # noqa: BLE001, S112 - the bank keeps its stable
                # "unavailable" entry; nothing here may reach a log
                continue
            sections[bank] = {"results": results or [], "error": None}
        return sections

    def correctMemory(
        self,
        *,
        correctionId: str,
        bank: str,
        memoryId: str,
        correctedText: str,
        sessionId: str | None = None,
        completedAt: str | None = None,
    ) -> dict[str, object]:
        claims: list[tuple[str, str, str]] = []
        try:
            return self._correctMemory(
                claims=claims,
                correctionId=correctionId,
                bank=bank,
                memoryId=memoryId,
                correctedText=correctedText,
                sessionId=sessionId,
                completedAt=completedAt,
            )
        finally:
            self._releaseClaims(claims)

    def _correctMemory(
        self,
        *,
        claims: list[tuple[str, str, str]],
        correctionId: str,
        bank: str,
        memoryId: str,
        correctedText: str,
        sessionId: str | None = None,
        completedAt: str | None = None,
    ) -> dict[str, object]:
        if not isinstance(correctedText, str) or not correctedText.strip():
            raise ValueError("correctedText must be non-empty text")
        correctionKey = correctionKeyFor(bank, memoryId, correctionId)
        if sessionId is not None:
            _validateMetadataIdentifier("sessionId", sessionId)
        if completedAt is not None:
            _validateCompletedAt(completedAt)
        if bank not in _HINDSIGHT_BANKS:
            raise ValueError("bank is unsupported")
        if not isinstance(memoryId, str) or not memoryId:
            raise ValueError("memoryId must be a non-empty string")
        result = self._filter.scan(correctedText)
        correctionHash = hashlib.sha256(
            json.dumps(
                {
                    "bank": bank,
                    "memoryId": memoryId,
                    "text": correctedText,
                    "sessionId": sessionId,
                    "completedAt": completedAt,
                },
                sort_keys=True,
                separators=(",", ":"),
            ).encode()
        ).hexdigest()
        reserved = self._receipts.reserve(
            correctionKey,
            correctionHash,
            policyVersion=POLICY_VERSION,
            filterVersion=result.filterVersion,
            filterAction=result.action.value,
            findingSummary=self._findingSummary(result),
        )
        if not result.accepted or result.text is None:
            if reserved:
                quarantineClaim = self._receipts.claimStage(correctionKey, "correct")
                if quarantineClaim is None:
                    return {"correctionKey": correctionKey, "status": "in_progress"}
                try:
                    self._receipts.setStatus(
                        correctionKey,
                        "quarantined",
                        stage="correct",
                        claimToken=quarantineClaim,
                    )
                finally:
                    self._receipts.releaseStage(
                        correctionKey, "correct", quarantineClaim
                    )
            return {
                "correctionKey": correctionKey,
                "status": "quarantined",
                "filterAction": result.action.value,
                "findingSummary": self._findingSummary(result),
            }
        receipt = self._receipts.get(correctionKey)
        if receipt is None:
            raise RuntimeError("reserved correction has no receipt")
        claimToken = self._receipts.claimStage(correctionKey, "correct")
        if claimToken is None:
            return {"correctionKey": correctionKey, "status": "in_progress"}
        claims.append((correctionKey, "correct", claimToken))

        def finish(response: dict[str, object]) -> dict[str, object]:
            return response

        hindsightReceipt = self._backendReceipt(receipt, "hindsight_correction")
        if hindsightReceipt is None:
            self._receipts.recordBackend(
                correctionKey,
                "hindsight_correction",
                memoryId,
                "intended",
                bank=bank,
                stage="correct",
                claimToken=claimToken,
            )
            hindsightState = "intended"
        else:
            hindsightState = hindsightReceipt.status
        if hindsightState == "stored":
            hindsightResult = {"status": "updated", "sourceId": memoryId}
        elif hindsightState == "hard_rejected":
            hindsightResult = {"status": "hard_rejected", "sourceId": memoryId}
        elif hindsightState == "target_absent":
            hindsightResult = {"status": "target_absent", "sourceId": memoryId}
        else:
            try:
                self._renewClaim(correctionKey, "correct", claimToken)
                self._hindsight.correct(bank, memoryId, result.text)
                self._renewClaim(correctionKey, "correct", claimToken)
                self._receipts.recordBackend(
                    correctionKey,
                    "hindsight_correction",
                    memoryId,
                    "stored",
                    bank=bank,
                    stage="correct",
                    claimToken=claimToken,
                )
                hindsightResult = {"status": "updated", "sourceId": memoryId}
            except MemoryNotFoundError:
                # The vendor PATCH route 404s only for an absent memory id (an
                # observation-type recall id included); retrying cannot succeed.
                self._receipts.recordBackend(
                    correctionKey,
                    "hindsight_correction",
                    memoryId,
                    "target_absent",
                    bank=bank,
                    stage="correct",
                    claimToken=claimToken,
                )
                hindsightResult = {"status": "target_absent", "sourceId": memoryId}
            except MemoryRejectedError:
                self._receipts.recordBackend(
                    correctionKey,
                    "hindsight_correction",
                    memoryId,
                    "hard_rejected",
                    bank=bank,
                    stage="correct",
                    claimToken=claimToken,
                )
                hindsightResult = {"status": "hard_rejected", "sourceId": memoryId}
            except Exception:  # noqa: BLE001 - deterministic PATCH may retry
                self._receipts.recordBackend(
                    correctionKey,
                    "hindsight_correction",
                    memoryId,
                    "upsert_unconfirmed",
                    bank=bank,
                    stage="correct",
                    claimToken=claimToken,
                )
                hindsightResult = {
                    "status": "upsert_unconfirmed",
                    "sourceId": memoryId,
                }

        honchoResult: dict[str, object] = {"status": "disabled"}
        if self._honchoCaptureEnabled and sessionId is not None:
            honchoReceipt = self._backendReceipt(receipt, "honcho_correction")
            if honchoReceipt is not None and honchoReceipt.status == "stored":
                honchoResult = {"status": "stored"}
            elif honchoReceipt is not None:
                honchoResult = {"status": "attempted_unconfirmed"}
            else:
                attemptedId = (
                    f"honcho:{hashlib.sha256(correctionKey.encode()).hexdigest()}"
                )
                self._receipts.recordBackend(
                    correctionKey,
                    "honcho_correction",
                    attemptedId,
                    "attempted_unconfirmed",
                    stage="correct",
                    claimToken=claimToken,
                )
                correctionTime = completedAt or datetime.now(UTC).isoformat()
                try:
                    self._renewClaim(correctionKey, "correct", claimToken)
                    messageIds = self._honcho.addCorrection(
                        sessionId=sessionId,
                        correctedText=result.text,
                        completedAt=correctionTime,
                    )
                    self._renewClaim(correctionKey, "correct", claimToken)
                    _ = messageIds
                    self._receipts.recordBackend(
                        correctionKey,
                        "honcho_correction",
                        attemptedId,
                        "stored",
                        stage="correct",
                        claimToken=claimToken,
                    )
                    honchoResult = {"status": "stored"}
                except Exception:  # noqa: BLE001 - outcome may be uncertain
                    honchoResult = {"status": "attempted_unconfirmed"}
        if honchoResult["status"] == "attempted_unconfirmed":
            status = "explicit_recovery_required"
        elif hindsightResult["status"] == "updated":
            status = "stored"
        else:
            status = "stored_with_backend_errors"
        if status != getattr(receipt, "status", None):
            self._receipts.setStatus(
                correctionKey, status, stage="correct", claimToken=claimToken
            )
        return finish(
            {
                "correctionKey": correctionKey,
                "status": status,
                "filterAction": result.action.value,
                "hindsight": hindsightResult,
                "honcho": honchoResult,
            }
        )

    def forgetMemory(
        self,
        *,
        turnId: str,
        agentPeer: str,
        bank: str | None = None,
    ) -> dict[str, object]:
        claims: list[tuple[str, str, str]] = []
        try:
            return self._forgetMemory(
                claims=claims, turnId=turnId, agentPeer=agentPeer, bank=bank
            )
        finally:
            self._releaseClaims(claims)

    def _forgetMemory(
        self,
        *,
        claims: list[tuple[str, str, str]],
        turnId: str,
        agentPeer: str,
        bank: str | None = None,
    ) -> dict[str, object]:
        turnKey = turnKeyFor(agentPeer, turnId)
        receipt = self._receipts.get(turnKey)
        if receipt is None:
            raise ValueError("turnId has no receipt")
        persistedPeer = getattr(receipt, "agentPeer", None)
        if persistedPeer is not None and persistedPeer != agentPeer:
            raise ValueError("agentPeer does not match the persisted receipt")
        claimToken = self._receipts.claimStage(turnKey, "mutate")
        if claimToken is None:
            return {"turnKey": turnKey, "status": "in_progress"}
        claims.append((turnKey, "mutate", claimToken))
        # Every decision below reads the receipt as it stands under the
        # exclusive mutation claim, not the pre-claim snapshot.
        refreshedReceipt = self._receipts.get(turnKey)
        if refreshedReceipt is not None:
            receipt = refreshedReceipt
        hindsightReceipt = self._backendReceipt(receipt, "hindsight")
        expectedDocumentId = documentIdFor(agentPeer, turnId)
        persistedDocumentId = getattr(hindsightReceipt, "backendId", None)
        if (
            persistedDocumentId is not None
            and persistedDocumentId != expectedDocumentId
        ):
            raise ValueError("agentPeer does not match the persisted document")
        documentId = persistedDocumentId or expectedDocumentId
        intendedBank = self._bankFromReceipt(receipt)
        if bank is not None and intendedBank is not None and bank != intendedBank:
            raise ValueError("bank does not match the persisted receipt")
        if intendedBank is not None and intendedBank not in _HINDSIGHT_BANKS:
            raise ValueError("bank is unsupported")

        def finish(result: dict[str, object]) -> dict[str, object]:
            return result

        if getattr(receipt, "deletionState", None) == "deleted":
            return finish(
                {
                    "turnKey": turnKey,
                    "status": "deletion_recorded",
                    "hindsight": {"status": "already_processed"},
                    "journal": {"status": "already_processed"},
                    "honcho": {
                        "status": (
                            "unsupported_exactly"
                            if self._backendReceipt(receipt, "honcho") is not None
                            else "not_applicable"
                        )
                    },
                }
            )
        self._receipts.markDeletion(
            turnKey,
            "deletion_pending",
            stage="mutate",
            claimToken=claimToken,
        )

        unresolvedBackend = next(
            (
                backend
                for backend in getattr(receipt, "backends", ())
                if getattr(backend, "status", None)
                in {"intended", "upsert_unconfirmed", "attempted_unconfirmed"}
            ),
            None,
        )
        if (
            self._receipts.pendingMutation(turnKey) is not None
            or unresolvedBackend is not None
        ):
            hindsightPending = getattr(hindsightReceipt, "status", None)
            honchoReceipt = self._backendReceipt(receipt, "honcho")
            return finish(
                self._pendingForgetReceipt(
                    turnKey,
                    documentId,
                    intendedBank,
                    (
                        hindsightPending
                        if isinstance(hindsightPending, str)
                        else "not_applicable"
                    ),
                    "not_started",
                    honchoStatus=(
                        getattr(honchoReceipt, "status", "not_applicable")
                        if honchoReceipt is not None
                        else "not_applicable"
                    ),
                )
            )

        try:
            self._renewClaim(turnKey, "mutate", claimToken)
            tombstoned = bool(self._journal.tombstone(turnKey))
            self._renewClaim(turnKey, "mutate", claimToken)
        except Exception:  # noqa: BLE001 - preserve pending state for retry
            return finish(
                self._pendingForgetReceipt(
                    turnKey, documentId, intendedBank, "unavailable", "not_started"
                )
            )
        # A definitive False means the journal holds neither a live record nor a
        # tombstone for this turn (never journaled, e.g. quarantined), so the
        # journal step is already satisfied and the deletion can complete.
        journalTargetMissing = not tombstoned

        if intendedBank is None or getattr(hindsightReceipt, "status", None) in {
            "target_absent",
            "owner_rejected",
        }:
            # Neither state ever produced a Hindsight document: target_absent
            # is a cancelled queue entry and owner_rejected a declined one.
            hindsightStatus = "not_applicable"
        elif getattr(hindsightReceipt, "status", None) == "confirmation_required":
            self._renewClaim(turnKey, "mutate", claimToken)
            self._receipts.recordBackend(
                turnKey,
                "hindsight",
                documentId,
                "target_absent",
                bank=intendedBank,
                stage="mutate",
                claimToken=claimToken,
            )
            hindsightStatus = "not_applicable"
        elif getattr(hindsightReceipt, "status", None) == "deleted":
            hindsightStatus = "deleted"
        elif getattr(hindsightReceipt, "status", None) == "delete_hard_rejected":
            return finish(
                self._pendingForgetReceipt(
                    turnKey,
                    documentId,
                    intendedBank,
                    "delete_hard_rejected",
                    "not_started",
                )
            )
        else:
            try:
                self._renewClaim(turnKey, "mutate", claimToken)
                self._hindsight.deleteDocument(intendedBank, documentId)
                self._renewClaim(turnKey, "mutate", claimToken)
                self._receipts.recordBackend(
                    turnKey,
                    "hindsight",
                    documentId,
                    "deleted",
                    bank=intendedBank,
                    stage="mutate",
                    claimToken=claimToken,
                )
                hindsightStatus = "deleted"
            except MemoryNotFoundError:
                self._receipts.recordBackend(
                    turnKey,
                    "hindsight",
                    documentId,
                    "deleted",
                    bank=intendedBank,
                    stage="mutate",
                    claimToken=claimToken,
                )
                hindsightStatus = "deleted"
            except MemoryRejectedError:
                self._receipts.recordBackend(
                    turnKey,
                    "hindsight",
                    documentId,
                    "delete_hard_rejected",
                    bank=intendedBank,
                    stage="mutate",
                    claimToken=claimToken,
                )
                return finish(
                    self._pendingForgetReceipt(
                        turnKey,
                        documentId,
                        intendedBank,
                        "delete_hard_rejected",
                        "not_started",
                    )
                )
            except Exception:  # noqa: BLE001 - deterministic delete may retry
                self._receipts.recordBackend(
                    turnKey,
                    "hindsight",
                    documentId,
                    "delete_unconfirmed",
                    bank=intendedBank,
                    stage="mutate",
                    claimToken=claimToken,
                )
                return finish(
                    self._pendingForgetReceipt(
                        turnKey,
                        documentId,
                        intendedBank,
                        "delete_unconfirmed",
                        "not_started",
                    )
                )

        if journalTargetMissing:
            journalStatus = "not_found"
        else:
            try:
                self._renewClaim(turnKey, "mutate", claimToken)
                journalDeleted = bool(self._journal.purge(turnKey))
                self._renewClaim(turnKey, "mutate", claimToken)
                journalStatus = "deleted" if journalDeleted else "not_found"
            except Exception:  # noqa: BLE001 - completed delete is retained for retry
                return finish(
                    self._pendingForgetReceipt(
                        turnKey,
                        documentId,
                        intendedBank,
                        hindsightStatus,
                        "purge_unconfirmed",
                    )
                )

        if self._backendReceipt(receipt, "honcho") is None:
            # The receipt proves no Honcho write was ever attempted, so there
            # is nothing the exact-deletion limit applies to.
            honchoForgetStatus = "not_applicable"
        else:
            honchoForgetStatus = "unsupported_exactly"
            honchoBackendId = self._honchoBackendId(receipt) or turnKey
            self._receipts.recordBackend(
                turnKey,
                "honcho",
                honchoBackendId,
                "unsupported_exactly",
                stage="mutate",
                claimToken=claimToken,
            )
        self._receipts.markDeletion(
            turnKey, "deleted", stage="mutate", claimToken=claimToken
        )
        return finish(
            {
                "turnKey": turnKey,
                "status": "deletion_recorded",
                "hindsight": {
                    "status": hindsightStatus,
                    "documentId": documentId,
                    "bank": intendedBank,
                },
                "journal": {"status": journalStatus},
                "honcho": {"status": honchoForgetStatus},
            }
        )

    @staticmethod
    def _pendingForgetReceipt(
        turnKey: str,
        documentId: str,
        bank: str | None,
        hindsightStatus: str,
        journalStatus: str,
        *,
        honchoStatus: str = "unsupported_exactly",
    ) -> dict[str, object]:
        return {
            "turnKey": turnKey,
            "status": "partial_failure",
            "hindsight": {
                "status": hindsightStatus,
                "documentId": documentId,
                "bank": bank,
            },
            "journal": {"status": journalStatus},
            "honcho": {"status": honchoStatus},
        }

    # ------------------------------------------------------------------
    # Owner doctrine approval consumer (Q3 confirmation queue, consumer side)
    #
    # Automatic capture parks every policy-v2 rule or preference as a
    # content-free Hindsight receipt in confirmation_required and never calls
    # Hindsight for it. The two owner-initiated mutations below are the only
    # code that moves such a row. Both take the same exclusive `mutate` stage
    # claim remember and forget use, so a forget's cancellation and an approval
    # can never interleave, and approve opens a hindsight_retain mutation row
    # before the confirmation_required -> intended transition and before the
    # vendor call, exactly as the automatic retain does. Neither method is
    # reachable over MCP; see scripts/memoryGatewayMcp.py.
    # ------------------------------------------------------------------

    def listDoctrineCandidates(self, limit: int = 100) -> list[dict[str, object]]:
        """Content-free queue listing; reads receipt metadata only."""
        return doctrineCandidatesFrom(self._receipts, limit)

    def approveDoctrineCandidate(self, turnKey: str) -> dict[str, object]:
        claims: list[tuple[str, str, str]] = []
        try:
            return self._approveDoctrineCandidate(turnKey, claims)
        finally:
            self._releaseClaims(claims)

    def rejectDoctrineCandidate(
        self, turnKey: str, reasonCode: str
    ) -> dict[str, object]:
        claims: list[tuple[str, str, str]] = []
        try:
            return self._rejectDoctrineCandidate(turnKey, reasonCode, claims)
        finally:
            self._releaseClaims(claims)

    def _approveDoctrineCandidate(
        self, turnKey: str, claims: list[tuple[str, str, str]]
    ) -> dict[str, object]:
        _validateTurnKey(turnKey)
        claimed = self._claimDoctrineCandidate(turnKey, claims)
        if not isinstance(claimed, tuple):
            return claimed
        receipt, hindsightReceipt, claimToken = claimed
        detail = self._doctrineDetail(hindsightReceipt)
        documentId = getattr(hindsightReceipt, "backendId", None)
        bank = getattr(hindsightReceipt, "bank", None)
        kind = getattr(hindsightReceipt, "kind", None)
        persistedPeer = getattr(receipt, "agentPeer", None)
        if (
            not isinstance(documentId, str)
            or bank != "doctrine"
            or kind not in DOCTRINE_KINDS
        ):
            # A queue row without a persisted doctrine class is not a
            # well-formed candidate under the current contract; it can still
            # be rejected, never approved.
            return {"turnKey": turnKey, "status": "policy_mismatch", **detail}

        # Read-only re-verification under the claim. No mutation row exists
        # yet, so a refusal here leaves nothing behind that would need a
        # confirmed vendor result to clear.
        self._renewClaim(turnKey, "mutate", claimToken)
        try:
            record = self._journal.get(turnKey)
        except Exception:  # noqa: BLE001 - key or mount failure stays content-free
            return {"turnKey": turnKey, "status": "journal_unavailable", **detail}
        if record is None:
            return {"turnKey": turnKey, "status": "journal_record_missing", **detail}
        recordPeer = record.get("agentPeer")
        recordTurnId = record.get("turnId")
        completedAt = record.get("completedAt")
        userText = record.get("userText")
        try:
            # The stored record must be the exact turn this receipt and
            # document identifier were derived from.
            recordMatches = (
                isinstance(recordPeer, str)
                and isinstance(recordTurnId, str)
                and persistedPeer in {None, recordPeer}
                and turnKeyFor(recordPeer, recordTurnId) == turnKey
                and documentIdFor(recordPeer, recordTurnId) == documentId
                and _validateCompletedAt(completedAt) == completedAt
            )
        except (TypeError, ValueError):
            recordMatches = False
        if not recordMatches or not isinstance(userText, str):
            return {"turnKey": turnKey, "status": "record_mismatch", **detail}
        assert isinstance(recordPeer, str)
        assert isinstance(completedAt, str)
        # Re-run the current filter and policy against the stored text; the
        # persisted class must agree with what the policy selects today.
        scanned = self._filter.scan(userText)
        if not scanned.accepted or scanned.text is None:
            return {"turnKey": turnKey, "status": "filter_rejected", **detail}
        promotion = _promotionCandidateFor(scanned.text)
        if promotion is None or promotion.bank != bank or promotion.kind != kind:
            return {"turnKey": turnKey, "status": "policy_mismatch", **detail}
        if self._filter.hasEmbeddedCredentialValue(promotion.text):
            return {"turnKey": turnKey, "status": "secret_bearing", **detail}

        # State-changing section: mutation row first, then the intended
        # transition, then the single bounded vendor write.
        self._renewClaim(turnKey, "mutate", claimToken)
        hindsightAttempt = self._receipts.beginMutation(
            turnKey,
            "hindsight_retain",
            stage="mutate",
            claimToken=claimToken,
        )
        self._receipts.recordBackend(
            turnKey,
            "hindsight",
            documentId,
            "intended",
            bank=bank,
            kind=kind,
            stage="mutate",
            claimToken=claimToken,
        )
        tags = ["owner-approved", kind, f"agent:{recordPeer}"]
        try:
            self._hindsight.retain(
                bank=bank,
                text=promotion.text,
                documentId=documentId,
                timestamp=completedAt,
                tags=tags,
            )
            self._renewClaim(turnKey, "mutate", claimToken)
            self._receipts.recordBackend(
                turnKey,
                "hindsight",
                documentId,
                "stored",
                bank=bank,
                stage="mutate",
                claimToken=claimToken,
            )
            self._receipts.completeMutation(
                turnKey,
                hindsightAttempt,
                stage="mutate",
                claimToken=claimToken,
            )
            backendStatus = "stored"
            label = "stored"
        except MemoryRejectedError:
            self._renewClaim(turnKey, "mutate", claimToken)
            self._receipts.recordBackend(
                turnKey,
                "hindsight",
                documentId,
                "hard_rejected",
                bank=bank,
                stage="mutate",
                claimToken=claimToken,
            )
            self._receipts.completeMutation(
                turnKey,
                hindsightAttempt,
                stage="mutate",
                claimToken=claimToken,
            )
            backendStatus = "hard_rejected"
            label = "stored_with_backend_errors"
        except Exception:  # noqa: BLE001 - deterministic upsert may retry
            # The outcome is unknown; the mutation row stays open so forget
            # reports partial_failure and a second approve refuses until an
            # in-store confirmed result reconciles it.
            self._receipts.recordBackend(
                turnKey,
                "hindsight",
                documentId,
                "upsert_unconfirmed",
                bank=bank,
                stage="mutate",
                claimToken=claimToken,
            )
            backendStatus = "upsert_unconfirmed"
            label = "explicit_recovery_required"
        currentLabel = getattr(receipt, "status", None)
        if currentLabel in _DOCTRINE_LABEL_SOURCES and label != currentLabel:
            self._receipts.setStatus(
                turnKey, label, stage="mutate", claimToken=claimToken
            )
        return {"turnKey": turnKey, "status": backendStatus, **detail}

    def _rejectDoctrineCandidate(
        self,
        turnKey: str,
        reasonCode: str,
        claims: list[tuple[str, str, str]],
    ) -> dict[str, object]:
        _validateTurnKey(turnKey)
        if not isinstance(reasonCode, str) or reasonCode not in (
            DOCTRINE_REJECTION_REASONS
        ):
            raise ValueError("reasonCode is unsupported")
        claimed = self._claimDoctrineCandidate(turnKey, claims)
        if not isinstance(claimed, tuple):
            return claimed
        _receipt, hindsightReceipt, claimToken = claimed
        detail = self._doctrineDetail(hindsightReceipt)
        documentId = getattr(hindsightReceipt, "backendId", None)
        if not isinstance(documentId, str):
            return {"turnKey": turnKey, "status": "not_pending", **detail}
        # A local, atomic transition: no journal read, no vendor call, and no
        # mutation row. The encrypted journal record is untouched.
        self._renewClaim(turnKey, "mutate", claimToken)
        self._receipts.recordBackend(
            turnKey,
            "hindsight",
            documentId,
            "owner_rejected",
            bank=getattr(hindsightReceipt, "bank", None),
            rejectionReason=reasonCode,
            stage="mutate",
            claimToken=claimToken,
        )
        return {
            "turnKey": turnKey,
            "status": "owner_rejected",
            **detail,
            "reason": reasonCode,
        }

    def _claimDoctrineCandidate(
        self, turnKey: str, claims: list[tuple[str, str, str]]
    ) -> dict[str, object] | tuple[object, object, str]:
        """Take the mutate claim and re-read; refuse anything not approvable.

        Returns the refusal receipt, or (receipt, hindsight row, claim token)
        for a live confirmation_required doctrine row with no deletion in
        progress and no unresolved mutation.
        """
        if self._receipts.get(turnKey) is None:
            return {"turnKey": turnKey, "status": "not_found"}
        claimToken = self._receipts.claimStage(turnKey, "mutate")
        if claimToken is None:
            return {"turnKey": turnKey, "status": "in_progress"}
        claims.append((turnKey, "mutate", claimToken))
        # Every decision below reads the receipt as it stands under the
        # exclusive mutation claim, not the pre-claim snapshot.
        receipt = self._receipts.get(turnKey)
        if receipt is None:
            raise RuntimeError("claimed turn has no receipt")
        hindsightReceipt = self._backendReceipt(receipt, "hindsight")
        detail = self._doctrineDetail(hindsightReceipt)
        if getattr(receipt, "deletionState", None) in {
            "deletion_pending",
            "deleted",
        }:
            return {"turnKey": turnKey, "status": "deleted", **detail}
        if self._receipts.pendingMutation(turnKey) is not None:
            return {
                "turnKey": turnKey,
                "status": "explicit_recovery_required",
                **detail,
            }
        state = getattr(hindsightReceipt, "status", None)
        if state == "stored":
            return {"turnKey": turnKey, "status": "already_stored", **detail}
        if state == "owner_rejected":
            return {"turnKey": turnKey, "status": "already_rejected", **detail}
        if state != "confirmation_required":
            return {"turnKey": turnKey, "status": "not_pending", **detail}
        return receipt, hindsightReceipt, claimToken

    @staticmethod
    def _doctrineDetail(hindsightReceipt: object) -> dict[str, object]:
        if hindsightReceipt is None:
            return {}
        return {
            "documentId": getattr(hindsightReceipt, "backendId", None),
            "bank": getattr(hindsightReceipt, "bank", None),
            "kind": getattr(hindsightReceipt, "kind", None),
        }

    @staticmethod
    def _contentHash(turn: CompletedTurn) -> str:
        encoded = json.dumps(
            asdict(turn), sort_keys=True, separators=(",", ":"), ensure_ascii=False
        ).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()

    @staticmethod
    def _combinedAction(*results: FilterResult) -> FilterAction:
        actions = {result.action for result in results}
        if FilterAction.QUARANTINED in actions:
            return FilterAction.QUARANTINED
        if FilterAction.REDACTED in actions:
            return FilterAction.REDACTED
        return FilterAction.ACCEPTED

    @staticmethod
    def _findingSummary(*results: FilterResult) -> dict[str, int]:
        counts: Counter[str] = Counter()
        for result in results:
            counts.update({finding.kind: finding.count for finding in result.findings})
        return dict(sorted(counts.items()))

    @staticmethod
    def _backendReceipt(receipt: object, backendName: str) -> object | None:
        for backend in getattr(receipt, "backends", ()):
            if getattr(backend, "backend", None) == backendName:
                return backend
        return None

    def _renewClaim(self, turnKey: str, stage: str, claimToken: str) -> None:
        if not self._receipts.renewStage(turnKey, stage, claimToken):
            raise RuntimeError("stage claim is stale")

    def _releaseClaims(self, claims: list[tuple[str, str, str]]) -> None:
        for turnKey, stage, claimToken in reversed(claims):
            self._receipts.releaseStage(turnKey, stage, claimToken)

    @staticmethod
    def _bankFromReceipt(receipt: object) -> str | None:
        for backend in getattr(receipt, "backends", ()):
            if getattr(backend, "backend", None) != "hindsight":
                continue
            bank = getattr(backend, "bank", None)
            if isinstance(bank, str):
                return bank
            status = getattr(backend, "status", "")
            if isinstance(status, str) and status.startswith("stored:"):
                return status.removeprefix("stored:")
        return None

    @staticmethod
    def _honchoBackendId(receipt: object) -> str | None:
        for backend in getattr(receipt, "backends", ()):
            if getattr(backend, "backend", None) == "honcho":
                backendId = getattr(backend, "backendId", None)
                return backendId if isinstance(backendId, str) else None
        return None


def buildDefaultGateway() -> MemoryGateway:
    location = resolveJournalLocation()
    retainTimeoutValue = os.environ.get("MEMORY_OS_HINDSIGHT_RETAIN_TIMEOUT")
    hindsight = HindsightClient(
        baseUrl=os.environ.get("MEMORY_OS_HINDSIGHT_URL", "http://127.0.0.1:8888"),
        token=os.environ.get("MEMORY_OS_HINDSIGHT_TOKEN"),
        retainTimeoutSeconds=(
            float(retainTimeoutValue)
            if retainTimeoutValue is not None
            else DEFAULT_RETAIN_TIMEOUT_SECONDS
        ),
    )
    userPeer = os.environ.get("MEMORY_OS_USER_PEER", DEFAULT_USER_PEER)
    honcho = HonchoClient(
        baseUrl=os.environ.get("MEMORY_OS_HONCHO_URL", "http://127.0.0.1:8000/v3"),
        workspace=os.environ.get(
            "MEMORY_OS_HONCHO_WORKSPACE", DEFAULT_HONCHO_WORKSPACE
        ),
        userPeer=userPeer,
        token=os.environ.get("MEMORY_OS_HONCHO_TOKEN"),
    )
    return MemoryGateway(
        contentFilter=ContentFilter(),
        journal=EncryptedJournal(
            path=location.path,
            headStorePath=location.headStorePath,
            storageMountPath=location.storageMountPath,
        ),
        receiptStore=ReceiptStore(),
        hindsight=hindsight,
        honcho=honcho,
        honchoCaptureEnabled=os.environ.get("MEMORY_OS_HONCHO_CAPTURE") == "1",
        userPeer=userPeer,
    )
