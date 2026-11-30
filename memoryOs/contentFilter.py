from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from enum import Enum
from re import Pattern
from typing import Final


class FilterAction(str, Enum):
    ACCEPTED = "accepted"
    REDACTED = "redacted"
    QUARANTINED = "quarantined"


@dataclass(frozen=True, slots=True)
class FilterFinding:
    """A content-free summary of a filter match."""

    kind: str
    action: FilterAction
    count: int = 1


@dataclass(frozen=True, slots=True)
class FilterResult:
    action: FilterAction
    text: str | None
    findings: tuple[FilterFinding, ...]
    filterVersion: str

    @property
    def accepted(self) -> bool:
        return self.action is not FilterAction.QUARANTINED


@dataclass(frozen=True, slots=True)
class _RedactionRule:
    kind: str
    placeholder: str
    pattern: Pattern[str]


@dataclass(frozen=True, slots=True)
class _Match:
    start: int
    end: int
    kind: str
    placeholder: str


class ContentFilter:
    """Apply deterministic redaction and quarantine rules to text."""

    FILTER_VERSION: Final = "5"
    DEFAULT_MAX_INPUT_BYTES: Final = 128 * 1024
    _ENTROPY_MIN_LENGTH: Final = 24
    _ENTROPY_THRESHOLD: Final = 3.8

    _PRIVATE_KEY_PATTERN: Final = re.compile(
        r"-----BEGIN (?:RSA |EC |OPENSSH |DSA |ENCRYPTED |PGP )?"
        r"PRIVATE KEY(?: BLOCK)?-----",
        re.IGNORECASE,
    )
    _COOKIE_PATTERN: Final = re.compile(
        r"(?<![A-Za-z0-9_-])(?P<quote>[\"']?)(?:cookie|set-cookie)"
        r"(?P=quote)(?![A-Za-z0-9_-])[ \t]{0,64}:",
        re.IGNORECASE | re.MULTILINE,
    )
    _AUTHORIZATION_HEADER_PATTERN: Final = re.compile(
        r"(?<![A-Za-z0-9_-])(?P<quote>[\"']?)"
        r"(?:proxy-authorization|authorization)"
        r"(?P=quote)(?![A-Za-z0-9_-])[ \t]{0,64}:",
        re.IGNORECASE | re.MULTILINE,
    )
    _CREDENTIAL_ASSIGNMENT_PATTERN: Final = re.compile(
        r"(?<![A-Za-z0-9_-])(?P<field_quote>[\"']?)"
        r"(?P<field>[A-Za-z][A-Za-z0-9_-]{0,255})"
        r"(?P=field_quote)(?![A-Za-z0-9_-])[ \t]{0,64}[:=][ \t]{0,64}"
        r"(?P<value_quote>[\"']?)"
        r"(?P<secret>[^\s,;}\]\r\n\"']{1,512})"
    )
    _CREDENTIAL_PROSE_PATTERN: Final = re.compile(
        r"(?<![A-Za-z0-9_-])"
        r"(?P<field>(?:(?:my|our|your|the)[ \t]+)?"
        r"(?:[A-Za-z][A-Za-z0-9_-]{0,63}[ \t]+){0,5}"
        r"(?:password|passphrase|passwd|secret|token|credential|key))"
        r"(?:[ \t]+for(?P<for_context>"
        r"(?:[ \t]+[A-Za-z0-9_.:/-]{1,64}){1,2}))?"
        r"[ \t]+(?:is|was|equals?)(?:[ \t]*:[ \t]*|[ \t]+)"
        r"(?P<value_quote>[\"']?)"
        r"(?P<secret>[^\s,;}\]\r\n\"']{1,512})",
        re.IGNORECASE,
    )
    _PROMOTION_CREDENTIAL_NOUN_PATTERN: Final = re.compile(
        r"\b(?:password|passphrase|passwd|secret|token|credential|key)\b",
        re.IGNORECASE,
    )
    _JWT_PATTERN: Final = re.compile(
        r"(?<![A-Za-z0-9_-])eyJ[A-Za-z0-9_-]{7,}\."
        r"[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}"
        r"(?![A-Za-z0-9_-])"
    )
    _REDACTION_RULES: Final = (
        _RedactionRule(
            "github_token",
            "[REDACTED:GITHUB_TOKEN]",
            re.compile(r"\bgithub_pat_[A-Za-z0-9_]{82}\b"),
        ),
        _RedactionRule(
            "github_token",
            "[REDACTED:GITHUB_TOKEN]",
            re.compile(r"\bgh[pousr]_[A-Za-z0-9]{36}\b"),
        ),
        _RedactionRule(
            "openai_api_key",
            "[REDACTED:OPENAI_API_KEY]",
            re.compile(r"\bsk-(?:proj-)?[A-Za-z0-9_-]{20,}\b"),
        ),
        _RedactionRule(
            "aws_access_key_id",
            "[REDACTED:AWS_ACCESS_KEY_ID]",
            re.compile(r"\b(?:AKIA|ASIA)[A-Z0-9]{16}\b"),
        ),
        _RedactionRule(
            "slack_token",
            "[REDACTED:SLACK_TOKEN]",
            re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{10,}\b"),
        ),
        _RedactionRule(
            "google_api_key",
            "[REDACTED:GOOGLE_API_KEY]",
            re.compile(r"(?<![A-Za-z0-9_-])AIza[A-Za-z0-9_-]{35}(?![A-Za-z0-9_-])"),
        ),
    )

    def __init__(self, *, maxInputBytes: int = DEFAULT_MAX_INPUT_BYTES) -> None:
        if maxInputBytes <= 0:
            raise ValueError("maxInputBytes must be positive")
        self._maxInputBytes = maxInputBytes

    def scan(self, text: str) -> FilterResult:
        if not isinstance(text, str):
            raise TypeError("text must be a string")
        if len(text.encode("utf-8")) > self._maxInputBytes:
            return self._quarantined("input_too_large")
        if self._PRIVATE_KEY_PATTERN.search(text):
            return self._quarantined("private_key")
        if self._COOKIE_PATTERN.search(text):
            return self._quarantined("cookie")
        if self._AUTHORIZATION_HEADER_PATTERN.search(text):
            return self._quarantined("explicit_credential")
        if self._JWT_PATTERN.search(text):
            return self._quarantined("explicit_credential")

        redactions = self._findRedactions(text)
        knownRanges = {(match.start, match.end) for match in redactions}
        for match in self._CREDENTIAL_ASSIGNMENT_PATTERN.finditer(text):
            if not self._isCredentialField(match.group("field")):
                continue
            start, end = match.span("secret")
            if (start, end) in knownRanges:
                continue
            credential = match.group("secret")
            if self._hasHighEntropy(credential):
                return self._quarantined("high_entropy_credential")
            return self._quarantined("explicit_credential")
        for match in self._CREDENTIAL_PROSE_PATTERN.finditer(text):
            phrase = f"{match.group('field')} {match.group('for_context') or ''}"
            if not self._isCredentialPhrase(phrase):
                continue
            start, end = match.span("secret")
            if (start, end) in knownRanges:
                continue
            credential = match.group("secret")
            if self._hasHighEntropy(credential):
                return self._quarantined("high_entropy_credential")
            return self._quarantined("explicit_credential")

        if not redactions:
            return FilterResult(FilterAction.ACCEPTED, text, (), self.FILTER_VERSION)

        fragments: list[str] = []
        cursor = 0
        for match in redactions:
            fragments.append(text[cursor : match.start])
            fragments.append(match.placeholder)
            cursor = match.end
        fragments.append(text[cursor:])
        filteredText = "".join(fragments)
        findings = self._summarizeRedactions(redactions)
        return FilterResult(
            FilterAction.REDACTED,
            filteredText,
            findings,
            self.FILTER_VERSION,
        )

    def hasEmbeddedCredentialValue(self, text: str) -> bool:
        """Detect credential-like values in a bounded promotion candidate."""
        if not isinstance(text, str):
            raise TypeError("text must be a string")
        if self._PROMOTION_CREDENTIAL_NOUN_PATTERN.search(text) is None:
            return False
        for rawToken in text.split():
            boundedToken = rawToken.strip("\"'`(){}<>,;:.!?")
            if boundedToken.startswith("[REDACTED:") and boundedToken.endswith("]"):
                continue
            token = boundedToken.strip("[]")
            if not token or len(token) > 512:
                continue
            if self._looksCredentialShaped(token) or self._hasHighEntropy(token):
                return True
        return False

    def _findRedactions(self, text: str) -> tuple[_Match, ...]:
        candidates: list[_Match] = []
        for rule in self._REDACTION_RULES:
            for match in rule.pattern.finditer(text):
                candidates.append(
                    _Match(match.start(), match.end(), rule.kind, rule.placeholder)
                )
        candidates.sort(key=lambda item: (item.start, -(item.end - item.start)))
        matches: list[_Match] = []
        previousEnd = -1
        for candidate in candidates:
            if candidate.start < previousEnd:
                continue
            matches.append(candidate)
            previousEnd = candidate.end
        return tuple(matches)

    @staticmethod
    def _isCredentialField(field: str) -> bool:
        separated = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1_\2", field)
        separated = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", separated)
        words = tuple(
            word for word in re.split(r"[^A-Za-z0-9]+", separated.lower()) if word
        )
        if any(
            word in {"secret", "token", "password", "passwd", "credential"}
            for word in words
        ):
            return True
        return any(
            words[index] in {"api", "access", "private", "auth", "session"}
            and words[index + 1] == "key"
            for index in range(len(words) - 1)
        )

    @staticmethod
    def _isCredentialPhrase(field: str) -> bool:
        words = tuple(
            word for word in re.split(r"[^A-Za-z0-9]+", field.lower()) if word
        )
        if any(
            word in {"password", "passphrase", "passwd", "token", "credential"}
            for word in words
        ):
            return True
        credentialContext = {
            "access",
            "api",
            "auth",
            "authentication",
            "client",
            "database",
            "db",
            "deploy",
            "deployment",
            "encryption",
            "private",
            "prod",
            "production",
            "recovery",
            "session",
            "signing",
            "ssh",
        }
        if "secret" in words:
            return bool(set(words) & (credentialContext | {"my", "our", "your"}))
        if "key" in words:
            return bool(set(words) & credentialContext)
        return False

    @classmethod
    def _hasHighEntropy(cls, value: str) -> bool:
        if len(value) < cls._ENTROPY_MIN_LENGTH:
            return False
        counts = Counter(value)
        entropy = -sum(
            (count / len(value)) * math.log2(count / len(value))
            for count in counts.values()
        )
        return entropy >= cls._ENTROPY_THRESHOLD

    @classmethod
    def _looksCredentialShaped(cls, value: str) -> bool:
        if cls._JWT_PATTERN.fullmatch(value):
            return True
        if any(rule.pattern.fullmatch(value) for rule in cls._REDACTION_RULES):
            return True
        return (
            20 <= len(value) <= 512
            and re.fullmatch(r"[A-Za-z0-9_+/.=-]+", value) is not None
            and any(character.isalpha() for character in value)
            and any(character.isdigit() for character in value)
        )

    @staticmethod
    def _summarizeRedactions(matches: tuple[_Match, ...]) -> tuple[FilterFinding, ...]:
        counts: dict[str, int] = {}
        order: list[str] = []
        for match in matches:
            if match.kind not in counts:
                order.append(match.kind)
                counts[match.kind] = 0
            counts[match.kind] += 1
        return tuple(
            FilterFinding(kind, FilterAction.REDACTED, counts[kind]) for kind in order
        )

    def _quarantined(self, kind: str) -> FilterResult:
        return FilterResult(
            FilterAction.QUARANTINED,
            None,
            (FilterFinding(kind, FilterAction.QUARANTINED),),
            self.FILTER_VERSION,
        )
