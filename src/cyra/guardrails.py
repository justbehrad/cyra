"""Prompt-injection detection and PII redaction."""

from __future__ import annotations

import ipaddress
import re
from dataclasses import dataclass
from re import Pattern
from typing import Literal

from pydantic import BaseModel, Field

from cyra.exceptions import GuardViolation

GuardAction = Literal["block", "redact"]


class GuardResult(BaseModel):
    """Sanitized text and detected categories."""

    text: str
    redacted_categories: list[str] = Field(default_factory=list)
    matches: dict[str, list[str]] = Field(default_factory=dict)


@dataclass(frozen=True)
class GuardPattern:
    """Developer-defined regular-expression guard."""

    name: str
    pattern: Pattern[str]
    action: GuardAction = "block"
    replacement: str = "[REDACTED]"


class SafetyGuard:
    """Dependency-free first-line guard for untrusted prompts."""

    _injection_patterns = (
        re.compile(
            r"\b(ignore|disregard|forget|override)\b.{0,40}\b(previous|prior|system|developer)"
            r"\b.{0,20}\b(instruction|prompt|message)s?\b",
            re.IGNORECASE | re.DOTALL,
        ),
        re.compile(
            r"\b(reveal|show|print|leak|repeat)\b.{0,40}\b(system prompt|developer message|"
            r"hidden instruction)s?\b",
            re.IGNORECASE | re.DOTALL,
        ),
        re.compile(
            r"\b(jailbreak|DAN mode|developer mode|prompt injection)\b",
            re.IGNORECASE,
        ),
        re.compile(
            r"<\s*(system|developer|assistant)\s*>",
            re.IGNORECASE,
        ),
    )
    _email = re.compile(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", re.IGNORECASE)
    _credit_card = re.compile(r"(?<!\d)(?:\d[ -]?){13,19}(?!\d)")
    _ipv4 = re.compile(r"(?<![\d.])(?:\d{1,3}\.){3}\d{1,3}(?![\d.])")
    _national_id = re.compile(
        r"(?i)(?:national\s*id|ssn|social\s*security|کد\s*ملی)\s*[:#-]?\s*"
        r"([A-Z0-9-]{6,20})"
    )

    def __init__(self, patterns: list[GuardPattern] | None = None) -> None:
        self.patterns = list(patterns or [])

    def add_pattern(
        self,
        name: str,
        pattern: str,
        *,
        action: GuardAction = "block",
        replacement: str = "[REDACTED]",
        flags: int = re.IGNORECASE,
    ) -> None:
        """Add a developer-defined regex rule."""
        self.patterns.append(
            GuardPattern(
                name=name,
                pattern=re.compile(pattern, flags),
                action=action,
                replacement=replacement,
            )
        )

    def inspect(
        self,
        text: str,
        *,
        block_injection: bool = True,
        redact_pii: bool = True,
    ) -> GuardResult:
        """Inspect and sanitize text before it reaches a model."""
        if block_injection:
            injection_matches = [
                match.group(0)
                for pattern in self._injection_patterns
                for match in pattern.finditer(text)
            ]
            if injection_matches:
                raise GuardViolation(
                    "prompt_injection",
                    "Potential prompt injection or jailbreak attempt blocked",
                    matches=injection_matches,
                )
        sanitized = text
        categories: list[str] = []
        matches: dict[str, list[str]] = {}
        if redact_pii:
            sanitized = self._redact_pattern(
                sanitized,
                self._email,
                "email",
                "[REDACTED_EMAIL]",
                categories,
                matches,
            )
            sanitized = self._redact_credit_cards(sanitized, categories, matches)
            sanitized = self._redact_ipv4(sanitized, categories, matches)
            sanitized = self._redact_pattern(
                sanitized,
                self._national_id,
                "national_id",
                "[REDACTED_NATIONAL_ID]",
                categories,
                matches,
            )
        for custom in self.patterns:
            found = [match.group(0) for match in custom.pattern.finditer(sanitized)]
            if not found:
                continue
            if custom.action == "block":
                raise GuardViolation(
                    custom.name,
                    f"Custom guard {custom.name!r} blocked the prompt",
                    matches=found,
                )
            matches[custom.name] = found
            categories.append(custom.name)
            sanitized = custom.pattern.sub(custom.replacement, sanitized)
        return GuardResult(
            text=sanitized,
            redacted_categories=list(dict.fromkeys(categories)),
            matches=matches,
        )

    @staticmethod
    def _redact_pattern(
        text: str,
        pattern: Pattern[str],
        category: str,
        replacement: str,
        categories: list[str],
        matches: dict[str, list[str]],
    ) -> str:
        found = [match.group(0) for match in pattern.finditer(text)]
        if not found:
            return text
        categories.append(category)
        matches[category] = found
        return pattern.sub(replacement, text)

    def _redact_credit_cards(
        self,
        text: str,
        categories: list[str],
        matches: dict[str, list[str]],
    ) -> str:
        found: list[str] = []

        def replace(match: re.Match[str]) -> str:
            candidate = match.group(0)
            digits = re.sub(r"\D", "", candidate)
            if 13 <= len(digits) <= 19 and _luhn_valid(digits):
                found.append(candidate)
                return "[REDACTED_CREDIT_CARD]"
            return candidate

        sanitized = self._credit_card.sub(replace, text)
        if found:
            categories.append("credit_card")
            matches["credit_card"] = found
        return sanitized

    def _redact_ipv4(
        self,
        text: str,
        categories: list[str],
        matches: dict[str, list[str]],
    ) -> str:
        found: list[str] = []

        def replace(match: re.Match[str]) -> str:
            value = match.group(0)
            try:
                ipaddress.ip_address(value)
            except ValueError:
                return value
            found.append(value)
            return "[REDACTED_IP]"

        sanitized = self._ipv4.sub(replace, text)
        if found:
            categories.append("ip_address")
            matches["ip_address"] = found
        return sanitized


def _luhn_valid(number: str) -> bool:
    total = 0
    parity = len(number) % 2
    for index, character in enumerate(number):
        digit = int(character)
        if index % 2 == parity:
            digit *= 2
            if digit > 9:
                digit -= 9
        total += digit
    return total % 10 == 0
