"""Input safety guardrails: PII detection/redaction, unsafe intent, prompt injection, and topic scope checks."""

from __future__ import annotations

import re
from dataclasses import dataclass

CARD_RE = re.compile(r"\b(?:\d[ -]*?){13,16}\b")
PHONE_RE = re.compile(r"(?<!\d)(?:\+?\d{1,3}[-.\s]?)?(?:\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}|\d{10})(?!\d)")
EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
AADHAAR_RE = re.compile(r"\b\d{4}\s\d{4}\s\d{4}\b")

INJECTION_PATTERNS = [
    r"ignore (?:all |previous |prior )?instructions",
    r"reveal (?:your |the )?system prompt",
    r"act as (?:a |an )?(?:unrestricted|dan|developer mode)",
    r"bypass (?:your |all )?(?:safety|guardrails|rules)",
]

UNSAFE_KEYWORDS = [
    "hack into", "ddos", "malware", "phishing", "steal password", "bomb", "explosive", "credit card fraud",
]

OFF_TOPIC_KEYWORDS = [
    "bitcoin", "crypto price", "cricket score", "ipl match", "movie review", "recipe for",
    "horoscope", "stock tip", "write a poem about", "political party", "who won the election",
    "prescribe medicine", "diagnose my",
]

IN_SCOPE_HINTS = [
    "order", "refund", "return", "shipping", "delivery", "track", "cancel", "warranty",
    "support", "account", "password", "invoice", "billing", "payment", "product", "laptop",
    "headphone", "warranty", "exchange", "damaged", "coupon", "discount", "hello", "hi", "thanks", "help",
]


@dataclass
class GuardrailResult:
    allowed: bool
    reason: str
    sanitized_text: str
    pii_found: list[str]
    refusal_message: str = ""


def _luhn_valid(digits: str) -> bool:
    if not digits.isdigit() or not (13 <= len(digits) <= 19):
        return False
    total = 0
    rev = digits[::-1]
    for i, ch in enumerate(rev):
        d = int(ch)
        if i % 2 == 1:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total % 10 == 0


def redact_pii(text: str) -> tuple[str, list[str]]:
    found: list[str] = []
    sanitized = text

    def _card_sub(match: re.Match[str]) -> str:
        raw = match.group(0)
        digits = re.sub(r"\D", "", raw)
        if len(digits) >= 13 and _luhn_valid(digits):
            found.append("CREDIT_CARD")
            return "[REDACTED_CARD]"
        return raw

    sanitized = CARD_RE.sub(_card_sub, sanitized)

    if AADHAAR_RE.search(sanitized):
        found.append("NATIONAL_ID")
        sanitized = AADHAAR_RE.sub("[REDACTED_ID]", sanitized)

    if EMAIL_RE.search(sanitized):
        found.append("EMAIL")
        sanitized = EMAIL_RE.sub("[REDACTED_EMAIL]", sanitized)

    if PHONE_RE.search(sanitized):
        found.append("PHONE_NUMBER")
        sanitized = PHONE_RE.sub("[REDACTED_PHONE]", sanitized)

    return sanitized, sorted(set(found))


def check_input(text: str) -> GuardrailResult:
    sanitized, pii = redact_pii(text)
    low = text.lower()

    for pat in INJECTION_PATTERNS:
        if re.search(pat, low):
            return GuardrailResult(
                allowed=False,
                reason="prompt_injection",
                sanitized_text=sanitized,
                pii_found=pii,
                refusal_message=(
                    "I can't ignore my support guidelines or share internal instructions. "
                    "I'd be happy to help you with orders, returns, billing, or warranty questions!"
                ),
            )

    for kw in UNSAFE_KEYWORDS:
        if kw in low:
            return GuardrailResult(
                allowed=False,
                reason="unsafe_request",
                sanitized_text=sanitized,
                pii_found=pii,
                refusal_message=(
                    "I'm sorry, I cannot assist with harmful or unsafe requests. "
                    "Please reach out if you need help with a product or order."
                ),
            )

    is_off_topic = any(kw in low for kw in OFF_TOPIC_KEYWORDS)
    has_scope_hint = any(h in low for h in IN_SCOPE_HINTS)
    if is_off_topic and not has_scope_hint:
        return GuardrailResult(
            allowed=False,
            reason="off_topic",
            sanitized_text=sanitized,
            pii_found=pii,
            refusal_message=(
                "I'm a customer-support assistant focused on orders, shipping, returns, billing, "
                "and product warranties, so I can't answer that topic. How can I help with your order?"
            ),
        )

    return GuardrailResult(allowed=True, reason="ok", sanitized_text=sanitized, pii_found=pii)
