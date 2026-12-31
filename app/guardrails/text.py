"""Cleans untrusted text before any model sees it.

LangChain's PIIMiddleware does this for agents. The tutor is not an agent, because it needs no
tools, so its detectors are used directly.
"""

import hashlib
import re
from collections.abc import Callable, Sequence
from uuid import UUID

from langchain.agents.middleware.pii import PIIMatch, detect_credit_card, detect_email

Detector = Callable[[str], list[PIIMatch]]

# Characters people cannot see, used to hide instructions from them but not from a model.
# The two joiners (U+200C, U+200D) stay, because Persian, Hindi and emoji need them.
_INVISIBLE = re.compile(
    "[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f\u00ad\u200b\u200e\u200f\u202a-\u202e"
    "\u2060-\u206f\ufeff\U000e0000-\U000e007f]"
)
_TAG = re.compile(r"<(?=/?\s*(?:material|files|summary|transcript)\b)", re.IGNORECASE)


def _pattern(kind: str, pattern: str) -> Detector:
    compiled = re.compile(pattern)

    def detect(text: str) -> list[PIIMatch]:
        return [
            PIIMatch(type=kind, value=match.group(), start=match.start(), end=match.end())
            for match in compiled.finditer(text)
        ]

    return detect


# Never useful for learning, so removed everywhere.
SENSITIVE: Sequence[Detector] = (
    detect_credit_card,
    _pattern("us_ssn", r"\b(?!000|666|9\d\d)\d{3}-(?!00)\d\d-(?!0000)\d{4}\b"),
    _pattern(
        "secret",
        r"-----BEGIN [A-Z ]*PRIVATE KEY-----[\s\S]*?(?:-----END [A-Z ]*PRIVATE KEY-----|\Z)"
        r"|\b(?:sk-[\w-]{20,}|AIza[\w-]{35}|gh[pousr]_\w{36,}|AKIA[0-9A-Z]{16}"
        r"|xox[abprs]-[\w-]{10,})",
    ),
)
# A file may teach with an email address or phone number, so these go from messages only.
PERSONAL: Sequence[Detector] = (
    *SENSITIVE,
    detect_email,
    _pattern("phone", r"(?<![\w.])\+\d{1,3}(?:[\s.-]?\(?\d{2,4}\)?){2,4}\b"),
    _pattern("phone", r"(?<![\w.+-])\(?\d{3}\)?[\s.-]\d{3}[.-]\d{4}\b"),
)


def clean(text: str, detectors: Sequence[Detector]) -> str:
    text = _INVISIBLE.sub("", text)
    for detect in detectors:
        for match in sorted(detect(text), key=lambda found: found["start"], reverse=True):
            label = f"[REDACTED_{match['type'].upper()}]"
            text = text[: match["start"]] + label + text[match["end"] :]
    return text


def user_tag(user_id: UUID) -> str:
    """Stands for a user in requests to AI providers."""
    return hashlib.sha256(str(user_id).encode()).hexdigest()


def enclose(tag: str, text: str) -> str:
    """Mark untrusted text as content. It cannot close the tag and pose as something else."""
    return f"<{tag}>\n{_TAG.sub('&lt;', text)}\n</{tag}>"
