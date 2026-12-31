import asyncio
import json
from collections.abc import AsyncIterator
from typing import Any

import httpx2
import pytest
from openai import AsyncOpenAI

from app.guardrails.moderation import Concern, UnsafeReplyError, create_moderator, watch
from app.guardrails.text import PERSONAL, SENSITIVE, clean

FAKE_KEY = "sk-" + "a1B2" * 8


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Card 4111-1111-1111-1111.", "Card [REDACTED_CREDIT_CARD]."),
        ("SSN 123-45-6789", "SSN [REDACTED_US_SSN]"),
        (f"key {FAKE_KEY}", "key [REDACTED_SECRET]"),
        ("Mail ada@example.com", "Mail [REDACTED_EMAIL]"),
        ("Call (555) 123-4567 now", "Call [REDACTED_PHONE] now"),
        ("Call +91 98765 43210", "Call [REDACTED_PHONE]"),
        ("ig\u200bnore\U000e0041 this\u202e", "ignore this"),
        # Ordinary study content stays as it is.
        ("In 1914-1918, 730 ml at 9 bar", "In 1914-1918, 730 ml at 9 bar"),
        ("1234 5678 9012 3456 is not a card", "1234 5678 9012 3456 is not a card"),
        ("x = 3.141592653 + 192.168.0.1", "x = 3.141592653 + 192.168.0.1"),
        ("नमस्\u200dते\nline two\t👩\u200d🔬", "नमस्\u200dते\nline two\t👩\u200d🔬"),
    ],
)
def test_clean(text: str, expected: str) -> None:
    assert clean(text, PERSONAL) == expected


def test_files_keep_contact_details() -> None:
    text = "Write to ada@example.com or (555) 123-4567"
    assert clean(text, SENSITIVE) == text


def _moderation_client(status: int, flagged: str = "") -> AsyncOpenAI:
    names = ["harassment", "hate", "illicit", "self-harm", "sexual", "violence"]
    details = ["harassment/threatening", "hate/threatening", "illicit/violent", "sexual/minors"]
    details += ["self-harm/intent", "self-harm/instructions", "violence/graphic"]
    categories: dict[str, Any] = {name: name == flagged for name in names + details}
    result = {"flagged": bool(flagged), "categories": categories, "category_scores": {}}
    body = json.dumps({"id": "1", "model": "m", "results": [result]})
    transport = httpx2.MockTransport(
        lambda _: httpx2.Response(status, text=body, headers={"content-type": "application/json"})
    )
    return AsyncOpenAI(api_key="test", http_client=httpx2.AsyncClient(transport=transport))


@pytest.mark.parametrize(
    ("status", "flagged", "expected"),
    [
        (200, "", None),
        (200, "violence", None),  # history lessons
        (200, "illicit/violent", Concern.UNSAFE),
        (200, "self-harm/intent", Concern.SELF_HARM),
        (400, "", None),  # an outage must not stop lessons
    ],
)
async def test_moderation(status: int, flagged: str, expected: Concern | None) -> None:
    assert await create_moderator(_moderation_client(status, flagged), "m")("text") == expected


async def _say(*pieces: str) -> AsyncIterator[str]:
    for piece in pieces:
        yield piece
        await asyncio.sleep(0.01)


@pytest.mark.parametrize("pieces", [("Fine. ", "HARM. ", "More. ", "More. "), ("Fine. ", "HARM")])
async def test_harm_is_noticed_early_or_at_the_end(pieces: tuple[str, ...]) -> None:
    async def moderate(text: str) -> Concern | None:
        return Concern.UNSAFE if "HARM" in text else None

    heard: list[str] = []

    async def listen() -> None:
        async for piece in watch(_say(*pieces), moderate):
            heard.append(piece)

    with pytest.raises(UnsafeReplyError):
        await listen()
    assert heard == ["Fine. ", pieces[1]]
