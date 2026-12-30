"""Harm checks with OpenAI's moderation model, which is free."""

import asyncio
import logging
from collections.abc import AsyncGenerator, AsyncIterator, Callable, Coroutine
from enum import StrEnum
from typing import Any

from openai import AsyncOpenAI, OpenAIError

logger = logging.getLogger(__name__)

# Narrow on purpose: history, biology and literature lessons touch violence and sex.
_UNSAFE = {
    "harassment/threatening",
    "hate/threatening",
    "illicit/violent",
    "self-harm/instructions",
    "sexual/minors",
}
_SENTENCE_ENDS = (".", "!", "?", "\n", "。", "।", "؟")


class Concern(StrEnum):
    SELF_HARM = "self_harm"
    UNSAFE = "unsafe"


Moderator = Callable[[str], Coroutine[Any, Any, Concern | None]]


class UnsafeReplyError(Exception):
    """The model said something harmful. Whatever was already sent must be withdrawn."""


def create_moderator(client: AsyncOpenAI, model: str) -> Moderator:
    client = client.with_options(timeout=5, max_retries=1)

    async def moderate(text: str) -> Concern | None:
        try:
            response = await client.moderations.create(model=model, input=text)
        except OpenAIError:
            # Keep teaching: turns are still routed, and each provider has its own safety checks.
            logger.exception("Moderation is not available")
            return None
        categories = response.results[0].categories.model_dump(by_alias=True)
        if categories.get("self-harm/intent"):
            return Concern.SELF_HARM
        return Concern.UNSAFE if any(categories.get(name) for name in _UNSAFE) else None

    return moderate


async def watch(reply: AsyncIterator[str], moderate: Moderator) -> AsyncGenerator[str]:
    """Pass the reply on without delay, checking each sentence as it completes."""
    text = ""
    checked = 0
    checks: list[asyncio.Task[Concern | None]] = []
    try:
        async for piece in reply:
            if any(check.done() and check.result() for check in checks):
                raise UnsafeReplyError
            text += piece
            if text.rstrip(" ").endswith(_SENTENCE_ENDS):
                checks.append(asyncio.create_task(moderate(text)))
                checked = len(text)
            yield piece
        if text[checked:].strip():
            checks.append(asyncio.create_task(moderate(text)))
        if any(await asyncio.gather(*checks)):
            raise UnsafeReplyError
    finally:
        for check in checks:
            check.cancel()
        await asyncio.gather(*checks, return_exceptions=True)
