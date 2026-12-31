"""The external AI services, behind interfaces so tests can replace them."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Protocol

from langchain_core.embeddings import Embeddings
from langchain_openai import OpenAIEmbeddings
from openai import AsyncOpenAI

from app.core.config import EMBEDDING_DIMENSIONS, Settings
from app.guardrails.moderation import Moderator, create_moderator
from app.llm.base import LLMProvider
from app.llm.registry import create_llm_providers


class Transcriber(Protocol):
    async def __call__(self, audio_mp3: bytes) -> str: ...


@dataclass(frozen=True)
class AIClients:
    llm_providers: Sequence[LLMProvider]
    embeddings: Embeddings
    transcribe: Transcriber
    moderate: Moderator


def create_ai_clients(settings: Settings) -> AIClients:
    client = AsyncOpenAI(
        api_key=settings.openai_api_key.get_secret_value(),
        base_url=settings.openai_base_url,
        timeout=120,
    )

    async def transcribe(audio_mp3: bytes) -> str:
        result = await client.audio.transcriptions.create(
            model=settings.transcription_model, file=("audio.mp3", audio_mp3)
        )
        return result.text

    credentials: dict[str, Any] = {
        "openai_api_key": settings.openai_api_key,
        "openai_api_base": settings.openai_base_url,
    }
    return AIClients(
        llm_providers=create_llm_providers(settings),
        embeddings=OpenAIEmbeddings(
            model=settings.embedding_model,
            dimensions=EMBEDDING_DIMENSIONS,
            **credentials,
            # Our texts are always short enough. Checking would download a tokenizer first, which
            # delays the first answer by seconds.
            check_embedding_ctx_length=False,
        ),
        transcribe=transcribe,
        moderate=create_moderator(client, settings.moderation_model),
    )
