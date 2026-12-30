"""The external AI services, behind interfaces so tests can replace them."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Protocol

from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel
from langchain_openai import OpenAIEmbeddings
from openai import AsyncOpenAI

from app.core.config import Settings
from app.llm.base import LLMProvider
from app.llm.registry import create_llm_providers

ChatModelFactory = Callable[[str], BaseChatModel]


class Transcriber(Protocol):
    async def __call__(self, audio_mp3: bytes) -> str: ...


@dataclass(frozen=True)
class AIClients:
    llm_providers: Sequence[LLMProvider]
    embeddings: Embeddings
    transcribe: Transcriber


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

    return AIClients(
        llm_providers=create_llm_providers(settings),
        embeddings=OpenAIEmbeddings(
            model=settings.embedding_model,
            openai_api_key=settings.openai_api_key,
            openai_api_base=settings.openai_base_url,
        ),
        transcribe=transcribe,
    )
