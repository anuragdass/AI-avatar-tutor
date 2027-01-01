"""The external AI services, behind interfaces so tests can replace them."""

import logging
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Protocol

from langchain_core.embeddings import Embeddings
from langchain_ollama import OllamaEmbeddings
from langchain_openai import OpenAIEmbeddings
from openai import AsyncOpenAI

from app.core.config import EMBEDDING_DIMENSIONS, TINYASR, LLMProviderName, Settings
from app.guardrails.moderation import Moderator, create_moderator
from app.llm.base import LLMProvider
from app.llm.registry import create_llm_providers
from app.rag.kokoro import KokoroVoice
from app.rag.tinyasr import TinyASR

logger = logging.getLogger(__name__)

_EMBEDDING_CONTEXT_TOKENS = 4096
_KEEP_LOADED_SECONDS = 30 * 60


class Transcriber(Protocol):
    async def __call__(self, audio_mp3: bytes) -> str: ...


class Voice(Protocol):
    async def __call__(self, text: str, language: str) -> bytes: ...


@dataclass(frozen=True)
class AIClients:
    llm_providers: Sequence[LLMProvider]
    embeddings: Embeddings
    transcribe: Transcriber
    moderate: Moderator
    speak: Voice


def create_ai_clients(settings: Settings) -> AIClients:
    return AIClients(
        llm_providers=create_llm_providers(settings),
        embeddings=_create_embeddings(settings),
        transcribe=_create_transcriber(settings),
        moderate=_create_moderator(settings),
        speak=KokoroVoice(settings.kokoro_dir),
    )


def _create_embeddings(settings: Settings) -> Embeddings:
    provider, _, model = settings.embedding_model.partition(":")
    if provider == LLMProviderName.OLLAMA:
        return OllamaEmbeddings(
            model=model,
            base_url=settings.ollama_base_url,
            dimensions=EMBEDDING_DIMENSIONS,
            # Enough for one chunk. The default reserves so much memory that the chat model no
            # longer fits beside it, and then every question loads both models again.
            num_ctx=_EMBEDDING_CONTEXT_TOKENS,
            keep_alive=_KEEP_LOADED_SECONDS,
        )
    credentials: dict[str, Any] = {
        "openai_api_key": settings.openai_api_key,
        "openai_api_base": settings.openai_base_url,
    }
    return OpenAIEmbeddings(
        model=model,
        dimensions=EMBEDDING_DIMENSIONS,
        **credentials,
        # Our texts are always short enough. Checking would download a tokenizer first, which
        # delays the first answer by seconds.
        check_embedding_ctx_length=False,
    )


def _create_transcriber(settings: Settings) -> Transcriber:
    if settings.transcription_model == TINYASR:
        return TinyASR(settings.tinyasr_dir)
    provider, _, model = settings.transcription_model.partition(":")
    if provider == LLMProviderName.OLLAMA:
        # Ollama offers the same endpoint. It ignores the key, but the client needs one.
        client = AsyncOpenAI(
            api_key="unused", base_url=f"{settings.ollama_base_url}/v1", timeout=600
        )
    else:
        client = _create_openai_client(settings)

    async def transcribe(audio_mp3: bytes) -> str:
        result = await client.audio.transcriptions.create(
            model=model, file=("audio.mp3", audio_mp3)
        )
        return result.text

    return transcribe


def _create_moderator(settings: Settings) -> Moderator:
    if settings.openai_api_key:
        return create_moderator(_create_openai_client(settings), settings.moderation_model)

    logger.warning("Harm checks are off, because there is no OpenAI key")

    async def allow(_: str) -> None:
        return None

    return allow


def _create_openai_client(settings: Settings) -> AsyncOpenAI:
    key = settings.openai_api_key
    return AsyncOpenAI(
        api_key=key.get_secret_value() if key else "",
        base_url=settings.openai_base_url,
        timeout=120,
    )
