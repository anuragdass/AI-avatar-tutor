"""The external AI services, behind interfaces so tests can replace them."""

from dataclasses import dataclass
from typing import Protocol

from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from openai import AsyncOpenAI

from app.core.config import ReasoningEffort, Settings


class ChatModelFactory(Protocol):
    def __call__(self, model_id: str) -> BaseChatModel: ...


class Transcriber(Protocol):
    async def __call__(self, audio_mp3: bytes) -> str: ...


@dataclass(frozen=True)
class AIClients:
    chat_model: ChatModelFactory
    embeddings: Embeddings
    transcribe: Transcriber


def create_openai_clients(settings: Settings) -> AIClients:
    client = AsyncOpenAI(
        api_key=settings.openai_api_key.get_secret_value(),
        base_url=settings.openai_base_url,
        timeout=120,
    )

    def chat_model(model_id: str) -> BaseChatModel:
        option = settings.find_chat_model(model_id)
        effort: ReasoningEffort = option.reasoning_effort if option else "none"
        return ChatOpenAI(
            model=model_id,
            api_key=settings.openai_api_key,
            base_url=settings.openai_base_url,
            reasoning_effort=effort,
            use_responses_api=True,
            store=False,  # keep webcam frames and file contents out of OpenAI's response store
            timeout=60,
            max_retries=2,
        )

    async def transcribe(audio_mp3: bytes) -> str:
        result = await client.audio.transcriptions.create(
            model=settings.transcription_model, file=("audio.mp3", audio_mp3)
        )
        return result.text

    return AIClients(
        chat_model=chat_model,
        embeddings=OpenAIEmbeddings(
            model=settings.embedding_model,
            openai_api_key=settings.openai_api_key,
            openai_api_base=settings.openai_base_url,
        ),
        transcribe=transcribe,
    )
