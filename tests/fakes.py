"""Stand-ins for OpenAI that need no network."""

import asyncio
import hashlib
import math
import re
from collections.abc import AsyncIterator
from typing import Any

from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
from langchain_core.runnables import Runnable, RunnableLambda
from pydantic import Field

from app.auth.mailer import Email
from app.rag.clients import AIClients
from app.services.chat import TurnPlan

_DIMENSIONS = 512


class WordEmbeddings(Embeddings):
    """Texts are similar when they share words of four letters or more."""

    def embed_query(self, text: str) -> list[float]:
        vector = [0.0] * _DIMENSIONS
        for word in re.findall(r"[a-z]{4,}", text.lower()):
            vector[int(hashlib.sha256(word.encode()).hexdigest(), 16) % _DIMENSIONS] += 1
        length = math.sqrt(sum(value * value for value in vector))
        return [value / length for value in vector] if length else [1.0, *vector[1:]]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self.embed_query(text) for text in texts]


class FakeChatModel(BaseChatModel):
    """Returns what the test sets, and records what it was sent."""

    plan: TurnPlan = TurnPlan(action="converse", search_query="")
    reply: str = "Hello there learner"
    error: Exception | None = None
    token_delay: float = 0
    requested_models: list[str] = Field(default_factory=list)
    plan_inputs: list[list[BaseMessage]] = Field(default_factory=list)
    reply_inputs: list[list[BaseMessage]] = Field(default_factory=list)
    stream_closed: Any = None

    @property
    def _llm_type(self) -> str:
        return "fake"

    def _generate(self, messages: list[BaseMessage], *_: Any, **__: Any) -> ChatResult:
        if self.error:
            raise self.error
        return ChatResult(generations=[ChatGeneration(message=AIMessage(self.reply))])

    async def _astream(
        self, messages: list[BaseMessage], *_: Any, **__: Any
    ) -> AsyncIterator[ChatGenerationChunk]:
        self.reply_inputs.append(messages)
        if self.error:
            raise self.error
        try:
            for word in re.findall(r"\S+\s*", self.reply):
                yield ChatGenerationChunk(message=AIMessageChunk(content=word))
                await asyncio.sleep(self.token_delay)
        finally:
            if self.stream_closed:
                self.stream_closed.set()

    def with_structured_output(self, schema: Any, **_: Any) -> Runnable[Any, Any]:
        def plan(messages: list[BaseMessage]) -> TurnPlan:
            self.plan_inputs.append(messages)
            return self.plan

        return RunnableLambda(plan)


class FakeAI:
    def __init__(self) -> None:
        self.model = FakeChatModel()
        self.transcript = "Glaciers carve valleys slowly"
        self.transcribed: list[bytes] = []

    def clients(self) -> AIClients:
        def chat_model(model_id: str) -> BaseChatModel:
            self.model.requested_models.append(model_id)
            return self.model

        async def transcribe(audio_mp3: bytes) -> str:
            self.transcribed.append(audio_mp3)
            return self.transcript

        return AIClients(chat_model, WordEmbeddings(), transcribe)


class FakeMailer:
    def __init__(self) -> None:
        self.sent: list[Email] = []

    async def send(self, email: Email) -> None:
        self.sent.append(email)

    def last_token(self) -> str:
        return self.sent[-1].body.split("#token=")[1].split()[0]
