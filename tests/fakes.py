"""Stand-ins for the AI services that need no network."""

import asyncio
import hashlib
import math
import re
from collections import defaultdict
from collections.abc import AsyncGenerator, AsyncIterator
from contextlib import asynccontextmanager
from typing import Any
from uuid import UUID

from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
from langchain_core.runnables import Runnable, RunnableLambda
from pydantic import Field, SecretStr

from app.auth.emails import AccountEmail
from app.auth.mailer import Email
from app.core.config import EMBEDDING_DIMENSIONS, LLMProviderName
from app.core.errors import SessionBusyError
from app.dependencies import WorkerServices
from app.guardrails.moderation import Concern
from app.llm.base import ListedModel, LLMProvider
from app.rag.clients import AIClients
from app.services.chat import TurnPlan


class WordEmbeddings(Embeddings):
    """Texts are similar when they share words of four letters or more."""

    def embed_query(self, text: str) -> list[float]:
        vector = [0.0] * EMBEDDING_DIMENSIONS
        for word in re.findall(r"[a-z]{4,}", text.lower()):
            vector[int(hashlib.sha256(word.encode()).hexdigest(), 16) % EMBEDDING_DIMENSIONS] += 1
        length = math.sqrt(sum(value * value for value in vector))
        return [value / length for value in vector] if length else [1.0, *vector[1:]]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self.embed_query(text) for text in texts]


class FakeChatModel(BaseChatModel):
    """Returns what the test sets, and records what it was sent."""

    plan_error: Exception | None = None
    plan: TurnPlan = TurnPlan(action="converse", search_query="", language="English")
    reply: str = "Hello there learner"
    error: Exception | None = None
    token_delay: float = 0
    requested_models: list[str] = Field(default_factory=list)
    plan_inputs: list[list[BaseMessage]] = Field(default_factory=list)
    reply_inputs: list[list[BaseMessage]] = Field(default_factory=list)
    invoke_inputs: list[list[BaseMessage]] = Field(default_factory=list)
    stream_closed: Any = None

    @property
    def _llm_type(self) -> str:
        return "fake"

    def _generate(self, messages: list[BaseMessage], *_: Any, **__: Any) -> ChatResult:
        self.invoke_inputs.append(messages)
        if self.error:
            raise self.error
        return ChatResult(generations=[ChatGeneration(message=AIMessage(self.reply))])

    async def _astream(
        self, messages: list[BaseMessage], *_: Any, **__: Any
    ) -> AsyncIterator[ChatGenerationChunk]:
        self.reply_inputs.append(messages)
        delay = self.token_delay
        if self.error:
            raise self.error
        try:
            for word in re.findall(r"\S+\s*", self.reply) or [""]:
                yield ChatGenerationChunk(message=AIMessageChunk(content=word))
                await asyncio.sleep(delay)
        finally:
            if self.stream_closed:
                self.stream_closed.set()

    def with_structured_output(self, schema: Any, **_: Any) -> Runnable[Any, Any]:
        def plan(messages: list[BaseMessage]) -> TurnPlan:
            self.plan_inputs.append(messages)
            if self.plan_error:
                raise self.plan_error
            return self.plan

        return RunnableLambda(plan)


class FakeLLMProvider(LLMProvider):
    def __init__(self, name: LLMProviderName, key: str, model: FakeChatModel) -> None:
        super().__init__(SecretStr(key), "")
        self.name, self.label = name, name.title()  # type: ignore[misc]
        self.list_error: Exception | None = None
        self.answers_in_parallel = True
        self._model = model

    async def list_models(self) -> list[ListedModel]:
        if self.list_error:
            raise self.list_error
        return [ListedModel("old", "Old", "2025-01-01"), ListedModel("new", "New", "2026-01-01")]

    def _build(self, model_id: str, effort: str | None) -> BaseChatModel:
        return self._model

    def create(self, model_id: str) -> BaseChatModel:
        self._model.requested_models.append(f"{self.name}:{model_id}")
        return self._model


class FakeAI:
    def __init__(self) -> None:
        self.model = FakeChatModel()
        keys = {"openai": "test", "anthropic": "test", "google": ""}
        self.llms = [
            FakeLLMProvider(LLMProviderName(name), key, self.model) for name, key in keys.items()
        ]
        self.transcript = "Glaciers carve valleys slowly"
        self.transcribed: list[bytes] = []
        self.spoken: list[tuple[str, str]] = []  # language and text
        self.concerns: dict[str, Concern] = {}  # by a word in the text

    def clients(self) -> AIClients:
        async def transcribe(audio_mp3: bytes) -> str:
            self.transcribed.append(audio_mp3)
            return self.transcript

        async def moderate(text: str) -> Concern | None:
            return next((found for word, found in self.concerns.items() if word in text), None)

        async def speak(text: str, language: str) -> bytes:
            self.spoken.append((language, text))
            return b"RIFF"

        return AIClients(self.llms, WordEmbeddings(), transcribe, moderate, speak)


class FakeCache:
    def __init__(self) -> None:
        self.saved: dict[str, str] = {}

    async def get(self, name: str) -> str | None:
        return self.saved.get(name)

    async def set(self, name: str, value: str) -> None:
        self.saved[name] = value


class FakeLocks:
    """Works like the real ones within one process, but never waits long."""

    def __init__(self) -> None:
        self._locks: defaultdict[str, asyncio.Lock] = defaultdict(asyncio.Lock)

    @asynccontextmanager
    async def hold(self, name: str) -> AsyncGenerator[None]:
        lock = self._locks[name]
        try:
            await asyncio.wait_for(lock.acquire(), timeout=1)
        except TimeoutError:
            raise SessionBusyError("busy") from None
        try:
            yield
        finally:
            lock.release()


class FakeJobs:
    """Runs each job at once instead of queueing it."""

    worker: WorkerServices
    is_down = False

    async def process_document(self, document_id: UUID) -> None:
        if not self.is_down:
            await self.worker.ingestion.process(document_id)

    async def summarize_session(self, session_id: UUID) -> None:
        if not self.is_down:
            await self.worker.summarizer.summarize(session_id)

    async def send_account_email(self, kind: AccountEmail, address: str) -> None:
        await self.worker.account_mailer.send(kind, address)


class FakeMailer:
    def __init__(self) -> None:
        self.sent: list[Email] = []

    async def send(self, email: Email) -> None:
        self.sent.append(email)

    def last_token(self) -> str:
        return self.sent[-1].body.split("#token=")[1].split()[0]
