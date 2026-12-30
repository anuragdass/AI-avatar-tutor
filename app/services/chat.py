"""Runs one turn of the conversation."""

import logging
from collections.abc import AsyncGenerator, AsyncIterator, Sequence
from typing import Literal

from langchain_core.documents import Document
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, SystemMessage
from pydantic import BaseModel, Field

from app.db.models import DocumentRecord, DocumentStatus
from app.db.repository import DocumentRepository
from app.rag import prompts
from app.rag.clients import ChatModelFactory
from app.rag.messages import human_message
from app.rag.vector_store import ChunkStore
from app.schemas.chat import (
    CameraFrame,
    ChatEvent,
    ChatMessage,
    ChatRequest,
    DoneEvent,
    ErrorEvent,
    Source,
    SourcesEvent,
    TokenEvent,
)

logger = logging.getLogger(__name__)

_EXCERPT_CHARS = 240
_OPENING_MESSAGE = "(The learner has just joined.)"


class TurnPlan(BaseModel):
    """How to handle the learner's latest message."""

    action: Literal["answer", "overview", "look", "converse"]
    search_query: str = Field(description="Standalone query for answer, otherwise empty")


class ChatService:
    def __init__(
        self,
        *,
        repository: DocumentRepository,
        chunks: ChunkStore,
        chat_model: ChatModelFactory,
        top_k: int,
        min_score: float,
        history_messages: int,
    ) -> None:
        self._repository = repository
        self._chunks = chunks
        self._chat_model = chat_model
        self._top_k = top_k
        self._min_score = min_score
        self._history_messages = history_messages

    async def stream(
        self, user_id: str, request: ChatRequest, model_id: str
    ) -> AsyncGenerator[ChatEvent]:
        """Yield the reply. Closing the iterator cancels the model call."""
        try:
            async for event in self._reply(user_id, request, self._chat_model(model_id)):
                yield event
            yield DoneEvent()
        except Exception:
            logger.exception("Chat turn failed")
            yield ErrorEvent(code="chat_failed", message="I had trouble answering. Try again.")

    async def _reply(
        self, user_id: str, request: ChatRequest, model: BaseChatModel
    ) -> AsyncIterator[ChatEvent]:
        documents = await self._repository.list_owned(user_id, DocumentStatus.READY)
        if not documents:
            yield TokenEvent(text=prompts.NO_DOCUMENTS_REPLY)
            return

        history = _to_messages(request.messages[-self._history_messages :], request.image)
        if not history:
            opening = prompts.OPENING_TASK.format(material=_format_summaries(documents))
            async for event in self._speak(model, opening, [human_message(_OPENING_MESSAGE)]):
                yield event
            return

        plan = await self._plan(model, history, documents)
        match plan.action:
            case "answer":
                query = plan.search_query.strip() or request.messages[-1].content
                found = await self._chunks.search(
                    query,
                    [document.id for document in documents],
                    limit=self._top_k,
                    min_score=self._min_score,
                )
                if not found:
                    yield TokenEvent(text=prompts.NOT_COVERED_REPLY)
                    return
                yield SourcesEvent(sources=_to_sources(found))
                task = prompts.ANSWER_TASK.format(material=_format_chunks(found))
            case "overview":
                task = prompts.OVERVIEW_TASK.format(material=_format_summaries(documents))
            case "look":
                if request.image is None:
                    yield TokenEvent(text=prompts.NO_CAMERA_REPLY)
                    return
                task = prompts.LOOK_TASK
            case "converse":
                task = prompts.CONVERSE_TASK

        async for event in self._speak(model, task, history):
            yield event

    async def _plan(
        self,
        model: BaseChatModel,
        history: list[BaseMessage],
        documents: Sequence[DocumentRecord],
    ) -> TurnPlan:
        files = "\n".join(f"- {document.filename}" for document in documents)
        system = SystemMessage(prompts.PLANNER_PROMPT.format(files=files))
        planner = model.with_structured_output(TurnPlan, method="json_schema")
        plan = await planner.ainvoke([system, *history])
        return TurnPlan.model_validate(plan)

    async def _speak(
        self, model: BaseChatModel, task: str, history: list[BaseMessage]
    ) -> AsyncIterator[TokenEvent]:
        system = SystemMessage(prompts.TUTOR_PROMPT.format(task=task))
        spoke = False
        async for chunk in model.astream([system, *history]):
            if chunk.text:
                spoke = True
                yield TokenEvent(text=chunk.text)
        if not spoke:  # the provider's safety system can end a reply without any text
            yield TokenEvent(text=prompts.DECLINED_REPLY)


def _to_messages(messages: list[ChatMessage], image: CameraFrame | None) -> list[BaseMessage]:
    converted: list[BaseMessage] = []
    for index, message in enumerate(messages):
        if message.role == "assistant":
            suffix = " [interrupted]" if message.interrupted else ""
            converted.append(AIMessage(message.content + suffix))
        elif image and index == len(messages) - 1:
            converted.append(human_message(message.content, image.data, image.media_type))
        else:
            converted.append(human_message(message.content))
    return converted


def _label(chunk: Document) -> str:
    location = chunk.metadata.get("location")
    return f"{chunk.metadata['filename']}{f', {location}' if location else ''}"


def _format_chunks(chunks: list[Document]) -> str:
    return "\n\n".join(f"[{_label(chunk)}]\n{chunk.page_content}" for chunk in chunks)


def _format_summaries(documents: Sequence[DocumentRecord]) -> str:
    return "\n\n".join(f"[{document.filename}]\n{document.summary}" for document in documents)


def _to_sources(chunks: list[Document]) -> list[Source]:
    """One source per place in a file, best match first."""
    sources: dict[tuple[str, str | None], Source] = {}
    for chunk in chunks:
        document_id, location = chunk.metadata["document_id"], chunk.metadata.get("location")
        sources.setdefault(
            (document_id, location),
            Source(
                document_id=document_id,
                filename=chunk.metadata["filename"],
                location=location,
                excerpt=chunk.page_content[:_EXCERPT_CHARS],
            ),
        )
    return list(sources.values())
