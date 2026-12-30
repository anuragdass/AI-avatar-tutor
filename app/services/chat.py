"""Runs one turn of the conversation."""

import asyncio
import logging
from collections.abc import AsyncGenerator, Sequence
from contextlib import aclosing
from dataclasses import dataclass
from typing import Any, Literal

from langchain_core.documents import Document
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, SystemMessage
from pydantic import BaseModel, Field

from app.db.models import DocumentRecord, DocumentStatus
from app.db.repository import DocumentRepository
from app.guardrails.moderation import Concern, Moderator, UnsafeReplyError, watch
from app.guardrails.text import PERSONAL, SENSITIVE, clean, enclose
from app.llm.catalog import ModelCatalog
from app.rag import prompts
from app.rag.messages import human_message
from app.rag.vector_store import ChunkStore, Match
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
from app.services.background import Background

logger = logging.getLogger(__name__)

_EXCERPT_CHARS = 240
_SOURCE_RATIO = 0.75
_OPENING_MESSAGE = "(The learner has just joined.)"


class TurnPlan(BaseModel):
    """How to handle the learner's latest message."""

    action: Literal["answer", "overview", "look", "converse", "decline"]
    search_query: str = Field(description="Empty when the latest message names its topic in full")


@dataclass(frozen=True)
class _Turn:
    model: BaseChatModel
    model_options: dict[str, Any]
    router_options: dict[str, Any]
    documents: Sequence[DocumentRecord]
    history: list[BaseMessage]
    has_image: bool


class ChatService:
    def __init__(
        self,
        *,
        repository: DocumentRepository,
        chunks: ChunkStore,
        catalog: ModelCatalog,
        router_model: str,
        moderate: Moderator,
        top_k: int,
        min_score: float,
        history_messages: int,
    ) -> None:
        self._repository = repository
        self._chunks = chunks
        self._catalog = catalog
        self._router_model = router_model
        self._router = catalog.create(router_model).with_structured_output(
            TurnPlan, method="json_schema"
        )
        self._moderate = moderate
        self._top_k = top_k
        self._min_score = min_score
        self._history_messages = history_messages

    async def stream(
        self, user_id: str, request: ChatRequest, model_id: str
    ) -> AsyncGenerator[ChatEvent]:
        """Yield the reply. Closing the iterator cancels the model calls."""
        try:
            async with aclosing(self._reply(user_id, request, model_id)) as reply:
                async for event in reply:
                    yield event
            yield DoneEvent()
        except UnsafeReplyError:
            logger.warning("Withdrew a harmful reply from %s", model_id)
            yield ErrorEvent(code="reply_withdrawn", message=prompts.DECLINED_REPLY)
        except Exception:
            logger.exception("Chat turn failed")
            yield ErrorEvent(code="chat_failed", message="I had trouble answering. Try again.")

    async def _reply(
        self, user_id: str, request: ChatRequest, model_id: str
    ) -> AsyncGenerator[ChatEvent]:
        documents = await self._repository.list_owned(user_id, DocumentStatus.READY)
        if not documents:
            yield TokenEvent(text=prompts.NO_DOCUMENTS_REPLY)
            return
        turn = _Turn(
            model=self._catalog.create(model_id),
            model_options=self._catalog.user_options(model_id, user_id),
            router_options=self._catalog.user_options(self._router_model, user_id),
            documents=documents,
            history=_to_messages(request.messages[-self._history_messages :], request.image),
            has_image=request.image is not None,
        )
        if not turn.history:
            turn.history.append(human_message(_OPENING_MESSAGE))
            summaries = _format_summaries(documents)
            async with aclosing(self._speak(turn, prompts.OPENING_TASK, summaries)) as opening:
                async for greeting in opening:
                    yield greeting
            return

        latest = clean(request.messages[-1].content, PERSONAL)
        # Most messages are complete questions about the files, so start answering while the
        # message is still being checked. Nothing is sent before the checks have passed.
        draft = None if turn.has_image else Background(self._answer(turn, latest))
        try:
            plan, concern = await asyncio.gather(self._plan(turn), self._moderate(latest))
            if concern:
                refusals = {Concern.SELF_HARM: prompts.SELF_HARM_REPLY}
                yield TokenEvent(text=refusals.get(concern, prompts.DECLINED_REPLY))
            elif plan.action == "answer":
                query = plan.search_query.strip()
                is_complete = not query or len(turn.history) == 1
                if draft and is_complete:
                    answer = draft.items()
                else:
                    answer = self._answer(turn, query or latest)
                async with aclosing(answer):
                    async for event in answer:
                        yield event
            else:
                async with aclosing(self._respond(turn, plan)) as response:
                    async for event in response:
                        yield event
        finally:
            if draft:
                await draft.cancel()

    async def _plan(self, turn: _Turn) -> TurnPlan:
        names = "\n".join(document.filename for document in turn.documents)
        plan = await self._router.ainvoke(
            [
                SystemMessage(prompts.PLANNER_PROMPT),
                human_message(enclose("files", clean(names, SENSITIVE))),
                *turn.history,
            ],
            **turn.router_options,
        )
        return TurnPlan.model_validate(plan)

    async def _answer(self, turn: _Turn, query: str) -> AsyncGenerator[ChatEvent]:
        found = await self._chunks.search(
            query,
            [document.id for document in turn.documents],
            limit=self._top_k,
            min_score=self._min_score,
        )
        if not found:
            yield TokenEvent(text=prompts.NOT_COVERED_REPLY)
            return
        yield SourcesEvent(sources=_to_sources(found))
        material = _format_chunks([match.chunk for match in found])
        async with aclosing(self._speak(turn, prompts.ANSWER_TASK, material)) as speech:
            async for event in speech:
                yield event

    async def _respond(self, turn: _Turn, plan: TurnPlan) -> AsyncGenerator[ChatEvent]:
        material = None
        match plan.action:
            case "overview":
                task, material = prompts.OVERVIEW_TASK, _format_summaries(turn.documents)
            case "look" if turn.has_image:
                task = prompts.LOOK_TASK
            case "look":
                yield TokenEvent(text=prompts.NO_CAMERA_REPLY)
                return
            case "converse":
                task = prompts.CONVERSE_TASK
            case _:
                yield TokenEvent(text=prompts.OFF_TOPIC_REPLY)
                return
        async with aclosing(self._speak(turn, task, material)) as speech:
            async for event in speech:
                yield event

    async def _speak(
        self, turn: _Turn, task: str, material: str | None = None
    ) -> AsyncGenerator[TokenEvent]:
        messages: list[BaseMessage] = [SystemMessage(prompts.TUTOR_PROMPT.format(task=task))]
        if material:  # files are untrusted, so they never go in the system message
            messages.append(human_message(enclose("material", material)))
        messages += turn.history

        async def text() -> AsyncGenerator[str]:
            async for chunk in turn.model.astream(messages, **turn.model_options):
                if spoken := chunk.text.replace("`", ""):  # a voice would read these out
                    yield spoken

        spoke = False
        async with aclosing(text()) as words, aclosing(watch(words, self._moderate)) as reply:
            async for piece in reply:
                spoke = True
                yield TokenEvent(text=piece)
        if not spoke:  # the provider's safety system can end a reply without any text
            yield TokenEvent(text=prompts.DECLINED_REPLY)


def _to_messages(messages: list[ChatMessage], image: CameraFrame | None) -> list[BaseMessage]:
    converted: list[BaseMessage] = []
    for index, message in enumerate(messages):
        content = clean(message.content, PERSONAL)
        if message.role == "assistant":
            suffix = " [interrupted]" if message.interrupted else ""
            converted.append(AIMessage(content + suffix))
        elif image and index == len(messages) - 1:
            converted.append(human_message(content, image.data, image.media_type))
        else:
            converted.append(human_message(content))
    return converted


def _label(chunk: Document) -> str:
    location = chunk.metadata.get("location")
    return f"{chunk.metadata['filename']}{f', {location}' if location else ''}"


def _format_chunks(chunks: list[Document]) -> str:
    return "\n\n".join(f"[{_label(chunk)}]\n{chunk.page_content}" for chunk in chunks)


def _format_summaries(documents: Sequence[DocumentRecord]) -> str:
    return "\n\n".join(f"[{document.filename}]\n{document.summary}" for document in documents)


def _to_sources(found: list[Match]) -> list[Source]:
    """One source per place in a file, best match first. Leaves out much weaker matches."""
    sources: dict[tuple[str, str | None], Source] = {}
    for chunk, score in found:
        if score < found[0].score * _SOURCE_RATIO:
            continue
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
