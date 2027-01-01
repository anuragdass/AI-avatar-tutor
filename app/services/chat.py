"""Runs one turn of the conversation."""

import asyncio
import logging
from collections.abc import AsyncGenerator, Sequence
from contextlib import aclosing, asynccontextmanager
from dataclasses import dataclass, field, replace
from typing import Any, Literal
from uuid import UUID

import anyio
from langchain_core.documents import Document
from langchain_core.exceptions import OutputParserException
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from pydantic import BaseModel, Field, ValidationError

from app.core.errors import SessionNotFoundError
from app.core.locks import Locks
from app.db.documents import DocumentRepository
from app.db.models import DocumentRecord, DocumentStatus, MessageStatus
from app.db.sessions import StudySessionRepository
from app.guardrails.moderation import Concern, Moderator, UnsafeReplyError, watch
from app.guardrails.text import PERSONAL, SENSITIVE, clean, enclose
from app.jobs.queue import JobQueue
from app.llm.catalog import ModelCatalog
from app.rag import prompts
from app.rag.messages import ask_for_same_language, human_message
from app.rag.vector_store import ChunkStore, Match
from app.schemas.chat import (
    CameraFrame,
    ChatEvent,
    DoneEvent,
    ErrorEvent,
    LanguageEvent,
    MessageCreate,
    Source,
    SourcesEvent,
    StartedEvent,
    TokenEvent,
)
from app.services.background import Background
from app.services.memory import Memory, MemoryReader

logger = logging.getLogger(__name__)

_EXCERPT_CHARS = 240
_SOURCE_RATIO = 0.75
_OPENING_MESSAGE = "(The learner has just joined.)"


class TurnPlan(BaseModel):
    """How to handle the learner's latest message."""

    action: Literal["answer", "overview", "recall", "look", "converse", "decline"]
    search_query: str = Field(description="Empty when the latest message names its topic in full")
    language: str = Field(
        description="The language of the latest message, in English, such as Hindi. If the learner "
        "asks for a reply in another language, that one"
    )


@dataclass
class Turn:
    """One message from the learner and the reply to it."""

    user_id: UUID
    space_id: UUID
    session_id: UUID
    model_id: str
    reply_id: UUID
    latest: str | None  # None when the tutor opens the session
    image: CameraFrame | None
    memory: Memory
    # What the learner has been sent so far:
    reply: str = ""
    sources: list[Source] = field(default_factory=list)
    status: MessageStatus = MessageStatus.INTERRUPTED
    is_saved: bool = False


@dataclass(frozen=True)
class _Context:
    """What the models work with in one turn."""

    model: BaseChatModel
    model_options: dict[str, Any]
    router_options: dict[str, Any]
    space_id: UUID
    documents: Sequence[DocumentRecord]
    summary: str | None
    history: list[BaseMessage]
    has_image: bool
    is_opening: bool
    language: str = ""  # known once the message has been routed


class ChatService:
    def __init__(
        self,
        *,
        documents: DocumentRepository,
        sessions: StudySessionRepository,
        memory: MemoryReader,
        locks: Locks,
        jobs: JobQueue,
        chunks: ChunkStore,
        catalog: ModelCatalog,
        router_model: str,
        moderate: Moderator,
        top_k: int,
        min_score: float,
    ) -> None:
        self._documents = documents
        self._sessions = sessions
        self._memory = memory
        self._locks = locks
        self._jobs = jobs
        self._chunks = chunks
        self._catalog = catalog
        self._router_model = router_model
        self._router = catalog.create(router_model).with_structured_output(
            TurnPlan, method="json_schema"
        )
        self._moderate = moderate
        self._top_k = top_k
        self._min_score = min_score

    @asynccontextmanager
    async def open_turn(
        self, user_id: UUID, session_id: UUID, message: MessageCreate, model_id: str
    ) -> AsyncGenerator[Turn]:
        """Save the learner's message, and on leaving, whatever the tutor got to say.

        The caller has checked that the session is the user's. Only one turn per session runs.
        """
        latest = None if message.content is None else clean(message.content, PERSONAL)
        async with self._locks.hold(f"session:{session_id}"):
            if latest is None:
                reply_id = await self._sessions.begin_opening(session_id)
            else:
                reply_id = await self._sessions.begin_turn(session_id, message.id, latest)
            session = await self._sessions.get(session_id)
            if session is None:
                raise SessionNotFoundError("The session does not exist.")
            turn = Turn(
                user_id=user_id,
                space_id=session.space_id,
                session_id=session_id,
                model_id=model_id,
                reply_id=reply_id,
                latest=latest,
                image=message.image,
                memory=await self._memory.load(session),
            )
            try:
                yield turn
            finally:
                # Shielded, because a learner who interrupts cancels this request.
                with anyio.CancelScope(shield=True):
                    await self._save(turn)

    async def _save(self, turn: Turn) -> None:
        if turn.is_saved:
            return
        # An interruption also stops the harm checks that were still running.
        was_cut = turn.status == MessageStatus.INTERRUPTED and turn.reply
        if was_cut and await self._moderate(turn.reply):
            turn.reply, turn.sources = prompts.DECLINED_REPLY, []
        await self._sessions.finish_reply(
            turn.reply_id,
            content=clean(turn.reply, ()),
            status=turn.status,
            # Excerpts are left out, so deleting a document leaves no copy of its text here.
            sources=[
                source.model_dump(mode="json", exclude={"excerpt"}) for source in turn.sources
            ],
        )
        turn.is_saved = True
        if turn.memory.needs_summary:
            await self._jobs.summarize_session(turn.session_id)

    async def stream(self, turn: Turn) -> AsyncGenerator[ChatEvent]:
        """Yield the reply. Closing the iterator cancels the model calls."""
        yield StartedEvent(message_id=turn.reply_id)
        end: ChatEvent = DoneEvent()
        try:
            async with aclosing(self._reply(turn)) as reply:
                async for event in reply:
                    if isinstance(event, TokenEvent):
                        turn.reply += event.text
                    elif isinstance(event, SourcesEvent):
                        turn.sources = event.sources
                    yield event
            turn.status = MessageStatus.COMPLETE
        except UnsafeReplyError:
            logger.warning("Withdrew a harmful reply from %s", turn.model_id)
            turn.reply, turn.sources = prompts.DECLINED_REPLY, []
            turn.status = MessageStatus.COMPLETE
            end = ErrorEvent(code="reply_withdrawn", message=prompts.DECLINED_REPLY)
        except Exception:
            logger.exception("Chat turn failed")
            turn.status = MessageStatus.FAILED
            end = ErrorEvent(code="chat_failed", message="I had trouble answering. Try again.")
        await self._save(turn)  # before the end, so the history is right once the reply is done
        yield end

    async def _reply(self, turn: Turn) -> AsyncGenerator[ChatEvent]:
        uploaded = await self._documents.list_in_space(turn.space_id)
        documents = [document for document in uploaded if document.status == DocumentStatus.READY]
        if not documents:
            yield TokenEvent(text=_nothing_to_teach(uploaded))
            return
        history = turn.memory.messages
        if turn.latest is not None and turn.image:
            image = turn.image
            history = [*history[:-1], human_message(turn.latest, image.data, image.media_type)]
        context = _Context(
            model=self._catalog.create(turn.model_id),
            model_options=self._catalog.user_options(turn.model_id, turn.user_id),
            router_options=self._catalog.user_options(self._router_model, turn.user_id),
            space_id=turn.space_id,
            documents=documents,
            summary=turn.memory.summary,
            history=history or [human_message(_OPENING_MESSAGE)],
            has_image=turn.image is not None,
            is_opening=turn.latest is None,
        )
        if turn.latest is None:
            summaries = _format_summaries(documents)
            async with aclosing(self._speak(context, prompts.OPENING_TASK, summaries)) as opening:
                async for greeting in opening:
                    yield greeting
            return

        # Most messages are complete questions about the files, so start answering while the
        # message is still being checked. Nothing is sent before the checks have passed.
        # A model that takes one request at a time would only be slowed down by this.
        can_draft = not context.has_image and self._catalog.answers_in_parallel(turn.model_id)
        draft = Background(self._answer(context, turn.latest)) if can_draft else None
        try:
            plan, concern = await asyncio.gather(self._plan(context), self._moderate(turn.latest))
            context = replace(context, language=plan.language)
            if concern:
                refusals = {Concern.SELF_HARM: prompts.SELF_HARM_REPLY}
                yield TokenEvent(text=refusals.get(concern, prompts.DECLINED_REPLY))
            elif plan.action == "answer":
                query = plan.search_query.strip()
                is_complete = not query or len(context.history) == 1
                if draft and is_complete:
                    answer = draft.items()
                else:
                    answer = self._answer(context, query or turn.latest)
                async with aclosing(answer):
                    async for event in answer:
                        yield event
                        if isinstance(event, SourcesEvent) and plan.language:
                            yield LanguageEvent(language=plan.language)
            else:
                async with aclosing(self._respond(context, plan)) as response:
                    async for event in response:
                        yield event
        finally:
            if draft:
                await draft.cancel()

    async def _plan(self, context: _Context) -> TurnPlan:
        names = "\n".join(document.filename for document in context.documents)
        messages = [
            SystemMessage(prompts.PLANNER_PROMPT),
            human_message(enclose("files", clean(names, SENSITIVE))),
            *_format_memory(context),
            *context.history,
        ]
        try:
            plan = await self._router.ainvoke(messages, **context.router_options)
            return TurnPlan.model_validate(plan)
        except (OutputParserException, ValidationError):
            # The safest guess: it says only what the files say.
            logger.warning("The router returned an unusable plan", exc_info=True)
            return TurnPlan(action="answer", search_query="", language="")

    async def _answer(self, context: _Context, query: str) -> AsyncGenerator[ChatEvent]:
        found = await self._chunks.search(
            query,
            context.space_id,
            limit=self._top_k,
            min_score=self._min_score,
        )
        if not found:
            yield TokenEvent(text=prompts.NOT_COVERED_REPLY)
            return
        yield SourcesEvent(sources=_to_sources(found))
        material = _format_chunks([match.chunk for match in found])
        async with aclosing(self._speak(context, prompts.ANSWER_TASK, material)) as speech:
            async for event in speech:
                yield event

    async def _respond(self, context: _Context, plan: TurnPlan) -> AsyncGenerator[ChatEvent]:
        material = None
        match plan.action:
            case "overview":
                task, material = prompts.OVERVIEW_TASK, _format_summaries(context.documents)
            case "recall":
                task = prompts.RECALL_TASK
            case "look" if context.has_image:
                task = prompts.LOOK_TASK
            case "look":
                yield TokenEvent(text=prompts.NO_CAMERA_REPLY)
                return
            case "converse":
                task = prompts.CONVERSE_TASK
            case _:
                yield TokenEvent(text=prompts.OFF_TOPIC_REPLY)
                return
        if context.language:
            yield LanguageEvent(language=context.language)
        async with aclosing(self._speak(context, task, material)) as speech:
            async for event in speech:
                yield event

    async def _speak(
        self, context: _Context, task: str, material: str | None = None
    ) -> AsyncGenerator[TokenEvent]:
        messages: list[BaseMessage] = [SystemMessage(prompts.TUTOR_PROMPT.format(task=task))]
        if material:  # files are untrusted, so they never go in the system message
            messages.append(human_message(enclose("material", material)))
        messages += _format_memory(context)
        *earlier, latest = context.history
        if context.is_opening or not isinstance(latest, HumanMessage):
            messages += context.history
        else:
            messages += [*earlier, ask_for_same_language(latest, context.language)]

        async def text() -> AsyncGenerator[str]:
            async for chunk in context.model.astream(messages, **context.model_options):
                if spoken := chunk.text.replace("`", ""):  # a voice would read these out
                    yield spoken

        spoke = False
        async with aclosing(text()) as words, aclosing(watch(words, self._moderate)) as reply:
            async for piece in reply:
                spoke = True
                yield TokenEvent(text=piece)
        if not spoke:  # the provider's safety system can end a reply without any text
            yield TokenEvent(text=prompts.DECLINED_REPLY)


def _nothing_to_teach(uploaded: Sequence[DocumentRecord]) -> str:
    if not uploaded:
        return prompts.NO_DOCUMENTS_REPLY
    if all(document.status == DocumentStatus.FAILED for document in uploaded):
        return prompts.FAILED_DOCUMENTS_REPLY
    return prompts.STILL_READING_REPLY


def _format_memory(context: _Context) -> list[BaseMessage]:
    return [human_message(enclose("summary", context.summary))] if context.summary else []


def _label(chunk: Document) -> str:
    location = chunk.metadata.get("location")
    return f"{chunk.metadata['filename']}{f', {location}' if location else ''}"


def _format_chunks(chunks: list[Document]) -> str:
    return "\n\n".join(f"[{_label(chunk)}]\n{chunk.page_content}" for chunk in chunks)


def _format_summaries(documents: Sequence[DocumentRecord]) -> str:
    return "\n\n".join(f"[{document.filename}]\n{document.summary}" for document in documents)


def _to_sources(found: list[Match]) -> list[Source]:
    """One source per place in a file, best match first. Leaves out much weaker matches."""
    sources: dict[tuple[UUID, str | None], Source] = {}
    closest = max(match.similarity for match in found)
    for chunk, similarity, has_all_keywords in found:
        if similarity < closest * _SOURCE_RATIO and not has_all_keywords:
            continue
        document_id, location = chunk.metadata["document_id"], chunk.metadata.get("location")
        source = sources.setdefault(
            (document_id, location),
            Source(
                document_id=document_id,
                filename=chunk.metadata["filename"],
                location=location,
                excerpt=chunk.page_content[:_EXCERPT_CHARS],
            ),
        )
        source.passages.append(chunk.metadata["position"])
    return list(sources.values())
