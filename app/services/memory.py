"""What the tutor remembers of a session: a summary of the older part, then the newest messages."""

import logging
from collections.abc import Sequence
from dataclasses import dataclass
from uuid import UUID

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, SystemMessage, trim_messages
from langchain_core.messages.utils import count_tokens_approximately

from app.db.models import Message, MessageRole, MessageStatus, StudySession
from app.db.sessions import StudySessionRepository
from app.guardrails.text import enclose
from app.rag.messages import human_message
from app.rag.prompts import SESSION_SUMMARY_PROMPT

logger = logging.getLogger(__name__)

# Only reached when summaries keep failing. Then the oldest messages are left out.
_HARD_LIMIT_TOKENS = 24_000


@dataclass(frozen=True)
class Memory:
    summary: str | None
    messages: list[BaseMessage]
    needs_summary: bool


class MemoryReader:
    def __init__(
        self, repository: StudySessionRepository, *, max_tokens: int, keep_messages: int
    ) -> None:
        self._repository = repository
        self._max_tokens = max_tokens
        self._keep_messages = keep_messages

    async def load(self, session: StudySession) -> Memory:
        messages = to_messages(await self._repository.list_unsummarized(session))
        return Memory(
            summary=session.summary,
            messages=trim_messages(
                messages,
                max_tokens=_HARD_LIMIT_TOKENS,
                token_counter=count_tokens_approximately,
                strategy="last",
            ),
            needs_summary=self._is_long(messages),
        )

    async def list_old(self, session: StudySession) -> Sequence[Message]:
        """The messages that should move into the summary now."""
        records = await self._repository.list_unsummarized(session)
        return records[: -self._keep_messages] if self._is_long(to_messages(records)) else []

    def _is_long(self, messages: list[BaseMessage]) -> bool:
        return (
            len(messages) > self._keep_messages
            and count_tokens_approximately(messages) > self._max_tokens
        )


class MemorySummarizer:
    """Runs in a worker, so that no reply waits for it."""

    def __init__(
        self, repository: StudySessionRepository, reader: MemoryReader, model: BaseChatModel
    ) -> None:
        self._repository = repository
        self._reader = reader
        self._model = model

    async def summarize(self, session_id: UUID) -> None:
        """Safe to repeat: without enough new messages it does nothing."""
        session = await self._repository.get(session_id)
        if session is None or not (old := await self._reader.list_old(session)):
            return
        transcript = "\n".join(
            f"{'Tutor' if isinstance(message, AIMessage) else 'Learner'}: {message.text}"
            for message in to_messages(old)
        )
        messages: list[BaseMessage] = [SystemMessage(SESSION_SUMMARY_PROMPT)]
        if session.summary:
            messages.append(human_message(enclose("summary", session.summary)))
        messages.append(human_message(enclose("transcript", transcript)))
        reply = await self._model.ainvoke(messages)
        if summary := reply.text.strip():
            await self._repository.save_summary(session, summary, through=old[-1].position)
        else:
            logger.warning("Got an empty summary for session %s", session_id)


def to_messages(records: Sequence[Message]) -> list[BaseMessage]:
    converted: list[BaseMessage] = []
    for record in records:
        if record.role == MessageRole.USER:
            converted.append(human_message(record.content))
            continue
        # The learner knows only what they heard, so the tutor remembers only that.
        heard = record.content[: record.heard_chars]
        was_cut = record.status == MessageStatus.INTERRUPTED or len(heard) < len(record.content)
        if heard.strip():
            converted.append(AIMessage(heard + (" [interrupted]" if was_cut else "")))
    return converted
