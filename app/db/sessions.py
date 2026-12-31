from collections.abc import Sequence
from uuid import UUID

from sqlalchemy import delete, func, select, update
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.core.errors import (
    MessageConflictError,
    SessionAlreadyStartedError,
    SessionNotFoundError,
)
from app.db.models import Message, MessageRole, MessageStatus, Space, StudySession, utc_now

_TITLE_CHARS = 60


class StudySessionRepository:
    """Stores study sessions and their messages. Each method is its own transaction."""

    def __init__(self, sessions: async_sessionmaker[AsyncSession]) -> None:
        self._sessions = sessions

    async def add(self, space_id: UUID, title: str | None) -> StudySession:
        record = StudySession(space_id=space_id, title=title)
        async with self._sessions.begin() as session:
            session.add(record)
        return record

    async def get(self, session_id: UUID) -> StudySession | None:
        """Any owner's session, only for background jobs and requests that checked the owner."""
        async with self._sessions() as session:
            return await session.get(StudySession, session_id)

    async def get_owned(self, session_id: UUID, user_id: UUID) -> StudySession | None:
        async with self._sessions() as session:
            record: StudySession | None = await session.scalar(
                select(StudySession)
                .join(Space)
                .where(StudySession.id == session_id, Space.user_id == user_id)
            )
            return record

    async def list_in_space(self, space_id: UUID) -> Sequence[StudySession]:
        async with self._sessions() as session:
            query = select(StudySession).where(StudySession.space_id == space_id)
            return (await session.scalars(query.order_by(StudySession.last_active_at.desc()))).all()

    async def rename(self, session_id: UUID, title: str) -> None:
        async with self._sessions.begin() as session:
            await session.execute(
                update(StudySession).where(StudySession.id == session_id).values(title=title)
            )

    async def delete(self, session_id: UUID) -> None:
        async with self._sessions.begin() as session:
            await session.execute(delete(StudySession).where(StudySession.id == session_id))

    async def list_messages(
        self, session_id: UUID, *, before: int | None, limit: int
    ) -> Sequence[Message]:
        """The newest messages before a position, oldest first."""
        query = select(Message).where(Message.session_id == session_id)
        if before is not None:
            query = query.where(Message.position < before)
        async with self._sessions() as session:
            newest = await session.scalars(query.order_by(Message.position.desc()).limit(limit))
            return newest.all()[::-1]

    async def list_unsummarized(self, record: StudySession) -> Sequence[Message]:
        """What was said since the summary. Leaves out replies that failed or never finished."""
        query = select(Message).where(
            Message.session_id == record.id,
            Message.position > record.summarized_through,
            Message.status.in_((MessageStatus.COMPLETE, MessageStatus.INTERRUPTED)),
        )
        async with self._sessions() as session:
            return (await session.scalars(query.order_by(Message.position))).all()

    async def save_summary(self, record: StudySession, summary: str, through: int) -> None:
        """Does nothing when another job has summarized the session in the meantime."""
        async with self._sessions.begin() as session:
            await session.execute(
                update(StudySession)
                .where(
                    StudySession.id == record.id,
                    StudySession.summarized_through == record.summarized_through,
                )
                .values(summary=summary, summarized_through=through)
            )

    async def begin_opening(self, session_id: UUID) -> UUID:
        """Make room for the tutor's greeting. An earlier greeting is replaced."""
        async with self._sessions.begin() as session:
            await _lock(session, session_id)
            has_started = await session.scalar(
                select(Message.id)
                .where(Message.session_id == session_id, Message.role == MessageRole.USER)
                .limit(1)
            )
            if has_started:
                raise SessionAlreadyStartedError("This session has already started.")
            await session.execute(delete(Message).where(Message.session_id == session_id))
            return await _add_reply(session, session_id)

    async def begin_turn(self, session_id: UUID, message_id: UUID, content: str) -> UUID:
        """Save the user's message and make room for the reply. Return the reply's ID.

        Sending the newest message again replaces its reply, so a retry never repeats it.
        """
        async with self._sessions.begin() as session:
            record = await _lock(session, session_id)
            existing = await session.get(Message, message_id)
            if existing is None:
                session.add(
                    Message(
                        id=message_id,
                        session_id=session_id,
                        role=MessageRole.USER,
                        content=content,
                    )
                )
                await session.flush()  # so that it comes before the reply
            else:
                newest = await session.scalar(
                    select(func.max(Message.position)).where(
                        Message.session_id == session_id, Message.role == MessageRole.USER
                    )
                )
                if existing.session_id != session_id or existing.position != newest:
                    raise MessageConflictError("This message ID is already in use.")
                existing.content = content
                await session.execute(
                    delete(Message).where(
                        Message.session_id == session_id, Message.position > existing.position
                    )
                )
            record.last_active_at = utc_now()
            record.title = record.title or _title(content)
            return await _add_reply(session, session_id)

    async def finish_reply(
        self,
        reply_id: UUID,
        *,
        content: str,
        status: MessageStatus,
        sources: list[dict[str, object]],
    ) -> None:
        async with self._sessions.begin() as session:
            await session.execute(
                update(Message)
                .where(Message.id == reply_id)
                .values(content=content, status=status, sources=sources)
            )

    async def set_heard(self, session_id: UUID, message_id: UUID, heard_chars: int) -> bool:
        """Return False when the session has no such tutor message."""
        async with self._sessions.begin() as session:
            updated = await session.scalar(
                update(Message)
                .where(
                    Message.id == message_id,
                    Message.session_id == session_id,
                    Message.role == MessageRole.ASSISTANT,
                )
                .values(heard_chars=heard_chars)
                .returning(Message.id)
            )
            return updated is not None


async def _lock(session: AsyncSession, session_id: UUID) -> StudySession:
    record = await session.get(StudySession, session_id, with_for_update=True)
    if record is None:
        raise SessionNotFoundError("The session does not exist.")
    # Only one reply runs at a time, so one that still looks unfinished lost its server.
    await session.execute(
        update(Message)
        .where(Message.session_id == session_id, Message.status == MessageStatus.STREAMING)
        .values(status=MessageStatus.FAILED)
    )
    return record


async def _add_reply(session: AsyncSession, session_id: UUID) -> UUID:
    reply = Message(
        session_id=session_id, role=MessageRole.ASSISTANT, status=MessageStatus.STREAMING
    )
    session.add(reply)
    await session.flush()
    return reply.id


def _title(content: str) -> str:
    line = " ".join(content.split())
    return line if len(line) <= _TITLE_CHARS else line[: _TITLE_CHARS - 1].rstrip() + "…"
