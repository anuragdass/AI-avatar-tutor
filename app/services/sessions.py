from collections.abc import Sequence
from uuid import UUID

from app.core.errors import MessageNotFoundError, SessionNotFoundError
from app.db.models import Message, StudySession
from app.db.sessions import StudySessionRepository


class StudySessionService:
    """Manages study sessions. ChatService runs the conversation in them."""

    def __init__(self, repository: StudySessionRepository) -> None:
        self._repository = repository

    async def create(self, space_id: UUID, title: str | None) -> StudySession:
        return await self._repository.add(space_id, title)

    async def list_in_space(self, space_id: UUID) -> Sequence[StudySession]:
        return await self._repository.list_in_space(space_id)

    async def get(self, user_id: UUID, session_id: UUID) -> StudySession:
        record = await self._repository.get_owned(session_id, user_id)
        if record is None:
            raise SessionNotFoundError("The session does not exist.")
        return record

    async def rename(self, user_id: UUID, session_id: UUID, title: str) -> StudySession:
        await self.get(user_id, session_id)
        await self._repository.rename(session_id, title)
        return await self.get(user_id, session_id)

    async def delete(self, user_id: UUID, session_id: UUID) -> None:
        await self.get(user_id, session_id)
        await self._repository.delete(session_id)

    async def list_messages(
        self, user_id: UUID, session_id: UUID, *, before: int | None, limit: int
    ) -> Sequence[Message]:
        await self.get(user_id, session_id)
        return await self._repository.list_messages(session_id, before=before, limit=limit)

    async def set_heard(
        self, user_id: UUID, session_id: UUID, message_id: UUID, heard_chars: int
    ) -> None:
        await self.get(user_id, session_id)
        if not await self._repository.set_heard(session_id, message_id, heard_chars):
            raise MessageNotFoundError("The session has no such tutor message.")
