from collections.abc import Sequence
from uuid import UUID

from sqlalchemy import delete, select, update
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.db.models import DocumentRecord, Space


class SpaceRepository:
    """Stores spaces. Each method is its own transaction."""

    def __init__(self, sessions: async_sessionmaker[AsyncSession]) -> None:
        self._sessions = sessions

    async def add(self, user_id: UUID, name: str) -> Space:
        space = Space(user_id=user_id, name=name)
        async with self._sessions.begin() as session:
            session.add(space)
        return space

    async def get_owned(self, space_id: UUID, user_id: UUID) -> Space | None:
        async with self._sessions() as session:
            space: Space | None = await session.scalar(
                select(Space).where(Space.id == space_id, Space.user_id == user_id)
            )
            return space

    async def list_owned(self, user_id: UUID) -> Sequence[Space]:
        async with self._sessions() as session:
            query = select(Space).where(Space.user_id == user_id)
            return (await session.scalars(query.order_by(Space.last_active_at.desc()))).all()

    async def rename(self, space_id: UUID, name: str) -> None:
        async with self._sessions.begin() as session:
            await session.execute(update(Space).where(Space.id == space_id).values(name=name))

    async def delete(self, space_id: UUID) -> Sequence[str]:
        """Delete the space and everything in it. Return the names of its files on disk."""
        async with self._sessions.begin() as session:
            # The lock makes an upload that is being saved finish first or fail.
            await session.scalar(select(Space.id).where(Space.id == space_id).with_for_update())
            stored_names = (
                await session.scalars(
                    select(DocumentRecord.stored_name).where(DocumentRecord.space_id == space_id)
                )
            ).all()
            await session.execute(delete(Space).where(Space.id == space_id))
            return stored_names
