from collections.abc import Sequence
from typing import Any

from sqlalchemy import delete, select, text, update
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.db.models import DocumentRecord, DocumentStatus


class DocumentRepository:
    """Stores document records. Each method is its own transaction."""

    def __init__(self, sessions: async_sessionmaker[AsyncSession]) -> None:
        self._sessions = sessions

    async def ping(self) -> None:
        async with self._sessions() as session:
            await session.execute(text("SELECT 1"))

    async def add(self, record: DocumentRecord) -> DocumentRecord:
        async with self._sessions.begin() as session:
            session.add(record)
        return record

    async def get(self, document_id: str) -> DocumentRecord | None:
        async with self._sessions() as session:
            return await session.get(DocumentRecord, document_id)

    async def list_all(self) -> Sequence[DocumentRecord]:
        async with self._sessions() as session:
            query = select(DocumentRecord).order_by(DocumentRecord.created_at)
            return (await session.scalars(query)).all()

    async def list_by_status(self, *statuses: DocumentStatus) -> Sequence[DocumentRecord]:
        async with self._sessions() as session:
            query = (
                select(DocumentRecord)
                .where(DocumentRecord.status.in_(statuses))
                .order_by(DocumentRecord.created_at)
            )
            return (await session.scalars(query)).all()

    async def update(self, document_id: str, **values: Any) -> bool:
        """Return False when the document no longer exists."""
        async with self._sessions.begin() as session:
            updated = await session.scalar(
                update(DocumentRecord)
                .where(DocumentRecord.id == document_id)
                .values(**values)
                .returning(DocumentRecord.id)
            )
            return updated is not None

    async def delete(self, document_id: str) -> None:
        async with self._sessions.begin() as session:
            await session.execute(delete(DocumentRecord).where(DocumentRecord.id == document_id))
