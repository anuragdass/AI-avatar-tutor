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

    async def get_owned(self, document_id: str, user_id: str) -> DocumentRecord | None:
        async with self._sessions() as session:
            record: DocumentRecord | None = await session.scalar(
                select(DocumentRecord).where(
                    DocumentRecord.id == document_id, DocumentRecord.user_id == user_id
                )
            )
            return record

    async def list_owned(
        self, user_id: str, status: DocumentStatus | None = None
    ) -> Sequence[DocumentRecord]:
        query = select(DocumentRecord).where(DocumentRecord.user_id == user_id)
        if status:
            query = query.where(DocumentRecord.status == status)
        async with self._sessions() as session:
            return (await session.scalars(query.order_by(DocumentRecord.created_at))).all()

    async def get_for_processing(self, document_id: str) -> DocumentRecord | None:
        """Any owner's document. Only for background processing."""
        async with self._sessions() as session:
            return await session.get(DocumentRecord, document_id)

    async def list_unfinished(self) -> Sequence[DocumentRecord]:
        """Every owner's documents. Only for background processing."""
        unfinished = (DocumentStatus.PENDING, DocumentStatus.PROCESSING)
        async with self._sessions() as session:
            query = (
                select(DocumentRecord)
                .where(DocumentRecord.status.in_(unfinished))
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
