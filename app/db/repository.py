from collections.abc import Sequence
from datetime import datetime
from typing import Any

from sqlalchemy import ColumnElement, and_, delete, or_, select, text, update
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.db.models import DocumentRecord, DocumentStatus, utc_now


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

    # Any owner's documents, only for background jobs:

    async def claim(self, document_id: str, *, abandoned_before: datetime) -> DocumentRecord | None:
        """Take a document that is waiting or abandoned. Only one job can succeed."""
        async with self._sessions.begin() as session:
            record: DocumentRecord | None = await session.scalar(
                update(DocumentRecord)
                .where(
                    DocumentRecord.id == document_id,
                    or_(
                        DocumentRecord.status == DocumentStatus.PENDING,
                        _abandoned(abandoned_before),
                    ),
                )
                .values(status=DocumentStatus.PROCESSING, attempts=DocumentRecord.attempts + 1)
                .returning(DocumentRecord)
            )
            return record

    async def list_stuck(
        self, *, waiting_since: datetime, abandoned_before: datetime
    ) -> Sequence[str]:
        async with self._sessions() as session:
            query = (
                select(DocumentRecord.id)
                .where(
                    or_(
                        and_(
                            DocumentRecord.status == DocumentStatus.PENDING,
                            DocumentRecord.updated_at < waiting_since,
                        ),
                        _abandoned(abandoned_before),
                    )
                )
                .order_by(DocumentRecord.created_at)
            )
            return (await session.scalars(query)).all()

    async def touch(self, document_id: str) -> None:
        await self.update(document_id, updated_at=utc_now())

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


def _abandoned(before: datetime) -> ColumnElement[bool]:
    """Running jobs keep `updated_at` fresh, so an old value means the job died."""
    return and_(
        DocumentRecord.status == DocumentStatus.PROCESSING, DocumentRecord.updated_at < before
    )
