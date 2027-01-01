from collections.abc import Sequence
from datetime import datetime
from typing import Any
from uuid import UUID

from sqlalchemy import ColumnElement, and_, delete, func, or_, select, update
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.db.models import DocumentChunk, DocumentRecord, DocumentStatus, Space, User, utc_now


class DocumentRepository:
    """Stores document records. Each method is its own transaction."""

    def __init__(self, sessions: async_sessionmaker[AsyncSession]) -> None:
        self._sessions = sessions

    async def add(
        self, record: DocumentRecord, *, user_id: UUID, max_bytes: int
    ) -> DocumentRecord | None:
        """Return None when the user's files would take up more than `max_bytes`."""
        async with self._sessions.begin() as session:
            # The lock makes uploads count one by one, so together they cannot pass the limit.
            await session.scalar(select(User.id).where(User.id == user_id).with_for_update())
            used = await session.scalar(
                select(func.sum(DocumentRecord.size_bytes))
                .join(Space)
                .where(Space.user_id == user_id)
            )
            if (used or 0) + record.size_bytes > max_bytes:
                return None
            session.add(record)
        return record

    async def get_owned(self, document_id: UUID, user_id: UUID) -> DocumentRecord | None:
        async with self._sessions() as session:
            record: DocumentRecord | None = await session.scalar(
                select(DocumentRecord)
                .join(Space)
                .where(DocumentRecord.id == document_id, Space.user_id == user_id)
            )
            return record

    async def list_in_space(self, space_id: UUID) -> Sequence[DocumentRecord]:
        async with self._sessions() as session:
            query = select(DocumentRecord).where(DocumentRecord.space_id == space_id)
            return (await session.scalars(query.order_by(DocumentRecord.created_at))).all()

    async def list_passages(
        self, document_id: UUID, positions: Sequence[int]
    ) -> Sequence[DocumentChunk]:
        async with self._sessions() as session:
            query = select(DocumentChunk).where(
                DocumentChunk.document_id == document_id, DocumentChunk.position.in_(positions)
            )
            return (await session.scalars(query.order_by(DocumentChunk.position))).all()

    async def list_stored_names(self) -> set[str]:
        """Every file that a document still needs."""
        async with self._sessions() as session:
            return set((await session.scalars(select(DocumentRecord.stored_name))).all())

    # Any owner's documents, only for background jobs:

    async def claim(
        self, document_id: UUID, *, abandoned_before: datetime
    ) -> DocumentRecord | None:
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

    async def reset_outdated(self, embedding_model: str) -> Sequence[UUID]:
        """Mark documents as waiting when another model made their vectors."""
        async with self._sessions.begin() as session:
            outdated = await session.scalars(
                update(DocumentRecord)
                .where(
                    DocumentRecord.status == DocumentStatus.READY,
                    DocumentRecord.embedding_model != embedding_model,
                )
                .values(status=DocumentStatus.PENDING, attempts=0)
                .returning(DocumentRecord.id)
            )
            return outdated.all()

    async def list_stuck(
        self, *, waiting_since: datetime, abandoned_before: datetime
    ) -> Sequence[UUID]:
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

    async def touch(self, document_id: UUID) -> None:
        await self.update(document_id, updated_at=utc_now())

    async def update(self, document_id: UUID, **values: Any) -> None:
        async with self._sessions.begin() as session:
            await session.execute(
                update(DocumentRecord).where(DocumentRecord.id == document_id).values(**values)
            )

    async def delete(self, document_id: UUID) -> None:
        async with self._sessions.begin() as session:
            await session.execute(delete(DocumentRecord).where(DocumentRecord.id == document_id))


def _abandoned(before: datetime) -> ColumnElement[bool]:
    """Running jobs keep `updated_at` fresh, so an old value means the job died."""
    return and_(
        DocumentRecord.status == DocumentStatus.PROCESSING, DocumentRecord.updated_at < before
    )
