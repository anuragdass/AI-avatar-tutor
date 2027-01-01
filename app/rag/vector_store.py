from collections.abc import Sequence
from typing import Any, NamedTuple
from uuid import UUID

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from sqlalchemy import (
    CTE,
    ColumnElement,
    Float,
    Select,
    delete,
    func,
    insert,
    literal_column,
    select,
)
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.db.models import (
    KEYWORD_CONFIG,
    KEYWORD_INDEX,
    DocumentChunk,
    DocumentRecord,
    DocumentStatus,
)

_BATCH_SIZE = 256
_CANDIDATES = 50  # from each kind of search
_RRF_K = 60  # the usual value. Higher gives the top ranks less weight


class Match(NamedTuple):
    chunk: Document
    similarity: float  # in meaning, up to 1
    has_all_keywords: bool


class ChunkStore:
    """Stores and searches document chunks."""

    def __init__(
        self, sessions: async_sessionmaker[AsyncSession], embeddings: Embeddings, model: str
    ) -> None:
        self._sessions = sessions
        self._embeddings = embeddings
        self._model = model

    async def publish(self, document_id: UUID, chunks: Sequence[Document], summary: str) -> None:
        """Make a document searchable and ready, both at once. Replaces what was there."""
        rows = []
        for start in range(0, len(chunks), _BATCH_SIZE):
            batch = [chunk.page_content for chunk in chunks[start : start + _BATCH_SIZE]]
            vectors = await self._embeddings.aembed_documents(batch)
            rows += [
                {
                    "document_id": document_id,
                    "position": start + offset,
                    "location": chunks[start + offset].metadata.get("location"),
                    "content": content,
                    "embedding": vector,
                }
                for offset, (content, vector) in enumerate(zip(batch, vectors, strict=True))
            ]
        async with self._sessions.begin() as session:
            record = await session.get(DocumentRecord, document_id, with_for_update=True)
            if record is None:  # deleted while it was being processed
                return
            await session.execute(
                delete(DocumentChunk).where(DocumentChunk.document_id == document_id)
            )
            await session.execute(insert(DocumentChunk), rows)
            record.status = DocumentStatus.READY
            record.summary = summary
            record.chunk_count = len(rows)
            record.embedding_model = self._model
            record.error = None

    async def search(
        self, query: str, space_id: UUID, *, limit: int, min_score: float
    ) -> list[Match]:
        """Search the ready documents of a space by meaning and by keywords. Best match first.

        Empty when nothing is clearly about the query: no chunk is close enough in meaning, and
        none has all of its keywords. A single shared word is not enough.
        """
        vector = await self._embeddings.aembed_query(query)
        async with self._sessions() as session:
            statement = _hybrid_query(query, vector, space_id, self._model, limit)
            rows = (await session.execute(statement)).all()
        matches = [
            Match(
                Document(
                    row.content,
                    metadata={
                        "document_id": row.document_id,
                        "filename": row.filename,
                        "location": row.location,
                        "position": row.position,
                    },
                ),
                row.similarity,
                row.has_all_keywords,
            )
            for row in rows
            if row.similarity >= min_score or row.has_keyword
        ]
        is_covered = any(m.similarity >= min_score or m.has_all_keywords for m in matches)
        return matches[:limit] if is_covered else []


def _hybrid_query(
    query: str, vector: list[float], space_id: UUID, model: str, limit: int
) -> Select[*tuple[Any, ...]]:
    """Rank by meaning and by BM25, then combine both with reciprocal rank fusion.

    Fusion uses only the ranks, because the two kinds of score cannot be compared.
    """
    chunk = DocumentChunk
    in_space = chunk.document_id.in_(
        select(DocumentRecord.id).where(
            DocumentRecord.space_id == space_id,
            DocumentRecord.status == DocumentStatus.READY,
            DocumentRecord.embedding_model == model,
        )
    )
    distance = chunk.embedding.cosine_distance(vector)
    # Lower is better, and 0 means that no word matches.
    bm25 = chunk.content.op("<@>", return_type=Float)(func.to_bm25query(query, KEYWORD_INDEX))
    candidates = max(_CANDIDATES, limit)

    def ranked(score: ColumnElement[float], *conditions: ColumnElement[bool]) -> CTE:
        best = (
            select(chunk.id, score.label("score"))
            .where(in_space, *conditions)
            .order_by(score, chunk.id)
            .limit(candidates)
            .subquery()
        )
        rank = func.row_number().over(order_by=(best.c.score, best.c.id))
        return select(best.c.id, rank.label("rank")).cte()

    by_meaning, by_keywords = ranked(distance), ranked(bm25, bm25 < 0)

    def points(ranking: CTE) -> ColumnElement[float]:
        return func.coalesce(1.0 / (_RRF_K + ranking.c.rank), 0.0)

    fused = (
        select(
            func.coalesce(by_meaning.c.id, by_keywords.c.id).label("id"),
            by_keywords.c.id.is_not(None).label("has_keyword"),
            (points(by_meaning) + points(by_keywords)).label("points"),
        )
        .select_from(by_meaning)
        .join(by_keywords, by_meaning.c.id == by_keywords.c.id, full=True)
        .subquery()
    )
    config: ColumnElement[Any] = literal_column(f"'{KEYWORD_CONFIG}'::regconfig")
    has_all_keywords = func.to_tsvector(config, chunk.content).bool_op("@@")(
        func.plainto_tsquery(config, query)
    )
    return (
        select(
            chunk.document_id,
            DocumentRecord.filename,
            chunk.location,
            chunk.position,
            chunk.content,
            (1 - distance).label("similarity"),
            has_all_keywords.label("has_all_keywords"),
            fused.c.has_keyword,
        )
        .join(fused, fused.c.id == chunk.id)
        .join(DocumentRecord, DocumentRecord.id == chunk.document_id)
        .order_by(fused.c.points.desc(), distance, chunk.id)
    )
