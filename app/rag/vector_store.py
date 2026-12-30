from pathlib import Path
from typing import NamedTuple

import chromadb
from chromadb.config import Settings as ChromaSettings
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

_BATCH_SIZE = 256


class Match(NamedTuple):
    chunk: Document
    score: float


class ChunkStore:
    """Stores and searches document chunks by cosine similarity."""

    def __init__(self, directory: Path, embeddings: Embeddings, embedding_model: str) -> None:
        client = chromadb.PersistentClient(
            path=str(directory), settings=ChromaSettings(anonymized_telemetry=False)
        )
        self._store = Chroma(
            client=client,
            # Vectors from different embedding models cannot be compared.
            collection_name=f"chunks-{embedding_model}",
            embedding_function=embeddings,
            collection_configuration={"hnsw": {"space": "cosine"}},
        )

    async def add(self, document_id: str, chunks: list[Document]) -> None:
        for start in range(0, len(chunks), _BATCH_SIZE):
            batch = chunks[start : start + _BATCH_SIZE]
            ids = [f"{document_id}:{start + offset}" for offset in range(len(batch))]
            await self._store.aadd_documents(batch, ids=ids)

    async def search(
        self, query: str, document_ids: list[str], *, limit: int, min_score: float
    ) -> list[Match]:
        """Best match first."""
        results = await self._store.asimilarity_search_with_relevance_scores(
            query, k=limit, filter={"document_id": {"$in": list(document_ids)}}
        )
        return [Match(chunk, score) for chunk, score in results if score >= min_score]

    async def delete(self, document_id: str) -> None:
        await self._store.adelete(where={"document_id": document_id})
