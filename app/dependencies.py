"""Builds the services once at startup and hands them to the routes."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Annotated

import httpx
from fastapi import Depends, Request
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from app.core.config import Settings
from app.db.repository import DocumentRepository
from app.providers.registry import create_providers
from app.rag.clients import AIClients
from app.rag.media_loader import MediaLoader
from app.rag.vector_store import ChunkStore
from app.services.chat import ChatService
from app.services.documents import DocumentService
from app.services.ingestion import IngestionService
from app.services.sessions import SessionService


@dataclass(frozen=True)
class Services:
    settings: Settings
    repository: DocumentRepository
    documents: DocumentService
    ingestion: IngestionService
    chat: ChatService
    sessions: SessionService


@asynccontextmanager
async def run_services(
    settings: Settings, ai: AIClients, http: httpx.AsyncClient
) -> AsyncIterator[Services]:
    settings.uploads_dir.mkdir(parents=True, exist_ok=True)
    engine = create_async_engine(settings.database_url)
    repository = DocumentRepository(async_sessionmaker(engine, expire_on_commit=False))
    chunks = ChunkStore(settings.vectors_dir, ai.embeddings, settings.embedding_model)
    ingestion_model = ai.chat_model(settings.ingestion_model)
    ingestion = IngestionService(
        repository=repository,
        chunks=chunks,
        media_loader=MediaLoader(ai.transcribe, ingestion_model),
        splitter=RecursiveCharacterTextSplitter(
            chunk_size=settings.chunk_size, chunk_overlap=settings.chunk_overlap
        ),
        summary_model=ingestion_model,
        uploads_dir=settings.uploads_dir,
        workers=settings.ingestion_workers,
    )
    try:
        await ingestion.start()
        yield Services(
            settings=settings,
            repository=repository,
            documents=DocumentService(
                repository=repository,
                chunks=chunks,
                ingestion=ingestion,
                uploads_dir=settings.uploads_dir,
            ),
            ingestion=ingestion,
            chat=ChatService(
                repository=repository,
                chunks=chunks,
                chat_model=ai.chat_model,
                top_k=settings.retrieval_top_k,
                min_score=settings.retrieval_min_score,
                history_messages=settings.history_messages,
            ),
            sessions=SessionService(create_providers(settings, http)),
        )
    finally:
        await ingestion.stop()
        await engine.dispose()


def get_services(request: Request) -> Services:
    services: Services = request.app.state.services
    return services


ServicesDep = Annotated[Services, Depends(get_services)]
