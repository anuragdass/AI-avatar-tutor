"""Builds the services once at startup and hands them to the routes."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Annotated, Any

import httpx
from fastapi import Depends, Request
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sqlalchemy import event
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from app.auth.mailer import Mailer
from app.auth.repository import AccountRepository
from app.auth.service import AuthService
from app.core.config import Settings, TutorMode
from app.core.usage import UsageLimits
from app.db.models import User
from app.db.repository import DocumentRepository
from app.llm.catalog import ModelCatalog
from app.providers.registry import create_session_providers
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
    catalog: ModelCatalog
    auth: AuthService
    mailer: Mailer
    repository: DocumentRepository
    documents: DocumentService
    ingestion: IngestionService
    chat: ChatService
    sessions: SessionService
    limits: UsageLimits


def _enforce_foreign_keys(connection: Any, _: object) -> None:
    """SQLite ignores foreign keys unless each connection asks for them."""
    connection.execute("PRAGMA foreign_keys=ON")


@asynccontextmanager
async def run_services(
    settings: Settings, ai: AIClients, http: httpx.AsyncClient, mailer: Mailer
) -> AsyncIterator[Services]:
    settings.uploads_dir.mkdir(parents=True, exist_ok=True)
    engine = create_async_engine(settings.database_url)
    event.listen(engine.sync_engine, "connect", _enforce_foreign_keys)
    sessions = async_sessionmaker(engine, expire_on_commit=False)
    repository = DocumentRepository(sessions)
    chunks = ChunkStore(settings.vectors_dir, ai.embeddings, settings.embedding_model)
    catalog = ModelCatalog(ai.llm_providers, settings.default_chat_model)
    ingestion_model = catalog.create(settings.ingestion_model)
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
        catalog.start()
        await ingestion.start()
        yield Services(
            settings=settings,
            catalog=catalog,
            auth=AuthService(settings, AccountRepository(sessions), mailer),
            mailer=mailer,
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
                catalog=catalog,
                router_model=settings.router_model,
                moderate=ai.moderate,
                top_k=settings.retrieval_top_k,
                min_score=settings.retrieval_min_score,
                history_messages=settings.history_messages,
            ),
            limits=UsageLimits(settings),
            sessions=SessionService(
                create_session_providers(settings, http),
                defaults={
                    TutorMode.AUDIO: settings.default_audio_provider,
                    TutorMode.VIDEO: settings.default_video_provider,
                },
            ),
        )
    finally:
        await ingestion.stop()
        await catalog.stop()
        await engine.dispose()


def get_services(request: Request) -> Services:
    services: Services = request.app.state.services
    return services


ServicesDep = Annotated[Services, Depends(get_services)]


def get_current_user(request: Request) -> User:
    """The user AuthMiddleware signed in. Fails on paths the middleware leaves public."""
    user: User = request.state.user
    return user


CurrentUser = Annotated[User, Depends(get_current_user)]
