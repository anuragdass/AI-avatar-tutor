"""Builds the services: one set for the API, another for the background workers."""

from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Annotated

import httpx
from fastapi import Depends, Request
from langchain_text_splitters import RecursiveCharacterTextSplitter
from redis.asyncio import Redis
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.auth.account_mailer import AccountMailer
from app.auth.mailer import Mailer
from app.auth.repository import AccountRepository
from app.auth.service import AuthService
from app.core.config import Settings, TutorMode
from app.core.locks import Locks, RedisLocks
from app.core.usage import UsageLimits
from app.db.documents import DocumentRepository
from app.db.engine import open_database
from app.db.models import User
from app.db.sessions import StudySessionRepository
from app.db.spaces import SpaceRepository
from app.jobs.queue import CeleryJobQueue, JobQueue, create_celery
from app.llm.catalog import Cache, ModelCatalog
from app.providers.registry import create_session_providers
from app.rag.clients import AIClients, create_ai_clients
from app.rag.media_loader import MediaLoader
from app.rag.vector_store import ChunkStore
from app.services.chat import ChatService
from app.services.connections import ConnectionService
from app.services.documents import DocumentService
from app.services.ingestion import IngestionService
from app.services.memory import MemoryReader, MemorySummarizer
from app.services.sessions import StudySessionService
from app.services.spaces import SpaceService
from app.services.speech import SpeechService


@dataclass(frozen=True)
class External:
    """Everything outside this process, except the database. Tests replace all of it."""

    ai: AIClients
    http: httpx.AsyncClient
    cache: Cache
    locks: Locks
    jobs: JobQueue


@asynccontextmanager
async def open_external(settings: Settings) -> AsyncGenerator[External]:
    async with (
        httpx.AsyncClient(timeout=15) as http,
        Redis.from_url(
            settings.redis_url, decode_responses=True, socket_timeout=5, socket_connect_timeout=5
        ) as cache,
    ):
        yield External(
            ai=create_ai_clients(settings),
            http=http,
            cache=cache,
            locks=RedisLocks(cache),
            jobs=CeleryJobQueue(create_celery(settings)),
        )


@dataclass(frozen=True)
class Services:
    settings: Settings
    catalog: ModelCatalog
    auth: AuthService
    spaces: SpaceService
    documents: DocumentService
    sessions: StudySessionService
    chat: ChatService
    connections: ConnectionService
    speech: SpeechService
    limits: UsageLimits
    database: async_sessionmaker[AsyncSession]

    async def ping(self) -> None:
        async with self.database() as session:
            await session.execute(text("SELECT 1"))


def _create_memory_reader(settings: Settings, repository: StudySessionRepository) -> MemoryReader:
    return MemoryReader(
        repository,
        max_tokens=settings.memory_max_tokens,
        keep_messages=settings.memory_keep_messages,
    )


@asynccontextmanager
async def run_services(settings: Settings, external: External) -> AsyncGenerator[Services]:
    settings.uploads_dir.mkdir(parents=True, exist_ok=True)
    ai = external.ai
    catalog = ModelCatalog(ai.llm_providers, settings.default_chat_model, external.cache)
    async with open_database(settings) as database:
        document_repository = DocumentRepository(database)
        session_repository = StudySessionRepository(database)
        documents = DocumentService(
            repository=document_repository,
            jobs=external.jobs,
            uploads_dir=settings.uploads_dir,
            max_bytes_per_user=settings.max_storage_bytes_per_user,
        )
        yield Services(
            settings=settings,
            catalog=catalog,
            auth=AuthService(settings, AccountRepository(database), external.jobs),
            spaces=SpaceService(SpaceRepository(database), documents),
            documents=documents,
            sessions=StudySessionService(session_repository),
            chat=ChatService(
                documents=document_repository,
                sessions=session_repository,
                memory=_create_memory_reader(settings, session_repository),
                locks=external.locks,
                jobs=external.jobs,
                chunks=ChunkStore(database, ai.embeddings, settings.embedding_model),
                catalog=catalog,
                router_model=settings.router_model,
                moderate=ai.moderate,
                top_k=settings.retrieval_top_k,
                min_score=settings.retrieval_min_score,
            ),
            connections=ConnectionService(
                create_session_providers(settings, external.http),
                defaults={
                    TutorMode.AUDIO: settings.default_audio_provider,
                    TutorMode.VIDEO: settings.default_video_provider,
                },
            ),
            speech=SpeechService(ai.transcribe, ai.speak),
            limits=UsageLimits(settings),
            database=database,
        )


@dataclass(frozen=True)
class WorkerServices:
    ingestion: IngestionService
    account_mailer: AccountMailer
    accounts: AccountRepository
    catalog: ModelCatalog
    summarizer: MemorySummarizer


@asynccontextmanager
async def run_worker_services(
    settings: Settings, external: External, mailer: Mailer
) -> AsyncGenerator[WorkerServices]:
    ai = external.ai
    catalog = ModelCatalog(ai.llm_providers, settings.default_chat_model, external.cache)
    ingestion_model = catalog.create(settings.ingestion_model)
    async with open_database(settings) as database:
        accounts = AccountRepository(database)
        session_repository = StudySessionRepository(database)
        yield WorkerServices(
            ingestion=IngestionService(
                repository=DocumentRepository(database),
                chunks=ChunkStore(database, ai.embeddings, settings.embedding_model),
                media_loader=MediaLoader(ai.transcribe, ingestion_model),
                splitter=RecursiveCharacterTextSplitter(
                    chunk_size=settings.chunk_size, chunk_overlap=settings.chunk_overlap
                ),
                summary_model=ingestion_model,
                uploads_dir=settings.uploads_dir,
                jobs=external.jobs,
                embedding_model=settings.embedding_model,
            ),
            account_mailer=AccountMailer(settings, accounts, mailer),
            accounts=accounts,
            catalog=catalog,
            summarizer=MemorySummarizer(
                session_repository,
                _create_memory_reader(settings, session_repository),
                ingestion_model,
            ),
        )


def get_services(request: Request) -> Services:
    services: Services = request.app.state.services
    return services


ServicesDep = Annotated[Services, Depends(get_services)]


def get_current_user(request: Request) -> User:
    """The user AuthMiddleware signed in. Fails on paths the middleware leaves public."""
    user: User = request.state.user
    return user


CurrentUser = Annotated[User, Depends(get_current_user)]
