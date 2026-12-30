"""Builds the services: one set for the API, another for the background workers."""

from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Annotated

import chromadb
import httpx
from chromadb.api import ClientAPI
from chromadb.config import Settings as ChromaSettings
from fastapi import Depends, Request
from langchain_text_splitters import RecursiveCharacterTextSplitter
from redis.asyncio import Redis

from app.auth.account_mailer import AccountMailer
from app.auth.mailer import Mailer
from app.auth.repository import AccountRepository
from app.auth.service import AuthService
from app.core.config import Settings, TutorMode
from app.core.usage import UsageLimits
from app.db.engine import open_database
from app.db.models import User
from app.db.repository import DocumentRepository
from app.jobs.queue import CeleryJobQueue, JobQueue, create_celery
from app.llm.catalog import Cache, ModelCatalog
from app.providers.registry import create_session_providers
from app.rag.clients import AIClients, create_ai_clients
from app.rag.media_loader import MediaLoader
from app.rag.vector_store import ChunkStore
from app.services.chat import ChatService
from app.services.documents import DocumentService
from app.services.ingestion import IngestionService
from app.services.sessions import SessionService


@dataclass(frozen=True)
class External:
    """Everything outside this process, except the database. Tests replace all of it."""

    ai: AIClients
    http: httpx.AsyncClient
    vectors: ClientAPI
    cache: Cache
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
            vectors=chromadb.HttpClient(
                host=settings.chroma_host,
                port=settings.chroma_port,
                settings=ChromaSettings(anonymized_telemetry=False),
            ),
            cache=cache,
            jobs=CeleryJobQueue(create_celery(settings)),
        )


@dataclass(frozen=True)
class Services:
    settings: Settings
    catalog: ModelCatalog
    auth: AuthService
    repository: DocumentRepository
    documents: DocumentService
    chat: ChatService
    sessions: SessionService
    limits: UsageLimits


@asynccontextmanager
async def run_services(settings: Settings, external: External) -> AsyncGenerator[Services]:
    settings.uploads_dir.mkdir(parents=True, exist_ok=True)
    ai = external.ai
    chunks = ChunkStore(external.vectors, ai.embeddings, settings.embedding_model)
    catalog = ModelCatalog(ai.llm_providers, settings.default_chat_model, external.cache)
    async with open_database(settings) as sessions:
        repository = DocumentRepository(sessions)
        yield Services(
            settings=settings,
            catalog=catalog,
            auth=AuthService(settings, AccountRepository(sessions), external.jobs),
            repository=repository,
            documents=DocumentService(
                repository=repository,
                chunks=chunks,
                jobs=external.jobs,
                uploads_dir=settings.uploads_dir,
            ),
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
            sessions=SessionService(
                create_session_providers(settings, external.http),
                defaults={
                    TutorMode.AUDIO: settings.default_audio_provider,
                    TutorMode.VIDEO: settings.default_video_provider,
                },
            ),
            limits=UsageLimits(settings),
        )


@dataclass(frozen=True)
class WorkerServices:
    ingestion: IngestionService
    account_mailer: AccountMailer
    accounts: AccountRepository
    catalog: ModelCatalog


@asynccontextmanager
async def run_worker_services(
    settings: Settings, external: External, mailer: Mailer
) -> AsyncGenerator[WorkerServices]:
    ai = external.ai
    catalog = ModelCatalog(ai.llm_providers, settings.default_chat_model, external.cache)
    ingestion_model = catalog.create(settings.ingestion_model)
    async with open_database(settings) as sessions:
        accounts = AccountRepository(sessions)
        yield WorkerServices(
            ingestion=IngestionService(
                repository=DocumentRepository(sessions),
                chunks=ChunkStore(external.vectors, ai.embeddings, settings.embedding_model),
                media_loader=MediaLoader(ai.transcribe, ingestion_model),
                splitter=RecursiveCharacterTextSplitter(
                    chunk_size=settings.chunk_size, chunk_overlap=settings.chunk_overlap
                ),
                summary_model=ingestion_model,
                uploads_dir=settings.uploads_dir,
                jobs=external.jobs,
            ),
            account_mailer=AccountMailer(settings, accounts, mailer),
            accounts=accounts,
            catalog=catalog,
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
