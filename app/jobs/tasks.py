"""Celery tasks. Each one only calls a service, on one event loop per worker process."""

import asyncio
from collections.abc import Callable, Coroutine
from functools import cache
from typing import Any
from uuid import UUID

from aiosmtplib import SMTPException
from celery import shared_task

from app.auth.emails import AccountEmail
from app.auth.mailer import create_mailer
from app.core.config import get_settings
from app.dependencies import WorkerServices, open_external, run_worker_services
from app.jobs import queue
from app.llm.catalog import ModelListError


@cache
def _process() -> tuple[asyncio.Runner, WorkerServices]:
    """Built on first use, because connections must not be shared across a fork."""
    runner = asyncio.Runner()

    async def start() -> WorkerServices:
        settings = get_settings()
        external = await open_external(settings).__aenter__()
        mailer = create_mailer(settings)
        return await run_worker_services(settings, external, mailer).__aenter__()

    return runner, runner.run(start())


def _run(job: Callable[[WorkerServices], Coroutine[Any, Any, None]]) -> None:
    runner, services = _process()
    runner.run(job(services))


@shared_task(name=queue.PROCESS_DOCUMENT, time_limit=queue.DOCUMENT_TIME_LIMIT)
def process_document(document_id: str) -> None:
    _run(lambda services: services.ingestion.process(UUID(document_id)))


@shared_task(
    name=queue.SEND_ACCOUNT_EMAIL,
    autoretry_for=(SMTPException, OSError),
    retry_backoff=5,
    max_retries=5,
)
def send_account_email(kind: str, address: str) -> None:
    _run(lambda services: services.account_mailer.send(AccountEmail(kind), address))


@shared_task(name=queue.RECOVER_DOCUMENTS)
def recover_documents() -> None:
    _run(lambda services: services.ingestion.recover())


@shared_task(
    name=queue.REFRESH_MODELS, autoretry_for=(ModelListError,), retry_backoff=30, max_retries=5
)
def refresh_models() -> None:
    _run(lambda services: services.catalog.refresh())


@shared_task(name=queue.DELETE_EXPIRED)
def delete_expired() -> None:
    _run(lambda services: services.accounts.delete_expired())
    _run(lambda services: services.ingestion.delete_unused_files())


@shared_task(name=queue.SUMMARIZE_SESSION)
def summarize_session(session_id: str) -> None:
    _run(lambda services: services.summarizer.summarize(UUID(session_id)))
