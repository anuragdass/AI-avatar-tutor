"""Hands slow work to the Celery workers."""

import asyncio
import logging
from typing import Protocol
from uuid import UUID

from celery import Celery
from kombu.exceptions import OperationalError

from app.auth.emails import AccountEmail
from app.core.config import Settings
from app.core.errors import QueueUnavailableError

logger = logging.getLogger(__name__)

PROCESS_DOCUMENT = "process_document"
SEND_ACCOUNT_EMAIL = "send_account_email"
RECOVER_DOCUMENTS = "recover_documents"
REFRESH_MODELS = "refresh_models"
DELETE_EXPIRED = "delete_expired"
SUMMARIZE_SESSION = "summarize_session"

DOCUMENTS_QUEUE = "documents"
QUICK_QUEUE = "quick"  # so an email never waits behind a long video

DOCUMENT_TIME_LIMIT = 60 * 60
_MINUTE, _HOUR = 60, 60 * 60


class JobQueue(Protocol):
    async def process_document(self, document_id: UUID) -> None: ...

    async def summarize_session(self, session_id: UUID) -> None: ...

    async def send_account_email(self, kind: AccountEmail, address: str) -> None: ...


def create_celery(settings: Settings) -> Celery:
    celery = Celery("tutor", broker=settings.redis_url, include=["app.jobs.tasks"])
    celery.conf.update(
        task_ignore_result=True,
        task_default_queue=QUICK_QUEUE,
        task_routes={PROCESS_DOCUMENT: {"queue": DOCUMENTS_QUEUE}},
        # A job lost with its worker runs again. Each one is safe to repeat.
        task_acks_late=True,
        worker_prefetch_multiplier=1,
        task_time_limit=5 * _MINUTE,
        broker_connection_retry_on_startup=True,
        broker_transport_options={
            "visibility_timeout": 2 * DOCUMENT_TIME_LIMIT,  # longer than any job
            "socket_connect_timeout": 5,
        },
        worker_hijack_root_logger=False,
        beat_schedule={
            # `expires` keeps repeats from piling up while no worker is running.
            RECOVER_DOCUMENTS: _every(_MINUTE, RECOVER_DOCUMENTS),
            REFRESH_MODELS: _every(_HOUR, REFRESH_MODELS),
            DELETE_EXPIRED: _every(_HOUR, DELETE_EXPIRED),
        },
    )
    return celery


def _every(seconds: int, task: str) -> dict[str, object]:
    return {"task": task, "schedule": seconds, "options": {"expires": seconds}}


class CeleryJobQueue:
    def __init__(self, celery: Celery) -> None:
        self._celery = celery

    async def process_document(self, document_id: UUID) -> None:
        try:
            await self._send(PROCESS_DOCUMENT, str(document_id))
        except OperationalError:
            # The file is stored as pending, so the recovery job will find it.
            logger.exception("Could not queue document %s", document_id)

    async def summarize_session(self, session_id: UUID) -> None:
        try:
            await self._send(SUMMARIZE_SESSION, str(session_id))
        except OperationalError:
            # The messages stay in full until then, and the next turn asks again.
            logger.exception("Could not queue a summary of session %s", session_id)

    async def send_account_email(self, kind: AccountEmail, address: str) -> None:
        try:
            await self._send(SEND_ACCOUNT_EMAIL, kind.value, address)
        except OperationalError as exc:
            raise QueueUnavailableError("We could not send the email. Please try again.") from exc

    async def _send(self, task: str, *args: str) -> None:
        await asyncio.to_thread(self._celery.send_task, task, args)
