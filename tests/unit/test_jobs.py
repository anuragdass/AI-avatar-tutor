from unittest.mock import patch
from uuid import uuid4

import pytest
from celery import Celery
from kombu.exceptions import OperationalError

from app.auth.emails import AccountEmail
from app.core.config import Settings
from app.core.errors import QueueUnavailableError
from app.jobs import tasks
from app.jobs.queue import DOCUMENTS_QUEUE, QUICK_QUEUE, CeleryJobQueue, create_celery


@pytest.fixture
def celery(settings: Settings) -> Celery:
    return create_celery(settings.model_copy(update={"redis_url": "memory://"}))


async def test_jobs_reach_a_task_on_the_right_queue(celery: Celery) -> None:
    jobs = CeleryJobQueue(celery)
    with celery.connection_for_read() as connection:
        document_id, session_id = uuid4(), uuid4()
        await jobs.process_document(document_id)
        await jobs.summarize_session(session_id)
        await jobs.send_account_email(AccountEmail.VERIFY, "ada@example.com")
        for queue, args in [
            (DOCUMENTS_QUEUE, [str(document_id)]),
            (QUICK_QUEUE, [str(session_id)]),
            (QUICK_QUEUE, ["verify", "ada@example.com"]),
        ]:
            message = connection.SimpleQueue(queue).get(timeout=1)
            assert message.payload[0] == args
            assert message.headers["task"] in celery.tasks


def test_scheduled_jobs_exist(celery: Celery) -> None:
    assert tasks  # importing them registers them
    assert {entry["task"] for entry in celery.conf.beat_schedule.values()} <= set(celery.tasks)


async def test_when_the_queue_is_down(celery: Celery) -> None:
    jobs = CeleryJobQueue(celery)
    with patch.object(celery, "send_task", side_effect=OperationalError):
        await jobs.process_document(uuid4())  # the recovery job picks it up later
        await jobs.summarize_session(uuid4())  # the next turn asks again
        with pytest.raises(QueueUnavailableError):
            await jobs.send_account_email(AccountEmail.VERIFY, "ada@example.com")
