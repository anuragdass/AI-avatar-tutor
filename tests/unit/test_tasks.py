import asyncio
from collections.abc import Callable, Iterator
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4

import pytest
from aiosmtplib import SMTPException
from celery import Celery

from app.auth.emails import AccountEmail
from app.core.config import Settings
from app.jobs import tasks
from app.jobs.queue import create_celery
from app.llm.catalog import ModelListError

ID = uuid4()


@pytest.fixture
def services(settings: Settings) -> Iterator[MagicMock]:
    services = MagicMock()
    for service in ("ingestion", "summarizer", "account_mailer", "accounts", "catalog"):
        setattr(services, service, AsyncMock())
    celery: Celery = create_celery(settings.model_copy(update={"redis_url": "memory://"}))
    celery.conf.update(task_always_eager=True, task_eager_propagates=False)
    celery.set_current()
    with asyncio.Runner() as runner, patch.object(tasks, "_process", lambda: (runner, services)):
        yield services


@pytest.mark.parametrize(
    ("task", "args", "called"),
    [
        (tasks.process_document, [str(ID)], lambda s: s.ingestion.process.assert_awaited_with(ID)),
        (
            tasks.summarize_session,
            [str(ID)],
            lambda s: s.summarizer.summarize.assert_awaited_with(ID),
        ),
        (
            tasks.send_account_email,
            ["verify", "a@b.c"],
            lambda s: s.account_mailer.send.assert_awaited_with(AccountEmail.VERIFY, "a@b.c"),
        ),
        (tasks.recover_documents, [], lambda s: s.ingestion.recover.assert_awaited_once()),
        (tasks.refresh_models, [], lambda s: s.catalog.refresh.assert_awaited_once()),
    ],
)
def test_each_task_calls_its_service(
    services: MagicMock,
    task: Callable[..., None],
    args: list[str],
    called: Callable[[MagicMock], None],
) -> None:
    task(*args)
    called(services)


def test_cleaning_up(services: MagicMock) -> None:
    tasks.delete_expired()
    services.accounts.delete_expired.assert_awaited_once()
    services.ingestion.delete_unused_files.assert_awaited_once()


def test_an_email_is_sent_again_after_a_failure(services: MagicMock) -> None:
    services.account_mailer.send.side_effect = [SMTPException("busy"), None]
    tasks.send_account_email.apply(("verify", "a@b.c"))
    assert services.account_mailer.send.await_count == 2


def test_models_are_listed_again_after_a_failure(services: MagicMock) -> None:
    services.catalog.refresh.side_effect = [ModelListError("down"), None]
    tasks.refresh_models.apply()
    assert services.catalog.refresh.await_count == 2


def test_a_failed_document_is_not_tried_again_by_celery(services: MagicMock) -> None:
    """The recovery job does that, and gives up after a few attempts."""
    services.ingestion.process.side_effect = RuntimeError
    assert tasks.process_document.apply((str(ID),)).failed()
    assert services.ingestion.process.await_count == 1
