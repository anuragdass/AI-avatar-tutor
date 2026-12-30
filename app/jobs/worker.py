"""Entry point for the worker and the scheduler: `celery -A app.jobs.worker`."""

from typing import Any

from celery.signals import setup_logging, worker_ready

from app.core.config import get_settings
from app.core.logging import configure_logging
from app.jobs.queue import REFRESH_MODELS, create_celery

celery = create_celery(get_settings())


@setup_logging.connect
def _configure_logging(**_: Any) -> None:
    configure_logging(get_settings().log_level)


@worker_ready.connect
def _load_models(**_: Any) -> None:
    """The schedule only starts an hour from now."""
    celery.send_task(REFRESH_MODELS)
