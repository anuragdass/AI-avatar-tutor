"""Makes sure only one request at a time works on something."""

import logging
from collections.abc import AsyncGenerator
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from typing import Protocol

import anyio
from redis.asyncio import Redis
from redis.exceptions import RedisError

from app.core.errors import LocksUnavailableError, SessionBusyError

logger = logging.getLogger(__name__)

_EXPIRES_SECONDS = 5 * 60  # frees the lock if this server stops. Longer than any reply.
_WAIT_SECONDS = 5  # enough for a cancelled reply to be saved
_RETRY_SECONDS = 0.02


class Locks(Protocol):
    def hold(self, name: str) -> AbstractAsyncContextManager[None]:
        """Wait briefly for the lock, then raise SessionBusyError."""
        ...


class RedisLocks:
    def __init__(self, redis: Redis) -> None:
        self._redis = redis

    @asynccontextmanager
    async def hold(self, name: str) -> AsyncGenerator[None]:
        lock = self._redis.lock(
            f"lock:{name}",
            timeout=_EXPIRES_SECONDS,
            sleep=_RETRY_SECONDS,
            blocking_timeout=_WAIT_SECONDS,
        )
        try:
            has_lock = await lock.acquire()
        except RedisError as exc:
            raise LocksUnavailableError("The tutor is not available. Try again soon.") from exc
        if not has_lock:
            raise SessionBusyError("The tutor is still answering in this session.")
        try:
            yield
        finally:
            # Also when the request was cancelled.
            with anyio.CancelScope(shield=True):
                try:
                    await lock.release()
                except RedisError:  # the work is done, and the lock expires by itself
                    logger.warning("Could not release the lock %s", name, exc_info=True)
