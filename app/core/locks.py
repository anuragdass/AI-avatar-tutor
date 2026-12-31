"""Makes sure only one request at a time works on something."""

from collections.abc import AsyncGenerator
from contextlib import AbstractAsyncContextManager, asynccontextmanager, suppress
from typing import Protocol

import anyio
from redis.asyncio import Redis
from redis.exceptions import LockError

from app.core.errors import SessionBusyError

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
        if not await lock.acquire():
            raise SessionBusyError("The tutor is still answering in this session.")
        try:
            yield
        finally:
            # Also when the request was cancelled. An expired lock is no longer ours to release.
            with anyio.CancelScope(shield=True), suppress(LockError):
                await lock.release()
