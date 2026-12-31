"""The locks with a real Redis, because the other tests use a stand-in."""

import asyncio
import os
from collections.abc import AsyncIterator
from uuid import uuid4

import pytest
from redis.asyncio import Redis

from app.core import locks
from app.core.errors import SessionBusyError
from app.core.locks import RedisLocks


@pytest.fixture
async def redis() -> AsyncIterator[Redis]:
    async with Redis.from_url(os.environ["TEST_REDIS_URL"], decode_responses=True) as client:
        yield client


async def test_one_at_a_time(redis: Redis, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(locks, "_WAIT_SECONDS", 0.1)
    name = str(uuid4())
    async with RedisLocks(redis).hold(name):
        with pytest.raises(SessionBusyError):
            async with RedisLocks(redis).hold(name):
                pass
    async with RedisLocks(redis).hold(name):
        pass


async def test_a_cancelled_request_lets_go(redis: Redis) -> None:
    name, has_lock = str(uuid4()), asyncio.Event()

    async def work() -> None:
        async with RedisLocks(redis).hold(name):
            has_lock.set()
            await asyncio.sleep(60)

    task = asyncio.create_task(work())
    await has_lock.wait()
    task.cancel()
    await asyncio.gather(task, return_exceptions=True)
    assert await redis.exists(f"lock:{name}") == 0


async def test_an_expired_lock_is_not_an_error(redis: Redis) -> None:
    name = str(uuid4())
    async with RedisLocks(redis).hold(name):
        await redis.delete(f"lock:{name}")


async def test_losing_redis_while_working_does_not_undo_the_work(redis: Redis) -> None:
    async with RedisLocks(redis).hold(str(uuid4())):
        redis.connection_pool.connection_kwargs["port"] = 1
        await redis.connection_pool.disconnect()
