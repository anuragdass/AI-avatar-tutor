from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from typing import Any

from sqlalchemy import event
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from app.core.config import Settings

_LOCK_TIMEOUT_SECONDS = 15


def _configure(connection: Any, _: object) -> None:
    # SQLite ignores foreign keys unless each connection asks for them.
    connection.execute("PRAGMA foreign_keys=ON")
    # Lets the API read while a worker writes.
    connection.execute("PRAGMA journal_mode=WAL")


@asynccontextmanager
async def open_database(settings: Settings) -> AsyncGenerator[async_sessionmaker[AsyncSession]]:
    engine = create_async_engine(
        settings.database_url, connect_args={"timeout": _LOCK_TIMEOUT_SECONDS}
    )
    event.listen(engine.sync_engine, "connect", _configure)
    try:
        yield async_sessionmaker(engine, expire_on_commit=False)
    finally:
        await engine.dispose()
