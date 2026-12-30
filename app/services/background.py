import asyncio
from collections.abc import AsyncGenerator


class Background[T]:
    """Runs a generator ahead of time and keeps its items until they are wanted."""

    def __init__(self, source: AsyncGenerator[T]) -> None:
        self._items: asyncio.Queue[T | None] = asyncio.Queue()
        self._task = asyncio.create_task(self._run(source))

    async def _run(self, source: AsyncGenerator[T]) -> None:
        try:
            async for item in source:
                self._items.put_nowait(item)
        finally:
            self._items.put_nowait(None)
            await source.aclose()

    async def items(self) -> AsyncGenerator[T]:
        while (item := await self._items.get()) is not None:
            yield item
        await self._task  # raises if the source failed

    async def cancel(self) -> None:
        self._task.cancel()
        await asyncio.gather(self._task, return_exceptions=True)
