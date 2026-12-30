import time
from collections import deque

from app.core.errors import RateLimitedError

_MAX_KEYS = 10_000


class RateLimiter:
    """Allows `limit` attempts per key in a sliding window.

    Kept in memory, which is enough because the app runs as one process.
    """

    def __init__(self, limit: int, window_seconds: int) -> None:
        self._limit = limit
        self._window = window_seconds
        self._attempts: dict[str, deque[float]] = {}

    def hit(self, key: str) -> None:
        now = time.monotonic()
        attempts = self._attempts.setdefault(key, deque())
        while attempts and attempts[0] <= now - self._window:
            attempts.popleft()
        if len(attempts) >= self._limit:
            raise RateLimitedError(retry_after=int(attempts[0] + self._window - now) + 1)
        attempts.append(now)
        if len(self._attempts) > _MAX_KEYS:
            self._drop_stale(now)

    def _drop_stale(self, now: float) -> None:
        self._attempts = {
            key: attempts
            for key, attempts in self._attempts.items()
            if attempts and attempts[-1] > now - self._window
        }
