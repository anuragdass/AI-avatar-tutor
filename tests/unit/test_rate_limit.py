from unittest.mock import patch

import pytest

from app.core import rate_limit
from app.core.errors import RateLimitedError
from app.core.rate_limit import RateLimiter


def test_the_window_slides() -> None:
    limiter = RateLimiter(2, 60)
    with patch("time.monotonic") as now:
        for second in (0, 30):
            now.return_value = second
            limiter.hit("ada")
        now.return_value = 59
        with pytest.raises(RateLimitedError) as error:
            limiter.hit("ada")
        assert error.value.headers == {"Retry-After": "2"}
        limiter.hit("eve")  # has a limit of their own
        now.return_value = 60
        limiter.hit("ada")


def test_old_keys_are_forgotten(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(rate_limit, "_MAX_KEYS", 2)
    limiter = RateLimiter(5, 60)
    with patch("time.monotonic") as now:
        now.return_value = 0
        for key in ("a", "b"):
            limiter.hit(key)
        now.return_value = 61
        limiter.hit("c")
    assert set(limiter._attempts) == {"c"}
