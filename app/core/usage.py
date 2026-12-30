from app.core.config import Settings
from app.core.rate_limit import RateLimiter

_MINUTE, _HOUR, _DAY = 60, 60 * 60, 24 * 60 * 60


class UsageLimits:
    """Caps what one user can spend on the paid services."""

    def __init__(self, settings: Settings) -> None:
        self._turns = (
            RateLimiter(settings.chat_turns_per_minute, _MINUTE),
            RateLimiter(settings.chat_turns_per_day, _DAY),
        )
        self._uploads = RateLimiter(settings.uploads_per_hour, _HOUR)
        self._sessions = RateLimiter(settings.tutor_sessions_per_hour, _HOUR)

    def count_turn(self, user_id: str) -> None:
        for limiter in self._turns:
            limiter.hit(user_id)

    def count_upload(self, user_id: str) -> None:
        self._uploads.hit(user_id)

    def count_session(self, user_id: str) -> None:
        self._sessions.hit(user_id)
