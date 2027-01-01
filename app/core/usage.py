from uuid import UUID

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
        self._connections = RateLimiter(settings.tutor_connections_per_hour, _HOUR)
        self._sentences = RateLimiter(settings.spoken_sentences_per_hour, _HOUR)
        self._transcriptions = RateLimiter(settings.transcriptions_per_hour, _HOUR)

    def count_turn(self, user_id: UUID) -> None:
        for limiter in self._turns:
            limiter.hit(str(user_id))

    def count_upload(self, user_id: UUID) -> None:
        self._uploads.hit(str(user_id))

    def count_connection(self, user_id: UUID) -> None:
        self._connections.hit(str(user_id))

    def count_transcription(self, user_id: UUID) -> None:
        self._transcriptions.hit(str(user_id))

    def count_sentence(self, user_id: UUID) -> None:
        self._sentences.hit(str(user_id))
