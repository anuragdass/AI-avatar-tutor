"""Video: Anam hears the user and speaks through a photorealistic avatar."""

from datetime import UTC, datetime, timedelta

import httpx
from pydantic import SecretStr

from app.core.config import Settings
from app.core.errors import ProviderError
from app.providers.base import SessionToken, post_json

# Turns off Anam's own model, so it only says what we send it.
_CLIENT_SIDE_LLM = "CUSTOMER_CLIENT_V1"
_TOKEN_LIFETIME = timedelta(minutes=5)
_MAX_SESSIONS = 3  # the Anam SDK tries a failed start up to three times


class AnamProvider:
    name = "anam"

    def __init__(self, settings: Settings, http: httpx.AsyncClient) -> None:
        self._settings = settings
        self._http = http
        self._key = settings.anam_api_key or SecretStr("")

    @property
    def is_configured(self) -> bool:
        return bool(self._key.get_secret_value())

    async def create_token(self) -> SessionToken:
        settings = self._settings
        expires_at = datetime.now(UTC) + _TOKEN_LIFETIME
        result = await post_json(
            self._http,
            self.name,
            f"{settings.anam_base_url}/v1/auth/session-token",
            self._key,
            {
                "maxSessions": _MAX_SESSIONS,
                "expiresInSeconds": int(_TOKEN_LIFETIME.total_seconds()),
                "personaConfig": {
                    "name": settings.anam_persona_name,
                    "avatarId": settings.anam_avatar_id,
                    "avatarModel": settings.anam_avatar_model,
                    "voiceId": settings.anam_voice_id,
                    "llmId": _CLIENT_SIDE_LLM,
                },
            },
        )
        try:
            return SessionToken(str(result["sessionToken"]), expires_at)
        except KeyError as exc:
            raise ProviderError("The tutor's voice service sent an unexpected reply.") from exc
