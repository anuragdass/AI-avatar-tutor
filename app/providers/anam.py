"""Video: Anam hears the user and speaks through a photorealistic avatar."""

from datetime import UTC, datetime, timedelta

from pydantic import SecretStr

from app.providers.base import SessionProvider, unexpected_reply
from app.schemas.connections import AnamConnection

# Turns off Anam's own model, so it only says what we send it.
_CLIENT_SIDE_LLM = "CUSTOMER_CLIENT_V1"
_TOKEN_LIFETIME = timedelta(minutes=5)
_MAX_SESSIONS = 3  # the Anam SDK tries a failed start up to three times


class AnamProvider(SessionProvider):
    name = "anam"
    label = "Anam"

    @property
    def _key(self) -> SecretStr | None:
        return self._settings.anam_api_key

    async def connect(self, user_tag: str) -> AnamConnection:
        settings = self._settings
        expires_at = datetime.now(UTC) + _TOKEN_LIFETIME
        result = await self._post(
            f"{settings.anam_base_url}/v1/auth/session-token",
            headers={"Authorization": f"Bearer {self._secret()}"},
            json={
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
            return AnamConnection(token=result["sessionToken"], expires_at=expires_at)
        except (KeyError, ValueError) as exc:
            raise unexpected_reply() from exc
