import logging

import httpx

from app.core.config import Settings
from app.core.errors import AvatarNotConfiguredError, AvatarProviderError

logger = logging.getLogger(__name__)

# Tells Anam to leave the thinking to us: it only listens and speaks.
_CLIENT_SIDE_LLM = "CUSTOMER_CLIENT_V1"
_TOKEN_LIFETIME_SECONDS = 300
_MAX_SESSIONS = 3  # the Anam SDK tries a failed start up to three times


class AvatarService:
    def __init__(self, settings: Settings, http: httpx.AsyncClient) -> None:
        self._settings = settings
        self._http = http

    async def create_session_token(self) -> str:
        settings = self._settings
        if settings.anam_api_key is None or not settings.anam_api_key.get_secret_value():
            raise AvatarNotConfiguredError("Set ANAM_API_KEY to use the avatar.")
        try:
            response = await self._http.post(
                f"{settings.anam_base_url}/v1/auth/session-token",
                headers={"Authorization": f"Bearer {settings.anam_api_key.get_secret_value()}"},
                json={
                    "maxSessions": _MAX_SESSIONS,
                    "expiresInSeconds": _TOKEN_LIFETIME_SECONDS,
                    "personaConfig": {
                        "name": settings.anam_persona_name,
                        "avatarId": settings.anam_avatar_id,
                        "avatarModel": settings.anam_avatar_model,
                        "voiceId": settings.anam_voice_id,
                        "llmId": _CLIENT_SIDE_LLM,
                    },
                },
            )
            response.raise_for_status()
            return str(response.json()["sessionToken"])
        except httpx.HTTPStatusError as exc:
            logger.error("Anam returned %s: %s", exc.response.status_code, exc.response.text[:500])
            raise AvatarProviderError("The avatar service refused the request.") from exc
        except (httpx.HTTPError, KeyError, ValueError) as exc:
            raise AvatarProviderError("The avatar service is not available.") from exc
