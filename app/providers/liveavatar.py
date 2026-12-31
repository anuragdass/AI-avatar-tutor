"""Video: LiveAvatar (by HeyGen) hears the user and speaks through an avatar."""

from typing import Any

from pydantic import SecretStr

from app.providers.base import SessionProvider, unexpected_reply
from app.schemas.connections import LiveAvatarConnection


class LiveAvatarProvider(SessionProvider):
    name = "liveavatar"
    label = "LiveAvatar"

    @property
    def _key(self) -> SecretStr | None:
        return self._settings.liveavatar_api_key

    async def connect(self, user_tag: str) -> LiveAvatarConnection:
        settings = self._settings
        # No `context_id`: without one, LiveAvatar transcribes the user but never answers by itself.
        persona: dict[str, Any] = {"language": settings.liveavatar_language}
        if settings.liveavatar_voice_id:
            persona["voice_id"] = settings.liveavatar_voice_id
        result = await self._post(
            f"{settings.liveavatar_base_url}/v1/sessions/token",
            headers={"X-API-KEY": self._secret()},
            json={
                "mode": "FULL",
                "avatar_id": settings.liveavatar_avatar_id,
                "avatar_persona": persona,
                "is_sandbox": settings.liveavatar_sandbox,
            },
        )
        try:
            return LiveAvatarConnection(token=result["data"]["session_token"])
        except (KeyError, TypeError, ValueError) as exc:
            raise unexpected_reply() from exc
