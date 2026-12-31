"""Audio only: ElevenLabs transcribes the user and reads the tutor's text aloud.

These are two separate WebSockets, so the browser needs a token for each.
"""

import asyncio
from datetime import UTC, datetime, timedelta

from pydantic import SecretStr

from app.providers.base import SessionProvider, unexpected_reply
from app.schemas.connections import ElevenLabsConnection

_TOKEN_LIFETIME = timedelta(minutes=15)  # fixed by ElevenLabs


class ElevenLabsProvider(SessionProvider):
    name = "elevenlabs"
    label = "ElevenLabs"

    @property
    def _key(self) -> SecretStr | None:
        return self._settings.elevenlabs_api_key

    async def connect(self, user_tag: str) -> ElevenLabsConnection:
        settings = self._settings
        expires_at = datetime.now(UTC) + _TOKEN_LIFETIME
        speech, transcription = await asyncio.gather(
            self._create_token("tts_websocket"),
            self._create_token(
                "realtime_scribe",
                {"max_session_duration_seconds": settings.elevenlabs_max_session_seconds},
            ),
        )
        return ElevenLabsConnection(
            speech_token=speech,
            speech_model=settings.elevenlabs_speech_model,
            voice_id=settings.elevenlabs_voice_id,
            transcription_token=transcription,
            transcription_model=settings.elevenlabs_transcription_model,
            expires_at=expires_at,
        )

    async def _create_token(self, kind: str, params: dict[str, int] | None = None) -> str:
        result = await self._post(
            f"{self._settings.elevenlabs_base_url}/v1/single-use-token/{kind}",
            headers={"xi-api-key": self._secret()},
            params=params,
        )
        token = result.get("token")
        if not isinstance(token, str):
            raise unexpected_reply()
        return token
