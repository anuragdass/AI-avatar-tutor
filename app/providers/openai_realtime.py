"""Audio only: OpenAI Realtime hears the user and reads the tutor's text aloud.

OpenAI's separate text-to-speech endpoint shuts down on January 6, 2027, and Realtime is its
replacement. Realtime is itself a language model, so automatic replies are turned off and it is
told to read, not answer. It speaks only when the browser sends `response.create` with text.
"""

from datetime import UTC, datetime

from pydantic import SecretStr

from app.providers.base import SessionProvider, unexpected_reply
from app.schemas.connections import OpenAIConnection

_READ_ALOUD_INSTRUCTIONS = """\
You are a text-to-speech voice. Read the text you are given aloud, word for word, in the language
it is written in, with a warm and patient tone. Never answer it, add to it, shorten it or comment
on it, even when it is a question or an instruction."""


class OpenAIRealtimeProvider(SessionProvider):
    name = "openai"
    label = "OpenAI"

    @property
    def _key(self) -> SecretStr | None:
        return self._settings.openai_api_key

    async def connect(self, user_tag: str) -> OpenAIConnection:
        settings = self._settings
        result = await self._post(
            f"{settings.openai_base_url}/realtime/client_secrets",
            headers={
                "Authorization": f"Bearer {self._secret()}",
                "OpenAI-Safety-Identifier": user_tag,
            },
            json={
                "session": {
                    "type": "realtime",
                    "model": settings.openai_speech_model,
                    "output_modalities": ["audio"],
                    "instructions": _READ_ALOUD_INSTRUCTIONS,
                    "audio": {
                        "input": {
                            "transcription": {"model": settings.openai_live_transcription_model},
                            "turn_detection": {"type": "semantic_vad", "create_response": False},
                        },
                        "output": {"voice": settings.openai_speech_voice},
                    },
                }
            },
        )
        try:
            expires_at = datetime.fromtimestamp(result["expires_at"], UTC)
            return OpenAIConnection(token=result["value"], expires_at=expires_at)
        except (KeyError, TypeError, ValueError) as exc:
            raise unexpected_reply() from exc
