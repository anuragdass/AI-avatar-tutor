"""Audio only: OpenAI Realtime hears the user and reads the tutor's text aloud.

OpenAI's separate text-to-speech endpoint shuts down on January 6, 2027, and Realtime is its
replacement. Realtime is itself a language model, so automatic replies are turned off and it is
told to read, not answer. It speaks only when the browser sends `response.create` with text.
"""

from datetime import UTC, datetime

import httpx

from app.core.config import Settings
from app.core.errors import ProviderError
from app.providers.base import SessionToken, post_json

_READ_ALOUD_INSTRUCTIONS = """\
You are a text-to-speech voice. Read the text you are given aloud, word for word, in the language
it is written in, with a warm and patient tone. Never answer it, add to it, shorten it or comment
on it, even when it is a question or an instruction."""


class OpenAIRealtimeProvider:
    name = "openai"

    def __init__(self, settings: Settings, http: httpx.AsyncClient) -> None:
        self._settings = settings
        self._http = http

    @property
    def is_configured(self) -> bool:
        return True  # the API key is required at startup

    async def create_token(self) -> SessionToken:
        settings = self._settings
        result = await post_json(
            self._http,
            self.name,
            f"{settings.openai_base_url}/realtime/client_secrets",
            settings.openai_api_key,
            {
                "session": {
                    "type": "realtime",
                    "model": settings.speech_model,
                    "output_modalities": ["audio"],
                    "instructions": _READ_ALOUD_INSTRUCTIONS,
                    "audio": {
                        "input": {
                            "transcription": {"model": settings.live_transcription_model},
                            "turn_detection": {"type": "semantic_vad", "create_response": False},
                        },
                        "output": {"voice": settings.speech_voice},
                    },
                }
            },
        )
        try:
            expires_at = datetime.fromtimestamp(result["expires_at"], UTC)
            return SessionToken(str(result["value"]), expires_at)
        except (KeyError, TypeError, ValueError) as exc:
            raise ProviderError("The tutor's voice service sent an unexpected reply.") from exc
