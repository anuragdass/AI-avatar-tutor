"""Who can hear and speak in each mode. To add a provider, write its class and list it here."""

import httpx

from app.core.config import Settings, TutorMode
from app.providers.anam import AnamProvider
from app.providers.base import SessionProvider
from app.providers.elevenlabs import ElevenLabsProvider
from app.providers.liveavatar import LiveAvatarProvider
from app.providers.openai_realtime import OpenAIRealtimeProvider


def create_session_providers(
    settings: Settings, http: httpx.AsyncClient
) -> dict[TutorMode, list[SessionProvider]]:
    return {
        TutorMode.AUDIO: [
            OpenAIRealtimeProvider(settings, http),
            ElevenLabsProvider(settings, http),
        ],
        TutorMode.VIDEO: [AnamProvider(settings, http), LiveAvatarProvider(settings, http)],
    }
