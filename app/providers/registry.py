"""Provider names used in settings. To add a provider, write its class and list it here."""

import httpx

from app.core.config import Settings, TutorMode
from app.providers.anam import AnamProvider
from app.providers.base import SessionProvider
from app.providers.openai_realtime import OpenAIRealtimeProvider


def create_providers(
    settings: Settings, http: httpx.AsyncClient
) -> dict[TutorMode, SessionProvider]:
    audio = {"openai": OpenAIRealtimeProvider}
    video = {"anam": AnamProvider}
    return {
        TutorMode.AUDIO: audio[settings.audio_provider](settings, http),
        TutorMode.VIDEO: video[settings.video_provider](settings, http),
    }
