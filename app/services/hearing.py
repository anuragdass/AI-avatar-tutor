"""Turns what the user says into text."""

import logging

from app.core.errors import AppError, ProviderError
from app.rag import ffmpeg
from app.rag.clients import Transcriber

logger = logging.getLogger(__name__)

_LONGEST_SECONDS = 5 * 60


class HearingService:
    def __init__(self, transcribe: Transcriber) -> None:
        self._transcribe = transcribe

    async def transcribe(self, recording_wav: bytes) -> str:
        speech = await ffmpeg.encode_speech(recording_wav, longest=_LONGEST_SECONDS)
        try:
            return (await self._transcribe(speech)).strip()
        except AppError:
            raise
        except Exception as exc:
            logger.exception("Speech recognition failed")
            raise ProviderError("The tutor could not hear that. Please say it again.") from exc
