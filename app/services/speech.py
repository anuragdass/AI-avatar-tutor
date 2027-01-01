"""Hears the user and speaks for the tutor in a voice session."""

import logging
import re

from app.core.errors import AppError, NoVoiceError, ProviderError
from app.rag import ffmpeg
from app.rag.clients import Transcriber, Voice

logger = logging.getLogger(__name__)

_LONGEST_SECONDS = 5 * 60
_LANGUAGES = {
    "english": "en",
    "spanish": "es",
    "french": "fr",
    "hindi": "hi",
    "italian": "it",
    "portuguese": "pt",
}
_LATIN = re.compile(r"[a-zA-Z\u00c0-\u024f]")
_DEVANAGARI = re.compile(r"[\u0904-\u0939]")
_OTHER_LETTERS = re.compile(r"[^\W\d_]")


class SpeechService:
    def __init__(self, transcribe: Transcriber, speak: Voice) -> None:
        self._transcribe = transcribe
        self._speak = speak

    async def transcribe(self, recording_wav: bytes) -> str:
        speech = await ffmpeg.encode_speech(recording_wav, longest=_LONGEST_SECONDS)
        try:
            return (await self._transcribe(speech)).strip()
        except AppError:
            raise
        except Exception as exc:
            logger.exception("Speech recognition failed")
            raise ProviderError("The tutor could not hear that. Please say it again.") from exc

    async def speak(self, text: str, language: str | None) -> bytes:
        """Read a text aloud. `language` is what the chat said the reply is in."""
        code = choose_language(text, language)
        try:
            return await self._speak(text, code)
        except Exception as exc:
            logger.exception("The voice failed")
            raise ProviderError("The tutor lost its voice. Please read the answer.") from exc


def choose_language(text: str, language: str | None) -> str:
    """The letters decide first, because a model does not always answer in the planned language."""
    name = (language or "English").strip()
    words = name.lower().split()
    code = _LANGUAGES.get(words[0]) if words else "en"
    latin = len(_LATIN.findall(text))
    devanagari = len(_DEVANAGARI.findall(text))
    if devanagari > latin:
        # Marathi and others use the same letters, but a Hindi voice would read them wrong.
        code = "hi" if code else None
    elif not latin and _OTHER_LETTERS.search(text):
        code, name = None, "this language"
    if code is None:
        raise NoVoiceError(f"The tutor has no voice for {name} yet, so please read the answer.")
    return code
