"""A natural voice on this computer with Kokoro: no key, no cost, and no text sent out.

https://github.com/thewh1teagle/kokoro-onnx runs the Kokoro-82M model. The Dockerfile adds it.
"""

import asyncio
import io
import os
import wave
from functools import cached_property
from pathlib import Path
from threading import Lock
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from kokoro_onnx import Kokoro

# For each language code: what Kokoro calls the language, and the best voice for it.
VOICES = {
    "en": ("en-us", "af_heart"),
    "es": ("es", "ef_dora"),
    "fr": ("fr-fr", "ff_siwis"),
    "hi": ("hi", "hf_alpha"),
    "it": ("it", "if_sara"),
    "pt": ("pt-br", "pf_dora"),
}
_MAX_THREADS = 6
_AT_ONCE = 2


class KokoroVoice:
    """Loads its model on first use, so only the API needs the memory."""

    def __init__(self, folder: Path) -> None:
        self._folder = folder
        self._loading = Lock()
        self._slots = asyncio.Semaphore(_AT_ONCE)

    async def __call__(self, text: str, language: str) -> bytes:
        async with self._slots:
            return await asyncio.to_thread(self._speak, text, language)

    def _speak(self, text: str, language: str) -> bytes:
        with self._loading:
            engine = self._engine
        code, voice = VOICES[language]
        samples, rate = engine.create(text, voice=voice, lang=code)
        recording = io.BytesIO()
        with wave.open(recording, "wb") as file:
            file.setnchannels(1)
            file.setsampwidth(2)
            file.setframerate(rate)
            file.writeframes((samples.clip(-1, 1) * 32767).astype("<i2").tobytes())
        return recording.getvalue()

    @cached_property
    def _engine(self) -> "Kokoro":
        # Imported here, because the workers never speak.
        import onnxruntime
        from kokoro_onnx import Kokoro

        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = min(_MAX_THREADS, os.cpu_count() or 1)
        # Otherwise idle threads keep a processor busy between two sentences.
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        session = onnxruntime.InferenceSession(
            str(self._folder / "kokoro.onnx"), options, providers=["CPUExecutionProvider"]
        )
        engine: Kokoro = Kokoro.from_session(session, str(self._folder / "voices.bin"))
        return engine
