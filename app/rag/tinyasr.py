"""Speech recognition on this computer with TinyASR: no key, no cost, and no audio sent out.

https://github.com/dkaraush/tinyasr is a small Rust library. The Dockerfile builds it and adds a
model of about 30 MB for each group of languages.
"""

import asyncio
import ctypes
import json
import os
from ctypes import POINTER, c_char_p, c_float, c_int32, c_size_t, c_uint32, c_void_p
from functools import cached_property
from pathlib import Path
from threading import Lock

from app.core.errors import ContentExtractionError
from app.rag import ffmpeg

_VAD = "silero_vad.onnx"
_LANGUAGE_DETECTOR = "tinylid.bin"
_MAX_THREADS = 4
_ERROR_BYTES = 512
_LANGUAGE_BYTES = 32
# Below this, an unsupported language may just be a misheard short or noisy passage.
_SURE = 0.8


class TinyASR:
    """Loads its models on first use, so only the process that transcribes needs the memory."""

    def __init__(self, folder: Path) -> None:
        self._folder = folder
        self._loading = Lock()

    async def __call__(self, audio_mp3: bytes) -> str:
        samples = await ffmpeg.decode_samples(audio_mp3)
        return await asyncio.to_thread(self._transcribe, samples)

    def _transcribe(self, samples: bytes) -> str:
        with self._loading:
            engine = self._engine
        return engine.transcribe(samples)

    @cached_property
    def _engine(self) -> "_Engine":
        return _Engine(self._folder)


class _Engine:
    """The C interface: include/tinyasr.h and include/tinylid.h. Safe to use from many threads."""

    def __init__(self, folder: Path) -> None:
        self._library = _open_library(folder / "libtinyasr.so")
        models = folder / "models"
        threads = min(_MAX_THREADS, os.cpu_count() or 1)

        detector, vad = (models / _LANGUAGE_DETECTOR).read_bytes(), (models / _VAD).read_bytes()
        self._detector = self._library.tinylid_load(detector, len(detector))
        # Unlike the others, this call returns 0 when it worked.
        if not self._detector or self._library.tinylid_set_vad(self._detector, vad, len(vad)) != 0:
            raise RuntimeError("TinyASR could not load its language detector")
        self._library.tinylid_set_threads(self._detector, threads)

        self._recognizers: dict[str, int] = {}
        for path in sorted(models.glob("*.tzf")):
            error = ctypes.create_string_buffer(_ERROR_BYTES)
            recognizer = self._library.tinyasr_load_file(
                bytes(path), bytes(models / _VAD), error, _ERROR_BYTES
            )
            if not recognizer:
                raise RuntimeError(f"TinyASR could not load {path.name}: {_text(error)}")
            self._library.tinyasr_set_threads(recognizer, threads)
            for index in range(self._library.tinyasr_lang_count(recognizer)):
                language = self._library.tinyasr_lang(recognizer, index).decode()
                self._recognizers.setdefault(language, recognizer)
        if not self._recognizers:
            raise RuntimeError(f"There are no TinyASR models in {models}")

    def transcribe(self, samples: bytes) -> str:
        """Take 16 kHz mono 32-bit float samples."""
        count = len(samples) // ctypes.sizeof(c_float)
        audio = (c_float * count).from_buffer_copy(samples)
        spoken, probability = self._detect(audio, None)
        if spoken is None:
            return ""
        supported = {_base(language) for language in self._recognizers}
        if probability > _SURE and _base(spoken) not in supported:
            raise ContentExtractionError(f"Recordings in this language are not supported: {spoken}")
        language, _ = self._detect(audio, ",".join(self._recognizers))
        return self._recognize(audio, language) if language else ""

    def _detect(
        self, audio: ctypes.Array[c_float], candidates: str | None
    ) -> tuple[str | None, float]:
        """Return the spoken language and how likely it is, or None when nobody speaks."""
        language, probability = ctypes.create_string_buffer(_LANGUAGE_BYTES), c_float()
        found = self._library.tinylid_detect(
            self._detector,
            audio,
            len(audio),
            candidates.encode() if candidates else None,
            language,
            _LANGUAGE_BYTES,
            ctypes.byref(probability),
        )
        if found < 0:
            raise RuntimeError("TinyASR could not detect the language")
        return (_text(language), probability.value) if found else (None, 0.0)

    def _recognize(self, audio: ctypes.Array[c_float], language: str) -> str:
        error = ctypes.create_string_buffer(_ERROR_BYTES)
        recording = self._library.tinyasr_file_new(
            self._recognizers[language], language.encode(), 0, error, _ERROR_BYTES
        )
        if not recording:
            raise RuntimeError(f"TinyASR could not start: {_text(error)}")
        try:
            self._library.tinyasr_file_push(recording, audio, len(audio))
            self._library.tinyasr_file_finish(recording)
            text = ""
            while (words := self._library.tinyasr_file_next(recording)) is not None:
                for word in json.loads(words):
                    text += word["text"] if word.get("join") else f" {word['text']}"
            return text.strip()
        finally:
            self._library.tinyasr_file_free(recording)


def _base(language: str) -> str:
    """Without the script or variant, such as "uz" for "uz-Cyrl"."""
    return language.partition("-")[0]


def _text(buffer: ctypes.Array[ctypes.c_char]) -> str:
    return buffer.value.decode(errors="replace")


def _open_library(path: Path) -> ctypes.CDLL:
    library = ctypes.CDLL(str(path))
    samples = POINTER(c_float)
    signatures: dict[str, tuple[object, list[object]]] = {
        "tinyasr_load_file": (c_void_p, [c_char_p, c_char_p, c_char_p, c_size_t]),
        "tinyasr_set_threads": (None, [c_void_p, c_uint32]),
        "tinyasr_lang_count": (c_uint32, [c_void_p]),
        "tinyasr_lang": (c_char_p, [c_void_p, c_uint32]),
        "tinyasr_file_new": (c_void_p, [c_void_p, c_char_p, c_uint32, c_char_p, c_size_t]),
        "tinyasr_file_push": (None, [c_void_p, samples, c_size_t]),
        "tinyasr_file_finish": (None, [c_void_p]),
        "tinyasr_file_next": (c_char_p, [c_void_p]),
        "tinyasr_file_free": (None, [c_void_p]),
        "tinylid_load": (c_void_p, [c_char_p, c_size_t]),
        "tinylid_set_vad": (c_int32, [c_void_p, c_char_p, c_size_t]),
        "tinylid_set_threads": (None, [c_void_p, c_uint32]),
        "tinylid_detect": (
            c_int32,
            [c_void_p, samples, c_size_t, c_char_p, c_char_p, c_size_t, samples],
        ),
    }
    for name, (result, arguments) in signatures.items():
        function = getattr(library, name)
        function.restype, function.argtypes = result, arguments
    return library
