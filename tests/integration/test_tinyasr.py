"""The real speech recognition, which needs no network.

speech.mp3 is from President Kennedy's inaugural address, which is in the public domain.
"""

import asyncio
from pathlib import Path
from unittest.mock import patch

import pytest

from app.core.config import Settings
from app.core.errors import ContentExtractionError
from app.rag import ffmpeg
from app.rag.media_loader import MediaLoader
from app.rag.tinyasr import TinyASR
from tests.fakes import FakeChatModel
from tests.files import make_media

SPEECH = Path(__file__).parent.parent / "speech.mp3"


@pytest.fixture(scope="module")
def tinyasr() -> TinyASR:
    return TinyASR(Settings.model_fields["tinyasr_dir"].default)


async def test_an_upload_becomes_text(tinyasr: TinyASR) -> None:
    [document] = await MediaLoader(tinyasr, FakeChatModel()).load(SPEECH)
    assert "ask not what your country can do for you" in document.page_content.lower()
    assert document.metadata == {"location": "0:00"}


async def test_many_at_once(tinyasr: TinyASR) -> None:
    speech = SPEECH.read_bytes()
    texts = await asyncio.gather(*(tinyasr(speech) for _ in range(4)))
    assert len(set(texts)) == 1
    assert texts[0]


async def test_without_speech_there_is_no_text(tinyasr: TinyASR, tmp_path: Path) -> None:
    assert await tinyasr(await make_media(tmp_path / "a.mp3", "sine=duration=3")) == ""


async def test_other_languages_are_refused_instead_of_guessed(tinyasr: TinyASR) -> None:
    samples = await ffmpeg.decode_samples(SPEECH.read_bytes())
    with (
        patch.object(tinyasr._engine, "_detect", return_value=("ja", 0.99)),
        pytest.raises(ContentExtractionError, match="not supported"),
    ):
        tinyasr._engine.transcribe(samples)


@pytest.mark.parametrize("seconds", [0, 0.01, 0.3])
async def test_very_short_recordings(tinyasr: TinyASR, seconds: float) -> None:
    samples = await ffmpeg.decode_samples(SPEECH.read_bytes())
    assert isinstance(tinyasr._engine.transcribe(samples[: int(seconds * 16_000) * 4]), str)


async def test_missing_models_are_named(tmp_path: Path) -> None:
    with pytest.raises(OSError, match="libtinyasr"):
        await TinyASR(tmp_path)(SPEECH.read_bytes())
