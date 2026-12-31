from pathlib import Path

import pytest

from app.core.errors import ContentExtractionError
from app.rag import ffmpeg
from tests.files import make_media


async def test_pauses_are_found(tmp_path: Path) -> None:
    path = tmp_path / "a.wav"
    await make_media(path, "aevalsrc='if(between(t,2,3),0,sin(2000*t))':d=5")
    [pause] = await ffmpeg.find_silences(path)
    assert pause == pytest.approx(2.5, abs=0.1)


async def test_silence_until_the_end_is_not_a_pause(tmp_path: Path) -> None:
    path = tmp_path / "a.wav"
    await make_media(path, "sine=duration=1")
    assert await ffmpeg.find_silences(path) == []


async def test_a_stuck_file_is_given_up(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "a.wav"
    await make_media(path, "sine=duration=1")
    monkeypatch.setattr(ffmpeg, "_TIMEOUT_SECONDS", 0)
    with pytest.raises(ContentExtractionError, match="too long"):
        await ffmpeg.probe(path)


async def test_samples_keep_their_length(tmp_path: Path) -> None:
    path = tmp_path / "a.wav"
    await make_media(path, "sine=duration=2")
    mp3 = await ffmpeg.extract_audio(path, ffmpeg.Segment(0, 2))
    assert len(await ffmpeg.decode_samples(mp3)) == pytest.approx(2 * 16_000 * 4, rel=0.05)


async def test_damaged_audio() -> None:
    with pytest.raises(ContentExtractionError):
        await ffmpeg.decode_samples(b"not audio")
