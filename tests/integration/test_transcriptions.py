"""Turning what the user says in a voice session into text."""

from dataclasses import replace
from pathlib import Path

import httpx
import pytest

from app.core.config import Settings
from app.core.errors import ContentExtractionError
from app.dependencies import External
from app.rag.tinyasr import TinyASR
from tests.fakes import FakeAI
from tests.files import make_media

URL = "/api/v1/tutor/transcriptions"
SPEECH = Path(__file__).parent.parent / "speech.mp3"


@pytest.fixture
async def recording(tmp_path: Path) -> bytes:
    return await make_media(tmp_path / "a.wav", "sine=duration=1")


async def send(client: httpx.AsyncClient, audio: bytes) -> httpx.Response:
    return await client.post(URL, files={"file": ("speech.wav", audio, "audio/wav")})


async def test_speech_becomes_text(client: httpx.AsyncClient, ai: FakeAI, recording: bytes) -> None:
    ai.transcript = "  How hot is lava? \n"
    response = await send(client, recording)
    assert response.status_code == 200, response.text
    assert response.json() == {"text": "How hot is lava?"}
    assert response.headers["cache-control"] == "no-store"
    assert len(ai.transcribed) == 1


async def test_silence_is_not_an_error(
    client: httpx.AsyncClient, ai: FakeAI, recording: bytes
) -> None:
    ai.transcript = ""
    assert (await send(client, recording)).json() == {"text": ""}


@pytest.mark.parametrize("audio", [b"", b"not audio", b"RIFF\x00\x00\x00\x00WAVE"])
async def test_damaged_audio(client: httpx.AsyncClient, ai: FakeAI, audio: bytes) -> None:
    response = await send(client, audio)
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "content_extraction_failed"
    assert ai.transcribed == []


async def test_only_wav_is_read(client: httpx.AsyncClient, ai: FakeAI) -> None:
    """Other formats can point ffmpeg at other files."""
    playlist = b"#EXTM3U\n#EXTINF:1,\nfile:///etc/passwd\n"
    assert (await send(client, playlist)).status_code == 422
    assert ai.transcribed == []


async def test_needs_a_user(anonymous: httpx.AsyncClient, recording: bytes) -> None:
    assert (await send(anonymous, recording)).status_code == 401


class TestFailures:
    error: Exception

    @pytest.fixture
    def external(self, external: External) -> External:
        async def fail(audio_mp3: bytes) -> str:
            raise self.error

        return replace(external, ai=replace(external.ai, transcribe=fail))

    async def test_a_language_without_a_model(
        self, client: httpx.AsyncClient, recording: bytes
    ) -> None:
        self.error = ContentExtractionError("Recordings in this language are not supported: ja")
        response = await send(client, recording)
        assert response.status_code == 422
        assert "not supported" in response.json()["error"]["message"]

    async def test_a_broken_service(self, client: httpx.AsyncClient, recording: bytes) -> None:
        self.error = RuntimeError("secret detail")
        response = await send(client, recording)
        assert response.status_code == 502
        assert response.json()["error"]["code"] == "provider_error"
        assert "secret" not in response.text


class TestLimit:
    @pytest.fixture
    def settings(self, settings: Settings) -> Settings:
        return settings.model_copy(update={"transcriptions_per_hour": 1})

    async def test_is_per_user(self, client: httpx.AsyncClient, recording: bytes) -> None:
        assert (await send(client, recording)).status_code == 200
        assert (await send(client, recording)).status_code == 429


class TestWithTinyASR:
    @pytest.fixture
    def external(self, external: External) -> External:
        tinyasr = TinyASR(Settings.model_fields["tinyasr_dir"].default)
        return replace(external, ai=replace(external.ai, transcribe=tinyasr))

    async def test_real_speech(self, client: httpx.AsyncClient, tmp_path: Path) -> None:
        # What the browser sends: 16 kHz, mono.
        source = f"amovie={SPEECH},aresample=16000,aformat=channel_layouts=mono"
        speech = await make_media(tmp_path / "speech.wav", source)
        text = (await send(client, speech)).json()["text"]
        assert "ask not what your country can do for you" in text.lower()
