"""The tutor's voice in a voice session."""

import io
import wave
from dataclasses import replace

import httpx
import pytest

from app.core.config import Settings
from app.core.errors import NoVoiceError
from app.dependencies import External
from app.rag.kokoro import VOICES, KokoroVoice
from app.services.speech import choose_language
from tests.fakes import FakeAI

URL = "/api/v1/tutor/speech"


async def test_reads_a_sentence(client: httpx.AsyncClient, ai: FakeAI) -> None:
    response = await client.post(URL, json={"text": " Lava garam hai. ", "language": "Hindi"})
    assert response.status_code == 200, response.text
    assert response.headers["content-type"] == "audio/wav"
    assert response.headers["cache-control"] == "no-store"
    assert response.content == b"RIFF"
    assert ai.spoken == [("hi", "Lava garam hai.")]


@pytest.mark.parametrize("text", ["", "  ", "a" * 1001])
async def test_bad_texts(client: httpx.AsyncClient, ai: FakeAI, text: str) -> None:
    assert (await client.post(URL, json={"text": text})).status_code == 422
    assert ai.spoken == []


async def test_a_language_without_a_voice(client: httpx.AsyncClient, ai: FakeAI) -> None:
    response = await client.post(URL, json={"text": "Lava ist heiß.", "language": "German"})
    assert response.status_code == 422
    error = response.json()["error"]
    assert error["code"] == "no_voice"
    assert "German" in error["message"]
    assert ai.spoken == []


async def test_needs_a_user(anonymous: httpx.AsyncClient) -> None:
    assert (await anonymous.post(URL, json={"text": "Hi"})).status_code == 401


@pytest.mark.parametrize(
    ("text", "language", "code"),
    [
        ("Hello", None, "en"),
        ("Hello", " ", "en"),
        ("Hola", "Spanish", "es"),
        ("Olá", "Portuguese (Brazil)", "pt"),
        ("यह गरम है", None, "hi"),
        ("यह गरम है", "English", "hi"),  # the model did not keep to the plan
        ("The word लावा means lava", "English", "en"),
        ("β is 3", "English", "en"),
        ("42", None, "en"),
    ],
)
def test_choosing_the_language(text: str, language: str | None, code: str) -> None:
    assert choose_language(text, language) == code


@pytest.mark.parametrize(
    ("text", "language"), [("हे गरम आहे", "Marathi"), ("これは熱い", "English"), ("گرم", None)]
)
def test_languages_it_would_read_wrong(text: str, language: str | None) -> None:
    with pytest.raises(NoVoiceError, match="read the answer"):
        choose_language(text, language)


async def test_limit(client: httpx.AsyncClient, settings: Settings) -> None:
    for _ in range(settings.spoken_sentences_per_hour):
        last = await client.post(URL, json={"text": "Hi"})
    assert last.status_code == 200
    assert (await client.post(URL, json={"text": "Hi"})).status_code == 429


@pytest.fixture
def settings(settings: Settings) -> Settings:
    return settings.model_copy(update={"spoken_sentences_per_hour": 3})


class TestFailure:
    @pytest.fixture
    def external(self, external: External) -> External:
        async def fail(text: str, language: str) -> bytes:
            raise RuntimeError("secret detail")

        return replace(external, ai=replace(external.ai, speak=fail))

    async def test_is_explained(self, client: httpx.AsyncClient) -> None:
        response = await client.post(URL, json={"text": "Hi"})
        assert response.status_code == 502
        assert "secret" not in response.text


@pytest.mark.parametrize("language", VOICES)
async def test_the_real_voice(language: str) -> None:
    voice = KokoroVoice(Settings.model_fields["kokoro_dir"].default)
    text = "लावा गरम है।" if language == "hi" else "Lava 1200."
    with wave.open(io.BytesIO(await voice(text, language))) as recording:
        assert 0.3 < recording.getnframes() / recording.getframerate() < 6
