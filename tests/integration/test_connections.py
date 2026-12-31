import json
from datetime import UTC, datetime
from typing import Any

import httpx
import pytest

from app.core.config import Settings
from tests.conftest import ProviderHandler

URL = "/api/v1/tutor/connections"
MODES = "/api/v1/tutor/modes"
PROVIDERS = [
    ("audio", "openai"),
    ("audio", "elevenlabs"),
    ("video", "anam"),
    ("video", "liveavatar"),
]
REPLIES: dict[str, dict[str, Any]] = {
    "/v1/realtime/client_secrets": {"value": "openai-token", "expires_at": 1893456000},
    "/v1/single-use-token/tts_websocket": {"token": "speech-token"},
    "/v1/single-use-token/realtime_scribe": {"token": "transcription-token"},
    "/v1/auth/session-token": {"sessionToken": "anam-token"},
    "/v1/sessions/token": {"data": {"session_id": "1", "session_token": "liveavatar-token"}},
}


class TestCreate:
    requests: list[httpx.Request]

    @pytest.fixture
    def provider_handler(self) -> ProviderHandler:
        self.requests = []

        def handle(request: httpx.Request) -> httpx.Response:
            self.requests.append(request)
            return httpx.Response(200, json=REPLIES[request.url.path])

        return handle

    async def connect(self, client: httpx.AsyncClient, mode: str, provider: str) -> Any:
        response = await client.post(URL, json={"mode": mode, "provider": provider})
        assert response.status_code == 201, response.text
        assert response.headers["cache-control"] == "no-store"
        connection = response.json()["connection"]
        assert connection["provider"] == provider
        assert "secret-key" not in response.text
        return connection

    def sent(self) -> Any:
        return json.loads(self.requests[0].content)

    # No provider may answer by itself: answers come only from the user's files.

    async def test_openai(self, client: httpx.AsyncClient) -> None:
        connection = await self.connect(client, "audio", "openai")
        assert connection["token"] == "openai-token"
        assert connection["expires_at"] == "2030-01-01T00:00:00Z"
        assert self.requests[0].headers["Authorization"] == "Bearer openai-secret-key"
        assert len(self.requests[0].headers["OpenAI-Safety-Identifier"]) == 64  # not who it is
        turn_detection = self.sent()["session"]["audio"]["input"]["turn_detection"]
        assert turn_detection["create_response"] is False

    async def test_elevenlabs(self, client: httpx.AsyncClient) -> None:
        connection = await self.connect(client, "audio", "elevenlabs")
        assert connection["speech_token"] == "speech-token"
        assert connection["transcription_token"] == "transcription-token"
        assert connection["voice_id"]
        assert {r.headers["xi-api-key"] for r in self.requests} == {"elevenlabs-secret-key"}

    async def test_anam(self, client: httpx.AsyncClient) -> None:
        connection = await self.connect(client, "video", "anam")
        assert connection["token"] == "anam-token"
        assert datetime.fromisoformat(connection["expires_at"]) > datetime.now(UTC)
        assert self.requests[0].headers["Authorization"] == "Bearer anam-secret-key"
        assert self.sent()["personaConfig"]["llmId"] == "CUSTOMER_CLIENT_V1"

    async def test_liveavatar(self, client: httpx.AsyncClient) -> None:
        connection = await self.connect(client, "video", "liveavatar")
        assert connection["token"] == "liveavatar-token"
        assert self.requests[0].headers["X-API-KEY"] == "liveavatar-secret-key"
        assert "context_id" not in self.sent()["avatar_persona"]

    @pytest.mark.parametrize(
        "body",
        [
            {"mode": "hologram"},
            {"mode": "audio", "provider": "anam"},  # a video provider
            {"mode": "video", "provider": "nobody"},
        ],
    )
    async def test_bad_choices(self, client: httpx.AsyncClient, body: dict[str, str]) -> None:
        assert (await client.post(URL, json=body)).status_code == 422
        assert self.requests == []


@pytest.mark.parametrize(("mode", "provider"), PROVIDERS)
@pytest.mark.parametrize(
    "provider_handler",
    [
        lambda _: httpx.Response(401, json={"error": "secret detail"}),
        lambda _: httpx.Response(200, json={}),
        lambda _: httpx.Response(200, json=[]),
        lambda _: httpx.Response(200, text="not json"),
    ],
)
async def test_provider_failure(client: httpx.AsyncClient, mode: str, provider: str) -> None:
    response = await client.post(URL, json={"mode": mode, "provider": provider})
    assert response.status_code == 502
    assert response.json()["error"]["code"] == "provider_error"
    assert "secret" not in response.text


async def test_defaults_come_from_settings(client: httpx.AsyncClient) -> None:
    modes = (await client.get(MODES)).json()
    assert {mode["mode"]: mode["default"] for mode in modes} == {"audio": "openai", "video": "anam"}


class TestWithOneVideoKey:
    @pytest.fixture
    def settings(self, settings: Settings) -> Settings:
        return settings.model_copy(update={"anam_api_key": None})

    async def test_falls_back_to_the_other(self, client: httpx.AsyncClient) -> None:
        video = (await client.get(MODES)).json()[1]
        assert video["default"] == "liveavatar"
        assert [p["available"] for p in video["providers"]] == [False, True]
        response = await client.post(URL, json={"mode": "video", "provider": "anam"})
        assert response.status_code == 503


class TestWithoutVideoKeys:
    @pytest.fixture
    def settings(self, settings: Settings) -> Settings:
        return settings.model_copy(update={"anam_api_key": None, "liveavatar_api_key": None})

    async def test_only_audio_is_available(self, client: httpx.AsyncClient) -> None:
        assert (await client.get(MODES)).json()[1]["default"] is None
        response = await client.post(URL, json={"mode": "video"})
        assert response.status_code == 503
        assert response.json()["error"]["code"] == "provider_not_configured"
