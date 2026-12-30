import json
from datetime import UTC, datetime
from typing import Any

import httpx
import pytest

from app.core.config import Settings
from tests.conftest import ProviderHandler

URL = "/api/v1/tutor/sessions"


class TestCreate:
    requests: list[httpx.Request]

    @pytest.fixture
    def provider_handler(self) -> ProviderHandler:
        self.requests = []

        def handle(request: httpx.Request) -> httpx.Response:
            self.requests.append(request)
            if request.url.host == "api.anam.ai":
                return httpx.Response(200, json={"sessionToken": "video-token"})
            return httpx.Response(200, json={"value": "audio-token", "expires_at": 1893456000})

        return handle

    def sent(self) -> Any:
        return json.loads(self.requests[0].content)

    async def test_video(self, client: httpx.AsyncClient) -> None:
        response = await client.post(URL, json={"mode": "video"})
        assert response.status_code == 201
        assert response.headers["cache-control"] == "no-store"
        body = response.json()
        assert datetime.fromisoformat(body.pop("expires_at")) > datetime.now(UTC)
        assert body == {"mode": "video", "provider": "anam", "token": "video-token"}
        assert self.requests[0].headers["Authorization"] == "Bearer anam-test"
        assert self.sent()["personaConfig"]["llmId"] == "CUSTOMER_CLIENT_V1"

    async def test_audio(self, client: httpx.AsyncClient) -> None:
        response = await client.post(URL, json={"mode": "audio"})
        assert response.json() == {
            "mode": "audio",
            "provider": "openai",
            "token": "audio-token",
            "expires_at": "2030-01-01T00:00:00Z",
        }
        assert self.requests[0].headers["Authorization"] == "Bearer test"
        # The voice must never answer by itself: answers come only from the user's files.
        turn_detection = self.sent()["session"]["audio"]["input"]["turn_detection"]
        assert turn_detection["create_response"] is False

    async def test_unknown_mode(self, client: httpx.AsyncClient) -> None:
        assert (await client.post(URL, json={"mode": "hologram"})).status_code == 422
        assert self.requests == []


@pytest.mark.parametrize("mode", ["audio", "video"])
@pytest.mark.parametrize(
    "provider_handler",
    [
        lambda _: httpx.Response(401, json={"error": "secret detail"}),
        lambda _: httpx.Response(200, json={}),
        lambda _: httpx.Response(200, json=[]),
        lambda _: httpx.Response(200, text="not json"),
    ],
)
async def test_provider_failure(client: httpx.AsyncClient, mode: str) -> None:
    response = await client.post(URL, json={"mode": mode})
    assert response.status_code == 502
    assert response.json()["error"]["code"] == "provider_error"
    assert "secret" not in response.text


class TestWithoutVideoKey:
    @pytest.fixture
    def settings(self, settings: Settings) -> Settings:
        return settings.model_copy(update={"anam_api_key": None})

    async def test_only_audio_is_available(self, client: httpx.AsyncClient) -> None:
        modes = (await client.get("/api/v1/tutor/modes")).json()
        assert {m["mode"]: m["available"] for m in modes} == {"audio": True, "video": False}
        response = await client.post(URL, json={"mode": "video"})
        assert response.status_code == 503
        assert response.json()["error"]["code"] == "provider_not_configured"
