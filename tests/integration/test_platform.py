"""Avatar sessions, model list, health, host checks and migrations."""

import json
from pathlib import Path

import httpx
import pytest
from alembic import command
from alembic.config import Config

from app.core.config import Settings
from tests.conftest import AnamHandler

SESSION_URL = "/api/v1/avatar/session"


async def test_models_match_settings(client: httpx.AsyncClient, settings: Settings) -> None:
    body = (await client.get("/api/v1/models")).json()
    assert body["default"] == settings.default_chat_model
    assert [model["id"] for model in body["models"]] == [m.id for m in settings.chat_models]


async def test_health(client: httpx.AsyncClient) -> None:
    assert (await client.get("/health")).json() == {"status": "ok"}


async def test_other_host_names_are_refused(client: httpx.AsyncClient) -> None:
    response = await client.get("/api/v1/documents", headers={"Host": "evil.example"})
    assert response.status_code == 400


class TestAvatarSession:
    requests: list[httpx.Request]

    @pytest.fixture
    def anam_handler(self) -> AnamHandler:
        self.requests = []

        def handle(request: httpx.Request) -> httpx.Response:
            self.requests.append(request)
            return httpx.Response(200, json={"sessionToken": "token-1"})

        return handle

    async def test_returns_only_the_token(self, client: httpx.AsyncClient) -> None:
        response = await client.post(SESSION_URL)
        assert response.status_code == 201
        assert response.json() == {"session_token": "token-1"}
        request = self.requests[0]
        assert request.headers["Authorization"] == "Bearer anam-test"
        assert json.loads(request.content)["personaConfig"]["llmId"] == "CUSTOMER_CLIENT_V1"


@pytest.mark.parametrize(
    "anam_handler",
    [
        lambda _: httpx.Response(401, json={"error": "secret detail"}),
        lambda _: httpx.Response(200, json={}),
        lambda _: httpx.Response(200, text="not json"),
    ],
)
async def test_avatar_provider_failure(client: httpx.AsyncClient) -> None:
    response = await client.post(SESSION_URL)
    assert response.status_code == 502
    assert "secret" not in response.text


class TestWithoutAnamKey:
    @pytest.fixture
    def settings(self, settings: Settings) -> Settings:
        return settings.model_copy(update={"anam_api_key": None})

    async def test_avatar_is_unavailable(self, client: httpx.AsyncClient) -> None:
        response = await client.post(SESSION_URL)
        assert response.status_code == 503
        assert response.json()["error"]["code"] == "avatar_not_configured"


def test_migrations_match_the_models(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    config = Config("alembic.ini")
    command.upgrade(config, "head")
    command.check(config)
    command.downgrade(config, "base")
