from typing import Any

import httpx
import pytest

from tests.conftest import Upload, ask
from tests.fakes import FakeAI


async def test_lists_models_by_provider(client: httpx.AsyncClient) -> None:
    body = (await client.get("/api/v1/models")).json()
    assert body["default"] == "openai:gpt-6.1-terra"
    openai, anthropic, google = body["providers"]
    assert openai["models"][0] == {"id": "openai:new", "label": "New"}  # newest first
    assert [model["id"] for model in anthropic["models"]] == ["anthropic:new", "anthropic:old"]
    assert google == {"id": "google", "label": "Google", "available": False, "models": []}


@pytest.mark.parametrize("model", ["openai:old", "anthropic:new", None])
async def test_uses_the_chosen_model(
    client: httpx.AsyncClient, session: str, upload: Upload, ai: FakeAI, model: str | None
) -> None:
    await upload("rocks.txt", b"Volcanoes erupt")
    await ask(client, session, "Hi", model=model)
    assert ai.model.requested_models[-1] == (model or "openai:gpt-6.1-terra")


@pytest.mark.parametrize("model", ["new", "openai:nope", "google:new", "nobody:new", ":"])
async def test_refuses_models_that_are_not_offered(
    client: httpx.AsyncClient, session: str, model: str
) -> None:
    response = await client.post(
        f"/api/v1/sessions/{session}/messages", json={"content": "Hi", "model": model}
    )
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "unknown_model"


class TestWhenOneProviderIsDown:
    @pytest.fixture
    def ai(self, ai: FakeAI) -> FakeAI:
        ai.llms[0].list_error = RuntimeError("secret detail")
        return ai

    async def test_the_rest_still_work(self, client: httpx.AsyncClient, session: str) -> None:
        body: dict[str, Any] = (await client.get("/api/v1/models")).json()
        openai, anthropic, _ = body["providers"]
        assert openai["models"] == []
        assert len(anthropic["models"]) == 2
        # The default needs no list.
        assert (await ask(client, session, "Hi"))[-1]["type"] == "done"
