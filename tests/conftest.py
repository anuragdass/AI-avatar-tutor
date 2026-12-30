import json
from collections.abc import AsyncIterator, Awaitable, Callable
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi import FastAPI
from sqlalchemy import create_engine

from app.core.config import Settings
from app.db.models import Base
from app.main import create_app
from tests.fakes import FakeAI

ProviderHandler = Callable[[httpx.Request], httpx.Response]
Upload = Callable[..., Awaitable[dict[str, Any]]]


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings.model_validate(
        {"openai_api_key": "test", "anam_api_key": "anam-test", "data_dir": tmp_path}
    )


@pytest.fixture
def ai() -> FakeAI:
    return FakeAI()


@pytest.fixture
def provider_handler() -> ProviderHandler:
    return lambda _: httpx.Response(200, json={})


@pytest.fixture
def database(settings: Settings) -> None:
    engine = create_engine(f"sqlite:///{settings.database_path}")
    Base.metadata.create_all(engine)
    engine.dispose()


@pytest.fixture
def app(
    settings: Settings, ai: FakeAI, provider_handler: ProviderHandler, database: None
) -> FastAPI:
    http = httpx.AsyncClient(transport=httpx.MockTransport(lambda r: provider_handler(r)))
    return create_app(settings, ai.clients(), http)


@pytest.fixture
async def client(app: FastAPI) -> AsyncIterator[httpx.AsyncClient]:
    transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=transport, base_url="http://localhost") as client,
    ):
        yield client


@pytest.fixture
def upload(app: FastAPI, client: httpx.AsyncClient) -> Upload:
    async def _upload(filename: str, content: bytes) -> dict[str, Any]:
        """Upload a file, wait for processing, and return the document."""
        response = await client.post("/api/v1/documents", files={"file": (filename, content)})
        assert response.status_code == 202, response.text
        await app.state.services.ingestion.wait_until_idle()
        document = await client.get(f"/api/v1/documents/{response.json()['id']}")
        result: dict[str, Any] = document.json()
        return result

    return _upload


def parse_events(body: str) -> list[dict[str, Any]]:
    return [
        json.loads(line.removeprefix("data: "))
        for line in body.splitlines()
        if line.startswith("data: ")
    ]


def spoken_text(events: list[dict[str, Any]]) -> str:
    return "".join(event["text"] for event in events if event["type"] == "token")
