import json
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import suppress
from pathlib import Path
from typing import Any

import chromadb
import httpx
import pytest
from fastapi import FastAPI
from sqlalchemy import create_engine

from app.core.config import Settings
from app.db.models import Base
from app.dependencies import External, WorkerServices, run_worker_services
from app.llm.catalog import ModelListError
from app.main import create_app
from tests.fakes import FakeAI, FakeCache, FakeJobs, FakeMailer

ProviderHandler = Callable[[httpx.Request], httpx.Response]
# Tests must not depend on, or use the keys in, the developer's own .env.
Settings.model_config["env_file"] = None

PASSWORD = "correct horse battery"

Upload = Callable[..., Awaitable[dict[str, Any]]]


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings.model_validate(
        {
            "debug": True,
            "openai_api_key": "openai-secret-key",
            "elevenlabs_api_key": "elevenlabs-secret-key",
            "anam_api_key": "anam-secret-key",
            "liveavatar_api_key": "liveavatar-secret-key",
            "data_dir": tmp_path,
        }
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
def app(settings: Settings, external: External, worker: WorkerServices) -> FastAPI:
    return create_app(settings, external)


@pytest.fixture
def jobs() -> FakeJobs:
    return FakeJobs()


@pytest.fixture
def external(
    settings: Settings, ai: FakeAI, provider_handler: ProviderHandler, jobs: FakeJobs
) -> External:
    return External(
        ai=ai.clients(),
        http=httpx.AsyncClient(transport=httpx.MockTransport(lambda r: provider_handler(r))),
        vectors=chromadb.PersistentClient(settings.data_dir / "vectors"),
        cache=FakeCache(),
        jobs=jobs,
    )


@pytest.fixture
async def worker(
    settings: Settings, external: External, mailer: FakeMailer, jobs: FakeJobs, database: None
) -> AsyncIterator[WorkerServices]:
    """The background worker's services, with the model lists already loaded."""
    async with run_worker_services(settings, external, mailer) as services:
        jobs.worker = services
        with suppress(ModelListError):
            await services.catalog.refresh()
        yield services


@pytest.fixture
def mailer() -> FakeMailer:
    return FakeMailer()


async def sign_up(client: httpx.AsyncClient, email: str = "ada@example.com") -> None:
    """Create an account and sign in. Only for debug mode, which needs no verification."""
    account = {"email": email, "password": PASSWORD}
    assert (await client.post("/api/v1/auth/register", json=account)).status_code == 202
    assert (await client.post("/api/v1/auth/login", json=account)).status_code == 200


@pytest.fixture
async def client(anonymous: httpx.AsyncClient) -> httpx.AsyncClient:
    """Signed in."""
    await sign_up(anonymous)
    return anonymous


@pytest.fixture
async def anonymous(app: FastAPI) -> AsyncIterator[httpx.AsyncClient]:
    transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=transport, base_url="https://localhost") as client,
    ):
        yield client


@pytest.fixture
def upload(client: httpx.AsyncClient) -> Upload:
    async def _upload(filename: str, content: bytes) -> dict[str, Any]:
        """Upload a file, which is processed at once, and return the document."""
        response = await client.post("/api/v1/documents", files={"file": (filename, content)})
        assert response.status_code == 202, response.text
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
