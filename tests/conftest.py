import json
import os
from collections.abc import AsyncIterator, Awaitable, Callable, Iterator
from contextlib import suppress
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi import FastAPI
from sqlalchemy import Engine, create_engine, make_url, text

from app.core.config import Settings
from app.db.models import REQUIRED_EXTENSIONS, Base
from app.dependencies import External, WorkerServices, run_worker_services
from app.llm.catalog import ModelListError
from app.main import create_app
from tests.fakes import FakeAI, FakeCache, FakeJobs, FakeLocks, FakeMailer

ProviderHandler = Callable[[httpx.Request], httpx.Response]
# Tests must not depend on, or use the keys in, the developer's own .env.
Settings.model_config["env_file"] = None

PASSWORD = "correct horse battery"

Upload = Callable[..., Awaitable[dict[str, Any]]]


@pytest.fixture(scope="session")
def new_database() -> Iterator[Callable[[str], str]]:
    """Creates empty databases, named after the test process so that they never clash."""
    server = make_url(os.environ["DATABASE_URL"])
    engine = create_engine(server, isolation_level="AUTOCOMMIT")

    def create(name: str) -> str:
        name = f"{name}_{os.getenv('PYTEST_XDIST_WORKER', 'main')}"
        with engine.connect() as connection:
            connection.execute(text(f"DROP DATABASE IF EXISTS {name} WITH (FORCE)"))
            connection.execute(text(f"CREATE DATABASE {name} TEMPLATE template0"))
        return server.set(database=name).render_as_string(hide_password=False)

    yield create
    engine.dispose()


@pytest.fixture(scope="session")
def database_url(new_database: Callable[[str], str]) -> str:
    url = new_database("test")
    engine = create_engine(url)
    with engine.begin() as connection:
        for extension in REQUIRED_EXTENSIONS:
            connection.execute(text(f"CREATE EXTENSION {extension}"))
        Base.metadata.create_all(connection)
    engine.dispose()
    return url


@pytest.fixture
def settings(tmp_path: Path, database_url: str) -> Settings:
    return Settings.model_validate(
        {
            "debug": True,
            "openai_api_key": "openai-secret-key",
            "elevenlabs_api_key": "elevenlabs-secret-key",
            "anam_api_key": "anam-secret-key",
            "liveavatar_api_key": "liveavatar-secret-key",
            "data_dir": tmp_path,
            "database_url": database_url,
        }
    )


@pytest.fixture
def ai() -> FakeAI:
    return FakeAI()


@pytest.fixture
def provider_handler() -> ProviderHandler:
    return lambda _: httpx.Response(200, json={})


@pytest.fixture
def database(database_url: str) -> Iterator[Engine]:
    """Empty. Everything belongs to a user, so removing the users removes it all."""
    engine = create_engine(database_url)
    with engine.begin() as connection:
        connection.execute(text("DELETE FROM users"))
    yield engine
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
        cache=FakeCache(),
        locks=FakeLocks(),
        jobs=jobs,
    )


@pytest.fixture
async def worker(
    settings: Settings, external: External, mailer: FakeMailer, jobs: FakeJobs, database: Engine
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


async def create_space(client: httpx.AsyncClient, name: str = "Rocks") -> str:
    response = await client.post("/api/v1/spaces", json={"name": name})
    assert response.status_code == 201, response.text
    return str(response.json()["id"])


async def create_session(client: httpx.AsyncClient, space: str) -> str:
    response = await client.post(f"/api/v1/spaces/{space}/sessions", json={})
    assert response.status_code == 201, response.text
    return str(response.json()["id"])


@pytest.fixture
async def space(client: httpx.AsyncClient) -> str:
    return await create_space(client)


@pytest.fixture
async def session(client: httpx.AsyncClient, space: str) -> str:
    return await create_session(client, space)


@pytest.fixture
def upload(client: httpx.AsyncClient, space: str) -> Upload:
    async def _upload(filename: str, content: bytes, space: str = space) -> dict[str, Any]:
        """Upload a file, which is processed at once, and return the document."""
        response = await client.post(
            f"/api/v1/spaces/{space}/documents", files={"file": (filename, content)}
        )
        assert response.status_code == 202, response.text
        document = await client.get(f"/api/v1/documents/{response.json()['id']}")
        result: dict[str, Any] = document.json()
        return result

    return _upload


def count_rows(database: Engine, table: str) -> int:
    with database.connect() as connection:
        count: int = connection.execute(text(f"SELECT count(*) FROM {table}")).scalar_one()  # noqa: S608
        return count


def parse_events(body: str) -> list[dict[str, Any]]:
    return [
        json.loads(line.removeprefix("data: "))
        for line in body.splitlines()
        if line.startswith("data: ")
    ]


async def ask(
    client: httpx.AsyncClient, session: str, content: str | None = None, **extra: Any
) -> list[dict[str, Any]]:
    """Send a message, or without one, ask the tutor to open the session."""
    body = {"content": content, **extra}
    response = await client.post(f"/api/v1/sessions/{session}/messages", json=body)
    assert response.status_code == 200, response.text
    return parse_events(response.text)


def said(ai: FakeAI) -> list[str]:
    """What the model was last told after its rules, without the note about the language."""
    texts = [message.text for message in ai.model.reply_inputs[-1][1:]]
    assert "same language" in texts[-1]
    return [*texts[:-1], texts[-1].rpartition("\n\n(")[0]]


def spoken_text(events: list[dict[str, Any]]) -> str:
    return "".join(event["text"] for event in events if event["type"] == "token")
