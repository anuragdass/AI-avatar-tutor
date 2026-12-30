"""Model list, health, host checks and migrations."""

from pathlib import Path

import httpx
import pytest
from alembic import command
from alembic.config import Config

from app.core.config import Settings


async def test_models_match_settings(client: httpx.AsyncClient, settings: Settings) -> None:
    body = (await client.get("/api/v1/models")).json()
    assert body["default"] == settings.default_chat_model
    assert [model["id"] for model in body["models"]] == [m.id for m in settings.chat_models]


async def test_health(client: httpx.AsyncClient) -> None:
    assert (await client.get("/health")).json() == {"status": "ok"}


async def test_other_host_names_are_refused(client: httpx.AsyncClient) -> None:
    response = await client.get("/api/v1/documents", headers={"Host": "evil.example"})
    assert response.status_code == 400


def test_migrations_match_the_models(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    config = Config("alembic.ini")
    command.upgrade(config, "head")
    command.check(config)
    command.downgrade(config, "base")
