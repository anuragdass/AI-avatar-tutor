"""Managing spaces and sessions, and who may do so."""

import httpx
import pytest
from fastapi import FastAPI
from sqlalchemy import Engine

from app.core.config import Settings
from tests.conftest import Upload, ask, count_rows, create_session, create_space, sign_up

SPACES = "/api/v1/spaces"
SESSIONS = "/api/v1/sessions"
MISSING = "00000000-0000-4000-8000-000000000000"


async def test_spaces_can_be_listed_and_renamed(client: httpx.AsyncClient) -> None:
    first, second = await create_space(client, "Exam"), await create_space(client, "Manual")
    response = await client.patch(f"{SPACES}/{first}", json={"name": "  Final exam "})
    assert response.json()["name"] == "Final exam"
    assert (await client.get(f"{SPACES}/{first}")).json() == response.json()
    assert [space["id"] for space in (await client.get(SPACES)).json()] == [second, first]


async def test_the_space_used_last_comes_first(client: httpx.AsyncClient) -> None:
    older, newer = await create_space(client, "Older"), await create_space(client, "Newer")
    unused = (await client.get(SPACES)).json()
    assert all(space["last_active_at"] == space["created_at"] for space in unused)

    session = await create_session(client, older)
    await create_session(client, older)
    await ask(client, session, "Hi")
    used, other = (await client.get(SPACES)).json()
    assert (used["id"], other["id"]) == (older, newer)
    assert (
        used["last_active_at"]
        == ((await client.get(f"{SESSIONS}/{session}")).json()["last_active_at"])
    )
    assert used == (await client.get(f"{SPACES}/{older}")).json()


@pytest.mark.parametrize("name", ["", "   ", "\u0000", "x" * 121])
async def test_bad_names_are_refused(client: httpx.AsyncClient, name: str) -> None:
    assert (await client.post(SPACES, json={"name": name})).status_code == 422


async def test_session_is_named_after_its_first_message(
    client: httpx.AsyncClient, session: str
) -> None:
    await ask(client, session)
    assert (await client.get(f"{SESSIONS}/{session}")).json()["title"] is None
    await ask(client, session, "What do\nvolcanoes erupt? " + "Tell me more. " * 10)
    title = (await client.get(f"{SESSIONS}/{session}")).json()["title"]
    assert title.startswith("What do volcanoes erupt?")
    assert len(title) <= 60

    renamed = await client.patch(f"{SESSIONS}/{session}", json={"title": "Eruptions"})
    assert renamed.json()["title"] == "Eruptions"
    await ask(client, session, "Next question")
    assert (await client.get(f"{SESSIONS}/{session}")).json()["title"] == "Eruptions"


async def test_the_session_used_last_comes_first(
    client: httpx.AsyncClient, space: str, session: str
) -> None:
    newer = await create_session(client, space)
    await ask(client, session, "Hi")
    listed = (await client.get(f"{SPACES}/{space}/sessions")).json()
    assert [record["id"] for record in listed] == [session, newer]


async def test_deleting_a_session_keeps_the_rest(
    client: httpx.AsyncClient, space: str, session: str, upload: Upload, database: Engine
) -> None:
    await upload("rocks.txt", b"Volcanoes erupt")
    other = await create_session(client, space)
    await ask(client, session, "Hi")
    await ask(client, other, "Hello")
    assert (await client.delete(f"{SESSIONS}/{session}")).status_code == 204
    assert (await client.get(f"{SESSIONS}/{session}/messages")).status_code == 404
    assert len((await client.get(f"{SESSIONS}/{other}/messages")).json()) == 2
    assert len((await client.get(f"{SPACES}/{space}/documents")).json()) == 1
    assert count_rows(database, "messages") == 2


async def test_deleting_a_space_deletes_everything_in_it(
    client: httpx.AsyncClient,
    space: str,
    session: str,
    upload: Upload,
    database: Engine,
    settings: Settings,
) -> None:
    await upload("rocks.txt", b"Volcanoes erupt")
    await upload("glass.txt", b"Windows", await create_space(client, "Kept"))
    await ask(client, session, "Hi")
    assert (await client.delete(f"{SPACES}/{space}")).status_code == 204
    assert (await client.get(f"{SPACES}/{space}")).status_code == 404
    assert (await client.get(f"{SESSIONS}/{session}")).status_code == 404
    tables = ("spaces", "documents", "document_chunks", "study_sessions", "messages")
    assert [count_rows(database, table) for table in tables] == [1, 1, 1, 0, 0]
    assert len(list(settings.uploads_dir.iterdir())) == 1


async def test_nobody_else_can_reach_them(
    app: FastAPI, client: httpx.AsyncClient, space: str, session: str, upload: Upload
) -> None:
    document = (await upload("rocks.txt", b"Volcanoes erupt"))["id"]
    message = (await ask(client, session, "Hi"))[0]["message_id"]
    bodies = {
        ("patch", "/spaces/{space_id}"): {"name": "Mine"},
        ("post", "/spaces/{space_id}/sessions"): {},
        ("patch", "/sessions/{session_id}"): {"title": "Mine"},
        ("post", "/sessions/{session_id}/messages"): {"content": "Hi"},
        ("patch", "/sessions/{session_id}/messages/{message_id}"): {"heard_chars": 0},
    }
    ids = {
        "space_id": space,
        "document_id": document,
        "session_id": session,
        "message_id": message,
    }
    # Every route with an ID, so that a new one is checked without anyone thinking of it.
    routes = [
        (method, path)
        for path, operations in app.openapi()["paths"].items()
        if "{" in path
        for method in operations
    ]
    assert len(routes) >= 15
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="https://localhost") as stranger:
        await sign_up(stranger, "eve@example.com")
        assert (await stranger.get(SPACES)).json() == []
        for method, path in routes:
            is_upload = (method, path) == ("post", "/api/v1/spaces/{space_id}/documents")
            for values in (ids, dict.fromkeys(ids, MISSING)):
                response = await stranger.request(
                    method,
                    path.format(**values),
                    params={"position": 0},  # needed by one of them
                    json=bodies.get((method, path.removeprefix("/api/v1"))),
                    files={"file": ("a.txt", b"text")} if is_upload else None,
                )
                assert response.status_code == 404, (method, path, response.text)
    assert len((await client.get(f"{SESSIONS}/{session}/messages")).json()) == 2
