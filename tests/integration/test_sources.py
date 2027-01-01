"""Looking up what the tutor cites: the passages it used and the original file."""

import httpx
import pytest

from app.core.config import Settings
from app.services.chat import TurnPlan
from tests.conftest import Upload, ask
from tests.fakes import FakeAI
from tests.files import make_pdf

URL = "/api/v1/documents"


async def test_a_citation_leads_to_the_passage_that_was_used(
    client: httpx.AsyncClient, session: str, upload: Upload, ai: FakeAI
) -> None:
    ai.model.plan = TurnPlan(action="answer", search_query="Volcanoes erupt", language="English")
    document = await upload("notes.pdf", make_pdf(["Windows are glass", "Volcanoes erupt lava"]))
    events = await ask(client, session, "What do volcanoes erupt?")
    source = events[1]["sources"][0]
    assert (source["location"], source["passages"]) == ("page 2", [1])
    saved = (await client.get(f"/api/v1/sessions/{session}/messages")).json()[-1]["sources"][0]
    assert saved["passages"] == [1]

    response = await client.get(
        f"{URL}/{document['id']}/passages", params={"position": source["passages"]}
    )
    assert response.json() == [
        {"position": 1, "location": "page 2", "text": "Volcanoes erupt lava"}
    ]


async def test_passages_come_in_the_order_of_the_file(
    client: httpx.AsyncClient, upload: Upload
) -> None:
    document = await upload("notes.pdf", make_pdf(["One", "Two", "Three"]))
    url = f"{URL}/{document['id']}/passages"
    found = (await client.get(url, params={"position": [2, 0, 99]})).json()
    assert [passage["text"] for passage in found] == ["One", "Three"]
    assert (await client.get(url)).status_code == 422
    assert (await client.get(url, params={"position": list(range(51))})).status_code == 422
    assert (await client.get(url, params={"position": 2**31})).status_code == 422
    assert (await client.get(url, params={"position": -1})).status_code == 422


@pytest.mark.parametrize(
    ("filename", "media_type", "shown"),
    [
        ("notes.pdf", "application/pdf", "inline"),
        ("notes.txt", "text/plain; charset=utf-8", "inline"),
        ("page.md", "text/plain; charset=utf-8", "inline"),
        ("talk.m4a", "audio/mp4", "inline"),
        ("slides.pptx", "application/octet-stream", "attachment"),
    ],
)
async def test_the_original_file_can_be_opened(
    client: httpx.AsyncClient, upload: Upload, filename: str, media_type: str, shown: str
) -> None:
    content = b"<script>alert(1)</script> Volcanoes"
    document = await upload(filename, content)
    response = await client.get(f"{URL}/{document['id']}/file")
    assert response.content == content
    assert response.headers["content-type"] == media_type
    assert response.headers["content-disposition"] == f'{shown}; filename="{filename}"'
    assert response.headers["x-content-type-options"] == "nosniff"  # never run as a web page
    assert response.headers["cache-control"] == "private, no-cache"


async def test_a_recording_can_be_played_from_the_middle(
    client: httpx.AsyncClient, upload: Upload
) -> None:
    document = await upload("notes.txt", b"Volcanoes erupt")
    response = await client.get(f"{URL}/{document['id']}/file", headers={"Range": "bytes=10-"})
    assert (response.status_code, response.content) == (206, b"erupt")


async def test_a_file_that_is_gone_is_reported(
    client: httpx.AsyncClient, upload: Upload, settings: Settings
) -> None:
    document = await upload("notes.txt", b"Volcanoes erupt")
    for path in settings.uploads_dir.iterdir():
        path.unlink()
    response = await client.get(f"{URL}/{document['id']}/file")
    assert (response.status_code, response.json()["error"]["code"]) == (404, "document_not_found")

    await client.delete(f"{URL}/{document['id']}")
    response = await client.get(f"{URL}/{document['id']}/passages", params={"position": 0})
    assert response.status_code == 404
