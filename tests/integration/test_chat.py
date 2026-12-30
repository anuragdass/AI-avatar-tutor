import asyncio
import base64
from typing import Any

import httpx
import pytest
import uvicorn
from fastapi import FastAPI

from app.rag import prompts
from app.services.chat import TurnPlan
from tests.conftest import Upload, parse_events, sign_up, spoken_text
from tests.fakes import FakeAI

URL = "/api/v1/chat/stream"
JPEG = {"media_type": "image/jpeg", "data": base64.b64encode(b"\xff\xd8\xffdata").decode()}


def user(content: str) -> dict[str, Any]:
    return {"role": "user", "content": content}


async def ask(client: httpx.AsyncClient, *messages: dict[str, Any], **extra: Any) -> Any:
    response = await client.post(URL, json={"messages": list(messages), **extra})
    assert response.status_code == 200, response.text
    return parse_events(response.text)


async def test_answers_from_the_files_with_sources(
    client: httpx.AsyncClient, upload: Upload, ai: FakeAI
) -> None:
    document = await upload("rocks.txt", b"Volcanoes erupt molten rock")
    ai.model.plan = TurnPlan(action="answer", search_query="")
    events = await ask(client, user("What do volcanoes erupt?"))

    assert [events[0]["type"], events[-1]["type"]] == ["sources", "done"]
    assert events[0]["sources"][0]["document_id"] == document["id"]
    assert spoken_text(events) == "Hello there learner"
    system, material, _ = ai.model.reply_inputs[0]
    assert "Volcanoes erupt molten rock" in material.text
    assert "Volcanoes" not in system.text  # a file must not speak with the system's authority


async def test_follow_up_searches_for_what_it_refers_to(
    client: httpx.AsyncClient, upload: Upload, ai: FakeAI
) -> None:
    await upload("rocks.txt", b"Volcanoes erupt molten rock")
    ai.model.plan = TurnPlan(action="answer", search_query="volcanoes erupt")
    tutor = {"role": "assistant", "content": "Shall we talk about volcanoes?"}
    events = await ask(client, user("Hi"), tutor, user("Yes, what do they do?"))
    assert events[0]["type"] == "sources"
    assert spoken_text(events) == "Hello there learner"


async def test_sources_leave_out_weak_matches(
    client: httpx.AsyncClient, upload: Upload, ai: FakeAI
) -> None:
    await upload("rocks.txt", b"Volcanoes erupt molten rock")
    await upload("glass.txt", b"Molten rock makes windows")
    ai.model.plan = TurnPlan(action="answer", search_query="")
    events = await ask(client, user("Volcanoes erupt molten rock?"))
    assert [source["filename"] for source in events[0]["sources"]] == ["rocks.txt"]
    assert "makes windows" in ai.model.reply_inputs[0][1].text  # the model still gets it


async def test_declines_what_the_files_do_not_cover(
    client: httpx.AsyncClient, upload: Upload, ai: FakeAI
) -> None:
    await upload("rocks.txt", b"Volcanoes erupt molten rock")
    ai.model.plan = TurnPlan(action="answer", search_query="football world champions")
    events = await ask(client, user("Who won the world cup?"))
    assert spoken_text(events) == prompts.NOT_COVERED_REPLY
    assert ai.model.reply_inputs == []  # the model never gets the chance to answer


async def test_says_so_when_there_are_no_files(client: httpx.AsyncClient, ai: FakeAI) -> None:
    assert spoken_text(await ask(client, user("Hi"))) == prompts.NO_DOCUMENTS_REPLY
    assert ai.model.plan_inputs == []


async def test_opens_the_session_from_summaries(
    client: httpx.AsyncClient, upload: Upload, ai: FakeAI
) -> None:
    ai.model.reply = "All about volcanoes"
    await upload("rocks.txt", b"Volcanoes erupt")
    assert spoken_text(await ask(client)) == "All about volcanoes"
    assert "All about volcanoes" in ai.model.reply_inputs[0][1].text


async def test_interruption_reaches_the_model(
    client: httpx.AsyncClient, upload: Upload, ai: FakeAI
) -> None:
    await upload("rocks.txt", b"Volcanoes erupt")
    cut_off = {"role": "assistant", "content": "Volcanoes are", "interrupted": True}
    await ask(client, user("Explain"), cut_off, user("Wait"))
    assert ai.model.reply_inputs[0][2].text == "Volcanoes are [interrupted]"


async def test_camera_frame_goes_with_the_latest_message(
    client: httpx.AsyncClient, upload: Upload, ai: FakeAI
) -> None:
    await upload("rocks.txt", b"Volcanoes erupt")
    ai.model.plan = TurnPlan(action="look", search_query="")
    await ask(client, user("Hi"), user("What am I holding?"), image=JPEG)
    _, first, last = ai.model.reply_inputs[0]
    assert isinstance(first.content, str)
    assert last.content[1]["base64"] == JPEG["data"]  # type: ignore[index]


async def test_look_without_a_camera(client: httpx.AsyncClient, upload: Upload, ai: FakeAI) -> None:
    await upload("rocks.txt", b"Volcanoes erupt")
    ai.model.plan = TurnPlan(action="look", search_query="")
    assert spoken_text(await ask(client, user("Can you see me?"))) == prompts.NO_CAMERA_REPLY


async def test_a_reply_without_text_is_explained(
    client: httpx.AsyncClient, upload: Upload, ai: FakeAI
) -> None:
    """Providers end a reply this way when their safety system declines it."""
    await upload("rocks.txt", b"Volcanoes erupt")
    ai.model.reply = ""
    assert spoken_text(await ask(client, user("Hi"))) == prompts.DECLINED_REPLY


async def test_model_failure_is_reported_in_the_stream(
    client: httpx.AsyncClient, upload: Upload, ai: FakeAI
) -> None:
    await upload("rocks.txt", b"Volcanoes erupt")
    ai.model.error = RuntimeError("secret detail")
    events = await ask(client, user("Hi"))
    assert events[-1]["type"] == "error"
    assert "secret" not in str(events)


@pytest.mark.parametrize(
    "body",
    [
        {"messages": [{"role": "assistant", "content": "Hi"}]},
        {"messages": [user("")]},
        {"messages": [user("Hi")], "image": {"media_type": "image/jpeg", "data": "%%"}},
        {"messages": [user("Hi")], "image": {**JPEG, "media_type": "image/png"}},
        {"messages": [user("Hi")], "model": "not-offered"},
    ],
)
async def test_bad_requests_fail_before_streaming(
    client: httpx.AsyncClient, body: dict[str, Any]
) -> None:
    response = await client.post(URL, json=body)
    assert response.status_code == 422
    assert "error" in response.json()


async def test_disconnecting_stops_the_model(app: FastAPI, ai: FakeAI) -> None:
    """Runs a real server: this is how the frontend cancels an interrupted reply."""
    server = uvicorn.Server(uvicorn.Config(app, port=0, log_config=None))
    serving = asyncio.create_task(server.serve())
    while not server.started:  # noqa: ASYNC110 - uvicorn has no event for this
        await asyncio.sleep(0.01)
    port = server.servers[0].sockets[0].getsockname()[1]
    async with httpx.AsyncClient(base_url=f"http://localhost:{port}") as client:
        await sign_up(client)
        files = {"file": ("rocks.txt", b"Volcanoes erupt")}
        await client.post("/api/v1/documents", files=files)
        await app.state.services.ingestion.wait_until_idle()

        ai.model.reply = "word " * 1000
        ai.model.token_delay = 0.05
        ai.model.stream_closed = asyncio.Event()
        async with client.stream("POST", URL, json={"messages": [user("Hi")]}) as response:
            async for line in response.aiter_lines():
                if "token" in line:
                    break
        await asyncio.wait_for(ai.model.stream_closed.wait(), timeout=5)
    server.should_exit = True
    await serving
