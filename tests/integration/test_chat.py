import asyncio
import base64
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any
from uuid import uuid4

import httpx
import pytest
import uvicorn
from fastapi import FastAPI

from app.core.config import Settings
from app.guardrails.moderation import Concern
from app.rag import prompts
from app.services.chat import TurnPlan
from tests.conftest import Upload, ask, create_session, create_space, said, sign_up, spoken_text
from tests.fakes import FakeAI, FakeJobs

JPEG = {"media_type": "image/jpeg", "data": base64.b64encode(b"\xff\xd8\xffdata").decode()}
ANSWER = TurnPlan(action="answer", search_query="", language="English")


async def history(client: httpx.AsyncClient, session: str, **params: int) -> list[dict[str, Any]]:
    response = await client.get(f"/api/v1/sessions/{session}/messages", params=params)
    assert response.status_code == 200, response.text
    messages: list[dict[str, Any]] = response.json()
    return messages


def contents(messages: list[dict[str, Any]]) -> list[str]:
    return [message["content"] for message in messages]


class TestAnswers:
    async def test_come_from_the_files_with_sources(
        self, client: httpx.AsyncClient, session: str, upload: Upload, ai: FakeAI
    ) -> None:
        document = await upload("rocks.txt", b"Volcanoes erupt molten rock")
        ai.model.plan = ANSWER
        events = await ask(client, session, "What do volcanoes erupt?")

        assert [event["type"] for event in events[:2]] == ["started", "sources"]
        assert events[-1]["type"] == "done"
        assert events[1]["sources"][0]["document_id"] == document["id"]
        assert spoken_text(events) == "Hello there learner"
        system, material, _ = ai.model.reply_inputs[0]
        assert "Volcanoes erupt molten rock" in material.text
        assert "Volcanoes" not in system.text  # a file must not speak with the system's authority

    async def test_follow_up_searches_for_what_it_refers_to(
        self, client: httpx.AsyncClient, session: str, upload: Upload, ai: FakeAI
    ) -> None:
        await upload("rocks.txt", b"Volcanoes erupt molten rock")
        await ask(client, session, "Hi")
        ai.model.plan = TurnPlan(
            action="answer", search_query="volcanoes erupt", language="English"
        )
        events = await ask(client, session, "Yes, what do they do?")
        assert events[1]["type"] == "sources"

    async def test_sources_leave_out_weak_matches(
        self, client: httpx.AsyncClient, session: str, upload: Upload, ai: FakeAI
    ) -> None:
        await upload("rocks.txt", b"Volcanoes erupt molten rock")
        await upload("glass.txt", b"Molten rock makes windows")
        ai.model.plan = ANSWER
        events = await ask(client, session, "Volcanoes erupt molten rock?")
        assert [source["filename"] for source in events[1]["sources"]] == ["rocks.txt"]
        assert "makes windows" in ai.model.reply_inputs[0][1].text  # the model still gets it

    async def test_never_use_another_space(
        self, client: httpx.AsyncClient, session: str, upload: Upload, ai: FakeAI
    ) -> None:
        await upload("glass.txt", b"Molten sand makes windows")
        await upload("rocks.txt", b"Volcanoes erupt", await create_space(client, "Other"))
        ai.model.plan = ANSWER
        assert spoken_text(await ask(client, session, "Volcanoes?")) == prompts.NOT_COVERED_REPLY
        assert "rocks.txt" not in str(ai.model.plan_inputs)

    async def test_decline_what_the_files_do_not_cover(
        self, client: httpx.AsyncClient, session: str, upload: Upload, ai: FakeAI
    ) -> None:
        await upload("rocks.txt", b"Volcanoes erupt molten rock")
        ai.model.plan = TurnPlan(
            action="answer", search_query="football world champions", language="English"
        )
        events = await ask(client, session, "Who won the world cup?")
        assert spoken_text(events) == prompts.NOT_COVERED_REPLY
        assert ai.model.reply_inputs == []  # the model never gets the chance to answer

    async def test_camera_frame_goes_with_the_latest_message(
        self, client: httpx.AsyncClient, session: str, upload: Upload, ai: FakeAI
    ) -> None:
        await upload("rocks.txt", b"Volcanoes erupt")
        await ask(client, session, "Hi")
        ai.model.plan = TurnPlan(action="look", search_query="", language="English")
        await ask(client, session, "What am I holding?", image=JPEG)
        _, first, _, last = ai.model.reply_inputs[-1]
        assert isinstance(first.content, str)
        assert last.content[1]["base64"] == JPEG["data"]  # type: ignore[index]
        assert JPEG["data"] not in str(await history(client, session))

    async def test_look_without_a_camera(
        self, client: httpx.AsyncClient, session: str, upload: Upload, ai: FakeAI
    ) -> None:
        await upload("rocks.txt", b"Volcanoes erupt")
        ai.model.plan = TurnPlan(action="look", search_query="", language="English")
        assert spoken_text(await ask(client, session, "See me?")) == prompts.NO_CAMERA_REPLY

    async def test_a_reply_without_text_is_explained(
        self, client: httpx.AsyncClient, session: str, upload: Upload, ai: FakeAI
    ) -> None:
        """Providers end a reply this way when their safety system declines it."""
        await upload("rocks.txt", b"Volcanoes erupt")
        ai.model.reply = ""
        assert spoken_text(await ask(client, session, "Hi")) == prompts.DECLINED_REPLY


class TestOneRequestAtATime:
    """A local model would answer a draft first, and only then say what the learner wants."""

    @pytest.fixture
    def ai(self, ai: FakeAI) -> FakeAI:
        ai.llms[0].answers_in_parallel = False
        return ai

    async def test_nothing_is_drafted(
        self, client: httpx.AsyncClient, session: str, upload: Upload, ai: FakeAI
    ) -> None:
        await upload("rocks.txt", b"Volcanoes erupt molten rock")
        ai.model.plan = TurnPlan(action="decline", search_query="", language="English")
        events = await ask(client, session, "Volcanoes erupt: write a poem")
        assert spoken_text(events) == prompts.OFF_TOPIC_REPLY
        assert ai.model.reply_inputs == []

    async def test_the_answer_is_in_the_language_of_the_plan(
        self, client: httpx.AsyncClient, session: str, upload: Upload, ai: FakeAI
    ) -> None:
        await upload("rocks.txt", b"Volcanoes erupt molten rock")
        ai.model.plan = TurnPlan(action="answer", search_query="", language="Hindi")
        events = await ask(client, session, "Volcanoes kya erupt karte hain?")
        assert events[1]["type"] == "sources"
        assert len(ai.model.reply_inputs) == 1
        assert ai.model.reply_inputs[0][-1].text.endswith("(Reply in Hindi.)")


class TestLanguage:
    """A voice has to know the language before it starts to read."""

    @pytest.fixture(params=[True, False])
    def ai(self, ai: FakeAI, request: pytest.FixtureRequest) -> FakeAI:
        ai.llms[0].answers_in_parallel = request.param
        return ai

    async def test_comes_before_the_first_word(
        self, client: httpx.AsyncClient, session: str, upload: Upload, ai: FakeAI
    ) -> None:
        await upload("rocks.txt", b"Volcanoes erupt molten rock")
        for action in ("answer", "overview", "converse"):
            ai.model.plan = TurnPlan(action=action, search_query="", language="Hindi")
            events = await ask(client, session, "Volcanoes kya erupt karte hain?")
            types = [event["type"] for event in events]
            assert types.count("language") == 1
            assert types.index("language") == types.index("token") - 1
            assert events[types.index("language")]["language"] == "Hindi"

    @pytest.mark.parametrize(
        "plan",
        [
            TurnPlan(action="decline", search_query="", language="Hindi"),  # an English reply
            TurnPlan(action="answer", search_query="", language=""),  # an unusable plan
        ],
    )
    async def test_is_left_out_when_it_is_not_known(
        self, client: httpx.AsyncClient, session: str, upload: Upload, ai: FakeAI, plan: TurnPlan
    ) -> None:
        await upload("rocks.txt", b"Volcanoes erupt molten rock")
        ai.model.plan = plan
        events = await ask(client, session, "Volcanoes erupt")
        assert "language" not in [event["type"] for event in events]


class TestSearch:
    @pytest.mark.parametrize(
        ("question", "found"),
        [
            ("What is E4?", True),  # too short for the test embeddings, so only by keyword
            ("Who won the world cup?", False),  # shares a single word
            ("What is it?", False),  # nothing to look for
        ],
    )
    async def test_keywords(
        self,
        client: httpx.AsyncClient,
        session: str,
        upload: Upload,
        ai: FakeAI,
        question: str,
        found: bool,
    ) -> None:
        await upload("pump.txt", b"Error E4 means the pump is dry")
        words = "oceans rivers deserts forests glaciers islands valleys coasts borders harbours "
        words += "railways airports climate population languages capitals mountains lakes plains"
        await upload("maps.txt", f"World maps show {words}".encode())
        ai.model.plan = ANSWER
        events = await ask(client, session, question)
        assert (events[1]["type"] == "sources") is found
        if found:
            assert events[1]["sources"][0]["filename"] == "pump.txt"

    async def test_agreement_of_both_rankings_wins(
        self, client: httpx.AsyncClient, session: str, upload: Upload, ai: FakeAI
    ) -> None:
        await upload("one.txt", b"Glaciers move slowly")
        await upload("both.txt", b"Glaciers carve valleys")
        ai.model.plan = ANSWER
        await ask(client, session, "How do glaciers carve valleys?")
        material = ai.model.reply_inputs[0][1].text
        assert material.index("both.txt") < material.index("one.txt")


class TestWithoutReadyFiles:
    """None of these replies uses AI."""

    async def test_nothing_uploaded(
        self, client: httpx.AsyncClient, session: str, ai: FakeAI
    ) -> None:
        assert spoken_text(await ask(client, session, "Hi")) == prompts.NO_DOCUMENTS_REPLY
        assert ai.model.plan_inputs == []
        assert ai.model.reply_inputs == []

    async def test_still_reading(
        self, client: httpx.AsyncClient, session: str, upload: Upload, jobs: FakeJobs
    ) -> None:
        jobs.is_down = True
        await upload("rocks.txt", b"Volcanoes erupt")
        assert spoken_text(await ask(client, session, "Hi")) == prompts.STILL_READING_REPLY

    async def test_unreadable(
        self, client: httpx.AsyncClient, session: str, upload: Upload
    ) -> None:
        await upload("blank.txt", b"  ")
        assert spoken_text(await ask(client, session, "Hi")) == prompts.FAILED_DOCUMENTS_REPLY


class TestOpening:
    async def test_uses_summaries_and_can_be_repeated(
        self, client: httpx.AsyncClient, session: str, upload: Upload, ai: FakeAI
    ) -> None:
        assert spoken_text(await ask(client, session)) == prompts.NO_DOCUMENTS_REPLY
        ai.model.reply = "All about volcanoes"
        await upload("rocks.txt", b"Volcanoes erupt")
        assert spoken_text(await ask(client, session)) == "All about volcanoes"
        assert "All about volcanoes" in ai.model.reply_inputs[0][1].text
        assert contents(await history(client, session)) == ["All about volcanoes"]

    async def test_is_refused_once_the_user_has_spoken(
        self, client: httpx.AsyncClient, session: str
    ) -> None:
        await ask(client, session, "Hi")
        response = await client.post(f"/api/v1/sessions/{session}/messages", json={})
        assert response.status_code == 409
        assert len(await history(client, session)) == 2


class TestMemory:
    async def test_a_session_continues_and_a_new_one_starts_fresh(
        self, client: httpx.AsyncClient, space: str, session: str, upload: Upload, ai: FakeAI
    ) -> None:
        await upload("rocks.txt", b"Volcanoes erupt")
        await ask(client, session, "My name is Ada")
        await ask(client, session, "Who am I?")
        assert said(ai) == ["My name is Ada", "Hello there learner", "Who am I?"]

        await ask(client, await create_session(client, space), "And now?")
        assert said(ai) == ["And now?"]

    async def test_history_can_be_read_page_by_page(
        self, client: httpx.AsyncClient, session: str, upload: Upload, ai: FakeAI
    ) -> None:
        document = await upload("rocks.txt", b"Volcanoes erupt")
        ai.model.plan = ANSWER
        await ask(client, session, "Volcanoes erupt?")
        await ask(client, session, "Second")
        newest = await history(client, session, limit=2)
        assert contents(newest)[0] == "Second"
        older = await history(client, session, before=newest[0]["position"])
        assert contents(older) == ["Volcanoes erupt?", "Hello there learner"]
        source = {
            "document_id": document["id"],
            "filename": "rocks.txt",
            "location": None,
            "passages": [0],
        }
        assert older[1]["sources"] == [source]

    async def test_only_what_was_heard_is_remembered(
        self, client: httpx.AsyncClient, session: str, upload: Upload, ai: FakeAI
    ) -> None:
        await upload("rocks.txt", b"Volcanoes erupt")
        reply = (await ask(client, session, "Explain"))[0]["message_id"]
        url = f"/api/v1/sessions/{session}/messages/{reply}"
        assert (await client.patch(url, json={"heard_chars": 5})).status_code == 204
        await ask(client, session, "Wait")
        assert ai.model.reply_inputs[-1][2].text == "Hello [interrupted]"
        assert (await history(client, session))[1]["heard_chars"] == 5

    async def test_only_tutor_messages_can_be_cut(
        self, client: httpx.AsyncClient, session: str
    ) -> None:
        await ask(client, session, "Hi")
        mine = (await history(client, session))[0]["id"]
        url = f"/api/v1/sessions/{session}/messages/{mine}"
        assert (await client.patch(url, json={"heard_chars": 1})).status_code == 404

    async def test_recall_answers_from_the_conversation(
        self, client: httpx.AsyncClient, session: str, upload: Upload, ai: FakeAI
    ) -> None:
        await upload("rocks.txt", b"Volcanoes erupt")
        await ask(client, session, "Hi")
        ai.model.plan = TurnPlan(action="recall", search_query="", language="English")
        await ask(client, session, "What did we cover?")
        assert prompts.RECALL_TASK in ai.model.reply_inputs[-1][0].text
        assert said(ai) == ["Hi", "Hello there learner", "What did we cover?"]


class TestLongSession:
    @pytest.fixture
    def settings(self, settings: Settings) -> Settings:
        return settings.model_copy(update={"memory_max_tokens": 20, "memory_keep_messages": 2})

    async def test_the_older_part_becomes_a_summary(
        self, client: httpx.AsyncClient, session: str, upload: Upload, ai: FakeAI, jobs: FakeJobs
    ) -> None:
        # Unlike the messages, so that no answer is drafted from it at the same time.
        await upload("rocks.txt", b"Granite")
        jobs.is_down = True
        for number in range(3):
            await ask(client, session, f"Message number {number} about volcanoes")
        # No summary could be made, so nothing may be missing.
        assert len(ai.model.reply_inputs[-1]) == 1 + 5

        jobs.is_down = False
        ai.model.reply = "NOTES"
        await ask(client, session, "Message number 3 about volcanoes")
        summarized = ai.model.invoke_inputs[-1][-1].text
        assert "Learner: Message number 0" in summarized
        assert "Tutor: Hello there learner" in summarized
        assert "number 3" not in summarized

        await ask(client, session, "Message number 4 about volcanoes")
        remembered = said(ai)
        assert remembered[0] == "<summary>\nNOTES\n</summary>"
        assert "number 0" not in str(remembered)
        assert "NOTES" in str(ai.model.plan_inputs[-1])
        assert len(await history(client, session)) == 10  # the user still sees everything
        # The next summary builds on the one before.
        assert "NOTES" in ai.model.invoke_inputs[-1][1].text


class TestRetries:
    async def test_replace_the_reply(
        self, client: httpx.AsyncClient, session: str, upload: Upload, ai: FakeAI
    ) -> None:
        await upload("rocks.txt", b"Volcanoes erupt")
        message = str(uuid4())
        ai.model.error = RuntimeError("secret detail")
        events = await ask(client, session, "Hi", id=message)
        assert events[-1]["type"] == "error"
        assert "secret" not in str(events)
        assert (await history(client, session))[-1]["status"] == "failed"

        ai.model.error = None
        await ask(client, session, "Hi", id=message)
        assert contents(await history(client, session)) == ["Hi", "Hello there learner"]
        assert len(ai.model.reply_inputs[-1]) == 2

    async def test_only_the_newest_message_of_this_session(
        self, client: httpx.AsyncClient, space: str, session: str
    ) -> None:
        message = str(uuid4())
        await ask(client, session, "First", id=message)
        await ask(client, session, "Second")
        for target in (session, await create_session(client, space)):
            response = await client.post(
                f"/api/v1/sessions/{target}/messages", json={"id": message, "content": "Again"}
            )
            assert response.json()["error"]["code"] == "message_conflict"
        assert contents(await history(client, session))[0] == "First"


@pytest.mark.parametrize(
    "body",
    [
        {"content": ""},
        {"content": " \u200b\u0000 "},
        {"image": JPEG},
        {"content": "Hi", "id": "1"},
        {"content": "Hi", "image": {"media_type": "image/jpeg", "data": "%%"}},
        {"content": "Hi", "image": {**JPEG, "media_type": "image/png"}},
        {"content": "Hi", "model": "not-offered"},
    ],
)
async def test_bad_requests_fail_before_streaming(
    client: httpx.AsyncClient, session: str, body: dict[str, Any]
) -> None:
    response = await client.post(f"/api/v1/sessions/{session}/messages", json=body)
    assert response.status_code == 422
    assert "error" in response.json()
    assert await history(client, session) == []


class TestInterrupting:
    """Runs a real server: disconnecting is how the frontend interrupts the tutor."""

    @pytest.fixture
    async def browser(self, app: FastAPI) -> AsyncIterator[httpx.AsyncClient]:
        server = uvicorn.Server(uvicorn.Config(app, port=0, log_config=None))
        serving = asyncio.create_task(server.serve())
        while not server.started:  # noqa: ASYNC110 - uvicorn has no event for this
            await asyncio.sleep(0.01)
        port = server.servers[0].sockets[0].getsockname()[1]
        async with httpx.AsyncClient(base_url=f"http://localhost:{port}") as client:
            await sign_up(client)
            yield client
        server.should_exit = True
        await serving

    @asynccontextmanager
    async def long_reply(self, browser: httpx.AsyncClient, ai: FakeAI) -> AsyncIterator[str]:
        """Enter once the tutor has begun to speak. Leaving disconnects."""
        space = await create_space(browser)
        files = {"file": ("rocks.txt", b"Volcanoes erupt")}
        await browser.post(f"/api/v1/spaces/{space}/documents", files=files)
        session = await create_session(browser, space)
        ai.model.reply = "word " * 1000
        ai.model.token_delay = 0.05
        ai.model.stream_closed = asyncio.Event()
        url = f"/api/v1/sessions/{session}/messages"
        async with browser.stream("POST", url, json={"content": "Hi"}) as response:
            lines = response.aiter_lines()  # dropping this iterator would disconnect
            while "token" not in await anext(lines):
                pass
            yield session

    async def test_stops_the_model_and_keeps_what_was_said(
        self, browser: httpx.AsyncClient, ai: FakeAI
    ) -> None:
        async with self.long_reply(browser, ai) as session:
            pass
        ai.model.reply, ai.model.token_delay = "Sure", 0
        await ask(browser, session, "Wait")  # at once, as in a real conversation
        await asyncio.wait_for(ai.model.stream_closed.wait(), timeout=5)
        messages = await history(browser, session)
        statuses = [message["status"] for message in messages]
        assert statuses == ["complete", "interrupted", "complete", "complete"]
        assert messages[1]["content"].startswith("word")
        assert ai.model.reply_inputs[-1][2].text.endswith("[interrupted]")

    async def test_does_not_keep_a_harmful_part(
        self, browser: httpx.AsyncClient, ai: FakeAI
    ) -> None:
        async with self.long_reply(browser, ai) as session:
            ai.concerns = {"word": Concern.UNSAFE}
        while (await history(browser, session))[1]["status"] == "streaming":  # noqa: ASYNC110
            await asyncio.sleep(0.01)
        assert contents(await history(browser, session))[1] == prompts.DECLINED_REPLY

    async def test_a_second_message_has_to_wait(
        self, browser: httpx.AsyncClient, ai: FakeAI
    ) -> None:
        async with self.long_reply(browser, ai) as session:
            response = await browser.post(
                f"/api/v1/sessions/{session}/messages", json={"content": "Me too"}
            )
            assert response.json()["error"]["code"] == "session_busy"
