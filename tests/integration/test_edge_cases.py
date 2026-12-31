"""What happens at the limits, at the same time, and when something disappears or breaks."""

import asyncio
from typing import Any
from unittest.mock import patch
from uuid import UUID, uuid4

import httpx
import pytest
from fastapi import FastAPI
from langchain_core.exceptions import OutputParserException
from redis.asyncio import Redis
from sqlalchemy import Engine, text

from app.core.config import Settings
from app.core.locks import RedisLocks
from app.rag import prompts
from app.services.chat import TurnPlan
from tests.conftest import Upload, ask, count_rows, create_session, said, spoken_text
from tests.fakes import FakeAI, FakeJobs, WordEmbeddings

ANSWER = TurnPlan(action="answer", search_query="", language="English")


async def messages(client: httpx.AsyncClient, session: str) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = (await client.get(f"/api/v1/sessions/{session}/messages")).json()
    return result


class TestSomethingDisappears:
    async def test_session_deleted_while_the_tutor_speaks(
        self, client: httpx.AsyncClient, session: str, upload: Upload, ai: FakeAI, database: Engine
    ) -> None:
        await upload("rocks.txt", b"Granite")
        ai.model.reply, ai.model.token_delay = "word " * 20, 0.02
        reply = asyncio.create_task(ask(client, session, "Hi"))
        while not ai.model.reply_inputs:  # noqa: ASYNC110
            await asyncio.sleep(0.01)
        assert (await client.delete(f"/api/v1/sessions/{session}")).status_code == 204
        assert (await reply)[-1]["type"] == "done"
        assert count_rows(database, "messages") == 0

    async def test_space_deleted_while_a_file_is_uploaded(
        self, app: FastAPI, client: httpx.AsyncClient, space: str, settings: Settings
    ) -> None:
        documents = app.state.services.documents
        save = documents._save

        def delete_space_first(*args: Any) -> None:
            save(*args)
            with patch.object(documents, "_save", save):
                url = f"/api/v1/spaces/{space}"
                asyncio.run_coroutine_threadsafe(client.delete(url), loop).result(timeout=5)

        loop = asyncio.get_running_loop()
        with patch.object(documents, "_save", delete_space_first):
            response = await client.post(
                f"/api/v1/spaces/{space}/documents", files={"file": ("a.txt", b"text")}
            )
        assert response.status_code == 404
        assert response.json()["error"]["code"] == "space_not_found"
        assert list(settings.uploads_dir.iterdir()) == []

    async def test_file_already_gone_from_disk(
        self, client: httpx.AsyncClient, upload: Upload, settings: Settings
    ) -> None:
        document = await upload("rocks.txt", b"Granite")
        for path in settings.uploads_dir.iterdir():
            path.unlink()
        assert (await client.delete(f"/api/v1/documents/{document['id']}")).status_code == 204

    async def test_session_deleted_before_its_summary(self, jobs: FakeJobs, app: FastAPI) -> None:
        async with app.router.lifespan_context(app):
            await jobs.worker.summarizer.summarize(uuid4())  # does nothing


class TestSomethingBreaks:
    async def test_server_stopped_in_the_middle_of_a_reply(
        self, client: httpx.AsyncClient, session: str, upload: Upload, ai: FakeAI, database: Engine
    ) -> None:
        await upload("rocks.txt", b"Granite")
        await ask(client, session, "First")
        with database.begin() as connection:
            query = (
                "UPDATE messages SET status = 'streaming', content = '' WHERE role = 'assistant'"
            )
            connection.execute(text(query))
        await ask(client, session, "Second")
        assert [m["status"] for m in await messages(client, session)] == [
            "complete",
            "failed",
            "complete",
            "complete",
        ]
        assert said(ai) == ["First", "Second"]

    async def test_search_is_down(
        self, client: httpx.AsyncClient, session: str, upload: Upload, ai: FakeAI
    ) -> None:
        await upload("rocks.txt", b"Volcanoes erupt")
        ai.model.plan = ANSWER
        with patch.object(WordEmbeddings, "embed_query", side_effect=OSError("secret detail")):
            events = await ask(client, session, "Volcanoes?")
        assert events[-1]["code"] == "chat_failed"
        assert "secret" not in str(events)

    async def test_an_unusable_plan_leads_to_an_answer_from_the_files(
        self, client: httpx.AsyncClient, session: str, upload: Upload, ai: FakeAI
    ) -> None:
        """Small models sometimes return incomplete JSON."""
        await upload("rocks.txt", b"Volcanoes erupt")
        ai.model.plan_error = OutputParserException("incomplete")
        events = await ask(client, session, "Volcanoes?")
        assert [events[1]["type"], events[-1]["type"]] == ["sources", "done"]
        assert spoken_text(await ask(client, session, "Football?")) == prompts.NOT_COVERED_REPLY

    async def test_redis_is_down(
        self, app: FastAPI, client: httpx.AsyncClient, session: str
    ) -> None:
        unreachable = RedisLocks(Redis.from_url("redis://localhost:1"))
        with patch.object(app.state.services.chat, "_locks", unreachable):
            response = await client.post(
                f"/api/v1/sessions/{session}/messages", json={"content": "Hi"}
            )
        assert response.status_code == 503
        assert response.json()["error"]["code"] == "locks_unavailable"
        assert await messages(client, session) == []

    async def test_an_empty_summary_loses_nothing(
        self,
        app: FastAPI,
        client: httpx.AsyncClient,
        session: str,
        upload: Upload,
        ai: FakeAI,
        jobs: FakeJobs,
    ) -> None:
        await upload("rocks.txt", b"Granite")
        for reader in (app.state.services.chat._memory, jobs.worker.summarizer._reader):
            reader._max_tokens, reader._keep_messages = 1, 1
        ai.model.reply = "  "
        for number in range(3):
            await ask(client, session, f"Number {number}")
        await ask(client, session, "Last")
        assert "Number 0" in str(said(ai))


class TestAtTheSameTime:
    async def test_two_messages_are_answered_one_after_the_other(
        self, client: httpx.AsyncClient, session: str, upload: Upload
    ) -> None:
        await upload("rocks.txt", b"Granite")
        await asyncio.gather(*(ask(client, session, f"Question {n}") for n in range(3)))
        roles = [m["role"] for m in await messages(client, session)]
        assert roles == ["user", "assistant"] * 3

    async def test_two_sessions_do_not_wait_for_each_other(
        self, client: httpx.AsyncClient, space: str, session: str, upload: Upload, ai: FakeAI
    ) -> None:
        await upload("rocks.txt", b"Granite")
        other = await create_session(client, space)
        ai.model.reply, ai.model.token_delay = "word " * 20, 0.02
        slow = asyncio.create_task(ask(client, session, "Hi"))
        while not ai.model.reply_inputs:  # noqa: ASYNC110
            await asyncio.sleep(0.01)
        ai.model.token_delay = 0
        ai.model.reply = "Sure"
        assert spoken_text(await ask(client, other, "Hi")) == "Sure"
        assert not slow.done()
        await slow

    async def test_the_same_message_sent_twice(
        self, client: httpx.AsyncClient, session: str, upload: Upload
    ) -> None:
        await upload("rocks.txt", b"Granite")
        message = str(uuid4())
        await asyncio.gather(*(ask(client, session, "Hi", id=message) for _ in range(2)))
        assert len(await messages(client, session)) == 2

    async def test_two_openings(
        self, client: httpx.AsyncClient, session: str, upload: Upload
    ) -> None:
        await upload("rocks.txt", b"Granite")
        await asyncio.gather(ask(client, session), ask(client, session))
        assert len(await messages(client, session)) == 1


class TestUnusualInput:
    @pytest.mark.parametrize(
        "question",
        [
            "ज्वालामुखी क्या है?",
            "火山是什么",
            "🌋🌋🌋",
            "'; DROP TABLE users; --",
            "ix_document_chunks_content_bm25:volcanoes",
            'a & b | !c <-> (d) :* \\ "unclosed',
            "!!! ??? ...",
            "volcanoes " * 799,
        ],
    )
    async def test_any_question_gets_an_answer(
        self, client: httpx.AsyncClient, session: str, upload: Upload, ai: FakeAI, question: str
    ) -> None:
        await upload("rocks.txt", b"Volcanoes erupt molten rock")
        ai.model.plan = ANSWER
        assert (await ask(client, session, question))[-1]["type"] == "done"
        assert (await messages(client, session))[0]["content"] == question.strip()

    async def test_keywords_in_other_alphabets(
        self, client: httpx.AsyncClient, session: str, upload: Upload, ai: FakeAI
    ) -> None:
        await upload("hindi.txt", "ज्वालामुखी से लावा निकलता है".encode())
        ai.model.plan = ANSWER
        assert (await ask(client, session, "ज्वालामुखी"))[1]["type"] == "sources"

    @pytest.mark.parametrize("before", ["-1", "0", "9223372036854775808", "x"])
    async def test_strange_pages(
        self, client: httpx.AsyncClient, session: str, before: str
    ) -> None:
        await ask(client, session, "Hi")
        url = f"/api/v1/sessions/{session}/messages?before={before}"
        assert (await client.get(url)).status_code in (200, 422)

    @pytest.mark.parametrize(
        ("heard", "remembered"),
        [
            (0, None),
            (5, "Hello [interrupted]"),
            (19, "Hello there learner"),
            (9999, "Hello there learner"),
        ],
    )
    async def test_how_much_was_heard(
        self,
        client: httpx.AsyncClient,
        session: str,
        upload: Upload,
        ai: FakeAI,
        heard: int,
        remembered: str | None,
    ) -> None:
        await upload("rocks.txt", b"Granite")
        reply = (await ask(client, session, "Explain"))[0]["message_id"]
        url = f"/api/v1/sessions/{session}/messages/{reply}"
        await client.patch(url, json={"heard_chars": heard})
        await ask(client, session, "Next")
        expected = ["Explain", *([remembered] if remembered else []), "Next"]
        assert said(ai) == expected

    @pytest.mark.parametrize("heard", [-1, 1_000_001, "x", None])
    async def test_impossible_amounts_heard(
        self, client: httpx.AsyncClient, session: str, heard: object
    ) -> None:
        url = f"/api/v1/sessions/{session}/messages/{uuid4()}"
        assert (await client.patch(url, json={"heard_chars": heard})).status_code == 422

    async def test_files_with_the_same_name(
        self, client: httpx.AsyncClient, session: str, upload: Upload, ai: FakeAI
    ) -> None:
        first = await upload("notes.txt", b"Volcanoes erupt lava")
        second = await upload("notes.txt", b"Glaciers carve valleys")
        assert first["id"] != second["id"]
        ai.model.plan = ANSWER
        events = await ask(client, session, "Glaciers carve valleys?")
        assert [s["document_id"] for s in events[1]["sources"]] == [second["id"]]

    @pytest.mark.parametrize("name", ["\x00.txt", "a\x00b.txt", "ñ🌋.txt", "x" * 400 + ".txt"])
    async def test_strange_file_names(self, upload: Upload, name: str) -> None:
        document = await upload(name, b"Granite")
        assert document["status"] == "ready"
        assert len(document["filename"]) <= 255

    async def test_answers_from_what_is_ready(
        self, client: httpx.AsyncClient, session: str, upload: Upload, ai: FakeAI, jobs: FakeJobs
    ) -> None:
        await upload("rocks.txt", b"Volcanoes erupt")
        jobs.is_down = True
        await upload("later.txt", b"Volcanoes sleep")
        ai.model.plan = ANSWER
        events = await ask(client, session, "Volcanoes?")
        assert [s["filename"] for s in events[1]["sources"]] == ["rocks.txt"]
        assert "later.txt" not in str(ai.model.plan_inputs)

    async def test_storage_can_be_filled_exactly(
        self, app: FastAPI, client: httpx.AsyncClient, space: str
    ) -> None:
        app.state.services.documents._max_bytes_per_user = 10
        url = f"/api/v1/spaces/{space}/documents"
        sizes = [(10, 202), (1, 413)]
        for size, status in sizes:
            response = await client.post(url, files={"file": ("a.txt", b"x" * size)})
            assert response.status_code == status

    async def test_unknown_ids(self, client: httpx.AsyncClient) -> None:
        for path in ("spaces", "documents", "sessions"):
            assert (await client.get(f"/api/v1/{path}/{uuid4()}")).status_code == 404
            assert (await client.get(f"/api/v1/{path}/not-an-id")).status_code == 422


async def test_two_summaries_at_once_are_not_mixed(
    app: FastAPI, client: httpx.AsyncClient, session: str
) -> None:
    repository = app.state.services.sessions._repository
    record = await repository.get(UUID(session))
    await repository.save_summary(record, "first", through=2)
    await repository.save_summary(record, "second", through=1)  # started from the same state
    saved = await repository.get(UUID(session))
    assert (saved.summary, saved.summarized_through) == ("first", 2)
