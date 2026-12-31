import asyncio
import os
from datetime import timedelta
from pathlib import Path
from typing import Any
from unittest.mock import patch
from uuid import UUID

import httpx
import pytest
from sqlalchemy import Engine

from app.core.config import Settings
from app.db.models import utc_now
from app.dependencies import WorkerServices
from tests.conftest import Upload, count_rows
from tests.fakes import FakeAI, FakeJobs
from tests.files import make_media, make_pdf

URL = "/api/v1/documents"


def upload_url(space: str) -> str:
    return f"/api/v1/spaces/{space}/documents"


async def test_upload_is_processed_and_listed(
    client: httpx.AsyncClient, space: str, upload: Upload
) -> None:
    document = await upload("notes.pdf", make_pdf(["Volcanoes erupt molten rock"]))
    assert document["status"] == "ready"
    assert document["kind"] == "text"
    assert document["chunk_count"] == 1
    assert document["summary"]
    listed = await client.get(upload_url(space))
    assert listed.json() == [document]


async def test_unsupported_type_is_rejected(client: httpx.AsyncClient, space: str) -> None:
    response = await client.post(upload_url(space), files={"file": ("run.exe", b"x")})
    assert response.status_code == 415
    assert response.json()["error"]["code"] == "unsupported_file_type"


async def test_empty_file_is_rejected(client: httpx.AsyncClient, space: str) -> None:
    response = await client.post(upload_url(space), files={"file": ("a.txt", b"")})
    assert response.json()["error"]["code"] == "empty_file"


async def test_uploaded_name_cannot_choose_a_path(upload: Upload, settings: Settings) -> None:
    document = await upload("../../evil.txt", b"Volcanoes erupt")
    assert document["filename"] == "evil.txt"
    assert len(list(settings.uploads_dir.iterdir())) == 1


async def test_file_without_text_fails_clearly(upload: Upload) -> None:
    document = await upload("scan.pdf", make_pdf([""]))
    assert document["status"] == "failed"
    assert "No readable text" in document["error"]


async def test_provider_failure_is_not_leaked(upload: Upload, ai: FakeAI) -> None:
    ai.model.error = RuntimeError("secret detail")
    document = await upload("a.txt", b"Volcanoes erupt")
    assert document["status"] == "failed"
    assert "secret" not in document["error"]


async def test_delete_removes_everything(
    client: httpx.AsyncClient, upload: Upload, settings: Settings, database: Engine
) -> None:
    document = await upload("a.txt", b"Volcanoes erupt molten rock")
    assert (await client.delete(f"{URL}/{document['id']}")).status_code == 204
    assert (await client.get(f"{URL}/{document['id']}")).status_code == 404
    assert (await client.delete(f"{URL}/{document['id']}")).status_code == 404
    assert list(settings.uploads_dir.iterdir()) == []
    assert count_rows(database, "document_chunks") == 0


async def test_unused_files_are_removed(
    upload: Upload, settings: Settings, worker: WorkerServices
) -> None:
    """A stopped server can leave a file without a document."""
    await upload("a.txt", b"Volcanoes erupt")
    [kept] = settings.uploads_dir.iterdir()
    old, new = settings.uploads_dir / "old.txt", settings.uploads_dir / "new.txt"
    for path in (old, new):
        path.touch()
    for path in (kept, old):
        os.utime(path, (0, 0))
    await worker.ingestion.delete_unused_files()
    # The new one may be an upload that is still being saved.
    assert set(settings.uploads_dir.iterdir()) == {kept, new}


async def test_a_document_deleted_while_processing_leaves_nothing(
    client: httpx.AsyncClient, upload: Upload, database: Engine, jobs: FakeJobs
) -> None:
    jobs.is_down = True
    document = await upload("a.txt", b"Volcanoes erupt")
    ingestion = jobs.worker.ingestion
    summarize = ingestion._summarize

    async def delete_first(chunks: Any) -> str:
        await client.delete(f"{URL}/{document['id']}")
        return await summarize(chunks)

    with patch.object(ingestion, "_summarize", delete_first):
        await ingestion.process(UUID(document["id"]))
    assert count_rows(database, "document_chunks") == 0


async def test_another_embedding_model_processes_files_again(
    client: httpx.AsyncClient, upload: Upload, worker: WorkerServices, database: Engine
) -> None:
    document = await upload("a.txt", b"Volcanoes erupt")
    await worker.ingestion._repository.update(UUID(document["id"]), embedding_model="other")
    with patch.object(worker.ingestion, "process") as process:
        await worker.ingestion.recover()
    assert process.call_count == 1
    waiting = (await client.get(f"{URL}/{document['id']}")).json()
    assert waiting["status"] == "pending"
    await worker.ingestion.process(UUID(document["id"]))
    with patch.object(worker.ingestion, "process") as process:
        await worker.ingestion.recover()
    assert process.call_count == 0
    assert count_rows(database, "document_chunks") == 1


class TestRecovery:
    @pytest.fixture
    async def document(
        self, client: httpx.AsyncClient, space: str, jobs: FakeJobs
    ) -> dict[str, Any]:
        """Uploaded while the queue was down."""
        jobs.is_down = True
        files = {"file": ("a.txt", b"Volcanoes erupt")}
        document: dict[str, Any] = (await client.post(upload_url(space), files=files)).json()
        jobs.is_down = False
        return document

    async def status_after_recovery(
        self, client: httpx.AsyncClient, worker: WorkerServices, document_id: str, **values: Any
    ) -> str:
        await worker.ingestion._repository.update(UUID(document_id), **values)
        await worker.ingestion.recover()
        return str((await client.get(f"{URL}/{document_id}")).json()["status"])

    @pytest.mark.parametrize(
        ("status", "minutes_ago", "attempts", "expected"),
        [
            ("pending", 11, 0, "ready"),  # its job was never queued
            ("pending", 1, 0, "pending"),  # still in the queue
            ("processing", 3, 1, "ready"),  # its worker was killed
            ("processing", 1, 1, "processing"),  # its worker is still busy
            ("processing", 3, 3, "failed"),  # it kills every worker
        ],
    )
    async def test_lost_jobs(
        self,
        client: httpx.AsyncClient,
        worker: WorkerServices,
        document: dict[str, Any],
        status: str,
        minutes_ago: int,
        attempts: int,
        expected: str,
    ) -> None:
        updated_at = utc_now() - timedelta(minutes=minutes_ago)
        values = {"status": status, "attempts": attempts, "updated_at": updated_at}
        assert (
            await self.status_after_recovery(client, worker, document["id"], **values) == expected
        )

    async def test_two_jobs_for_one_file_do_the_work_once(
        self, worker: WorkerServices, document: dict[str, Any], ai: FakeAI
    ) -> None:
        with patch.object(worker.ingestion, "_make_searchable") as work:
            await asyncio.gather(
                *(worker.ingestion.process(UUID(document["id"])) for _ in range(5))
            )
        assert work.call_count == 1


async def test_audio_is_transcribed(upload: Upload, ai: FakeAI, tmp_path: Path) -> None:
    clip = await make_media(tmp_path / "a.mp3", "sine=duration=2")
    document = await upload("talk.mp3", clip)
    assert (document["status"], document["kind"]) == ("ready", "audio")
    assert len(ai.transcribed) == 1
    assert ai.transcribed[0]


async def test_video_uses_speech_and_screen(upload: Upload, ai: FakeAI, tmp_path: Path) -> None:
    clip = await make_media(
        tmp_path / "a.mp4", "testsrc=duration=2:size=320x240", "sine=duration=2"
    )
    document = await upload("lesson.mp4", clip)
    assert document["status"] == "ready"
    assert document["chunk_count"] == 2


async def test_silent_video_without_teaching_content_fails(
    upload: Upload, ai: FakeAI, tmp_path: Path
) -> None:
    ai.model.reply = "NONE"
    clip = await make_media(tmp_path / "a.mp4", "testsrc=duration=1:size=320x240")
    assert (await upload("a.mp4", clip))["status"] == "failed"


async def test_playlist_posing_as_audio_is_refused(upload: Upload, ai: FakeAI) -> None:
    playlist = b"#EXTM3U\n#EXT-X-TARGETDURATION:1\n#EXTINF:1,\nfile:///etc/passwd\n#EXT-X-ENDLIST\n"
    assert (await upload("a.mp3", playlist))["status"] == "failed"
    assert ai.transcribed == []


class TestSmallLimit:
    @pytest.fixture
    def settings(self, settings: Settings) -> Settings:
        return settings.model_copy(update={"max_upload_mb": 1, "max_storage_mb_per_user": 1})

    async def test_large_upload_is_rejected(self, client: httpx.AsyncClient, space: str) -> None:
        response = await client.post(upload_url(space), files={"file": ("a.txt", b"x" * 1_100_000)})
        assert response.status_code == 413

    async def test_full_storage(
        self, client: httpx.AsyncClient, space: str, settings: Settings
    ) -> None:
        async def upload() -> httpx.Response:
            files = {"file": ("a.txt", b"rock " * 120_000)}
            return await client.post(upload_url(space), files=files)

        # At the same time, so that neither may miss the other.
        responses = await asyncio.gather(upload(), upload())
        assert sorted(response.status_code for response in responses) == [202, 413]
        assert len(list(settings.uploads_dir.iterdir())) == 1
