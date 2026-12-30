from pathlib import Path

import httpx
import pytest
from fastapi import FastAPI

from app.auth.repository import AccountRepository
from app.core.config import Settings
from app.db.models import DocumentKind, DocumentRecord
from app.main import create_app
from tests.conftest import Upload
from tests.fakes import FakeAI
from tests.files import make_media, make_pdf

URL = "/api/v1/documents"


async def test_upload_is_processed_and_listed(client: httpx.AsyncClient, upload: Upload) -> None:
    document = await upload("notes.pdf", make_pdf(["Volcanoes erupt molten rock"]))
    assert document["status"] == "ready"
    assert document["kind"] == "text"
    assert document["chunk_count"] == 1
    assert document["summary"]
    assert (await client.get(URL)).json() == [document]


async def test_unsupported_type_is_rejected(client: httpx.AsyncClient) -> None:
    response = await client.post(URL, files={"file": ("run.exe", b"x")})
    assert response.status_code == 415
    assert response.json()["error"]["code"] == "unsupported_file_type"


async def test_empty_file_is_rejected(client: httpx.AsyncClient) -> None:
    response = await client.post(URL, files={"file": ("a.txt", b"")})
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
    app: FastAPI, client: httpx.AsyncClient, upload: Upload, settings: Settings
) -> None:
    document = await upload("a.txt", b"Volcanoes erupt molten rock")
    assert (await client.delete(f"{URL}/{document['id']}")).status_code == 204
    assert (await client.get(f"{URL}/{document['id']}")).status_code == 404
    assert (await client.delete(f"{URL}/{document['id']}")).status_code == 404
    assert list(settings.uploads_dir.iterdir()) == []
    chunks = app.state.services.documents._chunks
    assert not await chunks.search("Volcanoes", [document["id"]], limit=1, min_score=0)


async def test_unfinished_file_resumes_after_restart(
    settings: Settings, ai: FakeAI, database: None
) -> None:
    settings.uploads_dir.mkdir(parents=True)
    (settings.uploads_dir / "stored.txt").write_text("Volcanoes erupt")
    app = create_app(settings, ai.clients())
    async with app.router.lifespan_context(app):
        user = await AccountRepository(app.state.services.repository._sessions).add_user(
            "a@b.co", "x"
        )
        assert user
        await app.state.services.repository.add(
            DocumentRecord(
                id="1",
                user_id=user.id,
                filename="a.txt",
                stored_name="stored.txt",
                kind=DocumentKind.TEXT,
                size_bytes=1,
                status="processing",
            )
        )
    async with app.router.lifespan_context(app):
        await app.state.services.ingestion.wait_until_idle()
        assert (await app.state.services.repository.get_for_processing("1")).status == "ready"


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
        return settings.model_copy(update={"max_upload_mb": 1})

    async def test_large_upload_is_rejected(self, client: httpx.AsyncClient) -> None:
        response = await client.post(URL, files={"file": ("a.txt", b"x" * 1_100_000)})
        assert response.status_code == 413
