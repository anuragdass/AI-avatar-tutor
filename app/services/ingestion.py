"""Background processing that makes uploaded files searchable."""

import asyncio
import logging
import time
from datetime import timedelta
from pathlib import Path
from uuid import UUID

from langchain_core.documents import Document
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.core.errors import AppError, ContentExtractionError
from app.db.documents import DocumentRepository
from app.db.models import DocumentKind, DocumentRecord, DocumentStatus, utc_now
from app.guardrails.text import SENSITIVE, clean, enclose
from app.jobs.queue import DOCUMENT_TIME_LIMIT, JobQueue
from app.rag.media_loader import MediaLoader
from app.rag.prompts import SUMMARY_PROMPT
from app.rag.text_loaders import TextFileLoader
from app.rag.vector_store import ChunkStore

logger = logging.getLogger(__name__)

_SUMMARY_INPUT_CHARS = 40_000
_TIMEOUT_SECONDS = DOCUMENT_TIME_LIMIT - 5 * 60  # leaves time to record the failure
_MAX_ATTEMPTS = 3
_KEEP_ALIVE_SECONDS = 20
_ABANDONED_AFTER = timedelta(minutes=2)
_UNUSED_AFTER = timedelta(hours=1)  # an upload is saved before its record
_WAITING_TOO_LONG = timedelta(minutes=10)


def _sample(chunks: list[Document], limit: int) -> str:
    """Take evenly spaced chunks so a summary covers the whole file."""
    total = sum(len(chunk.page_content) for chunk in chunks)
    step = max(1, -(-total // limit))
    return "\n\n".join(chunk.page_content for chunk in chunks[::step])


class IngestionService:
    def __init__(
        self,
        *,
        repository: DocumentRepository,
        chunks: ChunkStore,
        media_loader: MediaLoader,
        splitter: RecursiveCharacterTextSplitter,
        summary_model: BaseChatModel,
        uploads_dir: Path,
        jobs: JobQueue,
        embedding_model: str,
    ) -> None:
        self._repository = repository
        self._chunks = chunks
        self._media_loader = media_loader
        self._splitter = splitter
        self._summary_model = summary_model
        self._uploads_dir = uploads_dir
        self._jobs = jobs
        self._embedding_model = embedding_model

    async def process(self, document_id: UUID) -> None:
        """Safe to call twice for one document: the second call does nothing."""
        record = await self._repository.claim(
            document_id, abandoned_before=utc_now() - _ABANDONED_AFTER
        )
        if record is None:
            return
        keep_alive = asyncio.create_task(self._keep_alive(document_id))
        try:
            if record.attempts > _MAX_ATTEMPTS:  # it keeps taking its worker down with it
                raise ContentExtractionError("This file could not be processed.")
            async with asyncio.timeout(_TIMEOUT_SECONDS):
                await self._make_searchable(record)
        except Exception as exc:
            logger.exception("Processing failed for document %s", document_id)
            await self._repository.update(
                document_id, status=DocumentStatus.FAILED, error=_user_message(exc)
            )
        finally:
            keep_alive.cancel()
            await asyncio.gather(keep_alive, return_exceptions=True)

    async def recover(self) -> None:
        """Queue documents whose job was lost, for example when a worker was killed.

        Also those made searchable with another embedding model than the one in use now.
        """
        for document_id in await self._repository.reset_outdated(self._embedding_model):
            await self._jobs.process_document(document_id)
        now = utc_now()
        for document_id in await self._repository.list_stuck(
            waiting_since=now - _WAITING_TOO_LONG, abandoned_before=now - _ABANDONED_AFTER
        ):
            await self._jobs.process_document(document_id)

    async def delete_unused_files(self) -> None:
        """Remove files whose document is gone, for example when a deletion was cut short."""
        before = time.time() - _UNUSED_AFTER.total_seconds()
        # Read the folder first, so a file saved after this is never taken for an unused one.
        files = await asyncio.to_thread(lambda: list(self._uploads_dir.iterdir()))
        in_use = await self._repository.list_stored_names()

        def delete() -> None:
            for file in files:
                if file.name not in in_use and file.stat().st_mtime < before:
                    file.unlink(missing_ok=True)

        await asyncio.to_thread(delete)

    async def _keep_alive(self, document_id: UUID) -> None:
        while True:
            await asyncio.sleep(_KEEP_ALIVE_SECONDS)
            await self._repository.touch(document_id)

    async def _make_searchable(self, record: DocumentRecord) -> None:
        chunks = await self._split(record)
        await self._chunks.publish(record.id, chunks, await self._summarize(chunks))

    async def _split(self, record: DocumentRecord) -> list[Document]:
        path = self._uploads_dir / record.stored_name
        if record.kind == DocumentKind.TEXT:
            sections = await asyncio.to_thread(TextFileLoader(path).load)
        else:
            sections = await self._media_loader.load(path)
        for section in sections:
            section.page_content = clean(section.page_content, SENSITIVE)
        chunks = await asyncio.to_thread(self._splitter.split_documents, sections)
        if not chunks:
            raise ContentExtractionError(
                "No readable text or speech was found. Scanned pages are not supported."
            )
        return chunks

    async def _summarize(self, chunks: list[Document]) -> str:
        material = enclose("material", _sample(chunks, _SUMMARY_INPUT_CHARS))
        reply = await self._summary_model.ainvoke(
            [SystemMessage(SUMMARY_PROMPT), HumanMessage(material)]
        )
        return reply.text


def _user_message(exc: Exception) -> str:
    # Media work runs in a TaskGroup, which wraps failures.
    while isinstance(exc, ExceptionGroup):
        exc = exc.exceptions[0]
    if isinstance(exc, AppError):
        return exc.message
    return "The file could not be processed. Please try uploading it again."
