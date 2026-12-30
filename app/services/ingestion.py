"""Background processing that makes uploaded files searchable."""

import asyncio
import logging
from pathlib import Path

from langchain_core.documents import Document
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.core.errors import AppError, ContentExtractionError
from app.db.models import DocumentKind, DocumentRecord, DocumentStatus
from app.db.repository import DocumentRepository
from app.guardrails.text import SENSITIVE, clean, enclose
from app.rag.media_loader import MediaLoader
from app.rag.prompts import SUMMARY_PROMPT
from app.rag.text_loaders import TextFileLoader
from app.rag.vector_store import ChunkStore

logger = logging.getLogger(__name__)

_SUMMARY_INPUT_CHARS = 40_000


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
        workers: int,
    ) -> None:
        self._repository = repository
        self._chunks = chunks
        self._media_loader = media_loader
        self._splitter = splitter
        self._summary_model = summary_model
        self._uploads_dir = uploads_dir
        self._worker_count = workers
        self._queue: asyncio.Queue[str] = asyncio.Queue()
        self._workers: list[asyncio.Task[None]] = []

    async def start(self) -> None:
        """Start the workers and pick up files left over from a previous run."""
        for record in await self._repository.list_unfinished():
            self.enqueue(record.id)
        self._workers = [asyncio.create_task(self._work()) for _ in range(self._worker_count)]

    async def stop(self) -> None:
        for worker in self._workers:
            worker.cancel()
        await asyncio.gather(*self._workers, return_exceptions=True)

    def enqueue(self, document_id: str) -> None:
        self._queue.put_nowait(document_id)

    async def wait_until_idle(self) -> None:
        await self._queue.join()

    async def _work(self) -> None:
        while True:
            document_id = await self._queue.get()
            try:
                await self._process(document_id)
            except Exception:
                logger.exception("Could not record the result for document %s", document_id)
            finally:
                self._queue.task_done()

    async def _process(self, document_id: str) -> None:
        record = await self._repository.get_for_processing(document_id)
        if record is None:
            return
        await self._repository.update(document_id, status=DocumentStatus.PROCESSING)
        try:
            await self._chunks.delete(document_id)  # left over from an unfinished run
            chunks = await self._split(record)
            await self._chunks.add(document_id, chunks)
            summary = await self._summarize(chunks)
            still_exists = await self._repository.update(
                document_id,
                status=DocumentStatus.READY,
                summary=summary,
                chunk_count=len(chunks),
                error=None,
            )
            if not still_exists:  # deleted while it was being processed
                await self._chunks.delete(document_id)
        except Exception as exc:
            logger.exception("Processing failed for document %s", document_id)
            await self._chunks.delete(document_id)
            await self._repository.update(
                document_id, status=DocumentStatus.FAILED, error=_user_message(exc)
            )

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
        for chunk in chunks:
            chunk.metadata |= {"document_id": record.id, "filename": record.filename}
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
