import asyncio
import shutil
import uuid
from collections.abc import Sequence
from pathlib import Path, PurePosixPath, PureWindowsPath

from fastapi import UploadFile

from app.core.errors import DocumentNotFoundError, EmptyFileError, UnsupportedFileError
from app.db.models import DocumentRecord
from app.db.repository import DocumentRepository
from app.rag.files import EXTENSION_KINDS, file_extension
from app.rag.vector_store import ChunkStore
from app.services.ingestion import IngestionService


def _display_name(filename: str) -> str:
    """Drop any client-side folders and keep names to a sane length."""
    name = PurePosixPath(PureWindowsPath(filename).name).name
    stem, extension = name[: len(name) - len(file_extension(name))], file_extension(name)
    return stem[: 255 - len(extension)] + extension


class DocumentService:
    def __init__(
        self,
        *,
        repository: DocumentRepository,
        chunks: ChunkStore,
        ingestion: IngestionService,
        uploads_dir: Path,
    ) -> None:
        self._repository = repository
        self._chunks = chunks
        self._ingestion = ingestion
        self._uploads_dir = uploads_dir

    async def upload(self, user_id: str, file: UploadFile) -> DocumentRecord:
        filename = _display_name(file.filename or "")
        extension = file_extension(filename)
        kind = EXTENSION_KINDS.get(extension)
        if kind is None:
            allowed = ", ".join(sorted(EXTENSION_KINDS))
            raise UnsupportedFileError(f"This file type is not supported. Use one of: {allowed}")
        if not file.size:
            raise EmptyFileError("The file is empty.")

        # The name on disk is ours, so an uploaded name can never choose a path.
        stored_name = f"{uuid.uuid4()}{extension}"
        path = self._uploads_dir / stored_name
        try:
            await asyncio.to_thread(self._save, file, path)
            record = await self._repository.add(
                DocumentRecord(
                    user_id=user_id,
                    filename=filename,
                    stored_name=stored_name,
                    kind=kind,
                    size_bytes=file.size,
                )
            )
        except BaseException:
            path.unlink(missing_ok=True)
            raise
        self._ingestion.enqueue(record.id)
        return record

    @staticmethod
    def _save(file: UploadFile, path: Path) -> None:
        with path.open("xb") as target:
            shutil.copyfileobj(file.file, target)

    async def list_all(self, user_id: str) -> Sequence[DocumentRecord]:
        return await self._repository.list_owned(user_id)

    async def get(self, user_id: str, document_id: str) -> DocumentRecord:
        record = await self._repository.get_owned(document_id, user_id)
        if record is None:
            raise DocumentNotFoundError("The document does not exist.")
        return record

    async def delete(self, user_id: str, document_id: str) -> None:
        record = await self.get(user_id, document_id)
        # The record goes first: a running worker checks it before keeping chunks.
        await self._repository.delete(document_id)
        await self._chunks.delete(document_id)
        (self._uploads_dir / record.stored_name).unlink(missing_ok=True)
