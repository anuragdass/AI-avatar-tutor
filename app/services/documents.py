import asyncio
import shutil
from collections.abc import Sequence
from pathlib import Path, PurePosixPath, PureWindowsPath
from uuid import UUID, uuid4

from fastapi import UploadFile
from sqlalchemy.exc import IntegrityError

from app.core.errors import (
    DocumentNotFoundError,
    EmptyFileError,
    SpaceNotFoundError,
    StorageFullError,
    UnsupportedFileError,
)
from app.db.documents import DocumentRepository
from app.db.models import DocumentChunk, DocumentRecord, Space
from app.guardrails.text import clean
from app.jobs.queue import JobQueue
from app.rag.files import EXTENSION_KINDS, file_extension


def _display_name(filename: str) -> str:
    """Drop any client-side folders and keep names to a sane length."""
    name = PurePosixPath(PureWindowsPath(clean(filename, ())).name).name
    stem, extension = name[: len(name) - len(file_extension(name))], file_extension(name)
    return stem[: 255 - len(extension)] + extension


class DocumentService:
    def __init__(
        self,
        *,
        repository: DocumentRepository,
        jobs: JobQueue,
        uploads_dir: Path,
        max_bytes_per_user: int,
    ) -> None:
        self._repository = repository
        self._jobs = jobs
        self._uploads_dir = uploads_dir
        self._max_bytes_per_user = max_bytes_per_user

    async def upload(self, space: Space, file: UploadFile) -> DocumentRecord:
        filename = _display_name(file.filename or "")
        extension = file_extension(filename)
        kind = EXTENSION_KINDS.get(extension)
        if kind is None:
            allowed = ", ".join(sorted(EXTENSION_KINDS))
            raise UnsupportedFileError(f"This file type is not supported. Use one of: {allowed}")
        if not file.size:
            raise EmptyFileError("The file is empty.")

        # The name on disk is ours, so an uploaded name can never choose a path.
        stored_name = f"{uuid4()}{extension}"
        path = self._uploads_dir / stored_name
        try:
            await asyncio.to_thread(self._save, file, path)
            record = await self._repository.add(
                DocumentRecord(
                    space_id=space.id,
                    filename=filename,
                    stored_name=stored_name,
                    kind=kind,
                    size_bytes=file.size,
                ),
                user_id=space.user_id,
                max_bytes=self._max_bytes_per_user,
            )
            if record is None:
                raise StorageFullError("Your storage is full. Delete some files first.")
        except BaseException as exc:
            path.unlink(missing_ok=True)
            if isinstance(exc, IntegrityError):
                raise SpaceNotFoundError("The space was deleted.") from exc
            raise
        await self._jobs.process_document(record.id)
        return record

    @staticmethod
    def _save(file: UploadFile, path: Path) -> None:
        with path.open("xb") as target:
            shutil.copyfileobj(file.file, target)

    async def list_in_space(self, space_id: UUID) -> Sequence[DocumentRecord]:
        return await self._repository.list_in_space(space_id)

    async def get(self, user_id: UUID, document_id: UUID) -> DocumentRecord:
        record = await self._repository.get_owned(document_id, user_id)
        if record is None:
            raise DocumentNotFoundError("The document does not exist.")
        return record

    async def list_passages(
        self, user_id: UUID, document_id: UUID, positions: Sequence[int]
    ) -> Sequence[DocumentChunk]:
        await self.get(user_id, document_id)
        return await self._repository.list_passages(document_id, positions)

    async def get_file(self, user_id: UUID, document_id: UUID) -> tuple[DocumentRecord, Path]:
        record = await self.get(user_id, document_id)
        path = self._uploads_dir / record.stored_name
        if not await asyncio.to_thread(path.is_file):
            raise DocumentNotFoundError("The file does not exist any more.")
        return record, path

    async def delete(self, user_id: UUID, document_id: UUID) -> None:
        record = await self.get(user_id, document_id)
        await self._repository.delete(document_id)
        self.delete_files([record.stored_name])

    def delete_files(self, stored_names: Sequence[str]) -> None:
        """Call after the records are gone. A scheduled job removes any that are missed."""
        for name in stored_names:
            (self._uploads_dir / name).unlink(missing_ok=True)
