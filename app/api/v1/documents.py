from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Query, UploadFile, status
from fastapi.responses import FileResponse

from app.api.v1.spaces import OwnedSpace
from app.dependencies import CurrentUser, ServicesDep
from app.rag.files import VIEWABLE_TYPES, file_extension
from app.schemas.documents import DocumentRead, PassageRead

router = APIRouter(tags=["documents"])

Position = Annotated[int, Query(ge=0, lt=2**31)]


@router.post("/spaces/{space_id}/documents", status_code=status.HTTP_202_ACCEPTED)
async def upload_document(
    file: UploadFile, space: OwnedSpace, user: CurrentUser, services: ServicesDep
) -> DocumentRead:
    """Store a file and process it in the background. Poll it until `ready` or `failed`."""
    services.limits.count_upload(user.id)
    return DocumentRead.model_validate(await services.documents.upload(space, file))


@router.get("/spaces/{space_id}/documents")
async def list_documents(space: OwnedSpace, services: ServicesDep) -> list[DocumentRead]:
    return [
        DocumentRead.model_validate(record)
        for record in await services.documents.list_in_space(space.id)
    ]


@router.get("/documents/{document_id}")
async def get_document(document_id: UUID, user: CurrentUser, services: ServicesDep) -> DocumentRead:
    return DocumentRead.model_validate(await services.documents.get(user.id, document_id))


@router.get("/documents/{document_id}/passages")
async def list_passages(
    document_id: UUID,
    position: Annotated[list[Position], Query(min_length=1, max_length=50)],
    user: CurrentUser,
    services: ServicesDep,
) -> list[PassageRead]:
    """The text behind a source. Pass its `passages` as `position`."""
    found = await services.documents.list_passages(user.id, document_id, position)
    return [PassageRead.model_validate(passage) for passage in found]


@router.get("/documents/{document_id}/file", response_class=FileResponse)
async def get_file(document_id: UUID, user: CurrentUser, services: ServicesDep) -> FileResponse:
    """The original file. Browsers can show PDFs, text and recordings, and download the rest."""
    record, path = await services.documents.get_file(user.id, document_id)
    media_type = VIEWABLE_TYPES.get(file_extension(record.stored_name))
    return FileResponse(
        path,
        media_type=media_type or "application/octet-stream",
        filename=record.filename,
        content_disposition_type="inline" if media_type else "attachment",
        headers={"X-Content-Type-Options": "nosniff", "Cache-Control": "private, no-cache"},
    )


@router.delete("/documents/{document_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_document(document_id: UUID, user: CurrentUser, services: ServicesDep) -> None:
    """The tutor can no longer look it up. What was already said about it stays in the sessions."""
    await services.documents.delete(user.id, document_id)
