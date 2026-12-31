from uuid import UUID

from fastapi import APIRouter, UploadFile, status

from app.api.v1.spaces import OwnedSpace
from app.dependencies import CurrentUser, ServicesDep
from app.schemas.documents import DocumentRead

router = APIRouter(tags=["documents"])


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


@router.delete("/documents/{document_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_document(document_id: UUID, user: CurrentUser, services: ServicesDep) -> None:
    """The tutor can no longer look it up. What was already said about it stays in the sessions."""
    await services.documents.delete(user.id, document_id)
