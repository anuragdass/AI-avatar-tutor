from fastapi import APIRouter, UploadFile, status

from app.dependencies import CurrentUser, ServicesDep
from app.schemas.documents import DocumentRead

router = APIRouter(prefix="/documents", tags=["documents"])


@router.post("", status_code=status.HTTP_202_ACCEPTED)
async def upload_document(
    file: UploadFile, user: CurrentUser, services: ServicesDep
) -> DocumentRead:
    """Store a file and process it in the background. Poll it until `ready` or `failed`."""
    services.limits.count_upload(user.id)
    return DocumentRead.model_validate(await services.documents.upload(user.id, file))


@router.get("")
async def list_documents(user: CurrentUser, services: ServicesDep) -> list[DocumentRead]:
    return [
        DocumentRead.model_validate(record) for record in await services.documents.list_all(user.id)
    ]


@router.get("/{document_id}")
async def get_document(document_id: str, user: CurrentUser, services: ServicesDep) -> DocumentRead:
    return DocumentRead.model_validate(await services.documents.get(user.id, document_id))


@router.delete("/{document_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_document(document_id: str, user: CurrentUser, services: ServicesDep) -> None:
    await services.documents.delete(user.id, document_id)
