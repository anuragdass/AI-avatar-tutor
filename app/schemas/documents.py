from datetime import datetime
from uuid import UUID

from pydantic import BaseModel, ConfigDict

from app.db.models import DocumentKind, DocumentStatus


class DocumentRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    space_id: UUID
    filename: str
    kind: DocumentKind
    size_bytes: int
    status: DocumentStatus
    error: str | None
    summary: str | None
    chunk_count: int
    created_at: datetime
    updated_at: datetime
