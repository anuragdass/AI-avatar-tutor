from datetime import datetime
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field

from app.db.models import MessageRole, MessageStatus
from app.schemas.text import Name


class StudySessionCreate(BaseModel):
    title: Name | None = Field(default=None, description="Defaults to the first message")


class StudySessionRename(BaseModel):
    title: Name


class StudySessionRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    space_id: UUID
    title: str | None = Field(description="Null until the user has said something")
    created_at: datetime
    last_active_at: datetime


class SourceRead(BaseModel):
    document_id: UUID = Field(description="The document may have been deleted since")
    filename: str
    location: str | None = Field(description="For example 'page 4', 'slide 2' or '12:30'")
    passages: list[int] = Field(
        default=[], description="Positions of the text that was used. Read it from the document"
    )


class MessageRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    position: int = Field(description="Pass the lowest one as `before` to get older messages")
    role: MessageRole
    content: str
    status: MessageStatus
    heard_chars: int | None = Field(description="Set when the user cut this message off")
    sources: list[SourceRead]
    created_at: datetime


class MessageHeard(BaseModel):
    heard_chars: int = Field(
        ge=0, le=1_000_000, description="How many characters of the message were spoken"
    )
