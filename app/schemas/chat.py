import base64
import binascii
from typing import Literal, Self
from uuid import UUID, uuid4

from pydantic import BaseModel, Field, model_validator

from app.schemas.sessions import SourceRead
from app.schemas.text import Spoken

MAX_IMAGE_BASE64_CHARS = 3_000_000
_IMAGE_SIGNATURES = {
    "image/jpeg": b"\xff\xd8\xff",
    "image/png": b"\x89PNG\r\n\x1a\n",
}


class CameraFrame(BaseModel):
    """One webcam frame. It is used for this answer only and never stored."""

    media_type: Literal["image/jpeg", "image/png"]
    data: str = Field(max_length=MAX_IMAGE_BASE64_CHARS, description="Base64, no data URL prefix")

    @model_validator(mode="after")
    def _check_content(self) -> Self:
        try:
            content = base64.b64decode(self.data, validate=True)
        except binascii.Error as exc:
            raise ValueError("data is not valid base64") from exc
        if not content.startswith(_IMAGE_SIGNATURES[self.media_type]):
            raise ValueError("data does not match media_type")
        return self


class MessageCreate(BaseModel):
    """What the user says next. Without `content`, the tutor opens a new session."""

    id: UUID = Field(
        default_factory=uuid4,
        description="Choose one per message. Sending the newest message again with the same ID "
        "replaces its reply, so a retry is safe.",
    )
    content: Spoken | None = None
    model: str | None = Field(
        default=None, description="An id from GET /models. Defaults to the server's default model"
    )
    image: CameraFrame | None = None

    @model_validator(mode="after")
    def _check_image(self) -> Self:
        if self.image and self.content is None:
            raise ValueError("an image needs content")
        return self


class StartedEvent(BaseModel):
    type: Literal["started"] = "started"
    message_id: UUID = Field(description="The tutor's message")


class Source(SourceRead):
    excerpt: str


class SourcesEvent(BaseModel):
    type: Literal["sources"] = "sources"
    sources: list[Source]


class LanguageEvent(BaseModel):
    type: Literal["language"] = "language"
    language: str = Field(description="In English, such as Hindi")


class TokenEvent(BaseModel):
    type: Literal["token"] = "token"
    text: str


class DoneEvent(BaseModel):
    type: Literal["done"] = "done"


class ErrorEvent(BaseModel):
    type: Literal["error"] = "error"
    code: str
    message: str


ChatEvent = StartedEvent | SourcesEvent | LanguageEvent | TokenEvent | DoneEvent | ErrorEvent
