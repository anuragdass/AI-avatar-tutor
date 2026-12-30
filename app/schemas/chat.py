import base64
import binascii
from typing import Literal, Self

from pydantic import BaseModel, Field, model_validator

MAX_IMAGE_BASE64_CHARS = 3_000_000
_IMAGE_SIGNATURES = {
    "image/jpeg": b"\xff\xd8\xff",
    "image/png": b"\x89PNG\r\n\x1a\n",
}


class ChatMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=8000)
    interrupted: bool = Field(
        default=False,
        description="Set on a tutor message the user cut off. Send only the part that was spoken.",
    )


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


class ChatRequest(BaseModel):
    """An empty `messages` list asks the tutor to open the session."""

    model: str | None = Field(
        default=None, description="An id from GET /models. Defaults to the server's default model"
    )
    messages: list[ChatMessage] = Field(default_factory=list, max_length=2000)
    image: CameraFrame | None = None

    @model_validator(mode="after")
    def _check_last_message(self) -> Self:
        if self.messages and self.messages[-1].role != "user":
            raise ValueError("the last message must come from the user")
        return self


class Source(BaseModel):
    document_id: str
    filename: str
    location: str | None = Field(description="For example 'page 4', 'slide 2' or '12:30'")
    excerpt: str


class SourcesEvent(BaseModel):
    type: Literal["sources"] = "sources"
    sources: list[Source]


class TokenEvent(BaseModel):
    type: Literal["token"] = "token"
    text: str


class DoneEvent(BaseModel):
    type: Literal["done"] = "done"


class ErrorEvent(BaseModel):
    type: Literal["error"] = "error"
    code: str
    message: str


ChatEvent = SourcesEvent | TokenEvent | DoneEvent | ErrorEvent
