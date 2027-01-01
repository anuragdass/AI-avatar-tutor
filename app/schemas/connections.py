from datetime import datetime
from typing import Annotated, Literal

from pydantic import BaseModel, Field, StringConstraints

from app.core.config import TutorMode


class SessionProviderRead(BaseModel):
    id: str
    label: str
    available: bool = Field(description="False when the server has no key for this provider")


class TutorModeRead(BaseModel):
    mode: TutorMode
    default: str | None = Field(description="Null when no provider for this mode is available")
    providers: list[SessionProviderRead]


class TutorConnectionCreate(BaseModel):
    mode: TutorMode
    provider: str | None = Field(default=None, description="Defaults to the mode's default")


class SpeechCreate(BaseModel):
    text: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=1000)]
    language: str | None = Field(
        default=None, max_length=60, description="From the `language` event of the reply"
    )


class TranscriptionRead(BaseModel):
    text: str = Field(description="Empty when nobody spoke")


class OpenAIConnection(BaseModel):
    provider: Literal["openai"] = "openai"
    token: str
    expires_at: datetime


class ElevenLabsConnection(BaseModel):
    """Each token opens one WebSocket. To reconnect, create a new connection."""

    provider: Literal["elevenlabs"] = "elevenlabs"
    speech_token: str
    speech_model: str
    voice_id: str
    transcription_token: str
    transcription_model: str
    expires_at: datetime


class AnamConnection(BaseModel):
    provider: Literal["anam"] = "anam"
    token: str
    expires_at: datetime


class LiveAvatarConnection(BaseModel):
    provider: Literal["liveavatar"] = "liveavatar"
    token: str


Connection = Annotated[
    OpenAIConnection | ElevenLabsConnection | AnamConnection | LiveAvatarConnection,
    Field(discriminator="provider"),
]


class TutorConnection(BaseModel):
    mode: TutorMode
    connection: Connection
