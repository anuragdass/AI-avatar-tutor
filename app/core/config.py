"""Application settings, read from environment variables or a `.env` file."""

from enum import StrEnum
from functools import lru_cache
from pathlib import Path
from typing import Literal, Self
from urllib.parse import urlsplit

from pydantic import BaseModel, Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

ReasoningEffort = Literal["none", "low", "medium", "high"]


class TutorMode(StrEnum):
    AUDIO = "audio"
    VIDEO = "video"


class ChatModelOption(BaseModel):
    """A chat model the user may select. It must accept image input."""

    id: str
    label: str
    reasoning_effort: ReasoningEffort


DEFAULT_CHAT_MODELS = [
    ChatModelOption(id="gpt-6.1-terra", label="GPT-6.1 Terra (fast)", reasoning_effort="none"),
    ChatModelOption(id="gpt-6-luna", label="GPT-6 Luna (lowest cost)", reasoning_effort="none"),
    ChatModelOption(id="gpt-6.2-sol", label="GPT-6.2 Sol (balanced)", reasoning_effort="low"),
    ChatModelOption(
        id="gpt-6.3-astra", label="GPT-6.3 Astra (most capable)", reasoning_effort="low"
    ),
]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # Off by default, so a missing setting is safe. On: no email verification, emails go to the
    # log, cookies work without HTTPS, and /docs is available.
    debug: bool = False
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    data_dir: Path = Path("data")
    # Where the web app runs: the only site that may call the API, and the target of email links.
    frontend_url: str = "http://localhost:5173"
    allowed_hosts: list[str] = ["localhost", "127.0.0.1"]

    smtp_host: str | None = None
    smtp_port: int = 587
    smtp_username: str | None = None
    smtp_password: SecretStr | None = None
    smtp_from: str | None = None
    smtp_security: Literal["starttls", "tls", "none"] = "starttls"

    openai_api_key: SecretStr = Field(min_length=1)
    openai_base_url: str = "https://api.openai.com/v1"
    chat_models: list[ChatModelOption] = Field(default=DEFAULT_CHAT_MODELS, min_length=1)
    default_chat_model: str = "gpt-6.1-terra"
    ingestion_model: str = "gpt-6.1-terra"
    embedding_model: str = "text-embedding-3-small"
    transcription_model: str = "gpt-transcribe"

    # Who hears and speaks in each mode. See app/providers/registry.py.
    audio_provider: Literal["openai"] = "openai"
    video_provider: Literal["anam"] = "anam"

    speech_model: str = "gpt-realtime-2.1-mini"
    speech_voice: str = "marin"
    live_transcription_model: str = "gpt-live-transcribe"

    anam_api_key: SecretStr | None = None
    anam_base_url: str = "https://api.anam.ai"
    anam_persona_name: str = "Cara"
    anam_avatar_id: str = "071b0286-4cce-4808-bee2-e642f1062de3"
    anam_avatar_model: str = "cara-4.1-express"
    anam_voice_id: str = "de23e340-1416-4dd8-977d-065a7ca11697"

    max_upload_mb: int = Field(default=500, gt=0)
    ingestion_workers: int = Field(default=2, gt=0)
    chunk_size: int = Field(default=1000, gt=0)
    chunk_overlap: int = Field(default=150, ge=0)
    retrieval_top_k: int = Field(default=6, gt=0)
    retrieval_min_score: float = Field(default=0.25, ge=0, le=1)
    history_messages: int = Field(default=20, gt=0)

    @model_validator(mode="after")
    def _check_consistency(self) -> Self:
        if self.default_chat_model not in {model.id for model in self.chat_models}:
            raise ValueError("DEFAULT_CHAT_MODEL must be one of CHAT_MODELS")
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("CHUNK_OVERLAP must be smaller than CHUNK_SIZE")
        if self.smtp_host and not self.smtp_from:
            raise ValueError("SMTP_FROM is required with SMTP_HOST")
        if not self.debug:
            if not self.smtp_host:
                raise ValueError("SMTP_HOST is required unless DEBUG=true")
            if not self.frontend_url.startswith("https://"):
                raise ValueError("FRONTEND_URL must use https unless DEBUG=true")
        return self

    @property
    def require_email_verification(self) -> bool:
        return not self.debug

    @property
    def session_cookie_name(self) -> str:
        # Browsers accept a __Host- cookie only over HTTPS and only from this exact host.
        return "session" if self.debug else "__Host-session"

    @property
    def frontend_origin(self) -> str:
        parts = urlsplit(self.frontend_url)
        return f"{parts.scheme}://{parts.netloc}"

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024

    @property
    def uploads_dir(self) -> Path:
        return self.data_dir / "uploads"

    @property
    def vectors_dir(self) -> Path:
        return self.data_dir / "vectors"

    @property
    def database_path(self) -> Path:
        return self.data_dir / "tutor.db"

    @property
    def database_url(self) -> str:
        return f"sqlite+aiosqlite:///{self.database_path}"

    def find_chat_model(self, model_id: str) -> ChatModelOption | None:
        return next((model for model in self.chat_models if model.id == model_id), None)


@lru_cache
def get_settings() -> Settings:
    return Settings()  # values come from the environment
