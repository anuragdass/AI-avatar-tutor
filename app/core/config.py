"""Application settings, read from environment variables or a `.env` file."""

from collections.abc import Collection
from enum import StrEnum
from functools import lru_cache
from pathlib import Path
from typing import Literal, Self
from urllib.parse import urlsplit

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

EMBEDDING_DIMENSIONS = 1536  # the size of the database column
TINYASR = "tinyasr"


class LLMProviderName(StrEnum):
    OPENAI = "openai"
    ANTHROPIC = "anthropic"
    GOOGLE = "google"
    OLLAMA = "ollama"


_HAS_EMBEDDINGS_AND_SPEECH = (LLMProviderName.OPENAI, LLMProviderName.OLLAMA)


class TutorMode(StrEnum):
    AUDIO = "audio"
    VIDEO = "video"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_ignore_empty=True, extra="ignore")

    # Off by default, so a missing setting is safe. On: no email verification, emails go to the
    # log, cookies work without HTTPS, and /docs is available.
    debug: bool = False
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    data_dir: Path = Path("data")
    # Where the web app runs: the only site that may call the API, and the target of email links.
    frontend_url: str = "http://localhost:5173"
    allowed_hosts: list[str] = ["localhost", "127.0.0.1"]

    # docker-compose.yml sets these.
    redis_url: str = "redis://localhost:6379/0"
    database_url: SecretStr = SecretStr("postgresql+psycopg://tutor:tutor@localhost:5432/tutor")

    smtp_host: str | None = None
    smtp_port: int = 587
    smtp_username: str | None = None
    smtp_password: SecretStr | None = None
    smtp_from: str | None = None
    smtp_security: Literal["starttls", "tls", "none"] = "starttls"

    openai_api_key: SecretStr | None = None
    openai_base_url: str = "https://api.openai.com/v1"
    anthropic_api_key: SecretStr | None = None
    anthropic_base_url: str = "https://api.anthropic.com"
    google_api_key: SecretStr | None = None
    google_base_url: str = "https://generativelanguage.googleapis.com"
    # Models on your own computer: http://localhost:11434, or from Docker
    # http://host.docker.internal:11434.
    ollama_base_url: str | None = None

    # Chat models are named provider:model. GET /api/v1/models lists them.
    default_chat_model: str = "openai:gpt-6.1-terra"
    ingestion_model: str = "openai:gpt-6.1-terra"
    # Decides how to handle each message, so it should be fast.
    router_model: str = "openai:gpt-6-luna"
    # OpenAI's, and free. Without an OpenAI key nothing is checked for harm, so production needs
    # one.
    moderation_model: str = "omni-moderation-latest"
    # OpenAI or Ollama. After changing the embedding model, a scheduled job processes all files
    # again, because only vectors from the same model can be compared.
    embedding_model: str = "openai:text-embedding-3-small"
    # Hears uploads and voice sessions. OpenAI, Ollama, or "tinyasr", which runs on this computer:
    # see app/rag/tinyasr.py.
    transcription_model: str = "openai:gpt-transcribe"
    tinyasr_dir: Path = Path("/opt/tinyasr")
    # The tutor's voice, which runs on this computer. See app/rag/kokoro.py.
    kokoro_dir: Path = Path("/opt/kokoro")

    # Who hears and speaks when the user does not choose. See app/providers/registry.py.
    default_audio_provider: Literal["openai", "elevenlabs"] = "openai"
    default_video_provider: Literal["anam", "liveavatar"] = "anam"

    openai_speech_model: str = "gpt-realtime-2.1-mini"
    openai_speech_voice: str = "marin"
    openai_live_transcription_model: str = "gpt-live-transcribe"

    elevenlabs_api_key: SecretStr | None = None
    elevenlabs_base_url: str = "https://api.elevenlabs.io"
    elevenlabs_voice_id: str = "Xb7hH8MSUJpSbSDYk0k2"
    elevenlabs_speech_model: str = "eleven_flash_v2_5"
    elevenlabs_transcription_model: str = "scribe_v3_live"
    elevenlabs_max_session_seconds: int = Field(default=3600, gt=0)

    anam_api_key: SecretStr | None = None
    anam_base_url: str = "https://api.anam.ai"
    anam_persona_name: str = "Cara"
    anam_avatar_id: str = "071b0286-4cce-4808-bee2-e642f1062de3"
    anam_avatar_model: str = "cara-4.1-express"
    anam_voice_id: str = "de23e340-1416-4dd8-977d-065a7ca11697"

    liveavatar_api_key: SecretStr | None = None
    liveavatar_base_url: str = "https://api.liveavatar.com"
    liveavatar_avatar_id: str = "dd73ea75-1218-4ef3-92ce-606d5f7fbc0a"
    liveavatar_voice_id: str | None = None  # the avatar's own voice
    liveavatar_language: str = "en"
    liveavatar_sandbox: bool = False  # free, but each session ends after about a minute

    # Limits per user, because every one of these costs money.
    chat_turns_per_minute: int = Field(default=30, gt=0)
    chat_turns_per_day: int = Field(default=1000, gt=0)
    uploads_per_hour: int = Field(default=30, gt=0)
    tutor_connections_per_hour: int = Field(default=30, gt=0)
    transcriptions_per_hour: int = Field(default=600, gt=0)
    spoken_sentences_per_hour: int = Field(default=3000, gt=0)

    max_upload_mb: int = Field(default=500, gt=0)
    max_storage_mb_per_user: int = Field(default=5_000, gt=0)
    chunk_size: int = Field(default=1000, gt=0)
    chunk_overlap: int = Field(default=150, ge=0)
    retrieval_top_k: int = Field(default=6, gt=0)
    retrieval_min_score: float = Field(default=0.25, ge=0, le=1)

    # A session keeps its newest messages word for word. Once they pass this many tokens, all but
    # the last few are folded into the session's summary.
    memory_max_tokens: int = Field(default=6000, gt=0)
    memory_keep_messages: int = Field(default=12, gt=0)

    @model_validator(mode="after")
    def _check_consistency(self) -> Self:
        self._check_model("DEFAULT_CHAT_MODEL", self.default_chat_model)
        self._check_model("INGESTION_MODEL", self.ingestion_model)
        self._check_model("ROUTER_MODEL", self.router_model)
        self._check_model("EMBEDDING_MODEL", self.embedding_model, _HAS_EMBEDDINGS_AND_SPEECH)
        if self.transcription_model != TINYASR:
            self._check_model(
                "TRANSCRIPTION_MODEL", self.transcription_model, _HAS_EMBEDDINGS_AND_SPEECH
            )
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("CHUNK_OVERLAP must be smaller than CHUNK_SIZE")
        if self.smtp_host and not self.smtp_from:
            raise ValueError("SMTP_FROM is required with SMTP_HOST")
        if not self.debug:
            if not self.openai_api_key:
                raise ValueError("OPENAI_API_KEY is required for harm checks unless DEBUG=true")
            if not self.smtp_host:
                raise ValueError("SMTP_HOST is required unless DEBUG=true")
            if not self.frontend_url.startswith("https://"):
                raise ValueError("FRONTEND_URL must use https unless DEBUG=true")
        return self

    def _check_model(
        self,
        setting: str,
        model: str,
        allowed: Collection[LLMProviderName] = tuple(LLMProviderName),
    ) -> None:
        configured = {
            LLMProviderName.OPENAI: self.openai_api_key,
            LLMProviderName.ANTHROPIC: self.anthropic_api_key,
            LLMProviderName.GOOGLE: self.google_api_key,
            LLMProviderName.OLLAMA: self.ollama_base_url,
        }
        provider, _, model_id = model.partition(":")
        if provider not in allowed or not model_id:
            raise ValueError(f"{setting} must be provider:model, for {', '.join(allowed)}")
        if not configured[LLMProviderName(provider)]:
            needed = "BASE_URL" if provider == LLMProviderName.OLLAMA else "API_KEY"
            raise ValueError(f"{setting} needs {provider.upper()}_{needed}")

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
    def max_storage_bytes_per_user(self) -> int:
        return self.max_storage_mb_per_user * 1024 * 1024

    @property
    def uploads_dir(self) -> Path:
        return self.data_dir / "uploads"


@lru_cache
def get_settings() -> Settings:
    return Settings()  # pyright: ignore[reportCallIssue] - values come from the environment
