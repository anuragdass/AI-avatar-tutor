from typing import Any

import pytest
from pydantic import ValidationError

from app.core.config import Settings


@pytest.mark.parametrize(
    "values",
    [
        {"openai_api_key": ""},
        {"default_chat_model": "gpt-6.1-terra"},  # no provider
        {"default_chat_model": "nobody:model"},
        {"default_chat_model": "anthropic:claude-opus-5-6"},  # no key
        {"ingestion_model": "google:"},
        {"default_video_provider": "openai"},
        {"chunk_size": 10, "chunk_overlap": 10},
    ],
)
def test_bad_settings_stop_startup(values: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        Settings.model_validate({"debug": True, "openai_api_key": "test"} | values)


@pytest.mark.parametrize("missing", ["smtp_host", "smtp_from", "frontend_url"])
def test_production_needs_email_and_https(missing: str) -> None:
    values = {
        "openai_api_key": "test",
        "smtp_host": "mail.example.com",
        "smtp_from": "no-reply@example.com",
        "frontend_url": "https://app.example.com",
    }
    assert Settings.model_validate(values).require_email_verification
    del values[missing]
    with pytest.raises(ValidationError):
        Settings.model_validate(values)


def test_empty_lines_in_the_env_file_mean_not_set(monkeypatch: pytest.MonkeyPatch) -> None:
    for name, value in {"DEBUG": "true", "OPENAI_API_KEY": "test", "GOOGLE_API_KEY": ""}.items():
        monkeypatch.setenv(name, value)
    settings = Settings()  # pyright: ignore[reportCallIssue]
    assert settings.google_api_key is None
