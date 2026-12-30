from typing import Any

import pytest
from pydantic import ValidationError

from app.core.config import Settings


@pytest.mark.parametrize(
    "values",
    [
        {"openai_api_key": ""},
        {"default_chat_model": "nope"},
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
