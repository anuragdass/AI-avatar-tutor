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
        Settings.model_validate({"openai_api_key": "test"} | values)
