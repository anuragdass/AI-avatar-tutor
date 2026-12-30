from typing import Any

from anthropic import AsyncAnthropic
from langchain_anthropic import ChatAnthropic
from langchain_core.language_models import BaseChatModel

from app.core.config import LLMProviderName
from app.llm.base import (
    LIST_TIMEOUT_SECONDS,
    MAX_RETRIES,
    REQUEST_TIMEOUT_SECONDS,
    ListedModel,
    LLMProvider,
)

_MAX_TOKENS = 16_000  # includes thinking, which current Claude models always do


class AnthropicProvider(LLMProvider):
    name = LLMProviderName.ANTHROPIC
    label = "Anthropic"

    async def list_models(self) -> list[ListedModel]:
        async with AsyncAnthropic(
            api_key=self._key.get_secret_value(),
            base_url=self._base_url,
            timeout=LIST_TIMEOUT_SECONDS,
        ) as client:
            return [
                ListedModel(model.id, model.display_name, model.created_at.date().isoformat())
                async for model in client.models.list()
                if model.lifecycle == "active"
                and model.capabilities
                and model.capabilities.image_input.supported
                and model.capabilities.structured_outputs.supported
            ]

    def _build(self, model_id: str, effort: str | None) -> BaseChatModel:
        options: dict[str, Any] = {"reasoning_effort": effort} if effort else {}
        return ChatAnthropic(
            model=model_id,
            api_key=self._key,
            base_url=self._base_url,
            max_tokens=_MAX_TOKENS,
            timeout=REQUEST_TIMEOUT_SECONDS,
            max_retries=MAX_RETRIES,
            **options,
        )
