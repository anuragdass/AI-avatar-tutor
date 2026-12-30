from typing import Any

from anthropic import AsyncAnthropic
from langchain_anthropic import ChatAnthropic
from langchain_core.language_models import BaseChatModel

from app.core.config import LLMProviderName
from app.llm.base import (
    LIST_TIMEOUT_SECONDS,
    MAX_OUTPUT_TOKENS,
    MAX_RETRIES,
    REQUEST_TIMEOUT_SECONDS,
    ListedModel,
    LLMProvider,
)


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

    def user_options(self, user_tag: str) -> dict[str, Any]:
        # Not passed as `metadata`, which LangChain takes for its own tracing.
        return {"extra_body": {"metadata": {"user_id": user_tag}}}

    def _build(self, model_id: str, effort: str | None) -> BaseChatModel:
        options: dict[str, Any] = {"model": model_id, "max_tokens": MAX_OUTPUT_TOKENS}
        if effort:
            options["reasoning_effort"] = effort
        return ChatAnthropic(
            api_key=self._key,
            base_url=self._base_url,
            timeout=REQUEST_TIMEOUT_SECONDS,
            max_retries=MAX_RETRIES,
            **options,
        )
