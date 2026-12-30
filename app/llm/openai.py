from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_openai import ChatOpenAI
from openai import AsyncOpenAI

from app.core.config import LLMProviderName
from app.llm.base import (
    LIST_TIMEOUT_SECONDS,
    MAX_OUTPUT_TOKENS,
    MAX_RETRIES,
    REQUEST_TIMEOUT_SECONDS,
    ListedModel,
    LLMProvider,
    suits_tutor,
)

# Tuned for clinical work, and too slow for a live conversation.
_UNSUITABLE_SUFFIXES = ("-healthcare", "-pro")


class OpenAIProvider(LLMProvider):
    name = LLMProviderName.OPENAI
    label = "OpenAI"

    async def list_models(self) -> list[ListedModel]:
        # OpenAI lists only ids, for every kind of model, so LangChain's profiles decide.
        async with AsyncOpenAI(
            api_key=self._key.get_secret_value(),
            base_url=self._base_url,
            timeout=LIST_TIMEOUT_SECONDS,
        ) as client:
            ids = [model.id async for model in client.models.list()]
        profiles = {model_id: self._profile(model_id) for model_id in ids}
        return [
            ListedModel(model_id, profile.get("name", model_id), profile.get("release_date", ""))
            for model_id, profile in profiles.items()
            if suits_tutor(profile) and not model_id.endswith(_UNSUITABLE_SUFFIXES)
        ]

    def user_options(self, user_tag: str) -> dict[str, Any]:
        return {"safety_identifier": user_tag}

    def _build(self, model_id: str, effort: str | None) -> BaseChatModel:
        options: dict[str, Any] = {"max_tokens": MAX_OUTPUT_TOKENS}
        if effort:
            options["reasoning_effort"] = effort
        return ChatOpenAI(
            model=model_id,
            api_key=self._key,
            base_url=self._base_url,
            use_responses_api=True,
            store=False,  # keep webcam frames and file contents out of OpenAI's response store
            timeout=REQUEST_TIMEOUT_SECONDS,
            max_retries=MAX_RETRIES,
            **options,
        )
