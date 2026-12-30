from typing import Any

from google import genai
from google.genai.types import HttpOptions
from langchain_core.language_models import BaseChatModel
from langchain_google_genai import ChatGoogleGenerativeAI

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


class GoogleProvider(LLMProvider):
    name = LLMProviderName.GOOGLE
    label = "Google"

    async def list_models(self) -> list[ListedModel]:
        options = HttpOptions(
            base_url=self._base_url,
            api_version="v1beta",  # what LangChain chats with; it also has the preview models
            timeout=LIST_TIMEOUT_SECONDS * 1000,
        )
        client = genai.Client(api_key=self._key.get_secret_value(), http_options=options)
        async with client.aio as api:
            found = [
                ((model.name or "").removeprefix("models/"), model.display_name)
                async for model in await api.models.list()
                if "generateContent" in (model.supported_actions or [])
            ]
        # Google does not say which models accept images or return JSON, so LangChain's profiles do.
        profiles = {model_id: self._profile(model_id) for model_id, _ in found}
        return [
            ListedModel(model_id, label or model_id, profiles[model_id].get("release_date", ""))
            for model_id, label in found
            if suits_tutor(profiles[model_id])
        ]

    def _build(self, model_id: str, effort: str | None) -> BaseChatModel:
        options: dict[str, Any] = {"reasoning_effort": effort} if effort else {}
        return ChatGoogleGenerativeAI(
            model=model_id,
            api_key=self._key,
            base_url=self._base_url,
            max_output_tokens=MAX_OUTPUT_TOKENS,
            timeout=REQUEST_TIMEOUT_SECONDS,
            max_retries=MAX_RETRIES,
            **options,
        )
