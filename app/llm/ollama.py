"""Models that run on your own computer, so nothing is sent out and nothing is billed."""

import asyncio
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_ollama import ChatOllama
from ollama import AsyncClient

from app.core.config import LLMProviderName
from app.llm.base import LIST_TIMEOUT_SECONDS, MAX_OUTPUT_TOKENS, ListedModel, LLMProvider

_REQUIRED_CAPABILITIES = {"completion", "vision"}
# Ollama's default is much smaller, and it silently drops the start of what does not fit: here,
# the tutor's rules. This holds the rules, the material and a session's memory.
_CONTEXT_TOKENS = 16_384
_REPLY_TOKENS = min(MAX_OUTPUT_TOKENS, 2_000)
# Loading a model from disk takes longer than any reply.
_TIMEOUT_SECONDS = 180
_KEEP_LOADED = "30m"


class OllamaProvider(LLMProvider):
    name = LLMProviderName.OLLAMA
    label = "On this computer"
    answers_in_parallel = False

    @property
    def is_configured(self) -> bool:
        return bool(self._base_url)

    async def list_models(self) -> list[ListedModel]:
        client = AsyncClient(host=self._base_url, timeout=LIST_TIMEOUT_SECONDS)
        names = [model.model for model in (await client.list()).models if model.model]
        details = await asyncio.gather(*(client.show(name) for name in names))
        return [
            ListedModel(name, name, "")
            for name, detail in zip(names, details, strict=True)
            if set(detail.capabilities or []) >= _REQUIRED_CAPABILITIES
        ]

    def _build(self, model_id: str, effort: str | None) -> BaseChatModel:
        options: dict[str, Any] = {"num_ctx": _CONTEXT_TOKENS, "num_predict": _REPLY_TOKENS}
        return ChatOllama(
            model=model_id,
            base_url=self._base_url,
            reasoning=False,  # the learner is waiting for a spoken reply
            keep_alive=_KEEP_LOADED,
            client_kwargs={"timeout": _TIMEOUT_SECONDS},
            **options,
        )
