"""The chat models users can choose from, kept up to date in the background."""

import asyncio
import logging
from collections.abc import Sequence
from typing import Any

from langchain_core.language_models import BaseChatModel

from app.guardrails.text import user_tag
from app.llm.base import ListedModel, LLMProvider

logger = logging.getLogger(__name__)

_REFRESH_SECONDS = 60 * 60
_RETRY_SECONDS = 60


class ModelCatalog:
    """Never makes a request wait for a provider, except before the first load has finished."""

    def __init__(self, providers: Sequence[LLMProvider], default_model: str) -> None:
        self.providers = providers
        self.default_model = default_model
        self._models: dict[str, list[ListedModel]] = {}
        self._loaded = asyncio.Event()
        self._task: asyncio.Task[None] | None = None

    def start(self) -> None:
        self._task = asyncio.create_task(self._keep_fresh())

    async def stop(self) -> None:
        if self._task:
            self._task.cancel()
            await asyncio.gather(self._task, return_exceptions=True)

    async def models(self, provider: LLMProvider) -> list[ListedModel]:
        await self._loaded.wait()
        return self._models.get(provider.name, [])

    async def offers(self, model: str) -> bool:
        if model == self.default_model:  # chosen by the server, so it works even if listing fails
            return True
        name, _, model_id = model.partition(":")
        for provider in self.providers:
            if provider.name == name:
                return model_id in {listed.id for listed in await self.models(provider)}
        return False

    def create(self, model: str) -> BaseChatModel:
        return self._provider(model).create(model.partition(":")[2])

    def user_options(self, model: str, user_id: str) -> dict[str, Any]:
        return self._provider(model).user_options(user_tag(user_id))

    def _provider(self, model: str) -> LLMProvider:
        name = model.partition(":")[0]
        return next(provider for provider in self.providers if provider.name == name)

    async def _keep_fresh(self) -> None:
        while True:
            configured = [provider for provider in self.providers if provider.is_configured]
            succeeded = await asyncio.gather(*(self._refresh(provider) for provider in configured))
            self._loaded.set()
            await asyncio.sleep(_REFRESH_SECONDS if all(succeeded) else _RETRY_SECONDS)

    async def _refresh(self, provider: LLMProvider) -> bool:
        try:
            models = await provider.list_models()
        except Exception:  # keep the previous list; one provider must not break the others
            logger.exception("Could not list %s models", provider.name)
            return False
        self._models[provider.name] = sorted(
            models, key=lambda model: (model.released, model.label), reverse=True
        )
        return True
