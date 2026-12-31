"""The chat models users can choose from."""

import asyncio
import json
import logging
from collections.abc import Awaitable, Sequence
from typing import Any, Protocol
from uuid import UUID

from langchain_core.language_models import BaseChatModel
from redis.exceptions import RedisError

from app.guardrails.text import user_tag
from app.llm.base import ListedModel, LLMProvider

logger = logging.getLogger(__name__)


class Cache(Protocol):
    """The part of a Redis client used here."""

    def get(self, name: str) -> Awaitable[Any]: ...

    def set(self, name: str, value: str) -> Awaitable[Any]: ...


class ModelListError(Exception):
    """A provider did not list its models."""


class ModelCatalog:
    """A scheduled job refreshes the lists, so requests never wait for a provider."""

    def __init__(self, providers: Sequence[LLMProvider], default_model: str, cache: Cache) -> None:
        self.providers = providers
        self.default_model = default_model
        self._cache = cache

    async def models(self, provider: LLMProvider) -> list[ListedModel]:
        if not provider.is_configured:
            return []
        try:
            saved = await self._cache.get(_cache_key(provider))
        except RedisError:
            logger.exception("Could not read the %s models", provider.name)
            return []
        return [ListedModel(*fields) for fields in json.loads(saved)] if saved else []

    async def refresh(self) -> None:
        """A provider that fails keeps its previous list and does not stop the others."""
        configured = [provider for provider in self.providers if provider.is_configured]
        results = await asyncio.gather(
            *(self._refresh(provider) for provider in configured), return_exceptions=True
        )
        failed = {
            provider.name: result
            for provider, result in zip(configured, results, strict=True)
            if isinstance(result, BaseException)
        }
        if failed:
            raise ModelListError(f"Could not list models: {failed}")

    async def _refresh(self, provider: LLMProvider) -> None:
        models = sorted(
            await provider.list_models(),
            key=lambda model: (model.released, model.label),
            reverse=True,
        )
        await self._cache.set(_cache_key(provider), json.dumps(models))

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

    def answers_in_parallel(self, model: str) -> bool:
        return self._provider(model).answers_in_parallel

    def user_options(self, model: str, user_id: UUID) -> dict[str, Any]:
        return self._provider(model).user_options(user_tag(user_id))

    def _provider(self, model: str) -> LLMProvider:
        name = model.partition(":")[0]
        return next(provider for provider in self.providers if provider.name == name)


def _cache_key(provider: LLMProvider) -> str:
    return f"models:{provider.name}"
