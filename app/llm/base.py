"""What every chat model provider must offer.

A model is named `provider:model`, for example `openai:gpt-6.1-terra`.
"""

from abc import ABC, abstractmethod
from collections.abc import Mapping
from typing import Any, ClassVar, NamedTuple

from langchain_core.language_models import BaseChatModel
from pydantic import SecretStr

from app.core.config import LLMProviderName

REQUEST_TIMEOUT_SECONDS = 60
LIST_TIMEOUT_SECONDS = 15
MAX_RETRIES = 2
MAX_OUTPUT_TOKENS = 8_000  # includes reasoning

# The tutor reads text and camera frames, plans in JSON, and replies in text.
_REQUIRED_FEATURES = ("text_inputs", "image_inputs", "structured_output", "text_outputs")
# The learner is waiting for a spoken reply, so use the least reasoning a model allows.
_EFFORT_LEVELS = ("none", "minimal", "low", "medium", "high")


class ListedModel(NamedTuple):
    id: str
    label: str
    released: str  # ISO date, or empty when unknown


class LLMProvider(ABC):
    name: ClassVar[LLMProviderName]
    label: ClassVar[str]
    # Whether a second request is answered while the first one runs.
    answers_in_parallel = True

    def __init__(self, key: SecretStr | None, base_url: str) -> None:
        self._key = key or SecretStr("")
        self._base_url = base_url
        self._created: dict[str, BaseChatModel] = {}

    @property
    def is_configured(self) -> bool:
        return bool(self._key.get_secret_value())

    @abstractmethod
    async def list_models(self) -> list[ListedModel]:
        """Ask the provider which models this key can use, and keep those that suit the tutor."""

    @abstractmethod
    def _build(self, model_id: str, effort: str | None) -> BaseChatModel: ...

    def user_options(self, user_tag: str) -> dict[str, Any]:
        """Call options that let the provider trace misuse to one user, without saying who."""
        return {}

    def create(self, model_id: str) -> BaseChatModel:
        if model_id not in self._created:
            model = self._build(model_id, None)
            effort = lowest_effort(model.profile or {})
            self._created[model_id] = self._build(model_id, effort) if effort else model
        return self._created[model_id]

    def _profile(self, model_id: str) -> Mapping[str, Any]:
        """LangChain's record of what a model can do. Empty for models it does not know."""
        return self._build(model_id, None).profile or {}


def suits_tutor(profile: Mapping[str, Any]) -> bool:
    return profile.get("status") != "deprecated" and all(
        profile.get(feature) for feature in _REQUIRED_FEATURES
    )


def lowest_effort(profile: Mapping[str, Any]) -> str | None:
    supported = profile.get("reasoning_effort_levels") or []
    return next((level for level in _EFFORT_LEVELS if level in supported), None)
