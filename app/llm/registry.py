"""The chat model providers. To add one, write its class and list it here."""

from app.core.config import Settings
from app.llm.anthropic import AnthropicProvider
from app.llm.base import LLMProvider
from app.llm.google import GoogleProvider
from app.llm.ollama import OllamaProvider
from app.llm.openai import OpenAIProvider


def create_llm_providers(settings: Settings) -> list[LLMProvider]:
    return [
        OpenAIProvider(settings.openai_api_key, settings.openai_base_url),
        AnthropicProvider(settings.anthropic_api_key, settings.anthropic_base_url),
        GoogleProvider(settings.google_api_key, settings.google_base_url),
        OllamaProvider(None, settings.ollama_base_url or ""),
    ]
