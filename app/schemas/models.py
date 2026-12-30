from pydantic import BaseModel, Field

from app.core.config import LLMProviderName


class ChatModelRead(BaseModel):
    id: str = Field(description="Send this as `model` in a chat request")
    label: str


class ModelProviderRead(BaseModel):
    id: LLMProviderName
    label: str
    available: bool = Field(description="False when the server has no key for this provider")
    models: list[ChatModelRead] = Field(description="Newest first")


class ModelCatalogRead(BaseModel):
    default: str
    providers: list[ModelProviderRead]
