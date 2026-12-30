from fastapi import APIRouter

from app.dependencies import ServicesDep
from app.schemas.models import ChatModelRead, ModelCatalogRead, ModelProviderRead

router = APIRouter(prefix="/models", tags=["models"])


@router.get("")
async def list_models(services: ServicesDep) -> ModelCatalogRead:
    """List every chat model the server's keys can use, grouped by provider."""
    catalog = services.catalog
    return ModelCatalogRead(
        default=catalog.default_model,
        providers=[
            ModelProviderRead(
                id=provider.name,
                label=provider.label,
                available=provider.is_configured,
                models=[
                    ChatModelRead(id=f"{provider.name}:{model.id}", label=model.label)
                    for model in await catalog.models(provider)
                ],
            )
            for provider in catalog.providers
        ],
    )
