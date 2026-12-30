from fastapi import APIRouter

from app.dependencies import ServicesDep
from app.schemas.models import ChatModelList, ChatModelRead

router = APIRouter(prefix="/models", tags=["models"])


@router.get("")
async def list_models(services: ServicesDep) -> ChatModelList:
    settings = services.settings
    return ChatModelList(
        default=settings.default_chat_model,
        models=[ChatModelRead(id=model.id, label=model.label) for model in settings.chat_models],
    )
