from fastapi import APIRouter, status

from app.dependencies import ServicesDep
from app.schemas.avatar import AvatarSession

router = APIRouter(prefix="/avatar", tags=["avatar"])


@router.post("/session", status_code=status.HTTP_201_CREATED)
async def create_avatar_session(services: ServicesDep) -> AvatarSession:
    """Create a short-lived token for the Anam browser SDK."""
    return AvatarSession(session_token=await services.avatar.create_session_token())
