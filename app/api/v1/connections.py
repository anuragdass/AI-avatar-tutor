from fastapi import APIRouter, Response, status

from app.dependencies import CurrentUser, ServicesDep
from app.schemas.connections import TutorConnection, TutorConnectionCreate, TutorModeRead

router = APIRouter(prefix="/tutor", tags=["tutor"])


@router.get("/modes")
async def list_modes(services: ServicesDep) -> list[TutorModeRead]:
    """List the audio and video providers, and whether each one is set up."""
    return services.connections.list_modes()


@router.post("/connections", status_code=status.HTTP_201_CREATED)
async def create_connection(
    request: TutorConnectionCreate, response: Response, user: CurrentUser, services: ServicesDep
) -> TutorConnection:
    """Get tokens for audio or video. To switch mode or provider, close it and create another."""
    services.limits.count_connection(user.id)
    response.headers["Cache-Control"] = "no-store"
    return await services.connections.create(user.id, request.mode, request.provider)
