from fastapi import APIRouter, Response, status

from app.dependencies import ServicesDep
from app.schemas.sessions import TutorModeRead, TutorSession, TutorSessionCreate

router = APIRouter(prefix="/tutor", tags=["tutor"])


@router.get("/modes")
async def list_modes(services: ServicesDep) -> list[TutorModeRead]:
    """List the audio and video providers, and whether each one is set up."""
    return services.sessions.list_modes()


@router.post("/sessions", status_code=status.HTTP_201_CREATED)
async def create_session(
    request: TutorSessionCreate, response: Response, services: ServicesDep
) -> TutorSession:
    """Start an audio or video session. To switch mode or provider, end it and create another."""
    response.headers["Cache-Control"] = "no-store"
    return await services.sessions.create(request.mode, request.provider)
