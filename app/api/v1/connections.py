from fastapi import APIRouter, Response, UploadFile, status

from app.dependencies import CurrentUser, ServicesDep
from app.schemas.connections import (
    TranscriptionRead,
    TutorConnection,
    TutorConnectionCreate,
    TutorModeRead,
)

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


@router.post("/transcriptions")
async def transcribe(
    file: UploadFile, response: Response, user: CurrentUser, services: ServicesDep
) -> TranscriptionRead:
    """Turn a short WAV recording into text, for a voice session without a voice provider.

    The recording is not stored. Send the text as a message to get the tutor's answer.
    """
    services.limits.count_transcription(user.id)
    response.headers["Cache-Control"] = "no-store"
    return TranscriptionRead(text=await services.hearing.transcribe(await file.read()))
