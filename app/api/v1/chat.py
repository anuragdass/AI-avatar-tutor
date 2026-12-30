from collections.abc import AsyncIterable
from contextlib import aclosing
from typing import Annotated

from fastapi import APIRouter, Depends
from fastapi.sse import EventSourceResponse, ServerSentEvent

from app.core.errors import UnknownModelError
from app.dependencies import CurrentUser, ServicesDep
from app.schemas.chat import ChatRequest

router = APIRouter(prefix="/chat", tags=["chat"])


def resolve_model(request: ChatRequest, services: ServicesDep) -> str:
    """Runs before streaming starts, so a bad model is a normal HTTP error."""
    model_id = request.model or services.settings.default_chat_model
    if services.settings.find_chat_model(model_id) is None:
        raise UnknownModelError("This model is not available.")
    return model_id


@router.post("/stream", response_class=EventSourceResponse)
async def stream_chat(
    request: ChatRequest,
    user: CurrentUser,
    model_id: Annotated[str, Depends(resolve_model)],
    services: ServicesDep,
) -> AsyncIterable[ServerSentEvent]:
    """Stream the tutor's reply. Disconnect to cancel it, for example when interrupted.

    Events: `sources` (at most once, first), `token` (many), then `done` or `error`.
    """
    async with aclosing(services.chat.stream(user.id, request, model_id)) as events:
        async for event in events:
            yield ServerSentEvent(event=event.type, data=event)
