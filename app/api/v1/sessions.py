"""Study sessions and the conversation in them."""

from collections.abc import AsyncGenerator, AsyncIterable
from contextlib import aclosing
from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Depends, Query, status
from fastapi.sse import EventSourceResponse, ServerSentEvent

from app.api.v1.spaces import OwnedSpace
from app.core.errors import UnknownModelError
from app.dependencies import CurrentUser, ServicesDep
from app.schemas.chat import MessageCreate
from app.schemas.sessions import (
    MessageHeard,
    MessageRead,
    StudySessionCreate,
    StudySessionRead,
    StudySessionRename,
)
from app.services.chat import Turn

router = APIRouter(tags=["sessions"])

_MAX_POSITION = 2**63 - 1  # what the database column can hold


@router.post("/spaces/{space_id}/sessions", status_code=status.HTTP_201_CREATED)
async def create_session(
    request: StudySessionCreate, space: OwnedSpace, services: ServicesDep
) -> StudySessionRead:
    """Start with a clean slate. The tutor knows the space's documents, but no other session."""
    return StudySessionRead.model_validate(await services.sessions.create(space.id, request.title))


@router.get("/spaces/{space_id}/sessions")
async def list_sessions(space: OwnedSpace, services: ServicesDep) -> list[StudySessionRead]:
    """Most recently used first."""
    return [
        StudySessionRead.model_validate(record)
        for record in await services.sessions.list_in_space(space.id)
    ]


@router.get("/sessions/{session_id}")
async def get_session(
    session_id: UUID, user: CurrentUser, services: ServicesDep
) -> StudySessionRead:
    return StudySessionRead.model_validate(await services.sessions.get(user.id, session_id))


@router.patch("/sessions/{session_id}")
async def rename_session(
    session_id: UUID, request: StudySessionRename, user: CurrentUser, services: ServicesDep
) -> StudySessionRead:
    return StudySessionRead.model_validate(
        await services.sessions.rename(user.id, session_id, request.title)
    )


@router.delete("/sessions/{session_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_session(session_id: UUID, user: CurrentUser, services: ServicesDep) -> None:
    """Delete the conversation. The space and its documents stay."""
    await services.sessions.delete(user.id, session_id)


@router.get("/sessions/{session_id}/messages")
async def list_messages(
    session_id: UUID,
    user: CurrentUser,
    services: ServicesDep,
    before: Annotated[int | None, Query(ge=0, le=_MAX_POSITION)] = None,
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
) -> list[MessageRead]:
    """The newest messages, oldest first. For older ones, pass the lowest position as `before`."""
    messages = await services.sessions.list_messages(
        user.id, session_id, before=before, limit=limit
    )
    return [MessageRead.model_validate(message) for message in messages]


async def open_turn(
    session_id: UUID, message: MessageCreate, user: CurrentUser, services: ServicesDep
) -> AsyncGenerator[Turn]:
    """Runs before streaming starts, so these failures are normal HTTP errors.

    FastAPI leaves it after the stream has ended, also when the client disconnected.
    """
    services.limits.count_turn(user.id)
    model_id = message.model or services.catalog.default_model
    if not await services.catalog.offers(model_id):
        raise UnknownModelError("This model is not available.")
    await services.sessions.get(user.id, session_id)
    async with services.chat.open_turn(user.id, session_id, message, model_id) as turn:
        yield turn


@router.post("/sessions/{session_id}/messages", response_class=EventSourceResponse)
async def send_message(
    turn: Annotated[Turn, Depends(open_turn)], services: ServicesDep
) -> AsyncIterable[ServerSentEvent]:
    """Save the message and stream the tutor's reply. Disconnect to interrupt it.

    Events: `started`, `sources` and `language` (at most once each), `token` (many), then `done` or
    `error`. Without `language`, the reply is usually in English.
    On `error`, stop speaking. The code `reply_withdrawn` means the reply turned out to be harmful.
    """
    async with aclosing(services.chat.stream(turn)) as events:
        async for event in events:
            yield ServerSentEvent(event=event.type, data=event)


@router.patch(
    "/sessions/{session_id}/messages/{message_id}", status_code=status.HTTP_204_NO_CONTENT
)
async def set_heard(
    session_id: UUID,
    message_id: UUID,
    request: MessageHeard,
    user: CurrentUser,
    services: ServicesDep,
) -> None:
    """After an interruption, say how much the user heard. The tutor remembers only that part."""
    await services.sessions.set_heard(user.id, session_id, message_id, request.heard_chars)
