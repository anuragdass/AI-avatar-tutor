from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Depends, status

from app.db.models import Space
from app.dependencies import CurrentUser, ServicesDep
from app.schemas.spaces import SpaceRead, SpaceWrite

router = APIRouter(prefix="/spaces", tags=["spaces"])


async def get_owned_space(space_id: UUID, user: CurrentUser, services: ServicesDep) -> Space:
    return await services.spaces.get(user.id, space_id)


OwnedSpace = Annotated[Space, Depends(get_owned_space)]


@router.post("", status_code=status.HTTP_201_CREATED)
async def create_space(request: SpaceWrite, user: CurrentUser, services: ServicesDep) -> SpaceRead:
    return SpaceRead.model_validate(await services.spaces.create(user.id, request.name))


@router.get("")
async def list_spaces(user: CurrentUser, services: ServicesDep) -> list[SpaceRead]:
    """The one used last comes first."""
    return [SpaceRead.model_validate(space) for space in await services.spaces.list_all(user.id)]


@router.get("/{space_id}")
async def get_space(space: OwnedSpace) -> SpaceRead:
    return SpaceRead.model_validate(space)


@router.patch("/{space_id}")
async def rename_space(
    space_id: UUID, request: SpaceWrite, user: CurrentUser, services: ServicesDep
) -> SpaceRead:
    return SpaceRead.model_validate(await services.spaces.rename(user.id, space_id, request.name))


@router.delete("/{space_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_space(space_id: UUID, user: CurrentUser, services: ServicesDep) -> None:
    """Delete the space with all its documents and sessions. This cannot be undone."""
    await services.spaces.delete(user.id, space_id)
