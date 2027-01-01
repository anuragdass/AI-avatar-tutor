from collections.abc import Sequence
from uuid import UUID

from app.core.errors import SpaceNotFoundError
from app.db.models import Space
from app.db.spaces import SpaceRepository
from app.services.documents import DocumentService


class SpaceService:
    def __init__(self, repository: SpaceRepository, documents: DocumentService) -> None:
        self._repository = repository
        self._documents = documents

    async def create(self, user_id: UUID, name: str) -> Space:
        space = await self._repository.add(user_id, name)
        return await self.get(user_id, space.id)

    async def list_all(self, user_id: UUID) -> Sequence[Space]:
        return await self._repository.list_owned(user_id)

    async def get(self, user_id: UUID, space_id: UUID) -> Space:
        space = await self._repository.get_owned(space_id, user_id)
        if space is None:
            raise SpaceNotFoundError("The space does not exist.")
        return space

    async def rename(self, user_id: UUID, space_id: UUID, name: str) -> Space:
        await self.get(user_id, space_id)
        await self._repository.rename(space_id, name)
        return await self.get(user_id, space_id)

    async def delete(self, user_id: UUID, space_id: UUID) -> None:
        await self.get(user_id, space_id)
        self._documents.delete_files(await self._repository.delete(space_id))
