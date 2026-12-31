from fastapi import APIRouter

from app.api.v1 import auth, connections, documents, models, sessions, spaces


def create_v1_router(*, max_upload_bytes: int) -> APIRouter:
    router = APIRouter(prefix="/api/v1")
    router.include_router(auth.router)
    router.include_router(spaces.router)
    router.include_router(documents.router, max_body_size=max_upload_bytes)
    router.include_router(models.router)
    router.include_router(connections.router)
    router.include_router(sessions.router)
    return router
