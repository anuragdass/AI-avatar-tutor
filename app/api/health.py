from fastapi import APIRouter

from app.dependencies import ServicesDep

router = APIRouter(tags=["health"])


@router.get("/health")
async def health(services: ServicesDep) -> dict[str, str]:
    await services.repository.ping()
    return {"status": "ok"}
