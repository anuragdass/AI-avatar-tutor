from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from starlette.middleware.trustedhost import TrustedHostMiddleware

from app.api import health
from app.api.v1.router import create_v1_router
from app.core.config import Settings, get_settings
from app.core.errors import register_error_handlers
from app.core.logging import configure_logging
from app.dependencies import run_services
from app.rag.clients import AIClients, create_openai_clients

_DEFAULT_MAX_BODY_BYTES = 20 * 1024 * 1024


def create_app(
    settings: Settings | None = None,
    ai: AIClients | None = None,
    http: httpx.AsyncClient | None = None,
) -> FastAPI:
    """Build the app. Tests pass their own settings and fake external services."""
    settings = settings or get_settings()
    configure_logging(settings.log_level)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        async with (
            http or httpx.AsyncClient(timeout=15) as client,
            run_services(settings, ai or create_openai_clients(settings), client) as services,
        ):
            app.state.services = services
            yield

    app = FastAPI(
        title="AI Avatar Tutor API",
        version="0.1.0",
        lifespan=lifespan,
        max_body_size=_DEFAULT_MAX_BODY_BYTES,
    )
    # There is no login, so refuse requests addressed to any other host name.
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=settings.allowed_hosts)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_methods=["GET", "POST", "DELETE"],
        allow_headers=["Content-Type"],
    )
    register_error_handlers(app)
    app.include_router(health.router)
    app.include_router(create_v1_router(max_upload_bytes=settings.max_upload_bytes))
    return app
