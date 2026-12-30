from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from starlette.middleware.trustedhost import TrustedHostMiddleware

from app.api import health
from app.api.v1.router import create_v1_router
from app.auth.mailer import Mailer, create_mailer
from app.auth.middleware import AuthMiddleware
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
    mailer: Mailer | None = None,
) -> FastAPI:
    """Build the app. Tests pass their own settings and fake external services."""
    settings = settings or get_settings()
    configure_logging(settings.log_level)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        async with (
            http or httpx.AsyncClient(timeout=15) as client,
            run_services(
                settings,
                ai or create_openai_clients(settings),
                client,
                mailer or create_mailer(settings),
            ) as services,
        ):
            app.state.services = services
            yield

    app = FastAPI(
        title="AI Avatar Tutor API",
        version="0.1.0",
        lifespan=lifespan,
        max_body_size=_DEFAULT_MAX_BODY_BYTES,
        openapi_url="/openapi.json" if settings.debug else None,
    )
    # The last one added runs first. CORS is outside so the web app can read sign-in errors.
    app.add_middleware(
        AuthMiddleware,
        cookie_name=settings.session_cookie_name,
        allowed_origin=settings.frontend_origin,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=[settings.frontend_origin],
        allow_credentials=True,
        allow_methods=["GET", "POST", "DELETE"],
        allow_headers=["Content-Type"],
    )
    # The container's health check calls localhost.
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=[*settings.allowed_hosts, "localhost"])
    register_error_handlers(app)
    app.include_router(health.router)
    app.include_router(create_v1_router(max_upload_bytes=settings.max_upload_bytes))
    return app
