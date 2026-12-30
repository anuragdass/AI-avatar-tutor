"""Checks that run before a request body is read.

FastAPI reads the whole body before it runs dependencies, so checking sign-in there would let
strangers send large uploads. Here, every API path needs a signed-in user unless it is listed.
"""

from urllib.parse import urlsplit

from starlette.requests import Request
from starlette.types import ASGIApp, Receive, Scope, Send

from app.core.errors import AppError, NotAuthenticatedError, UntrustedOriginError, error_response

API_PREFIX = "/api/"
PUBLIC_PATHS = frozenset(
    f"/api/v1/auth/{name}"
    for name in (
        "register",
        "verify-email",
        "resend-verification",
        "login",
        "logout",
        "forgot-password",
        "reset-password",
    )
)
_SAFE_METHODS = {"GET", "HEAD", "OPTIONS"}


class AuthMiddleware:
    def __init__(self, app: ASGIApp, *, cookie_name: str, allowed_origin: str) -> None:
        self._app = app
        self._cookie_name = cookie_name
        self._allowed_origin = allowed_origin

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "http" and scope["path"].startswith(API_PREFIX):
            request = Request(scope)
            try:
                self._check_origin(request)
                if scope["path"] not in PUBLIC_PATHS:
                    await self._sign_in(request)
            except AppError as exc:
                await error_response(exc)(scope, receive, send)
                return
        await self._app(scope, receive, send)

    def _check_origin(self, request: Request) -> None:
        """Stop other websites from acting as the user. Browsers always send Origin here."""
        origin = request.headers.get("origin")
        if request.method in _SAFE_METHODS or origin is None:
            return
        same_origin = urlsplit(origin).netloc == request.headers.get("host")
        if origin != self._allowed_origin and not same_origin:
            raise UntrustedOriginError("This website may not call the API.")

    async def _sign_in(self, request: Request) -> None:
        token = request.cookies.get(self._cookie_name)
        user = await request.app.state.services.auth.authenticate(token) if token else None
        if user is None:
            raise NotAuthenticatedError("Sign in to continue.")
        request.state.user = user
