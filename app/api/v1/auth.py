from typing import Annotated

from fastapi import APIRouter, Depends, Request, Response, status

from app.auth.service import SESSION_LIFETIME
from app.core.config import Settings
from app.dependencies import CurrentUser, ServicesDep
from app.schemas.auth import (
    EmailRequest,
    LoginRequest,
    MessageResponse,
    PasswordRequest,
    RegisterRequest,
    ResetPasswordRequest,
    TokenRequest,
    UserRead,
)

router = APIRouter(prefix="/auth", tags=["auth"])


def limit_by_ip(request: Request, services: ServicesDep) -> str:
    ip = request.client.host if request.client else "unknown"
    services.auth.check_ip(ip)
    return ip


ClientIp = Annotated[str, Depends(limit_by_ip)]
_limited = [Depends(limit_by_ip)]


@router.post("/register", status_code=status.HTTP_202_ACCEPTED, dependencies=_limited)
async def register(request: RegisterRequest, services: ServicesDep) -> MessageResponse:
    """Create an account. The reply is the same when the address is already registered."""
    await services.auth.register(request.email, request.password)
    if services.settings.require_email_verification:
        return MessageResponse(message="Check your email to finish creating your account.")
    return MessageResponse(message="You can now sign in.")


@router.post("/verify-email", status_code=status.HTTP_204_NO_CONTENT, dependencies=_limited)
async def verify_email(request: TokenRequest, services: ServicesDep) -> None:
    await services.auth.verify_email(request.token)


@router.post("/resend-verification", status_code=status.HTTP_202_ACCEPTED, dependencies=_limited)
async def resend_verification(request: EmailRequest, services: ServicesDep) -> MessageResponse:
    await services.auth.resend_verification(request.email)
    return MessageResponse(message="If that account needs confirming, we sent a new link.")


@router.post("/login")
async def log_in(
    request: LoginRequest, response: Response, ip: ClientIp, services: ServicesDep
) -> UserRead:
    """Sign in and set the session cookie."""
    user, token = await services.auth.log_in(request.email, request.password, ip)
    settings = services.settings
    response.set_cookie(
        settings.session_cookie_name,
        token,
        max_age=int(SESSION_LIFETIME.total_seconds()),
        httponly=True,
        secure=not settings.debug,
        samesite="lax",
    )
    return UserRead.model_validate(user)


@router.post("/logout", status_code=status.HTTP_204_NO_CONTENT)
async def log_out(request: Request, response: Response, services: ServicesDep) -> None:
    if token := request.cookies.get(services.settings.session_cookie_name):
        await services.auth.log_out(token)
    _delete_cookie(response, services.settings)


def _delete_cookie(response: Response, settings: Settings) -> None:
    response.delete_cookie(
        settings.session_cookie_name, httponly=True, secure=not settings.debug, samesite="lax"
    )


@router.post("/forgot-password", status_code=status.HTTP_202_ACCEPTED, dependencies=_limited)
async def forgot_password(request: EmailRequest, services: ServicesDep) -> MessageResponse:
    await services.auth.send_password_reset(request.email)
    return MessageResponse(message="If that account exists, we sent a reset link.")


@router.post("/reset-password", status_code=status.HTTP_204_NO_CONTENT, dependencies=_limited)
async def reset_password(request: ResetPasswordRequest, services: ServicesDep) -> None:
    """Set a new password and sign out every device."""
    await services.auth.reset_password(request.token, request.password)


@router.get("/me")
async def get_me(user: CurrentUser) -> UserRead:
    return UserRead.model_validate(user)


@router.post("/delete-account", status_code=status.HTTP_204_NO_CONTENT)
async def delete_account(
    request: PasswordRequest, response: Response, user: CurrentUser, services: ServicesDep
) -> None:
    """Delete the account with all its spaces, files and sessions. This cannot be undone."""
    services.documents.delete_files(await services.auth.delete_account(user, request.password))
    _delete_cookie(response, services.settings)
