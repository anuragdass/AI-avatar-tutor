from typing import Annotated

from fastapi import APIRouter, BackgroundTasks, Depends, Request, Response, status

from app.auth.service import SESSION_LIFETIME
from app.dependencies import CurrentUser, ServicesDep
from app.schemas.auth import (
    EmailRequest,
    LoginRequest,
    MessageResponse,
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
async def register(
    request: RegisterRequest, background: BackgroundTasks, services: ServicesDep
) -> MessageResponse:
    """Create an account. The reply is the same when the address is already registered."""
    email = await services.auth.register(request.email, request.password)
    if email:
        background.add_task(services.mailer.send, email)
    if services.settings.require_email_verification:
        return MessageResponse(message="Check your email to finish creating your account.")
    return MessageResponse(message="You can now sign in.")


@router.post("/verify-email", status_code=status.HTTP_204_NO_CONTENT, dependencies=_limited)
async def verify_email(request: TokenRequest, services: ServicesDep) -> None:
    await services.auth.verify_email(request.token)


@router.post("/resend-verification", status_code=status.HTTP_202_ACCEPTED, dependencies=_limited)
async def resend_verification(
    request: EmailRequest, background: BackgroundTasks, services: ServicesDep
) -> MessageResponse:
    services.auth.check_email_limit(request.email)
    background.add_task(services.auth.resend_verification, request.email)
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
    settings = services.settings
    if token := request.cookies.get(settings.session_cookie_name):
        await services.auth.log_out(token)
    response.delete_cookie(
        settings.session_cookie_name, httponly=True, secure=not settings.debug, samesite="lax"
    )


@router.post("/forgot-password", status_code=status.HTTP_202_ACCEPTED, dependencies=_limited)
async def forgot_password(
    request: EmailRequest, background: BackgroundTasks, services: ServicesDep
) -> MessageResponse:
    services.auth.check_email_limit(request.email)
    background.add_task(services.auth.send_password_reset, request.email)
    return MessageResponse(message="If that account exists, we sent a reset link.")


@router.post("/reset-password", status_code=status.HTTP_204_NO_CONTENT, dependencies=_limited)
async def reset_password(
    request: ResetPasswordRequest, background: BackgroundTasks, services: ServicesDep
) -> None:
    """Set a new password and sign out every device."""
    notice = await services.auth.reset_password(request.token, request.password)
    background.add_task(services.mailer.send, notice)


@router.get("/me")
async def get_me(user: CurrentUser) -> UserRead:
    return UserRead.model_validate(user)
