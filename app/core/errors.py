"""Application errors and the single JSON shape used to report them."""

import logging

from fastapi import FastAPI, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException

logger = logging.getLogger(__name__)


class AppError(Exception):
    """An expected failure whose message is safe to show to the user."""

    status_code = 500
    code = "internal_error"

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message
        self.headers: dict[str, str] = {}


class NotAuthenticatedError(AppError):
    status_code = 401
    code = "not_authenticated"


class InvalidCredentialsError(AppError):
    status_code = 401
    code = "invalid_credentials"


class WrongPasswordError(AppError):
    """Not a 401: the user is signed in, and the web app would send them to sign in again."""

    status_code = 403
    code = "wrong_password"


class EmailNotVerifiedError(AppError):
    status_code = 403
    code = "email_not_verified"


class UntrustedOriginError(AppError):
    status_code = 403
    code = "untrusted_origin"


class InvalidTokenError(AppError):
    status_code = 400
    code = "invalid_token"


class WeakPasswordError(AppError):
    status_code = 422
    code = "weak_password"


class RateLimitedError(AppError):
    status_code = 429
    code = "rate_limited"

    def __init__(self, retry_after: int) -> None:
        super().__init__("Too many attempts. Please wait and try again.")
        self.headers = {"Retry-After": str(retry_after)}


class SpaceNotFoundError(AppError):
    status_code = 404
    code = "space_not_found"


class SessionNotFoundError(AppError):
    status_code = 404
    code = "session_not_found"


class MessageNotFoundError(AppError):
    status_code = 404
    code = "message_not_found"


class SessionBusyError(AppError):
    status_code = 409
    code = "session_busy"


class LocksUnavailableError(AppError):
    status_code = 503
    code = "locks_unavailable"


class SessionAlreadyStartedError(AppError):
    status_code = 409
    code = "session_already_started"


class MessageConflictError(AppError):
    status_code = 409
    code = "message_conflict"


class DocumentNotFoundError(AppError):
    status_code = 404
    code = "document_not_found"


class UnsupportedFileError(AppError):
    status_code = 415
    code = "unsupported_file_type"


class StorageFullError(AppError):
    status_code = 413
    code = "storage_full"


class EmptyFileError(AppError):
    status_code = 422
    code = "empty_file"


class UnknownModelError(AppError):
    status_code = 422
    code = "unknown_model"


class UnknownProviderError(AppError):
    status_code = 422
    code = "unknown_provider"


class ProviderNotConfiguredError(AppError):
    status_code = 503
    code = "provider_not_configured"


class NoVoiceError(AppError):
    status_code = 422
    code = "no_voice"


class QueueUnavailableError(AppError):
    status_code = 503
    code = "queue_unavailable"


class ProviderError(AppError):
    status_code = 502
    code = "provider_error"


class ContentExtractionError(AppError):
    """A file could not be read. Stored on the document, not returned as HTTP."""

    status_code = 422
    code = "content_extraction_failed"


def _response(status: int, code: str, message: str, details: object = None) -> JSONResponse:
    error: dict[str, object] = {"code": code, "message": message}
    if details is not None:
        error["details"] = jsonable_encoder(details)
    return JSONResponse({"error": error}, status_code=status)


def error_response(exc: AppError) -> JSONResponse:
    response = _response(exc.status_code, exc.code, exc.message)
    response.headers.update(exc.headers)
    return response


def register_error_handlers(app: FastAPI) -> None:
    @app.exception_handler(AppError)
    async def handle_app_error(_: Request, exc: AppError) -> JSONResponse:
        return error_response(exc)

    @app.exception_handler(HTTPException)
    async def handle_http_error(_: Request, exc: HTTPException) -> JSONResponse:
        return _response(exc.status_code, "http_error", str(exc.detail))

    @app.exception_handler(RequestValidationError)
    async def handle_validation_error(_: Request, exc: RequestValidationError) -> JSONResponse:
        # `input` is dropped so a rejected webcam frame is not echoed back.
        details = [{"loc": e["loc"], "msg": e["msg"], "type": e["type"]} for e in exc.errors()]
        return _response(422, "validation_error", "The request is not valid.", details)

    @app.exception_handler(Exception)
    async def handle_unexpected(_: Request, exc: Exception) -> JSONResponse:
        logger.error("Unhandled error", exc_info=exc)
        return _response(500, "internal_error", "Something went wrong.")
