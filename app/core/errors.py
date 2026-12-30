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


class DocumentNotFoundError(AppError):
    status_code = 404
    code = "document_not_found"


class UnsupportedFileError(AppError):
    status_code = 415
    code = "unsupported_file_type"


class EmptyFileError(AppError):
    status_code = 422
    code = "empty_file"


class UnknownModelError(AppError):
    status_code = 422
    code = "unknown_model"


class AvatarNotConfiguredError(AppError):
    status_code = 503
    code = "avatar_not_configured"


class AvatarProviderError(AppError):
    status_code = 502
    code = "avatar_provider_error"


class ContentExtractionError(AppError):
    """A file could not be read. Stored on the document, not returned as HTTP."""

    status_code = 422
    code = "content_extraction_failed"


def _response(status: int, code: str, message: str, details: object = None) -> JSONResponse:
    error: dict[str, object] = {"code": code, "message": message}
    if details is not None:
        error["details"] = jsonable_encoder(details)
    return JSONResponse({"error": error}, status_code=status)


def register_error_handlers(app: FastAPI) -> None:
    @app.exception_handler(AppError)
    async def handle_app_error(_: Request, exc: AppError) -> JSONResponse:
        return _response(exc.status_code, exc.code, exc.message)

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
