"""What every audio or video provider must offer.

A provider gives the browser a live session that hears the user and speaks the text it is given.
It never decides what to say: that always comes from the chat endpoint.
"""

import logging
from datetime import datetime
from typing import Any, NamedTuple, Protocol

import httpx
from pydantic import SecretStr

from app.core.errors import ProviderError

logger = logging.getLogger(__name__)


class SessionToken(NamedTuple):
    value: str
    expires_at: datetime


class SessionProvider(Protocol):
    @property
    def name(self) -> str: ...

    @property
    def is_configured(self) -> bool: ...

    async def create_token(self) -> SessionToken:
        """Create a short-lived token that is safe to give to the browser."""
        ...


async def post_json(
    http: httpx.AsyncClient, provider: str, url: str, key: SecretStr, body: dict[str, Any]
) -> dict[str, Any]:
    try:
        response = await http.post(
            url, headers={"Authorization": f"Bearer {key.get_secret_value()}"}, json=body
        )
        response.raise_for_status()
        result = response.json()
    except httpx.HTTPStatusError as exc:
        logger.error(
            "%s returned %s: %s", provider, exc.response.status_code, exc.response.text[:500]
        )
        raise ProviderError("The tutor's voice service refused the request.") from exc
    except (httpx.HTTPError, ValueError) as exc:
        raise ProviderError("The tutor's voice service is not available.") from exc
    if not isinstance(result, dict):
        raise ProviderError("The tutor's voice service sent an unexpected reply.")
    return result
