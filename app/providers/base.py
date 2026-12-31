"""What every audio or video provider must offer.

A provider gives the browser a live session that hears the user and speaks the text it is given.
It never decides what to say: that always comes from the chat endpoint.
"""

import logging
from abc import ABC, abstractmethod
from typing import Any, ClassVar

import httpx
from pydantic import SecretStr

from app.core.config import Settings
from app.core.errors import ProviderError
from app.schemas.connections import Connection

logger = logging.getLogger(__name__)


class SessionProvider(ABC):
    name: ClassVar[str]
    label: ClassVar[str]

    def __init__(self, settings: Settings, http: httpx.AsyncClient) -> None:
        self._settings = settings
        self._http = http

    @property
    @abstractmethod
    def _key(self) -> SecretStr | None: ...

    @property
    def is_configured(self) -> bool:
        return bool(self._key and self._key.get_secret_value())

    @abstractmethod
    async def connect(self, user_tag: str) -> Connection:
        """Create short-lived credentials that are safe to give to the browser.

        `user_tag` stands for the user, for providers that trace misuse.
        """

    def _secret(self) -> str:
        return self._key.get_secret_value() if self._key else ""

    async def _post(
        self,
        url: str,
        *,
        headers: dict[str, str],
        json: dict[str, Any] | None = None,
        params: dict[str, int] | None = None,
    ) -> dict[str, Any]:
        try:
            response = await self._http.post(url, headers=headers, json=json, params=params)
            response.raise_for_status()
            result = response.json()
        except httpx.HTTPStatusError as exc:
            logger.error(
                "%s returned %s: %s", self.name, exc.response.status_code, exc.response.text[:500]
            )
            raise ProviderError("The tutor's voice service refused the request.") from exc
        except (httpx.HTTPError, ValueError) as exc:
            raise ProviderError("The tutor's voice service is not available.") from exc
        if not isinstance(result, dict):
            raise unexpected_reply()
        return result


def unexpected_reply() -> ProviderError:
    return ProviderError("The tutor's voice service sent an unexpected reply.")
