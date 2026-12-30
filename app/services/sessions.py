from collections.abc import Mapping

from app.core.config import TutorMode
from app.core.errors import ProviderNotConfiguredError
from app.providers.base import SessionProvider
from app.schemas.sessions import TutorModeRead, TutorSession


class SessionService:
    """Starts audio or video sessions with whichever provider is configured."""

    def __init__(self, providers: Mapping[TutorMode, SessionProvider]) -> None:
        self._providers = providers

    def list_modes(self) -> list[TutorModeRead]:
        return [
            TutorModeRead(mode=mode, provider=provider.name, available=provider.is_configured)
            for mode, provider in self._providers.items()
        ]

    async def create(self, mode: TutorMode) -> TutorSession:
        provider = self._providers[mode]
        if not provider.is_configured:
            raise ProviderNotConfiguredError(f"The {mode} tutor is not set up on this server.")
        token = await provider.create_token()
        return TutorSession(
            mode=mode, provider=provider.name, token=token.value, expires_at=token.expires_at
        )
