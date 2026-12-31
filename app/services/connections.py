from collections.abc import Mapping, Sequence
from uuid import UUID

from app.core.config import TutorMode
from app.core.errors import ProviderNotConfiguredError, UnknownProviderError
from app.guardrails.text import user_tag
from app.providers.base import SessionProvider
from app.schemas.connections import SessionProviderRead, TutorConnection, TutorModeRead


class ConnectionService:
    """Connects to audio or video with the provider the user chose."""

    def __init__(
        self,
        providers: Mapping[TutorMode, Sequence[SessionProvider]],
        defaults: Mapping[TutorMode, str],
    ) -> None:
        self._providers = providers
        self._defaults = defaults

    def list_modes(self) -> list[TutorModeRead]:
        return [
            TutorModeRead(
                mode=mode,
                default=default.name if (default := self._default(mode)) else None,
                providers=[
                    SessionProviderRead(
                        id=provider.name, label=provider.label, available=provider.is_configured
                    )
                    for provider in providers
                ],
            )
            for mode, providers in self._providers.items()
        ]

    async def create(
        self, user_id: UUID, mode: TutorMode, provider_name: str | None
    ) -> TutorConnection:
        provider = self._find(mode, provider_name) if provider_name else self._default(mode)
        if provider is None or not provider.is_configured:
            raise ProviderNotConfiguredError(f"This {mode} tutor is not set up on this server.")
        return TutorConnection(mode=mode, connection=await provider.connect(user_tag(user_id)))

    def _find(self, mode: TutorMode, name: str) -> SessionProvider:
        for provider in self._providers[mode]:
            if provider.name == name:
                return provider
        raise UnknownProviderError(f"There is no {mode} provider with this name.")

    def _default(self, mode: TutorMode) -> SessionProvider | None:
        """The provider from settings, or another one when that has no key."""
        available = [provider for provider in self._providers[mode] if provider.is_configured]
        preferred = [provider for provider in available if provider.name == self._defaults[mode]]
        return next(iter(preferred or available), None)
