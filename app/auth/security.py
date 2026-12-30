"""Password hashing and random tokens."""

import asyncio
import hashlib
import secrets
from functools import lru_cache

from pwdlib import PasswordHash

_hasher = PasswordHash.recommended()  # Argon2id
# Each hash uses about 64 MB, so a burst of requests must not run them all at once.
_MAX_PARALLEL_HASHES = 4


@lru_cache
def _dummy_hash() -> str:
    return _hasher.hash(secrets.token_urlsafe())


class PasswordHasher:
    def __init__(self) -> None:
        self._slots = asyncio.Semaphore(_MAX_PARALLEL_HASHES)

    async def hash(self, password: str) -> str:
        async with self._slots:
            return await asyncio.to_thread(_hasher.hash, password)

    async def verify(self, password: str, stored_hash: str | None) -> tuple[bool, str | None]:
        """Return whether it matches, and a new hash when the stored one is outdated.

        Without a stored hash it does the same work and fails, so response time does not reveal
        whether an account exists.
        """
        async with self._slots:
            if stored_hash is None:
                await asyncio.to_thread(lambda: _hasher.verify(password, _dummy_hash()))
                return False, None
            return await asyncio.to_thread(_hasher.verify_and_update, password, stored_hash)


def new_token() -> str:
    return secrets.token_urlsafe(32)


def hash_token(token: str) -> str:
    """Only hashes are stored, so a leaked database holds no usable tokens.

    A fast hash is enough because the tokens are long and random, unlike passwords.
    """
    return hashlib.sha256(token.encode()).hexdigest()
