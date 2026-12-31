"""Accounts, sign-in and password reset.

Nothing here reveals whether an address has an account, except to someone who knows its password.
"""

from collections.abc import Sequence
from datetime import timedelta

from app.auth.emails import AccountEmail
from app.auth.repository import AccountRepository
from app.auth.security import PasswordHasher, hash_token, new_token
from app.core.config import Settings
from app.core.errors import (
    EmailNotVerifiedError,
    InvalidCredentialsError,
    InvalidTokenError,
    WeakPasswordError,
    WrongPasswordError,
)
from app.core.rate_limit import RateLimiter
from app.db.models import User, utc_now
from app.jobs.queue import JobQueue

SESSION_LIFETIME = timedelta(days=14)
_QUARTER_HOUR = 15 * 60


class AuthService:
    def __init__(self, settings: Settings, accounts: AccountRepository, jobs: JobQueue) -> None:
        self._require_verification = settings.require_email_verification
        self._accounts = accounts
        self._jobs = jobs
        self._passwords = PasswordHasher()
        self._requests_by_ip = RateLimiter(60, 5 * 60)
        self._emails_by_address = RateLimiter(5, 60 * 60)
        # The pair stops guessing without letting a stranger lock the owner out. The higher limit
        # per address covers guessing from many places.
        self._logins_by_pair = RateLimiter(10, _QUARTER_HOUR)
        self._logins_by_address = RateLimiter(100, _QUARTER_HOUR)

    def check_ip(self, ip: str) -> None:
        self._requests_by_ip.hit(ip)

    async def register(self, email: str, password: str) -> None:
        self._emails_by_address.hit(email)
        if password.casefold() == email:
            raise WeakPasswordError("Choose a password that is not your email address.")
        password_hash = await self._passwords.hash(password)
        if await self._accounts.add_user(email, password_hash) is None:
            user = await self._accounts.get_user(email)
            if user and self._may_sign_in(user):
                await self._jobs.send_account_email(AccountEmail.ALREADY_REGISTERED, email)
                return
        if self._require_verification:
            await self._jobs.send_account_email(AccountEmail.VERIFY, email)

    async def verify_email(self, token: str) -> None:
        if not await self._accounts.verify_email(hash_token(token)):
            raise InvalidTokenError("This link is not valid or has expired. Ask for a new one.")

    async def resend_verification(self, email: str) -> None:
        self._emails_by_address.hit(email)
        await self._jobs.send_account_email(AccountEmail.VERIFY, email)

    async def send_password_reset(self, email: str) -> None:
        self._emails_by_address.hit(email)
        await self._jobs.send_account_email(AccountEmail.RESET_PASSWORD, email)

    async def reset_password(self, token: str, password: str) -> None:
        password_hash = await self._passwords.hash(password)
        user = await self._accounts.reset_password(hash_token(token), password_hash)
        if user is None:
            raise InvalidTokenError("This link is not valid or has expired. Ask for a new one.")
        await self._jobs.send_account_email(AccountEmail.PASSWORD_CHANGED, user.email)

    async def log_in(self, email: str, password: str, ip: str) -> tuple[User, str]:
        """Return the user and a new session token."""
        self._logins_by_pair.hit(f"{ip} {email}")
        self._logins_by_address.hit(email)
        user = await self._accounts.get_user(email)
        valid, new_hash = await self._passwords.verify(
            password, user.password_hash if user else None
        )
        if user is None or not valid:
            raise InvalidCredentialsError("The email or password is not correct.")
        if not self._may_sign_in(user):
            raise EmailNotVerifiedError("Confirm your email address first.")
        if new_hash:
            await self._accounts.set_password_hash(user.id, new_hash)
        token = new_token()
        await self._accounts.add_session(hash_token(token), user.id, utc_now() + SESSION_LIFETIME)
        return user, token

    async def delete_account(self, user: User, password: str) -> Sequence[str]:
        """Return the names of the account's files, for the caller to remove from disk.

        Asks for the password, so an unlocked computer is not enough to lose everything.
        """
        self._logins_by_address.hit(user.email)
        valid, _ = await self._passwords.verify(password, user.password_hash)
        if not valid:
            raise WrongPasswordError("The password is not correct.")
        return await self._accounts.delete_user(user.id)

    async def log_out(self, token: str) -> None:
        await self._accounts.delete_session(hash_token(token))

    async def authenticate(self, token: str) -> User | None:
        user = await self._accounts.get_session_user(hash_token(token))
        return user if user and self._may_sign_in(user) else None

    def _may_sign_in(self, user: User) -> bool:
        return bool(user.email_verified_at) or not self._require_verification
