"""Accounts, sign-in and password reset.

Nothing here reveals whether an address has an account, except to someone who knows its password.
"""

from datetime import timedelta

from app.auth import emails
from app.auth.mailer import Email, Mailer
from app.auth.repository import AccountRepository
from app.auth.security import PasswordHasher, hash_token, new_token
from app.core.config import Settings
from app.core.errors import (
    EmailNotVerifiedError,
    InvalidCredentialsError,
    InvalidTokenError,
    WeakPasswordError,
)
from app.core.rate_limit import RateLimiter
from app.db.models import TokenPurpose, User, utc_now

SESSION_LIFETIME = timedelta(days=14)
_VERIFY_LIFETIME = timedelta(hours=24)
_RESET_LIFETIME = timedelta(minutes=30)
_QUARTER_HOUR = 15 * 60


class AuthService:
    def __init__(self, settings: Settings, accounts: AccountRepository, mailer: Mailer) -> None:
        self._require_verification = settings.require_email_verification
        self._frontend_url = settings.frontend_url.rstrip("/")
        self._accounts = accounts
        self._mailer = mailer
        self._passwords = PasswordHasher()
        self._requests_by_ip = RateLimiter(60, 5 * 60)
        self._emails_by_address = RateLimiter(5, 60 * 60)
        # The pair stops guessing without letting a stranger lock the owner out. The higher limit
        # per address covers guessing from many places.
        self._logins_by_pair = RateLimiter(10, _QUARTER_HOUR)
        self._logins_by_address = RateLimiter(100, _QUARTER_HOUR)

    def check_ip(self, ip: str) -> None:
        self._requests_by_ip.hit(ip)

    async def register(self, email: str, password: str) -> Email | None:
        """Create an account. Return the email to send, if any."""
        self._emails_by_address.hit(email)
        if password.casefold() == email:
            raise WeakPasswordError("Choose a password that is not your email address.")
        password_hash = await self._passwords.hash(password)
        user = await self._accounts.add_user(email, password_hash)
        if user is None:
            user = await self._accounts.get_user(email)
            if user and (user.email_verified_at or not self._require_verification):
                return emails.already_registered(email, self._link("forgot-password"))
        if user and self._require_verification:
            return await self._verification_email(user)
        return None

    async def verify_email(self, token: str) -> None:
        if not await self._accounts.verify_email(hash_token(token)):
            raise InvalidTokenError("This link is not valid or has expired. Ask for a new one.")

    def check_email_limit(self, email: str) -> None:
        self._emails_by_address.hit(email)

    async def resend_verification(self, email: str) -> None:
        """Runs in the background, so timing does not reveal whether the account exists."""
        user = await self._accounts.get_user(email)
        if user and not user.email_verified_at and self._require_verification:
            await self._mailer.send(await self._verification_email(user))

    async def send_password_reset(self, email: str) -> None:
        """Runs in the background, so timing does not reveal whether the account exists."""
        user = await self._accounts.get_user(email)
        if user is None:
            return
        token = await self._new_email_token(user, TokenPurpose.RESET_PASSWORD, _RESET_LIFETIME)
        await self._mailer.send(
            emails.reset_password(user.email, self._link("reset-password", token))
        )

    async def reset_password(self, token: str, password: str) -> Email:
        """Return the notice to send."""
        password_hash = await self._passwords.hash(password)
        user = await self._accounts.reset_password(hash_token(token), password_hash)
        if user is None:
            raise InvalidTokenError("This link is not valid or has expired. Ask for a new one.")
        return emails.password_changed(user.email, self._link("forgot-password"))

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

    async def log_out(self, token: str) -> None:
        await self._accounts.delete_session(hash_token(token))

    async def authenticate(self, token: str) -> User | None:
        user = await self._accounts.get_session_user(hash_token(token))
        return user if user and self._may_sign_in(user) else None

    def _may_sign_in(self, user: User) -> bool:
        return bool(user.email_verified_at) or not self._require_verification

    async def _verification_email(self, user: User) -> Email:
        token = await self._new_email_token(user, TokenPurpose.VERIFY_EMAIL, _VERIFY_LIFETIME)
        return emails.verify_email(user.email, self._link("verify-email", token))

    async def _new_email_token(self, user: User, purpose: TokenPurpose, lifetime: timedelta) -> str:
        token = new_token()
        await self._accounts.replace_email_token(
            hash_token(token), user.id, purpose, utc_now() + lifetime
        )
        return token

    def _link(self, page: str, token: str | None = None) -> str:
        # After "#" the token stays in the browser: it is not sent to servers or logged.
        return f"{self._frontend_url}/{page}" + (f"#token={token}" if token else "")
