from datetime import timedelta

from app.auth import emails
from app.auth.emails import AccountEmail
from app.auth.mailer import Mailer
from app.auth.repository import AccountRepository
from app.auth.security import hash_token, new_token
from app.core.config import Settings
from app.db.models import TokenPurpose, User, utc_now

_VERIFY_LIFETIME = timedelta(hours=24)
_RESET_LIFETIME = timedelta(minutes=30)


class AccountMailer:
    """Writes and sends account emails.

    Runs in a worker, so response times do not reveal whether an account exists. Links are made
    here, so their secret tokens never pass through the job queue.
    """

    def __init__(self, settings: Settings, accounts: AccountRepository, mailer: Mailer) -> None:
        self._frontend_url = settings.frontend_url.rstrip("/")
        self._require_verification = settings.require_email_verification
        self._accounts = accounts
        self._mailer = mailer

    async def send(self, kind: AccountEmail, address: str) -> None:
        user = await self._accounts.get_user(address)
        if user is None:
            return
        match kind:
            case AccountEmail.VERIFY:
                if user.email_verified_at or not self._require_verification:
                    return
                token = await self._new_token(user, TokenPurpose.VERIFY_EMAIL, _VERIFY_LIFETIME)
                email = emails.verify_email(user.email, self._link("verify-email", token))
            case AccountEmail.RESET_PASSWORD:
                token = await self._new_token(user, TokenPurpose.RESET_PASSWORD, _RESET_LIFETIME)
                email = emails.reset_password(user.email, self._link("reset-password", token))
            case AccountEmail.ALREADY_REGISTERED:
                email = emails.already_registered(user.email, self._link("forgot-password"))
            case AccountEmail.PASSWORD_CHANGED:
                email = emails.password_changed(user.email, self._link("forgot-password"))
        await self._mailer.send(email)

    async def _new_token(self, user: User, purpose: TokenPurpose, lifetime: timedelta) -> str:
        token = new_token()
        await self._accounts.replace_email_token(
            hash_token(token), user.id, purpose, utc_now() + lifetime
        )
        return token

    def _link(self, page: str, token: str | None = None) -> str:
        # After "#" the token stays in the browser: it is not sent to servers or logged.
        return f"{self._frontend_url}/{page}" + (f"#token={token}" if token else "")
