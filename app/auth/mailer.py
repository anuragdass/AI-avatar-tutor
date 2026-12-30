import logging
from email.message import EmailMessage
from typing import NamedTuple, Protocol

import aiosmtplib

from app.core.config import Settings

logger = logging.getLogger(__name__)


class Email(NamedTuple):
    to: str
    subject: str
    body: str


class Mailer(Protocol):
    async def send(self, email: Email) -> None: ...


class LogMailer:
    """Local development only: writes emails, including their links, to the log."""

    async def send(self, email: Email) -> None:
        logger.info("Email to %s: %s\n%s", email.to, email.subject, email.body)


class SmtpMailer:
    def __init__(self, settings: Settings) -> None:
        self._settings = settings

    async def send(self, email: Email) -> None:
        """Runs after the response is sent, so failures are logged, not raised."""
        settings = self._settings
        message = EmailMessage()
        message["From"] = settings.smtp_from
        message["To"] = email.to
        message["Subject"] = email.subject
        message.set_content(email.body)
        password = settings.smtp_password
        try:
            await aiosmtplib.send(
                message,
                hostname=settings.smtp_host,
                port=settings.smtp_port,
                username=settings.smtp_username,
                password=password.get_secret_value() if password else None,
                use_tls=settings.smtp_security == "tls",
                start_tls=settings.smtp_security == "starttls",
                timeout=20,
            )
        except (aiosmtplib.SMTPException, OSError):
            logger.exception("Could not send the email '%s'", email.subject)


def create_mailer(settings: Settings) -> Mailer:
    return SmtpMailer(settings) if settings.smtp_host else LogMailer()
