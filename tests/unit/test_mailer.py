import logging
from typing import Any
from unittest.mock import AsyncMock, patch

import pytest

from app.auth.mailer import Email, LogMailer, SmtpMailer, create_mailer
from app.core.config import Settings

EMAIL = Email("ada@example.com", "Hello", "Open https://app.example.com/#token=1")


def settings(**values: Any) -> Settings:
    return Settings.model_validate({"debug": True, "openai_api_key": "test"} | values)


@pytest.mark.parametrize(
    ("security", "use_tls", "start_tls"),
    [("starttls", False, True), ("tls", True, False), ("none", False, False)],
)
async def test_smtp(security: str, use_tls: bool, start_tls: bool) -> None:
    mailer = create_mailer(
        settings(
            smtp_host="mail.example.com",
            smtp_from="Tutor <no-reply@example.com>",
            smtp_username="user",
            smtp_password="secret",
            smtp_security=security,
        )
    )
    assert isinstance(mailer, SmtpMailer)
    with patch("aiosmtplib.send", AsyncMock()) as send:
        await mailer.send(EMAIL)
    [message], options = send.call_args
    assert (message["To"], message["Subject"]) == ("ada@example.com", "Hello")
    assert "#token=1" in message.get_content()
    assert (options["use_tls"], options["start_tls"]) == (use_tls, start_tls)
    assert options["password"] == "secret"


async def test_smtp_without_sign_in() -> None:
    mailer = SmtpMailer(settings(smtp_host="mail.example.com", smtp_from="a@example.com"))
    with patch("aiosmtplib.send", AsyncMock()) as send:
        await mailer.send(EMAIL)
    assert send.call_args.kwargs["password"] is None


async def test_without_smtp_emails_go_to_the_log(caplog: pytest.LogCaptureFixture) -> None:
    mailer = create_mailer(settings())
    assert isinstance(mailer, LogMailer)
    with caplog.at_level(logging.INFO, logger="app.auth.mailer"):
        await mailer.send(EMAIL)
    assert "#token=1" in caplog.text
