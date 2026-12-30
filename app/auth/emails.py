"""The text of every account email."""

from enum import StrEnum

from app.auth.mailer import Email


class AccountEmail(StrEnum):
    VERIFY = "verify"
    ALREADY_REGISTERED = "already_registered"
    RESET_PASSWORD = "reset_password"  # noqa: S105 - a label, not a secret
    PASSWORD_CHANGED = "password_changed"  # noqa: S105


def verify_email(to: str, link: str) -> Email:
    return Email(
        to,
        "Confirm your email address",
        f"Open this link to confirm your email address. It works for 24 hours.\n\n{link}\n\n"
        "If you did not create an account, ignore this email.",
    )


def already_registered(to: str, link: str) -> Email:
    return Email(
        to,
        "You already have an account",
        "Someone tried to create an account with your email address, but you already have one.\n\n"
        f"If you forgot your password, reset it here:\n{link}\n\n"
        "If this was not you, you can ignore this email.",
    )


def reset_password(to: str, link: str) -> Email:
    return Email(
        to,
        "Reset your password",
        f"Open this link to choose a new password. It works for 30 minutes.\n\n{link}\n\n"
        "If you did not ask for this, ignore this email. Your password has not changed.",
    )


def password_changed(to: str, link: str) -> Email:
    return Email(
        to,
        "Your password was changed",
        "Your password was just changed and all devices were signed out.\n\n"
        f"If this was not you, reset your password now:\n{link}",
    )
