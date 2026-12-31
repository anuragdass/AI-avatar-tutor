from collections.abc import Sequence
from datetime import datetime
from uuid import UUID

from sqlalchemy import delete, select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.db.models import (
    DocumentRecord,
    EmailToken,
    Space,
    TokenPurpose,
    User,
    UserSession,
    utc_now,
)


class AccountRepository:
    """Stores users, sessions and emailed tokens. Each method is its own transaction."""

    def __init__(self, sessions: async_sessionmaker[AsyncSession]) -> None:
        self._sessions = sessions

    async def add_user(self, email: str, password_hash: str) -> User | None:
        """Return None when the address is taken."""
        user = User(email=email, password_hash=password_hash)
        try:
            async with self._sessions.begin() as session:
                session.add(user)
        except IntegrityError:
            return None
        return user

    async def get_user(self, email: str) -> User | None:
        async with self._sessions() as session:
            user: User | None = await session.scalar(select(User).where(User.email == email))
            return user

    async def set_password_hash(self, user_id: UUID, password_hash: str) -> None:
        async with self._sessions.begin() as session:
            await session.execute(
                update(User).where(User.id == user_id).values(password_hash=password_hash)
            )

    async def delete_user(self, user_id: UUID) -> Sequence[str]:
        """Delete the account and everything in it. Return the names of its files on disk."""
        async with self._sessions.begin() as session:
            await session.scalar(select(User.id).where(User.id == user_id).with_for_update())
            stored_names = (
                await session.scalars(
                    select(DocumentRecord.stored_name).join(Space).where(Space.user_id == user_id)
                )
            ).all()
            await session.execute(delete(User).where(User.id == user_id))
            return stored_names

    async def add_session(self, token_hash: str, user_id: UUID, expires_at: datetime) -> None:
        async with self._sessions.begin() as session:
            session.add(UserSession(token_hash=token_hash, user_id=user_id, expires_at=expires_at))

    async def delete_expired(self) -> None:
        async with self._sessions.begin() as session:
            now = utc_now()
            await session.execute(delete(UserSession).where(UserSession.expires_at <= now))
            await session.execute(delete(EmailToken).where(EmailToken.expires_at <= now))

    async def get_session_user(self, token_hash: str) -> User | None:
        async with self._sessions() as session:
            user: User | None = await session.scalar(
                select(User)
                .join(UserSession)
                .where(UserSession.token_hash == token_hash, UserSession.expires_at > utc_now())
            )
            return user

    async def delete_session(self, token_hash: str) -> None:
        async with self._sessions.begin() as session:
            await session.execute(delete(UserSession).where(UserSession.token_hash == token_hash))

    async def replace_email_token(
        self, token_hash: str, user_id: UUID, purpose: TokenPurpose, expires_at: datetime
    ) -> None:
        """Only the newest link of each kind works."""
        async with self._sessions.begin() as session:
            await session.execute(
                delete(EmailToken).where(
                    EmailToken.user_id == user_id, EmailToken.purpose == purpose
                )
            )
            session.add(
                EmailToken(
                    token_hash=token_hash, user_id=user_id, purpose=purpose, expires_at=expires_at
                )
            )

    async def verify_email(self, token_hash: str) -> bool:
        async with self._sessions.begin() as session:
            user_id = await _use_token(session, token_hash, TokenPurpose.VERIFY_EMAIL)
            if user_id is None:
                return False
            await session.execute(
                update(User).where(User.id == user_id).values(email_verified_at=utc_now())
            )
            return True

    async def reset_password(self, token_hash: str, password_hash: str) -> User | None:
        """Set the password and sign out every device, or do nothing for a bad token."""
        async with self._sessions.begin() as session:
            user_id = await _use_token(session, token_hash, TokenPurpose.RESET_PASSWORD)
            if user_id is None:
                return None
            user = await session.get_one(User, user_id)
            user.password_hash = password_hash
            # The link reached their inbox, which is what verification proves.
            user.email_verified_at = user.email_verified_at or utc_now()
            await session.execute(delete(UserSession).where(UserSession.user_id == user_id))
            await session.execute(delete(EmailToken).where(EmailToken.user_id == user_id))
            return user


async def _use_token(session: AsyncSession, token_hash: str, purpose: TokenPurpose) -> UUID | None:
    """Delete the token while reading it, so it can never be used twice."""
    user_id: UUID | None = await session.scalar(
        delete(EmailToken)
        .where(
            EmailToken.token_hash == token_hash,
            EmailToken.purpose == purpose,
            EmailToken.expires_at > utc_now(),
        )
        .returning(EmailToken.user_id)
    )
    return user_id
