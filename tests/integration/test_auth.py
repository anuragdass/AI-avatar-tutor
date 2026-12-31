import re
from collections.abc import AsyncGenerator
from typing import Any

import httpx
import pytest
from fastapi import FastAPI
from pwdlib import PasswordHash
from pwdlib.hashers.argon2 import Argon2Hasher
from sqlalchemy import Engine, text

from app.auth.middleware import PUBLIC_PATHS
from app.core.config import Settings
from app.dependencies import WorkerServices
from tests.conftest import PASSWORD, Upload, ask, count_rows, sign_up
from tests.fakes import FakeMailer

AUTH = "/api/v1/auth"
EMAIL = "ada@example.com"
NEW_PASSWORD = "another long password"
ACCOUNT = {"email": EMAIL, "password": PASSWORD}


async def post(client: httpx.AsyncClient, name: str, **body: Any) -> httpx.Response:
    return await client.post(f"{AUTH}/{name}", json=body)


def code(response: httpx.Response) -> str:
    result: str = response.json()["error"]["code"]
    return result


class TestAccess:
    async def test_every_route_needs_sign_in_unless_listed(
        self, app: FastAPI, anonymous: httpx.AsyncClient
    ) -> None:
        paths = app.openapi()["paths"]
        checked = 0
        for path, operations in paths.items():
            if path in PUBLIC_PATHS or path == "/health":
                continue
            for method in operations:
                response = await anonymous.request(method, re.sub(r"\{.*?\}", "x", path))
                assert response.status_code == 401, (method, path)
                checked += 1
        assert checked >= 9
        assert set(paths) >= PUBLIC_PATHS

    async def test_upload_is_refused_before_its_body_is_read(
        self, anonymous: httpx.AsyncClient
    ) -> None:
        read = 0

        async def body() -> AsyncGenerator[bytes]:
            nonlocal read
            read += 1
            yield b"x"

        response = await anonymous.post("/api/v1/spaces/x/documents", content=body())
        assert response.status_code == 401
        assert read <= 1  # the test transport reads one chunk ahead

    @pytest.mark.parametrize(
        ("origin", "status"),
        [("https://evil.example", 403), ("http://localhost:5173", 204), ("https://localhost", 204)],
    )
    async def test_other_websites_cannot_act_for_the_user(
        self, client: httpx.AsyncClient, origin: str, status: int
    ) -> None:
        response = await client.post(f"{AUTH}/logout", headers={"Origin": origin})
        assert response.status_code == status

    async def test_web_app_can_read_a_sign_in_error(self, anonymous: httpx.AsyncClient) -> None:
        origin = "http://localhost:5173"
        response = await anonymous.get(f"{AUTH}/me", headers={"Origin": origin})
        assert response.status_code == 401
        assert response.headers["access-control-allow-origin"] == origin
        assert response.headers["access-control-allow-credentials"] == "true"


class TestSignIn:
    async def test_me_and_logout(self, client: httpx.AsyncClient) -> None:
        stolen = dict(client.cookies)
        assert (await client.get(f"{AUTH}/me")).json()["email"] == EMAIL
        assert (await client.post(f"{AUTH}/logout")).status_code == 204
        assert not client.cookies
        client.cookies.update(stolen)  # ending a session makes copies of its cookie useless
        assert (await client.get(f"{AUTH}/me")).status_code == 401

    async def test_unknown_email_and_wrong_password_look_the_same(
        self, client: httpx.AsyncClient
    ) -> None:
        wrong = await post(client, "login", email=EMAIL, password="wrong")
        unknown = await post(client, "login", email="nobody@example.com", password="wrong")
        assert (wrong.status_code, wrong.json()) == (unknown.status_code, unknown.json())
        assert code(wrong) == "invalid_credentials"

    async def test_email_ignores_case(self, client: httpx.AsyncClient) -> None:
        response = await post(client, "login", email="ADA@Example.com", password=PASSWORD)
        assert response.status_code == 200

    async def test_password_guessing_is_slowed(self, client: httpx.AsyncClient) -> None:
        responses = [await post(client, "login", email=EMAIL, password="no") for _ in range(11)]
        # The sign-in by the fixture used one of the ten attempts.
        assert [r.status_code for r in responses] == [401] * 9 + [429] * 2
        assert int(responses[-1].headers["retry-after"]) > 0

    @pytest.mark.parametrize("password", ["short", "x" * 129, EMAIL])
    async def test_weak_passwords(self, anonymous: httpx.AsyncClient, password: str) -> None:
        response = await post(anonymous, "register", email=EMAIL, password=password)
        assert response.status_code == 422
        assert f'"{password}"' not in response.text

    async def test_database_holds_no_usable_secrets(
        self, client: httpx.AsyncClient, database: Engine
    ) -> None:
        with database.connect() as connection:
            stored = str(connection.execute(text("SELECT * FROM users, user_sessions")).all())
        assert "$argon2id$" in stored
        assert PASSWORD not in stored
        assert client.cookies["session"] not in stored


async def test_expired_sign_ins_are_removed(
    client: httpx.AsyncClient, worker: WorkerServices, database: Engine
) -> None:
    await worker.accounts.delete_expired()
    assert (await client.get(f"{AUTH}/me")).status_code == 200
    with database.begin() as connection:
        connection.execute(text("UPDATE user_sessions SET expires_at = '2020-01-01'"))
    assert (await client.get(f"{AUTH}/me")).status_code == 401
    await worker.accounts.delete_expired()
    assert count_rows(database, "user_sessions") == 0


async def test_an_outdated_password_hash_is_replaced(
    client: httpx.AsyncClient, database: Engine
) -> None:
    old = PasswordHash([Argon2Hasher(time_cost=1, memory_cost=1024)]).hash(PASSWORD)
    with database.begin() as connection:
        connection.execute(text("UPDATE users SET password_hash = :hash"), {"hash": old})
    assert (await post(client, "login", **ACCOUNT)).status_code == 200
    with database.connect() as connection:
        assert connection.scalar(text("SELECT password_hash FROM users")) != old
    assert (await post(client, "login", **ACCOUNT)).status_code == 200


class TestDeletingAnAccount:
    async def test_removes_everything(
        self,
        client: httpx.AsyncClient,
        session: str,
        upload: Upload,
        settings: Settings,
        database: Engine,
    ) -> None:
        await upload("rocks.txt", b"Volcanoes erupt")
        await ask(client, session, "Hi")
        assert (await post(client, "delete-account", password=PASSWORD)).status_code == 204
        assert "session" not in client.cookies
        tables = ("users", "user_sessions", "spaces", "documents", "document_chunks", "messages")
        assert [count_rows(database, table) for table in tables] == [0] * len(tables)
        assert list(settings.uploads_dir.iterdir()) == []
        assert (await post(client, "login", **ACCOUNT)).status_code == 401
        await sign_up(client)  # the address is free again

    async def test_needs_the_password(self, client: httpx.AsyncClient) -> None:
        assert code(await post(client, "delete-account", password="guess")) == "wrong_password"
        assert (await client.get(f"{AUTH}/me")).status_code == 200


class TestProduction:
    @pytest.fixture
    def settings(self, settings: Settings) -> Settings:
        return Settings.model_validate(
            settings.model_dump()
            | {
                "debug": False,
                "smtp_host": "mail.example.com",
                "smtp_from": "no-reply@example.com",
                "frontend_url": "https://app.example.com",
            }
        )

    @pytest.fixture
    async def verified(self, anonymous: httpx.AsyncClient, mailer: FakeMailer) -> httpx.AsyncClient:
        await post(anonymous, "register", **ACCOUNT)
        await post(anonymous, "verify-email", token=mailer.last_token())
        assert (await post(anonymous, "login", **ACCOUNT)).status_code == 200
        return anonymous

    async def test_sign_in_needs_a_verified_email(
        self, anonymous: httpx.AsyncClient, mailer: FakeMailer
    ) -> None:
        assert (await post(anonymous, "register", **ACCOUNT)).status_code == 202
        assert mailer.sent[0].to == EMAIL
        assert "https://app.example.com/verify-email#token=" in mailer.sent[0].body
        assert code(await post(anonymous, "login", **ACCOUNT)) == "email_not_verified"
        wrong = await post(anonymous, "login", email=EMAIL, password="wrong")
        assert code(wrong) == "invalid_credentials"

        token = mailer.last_token()
        assert (await post(anonymous, "verify-email", token=token)).status_code == 204
        assert code(await post(anonymous, "verify-email", token=token)) == "invalid_token"

        response = await post(anonymous, "login", **ACCOUNT)
        cookie = response.headers["set-cookie"].lower()
        assert cookie.startswith("__host-session=")
        assert all(flag in cookie for flag in ("httponly", "secure", "samesite=lax", "path=/"))
        assert "domain" not in cookie

    async def test_only_the_newest_link_works(
        self, anonymous: httpx.AsyncClient, mailer: FakeMailer
    ) -> None:
        await post(anonymous, "register", **ACCOUNT)
        old = mailer.last_token()
        await post(anonymous, "resend-verification", email=EMAIL)
        assert code(await post(anonymous, "verify-email", token=old)) == "invalid_token"
        response = await post(anonymous, "verify-email", token=mailer.last_token())
        assert response.status_code == 204

    async def test_registering_again_reveals_nothing(
        self, verified: httpx.AsyncClient, mailer: FakeMailer
    ) -> None:
        again = await post(verified, "register", email=EMAIL, password=NEW_PASSWORD)
        new = await post(verified, "register", email="new@example.com", password=NEW_PASSWORD)
        assert (again.status_code, again.json()) == (new.status_code, new.json())
        assert mailer.sent[-2].subject == "You already have an account"
        # And it does not change the password.
        assert (await post(verified, "login", **ACCOUNT)).status_code == 200

    async def test_reset_password(self, verified: httpx.AsyncClient, mailer: FakeMailer) -> None:
        await post(verified, "forgot-password", email=EMAIL)
        assert "https://app.example.com/reset-password#token=" in mailer.sent[-1].body
        token = mailer.last_token()

        # A reset link is not a verification link, and a weak password does not use it up.
        assert code(await post(verified, "verify-email", token=token)) == "invalid_token"
        weak = await post(verified, "reset-password", token=token, password="short")
        assert weak.status_code == 422

        done = await post(verified, "reset-password", token=token, password=NEW_PASSWORD)
        assert done.status_code == 204
        assert mailer.sent[-1].subject == "Your password was changed"
        assert (await verified.get(f"{AUTH}/me")).status_code == 401  # signed out everywhere
        again = await post(verified, "reset-password", token=token, password=NEW_PASSWORD)
        assert code(again) == "invalid_token"
        assert (await post(verified, "login", **ACCOUNT)).status_code == 401
        login = await post(verified, "login", email=EMAIL, password=NEW_PASSWORD)
        assert login.status_code == 200

    async def test_forgot_password_reveals_nothing(
        self, verified: httpx.AsyncClient, mailer: FakeMailer
    ) -> None:
        sent = len(mailer.sent)
        unknown = await post(verified, "forgot-password", email="nobody@example.com")
        assert len(mailer.sent) == sent
        known = await post(verified, "forgot-password", email=EMAIL)
        assert (unknown.status_code, unknown.json()) == (known.status_code, known.json())

    async def test_emails_to_one_address_are_limited(
        self, anonymous: httpx.AsyncClient, mailer: FakeMailer
    ) -> None:
        for _ in range(5):
            await post(anonymous, "forgot-password", email=EMAIL)
        assert (await post(anonymous, "forgot-password", email=EMAIL)).status_code == 429

    @pytest.mark.parametrize("name", ["verify-email", "reset-password"])
    async def test_expired_links_fail(
        self, anonymous: httpx.AsyncClient, mailer: FakeMailer, database: Engine, name: str
    ) -> None:
        await post(anonymous, "register", **ACCOUNT)
        if name == "reset-password":
            await post(anonymous, "forgot-password", email=EMAIL)
        with database.begin() as connection:
            connection.execute(text("UPDATE email_tokens SET expires_at = '2020-01-01'"))
        body = {"token": mailer.last_token(), "password": NEW_PASSWORD}
        assert code(await post(anonymous, name, **body)) == "invalid_token"

    async def test_api_docs_are_hidden(self, anonymous: httpx.AsyncClient) -> None:
        for path in ("/docs", "/redoc", "/openapi.json"):
            assert (await anonymous.get(path)).status_code == 404


class TestLocalMode:
    async def test_password_reset_works_too(
        self, client: httpx.AsyncClient, mailer: FakeMailer
    ) -> None:
        assert mailer.sent == []  # signing up needed no email
        await post(client, "forgot-password", email=EMAIL)
        body = {"token": mailer.last_token(), "password": NEW_PASSWORD}
        assert (await post(client, "reset-password", **body)).status_code == 204

    async def test_docs_are_available(self, anonymous: httpx.AsyncClient) -> None:
        assert (await anonymous.get("/docs")).status_code == 200
