# AI Avatar Tutor: backend

Upload documents, audio or video, then talk with a tutor that teaches only from those files. The
user chooses a voice-only or a video tutor. The frontend lives in a separate repository.

## Run

```sh
cp .env.example .env          # add your provider keys
docker compose up --build     # API docs: http://localhost:8000/docs
```

Set `API_PORT` if port 8000 is taken. There is no login, so the API listens on this computer only.
Do not expose it.

## Develop

```sh
docker compose build test
docker compose run --rm test                       # tests, in parallel
docker compose run --rm test ruff check .
docker compose run --rm test mypy
docker compose run --rm -e DATA_DIR=/tmp/db test \
  sh -c "alembic upgrade head && alembic revision --autogenerate -m 'describe the change'"
```

Rebuild the `test` image after changing dependencies.

## Providers

`AUDIO_PROVIDER` and `VIDEO_PROVIDER` choose who hears and speaks in each mode. To add one,
implement `SessionProvider` (`app/providers/base.py`) and list it in `app/providers/registry.py`.

## Using it from the frontend

1. `GET /api/v1/tutor/modes` lists `audio` and `video` and whether each is available. Use it for the
   toggle.
2. `POST /api/v1/tutor/sessions` with `{"mode": "audio"}` or `{"mode": "video"}` returns `provider`
   and a short-lived `token`. The browser uses the token to connect to that provider directly.
3. When the user speaks or types, `POST /api/v1/chat/stream` with the conversation so far. Send an
   empty `messages` list to have the tutor open the session. This is the same in both modes.
4. The reply is a stream of server-sent events: `sources`, `token`, then `done` or `error`. Speak
   the text through the session. This is a POST, so read it with `fetch`, not `EventSource`.
5. When the user interrupts, abort the request, which stops the model, and stop the speech. In the
   next request, send the tutor's cut-off message with `"interrupted": true` and only the words
   that were spoken.
6. To switch mode, end the session and create another. The conversation carries over, because the
   browser sends it with each message.

Give each provider one small adapter with the same interface (connect, on user message, speak,
stop), chosen by the `provider` field. Then changing provider does not affect the rest of the app.

Provider keys stay on the server. There are no user accounts yet.

Errors look like `{"error": {"code", "message"}}`, except 413 (file too large), which is plain text.
