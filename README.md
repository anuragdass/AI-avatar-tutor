# AI Avatar Tutor: backend

Upload documents, audio or video, then talk with an avatar that teaches only from those files.
FastAPI and LangChain run the tutor, OpenAI supplies the models, and Anam supplies the avatar's
voice and face. The frontend lives in a separate repository.

## Run

```sh
cp .env.example .env          # add your OpenAI and Anam keys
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

## Using it from the frontend

1. `POST /api/v1/avatar/session` returns a token for Anam's `createClient(token)`.
2. When the user speaks or types, `POST /api/v1/chat/stream` with the conversation so far. Send an
   empty `messages` list to have the tutor open the session.
3. The reply is a stream of server-sent events: `sources`, `token`, then `done` or `error`. Pass
   each `token` to Anam's talk stream. This is a POST, so read it with `fetch`, not `EventSource`.
4. When the user interrupts, abort the request, which stops the model. In the next request, send
   the tutor's cut-off message with `"interrupted": true` and only the words that were spoken.

Errors look like `{"error": {"code", "message"}}`, except 413 (file too large), which is plain text.
