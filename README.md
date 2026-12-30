# AI Avatar Tutor: backend

Upload documents, audio or video, then talk with a tutor that teaches only from those files. The
user chooses a voice-only or a video tutor. The frontend lives in a separate repository.

## Run

```sh
cp .env.example .env          # add your OpenAI key
docker compose up --build     # API docs: http://localhost:8000/docs
```

This starts the API, two Celery workers, the scheduler, Redis and Chroma. Set `API_PORT` if port 8000
is taken. The interactive API docs are available only with `DEBUG=true`.

## Local and production

| | `DEBUG=true` (local) | `DEBUG=false` (production, the default) |
|---|---|---|
| New accounts | Can sign in at once | Must confirm their email address |
| Emails | Written to the `quick-worker` log | Sent by SMTP, which is required |
| Session cookie | Works over HTTP | HTTPS only |
| API docs | `/docs` | Off |

In production, put a reverse proxy with HTTPS in front of the container and fill in the production
section of `.env`. The web app and the API must share a parent domain, for example
`app.example.com` and `api.example.com`, or browsers will not send the session cookie.

## Background jobs

Slow work runs in Celery (`app/jobs`), never in the API:

| Container | Jobs |
|---|---|
| `document-worker` | Makes uploads searchable. `DOCUMENT_WORKERS` sets how many run at once |
| `quick-worker` | Emails, and the scheduled jobs |
| `scheduler` | Starts the scheduled jobs: requeue lost files, refresh the model list, delete expired sign-ins |

## Guardrails

- A small model routes each message first. Off-topic requests get a fixed reply.
- Card numbers, US social security numbers and secret keys are removed from file text and messages, and
  emails and phone numbers from messages, before a chat model or the search sees them.
- Text from files is marked as content and never placed in the system prompt.
- OpenAI's moderation model checks each message and reply. If it is down, lessons continue.
- Each user has limits on messages, uploads and sessions. See `app/core/config.py`.

Planned search improvements are in [docs/rag-improvements.md](docs/rag-improvements.md).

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

Users choose a chat model, and a voice or video provider. Only providers with a key in `.env` are
available. Voices, avatars and defaults are settings in `app/core/config.py`.

| For | Providers | To add one |
| --- | --- | --- |
| Chat model | OpenAI, Anthropic, Google | `LLMProvider` in `app/llm/base.py`, list it in `registry.py` |
| Voice | OpenAI, ElevenLabs | `SessionProvider` in `app/providers/base.py`, list it in `registry.py` |
| Video | Anam, LiveAvatar | the same |

The model list comes from each provider and refreshes every hour. It leaves out models that cannot
see images or return structured JSON, which the tutor needs, and models being retired. For OpenAI
and Google, a brand-new model appears once the installed LangChain package knows it.

## Using it from the frontend

Send every request with `credentials: "include"`. Signing in sets an HttpOnly cookie, so there is no
token to store. The web app needs these pages, which emails link to:

- `/verify-email#token=...` calls `POST /api/v1/auth/verify-email`.
- `/reset-password#token=...` calls `POST /api/v1/auth/reset-password`.
- `/forgot-password` calls `POST /api/v1/auth/forgot-password`.

Then, for a conversation:

1. `GET /api/v1/models` lists the chat models, and `GET /api/v1/tutor/modes` lists the providers for
   `audio` and `video`. Use them for the dropdowns and the toggle. A mode whose `default` is null is
   not available.
2. `POST /api/v1/tutor/sessions` with `{"mode": "audio", "provider": "elevenlabs"}` returns a
   `connection` with short-lived tokens. The browser uses them to connect to that provider directly.
3. When the user speaks or types, `POST /api/v1/chat/stream` with the chosen `model` and the
   conversation so far. The model can change at any message. Send an empty `messages` list to have
   the tutor open the session. This is the same in both modes.
4. The reply is a stream of server-sent events: `sources`, `token`, then `done` or `error`. On
   `error`, stop speaking. Speak the text through the session. With OpenAI, send `response.create`
   with the text as the only `input` message, so that it reads the text and nothing else. This is a POST, so read it with `fetch`, not `EventSource`.
5. When the user interrupts, abort the request, which stops the model, and stop the speech. In the
   next request, send the tutor's cut-off message with `"interrupted": true` and only the words
   that were spoken.
6. To switch mode or provider, end the session and create another. The conversation carries over, because the
   browser sends it with each message.

Give each provider one small adapter with the same interface (connect, on user message, speak,
stop), chosen by `connection.provider`. Then changing provider does not affect the rest of the app.

Provider keys stay on the server.

Errors look like `{"error": {"code", "message"}}`, except 413 (file too large), which is plain text.
