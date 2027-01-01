# AI Avatar Tutor: backend

Upload documents, audio or video, then talk with a tutor that teaches only from those files. The
user chooses a voice-only or a video tutor. The frontend lives in a separate repository.

- **Spaces** hold what a user studies: documents, and any number of **sessions**. A session is one
  saved conversation. Reopen it and the tutor remembers it. Start a new one and it begins fresh.
- **Hybrid search** finds passages by meaning (pgvector) and by keywords (BM25), and combines both
  with reciprocal rank fusion. Answers name their sources.
- **Speech recognition in 30 MB:** [TinyASR](https://github.com/dkaraush/tinyasr) can turn recorded
  lectures into text inside the worker, with no API key and without sending the audio anywhere.
- **Cloud or local models:** OpenAI, Anthropic and Google, or [Ollama](https://ollama.com) on your
  own computer.

## Run

```sh
cp .env.example .env          # add your OpenAI key
docker compose up --build     # API docs: http://localhost:8000/docs
```

This starts the API, two Celery workers, the scheduler, Redis and PostgreSQL. Set `API_PORT` if port 8000
is taken. The interactive API docs are available only with `DEBUG=true`.

### Without any API key

Run the models on your own computer with [Ollama](https://ollama.com):

```sh
ollama pull gemma4:e4b            # chat, and reading images
ollama pull qwen3-embedding:4b    # search by meaning
```

Then put this in `.env`, and leave the API keys empty:

```sh
DEBUG=true
OLLAMA_BASE_URL=http://host.docker.internal:11434
DEFAULT_CHAT_MODEL=ollama:gemma4:e4b
INGESTION_MODEL=ollama:gemma4:e4b
ROUTER_MODEL=ollama:gemma4:e4b
EMBEDDING_MODEL=ollama:qwen3-embedding:4b
TRANSCRIPTION_MODEL=tinyasr
```

Both models together use about 13 GB of memory. On a MacBook with an M1 Pro and 32 GB, the tutor
starts to answer after about 4 seconds (median in two test sessions). Uploading many long files is
slow. Any other Ollama model that can read images works too.

Voice sessions work too: TinyASR hears the user and Kokoro speaks for the tutor. Video still needs one
of its providers. Harm checks are off without an OpenAI key, so production requires one.

### Speech recognition

`TRANSCRIPTION_MODEL=tinyasr` uses TinyASR for uploads and voice sessions. The image includes English, Spanish, Italian, Portuguese,
Hindi, Marathi and Urdu. For other languages, add their models and build again:

```sh
docker compose build --build-arg TINYASR_MODELS="en-es-it-pt hi-mr-ur fr-de"
```

On the same MacBook, inside Docker, it works about 12 times faster than real time. Expect mistakes in
rare words: in a short test it wrote "glucocene" for "glucose and". A recording in a language without a
model is refused, not guessed.

### The tutor's voice

[Kokoro](https://huggingface.co/hexgrad/Kokoro-82M) speaks English, Spanish, French, Hindi, Italian and
Portuguese. It runs inside the API and needs about 400 MB of memory. On the same MacBook, a sentence of 5
seconds takes about 1 second. Its model is Apache-2.0, but it uses espeak-ng, which is GPL-3.0. Check
what that means for you before you give the Docker image to others.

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
| `quick-worker` | Emails, summaries of long sessions, and the scheduled jobs |
| `scheduler` | Starts the scheduled jobs: requeue lost files, refresh the model list, delete expired sign-ins and unused files |

## Guardrails

- A small model routes each message first. Off-topic requests get a fixed reply.
- Card numbers, US social security numbers and secret keys are removed from file text and messages, and
  emails and phone numbers from messages, before a chat model or the search sees them.
- Text from files is marked as content and never placed in the system prompt.
- OpenAI's moderation model checks each message and reply. If it is down, lessons continue.
- Each user has limits on messages, uploads, storage and voice connections. See `app/core/config.py`.

Planned search improvements are in [docs/rag-improvements.md](docs/rag-improvements.md).

## Develop

```sh
docker compose build test test-postgres
docker compose run --rm test                       # tests, in parallel
docker compose run --rm test ruff check .
docker compose run --rm test mypy
docker compose run --rm test \
  sh -c "alembic upgrade head && alembic revision --autogenerate -m 'describe the change'"
```

Tests use fake AI services and their own database, so they cost nothing. Never edit a migration by
hand. Rebuild the `test` image after changing dependencies.

## Providers

Users choose a chat model, and a voice or video provider. Only providers with a key in `.env` are
available. Voices, avatars and defaults are settings in `app/core/config.py`.

| For | Providers | To add one |
| --- | --- | --- |
| Chat model | OpenAI, Anthropic, Google, Ollama | `LLMProvider` in `app/llm/base.py`, list it in `registry.py` |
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
2. Create a space with `POST /api/v1/spaces`, upload files to `/api/v1/spaces/{id}/documents`, and
   start a session with `POST /api/v1/spaces/{id}/sessions`. To continue an older session, load its
   history from `GET /api/v1/sessions/{id}/messages`.
3. For voice without a provider, detect speech in the browser and send each recording as WAV to
   `POST /api/v1/tutor/transcriptions`. Send the `text` as a message (step 4). Get each sentence of
   the reply as WAV from `POST /api/v1/tutor/speech`, and play it in the page, so that the browser can
   remove it from what the microphone hears. Transcriptions use `TRANSCRIPTION_MODEL`. Or use a provider:
   `POST /api/v1/tutor/connections` with `{"mode": "audio", "provider": "elevenlabs"}` returns a
   `connection` with short-lived tokens. The browser uses them to connect to that provider directly.
4. When the user speaks or types, `POST /api/v1/sessions/{id}/messages` with `content`, the chosen
   `model` and a new `id` (a UUID). Send only the new message: the server keeps the history. To
   retry, send the same `id` again. In a new session, leave out `content` to have the tutor open it.
5. The reply is a stream of server-sent events: `started` with the ID of the tutor's message, `sources`,
   `language` (such as `Hindi`, to choose a voice), `token`, then `done` or `error`. On `error`, stop speaking. Speak the text through the connection.
   With OpenAI, send `response.create` with the text as the only `input` message, so that it reads the
   text and nothing else. This is a POST, so read it with `fetch`, not `EventSource`.
6. When the user interrupts, abort the request, which stops the model, and stop the speech. Then
   `PATCH /api/v1/sessions/{id}/messages/{message_id}` with `heard_chars`, the number of characters
   that were spoken. The tutor remembers only those.
7. To switch mode or provider, close the connection and create another. The session goes on.

Give each provider one small adapter with the same interface (connect, on user message, speak,
stop), chosen by `connection.provider`. Then changing provider does not affect the rest of the app.

Provider keys stay on the server.

Errors look like `{"error": {"code", "message"}}`, except 413 (file too large), which is plain text.
