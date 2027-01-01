# AI Avatar Tutor: backend

[![CI](https://github.com/anuragdass/AI-avatar-tutor/actions/workflows/ci.yml/badge.svg)](https://github.com/anuragdass/AI-avatar-tutor/actions/workflows/ci.yml)
![Python 3.13](https://img.shields.io/badge/Python-3.13-3776AB)
![FastAPI](https://img.shields.io/badge/FastAPI-async-009688)
![LangChain](https://img.shields.io/badge/LangChain-RAG-1C3C3C)
![PostgreSQL](https://img.shields.io/badge/PostgreSQL-pgvector%20%2B%20BM25-4169E1)

A retrieval-augmented tutor. Upload documents, lectures or videos, then talk or write with a tutor that
teaches only from those files and shows the passage behind each answer.

It can use OpenAI, Anthropic and Google, or run completely on your own computer, including speech
recognition and the tutor's voice, without any API key.

[![A session with cited pages](https://raw.githubusercontent.com/anuragdass/AI-avatar-tutor-frontend/main/docs/images/chat.png)](https://github.com/anuragdass/AI-avatar-tutor-frontend)

The web app has [its own repository](https://github.com/anuragdass/AI-avatar-tutor-frontend), with more
screenshots.

**Contents:** [Highlights](#highlights) · [Architecture](#architecture) · [How RAG works](#how-rag-works) ·
[Providers](#providers) · [Run](#run) · [Safety](#safety-and-privacy) · [Develop](#develop)

## Highlights

- **Hybrid search:** meaning (pgvector) and keywords (BM25) in one SQL query, combined with reciprocal rank
  fusion. Exact terms are found as well as paraphrases.
- **Answers that can be checked:** each source leads to the exact passages and to the page, slide or second
  they come from. When nothing fits, the tutor says so.
- **Any provider:** chat models, embeddings, speech and video avatars sit behind small interfaces. Users can
  change the chat model in the middle of a conversation.
- **Real conversations:** replies stream, and an interruption stops the model. The tutor then remembers only
  the words that the user heard.
- **Documents, audio and video:** PDF, Word, PowerPoint, text, recordings, and what is shown on screen in a
  video.
- **Work that survives crashes:** slow jobs run in Celery, and files whose worker died are queued again.

## Architecture

```mermaid
flowchart LR
    web["Web app<br/>React"] -- "REST and<br/>streamed events" --> api["API<br/>FastAPI"]
    api --> pg[("PostgreSQL<br/>accounts, sessions,<br/>pgvector, BM25")]
    api --> redis[("Redis<br/>queue, locks,<br/>model list")]
    api --> speech["Speech in the container<br/>TinyASR, Kokoro"]
    api --> models["Chat and embedding models<br/>OpenAI, Anthropic,<br/>Google, Ollama"]
    redis --> docs["Document worker<br/>Celery"]
    redis --> quick["Quick worker<br/>Celery"]
    beat["Scheduler"] --> redis
    docs --> pg
    docs --> models
    quick --> pg
    quick --> models
```

| Container | What it does |
| --- | --- |
| `api` | Accounts, spaces, sessions, search and streamed replies. Migrates the database when it starts |
| `document-worker` | Makes uploads searchable. `DOCUMENT_WORKERS` sets how many run at once |
| `quick-worker` | Emails, summaries of long sessions and the scheduled jobs, so they never wait behind a long video |
| `scheduler` | Starts the scheduled jobs: requeue lost files, refresh the model list, delete expired sign-ins and unused files |
| `postgres`, `redis` | One database for records and search. Redis for the queue, locks and the model list |

The code is in layers: `app/api` (HTTP) calls `app/services` (rules), which use `app/db` (queries),
`app/rag` (reading and search) and `app/llm` and `app/providers` (external AI).

A **space** holds the files for one subject and any number of **sessions**. A session is one saved
conversation: reopen it and the tutor remembers it, or start a new one for a fresh beginning.

## How RAG works

### From a file to searchable text

```mermaid
flowchart LR
    up["Upload"] --> kind{"Kind"}
    kind -- "PDF, Word, slides, text" --> text["Extract text<br/>with its page or slide"]
    kind -- "Audio, video" --> cut["Cut at pauses,<br/>write down the speech"]
    kind -- "Video" --> frames["Describe what<br/>is on screen"]
    text --> clean["Remove card numbers,<br/>SSNs and secret keys"]
    cut --> clean
    frames --> clean
    clean --> chunk["Split into passages<br/>1,000 characters, 150 overlap"]
    chunk --> embed["Embed"]
    chunk --> sum["Summarize"]
    embed --> save[("Save all at once:<br/>the file is ready")]
    sum --> save
```

### From a question to an answer

```mermaid
flowchart LR
    q["Question"] --> route["Router model<br/>action, search query, language"]
    q --> check["Harm check"]
    route --> meaning["By meaning<br/>pgvector, best 50"]
    route --> words["By keywords<br/>BM25, best 50"]
    meaning --> rrf["Reciprocal<br/>rank fusion"]
    words --> rrf
    rrf --> enough{"Good enough?"}
    enough -- "no" --> no["Say that the files<br/>do not cover it"]
    enough -- "yes, best 6" --> llm["Chosen chat model"]
    llm --> out["Streamed answer<br/>and its sources"]
    check -- "safe" --> out
```

The choices behind it:

- **A router before the search.** A fast model decides whether a message needs the files, asks about the
  conversation or is off topic. It also turns "explain the second one" into a complete search query.
- **Ranks, not scores.** A cosine similarity and a BM25 score cannot be compared. Reciprocal rank fusion
  combines only the two orders.
- **Exact vector search.** A search covers one space, so comparing every passage in it is fast and never
  misses a match, as an approximate index can.
- **A head start.** With cloud models the answer is drafted while the router and the harm check still run.
  Nothing is sent before both have finished.
- **Memory with a limit.** The newest messages stay word for word. Older ones are folded into a summary by a
  worker, so no reply waits for it.
- **Changing the embedding model is safe.** Vectors from different models cannot be compared, so a scheduled
  job processes the files again.

Known limits and the next steps are in [docs/rag-improvements.md](docs/rag-improvements.md).

## Providers

Each kind of AI service has an interface, and settings in `.env` choose what is used. Adding a provider means
writing one class and listing it in a registry.

| For | Cloud | On your computer | Set with |
| --- | --- | --- | --- |
| Chat model | OpenAI, Anthropic, Google | Ollama | Users choose. `DEFAULT_CHAT_MODEL` |
| Router, reading files | OpenAI, Anthropic, Google | Ollama | `ROUTER_MODEL`, `INGESTION_MODEL` |
| Embeddings | OpenAI | Ollama | `EMBEDDING_MODEL` |
| Speech to text | OpenAI | TinyASR, Ollama | `TRANSCRIPTION_MODEL` |
| The tutor's voice | OpenAI Realtime, ElevenLabs | Kokoro, always included | `DEFAULT_AUDIO_PROVIDER` for the cloud |
| Video avatar | Anam, LiveAvatar | | `DEFAULT_VIDEO_PROVIDER` |

They can be mixed, for example Claude for the answers, a local model for the search and TinyASR for
lectures:

```sh
DEFAULT_CHAT_MODEL=anthropic:claude-sonnet-5-6
EMBEDDING_MODEL=ollama:qwen3-embedding:4b
TRANSCRIPTION_MODEL=tinyasr
```

- Only providers with a key are offered. Keys stay on the server: for live voice and video, the browser gets
  short-lived tokens.
- The model list comes from each provider and refreshes every hour. It leaves out models that cannot see images
  or return structured JSON, which the tutor needs, and models being retired.
- To add a chat provider, see `LLMProvider` in `app/llm/base.py`. For voice or video, see `SessionProvider` in
  `app/providers/base.py`.

**Status:** the local setup is tested from end to end with real models. The cloud voice and video providers are
tested against stand-ins for their APIs, and the web app does not connect to them yet. It uses the built-in
voice.

## Run

With an OpenAI key:

```sh
cp .env.example .env          # add your key
docker compose up --build     # API docs: http://localhost:8000/docs
```

Set `API_PORT` if port 8000 is taken. Then start the
[web app](https://github.com/anuragdass/AI-avatar-tutor-frontend).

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

## Safety and privacy

- Passwords are hashed with Argon2id, sessions are HttpOnly cookies, and each request is checked against the owner of the
  data. A test tries every route with an ID as another user.
- Card numbers, US social security numbers and secret keys are removed from file text and messages, and
  emails and phone numbers from messages, before a chat model or the search sees them.
- Text from files is marked as content and never placed in the system prompt, against prompt injection.
- OpenAI's moderation model checks each message and reply. If it is down, lessons continue.
- Deleting a file also deletes its passages. Saved answers keep only its name and the places they used.
- Each user has limits on messages, uploads, storage and voice. See `app/core/config.py`.

## Develop

```sh
docker compose build test test-postgres
docker compose run --rm test                       # tests, in parallel
docker compose run --rm test ruff check .
docker compose run --rm test mypy
docker compose run --rm test \
  sh -c "alembic upgrade head && alembic revision --autogenerate -m 'describe the change'"
```

More than 360 tests run against a real PostgreSQL and Redis, with stand-ins for the AI services, so they cost
nothing. Never edit a migration by hand. Rebuild the `test` image after changing dependencies.

To build another client, see the [API guide](docs/api-guide.md).
