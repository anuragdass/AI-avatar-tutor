# Using the API from a web app

Send every request with `credentials: "include"`. Signing in sets an HttpOnly cookie, so there is no
token to store. The web app needs these pages, which emails link to:

- `/verify-email#token=...` calls `POST /api/v1/auth/verify-email`.
- `/reset-password#token=...` calls `POST /api/v1/auth/reset-password`.
- `/forgot-password` calls `POST /api/v1/auth/forgot-password`.

## A conversation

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
   `language` (such as `Hindi`, to choose a voice), `token`, then `done` or `error`. On `error`,
   stop speaking. Speak the text through the connection. With OpenAI, send `response.create` with the text as the only `input` message, so that it reads the
   text and nothing else. This is a POST, so read it with `fetch`, not `EventSource`.
6. To show what an answer is based on, pass the `passages` of a source as `position` to
   `GET /api/v1/documents/{id}/passages`. `GET /api/v1/documents/{id}/file` returns the original file.
7. When the user interrupts, abort the request, which stops the model, and stop the speech. Then
   `PATCH /api/v1/sessions/{id}/messages/{message_id}` with `heard_chars`, the number of characters
   that were spoken. The tutor remembers only those.
8. To switch mode or provider, close the connection and create another. The session goes on.

Give each provider one small adapter with the same interface (connect, on user message, speak,
stop), chosen by `connection.provider`. Then changing provider does not affect the rest of the app.

Provider keys stay on the server.

## Errors

Errors look like `{"error": {"code", "message"}}`, except 413 (file too large), which is plain text.
