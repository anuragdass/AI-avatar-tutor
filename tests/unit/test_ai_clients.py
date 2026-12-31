"""Which service each setting leads to, checked against a local server."""

import json
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread
from typing import Any

import pytest

from app.core.config import EMBEDDING_DIMENSIONS, Settings
from app.guardrails.moderation import Concern
from app.rag.clients import create_ai_clients
from app.rag.tinyasr import TinyASR


class Server(ThreadingHTTPServer):
    received: list[tuple[str, str, bytes]]

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.server_port}"


class _Handler(BaseHTTPRequestHandler):
    def do_POST(self) -> None:
        assert isinstance(self.server, Server)
        if "chunked" in self.headers.get("Transfer-Encoding", ""):
            body = b""
            while size := int(self.rfile.readline(), 16):
                body += self.rfile.read(size)
                self.rfile.readline()
            self.rfile.readline()
        else:
            body = self.rfile.read(int(self.headers["Content-Length"]))
        self.server.received.append((self.path, self.headers.get("Authorization", ""), body))
        vector = [0.5] * EMBEDDING_DIMENSIONS
        replies: dict[str, Any] = {
            "/openai/embeddings": {"data": [{"embedding": vector, "index": 0}], "model": "m"},
            "/ollama/api/embed": {"embeddings": [vector]},
            "/openai/audio/transcriptions": {"text": "from OpenAI"},
            "/ollama/v1/audio/transcriptions": {"text": "from Ollama"},
            "/openai/moderations": {
                "id": "1",
                "model": "m",
                "results": [
                    {
                        "flagged": True,
                        "categories": {"self-harm/intent": True},
                        "category_scores": {},
                        "category_applied_input_types": {},
                    }
                ],
            },
        }
        content = json.dumps(replies[self.path]).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(content)))
        self.end_headers()
        self.wfile.write(content)

    def log_message(self, format: str, *args: Any) -> None:
        pass


@pytest.fixture
def server() -> Iterator[Server]:
    server = Server(("127.0.0.1", 0), _Handler)
    server.received = []
    Thread(target=server.serve_forever, daemon=True).start()
    yield server
    server.shutdown()
    server.server_close()


def openai(server: Server, **values: Any) -> Settings:
    return Settings.model_validate(
        {"debug": True, "openai_api_key": "key", "openai_base_url": f"{server.url}/openai"} | values
    )


def local(server: Server, **values: Any) -> Settings:
    models = ("default_chat_model", "ingestion_model", "router_model", "transcription_model")
    return Settings.model_validate(
        dict.fromkeys(models, "ollama:gemma")
        | {
            "debug": True,
            "embedding_model": "ollama:embedder:4b",
            "ollama_base_url": f"{server.url}/ollama",
        }
        | values
    )


@pytest.mark.parametrize(
    ("settings", "path", "model"),
    [
        (openai, "/openai/embeddings", "text-embedding-3-small"),
        (local, "/ollama/api/embed", "embedder:4b"),
    ],
)
async def test_embeddings_fit_the_database(
    server: Server, settings: Any, path: str, model: str
) -> None:
    vector = await create_ai_clients(settings(server)).embeddings.aembed_query("Hi")
    assert len(vector) == EMBEDDING_DIMENSIONS
    [(called, _, body)] = server.received
    sent = json.loads(body)
    assert (called, sent["model"], sent["dimensions"]) == (path, model, EMBEDDING_DIMENSIONS)


@pytest.mark.parametrize(("settings", "text"), [(openai, "from OpenAI"), (local, "from Ollama")])
async def test_transcription(server: Server, settings: Any, text: str) -> None:
    assert await create_ai_clients(settings(server)).transcribe(b"mp3") == text


async def test_tinyasr_needs_no_service(server: Server) -> None:
    settings = local(server, transcription_model="tinyasr", tinyasr_dir=Path("/nowhere"))
    assert isinstance(create_ai_clients(settings).transcribe, TinyASR)


async def test_harm_checks_need_an_openai_key(server: Server) -> None:
    assert await create_ai_clients(openai(server)).moderate("text") is Concern.SELF_HARM
    server.received.clear()
    assert await create_ai_clients(local(server)).moderate("text") is None
    assert server.received == []


async def test_local_settings_never_call_openai(server: Server) -> None:
    clients = create_ai_clients(local(server))
    await clients.embeddings.aembed_query("Hi")
    await clients.transcribe(b"mp3")
    assert all(path.startswith("/ollama/") for path, _, _ in server.received)


async def test_the_local_embedding_model_leaves_room_for_the_chat_model(server: Server) -> None:
    """With Ollama's defaults the two push each other out of memory at every question."""
    await create_ai_clients(local(server)).embeddings.aembed_query("Hi")
    sent = json.loads(server.received[0][2])
    assert sent["options"]["num_ctx"] == 4096
    assert sent["keep_alive"] == 30 * 60
