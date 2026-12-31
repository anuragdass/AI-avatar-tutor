"""Runs the real provider SDKs against a local server, to check what is really sent."""

import json
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread
from typing import Any

import pytest

from app.core.config import Settings
from app.llm.base import LLMProvider, lowest_effort
from app.llm.registry import create_llm_providers
from app.services.chat import TurnPlan


def _claude(model_id: str, *, images: bool = True, lifecycle: str = "active") -> dict[str, Any]:
    return {
        "id": model_id,
        "type": "model",
        "display_name": model_id.title(),
        "created_at": "2026-12-21T00:00:00Z",
        "lifecycle": lifecycle,
        "capabilities": {
            "image_input": {"supported": images},
            "structured_outputs": {"supported": True},
        },
    }


def _gemini(name: str, method: str = "generateContent") -> dict[str, Any]:
    return {"name": f"models/{name}", "displayName": name, "supportedGenerationMethods": [method]}


MODEL_LISTS: dict[str, dict[str, Any]] = {
    "/openai/models": {
        "object": "list",
        "data": [
            {"id": model_id, "object": "model", "created": 1, "owned_by": "openai"}
            for model_id in (
                "gpt-6.1-terra",
                "gpt-6.1-terra-healthcare",
                "gpt-4o",
                "text-embedding-3-small",
                "unheard-of",
            )
        ],
    },
    "/anthropic/v1/models": {
        "data": [
            _claude("claude-opus-5-6"),
            _claude("claude-newer-than-langchain"),
            _claude("claude-text-only", images=False),
            _claude("claude-old", lifecycle="deprecated"),
        ],
        "has_more": False,
        "first_id": "claude-opus-5-6",
        "last_id": "claude-old",
    },
    "/google/v1beta/models": {
        "models": [
            _gemini("gemini-4-neon"),
            _gemini("gemini-embedding-2", "embedContent"),
            _gemini("lyria-3-pro-preview"),
        ]
    },
}


OLLAMA_CAPABILITIES = {
    "gemma4:e4b": ["completion", "vision", "audio"],
    "text-only:8b": ["completion"],
    "qwen3-embedding:4b": ["embedding"],
}
MODEL_LISTS["/ollama/api/tags"] = {"models": [{"model": name} for name in OLLAMA_CAPABILITIES]}


class StubServer(ThreadingHTTPServer):
    sent: list[dict[str, Any]]


class _Handler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        self._reply(200, MODEL_LISTS[self.path.split("?")[0]])

    def do_POST(self) -> None:
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path == "/ollama/api/show":
            self._reply(200, {"capabilities": OLLAMA_CAPABILITIES[body["model"]], "model_info": {}})
            return
        assert isinstance(self.server, StubServer)
        self.server.sent.append(body)
        self._reply(400, {"error": {"message": "stub", "type": "invalid_request_error"}})

    def _reply(self, status: int, body: dict[str, Any]) -> None:
        content = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(content)))
        self.end_headers()
        self.wfile.write(content)

    def log_message(self, format: str, *args: Any) -> None:
        pass


@pytest.fixture
def stub() -> Iterator[StubServer]:
    server = StubServer(("127.0.0.1", 0), _Handler)
    server.sent = []
    Thread(target=server.serve_forever, daemon=True).start()
    yield server
    server.shutdown()
    server.server_close()


@pytest.fixture
def providers(stub: StubServer) -> dict[str, LLMProvider]:
    url = f"http://127.0.0.1:{stub.server_port}"
    values: dict[str, Any] = {"debug": True}
    for name in ("openai", "anthropic", "google"):
        values |= {f"{name}_api_key": "test", f"{name}_base_url": f"{url}/{name}"}
    values["ollama_base_url"] = f"{url}/ollama"
    settings = Settings.model_validate(values)
    return {provider.name: provider for provider in create_llm_providers(settings)}


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("openai", ["gpt-6.1-terra"]),
        ("anthropic", ["claude-opus-5-6", "claude-newer-than-langchain"]),
        ("google", ["gemini-4-neon"]),
        ("ollama", ["gemma4:e4b"]),
    ],
)
async def test_lists_only_models_that_suit_the_tutor(
    providers: dict[str, LLMProvider], name: str, expected: list[str]
) -> None:
    assert [model.id for model in await providers[name].list_models()] == expected


def test_only_a_local_model_answers_one_by_one(providers: dict[str, LLMProvider]) -> None:
    one_by_one = [name for name, p in providers.items() if not p.answers_in_parallel]
    assert one_by_one == ["ollama"]


async def _plan(provider: LLMProvider, model_id: str) -> None:
    planner = provider.create(model_id).with_structured_output(TurnPlan, method="json_schema")
    with pytest.raises(Exception, match="stub"):
        await planner.ainvoke("Hi", **provider.user_options("tag"))


async def test_openai_request(providers: dict[str, LLMProvider], stub: StubServer) -> None:
    await _plan(providers["openai"], "gpt-6.1-terra")
    [sent] = stub.sent
    assert sent["store"] is False
    assert sent["safety_identifier"] == "tag"
    assert sent["reasoning"]["effort"] == "none"
    assert sent["text"]["format"]["type"] == "json_schema"


async def test_anthropic_request(providers: dict[str, LLMProvider], stub: StubServer) -> None:
    await _plan(providers["anthropic"], "claude-opus-5-6")
    [sent] = stub.sent
    assert sent["output_config"]["effort"] == "low"
    assert sent["metadata"] == {"user_id": "tag"}
    assert sent["output_config"]["format"]["type"] == "json_schema"
    # Current Claude models refuse both of these.
    assert "tool_choice" not in sent
    assert "temperature" not in sent


async def test_google_request(providers: dict[str, LLMProvider], stub: StubServer) -> None:
    await _plan(providers["google"], "gemini-4-neon")
    config = stub.sent[0]["generationConfig"]
    assert config["thinkingConfig"]["thinking_level"] == "LOW"
    assert config["responseMimeType"] == "application/json"


async def test_ollama_request(providers: dict[str, LLMProvider], stub: StubServer) -> None:
    await _plan(providers["ollama"], "gemma4:e4b")
    [sent] = stub.sent
    assert sent["think"] is False
    assert sent["options"]["num_ctx"] >= 16_000  # the default would drop the tutor's rules
    assert "action" in sent["format"]["properties"]


@pytest.mark.parametrize(
    ("levels", "expected"),
    [(["high", "low", "none"], "none"), (["minimal", "high"], "minimal"), ([], None)],
)
def test_lowest_effort(levels: list[str], expected: str | None) -> None:
    assert lowest_effort({"reasoning_effort_levels": levels}) == expected
