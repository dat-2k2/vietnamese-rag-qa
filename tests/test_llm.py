import json

import httpx
import pytest

from vnrag.config import Settings
from vnrag.llm import clients
from vnrag.llm.clients import LLMError, OllamaClient, OpenAICompatibleClient, build_llm


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    monkeypatch.setattr(clients.time, "sleep", lambda _: None)


def ollama(handler):
    return OllamaClient(
        "http://ollama", "gemma3:4b", timeout_s=1, max_tokens=10, num_ctx=2048,
        transport=httpx.MockTransport(handler),
    )  # fmt: skip


def openai(handler, key="secret"):
    return OpenAICompatibleClient(
        "http://api/v1",
        key,
        "m",
        timeout_s=1,
        max_tokens=10,
        transport=httpx.MockTransport(handler),
    )


def test_ollama_request_and_thinking_removal():
    seen = {}

    def handler(request):
        seen.update(json.loads(request.content), path=request.url.path)
        return httpx.Response(200, json={"message": {"content": "hmm</think>\nXin chào"}})

    assert ollama(handler).complete("s", "u", json_mode=True) == "Xin chào"
    assert seen["path"] == "/api/chat"
    assert seen["format"] == "json"
    assert seen["options"]["temperature"] == 0


def test_openai_request_uses_bearer_key_and_v1_path():
    def handler(request):
        assert request.headers["authorization"] == "Bearer secret"
        assert request.url.path == "/v1/chat/completions"
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})

    assert openai(handler).complete("s", "u") == "ok"


def test_transient_error_is_retried():
    replies = iter([httpx.Response(503), httpx.Response(200, json={"message": {"content": "ok"}})])
    assert ollama(lambda _: next(replies)).complete("s", "u") == "ok"


@pytest.mark.parametrize(
    "response",
    [
        httpx.Response(400, text="bad"),
        httpx.Response(503),
        httpx.Response(200, json={}),
        httpx.Response(200, text="x"),
    ],
)
def test_bad_responses_become_llm_errors(response):
    with pytest.raises(LLMError):
        ollama(lambda _: response).complete("s", "u")
    with pytest.raises(LLMError):
        openai(lambda _: response).complete("s", "u")


@pytest.mark.parametrize("error", [httpx.ConnectError("down"), httpx.ReadTimeout("slow")])
def test_network_failures_become_llm_errors(error):
    def handler(_):
        raise error

    with pytest.raises(LLMError):
        ollama(handler).complete("s", "u")
    assert not ollama(handler).is_ready()
    assert not openai(handler).is_ready()


def test_ollama_is_ready_only_when_the_model_is_pulled():
    def tags(*names):
        return lambda _: httpx.Response(200, json={"models": [{"name": n} for n in names]})

    assert ollama(tags("gemma3:4b")).is_ready()
    assert not ollama(tags("other:1b")).is_ready()


def test_backend_is_selected_by_settings():
    assert build_llm(Settings(_env_file=None)).name == "ollama/gemma3:4b"
    openai_settings = Settings(_env_file=None, llm_backend="openai", openai_model="x")
    assert build_llm(openai_settings).name == "openai/x"
