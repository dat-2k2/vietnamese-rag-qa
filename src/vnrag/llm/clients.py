"""Pluggable LLM backends: Ollama (local, default) and any OpenAI-compatible API."""

import re
import time
from typing import Any, Protocol

import httpx

from vnrag.config import Settings

# Some reasoning models omit the opening tag, so everything up to the last closing tag goes.
_THINKING = re.compile(r"^.*</think>", re.DOTALL)
_RETRYABLE = {408, 429, 500, 502, 503, 504}


class LLMError(RuntimeError):
    """The model backend is unreachable or returned an unusable response."""


class LLMClient(Protocol):
    @property
    def name(self) -> str: ...
    def complete(self, system: str, user: str, *, json_mode: bool = False) -> str: ...
    def is_ready(self) -> bool: ...


def _post(client: httpx.Client, url: str, body: dict[str, Any], attempts: int = 3) -> Any:
    """POST with exponential backoff on connection errors and transient statuses."""
    for attempt in range(1, attempts + 1):
        try:
            response = client.post(url, json=body)
            if response.status_code not in _RETRYABLE or attempt == attempts:
                response.raise_for_status()
                return response.json()
        except httpx.HTTPStatusError as exc:
            detail = exc.response.text[:200]
            raise LLMError(f"LLM returned {exc.response.status_code}: {detail}") from exc
        except httpx.TimeoutException as exc:
            raise LLMError("LLM timed out") from exc
        except httpx.TransportError as exc:
            if attempt == attempts:
                raise LLMError(f"LLM is unreachable: {exc}") from exc
        except ValueError as exc:
            raise LLMError("LLM returned invalid JSON") from exc
        time.sleep(0.5 * 2 ** (attempt - 1))
    raise AssertionError("unreachable")


class OllamaClient:
    def __init__(
        self,
        base_url: str,
        model: str,
        *,
        timeout_s: float,
        max_tokens: int,
        num_ctx: int,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self._client = httpx.Client(base_url=base_url, timeout=timeout_s, transport=transport)
        self._model, self._max_tokens, self._num_ctx = model, max_tokens, num_ctx

    @property
    def name(self) -> str:
        return f"ollama/{self._model}"

    def complete(self, system: str, user: str, *, json_mode: bool = False) -> str:
        body: dict[str, Any] = {
            "model": self._model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "stream": False,
            "keep_alive": "30m",
            "options": {
                "temperature": 0,
                "seed": 0,
                "num_predict": self._max_tokens,
                "num_ctx": self._num_ctx,
            },
        }
        if json_mode:
            body["format"] = "json"
        data = _post(self._client, "/api/chat", body)
        try:
            return _THINKING.sub("", data["message"]["content"]).strip()
        except (KeyError, TypeError) as exc:
            raise LLMError("unexpected Ollama response") from exc

    def is_ready(self) -> bool:
        """True when the server is up and the configured model has been pulled."""
        try:
            response = self._client.get("/api/tags", timeout=3)
            response.raise_for_status()
            names = {model["name"] for model in response.json()["models"]}
        except (httpx.HTTPError, KeyError, ValueError):
            return False
        return self._model in names or f"{self._model}:latest" in names


class OpenAICompatibleClient:
    def __init__(
        self,
        base_url: str,
        api_key: str,
        model: str,
        *,
        timeout_s: float,
        max_tokens: int,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self._client = httpx.Client(
            base_url=base_url, headers=headers, timeout=timeout_s, transport=transport
        )
        self._model, self._max_tokens = model, max_tokens

    @property
    def name(self) -> str:
        return f"openai/{self._model}"

    def complete(self, system: str, user: str, *, json_mode: bool = False) -> str:
        body: dict[str, Any] = {
            "model": self._model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "temperature": 0,
            "max_tokens": self._max_tokens,
        }
        if json_mode:
            body["response_format"] = {"type": "json_object"}
        data = _post(self._client, "chat/completions", body)
        try:
            return _THINKING.sub("", data["choices"][0]["message"]["content"]).strip()
        except (KeyError, IndexError, TypeError) as exc:
            raise LLMError("unexpected OpenAI-compatible response") from exc

    def is_ready(self) -> bool:
        try:
            return self._client.get("models", timeout=5).is_success
        except httpx.HTTPError:
            return False


def build_llm(settings: Settings, *, ollama_model: str | None = None) -> LLMClient:
    if settings.llm_backend == "openai":
        return OpenAICompatibleClient(
            settings.openai_base_url,
            settings.openai_api_key,
            settings.openai_model,
            timeout_s=settings.llm_timeout_s,
            max_tokens=settings.llm_max_tokens,
        )
    return OllamaClient(
        settings.ollama_url,
        ollama_model or settings.ollama_model,
        timeout_s=settings.llm_timeout_s,
        max_tokens=settings.llm_max_tokens,
        num_ctx=settings.ollama_num_ctx,
    )
