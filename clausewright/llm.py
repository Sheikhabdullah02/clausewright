"""Language-model interface.

The retrieval and answer pipeline depends only on `LLMClient.complete(system,
user)`, so any provider can be plugged in. Two real providers are included,
each through its official SDK and configured from environment variables:
`AnthropicLLM` (Claude, `anthropic`) and `GeminiLLM` (Google Gemini,
`google-genai`, which has a free tier). Both are optional; without one the
assistant runs in offline extractive mode, which is NOT a language model (see
clausewright.assistant.ExtractiveGenerator).

Environment variables:
    RAG_LLM_PROVIDER   offline (default) | anthropic | gemini
    ANTHROPIC_API_KEY  Claude API key, read by the SDK; never stored or logged here
    GEMINI_API_KEY     Gemini API key, read by the SDK; never stored or logged here
    RAG_LLM_MODEL      model id (default: claude-opus-5-5 / gemini-3.5-flash)
    RAG_LLM_TIMEOUT    request timeout in seconds (default: 60)
"""

from __future__ import annotations

import logging
import os
from abc import ABC, abstractmethod

logger = logging.getLogger(__name__)

DEFAULT_MODEL = "claude-opus-5-5"
DEFAULT_GEMINI_MODEL = "gemini-3.5-flash"  # pinned for reproducible results; available on the free tier


class LLMError(Exception):
    """Any failure to obtain a usable model response.

    `kind` is one of: config, auth, model_unavailable, rate_limit, timeout,
    connection, api, refused, empty."""

    def __init__(self, kind: str, message: str):
        super().__init__(f"[{kind}] {message}")
        self.kind = kind


class LLMClient(ABC):
    """Provider-independent text-generation interface."""

    name: str = "llm"

    @abstractmethod
    def complete(self, system: str, user: str) -> str:
        """Return the model's text reply, or raise LLMError."""


class AnthropicLLM(LLMClient):
    """Claude through the Anthropic Messages API.

    The API key is resolved by the SDK from the environment (ANTHROPIC_API_KEY
    or an `ant auth login` profile); it is never passed through this code.
    Server-side refusal fallbacks are enabled (beta `server-side-fallback-2026-07-01`,
    `fallbacks="default"`), so a request a safety classifier declines is retried
    on a fallback model by the API instead of failing.
    """

    def __init__(self, model: str | None = None, timeout: float | None = None,
                 max_tokens: int = 1024, client=None):
        self.model = model or os.environ.get("RAG_LLM_MODEL", DEFAULT_MODEL)
        self.max_tokens = max_tokens
        self.name = f"anthropic:{self.model}"
        if client is None:
            try:
                import anthropic
            except ImportError as exc:
                raise LLMError("config", "the 'anthropic' package is not installed: "
                                         "pip install -r requirements.txt") from exc
            timeout = timeout or float(os.environ.get("RAG_LLM_TIMEOUT", "60"))
            client = anthropic.Anthropic(timeout=timeout, max_retries=2)
        self._client = client

    def complete(self, system: str, user: str) -> str:
        import anthropic
        try:
            resp = self._client.beta.messages.create(
                model=self.model,
                max_tokens=self.max_tokens,
                system=system,
                messages=[{"role": "user", "content": user}],
                output_config={"effort": "low"},  # short grounded Q&A, not hard reasoning
                betas=["server-side-fallback-2026-07-01"],
                fallbacks="default",
            )
        except anthropic.AuthenticationError as exc:
            raise LLMError("auth", "authentication failed; check ANTHROPIC_API_KEY") from exc
        except anthropic.NotFoundError as exc:
            raise LLMError("model_unavailable", f"model '{self.model}' is not available") from exc
        except anthropic.RateLimitError as exc:
            raise LLMError("rate_limit", "rate limited after SDK retries") from exc
        except anthropic.APITimeoutError as exc:  # subclass of APIConnectionError: catch first
            raise LLMError("timeout", "the model request timed out") from exc
        except anthropic.APIConnectionError as exc:
            raise LLMError("connection", "could not reach the API") from exc
        except anthropic.APIStatusError as exc:
            raise LLMError("api", f"API error {exc.status_code}") from exc

        if getattr(resp, "stop_reason", None) == "refusal":
            raise LLMError("refused", "the model declined the request")
        text = "".join(getattr(b, "text", "") for b in getattr(resp, "content", []) or []
                       if getattr(b, "type", None) == "text").strip()
        if not text:
            raise LLMError("empty", "the model returned no text")
        return text


class GeminiLLM(LLMClient):
    """Google Gemini through the official `google-genai` SDK. The SDK reads
    GEMINI_API_KEY from the environment; the key never passes through this code."""

    def __init__(self, model: str | None = None, timeout: float | None = None,
                 max_tokens: int = 4096, client=None):
        self.model = model or os.environ.get("RAG_LLM_MODEL", DEFAULT_GEMINI_MODEL)
        self.max_tokens = max_tokens
        self.name = f"gemini:{self.model}"
        if client is None:
            try:
                from google import genai
                from google.genai import types
            except ImportError as exc:
                raise LLMError("config", "the 'google-genai' package is not installed: "
                                         "pip install -r requirements.txt") from exc
            if not os.environ.get("GEMINI_API_KEY") and not os.environ.get("GOOGLE_API_KEY"):
                raise LLMError("config", "GEMINI_API_KEY is not set")
            timeout = timeout or float(os.environ.get("RAG_LLM_TIMEOUT", "60"))
            client = genai.Client(http_options=types.HttpOptions(
                timeout=int(timeout * 1000),
                # retry overload (503) and rate-limit (429) responses with backoff
                retry_options=types.HttpRetryOptions(attempts=4, initial_delay=2.0)))
        self._client = client

    def complete(self, system: str, user: str) -> str:
        from google.genai import errors, types
        config = types.GenerateContentConfig(system_instruction=system,
                                             max_output_tokens=self.max_tokens)
        try:
            resp = self._client.models.generate_content(model=self.model, contents=user,
                                                        config=config)
        except errors.ClientError as exc:
            kind = {401: "auth", 403: "auth", 404: "model_unavailable", 429: "rate_limit"}.get(
                exc.code, "api")
            raise LLMError(kind, f"Gemini API error {exc.code}") from exc
        except errors.APIError as exc:
            raise LLMError("api", f"Gemini API error {exc.code}") from exc
        except Exception as exc:  # transport errors (timeouts, DNS, TLS) come from the HTTP layer
            kind = "timeout" if "timeout" in type(exc).__name__.lower() else "connection"
            raise LLMError(kind, f"could not get a Gemini response ({type(exc).__name__})") from exc

        candidates = getattr(resp, "candidates", None) or []
        reason = str(getattr(candidates[0], "finish_reason", "")) if candidates else ""
        if "SAFETY" in reason or "PROHIBITED" in reason:
            raise LLMError("refused", "the model declined the request")
        try:
            text = (resp.text or "").strip()
        except (ValueError, AttributeError):
            text = ""
        if not text:
            raise LLMError("empty", "the model returned no text")
        return text


def make_llm(provider: str | None = None) -> LLMClient | None:
    """Build the configured LLM, or return None for offline mode.

    provider: 'offline' | 'anthropic' | 'gemini'; defaults to $RAG_LLM_PROVIDER or 'offline'.
    """
    provider = (provider or os.environ.get("RAG_LLM_PROVIDER", "offline")).strip().lower()
    if provider in ("", "offline", "none"):
        return None
    if provider == "anthropic":
        return AnthropicLLM()
    if provider == "gemini":
        return GeminiLLM()
    raise LLMError("config", f"unknown LLM provider '{provider}' "
                             "(use 'offline', 'anthropic' or 'gemini')")
