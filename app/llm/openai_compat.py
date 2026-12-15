"""OpenAI-compatible LLM provider supporting OpenAI API and local Ollama."""

from __future__ import annotations

import time
from typing import Any

from openai import APIConnectionError, APIError, AuthenticationError, OpenAI, RateLimitError

from app.core.config import Settings, get_settings
from app.core.exceptions import LLMConfigurationError, LLMProviderError
from app.core.logging import get_logger
from app.llm.base import BaseLLMClient, LLMResponse

logger = get_logger(__name__)

# Approximate per-1M token pricing (USD) for common hosted models; None for local/unknown.
_MODEL_PRICING_PER_1M: dict[str, tuple[float, float]] = {
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4o": (2.50, 10.00),
    "gpt-4.1-mini": (0.40, 1.60),
    "gpt-4.1": (2.00, 8.00),
    "gpt-3.5-turbo": (0.50, 1.50),
}


def estimate_cost_usd(model: str, prompt_tokens: int, completion_tokens: int) -> float | None:
    """Estimate USD cost from token usage when published model rates are known."""
    for prefix, (in_rate, out_rate) in _MODEL_PRICING_PER_1M.items():
        if model.startswith(prefix):
            cost = (prompt_tokens / 1_000_000.0) * in_rate + (
                completion_tokens / 1_000_000.0
            ) * out_rate
            return round(cost, 6)
    return None


class OpenAICompatibleLLMClient(BaseLLMClient):
    """LLM client backed by the OpenAI Python SDK for OpenAI, Ollama, or compatible endpoints."""

    def __init__(
        self,
        *,
        provider: str | None = None,
        model: str | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        settings: Settings | None = None,
    ) -> None:
        cfg = settings or get_settings()
        self.provider = (provider or cfg.llm_provider).lower()
        self.temperature = temperature if temperature is not None else cfg.llm_temperature
        self.max_tokens = max_tokens if max_tokens is not None else cfg.llm_max_tokens

        if self.provider == "ollama":
            self.model = model or cfg.ollama_model
            self.base_url = base_url or cfg.ollama_base_url
            resolved_key = api_key or "ollama"
        else:
            self.model = model or cfg.llm_model
            self.base_url = base_url or cfg.llm_base_url
            secret_val = cfg.llm_api_key.get_secret_value() if cfg.llm_api_key else ""
            resolved_key = (api_key or secret_val).strip()

            if not resolved_key:
                raise LLMConfigurationError(
                    "LLM_API_KEY is missing. Set LLM_API_KEY in your .env file to use "
                    f"provider '{self.provider}' (model '{self.model}'), or set "
                    "LLM_PROVIDER=ollama to use a local Ollama instance."
                )

        self._client = OpenAI(api_key=resolved_key, base_url=self.base_url)

    def generate(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        start = time.perf_counter()
        try:
            completion: Any = self._client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=self.temperature if temperature is None else temperature,
                max_tokens=self.max_tokens if max_tokens is None else max_tokens,
            )
        except AuthenticationError as exc:
            raise LLMConfigurationError(
                "LLM authentication failed. Verify LLM_API_KEY in your .env configuration."
            ) from exc
        except APIConnectionError as exc:
            raise LLMProviderError(
                f"Could not connect to LLM provider '{self.provider}' at '{self.base_url}': {exc}"
            ) from exc
        except RateLimitError as exc:
            raise LLMProviderError(
                f"LLM provider '{self.provider}' rate limit or quota exceeded: {exc}"
            ) from exc
        except APIError as exc:
            raise LLMProviderError(f"LLM API error from '{self.provider}': {exc}") from exc
        except Exception as exc:
            raise LLMProviderError(f"Unexpected LLM failure: {exc}") from exc

        latency_ms = (time.perf_counter() - start) * 1000.0
        content = (completion.choices[0].message.content or "").strip()

        usage = getattr(completion, "usage", None)
        p_tokens = int(getattr(usage, "prompt_tokens", 0) or 0)
        c_tokens = int(getattr(usage, "completion_tokens", 0) or 0)
        t_tokens = int(getattr(usage, "total_tokens", p_tokens + c_tokens) or 0)
        cost = (
            estimate_cost_usd(self.model, p_tokens, c_tokens)
            if self.provider != "ollama"
            else 0.0
        )

        return LLMResponse(
            content=content,
            model=self.model,
            provider=self.provider,
            prompt_tokens=p_tokens,
            completion_tokens=c_tokens,
            total_tokens=t_tokens,
            latency_ms=latency_ms,
            estimated_cost_usd=cost,
        )
