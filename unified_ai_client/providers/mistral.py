from __future__ import annotations

from unified_ai_client.providers.openai_compat import OpenAiCompatProvider


class MistralProvider(OpenAiCompatProvider):
    """Mistral API provider.

    Connects to Mistral's API endpoint using the OpenAI-compatible
    /v1/chat/completions API. Default URL: https://api.mistral.ai.
    """

    DEFAULT_URL: str = "https://api.mistral.ai"

    # Listed in the chat completion request body of Mistral's API reference.
    SUPPORTS_LOGPROBS: bool = True

    REQUIRES_API_KEY: bool = True
    SECRETS_KEY: str = "mistral_api_key"
    REASONING_PARAM: str | None = "reasoning_effort"
    # Small 4 and Medium 3.5 take only "none" and "high" (the fallback).
    # Large 4 moved to low/medium/high, refusing "none", default high.
    _REASONING_LEVELS: tuple[tuple[str, str | None, str | None], ...] = (
        ("mistral-large-4", "low", "high"),
    )
