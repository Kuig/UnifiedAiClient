from __future__ import annotations

from unified_ai_client.providers.openai_compat import OpenAiCompatProvider


class XAiProvider(OpenAiCompatProvider):
    """xAI API provider.

    Connects to xAI's OpenAI-compatible API endpoint.
    Default URL: https://api.x.ai.
    """

    DEFAULT_URL: str = "https://api.x.ai"

    REQUIRES_API_KEY: bool = True
    SECRETS_KEY: str = "xai_api_key"
    REASONING_PARAM: str | None = "reasoning_effort"
    # Listed one by one, not by numeric range: grok-4.20 predates grok-4.3.
    _REASONING_LEVELS: tuple[tuple[str, str | None, str | None], ...] = (
        # low/medium/high (default)/xhigh; reasoning cannot be turned off.
        ("grok-4.7", "low", "xhigh"),
        ("grok-4.6", "low", "xhigh"),
        # low/medium/high (default), no xhigh, cannot be turned off.
        ("grok-4.5", "low", "high"),
        # Default low; the only one documented to take "none".
        ("grok-4.3", "none", "high"),
        # low (default) and high only.
        ("grok-3-mini", "low", "high"),
    )

    # xAI's current API reference lists no embedding models.
    SUPPORTS_EMBEDDINGS: bool = False
