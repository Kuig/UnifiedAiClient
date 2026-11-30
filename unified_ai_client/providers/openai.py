from __future__ import annotations

import logging
import os
from typing import Any

from unified_ai_client.file_utils import encode_file_base64
from unified_ai_client.providers.openai_compat import OpenAiCompatProvider

_log = logging.getLogger("unified_ai_client.providers.openai")


class OpenAiProvider(OpenAiCompatProvider):
    """OpenAI API provider (api.openai.com).

    Extends the base OpenAI-compatible provider with native PDF support: a
    'file' content block carrying a base64 data URL. Images and audio use the
    shared blocks from OpenAiCompatProvider.

    Reasoning text is populated from the 'reasoning_content' field in the
    response message, available on o3/o4 class models.

    Web search uses ``web_search_options``, which Chat Completions honours only
    on the search models (``gpt-5-search-api``, ``gpt-4o-search-preview``);
    the sources come back as ``url_citation`` annotations.
    """

    DEFAULT_URL: str = "https://api.openai.com"

    # Not on the reasoning models, which answer a logprobs request with a 400.
    SUPPORTS_LOGPROBS: bool = True

    REQUIRES_API_KEY: bool = True
    SECRETS_KEY: str = "openai_api_key"
    REASONING_PARAM: str | None = "reasoning_effort"
    # (prefix, off, on); the first match wins, so "gpt-5." comes before "gpt-5".
    # True sends "high" everywhere: the defaults are none or medium.
    _REASONING_LEVELS: tuple[tuple[str, str | None, str | None], ...] = (
        # 5.1 and later: none (the 5.1 default), low, medium, high.
        ("gpt-5.", "none", "high"),
        # gpt-5, -mini, -nano and dated snapshots: "none" is a 400 before 5.1.
        ("gpt-5", "minimal", "high"),
        # The o-series takes low, medium (default) and high.
        ("o1", "low", "high"),
        ("o3", "low", "high"),
        ("o4", "low", "high"),
        # "none" is a 400 on Chat Completions for the GPT-6 family.
        ("gpt-6", "low", "high"),
    )

    SUPPORTED_FILE_TYPES: frozenset[str] = frozenset({"image", "audio", "document"})

    # Shortens the vector on the text-embedding-3 models.
    EMBEDDING_DIMENSIONS_PARAM: str | None = "dimensions"

    # Chat Completions searches only on the *-search-* models; any other model
    # answers web_search_options with a 400.
    SUPPORTS_WEB_SEARCH: bool = True

    def _web_search_payload(self) -> dict[str, Any]:
        """``web_search_options``, empty: the API's own defaults.

        A ``web_search_options`` dict in ``extra_options`` (``user_location``,
        ``search_context_size``) is merged into it, the caller's keys winning.
        """
        return {"web_search_options": {}}

    def _build_native_block(self, file_path: str, file_type: str) -> dict[str, Any]:
        """Add PDF blocks to the shared OpenAI-compatible set.

        The Chat Completions content part for a document is ``file``. The name
        ``input_file`` belongs to the Responses API and is rejected here.

        Args:
            file_path: Path to the attachment.
            file_type: Its class from ``classify_file()``.

        Returns:
            A single content block dict.
        """
        if file_type == "document":
            b64 = encode_file_base64(file_path)
            _log.debug("OpenAI: '%s' → file block (PDF)", os.path.basename(file_path))
            return {
                "type": "file",
                "file": {
                    "filename": os.path.basename(file_path),
                    "file_data": f"data:application/pdf;base64,{b64}",
                },
            }

        return super()._build_native_block(file_path, file_type)
