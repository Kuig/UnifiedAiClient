from __future__ import annotations

import json
import logging
import os
import re
import threading
from typing import Any

from unified_ai_client.exceptions import (
    ModelRefusalError,
    NonRetryableError,
    NonRetryableHttpError,
)
from unified_ai_client.file_utils import (
    get_mime_type,
    normalize_file_paths,
    upload_cache_key,
)
from unified_ai_client.http import delete, get_bytes, get_json, post_json, post_multipart
from unified_ai_client.models import (
    AiRequest,
    AiResponse,
    CodeExecution,
    CodeFile,
    CodeRun,
    Grounding,
    ModelInfo,
    ProviderConfig,
    ToolCall,
)
from unified_ai_client.providers.base import BaseProvider

_log = logging.getLogger("unified_ai_client.providers.anthropic")

_ANTHROPIC_VERSION = "2023-06-01"

_FILES_API_BETA = "files-api-2025-04-14"
"""Beta header sent on Files API requests (upload, metadata, download, delete).

The Files API was a beta under this header, and an opt-in header stays valid once
a feature leaves beta. It is not sent on ``/v1/messages``, which takes a file
reference without it.
"""

_UPLOADED_FILES: dict[tuple[str, int, int], str] = {}
"""Files API ids of uploaded attachments, keyed by ``upload_cache_key()``.

Module-level rather than per-instance for the reason ``google._UPLOADED_FILES``
is: ``configure_provider('anthropic')`` evicts the cached instance, and the ids
would go with it, leaving the files on the organisation's storage with nothing
able to delete them. That matters more here than on Google, because an
Anthropic file never expires: it stays until something deletes it.

Assumes a single Anthropic identity per process, which is what
``load_secrets()`` provides.
"""

_GENERATED_FILES: set[str] = set()
"""Files API ids of files the code execution tool left in ``$OUTPUT_DIR``.

Downloaded in the call that produced them, then deleted by ``cleanup()`` like
the uploads: everything this library causes to exist on the Files API is
released by it.
"""

_FILES_LOCK = threading.Lock()
"""Guards ``_UPLOADED_FILES`` and ``_GENERATED_FILES``, never the network I/O.

Two threads asking for the same new file can both upload it; the second id
replaces the first in the cache and the first is then never deleted. Holding
the lock across an upload would serialise every attachment of every thread.
"""

_DELETE_TIMEOUT = 30
"""Seconds ``cleanup()`` waits for each delete, not ``config.timeout``.

That one is sized for a generation and may be minutes long; a delete is a
metadata request, and ``cleanup()`` runs at exit, where a stalled network must
not hold the process for minutes per file.
"""


class AnthropicProvider(BaseProvider):
    """Anthropic Claude API provider.

    Uses the /v1/messages endpoint directly via urllib, with no SDK.

    File handling: every attachment is uploaded once through the Files API
    (``POST /v1/files``) and referenced by ``file_id``; ``cleanup()`` deletes it.
    - Images: image content block with a file source.
    - PDFs: document content block with a file source.
    - Text files: inlined via inline_text_attachments().
    - Audio, video, anything else: rejected. The Messages API has no block.
    With ``code_execution`` every attachment also goes into the container as a
    ``container_upload`` block, so the code can open it. Text then goes there
    only, and the classes without a block are accepted, since they reach the
    sandbox for real.

    Thinking: the request shape depends on the model generation, see
    _build_thinking_payload(). Reasoning text is extracted from
    'type: "thinking"' content blocks in the response, and from Claude 4 on it
    is a summary, flagged through ``reasoning_is_summary``.

    A policy refusal (``stop_reason: "refusal"``) raises ``ModelRefusalError``
    rather than coming back as an empty or truncated answer.
    """

    DEFAULT_URL: str = "https://api.anthropic.com"

    REQUIRES_API_KEY: bool = True
    SECRETS_KEY: str = "anthropic_api_key"

    SUPPORTED_FILE_TYPES: frozenset[str] = frozenset({"image", "document"})

    # The web_search server tool, run by Anthropic inside the same request.
    SUPPORTS_WEB_SEARCH: bool = True

    # The code_execution server tool: bash and file edits in a container that a
    # later request can reuse. Verified live on claude-haiku-5-5.
    SUPPORTS_CODE_EXECUTION: bool = True

    # A cloud endpoint: nothing is loaded on this machine.
    REMOTE: bool = True

    # tool_choice {"type": "none"}, documented on every current model.
    TOOL_CHOICE_FIELD: bool = True

    # Mandatory on /v1/messages, so used when nobody set max_tokens. Also sizes
    # the thinking budget on models older than 4.6.
    DEFAULT_MAX_TOKENS: int = 8192

    # The rest of the library namespace is dropped, not forwarded:
    # /v1/messages rejects an unknown top-level field.
    _CONSUMED_OPTION_KEYS: frozenset[str] = frozenset(
        {"temperature", "max_tokens", "top_k", "top_p"}
    )

    # Below 4.6 only the fixed-budget form is accepted; from 4.7 only adaptive.
    _ADAPTIVE_SINCE: tuple[int, int] = (4, 6)
    # Claude 3.7 is where extended thinking was introduced.
    _THINKING_SINCE: tuple[int, int] = (3, 7)
    # Anthropic's documented floor for budget_tokens.
    _MIN_THINKING_BUDGET: int = 1024
    # From Claude 4 on the API never returns the raw chain of thought, only a
    # summary of it; 3.7 returned the full trace.
    _SUMMARISED_SINCE: tuple[int, int] = (4, 0)
    # From 4.7 on thinking.display defaults to "omitted", which returns thinking
    # blocks with empty text; "summarized" has to be asked for.
    _DISPLAY_SINCE: tuple[int, int] = (4, 7)
    # Family to first version where {"type": "disabled"} is a 400, so
    # thinking=False lowers the effort instead.
    _NO_DISABLE_SINCE: dict[str, tuple[int, int]] = {
        "opus": (5, 5), "fable": (0, 0), "mythos": (0, 0),
    }
    # Models whose off switch is {"type": "between_tools"}, "disabled" being a
    # 400 there too.
    _BETWEEN_TOOLS_SINCE: dict[str, tuple[int, int]] = {"sonnet": (5, 5)}
    # Family to first version that thinks when the field is omitted (Claude 5
    # on, per the API primer). There thinking="default" still sends the
    # adaptive form, to ask for the trace without changing the behaviour.
    _THINKS_BY_DEFAULT_SINCE: dict[str, tuple[int, int]] = {
        "opus": (5, 0), "sonnet": (5, 0), "haiku": (5, 0),
        "fable": (0, 0), "mythos": (0, 0),
    }
    # What thinking=False becomes on a model in _NO_DISABLE_SINCE: the lowest
    # effort the API offers, the closest it allows to "off".
    _MINIMAL_EFFORT: str = "low"
    # What thinking=True sends on the adaptive models: at or above the API
    # default, and deliberately not xhigh or max, which burn tokens.
    _RAISED_EFFORT: str = "high"

    # The web search server tool. The dynamic-filtering version is taken only
    # by the families and versions below; every other model, an unrecognised
    # name included, gets the basic version, which current models accept too.
    _WEB_SEARCH_TOOL: str = "web_search_20250305"
    _DYNAMIC_WEB_SEARCH_TOOL: str = "web_search_20260209"
    _DYNAMIC_WEB_SEARCH_SINCE: dict[str, tuple[int, int]] = {
        "opus": (4, 6), "sonnet": (4, 6), "fable": (0, 0), "mythos": (0, 0),
    }
    # How many times a turn paused by the server-side tool loop is resumed
    # before the call is given up on.
    _MAX_PAUSE_CONTINUATIONS: int = 5
    # The code execution server tool. Every model that has the tool accepts
    # all three current versions, so the latest is sent to every model; it is
    # also the one the dynamic web search tool requires (20260120 or later).
    _CODE_EXECUTION_TOOL: str = "code_execution_20260521"
    # The server_tool_use names of its two sub-tools, and the language each
    # is reported under in CodeRun.
    _CODE_SUB_TOOLS: dict[str, str] = {
        "bash_code_execution": "bash",
        "text_editor_code_execution": "text_editor",
        "code_execution": "python",
    }
    # What a container_upload accepts: any file at all, since the code decides
    # what to do with it. Text is accepted by validate_files() regardless.
    _CONTAINER_FILE_TYPES: frozenset[str] = frozenset(
        {"image", "audio", "video", "document", "unknown"}
    )
    # The classes that also get a block the model reads directly.
    _NATIVE_BLOCK_TYPES: frozenset[str] = frozenset({"image", "document"})

    def __init__(self, config: ProviderConfig, api_key: str = "") -> None:
        """Initialize the Anthropic provider.

        Args:
            config: ProviderConfig with connection settings.
            api_key: Anthropic API key from secrets.json as 'anthropic_api_key'.
        """
        self.config = config
        self.api_key = api_key or ""
        self.base_url = (config.url or self.DEFAULT_URL).rstrip("/")

    @staticmethod
    def _model_version(model: str) -> tuple[int, int] | None:
        """Extract the (major, minor) generation from a Claude model name.

        The version sits in different places depending on the naming era:
        'claude-3-5-haiku-latest' puts it before the role, 'claude-opus-4-5'
        after it, and 'claude-opus-5' carries no minor at all. Taking the first
        numeric group and its optional companion handles all three.

        The minor is capped at two digits and must not be followed by another
        one, which is what keeps a dated id apart from a versioned one.
        'claude-opus-4-20250514' carries no minor and would otherwise read as
        (4, 20250514), clearing every future threshold and picking the wrong
        thinking form for the whole Claude 4.0 line.

        Args:
            model: Model identifier as passed to call_ai().

        Returns:
            A (major, minor) tuple, or None if no version could be read.
        """
        match = re.search(r"(\d+)(?:-(\d{1,2}))?(?!\d)", model)
        if not match:
            return None
        major = int(match.group(1))
        minor = int(match.group(2)) if match.group(2) else 0
        return major, minor

    @staticmethod
    def _model_family(model: str) -> str | None:
        """Extract the model line ('opus', 'sonnet', ...) from a model name.

        Args:
            model: Model identifier as passed to call_ai().

        Returns:
            The family name, or None if the name carries none of the known ones.
        """
        match = re.search(r"(opus|sonnet|haiku|fable|mythos)", model)
        return match.group(1) if match else None

    def _matches(self, model: str, table: dict[str, tuple[int, int]]) -> bool:
        """Whether a model falls under a family-keyed version rule.

        Args:
            model: Model identifier as passed to call_ai().
            table: Family name to the first version the rule applies to.

        Returns:
            True if the model's family is in the table and its version, when
            readable, is at or past the threshold. An unreadable version counts
            as past it, for the same reason ``_uses_adaptive_thinking()``
            guesses towards the newer form.
        """
        since = table.get(self._model_family(model) or "")
        if since is None:
            return False
        version = self._model_version(model)
        return version is None or version >= since

    def _uses_adaptive_thinking(self, model: str) -> bool:
        """Whether this model takes the adaptive thinking form.

        Sending the wrong form is a hard 400 in either direction, so the
        distinction matters: models below 4.6 reject 'adaptive', and models
        from 4.7 on reject 'budget_tokens'.

        An unrecognisable name is treated as adaptive. Guessing towards the
        newer form breaks only models on their way out, where guessing towards
        the older one would break every current model.

        Args:
            model: Model identifier as passed to call_ai().

        Returns:
            True for the adaptive form, False for the fixed-budget form.
        """
        version = self._model_version(model)
        if version is None:
            return True
        return version >= self._ADAPTIVE_SINCE

    def _build_thinking_payload(
        self, thinking: bool | str, model: str, max_tokens: int
    ) -> dict[str, Any] | None:
        """Build the 'thinking' field for the request, or None to omit it.

        Args:
            thinking: True, False, or "default" as passed to call_ai().
            model: Model identifier, which decides the accepted form.
            max_tokens: Resolved output cap. Anthropic requires
                ``budget_tokens`` to stay below it.

        The trace is asked for (``display: "summarized"``) wherever the model
        may think, whatever ``thinking`` is: the tri-state sets how much the
        model reasons, never whether the trace comes back. That is why
        "default" still sends the adaptive form on a model that thinks when
        the field is omitted, and why False on a model that cannot stop
        thinking sends it too, the effort being lowered by ``_effort()``.

        Returns:
            The dict to send as ``thinking``, or None to leave it out entirely.
        """
        adaptive = self._uses_adaptive_thinking(model)

        if thinking == "default" or thinking is None:
            if adaptive and self._matches(model, self._THINKS_BY_DEFAULT_SINCE):
                return self._with_display({"type": "adaptive"}, model)
            return None

        if thinking:
            if adaptive:
                return self._with_display({"type": "adaptive"}, model)
            budget = max(self._MIN_THINKING_BUDGET, max_tokens // 2)
            return {"type": "enabled", "budget_tokens": budget}

        # Older models have no 'disabled' form: their thinking is off unless enabled.
        if not adaptive:
            return None
        # These cannot switch it off; _effort() lowers the effort instead.
        if self._matches(model, self._NO_DISABLE_SINCE):
            return self._with_display({"type": "adaptive"}, model)
        if self._matches(model, self._BETWEEN_TOOLS_SINCE):
            return self._with_display({"type": "between_tools"}, model)
        return {"type": "disabled"}

    def _with_display(self, payload: dict[str, Any], model: str) -> dict[str, Any]:
        """Ask for the summarized trace where it would otherwise be omitted.

        From 4.7 ``display`` defaults to ``"omitted"`` and the thinking blocks
        come back empty; asking for ``"summarized"`` changes what is returned,
        not what is computed or billed.

        Args:
            payload: The ``thinking`` dict, modified in place.
            model: Model identifier.

        Returns:
            The same dict.
        """
        version = self._model_version(model)
        if version is None or version >= self._DISPLAY_SINCE:
            payload["display"] = "summarized"
        return payload

    def _effort(self, thinking: bool | str, model: str) -> str | None:
        """The ``output_config.effort`` that goes with the thinking tri-state.

        False on a model that cannot disable thinking gets the lowest effort,
        the closest the API allows to "off" (``{"type": "disabled"}`` is a 400
        there), the same compromise Google's Gemini 3 forces with
        ``thinking_level=MINIMAL``. True on an adaptive model gets ``high``:
        at or above the API default, and never ``xhigh`` or ``max``.

        Args:
            thinking: True, False, or "default" as passed to call_ai().
            model: Model identifier.

        Returns:
            The effort level to send, or None to leave the field out.
        """
        if thinking is False and self._matches(model, self._NO_DISABLE_SINCE):
            return self._MINIMAL_EFFORT
        if thinking is True and self._uses_adaptive_thinking(model):
            return self._RAISED_EFFORT
        return None

    @staticmethod
    def _apply_thinking_constraints(payload: dict[str, Any]) -> None:
        """Strip the sampling controls extended thinking refuses, in place.

        With thinking enabled the Messages API rejects ``top_k`` and ``top_p``
        outright, and accepts ``temperature`` only at its default of 1, so
        sending any of them turns ``thinking=True`` into a 400. Dropping them is
        the only option that keeps the call alive, and thinking is what the
        caller asked for in this very call. Since the library no longer sends a
        sampling value nobody chose, anything present here was set by the
        caller or the config, so dropping it is announced with a warning.

        Args:
            payload: The request body, modified in place.
        """
        if payload.get("thinking", {}).get("type") in ("disabled", "between_tools"):
            return
        dropped = [k for k in ("temperature", "top_k", "top_p") if k in payload]
        for key in dropped:
            payload.pop(key)
        if dropped:
            _log.warning(
                "Anthropic: dropping %s, which the Messages API refuses with "
                "thinking enabled.",
                ", ".join(dropped),
            )

    def _auth_headers(self) -> dict[str, str]:
        """Headers that identify this caller to the Anthropic API.

        Returns:
            The x-api-key credential plus the pinned API version, which the
            Messages API requires on every request.
        """
        return {
            "x-api-key": self.api_key,
            "anthropic-version": _ANTHROPIC_VERSION,
        }

    def _post(self, payload: dict[str, Any], timeout: int) -> dict[str, Any]:
        """HTTP POST to the Anthropic /v1/messages endpoint.

        Takes no endpoint argument, unlike its siblings: this provider posts to
        exactly one path.

        Args:
            payload: Request payload dict.
            timeout: Seconds to wait.

        Returns:
            Parsed JSON response dict.

        Raises:
            NonRetryableHttpError: On a 4xx other than 408/409/425/429.
            ProviderHttpError: On any other HTTP error response.
            urllib.error.URLError: On connection errors.
            ValueError: If no API key is set.
        """
        self._require_api_key()
        return post_json(
            f"{self.base_url}/v1/messages", payload, timeout, self._auth_headers()
        )

    def _get(self, endpoint: str, timeout: int) -> dict[str, Any]:
        """HTTP GET against the Anthropic API.

        Args:
            endpoint: API path (e.g. '/v1/models').
            timeout: Seconds to wait.

        Returns:
            Parsed JSON response dict.

        Raises:
            NonRetryableHttpError: On a 4xx other than 408/409/425/429.
            ProviderHttpError: On any other HTTP error response.
            urllib.error.URLError: On connection errors.
            ValueError: If no API key is set.
        """
        self._require_api_key()
        return get_json(f"{self.base_url}{endpoint}", timeout, self._auth_headers())

    def _files_headers(self) -> dict[str, str]:
        """``_auth_headers()`` plus the Files API beta header."""
        return {**self._auth_headers(), "anthropic-beta": _FILES_API_BETA}

    def _upload_file(self, file_path: str, timeout: int | None = None) -> str:
        """Upload a file through the Files API, or return the id it already has.

        A file already uploaded in this process, unchanged since (same size and
        modification time), costs no request. Runs inside ``call()``, so inside
        ``with_retry()``: a settled status such as a 413 fails at once, a
        transient one retries the call, and whatever was uploaded before the
        failure is reused by the next attempt.

        Args:
            file_path: Path to the local file.
            timeout: Seconds to wait. Defaults to the configured timeout.

        Returns:
            The file's Files API id.

        Raises:
            NonRetryableHttpError: On a 4xx other than 408/409/425/429.
            ProviderHttpError: On any other HTTP error response.
            urllib.error.URLError: On connection errors.
            ValueError: If no API key is set.
        """
        cache_key = upload_cache_key(file_path)
        with _FILES_LOCK:
            cached = _UPLOADED_FILES.get(cache_key)
        name = os.path.basename(file_path)
        if cached is not None:
            _log.info("File '%s' already uploaded, reusing cached reference", name)
            return cached

        self._require_api_key()
        # get_mime_type() falls back to application/octet-stream, which the
        # Files API takes for a file only the container will read.
        mime_type = get_mime_type(file_path)
        with open(file_path, "rb") as f:
            data = f.read()
        _log.info("Uploading file '%s' to the Anthropic Files API...", name)
        resp = post_multipart(
            f"{self.base_url}/v1/files", "file", name, data, mime_type,
            self._resolve_timeout(timeout), self._files_headers(),
        )
        file_id = resp.get("id")
        if not file_id:
            raise RuntimeError(f"Anthropic Files API returned no id for '{name}': {resp}")
        with _FILES_LOCK:
            _UPLOADED_FILES[cache_key] = str(file_id)
        return str(file_id)

    def list_models(self, *, timeout: int | None = None) -> list[ModelInfo]:
        """List models through ``GET /v1/models``.

        The listing carries an id and a display name. What the rest of the
        fields hold is this library's knowledge of the Claude line, not the
        endpoint's: every Claude model calls tools and takes images and PDFs,
        and extended thinking arrived with 3.7, read off the model name by
        ``_model_version()``. A name that does not parse leaves ``reasoning``
        unknown.

        Args:
            timeout: Seconds to wait. Defaults to the configured timeout.

        Returns:
            One ``ModelInfo`` per model, newest first as the API orders them.

        Raises:
            NonRetryableHttpError: On a 4xx other than 408/409/425/429.
            ProviderHttpError: On any other HTTP error response.
            urllib.error.URLError: On connection errors.
            ValueError: If no API key is set.
        """
        # The endpoint pages at 20 by default; 1000 is its documented ceiling.
        resp = self._get("/v1/models?limit=1000", self._resolve_timeout(timeout))
        models: list[ModelInfo] = []
        for item in resp.get("data", []):
            model_id = item.get("id")
            if not model_id:
                continue
            version = self._model_version(model_id)
            models.append(
                ModelInfo(
                    id=model_id,
                    provider=self.provider_name,
                    display_name=item.get("display_name"),
                    reasoning=None if version is None else version >= self._THINKING_SINCE,
                    tool_use=True,
                    file_types=self.SUPPORTED_FILE_TYPES,
                    embeddings=False,
                )
            )
        return models

    def warm_up(
        self,
        model: str,
        file_paths: str | list[str] | None = None,
        *,
        keep_alive: str | int | None = None,
        timeout: int | None = None,
    ) -> bool:
        """Open the connection with a free metadata request, and upload files.

        ``GET /v1/models`` consumes no tokens. It pays the DNS + TCP + TLS
        handshake and validates the API key. Files go into the same cache
        ``call()`` reads and ``cleanup()`` empties.

        Every existing file is uploaded, whatever its class: whether a later
        call runs code, and so takes a spreadsheet or reads a text file from
        the container rather than inline, is not known here. An upload no call
        uses costs a request and is deleted by ``cleanup()`` all the same.

        Args:
            model: Unused. Listing models warms the channel regardless.
            file_paths: Optional path or list of paths to upload ahead of time.
            keep_alive: Ignored. Anthropic holds no model on the caller's
                behalf, so it has no residency to control.
            timeout: Seconds to wait, per request. Defaults to the configured
                timeout.

        Returns:
            Always True.

        Raises:
            MissingFileError: If a path does not exist.
        """
        self._get("/v1/models", self._resolve_timeout(timeout))
        paths = normalize_file_paths(file_paths)
        for path, _ in self._validate_files(paths, self._CONTAINER_FILE_TYPES):
            self._upload_file(path, timeout)
        return True

    def _build_content_blocks(
        self,
        prompt: str,
        file_paths: list[str],
        *,
        pad_if_empty: bool = True,
        to_container: bool = False,
        timeout: int | None = None,
    ) -> list[dict[str, Any]]:
        """Build the attachment and text blocks any message is made of.

        Shared by a plain user turn and a history message that also carries
        tool_calls, so text and attachments are handled identically either
        way: a caller does not lose its file or its prompt just because
        tool_calls happen to be present in the same message.

        Every attachment is uploaded through ``_upload_file()`` and referenced
        by its id. With ``to_container`` each one also becomes a
        ``container_upload`` block, which puts it in the code execution
        container: images and PDFs keep the block the model reads directly,
        text and every class without a block go to the container only. Those
        are accepted there rather than refused, because the file really
        reaches the sandbox, and text is not inlined as well: a large CSV meant
        for the code would otherwise be paid for in input tokens too.

        Args:
            prompt: The message text.
            file_paths: List of file paths to attach.
            pad_if_empty: When true and neither an attachment nor a non-empty
                prompt produced a block, still emit one empty text block,
                because the Messages API rejects an empty content array. A
                caller that is about to append its own blocks afterwards
                (tool_use blocks, currently the only such caller) passes
                False: those guarantee the array is non-empty on their own,
                so padding here would only waste a block.
            to_container: Also place every attachment in the code execution
                container, for a user turn of a call with ``code_execution``.
            timeout: Seconds to wait for each upload.

        Returns:
            Content blocks: the attachment blocks, followed by a text block
            when the prompt has anything to say (or when nothing else does and
            padding was requested).

        Raises:
            MissingFileError: If an attachment does not exist.
            UnsupportedFileError: Without ``to_container``, if an attachment is
                neither text nor a class the Messages API accepts. Audio lands
                here: dropping it silently let the model answer as though it
                had heard the recording.
        """
        content: list[dict[str, Any]] = []
        if to_container:
            effective_prompt = prompt
            for fp, ft in self._validate_files(file_paths, self._CONTAINER_FILE_TYPES):
                file_id = self._upload_file(fp, timeout)
                if ft in self._NATIVE_BLOCK_TYPES:
                    content.append(self._file_block(ft, file_id))
                _log.debug("Anthropic: '%s' -> container_upload", os.path.basename(fp))
                content.append({"type": "container_upload", "file_id": file_id})
        else:
            effective_prompt, native = self._partition_attachments(file_paths, prompt)
            for fp, ft in native:
                if ft not in self._NATIVE_BLOCK_TYPES:
                    raise self._unsupported_native_error(fp, ft)
                _log.debug("Anthropic: '%s' -> %s file block", os.path.basename(fp), ft)
                content.append(self._file_block(ft, self._upload_file(fp, timeout)))

        # An empty text block is a 400, and prompt="" with only a file attached
        # is a legitimate "describe this" call.
        if effective_prompt or (pad_if_empty and not content):
            content.append({"type": "text", "text": effective_prompt})
        return content

    @staticmethod
    def _file_block(file_type: str, file_id: str) -> dict[str, Any]:
        """An ``image`` or ``document`` block reading an uploaded file."""
        return {"type": file_type, "source": {"type": "file", "file_id": file_id}}

    def _build_user_content(
        self,
        prompt: str,
        file_paths: list[str],
        *,
        to_container: bool = False,
        timeout: int | None = None,
    ) -> list[dict[str, Any]]:
        """Build Anthropic-style content blocks for a user message.

        Args:
            prompt: The user prompt text.
            file_paths: List of file paths to attach.
            to_container: Also place every attachment in the code execution
                container, see ``_build_content_blocks()``.
            timeout: Seconds to wait for each upload.

        Returns:
            List of content block dicts in Anthropic format.

        Raises:
            MissingFileError: If an attachment does not exist.
            UnsupportedFileError: Without ``to_container``, if an attachment is
                neither text nor a class the Messages API accepts.
        """
        return self._build_content_blocks(
            prompt, file_paths, to_container=to_container, timeout=timeout
        )

    def _build_message(
        self,
        msg: dict[str, Any],
        *,
        to_container: bool = False,
        timeout: int | None = None,
    ) -> dict[str, Any]:
        """Build a single message dict, processing optional 'files' key.

        Args:
            msg: Source message dict. May contain 'files' (list of file paths)
                 or 'tool_calls' (for assistant messages that requested tool
                 execution, converted to Anthropic ``tool_use`` blocks). A
                 ``role: "tool"`` entry becomes a user message with one
                 ``tool_result`` block. An assistant entry carrying this
                 provider's ``provider_state`` is replayed from it, signed
                 thinking blocks included.
            to_container: The call runs code, so a user message's files also
                go into the container. An assistant message's files do not:
                a ``container_upload`` belongs to a user turn.
            timeout: Seconds to wait for each upload.

        Returns:
            Anthropic-format message dict.

        Raises:
            NonRetryableError: If a ``role: "tool"`` entry has no
                ``tool_call_id``, which is the only link to its ``tool_use``.
        """
        native = self._native_message(msg)
        if isinstance(native, dict) and isinstance(native.get("content"), list):
            return {"role": "assistant", "content": native["content"]}
        if isinstance(native, list):
            # The shape provider_state had before 0.10.0, kept readable so a
            # history saved by an earlier version still replays.
            return {"role": "assistant", "content": native}

        role = msg.get("role", "user")
        text = msg.get("content", "")
        file_paths = normalize_file_paths(msg.get("files"))

        if role == "tool":
            if not msg.get("tool_call_id"):
                raise NonRetryableError(
                    "A history entry with role 'tool' needs the 'tool_call_id' of "
                    "the call it answers; ToolResult.to_message() includes it."
                )
            return {"role": "user", "content": [{
                "type": "tool_result",
                "tool_use_id": msg["tool_call_id"],
                "content": text,
            }]}

        if role == "assistant" and msg.get("tool_calls"):
            # Same builder as any other message, so a file on this entry is
            # kept; the tool_use blocks below make padding unnecessary.
            content = self._build_content_blocks(
                text, file_paths, pad_if_empty=False, timeout=timeout
            )
            for i, tc in enumerate(msg["tool_calls"]):
                call_id, name, arguments = self._tool_call_fields(tc)
                content.append({
                    "type": "tool_use",
                    "id": call_id or f"tool_{i}",
                    "name": name,
                    "input": arguments,
                })
            return {"role": role, "content": content}

        if file_paths or role == "user":
            content = self._build_user_content(
                text, file_paths, to_container=to_container and role == "user",
                timeout=timeout,
            )
        else:
            content = [{"type": "text", "text": text}]
        return {"role": role, "content": content}

    def call(self, request: AiRequest) -> AiResponse:
        """Execute an inference call to the Anthropic Messages API.

        Args:
            request: The structured request.

        Returns:
            Standardized AiResponse.

        Raises:
            NonRetryableError: If ``format_json`` is set without a schema, or a
                turn paused by the server-side tool loop is still paused after
                ``_MAX_PAUSE_CONTINUATIONS`` resumptions.
            ModelRefusalError: If the model declined on policy grounds.
        """
        opts = self._merge_options(request)

        # No schema-less JSON mode exists: structured output takes a schema, and
        # the prefill trick is a 400 from Claude 4.6 on. Refusing beats ignoring.
        if request.format_json and "format" not in (opts.get("output_config") or {}):
            raise NonRetryableError(
                "Anthropic has no schema-less JSON mode, so format_json=True "
                "cannot be honoured on its own. Pass a schema instead: "
                'extra_options={"output_config": {"format": {"type": '
                '"json_schema", "schema": {...}}}}.'
            )

        messages = self._build_messages(request)
        payload = self._build_payload(request, opts, messages)
        resp = self._post(payload, request.timeout)
        resp = self._resume_paused_turn(resp, payload, messages, request.timeout)
        return self._parse_response(resp, request)

    def _resume_paused_turn(
        self,
        resp: dict[str, Any],
        payload: dict[str, Any],
        messages: list[dict[str, Any]],
        timeout: int | None,
    ) -> dict[str, Any]:
        """Resume a turn the server-side tool loop paused, until it finishes.

        A server tool such as web search runs a loop on Anthropic's side, and
        when that loop reaches its own iteration limit the response stops with
        ``stop_reason: "pause_turn"``: the answer is not finished yet. The turn
        so far is sent back as the assistant message, with no new user turn,
        and the server carries on from it. The blocks of every leg are joined
        and the usage summed, so the caller sees one turn. The container the
        paused leg ran code in goes back with it, or the files it wrote so far
        would be lost.

        Returns:
            The finished response, as one ``/v1/messages`` reply.

        Raises:
            NonRetryableError: If the turn is still paused after
                ``_MAX_PAUSE_CONTINUATIONS`` resumptions. Returning it would be
                handing back an unfinished answer as a finished one.
        """
        if resp.get("stop_reason") != "pause_turn":
            return resp
        content: list[Any] = list(resp.get("content") or [])
        usage = dict(resp.get("usage") or {})
        for _ in range(self._MAX_PAUSE_CONTINUATIONS):
            _log.info("Anthropic paused the turn in a server tool loop; resuming it")
            follow_up = dict(payload)
            follow_up["messages"] = messages + [{"role": "assistant", "content": content}]
            container_id = self._container_id(resp)
            if container_id:
                follow_up["container"] = container_id
            container = resp.get("container")
            resp = self._post(follow_up, timeout)
            content.extend(resp.get("content") or [])
            for key in ("input_tokens", "output_tokens"):
                usage[key] = usage.get(key, 0) + (resp.get("usage") or {}).get(key, 0)
            if resp.get("container") is None and container is not None:
                resp = {**resp, "container": container}
            if resp.get("stop_reason") != "pause_turn":
                return {**resp, "content": content, "usage": usage}
        raise NonRetryableError(
            f"Anthropic was still pausing the turn after {self._MAX_PAUSE_CONTINUATIONS} "
            "resumptions of its server-side tool loop; the answer is unfinished."
        )

    def _build_messages(self, request: AiRequest) -> list[dict[str, Any]]:
        """History, the current turn and any tool results, in order.

        The current turn follows ``_wants_current_turn()``. Tool results travel
        as ``tool_result`` blocks in the user message right after the assistant
        message holding the matching ``tool_use`` blocks. Consecutive user
        messages are merged into one, so several ``role: "tool"`` entries, or a
        tool result followed by a new prompt, form a single valid turn.

        With ``code_execution`` the files of every user message, history
        included, go into the container: the request carries everything the
        call needs, as every other part of it does, whether the container is
        new or one reused from the history.
        """
        to_container = bool(request.code_execution)
        messages: list[dict[str, Any]] = []
        for msg in request.messages or []:
            self._append_merged(messages, self._build_message(
                msg, to_container=to_container, timeout=request.timeout
            ))

        if self._wants_current_turn(request):
            file_paths = normalize_file_paths(request.file_path)
            self._append_merged(messages, {
                "role": "user",
                "content": self._build_user_content(
                    request.prompt, file_paths, to_container=to_container,
                    timeout=request.timeout,
                ),
            })
        if request.tool_results:
            self._append_merged(messages, {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": tr.call_id,
                        "content": tr.content,
                    }
                    for tr in request.tool_results
                ],
            })
        return messages

    @staticmethod
    def _append_merged(messages: list[dict[str, Any]], message: dict[str, Any]) -> None:
        """Append a message, folding it into the previous one when both are user turns."""
        if messages and message["role"] == "user" and messages[-1]["role"] == "user":
            messages[-1] = {
                "role": "user",
                "content": list(messages[-1]["content"]) + list(message["content"]),
            }
        else:
            messages.append(message)

    def _build_payload(
        self,
        request: AiRequest,
        opts: dict[str, Any],
        messages: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """Assemble the request body around the built messages.

        ``max_tokens`` is the one value this adapter still supplies when nobody
        set it, because the Messages API rejects a request without it.
        """
        max_tokens = self._prefer_request(
            request.max_tokens, opts, "max_tokens", self.DEFAULT_MAX_TOKENS
        )
        payload: dict[str, Any] = {
            "model": request.model,
            "messages": messages,
            "max_tokens": max_tokens,
        }

        for key, value in (
            ("temperature", request.temperature),
            ("top_k", request.top_k),
            ("top_p", request.top_p),
        ):
            resolved = self._prefer_request(value, opts, key)
            if resolved is not None:
                payload[key] = resolved

        payload.update(self._passthrough_options(opts))

        if request.system_prompt:
            payload["system"] = request.system_prompt

        # Joined, not overwritten: a tools list from extra_options (a server
        # tool with its own settings, say) travels alongside the function tools.
        tools: list[Any] = [
            {
                "name": t.name,
                "description": t.description,
                "input_schema": t.parameters,
            }
            for t in request.tools or []
        ]
        tools.extend(payload.get("tools") or [])
        if request.web_search and not any(
            str(tool.get("type", "")).startswith("web_search_")
            for tool in tools if isinstance(tool, dict)
        ):
            tools.append({"type": self._web_search_tool(request.model), "name": "web_search"})
        if request.code_execution:
            if not any(
                str(tool.get("type", "")).startswith("code_execution_")
                for tool in tools if isinstance(tool, dict)
            ):
                tools.append({"type": self._CODE_EXECUTION_TOOL, "name": "code_execution"})
            if "container" not in payload:
                # The container the history last ran code in, so its files are
                # still there, and a run left pending beside a client tool call
                # can finish. A container from extra_options is the caller's own.
                container = self._history_container(request.messages)
                if container:
                    payload["container"] = container
        if tools:
            payload["tools"] = tools
            if request.tool_choice == "none":
                # setdefault: a tool_choice from extra_options is the caller's
                # own. "none" is accepted under every thinking mode; only the
                # forced "any"/"tool" are refused there and on the 5.x models.
                payload.setdefault("tool_choice", {"type": "none"})

        thinking_payload = self._build_thinking_payload(
            request.thinking, request.model, max_tokens
        )
        if thinking_payload is not None:
            payload["thinking"] = thinking_payload
            self._apply_thinking_constraints(payload)

        effort = self._effort(request.thinking, request.model)
        if effort is not None:
            # Copied, not updated in place: an output_config from extra_options
            # is the caller's own dict, and an effort set there wins.
            output_config = dict(payload.get("output_config") or {})
            output_config.setdefault("effort", effort)
            payload["output_config"] = output_config
        return payload

    def _history_container(self, messages: list[dict] | None) -> str | None:
        """The container id of the latest turn of this provider that ran code.

        Read from the ``provider_state`` this adapter writes. A history from
        another provider, or one that never ran code, has none.
        """
        for msg in reversed(messages or []):
            native = self._native_message(msg)
            if isinstance(native, dict) and native.get("container"):
                return str(native["container"])
        return None

    def _web_search_tool(self, model: str) -> str:
        """The web search tool version this model takes.

        Args:
            model: Model identifier as passed to call_ai().

        Returns:
            The dynamic-filtering version on the models listed in
            ``_DYNAMIC_WEB_SEARCH_SINCE``, the basic one everywhere else.
        """
        if self._matches(model, self._DYNAMIC_WEB_SEARCH_SINCE):
            return self._DYNAMIC_WEB_SEARCH_TOOL
        return self._WEB_SEARCH_TOOL

    def _grounding(
        self, blocks: list[dict[str, Any]], request: AiRequest
    ) -> Grounding | None:
        """Read the searches and sources out of the content blocks.

        Queries come from the ``server_tool_use`` blocks of the web search tool,
        sources from its ``web_search_tool_result`` blocks and from the
        ``web_search_result_location`` citations on the text. A failed search
        arrives as a 200 with an error object in place of the result list, so
        it is logged rather than lost.
        """
        if not request.web_search:
            return None
        queries: list[str] = []
        sources: list[tuple[str | None, str | None]] = []
        for block in blocks:
            kind = block.get("type")
            if kind == "server_tool_use" and block.get("name") == "web_search":
                queries.append(str((block.get("input") or {}).get("query") or ""))
            elif kind == "web_search_tool_result":
                results = block.get("content")
                if isinstance(results, list):
                    sources.extend((r.get("url"), r.get("title")) for r in results)
                elif isinstance(results, dict):
                    _log.warning(
                        "Anthropic web search failed for model '%s': %s",
                        request.model, results.get("error_code", results),
                    )
            elif kind == "text":
                for citation in block.get("citations") or []:
                    if citation.get("type") == "web_search_result_location":
                        sources.append((citation.get("url"), citation.get("title")))
        return self._build_grounding(request, queries, sources)

    def _parse_response(self, resp: dict[str, Any], request: AiRequest) -> AiResponse:
        """Read text, thinking and tool calls out of the content blocks.

        Thinking blocks are read even when thinking was not requested.
        ``output_tokens`` covers trace and answer together, so the split is
        estimated from the character ratio. From Claude 4 on the trace is a
        summary, never the chain of thought itself; an unreadable model name is
        taken to be a current model.

        Raises:
            ModelRefusalError: On ``stop_reason: "refusal"``, which arrives as a
                200 with content empty or cut off where a classifier stopped it.
        """
        model = request.model
        text_parts: list[str] = []
        reasoning_parts: list[str] = []
        tool_calls: list[ToolCall] = []
        for block in resp.get("content", []):
            if block.get("type") == "thinking":
                reasoning_parts.append(block.get("thinking", ""))
            elif block.get("type") == "tool_use":
                tool_calls.append(ToolCall(
                    id=block["id"],
                    name=block["name"],
                    arguments=block.get("input", {}),
                ))
            elif block.get("type") == "text":
                text_parts.append(block.get("text", ""))

        raw_reasoning = "".join(reasoning_parts)
        response_text = "".join(text_parts)

        if resp.get("stop_reason") == "refusal":
            details = resp.get("stop_details") or {}
            raise ModelRefusalError(
                self.provider_name,
                category=details.get("category"),
                explanation=details.get("explanation") or "",
                partial_text=response_text,
            )

        usage = resp.get("usage", {})
        output_tokens = usage.get("output_tokens", 0)
        reasoning_tokens = self._estimate_reasoning_tokens(
            response_text, raw_reasoning, output_tokens
        )
        version = self._model_version(model)
        summarised = version is None or version >= self._SUMMARISED_SINCE
        blocks = resp.get("content", [])
        container_id = self._container_id(resp)
        # The container travels beside the blocks: a later call whose history
        # holds this turn reuses it (_history_container()).
        native = {"content": blocks, "container": container_id}

        return AiResponse(
            text=response_text,
            input_tokens=usage.get("input_tokens", 0),
            output_tokens=max(0, output_tokens - reasoning_tokens),
            reasoning_tokens=reasoning_tokens,
            reasoning_text=raw_reasoning,
            reasoning_is_summary=bool(raw_reasoning) and summarised,
            tool_calls=tool_calls,
            message=self._assistant_message(response_text, tool_calls, native),
            grounding=self._grounding(blocks, request),
            code_execution=self._code_execution(blocks, container_id, request),
        )

    @staticmethod
    def _container_id(resp: dict[str, Any]) -> str | None:
        """The id of the container a response ran code in, or None."""
        container = resp.get("container")
        if isinstance(container, dict):
            return container.get("id") or None
        return None

    def _code_execution(
        self,
        blocks: list[dict[str, Any]],
        container_id: str | None,
        request: AiRequest,
    ) -> CodeExecution | None:
        """Read the code runs out of the content blocks and fetch their files.

        A ``server_tool_use`` block of a code sub-tool opens a run, and the
        ``*_tool_result`` block with its id closes it. A run left without a
        result is ``pending``: beside a client tool call the API returns the
        code call alone, and the result arrives with the next request. Files
        the code left in ``$OUTPUT_DIR`` come back as ``file_id`` entries of a
        bash result and are downloaded here.
        """
        if not request.code_execution:
            return None
        runs: list[CodeRun] = []
        by_id: dict[str, CodeRun] = {}
        file_ids: list[str] = []
        for block in blocks:
            kind = str(block.get("type", ""))
            if kind == "server_tool_use" and block.get("name") in self._CODE_SUB_TOOLS:
                language = self._CODE_SUB_TOOLS[block["name"]]
                tool_input = block.get("input") or {}
                if language == "text_editor":
                    code = json.dumps(tool_input, ensure_ascii=False)
                else:
                    code = str(tool_input.get("command") or tool_input.get("code") or "")
                run = CodeRun(language=language, code=code, status="pending")
                runs.append(run)
                by_id[str(block.get("id", ""))] = run
            elif kind.endswith("code_execution_tool_result"):
                run = by_id.get(str(block.get("tool_use_id", "")))
                if run is None:
                    # A result for a call made in an earlier response, the one a
                    # client tool call left pending.
                    run = CodeRun(language="bash", code="")
                    runs.append(run)
                file_ids.extend(self._read_code_result(block.get("content"), run, request))
        files = [self._download_file(file_id, request) for file_id in file_ids]
        return self._build_code_execution(request, runs, files, container_id)

    def _read_code_result(
        self, content: Any, run: CodeRun, request: AiRequest
    ) -> list[str]:
        """Fill ``run`` from a code result's ``content``; return its file ids."""
        if not isinstance(content, dict):
            run.status = "error"
            return []
        error_code = content.get("error_code")
        if error_code:
            run.status = "timeout" if error_code == "execution_time_exceeded" else "error"
            run.error = str(error_code)
            if error_code == "unavailable":
                _log.warning(
                    "Anthropic code execution was unavailable for model '%s'",
                    request.model,
                )
            return []
        if content.get("type") == "text_editor_code_execution_view_result":
            # A file the model looked at: its text is what the operation output.
            run.output = str(content.get("content") or "")
            run.status = "ok"
            return []
        run.output = str(content.get("stdout") or "")
        run.error = str(content.get("stderr") or "")
        return_code = content.get("return_code")
        run.status = "ok" if return_code in (None, 0) else "error"
        return [
            str(entry["file_id"])
            for entry in content.get("content") or []
            if isinstance(entry, dict) and entry.get("file_id")
        ]

    def _download_file(self, file_id: str, request: AiRequest) -> CodeFile:
        """Fetch a file the code produced, through the Files API.

        A failed download does not fail the call: the answer is already paid
        for, and retrying the call would run the code again. The file comes
        back with ``data=None`` and its ``file_id``, and a warning is logged.
        Either way the id is tracked for ``cleanup()`` to delete, since an
        Anthropic file never expires on its own.
        """
        with _FILES_LOCK:
            _GENERATED_FILES.add(file_id)
        headers = self._files_headers()
        url = f"{self.base_url}/v1/files/{file_id}"
        name: str | None = None
        mime_type: str | None = None
        try:
            meta = get_json(url, request.timeout, headers)
            name = meta.get("filename") or None
            mime_type = meta.get("mime_type") or None
            data, served_type = get_bytes(f"{url}/content", request.timeout, headers)
        except Exception as exc:  # noqa: BLE001 - reported, never raised
            _log.warning(
                "Could not download file '%s' produced by code on Anthropic: %s",
                file_id, exc,
            )
            return CodeFile(name=name, mime_type=mime_type, data=None, file_id=file_id)
        return CodeFile(
            name=name, mime_type=mime_type or served_type, data=data, file_id=file_id,
        )

    def cleanup(self) -> None:
        """Delete every file this library put on the Anthropic Files API.

        Uploaded attachments and files the code execution tool produced alike,
        including those of an earlier instance evicted by
        ``configure_provider()``: both registries live at module level. An entry
        is removed only once its delete succeeded, so a file that could not be
        deleted is retried by the next ``cleanup()`` rather than forgotten. A
        404 counts as success, the file being gone either way. Never raises.
        """
        with _FILES_LOCK:
            uploads = list(_UPLOADED_FILES.items())
            generated = list(_GENERATED_FILES)
        if not (uploads or generated) or not self.api_key:
            return
        timeout = _DELETE_TIMEOUT
        headers = self._files_headers()

        def _delete(file_id: str) -> bool:
            try:
                delete(f"{self.base_url}/v1/files/{file_id}", timeout, headers)
            except NonRetryableHttpError as exc:
                if exc.code == 404:
                    return True
                _log.debug("Failed to delete Anthropic file '%s': %s", file_id, exc)
                return False
            except Exception as exc:  # noqa: BLE001 - cleanup() never raises
                # Swallowed so the other deletes still run, but a file left on
                # the storage is the leak cleanup() exists to prevent.
                _log.debug("Failed to delete Anthropic file '%s': %s", file_id, exc)
                return False
            return True

        for key, file_id in uploads:
            if _delete(file_id):
                with _FILES_LOCK:
                    if _UPLOADED_FILES.get(key) == file_id:
                        del _UPLOADED_FILES[key]
        for file_id in generated:
            if _delete(file_id):
                with _FILES_LOCK:
                    _GENERATED_FILES.discard(file_id)
