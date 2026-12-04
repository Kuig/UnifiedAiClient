from __future__ import annotations

import json
import logging
import re
import urllib.error
from dataclasses import replace
from datetime import datetime
from typing import Any

from unified_ai_client.exceptions import (
    ContextLengthError,
    NonRetryableError,
    NonRetryableHttpError,
    UnsupportedFileError,
)
from unified_ai_client.file_utils import encode_file_base64, normalize_file_paths
from unified_ai_client.http import get_json, post_json
from unified_ai_client.models import (
    AiRequest,
    AiResponse,
    EmbeddingRequest,
    GpuPlan,
    LoadedModel,
    ModelInfo,
    ProviderConfig,
    TokenLogprob,
    ToolCall,
)
from unified_ai_client.providers.base import BaseProvider

_log = logging.getLogger("unified_ai_client.providers.ollama")

# An unload queues behind any generation already running, so it gets its own
# short deadline rather than the provider timeout, which is usually minutes.
_UNLOAD_TIMEOUT: int = 30

# /api/ps reads the scheduler's own table and does not queue behind a
# generation, so it gets a short deadline of its own.
_PS_TIMEOUT: int = 10

# The load options of a resident instance: the fields of api.Runner in ollama's
# api/types.go. The scheduler reloads the model when a request differs from the
# instance on any of them (server/sched.go, reloadReason), with one exception
# spare_gpu relies on: a request that leaves num_gpu unset matches any placement.
# Any other option left out resolves to the server default, not to the
# instance's value, so leaving num_batch out reloads an instance loaded with
# another one. Hence _LOAD_OPTIONS below.
_RUNNER_OPTIONS: frozenset[str] = frozenset({
    "num_ctx", "num_batch", "num_gpu", "main_gpu", "use_mmap", "num_thread",
    "draft_num_predict",
})

# The load options this process last sent for a model, keyed by server and
# model name, num_gpu left out since unset matches any placement. /api/ps does
# not report them, so this is the only way a spare_gpu reuse can send back what
# an instance of ours was loaded with; an empty dict is a real answer (loaded
# with the defaults). Module-level so a configure_provider() eviction does not
# lose it and the tests can reset it. It goes stale if another process reloads
# the model with other options, and the reuse then reloads it: the same limit
# as for any instance another process loaded.
_LOAD_OPTIONS: dict[tuple[str, str], dict[str, Any]] = {}

# /api/ps reports nanoseconds, which datetime.fromisoformat() refuses before 3.11.
_FRACTION = re.compile(r"\.(\d+)")

# The blobs a model is built from, as /api/show lists them in its Modelfile.
_FROM_LINE = re.compile(r"^FROM\s+(\S.*?)\s*$", re.MULTILINE)

# The FROM blobs of a resident model, keyed by the manifest digest /api/ps
# reports. A digest names its manifest's content, so the entry never goes
# stale, on any server; it spares the /api/show per resident model that every
# spare_gpu attempt would otherwise repeat. Module-level only so the tests can
# reset it with the other registries; losing it costs one request per model.
_WEIGHTS_BY_DIGEST: dict[str, frozenset[str]] = {}

_TRANSLATED_OPTIONS: dict[str, str] = {
    "context_size": "num_ctx",
    "max_tokens": "num_predict",
}
"""Library option names that Ollama spells differently."""

_MODEL_PARAM_OPTIONS: frozenset[str] = frozenset({"temperature", "top_k", "top_p"})
"""Library options Ollama accepts under the very same name."""

# Request-body fields per endpoint, copied from ChatRequest, GenerateRequest and
# EmbedRequest in ollama's api/types.go. Inside `options` Ollama would discard
# them with only a server-side warning. `system` is left out: system_prompt fills it.
_CHAT_FIELDS: frozenset[str] = frozenset({
    "format", "think", "truncate", "shift", "logprobs", "top_logprobs",
})
_GENERATE_FIELDS: frozenset[str] = _CHAT_FIELDS | {"raw", "suffix", "template", "context"}
_EMBED_FIELDS: frozenset[str] = frozenset({"truncate", "dimensions"})
_TOP_LEVEL_FIELDS: frozenset[str] = _GENERATE_FIELDS | _EMBED_FIELDS

# Every over-long-input answer of /api/embed carries this phrase, whichever of
# its three wordings applies (server/routes.go, EmbedHandler).
_CONTEXT_LENGTH_MARKER: str = "context length"

# /api/chat checks the completion capability before it loads anything, so an
# embedding-only model is refused with `"<model>" does not support chat`.
_NO_CHAT_MARKER: str = "does not support chat"

_MESSAGE_FIELDS: tuple[str, ...] = (
    "role", "content", "thinking", "images", "tool_calls", "tool_name", "tool_call_id",
)
"""The fields of ``Message`` in ollama's api/types.go, the ones a replayed reply keeps."""


def _fold_options(opts: dict[str, Any], options: dict[str, Any]) -> None:
    """Fold merged options into an Ollama model ``options`` dict, in place.

    A ``None`` value is "not set" and skipped, so a call-time ``None`` leaves
    the configured value in place. Otherwise four outcomes, and which one a key
    gets is the whole of the rule:

    - a name Ollama spells differently is translated (``context_size`` becomes
      ``num_ctx``);
    - a name Ollama shares is kept as it is;
    - a request-level field (``think``, ``raw``, ``suffix``, ...) is left out,
      because it belongs in the body, where ``_request_fields()`` puts it;
    - anything else the library owns is dropped, because this adapter either
      consumes it elsewhere, as it does with ``keep_alive`` and
      ``use_generate``, or it belongs to another adapter entirely, as
      ``disable_safety`` belongs to Google. Neither has any business inside a
      model parameter block.

    Everything else passes through untouched, which is how a model-specific
    knob such as ``visual_token_budget`` or ``repeat_penalty`` reaches the
    model without this library knowing it exists.

    Args:
        opts: Source options, from the provider config or from the request.
        options: The Ollama ``options`` dict to update in place.
    """
    for k, v in opts.items():
        if v is not None and _is_model_option(k):
            options[_TRANSLATED_OPTIONS.get(k, k)] = v


def _is_model_option(key: str) -> bool:
    """Whether ``_fold_options()`` puts this key into the model ``options``."""
    if key in _TRANSLATED_OPTIONS or key in _MODEL_PARAM_OPTIONS:
        return True
    return key not in _TOP_LEVEL_FIELDS and key not in BaseProvider._LIBRARY_OPTION_KEYS


def _model_key(name: str) -> str:
    """A model name as the server lists it: lower case, ``:latest`` when untagged."""
    key = name.strip().lower()
    if ":" not in key.rsplit("/", 1)[-1]:
        key += ":latest"
    return key


def _positive_int(value: Any) -> int | None:
    """An integer field of a server reply, or None when absent or not positive."""
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        return None
    return value


def _parse_time(value: Any) -> datetime | None:
    """A timestamp of a server reply as an aware datetime, or None if unreadable."""
    if not isinstance(value, str) or not value:
        return None
    text = _FRACTION.sub(lambda m: "." + (m.group(1) + "000000")[:6], value.strip())
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        return None
    return parsed if parsed.tzinfo is not None else None


def _reuses(plan: GpuPlan | None) -> bool:
    """Whether a request reuses a resident instance, and must leave it as it is."""
    return plan is not None and plan.action == "reuse"


def _apply_spare_gpu(options: dict[str, Any], plan: GpuPlan | None) -> None:
    """Apply a ``spare_gpu`` plan to a model ``options`` block, in place.

    Reusing a resident instance means sending exactly the load options it was
    loaded with, so the server does not reload it: its own context window, and
    for an instance this process loaded the rest of what it sent then. The
    instance wins over what the caller configured, which is the point of the
    flag. Loading on the CPU means ``num_gpu: 0``, over any value the caller
    set.

    Args:
        options: The ``options`` block built for the request.
        plan: The plan for this attempt, or None when the call did not ask.
    """
    if plan is None:
        return
    if plan.action == "reuse":
        requested = {k: options.pop(k) for k in sorted(options) if k in _RUNNER_OPTIONS}
        options.update(plan.load_options or ())
        if plan.context_length:
            options["num_ctx"] = plan.context_length
        changed = [
            f"{key} {options[key]} instead of {value}"
            for key, value in requested.items()
            if key in options and options[key] != value
        ]
        if changed:
            _log.warning(
                "Ollama: spare_gpu reuses the resident instance with %s requested, "
                "to avoid reloading it",
                ", ".join(changed),
            )
        dropped = [k for k in requested if k not in options]
        if dropped:
            _log.debug(
                "Ollama: spare_gpu reuses the resident instance; not sending %s",
                ", ".join(dropped),
            )
    elif plan.action == "cpu":
        if options.get("num_gpu") not in (None, 0):
            _log.debug(
                "Ollama: spare_gpu loads on the CPU; num_gpu=%s replaced by 0",
                options["num_gpu"],
            )
        options["num_gpu"] = 0


def _tool_link(name: str | None, call_id: str | None) -> dict[str, str]:
    """The fields that tie a ``role: "tool"`` message to the call it answers."""
    link: dict[str, str] = {}
    if name:
        link["tool_name"] = name
    if call_id:
        link["tool_call_id"] = call_id
    return link


def _request_fields(opts: dict[str, Any], allowed: frozenset[str]) -> dict[str, Any]:
    """Pick the request-level fields one endpoint accepts out of merged options.

    Args:
        opts: Merged options, config below call-time.
        allowed: The fields the target endpoint defines.

    Returns:
        The fields to merge into the request body, last, so that they win over
        anything the adapter derived itself, such as ``think`` from
        ``thinking`` or ``format`` from ``format_json``.
    """
    return {k: v for k, v in opts.items() if k in allowed}


class OllamaProvider(BaseProvider):
    """Ollama provider adapter utilizing native urllib.request.

    Communicates with a local Ollama server without requiring third-party
    dependencies like the official 'ollama' Python library.

    File handling:
    - Images and audio: encoded as base64 and sent in the 'images' field, which
      the server decodes by content. Audio is WAV, MP3 or FLAC only, and needs
      a model with an audio encoder (Gemma 4 e2b/e4b); a tag without one is
      refused by the server.
    - Text files: inlined into the prompt using inline_text_attachments().
    - PDFs: rejected. Neither endpoint has a field for them.
    """

    DEFAULT_URL: str = "http://localhost:11434"

    # images[] carries both; the server tells them apart by content.
    SUPPORTED_FILE_TYPES: frozenset[str] = frozenset({"image", "audio"})

    # What the audio decoder reads, verified on 0.40.11: OGG, Opus, M4A and AAC
    # are a 400 "Failed to load image or audio file".
    SUPPORTED_EXTENSIONS: dict[str, frozenset[str]] = {
        "audio": frozenset({".wav", ".mp3", ".flac"}),
    }

    # Ollama keeps a model in VRAM between requests and can be told to drop it.
    SUPPORTS_UNLOAD: bool = True

    SUPPORTS_EMBEDDINGS: bool = True

    # Verified on 0.40.11; the entries cover the whole generation, thinking
    # trace and its template markers included.
    SUPPORTS_LOGPROBS: bool = True

    # ChatRequest has no tool_choice (api/types.go), so call_ai() honours
    # "none" by leaving the definitions out; a history with tool calls and
    # results and no tools is accepted (verified live on 0.40.18).
    TOOL_CHOICE_FIELD: bool = False

    # /api/embed takes an input object with an image and an audio track; which
    # tags can read them is up to the model.
    SUPPORTED_EMBEDDING_FILE_TYPES: frozenset[str] = frozenset({"image", "audio"})

    # Reads /api/ps to leave the GPU to the models already on it.
    SUPPORTS_SPARE_GPU: bool = True

    # Lists the installed models, so it answers "is the server up" for free.
    PROBE_PATH: str | None = "/api/tags"

    # The levers this adapter reads for itself: three folded into `options`
    # under their own name, two translated to Ollama's spelling, and two that
    # steer the adapter without ever reaching the wire as raw keys.
    _CONSUMED_OPTION_KEYS: frozenset[str] = frozenset(
        set(_TRANSLATED_OPTIONS) | _MODEL_PARAM_OPTIONS | {"keep_alive", "use_generate"}
    )

    def __init__(self, config: ProviderConfig) -> None:
        """Initialize the Ollama provider.

        Args:
            config: ProviderConfig instance containing connection details.
        """
        self.config = config
        self.base_url = (config.url or self.DEFAULT_URL).rstrip("/")

    def _post(
        self, endpoint: str, payload: dict[str, Any], timeout: int
    ) -> dict[str, Any]:
        """Perform a HTTP POST request to the Ollama server.

        Args:
            endpoint: API endpoint path (e.g. '/api/chat').
            payload: JSON payload dictionary.
            timeout: Request timeout in seconds.

        Returns:
            The parsed JSON response.

        Raises:
            NonRetryableHttpError: On a 4xx other than 408/409/425/429. An
                unknown model is a 404 here, so this is the common case.
            ProviderHttpError: On any other HTTP error response.
            urllib.error.URLError: On network connection issues.
        """
        _log.debug(
            "Ollama POST %s: model=%s timeout=%ss keep_alive=%s options=%s",
            endpoint,
            payload.get("model"),
            timeout,
            payload.get("keep_alive"),
            sorted(payload.get("options") or {}),
        )
        # No auth headers: a local server authenticates nobody.
        return post_json(f"{self.base_url}{endpoint}", payload, timeout)

    def _post_loading(
        self,
        endpoint: str,
        payload: dict[str, Any],
        timeout: int,
        plan: GpuPlan | None,
    ) -> dict[str, Any]:
        """POST a request that may load the model, remembering its load options.

        Recorded in ``_LOAD_OPTIONS`` once the server has answered, an error
        status included: the scheduler loads the model before it reads the
        input, so a 413 for an over-long one still leaves an instance with
        these options. Not after a transport error, which says nothing about
        the server, nor on a reuse, which changes nothing.

        Args:
            endpoint: API endpoint path.
            payload: JSON payload, its ``options`` the ones a load would use.
            timeout: Request timeout in seconds.
            plan: The ``spare_gpu`` plan of this attempt, or None.

        Returns:
            The parsed JSON response.
        """
        try:
            resp = self._post(endpoint, payload, timeout)
        except urllib.error.HTTPError:
            self._remember_load(payload, plan)
            raise
        self._remember_load(payload, plan)
        return resp

    def _remember_load(self, payload: dict[str, Any], plan: GpuPlan | None) -> None:
        """Record the load options a request sent, unless it reused an instance."""
        if _reuses(plan):
            return
        options = payload.get("options") or {}
        _LOAD_OPTIONS[(self.base_url, _model_key(payload["model"]))] = {
            k: v for k, v in options.items() if k in _RUNNER_OPTIONS and k != "num_gpu"
        }

    def _get(self, endpoint: str, timeout: int) -> dict[str, Any]:
        """Perform a HTTP GET request to the Ollama server.

        Args:
            endpoint: API endpoint path (e.g. '/api/tags').
            timeout: Request timeout in seconds.

        Returns:
            The parsed JSON response.

        Raises:
            NonRetryableHttpError: On a 4xx other than 408/409/425/429.
            ProviderHttpError: On any other HTTP error response.
            urllib.error.URLError: On network connection issues.
        """
        # No auth headers: a local server authenticates nobody.
        return get_json(f"{self.base_url}{endpoint}", timeout)

    def list_models(self, *, timeout: int | None = None) -> list[ModelInfo]:
        """List the installed models, with the capabilities Ollama reports.

        ``GET /api/tags`` names the models and ``POST /api/show`` describes each
        one: a ``capabilities`` array (``vision``, ``tools``, ``thinking``,
        ``embedding``) and a context length. That is one extra request per
        model, so a failure on a single model leaves its capability fields
        ``None`` and keeps it in the list: a model that is installed is still
        installed when the detail lookup fails.

        Args:
            timeout: Seconds to wait for each request. Defaults to the
                configured timeout.

        Returns:
            One ``ModelInfo`` per installed model.

        Raises:
            NonRetryableHttpError: On a 4xx other than 408/409/425/429.
            ProviderHttpError: On any other HTTP error response.
            urllib.error.URLError: On network connection issues, listing only.
        """
        effective_timeout = self._resolve_timeout(timeout)
        tags = self._get("/api/tags", effective_timeout)

        models: list[ModelInfo] = []
        for entry in tags.get("models", []):
            name = entry.get("model") or entry.get("name")
            if not name:
                continue
            try:
                details = self._post("/api/show", {"model": name}, effective_timeout)
            except (OSError, ValueError) as exc:
                # URLError, HTTP errors and a JSON decode failure all land here.
                _log.debug("Ollama /api/show failed for '%s': %s", name, exc)
                models.append(ModelInfo(id=name, provider=self.provider_name))
                continue
            models.append(self._model_info(name, details))
        return models

    def _model_info(self, name: str, details: dict[str, Any]) -> ModelInfo:
        """Build a ``ModelInfo`` from one ``/api/show`` response.

        Args:
            name: The model identifier.
            details: Parsed ``/api/show`` response.

        Returns:
            The model with each field set only if the response said enough to
            decide it. A response without a ``capabilities`` array (an older
            server) leaves those fields unknown rather than all ``False``.
        """
        info = ModelInfo(id=name, provider=self.provider_name)
        capabilities = details.get("capabilities")
        if isinstance(capabilities, list):
            info = replace(
                info,
                reasoning="thinking" in capabilities,
                tool_use="tools" in capabilities,
                embeddings="embedding" in capabilities,
                file_types=frozenset(
                    file_type for capability, file_type in (("vision", "image"), ("audio", "audio"))
                    if capability in capabilities
                ),
            )

        # The context length is keyed by architecture: "llama.context_length",
        # "gemma3.context_length", and so on.
        model_info = details.get("model_info") or {}
        for key, value in model_info.items():
            if key.endswith(".context_length") and isinstance(value, int):
                info = replace(info, context_length=value)
                break
        return info

    def list_loaded_models(self, *, timeout: int | None = None) -> list[LoadedModel]:
        """List the models the server holds in memory, and where, via ``/api/ps``.

        Args:
            timeout: Seconds to wait. Defaults to the configured timeout.

        Returns:
            One ``LoadedModel`` per resident model, its fields ``None`` where
            the server reported nothing usable.

        Raises:
            NonRetryableHttpError: On a 4xx other than 408/409/425/429.
            ProviderHttpError: On any other HTTP error response.
            urllib.error.URLError: On network connection issues.
        """
        resp = self._get("/api/ps", self._resolve_timeout(timeout))
        loaded: list[LoadedModel] = []
        for entry in resp.get("models") or []:
            name = entry.get("model") or entry.get("name")
            if not name:
                continue
            vram = entry.get("size_vram")
            loaded.append(LoadedModel(
                id=name,
                provider=self.provider_name,
                size=_positive_int(entry.get("size")),
                # Zero is a real answer here: the model sits on the CPU.
                vram=vram if isinstance(vram, int) and not isinstance(vram, bool)
                and vram >= 0 else None,
                context_length=_positive_int(entry.get("context_length")),
                expires_at=_parse_time(entry.get("expires_at")),
                digest=entry.get("digest") or None,
            ))
        return loaded

    def _plan_spare_gpu(self, model: str) -> GpuPlan:
        """Decide from ``/api/ps`` how a ``spare_gpu=True`` request loads ``model``.

        Three outcomes. A resident model is reused where it is, with its own
        context window and, when this process loaded it, the load options it
        sent then (``_LOAD_OPTIONS``, looked up under the name ``/api/ps``
        lists the instance by, since a tag on the same weights shares it). A
        model that is not resident is loaded on the CPU when another model
        holds GPU memory, and normally when none does, since then there is
        nobody to evict. Nothing here is atomic: the state may change
        between this request and the one it plans, a window of one local
        round trip that is accepted and documented.

        Raises:
            NonRetryableHttpError: On a 4xx other than 408/409/425/429.
            ProviderHttpError: On any other HTTP error response.
            urllib.error.URLError: On network connection issues. A failure
                fails the attempt; it never falls back to a plain load.
        """
        loaded = self.list_loaded_models(timeout=_PS_TIMEOUT)
        resident = self._find_resident(model, loaded)
        if resident is not None:
            recorded = _LOAD_OPTIONS.get((self.base_url, _model_key(resident.id)))
            plan = GpuPlan(
                "reuse",
                context_length=resident.context_length,
                load_options=None if recorded is None else tuple(sorted(recorded.items())),
            )
        elif any((m.vram or 0) > 0 for m in loaded):
            plan = GpuPlan("cpu")
        else:
            plan = GpuPlan("load")
        _log.debug("Ollama spare_gpu plan for '%s': %s", model, plan)
        return plan

    def _find_resident(self, model: str, loaded: list[LoadedModel]) -> LoadedModel | None:
        """The resident instance serving ``model``, if any.

        Matched by name first, then by the weights. The server keeps one
        instance per set of weights, so a tag built from another model's blobs
        (a custom Modelfile over ``gemma4:e2b``, say) is served by that model's
        instance, which ``/api/ps`` lists under the name it was loaded with.
        Verified on 0.40.19: two such tags have different digests and the same
        ``FROM`` blobs, and loading one evicts the other.
        """
        if not loaded:
            return None
        key = _model_key(model)
        for entry in loaded:
            if _model_key(entry.id) == key:
                return entry
        wanted = self._weights(model)
        if not wanted:
            return None
        return next((e for e in loaded if self._resident_weights(e) == wanted), None)

    def _resident_weights(self, entry: LoadedModel) -> frozenset[str] | None:
        """The ``FROM`` blobs of a resident model, cached by its digest."""
        if entry.digest and entry.digest in _WEIGHTS_BY_DIGEST:
            return _WEIGHTS_BY_DIGEST[entry.digest]
        weights = self._weights(entry.id)
        if entry.digest and weights:
            _WEIGHTS_BY_DIGEST[entry.digest] = weights
        return weights

    def _model_key(self, model: str) -> str:
        """A model name as ``/api/ps`` lists it: lower case, ``:latest`` when untagged."""
        return _model_key(model)

    def _weights(self, model: str) -> frozenset[str] | None:
        """The blob names of the ``FROM`` lines of a model's Modelfile.

        Returns:
            The set, or None when the server does not know the model or shows
            no blob, which matches nothing.
        """
        try:
            details = self._post("/api/show", {"model": model}, _PS_TIMEOUT)
        except NonRetryableHttpError as exc:
            _log.debug("Ollama: no Modelfile for '%s': %s", model, exc)
            return None
        blobs = frozenset(
            re.split(r"[\\/]", path)[-1]
            for path in _FROM_LINE.findall(details.get("modelfile") or "")
        )
        return blobs or None

    def _process_files_for_message(
        self, file_paths: list[str], prompt: str
    ) -> tuple[str, list[str]]:
        """Process a list of file paths for an Ollama message.

        Images and audio are base64-encoded into the 'images' field; text files
        are inlined into the prompt. Anything else is rejected: the endpoints
        carry no other kind of attachment, and a PDF placed in images[] would
        fail to decode.

        Args:
            file_paths: List of file paths to process.
            prompt: The message text prompt to augment.

        Returns:
            A tuple of (modified_prompt, list_of_base64_strings).

        Raises:
            FileNotFoundError: If an attachment does not exist.
            UnsupportedFileError: If an attachment is not an image, audio in a
                decodable format, or text.
        """
        effective_prompt, native = self._partition_attachments(file_paths, prompt)

        multimodal_data: list[str] = []
        for fp, ft in native:
            if ft not in ("image", "audio"):
                raise self._unsupported_native_error(fp, ft)
            _log.debug("Ollama: encoding '%s' as base64 %s data", fp, ft)
            multimodal_data.append(encode_file_base64(fp))

        return effective_prompt, multimodal_data

    def call(self, request: AiRequest) -> AiResponse:
        """Execute an AI inference call to Ollama.

        Routes to ``/api/chat``, or to ``/api/generate`` when ``use_generate``
        is set. ``output_tokens`` and ``reasoning_tokens`` split Ollama's single
        ``eval_count``, see ``_estimate_reasoning_tokens()``; the thinking trace
        is harvested whether or not it was asked for, since a model may produce
        one anyway.

        Args:
            request: The request containing parameters.

        Returns:
            Standardized response.

        Raises:
            NonRetryableError: If the request needs a field the chosen endpoint
                does not have.
        """
        opts = self._merge_options(request)
        use_generate = bool(opts.get("use_generate", False))
        self._check_endpoint_fields(request, opts, use_generate)
        if use_generate:
            return self._generate(request, opts)
        return self._chat(request, opts)

    def _check_endpoint_fields(
        self, request: AiRequest, opts: dict[str, Any], use_generate: bool
    ) -> None:
        """Refuse what the chosen endpoint cannot carry, and log what it drops.

        Raises:
            NonRetryableError: If ``/api/generate`` is asked for history, tools
                or tool results, or ``/api/chat`` for a completion-only field.
                Dropping either would change the answer rather than degrade it.
        """
        if use_generate:
            unsupported = [
                name for name, value in (
                    ("tools", request.tools),
                    ("tool_results", request.tool_results),
                    ("messages", request.messages),
                ) if value
            ]
            if unsupported:
                raise NonRetryableError(
                    "Ollama's use_generate routes to /api/generate, which has "
                    f"no place for {', '.join(unsupported)}. Turn "
                    "use_generate off, or drop the field(s), to use "
                    "/api/chat instead."
                )
        else:
            generate_only = sorted(
                k for k in opts if k in _GENERATE_FIELDS - _CHAT_FIELDS
            )
            if generate_only:
                raise NonRetryableError(
                    f"Ollama's /api/chat has no place for {', '.join(generate_only)}; "
                    "only /api/generate accepts it. Set use_generate=True."
                )

        endpoint_fields = _GENERATE_FIELDS if use_generate else _CHAT_FIELDS
        self._report_dropped_options(
            self._foreign_option_keys(opts)
            | {k for k in opts if k in _TOP_LEVEL_FIELDS - endpoint_fields},
            "owned by another provider, or not a field of this endpoint",
        )

    def _build_options(self, request: AiRequest, opts: dict[str, Any]) -> dict[str, Any]:
        """Build the model ``options`` block.

        ``extra_options`` are folded first, config below call-time, and an
        explicit request argument wins over both. A lever nobody set is left
        out, so the Modelfile's ``PARAMETER`` lines and the server defaults stay
        in charge.

        Args:
            request: The request whose arguments take precedence.
            opts: Merged options from ``_merge_options()``.

        Returns:
            The ``options`` dict for the payload.
        """
        options: dict[str, Any] = {}
        _fold_options(self.config.extra_options or {}, options)
        _fold_options(request.extra_options or {}, options)

        for key, value in (
            ("temperature", request.temperature),
            ("top_k", request.top_k),
            ("top_p", request.top_p),
        ):
            resolved = self._prefer_request(value, opts, key)
            if resolved is not None:
                options[key] = resolved

        if request.max_tokens is not None:
            options["num_predict"] = request.max_tokens
        return options

    def _base_payload(self, request: AiRequest, opts: dict[str, Any]) -> dict[str, Any]:
        """The fields ``/api/chat`` and ``/api/generate`` share."""
        options = self._build_options(request, opts)
        _apply_spare_gpu(options, request.spare_gpu)
        payload: dict[str, Any] = {
            "model": request.model,
            "stream": False,
            "options": options,
        }
        # A resident instance reused under spare_gpu keeps its own residency:
        # the server leaves it alone only when the field is absent.
        keep_alive = opts.get("keep_alive")
        if keep_alive is not None and not _reuses(request.spare_gpu):
            payload["keep_alive"] = keep_alive
        if request.format_json:
            payload["format"] = "json"
        if request.thinking is True:
            payload["think"] = True
        elif request.thinking is False:
            payload["think"] = False
        if request.logprobs is not None:
            payload["logprobs"] = True
            payload["top_logprobs"] = request.logprobs
        return payload

    def _build_message(self, msg: dict[str, Any]) -> dict[str, Any]:
        """Convert one history entry, keeping its text, files and tool calls.

        Args:
            msg: Source message dict. May contain ``files`` and, on an assistant
                message, ``tool_calls``; a ``role: "tool"`` entry may carry
                ``name`` and ``tool_call_id``. An assistant entry carrying this
                provider's ``provider_state`` is replayed from it, thinking
                trace included.

        Returns:
            Ollama-format message dict.
        """
        native = self._native_message(msg)
        if isinstance(native, dict):
            return {k: native[k] for k in _MESSAGE_FIELDS if k in native}

        role = msg.get("role", "user")
        content = msg.get("content", "")
        msg_files = normalize_file_paths(msg.get("files"))
        images: list[str] = []
        if msg_files:
            content, images = self._process_files_for_message(msg_files, content)

        entry: dict[str, Any] = {"role": role, "content": content}
        if images:
            entry["images"] = images
        if role == "assistant" and msg.get("tool_calls"):
            entry["tool_calls"] = []
            for tc in msg["tool_calls"]:
                call_id, name, arguments = self._tool_call_fields(tc)
                call: dict[str, Any] = {"function": {"name": name, "arguments": arguments}}
                if call_id:
                    call["id"] = call_id
                entry["tool_calls"].append(call)
        if role == "tool":
            entry.update(_tool_link(msg.get("name"), msg.get("tool_call_id")))
        return entry

    def _chat(self, request: AiRequest, opts: dict[str, Any]) -> AiResponse:
        """Send the request to ``/api/chat`` and parse the reply."""
        messages: list[dict[str, Any]] = []
        if request.system_prompt:
            messages.append({"role": "system", "content": request.system_prompt})
        for msg in request.messages or []:
            messages.append(self._build_message(msg))

        # Skipped turns are not encoded either: a tool-result continuation's
        # attachments would be read for nothing.
        if self._wants_current_turn(request):
            prompt, images = self._process_files_for_message(
                normalize_file_paths(request.file_path), request.prompt
            )
            user_message: dict[str, Any] = {"role": "user", "content": prompt}
            if images:
                user_message["images"] = images
            messages.append(user_message)

        for tr in request.tool_results or []:
            messages.append(
                {"role": "tool", "content": tr.content, **_tool_link(tr.name, tr.call_id)}
            )

        payload = self._base_payload(request, opts)
        payload["messages"] = messages
        if request.tools:
            payload["tools"] = [
                {
                    "type": "function",
                    "function": {
                        "name": t.name,
                        "description": t.description,
                        "parameters": t.parameters,
                    },
                }
                for t in request.tools
            ]
        # Last, so a `think` level such as "high" or a JSON-schema `format`
        # overrides what the tri-state flags derived.
        payload.update(_request_fields(opts, _CHAT_FIELDS))

        resp = self._post_loading("/api/chat", payload, request.timeout, request.spare_gpu)
        message = resp.get("message", {})
        return self._build_response(
            resp,
            message.get("content", "") or "",
            message.get("thinking", "") or "",
            self._parse_tool_calls(message),
            native={"role": "assistant", **message},
            logprobs=self._collect_logprobs(request, resp.get("logprobs")),
        )

    def _generate(self, request: AiRequest, opts: dict[str, Any]) -> AiResponse:
        """Send the request to ``/api/generate`` and parse the reply.

        The endpoint takes one prompt with its attachments, a system prompt and
        the same ``think`` flag as ``/api/chat``; history and tools were refused
        by ``_check_endpoint_fields()``.
        """
        prompt, images = self._process_files_for_message(
            normalize_file_paths(request.file_path), request.prompt
        )
        payload = self._base_payload(request, opts)
        payload["prompt"] = prompt
        if request.system_prompt:
            payload["system"] = request.system_prompt
        if images:
            payload["images"] = images
        payload.update(_request_fields(opts, _GENERATE_FIELDS))

        resp = self._post_loading("/api/generate", payload, request.timeout, request.spare_gpu)
        return self._build_response(
            resp, resp.get("response", "") or "", resp.get("thinking", "") or "", [],
            logprobs=self._collect_logprobs(request, resp.get("logprobs")),
        )

    @staticmethod
    def _parse_tool_calls(message: dict[str, Any]) -> list[ToolCall]:
        """Read the tool calls of a chat reply, giving each an id.

        Ollama does not always return one, so a missing id is derived from the
        tool name and position.
        """
        tool_calls: list[ToolCall] = []
        for tc in message.get("tool_calls") or []:
            fn = tc.get("function", {})
            tc_id = tc.get("id") or f"{fn.get('name', 'tool')}_{len(tool_calls)}"
            tool_calls.append(ToolCall(
                id=tc_id,
                name=fn.get("name", ""),
                arguments=fn.get("arguments") or {},
            ))
        return tool_calls

    def _build_response(
        self,
        resp: dict[str, Any],
        text: str,
        thinking: str,
        tool_calls: list[ToolCall],
        native: dict[str, Any] | None = None,
        logprobs: list[TokenLogprob] | None = None,
    ) -> AiResponse:
        """Assemble the ``AiResponse``, splitting ``eval_count`` between trace and answer.

        ``native`` is the reply message ``/api/chat`` returned, kept for replay;
        ``/api/generate`` has no message to keep.
        """
        eval_count = resp.get("eval_count", 0)
        reasoning_tokens = self._estimate_reasoning_tokens(text, thinking, eval_count)
        return AiResponse(
            text=text,
            input_tokens=resp.get("prompt_eval_count", 0),
            output_tokens=max(0, eval_count - reasoning_tokens),
            reasoning_tokens=reasoning_tokens,
            reasoning_text=thinking,
            tool_calls=tool_calls,
            message=self._assistant_message(text, tool_calls, native),
            logprobs=logprobs,
        )

    def preload_model(
        self,
        model: str,
        keep_alive: str | int | None = None,
        context_size: int | None = None,
        extra_options: dict | None = None,
        *,
        timeout: int | None = None,
        spare_gpu: GpuPlan | None = None,
    ) -> None:
        """Pre-load an Ollama model into memory with the specified options.

        Includes any provider-level ``extra_options`` (registered via
        ``configure_provider()``) and call-time overrides in the preload
        payload so Ollama allocates the model with the correct options
        (e.g. context window size) from the start.

        An embedding-only model cannot be loaded through ``/api/chat``, which
        refuses it as not supporting chat before loading anything. It is then
        loaded through ``/api/embed`` with an empty input instead, under the
        same rule as ``embed()``: only the call's own ``extra_options`` and
        ``context_size`` reach its ``options``, since the registered ones are
        written for the chat model.

        Args:
            model: Model identifier.
            keep_alive: How long to keep the model loaded. A number is seconds,
                ``0`` unloads it once idle and ``-1`` keeps it resident
                indefinitely; a string is a Go duration such as ``'15m'``.
                ``None`` falls back to the value registered via
                ``configure_provider()``, then to the server's own default.
            context_size: Context window size in tokens. Mapped to ``num_ctx``.
                Takes priority over ``context_size`` in ``extra_options``.
            extra_options: Additional provider-specific options merged into the
                preload request options dict.
            timeout: Seconds to wait for the request. Defaults to the timeout
                registered for this provider.
            spare_gpu: The plan ``client.preload_model()`` or ``warm_up()``
                built for ``spare_gpu=True``, or None.
        """
        options: dict[str, Any] = {}
        _fold_options(self.config.extra_options or {}, options)
        _fold_options(extra_options or {}, options)
        if context_size is not None:
            options["num_ctx"] = context_size
        _apply_spare_gpu(options, spare_gpu)

        payload: dict[str, Any] = {"model": model, "messages": []}
        effective_keep_alive = (
            None if _reuses(spare_gpu) else self._resolve_keep_alive(keep_alive)
        )
        if effective_keep_alive is not None:
            payload["keep_alive"] = effective_keep_alive
        if options:
            payload["options"] = options

        effective_timeout = self._resolve_timeout(timeout)
        try:
            self._post_loading("/api/chat", payload, effective_timeout, spare_gpu)
        except NonRetryableHttpError as exc:
            if exc.code != 400 or _NO_CHAT_MARKER not in exc.detail:
                raise
            _log.debug("Ollama: '%s' has no chat, loading it via /api/embed", model)
            self._post_loading(
                "/api/embed",
                self._embed_load_payload(
                    model, effective_keep_alive, context_size, extra_options, spare_gpu
                ),
                effective_timeout,
                spare_gpu,
            )

    @staticmethod
    def _embed_load_payload(
        model: str,
        keep_alive: str | int | None,
        context_size: int | None,
        extra_options: dict | None,
        spare_gpu: GpuPlan | None = None,
    ) -> dict[str, Any]:
        """The ``/api/embed`` request that loads a model and embeds nothing."""
        options: dict[str, Any] = {}
        _fold_options(extra_options or {}, options)
        if context_size is not None:
            options["num_ctx"] = context_size
        _apply_spare_gpu(options, spare_gpu)
        payload: dict[str, Any] = {"model": model, "input": []}
        if keep_alive is not None:
            payload["keep_alive"] = keep_alive
        if options:
            payload["options"] = options
        return payload

    def warm_up(
        self,
        model: str,
        file_paths: str | list[str] | None = None,
        *,
        keep_alive: str | int | None = None,
        timeout: int | None = None,
        spare_gpu: GpuPlan | None = None,
    ) -> bool:
        """Load the model into memory via Ollama's own warm-up request.

        Delegates to ``preload_model()``, which posts an empty message list to
        ``/api/chat``: Ollama's official way to allocate a model without
        generating anything.

        Args:
            model: Model identifier to load.
            file_paths: Ignored. Ollama inlines attachments into the request
                and keeps no remote file store to populate.
            keep_alive: How long the model should stay resident. Defaults to the
                value registered via ``configure_provider()``, so a warm-up and
                the calls that follow it agree on the residency.
            timeout: Seconds to wait for the load. Defaults to the timeout
                registered for this provider.
            spare_gpu: The plan ``client.warm_up()`` built for
                ``spare_gpu=True``, or None.

        Returns:
            Always True: loading the model is always real work.
        """
        effective_keep_alive = self._resolve_keep_alive(keep_alive)
        _log.debug(
            "Ollama warm-up: model=%s keep_alive=%s timeout=%ss",
            model, effective_keep_alive, self._resolve_timeout(timeout),
        )
        self.preload_model(model, effective_keep_alive, timeout=timeout, spare_gpu=spare_gpu)
        return True

    def unload_model(self, model: str, *, timeout: int | None = None) -> None:
        """Release the model from memory, freeing its VRAM.

        Sends the request Ollama documents for this, and the same one ``ollama
        stop`` sends: an empty chat with ``keep_alive`` set to zero, which
        expires the model's idle timer immediately.

        Args:
            model: Model identifier to release.
            timeout: Seconds to wait. Defaults to 30 rather than to the
                provider's configured timeout, which is usually minutes: this
                request queues behind any generation already in flight, and a
                failure to free VRAM must not stall the caller for that long.
        """
        _log.debug("Ollama unload: model=%s", model)
        payload: dict[str, Any] = {
            "model": model,
            "messages": [],
            "keep_alive": 0,
        }
        self._post(
            "/api/chat",
            payload,
            timeout if timeout is not None else _UNLOAD_TIMEOUT,
        )
        # The instance is gone: whatever loads it next is not ours to restore.
        _LOAD_OPTIONS.pop((self.base_url, _model_key(model)), None)

    def embed(self, request: EmbeddingRequest) -> list[list[float]]:
        """Embed text, a batch of texts, or one input with media, via /api/embed.

        The embedding model is subject to the same residency policy as a chat
        model, so that a ``keep_alive`` registered via ``configure_provider()``
        governs both and ``cleanup()`` can release either.

        Media travel as an input object, ``{"text", "image", "audio"}`` with the
        files in base64, which Ollama embeds into one vector. Each key holds one
        file, so a second image or a second recording is refused rather than
        silently dropped. Whether the model can read the medium is up to the
        tag: a model without the encoder answers with an error of its own.

        The call-time ``extra_options`` that are model options (``num_gpu``,
        ``num_thread``, ``context_size`` as ``num_ctx``) travel in the request's
        ``options``; the configured ones do not, because a provider
        configuration is written for the chat model, as on the
        OpenAI-compatible adapters. The body fields ``keep_alive``,
        ``truncate`` and ``dimensions`` are read from both layers.

        Args:
            request: The embedding request.

        Returns:
            One vector per input.

        Raises:
            UnsupportedFileError: If a file is neither text nor image or audio,
                or a second file of the same class is attached.
            ContextLengthError: If an input is longer than the context, or
                than the batch (``num_batch``), and ``truncate`` is False.
                Ollama does not say which one.
            EmptyResponseError: If the server returns no vector for an input.
        """
        opts = self._merge_options(request)

        if request.file_path:
            text, native = self._partition_attachments(
                request.file_path, request.inputs[0], self.SUPPORTED_EMBEDDING_FILE_TYPES
            )
            item: dict[str, str] = {"text": text} if text else {}
            for fp, ft in native:
                if ft in item:
                    raise UnsupportedFileError(
                        f"Ollama's /api/embed takes one {ft} per input: '{fp}' "
                        "would be a second one. Embed it separately."
                    )
                item[ft] = encode_file_base64(fp)
            inputs: Any = [item]
        elif len(request.inputs) == 1:
            inputs = request.inputs[0]
        else:
            inputs = list(request.inputs)

        payload: dict[str, Any] = {"model": request.model, "input": inputs}
        keep_alive = opts.get("keep_alive")
        if keep_alive is not None and not _reuses(request.spare_gpu):
            payload["keep_alive"] = keep_alive
        options: dict[str, Any] = {}
        _fold_options(request.extra_options or {}, options)
        _apply_spare_gpu(options, request.spare_gpu)
        if options:
            payload["options"] = options
        payload.update(_request_fields(opts, _EMBED_FIELDS))
        call_options = {k for k in request.extra_options or {} if _is_model_option(k)}
        self._report_dropped_options(
            set(opts) - _EMBED_FIELDS - {"keep_alive"} - call_options,
            "not an /api/embed field, and configured model options are written "
            "for chat: pass them per call",
        )
        if request.dimensions is not None:
            payload["dimensions"] = request.dimensions

        try:
            resp = self._post_loading("/api/embed", payload, request.timeout, request.spare_gpu)
        except NonRetryableHttpError as exc:
            # 400 from the handler, measured against num_ctx; 413 from the
            # runner, for an input that fits the context but not num_batch.
            if exc.code in (400, 413) and _CONTEXT_LENGTH_MARKER in exc.detail:
                first = request.first_index
                raise ContextLengthError.from_http_error(
                    exc, range(first, first + len(request.inputs))
                ) from exc
            raise
        vectors = [[float(x) for x in v] for v in resp.get("embeddings") or []]
        return self._check_vector_count(vectors, request)
