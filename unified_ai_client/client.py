from __future__ import annotations

import logging
import time
from dataclasses import replace
from typing import Any

from unified_ai_client.exceptions import UnsupportedOperationError
from unified_ai_client.models import (
    DEFAULT_TIMEOUT,
    MAX_TOP_LOGPROBS,
    AiRequest,
    AiResponse,
    EmbeddingRequest,
    GpuPlan,
    ModelInfo,
    ToolDefinition,
    ToolResult,
)
from unified_ai_client.registry import (
    _record_loaded,
    _register_cleanup,
    configure_provider,
    get_provider,
)

_log = logging.getLogger("unified_ai_client.client")


def call_ai(
    provider: str,
    model: str,
    prompt: str,
    *,
    system_prompt: str | None = None,
    messages: list[dict] | None = None,
    file_path: str | list[str] | None = None,
    temperature: float | None = None,
    thinking: bool | str = "default",
    format_json: bool = False,
    timeout: int | None = None,
    max_retries: int = 3,
    retry_base_delay: float = 5.0,
    top_k: int | None = None,
    top_p: float | None = None,
    max_tokens: int | None = None,
    sleep_time: int | None = None,
    extra_options: dict | None = None,
    tools: list[ToolDefinition] | None = None,
    tool_results: list[ToolResult] | None = None,
    logprobs: int | None = None,
    web_search: bool = False,
    code_execution: bool = False,
    tool_choice: str = "auto",
    spare_gpu: bool = False,
) -> AiResponse:
    """Main routing function for all unified AI text generation requests.

    Args:
        provider: Provider name (``'ollama'``, ``'google'``, ``'anthropic'``,
            ``'openai'``, ``'mistral'``, ``'cohere'``, ``'meta'``, ``'groq'``,
            ``'xai'``, ``'lmstudio'``, ``'llamacpp'``, or ``'script'``).
        model: Model identifier. For ``'script'`` provider, this is the script
            file path.
        prompt: User prompt text.
        system_prompt: Optional system instructions.
        messages: Optional chat history as a list of role/content dicts.
            Each dict may include an optional ``'files'`` key with a list of
            file paths to attach to that message.
        file_path: Optional local file path or list of paths for multimodal
            input. Supports images, audio, text files, and PDFs. The provider
            handles all encoding and upload internally.
        temperature: Sampling temperature. ``None`` falls back to the value
            registered through ``configure_provider()``, and when there is none
            sends nothing, leaving the provider's own default in place.
        thinking: Enable extended reasoning/thinking mode (``True``/``False``)
            or use the provider's default behavior (``"default"``).
        format_json: Force JSON-formatted response.
        timeout: Maximum seconds to wait for a response. Defaults to the
            timeout registered for the provider via ``configure_provider()``,
            or 300 seconds when none was registered. Applies per attempt, so a
            call that keeps timing out costs roughly
            ``(max_retries + 1) x timeout`` plus the backoff.
        max_retries: Number of retry attempts on failure.
        retry_base_delay: Initial exponential backoff delay in seconds.
        top_k: Sampling parameter top_k. ``None`` sends nothing and leaves the
            provider's own default in place, which is the only portable
            answer: OpenAI's Chat Completions API rejects ``top_k`` as an
            unknown argument, while Ollama and Anthropic accept it.
        top_p: Sampling parameter top_p. ``None`` leaves the provider's own
            default in place.
        max_tokens: Limit on the number of generated tokens. ``None`` leaves
            the provider's own default in place, except on ``anthropic``,
            whose API requires the field and therefore gets 8192.
        sleep_time: Rate limit delay in seconds before calling the API.
            Overrides the value set via ``configure_provider()`` for this call.
        extra_options: Optional dict of provider-specific options merged into
            the API payload at call time. Call-time values override any
            provider-level defaults registered via ``configure_provider()``
            for the same key. Examples: ``{'repeat_penalty': 1.2}`` for
            Ollama, ``{'disable_safety': True}`` for Google.
        tools: Optional list of ``ToolDefinition`` objects describing functions
            the model may call. When provided, the model may respond with
            ``AiResponse.tool_calls`` instead of (or in addition to) text.
        tool_results: Optional list of ``ToolResult`` objects containing the
            outputs of previously requested tool calls. Pass these on the
            follow-up call after executing the tools requested by the model.
        logprobs: ``None`` (the default) asks for no log probabilities. ``0``
            asks for the log probability of each generated token, and ``N`` up
            to 20 adds the ``N`` most likely alternatives at each position.
            They come back in ``AiResponse.logprobs``.
        web_search: ``True`` lets the model search the web through the
            provider's own search tool and ground its answer on the results.
            The searches and sources come back in ``AiResponse.grounding``.
            Searches are billed by the provider on top of tokens.
        code_execution: ``True`` lets the model write code and run it in the
            provider's own sandbox, within this same call. The code, its
            output and any files it produced come back in
            ``AiResponse.code_execution``. Nothing runs on this machine.
        tool_choice: ``"auto"`` (the default) lets the model decide whether
            to call one of ``tools``. ``"none"`` forbids tool calls while the
            history keeps its earlier calls and results, for a final text-only
            answer at the end of a tool loop. Where the provider has no such
            control, the definitions are left out of the request instead. With
            no ``tools`` it changes nothing.
        spare_gpu: ``True`` leaves the local GPU to the models already on it,
            for a tool whose caller may be a model on the same GPU. A model
            already in memory is used where it is, with its own load options
            and residency; one that is not is loaded on the CPU when another
            model holds GPU memory, normally otherwise. Decided again before
            each attempt. A cloud provider honours it by doing nothing.

    Returns:
        ``AiResponse`` dataclass containing response text, token metrics,
        optional reasoning text, and any tool calls requested by the model.

    Raises:
        ValueError: If ``logprobs`` is not an integer from 0 to 20,
            ``web_search``, ``code_execution`` or ``spare_gpu`` is not a bool,
            ``tool_choice`` is neither ``"auto"`` nor ``"none"``, or
            ``tool_choice="none"`` is combined with ``web_search=True`` or
            ``code_execution=True``.
        UnsupportedOperationError: If ``logprobs``, ``web_search``,
            ``code_execution`` or ``spare_gpu`` is set and the provider cannot
            honour it. Raised before anything is sent.
    """
    _register_cleanup()

    _log.info(
        "call_ai start: provider=%s model=%s prompt_chars=%d thinking=%s tools=%d",
        provider, model, len(prompt), thinking, len(tools or []),
    )

    prov = get_provider(provider)
    _check_logprobs(prov, logprobs)
    _check_web_search(prov, web_search)
    _check_code_execution(prov, code_execution)
    _check_tool_choice(tool_choice, web_search, code_execution)
    _check_spare_gpu(prov, spare_gpu)
    if tool_choice == "none" and tools and not getattr(prov, "TOOL_CHOICE_FIELD", False):
        # Nothing to forbid on the wire, so nothing to call: the definitions
        # are the one thing the model needs to make a call at all.
        _log.debug(
            "call_ai: tool_choice='none' on provider %s, which has no such "
            "control; leaving the %d tool definition(s) out of the request.",
            provider, len(tools),
        )
        tools = None
    # Recorded before the call, not after: a model that loaded and then timed
    # out is resident all the same, and still has to be released at exit.
    # Under spare_gpu each attempt records it, and only when it loads it.
    if not spare_gpu:
        _record_loaded(provider, prov, model)

    _rate_limit(prov, sleep_time)
    effective_timeout = _resolve_timeout(prov, timeout)

    request = AiRequest(
        provider=provider,
        model=model,
        prompt=prompt,
        system_prompt=system_prompt,
        messages=messages,
        file_path=file_path,
        temperature=temperature,
        thinking=thinking,
        format_json=format_json,
        timeout=effective_timeout,
        top_k=top_k,
        top_p=top_p,
        max_tokens=max_tokens,
        sleep_time=sleep_time,
        extra_options=extra_options,
        tools=tools,
        tool_results=tool_results,
        logprobs=logprobs,
        web_search=web_search,
        code_execution=code_execution,
        tool_choice=tool_choice,
    )

    if file_path and tool_results:
        # With tool_results the user turn is already in messages, so no adapter
        # attaches file_path to this request; this is the caller's one signal.
        _log.warning(
            "call_ai: file_path was given alongside tool_results and will "
            "not be attached to this request; attachments are only sent on "
            "a fresh turn."
        )

    sparer = _GpuSparer(prov.call, prov, provider, model) if spare_gpu else None
    response, elapsed = _invoke(
        sparer or prov.call, request, provider, model, max_retries, retry_base_delay
    )
    # An adapter that learned the outcome itself (a script reporting it) wins.
    if sparer is not None and response.spare_gpu is None and sparer.plan is not None:
        response.spare_gpu = sparer.plan.action
    _log.info(
        "call_ai success: provider=%s model=%s elapsed=%.2fs input_tokens=%d output_tokens=%d",
        provider, model, elapsed, response.input_tokens, response.output_tokens,
    )
    return response


def _check_logprobs(prov: Any, logprobs: int | None) -> None:
    """Refuse a ``logprobs`` request that cannot be honoured, before sending it.

    A bool is refused too: ``True`` is the integer 1 and would silently ask for
    one alternative per token.

    Raises:
        ValueError: If ``logprobs`` is not an integer from 0 to 20.
        UnsupportedOperationError: If the provider offers no log probabilities.
    """
    if logprobs is None:
        return
    if isinstance(logprobs, bool) or not isinstance(logprobs, int) \
            or not 0 <= logprobs <= MAX_TOP_LOGPROBS:
        raise ValueError(
            f"logprobs takes an integer from 0 to {MAX_TOP_LOGPROBS}, the number of "
            f"alternatives per token (0 for none), not {logprobs!r}."
        )
    if not getattr(prov, "SUPPORTS_LOGPROBS", False):
        raise UnsupportedOperationError(
            f"Provider '{prov.provider_name}' returns no token log probabilities. "
            "Leave logprobs unset, or use a provider that offers them."
        )


def _check_web_search(prov: Any, web_search: bool) -> None:
    """Refuse a ``web_search`` request that cannot be honoured, before sending it.

    Without a search tool the model would still answer, from its training data
    alone, and nothing in the response would say the search never happened.

    Raises:
        ValueError: If ``web_search`` is not a bool.
        UnsupportedOperationError: If the provider has no web search tool this
            library can reach.
    """
    if not isinstance(web_search, bool):
        raise ValueError(f"web_search takes True or False, not {web_search!r}.")
    if web_search and not getattr(prov, "SUPPORTS_WEB_SEARCH", False):
        raise UnsupportedOperationError(
            f"Provider '{prov.provider_name}' offers no web search this library "
            "can reach. Leave web_search unset, or use a provider that has one."
        )


def _check_code_execution(prov: Any, code_execution: bool) -> None:
    """Refuse a ``code_execution`` request that cannot be honoured, before sending it.

    Without a sandbox the model would still answer, working the result out in
    its head, and nothing in the response would say that no code ever ran.

    Raises:
        ValueError: If ``code_execution`` is not a bool.
        UnsupportedOperationError: If the provider runs no code this library
            can reach.
    """
    if not isinstance(code_execution, bool):
        raise ValueError(f"code_execution takes True or False, not {code_execution!r}.")
    if code_execution and not getattr(prov, "SUPPORTS_CODE_EXECUTION", False):
        raise UnsupportedOperationError(
            f"Provider '{prov.provider_name}' offers no code execution this library "
            "can reach. Leave code_execution unset, or use a provider that has one."
        )


_TOOL_CHOICES: tuple[str, ...] = ("auto", "none")
"""The ``tool_choice`` values every provider can honour.

Forcing a call (``"required"``, or one named tool) is left out: Claude Opus 5.5,
Sonnet 5.5 and Fable answer it with a 400, Meta's API takes ``"auto"`` only, and
Mistral spells it ``"any"``.
"""


def _check_tool_choice(
    tool_choice: str, web_search: bool, code_execution: bool = False
) -> None:
    """Refuse a ``tool_choice`` that cannot be honoured, before sending it.

    ``"none"`` beside ``web_search=True`` or ``code_execution=True`` is refused
    on every provider, because on Anthropic the same switch also blocks the
    server's own tools: the search or the code would silently never run, which
    is what those two levers refuse everywhere else.

    Raises:
        ValueError: If ``tool_choice`` is neither ``"auto"`` nor ``"none"``,
            or is ``"none"`` with ``web_search=True`` or
            ``code_execution=True``.
    """
    if not isinstance(tool_choice, str) or tool_choice not in _TOOL_CHOICES:
        raise ValueError(
            f"tool_choice takes 'auto' or 'none', not {tool_choice!r}. Forcing a "
            "tool call is not offered, since several providers refuse it."
        )
    for name, enabled in (("web_search", web_search), ("code_execution", code_execution)):
        if tool_choice == "none" and enabled:
            raise ValueError(
                f"tool_choice='none' cannot be combined with {name}=True: on some "
                "providers it also blocks the provider's own tools. Drop one of "
                "the two."
            )


def _check_spare_gpu(prov: Any, spare_gpu: bool) -> None:
    """Refuse a ``spare_gpu`` request that cannot be honoured, before sending it.

    A cloud provider honours it by construction: it loads nothing on this
    machine. A local one must declare ``SUPPORTS_SPARE_GPU``; without it the
    model could land on the GPU and evict the caller's, the very thing the
    flag was asked to prevent.

    Raises:
        ValueError: If ``spare_gpu`` is not a bool.
        UnsupportedOperationError: If the provider runs models locally and
            cannot steer where they load.
    """
    if not isinstance(spare_gpu, bool):
        raise ValueError(f"spare_gpu takes True or False, not {spare_gpu!r}.")
    if spare_gpu and not getattr(prov, "REMOTE", False) \
            and not getattr(prov, "SUPPORTS_SPARE_GPU", False):
        raise UnsupportedOperationError(
            f"Provider '{prov.provider_name}' cannot steer where a model loads, so "
            "spare_gpu cannot keep it off the GPU. Leave spare_gpu unset, or use "
            "a provider that honours it."
        )


class _GpuSparer:
    """Wraps a provider method so that each attempt plans ``spare_gpu`` afresh.

    Planned per attempt rather than once, because a retry may come seconds
    later and find another state. The model is recorded for release at exit
    only when the plan does not reuse it: a resident instance reused here
    belongs to whoever loaded it, and unloading it at this process's exit would
    evict precisely the model the flag exists to spare.

    Attributes:
        plan: The plan of the latest attempt, the one that answered once
            ``_invoke()`` returns; what ``AiResponse.spare_gpu`` reports.
    """

    def __init__(self, send: Any, prov: Any, provider: str, model: str) -> None:
        """Remember what each attempt needs.

        Args:
            send: The bound provider method, ``call`` or ``embed``.
            prov: The resolved provider.
            provider: Registry name, for the loaded-model record.
            model: The model the request is for.
        """
        self._send = send
        self._prov = prov
        self._provider = provider
        self._model = model
        self.plan: GpuPlan | None = None

    def __call__(self, request: Any) -> Any:
        """Plan, record unless reusing, and send one attempt."""
        self.plan = self._prov._plan_spare_gpu(self._model)
        if self.plan.action != "reuse":
            _record_loaded(self._provider, self._prov, self._model)
        return self._send(replace(request, spare_gpu=self.plan))


def _spare_gpu_kwargs(
    prov: Any, provider: str, model: str, spare_gpu: bool, caller: str
) -> dict[str, Any] | None:
    """The ``spare_gpu`` keyword for a provider's load hook, planned now.

    Shared by ``preload_model()`` and ``warm_up()``, which send one request
    without retries and so plan once.

    Args:
        prov: The resolved provider.
        provider: Registry name, for the log.
        model: The model to load.
        spare_gpu: What the caller asked for.
        caller: The public function, for the log.

    Returns:
        ``{}`` when there is nothing to add, ``{"spare_gpu": plan}`` for an
        adapter that takes the plan, or ``None`` when the model is already
        resident and nothing must be sent or recorded.
    """
    if not spare_gpu:
        return {}
    plan = prov._plan_spare_gpu(model)
    if plan.action == "reuse":
        _log.info(
            "%s('%s', '%s'): already resident, left as it is (spare_gpu)",
            caller, provider, model,
        )
        return None
    return {"spare_gpu": plan} if getattr(prov, "SUPPORTS_SPARE_GPU", False) else {}


def _rate_limit(prov: Any, sleep_time: int | None) -> None:
    """Sleep once before a request, for rate limiting.

    The one place rate limiting lives: called by every entry point that sends a
    request, once and before the retry loop, so retries do not multiply it, and
    never by a provider.

    Args:
        prov: The resolved provider, whose configured ``sleep_time`` applies
            when the call gives none.
        sleep_time: The call's own value, or None.
    """
    effective = sleep_time
    if effective is None:
        effective = getattr(getattr(prov, "config", None), "sleep_time", 0)
    if effective > 0:
        time.sleep(effective)


def _resolve_timeout(prov: Any, timeout: int | None) -> int:
    """Resolve a call's deadline against the provider's configuration.

    Done here rather than in each adapter: every provider reads the request's
    timeout directly, so a None arriving there would be one fallback per
    adapter to get right.

    Args:
        prov: The resolved provider.
        timeout: The call's own value, or None.

    Returns:
        Seconds to wait.
    """
    if timeout is not None:
        return timeout
    return getattr(getattr(prov, "config", None), "timeout", DEFAULT_TIMEOUT)


def _invoke(
    fn: Any,
    request: Any,
    provider: str,
    model: str,
    max_retries: int,
    retry_base_delay: float,
) -> tuple[Any, float]:
    """Run a provider method through the retry wrapper and time it.

    Args:
        fn: The bound provider method, ``call`` or ``embed``.
        request: Its single argument.
        provider: Provider name, for the retry log label.
        model: Model name, for the retry log label.
        max_retries: Retry attempts after the first.
        retry_base_delay: Initial backoff in seconds.

    Returns:
        ``(result, elapsed_seconds)``.
    """
    from unified_ai_client.retry import with_retry

    start = time.perf_counter()
    result = with_retry(
        fn,
        request,
        max_retries=max_retries,
        base_delay=retry_base_delay,
        label=f"{provider}/{model}",
    )
    return result, time.perf_counter() - start


def preload_model(
    provider: str,
    model: str,
    keep_alive: str | int | None = None,
    context_size: int | None = None,
    extra_options: dict | None = None,
    *,
    spare_gpu: bool = False,
) -> None:
    """Pre-load a model into resident memory and register its settings.

    For Ollama, sends a warm-up request that allocates the model in GPU/CPU
    memory with the specified options (e.g. ``context_size`` → ``num_ctx``).
    This avoids a VRAM reallocation on the first ``call_ai()`` call.

    When ``context_size`` or ``extra_options`` are provided, they are
    registered via ``configure_provider()`` so that all subsequent
    ``call_ai()`` calls for this provider automatically use the same settings
    without needing to pass them again per-call.

    ``extra_options`` is merged with any ``extra_options`` previously
    registered via ``configure_provider()``.

    For providers that do not support preloading (Google, Anthropic, OpenAI,
    etc.) this function is a no-op for the warm-up part, but still registers
    any provided settings via ``configure_provider()``.

    Args:
        provider: Provider name (e.g. ``'ollama'``).
        model: Model identifier.
        keep_alive: How long to keep the model loaded. A number is seconds,
            ``0`` unloads it once idle and ``-1`` keeps it resident
            indefinitely; a string is a Go duration such as ``'15m'`` or
            ``'1h'``. Honoured by ``ollama`` and ``script``, ignored by every
            other provider. Note the timer is an idle countdown that starts
            when a request *finishes*, not a budget for the request: a model
            serving a call is never evicted mid-wait.

            ``None`` falls back to the ``keep_alive`` registered via
            ``configure_provider()``, the same value every later ``call_ai()``
            sends, and when there is none leaves the server's own default in
            place. Unlike ``context_size`` and ``extra_options``, an explicit
            value here is not persisted via ``configure_provider()``, because
            it is a property of the request rather than of the provider.
        context_size: Context window size in tokens. Ollama maps this to
            ``num_ctx`` in the API payload. If provided, registered via
            ``configure_provider()`` so it persists across all ``call_ai()``
            calls. Passing ``context_size`` here instead of in each
            ``call_ai()`` call prevents Ollama from reloading the model with
            a different context window mid-session.
        extra_options: Optional dict of additional provider-specific settings
            (e.g. ``{'repeat_penalty': 1.2}``). Merged with any
            previously registered settings and persisted via
            ``configure_provider()``.
        spare_gpu: ``True`` leaves the local GPU to the models already on
            it, as in ``call_ai()``. A model already in memory is left exactly
            as it is and nothing is sent; one that is not is loaded on the CPU
            when another model holds GPU memory.

    Raises:
        ValueError: If ``spare_gpu`` is not a bool.
        UnsupportedOperationError: If ``spare_gpu`` is set and the provider
            cannot honour it. Raised before anything is registered or sent.
    """
    _log.info(
        "preload_model('%s', '%s'): keep_alive=%s context_size=%s spare_gpu=%s",
        provider, model, keep_alive, context_size, spare_gpu,
    )
    _check_spare_gpu(get_provider(provider), spare_gpu)

    if context_size is not None or extra_options:
        config_kwargs: dict[str, Any] = {}
        if context_size is not None:
            config_kwargs["context_size"] = context_size
        if extra_options:
            config_kwargs.update(extra_options)
        configure_provider(provider, **config_kwargs)

    prov = get_provider(provider)
    sparing = _spare_gpu_kwargs(prov, provider, model, spare_gpu, "preload_model")
    if sparing is None:
        return
    prov.preload_model(
        model, keep_alive, context_size=context_size, extra_options=extra_options, **sparing
    )
    _record_loaded(provider, prov, model)


def warm_up(
    provider: str,
    model: str,
    file_paths: str | list[str] | None = None,
    *,
    keep_alive: str | int | None = None,
    timeout: int | None = None,
    spare_gpu: bool = False,
) -> bool:
    """Pay a provider's one-off costs before the first real call.

    Without this, the setup costs a provider charges once per process (SDK
    import, client construction, DNS + TCP + TLS handshake, model load, remote
    file upload) all land on whichever ``call_ai()`` happens to run first. That
    request then looks slow purely because it went first, which matters when
    the timings are being measured and compared.

    What each provider actually does:

    +-------------------------+------------------------------------------------+
    | ``google``              | Builds the client, issues a free metadata GET, |
    |                         | and uploads ``file_paths`` into the same cache |
    |                         | ``call_ai()`` reads and ``cleanup()`` clears.  |
    | ``ollama``              | Loads the model via Ollama's own warm-up call. |
    | ``lmstudio``,           | Sends a one-token completion, because these    |
    | ``llamacpp``            | servers load the model on first inference.     |
    | ``openai``, ``mistral``,| Free ``GET /v1/models``: opens the connection  |
    | ``cohere``, ``meta``,   | and validates the key without consuming        |
    | ``groq``, ``xai``       | tokens.                                        |
    | ``anthropic``           | Free ``GET /v1/models``, and uploads           |
    |                         | ``file_paths`` to the Files API, into the same |
    |                         | cache ``call_ai()`` reads.                     |
    | ``script``              | Sends ``mode: "warm_up"``; scripts that do not |
    |                         | implement it simply report nothing to do.      |
    +-------------------------+------------------------------------------------+

    No provider consumes generation tokens here. The one caveat is
    ``lmstudio`` / ``llamacpp``, where the warm-up is a real (if tiny)
    inference request: free against a local server, billable if those providers
    have been pointed at a paid remote endpoint.

    This function never raises. A failed warm-up is a missed optimisation, not
    an error: the ``call_ai()`` that follows has its own retries and will
    report the real failure. Call ``get_provider(...).warm_up(...)`` directly
    if you want the exception instead.

    Args:
        provider: Provider name (e.g. ``'google'``, ``'ollama'``).
        model: Model identifier to warm up.
        file_paths: Optional path or list of paths to pre-upload. Only used by
            providers that keep a remote file store (``google``,
            ``anthropic``) and by scripts that choose to act on it.
        keep_alive: How long the model should stay resident once loaded, for
            the providers that have a residency concept (``ollama``,
            ``script``). Defaults to whatever was registered via
            ``configure_provider()``, so a warm-up and the calls that follow it
            agree. See ``preload_model()`` for the accepted values.
        timeout: Seconds to wait for the warm-up. Defaults to the timeout
            registered for the provider. Useful when a cold model takes longer
            to load than a normal request takes to answer.
        spare_gpu: ``True`` leaves the local GPU to the models already on
            it, as in ``call_ai()``. A model already in memory is left exactly
            as it is and nothing is sent; one that is not is loaded on the CPU
            when another model holds GPU memory. A value the provider cannot
            honour is logged and the warm-up skipped, like any other failure.

    Returns:
        True if something was actually warmed up, or under ``spare_gpu`` the
        model was already resident; False if this provider had nothing to do
        or the warm-up failed.
    """
    # Registered here too: a process that only ever calls warm_up() would
    # otherwise leave files uploaded to Google or Anthropic behind on exit.
    _register_cleanup()

    try:
        prov = get_provider(provider)
        _check_spare_gpu(prov, spare_gpu)
        sparing = _spare_gpu_kwargs(prov, provider, model, spare_gpu, "warm_up")
        if sparing is None:
            # Ready, and not ours to release at exit: nothing is recorded.
            return True
        result = prov.warm_up(
            model, file_paths, keep_alive=keep_alive, timeout=timeout, **sparing
        )
    except Exception as exc:
        _log.warning("Warm-up failed for provider '%s' (%s): %s", provider, model, exc)
        return False
    if result:
        _record_loaded(provider, prov, model)
        _log.info("Warm-up completed for provider '%s' model '%s'", provider, model)
    return result


def list_models(provider: str, *, timeout: int | None = None) -> list[ModelInfo]:
    """List the models a provider offers, with the capabilities it reports.

    Queries the provider live. A capability the provider does not report is
    ``None`` on the returned ``ModelInfo``, meaning "unknown", never ``False``.
    Errors are not swallowed: an empty list would be indistinguishable from an
    account with no models.

    Args:
        provider: Provider name.
        timeout: Seconds to wait per request. ``None`` uses the provider's
            configured timeout.

    Returns:
        One ``ModelInfo`` per model.

    Raises:
        ValueError: If the provider is unknown, or needs a key that is missing.
        NotImplementedError: If the provider cannot enumerate models
            (``script``).
    """
    return get_provider(provider).list_models(timeout=timeout)


def get_embedding(
    provider: str,
    model: str,
    text: str = "",
    *,
    file_path: str | list[str] | None = None,
    dimensions: int | None = None,
    timeout: int | None = None,
    max_retries: int = 3,
    retry_base_delay: float = 5.0,
    sleep_time: int | None = None,
    extra_options: dict | None = None,
    spare_gpu: bool = False,
) -> list[float]:
    """Generate one embedding vector for a text, files, or both.

    Goes through the same machinery as ``call_ai()``: the rate-limit sleep,
    the timeout resolved against ``configure_provider()``, and the retry
    wrapper, which re-raises a deterministic failure at once.

    Args:
        provider: Provider name.
        model: Embedding model name, or the script path for ``'script'``.
        text: Input text to embed. May be empty when files are given. Models
            trained with task prefixes (EmbeddingGemma's
            ``"task: search result | query: "``) expect them here, written by
            the caller.
        file_path: Local file path(s) to embed together with ``text`` into one
            vector, on providers that embed media (see ``docs/api.md``). Text
            files are inlined into the input.
        dimensions: Requested vector size, for models trained to be truncated
            (Matryoshka). ``None`` keeps the model's own size. Refused on a
            provider with no way to request it.
        timeout: Seconds to wait. Defaults to the provider's configured timeout.
        max_retries: Retry attempts on transient failure.
        retry_base_delay: Initial exponential backoff delay in seconds.
        sleep_time: Rate limit delay in seconds before the request. Overrides
            the configured value for this call.
        extra_options: Provider-specific options for this call. On Ollama,
            model options such as ``num_gpu`` go into the request's
            ``options``, and ``keep_alive`` and ``truncate`` into its body.
        spare_gpu: ``True`` leaves the local GPU to the models already on
            it, as in ``call_ai()``.

    Returns:
        The embedding vector.

    Raises:
        ValueError: If ``spare_gpu`` is not a bool.
        UnsupportedOperationError: If the provider serves no embeddings, or
            cannot honour ``dimensions`` or ``spare_gpu``.
        UnsupportedFileError: If a file cannot be embedded by this provider.
        ContextLengthError: If the input is longer than the model's context
            and truncation is off.
        EmptyResponseError: If the provider returned no vector.
    """
    from unified_ai_client.file_utils import normalize_file_paths

    files = normalize_file_paths(file_path)
    return _embed(
        provider, model, [text], files or None, dimensions, timeout,
        max_retries, retry_base_delay, sleep_time, extra_options, None, spare_gpu,
    )[0]


def get_embeddings(
    provider: str,
    model: str,
    texts: list[str],
    *,
    dimensions: int | None = None,
    timeout: int | None = None,
    max_retries: int = 3,
    retry_base_delay: float = 5.0,
    sleep_time: int | None = None,
    extra_options: dict | None = None,
    batch_size: int | None = None,
    spare_gpu: bool = False,
) -> list[list[float]]:
    """Generate one embedding vector per text, in a single request where possible.

    The batch counterpart of ``get_embedding()``, for text only. A provider
    whose endpoint takes a list sends one request per batch; ``script`` runs
    the script once per text, its protocol carrying a single input.

    Args:
        provider: Provider name.
        model: Embedding model name, or the script path for ``'script'``.
        texts: The texts to embed.
        dimensions: Requested vector size, as in ``get_embedding()``.
        timeout: Seconds to wait for each request. Defaults to the provider's
            configured timeout.
        max_retries: Retry attempts on transient failure, per request.
        retry_base_delay: Initial exponential backoff delay in seconds.
        sleep_time: Rate limit delay in seconds before each request.
        extra_options: Provider-specific options for this call, as in
            ``get_embedding()``.
        batch_size: Most texts per request. ``None`` sends them all in one.
            Each batch is its own request, retried on its own, so a transient
            failure does not resend the batches already embedded.
        spare_gpu: ``True`` leaves the local GPU to the models already on
            it, as in ``call_ai()``, planned again before each request.

    Returns:
        One vector per text, in the same order.

    Raises:
        ValueError: If ``batch_size`` is not a positive integer or None, or
            ``spare_gpu`` is not a bool.
        UnsupportedOperationError: If the provider serves no embeddings, or
            cannot honour ``dimensions`` or ``spare_gpu``.
        ContextLengthError: If a text is longer than the model's context and
            truncation is off. Its ``indices`` are the positions in ``texts``
            of the batch that failed.
        EmptyResponseError: If the provider returned fewer vectors than texts.
    """
    _check_batch_size(batch_size)
    if not texts:
        return []
    return _embed(
        provider, model, list(texts), None, dimensions, timeout,
        max_retries, retry_base_delay, sleep_time, extra_options, batch_size,
        spare_gpu,
    )


def _check_batch_size(batch_size: Any) -> None:
    """Refuse a ``batch_size`` that cannot split a list, before anything is sent.

    ``True`` is refused although it is the integer 1, as in
    ``_check_logprobs()``: it is a flag passed by mistake, not a size.

    Raises:
        ValueError: If the value is neither None nor a positive integer.
    """
    if batch_size is None:
        return
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError(
            f"batch_size must be a positive integer or None, got {batch_size!r}."
        )


def _embed(
    provider: str,
    model: str,
    inputs: list[str],
    files: list[str] | None,
    dimensions: int | None,
    timeout: int | None,
    max_retries: int,
    retry_base_delay: float,
    sleep_time: int | None,
    extra_options: dict | None,
    batch_size: int | None,
    spare_gpu: bool = False,
) -> list[list[float]]:
    """The body shared by get_embedding() and get_embeddings().

    Splits ``inputs`` into consecutive batches of ``batch_size``, one request
    each, all of it when None. Each request carries the position of its first
    input, so a ``ContextLengthError`` names positions in ``inputs``.

    Returns:
        One vector per input.
    """
    # An embedding model occupies VRAM exactly like a chat model does, so it is
    # registered for release the same way, and cleanup() has to be armed for it.
    _register_cleanup()

    size = batch_size or len(inputs)
    _log.info(
        "get_embedding start: provider=%s model=%s inputs=%d batches=%d files=%d",
        provider, model, len(inputs), -(-len(inputs) // size), len(files or []),
    )

    prov = get_provider(provider)
    _check_spare_gpu(prov, spare_gpu)
    if not spare_gpu:
        _record_loaded(provider, prov, model)
    send = _GpuSparer(prov.embed, prov, provider, model) if spare_gpu else prov.embed
    effective_timeout = _resolve_timeout(prov, timeout)

    vectors: list[list[float]] = []
    elapsed = 0.0
    for start in range(0, len(inputs), size):
        _rate_limit(prov, sleep_time)
        request = EmbeddingRequest(
            provider=provider,
            model=model,
            inputs=inputs[start:start + size],
            file_path=files,
            dimensions=dimensions,
            timeout=effective_timeout,
            extra_options=extra_options,
            first_index=start,
        )
        batch, batch_elapsed = _invoke(
            send, request, provider, model, max_retries, retry_base_delay
        )
        vectors.extend(batch)
        elapsed += batch_elapsed

    _log.info(
        "get_embedding success: provider=%s model=%s elapsed=%.2fs vectors=%d dims=%d",
        provider, model, elapsed, len(vectors), len(vectors[0]) if vectors else 0,
    )
    return vectors
