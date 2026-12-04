from __future__ import annotations
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, ClassVar

DEFAULT_TIMEOUT = 300
"""Seconds a request may take when neither the call nor the configuration sets one."""

MAX_TOP_LOGPROBS = 20
"""The most alternatives per token ``call_ai(logprobs=...)`` accepts, the common ceiling."""


@dataclass
class ToolDefinition:
    """Definition of a tool that the model can call.

    Pass a list of these to call_ai() via the ``tools`` parameter to expose
    callable functions to the model. The model may then respond with
    ``AiResponse.tool_calls`` instead of (or in addition to) text.

    Attributes:
        name: Unique tool function name. Must be a valid identifier.
        description: Human-readable description of what the tool does and when
            to use it. Clear descriptions improve model accuracy.
        parameters: JSON Schema object describing the function's parameters.
            Must be a valid JSON Schema of type ``"object"`` with a
            ``"properties"`` field.
    """
    name: str
    description: str
    parameters: dict[str, Any]


@dataclass
class ToolCall:
    """A tool call requested by the model in an AiResponse.

    When a model decides to invoke a tool, the provider parses the request
    and populates ``AiResponse.tool_calls`` with one or more of these.
    The consumer is responsible for executing the tool and re-invoking
    ``call_ai()`` with a ``ToolResult`` for each call.

    Attributes:
        id: Provider-assigned identifier for this specific tool call. Must be
            passed back in ``ToolResult.call_id`` to correlate the result.
            Providers that do not return an id receive a generated fallback.
        name: The name of the tool function to execute.
        arguments: Parsed argument dictionary for the tool function.
    """
    id: str
    name: str
    arguments: dict[str, Any]


@dataclass
class ToolResult:
    """Result of a tool execution, provided by the consumer.

    After receiving ``AiResponse.tool_calls``, the consumer executes each
    tool and wraps the output in a ``ToolResult``. Pass the list of results
    back to ``call_ai()`` via the ``tool_results`` parameter, or append
    ``to_message()`` to the history, to continue the conversation.

    Attributes:
        call_id: The ``id`` of the ``ToolCall`` this result corresponds to.
            Used by providers to correlate result to request.
        name: The name of the tool function that was executed. Required by
            some providers (e.g. Google) for result routing.
        content: The string result of the tool execution.
    """
    call_id: str
    name: str
    content: str

    def to_message(self) -> dict[str, Any]:
        """This result as a history entry, ready to append to ``messages``.

        Returns:
            ``{"role": "tool", "tool_call_id", "name", "content"}``, the shape
            every adapter converts into its own tool-result format.
        """
        return {
            "role": "tool",
            "tool_call_id": self.call_id,
            "name": self.name,
            "content": self.content,
        }


@dataclass
class TokenLogprob:
    """The log probability of one generated token, as found in ``AiResponse.logprobs``.

    Attributes:
        token: The token's text.
        logprob: Its natural-log probability, at most 0.
        top_logprobs: The most likely tokens at this position, the generated one
            usually among them, most likely first. Empty when the call asked
            for ``logprobs=0``.
    """
    token: str
    logprob: float
    top_logprobs: list[TokenLogprob] = field(default_factory=list)


@dataclass
class WebSource:
    """One web page an answer was grounded on, as found in ``Grounding.sources``.

    Attributes:
        url: The page's address as the provider reported it. On ``google`` this
            is a redirect link through ``vertexaisearch.cloud.google.com`` that
            leads to the page, not the page's own URL.
        title: The page title, or on ``google`` the site's domain. ``None`` when
            the provider gave none.
    """
    url: str
    title: str | None = None


@dataclass
class Grounding:
    """What a web-search call searched for and found, as in ``AiResponse.grounding``.

    Attributes:
        queries: The searches the model ran, in order. Empty when the provider
            does not report them (``openai``) or the model chose not to search.
        sources: The pages the answer drew on, deduplicated by URL in the order
            they first appeared.
        search_suggestions: On ``google``, the HTML snippet of search suggestions
            that Google's terms require an application to display alongside a
            grounded answer. ``None`` elsewhere.
    """
    queries: list[str] = field(default_factory=list)
    sources: list[WebSource] = field(default_factory=list)
    search_suggestions: str | None = None


@dataclass
class CodeRun:
    """One piece of code the provider ran in its sandbox, as in ``CodeExecution.runs``.

    Attributes:
        language: ``"python"`` on ``google``; ``"bash"`` or ``"text_editor"``
            on ``anthropic``, whose sandbox runs shell commands and edits files.
        code: The code or command that ran. For a ``"text_editor"`` operation,
            its input (command, path, text) as a JSON string.
        output: What it printed, stdout on ``anthropic``. Empty when it
            printed nothing.
        error: Its stderr, or the provider's error code when the sandbox
            itself failed (``"unavailable"``, say). Empty otherwise.
        status: ``"ok"``; ``"error"`` for a failure or a non-zero exit code;
            ``"timeout"`` when the sandbox's time limit stopped it;
            ``"pending"`` when the run was requested but its result has not
            arrived yet, which on ``anthropic`` happens when the same turn also
            calls one of your tools: the result comes with the next call.
    """
    language: str
    code: str
    output: str = ""
    error: str = ""
    status: str = "ok"


@dataclass
class CodeFile:
    """A file the sandboxed code produced, as in ``CodeExecution.files``.

    Attributes:
        name: The file name the provider gave it, or ``None``.
        mime_type: Its media type, such as ``"image/png"``, or ``None``.
        data: Its bytes. ``None`` only when downloading it failed, which is
            logged as a warning; ``file_id`` then still names it.
        file_id: The provider's id for the file on ``anthropic``, where it is
            downloaded from the Files API. ``None`` on ``google``, which
            returns the bytes inline.
    """
    name: str | None
    mime_type: str | None
    data: bytes | None
    file_id: str | None = None


@dataclass
class CodeExecution:
    """What a code-execution call ran and produced, as in ``AiResponse.code_execution``.

    Attributes:
        runs: The code the model ran, in order.
        files: The files the code produced, such as charts, in order.
        container_id: On ``anthropic``, the sandbox container the code ran in.
            A later call whose ``messages`` hold this turn reuses it, so files
            written there stay available. ``None`` elsewhere.
    """
    runs: list[CodeRun] = field(default_factory=list)
    files: list[CodeFile] = field(default_factory=list)
    container_id: str | None = None


@dataclass
class AiResponse:
    """Standardized response from any AI provider.

    Attributes:
        text: The generated text response.
        input_tokens: Number of input/prompt tokens consumed.
        output_tokens: Number of output/completion tokens generated.
        reasoning_tokens: Number of tokens used for internal reasoning/thinking.
            Zero if the provider does not report this separately.
        reasoning_text: Full reasoning/thinking text returned by the model.
            Empty string if reasoning was not requested or not supported by the
            provider.
        reasoning_is_summary: True when ``reasoning_text`` is a summary the
            provider generated from the model's actual chain of thought, rather
            than the raw trace. Google returns thought summaries, and so does
            Anthropic from Claude 4 on; Ollama and the OpenAI-compatible
            providers return the raw text.
            Consumers that measure the trace (length, composition, self-
            corrections) must not compare a summarised trace against a raw one.
        tool_calls: List of tool calls requested by the model.
        message: This turn as a history entry, ready to append to ``messages``
            on the next call: ``{"role": "assistant", "content", "tool_calls"}``
            plus a ``provider_state`` holding the provider's own message,
            JSON-serialisable and opaque. The same provider replays that state
            as it is, which is how the signed thinking blocks and thought
            signatures a tool loop requires survive the round trip; any other
            provider ignores it and reads the canonical fields. ``None`` when
            the adapter built no message.
        logprobs: One entry per generated token when the call asked for
            ``logprobs``, ``None`` otherwise. An empty list means they were
            asked for and the provider returned none.
        grounding: The searches and sources when the call asked for
            ``web_search``, ``None`` otherwise. An empty ``Grounding`` means the
            search was available and the model answered without it.
        code_execution: The code the provider ran and the files it produced
            when the call asked for ``code_execution``, ``None`` otherwise. An
            empty ``CodeExecution`` means the model answered without running
            any.
        spare_gpu: What ``spare_gpu=True`` did on the attempt that answered,
            ``None`` when the call did not ask for it. ``"reuse"``: the model
            was already in memory and was used where it was. ``"cpu"``: it was
            loaded on the CPU, beside a model holding GPU memory. ``"load"``: it
            was loaded normally, with nobody on the GPU to spare. ``"remote"``:
            a cloud provider, which loads nothing on this machine.
            ``"delegated"``: a script got the flag and reported nothing back.
    """
    text: str
    input_tokens: int = 0
    output_tokens: int = 0
    reasoning_tokens: int = 0
    reasoning_text: str = ""
    reasoning_is_summary: bool = False
    tool_calls: list[ToolCall] = field(default_factory=list)
    message: dict[str, Any] | None = None
    logprobs: list[TokenLogprob] | None = None
    grounding: Grounding | None = None
    code_execution: CodeExecution | None = None
    spare_gpu: str | None = None


@dataclass(frozen=True)
class Capabilities:
    """What a provider accepts, as declared by its adapter.

    Returned by ``BaseProvider.capabilities()`` and carried by ``ProviderInfo``.
    A property of the provider, not of a model: a capability listed here can
    still be refused by a model that lacks it, which ``ModelInfo`` may say.

    Attributes:
        file_types: Attachment classes it carries natively (``'image'``,
            ``'audio'``, ``'video'``, ``'document'``). Text files are always
            accepted and never listed. Empty for ``script``, which declares
            nothing: only the script knows what it can open.
        file_extensions: For a class whose endpoint decodes only some of its
            extensions, the extensions it takes, for chat and embeddings alike.
            A class absent here takes every extension ``classify_file()``
            assigns to it.
        embedding_file_types: File classes it can embed beside text.
        embeddings: Whether ``get_embedding()`` and ``get_embeddings()`` work.
        unload: Whether it keeps a model resident and can release it.
        logprobs: Whether ``call_ai(logprobs=...)`` is honoured.
        web_search: Whether ``call_ai(web_search=True)`` is honoured.
        code_execution: Whether ``call_ai(code_execution=True)`` is honoured.
        spare_gpu: Whether ``spare_gpu=True`` is honoured: true for a cloud
            provider, which loads nothing on this machine, and for a local one
            that can steer where a model loads.
    """
    file_types: frozenset[str]
    file_extensions: dict[str, frozenset[str]] = field(default_factory=dict, hash=False)
    embedding_file_types: frozenset[str] = frozenset()
    embeddings: bool = False
    unload: bool = False
    logprobs: bool = False
    web_search: bool = False
    code_execution: bool = False
    spare_gpu: bool = False


@dataclass(frozen=True)
class ProviderInfo:
    """A provider that can be used right now, as returned by ``list_providers()``.

    Attributes:
        name: Registry name, the value to pass as ``provider=``.
        local: True for a provider that runs on this machine (a local server or
            a subprocess), False for a cloud endpoint.
        requires_api_key: Whether this provider needs a credential. A cloud
            provider listed here has one, or an explicit ``url``.
        capabilities: What it accepts, as ``BaseProvider.capabilities()``
            reports it.
    """
    name: str
    local: bool
    requires_api_key: bool
    capabilities: Capabilities


@dataclass(frozen=True)
class ModelInfo:
    """One model a provider offers, as returned by ``list_models()``.

    Every capability field is ``None`` when the provider's model listing does not
    say, which is not the same as ``False``. Most endpoints report little more
    than an id, so ``None`` is the common answer, and a consumer must treat it as
    "unknown" rather than "unsupported".

    Attributes:
        id: Model identifier, the value to pass as ``model=``.
        provider: Registry name of the provider that serves it.
        display_name: Human-readable name, when the provider supplies one.
        reasoning: Whether the model can produce a reasoning trace.
        tool_use: Whether the model supports tool calling.
        file_types: Native attachment classes the model accepts, or ``None``.
        embeddings: Whether this is an embedding-capable model.
        context_length: Context window in tokens.
    """
    id: str
    provider: str
    display_name: str | None = None
    reasoning: bool | None = None
    tool_use: bool | None = None
    file_types: frozenset[str] | None = None
    embeddings: bool | None = None
    context_length: int | None = None


@dataclass(frozen=True)
class LoadedModel:
    """A model a local provider holds in memory, as returned by ``list_loaded_models()``.

    Every field the server does not report is ``None``, as on ``ModelInfo``.

    Attributes:
        id: Model identifier with its tag, the value to pass as ``model=``.
        provider: Registry name of the provider holding it.
        size: Memory the loaded model occupies, in bytes.
        vram: The part of ``size`` held in GPU memory, in bytes.
        context_length: The context window it was loaded with, in tokens.
        expires_at: When it will be released if no request reaches it first,
            timezone-aware. A model loaded with ``keep_alive=-1`` reports a
            date centuries away.
        digest: The model's digest, shared by every tag of the same model.
        owned: Whether this process will release it: it is among the models
            ``cleanup()`` unloads at exit. False for a model another process
            loaded, and for one this process only reused under ``spare_gpu``.
    """
    id: str
    provider: str
    size: int | None = None
    vram: int | None = None
    context_length: int | None = None
    expires_at: datetime | None = None
    digest: str | None = None
    owned: bool = False

    @property
    def placement(self) -> str | None:
        """Where the model sits: ``"gpu"``, ``"cpu"``, ``"split"`` across both, or ``None``.

        ``None`` when the server reported neither size, or a size of zero.
        """
        if self.size is None or self.vram is None or self.size <= 0:
            return None
        if self.vram <= 0:
            return "cpu"
        if self.vram >= self.size:
            return "gpu"
        return "split"


@dataclass(frozen=True)
class GpuPlan:
    """How one request with ``spare_gpu=True`` treats the local GPU. Internal.

    Built by ``BaseProvider._plan_spare_gpu()`` right before each attempt and
    carried on the request, so the adapter only translates it. Its ``action``
    is also what ``AiResponse.spare_gpu`` reports.

    Attributes:
        action: One of ``ACTIONS``. ``"reuse"``: the model is already resident,
            so send nothing that would make the server reload or move it (load
            options, ``keep_alive``). ``"cpu"``: it is not resident and another
            model holds GPU memory, so load it on the CPU only. ``"load"``: it
            is not resident and the GPU is free, so load it normally.
            ``"remote"``: a cloud provider, nothing to plan. ``"delegated"``: the
            adapter hands the flag on (``script``) and the decision with it.
        context_length: With ``"reuse"``, the resident instance's context
            window, sent back unchanged so the server does not reload it.
        load_options: With ``"reuse"``, the load options (``num_batch``,
            ``num_thread``, ...) this process loaded the resident instance
            with, as ``(name, value)`` pairs, sent back for the same reason.
            ``None`` when another process loaded it: the server does not
            report them.

    Raises:
        ValueError: On an action outside ``ACTIONS``.
    """
    ACTIONS: ClassVar[frozenset[str]] = frozenset(
        {"reuse", "cpu", "load", "remote", "delegated"}
    )

    action: str
    context_length: int | None = None
    load_options: tuple[tuple[str, Any], ...] | None = None

    def __post_init__(self) -> None:
        if self.action not in self.ACTIONS:
            raise ValueError(f"Unknown spare_gpu action {self.action!r}.")


@dataclass
class AiRequest:
    """Internal request object passed to provider adapters.

    Constructed by client.py from call_ai() arguments. Not part of the
    public API: consumers never create this directly.

    Attributes:
        provider: Provider name (e.g., 'ollama', 'google', 'anthropic').
        model: Model identifier or script path (for 'script' provider).
        prompt: User prompt text.
        system_prompt: Optional system instruction.
        messages: Optional chat history as a list of dicts with 'role' and
            'content' keys. Each dict may also contain an optional 'files'
            key with a list of file paths to attach to that message.
        file_path: Optional local file path or list of file paths for
            multimodal input. Accepts images, audio, text files, and PDFs.
            The provider handles all encoding, upload, and fallback internally.
        temperature: Sampling temperature, or ``None`` to fall back to the
            configured value and, failing that, to send nothing and leave the
            provider's own default in place. ``None`` rather than a number for
            the same reason as ``top_k``: with a value there is no way to tell
            "not given" from "given the default", so a temperature set through
            ``configure_provider()`` could never win.
        thinking: Whether to enable extended thinking/reasoning mode (True/False)
            or use the provider's default behavior ("default").
        format_json: Whether to force JSON output format.
        timeout: Maximum seconds to wait for a response. ``None`` on the
            dataclass only; ``call_ai()`` resolves it against the provider's
            configured timeout before any adapter sees the request, so a
            provider always receives a concrete number.
        top_k: Sampling parameter top_k, or ``None`` to send nothing and leave
            the provider's own default in place. ``None`` is the default
            because there is no value that is correct everywhere: OpenAI's
            Chat Completions API rejects the parameter outright.
        top_p: Sampling parameter top_p, or ``None`` for the provider's own
            default.
        max_tokens: Limit on generated tokens, or ``None`` for the provider's
            own default. ``anthropic`` is the exception, because its API
            requires the field: see ``AnthropicProvider.DEFAULT_MAX_TOKENS``.
        sleep_time: Carried for reference only. Rate limiting is applied once
            in ``call_ai()`` before the retry loop, and no provider reads this.
        tools: Optional list of tool definitions the model can use.
        tool_results: Optional list of tool results to include in the prompt.
        extra_options: Optional dict of arbitrary provider-specific options
            merged into the API payload. Keys and values are provider-dependent
            (e.g. {'visual_token_budget': 1120} for Ollama/Gemma4). These
            override any config-level defaults for the same key.
        logprobs: ``None`` for no log probabilities, otherwise how many
            alternatives to return per token, from 0 to ``MAX_TOP_LOGPROBS``.
            Already validated by ``call_ai()``.
        web_search: Whether the model may search the web and ground its answer
            on what it finds. Already validated by ``call_ai()``.
        code_execution: Whether the model may run code in the provider's
            sandbox. Already validated by ``call_ai()``.
        tool_choice: ``"auto"`` lets the model decide whether to call one of
            ``tools``; ``"none"`` forbids it. Already validated by
            ``call_ai()``, which also leaves ``tools`` out for a provider
            without ``TOOL_CHOICE_FIELD``, so an adapter only ever reads it
            when it translates the value itself.
        spare_gpu: ``None`` unless the call asked for ``spare_gpu=True``;
            then the plan ``call_ai()`` built for this attempt.
    """
    provider: str
    model: str
    prompt: str
    system_prompt: str | None = None
    messages: list[dict] | None = None
    file_path: str | list[str] | None = None
    temperature: float | None = None
    thinking: bool | str = "default"
    format_json: bool = False
    timeout: int | None = None
    top_k: int | None = None
    top_p: float | None = None
    max_tokens: int | None = None
    sleep_time: int | None = None
    tools: list[ToolDefinition] | None = None
    tool_results: list[ToolResult] | None = None
    extra_options: dict | None = None
    logprobs: int | None = None
    web_search: bool = False
    code_execution: bool = False
    tool_choice: str = "auto"
    spare_gpu: GpuPlan | None = None


@dataclass
class EmbeddingRequest:
    """Internal request object passed to a provider's ``embed()``.

    Constructed by client.py from ``get_embedding()`` / ``get_embeddings()``
    arguments, the counterpart of ``AiRequest`` for embeddings. Not part of the
    public API.

    Attributes:
        provider: Provider name.
        model: Embedding model identifier, or script path for 'script'.
        inputs: The texts to embed, one vector per entry. A single entry for
            ``get_embedding()``, which may be empty when only files are given.
        file_path: Local files embedded together with ``inputs[0]`` into one
            vector, or None. Only ever set on a single-input request.
        dimensions: Requested vector size (Matryoshka truncation), or None for
            the model's own. Wins over the same setting in ``extra_options``.
        timeout: Seconds to wait, already resolved against the configuration by
            client.py, so a provider always receives a concrete number.
        extra_options: Call-time provider-specific options, merged over the
            configured ones by the adapter.
        first_index: Position of ``inputs[0]`` in the list the caller passed,
            non-zero when ``get_embeddings()`` split it into batches. Only
            read to report which inputs a failure concerns.
        spare_gpu: ``None`` unless the call asked for ``spare_gpu=True``;
            then the plan built for this attempt, as on ``AiRequest``.
    """
    provider: str
    model: str
    inputs: list[str]
    file_path: list[str] | None = None
    dimensions: int | None = None
    timeout: int | None = None
    extra_options: dict | None = None
    first_index: int = 0
    spare_gpu: GpuPlan | None = None


@dataclass
class ProviderConfig:
    """Provider-specific configuration loaded from config.json.

    This is a flat dataclass holding the configuration for a provider.
    Unrecognized keys from config.json are collected into extra_options.

    Attributes:
        url: Base URL for the provider's API endpoint. ``None`` means "use the
            provider's own ``DEFAULT_URL``", which is how each provider finds
            its standard endpoint without this dataclass having to know them.
            An explicit value is always honoured as given, including one that
            happens to match another provider's default.
        timeout: Maximum seconds to wait for a response.
        sleep_time: Seconds to sleep before each API call. Used for cloud
            provider rate limiting. Defaults to 0 (no sleep).
        extra_options: Dictionary of provider-specific configuration options.
    """
    url: str | None = None
    timeout: int = DEFAULT_TIMEOUT
    sleep_time: int = 0
    extra_options: dict = field(default_factory=dict)
