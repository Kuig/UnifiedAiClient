# API Reference

Every public symbol of `unified_ai_client`. All of them are importable from the top-level
package namespace.

## Functions

### `call_ai`

Executes a text generation request against any provider.

```python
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
```

| Parameter | Type | Default | Description |
|---|---|---|---|
| `provider` | `str` | required | One of `google`, `anthropic`, `openai`, `mistral`, `cohere`, `meta`, `groq`, `xai`, `ollama`, `lmstudio`, `llamacpp`, `script`. |
| `model` | `str` | required | Model identifier, or the script path for the `script` provider. |
| `prompt` | `str` | required | The user prompt. |
| `system_prompt` | `str \| None` | `None` | System instructions. |
| `messages` | `list[dict] \| None` | `None` | Chat history as `[{"role": "user" \| "assistant", "content": "..."}]`. An entry may also carry a `"files"` key with local file paths to attach to that turn. `AiResponse.message` and `ToolResult.to_message()` are entries in this shape, see [Tool Calling](tool-calling.md#the-tool-loop). |
| `file_path` | `str \| list[str] \| None` | `None` | Local file path(s) to attach to the current turn. See [Multimodal Input](multimodal.md). |
| `temperature` | `float \| None` | `None` | Sampling temperature. `None` falls back to the configured value; when there is none, nothing is sent and the provider's own default applies. |
| `thinking` | `bool \| str` | `"default"` | `True` for a reasoning level above the model's default, `False` for the lowest level it accepts (none where possible), `"default"` to leave it to the provider. The trace is requested under all three. See [Thinking and Reasoning](reasoning.md). |
| `format_json` | `bool` | `False` | Forces the model to respond in valid JSON. `anthropic` has no schema-less JSON mode, so there it raises `NonRetryableError` unless `extra_options` carries a schema as `{"output_config": {"format": {"type": "json_schema", "schema": {...}}}}`. On `ollama`, a JSON schema in `extra_options={"format": {...}}` replaces the plain JSON mode. |
| `timeout` | `int \| None` | `None` | Network timeout in seconds. `None` uses the timeout registered for the provider via `configure_provider()`, falling back to 300. Since a non-streaming request sends nothing until the answer is complete, this behaves as a deadline for the whole call. |
| `max_retries` | `int` | `3` | Retry attempts on network and rate-limit failures, a timeout included. See the note below. |
| `retry_base_delay` | `float` | `5.0` | Initial backoff delay in seconds, doubled on each attempt. |
| `top_k` | `int \| None` | `None` | Sampling parameter. `None` sends nothing, leaving the provider's own default in place. There is no portable value: OpenAI's Chat Completions API rejects `top_k` as an unknown argument, while Ollama and Anthropic accept it. |
| `top_p` | `float \| None` | `None` | Sampling parameter. `None` leaves the provider's own default in place. |
| `max_tokens` | `int \| None` | `None` | Response length cap, mapped per provider (`num_predict`, `max_output_tokens`). `None` leaves the provider's own default in place, except on `anthropic`, whose API requires the field and so receives `8192`. |
| `sleep_time` | `int \| None` | `None` | Seconds to sleep before the call, for rate limiting. Applied once, not per retry. Falls back to the configured `sleep_time`. |
| `extra_options` | `dict \| None` | `None` | Arbitrary provider-specific options merged into the payload last, overriding config-level values for the same key. |
| `tools` | `list[ToolDefinition] \| None` | `None` | Tools the model may call. See [Tool Calling](tool-calling.md). |
| `tool_results` | `list[ToolResult] \| None` | `None` | Results of previously requested tool calls, for the follow-up turn. When present, `prompt` is **not** re-appended to `messages`. |
| `tool_choice` | `str` | `"auto"` | `"auto"` lets the model decide whether to call one of `tools`; `"none"` forbids it, for a text-only closing turn after a tool loop. Sent as the provider's own control where there is one, otherwise the definitions are left out. No effect without `tools`. `ValueError` for any other value, or for `"none"` with `web_search=True` or `code_execution=True`. See [Tool Calling](tool-calling.md#forbidding-tool-calls-tool_choice). |
| `logprobs` | `int \| None` | `None` | Token log probabilities: `0` for each generated token, `1` to `20` for that many alternatives as well. Refused before sending (`ValueError` out of range, `UnsupportedOperationError` on a provider without them). See [Token Log Probabilities](logprobs.md). |
| `web_search` | `bool` | `False` | Lets the model search the web through the provider's own search tool; the searches and sources come back in `AiResponse.grounding`. Refused before sending (`ValueError` for a non-bool, `UnsupportedOperationError` on a provider without one). See [Web Search](web-search.md). |
| `code_execution` | `bool` | `False` | Lets the model run code in the provider's own sandbox, within the same call; the code, its output and the files it produced come back in `AiResponse.code_execution`. Nothing runs on this machine. Refused before sending (`ValueError` for a non-bool, `UnsupportedOperationError` on a provider without one). See [Code Execution](code-execution.md). |
| `spare_gpu` | `bool` | `False` | Leaves the local GPU to the models already on it, for a tool whose caller may be a model on the same GPU. A model already in memory is used where it is, with its own load options and residency, and is not unloaded by `cleanup()`; one that is not is loaded on the CPU when another model holds GPU memory, normally otherwise. Planned again before each attempt. A cloud provider honours it by doing nothing; `lmstudio` and `llamacpp` refuse it before sending (`UnsupportedOperationError`). See [Sharing the GPU with a caller](warm-up.md#sharing-the-gpu-with-a-caller). |

A timeout is a retryable failure like any other, so the same request is sent again up to
`max_retries` times with exponential backoff. A call that keeps timing out therefore occupies
a local model for roughly `(max_retries + 1) x timeout` plus the backoff, not for `timeout`.
Pass `max_retries=0` where a deadline has to be a real deadline.

An HTTP error is treated differently, because most of them are already settled. A 4xx other
than 408, 409, 425 and 429 raises [`NonRetryableHttpError`](#nonretryablehttperror) and fails
on the first attempt: a rejected credential, an unknown model or a malformed payload returns
the same status however many times it is sent. Those four codes, every 5xx except 501 Not
Implemented, and any connection failure stay retryable. `google` follows the same rule on
the errors of its SDK: a settled one is raised as a subclass of the SDK's own
`google.genai.errors.ClientError` (or `ServerError` for a 501) that is also a
[`NonRetryableError`](#nonretryableerror), so a handler for either type catches it.

**Returns:** an [`AiResponse`](#airesponse) with the response text, token counts, any
reasoning trace, and any tool calls the model requested.

**Raises:** [`UnsupportedFileError`](#unsupportedfileerror) if the provider cannot carry an
attached file, [`MissingFileError`](#missingfileerror) if a path does not exist,
[`FileDecodeError`](#filedecodeerror) if a text attachment is not valid UTF-8. All three
are raised while the request is being assembled, before anything is sent, and none is
retried. [`ModelRefusalError`](#modelrefusalerror) if the model declined on policy
grounds instead of answering, also not retried.

```python
from unified_ai_client import call_ai

response = call_ai(provider="ollama", model="gemma4:e2b", prompt="List 3 primary colors.")
print(response.text)
```

### `get_embedding`

Generates one embedding vector for a text, for files, or for both together. It goes
through the same machinery as `call_ai()`: the `sleep_time` rate limit, the timeout
resolved against `configure_provider()`, and the retry wrapper, which re-raises a
deterministic failure on the first attempt.

```python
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
```

| Parameter | Type | Default | Description |
|---|---|---|---|
| `provider` | `str` | required | Any provider in the table below. |
| `model` | `str` | required | An embedding model of that provider, for example `embeddinggemma-2`. |
| `text` | `str` | `""` | The text to embed. May be empty when `file_path` is given. A model trained with task prefixes expects them here, written by you: EmbeddingGemma wants `"task: search result \| query: ..."` for a query and `"title: none \| text: ..."` for a document. |
| `file_path` | `str \| list[str] \| None` | `None` | Files embedded together with `text` into one vector, on the providers that embed media. Text files are inlined into the input. Anything else the provider cannot embed raises `UnsupportedFileError`. |
| `dimensions` | `int \| None` | `None` | Vector size for a model trained to be truncated (Matryoshka), such as `256` on EmbeddingGemma. `None` keeps the model's own size. Wins over `output_dimensionality` in `extra_options`. Raises `UnsupportedOperationError` on a provider with no way to request it. |
| `timeout` | `int \| None` | `None` | Seconds to wait. `None` uses the provider's configured timeout. |
| `max_retries` | `int` | `3` | Retry attempts on transient failures, as in `call_ai()`. |
| `retry_base_delay` | `float` | `5.0` | Initial backoff delay in seconds. |
| `sleep_time` | `int \| None` | `None` | Seconds to sleep before the request, once. Falls back to the configured value. |
| `extra_options` | `dict \| None` | `None` | Provider-specific options for this call, such as `{"task_type": "RETRIEVAL_QUERY"}` on `gemini-embedding-001` or `{"truncate": False}` on Ollama. On Ollama, model options such as `num_gpu` go into the request's `options` (`context_size` as `num_ctx`), and `keep_alive` and `truncate` into its body. On Ollama and the OpenAI-compatible providers only these call-time model options are sent, not the configured ones, which are written for chat. Elsewhere the rule of `call_ai()` applies: a key this library does not define is forwarded to the endpoint as it is, and one it defines for another provider (`keep_alive` on `openai`) is dropped with a `DEBUG` log. `google` reads only `task_type` and `output_dimensionality`; `script` receives the whole dict. |
| `spare_gpu` | `bool` | `False` | As in `call_ai()`: the embedding model is reused where it is if resident, otherwise loaded on the CPU when another model holds GPU memory. |

| Provider | Endpoint | Media | `dimensions` |
|---|---|---|---|
| `ollama` | `/api/embed` | image, audio (one of each per input; the model must have the encoder) | ✅ |
| `llamacpp` | `/v1/embeddings` | image, audio, video (needs `--mmproj`) | ❌ |
| `google` | `embed_content` via the SDK | image, audio, video, PDF, sent inline (`gemini-embedding-2`; refused on `gemini-embedding-001`) | ✅ `output_dimensionality` |
| `openai` | `/v1/embeddings` | none | ✅ |
| `mistral`, `cohere`, `lmstudio` | `/v1/embeddings` | none | ❌ |
| `script` | `mode: "embed"` in the [script protocol](script-protocol.md) | passed as paths | passed on |
| `anthropic`, `meta`, `groq`, `xai` | none: raises `UnsupportedOperationError` before sending anything | | |

Implementing the call is not the same as the endpoint being served for every model: use
a model documented as an embedding model, and a media-capable one for files. Note that
`gemini-embedding-2` rejects `task_type`: the task goes into the text as a prefix instead.

**Returns:** the vector as a `list[float]`.

**Raises:** [`UnsupportedOperationError`](#unsupportedoperationerror) on a provider that
serves no embeddings, or for `dimensions` or `spare_gpu` where it cannot be honoured.
[`UnsupportedFileError`](#unsupportedfileerror) for a file the provider cannot embed.
[`ContextLengthError`](#contextlengtherror) for an input longer than the model's context
when truncation is off. [`EmptyResponseError`](#emptyresponseerror) if the provider
returns no vector, typically because the model is not an embedding model. None of them is
retried.

### `get_embeddings`

The batch counterpart of `get_embedding()`, for text only: one vector per text, in a
single request where the endpoint takes a list, or one per `batch_size` texts. `script`
runs the script once per text, its protocol carrying a single input, and so does an
adapter that implements only the older one-text `get_embedding(model, text)`.

```python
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
```

The parameters are those of `get_embedding()`, with `texts` in place of `text` and
`file_path`, plus one:

| Parameter | Type | Default | Description |
|---|---|---|---|
| `batch_size` | `int \| None` | `None` | Most texts per request. `None` sends them all in one. Each batch is its own request, with its own retries and its own `sleep_time`, so a transient failure resends only the batch it hit. A value that is not a positive integer raises `ValueError` before anything is sent. |

An empty list returns `[]` without sending anything.

An Ollama embedding model can run on the CPU, leaving the GPU to a chat model, with
`num_gpu` set to `0` on every call. Registering it via `configure_provider()` instead would
move the chat model to the CPU too. A short `keep_alive` frees the memory soon after, and
`truncate: False` turns Ollama's silent truncation of an over-long input into an error.
`spare_gpu=True` is the adaptive alternative to a fixed `num_gpu`, planned before each
batch: the CPU only when another model holds GPU memory.

```python
from unified_ai_client import ContextLengthError, get_embeddings

cpu = {"num_gpu": 0, "keep_alive": "30s", "truncate": False}
try:
    vectors = get_embeddings("ollama", "bge-m3", chunks, batch_size=64, extra_options=cpu)
except ContextLengthError as exc:
    print("too long, one of:", [chunks[i] for i in exc.indices])
```

**Returns:** one vector per text, in the same order.

**Raises:** as `get_embedding()`, and `ValueError` for an invalid `batch_size`.
`EmptyResponseError` also covers a response with fewer vectors than texts.
`ContextLengthError` names the positions in `texts` of the batch that failed.

### `warm_up`

Pays a provider's one-off costs before the first real call, so they are not charged to
whichever `call_ai()` happens to run first. Never raises: see
[Warm-up, Residency and Cleanup](warm-up.md).

```python
def warm_up(
    provider: str,
    model: str,
    file_paths: str | list[str] | None = None,
    *,
    keep_alive: str | int | None = None,
    timeout: int | None = None,
    spare_gpu: bool = False,
) -> bool:
```

| Parameter | Type | Default | Description |
|---|---|---|---|
| `provider` | `str` | required | Provider name. |
| `model` | `str` | required | Model identifier to warm up. |
| `file_paths` | `str \| list[str] \| None` | `None` | Files to upload ahead of time. Used only by providers with a remote file store (`google`, `anthropic`) and by scripts that act on it. Ignored elsewhere. |
| `keep_alive` | `str \| int \| None` | `None` | How long the model stays resident once loaded. `None` uses whatever `configure_provider()` registered, so a warm-up and the calls after it agree. Values as in `preload_model`. Honoured by `ollama` and `script`. |
| `timeout` | `int \| None` | `None` | Seconds to wait for the warm-up. `None` uses the provider's configured timeout. Useful when a cold model takes longer to load than a normal request takes to answer. Ignored by `google`, whose SDK calls take no per-call timeout here. |
| `spare_gpu` | `bool` | `False` | As in `call_ai()`. A model already in memory is left exactly as it is and nothing is sent; one that is not is loaded on the CPU when another model holds GPU memory. A provider that cannot honour it is logged and skipped, like any failed warm-up. |

**Returns:** `True` if something was actually warmed up, or under `spare_gpu` the model
was already resident; `False` if the provider had nothing to do or the warm-up failed.

### `preload_model`

Pre-loads a model into system memory and registers its settings for all subsequent
`call_ai()` calls. Ollama, and a script that implements the `preload` mode, perform an
actual load; every other provider treats it as a no-op but still registers the settings.

```python
def preload_model(
    provider: str,
    model: str,
    keep_alive: str | int | None = None,
    context_size: int | None = None,
    extra_options: dict | None = None,
    *,
    spare_gpu: bool = False,
) -> None:
```

| Parameter | Type | Default | Description |
|---|---|---|---|
| `provider` | `str` | required | Provider name, for example `"ollama"`. |
| `model` | `str` | required | Model identifier to preload. |
| `keep_alive` | `str \| int \| None` | `None` | How long the model stays resident. A number is seconds, `0` unloads it once idle, `-1` keeps it resident indefinitely; a string is a Go duration such as `"15m"` or `"1h"`. `None` uses whatever `configure_provider()` registered, the value later calls send too, and when nothing was registered leaves the server's own default in place. Honoured by `ollama` and `script`, ignored elsewhere. Unlike the two below, an explicit value is not persisted via `configure_provider()`, being a property of the request rather than of the provider. |
| `context_size` | `int \| None` | `None` | Context window in tokens, mapped to `num_ctx`. Registered so it persists across calls. Pass it here rather than per-call to stop Ollama reloading the model with a different window mid-session. |
| `extra_options` | `dict \| None` | `None` | Further provider-specific settings, for example `{"repeat_penalty": 1.2}`. Merged with anything already registered. |
| `spare_gpu` | `bool` | `False` | As in `warm_up()`: nothing is sent for a model already in memory, and one that is not is loaded on the CPU when another model holds GPU memory. Refused before anything is registered or sent on a provider that cannot honour it (`UnsupportedOperationError`). |

The residency timer is an idle countdown that starts when a request *finishes*, not a
budget for the request: a model serving a call is never evicted mid-wait.

### `unload_model`

Releases a model a local provider is holding resident, freeing its VRAM. The counterpart
to `preload_model`. Only `ollama` and `script` have a residency concept; for every other
provider this is a no-op, because a cloud endpoint holds nothing on the caller's behalf.

The model is dropped from the set `cleanup()` drains, so an explicit unload is not
attempted a second time at exit. Never raises: failing to free VRAM is not a reason to
bring down the caller, and the next request simply reloads the model. Call
`get_provider(...).unload_model(...)` if you want the exception instead.

```python
def unload_model(
    provider: str,
    model: str,
    *,
    timeout: int | None = None,
) -> None:
```

| Parameter | Type | Default | Description |
|---|---|---|---|
| `provider` | `str` | required | Provider name, for example `"ollama"`. |
| `model` | `str` | required | Model identifier to release. |
| `timeout` | `int \| None` | `None` | Seconds to wait. `None` uses a deliberately short default rather than the provider's configured timeout: the request queues behind any generation already in flight. |

```python
warm_up("ollama", "gemma4:12b", keep_alive=-1)
...
unload_model("ollama", "gemma4:12b")
```

### `configure_provider`

Registers or updates provider configuration programmatically. Calls are **merge-based**:
only the fields passed are updated, and previously registered values survive. `None`
resets a field to the provider's default rather than registering a value. Each call
invalidates the cached provider instance for that name.

Thread-safe. Concurrent calls for different provider names are fully safe; calling it for
the same name from several threads is safe but last-writer-wins.

```python
def configure_provider(name: str, **kwargs: Any) -> None:
```

| Parameter | Type | Default | Description |
|---|---|---|---|
| `name` | `str` | required | Provider name, for example `"ollama"`, `"google"`. |
| `**kwargs` | any | none | Known fields `url`, `timeout` and `sleep_time` become typed attributes on `ProviderConfig`. Every other key goes into `extra_options` and is forwarded as a provider-specific setting. |

The full list of settable options is in the
[Configuration Reference](configuration.md#provider-settings-configure_provider).

```python
from unified_ai_client import configure_provider

configure_provider("ollama",
                   url="http://192.168.1.5:11434",
                   timeout=240,
                   context_size=8000,
                   repeat_penalty=1.2)
configure_provider("google", sleep_time=3)
```

### `get_provider`

Resolves, configures and caches the provider instance for a name, and returns it. This is
the same instance `call_ai()` uses.

```python
def get_provider(provider_name: str) -> BaseProvider:
```

| Parameter | Type | Default | Description |
|---|---|---|---|
| `provider_name` | `str` | required | Provider name. |

**Returns:** the cached [`BaseProvider`](#baseprovider) subclass instance.

**Raises:** `ValueError` for an unknown provider name.

Reach for this when you want a provider's behaviour without the wrapper `call_ai()` puts
around it, for instance `get_provider("google").warm_up(...)` to get the exception that
`warm_up()` deliberately swallows.

### `list_providers`

Lists the providers that can be used right now. A provider is listed when its prerequisite
is met, not merely because the library supports it:

- a cloud provider needs its credential (`secrets.json` or the environment), or an explicit
  `url` registered through `configure_provider()`;
- `ollama`, `lmstudio` and `llamacpp` need their server to answer a request with a one
  second deadline, so a server that is installed but not running is left out;
- `script` is always listed, since it has no server or credential to check.

```python
def list_providers(*, probe_local: bool = True) -> list[ProviderInfo]:
```

| Parameter | Type | Default | Description |
|---|---|---|---|
| `probe_local` | `bool` | `True` | Ask the local servers whether they are running. With `False` no network request is made and the local servers are left out, since there is no other way to know they are there. |

**Returns:** one [`ProviderInfo`](#providerinfo) per usable provider, in registry order.

Cloud providers are never contacted: a key that is present but wrong still lists the
provider, and the error appears on the first real call. A provider whose SDK is not
installed (`google`) is left out.

```python
from unified_ai_client import list_providers

for p in list_providers():
    print(p.name, sorted(p.capabilities.file_types), p.capabilities.web_search)
```

### `list_models`

Lists the models a provider offers, queried live from the provider, with what is known
about each one.

```python
def list_models(provider: str, *, timeout: int | None = None) -> list[ModelInfo]:
```

| Parameter | Type | Default | Description |
|---|---|---|---|
| `provider` | `str` | required | Provider name, for example `"ollama"`. |
| `timeout` | `int \| None` | `None` | Seconds to wait per request. `None` uses the provider's configured timeout. Ignored by `google`. |

**Returns:** one [`ModelInfo`](#modelinfo) per model.

**Raises:** `ValueError` for an unknown provider or a missing key, `NotImplementedError`
for `script` (its "model" is the script path, so there is nothing to enumerate), and the
usual HTTP and connection errors. Failures are never turned into an empty list, which would
be indistinguishable from an account with no models.

What a listing can say depends on the endpoint, and a field the endpoint does not report
stays `None`, which means "unknown" and never "no":

| Provider | Source of the capability fields |
|---|---|
| `ollama` | `/api/show` per model: reasoning, tool use, vision, embeddings and context length. One extra request per model; a model whose lookup fails is still listed, with every field unknown. |
| `google` | The SDK listing: supported actions, thinking and input token limit. |
| `anthropic` | This library's knowledge of the Claude line: tool use and images and PDFs for every model, reasoning from 3.7 on, read from the model name. |
| `openai`, `mistral`, `cohere`, `meta`, `groq`, `xai`, `lmstudio`, `llamacpp` | The id only. `/v1/models` reports nothing else, so every capability field is `None`. |

```python
from unified_ai_client import list_models

for m in list_models("ollama"):
    if m.tool_use and m.reasoning:
        print(m.id, m.context_length)
```

### `list_loaded_models`

Lists the models a provider holds in memory on this machine, and where, queried live. The
answer is the state of the moment; it may be stale a second later.

```python
def list_loaded_models(provider: str, *, timeout: int | None = None) -> list[LoadedModel]:
```

| Parameter | Type | Default | Description |
|---|---|---|---|
| `provider` | `str` | required | Provider name, for example `"ollama"`. |
| `timeout` | `int \| None` | `None` | Seconds to wait. `None` uses the provider's configured timeout. |

**Returns:** one [`LoadedModel`](#loadedmodel) per resident model. Its `owned` says
whether this process will release it at exit: a model loaded through `call_ai()`,
`warm_up()` or `preload_model()` is, one another process loaded or one only reused under
`spare_gpu` is not.

| Provider | Answer |
|---|---|
| `ollama` | `GET /api/ps` |
| `google`, `anthropic`, `openai`, `mistral`, `cohere`, `meta`, `groq`, `xai` | `[]` without a request: a cloud provider holds nothing on this machine |
| `lmstudio`, `llamacpp`, `script` | `UnsupportedOperationError`: they run models locally that this library cannot see, so `[]` would be a false answer |

**Raises:** `ValueError` for an unknown provider, `UnsupportedOperationError` as above,
and the usual HTTP and connection errors, never turned into an empty list.

```python
from unified_ai_client import list_loaded_models

for m in list_loaded_models("ollama"):
    print(m.id, m.placement, m.context_length, m.expires_at, m.owned)
```

### `silence_sdks`

Suppresses verbose debug and info messages from downstream provider SDKs such as
`google_genai`, `httpx`, `httpx2` (the HTTP client of `google-genai` 3.x) and `httpcore`,
without touching the root logger.

```python
def silence_sdks() -> None:
```

### `set_verbosity`

Controls how much of the library's own internal activity is printed to the console. Attaches
(or removes) a console handler on the library's own logger only, never the root logger, so it
cannot duplicate output onto a host application's logging setup or interfere with it. Calling
this again replaces the previous handler instead of stacking a second one. Independent of
`silence_sdks()`, which targets third-party SDK loggers instead: call both for first-party and
third-party debug output together.

```python
def set_verbosity(level: str) -> None:
```

| Parameter | Type | Default | Description |
|---|---|---|---|
| `level` | `str` | required | One of `"silent"`, `"error"`, `"warning"`, `"debug"`. Case-insensitive. |

| Level | Shows |
|---|---|
| `"silent"` | Nothing, ever. |
| `"error"` | `ERROR` and above. |
| `"warning"` | `WARNING` and above. |
| `"debug"` | Everything, including fine-grained per-file and per-block detail. |

**Raises:** `ValueError` for an unknown level.

Console lines are prefixed with `"UAC :: "` so they stay attributable when interleaved with the
consuming project's own output.

```python
from unified_ai_client import call_ai, set_verbosity

set_verbosity("debug")   # see everything during development
response = call_ai(provider="ollama", model="gemma4:12b", prompt="Hello")
```

### `cleanup`

Releases what every cached provider is holding. Two kinds of resource: remote ones, such
as files uploaded to Gemini or to Anthropic's Files API, and on Anthropic the files code
execution produced, which are deleted to free cloud storage; and local models still
resident, which are unloaded to free VRAM.

Registered to run at process exit via `atexit` on the first `call_ai()`, `warm_up()`,
`get_embedding()` or `get_embeddings()` (and on a `preload_model()` that loads a model), so
it also covers an unhandled exception and a Ctrl+C. That is what
makes an indefinite `keep_alive=-1` a safe policy rather than a leak. Callable manually
for eager cleanup.

```python
def cleanup(*, unload_models: bool = True) -> None:
```

| Parameter | Type | Default | Description |
|---|---|---|---|
| `unload_models` | `bool` | `True` | Whether to also unload local models. Pass `False` to release the remote resources but leave the models warm, for a caller that runs this mid-session. |

A model whose unload fails stays tracked rather than being dropped from the retry list, so
a later `cleanup()` call in the same process still attempts it. Two models tracked in the
same call are independent: one failing does not stop the other from being released.

### `load_secrets`

Loads API credentials from environment variables and an optional JSON file. Environment
variables take priority. Used internally when a provider is first built; exposed for
consumers that need the same resolution.

```python
def load_secrets(
    project_root: str,
    filename: str = "secrets.json",
) -> dict[str, str]:
```

| Parameter | Type | Default | Description |
|---|---|---|---|
| `project_root` | `str` | required | Directory to look for the secrets file in. |
| `filename` | `str` | `"secrets.json"` | Name of the secrets file. |

**Returns:** a `dict[str, str]` of snake_case key to value, empty if neither source
provides anything. The key names are listed in the
[Configuration Reference](configuration.md#key-to-environment-variable).

### `load_config`

Loads a JSON config file into a dataclass, falling back to the dataclass defaults when the
file is missing or malformed. Keys that do not match a field are collected into
`extra_options` if the dataclass has one.

```python
def load_config(
    config_path: str,
    dataclass_type: type[Any],
    section: str | None = None,
) -> Any:
```

| Parameter | Type | Default | Description |
|---|---|---|---|
| `config_path` | `str` | required | Path to the JSON file. |
| `dataclass_type` | `type` | required | Target dataclass. Every field must have a default. |
| `section` | `str \| None` | `None` | Key to extract from a nested JSON before parsing. |

**Returns:** an instance of `dataclass_type`.

### `classify_file`

Classifies a file by its name and extension, the same way every adapter does before
deciding how a file reaches the model. No file is opened: the classification is a fixed
extension allow-list, not content sniffing.

```python
def classify_file(path: str) -> str:
```

| Parameter | Type | Default | Description |
|---|---|---|---|
| `path` | `str` | required | Path to the file. It does not have to exist. |

**Returns:** one of `"image"`, `"audio"`, `"video"`, `"text"`, `"document"` (PDF) or
`"unknown"`. Well-known extensionless names (`Dockerfile`, `Makefile`, `.gitignore`) are
recognised case-insensitively and classify as `"text"`; a suffixed variant such as
`Dockerfile.dev` is `"unknown"`. The extension lists are in
[Multimodal Input](multimodal.md#what-counts-as-a-text-file).

```python
from unified_ai_client import classify_file

classify_file("talk.mp3")     # "audio"
classify_file("Dockerfile")   # "text"
classify_file("data.bin")     # "unknown"
```

### `validate_files`

Checks a list of attachments against what a provider can transmit, with the rules
`call_ai()` and `get_embedding()` apply: text is always accepted, every other class must
be one the provider declares, an unknown file is refused. Every path is checked before
any is read, so the check costs nothing beyond a file-existence test per path.

```python
def validate_files(
    paths: list[str],
    provider_name: str,
    supported: frozenset[str],
    *,
    extensions: dict[str, frozenset[str]] | None = None,
) -> list[tuple[str, str]]:
```

| Parameter | Type | Default | Description |
|---|---|---|---|
| `paths` | `list[str]` | required | Local file paths to check. |
| `provider_name` | `str` | required | Provider name, used only in the error message. |
| `supported` | `frozenset[str]` | required | File classes the provider carries natively: its `SUPPORTED_FILE_TYPES`, or `SUPPORTED_EMBEDDING_FILE_TYPES` for embeddings. |
| `extensions` | `dict[str, frozenset[str]] \| None` | `None` | Narrows a class to the extensions the endpoint decodes: the provider's `SUPPORTED_EXTENSIONS`. A class absent from it takes every extension. |

**Returns:** one `(path, file_type)` pair per path, in the order given.

**Raises:** [`MissingFileError`](#missingfileerror) if a path is not an existing regular
file; [`UnsupportedFileError`](#unsupportedfileerror) if a file's class is neither text nor
supported, or its extension is outside the narrowing.

Read both from the provider's [`Capabilities`](#capabilities), where
`file_extensions` carries the extension narrowing:

```python
from unified_ai_client import UnsupportedFileError, get_provider, validate_files

caps = get_provider("ollama").capabilities()
try:
    validate_files(
        ["photo.png", "talk.ogg"], "ollama",
        caps.file_types, extensions=caps.file_extensions,
    )
except UnsupportedFileError as exc:
    print(exc)   # Ollama decodes audio only as WAV, MP3 or FLAC
```

Do not validate attachments for `script` this way: it declares no file classes and passes
every path to the script unchecked, so this function would refuse files `call_ai()`
accepts.

## Dataclasses

### `AiResponse`

The standard response object returned by `call_ai()`.

| Field | Type | Default | Description |
|---|---|---|---|
| `text` | `str` | required | The generated response text. |
| `input_tokens` | `int` | `0` | Prompt tokens consumed. On `google` this includes the intermediate turns of a built-in tool (code and its results, search results), which Google bills as input. |
| `output_tokens` | `int` | `0` | Completion tokens generated. |
| `reasoning_tokens` | `int` | `0` | Tokens spent on internal reasoning. `0` where the provider does not report it. On Ollama and Anthropic the figure is estimated from the character ratio, not reported. |
| `reasoning_text` | `str` | `""` | The reasoning transcript, when the model returned one. Populated whatever `thinking` was set to. |
| `reasoning_is_summary` | `bool` | `False` | `True` when `reasoning_text` is a provider-generated summary of the chain of thought rather than the raw trace. Google summarises, and so does Anthropic from Claude 4 on; the others return the raw trace. |
| `tool_calls` | `list[ToolCall]` | `[]` | Tool calls the model requested. Empty when it answered with text. |
| `logprobs` | `list[TokenLogprob] \| None` | `None` | One entry per generated token when `logprobs` was set, `None` otherwise. An empty list means the provider returned none. |
| `grounding` | `Grounding \| None` | `None` | The searches and sources when `web_search=True`, `None` otherwise. Empty when the model answered without searching. |
| `code_execution` | `CodeExecution \| None` | `None` | The code that ran and the files it produced when `code_execution=True`, `None` otherwise. Empty when the model answered without running code. |
| `message` | `dict \| None` | `None` | This turn as a `messages` entry, ready to append: `role`, `content`, `tool_calls` (`id`, `name`, `arguments`) and an opaque, JSON-serialisable `provider_state` that the same provider replays as it is. Every built-in adapter sets it. |
| `spare_gpu` | `str \| None` | `None` | What `spare_gpu=True` did on the attempt that answered, `None` when it was not asked for: `"reuse"` (already in memory, used where it was), `"cpu"` (loaded on the CPU beside a model holding GPU memory), `"load"` (loaded normally, nobody on the GPU), `"remote"` (a cloud provider, nothing loaded here), `"delegated"` (a script got the flag and reported nothing back). |

### `ToolDefinition`

Describes a function the model can call.

| Field | Type | Default | Description |
|---|---|---|---|
| `name` | `str` | required | Unique function name. Must be a valid identifier. |
| `description` | `str` | required | What the tool does and when to use it. Clear descriptions improve model accuracy. |
| `parameters` | `dict` | required | JSON Schema object describing the parameters: type `"object"` with a `"properties"` field. |

### `ToolCall`

A tool call requested by the model, found in `AiResponse.tool_calls`.

| Field | Type | Default | Description |
|---|---|---|---|
| `id` | `str` | required | Provider-assigned identifier. Pass it back in `ToolResult.call_id`. Providers that return no id get a generated fallback. |
| `name` | `str` | required | Name of the tool function to execute. |
| `arguments` | `dict` | required | Parsed argument dictionary for that function. |

### `ToolResult`

The result of a tool execution, passed back through `call_ai(tool_results=...)`, or
appended to `messages` as `to_message()`.

| Field | Type | Default | Description |
|---|---|---|---|
| `call_id` | `str` | required | The `id` of the `ToolCall` this answers. |
| `name` | `str` | required | Name of the tool function that ran. Some providers need it to route the result. |
| `content` | `str` | required | String result of the execution. |

`to_message()` returns `{"role": "tool", "tool_call_id", "name", "content"}`, the history
entry every adapter converts into its own tool-result format.

### `TokenLogprob`

The log probability of one generated token, found in `AiResponse.logprobs`.

| Field | Type | Default | Description |
|---|---|---|---|
| `token` | `str` | required | The token's text. |
| `logprob` | `float` | required | Its natural-log probability, at most `0`. |
| `top_logprobs` | `list[TokenLogprob]` | `[]` | The most likely tokens at this position, most likely first. Empty for `logprobs=0`. |

### `Grounding`

What a `web_search=True` call searched for and found, in `AiResponse.grounding`. See
[Web Search](web-search.md).

| Field | Type | Default | Description |
|---|---|---|---|
| `queries` | `list[str]` | `[]` | The searches the model ran, in order. Always empty on `openai`, which does not report them. |
| `sources` | `list[WebSource]` | `[]` | The pages the answer drew on, deduplicated by URL in order of first appearance. |
| `search_suggestions` | `str \| None` | `None` | On `google`, the HTML snippet of search suggestions that Google's terms require you to display beside a grounded answer. |

### `WebSource`

One page an answer was grounded on, in `Grounding.sources`.

| Field | Type | Default | Description |
|---|---|---|---|
| `url` | `str` | required | The address as the provider reported it. On `google`, a redirect link that leads to the page. |
| `title` | `str \| None` | `None` | The page title, or on `google` the site's domain. |

### `CodeExecution`

What a `code_execution=True` call ran and produced, in `AiResponse.code_execution`. See
[Code Execution](code-execution.md).

| Field | Type | Default | Description |
|---|---|---|---|
| `runs` | `list[CodeRun]` | `[]` | The code the model ran, in order. |
| `files` | `list[CodeFile]` | `[]` | The files the code produced, such as charts, in order. |
| `container_id` | `str \| None` | `None` | On `anthropic`, the sandbox container the code ran in, reused by a later call whose `messages` hold this turn. `None` elsewhere. |

### `CodeRun`

One piece of code the provider ran, in `CodeExecution.runs`.

| Field | Type | Default | Description |
|---|---|---|---|
| `language` | `str` | required | `"python"` on `google`; `"bash"` or `"text_editor"` on `anthropic`. |
| `code` | `str` | required | The code or command. For a `"text_editor"` operation, its input as a JSON string. |
| `output` | `str` | `""` | What it printed. |
| `error` | `str` | `""` | Its stderr, or the provider's error code when the sandbox itself failed. |
| `status` | `str` | `"ok"` | `"ok"`, `"error"` (failed or exited non-zero), `"timeout"`, or `"pending"` when its result arrives with the next call. |

### `CodeFile`

A file the code produced, in `CodeExecution.files`.

| Field | Type | Default | Description |
|---|---|---|---|
| `name` | `str \| None` | required | The file name the provider gave it. |
| `mime_type` | `str \| None` | required | Its media type, such as `"image/png"`. |
| `data` | `bytes \| None` | required | Its bytes. `None` only when downloading it failed, which is logged as a warning. |
| `file_id` | `str \| None` | `None` | On `anthropic`, the Files API id it was downloaded from, valid until `cleanup()` deletes the file (at process exit at the latest). `None` on `google`, which returns the bytes inline. |

### `ProviderConfig`

The stateful settings of one provider, as registered by `configure_provider()`. Consumers
rarely construct this directly; the field reference lives in the
[Configuration Reference](configuration.md#known-top-level-fields).

| Field | Type | Default | Description |
|---|---|---|---|
| `url` | `str \| None` | `None` | Endpoint base URL. `None` means "use this provider's own default". |
| `timeout` | `int` | `300` | Seconds to wait for a response. |
| `sleep_time` | `int` | `0` | Seconds to sleep before a call, for rate limiting. |
| `extra_options` | `dict` | `{}` | Provider-specific settings, including every unrecognised key. |

### `ProviderInfo`

One usable provider, as returned by [`list_providers`](#list_providers). Frozen.

| Field | Type | Description |
|---|---|---|
| `name` | `str` | Registry name, the value to pass as `provider=`. |
| `local` | `bool` | `True` for a local server or a subprocess, `False` for a cloud endpoint. |
| `requires_api_key` | `bool` | Whether the provider needs a credential. |
| `capabilities` | [`Capabilities`](#capabilities) | What it accepts, as `BaseProvider.capabilities()` reports it. |

### `Capabilities`

What a provider accepts, as its adapter declares it. Returned by
`BaseProvider.capabilities()`, a classmethod, so `get_provider(name).capabilities()` works
for a provider `list_providers()` does not list; carried by [`ProviderInfo`](#providerinfo).
Frozen. A property of the provider, not of a model: a model can still lack what its
provider accepts, which [`ModelInfo`](#modelinfo) may say.

| Field | Type | Default | Description |
|---|---|---|---|
| `file_types` | `frozenset[str]` | required | Attachment classes it carries natively (`image`, `audio`, `video`, `document`). Text is always accepted and never listed. Empty for `script`, which declares nothing. |
| `file_extensions` | `dict[str, frozenset[str]]` | `{}` | For a class whose endpoint decodes only some of its extensions, the ones it takes, for chat and embeddings alike. A class absent here takes every extension. |
| `embedding_file_types` | `frozenset[str]` | `frozenset()` | File classes it can embed beside text. |
| `embeddings` | `bool` | `False` | Whether `get_embedding()` and `get_embeddings()` work. |
| `unload` | `bool` | `False` | Whether it keeps a model resident and can release it. |
| `logprobs` | `bool` | `False` | Whether `call_ai(logprobs=...)` is honoured. |
| `web_search` | `bool` | `False` | Whether `call_ai(web_search=True)` is honoured. |
| `code_execution` | `bool` | `False` | Whether `call_ai(code_execution=True)` is honoured. |
| `spare_gpu` | `bool` | `False` | Whether `spare_gpu=True` is honoured: by every cloud provider, which loads nothing on this machine, and by a local one that can steer where a model loads. |

### `ModelInfo`

One model, as returned by [`list_models`](#list_models). Frozen. Every field after
`provider` is `None` when the provider's listing does not say; treat that as unknown, not
as unsupported.

| Field | Type | Default | Description |
|---|---|---|---|
| `id` | `str` | required | Model identifier, the value to pass as `model=`. |
| `provider` | `str` | required | Registry name of the provider serving it. |
| `display_name` | `str \| None` | `None` | Human-readable name, when supplied. |
| `reasoning` | `bool \| None` | `None` | Whether the model can produce a reasoning trace. |
| `tool_use` | `bool \| None` | `None` | Whether the model supports tool calling. |
| `file_types` | `frozenset[str] \| None` | `None` | Native attachment classes the model accepts. |
| `embeddings` | `bool \| None` | `None` | Whether it is an embedding model. |
| `context_length` | `int \| None` | `None` | Context window in tokens. |

### `LoadedModel`

One resident model, as returned by [`list_loaded_models`](#list_loaded_models). Frozen.
Every field after `provider` is `None` when the server does not report it.

| Field | Type | Default | Description |
|---|---|---|---|
| `id` | `str` | required | Model identifier with its tag, the value to pass as `model=`. A tag built on the same weights is served by this same instance, listed under the name it was loaded with. |
| `provider` | `str` | required | Registry name of the provider holding it. |
| `size` | `int \| None` | `None` | Memory it occupies, in bytes. |
| `vram` | `int \| None` | `None` | The part of `size` in GPU memory, in bytes. `0` on the CPU. |
| `context_length` | `int \| None` | `None` | The context window it was loaded with, in tokens. |
| `expires_at` | `datetime \| None` | `None` | When it is released unless a request reaches it first, timezone-aware. Centuries away under `keep_alive=-1`. |
| `digest` | `str \| None` | `None` | Digest of the tag it was loaded under. |
| `owned` | `bool` | `False` | Whether this process will release it: it is among the models `cleanup()` unloads at exit. `False` for a model another process loaded and for one only reused under `spare_gpu`. |

The property `placement` derives where it sits: `"gpu"`, `"cpu"`, `"split"` across both,
or `None` when the sizes are unknown.

### `AiRequest`

The normalised request handed to a provider adapter. Built by `call_ai()` from its own
arguments; consumers never create one. Exported so that anyone writing an adapter against
`BaseProvider` can type against it. Its fields mirror the `call_ai()` parameters above,
minus `max_retries` and `retry_base_delay`, which belong to the retry wrapper rather than
to the request.

### `BaseProvider`

The abstract base every adapter subclasses. Exported for consumers that call a provider
directly through `get_provider()`, and for anyone implementing an adapter out of tree. Its
class-level `SUPPORTED_FILE_TYPES` declares which file classes the adapter accepts,
`SUPPORTED_EMBEDDING_FILE_TYPES` which ones it can embed, `SUPPORTED_EXTENSIONS` which
extensions of a class its endpoint decodes (empty: all of them), `SUPPORTS_LOGPROBS` whether
`call_ai(logprobs=...)` can be honoured, `SUPPORTS_WEB_SEARCH` whether
`call_ai(web_search=True)` can be, `SUPPORTS_CODE_EXECUTION` the same for
`call_ai(code_execution=True)`, `TOOL_CHOICE_FIELD` whether it translates
`call_ai(tool_choice="none")` into the endpoint's own control (when False, `call_ai()`
leaves the tool definitions out instead), `SUPPORTS_UNLOAD` whether it holds
a model resident at all, `SUPPORTS_EMBEDDINGS` whether `embed()` is implemented, `REMOTE`
whether its models run somewhere other than this machine (a cloud endpoint), and
`SUPPORTS_SPARE_GPU` whether a local adapter acts on `spare_gpu=True` (a `REMOTE` one
honours it without the flag, and one with the flag also accepts a `spare_gpu` keyword on
`warm_up()` and `preload_model()`). The classmethod `capabilities()` gathers what a
consumer needs from these into a [`Capabilities`](#capabilities); read that rather than
the attributes.

`call()` is the only abstract method. `preload_model()`, `warm_up()`, `unload_model()`,
`cleanup()`, `list_models()`, `list_loaded_models()`, `embed()` and `get_embedding()` are
concrete, because "nothing
to load", "nothing to warm up", "nothing to release" and "cannot enumerate" are valid
answers, and an adapter written before any of these hooks existed keeps working unchanged.
The default `list_models()` raises `NotImplementedError`; the default
`list_loaded_models()` returns `[]` when `REMOTE` and raises `UnsupportedOperationError`
otherwise; the default `embed()` raises
`UnsupportedOperationError`, unless the adapter overrides the older
`get_embedding(model, text)`, in which case it is served through that, one text at a time.

## Exceptions

All of them are importable from `unified_ai_client`.

### `NonRetryableError`

Base class for failures that retrying cannot fix. The retry wrapper re-raises these
immediately instead of spending its budget on a request that will fail identically every
time. Catch this to handle every deterministic failure in one place.

### `UnsupportedFileError`

Raised when a file is passed to a provider that has no way to transmit it, for example
audio to `anthropic` or a PDF to `groq`. The message names the path, the detected type,
and what the provider does accept. Subclasses `NonRetryableError` and `ValueError`, so
handlers written before the exception existed keep working.

The caller is expected to route the file elsewhere, convert it, or drop it. Retrying is
pointless.

### `MissingFileError`

Raised when an attachment path does not exist. Subclasses `NonRetryableError` and
`FileNotFoundError`, so existing handlers keep working.

### `FileDecodeError`

Raised when a file classified as text cannot be decoded as UTF-8, meaning its content does
not match its extension. Subclasses `NonRetryableError` and `ValueError`. The caller is
expected to fix the file or attach it as something other than text; the library will not
substitute placeholder content, which a model cannot distinguish from the real thing.

### `ProviderHttpError`

Raised when a provider endpoint answers with an HTTP error status. Subclasses
`urllib.error.HTTPError`, so handlers written before it existed keep working.

`urllib` reports only the status line, so the reason the provider actually gave, which
lives in the response body, used to be lost. This reads that body once and carries what it
found, whatever shape the API uses to report it.

| Attribute | Holds |
|---|---|
| `code` | The HTTP status code, inherited from `HTTPError`. |
| `detail` | The provider's own message, extracted from the body and truncated to a readable length. Falls back to the HTTP reason phrase when the body carried nothing usable. |
| `body` | The raw response body as text. |

`str(exc)` reads `HTTP Error 401: invalid x-api-key` rather than
`HTTP Error 401: Unauthorized`.

Only the three adapters that speak `urllib` raise it: `ollama`, `anthropic` and every
OpenAI-compatible provider. `google` reports failures through its SDK and `script` through
its exit code.

### `NonRetryableHttpError`

A 4xx that will fail identically on every attempt. Subclasses both `NonRetryableError` and
`ProviderHttpError`, so it is caught by a handler for either, and the retry wrapper re-raises
it on the first attempt instead of spending the backoff budget.

Raised for every 4xx except 408, 409, 425 and 429, which are transient by definition and stay
retryable along with the 5xx range. The one 5xx raised as this class is 501 Not Implemented,
which says the server does not do what was asked: Ollama answers it for media sent to an
embedding model without the encoder.

### `ContextLengthError`

An input is longer than the model's context window and truncation is off: raised by
`ollama` when `get_embedding()` or `get_embeddings()` passes `truncate: False`, which
Ollama answers with a 400, or with a 413 when the input fits the context but not the batch
(`num_batch`). Subclasses `NonRetryableHttpError`, so every handler for that
class, `ProviderHttpError` or `urllib.error.HTTPError` still catches it, and it is never
retried.

Ollama embeds a batch in parallel and reports only the first failure, without saying
which input it was, so the error names every input of the request that failed. Embedding
those again with `batch_size=1` finds the one at fault.

| Attribute | Holds |
|---|---|
| `indices` | Positions, in the list passed to `get_embeddings()`, of the inputs of the failing request, in order. `(0,)` for `get_embedding()`. |
| `input_index` | The one position when the request held a single input, otherwise `None`. |

### `UnsupportedOperationError`

Raised when a provider is asked for something it does not offer at all: embeddings on
`anthropic`, `meta`, `groq` or `xai`, a `dimensions` value a provider has no way to
request, `logprobs`, `web_search` or `code_execution` on a provider without them, or a
mode a `script`
declares unsupported (see
[the script protocol](script-protocol.md)). Raised before anything is sent, except for the
script, which is the one that says so. Subclasses `NonRetryableError` and
`NotImplementedError`, which is what those cases raised before, so existing handlers keep
working.

### `EmptyResponseError`

Raised when a provider answers successfully but returns none of what was asked for: an
embeddings response with no vector, or fewer vectors than inputs, most often because the
model is not an embedding model. Subclasses `NonRetryableError` and `RuntimeError`, which
is what was raised before.

### `ModelRefusalError`

Raised when the provider answers successfully but what it returns is a policy refusal
rather than an answer: currently an Anthropic response with `stop_reason: "refusal"`,
whose content is empty or cut off where a safety classifier stopped it. Returning that as
an `AiResponse` would hand back a non-answer that looks like one. Subclasses
`NonRetryableError`: the same request is declined the same way.

| Attribute | Holds |
|---|---|
| `provider` | The provider that declined. |
| `category` | The provider's classification of the refusal, such as `"cyber"`, or `None`. |
| `explanation` | The provider's explanation, or an empty string. |
| `partial_text` | Any text generated before the refusal. |
