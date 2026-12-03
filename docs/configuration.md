# Configuration Reference

Everything that can be configured, key by key. All of it is **optional**: the library
falls back to built-in defaults when nothing is provided.

Configuration is split across two axes that never mix. Credentials are secrets and live in
the environment or in `secrets.json`. Everything else is infrastructure, registered once
per provider through `configure_provider()`.

## API credentials

Only API keys for cloud providers belong here. Server URLs for local providers (Ollama,
LM Studio, llama.cpp) are **not** credentials; register them through
[`configure_provider()`](#provider-settings-configure_provider).

### Precedence

Highest to lowest:

1. Environment variables (`os.environ`): shell, Docker, CI/CD.
2. `secrets.json` in the consuming project's working directory: for local development.

Both sources may coexist. When the same key is present in both, the environment variable
wins, so a deployment can override a checked-out development file without editing it.

Credentials are resolved from `os.getcwd()`, meaning the **consuming project's** working
directory, not the directory this library is installed in.

### Key to environment variable

| `secrets.json` key | Environment variable |
|---|---|
| `google_api_key` | `GOOGLE_API_KEY` |
| `anthropic_api_key` | `ANTHROPIC_API_KEY` |
| `openai_api_key` | `OPENAI_API_KEY` |
| `mistral_api_key` | `MISTRAL_API_KEY` |
| `cohere_api_key` | `COHERE_API_KEY` |
| `meta_api_key` | `META_API_KEY` or `LLAMA_API_KEY` |
| `groq_api_key` | `GROQ_API_KEY` |
| `xai_api_key` | `XAI_API_KEY` |

The local providers (`ollama`, `lmstudio`, `llamacpp`) and `script` take no credentials
and have no row here.

**Via environment variables** (shell / CI/CD / Docker):

```bash
export GOOGLE_API_KEY=your-google-api-key-here
```

**Via `secrets.json`** (copy from [`secrets.json.example`](../secrets.json.example)):

```json
{
    "google_api_key": "your-google-api-key-here",
    "anthropic_api_key": "your-anthropic-api-key-here",
    "openai_api_key": "your-openai-api-key-here",
    "mistral_api_key": "your-mistral-api-key-here",
    "cohere_api_key": "your-cohere-api-key-here",
    "meta_api_key": "your-meta-api-key-here",
    "groq_api_key": "your-groq-api-key-here",
    "xai_api_key": "your-xai-api-key-here"
}
```

> **Add `secrets.json` to each consuming project's `.gitignore`** to avoid leaking credentials.

See also [`.env.example`](../.env.example) for the environment-variable form.

A key in `secrets.json` that no provider reads, such as a misspelt `gorq_api_key`, is kept
but named (never its value) in a `WARNING` log record. Keys starting with `_` are comments
and are not reported.

### Missing credentials, and the proxy escape hatch

A cloud provider called without its key raises `ValueError` naming the key it wants, rather
than sending an unauthenticated request. The one exception is when you set an explicit `url`
via `configure_provider()`: that means you have pointed the adapter somewhere other than the
vendor's own endpoint, so no credential is required. `google` is the exception to the
exception: its SDK resolves the endpoint itself, ignores `url`, and always wants its key.
The escape hatch is what makes it possible to drive
a local OpenAI-compatible server through the `openai` adapter:

```python
configure_provider("openai", url="http://localhost:11434")    # Ollama's /v1 endpoint
call_ai(provider="openai", model="gemma4:12b", prompt="...")  # no OpenAI key needed
```

## Provider settings: `configure_provider()`

Controls server URLs, timeouts, rate-limit delays, and provider-specific options such
as `context_size` or `repeat_penalty`. Call this once at application startup for
any setting that should not change per-call:

```python
from unified_ai_client import configure_provider

# Ollama on a remote host with a custom context window
configure_provider(
    "ollama",
    url="http://192.168.1.5:11434",
    timeout=240,
    context_size=8000,
    repeat_penalty=1.2,
)

# Google with rate-limiting delay
configure_provider("google", sleep_time=3)
```

Calls are **merge-based**: only the fields you pass are updated, and previously registered
values for other fields survive. Each call invalidates the cached provider instance for
that name, so the next call builds a fresh one with the new settings.

`None` resets a field to the provider's default: `context_size=None` removes the
registered value, so nothing is sent and the server decides; `timeout=None` restores
`300`; `url=None` restores the provider's own endpoint. A `null` in `config.json` means the
same, "not set".

Per-call `extra_options` in `call_ai()` always take precedence over values registered here.
A `None` there is "not set for this call", so the registered value stays in charge.

### Known top-level fields

These three are typed attributes. Everything else is a provider-specific setting and is
forwarded to the API payload.

| Field | Type | Default | Description |
|---|---|---|---|
| `url` | `str` or `None` | `None` | Base URL of the endpoint. `None` means "use this provider's own default", listed below. An explicit value is always honoured as given. |
| `timeout` | `int` | `300` | Seconds to wait for a response. Applies to generation, warm-up, preload and embeddings alike; a `timeout` passed to `call_ai()` or `get_embedding()` overrides it for that call. Two exceptions: Ollama's `unload_model()` waits 30 seconds of its own, and `google` ignores it for `warm_up()` and `list_models()`. |
| `sleep_time` | `int` | `0` | Seconds to sleep before a request, for rate limiting. Applied once per `call_ai()` or `get_embedding()`, and once per batch of `get_embeddings()`, before the retry loop, so retries do not multiply it. |

### Default endpoint per provider

Used whenever `url` is left unset.

| Provider | Default URL |
|---|---|
| `ollama` | `http://localhost:11434` |
| `lmstudio` | `http://localhost:1234` |
| `llamacpp` | `http://localhost:8080` |
| `openai` | `https://api.openai.com` |
| `anthropic` | `https://api.anthropic.com` |
| `mistral` | `https://api.mistral.ai` |
| `cohere` | `https://api.cohere.ai/compatibility` |
| `meta` | `https://api.meta.ai` (Meta's Model API) |
| `groq` | `https://api.groq.com/openai` |
| `xai` | `https://api.x.ai` |
| `google` | not applicable, the SDK resolves the endpoint |
| `script` | not applicable, `model` is the script path |

### Provider-specific options

Any keyword that is not `url`, `timeout` or `sleep_time` is collected into
`extra_options` and forwarded to the provider. Unknown keys are not rejected, which is
what lets a provider gain an option without a code change here. The ones with defined
behaviour:

| Option | Providers | Default | Description |
|---|---|---|---|
| `context_size` | `ollama`, `script` | unset | Context window in tokens, sent as `num_ctx` on Ollama and in the `preload` payload on `script`. Prefer setting it through `preload_model()`, so Ollama allocates VRAM once instead of reloading on the first call. |
| `keep_alive` | `ollama`, `script` | unset | How long the model stays resident once idle. A number is seconds, `0` unloads it, `-1` keeps it resident indefinitely; a string is a Go duration such as `"15m"`. Set here on `ollama` it governs every call, warm-up, preload and embedding; on `script` it reaches the `warm_up` and `preload` modes, the only ones that carry the field. `warm_up()` and `preload_model()` also take it per call, and so does the `extra_options` of any call, `get_embedding()` and `get_embeddings()` included. Unset, nothing is sent and the server's own default applies (`OLLAMA_KEEP_ALIVE`, five minutes unless changed). |
| `max_tokens` | all | unset | Response length cap, mapped per provider (`num_predict` on Ollama, `max_output_tokens` on Google). Also a per-call argument, which wins. Unset, nothing is sent, except on `anthropic`, whose API requires the field and so receives `8192`. |
| `max_output_tokens` | `google` | unset | Google's own name for `max_tokens`, accepted as an alias. |
| `use_generate` | `ollama` | `False` | Routes to `/api/generate` instead of `/api/chat`. That endpoint carries one prompt with its attachments, a system prompt and the `thinking` flag, and returns the trace separately as `/api/chat` does. It has no place for tools, tool results or message history: passing any of them together with `use_generate=True` raises `NonRetryableError` rather than dropping them silently. It is also the only way to send the completion-only fields below. |
| `disable_safety` | `google` | `False` | Turns off Gemini's safety filters. |
| `upload_poll_timeout` | `google` | `15` | Seconds to wait for an uploaded file to reach the `ACTIVE` state before giving up. |
| `task_type` | `google` | unset | Embedding task type, passed to `embed_content`. Refused by `gemini-embedding-2`, which takes the task as a text prefix instead. |
| `output_dimensionality` | `google` | unset | Embedding vector size, passed to `embed_content`. The `dimensions` argument of `get_embedding()` wins over it. |
| `top_k`, `top_p` | all | unset | Sampling parameters. Also per-call arguments, which win. Unset, nothing is sent and the provider's own default applies. |
| `temperature` | all | unset | Sampling temperature. Also a per-call argument, which wins. Unset, nothing is sent and the provider's own default applies. |

The library invents no sampling or residency value of its own: a lever that neither the
call nor the configuration sets is left off the request, so the provider's default, and on
a local server the model's own preset, stays in charge. `script` is the one place the
field still travels, as `null`, because its protocol keeps every field present.

Anything else is passed through verbatim to the provider payload. On Ollama that means it
lands inside the `options` object, which is how a model-specific knob such as
`repeat_penalty` or `mirostat` reaches the model without the library needing to know it
exists.

Ollama is the one provider with two places a key can go, because its request has a
top-level body and a nested `options` object for model parameters. A key that names a
request-level field of the endpoint in use goes into the body instead of `options`:

| Endpoint | Request-level fields |
|---|---|
| `/api/chat` (default) | `format`, `think`, `truncate`, `shift`, `logprobs`, `top_logprobs` |
| `/api/generate` (`use_generate=True`) | the above, plus `raw`, `suffix`, `template`, `context` |
| `/api/embed` (`get_embedding()`) | `truncate`, `dimensions` |

These are merged last, so `{"think": "high"}` overrides the `True` that `thinking=True`
produces, and a JSON schema in `format` replaces the plain `"json"` of `format_json=True`.
A completion-only field (`raw`, `suffix`, `template`, `context`) on a chat request raises
`NonRetryableError`, since dropping a `suffix` would change the answer rather than degrade
it. Embedding fields on a chat request, and the reverse, are not sent, and are named in a
`DEBUG` log record.

`/api/embed` takes model options too, but only from the call: the `extra_options` of
`get_embedding()` or `get_embeddings()` reach its `options` (`context_size` as `num_ctx`),
while those registered for `ollama` do not, because they are written for the chat model.
That is what lets an embedding model run on the CPU beside a chat model on the GPU, with
`extra_options={"num_gpu": 0}` on each embedding call; registering `num_gpu=0` would move
the chat model to the CPU as well. The request-level fields of the table (`keep_alive`
included) are read from both layers.

The options above are the reverse case: the library owns their meaning, and the
`Providers` column says which adapter reads each one. An adapter that does not own an
option drops it rather than forwarding it, because a name this library defined is not a
field any endpoint has. Setting `context_size` on `groq`, for instance, changes nothing
instead of putting an unknown field in the request body. Every dropped key is named in a
`DEBUG` log record, so a configuration shared between providers stays quiet by default.

`google` is the one exception to the passthrough. Its SDK takes a typed configuration
object that rejects unrecognised fields, so instead of forwarding anything it accepts a
named list: `response_schema`, `stop_sequences`, `presence_penalty`, `frequency_penalty`
and `seed`. An option outside that list and outside the table above does not reach Gemini,
and is named in a `WARNING` log record on every call.

`google` also pins the API version of the Gemini Developer API to `v1beta`, whatever the
installed `google-genai` defaults to. From `google-genai` 3.0 the SDK's own default is
`v1`, where Gemini 2.5 models accept no thinking configuration, JSON mode, function
calling or search, and the `-latest` aliases are not served. To choose another version,
set `GOOGLE_GENAI_API_VERSION` in the environment, which the library then leaves to the
SDK. Vertex AI, selected through `GOOGLE_GENAI_USE_VERTEXAI`, keeps its own default.

## Sharing the library between projects

Provider configuration, cached provider instances, the list of loaded models and the files
uploaded to Google and Anthropic all live at module level, so their scope is the Python
process.

### Two projects in one process

When project A imports project B and both call this library, there is a single copy of that
state and both see it:

| Shared state | Effect |
|---|---|
| `configure_provider()` settings | The last call wins for both. Options merge key by key, so a `timeout` or `url` set by B silently applies to A's calls. |
| Cached provider instances | Built once, with the credentials found in the working directory at that moment. A second `secrets.json` with other keys is ignored until the instance is evicted. Environment variables still take precedence over the file. |
| `cleanup()` | Unloads every model and deletes every Google and Anthropic upload tracked in the process, including those the other project still needs. The next call pays the reload or re-upload. |
| `set_verbosity()` | There is one logger, so the last setting wins. |

A project meant to be imported by others should not call `configure_provider()`,
`set_verbosity()` or `cleanup()`, and should pass per-call overrides through `extra_options`.
The application at the top owns configuration and cleanup. `cleanup(unload_models=False)`
leaves loaded models in place.

### Two projects in separate virtual environments

Each process has its own copy of the library, so configuration, credentials and cleanup
never cross. Only what lives outside the process is shared:

- A local server (Ollama, LM Studio, llama.cpp) is one resource for both. Each process
  unloads only the models it loaded itself, but a model unloaded by one is reloaded on the
  other's next request, and two large models may not fit in memory together.
- Cloud rate limits and quotas are per API key. `sleep_time` is applied per process and
  does not coordinate between them.
- With editable installs pointing at the same source directory, the fallback `config.json`
  described below is the same file for both.

## `config.json`, the file-based fallback

Settings can also be written to a `config.json` shipped inside the library directory,
which is read only for providers that `configure_provider()` was never called for. It
exists for backwards compatibility; new code should configure providers in code.

Resolution order, highest first:

1. `configure_provider()`, called programmatically.
2. `config.json` inside the library directory (git-ignored).
3. The built-in `ProviderConfig` defaults listed above.

[`config.json.example`](../config.json.example) documents the shape with example values;
they are not the built-in defaults, which are the ones listed above. An explicit `url` in
it is not neutral either: it disables the missing-key check described at the top. A file
or a section that is not a JSON object falls back to the defaults with a `WARNING` log
record, like a file that does not parse.
