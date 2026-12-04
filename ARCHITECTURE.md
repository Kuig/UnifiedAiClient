# Architecture

## The problem

A project that talks to language models ends up talking to several of them: a local one
during development, a cheap cloud one in bulk, an expensive one where quality matters, and
sooner or later a second vendor because the first had an outage. Each of those speaks a
different dialect. They disagree on where the system prompt goes, on how an image is
attached, on what a reasoning trace is called, on whether token counts come back at all.
So the switching cost is not the API key, it is the pile of per-provider branches that
accumulates in the calling code.

`UnifiedAiClient` removes that pile. One function, `call_ai()`, takes a provider name and
returns the same `AiResponse` whatever answered. The dialects stay inside the library,
one adapter per provider, and the consuming project never learns them.

The second constraint is dependency weight. A library that unifies twelve providers by
importing twelve SDKs has moved the problem rather than solved it: the install becomes
minutes long, the transitive tree becomes a maintenance surface, and a version conflict in
any one SDK breaks a project that never used that provider. Here, exactly one runtime
dependency exists, `google-genai`, and only the Google adapter imports it. Every other
provider speaks HTTP through `urllib` from the standard library.

## Codemap

### Project layout

```
unified_ai_client/
├── __init__.py           # Public API exports
├── client.py             # call_ai(), get_embedding(s)(), warm_up(), preload_model(), list_*models() facade
├── registry.py           # get_provider(), configure_provider(), list_providers(), list_loaded_models(), cleanup(), the four registries
├── models.py             # AiRequest, EmbeddingRequest, AiResponse, Capabilities, LoadedModel, ProviderConfig dataclasses
├── file_utils.py         # classify_file, validate_files, encode_file_base64, ...
├── exceptions.py         # NonRetryableError and its family, ProviderHttpError, ContextLengthError, ModelRefusalError
├── config.py             # load_secrets(), load_config() (utility)
├── http.py               # Shared urllib transport + HTTP error classification
├── retry.py              # Exponential backoff
├── silence.py            # silence_sdks()
├── verbosity.py          # set_verbosity()
└── providers/
    ├── base.py           # BaseProvider ABC
    ├── google.py         # Google AI (Gemini): upload caching, thinking, cleanup
    ├── ollama.py         # Ollama: urllib, images[], context_size, /api/ps and spare_gpu
    ├── openai_compat.py  # Base for OpenAI-compatible APIs
    ├── openai.py         # OpenAI: native PDF blocks, embedding dimensions
    ├── anthropic.py      # Anthropic: urllib, Files API uploads, thinking, cleanup
    ├── mistral.py        # Mistral (OpenAI-compatible)
    ├── cohere.py         # Cohere (OpenAI-compatible)
    ├── meta.py           # Meta Model API (OpenAI-compatible)
    ├── groq.py           # Groq (OpenAI-compatible)
    ├── xai.py            # xAI (OpenAI-compatible)
    ├── lmstudio.py       # LM Studio (OpenAI-compatible)
    ├── llamacpp.py       # llama.cpp: OpenAI-compatible, audio and video, thinking mapping
    └── script.py         # External script via stdin/stdout JSON
```

### The entry layer

Two modules, split along one rule: a function that reaches into a registry directly lives in
`registry.py`; a function that only ever reaches one *through* `get_provider()` /
`_register_cleanup()` / `_record_loaded()` / `configure_provider()` lives in `client.py`. A
consumer never has to know the split exists: `unified_ai_client/__init__.py` re-exports both
halves under the same public names it always has.

**`registry.py`** holds `get_provider()`, `configure_provider()`, `cleanup()`, `unload_model()`,
and the four registries behind them: one mapping a provider name to its registered
configuration, one caching the built provider instance, one recording which models a local
provider currently holds resident, and one naming every provider built in the process. It also
holds `_PROVIDER_SPECS`, the table `get_provider()` dispatches from: for each registry name, the
provider's module path, class name, and the secrets key it needs, if any. The class is imported
lazily via `importlib`, so resolving `"ollama"` never pulls in Google's SDK, and only the one
secret a provider actually needs is looked up, not all of them.

`list_providers()` also lives here, because it walks `_PROVIDER_SPECS` itself instead of going
through `get_provider()`. It decides availability without building anything: a cloud provider by
its credential (or an explicit `url`), a local server by a one second probe of the path named in
the adapter's `PROBE_PATH`, and `script` not at all, having nothing to check. A provider that
fails the test is never imported, so a machine with no Google key never loads Google's SDK.
`list_models()` is the opposite case and lives in `client.py`: it reaches the provider only
through `get_provider()`. `list_loaded_models()` lives here although it goes through
`get_provider()`, because it also reads the set of models `cleanup()` will release, to tell
the caller which resident models are its own.

One invariant runs through the model listing: **`None` means unknown, never `False`.** An
endpoint such as `/v1/models` reports an id and nothing else, and filling the gaps from model
names would age as fast as the catalogue. A capability is set only when the provider said it
(Ollama's `/api/show`, Google's SDK object) or when the library holds the knowledge itself
(Anthropic, where it is uniform across the line). Errors from a listing propagate for the same
reason: an empty list would read as an account with no models.

All four registries live at module level rather than on the provider instances, and that is
load-bearing rather than incidental. `configure_provider()` evicts the cached instance, so
anything kept on the instance is silently lost the moment a consumer reconfigures. The
resident-model set and the uploaded-file caches of Google and Anthropic all have to outlive
that eviction, or the resource they track is leaked with nothing left holding a reference to
release it.

The fourth registry exists because surviving the eviction is only half the problem. `cleanup()`
walks providers by name and resolves each one through `get_provider()`, rebuilding whatever was
evicted, because a set of live references is not enough: something has to still be asked to
release them.

**`client.py`** holds the functions a consumer actually calls day to day: `call_ai()`,
`get_embedding()` and `get_embeddings()`, `warm_up()`, `preload_model()`. `call_ai()` and the
two embedding functions do the same four things and delegate the rest. Each packs its arguments
into a request object (`AiRequest`, `EmbeddingRequest`), resolves a cached provider through
`get_provider()`, sleeps for the rate-limiting interval if one is configured, and invokes the
provider through the retry wrapper; the sleep, the timeout resolution and the retry call are
one set of private helpers they share, so neither can drift from the other. They do not know
what an image is, which provider supports reasoning, or how a tool call is spelled, and they do
not know how the registries they ask `get_provider()` to consult are shaped either.

The two request kinds stay two functions on purpose, rather than a `mode` argument on
`call_ai()`: they return different types (`AiResponse`, a vector), and almost none of the
generation parameters mean anything to an embedding.

`models.py` holds the dataclasses that cross those boundaries: `AiRequest` and
`EmbeddingRequest` going in, `AiResponse` coming out, `ProviderConfig` describing a provider's
registered settings, and the tool-calling triple `ToolDefinition`, `ToolCall`, `ToolResult`.

### The provider layer

Every adapter subclasses `BaseProvider` and implements the same contract: take an
`AiRequest`, produce an `AiResponse`; and, where it serves embeddings, take an
`EmbeddingRequest` in `embed()` and produce one vector per input. The twelve of them fall
into three families.

`BaseProvider` is not only that contract: it also holds what all twelve would otherwise
each write for themselves. Merging config-level and call-level options, resolving a common
lever across its three sources, deciding which options may travel to an endpoint at all,
splitting attachments into inlined text and native blocks, estimating how an aggregate
token count divides between a thinking trace and an answer. Each of those had been copied
between three and five times, and two of them had already drifted into behaving
differently in different copies before being consolidated.

**The OpenAI-compatible family** is the workhorse. `OpenAiCompatProvider` implements the
whole `/v1/chat/completions` conversation: message assembly, file blocks, tool schemas,
reasoning parameters, response parsing. Seven providers (`mistral`, `cohere`, `meta`,
`groq`, `xai`, `lmstudio`, `llamacpp`) subclass it in about a dozen lines each, setting
little more than a default URL and whether the endpoint wants a key; a path prefix and a
reasoning hook cover the endpoints that differ there. `openai` itself adds one override,
for its native PDF content block. A bug fixed in the base class is a bug fixed for eight
providers.

**The bespoke adapters** are the three whose APIs are not OpenAI-shaped. `google` uses the
`google-genai` SDK, uploads attachments through the Files API and polls them to the
`ACTIVE` state, and keeps an upload cache so the same file is not sent twice. It pins the API version rather than
inheriting the SDK's default, because that default changed under it once (`v1beta` to
`v1` in `google-genai` 3.0) and turned off most of what the adapter sends on Gemini 2.5.
Embeddings are the one path that never uploads: `embed_content` does not read Files API
references, so media travel inline. And since the SDK raises errors of its own rather
than going through `http.py`, the adapter maps the settled ones onto subclasses that are
also `NonRetryableError`, by the same status rule. `ollama` speaks the native `/api/chat`
endpoint, which carries images in a single `images[]` field and maps `context_size` to
`num_ctx` and `max_tokens` to `num_predict`. `anthropic` speaks `/v1/messages` over
`urllib`, and uploads attachments through its Files API into a cache of the same kind as
Google's. With code execution on, the same uploads also go into the sandbox container,
which is why the attachment rules there depend on the request and not only on the class
of the file: a file the code can open is a file the request can honour.

All three of the HTTP-speaking families keep `_post` and `_get` as their own methods, but
those are now thin wrappers: they resolve the URL, add their authentication headers through
`_auth_headers()`, and hand the rest to `http.py`. The wrappers stay because the test suite
intercepts the transport by patching them, and because the three signatures genuinely
differ, `anthropic` posting to a single fixed path.

**The script provider** spawns an arbitrary executable and exchanges JSON over stdin and
stdout, dispatching on a `mode` field. It turns any program into a provider, which is how
a mock, a local binary or a bespoke inference pipeline gets used without changing the
calling code. The wire format is a public contract, documented in the script protocol
reference under `docs/`.

### The support layer

`file_utils.py` classifies an attachment by extension into `image`, `audio`, `video`,
`text`, `document` or `unknown`, validates a list of paths against what a provider declares it
accepts, encodes to base64, and wraps text attachments in delimited blocks. Every adapter
branches on the classification it returns, which is why adding a file type starts here.
The classifier and the validator are also public, so a consumer can apply the same rules
before a call that the adapters apply during one.

One of those helpers deserves naming here, because it encodes a rule rather than a
convenience. `_LIBRARY_OPTION_KEYS` lists every option key this library assigns a meaning
to, and each adapter declares in `_CONSUMED_OPTION_KEYS` which of them it reads. An option
inside that namespace is consumed by its owner and dropped by everyone else; an option
outside it is provider-specific and forwarded untouched. The split is what keeps
`extra_options` able to carry both a knob the library has never heard of and a setting the
library defined itself, without either being mistaken for the other.

`config.py` resolves credentials and loads JSON config into dataclasses. `http.py` is the
single urllib transport the three HTTP adapters share: it builds the request, parses the
response, and turns an error status into a typed exception with the provider's own message
read out of the body. Classifying which statuses are worth retrying lives there and only
there, so the answer cannot differ between adapters. `retry.py` implements the exponential
backoff. `exceptions.py` holds the deterministic failures.
`silence.py` quiets third-party SDK loggers; `verbosity.py` attaches or removes the
library's own console handler and is deliberately decoupled from it: raising the library's
verbosity must not undo the SDK silence a caller asked for explicitly.

## Boundaries

### Configuration layering

Two axes are kept deliberately apart, because they have different lifetimes.

**Stateful infrastructure** is registered once, at application startup, through
`configure_provider()`: the endpoint URL, the network timeout, the rate-limiting delay,
and provider-specific settings such as `context_size` or `keep_alive`. These describe the
connection, not the question. They are cached along with the provider instance, and
resolved credentials are cached with them, so a high-frequency caller does not re-read a
config file or rebuild a client per request. The registries behind that cache are
thread-safe: concurrent configuration of different providers is fully safe, and of the
same provider is safe but last-writer-wins. A local model's context size belongs here
specifically because changing it at call time would force the model to reload and
reallocate GPU memory.

**Stateless per-call parameters** go to `call_ai()` on every invocation: `temperature`,
`top_k`, `top_p`, `max_tokens`, `format_json`, `thinking`, and an `extra_options`
dictionary that overrides any config-level value of the same key. These describe the
question, not the connection.

The library keeps **no conversation state**. It does not track history, context or
previous requests. The consuming project owns its chat history and passes the whole of it
in `messages` on every call. That is what makes a provider instance safely shared and
makes two concurrent calls to the same provider independent.

### The consumer boundary

What crosses out of the library is `AiResponse` and the typed exceptions, and nothing
else. No provider object, no SDK type, no raw payload. A consumer that pattern-matches on
a provider name has reintroduced the problem the library exists to remove.

## Invariants

These hold across every adapter. They are invisible in any single file, and they are the
first thing an edit breaks.

**Rate limiting lives in `client.py` and nowhere else**, in the one helper `call_ai()` and
the embedding functions share. The sleep happens once per request, before the retry
wrapper, and therefore not once per attempt; a `get_embeddings()` split into batches sends
one request per batch. No provider sleeps on its own. Move
it inside the retry loop and a rate-limited provider silently triples its own latency.

**A provider reads its configuration once.** Each HTTP adapter resolves its base URL in
its constructor, from the configured URL or its own default, and never touches the config
object again. Writing a resolved default back into that object corrupts the registered
configuration for everyone holding it.

**A URL that was configured explicitly is honoured exactly.** There is no sentinel value
that means "unset" and also happens to be a real address. An explicitly configured
endpoint is never redirected to a vendor default, even when it matches another provider's.

**An explicit URL suppresses the missing-credential error.** Pointing a cloud adapter at
an address of your own is read as "this is a proxy or a gateway", which may legitimately
need no key. This is deliberate, and it is what lets a local OpenAI-compatible server be
driven through the `openai` adapter. `google` is outside the rule: its SDK picks the
endpoint itself and always needs the key.

**Text attachments are always accepted; everything else must be native or the call is
refused.** No provider has a content block for a `.md` or a `.csv`, so text is inlined
into the prompt in delimited blocks. Every other kind of file needs a native mechanism,
and a provider that lacks one raises rather than improvising. The library once did
improvise, reading unsupported files as text and substituting a placeholder when the
decode failed; an audio file then reached the model as the literal string
`[File could not be read as text]`, and the model answered as though it had heard the
recording. A refused call is recoverable. A confidently wrong one is not.

**Deterministic failures are not retried.** Everything under `NonRetryableError` is
re-raised immediately by the retry wrapper. An unsupported attachment or a missing path
fails identically on every attempt, so spending the backoff budget on it only delays the
error the caller needs to see.

**When `tool_results` are present, the prompt is not re-appended.** The consumer is
expected to have placed the original user turn in `messages` already, so appending it
again would duplicate it. Nor is an empty one appended after a history that carries the
conversation on its own. Every adapter decides this through the same base-class rule,
and message assembly must keep going through it.

**A provider's own reply survives the round trip.** `AiResponse.message` keeps the
provider-native message under `provider_state`, and the same adapter replays it untouched
on the next call: Claude's signed thinking blocks and Gemini 3's thought signatures are
required back on a tool loop, and no canonical field can carry them. Another adapter
ignores the state and reads the canonical fields, so a history stays portable.

**A model this process did not load is never released by it.** Under `spare_gpu`, a
model already in memory is reused as it is, and it is not recorded for `cleanup()`: it
belongs to whoever loaded it, typically the caller of the tool this library runs in, and
unloading it at exit would evict exactly the model the flag exists to spare. The decision
is taken again before each attempt, in `client.py`, which alone touches the registry; the
adapter only translates the plan into its request.

**Only the Google adapter imports an SDK.** Every other provider uses `urllib`. The
absence of a dependency tree is the library's main selling point, so a new provider that
needs a vendor SDK needs a conversation first.

## Cross-cutting concerns

**Retry and backoff.** Every provider call goes through the same wrapper: exponential
backoff, all exceptions retryable except the deterministic ones. Providers contain no
retry logic of their own.

**Errors.** `UnsupportedFileError` and `FileDecodeError` subclass both `NonRetryableError`
and `ValueError`; `MissingFileError` pairs `NonRetryableError` with `FileNotFoundError`;
`NonRetryableHttpError` pairs it with `urllib`'s `HTTPError`; `UnsupportedOperationError`
with `NotImplementedError`; `EmptyResponseError` with `RuntimeError`. The second base in
each pair keeps handlers written against the old plain-exception behaviour working.
`ContextLengthError`, an over-long embedding input, is a `NonRetryableHttpError` itself.
`ModelRefusalError`, for a policy refusal that arrives as a successful response, has only
the first. Any future deterministic failure belongs under the same base.

**Credentials.** Resolved when a provider instance is first built, from environment
variables first and a `secrets.json` in the consuming project's working directory second.
The check for a missing key fires at request time rather than at construction, because
providers are built eagerly, long before anyone knows whether a request will follow.

**Resource lifecycle.** Two kinds of resource outlive a single call. Google and Anthropic
hold remote files: uploads go into a module-level cache that both `warm_up()` and `call_ai()`
read, and `cleanup()` deletes them to free cloud quota, together with the files Anthropic's
code execution produced. An Anthropic file never expires on its own, so there the deletion
is the only thing that frees it. Ollama and scripts hold a local model in
memory: `call_ai()`, `warm_up()`, `preload_model()` and the embedding functions record what they
loaded (under `spare_gpu`, only what they really loaded), and `cleanup()` unloads it to
free VRAM. Cleanup is registered with `atexit` on the
first of those calls, so a process that warms up and then crashes still releases both. That
`atexit` guarantee is what makes an indefinite residency a policy rather than a leak: the
caller can pin a model for as long as it needs one, because normal exit, an unhandled
exception and a Ctrl+C all end with the model released.

**Warm-up.** Every provider pays some cost once per process: an SDK import, a client
construction, a TLS handshake, a model load, a file upload. Without `warm_up()` all of it
lands on whichever call runs first, which makes that call look slow purely for going
first. Warming up must not consume generation tokens, so cloud providers use a free
metadata request. LM Studio and llama.cpp are the deliberate exception: both load models
lazily on first inference, so a metadata request would leave the cost exactly where the
warm-up was meant to remove it, and they send a one-token completion instead.

**Logging.** Each provider module owns a logger named after itself. The library never
configures the root logger, and `silence_sdks()` exists so that a consumer can quiet noisy
third-party SDKs without doing so either.
