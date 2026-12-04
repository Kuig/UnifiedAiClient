# Warm-up, Residency and Cleanup

Four calls that bracket the work `call_ai()` does: one prepares the channel, one pins a
local model in memory, one releases a model, one releases everything still held.

## Warm-up (all providers)

Every provider charges some costs exactly once per process: importing an SDK,
building a client, the DNS and TLS handshake, loading a model, uploading a file.
Without a warm-up, all of it lands on whichever `call_ai()` happens to run first.
That first call then looks slow purely because it went first, which matters as
soon as you are measuring or comparing timings.

```python
from unified_ai_client import warm_up

warm_up("google", "gemini-3.8-flash", file_paths=["paper.pdf"])

# The upload, the TLS handshake and the client construction are already paid for.
response = call_ai(
    provider="google",
    model="gemini-3.8-flash",
    prompt="Summarize the attached paper.",
    file_path=["paper.pdf"],
)
```

What each provider does:

| Provider | Strategy | Consumes tokens |
|---|---|---|
| `google` | Builds the client, issues a free `models.get` metadata request, uploads `file_paths` | No |
| `ollama` | Loads the model through Ollama's own warm-up request | No |
| `lmstudio`, `llamacpp` | Sends a one-token completion | No (see the note below) |
| `openai`, `mistral`, `cohere`, `meta`, `groq`, `xai` | Free `GET /v1/models` | No |
| `anthropic` | Free `GET /v1/models`, uploads `file_paths` to the Files API | No |
| `script` | Sends `mode: "warm_up"` to the script | Depends on the script |

> [!IMPORTANT]
> LM Studio and llama.cpp are the one exception to "warm-up is free". Both load
> a model lazily on first inference, so a metadata request would return instantly
> and leave the load cost exactly where `warm_up()` is meant to remove it. They
> therefore send a real one-token completion. Against the local servers these
> providers are built for, this is free. If you have pointed either of them at a
> paid remote endpoint, that request is billable.

`warm_up()` also takes `keep_alive` and `timeout`, which is what lets a caller pin a model
for exactly as long as it is needed without reconfiguring the provider for the whole
process:

```python
from unified_ai_client import warm_up, unload_model

warm_up("ollama", "gemma4:12b", keep_alive=-1, timeout=600)
...
unload_model("ollama", "gemma4:12b")
```

`keep_alive` accepts a number of seconds, `0` to unload once idle, `-1` to stay resident
indefinitely, or a Go duration string such as `"15m"`. When it is omitted, whatever was
registered via `configure_provider()` applies, so a warm-up and the calls that follow it
always agree on the residency; when nothing was registered, nothing is sent and the
server's own default applies. Only `ollama` and `script` have a residency concept; the
rest accept the argument and ignore it.

Note that the residency timer is an idle countdown that starts when a request *finishes*,
not a budget for the request. A model serving a call is never evicted mid-wait.

On Ollama every request resets that timer to whatever it carries. A request carrying no
`keep_alive` leaves the timer of a model already loaded as it was, and gives a model it
loads the server default (verified on 0.40.19). A `keep_alive=-1` passed only to
`warm_up()` therefore lasts until the first `call_ai()` that sends another value, which
any value registered through `configure_provider()` is. To pin a model for the whole
session, register the value instead:

```python
configure_provider("ollama", keep_alive=-1)
```

`warm_up()` never raises. A failed warm-up is a missed optimisation, not an error, so it
returns `False` and lets the `call_ai()` that follows report the real problem through its
own retries. It is safe to call on every provider without checking first: where there is
nothing to warm up, it is a free no-op. Call `get_provider(...).warm_up(...)` directly if
you want the exception instead.

## Model preloading (Ollama)

`preload_model()` pre-loads a model into GPU/CPU memory and registers its settings so they
propagate automatically into all subsequent `call_ai()` calls:

```python
from unified_ai_client import preload_model

preload_model(
    provider="ollama",
    model="gemma4:e2b",
    keep_alive="15m",                             # omit to use the configured value
    context_size=8000,                            # allocates VRAM with correct num_ctx
    extra_options={"repeat_penalty": 1.2},        # any other provider-specific setting
)
```

Passing `context_size` here (rather than in each `call_ai()` call) is important:
Ollama allocates the context window once at preload time. If a different `num_ctx`
value arrives at the first `call_ai()`, Ollama reloads the model and reallocates VRAM.

For providers that do not support preloading (Google, Anthropic, OpenAI, and the rest)
the warm-up part is a no-op, but any provided `context_size` / `extra_options` are still
registered and will apply to `call_ai()` calls.

An embedding-only model (`bge-m3`, EmbeddingGemma) is loaded through `/api/embed` instead,
since `/api/chat` refuses it before loading anything; `warm_up()` does the same. Only the
`context_size` and `extra_options` given here reach that load, as on an embedding call.
Registering them still applies to every `ollama` call, though, so to keep an embedding
model on the CPU beside a chat model on the GPU, preload it through the provider, which
registers nothing, or skip the preload and let the first embedding call load it:

```python
from unified_ai_client import get_provider

get_provider("ollama").preload_model("bge-m3", "30s", extra_options={"num_gpu": 0})
```

## Releasing a model

`unload_model()` is the counterpart to `preload_model()`. On Ollama it sends the request
`ollama stop` sends, expiring the model's idle timer immediately:

```python
from unified_ai_client import unload_model

unload_model("ollama", "gemma4:12b")
```

Doing this through the library rather than through the `ollama` CLI has two advantages:
nothing needs the `ollama` binary on the PATH, and it reaches whichever server the
provider is configured for, including a remote one or a non-default port, where the CLI
would talk to the wrong server.

Like `warm_up()`, it never raises. Failing to free VRAM is not a reason to bring down the
caller, and the next request simply reloads the model.

Its timeout defaults to a deliberately short value rather than to the provider's
configured one. The request goes through the same queue as a generation, so it waits
behind whatever is already running, and an unload that cannot get through must not stall
the process for the minutes a generation timeout allows.

## Which one to call

| | `preload_model()` | `warm_up()` | `unload_model()` |
|---|---|---|---|
| What it does | Pins a model in resident memory | Prepares the whole channel: client, connection, authentication, and on Google and Anthropic the uploaded files | Releases a resident model |
| Where it works | Ollama, and scripts that implement it | Every provider | Ollama, and scripts that implement it |
| Also does | Registers `context_size` / `extra_options` for later calls | Nothing persistent beyond the warmed resources | Drops the model from the set `cleanup()` drains |

## Sharing the GPU with a caller

A tool built on this library may itself be called by a model running on the same Ollama
server, on the same GPU. Loading the tool's own model there can evict the caller's, which
then has to reload, or exhaust the VRAM. `spare_gpu=True` asks for the opposite, call by
call:

```python
from unified_ai_client import call_ai, warm_up

warm_up("ollama", "gemma4:e2b", spare_gpu=True)
response = call_ai("ollama", "gemma4:e2b", "Summarize this.", spare_gpu=True)
```

`call_ai()`, `get_embedding()`, `get_embeddings()`, `warm_up()` and `preload_model()` all
take it. It is an argument rather than a setting because the state of the GPU changes from
one call to the next. Before each attempt, retries included, the library reads `/api/ps`
and picks one of three outcomes:

| The requested model is | What is sent |
|---|---|
| Already in memory, on the GPU or the CPU | The resident `num_ctx` back, no `num_gpu` and no `keep_alive`; the other load options (`num_batch`, `num_thread`, ...) as this process loaded the instance, or none if another process did: the instance is used where it is, as it is |
| Not in memory, while another model holds GPU memory | `num_gpu: 0`, so it loads on the CPU only |
| Not in memory, with nothing on the GPU | A normal load, since there is nobody to evict |

The first row is what keeps the caller's model in place when the tool asks for the same
one. Ollama reloads a model when a request differs from the loaded instance on any load
option, so the tool's own `context_size`, registered or per call, gives way to the
resident one, with a warning when they differ, and so do the other load options of an
instance this process loaded. Leaving `num_gpu` unset lets the server
serve the request wherever the instance sits, and leaving `keep_alive` out keeps the
caller's residency. A tag built on the same weights as a resident model (a custom
Modelfile over it) is served by that same instance, so it is reused too.

A model reused this way is not recorded for release, so `cleanup()` at the tool's exit
leaves it loaded. `warm_up()` and `preload_model()` send nothing at all for a resident
model, and `warm_up()` returns `True`, since the model is ready.

`AiResponse.spare_gpu` says which outcome the answering attempt had: `"reuse"`, `"cpu"`
or `"load"` on Ollama, `"remote"` on a cloud provider, and on a script whatever it
reported, `"delegated"` when it reported nothing. A tool can tell from it why an answer
was slow (`"cpu"`), or log that it ran on its caller's model (`"reuse"`).

| Provider | `spare_gpu=True` |
|---|---|
| `ollama` | Planned as above |
| `script` | Forwarded as the `spare_gpu` field, for the script to act on ([script protocol](script-protocol.md)) |
| `google`, `anthropic`, `openai`, `mistral`, `cohere`, `meta`, `groq`, `xai` | Honoured by doing nothing: no model loads on this machine |
| `lmstudio`, `llamacpp` | Refused with `UnsupportedOperationError` before anything is sent: their loads cannot be steered per request |

A cloud provider pointed at a local server through `url` (`openai` in front of vLLM, say)
is still treated as cloud.

Some limits are out of reach of a request:

- The state is read just before the request, not with it. If the model is unloaded in
  that window of one local round trip, the reuse reloads it with the default placement; if
  another process loads it meanwhile, `num_gpu: 0` moves it to the CPU.
- Ollama does not report free VRAM, so a GPU with room for both models still sends the
  tool's to the CPU.
- `OLLAMA_MAX_LOADED_MODELS` still applies: once it is reached, even a CPU load evicts the
  least recently used model.
- A caller whose model had expired, asking for it again without a `num_gpu` of its own,
  finds the tool's CPU instance and runs there.
- `/api/ps` does not report the `num_batch` or `num_thread` a model was loaded with. For
  an instance another process loaded, a reuse leaves them out, which reloads the model if
  that process had changed them. For one this process loaded, the reuse sends back what it
  loaded with; if another process has reloaded it since with other values, it reloads too.
- With `OLLAMA_NUM_PARALLEL=1`, a sub-task on the caller's own model replaces the caller's
  prompt cache, so the caller's next turn processes its prompt again.
- Without `spare_gpu` nothing changes: a tool that uses its caller's model unloads it at
  exit, like any model it used.

### Which models are loaded

`list_loaded_models()` reports what a provider holds in memory and where. It is what a
tool needs to offer "use the model my caller is using":

```python
from unified_ai_client import list_loaded_models

for m in list_loaded_models("ollama"):
    print(m.id, m.placement, m.context_length, m.expires_at, m.owned)
```

`placement` is `"gpu"`, `"cpu"` or `"split"`. `owned` is `True` for a model this process
will release at exit, the ones `cleanup()` unloads, and `False` for the rest: those another
process loaded, and those this one only reused under `spare_gpu`. Cloud providers answer `[]`, and `lmstudio`,
`llamacpp` and `script` raise `UnsupportedOperationError`, since they hold models this
library cannot see. The server does not know which loaded model belongs to the caller. A
reasonable guess is the chat model on the GPU with the latest `expires_at`, leaving out
the embedding models that `list_models()` marks. Calling it with `spare_gpu=True` then
reuses that instance as it is.

## Cleanup

`cleanup()` releases both kinds of resource: remote files uploaded to a provider are
deleted to free cloud quota, and local models still resident are unloaded to free VRAM.
On Anthropic that includes the files code execution produced, and it matters more than on
Google: an Anthropic file never expires by itself.
Files uploaded by `warm_up()` go into the same cache `call_ai()` reads from, so warming up
does not change the resource lifecycle.

`atexit` cleanup is registered automatically on the first `call_ai()`, `warm_up()`,
`get_embedding()` or `get_embeddings()`, or a `preload_model()` that loads a model,
whichever comes first, so a process that only ever warms up still
cleans up after itself. Because it runs at exit, it also covers an unhandled exception and
a Ctrl+C, and that is what makes an indefinite `keep_alive=-1` a safe policy rather than a
leak: whatever happens to the process, the VRAM comes back.

For eager cleanup:

```python
from unified_ai_client import cleanup

try:
    response = call_ai(...)
finally:
    cleanup()   # Deletes uploaded files and unloads resident models
```

Pass `unload_models=False` to release the remote resources but leave the models warm,
which is what a long-lived process wants when it calls `cleanup()` between batches rather
than at the end:

```python
cleanup(unload_models=False)
```
