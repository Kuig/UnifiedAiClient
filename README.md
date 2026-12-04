# UnifiedAiClient

`UnifiedAiClient` is a shared Python library providing a unified AI provider abstraction.
It routes all AI calls through a single `call_ai()` interface, hiding provider-specific
encoding, upload, retry, and error-handling details from consuming projects.

The only runtime dependency is `google-genai`, and only the Google adapter imports it.
Every other provider speaks HTTP through the standard library ([COMPARISON.md](COMPARISON.md)).

Supported providers:

| Provider | Type | Implementation |
|---|---|---|
| `"google"` | Cloud | Official `google-genai` SDK |
| `"anthropic"`, `"openai"` | Cloud | Native HTTP API via `urllib` |
| `"mistral"`, `"cohere"`, `"meta"`, `"groq"`, `"xai"` | Cloud | OpenAI-compatible endpoint via `urllib` |
| `"ollama"` | Local | Native Ollama HTTP API via `urllib` |
| `"lmstudio"`, `"llamacpp"` | Local | OpenAI-compatible API via `urllib` |
| `"script"` | External | Subprocess runner with a JSON stdin/stdout protocol |

## Documentation

| Document | What it covers |
|---|---|
| [docs/api.md](docs/api.md) | Full API reference: every public function, dataclass and exception. |
| [docs/configuration.md](docs/configuration.md) | Key-by-key reference for credentials and provider settings. |
| [docs/multimodal.md](docs/multimodal.md) | Attaching files, the per-provider support matrix, and how unsupported files are refused. |
| [docs/reasoning.md](docs/reasoning.md) | The `thinking` parameter, what each provider does with it, and reading the trace back. |
| [docs/tool-calling.md](docs/tool-calling.md) | Defining tools, the tool loop over any number of turns, provider compatibility. |
| [docs/logprobs.md](docs/logprobs.md) | Token log probabilities: the `logprobs` parameter and which providers return them. |
| [docs/web-search.md](docs/web-search.md) | Grounding answers on a web search: the `web_search` parameter, the sources, provider support. |
| [docs/code-execution.md](docs/code-execution.md) | Running the model's code in the provider's sandbox: the `code_execution` parameter, runs, files, provider support. |
| [docs/warm-up.md](docs/warm-up.md) | `warm_up()`, `preload_model()`, `unload_model()` and `cleanup()`: preparing a provider and releasing what it holds. |
| [docs/script-protocol.md](docs/script-protocol.md) | The JSON stdin/stdout contract any script must satisfy to act as a provider. |
| [ARCHITECTURE.md](ARCHITECTURE.md) | Internal design: the codemap, the layer boundaries, and the invariants. |
| [CONTRIBUTING.md](CONTRIBUTING.md) | Development install, the test suite, and how to add a provider. |
| [COMPARISON.md](COMPARISON.md) | How this library compares with LiteLLM, aisuite and the OpenAI SDK. |
| [CHANGELOG.md](CHANGELOG.md) | What changed in every released version. |

## Installation

**Local development** (when you're also editing the library):

```bash
# Activate your project's .venv first, then run:
pip install -e /path/to/UnifiedAiClient
```

**Production / other machines**: declare in your project's `requirements.txt`:

```text
unified-ai-client @ git+https://github.com/Kuig/UnifiedAiClient.git@v0.12.0
```

then run `pip install -r requirements.txt`.

## Configuration

All configuration is **optional**. The library falls back to built-in defaults when
nothing is provided.

**Credentials** for cloud providers come from environment variables, or from a
`secrets.json` in your project's working directory. Environment variables win:

```bash
export GOOGLE_API_KEY=your-google-api-key-here
```

```json
{
    "google_api_key": "your-google-api-key-here",
    "anthropic_api_key": "your-anthropic-api-key-here"
}
```

> **Add `secrets.json` to each consuming project's `.gitignore`** to avoid leaking credentials.

**Everything else** is infrastructure, registered once at startup. Server URLs for local
providers are not credentials and belong here:

```python
from unified_ai_client import configure_provider

configure_provider("ollama", url="http://192.168.1.5:11434", timeout=240, context_size=8000)
configure_provider("google", sleep_time=3)
```

Every credential key, every registrable setting and every built-in default is listed in
[docs/configuration.md](docs/configuration.md).

## Usage

### Basic Generation

```python
from unified_ai_client import call_ai, silence_sdks, set_verbosity

silence_sdks()          # Suppress verbose SDK loggers at startup
set_verbosity("debug")  # See everything the library does, useful during development

response = call_ai(
    provider="ollama",
    model="gemma4:e2b",
    prompt="List 3 primary colors.",
)
print(response.text)
```

See [`set_verbosity`](docs/api.md#set_verbosity) for the full level list.

### Multi-turn Chat, Temperature, and JSON Output

```python
from unified_ai_client import call_ai

chat_history = [
    {"role": "user", "content": "Hello!"},
    {"role": "assistant", "content": "Hi there! How can I assist you?"},
]

response = call_ai(
    provider="google",
    model="gemini-3.8-flash",
    prompt="Explain quantum computing in one sentence as JSON.",
    messages=chat_history,
    temperature=0.2,
    format_json=True,
)
print(response.text)
print(f"Tokens used: In={response.input_tokens}, Out={response.output_tokens}")
```

The library holds no conversation state: your project owns the history and passes it in
`messages` on every call.

### Multimodal Input (Files)

Pass a local file path, or a list of paths, via `file_path`. The library handles the
encoding and upload, choosing the native mechanism each provider offers:

```python
response = call_ai(
    provider="google",
    model="gemini-3.8-flash",
    prompt="Summarize the attached report.",
    file_path=["report.pdf", "notes.md"],
)
```

Text files are always accepted. Everything else must have a native mechanism on the
target provider, and where there is none the call raises `UnsupportedFileError` rather
than sending something the model cannot read. Which provider accepts what, and why a
refusal beats a guess, is in [docs/multimodal.md](docs/multimodal.md).

### Thinking / Reasoning

```python
response = call_ai(
    provider="google",
    model="gemini-3.8-flash",
    prompt="What is the best sorting algorithm and why?",
    thinking=True,
)
print(response.text)            # Final answer
print(response.reasoning_text)  # Thinking process
```

`thinking` takes `True` (above the model's default), `False` (the lowest level the model
accepts), or `"default"`, which leaves the decision to the provider. The trace is
requested in all three cases. What each provider does with those values, and why the
parameter is deliberately this coarse, is in [docs/reasoning.md](docs/reasoning.md).

### Tool Calling

The library provides transport-level tool calling: it passes your `ToolDefinition` list to
the model and returns any `ToolCall` it requests, on every provider and over any number of
turns: append `response.message` and each `ToolResult.to_message()` to `messages`
([docs/tool-calling.md](docs/tool-calling.md)). Two tools run on the provider's side:
`web_search=True` grounds the answer ([docs/web-search.md](docs/web-search.md)) and
`code_execution=True` runs code in a sandbox ([docs/code-execution.md](docs/code-execution.md)).

### Discovering Providers and Models

Ask what is usable on this machine, and what each model can do:

```python
from unified_ai_client import list_providers, list_models

print([p.name for p in list_providers()])   # keys present, local servers running

for m in list_models("ollama"):
    print(m.id, m.reasoning, m.tool_use, m.file_types, m.context_length)
```

Capabilities a provider's listing does not report are `None`, meaning unknown. What each
provider can report is in the [API reference](docs/api.md#list_models).

### Warm-up, Residency and Preloading

Every provider charges some costs once per process: an SDK import, a TLS handshake, a
model load, a file upload. Without a warm-up, all of it lands on whichever `call_ai()`
runs first.

```python
from unified_ai_client import configure_provider, warm_up, unload_model

warm_up("google", "gemini-3.8-flash", file_paths=["paper.pdf"])
configure_provider("ollama", keep_alive=-1)      # every request keeps it resident
warm_up("ollama", "gemma4:12b")                  # load it into VRAM now
unload_model("ollama", "gemma4:12b")             # release it
warm_up("ollama", "gemma4:e2b", spare_gpu=True)  # leave the GPU to models already on it
```

`warm_up()` works on every provider and never raises. `keep_alive` sets how long a model
stays resident, `unload_model()` releases it early, and `cleanup()` frees what is left at
exit, even after a crash. `spare_gpu=True` keeps a tool called by a local model from
evicting it. All of these are in [docs/warm-up.md](docs/warm-up.md), with `preload_model()`.

### Text Embeddings

Every provider except `anthropic`, `meta`, `groq` and `xai` serves embeddings, with the
same retry, rate limiting and timeout handling as `call_ai()`. `ollama`, `llamacpp` and
`google` also embed images and audio (`llamacpp` and `google` video, `google` PDFs too)
into the same vector space as text; the per-provider details are in the
[API reference](docs/api.md#get_embedding).

```python
from unified_ai_client import get_embedding, get_embeddings

vector = get_embedding("ollama", "embeddinggemma-2", "task: search result | query: rusty spoons")
vectors = get_embeddings("ollama", "embeddinggemma-2", ["first", "second"], dimensions=256)
image_vector = get_embedding("google", "gemini-embedding-2", "a diagram", file_path="fig.png")
```

### Script Provider

Run any script implementing the [script protocol](docs/script-protocol.md):

```python
response = call_ai(provider="script", model="/path/to/my_llm.py", prompt="Summarize this.")
```

### Using it from several projects

> **Warning.** Settings, cached providers and `cleanup()` are shared by everything in the
> same process. If project A imports project B, B's `configure_provider()` changes A's calls
> and either one's `cleanup()` unloads models the other still uses, so only the top-level
> application should call them. Projects in separate virtual environments do not share
> this state, but still share the local server (Ollama and the like) and the API quota.
> Details in [docs/configuration.md](docs/configuration.md#sharing-the-library-between-projects).
