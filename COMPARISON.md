# UnifiedAiClient: Library Comparison

This page compares `UnifiedAiClient` with the most commonly used Python libraries
for the same use case: calling LLM providers through a unified interface.

## Feature Matrix

| Feature | **UnifiedAiClient** | **LiteLLM** | **aisuite** | **openai SDK** |
|---|---|---|---|---|
| **Mandatory dependencies** | `urllib` (stdlib) + `google-genai` (Google only) | `openai`, `httpx`, `pydantic`, `tiktoken`, `aiohttp` + ~10 more | Provider SDKs (optional, per-provider) | `httpx`, `pydantic`, `anyio` |
| **Cloud providers** | 8 | 100+ | 10+ | OpenAI / Azure only |
| **Local providers** | Ollama, LM Studio, llama.cpp | Ollama (via OpenAI-compat) | Ollama | n/a |
| **Script / subprocess provider** | ✅ stdin/stdout JSON protocol | ❌ | ❌ | ❌ |
| **Unified call interface** | `call_ai(provider=, model=)` | `completion("provider/model")` | `client.chat.completions.create("provider:model")` | `client.chat.completions.create()` |
| **Multimodal (images)** | ✅ all supporting providers | ✅ | ✅ partial | ✅ |
| **Multimodal (audio)** | ✅ Google, OpenAI, llama.cpp, Ollama | ✅ partial | ❌ | ✅ |
| **Multimodal (PDF)** | ✅ Google, OpenAI, Anthropic | ✅ | ❌ | ✅ |
| **Multimodal (video)** | ✅ Google, llama.cpp | ✅ partial | ❌ | ❌ |
| **Unsupported file handling** | ✅ Raises `UnsupportedFileError` | Provider error | Provider error | Provider error |
| **Embeddings** | ✅ `get_embedding()`, `get_embeddings()`; images, audio and video on Ollama, llama.cpp and Google | ✅ | ❌ | ✅ |
| **Tool / function calling** | ✅ all providers | ✅ | ✅ | ✅ |
| **Thinking / reasoning** | ✅ Google, Anthropic, Ollama, OpenAI, Mistral, Groq, xAI, Cohere, llama.cpp | ✅ (transparent) | ❌ explicit | ❌ explicit |
| **Web search grounding** | ✅ `web_search=True`: Google, Anthropic, OpenAI search models, script; sources in `AiResponse.grounding` | ✅ `web_search_options` | ❌ | ✅ (Responses API) |
| **Provider-side code execution** | ✅ `code_execution=True`: Google, Anthropic, script; code, output and files in `AiResponse.code_execution` | ✅ partial (Anthropic's tool, OpenAI's `code_interpreter`) | ❌ | ✅ (Responses API) |
| **Ollama VRAM-aware preloading** | ✅ `preload_model()` | ❌ | ❌ | n/a |
| **Local model residency control** | ✅ `keep_alive` plus `unload_model()`, released at exit | ❌ | ❌ | n/a |
| **Provider warm-up (zero-token)** | ✅ `warm_up()`, all providers (one token on LM Studio and llama.cpp, which load lazily) | ❌ | ❌ | ❌ |
| **Normalised response object** | ✅ `text`, `input_tokens`, `output_tokens`, `reasoning_tokens`, `reasoning_text`, `reasoning_is_summary`, `tool_calls` | ✅ `ModelResponse` | ❌ (provider-native) | ❌ (provider-native) |
| **Built-in retry / backoff** | ✅ | ✅ | ❌ | ✅ |
| **JSON output mode** | ✅ `format_json=True` (Anthropic needs a schema, see the API reference) | ✅ | ❌ | ✅ |
| **Streaming** | ❌ | ✅ | ✅ | ✅ |
| **Async** | ❌ | ✅ | ❌ | ✅ |
| **Cost tracking** | ❌ | ✅ advanced | ❌ | ❌ |
| **Proxy / gateway mode** | ❌ | ✅ | ❌ | ❌ |
| **Stateless by design** | ✅ | ✅ | ✅ | ✅ |
| **Remote file cleanup** | ✅ (Google and Anthropic uploads) | ✅ auto | n/a | n/a |

## Where UnifiedAiClient Stands Out

**Zero heavy dependencies.** Every provider except Google is implemented via `urllib`
from the standard library, with no SDK juggling and no transitive dependency bloat. The entire
library installs in seconds and works in minimal environments out of the box.

**Local-first, VRAM-aware.** `preload_model()` pins a model into GPU memory with the
correct context window size (`num_ctx`) before the first call, preventing Ollama from
silently reloading the model mid-session when a different `num_ctx` arrives. No other
library in this comparison exposes this control.

**Script provider.** Any script that implements the JSON stdin/stdout
[script protocol](docs/script-protocol.md) can be used as a drop-in backend. This makes
it straightforward to mock models in tests, wrap local binaries, or route calls to custom
inference pipelines, all without changing the calling code.

**Clean tool calling separation.** Tool definitions, tool call responses, and tool
results are three distinct typed dataclasses (`ToolDefinition`, `ToolCall`,
`ToolResult`). The library handles only the transport layer: serialising definitions
into each provider's wire format and deserialising responses back into a normalised
structure. The execution loop stays in the consumer, which is where it belongs.

**Rich, normalised `AiResponse`.** Every call returns the same dataclass regardless of
provider: response text, input/output token counts, reasoning token count, reasoning
transcript, and tool calls. Accessing usage metrics or reasoning traces does not require
knowing which provider was used.
