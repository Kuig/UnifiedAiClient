# LLM Behaviour Interface

This document defines the interface contract that any script must satisfy to be callable
as an LLM provider via UnifiedAiClient's `ScriptProvider` (provider name: `"script"`).

Scripts that satisfy this contract can be invoked exactly like any other AI provider:

```python
response = call_ai(
    provider="script",
    model="/path/to/my_script.py",
    prompt="...",
)
```

---

## 1. Invocation Model

UnifiedAiClient spawns the script as a **subprocess** for each `call_ai()` invocation.
The script must start, process one request, write one response, and exit. There is no
persistent connection between calls (stateless model).

**Invocation command:**

| Script type | Command used by ScriptProvider |
|---|---|
| Python script (`.py` extension) | See interpreter resolution below |
| Any other file | `<script_path>` (direct execution) |

Non-Python scripts must be executable (POSIX `chmod +x`, or a registered file
association on Windows).

**Python interpreter resolution (in priority order):**

1. If a `.venv` directory exists **in the script's own directory**, its Python
   interpreter is used:
   - Windows: `.venv/Scripts/python.exe`
   - Unix / macOS: `.venv/bin/python`
2. If no local `.venv` is found, `sys.executable` is used: the same interpreter
   that UnifiedAiClient is running under (same virtual environment, same installed
   packages).

This means each script can carry its own isolated dependencies without interfering
with the calling project. If your script requires packages not installed in the
calling project's environment, place a `.venv` alongside it and install its
requirements there.

---

## 2. Communication Protocol

All communication uses **stdin** (input) and **stdout** (output). **Stderr is reserved
for diagnostic output only** and is never parsed. The format is JSON in both directions.

```
UnifiedAiClient                        Script
      │                                   │
      │── JSON request → stdin ──────────►│
      │                                   │ (processes request)
      │◄─ JSON response ← stdout ─────────│
      │                                   │
      │                              exit(0)
```

### 2.1 The `mode` field

Every request payload contains a `mode` field that tells the script which operation
is being requested:

| `mode` value | Triggered by | Description |
|---|---|---|
| `"generate"` | `call_ai()` | Standard text generation. |
| `"embed"` | `get_embedding()`, `get_embeddings()` | Embedding vector generation, one text per payload. Optional. |
| `"warm_up"` | `warm_up()` | Prepare for a later call without generating. Optional. |
| `"preload"` | `preload_model()` | Load a model or resource into memory. Optional. |
| `"unload"` | `unload_model()`, `cleanup()` | Release a loaded model or resource. Optional. |

A script declines a mode it does not implement by exiting non-zero **and** writing
this object to stdout:

```json
{"error": {"type": "unsupported_mode"}}
```

Scripts that also implement `"embed"`, `"warm_up"`, `"preload"`, or `"unload"` must
branch on this field and handle each payload they claim to support.

Only `"generate"` is mandatory. The other four modes are opt-in: `warm_up()`
reports that there was nothing to warm up, `preload_model()` and `unload_model()`
log the decline at debug level and move on, and `get_embedding()` raises
`UnsupportedOperationError` on the first attempt, without retrying. A script that
exits non-zero without the object (any script written before it existed) still
works: the library cannot tell its decline from a crash, so the optional modes log
a warning, and `get_embedding()` retries it like any other failure.

A script that holds a model between calls should implement `"preload"` and
`"unload"` as a pair. `cleanup()` sends `"unload"` at process exit for every
script the process used, through `call_ai()`, `get_embedding()`, `warm_up()` or
`preload_model()`, which is what stops a long-lived resource outliving the process
that asked for it. A script that holds nothing simply declines.

### 2.2 Input: `generate` payload (stdin)

The script reads **one JSON object** from stdin. The object contains the following fields:

| Field | Type | Always present | Description |
|---|---|---|---|
| `mode` | `string` | ✅ Yes | Always `"generate"` for this payload. |
| `prompt` | `string` | ✅ Yes | The user prompt text. Never null, but may be empty, for instance when the instruction is in `system_prompt` and the input is an attachment. |
| `system_prompt` | `string \| null` | ✅ Yes | System instruction, or null if not provided. |
| `messages` | `array \| null` | ✅ Yes | Chat history as a list of role/content objects, or null. |
| `file_path` | `array[string]` | ✅ Yes | Paths to attached files, exactly as the caller passed them (relative paths are relative to the caller's working directory). Empty list if no files. Never null. |
| `temperature` | `float \| null` | ✅ Yes | Sampling temperature, range 0.0–2.0, or null when neither the caller nor the configuration set one. Null means "use your own default", the same rule as `top_k`. |
| `thinking` | `bool \| string` | ✅ Yes | Whether extended reasoning was requested (`true`/`false`) or let the provider decide (`"default"`). |
| `format_json` | `bool` | ✅ Yes | Whether JSON-formatted output was requested. |
| `timeout` | `int` | ✅ Yes | Maximum seconds allowed for the entire call. |
| `top_k` | `int \| null` | ✅ Yes | Sampling parameter top_k, or null when neither the caller nor the configuration set one. Null means "use your own default": there is no value valid across every backend, so the library never invents one. |
| `top_p` | `float \| null` | ✅ Yes | Sampling parameter top_p, or null. Same rule as `top_k`. |
| `max_tokens` | `int \| null` | ✅ Yes | Limit on the number of generated tokens, or null. Same rule as `top_k`. |
| `extra_options` | `dict \| null` | ✅ Yes | Every option registered through `configure_provider("script", ...)` merged with the call's own `extra_options` (the call wins on the same key), or null when both are empty. Passed whole, library-defined keys included. |
| `tools` | `array \| null` | ✅ Yes | List of tool definitions the model may call, or null if no tools are provided. |
| `tool_results` | `array \| null` | ✅ Yes | List of tool execution results to inject into the conversation, or null. |
| `logprobs` | `int \| null` | ✅ Yes | Null when no token log probabilities were asked for; otherwise how many alternatives to return per token, from 0 to 20. |
| `web_search` | `bool` | ✅ Yes | Whether the caller let the model search the web. |
| `code_execution` | `bool` | ✅ Yes | Whether the caller let the model run code in a sandbox. |
| `tool_choice` | `string` | ✅ Yes | `"auto"`: the model may call any of `tools`. `"none"`: it must not call any, though `tools` is still sent and `messages` may hold earlier calls and results. Never `"none"` together with `web_search: true` or `code_execution: true`. |
| `spare_gpu` | `bool` | ✅ Yes | Whether the caller asked to leave the local GPU to the models already on it. See section 6. |

All fields are always present. Fields that are not applicable to a given call are sent
as `null` or their zero/empty value (never omitted). The script must handle `null`
values and empty lists gracefully.

**`messages` element structure** (when not null):

Each message is a dict with `role` and `content`. Additional fields depend on the role:

```json
{"role": "user" | "assistant", "content": "..."}
```
```json
{"role": "user", "content": "...", "files": ["/path/to/file.pdf"]}
```
```json
{
    "role": "assistant",
    "content": "",
    "tool_calls": [
        {
            "function": {
                "name": "get_weather",
                "arguments": {"location": "Rome"}
            }
        }
    ]
}
```

Rules:
- Scripts that do not support file attachments in history may ignore the `files` key.
- Scripts that do not support tool calling may ignore the `tool_calls` key on assistant messages.

**Full example input:**
```json
{
    "mode": "generate",
    "prompt": "Summarize the previous discussion.",
    "system_prompt": "You are a concise summarizer.",
    "messages": [
        {"role": "user", "content": "Tell me about photosynthesis."},
        {"role": "assistant", "content": "Photosynthesis is the process by which..."}
    ],
    "file_path": [],
    "temperature": 0.3,
    "thinking": false,
    "format_json": false,
    "timeout": 300,
    "top_k": null,
    "top_p": null,
    "max_tokens": null,
    "extra_options": null
}
```

**Example with tool calling:**
```json
{
    "mode": "generate",
    "prompt": "What is the weather in Rome?",
    "system_prompt": null,
    "messages": null,
    "file_path": [],
    "temperature": 0.0,
    "thinking": false,
    "format_json": false,
    "timeout": 300,
    "top_k": null,
    "top_p": null,
    "max_tokens": null,
    "extra_options": null,
    "tools": [
        {
            "name": "get_weather",
            "description": "Returns the current weather for a city.",
            "parameters": {
                "type": "object",
                "properties": {"location": {"type": "string"}},
                "required": ["location"]
            }
        }
    ],
    "tool_results": null
}
```

**Example with tool results (follow-up turn):**

The follow-up call must include the full conversation history in `messages`, including
the assistant's intermediate turn with `tool_calls`. This allows the model to link the
tool result back to its own request.

When `tool_results` is non-null, the library does **not** append the current `prompt`
as a new user message, because the prompt is present in `messages` already.

> **Note on `messages` format:** The `tool_calls` structure in assistant messages is
> always the same OpenAI-style `{"function": {"name": ..., "arguments": {...}}}` format,
> regardless of which provider the consumer is targeting. For native providers
> (Anthropic, Google, OpenAI-compat, Ollama), the library converts this format
> internally to the provider's native representation before the API call.
> For the `script` provider, messages are passed through as-is, so the script receives
> this exact format and is responsible for handling it.

```json
{
    "mode": "generate",
    "prompt": "What is the weather in Rome?",
    "system_prompt": null,
    "messages": [
        {
            "role": "user",
            "content": "What is the weather in Rome?"
        },
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "function": {
                        "name": "get_weather",
                        "arguments": {"location": "Rome"}
                    }
                }
            ]
        }
    ],
    "file_path": [],
    "temperature": 0.0,
    "thinking": false,
    "format_json": false,
    "timeout": 300,
    "top_k": null,
    "top_p": null,
    "max_tokens": null,
    "extra_options": null,
    "tools": [
        {
            "name": "get_weather",
            "description": "Returns the current weather for a city.",
            "parameters": {
                "type": "object",
                "properties": {"location": {"type": "string"}},
                "required": ["location"]
            }
        }
    ],
    "tool_results": [
        {
            "call_id": "get_weather_0",
            "name": "get_weather",
            "content": "22 degrees Celsius and sunny in Rome."
        }
    ]
}
```

**Example with file attachment:**
```json
{
    "mode": "generate",
    "prompt": "Describe what's in this image.",
    "system_prompt": null,
    "messages": null,
    "file_path": ["/home/user/photos/landscape.jpg"],
    "temperature": null,
    "thinking": false,
    "format_json": false,
    "timeout": 300,
    "top_k": null,
    "top_p": null,
    "max_tokens": null,
    "extra_options": null,
    "tools": null,
    "tool_results": null
}
```

**Example with multiple files:**
```json
{
    "mode": "generate",
    "prompt": "Compare these two documents.",
    "system_prompt": null,
    "messages": null,
    "file_path": ["/data/report_2024.pdf", "/data/report_2025.pdf"],
    "temperature": 0.5,
    "thinking": true,
    "format_json": false,
    "timeout": 180,
    "top_k": null,
    "top_p": null,
    "max_tokens": null,
    "extra_options": null,
    "tools": null,
    "tool_results": null
}
```

### 2.3 Output: `generate` response (stdout)

The script must write **one JSON object** to stdout before exiting. The object must
contain the following fields:

| Field | Type | Required | Description |
|---|---|---|---|
| `text` | `string` | ✅ Yes | The generated response text. Must not be null or empty. |
| `input_tokens` | `int` | ❌ No | Number of input tokens consumed. Defaults to 0 if absent. |
| `output_tokens` | `int` | ❌ No | Number of output tokens generated. Defaults to 0 if absent. |
| `reasoning_tokens` | `int` | ❌ No | Number of reasoning tokens used. Defaults to 0 if absent. |
| `reasoning_text` | `string` | ❌ No | Reasoning/thinking transcript. Defaults to `""` if absent. |
| `tool_calls` | `array \| null` | ❌ No | List of tool calls requested by the script's model. Omit or set to null/empty if the model replied with text. |
| `logprobs` | `array \| null` | ❌ No | One `{"token", "logprob", "top_logprobs": [{"token", "logprob"}]}` object per generated token, when `logprobs` was requested. Omitted, the caller receives an empty list and a warning. |
| `grounding` | `object \| null` | ❌ No | When `web_search` was requested: `{"queries": [string], "sources": [{"url", "title"}], "search_suggestions": string \| null}`, every key optional. An empty object means the model answered without searching. Omitted, the caller receives an empty `Grounding` and a warning. |
| `code_execution` | `object \| null` | ❌ No | When `code_execution` was requested: `{"runs": [{"language", "code", "output", "error", "status"}], "files": [{"name", "mime_type", "data_base64"}], "container_id": string \| null}`, every key optional. `status` is `"ok"` (the default), `"error"`, `"timeout"` or `"pending"`; a file whose `data_base64` does not decode reaches the caller with no data and a warning. An empty object means the model ran no code. Omitted, the caller receives an empty `CodeExecution` and a warning. |
| `spare_gpu` | `string \| null` | ❌ No | When `spare_gpu` was requested, what the script did with it: `"reuse"`, `"cpu"`, `"load"`, `"remote"` or `"delegated"`, with the meanings of `AiResponse.spare_gpu`. Omitted, the caller receives `"delegated"`; any other value is dropped with a warning. Ignored when `spare_gpu` was not requested. |

The `text` field is the only mandatory field. Scripts that do not track token usage
or reasoning may omit those fields entirely. If tool calls are returned, `text` may
be an empty string.

**Minimal valid output:**
```json
{"text": "Photosynthesis converts sunlight into chemical energy stored in glucose."}
```

**Full output (with reasoning):**
```json
{
    "text": "Photosynthesis converts sunlight into chemical energy stored in glucose.",
    "input_tokens": 18,
    "output_tokens": 12,
    "reasoning_tokens": 45,
    "reasoning_text": "The user asked about photosynthesis. I should explain the core mechanism...",
    "tool_calls": null
}
```

**Output with tool calls (model requesting tool execution):**
```json
{
    "text": "",
    "input_tokens": 25,
    "output_tokens": 10,
    "tool_calls": [
        {
            "id": "get_weather_0",
            "name": "get_weather",
            "arguments": {"location": "Rome"}
        }
    ]
}
```

> **Note on `reasoning_text`**: This field contains the model's thinking/reasoning process if produced. The `thinking` flag sets how much the model should reason, not whether the trace is returned: some models think even when `thinking=false`, so return the trace whenever there is one, whatever the flag. If reasoning is not supported or not produced, return `""` or omit the field. The thinking transcript is always returned to the caller via `AiResponse.reasoning_text` if present.

### 2.4 Input: `embed` payload (stdin), optional

Sent by `get_embedding()`, and once per text by `get_embeddings()`. The payload is
intentionally minimal:

| Field | Type | Always present | Description |
|---|---|---|---|
| `mode` | `string` | ✅ Yes | Always `"embed"` for this payload. |
| `text` | `string` | ✅ Yes | The text to embed. Empty only when `file_path` is present. |
| `file_path` | `array[string]` | ❌ No | Files to embed together with `text` into one vector. Present only when the caller passed some. Paths are raw and unfiltered, as in `generate`. |
| `dimensions` | `int` | ❌ No | The vector size the caller asked for. Present only when set. |
| `extra_options` | `object` | ❌ No | The options registered via `configure_provider("script", ...)` merged with the call's `extra_options`, the call winning, as in `generate`. Present only when non-empty. |
| `spare_gpu` | `bool` | ❌ No | `true` when the caller asked to leave the local GPU to the models already on it, as in `generate`. Absent otherwise. |

The optional fields are absent, not null, when unused, so the payload of a plain text
request is exactly the two fields above. A script that cannot honour `file_path` or
`dimensions` must exit non-zero rather than return a vector that ignores them: a text-only
vector where a multimodal one was asked for, or a full-size one where a short one was, is
a wrong answer with nothing to show for it.

**Example input:**
```json
{
    "mode": "embed",
    "text": "Photosynthesis converts sunlight into chemical energy."
}
```

### 2.5 Output: `embed` response (stdout), optional

| Field | Type | Required | Description |
|---|---|---|---|
| `embedding` | `array[float]` | ✅ Yes | The embedding vector as a list of floats. |

**Example output:**
```json
{
    "embedding": [0.123, -0.456, 0.789]
}
```

If the script does not support embedding, it declines the mode as described in
section 1, and `get_embedding()` raises `UnsupportedOperationError` without
retrying.

### 2.6 Input: `warm_up` payload (stdin, optional)

Sent by `warm_up()`. The purpose is to let the script pay its one-off startup
costs (loading a model, opening an index, warming a cache) before the first
`generate` call, so those costs are not charged to whichever request happens to
run first.

| Field | Type | Always present | Description |
|---|---|---|---|
| `mode` | `string` | ✅ Yes | Always `"warm_up"` for this payload. |
| `file_path` | `array[string]` | ✅ Yes | Files the caller expects to attach later, so the script can read or index them ahead of time. Empty list if none. Never null. |
| `keep_alive` | `string \| int \| null` | ✅ Yes | How long the caller wants anything loaded here kept resident, or null to let the script decide. Same values and same fallback as in `preload`. |
| `timeout` | `int` | ✅ Yes | Maximum seconds allowed for the warm-up. |
| `spare_gpu` | `bool` | ✅ Yes | Whether the caller asked to leave the local GPU to the models already on it, as in `generate`. |

The script path is not sent: the script already knows where it lives.

**Example input:**
```json
{
    "mode": "warm_up",
    "file_path": ["/home/user/docs/paper.pdf"],
    "keep_alive": -1,
    "timeout": 300,
    "spare_gpu": false
}
```

### 2.7 Output: `warm_up` response (stdout, optional)

| Field | Type | Required | Description |
|---|---|---|---|
| `warmed_up` | `bool` | No | Whether anything was actually warmed up. Defaults to `true` when omitted. |

**Example output:**
```json
{
    "warmed_up": true
}
```

A script that implements the mode but has nothing to do should return
`{"warmed_up": false}` rather than exiting non-zero. Reserve the decline of
section 1 for "I do not implement this mode at all".

### 2.8 Input: `preload` payload (stdin, optional)

Sent by `preload_model()`. Where `warm_up` is about the channel and the
attachments, `preload` is about resident memory: it carries the settings a
model should be loaded with.

| Field | Type | Always present | Description |
|---|---|---|---|
| `mode` | `string` | ✅ Yes | Always `"preload"` for this payload. |
| `keep_alive` | `string \| int \| null` | ✅ Yes | How long the caller wants the model kept resident. A number is seconds, `0` means unload once idle, `-1` means keep resident indefinitely; a string is a Go duration such as `"15m"`. When the call gives none, the value registered through `configure_provider()` is sent; null when there is neither, meaning "use your own default". The script decides what this means in its own terms. |
| `context_size` | `int \| null` | ✅ Yes | Context window size in tokens, falling back to the registered value, or null. |
| `extra_options` | `dict \| null` | ✅ Yes | Script-specific settings: the registered ones merged with the call's own, or null. |
| `timeout` | `int` | ✅ Yes | Maximum seconds allowed for the preload. |
| `spare_gpu` | `bool` | ✅ Yes | Whether the caller asked to leave the local GPU to the models already on it, as in `generate`. |

**Example input:**
```json
{
    "mode": "preload",
    "keep_alive": "30m",
    "context_size": 8000,
    "extra_options": null,
    "timeout": 300,
    "spare_gpu": false
}
```

### 2.9 Output: `preload` response (stdout, optional)

| Field | Type | Required | Description |
|---|---|---|---|
| `preloaded` | `bool` | No | Acknowledgement that the preload ran. Not inspected by ScriptProvider, which returns nothing to its caller. |

**Example output:**
```json
{
    "preloaded": true
}
```

### 2.10 Input: `unload` payload (stdin, optional)

Sent by `unload_model()`, and by `cleanup()` at process exit for every model the
script was asked to load. The counterpart to `preload`: it asks the script to
release whatever it is holding.

| Field | Type | Always present | Description |
|---|---|---|---|
| `mode` | `string` | ✅ Yes | Always `"unload"` for this payload. |
| `timeout` | `int` | ✅ Yes | Maximum seconds allowed for the unload. |

The model is not named, for the same reason the script path is not: the script
path *is* the model as far as this provider is concerned.

**Example input:**
```json
{
    "mode": "unload",
    "timeout": 300
}
```

### 2.11 Output: `unload` response (stdout, optional)

No fields are defined and none are inspected. Print `{}`.

**Example output:**
```json
{}
```

Declining this mode is the normal case rather than an error: most scripts hold
nothing between calls. A declared decline is logged at debug level, a bare non-zero
exit as a warning, since it may be a crash; `unload_model()` returns to its caller
either way.

> [!IMPORTANT]
> Every mode must print a **valid JSON object** on stdout, even an empty `{}`.
> Printing nothing is a protocol violation and will be read as a failure.

---

## 3. Exit Codes

| Exit code | Meaning | ScriptProvider behaviour |
|---|---|---|
| `0` | Success. Stdout contains valid response JSON. | Parse stdout, return `AiResponse`. |
| Any non-zero, stdout `{"error": {"type": "unsupported_mode"}}` | The mode is not implemented. | Raise `UnsupportedOperationError`, never retried. The optional modes catch it and log at debug level. |
| Any other non-zero | Failure. Stderr should contain a human-readable error message. | Raise `RuntimeError` with stderr content. The retry wrapper in UnifiedAiClient will attempt the call again up to `max_retries` times. |

---

## 4. Stderr

Stderr is **never parsed** by ScriptProvider. It is captured and included verbatim in
the `RuntimeError` message when the exit code is non-zero. Scripts may write any
diagnostic, debug, or logging output to stderr freely without affecting the protocol.

Do **not** write anything to stdout except the final response JSON object. Any extra
stdout output (print statements, progress messages) will corrupt the response and cause
a `json.JSONDecodeError` in ScriptProvider.

---

## 5. Timeout

The `timeout` field in the request JSON is informational: it tells the script how long
UnifiedAiClient is willing to wait. `subprocess.run()` enforces this same timeout at
the OS level: if the script does not exit within `timeout` seconds, the process is
killed and a `subprocess.TimeoutExpired` exception is raised.

Scripts performing long operations should respect the timeout value and abort early
with a non-zero exit code rather than being forcibly killed, to allow clean error
reporting.

---

## 6. Fields the Script May Ignore

The following fields are passed for completeness but many scripts will not use them:

- `thinking`: A hint that the caller wants extended reasoning. The script may implement
  a more thorough reasoning process when this is `true` (or decide by default when `"default"`), or ignore it entirely.
  If implemented, put the reasoning transcript in `reasoning_text` in the output.
- `logprobs`: Scripts without access to token probabilities may ignore it; the caller is
  told by an empty `AiResponse.logprobs` and a warning.
- `web_search`: Scripts with no way to search may ignore it; the caller is told by an
  empty `AiResponse.grounding` and a warning. A script that can search should report
  what it searched for and found in `grounding`.
- `code_execution`: Scripts with no sandbox may ignore it; the caller is told by an
  empty `AiResponse.code_execution` and a warning. A script that runs code should report
  what ran and what it produced in `code_execution`.
- `tool_choice`: Scripts without tool calling may ignore it. A script that ignores it
  behaves as `"auto"`, and any `tool_calls` it returns reach the caller as they are. A
  script that relays to an API with its own control should translate `"none"` into it,
  keeping `tools` in the request where that API needs the definitions beside a tool
  history.
- `format_json`: A hint that the caller wants JSON-formatted output in `text`. The
  script should produce valid JSON in the `text` field when this is `true`. If the
  script cannot guarantee JSON output, it may ignore this flag.
- `file_path`: List of file paths. Scripts that do not support multimodal input
  should ignore this field. Scripts that support it are responsible for reading and
  processing the files themselves: the library passes raw paths, not encoded data.
  Paths are **not filtered by type**. Other providers refuse a file they cannot
  transmit, but only the script knows what it can open, so every path the caller
  supplied arrives as given, including ones the script may not handle. Validate what
  you receive, and report an unusable attachment through the normal error channel
  rather than answering as though you had read it.
- `temperature`: A hint for output randomness, or null to use the script's own default.
  Deterministic scripts may ignore it. A script doing arithmetic on it must handle null.
- `spare_gpu`: Scripts that load no model on a local GPU may ignore it. A script that
  relays to a local server through this library can pass it on to `call_ai()` unchanged,
  which applies the rule of [Sharing the GPU with a caller](warm-up.md#sharing-the-gpu-with-a-caller).
  A script that loads models itself should do the same: reuse a model already in memory
  as it is, and load a new one on the CPU while another model holds the GPU. Such a
  script must not release, on `unload`, a model it found already loaded: that model
  belongs to someone else. Report what was done in the optional `spare_gpu` output
  field; a script relaying through `call_ai()` can copy `AiResponse.spare_gpu` there
  as it is.

---

## 7. Reference Implementation (Python)

This template satisfies all requirements for both `generate` and `embed` modes,
including the `file_path` (list) and `reasoning_text` fields.
Copy and adapt it as a starting point.

```python
#!/usr/bin/env python
# my_llm_script.py
# Implements the LLM-Behaviour Interface for UnifiedAiClient.
from __future__ import annotations
import json
import sys


def build_context(request: dict) -> str:
    """Assemble a context string from system prompt, history, and prompt.

    Args:
        request: The parsed request dict from stdin.

    Returns:
        A formatted string combining system prompt, history, and prompt.
    """
    parts: list[str] = []

    if request.get("system_prompt"):
        parts.append(f"[System]\n{request['system_prompt']}")

    messages: list[dict] | None = request.get("messages")
    if messages:
        for message in messages:
            role = message.get("role", "user").capitalize()
            parts.append(f"[{role}]\n{message.get('content', '')}")

    parts.append(f"[User]\n{request['prompt']}")

    return "\n\n".join(parts)


def handle_generate(request: dict) -> dict:
    """Handle a generate request and return the response dict.

    Replace the body of this function with your actual generation logic.

    Args:
        request: The full parsed request dict.

    Returns:
        A response dict with at least a 'text' key.
    """
    context: str = build_context(request)

    # file_path is now always a list (may be empty)
    file_paths: list[str] = request.get("file_path") or []

    # thinking: True or False when the caller asked, "default" to let the script
    # decide. Compare with `is True`: "default" is a non-empty string, so a plain
    # truthiness test would read it as a request to think.
    thinking: bool = request.get("thinking") is True

    # Replace with real logic.
    result_text = f"Echo: {request['prompt']}"
    reasoning_text = ""

    if thinking:
        # Example: add a reasoning step
        reasoning_text = f"Thinking about: {request['prompt']}"

    return {
        "text": result_text,
        "input_tokens": 0,
        "output_tokens": 0,
        "reasoning_tokens": 0,
        "reasoning_text": reasoning_text,
    }


def handle_embed(request: dict) -> dict:
    """Handle an embed request and return the response dict.

    Remove this function entirely if the script does not support embeddings,
    together with its branch in main(), which then declines the mode.

    Args:
        request: The parsed request dict (contains 'text').

    Returns:
        A response dict with an 'embedding' key (list of floats).
    """
    text: str = request["text"]

    # This template embeds text only, so it refuses what it cannot honour
    # rather than returning a vector that silently ignores it (see 2.4).
    if request.get("file_path") or request.get("dimensions") is not None:
        raise ValueError("this script embeds text only, at its own size")

    # Replace with real embedding logic.
    embedding: list[float] = [0.0]

    return {"embedding": embedding}


def handle_warm_up(request: dict) -> dict:
    """Handle a warm-up request and return the response dict.

    Remove this function entirely if there is nothing to prepare ahead of time,
    together with its branch in main(), which then declines the mode: the
    library reads that as "nothing to warm up" rather than as an error.

    Args:
        request: The parsed request dict (contains 'file_path', 'timeout').

    Returns:
        A response dict with a 'warmed_up' key.
    """
    file_paths: list[str] = request.get("file_path") or []

    # Replace with real preparation: load a model, open an index, read the
    # attachments so they are in the page cache. Do not generate anything.
    _ = file_paths

    return {"warmed_up": True}


def handle_preload(request: dict) -> dict:
    """Handle a preload request and return the response dict.

    Remove this function entirely if the script holds no resident model.

    Args:
        request: The parsed request dict (contains 'keep_alive',
            'context_size', 'extra_options').

    Returns:
        A response dict with a 'preloaded' key.
    """
    # null in either field means "use your own default".
    keep_alive: str | int | None = request.get("keep_alive")
    context_size: int | None = request.get("context_size")

    # Replace with a real model load using these settings.
    _ = (keep_alive, context_size)

    return {"preloaded": True}


def handle_unload(request: dict) -> dict:
    """Handle an unload request and return the response dict.

    Remove this function entirely if the script holds no resident model. If you
    kept handle_preload, keep this one too: they are a pair, and cleanup() sends
    this mode at process exit for every script the process used.

    Args:
        request: The parsed request dict.

    Returns:
        An empty response dict. No fields are inspected.
    """
    # Replace with a real model release.
    return {}


def main() -> None:
    """Entry point. Reads request from stdin, dispatches on mode, writes response."""
    try:
        request: dict = json.loads(sys.stdin.read())
        mode: str = request.get("mode", "generate")

        if mode == "generate":
            response = handle_generate(request)
        elif mode == "embed":
            response = handle_embed(request)
        elif mode == "warm_up":
            response = handle_warm_up(request)
        elif mode == "preload":
            response = handle_preload(request)
        elif mode == "unload":
            response = handle_unload(request)
        else:
            print(f"Unsupported mode: '{mode}'", file=sys.stderr)
            print(json.dumps({"error": {"type": "unsupported_mode"}}))
            sys.exit(1)

        print(json.dumps(response))

    except Exception as exc:
        print(f"Script error: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
```

---

## 8. Integration Checklist for Existing Scripts

For each pre-existing script to be integrated as a `"script"` provider:

- [ ] **Read from stdin, not from CLI args.** Replace `argparse` input with
  `json.loads(sys.stdin.read())`.
- [ ] **Dispatch on `mode`.** Read `request.get("mode", "generate")` and branch
  accordingly. Decline any other mode with `{"error": {"type": "unsupported_mode"}}`
  on stdout and a non-zero exit.
- [ ] **Write one JSON object to stdout, then exit.** Replace any `print()` output
  with a single `print(json.dumps(response))` at the end.
- [ ] **Move all diagnostic output to stderr.** Replace `print(...)` debug/log lines
  with `print(..., file=sys.stderr)`.
- [ ] **Return exit code 0 on success.** Ensure no `sys.exit(1)` is called on the
  happy path.
- [ ] **Return exit code 1 on failure.** Wrap `main()` in a `try/except` that calls
  `sys.exit(1)` after printing the error to stderr.
- [ ] **Handle null fields.** `system_prompt` and `messages` may be `null`.
  Guard with `if request.get("field_name"):` before using them.
- [ ] **Add `reasoning_text` to output** if the script implements thinking.
  Return `""` if not implemented.
- [ ] **Do not write anything else to stdout.** Remove or redirect all intermediate
  print statements.
- [ ] **Respect the timeout** if the script runs long operations (optional but
  recommended).
- [ ] **Consider `warm_up`, `preload` and `unload`** if the script pays a startup
  cost that a first `generate` call would otherwise absorb: loading a model,
  opening an index, reading large attachments. All three modes are optional and
  cost nothing to skip, since an unknown mode already exits non-zero and the
  library treats that as "nothing to do". Implement them only if the script has
  real work to move out of the first call. If you implement `preload`, implement
  `unload` as well: without it, whatever the script loaded outlives the process
  that asked for it.
- [ ] **If the script has its own dependencies:** create a `.venv` in the script's
  directory and install requirements there. ScriptProvider will detect and use it
  automatically. No changes to the calling project's environment are needed.

---

## 9. Testing a Script Manually

Before integrating with UnifiedAiClient, verify the script directly from the terminal.

**Test `generate` mode (no files):**
```bash
echo '{"mode": "generate", "prompt": "Hello", "system_prompt": null, "messages": null, "file_path": [], "temperature": 0.7, "thinking": false, "format_json": false, "timeout": 30}' | python my_llm_script.py
```

**Test `generate` mode (with file):**
```bash
echo '{"mode": "generate", "prompt": "Summarize this.", "system_prompt": null, "messages": null, "file_path": ["/tmp/doc.txt"], "temperature": 0.7, "thinking": false, "format_json": false, "timeout": 30}' | python my_llm_script.py
```

**Test with thinking:**
```bash
echo '{"mode": "generate", "prompt": "What is consciousness?", "system_prompt": null, "messages": null, "file_path": [], "temperature": 0.7, "thinking": true, "format_json": false, "timeout": 60}' | python my_llm_script.py
```

**Test the residency modes,** if the script implements them:
```bash
echo '{"mode": "preload", "keep_alive": -1, "context_size": 8000, "extra_options": null, "timeout": 30}' | python my_llm_script.py
echo '{"mode": "unload", "timeout": 30}' | python my_llm_script.py
```

Expected: a single line of valid JSON on stdout with at least a `"text"` key for
`generate`, and a JSON object (possibly empty) for the other modes.

**Test `embed` mode (if supported):**
```bash
echo '{"mode": "embed", "text": "Hello world"}' | python my_llm_script.py
```

Expected: a single line of valid JSON on stdout with an `"embedding"` key containing
a list of floats.

**Test unsupported mode (if embed is not implemented):**
```bash
echo '{"mode": "embed", "text": "Hello world"}' | python my_llm_script.py
echo $?   # Must be non-zero
```

Expected: a non-zero exit code and a descriptive message on stderr.

**Check exit codes:**
```bash
echo $?           # Unix / macOS
echo %ERRORLEVEL% # Windows
```
