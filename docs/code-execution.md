# Code Execution

`call_ai(code_execution=True)` lets the model write code and run it in its provider's own
sandbox, within the same call: to compute something exactly, analyse data, or draw a
chart. The code it ran, what it printed and the files it produced come back in
`AiResponse.code_execution`. Nothing runs on your machine.

```python
from unified_ai_client import call_ai

response = call_ai(
    provider="google",
    model="gemini-3.5-flash",
    prompt="Plot y = x^2 for x from 0 to 10.",
    code_execution=True,
)

print(response.text)
for run in response.code_execution.runs:
    print(run.status, run.code, run.output)
for file in response.code_execution.files:
    with open(file.name, "wb") as out:
        out.write(file.data)
```

## The `code_execution` parameter

| Value | Effect |
|---|---|
| `False` (default) | No sandbox is offered; `AiResponse.code_execution` is `None`. |
| `True` | The provider's sandbox is switched on, and the model decides whether to use it. |

`AiResponse.code_execution` is a [`CodeExecution`](api.md#codeexecution):

| Field | Holds |
|---|---|
| `runs` | One [`CodeRun`](api.md#coderun) per piece of code that ran, in order. |
| `files` | One [`CodeFile`](api.md#codefile) per file the code produced, with its bytes. |
| `container_id` | On `anthropic`, the sandbox container the code ran in. `None` elsewhere. |

Each `CodeRun` carries `language`, `code`, `output`, `error` and a `status`:

| `status` | Meaning |
|---|---|
| `"ok"` | The code ran and finished. |
| `"error"` | It failed or exited non-zero; `error` holds stderr or the provider's error code. |
| `"timeout"` | The sandbox's time limit stopped it. |
| `"pending"` | Requested, result not back yet. See [In a tool loop](#in-a-tool-loop). |

A failed run is not an exception: the model sees the failure, may fix its code and try
again, and the answer it gives is still an answer. An empty `CodeExecution` means the
sandbox was available and the model answered without it.

A value that is not a `bool` raises `ValueError`, and `code_execution=True` on a provider
without a sandbox raises `UnsupportedOperationError`. Both happen before anything is sent:
without the sandbox the model would still answer, working the result out by itself, and
nothing in the response would say that no code ran. `tool_choice="none"` beside
`code_execution=True` raises `ValueError` too, since on Anthropic it blocks the sandbox
as well.

## Provider support

| Provider | Supported | How |
|---|---|---|
| `google` | ✅ | The `code_execution` tool. Python only. Verified live. |
| `anthropic` | ✅ | The `code_execution_20260521` server tool. Bash and file edits. Verified live, including file downloads and container reuse across calls. |
| `script` | ✅ | Passed in the payload; the script decides. See [the script protocol](script-protocol.md). |
| `openai`, `xai` | ❌ | The code interpreter is on the Responses API, which this library does not speak. |
| `mistral` | ❌ | The code interpreter is on the Agents API, not Chat Completions. |
| `cohere`, `meta`, `groq` | ❌ | No sandbox on their compatibility endpoints. |
| `ollama`, `lmstudio`, `llamacpp` | ❌ | Local servers, no sandbox. |

Whether a provider supports it is a class attribute,
`BaseProvider.SUPPORTS_CODE_EXECUTION`, so `get_provider(name).SUPPORTS_CODE_EXECUTION`
answers it without sending anything.

## Provider notes

### Google

- Python only, at most 30 seconds per run, with a fixed set of libraries (numpy, pandas,
  matplotlib, scikit-learn and others); you cannot install more. If its code fails, the
  model may rewrite and rerun it, up to 5 times.
- Charts come back as PNG files, drawn with matplotlib only. Their `name` is the one
  Google gives them.
- Files you attach with `file_path` are visible to the code. Text and CSV work best.
- No charge beyond tokens. The code and its results are billed as input tokens, and
  `input_tokens` includes them.
- **With function calling.** With `tools` as well, Gemini 3 needs the server-side tool
  invocations returned, and the library asks for them. Gemini 2.5 cannot combine the two
  at all (verified live on `gemini-2.5-flash`), so on a model named `gemini-2.x` the
  library raises `UnsupportedOperationError` before sending. Either one alone works there.

### Anthropic

- The sandbox runs Bash and edits files, with Python 3.11 and common data libraries
  installed, and no network access. A run's `language` is `"bash"` for a command and
  `"text_editor"` for a file operation, whose `code` is the operation's input as JSON.
- Files the code writes to `$OUTPUT_DIR` are downloaded from the Files API during the same
  call. If a download fails, the call still succeeds: the file comes back with
  `data=None` and its `file_id`, and a warning is logged. Either way the file is deleted
  from the Files API by `cleanup()`, at exit at the latest, because an Anthropic file
  never expires by itself: the `file_id` is good for the life of the process only.
- **The container is reused through the history.** Each response that ran code names its
  container, and `response.message` keeps that name. A later call whose `messages` hold
  that turn runs in the same container, with the files written earlier still there. To
  choose a container yourself, pass `extra_options={"container": "<id>"}`. A container
  expires 30 days after creation, and a history pointing at an expired one gets the API's
  error. Start a new conversation, or drop that turn, to get a fresh one.
- Files you attach with `file_path`, or in a user entry of `messages`, are placed in the
  container under `$INPUT_DIR`, where the model finds them by itself. Images and PDFs also
  reach the model directly; text files go to the container only, and are no longer
  inlined; files of any other type (`.xlsx`, `.zip`, audio) are accepted because the code
  can open them. See
  [Multimodal Input](multimodal.md#attachments-in-the-code-execution-container).
- Billed by container time, with a monthly free allowance, and free when the same request
  also uses web search (`web_search=True` on a model with the dynamic search tool). See
  Anthropic's pricing.
- A long turn can stop with `stop_reason: "pause_turn"`. The library resumes it by itself
  in the same container, as it does for [web search](web-search.md#anthropic).
- For another tool version or settings of your own, pass your own definition in
  `extra_options={"tools": [{"type": "code_execution_20250825", "name":
  "code_execution"}]}`. It is used instead of the default one.

## In a tool loop

`code_execution=True` can be combined with `tools`. Pass it on every call of the loop:
the code Parts and blocks are kept in `response.message` and replayed with the history
(see [tool-calling.md](tool-calling.md)). On Anthropic, when one turn both runs code and
calls one of your tools, the code's result arrives with the next call, after you send
your tool results: until then that run is `"pending"`. The container is carried over
through the history, which is what lets it finish.
