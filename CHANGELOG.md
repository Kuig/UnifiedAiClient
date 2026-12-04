# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.12.1] - 2026-12-04

### Fixed

- `spare_gpu=True` on Ollama no longer reloads an instance this process loaded itself. A
  reuse left out every load option, and the server resolves a missing `num_batch` or
  `num_thread` to its default rather than to the instance's value, so the second request
  of a batched workload reloaded the model it had just put on the CPU: onto the GPU, beside
  the caller's model, with the default batch and `keep_alive`. The load options this
  process sends are now remembered per server and model, and a reuse sends them back. An
  instance another process loaded is reused as before.
- `ollama` embeddings: the 413 Ollama answers for an input that fits the context but not
  the batch (`num_batch`) is raised as `ContextLengthError`, like the 400 for an input over
  the context, instead of a plain `NonRetryableHttpError`.

## [0.12.0] - 2026-12-04

### Added

- `Capabilities`, returned by the classmethod `BaseProvider.capabilities()` and carried by
  `ProviderInfo.capabilities`: file classes and the extensions their endpoint decodes,
  embeddable file classes, and whether embeddings, unload, `logprobs`, `web_search`,
  `code_execution` and `spare_gpu` are honoured. Until now `ProviderInfo` exposed three of
  these, and the flags declared after it never reached a consumer; a contract test now fails
  when a public adapter attribute is neither a capability nor excluded on purpose.
- `AiResponse.spare_gpu` reports what `spare_gpu=True` did on the attempt that answered:
  `"reuse"`, `"cpu"`, `"load"`, `"remote"` or `"delegated"`; `None` when it was not asked.
- `LoadedModel.owned`: whether this process will release the model at exit, so a tool can
  tell its own models from its caller's.
- Script protocol: an optional `spare_gpu` field in the `generate` response, for the script
  to report its outcome. Without it the caller receives `"delegated"`.

### Changed

- **Breaking:** `ProviderInfo` drops `file_types`, `supports_unload` and
  `supports_embeddings`; read `capabilities.file_types`, `capabilities.unload` and
  `capabilities.embeddings` instead.
- `ProviderInfo.local` is derived from the adapter's `REMOTE` flag rather than from whether
  its registry entry names a credential. The values are unchanged.
- `spare_gpu` on Ollama asks `/api/show` for a resident model's weights once per digest
  rather than on every attempt.

## [0.11.0] - 2026-12-03

### Added

- `spare_gpu=True` on `call_ai()`, `get_embedding()`, `get_embeddings()`, `warm_up()` and
  `preload_model()` leaves the local GPU to the models already on it, for a tool that may
  be called by a model running on the same Ollama server. Before each attempt `/api/ps`
  is read. A model already in memory, under its own name or a tag built on the same
  weights, is reused where it is, with its own context window and residency, and is not
  unloaded by `cleanup()`. A model that is not in memory loads on the CPU while another
  model holds GPU memory, and normally otherwise. Cloud providers honour it by doing
  nothing, `script` receives it as a new `spare_gpu` payload field, and `lmstudio` and
  `llamacpp` refuse it before sending. Verified live on Ollama 0.40.19. See
  [docs/warm-up.md](docs/warm-up.md#sharing-the-gpu-with-a-caller).
- `list_loaded_models(provider)` returns what a provider holds in memory and where, as
  `LoadedModel` entries (exported) with a derived `placement` of `"gpu"`, `"cpu"` or
  `"split"`. `ollama` reads `/api/ps`, cloud providers answer `[]`, and `lmstudio`,
  `llamacpp` and `script` raise `UnsupportedOperationError`.
- `BaseProvider.REMOTE` and `BaseProvider.SUPPORTS_SPARE_GPU` say which providers run
  their models elsewhere and which steer a local load.

### Fixed

- `docs/warm-up.md` said that an Ollama request without `keep_alive` resets a loaded
  model's timer to the server default. It leaves the timer as it was (verified on
  0.40.19); only a model that request loads gets the default.

## [0.10.0] - 2026-12-03

### Added

- `call_ai(code_execution=True)` lets the model run code in its provider's own sandbox,
  within the same call. The code, its output and the files it produced (charts, say)
  come back in `AiResponse.code_execution`, a `CodeExecution` holding `CodeRun` and
  `CodeFile` entries, all exported. Supported on `google` (the `code_execution` tool,
  verified live), `anthropic` (the `code_execution_20260521` server tool, verified
  live; files are downloaded from the Files API in the same call, and the
  container is reused through the history) and `script` (a new `code_execution` payload
  field and an optional `code_execution` reply object). Refused before sending on every
  other provider, for a non-bool value, together with `tool_choice="none"`, and beside
  `tools` on Gemini 2.x, which answers that pair with a 400. See
  [docs/code-execution.md](docs/code-execution.md).
- `BaseProvider.SUPPORTS_CODE_EXECUTION` says which providers honour it.
- On `anthropic` with `code_execution=True`, attached files are placed in the sandbox
  container (`container_upload`, under `$INPUT_DIR`), for the current turn and for every
  user entry of `messages`, so the code can open them. Images and PDFs still reach the
  model directly as well. Files with no block of their own (`.xlsx`, `.zip`, audio, an
  unrecognised extension) are accepted there instead of raising `UnsupportedFileError`.
  Verified live on `claude-haiku-5-5`, including a container reused through the history.
- `anthropic` `warm_up(file_paths=...)` uploads the files ahead of time, as `google`
  does, into the cache `call_ai()` reads.

### Changed

- `anthropic` uploads image and PDF attachments once through the Files API and sends
  them by `file_id`, instead of base64 inside every request: a file on a history entry is
  no longer re-encoded and re-sent on every turn, and the 32 MB request limit no longer
  bounds the attachments. `cleanup()`, run at exit, deletes the uploads. Unlike a Gemini
  upload, an Anthropic file never expires, so a process killed before its `atexit`
  handlers leaves its uploads on the organisation's storage.
- On `anthropic` with `code_execution=True`, text attachments go to the container only
  and are no longer inlined into the prompt: the model reads them by running code, and a
  large file meant for the code is not also paid for in input tokens.
- `thinking=False` asks for the lowest reasoning level each model accepts, and
  `thinking=True` for a level above its default, looked up per model family where the
  accepted values differ. `False` now sends `low` to GPT-6, Mistral Large 4, Grok 4.5 to
  4.7, Grok 3 Mini and Groq's GPT-OSS, where `none` is a 400; `True` sends `xhigh` to
  Grok 4.5 to 4.7, whose default is `high`, and `default` to Groq's Qwen. Unknown names
  keep `none` and `high`, which now include GPT-5 before 5.1 and the o-series, all
  retired or shutting down on December 11, 2026. Verified offline only.
- On `google`, `thinking=False` sends each line's floor instead of a flat `MINIMAL`,
  which was a 400 on 3.1 Pro, 3.7 and 3.8 Flash and the `-latest` aliases (verified
  live). Gemini 2.5 Flash and Flash-Lite keep a budget of 0; 2.5 Pro, which refused it,
  is retired on December 1, 2026 and gets no floor of its own. A model name without a version is now read as a recent one and gets a
  `thinking_level`, like the aliases it names.
- On `anthropic`, `thinking=True` on Claude 4.6 and later also sends
  `output_config.effort: "high"`: above or at the default, never `xhigh` or `max`.
- The OpenAI-compatible hook is now `_reasoning_payload(thinking, model)`; a subclass
  overriding it adds the `model` argument.
- On `anthropic`, the `data` of `AiResponse.message["provider_state"]` is now
  `{"content": [...], "container": id}` instead of the bare list of content blocks, so a
  history carries the code execution container along. The state stays opaque, and a
  history saved by an earlier version, with the list, still replays.
- The live tests and the documentation examples moved off `gemini-2.5-pro` and
  `gemini-2.5-flash`, which Google retires on December 1, 2026, and off
  `gemini-3.5-flash`, which the API already routes to `gemini-3.6-flash`. Tests about
  Gemini 2.x behaviour now run on `gemini-2.5-flash-lite`.

### Removed

- On `google`, the `thinking_budget` of 1024 sent with `thinking=True` to models older
  than Gemini 2.5. Every one of them is retired, on the Gemini Developer API and on
  Vertex AI alike; a Gemini 2.x name now gets the 2.5 budget.

### Fixed

- The reasoning trace is requested whatever `thinking` is, and read wherever an endpoint
  puts it. `anthropic` asked for `display: "summarized"` only with `thinking=True`, so on
  Claude 5 with `"default"` (thinking by default) and on Opus 5.5 and Fable with `False`
  (thinking that cannot be switched off) the model reasoned and `reasoning_text` came
  back empty. The OpenAI-compatible providers now also read the `reasoning` field
  (Groq), Mistral's `thinking` chunks, which turned `AiResponse.text` into a list, and a
  leading `<think>` block left inside the answer (Groq's raw format, LM Studio), which is
  moved out of `text`.
- `google` counts in `input_tokens` the intermediate turns of a built-in tool (the code
  and its results, the search results), which Google bills as input and reports apart
  from the prompt. A code execution call measured live reported 120 input tokens out of
  621 billed.
- `cleanup()` deletes the files Anthropic's code execution produced. They were downloaded
  and then left on the Files API, where nothing expires them. A `CodeFile.file_id` is
  therefore valid for the life of the process only.
- `google` uploads a file again when it changed on disk. The upload cache was keyed on
  the path alone, so an edited file kept being served from its first upload and the model
  answered about content the caller no longer had. The key is now the path, the size
  and the modification time, through the new internal `file_utils.upload_cache_key()`,
  shared with `anthropic`.

## [0.9.2] - 2026-11-26

### Fixed

- `google` works with `google-genai` 3.x. The SDK's 3.0 release moved the default API
  version of the Gemini Developer API from `v1beta` to `v1`, where every request to a
  Gemini 2.5 model failed with a 400 (thinking, JSON mode, function calling and search
  are not enabled there), and the `-latest` aliases and some preview models are not
  served. The adapter now builds its client on `v1beta` explicitly, unless
  `GOOGLE_GENAI_API_VERSION` is set or the client runs on Vertex AI, whose own default
  stays in charge. The dependency is unchanged, `google-genai>=1.62.0`, and a clean
  install receives 3.x.
- `silence_sdks()` also quiets `httpx2`, the HTTP client `google-genai` uses from 3.0.
- `google` no longer retries an error that no attempt can change. Every error of the SDK
  was retried, so a 400 cost four attempts and the whole backoff before reaching the
  caller. A 4xx other than 408, 409, 425 and 429, and a 501, now fail on the first
  attempt, raised as a subclass of the SDK's own `ClientError` or `ServerError` that is
  also a `NonRetryableError`. The rule on status codes is the one the HTTP adapters
  already followed.
- `google` media embeddings work. `get_embedding(file_path=...)` uploaded each file and
  sent its Files API reference, which `embed_content` refuses with a 400 for every
  medium, so no Google media embedding had ever succeeded. Media now travel inline, and
  a text file is inlined into the text, as on the other adapters. Media on
  `gemini-embedding-001`, which would ignore an inline image without an error and return
  the vector of the text alone, raise `UnsupportedFileError` before sending.
- `google` refuses `web_search=True` together with `tools` on Gemini 2.x with
  `UnsupportedOperationError`, before anything is uploaded or sent. Gemini 2.5 cannot
  combine the two, with or without the server-side tool invocations the adapter asks for,
  and answered with a 400 that was then retried. A model name without a version is
  treated as a recent model.
- `google` sends a thinking level, not a thinking budget, to every model from Gemini 3
  on. The check matched the substring `gemini-3`, so a `gemini-4` model would have
  fallen back to the budget form.

## [0.9.1] - 2026-11-25

### Added

- `call_ai(tool_choice="none")` forbids tool calls while the definitions and a history of
  earlier calls and results still travel, for the text-only closing turn of a tool loop
  that reached its round limit. The default `"auto"` changes nothing on the wire. Sent as
  the provider's own control on `anthropic` (`{"type": "none"}`), `google`
  (`FunctionCallingConfig(mode="NONE")`), `openai`, `mistral`, `groq`, `xai`, `lmstudio`
  and `llamacpp` (`"none"`), and as a new `tool_choice` field of the `script` protocol.
  On `ollama`, `meta` and `cohere`, which have no such control, the definitions are left
  out instead. The new flag `BaseProvider.TOOL_CHOICE_FIELD` says which. Any other value,
  and `"none"` together with `web_search=True`, raises `ValueError` before sending. After a
  tool history `gemini-3.5-flash` may still return a function call under mode NONE (seen
  live), so a loop must still check `tool_calls`.
- `get_embeddings(batch_size=N)` sends at most `N` texts per request, each batch with its
  own retries and its own `sleep_time`, and returns the vectors in input order. The
  default `None` sends one request, as before. A value that is not a positive integer
  raises `ValueError` before sending.
- `ContextLengthError`, a `NonRetryableHttpError`, raised by `ollama` when an embedding
  input is longer than the model's context and `extra_options` sets `truncate: False`.
  Ollama does not say which input it was, so `indices` gives the positions of the inputs
  in the failing request, and `input_index` the one position when there was a single one.
- The `embed` payload of the `script` protocol gains an optional `extra_options` field,
  the configured and call-time options merged as in `generate`, present only when
  non-empty.

### Fixed

- `ollama` embeddings drop model options no longer: the call-time `extra_options` of
  `get_embedding()` and `get_embeddings()` reach the request's `options` (`num_gpu`,
  `num_thread`, `context_size` as `num_ctx`), so an embedding model can run on the CPU
  with `{"num_gpu": 0}` beside a chat model on the GPU. The options registered via
  `configure_provider()` still do not reach `/api/embed`, since they are written for the
  chat model.
- `preload_model()` and `warm_up()` on `ollama` load an embedding-only model, which
  `/api/chat` refuses with 400 "does not support chat", through `/api/embed` instead.
  Until now the first raised and the second returned `False`.

## [0.9.0] - 2026-11-21

### Added

- `call_ai(web_search=True)` lets the model search the web through its provider's own
  search tool and returns what it searched for and found in `AiResponse.grounding`, a new
  `Grounding` (`queries`, `sources` as a list of the new `WebSource`, and Google's
  `search_suggestions`). Supported on `google` (the `google_search` tool, verified live,
  alone and beside function declarations), `anthropic` (the `web_search` server tool, in
  the version each model takes), `openai` (`web_search_options`, on its search models
  only) and `script`, where the protocol gains a `web_search` field in and an optional
  `grounding` field out. `BaseProvider.SUPPORTS_WEB_SEARCH` says which; every other
  provider refuses the request before sending.
- `anthropic` resumes a turn its server-side tool loop paused (`stop_reason:
  "pause_turn"`), up to 5 times, and returns it as one response. A turn still paused
  after that raises `NonRetryableError` instead of coming back unfinished.

### Fixed

- `anthropic` no longer drops a `tools` list passed in `extra_options` when `call_ai()`
  also declares `tools`: the two are joined.

## [0.8.1] - 2026-11-13

### Added

- `classify_file()` and `validate_files()` are exported from `unified_ai_client`, so a
  consumer can check attachments against a provider before calling it, with the same
  rules and the same exceptions `call_ai()` uses.

### Changed

- `validate_files()`'s `extensions` argument is keyword-only, fixed before the function
  became public.

## [0.8.0] - 2026-10-25

### Added

- `call_ai(logprobs=N)` returns the log probability of each generated token in
  `AiResponse.logprobs`, a list of the new `TokenLogprob`, with the `N` most likely
  alternatives per position (`0` to `20`). Supported on `ollama` (verified live on
  `/api/chat` and `/api/generate`), `openai`, `mistral`, `llamacpp` and `script`, where the
  protocol gains a `logprobs` field in and out. `BaseProvider.SUPPORTS_LOGPROBS` says which;
  every other provider refuses the request before sending. `google` is among them: its
  Developer API enables log probabilities on no current Gemini model.

### Fixed

- `None` resets a provider option to its default instead of being registered.
  `configure_provider("ollama", context_size=None)` used to store the `None`, which reached
  Ollama as `"num_ctx": null`, so a registered context size could not be taken back;
  `timeout=None` left a `None` deadline that made the request wait forever. The same
  holds for a `null` in `config.json`, and a `None` in a call's `extra_options` no longer
  overrides the registered value.

## [0.7.0] - 2026-10-25

### Added

- `AiResponse.message`: the turn as a `messages` entry, with `tool_calls` as
  `{"id", "name", "arguments"}` and a JSON-serialisable `provider_state` the same provider
  replays as it is. `ToolResult.to_message()` returns the matching `role: "tool"` entry.
  Appending both runs a tool loop of any length on every provider, including Claude with
  thinking on (signed thinking blocks travel back) and Gemini 3 (thought signatures travel
  back; without them the API answers 400). Verified live on `gemini-3.5-flash`.
- Script protocol: a script declines a mode by exiting non-zero with
  `{"error": {"type": "unsupported_mode"}}` on stdout. `get_embedding()` then raises
  `UnsupportedOperationError` on the first attempt instead of spending the retry budget, and
  `warm_up()`, `preload_model()` and `unload_model()` log the decline at debug level instead
  of a warning. Backward compatible: a script without the marker behaves as before.
- Audio on `ollama`: WAV, MP3 and FLAC travel in `images[]` on `/api/chat` and
  `/api/generate`, verified live on Ollama 0.40.11 with `gemma4:e2b`. Other audio formats,
  which the server answers with a 400, are refused before anything is encoded.
  `list_models("ollama")` reports `"audio"` in `file_types` when `/api/show` lists it.
- `BaseProvider.SUPPORTED_EXTENSIONS` narrows a supported file class to the extensions an
  endpoint decodes, checked by `validate_files()` alongside the class itself.

### Fixed

- `role: "tool"` history entries are converted on `anthropic` (a `tool_result` block, with
  parallel results and a following prompt merged into one user turn) and `google` (a
  `function_response` Part, named from the entry or from the call its `tool_call_id`
  points to), where they used to be passed through unconverted. `ollama` now sends
  `tool_name` and `tool_call_id` with each tool result.
- The OpenAI-compatible providers send history `tool_calls` arguments as the JSON string
  the API requires, not as an object.
- A call with an empty prompt, no file and a history no longer appends an empty user turn.

### Changed

- An option key an adapter drops is now named in a log record instead of vanishing: `DEBUG`
  for a library key another provider owns or an Ollama field of another endpoint, `WARNING`
  for a key `google` cannot forward to `GenerateContentConfig`.
- `load_secrets()` logs a `WARNING` naming any `secrets.json` key no provider reads (values
  are never logged; keys starting with `_` are comments). `load_config()` does the same when
  the file or the requested section is not a JSON object.

## [0.6.0] - 2026-10-25

### Added

- `list_providers()` returns the providers usable right now as `ProviderInfo` objects: cloud
  providers with a credential (or an explicit `url`), local servers that answer a one second
  probe, and `script`. `probe_local=False` skips the network entirely.
- `list_models(provider)` returns a provider's models, queried live, as `ModelInfo` objects with
  `reasoning`, `tool_use`, `file_types`, `embeddings` and `context_length`. A field the provider's
  listing does not report is `None` (unknown), never `False`. Ollama reports all of them through
  `/api/show`, Google through its SDK, Anthropic from the model name; the OpenAI-compatible
  providers expose only the id. `script` raises `NotImplementedError`.
- `BaseProvider.list_models()` (concrete, raises `NotImplementedError` by default), plus the
  class-level `SUPPORTS_EMBEDDINGS` and `PROBE_PATH`. An adapter written before them keeps
  working unchanged.
- `get_embedding()` takes keyword-only `file_path`, `dimensions`, `timeout`, `max_retries`,
  `retry_base_delay`, `sleep_time` and `extra_options`, and `text` may be empty when files
  are given. Media are embedded with the text into one vector on `ollama` (image, audio),
  `llamacpp` (image, audio, video) and `google` (image, audio, video, PDF with
  `gemini-embedding-2`); `dimensions` requests a shorter Matryoshka vector on `ollama`,
  `google` and `openai`, and is refused elsewhere rather than ignored. Verified live on
  Ollama with `embeddinggemma-2` and on Google with `gemini-embedding-2`.
- `get_embeddings(provider, model, texts)`, the batch counterpart for text, one request where
  the endpoint takes a list.
- `UnsupportedOperationError` (a `NonRetryableError` and a `NotImplementedError`) and
  `EmptyResponseError` (a `NonRetryableError` and a `RuntimeError`), replacing the plain
  `NotImplementedError` and `RuntimeError` the embedding paths raised, so neither is retried.
- `BaseProvider.embed(EmbeddingRequest)`, the method adapters now implement, and
  `SUPPORTED_EMBEDDING_FILE_TYPES`. `get_embedding(model, text)` is no longer abstract; an
  adapter that overrides it keeps working, served one text at a time.
- `script` protocol: the `embed` payload gains the optional `file_path` and `dimensions`
  fields, sent only when set, so existing scripts see no change for text.
- Video attachments: `classify_file()` has a `video` class (`.mp4`, `.webm`, `.mov`, `.avi`,
  `.mpeg`, `.mpg`). `llamacpp` sends them as llama-server's `input_video` block and `google`
  uploads them through the Files API like any other file; every other provider raises
  `UnsupportedFileError`. These extensions used to classify as `unknown` and be refused
  everywhere.
- `ModelRefusalError` (a `NonRetryableError`), raised when a provider declines on policy
  grounds instead of answering, with `provider`, `category`, `explanation` and
  `partial_text`. Anthropic raises it for `stop_reason: "refusal"`, which used to come back
  as an empty or truncated `AiResponse`.

### Changed

- **Breaking (behaviour):** the library no longer invents sampling or residency values. A
  `temperature`, `top_k`, `top_p` or `keep_alive` that neither the call nor
  `configure_provider()` sets is now left off the request, so the provider's own default
  applies, and on a local server the model's own preset. Previously every request carried
  `temperature=0.7`, and Ollama requests also carried `top_k=64`, `top_p=0.95` and
  `keep_alive="15m"`, overriding the Modelfile. The newer reasoning models reject any
  explicit temperature, so the invented value also turned a plain call into a 400. To keep
  the old output, configure the old values:
  `configure_provider("ollama", temperature=0.7, top_k=64, top_p=0.95, keep_alive="15m")`.
  `BaseProvider.DEFAULT_TEMPERATURE`, `OllamaProvider.DEFAULT_TOP_K` and
  `OllamaProvider.DEFAULT_TOP_P` are removed.
- Anthropic still sends `max_tokens=8192` when none is set, because `/v1/messages` requires
  the field. The value is now `AnthropicProvider.DEFAULT_MAX_TOKENS` and is documented.
- **Breaking (script protocol):** `temperature` in the `generate` payload is now
  `float | null`, like `top_k` and `top_p`, null meaning "use your own default". The
  `preload` payload's `keep_alive` is nullable too. A script doing arithmetic on either must
  handle null.
- `preload_model()`'s `keep_alive` now defaults to `None`, like `warm_up()`'s.

- Ollama: an `extra_options` key that names a request-level field of the endpoint in use
  (`think`, `format`, `truncate`, `shift`, `logprobs`, `top_logprobs`; on `/api/generate`
  also `raw`, `suffix`, `template`, `context`; on `/api/embed` `truncate` and `dimensions`)
  now goes into the request body instead of the model `options`, where Ollama discarded it
  with only a server-side warning. Being merged last, `{"think": "high"}` and a JSON-schema
  `format` override what `thinking` and `format_json` derive. A completion-only field on a
  chat request raises `NonRetryableError`, pointing at `use_generate`.

- Anthropic: `thinking=True` asks for `"display": "summarized"` from Claude 4.7 on, where the
  API otherwise returns thinking blocks with empty text, so `reasoning_text` was always
  empty there. `reasoning_is_summary` is now `True` for a Claude 4 or later trace, which is a
  summary, not the raw chain of thought.
- Anthropic: with thinking on, an explicit `temperature`, `top_k` or `top_p` is dropped with
  a warning (the API refuses them). `temperature` used to be forced to `1`; it is now left
  out, the same default without sending a value.

- OpenAI-compatible family: `API_PREFIX` (default `/v1`) builds every request path, and
  `_reasoning_payload(thinking)` maps `thinking` onto request fields. A subclass sets the
  first when its API lives elsewhere and overrides the second when its reasoning control is
  not a single string field; a dict it returns is merged with the caller's own under the
  same key. Purely additive for existing subclasses.
- `meta` now targets Meta's Model API at `https://api.meta.ai` (models such as
  `muse-spark-1.3`). It used to point at `https://api.llama-api.com`, a third-party domain,
  and Meta's Llama API preview it stood in for has closed. Verified against Meta's
  documentation, not live.

### Fixed

- `get_embedding()` now goes through the same retry, `sleep_time` and timeout handling as
  `call_ai()`. It used to call the adapter directly: a transient 429 failed at once, a
  configured `sleep_time` was ignored, and `script` waited a hard-coded 300 seconds
  regardless of the configured timeout.
- An HTTP 501 Not Implemented is no longer retried: it says the server does not do what was
  asked (Ollama answers it for media sent to an embedding model without the encoder).
- llama.cpp ignored `thinking` altogether. It now sends `reasoning_effort` (`"none"` is
  llama-server's own off switch) together with `chat_template_kwargs.enable_thinking`, which
  Qwen-style templates such as MiniCPM-V 4.5's read instead; a `chat_template_kwargs` in
  `extra_options` is merged, its keys winning.
- Cohere ignored `thinking`; its compatibility API takes `reasoning_effort` `"none"` and
  `"high"`, now sent for `False` and `True`.
- `meta`, `groq` and `xai` declared embeddings support they do not have: none of them
  documents an embeddings endpoint. `SUPPORTS_EMBEDDINGS` is now False for all three, and
  `get_embedding()` raises `NotImplementedError` before sending anything.
- Anthropic ignored `format_json` entirely, although it is documented as forcing JSON. The
  Messages API has no schema-less JSON mode, so `format_json=True` now raises
  `NonRetryableError` unless `extra_options` carries a schema in
  `output_config.format`, which is sent as given.
- Anthropic `thinking=False` was a 400 on Claude Opus 5.5, Fable and Sonnet 5.5, which
  refuse `{"type": "disabled"}`. Sonnet 5.5 now gets `{"type": "between_tools"}`; Opus 5.5 and
  Fable, which cannot turn thinking off, get `output_config.effort: "low"` instead (an effort
  set in `extra_options` wins). Verified against Anthropic's documentation, not live.
- Ollama's `use_generate` sends the system prompt in `/api/generate`'s own `system` field
  instead of refusing it, sends `think` for `thinking=True`/`False` instead of dropping it,
  and reads the trace back from the response's `thinking` field into `reasoning_text`,
  which was always empty. Only `tools`, `tool_results` and `messages` are still refused.
- `preload_model()` honours the `keep_alive` registered via `configure_provider()`. It used
  to send a hard-coded `"15m"`, so the model was loaded with one residency and then served
  by every `call_ai()` with another. Applies to Ollama and `script` alike.
- `script` receives what was registered through `configure_provider("script", ...)`. The
  `generate` and `preload` payloads used to carry only the call-time `extra_options`, so
  configured script settings, and a configured `temperature`, `top_k`, `top_p` or
  `max_tokens`, never reached the script. `warm_up` and `preload` also fall back to a
  configured `keep_alive` and `context_size`.
- `docs/configuration.md` listed `top_k` / `top_p` as defaulting to `64` / `0.95` on every
  provider; only Ollama ever applied them.

## [0.5.8] - 2026-09-12

### Changed

- The provider registry (`get_provider()`, `configure_provider()`, `cleanup()`,
  `unload_model()`, and the four module-level registries behind them) moved out of
  `client.py` into a new `unified_ai_client/registry.py`. `client.py` keeps `call_ai()`,
  `preload_model()`, `warm_up()` and `get_embedding()`. Purely internal: `__init__.py`
  re-exports both halves under the same public names, so `from unified_ai_client import
  get_provider, cleanup` is unaffected. Only code importing `unified_ai_client.client.get_provider`
  directly (or the module itself) needs to update its import.
- `get_provider()`'s dispatch is now table-driven from a single `_PROVIDER_SPECS` registry
  instead of duplicating the provider list by hand across an `if`/`elif` chain, eight
  eager `api_key_*` lookups, a hand-written `ValueError` message, and two docstrings in
  `client.py` alone, plus three separate hand-typed tables in the test suite. Adding a
  provider is now one entry in `registry.py` instead of edits spread across several files.
- The test suite's own provider/class tables (`test_provider_contracts.py`'s
  `_PROVIDER_CLASSES`, `test_warmup.py`'s `_ALL_PROVIDER_CLASSES`) are now derived from
  the same registry instead of being independently hand-typed and unsynchronized with
  each other. `TestDispatch` collapsed from 12 near-identical methods to one `subTest`
  loop over that table. The three duplicated live "reply with PONG" smoke tests
  (Google, Anthropic, OpenAI) consolidated into one `TestLivePongSmoke`, and the seven
  duplicated `load_secrets(...).get(key) or self.skipTest(...)` guards became a shared
  `RequiresCredential` mixin.

### Fixed

- `get_provider()` now looks up only the one credential the requested provider actually
  needs. Every cache miss used to compute all eight cloud providers' secrets
  unconditionally, including for `"ollama"` and `"script"`, which use none of them.

## [0.5.7] - 2026-09-12

### Fixed

- Ollama's `use_generate` no longer silently drops `tools`, `tool_results`, `messages` or
  `system_prompt`. That option routes to `/api/generate`, which has no place for any of the
  four, and `call()` posted only the prompt (and any images) without ever reading them,
  so a caller who turned it on lost its system prompt, its history and its tool calling with
  no error. It now raises `NonRetryableError` naming whichever of the four are set, before any
  of the now-pointless file or history processing runs.

## [0.5.6] - 2026-09-08

### Fixed

- `cleanup()` no longer loses track of a model whose `unload_model()` call fails.
  `_LOADED_MODELS` used to be cleared before the unload attempts, so a single provider
  failing to release lost the tracking for every model in that call, itself included, and
  no later `cleanup()` retried it. It is now cleared entry by entry, only on success.
- Anthropic and Google no longer send an empty text block or Part when the prompt is empty
  but a file is attached. `call_ai(m, prompt="", file_path="photo.png")`, a legitimate
  "describe this" call with the instruction in the system prompt, used to produce a block
  both APIs reject.
- A history message's `content`, `files` and `tool_calls` are preserved together on every
  provider. Anthropic dropped the file when `tool_calls` was present, Google dropped the
  text, and Ollama dropped the tool calls, three different bugs from the same shape: an
  exclusive branch on `tool_calls` where the fields should have been handled independently.
- `openai_compat`'s message builder now preserves `tool_call_id` on a `role: "tool"` history
  entry, which a consumer reconstructing a third turn after `tool_results` has to supply by
  hand and which used to be read from nowhere and silently dropped, producing a 400.
- `set_verbosity()` is now protected by a lock. Two concurrent calls could previously leave
  a handler attached to the logger that nothing referenced any more, duplicating every line
  this library logs with no later call able to detach it.

## [0.5.5] - 2026-09-08

### Fixed

- Options that belong to this library no longer travel to an endpoint that never
  defined them. `context_size` and `use_generate` reached the body of
  `/v1/chat/completions` on every OpenAI-compatible provider, and Google's
  `disable_safety` and friends reached Ollama's model `options`. Only Ollama filtered
  anything, and only in one direction. Copying `config.json.example`, which shipped
  `"context_size": 0` for `lmstudio` and `llamacpp`, was enough to trigger it: harmless
  noise on a permissive local server, a 400 on a strict cloud endpoint. Options the
  library does not define are still forwarded verbatim, which is unchanged and is the
  point of `extra_options`.
- A `temperature` registered through `configure_provider()` now reaches the payload. It
  was the last common lever still defaulting to a value rather than `None`, so "not given"
  and "given 0.7" were indistinguishable and the configured value was overwritten on every
  call, while `top_k` and `top_p` beside it were honoured.

### Changed

- Everything the adapters had in common moved onto `BaseProvider`: option merging, the
  three-source resolution of a common lever, the option namespace and its filter, timeout
  resolution, the reasoning-token split, and the attachment partition with a single
  wording for its refusal. Two of those had already drifted into behaving differently in
  different copies.
- `preload_model()` is a concrete no-op instead of `@abstractmethod`, matching `warm_up()`,
  `unload_model()` and `cleanup()`. Three stub overrides are gone, and a contract test now
  holds it and `SUPPORTS_UNLOAD` together.
- `LM Studio` and `llama.cpp` declare `LAZY_MODEL_LOAD = True` instead of each carrying a
  verbatim copy of the same 27-line `warm_up()`.
- `temperature` is `float | None = None` in `call_ai()` and `AiRequest`. Every existing
  call keeps compiling and keeps sending the same value: the `0.7` that was the signature
  default is now `BaseProvider.DEFAULT_TEMPERATURE`, applied when neither the caller nor
  the configuration supplies one. The `script` protocol still receives a concrete float,
  never `null`, since `docs/script-protocol.md` declares that field non-nullable.
- `config.json.example` no longer lists `context_size` under `lmstudio` and `llamacpp`. It
  never had an effect there and is now explicitly dropped.

## [0.5.4] - 2026-09-08

### Added

- `ProviderHttpError` and `NonRetryableHttpError`, both importable from
  `unified_ai_client`. An HTTP error from a provider endpoint now carries the message the
  provider actually sent, read out of the response body, in `detail` and in `str(exc)`.
  Both subclass `urllib.error.HTTPError`, so existing handlers keep working.

### Fixed

- An HTTP error status no longer arrives as a bare `HTTP Error 400: Bad Request`. The
  three urllib-backed adapters never read the response body, which is where every one of
  these APIs says what it rejected, so a wrong model name, a malformed payload and an
  unsupported parameter were indistinguishable from each other at the call site.
- A 4xx no longer consumes the retry budget. No HTTP provider raised `NonRetryableError`
  at all, so a rejected credential (401), an unknown model (404) or a malformed request
  (400) cost four attempts and 5+10+20 = 35s of backoff before reporting a failure that
  the first response had already settled. The four transient client codes, 408, 409, 425
  and 429, plus every 5xx and any connection failure, stay retryable as before.

### Changed

- The urllib transport moved into a single module, `unified_ai_client/http.py`. The three
  HTTP adapters keep their own `_post`/`_get`, now thin wrappers that resolve the URL and
  add their authentication headers through a new `_auth_headers()` hook. Status
  classification and error-body extraction live in one place instead of being absent from
  three.
- `REQUIRES_API_KEY`, `SECRETS_KEY` and `_require_api_key()` moved onto `BaseProvider`.
  `anthropic` and `openai_compat` carried the same check with a character-for-character
  identical error message; there is now one copy. Adapters that need no credential inherit
  a check that returns before touching anything they do not define.

### Upgrade note

Not breaking for exception handlers: a handler catching `urllib.error.HTTPError`,
`OSError` or `Exception` still catches these. What changes is the timing. A 4xx now
surfaces immediately rather than after roughly 35 seconds of backoff, and the message it
carries is the provider's own rather than the HTTP reason phrase. Code that relied on a
4xx eventually being retried into success will now see it fail on the first attempt, which
is the intended correction: that retry could never have succeeded.

## [0.5.3] - 2026-09-08

### Fixed

- A script's stdout and stderr are now decoded as UTF-8 instead of the platform's locale
  encoding, which is `cp1252` on Windows, the platform this project develops on. The
  documented JSON payload happened to survive the old behaviour, since `json.dumps()`
  escapes every non-ASCII character by default, but a script's stderr on a crash is raw
  text and could come back as mojibake or trigger a decode error.
- Ollama: an explicit `top_k`/`top_p`/`temperature` passed to `call_ai()` now wins over
  the same key registered via `configure_provider()`, matching the precedence
  `docs/configuration.md` documents. `_fold_options()` used to run after those three were
  set from the request and silently overwrote them.
- Ollama: an attachment is no longer read and base64-encoded on a tool-result
  continuation, where the result was always discarded. `call_ai()` now logs a warning
  when `file_path` and `tool_results` are both set, on every provider, since the file is
  never attached to that turn either way and previously vanished without a trace.
- The script provider's `preload_model()`, `warm_up()` and `unload_model()` distinguish a
  genuine failure (a timeout, a malformed response, a missing interpreter) from a mode the
  script does not implement. All three used to catch every exception and report "not
  implemented", discarding the real error, including the script's own stderr.
- `preload_model()` no longer emits a `UserWarning` via the stdlib `warnings` module, the
  one place in the library that did not log through `logging`. `set_verbosity("silent")`
  did not silence it, since it never reached the `unified_ai_client` logger tree.
- Google: a prompt blocked by safety or content filters now logs the `block_reason`
  instead of silently returning `AiResponse(text="")`, indistinguishable from the model
  saying nothing. A failed delete during `cleanup()` is now logged at `debug` instead of
  being swallowed without a trace, the same failure `cleanup()` exists to prevent.

### Documentation

- Corrected several references to a class method that does not exist
  (`_build_file_content_blocks`, `_build_user_content` in `openai_compat.py`'s own
  docstring and in `CLAUDE.md`): the real hook is `_build_native_block()`.
- `google.py`'s `_build_thinking_config()` type hint corrected to `bool | str`, matching
  what it actually receives.
- `load_secrets()`'s credential table now lists all nine supported environment variables,
  not three.
- `docs/api.md` corrected to say that a script implementing `preload` performs a real
  load, matching `docs/warm-up.md` and the code.
- `ARCHITECTURE.md`'s codemap now lists `verbosity.py`.

## [0.5.2] - 2026-09-08

### Changed

- `call_ai()` no longer sends `top_k` and `top_p` unless the caller asks for them. Both
  defaulted to Gemini-shaped values (64 and 0.95) and were sent on every request, which made
  `openai` reject every call: `top_k` is not part of the Chat Completions schema. Ollama keeps
  64 and 0.95 as its own documented defaults, so generation there is unchanged.
- **Script protocol**: `top_k` and `top_p` in the `generate` payload may now be `null`, meaning
  "use your own default". Scripts that read either value without a null check need updating.
- `call_ai(timeout=...)` defaults to `None` instead of 300, and resolves to the timeout
  registered for the provider. See the fix below.
- `configure_provider()` merges on top of the provider's `config.json` section instead of
  replacing it.

### Fixed

- A timeout registered with `configure_provider()` now applies to generation. `call_ai()`
  defaulted to a hard 300 seconds that silently outranked it, and the configured value was
  read only by warm-up, preload and embeddings.
- `configure_provider()` no longer discards the rest of a provider's `config.json` section.
  Registering a single option, such as `context_size`, dropped the `url` and `timeout` the file
  had set, so requests went to the default endpoint with nothing logged to explain it.
- `preload_model()` registers the `atexit` cleanup hook. It tracked the model it loaded but
  never armed the hook that frees it, so a process that only preloaded left the model resident
  for good, which is exactly what `keep_alive=-1` relies on `cleanup()` to prevent.
- Anthropic model ids carrying a release date, such as `claude-opus-4-20250514`, are no longer
  read as version 4.20250514. The date was parsed as the minor version, so the whole Claude 4.0
  line received the adaptive thinking form that only 4.6 and later accept, and `thinking=True`
  failed with a 400.
- `thinking=True` on Anthropic no longer sends `temperature`, `top_k` and `top_p` alongside it.
  The Messages API refuses all three with extended thinking enabled.
- The Google call timeout now ends the wait. The thread pool ran inside a `with` block, whose
  `__exit__` waits for the call to finish, so a hanging request blocked the caller for its full
  duration regardless of the timeout, and the retry loop repeated that cost.
- The capability tables in the test suite now assert that they cover every registered provider.
  `CONTRIBUTING.md` promised this for file-type support, but only the unload matrix enforced it,
  so a provider added without a `SUPPORTED_FILE_TYPES` row passed the suite. The script
  provider's file passthrough, a documented part of the protocol, now has a test as well.

## [0.5.1] - 2026-09-08

### Fixed

- Live tests against a local Ollama server release the model they load, and skip instead of
  failing when the server is unavailable. `ProviderRegistryIsolation` restores the registry
  after every test, so the `atexit` cleanup no longer saw the loaded model and a test run left
  it resident; one struggling server also turned into a cascade of errors rather than one.

## [0.5.0] - 2026-09-08

### Added

- `unload_model(provider, model)` releases a model that a local provider holds resident.
  Implemented by `ollama` and `script`; every other provider inherits a no-op.
- `BaseProvider.SUPPORTS_UNLOAD` declares whether a provider has a residency concept at all.
- `warm_up()` accepts `keep_alive` and `timeout`, so a caller can pin a model for a chosen
  duration without going through `configure_provider()`.
- `OllamaProvider.preload_model()` accepts `timeout`, which previously came only from the
  provider configuration.
- Ollama embedding requests honour `keep_alive`.
- New `unload` mode in the script protocol.
- DEBUG logging for every Ollama request: endpoint, model, effective timeout, effective
  keep_alive and the option keys sent.

### Changed

- `cleanup()` now also unloads the local models this library loaded, not only the remote files
  it uploaded. Pass `unload_models=False` to keep the previous behaviour.
- `keep_alive` accepts an integer as well as a string. A number is seconds, `0` unloads the
  model once idle, and `-1` keeps it resident indefinitely.

### Fixed

- `use_generate` and `url` no longer leak into the Ollama model `options` payload, where they
  are not valid parameters.
- Files uploaded to Google are no longer lost when `configure_provider("google", ...)` rebuilds
  the provider. The upload cache used to live on the provider instance, which the rebuild
  discarded, so the files stayed on the remote quota with nothing left to delete them and the
  next call re-uploaded them from scratch.
- `cleanup()` reaches every provider built in the process, not only those whose instance is
  still cached. A provider reconfigured after it uploaded a file was previously skipped, so its
  remote resources were never released.

## [0.4.1] - 2026-09-06

### Added

- `set_verbosity()` and multi-level logging through the standard library `logging` module.

## [0.4.0] - 2026-08-30

### Added

- `warm_up()`, which pays a provider's one-off setup costs before the first real call.

### Changed

- Multimedia file validation simplified. A file a provider cannot send natively is now refused
  instead of being passed through as text.

### Fixed

- Provider URL resolution.
- Thinking support across providers.

## [0.3.3] - 2026-08-26

### Added

- `AiResponse.reasoning_is_summary`, which tells the caller whether the reasoning text is a
  synthesised summary or a raw trace.

## [0.3.2] - 2026-07-05

### Added

- Tool calling support.
- `use_generate` option for the `ollama` provider.

### Changed

- Default request timeout is now 300 seconds.

### Fixed

- Tool calling on providers other than `ollama`.

## [0.2.0] - 2026-06-11

### Added

- Support for OpenAI-compatible providers.
- `"default"` value for `thinking`, which leaves the provider's own behaviour in place.

### Changed

- Model configuration redefined.
- Provider-specific options rationalised.

### Removed

- The `include_reasoning` flag.

## [0.1.1] - 2026-06-03

### Added

- MIT license.

### Fixed

- Token counting.

## [0.1.0] - 2026-05-29

### Added

- First release. `call_ai()` as the single entry point, returning a normalised `AiResponse`.

[Unreleased]: https://github.com/Kuig/UnifiedAiClient/compare/v0.12.1...HEAD
[0.12.1]: https://github.com/Kuig/UnifiedAiClient/compare/v0.12.0...v0.12.1
[0.12.0]: https://github.com/Kuig/UnifiedAiClient/compare/v0.11.0...v0.12.0
[0.11.0]: https://github.com/Kuig/UnifiedAiClient/compare/v0.10.0...v0.11.0
[0.10.0]: https://github.com/Kuig/UnifiedAiClient/compare/v0.9.2...v0.10.0
[0.9.2]: https://github.com/Kuig/UnifiedAiClient/compare/v0.9.1...v0.9.2
[0.9.1]: https://github.com/Kuig/UnifiedAiClient/compare/v0.9.0...v0.9.1
[0.9.0]: https://github.com/Kuig/UnifiedAiClient/compare/v0.8.1...v0.9.0
[0.8.1]: https://github.com/Kuig/UnifiedAiClient/compare/v0.8.0...v0.8.1
[0.8.0]: https://github.com/Kuig/UnifiedAiClient/compare/v0.7.0...v0.8.0
[0.7.0]: https://github.com/Kuig/UnifiedAiClient/compare/v0.6.0...v0.7.0
[0.6.0]: https://github.com/Kuig/UnifiedAiClient/compare/v0.5.8...v0.6.0
[0.5.8]: https://github.com/Kuig/UnifiedAiClient/compare/v0.5.7...v0.5.8
[0.5.7]: https://github.com/Kuig/UnifiedAiClient/compare/v0.5.6...v0.5.7
[0.5.6]: https://github.com/Kuig/UnifiedAiClient/compare/v0.5.5...v0.5.6
[0.5.5]: https://github.com/Kuig/UnifiedAiClient/compare/v0.5.4...v0.5.5
[0.5.4]: https://github.com/Kuig/UnifiedAiClient/compare/v0.5.3...v0.5.4
[0.5.3]: https://github.com/Kuig/UnifiedAiClient/compare/v0.5.2...v0.5.3
[0.5.2]: https://github.com/Kuig/UnifiedAiClient/compare/v0.5.1...v0.5.2
[0.5.1]: https://github.com/Kuig/UnifiedAiClient/compare/v0.5.0...v0.5.1
[0.5.0]: https://github.com/Kuig/UnifiedAiClient/compare/v0.4.1...v0.5.0
[0.4.1]: https://github.com/Kuig/UnifiedAiClient/compare/v0.4.0...v0.4.1
[0.4.0]: https://github.com/Kuig/UnifiedAiClient/compare/v0.3.3...v0.4.0
[0.3.3]: https://github.com/Kuig/UnifiedAiClient/compare/v0.3.2...v0.3.3
[0.3.2]: https://github.com/Kuig/UnifiedAiClient/compare/v0.2.0...v0.3.2
[0.2.0]: https://github.com/Kuig/UnifiedAiClient/compare/v0.1.1...v0.2.0
[0.1.1]: https://github.com/Kuig/UnifiedAiClient/compare/v0.1.0...v0.1.1
[0.1.0]: https://github.com/Kuig/UnifiedAiClient/releases/tag/v0.1.0
