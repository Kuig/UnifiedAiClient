# Contributing

## Development install

Clone the repository, create a virtual environment, and install the package in editable
mode so that source changes are picked up without reinstalling:

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
pip install -e .
```

If you are developing a consuming project against a local checkout, install the library
into **that** project's environment the same way:

```bash
pip install -e /path/to/UnifiedAiClient
```

The only runtime dependency is `google-genai`, pulled in automatically. There is nothing
else to install, including for the tests.

## Running the tests

The suite is stdlib `unittest`. **Not pytest**, and not by preference: test discovery,
the skip behaviour and the helper imports below all assume `unittest`.

```bash
python -m unittest discover -s tests            # everything
python -m unittest tests.test_warmup            # one module
python -m unittest tests.test_warmup.TestUnloadModel.test_ollama_sends_the_documented_unload_request
```

For a fast feedback loop while working:

```bash
python -m unittest tests.test_provider_contracts tests.test_warmup
```

Those two modules run fully offline with the transport patched, take about 15 seconds, and
cover URL resolution, credential handling, the thinking payloads and the whole warm-up
matrix. Run the full `discover` before committing.

**A full run takes around 10 minutes** when Ollama is up, almost all of it in the live
generation tests.

### What must pass, and what may skip

Offline tests must always pass: imports, dataclasses, file utilities, dispatch, payload
building, tool-call parsing, warm-up transport.

Live tests against real providers are best-effort. A test that needs a resource it cannot
reach, no API key for a cloud provider, or Ollama not running, calls `self.skipTest()` and
reports SKIP. A skip is not a failure, and a suite full of skips on a machine with no
credentials is the expected result.

### Two traps in the suite

**Helper imports are top-level, not package-qualified.** `tests/test_warmup.py` imports
`ProviderRegistryIsolation`, `_make_script` and `_ollama_available` from `test_providers`,
not from `tests.test_providers`. Discovery puts `tests/` on `sys.path`, so the
package-qualified form breaks.

**Anything touching `configure_provider()` must subclass `ProviderRegistryIsolation`**,
defined in `tests/test_providers.py`. It snapshots and restores the global provider
config and instance registries. Under alphabetical test ordering, one leaked registry
entry silently changes the behaviour of a later test.

## Code style

- `from __future__ import annotations` at the top of every module.
- Modern type hints throughout: `X | None`, `list[str]`, `dict[str, int]`. Mandatory on
  every function signature, parameters and return type alike.
- Google-style docstrings on every public function, with `Args:` and `Returns:`.
- PEP 8.

There is no linter, formatter or type-checker configured, and `pyproject.toml` carries
packaging metadata only. Match the surrounding style by hand rather than adding tooling.

## Adding a provider

For an OpenAI-compatible endpoint, most of the work is already done. Subclass
`OpenAiCompatProvider` and set `DEFAULT_URL`, plus `REQUIRES_API_KEY` and `SECRETS_KEY`
for a cloud endpoint, and `REASONING_PARAM` if the API exposes a reasoning control. When
the accepted values differ by model, list them in `_REASONING_LEVELS` as
`(model prefix, value for False, value for True)`: the lowest level for `False`, a level
above the model's default for `True`. When the control is not a single string field,
override `_reasoning_payload()` instead. Whatever the control, the request must ask for
the reasoning trace under every value of `thinking`, not only `True`. Set
`API_PREFIX` if the API does not live under `/v1`, and `SUPPORTS_EMBEDDINGS = False` if it
serves no embeddings endpoint. `REQUIRES_API_KEY` and `SECRETS_KEY` are declared on
`BaseProvider` and read by the inherited `_require_api_key()`; setting them is all a cloud
endpoint needs.

A provider with an entirely different API shape subclasses `BaseProvider` and speaks HTTP
through `unified_ai_client/http.py`, overriding `_auth_headers()` for its credentials.
Do not build requests with `urllib` directly: error classification and body extraction
live in that module, and an adapter that bypasses it silently loses both.

Set `SUPPORTED_FILE_TYPES` to what you have **verified** the endpoint accepts (the default
inherited from `OpenAiCompatProvider` is `{"image"}`, from `BaseProvider` it is empty;
declaring a class whose content block the builder cannot produce raises at request-build
time rather than at import), `SUPPORTED_EXTENSIONS` when the endpoint decodes only some
extensions of a class, and
`SUPPORTS_UNLOAD` only if the endpoint keeps a model resident and offers a way to release
it, in which case override `unload_model()` and `preload_model()` too: a contract test
asserts that the flag and the two overrides agree. Set `LAZY_MODEL_LOAD` only for a local
server that defers the model load until first inference, since warming those up costs a
one-token completion rather than a free metadata GET. Set `SUPPORTS_EMBEDDINGS` if
`embed()` is implemented, and `SUPPORTED_EMBEDDING_FILE_TYPES` to the media its embeddings
endpoint has been verified to take. Set `SUPPORTS_LOGPROBS` only when the documentation or a
live test confirms the endpoint returns token log probabilities, and `SUPPORTS_WEB_SEARCH`
only when the endpoint has a search tool a request can switch on, overriding
`_web_search_payload()` on an OpenAI-compatible one, and `SUPPORTS_CODE_EXECUTION` only
when the endpoint runs code in a sandbox of its own that a request can switch on. Set `TOOL_CHOICE_FIELD` to True only
when the adapter sends the endpoint's own control for `tool_choice="none"`; it is inherited
True on an OpenAI-compatible one, so set it False there if the endpoint lacks
`tool_choice: "none"`, and `call_ai()` leaves the tool definitions out instead. `REMOTE`
says whether the models run somewhere other than this machine: inherited True on an
OpenAI-compatible adapter, so a local server sets it False, and a test keeps it in step
with the secrets key in `_PROVIDER_SPECS`. A new capability flag belongs on `BaseProvider`
and in `capabilities()`, or in the exclusion list of `TestCapabilities`: that test fails
until it is one or the other. A local adapter sets `SUPPORTS_SPARE_GPU` only
when it can steer where a model loads per request, and then implements
`_plan_spare_gpu()`, `list_loaded_models()` and a `spare_gpu` keyword on `warm_up()` and
`preload_model()`. For a local server, set `PROBE_PATH` to a cheap GET path,
which is how `list_providers()` tells that it is running. Override `list_models()` if the
endpoint can enumerate its models, setting a `ModelInfo` capability only when the endpoint
reports it and leaving it `None` otherwise.

Then wire it in and document it:

- an entry in `_PROVIDER_SPECS` in `registry.py` (module path, class name, and the secrets key
  name if it needs one): the dispatch, the `ValueError` message and the api-key lookup are all
  derived from it, so that one entry is the whole of it;
- the entry in the environment-variable map in `config.py`;
- `config.json.example`, `secrets.json.example` and `.env.example`;
- the provider tables in `README.md`, `COMPARISON.md`, `docs/multimodal.md`,
  `docs/reasoning.md`, `docs/tool-calling.md`, `docs/warm-up.md`, `docs/logprobs.md`,
  `docs/web-search.md`, `docs/code-execution.md`, the default-URL table in
  `docs/configuration.md`, and the embeddings and `list_models` tables in `docs/api.md`;
- an entry under `## [Unreleased]` in `CHANGELOG.md`;
- a row in every hand-written table in `tests/test_provider_contracts.py`. Those tables are
  keyed by provider name, and `TestFileSupportMatrix._SUPPORT`,
  `TestUnloadSupportMatrix._SUPPORTS_UNLOAD`,
  `TestEmbeddingsSupportMatrix._SUPPORTS_EMBEDDINGS`,
  `TestLogprobsSupportMatrix._SUPPORTS_LOGPROBS`,
  `TestWebSearchSupportMatrix._SUPPORTS_WEB_SEARCH`,
  `TestCodeExecutionSupportMatrix._SUPPORTS_CODE_EXECUTION`,
  `TestToolChoiceSupportMatrix._TOOL_CHOICE_FIELD` and
  `TestEmbeddingFileSupportMatrix._SUPPORT` assert the declared capabilities against an
  explicit list, so a provider added without a row there fails the suite. `TestDispatch` and
  the import tests need no new entry: they loop over `_PROVIDER_CLASSES`, itself derived from
  `_PROVIDER_SPECS`, so the registry entry above already covers them.

If the endpoint takes an option this library already names, such as `context_size` or
`keep_alive`, read it explicitly and add it to the adapter's `_CONSUMED_OPTION_KEYS`.
Everything in `BaseProvider._LIBRARY_OPTION_KEYS` that an adapter does not declare is
dropped before the request is built, which is deliberate: those names mean something here
and nothing to an endpoint that never defined them. Options outside that set are
provider-specific and reach the payload untouched.

A provider that needs a vendor SDK is a different conversation: the absence of a
dependency tree is the point of the library.

## Documentation

Reference material and internal design live outside the README, which stays the entry
document. `docs/api.md` is hand-written, not generated: its `###` headings are the anchors
other repositories deep-link to, so they are stable by hand. When content moves between
documents, update whatever pointed at it in the same change.
