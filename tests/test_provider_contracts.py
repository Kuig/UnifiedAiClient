"""Provider-level contracts: endpoint resolution, credentials, reasoning, embeddings.

These cover the parts of a provider that are decided before any content is
generated: which URL it talks to, whether it has the credentials to talk at
all, how the unified `thinking` flag reaches each API, and which providers
serve embeddings. Everything here runs offline, with the transport intercepted.

Usage:
    python -m unittest discover -s tests
    python -m unittest tests.test_provider_contracts.TestProviderUrlResolution
"""
from __future__ import annotations

import base64
import importlib
import io
import json
import os
import re
import shutil
import sys
import tempfile
import time
import unittest
import urllib.error
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

_TESTS_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _TESTS_DIR.parent
for _path in (str(_PROJECT_ROOT), str(_TESTS_DIR)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

# Imported as a top-level module: unittest discovery puts tests/ on sys.path.
# _PROVIDER_CLASSES lives there too (derived from unified_ai_client.registry),
# alongside ProviderRegistryIsolation, so both test modules read the same table
# instead of keeping their own hand-typed copy.
from test_providers import (  # noqa: E402
    ProviderRegistryIsolation,
    RequiresCredential,
    _PROVIDER_CLASSES,
)

from unified_ai_client.models import AiRequest, ProviderConfig  # noqa: E402


def _provider_class(module: str, class_name: str):
    """Import a provider class by module and class name."""
    return getattr(
        importlib.import_module(f"unified_ai_client.providers.{module}"), class_name
    )


def _provider_class_by_name(name: str):
    """Import a provider class by the registry name call_ai() accepts."""
    return _provider_class(*_PROVIDER_CLASSES[name])


# ---------------------------------------------------------------------------
# 1. Endpoint resolution
# ---------------------------------------------------------------------------

class TestProviderUrlResolution(ProviderRegistryIsolation):
    """An unset url falls back to the provider's own default, nothing else."""

    _DEFAULTS = {
        "ollama": "http://localhost:11434",
        "anthropic": "https://api.anthropic.com",
        "openai": "https://api.openai.com",
        "mistral": "https://api.mistral.ai",
        "cohere": "https://api.cohere.ai/compatibility",
        "meta": "https://api.meta.ai",
        "groq": "https://api.groq.com/openai",
        "xai": "https://api.x.ai",
        "lmstudio": "http://localhost:1234",
        "llamacpp": "http://localhost:8080",
    }

    # google reaches its endpoint through the genai SDK and script spawns a
    # subprocess, so neither declares a DEFAULT_URL to fall back to. Naming them
    # here keeps the table below an assertion about every HTTP provider rather
    # than a list that quietly stops covering new ones.
    _NO_DEFAULT_URL = {"google", "script"}

    def test_table_covers_every_http_provider(self) -> None:
        self.assertEqual(
            set(self._DEFAULTS), set(_PROVIDER_CLASSES) - self._NO_DEFAULT_URL,
            "a provider was added or removed without updating this table",
        )

    def test_providers_without_a_default_url_declare_none(self) -> None:
        """The exclusion above must stay a fact, not an oversight."""
        for name in self._NO_DEFAULT_URL:
            with self.subTest(provider=name):
                cls = _provider_class_by_name(name)
                self.assertFalse(hasattr(cls, "DEFAULT_URL"))

    def test_provider_config_url_defaults_to_none(self) -> None:
        """None is the 'unset' marker, so no real URL doubles as a sentinel."""
        self.assertIsNone(ProviderConfig().url)

    def test_unset_url_resolves_to_each_provider_default(self) -> None:
        from unified_ai_client.registry import get_provider
        for name, expected in self._DEFAULTS.items():
            with self.subTest(provider=name):
                self.assertEqual(get_provider(name).base_url, expected)

    def test_explicit_url_is_never_rewritten(self) -> None:
        """Regression: an explicit Ollama URL used to be silently redirected.

        `http://localhost:11434` was the ProviderConfig default and doubled as
        a "not set" sentinel, so configuring the openai adapter to talk to a
        local Ollama server (which does serve /v1/chat/completions) sent the
        request, and the OpenAI key with it, to api.openai.com instead.
        """
        from unified_ai_client import configure_provider
        from unified_ai_client.registry import get_provider

        configure_provider("openai", url="http://localhost:11434")
        self.assertEqual(get_provider("openai").base_url, "http://localhost:11434")

    def test_explicit_url_does_not_mutate_the_registered_config(self) -> None:
        """Regression: the provider used to rewrite the registry's own object.

        `_PROVIDER_CONFIGS` holds the very ProviderConfig the provider is built
        from, so rewriting `self.config.url` corrupted the user's registered
        configuration beyond recovery.
        """
        from unified_ai_client import configure_provider
        from unified_ai_client.registry import get_provider, _PROVIDER_CONFIGS

        configure_provider("openai", url="http://localhost:11434")
        get_provider("openai")
        self.assertEqual(_PROVIDER_CONFIGS["openai"].url, "http://localhost:11434")

    def test_trailing_slash_is_stripped(self) -> None:
        cls = _provider_class("openai", "OpenAiProvider")
        provider = cls(ProviderConfig(url="https://example.test/"), api_key="k")
        self.assertEqual(provider.base_url, "https://example.test")


class TestProviderNameRoundTrip(ProviderRegistryIsolation):
    """The name a provider reports must be the one call_ai() accepts.

    ``BaseProvider.provider_name`` derives the name from the class name, while
    ``get_provider()`` holds the authoritative mapping. Nothing else ties the
    two together, so a class renamed for style would quietly start naming a
    provider the caller cannot pass, inside the very refusal messages the
    attachment policy asks them to act on.
    """

    def test_every_registered_provider_reports_its_registry_name(self) -> None:
        from unified_ai_client.registry import get_provider

        for name in _PROVIDER_CLASSES:
            if name == "script":
                continue  # needs a script_path in config to instantiate
            with self.subTest(provider=name):
                self.assertEqual(get_provider(name).provider_name, name)


# ---------------------------------------------------------------------------
# 2. API key handling
# ---------------------------------------------------------------------------

class TestApiKeyHandling(ProviderRegistryIsolation):
    """A missing key must fail with a message, not a type error."""

    _CLOUD = {
        "anthropic": "anthropic_api_key",
        "openai": "openai_api_key",
        "mistral": "mistral_api_key",
        "cohere": "cohere_api_key",
        "meta": "meta_api_key",
        "groq": "groq_api_key",
        "xai": "xai_api_key",
    }

    _LOCAL = ("lmstudio", "llamacpp")

    # The three that take neither path: google checks its credential in the lazy
    # client getter rather than in _require_api_key, ollama talks to a local
    # server, and script spawns a subprocess. Listing them makes the coverage
    # assertion below exhaustive instead of merely long.
    _NO_KEY_CHECK = {"google", "ollama", "script"}

    def test_tables_cover_every_registered_provider(self) -> None:
        self.assertEqual(
            set(self._CLOUD) | set(self._LOCAL) | self._NO_KEY_CHECK,
            set(_PROVIDER_CLASSES),
            "a provider was added or removed without updating these tables",
        )

    def test_cloud_providers_reject_a_missing_key(self) -> None:
        """The error must name the secrets key, so the fix is obvious."""
        for name, secrets_key in self._CLOUD.items():
            with self.subTest(provider=name):
                provider = _provider_class_by_name(name)(ProviderConfig(), api_key="")
                with self.assertRaises(ValueError) as ctx:
                    provider._require_api_key()
                message = str(ctx.exception)
                self.assertIn(secrets_key, message)
                # The name the caller would pass to call_ai(), not one derived
                # from the secrets key, which need not match it.
                self.assertIn(f"'{name}'", message)

    def test_local_providers_accept_a_missing_key(self) -> None:
        """A local server without credentials is normal, not an error."""
        for name in self._LOCAL:
            with self.subTest(provider=name):
                provider = _provider_class_by_name(name)(ProviderConfig())
                self.assertIsNone(provider._require_api_key())

    def test_an_explicit_url_lifts_the_key_requirement(self) -> None:
        """Pointing a cloud adapter elsewhere is supported and needs no key.

        Aiming the OpenAI adapter at a local Ollama or LM Studio server that
        serves /v1/chat/completions is exactly what the url override is for;
        demanding a cloud credential for it would make that impossible.
        """
        for name in self._CLOUD:
            with self.subTest(provider=name):
                provider = _provider_class_by_name(name)(
                    ProviderConfig(url="http://localhost:11434"), api_key=""
                )
                self.assertIsNone(provider._require_api_key())

    def test_none_is_normalised_to_empty_string(self) -> None:
        """`get_provider` reads absent keys as None; the signatures say str.

        An unset `x-api-key` header made urllib fail with "expected string or
        bytes-like object, got 'NoneType'", which tells someone who merely
        forgot the key nothing at all.
        """
        for module, class_name in (
            ("anthropic", "AnthropicProvider"),
            ("openai", "OpenAiProvider"),
        ):
            with self.subTest(provider=module):
                provider = _provider_class(module, class_name)(
                    ProviderConfig(), api_key=None
                )
                self.assertEqual(provider.api_key, "")

    def test_providers_without_a_key_inherit_a_harmless_check(self) -> None:
        """The three no-key providers must survive the inherited method.

        `_require_api_key()` moved onto BaseProvider, so ollama, script and
        google now inherit it where before they simply had no such method. It
        returns before touching `api_key`, which none of them defines: without
        that early exit this raises AttributeError on every request they make.
        """
        for name in sorted(self._NO_KEY_CHECK):
            with self.subTest(provider=name):
                cls = _provider_class_by_name(name)
                provider = cls(ProviderConfig())
                self.assertFalse(cls.REQUIRES_API_KEY)
                self.assertIsNone(provider._require_api_key())

    def test_get_provider_never_passes_none(self) -> None:
        from unified_ai_client.registry import get_provider
        with patch.dict(os.environ, {}, clear=True):
            for name in self._CLOUD:
                with self.subTest(provider=name):
                    self.assertIsInstance(get_provider(name).api_key, str)

    def test_get_provider_reads_only_its_own_key(self) -> None:
        """Regression: every cache miss looked up all eight secrets, even for
        the one provider whose ProviderSpec names as the only one that matters
        for this build. Ollama and script need none of them at all and used to
        pay for all eight lookups anyway.
        """
        from unified_ai_client.registry import _PROVIDERS, get_provider

        accessed: list[str] = []

        class RecordingSecrets(dict):
            def get(self, key, default=None):
                accessed.append(key)
                return super().get(key, default)

        secrets = RecordingSecrets({"anthropic_api_key": "sk-ant-x"})
        _PROVIDERS.pop("anthropic", None)

        with patch("unified_ai_client.config.load_secrets", return_value=secrets):
            provider = get_provider("anthropic")

        self.assertEqual(accessed, ["anthropic_api_key"])
        self.assertEqual(provider.api_key, "sk-ant-x")


# ---------------------------------------------------------------------------
# 3. Anthropic thinking
# ---------------------------------------------------------------------------

class TestAnthropicThinking(unittest.TestCase):
    """The thinking payload shape depends on the model generation."""

    def _provider(self):
        return _provider_class("anthropic", "AnthropicProvider")(
            ProviderConfig(), api_key="fake-key"
        )

    def test_model_version_parsing(self) -> None:
        """The version sits before or after the role depending on the era."""
        provider = self._provider()
        cases = {
            "claude-3-5-haiku-latest": (3, 5),
            "claude-sonnet-4-5": (4, 5),
            "claude-opus-4-6": (4, 6),
            "claude-opus-5": (5, 0),
            "claude-fable-5": (5, 0),
        }
        for model, expected in cases.items():
            with self.subTest(model=model):
                self.assertEqual(provider._model_version(model), expected)

    def test_dated_ids_do_not_read_the_date_as_a_minor(self) -> None:
        """Regression: the release date was parsed as the minor version.

        `claude-opus-4-20250514` carries no minor, but the pattern used to take
        the date as one and return (4, 20250514). That clears every threshold,
        so the whole Claude 4.0 line was sent the adaptive form that
        `_ADAPTIVE_SINCE` exists to withhold, and thinking=True was a hard 400
        on exactly the models people are calling today.
        """
        provider = self._provider()
        cases = {
            "claude-opus-4-20250514": (4, 0),
            "claude-sonnet-4-20250514": (4, 0),
            "claude-opus-4-1-20250805": (4, 1),
            "claude-3-5-haiku-20241022": (3, 5),
        }
        for model, expected in cases.items():
            with self.subTest(model=model):
                self.assertEqual(provider._model_version(model), expected)
                self.assertFalse(provider._uses_adaptive_thinking(model))

    def test_older_models_get_the_budget_form(self) -> None:
        """Regression: 'adaptive' is a 400 on everything below Claude 4.6.

        The provider used to send it unconditionally, so thinking=True was
        broken on every model up to and including 4.5.
        """
        provider = self._provider()
        for model in ("claude-3-5-haiku-latest", "claude-sonnet-4-5"):
            with self.subTest(model=model):
                payload = provider._build_thinking_payload(True, model, 8192)
                self.assertEqual(payload["type"], "enabled")
                self.assertIn("budget_tokens", payload)
                self.assertLess(payload["budget_tokens"], 8192)
                self.assertGreaterEqual(payload["budget_tokens"], 1024)

    def test_newer_models_get_the_adaptive_form(self) -> None:
        provider = self._provider()
        self.assertEqual(
            provider._build_thinking_payload(True, "claude-sonnet-4-6", 8192),
            {"type": "adaptive"},
        )
        for model in ("claude-opus-4-7", "claude-opus-5", "claude-opus-5-5"):
            with self.subTest(model=model):
                self.assertEqual(
                    provider._build_thinking_payload(True, model, 8192)["type"],
                    "adaptive",
                )

    def test_display_is_requested_where_it_defaults_to_omitted(self) -> None:
        """From 4.7 on the trace comes back empty unless asked for.

        thinking=True there used to return thinking blocks with no text, so
        reasoning_text was always empty on exactly the models that think most.
        """
        provider = self._provider()
        for model in ("claude-opus-4-7", "claude-opus-5", "claude-sonnet-5-5"):
            with self.subTest(model=model):
                self.assertEqual(
                    provider._build_thinking_payload(True, model, 8192)["display"],
                    "summarized",
                )
        # 4.6 already defaults to "summarized": nothing to ask for.
        self.assertNotIn(
            "display",
            provider._build_thinking_payload(True, "claude-opus-4-6", 8192),
        )

    def test_budget_respects_the_documented_floor(self) -> None:
        """budget_tokens has a documented minimum of 1024."""
        provider = self._provider()
        payload = provider._build_thinking_payload(True, "claude-sonnet-4-5", 512)
        self.assertEqual(payload["budget_tokens"], 1024)

    def test_thinking_false(self) -> None:
        """Only the newer form can be explicitly disabled.

        On older models thinking is off unless enabled, so omitting the field
        is what "off" means there.
        """
        provider = self._provider()
        for model in ("claude-opus-5", "claude-opus-4-7", "claude-haiku-5-5"):
            with self.subTest(model=model):
                self.assertEqual(
                    provider._build_thinking_payload(False, model, 8192),
                    {"type": "disabled"},
                )
        self.assertIsNone(
            provider._build_thinking_payload(False, "claude-sonnet-4-5", 8192)
        )

    def test_thinking_false_where_disabled_is_refused(self) -> None:
        """{"type": "disabled"} is a 400 on Opus 5.5, Fable and Sonnet 5.5.

        Sonnet 5.5 has its own off switch, between_tools. Opus 5.5 and Fable
        have none, so the effort is lowered instead; they still think, so the
        adaptive form is sent to ask for the trace. It used to be left out,
        and the trace came back empty.
        """
        provider = self._provider()
        self.assertEqual(
            provider._build_thinking_payload(False, "claude-sonnet-5-5", 8192),
            {"type": "between_tools", "display": "summarized"},
        )
        for model in ("claude-opus-5-5", "claude-fable-5-1", "claude-fable-5"):
            with self.subTest(model=model):
                self.assertEqual(
                    provider._build_thinking_payload(False, model, 8192),
                    {"type": "adaptive", "display": "summarized"},
                )
                self.assertEqual(provider._effort(False, model), "low")
        for model in ("claude-opus-5", "claude-sonnet-5-5"):
            with self.subTest(model=model):
                self.assertIsNone(provider._effort(False, model))
        self.assertIsNone(provider._effort("default", "claude-opus-5-5"))

    def test_thinking_true_raises_the_effort_to_high_only(self) -> None:
        """True asks for more than the default, but never xhigh or max."""
        provider = self._provider()
        for model in ("claude-opus-4-6", "claude-opus-5-5", "claude-fable-5"):
            with self.subTest(model=model):
                self.assertEqual(provider._effort(True, model), "high")
        # The budget form has no effort to raise.
        self.assertIsNone(provider._effort(True, "claude-sonnet-4-5"))

    def test_thinking_default(self) -> None:
        """"default" asks for the trace where the model thinks anyway.

        From Claude 5 on the model thinks when the field is omitted, with the
        trace omitted from 4.7 on, so "default" sends the adaptive form with
        display summarized: same behaviour, trace returned. Below Claude 5
        omitting the field means no thinking, so there is nothing to ask for.
        """
        provider = self._provider()
        for model in ("claude-sonnet-4-5", "claude-opus-4-7"):
            with self.subTest(model=model):
                self.assertIsNone(
                    provider._build_thinking_payload("default", model, 8192)
                )
        for model in ("claude-opus-5", "claude-sonnet-5-5", "claude-fable-5"):
            with self.subTest(model=model):
                self.assertEqual(
                    provider._build_thinking_payload("default", model, 8192),
                    {"type": "adaptive", "display": "summarized"},
                )
                self.assertIsNone(provider._effort("default", model))

    def test_unrecognisable_model_assumes_the_newer_form(self) -> None:
        """Guessing new breaks only models on their way out."""
        provider = self._provider()
        self.assertEqual(
            provider._build_thinking_payload(True, "some-unknown-model", 8192),
            {"type": "adaptive", "display": "summarized"},
        )

    def _call(self, **request_kwargs) -> dict:
        provider = self._provider()
        captured: dict = {}

        def fake_post(payload: dict, timeout: int) -> dict:
            captured.update(payload)
            return {
                "content": [{"type": "text", "text": "ok"}],
                "usage": {"input_tokens": 1, "output_tokens": 1},
            }

        request_kwargs.setdefault("model", "claude-opus-5")
        request = AiRequest(provider="anthropic", prompt="p", **request_kwargs)
        with patch.object(provider, "_post", side_effect=fake_post):
            provider.call(request)
        return captured

    def test_payload_reaches_the_request(self) -> None:
        captured = self._call(thinking=True)
        self.assertEqual(
            captured["thinking"], {"type": "adaptive", "display": "summarized"}
        )
        self.assertEqual(captured["output_config"], {"effort": "high"})

    def test_minimal_effort_reaches_the_request(self) -> None:
        captured = self._call(model="claude-opus-5-5", thinking=False)
        self.assertEqual(
            captured["thinking"], {"type": "adaptive", "display": "summarized"}
        )
        self.assertEqual(captured["output_config"], {"effort": "low"})

    def test_a_caller_effort_wins_and_their_dict_is_untouched(self) -> None:
        caller_config = {"effort": "medium"}
        captured = self._call(
            model="claude-opus-5-5", thinking=False,
            extra_options={"output_config": caller_config},
        )
        self.assertEqual(captured["output_config"]["effort"], "medium")
        self.assertEqual(caller_config, {"effort": "medium"})


class TestAnthropicResponseContract(unittest.TestCase):
    """What the adapter does with format_json, refusals and summarised traces."""

    def _call(self, response: dict | None = None, **request_kwargs):
        from unified_ai_client.providers.anthropic import AnthropicProvider

        provider = AnthropicProvider(ProviderConfig(), api_key="fake-key")
        captured: dict = {}

        def fake_post(payload: dict, timeout: int) -> dict:
            captured.update(payload)
            return response or {
                "content": [{"type": "text", "text": "ok"}],
                "usage": {"input_tokens": 1, "output_tokens": 1},
            }

        request_kwargs.setdefault("model", "claude-opus-5")
        with patch.object(provider, "_post", side_effect=fake_post):
            result = provider.call(AiRequest(provider="anthropic", prompt="p", **request_kwargs))
        return captured, result

    def test_format_json_without_a_schema_is_refused(self) -> None:
        """Regression: format_json was never read, so JSON was never forced.

        The Messages API has no schema-less JSON mode, so the flag cannot be
        honoured on its own; it is refused before anything is sent.
        """
        from unified_ai_client.exceptions import NonRetryableError

        with self.assertRaises(NonRetryableError) as ctx:
            self._call(format_json=True)
        self.assertIn("output_config", str(ctx.exception))

    def test_format_json_with_a_schema_goes_through(self) -> None:
        output_config = {"format": {"type": "json_schema", "schema": {"type": "object"}}}
        captured, _ = self._call(
            format_json=True, extra_options={"output_config": output_config}
        )
        self.assertEqual(captured["output_config"], output_config)

    def test_a_refusal_raises_instead_of_returning_a_non_answer(self) -> None:
        from unified_ai_client.exceptions import ModelRefusalError, NonRetryableError

        with self.assertRaises(ModelRefusalError) as ctx:
            self._call(response={
                "content": [{"type": "text", "text": "I can"}],
                "stop_reason": "refusal",
                "stop_details": {"type": "refusal", "category": "cyber",
                                 "explanation": "Declined."},
                "usage": {"input_tokens": 1, "output_tokens": 2},
            })
        error = ctx.exception
        self.assertIsInstance(error, NonRetryableError)
        self.assertEqual(error.category, "cyber")
        self.assertEqual(error.explanation, "Declined.")
        self.assertEqual(error.partial_text, "I can")
        self.assertIn("cyber", str(error))

    def test_the_trace_is_flagged_as_a_summary_from_claude_4(self) -> None:
        """Claude 4 and later return a summary; 3.7 returned the raw trace."""
        response = {
            "content": [
                {"type": "thinking", "thinking": "reasoning"},
                {"type": "text", "text": "answer"},
            ],
            "usage": {"input_tokens": 1, "output_tokens": 10},
        }
        _, result = self._call(response=response, model="claude-opus-4-6")
        self.assertIs(result.reasoning_is_summary, True)
        _, result = self._call(response=response, model="claude-3-7-sonnet-latest")
        self.assertIs(result.reasoning_is_summary, False)
        _, result = self._call(model="claude-opus-4-6")
        self.assertIs(result.reasoning_is_summary, False, "no trace, no summary")


# ---------------------------------------------------------------------------
# 4. OpenAI-compatible reasoning control
# ---------------------------------------------------------------------------

class TestOpenAiCompatReasoning(unittest.TestCase):
    """thinking maps to reasoning_effort, but only when asked explicitly."""

    def _capture(self, module, class_name, thinking, extra_options=None,
                 api_key="fake") -> dict:
        """Run call() with _post intercepted and return the payload sent."""
        cls = _provider_class(module, class_name)
        provider = (
            cls(ProviderConfig(), api_key=api_key)
            if api_key
            else cls(ProviderConfig())
        )
        captured: dict = {}

        def fake_post(endpoint: str, payload: dict, timeout: int) -> dict:
            captured.update(payload)
            return {"choices": [{"message": {"content": "ok"}}], "usage": {}}

        request = AiRequest(
            provider="x", model="m", prompt="p",
            thinking=thinking, extra_options=extra_options,
        )
        with patch.object(provider, "_post", side_effect=fake_post):
            provider.call(request)
        return captured

    def test_supported_providers_map_thinking(self) -> None:
        for module, class_name in (
            ("openai", "OpenAiProvider"),
            ("mistral", "MistralProvider"),
            ("groq", "GroqProvider"),
            ("xai", "XAiProvider"),
            # The compatibility API accepts exactly these two values.
            ("cohere", "CohereProvider"),
        ):
            with self.subTest(provider=module):
                self.assertEqual(
                    self._capture(module, class_name, True)["reasoning_effort"],
                    "high",
                )
                self.assertEqual(
                    self._capture(module, class_name, False)["reasoning_effort"],
                    "none",
                )

    def test_default_sends_nothing(self) -> None:
        """Critical: a non-reasoning model rejects the parameter outright.

        "default" is what call_ai() sends unless the caller says otherwise, so
        leaving it out is what keeps plain models such as gpt-4o working.
        """
        captured = self._capture("openai", "OpenAiProvider", "default")
        self.assertNotIn("reasoning_effort", captured)

    # The specification, by hand: (provider, model) -> (value for False, for
    # True). False is the lowest level the family accepts, none where it can;
    # True is above the family's default. None means the field is left out.
    _LEVELS = {
        ("openai", "gpt-5.1"): ("none", "high"),
        ("openai", "gpt-5.6-pro"): ("none", "high"),
        ("openai", "gpt-6"): ("low", "high"),
        ("openai", "gpt-6.2-sol"): ("low", "high"),
        ("openai", "unknown-model"): ("none", "high"),
        ("mistral", "mistral-large-4-0"): ("low", "high"),
        ("mistral", "mistral-medium-3-5"): ("none", "high"),
        ("mistral", "mistral-small-latest"): ("none", "high"),
        ("xai", "grok-4.7"): ("low", "xhigh"),
        ("xai", "grok-4.6-fast"): ("low", "xhigh"),
        ("xai", "grok-4.5"): ("low", "xhigh"),
        ("xai", "grok-4.3"): ("none", "high"),
        ("xai", "grok-3-mini"): ("low", "high"),
        ("groq", "openai/gpt-oss-120b"): ("low", "high"),
        ("groq", "qwen/qwen3.8-27b"): ("none", "default"),
        ("cohere", "command-a-reasoning-08-2025"): ("none", "high"),
    }
    _CLASSES = {
        "openai": "OpenAiProvider", "mistral": "MistralProvider",
        "xai": "XAiProvider", "groq": "GroqProvider", "cohere": "CohereProvider",
    }

    def test_levels_follow_the_model_family(self) -> None:
        for (module, model), (off, on) in self._LEVELS.items():
            provider = _provider_class(module, self._CLASSES[module])(
                ProviderConfig(), api_key="fake"
            )
            for thinking, expected in ((False, off), (True, on)):
                with self.subTest(provider=module, model=model, thinking=thinking):
                    payload = provider._reasoning_payload(thinking, model)
                    if expected is None:
                        self.assertEqual(payload, {})
                    else:
                        self.assertEqual(payload, {"reasoning_effort": expected})

    def test_the_model_reaches_the_lookup_through_call(self) -> None:
        provider = _provider_class("xai", "XAiProvider")(ProviderConfig(), api_key="k")
        captured: dict = {}

        def fake_post(endpoint: str, payload: dict, timeout: int) -> dict:
            captured.update(payload)
            return {"choices": [{"message": {"content": "ok"}}], "usage": {}}

        request = AiRequest(provider="xai", model="grok-4.7", prompt="p", thinking=False)
        with patch.object(provider, "_post", side_effect=fake_post):
            provider.call(request)
        self.assertEqual(captured["reasoning_effort"], "low")

    def test_providers_without_the_control_send_nothing(self) -> None:
        for module, class_name, api_key in (
            ("meta", "MetaProvider", "fake"),
            ("lmstudio", "LmStudioProvider", ""),
        ):
            with self.subTest(provider=module):
                captured = self._capture(module, class_name, True, api_key=api_key)
                self.assertNotIn("reasoning_effort", captured)

    def test_extra_options_overrides_the_mapping(self) -> None:
        """The unified lever is coarse on purpose; extra_options is the escape."""
        captured = self._capture(
            "openai", "OpenAiProvider", True,
            extra_options={"reasoning_effort": "medium"},
        )
        self.assertEqual(captured["reasoning_effort"], "medium")

    def test_llamacpp_reaches_both_kinds_of_template(self) -> None:
        """Regression: thinking was ignored on llama.cpp altogether.

        reasoning_effort "none" is llama-server's own off switch, while Qwen
        style templates (MiniCPM-V 4.5's among them) read enable_thinking from
        chat_template_kwargs, so both are sent.
        """
        for thinking, effort in ((True, "high"), (False, "none")):
            with self.subTest(thinking=thinking):
                captured = self._capture(
                    "llamacpp", "LlamaCppProvider", thinking, api_key=""
                )
                self.assertEqual(captured["reasoning_effort"], effort)
                self.assertEqual(
                    captured["chat_template_kwargs"], {"enable_thinking": thinking}
                )
        captured = self._capture("llamacpp", "LlamaCppProvider", "default", api_key="")
        self.assertNotIn("chat_template_kwargs", captured)

    def test_a_caller_template_dict_is_merged_not_replaced(self) -> None:
        """The caller's keys survive alongside the hook's, and win a clash."""
        captured = self._capture(
            "llamacpp", "LlamaCppProvider", True, api_key="",
            extra_options={"chat_template_kwargs": {"enable_thinking": False, "x": 1}},
        )
        self.assertEqual(
            captured["chat_template_kwargs"], {"enable_thinking": False, "x": 1}
        )

    def test_the_api_prefix_builds_every_path(self) -> None:
        """A subclass moves every endpoint by setting one attribute."""
        cls = _provider_class("openai", "OpenAiProvider")

        class Prefixed(cls):
            API_PREFIX = "/api/paas/v4"

        provider = Prefixed(ProviderConfig(), api_key="fake")
        endpoints: list[str] = []

        def fake_post(endpoint: str, payload: dict, timeout: int) -> dict:
            endpoints.append(endpoint)
            return {
                "choices": [{"message": {"content": "ok"}}],
                "usage": {},
                "data": [{"embedding": [0.1]}],
            }

        def fake_get(endpoint: str, timeout: int) -> dict:
            endpoints.append(endpoint)
            return {"data": []}

        with patch.object(provider, "_post", side_effect=fake_post), \
             patch.object(provider, "_get", side_effect=fake_get):
            provider.call(AiRequest(provider="x", model="m", prompt="p"))
            provider.get_embedding("m", "t")
            provider.list_models()
            provider.warm_up("m")
        self.assertEqual(endpoints, [
            "/api/paas/v4/chat/completions",
            "/api/paas/v4/embeddings",
            "/api/paas/v4/models",
            "/api/paas/v4/models",
        ])


class TestReasoningTraceAlwaysRequested(unittest.TestCase):
    """The trace is requested whatever thinking is, wherever the model may think.

    thinking sets how much a model reasons, never whether reasoning_text can
    be filled: Gemini thinks when told not to, Claude 5 thinks when the field
    is omitted, Opus 5.5 cannot stop. Gating the request on thinking=True lost
    the trace silently, more than once.
    """

    _THINKING = (True, False, "default")

    def test_google_asks_for_thoughts_in_every_branch(self) -> None:
        provider = _provider_class("google", "GoogleProvider")(ProviderConfig(), api_key="k")
        for model in ("gemini-3.5-flash", "gemini-3-pro-preview", "gemini-2.5-flash-lite",
                      "gemini-2.5-flash", "gemini-4-hydrogen", "gemini-flash-latest"):
            for thinking in self._THINKING:
                with self.subTest(model=model, thinking=thinking):
                    config = provider._build_thinking_config(thinking, model)
                    self.assertIs(config.include_thoughts, True)

    def test_anthropic_asks_for_the_summary_wherever_the_model_thinks(self) -> None:
        """From 4.7 display defaults to "omitted": every thinking form must ask.

        The only payloads allowed without it are the ones under which the
        model does not think: the field omitted below Claude 5, and disabled.
        """
        provider = _provider_class("anthropic", "AnthropicProvider")(
            ProviderConfig(), api_key="k"
        )
        for model in ("claude-opus-4-7", "claude-opus-5", "claude-opus-5-5",
                      "claude-sonnet-5-5", "claude-haiku-5-5", "claude-fable-5",
                      "some-unknown-model"):
            for thinking in self._THINKING:
                with self.subTest(model=model, thinking=thinking):
                    payload = provider._build_thinking_payload(thinking, model, 8192)
                    if payload is None:
                        self.assertFalse(
                            provider._matches(model, provider._THINKS_BY_DEFAULT_SINCE),
                            "omitted on a model that thinks by default",
                        )
                    elif payload["type"] != "disabled":
                        self.assertEqual(payload.get("display"), "summarized")


class TestOpenAiCompatTraceParsing(unittest.TestCase):
    """Every place an OpenAI-compatible endpoint puts the trace is read."""

    @staticmethod
    def _parse(message: dict) -> Any:
        provider = _provider_class("groq", "GroqProvider")(ProviderConfig(), api_key="k")
        request = AiRequest(provider="groq", model="m", prompt="p")
        return provider._parse_response(
            {"choices": [{"message": {"role": "assistant", **message}}], "usage": {}},
            request,
        )

    def test_reasoning_content(self) -> None:
        result = self._parse({"content": "a", "reasoning_content": "r"})
        self.assertEqual((result.text, result.reasoning_text), ("a", "r"))

    def test_reasoning_field(self) -> None:
        """Groq's parsed format and gpt-oss put it in "reasoning"; it was lost."""
        result = self._parse({"content": "a", "reasoning": "r"})
        self.assertEqual((result.text, result.reasoning_text), ("a", "r"))

    def test_mistral_chunk_list(self) -> None:
        """Regression: a list content became AiResponse.text, trace lost."""
        result = self._parse({"content": [
            {"type": "thinking", "thinking": [{"type": "text", "text": "step 1. "},
                                              {"type": "text", "text": "step 2."}]},
            {"type": "text", "text": "answer"},
        ]})
        self.assertEqual(result.text, "answer")
        self.assertEqual(result.reasoning_text, "step 1. step 2.")
        # The native list is what goes back to Mistral on the next turn.
        self.assertIsInstance(result.message["provider_state"]["data"]["content"], list)

    def test_leading_think_block_is_split_off(self) -> None:
        """Groq raw, LM Studio unseparated: the trace sat inside the answer."""
        result = self._parse({"content": "<think>\nhmm\n</think>\n\nanswer"})
        self.assertEqual((result.text, result.reasoning_text), ("answer", "hmm"))

    def test_plain_text_is_left_alone(self) -> None:
        result = self._parse({"content": "an answer mentioning <think> later"})
        self.assertEqual(result.text, "an answer mentioning <think> later")
        self.assertEqual(result.reasoning_text, "")

    def test_a_separate_trace_wins_over_the_tag(self) -> None:
        result = self._parse({"content": "<think>x</think>a", "reasoning_content": "r"})
        self.assertEqual((result.text, result.reasoning_text), ("<think>x</think>a", "r"))


# ---------------------------------------------------------------------------
# 5. Embeddings
# ---------------------------------------------------------------------------

class TestGoogleEmbeddings(unittest.TestCase):
    """Google does serve embeddings, so the provider implements them."""

    def _provider(self, **config_kwargs):
        return _provider_class("google", "GoogleProvider")(
            config=ProviderConfig(**config_kwargs), api_key="dummy-key"
        )

    def test_embedding_returns_floats(self) -> None:
        provider = self._provider()
        fake_client = MagicMock()
        fake_client.models.embed_content.return_value = MagicMock(
            embeddings=[MagicMock(values=[0.1, 0.2, 0.3])]
        )

        with patch.object(provider, "_get_client", return_value=fake_client):
            vector = provider.get_embedding("gemini-embedding-001", "hello")

        self.assertEqual(vector, [0.1, 0.2, 0.3])
        self.assertTrue(all(isinstance(x, float) for x in vector))
        fake_client.models.embed_content.assert_called_once()

    def test_embedding_raises_when_the_api_returns_nothing(self) -> None:
        provider = self._provider()
        fake_client = MagicMock()
        fake_client.models.embed_content.return_value = MagicMock(embeddings=[])

        with patch.object(provider, "_get_client", return_value=fake_client):
            with self.assertRaises(RuntimeError):
                provider.get_embedding("gemini-embedding-001", "hello")

    def test_embedding_config_comes_from_extra_options(self) -> None:
        provider = self._provider(
            extra_options={
                "task_type": "RETRIEVAL_QUERY",
                "output_dimensionality": 256,
            }
        )
        fake_client = MagicMock()
        fake_client.models.embed_content.return_value = MagicMock(
            embeddings=[MagicMock(values=[0.1])]
        )

        with patch.object(provider, "_get_client", return_value=fake_client):
            provider.get_embedding("gemini-embedding-001", "hello")

        config = fake_client.models.embed_content.call_args.kwargs["config"]
        self.assertEqual(config.task_type, "RETRIEVAL_QUERY")
        self.assertEqual(config.output_dimensionality, 256)

    def test_media_are_sent_inline_and_text_files_inlined_into_the_text(self) -> None:
        """Regression: media were uploaded and sent as Files API references.

        ``embed_content`` answers 400 "Request contains an invalid argument" to
        a ``file_data`` part for every medium (verified live on
        gemini-embedding-2 with PNG, WAV, PDF and MP4) and accepts the same
        bytes inline, so a Google media embedding had never worked.
        """
        from unified_ai_client.models import EmbeddingRequest

        folder = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, folder, ignore_errors=True)
        png_bytes = b"\x89PNG\r\n\x1a\nnot really"
        png = os.path.join(folder, "pic.png")
        txt = os.path.join(folder, "note.txt")
        Path(png).write_bytes(png_bytes)
        Path(txt).write_text("The word is PELICAN.", encoding="utf-8")

        provider = self._provider()
        fake_client = MagicMock()
        fake_client.models.embed_content.return_value = MagicMock(
            embeddings=[MagicMock(values=[0.5])]
        )
        request = EmbeddingRequest(
            provider="google", model="gemini-embedding-2", inputs=["red"],
            file_path=[png, txt],
        )
        with patch.object(provider, "_get_client", return_value=fake_client):
            vectors = provider.embed(request)

        self.assertEqual(vectors, [[0.5]])
        fake_client.files.upload.assert_not_called()
        contents = fake_client.models.embed_content.call_args.kwargs["contents"]
        self.assertEqual(len(contents), 1)
        text_part, image_part = contents[0].parts
        self.assertIn("PELICAN", text_part.text)
        self.assertTrue(text_part.text.endswith("red"))
        self.assertIsNone(image_part.file_data)
        self.assertEqual(image_part.inline_data.mime_type, "image/png")
        self.assertEqual(image_part.inline_data.data, png_bytes)

    def test_media_on_a_text_only_embedding_model_are_refused(self) -> None:
        """gemini-embedding-001 takes an inline image without an error and
        returns the vector of the text alone (verified live), so the call is
        refused before sending. A text file is still fine, being text."""
        from unified_ai_client.exceptions import UnsupportedFileError
        from unified_ai_client.models import EmbeddingRequest
        from unified_ai_client.providers.google import GoogleProvider

        folder = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, folder, ignore_errors=True)
        png = os.path.join(folder, "pic.png")
        txt = os.path.join(folder, "note.txt")
        Path(png).write_bytes(b"\x89PNG")
        Path(txt).write_text("words", encoding="utf-8")

        provider = self._provider()
        fake_client = MagicMock()
        fake_client.models.embed_content.return_value = MagicMock(
            embeddings=[MagicMock(values=[0.5])]
        )
        with patch.object(provider, "_get_client", return_value=fake_client):
            for model in ("gemini-embedding-001", "models/gemini-embedding-001"):
                with self.subTest(model=model), self.assertRaises(UnsupportedFileError):
                    provider.embed(EmbeddingRequest(
                        provider="google", model=model, inputs=["x"], file_path=[png],
                    ))
            fake_client.models.embed_content.assert_not_called()
            provider.embed(EmbeddingRequest(
                provider="google", model="gemini-embedding-001", inputs=["x"],
                file_path=[txt],
            ))
        self.assertEqual(GoogleProvider._embedding_version("gemini-embedding-2-preview"), 2)
        self.assertIsNone(GoogleProvider._embedding_version("text-embedding-004"))

    def test_anthropic_still_declines_embeddings(self) -> None:
        """Anthropic offers no embeddings API of its own."""
        provider = _provider_class("anthropic", "AnthropicProvider")(
            ProviderConfig(), api_key="fake"
        )
        with self.assertRaises(NotImplementedError):
            provider.get_embedding("any", "text")


class TestGoogleEmbeddingsLive(RequiresCredential, unittest.TestCase):
    """Real embedding call, skipped without a key."""

    def test_google_live_embedding(self) -> None:
        self._require_credential("google_api_key")
        from unified_ai_client import get_embedding

        vector = get_embedding(
            provider="google", model="gemini-embedding-001", text="hello world"
        )
        self.assertIsInstance(vector, list)
        self.assertGreater(len(vector), 0)
        self.assertTrue(all(isinstance(x, float) for x in vector))

    def test_google_live_image_embedding(self) -> None:
        """An image reaches gemini-embedding-2, inline (a Files API reference is a 400)."""
        self._require_credential("google_api_key")
        from unified_ai_client import get_embedding

        folder = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, folder, ignore_errors=True)
        import struct
        import zlib

        # A 16x16 red RGB PNG. The 1x1 transparent one used elsewhere is a 400
        # "Provided image is not valid" on gemini-embedding-2 (seen live).
        def chunk(kind: bytes, data: bytes) -> bytes:
            crc = zlib.crc32(kind + data) & 0xFFFFFFFF
            return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", crc)

        rows = b"".join(b"\x00" + b"\xff\x00\x00" * 16 for _ in range(16))
        path = os.path.join(folder, "red.png")
        Path(path).write_bytes(
            b"\x89PNG\r\n\x1a\n"
            + chunk(b"IHDR", struct.pack(">IIBBBBB", 16, 16, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b"")
        )
        vector = get_embedding(
            provider="google", model="gemini-embedding-2", text="a red square",
            file_path=path, max_retries=0,
        )
        self.assertGreater(len(vector), 0)


# ---------------------------------------------------------------------------
# 6. File handling: what each provider accepts, and how it refuses the rest
# ---------------------------------------------------------------------------

class FileFixtureCase(ProviderRegistryIsolation):
    """Cleans up the temp files a test creates, and the registry it touches.

    Registry isolation matters here because the end-to-end tests call
    ``call_ai()``, which caches provider instances in ``client._PROVIDERS``.
    These classes sort before ``TestProviderUrlResolution``, which reads
    ``get_provider(name).base_url``, so a leaked instance would decide a later
    test's result.
    """

    def setUp(self) -> None:
        super().setUp()
        self._paths: list[str] = []

    def tearDown(self) -> None:
        for path in self._paths:
            try:
                os.unlink(path)
            except OSError:
                pass
        super().tearDown()

    def make(self, suffix: str, data: bytes = b"x") -> str:
        """Write a temp file with the given extension and return its path."""
        tmp = tempfile.NamedTemporaryFile(suffix=suffix, delete=False)
        tmp.write(data)
        tmp.close()
        self._paths.append(tmp.name)
        return tmp.name

    def sample(self, suffix: str) -> str:
        """A shared file for the given extension, created at most once.

        ``validate_files()`` reads only the path's existence and extension, so
        every check for a given class wants the same file rather than its own.
        """
        cache = self.__dict__.setdefault("_samples", {})
        if suffix not in cache:
            cache[suffix] = self.make(suffix)
        return cache[suffix]


class TestUnloadSupportMatrix(unittest.TestCase):
    """Which providers hold a model resident, and therefore can release one.

    The table is the specification, and it covers every registered provider so
    that a provider added without a row here fails the suite rather than
    silently defaulting to "holds nothing".
    """

    _SUPPORTS_UNLOAD = {
        "ollama": True,
        "script": True,
        "google": False,
        "anthropic": False,
        "openai": False,
        "mistral": False,
        "cohere": False,
        "meta": False,
        "groq": False,
        "xai": False,
        "lmstudio": False,
        "llamacpp": False,
    }

    def test_table_covers_every_registered_provider(self) -> None:
        self.assertEqual(
            set(self._SUPPORTS_UNLOAD), set(_PROVIDER_CLASSES),
            "a provider was added or removed without updating this table",
        )

    def test_declared_support_matches_the_table(self) -> None:
        for name, expected in self._SUPPORTS_UNLOAD.items():
            with self.subTest(provider=name):
                cls = _provider_class_by_name(name)
                self.assertIs(cls.SUPPORTS_UNLOAD, expected)

    def test_every_provider_exposes_the_hook(self) -> None:
        """Concrete on the base class, so no provider can fail to have it."""
        for name in self._SUPPORTS_UNLOAD:
            with self.subTest(provider=name):
                cls = _provider_class_by_name(name)
                self.assertTrue(callable(cls.unload_model))

    def test_only_declaring_providers_override_it(self) -> None:
        """The flag and the implementation must not drift apart.

        A provider that overrides unload_model without declaring the flag would
        never be asked to unload; one that declares it without overriding would
        silently do nothing at cleanup.
        """
        from unified_ai_client.providers.base import BaseProvider

        for name, declared in self._SUPPORTS_UNLOAD.items():
            with self.subTest(provider=name):
                cls = _provider_class_by_name(name)
                overrides = cls.unload_model is not BaseProvider.unload_model
                self.assertIs(overrides, declared)


class TestEmbeddingsSupportMatrix(unittest.TestCase):
    """Which providers implement embeddings, against an explicit table."""

    _SUPPORTS_EMBEDDINGS = {
        "ollama": True,
        "google": True,
        "openai": True,
        "mistral": True,
        "cohere": True,
        "lmstudio": True,
        "llamacpp": True,
        "script": True,
        # No embeddings API of its own, see README "Text Embeddings".
        "anthropic": False,
        # Their API references list no embeddings endpoint. All three used to
        # inherit True from the OpenAI-compatible base, so a call reached the
        # network only to fail there.
        "meta": False,
        "groq": False,
        "xai": False,
    }

    def test_table_covers_every_registered_provider(self) -> None:
        self.assertEqual(
            set(self._SUPPORTS_EMBEDDINGS), set(_PROVIDER_CLASSES),
            "a provider was added or removed without updating this table",
        )

    def test_declared_support_matches_the_table(self) -> None:
        for name, expected in self._SUPPORTS_EMBEDDINGS.items():
            with self.subTest(provider=name):
                cls = _provider_class_by_name(name)
                self.assertIs(cls.SUPPORTS_EMBEDDINGS, expected)

    def test_providers_without_support_refuse_rather_than_pretend(self) -> None:
        for name, declared in self._SUPPORTS_EMBEDDINGS.items():
            if declared:
                continue
            with self.subTest(provider=name):
                provider = _provider_class_by_name(name)(ProviderConfig())
                # Refused before the network: _post must never be reached.
                with patch.object(
                    type(provider), "_post", side_effect=AssertionError("sent"),
                    create=True,
                ):
                    with self.assertRaises(NotImplementedError):
                        provider.get_embedding("m", "text")


class TestEmbeddingFileSupportMatrix(unittest.TestCase):
    """Which file classes each provider can embed, against an explicit table.

    Kept apart from TestFileSupportMatrix because the endpoints differ: a
    provider may embed a class it cannot send in a chat, or the reverse.
    """

    _SUPPORT = {
        "ollama": {"image", "audio"},
        "llamacpp": {"image", "audio", "video"},
        "google": {"image", "audio", "video", "document"},
        "openai": set(), "mistral": set(), "cohere": set(), "lmstudio": set(),
        "meta": set(), "groq": set(), "xai": set(), "anthropic": set(),
        # Empty by contract, as for generation: the script receives the raw
        # paths and decides for itself.
        "script": set(),
    }

    def test_table_covers_every_registered_provider(self) -> None:
        self.assertEqual(set(self._SUPPORT), set(_PROVIDER_CLASSES))

    def test_extension_narrowing_names_only_declared_classes(self) -> None:
        """A narrowing must narrow something the provider supports, with
        extensions that really belong to that class."""
        from unified_ai_client.file_utils import classify_file

        for name in _PROVIDER_CLASSES:
            cls = _provider_class_by_name(name)
            declared = cls.SUPPORTED_FILE_TYPES | cls.SUPPORTED_EMBEDDING_FILE_TYPES
            for file_type, extensions in cls.SUPPORTED_EXTENSIONS.items():
                with self.subTest(provider=name, file_type=file_type):
                    self.assertIn(file_type, declared)
                    for ext in extensions:
                        self.assertEqual(classify_file(f"x{ext}"), file_type)

    def test_declared_support_matches_the_table(self) -> None:
        for name, expected in self._SUPPORT.items():
            with self.subTest(provider=name):
                cls = _provider_class_by_name(name)
                self.assertEqual(set(cls.SUPPORTED_EMBEDDING_FILE_TYPES), expected)


class TestEmbeddingMachinery(FileFixtureCase):
    """get_embedding() goes through the same machinery as call_ai().

    Regression: it used to call the adapter directly, with no retry, no
    sleep_time, no per-call timeout and no log, and the script adapter waited a
    hard-coded 300 seconds whatever was configured.
    """

    def _ollama(self):
        from unified_ai_client.providers.ollama import OllamaProvider
        return OllamaProvider

    def test_a_transient_failure_is_retried(self) -> None:
        import urllib.error
        from unified_ai_client import get_embedding

        with patch.object(self._ollama(), "_post", side_effect=[
            urllib.error.URLError("down"), {"embeddings": [[0.5]]},
        ]) as post:
            vector = get_embedding("ollama", "m", "hi", retry_base_delay=0)
        self.assertEqual(vector, [0.5])
        self.assertEqual(post.call_count, 2)

    def test_an_unsupported_provider_fails_at_once(self) -> None:
        from unified_ai_client import get_embedding
        from unified_ai_client.exceptions import UnsupportedOperationError

        with patch("unified_ai_client.retry.time.sleep") as backoff:
            with self.assertRaises(UnsupportedOperationError) as ctx:
                get_embedding("anthropic", "m", "hi")
        self.assertIsInstance(ctx.exception, NotImplementedError)
        backoff.assert_not_called()

    def test_an_empty_answer_is_not_retried(self) -> None:
        from unified_ai_client import get_embedding
        from unified_ai_client.exceptions import EmptyResponseError

        with patch.object(self._ollama(), "_post", return_value={"embeddings": []}) as post:
            with self.assertRaises(EmptyResponseError) as ctx:
                get_embedding("ollama", "chat-model", "hi")
        self.assertIsInstance(ctx.exception, RuntimeError)
        self.assertEqual(post.call_count, 1)

    def test_sleep_time_applies_once(self) -> None:
        from unified_ai_client import get_embedding

        with patch("unified_ai_client.client.time.sleep") as sleep, \
             patch.object(self._ollama(), "_post", return_value={"embeddings": [[0.1]]}):
            get_embedding("ollama", "m", "hi", sleep_time=2)
        sleep.assert_called_once_with(2)

    def test_the_configured_timeout_reaches_the_request(self) -> None:
        from unified_ai_client import configure_provider, get_embedding

        configure_provider("ollama", timeout=77)
        with patch.object(self._ollama(), "_post", return_value={"embeddings": [[0.1]]}) as post:
            get_embedding("ollama", "m", "hi")
            self.assertEqual(post.call_args.args[2], 77)
            get_embedding("ollama", "m", "hi", timeout=5)
            self.assertEqual(post.call_args.args[2], 5)

    def test_the_script_honours_the_timeout(self) -> None:
        """Regression: embed mode waited a hard-coded 300 seconds."""
        from unified_ai_client import configure_provider, get_embedding

        configure_provider("script", timeout=42)
        with patch(
            "unified_ai_client.providers.script._run_script",
            return_value={"embedding": [1, 2]},
        ) as run:
            vector = get_embedding("script", "s.py", "hi")
        self.assertEqual(vector, [1.0, 2.0])
        self.assertEqual(run.call_args.args[2], 42)

    def test_the_model_is_tracked_for_release(self) -> None:
        from unified_ai_client import get_embedding
        from unified_ai_client import registry

        with patch.object(self._ollama(), "_post", return_value={"embeddings": [[0.1]]}):
            get_embedding("ollama", "embed-model", "hi")
        self.assertIn(("ollama", "embed-model"), registry._LOADED_MODELS)

    def test_an_empty_batch_sends_nothing(self) -> None:
        from unified_ai_client import get_embeddings

        with patch.object(self._ollama(), "_post", side_effect=AssertionError("sent")):
            self.assertEqual(get_embeddings("ollama", "m", []), [])

    def test_a_legacy_adapter_is_still_served(self) -> None:
        """An adapter written against get_embedding(model, text) keeps working."""
        from unified_ai_client.exceptions import UnsupportedOperationError
        from unified_ai_client.models import EmbeddingRequest
        from unified_ai_client.providers.base import BaseProvider

        class Legacy(BaseProvider):
            def __init__(self):
                self.config = ProviderConfig()

            def call(self, request):  # noqa: ANN001, ANN201
                raise NotImplementedError

            def get_embedding(self, model, text):  # noqa: ANN001, ANN201
                return [float(len(text))]

        provider = Legacy()
        request = EmbeddingRequest(provider="x", model="m", inputs=["a", "bcd"], timeout=1)
        self.assertEqual(provider.embed(request), [[1.0], [3.0]])
        request.dimensions = 8
        with self.assertRaises(UnsupportedOperationError):
            provider.embed(request)


class TestEmbeddingPayloads(FileFixtureCase):
    """What each adapter puts on the wire for text, batches, media and sizes."""

    def _ollama_payload(self, request_kwargs: dict, config: ProviderConfig | None = None,
                        response: dict | None = None) -> dict:
        from unified_ai_client.models import EmbeddingRequest
        from unified_ai_client.providers.ollama import OllamaProvider

        provider = OllamaProvider(config or ProviderConfig())
        request_kwargs.setdefault("inputs", ["hi"])
        request = EmbeddingRequest(provider="ollama", model="m", timeout=9, **request_kwargs)
        n = len(request.inputs)
        with patch.object(
            OllamaProvider, "_post",
            return_value=response or {"embeddings": [[0.1]] * n},
        ) as post:
            provider.embed(request)
        return post.call_args.args[1]

    def test_ollama_text_and_batch(self) -> None:
        self.assertEqual(self._ollama_payload({})["input"], "hi")
        self.assertEqual(
            self._ollama_payload({"inputs": ["a", "b"]})["input"], ["a", "b"]
        )

    def test_ollama_media_go_in_one_input_object(self) -> None:
        payload = self._ollama_payload(
            {"inputs": ["a red square"], "file_path": [self.sample(".png")]}
        )
        (item,) = payload["input"]
        self.assertEqual(item["text"], "a red square")
        self.assertIn("image", item)

    def test_ollama_refuses_a_second_image(self) -> None:
        from unified_ai_client.exceptions import UnsupportedFileError

        with self.assertRaises(UnsupportedFileError):
            self._ollama_payload({"file_path": [self.sample(".png"), self.make(".jpg")]})

    def test_ollama_refuses_video(self) -> None:
        from unified_ai_client.exceptions import UnsupportedFileError

        with self.assertRaises(UnsupportedFileError):
            self._ollama_payload({"file_path": [self.sample(".mp4")]})

    def test_ollama_dimensions_and_call_time_options(self) -> None:
        payload = self._ollama_payload(
            {"dimensions": 256, "extra_options": {"truncate": False, "keep_alive": -1}},
            config=ProviderConfig(extra_options={"dimensions": 768}),
        )
        self.assertEqual(payload["dimensions"], 256)
        self.assertIs(payload["truncate"], False)
        self.assertEqual(payload["keep_alive"], -1)

    def _compat(self, name: str, request_kwargs: dict, response: dict | None = None):
        from unified_ai_client.models import EmbeddingRequest

        cls = _provider_class_by_name(name)
        provider = cls(ProviderConfig()) if name in ("llamacpp", "lmstudio") \
            else cls(ProviderConfig(), api_key="k")
        request_kwargs.setdefault("inputs", ["hi"])
        request = EmbeddingRequest(provider=name, model="m", timeout=9, **request_kwargs)
        n = len(request.inputs)
        default = {"data": [{"index": i, "embedding": [float(i)]} for i in range(n)]}
        with patch.object(cls, "_post", return_value=response or default) as post:
            vectors = provider.embed(request)
        return post.call_args.args[1], vectors

    def test_openai_sends_dimensions(self) -> None:
        payload, _ = self._compat("openai", {"dimensions": 256})
        self.assertEqual(payload["dimensions"], 256)

    def test_a_size_nobody_can_honour_is_refused(self) -> None:
        """A full-size vector where a short one was asked for breaks an index."""
        from unified_ai_client.exceptions import UnsupportedOperationError

        for name in ("llamacpp", "mistral"):
            with self.subTest(provider=name):
                with self.assertRaises(UnsupportedOperationError):
                    self._compat(name, {"dimensions": 256})

    def test_batch_vectors_come_back_in_input_order(self) -> None:
        _, vectors = self._compat("openai", {"inputs": ["a", "b"]}, response={
            "data": [{"index": 1, "embedding": [1.0]}, {"index": 0, "embedding": [0.0]}],
        })
        self.assertEqual(vectors, [[0.0], [1.0]])

    def test_llamacpp_media_go_in_a_content_object(self) -> None:
        payload, _ = self._compat(
            "llamacpp", {"inputs": ["caption"], "file_path": [self.sample(".png")]}
        )
        (item,) = payload["input"]
        self.assertEqual(item["content"][0], {"type": "text", "text": "caption"})
        self.assertEqual(item["content"][1]["type"], "image_url")

    def test_a_provider_without_media_embeddings_refuses_files(self) -> None:
        from unified_ai_client.exceptions import UnsupportedFileError

        with self.assertRaises(UnsupportedFileError):
            self._compat("mistral", {"file_path": [self.sample(".png")]})

    def test_a_text_attachment_is_inlined_on_a_text_only_provider(self) -> None:
        path = self.make(".md")
        with open(path, "w", encoding="utf-8") as fh:
            fh.write("attached words")
        payload, _ = self._compat("mistral", {"inputs": ["q"], "file_path": [path]})
        self.assertIsInstance(payload["input"], str)
        self.assertIn("attached words", payload["input"])

    def test_google_dimensions_win_and_batches_stay_lists(self) -> None:
        from unified_ai_client.models import EmbeddingRequest
        from unified_ai_client.providers.google import GoogleProvider

        provider = GoogleProvider(
            ProviderConfig(extra_options={"output_dimensionality": 768}), api_key="k"
        )
        client = MagicMock()
        client.models.embed_content.return_value = MagicMock(
            embeddings=[MagicMock(values=[0.1]), MagicMock(values=[0.2])]
        )
        request = EmbeddingRequest(
            provider="google", model="m", inputs=["a", "b"], dimensions=256, timeout=9
        )
        with patch.object(provider, "_get_client", return_value=client):
            vectors = provider.embed(request)
        kwargs = client.models.embed_content.call_args.kwargs
        # One Content per text: gemini-embedding-2 aggregates a plain list of
        # strings into a single vector (verified live).
        self.assertEqual(len(kwargs["contents"]), 2)
        self.assertEqual(kwargs["contents"][1].parts[0].text, "b")
        self.assertEqual(kwargs["config"].output_dimensionality, 256)
        self.assertEqual(vectors, [[0.1], [0.2]])

    def test_the_script_receives_files_and_dimensions_only_when_set(self) -> None:
        from unified_ai_client.models import EmbeddingRequest
        from unified_ai_client.providers.script import ScriptProvider

        provider = ScriptProvider(ProviderConfig())
        payloads: list[dict] = []

        def fake_run(cmd, payload, timeout):  # noqa: ANN001, ANN202
            payloads.append(payload)
            return {"embedding": [0.0]}

        with patch(
            "unified_ai_client.providers.script._run_script", side_effect=fake_run
        ):
            provider.embed(EmbeddingRequest(
                provider="script", model="s.py", inputs=["a", "b"], timeout=9
            ))
            provider.embed(EmbeddingRequest(
                provider="script", model="s.py", inputs=["c"], timeout=9,
                file_path=["/x.png"], dimensions=64,
            ))
        self.assertEqual(payloads[0], {"mode": "embed", "text": "a"})
        self.assertEqual(payloads[1], {"mode": "embed", "text": "b"})
        self.assertEqual(payloads[2]["file_path"], ["/x.png"])
        self.assertEqual(payloads[2]["dimensions"], 64)


class TestFileSupportMatrix(FileFixtureCase):
    """Every provider declares what it can carry, and refuses the rest.

    The table is the specification: each provider maps to the file classes it
    can transmit natively. 'text' is deliberately absent everywhere, being
    inlined into the prompt rather than carried in a native block.
    """

    _SUPPORT = {
        # The Files API takes every class the library classifies natively.
        "google": {"image", "audio", "video", "document"},
        "openai": {"image", "audio", "document"},
        "anthropic": {"image", "document"},
        # input_video is llama-server's own extension, decoded with ffmpeg.
        "llamacpp": {"image", "audio", "video"},
        # images[] carries audio too, decoded by content (verified on 0.40.11).
        "ollama": {"image", "audio"},
        "mistral": {"image"},
        "cohere": {"image"},
        "meta": {"image"},
        "groq": {"image"},
        "xai": {"image"},
        "lmstudio": {"image"},
        # Empty by contract: only the script knows what it can open, so it
        # declares nothing and never calls validate_files(). See
        # docs/script-protocol.md.
        "script": frozenset(),
    }

    _SAMPLE = {"image": ".png", "audio": ".mp3", "video": ".mp4", "document": ".pdf"}

    def test_llamacpp_sends_video_as_input_video(self) -> None:
        """The block shape llama-server documents: raw base64 under data."""
        from unified_ai_client.providers.llamacpp import LlamaCppProvider

        provider = LlamaCppProvider(ProviderConfig())
        block = provider._build_native_block(self.sample(".mp4"), "video")
        self.assertEqual(block["type"], "input_video")
        self.assertIn("data", block["input_video"])

    def test_a_video_never_reaches_a_provider_that_cannot_carry_it(self) -> None:
        """openai shares the block builder, but declares no video, so it refuses."""
        from unified_ai_client.exceptions import UnsupportedFileError
        from unified_ai_client.providers.openai import OpenAiProvider

        provider = OpenAiProvider(ProviderConfig(), api_key="fake")
        with patch.object(OpenAiProvider, "_post", side_effect=AssertionError("sent")):
            with self.assertRaises(UnsupportedFileError):
                provider.call(AiRequest(
                    provider="openai", model="m", prompt="p",
                    file_path=self.sample(".mp4"),
                ))

    def test_table_covers_every_registered_provider(self) -> None:
        self.assertEqual(
            set(self._SUPPORT), set(_PROVIDER_CLASSES),
            "a provider was added or removed without updating this table",
        )

    def test_declared_support_matches_the_table(self) -> None:
        for name, expected in self._SUPPORT.items():
            with self.subTest(provider=name):
                cls = _provider_class_by_name(name)
                self.assertEqual(set(cls.SUPPORTED_FILE_TYPES), expected)

    def test_unsupported_classes_raise(self) -> None:
        """The refusal must name the file and the provider, not just fail."""
        from unified_ai_client.exceptions import UnsupportedFileError
        from unified_ai_client.file_utils import validate_files

        for name, supported in self._SUPPORT.items():
            for file_type, suffix in self._SAMPLE.items():
                if file_type in supported:
                    continue
                with self.subTest(provider=name, file_type=file_type):
                    path = self.sample(suffix)
                    with self.assertRaises(UnsupportedFileError) as ctx:
                        validate_files([path], name, frozenset(supported))
                    message = str(ctx.exception)
                    self.assertIn(path, message)
                    self.assertIn(name, message)

    def test_supported_classes_pass(self) -> None:
        from unified_ai_client.file_utils import validate_files

        for name, supported in self._SUPPORT.items():
            for file_type in supported:
                with self.subTest(provider=name, file_type=file_type):
                    path = self.sample(self._SAMPLE[file_type])
                    self.assertEqual(
                        validate_files([path], name, frozenset(supported)),
                        [(path, file_type)],
                    )

    def test_script_passes_unsupported_files_straight_through(self) -> None:
        """The one provider that must NOT refuse: only the script knows.

        Its empty SUPPORTED_FILE_TYPES row above says what it declares; this
        says what it does. The passthrough is a public contract
        (docs/script-protocol.md), and without this the row would read as
        "refuses everything", which is the opposite of the truth.
        """
        from unified_ai_client.models import AiRequest
        from unified_ai_client.providers import script as script_module
        from unified_ai_client.providers.script import ScriptProvider

        audio = self.sample(".mp3")
        captured: dict = {}

        def fake_run(cmd, payload, timeout):
            captured.update(payload)
            return {"text": "ok"}

        provider = ScriptProvider(ProviderConfig())
        request = AiRequest(provider="script", model="fake.py", prompt="hi",
                            file_path=audio)
        with patch.object(script_module, "_run_script", side_effect=fake_run):
            provider.call(request)

        self.assertEqual(captured["file_path"], [audio])

    def test_text_is_accepted_everywhere(self) -> None:
        """No provider has a native text block, so inlining must stay open."""
        from unified_ai_client.file_utils import validate_files

        for name, supported in self._SUPPORT.items():
            with self.subTest(provider=name):
                path = self.sample(".md")
                self.assertEqual(
                    validate_files([path], name, frozenset(supported)),
                    [(path, "text")],
                )

    def test_unknown_extensions_raise(self) -> None:
        """An unrecognised file is refused rather than guessed at as text."""
        from unified_ai_client.exceptions import UnsupportedFileError
        from unified_ai_client.file_utils import validate_files

        path = self.make(".bin", bytes([0, 1, 2]))
        with self.assertRaises(UnsupportedFileError):
            validate_files([path], "groq", frozenset({"image"}))

    def test_a_missing_file_is_reported_before_anything_is_read(self) -> None:
        from unified_ai_client.file_utils import validate_files

        good = self.make(".png")
        with self.assertRaises(FileNotFoundError):
            validate_files([good, "no-such-file.png"], "groq", frozenset({"image"}))

    def test_script_validates_nothing(self) -> None:
        """The script owns its own type policy; the library must not guess."""
        cls = _provider_class_by_name("script")
        self.assertEqual(set(cls.SUPPORTED_FILE_TYPES), set())


class TestUnsupportedFilesAreNotRetried(FileFixtureCase):
    """A rejected attachment must fail at once, not after the backoff budget."""

    def test_with_retry_reraises_immediately(self) -> None:
        from unified_ai_client.exceptions import UnsupportedFileError
        from unified_ai_client.retry import with_retry

        calls = {"n": 0}

        def always_unsupported() -> None:
            calls["n"] += 1
            raise UnsupportedFileError("nope")

        with self.assertRaises(UnsupportedFileError):
            with_retry(always_unsupported, max_retries=3, base_delay=0.01)
        self.assertEqual(calls["n"], 1)

    def test_a_bad_attachment_fails_call_ai_without_backoff(self) -> None:
        """The end-to-end path, not just the validator.

        Validating in the right place is not enough: the error also has to be
        one with_retry() declines to retry. Raising a plain FileNotFoundError
        here cost three backoff rounds before the caller heard about a path that
        was never going to appear.
        """
        import time
        from unified_ai_client import call_ai
        from unified_ai_client.exceptions import UnsupportedFileError

        cases = (
            ("missing path", "no-such-file.png", FileNotFoundError),
            ("unsupported type", self.make(".mp3"), UnsupportedFileError),
        )
        for label, path, expected in cases:
            with self.subTest(case=label):
                started = time.monotonic()
                with self.assertRaises(expected):
                    call_ai(
                        provider="groq",
                        model="irrelevant",
                        prompt="hi",
                        file_path=path,
                        max_retries=3,
                        retry_base_delay=5.0,
                    )
                self.assertLess(
                    time.monotonic() - started,
                    2.0,
                    "attachment errors must surface immediately, not after backoff",
                )

    def test_ordinary_failures_are_still_retried(self) -> None:
        """The non-retry path must not disable retrying in general."""
        from unified_ai_client.retry import with_retry

        calls = {"n": 0}

        def flaky() -> str:
            calls["n"] += 1
            if calls["n"] < 3:
                raise RuntimeError("transient")
            return "ok"

        self.assertEqual(with_retry(flaky, max_retries=3, base_delay=0.01), "ok")
        self.assertEqual(calls["n"], 3)


class TestTextAttachmentDecoding(FileFixtureCase):
    """A text attachment that is not text must not become placeholder prose."""

    def test_undecodable_text_file_raises(self) -> None:
        from unified_ai_client.exceptions import FileDecodeError
        from unified_ai_client.file_utils import format_text_attachment

        path = self.make(".txt", bytes([0xFF, 0xFE, 0x00, 0x80]) + b"binary")
        with self.assertRaises(FileDecodeError):
            format_text_attachment(path)

    def test_no_placeholder_text_survives_in_the_library(self) -> None:
        """The old fallback reached the model as if it were file content."""
        import unified_ai_client.file_utils as file_utils

        source = Path(file_utils.__file__).read_text(encoding="utf-8")
        self.assertNotIn("could not be read as text", source)


class TestNativeBlockShapes(FileFixtureCase):
    """The block a provider emits must match what its API actually accepts."""

    def test_openai_pdf_uses_the_chat_completions_file_block(self) -> None:
        """'input_file' is the Responses API name and is rejected here."""
        provider = _provider_class("openai", "OpenAiProvider")(
            ProviderConfig(), api_key="fake"
        )
        path = self.make(".pdf", b"%PDF-1.4 fake")
        block = provider._build_native_block(path, "document")

        self.assertEqual(block["type"], "file")
        self.assertIn("file_data", block["file"])
        self.assertTrue(
            block["file"]["file_data"].startswith("data:application/pdf;base64,")
        )

    def test_llamacpp_audio_uses_an_input_audio_block(self) -> None:
        provider = _provider_class("llamacpp", "LlamaCppProvider")(ProviderConfig())
        path = self.make(".wav", b"RIFFfake")
        block = provider._build_native_block(path, "audio")

        self.assertEqual(block["type"], "input_audio")
        self.assertEqual(block["input_audio"]["format"], "wav")
        self.assertTrue(block["input_audio"]["data"])

    def test_image_blocks_carry_a_data_url(self) -> None:
        provider = _provider_class("groq", "GroqProvider")(
            ProviderConfig(), api_key="fake"
        )
        path = self.make(".png", b"\x89PNG")
        block = provider._build_native_block(path, "image")

        self.assertEqual(block["type"], "image_url")
        self.assertTrue(
            block["image_url"]["url"].startswith("data:image/png;base64,")
        )


class TestEmptyPromptWithAnAttachment(FileFixtureCase):
    """prompt='' plus a file must not send an empty text block or Part.

    Regression: anthropic and google both appended a text block unconditionally,
    so `call_ai(m, prompt="", file_path="photo.png")` -- a legitimate "describe
    this" call with the instruction in the system prompt -- produced an empty
    text block or Part that the API rejects.
    """

    def test_anthropic_omits_the_empty_text_block_with_an_image(self) -> None:
        provider = _provider_class("anthropic", "AnthropicProvider")(
            ProviderConfig(), api_key="k"
        )
        path = self.make(".png", b"\x89PNG")
        with patch.object(provider, "_upload_file", side_effect=_fake_upload):
            content = provider._build_user_content("", [path])
        self.assertTrue(all(block["type"] != "text" for block in content))

    def test_anthropic_still_inlines_a_text_attachment(self) -> None:
        """The guard is "nothing to say", not "the prompt string was empty"."""
        provider = _provider_class("anthropic", "AnthropicProvider")(
            ProviderConfig(), api_key="k"
        )
        path = self.make(".md", b"important context")
        content = provider._build_user_content("", [path])
        text_blocks = [b for b in content if b["type"] == "text"]
        self.assertEqual(len(text_blocks), 1)
        self.assertIn("important context", text_blocks[0]["text"])

    def test_anthropic_never_sends_an_empty_content_array(self) -> None:
        """The safety valve: genuinely nothing to say still needs one block."""
        provider = _provider_class("anthropic", "AnthropicProvider")(
            ProviderConfig(), api_key="k"
        )
        content = provider._build_user_content("", [])
        self.assertEqual(len(content), 1)

    def _google_call(self, prompt: str, file_path: str | None):
        from types import SimpleNamespace
        from unified_ai_client.providers.google import GoogleProvider

        provider = GoogleProvider(ProviderConfig(), api_key="fake-key")
        fake_response = MagicMock()
        fake_response.candidates = []
        fake_response.prompt_feedback = None
        fake_response.text = "ok"
        fake_client = MagicMock()
        fake_client.models.generate_content.return_value = fake_response

        request = AiRequest(
            provider="google", model="gemini-2.5-flash", prompt=prompt,
            file_path=file_path, timeout=30,
        )
        # _upload_file is patched with a real .uri/.mime_type, which
        # _build_parts_for_files needs to build a Part: a bare MagicMock
        # fails pydantic validation, and the real upload path would poll for
        # ACTIVE state for real seconds against a mock that never satisfies it.
        fake_ref = SimpleNamespace(uri="gs://bucket/f", mime_type="image/png")
        with patch.object(GoogleProvider, "_get_client", return_value=fake_client), \
                patch.object(provider, "_upload_file", return_value=fake_ref):
            provider.call(request)

        contents = fake_client.models.generate_content.call_args.kwargs["contents"]
        return contents[-1].parts

    def test_google_omits_the_empty_text_part_with_an_image(self) -> None:
        path = self.make(".png", b"\x89PNG")
        parts = self._google_call("", path)
        self.assertFalse(any(p.text == "" for p in parts))

    def test_google_never_sends_an_empty_parts_list(self) -> None:
        parts = self._google_call("", None)
        self.assertEqual(len(parts), 1)


class TestToolMessageKeepsItsCallId(ProviderRegistryIsolation):
    """A history 'tool' message without tool_call_id is a 400 waiting to happen.

    With tool_results the library supplies the id itself; a history entry
    built by ToolResult.to_message() or by hand carries it, and it must reach
    the payload rather than be read and dropped.
    """

    def test_the_id_reaches_the_payload(self) -> None:
        history = [{
            "role": "tool",
            "content": "22°C and sunny",
            "tool_call_id": "call_abc123",
        }]
        payload = _capture_http_payload(
            "openai", ProviderConfig(), messages=history
        )
        self.assertEqual(payload["messages"][0]["tool_call_id"], "call_abc123")

    def test_a_missing_id_is_not_invented(self) -> None:
        """No fallback: a wrong link is worse than a visible KeyError upstream."""
        history = [{"role": "tool", "content": "22°C and sunny"}]
        payload = _capture_http_payload(
            "openai", ProviderConfig(), messages=history
        )
        self.assertNotIn("tool_call_id", payload["messages"][0])


class TestHistoryMessageKeepsEverything(FileFixtureCase):
    """text + files + tool_calls on one history message must all survive.

    Regression, the same shape in four places: anthropic returned early inside
    its tool_calls branch without ever looking at file_paths; google's tool_calls
    branch was the 'if' half of an if/else whose 'else' appended the text Part;
    ollama's file branch built its own entry dict and never checked tool_calls.
    Three different bugs from the same cause (an exclusive branch where the
    fields should have been independent), the same shape that once turned an
    .mp3 into a placeholder the model answered as though it had heard.
    """

    def _history(self, path: str) -> list[dict]:
        return [{
            "role": "assistant",
            "content": "let me check the weather",
            "files": [path],
            "tool_calls": [
                {"function": {"name": "get_weather", "arguments": {"city": "Rome"}}}
            ],
        }]

    def test_http_adapters_keep_text_file_and_tool_calls(self) -> None:
        path = self.make(".png", b"\x89PNG")
        for name in ("openai", "anthropic", "ollama"):
            with self.subTest(provider=name):
                payload = _capture_http_payload(
                    name, ProviderConfig(), messages=self._history(path)
                )
                msg = payload["messages"][0]
                serialized = str(msg)
                with self.subTest(field="text"):
                    self.assertIn("let me check the weather", serialized)
                with self.subTest(field="tool_calls"):
                    self.assertIn("get_weather", serialized)
                with self.subTest(field="file"):
                    if name == "ollama":
                        self.assertTrue(msg.get("images"))
                    else:
                        blocks = msg["content"] if isinstance(msg["content"], list) else []
                        self.assertTrue(
                            any(b.get("type") in ("image", "image_url") for b in blocks)
                        )

    def test_google_keeps_text_file_and_tool_calls(self) -> None:
        from types import SimpleNamespace
        from unified_ai_client.providers.google import GoogleProvider

        provider = GoogleProvider(ProviderConfig(), api_key="fake-key")
        fake_response = MagicMock()
        fake_response.candidates = []
        fake_response.prompt_feedback = None
        fake_response.text = "ok"
        fake_client = MagicMock()
        fake_client.models.generate_content.return_value = fake_response

        path = self.make(".png", b"\x89PNG")
        request = AiRequest(
            provider="google", model="gemini-2.5-flash", prompt="ignored",
            messages=self._history(path), timeout=30,
        )
        # _upload_file is patched rather than the raw client: _build_parts_for_files
        # needs a real .uri/.mime_type to build a Part, which a bare MagicMock
        # cannot provide, and the real upload path would poll for ACTIVE state
        # for real seconds against a mock that never satisfies it.
        fake_ref = SimpleNamespace(uri="gs://bucket/photo.png", mime_type="image/png")
        with patch.object(GoogleProvider, "_get_client", return_value=fake_client), \
                patch.object(provider, "_upload_file", return_value=fake_ref):
            provider.call(request)

        contents = fake_client.models.generate_content.call_args.kwargs["contents"]
        history_turn = contents[0]
        serialized = str(history_turn)
        with self.subTest(field="text"):
            self.assertTrue(any(p.text == "let me check the weather" for p in history_turn.parts))
        with self.subTest(field="tool_calls"):
            self.assertIn("get_weather", serialized)
        with self.subTest(field="file"):
            self.assertIn("photo.png", serialized)


class TestProviderRefusalsEndToEnd(FileFixtureCase):
    """The refusal must happen while building content, not at the transport."""

    def test_ollama_refuses_audio_it_cannot_decode(self) -> None:
        """OGG is a 400 from the server; refused here, before anything is sent."""
        from unified_ai_client.exceptions import UnsupportedFileError

        provider = _provider_class("ollama", "OllamaProvider")(ProviderConfig())
        path = self.make(".ogg")
        with self.assertRaises(UnsupportedFileError) as ctx:
            provider._process_files_for_message([path], "what do you hear?")
        self.assertIn(".wav", str(ctx.exception))

    def test_ollama_carries_decodable_audio_in_images(self) -> None:
        provider = _provider_class("ollama", "OllamaProvider")(ProviderConfig())
        for suffix in (".wav", ".mp3", ".flac"):
            with self.subTest(suffix=suffix):
                _, images = provider._process_files_for_message(
                    [self.make(suffix, b"RIFF")], "what do you hear?"
                )
                self.assertEqual(images, [base64.b64encode(b"RIFF").decode()])

    def test_ollama_refuses_pdfs(self) -> None:
        from unified_ai_client.exceptions import UnsupportedFileError

        provider = _provider_class("ollama", "OllamaProvider")(ProviderConfig())
        with self.assertRaises(UnsupportedFileError):
            provider._process_files_for_message([self.make(".pdf")], "summarise")

    def test_ollama_still_carries_images_and_text(self) -> None:
        provider = _provider_class("ollama", "OllamaProvider")(ProviderConfig())
        image = self.make(".png", b"\x89PNG")
        notes = self.make(".md", b"green")

        prompt, images = provider._process_files_for_message(
            [image, notes], "describe"
        )
        self.assertEqual(len(images), 1)
        self.assertIn("green", prompt)
        self.assertEqual(prompt.count("describe"), 1)

    def test_anthropic_refuses_audio_instead_of_dropping_it(self) -> None:
        """It used to log a warning and answer as if it had heard the file."""
        from unified_ai_client.exceptions import UnsupportedFileError

        provider = _provider_class("anthropic", "AnthropicProvider")(
            ProviderConfig(), api_key="fake"
        )
        path = self.make(".wav")
        with self.assertRaises(UnsupportedFileError):
            provider._build_user_content("transcribe this", [path])

    def test_compat_providers_refuse_audio_and_pdf(self) -> None:
        from unified_ai_client.exceptions import UnsupportedFileError

        provider = _provider_class("groq", "GroqProvider")(
            ProviderConfig(), api_key="fake"
        )
        for suffix in (".mp3", ".pdf"):
            with self.subTest(suffix=suffix):
                path = self.make(suffix)
                with self.assertRaises(UnsupportedFileError):
                    provider._build_user_content("summarise", [path])

    def test_extensionless_text_files_are_inlined_not_refused(self) -> None:
        """A Dockerfile is among the most common things handed to an LLM.

        It has no extension, so before the name lookup existed it classified as
        unknown and the strict policy refused it.
        """
        provider = _provider_class_by_name("groq")(ProviderConfig(), api_key="fake")
        directory = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, directory, ignore_errors=True)
        path = os.path.join(directory, "Dockerfile")
        with open(path, "w", encoding="utf-8") as handle:
            handle.write("FROM python:3.12-slim")
        self._paths.append(path)

        content = provider._build_user_content("Review this image build.", [path])
        self.assertIsInstance(content, str)
        self.assertIn("python:3.12-slim", content)
        self.assertIn("Dockerfile", content)

    def test_compat_providers_still_inline_text(self) -> None:
        provider = _provider_class("groq", "GroqProvider")(
            ProviderConfig(), api_key="fake"
        )
        path = self.make(".md", b"the colour is blue")
        content = provider._build_user_content("what colour?", [path])

        self.assertIsInstance(content, str)
        self.assertIn("blue", content)
        self.assertIn("what colour?", content)


class TestFileHandlingLive(RequiresCredential, FileFixtureCase):
    """Real requests confirming the block shapes the offline tests assert.

    These are the checks the documentation could not settle. Each skips when
    its provider is unreachable, so a normal run stays offline.
    """

    def _llamacpp_available(self) -> bool:
        import urllib.request
        try:
            urllib.request.urlopen("http://localhost:8080/v1/models", timeout=2)
            return True
        except Exception:
            return False

    def test_llamacpp_live_audio(self) -> None:
        """Confirm this build routes input_audio rather than rejecting it.

        Upstream evidence is contradictory: llama.cpp's server README documents
        the block, while the issue tracking it was closed as not planned. Only
        the running server settles it.
        """
        if not self._llamacpp_available():
            self.skipTest("llama.cpp server not reachable at localhost:8080")

        from unified_ai_client import call_ai

        # A minimal valid WAV: 44-byte header plus one sample of silence.
        header = (
            b"RIFF" + (36 + 2).to_bytes(4, "little") + b"WAVEfmt "
            + (16).to_bytes(4, "little")
            + (1).to_bytes(2, "little") + (1).to_bytes(2, "little")
            + (8000).to_bytes(4, "little") + (16000).to_bytes(4, "little")
            + (2).to_bytes(2, "little") + (16).to_bytes(2, "little")
            + b"data" + (2).to_bytes(4, "little") + (0).to_bytes(2, "little")
        )
        path = self.make(".wav", header)

        response = call_ai(
            provider="llamacpp",
            model="local",
            prompt="Reply with the single word OK.",
            file_path=path,
            temperature=0.0,
            timeout=60,
            max_retries=1,
        )
        self.assertIsInstance(response.text, str)

    def test_openai_live_pdf(self) -> None:
        """The 'file' block must be accepted where 'input_file' was not."""
        self._require_credential("openai_api_key")
        from unified_ai_client import call_ai

        pdf = (
            b"%PDF-1.4\n"
            b"1 0 obj<</Type/Catalog/Pages 2 0 R>>endobj\n"
            b"2 0 obj<</Type/Pages/Kids[3 0 R]/Count 1>>endobj\n"
            b"3 0 obj<</Type/Page/Parent 2 0 R/MediaBox[0 0 99 99]>>endobj\n"
            b"trailer<</Root 1 0 R>>\n"
        )
        path = self.make(".pdf", pdf)

        response = call_ai(
            provider="openai",
            model="gpt-4o-mini",
            prompt="Reply with exactly the word READ and nothing else.",
            file_path=path,
            temperature=0.0,
            timeout=60,
            max_retries=1,
        )
        self.assertIsInstance(response.text, str)

    def test_cohere_live_image(self) -> None:
        """The one support-table row the documentation left ambiguous."""
        self._require_credential("cohere_api_key")
        from unified_ai_client import call_ai

        # 1x1 transparent PNG.
        png = base64.b64decode(
            "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAAC0lEQVR4nGNgYAAAAAM"
            "AASsJTYQAAAAASUVORK5CYII="
        )
        path = self.make(".png", png)

        response = call_ai(
            provider="cohere",
            model="command-a-vision-07-2025",
            prompt="Reply with exactly the word SEEN and nothing else.",
            file_path=path,
            temperature=0.0,
            timeout=60,
            max_retries=1,
        )
        self.assertIsInstance(response.text, str)


# ---------------------------------------------------------------------------
# Sampling parameters
# ---------------------------------------------------------------------------

_OK_RESPONSE = {
    "choices": [{"message": {"content": "x"}}],
    "usage": {},
    "content": [{"type": "text", "text": "x"}],
    "message": {"content": "x"},
}


class TestSamplingParameters(unittest.TestCase):
    """What reaches the wire when the caller asks for nothing.

    top_k and top_p used to default to 64 and 0.95 on AiRequest, so the
    `if ... is not None` guards in every adapter were always true and both
    values were sent on every request. OpenAI's Chat Completions API rejects
    top_k as an unknown argument, so the provider was unusable with library
    defaults, and no test looked at the set of payload keys.
    """

    def _openai_payload(self, **request_kwargs) -> dict:
        from unified_ai_client.providers.openai import OpenAiProvider

        provider = OpenAiProvider(ProviderConfig(), api_key="fake-key")
        seen = {}

        def fake_post(self, endpoint, payload, timeout):
            seen["payload"] = payload
            return _OK_RESPONSE

        with patch.object(OpenAiProvider, "_post", fake_post):
            provider.call(AiRequest(
                provider="openai", model="gpt-4o", prompt="hi",
                timeout=30, **request_kwargs,
            ))
        return seen["payload"]

    def _anthropic_payload(self, **request_kwargs) -> dict:
        from unified_ai_client.providers.anthropic import AnthropicProvider

        provider = AnthropicProvider(ProviderConfig(), api_key="fake-key")
        seen = {}

        def fake_post(self, payload, timeout):
            seen["payload"] = payload
            return _OK_RESPONSE

        with patch.object(AnthropicProvider, "_post", fake_post):
            provider.call(AiRequest(
                provider="anthropic", model="claude-opus-4-6", prompt="hi",
                timeout=30, **request_kwargs,
            ))
        return seen["payload"]

    def _ollama_options(self, **request_kwargs) -> dict:
        from unified_ai_client.providers.ollama import OllamaProvider

        provider = OllamaProvider(ProviderConfig())
        seen = {}

        def fake_post(self, endpoint, payload, timeout):
            seen["payload"] = payload
            return _OK_RESPONSE

        with patch.object(OllamaProvider, "_post", fake_post):
            provider.call(AiRequest(
                provider="ollama", model="m", prompt="hi",
                timeout=30, **request_kwargs,
            ))
        return seen["payload"]["options"]

    def test_openai_is_sent_no_top_k(self) -> None:
        """Regression: an unasked-for top_k made every openai call a 400."""
        self.assertNotIn("top_k", self._openai_payload())

    def test_openai_sends_top_k_when_asked(self) -> None:
        """Omitting by default must not mean ignoring an explicit value."""
        self.assertEqual(self._openai_payload(top_k=10)["top_k"], 10)

    def test_config_level_top_p_is_reachable(self) -> None:
        """Regression: `opts.get("top_p")` was dead code.

        request.top_p was never None, so the fallback to a value registered
        via configure_provider() could not be reached.
        """
        from unified_ai_client.providers.openai import OpenAiProvider

        provider = OpenAiProvider(
            ProviderConfig(extra_options={"top_p": 0.1}), api_key="fake-key"
        )
        seen = {}

        def fake_post(self, endpoint, payload, timeout):
            seen["payload"] = payload
            return _OK_RESPONSE

        with patch.object(OpenAiProvider, "_post", fake_post):
            provider.call(AiRequest(
                provider="openai", model="gpt-4o", prompt="hi", timeout=30,
            ))
        self.assertEqual(seen["payload"]["top_p"], 0.1)

    def test_ollama_leaves_sampling_and_residency_to_the_model(self) -> None:
        """No house defaults: the Modelfile and the server decide.

        Ollama used to receive top_k=64, top_p=0.95, temperature=0.7 and
        keep_alive="15m" on every request that set nothing, values this library
        invented that overrode whatever the model's own Modelfile tuned.
        """
        from unified_ai_client.providers.ollama import OllamaProvider

        provider = OllamaProvider(ProviderConfig())
        for use_generate in (False, True):
            with self.subTest(use_generate=use_generate):
                seen = {}

                def fake_post(self, endpoint, payload, timeout):
                    seen["payload"] = payload
                    return _OK_RESPONSE

                with patch.object(OllamaProvider, "_post", fake_post):
                    provider.call(AiRequest(
                        provider="ollama", model="m", prompt="hi", timeout=30,
                        extra_options={"use_generate": use_generate},
                    ))
                payload = seen["payload"]
                for key in ("temperature", "top_k", "top_p"):
                    self.assertNotIn(key, payload["options"])
                self.assertNotIn("keep_alive", payload)

    def test_ollama_embedding_leaves_keep_alive_to_the_server(self) -> None:
        from unified_ai_client.providers.ollama import OllamaProvider

        provider = OllamaProvider(ProviderConfig())
        with patch.object(
            OllamaProvider, "_post", return_value={"embeddings": [[0.1]]}
        ) as post:
            provider.get_embedding("m", "hi")
        self.assertNotIn("keep_alive", post.call_args.args[1])

    def test_ollama_still_honours_an_explicit_value(self) -> None:
        self.assertEqual(self._ollama_options(top_k=10)["top_k"], 10)

    def _ollama_options_with_config(self, config: ProviderConfig, **request_kwargs) -> dict:
        from unified_ai_client.providers.ollama import OllamaProvider

        provider = OllamaProvider(config)
        seen = {}

        def fake_post(self, endpoint, payload, timeout):
            seen["payload"] = payload
            return _OK_RESPONSE

        with patch.object(OllamaProvider, "_post", fake_post):
            provider.call(AiRequest(
                provider="ollama", model="m", prompt="hi",
                timeout=30, **request_kwargs,
            ))
        return seen["payload"]["options"]

    def test_ollama_explicit_call_time_value_beats_config_extra_options(self) -> None:
        """Regression: extra_options from configure_provider() won over an
        explicit call-time top_k, the opposite of the documented precedence.

        _fold_options(opts, options) used to run after temperature/top_k/
        top_p were set from the request, unconditionally overwriting them
        with whatever configure_provider() had registered.
        """
        config = ProviderConfig(extra_options={"top_k": 999, "top_p": 0.01})
        options = self._ollama_options_with_config(config, top_k=10, top_p=0.5)
        self.assertEqual(options["top_k"], 10)
        self.assertEqual(options["top_p"], 0.5)

    def test_ollama_config_extra_options_still_apply_when_nothing_else_does(self) -> None:
        """The config-level value must still reach the payload on its own."""
        config = ProviderConfig(extra_options={"top_k": 999})
        options = self._ollama_options_with_config(config)
        self.assertEqual(options["top_k"], 999)

    def test_ollama_call_time_extra_options_beat_config_when_no_param_given(self) -> None:
        """extra_options set at call time override the same key from
        configure_provider(), the ordering docs/configuration.md documents,
        as long as the caller does not also pass the named parameter."""
        config = ProviderConfig(extra_options={"top_k": 999})
        options = self._ollama_options_with_config(
            config, extra_options={"top_k": 5},
        )
        self.assertEqual(options["top_k"], 5)

    def test_ollama_explicit_parameter_beats_call_time_extra_options_too(self) -> None:
        """When a call gives both the named parameter and extra_options for
        the same key, the parameter wins: it is the more specific signal for
        this exact call, and extra_options exists to reach settings the
        named parameters do not cover, not to second-guess the ones given
        alongside it."""
        config = ProviderConfig(extra_options={"top_k": 999})
        options = self._ollama_options_with_config(
            config, top_k=10, extra_options={"top_k": 5},
        )
        self.assertEqual(options["top_k"], 10)

    def test_ollama_config_extra_options_do_not_leak_unrelated_model_params(self) -> None:
        """A sanity check that the reorder did not drop config extras that
        are not temperature/top_k/top_p, such as num_ctx."""
        config = ProviderConfig(extra_options={"num_ctx": 8000})
        options = self._ollama_options_with_config(config)
        self.assertEqual(options["num_ctx"], 8000)

    def test_thinking_strips_what_anthropic_refuses(self) -> None:
        """Regression: thinking=True was a 400 on every Claude model.

        The Messages API rejects top_k and top_p with thinking enabled, and
        accepts temperature only at its default, but all three were sent
        unconditionally. temperature used to be forced to 1; it is now left
        out, which is the same default without sending a value.
        """
        payload = self._anthropic_payload(thinking=True)
        self.assertIn("thinking", payload)
        for key in ("temperature", "top_k", "top_p"):
            self.assertNotIn(key, payload)

    def test_an_explicit_top_k_is_dropped_too_when_thinking(self) -> None:
        """The API refuses it whoever asked for it, and the drop is announced."""
        with self.assertLogs(
            "unified_ai_client.providers.anthropic", level="WARNING"
        ) as cm:
            payload = self._anthropic_payload(thinking=True, top_k=10, temperature=0.2)
        self.assertNotIn("top_k", payload)
        self.assertNotIn("temperature", payload)
        self.assertTrue(any("top_k" in line and "temperature" in line for line in cm.output))

    def test_without_thinking_temperature_is_left_alone(self) -> None:
        payload = self._anthropic_payload(temperature=0.3)
        self.assertEqual(payload["temperature"], 0.3)


# ---------------------------------------------------------------------------
# Ollama use_generate: fail fast instead of silently dropping the conversation
# ---------------------------------------------------------------------------

class TestOllamaGenerateModeRejectsChat(unittest.TestCase):
    """/api/generate has no place for tools or history.

    Regression: use_generate=True used to post only the prompt (and any
    images) to /api/generate, silently discarding request.tools,
    request.tool_results and request.messages instead of refusing. A4/A10-class
    silent data loss, applied to the whole conversation rather than a single
    field. A system prompt used to be refused too, but the endpoint does carry
    one, in its own `system` field: see TestOllamaGenerateMode.
    """

    def _call(self, **request_kwargs):
        from unified_ai_client.providers.ollama import OllamaProvider

        provider = OllamaProvider(
            ProviderConfig(extra_options={"use_generate": True})
        )

        def fail_if_called(_self, endpoint, payload, timeout):
            raise AssertionError(
                "must not reach the network once the field is unsupported"
            )

        with patch.object(OllamaProvider, "_post", fail_if_called):
            provider.call(AiRequest(
                provider="ollama", model="m", prompt="hi", timeout=30,
                **request_kwargs,
            ))

    def test_rejects_tools(self) -> None:
        from unified_ai_client.exceptions import NonRetryableError
        from unified_ai_client.models import ToolDefinition

        with self.assertRaises(NonRetryableError) as ctx:
            self._call(tools=[ToolDefinition(
                name="f", description="d", parameters={"type": "object"},
            )])
        self.assertIn("tools", str(ctx.exception))

    def test_rejects_tool_results(self) -> None:
        from unified_ai_client.exceptions import NonRetryableError
        from unified_ai_client.models import ToolResult

        with self.assertRaises(NonRetryableError) as ctx:
            self._call(
                messages=[{"role": "user", "content": "hi"}],
                tool_results=[ToolResult(call_id="1", name="f", content="done")],
            )
        self.assertIn("tool_results", str(ctx.exception))

    def test_rejects_message_history(self) -> None:
        from unified_ai_client.exceptions import NonRetryableError

        with self.assertRaises(NonRetryableError) as ctx:
            self._call(messages=[{"role": "user", "content": "earlier"}])
        self.assertIn("messages", str(ctx.exception))

    def test_a_bare_prompt_still_works(self) -> None:
        """The one case use_generate actually supports must be unaffected."""
        from unified_ai_client.providers.ollama import OllamaProvider

        provider = OllamaProvider(
            ProviderConfig(extra_options={"use_generate": True})
        )
        seen = {}

        def fake_post(self, endpoint, payload, timeout):
            seen["endpoint"] = endpoint
            seen["payload"] = payload
            return _OK_RESPONSE

        with patch.object(OllamaProvider, "_post", fake_post):
            provider.call(AiRequest(
                provider="ollama", model="m", prompt="hi", timeout=30,
            ))
        self.assertEqual(seen["endpoint"], "/api/generate")
        self.assertEqual(seen["payload"]["prompt"], "hi")


class TestOllamaGenerateMode(unittest.TestCase):
    """What /api/generate does carry must reach it, and come back from it."""

    def _generate(self, response: dict | None = None, **request_kwargs):
        from unified_ai_client.providers.ollama import OllamaProvider

        provider = OllamaProvider(
            ProviderConfig(extra_options={"use_generate": True})
        )
        seen = {}

        def fake_post(self, endpoint, payload, timeout):
            seen["endpoint"] = endpoint
            seen["payload"] = payload
            return response or _OK_RESPONSE

        with patch.object(OllamaProvider, "_post", fake_post):
            result = provider.call(AiRequest(
                provider="ollama", model="m", prompt="hi", timeout=30,
                **request_kwargs,
            ))
        return seen["payload"], result

    def test_system_prompt_travels_in_its_own_field(self) -> None:
        """Regression: a system prompt was refused, though `system` exists."""
        payload, _ = self._generate(system_prompt="be terse")
        self.assertEqual(payload["system"], "be terse")
        self.assertEqual(payload["prompt"], "hi")

    def test_thinking_is_sent(self) -> None:
        """Regression: thinking=True/False was silently dropped here."""
        for flag in (True, False):
            with self.subTest(thinking=flag):
                payload, _ = self._generate(thinking=flag)
                self.assertIs(payload["think"], flag)
        payload, _ = self._generate()
        self.assertNotIn("think", payload)

    def test_the_trace_is_harvested(self) -> None:
        """Regression: the top-level `thinking` field was thrown away."""
        _, result = self._generate(
            response={"response": "4", "thinking": "2 plus 2", "eval_count": 10},
            thinking=True,
        )
        self.assertEqual(result.text, "4")
        self.assertEqual(result.reasoning_text, "2 plus 2")
        self.assertGreater(result.reasoning_tokens, 0)


class TestOllamaRequestFields(unittest.TestCase):
    """Request-level fields go in the body, model parameters in `options`.

    Regression: every extra_options key outside the library's namespace landed
    inside `options`, where Ollama discards an unknown name with only a
    server-side warning, so `think`, `raw`, `suffix` or a JSON-schema `format`
    could not be sent at all.
    """

    def _payload(self, extra: dict, use_generate: bool = False) -> dict:
        from unified_ai_client.providers.ollama import OllamaProvider

        provider = OllamaProvider(ProviderConfig())
        seen = {}

        def fake_post(self, endpoint, payload, timeout):
            seen["payload"] = payload
            return _OK_RESPONSE

        with patch.object(OllamaProvider, "_post", fake_post):
            provider.call(AiRequest(
                provider="ollama", model="m", prompt="hi", timeout=30,
                extra_options={**extra, "use_generate": use_generate},
            ))
        return seen["payload"]

    def test_fields_are_split_between_body_and_options(self) -> None:
        payload = self._payload(
            {"raw": True, "suffix": "}", "repeat_penalty": 1.1}, use_generate=True
        )
        self.assertIs(payload["raw"], True)
        self.assertEqual(payload["suffix"], "}")
        self.assertEqual(payload["options"], {"repeat_penalty": 1.1})

    def test_an_explicit_think_level_wins_over_the_tri_state(self) -> None:
        """extra_options is merged last, so "high" beats thinking=True's True."""
        from unified_ai_client.providers.ollama import OllamaProvider

        provider = OllamaProvider(ProviderConfig())
        with patch.object(OllamaProvider, "_post", return_value=_OK_RESPONSE) as post:
            provider.call(AiRequest(
                provider="ollama", model="m", prompt="hi", timeout=30,
                thinking=True, extra_options={"think": "high"},
            ))
        payload = post.call_args.args[1]
        self.assertEqual(payload["think"], "high")
        self.assertNotIn("think", payload["options"])

    def test_a_json_schema_format_replaces_plain_json(self) -> None:
        schema = {"type": "object", "properties": {"a": {"type": "string"}}}
        payload = self._payload({"format": schema})
        self.assertEqual(payload["format"], schema)

    def test_a_completion_only_field_on_chat_is_refused(self) -> None:
        """A dropped `suffix` would be a wrong answer, not a degraded one."""
        from unified_ai_client.exceptions import NonRetryableError

        with self.assertRaises(NonRetryableError) as ctx:
            self._payload({"suffix": "}"})
        self.assertIn("use_generate", str(ctx.exception))

    def test_embed_fields_reach_the_embed_request_only(self) -> None:
        from unified_ai_client.providers.ollama import OllamaProvider

        provider = OllamaProvider(ProviderConfig(
            extra_options={"dimensions": 256, "truncate": False}
        ))
        with patch.object(
            OllamaProvider, "_post", return_value={"embeddings": [[0.1]]}
        ) as post:
            provider.get_embedding("m", "hi")
        payload = post.call_args.args[1]
        self.assertEqual(payload["dimensions"], 256)
        self.assertIs(payload["truncate"], False)

        with patch.object(OllamaProvider, "_post", return_value=_OK_RESPONSE) as post:
            provider.call(AiRequest(provider="ollama", model="m", prompt="hi", timeout=30))
        chat = post.call_args.args[1]
        self.assertNotIn("dimensions", chat)
        self.assertNotIn("dimensions", chat["options"])


# ---------------------------------------------------------------------------
# Google call deadline
# ---------------------------------------------------------------------------

class TestGoogleCallTimeout(unittest.TestCase):
    """The timeout has to end the wait, not just describe it."""

    def test_timeout_returns_without_waiting_for_the_call(self) -> None:
        """Regression: the deadline was reported but never enforced.

        The thread pool ran inside a `with` block, and
        ThreadPoolExecutor.__exit__ calls shutdown(wait=True). TimeoutError was
        raised on schedule but the block would not close until the underlying
        call finished, so a request hanging for ten minutes blocked the caller
        for ten minutes and the number passed as `timeout` measured nothing.
        And since TimeoutError is retryable, with_retry paid that cost four
        times over.
        """
        from unified_ai_client.providers.google import GoogleProvider

        provider = GoogleProvider(ProviderConfig(), api_key="fake-key")
        fake_client = MagicMock()
        fake_client.models.generate_content.side_effect = lambda **kw: time.sleep(5)

        request = AiRequest(
            provider="google", model="gemini-2.5-flash", prompt="hi", timeout=1
        )

        started = time.perf_counter()
        with patch.object(GoogleProvider, "_get_client", return_value=fake_client):
            with self.assertRaises(TimeoutError):
                provider.call(request)
        elapsed = time.perf_counter() - started

        # Generous margin: the point is 1s rather than 5s, not the exact figure.
        self.assertLess(
            elapsed, 3.0,
            f"timeout did not end the wait: returned after {elapsed:.2f}s",
        )


# ---------------------------------------------------------------------------
# Google API version
# ---------------------------------------------------------------------------

class TestGoogleApiVersion(unittest.TestCase):
    """The Developer API client is built on v1beta, whatever the SDK's default.

    Regression: google-genai 3.0 moved the default to v1, where every
    gemini-2.5-flash request is a 400 (thinking, JSON mode, function calling and
    search are not enabled there), while 2.x had v1beta hard-coded. The adapter
    inherited the choice, so the installed SDK version decided whether Gemini
    2.5 worked at all.
    """

    _ENV_KEYS = (
        "GOOGLE_GENAI_API_VERSION", "GOOGLE_GENAI_USE_VERTEXAI", "GOOGLE_GENAI_USE_ENTERPRISE",
    )

    def _clean_env(self, **overrides: str) -> Any:
        env = {k: v for k, v in os.environ.items() if k not in self._ENV_KEYS}
        env.update(overrides)
        return patch.dict(os.environ, env, clear=True)

    @staticmethod
    def _provider() -> Any:
        from unified_ai_client.providers.google import GoogleProvider
        return GoogleProvider(ProviderConfig(), api_key="fake-key")

    def test_the_client_is_built_on_v1beta(self) -> None:
        with self._clean_env(), \
                patch("unified_ai_client.providers.google.genai.Client") as client_cls:
            client_cls.return_value.vertexai = False
            self._provider()._get_client()
        client_cls.assert_called_once()
        self.assertEqual(client_cls.call_args.kwargs["http_options"].api_version, "v1beta")

    def test_the_real_sdk_resolves_v1beta(self) -> None:
        """Against the installed SDK, not a mock: the version it actually sends.

        ``_api_client._http_options`` is private, but it is the only place the
        resolved version can be read, and a mock cannot tell whether the SDK
        honours the option.
        """
        with self._clean_env():
            client = self._provider()._get_client()
        self.assertFalse(client.vertexai)
        self.assertEqual(client._api_client._http_options.api_version, "v1beta")

    def test_an_explicit_environment_version_wins(self) -> None:
        with self._clean_env(GOOGLE_GENAI_API_VERSION="v1"), \
                patch("unified_ai_client.providers.google.genai.Client") as client_cls:
            self._provider()._get_client()
        client_cls.assert_called_once_with(api_key="fake-key")

    def test_vertex_keeps_its_own_version(self) -> None:
        """v1beta does not exist on Vertex, whose default is v1beta1."""
        first, second = MagicMock(vertexai=True), MagicMock(vertexai=True)
        with self._clean_env(), \
                patch("unified_ai_client.providers.google.genai.Client",
                      side_effect=[first, second]) as client_cls:
            client = self._provider()._get_client()
        self.assertIs(client, second)
        first.close.assert_called_once()
        self.assertEqual(client_cls.call_args_list[1].kwargs, {"api_key": "fake-key"})

    def test_the_real_sdk_on_vertex_resolves_v1beta1(self) -> None:
        with self._clean_env(GOOGLE_GENAI_USE_VERTEXAI="true"):
            client = self._provider()._get_client()
        self.assertTrue(client.vertexai)
        self.assertEqual(client._api_client._http_options.api_version, "v1beta1")


# ---------------------------------------------------------------------------
# Google SDK errors and retries
# ---------------------------------------------------------------------------

class TestSettledStatus(unittest.TestCase):
    """The one rule for which statuses are not retried, shared with google."""

    def test_the_rule(self) -> None:
        from unified_ai_client.http import is_settled_status

        for code in (400, 401, 403, 404, 413, 422, 501):
            with self.subTest(code=code):
                self.assertTrue(is_settled_status(code))
        for code in (408, 409, 425, 429, 500, 502, 503, 504):
            with self.subTest(code=code):
                self.assertFalse(is_settled_status(code))


class TestGoogleSettledErrors(ProviderRegistryIsolation):
    """A settled SDK error fails on the first attempt, still as the SDK's type.

    Regression: every ``google.genai`` error was retried, so a 400 no attempt
    could change (the v1 API refusing function calling, a text-only embedding
    model given an image) cost four attempts and the whole backoff.
    """

    @staticmethod
    def _error(cls_name: str, code: int) -> Exception:
        from google.genai import errors

        body = {"error": {"code": code, "message": "nope", "status": "X"}}
        return getattr(errors, cls_name)(code, body)

    def test_a_4xx_becomes_non_retryable_and_stays_a_client_error(self) -> None:
        from google.genai import errors
        from unified_ai_client.exceptions import NonRetryableError
        from unified_ai_client.providers.google import GoogleProvider

        original = self._error("ClientError", 400)
        with self.assertRaises(NonRetryableError) as caught:
            GoogleProvider._with_deadline(lambda: (_ for _ in ()).throw(original), 5)
        self.assertIsInstance(caught.exception, errors.ClientError)
        self.assertEqual(caught.exception.code, 400)
        self.assertEqual(caught.exception.message, "nope")
        self.assertIs(caught.exception.__cause__, original)

    def test_transient_statuses_stay_retryable(self) -> None:
        from unified_ai_client.exceptions import NonRetryableError
        from unified_ai_client.providers.google import GoogleProvider

        for cls_name, code in (("ClientError", 429), ("ServerError", 503)):
            with self.subTest(code=code):
                original = self._error(cls_name, code)
                with self.assertRaises(type(original)) as caught:
                    GoogleProvider._with_deadline(
                        lambda: (_ for _ in ()).throw(original), 5
                    )
                self.assertIs(caught.exception, original)
                self.assertNotIsInstance(caught.exception, NonRetryableError)

    def test_a_501_is_settled_too(self) -> None:
        from google.genai import errors
        from unified_ai_client.exceptions import NonRetryableError
        from unified_ai_client.providers.google import GoogleProvider

        with self.assertRaises(NonRetryableError) as caught:
            GoogleProvider._with_deadline(
                lambda: (_ for _ in ()).throw(self._error("ServerError", 501)), 5
            )
        self.assertIsInstance(caught.exception, errors.ServerError)

    def test_call_ai_gives_up_after_one_attempt(self) -> None:
        from google.genai import errors
        from unified_ai_client import call_ai
        from unified_ai_client.providers.google import GoogleProvider

        fake_client = MagicMock()
        fake_client.models.generate_content.side_effect = self._error("ClientError", 400)
        with patch.object(GoogleProvider, "_get_client", return_value=fake_client):
            with self.assertRaises(errors.ClientError):
                call_ai(provider="google", model="gemini-3.5-flash", prompt="hi",
                        max_retries=3, retry_base_delay=0)
        self.assertEqual(fake_client.models.generate_content.call_count, 1)

    def test_a_settled_upload_error_is_not_wrapped_in_runtime_error(self) -> None:
        from google.genai import errors
        from unified_ai_client.exceptions import NonRetryableError
        from unified_ai_client.providers.google import GoogleProvider

        folder = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, folder, ignore_errors=True)
        path = os.path.join(folder, "a.png")
        Path(path).write_bytes(b"\x89PNG")
        fake_client = MagicMock()
        fake_client.files.upload.side_effect = self._error("ClientError", 400)
        provider = GoogleProvider(ProviderConfig(), api_key="k")
        with patch.object(GoogleProvider, "_get_client", return_value=fake_client):
            with self.assertRaises(NonRetryableError) as caught:
                provider._upload_file(path)
        self.assertIsInstance(caught.exception, errors.ClientError)

        # A transient one keeps the old wrapping, and its retries.
        fake_client.files.upload.side_effect = self._error("ClientError", 429)
        with patch.object(GoogleProvider, "_get_client", return_value=fake_client):
            with self.assertRaises(RuntimeError):
                provider._upload_file(path)


# ---------------------------------------------------------------------------
# Google model generation: thinking form, search beside function tools
# ---------------------------------------------------------------------------

class TestGeminiGeneration(unittest.TestCase):
    """One rule, read from the model name, for what a Gemini generation does."""

    @staticmethod
    def _provider() -> Any:
        from unified_ai_client.providers.google import GoogleProvider
        return GoogleProvider(ProviderConfig(), api_key="k")

    @staticmethod
    def _tool() -> Any:
        from unified_ai_client.models import ToolDefinition
        return ToolDefinition(
            name="lookup", description="Look something up.",
            parameters={"type": "object", "properties": {}},
        )

    def test_the_version_is_read_from_the_name(self) -> None:
        from unified_ai_client.providers.google import GoogleProvider

        cases = {
            "gemini-2.5-flash": (2, 5),
            "models/gemini-3.5-flash": (3, 5),
            "gemini-4-hydrogen": (4, 0),
            "gemini-flash-latest": None,
            "gemini-embedding-2": None,
        }
        for model, expected in cases.items():
            with self.subTest(model=model):
                self.assertEqual(GoogleProvider._gemini_version(model), expected)

    def test_thinking_false_asks_for_the_floor_of_each_line(self) -> None:
        """False is the lowest control a line accepts, never one below it.

        Verified live: MINIMAL is a 400 on 3.1 Pro, 3.7 Flash, 3.8 Flash,
        gemini-flash-latest and gemini-pro-latest, accepted by 3, 3.5 and 3.6
        Flash and every 3.x Flash-Lite; Gemini 2.5 Flash and Flash-Lite take
        a budget of 0. Gemini 4 documents no MINIMAL on any line.
        """
        provider = self._provider()
        levels = {
            "gemini-3-flash-preview": "MINIMAL",
            "gemini-3.5-flash": "MINIMAL",
            "gemini-3.6-flash": "MINIMAL",
            "gemini-3.7-flash": "LOW",
            "gemini-3.8-flash": "LOW",
            "gemini-3.1-flash-lite": "MINIMAL",
            "gemini-3.5-flash-lite": "MINIMAL",
            "gemini-3-pro-preview": "LOW",
            "gemini-3.1-pro-preview": "LOW",
            "gemini-4-hydrogen": "LOW",
            "gemini-flash-latest": "LOW",
            "gemini-flash-lite-latest": "MINIMAL",
            "gemini-pro-latest": "LOW",
        }
        for model, expected in levels.items():
            with self.subTest(model=model):
                self.assertEqual(
                    provider._build_thinking_config(False, model).thinking_level,
                    expected,
                )
        budgets = {"gemini-2.5-flash": 0, "gemini-2.5-flash-lite": 0}
        for model, expected in budgets.items():
            with self.subTest(model=model):
                self.assertEqual(
                    provider._build_thinking_config(False, model).thinking_budget,
                    expected,
                )

    def test_gemini_4_gets_a_thinking_level(self) -> None:
        """Regression: a substring check for 'gemini-3' sent gemini-4 a budget."""
        provider = self._provider()
        self.assertIsNotNone(
            provider._build_thinking_config(True, "gemini-4-hydrogen").thinking_level
        )
        self.assertIsNotNone(
            provider._build_thinking_config(False, "gemini-4-hydrogen").thinking_level
        )
        self.assertEqual(
            provider._build_thinking_config(True, "gemini-2.5-flash").thinking_budget, 24576
        )
        # A name without a version is an alias of a 3.x model and gets a level;
        # a budget of 0 was a 400 on gemini-flash-lite-latest (live).
        self.assertEqual(
            provider._build_thinking_config(True, "gemini-flash-latest").thinking_level, "HIGH"
        )

    def test_search_beside_function_tools_is_refused_before_gemini_3(self) -> None:
        """Gemini 2.5 refuses the pair with or without the server-side
        invocations (verified live on 2.5-flash, -flash-lite and -pro)."""
        from unified_ai_client.exceptions import UnsupportedOperationError

        provider = self._provider()
        for model in ("gemini-2.5-flash", "gemini-2.5-flash-lite"):
            with self.subTest(model=model):
                request = AiRequest(provider="google", model=model, prompt="hi",
                                    tools=[self._tool()], web_search=True)
                with self.assertRaises(UnsupportedOperationError):
                    provider._build_config(request, {})
        for model in ("gemini-3.5-flash", "gemini-flash-latest"):
            with self.subTest(model=model):
                request = AiRequest(provider="google", model=model, prompt="hi",
                                    tools=[self._tool()], web_search=True)
                config = provider._build_config(request, {})
                self.assertIs(config.tool_config.include_server_side_tool_invocations, True)
        # Each one alone is still fine on 2.5.
        for kwargs in ({"tools": [self._tool()]}, {"web_search": True}):
            with self.subTest(**{k: True for k in kwargs}):
                provider._build_config(
                    AiRequest(provider="google", model="gemini-2.5-flash", prompt="hi",
                              **kwargs), {}
                )

    def test_the_refusal_comes_before_any_upload(self) -> None:
        from unified_ai_client.exceptions import UnsupportedOperationError
        from unified_ai_client.providers.google import GoogleProvider

        folder = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, folder, ignore_errors=True)
        path = os.path.join(folder, "a.png")
        Path(path).write_bytes(b"\x89PNG")
        fake_client = MagicMock()
        request = AiRequest(provider="google", model="gemini-2.5-flash", prompt="hi",
                            file_path=path, tools=[self._tool()], web_search=True)
        with patch.object(GoogleProvider, "_get_client", return_value=fake_client):
            with self.assertRaises(UnsupportedOperationError):
                self._provider().call(request)
        fake_client.files.upload.assert_not_called()
        fake_client.models.generate_content.assert_not_called()


# ---------------------------------------------------------------------------
# Google blocked response
# ---------------------------------------------------------------------------

class TestGoogleBlockedResponse(unittest.TestCase):
    """A blocked prompt must not disappear as an unremarkable empty string."""

    def test_a_blocked_prompt_logs_the_reason(self) -> None:
        """Regression: candidates=[] fell into the same except as a genuinely
        malformed response, and the real reason (safety, prohibited content)
        was discarded along with it: the caller got AiResponse(text=""),
        indistinguishable from the model simply saying nothing.
        """
        from unified_ai_client.providers.google import GoogleProvider

        provider = GoogleProvider(ProviderConfig(), api_key="fake-key")
        fake_response = MagicMock()
        fake_response.candidates = []
        fake_response.prompt_feedback.block_reason = "SAFETY"
        fake_response.text = ""
        fake_client = MagicMock()
        fake_client.models.generate_content.return_value = fake_response

        request = AiRequest(
            provider="google", model="gemini-2.5-flash", prompt="hi", timeout=30
        )

        with patch.object(GoogleProvider, "_get_client", return_value=fake_client):
            with self.assertLogs(
                "unified_ai_client.providers.google", level="WARNING"
            ) as cm:
                response = provider.call(request)

        self.assertEqual(response.text, "")
        self.assertTrue(any("SAFETY" in line for line in cm.output))

    def test_no_warning_when_nothing_was_blocked(self) -> None:
        """An ordinary empty candidates list, with no prompt_feedback to
        explain it, must not manufacture a warning out of nothing."""
        from unified_ai_client.providers.google import GoogleProvider

        provider = GoogleProvider(ProviderConfig(), api_key="fake-key")
        fake_response = MagicMock()
        fake_response.candidates = []
        fake_response.prompt_feedback = None
        fake_response.text = ""
        fake_client = MagicMock()
        fake_client.models.generate_content.return_value = fake_response

        request = AiRequest(
            provider="google", model="gemini-2.5-flash", prompt="hi", timeout=30
        )

        with patch.object(GoogleProvider, "_get_client", return_value=fake_client):
            with self.assertNoLogs(
                "unified_ai_client.providers.google", level="WARNING"
            ):
                provider.call(request)


if __name__ == "__main__":
    unittest.main()


# ---------------------------------------------------------------------------
# 12. HTTP error classification
# ---------------------------------------------------------------------------

def _http_error(
    code: int, body: str, url: str = "http://example.test/v1/chat/completions"
) -> urllib.error.HTTPError:
    """Build the HTTPError urllib would raise for an error response.

    The body is handed over as a stream, exactly as urllib does, so the
    transport has to read it to see anything: a test that pre-decoded it would
    not prove that the read happens at all.
    """
    return urllib.error.HTTPError(
        url, code, "Reason From Status Line", {}, io.BytesIO(body.encode("utf-8"))
    )


class TestHttpErrorClassification(ProviderRegistryIsolation):
    """A 4xx must fail once, with the provider's own message attached.

    Before this, every urllib adapter let urllib.error.HTTPError propagate
    untouched: the response body, which is where an API says what it actually
    rejected, was never read, and a deterministic 401 spent the whole retry
    budget arriving at the same answer.
    """

    # One entry per urllib-backed adapter, with the error shape that API really
    # returns. Driving all three off the shared transport is the point of the
    # refactor, so the same expectations have to hold for each.
    _ADAPTERS = (
        (
            "openai",
            '{"error": {"message": "Unrecognized request argument", "type": "invalid_request_error"}}',
            "Unrecognized request argument",
        ),
        (
            "anthropic",
            '{"type": "error", "error": {"type": "authentication_error", "message": "invalid x-api-key"}}',
            "invalid x-api-key",
        ),
        (
            "ollama",
            '{"error": "model \'nope\' not found"}',
            "model 'nope' not found",
        ),
    )

    def _send(self, name: str):
        """Fire one request at the named adapter, whatever its _post looks like.

        Anthropic's _post takes no endpoint and ollama's takes no credentials,
        so the call shape differs per adapter even though the transport beneath
        them is now shared.
        """
        cls = _provider_class_by_name(name)
        if name == "ollama":
            return cls(ProviderConfig())._post("/api/chat", {"model": "m"}, 10)
        if name == "anthropic":
            return cls(ProviderConfig(), api_key="k")._post({"model": "m"}, 10)
        return cls(ProviderConfig(), api_key="k")._post(
            "/v1/chat/completions", {"model": "m"}, 10
        )

    def test_a_4xx_carries_the_providers_own_message(self) -> None:
        from unified_ai_client.exceptions import NonRetryableHttpError

        for name, body, expected in self._ADAPTERS:
            with self.subTest(provider=name):
                with patch(
                    "urllib.request.urlopen", side_effect=_http_error(401, body)
                ):
                    with self.assertRaises(NonRetryableHttpError) as ctx:
                        self._send(name)
                self.assertIn(expected, str(ctx.exception))
                self.assertEqual(ctx.exception.code, 401)
                self.assertEqual(ctx.exception.detail, expected)
                self.assertIn(expected, ctx.exception.body)

    def test_existing_httperror_handlers_still_catch_it(self) -> None:
        """The compatibility half of the exception design.

        Consumers written against this library catch urllib.error.HTTPError
        today. Raising a type outside that hierarchy would silently stop their
        handlers from running, which is the failure this inheritance prevents.
        """
        with patch(
            "urllib.request.urlopen",
            side_effect=_http_error(404, '{"error": {"message": "no such model"}}'),
        ):
            with self.assertRaises(urllib.error.HTTPError) as ctx:
                self._send("openai")
        self.assertEqual(ctx.exception.code, 404)

    def test_the_line_between_retryable_and_not(self) -> None:
        """408, 409, 425 and 429 are the 4xx a later attempt can still win.

        501 is the one settled 5xx: Ollama answers it for media sent to an
        embedding model without the encoder, and retrying it cost the whole
        backoff budget to get the same answer.
        """
        from unified_ai_client.exceptions import NonRetryableError, ProviderHttpError

        cases = {
            400: False, 401: False, 403: False, 404: False, 422: False,
            408: True, 409: True, 425: True, 429: True,
            500: True, 502: True, 503: True, 501: False,
        }
        for code, retryable in cases.items():
            with self.subTest(status=code):
                with patch(
                    "urllib.request.urlopen",
                    side_effect=_http_error(code, '{"error": {"message": "x"}}'),
                ):
                    with self.assertRaises(ProviderHttpError) as ctx:
                        self._send("openai")
                self.assertEqual(
                    isinstance(ctx.exception, NonRetryableError),
                    not retryable,
                    f"status {code} landed on the wrong side of the line",
                )

    def test_a_connection_failure_stays_retryable(self) -> None:
        """A local server still starting up must not become a hard failure."""
        from unified_ai_client.exceptions import NonRetryableError

        with patch(
            "urllib.request.urlopen",
            side_effect=urllib.error.URLError("connection refused"),
        ):
            with self.assertRaises(urllib.error.URLError) as ctx:
                self._send("ollama")
        self.assertNotIsInstance(ctx.exception, NonRetryableError)

    def test_a_4xx_does_not_spend_the_retry_budget(self) -> None:
        """The measurable half of the fix, end to end through call_ai().

        A rejected credential used to cost max_retries+1 attempts and the whole
        exponential backoff before surfacing an error that had been settled by
        the first response.
        """
        from unified_ai_client.client import call_ai
        from unified_ai_client.exceptions import NonRetryableHttpError

        attempts = []

        def fake_urlopen(req, timeout=None):
            attempts.append(req.full_url)
            raise _http_error(
                401, '{"error": {"message": "Invalid API Key"}}', url=req.full_url
            )

        with patch.dict(os.environ, {"GROQ_API_KEY": "fake"}, clear=False):
            with patch("urllib.request.urlopen", side_effect=fake_urlopen):
                with self.assertRaises(NonRetryableHttpError) as ctx:
                    call_ai(
                        "groq",
                        "llama-3.3-70b",
                        "hi",
                        max_retries=3,
                        retry_base_delay=0.01,
                    )

        self.assertEqual(len(attempts), 1, "a deterministic 401 was retried anyway")
        self.assertIn("Invalid API Key", str(ctx.exception))


class TestMultipartAndDelete(unittest.TestCase):
    """The two transports the Files API needs, on the same error rules."""

    @staticmethod
    def _response(body: bytes) -> MagicMock:
        resp = MagicMock()
        resp.read.return_value = body
        resp.__enter__.return_value = resp
        return resp

    def test_multipart_body_carries_one_file_part(self) -> None:
        from unified_ai_client.http import post_multipart

        sent = []

        def fake_urlopen(req, timeout=None):
            sent.append(req)
            return self._response(b'{"id": "file_1"}')

        with patch("urllib.request.urlopen", side_effect=fake_urlopen):
            result = post_multipart(
                "http://example.test/v1/files", "file", 'a"b.png', b"\x89PNG",
                "image/png", 10, {"x-api-key": "k"},
            )

        self.assertEqual(result, {"id": "file_1"})
        req = sent[0]
        content_type = req.get_header("Content-type")
        self.assertTrue(content_type.startswith("multipart/form-data; boundary="))
        boundary = content_type.split("boundary=", 1)[1]
        body = req.data
        self.assertTrue(body.startswith(f"--{boundary}\r\n".encode()))
        self.assertTrue(body.endswith(f"\r\n--{boundary}--\r\n".encode()))
        self.assertIn(b'name="file"; filename="a_b.png"', body)
        self.assertIn(b"Content-Type: image/png\r\n\r\n\x89PNG\r\n", body)
        self.assertEqual(req.get_header("X-api-key"), "k")

    def test_both_classify_errors_like_post_json(self) -> None:
        from unified_ai_client.exceptions import NonRetryableHttpError, ProviderHttpError
        from unified_ai_client.http import delete, post_multipart

        calls = (
            lambda: post_multipart("http://example.test/v1/files", "file", "a.png",
                                   b"x", "image/png", 10),
            lambda: delete("http://example.test/v1/files/file_1", 10),
        )
        for send in calls:
            with patch("urllib.request.urlopen",
                       side_effect=_http_error(413, '{"error": {"message": "too big"}}')):
                with self.assertRaises(NonRetryableHttpError) as ctx:
                    send()
            self.assertIn("too big", str(ctx.exception))
            with patch("urllib.request.urlopen",
                       side_effect=_http_error(503, '{"error": {"message": "busy"}}')):
                with self.assertRaises(ProviderHttpError) as ctx:
                    send()
            self.assertNotIsInstance(ctx.exception, NonRetryableHttpError)

    def test_delete_sends_the_delete_method(self) -> None:
        from unified_ai_client.http import delete

        sent = []

        def fake_urlopen(req, timeout=None):
            sent.append(req)
            return self._response(b"{}")

        with patch("urllib.request.urlopen", side_effect=fake_urlopen):
            delete("http://example.test/v1/files/file_1", 10)
        self.assertEqual(sent[0].get_method(), "DELETE")


class TestHttpErrorDetailExtraction(unittest.TestCase):
    """The body shapes the three APIs use, plus the ones they do not."""

    def test_every_shape_the_providers_actually_send(self) -> None:
        from unified_ai_client.http import _extract_detail

        cases = (
            # OpenAI-compatible: error is an object carrying a message.
            ('{"error": {"message": "bad request", "type": "invalid"}}', "bad request"),
            # Anthropic: same shape, inside a typed envelope.
            ('{"type": "error", "error": {"type": "x", "message": "overloaded"}}', "overloaded"),
            # Ollama: error is a bare string.
            ('{"error": "model not found"}', "model not found"),
            # An object with only a type still says more than the status line.
            ('{"error": {"type": "rate_limit_error"}}', "rate_limit_error"),
            # Some gateways put the message at the top level.
            ('{"message": "upstream timeout"}', "upstream timeout"),
        )
        for body, expected in cases:
            with self.subTest(body=body):
                self.assertEqual(_extract_detail(body), expected)

    def test_a_body_that_is_not_json_degrades_to_its_text(self) -> None:
        """A proxy answering with HTML must not turn into a parsing error.

        Replacing the HTTP failure with a JSONDecodeError would hide the status
        the caller needs, which is the same swallow-and-substitute pattern the
        file layer was fixed for.
        """
        from unified_ai_client.http import _extract_detail

        self.assertEqual(
            _extract_detail("<html>502 Bad Gateway</html>"),
            "<html>502 Bad Gateway</html>",
        )
        self.assertEqual(_extract_detail("   "), "")
        self.assertEqual(_extract_detail(""), "")

    def test_a_huge_body_is_truncated(self) -> None:
        """An error page belongs in the log, not inside an exception message."""
        from unified_ai_client.http import _MAX_DETAIL_CHARS, _extract_detail

        detail = _extract_detail("x" * 5000)
        self.assertTrue(detail.endswith("..."))
        self.assertLessEqual(len(detail), _MAX_DETAIL_CHARS + 3)


# ---------------------------------------------------------------------------
# 13. The extra_options namespace
# ---------------------------------------------------------------------------

def _capture_http_payload(name: str, config: ProviderConfig, **request_kwargs) -> dict:
    """Run one call against an http-backed adapter and return the payload sent.

    Anthropic's _post takes no endpoint and ollama's needs no credentials, so
    the interception differs slightly per adapter even though the transport
    beneath them is shared.
    """
    cls = _provider_class_by_name(name)
    provider = cls(config) if name == "ollama" else cls(config, api_key="k")
    captured: dict = {}

    def fake_post(*args):
        # (endpoint, payload, timeout) everywhere except anthropic: (payload, timeout)
        captured.update(args[0] if name == "anthropic" else args[1])
        return {
            "choices": [{"message": {"content": "ok"}}],
            "usage": {},
            "message": {"content": "ok"},
            "eval_count": 1,
            "prompt_eval_count": 1,
            "content": [{"type": "text", "text": "ok"}],
        }

    fields = {"provider": name, "model": "m", "prompt": "hi", "timeout": 10}
    fields.update(request_kwargs)
    request = AiRequest(**fields)
    with patch.object(provider, "_post", side_effect=fake_post):
        if name == "anthropic":
            # Attachments are uploaded through the Files API before the post.
            with patch.object(provider, "_upload_file", side_effect=_fake_upload):
                provider.call(request)
        else:
            provider.call(request)
    return captured


def _fake_upload(path: str, timeout: int | None = None) -> str:
    """Stand-in for AnthropicProvider._upload_file: an id derived from the name."""
    return f"file_{os.path.basename(path)}"


def _ollama_options(config: ProviderConfig, **request_kwargs) -> dict:
    """The Ollama model `options` block, which is where its keys land."""
    return _capture_http_payload("ollama", config, **request_kwargs)["options"]


class TestLibraryOptionNamespace(ProviderRegistryIsolation):
    """extra_options carries two kinds of key, and only one may reach the wire.

    The library owns the meaning of the keys in `_LIBRARY_OPTION_KEYS`; each
    adapter consumes the ones it owns and must drop the rest. Everything else
    is provider-specific and passes through verbatim. Until 0.5.5 only Ollama
    enforced any of this, so `context_size` -- which config.json.example
    shipped for lmstudio and llamacpp -- travelled straight into the body of
    /v1/chat/completions, and Google's `disable_safety` landed in Ollama's
    model options.
    """

    # The specification, written out rather than derived, on the model of
    # TestFileSupportMatrix._SUPPORT: it mirrors the table in
    # docs/configuration.md and fails when code and document drift apart.
    _NAMESPACE = frozenset({
        "url", "timeout", "sleep_time",
        "temperature", "max_tokens", "max_output_tokens", "top_k", "top_p",
        "context_size", "use_generate", "keep_alive",
        "disable_safety", "upload_poll_timeout",
        "task_type", "output_dimensionality",
    })

    def test_the_namespace_matches_its_specification(self) -> None:
        from unified_ai_client.providers.base import BaseProvider

        self.assertEqual(
            BaseProvider._LIBRARY_OPTION_KEYS,
            self._NAMESPACE,
            "the library option namespace changed without updating this table "
            "or the one in docs/configuration.md",
        )

    def test_every_key_is_owned_by_some_adapter(self) -> None:
        """A key nobody consumes is silently dropped everywhere: dead weight."""
        from unified_ai_client.providers.base import BaseProvider

        infrastructure = {"url", "timeout", "sleep_time"}
        consumed: set[str] = set()
        for name in _PROVIDER_CLASSES:
            consumed |= set(_provider_class_by_name(name)._CONSUMED_OPTION_KEYS)

        self.assertEqual(
            BaseProvider._LIBRARY_OPTION_KEYS - infrastructure - consumed,
            set(),
            "these keys are in the namespace but no adapter reads them",
        )

    def test_no_adapter_claims_a_key_outside_the_namespace(self) -> None:
        from unified_ai_client.providers.base import BaseProvider

        for name in _PROVIDER_CLASSES:
            with self.subTest(provider=name):
                cls = _provider_class_by_name(name)
                self.assertEqual(
                    set(cls._CONSUMED_OPTION_KEYS) - BaseProvider._LIBRARY_OPTION_KEYS,
                    set(),
                    "an adapter declares a key the library does not own",
                )

    def test_a_key_owned_elsewhere_never_reaches_an_http_body(self) -> None:
        """The bug this batch closes, measured on every http adapter."""
        # Exactly what config.json.example shipped, plus a control key only
        # Ollama has ever read.
        config = ProviderConfig(
            extra_options={"context_size": 0, "use_generate": False, "url": "x"}
        )
        for name in ("openai", "groq", "lmstudio", "llamacpp", "anthropic"):
            with self.subTest(provider=name):
                payload = _capture_http_payload(name, config)
                for leaked in ("context_size", "use_generate", "url"):
                    self.assertNotIn(leaked, payload)

    def test_googles_keys_do_not_reach_ollamas_model_options(self) -> None:
        """The same leak in the other direction, which Ollama also had."""
        options = _ollama_options(
            ProviderConfig(extra_options={"disable_safety": True, "task_type": "x"})
        )
        self.assertNotIn("disable_safety", options)
        self.assertNotIn("task_type", options)

    def test_provider_specific_options_still_pass_through(self) -> None:
        """The half that protects against fixing this too greedily.

        `visual_token_budget` reaching Gemma 4 without the library knowing it
        exists is the stated point of extra_options, so a filter that also
        caught unknown keys would be a worse bug than the one it replaced.
        """
        config = ProviderConfig(
            extra_options={"visual_token_budget": 1120, "repeat_penalty": 1.2}
        )
        options = _ollama_options(config)
        self.assertEqual(options["visual_token_budget"], 1120)
        self.assertEqual(options["repeat_penalty"], 1.2)

        for name in ("openai", "anthropic"):
            with self.subTest(provider=name):
                payload = _capture_http_payload(name, config)
                self.assertEqual(payload["visual_token_budget"], 1120)

    def test_a_dropped_key_is_logged_rather_than_lost_silently(self) -> None:
        config = ProviderConfig(extra_options={"context_size": 0, "disable_safety": True})
        for name in ("openai", "anthropic", "ollama"):
            with self.subTest(provider=name), \
                    self.assertLogs("unified_ai_client.providers.base", "DEBUG") as logs:
                _capture_http_payload(name, config)
            output = "\n".join(logs.output)
            self.assertIn("disable_safety", output)
            if name != "ollama":
                self.assertIn("context_size", output)

    def test_an_ollama_field_of_another_endpoint_is_logged(self) -> None:
        with self.assertLogs("unified_ai_client.providers.base", "DEBUG") as logs:
            payload = _capture_http_payload(
                "ollama", ProviderConfig(), extra_options={"dimensions": 64}
            )
        self.assertNotIn("dimensions", payload)
        self.assertIn("dimensions", "\n".join(logs.output))

    def test_google_warns_about_a_key_it_cannot_forward(self) -> None:
        """Google has no passthrough, so a provider-specific key does nothing."""
        from unified_ai_client.providers.google import GoogleProvider

        provider = GoogleProvider(
            ProviderConfig(extra_options={"visual_token_budget": 1120, "seed": 7}),
            api_key="fake-key",
        )
        fake_response = MagicMock()
        fake_response.candidates = []
        fake_response.prompt_feedback = None
        fake_client = MagicMock()
        fake_client.models.generate_content.return_value = fake_response
        request = AiRequest(provider="google", model="gemini-2.5-flash", prompt="hi", timeout=30)

        with patch.object(GoogleProvider, "_get_client", return_value=fake_client), \
                self.assertLogs("unified_ai_client.providers.base", "WARNING") as logs:
            provider.call(request)

        output = "\n".join(logs.output)
        self.assertIn("visual_token_budget", output)
        self.assertNotIn("seed", output)

    def test_the_call_time_escape_hatch_still_wins(self) -> None:
        """0.5.3's precedence must survive the consolidation."""
        options = _ollama_options(
            ProviderConfig(extra_options={"top_k": 999}),
            extra_options={"top_k": 5},
        )
        self.assertEqual(options["top_k"], 5)


class TestTemperatureResolution(ProviderRegistryIsolation):
    """temperature resolves like its sibling levers, or it resolves wrongly.

    It was the one common lever still defaulting to a value rather than None,
    so "not given" was indistinguishable from "given 0.7" and a temperature
    registered through configure_provider() was overwritten on every call
    while top_k, sitting beside it, survived.
    """

    def test_a_configured_temperature_reaches_the_payload(self) -> None:
        config = ProviderConfig(extra_options={"temperature": 0.1})
        for name in ("openai", "anthropic"):
            with self.subTest(provider=name):
                self.assertEqual(
                    _capture_http_payload(name, config)["temperature"], 0.1
                )
        self.assertEqual(_ollama_options(config)["temperature"], 0.1)

    def test_an_explicit_temperature_beats_the_configured_one(self) -> None:
        config = ProviderConfig(extra_options={"temperature": 0.1})
        for name in ("openai", "anthropic"):
            with self.subTest(provider=name):
                payload = _capture_http_payload(name, config, temperature=0.9)
                self.assertEqual(payload["temperature"], 0.9)
        self.assertEqual(_ollama_options(config, temperature=0.9)["temperature"], 0.9)

    def test_configuring_nothing_sends_no_temperature(self) -> None:
        """The provider's own default applies, not one this library invents.

        0.7 used to be sent on every call that set nothing. Beyond overriding a
        local server's preset, the newer reasoning models reject any explicit
        temperature, so the invented value turned a plain call into a 400.
        """
        config = ProviderConfig()
        for name in ("openai", "anthropic"):
            with self.subTest(provider=name):
                self.assertNotIn("temperature", _capture_http_payload(name, config))
        self.assertNotIn("temperature", _ollama_options(config))

    def _script_payload(self, config: ProviderConfig, **request_kwargs) -> dict:
        from unified_ai_client.providers.script import ScriptProvider

        provider = ScriptProvider(config)
        request = AiRequest(
            provider="script", model="s.py", prompt="hi", timeout=10, **request_kwargs
        )
        captured: dict = {}

        def fake_run(cmd, payload, timeout):
            captured.update(payload)
            return {"text": "ok"}

        with patch(
            "unified_ai_client.providers.script._run_script", side_effect=fake_run
        ):
            provider.call(request)
        return captured

    def test_the_script_protocol_receives_null_when_nothing_is_set(self) -> None:
        """docs/script-protocol.md: null means "use your own default".

        temperature joined top_k and top_p as a nullable field when the library
        stopped inventing a value for it. The field is still always present.
        """
        captured = self._script_payload(ProviderConfig())
        for key in ("temperature", "top_k", "top_p", "max_tokens"):
            with self.subTest(field=key):
                self.assertIn(key, captured)
                self.assertIsNone(captured[key])

    def test_the_script_receives_what_was_configured(self) -> None:
        """Regression: configure_provider("script", ...) never reached the script.

        The payload carried only the call-time extra_options, so both the
        configured sampling levers and any script-specific setting were lost.
        """
        config = ProviderConfig(extra_options={"temperature": 0.1, "flavour": "x"})
        captured = self._script_payload(config, extra_options={"extra": 1})
        self.assertEqual(captured["temperature"], 0.1)
        self.assertEqual(captured["extra_options"]["flavour"], "x")
        self.assertEqual(captured["extra_options"]["extra"], 1)
        # An explicit argument still beats the configured value.
        self.assertEqual(
            self._script_payload(config, temperature=0.9)["temperature"], 0.9
        )


# ---------------------------------------------------------------------------
# 14. Invariants shared by every adapter
# ---------------------------------------------------------------------------

class TestToolResultsDoNotReappendThePrompt(ProviderRegistryIsolation):
    """With tool_results present the prompt is already in messages.

    This invariant entered ollama, anthropic and openai_compat in one commit
    and reached google only later, so for a while tool calling on Google
    duplicated the user turn. Nothing asserted it across all four until now:
    the per-adapter tests each check their own, which is exactly the shape of
    coverage that let the fourth drift.
    """

    _PROMPT = "SENTINEL-PROMPT-NOT-TO-BE-REAPPENDED"

    def _tool_results(self):
        from unified_ai_client.models import ToolResult
        return [ToolResult(call_id="1", name="f", content="done")]

    def _history(self):
        return [{"role": "user", "content": self._PROMPT}]

    def test_http_adapters_send_the_prompt_exactly_once(self) -> None:
        for name in ("openai", "anthropic", "ollama"):
            with self.subTest(provider=name):
                payload = _capture_http_payload(
                    name,
                    ProviderConfig(),
                    prompt=self._PROMPT,
                    messages=self._history(),
                    tool_results=self._tool_results(),
                )
                occurrences = sum(
                    1 for m in payload["messages"]
                    if self._PROMPT in str(m.get("content", ""))
                )
                self.assertEqual(
                    occurrences, 1,
                    "the prompt was re-appended on top of the history",
                )

    def test_google_sends_the_prompt_exactly_once(self) -> None:
        from unified_ai_client.providers.google import GoogleProvider

        provider = GoogleProvider(ProviderConfig(), api_key="fake-key")
        fake_response = MagicMock()
        fake_response.candidates = []
        fake_response.prompt_feedback = None
        fake_response.text = "ok"
        fake_client = MagicMock()
        fake_client.models.generate_content.return_value = fake_response

        request = AiRequest(
            provider="google", model="gemini-2.5-flash", prompt=self._PROMPT,
            messages=self._history(), tool_results=self._tool_results(), timeout=30,
        )
        with patch.object(GoogleProvider, "_get_client", return_value=fake_client):
            provider.call(request)

        contents = fake_client.models.generate_content.call_args.kwargs["contents"]
        self.assertEqual(str(contents).count(self._PROMPT), 1)


class TestToolHistoryAcrossTurns(ProviderRegistryIsolation):
    """A tool loop of any length, built from the canonical history shape.

    Until this shape existed only the two-turn exchange worked, and only on
    some adapters: anthropic and google passed a `role: "tool"` entry through
    unconverted, openai_compat sent `arguments` as an object where the API
    wants a JSON string, and nothing carried the signed thinking blocks or
    thought signatures that Claude and Gemini 3 require back on a tool loop.
    """

    _HISTORY = [
        {"role": "user", "content": "Weather and time in Rome?"},
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": "call_1", "name": "get_weather", "arguments": {"city": "Rome"}},
        ]},
        {"role": "tool", "tool_call_id": "call_1", "name": "get_weather", "content": "22C"},
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": "call_2", "name": "get_time", "arguments": {"tz": "CET"}},
        ]},
        {"role": "tool", "tool_call_id": "call_2", "name": "get_time", "content": "14:00"},
    ]

    def _payload(self, name: str, history: list, **kwargs) -> dict:
        kwargs.setdefault("prompt", "")
        return _capture_http_payload(name, ProviderConfig(), messages=history, **kwargs)

    def _google_contents(self, history: list, response: Any = None, **kwargs) -> list:
        from unified_ai_client.providers.google import GoogleProvider

        provider = GoogleProvider(ProviderConfig(), api_key="fake-key")
        if response is None:
            response = MagicMock()
            response.candidates = []
            response.prompt_feedback = None
            response.text = "ok"
        fake_client = MagicMock()
        fake_client.models.generate_content.return_value = response
        kwargs.setdefault("prompt", "")
        request = AiRequest(
            provider="google", model="gemini-3-flash", messages=history, timeout=30,
            **kwargs,
        )
        with patch.object(GoogleProvider, "_get_client", return_value=fake_client):
            result = provider.call(request)
        self._google_result = result
        return fake_client.models.generate_content.call_args.kwargs["contents"]

    def test_to_message_is_the_canonical_tool_entry(self) -> None:
        from unified_ai_client.models import ToolResult

        self.assertEqual(
            ToolResult(call_id="c", name="f", content="done").to_message(),
            {"role": "tool", "tool_call_id": "c", "name": "f", "content": "done"},
        )

    def test_openai_compat_sends_string_arguments_and_linked_results(self) -> None:
        messages = self._payload("openai", self._HISTORY)["messages"]

        self.assertEqual([m["role"] for m in messages],
                         ["user", "assistant", "tool", "assistant", "tool"])
        call = messages[1]["tool_calls"][0]
        self.assertEqual(call["id"], "call_1")
        self.assertEqual(json.loads(call["function"]["arguments"]), {"city": "Rome"})
        self.assertIsInstance(call["function"]["arguments"], str)
        self.assertEqual(messages[4]["tool_call_id"], "call_2")

    def test_anthropic_turns_tool_entries_into_tool_result_blocks(self) -> None:
        messages = self._payload("anthropic", self._HISTORY)["messages"]

        self.assertEqual([m["role"] for m in messages],
                         ["user", "assistant", "user", "assistant", "user"])
        self.assertEqual(messages[1]["content"][-1]["id"], "call_1")
        self.assertEqual(messages[1]["content"][-1]["input"], {"city": "Rome"})
        self.assertEqual(
            messages[4]["content"],
            [{"type": "tool_result", "tool_use_id": "call_2", "content": "14:00"}],
        )

    def test_anthropic_merges_parallel_results_and_a_following_prompt(self) -> None:
        history = [
            {"role": "user", "content": "Both, please."},
            {"role": "assistant", "content": "", "tool_calls": [
                {"id": "a", "name": "f", "arguments": {}},
                {"id": "b", "name": "g", "arguments": {}},
            ]},
            {"role": "tool", "tool_call_id": "a", "name": "f", "content": "1"},
            {"role": "tool", "tool_call_id": "b", "name": "g", "content": "2"},
        ]
        messages = self._payload("anthropic", history, prompt="And now?")["messages"]

        self.assertEqual([m["role"] for m in messages], ["user", "assistant", "user"])
        self.assertEqual(
            [block["type"] for block in messages[2]["content"]],
            ["tool_result", "tool_result", "text"],
        )

    def test_anthropic_refuses_a_tool_entry_without_its_call_id(self) -> None:
        from unified_ai_client.exceptions import NonRetryableError

        with self.assertRaises(NonRetryableError):
            self._payload("anthropic", [{"role": "tool", "content": "x"}])

    def test_ollama_names_each_tool_result(self) -> None:
        messages = self._payload("ollama", self._HISTORY)["messages"]

        self.assertEqual(messages[1]["tool_calls"][0]["function"],
                         {"name": "get_weather", "arguments": {"city": "Rome"}})
        self.assertEqual(messages[2]["tool_name"], "get_weather")
        self.assertEqual(messages[2]["tool_call_id"], "call_1")
        self.assertEqual(messages[-1]["role"], "tool")

    def test_google_turns_tool_entries_into_function_responses(self) -> None:
        history = [dict(m) for m in self._HISTORY]
        del history[4]["name"]  # resolved through tool_call_id instead
        contents = self._google_contents(history)

        self.assertEqual([c.role for c in contents],
                         ["user", "model", "user", "model", "user"])
        self.assertEqual(contents[2].parts[0].function_response.name, "get_weather")
        self.assertEqual(contents[4].parts[0].function_response.name, "get_time")

    def test_google_refuses_a_tool_entry_it_cannot_name(self) -> None:
        from unified_ai_client.exceptions import NonRetryableError

        with self.assertRaises(NonRetryableError):
            self._google_contents([{"role": "tool", "tool_call_id": "nope", "content": "x"}])

    def test_a_continuation_with_nothing_to_say_adds_no_user_turn(self) -> None:
        for name in ("openai", "ollama"):
            with self.subTest(provider=name):
                messages = self._payload(name, self._HISTORY)["messages"]
                self.assertEqual(messages[-1]["role"], "tool")
        last = self._payload("anthropic", self._HISTORY)["messages"][-1]
        self.assertEqual([b["type"] for b in last["content"]], ["tool_result"])
        self.assertEqual(self._google_contents(self._HISTORY)[-1].parts[0].text, None)

    def test_anthropic_replays_its_own_signed_thinking_blocks(self) -> None:
        from unified_ai_client.providers.anthropic import AnthropicProvider

        native = [
            {"type": "thinking", "thinking": "plan", "signature": "SIG"},
            {"type": "tool_use", "id": "toolu_1", "name": "f", "input": {"x": 1}},
        ]
        provider = AnthropicProvider(ProviderConfig(), api_key="k")
        with patch.object(provider, "_post", return_value={
            "content": native, "stop_reason": "tool_use", "usage": {},
        }):
            first = provider.call(AiRequest(
                provider="anthropic", model="claude-sonnet-5-5", prompt="go", timeout=10,
            ))

        self.assertEqual(first.message["tool_calls"],
                         [{"id": "toolu_1", "name": "f", "arguments": {"x": 1}}])
        json.dumps(first.message)  # a consumer must be able to persist it

        history = [{"role": "user", "content": "go"}, first.message,
                   {"role": "tool", "tool_call_id": "toolu_1", "name": "f", "content": "ok"}]
        messages = self._payload("anthropic", history)["messages"]
        self.assertEqual(messages[1], {"role": "assistant", "content": native})

    def test_state_from_another_provider_is_ignored(self) -> None:
        message = {
            "role": "assistant", "content": "",
            "tool_calls": [{"id": "toolu_1", "name": "f", "arguments": {"x": 1}}],
            "provider_state": {"provider": "anthropic", "data": [{"type": "thinking"}]},
        }
        messages = self._payload("openai", [{"role": "user", "content": "go"}, message,
                                            {"role": "tool", "tool_call_id": "toolu_1",
                                             "content": "ok"}])["messages"]
        self.assertEqual(messages[1]["tool_calls"][0]["function"]["name"], "f")
        self.assertNotIn("provider_state", messages[1])

    def test_openai_compat_replays_its_reply_verbatim(self) -> None:
        from unified_ai_client.providers.openai import OpenAiProvider

        reply = {
            "role": "assistant", "content": None, "refusal": None,
            "tool_calls": [{"id": "call_9", "type": "function",
                            "function": {"name": "f", "arguments": "{\"x\": 1}"}}],
        }
        provider = OpenAiProvider(ProviderConfig(), api_key="k")
        with patch.object(provider, "_post", return_value={
            "choices": [{"message": reply}], "usage": {},
        }):
            first = provider.call(AiRequest(provider="openai", model="m", prompt="go", timeout=10))

        messages = self._payload("openai", [{"role": "user", "content": "go"}, first.message])[
            "messages"]
        self.assertEqual(messages[1], {k: reply[k] for k in ("role", "content", "tool_calls")})

    def test_google_replays_thought_signatures(self) -> None:
        from google.genai import types

        response = MagicMock()
        response.usage_metadata = None
        candidate = MagicMock()
        candidate.content = types.Content(role="model", parts=[types.Part(
            function_call=types.FunctionCall(name="f", args={"x": 1}),
            thought_signature=b"\xffsig",
        )])
        response.candidates = [candidate]
        self._google_contents([], response=response, prompt="go")
        first = self._google_result
        json.dumps(first.message)

        history = [{"role": "user", "content": "go"}, first.message,
                   {"role": "tool", "tool_call_id": first.tool_calls[0].id, "content": "ok"}]
        contents = self._google_contents(history)
        self.assertEqual(contents[1].parts[0].thought_signature, b"\xffsig")
        self.assertEqual(contents[2].parts[0].function_response.name, "f")


class TestLogprobsSupportMatrix(unittest.TestCase):
    """Which providers honour logprobs, against an explicit table.

    The sources: Ollama and Google probed live (Google's Developer API answers
    "Logprobs is not enabled for this model" on every current Gemini), OpenAI,
    Mistral and llama-server from their documentation or source, and Groq,
    Cohere and xAI documented as unsupported (xAI ignores the field silently
    from grok-4.20 on, which is worse than a refusal).
    """

    _SUPPORTS_LOGPROBS = {
        "ollama": True, "openai": True, "mistral": True, "llamacpp": True, "script": True,
        "google": False, "anthropic": False, "groq": False, "cohere": False,
        "xai": False, "lmstudio": False, "meta": False,
    }

    def test_table_covers_every_registered_provider(self) -> None:
        self.assertEqual(set(self._SUPPORTS_LOGPROBS), set(_PROVIDER_CLASSES))

    def test_declared_support_matches_the_table(self) -> None:
        for name, expected in self._SUPPORTS_LOGPROBS.items():
            with self.subTest(provider=name):
                self.assertIs(_provider_class_by_name(name).SUPPORTS_LOGPROBS, expected)


class TestLogprobs(ProviderRegistryIsolation):
    """call_ai(logprobs=...) on the wire and back, per adapter."""

    _OPENAI_REPLY = {
        "choices": [{
            "message": {"content": "Hi"},
            "logprobs": {"content": [{
                "token": "Hi", "logprob": -0.1, "bytes": [72, 105],
                "top_logprobs": [{"token": "Hi", "logprob": -0.1},
                                 {"token": "Hello", "logprob": -2.4}],
            }]},
        }],
        "usage": {},
    }

    def _call(self, name: str, reply: dict, **request_kwargs):
        cls = _provider_class_by_name(name)
        provider = cls(ProviderConfig()) if name == "ollama" else cls(
            ProviderConfig(), api_key="k"
        )
        captured: dict = {}

        def fake_post(*args):
            captured.update(args[1])
            return reply

        fields = {"provider": name, "model": "m", "prompt": "hi", "timeout": 10}
        fields.update(request_kwargs)
        with patch.object(provider, "_post", side_effect=fake_post):
            response = provider.call(AiRequest(**fields))
        return captured, response

    def test_nothing_is_sent_or_returned_by_default(self) -> None:
        payload, response = self._call("openai", self._OPENAI_REPLY)
        self.assertNotIn("logprobs", payload)
        self.assertNotIn("top_logprobs", payload)
        self.assertIsNone(response.logprobs)

    def test_openai_compat_sends_an_explicit_top_logprobs(self) -> None:
        """llama-server defaults a missing top_logprobs to 20, so 0 is sent."""
        for name in ("openai", "mistral", "llamacpp"):
            for value in (0, 5):
                with self.subTest(provider=name, logprobs=value):
                    payload, _ = self._call(name, self._OPENAI_REPLY, logprobs=value)
                    self.assertIs(payload["logprobs"], True)
                    self.assertEqual(payload["top_logprobs"], value)

    def test_openai_compat_parses_tokens_and_alternatives(self) -> None:
        from unified_ai_client.models import TokenLogprob

        _, response = self._call("openai", self._OPENAI_REPLY, logprobs=2)
        self.assertEqual(response.logprobs, [TokenLogprob(
            token="Hi", logprob=-0.1,
            top_logprobs=[TokenLogprob("Hi", -0.1), TokenLogprob("Hello", -2.4)],
        )])

    def test_ollama_chat_and_generate_carry_logprobs(self) -> None:
        entries = [{"token": "Hi", "logprob": -0.05, "bytes": [72, 105],
                    "top_logprobs": [{"token": "Hi", "logprob": -0.05}]}]
        chat_reply = {"message": {"content": "Hi"}, "eval_count": 1, "logprobs": entries}
        payload, response = self._call("ollama", chat_reply, logprobs=1)
        self.assertEqual((payload["logprobs"], payload["top_logprobs"]), (True, 1))
        self.assertEqual(response.logprobs[0].top_logprobs[0].token, "Hi")

        generate_reply = {"response": "Hi", "eval_count": 1, "logprobs": entries}
        payload, response = self._call(
            "ollama", generate_reply, logprobs=0, extra_options={"use_generate": True}
        )
        self.assertEqual(payload["top_logprobs"], 0)
        self.assertEqual(response.logprobs[0].logprob, -0.05)

    def test_asked_for_but_missing_is_an_empty_list_and_a_warning(self) -> None:
        reply = {"choices": [{"message": {"content": "Hi"}}], "usage": {}}
        with self.assertLogs("unified_ai_client.providers.base", "WARNING"):
            _, response = self._call("openai", reply, logprobs=0)
        self.assertEqual(response.logprobs, [])

    def test_an_unsupported_provider_is_refused_before_sending(self) -> None:
        from unified_ai_client import call_ai
        from unified_ai_client.exceptions import UnsupportedOperationError
        from unified_ai_client.providers.anthropic import AnthropicProvider

        with patch.object(AnthropicProvider, "_post") as post, \
                self.assertRaises(UnsupportedOperationError):
            call_ai(provider="anthropic", model="claude-sonnet-5-5", prompt="hi",
                    logprobs=0, max_retries=0)
        post.assert_not_called()

    def test_out_of_range_and_bool_values_are_refused(self) -> None:
        from unified_ai_client import call_ai
        from unified_ai_client.providers.ollama import OllamaProvider

        for value in (-1, 21, True, 1.5):
            with self.subTest(logprobs=value), \
                    patch.object(OllamaProvider, "_post") as post, \
                    self.assertRaises(ValueError):
                call_ai(provider="ollama", model="m", prompt="hi",
                        logprobs=value, max_retries=0)
            post.assert_not_called()

    def test_the_script_receives_and_returns_logprobs(self) -> None:
        from unified_ai_client.providers import script as script_module
        from unified_ai_client.providers.script import ScriptProvider

        captured: dict = {}

        def fake_run(cmd, payload, timeout):
            captured.update(payload)
            return {"text": "Hi", "logprobs": [{"token": "Hi", "logprob": -0.2}]}

        with patch.object(script_module, "_run_script", side_effect=fake_run):
            response = ScriptProvider(ProviderConfig()).call(AiRequest(
                provider="script", model="s.py", prompt="hi", timeout=10, logprobs=0,
            ))
        self.assertEqual(captured["logprobs"], 0)
        self.assertEqual(response.logprobs[0].logprob, -0.2)


class TestWebSearchSupportMatrix(unittest.TestCase):
    """Which providers honour web_search, against an explicit table.

    True only where the endpoint the adapter already speaks has a search tool a
    request can switch on: Google's google_search, Anthropic's web_search server
    tool, OpenAI's web_search_options on its search models, and the script,
    which receives the flag. xAI and OpenAI's general models search on the
    Responses API, Mistral on its Agents API, Groq's compound models search on
    their own with no request lever, and the local servers have no search.
    """

    _SUPPORTS_WEB_SEARCH = {
        "google": True, "anthropic": True, "openai": True, "script": True,
        "mistral": False, "cohere": False, "meta": False, "groq": False,
        "xai": False, "ollama": False, "lmstudio": False, "llamacpp": False,
    }

    def test_table_covers_every_registered_provider(self) -> None:
        self.assertEqual(set(self._SUPPORTS_WEB_SEARCH), set(_PROVIDER_CLASSES))

    def test_declared_support_matches_the_table(self) -> None:
        for name, expected in self._SUPPORTS_WEB_SEARCH.items():
            with self.subTest(provider=name):
                self.assertIs(_provider_class_by_name(name).SUPPORTS_WEB_SEARCH, expected)


class TestWebSearch(ProviderRegistryIsolation):
    """call_ai(web_search=True) on the wire and back, per adapter."""

    def setUp(self) -> None:
        super().setUp()
        from unified_ai_client.models import ToolDefinition

        self._tool = ToolDefinition(
            name="lookup", description="Look something up",
            parameters={"type": "object", "properties": {}},
        )

    def _http_call(self, name: str, replies: list[dict], **request_kwargs):
        """Run one call against patched transport; return the payloads and response.

        The payload is the second-to-last positional argument of ``_post`` on
        both transports: ``(payload, timeout)`` and ``(endpoint, payload, timeout)``.
        """
        provider = _provider_class_by_name(name)(ProviderConfig(), api_key="k")
        payloads: list[dict] = []
        pending = list(replies)

        def fake_post(*args):
            payloads.append(json.loads(json.dumps(args[-2])))
            return pending.pop(0)

        fields = {"provider": name, "model": "m", "prompt": "hi", "timeout": 10}
        fields.update(request_kwargs)
        with patch.object(provider, "_post", side_effect=fake_post):
            response = provider.call(AiRequest(**fields))
        return payloads, response

    # -- refusals -----------------------------------------------------------

    def test_an_unsupported_provider_is_refused_before_sending(self) -> None:
        from unified_ai_client import call_ai
        from unified_ai_client.exceptions import UnsupportedOperationError

        for name in ("groq", "ollama", "xai"):
            cls = _provider_class_by_name(name)
            with self.subTest(provider=name), \
                    patch.object(cls, "_post") as post, \
                    self.assertRaises(UnsupportedOperationError):
                call_ai(provider=name, model="m", prompt="hi",
                        web_search=True, max_retries=0)
            post.assert_not_called()

    def test_a_value_that_is_not_a_bool_is_refused(self) -> None:
        from unified_ai_client import call_ai
        from unified_ai_client.providers.anthropic import AnthropicProvider

        for value in ("yes", 1, None):
            with self.subTest(web_search=value), \
                    patch.object(AnthropicProvider, "_post") as post, \
                    self.assertRaises(ValueError):
                call_ai(provider="anthropic", model="claude-opus-5-5", prompt="hi",
                        web_search=value, max_retries=0)
            post.assert_not_called()

    # -- off by default -----------------------------------------------------

    def test_nothing_is_sent_or_returned_by_default(self) -> None:
        anthropic_reply = {"content": [{"type": "text", "text": "Hi"}], "usage": {}}
        payloads, response = self._http_call("anthropic", [anthropic_reply])
        self.assertNotIn("tools", payloads[0])
        self.assertIsNone(response.grounding)

        openai_reply = {"choices": [{"message": {"content": "Hi"}}], "usage": {}}
        payloads, response = self._http_call("openai", [openai_reply])
        self.assertNotIn("web_search_options", payloads[0])
        self.assertIsNone(response.grounding)

    # -- anthropic ----------------------------------------------------------

    _ANTHROPIC_SEARCH_REPLY = {
        "content": [
            {"type": "server_tool_use", "id": "srv_1", "name": "web_search",
             "input": {"query": "latest release"}},
            {"type": "web_search_tool_result", "tool_use_id": "srv_1", "content": [
                {"type": "web_search_result", "url": "https://a.test/1",
                 "title": "A one", "encrypted_content": "xyz"},
                {"type": "web_search_result", "url": "https://b.test/2",
                 "title": "B two", "encrypted_content": "xyz"},
            ]},
            {"type": "text", "text": "It shipped ", "citations": [
                {"type": "web_search_result_location", "url": "https://a.test/1",
                 "title": "A one", "cited_text": "shipped", "encrypted_index": "e"},
                {"type": "web_search_result_location", "url": "https://c.test/3",
                 "title": "C three", "cited_text": "x", "encrypted_index": "e"},
            ]},
            {"type": "text", "text": "yesterday."},
        ],
        "stop_reason": "end_turn",
        "usage": {"input_tokens": 10, "output_tokens": 5},
    }

    def test_anthropic_tool_version_follows_the_model(self) -> None:
        reply = {"content": [{"type": "text", "text": "Hi"}], "usage": {}}
        expected = {
            "claude-opus-5-5": "web_search_20260209",
            "claude-sonnet-4-6": "web_search_20260209",
            "claude-fable-5-2": "web_search_20260209",
            "claude-sonnet-4-5": "web_search_20250305",
            "claude-haiku-5-5": "web_search_20250305",
            "some-proxy-alias": "web_search_20250305",
        }
        for model, tool_type in expected.items():
            with self.subTest(model=model):
                payloads, _ = self._http_call(
                    "anthropic", [reply], model=model, web_search=True
                )
                self.assertEqual(
                    payloads[0]["tools"], [{"type": tool_type, "name": "web_search"}]
                )

    def test_anthropic_joins_function_tools_and_caller_tools(self) -> None:
        """Regression: a tools list from extra_options was overwritten as soon as
        a function tool was declared, and a caller's own web search tool (with
        max_uses, say) must not be doubled by the one web_search=True adds."""
        reply = {"content": [{"type": "text", "text": "Hi"}], "usage": {}}
        own = {"type": "web_search_20250305", "name": "web_search", "max_uses": 2}
        payloads, _ = self._http_call(
            "anthropic", [reply], model="claude-opus-5-5", web_search=True,
            tools=[self._tool], extra_options={"tools": [own]},
        )
        tools = payloads[0]["tools"]
        self.assertEqual([t.get("name") for t in tools], ["lookup", "web_search"])
        self.assertEqual(tools[1], own)

    def test_anthropic_reads_queries_sources_and_citations(self) -> None:
        from unified_ai_client.models import Grounding, WebSource

        _, response = self._http_call(
            "anthropic", [self._ANTHROPIC_SEARCH_REPLY], model="claude-opus-5-5",
            web_search=True,
        )
        self.assertEqual(response.text, "It shipped yesterday.")
        self.assertEqual(response.tool_calls, [])
        self.assertEqual(response.grounding, Grounding(
            queries=["latest release"],
            sources=[WebSource("https://a.test/1", "A one"),
                     WebSource("https://b.test/2", "B two"),
                     WebSource("https://c.test/3", "C three")],
        ))
        # The whole content, encrypted results included, is kept for replay.
        self.assertEqual(
            response.message["provider_state"]["data"]["content"],
            self._ANTHROPIC_SEARCH_REPLY["content"],
        )

    def test_anthropic_logs_a_failed_search(self) -> None:
        reply = {
            "content": [
                {"type": "web_search_tool_result", "tool_use_id": "srv_1",
                 "content": {"type": "web_search_tool_result_error",
                             "error_code": "max_uses_exceeded"}},
                {"type": "text", "text": "I could not search."},
            ],
            "usage": {},
        }
        with self.assertLogs("unified_ai_client.providers.anthropic", "WARNING") as cm:
            _, response = self._http_call(
                "anthropic", [reply], model="claude-opus-5-5", web_search=True
            )
        self.assertTrue(any("max_uses_exceeded" in line for line in cm.output))
        self.assertEqual(response.grounding.sources, [])

    def test_anthropic_resumes_a_paused_turn(self) -> None:
        first = {
            "content": [{"type": "server_tool_use", "id": "srv_1", "name": "web_search",
                         "input": {"query": "q1"}}],
            "stop_reason": "pause_turn",
            "usage": {"input_tokens": 10, "output_tokens": 3},
        }
        second = dict(self._ANTHROPIC_SEARCH_REPLY)
        payloads, response = self._http_call(
            "anthropic", [first, second], model="claude-opus-5-5", web_search=True
        )
        self.assertEqual(len(payloads), 2)
        # Resumed with the paused turn as the assistant message, no new user turn.
        self.assertEqual(payloads[1]["messages"][:-1], payloads[0]["messages"])
        self.assertEqual(
            payloads[1]["messages"][-1], {"role": "assistant", "content": first["content"]}
        )
        self.assertEqual(response.grounding.queries, ["q1", "latest release"])
        self.assertEqual((response.input_tokens, response.output_tokens), (20, 8))
        self.assertEqual(
            response.message["provider_state"]["data"]["content"],
            first["content"] + second["content"],
        )

    def test_anthropic_gives_up_on_a_turn_that_stays_paused(self) -> None:
        from unified_ai_client.exceptions import NonRetryableError
        from unified_ai_client.providers.anthropic import AnthropicProvider

        paused = {"content": [], "stop_reason": "pause_turn", "usage": {}}
        replies = [paused] * (AnthropicProvider._MAX_PAUSE_CONTINUATIONS + 1)
        with self.assertRaises(NonRetryableError):
            self._http_call("anthropic", replies, model="claude-opus-5-5", web_search=True)

    # -- openai -------------------------------------------------------------

    def test_openai_merges_web_search_options_with_the_callers(self) -> None:
        reply = {"choices": [{"message": {"content": "Hi"}}], "usage": {}}
        payloads, _ = self._http_call("openai", [reply], web_search=True)
        self.assertEqual(payloads[0]["web_search_options"], {})

        location = {"user_location": {"type": "approximate"}}
        payloads, _ = self._http_call(
            "openai", [reply], web_search=True,
            extra_options={"web_search_options": location},
        )
        self.assertEqual(payloads[0]["web_search_options"], location)

    def test_openai_reads_url_citations(self) -> None:
        from unified_ai_client.models import Grounding, WebSource

        reply = {"choices": [{"message": {"content": "See A and B.", "annotations": [
            {"type": "url_citation", "url_citation": {
                "url": "https://a.test", "title": "A", "start_index": 4, "end_index": 5}},
            {"type": "url_citation", "url_citation": {
                "url": "https://b.test", "title": "B", "start_index": 10, "end_index": 11}},
            {"type": "url_citation", "url_citation": {
                "url": "https://a.test", "title": "A", "start_index": 0, "end_index": 1}},
        ]}}], "usage": {}}
        _, response = self._http_call("openai", [reply], web_search=True)
        self.assertEqual(response.grounding, Grounding(
            sources=[WebSource("https://a.test", "A"), WebSource("https://b.test", "B")],
        ))

    def test_asked_for_and_not_used_is_an_empty_grounding(self) -> None:
        from unified_ai_client.models import Grounding

        reply = {"choices": [{"message": {"content": "Hi"}}], "usage": {}}
        _, response = self._http_call("openai", [reply], web_search=True)
        self.assertEqual(response.grounding, Grounding())

    # -- google -------------------------------------------------------------

    def _google(self):
        from unified_ai_client.providers.google import GoogleProvider

        return GoogleProvider(ProviderConfig(), api_key="fake-key")

    def test_google_adds_a_search_tool_beside_the_function_declarations(self) -> None:
        provider = self._google()
        request = AiRequest(provider="google", model="gemini-3.5-flash", prompt="hi",
                            tools=[self._tool], web_search=True)
        config = provider._build_config(request, {})
        self.assertEqual(len(config.tools), 2)
        self.assertEqual(config.tools[0].function_declarations[0].name, "lookup")
        self.assertIsNotNone(config.tools[1].google_search)
        self.assertIsNone(config.tools[1].function_declarations)
        # Gemini 3 answers 400 to the pair without it (verified live).
        self.assertIs(config.tool_config.include_server_side_tool_invocations, True)

        search_only = AiRequest(provider="google", model="gemini-3.5-flash", prompt="hi",
                                web_search=True)
        config = provider._build_config(search_only, {})
        self.assertEqual(len(config.tools), 1)
        self.assertIsNone(config.tool_config)

        plain = AiRequest(provider="google", model="gemini-3.5-flash", prompt="hi")
        self.assertIsNone(provider._build_config(plain, {}).tools)

    def test_google_reads_server_side_search_parts(self) -> None:
        """Beside function declarations the search comes back as tool_call and
        tool_response Parts, with no grounding_metadata (seen live)."""
        from google.genai import types

        response = types.GenerateContentResponse.model_validate({"candidates": [{
            "content": {"role": "model", "parts": [
                {"tool_call": {"id": "c1", "tool_type": "GOOGLE_SEARCH_WEB",
                               "args": {"queries": ["host city"]}}},
                {"tool_response": {"id": "c1", "tool_type": "GOOGLE_SEARCH_WEB",
                                   "response": {"search_suggestions": "<div/>"}}},
                {"function_call": {"name": "lookup", "args": {}}},
            ]},
        }]})
        request = AiRequest(provider="google", model="gemini-3.5-flash", prompt="hi",
                            web_search=True)
        result = self._google()._parse_response(response, request)
        self.assertEqual(result.text, "")
        self.assertEqual([c.name for c in result.tool_calls], ["lookup"])
        self.assertEqual(result.grounding.queries, ["host city"])
        self.assertEqual(result.grounding.search_suggestions, "<div/>")
        kinds = [next(iter(p)) for p in result.message["provider_state"]["data"]["parts"]]
        self.assertEqual(kinds, ["tool_call", "tool_response", "function_call"])

    def test_google_reads_the_grounding_metadata(self) -> None:
        from google.genai import types
        from unified_ai_client.models import Grounding, WebSource

        response = types.GenerateContentResponse.model_validate({"candidates": [{
            "content": {"role": "model", "parts": [{"text": "Grounded answer"}]},
            "grounding_metadata": {
                "web_search_queries": ["first query", "second query"],
                "grounding_chunks": [
                    {"web": {"uri": "https://redirect.test/1", "title": "a.test"}},
                    {"web": {"uri": "https://redirect.test/1", "title": "a.test"}},
                    {"web": {"uri": "https://redirect.test/2", "title": "b.test"}},
                ],
                "search_entry_point": {"rendered_content": "<div>chips</div>"},
            },
        }]})
        fake_client = MagicMock()
        fake_client.models.generate_content.return_value = response
        provider = self._google()
        request = AiRequest(provider="google", model="gemini-3.5-flash", prompt="hi",
                            timeout=30, web_search=True)
        with patch.object(type(provider), "_get_client", return_value=fake_client):
            result = provider.call(request)
        self.assertEqual(result.text, "Grounded answer")
        self.assertEqual(result.grounding, Grounding(
            queries=["first query", "second query"],
            sources=[WebSource("https://redirect.test/1", "a.test"),
                     WebSource("https://redirect.test/2", "b.test")],
            search_suggestions="<div>chips</div>",
        ))

        request.web_search = False
        with patch.object(type(provider), "_get_client", return_value=fake_client):
            self.assertIsNone(provider.call(request).grounding)

    # -- script -------------------------------------------------------------

    def test_the_script_receives_the_flag_and_returns_grounding(self) -> None:
        from unified_ai_client.models import Grounding, WebSource
        from unified_ai_client.providers import script as script_module
        from unified_ai_client.providers.script import ScriptProvider

        captured: dict = {}

        def fake_run(cmd, payload, timeout):
            captured.update(payload)
            return {"text": "Hi", "grounding": {
                "queries": ["q"], "sources": [{"url": "https://a.test", "title": "A"}],
            }}

        request = AiRequest(provider="script", model="s.py", prompt="hi", timeout=10,
                            web_search=True)
        with patch.object(script_module, "_run_script", side_effect=fake_run):
            response = ScriptProvider(ProviderConfig()).call(request)
        self.assertIs(captured["web_search"], True)
        self.assertEqual(response.grounding, Grounding(
            queries=["q"], sources=[WebSource("https://a.test", "A")],
        ))

    def test_a_script_that_reports_no_grounding_gets_a_warning(self) -> None:
        from unified_ai_client.models import Grounding
        from unified_ai_client.providers import script as script_module
        from unified_ai_client.providers.script import ScriptProvider

        request = AiRequest(provider="script", model="s.py", prompt="hi", timeout=10,
                            web_search=True)
        with patch.object(script_module, "_run_script", return_value={"text": "Hi"}), \
                self.assertLogs("unified_ai_client.providers.script", "WARNING"):
            response = ScriptProvider(ProviderConfig()).call(request)
        self.assertEqual(response.grounding, Grounding())


class TestCodeExecutionSupportMatrix(unittest.TestCase):
    """Which providers honour code_execution, against an explicit table.

    True only where the endpoint the adapter already speaks runs code in a
    sandbox a request can switch on: Google's code_execution tool, Anthropic's
    code execution server tool, and the script, which receives the flag.
    OpenAI's and xAI's code interpreters live on the Responses API, Mistral's
    on its Agents API, and the local servers have no sandbox.
    """

    _SUPPORTS_CODE_EXECUTION = {
        "google": True, "anthropic": True, "script": True,
        "openai": False, "mistral": False, "cohere": False, "meta": False,
        "groq": False, "xai": False, "ollama": False, "lmstudio": False,
        "llamacpp": False,
    }

    def test_table_covers_every_registered_provider(self) -> None:
        self.assertEqual(set(self._SUPPORTS_CODE_EXECUTION), set(_PROVIDER_CLASSES))

    def test_declared_support_matches_the_table(self) -> None:
        for name, expected in self._SUPPORTS_CODE_EXECUTION.items():
            with self.subTest(provider=name):
                self.assertIs(
                    _provider_class_by_name(name).SUPPORTS_CODE_EXECUTION, expected
                )


class TestSpareGpuSupportMatrix(unittest.TestCase):
    """Which providers honour spare_gpu, against explicit tables.

    ``SUPPORTS_SPARE_GPU`` is True only where the adapter steers a local load
    (``ollama``) or hands the flag on (``script``). A ``REMOTE`` provider honours
    the flag without it, loading nothing on this machine; ``lmstudio`` and
    ``llamacpp`` run models locally with no per-request placement control this
    library has verified, so they are refused.
    """

    _SUPPORTS_SPARE_GPU = {
        "ollama": True, "script": True,
        "google": False, "anthropic": False, "openai": False, "mistral": False,
        "cohere": False, "meta": False, "groq": False, "xai": False,
        "lmstudio": False, "llamacpp": False,
    }

    _HONOURED = {
        "ollama": True, "script": True,
        "google": True, "anthropic": True, "openai": True, "mistral": True,
        "cohere": True, "meta": True, "groq": True, "xai": True,
        "lmstudio": False, "llamacpp": False,
    }

    def test_tables_cover_every_registered_provider(self) -> None:
        self.assertEqual(set(self._SUPPORTS_SPARE_GPU), set(_PROVIDER_CLASSES))
        self.assertEqual(set(self._HONOURED), set(_PROVIDER_CLASSES))

    def test_declared_support_matches_the_table(self) -> None:
        for name, expected in self._SUPPORTS_SPARE_GPU.items():
            with self.subTest(provider=name):
                self.assertIs(_provider_class_by_name(name).SUPPORTS_SPARE_GPU, expected)

    def test_the_check_accepts_and_refuses_as_tabled(self) -> None:
        from unified_ai_client.client import _check_spare_gpu
        from unified_ai_client.exceptions import UnsupportedOperationError

        for name, honoured in self._HONOURED.items():
            cls = _provider_class_by_name(name)
            prov = cls.__new__(cls)
            with self.subTest(provider=name):
                _check_spare_gpu(prov, False)
                if honoured:
                    _check_spare_gpu(prov, True)
                else:
                    with self.assertRaises(UnsupportedOperationError):
                        _check_spare_gpu(prov, True)


class TestLoadedModelsSupportMatrix(unittest.TestCase):
    """What list_loaded_models() answers per provider, against an explicit table.

    ``"query"`` asks the server, ``"empty"`` is the true answer of a provider
    that holds nothing on this machine, ``"refused"`` is a local provider that
    cannot say, for which an empty list would be a false answer.
    """

    _LISTING = {
        "ollama": "query",
        "google": "empty", "anthropic": "empty", "openai": "empty",
        "mistral": "empty", "cohere": "empty", "meta": "empty", "groq": "empty",
        "xai": "empty",
        "lmstudio": "refused", "llamacpp": "refused", "script": "refused",
    }

    def test_table_covers_every_registered_provider(self) -> None:
        self.assertEqual(set(self._LISTING), set(_PROVIDER_CLASSES))

    def test_remote_agrees_with_list_providers(self) -> None:
        """REMOTE agrees with the credential gate of list_providers().

        `local` is derived from REMOTE, but which providers are checked for a
        key and which are probed still follows `api_key_name`: the two must
        not disagree on what runs on this machine.
        """
        from unified_ai_client.registry import _PROVIDER_SPECS

        for name in _PROVIDER_CLASSES:
            with self.subTest(provider=name):
                self.assertIs(
                    _provider_class_by_name(name).REMOTE,
                    _PROVIDER_SPECS[name].api_key_name is not None,
                )

    def test_each_provider_answers_as_tabled(self) -> None:
        from unified_ai_client.exceptions import UnsupportedOperationError
        from unified_ai_client.providers.base import BaseProvider

        for name, expected in self._LISTING.items():
            cls = _provider_class_by_name(name)
            with self.subTest(provider=name):
                if expected == "query":
                    self.assertIsNot(
                        cls.list_loaded_models, BaseProvider.list_loaded_models
                    )
                    continue
                prov = cls.__new__(cls)
                if expected == "empty":
                    self.assertEqual(prov.list_loaded_models(), [])
                else:
                    with self.assertRaises(UnsupportedOperationError):
                        prov.list_loaded_models()


class TestCapabilities(unittest.TestCase):
    """capabilities() is where every declared flag becomes public.

    ProviderInfo once carried three flags by hand, and six declared after it
    never reached a consumer. These tests make that impossible to repeat: every
    public attribute of BaseProvider is either mapped onto a Capabilities field
    here or excluded with a reason, and a capability flag declared only on a
    subclass, where this scan cannot see it, fails too.
    """

    # BaseProvider attribute -> the Capabilities field it becomes.
    _MAPPED = {
        "SUPPORTED_FILE_TYPES": "file_types",
        "SUPPORTED_EXTENSIONS": "file_extensions",
        "SUPPORTED_EMBEDDING_FILE_TYPES": "embedding_file_types",
        "SUPPORTS_EMBEDDINGS": "embeddings",
        "SUPPORTS_UNLOAD": "unload",
        "SUPPORTS_LOGPROBS": "logprobs",
        "SUPPORTS_WEB_SEARCH": "web_search",
        "SUPPORTS_CODE_EXECUTION": "code_execution",
        "SUPPORTS_SPARE_GPU": "spare_gpu",
    }

    # Public attributes that are not capabilities, each with the reason.
    _EXCLUDED = {
        "REQUIRES_API_KEY": "a credential check, reported as ProviderInfo.requires_api_key",
        "SECRETS_KEY": "where the credential is read from",
        "PROBE_PATH": "how list_providers() finds a local server",
        "REMOTE": "reported as ProviderInfo.local, and folded into spare_gpu",
        "TOOL_CHOICE_FIELD": "picks the route only: tool_choice='none' works everywhere",
    }

    @staticmethod
    def _public(cls) -> set[str]:
        return {a for a in dir(cls) if re.fullmatch(r"[A-Z][A-Z0-9_]*", a)}

    def test_every_public_attribute_is_classified(self) -> None:
        from unified_ai_client.providers.base import BaseProvider

        self.assertEqual(
            self._public(BaseProvider), set(self._MAPPED) | set(self._EXCLUDED)
        )

    def test_the_mapping_names_real_fields(self) -> None:
        from dataclasses import fields

        from unified_ai_client.models import Capabilities

        self.assertEqual(
            set(self._MAPPED.values()), {f.name for f in fields(Capabilities)}
        )

    def test_no_capability_flag_hides_on_a_subclass(self) -> None:
        from unified_ai_client.providers.base import BaseProvider

        base = self._public(BaseProvider)
        for name in _PROVIDER_CLASSES:
            with self.subTest(provider=name):
                extra = self._public(_provider_class_by_name(name)) - base
                self.assertEqual(
                    {a for a in extra if a.startswith(("SUPPORTS_", "SUPPORTED_"))},
                    set(),
                )

    def test_each_field_reads_its_flag(self) -> None:
        for name in _PROVIDER_CLASSES:
            cls = _provider_class_by_name(name)
            caps = cls.capabilities()
            for attr, field_name in self._MAPPED.items():
                with self.subTest(provider=name, field=field_name):
                    declared = getattr(cls, attr)
                    if field_name == "spare_gpu":
                        declared = cls.REMOTE or declared
                    self.assertEqual(getattr(caps, field_name), declared)

    def test_spare_gpu_agrees_with_the_refusal(self) -> None:
        """The field says exactly what _check_spare_gpu() accepts."""
        from unified_ai_client.client import _check_spare_gpu
        from unified_ai_client.exceptions import UnsupportedOperationError

        for name in _PROVIDER_CLASSES:
            cls = _provider_class_by_name(name)
            prov = cls.__new__(cls)
            with self.subTest(provider=name):
                if cls.capabilities().spare_gpu:
                    _check_spare_gpu(prov, True)
                else:
                    with self.assertRaises(UnsupportedOperationError):
                        _check_spare_gpu(prov, True)

    def test_values_are_copies(self) -> None:
        """A consumer editing what it got cannot change the adapter."""
        caps = _provider_class_by_name("ollama").capabilities()
        caps.file_extensions.clear()
        self.assertTrue(_provider_class_by_name("ollama").capabilities().file_extensions)


class TestCodeExecution(ProviderRegistryIsolation):
    """call_ai(code_execution=True) on the wire and back, per adapter."""

    def setUp(self) -> None:
        super().setUp()
        from unified_ai_client.models import ToolDefinition

        self._tool = ToolDefinition(
            name="lookup", description="Look something up",
            parameters={"type": "object", "properties": {}},
        )

    def _anthropic_call(self, replies: list[dict], **request_kwargs):
        """Run one Anthropic call against patched transport, no file downloads."""
        from unified_ai_client.providers.anthropic import AnthropicProvider

        provider = AnthropicProvider(ProviderConfig(), api_key="k")
        payloads: list[dict] = []
        pending = list(replies)

        def fake_post(payload, timeout):
            payloads.append(json.loads(json.dumps(payload)))
            return pending.pop(0)

        fields = {"provider": "anthropic", "model": "claude-opus-5-5", "prompt": "hi",
                  "timeout": 10, "code_execution": True}
        fields.update(request_kwargs)
        with patch.object(provider, "_post", side_effect=fake_post):
            response = provider.call(AiRequest(**fields))
        return payloads, response

    # -- refusals -----------------------------------------------------------

    def test_an_unsupported_provider_is_refused_before_sending(self) -> None:
        from unified_ai_client import call_ai
        from unified_ai_client.exceptions import UnsupportedOperationError

        for name in ("openai", "ollama", "xai"):
            cls = _provider_class_by_name(name)
            with self.subTest(provider=name), \
                    patch.object(cls, "_post") as post, \
                    self.assertRaises(UnsupportedOperationError):
                call_ai(provider=name, model="m", prompt="hi",
                        code_execution=True, max_retries=0)
            post.assert_not_called()

    def test_a_value_that_is_not_a_bool_is_refused(self) -> None:
        from unified_ai_client import call_ai
        from unified_ai_client.providers.anthropic import AnthropicProvider

        for value in ("yes", 1, None):
            with self.subTest(code_execution=value), \
                    patch.object(AnthropicProvider, "_post") as post, \
                    self.assertRaises(ValueError):
                call_ai(provider="anthropic", model="claude-opus-5-5", prompt="hi",
                        code_execution=value, max_retries=0)
            post.assert_not_called()

    def test_tool_choice_none_is_refused_beside_it(self) -> None:
        """On Anthropic tool_choice none also blocks the server's own tools."""
        from unified_ai_client import call_ai
        from unified_ai_client.providers.anthropic import AnthropicProvider

        with patch.object(AnthropicProvider, "_post") as post, \
                self.assertRaises(ValueError):
            call_ai(provider="anthropic", model="claude-opus-5-5", prompt="hi",
                    code_execution=True, tool_choice="none", max_retries=0)
        post.assert_not_called()

    def test_nothing_is_sent_or_returned_by_default(self) -> None:
        reply = {"content": [{"type": "text", "text": "Hi"}], "usage": {}}
        payloads, response = self._anthropic_call([reply], code_execution=False)
        self.assertNotIn("tools", payloads[0])
        self.assertNotIn("container", payloads[0])
        self.assertIsNone(response.code_execution)

    # -- anthropic ----------------------------------------------------------

    _ANTHROPIC_RUN_REPLY = {
        "content": [
            {"type": "server_tool_use", "id": "srv_1", "name": "text_editor_code_execution",
             "input": {"command": "create", "path": "plot.py", "file_text": "print(1)"}},
            {"type": "text_editor_code_execution_tool_result", "tool_use_id": "srv_1",
             "content": {"type": "text_editor_code_execution_create_result",
                         "is_file_update": False}},
            {"type": "server_tool_use", "id": "srv_2", "name": "bash_code_execution",
             "input": {"command": "python plot.py"}},
            {"type": "bash_code_execution_tool_result", "tool_use_id": "srv_2",
             "content": {"type": "bash_code_execution_result", "stdout": "1\n",
                         "stderr": "", "return_code": 0,
                         "content": [{"type": "bash_code_execution_output",
                                      "file_id": "file_1"}]}},
            {"type": "server_tool_use", "id": "srv_3", "name": "bash_code_execution",
             "input": {"command": "false"}},
            {"type": "bash_code_execution_tool_result", "tool_use_id": "srv_3",
             "content": {"type": "bash_code_execution_result", "stdout": "",
                         "stderr": "boom", "return_code": 1, "content": []}},
            {"type": "server_tool_use", "id": "srv_4", "name": "bash_code_execution",
             "input": {"command": "sleep 999"}},
            {"type": "bash_code_execution_tool_result", "tool_use_id": "srv_4",
             "content": {"type": "bash_code_execution_tool_result_error",
                         "error_code": "execution_time_exceeded"}},
            {"type": "text", "text": "Done."},
        ],
        "container": {"id": "cont_1", "expires_at": "2026-12-01T00:00:00Z"},
        "stop_reason": "end_turn",
        "usage": {"input_tokens": 10, "output_tokens": 5},
    }

    def test_anthropic_adds_the_tool_once(self) -> None:
        reply = {"content": [{"type": "text", "text": "Hi"}], "usage": {}}
        payloads, _ = self._anthropic_call([reply], tools=[self._tool])
        self.assertEqual(
            [t.get("type", t.get("name")) for t in payloads[0]["tools"]],
            ["lookup", "code_execution_20260521"],
        )
        own = {"type": "code_execution_20250825", "name": "code_execution"}
        payloads, _ = self._anthropic_call([reply], extra_options={"tools": [own]})
        self.assertEqual(payloads[0]["tools"], [own])

    def test_anthropic_reads_runs_status_and_files(self) -> None:
        from unified_ai_client.models import CodeFile, CodeRun
        from unified_ai_client.providers import anthropic as anthropic_module

        with patch.object(anthropic_module, "get_json",
                          return_value={"filename": "plot.png", "mime_type": "image/png"}) \
                as meta, \
                patch.object(anthropic_module, "get_bytes",
                             return_value=(b"PNG", "image/png")) as download:
            _, response = self._anthropic_call([self._ANTHROPIC_RUN_REPLY])
        self.assertEqual(response.text, "Done.")
        runs = response.code_execution.runs
        self.assertEqual(runs[0].language, "text_editor")
        self.assertEqual(json.loads(runs[0].code)["path"], "plot.py")
        self.assertEqual(runs[1], CodeRun(language="bash", code="python plot.py",
                                          output="1\n", status="ok"))
        self.assertEqual((runs[2].status, runs[2].error), ("error", "boom"))
        self.assertEqual((runs[3].status, runs[3].error),
                         ("timeout", "execution_time_exceeded"))
        self.assertEqual(response.code_execution.files, [
            CodeFile(name="plot.png", mime_type="image/png", data=b"PNG", file_id="file_1"),
        ])
        self.assertEqual(response.code_execution.container_id, "cont_1")
        self.assertTrue(meta.call_args.args[0].endswith("/v1/files/file_1"))
        self.assertTrue(download.call_args.args[0].endswith("/v1/files/file_1/content"))
        headers = download.call_args.args[2]
        self.assertEqual(headers["anthropic-beta"], "files-api-2025-04-14")
        # The container travels beside the blocks, and the message stays storable.
        self.assertEqual(response.message["provider_state"]["data"]["container"], "cont_1")
        json.dumps(response.message)

    def test_anthropic_keeps_a_file_whose_download_failed(self) -> None:
        from unified_ai_client.models import CodeFile
        from unified_ai_client.providers import anthropic as anthropic_module

        with patch.object(anthropic_module, "get_json",
                          side_effect=urllib.error.URLError("down")), \
                self.assertLogs("unified_ai_client.providers.anthropic", "WARNING") as cm:
            _, response = self._anthropic_call([self._ANTHROPIC_RUN_REPLY])
        self.assertEqual(response.code_execution.files, [
            CodeFile(name=None, mime_type=None, data=None, file_id="file_1"),
        ])
        self.assertTrue(any("file_1" in line for line in cm.output))

    def test_anthropic_reports_a_run_left_pending_by_a_client_tool_call(self) -> None:
        reply = {
            "content": [
                {"type": "server_tool_use", "id": "srv_1", "name": "bash_code_execution",
                 "input": {"command": "ls"}},
                {"type": "tool_use", "id": "toolu_1", "name": "lookup", "input": {}},
            ],
            "container": {"id": "cont_1"},
            "stop_reason": "tool_use",
            "usage": {},
        }
        _, response = self._anthropic_call([reply], tools=[self._tool])
        self.assertEqual([r.status for r in response.code_execution.runs], ["pending"])
        self.assertEqual([c.name for c in response.tool_calls], ["lookup"])

    def test_anthropic_reuses_the_container_from_the_history(self) -> None:
        reply = {"content": [{"type": "text", "text": "Hi"}], "usage": {}}
        old_turn = {"role": "assistant", "content": "a", "provider_state": {
            "provider": "anthropic",
            "data": {"content": [{"type": "text", "text": "a"}], "container": "cont_old"}}}
        new_turn = {"role": "assistant", "content": "b", "provider_state": {
            "provider": "anthropic",
            "data": {"content": [{"type": "text", "text": "b"}], "container": "cont_new"}}}
        foreign = {"role": "assistant", "content": "c", "provider_state": {
            "provider": "google", "data": {"container": "cont_foreign"}}}
        history = [{"role": "user", "content": "1"}, old_turn,
                   {"role": "user", "content": "2"}, new_turn,
                   {"role": "user", "content": "3"}, foreign]
        payloads, _ = self._anthropic_call([reply], messages=history)
        self.assertEqual(payloads[0]["container"], "cont_new")
        self.assertEqual(payloads[0]["messages"][1],
                         {"role": "assistant", "content": [{"type": "text", "text": "a"}]})

        payloads, _ = self._anthropic_call([reply], messages=history,
                                           extra_options={"container": "cont_mine"})
        self.assertEqual(payloads[0]["container"], "cont_mine")

        payloads, _ = self._anthropic_call([reply], messages=history,
                                           code_execution=False)
        self.assertNotIn("container", payloads[0])

    def test_anthropic_still_replays_the_list_shaped_state(self) -> None:
        """The provider_state data of a history saved before 0.10.0 is the list."""
        reply = {"content": [{"type": "text", "text": "Hi"}], "usage": {}}
        blocks = [{"type": "thinking", "thinking": "t", "signature": "s"},
                  {"type": "text", "text": "a"}]
        history = [{"role": "user", "content": "1"},
                   {"role": "assistant", "content": "a",
                    "provider_state": {"provider": "anthropic", "data": blocks}}]
        payloads, _ = self._anthropic_call([reply], messages=history, code_execution=False)
        self.assertEqual(payloads[0]["messages"][1], {"role": "assistant", "content": blocks})

    def test_anthropic_resumes_a_paused_turn_in_the_same_container(self) -> None:
        first = {
            "content": [{"type": "server_tool_use", "id": "srv_1",
                         "name": "bash_code_execution", "input": {"command": "ls"}}],
            "container": {"id": "cont_1"},
            "stop_reason": "pause_turn",
            "usage": {"input_tokens": 10, "output_tokens": 3},
        }
        second = {
            "content": [
                {"type": "bash_code_execution_tool_result", "tool_use_id": "srv_1",
                 "content": {"type": "bash_code_execution_result", "stdout": "a.txt\n",
                             "stderr": "", "return_code": 0, "content": []}},
                {"type": "text", "text": "One file."},
            ],
            "stop_reason": "end_turn",
            "usage": {"input_tokens": 12, "output_tokens": 4},
        }
        payloads, response = self._anthropic_call([first, second])
        self.assertNotIn("container", payloads[0])
        self.assertEqual(payloads[1]["container"], "cont_1")
        self.assertEqual(response.code_execution.runs[0].output, "a.txt\n")
        self.assertEqual(response.code_execution.container_id, "cont_1")

    def test_anthropic_warns_when_the_sandbox_is_unavailable(self) -> None:
        reply = {
            "content": [
                {"type": "server_tool_use", "id": "srv_1", "name": "bash_code_execution",
                 "input": {"command": "ls"}},
                {"type": "bash_code_execution_tool_result", "tool_use_id": "srv_1",
                 "content": {"type": "bash_code_execution_tool_result_error",
                             "error_code": "unavailable"}},
                {"type": "text", "text": "I could not run it."},
            ],
            "usage": {},
        }
        with self.assertLogs("unified_ai_client.providers.anthropic", "WARNING"):
            _, response = self._anthropic_call([reply])
        run = response.code_execution.runs[0]
        self.assertEqual((run.status, run.error), ("error", "unavailable"))

    # -- google -------------------------------------------------------------

    def _google(self):
        from unified_ai_client.providers.google import GoogleProvider

        return GoogleProvider(ProviderConfig(), api_key="fake-key")

    def test_google_adds_a_code_execution_tool(self) -> None:
        provider = self._google()
        request = AiRequest(provider="google", model="gemini-3.5-flash", prompt="hi",
                            code_execution=True)
        config = provider._build_config(request, {})
        self.assertEqual(len(config.tools), 1)
        self.assertIsNotNone(config.tools[0].code_execution)
        self.assertIsNone(config.tool_config)

        request.tools = [self._tool]
        config = provider._build_config(request, {})
        self.assertEqual(config.tools[0].function_declarations[0].name, "lookup")
        self.assertIsNotNone(config.tools[1].code_execution)
        # "Please enable tool_config.include_server_side_tool_invocations"
        # without it on gemini-3.5-flash (verified live).
        self.assertIs(config.tool_config.include_server_side_tool_invocations, True)

    def test_google_refuses_it_beside_function_tools_on_gemini_2(self) -> None:
        """Verified live on gemini-2.5-flash: a 400 with or without the
        server-side invocations."""
        from unified_ai_client.exceptions import UnsupportedOperationError

        request = AiRequest(provider="google", model="gemini-2.5-flash", prompt="hi",
                            tools=[self._tool], code_execution=True)
        with self.assertRaises(UnsupportedOperationError) as cm:
            self._google()._build_config(request, {})
        self.assertIn("code_execution", str(cm.exception))

    def test_google_reads_code_results_and_charts(self) -> None:
        """The shapes seen live on gemini-3.5-flash: runs paired by id, no
        output when nothing printed, the chart named by display_name."""
        from google.genai import types
        from unified_ai_client.models import CodeFile, CodeRun

        response = types.GenerateContentResponse.model_validate({
            "candidates": [{"content": {"role": "model", "parts": [
                {"executable_code": {"id": "c1", "language": "PYTHON",
                                     "code": "print(6*7)"}},
                {"code_execution_result": {"id": "c1", "outcome": "OUTCOME_OK",
                                           "output": "42\n"}},
                {"executable_code": {"id": "c2", "language": "PYTHON", "code": "plot()"}},
                {"code_execution_result": {"id": "c2", "outcome": "OUTCOME_OK"}},
                {"inline_data": {"mime_type": "image/png", "data": base64.b64encode(
                    b"PNG").decode(), "display_name": "output_1.png"}},
                {"executable_code": {"id": "c3", "language": "PYTHON", "code": "1/0"}},
                {"code_execution_result": {"id": "c3", "outcome": "OUTCOME_FAILED",
                                           "output": "ZeroDivisionError"}},
                {"text": "The answer is 42."},
            ]}}],
            "usage_metadata": {"prompt_token_count": 120, "candidates_token_count": 30,
                               "tool_use_prompt_token_count": 500},
        })
        request = AiRequest(provider="google", model="gemini-3.5-flash", prompt="hi",
                            code_execution=True)
        result = self._google()._parse_response(response, request)
        self.assertEqual(result.text, "The answer is 42.")
        self.assertEqual(result.code_execution.runs, [
            CodeRun(language="python", code="print(6*7)", output="42\n"),
            CodeRun(language="python", code="plot()"),
            CodeRun(language="python", code="1/0", error="ZeroDivisionError",
                    status="error"),
        ])
        self.assertEqual(result.code_execution.files, [
            CodeFile(name="output_1.png", mime_type="image/png", data=b"PNG"),
        ])
        # The intermediate turns are billed as input (seen live: 120 + 501).
        self.assertEqual(result.input_tokens, 620)

        request.code_execution = False
        self.assertIsNone(self._google()._parse_response(response, request).code_execution)

    # -- script -------------------------------------------------------------

    def test_the_script_receives_the_flag_and_returns_runs_and_files(self) -> None:
        from unified_ai_client.models import CodeExecution, CodeFile, CodeRun
        from unified_ai_client.providers import script as script_module
        from unified_ai_client.providers.script import ScriptProvider

        captured: dict = {}

        def fake_run(cmd, payload, timeout):
            captured.update(payload)
            return {"text": "Hi", "code_execution": {
                "runs": [{"language": "python", "code": "print(1)", "output": "1\n"}],
                "files": [{"name": "a.png", "mime_type": "image/png",
                           "data_base64": base64.b64encode(b"PNG").decode()},
                          {"name": "bad.bin", "data_base64": "not base64!"}],
            }}

        request = AiRequest(provider="script", model="s.py", prompt="hi", timeout=10,
                            code_execution=True)
        with patch.object(script_module, "_run_script", side_effect=fake_run), \
                self.assertLogs("unified_ai_client.providers.script", "WARNING"):
            response = ScriptProvider(ProviderConfig()).call(request)
        self.assertIs(captured["code_execution"], True)
        self.assertEqual(response.code_execution, CodeExecution(
            runs=[CodeRun(language="python", code="print(1)", output="1\n")],
            files=[CodeFile(name="a.png", mime_type="image/png", data=b"PNG"),
                   CodeFile(name="bad.bin", mime_type=None, data=None)],
        ))

    def test_a_script_that_reports_nothing_gets_a_warning(self) -> None:
        from unified_ai_client.models import CodeExecution
        from unified_ai_client.providers import script as script_module
        from unified_ai_client.providers.script import ScriptProvider

        request = AiRequest(provider="script", model="s.py", prompt="hi", timeout=10,
                            code_execution=True)
        with patch.object(script_module, "_run_script", return_value={"text": "Hi"}), \
                self.assertLogs("unified_ai_client.providers.script", "WARNING"):
            response = ScriptProvider(ProviderConfig()).call(request)
        self.assertEqual(response.code_execution, CodeExecution())


class TestToolChoiceSupportMatrix(unittest.TestCase):
    """Which adapters translate tool_choice="none" themselves, against a table.

    True where the endpoint has a control that forbids tool calls while the
    definitions are still sent: Anthropic's {"type": "none"}, Gemini's
    FunctionCallingConfig NONE, Chat Completions' "none" (documented by OpenAI,
    Mistral, Groq, xAI and LM Studio, parsed by llama-server) and the script,
    which receives the field. False where call_ai() leaves the definitions out
    instead: Ollama's ChatRequest has no such field, Meta's API answers "none"
    with a 400, and Cohere's compatibility API does not list the parameter.
    """

    _TOOL_CHOICE_FIELD = {
        "anthropic": True, "google": True, "openai": True, "mistral": True,
        "groq": True, "xai": True, "lmstudio": True, "llamacpp": True,
        "script": True,
        "meta": False, "cohere": False, "ollama": False,
    }

    def test_table_covers_every_registered_provider(self) -> None:
        self.assertEqual(set(self._TOOL_CHOICE_FIELD), set(_PROVIDER_CLASSES))

    def test_declared_support_matches_the_table(self) -> None:
        for name, expected in self._TOOL_CHOICE_FIELD.items():
            with self.subTest(provider=name):
                self.assertIs(_provider_class_by_name(name).TOOL_CHOICE_FIELD, expected)


class TestToolChoice(ProviderRegistryIsolation):
    """call_ai(tool_choice=...) on the wire, per adapter.

    The use it exists for is the closing turn of a tool loop: the history holds
    earlier calls and results, the definitions travel, and the model must
    answer in text.
    """

    _COMPAT_FIELD = ("openai", "mistral", "groq", "xai", "lmstudio", "llamacpp")
    _OMITTED = ("meta", "cohere", "ollama")

    _HISTORY = [
        {"role": "user", "content": "Weather in Rome?"},
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": "call_1", "name": "get_weather", "arguments": {"city": "Rome"}},
        ]},
        {"role": "tool", "tool_call_id": "call_1", "name": "get_weather", "content": "22C"},
    ]

    _REPLY = {
        "choices": [{"message": {"content": "ok"}}],
        "usage": {},
        "message": {"content": "ok"},
        "eval_count": 1,
        "prompt_eval_count": 1,
        "content": [{"type": "text", "text": "ok"}],
    }

    def setUp(self) -> None:
        super().setUp()
        from unified_ai_client.models import ToolDefinition

        self._tools = [ToolDefinition(
            name="get_weather", description="Weather for a city",
            parameters={"type": "object", "properties": {"city": {"type": "string"}}},
        )]

    def _sent(self, name: str, **kwargs) -> dict:
        """Run call_ai() against patched transport and return the payload sent.

        Through call_ai() rather than provider.call(), because leaving the
        definitions out happens there.
        """
        from unified_ai_client import call_ai

        captured: dict = {}

        def fake_post(*args):
            # (endpoint, payload, timeout) everywhere except anthropic: (payload, timeout)
            captured.update(args[-2])
            return self._REPLY

        kwargs.setdefault("prompt", "")
        kwargs.setdefault("messages", self._HISTORY)
        model = "claude-opus-5-5" if name == "anthropic" else "m"
        with patch.object(_provider_class_by_name(name), "_post", side_effect=fake_post):
            call_ai(provider=name, model=model, max_retries=0, **kwargs)
        return captured

    def _google_config(self, **kwargs):
        from unified_ai_client.providers.google import GoogleProvider

        request = AiRequest(provider="google", model="gemini-3.5-flash", prompt="",
                            messages=self._HISTORY, **kwargs)
        return GoogleProvider(ProviderConfig(), api_key="k")._build_config(request, {})

    def _script_payload(self, **kwargs) -> dict:
        from unified_ai_client import call_ai
        from unified_ai_client.providers import script as script_module

        with patch.object(script_module, "_run_script", return_value={"text": "ok"}) as run:
            call_ai(provider="script", model="s.py", prompt="", messages=self._HISTORY,
                    max_retries=0, **kwargs)
        return run.call_args.args[1]

    # -- "none" on the wire -------------------------------------------------

    def test_anthropic_sends_type_none_beside_the_tools(self) -> None:
        payload = self._sent("anthropic", tools=self._tools, tool_choice="none")
        self.assertEqual(payload["tool_choice"], {"type": "none"})
        self.assertEqual([t["name"] for t in payload["tools"]], ["get_weather"])

    def test_anthropic_none_holds_under_every_thinking_mode(self) -> None:
        for thinking in (True, False, "default"):
            with self.subTest(thinking=thinking):
                payload = self._sent("anthropic", tools=self._tools,
                                     tool_choice="none", thinking=thinking)
                self.assertEqual(payload["tool_choice"], {"type": "none"})

    def test_compat_providers_send_the_none_field_beside_the_tools(self) -> None:
        for name in self._COMPAT_FIELD:
            with self.subTest(provider=name):
                payload = self._sent(name, tools=self._tools, tool_choice="none")
                self.assertEqual(payload["tool_choice"], "none")
                self.assertEqual(len(payload["tools"]), 1)

    def test_providers_without_the_field_leave_the_definitions_out(self) -> None:
        for name in self._OMITTED:
            with self.subTest(provider=name):
                payload = self._sent(name, tools=self._tools, tool_choice="none")
                self.assertNotIn("tools", payload)
                self.assertNotIn("tool_choice", payload)

    def test_the_history_still_travels_when_the_definitions_do_not(self) -> None:
        messages = self._sent("ollama", tools=self._tools, tool_choice="none")["messages"]
        self.assertEqual([m["role"] for m in messages], ["user", "assistant", "tool"])
        self.assertEqual(messages[1]["tool_calls"][0]["function"]["name"], "get_weather")
        self.assertEqual(messages[2]["tool_call_id"], "call_1")

    def test_google_sets_function_calling_mode_none_beside_the_tools(self) -> None:
        config = self._google_config(tools=self._tools, tool_choice="none")
        self.assertEqual(config.tool_config.function_calling_config.mode, "NONE")
        self.assertEqual(config.tools[0].function_declarations[0].name, "get_weather")

    def test_script_receives_the_field_and_the_tools(self) -> None:
        payload = self._script_payload(tools=self._tools, tool_choice="none")
        self.assertEqual(payload["tool_choice"], "none")
        self.assertEqual([t["name"] for t in payload["tools"]], ["get_weather"])
        self.assertEqual(self._script_payload()["tool_choice"], "auto")

    # -- nothing changes otherwise -------------------------------------------

    def test_auto_adds_nothing(self) -> None:
        for name in ("anthropic", *self._COMPAT_FIELD, *self._OMITTED):
            with self.subTest(provider=name):
                payload = self._sent(name, tools=self._tools)
                self.assertNotIn("tool_choice", payload)
                self.assertIn("tools", payload)
        self.assertIsNone(self._google_config(tools=self._tools).tool_config)

    def test_none_without_tools_adds_nothing(self) -> None:
        for name in ("anthropic", *self._COMPAT_FIELD, *self._OMITTED):
            with self.subTest(provider=name):
                payload = self._sent(name, tool_choice="none")
                self.assertNotIn("tool_choice", payload)
                self.assertNotIn("tools", payload)
        self.assertIsNone(self._google_config(tool_choice="none").tool_config)

    def test_a_tool_choice_in_extra_options_wins(self) -> None:
        payload = self._sent("anthropic", tools=self._tools, tool_choice="none",
                             extra_options={"tool_choice": {"type": "auto"}})
        self.assertEqual(payload["tool_choice"], {"type": "auto"})
        payload = self._sent("openai", tools=self._tools, tool_choice="none",
                             extra_options={"tool_choice": "auto"})
        self.assertEqual(payload["tool_choice"], "auto")

    # -- refusals -----------------------------------------------------------

    def test_a_value_other_than_auto_or_none_is_refused_before_sending(self) -> None:
        from unified_ai_client import call_ai
        from unified_ai_client.providers.anthropic import AnthropicProvider

        for value in ("required", "NONE", None, 1, True):
            with self.subTest(tool_choice=value), \
                    patch.object(AnthropicProvider, "_post") as post, \
                    self.assertRaises(ValueError):
                call_ai(provider="anthropic", model="claude-opus-5-5", prompt="hi",
                        tools=self._tools, tool_choice=value, max_retries=0)
            post.assert_not_called()

    def test_none_beside_web_search_is_refused_before_sending(self) -> None:
        from unified_ai_client import call_ai
        from unified_ai_client.providers.anthropic import AnthropicProvider

        with patch.object(AnthropicProvider, "_post") as post, \
                self.assertRaises(ValueError):
            call_ai(provider="anthropic", model="claude-opus-5-5", prompt="hi",
                    tools=self._tools, tool_choice="none", web_search=True,
                    max_retries=0)
        post.assert_not_called()


class TestAttachmentRefusalIsWordedOnce(FileFixtureCase):
    """A provider that promises a file class it cannot build says so one way.

    The three copies of this refusal had already drifted into two wordings,
    "builds no block for them" and "has no way to send them", which is the
    shape of divergence that produced the .mp3 bug in the first place.

    Each case widens SUPPORTED_FILE_TYPES past what the adapter's block builder
    can actually produce, which is the inconsistency the message exists to
    report, and then drives the real code path rather than the shared factory:
    a test that called the factory directly would pass even if no adapter used
    it.
    """

    # (provider, the class it is made to declare, a file of that class)
    _CASES = (
        ("groq", "document", ".pdf"),   # base OpenAiCompat builder: image + audio only
        ("anthropic", "audio", ".mp3"),  # Messages API has no audio block
        ("ollama", "document", ".pdf"),  # images[] carries images and audio only
    )

    def _refusal(self, name: str, declared: str, suffix: str) -> str:
        from unified_ai_client.exceptions import UnsupportedFileError

        cls = _provider_class_by_name(name)
        provider = cls(ProviderConfig()) if name == "ollama" else cls(
            ProviderConfig(), api_key="k"
        )
        widened = cls.SUPPORTED_FILE_TYPES | {declared}
        request = AiRequest(
            provider=name, model="m", prompt="hi", timeout=10,
            file_path=self.make(suffix),
        )
        with patch.object(cls, "SUPPORTED_FILE_TYPES", widened):
            with self.assertRaises(UnsupportedFileError) as ctx:
                provider.call(request)
        return str(ctx.exception)

    def test_the_three_adapters_word_it_identically(self) -> None:
        shapes = set()
        for name, declared, suffix in self._CASES:
            message = self._refusal(name, declared, suffix)
            with self.subTest(provider=name):
                self.assertIn(name, message)
                self.assertIn(declared, message)
            # Strip the parts that legitimately differ: the provider name, the
            # file class and the path. What is left is the wording itself.
            shapes.add(
                message.split("declares support for", 1)[1].split(declared, 1)[1]
                .split(":", 1)[0]
            )
        self.assertEqual(
            len(shapes), 1, f"the refusal is worded {len(shapes)} different ways: {shapes}"
        )


class TestPreloadAndUnloadStayPaired(unittest.TestCase):
    """preload_model and unload_model are two halves of model residency.

    Overriding one without the other leaves a model this library asked for and
    can no longer release, which is precisely what cleanup() exists to prevent.
    Now that preload_model is a concrete no-op, an adapter that overrides it is
    making a claim, and this is what checks the claim.
    """

    def test_only_the_residency_providers_override_preload(self) -> None:
        from unified_ai_client.providers.base import BaseProvider

        for name in _PROVIDER_CLASSES:
            with self.subTest(provider=name):
                cls = _provider_class_by_name(name)
                overrides = cls.preload_model is not BaseProvider.preload_model
                self.assertEqual(
                    overrides, cls.SUPPORTS_UNLOAD,
                    "preload_model and SUPPORTS_UNLOAD disagree about whether "
                    "this provider holds a model resident",
                )


class TestReasoningTokenSplit(unittest.TestCase):
    """The shared estimator must reproduce what the two copies produced."""

    def _split(self, content: str, reasoning: str, total: int) -> int:
        from unified_ai_client.providers.base import BaseProvider
        return BaseProvider._estimate_reasoning_tokens(content, reasoning, total)

    def test_it_matches_the_original_formula(self) -> None:
        for content, reasoning, total in (
            ("answer", "thinking hard", 100),
            ("a" * 900, "b" * 100, 250),
            ("", "only reasoning", 40),
        ):
            with self.subTest(total=total):
                total_chars = len(content) + len(reasoning)
                expected = max(1, round(len(reasoning) / (total_chars / total)))
                self.assertEqual(self._split(content, reasoning, total), expected)

    def test_no_trace_means_no_reasoning_tokens(self) -> None:
        self.assertEqual(self._split("answer", "", 100), 0)

    def test_a_trace_is_never_rounded_down_to_nothing(self) -> None:
        """0 would read as "the model did not think", which is a different claim."""
        self.assertEqual(self._split("a" * 100000, "x", 10), 1)

    def test_nothing_to_divide_is_zero_not_a_crash(self) -> None:
        self.assertEqual(self._split("answer", "trace", 0), 0)
