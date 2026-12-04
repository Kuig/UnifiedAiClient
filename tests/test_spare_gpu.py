"""spare_gpu and list_loaded_models(): a tool leaves its caller's model alone.

Offline tests intercept Ollama's transport at ``_get`` (``/api/ps``) and
``_post`` (``/api/show`` and the requests themselves), so no server is needed. The live tests at the end
pin what the design reads from Ollama's scheduler, and skip when Ollama is not
reachable.

Usage:
    python -m unittest tests.test_spare_gpu
"""
from __future__ import annotations

import sys
import time
import unittest
import urllib.error
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

_TESTS_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _TESTS_DIR.parent
for _path in (str(_PROJECT_ROOT), str(_TESTS_DIR)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

# Imported as a top-level module: unittest discovery puts tests/ on sys.path.
from test_providers import (  # noqa: E402
    ProviderRegistryIsolation,
    _first_ollama_embed_model,
    _first_ollama_model,
    _ollama_available,
)

from unified_ai_client import (  # noqa: E402
    ContextLengthError,
    NonRetryableHttpError,
    UnsupportedOperationError,
    call_ai,
    configure_provider,
    get_embeddings,
    list_loaded_models,
    preload_model,
    unload_model,
    warm_up,
)
from unified_ai_client import registry  # noqa: E402
from unified_ai_client.models import GpuPlan, LoadedModel  # noqa: E402
from unified_ai_client.providers import ollama  # noqa: E402
from unified_ai_client.providers.ollama import OllamaProvider, _model_key  # noqa: E402

_GB = 1024 ** 3


def _ps_entry(
    name: str, *, size: int = 4 * _GB, vram: int = 4 * _GB, ctx: int = 8192,
    digest: str | None = None,
) -> dict:
    """One /api/ps entry, shaped as Ollama returns it.

    The digest defaults to one per name, as on a real server: the weights
    cache is keyed by it, so two models sharing one would share their blobs.
    """
    return {
        "name": name, "model": name, "size": size, "size_vram": vram,
        "digest": digest or f"d-{name}", "context_length": ctx,
        "expires_at": "2026-12-03T10:15:30.123456789+01:00",
    }


class FakeOllama:
    """Answers /api/ps and /api/show from tables, and records every other POST.

    ``weights`` maps a model name to the blob its Modelfile is built ``FROM``;
    a name absent from it gets a blob of its own.
    """

    def __init__(self, ps: list[dict] | list[list[dict]],
                 weights: dict[str, str] | None = None,
                 post_errors: list[Exception] | None = None) -> None:
        # A list of lists is one /api/ps answer per call, the last one repeated.
        self._ps = ps if ps and isinstance(ps[0], list) else [ps]
        self._weights = weights or {}
        self._post_errors = list(post_errors or [])
        self.ps_calls = 0
        self.shows: list[str] = []
        self.posts: list[tuple[str, dict]] = []

    def get(self, endpoint: str, timeout: int) -> dict:
        if endpoint == "/api/ps":
            answer = self._ps[min(self.ps_calls, len(self._ps) - 1)]
            self.ps_calls += 1
            return {"models": answer}
        raise AssertionError(f"unexpected GET {endpoint}")

    def post(self, endpoint: str, payload: dict, timeout: int) -> dict:
        if endpoint == "/api/show":
            name = payload["model"]
            self.shows.append(name)
            blob = self._weights.get(name, "sha256-" + name.replace(":", "-"))
            return {"modelfile": f"# Modelfile\nFROM C:\\models\\blobs\\{blob}\n"}
        self.posts.append((endpoint, payload))
        if self._post_errors:
            raise self._post_errors.pop(0)
        if endpoint == "/api/embed":
            inputs = payload["input"]
            count = 1 if isinstance(inputs, str) else len(inputs)
            return {"embeddings": [[0.1, 0.2]] * count}
        if endpoint == "/api/generate":
            return {"response": "ok", "eval_count": 1}
        return {"message": {"content": "ok"}, "eval_count": 1}

    def patched(self):
        """Patch the Ollama class transport with this fake, as a context manager."""
        get = patch.object(OllamaProvider, "_get", side_effect=self.get)
        post = patch.object(OllamaProvider, "_post", side_effect=self.post)

        class _Both:
            def __enter__(inner):
                get.start()
                post.start()
                return self

            def __exit__(inner, *exc):
                post.stop()
                get.stop()

        return _Both()


def _loaded() -> set[tuple[str, str]]:
    return set(registry._LOADED_MODELS)


class TestListLoadedModels(ProviderRegistryIsolation):
    """list_loaded_models() on Ollama reads /api/ps into LoadedModel."""

    def test_fields_are_read_from_the_reply(self) -> None:
        fake = FakeOllama([_ps_entry("gemma4:12b", size=8 * _GB, vram=8 * _GB, ctx=32768,
                                     digest="abc")])
        with fake.patched():
            [model] = list_loaded_models("ollama")
        self.assertEqual(model.id, "gemma4:12b")
        self.assertEqual(model.provider, "ollama")
        self.assertEqual((model.size, model.vram), (8 * _GB, 8 * _GB))
        self.assertEqual(model.context_length, 32768)
        self.assertEqual(model.digest, "abc")
        self.assertEqual(
            model.expires_at,
            datetime(2026, 12, 3, 10, 15, 30, 123456, tzinfo=timezone(timedelta(hours=1))),
        )

    def test_placement_covers_gpu_cpu_and_split(self) -> None:
        for vram, expected in ((4 * _GB, "gpu"), (0, "cpu"), (1 * _GB, "split")):
            with self.subTest(vram=vram):
                self.assertEqual(
                    LoadedModel(id="m", provider="ollama", size=4 * _GB, vram=vram).placement,
                    expected,
                )
        self.assertIsNone(LoadedModel(id="m", provider="ollama").placement)

    def test_a_field_the_server_left_out_is_none(self) -> None:
        fake = FakeOllama([{"model": "m:latest"}])
        with fake.patched():
            [model] = list_loaded_models("ollama")
        self.assertEqual(model, LoadedModel(id="m:latest", provider="ollama"))

    def test_a_cpu_model_reports_zero_vram_not_none(self) -> None:
        fake = FakeOllama([_ps_entry("m:latest", vram=0)])
        with fake.patched():
            [model] = list_loaded_models("ollama")
        self.assertEqual((model.vram, model.placement), (0, "cpu"))

    def test_an_error_propagates_rather_than_reading_as_empty(self) -> None:
        with patch.object(OllamaProvider, "_get", side_effect=urllib.error.URLError("down")):
            with self.assertRaises(urllib.error.URLError):
                list_loaded_models("ollama")

    def test_a_model_this_process_loaded_is_owned(self) -> None:
        """Recorded as the caller wrote it, found under the name /api/ps uses."""
        fake = FakeOllama([_ps_entry("gemma4:latest"), _ps_entry("caller:latest")])
        with fake.patched():
            call_ai("ollama", "Gemma4", "hi")
            owned = {m.id: m.owned for m in list_loaded_models("ollama")}
        self.assertEqual(owned, {"gemma4:latest": True, "caller:latest": False})

    def test_a_model_only_reused_is_not_owned(self) -> None:
        fake = FakeOllama([_ps_entry("gemma4:latest")])
        with fake.patched():
            call_ai("ollama", "gemma4", "hi", spare_gpu=True)
            [model] = list_loaded_models("ollama")
        self.assertIs(model.owned, False)

    def test_an_unloaded_model_is_no_longer_owned(self) -> None:
        fake = FakeOllama([_ps_entry("gemma4:latest")])
        with fake.patched():
            call_ai("ollama", "gemma4", "hi")
            unload_model("ollama", "gemma4")
            [model] = list_loaded_models("ollama")
        self.assertIs(model.owned, False)

    def test_names_compare_as_the_server_lists_them(self) -> None:
        self.assertEqual(_model_key("Gemma4"), "gemma4:latest")
        self.assertEqual(_model_key("gemma4:12b"), "gemma4:12b")
        self.assertEqual(_model_key("hf.co/user/model"), "hf.co/user/model:latest")
        self.assertEqual(_model_key("hf.co/user/model:Q4_K_M"), "hf.co/user/model:q4_k_m")
        self.assertEqual(_model_key("localhost:5000/m"), "localhost:5000/m:latest")


class TestSpareGpuChat(ProviderRegistryIsolation):
    """call_ai(spare_gpu=True) against Ollama, one case per plan."""

    def _call(self, fake: FakeOllama, model: str = "gemma4", **kwargs):
        with fake.patched():
            call_ai("ollama", model, "hi", spare_gpu=True, retry_base_delay=0, **kwargs)
        return fake.posts

    def test_nothing_resident_loads_normally(self) -> None:
        configure_provider("ollama", keep_alive="10m")
        [(endpoint, payload)] = self._call(FakeOllama([]))
        self.assertEqual(endpoint, "/api/chat")
        self.assertNotIn("num_gpu", payload["options"])
        self.assertEqual(payload["keep_alive"], "10m")
        self.assertIn(("ollama", "gemma4"), _loaded())

    def test_another_model_on_the_gpu_sends_this_one_to_the_cpu(self) -> None:
        configure_provider("ollama", keep_alive="10m", context_size=4096, num_gpu=99)
        [(_, payload)] = self._call(FakeOllama([_ps_entry("caller:latest")]))
        self.assertEqual(payload["options"]["num_gpu"], 0)
        self.assertEqual(payload["options"]["num_ctx"], 4096)
        self.assertEqual(payload["keep_alive"], "10m")
        self.assertIn(("ollama", "gemma4"), _loaded())

    def test_another_model_on_the_cpu_leaves_the_gpu_free(self) -> None:
        [(_, payload)] = self._call(FakeOllama([_ps_entry("other:latest", vram=0)]))
        self.assertNotIn("num_gpu", payload["options"])

    def test_a_resident_model_is_reused_as_it_is(self) -> None:
        configure_provider(
            "ollama", keep_alive="10m", context_size=32768, num_thread=8, num_gpu=99,
            repeat_penalty=1.1,
        )
        fake = FakeOllama([_ps_entry("gemma4:latest", ctx=8192)])
        with self.assertLogs("unified_ai_client.providers.ollama", "WARNING") as logs:
            [(_, payload)] = self._call(fake, temperature=0.2)
        self.assertEqual(
            payload["options"], {"num_ctx": 8192, "repeat_penalty": 1.1, "temperature": 0.2}
        )
        self.assertNotIn("keep_alive", payload)
        self.assertIn("8192", logs.output[0])
        self.assertNotIn(("ollama", "gemma4"), _loaded())

    def test_cleanup_does_not_release_a_model_it_only_reused(self) -> None:
        fake = FakeOllama([_ps_entry("gemma4:latest")])
        self._call(fake)
        with fake.patched():
            registry.cleanup()
        unloads = [p for e, p in fake.posts[1:] if p.get("keep_alive") == 0]
        self.assertEqual(unloads, [])

    def test_a_tag_built_on_the_same_weights_is_the_same_instance(self) -> None:
        """A custom Modelfile over the caller's model shares its instance."""
        fake = FakeOllama(
            [_ps_entry("gemma4:e2b", ctx=4096)],
            weights={"gemma4:e2b": "sha256-w", "my-tool": "sha256-w"},
        )
        [(_, payload)] = self._call(fake, model="my-tool")
        self.assertEqual(payload["options"], {"num_ctx": 4096})
        self.assertNotIn("keep_alive", payload)
        self.assertEqual(fake.shows, ["my-tool", "gemma4:e2b"])
        self.assertNotIn(("ollama", "my-tool"), _loaded())

    def test_other_weights_are_another_model(self) -> None:
        fake = FakeOllama([_ps_entry("caller:latest")])
        [(_, payload)] = self._call(fake)
        self.assertEqual(payload["options"]["num_gpu"], 0)

    def test_a_model_the_server_does_not_know_matches_nothing(self) -> None:
        not_found = NonRetryableHttpError(
            "http://localhost:11434/api/show", 404, "model not found", None, "{}"
        )
        fake = FakeOllama([_ps_entry("caller:latest")])
        real_post = fake.post

        def post(endpoint, payload, timeout):
            if endpoint == "/api/show" and payload["model"] == "gemma4":
                raise not_found
            return real_post(endpoint, payload, timeout)

        with patch.object(OllamaProvider, "_get", side_effect=fake.get), \
                patch.object(OllamaProvider, "_post", side_effect=post):
            call_ai("ollama", "gemma4", "hi", spare_gpu=True)
        self.assertEqual(fake.posts[0][1]["options"]["num_gpu"], 0)

    def test_each_attempt_plans_again(self) -> None:
        """The first attempt plans a CPU load and fails; by the retry it is resident."""
        fake = FakeOllama(
            [[_ps_entry("caller:latest")], [_ps_entry("gemma4:latest", vram=0, ctx=2048)]],
            post_errors=[urllib.error.URLError("reset")],
        )
        posts = self._call(fake, max_retries=1)
        self.assertEqual(fake.ps_calls, 2)
        self.assertEqual(posts[0][1]["options"]["num_gpu"], 0)
        self.assertEqual(posts[1][1]["options"], {"num_ctx": 2048})

    def test_a_failed_ps_never_falls_back_to_a_plain_load(self) -> None:
        with patch.object(OllamaProvider, "_get", side_effect=urllib.error.URLError("down")), \
                patch.object(OllamaProvider, "_post") as post:
            with self.assertRaises(urllib.error.URLError):
                call_ai("ollama", "gemma4", "hi", spare_gpu=True, max_retries=1,
                        retry_base_delay=0)
        post.assert_not_called()

    def test_the_generate_endpoint_follows_the_plan_too(self) -> None:
        configure_provider("ollama", use_generate=True)
        [(endpoint, payload)] = self._call(FakeOllama([_ps_entry("caller:latest")]))
        self.assertEqual(endpoint, "/api/generate")
        self.assertEqual(payload["options"]["num_gpu"], 0)

    def test_the_response_says_what_was_done(self) -> None:
        cases = (
            ([], "load"),
            ([_ps_entry("caller:latest")], "cpu"),
            ([_ps_entry("gemma4:latest")], "reuse"),
        )
        for ps, expected in cases:
            with self.subTest(expected=expected), FakeOllama(ps).patched():
                response = call_ai("ollama", "gemma4", "hi", spare_gpu=True)
                self.assertEqual(response.spare_gpu, expected)
        with FakeOllama([]).patched():
            self.assertIsNone(call_ai("ollama", "gemma4", "hi").spare_gpu)

    def test_the_response_reports_the_attempt_that_answered(self) -> None:
        fake = FakeOllama(
            [[_ps_entry("caller:latest")], [_ps_entry("gemma4:latest", vram=0)]],
            post_errors=[urllib.error.URLError("reset")],
        )
        with fake.patched():
            response = call_ai("ollama", "gemma4", "hi", spare_gpu=True,
                               max_retries=1, retry_base_delay=0)
        self.assertEqual(response.spare_gpu, "reuse")

    def test_a_resident_models_weights_are_asked_once(self) -> None:
        """Cached by digest: the blobs a digest names never change."""
        fake = FakeOllama([_ps_entry("gemma4:e2b")],
                          weights={"gemma4:e2b": "sha256-w", "my-tool": "sha256-x"})
        self._call(fake, model="my-tool")
        self._call(fake, model="my-tool")
        self.assertEqual(fake.shows, ["my-tool", "gemma4:e2b", "my-tool"])

    def test_a_plan_names_a_known_action(self) -> None:
        with self.assertRaises(ValueError):
            GpuPlan("gpu")

    def test_without_the_flag_nothing_is_asked(self) -> None:
        fake = FakeOllama([_ps_entry("caller:latest")])
        with fake.patched():
            call_ai("ollama", "gemma4", "hi")
        self.assertEqual(fake.ps_calls, 0)
        self.assertNotIn("num_gpu", fake.posts[0][1]["options"])
        self.assertIn(("ollama", "gemma4"), _loaded())


class TestSpareGpuEmbeddings(ProviderRegistryIsolation):
    """get_embeddings(spare_gpu=True): the same plans on /api/embed."""

    def test_reuse_sends_the_resident_context_and_no_keep_alive(self) -> None:
        configure_provider("ollama", keep_alive="10m")
        fake = FakeOllama([_ps_entry("bge-m3:latest", ctx=8192)])
        with fake.patched():
            get_embeddings("ollama", "bge-m3", ["a", "b"], spare_gpu=True,
                           extra_options={"num_gpu": 0, "context_size": 512})
        [(_, payload)] = fake.posts
        self.assertEqual(payload["options"], {"num_ctx": 8192})
        self.assertNotIn("keep_alive", payload)
        self.assertNotIn(("ollama", "bge-m3"), _loaded())

    def test_cpu_load_replaces_a_caller_num_gpu(self) -> None:
        fake = FakeOllama([_ps_entry("caller:latest")])
        with fake.patched():
            get_embeddings("ollama", "bge-m3", ["a"], spare_gpu=True,
                           extra_options={"num_gpu": 99})
        self.assertEqual(fake.posts[0][1]["options"], {"num_gpu": 0})
        self.assertIn(("ollama", "bge-m3"), _loaded())

    def test_each_batch_is_planned_on_its_own(self) -> None:
        fake = FakeOllama([[], [_ps_entry("bge-m3:latest")]])
        with fake.patched():
            get_embeddings("ollama", "bge-m3", ["a", "b"], batch_size=1, spare_gpu=True)
        self.assertEqual(fake.ps_calls, 2)


class TestSpareGpuWarmUpAndPreload(ProviderRegistryIsolation):
    """warm_up() and preload_model() load nothing that is already there."""

    def test_warm_up_of_a_resident_model_sends_nothing(self) -> None:
        fake = FakeOllama([_ps_entry("gemma4:latest")])
        with fake.patched():
            self.assertIs(warm_up("ollama", "gemma4", spare_gpu=True), True)
        self.assertEqual(fake.posts, [])
        self.assertNotIn(("ollama", "gemma4"), _loaded())

    def test_warm_up_loads_on_the_cpu_beside_a_gpu_model(self) -> None:
        configure_provider("ollama", keep_alive="10m")
        fake = FakeOllama([_ps_entry("caller:latest")])
        with fake.patched():
            self.assertIs(warm_up("ollama", "gemma4", spare_gpu=True), True)
        [(endpoint, payload)] = fake.posts
        self.assertEqual(endpoint, "/api/chat")
        self.assertEqual(payload["options"], {"num_gpu": 0})
        self.assertEqual(payload["keep_alive"], "10m")
        self.assertIn(("ollama", "gemma4"), _loaded())

    def test_warm_up_refusal_is_logged_not_raised(self) -> None:
        with self.assertLogs("unified_ai_client.client", "WARNING"):
            self.assertIs(warm_up("lmstudio", "m", spare_gpu=True), False)

    def test_preload_of_a_resident_model_sends_nothing(self) -> None:
        fake = FakeOllama([_ps_entry("gemma4:latest")])
        with fake.patched():
            preload_model("ollama", "gemma4", spare_gpu=True)
        self.assertEqual(fake.posts, [])
        self.assertNotIn(("ollama", "gemma4"), _loaded())

    def test_preload_of_an_embedding_model_falls_back_on_the_cpu(self) -> None:
        no_chat = NonRetryableHttpError(
            "http://localhost:11434/api/chat", 400, '"bge-m3" does not support chat',
            None, '{"error": "\\"bge-m3\\" does not support chat"}',
        )
        fake = FakeOllama([_ps_entry("caller:latest")], post_errors=[no_chat])
        with fake.patched():
            preload_model("ollama", "bge-m3", spare_gpu=True)
        self.assertEqual([e for e, _ in fake.posts], ["/api/chat", "/api/embed"])
        self.assertEqual(fake.posts[1][1]["options"], {"num_gpu": 0})

    def test_preload_refuses_before_registering_anything(self) -> None:
        with self.assertRaises(UnsupportedOperationError):
            preload_model("llamacpp", "m", context_size=4096, spare_gpu=True)
        self.assertNotIn("llamacpp", registry._PROVIDER_CONFIGS)


class TestSpareGpuOwnedInstance(ProviderRegistryIsolation):
    """A reuse sends back the load options of an instance this process loaded.

    The scheduler resolves a load option left out to the server default, not to
    the instance's value, so a reuse that dropped the num_batch this process
    had loaded with reloaded the instance, onto the GPU and with the default
    keep_alive: the second request of any batched workload.
    """

    _EMBED_OPTIONS = {"context_size": 8192, "num_batch": 8192, "keep_alive": "1m",
                      "truncate": False}

    def _key(self, model: str) -> tuple[str, str]:
        return (OllamaProvider.DEFAULT_URL, _model_key(model))

    def test_a_second_embedding_batch_keeps_the_instance_it_loaded(self) -> None:
        fake = FakeOllama([
            [_ps_entry("caller:latest")],
            [_ps_entry("caller:latest"), _ps_entry("bge-m3:latest", vram=0, ctx=8192)],
        ])
        with fake.patched():
            for _ in range(2):
                get_embeddings("ollama", "bge-m3", ["a", "b"], spare_gpu=True,
                               extra_options=self._EMBED_OPTIONS)
        (_, first), (_, second) = fake.posts
        self.assertEqual(first["options"], {"num_ctx": 8192, "num_batch": 8192, "num_gpu": 0})
        self.assertEqual(first["keep_alive"], "1m")
        self.assertEqual(second["options"], {"num_ctx": 8192, "num_batch": 8192})
        self.assertNotIn("keep_alive", second)

    def test_a_chat_model_keeps_its_configured_load_options(self) -> None:
        configure_provider("ollama", num_batch=4096, num_thread=8, context_size=4096)
        fake = FakeOllama([
            [_ps_entry("caller:latest")],
            [_ps_entry("caller:latest"), _ps_entry("gemma4:latest", vram=0, ctx=4096)],
        ])
        with fake.patched():
            call_ai("ollama", "gemma4", "hi", spare_gpu=True)
            response = call_ai("ollama", "gemma4", "hi", spare_gpu=True)
        self.assertEqual(response.spare_gpu, "reuse")
        self.assertEqual(fake.posts[1][1]["options"],
                         {"num_ctx": 4096, "num_batch": 4096, "num_thread": 8})

    def test_a_plain_preload_counts_as_loaded_by_this_process(self) -> None:
        fake = FakeOllama([_ps_entry("gemma4:latest", ctx=2048)])
        with fake.patched():
            preload_model("ollama", "gemma4", extra_options={"num_batch": 1024})
            call_ai("ollama", "gemma4", "hi", spare_gpu=True)
        self.assertEqual(fake.posts[1][1]["options"], {"num_ctx": 2048, "num_batch": 1024})

    def test_the_resident_context_wins_over_the_recorded_one(self) -> None:
        """/api/ps is the instance as the server holds it; the record a fallback."""
        ollama._LOAD_OPTIONS[self._key("gemma4")] = {"num_ctx": 4096, "num_batch": 512}
        for ctx, expected in ((8192, 8192), (None, 4096)):
            entry = _ps_entry("gemma4:latest")
            entry["context_length"] = ctx
            fake = FakeOllama([entry])
            with self.subTest(ps_context=ctx), fake.patched():
                call_ai("ollama", "gemma4", "hi", spare_gpu=True)
                self.assertEqual(fake.posts[0][1]["options"],
                                 {"num_ctx": expected, "num_batch": 512})

    def test_another_requested_value_gives_way_with_a_warning(self) -> None:
        ollama._LOAD_OPTIONS[self._key("bge-m3")] = {"num_batch": 8192}
        fake = FakeOllama([_ps_entry("bge-m3:latest", vram=0, ctx=8192)])
        with fake.patched(), \
                self.assertLogs("unified_ai_client.providers.ollama", "WARNING") as logs:
            get_embeddings("ollama", "bge-m3", ["a"], spare_gpu=True,
                           extra_options={"num_batch": 2048})
        self.assertEqual(fake.posts[0][1]["options"], {"num_ctx": 8192, "num_batch": 8192})
        self.assertIn("num_batch 8192 instead of 2048", logs.output[0])

    def test_an_instance_another_process_loaded_gets_no_load_option(self) -> None:
        fake = FakeOllama([_ps_entry("gemma4:latest", ctx=8192)])
        with fake.patched():
            call_ai("ollama", "gemma4", "hi", spare_gpu=True,
                    extra_options={"num_batch": 4096})
        self.assertEqual(fake.posts[0][1]["options"], {"num_ctx": 8192})
        self.assertNotIn(self._key("gemma4"), ollama._LOAD_OPTIONS, "a reuse loads nothing")

    def test_an_unloaded_model_is_no_longer_restored(self) -> None:
        fake = FakeOllama([_ps_entry("gemma4:latest", ctx=8192)])
        with fake.patched():
            call_ai("ollama", "gemma4", "hi", extra_options={"num_batch": 4096})
            unload_model("ollama", "gemma4")
            call_ai("ollama", "gemma4", "hi", spare_gpu=True)
        self.assertNotIn(self._key("gemma4"), ollama._LOAD_OPTIONS)
        self.assertEqual(fake.posts[-1][1]["options"], {"num_ctx": 8192})

    def test_a_refused_input_still_records_the_load(self) -> None:
        """The scheduler loads the model before the runner refuses the input."""
        too_long = NonRetryableHttpError(
            "http://localhost:11434/api/embed", 413,
            "the input length exceeds the context length", None, "{}",
        )
        fake = FakeOllama([_ps_entry("caller:latest")], post_errors=[too_long])
        with fake.patched(), self.assertRaises(ContextLengthError) as ctx:
            get_embeddings("ollama", "bge-m3", ["long"], spare_gpu=True,
                           extra_options=self._EMBED_OPTIONS)
        self.assertEqual(ctx.exception.code, 413)
        self.assertEqual(ollama._LOAD_OPTIONS[self._key("bge-m3")],
                         {"num_ctx": 8192, "num_batch": 8192})

    def test_a_transport_error_records_nothing(self) -> None:
        reset = urllib.error.URLError("reset")
        fake = FakeOllama([], post_errors=[reset, reset])
        with fake.patched(), self.assertRaises(urllib.error.URLError):
            call_ai("ollama", "gemma4", "hi", extra_options={"num_batch": 4096},
                    max_retries=1, retry_base_delay=0)
        self.assertNotIn(self._key("gemma4"), ollama._LOAD_OPTIONS)

    def test_a_tag_on_the_same_weights_finds_the_options_of_the_resident(self) -> None:
        fake = FakeOllama(
            [_ps_entry("gemma4:e2b", ctx=4096)],
            weights={"gemma4:e2b": "sha256-w", "my-tool": "sha256-w"},
        )
        with fake.patched():
            call_ai("ollama", "gemma4:e2b", "hi", extra_options={"num_thread": 6})
            call_ai("ollama", "my-tool", "hi", spare_gpu=True)
        self.assertEqual(fake.posts[1][1]["options"], {"num_ctx": 4096, "num_thread": 6})

    def test_another_server_has_its_own_record(self) -> None:
        ollama._LOAD_OPTIONS[("http://gpu-box:11434", "gemma4:latest")] = {"num_batch": 4096}
        fake = FakeOllama([_ps_entry("gemma4:latest", ctx=8192)])
        with fake.patched():
            call_ai("ollama", "gemma4", "hi", spare_gpu=True)
        self.assertEqual(fake.posts[0][1]["options"], {"num_ctx": 8192})


class TestSpareGpuOtherProviders(ProviderRegistryIsolation):
    """Refused where it cannot be honoured, a no-op in the cloud, a field for a script."""

    def test_a_non_bool_is_refused(self) -> None:
        with self.assertRaises(ValueError):
            call_ai("ollama", "m", "hi", spare_gpu="yes")

    def test_local_servers_without_a_placement_control_are_refused_unsent(self) -> None:
        with patch("urllib.request.urlopen", side_effect=AssertionError("sent")):
            for name in ("lmstudio", "llamacpp"):
                with self.subTest(provider=name):
                    with self.assertRaises(UnsupportedOperationError):
                        call_ai(name, "m", "hi", spare_gpu=True)
                    with self.assertRaises(UnsupportedOperationError):
                        get_embeddings(name, "m", ["a"], spare_gpu=True)

    def test_a_cloud_provider_sends_the_same_payload(self) -> None:
        from unified_ai_client.providers.openai import OpenAiProvider

        configure_provider("openai", url="http://gateway.invalid")
        reply = {"choices": [{"message": {"content": "ok"}}], "usage": {}}
        payloads: list[dict] = []
        with patch.object(OpenAiProvider, "_post",
                          side_effect=lambda e, p, t: payloads.append(p) or reply), \
                patch.object(OpenAiProvider, "_get", side_effect=AssertionError("GET")):
            call_ai("openai", "gpt-x", "hi")
            call_ai("openai", "gpt-x", "hi", spare_gpu=True)
        self.assertEqual(payloads[0], payloads[1])

    def test_a_cloud_provider_reports_remote(self) -> None:
        from unified_ai_client.providers.openai import OpenAiProvider

        configure_provider("openai", url="http://gateway.invalid")
        reply = {"choices": [{"message": {"content": "ok"}}], "usage": {}}
        with patch.object(OpenAiProvider, "_post", return_value=reply):
            response = call_ai("openai", "gpt-x", "hi", spare_gpu=True)
        self.assertEqual(response.spare_gpu, "remote")

    def test_a_script_reports_its_own_outcome(self) -> None:
        """Its value wins; left out it is delegated; an unknown one is dropped."""
        cases = (({"spare_gpu": "reuse"}, "reuse"), ({}, "delegated"),
                 ({"spare_gpu": "gpu"}, "delegated"))
        for extra, expected in cases:
            with self.subTest(reply=extra),                     patch("unified_ai_client.providers.script._run_script",
                          return_value={"text": "ok", **extra}),                     patch("unified_ai_client.providers.script._resolve_interpreter",
                          return_value=["tool"]):
                if extra.get("spare_gpu") == "gpu":
                    with self.assertLogs("unified_ai_client.providers.script", "WARNING"):
                        response = call_ai("script", "tool.py", "hi", spare_gpu=True)
                else:
                    response = call_ai("script", "tool.py", "hi", spare_gpu=True)
                self.assertEqual(response.spare_gpu, expected)

    def test_a_script_outcome_is_ignored_unless_asked(self) -> None:
        with patch("unified_ai_client.providers.script._run_script",
                   return_value={"text": "ok", "spare_gpu": "reuse"}),                 patch("unified_ai_client.providers.script._resolve_interpreter",
                      return_value=["tool"]):
            self.assertIsNone(call_ai("script", "tool.py", "hi").spare_gpu)

    def test_a_script_receives_the_flag(self) -> None:
        sent: list[dict] = []

        def run(cmd, payload, timeout):
            sent.append(payload)
            return {"text": "ok"} if payload["mode"] == "generate" else {"embedding": [1.0]}

        with patch("unified_ai_client.providers.script._run_script", side_effect=run), \
                patch("unified_ai_client.providers.script._resolve_interpreter",
                      return_value=["tool"]):
            call_ai("script", "tool.py", "hi")
            call_ai("script", "tool.py", "hi", spare_gpu=True)
            get_embeddings("script", "tool.py", ["a"])
            get_embeddings("script", "tool.py", ["a"], spare_gpu=True)
            warm_up("script", "tool.py", spare_gpu=True)
            preload_model("script", "tool.py", spare_gpu=True)
        self.assertIs(sent[0]["spare_gpu"], False)
        self.assertIs(sent[1]["spare_gpu"], True)
        self.assertEqual(sent[2], {"mode": "embed", "text": "a"})
        self.assertIs(sent[3]["spare_gpu"], True)
        self.assertEqual([(p["mode"], p["spare_gpu"]) for p in sent[4:]],
                         [("warm_up", True), ("preload", True)])


class TestSpareGpuLive(ProviderRegistryIsolation):
    """What the design reads from Ollama's scheduler, checked on a real server.

    Two behaviours are taken from server/sched.go rather than from the API
    documentation: a request that leaves ``num_gpu`` unset and sends the
    resident ``num_ctx`` back is served by the resident instance without a
    reload, and a request without ``keep_alive`` leaves that instance's
    residency as it was. A reload would show as an ``expires_at`` reset to the
    server's five-minute default.
    """

    def setUp(self) -> None:
        super().setUp()
        if not _ollama_available():
            self.skipTest("Ollama not reachable at localhost:11434")
        self._model = _first_ollama_model()
        if not self._model:
            self.skipTest("No chat-capable Ollama models installed")

    def tearDown(self) -> None:
        from unified_ai_client import unload_model
        unload_model("ollama", self._model)
        super().tearDown()

    def _resident(self) -> LoadedModel | None:
        key = _model_key(self._model)
        return next((m for m in list_loaded_models("ollama") if _model_key(m.id) == key), None)

    def test_a_reused_model_keeps_its_context_and_residency(self) -> None:
        from unified_ai_client import get_provider

        get_provider("ollama").preload_model(self._model, "30m", context_size=4096)
        before = self._resident()
        self.assertIsNotNone(before, "the preloaded model must be listed")
        self.assertEqual(before.context_length, 4096)

        response = call_ai("ollama", self._model, "Say OK.", max_tokens=1, spare_gpu=True,
                           extra_options={"context_size": 2048})
        self.assertEqual(response.spare_gpu, "reuse")
        after = self._resident()
        self.assertIsNotNone(after)
        self.assertIs(after.owned, False, "preloaded behind the library's back")
        self.assertEqual(after.context_length, 4096)
        self.assertEqual(after.placement, before.placement)
        remaining = after.expires_at - datetime.now(timezone.utc)
        self.assertGreater(remaining, timedelta(minutes=25), "reloaded, or keep_alive reset")

    def test_a_tag_on_the_same_weights_reuses_the_instance(self) -> None:
        """Needs two installed tags built from the same blobs; skipped otherwise."""
        from unified_ai_client import get_provider

        provider = get_provider("ollama")
        names = [m.id for m in provider.list_models()]
        groups: dict[frozenset[str], list[str]] = {}
        for name in names:
            weights = provider._weights(name)
            if weights:
                groups.setdefault(weights, []).append(name)
        pair = next((g for g in groups.values() if len(g) > 1), None)
        if pair is None:
            self.skipTest("No two installed tags share their weights")
        base, other = pair[0], pair[1]
        try:
            provider.preload_model(base, "30m")
            call_ai("ollama", other, "Say OK.", max_tokens=1, spare_gpu=True)
            loaded = list_loaded_models("ollama")
            self.assertEqual([m.id for m in loaded if m.id in pair], [base])
            remaining = loaded[0].expires_at - datetime.now(timezone.utc)
            self.assertGreater(remaining, timedelta(minutes=25), "reloaded")
        finally:
            from unified_ai_client import unload_model
            unload_model("ollama", base)
            unload_model("ollama", other)

    def test_a_model_loaded_on_the_cpu_stays_there(self) -> None:
        from unified_ai_client import get_provider

        get_provider("ollama").preload_model(self._model, "5m", extra_options={"num_gpu": 0})
        time.sleep(0.5)
        self.assertEqual(self._resident().placement, "cpu")
        call_ai("ollama", self._model, "Say OK.", max_tokens=1, spare_gpu=True)
        self.assertEqual(self._resident().placement, "cpu")


class TestSpareGpuOwnedLive(ProviderRegistryIsolation):
    """An embedding instance this process loaded on the CPU stays as it was loaded.

    The case that found the bug: a chat model holds the GPU, a tool embeds in
    batches with its own ``num_batch``. The first batch loads the embedding
    model on the CPU; the second, a reuse, used to drop ``num_batch``, which
    the scheduler resolves to its default and so reloaded the instance onto
    the GPU with the default batch, refusing an input over 2048 tokens.
    """

    _OPTIONS = {"context_size": 8192, "num_batch": 8192, "keep_alive": "1m",
                "truncate": False}

    def setUp(self) -> None:
        super().setUp()
        if not _ollama_available():
            self.skipTest("Ollama not reachable at localhost:11434")
        self._chat = _first_ollama_model()
        self._embed = _first_ollama_embed_model()
        if not self._chat or not self._embed:
            self.skipTest("Needs a chat model and an embedding model")
        # An earlier live test may have left either resident, on the GPU: the
        # first batch must find the embedding model absent to load it itself.
        self._unload()

    def tearDown(self) -> None:
        self._unload()
        super().tearDown()

    def _unload(self) -> None:
        for model in (self._chat, self._embed):
            unload_model("ollama", model)

    def _resident(self, model: str) -> LoadedModel | None:
        key = _model_key(model)
        return next((m for m in list_loaded_models("ollama") if _model_key(m.id) == key), None)

    def test_a_second_batch_keeps_the_cpu_instance_it_loaded(self) -> None:
        from unified_ai_client import get_provider

        provider = get_provider("ollama")
        context = provider._model_info(
            self._embed, provider._post("/api/show", {"model": self._embed}, 30)
        ).context_length
        if not context or context < 4096:
            self.skipTest(f"'{self._embed}' has too short a context for the long input")
        provider.preload_model(self._chat, "10m")
        if (self._resident(self._chat).vram or 0) <= 0:
            self.skipTest("The chat model did not load on a GPU")

        get_embeddings("ollama", self._embed, ["short"], spare_gpu=True,
                       extra_options=self._OPTIONS)
        first = self._resident(self._embed)
        self.assertEqual(first.placement, "cpu")

        # About 3000 tokens: over the default batch, within the 8192 loaded.
        [vector] = get_embeddings("ollama", self._embed, ["hello " * 3000], spare_gpu=True,
                                  extra_options=self._OPTIONS)
        self.assertTrue(vector)
        second = self._resident(self._embed)
        self.assertEqual(second.placement, "cpu", "reloaded onto the GPU")
        self.assertEqual(second.size, first.size, "reloaded with other load options")
        self.assertLess(second.expires_at - datetime.now(timezone.utc), timedelta(minutes=2),
                        "reloaded with the default keep_alive")


if __name__ == "__main__":
    unittest.main()
