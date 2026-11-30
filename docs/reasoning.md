# Thinking and Reasoning

## Asking a model to think

```python
response = call_ai(
    provider="google",
    model="gemini-2.5-pro",
    prompt="What is the best sorting algorithm and why?",
    thinking=True,
)
print(response.text)            # Final answer
print(response.reasoning_text)  # Thinking process
```

`thinking` takes three values, and they set **how much** the model reasons, never whether
the trace comes back:

- `False` asks for the lowest level the model accepts: none where reasoning can be
  switched off, the floor where it cannot.
- `True` asks for a level above the model's default, where the provider has a
  gradation. Anthropic is capped at `high`, never `xhigh` or `max`, which burn tokens.
- `"default"` (the default) leaves the decision to the provider.

The trace is **always requested**, whatever the value, wherever the provider can return
it. Models think even when told not to (Gemini does, and Opus 5.5 cannot stop), so a
trace requested only for `True` would silently go missing. `reasoning_text` is filled
whenever the model returned one.

Where accepted values differ from model to model, the adapter looks them up in a table
keyed by model family, and a model name it does not know gets `none` for `False` and
`high` for `True`.

| Provider | `True` | `False` | `"default"` |
|---|---|---|---|
| `google` | `thinking_level: HIGH` on Gemini 3 and later and on the `-latest` aliases, `thinking_budget: 24576` on 2.5 | the line's floor: `MINIMAL` on 3, 3.5 and 3.6 Flash and every 3.x Flash-Lite, `LOW` on Pro, 3.7 Flash and later, and Gemini 4; budget `0` on 2.5 Flash, `128` on 2.5 Pro, which cannot switch thinking off | provider default |
| `anthropic` | `{"type": "adaptive"}` plus `output_config.effort: "high"` on Claude 4.6 and later, `{"type": "enabled", "budget_tokens": N}` below | `{"type": "disabled"}` on 4.6 and later; `between_tools` on Sonnet 5.5; on Opus 5.5, Fable and Mythos, which cannot switch thinking off, `adaptive` with `effort: "low"`; below 4.6 the field is omitted, which is already off | the field is omitted below Claude 5; from Claude 5 on, which thinks by default, `{"type": "adaptive"}` is sent only to ask for the trace |
| `openai` | `reasoning_effort: "high"` | `none` on GPT-5.1 and later, `minimal` on GPT-5, `low` on the o-series and GPT-6 | field omitted |
| `mistral` | `reasoning_effort: "high"` | `low` on Large 4, `none` elsewhere | field omitted |
| `xai` | `xhigh` on Grok 4.6 and 4.7 (default `high`), `high` elsewhere | `none` on Grok 4.3, `low` on 4.5 to 4.7 and Grok 3 Mini, which cannot switch reasoning off | field omitted |
| `groq` | `high` on GPT-OSS, `default` on Qwen, which has no other "on" value | `low` on GPT-OSS, `none` on Qwen | field omitted |
| `cohere` | `reasoning_effort: "high"` | `reasoning_effort: "none"` | field omitted |
| `ollama` | `think: true`, on `/api/chat` and on `/api/generate` alike | `think: false` | field omitted (a thinking model thinks, and the trace still arrives) |
| `llamacpp` | `reasoning_effort: "high"` plus `chat_template_kwargs: {"enable_thinking": true}` | `reasoning_effort: "none"` plus `chat_template_kwargs: {"enable_thinking": false}` | fields omitted |
| `meta`, `lmstudio` | no documented reasoning control in the API; the value is ignored | ignored | ignored |

In the `anthropic` row, `display: "summarized"` goes with every thinking form on Claude
4.7 and later, where the trace otherwise comes back empty. On Gemini, `include_thoughts`
is sent in every case.

On `llamacpp` the two fields reach two kinds of chat template: `reasoning_effort: "none"`
is llama-server's own off switch, while Qwen-style templates (MiniCPM-V 4.5 among them)
read `enable_thinking`. A `chat_template_kwargs` you pass in `extra_options` is merged with
the one above, your keys winning.

> [!IMPORTANT]
> On the OpenAI-compatible providers, `reasoning_effort` is only sent when you pass
> `True` or `False` explicitly. This matters because a **non-reasoning model rejects the
> parameter outright**: asking `gpt-4o` to think returns an error rather than silently
> doing nothing. Leaving `thinking` at `"default"` never sends the field, so ordinary
> models keep working untouched.

## Why the parameter is this coarse

`thinking` is deliberately a quick, universal lever: three values that mean the same
thing everywhere, so you can switch provider without rewriting the call. That
universality is exactly why it cannot express what each provider offers on its own, such
as Anthropic's `output_config.effort`, the intermediate `reasoning_effort` levels, Groq's
`reasoning_format`, or an exact `thinking_budget` on Google. Those go through
`extra_options`, which is merged into the payload last and therefore always overrides the
mapping above:

```python
call_ai(provider="openai", model="o3", prompt="...", thinking=True,
        extra_options={"reasoning_effort": "medium"})   # wins over "high"

call_ai(provider="ollama", model="gpt-oss:20b", prompt="...",
        extra_options={"think": "low"})                 # Ollama's per-model levels
```

It is the same split described in
[Configuration layering](../ARCHITECTURE.md#configuration-layering): the unified surface
covers what every provider shares, `extra_options` covers the rest.

## Reading the trace back

Reasoning extraction is independent of `thinking`. `reasoning_text` is populated whenever
the model returns a trace. On the OpenAI-compatible providers it is read from
`reasoning_content` (llama-server, xAI's Grok 3 Mini), from `reasoning` (Groq), from the
`thinking` chunks of a list-shaped `content` (Mistral), or, failing all of those, from a
leading `<think>...</think>` block that is then removed from `text` (Groq's raw format,
LM Studio when it does not separate the trace). Anthropic and Google return `thinking`
blocks and parts, and Ollama a `thinking` field on both of its endpoints.

Two providers cannot return a trace on the endpoint this library speaks: OpenAI's Chat
Completions never includes the reasoning text, and xAI's Grok 4 models return it only
encrypted, on the Responses API. There `reasoning_text` stays empty while
`reasoning_tokens` still counts the reasoning.

Check `reasoning_is_summary` before comparing traces across providers: Google returns a
summary of its reasoning, and so does Anthropic from Claude 4 on; the others return the raw
text. Measuring trace length or composition across the two without checking that flag
compares a summary against a transcript.

On Anthropic, sampling parameters do not survive thinking: with thinking on, the Messages
API refuses `top_k` and `top_p` and accepts only the default `temperature`, so an explicit
value is dropped with a warning in the log. From Claude 4.7 on the API refuses all three
whether thinking is on or not, and the resulting error is the API's own.

`reasoning_tokens` reports the tokens spent thinking, and is `0` where the provider does
not report it separately. On Ollama and Anthropic the figure is **estimated** rather than
reported: both return a single output count covering trace and answer together, which the
adapter splits between the two in proportion to their character counts.
