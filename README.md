# AI (LLM) for Wirefly

One node, **Ask AI**: sends `msg.payload` to a model and the answer comes out in `msg.payload`, as text or,
with a JSON schema, as an object ready for a Switch or a Change. Summarise a log, classify an email, turn
"it's cold in the bedroom" into `{"room": "bedroom", "action": "heat"}`.

- **Claude** (Anthropic's API, default `claude-opus-5-5`): the key in the node (kept in `secrets.yaml`) or
  `ANTHROPIC_API_KEY` in Wirefly's environment.
- **Any OpenAI-compatible server**: Ollama (`http://localhost:11434/v1`, default), LM Studio, OpenAI,
  Mistral, OpenRouter…

## Install

In Wirefly: *Manage palette › Install from git* — `https://github.com/wirefly-dev/wirefly-llm`.

## Example

`examples/llm.yaml`: a sentence turned into a command (`room`, `action`) by a JSON schema.

## Development

```sh
uv sync
uv run pytest
uv run python scripts/build_test_flows.py   # rewrites examples/tests
```

Nothing is sent to a real model: the test flows serve a fake OpenAI API and a fake Anthropic API from
HTTP-in nodes of the same Wirefly.
