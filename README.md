# Wirefly — AI (LLM)

An AI model in a flow. **Ask AI** sends `msg.payload` to a model and puts its answer in `msg.payload`: as text,
or, with a JSON schema, as an object ready for a Switch or a Change. To summarise a log, classify an email,
write a notification, or turn "it's freezing in the bedroom" into `{"room": "bedroom", "action": "heat"}`.

It talks to Claude, through Anthropic's API and its official Python SDK
([anthropic](https://pypi.org/project/anthropic/), installed with the pack), or to any server speaking the
OpenAI API: Ollama or LM Studio on this computer or the network, OpenAI, Mistral, OpenRouter… A local model
needs no account and sends nothing out of the house.

## Install

In Wirefly: **Manage palette** › **Install**, then either pick **AI (LLM)** in the catalogue, or choose
*From git* and give this repository's address, `https://github.com/wirefly-dev/wirefly-llm` (a path to a
local clone works too). Then **Preview**.

Wirefly reads `wirefly-pack.toml` and shows every check it made: the Wirefly version it needs (0.19 or later),
the node file, and the Python package it installs (anthropic). The nodes appear in the palette's **Function**
category.

## Nodes

### Ask AI

![Ask AI with Claude: a sentence turned into a command by a JSON schema](docs/nodes/ask-ai-claude.png)

**Provider** chooses who answers. With `anthropic` (the default), **Model** empty means `claude-opus-5-5`;
`claude-sonnet-5-5` and `claude-haiku-5-5` are faster and cheaper. The **API key** is kept out of the flow
files, in the project's `secrets.yaml`; left empty, the node uses `ANTHROPIC_API_KEY` from Wirefly's
environment.

**Instructions** tell the model who it is and how to answer ("Answer in French, in one sentence"); `msg.system`
replaces them for one message. **JSON schema** gives the shape of the answer: the model is held to it, and the
node sends the object, not text. In the picture, the schema allows `room` and an `action` among `heat`, `cool`,
`light on`, `light off` and `none`: a Switch on `msg.payload.action` can act on it right away.

![Ask AI with Ollama: last night's backup log summed up in a sentence](docs/nodes/ask-ai-ollama.png)

With `openai`, **Base URL** is the server: `http://localhost:11434/v1` for Ollama (the default),
`http://localhost:1234/v1` for LM Studio, `https://api.openai.com/v1` for OpenAI. **Model** empty means
`llama3.2`; a local server usually needs no key.

The answer comes with `msg.llm`: the model that answered, the tokens in and out, why it stopped and how long it
took. The status under the node shows the same, `claude-opus-5-5 · 2.1 s · 420 tokens`.

What goes wrong is the node's error, for a Catch node: a key refused, a model not found, a server out of reach,
an answer cut at **Max tokens** with a JSON schema, a request the model declines. With Claude Opus 5.5 and
Sonnet 5.5, a request declined by a safety rule is first retried by Anthropic on another model;
`msg.llm.model` names the one that answered.

Each message is a new question: the model does not remember the previous ones.

### AI agent

![AI agent with Claude: it reads the living room's temperature, then turns the heating on](docs/nodes/ai-agent.png)

**AI agent** is Ask AI with tools: the project's own flows. Each **Link in** whose channel starts with `tool:`
is one, on any tab: `tool:temperature` is the tool `temperature`, and the Link in node's **name** tells the model
what it does and what to write to it ("Temperature of a room in °C. Input: the room name"). The agent sends the
tool flow a message, `payload` the text the model wrote, and the flow answers with a **Link out** in `return`
mode, as it would a Link call. The model reads the answer, may call more tools, then answers.

In the picture, "Is it warm enough in the living room? Turn the heating on if it is under 19 °C." made Claude
ask `temperature` (17.5), then `heating` ("living room, on"), then answer "It was only 17.5 °C in the living
room, which is under 19 °C, so I turned the heating on." `msg.llm.tools` lists the calls, with what each tool
answered.

It takes the same settings as Ask AI, and works with a local model too: pick one that supports tools in
Ollama or LM Studio (`qwen3`, `llama3.2`…). **Max steps** (10) caps the rounds of tool calls, **Tool timeout**
(30 s) the wait for each tool; a tool that does not answer in time is reported to the model as failed. Tool
flows are read again for each message, so a new one is usable once deployed.

The tool flows are the agent's reach: give it only the ones it may use. A voice assistant is the same flow
with [wirefly-voice](https://github.com/wirefly-dev/wirefly-voice) around it: the wake word's command into the
agent, its answer to Text to speech. That pack's `examples/assistant.yaml` is one, ready to use.

## Example flows

`examples/llm.yaml` turns a sentence into a command with Claude and a JSON schema (the first picture), and
`examples/agent.yaml` is the agent with two tools of the last one. Set the API key, or `ANTHROPIC_API_KEY`, or
switch **Provider** to `openai` for Ollama.

After installing the pack, copy them into the project's `flows/` folder and restart Wirefly:

```bash
cp examples/llm.yaml examples/agent.yaml <project>/flows/
```

## Test flows

`examples/tests` is a Wirefly project that checks Ask AI without a real model: HTTP-in nodes of the same
Wirefly play an OpenAI-compatible server and Anthropic's API. It checks a text answer, a JSON answer, a server
out of reach, Claude's request (the server-side fallback included), a refusal, and the agent calling a tool flow
with both APIs. It needs no key and no network. **All tests** turns green on the **Tests** page when the 7
checks pass, which takes a few seconds.

```bash
cp -r examples/tests/{flows,dashboard.yaml,wirefly.yaml} <project>/   # an empty project: they replace its flows
```

## Development

```bash
uv sync                 # Wirefly (../wirefly/backend, editable), anthropic, pytest
uv run wirefly pack check   # the checks Manage palette runs before installing: https://wirefly.dev/nodes/pack-checks/
uv run ruff check . && uv run ruff format --check .   # lint, as the CI
uv run pytest           # WIREFLY_OFFLINE=1 skips the install-as-a-pack test (it needs PyPI)
uv run python scripts/build_test_flows.py   # writes examples/tests again after a change of its checks
```

The tests never call a real model: they answer the node's requests themselves, both Anthropic's and the
OpenAI API's.

The CI (`.github/workflows/ci.yml`) runs ruff, `wirefly pack check --head` and the tests against the newest
Wirefly release. It runs on every push and every Monday. To test another Wirefly tag or branch, use Actions ›
CI › Run workflow.

The pack is what `wirefly-pack.toml` names:

- the node file at the root (`llm_nodes.py`);
- the Python dependency, anthropic.

`pyproject.toml`, `scripts/` and `tests/` are for development only.
