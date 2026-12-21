"""AI (LLM): ask Claude, or any OpenAI-compatible model (Ollama, LM Studio, OpenAI…), from a flow."""

from __future__ import annotations

import asyncio
import json
import re
import time
from typing import Any, Literal

import anthropic
import httpx
from pydantic import field_validator
from wirefly.node import Field, Msg, Node, SendFn, new_msgid

DEFAULT_MODEL = {"anthropic": "claude-opus-5-5", "openai": "llama3.2"}
DEFAULT_BASE_URL = {"anthropic": "", "openai": "http://localhost:11434/v1"}
# models taking the server-side fallback on a refusal ("default": the API picks the substitute)
FALLBACK_MODELS = {"claude-fable-5-2", "claude-fable-5-1", "claude-opus-5-5", "claude-opus-5", "claude-sonnet-5-5"}
FALLBACK_BETA = "server-side-fallback-2026-07-01"
TOOL_PREFIX = "tool:"
# what the model sends a tool: one text, the tool flow's msg.payload
TOOL_INPUT = {
    "type": "object",
    "properties": {"input": {"type": "string", "description": "what to ask or tell the tool"}},
    "required": ["input"],
}


def _prompt(payload: Any) -> str:
    if isinstance(payload, str):
        return payload
    if isinstance(payload, bytes):
        raise ValueError("payload is bytes: send the question as text")  # noqa: TRY004 - Wirefly: TypeError means a bug
    return json.dumps(payload, ensure_ascii=False, default=str)


def _schema(text: str) -> dict[str, Any] | None:
    if not text.strip():
        return None
    schema = json.loads(text)  # ValueError names the place
    if not isinstance(schema, dict):
        raise ValueError('a JSON schema is an object: {"type": "object", ...}')  # noqa: TRY004 - pydantic needs ValueError
    return schema


class AskAI(Node):
    """Asks an AI model and sends its answer: summarise, classify, extract data, write a message.

    Works with Claude (Anthropic's API) or any server speaking the OpenAI API: Ollama or LM Studio on this
    computer or the network, OpenAI, Mistral, OpenRouter…

    ### Inputs
    - `payload` — the question or the text to work on. Text as it is; any other value as JSON (a sensor
      reading, the rows of a query…).
    - `system` — instructions for this message only, instead of **Instructions**.

    ### Outputs
    - **Output** — the same message, `payload` the answer: text, or with a **JSON schema** the object it
      describes. `msg.llm` = `{"model", "input_tokens", "output_tokens", "stop_reason", "seconds"}`.

    ### Configuration
    - **Provider** — `anthropic` (Claude, default) or `openai` (an OpenAI-compatible server).
    - **Model** — empty for the provider's default: `claude-opus-5-5`, or `llama3.2` for an OpenAI-compatible
      server. `claude-sonnet-5-5` and `claude-haiku-5-5` are faster and cheaper.
    - **Base URL** — empty for Anthropic's API. OpenAI-compatible: `http://localhost:11434/v1` (Ollama,
      default), `http://localhost:1234/v1` (LM Studio), `https://api.openai.com/v1`.
    - **API key** — kept out of the flow files, in the project's `secrets.yaml`. Anthropic: empty uses
      `ANTHROPIC_API_KEY` from Wirefly's environment. A local server usually needs none.
    - **Instructions** — the system prompt: who the model is and how to answer ("Answer in French, in one
      sentence."). Empty by default.
    - **JSON schema** — the shape of the answer, such as
      `{"type": "object", "properties": {"room": {"type": "string"}}, "required": ["room"], "additionalProperties": false}`:
      the answer is then that object, ready for a Switch or a Change. Empty (default): text.
    - **Max tokens** — the longest answer, from 1 to 64000. Default 16000.
    - **Timeout** — seconds to wait for the answer, from 5 to 600. Default 120.

    ### Details
    - The status shows the model while it answers, then the time and tokens: `claude-opus-5-5 · 2.1 s · 420 tokens`.
    - An error goes to a Catch node: a key refused, a model not found, a server out of reach, an answer cut
      at **Max tokens** with a JSON schema, a request declined by the model's safety rules.
    - With Claude Opus 5.5, Sonnet 5.5 and the Fable models, a request declined for safety is retried on
      another model chosen by Anthropic (server-side fallback); `msg.llm.model` names the one that answered.
    - Each message is a new question: the model does not remember the previous ones.
    """

    type = "ask-ai"
    label = "Ask AI"
    category = "function"
    icon = "sparkles"

    class Config(Node.Config):
        provider: Literal["anthropic", "openai"] = Field(default="anthropic", title="Provider")
        model: str = Field(default="", title="Model", hint="empty for the provider's default")
        base_url: str = Field(
            default="", title="Base URL", hint="empty for Anthropic; Ollama: http://localhost:11434/v1"
        )
        api_key: str = Field(default="", title="API key", max_length=2000, json_schema_extra={"format": "password"})
        system: str = Field(default="", title="Instructions", json_schema_extra={"format": "textarea"})
        json_schema: str = Field(default="", title="JSON schema", json_schema_extra={"format": "value"})
        max_tokens: int = Field(default=16000, ge=1, le=64000, title="Max tokens")
        timeout: float = Field(default=120, ge=5, le=600, title="Timeout")

        @field_validator("base_url")
        @classmethod
        def _check_base_url(cls, v: str) -> str:
            v = v.strip().rstrip("/")
            if v and not v.startswith(("http://", "https://")):
                raise ValueError("an http:// or https:// address")
            return v

        @field_validator("json_schema")
        @classmethod
        def _check_schema(cls, v: str) -> str:
            _schema(v)
            return v

    async def on_start(self) -> None:
        c = self.config
        self._model = c.model.strip() or DEFAULT_MODEL[c.provider]
        self._base_url = c.base_url or DEFAULT_BASE_URL[c.provider]
        self._schema = _schema(c.json_schema)
        if c.provider == "anthropic":
            # api_key None: the SDK reads ANTHROPIC_API_KEY (or an `ant auth login` profile)
            self._claude = anthropic.AsyncAnthropic(
                api_key=c.api_key or None, base_url=self._base_url or None, timeout=c.timeout
            )
        else:
            headers = {"Authorization": f"Bearer {c.api_key}"} if c.api_key else {}
            self._http = httpx.AsyncClient(base_url=self._base_url, headers=headers, timeout=c.timeout)

    async def on_stop(self) -> None:
        client = getattr(self, "_claude", None) or getattr(self, "_http", None)
        if client is not None:
            await client.aclose() if isinstance(client, httpx.AsyncClient) else await client.close()

    async def on_message(self, msg: Msg, send: SendFn) -> None:
        prompt = _prompt(msg.get("payload"))
        system = msg["system"] if isinstance(msg.get("system"), str) else self.config.system
        self.status("blue", f"{self._model}…")
        started = time.monotonic()
        tools = self._tools()
        try:
            if self.config.provider == "anthropic":
                answer, info = await self._ask_claude(prompt, system, tools)
            else:
                answer, info = await self._ask_openai(prompt, system, tools)
        except Exception:
            self.status("red", "failed")
            raise
        info["seconds"] = round(time.monotonic() - started, 2)
        tokens = info["input_tokens"] + info["output_tokens"]
        self.status("green", f"{info['model']} · {info['seconds']:.1f} s · {tokens} tokens")
        msg["payload"] = answer
        msg["llm"] = info
        await send(msg)

    def _answer(self, text: str, stop: str | None, truncated: bool) -> Any:
        if self._schema is None:
            return text
        if truncated:
            raise ValueError(f"the answer was cut at Max tokens ({self.config.max_tokens}): no complete JSON")
        try:
            return json.loads(text)
        except ValueError:
            raise ValueError(f"the model did not answer JSON ({stop}): {text[:200]!r}") from None

    def _tools(self) -> dict[str, tuple[Node, str]]:
        """Ask AI has none; the AI agent's are the Link in nodes named tool:<name>."""
        return {}

    async def _use(self, tools: dict[str, tuple[Node, str]], name: str, args: Any, calls: list) -> tuple[str, bool]:
        raise NotImplementedError  # only the AI agent has tools

    def _info(self, model: str, used: list[int], stop: str | None) -> dict[str, Any]:
        return {"model": model, "input_tokens": used[0], "output_tokens": used[1], "stop_reason": stop}

    async def _claude_create(self, params: dict[str, Any]) -> Any:
        try:
            if self._model in FALLBACK_MODELS:
                r = await self._claude.beta.messages.create(betas=[FALLBACK_BETA], fallbacks="default", **params)
            else:
                r = await self._claude.messages.create(**params)
        except anthropic.AuthenticationError:
            raise PermissionError("Anthropic refused the API key (401): check API key or ANTHROPIC_API_KEY") from None
        except anthropic.NotFoundError:
            raise ValueError(f"model {self._model!r} not found (404)") from None
        except anthropic.RateLimitError:
            raise ConnectionError("rate limited by Anthropic (429): try again later") from None
        except anthropic.APIStatusError as exc:
            raise ConnectionError(f"Anthropic answered {exc.status_code}: {exc.message}") from None
        except anthropic.APIConnectionError as exc:
            raise ConnectionError(f"cannot reach Anthropic's API: {exc}") from None
        except TypeError as exc:  # no key nor profile: the SDK says so with a TypeError, before any request
            if "authentication method" not in str(exc):
                raise
            raise PermissionError("no API key: set API key, or ANTHROPIC_API_KEY in Wirefly's environment") from None
        if r.stop_reason == "refusal":
            details = getattr(r, "stop_details", None)
            why = getattr(details, "explanation", None) or getattr(details, "category", None) or "no reason given"
            raise PermissionError(f"the model declined the request: {why}")
        return r

    async def _ask_claude(
        self, prompt: str, system: str, tools: dict[str, tuple[Node, str]]
    ) -> tuple[Any, dict[str, Any]]:
        messages: list[dict[str, Any]] = [{"role": "user", "content": prompt}]
        params: dict[str, Any] = {"model": self._model, "max_tokens": self.config.max_tokens}
        if system:
            params["system"] = system
        if self._schema is not None:
            params["output_config"] = {"format": {"type": "json_schema", "schema": self._schema}}
        if tools:
            params["tools"] = [
                {"name": name, "description": about, "input_schema": TOOL_INPUT} for name, (_, about) in tools.items()
            ]
        used, calls = [0, 0], []
        for _ in range(self._max_steps()):
            r = await self._claude_create({**params, "messages": messages})
            used[0] += r.usage.input_tokens
            used[1] += r.usage.output_tokens
            if r.stop_reason != "tool_use":
                text = "".join(b.text for b in r.content if b.type == "text")
                info = self._info(r.model, used, r.stop_reason)
                if tools:
                    info["tools"] = calls
                return self._answer(text, r.stop_reason, r.stop_reason == "max_tokens"), info
            messages.append({"role": "assistant", "content": r.content})  # thinking blocks too, unchanged
            results = []
            for b in r.content:
                if b.type == "tool_use":
                    out, failed = await self._use(tools, b.name, b.input, calls)
                    results.append({"type": "tool_result", "tool_use_id": b.id, "content": out, "is_error": failed})
            messages.append({"role": "user", "content": results})
        raise ValueError(f"no final answer after {self._max_steps()} steps (Max steps)")

    def _max_steps(self) -> int:
        return 1

    async def _openai_post(self, body: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
        try:
            r = await self._http.post("/chat/completions", json=body)
        except httpx.HTTPError as exc:
            raise ConnectionError(f"cannot reach {self._base_url}: {exc or type(exc).__name__}") from None
        if r.status_code in (401, 403):
            raise PermissionError(f"{self._base_url} refused the API key ({r.status_code})")
        if r.status_code >= 400:
            raise ConnectionError(f"{self._base_url} answered {r.status_code}: {r.text[:300]}")
        try:
            data = r.json()
            choice = data["choices"][0]
            if not isinstance(choice["message"], dict):
                raise TypeError
        except (ValueError, KeyError, IndexError, TypeError):
            raise ValueError(f"{self._base_url} did not answer like the OpenAI API: {r.text[:200]!r}") from None
        return data, choice

    async def _ask_openai(
        self, prompt: str, system: str, tools: dict[str, tuple[Node, str]]
    ) -> tuple[Any, dict[str, Any]]:
        messages = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": prompt}]
        body: dict[str, Any] = {"model": self._model, "max_tokens": self.config.max_tokens}
        if self._schema is not None:
            body["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "answer", "schema": self._schema},
            }
        if tools:
            body["tools"] = [
                {"type": "function", "function": {"name": name, "description": about, "parameters": TOOL_INPUT}}
                for name, (_, about) in tools.items()
            ]
        used, calls = [0, 0], []
        for _ in range(self._max_steps()):
            data, choice = await self._openai_post({**body, "messages": messages})
            usage = data.get("usage") or {}
            used[0] += int(usage.get("prompt_tokens") or 0)
            used[1] += int(usage.get("completion_tokens") or 0)
            message = choice["message"]
            asked = message.get("tool_calls") or []
            if not asked or not tools:
                stop = choice.get("finish_reason")
                info = self._info(data.get("model") or self._model, used, stop)
                if tools:
                    info["tools"] = calls
                return self._answer(message.get("content") or "", stop, stop == "length"), info
            messages.append(message)
            for call in asked:
                fn = call.get("function") or {}
                args = fn.get("arguments")
                if isinstance(args, str):  # OpenAI sends JSON text, Ollama an object
                    try:
                        args = json.loads(args or "{}")
                    except ValueError:
                        args = {"input": args}
                out, _failed = await self._use(tools, str(fn.get("name")), args, calls)
                messages.append({"role": "tool", "tool_call_id": call.get("id", ""), "content": out})
        raise ValueError(f"no final answer after {self._max_steps()} steps (Max steps)")


class AiAgent(AskAI):
    """An AI model that can use the project's flows as tools: it asks them, reads their answers, then answers.

    Each **Link in** whose channel starts with `tool:` is a tool, on any tab: `tool:lights` is the tool
    `lights`, and the Link in node's name tells the model what it does ("Turns a room's lights on or off;
    input: the room and on or off"). The flow behind it does the work and answers with a **Link out** in
    `return` mode, as for a **Link call**.

    ### Inputs
    - `payload` — the request ("Is the garage door open? Close it if it is."). Text as it is; any other value
      as JSON.
    - `system` — instructions for this message only, instead of **Instructions**.

    ### Outputs
    - **Output** — the same message, `payload` the final answer: text, or with a **JSON schema** the object it
      describes. `msg.llm` = `{"model", "input_tokens", "output_tokens", "stop_reason", "seconds", "tools"}`,
      `tools` the calls it made: `[{"tool", "input", "output", "error"}]`.

    ### What a tool flow gets
    - `payload` — the text the model wrote for the tool ("garage", "kitchen off").
    - `topic` — the tool's name.
    - The tool answers with its `payload`: text as it is, any other value as JSON. The model reads it and
      may call more tools before it answers.

    ### Configuration
    The same as **Ask AI** (provider, model, base URL, API key, instructions, JSON schema, max tokens,
    timeout), plus:
    - **Max steps** — how many times the model may answer with tool calls before it must give the final
      answer, from 1 to 50. Default 10. Past it, the message fails with an error.
    - **Tool timeout** — seconds to wait for a tool's answer, from 1 to 600. Default 30. A tool that does not
      answer in time is reported to the model as failed, and the model goes on.

    ### Details
    - The model only sees the tool names and their Link in names: give each Link in a name that says what the
      tool does and what to write to it.
    - Tools are read again for each message: deploy a new `tool:` flow and the next request can use it.
    - A channel name keeps letters, digits, `_` and `-` (others become `_`), 64 at most. Two Link in nodes
      with the same tool name are an error.
    - With a local model (Ollama, LM Studio), pick one that supports tools: `llama3.2`, `qwen3`, `mistral-nemo`…
    - The status shows the tool being called, then the time and tokens of the whole request.
    - Each message is a new request: the agent does not remember the previous ones.
    """

    type = "ai-agent"
    label = "AI agent"
    category = "function"
    icon = "bot"

    class Config(AskAI.Config):
        max_steps: int = Field(default=10, ge=1, le=50, title="Max steps")
        tool_timeout: float = Field(default=30, ge=1, le=600, title="Tool timeout")

    async def on_start(self) -> None:
        await super().on_start()
        self._pending: dict[str, asyncio.Future[Msg]] = {}

    def _max_steps(self) -> int:
        return self.config.max_steps

    def _tools(self) -> dict[str, tuple[Node, str]]:
        tools: dict[str, tuple[Node, str]] = {}
        for node in self._rt.link_ins(self):
            channel = str(node.config.channel).strip()
            if not channel.startswith(TOOL_PREFIX):
                continue
            name = re.sub(r"[^A-Za-z0-9_-]", "_", channel.removeprefix(TOOL_PREFIX).strip())[:64]
            if not name:
                continue
            if name in tools:
                raise ValueError(f'two Link in nodes for the tool "{name}": one per tool')
            tools[name] = (node, node.name or name)
        return tools

    async def _use(self, tools: dict[str, tuple[Node, str]], name: str, args: Any, calls: list) -> tuple[str, bool]:
        text = args.get("input", "") if isinstance(args, dict) and set(args) <= {"input"} else args
        call: dict[str, Any] = {"tool": name, "input": text}
        calls.append(call)
        if name not in tools:
            call["error"] = f"no tool named {name!r}"
            return call["error"], True
        self.status("blue", f"{name}…")
        call_id = new_msgid()
        answer = self._pending[call_id] = asyncio.get_running_loop().create_future()
        msg: Msg = {"_msgid": new_msgid(), "payload": text, "topic": name}
        msg["_linkSource"] = [{"node": self.id, "id": call_id}]
        self._rt.link_deliver(self, tools[name][0], msg)
        try:
            reply = await asyncio.wait_for(answer, self.config.tool_timeout)
        except TimeoutError:
            call["error"] = f"no answer within {self.config.tool_timeout:g} s"
            return call["error"], True
        finally:
            self._pending.pop(call_id, None)
        call["output"] = reply.get("payload")
        try:
            return _prompt(call["output"]), False
        except ValueError as exc:
            call["error"] = str(exc)
            return call["error"], True

    def answer(self, call_id: str, msg: Msg) -> None:
        """A tool flow's Link out (return mode) answers: Wirefly calls this. Late or second answers are dropped."""
        future = self._pending.get(call_id)
        if future is not None and not future.done():
            future.set_result(msg)
