"""AI (LLM): ask Claude, or any OpenAI-compatible model (Ollama, LM Studio, OpenAI…), from a flow."""

from __future__ import annotations

import json
import time
from typing import Any, Literal

import anthropic
import httpx
from pydantic import field_validator
from wirefly.node import Field, Msg, Node, SendFn

DEFAULT_MODEL = {"anthropic": "claude-opus-5-5", "openai": "llama3.2"}
DEFAULT_BASE_URL = {"anthropic": "", "openai": "http://localhost:11434/v1"}
# models taking the server-side fallback on a refusal ("default": the API picks the substitute)
FALLBACK_MODELS = {"claude-fable-5-2", "claude-fable-5-1", "claude-opus-5-5", "claude-opus-5", "claude-sonnet-5-5"}
FALLBACK_BETA = "server-side-fallback-2026-07-01"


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
        try:
            if self.config.provider == "anthropic":
                answer, info = await self._ask_claude(prompt, system)
            else:
                answer, info = await self._ask_openai(prompt, system)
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

    async def _ask_claude(self, prompt: str, system: str) -> tuple[Any, dict[str, Any]]:
        params: dict[str, Any] = {
            "model": self._model,
            "max_tokens": self.config.max_tokens,
            "messages": [{"role": "user", "content": prompt}],
        }
        if system:
            params["system"] = system
        if self._schema is not None:
            params["output_config"] = {"format": {"type": "json_schema", "schema": self._schema}}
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
        text = "".join(b.text for b in r.content if b.type == "text")
        info = {
            "model": r.model,
            "input_tokens": r.usage.input_tokens,
            "output_tokens": r.usage.output_tokens,
            "stop_reason": r.stop_reason,
        }
        return self._answer(text, r.stop_reason, r.stop_reason == "max_tokens"), info

    async def _ask_openai(self, prompt: str, system: str) -> tuple[Any, dict[str, Any]]:
        messages = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": prompt}]
        body: dict[str, Any] = {"model": self._model, "messages": messages, "max_tokens": self.config.max_tokens}
        if self._schema is not None:
            body["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "answer", "schema": self._schema},
            }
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
            text = choice["message"]["content"] or ""
            usage = data.get("usage") or {}
        except (ValueError, KeyError, IndexError, TypeError):
            raise ValueError(f"{self._base_url} did not answer like the OpenAI API: {r.text[:200]!r}") from None
        stop = choice.get("finish_reason")
        info = {
            "model": data.get("model") or self._model,
            "input_tokens": int(usage.get("prompt_tokens") or 0),
            "output_tokens": int(usage.get("completion_tokens") or 0),
            "stop_reason": stop,
        }
        return self._answer(text, stop, stop == "length"), info
