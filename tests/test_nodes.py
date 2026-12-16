"""Ask AI with fake servers: an httpx MockTransport for OpenAI-compatible, an httpx2 one for the Anthropic SDK."""

from __future__ import annotations

import json
from typing import Any

import anthropic
import httpx
import httpx2
import pytest
from pydantic import ValidationError
from wirefly.testing import NodeHarness

from llm_nodes import AskAI


def openai_reply(content: str = "hello", finish: str = "stop", **extra: Any) -> dict[str, Any]:
    return {
        "model": "m",
        "choices": [{"message": {"role": "assistant", "content": content}, "finish_reason": finish}],
        "usage": {"prompt_tokens": 4, "completion_tokens": 2},
        **extra,
    }


def claude_reply(text: str = "hello", stop: str = "end_turn", model: str = "claude-opus-5-5", **extra: Any) -> dict:
    return {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "model": model,
        "content": [{"type": "text", "text": text}] if text else [],
        "stop_reason": stop,
        "stop_sequence": None,
        "usage": {"input_tokens": 10, "output_tokens": 3},
        **extra,
    }


async def openai_node(reply: Any, status: int = 200, **config: Any) -> tuple[NodeHarness, list[dict]]:
    """A started node whose HTTP goes to a fake server; returns the requests it made."""
    seen: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append({"url": str(request.url), "headers": dict(request.headers), "body": json.loads(request.content)})
        if isinstance(reply, Exception):
            raise reply
        return httpx.Response(status, json=reply) if not isinstance(reply, str) else httpx.Response(status, text=reply)

    h = NodeHarness(AskAI, {"provider": "openai", **config})
    await h.start()
    await h.node._http.aclose()
    h.node._http = httpx.AsyncClient(
        base_url=h.node._base_url, headers=h.node._http.headers, transport=httpx.MockTransport(handler)
    )
    return h, seen


async def claude_node(reply: Any, status: int = 200, **config: Any) -> tuple[NodeHarness, list[dict]]:
    seen: list[dict] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        seen.append({"url": str(request.url), "headers": dict(request.headers), "body": json.loads(request.content)})
        body = reply if not isinstance(reply, str) else {"type": "error", "error": {"type": "x", "message": reply}}
        return httpx2.Response(status, json=body)

    h = NodeHarness(AskAI, {"api_key": "sk-test", **config})
    await h.start()
    await h.node._claude.close()
    h.node._claude = anthropic.AsyncAnthropic(
        api_key="sk-test",
        base_url="https://api.anthropic.com",  # not ANTHROPIC_BASE_URL of the machine running the tests
        max_retries=0,
        http_client=anthropic.DefaultAsyncHttpxClient(transport=httpx2.MockTransport(handler)),
    )
    return h, seen


async def ask(h: NodeHarness, msg: dict[str, Any]) -> dict[str, Any]:
    await h.input(msg)
    assert len(h.sent) == 1, h.sent
    return h.sent[0][1]


# ------------------------------------------------ OpenAI-compatible


async def test_openai_text_answer_keeps_the_message() -> None:
    h, seen = await openai_node(openai_reply("Bonjour"), system="Answer in French")
    out = await ask(h, {"payload": "Hello", "topic": "t", "keep": 1})
    assert out["payload"] == "Bonjour" and out["topic"] == "t" and out["keep"] == 1
    assert out["llm"]["model"] == "m" and out["llm"]["input_tokens"] == 4 and out["llm"]["output_tokens"] == 2
    assert out["llm"]["stop_reason"] == "stop" and out["llm"]["seconds"] >= 0
    req = seen[0]
    assert req["url"] == "http://localhost:11434/v1/chat/completions"
    assert req["body"]["model"] == "llama3.2" and req["body"]["max_tokens"] == 16000
    assert req["body"]["messages"] == [
        {"role": "system", "content": "Answer in French"},
        {"role": "user", "content": "Hello"},
    ]
    assert "authorization" not in req["headers"]
    assert h.status["color"] == "green" and h.status["text"].startswith("m · ")
    assert h.status["text"].endswith("6 tokens")


async def test_openai_key_model_url_and_msg_system() -> None:
    h, seen = await openai_node(
        openai_reply(), api_key="sk-1", model="gpt-x", base_url="https://api.example.com/v1/", max_tokens=50
    )
    await ask(h, {"payload": {"temp": 21.5}, "system": "per message"})
    req = seen[0]
    assert req["url"] == "https://api.example.com/v1/chat/completions"
    assert req["headers"]["authorization"] == "Bearer sk-1"
    assert req["body"]["model"] == "gpt-x" and req["body"]["max_tokens"] == 50
    assert req["body"]["messages"] == [
        {"role": "system", "content": "per message"},
        {"role": "user", "content": '{"temp": 21.5}'},
    ]


async def test_openai_without_instructions_sends_no_system() -> None:
    h, seen = await openai_node(openai_reply())
    await ask(h, {"payload": "x", "system": 3})  # not text: the node's (empty) instructions
    assert [m["role"] for m in seen[0]["body"]["messages"]] == ["user"]


async def test_openai_json_schema_gives_an_object() -> None:
    schema = '{"type": "object", "properties": {"room": {"type": "string"}}}'
    h, seen = await openai_node(openai_reply('{"room": "kitchen"}'), json_schema=schema)
    out = await ask(h, {"payload": "cold in the kitchen"})
    assert out["payload"] == {"room": "kitchen"}
    assert seen[0]["body"]["response_format"] == {
        "type": "json_schema",
        "json_schema": {"name": "answer", "schema": json.loads(schema)},
    }


async def test_openai_json_not_json_and_cut_are_errors() -> None:
    h, _ = await openai_node(openai_reply("sorry"), json_schema='{"type": "object"}')
    with pytest.raises(ValueError, match="did not answer JSON"):
        await h.node.on_message({"payload": "x"}, h.node.send)
    assert h.status == {"color": "red", "text": "failed"}
    h, _ = await openai_node(openai_reply('{"a": ', finish="length"), json_schema='{"type": "object"}')
    with pytest.raises(ValueError, match=r"cut at Max tokens \(16000\)"):
        await h.node.on_message({"payload": "x"}, h.node.send)
    h, _ = await openai_node(openai_reply("half a sente", finish="length"))  # text: what came, with its reason
    assert (await ask(h, {"payload": "x"}))["llm"]["stop_reason"] == "length"


@pytest.mark.parametrize(
    ("status", "error", "match"),
    [
        (401, PermissionError, "refused the API key"),
        (403, PermissionError, "403"),
        (404, ConnectionError, "404"),
        (500, ConnectionError, "answered 500: boom"),
    ],
)
async def test_openai_http_errors(status, error, match) -> None:
    h, _ = await openai_node("boom", status=status)
    with pytest.raises(error, match=match):
        await h.node.on_message({"payload": "x"}, h.node.send)
    assert h.sent == []


@pytest.mark.parametrize("reply", ["not json", {"choices": []}, {"nothing": 1}, [1], {"choices": [{"message": 3}]}])
async def test_openai_strange_answers_are_errors(reply) -> None:
    h, _ = await openai_node(reply)
    with pytest.raises(ValueError, match="did not answer like the OpenAI API"):
        await h.node.on_message({"payload": "x"}, h.node.send)


async def test_openai_null_content_and_missing_usage() -> None:
    h, _ = await openai_node({"choices": [{"message": {"content": None}, "finish_reason": "stop"}]})
    out = await ask(h, {"payload": "x"})
    assert out["payload"] == "" and out["llm"]["model"] == "llama3.2" and out["llm"]["input_tokens"] == 0


async def test_openai_unreachable_is_a_connection_error() -> None:
    h, _ = await openai_node(httpx.ConnectError("refused"))
    with pytest.raises(ConnectionError, match="cannot reach http://localhost:11434/v1: refused"):
        await h.node.on_message({"payload": "x"}, h.node.send)


async def test_bytes_payload_is_refused() -> None:
    h, seen = await openai_node(openai_reply())
    with pytest.raises(ValueError, match="payload is bytes"):
        await h.node.on_message({"payload": b"\x00"}, h.node.send)
    assert seen == []


async def test_missing_payload_is_asked_as_null() -> None:
    h, seen = await openai_node(openai_reply())
    await ask(h, {})
    assert seen[0]["body"]["messages"][-1]["content"] == "null"


# ------------------------------------------------ Claude


async def test_claude_default_model_asks_the_server_side_fallback() -> None:
    h, seen = await claude_node(claude_reply("Paris"), system="Be short")
    out = await ask(h, {"payload": "Capital of France?"})
    assert out["payload"] == "Paris"
    assert out["llm"] == {**out["llm"], "model": "claude-opus-5-5", "input_tokens": 10, "output_tokens": 3}
    req = seen[0]
    assert req["url"].startswith("https://api.anthropic.com/v1/messages")
    assert FALLBACK in req["headers"]["anthropic-beta"]
    assert req["body"]["fallbacks"] == "default"
    assert req["body"]["model"] == "claude-opus-5-5" and req["body"]["max_tokens"] == 16000
    assert req["body"]["system"] == "Be short"
    assert req["body"]["messages"] == [{"role": "user", "content": "Capital of France?"}]
    assert "thinking" not in req["body"] and "temperature" not in req["body"]


FALLBACK = "server-side-fallback-2026-07-01"


async def test_claude_other_models_no_fallback_no_system() -> None:
    h, seen = await claude_node(claude_reply(model="claude-haiku-5-5"), model="claude-haiku-5-5")
    out = await ask(h, {"payload": "x"})
    assert out["llm"]["model"] == "claude-haiku-5-5"
    assert "fallbacks" not in seen[0]["body"] and "system" not in seen[0]["body"]
    assert FALLBACK not in seen[0]["headers"].get("anthropic-beta", "")


async def test_claude_reports_the_model_that_answered() -> None:
    h, _ = await claude_node(claude_reply(model="claude-opus-4-8"))
    assert (await ask(h, {"payload": "x"}))["llm"]["model"] == "claude-opus-4-8"


async def test_claude_json_schema() -> None:
    schema = {
        "type": "object",
        "properties": {"n": {"type": "integer"}},
        "required": ["n"],
        "additionalProperties": False,
    }
    h, seen = await claude_node(claude_reply('{"n": 3}'), json_schema=json.dumps(schema))
    assert (await ask(h, {"payload": "three"}))["payload"] == {"n": 3}
    assert seen[0]["body"]["output_config"] == {"format": {"type": "json_schema", "schema": schema}}


async def test_claude_json_cut_at_max_tokens() -> None:
    h, _ = await claude_node(claude_reply('{"n": ', stop="max_tokens"), json_schema='{"type": "object"}', max_tokens=5)
    with pytest.raises(ValueError, match=r"cut at Max tokens \(5\)"):
        await h.node.on_message({"payload": "x"}, h.node.send)


async def test_claude_text_joins_text_blocks_and_skips_others() -> None:
    reply = claude_reply()
    reply["content"] = [
        {"type": "thinking", "thinking": "", "signature": "s"},
        {"type": "text", "text": "a"},
        {"type": "text", "text": "b"},
    ]
    h, _ = await claude_node(reply)
    assert (await ask(h, {"payload": "x"}))["payload"] == "ab"


async def test_claude_refusal_is_an_error() -> None:
    reply = claude_reply("", stop="refusal", stop_details={"type": "refusal", "category": "cyber", "explanation": None})
    h, _ = await claude_node(reply, model="claude-haiku-5-5")
    with pytest.raises(PermissionError, match="declined the request: cyber"):
        await h.node.on_message({"payload": "x"}, h.node.send)
    assert h.sent == [] and h.status["color"] == "red"


@pytest.mark.parametrize(
    ("status", "error", "match"),
    [
        (401, PermissionError, "refused the API key"),
        (404, ValueError, "model 'claude-opus-5-5' not found"),
        (429, ConnectionError, "rate limited"),
        (529, ConnectionError, "answered 529"),
        (400, ConnectionError, "answered 400: .*bad thing"),
    ],
)
async def test_claude_http_errors(status, error, match) -> None:
    h, _ = await claude_node("bad thing", status=status)
    with pytest.raises(error, match=match):
        await h.node.on_message({"payload": "x"}, h.node.send)


async def test_claude_without_any_key_is_a_clear_error(monkeypatch) -> None:
    for var in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_PROFILE"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("HOME", "/nonexistent")
    monkeypatch.setenv("XDG_CONFIG_HOME", "/nonexistent")
    h = NodeHarness(AskAI, {"base_url": "http://127.0.0.1:9"})
    await h.start()
    monkeypatch.delenv("ANTHROPIC_BASE_URL", raising=False)
    with pytest.raises(PermissionError, match="no API key"):
        await h.node.on_message({"payload": "x"}, h.node.send)
    await h.stop()


async def test_claude_unreachable() -> None:
    h = NodeHarness(AskAI, {"api_key": "k", "base_url": "http://127.0.0.1:9", "timeout": 5})
    await h.start()
    h.node._claude = h.node._claude.with_options(max_retries=0)
    with pytest.raises(ConnectionError, match="cannot reach Anthropic's API"):
        await h.node.on_message({"payload": "x"}, h.node.send)
    await h.stop()


# ------------------------------------------------ configuration


@pytest.mark.parametrize("schema", ["[1]", "3", "{bad", '"x"'])
def test_bad_schema_refused(schema) -> None:
    with pytest.raises(ValidationError):
        AskAI.Config(json_schema=schema)


@pytest.mark.parametrize("url", ["localhost:11434", "ftp://x", "/v1"])
def test_bad_base_url_refused(url) -> None:
    with pytest.raises(ValidationError, match="http"):
        AskAI.Config(base_url=url)


@pytest.mark.parametrize(("field", "bad"), [("max_tokens", 0), ("max_tokens", 64001), ("timeout", 4), ("timeout", 601)])
def test_bounds(field, bad) -> None:
    with pytest.raises(ValidationError):
        AskAI.Config(**{field: bad})


def test_defaults_are_valid() -> None:
    c = AskAI.Config()
    assert (c.provider, c.model, c.base_url, c.json_schema, c.max_tokens) == ("anthropic", "", "", "", 16000)
    assert AskAI.Config(base_url=" http://x/v1/ ").base_url == "http://x/v1"


async def test_stop_closes_the_clients() -> None:
    for config in ({"api_key": "k"}, {"provider": "openai"}):
        h = NodeHarness(AskAI, config)
        await h.start()
        await h.stop()
        claude = getattr(h.node, "_claude", None)
        assert claude.is_closed() if claude else h.node._http.is_closed
