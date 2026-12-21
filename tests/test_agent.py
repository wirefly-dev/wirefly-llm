"""AI agent: the model calls tool flows (Link in nodes named tool:<name>) and answers with what they said."""

import asyncio
import json
from collections.abc import Callable
from types import SimpleNamespace
from typing import Any

import anthropic
import httpx
import httpx2
import pytest
from pydantic import ValidationError
from wirefly.testing import NodeHarness

from llm_nodes import AiAgent

Tool = Callable[[Any], Any]  # payload in → payload out; None: the tool never answers


def link_in(channel: str, name: str = "") -> SimpleNamespace:
    return SimpleNamespace(id=f"li-{channel}", name=name, config=SimpleNamespace(channel=channel))


def wire_tools(h: NodeHarness, tools: dict[str, tuple[str, Tool | None]]) -> list[dict]:
    """Link in nodes for `tools` (channel → (name, function)); a tool's answer comes back like a Link out return."""
    nodes = {ch: link_in(ch, name) for ch, (name, _) in tools.items()}
    delivered: list[dict] = []

    def deliver(src: Any, target: Any, msg: dict) -> None:
        delivered.append(dict(msg))
        fn = tools[target.config.channel][1]
        if fn is None:
            return
        [entry] = msg.pop("_linkSource")
        msg["payload"] = fn(msg["payload"])
        asyncio.get_running_loop().call_soon(h.node.answer, entry["id"], msg)

    h.rt.link_ins = lambda node: list(nodes.values())
    h.rt.link_deliver = deliver
    return delivered


def claude_msg(content: list[dict], stop: str) -> dict:
    return {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "model": "claude-opus-5-5",
        "content": content,
        "stop_reason": stop,
        "stop_sequence": None,
        "usage": {"input_tokens": 10, "output_tokens": 3},
    }


def tool_use(name: str, text: str, id: str = "tu_1") -> dict:
    return claude_msg([{"type": "tool_use", "id": id, "name": name, "input": {"input": text}}], "tool_use")


def final(text: str) -> dict:
    return claude_msg([{"type": "text", "text": text}], "end_turn")


async def claude_agent(replies: list[dict], **config: Any) -> tuple[NodeHarness, list[dict]]:
    seen: list[dict] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        seen.append(json.loads(request.content))
        return httpx2.Response(200, json=replies[min(len(seen), len(replies)) - 1])

    h = NodeHarness(AiAgent, {"api_key": "sk-test", **config})
    await h.start()
    await h.node._claude.close()
    h.node._claude = anthropic.AsyncAnthropic(
        api_key="sk-test",
        base_url="https://api.anthropic.com",
        max_retries=0,
        http_client=anthropic.DefaultAsyncHttpxClient(transport=httpx2.MockTransport(handler)),
    )
    return h, seen


async def openai_agent(replies: list[dict], **config: Any) -> tuple[NodeHarness, list[dict]]:
    seen: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(json.loads(request.content))
        return httpx.Response(200, json=replies[min(len(seen), len(replies)) - 1])

    h = NodeHarness(AiAgent, {"provider": "openai", **config})
    await h.start()
    await h.node._http.aclose()
    h.node._http = httpx.AsyncClient(base_url=h.node._base_url, transport=httpx.MockTransport(handler))
    return h, seen


def openai_msg(content: str | None = None, calls: list[dict] | None = None) -> dict:
    message: dict[str, Any] = {"role": "assistant", "content": content}
    if calls:
        message["tool_calls"] = calls
    return {
        "model": "qwen3",
        "choices": [{"message": message, "finish_reason": "tool_calls" if calls else "stop"}],
        "usage": {"prompt_tokens": 5, "completion_tokens": 2},
    }


async def ask(h: NodeHarness, payload: Any = "Is the garage open?") -> dict:
    await h.input({"payload": payload, "topic": "q"})
    return h.sent[-1][1]


async def test_claude_calls_a_tool_flow_then_answers() -> None:
    h, seen = await claude_agent([tool_use("garage", "status"), final("The garage is closed.")])
    delivered = wire_tools(
        h,
        {
            "tool:garage": ("Tells whether the garage door is open; input: status", lambda p: {"open": False}),
            "alerts": ("not a tool", None),
        },
    )
    out = await ask(h)
    assert out["payload"] == "The garage is closed."
    assert out["topic"] == "q"  # the request message goes on
    assert out["llm"]["tools"] == [{"tool": "garage", "input": "status", "output": {"open": False}}]
    assert out["llm"]["input_tokens"] == 20 and out["llm"]["output_tokens"] == 6  # both steps
    # the tool flow got the model's text, its name as topic, and the return path of this call
    assert delivered[0]["payload"] == "status" and delivered[0]["topic"] == "garage"
    assert delivered[0]["_linkSource"][0]["node"] == "n1"
    # tools offered: only tool: channels, described by the Link in name
    assert seen[0]["tools"] == [
        {
            "name": "garage",
            "description": "Tells whether the garage door is open; input: status",
            "input_schema": {
                "type": "object",
                "properties": {"input": {"type": "string", "description": "what to ask or tell the tool"}},
                "required": ["input"],
            },
        }
    ]
    # second request: the assistant turn sent back unchanged, then the tool result as JSON
    assert seen[1]["messages"][1] == {"role": "assistant", "content": tool_use("garage", "status")["content"]}
    assert seen[1]["messages"][2]["content"] == [
        {"type": "tool_result", "tool_use_id": "tu_1", "content": '{"open": false}', "is_error": False}
    ]
    assert h.status["color"] == "green" and h.status["text"].startswith("claude-opus-5-5 · ")
    await h.stop()


async def test_claude_tool_that_never_answers_is_reported_to_the_model() -> None:
    h, seen = await claude_agent([tool_use("slow", "x"), final("It did not answer.")], tool_timeout=1)
    wire_tools(h, {"tool:slow": ("", None)})
    h.node.config.tool_timeout = 0.05
    out = await ask(h)
    assert out["llm"]["tools"] == [{"tool": "slow", "input": "x", "error": "no answer within 0.05 s"}]
    result = seen[1]["messages"][2]["content"][0]
    assert result["is_error"] is True and result["content"] == "no answer within 0.05 s"
    assert seen[0]["tools"][0]["description"] == "slow"  # an unnamed Link in: the tool name
    assert h.node._pending == {}
    await h.stop()


async def test_claude_unknown_tool_and_late_answer() -> None:
    h, _seen = await claude_agent([tool_use("ghost", "x"), final("ok")])
    wire_tools(h, {"tool:real": ("Real", lambda p: p)})
    out = await ask(h)
    assert out["llm"]["tools"] == [{"tool": "ghost", "input": "x", "error": "no tool named 'ghost'"}]
    h.node.answer("unknown-call", {"payload": 1})  # ignored, no error
    await h.stop()


async def test_claude_max_steps() -> None:
    h, _ = await claude_agent([tool_use("loop", "again")], max_steps=3)
    wire_tools(h, {"tool:loop": ("Loops", lambda p: "more")})
    with pytest.raises(ValueError, match=r"^no final answer after 3 steps \(Max steps\)$"):
        await h.input({"payload": "go"})
    assert h.status == {"color": "red", "text": "failed"}
    await h.stop()


async def test_tool_names_are_cleaned_and_must_be_unique() -> None:
    h, seen = await claude_agent([final("hi")])
    wire_tools(h, {"tool: living room!": ("Lights", lambda p: p), "tool:": ("empty", lambda p: p)})
    await ask(h, "hello")
    assert [t["name"] for t in seen[0]["tools"]] == ["living_room_"]

    wire_tools(h, {"tool:a b": ("1", lambda p: p), "tool:a_b": ("2", lambda p: p)})
    with pytest.raises(ValueError, match='two Link in nodes for the tool "a_b"'):
        await h.input({"payload": "x"})
    await h.stop()


async def test_no_tools_is_a_plain_question() -> None:
    h, seen = await claude_agent([final("hi")])
    wire_tools(h, {})
    out = await ask(h, "hello")
    assert out["payload"] == "hi" and "tools" not in out["llm"]
    assert "tools" not in seen[0]
    await h.stop()


async def test_openai_compatible_tool_calls() -> None:
    call = {"id": "call_1", "type": "function", "function": {"name": "temp", "arguments": '{"input": "kitchen"}'}}
    ollama = {"function": {"name": "temp", "arguments": {"input": "garage"}}}  # Ollama: an object, no id
    h, seen = await openai_agent([openai_msg(calls=[call, ollama]), openai_msg("Kitchen 21 °C, garage 12 °C.")])
    wire_tools(h, {"tool:temp": ("Temperature of a room", lambda p: {"kitchen": 21, "garage": 12}[p])})
    out = await ask(h)
    assert out["payload"] == "Kitchen 21 °C, garage 12 °C."
    assert [c["output"] for c in out["llm"]["tools"]] == [21, 12]
    assert out["llm"]["input_tokens"] == 10
    assert seen[0]["tools"][0]["function"]["name"] == "temp"
    assert seen[0]["tools"][0]["function"]["description"] == "Temperature of a room"
    assert seen[1]["messages"][-3:] == [
        {"role": "assistant", "content": None, "tool_calls": [call, ollama]},
        {"role": "tool", "tool_call_id": "call_1", "content": "21"},
        {"role": "tool", "tool_call_id": "", "content": "12"},
    ]
    await h.stop()


def test_config_limits() -> None:
    with pytest.raises(ValidationError):
        AiAgent.Config.model_validate({"max_steps": 0})
    with pytest.raises(ValidationError):
        AiAgent.Config.model_validate({"tool_timeout": 0})
