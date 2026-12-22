"""Writes examples/tests: the test flows of the pack, run in a real Wirefly (tests/test_flows.py).

No real model: HTTP-in nodes of the same Wirefly play an OpenAI-compatible server and Anthropic's API, and
the Ask AI nodes are pointed at them. Each check is a small flow ending in a Function that gathers what
arrives and decides after SETTLE seconds, a Light on the Tests page, and a link to the Summary tab.

    uv run python scripts/build_test_flows.py
"""

from __future__ import annotations

import shutil
import textwrap
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parent.parent / "examples" / "tests"
CHANNEL = "llm-tests-results"
BASE = "http://127.0.0.1:${WIREFLY_PORT:-1890}"  # the pytest sets WIREFLY_PORT, `wirefly run` too

TABS = {"openai": "OpenAI-compatible", "anthropic": "Claude", "agent": "AI agent"}


@dataclass
class Check:
    tab: str
    slug: str
    label: str
    nodes: list[dict[str, Any]]  # ids local to the check; a wire to "check" reaches the deciding Function
    verdict: str  # body of verdict(msgs) -> (ok, shown)


def n(id_: str, type_: str, x: int, dy: int, config: dict[str, Any] | None = None, to: list[str] | None = None) -> dict:
    return {"id": id_, "type": type_, "x": x, "y": dy, "config": config or {}, "wires": [to] if to is not None else []}


def inject(payload: Any, to: str, x: int = 0, dy: int = 0, id_: str = "in") -> dict:
    return n(
        id_,
        "inject",
        x,
        dy,
        {
            "name": "send",
            "once": True,
            "payload": yaml.safe_dump(payload, default_flow_style=True).strip()
            if not isinstance(payload, str)
            else payload,
        },
        [to],
    )


def fn(id_: str, code: str, to: list[str], x: int, dy: int = 0) -> dict:
    body = textwrap.indent(textwrap.dedent(code).strip(), "    ")
    return n(id_, "function", x, dy, {"name": id_, "code": f"def on_message(msg, send):\n{body}\n"}, to)


# the fake servers: an HTTP in, a Function writing the answer from the request, an HTTP response
OPENAI_ANSWER = """\
body = msg["payload"]
asked = body["messages"][-1]["content"]
system = body["messages"][0]["content"] if body["messages"][0]["role"] == "system" else ""
if "response_format" in body:
    content = '{"room": "bedroom", "action": "heat"}'
else:
    content = f"{system}|{asked.upper()}"
msg["payload"] = {
    "model": body["model"] + "-served",
    "choices": [{"message": {"role": "assistant", "content": content}, "finish_reason": "stop"}],
    "usage": {"prompt_tokens": 7, "completion_tokens": 3},
}
return msg"""

ANTHROPIC_ANSWER = """\
body = msg["payload"]
asked = body["messages"][-1]["content"]
if asked == "refuse":
    content, stop = [], "refusal"
else:
    text = f"{body.get('system', '')}|{asked[::-1]}|{body.get('fallbacks')}"
    content, stop = [{"type": "text", "text": text}], "end_turn"
msg["payload"] = {
    "id": "msg_test", "type": "message", "role": "assistant", "model": body["model"],
    "content": content, "stop_reason": stop, "stop_sequence": None,
    "stop_details": {"type": "refusal", "category": "cyber", "explanation": "not this"} if stop == "refusal" else None,
    "usage": {"input_tokens": 11, "output_tokens": 5},
}
return msg"""

# the agent fakes: first call the tool named in the question, then answer with what it said
AGENT_OPENAI = """\
body = msg["payload"]
last = body["messages"][-1]
if last["role"] == "tool":
    message = {"role": "assistant", "content": "tool said " + last["content"]}
else:
    names = [t["function"]["name"] for t in body.get("tools", [])]
    call = {"id": "c1", "type": "function", "function": {"name": last["content"], "arguments": '{"input": "21"}'}}
    message = {"role": "assistant", "content": None, "tool_calls": [call]} if last["content"] in names else {"role": "assistant", "content": "no such tool"}
msg["payload"] = {"model": body["model"], "choices": [{"message": message, "finish_reason": "stop"}], "usage": {"prompt_tokens": 1, "completion_tokens": 1}}
return msg"""

AGENT_ANTHROPIC = """\
body = msg["payload"]
last = body["messages"][-1]["content"]
if isinstance(last, list):
    content, stop = [{"type": "text", "text": "tool said " + last[0]["content"]}], "end_turn"
else:
    about = {t["name"]: t["description"] for t in body.get("tools", [])}
    content, stop = [{"type": "tool_use", "id": "tu1", "name": last, "input": {"input": about.get(last, "?")}}], "tool_use"
msg["payload"] = {
    "id": "msg_test", "type": "message", "role": "assistant", "model": body["model"],
    "content": content, "stop_reason": stop, "stop_sequence": None, "usage": {"input_tokens": 2, "output_tokens": 1},
}
return msg"""


def tool(channel: str, name: str, code: str) -> list[dict]:
    """A tool flow: Link in tool:<name>, a Function, Link out in return mode."""
    return [
        n("tool", "link-in", 0, 240, {"name": name, "channel": channel}, ["work"]),
        fn("work", code, ["back"], 230, 240),
        n("back", "link-out", 460, 240, {"mode": "return"}, None),
    ]


def agent(to: list[str], **config: Any) -> dict:
    return n("ask", "ai-agent", 230, 0, {"name": "agent", **config}, to)


def fake(path: str, code: str, dy: int) -> list[dict]:
    return [
        n("ep", "http-in", 230, dy, {"method": "POST", "url": path}, ["answer"]),
        fn("answer", code, ["resp"], 460, dy),
        n("resp", "http-response", 690, dy, {}, None),
    ]


def ask(to: list[str], **config: Any) -> dict:
    return n("ask", "ask-ai", 230, 0, {"name": "ask", **config}, to)


def caught(payload: Any, **config: Any) -> list[dict]:
    return [
        inject(payload, "ask"),
        ask([], **config),
        n("catch", "catch", 460, 60, {"scope": "selected nodes", "nodes": ["ask"]}, ["check"]),
    ]


ERR = "shown = [m.get('error', {}).get('message', 'no error') for m in msgs]\n"


def openai(name: str) -> tuple[dict[str, str], list[dict]]:
    """The Ask AI settings and the fake server of a check (a route of its own)."""
    return {"provider": "openai", "base_url": f"{BASE}/fake-{name}/v1"}, fake(
        f"/fake-{name}/v1/chat/completions", OPENAI_ANSWER, 120
    )


def claude(name: str) -> tuple[dict[str, str], list[dict]]:
    return {"api_key": "test-key", "base_url": f"{BASE}/fake-{name}"}, fake(
        f"/fake-{name}/v1/messages", ANTHROPIC_ANSWER, 120
    )


OA_TEXT, OA_JSON = openai("openai-text"), openai("openai-json")
AG_OPENAI = (
    {"provider": "openai", "base_url": f"{BASE}/fake-agent-openai/v1"},
    fake("/fake-agent-openai/v1/chat/completions", AGENT_OPENAI, 120),
)
AG_CLAUDE = (
    {"api_key": "test-key", "base_url": f"{BASE}/fake-agent-claude"},
    fake("/fake-agent-claude/v1/messages", AGENT_ANTHROPIC, 120),
)
CL_TEXT, CL_REFUSAL = claude("claude-text"), claude("claude-refusal")

CHECKS = [
    Check(
        "openai",
        "text",
        "Text answer, with the instructions",
        [inject('"ping"', "ask"), ask(["check"], **OA_TEXT[0], system="be brief", model="tiny"), *OA_TEXT[1]],
        "m = msgs[0]\nreturn len(msgs) == 1 and m['payload'] == 'be brief|PING' and m['llm']['model'] == 'tiny-served' and m['llm']['input_tokens'] == 7, msgs",
    ),
    Check(
        "openai",
        "json",
        "A JSON schema gives an object",
        [
            inject({"said": "cold"}, "ask"),
            ask(["check"], **OA_JSON[0], json_schema='{"type": "object"}'),
            *OA_JSON[1],
        ],
        "return [m['payload'] for m in msgs] == [{'room': 'bedroom', 'action': 'heat'}], msgs",
    ),
    Check(
        "openai",
        "unreachable",
        "A server out of reach is an error",
        caught('"hi"', provider="openai", base_url="http://127.0.0.1:9/v1", timeout=5),
        ERR + "return len(msgs) == 1 and 'cannot reach http://127.0.0.1:9/v1' in shown[0], shown",
    ),
    Check(
        "anthropic",
        "text",
        "Claude answers, with the fallback asked",
        [inject('"abc"', "ask"), ask(["check"], **CL_TEXT[0], system="sys"), *CL_TEXT[1]],
        "m = msgs[0]\nreturn len(msgs) == 1 and m['payload'] == 'sys|cba|default' and m['llm']['model'] == 'claude-opus-5-5' and m['llm']['output_tokens'] == 5, msgs",
    ),
    Check(
        "anthropic",
        "refusal",
        "A refusal is an error",
        [*caught('"refuse"', **CL_REFUSAL[0], model="claude-haiku-5-5"), *CL_REFUSAL[1]],
        ERR + "return len(msgs) == 1 and 'declined the request: not this' in shown[0], shown",
    ),
    Check(
        "agent",
        "openai",
        "A local model calls a tool flow",
        [
            inject('"llmtest_double"', "ask"),
            agent(["check"], **AG_OPENAI[0]),
            *AG_OPENAI[1],
            *tool("tool:llmtest_double", "Doubles a number", "msg['payload'] = int(msg['payload']) * 2\nreturn msg"),
        ],
        "m = msgs[0]\nreturn len(msgs) == 1 and m['payload'] == 'tool said 42' and m['llm']['tools'] == [{'tool': 'llmtest_double', 'input': '21', 'output': 42}], msgs",
    ),
    Check(
        "agent",
        "claude",
        "Claude calls a tool flow, named by its Link in",
        [
            inject('"llmtest_shout"', "ask"),
            agent(["check"], **AG_CLAUDE[0]),
            *AG_CLAUDE[1],
            *tool("tool:llmtest_shout", "says it louder", "msg['payload'] = msg['payload'].upper() + '!'\nreturn msg"),
        ],
        "m = msgs[0]\nreturn len(msgs) == 1 and m['payload'] == 'tool said SAYS IT LOUDER!' and m['llm']['model'] == 'claude-opus-5-5', msgs",
    ),
]

CHECK_CODE = """\
import asyncio

LABEL = {label!r}
SETTLE = 2.0


def verdict(msgs):
{verdict}


MSGS = []  # not in the context, which is kept: the code runs afresh at each start, so a restart runs the check again
RUN = {{}}  # the pending verdict


async def decide(send):
    await asyncio.sleep(SETTLE)
    msgs = MSGS[:]
    try:
        ok, shown = verdict(msgs)
    except Exception as exc:
        ok, shown = False, repr(exc)
    ok = bool(ok)
    node.status("green" if ok else "red", "as expected" if ok else f"got {{shown!r}}"[:120])
    await send({{"payload": shown, "ok": ok, "topic": LABEL}})


def on_message(msg, send):
    MSGS.append(msg)
    if len(MSGS) == 1:
        RUN["task"] = asyncio.ensure_future(decide(send))
"""

SUMMARY_CODE = '''\
TOTAL = {total}


def on_message(msg, send):
    """Counts the results of the checks (one per Light of the Tests page)."""
    results = context.get("results", {{}})
    results[msg["topic"]] = bool(msg.get("ok"))
    context.set("results", results)
    failed = sorted(k for k, ok in results.items() if not ok)
    passed = sum(results.values())
    ok = passed == TOTAL
    text = f"{{passed}}/{{TOTAL}} passed"
    if failed:
        text += " — failed: " + ", ".join(failed)
    elif len(results) < TOTAL:
        text += f" — {{TOTAL - len(results)}} waiting"
    node.status("green" if ok else ("red" if failed else "blue"), text[:120])
    return {{"payload": text, "ok": ok, "topic": "All tests"}}
'''


def dump(path: Path, data: Any) -> None:
    path.write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True, width=110))


def build() -> None:
    if ROOT.exists():
        shutil.rmtree(ROOT)
    flows_dir = ROOT / "flows"
    flows_dir.mkdir(parents=True)
    layouts = [
        {"id": "llm-summary-light", "x": 0, "y": 0, "w": 3, "h": 1},
        {"id": "llm-summary-text", "x": 3, "y": 0, "w": 9, "h": 1},
    ]
    order = ["llm-summary"]
    for tab, title in TABS.items():
        (flows_dir / tab).mkdir()
        nodes = [n(f"{tab}-report", "link-out", 1380, -90, {"name": "to the summary", "channel": CHANNEL})]
        y = 0
        for c in [c for c in CHECKS if c.tab == tab]:
            base = f"{tab}-{c.slug}"
            label = f"{title} · {c.label}"
            check_id, light_id = f"{base}-check", f"{base}-light"
            local = {node["id"]: f"{base}-{node['id']}" for node in c.nodes} | {"check": check_id}
            for node in c.nodes:
                node = yaml.safe_load(yaml.safe_dump(node))  # a copy
                node["id"] = local[node["id"]]
                node["y"] += y
                node["wires"] = [[local[w] for w in out] for out in node["wires"]]
                if node["type"] == "catch":
                    node["config"]["nodes"] = [local[i] for i in node["config"]["nodes"]]
                nodes.append(node)
            (flows_dir / tab / f"{base}-check.py").write_text(
                CHECK_CODE.format(label=label, verdict=textwrap.indent(c.verdict, "    "))
            )
            code = {"$file": f"{tab}/{base}-check.py"}
            nodes.append(
                n(
                    check_id,
                    "function",
                    920,
                    y,
                    {"name": f"check: {c.label}", "code": code},
                    [light_id, f"{tab}-report"],
                )
            )
            nodes.append(
                n(light_id, "ui-light", 1150, y, {"name": c.label, "group": "Tests", "label": label, "property": "ok"})
            )
            i = len(layouts) - 2
            layouts.append({"id": light_id, "x": 3 * i % 12, "y": 1 + i // 4, "w": 3, "h": 1})
            y += 160
        dump(flows_dir / f"{tab}.yaml", {"id": tab, "label": title, "nodes": nodes})
        order.append(tab)

    (flows_dir / "llm-summary").mkdir()
    (flows_dir / "llm-summary" / "llm-summary-count.py").write_text(SUMMARY_CODE.format(total=len(CHECKS)))
    summary = [
        n("llm-summary-in", "link-in", 0, 0, {"name": "results", "channel": CHANNEL}, ["llm-summary-count"]),
        n(
            "llm-summary-count",
            "function",
            230,
            0,
            {"name": "count the results", "code": {"$file": "llm-summary/llm-summary-count.py"}},
            ["llm-summary-light", "llm-summary-text"],
        ),
        n(
            "llm-summary-light",
            "ui-light",
            460,
            0,
            {"name": "All tests", "group": "Tests", "label": "All tests", "property": "ok"},
        ),
        n("llm-summary-text", "ui-text", 460, 90, {"name": "Results", "group": "Tests", "label": "Results"}),
    ]
    dump(flows_dir / "llm-summary.yaml", {"id": "llm-summary", "label": "Summary", "nodes": summary})
    (ROOT / "dashboard.yaml").write_text(
        yaml.safe_dump({"pages": ["Tests"], "layouts": {"Tests": layouts}}, sort_keys=False)
    )
    (ROOT / "wirefly.yaml").write_text(yaml.safe_dump({"name": "llm-tests", "flows": order}, sort_keys=False))
    print(f"{len(CHECKS)} checks in {len(order)} tabs → {ROOT}")


if __name__ == "__main__":
    build()
