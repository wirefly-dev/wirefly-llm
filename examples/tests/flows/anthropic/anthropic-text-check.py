import asyncio

LABEL = 'Claude · Claude answers, with the fallback asked'
SETTLE = 2.0


def verdict(msgs):
    m = msgs[0]
    return len(msgs) == 1 and m['payload'] == 'sys|cba|default' and m['llm']['model'] == 'claude-opus-5-5' and m['llm']['output_tokens'] == 5, msgs


async def decide(send):
    await asyncio.sleep(SETTLE)
    msgs = context.get("msgs", [])
    try:
        ok, shown = verdict(msgs)
    except Exception as exc:
        ok, shown = False, repr(exc)
    ok = bool(ok)
    node.status("green" if ok else "red", "as expected" if ok else f"got {shown!r}"[:120])
    await send({"payload": shown, "ok": ok, "topic": LABEL})


def on_message(msg, send):
    msgs = context.get("msgs", []) + [msg]
    context.set("msgs", msgs)
    if len(msgs) == 1:
        context.set("task", asyncio.ensure_future(decide(send)))
