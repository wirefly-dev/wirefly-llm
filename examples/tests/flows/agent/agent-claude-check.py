import asyncio

LABEL = 'AI agent · Claude calls a tool flow, named by its Link in'
SETTLE = 2.0


def verdict(msgs):
    m = msgs[0]
    return len(msgs) == 1 and m['payload'] == 'tool said SAYS IT LOUDER!' and m['llm']['model'] == 'claude-opus-5-5', msgs


MSGS = []  # not in the context, which is kept: the code runs afresh at each start, so a restart runs the check again
RUN = {}  # the pending verdict


async def decide(send):
    await asyncio.sleep(SETTLE)
    msgs = MSGS[:]
    try:
        ok, shown = verdict(msgs)
    except Exception as exc:
        ok, shown = False, repr(exc)
    ok = bool(ok)
    node.status("green" if ok else "red", "as expected" if ok else f"got {shown!r}"[:120])
    await send({"payload": shown, "ok": ok, "topic": LABEL})


def on_message(msg, send):
    MSGS.append(msg)
    if len(MSGS) == 1:
        RUN["task"] = asyncio.ensure_future(decide(send))
