import asyncio

LABEL = 'OpenAI-compatible · A server out of reach is an error'
SETTLE = 2.0


def verdict(msgs):
    shown = [m.get('error', {}).get('message', 'no error') for m in msgs]
    return len(msgs) == 1 and 'cannot reach http://127.0.0.1:9/v1' in shown[0], shown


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
