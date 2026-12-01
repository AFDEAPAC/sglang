"""[s15ls] SGLANG_GFX942_LINGER_SPIN_S=<seconds> (default 0 = off): after each request arrives and after each scheduler
output, the HTTP / tokenizer process's event loop keeps spinning (await asyncio.sleep(0)) until that many seconds have
passed without either, instead of blocking in epoll.

The main process has one Python thread (the asyncio loop); idle, it sleeps in epoll and its core drops into C1 and to a
low clock, so the next request pays the wake-up in its HTTP parse and tokenization. Spinning only polls with a zero
timeout: every ready callback still runs in the same order, nothing about a request or a response changes, and the
cost is one busy core for the linger window after the last activity.
"""
import asyncio
import os
import time

LINGER_S = float(os.environ.get("SGLANG_GFX942_LINGER_SPIN_S", "0") or 0)
_deadline = [0.0]
_task = [None]


async def _spin():
    try:
        while time.monotonic() < _deadline[0]:
            await asyncio.sleep(0)
    finally:
        _task[0] = None


def kick() -> None:
    _deadline[0] = time.monotonic() + LINGER_S
    if _task[0] is None:
        try:
            _task[0] = asyncio.get_running_loop().create_task(_spin())
        except RuntimeError:  # no running loop in this thread
            pass
