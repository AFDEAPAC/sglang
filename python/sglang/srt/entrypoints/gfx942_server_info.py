"""[s15si] SGLANG_GFX942_SERVER_INFO_CACHE=1 (default off): /server_info served from cached JSON bytes while its inputs
equal (type-strict) the inputs those bytes were built from.

The ~38 KB body is the startup configuration (build_server_info: server_args.resolved_dict(), memoized after resolution,
+ launch_command, scheduler_info, kv_events), startup_time, the scheduler's internal state (still fetched on every call),
version and frontend. The stock handler walks the whole payload twice per call (redact_watermark_secrets,
msgspec_to_builtins) before orjson, most of its Python time. Here the body is built once by the stock steps with a
placeholder string as internal_states and split around it; internal_states goes through the same three steps on its own
(orjson output composes; redact_watermark_secrets decides by dict key and "internal_states" is not one of its names).
Later calls reuse both parts while build_server_info's result, startup_time, version and the internal states compare
equal to deep copies of the cached inputs (recursively, with exact types: 1 / 1.0 / True and 0.0 / -0.0 never alias),
and rebuild otherwise, so the bytes served are the stock handler's. Anything orjson or deepcopy rejects, or inputs that
never compare equal to their own copy, switch the cache off (stock path from then on).
SGLANG_GFX942_SERVER_INFO_CACHE_CHECK=n: the first n calls also build the stock body and compare the bytes (logged).
"""
import copy
import dataclasses
import logging
import math
import os

import msgspec
from fastapi.responses import Response

logger = logging.getLogger(__name__)

ENABLED = os.environ.get("SGLANG_GFX942_SERVER_INFO_CACHE", "0").lower() in ("1", "true")
_CHECK = [int(os.environ.get("SGLANG_GFX942_SERVER_INFO_CACHE_CHECK", "0"))]
_PH = "\x00s15si:internal_states\x00"
_st = {"off": False, "static": None, "head": None, "tail": None, "istates": None, "ibytes": None, "hits": 0, "builds": 0,
       "ibuilds": 0}
_SCALARS = (str, int, bool, type(None), bytes)


def _same(a, b) -> bool:
    t = type(a)
    if t is not type(b):
        return False
    if t is dict:
        if len(a) != len(b):
            return False
        for (ka, va), (kb, vb) in zip(a.items(), b.items()):
            if type(ka) is not type(kb) or ka != kb or not _same(va, vb):
                return False
        return True
    if t is list or t is tuple:
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    if t is float:
        if a != a:
            return b != b
        return a == b and math.copysign(1.0, a) == math.copysign(1.0, b)
    if t in _SCALARS:
        return a == b
    if isinstance(a, msgspec.Struct):
        return all(_same(getattr(a, f.name), getattr(b, f.name)) for f in msgspec.structs.fields(t))
    if dataclasses.is_dataclass(a) and not isinstance(a, type):
        return all(_same(getattr(a, f.name), getattr(b, f.name)) for f in dataclasses.fields(a))
    if t is set or t is frozenset:
        return a == b and all(type(x) in _SCALARS for x in a)
    try:
        return a is b or bool(a == b)
    except Exception:
        return False


def _off(why):
    _st["off"] = True
    logger.warning("[s15si] /server_info cache off: %s", why)


def response(static, extra, internal_states, dumps_json, redact, to_builtins):
    """static = build_server_info(...); extra = the (key, value) pairs the stock handler adds after it, in order,
    with ("internal_states", None) in its place. Returns the Response, or None for the stock path."""
    if _st["off"]:
        return None
    try:
        fixed = (static, extra)
        if _st["static"] is None or not _same(fixed, _st["static"]):
            if _st["builds"] > 8 and _st["builds"] * 2 > _st["hits"]:
                return _off("the startup part keeps changing")
            content = {**static}
            for k, v in extra:
                content[k] = _PH if k == "internal_states" else v
            body = dumps_json(to_builtins(redact(content)))
            ph = dumps_json(_PH)
            if body.count(ph) != 1:
                return _off("placeholder not unique")
            snap = copy.deepcopy(fixed)
            if not _same(fixed, snap):
                return _off("the startup part does not compare equal to its own copy")
            i = body.index(ph)
            _st.update(static=snap, head=body[:i], tail=body[i + len(ph):])
            _st["builds"] += 1
        if _st["istates"] is None or not _same(internal_states, _st["istates"]):
            _st["ibytes"] = dumps_json(to_builtins(redact(internal_states)))
            # unpickled for this call only: nothing else holds or mutates it
            _st["istates"] = internal_states
            _st["ibuilds"] += 1
        out = _st["head"] + _st["ibytes"] + _st["tail"]
    except Exception as e:  # orjson / deepcopy rejects a value: the stock path has its own fallback
        return _off(f"{type(e).__name__}: {e}")
    _st["hits"] += 1
    if _CHECK[0] > 0:
        _CHECK[0] -= 1
        content = {**static}
        for k, v in extra:
            content[k] = internal_states if k == "internal_states" else v
        try:
            ref = dumps_json(to_builtins(redact(content)))
        except TypeError:
            ref = None
        logger.warning("[s15si] check: %s (%d bytes; calls %d, body builds %d, internal-state builds %d)",
                       "identical" if ref == out else "DIFFERENT", len(out), _st["hits"], _st["builds"], _st["ibuilds"])
        if ref != out:
            return None
    return Response(content=out, status_code=200, media_type="application/json")
