"""[s15tm] SGLANG_GFX942_TAIL_META_ASYNC=1 (default off): build the decoder SWA bounded-replay tail metadata at the
tail switch (layer late_layer_start) instead of in init_forward_metadata, before layer 0.

The tail metadata (DeepseekV4HipRadixBackend._build_late_layer_tail_metadata) is first needed when the model enters the
tail, about 20 layers after the GPU started; built there, its host time runs while the GPU executes the full layers
instead of delaying the first one. With the env var the build's one blocking H2D copy (the tail lengths) is a pinned
non-blocking copy, so the build never waits for the busy stream. It reads a shallow snapshot of the forward batch taken
in init_forward_metadata (the field references of that moment), and the backend's tail_forward_metadata becomes a
property that builds on first read, so every reader still gets the object the eager build would have made.
The model reads the tail before layer 0 only for "is there a tail" and scatter_indices (never set by the eager build);
lazy_tail() hands it a stand-in that builds on any other attribute and resolve() swaps in the real tail at the switch.
SGLANG_GFX942_TAIL_META_ASYNC_CHECK=n: the first n deferred builds also build eagerly in init_forward_metadata and
compare every field (tensors with torch.equal) when the deferred one is built; the result is logged.
"""
import copy
import dataclasses
import logging
import os

import msgspec
import torch

logger = logging.getLogger(__name__)

ENABLED = os.environ.get("SGLANG_GFX942_TAIL_META_ASYNC", "0").lower() in ("1", "true")
_CHECK = [int(os.environ.get("SGLANG_GFX942_TAIL_META_ASYNC_CHECK", "0"))]
_STATS = {"deferred": 0, "at_switch": 0, "early": 0, "checks": 0, "mismatches": 0}
# topk_metadata: plan_topk_v2 leaves its new_empty buffer unwritten on devices without thread-block clusters (gfx942),
# so both builds hold uninitialized memory there
_SKIP_ATTRS = frozenset({"forward_batch", "token_to_kv_pool", "req_to_token", "backend", "topk_metadata"})


def defer(backend, forward_batch) -> None:
    d = backend.__dict__
    d["_s15tm_fm"] = None
    d["_s15tm_pending"] = copy.copy(forward_batch)
    _STATS["deferred"] += 1
    if _CHECK[0] > 0:
        _CHECK[0] -= 1
        d["_s15tm_ref"] = backend._build_late_layer_tail_metadata(forward_batch)


def _build(backend):
    d = backend.__dict__
    snap = d["_s15tm_pending"]
    d["_s15tm_pending"] = None
    fm = backend._build_late_layer_tail_metadata(snap)
    d["_s15tm_fm"] = fm
    ref = d.pop("_s15tm_ref", None)
    if ref is not None:
        _check(ref, fm)
    if _STATS["at_switch"] + _STATS["early"] == 1:
        logger.warning("[s15tm] first deferred tail metadata build done (%s)", _STATS)
    return fm


def _get(self):
    if self.__dict__.get("_s15tm_pending") is not None:
        _STATS["early"] += 1
        return _build(self)
    return self.__dict__.get("_s15tm_fm")


def _set(self, value):
    d = self.__dict__
    d["_s15tm_pending"] = None
    d.pop("_s15tm_ref", None)
    d["_s15tm_fm"] = value


def install(cls) -> None:
    cls.tail_forward_metadata = property(_get, _set)
    logger.warning("[s15tm] %s.tail_forward_metadata is built at the tail switch (check %d)", cls.__name__, _CHECK[0])


class _LazyTail:
    """The LateLayerTail before the tail switch: the eager build sets neither scatter_indices nor real_rows_count;
    any other attribute builds the tail metadata now."""

    __slots__ = ("_backend",)
    scatter_indices = None
    real_rows_count = None

    def __init__(self, backend):
        self._backend = backend

    def resolve(self):
        return self._backend.tail_forward_metadata.late_layer_tail

    def __getattr__(self, name):
        return getattr(self.resolve(), name)


def lazy_tail(backend):
    if backend.__dict__.get("_s15tm_pending") is not None:
        return _LazyTail(backend)
    return backend.tail_forward_metadata.late_layer_tail


def resolve(tail):
    if not isinstance(tail, _LazyTail):
        return tail
    backend = tail._backend
    if backend.__dict__.get("_s15tm_pending") is not None:
        _STATS["at_switch"] += 1
        _build(backend)
    return backend.tail_forward_metadata.late_layer_tail


def _cmp(a, b, path, out, seen, depth):
    if len(out) >= 8 or depth > 10:
        return
    if isinstance(a, torch.Tensor) or isinstance(b, torch.Tensor):
        if not (isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor)):
            out.append(f"{path}: {type(a).__name__} vs {type(b).__name__}")
        elif a.shape != b.shape or a.dtype != b.dtype or a.device != b.device:
            out.append(f"{path}: {tuple(a.shape)} {a.dtype} {a.device} vs {tuple(b.shape)} {b.dtype} {b.device}")
        elif not torch.equal(a, b):
            out.append(f"{path}: {int((a != b).sum())} of {a.numel()} values differ")
        return
    if type(a) is not type(b):
        out.append(f"{path}: {type(a).__name__} vs {type(b).__name__}")
        return
    if a is None or isinstance(a, (bool, int, float, str, bytes, range)):
        if a != b and not (isinstance(a, float) and a != a and b != b):
            out.append(f"{path}: {a!r} vs {b!r}")
        return
    key = (id(a), id(b))
    if key in seen:
        return
    seen.add(key)
    if isinstance(a, msgspec.Struct):
        names = [f.name for f in msgspec.structs.fields(type(a))]
    elif dataclasses.is_dataclass(a) and not isinstance(a, type):
        names = [f.name for f in dataclasses.fields(a)]
    elif isinstance(a, dict):
        if list(a.keys()) != list(b.keys()):
            out.append(f"{path}: keys {list(a.keys())[:6]} vs {list(b.keys())[:6]}")
            return
        for k in a:
            _cmp(a[k], b[k], f"{path}[{k!r}]", out, seen, depth + 1)
        return
    elif isinstance(a, (list, tuple)):
        if len(a) != len(b):
            out.append(f"{path}: len {len(a)} vs {len(b)}")
            return
        for i, (x, y) in enumerate(zip(a, b)):
            _cmp(x, y, f"{path}[{i}]", out, seen, depth + 1)
        return
    elif type(a).__module__ == "numpy":
        import numpy as np

        if not np.array_equal(a, b):
            out.append(f"{path}: numpy values differ")
        return
    elif hasattr(a, "__dict__"):
        names = list(vars(a))
    elif any(getattr(c, "__slots__", None) for c in type(a).__mro__):
        slots = [getattr(c, "__slots__", ()) for c in type(a).__mro__]
        names = [s for sl in slots for s in ((sl,) if isinstance(sl, str) else sl) if hasattr(a, s) or hasattr(b, s)]
    else:
        if a is not b and a != b:
            out.append(f"{path}: {type(a).__name__} differs")
        return
    for n in names:
        if n in _SKIP_ATTRS:
            continue
        _cmp(getattr(a, n, None), getattr(b, n, None), f"{path}.{n}", out, seen, depth + 1)


def _check(ref, got) -> None:
    out = []
    _cmp(ref, got, "tail_meta", out, set(), 0)
    _STATS["checks"] += 1
    _STATS["mismatches"] += bool(out)
    tail = got.late_layer_tail
    logger.warning(
        "[s15tm] check %d: %s (tail rows %s, lens %s)%s",
        _STATS["checks"],
        "MISMATCH" if out else "match",
        None if tail is None else tail.token_indices.shape[0],
        None if tail is None else list(tail.extend_seq_lens_cpu)[:4],
        "" if not out else " | " + " | ".join(out),
    )
