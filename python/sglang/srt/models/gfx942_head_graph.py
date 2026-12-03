"""[s19hg] The full layers (start_layer .. late_layer_start - 1) of a single-request V4.1 prefill CP extend on gfx942 from
bucketed breakable graphs (installed by patch_headgraph.py as sglang/srt/models/gfx942_head_graph.py; SESSION 19).

SGLANG_GFX942_HEAD_GRAPH=1 (default off = inert). DeepseekV4Model._forward_layers_hc_pre_from_prev hands the starting state
of its layer loop to run(); a returned state holds the live local rows after layer late_layer_start - 1 and the loop goes
on at the tail switch (None: the eager loop runs every layer).

Eligible: a HIP prefill CP extend without speculative, attn_cp_size in SGLANG_GFX942_HEAD_GRAPH_CP (default 8), one request
of SGLANG_GFX942_HEAD_GRAPH_MIN_TOKENS..MAX_TOKENS (512..8192) extend tokens, a bounded-replay tail, no DSpark or hidden
capture, outside any other capture, after one forward of at least the chunked-prefill size (the lazily sized workspaces
have grown). Only batch-global facts decide, so every rank takes the same path.
[cpdsg] SGLANG_GFX942_HEAD_GRAPH_DSPARK=1 (default: SGLANG_DSV41_HIP_PREFILL_CP_DSPARK_GRAPH): a DSpark target extend
is eligible too when every DSpark capture layer comes after late_layer_start: the full layers produce no aux state
(the tail loop or the tail graph captures it) and DSpark's FULL hidden capture reads only rows after the last layer.

Buckets: a graph serves every extend whose local row count L (the CP-padded share: ceil(T / cp) rounded up to the CP
alignment, 8 rows for interleave CP8) rounds up to the same multiple B of SGLANG_GFX942_HEAD_GRAPH_STEP (32) rows, and is
captured the first time a request of its bucket arrives; nothing is keyed by the exact length. Rows L..B-1 are padding: zero at allocation, never stored to a KV cache and never read by a real row
(every captured op is row-wise and the collectives only move rows).

What reads per-request state runs as an eager break against the live forward batch and the first L rows only
(deepseek_v4.py asks in_scope() at three sites), as in the framework's prefill graph: the CP KV gather + fused SWA store,
the attention core (its output goes into the segment's buffer, padding rows zeroed) and forward_low_ratio_sources
(compressor + indexer of the kv / index source layers). Everything else is captured: the fused mHC boundaries, norms,
projections, RoPE, wo_a / wo_b, the engram layers and the CP MoE body of gfx942_cp_moe / gfx942_cp4_moe (fp8 all-gather,
local router, a16wmix, shared expert, accumulate, int8 / RCCL reduce-scatter), whose capture this module allows inside
its own captures.

All buckets share one private graph pool and one set of max-size static input / output buffers; the body copies its
output state into the output buffers, so no bucket keeps tensors alive in the pool. Every capture runs on one stream
(freed pool blocks are reusable only on the stream they were freed on) and, with SGLANG_GFX942_HEAD_GRAPH_PRIME (default
on), the first capture records the largest bucket first, so later buckets are carved from its freed pool blocks
(captured smallest-first, every larger bucket would need new pool segments: ~320 / 450 MiB for 512 / 768 rows). Capture: one eager warmup (real
collectives, live breaks), then BreakableCUDAGraphCapture under parallel_state.graph_capture and the graph_capture of the
attention CP group, with no-op break stubs (the capture pass writes nothing to the caches); the ranks agree on success
through a CPU all-reduce and a failure anywhere disables the head graph on every rank.
SGLANG_GFX942_HEAD_GRAPH_MAX_MIB (2048): no new bucket is captured once the graphs use that much (decided by all ranks).
SGLANG_GFX942_HEAD_GRAPH_CHECK=n: the first n replays also run the eager layers on copies of the live inputs (twice on the
first check) and log graph vs eager next to eager vs eager. SGLANG_GFX942_HEAD_GRAPH_TIMING=1: per-replay host time of
the segments and of each break kind. SGLANG_GFX942_HEAD_GRAPH_MOE_STOCK=1: the captures keep the stock CP MoE (debug).
"""

import logging
import os
import time
from contextlib import ExitStack, contextmanager, nullcontext

import torch

logger = logging.getLogger(__name__)


def _on(name, default="0"):
    return os.environ.get(name, default).lower() in ("1", "true")


ENABLED = _on("SGLANG_GFX942_HEAD_GRAPH")
# [vcp] SGLANG_DSV41_HIP_PREFILL_CP_VISION=1: a batch with multimodal inputs runs the eager layers ('mm'): the captured
# layers route every row as text
_VCP = _on("SGLANG_DSV41_HIP_PREFILL_CP") and _on("SGLANG_DSV41_HIP_PREFILL_CP_VISION")
_CP_SIZES = {int(x) for x in os.environ.get("SGLANG_GFX942_HEAD_GRAPH_CP", "8").replace(" ", "").split(",") if x}
_MIN_TOKENS = int(os.environ.get("SGLANG_GFX942_HEAD_GRAPH_MIN_TOKENS", "512"))
_MAX_TOKENS = int(os.environ.get("SGLANG_GFX942_HEAD_GRAPH_MAX_TOKENS", "8192"))
_STEP = max(1, int(os.environ.get("SGLANG_GFX942_HEAD_GRAPH_STEP", "32")))
_MAX_MIB = float(os.environ.get("SGLANG_GFX942_HEAD_GRAPH_MAX_MIB", "2048"))
# [s27mib] SGLANG_GFX942_HEAD_GRAPH_MIB_CAPTURE_ONLY=1: the cap counts the capture pass only, not the eager warmup's
# allocator growth (re-counted after every flush_cache / empty_cache)
_MIB_CAPTURE_ONLY = _on("SGLANG_GFX942_HEAD_GRAPH_MIB_CAPTURE_ONLY")
_CHECK = int(os.environ.get("SGLANG_GFX942_HEAD_GRAPH_CHECK", "0"))
_READY_TOKENS = int(os.environ.get("SGLANG_GFX942_HEAD_GRAPH_READY_TOKENS", "0"))
_TIMING = _on("SGLANG_GFX942_HEAD_GRAPH_TIMING")
_LOG_EVERY = int(os.environ.get("SGLANG_GFX942_HEAD_GRAPH_LOG_EVERY", "2000"))
# [cpdsg] DSpark target extends (module docstring). SGLANG_DSV41_HIP_PREFILL_CP_DSPARK_GRAPH_OFF=<path>: while
# <path>.head exists they run eager (an A/B on one server: create / remove the file only while it is idle)
_DSPARK = _on("SGLANG_GFX942_HEAD_GRAPH_DSPARK", os.environ.get("SGLANG_DSV41_HIP_PREFILL_CP_DSPARK_GRAPH") or "0")
_DSPARK_OFF = os.environ.get("SGLANG_DSV41_HIP_PREFILL_CP_DSPARK_GRAPH_OFF") or None
# SGLANG_GFX942_HEAD_GRAPH_MOE_STOCK=1: the captured layers keep the stock CP MoE (gfx942_cp_moe stays off inside captures)
_MOE_STOCK = _on("SGLANG_GFX942_HEAD_GRAPH_MOE_STOCK")
# SGLANG_GFX942_HEAD_GRAPH_PRIME (default 1): the first capture records the largest bucket first, so the shared pool is
# sized once and every later (smaller) bucket is carved from its freed blocks
_PRIME = _on("SGLANG_GFX942_HEAD_GRAPH_PRIME", "1")
# [s27ai] SGLANG_GFX942_HEAD_GRAPH_ATTN_INPLACE=1: the attention break lets gfx942_mla_share.prefill write the
# segment's output rows directly (no copy of the attention result); other kernel paths keep the copy
_ATTN_INPLACE = _on("SGLANG_GFX942_HEAD_GRAPH_ATTN_INPLACE")
# SGLANG_GFX942_HEAD_GRAPH_ATTN_INPLACE_CHECK=n: the first n in-place results are compared with a fresh call
_INPLACE_CHECK = int(os.environ.get("SGLANG_GFX942_HEAD_GRAPH_ATTN_INPLACE_CHECK", "0") or 0)
_INPLACE_MOD = "sglang.kernels.ops.attention.dsv4.triton_sparse_decode.gfx942_mla_share"
_inplace = {"used": 0, "copied": 0}

_scope = [False]
_capturing = [False]
_live = {"fb": None, "rows": 0}
_st = {"ready": False, "replays": 0, "checks": 0, "disabled": None, "capped": False, "skip": {}, "host_ms": 0.0,
       "mib": 0.0, "moe_wrapped": False}
_graphs = {}
_buf = {"pool": None, "stream": None, "inputs": None, "outputs": None, "max_rows": 0}
_hp = {"mark": None}
_tacc = {}
_cap_kinds = []


def in_scope():
    return _scope[0]


def _fb():
    fb = _live["fb"]
    assert fb is not None, "[s19hg] break outside a head graph step"
    return fb


def _mark(name):
    m = _hp["mark"]
    if m is None:
        import sys

        mod = sys.modules.get("sglang.srt.gfx942_hostprof")
        m = _hp["mark"] = (mod._mark if mod is not None and mod._state.get("on") is not None else False)
    if m:
        m(name)


def _bcg():
    from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph import breakable_cuda_graph

    return breakable_cuda_graph


def _note(name):
    """Records the kind of each break while a graph is captured (checked against the layer count, TIMING labels)."""
    if _bcg()._current_capture_var.get() is not None:
        _cap_kinds.append(name)


def _break(fn, name):
    """fn as an eager break of the head graph; the capture pass runs a no-op stub (its inputs are not computed then)."""

    def stub(*a, **k):
        _note(name)

    return _bcg().eager_on_graph(fn, capture_stub=stub)


def _live_rows(t, n):
    """The first n rows of a break input. A gfx942 norm's attached per-token quant (_gfx942_ptq) follows the rows, so the
    break's projections take the same pair as the eager call (no second quant)."""
    if not isinstance(t, torch.Tensor):
        from sglang.srt.models.deepseek_common.amd import deepseek_v4_hip as _hip

        return _hip.live_rows(t, n)
    if t.shape[0] == n:
        return t
    out = t[:n]
    ptq = getattr(t, "_gfx942_ptq", None)
    if ptq is not None:
        try:
            from sglang.kernels.ops.quantization.gfx942_decode_fuse import _ptq_version

            v = _ptq_version(t)
            if v is not None and ptq[2] == v and ptq[0].shape[0] == t.shape[0]:
                out._gfx942_ptq = (ptq[0][:n], ptq[1][:n], _ptq_version(out))
        except Exception:  # noqa: BLE001 - without the pair the break quantizes once more
            pass
    return out


def _attention(backend, q, k, o, layer, compress_ratio, attn_sink, save_kv_cache, inv_rope):
    n = _live["rows"]
    kv = k[:n]
    kw = {}
    if inv_rope is not None:
        rows = q.shape[0]
        kw["inv_rope"] = (
            tuple(t[:n] if isinstance(t, torch.Tensor) and t.dim() == 1 and t.shape[0] == rows else t for t in inv_rope)
            if isinstance(inv_rope, tuple)
            else inv_rope
        )
    live = o[:n]
    tgt = None
    if _ATTN_INPLACE and live.is_contiguous() and live.dim() >= 3:
        import sys

        tgt = sys.modules.get(_INPLACE_MOD)
        if tgt is not None and hasattr(tgt, "OUT_TARGET"):
            tgt.OUT_TARGET[0] = live.view(-1, live.shape[-2], live.shape[-1])  # [s27ai]
        else:
            tgt = None
    try:
        ret = backend.forward(
            q=q[:n],
            k=kv,
            v=kv,
            layer=layer,
            forward_batch=_fb(),
            compress_ratio=compress_ratio,
            attn_sink=attn_sink,
            save_kv_cache=save_kv_cache,
            **kw,
        )
    finally:
        if tgt is not None:
            tgt.OUT_TARGET[0] = None
    if tgt is not None and ret.data_ptr() == live.data_ptr() and ret.numel() == live.numel():
        _inplace["used"] += 1
        if _inplace["used"] == 1:
            logger.warning("[s27ai] head graph attention output written in place (rows %d, shape %s)", n,
                           tuple(live.shape))
        if _inplace["used"] <= _INPLACE_CHECK:
            # the same call into a fresh tensor (this break stores no KV), compared bit for bit
            ref = backend.forward(
                q=q[:n], k=kv, v=kv, layer=layer, forward_batch=_fb(), compress_ratio=compress_ratio,
                attn_sink=attn_sink, save_kv_cache=save_kv_cache, **kw,
            )
            same = ref.data_ptr() != live.data_ptr() and torch.equal(ref.reshape(live.shape), live)
            logger.warning("[s27ai] check %d: rows %d layer %s in-place output %s", _inplace["used"], n,
                           getattr(layer, "layer_id", "?"), "bit-identical" if same else "DIFFERS")
    else:
        if tgt is not None:
            _inplace["copied"] += 1
            if _inplace["copied"] == 1:
                logger.warning("[s27ai] attention result not in the output rows (rows %d, %s): copied", n,
                               tuple(ret.shape))
        live.copy_(ret.reshape(live.shape))
    if o.shape[0] > n:
        o[n:].zero_()


def _cp_kv_store(attn, kv):
    """deepseek_v4 _forward_prepare's V4.1 CP store on the live rows: global-order KV into the SWA cache."""
    from sglang.srt.layers.cp.utils import cp_materialize_global_token_order
    from sglang.srt.model_executor.forward_context import get_attn_backend, get_token_to_kv_pool

    fb = _fb()
    backend = get_attn_backend()
    kv = cp_materialize_global_token_order(kv[: _live["rows"]].contiguous(), fb, torch.cuda.current_stream())
    tail = backend.forward_metadata.late_layer_tail
    positions = tail.pos_global if tail is not None else fb.positions[: kv.shape[0]]
    get_token_to_kv_pool().set_swa_key_buffer_radix_fused_norm_rope(
        layer_id=attn.layer_id,
        swa_loc=backend.get_swa_out_cache_loc(fb),
        kv=kv,
        kv_weight=attn.kv_norm.weight.data,
        eps=attn.eps,
        freqs_cis=attn.freqs_cis,
        positions=positions,
    )


def _low_ratio_sources(backend, layer, x, q_lora, positions):
    n = _live["rows"]
    backend.forward_low_ratio_sources(
        layer=layer, x=_live_rows(x, n), q_lora=_live_rows(q_lora, n), positions=positions[:n], forward_batch=_fb()
    )


attention = _break(_attention, "attention")
cp_kv_store = _break(_cp_kv_store, "kv_store")
low_ratio_sources = _break(_low_ratio_sources, "low_ratio")


def _cp_moe_eligible_capturing(cpm, layer, x, fb):
    """gfx942_cp_moe._eligible without its capture exclusion (reached only while this module captures)."""
    from sglang.srt.layers.cp.utils import is_cp_active
    from sglang.srt.layers.moe import get_moe_a2a_backend
    from sglang.srt.runtime_context import get_parallel

    if not (x.dim() == 2 and x.dtype == torch.bfloat16 and x.is_contiguous() and x.shape[0] >= cpm.MIN_ROWS):
        return False
    if not (fb.forward_mode.is_extend() and is_cp_active(fb)) or not get_moe_a2a_backend().is_none():
        return False
    if getattr(layer.config, "model_type", None) != "deepseek_v41":
        return False
    moe = layer.mlp
    ok = cpm._moe_ok.get(id(moe))
    if ok is None:
        ok, why = cpm._moe_supported(moe)
        cpm._moe_ok[id(moe)] = ok
        if not ok:
            logger.warning("[s19hg] layer %s keeps the stock CP MoE: %s", getattr(moe, "layer_id", "?"), why)
    if not ok:
        return False
    p = get_parallel()
    return p.tp_group.world_size == p.attn_cp_size and p.tp_group.rank_in_group == p.attn_cp_rank


def _install_moe_capture():
    """Let the CP MoE body of gfx942_cp_moe run (and be captured) inside this module's captures (with _MOE_STOCK: keep it
    off in the head scope instead); everywhere else its eligibility is unchanged."""
    if _st["moe_wrapped"]:
        return
    _st["moe_wrapped"] = True
    import sys

    cpm = sys.modules.get("sglang.srt.models.deepseek_common.amd.gfx942_cp_moe")
    if cpm is None or not getattr(cpm, "ENABLED", False):
        return
    if not all(hasattr(cpm, a) for a in ("_eligible", "MIN_ROWS", "_moe_ok", "_moe_supported")):
        logger.warning("[s19hg] gfx942_cp_moe has no _eligible / MIN_ROWS / _moe_ok / _moe_supported: captures keep the "
                       "stock CP MoE")
        return
    orig = cpm._eligible
    if getattr(orig, "_s19hg", False):
        return

    def _eligible(layer, x, fb):
        if _scope[0]:
            if _MOE_STOCK:
                return False  # warmup and capture both on the stock CP MoE
            if _capturing[0]:
                return _cp_moe_eligible_capturing(cpm, layer, x, fb)
        return orig(layer, x, fb)

    _eligible._s19hg = True
    cpm._eligible = _eligible


@contextmanager
def _step(fb, rows):
    saved = (_scope[0], _live["fb"], _live["rows"])
    _scope[0], _live["fb"], _live["rows"] = True, fb, rows
    try:
        yield
    finally:
        _scope[0], _live["fb"], _live["rows"] = saved


def _ready_tokens():
    if _READY_TOKENS > 0:
        return _READY_TOKENS
    try:
        from sglang.srt.runtime_context import get_schedule

        chunk = get_schedule().chunked_prefill_size
    except Exception:  # noqa: BLE001
        chunk = None
    return chunk if chunk and chunk > 0 else 8192


def _max_rows(cp):
    rows = -(-_MAX_TOKENS // cp)
    return -(-rows // _STEP) * _STEP


def _bucket(n):
    return -(-n // _STEP) * _STEP


_QUIET = ("not ready", "mode", "no tail", "dspark", "capturing", "not cp")


def _skip(why, detail=None):
    _st["skip"][why] = _st["skip"].get(why, 0) + 1
    if _st["skip"][why] == 1 and why not in _QUIET:
        logger.warning("[s19hg] first skip '%s'%s", why, f": {detail}" if detail else "")


def _leaves(state):
    from sglang.srt.models.deepseek_v4_mhc import HcPending

    pending = isinstance(state.streams, HcPending)
    leaves = list(state.streams) if pending else [state.streams]
    has_pre = state.pre is not None
    if has_pre:
        leaves.append(state.pre)
    return leaves, (pending, has_pre)


def _rebuild(kind, ts):
    from sglang.srt.models.deepseek_v4_mhc import HcPending, HcState

    pending, has_pre = kind
    if pending:
        streams, rest = HcPending(*ts[:4]), ts[4:]
    else:
        streams, rest = ts[0], ts[1:]
    return HcState(streams, rest[0] if has_pre else None)


def _layers(model, inputs, fb):
    """The eager loop's layers start_layer .. late_layer_start - 1 (HIP, CP extend) on inputs = (hidden [rows, hc, H],
    positions, input_ids, input_ids_global or None, hash ids or None); returns the output state's leaves and kind."""
    from sglang.srt.eplb.expert_distribution import get_global_expert_distribution_recorder
    from sglang.srt.model_executor.cuda_graph_config import Backend, Phase, check_cuda_graph_backend
    from sglang.srt.models.deepseek_v4_mhc import HcState
    from sglang.srt.models.deepseek_v4_platform_stage import forward_layer_fused_boundary

    hs, positions, input_ids, ids_global, hash_ids = inputs
    if ids_global is None:
        ids_global = input_ids
    state = HcState(hs)
    tc = check_cuda_graph_backend(Phase.PREFILL, Backend.TC_PIECEWISE)
    for i in range(model.start_layer, model.late_layer_start):
        layer = model.layers[i]
        engram = layer.engram
        if engram is not None:
            hidden = engram(
                state.residual,
                hash_ids[:, engram.layer_hash_index],
                fb,
                input_ids=input_ids,
                cp_all_tokens=True,
            )
            state = state.with_residual(hidden)
            del hidden
        ctx = nullcontext() if tc else get_global_expert_distribution_recorder().with_current_layer(i)
        with ctx:
            if layer.hc_boundary_fused:
                state = forward_layer_fused_boundary(
                    model,
                    i,
                    state,
                    positions=positions,
                    input_ids=input_ids,
                    forward_batch=fb,
                    input_ids_global=ids_global,
                    capture_dspark=False,
                )
            else:
                state = layer.forward_hc_pre_from_prev(
                    positions=positions,
                    state=state,
                    input_ids=input_ids,
                    forward_batch=fb,
                    input_ids_global=ids_global,
                )
    return _leaves(state)


def _expected_breaks(model):
    """attention and KV store once per layer, compressor / indexer on the layers that own one."""
    layers = range(model.start_layer, model.late_layer_start)
    sources = sum(
        1
        for i in layers
        if model.layers[i].self_attn.compress_ratio in (1, 2)
        and (getattr(model.layers[i].self_attn, "compressor", None) is not None
             or getattr(model.layers[i].self_attn, "indexer", None) is not None)
    )
    return {"attention": len(layers), "kv_store": len(layers), "low_ratio": sources}


def _alloc_inputs(live, cp):
    """Max-size static inputs shared by every bucket; zero at allocation, so padding rows stay finite."""
    bufs = _buf["inputs"]
    if bufs is not None:
        return bufs
    mb = _buf["max_rows"] = _max_rows(cp)
    hs, positions, input_ids, glob, hash_ids = live

    def zeros(t, rows):
        return None if t is None else torch.zeros((rows, *t.shape[1:]), dtype=t.dtype, device=t.device)

    bufs = _buf["inputs"] = [
        zeros(hs, mb),
        zeros(positions, mb),
        zeros(input_ids, mb),
        None if glob is None else torch.zeros((cp * mb,), dtype=glob.dtype, device=glob.device),
        zeros(hash_ids, mb),
    ]
    return bufs


def _inputs_fit(live):
    bufs = _buf["inputs"]
    if bufs is None:
        return True
    for i, (b, t) in enumerate(zip(bufs, live)):
        if (b is None) != (t is None):
            return False
        if t is None:
            continue
        if b.dtype != t.dtype or b.device != t.device or (i != 3 and tuple(b.shape[1:]) != tuple(t.shape[1:])):
            return False
    return True


def _static_views(rows, cp):
    hs, positions, input_ids, glob, hash_ids = _buf["inputs"]
    return [
        hs[:rows],
        positions[:rows],
        input_ids[:rows],
        None if glob is None else glob[: cp * rows],
        None if hash_ids is None else hash_ids[:rows],
    ]


def _fill(views, live, n, rows, cp):
    """The live rows into the first n rows of the bucket's static inputs; input_ids_global is rank-major [cp, rows]."""
    for i in (0, 1, 2, 4):
        if live[i] is not None:
            views[i][:n].copy_(live[i])
    if live[3] is not None:
        views[3].view(cp, rows)[:, :n].copy_(live[3].view(cp, n))


def _out_views(leaves, rows):
    """Max-size output buffers (allocated once, outside the graph pool, by the first warmup) and their first rows."""
    outs = _buf["outputs"]
    if outs is None:
        mb = _buf["max_rows"]
        outs = _buf["outputs"] = [torch.zeros((mb, *t.shape[1:]), dtype=t.dtype, device=t.device) for t in leaves]
    if len(outs) != len(leaves) or any(o.dtype != t.dtype or o.shape[1:] != t.shape[1:] for o, t in zip(outs, leaves)):
        raise RuntimeError("[s19hg] output state layout changed between buckets")
    return [o[:rows] for o in outs]


def _group_captures(ctx):
    """graph_capture contexts of the groups parallel_state.graph_capture does not enter (the attention CP group)."""
    from sglang.srt.distributed import parallel_state as ps
    from sglang.srt.runtime_context import get_parallel

    covered = {id(g) for g in (getattr(ps, n, None) for n in ("_TP", "_PP", "_DCP", "_ATTN_TP", "_SHARED_EXPERTS_TP",
                                                               "_MOE_EP", "_MOE_TP")) if g is not None}
    stack = ExitStack()
    p = get_parallel()
    for name in ("attn_cp_group", "attn_tp_group", "moe_dp_group"):
        g = getattr(p, name, None)
        if g is not None and id(g) not in covered and getattr(g, "world_size", 1) > 1:
            covered.add(id(g))
            stack.enter_context(g.graph_capture(ctx))
    return stack


def _agree(ok, tp):
    flag = torch.tensor([1 if ok else 0], dtype=torch.int32)
    torch.distributed.all_reduce(flag, op=torch.distributed.ReduceOp.MIN, group=tp.cpu_group)
    return bool(int(flag.item()))


class _Graph:
    __slots__ = ("graph", "rows", "static", "outputs", "kind", "kinds")

    def __init__(self, graph, rows, static, outputs, kind, kinds):
        self.graph, self.rows, self.static, self.outputs, self.kind, self.kinds = graph, rows, static, outputs, kind, kinds


def _capture(model, rows, n, live, fb, cp):
    from sglang.srt.distributed.parallel_state import graph_capture
    from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph.breakable_cuda_graph import (
        BreakableCUDAGraph,
        BreakableCUDAGraphCapture,
    )
    from sglang.srt.runtime_context import get_parallel

    tp = get_parallel().tp_group
    t0 = time.perf_counter()
    ok, err, graph, outputs, kind = 1, "", None, None, None
    torch.cuda.synchronize()
    free0 = free1 = torch.cuda.mem_get_info()[0]
    reserved0 = torch.cuda.memory_reserved()
    try:
        _alloc_inputs(live, cp)
        views = _static_views(rows, cp)
        _fill(views, live, n, rows, cp)
        with _step(fb, n):
            tp.barrier()
            leaves, kind = _layers(model, views, fb)  # eager warmup: lazy state, JIT, real collectives, live breaks
            _out_views(leaves, rows)
            del leaves
            torch.cuda.synchronize()
            free1 = torch.cuda.mem_get_info()[0]
            tp.barrier()
            if _buf["pool"] is None:
                _buf["pool"] = torch.cuda.graph_pool_handle()
                # one capture stream for every bucket: the caching allocator hands a freed pool block only to
                # allocations on the stream it was freed on, so a new stream per capture shares nothing
                _buf["stream"] = torch.cuda.Stream()
            graph = BreakableCUDAGraph()
            stream = _buf["stream"]
            _cap_kinds.clear()
            _capturing[0] = True
            try:
                with graph_capture(stream=stream) as ctx, _group_captures(ctx):
                    with BreakableCUDAGraphCapture(cuda_graph=graph, pool=_buf["pool"], stream=ctx.stream,
                                                   capture_error_mode="thread_local", barrier_fn=tp.barrier):
                        leaves, kind2 = _layers(model, views, fb)
                        outputs = _out_views(leaves, rows)
                        for o, t in zip(outputs, leaves):
                            o.copy_(t)
                        del leaves
            finally:
                _capturing[0] = False
            torch.cuda.current_stream().wait_stream(stream)
            torch.cuda.synchronize()
        if kind2 != kind:
            raise RuntimeError(f"output kind {kind2} at capture vs {kind} at warmup")
        want = _expected_breaks(model)
        got = {k: _cap_kinds.count(k) for k in want}
        if got != want or len(_cap_kinds) != len(graph._break_fns):
            raise RuntimeError(f"breaks {got} (total {len(_cap_kinds)} / {len(graph._break_fns)}), expected {want}")
    except Exception as e:  # noqa: BLE001 - every rank must learn about a failure
        ok, err = 0, f"{type(e).__name__}: {e}"
        logger.exception("[s19hg] capture failed")
    if not _agree(ok, tp):
        _st["disabled"] = f"capture failed: {err[:300] or 'on another rank'}"
        logger.warning("[s19hg] head graph disabled on every rank: %s", _st["disabled"])
        return None
    free2 = torch.cuda.mem_get_info()[0]
    used = (free0 - free2) / 2**20
    _st["mib"] += max((free1 - free2) / 2**20 if _MIB_CAPTURE_ONLY else used, 0.0)  # [s27mib]
    g = _Graph(graph, rows, views, outputs, kind, list(_cap_kinds))
    _graphs[rows] = g
    logger.warning(
        "[s19hg] captured head graph rows %d (live %d, cp %d): layers %d-%d, %d segments, %d breaks (%s), %.2f s, "
        "+%.1f MiB (warmup %.1f, capture %.1f, torch reserved %+.1f; graphs %d, %.1f MiB)",
        rows,
        n,
        cp,
        model.start_layer,
        model.late_layer_start - 1,
        len(graph._segments),
        len(graph._break_fns),
        " ".join(f"{k} x{g.kinds.count(k)}" for k in sorted(set(g.kinds))),
        time.perf_counter() - t0,
        used,
        (free0 - free1) / 2**20,
        (free1 - free2) / 2**20,
        (torch.cuda.memory_reserved() - reserved0) / 2**20,
        len(_graphs),
        _st["mib"],
    )
    return g


def _replay(g):
    """g.graph.replay(); with SGLANG_GFX942_HEAD_GRAPH_TIMING the same loop, timing segments and breaks by kind."""
    if not _TIMING:
        g.graph.replay()
        return
    bcg = _bcg()
    bg = g.graph
    token = bcg._current_stream_var.set(torch.cuda.current_stream())
    pc = time.perf_counter
    try:
        segs, fns = bg._segments, bg._break_fns
        kinds = g.kinds if len(g.kinds) == len(fns) else ["break"] * len(fns)
        for i, seg in enumerate(segs):
            t0 = pc()
            seg.replay()
            t1 = pc()
            _tacc["segments"] = _tacc.get("segments", 0.0) + (t1 - t0)
            if i < len(fns):
                fns[i]()
                _tacc[kinds[i]] = _tacc.get(kinds[i], 0.0) + (pc() - t1)
    finally:
        bcg._current_stream_var.reset(token)


def _check(model, g, live, n, fb, out):
    _st["checks"] += 1
    k = _st["checks"]
    cfg = model.layers[model.late_layer_start - 1].hc_cfg
    got = _rebuild(g.kind, [t.clone() for t in out]).materialized(cfg)

    def eager():
        # outside the head scope: the stock calls at every site
        leaves, kind = _layers(model, [None if t is None else t.clone() for t in live], fb)
        return _rebuild(kind, leaves).materialized(cfg)

    refs = [eager()]
    if k == 1:
        refs.append(eager())

    def cmp(a, b):
        d = (a.float() - b.float()).abs()
        return (f"max|d| {d.max().item():.3e} rel {(d.norm() / b.float().norm().clamp_min(1e-30)).item():.3e} "
                f"bitexact {(a == b).float().mean().item():.6f}")

    msg = f"[s19hg] check {k}: rows {n} of {g.rows} | graph vs eager: residual {cmp(got.residual, refs[0].residual)}"
    if got.pre is not None and refs[0].pre is not None:
        msg += f" | pre {cmp(got.pre, refs[0].pre)}"
    msg += f" | finite {bool(torch.isfinite(got.residual).all().item())}"
    if len(refs) > 1:
        msg += f" | eager vs eager: residual {cmp(refs[1].residual, refs[0].residual)}"
    logger.warning(msg)


def _dspark_eligible(model):
    """[cpdsg] A DSpark target extend may take the head graph: every capture layer is a tail layer."""
    if not _DSPARK or (_DSPARK_OFF is not None and os.path.exists(_DSPARK_OFF + ".head")):
        return False
    layers = getattr(model, "dspark_layers_to_capture", None)
    late = model.late_layer_start
    return bool(layers) and late is not None and all(int(i) > late for i in layers)


def _ineligible(model, state, positions, input_ids, input_ids_global, fb, capture_dspark, tail, hash_ids):
    from sglang.srt.layers.cp.utils import is_cp_active
    from sglang.srt.model_executor.forward_context import get_attn_backend
    from sglang.srt.runtime_context import get_parallel

    if _VCP and getattr(fb, "mm_inputs", None) is not None and any(x is not None for x in fb.mm_inputs):
        return "mm"  # [vcp]
    if capture_dspark and not _dspark_eligible(model):
        return "dspark"
    if tail is None or model.late_layer_start is None or model.late_layer_start <= model.start_layer:
        return "no tail"
    if torch.cuda.is_current_stream_capturing():
        return "capturing"
    if not fb.forward_mode.is_extend_without_speculative():
        return "mode"
    if getattr(fb, "attn_cp_metadata", None) is None or not is_cp_active(fb):
        return "not cp"
    p = get_parallel()
    cp = p.attn_cp_size
    if cp not in _CP_SIZES:
        return "cp size"
    if p.attn_dp_size > 1 or p.tp_group.world_size != cp:
        return "layout"
    lens = fb.extend_seq_lens_cpu
    if fb.batch_size != 1 or lens is None or len(lens) != 1:
        return "batch"
    tokens = int(lens[0])
    if tokens < _MIN_TOKENS or tokens > _MAX_TOKENS:
        return "tokens"
    capture = getattr(fb, "capture_hidden_mode", None)
    if capture is not None and capture.need_capture() and not capture_dspark:  # [cpdsg]
        return "hidden capture"
    if (state.pre is not None or state.input is not None or state.stats is not None
            or not isinstance(state.streams, torch.Tensor)):
        return "state"
    n = state.streams.shape[0]
    # every rank holds the CP-padded share: ceil(T / cp) rounded up to the CP alignment (pad_logical_token_to_physical)
    phys = getattr(fb.attn_cp_metadata, "per_rank_actual_token", None)
    if (not phys or n != int(phys[0]) or n > _max_rows(cp) or positions.shape[0] != n
            or input_ids.shape[0] != n):
        return "rows"
    if hash_ids is not None and hash_ids.shape[0] != n:
        return "hash rows"
    if (input_ids_global is not None and input_ids_global is not input_ids
            and (input_ids_global.dim() != 1 or input_ids_global.shape[0] != cp * n)):
        return "ids global"
    if getattr(get_attn_backend().token_to_kv_pool, "request_window", None) is not None:
        return "request window"
    if getattr(fb, "engram_staged_rows", None) is not None:
        return "engram staging"  # rows the scheduler staged for this batch: the captured lookup would keep old ones
    return None


def run(model, state, positions, input_ids, input_ids_global, forward_batch, capture_dspark, tail, hash_ids):
    """The state after the full layers (the live local rows) from a head graph, or None for the eager loop."""
    if not ENABLED or _st["disabled"] is not None:
        return None
    if not _st["ready"]:
        lens = getattr(forward_batch, "extend_seq_lens_cpu", None)
        if lens is not None and sum(int(x) for x in lens) >= _ready_tokens():
            _st["ready"] = True
    why = "not ready" if not _st["ready"] else _ineligible(
        model, state, positions, input_ids, input_ids_global, forward_batch, capture_dspark, tail, hash_ids
    )
    glob = None if (input_ids_global is None or input_ids_global is input_ids) else input_ids_global
    live = [state.streams, positions, input_ids, glob, hash_ids]
    if why is None and not _inputs_fit(live):
        why = "input layout"
    if why:
        detail = None
        if why not in _QUIET and why not in _st["skip"]:
            lens = getattr(forward_batch, "extend_seq_lens_cpu", None)
            detail = (f"tokens {list(lens)[:4] if lens is not None else None}, batch {forward_batch.batch_size}, "
                      f"rows {tuple(state.streams.shape) if isinstance(state.streams, torch.Tensor) else None}, "
                      f"cp rows {getattr(getattr(forward_batch, 'attn_cp_metadata', None), 'per_rank_actual_token', None)}, "
                      f"positions {tuple(positions.shape)}, input_ids {tuple(input_ids.shape)}, "
                      f"ids_global {None if glob is None else tuple(glob.shape)}, "
                      f"hash {None if hash_ids is None else tuple(hash_ids.shape)}")
        _skip(why, detail)
        return None
    from sglang.srt.runtime_context import get_parallel

    p = get_parallel()
    cp = p.attn_cp_size
    n = state.streams.shape[0]
    rows = _bucket(n)
    t0 = time.perf_counter()
    _mark("hg>")
    g = _graphs.get(rows)
    if g is None:
        if _st["capped"] or not _agree(_st["mib"] < _MAX_MIB, p.tp_group):
            if not _st["capped"]:
                logger.warning("[s19hg] %.1f MiB of head graphs (limit %.0f): no new bucket is captured",
                               _st["mib"], _MAX_MIB)
            _st["capped"] = True
            _skip("memory cap")
            return None
        _install_moe_capture()
        top = _max_rows(cp)
        if _PRIME and not _graphs and rows != top:
            # the largest bucket first (the live rows are a prefix of it, so its warmup runs the live breaks too)
            if _capture(model, top, n, live, forward_batch, cp) is None:
                return None
        g = _capture(model, rows, n, live, forward_batch, cp)
        if g is None:
            return None
    else:
        _fill(g.static, live, n, rows, cp)
    with _step(forward_batch, n):
        _replay(g)
    out = [t[:n] for t in g.outputs]
    if _st["checks"] < _CHECK:
        _check(model, g, live, n, forward_batch, out)
    _st["replays"] += 1
    _st["host_ms"] += (time.perf_counter() - t0) * 1e3
    r = _st["replays"]
    if capture_dspark:
        _st["dspark"] = _st.get("dspark", 0) + 1
        if _st["dspark"] == 1:
            logger.warning("[cpdsg] first head graph replay of a DSpark target extend (rows %d of %d, capture layers %s)",
                           n, rows, list(model.dspark_layers_to_capture))
    if r == 1 or r % _LOG_EVERY == 0 or (_TIMING and r in (50, 200)):
        logger.warning(
            "[s19hg] replays %d, mean host %.2f ms per head, graphs %s, skipped %s%s",
            r,
            _st["host_ms"] / r,
            sorted(_graphs),
            dict(_st["skip"]),
            "" if not _TIMING else " | per replay ms: " + " ".join(
                f"{k} {v * 1e3 / r:.3f}" for k, v in sorted(_tacc.items())
            ),
        )
    _mark("hg<")
    return _rebuild(g.kind, out)
