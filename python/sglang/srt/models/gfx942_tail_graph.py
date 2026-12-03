"""[s13tg] The bounded-replay tail layers of a single-request V4.1 prefill CP extend on gfx942 from one breakable graph
(installed by patch_tailgraph.py as sglang/srt/models/gfx942_tail_graph.py; SESSION 13).

SGLANG_GFX942_TAIL_GRAPH=1 (default off = inert). DeepseekV4Model._forward_layers_hc_pre_from_prev hands the tail to run()
after write_tail_source_kv, enter_late_layer_tail and the row narrowing; run() returns the tail's output HcState, or None
when the eager loop must run. Eligible: prefill CP, extend without speculative, one request whose tail has
SGLANG_GFX942_TAIL_GRAPH_ROWS (128) rows, attention without head padding, no DSpark capture, outside any other capture, after
one forward of at least the chunked-prefill size (the lazily sized workspaces have grown) and _WARM eligible eager tails.
[cpdsg] SGLANG_GFX942_TAIL_GRAPH_DSPARK=1 (default: SGLANG_DSV41_HIP_PREFILL_CP_DSPARK_GRAPH): a DSpark target extend
is eligible too when its capture layers all come after late_layer_start and carry no Engram. The graph computes the
stream means of those layers' attention input into its own buffers (keeping the boundary posts the eager loop keeps
for them) and run() appends them to the forward's AuxHiddenStatePacker after the replay, as gfx942_tail_graph_tp
does without CP: the local rows of the tail's CP layout, which DeepseekV4ForCausalLM.postprocess_cp_output ([cpds])
gathers.

The body is the eager loop: forward_layer_fused_boundary for layers late_layer_start .. end_layer - 1. What reads
per-request state runs as an eager break against the live forward batch (deepseek_v4.py asks in_scope() at three sites):
the attention backend's forward (split-K sparse attention; the inverse RoPE stays in the kernel as in eager), the CP KV
gather + fused SWA store (global tail order, slots and positions of the step) and forward_low_ratio_sources (compressor +
indexer; skipped while capturing, when its inputs are not computed). The captured segments are the mHC boundaries,
norms, projections, RoPE of the local rows (positions are a graph input), wo_a / wo_b and the CP MoE of the gathered rows
(all-gather, router, top-k, a16wmix, shared expert, custom all-reduce), whose shapes depend only on the row count.

Capture: one eager warmup outside graph_capture (real collectives; inside it aiter's all-gather / reduce-scatter only
zero their outputs), then BreakableCUDAGraphCapture under parallel_state.graph_capture (registered custom collective
buffers) into a private graph pool. Every rank captures in lockstep (the eligibility only reads batch-global facts) and
the ranks agree on success through a CPU all-reduce; a failure anywhere disables the graph on every rank.
SGLANG_GFX942_TAIL_GRAPH_CHECK=n: the first n replays also run the eager tail on copies of the inputs (twice on the first
check: MoE gemm2 atomics already make eager vs eager differ) and log the differences.
SGLANG_GFX942_TAIL_GRAPH_KV=1: the CP KV gather + store is captured as well (its per-step slots, global positions and gather
order are copied into the capture step's tensors before each replay). SGLANG_GFX942_TAIL_GRAPH_ATTN=1 (implies _KV): the
attention core too (the capture step's tail metadata, refreshed from the live one, stands in for it during the replay);
only the compressor / indexer breaks remain. SGLANG_GFX942_TAIL_GRAPH_TIMING=1 logs the per-replay host time of the
segments and of each break kind.
"""

import logging
import os
import time
from contextlib import contextmanager, nullcontext

import torch

logger = logging.getLogger(__name__)


def _on(name):
    return os.environ.get(name, "0").lower() in ("1", "true")


ENABLED = _on("SGLANG_GFX942_TAIL_GRAPH")
# [vcp] SGLANG_DSV41_HIP_PREFILL_CP_VISION=1: a batch with multimodal inputs runs the eager tail ('mm'): the captured
# layers route every row as text
_VCP = _on("SGLANG_DSV41_HIP_PREFILL_CP") and _on("SGLANG_DSV41_HIP_PREFILL_CP_VISION")
_CHECK = int(os.environ.get("SGLANG_GFX942_TAIL_GRAPH_CHECK", "0"))
_WARM = int(os.environ.get("SGLANG_GFX942_TAIL_GRAPH_WARM", "2"))
_ROWS = int(os.environ.get("SGLANG_GFX942_TAIL_GRAPH_ROWS", "128"))
_READY_TOKENS = int(os.environ.get("SGLANG_GFX942_TAIL_GRAPH_READY_TOKENS", "0"))
_LOG_EVERY = int(os.environ.get("SGLANG_GFX942_TAIL_GRAPH_LOG_EVERY", "2000"))
# [cpdsg] DSpark target extends (module docstring). SGLANG_DSV41_HIP_PREFILL_CP_DSPARK_GRAPH_OFF=<path>: while
# <path>.tail exists they run eager (an A/B on one server: create / remove the file only while it is idle)
_DSPARK = os.environ.get(
    "SGLANG_GFX942_TAIL_GRAPH_DSPARK", os.environ.get("SGLANG_DSV41_HIP_PREFILL_CP_DSPARK_GRAPH") or "0"
).lower() in ("1", "true")
_DSPARK_OFF = os.environ.get("SGLANG_DSV41_HIP_PREFILL_CP_DSPARK_GRAPH_OFF") or None
_dspark_cache = {}

_scope = [False]
_live = {"fb": None}
_st = {"ready": False, "warm": 0, "replays": 0, "checks": 0, "disabled": None, "skip": {}, "host_ms": 0.0}
_graphs = {}
_hp = {"mark": None}


def in_scope():
    return _scope[0]


def _fb():
    fb = _live["fb"]
    assert fb is not None, "[s13tg] break outside a tail graph step"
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


_cap_kinds = []


def _note(name):
    """Records the kind of each break while a graph is captured (SGLANG_GFX942_TAIL_GRAPH_TIMING labels)."""
    if _bcg()._current_capture_var.get() is not None:
        _cap_kinds.append(name)


def _break(fn, skip_while_capturing=False, name="break"):
    """fn as an eager break of the tail graph while one is being captured (inline otherwise)."""

    def stub(*a, **k):
        _note(name)

    return _bcg().eager_on_graph(fn, capture_stub=stub if skip_while_capturing else None)


def _attention(backend, q, k, layer, compress_ratio, attn_sink, save_kv_cache, inv_rope):
    return backend.forward(
        q=q,
        k=k,
        v=k,
        layer=layer,
        forward_batch=_fb(),
        compress_ratio=compress_ratio,
        attn_sink=attn_sink,
        save_kv_cache=save_kv_cache,
        **({} if inv_rope is None else {"inv_rope": inv_rope}),
    )


def _cp_kv_store(attn, kv):
    """deepseek_v4 _forward_prepare's V4.1 CP store: global-order KV of the tail rows into the SWA cache."""
    from sglang.srt.layers.cp.utils import cp_materialize_global_token_order
    from sglang.srt.model_executor.forward_context import get_attn_backend, get_token_to_kv_pool

    fb = _fb()
    backend = get_attn_backend()
    kv = cp_materialize_global_token_order(kv.contiguous(), fb, torch.cuda.current_stream())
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
    backend.forward_low_ratio_sources(layer=layer, x=x, q_lora=q_lora, positions=positions, forward_batch=_fb())


def _cp_kv_store_noted(attn, kv):
    _note("kv_store")
    _cp_kv_store(attn, kv)


def _attention_noted(*args):
    _note("attention")
    return _attention(*args)


_attention_break = _break(_attention_noted)
_cp_kv_store_break = _break(_cp_kv_store_noted)
low_ratio_sources = _break(_low_ratio_sources, skip_while_capturing=True, name="low_ratio")
# SGLANG_GFX942_TAIL_GRAPH_KV=1: the CP KV gather + store is captured; the step's store slots, global positions and
# gather order are copied into the capture step's tensors (kept alive by the graph) before every replay
_KV = _on("SGLANG_GFX942_TAIL_GRAPH_KV")
# SGLANG_GFX942_TAIL_GRAPH_ATTN=1 (implies _KV): the attention core is captured too; before every replay the capture step's
# tail metadata gets the live values of the tensors the attention reads (or the indexer rewrites in place) and every other
# field rebound to the live objects, and stands in for the live metadata while the graph replays (the indexer breaks then
# write their top-k into the tensors the captured attention reads)
_ATTN = _on("SGLANG_GFX942_TAIL_GRAPH_ATTN")
_KV = _KV or _ATTN
_mode = {"kv_inline": False, "attn_inline": False}


def cp_kv_store(attn, kv):
    if _mode["kv_inline"]:
        return _cp_kv_store(attn, kv)
    return _cp_kv_store_break(attn, kv)


def attention(*args):
    if _mode["attn_inline"]:
        return _attention(*args)
    return _attention_break(*args)


def _attn_fields(core):
    """The core metadata tensors the captured tail attention reads (or the indexer rewrites in place): the SWA scope and
    the top-k scope of every compress ratio the model has; the rest (c128 / c4 tables sized by the context) is rebound."""
    names = ["swa_page_indices", "swa_topk_lengths"]
    ratios = tuple(getattr(core, "low_ratios", ()) or ())
    for r in ratios:
        names += [f"c{r}_sparse_page_indices", f"c{r}_sparse_topk_lengths", f"c{r}_sparse_raw_indices"]
    return names


def _attn_refresh(meta_cap, live) -> bool:
    """Make meta_cap (the capture step's tail metadata) describe the live step; False when a captured field's shape moved."""
    if meta_cap is live:
        return True
    cap, lc = meta_cap.core_attn_metadata, live.core_attn_metadata
    names = _attn_fields(cap)
    for name in names:
        d, s = getattr(cap, name, None), getattr(lc, name, None)
        if d is None and s is None:
            continue
        if d is None or s is None or d.shape != s.shape or d.dtype != s.dtype:
            if not _st.get("attn_mismatch_logged"):
                _st["attn_mismatch_logged"] = True
                logger.warning("[s13tg] attention metadata %s moved: captured %s / live %s", name,
                               None if d is None else (tuple(d.shape), d.dtype),
                               None if s is None else (tuple(s.shape), s.dtype))
            return False
    for name in names:
        d, s = getattr(cap, name, None), getattr(lc, name, None)
        if d is not None and d is not s:
            d.copy_(s)
    for name, value in vars(lc).items():
        if name not in names:
            setattr(cap, name, value)
    for name, value in vars(live).items():
        if name != "core_attn_metadata":
            setattr(meta_cap, name, value)
    return True


def _kv_targets(fb):
    """The per-step tensors the captured KV gather + store reads: SWA slots, global positions, gather order."""
    from sglang.srt.model_executor.forward_context import get_attn_backend

    backend = get_attn_backend()
    if getattr(backend.token_to_kv_pool, "request_window", None) is not None:
        return None
    tail = backend.forward_metadata.late_layer_tail
    cpm = getattr(fb, "attn_cp_metadata", None)
    out = [getattr(tail, "swa_out_cache_loc", None), getattr(tail, "pos_global", None), getattr(cpm, "gather_index", None)]
    return out if all(isinstance(t, torch.Tensor) for t in out) else None


@contextmanager
def _step(fb):
    saved = (_scope[0], _live["fb"])
    _scope[0], _live["fb"] = True, fb
    try:
        yield
    finally:
        _scope[0], _live["fb"] = saved


def _ready_tokens():
    if _READY_TOKENS > 0:
        return _READY_TOKENS
    try:
        from sglang.srt.runtime_context import get_schedule

        chunk = get_schedule().chunked_prefill_size
    except Exception:  # noqa: BLE001
        chunk = None
    return chunk if chunk and chunk > 0 else 8192


def _ineligible(model, state, fb, capture_dspark, tail, dspark_layers=None):
    from sglang.srt.models.deepseek_v4_mhc import HcPending

    if _VCP and getattr(fb, "mm_inputs", None) is not None and any(x is not None for x in fb.mm_inputs):
        if not _st["skip"].get("mm"):
            logger.warning("[vcp] [s13tg] first skip 'mm': a batch with multimodal inputs runs the eager tail layers")
        return "mm"
    if capture_dspark and not dspark_layers:  # [cpdsg] run()'s _dspark_layers
        return "dspark"
    if tail is None or getattr(tail, "cp_metadata", None) is None:
        return "not cp"
    if torch.cuda.is_current_stream_capturing():
        return "capturing"
    mode = fb.forward_mode
    if not mode.is_extend_without_speculative():
        return "mode"
    if fb.batch_size != 1 or len(tail.extend_seq_lens_cpu) != 1:
        return "batch"
    if int(tail.extend_seq_lens_cpu[0]) != _ROWS:
        return "tail rows"
    capture = getattr(fb, "capture_hidden_mode", None)
    if capture is not None and capture.need_capture() and not capture_dspark:  # [cpdsg]
        return "hidden capture"
    if state.input is not None or state.stats is not None:
        return "state extras"
    if not isinstance(state.streams, (torch.Tensor, HcPending)):
        return "state"
    layer = model.layers[model.late_layer_start]
    if getattr(layer.self_attn, "attn_tp_size", 1) != 1:
        return "attn tp"
    return None


def _dspark_layers(model):
    """[cpdsg] The DSpark capture layers a tail graph computes (sorted; all after late_layer_start, none with an
    Engram), or None when a DSpark extend keeps the eager tail loop."""
    if not _DSPARK or (_DSPARK_OFF is not None and os.path.exists(_DSPARK_OFF + ".tail")):
        return None
    key = id(model)
    if key not in _dspark_cache:
        layers = tuple(sorted({int(i) for i in (getattr(model, "dspark_layers_to_capture", None) or ())}))
        late, end = model.late_layer_start, model.end_layer
        ok = bool(layers) and late is not None and all(
            late < i < end and getattr(model.layers[i], "engram", None) is None for i in layers
        )
        _dspark_cache[key] = layers if ok else None
    return _dspark_cache[key]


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


def _body(model, kind, n_state, inputs, fb, dspark_layers=()):
    from sglang.srt.eplb.expert_distribution import get_global_expert_distribution_recorder
    from sglang.srt.model_executor.cuda_graph_config import Backend, Phase, check_cuda_graph_backend
    from sglang.srt.models.deepseek_v4_platform_stage import forward_layer_fused_boundary

    state = _rebuild(kind, inputs[:n_state])
    positions, input_ids = inputs[n_state], inputs[n_state + 1]
    ids_global = inputs[n_state + 2] if len(inputs) > n_state + 2 else input_ids
    tc = check_cuda_graph_backend(Phase.PREFILL, Backend.TC_PIECEWISE)
    aux = []
    for i in range(model.late_layer_start, model.end_layer):
        if i in dspark_layers:
            from sglang.kernels.ops.layernorm.mhc import mhc_stream_mean

            # [cpdsg] the eager loop's DSpark capture: the stream mean of the layer's attention input
            residual = state.residual
            out = residual.new_empty(residual[:, 0].shape)
            mhc_stream_mean(residual, out=out)
            aux.append(out)
            del residual
        ctx = nullcontext() if tc else get_global_expert_distribution_recorder().with_current_layer(i)
        with ctx:
            state = forward_layer_fused_boundary(
                model,
                i,
                state,
                positions=positions,
                input_ids=input_ids,
                forward_batch=fb,
                input_ids_global=ids_global,
                capture_dspark=bool(dspark_layers),
            )
    state = state.materialized(model.layers[model.end_layer - 1].hc_cfg)
    return [state.residual, state.pre, *aux]


class _Graph:
    __slots__ = ("graph", "static", "outputs", "kind", "n_state", "pool", "kv_refs", "kinds", "meta_cap", "dspark")

    def __init__(self, graph, static, outputs, kind, n_state, pool, kv_refs, kinds, meta_cap, dspark=()):
        self.graph, self.static, self.outputs = graph, static, outputs
        self.kind, self.n_state, self.pool, self.kv_refs = kind, n_state, pool, kv_refs
        self.kinds, self.meta_cap = kinds, meta_cap
        self.dspark = dspark  # [cpdsg] capture layers whose aux states follow residual / pre in outputs


_TIMING = _on("SGLANG_GFX942_TAIL_GRAPH_TIMING")
_tacc = {}


def _replay(g):
    """g.graph.replay(); with SGLANG_GFX942_TAIL_GRAPH_TIMING the same loop, timing segments and breaks by kind."""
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


def _group_captures(ctx):
    """graph_capture contexts of the groups parallel_state.graph_capture does not enter (the attention CP group)."""
    from contextlib import ExitStack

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


def _capture(model, key, live, kind, n_state, fb, dspark_layers=()):
    from sglang.srt.distributed.parallel_state import graph_capture
    from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph.breakable_cuda_graph import (
        BreakableCUDAGraph,
        BreakableCUDAGraphCapture,
    )
    from sglang.srt.runtime_context import get_parallel

    tp = get_parallel().tp_group
    static = [torch.empty_like(t) for t in live]
    for b, t in zip(static, live):
        b.copy_(t)
    t0 = time.perf_counter()
    torch.cuda.synchronize()
    free0 = torch.cuda.mem_get_info()[0]
    ok, err, graph, outputs, pool = 1, "", None, None, None
    kv_refs = meta_cap = None
    try:
        with _step(fb):
            tp.barrier()
            _body(model, kind, n_state, static, fb, dspark_layers)  # eager warmup: lazy state, JIT, real collectives
            torch.cuda.synchronize()
            tp.barrier()
            kv_refs = _kv_targets(fb) if _KV else None
            if _ATTN and kv_refs is not None:
                from sglang.srt.model_executor.forward_context import get_attn_backend

                meta_cap = get_attn_backend().forward_metadata
            pool = torch.cuda.graph_pool_handle()
            graph = BreakableCUDAGraph()
            stream = torch.cuda.Stream()
            _mode["kv_inline"] = kv_refs is not None
            _mode["attn_inline"] = meta_cap is not None
            _cap_kinds.clear()
            try:
                with graph_capture(stream=stream) as ctx, _group_captures(ctx):
                    with BreakableCUDAGraphCapture(cuda_graph=graph, pool=pool, stream=ctx.stream,
                                                   capture_error_mode="thread_local", barrier_fn=tp.barrier):
                        outputs = _body(model, kind, n_state, static, fb, dspark_layers)
            finally:
                _mode["kv_inline"] = False
                _mode["attn_inline"] = False
            torch.cuda.current_stream().wait_stream(stream)
            torch.cuda.synchronize()
    except Exception as e:  # noqa: BLE001 - every rank must learn about a failure
        ok, err = 0, f"{type(e).__name__}: {e}"
        logger.exception("[s13tg] capture failed")
    flag = torch.tensor([ok], dtype=torch.int32)
    torch.distributed.all_reduce(flag, op=torch.distributed.ReduceOp.MIN, group=tp.cpu_group)
    if int(flag.item()) == 0:
        _st["disabled"] = f"capture failed: {err[:300] or 'on another rank'}"
        logger.warning("[s13tg] tail graph disabled on every rank: %s", _st["disabled"])
        return None
    used = free0 - torch.cuda.mem_get_info()[0]
    g = _Graph(graph, static, outputs, kind, n_state, pool, kv_refs, list(_cap_kinds), meta_cap, dspark_layers)
    _graphs[key] = g
    logger.warning(
        "[s13tg] captured tail graph %s: layers %d-%d, %d segments, %d breaks, KV store %s, attention %s, %.2f s, +%.1f MiB",
        key[1],
        model.late_layer_start,
        model.end_layer - 1,
        len(graph._segments),
        len(graph._break_fns),
        "captured" if kv_refs is not None else "eager",
        "captured" if meta_cap is not None else "eager",
        time.perf_counter() - t0,
        used / 2**20,
    )
    if dspark_layers:
        logger.warning("[cpdsg] tail graph %s computes the DSpark aux states of layers %s", key[1], list(dspark_layers))
    return g


def _check(model, g, live, fb, out):
    _st["checks"] += 1
    k = _st["checks"]
    got = [t.clone() for t in out]
    inp = [t.clone() for t in live]
    refs = [_body(model, g.kind, g.n_state, [t.clone() for t in inp], fb, g.dspark)]
    if k == 1:
        refs.append(_body(model, g.kind, g.n_state, [t.clone() for t in inp], fb, g.dspark))

    def cmp(a, b):
        d = (a.float() - b.float()).abs()
        return (f"max|d| {d.max().item():.3e} rel {(d.norm() / b.float().norm().clamp_min(1e-30)).item():.3e} "
                f"bitexact {(a == b).float().mean().item():.6f}")

    msg = f"[s13tg] check {k}: rows {live[0].shape[0]} | graph vs eager: residual {cmp(got[0], refs[0][0])}"
    if got[1] is not None:
        msg += f" | pre {cmp(got[1], refs[0][1])}"
    for j, layer in enumerate(g.dspark):  # [cpdsg]
        msg += f" | aux{layer} {cmp(got[2 + j], refs[0][2 + j])}"
    msg += f" | finite {bool(torch.isfinite(got[0]).all().item())}"
    if len(refs) > 1:
        msg += f" | eager vs eager: residual {cmp(refs[1][0], refs[0][0])}"
        for j, layer in enumerate(g.dspark):
            msg += f" | aux{layer} {cmp(refs[1][2 + j], refs[0][2 + j])}"
    logger.warning(msg)


def run(model, state, positions, input_ids, input_ids_global, forward_batch, capture_dspark, tail, dspark_aux=None):
    """The tail layers' output HcState from the graph (a DSpark extend's aux states appended to dspark_aux), or None
    for the eager loop."""
    if not ENABLED or _st["disabled"] is not None:
        return None
    if not _st["ready"]:
        lens = getattr(forward_batch, "extend_seq_lens_cpu", None)
        if lens is not None and sum(int(x) for x in lens) >= _ready_tokens():
            _st["ready"] = True
    # [cpdsg] () without DSpark; with it the capture layers the graph computes, or None (eager)
    dspark_layers = (_dspark_layers(model) if dspark_aux is not None else None) if capture_dspark else ()
    why = "not ready" if not _st["ready"] else _ineligible(
        model, state, forward_batch, capture_dspark, tail, dspark_layers
    )
    if why:
        _st["skip"][why] = _st["skip"].get(why, 0) + 1
        return None
    if _st["warm"] < _WARM:
        _st["warm"] += 1
        return None
    t0 = time.perf_counter()
    _mark("tg>")
    leaves, kind = _leaves(state)
    live = [*leaves, positions, input_ids]
    if input_ids_global is not None and input_ids_global is not input_ids:
        live.append(input_ids_global)
    key = (kind, tuple((t.dtype, tuple(t.shape)) for t in live))
    if dspark_layers:
        key += (dspark_layers,)  # [cpdsg]
    g = _graphs.get(key)
    if g is None:
        g = _capture(model, key, live, kind, len(leaves), forward_batch, dspark_layers)
        if g is None:
            return None
    for b, t in zip(g.static, live):
        b.copy_(t)
    if g.kv_refs is not None:
        cur = _kv_targets(forward_batch)
        if cur is None or any(d.shape != s.shape or d.dtype != s.dtype for d, s in zip(g.kv_refs, cur)):
            # cannot refresh the captured store's inputs: every rank sees the same layout, so all fall back together
            _st["skip"]["kv layout"] = _st["skip"].get("kv layout", 0) + 1
            return None
        for d, s in zip(g.kv_refs, cur):
            if d is not s:
                d.copy_(s)
    backend = live_meta = None
    if g.meta_cap is not None:
        from sglang.srt.model_executor.forward_context import get_attn_backend

        backend = get_attn_backend()
        live_meta = backend.forward_metadata
        if not _attn_refresh(g.meta_cap, live_meta):
            _st["skip"]["attn layout"] = _st["skip"].get("attn layout", 0) + 1
            return None
        backend.forward_metadata = g.meta_cap
    try:
        with _step(forward_batch):
            _replay(g)
    finally:
        if backend is not None:
            backend.forward_metadata = live_meta
    out = g.outputs
    if dspark_layers:
        dspark_aux.extend(out[2:])  # [cpdsg]
    if _st["checks"] < _CHECK:
        _check(model, g, live, forward_batch, out)
    _st["replays"] += 1
    _st["host_ms"] += (time.perf_counter() - t0) * 1e3
    n = _st["replays"]
    if dspark_layers:
        _st["dspark"] = _st.get("dspark", 0) + 1
        if _st["dspark"] == 1:
            logger.warning("[cpdsg] first tail graph replay of a DSpark target extend (%d local rows, aux layers %s)",
                           live[0].shape[0], list(dspark_layers))
    if n == 1 or n % _LOG_EVERY == 0 or (_TIMING and n in (50, 200)):
        logger.warning(
            "[s13tg] replays %d, mean host %.2f ms per tail, skipped %s%s",
            n,
            _st["host_ms"] / n,
            dict(_st["skip"]),
            "" if not _TIMING else " | per replay ms: " + " ".join(
                f"{k} {v * 1e3 / n:.3f}" for k, v in sorted(_tacc.items())
            ) + f" | breaks {len(g.kinds)}: " + " ".join(
                f"{k} x{g.kinds.count(k)}" for k in sorted(set(g.kinds))
            ),
        )
    _mark("tg<")
    return _rebuild((False, out[1] is not None), list(out))
