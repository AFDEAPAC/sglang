"""[cp3] The routed MoE of a V4.1 prefill CP extend on gfx942 (installed by patch_cp3.py as
sglang/srt/models/deepseek_common/amd/gfx942_cp_moe.py; every switch needs SGLANG_DSV41_HIP_PREFILL_CP=1).

Stock CP all-gathers the bf16 post-attention-norm rows of the whole extend, routes them on every rank, quantizes them
twice (a16wmix fp8 stage1, shared expert gate_up) and runs the TP-sharded experts on all rows; the TP partial sums go
back with a reduce-scatter (SGLANG_DSV41_HIP_PREFILL_CP_RS) and the next layer waits for both collectives.

SGLANG_DSV41_HIP_PREFILL_CP_MOE_LOCAL_ROUTER=1  the router GEMM + top-k run on the rank's own rows; the weights and ids
    cross the CP group in a [rows, 16] fp32 all-gather and the gathered rows skip the gate.
SGLANG_DSV41_HIP_PREFILL_CP_MOE_FP8AG=1         (implies LOCAL_ROUTER) the rows cross the CP group as fp8 with their
    per-token scale: the post-attention norm's attached pair of the local rows (one quant launch when it is missing).
    The gathered pair is the operand of the a16wmix fp8 stage1 (prequant_provider) and of the shared expert's gate_up
    (_hip_mxfp8_operand), exactly what non-CP TP takes from the norm; the MoE gets a bf16 proxy that is never read.
DO NOT ENABLE EARLY_AG / SHARED_LOCAL / CHUNKS>1 (SESSION CP-3): every side-stream collective variant deadlocked on node1
(CHUNKS=2 under the profiler at 6144; EARLY_AG and SHARED_LOCAL on the first 15-request batched extend, GPUs spinning at
100%): a spin-waiting collective kernel on the side stream holds CUs that a co-residency-dependent compute kernel on the
main stream needs. Kept for reference only; the delivery switch is FP8AG (single stream).
SGLANG_DSV41_HIP_PREFILL_CP_MOE_EARLY_AG=1      (with FP8AG) the fp8 rows' all-gather starts on a side stream right after
    the local quant, under the local router / top-k / pack; the top-k all-gather follows it there.
SGLANG_DSV41_HIP_PREFILL_CP_MOE_SHARED_LOCAL=1  (implies EARLY_AG) the shared expert runs on the local rows with this TP
    group's weights replicated once (gate_up fp8 rowwise from the shards, down dequantized to bf16, unquantized
    intermediate) while the routed output's reduce-scatter runs on the side stream; its output is added after it.
    No side-stream collective overlaps the (persistent) routed MoE kernels.
SGLANG_DSV41_HIP_PREFILL_CP_MOE_CHUNKS=n        the local rows in n chunks: the all-gathers run ahead on a side stream
    and chunk i's reduce-scatter runs there while the experts of chunk i+1 run (default 1: one stream). Measured slower
    (each chunk re-reads every expert's weights) and hung once under the profiler: not for delivery.
SGLANG_DSV41_HIP_PREFILL_CP_MOE_MIN_ROWS=r      local rows below r keep the stock path (default 256: the tail layers).
SGLANG_DSV41_HIP_PREFILL_CP_MOE_CHECK=n         the first n calls per process also run the stock path (twice on the first
    call) and log max/mean |d| and the relative error of the local output rows.
"""

import logging
import os
from contextlib import nullcontext

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)


def _on(name):
    return os.environ.get(name, "0").lower() in ("1", "true")


_CP = _on("SGLANG_DSV41_HIP_PREFILL_CP")
FP8AG = _CP and _on("SGLANG_DSV41_HIP_PREFILL_CP_MOE_FP8AG")
LOCAL_ROUTER = _CP and (FP8AG or _on("SGLANG_DSV41_HIP_PREFILL_CP_MOE_LOCAL_ROUTER"))
SHARED_LOCAL = FP8AG and _on("SGLANG_DSV41_HIP_PREFILL_CP_MOE_SHARED_LOCAL")
# layers up to this one replicate their shared expert (~47 MB each); later (bounded-replay tail) layers keep it sharded
_SHARED_MAX_LAYER = int(os.environ.get("SGLANG_DSV41_HIP_PREFILL_CP_MOE_SHARED_MAX_LAYER", "19"))
EARLY_AG = FP8AG and (SHARED_LOCAL or _on("SGLANG_DSV41_HIP_PREFILL_CP_MOE_EARLY_AG"))
CHUNKS = max(1, int(os.environ.get("SGLANG_DSV41_HIP_PREFILL_CP_MOE_CHUNKS", "1")))
MIN_ROWS = int(os.environ.get("SGLANG_DSV41_HIP_PREFILL_CP_MOE_MIN_ROWS", "256"))
_CHECK = int(os.environ.get("SGLANG_DSV41_HIP_PREFILL_CP_MOE_CHECK", "0"))
ENABLED = LOCAL_ROUTER or (_CP and CHUNKS > 1)
# [vcp] SGLANG_DSV41_HIP_PREFILL_CP_VISION=1: the local router routes with the text bias (experts called with
# input_ids=None), so a batch with image inputs keeps the stock CP MoE at layers with vision routing
_VCP = _CP and _on("SGLANG_DSV41_HIP_PREFILL_CP_VISION")

_META = 16  # fp32 columns per row: scale, top-k weights, top-k ids (bits)
_state = {"checks": 0, "calls": 0, "announced": False}
_moe_ok = {}
_streams = {}
# data_ptr of a proxy -> [fp8 rows, scale, taken]; the a16wmix stage1 takes the pair through prequant_provider
_prequant = {}


@triton.jit
def _pack_meta_kernel(s_ptr, w_ptr, i_ptr, out_ptr, n, K: tl.constexpr, HAS_S: tl.constexpr, BLOCK: tl.constexpr):
    rows = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = rows < n
    base = out_ptr + rows * 16
    if HAS_S:
        tl.store(base, tl.load(s_ptr + rows, mask=m), mask=m)
    for k in tl.static_range(K):
        tl.store(base + 1 + k, tl.load(w_ptr + rows * K + k, mask=m), mask=m)
        ids = tl.load(i_ptr + rows * K + k, mask=m)
        tl.store(base + 1 + K + k, ids.to(tl.float32, bitcast=True), mask=m)


@triton.jit
def _unpack_meta_kernel(m_ptr, s_ptr, w_ptr, i_ptr, n, K: tl.constexpr, HAS_S: tl.constexpr, BLOCK: tl.constexpr):
    rows = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = rows < n
    base = m_ptr + rows * 16
    if HAS_S:
        tl.store(s_ptr + rows, tl.load(base, mask=m), mask=m)
    for k in tl.static_range(K):
        tl.store(w_ptr + rows * K + k, tl.load(base + 1 + k, mask=m), mask=m)
        bits = tl.load(base + 1 + K + k, mask=m)
        tl.store(i_ptr + rows * K + k, bits.to(tl.int32, bitcast=True), mask=m)


def _pack(s, w, ids):
    n, k = w.shape
    assert 2 * k + 1 <= _META and w.dtype == torch.float32 and ids.dtype == torch.int32, (w.dtype, ids.dtype, k)
    w, ids = w.contiguous(), ids.contiguous()
    out = torch.empty((n, _META), dtype=torch.float32, device=w.device)
    if n:
        _pack_meta_kernel[(triton.cdiv(n, 256),)](
            s if s is not None else w, w, ids, out, n, K=k, HAS_S=s is not None, BLOCK=256, num_warps=4
        )
    return out


def _unpack(meta, k, has_s):
    n = meta.shape[0]
    w = torch.empty((n, k), dtype=torch.float32, device=meta.device)
    ids = torch.empty((n, k), dtype=torch.int32, device=meta.device)
    s = torch.empty((n, 1), dtype=torch.float32, device=meta.device) if has_s else None
    if n:
        _unpack_meta_kernel[(triton.cdiv(n, 256),)](
            meta, s if has_s else w, w, ids, n, K=k, HAS_S=has_s, BLOCK=256, num_warps=4
        )
    return s, w, ids


def _install_provider():
    from aiter.ops.flydsl import a16wmix_fused_moe as amix

    inner = amix.prequant_provider
    if getattr(inner, "_cp3", False):
        return
    def provider(h):
        ent = _prequant.get(h.data_ptr()) if _prequant else None
        if ent is not None and h.dim() == 2 and ent[0].shape == h.shape:
            ent[2] = True
            return ent[0], ent[1]
        return inner(h) if inner is not None else None
    provider._cp3 = True
    amix.prequant_provider = provider


def _moe_supported(moe):
    from sglang.srt.models.deepseek_v2 import DeepseekV2MoE

    if not isinstance(moe, DeepseekV2MoE):
        return False, "not DeepseekV2MoE"
    if getattr(moe, "is_hash", False):
        return False, "hash-routed"
    if moe.num_fused_shared_experts != 0 or moe.shared_experts is None or moe._shared_expert_tp1:
        return False, "shared expert layout"
    if moe._enable_a2a_moe or moe._fuse_shared_experts_inside_sbo:
        return False, "a2a / SBO"
    if FP8AG:
        from aiter.ops.flydsl import a16wmix_fused_moe as amix

        if not amix._fp8_enabled():
            return False, "a16wmix fp8 stage1 off"
    return True, "ok"


def _vcp_vision_batch(layer, fb):
    """[vcp] A batch with multimodal inputs at a layer with vision routing (gate.e_score_correction_bias_vl)."""
    gate = getattr(getattr(layer, "mlp", None), "gate", None)
    mm = getattr(fb, "mm_inputs", None)
    if getattr(gate, "e_score_correction_bias_vl", None) is None or mm is None or not any(x is not None for x in mm):
        return False
    if not _state.get("vcp_note"):
        _state["vcp_note"] = True
        logger.warning("[vcp] [cp3] image batch: the stock CP MoE routes it (vision bias)")
    return True


def _eligible(layer, x, fb):
    from sglang.srt.layers.cp.utils import is_cp_active
    from sglang.srt.layers.moe import get_moe_a2a_backend
    from sglang.srt.runtime_context import get_parallel

    if not (x.dim() == 2 and x.dtype == torch.bfloat16 and x.is_contiguous() and x.shape[0] >= MIN_ROWS):
        return False
    if not (fb.forward_mode.is_extend() and is_cp_active(fb)):
        return False
    if _VCP and _vcp_vision_batch(layer, fb):  # [vcp]
        return False  # [vcp]
    if torch.cuda.is_current_stream_capturing() or not get_moe_a2a_backend().is_none():
        return False
    if getattr(layer.config, "model_type", None) != "deepseek_v41":
        return False
    moe = layer.mlp
    ok = _moe_ok.get(id(moe))
    if ok is None:
        ok, why = _moe_supported(moe)
        _moe_ok[id(moe)] = ok
        if not ok:
            logger.warning("[cp3] layer %s keeps the stock CP MoE: %s", getattr(moe, "layer_id", "?"), why)
    if not ok:
        return False
    p = get_parallel()
    return p.tp_group.world_size == p.attn_cp_size and p.tp_group.rank_in_group == p.attn_cp_rank


def _comm_stream(device):
    s = _streams.get(device.index)
    if s is None:
        try:
            s = torch.cuda.Stream(device=device, priority=-1)
        except Exception:  # noqa: BLE001 - a default-priority stream still overlaps
            s = torch.cuda.Stream(device=device)
        _streams[device.index] = s
    return s


def _bounds(n, k):
    k = max(1, min(k, n // 64))
    step = -(-n // k)
    step = -(-step // 8) * 8
    out, a = [], 0
    while a < n:
        out.append((a, min(n, a + step)))
        a += step
    return out


def _gather(x, q, meta, a, b, cp):
    """All-gather local rows [a, b) of the operands in rank order (current stream)."""
    from sglang.srt.layers.dp_attention import attn_cp_all_gather_into_tensor

    m = b - a
    hid = qg = mg = None
    if q is not None:
        qg = torch.empty((cp * m, q.shape[1]), dtype=q.dtype, device=q.device)
        attn_cp_all_gather_into_tensor(qg.view(torch.bfloat16), q[a:b].view(torch.bfloat16))
    else:
        hid = torch.empty((cp * m, x.shape[1]), dtype=x.dtype, device=x.device)
        attn_cp_all_gather_into_tensor(hid, x[a:b])
    if meta is not None:
        mg = torch.empty((cp * m, _META), dtype=meta.dtype, device=meta.device)
        attn_cp_all_gather_into_tensor(mg, meta[a:b])
    return hid, qg, mg


def _alloc(x, q, meta, a, b, cp):
    """Gather outputs, allocated on the current (compute) stream before a side stream fills them."""
    m = b - a
    hid = None if q is not None else torch.empty((cp * m, x.shape[1]), dtype=x.dtype, device=x.device)
    qg = None if q is None else torch.empty((cp * m, q.shape[1]), dtype=q.dtype, device=q.device)
    mg = None if meta is None else torch.empty((cp * m, _META), dtype=meta.dtype, device=meta.device)
    return hid, qg, mg


def _gather_into(x, q, meta, a, b, bufs):
    from sglang.srt.layers.dp_attention import attn_cp_all_gather_into_tensor

    hid, qg, mg = bufs
    if qg is not None:
        attn_cp_all_gather_into_tensor(qg.view(torch.bfloat16), q[a:b].view(torch.bfloat16))
    else:
        attn_cp_all_gather_into_tensor(hid, x[a:b])
    if mg is not None:
        attn_cp_all_gather_into_tensor(mg, meta[a:b])


def _experts(layer, fb, bufs, k, skip_shared=False):
    """The TP-partial MoE output of gathered rows (the caller's reduce-scatter completes the sum)."""
    from sglang.srt.layers.moe.topk import StandardTopKOutput
    from sglang.srt.models.deepseek_common.moe_transport import _every_row_routed
    from sglang.srt.runtime_context import get_forward

    hid, qg, mg = bufs
    moe = layer.mlp
    rows = (qg if qg is not None else hid).shape[0]
    topk = None
    sg = None
    if mg is not None:
        sg, wg, ig = _unpack(mg, k, qg is not None)
        topk = StandardTopKOutput(wg, ig, None)
    if qg is not None:
        inp = torch.empty((rows, qg.shape[1]), dtype=torch.bfloat16, device=qg.device)
        inp._hip_mxfp8_operand = (qg, sg)
        ent = [qg, sg, False]
        _prequant[inp.data_ptr()] = ent
    else:
        inp = hid
    if topk is not None:
        inp._cp3_topk = topk
    try:
        with get_forward().scoped(mlp_reduce_scatter=True, defer_moe_finalize=False), _every_row_routed(fb, rows):
            y = moe(inp, fb, input_ids=None, input_ids_global=None, skip_shared_experts=skip_shared,
                    return_moe_output=False)
    finally:
        if qg is not None:
            _prequant.pop(inp.data_ptr(), None)
    if qg is not None and not ent[2]:
        raise RuntimeError("[cp3] the a16wmix fp8 stage1 did not take the gathered fp8 rows (prequant_provider)")
    return y


def _reduce_scatter(y, out):
    """Complete the TP sum of gathered rows y onto this rank's rows out (current stream)."""
    from sglang.srt.models.deepseek_common import moe_transport as mt
    from sglang.srt.runtime_context import get_parallel

    p = get_parallel()
    cp = p.attn_cp_size
    if mt._DSV41_HIP_CP_RS and y.shape[0] % cp == 0 and y.nbytes >= mt._DSV41_HIP_CP_RS_MIN_BYTES:
        p.tp_group.reduce_scatter_tensor(out, y.contiguous())
    else:
        out.copy_(p.tp_group.all_reduce(y).tensor_split(cp)[p.attn_cp_rank])


def _local_quant(x):
    """(fp8 rows, fp32 scale [rows, 1]) of this rank's rows: the post-attention norm's attached pair."""
    from sglang.kernels.ops.quantization import gfx942_decode_fuse as fuse

    pair = fuse.attached_per_token_quant(x, x) if fuse.RMSNORM_PTQ else None
    if pair is None:
        from sglang.srt.layers.quantization.fp8_utils import per_token_group_quant_fp8

        pair = per_token_group_quant_fp8(x, group_size=x.shape[1])
        if not _state.get("quant_note"):
            _state["quant_note"] = True
            logger.warning("[cp3] MoE input without an attached per-token quant: one quant launch per layer")
    return pair


def _local_route(layer, x, fb, s):
    """The top-k of this rank's rows packed with their scale s ([rows] fp32 or None), and k."""
    from sglang.srt.models.deepseek_common.amd import deepseek_v2_hip_moe as hip_moe
    from sglang.srt.models.deepseek_common.moe_transport import _every_row_routed

    moe = layer.mlp
    with _every_row_routed(fb, x.shape[0]):
        logits, partials = hip_moe.forward_gate(moe, x, None, fused_gate=True)
        kw = {} if partials is None else {"router_logits_partials": partials}
        topk = moe.topk(x, logits, **kw)
    return _pack(s, topk.topk_weights, topk.topk_ids), topk.topk_weights.shape[1]


def _local_operands(layer, x, fb):
    """(fp8 rows, scale) and the packed top-k of this rank's rows."""
    q = s = meta = None
    k = layer.mlp.top_k
    if FP8AG:
        q, s = _local_quant(x)
        s = s.reshape(-1).contiguous()
    if LOCAL_ROUTER:
        meta, k = _local_route(layer, x, fb, s)
    return q, meta, k


@triton.jit
def _silu_mul_clamp_kernel(x_ptr, y_ptr, inter, stride_x, limit, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    m = offs < inter
    g = tl.load(x_ptr + row * stride_x + offs, mask=m, other=0.0).to(tl.float32)
    u = tl.load(x_ptr + row * stride_x + inter + offs, mask=m, other=0.0).to(tl.float32)
    g = tl.minimum(g, limit)
    u = tl.minimum(tl.maximum(u, -limit), limit)
    tl.store(y_ptr + row * inter + offs, (g / (1.0 + tl.exp(-g)) * u).to(tl.bfloat16), mask=m)


def _shared_full(moe):
    """This TP group's shared expert gathered once from the shards: gate_up as an fp8 rowwise linear (weight = W.t(),
    bpreshuffled where the CK GEMM takes it, per-channel scale) and down dequantized to bf16 [H, I]."""
    st = moe.__dict__.get("_cp3_shared")
    if st is not None:
        return st
    from aiter.ops.shuffle import shuffle_weight
    from sglang.srt.layers.quantization.fp8_utils import unshuffle_aiter_fp8_weight, use_aiter_bpreshuffle_gemm
    from sglang.srt.runtime_context import get_parallel

    tp = get_parallel().tp_group
    world = tp.world_size

    def logical(lin):
        w = lin.weight.t()
        n, k = w.shape
        if w.element_size() == 1 and use_aiter_bpreshuffle_gemm(n, k):
            w = unshuffle_aiter_fp8_weight(w)
        return w.contiguous(), lin.weight_scale.reshape(-1).float().contiguous()

    def gather(t):
        out = t.new_empty((world, *t.shape))
        if t.element_size() == 1:
            tp.all_gather_into_tensor(out.view(torch.uint8).view(-1), t.view(torch.uint8).view(-1))
        else:
            tp.all_gather_into_tensor(out.view(-1), t.reshape(-1))
        return out

    se = moe.shared_experts
    gu, gus = logical(se.gate_up_proj)  # [2 Ir, H], [2 Ir]
    dn, dns = logical(se.down_proj)  # [H, Ir], [H]
    ir = gu.shape[0] // 2
    g_gu, g_gus, g_dn = gather(gu), gather(gus), gather(dn)
    w_gu = torch.cat([g_gu[:, :ir].reshape(world * ir, -1), g_gu[:, ir:].reshape(world * ir, -1)])
    s_gu = torch.cat([g_gus[:, :ir].reshape(-1), g_gus[:, ir:].reshape(-1)]).view(-1, 1).contiguous()
    w_dn = g_dn.permute(1, 0, 2).reshape(dn.shape[0], world * ir)
    w_dn = (w_dn.float() * dns.view(-1, 1)).to(torch.bfloat16).contiguous()
    n, k = w_gu.shape
    if use_aiter_bpreshuffle_gemm(n, k):
        w_gu = shuffle_weight(w_gu.contiguous(), (16, 16))
    limit = float("inf") if se.swiglu_limit is None else float(se.swiglu_limit)
    st = {"w_gu": w_gu.t(), "s_gu": s_gu, "w_dn": w_dn, "limit": limit, "inter": world * ir}
    del g_gu, g_gus, g_dn
    moe.__dict__["_cp3_shared"] = st
    logger.warning("[cp3] layer %s shared expert replicated: gate_up %s fp8 + down %s bf16",
                   moe.layer_id, tuple(st["w_gu"].shape), tuple(w_dn.shape))
    return st


def _shared_local(moe, q, s):
    """The complete shared-expert output of this rank's rows from their fp8 pair (q [n, H], s [n, 1])."""
    from sglang.srt.layers.quantization.fp8_utils import apply_fp8_linear

    st = _shared_full(moe)
    gu = apply_fp8_linear((q, s), st["w_gu"], st["s_gu"], use_per_token_if_dynamic=True)
    inter = st["inter"]
    y = torch.empty((gu.shape[0], inter), dtype=torch.bfloat16, device=gu.device)
    if gu.shape[0]:
        _silu_mul_clamp_kernel[(gu.shape[0],)](gu, y, inter, gu.stride(0), st["limit"],
                                               BLOCK=triton.next_power_of_2(inter), num_warps=8)
    return torch.nn.functional.linear(y, st["w_dn"])


def _run_overlap(layer, x, fb, cp):
    """One chunk with the side stream carrying only collectives that overlap non-MoE kernels: the fp8 all-gather
    under the local router / top-k / pack (EARLY_AG), the routed reduce-scatter under the local shared expert."""
    from sglang.srt.layers.dp_attention import attn_cp_all_gather_into_tensor

    moe = layer.mlp
    n, h = x.shape
    local_shared = SHARED_LOCAL and moe.layer_id <= _SHARED_MAX_LAYER
    if local_shared:
        _shared_full(moe)  # its one-time all-gathers must not run beside a side-stream collective
    main = torch.cuda.current_stream()
    comm = _comm_stream(x.device)
    q, s = _local_quant(x)
    s1 = s.reshape(-1).contiguous()
    qg = torch.empty((cp * n, h), dtype=q.dtype, device=q.device)
    comm.wait_stream(main)
    with torch.cuda.stream(comm):
        attn_cp_all_gather_into_tensor(qg.view(torch.bfloat16), q.view(torch.bfloat16))
    meta, k = _local_route(layer, x, fb, s1)
    mg = torch.empty((cp * n, _META), dtype=meta.dtype, device=meta.device)
    comm.wait_stream(main)
    with torch.cuda.stream(comm):
        attn_cp_all_gather_into_tensor(mg, meta)
    main.wait_stream(comm)
    y = _experts(layer, fb, (None, qg, mg), k, skip_shared=local_shared)
    out = x.new_empty((n, h))
    keep = [x, q, s, s1, meta, qg, mg, y, out]
    if not local_shared:
        _reduce_scatter(y, out)
        return out
    comm.wait_stream(main)
    with torch.cuda.stream(comm):
        _reduce_scatter(y, out)
    sh = _shared_local(moe, q, s)
    main.wait_stream(comm)
    out += sh
    del keep
    return out


def _run(layer, x, fb):
    from sglang.srt.runtime_context import get_parallel

    cp = get_parallel().attn_cp_size
    n, h = x.shape
    if FP8AG:
        _install_provider()
    if EARLY_AG and CHUNKS == 1:
        return _run_overlap(layer, x, fb, cp)
    q, meta, k = _local_operands(layer, x, fb)
    bounds = _bounds(n, CHUNKS)
    out = x.new_empty((n, h))
    if len(bounds) == 1:
        y = _experts(layer, fb, _gather(x, q, meta, 0, n, cp), k)
        _reduce_scatter(y, out)
        return out
    main = torch.cuda.current_stream()
    comm = _comm_stream(x.device)
    bufs = [_alloc(x, q, meta, a, b, cp) for a, b in bounds]
    keep = [x, q, meta, out, bufs]
    comm.wait_stream(main)
    gathered = []
    with torch.cuda.stream(comm):
        for (a, b), buf in zip(bounds, bufs):
            _gather_into(x, q, meta, a, b, buf)
            gathered.append(comm.record_event())
    for (a, b), buf, ev in zip(bounds, bufs, gathered):
        main.wait_event(ev)
        y = _experts(layer, fb, buf, k)
        keep.append(y)
        comm.wait_stream(main)
        with torch.cuda.stream(comm):
            _reduce_scatter(y, out[a:b])
    main.wait_stream(comm)
    del keep
    return out


def run(layer, x, fb, input_ids, input_ids_global, stock):
    """This rank's MoE output rows for its CP extend rows x, or None where the stock path applies."""
    if not _eligible(layer, x, fb):
        return None
    if not _state["announced"]:
        _state["announced"] = True
        logger.warning(
            "[cp3] CP MoE: local router %s, fp8 all-gather %s, early all-gather %s, local shared expert %s, chunks %d "
            "(min local rows %d, check %d)", LOCAL_ROUTER, FP8AG, EARLY_AG, SHARED_LOCAL, CHUNKS, MIN_ROWS, _CHECK,
        )
    if _state["checks"] >= _CHECK:
        return _run(layer, x, fb)
    _state["checks"] += 1
    out = _run(layer, x, fb)
    ref = stock()
    d = (out.float() - ref.float()).abs()
    msg = (f"[cp3] check {_state['checks']}: layer {layer.mlp.layer_id} rows {x.shape[0]} max|d| {d.max().item():.3e} "
           f"mean|d| {d.mean().item():.3e} rel {(d.norm() / ref.float().norm().clamp_min(1e-30)).item():.3e} "
           f"finite {bool(torch.isfinite(out).all().item())}")
    if _state["checks"] == 1:
        ref2 = stock()
        d2 = (ref2.float() - ref.float()).abs()
        msg += f" | stock vs stock max|d| {d2.max().item():.3e} rel {(d2.norm() / ref.float().norm()).item():.3e}"
    logger.warning(msg)
    return out
