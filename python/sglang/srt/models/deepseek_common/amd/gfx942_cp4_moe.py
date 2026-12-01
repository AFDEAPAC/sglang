"""[cp4] The CP extend MoE body on gfx942 (installed by patch_cp4.py as
sglang/srt/models/deepseek_common/amd/gfx942_cp4_moe.py). install() replaces gfx942_cp_moe._run (SESSION CP-3) when
one of these switches is set; all need SGLANG_DSV41_HIP_PREFILL_CP=1 and ..._CP_MOE_FP8AG=1 (single stream):

SGLANG_DSV41_HIP_PREFILL_CP_MOE_ACCUM=1    the shared expert runs first and its output is the buffer the routed a16wmix
    gemm2 accumulates into (atomic fadd, aiter a16wmix_fused_moe.accum_out_provider added by patch_cp4.py): no
    routed + shared add, no zeroing of a routed output buffer. Only where the routed scale is folded into the top-k
    weights (aiter) or is 1; elsewhere the layer keeps the CP-3 body.
SGLANG_DSV41_HIP_PREFILL_CP_MOE_RS_NCCL=1  the MoE output reduce-scatter always runs on RCCL (pynccl) straight from the
    MoE output; the aiter custom reduce-scatter (taken up to its size limit: CP8 at 4096 tokens) first copies its
    input into the registered buffer.
SGLANG_DSV41_HIP_PREFILL_CP_MOE_SDMA_AG=1  the fp8 rows and the packed top-k cross the CP group on the SDMA engines
    (gfx942_sdma_ag.py: IPC-mapped peer buffers, hipMemcpyDeviceToDeviceNoCU copies + 4-byte NoCU flag copies, the
    compute stream waits with hipStreamWaitValue32 right before the experts). The rows leave right after the local
    quant, so they travel under the local router / top-k; no collective kernel runs beside compute.
SGLANG_DSV41_HIP_PREFILL_CP_MOE_SDMA_SHARED=1  (with SDMA_AG) the shared expert also runs under the transfer: on the
    local rows with this TP group's shared weights replicated once (gfx942_cp_moe._shared_full / _shared_local,
    layers <= ..._SHARED_MAX_LAYER, ~47 MB each), added to the reduce-scatter output; the routed MoE skips it.
gfx942_cp_moe's SGLANG_DSV41_HIP_PREFILL_CP_MOE_CHECK=n compares this body with the stock CP MoE as before.
"""

import logging
import os

import torch

logger = logging.getLogger(__name__)


def _on(name):
    return os.environ.get(name, "0").lower() in ("1", "true")


_FP8AG = _on("SGLANG_DSV41_HIP_PREFILL_CP") and _on("SGLANG_DSV41_HIP_PREFILL_CP_MOE_FP8AG")
ACCUM = _FP8AG and _on("SGLANG_DSV41_HIP_PREFILL_CP_MOE_ACCUM")
RS_NCCL = _FP8AG and _on("SGLANG_DSV41_HIP_PREFILL_CP_MOE_RS_NCCL")
SDMA_AG = _FP8AG and _on("SGLANG_DSV41_HIP_PREFILL_CP_MOE_SDMA_AG")
SDMA_SHARED = SDMA_AG and _on("SGLANG_DSV41_HIP_PREFILL_CP_MOE_SDMA_SHARED")
ENABLED = ACCUM or RS_NCCL or SDMA_AG

_mod = None
_accum = {}  # data_ptr of a proxy -> [buffer the routed gemm2 accumulates into, taken]
_scale_ok = {}


def _install_accum():
    from aiter.ops.flydsl import a16wmix_fused_moe as amix

    if getattr(amix, "_cp4_accum", False):
        return
    if not hasattr(amix, "accum_out_provider"):
        raise RuntimeError("[cp4] aiter a16wmix_fused_moe has no accum_out_provider: apply patch_cp4.py")

    def provider(h):
        ent = _accum.get(h.data_ptr()) if _accum else None
        if ent is not None and ent[0].shape == h.shape and ent[0].dtype == torch.bfloat16 and ent[0].is_contiguous():
            ent[1] = True
            return ent[0]
        return None

    amix.accum_out_provider = provider
    amix._cp4_accum = True


def _accum_ok(moe):
    """True where forward_normal leaves the routed output unscaled after the experts (scale folded into the top-k
    weights by aiter, or a unit scale), so the shared rows already in the buffer are not rescaled."""
    ok = _scale_ok.get(id(moe))
    if ok is None:
        from sglang.srt.models import deepseek_v2 as v2

        folded = bool(getattr(v2, "_use_aiter", False) and getattr(moe, "routed_scaling_factor_fused_in_topk", False))
        ok = folded or float(getattr(moe, "routed_scaling_factor", 1.0) or 1.0) == 1.0
        _scale_ok[id(moe)] = ok
        logger.warning("[cp4] layer %s MoE accumulate %s (routed scale %s, folded in top-k %s)", moe.layer_id,
                       "on" if ok else "OFF", getattr(moe, "routed_scaling_factor", None), folded)
    return ok


def _experts_accum(layer, fb, bufs, k):
    """Shared expert first, then the routed experts accumulate into its output: the TP-partial MoE output of the
    gathered rows (the caller's reduce-scatter completes the sum)."""
    from sglang.srt.layers.moe.topk import StandardTopKOutput
    from sglang.srt.models.deepseek_common.moe_transport import _every_row_routed
    from sglang.srt.runtime_context import get_forward

    mod = _mod
    _, qg, mg = bufs
    moe = layer.mlp
    rows = qg.shape[0]
    sg, wg, ig = mod._unpack(mg, k, True)
    inp = torch.empty((rows, qg.shape[1]), dtype=torch.bfloat16, device=qg.device)
    inp._hip_mxfp8_operand = (qg, sg)
    inp._cp3_topk = StandardTopKOutput(wg, ig, None)
    pre = [qg, sg, False]
    acc = [None, False]
    mod._prequant[inp.data_ptr()] = pre
    try:
        with get_forward().scoped(mlp_reduce_scatter=True, defer_moe_finalize=False), _every_row_routed(fb, rows):
            sh = moe._forward_shared_experts(inp, None)
            acc[0] = sh
            _accum[inp.data_ptr()] = acc
            y = moe(inp, fb, input_ids=None, input_ids_global=None, skip_shared_experts=True,
                    return_moe_output=False)
    finally:
        mod._prequant.pop(inp.data_ptr(), None)
        _accum.pop(inp.data_ptr(), None)
    if not pre[2]:
        raise RuntimeError("[cp4] the a16wmix fp8 stage1 did not take the gathered fp8 rows (prequant_provider)")
    if not acc[1] or y.data_ptr() != sh.data_ptr():
        # the routed rows went elsewhere (another MoE kernel): add the shared rows, stop accumulating on this layer
        _scale_ok[id(moe)] = False
        logger.warning("[cp4] layer %s: the routed gemm2 did not accumulate into the shared output; adding instead",
                       moe.layer_id)
        y = y + sh
    return y


def _reduce_scatter(y, out):
    from sglang.srt.models.deepseek_common import moe_transport as mt
    from sglang.srt.runtime_context import get_parallel

    p = get_parallel()
    if RS_NCCL and mt._DSV41_HIP_CP_RS and y.shape[0] % p.attn_cp_size == 0 and y.is_contiguous():
        p.tp_group._reduce_scatter_tensor(out, y)
    else:
        _mod._reduce_scatter(y, out)


def _sdma_operands(ring, layer, x, fb, local_shared):
    """Local quant -> SDMA push of the fp8 rows, then the local router / top-k (and the local shared expert) on the
    compute stream while they travel, the meta push + flags, and the flag waits right before the experts."""
    mod = _mod
    if local_shared:
        mod._shared_full(layer.mlp)  # its one-time collectives run before any SDMA push of this call
    q, s = mod._local_quant(x)
    ring.begin(x.shape[0])
    ring.push_rows(q)
    meta, k = mod._local_route(layer, x, fb, s.reshape(-1).contiguous())
    ring.push_meta(meta)
    sh = mod._shared_local(layer.mlp, q, s) if local_shared else None
    ring.wait()
    return (None, ring.qg.view(q.dtype), ring.mg), k, sh


def _run(layer, x, fb):
    from sglang.srt.runtime_context import get_parallel

    mod = _mod
    cp = get_parallel().attn_cp_size
    n, h = x.shape
    moe = layer.mlp
    mod._install_provider()
    ring = None
    if SDMA_AG:
        from sglang.srt.models.deepseek_common.amd import gfx942_sdma_ag as sdma

        if sdma.fits(n, cp):
            ring = sdma.get(cp, h, x.device)
    sh = None
    if ring is not None:
        bufs, k, sh = _sdma_operands(ring, layer, x, fb, SDMA_SHARED and moe.layer_id <= mod._SHARED_MAX_LAYER)
    else:
        q, meta, k = mod._local_operands(layer, x, fb)
        bufs = mod._gather(x, q, meta, 0, n, cp)
    if sh is not None:
        y = mod._experts(layer, fb, bufs, k, skip_shared=True)
    elif ACCUM and _accum_ok(moe):
        _install_accum()
        y = _experts_accum(layer, fb, bufs, k)
    else:
        y = mod._experts(layer, fb, bufs, k)
    out = x.new_empty((n, h))
    _reduce_scatter(y, out)
    if sh is not None:
        out += sh
    return out


def install(mod):
    """Point gfx942_cp_moe at this body when a switch is on (the stock CP-3 body otherwise)."""
    global _mod
    if not ENABLED:
        return
    if not (mod.FP8AG and mod.CHUNKS == 1 and not mod.EARLY_AG):
        logger.warning("[cp4] CP MoE switches need FP8AG without CHUNKS / EARLY_AG: keeping the CP-3 body")
        return
    _mod = mod
    mod._run = _run
    logger.warning("[cp4] CP MoE body: accumulate into the shared output %s, reduce-scatter on RCCL %s, SDMA "
                   "all-gather %s (local shared expert under it %s)", ACCUM, RS_NCCL, SDMA_AG, SDMA_SHARED)
