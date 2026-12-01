"""[rsq] INT8 reduce-scatter of the CP MoE output (SESSION 14 D4 experiment).

The CP MoE output y [T, H] bf16 is a TP-partial sum on every rank; the reduce-scatter gives rank r the sum of every
rank's rows [r*T/cp, (r+1)*T/cp). Here each rank quantizes y per (row, group of GS columns) to int8 with an fp32 scale
(amax / 127), packs a row as H int8 values followed by its H/GS scales (fp32 bytes), exchanges the packed rows with one
equal-split all-to-all (about half the bytes of the bf16 reduce-scatter) and sums the cp dequantized chunks in fp32 into
bf16 rows. A program takes GPB groups of one row as a [GPB, GS] tile (grid rows x H / (GPB * GS)).

Server use (installed by patch_rsq.py as sglang/srt/models/deepseek_common/amd/gfx942_cp_rsq.py; install() wraps
gfx942_cp4_moe._reduce_scatter, so it needs the CP-4 MoE body, i.e. ..._CP_MOE_ACCUM or ..._RS_NCCL):
  SGLANG_DSV41_HIP_PREFILL_CP_MOE_RS_Q8=1          the CP MoE reduce-scatter as above (pynccl all-to-all of the TP group)
  SGLANG_DSV41_HIP_PREFILL_CP_MOE_RS_Q8_MIN_ROWS   gathered rows below which the bf16 reduce-scatter stays (default 1024)
  SGLANG_DSV41_HIP_PREFILL_CP_MOE_RS_Q8_GS         columns per scale group (default 128; a program takes 1024 columns)
  SGLANG_DSV41_HIP_PREFILL_CP_MOE_RS_Q8_CHECK=n    the first n calls per process also run the bf16 reduce-scatter and log
                                                   the relative L2 / max error of the int8 result against it
"""
import logging
import os

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)
ENABLED = os.environ.get("SGLANG_DSV41_HIP_PREFILL_CP_MOE_RS_Q8", "0").lower() in ("1", "true")
MIN_ROWS = int(os.environ.get("SGLANG_DSV41_HIP_PREFILL_CP_MOE_RS_Q8_MIN_ROWS", "1024"))
GS = int(os.environ.get("SGLANG_DSV41_HIP_PREFILL_CP_MOE_RS_Q8_GS", "128"))
_CHECK = [int(os.environ.get("SGLANG_DSV41_HIP_PREFILL_CP_MOE_RS_Q8_CHECK", "0"))]


@triton.jit
def _quant_pack_kernel(y_ptr, buf_ptr, H: tl.constexpr, ROWB: tl.constexpr, GPB: tl.constexpr, GS: tl.constexpr):
    row = tl.program_id(0)
    g0 = tl.program_id(1) * GPB
    gi = tl.arange(0, GPB)
    idx = (g0 + gi)[:, None] * GS + tl.arange(0, GS)[None, :]
    x = tl.load(y_ptr + row.to(tl.int64) * H + idx).to(tl.float32)
    amax = tl.max(tl.abs(x), axis=1)
    inv = tl.where(amax > 0, 127.0 / amax, 0.0)
    q = tl.floor(x * inv[:, None] + 0.5)
    q = tl.minimum(tl.maximum(q, -127.0), 127.0).to(tl.int8)
    rb = buf_ptr + row.to(tl.int64) * ROWB
    tl.store(rb + idx, q)
    tl.store((rb + H).to(tl.pointer_type(tl.float32)) + g0 + gi, amax * (1.0 / 127.0))


@triton.jit
def _unpack_sum_kernel(buf_ptr, out_ptr, NL: tl.constexpr, CP: tl.constexpr, H: tl.constexpr, ROWB: tl.constexpr,
                       GPB: tl.constexpr, GS: tl.constexpr):
    row = tl.program_id(0)
    g0 = tl.program_id(1) * GPB
    gi = tl.arange(0, GPB)
    idx = (g0 + gi)[:, None] * GS + tl.arange(0, GS)[None, :]
    acc = tl.zeros([GPB, GS], dtype=tl.float32)
    for j in tl.static_range(CP):
        rb = buf_ptr + (j * NL + row).to(tl.int64) * ROWB
        q = tl.load(rb + idx).to(tl.float32)
        s = tl.load((rb + H).to(tl.pointer_type(tl.float32)) + g0 + gi)
        acc += q * s[:, None]
    tl.store(out_ptr + row.to(tl.int64) * H + idx, acc.to(tl.bfloat16))


def row_bytes(h, gs):
    return h + 4 * (h // gs)


def quant_pack(y, gs=128, buf=None, gpb=None, num_warps=1):
    # one wave per program (the per-group amax stays inside the wave: 2x faster than 4 waves on MI308X)
    gpb = gpb or max(1, 1024 // gs)
    t, h = y.shape
    assert y.is_contiguous() and y.dtype == torch.bfloat16 and h % (gs * gpb) == 0
    rb = row_bytes(h, gs)
    if buf is None:
        buf = torch.empty((t, rb), dtype=torch.int8, device=y.device)
    _quant_pack_kernel[(t, h // (gs * gpb))](y, buf, H=h, ROWB=rb, GPB=gpb, GS=gs, num_warps=num_warps)
    return buf


def unpack_sum(buf, cp, h, gs=128, out=None, gpb=None, num_warps=2):
    gpb = gpb or max(1, 1024 // gs)
    nl = buf.shape[0] // cp
    rb = row_bytes(h, gs)
    if out is None:
        out = torch.empty((nl, h), dtype=torch.bfloat16, device=buf.device)
    _unpack_sum_kernel[(nl, h // (gs * gpb))](buf, out, NL=nl, CP=cp, H=h, ROWB=rb, GPB=gpb, GS=gs,
                                               num_warps=num_warps)
    return out


def reduce_scatter_q8(a2a, y, out, cp, gs=128):
    """out [T/cp, H] = sum over the cp ranks of their y rows of this rank, through int8 + one all-to-all.
    a2a(recv, send) is an equal-split all-to-all of flat int8 tensors on the current stream."""
    t, h = y.shape
    send = quant_pack(y, gs)
    recv = torch.empty_like(send)
    a2a(recv.view(-1), send.view(-1))
    return unpack_sum(recv, cp, h, gs, out=out)


def install(cp4mod):
    """Wrap gfx942_cp4_moe._reduce_scatter (looked up at call time by its _run) when the switch is on."""
    if not ENABLED:
        return
    if not getattr(cp4mod, "ENABLED", False):
        logger.warning("[rsq] needs the CP-4 MoE body (..._CP_MOE_ACCUM or _RS_NCCL): int8 reduce-scatter off")
        return
    from sglang.srt.runtime_context import get_parallel

    orig = cp4mod._reduce_scatter

    def _reduce_scatter(y, out):
        p = get_parallel()
        cp = p.attn_cp_size
        comm = p.tp_group.pynccl_comm
        t, h = y.shape
        if (comm is None or p.tp_group.world_size != cp or t < MIN_ROWS or t % cp or h % max(GS, 1024)
                or y.dtype != torch.bfloat16 or not y.is_contiguous()):
            return orig(y, out)
        ref = None
        if _CHECK[0] > 0:
            _CHECK[0] -= 1
            ref = torch.empty_like(out)
            orig(y, ref)
        with comm.change_state(enable=True):
            reduce_scatter_q8(comm.all_to_all_single, y, out, cp, GS)
        if ref is not None:
            d = out.float() - ref.float()
            logger.warning("[rsq] check rows %d x %d cp %d: rel_l2 %.3e max|d|/max|ref| %.3e finite %s", t, h, cp,
                           (d.norm() / ref.float().norm().clamp_min(1e-30)).item(),
                           (d.abs().max() / ref.float().abs().max().clamp_min(1e-30)).item(),
                           bool(torch.isfinite(out).all()))

    cp4mod._reduce_scatter = _reduce_scatter
    logger.warning("[rsq] CP MoE reduce-scatter in int8 (group %d columns) from %d gathered rows, check %d",
                   GS, MIN_ROWS, _CHECK[0])
