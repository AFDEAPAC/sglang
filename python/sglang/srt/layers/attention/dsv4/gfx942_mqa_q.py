"""[s13q] The prefill indexer's per-(row, head) fp8 query quant of _fp8_mqa_logits_extend as one Triton launch (gfx942;
installed by patch_mqa_q.py as sglang/srt/layers/attention/dsv4/gfx942_mqa_q.py; SESSION 13 P4).

The torch arithmetic it replaces (low_ratio_backend_hip._fp8_mqa_logits_extend, fused_q=False), ~11 launches per chunk:
    qf = query.float(); s = (qf.abs().amax(-1) / 240).clamp(min=1e-12)
    q8 = (qf / s[..., None]).to(e4m3fnuz); w8 = weights.float() * s
Same operations in the same precision: exact max, the scalar divisor as torch applies it (a multiply by the fp32
reciprocal 1/240 = 0.0041666668f), IEEE division (div_rn) by the per-head scale, torch's clamp (NaN stays NaN), one fp32
multiply, fp32 -> e4m3fnuz with round-to-nearest-even. SGLANG_GFX942_FP8_MQA_EXACT_Q_CHECK=n byte-compares the first n
calls with the torch arithmetic (logged like FP8_MQA_CHECK).
"""

import logging
import os

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)
_CHECK = int(os.environ.get("SGLANG_GFX942_FP8_MQA_EXACT_Q_CHECK", "0"))
_state = {"checks": 0, "bad_calls": 0}


@triton.jit
def _q8_kernel(q_ptr, w_ptr, q8_ptr, w8_ptr, H, sq_r, sq_h, sw_r, D: tl.constexpr, BH: tl.constexpr):
    r = tl.program_id(0)
    h = tl.program_id(1) * BH + tl.arange(0, BH)
    d = tl.arange(0, D)
    hm = h < H
    x = tl.load(q_ptr + r * sq_r + h[:, None] * sq_h + d[None, :], mask=hm[:, None], other=0.0).to(tl.float32)
    amax = tl.max(tl.abs(x), axis=1)
    # torch divides by a CPU scalar as a multiply by its fp32 reciprocal: 1 / 240 -> 0.0041666668f
    s = amax * 0.004166666883975267
    s = tl.where(s < 1e-12, 1e-12, s)
    y = tl.math.div_rn(x, s[:, None])
    tl.store(q8_ptr + (r * H + h[:, None]) * D + d[None, :], y.to(q8_ptr.dtype.element_ty), mask=hm[:, None])
    w = tl.load(w_ptr + r * sw_r + h, mask=hm, other=0.0).to(tl.float32)
    tl.store(w8_ptr + r * H + h, w * s, mask=hm)


def applies(query, weights, q8, w8) -> bool:
    return (
        query.dim() == 3
        and query.stride(-1) == 1
        and weights.dim() == 2
        and weights.stride(-1) == 1
        and q8.is_contiguous()
        and w8.is_contiguous()
        and q8.dtype == torch.float8_e4m3fnuz
        and w8.dtype == torch.float32
        and query.shape[-1] in (64, 128, 256)
    )


def quant(query, weights, q8, w8) -> None:
    """q8 / w8 (contiguous [rows, heads, dim] e4m3fnuz / [rows, heads] fp32) of query [rows, heads, dim] and weights."""
    rows, heads, dim = query.shape
    if rows:
        bh = 16
        _q8_kernel[(rows, triton.cdiv(heads, bh))](
            query, weights, q8, w8, heads, query.stride(0), query.stride(1), weights.stride(0), D=dim, BH=bh,
            num_warps=4,
        )
    if _state["checks"] < _CHECK:
        _state["checks"] += 1
        qf = query.float()
        s = (qf.abs().amax(dim=-1) / 240.0).clamp(min=1e-12)
        ref = (qf / s[..., None]).to(q8.dtype)
        ref_w = weights.float() * s
        bad = int((ref.view(torch.uint8) != q8.view(torch.uint8)).sum().item())
        bad += int((ref_w != w8).sum().item())
        _state["bad_calls"] += int(bad > 0)
        k = _state["checks"]
        if bad or k <= 4 or k & (k - 1) == 0:
            logger.warning(
                "[s13q] check %d rows %d mismatched %d/%d calls_with_mismatch %d",
                k, rows, bad, q8.numel() + w8.numel(), _state["bad_calls"],
            )
