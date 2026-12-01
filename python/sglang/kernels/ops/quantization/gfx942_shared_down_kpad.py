"""gfx942 shared-expert down projection on the CK a8w8 bpreshuffle GEMM with K zero-padded.

At TP8 / TP4 the DSv4.1 shared expert's down_proj has K = 288 / 576. The compiled gfx942 bpreshuffle
instances need K <= 192 or K % 128 == 0, so that linear stays row-major and runs through
torch._scaled_mm. Zero K columns change neither the per-token activation scale nor any dot product:
the weight is padded to the next multiple of 128 and (16, 16)-preshuffled once, and the activation
quant writes straight into a K-padded buffer whose tail it zero-fills, so no extra launch is added.

Enabled by SGLANG_GFX942_SHARED_DOWN_KPAD=1 for rows >= SGLANG_GFX942_SHARED_DOWN_KPAD_MIN_M (512).
SGLANG_GFX942_SHARED_DOWN_KPAD_CHECK=<n> compares the first n calls of each process against the row-major
torch._scaled_mm path and logs the difference.
"""

from __future__ import annotations

import os
import sys
from typing import Tuple

import torch
import triton
import triton.language as tl

from sglang.kernels.ops.quantization.fp8_kernel import fp8_dtype, fp8_max

MIN_M = int(os.environ.get("SGLANG_GFX942_SHARED_DOWN_KPAD_MIN_M", "512"))
_check_budget = int(os.environ.get("SGLANG_GFX942_SHARED_DOWN_KPAD_CHECK", "0"))


def padded_k(k: int) -> int:
    return (k + 127) // 128 * 128


@triton.jit
def _silu_and_mul_clamp_quant_kpad_kernel(
    x_ptr,
    q_ptr,
    s_ptr,
    inter_size,
    k_pad,
    stride_xm,
    limit,
    eps,
    bit8_min,
    bit8_max,
    BLOCK_I: tl.constexpr,
):
    # _silu_and_mul_clamp_quant_kernel with a k_pad-wide output row; lanes past inter_size load
    # zeros, so they quantize to +0 and form the padding
    pid_m = tl.program_id(0)
    offs = tl.arange(0, BLOCK_I)
    mask = offs < inter_size
    g = tl.load(x_ptr + pid_m * stride_xm + offs, mask=mask, other=0.0).to(tl.float32)
    u = tl.load(x_ptr + pid_m * stride_xm + inter_size + offs, mask=mask, other=0.0).to(
        tl.float32
    )
    g = tl.minimum(g, limit)
    u = tl.minimum(tl.maximum(u, -limit), limit)
    y = g / (1.0 + tl.exp(-g)) * u
    y = y.to(tl.bfloat16).to(tl.float32)
    _absmax = tl.maximum(tl.max(tl.abs(y)), eps)
    y_s = _absmax / bit8_max
    y_s_inv = 1.0 / y_s
    y_q = tl.clamp(y * y_s_inv, bit8_min, bit8_max).to(q_ptr.dtype.element_ty)
    tl.store(q_ptr + pid_m * k_pad + offs, y_q, mask=offs < k_pad)
    tl.store(s_ptr + pid_m, y_s)


def silu_and_mul_clamp_quant_kpad(
    gate_up: torch.Tensor, swiglu_limit: float, k_pad: int, eps: float = 1e-10
) -> Tuple[torch.Tensor, torch.Tensor]:
    """gate_up [M, 2 * I] -> (fp8 [M, k_pad] with zero columns from I on, fp32 scale [M, 1]); the
    first I columns and the scale are bitwise silu_and_mul_clamp_per_token_quant_fp8's."""
    M, N = gate_up.shape
    q = torch.empty((M, k_pad), device=gate_up.device, dtype=fp8_dtype)
    s = torch.empty((M, 1), device=gate_up.device, dtype=torch.float32)
    if M:
        _silu_and_mul_clamp_quant_kpad_kernel[(M,)](
            gate_up, q, s, N // 2, k_pad, gate_up.stride(0), float(swiglu_limit), eps,
            bit8_min=-fp8_max, bit8_max=fp8_max,
            BLOCK_I=triton.next_power_of_2(k_pad),
            num_warps=4,
        )
    return q, s


def pad_and_shuffle_weight(w: torch.Tensor) -> torch.Tensor:
    """Row-major fp8 [N, K] -> [N, padded_k(K)] zero-padded, (16, 16)-preshuffled."""
    from aiter.ops.shuffle import shuffle_weight

    n, k = w.shape
    wp = torch.zeros((n, padded_k(k)), dtype=w.dtype, device=w.device)
    wp[:, :k] = w
    return shuffle_weight(wp, (16, 16))


def applies(down_proj, gate_up: torch.Tensor) -> bool:
    """down_proj is a row-major (K, N) fp8 rowwise linear that skips its own reduction, with a K
    no compiled instance takes, and the batch is large enough to pay for the padding."""
    if gate_up.shape[0] < MIN_M:
        return False
    ok = getattr(down_proj, "_gfx942_kpad_ok", None)
    if ok is None:
        w = down_proj.weight
        k, n = w.shape
        ok = bool(
            w.dtype == fp8_dtype
            and w.stride(0) == 1
            and n % 64 == 0
            and k > 192
            and k % 128 != 0
            and padded_k(k) <= 1024
            and gate_up.shape[1] == 2 * k
            and not down_proj.reduce_results
            and not getattr(down_proj, "use_decode_attn_tp", False)
            and getattr(down_proj, "bias", None) is None
        )
        down_proj._gfx942_kpad_ok = ok
    return ok


def down(mlp, gate_up: torch.Tensor) -> torch.Tensor:
    import aiter

    lin = mlp.down_proj
    wp = getattr(lin, "_gfx942_kpad_weight", None)
    if wp is None:
        # lin.weight is the transpose of the row-major [N, K] checkpoint weight
        wp = lin._gfx942_kpad_weight = pad_and_shuffle_weight(lin.weight.t())
    q, s = silu_and_mul_clamp_quant_kpad(gate_up, float(mlp.swiglu_limit), wp.shape[1])
    out = aiter.gemm_a8w8_bpreshuffle(q, wp, s, lin.weight_scale, None, torch.bfloat16)
    global _check_budget
    if _check_budget > 0:
        _check_budget -= 1
        _check(mlp, gate_up, out)
    return out


def _check(mlp, gate_up: torch.Tensor, out: torch.Tensor) -> None:
    from sglang.kernels.ops.quantization.gfx942_decode_fuse import (
        silu_and_mul_clamp_per_token_quant_fp8,
    )

    lin = mlp.down_proj
    q, s = silu_and_mul_clamp_per_token_quant_fp8(gate_up, float(mlp.swiglu_limit))
    ref = torch._scaled_mm(
        q, lin.weight, out_dtype=torch.bfloat16, scale_a=s, scale_b=lin.weight_scale.t()
    )
    d = out.float() - ref.float()
    print(
        f"[gfx942 kpad check] dev={out.device.index} M={gate_up.shape[0]} K={lin.weight.shape[0]}"
        f"->{lin._gfx942_kpad_weight.shape[1]} max|d|={d.abs().max().item():.4g} "
        f"rel={(d.norm() / ref.float().norm().clamp(min=1e-30)).item():.3e} "
        f"bitexact={(out.view(torch.int16) == ref.view(torch.int16)).float().mean().item():.5f} "
        f"max|ref|={ref.abs().max().item():.4g} finite={bool(torch.isfinite(out).all().item())}",
        file=sys.stderr,
        flush=True,
    )
