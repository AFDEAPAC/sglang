"""[cp3] gfx942 FP8 wo_a with one activation scale per token AND group (SGLANG_GFX942_FP8_WO_A_GROUP_SCALE=1; installed
by patch_cp3.py as sglang/srt/layers/quantization/gfx942_woa_gs.py, called from deepseek_v4.py's _gfx942_fp8_wo_a).

The stock FP8 wo_a quantizes each token's wo_a input with ONE scale over all local groups: 2 groups at TP4, 1 at TP8,
but all 8 under prefill CP (attention TP 1), so CP rounds small groups 4-8x coarser than TP. Here every (token, group)
block gets its own per-token scale (the same aiter per_token_quant_hip, on [T * G, K] rows) and the GEMM takes the
[T, G] scales: the batched Triton kernel of gfx942_woa_bmm.py with a strided scale load (FP8_WO_A_BMM stack present),
else one hipBLASLt rowwise GEMM per group as before.
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _woa_bmm_gs_kernel(
    a_ptr, b_ptr, c_ptr, as_ptr, bs_ptr,
    M, N, K,
    stride_ag, stride_am,
    stride_bg, stride_bn,
    stride_cg, stride_cm,
    stride_bsg, stride_asm,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr, GROUP_M: tl.constexpr,
):
    g = tl.program_id(axis=0).to(tl.int64)
    pid = tl.program_id(axis=1)
    num_pid_m = tl.cdiv(M, BLOCK_M)
    num_pid_n = tl.cdiv(N, BLOCK_N)
    num_in_group = GROUP_M * num_pid_n
    first_m = (pid // num_in_group) * GROUP_M
    size_m = min(num_pid_m - first_m, GROUP_M)
    pid_m = first_m + (pid % size_m)
    pid_n = (pid % num_in_group) // size_m

    offs_m = (pid_m * BLOCK_M + tl.arange(0, BLOCK_M)) % M
    offs_n = (pid_n * BLOCK_N + tl.arange(0, BLOCK_N)) % N
    offs_k = tl.arange(0, BLOCK_K)
    a_ptrs = a_ptr + g * stride_ag + offs_m[:, None] * stride_am + offs_k[None, :]
    b_ptrs = b_ptr + g * stride_bg + offs_k[:, None] + offs_n[None, :] * stride_bn
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for _ in range(0, K, BLOCK_K):
        a = tl.load(a_ptrs)
        b = tl.load(b_ptrs)
        acc += tl.dot(a, b)
        a_ptrs += BLOCK_K
        b_ptrs += BLOCK_K
    a_s = tl.load(as_ptr + offs_m * stride_asm + g)
    b_s = tl.load(bs_ptr + g * stride_bsg + offs_n)
    acc *= a_s[:, None] * b_s[None, :]

    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    c_ptrs = c_ptr + g * stride_cg + rm[:, None] * stride_cm + rn[None, :]
    tl.store(c_ptrs, acc.to(c_ptr.type.element_ty), mask=(rm[:, None] < M) & (rn[None, :] < N))


def fp8_wo_a_group_scaled(attn, o: torch.Tensor, packs) -> torch.Tensor:
    """o [T, G, K] bf16 -> [T, G, rank] with per-(token, group) fp8 activation scales."""
    import aiter

    tokens, groups, dim = o.shape
    rank = attn.o_lora_rank
    xq, xs = aiter.per_token_quant_hip(o.reshape(tokens * groups, dim), quant_dtype=aiter.dtypes.fp8)
    xq = xq.view(tokens, groups * dim)
    xs = xs.view(tokens, groups)
    out = torch.empty((tokens, groups, rank), dtype=o.dtype, device=o.device)
    stack = getattr(attn, "_gfx942_wo_a_fp8_stack", None)
    if stack is not None:
        from sglang.srt.layers.quantization import gfx942_woa_bmm

        if gfx942_woa_bmm.applies(tokens, groups):
            wq, ws = stack
            G, N, K = wq.shape
            cfg = dict(gfx942_woa_bmm.default_config(tokens, G, N, xq.device.index))
            assert K % cfg["BLOCK_K"] == 0 and xs.is_contiguous()
            grid = (G, triton.cdiv(tokens, cfg["BLOCK_M"]) * triton.cdiv(N, cfg["BLOCK_N"]))
            _woa_bmm_gs_kernel[grid](
                xq, wq, out, xs, ws,
                tokens, N, K,
                K, xq.stride(0),
                wq.stride(0), wq.stride(1),
                out.stride(1), out.stride(0),
                ws.stride(0), xs.stride(0),
                **cfg,
            )
            return out
    for g, (wq, ws) in enumerate(packs):
        torch._scaled_mm(
            xq[:, g * dim : (g + 1) * dim], wq.t(), scale_a=xs[:, g : g + 1].contiguous(), scale_b=ws,
            out_dtype=o.dtype, out=out[:, g, :],
        )
    return out
