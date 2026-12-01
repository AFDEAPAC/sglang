"""gfx942 FP8 wo_a as one batched GEMM (SGLANG_GFX942_FP8_WO_A_BMM=1, used by deepseek_v4.py's _gfx942_fp8_wo_a).

out[t, g, :] = (xq[t, g*K:(g+1)*K] @ wq[g].T) * xs[t] * ws[g]  for every group g in ONE Triton launch:
xq [T, G*K] fp8 with one scale per token (xs [T, 1]), wq [G, N, K] fp8 with per-output-channel scales ws [G, N],
out [T, G, N] bf16 (written in place, no transposes). M is not a constexpr, so a new row count does not recompile.
"""
import os

import torch
import triton
import triton.language as tl


@triton.jit
def _woa_bmm_kernel(
    a_ptr, b_ptr, c_ptr, as_ptr, bs_ptr,
    M, N, K,
    stride_ag, stride_am,
    stride_bg, stride_bn,
    stride_cg, stride_cm,
    stride_bsg,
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
    a_s = tl.load(as_ptr + offs_m)
    b_s = tl.load(bs_ptr + g * stride_bsg + offs_n)
    acc *= a_s[:, None] * b_s[None, :]

    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    c_ptrs = c_ptr + g * stride_cg + rm[:, None] * stride_cm + rn[None, :]
    tl.store(c_ptrs, acc.to(c_ptr.type.element_ty), mask=(rm[:, None] < M) & (rn[None, :] < N))


def _config_from_env():
    spec = os.environ.get("SGLANG_GFX942_FP8_WO_A_BMM_CFG", "")
    if not spec:
        return None
    bm, bn, bk, gm, nw, ns, wpe = (int(v) for v in spec.split(","))
    return dict(BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=bk, GROUP_M=gm, num_warps=nw, num_stages=ns, waves_per_eu=wpe)


_ENV_CFG = _config_from_env()
_CFG_T128 = dict(BLOCK_M=128, BLOCK_N=128, BLOCK_K=128, GROUP_M=4, num_warps=4, num_stages=2, waves_per_eu=0)
_CFG_T256 = dict(BLOCK_M=256, BLOCK_N=256, BLOCK_K=128, GROUP_M=1, num_warps=8, num_stages=2, waves_per_eu=0)
_CFG_T256_LARGE = dict(BLOCK_M=256, BLOCK_N=256, BLOCK_K=128, GROUP_M=4, num_warps=8, num_stages=2, waves_per_eu=2)
_CUS: dict = {}


def default_config(M: int, G: int, N: int, device=None) -> dict:
    """The tile with fewer wave rounds on this GPU (MI308X, N=1024, K=4096 measured): a 256x256 tile is one
    CTA per CU at ~103 us a round, a 128x128 tile two per CU at ~57 us a round."""
    if _ENV_CFG is not None:
        return _ENV_CFG
    cus = _CUS.get(device)
    if cus is None:
        cus = _CUS[device] = torch.cuda.get_device_properties(device).multi_processor_count
    t256 = triton.cdiv(triton.cdiv(M, 256) * triton.cdiv(N, 256) * G, cus) * 103
    t128 = triton.cdiv(triton.cdiv(M, 128) * triton.cdiv(N, 128) * G, 2 * cus) * 57
    if t128 < t256:
        return _CFG_T128
    return _CFG_T256_LARGE if M >= 3072 else _CFG_T256


def applies(tokens: int, groups: int) -> bool:
    """Where one batched launch beats the per-group hipBLASLt GEMMs (measured: always from 4 groups)."""
    return groups >= 4 or tokens <= (8192 if groups >= 2 else 6144)


def woa_fp8_bmm(xq, xs, wq, ws, out, config=None):
    """xq [T, G*K] fp8, xs [T, 1] fp32, wq [G, N, K] fp8 (contiguous), ws [G, N] fp32, out [T, G, N] bf16."""
    T = xq.shape[0]
    G, N, K = wq.shape
    assert xq.shape[1] == G * K and xq.stride(1) == 1 and wq.is_contiguous() and ws.is_contiguous()
    assert out.shape == (T, G, N) and out.stride(2) == 1 and xs.numel() == T
    cfg = dict(config or default_config(T, G, N, xq.device.index))
    assert K % cfg["BLOCK_K"] == 0
    grid = (G, triton.cdiv(T, cfg["BLOCK_M"]) * triton.cdiv(N, cfg["BLOCK_N"]))
    _woa_bmm_kernel[grid](
        xq, wq, out, xs, ws,
        T, N, K,
        K, xq.stride(0),
        wq.stride(0), wq.stride(1),
        out.stride(1), out.stride(0),
        ws.stride(0),
        **cfg,
    )
    return out
