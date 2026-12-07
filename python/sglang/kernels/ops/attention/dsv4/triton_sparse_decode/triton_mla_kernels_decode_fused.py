import os
"""
Fused Gather+Dequant+Attention Kernel for DSV4 (d_qk=512)

This module implements a fused kernel that combines:
1. Gather: Load KV from sparse indices
2. Dequant: FP8 to BF16 dequantization
3. Attention: Compute attention scores and output

Supports:
- DSV4 (d_qk=512): 7 tiles of 64, uint8 scales
- All configs: with/without topk_length, with/without attn_sink
"""

import ctypes
import logging
import subprocess
import tempfile
from typing import Optional, Tuple

import torch
import triton
import triton.language as tl

from sglang.srt.utils.common import is_gfx942_supported
from sglang.srt.environ import envs

logger = logging.getLogger(__name__)

# gfx942/MI300/MI325 stores e4m3fnuz (bias 8);
# gfx950/MI350 and CUDA store OCP e4m3fn (bias 7).
_KV_FP8_TY = tl.float8e4b8 if is_gfx942_supported() else tl.float8e4nv


def _bucket_total_tokens(total_tokens: int) -> int:
    """Round total_tokens up to the nearest power of 2 for autotune key stability."""
    if total_tokens <= 0:
        return 1
    n = 1
    while n < total_tokens:
        n <<= 1
    return n


# ============================================================================
# Constants for DSV4 layout
# ============================================================================
DSV4_D_QK = 512
DSV4_D_NOPE = 448
DSV4_D_ROPE = 64
DSV4_D_V = 512
DSV4_TILE_SIZE = 64

# ============================================================================
# Dispatch thresholds for split-K decision
# ============================================================================
# Dual-scope topk threshold.
# Split-K is more beneficial for larger topk due to more work per token.
DUAL_SCOPE_SPLITK_TOPK_THRESHOLD = 2048

# Token thresholds for split-K vs no-splitk decision:
# - Below these thresholds, split-K provides better GPU utilization.
# - Above these thresholds, the combine kernel overhead dominates.
NOSPLITK_TOKEN_THRESHOLD_LOW_TOPK = (
    64  # For total_topk < DUAL_SCOPE_SPLITK_TOPK_THRESHOLD
)

# With h_q <= 16 (DeepSeek-V4.1 at TP4) the non-split grid is one program per
# token, so the topk axis is the only parallelism a batch of a few tokens has;
# measured on gfx942 at topk 512 + 128. Ported from the ali-private 20261030
# image, env-var names included.
SMALL_HEAD_DECODE_SPLITK = envs.SGLANG_DSV41_TRITON_ATTN_SPLITK.get()
SMALL_HEAD_PREFILL_SPLITK = (
    envs.SGLANG_DSV41_TRITON_ATTN_PREFILL_SPLITK.get()
)

# Small batch threshold: below this, split-K=4/8 for parallelism
SMALL_BATCH_TOKEN_THRESHOLD = 8

# Round-3 gfx942 small-head options, all default off. SPLITK_N: decode split counts by batch size, "split:max_tokens"
# tiers such as "20:4,10:8" (20 splits of 640 = one BLOCK_N 32 step each, cut on the 128 / 512 scope boundary); a
# bare count applies up to SPLITK_N_MAX_TOKENS tokens.
def _parse_splitk_tiers(spec: str, default_max_tokens: int):
    tiers = []
    for item in filter(None, (s.strip() for s in spec.split(","))):
        split, _, max_tokens = item.partition(":")
        tiers.append((int(max_tokens) if max_tokens else default_max_tokens, int(split)))
    return sorted(tiers)


SMALL_HEAD_DECODE_SPLITK_N_TIERS = _parse_splitk_tiers(
    envs.SGLANG_DSV41_TRITON_ATTN_SPLITK_N.get(),
    int(os.environ.get("SGLANG_DSV41_TRITON_ATTN_SPLITK_N_MAX_TOKENS", "8")),
)
# PAR_COMBINE: decode combine over (token, head block, 64-wide d block) programs, any split count
PAR_COMBINE = envs.SGLANG_DSV41_TRITON_ATTN_PAR_COMBINE.get()
PAR_COMBINE_BLOCK_H = int(os.environ.get("SGLANG_DSV41_TRITON_ATTN_PAR_COMBINE_BLOCK_H", "4"))
PAR_COMBINE_WARPS = int(os.environ.get("SGLANG_DSV41_TRITON_ATTN_PAR_COMBINE_WARPS", "1"))
# SINGLE_SPLITK: split-K 4 for the single-scope (SWA only) kernel at small batches
SINGLE_SCOPE_SPLITK = envs.SGLANG_DSV41_TRITON_ATTN_SINGLE_SPLITK.get()
# LEAN: 8-byte scale load, 16-bit rope load and truncating fp8 * 2^k -> bf16 (exact for normal results);
# PREFILL_LEAN applies it to the prefill split-K launch only, where its VGPR use pairs with the EXTRA_CFGS
# (BLOCK_N 32 / 1 warp, BLOCK_N 16 / 2 warps) that keep more programs resident
_LEAN_KV = tl.constexpr(os.environ.get("SGLANG_DSV41_TRITON_ATTN_LEAN", "0") == "1")
PREFILL_LEAN = envs.SGLANG_DSV41_TRITON_ATTN_PREFILL_LEAN.get()
_SPLITK_EXTRA_CONFIGS = (
    [
        triton.Config({"BLOCK_H": 16, "BLOCK_N": 32}, num_warps=1, num_stages=1),
        triton.Config({"BLOCK_H": 16, "BLOCK_N": 16}, num_warps=2, num_stages=1),
    ]
    if envs.SGLANG_DSV41_TRITON_ATTN_EXTRA_CFGS.get()
    else []
)
_SPLITK_EXTRA_KEYS = {(32, 1), (16, 2)}


def _prune_splitk_configs(configs, named_args, **kwargs):
    """The EXTRA_CFGS shapes are for prefill; decode buckets keep the original list."""
    if named_args.get("total_tokens_bucket", 0) > 256:
        return configs
    return [
        c for c in configs if (c.kwargs.get("BLOCK_N"), c.num_warps) not in _SPLITK_EXTRA_KEYS
    ]

# Topk threshold for split-K value selection within the split-K path
SPLITK_HIGH_TOPK_THRESHOLD = 512

# ============================================================================
# Shared split-K decision logic for dual-scope kernels
# ============================================================================


def _decide_splitk_dual_scope(total_tokens: int, h_q: int, total_topk: int) -> int:
    """Decide the split_k value for dual-scope attention.

    Returns:
        split_k value (0 means no split-K, use non-splitk kernel).
    """
    if h_q <= 16 and total_topk >= 256:
        if total_tokens <= 256 and SMALL_HEAD_DECODE_SPLITK:
            for max_tokens, split in SMALL_HEAD_DECODE_SPLITK_N_TIERS:
                if total_tokens <= max_tokens:
                    return split
            return 8 if total_tokens <= 16 else 4
        if total_tokens > 256 and SMALL_HEAD_PREFILL_SPLITK:
            return 2
    # Conditions under which split-K is beneficial:
    use_splitk_for_small_bs = total_tokens <= SMALL_BATCH_TOKEN_THRESHOLD and (
        h_q >= 128 or total_topk >= 1024
    )
    use_splitk_for_h64_large_topk = (
        h_q <= 64
        and total_topk >= 1024
        and total_tokens > SMALL_BATCH_TOKEN_THRESHOLD
        and total_tokens <= 128
    )
    use_splitk_for_large_topk = (
        total_tokens > NOSPLITK_TOKEN_THRESHOLD_LOW_TOPK
        and total_topk >= DUAL_SCOPE_SPLITK_TOPK_THRESHOLD
    )
    # For large h_q, the non-splitk grid has very few blocks
    # in the H dimension, leading to low GPU utilization.
    use_splitk_for_large_hq = (
        h_q > 64 and total_tokens > SMALL_BATCH_TOKEN_THRESHOLD and total_topk >= 256
    )

    if not (
        use_splitk_for_small_bs
        or use_splitk_for_h64_large_topk
        or use_splitk_for_large_topk
        or use_splitk_for_large_hq
    ):
        return 0  # No split-K

    # Select split_k value based on workload characteristics.
    # Higher topk benefits from more splits; lower topk needs fewer to
    # avoid combine overhead.
    if total_tokens <= SMALL_BATCH_TOKEN_THRESHOLD:
        if total_topk >= SPLITK_HIGH_TOPK_THRESHOLD and total_tokens <= 4:
            return 8
        return 4
    elif use_splitk_for_large_hq:
        if total_topk >= SPLITK_HIGH_TOPK_THRESHOLD:
            return 4
        return 2
    elif use_splitk_for_h64_large_topk:
        return 2
    else:
        return _select_split_k(total_topk, h_q, total_tokens)


DSV4_NUM_TILES = 7
DSV4_BYTES_PER_TOKEN_DATA = 576  # 448 nope + 128 rope
DSV4_BYTES_PER_TOKEN_SCALE = 8  # 7 scales + 1 padding

# ============================================================================
# Helper: Process KV block and compute QK scores + accumulator update
# This is the core computation shared by both single and dual scope kernels
# ============================================================================


@triton.jit
def _fp8_pow2_to_bf16(nope_uint8, scale_f32):
    """fp8 * 2^k is exact in bf16 for normal results, so dropping the low 16 bits of the f32 product equals RNE."""
    x = nope_uint8.to(_KV_FP8_TY, bitcast=True).to(tl.float32) * scale_f32[:, None]
    return (x.to(tl.uint32, bitcast=True) >> 16).to(tl.uint16).to(tl.bfloat16, bitcast=True)


@triton.jit
def _process_kv_block_aggressive(
    # KV cache parameters
    kv_block_base,
    nope_rope_offset,
    scale_base_offset,
    valid,
    valid_2d,
    # Query tiles
    q_0,
    q_1,
    q_2,
    q_3,
    q_4,
    q_5,
    q_6,
    q_7,
    # Accumulators (passed by reference via return)
    acc_0,
    acc_1,
    acc_2,
    acc_3,
    acc_4,
    acc_5,
    acc_6,
    acc_7,
    # Softmax state
    m_i,
    l_i,
    # Other parameters
    offs_tile,
    sm_scale,
    # Constants
    TILE_SIZE: tl.constexpr,
    D_NOPE: tl.constexpr,
    LOG2E: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_N: tl.constexpr,
    LEAN: tl.constexpr = False,
):
    """
    Process one block of KV tokens with batch loading.
    Key optimization: Load all KV tiles first, then process them.
    """
    NEG_INF = float("-inf")

    if _LEAN_KV or LEAN:
        scale_ptrs32 = (kv_block_base + scale_base_offset).to(tl.pointer_type(tl.uint32))
        sc_lo = tl.load(scale_ptrs32, mask=valid, other=0x7F7F7F7F)
        sc_hi = tl.load(scale_ptrs32 + 1, mask=valid, other=0x7F7F7F7F)
        tile_base = kv_block_base[:, None] + nope_rope_offset[:, None]
        nope_uint8_0 = tl.load(tile_base + offs_tile[None, :], mask=valid_2d, other=0)
        nope_uint8_1 = tl.load(tile_base + TILE_SIZE + offs_tile[None, :], mask=valid_2d, other=0)
        nope_uint8_2 = tl.load(tile_base + 2 * TILE_SIZE + offs_tile[None, :], mask=valid_2d, other=0)
        nope_uint8_3 = tl.load(tile_base + 3 * TILE_SIZE + offs_tile[None, :], mask=valid_2d, other=0)
        nope_uint8_4 = tl.load(tile_base + 4 * TILE_SIZE + offs_tile[None, :], mask=valid_2d, other=0)
        nope_uint8_5 = tl.load(tile_base + 5 * TILE_SIZE + offs_tile[None, :], mask=valid_2d, other=0)
        nope_uint8_6 = tl.load(tile_base + 6 * TILE_SIZE + offs_tile[None, :], mask=valid_2d, other=0)
        rope_ptrs16 = (tile_base + D_NOPE).to(tl.pointer_type(tl.uint16)) + offs_tile[None, :]
        kv_7 = tl.load(rope_ptrs16, mask=valid_2d, other=0).to(tl.bfloat16, bitcast=True)

        scale_0 = tl.math.exp2((sc_lo & 0xFF).to(tl.float32) - 127.0)
        scale_1 = tl.math.exp2(((sc_lo >> 8) & 0xFF).to(tl.float32) - 127.0)
        scale_2 = tl.math.exp2(((sc_lo >> 16) & 0xFF).to(tl.float32) - 127.0)
        scale_3 = tl.math.exp2(((sc_lo >> 24) & 0xFF).to(tl.float32) - 127.0)
        scale_4 = tl.math.exp2((sc_hi & 0xFF).to(tl.float32) - 127.0)
        scale_5 = tl.math.exp2(((sc_hi >> 8) & 0xFF).to(tl.float32) - 127.0)
        scale_6 = tl.math.exp2(((sc_hi >> 16) & 0xFF).to(tl.float32) - 127.0)

        # masked rows load zero bytes and a unit scale, so kv is already zero there
        qk = tl.zeros([BLOCK_H, BLOCK_N], dtype=tl.float32)
        kv_0 = _fp8_pow2_to_bf16(nope_uint8_0, scale_0)
        qk += tl.dot(q_0, tl.trans(kv_0)).to(tl.float32)
        kv_1 = _fp8_pow2_to_bf16(nope_uint8_1, scale_1)
        qk += tl.dot(q_1, tl.trans(kv_1)).to(tl.float32)
        kv_2 = _fp8_pow2_to_bf16(nope_uint8_2, scale_2)
        qk += tl.dot(q_2, tl.trans(kv_2)).to(tl.float32)
        kv_3 = _fp8_pow2_to_bf16(nope_uint8_3, scale_3)
        qk += tl.dot(q_3, tl.trans(kv_3)).to(tl.float32)
        kv_4 = _fp8_pow2_to_bf16(nope_uint8_4, scale_4)
        qk += tl.dot(q_4, tl.trans(kv_4)).to(tl.float32)
        kv_5 = _fp8_pow2_to_bf16(nope_uint8_5, scale_5)
        qk += tl.dot(q_5, tl.trans(kv_5)).to(tl.float32)
        kv_6 = _fp8_pow2_to_bf16(nope_uint8_6, scale_6)
        qk += tl.dot(q_6, tl.trans(kv_6)).to(tl.float32)
        qk += tl.dot(q_7, tl.trans(kv_7)).to(tl.float32)
    else:
        scale_ptrs = kv_block_base + scale_base_offset
        scale_uint8_0 = tl.load(scale_ptrs, mask=valid, other=127).to(tl.uint8)
        scale_uint8_1 = tl.load(scale_ptrs + 1, mask=valid, other=127).to(tl.uint8)
        scale_uint8_2 = tl.load(scale_ptrs + 2, mask=valid, other=127).to(tl.uint8)
        scale_uint8_3 = tl.load(scale_ptrs + 3, mask=valid, other=127).to(tl.uint8)
        scale_uint8_4 = tl.load(scale_ptrs + 4, mask=valid, other=127).to(tl.uint8)
        scale_uint8_5 = tl.load(scale_ptrs + 5, mask=valid, other=127).to(tl.uint8)
        scale_uint8_6 = tl.load(scale_ptrs + 6, mask=valid, other=127).to(tl.uint8)

        tile_base = kv_block_base[:, None] + nope_rope_offset[:, None]

        # Batch load all tiles
        nope_uint8_0 = tl.load(tile_base + offs_tile[None, :], mask=valid_2d, other=0)
        nope_uint8_1 = tl.load(
            tile_base + TILE_SIZE + offs_tile[None, :], mask=valid_2d, other=0
        )
        nope_uint8_2 = tl.load(
            tile_base + 2 * TILE_SIZE + offs_tile[None, :], mask=valid_2d, other=0
        )
        nope_uint8_3 = tl.load(
            tile_base + 3 * TILE_SIZE + offs_tile[None, :], mask=valid_2d, other=0
        )
        nope_uint8_4 = tl.load(
            tile_base + 4 * TILE_SIZE + offs_tile[None, :], mask=valid_2d, other=0
        )
        nope_uint8_5 = tl.load(
            tile_base + 5 * TILE_SIZE + offs_tile[None, :], mask=valid_2d, other=0
        )
        nope_uint8_6 = tl.load(
            tile_base + 6 * TILE_SIZE + offs_tile[None, :], mask=valid_2d, other=0
        )
        rope_ptrs = tile_base + D_NOPE + offs_tile[None, :] * 2
        rope_lo = tl.load(rope_ptrs, mask=valid_2d, other=0).to(tl.uint16)
        rope_hi = tl.load(rope_ptrs + 1, mask=valid_2d, other=0).to(tl.uint16)

        scale_bf16_0 = tl.math.exp2(scale_uint8_0.to(tl.float32) - 127.0).to(tl.bfloat16)
        scale_bf16_1 = tl.math.exp2(scale_uint8_1.to(tl.float32) - 127.0).to(tl.bfloat16)
        scale_bf16_2 = tl.math.exp2(scale_uint8_2.to(tl.float32) - 127.0).to(tl.bfloat16)
        scale_bf16_3 = tl.math.exp2(scale_uint8_3.to(tl.float32) - 127.0).to(tl.bfloat16)
        scale_bf16_4 = tl.math.exp2(scale_uint8_4.to(tl.float32) - 127.0).to(tl.bfloat16)
        scale_bf16_5 = tl.math.exp2(scale_uint8_5.to(tl.float32) - 127.0).to(tl.bfloat16)
        scale_bf16_6 = tl.math.exp2(scale_uint8_6.to(tl.float32) - 127.0).to(tl.bfloat16)

        qk = tl.zeros([BLOCK_H, BLOCK_N], dtype=tl.float32)

        nope_fp8_0 = nope_uint8_0.to(_KV_FP8_TY, bitcast=True)
        kv_0 = (nope_fp8_0.to(tl.bfloat16) * scale_bf16_0[:, None]).to(tl.bfloat16)
        kv_0 = tl.where(valid_2d, kv_0, 0.0)
        qk += tl.dot(q_0, tl.trans(kv_0)).to(tl.float32)

        nope_fp8_1 = nope_uint8_1.to(_KV_FP8_TY, bitcast=True)
        kv_1 = (nope_fp8_1.to(tl.bfloat16) * scale_bf16_1[:, None]).to(tl.bfloat16)
        kv_1 = tl.where(valid_2d, kv_1, 0.0)
        qk += tl.dot(q_1, tl.trans(kv_1)).to(tl.float32)

        nope_fp8_2 = nope_uint8_2.to(_KV_FP8_TY, bitcast=True)
        kv_2 = (nope_fp8_2.to(tl.bfloat16) * scale_bf16_2[:, None]).to(tl.bfloat16)
        kv_2 = tl.where(valid_2d, kv_2, 0.0)
        qk += tl.dot(q_2, tl.trans(kv_2)).to(tl.float32)

        nope_fp8_3 = nope_uint8_3.to(_KV_FP8_TY, bitcast=True)
        kv_3 = (nope_fp8_3.to(tl.bfloat16) * scale_bf16_3[:, None]).to(tl.bfloat16)
        kv_3 = tl.where(valid_2d, kv_3, 0.0)
        qk += tl.dot(q_3, tl.trans(kv_3)).to(tl.float32)

        nope_fp8_4 = nope_uint8_4.to(_KV_FP8_TY, bitcast=True)
        kv_4 = (nope_fp8_4.to(tl.bfloat16) * scale_bf16_4[:, None]).to(tl.bfloat16)
        kv_4 = tl.where(valid_2d, kv_4, 0.0)
        qk += tl.dot(q_4, tl.trans(kv_4)).to(tl.float32)

        nope_fp8_5 = nope_uint8_5.to(_KV_FP8_TY, bitcast=True)
        kv_5 = (nope_fp8_5.to(tl.bfloat16) * scale_bf16_5[:, None]).to(tl.bfloat16)
        kv_5 = tl.where(valid_2d, kv_5, 0.0)
        qk += tl.dot(q_5, tl.trans(kv_5)).to(tl.float32)

        nope_fp8_6 = nope_uint8_6.to(_KV_FP8_TY, bitcast=True)
        kv_6 = (nope_fp8_6.to(tl.bfloat16) * scale_bf16_6[:, None]).to(tl.bfloat16)
        kv_6 = tl.where(valid_2d, kv_6, 0.0)
        qk += tl.dot(q_6, tl.trans(kv_6)).to(tl.float32)

        kv_7 = (rope_lo | (rope_hi << 8)).to(tl.bfloat16, bitcast=True)
        kv_7 = tl.where(valid_2d, kv_7, 0.0)
        qk += tl.dot(q_7, tl.trans(kv_7)).to(tl.float32)

    qk = qk * sm_scale
    qk = tl.where(valid[None, :], qk, NEG_INF)

    m_ij = tl.max(qk, axis=1)
    m_new = tl.maximum(m_i, m_ij)
    alpha = tl.where(m_i == NEG_INF, 0.0, tl.math.exp2((m_i - m_new) * LOG2E))
    p = tl.where(qk == NEG_INF, 0.0, tl.math.exp2((qk - m_new[:, None]) * LOG2E))
    l_new = alpha * l_i + tl.sum(p, axis=1)
    p_bf16 = p.to(tl.bfloat16)

    acc_0 = acc_0 * alpha[:, None] + tl.dot(p_bf16, kv_0).to(tl.float32)
    acc_1 = acc_1 * alpha[:, None] + tl.dot(p_bf16, kv_1).to(tl.float32)
    acc_2 = acc_2 * alpha[:, None] + tl.dot(p_bf16, kv_2).to(tl.float32)
    acc_3 = acc_3 * alpha[:, None] + tl.dot(p_bf16, kv_3).to(tl.float32)
    acc_4 = acc_4 * alpha[:, None] + tl.dot(p_bf16, kv_4).to(tl.float32)
    acc_5 = acc_5 * alpha[:, None] + tl.dot(p_bf16, kv_5).to(tl.float32)
    acc_6 = acc_6 * alpha[:, None] + tl.dot(p_bf16, kv_6).to(tl.float32)
    acc_7 = acc_7 * alpha[:, None] + tl.dot(p_bf16, kv_7).to(tl.float32)

    return acc_0, acc_1, acc_2, acc_3, acc_4, acc_5, acc_6, acc_7, m_new, l_new


# ============================================================================
# DSV4 Fused Gather+Dequant+Attention Kernel (Single Scope)
# ============================================================================


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_H": 16, "BLOCK_N": 32}, num_warps=4, num_stages=1),
        triton.Config({"BLOCK_H": 16, "BLOCK_N": 64}, num_warps=4, num_stages=1),
        triton.Config({"BLOCK_H": 16, "BLOCK_N": 128}, num_warps=4, num_stages=1),
        triton.Config({"BLOCK_H": 64, "BLOCK_N": 32}, num_warps=4, num_stages=1),
        triton.Config({"BLOCK_H": 64, "BLOCK_N": 64}, num_warps=4, num_stages=1),
        triton.Config({"BLOCK_H": 64, "BLOCK_N": 128}, num_warps=4, num_stages=1),
        triton.Config({"BLOCK_H": 128, "BLOCK_N": 64}, num_warps=4, num_stages=1),
        triton.Config({"BLOCK_H": 128, "BLOCK_N": 128}, num_warps=4, num_stages=1),
        triton.Config({"BLOCK_H": 64, "BLOCK_N": 64}, num_warps=8, num_stages=1),
        triton.Config({"BLOCK_H": 128, "BLOCK_N": 64}, num_warps=8, num_stages=1),
    ],
    key=["total_tokens_bucket", "h_q", "topk"],
)
@triton.jit
def _fused_gather_attn_dsv4_kernel(
    Q,
    KV_Cache,
    Indices,
    TopkLength,
    AttnSink,
    Output,
    LSE,
    sm_scale,
    total_tokens,
    total_tokens_bucket,
    h_q,
    topk,
    num_blocks,
    block_size,
    s_q,
    stride_q_t,
    stride_q_h,
    stride_q_d,
    stride_kv_block,
    stride_idx_t,
    stride_idx_k,
    stride_o_t,
    stride_o_h,
    stride_o_d,
    stride_lse_t,
    stride_lse_h,
    HAS_TOPK_LENGTH: tl.constexpr,
    HAS_ATTN_SINK: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Fused gather+dequant+attention kernel for DSV4."""
    LOG2E: tl.constexpr = 1.4426950408889634
    D_NOPE: tl.constexpr = 448
    D_ROPE: tl.constexpr = 64
    TILE_SIZE: tl.constexpr = 64
    BYTES_PER_TOKEN_DATA: tl.constexpr = 576
    BYTES_PER_TOKEN_SCALE: tl.constexpr = 8

    # OPTIMIZED: Swapped grid - pid_h first for better cache locality
    pid_h = tl.program_id(0)
    pid_t = tl.program_id(1)
    pid_t_64 = pid_t.to(tl.int64)

    NEG_INF = float("-inf")

    offs_h = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    mask_h = offs_h < h_q

    m_i = tl.full([BLOCK_H], NEG_INF, dtype=tl.float32)
    l_i = tl.zeros([BLOCK_H], dtype=tl.float32)

    acc_0 = tl.zeros([BLOCK_H, TILE_SIZE], dtype=tl.float32)
    acc_1 = tl.zeros([BLOCK_H, TILE_SIZE], dtype=tl.float32)
    acc_2 = tl.zeros([BLOCK_H, TILE_SIZE], dtype=tl.float32)
    acc_3 = tl.zeros([BLOCK_H, TILE_SIZE], dtype=tl.float32)
    acc_4 = tl.zeros([BLOCK_H, TILE_SIZE], dtype=tl.float32)
    acc_5 = tl.zeros([BLOCK_H, TILE_SIZE], dtype=tl.float32)
    acc_6 = tl.zeros([BLOCK_H, TILE_SIZE], dtype=tl.float32)
    acc_7 = tl.zeros([BLOCK_H, TILE_SIZE], dtype=tl.float32)

    stride_q_t_64 = tl.cast(stride_q_t, tl.int64)
    q_base = Q + pid_t_64 * stride_q_t_64

    batch_idx = pid_t // s_q
    offs_tile = tl.arange(0, TILE_SIZE)

    q_0 = tl.load(
        q_base + offs_h[:, None] * stride_q_h + offs_tile[None, :] * stride_q_d,
        mask=mask_h[:, None],
        other=0.0,
    ).to(tl.bfloat16)
    q_1 = tl.load(
        q_base
        + offs_h[:, None] * stride_q_h
        + (TILE_SIZE + offs_tile[None, :]) * stride_q_d,
        mask=mask_h[:, None],
        other=0.0,
    ).to(tl.bfloat16)
    q_2 = tl.load(
        q_base
        + offs_h[:, None] * stride_q_h
        + (2 * TILE_SIZE + offs_tile[None, :]) * stride_q_d,
        mask=mask_h[:, None],
        other=0.0,
    ).to(tl.bfloat16)
    q_3 = tl.load(
        q_base
        + offs_h[:, None] * stride_q_h
        + (3 * TILE_SIZE + offs_tile[None, :]) * stride_q_d,
        mask=mask_h[:, None],
        other=0.0,
    ).to(tl.bfloat16)
    q_4 = tl.load(
        q_base
        + offs_h[:, None] * stride_q_h
        + (4 * TILE_SIZE + offs_tile[None, :]) * stride_q_d,
        mask=mask_h[:, None],
        other=0.0,
    ).to(tl.bfloat16)
    q_5 = tl.load(
        q_base
        + offs_h[:, None] * stride_q_h
        + (5 * TILE_SIZE + offs_tile[None, :]) * stride_q_d,
        mask=mask_h[:, None],
        other=0.0,
    ).to(tl.bfloat16)
    q_6 = tl.load(
        q_base
        + offs_h[:, None] * stride_q_h
        + (6 * TILE_SIZE + offs_tile[None, :]) * stride_q_d,
        mask=mask_h[:, None],
        other=0.0,
    ).to(tl.bfloat16)
    q_7 = tl.load(
        q_base
        + offs_h[:, None] * stride_q_h
        + (7 * TILE_SIZE + offs_tile[None, :]) * stride_q_d,
        mask=mask_h[:, None],
        other=0.0,
    ).to(tl.bfloat16)

    # Early-exit: pre-load topk_len and skip invalid blocks
    if HAS_TOPK_LENGTH:
        topk_len = tl.load(TopkLength + batch_idx)

    for n_start in range(0, topk, BLOCK_N):
        # Skip entire block if beyond valid topk range
        should_compute = not HAS_TOPK_LENGTH or n_start < topk_len
        if should_compute:
            offs_n = n_start + tl.arange(0, BLOCK_N)
            mask_n = offs_n < topk

            idx_ptrs = Indices + pid_t * stride_idx_t + offs_n * stride_idx_k
            indices = tl.load(idx_ptrs, mask=mask_n, other=-1)

            is_invalid = indices == -1
            if HAS_TOPK_LENGTH:
                is_invalid = is_invalid | (offs_n >= topk_len)

            valid = mask_n & ~is_invalid
            indices_clamped = tl.maximum(indices, 0)

            block_idx = indices_clamped // block_size
            offset_in_block = indices_clamped % block_size

            block_idx_64 = block_idx.to(tl.int64)
            offset_in_block_64 = offset_in_block.to(tl.int64)

            stride_kv_block_64 = tl.cast(stride_kv_block, tl.int64)
            kv_block_base = KV_Cache + block_idx_64 * stride_kv_block_64
            nope_rope_offset = offset_in_block_64 * BYTES_PER_TOKEN_DATA
            scale_base_offset = (
                block_size * BYTES_PER_TOKEN_DATA
                + offset_in_block_64 * BYTES_PER_TOKEN_SCALE
            )

            valid_2d = valid[:, None]

            # Use helper function for KV processing
            acc_0, acc_1, acc_2, acc_3, acc_4, acc_5, acc_6, acc_7, m_i, l_i = (
                _process_kv_block_aggressive(
                    kv_block_base,
                    nope_rope_offset,
                    scale_base_offset,
                    valid,
                    valid_2d,
                    q_0,
                    q_1,
                    q_2,
                    q_3,
                    q_4,
                    q_5,
                    q_6,
                    q_7,
                    acc_0,
                    acc_1,
                    acc_2,
                    acc_3,
                    acc_4,
                    acc_5,
                    acc_6,
                    acc_7,
                    m_i,
                    l_i,
                    offs_tile,
                    sm_scale,
                    TILE_SIZE,
                    D_NOPE,
                    LOG2E,
                    BLOCK_H,
                    BLOCK_N,
                )
            )

    # Finalize
    lse = m_i + tl.math.log2(tl.where(l_i == 0.0, 1.0, l_i)) / LOG2E
    is_lonely_q = l_i == 0.0

    if HAS_ATTN_SINK:
        attn_sink_vals = tl.load(AttnSink + offs_h, mask=mask_h, other=0.0)
        exp_attn_sink_minus_m = tl.math.exp2((attn_sink_vals - m_i) * LOG2E)
        denominator = l_i + exp_attn_sink_minus_m
        denominator = tl.where(denominator == 0.0, 1.0, denominator)
        output_scale = 1.0 / denominator
    else:
        output_scale = tl.where(l_i == 0.0, 0.0, 1.0 / l_i)

    acc_0 = tl.where(is_lonely_q[:, None], 0.0, acc_0 * output_scale[:, None])
    acc_1 = tl.where(is_lonely_q[:, None], 0.0, acc_1 * output_scale[:, None])
    acc_2 = tl.where(is_lonely_q[:, None], 0.0, acc_2 * output_scale[:, None])
    acc_3 = tl.where(is_lonely_q[:, None], 0.0, acc_3 * output_scale[:, None])
    acc_4 = tl.where(is_lonely_q[:, None], 0.0, acc_4 * output_scale[:, None])
    acc_5 = tl.where(is_lonely_q[:, None], 0.0, acc_5 * output_scale[:, None])
    acc_6 = tl.where(is_lonely_q[:, None], 0.0, acc_6 * output_scale[:, None])
    acc_7 = tl.where(is_lonely_q[:, None], 0.0, acc_7 * output_scale[:, None])
    lse = tl.where(is_lonely_q, float("+inf"), lse)

    stride_o_t_64 = tl.cast(stride_o_t, tl.int64)
    o_base = Output + pid_t_64 * stride_o_t_64

    # Optimized output stores with pre-computed row base pointers
    # Convert to bfloat16 first (batch conversion)
    o_0 = acc_0.to(tl.bfloat16)
    o_1 = acc_1.to(tl.bfloat16)
    o_2 = acc_2.to(tl.bfloat16)
    o_3 = acc_3.to(tl.bfloat16)
    o_4 = acc_4.to(tl.bfloat16)
    o_5 = acc_5.to(tl.bfloat16)
    o_6 = acc_6.to(tl.bfloat16)
    o_7 = acc_7.to(tl.bfloat16)

    # Pre-compute row base pointers (shared across all 8 stores)
    row_ptrs = o_base + offs_h[:, None] * stride_o_h

    # Store all 8 tiles with optimized pointer arithmetic
    tl.store(row_ptrs + offs_tile[None, :] * stride_o_d, o_0, mask=mask_h[:, None])
    tl.store(
        row_ptrs + (TILE_SIZE + offs_tile[None, :]) * stride_o_d,
        o_1,
        mask=mask_h[:, None],
    )
    tl.store(
        row_ptrs + (2 * TILE_SIZE + offs_tile[None, :]) * stride_o_d,
        o_2,
        mask=mask_h[:, None],
    )
    tl.store(
        row_ptrs + (3 * TILE_SIZE + offs_tile[None, :]) * stride_o_d,
        o_3,
        mask=mask_h[:, None],
    )
    tl.store(
        row_ptrs + (4 * TILE_SIZE + offs_tile[None, :]) * stride_o_d,
        o_4,
        mask=mask_h[:, None],
    )
    tl.store(
        row_ptrs + (5 * TILE_SIZE + offs_tile[None, :]) * stride_o_d,
        o_5,
        mask=mask_h[:, None],
    )
    tl.store(
        row_ptrs + (6 * TILE_SIZE + offs_tile[None, :]) * stride_o_d,
        o_6,
        mask=mask_h[:, None],
    )
    tl.store(
        row_ptrs + (7 * TILE_SIZE + offs_tile[None, :]) * stride_o_d,
        o_7,
        mask=mask_h[:, None],
    )

    lse_ptrs = LSE + pid_t * stride_lse_t + offs_h * stride_lse_h
    tl.store(lse_ptrs, lse, mask=mask_h)


# Threshold for disabling buffer_ops optimization
# When KV cache size exceeds this threshold, buffer_ops may overflow
BUFFER_OPS_DISABLE_THRESHOLD = 2 * 1024 * 1024 * 1024  # 2GB


def fused_gather_attn_decode_dsv4(
    q: torch.Tensor,
    kv_cache: torch.Tensor,
    indices: torch.Tensor,
    block_size: int,
    sm_scale: float,
    topk_length: Optional[torch.Tensor] = None,
    attn_sink: Optional[torch.Tensor] = None,
    s_q: int = 1,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Fused gather+dequant+attention for DSV4.
    Uses Split-K optimization for large topk (>= 8192).

    Args:
        q: Query tensor [total_tokens, h_q, d_qk]
        kv_cache: Quantized KV cache
        indices: KV indices [total_tokens, topk]
        block_size: Block size for KV cache
        sm_scale: Softmax scale
        topk_length: Optional per-batch topk length [b]
        attn_sink: Optional attention sink values [h_q]
        s_q: Sequence length per batch

    Returns:
        output: Attention output [total_tokens, h_q, d_v]
        lse: Log-sum-exp values [total_tokens, h_q]
    """
    total_tokens, h_q, d_qk = q.shape
    topk = indices.shape[1]
    d_v = DSV4_D_V
    device = q.device

    kv_uint8 = kv_cache.view(torch.uint8)
    num_blocks = kv_cache.shape[0]
    stride_kv_block = kv_uint8.stride(0)
    kv_flat = kv_uint8.reshape(num_blocks, -1)

    if q.dtype != torch.bfloat16 or not q.is_contiguous():
        q = q.to(torch.bfloat16).contiguous()

    if not indices.is_contiguous():
        indices = indices.contiguous()

    kv_cache_size = stride_kv_block * num_blocks
    disable_buffer_ops = kv_cache_size > BUFFER_OPS_DISABLE_THRESHOLD

    # Use Split-K for large topk
    small_head_split = (
        SINGLE_SCOPE_SPLITK and h_q <= 16 and total_tokens <= 32 and topk >= 128
    )
    if topk >= SPLITK_TOPK_THRESHOLD or small_head_split:
        split_k = (
            4
            if small_head_split and topk < SPLITK_TOPK_THRESHOLD
            else _select_split_k(topk, h_q, total_tokens)
        )
        topk_per_split = (topk + split_k - 1) // split_k

        partial_output = torch.empty(
            split_k, total_tokens, h_q, d_v, dtype=torch.float32, device=device
        )
        partial_lse = torch.empty(
            split_k, total_tokens, h_q, dtype=torch.float32, device=device
        )
        output = torch.empty(
            total_tokens, h_q, d_v, dtype=torch.bfloat16, device=device
        )
        lse = torch.empty(total_tokens, h_q, dtype=torch.float32, device=device)

        topk_length_tensor = topk_length if topk_length is not None else lse[:1, 0]
        attn_sink_tensor = attn_sink if attn_sink is not None else lse[0, :]

        # Use autotuned grid
        grid_splitk = lambda meta: (
            triton.cdiv(h_q, meta["BLOCK_H"]),
            total_tokens,
            split_k,
        )

        def run_splitk_kernel():
            _fused_gather_attn_dsv4_splitk_kernel[grid_splitk](
                q,
                kv_flat,
                indices,
                topk_length_tensor,
                partial_output,
                partial_lse,
                sm_scale,
                total_tokens,
                _bucket_total_tokens(total_tokens),
                h_q,
                topk,
                num_blocks,
                block_size,
                s_q,
                topk_per_split,
                q.stride(0),
                q.stride(1),
                q.stride(2),
                stride_kv_block,
                indices.stride(0),
                indices.stride(1),
                partial_output.stride(0),
                partial_output.stride(1),
                partial_output.stride(2),
                partial_output.stride(3),
                partial_lse.stride(0),
                partial_lse.stride(1),
                partial_lse.stride(2),
                HAS_TOPK_LENGTH=topk_length is not None,
            )

        if disable_buffer_ops:
            with triton.knobs.amd.scope():
                triton.knobs.amd.use_buffer_ops = False
                run_splitk_kernel()
        else:
            run_splitk_kernel()

        # Use autotuned combine kernel for split_k=8
        if split_k == 8:
            # Autotuned kernel - grid is determined by autotune
            grid_combine = lambda meta: (
                total_tokens,
                triton.cdiv(h_q, meta["BLOCK_H"]),
            )
            _combine_splitk_kernel_8_optimized[grid_combine](
                partial_output,
                partial_lse,
                attn_sink_tensor,
                output,
                lse,
                total_tokens,
                _bucket_total_tokens(total_tokens),
                h_q,
                d_v,
                partial_output.stride(0),
                partial_output.stride(1),
                partial_output.stride(2),
                partial_output.stride(3),
                partial_lse.stride(0),
                partial_lse.stride(1),
                partial_lse.stride(2),
                output.stride(0),
                output.stride(1),
                output.stride(2),
                lse.stride(0),
                lse.stride(1),
                HAS_ATTN_SINK=attn_sink is not None,
            )
        else:
            BLOCK_H_COMBINE = 16
            BLOCK_D_COMBINE = 128
            grid_combine = (total_tokens, triton.cdiv(h_q, BLOCK_H_COMBINE))

            # Select appropriate combine kernel based on split_k
            if split_k == 2:
                combine_kernel = _combine_splitk_kernel_2
            elif split_k == 4:
                combine_kernel = _combine_splitk_kernel
            else:
                raise ValueError(f"Unsupported split_k: {split_k}")

            combine_kernel[grid_combine](
                partial_output,
                partial_lse,
                attn_sink_tensor,
                output,
                lse,
                total_tokens,
                _bucket_total_tokens(total_tokens),
                h_q,
                d_v,
                partial_output.stride(0),
                partial_output.stride(1),
                partial_output.stride(2),
                partial_output.stride(3),
                partial_lse.stride(0),
                partial_lse.stride(1),
                partial_lse.stride(2),
                output.stride(0),
                output.stride(1),
                output.stride(2),
                lse.stride(0),
                lse.stride(1),
                HAS_ATTN_SINK=attn_sink is not None,
                BLOCK_H=BLOCK_H_COMBINE,
                BLOCK_D=BLOCK_D_COMBINE,
                num_warps=4,
                num_stages=1,
            )

        return output, lse

    # Use original kernel for smaller topk
    output = torch.empty(total_tokens, h_q, d_v, dtype=torch.bfloat16, device=device)
    lse = torch.empty(total_tokens, h_q, dtype=torch.float32, device=device)

    topk_length_tensor = topk_length if topk_length is not None else lse[:1, 0]
    attn_sink_tensor = attn_sink if attn_sink is not None else lse[0, :]

    grid = lambda meta: (triton.cdiv(h_q, meta["BLOCK_H"]), total_tokens)

    def run_kernel():
        _fused_gather_attn_dsv4_kernel[grid](
            q,
            kv_flat,
            indices,
            topk_length_tensor,
            attn_sink_tensor,
            output,
            lse,
            sm_scale,
            total_tokens,
            _bucket_total_tokens(total_tokens),
            h_q,
            topk,
            num_blocks,
            block_size,
            s_q,
            q.stride(0),
            q.stride(1),
            q.stride(2),
            stride_kv_block,
            indices.stride(0),
            indices.stride(1),
            output.stride(0),
            output.stride(1),
            output.stride(2),
            lse.stride(0),
            lse.stride(1),
            HAS_TOPK_LENGTH=topk_length is not None,
            HAS_ATTN_SINK=attn_sink is not None,
        )

    if disable_buffer_ops:
        with triton.knobs.amd.scope():
            triton.knobs.amd.use_buffer_ops = False
            run_kernel()
    else:
        run_kernel()

    return output, lse


# ============================================================================


def _prune_dual_scope_configs(configs, named_args, **kwargs):
    """Prune autotune configs for the dual-scope kernel.

    For h_q <= 64: restrict to BLOCK_H=16 only (BLOCK_H >= 32 causes
    precision issues in online softmax due to different MFMA reduction orders).
    For h_q > 64: prune BLOCK_H > h_q (same grid size, worse register usage).
    """
    h_q = named_args.get("h_q", 128)
    if h_q <= 64:
        pruned = [c for c in configs if c.kwargs.get("BLOCK_H", 16) <= 16]
    else:
        pruned = [c for c in configs if c.kwargs.get("BLOCK_H", 16) <= h_q]
    return pruned if pruned else configs


@triton.autotune(
    configs=[
        # warps=4: baseline configs
        triton.Config({"BLOCK_H": 16, "BLOCK_N": 64}, num_warps=4, num_stages=1),
        triton.Config({"BLOCK_H": 16, "BLOCK_N": 128}, num_warps=4, num_stages=1),
        triton.Config({"BLOCK_H": 32, "BLOCK_N": 64}, num_warps=4, num_stages=1),
        triton.Config({"BLOCK_H": 32, "BLOCK_N": 128}, num_warps=4, num_stages=1),
        triton.Config({"BLOCK_H": 64, "BLOCK_N": 64}, num_warps=4, num_stages=1),
        triton.Config({"BLOCK_H": 64, "BLOCK_N": 128}, num_warps=4, num_stages=1),
        triton.Config({"BLOCK_H": 128, "BLOCK_N": 64}, num_warps=4, num_stages=1),
        triton.Config({"BLOCK_H": 128, "BLOCK_N": 128}, num_warps=4, num_stages=1),
        # warps=8: for memory-bound scenarios
        triton.Config({"BLOCK_H": 16, "BLOCK_N": 64}, num_warps=8, num_stages=1),
        triton.Config({"BLOCK_H": 64, "BLOCK_N": 64}, num_warps=8, num_stages=1),
    ],
    key=["total_tokens_bucket", "h_q", "topk_main", "topk_extra"],
    prune_configs_by={"early_config_prune": _prune_dual_scope_configs},
)
@triton.jit
def _fused_gather_attn_dsv4_dual_scope_kernel(
    Q,
    KV_Cache_Main,
    Indices_Main,
    TopkLength_Main,
    KV_Cache_Extra,
    Indices_Extra,
    TopkLength_Extra,
    AttnSink,
    Output,
    LSE,
    sm_scale,
    total_tokens,
    total_tokens_bucket,
    h_q,
    topk_main,
    num_blocks_main,
    block_size_main,
    topk_extra,
    num_blocks_extra,
    block_size_extra,
    s_q,
    stride_q_t,
    stride_q_h,
    stride_q_d,
    stride_kv_block_main,
    stride_kv_block_extra,
    stride_idx_main_t,
    stride_idx_main_k,
    stride_idx_extra_t,
    stride_idx_extra_k,
    stride_o_t,
    stride_o_h,
    stride_o_d,
    stride_lse_t,
    stride_lse_h,
    HAS_TOPK_LENGTH_MAIN: tl.constexpr,
    HAS_TOPK_LENGTH_EXTRA: tl.constexpr,
    HAS_ATTN_SINK: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """
    OPTIMIZED fused gather+dequant+attention kernel for DSV4 with dual scope.

    This version uses a helper function (_process_kv_block_aggressive) to
    eliminate the ~200 lines of duplicated code between MAIN and EXTRA scope
    processing loops.

    The kernel processes:
    1. MAIN scope: topk_main tokens from KV_Cache_Main
    2. EXTRA scope: topk_extra tokens from KV_Cache_Extra

    Both scopes contribute to the same online softmax accumulator.
    """
    LOG2E: tl.constexpr = 1.4426950408889634
    D_NOPE: tl.constexpr = 448
    D_ROPE: tl.constexpr = 64
    TILE_SIZE: tl.constexpr = 64
    BYTES_PER_TOKEN_DATA: tl.constexpr = 576
    BYTES_PER_TOKEN_SCALE: tl.constexpr = 8

    # OPTIMIZED: Swapped grid - pid_h first for better cache locality
    pid_h = tl.program_id(0)
    pid_t = tl.program_id(1)
    pid_t_64 = pid_t.to(tl.int64)

    NEG_INF = float("-inf")

    offs_h = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    mask_h = offs_h < h_q

    # Initialize accumulators
    m_i = tl.full([BLOCK_H], NEG_INF, dtype=tl.float32)
    l_i = tl.zeros([BLOCK_H], dtype=tl.float32)

    acc_0 = tl.zeros([BLOCK_H, TILE_SIZE], dtype=tl.float32)
    acc_1 = tl.zeros([BLOCK_H, TILE_SIZE], dtype=tl.float32)
    acc_2 = tl.zeros([BLOCK_H, TILE_SIZE], dtype=tl.float32)
    acc_3 = tl.zeros([BLOCK_H, TILE_SIZE], dtype=tl.float32)
    acc_4 = tl.zeros([BLOCK_H, TILE_SIZE], dtype=tl.float32)
    acc_5 = tl.zeros([BLOCK_H, TILE_SIZE], dtype=tl.float32)
    acc_6 = tl.zeros([BLOCK_H, TILE_SIZE], dtype=tl.float32)
    acc_7 = tl.zeros([BLOCK_H, TILE_SIZE], dtype=tl.float32)

    stride_q_t_64 = tl.cast(stride_q_t, tl.int64)
    q_base = Q + pid_t_64 * stride_q_t_64

    batch_idx = pid_t // s_q
    offs_tile = tl.arange(0, TILE_SIZE)

    # Load Q tiles (shared by both scopes)
    q_0 = tl.load(
        q_base + offs_h[:, None] * stride_q_h + offs_tile[None, :] * stride_q_d,
        mask=mask_h[:, None],
        other=0.0,
    ).to(tl.bfloat16)
    q_1 = tl.load(
        q_base
        + offs_h[:, None] * stride_q_h
        + (TILE_SIZE + offs_tile[None, :]) * stride_q_d,
        mask=mask_h[:, None],
        other=0.0,
    ).to(tl.bfloat16)
    q_2 = tl.load(
        q_base
        + offs_h[:, None] * stride_q_h
        + (2 * TILE_SIZE + offs_tile[None, :]) * stride_q_d,
        mask=mask_h[:, None],
        other=0.0,
    ).to(tl.bfloat16)
    q_3 = tl.load(
        q_base
        + offs_h[:, None] * stride_q_h
        + (3 * TILE_SIZE + offs_tile[None, :]) * stride_q_d,
        mask=mask_h[:, None],
        other=0.0,
    ).to(tl.bfloat16)
    q_4 = tl.load(
        q_base
        + offs_h[:, None] * stride_q_h
        + (4 * TILE_SIZE + offs_tile[None, :]) * stride_q_d,
        mask=mask_h[:, None],
        other=0.0,
    ).to(tl.bfloat16)
    q_5 = tl.load(
        q_base
        + offs_h[:, None] * stride_q_h
        + (5 * TILE_SIZE + offs_tile[None, :]) * stride_q_d,
        mask=mask_h[:, None],
        other=0.0,
    ).to(tl.bfloat16)
    q_6 = tl.load(
        q_base
        + offs_h[:, None] * stride_q_h
        + (6 * TILE_SIZE + offs_tile[None, :]) * stride_q_d,
        mask=mask_h[:, None],
        other=0.0,
    ).to(tl.bfloat16)
    q_7 = tl.load(
        q_base
        + offs_h[:, None] * stride_q_h
        + (7 * TILE_SIZE + offs_tile[None, :]) * stride_q_d,
        mask=mask_h[:, None],
        other=0.0,
    ).to(tl.bfloat16)

    # ========================================================================
    # Process MAIN scope
    # ========================================================================
    # Early-exit: pre-load topk_len and skip invalid blocks
    if HAS_TOPK_LENGTH_MAIN:
        topk_len = tl.load(TopkLength_Main + batch_idx)

    for n_start in range(0, topk_main, BLOCK_N):
        # Skip entire block if beyond valid topk range
        should_compute = not HAS_TOPK_LENGTH_MAIN or n_start < topk_len
        if should_compute:
            offs_n = n_start + tl.arange(0, BLOCK_N)
            mask_n = offs_n < topk_main

            idx_ptrs = (
                Indices_Main + pid_t * stride_idx_main_t + offs_n * stride_idx_main_k
            )
            indices = tl.load(idx_ptrs, mask=mask_n, other=-1)

            is_invalid = indices == -1
            if HAS_TOPK_LENGTH_MAIN:
                is_invalid = is_invalid | (offs_n >= topk_len)

            valid = mask_n & ~is_invalid
            indices_clamped = tl.maximum(indices, 0)

            block_idx = indices_clamped // block_size_main
            offset_in_block = indices_clamped % block_size_main

            block_idx_64 = block_idx.to(tl.int64)
            offset_in_block_64 = offset_in_block.to(tl.int64)

            stride_kv_block_main_64 = tl.cast(stride_kv_block_main, tl.int64)
            kv_block_base = KV_Cache_Main + block_idx_64 * stride_kv_block_main_64
            nope_rope_offset = offset_in_block_64 * BYTES_PER_TOKEN_DATA
            scale_base_offset = (
                block_size_main * BYTES_PER_TOKEN_DATA
                + offset_in_block_64 * BYTES_PER_TOKEN_SCALE
            )

            valid_2d = valid[:, None]

            # Use helper function for KV processing
            acc_0, acc_1, acc_2, acc_3, acc_4, acc_5, acc_6, acc_7, m_i, l_i = (
                _process_kv_block_aggressive(
                    kv_block_base,
                    nope_rope_offset,
                    scale_base_offset,
                    valid,
                    valid_2d,
                    q_0,
                    q_1,
                    q_2,
                    q_3,
                    q_4,
                    q_5,
                    q_6,
                    q_7,
                    acc_0,
                    acc_1,
                    acc_2,
                    acc_3,
                    acc_4,
                    acc_5,
                    acc_6,
                    acc_7,
                    m_i,
                    l_i,
                    offs_tile,
                    sm_scale,
                    TILE_SIZE,
                    D_NOPE,
                    LOG2E,
                    BLOCK_H,
                    BLOCK_N,
                )
            )

    # ========================================================================
    # Process EXTRA scope
    # ========================================================================
    # Early-exit: pre-load topk_len and skip invalid blocks
    if HAS_TOPK_LENGTH_EXTRA:
        topk_len = tl.load(TopkLength_Extra + batch_idx)

    for n_start in range(0, topk_extra, BLOCK_N):
        # Skip entire block if beyond valid topk range
        should_compute = not HAS_TOPK_LENGTH_EXTRA or n_start < topk_len
        if should_compute:
            offs_n = n_start + tl.arange(0, BLOCK_N)
            mask_n = offs_n < topk_extra

            idx_ptrs = (
                Indices_Extra + pid_t * stride_idx_extra_t + offs_n * stride_idx_extra_k
            )
            indices = tl.load(idx_ptrs, mask=mask_n, other=-1)

            is_invalid = indices == -1
            if HAS_TOPK_LENGTH_EXTRA:
                is_invalid = is_invalid | (offs_n >= topk_len)

            valid = mask_n & ~is_invalid
            indices_clamped = tl.maximum(indices, 0)

            block_idx = indices_clamped // block_size_extra
            offset_in_block = indices_clamped % block_size_extra

            block_idx_64 = block_idx.to(tl.int64)
            offset_in_block_64 = offset_in_block.to(tl.int64)

            stride_kv_block_extra_64 = tl.cast(stride_kv_block_extra, tl.int64)
            kv_block_base = KV_Cache_Extra + block_idx_64 * stride_kv_block_extra_64
            nope_rope_offset = offset_in_block_64 * BYTES_PER_TOKEN_DATA
            scale_base_offset = (
                block_size_extra * BYTES_PER_TOKEN_DATA
                + offset_in_block_64 * BYTES_PER_TOKEN_SCALE
            )

            valid_2d = valid[:, None]

            # Use helper function for KV processing
            acc_0, acc_1, acc_2, acc_3, acc_4, acc_5, acc_6, acc_7, m_i, l_i = (
                _process_kv_block_aggressive(
                    kv_block_base,
                    nope_rope_offset,
                    scale_base_offset,
                    valid,
                    valid_2d,
                    q_0,
                    q_1,
                    q_2,
                    q_3,
                    q_4,
                    q_5,
                    q_6,
                    q_7,
                    acc_0,
                    acc_1,
                    acc_2,
                    acc_3,
                    acc_4,
                    acc_5,
                    acc_6,
                    acc_7,
                    m_i,
                    l_i,
                    offs_tile,
                    sm_scale,
                    TILE_SIZE,
                    D_NOPE,
                    LOG2E,
                    BLOCK_H,
                    BLOCK_N,
                )
            )

    # ========================================================================
    # Finalize: compute LSE and output
    # ========================================================================
    lse = m_i + tl.math.log2(tl.where(l_i == 0.0, 1.0, l_i)) / LOG2E
    is_lonely_q = l_i == 0.0

    # Compute output scale
    if HAS_ATTN_SINK:
        attn_sink_vals = tl.load(AttnSink + offs_h, mask=mask_h, other=0.0)
        exp_attn_sink_minus_m = tl.math.exp2((attn_sink_vals - m_i) * LOG2E)
        denominator = l_i + exp_attn_sink_minus_m
        denominator = tl.where(denominator == 0.0, 1.0, denominator)
        output_scale = 1.0 / denominator
    else:
        output_scale = tl.where(l_i == 0.0, 0.0, 1.0 / l_i)

    # Apply output scaling and handle lonely queries
    acc_0 = tl.where(is_lonely_q[:, None], 0.0, acc_0 * output_scale[:, None])
    acc_1 = tl.where(is_lonely_q[:, None], 0.0, acc_1 * output_scale[:, None])
    acc_2 = tl.where(is_lonely_q[:, None], 0.0, acc_2 * output_scale[:, None])
    acc_3 = tl.where(is_lonely_q[:, None], 0.0, acc_3 * output_scale[:, None])
    acc_4 = tl.where(is_lonely_q[:, None], 0.0, acc_4 * output_scale[:, None])
    acc_5 = tl.where(is_lonely_q[:, None], 0.0, acc_5 * output_scale[:, None])
    acc_6 = tl.where(is_lonely_q[:, None], 0.0, acc_6 * output_scale[:, None])
    acc_7 = tl.where(is_lonely_q[:, None], 0.0, acc_7 * output_scale[:, None])
    lse = tl.where(is_lonely_q, float("+inf"), lse)

    stride_o_t_64 = tl.cast(stride_o_t, tl.int64)
    o_base = Output + pid_t_64 * stride_o_t_64

    # Optimized output stores with pre-computed row base pointers
    # Convert to bfloat16 first (batch conversion)
    o_0 = acc_0.to(tl.bfloat16)
    o_1 = acc_1.to(tl.bfloat16)
    o_2 = acc_2.to(tl.bfloat16)
    o_3 = acc_3.to(tl.bfloat16)
    o_4 = acc_4.to(tl.bfloat16)
    o_5 = acc_5.to(tl.bfloat16)
    o_6 = acc_6.to(tl.bfloat16)
    o_7 = acc_7.to(tl.bfloat16)

    # Pre-compute row base pointers (shared across all 8 stores)
    row_ptrs = o_base + offs_h[:, None] * stride_o_h

    # Store all 8 tiles with optimized pointer arithmetic
    tl.store(row_ptrs + offs_tile[None, :] * stride_o_d, o_0, mask=mask_h[:, None])
    tl.store(
        row_ptrs + (TILE_SIZE + offs_tile[None, :]) * stride_o_d,
        o_1,
        mask=mask_h[:, None],
    )
    tl.store(
        row_ptrs + (2 * TILE_SIZE + offs_tile[None, :]) * stride_o_d,
        o_2,
        mask=mask_h[:, None],
    )
    tl.store(
        row_ptrs + (3 * TILE_SIZE + offs_tile[None, :]) * stride_o_d,
        o_3,
        mask=mask_h[:, None],
    )
    tl.store(
        row_ptrs + (4 * TILE_SIZE + offs_tile[None, :]) * stride_o_d,
        o_4,
        mask=mask_h[:, None],
    )
    tl.store(
        row_ptrs + (5 * TILE_SIZE + offs_tile[None, :]) * stride_o_d,
        o_5,
        mask=mask_h[:, None],
    )
    tl.store(
        row_ptrs + (6 * TILE_SIZE + offs_tile[None, :]) * stride_o_d,
        o_6,
        mask=mask_h[:, None],
    )
    tl.store(
        row_ptrs + (7 * TILE_SIZE + offs_tile[None, :]) * stride_o_d,
        o_7,
        mask=mask_h[:, None],
    )

    lse_ptrs = LSE + pid_t * stride_lse_t + offs_h * stride_lse_h
    tl.store(lse_ptrs, lse, mask=mask_h)


# ============================================================================
# Split-K Kernel for Dual Scope
# ============================================================================


@triton.autotune(
    configs=[
        # BLOCK_H=16 only (BLOCK_H >= 32 causes precision issues).
        triton.Config({"BLOCK_H": 16, "BLOCK_N": 32}, num_warps=4, num_stages=1),
        triton.Config({"BLOCK_H": 16, "BLOCK_N": 64}, num_warps=4, num_stages=1),
        triton.Config({"BLOCK_H": 16, "BLOCK_N": 128}, num_warps=4, num_stages=1),
        triton.Config({"BLOCK_H": 16, "BLOCK_N": 64}, num_warps=8, num_stages=1),
        triton.Config({"BLOCK_H": 16, "BLOCK_N": 128}, num_warps=8, num_stages=1),
        triton.Config({"BLOCK_H": 16, "BLOCK_N": 32}, num_warps=8, num_stages=1),
    ]
    + _SPLITK_EXTRA_CONFIGS,
    key=["total_tokens_bucket", "h_q", "topk_per_split"],
    prune_configs_by={"early_config_prune": _prune_splitk_configs},
)
@triton.jit
def _fused_gather_attn_dsv4_dual_scope_splitk_kernel(
    Q,
    KV_Cache_Main,
    Indices_Main,
    TopkLength_Main,
    KV_Cache_Extra,
    Indices_Extra,
    TopkLength_Extra,
    PartialOutput,
    PartialLSE,
    sm_scale,
    total_tokens,
    total_tokens_bucket,
    h_q,
    topk_main,
    num_blocks_main,
    block_size_main,
    topk_extra,
    num_blocks_extra,
    block_size_extra,
    s_q,
    topk_per_split,
    stride_q_t,
    stride_q_h,
    stride_q_d,
    stride_kv_block_main,
    stride_kv_block_extra,
    stride_idx_main_t,
    stride_idx_main_k,
    stride_idx_extra_t,
    stride_idx_extra_k,
    stride_po_s,
    stride_po_t,
    stride_po_h,
    stride_po_d,
    stride_plse_s,
    stride_plse_t,
    stride_plse_h,
    HAS_TOPK_LENGTH_MAIN: tl.constexpr,
    HAS_TOPK_LENGTH_EXTRA: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_N: tl.constexpr,
    LEAN_SPLIT: tl.constexpr = False,
):
    """
    Split-K fused gather+dequant+attention kernel for DSV4 with dual scope.

    This kernel processes a portion of the combined topk range (main + extra).
    Each split handles topk_per_split tokens from the combined range.
    """
    LOG2E: tl.constexpr = 1.4426950408889634
    D_NOPE: tl.constexpr = 448
    TILE_SIZE: tl.constexpr = 64
    BYTES_PER_TOKEN_DATA: tl.constexpr = 576
    BYTES_PER_TOKEN_SCALE: tl.constexpr = 8

    pid_h = tl.program_id(0)
    pid_t = tl.program_id(1)
    pid_k = tl.program_id(2)
    pid_t_64 = pid_t.to(tl.int64)

    NEG_INF = float("-inf")

    offs_h = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    mask_h = offs_h < h_q

    # Calculate the range for this split
    total_topk = topk_main + topk_extra
    k_start = pid_k * topk_per_split
    k_end = tl.minimum(k_start + topk_per_split, total_topk)

    # Initialize accumulators
    m_i = tl.full([BLOCK_H], NEG_INF, dtype=tl.float32)
    l_i = tl.zeros([BLOCK_H], dtype=tl.float32)

    acc_0 = tl.zeros([BLOCK_H, TILE_SIZE], dtype=tl.float32)
    acc_1 = tl.zeros([BLOCK_H, TILE_SIZE], dtype=tl.float32)
    acc_2 = tl.zeros([BLOCK_H, TILE_SIZE], dtype=tl.float32)
    acc_3 = tl.zeros([BLOCK_H, TILE_SIZE], dtype=tl.float32)
    acc_4 = tl.zeros([BLOCK_H, TILE_SIZE], dtype=tl.float32)
    acc_5 = tl.zeros([BLOCK_H, TILE_SIZE], dtype=tl.float32)
    acc_6 = tl.zeros([BLOCK_H, TILE_SIZE], dtype=tl.float32)
    acc_7 = tl.zeros([BLOCK_H, TILE_SIZE], dtype=tl.float32)

    stride_q_t_64 = tl.cast(stride_q_t, tl.int64)
    q_base = Q + pid_t_64 * stride_q_t_64

    batch_idx = pid_t // s_q
    offs_tile = tl.arange(0, TILE_SIZE)

    # Load Q tiles (shared by both scopes)
    q_row_base = q_base + offs_h[:, None] * stride_q_h
    q_0 = tl.load(
        q_row_base + offs_tile[None, :] * stride_q_d, mask=mask_h[:, None], other=0.0
    ).to(tl.bfloat16)
    q_1 = tl.load(
        q_row_base + (TILE_SIZE + offs_tile[None, :]) * stride_q_d,
        mask=mask_h[:, None],
        other=0.0,
    ).to(tl.bfloat16)
    q_2 = tl.load(
        q_row_base + (2 * TILE_SIZE + offs_tile[None, :]) * stride_q_d,
        mask=mask_h[:, None],
        other=0.0,
    ).to(tl.bfloat16)
    q_3 = tl.load(
        q_row_base + (3 * TILE_SIZE + offs_tile[None, :]) * stride_q_d,
        mask=mask_h[:, None],
        other=0.0,
    ).to(tl.bfloat16)
    q_4 = tl.load(
        q_row_base + (4 * TILE_SIZE + offs_tile[None, :]) * stride_q_d,
        mask=mask_h[:, None],
        other=0.0,
    ).to(tl.bfloat16)
    q_5 = tl.load(
        q_row_base + (5 * TILE_SIZE + offs_tile[None, :]) * stride_q_d,
        mask=mask_h[:, None],
        other=0.0,
    ).to(tl.bfloat16)
    q_6 = tl.load(
        q_row_base + (6 * TILE_SIZE + offs_tile[None, :]) * stride_q_d,
        mask=mask_h[:, None],
        other=0.0,
    ).to(tl.bfloat16)
    q_7 = tl.load(
        q_row_base + (7 * TILE_SIZE + offs_tile[None, :]) * stride_q_d,
        mask=mask_h[:, None],
        other=0.0,
    ).to(tl.bfloat16)

    stride_kv_block_main_64 = tl.cast(stride_kv_block_main, tl.int64)
    stride_kv_block_extra_64 = tl.cast(stride_kv_block_extra, tl.int64)

    # Process the combined range [k_start, k_end)
    # First, process MAIN scope portion (indices 0 to topk_main-1)
    main_start = k_start
    main_end = tl.minimum(k_end, topk_main)

    # Early-exit: pre-load topk_len and skip invalid blocks
    if HAS_TOPK_LENGTH_MAIN:
        topk_len = tl.load(TopkLength_Main + batch_idx)

    for n_start in range(main_start, main_end, BLOCK_N):
        # Skip entire block if beyond valid topk range
        should_compute = not HAS_TOPK_LENGTH_MAIN or n_start < topk_len
        if should_compute:
            offs_n = n_start + tl.arange(0, BLOCK_N)
            mask_n = offs_n < main_end

            idx_ptrs = (
                Indices_Main + pid_t * stride_idx_main_t + offs_n * stride_idx_main_k
            )
            indices = tl.load(idx_ptrs, mask=mask_n, other=-1)

            is_invalid = indices == -1
            if HAS_TOPK_LENGTH_MAIN:
                is_invalid = is_invalid | (offs_n >= topk_len)

            valid = mask_n & ~is_invalid
            indices_clamped = tl.maximum(indices, 0)

            block_idx = indices_clamped // block_size_main
            offset_in_block = indices_clamped % block_size_main

            block_idx_64 = block_idx.to(tl.int64)
            offset_in_block_64 = offset_in_block.to(tl.int64)

            kv_block_base = KV_Cache_Main + block_idx_64 * stride_kv_block_main_64
            nope_rope_offset = offset_in_block_64 * BYTES_PER_TOKEN_DATA
            scale_base_offset = (
                block_size_main * BYTES_PER_TOKEN_DATA
                + offset_in_block_64 * BYTES_PER_TOKEN_SCALE
            )

            valid_2d = valid[:, None]

            acc_0, acc_1, acc_2, acc_3, acc_4, acc_5, acc_6, acc_7, m_i, l_i = (
                _process_kv_block_aggressive(
                    kv_block_base,
                    nope_rope_offset,
                    scale_base_offset,
                    valid,
                    valid_2d,
                    q_0,
                    q_1,
                    q_2,
                    q_3,
                    q_4,
                    q_5,
                    q_6,
                    q_7,
                    acc_0,
                    acc_1,
                    acc_2,
                    acc_3,
                    acc_4,
                    acc_5,
                    acc_6,
                    acc_7,
                    m_i,
                    l_i,
                    offs_tile,
                    sm_scale,
                    TILE_SIZE,
                    D_NOPE,
                    LOG2E,
                    BLOCK_H,
                    BLOCK_N,
                    LEAN=LEAN_SPLIT,
                )
            )

    # Process EXTRA scope portion (indices topk_main to topk_main+topk_extra-1)
    extra_global_start = tl.maximum(k_start, topk_main)
    extra_global_end = k_end

    # Early-exit: pre-load topk_len and skip invalid blocks
    if HAS_TOPK_LENGTH_EXTRA:
        topk_len = tl.load(TopkLength_Extra + batch_idx)

    for n_global in range(extra_global_start, extra_global_end, BLOCK_N):
        # Skip entire block if beyond valid topk range
        should_compute = not HAS_TOPK_LENGTH_EXTRA or (n_global - topk_main) < topk_len
        if should_compute:
            offs_n_local = (n_global - topk_main) + tl.arange(0, BLOCK_N)
            offs_n_global = n_global + tl.arange(0, BLOCK_N)
            mask_n = offs_n_global < extra_global_end

            idx_ptrs = (
                Indices_Extra
                + pid_t * stride_idx_extra_t
                + offs_n_local * stride_idx_extra_k
            )
            indices = tl.load(idx_ptrs, mask=mask_n, other=-1)

            is_invalid = indices == -1
            if HAS_TOPK_LENGTH_EXTRA:
                is_invalid = is_invalid | (offs_n_local >= topk_len)

            valid = mask_n & ~is_invalid
            indices_clamped = tl.maximum(indices, 0)

            block_idx = indices_clamped // block_size_extra
            offset_in_block = indices_clamped % block_size_extra

            block_idx_64 = block_idx.to(tl.int64)
            offset_in_block_64 = offset_in_block.to(tl.int64)

            kv_block_base = KV_Cache_Extra + block_idx_64 * stride_kv_block_extra_64
            nope_rope_offset = offset_in_block_64 * BYTES_PER_TOKEN_DATA
            scale_base_offset = (
                block_size_extra * BYTES_PER_TOKEN_DATA
                + offset_in_block_64 * BYTES_PER_TOKEN_SCALE
            )

            valid_2d = valid[:, None]

            acc_0, acc_1, acc_2, acc_3, acc_4, acc_5, acc_6, acc_7, m_i, l_i = (
                _process_kv_block_aggressive(
                    kv_block_base,
                    nope_rope_offset,
                    scale_base_offset,
                    valid,
                    valid_2d,
                    q_0,
                    q_1,
                    q_2,
                    q_3,
                    q_4,
                    q_5,
                    q_6,
                    q_7,
                    acc_0,
                    acc_1,
                    acc_2,
                    acc_3,
                    acc_4,
                    acc_5,
                    acc_6,
                    acc_7,
                    m_i,
                    l_i,
                    offs_tile,
                    sm_scale,
                    TILE_SIZE,
                    D_NOPE,
                    LOG2E,
                    BLOCK_H,
                    BLOCK_N,
                    LEAN=LEAN_SPLIT,
                )
            )

    # Finalize: compute partial LSE and store partial output
    lse = m_i + tl.math.log2(tl.where(l_i == 0.0, 1.0, l_i)) / LOG2E
    is_lonely_q = l_i == 0.0

    output_scale = tl.where(l_i == 0.0, 0.0, 1.0 / l_i)

    acc_0 = tl.where(is_lonely_q[:, None], 0.0, acc_0 * output_scale[:, None])
    acc_1 = tl.where(is_lonely_q[:, None], 0.0, acc_1 * output_scale[:, None])
    acc_2 = tl.where(is_lonely_q[:, None], 0.0, acc_2 * output_scale[:, None])
    acc_3 = tl.where(is_lonely_q[:, None], 0.0, acc_3 * output_scale[:, None])
    acc_4 = tl.where(is_lonely_q[:, None], 0.0, acc_4 * output_scale[:, None])
    acc_5 = tl.where(is_lonely_q[:, None], 0.0, acc_5 * output_scale[:, None])
    acc_6 = tl.where(is_lonely_q[:, None], 0.0, acc_6 * output_scale[:, None])
    acc_7 = tl.where(is_lonely_q[:, None], 0.0, acc_7 * output_scale[:, None])
    lse = tl.where(is_lonely_q, float("+inf"), lse)

    # Store partial output
    stride_po_s_64 = tl.cast(stride_po_s, tl.int64)
    stride_po_t_64 = tl.cast(stride_po_t, tl.int64)
    po_base = PartialOutput + pid_k * stride_po_s_64 + pid_t_64 * stride_po_t_64

    # Store partial output as float32 for better precision in combine kernel
    row_ptrs = po_base + offs_h[:, None] * stride_po_h

    tl.store(row_ptrs + offs_tile[None, :] * stride_po_d, acc_0, mask=mask_h[:, None])
    tl.store(
        row_ptrs + (TILE_SIZE + offs_tile[None, :]) * stride_po_d,
        acc_1,
        mask=mask_h[:, None],
    )
    tl.store(
        row_ptrs + (2 * TILE_SIZE + offs_tile[None, :]) * stride_po_d,
        acc_2,
        mask=mask_h[:, None],
    )
    tl.store(
        row_ptrs + (3 * TILE_SIZE + offs_tile[None, :]) * stride_po_d,
        acc_3,
        mask=mask_h[:, None],
    )
    tl.store(
        row_ptrs + (4 * TILE_SIZE + offs_tile[None, :]) * stride_po_d,
        acc_4,
        mask=mask_h[:, None],
    )
    tl.store(
        row_ptrs + (5 * TILE_SIZE + offs_tile[None, :]) * stride_po_d,
        acc_5,
        mask=mask_h[:, None],
    )
    tl.store(
        row_ptrs + (6 * TILE_SIZE + offs_tile[None, :]) * stride_po_d,
        acc_6,
        mask=mask_h[:, None],
    )
    tl.store(
        row_ptrs + (7 * TILE_SIZE + offs_tile[None, :]) * stride_po_d,
        acc_7,
        mask=mask_h[:, None],
    )

    # Store partial LSE
    stride_plse_s_64 = tl.cast(stride_plse_s, tl.int64)
    stride_plse_t_64 = tl.cast(stride_plse_t, tl.int64)
    lse_ptrs = (
        PartialLSE
        + pid_k * stride_plse_s_64
        + pid_t_64 * stride_plse_t_64
        + offs_h * stride_plse_h
    )
    tl.store(lse_ptrs, lse, mask=mask_h)


def fused_gather_attn_decode_dsv4_dual_scope(
    q: torch.Tensor,
    kv_cache_main: torch.Tensor,
    indices_main: torch.Tensor,
    block_size_main: int,
    kv_cache_extra: torch.Tensor,
    indices_extra: torch.Tensor,
    block_size_extra: int,
    sm_scale: float,
    topk_length_main: Optional[torch.Tensor] = None,
    topk_length_extra: Optional[torch.Tensor] = None,
    attn_sink: Optional[torch.Tensor] = None,
    s_q: int = 1,
    force_no_splitk: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Fused gather+dequant+attention for DSV4 with dual scope (main + extra).
    Uses Split-K optimization for large total_topk (>= SPLITK_TOPK_THRESHOLD).

    Args:
        q: Query tensor [total_tokens, h_q, d_qk]
        kv_cache_main: Quantized main KV cache
        indices_main: Main KV indices [total_tokens, topk_main]
        block_size_main: Block size for main KV cache
        kv_cache_extra: Quantized extra KV cache
        indices_extra: Extra KV indices [total_tokens, topk_extra]
        block_size_extra: Block size for extra KV cache
        sm_scale: Softmax scale
        topk_length_main: Optional per-batch topk length for main [b]
        topk_length_extra: Optional per-batch topk length for extra [b]
        attn_sink: Optional attention sink values [h_q]
        s_q: Sequence length per batch
        force_no_splitk: If True, skip split-K and use the non-splitk kernel
            directly. Used by the dispatch layer for large batch prefill where
            the non-splitk fused kernel avoids intermediate buffer allocation.

    Returns:
        output: Attention output [total_tokens, h_q, d_v]
        lse: Log-sum-exp values [total_tokens, h_q]
    """
    total_tokens, h_q, d_qk = q.shape
    topk_main = indices_main.shape[1]
    topk_extra = indices_extra.shape[1]
    total_topk = topk_main + topk_extra
    d_v = DSV4_D_V
    device = q.device

    # Prepare main KV cache
    kv_uint8_main = kv_cache_main.view(torch.uint8)
    num_blocks_main = kv_cache_main.shape[0]
    stride_kv_block_main = kv_uint8_main.stride(0)
    kv_flat_main = kv_uint8_main.reshape(num_blocks_main, -1)

    # Prepare extra KV cache
    kv_uint8_extra = kv_cache_extra.view(torch.uint8)
    num_blocks_extra = kv_cache_extra.shape[0]
    stride_kv_block_extra = kv_uint8_extra.stride(0)
    kv_flat_extra = kv_uint8_extra.reshape(num_blocks_extra, -1)

    if q.dtype != torch.bfloat16 or not q.is_contiguous():
        q = q.to(torch.bfloat16).contiguous()

    if not indices_main.is_contiguous():
        indices_main = indices_main.contiguous()
    if not indices_extra.is_contiguous():
        indices_extra = indices_extra.contiguous()

    kv_cache_size_main = stride_kv_block_main * num_blocks_main
    kv_cache_size_extra = stride_kv_block_extra * num_blocks_extra
    disable_buffer_ops = (
        kv_cache_size_main > BUFFER_OPS_DISABLE_THRESHOLD
        or kv_cache_size_extra > BUFFER_OPS_DISABLE_THRESHOLD
    )

    split_k = (
        0
        if force_no_splitk
        else _decide_splitk_dual_scope(total_tokens, h_q, total_topk)
    )
    if split_k > 0:
        topk_per_split = (total_topk + split_k - 1) // split_k

        partial_output = torch.empty(
            split_k, total_tokens, h_q, d_v, dtype=torch.float32, device=device
        )
        partial_lse = torch.empty(
            split_k, total_tokens, h_q, dtype=torch.float32, device=device
        )
        output = torch.empty(
            total_tokens, h_q, d_v, dtype=torch.bfloat16, device=device
        )
        lse = torch.empty(total_tokens, h_q, dtype=torch.float32, device=device)

        topk_length_main_tensor = (
            topk_length_main if topk_length_main is not None else lse[:1, 0]
        )
        topk_length_extra_tensor = (
            topk_length_extra if topk_length_extra is not None else lse[:1, 0]
        )
        attn_sink_tensor = attn_sink if attn_sink is not None else lse[0, :]

        grid_splitk = lambda meta: (
            triton.cdiv(h_q, meta["BLOCK_H"]),
            total_tokens,
            split_k,
        )

        def run_splitk_kernel():
            _fused_gather_attn_dsv4_dual_scope_splitk_kernel[grid_splitk](
                q,
                kv_flat_main,
                indices_main,
                topk_length_main_tensor,
                kv_flat_extra,
                indices_extra,
                topk_length_extra_tensor,
                partial_output,
                partial_lse,
                sm_scale,
                total_tokens,
                _bucket_total_tokens(total_tokens),
                h_q,
                topk_main,
                num_blocks_main,
                block_size_main,
                topk_extra,
                num_blocks_extra,
                block_size_extra,
                s_q,
                topk_per_split,
                q.stride(0),
                q.stride(1),
                q.stride(2),
                stride_kv_block_main,
                stride_kv_block_extra,
                indices_main.stride(0),
                indices_main.stride(1),
                indices_extra.stride(0),
                indices_extra.stride(1),
                partial_output.stride(0),
                partial_output.stride(1),
                partial_output.stride(2),
                partial_output.stride(3),
                partial_lse.stride(0),
                partial_lse.stride(1),
                partial_lse.stride(2),
                HAS_TOPK_LENGTH_MAIN=topk_length_main is not None,
                HAS_TOPK_LENGTH_EXTRA=topk_length_extra is not None,
                LEAN_SPLIT=PREFILL_LEAN and total_tokens > 256,
            )

        if disable_buffer_ops:
            with triton.knobs.amd.scope():
                triton.knobs.amd.use_buffer_ops = False
                run_splitk_kernel()
        else:
            run_splitk_kernel()

        # Use appropriate combine kernel based on split_k
        if split_k == 8:
            grid_combine = lambda meta: (
                total_tokens,
                triton.cdiv(h_q, meta["BLOCK_H"]),
            )
            _combine_splitk_kernel_8_optimized[grid_combine](
                partial_output,
                partial_lse,
                attn_sink_tensor,
                output,
                lse,
                total_tokens,
                _bucket_total_tokens(total_tokens),
                h_q,
                d_v,
                partial_output.stride(0),
                partial_output.stride(1),
                partial_output.stride(2),
                partial_output.stride(3),
                partial_lse.stride(0),
                partial_lse.stride(1),
                partial_lse.stride(2),
                output.stride(0),
                output.stride(1),
                output.stride(2),
                lse.stride(0),
                lse.stride(1),
                HAS_ATTN_SINK=attn_sink is not None,
            )
        else:
            BLOCK_H_COMBINE = 16
            BLOCK_D_COMBINE = 128
            grid_combine = (total_tokens, triton.cdiv(h_q, BLOCK_H_COMBINE))

            if split_k == 2:
                combine_kernel = _combine_splitk_kernel_2
            elif split_k == 4:
                combine_kernel = _combine_splitk_kernel
            else:
                raise ValueError(f"Unsupported split_k: {split_k}")

            combine_kernel[grid_combine](
                partial_output,
                partial_lse,
                attn_sink_tensor,
                output,
                lse,
                total_tokens,
                _bucket_total_tokens(total_tokens),
                h_q,
                d_v,
                partial_output.stride(0),
                partial_output.stride(1),
                partial_output.stride(2),
                partial_output.stride(3),
                partial_lse.stride(0),
                partial_lse.stride(1),
                partial_lse.stride(2),
                output.stride(0),
                output.stride(1),
                output.stride(2),
                lse.stride(0),
                lse.stride(1),
                HAS_ATTN_SINK=attn_sink is not None,
                BLOCK_H=BLOCK_H_COMBINE,
                BLOCK_D=BLOCK_D_COMBINE,
                num_warps=4,
                num_stages=1,
            )

        return output, lse

    # Use original kernel for smaller total_topk
    output = torch.empty(total_tokens, h_q, d_v, dtype=torch.bfloat16, device=device)
    lse = torch.empty(total_tokens, h_q, dtype=torch.float32, device=device)

    topk_length_main_tensor = (
        topk_length_main if topk_length_main is not None else lse[:1, 0]
    )
    topk_length_extra_tensor = (
        topk_length_extra if topk_length_extra is not None else lse[:1, 0]
    )
    attn_sink_tensor = attn_sink if attn_sink is not None else lse[0, :]

    grid = lambda meta: (triton.cdiv(h_q, meta["BLOCK_H"]), total_tokens)

    def run_kernel():
        _fused_gather_attn_dsv4_dual_scope_kernel[grid](
            q,
            kv_flat_main,
            indices_main,
            topk_length_main_tensor,
            kv_flat_extra,
            indices_extra,
            topk_length_extra_tensor,
            attn_sink_tensor,
            output,
            lse,
            sm_scale,
            total_tokens,
            _bucket_total_tokens(total_tokens),
            h_q,
            topk_main,
            num_blocks_main,
            block_size_main,
            topk_extra,
            num_blocks_extra,
            block_size_extra,
            s_q,
            q.stride(0),
            q.stride(1),
            q.stride(2),
            stride_kv_block_main,
            stride_kv_block_extra,
            indices_main.stride(0),
            indices_main.stride(1),
            indices_extra.stride(0),
            indices_extra.stride(1),
            output.stride(0),
            output.stride(1),
            output.stride(2),
            lse.stride(0),
            lse.stride(1),
            HAS_TOPK_LENGTH_MAIN=topk_length_main is not None,
            HAS_TOPK_LENGTH_EXTRA=topk_length_extra is not None,
            HAS_ATTN_SINK=attn_sink is not None,
        )

    if disable_buffer_ops:
        with triton.knobs.amd.scope():
            triton.knobs.amd.use_buffer_ops = False
            run_kernel()
    else:
        run_kernel()

    return output, lse


# ============================================================================
# Split-K Optimization for Large TopK (>= 8192)
# ============================================================================
SPLITK_TOPK_THRESHOLD = 8192


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_H": 16, "BLOCK_N": 16}, num_warps=4, num_stages=1),
        triton.Config({"BLOCK_H": 16, "BLOCK_N": 32}, num_warps=4, num_stages=1),
        triton.Config({"BLOCK_H": 16, "BLOCK_N": 64}, num_warps=4, num_stages=1),
        triton.Config({"BLOCK_H": 64, "BLOCK_N": 16}, num_warps=4, num_stages=1),
        triton.Config({"BLOCK_H": 64, "BLOCK_N": 32}, num_warps=4, num_stages=1),
        triton.Config({"BLOCK_H": 64, "BLOCK_N": 64}, num_warps=4, num_stages=1),
        triton.Config({"BLOCK_H": 128, "BLOCK_N": 16}, num_warps=4, num_stages=1),
        triton.Config({"BLOCK_H": 128, "BLOCK_N": 32}, num_warps=4, num_stages=1),
        triton.Config({"BLOCK_H": 64, "BLOCK_N": 32}, num_warps=8, num_stages=1),
        triton.Config({"BLOCK_H": 128, "BLOCK_N": 32}, num_warps=8, num_stages=1),
    ],
    key=["total_tokens_bucket", "h_q", "topk_per_split"],
)
@triton.jit
def _fused_gather_attn_dsv4_splitk_kernel(
    Q,
    KV_Cache,
    Indices,
    TopkLength,
    PartialOutput,
    PartialLSE,
    sm_scale,
    total_tokens,
    total_tokens_bucket,
    h_q,
    topk,
    num_blocks,
    block_size,
    s_q,
    topk_per_split,
    stride_q_t,
    stride_q_h,
    stride_q_d,
    stride_kv_block,
    stride_idx_t,
    stride_idx_k,
    stride_po_s,
    stride_po_t,
    stride_po_h,
    stride_po_d,
    stride_plse_s,
    stride_plse_t,
    stride_plse_h,
    HAS_TOPK_LENGTH: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Split-K fused gather+dequant+attention kernel for DSV4."""
    LOG2E: tl.constexpr = 1.4426950408889634
    D_NOPE: tl.constexpr = 448
    TILE_SIZE: tl.constexpr = 64
    BYTES_PER_TOKEN_DATA: tl.constexpr = 576
    BYTES_PER_TOKEN_SCALE: tl.constexpr = 8

    pid_h = tl.program_id(0)
    pid_t = tl.program_id(1)
    pid_k = tl.program_id(2)
    pid_t_64 = pid_t.to(tl.int64)

    NEG_INF = float("-inf")

    offs_h = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    mask_h = offs_h < h_q

    k_start = pid_k * topk_per_split
    k_end = tl.minimum(k_start + topk_per_split, topk)

    m_i = tl.full([BLOCK_H], NEG_INF, dtype=tl.float32)
    l_i = tl.zeros([BLOCK_H], dtype=tl.float32)

    acc_0 = tl.zeros([BLOCK_H, TILE_SIZE], dtype=tl.float32)
    acc_1 = tl.zeros([BLOCK_H, TILE_SIZE], dtype=tl.float32)
    acc_2 = tl.zeros([BLOCK_H, TILE_SIZE], dtype=tl.float32)
    acc_3 = tl.zeros([BLOCK_H, TILE_SIZE], dtype=tl.float32)
    acc_4 = tl.zeros([BLOCK_H, TILE_SIZE], dtype=tl.float32)
    acc_5 = tl.zeros([BLOCK_H, TILE_SIZE], dtype=tl.float32)
    acc_6 = tl.zeros([BLOCK_H, TILE_SIZE], dtype=tl.float32)
    acc_7 = tl.zeros([BLOCK_H, TILE_SIZE], dtype=tl.float32)

    stride_q_t_64 = tl.cast(stride_q_t, tl.int64)
    q_base = Q + pid_t_64 * stride_q_t_64

    batch_idx = pid_t // s_q
    offs_tile = tl.arange(0, TILE_SIZE)

    q_row_base = q_base + offs_h[:, None] * stride_q_h
    q_0 = tl.load(
        q_row_base + offs_tile[None, :] * stride_q_d, mask=mask_h[:, None], other=0.0
    ).to(tl.bfloat16)
    q_1 = tl.load(
        q_row_base + (TILE_SIZE + offs_tile[None, :]) * stride_q_d,
        mask=mask_h[:, None],
        other=0.0,
    ).to(tl.bfloat16)
    q_2 = tl.load(
        q_row_base + (2 * TILE_SIZE + offs_tile[None, :]) * stride_q_d,
        mask=mask_h[:, None],
        other=0.0,
    ).to(tl.bfloat16)
    q_3 = tl.load(
        q_row_base + (3 * TILE_SIZE + offs_tile[None, :]) * stride_q_d,
        mask=mask_h[:, None],
        other=0.0,
    ).to(tl.bfloat16)
    q_4 = tl.load(
        q_row_base + (4 * TILE_SIZE + offs_tile[None, :]) * stride_q_d,
        mask=mask_h[:, None],
        other=0.0,
    ).to(tl.bfloat16)
    q_5 = tl.load(
        q_row_base + (5 * TILE_SIZE + offs_tile[None, :]) * stride_q_d,
        mask=mask_h[:, None],
        other=0.0,
    ).to(tl.bfloat16)
    q_6 = tl.load(
        q_row_base + (6 * TILE_SIZE + offs_tile[None, :]) * stride_q_d,
        mask=mask_h[:, None],
        other=0.0,
    ).to(tl.bfloat16)
    q_7 = tl.load(
        q_row_base + (7 * TILE_SIZE + offs_tile[None, :]) * stride_q_d,
        mask=mask_h[:, None],
        other=0.0,
    ).to(tl.bfloat16)

    stride_kv_block_64 = tl.cast(stride_kv_block, tl.int64)

    # Early-exit: pre-load topk_len and skip invalid blocks
    if HAS_TOPK_LENGTH:
        topk_len = tl.load(TopkLength + batch_idx)

    for n_start in range(k_start, k_end, BLOCK_N):
        # Skip entire block if beyond valid topk range
        should_compute = not HAS_TOPK_LENGTH or n_start < topk_len
        if should_compute:
            offs_n = n_start + tl.arange(0, BLOCK_N)
            mask_n = offs_n < k_end

            idx_ptrs = Indices + pid_t * stride_idx_t + offs_n * stride_idx_k
            indices = tl.load(idx_ptrs, mask=mask_n, other=-1)

            is_invalid = indices == -1
            if HAS_TOPK_LENGTH:
                is_invalid = is_invalid | (offs_n >= topk_len)

            valid = mask_n & ~is_invalid
            indices_clamped = tl.maximum(indices, 0)

            block_idx = indices_clamped // block_size
            offset_in_block = indices_clamped % block_size

            block_idx_64 = block_idx.to(tl.int64)
            offset_in_block_64 = offset_in_block.to(tl.int64)

            kv_block_base = KV_Cache + block_idx_64 * stride_kv_block_64
            nope_rope_offset = offset_in_block_64 * BYTES_PER_TOKEN_DATA
            scale_base_offset = (
                block_size * BYTES_PER_TOKEN_DATA
                + offset_in_block_64 * BYTES_PER_TOKEN_SCALE
            )

            valid_2d = valid[:, None]

            # Use helper function for KV processing
            acc_0, acc_1, acc_2, acc_3, acc_4, acc_5, acc_6, acc_7, m_i, l_i = (
                _process_kv_block_aggressive(
                    kv_block_base,
                    nope_rope_offset,
                    scale_base_offset,
                    valid,
                    valid_2d,
                    q_0,
                    q_1,
                    q_2,
                    q_3,
                    q_4,
                    q_5,
                    q_6,
                    q_7,
                    acc_0,
                    acc_1,
                    acc_2,
                    acc_3,
                    acc_4,
                    acc_5,
                    acc_6,
                    acc_7,
                    m_i,
                    l_i,
                    offs_tile,
                    sm_scale,
                    TILE_SIZE,
                    D_NOPE,
                    LOG2E,
                    BLOCK_H,
                    BLOCK_N,
                )
            )

    lse = m_i + tl.math.log2(tl.where(l_i == 0.0, 1.0, l_i)) / LOG2E
    is_lonely_q = l_i == 0.0

    output_scale = tl.where(l_i == 0.0, 0.0, 1.0 / l_i)
    acc_0 = tl.where(is_lonely_q[:, None], 0.0, acc_0 * output_scale[:, None])
    acc_1 = tl.where(is_lonely_q[:, None], 0.0, acc_1 * output_scale[:, None])
    acc_2 = tl.where(is_lonely_q[:, None], 0.0, acc_2 * output_scale[:, None])
    acc_3 = tl.where(is_lonely_q[:, None], 0.0, acc_3 * output_scale[:, None])
    acc_4 = tl.where(is_lonely_q[:, None], 0.0, acc_4 * output_scale[:, None])
    acc_5 = tl.where(is_lonely_q[:, None], 0.0, acc_5 * output_scale[:, None])
    acc_6 = tl.where(is_lonely_q[:, None], 0.0, acc_6 * output_scale[:, None])
    acc_7 = tl.where(is_lonely_q[:, None], 0.0, acc_7 * output_scale[:, None])
    lse = tl.where(is_lonely_q, float("+inf"), lse)

    stride_po_s_64 = tl.cast(stride_po_s, tl.int64)
    stride_po_t_64 = tl.cast(stride_po_t, tl.int64)
    po_base = PartialOutput + pid_k * stride_po_s_64 + pid_t_64 * stride_po_t_64
    row_ptrs = po_base + offs_h[:, None] * stride_po_h

    # Store partial output as float32 for better precision in combine kernel
    tl.store(row_ptrs + offs_tile[None, :] * stride_po_d, acc_0, mask=mask_h[:, None])
    tl.store(
        row_ptrs + (TILE_SIZE + offs_tile[None, :]) * stride_po_d,
        acc_1,
        mask=mask_h[:, None],
    )
    tl.store(
        row_ptrs + (2 * TILE_SIZE + offs_tile[None, :]) * stride_po_d,
        acc_2,
        mask=mask_h[:, None],
    )
    tl.store(
        row_ptrs + (3 * TILE_SIZE + offs_tile[None, :]) * stride_po_d,
        acc_3,
        mask=mask_h[:, None],
    )
    tl.store(
        row_ptrs + (4 * TILE_SIZE + offs_tile[None, :]) * stride_po_d,
        acc_4,
        mask=mask_h[:, None],
    )
    tl.store(
        row_ptrs + (5 * TILE_SIZE + offs_tile[None, :]) * stride_po_d,
        acc_5,
        mask=mask_h[:, None],
    )
    tl.store(
        row_ptrs + (6 * TILE_SIZE + offs_tile[None, :]) * stride_po_d,
        acc_6,
        mask=mask_h[:, None],
    )
    tl.store(
        row_ptrs + (7 * TILE_SIZE + offs_tile[None, :]) * stride_po_d,
        acc_7,
        mask=mask_h[:, None],
    )

    stride_plse_s_64 = tl.cast(stride_plse_s, tl.int64)
    stride_plse_t_64 = tl.cast(stride_plse_t, tl.int64)
    plse_ptrs = (
        PartialLSE
        + pid_k * stride_plse_s_64
        + pid_t_64 * stride_plse_t_64
        + offs_h * stride_plse_h
    )
    tl.store(plse_ptrs, lse, mask=mask_h)


@triton.jit
def _combine_splitk_kernel(
    PartialOutput,
    PartialLSE,
    AttnSink,
    Output,
    LSE,
    total_tokens,
    total_tokens_bucket,
    h_q,
    d_v,
    stride_po_s,
    stride_po_t,
    stride_po_h,
    stride_po_d,
    stride_plse_s,
    stride_plse_t,
    stride_plse_h,
    stride_o_t,
    stride_o_h,
    stride_o_d,
    stride_lse_t,
    stride_lse_h,
    HAS_ATTN_SINK: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """Combine partial results from split-K kernel (SPLIT_K=4)."""
    LOG2E: tl.constexpr = 1.4426950408889634
    NEG_INF = float("-inf")
    POS_INF = float("+inf")
    INF_THRESHOLD = 1e30

    pid_t = tl.program_id(0)
    pid_h = tl.program_id(1)
    pid_t_64 = pid_t.to(tl.int64)

    offs_h = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    mask_h = offs_h < h_q
    offs_d = tl.arange(0, BLOCK_D)

    stride_plse_s_64 = tl.cast(stride_plse_s, tl.int64)
    stride_plse_t_64 = tl.cast(stride_plse_t, tl.int64)

    lse_0 = tl.load(
        PartialLSE
        + 0 * stride_plse_s_64
        + pid_t_64 * stride_plse_t_64
        + offs_h * stride_plse_h,
        mask=mask_h,
        other=POS_INF,
    )
    lse_1 = tl.load(
        PartialLSE
        + 1 * stride_plse_s_64
        + pid_t_64 * stride_plse_t_64
        + offs_h * stride_plse_h,
        mask=mask_h,
        other=POS_INF,
    )
    lse_2 = tl.load(
        PartialLSE
        + 2 * stride_plse_s_64
        + pid_t_64 * stride_plse_t_64
        + offs_h * stride_plse_h,
        mask=mask_h,
        other=POS_INF,
    )
    lse_3 = tl.load(
        PartialLSE
        + 3 * stride_plse_s_64
        + pid_t_64 * stride_plse_t_64
        + offs_h * stride_plse_h,
        mask=mask_h,
        other=POS_INF,
    )

    lse_0_valid = tl.abs(lse_0) < INF_THRESHOLD
    lse_1_valid = tl.abs(lse_1) < INF_THRESHOLD
    lse_2_valid = tl.abs(lse_2) < INF_THRESHOLD
    lse_3_valid = tl.abs(lse_3) < INF_THRESHOLD

    lse_0_safe = tl.where(lse_0_valid, lse_0, NEG_INF)
    lse_1_safe = tl.where(lse_1_valid, lse_1, NEG_INF)
    lse_2_safe = tl.where(lse_2_valid, lse_2, NEG_INF)
    lse_3_safe = tl.where(lse_3_valid, lse_3, NEG_INF)

    max_lse = tl.maximum(
        tl.maximum(lse_0_safe, lse_1_safe), tl.maximum(lse_2_safe, lse_3_safe)
    )

    exp_0 = tl.where(lse_0_valid, tl.math.exp2((lse_0_safe - max_lse) * LOG2E), 0.0)
    exp_1 = tl.where(lse_1_valid, tl.math.exp2((lse_1_safe - max_lse) * LOG2E), 0.0)
    exp_2 = tl.where(lse_2_valid, tl.math.exp2((lse_2_safe - max_lse) * LOG2E), 0.0)
    exp_3 = tl.where(lse_3_valid, tl.math.exp2((lse_3_safe - max_lse) * LOG2E), 0.0)

    sum_exp = exp_0 + exp_1 + exp_2 + exp_3
    all_invalid = sum_exp == 0.0
    sum_exp_safe = tl.where(all_invalid, 1.0, sum_exp)

    combined_lse = max_lse + tl.math.log2(sum_exp_safe) / LOG2E
    combined_lse = tl.where(all_invalid, POS_INF, combined_lse)

    if HAS_ATTN_SINK:
        attn_sink_vals = tl.load(AttnSink + offs_h, mask=mask_h, other=0.0)
        is_lonely = combined_lse > INF_THRESHOLD
        lse_safe_for_sink = tl.where(is_lonely, 0.0, combined_lse)
        diff = attn_sink_vals - lse_safe_for_sink
        diff_clamped = tl.minimum(tl.maximum(diff, -100.0), 100.0)
        exp_diff = tl.math.exp2(diff_clamped * LOG2E)
        exp_diff = tl.where(is_lonely, 0.0, exp_diff)
        denominator = 1.0 + exp_diff
        sink_scale = 1.0 / denominator
        sink_scale = tl.where(is_lonely, 1.0, sink_scale)

        scale_0 = (exp_0 / sum_exp_safe) * sink_scale
        scale_1 = (exp_1 / sum_exp_safe) * sink_scale
        scale_2 = (exp_2 / sum_exp_safe) * sink_scale
        scale_3 = (exp_3 / sum_exp_safe) * sink_scale
    else:
        scale_0 = exp_0 / sum_exp_safe
        scale_1 = exp_1 / sum_exp_safe
        scale_2 = exp_2 / sum_exp_safe
        scale_3 = exp_3 / sum_exp_safe

    scale_0 = tl.where(all_invalid, 0.0, scale_0)
    scale_1 = tl.where(all_invalid, 0.0, scale_1)
    scale_2 = tl.where(all_invalid, 0.0, scale_2)
    scale_3 = tl.where(all_invalid, 0.0, scale_3)

    stride_po_s_64 = tl.cast(stride_po_s, tl.int64)
    stride_po_t_64 = tl.cast(stride_po_t, tl.int64)

    po_base_0 = (
        PartialOutput
        + 0 * stride_po_s_64
        + pid_t_64 * stride_po_t_64
        + offs_h[:, None] * stride_po_h
    )
    po_base_1 = (
        PartialOutput
        + 1 * stride_po_s_64
        + pid_t_64 * stride_po_t_64
        + offs_h[:, None] * stride_po_h
    )
    po_base_2 = (
        PartialOutput
        + 2 * stride_po_s_64
        + pid_t_64 * stride_po_t_64
        + offs_h[:, None] * stride_po_h
    )
    po_base_3 = (
        PartialOutput
        + 3 * stride_po_s_64
        + pid_t_64 * stride_po_t_64
        + offs_h[:, None] * stride_po_h
    )

    stride_o_t_64 = tl.cast(stride_o_t, tl.int64)
    o_base = Output + pid_t_64 * stride_o_t_64 + offs_h[:, None] * stride_o_h

    for d_idx in range(4):
        d_offs = d_idx * BLOCK_D + offs_d[None, :]
        po_0 = tl.load(
            po_base_0 + d_offs * stride_po_d, mask=mask_h[:, None], other=0.0
        )
        po_1 = tl.load(
            po_base_1 + d_offs * stride_po_d, mask=mask_h[:, None], other=0.0
        )
        po_2 = tl.load(
            po_base_2 + d_offs * stride_po_d, mask=mask_h[:, None], other=0.0
        )
        po_3 = tl.load(
            po_base_3 + d_offs * stride_po_d, mask=mask_h[:, None], other=0.0
        )
        combined = (
            scale_0[:, None] * po_0
            + scale_1[:, None] * po_1
            + scale_2[:, None] * po_2
            + scale_3[:, None] * po_3
        )
        tl.store(
            o_base + d_offs * stride_o_d, combined.to(tl.bfloat16), mask=mask_h[:, None]
        )

    stride_lse_t_64 = tl.cast(stride_lse_t, tl.int64)
    lse_ptrs = LSE + pid_t_64 * stride_lse_t_64 + offs_h * stride_lse_h
    tl.store(lse_ptrs, combined_lse, mask=mask_h)


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_H": 16, "BLOCK_D": 512}, num_warps=4, num_stages=1),
        triton.Config({"BLOCK_H": 16, "BLOCK_D": 512}, num_warps=8, num_stages=1),
        triton.Config({"BLOCK_H": 32, "BLOCK_D": 512}, num_warps=8, num_stages=1),
        triton.Config({"BLOCK_H": 64, "BLOCK_D": 512}, num_warps=8, num_stages=1),
    ],
    key=["total_tokens_bucket", "h_q", "d_v"],
)
@triton.jit
def _combine_splitk_kernel_8_optimized(
    PartialOutput,
    PartialLSE,
    AttnSink,
    Output,
    LSE,
    total_tokens,
    total_tokens_bucket,
    h_q,
    d_v,
    stride_po_s,
    stride_po_t,
    stride_po_h,
    stride_po_d,
    stride_plse_s,
    stride_plse_t,
    stride_plse_h,
    stride_o_t,
    stride_o_h,
    stride_o_d,
    stride_lse_t,
    stride_lse_h,
    HAS_ATTN_SINK: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """Optimized combine kernel for split-K=8 with autotuning for BLOCK_H."""
    LOG2E: tl.constexpr = 1.4426950408889634
    NEG_INF = float("-inf")
    POS_INF = float("+inf")
    INF_THRESHOLD = 1e30

    pid_t = tl.program_id(0)
    pid_h = tl.program_id(1)
    pid_t_64 = pid_t.to(tl.int64)

    offs_h = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    mask_h = offs_h < h_q
    offs_d = tl.arange(0, BLOCK_D)

    stride_plse_s_64 = tl.cast(stride_plse_s, tl.int64)
    stride_plse_t_64 = tl.cast(stride_plse_t, tl.int64)

    # Load all 8 LSE values
    lse_base = PartialLSE + pid_t_64 * stride_plse_t_64 + offs_h * stride_plse_h
    lse_0 = tl.load(lse_base + 0 * stride_plse_s_64, mask=mask_h, other=POS_INF)
    lse_1 = tl.load(lse_base + 1 * stride_plse_s_64, mask=mask_h, other=POS_INF)
    lse_2 = tl.load(lse_base + 2 * stride_plse_s_64, mask=mask_h, other=POS_INF)
    lse_3 = tl.load(lse_base + 3 * stride_plse_s_64, mask=mask_h, other=POS_INF)
    lse_4 = tl.load(lse_base + 4 * stride_plse_s_64, mask=mask_h, other=POS_INF)
    lse_5 = tl.load(lse_base + 5 * stride_plse_s_64, mask=mask_h, other=POS_INF)
    lse_6 = tl.load(lse_base + 6 * stride_plse_s_64, mask=mask_h, other=POS_INF)
    lse_7 = tl.load(lse_base + 7 * stride_plse_s_64, mask=mask_h, other=POS_INF)

    lse_0_valid = tl.abs(lse_0) < INF_THRESHOLD
    lse_1_valid = tl.abs(lse_1) < INF_THRESHOLD
    lse_2_valid = tl.abs(lse_2) < INF_THRESHOLD
    lse_3_valid = tl.abs(lse_3) < INF_THRESHOLD
    lse_4_valid = tl.abs(lse_4) < INF_THRESHOLD
    lse_5_valid = tl.abs(lse_5) < INF_THRESHOLD
    lse_6_valid = tl.abs(lse_6) < INF_THRESHOLD
    lse_7_valid = tl.abs(lse_7) < INF_THRESHOLD

    lse_0_safe = tl.where(lse_0_valid, lse_0, NEG_INF)
    lse_1_safe = tl.where(lse_1_valid, lse_1, NEG_INF)
    lse_2_safe = tl.where(lse_2_valid, lse_2, NEG_INF)
    lse_3_safe = tl.where(lse_3_valid, lse_3, NEG_INF)
    lse_4_safe = tl.where(lse_4_valid, lse_4, NEG_INF)
    lse_5_safe = tl.where(lse_5_valid, lse_5, NEG_INF)
    lse_6_safe = tl.where(lse_6_valid, lse_6, NEG_INF)
    lse_7_safe = tl.where(lse_7_valid, lse_7, NEG_INF)

    max_lse = tl.maximum(
        tl.maximum(
            tl.maximum(lse_0_safe, lse_1_safe), tl.maximum(lse_2_safe, lse_3_safe)
        ),
        tl.maximum(
            tl.maximum(lse_4_safe, lse_5_safe), tl.maximum(lse_6_safe, lse_7_safe)
        ),
    )

    exp_0 = tl.where(lse_0_valid, tl.math.exp2((lse_0_safe - max_lse) * LOG2E), 0.0)
    exp_1 = tl.where(lse_1_valid, tl.math.exp2((lse_1_safe - max_lse) * LOG2E), 0.0)
    exp_2 = tl.where(lse_2_valid, tl.math.exp2((lse_2_safe - max_lse) * LOG2E), 0.0)
    exp_3 = tl.where(lse_3_valid, tl.math.exp2((lse_3_safe - max_lse) * LOG2E), 0.0)
    exp_4 = tl.where(lse_4_valid, tl.math.exp2((lse_4_safe - max_lse) * LOG2E), 0.0)
    exp_5 = tl.where(lse_5_valid, tl.math.exp2((lse_5_safe - max_lse) * LOG2E), 0.0)
    exp_6 = tl.where(lse_6_valid, tl.math.exp2((lse_6_safe - max_lse) * LOG2E), 0.0)
    exp_7 = tl.where(lse_7_valid, tl.math.exp2((lse_7_safe - max_lse) * LOG2E), 0.0)

    sum_exp = exp_0 + exp_1 + exp_2 + exp_3 + exp_4 + exp_5 + exp_6 + exp_7
    all_invalid = sum_exp == 0.0
    sum_exp_safe = tl.where(all_invalid, 1.0, sum_exp)

    combined_lse = max_lse + tl.math.log2(sum_exp_safe) / LOG2E
    combined_lse = tl.where(all_invalid, POS_INF, combined_lse)

    if HAS_ATTN_SINK:
        attn_sink_vals = tl.load(AttnSink + offs_h, mask=mask_h, other=0.0)
        is_lonely = combined_lse > INF_THRESHOLD
        lse_safe_for_sink = tl.where(is_lonely, 0.0, combined_lse)
        diff = attn_sink_vals - lse_safe_for_sink
        diff_clamped = tl.minimum(tl.maximum(diff, -100.0), 100.0)
        exp_diff = tl.math.exp2(diff_clamped * LOG2E)
        exp_diff = tl.where(is_lonely, 0.0, exp_diff)
        denominator = 1.0 + exp_diff
        sink_scale = 1.0 / denominator
        sink_scale = tl.where(is_lonely, 1.0, sink_scale)

        scale_0 = (exp_0 / sum_exp_safe) * sink_scale
        scale_1 = (exp_1 / sum_exp_safe) * sink_scale
        scale_2 = (exp_2 / sum_exp_safe) * sink_scale
        scale_3 = (exp_3 / sum_exp_safe) * sink_scale
        scale_4 = (exp_4 / sum_exp_safe) * sink_scale
        scale_5 = (exp_5 / sum_exp_safe) * sink_scale
        scale_6 = (exp_6 / sum_exp_safe) * sink_scale
        scale_7 = (exp_7 / sum_exp_safe) * sink_scale
    else:
        scale_0 = exp_0 / sum_exp_safe
        scale_1 = exp_1 / sum_exp_safe
        scale_2 = exp_2 / sum_exp_safe
        scale_3 = exp_3 / sum_exp_safe
        scale_4 = exp_4 / sum_exp_safe
        scale_5 = exp_5 / sum_exp_safe
        scale_6 = exp_6 / sum_exp_safe
        scale_7 = exp_7 / sum_exp_safe

    scale_0 = tl.where(all_invalid, 0.0, scale_0)
    scale_1 = tl.where(all_invalid, 0.0, scale_1)
    scale_2 = tl.where(all_invalid, 0.0, scale_2)
    scale_3 = tl.where(all_invalid, 0.0, scale_3)
    scale_4 = tl.where(all_invalid, 0.0, scale_4)
    scale_5 = tl.where(all_invalid, 0.0, scale_5)
    scale_6 = tl.where(all_invalid, 0.0, scale_6)
    scale_7 = tl.where(all_invalid, 0.0, scale_7)

    stride_po_s_64 = tl.cast(stride_po_s, tl.int64)
    stride_po_t_64 = tl.cast(stride_po_t, tl.int64)

    po_base = PartialOutput + pid_t_64 * stride_po_t_64 + offs_h[:, None] * stride_po_h
    po_base_0 = po_base + 0 * stride_po_s_64
    po_base_1 = po_base + 1 * stride_po_s_64
    po_base_2 = po_base + 2 * stride_po_s_64
    po_base_3 = po_base + 3 * stride_po_s_64
    po_base_4 = po_base + 4 * stride_po_s_64
    po_base_5 = po_base + 5 * stride_po_s_64
    po_base_6 = po_base + 6 * stride_po_s_64
    po_base_7 = po_base + 7 * stride_po_s_64

    stride_o_t_64 = tl.cast(stride_o_t, tl.int64)
    o_base = Output + pid_t_64 * stride_o_t_64 + offs_h[:, None] * stride_o_h

    # Loop over D dimension with BLOCK_D chunks
    num_d_iters: tl.constexpr = (512 + BLOCK_D - 1) // BLOCK_D
    for d_idx in tl.static_range(num_d_iters):
        d_offs = d_idx * BLOCK_D + offs_d[None, :]
        mask_d = d_offs < d_v
        mask_hd = mask_h[:, None] & mask_d

        po_0 = tl.load(po_base_0 + d_offs * stride_po_d, mask=mask_hd, other=0.0)
        po_1 = tl.load(po_base_1 + d_offs * stride_po_d, mask=mask_hd, other=0.0)
        po_2 = tl.load(po_base_2 + d_offs * stride_po_d, mask=mask_hd, other=0.0)
        po_3 = tl.load(po_base_3 + d_offs * stride_po_d, mask=mask_hd, other=0.0)
        po_4 = tl.load(po_base_4 + d_offs * stride_po_d, mask=mask_hd, other=0.0)
        po_5 = tl.load(po_base_5 + d_offs * stride_po_d, mask=mask_hd, other=0.0)
        po_6 = tl.load(po_base_6 + d_offs * stride_po_d, mask=mask_hd, other=0.0)
        po_7 = tl.load(po_base_7 + d_offs * stride_po_d, mask=mask_hd, other=0.0)

        combined = (
            scale_0[:, None] * po_0
            + scale_1[:, None] * po_1
            + scale_2[:, None] * po_2
            + scale_3[:, None] * po_3
            + scale_4[:, None] * po_4
            + scale_5[:, None] * po_5
            + scale_6[:, None] * po_6
            + scale_7[:, None] * po_7
        )
        tl.store(o_base + d_offs * stride_o_d, combined.to(tl.bfloat16), mask=mask_hd)

    stride_lse_t_64 = tl.cast(stride_lse_t, tl.int64)
    lse_ptrs = LSE + pid_t_64 * stride_lse_t_64 + offs_h * stride_lse_h
    tl.store(lse_ptrs, combined_lse, mask=mask_h)


@triton.jit
def _combine_splitk_kernel_2(
    PartialOutput,
    PartialLSE,
    AttnSink,
    Output,
    LSE,
    total_tokens,
    total_tokens_bucket,
    h_q,
    d_v,
    stride_po_s,
    stride_po_t,
    stride_po_h,
    stride_po_d,
    stride_plse_s,
    stride_plse_t,
    stride_plse_h,
    stride_o_t,
    stride_o_h,
    stride_o_d,
    stride_lse_t,
    stride_lse_h,
    HAS_ATTN_SINK: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """Combine partial results from split-K kernel (SPLIT_K=2)."""
    LOG2E: tl.constexpr = 1.4426950408889634
    NEG_INF = float("-inf")
    POS_INF = float("+inf")
    INF_THRESHOLD = 1e30

    pid_t = tl.program_id(0)
    pid_h = tl.program_id(1)
    pid_t_64 = pid_t.to(tl.int64)

    offs_h = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    mask_h = offs_h < h_q
    offs_d = tl.arange(0, BLOCK_D)

    stride_plse_s_64 = tl.cast(stride_plse_s, tl.int64)
    stride_plse_t_64 = tl.cast(stride_plse_t, tl.int64)

    lse_0 = tl.load(
        PartialLSE
        + 0 * stride_plse_s_64
        + pid_t_64 * stride_plse_t_64
        + offs_h * stride_plse_h,
        mask=mask_h,
        other=POS_INF,
    )
    lse_1 = tl.load(
        PartialLSE
        + 1 * stride_plse_s_64
        + pid_t_64 * stride_plse_t_64
        + offs_h * stride_plse_h,
        mask=mask_h,
        other=POS_INF,
    )

    lse_0_valid = tl.abs(lse_0) < INF_THRESHOLD
    lse_1_valid = tl.abs(lse_1) < INF_THRESHOLD

    lse_0_safe = tl.where(lse_0_valid, lse_0, NEG_INF)
    lse_1_safe = tl.where(lse_1_valid, lse_1, NEG_INF)

    max_lse = tl.maximum(lse_0_safe, lse_1_safe)

    exp_0 = tl.where(lse_0_valid, tl.math.exp2((lse_0_safe - max_lse) * LOG2E), 0.0)
    exp_1 = tl.where(lse_1_valid, tl.math.exp2((lse_1_safe - max_lse) * LOG2E), 0.0)

    sum_exp = exp_0 + exp_1
    all_invalid = sum_exp == 0.0
    sum_exp_safe = tl.where(all_invalid, 1.0, sum_exp)

    combined_lse = max_lse + tl.math.log2(sum_exp_safe) / LOG2E
    combined_lse = tl.where(all_invalid, POS_INF, combined_lse)

    if HAS_ATTN_SINK:
        attn_sink_vals = tl.load(AttnSink + offs_h, mask=mask_h, other=0.0)
        is_lonely = combined_lse > INF_THRESHOLD
        lse_safe_for_sink = tl.where(is_lonely, 0.0, combined_lse)
        diff = attn_sink_vals - lse_safe_for_sink
        diff_clamped = tl.minimum(tl.maximum(diff, -100.0), 100.0)
        exp_diff = tl.math.exp2(diff_clamped * LOG2E)
        exp_diff = tl.where(is_lonely, 0.0, exp_diff)
        denominator = 1.0 + exp_diff
        sink_scale = 1.0 / denominator
        sink_scale = tl.where(is_lonely, 1.0, sink_scale)

        scale_0 = (exp_0 / sum_exp_safe) * sink_scale
        scale_1 = (exp_1 / sum_exp_safe) * sink_scale
    else:
        scale_0 = exp_0 / sum_exp_safe
        scale_1 = exp_1 / sum_exp_safe

    scale_0 = tl.where(all_invalid, 0.0, scale_0)
    scale_1 = tl.where(all_invalid, 0.0, scale_1)

    stride_po_s_64 = tl.cast(stride_po_s, tl.int64)
    stride_po_t_64 = tl.cast(stride_po_t, tl.int64)

    po_base_0 = (
        PartialOutput
        + 0 * stride_po_s_64
        + pid_t_64 * stride_po_t_64
        + offs_h[:, None] * stride_po_h
    )
    po_base_1 = (
        PartialOutput
        + 1 * stride_po_s_64
        + pid_t_64 * stride_po_t_64
        + offs_h[:, None] * stride_po_h
    )

    stride_o_t_64 = tl.cast(stride_o_t, tl.int64)
    o_base = Output + pid_t_64 * stride_o_t_64 + offs_h[:, None] * stride_o_h

    for d_idx in range(4):
        d_offs = d_idx * BLOCK_D + offs_d[None, :]
        po_0 = tl.load(
            po_base_0 + d_offs * stride_po_d, mask=mask_h[:, None], other=0.0
        )
        po_1 = tl.load(
            po_base_1 + d_offs * stride_po_d, mask=mask_h[:, None], other=0.0
        )
        combined = scale_0[:, None] * po_0 + scale_1[:, None] * po_1
        tl.store(
            o_base + d_offs * stride_o_d, combined.to(tl.bfloat16), mask=mask_h[:, None]
        )

    stride_lse_t_64 = tl.cast(stride_lse_t, tl.int64)
    lse_ptrs = LSE + pid_t_64 * stride_lse_t_64 + offs_h * stride_lse_h
    tl.store(lse_ptrs, combined_lse, mask=mask_h)


def _select_split_k(topk: int, h_q: int, total_tokens: int = 64) -> int:
    """Select optimal split_k based on topk, h_q, and total_tokens.

    The split_k parameter controls how many parallel splits are used to process
    the topk dimension. Larger split_k increases parallelism but also increases
    the overhead of the combine kernel.

    Heuristics:
    - For large topk (>= SPLITK_TOPK_THRESHOLD): split_k=4
    - For small topk (< SPLITK_TOPK_THRESHOLD): split_k=2
    """
    if topk >= SPLITK_TOPK_THRESHOLD:
        return 4
    else:
        return 2


# ============================================================================
# Low-overhead buffer pool for splitk operations
# ============================================================================


@triton.jit
def _combine_splitk_kernel_par(
    PartialOutput,
    PartialLSE,
    AttnSink,
    Output,
    LSE,
    FreqsReal,
    Positions,
    h_q,
    stride_po_s,
    stride_po_t,
    stride_po_h,
    stride_po_d,
    stride_plse_s,
    stride_plse_t,
    stride_plse_h,
    stride_o_t,
    stride_o_h,
    stride_o_d,
    stride_lse_t,
    stride_lse_h,
    stride_fr_pos,
    stride_fr_d,
    SPLIT_K: tl.constexpr,
    HAS_ATTN_SINK: tl.constexpr,
    INV_ROPE: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """Split-K combine over (token, head block, d block) programs, with the split order and arithmetic of the
    2/4/8-way kernels. INV_ROPE applies apply_rotary_emb_flat_kernel's inverse RoPE to the bf16 output's last 64
    dims (BLOCK_D 64, so the last d block is the rope part)."""
    LOG2E: tl.constexpr = 1.4426950408889634
    NEG_INF = float("-inf")
    POS_INF = float("+inf")
    INF_THRESHOLD = 1e30

    pid_t = tl.program_id(0).to(tl.int64)
    pid_h = tl.program_id(1)
    pid_d = tl.program_id(2)
    offs_h = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    mask_h = offs_h < h_q
    stride_plse_s_64 = tl.cast(stride_plse_s, tl.int64)
    stride_po_s_64 = tl.cast(stride_po_s, tl.int64)
    lse_base = PartialLSE + pid_t * stride_plse_t + offs_h * stride_plse_h

    max_lse = tl.full([BLOCK_H], NEG_INF, dtype=tl.float32)
    for s in tl.static_range(SPLIT_K):
        lse_s = tl.load(lse_base + s * stride_plse_s_64, mask=mask_h, other=POS_INF)
        max_lse = tl.maximum(max_lse, tl.where(tl.abs(lse_s) < INF_THRESHOLD, lse_s, NEG_INF))

    sum_exp = tl.zeros([BLOCK_H], dtype=tl.float32)
    for s in tl.static_range(SPLIT_K):
        lse_s = tl.load(lse_base + s * stride_plse_s_64, mask=mask_h, other=POS_INF)
        valid_s = tl.abs(lse_s) < INF_THRESHOLD
        exp_s = tl.where(
            valid_s, tl.math.exp2((tl.where(valid_s, lse_s, NEG_INF) - max_lse) * LOG2E), 0.0
        )
        if s == 0:
            sum_exp = exp_s
        else:
            sum_exp = sum_exp + exp_s
    all_invalid = sum_exp == 0.0
    sum_exp_safe = tl.where(all_invalid, 1.0, sum_exp)
    combined_lse = max_lse + tl.math.log2(sum_exp_safe) / LOG2E
    combined_lse = tl.where(all_invalid, POS_INF, combined_lse)

    if HAS_ATTN_SINK:
        attn_sink_vals = tl.load(AttnSink + offs_h, mask=mask_h, other=0.0)
        is_lonely = combined_lse > INF_THRESHOLD
        lse_safe_for_sink = tl.where(is_lonely, 0.0, combined_lse)
        diff = attn_sink_vals - lse_safe_for_sink
        diff_clamped = tl.minimum(tl.maximum(diff, -100.0), 100.0)
        exp_diff = tl.math.exp2(diff_clamped * LOG2E)
        exp_diff = tl.where(is_lonely, 0.0, exp_diff)
        denominator = 1.0 + exp_diff
        sink_scale = 1.0 / denominator
        sink_scale = tl.where(is_lonely, 1.0, sink_scale)

    offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
    mask_hd = mask_h[:, None] & (offs_d < 512)[None, :]
    po_base = (
        PartialOutput
        + pid_t * stride_po_t
        + offs_h[:, None] * stride_po_h
        + offs_d[None, :] * stride_po_d
    )
    combined = tl.zeros([BLOCK_H, BLOCK_D], dtype=tl.float32)
    for s in tl.static_range(SPLIT_K):
        lse_s = tl.load(lse_base + s * stride_plse_s_64, mask=mask_h, other=POS_INF)
        valid_s = tl.abs(lse_s) < INF_THRESHOLD
        exp_s = tl.where(
            valid_s, tl.math.exp2((tl.where(valid_s, lse_s, NEG_INF) - max_lse) * LOG2E), 0.0
        )
        if HAS_ATTN_SINK:
            scale_s = (exp_s / sum_exp_safe) * sink_scale
        else:
            scale_s = exp_s / sum_exp_safe
        scale_s = tl.where(all_invalid, 0.0, scale_s)
        po_s = tl.load(po_base + s * stride_po_s_64, mask=mask_hd, other=0.0)
        if s == 0:
            combined = scale_s[:, None] * po_s
        else:
            combined = combined + scale_s[:, None] * po_s

    o_ptrs = Output + pid_t * stride_o_t + offs_h[:, None] * stride_o_h + offs_d[None, :] * stride_o_d
    if INV_ROPE:
        if pid_d * BLOCK_D >= 448:
            x = combined.to(tl.bfloat16).to(tl.float32)
            pos = tl.load(Positions + pid_t)
            d = tl.arange(0, BLOCK_D)
            cos_idx = (d // 2) * 2
            cos = tl.load(FreqsReal + pos * stride_fr_pos + cos_idx * stride_fr_d)
            sin = tl.load(FreqsReal + pos * stride_fr_pos + (cos_idx + 1) * stride_fr_d)
            x_sin = x * sin[None, :]
            even = (d % 2 == 0)[None, :]
            x_neg = tl.where(even, -x_sin, x_sin)
            x_neg = tl.reshape(x_neg, (BLOCK_H, BLOCK_D // 2, 2))
            x_neg = tl.flip(x_neg, 2)
            x_rot = tl.reshape(x_neg, (BLOCK_H, BLOCK_D))
            combined = x * cos[None, :] + x_rot
    tl.store(o_ptrs, combined.to(tl.bfloat16), mask=mask_hd)
    if pid_d == 0:
        tl.store(
            LSE + pid_t * stride_lse_t + offs_h * stride_lse_h, combined_lse, mask=mask_h
        )


def _launch_par_combine(
    partial_output: torch.Tensor,
    partial_lse: torch.Tensor,
    attn_sink: Optional[torch.Tensor],
    output: torch.Tensor,
    lse: torch.Tensor,
    split_k: int,
    h_q: int,
    inv_rope: Optional[Tuple[torch.Tensor, torch.Tensor]],
) -> None:
    total_tokens = output.shape[0]
    if inv_rope is not None:
        freqs_real, positions = inv_rope
        assert freqs_real.shape[-1] == DSV4_D_ROPE and freqs_real.dtype == torch.float32
        positions = positions.view(-1)
        fr_strides = (freqs_real.stride(0), freqs_real.stride(1))
    else:
        freqs_real, positions, fr_strides = lse, lse, (0, 0)
    attn_sink_tensor = attn_sink if attn_sink is not None else lse[0, :]
    grid = (total_tokens, triton.cdiv(h_q, PAR_COMBINE_BLOCK_H), DSV4_D_V // 64)
    _combine_splitk_kernel_par[grid](
        partial_output,
        partial_lse,
        attn_sink_tensor,
        output,
        lse,
        freqs_real,
        positions,
        h_q,
        *partial_output.stride(),
        *partial_lse.stride(),
        *output.stride(),
        *lse.stride(),
        *fr_strides,
        SPLIT_K=split_k,
        HAS_ATTN_SINK=attn_sink is not None,
        INV_ROPE=inv_rope is not None,
        BLOCK_H=PAR_COMBINE_BLOCK_H,
        BLOCK_D=64,
        num_warps=PAR_COMBINE_WARPS,
        num_stages=1,
    )


def _apply_inv_rope_standalone(
    out: torch.Tensor, inv_rope: Tuple[torch.Tensor, torch.Tensor]
) -> None:
    from sglang.srt.layers.attention.hip_flash_mla import _apply_inverse_rope

    _apply_inverse_rope(out, inv_rope)


class SplitKBufferPool:
    """
    Buffer pool for split-K intermediate tensors.

    Only buffers requested during CUDA graph capture are cached: a graph replays into
    the addresses it captured, so those buffers must outlive it. Eager calls get fresh
    tensors from the caching allocator, since their total_tokens follows the batch
    (prefill / extend rows, the CP late-layer tail) and caching one buffer per row count
    grows without bound.

    The cached bytes are capped by SGLANG_SPLITK_POOL_MAX_MB, so a longer list of captured
    batch sizes or a larger split_k fails the capture at startup instead of quietly holding
    more device memory outside the KV pool.
    """

    _MB = 1 << 20

    _buffers = {}
    _device = None
    _cached_bytes = 0

    @staticmethod
    def _nbytes(split_k: int, total_tokens: int, h_q: int, d_v: int) -> int:
        # partial_output and partial_lse as _allocate lays them out, both float32.
        return split_k * total_tokens * h_q * (d_v + 1) * torch.float32.itemsize

    @classmethod
    def _check_limit(cls, key, nbytes: int) -> None:
        limit_mb = envs.SGLANG_SPLITK_POOL_MAX_MB.get()
        total = cls._cached_bytes + nbytes
        if limit_mb <= 0 or total <= limit_mb * cls._MB:
            return
        split_k, total_tokens, h_q, d_v, device = key
        raise RuntimeError(
            f"SplitKBufferPool: caching the split-K buffers for split_k={split_k}, "
            f"total_tokens={total_tokens}, h_q={h_q}, d_v={d_v}, device={device} "
            f"({nbytes / cls._MB:.1f} MB) during CUDA graph capture would grow the pool from "
            f"{cls._cached_bytes / cls._MB:.1f} MB in {len(cls._buffers)} buffers to "
            f"{total / cls._MB:.1f} MB, over SGLANG_SPLITK_POOL_MAX_MB={limit_mb}. "
            "If this footprint is expected, raise SGLANG_SPLITK_POOL_MAX_MB (0 or less "
            "disables the check); otherwise capture fewer or smaller decode batch sizes "
            "(--cuda-graph-max-bs-decode / --cuda-graph-bs-decode) or lower split_k."
        )

    @staticmethod
    def _allocate(
        split_k: int, total_tokens: int, h_q: int, d_v: int, device: torch.device
    ):
        partial_output = torch.empty(
            split_k, total_tokens, h_q, d_v, dtype=torch.float32, device=device
        )
        partial_lse = torch.empty(
            split_k, total_tokens, h_q, dtype=torch.float32, device=device
        )
        return {
            "partial_output": partial_output,
            "partial_lse": partial_lse,
            "stride_po": partial_output.stride(),
            "stride_plse": partial_lse.stride(),
        }

    @classmethod
    def get_buffers(
        cls, split_k: int, total_tokens: int, h_q: int, d_v: int, device: torch.device
    ):
        """Get or create intermediate buffers for the given configuration."""
        if not torch.cuda.is_current_stream_capturing():
            return cls._allocate(split_k, total_tokens, h_q, d_v, device)

        key = (split_k, total_tokens, h_q, d_v, device)

        if key not in cls._buffers or cls._device != device:
            # Re-allocating a known key keeps its size, so only a new key adds bytes.
            is_new = key not in cls._buffers
            nbytes = cls._nbytes(split_k, total_tokens, h_q, d_v) if is_new else 0
            cls._check_limit(key, nbytes)
            cls._device = device
            cls._buffers[key] = cls._allocate(split_k, total_tokens, h_q, d_v, device)
            cls._cached_bytes += nbytes
            logger.debug(
                "SplitKBufferPool: cached split_k=%d total_tokens=%d h_q=%d d_v=%d on %s "
                "(%.1f MB); %d buffers, %.1f MB in total",
                split_k,
                total_tokens,
                h_q,
                d_v,
                device,
                nbytes / cls._MB,
                len(cls._buffers),
                cls._cached_bytes / cls._MB,
            )

        return cls._buffers[key]

    @classmethod
    def clear(cls):
        """Clear all cached buffers (unsafe while a captured graph still uses them)."""
        cls._buffers.clear()
        cls._device = None
        cls._cached_bytes = 0


# gfx942: sparse_mla_decode_gfx942.hip writes the split-K partials (fp8 MFMA scores, bf16 PV) that the par combine
# merges. Waves per SIMD of the kernel and the extra cost of a split, relative to one split's work, for _hip_splits.
_HIP_SRC = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "sparse_mla_decode_gfx942.hip"
)
_HIP_WAVES_PER_SIMD = 2
_HIP_SPLIT_COST = 0.2
# Eager calls also run the Triton split-K path and log how the outputs compare.
_HIP_CHECK = int(os.environ.get("SGLANG_GFX942_HIP_SPARSE_DECODE_CHECK", "0"))
# [cpport] Prefill rows with more than 16 query heads (prefill CP keeps all heads on a rank) take one
# launch per 16-head group into shared partials; one combine then reads every head.
_HIP_HEAD_GROUPS = os.environ.get(
    "SGLANG_GFX942_HIP_SPARSE_PREFILL_HEAD_GROUPS", os.environ.get("SGLANG_DSV41_HIP_PREFILL_CP", "0")
).lower() in ("1", "true")
# Also the pooled split-K rows (the CP late-layer tail, decode without CP decode attention TP).
_HIP_HEAD_GROUPS_SPLITK = _HIP_HEAD_GROUPS and os.environ.get(
    "SGLANG_GFX942_HIP_SPARSE_SPLITK_HEAD_GROUPS", "0"
).lower() in ("1", "true")
_hip_kernel = None
_hip_kernel_prefill = None
_hip_kernel_prefill_fused = None
# [cp2hg] *_hg_gfx942 kernels: one launch over all 16-head groups
_hip_kernel_hg = _hip_kernel_prefill_hg = _hip_kernel_prefill_fused_hg = None
_HIP_HG_ONE = os.environ.get("SGLANG_GFX942_HIP_SPARSE_HG_ONE_LAUNCH", "0") == "1"
_HIP_FUSED_COMBINE = os.environ.get("SGLANG_GFX942_HIP_SPARSE_PREFILL_FUSED_COMBINE", "0") == "1"
_HIP_FUSED_CHECK = int(os.environ.get("SGLANG_GFX942_HIP_SPARSE_PREFILL_FUSED_CHECK", "0"))
_hip_fused_checked = 0
# [cp2] prefill CP head groups on the fused-combine kernel (needs ..._PREFILL_FUSED_COMBINE=1)
_HIP_HG_FUSED = os.environ.get("SGLANG_GFX942_HIP_SPARSE_HG_FUSED", "1") == "1"
# [mlashare] those head groups on one CTA per token, KV tiles gathered once (gfx942_mla_share.py)
_HIP_MLA_SHARE = os.environ.get("SGLANG_GFX942_HIP_SPARSE_MLA_SHARE", "0") == "1"
_hip_hg_fused_checked = 0
_hip_zero: dict = {}
_hip_checked = 0


class _HipArgs(ctypes.Structure):
    _pack_ = 1
    _fields_ = (
        [
            (n, ctypes.c_void_p)
            for n in (
                "q",
                "kv_main",
                "idx_main",
                "len_main",
                "kv_extra",
                "idx_extra",
                "len_extra",
                "po",
                "plse",
                "zero",
            )
        ]
        + [("sm_scale", ctypes.c_float)]
        + [
            (n, ctypes.c_int32)
            for n in (
                "q_t",
                "q_h",
                "kv_main_block",
                "main_shift",
                "idx_main_t",
                "kv_extra_block",
                "extra_shift",
                "idx_extra_t",
                "po_s",
                "po_t",
                "po_h",
                "plse_s",
                "plse_t",
                "plse_h",
                "T",
                "h_q",
                "s_q",
                "topk_main",
                "topk_extra",
                "per_split",
                "cta_splits",
            )
        ]
    )


class _HipArgsF(ctypes.Structure):
    _pack_ = 1
    _fields_ = (
        [("a", _HipArgs)]
        + [(n, ctypes.c_void_p) for n in ("out", "lse", "sink", "freqs", "pos")]
        + [
            (n, ctypes.c_int32)
            for n in ("o_t", "o_h", "lse_t", "lse_h", "fr_pos", "fr_d", "has_sink", "inv_rope", "pos_i64")
        ]
    )


def _hip_sparse_decode_kernel():
    """The HIP sparse decode kernel, built with hipcc at first use; None when off or unavailable."""
    global _hip_kernel, _hip_kernel_prefill, _hip_kernel_prefill_fused
    global _hip_kernel_hg, _hip_kernel_prefill_hg, _hip_kernel_prefill_fused_hg
    if _hip_kernel is None:
        _hip_kernel = False
        if envs.SGLANG_GFX942_HIP_SPARSE_DECODE.get() and is_gfx942_supported():
            from sglang.kernels.jit.utils.hipcc import (
                HipKernel,
                check_hip,
                hip_lib,
                hipcc_path,
            )

            co = os.path.join(tempfile.mkdtemp(prefix="sglang_sparse_mla_decode_"), "k.co")
            cmd = [hipcc_path(), "--genco", "--offload-arch=gfx942", "-O3", "-o", co, _HIP_SRC]
            try:
                subprocess.run(cmd, check=True, capture_output=True)
                mod = ctypes.c_void_p()
                check_hip(hip_lib().hipModuleLoad(ctypes.byref(mod), co.encode()), "load")
                _hip_kernel = HipKernel(mod, "sparse_mla_decode_gfx942")
                _hip_kernel_prefill = HipKernel(mod, "sparse_mla_prefill_gfx942")
                _hip_kernel_prefill_fused = HipKernel(mod, "sparse_mla_prefill_fused_gfx942")
                _hip_kernel_hg = HipKernel(mod, "sparse_mla_decode_hg_gfx942")
                _hip_kernel_prefill_hg = HipKernel(mod, "sparse_mla_prefill_hg_gfx942")
                _hip_kernel_prefill_fused_hg = HipKernel(mod, "sparse_mla_prefill_fused_hg_gfx942")
            except (OSError, subprocess.CalledProcessError, RuntimeError) as e:
                logger.warning(
                    "gfx942 HIP sparse decode unavailable, keeping the Triton kernel: %s", e
                )
    return _hip_kernel or None


def _hip_splits(total_tokens: int, total_topk: int, device: torch.device) -> int:
    """CTA splits (2 token ranges each) minimizing resident-wave rounds x per-wave work plus a per-split cost."""
    slots = torch.cuda.get_device_properties(device).multi_processor_count * 4 * _HIP_WAVES_PER_SIMD
    best, best_cost = 1, float("inf")
    for cs in range(1, 11):
        if triton.cdiv(total_topk, 2 * cs) < 16:
            break
        cost = triton.cdiv(4 * total_tokens * cs, slots) * (1.0 / cs + _HIP_SPLIT_COST)
        if cost < best_cost:
            best, best_cost = cs, cost
    return best


def _hip_dual_scope(
    q, kv_main, idx_main, block_main, kv_extra, idx_extra, block_extra, sm_scale,
    len_main, len_extra, attn_sink, s_q, inv_rope, pooled=True,
):
    """(output, lse) from the HIP kernel and the par combine, or None where it does not apply. pooled keeps the
    partials in SplitKBufferPool (fixed decode shapes, graph capture); prefill row counts change every batch."""
    total_tokens, h_q, d_qk = q.shape
    topk_main, topk_extra = idx_main.shape[1], idx_extra.shape[1]
    if (
        (
            h_q > 16
            and not (
                _HIP_HEAD_GROUPS
                and (not pooled or _HIP_HEAD_GROUPS_SPLITK)
                and h_q % 16 == 0
                and s_q == 1
            )
        )
        or d_qk != 512
        or topk_main % 16
        or topk_extra % 16
        or len_main is None
        or len_extra is None
        or block_main & (block_main - 1)
        or block_extra & (block_extra - 1)
        or idx_main.stride(1) != 1
        or idx_extra.stride(1) != 1
        or idx_main.stride(0) % 4
        or idx_extra.stride(0) % 4
        or idx_main.data_ptr() % 16
        or idx_extra.data_ptr() % 16
    ):
        return None
    kernel = _hip_sparse_decode_kernel()
    if kernel is None:
        return None
    if not pooled and envs.SGLANG_GFX942_HIP_SPARSE_PREFILL_SPLIT_QK.get():
        kernel = _hip_kernel_prefill
    if h_q > 16:
        return _hip_dual_scope_head_groups(
            kernel, q, kv_main, idx_main, block_main, kv_extra, idx_extra, block_extra, sm_scale,
            len_main, len_extra, attn_sink, s_q, inv_rope, pooled,
        )
    device = q.device
    zero = _hip_zero.get(device)
    if zero is None:
        zero = _hip_zero[device] = torch.zeros(640, dtype=torch.uint8, device=device)
    if q.dtype != torch.bfloat16 or not q.is_contiguous():
        q = q.to(torch.bfloat16).contiguous()
    kv_m = kv_main.view(torch.uint8)
    kv_e = kv_extra.view(torch.uint8)
    len_main = len_main.to(torch.int32)
    len_extra = len_extra.to(torch.int32)
    cs = _hip_splits(total_tokens, topk_main + topk_extra, device)
    splits = 2 * cs
    per_split = triton.cdiv(triton.cdiv(topk_main + topk_extra, splits), 16) * 16
    if not pooled and cs == 1 and _HIP_FUSED_COMBINE and _hip_kernel_prefill_fused is not None:
        return _hip_prefill_fused(
            q, kv_m, idx_main, len_main, kv_e, idx_extra, len_extra, zero, sm_scale, block_main,
            block_extra, total_tokens, h_q, s_q, topk_main, topk_extra, per_split, attn_sink, inv_rope,
            kernel,
        )
    if pooled:
        bufs = SplitKBufferPool.get_buffers(splits, total_tokens, h_q, DSV4_D_V, device)
        po, plse = bufs["partial_output"], bufs["partial_lse"]
    else:
        po = torch.empty(splits, total_tokens, h_q, DSV4_D_V, dtype=torch.float32, device=device)
        plse = torch.empty(splits, total_tokens, h_q, dtype=torch.float32, device=device)
    output = torch.empty(total_tokens, h_q, DSV4_D_V, dtype=torch.bfloat16, device=device)
    lse = torch.empty(total_tokens, h_q, dtype=torch.float32, device=device)
    args = _HipArgs(
        q.data_ptr(), kv_m.data_ptr(), idx_main.data_ptr(), len_main.data_ptr(),
        kv_e.data_ptr(), idx_extra.data_ptr(), len_extra.data_ptr(), po.data_ptr(),
        plse.data_ptr(), zero.data_ptr(), sm_scale, q.stride(0), q.stride(1),
        kv_m.stride(0), block_main.bit_length() - 1, idx_main.stride(0),
        kv_e.stride(0), block_extra.bit_length() - 1, idx_extra.stride(0),
        po.stride(0), po.stride(1), po.stride(2), plse.stride(0), plse.stride(1), plse.stride(2),
        total_tokens, h_q, s_q, topk_main, topk_extra, per_split, cs,
    )
    kernel.launch(total_tokens * cs, args, torch.cuda.current_stream().cuda_stream, 256, 0)
    _launch_par_combine(po, plse, attn_sink, output, lse, splits, h_q, inv_rope)
    return output, lse


def _hip_prefill_fused(
    q, kv_m, idx_main, len_main, kv_e, idx_extra, len_extra, zero, sm_scale, block_main, block_extra,
    total_tokens, h_q, s_q, topk_main, topk_extra, per_split, attn_sink, inv_rope, unfused_kernel,
):
    global _hip_fused_checked
    device = q.device
    output = torch.empty(total_tokens, h_q, DSV4_D_V, dtype=torch.bfloat16, device=device)
    lse = torch.empty(total_tokens, h_q, dtype=torch.float32, device=device)
    sink = attn_sink.float().contiguous() if attn_sink is not None else None
    if inv_rope is not None:
        freqs_real, positions = inv_rope
        positions = positions.view(-1)
        assert freqs_real.dtype == torch.float32 and positions.dtype in (torch.int64, torch.int32)
        fr = (freqs_real.data_ptr(), positions.data_ptr(), freqs_real.stride(0), freqs_real.stride(1),
              int(positions.dtype == torch.int64))
    else:
        fr = (0, 0, 0, 0, 0)
    base = _HipArgs(
        q.data_ptr(), kv_m.data_ptr(), idx_main.data_ptr(), len_main.data_ptr(),
        kv_e.data_ptr(), idx_extra.data_ptr(), len_extra.data_ptr(), zero.data_ptr(),
        zero.data_ptr(), zero.data_ptr(), sm_scale, q.stride(0), q.stride(1),
        kv_m.stride(0), block_main.bit_length() - 1, idx_main.stride(0),
        kv_e.stride(0), block_extra.bit_length() - 1, idx_extra.stride(0),
        0, 0, 0, 0, 0, 0, total_tokens, h_q, s_q, topk_main, topk_extra, per_split, 1,
    )
    args = _HipArgsF(
        base, output.data_ptr(), lse.data_ptr(), sink.data_ptr() if sink is not None else 0, fr[0], fr[1],
        output.stride(0), output.stride(1), lse.stride(0), lse.stride(1), fr[2], fr[3],
        int(sink is not None), int(inv_rope is not None), fr[4],
    )
    _hip_kernel_prefill_fused.launch(total_tokens, args, torch.cuda.current_stream().cuda_stream, 256, 0)
    if _HIP_FUSED_CHECK and _hip_fused_checked < _HIP_FUSED_CHECK:
        _hip_fused_checked += 1
        po = torch.empty(2, total_tokens, h_q, DSV4_D_V, dtype=torch.float32, device=device)
        plse = torch.empty(2, total_tokens, h_q, dtype=torch.float32, device=device)
        ref = torch.empty_like(output)
        ref_lse = torch.empty_like(lse)
        args2 = _HipArgs(
            q.data_ptr(), kv_m.data_ptr(), idx_main.data_ptr(), len_main.data_ptr(),
            kv_e.data_ptr(), idx_extra.data_ptr(), len_extra.data_ptr(), po.data_ptr(),
            plse.data_ptr(), zero.data_ptr(), sm_scale, q.stride(0), q.stride(1),
            kv_m.stride(0), block_main.bit_length() - 1, idx_main.stride(0),
            kv_e.stride(0), block_extra.bit_length() - 1, idx_extra.stride(0),
            po.stride(0), po.stride(1), po.stride(2), plse.stride(0), plse.stride(1), plse.stride(2),
            total_tokens, h_q, s_q, topk_main, topk_extra, per_split, 1,
        )
        _hip_kernel_prefill.launch(total_tokens, args2, torch.cuda.current_stream().cuda_stream, 256, 0)
        _launch_par_combine(po, plse, attn_sink, ref, ref_lse, 2, h_q, inv_rope)
        d = (output.float() - ref.float()).abs()
        fin = torch.isfinite(ref_lse)
        dl = (lse[fin] - ref_lse[fin]).abs().max().item() if fin.any() else 0.0
        logger.warning(
            "[fused-combine check %d] T=%d h=%d max|out-ref|=%.3e mean=%.3e bitexact=%.4f max|lse-ref|=%.3e "
            "inf_match=%s", _hip_fused_checked, total_tokens, h_q, d.max().item(), d.mean().item(),
            (d == 0).float().mean().item(), dl, bool((torch.isfinite(lse) == fin).all()),
        )
    return output, lse


def _hip_dual_scope_head_groups(
    kernel, q, kv_main, idx_main, block_main, kv_extra, idx_extra, block_extra, sm_scale,
    len_main, len_extra, attn_sink, s_q, inv_rope, pooled=False,
):
    """The kernel on each 16-head slice of q, writing its slice of shared [splits, T, h_q] partials
    (the kernel takes q and partial strides); the par combine then runs once over all h_q heads."""
    total_tokens, h_q, _ = q.shape
    topk_main, topk_extra = idx_main.shape[1], idx_extra.shape[1]
    device = q.device
    zero = _hip_zero.get(device)
    if zero is None:
        zero = _hip_zero[device] = torch.zeros(640, dtype=torch.uint8, device=device)
    if q.dtype != torch.bfloat16 or not q.is_contiguous():
        q = q.to(torch.bfloat16).contiguous()
    kv_m = kv_main.view(torch.uint8)
    kv_e = kv_extra.view(torch.uint8)
    len_main = len_main.to(torch.int32)
    len_extra = len_extra.to(torch.int32)
    cs = _hip_splits(total_tokens, topk_main + topk_extra, device)
    splits = 2 * cs
    per_split = triton.cdiv(triton.cdiv(topk_main + topk_extra, splits), 16) * 16
    if (
        not pooled
        and cs == 1
        and _HIP_FUSED_COMBINE
        and _HIP_HG_FUSED
        and _hip_kernel_prefill_fused is not None
    ):
        if _HIP_MLA_SHARE:
            # [mlashare] the shared-gather kernel where it applies (64 heads), else the head-group kernel
            from . import gfx942_mla_share as _mla_share

            shared = _mla_share.prefill(
                q, kv_m, idx_main, len_main, kv_e, idx_extra, len_extra, sm_scale, block_main, block_extra,
                total_tokens, h_q, s_q, topk_main, topk_extra, per_split, attn_sink, inv_rope,
            )
            if shared is not None:
                return shared
        return _hip_head_groups_fused(
            q, kv_m, idx_main, len_main, kv_e, idx_extra, len_extra, zero, sm_scale, block_main,
            block_extra, total_tokens, h_q, s_q, topk_main, topk_extra, per_split, attn_sink, inv_rope,
            kernel,
        )
    if pooled:
        bufs = SplitKBufferPool.get_buffers(splits, total_tokens, h_q, DSV4_D_V, device)
        po, plse = bufs["partial_output"], bufs["partial_lse"]
    else:
        po = torch.empty(splits, total_tokens, h_q, DSV4_D_V, dtype=torch.float32, device=device)
        plse = torch.empty(splits, total_tokens, h_q, dtype=torch.float32, device=device)
    output = torch.empty(total_tokens, h_q, DSV4_D_V, dtype=torch.bfloat16, device=device)
    lse = torch.empty(total_tokens, h_q, dtype=torch.float32, device=device)
    stream = torch.cuda.current_stream().cuda_stream
    kernel_hg = None
    if _HIP_HG_ONE:
        kernel_hg = _hip_kernel_prefill_hg if kernel is _hip_kernel_prefill else (
            _hip_kernel_hg if kernel is _hip_kernel else None
        )
    for h0 in range(0, h_q, h_q if kernel_hg is not None else 16):
        qg, pog, plg = q[:, h0 : h0 + 16], po[:, :, h0 : h0 + 16], plse[:, :, h0 : h0 + 16]
        args = _HipArgs(
            qg.data_ptr(), kv_m.data_ptr(), idx_main.data_ptr(), len_main.data_ptr(),
            kv_e.data_ptr(), idx_extra.data_ptr(), len_extra.data_ptr(), pog.data_ptr(),
            plg.data_ptr(), zero.data_ptr(), sm_scale, qg.stride(0), qg.stride(1),
            kv_m.stride(0), block_main.bit_length() - 1, idx_main.stride(0),
            kv_e.stride(0), block_extra.bit_length() - 1, idx_extra.stride(0),
            pog.stride(0), pog.stride(1), pog.stride(2), plg.stride(0), plg.stride(1), plg.stride(2),
            total_tokens, 16, s_q, topk_main, topk_extra, per_split, cs,
        )
        if kernel_hg is not None:
            kernel_hg.launch(total_tokens * cs * (h_q // 16), args, stream, 256, 0)
        else:
            kernel.launch(total_tokens * cs, args, stream, 256, 0)
    _launch_par_combine(po, plse, attn_sink, output, lse, splits, h_q, inv_rope)
    return output, lse


def _hip_head_groups_fused(
    q, kv_m, idx_main, len_main, kv_e, idx_extra, len_extra, zero, sm_scale, block_main, block_extra,
    total_tokens, h_q, s_q, topk_main, topk_extra, per_split, attn_sink, inv_rope, unfused_kernel,
):
    """The fused-combine prefill kernel on each 16-head slice of q, writing that slice of the [T, h_q]
    output and lse directly (the kernel takes q, output and lse strides; sink is offset per slice)."""
    global _hip_hg_fused_checked
    device = q.device
    output = torch.empty(total_tokens, h_q, DSV4_D_V, dtype=torch.bfloat16, device=device)
    lse = torch.empty(total_tokens, h_q, dtype=torch.float32, device=device)
    sink = attn_sink.float().contiguous() if attn_sink is not None else None
    if inv_rope is not None:
        freqs_real, positions = inv_rope
        positions = positions.view(-1)
        assert freqs_real.dtype == torch.float32 and positions.dtype in (torch.int64, torch.int32)
        fr = (freqs_real.data_ptr(), positions.data_ptr(), freqs_real.stride(0), freqs_real.stride(1),
              int(positions.dtype == torch.int64))
    else:
        fr = (0, 0, 0, 0, 0)
    stream = torch.cuda.current_stream().cuda_stream
    hg_one = _HIP_HG_ONE and _hip_kernel_prefill_fused_hg is not None
    for h0 in range(0, h_q, h_q if hg_one else 16):
        qg, og, lg = q[:, h0 : h0 + 16], output[:, h0 : h0 + 16], lse[:, h0 : h0 + 16]
        base = _HipArgs(
            qg.data_ptr(), kv_m.data_ptr(), idx_main.data_ptr(), len_main.data_ptr(),
            kv_e.data_ptr(), idx_extra.data_ptr(), len_extra.data_ptr(), zero.data_ptr(),
            zero.data_ptr(), zero.data_ptr(), sm_scale, qg.stride(0), qg.stride(1),
            kv_m.stride(0), block_main.bit_length() - 1, idx_main.stride(0),
            kv_e.stride(0), block_extra.bit_length() - 1, idx_extra.stride(0),
            0, 0, 0, 0, 0, 0, total_tokens, 16, s_q, topk_main, topk_extra, per_split, 1,
        )
        args = _HipArgsF(
            base, og.data_ptr(), lg.data_ptr(), sink[h0 : h0 + 16].data_ptr() if sink is not None else 0,
            fr[0], fr[1], og.stride(0), og.stride(1), lg.stride(0), lg.stride(1), fr[2], fr[3],
            int(sink is not None), int(inv_rope is not None), fr[4],
        )
        if hg_one:
            _hip_kernel_prefill_fused_hg.launch(total_tokens * (h_q // 16), args, stream, 256, 0)
        else:
            _hip_kernel_prefill_fused.launch(total_tokens, args, stream, 256, 0)
    if _HIP_FUSED_CHECK and _hip_hg_fused_checked < _HIP_FUSED_CHECK:
        _hip_hg_fused_checked += 1
        po = torch.empty(2, total_tokens, h_q, DSV4_D_V, dtype=torch.float32, device=device)
        plse = torch.empty(2, total_tokens, h_q, dtype=torch.float32, device=device)
        ref = torch.empty_like(output)
        ref_lse = torch.empty_like(lse)
        for h0 in range(0, h_q, 16):
            qg, pog, plg = q[:, h0 : h0 + 16], po[:, :, h0 : h0 + 16], plse[:, :, h0 : h0 + 16]
            args2 = _HipArgs(
                qg.data_ptr(), kv_m.data_ptr(), idx_main.data_ptr(), len_main.data_ptr(),
                kv_e.data_ptr(), idx_extra.data_ptr(), len_extra.data_ptr(), pog.data_ptr(),
                plg.data_ptr(), zero.data_ptr(), sm_scale, qg.stride(0), qg.stride(1),
                kv_m.stride(0), block_main.bit_length() - 1, idx_main.stride(0),
                kv_e.stride(0), block_extra.bit_length() - 1, idx_extra.stride(0),
                pog.stride(0), pog.stride(1), pog.stride(2), plg.stride(0), plg.stride(1), plg.stride(2),
                total_tokens, 16, s_q, topk_main, topk_extra, per_split, 1,
            )
            unfused_kernel.launch(total_tokens, args2, stream, 256, 0)
        _launch_par_combine(po, plse, attn_sink, ref, ref_lse, 2, h_q, inv_rope)
        d = (output.float() - ref.float()).abs()
        fin = torch.isfinite(ref_lse)
        dl = (lse[fin] - ref_lse[fin]).abs().max().item() if fin.any() else 0.0
        logger.warning(
            "[cp2 head-group fused check %d] T=%d h=%d max|out-ref|=%.3e mean=%.3e bitexact=%.4f "
            "max|lse-ref|=%.3e inf_match=%s", _hip_hg_fused_checked, total_tokens, h_q, d.max().item(),
            d.mean().item(), (d == 0).float().mean().item(), dl, bool((torch.isfinite(lse) == fin).all()),
        )
    return output, lse


def hip_dual_scope_prefill(
    q, kv_main, idx_main, block_main, kv_extra, idx_extra, block_extra, sm_scale,
    len_main, len_extra, attn_sink, s_q, inv_rope,
):
    """Extend / prefill rows on the HIP kernel (SGLANG_GFX942_HIP_SPARSE_PREFILL), or None where it does not apply."""
    if not envs.SGLANG_GFX942_HIP_SPARSE_PREFILL.get():
        return None
    args = (
        q, kv_main, idx_main, block_main, kv_extra, idx_extra, block_extra, sm_scale,
        len_main, len_extra, attn_sink, s_q, inv_rope,
    )
    hip = _hip_dual_scope(*args, pooled=False)
    if hip is not None and _HIP_CHECK:
        _check_hip_prefill(hip[0], hip[1], args)
    return hip


def hip_single_scope_prefill(q, kv, idx, block, sm_scale, length, attn_sink, s_q, inv_rope):
    """Single-scope (sliding-window layers) extend / prefill rows on the HIP kernel with an empty second scope, or
    None where it does not apply. 6144 rows x 8 heads x 128 keys: the Triton kernel takes ~1.5 ms."""
    if not envs.SGLANG_GFX942_HIP_SPARSE_PREFILL.get() or length is None:
        return None
    t = q.shape[0]
    idx_e = torch.zeros(t, 16, dtype=idx.dtype, device=q.device)
    len_e = torch.zeros(t, dtype=torch.int32, device=q.device)
    hip = _hip_dual_scope(q, kv, idx, block, kv, idx_e, block, sm_scale, length, len_e, attn_sink, s_q, inv_rope,
                          pooled=False)
    if hip is not None and _HIP_CHECK:
        _check_hip_single(hip[0], hip[1], (q, kv, idx, block, sm_scale, length, attn_sink, s_q, inv_rope))
    return hip


def _check_hip_single(hip_out, hip_lse, args):
    """Log how the HIP single-scope prefill output compares with the Triton kernel on the same inputs."""
    global _hip_checked
    if _hip_checked >= _HIP_CHECK or torch.cuda.is_current_stream_capturing():
        return
    _hip_checked += 1
    q, kv, idx, block, sm_scale, length, attn_sink, s_q, inv_rope = args
    ref_out, ref_lse = fused_gather_attn_decode_dsv4(
        q, kv, idx, block, sm_scale, topk_length=length, attn_sink=attn_sink, s_q=s_q
    )
    if inv_rope is not None:
        _apply_inv_rope_standalone(ref_out, inv_rope)
    d = (hip_out.float() - ref_out.float()).abs()
    logger.info(
        "gfx942 HIP sliding-window prefill check %d: tokens=%d heads=%d max|dO|=%.3g (max|O| %.3g) max|dlse|=%.3g",
        _hip_checked,
        hip_out.shape[0],
        hip_out.shape[1],
        float(d.max()),
        float(ref_out.float().abs().max()),
        float((hip_lse.float() - ref_lse.float().view_as(hip_lse)).abs().max()),
    )


def _check_hip_prefill(hip_out, hip_lse, args):
    """Log how the HIP prefill output compares with the Triton prefill path on the same inputs."""
    global _hip_checked
    if _hip_checked >= _HIP_CHECK or torch.cuda.is_current_stream_capturing():
        return
    _hip_checked += 1
    (q, kv_main, idx_main, block_main, kv_extra, idx_extra, block_extra, sm_scale,
     len_main, len_extra, attn_sink, s_q, inv_rope) = args
    ref_out, ref_lse = fused_gather_attn_decode_dsv4_dual_scope(
        q, kv_main, idx_main, block_main, kv_extra, idx_extra, block_extra, sm_scale,
        topk_length_main=len_main, topk_length_extra=len_extra, attn_sink=attn_sink, s_q=s_q,
        force_no_splitk=not (SMALL_HEAD_PREFILL_SPLITK and q.shape[1] <= 16),
    )
    if inv_rope is not None:
        _apply_inv_rope_standalone(ref_out, inv_rope)
    d = (hip_out.float() - ref_out.float()).abs()
    logger.info(
        "gfx942 HIP sparse prefill check %d: tokens=%d heads=%d max|dO|=%.3g (max|O| %.3g) max|dlse|=%.3g",
        _hip_checked,
        hip_out.shape[0],
        hip_out.shape[1],
        float(d.max()),
        float(ref_out.float().abs().max()),
        float((hip_lse.float() - ref_lse.float().view_as(hip_lse)).abs().max()),
    )


def _check_hip_dual_scope(hip_out, hip_lse, triton_args):
    """Log how the HIP output compares with the Triton split-K path on the same inputs (eager calls)."""
    global _hip_checked
    if _hip_checked >= _HIP_CHECK or torch.cuda.is_current_stream_capturing():
        return
    _hip_checked += 1
    ref_out, ref_lse = _fused_gather_attn_decode_dsv4_dual_scope_low_overhead_triton(*triton_args)
    d = (hip_out.float() - ref_out.float()).abs()
    logger.info(
        "gfx942 HIP sparse decode check %d: tokens=%d heads=%d max|dO|=%.3g (max|O| %.3g) max|dlse|=%.3g",
        _hip_checked,
        hip_out.shape[0],
        hip_out.shape[1],
        float(d.max()),
        float(ref_out.float().abs().max()),
        float((hip_lse - ref_lse).abs().max()),
    )


def fused_gather_attn_decode_dsv4_dual_scope_low_overhead(
    q: torch.Tensor,
    kv_cache_main: torch.Tensor,
    indices_main: torch.Tensor,
    block_size_main: int,
    kv_cache_extra: torch.Tensor,
    indices_extra: torch.Tensor,
    block_size_extra: int,
    sm_scale: float,
    topk_length_main: Optional[torch.Tensor] = None,
    topk_length_extra: Optional[torch.Tensor] = None,
    attn_sink: Optional[torch.Tensor] = None,
    s_q: int = 1,
    inv_rope: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Dual-scope sparse decode with split-K: the gfx942 HIP kernel where it applies
    (SGLANG_GFX942_HIP_SPARSE_DECODE), else the Triton split-K kernel."""
    args = (
        q, kv_cache_main, indices_main, block_size_main, kv_cache_extra, indices_extra,
        block_size_extra, sm_scale, topk_length_main, topk_length_extra, attn_sink, s_q,
        inv_rope,
    )
    hip = _hip_dual_scope(*args)
    if hip is None:
        return _fused_gather_attn_decode_dsv4_dual_scope_low_overhead_triton(*args)
    if _HIP_CHECK:
        _check_hip_dual_scope(hip[0], hip[1], args)
    return hip


def _fused_gather_attn_decode_dsv4_dual_scope_low_overhead_triton(
    q: torch.Tensor,
    kv_cache_main: torch.Tensor,
    indices_main: torch.Tensor,
    block_size_main: int,
    kv_cache_extra: torch.Tensor,
    indices_extra: torch.Tensor,
    block_size_extra: int,
    sm_scale: float,
    topk_length_main: Optional[torch.Tensor] = None,
    topk_length_extra: Optional[torch.Tensor] = None,
    attn_sink: Optional[torch.Tensor] = None,
    s_q: int = 1,
    inv_rope: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Low-overhead version of fused_gather_attn_decode_dsv4_dual_scope.

    This version uses pre-allocated intermediate buffers and cached strides
    to minimize Python overhead, which is significant for small batch sizes.

    The kernel computation is identical to the original version.
    """
    total_tokens, h_q, d_qk = q.shape
    topk_main = indices_main.shape[1]
    topk_extra = indices_extra.shape[1]
    total_topk = topk_main + topk_extra
    d_v = DSV4_D_V
    device = q.device

    # Prepare main KV cache
    kv_uint8_main = kv_cache_main.view(torch.uint8)
    num_blocks_main = kv_cache_main.shape[0]
    stride_kv_block_main = kv_uint8_main.stride(0)
    kv_flat_main = kv_uint8_main.reshape(num_blocks_main, -1)

    # Prepare extra KV cache
    kv_uint8_extra = kv_cache_extra.view(torch.uint8)
    num_blocks_extra = kv_cache_extra.shape[0]
    stride_kv_block_extra = kv_uint8_extra.stride(0)
    kv_flat_extra = kv_uint8_extra.reshape(num_blocks_extra, -1)

    if q.dtype != torch.bfloat16 or not q.is_contiguous():
        q = q.to(torch.bfloat16).contiguous()

    if not indices_main.is_contiguous():
        indices_main = indices_main.contiguous()
    if not indices_extra.is_contiguous():
        indices_extra = indices_extra.contiguous()

    # Determine split_k
    split_k = _decide_splitk_dual_scope(total_tokens, h_q, total_topk)

    if split_k == 0:
        # Fall back to non-splitk version
        out = fused_gather_attn_decode_dsv4_dual_scope(
            q,
            kv_cache_main,
            indices_main,
            block_size_main,
            kv_cache_extra,
            indices_extra,
            block_size_extra,
            sm_scale,
            topk_length_main,
            topk_length_extra,
            attn_sink,
            s_q,
            force_no_splitk=True,
        )
        if inv_rope is not None:
            _apply_inv_rope_standalone(out[0], inv_rope)
        return out

    topk_per_split = (total_topk + split_k - 1) // split_k

    # Get pre-allocated intermediate buffers
    buffers = SplitKBufferPool.get_buffers(split_k, total_tokens, h_q, d_v, device)
    partial_output = buffers["partial_output"]
    partial_lse = buffers["partial_lse"]
    stride_po = buffers["stride_po"]
    stride_plse = buffers["stride_plse"]

    # Allocate output buffers
    output = torch.empty(total_tokens, h_q, d_v, dtype=torch.bfloat16, device=device)
    lse = torch.empty(total_tokens, h_q, dtype=torch.float32, device=device)

    # Prepare dummy tensors for optional parameters
    topk_length_main_tensor = (
        topk_length_main if topk_length_main is not None else lse[:1, 0]
    )
    topk_length_extra_tensor = (
        topk_length_extra if topk_length_extra is not None else lse[:1, 0]
    )
    attn_sink_tensor = attn_sink if attn_sink is not None else lse[0, :]

    # Pre-compute strides
    stride_q = q.stride()
    stride_o = output.stride()
    stride_lse = lse.stride()

    # Check if buffer ops should be disabled
    kv_cache_size_main = stride_kv_block_main * num_blocks_main
    kv_cache_size_extra = stride_kv_block_extra * num_blocks_extra
    disable_buffer_ops = (
        kv_cache_size_main > BUFFER_OPS_DISABLE_THRESHOLD
        or kv_cache_size_extra > BUFFER_OPS_DISABLE_THRESHOLD
    )

    # Grid for splitk kernel
    grid_splitk = lambda meta: (
        triton.cdiv(h_q, meta["BLOCK_H"]),
        total_tokens,
        split_k,
    )

    # Run splitk kernel
    if disable_buffer_ops:
        with triton.knobs.amd.scope():
            triton.knobs.amd.use_buffer_ops = False
            _fused_gather_attn_dsv4_dual_scope_splitk_kernel[grid_splitk](
                q,
                kv_flat_main,
                indices_main,
                topk_length_main_tensor,
                kv_flat_extra,
                indices_extra,
                topk_length_extra_tensor,
                partial_output,
                partial_lse,
                sm_scale,
                total_tokens,
                _bucket_total_tokens(total_tokens),
                h_q,
                topk_main,
                num_blocks_main,
                block_size_main,
                topk_extra,
                num_blocks_extra,
                block_size_extra,
                s_q,
                topk_per_split,
                stride_q[0],
                stride_q[1],
                stride_q[2],
                stride_kv_block_main,
                stride_kv_block_extra,
                indices_main.stride(0),
                indices_main.stride(1),
                indices_extra.stride(0),
                indices_extra.stride(1),
                stride_po[0],
                stride_po[1],
                stride_po[2],
                stride_po[3],
                stride_plse[0],
                stride_plse[1],
                stride_plse[2],
                HAS_TOPK_LENGTH_MAIN=topk_length_main is not None,
                HAS_TOPK_LENGTH_EXTRA=topk_length_extra is not None,
            )
    else:
        _fused_gather_attn_dsv4_dual_scope_splitk_kernel[grid_splitk](
            q,
            kv_flat_main,
            indices_main,
            topk_length_main_tensor,
            kv_flat_extra,
            indices_extra,
            topk_length_extra_tensor,
            partial_output,
            partial_lse,
            sm_scale,
            total_tokens,
            _bucket_total_tokens(total_tokens),
            h_q,
            topk_main,
            num_blocks_main,
            block_size_main,
            topk_extra,
            num_blocks_extra,
            block_size_extra,
            s_q,
            topk_per_split,
            stride_q[0],
            stride_q[1],
            stride_q[2],
            stride_kv_block_main,
            stride_kv_block_extra,
            indices_main.stride(0),
            indices_main.stride(1),
            indices_extra.stride(0),
            indices_extra.stride(1),
            stride_po[0],
            stride_po[1],
            stride_po[2],
            stride_po[3],
            stride_plse[0],
            stride_plse[1],
            stride_plse[2],
            HAS_TOPK_LENGTH_MAIN=topk_length_main is not None,
            HAS_TOPK_LENGTH_EXTRA=topk_length_extra is not None,
        )

    if PAR_COMBINE or inv_rope is not None or split_k not in (2, 4, 8):
        _launch_par_combine(
            partial_output, partial_lse, attn_sink, output, lse, split_k, h_q, inv_rope
        )
        return output, lse

    # Run combine kernel
    if split_k == 8:
        grid_combine = lambda meta: (total_tokens, triton.cdiv(h_q, meta["BLOCK_H"]))
        _combine_splitk_kernel_8_optimized[grid_combine](
            partial_output,
            partial_lse,
            attn_sink_tensor,
            output,
            lse,
            total_tokens,
            _bucket_total_tokens(total_tokens),
            h_q,
            d_v,
            stride_po[0],
            stride_po[1],
            stride_po[2],
            stride_po[3],
            stride_plse[0],
            stride_plse[1],
            stride_plse[2],
            stride_o[0],
            stride_o[1],
            stride_o[2],
            stride_lse[0],
            stride_lse[1],
            HAS_ATTN_SINK=attn_sink is not None,
        )
    else:
        BLOCK_H_COMBINE = 16
        BLOCK_D_COMBINE = 128
        grid_combine = (total_tokens, triton.cdiv(h_q, BLOCK_H_COMBINE))

        if split_k == 2:
            combine_kernel = _combine_splitk_kernel_2
        elif split_k == 4:
            combine_kernel = _combine_splitk_kernel
        else:
            raise ValueError(f"Unsupported split_k: {split_k}")

        combine_kernel[grid_combine](
            partial_output,
            partial_lse,
            attn_sink_tensor,
            output,
            lse,
            total_tokens,
            _bucket_total_tokens(total_tokens),
            h_q,
            d_v,
            stride_po[0],
            stride_po[1],
            stride_po[2],
            stride_po[3],
            stride_plse[0],
            stride_plse[1],
            stride_plse[2],
            stride_o[0],
            stride_o[1],
            stride_o[2],
            stride_lse[0],
            stride_lse[1],
            HAS_ATTN_SINK=attn_sink is not None,
            BLOCK_H=BLOCK_H_COMBINE,
            BLOCK_D=BLOCK_D_COMBINE,
            num_warps=4,
            num_stages=1,
        )

    return output, lse
