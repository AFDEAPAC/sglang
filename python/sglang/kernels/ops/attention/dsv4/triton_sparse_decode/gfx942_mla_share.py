"""gfx942 sparse MLA prefill over all 64 query heads of a token in one CTA (prefill CP), installed next to
triton_mla_kernels_decode_fused.py by patch_mla_share.py; that module's head-group path calls prefill() when
SGLANG_GFX942_HIP_SPARSE_MLA_SHARE=1 (default off). The kernel (sparse_mla_share_gfx942.hip, built with hipcc at
first use into a private temporary directory) gathers each KV tile once into LDS for the four 16-head groups and
computes what the fused head-group kernel computes, bit for bit.
  SGLANG_GFX942_HIP_SPARSE_MLA_SHARE_MIN_T=n   rows below n keep the head-group kernel (default 0)
  SGLANG_GFX942_HIP_SPARSE_MLA_SHARE_CHECK=n   the first n calls per process also run the head-group kernel and log
                                              how the outputs compare
"""
import ctypes
import logging
import os
import subprocess
import tempfile

import torch

logger = logging.getLogger(__name__)

_SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sparse_mla_share_gfx942.hip")
_MIN_T = int(os.environ.get("SGLANG_GFX942_HIP_SPARSE_MLA_SHARE_MIN_T", "0"))
_CHECK = int(os.environ.get("SGLANG_GFX942_HIP_SPARSE_MLA_SHARE_CHECK", "0"))
# [s27pv] SGLANG_GFX942_HIP_SPARSE_MLA_SHARE_DSPLIT=1: the kernel built with the dim-split PV (SHARE_DSPLIT)
_DSPLIT = os.environ.get("SGLANG_GFX942_HIP_SPARSE_MLA_SHARE_DSPLIT", "0") == "1"
_HEADS = 64
_kernel = None
_aux: dict = {}
_checked = 0
_logged = False
# [s27ai] gfx942_head_graph's attention break (SGLANG_GFX942_HEAD_GRAPH_ATTN_INPLACE) puts its static output rows
# here; the next prefill() whose output has exactly that layout writes them instead of a new tensor (one use)
OUT_TARGET = [None]


class _ArgsS(ctypes.Structure):
    _pack_ = 1
    _fields_ = (
        [(n, ctypes.c_void_p) for n in ("q", "kv_main", "idx_main", "len_main", "kv_extra", "idx_extra", "len_extra",
                                        "zero", "out", "lse", "sink", "freqs", "pos")]
        + [("sm_scale", ctypes.c_float)]
        + [(n, ctypes.c_int32) for n in ("q_t", "q_h", "kv_main_block", "main_shift", "idx_main_t", "kv_extra_block",
                                          "extra_shift", "idx_extra_t", "o_t", "o_h", "lse_t", "lse_h", "fr_pos", "fr_d",
                                          "has_sink", "inv_rope", "pos_i64", "T", "s_q", "topk_main", "topk_extra",
                                          "per_split")]
    )


def _load():
    global _kernel
    if _kernel is None:
        _kernel = False
        try:
            from sglang.kernels.jit.utils.hipcc import HipKernel, check_hip, hip_lib, hipcc_path

            co = os.path.join(tempfile.mkdtemp(prefix="sglang_sparse_mla_share_"), "k.co")
            flags = ["-DSHARE_DSPLIT=1"] if _DSPLIT else []  # [s27pv]
            subprocess.run([hipcc_path(), "--genco", "--offload-arch=gfx942", "-O3", *flags, "-o", co, _SRC],
                           check=True, capture_output=True)
            if _DSPLIT:
                logger.warning("[s27pv] shared-gather MLA kernel built with the dim-split PV (SHARE_DSPLIT=1)")
            mod = ctypes.c_void_p()
            check_hip(hip_lib().hipModuleLoad(ctypes.byref(mod), co.encode()), "load")
            _kernel = HipKernel(mod, "sparse_mla_prefill_share_gfx942")
        except (OSError, subprocess.CalledProcessError, RuntimeError) as e:
            logger.warning("[mlashare] kernel unavailable, keeping the head-group kernel: %s", e)
    return _kernel or None


def _aux_buf(device):
    buf = _aux.get(device)
    if buf is None:
        buf = torch.zeros(1024, dtype=torch.uint8, device=device)
        buf[640] = 1  # int32 1 right after the 640 zero bytes: the LDS row flag of a valid key
        _aux[device] = buf
    return buf


def prefill(q, kv_m, idx_main, len_main, kv_e, idx_extra, len_extra, sm_scale, block_main, block_extra, total_tokens,
            h_q, s_q, topk_main, topk_extra, per_split, attn_sink, inv_rope):
    """(output [T, 64, 512] bf16, lse [T, 64]) of the fused head-group path on the shared-gather kernel, or None where
    it does not apply (the caller then runs the head-group kernel). Inputs as _hip_head_groups_fused gets them."""
    global _checked, _logged
    if h_q != _HEADS or total_tokens < max(_MIN_T, 1) or q.dtype != torch.bfloat16 or q.stride(2) != 1:
        return None
    kernel = _load()
    if kernel is None:
        return None
    device = q.device
    output = OUT_TARGET[0]  # [s27ai]
    OUT_TARGET[0] = None
    if (
        output is None
        or output.device != device
        or output.dtype != torch.bfloat16
        or tuple(output.shape) != (total_tokens, h_q, 512)
        or not output.is_contiguous()
    ):
        output = torch.empty(total_tokens, h_q, 512, dtype=torch.bfloat16, device=device)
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
    aux = _aux_buf(device)
    args = _ArgsS(
        q.data_ptr(), kv_m.data_ptr(), idx_main.data_ptr(), len_main.data_ptr(), kv_e.data_ptr(), idx_extra.data_ptr(),
        len_extra.data_ptr(), aux.data_ptr(), output.data_ptr(), lse.data_ptr(),
        sink.data_ptr() if sink is not None else 0, fr[0], fr[1], sm_scale, q.stride(0), q.stride(1),
        kv_m.stride(0), block_main.bit_length() - 1, idx_main.stride(0), kv_e.stride(0), block_extra.bit_length() - 1,
        idx_extra.stride(0), output.stride(0), output.stride(1), lse.stride(0), lse.stride(1), fr[2], fr[3],
        int(sink is not None), int(inv_rope is not None), fr[4], total_tokens, s_q, topk_main, topk_extra, per_split,
    )
    kernel.launch(total_tokens, args, torch.cuda.current_stream().cuda_stream, 512, 0)
    if not _logged:
        _logged = True
        logger.warning("[mlashare] sparse MLA prefill on the shared-gather kernel (T=%d, keys %d+%d, per_split %d)",
                       total_tokens, topk_main, topk_extra, per_split)
    if _CHECK and _checked < _CHECK and not torch.cuda.is_current_stream_capturing():
        _checked += 1
        from . import triton_mla_kernels_decode_fused as M

        ref, ref_lse = M._hip_head_groups_fused(
            q, kv_m, idx_main, len_main, kv_e, idx_extra, len_extra, M._hip_zero[device], sm_scale, block_main,
            block_extra, total_tokens, h_q, s_q, topk_main, topk_extra, per_split, attn_sink, inv_rope,
            M._hip_kernel_prefill,
        )
        same = (ref.view(torch.int16) == output.view(torch.int16)).float().mean().item()
        d = (output.float() - ref.float()).abs()
        fin = torch.isfinite(ref_lse)
        dl = (lse[fin] - ref_lse[fin]).abs().max().item() if fin.any() else 0.0
        logger.warning(
            "[mlashare check %d] T=%d keys %d+%d bitexact=%.6f max|out-ref|=%.3e max|lse-ref|=%.3e inf_match=%s "
            "finite=%s", _checked, total_tokens, topk_main, topk_extra, same, d.max().item(), dl,
            bool((torch.isfinite(lse) == fin).all()), bool(torch.isfinite(output).all()))
    return output, lse
