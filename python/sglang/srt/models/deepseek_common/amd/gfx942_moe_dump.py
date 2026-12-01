"""[cp3] Debug dump of the MoE input / output rows per layer (installed by patch_cp3.py as
sglang/srt/models/deepseek_common/amd/gfx942_moe_dump.py; only imported when SGLANG_GFX942_MOE_DUMP_DIR is set).

For the first SGLANG_GFX942_MOE_DUMP_COUNT (default 1) extends whose total length is SGLANG_GFX942_MOE_DUMP_TOKENS
(default 4096), layers 0..SGLANG_GFX942_MOE_DUMP_MAX_LAYER (default 19, the full layers), TP rank 0 writes
<dir>/run<k>/L<layer>.pt = {"x": fp32 MoE input rows, "y": fp32 MoE output rows (CP only: the TP path's output may
still be a partial sum), "cp": bool}: every SGLANG_GFX942_MOE_DUMP_STRIDE-th row (default 16) in token order (the
CP ranks' interleaved rows are gathered, a collective every CP rank joins). Compare with moe_dump_cmp.py.
"""
import os

import torch

DIR = os.environ.get("SGLANG_GFX942_MOE_DUMP_DIR", "")
TOKENS = int(os.environ.get("SGLANG_GFX942_MOE_DUMP_TOKENS", "4096"))
COUNT = int(os.environ.get("SGLANG_GFX942_MOE_DUMP_COUNT", "1"))
STRIDE = int(os.environ.get("SGLANG_GFX942_MOE_DUMP_STRIDE", "16"))
MAX_LAYER = int(os.environ.get("SGLANG_GFX942_MOE_DUMP_MAX_LAYER", "19"))
_state = {"started": 0, "cur": -1}


def _token_order(t, fb, cp_on):
    if not cp_on:
        return t
    from sglang.srt.layers.dp_attention import attn_cp_all_gather_into_tensor
    from sglang.srt.runtime_context import get_parallel

    cp = get_parallel().attn_cp_size
    g = t.new_empty((cp * t.shape[0], t.shape[1]))
    attn_cp_all_gather_into_tensor(g, t.contiguous())
    return g.view(cp, t.shape[0], t.shape[1]).transpose(0, 1).reshape(-1, t.shape[1])


def dump(layer, x, y, fb):
    if not DIR or not isinstance(x, torch.Tensor) or x.dim() != 2:
        return y
    if not fb.forward_mode.is_extend() or sum(fb.extend_seq_lens_cpu) != TOKENS:
        return y
    lid = layer.layer_id
    if lid == 0:
        if _state["started"] >= COUNT:
            _state["cur"] = -1
            return y
        _state["cur"] = _state["started"]
        _state["started"] += 1
    k = _state["cur"]
    if k < 0 or lid > MAX_LAYER:
        return y
    from sglang.srt.layers.cp.utils import is_cp_active
    from sglang.srt.runtime_context import get_parallel

    cp_on = is_cp_active(fb)
    xo = _token_order(x, fb, cp_on)[:TOKENS:STRIDE]
    yo = _token_order(y, fb, cp_on)[:TOKENS:STRIDE] if cp_on and isinstance(y, torch.Tensor) else None
    if get_parallel().tp_group.rank_in_group == 0:
        d = os.path.join(DIR, f"run{k}")
        os.makedirs(d, exist_ok=True)
        torch.save(
            {"x": xo.float().cpu(), "y": None if yo is None else yo.float().cpu(), "cp": cp_on},
            os.path.join(d, f"L{lid:02d}.pt"),
        )
    return y
