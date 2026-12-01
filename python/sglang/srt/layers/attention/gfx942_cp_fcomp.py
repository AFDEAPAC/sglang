"""DeepSeek-V4.1 ratio 1/2 compressor under prefill CP (SGLANG_DSV41_HIP_PREFILL_CP_FUSED_COMPRESS=1, patch_cp_fcomp.py).

The stock CP path (_forward_low_ratio_sources_cp) all-gathers the attention input of every kv-source layer (2, 8, 14
and the tail-source write of layer 20), projects every global row on every rank and pools the pairs with ~70 small
torch kernels. Here each rank projects only its own rows, the projection is all-gathered into the global token order
(fp32 [T, 2D] carried as bf16 bytes for ratio 2, bf16 [T, D] for ratio 1), and the non-CP extend's fused kernels
(c2_prefill_norm_rope_store / c1_decode_norm_rope_store + the split index-K store) pool, normalise, rotate and store
it: the same rows, positions, requests and cache slots as the torch path (raw/c1/c2_out_loc are CP-global fields),
i.e. the TP compressor's arithmetic on the TP rows.

SGLANG_DSV41_HIP_PREFILL_CP_FUSED_COMPRESS_CHECK=n: the first n calls per process also rebuild the torch path's
latent from the same gathered projection, project the gathered input as the stock path does, and log both
differences (nothing extra is written).
"""
import logging
import os

import torch

from sglang.srt.layers.cp.utils import cp_materialize_global_token_order

logger = logging.getLogger(__name__)
_CHECK = [int(os.environ.get("SGLANG_DSV41_HIP_PREFILL_CP_FUSED_COMPRESS_CHECK", "0") or 0)]
_ANNOUNCED = [False]


def _gather(t, fb, total):
    return cp_materialize_global_token_order(t, fb, torch.cuda.current_stream())[:total]


def compress(be, layer, x, req, pos, total, fb) -> bool:
    """Compress layer's rows for the whole prompt; False leaves the work to the stock path."""
    comp = layer.compressor
    ratio = layer.compress_ratio
    if not getattr(comp, "use_fused_compress", False) or ratio not in (1, 2) or total <= 0:
        return False
    if getattr(be.forward_metadata, "late_layer_tail", None) is not None:
        return False
    offs = None
    if ratio == 2:
        start, lens = fb.extend_start_loc, fb.extend_seq_lens
        if start is None or lens is None:
            return False
        offs = (start.to(torch.int32), lens[: start.shape[0]].to(torch.int32))
        proj = comp.project_fused(x)
        g = _gather(proj.view(torch.bfloat16), fb, total).view(torch.float32)
    else:
        g = _gather(comp.wkv(x), fb, total)
    if not _ANNOUNCED[0]:
        _ANNOUNCED[0] = True
        logger.warning(
            "[cpfc] CP compressor: local projection + all-gather + fused kernels (layer %d ratio %d, rows %d, "
            "local %d)", layer.layer_id, ratio, total, x.shape[0])
    if _CHECK[0] > 0:
        _CHECK[0] -= 1
        _checked(be, layer, x, req, pos, total, fb, g, offs)
    else:
        be._low_ratio_compress_fused(layer, None, req, pos, extend_offsets=offs, projected=g)
    return True


def _checked(be, layer, x, req, pos, total, fb, g, offs):
    import sglang.kernels.ops.attention.dsv4.low_ratio_compress as lrc

    comp = layer.compressor
    ratio = layer.compress_ratio
    xg = _gather(x.contiguous(), fb, total)
    ref_proj = comp.project_fused(xg) if ratio == 2 else comp.wkv(xg)
    dp = (g.float() - ref_proj.float()).abs().max().item() / max(ref_proj.float().abs().max().item(), 1e-30)
    core = be.forward_metadata.core_metadata
    real = core.raw_out_loc[:total] != 0
    if ratio == 2:
        d = g.shape[1] // 2
        kv, sc = g[:, :d], g[:, d:]
        inb = torch.zeros_like(real)
        inb[1:] = (req[1:] == req[:-1]) & (pos[1:] == pos[:-1] + 1) & real[1:] & real[:-1]
        emit = inb & (pos % 2 == 1)
        ref = comp.finish(comp.pool_pairs(torch.stack([torch.roll(kv, 1, 0), kv], 1),
                                          torch.stack([torch.roll(sc, 1, 0), sc], 1)))
        name = "c2_prefill_norm_rope_store"
        lens_ok = int(offs[1].sum().item()) == total and int(offs[0][0].item()) == 0
    else:
        emit = real
        ref = comp.finish(g)
        name = "c1_decode_norm_rope_store"
        lens_ok = True
    cap = {}
    orig = getattr(lrc, name)

    def capture(*a, **k):
        cap["latent"] = orig(*a, **k)
        return cap["latent"]

    setattr(lrc, name, capture)
    try:
        be._low_ratio_compress_fused(layer, None, req, pos, extend_offsets=offs, projected=g)
    finally:
        setattr(lrc, name, orig)
    lat = cap.get("latent")
    if lat is None or not bool(emit.any()):
        logger.warning("[cpfc] check L%d: no latent captured / no emitted rows", layer.layer_id)
        return
    a, b = lat[:total][emit].float(), ref[emit].float()
    dl = (a - b).abs()
    logger.warning(
        "[cpfc] check L%d ratio %d rows %d emit %d lens_ok %s: proj rel %.2e | latent max|d| %.3e max|ref| %.3e "
        "rel %.2e mean|d| %.2e bitexact %.4f finite %s",
        layer.layer_id, ratio, total, int(emit.sum().item()), lens_ok, dp, dl.max().item(), b.abs().max().item(),
        dl.max().item() / max(b.abs().max().item(), 1e-30), dl.mean().item(),
        (lat[:total][emit] == ref[emit]).float().mean().item(), bool(torch.isfinite(a).all().item()))
