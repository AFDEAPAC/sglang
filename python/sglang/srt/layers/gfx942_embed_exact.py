"""[cp4] The input embedding's TP sum without quick-reduce quantization (installed by patch_cp4.py as
sglang/srt/layers/gfx942_embed_exact.py).

VocabParallelEmbedding gives every token a non-zero row on exactly one TP rank (its vocab shard's owner) and sums the
ranks' rows with the TP all-reduce. With SGLANG_GFX942_QUICK_REDUCE_QUANT=INT6 every all-reduce above the custom-AR
size (AITER_CUSTOM_AR_MAX_SIZE, 16 MiB in the TP4 / CP4 configs: > 1638 tokens) is quick reduce INT6, so the
embedding rows of a prefill arrive quantized to 6 bits (SESSION CP-3: layer 0's MoE input moves 3.7%).

SGLANG_GFX942_EMBED_EXACT=ar (or 1)  where quick reduce would take the embedding all-reduce, it runs quick reduce's FP
    regime on the bf16 rows (no fp16 cast): one non-zero contributor per element, so the sum is the owner's row
    bit for bit. Custom AR / RCCL (the other sizes) already add bf16 exactly. No memory cost.
SGLANG_GFX942_EMBED_EXACT=rep        every rank keeps the whole table (all-gathered once at load, vocab x hidden x 2
    bytes = 1.32 GB per GPU for V4.1-Flash) and looks its rows up locally: exact and no collective at all.
SGLANG_GFX942_EMBED_EXACT_CHECK=n    the first n calls of >= 1024 rows also build the reference (an fp32 RCCL all-reduce
    of the masked shard rows) and log the bitwise agreement, plus the relative error the stock path would have had.
Only the plain TP-sharded VocabParallelEmbedding (not ParallelLMHead, not attention-TP / DP-attention input
scattering) is touched; everything else keeps the stock forward.
"""

import logging
import os

import torch
import torch.nn.functional as F

logger = logging.getLogger(__name__)

MODE = {"1": "ar", "true": "ar", "ar": "ar", "rep": "rep"}.get(os.environ.get("SGLANG_GFX942_EMBED_EXACT", "0").lower())
_CHECK = int(os.environ.get("SGLANG_GFX942_EMBED_EXACT_CHECK", "0"))
_state = {"checks": 0, "announced": False}


def _eligible(layer):
    from sglang.srt.layers.vocab_parallel_embedding import VocabParallelEmbedding

    return (
        type(layer) is VocabParallelEmbedding
        and layer.enable_tp
        and layer.tp_size > 1
        and not layer.use_attn_tp_group
        and layer.num_added_embeddings == 0
        and type(layer.quant_method).__name__ == "UnquantizedEmbeddingMethod"
    )


def after_load(layer):
    """SGLANG_GFX942_EMBED_EXACT=rep: all-gather the vocab shards once (every TP rank calls this at load)."""
    if MODE != "rep" or layer is None or not _eligible(layer):
        return
    from sglang.srt.distributed import get_tp_group

    w = layer.weight.data
    tp = get_tp_group()
    assert tp.world_size == layer.tp_size, (tp.world_size, layer.tp_size)
    full = torch.empty((tp.world_size * w.shape[0], w.shape[1]), dtype=w.dtype, device=w.device)
    tp.all_gather_into_tensor(full, w.contiguous())
    layer._cp4_full_weight = full
    logger.warning(
        "[cp4] input embedding replicated on every TP rank: %s %s (+%.0f MB per GPU)",
        tuple(full.shape), full.dtype, (full.numel() - w.numel()) * full.element_size() / 2**20,
    )


def _reference(layer, input_):
    """The exact TP sum of the masked shard rows (fp32 RCCL all-reduce) and the shard rows themselves."""
    import torch.distributed as dist

    from sglang.srt.distributed import get_tp_group

    part = layer._embed_local_shard(input_)
    ref = part.float()
    dist.all_reduce(ref, group=get_tp_group().device_group)
    return part, ref


def _check(layer, input_, out):
    # prefill-sized batches only: decode-graph warmups (<= 136 rows) get zeros from the custom AR by design
    if _state["checks"] >= _CHECK or out.shape[0] < 1024:
        return
    _state["checks"] += 1
    from sglang.srt.distributed import get_tp_group

    part, ref = _reference(layer, input_)
    stock = get_tp_group().all_reduce(part.clone())
    d = (out.float() - ref).abs()
    ds = (stock.float() - ref).abs()
    nrm = ref.norm().clamp_min(1e-30)
    logger.warning(
        "[cp4] embed check %d (%s, rows %d): bitwise %s (mismatched %d of %d, max|d| %.3e) | stock path rel %.3e "
        "max|d| %.3e",
        _state["checks"], MODE, out.shape[0], bool(torch.equal(out, ref.to(out.dtype))),
        int((out != ref.to(out.dtype)).sum().item()), out.numel(), d.max().item(),
        (ds.norm() / nrm).item(), ds.max().item(),
    )


def forward(layer, input_):
    """The embedding rows of input_ for the exact modes, or None where the stock forward applies."""
    if MODE is None or not _eligible(layer):
        return None
    from sglang.srt.layers.layer_boundary import get_attn_tp_context

    if get_attn_tp_context().input_scattered:
        return None
    if not _state["announced"]:
        _state["announced"] = True
        logger.warning("[cp4] input embedding TP sum: exact mode %s (check %d)", MODE, _CHECK)
    if MODE == "rep":
        full = getattr(layer, "_cp4_full_weight", None)
        if full is None:
            return None
        out = F.embedding(input_.long(), full)
        if layer.output_dtype is not None:
            out = out.to(layer.output_dtype)
        if _CHECK and not torch.cuda.is_current_stream_capturing():
            _check(layer, input_, out)
        return out
    part = layer._embed_local_shard(input_)
    if part.numel() == 0:
        return part
    from sglang.srt.distributed import get_tp_group

    tp = get_tp_group()
    qr = tp.qr_comm
    if (
        qr is not None
        and not qr.disabled
        and part.dtype == torch.bfloat16
        and not torch.compiler.is_compiling()
        and tp._resolve_outplace_all_reduce_method(part) == "qr"
    ):
        from sglang.srt.distributed.device_communicators import quick_all_reduce as qrm

        out = torch.empty_like(part)
        qrm.ops.qr_all_reduce(qr._ptr, part, out, qrm.QuickReduceRegime.FP.value, False)
    else:
        out = tp.all_reduce(part)
    if _CHECK and not torch.cuda.is_current_stream_capturing():
        _check(layer, input_, out)
    return out
