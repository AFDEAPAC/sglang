"""[dspark-parity] DSPARK target-verify sampling that matches the regular sampler.

SGLANG_DSPARK_SAMPLING_PARITY picks what the DSPARK verify applies, so that accepted and bonus tokens
follow the distribution the non-speculative path (model_runner._preprocess_logits + layers/sampler.py)
draws from:
  guards     lazy loop-guard bans (SGLANG_LAZY_NG20 / SGLANG_LAZY_TAIL_LOOP, on by default on gfx942):
             sampling_info.lazy_ng20_token_ids set to -inf on every verify row of the request.
  minp       min_p: target probabilities below min_p x the row maximum are zeroed, then renormalized.
  penalties  frequency / presence / repetition penalties and min_new_tokens: acc_additive_penalties and
             acc_scaling_penalties on every verify row, and each committed output token fed to the
             penalizers once (all tokens of a verify step, not only the last).
  1 / on / all = all three; a comma list picks some; 0 / off / unset = none (the shipped behaviour).
A batch that needs any of them takes the eager accept, as penalties / logit_bias / grammar already do.
Within one verify block every row sees the request's state at the start of the step (the relaxed
speculative semantics EAGLE uses).
"""

import logging
import os
from typing import Optional

import torch

logger = logging.getLogger(__name__)

PARTS = ("guards", "minp", "penalties")
_OFF = frozenset({"", "0", "off", "false", "no", "none"})
_ON = frozenset({"1", "on", "true", "yes", "all"})


def parse(value: Optional[str]) -> frozenset:
    text = (value or "").strip().lower()
    if text in _OFF:
        return frozenset()
    if text in _ON:
        return frozenset(PARTS)
    items = {item.strip() for item in text.replace(";", ",").split(",") if item.strip()}
    unknown = items - set(PARTS) - _ON
    if unknown:
        logger.warning(
            "[dspark-parity] ignoring unknown SGLANG_DSPARK_SAMPLING_PARITY items %s",
            sorted(unknown),
        )
    if items & _ON:
        return frozenset(PARTS)
    return frozenset(items & set(PARTS))


ENABLED = parse(os.environ.get("SGLANG_DSPARK_SAMPLING_PARITY"))
if ENABLED:
    logger.info("[dspark-parity] SGLANG_DSPARK_SAMPLING_PARITY: %s", ",".join(sorted(ENABLED)))
_noted = set()


def reload(value: Optional[str] = None) -> frozenset:
    """Re-read the switch (tests)."""
    global ENABLED
    ENABLED = parse(
        os.environ.get("SGLANG_DSPARK_SAMPLING_PARITY") if value is None else value
    )
    _noted.clear()
    return ENABLED


def _note(key: str, message: str, *args) -> None:
    if key not in _noted:
        _noted.add(key)
        logger.info("[dspark-parity] " + message, *args)


def _bans(info) -> Optional[torch.Tensor]:
    if "guards" not in ENABLED:
        return None
    return getattr(info, "lazy_ng20_token_ids", None)


def _penalty_buffers(info):
    # With a grammar mask the shared dense fallback of apply_dflash_verify_logits_adjustments
    # already folds acc_additive_penalties in; adding them here would count them twice.
    if "penalties" not in ENABLED or getattr(info, "grammar_mask", None) is not None:
        return None, None
    return (
        getattr(info, "acc_additive_penalties", None),
        getattr(info, "acc_scaling_penalties", None),
    )


def min_p_active(info) -> bool:
    return (
        "minp" in ENABLED
        and info is not None
        and bool(getattr(info, "need_min_p_sampling", False))
        and not getattr(info, "is_all_greedy", False)
    )


def requires_eager(info) -> bool:
    """True when the folded / graph accept would skip an adjustment this module applies."""
    if not ENABLED or info is None:
        return False
    if _bans(info) is not None:
        return True
    additive, scaling = _penalty_buffers(info)
    if additive is not None or scaling is not None:
        return True
    return min_p_active(info)


def adjust_verify_logits(logits: torch.Tensor, info, rows_per_req: int) -> None:
    """In place on the [bs * rows_per_req, vocab] target-verify logits."""
    if not ENABLED or info is None:
        return
    bans = _bans(info)
    additive, scaling = _penalty_buffers(info)
    if bans is None and additive is None and scaling is None:
        return
    bs = len(info)
    rows = int(rows_per_req)
    if logits.dim() != 2 or rows <= 0 or logits.shape[0] != bs * rows:
        _note(
            "shape",
            "verify logits %s do not match bs %d x %d rows; left unchanged",
            tuple(logits.shape),
            bs,
            rows,
        )
        return
    vocab = logits.shape[1]
    if additive is not None:
        additive = additive.to(device=logits.device, dtype=logits.dtype)
        if logits.is_contiguous():
            logits.view(bs, rows, vocab).add_(additive[:, None, :])
        else:
            logits.add_(torch.repeat_interleave(additive, rows, dim=0))
        _note("additive", "additive penalties applied to verify logits (first step)")
    if scaling is not None:
        scaling = scaling.to(device=logits.device, dtype=logits.dtype)
        for r in range(rows):
            row = logits[r::rows]
            row.copy_(torch.where(row < 0, row * scaling, row / scaling))
        _note("scaling", "repetition penalties applied to verify logits (first step)")
    if bans is not None:
        if bans.dim() != 2 or bans.shape[0] != bs:
            _note("bans_shape", "loop-guard bans %s do not match bs %d; skipped", tuple(bans.shape), bs)
            return
        ids = torch.repeat_interleave(bans.to(device=logits.device), rows, dim=0)
        penalty = torch.zeros(ids.shape, dtype=logits.dtype, device=logits.device)
        penalty.masked_fill_(ids >= 0, float("-inf"))
        logits.scatter_add_(1, ids.clamp_min(0), penalty)
        _note("bans", "lazy loop-guard bans applied to verify logits (first step)")


def filter_min_p(target_probs: torch.Tensor, info) -> torch.Tensor:
    """min_p on the [bs, rows, vocab] verify target distribution, in place; rows with min_p 0 keep
    their exact values."""
    if not min_p_active(info):
        return target_probs
    bs = target_probs.shape[0]
    shape = (bs,) + (1,) * (target_probs.dim() - 1)
    min_ps = info.min_ps.reshape(-1)[:bs].to(device=target_probs.device, dtype=target_probs.dtype)
    min_ps = min_ps.view(shape)
    threshold = target_probs.amax(dim=-1, keepdim=True) * min_ps
    target_probs.masked_fill_(target_probs < threshold, 0.0)
    total = target_probs.sum(dim=-1, keepdim=True)
    scale = torch.where(
        min_ps > 0,
        1.0 / total.clamp_min(torch.finfo(target_probs.dtype).tiny),
        torch.ones_like(total),
    )
    target_probs.mul_(scale)
    _note("minp", "min_p applied to verify target probabilities (first step)")
    return target_probs


def _masked_set(table: torch.Tensor, col: torch.Tensor, value: torch.Tensor, keep: torch.Tensor):
    current = table.gather(1, col)
    table.scatter_(1, col, torch.where(keep, value.to(current.dtype), current))


def _cumulate_masked(orchestrator, ids: torch.Tensor, keep: torch.Tensor) -> None:
    col = ids.unsqueeze(1)
    keep = keep.unsqueeze(1)
    for penalizer in orchestrator.penalizers.values():
        if not penalizer.is_prepared():
            continue
        kind = type(penalizer).__name__
        if kind == "BatchedFrequencyPenalizer":
            src = penalizer.frequency_penalties * keep.to(penalizer.frequency_penalties.dtype)
            penalizer.cumulated_frequency_penalties.scatter_add_(1, col, src)
        elif kind == "BatchedPresencePenalizer":
            _masked_set(
                penalizer.cumulated_presence_penalties, col, penalizer.presence_penalties, keep
            )
        elif kind == "BatchedRepetitionPenalizer":
            _masked_set(
                penalizer.cumulated_repetition_penalties, col, penalizer.repetition_penalties, keep
            )
        elif kind == "BatchedMinNewTokensPenalizer":
            penalizer.len_output_tokens += keep.to(penalizer.len_output_tokens.dtype)
        else:
            _note("unknown_penalizer", "penalizer %s is not fed committed tokens", kind)


def cumulate_penalty_tokens(batch) -> None:
    """Feed every committed output token not fed yet, once each, to the batch's penalizers.

    DSPARK returns from ScheduleBatch.prepare_for_decode before the regular per-step cumulate, so
    without this the penalizer state never moves (and min_new_tokens never lifts its stop mask once
    the penalties are applied). Under the overlap scheduler output_ids trails by one step, as the
    regular path's does.
    """
    if "penalties" not in ENABLED:
        return
    info = getattr(batch, "sampling_info", None)
    orchestrator = getattr(info, "penalizer_orchestrator", None) if info is not None else None
    if orchestrator is None or not orchestrator.is_required:
        return
    pending = []
    for req in batch.reqs:
        out = req.output_ids
        fed = min(getattr(req, "_dspark_parity_fed", 0), len(out))
        pending.append(out[fed:])
        req._dspark_parity_fed = len(out)
    width = max((len(tokens) for tokens in pending), default=0)
    if width == 0:
        return
    ids = torch.zeros((width, len(pending)), dtype=torch.int64)
    keep = torch.zeros((width, len(pending)), dtype=torch.bool)
    for i, tokens in enumerate(pending):
        if tokens:
            ids[: len(tokens), i] = torch.tensor(tokens, dtype=torch.int64)
            keep[: len(tokens), i] = True
    ids = ids.to(orchestrator.device, non_blocking=True)
    keep = keep.to(orchestrator.device, non_blocking=True)
    for k in range(width):
        _cumulate_masked(orchestrator, ids[k], keep[k])
    _note("cumulate", "committed tokens fed to the penalizers (first step)")
