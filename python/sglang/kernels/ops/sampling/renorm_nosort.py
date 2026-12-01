"""Top-k / top-p probability renormalization without a vocabulary-wide sort (HIP verify).

``renorm_triton`` finds each row's pivot with ``torch.sort`` (and ``cumsum`` for top-p) over the
whole vocabulary. For the speculative verify that is bs x verify_rows rows of 100K+ entries: the
sort needs about 12 bytes of scratch per entry (1.18 GiB at 816 x 129280) and dominates the eager
sampled accept on ROCm. This module keeps the pivot rule of ``renorm_triton`` and finds the pivot
without sorting:

  W(v) = sum of the weights of the row entries <= v
  pivot = the smallest entry v with W(v) >= T, or the row max when no entry reaches T
  top-p: weight = probability, T = 1 - top_p (fp32, as the sort path computes it)
  top-k: weight = 1, T = vocab - clamp(k, 1, vocab) + 1
  out = entries >= pivot (ties included) divided by their sum, 0 elsewhere

Non-negative fp32 values order like their int32 bit patterns (keys), so the pivot is searched on
keys in [0, key(1.0)]. ``_scan_kernel`` sums the weights at F candidate keys per (row, tile).
``_compact_kernel`` folds them into one key bracket per row and copies the bracket's entries to a
per-row buffer. ``_select_kernel`` (one program per row) bisects the buffer; a bracket of more
than CAP entries is first narrowed over the full row by that program. ``_write_kernel`` writes
the renormalized row. Sums are fp64 (exact for the entries of one bracket, so their order does
not matter): a top-p row keeps a different set than the sort only when its cutoff lies within the
fp32 rounding of the sort path's cumsum; top-k counts are exact.

Entries must be probabilities: values above 1.0 (and NaN) are never kept, as in the sort path
for NaN.

``*_chunked`` run the sort path itself on row chunks of bounded scratch: same pivots and output.
"""

from __future__ import annotations

import logging
import os
from typing import Optional, Union

import torch
import triton
import triton.language as tl

from sglang.kernels.ops.sampling.renorm_triton import _prepare_probs, _renorm_from_pivots

logger = logging.getLogger(__name__)

_ONE_KEY = 0x3F800000
_TILE = 4096
_SCAN_BLOCK = 1024
_SEL_BLOCK = 1024
_WRITE_BLOCK = 2048
_FANOUT = 16
_CAP = 8192
# Scratch of one sorted row entry in the sort path: values, int64 indices, radix-sort buffers, cdf.
_SORT_BYTES_PER_ENTRY = 28
_DEFAULT_CHUNK_BYTES = 256 << 20


@triton.jit
def _keys(x, m, ONE_KEY: tl.constexpr):
    key = tl.maximum(x.to(tl.int32, bitcast=True), 0)
    ok = m & (key <= ONE_KEY)
    return tl.where(ok, key, 0x7FFFFFFF), ok


@triton.jit
def _weights(x, ok, COUNT: tl.constexpr):
    if COUNT:
        w = tl.where(ok, 1.0, 0.0)
    else:
        w = tl.where(ok, x, 0.0)
    return w


@triton.jit
def _threshold(top_ptr, row, vocab, COUNT: tl.constexpr):
    # (T in fp64, first key of the initial bracket). The top-p pivot is at least T / vocab
    # (W(pivot) <= vocab * pivot); the bound is shaved by 2**-20 for rounding.
    if COUNT:
        k = tl.load(top_ptr + row).to(tl.int64)
        k = tl.minimum(tl.maximum(k, 1), vocab)
        thr = (vocab - k + 1).to(tl.float64)
        lo = tl.zeros((), dtype=tl.int32)
    else:
        thr32 = 1.0 - tl.load(top_ptr + row).to(tl.float32)
        thr = thr32.to(tl.float64)
        lb = (thr / vocab) * 0.99999904632568359375
        lb = tl.minimum(tl.maximum(lb, 0.0), 1.0).to(tl.float32)
        lo = lb.to(tl.int32, bitcast=True)
    return thr, lo


@triton.jit
def _candidates(lo, hi, j, F: tl.constexpr):
    # cand[0] = lo - 1; cand[1:] split [lo, hi] into F - 1 key ranges, the last ending at hi.
    step = (hi - lo + F - 1) // (F - 1)
    return tl.minimum(lo - 1 + j * step, hi)


@triton.jit
def _pick(wle, cand, j, thr, F: tl.constexpr):
    # First candidate j >= 1 whose W reaches T; if rounding leaves none, the last one (hi).
    js = tl.minimum(tl.min(tl.where((j >= 1) & (wle >= thr), j, F), axis=0), F - 1)
    new_lo = tl.sum(tl.where(j == js - 1, cand, 0), axis=0) + 1
    new_hi = tl.sum(tl.where(j == js, cand, 0), axis=0)
    below = tl.sum(tl.where(j == js - 1, wle, 0.0), axis=0)
    return new_lo, new_hi, below


@triton.jit
def _scan_kernel(
    probs_ptr,
    top_ptr,
    part_ptr,
    ext_ptr,
    cnt_ptr,
    vocab,
    num_tiles,
    TILE: tl.constexpr,
    BLOCK: tl.constexpr,
    F: tl.constexpr,
    COUNT: tl.constexpr,
    ONE_KEY: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    tile = tl.program_id(1)
    _, lo = _threshold(top_ptr, row, vocab, COUNT)
    j = tl.arange(0, F)
    cand = _candidates(lo, ONE_KEY, j, F)
    offs = tl.arange(0, BLOCK)
    row_ptr = probs_ptr + row * vocab
    acc = tl.zeros([BLOCK, F], dtype=tl.float32)
    kmax = tl.full([BLOCK], -1, dtype=tl.int32)
    kmin = tl.full([BLOCK], 0x7FFFFFFF, dtype=tl.int32)
    for start in range(0, TILE, BLOCK):
        idx = tile * TILE + start + offs
        m = idx < vocab
        x = tl.load(row_ptr + idx, mask=m, other=0.0)
        key, ok = _keys(x, m, ONE_KEY)
        w = _weights(x, ok, COUNT)
        acc += tl.where(key[:, None] <= cand[None, :], w[:, None], 0.0)
        kmax = tl.maximum(kmax, tl.where(ok, key, -1))
        kmin = tl.minimum(kmin, key)
    at = row * num_tiles + tile
    tl.store(part_ptr + at * F + j, tl.sum(acc.to(tl.float64), axis=0))
    tl.store(ext_ptr + at * 2, tl.max(kmax, axis=0))
    tl.store(ext_ptr + at * 2 + 1, tl.min(kmin, axis=0))
    if tile == 0:
        tl.store(cnt_ptr + row, 0)


@triton.jit
def _fold(top_ptr, part_ptr, ext_ptr, row, vocab, num_tiles, NT: tl.constexpr, F: tl.constexpr,
          COUNT: tl.constexpr, ONE_KEY: tl.constexpr):
    # -> (status, lo, hi, below): status 0 / 1 = the pivot is the row min / max (key lo = hi);
    # status 2 = the pivot is in [lo, hi] and W(lo - 1) = below < T.
    thr, lo0 = _threshold(top_ptr, row, vocab, COUNT)
    j = tl.arange(0, F)
    t = tl.arange(0, NT)
    tm = t < num_tiles
    cand = _candidates(lo0, ONE_KEY, j, F)
    wle = tl.sum(
        tl.load(part_ptr + (row * num_tiles + t[:, None]) * F + j[None, :], mask=tm[:, None],
                other=0.0),
        axis=0,
    )
    ext = ext_ptr + (row * num_tiles + t) * 2
    kmax = tl.max(tl.load(ext, mask=tm, other=-1), axis=0)
    kmin = tl.min(tl.load(ext + 1, mask=tm, other=0x7FFFFFFF), axis=0)
    total = tl.sum(tl.where(j == F - 1, wle, 0.0), axis=0)
    below0 = tl.sum(tl.where(j == 0, wle, 0.0), axis=0)
    if COUNT:
        low_done = thr <= 1.0
    else:
        low_done = thr <= 0.0
    if low_done | (thr >= total):
        status = tl.where(low_done, 0, 1)
        lo = tl.where(low_done, kmin, kmax)
        hi = lo
        below = tl.zeros((), dtype=tl.float64)
    elif below0 >= thr:
        # The T / vocab bound was too tight for rounding: the pivot is below lo0.
        status = tl.full((), 2, dtype=tl.int32)
        lo = tl.zeros((), dtype=tl.int32)
        hi = lo0 - 1
        below = tl.zeros((), dtype=tl.float64)
    else:
        status = tl.full((), 2, dtype=tl.int32)
        lo, hi, below = _pick(wle, cand, j, thr, F)
    return status, lo, hi, below


@triton.jit
def _compact_kernel(
    probs_ptr,
    top_ptr,
    part_ptr,
    ext_ptr,
    cnt_ptr,
    buf_ptr,
    abv_ptr,
    brk_ptr,
    below_ptr,
    vocab,
    num_tiles,
    NT: tl.constexpr,
    TILE: tl.constexpr,
    BLOCK: tl.constexpr,
    F: tl.constexpr,
    CAP: tl.constexpr,
    COUNT: tl.constexpr,
    ONE_KEY: tl.constexpr,
):
    # Copies the tile's bracket entries to buf (slot order = atomic order; the counter may pass
    # CAP) and stores the tile's mass that is kept whatever the pivot inside the bracket: entries
    # above the bracket, or entries >= the pivot when the fold already decided it.
    row = tl.program_id(0).to(tl.int64)
    tile = tl.program_id(1)
    status, lo, hi, below = _fold(top_ptr, part_ptr, ext_ptr, row, vocab, num_tiles, NT, F,
                                  COUNT, ONE_KEY)
    offs = tl.arange(0, BLOCK)
    row_ptr = probs_ptr + row * vocab
    pval = lo.to(tl.float32, bitcast=True)
    kept_v = tl.zeros([BLOCK], dtype=tl.float64)
    for start in range(0, TILE, BLOCK):
        idx = tile * TILE + start + offs
        m = idx < vocab
        x = tl.load(row_ptr + idx, mask=m, other=0.0)
        key, ok = _keys(x, m, ONE_KEY)
        if status == 2:
            kept_v += tl.where(ok & (key > hi), x.to(tl.float64), 0.0)
            inb = ((key >= lo) & (key <= hi)).to(tl.int32)
            c = tl.sum(inb, axis=0)
            if c > 0:
                slot = tl.atomic_add(cnt_ptr + row, c)
                pos = slot + tl.cumsum(inb, axis=0) - 1
                tl.store(buf_ptr + row * CAP + pos, x, mask=(inb > 0) & (pos < CAP))
        else:
            kept_v += tl.where(m & (x >= pval), x.to(tl.float64), 0.0)
    tl.store(abv_ptr + row * num_tiles + tile, tl.sum(kept_v, axis=0))
    if tile == 0:
        tl.store(brk_ptr + row * 3, status)
        tl.store(brk_ptr + row * 3 + 1, lo)
        tl.store(brk_ptr + row * 3 + 2, hi)
        tl.store(below_ptr + row, below)


@triton.jit
def _bracket_mass(src_ptr, n, lo, hi, below, thr, j, offs, BLOCK: tl.constexpr, F: tl.constexpr,
                  COUNT: tl.constexpr, ONE_KEY: tl.constexpr):
    # Bisects [lo, hi] with W(c) = below + weight of the src entries <= c; returns the pivot key.
    while lo < hi:
        cand = _candidates(lo, hi, j, F)
        acc = tl.zeros([BLOCK, F], dtype=tl.float64)
        for start in range(0, n, BLOCK):
            o = start + offs
            m = o < n
            x = tl.load(src_ptr + o, mask=m, other=0.0)
            key, ok = _keys(x, m, ONE_KEY)
            w = _weights(x, ok, COUNT).to(tl.float64)
            acc += tl.where(key[:, None] <= cand[None, :], w[:, None], 0.0)
        lo, hi, _ = _pick(below + tl.sum(acc, axis=0), cand, j, thr, F)
    return lo


@triton.jit
def _select_kernel(
    probs_ptr,
    top_ptr,
    cnt_ptr,
    buf_ptr,
    abv_ptr,
    brk_ptr,
    below_ptr,
    piv_ptr,
    kept_ptr,
    stat_ptr,
    vocab,
    num_tiles,
    NT: tl.constexpr,
    CAP: tl.constexpr,
    BLOCK: tl.constexpr,
    F: tl.constexpr,
    COUNT: tl.constexpr,
    ONE_KEY: tl.constexpr,
):
    # stat: 0 / 1 = row min / max, 2 = bracket bisected in buf, 3 = one key holds more than CAP
    # tied entries; + 4 * (full-row narrowing passes of a bracket that did not fit in buf).
    row = tl.program_id(0).to(tl.int64)
    thr, _ = _threshold(top_ptr, row, vocab, COUNT)
    j = tl.arange(0, F)
    t = tl.arange(0, NT)
    offs = tl.arange(0, BLOCK)
    row_ptr = probs_ptr + row * vocab
    buf_row = buf_ptr + row * CAP
    status = tl.load(brk_ptr + row * 3)
    lo = tl.load(brk_ptr + row * 3 + 1)
    hi = tl.load(brk_ptr + row * 3 + 2)
    below = tl.load(below_ptr + row)
    kept = tl.sum(tl.load(abv_ptr + row * num_tiles + t, mask=t < num_tiles, other=0.0), axis=0)
    if status < 2:
        pkey = lo
        stat = status
    else:
        n = tl.load(cnt_ptr + row)
        passes = tl.zeros((), dtype=tl.int32)
        while (n > CAP) & (lo < hi):
            # Narrow the bracket over the full row (W from scratch), then re-copy its entries.
            cand = _candidates(lo, hi, j, F)
            acc = tl.zeros([BLOCK, F], dtype=tl.float64)
            for start in range(0, vocab, BLOCK):
                o = start + offs
                m = o < vocab
                x = tl.load(row_ptr + o, mask=m, other=0.0)
                key, ok = _keys(x, m, ONE_KEY)
                w = _weights(x, ok, COUNT).to(tl.float64)
                acc += tl.where(key[:, None] <= cand[None, :], w[:, None], 0.0)
            lo, hi, below = _pick(tl.sum(acc, axis=0), cand, j, thr, F)
            n = tl.zeros((), dtype=tl.int32)
            above = tl.zeros([BLOCK], dtype=tl.float64)
            for start in range(0, vocab, BLOCK):
                o = start + offs
                m = o < vocab
                x = tl.load(row_ptr + o, mask=m, other=0.0)
                key, ok = _keys(x, m, ONE_KEY)
                above += tl.where(ok & (key > hi), x.to(tl.float64), 0.0)
                inb = ((key >= lo) & (key <= hi)).to(tl.int32)
                c = tl.sum(inb, axis=0)
                if c > 0:
                    pos = n + tl.cumsum(inb, axis=0) - 1
                    tl.store(buf_row + pos, x, mask=(inb > 0) & (pos < CAP))
                n += c
            kept = tl.sum(above, axis=0)
            passes += 1
        if n > CAP:
            pkey = lo
            kept += n.to(tl.float64) * lo.to(tl.float32, bitcast=True).to(tl.float64)
            stat = 3 + 4 * passes
        else:
            pkey = _bracket_mass(buf_row, n, lo, hi, below, thr, j, offs, BLOCK, F, COUNT, ONE_KEY)
            # Snap to an entry (a no-op unless the rounding guard of _pick fired), then add the
            # kept bracket entries.
            snap = tl.full([BLOCK], -1, dtype=tl.int32)
            for start in range(0, n, BLOCK):
                o = start + offs
                m = o < n
                x = tl.load(buf_row + o, mask=m, other=0.0)
                key, ok = _keys(x, m, ONE_KEY)
                snap = tl.maximum(snap, tl.where(ok & (key <= pkey), key, -1))
            s = tl.max(snap, axis=0)
            pkey = tl.where(s >= 0, s, pkey)
            kept_v = tl.zeros([BLOCK], dtype=tl.float64)
            for start in range(0, n, BLOCK):
                o = start + offs
                m = o < n
                x = tl.load(buf_row + o, mask=m, other=0.0)
                key, ok = _keys(x, m, ONE_KEY)
                kept_v += tl.where(ok & (key >= pkey), x.to(tl.float64), 0.0)
            kept += tl.sum(kept_v, axis=0)
            stat = 2 + 4 * passes
    tl.store(piv_ptr + row, pkey.to(tl.float32, bitcast=True))
    tl.store(kept_ptr + row, kept)
    tl.store(stat_ptr + row, stat)


@triton.jit
def _write_kernel(probs_ptr, piv_ptr, kept_ptr, out_ptr, vocab, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    o = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    m = o < vocab
    x = tl.load(probs_ptr + row * vocab + o, mask=m, other=0.0)
    pivot = tl.load(piv_ptr + row)
    denominator = tl.load(kept_ptr + row).to(tl.float32)
    tl.store(out_ptr + row * vocab + o, tl.where(x >= pivot, x / denominator, 0.0), mask=m)


def _per_row(value, batch_size: int, device, dtype) -> torch.Tensor:
    if isinstance(value, torch.Tensor):
        v = value.to(device=device, dtype=dtype).reshape(-1)
        if v.numel() == 1:
            v = v.expand(batch_size)
        elif v.numel() != batch_size:
            raise ValueError(
                f"expected a scalar or one value per row, got {v.numel()} values for "
                f"{batch_size} rows"
            )
        return v.contiguous()
    return torch.full((batch_size,), value, device=device, dtype=dtype)


def pivots_nosort(probs_fp32: torch.Tensor, tops: torch.Tensor, count: bool):
    """(pivot fp32, kept mass fp64, stat int32) per row of a contiguous fp32 probs matrix.

    ``tops`` holds one top_p (fp32) or top_k (int64) per row."""
    batch_size, vocab_size = probs_fp32.shape
    device = probs_fp32.device
    num_tiles = triton.cdiv(vocab_size, _TILE)
    nt = triton.next_power_of_2(num_tiles)
    part = torch.empty((batch_size, num_tiles, _FANOUT), dtype=torch.float64, device=device)
    ext = torch.empty((batch_size, num_tiles, 2), dtype=torch.int32, device=device)
    cnt = torch.empty((batch_size,), dtype=torch.int32, device=device)
    meta = dict(F=_FANOUT, COUNT=count, ONE_KEY=_ONE_KEY)
    _scan_kernel[(batch_size, num_tiles)](
        probs_fp32, tops, part, ext, cnt, vocab_size, num_tiles,
        TILE=_TILE, BLOCK=_SCAN_BLOCK, num_warps=4, **meta,
    )
    buf = torch.empty((batch_size, _CAP), dtype=torch.float32, device=device)
    abv = torch.empty((batch_size, num_tiles), dtype=torch.float64, device=device)
    brk = torch.empty((batch_size, 3), dtype=torch.int32, device=device)
    below = torch.empty((batch_size,), dtype=torch.float64, device=device)
    _compact_kernel[(batch_size, num_tiles)](
        probs_fp32, tops, part, ext, cnt, buf, abv, brk, below, vocab_size, num_tiles,
        NT=nt, TILE=_TILE, BLOCK=_SCAN_BLOCK, CAP=_CAP, num_warps=4, **meta,
    )
    pivots = torch.empty((batch_size,), dtype=torch.float32, device=device)
    kept = torch.empty((batch_size,), dtype=torch.float64, device=device)
    stat = torch.empty((batch_size,), dtype=torch.int32, device=device)
    _select_kernel[(batch_size,)](
        probs_fp32, tops, cnt, buf, abv, brk, below, pivots, kept, stat, vocab_size, num_tiles,
        NT=nt, CAP=_CAP, BLOCK=_SEL_BLOCK, num_warps=8, **meta,
    )
    return pivots, kept, stat


def _write(probs_fp32: torch.Tensor, pivots: torch.Tensor, kept: torch.Tensor) -> torch.Tensor:
    batch_size, vocab_size = probs_fp32.shape
    out = torch.empty_like(probs_fp32)
    _write_kernel[(batch_size, triton.cdiv(vocab_size, _WRITE_BLOCK))](
        probs_fp32, pivots, kept, out, vocab_size, BLOCK=_WRITE_BLOCK, num_warps=8
    )
    return out


def top_p_renorm_probs_nosort(
    probs: torch.Tensor, top_p: Union[torch.Tensor, float]
) -> torch.Tensor:
    """``renorm_triton.top_p_renorm_probs_triton`` without the sort."""
    probs_fp32 = _prepare_probs(probs)
    batch_size, vocab_size = probs_fp32.shape
    if batch_size == 0 or vocab_size == 0:
        return probs_fp32
    if not isinstance(top_p, torch.Tensor) and not 0.0 < float(top_p) <= 1.0:
        raise ValueError("top_p values must be in (0, 1]")
    top_ps = _per_row(top_p, batch_size, probs.device, torch.float32)
    pivots, kept, _ = pivots_nosort(probs_fp32, top_ps, count=False)
    return _write(probs_fp32, pivots, kept)


def top_k_renorm_probs_nosort(
    probs: torch.Tensor, top_k: Union[torch.Tensor, int]
) -> torch.Tensor:
    """``renorm_triton.top_k_renorm_probs_triton`` without the sort."""
    probs_fp32 = _prepare_probs(probs)
    batch_size, vocab_size = probs_fp32.shape
    if batch_size == 0 or vocab_size == 0:
        return probs_fp32
    top_ks = _per_row(top_k, batch_size, probs.device, torch.int64)
    pivots, kept, _ = pivots_nosort(probs_fp32, top_ks, count=True)
    return _write(probs_fp32, pivots, kept)


def _chunk_rows(vocab_size: int, max_bytes: int) -> int:
    return max(1, int(max_bytes) // max(1, vocab_size * _SORT_BYTES_PER_ENTRY))


def pivots_sorted(
    probs_fp32: torch.Tensor, tops: torch.Tensor, count: bool, max_bytes: int
) -> torch.Tensor:
    """The pivots of renorm_triton's sort path, computed over row chunks of bounded scratch."""
    batch_size, vocab_size = probs_fp32.shape
    pivots = torch.empty((batch_size,), dtype=torch.float32, device=probs_fp32.device)
    rows = _chunk_rows(vocab_size, max_bytes)
    if count:
        cutoff_all = (tops - 1).clamp_(min=0, max=vocab_size - 1)
    for s in range(0, batch_size, rows):
        e = min(batch_size, s + rows)
        if count:
            sorted_probs = torch.sort(probs_fp32[s:e], dim=-1, descending=True).values
            cutoff = cutoff_all[s:e]
        else:
            sorted_probs = torch.sort(probs_fp32[s:e], dim=-1).values
            cdf = torch.cumsum(sorted_probs, dim=-1)
            cutoff = torch.searchsorted(
                cdf, (1.0 - tops[s:e]).unsqueeze(1), right=False
            ).squeeze(1)
            del cdf
            cutoff.clamp_(max=vocab_size - 1)
        pivots[s:e] = sorted_probs.gather(1, cutoff.unsqueeze(1)).squeeze(1)
        del sorted_probs, cutoff
    return pivots


def top_p_renorm_probs_chunked(
    probs: torch.Tensor,
    top_p: Union[torch.Tensor, float],
    max_bytes: int = _DEFAULT_CHUNK_BYTES,
) -> torch.Tensor:
    """``top_p_renorm_probs_triton`` with the sort run over row chunks of bounded scratch."""
    probs_fp32 = _prepare_probs(probs)
    batch_size, vocab_size = probs_fp32.shape
    if batch_size == 0 or vocab_size == 0:
        return probs_fp32
    if not isinstance(top_p, torch.Tensor) and not 0.0 < float(top_p) <= 1.0:
        raise ValueError("top_p values must be in (0, 1]")
    top_ps = _per_row(top_p, batch_size, probs.device, torch.float32)
    return _renorm_from_pivots(probs_fp32, pivots_sorted(probs_fp32, top_ps, False, max_bytes))


def top_k_renorm_probs_chunked(
    probs: torch.Tensor,
    top_k: Union[torch.Tensor, int],
    max_bytes: int = _DEFAULT_CHUNK_BYTES,
) -> torch.Tensor:
    """``top_k_renorm_probs_triton`` with the sort run over row chunks of bounded scratch."""
    probs_fp32 = _prepare_probs(probs)
    batch_size, vocab_size = probs_fp32.shape
    if batch_size == 0 or vocab_size == 0:
        return probs_fp32
    top_ks = _per_row(top_k, batch_size, probs.device, torch.int64)
    return _renorm_from_pivots(probs_fp32, pivots_sorted(probs_fp32, top_ks, True, max_bytes))


_verify_stats: dict = {}


def verify_renorm(
    kind: str,
    probs: torch.Tensor,
    top: Union[torch.Tensor, float, int],
    dump_dir: Optional[str] = None,
    every: int = 100,
) -> torch.Tensor:
    """Returns the sort path's output (row-chunked) and logs how the sort-free one differs.

    Per call it compares every row's pivot (= kept set) and, on up to 16 sampled rows plus the
    rows whose pivot differs, the outputs; for a top-p row whose pivot differs it logs the mass
    of the disputed entries and the distance |W(entries < larger pivot) - T| of the cutoff (fp64):
    the sort path's fp32 cumsum decides such a row by rounding when that distance is tiny. The
    extra scratch is the sampled rows only (the row-chunked sort is bounded)."""
    count = kind == "top_k"
    probs_fp32 = _prepare_probs(probs)
    batch_size, vocab_size = probs_fp32.shape
    if batch_size == 0 or vocab_size == 0:
        return probs_fp32
    tops = _per_row(top, batch_size, probs.device, torch.int64 if count else torch.float32)
    ref_piv = pivots_sorted(probs_fp32, tops, count, _DEFAULT_CHUNK_BYTES)
    ref = _renorm_from_pivots(probs_fp32, ref_piv)
    piv, kept, stat = pivots_nosort(probs_fp32, tops, count)

    s = _verify_stats.setdefault(
        kind,
        dict(calls=0, rows=0, pivot_diff_rows=0, entry_diff=0, max_abs_same=0.0,
             max_abs_diff=0.0, max_margin=0.0, max_disputed=0.0, max_rowsum_err=0.0,
             stat=[0, 0, 0, 0], narrow_rows=0, logged_diffs=0),
    )
    s["calls"] += 1
    s["rows"] += batch_size
    diff = piv != ref_piv
    for c in range(4):
        s["stat"][c] += int(((stat & 3) == c).sum())
    s["narrow_rows"] += int((stat >= 4).sum())
    n_diff = int(diff.sum())
    sample = torch.linspace(0, batch_size - 1, min(batch_size, 16), device=probs.device).long()
    idx = diff.nonzero().squeeze(1)[:64]
    pick = torch.cat([sample, idx])
    rows = probs_fp32.index_select(0, pick)
    out = _write(rows, piv.index_select(0, pick), kept.index_select(0, pick))
    err = (out - ref.index_select(0, pick)).abs_().amax(dim=1)
    rowsum = out.double().sum(dim=1)
    s["max_rowsum_err"] = max(s["max_rowsum_err"], float((rowsum - 1.0).abs_().max()))
    same = ~diff.index_select(0, pick)
    if bool(same.any()):
        s["max_abs_same"] = max(s["max_abs_same"], float(err[same].max()))
    msg = ""
    if n_diff:
        n = sample.numel()
        drows = rows[n:]
        a, b = piv.index_select(0, idx)[:, None], ref_piv.index_select(0, idx)[:, None]
        entries = int(((drows >= a) != (drows >= b)).sum())
        hi = torch.maximum(a, b)
        lo = torch.minimum(a, b)
        rows64 = drows.double()
        disputed = torch.where((drows >= lo) & (drows < hi), rows64, 0.0).sum(dim=1)
        s["pivot_diff_rows"] += n_diff
        s["entry_diff"] += entries
        s["max_abs_diff"] = max(s["max_abs_diff"], float(err[n:].max()))
        s["max_disputed"] = max(s["max_disputed"], float(disputed.max()))
        if not count:
            thr = (1.0 - tops.index_select(0, idx)).double()
            below_hi = torch.where(drows < hi, rows64, 0.0).sum(dim=1)
            margin = float((below_hi - thr).abs_().max())
            s["max_margin"] = max(s["max_margin"], margin)
            msg = " margin=%.3g" % margin
        if s["logged_diffs"] < 20:
            s["logged_diffs"] += 1
            logger.info(
                "[topp-nosort] verify %s call=%d rows=%d pivot_diff_rows=%d entry_diff=%d "
                "disputed_mass=%.3g max_abs=%.3g%s",
                kind, s["calls"], batch_size, n_diff, entries, float(disputed.max()),
                float(err[n:].max()), msg,
            )
    if s["calls"] == 1 or s["calls"] % every == 0:
        logger.info(
            "[topp-nosort] verify %s %s",
            kind,
            " ".join("%s=%s" % (k, v) for k, v in s.items() if k != "logged_diffs"),
        )
    if dump_dir and s["calls"] <= 4 and _is_rank0():
        os.makedirs(dump_dir, exist_ok=True)
        pick = torch.linspace(0, batch_size - 1, min(batch_size, 64), device=probs.device).long()
        torch.save(
            {"kind": kind, "probs": probs_fp32.index_select(0, pick).cpu(),
             "tops": tops.index_select(0, pick).cpu()},
            os.path.join(dump_dir, "topp_%s_%d.pt" % (kind, s["calls"])),
        )
    return ref


def _is_rank0() -> bool:
    dist = torch.distributed
    return not (dist.is_available() and dist.is_initialized()) or dist.get_rank() == 0


__all__ = [
    "pivots_nosort",
    "pivots_sorted",
    "top_k_renorm_probs_chunked",
    "top_k_renorm_probs_nosort",
    "top_p_renorm_probs_chunked",
    "top_p_renorm_probs_nosort",
    "verify_renorm",
]
