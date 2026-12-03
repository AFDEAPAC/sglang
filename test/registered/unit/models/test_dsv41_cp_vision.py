"""[vcp] DeepSeek-V4.1 image input under HIP prefill CP: SGLANG_DSV41_HIP_PREFILL_CP_VISION=1 together with
SGLANG_DSV41_HIP_PREFILL_CP=1 (the launchers' VISION=1 PREFILL_CP=1). CPU only, no model weights:
  HIP_VISIBLE_DEVICES= CUDA_VISIBLE_DEVICES= python3 -m pytest -q test_dsv41_cp_vision.py

The [vcp] functions are compiled straight out of the installed sglang sources with ast and run against stand-ins
for the distributed / GPU state, so no sglang GPU module is imported. Image batches take the [vcp] paths; text
batches and an unset env keep the stock ones. A checkout without the change (no SGLANG_DSV41_HIP_PREFILL_CP_VISION
in any of its five files) skips every test; with it, a missing [vcp] site fails.
"""

import __future__

import ast
import contextlib
import logging
import os
import sys
import types
from dataclasses import dataclass
from types import SimpleNamespace as NS
from typing import List, Optional

import numpy as np
import pytest
import torch

import sglang
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=30, suite="base-a-test-cpu")

SRT = os.path.join(os.path.dirname(os.path.abspath(sglang.__file__)), "srt")


def _p(rel):
    return os.path.join(SRT, rel)


DSV4 = _p("models/deepseek_v4.py")
RUNNER = _p("model_executor/runner/eager_runner.py")
CPMOE = _p("models/deepseek_common/amd/gfx942_cp_moe.py")
HEAD = _p("models/gfx942_head_graph.py")
TAILG = _p("models/gfx942_tail_graph.py")
UTILS = _p("layers/cp/utils.py")
INTER = _p("layers/cp/interleave.py")
PAD = _p("layers/cp/padding.py")
BACKEND = _p("layers/attention/deepseek_v4_backend.py")
RADIX = _p("layers/attention/deepseek_v4_backend_hip_radix.py")
KERN = os.path.join(
    os.path.dirname(SRT), "kernels/ops/attention/dsv4/attn_metadata_kernels.py"
)
VISION_ENV = "SGLANG_DSV41_HIP_PREFILL_CP_VISION"
FLAGS = __future__.annotations.compiler_flag
LOG = logging.getLogger("test_dsv41_cp_vision")


def _read(path):
    with open(path, encoding="utf-8") as f:
        return f.read()


pytestmark = pytest.mark.skipif(
    not any(VISION_ENV in _read(p) for p in (DSV4, RUNNER, CPMOE, HEAD, TAILG)),
    reason=f"{VISION_ENV} is not in this checkout (no DSV4.1 prefill CP + vision)",
)


def _const(path, name):
    for node in ast.parse(_read(path)).body:
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == name for t in node.targets
        ):
            return ast.literal_eval(node.value)
    raise KeyError(name)


MMS = _const(_p("managers/schedule_batch.py"), "MM_PAD_SHIFT_VALUE")
SWA = _const(BACKEND, "SWA_WINDOW")
VOCAB = 129280
IMG = 129264  # V4.1's image_token_id; the tests need an id below VOCAB


def _defs(path):
    out = {}
    for node in ast.parse(_read(path), path).body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            out[node.name] = node
        elif isinstance(node, ast.ClassDef):
            for sub in node.body:
                if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    out[f"{node.name}.{sub.name}"] = sub
                    out.setdefault(f"?.{sub.name}", sub)
        elif isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Name):
                    out["=" + t.id] = node
    return out


def load(path, names, g):
    """Compile the named top-level functions / Class.method / ?.method / =NAME
    assignments of path into namespace g."""
    defs = _defs(path)
    got = {}
    for name in names:
        node = defs[name]
        code = ast.Module(body=[node], type_ignores=[])
        exec(compile(code, path, "exec", flags=FLAGS, dont_inherit=True), g)
        got[name] = g[name[1:]] if name.startswith("=") else g[node.name]
    return got


class TorchProxy:
    """torch without the CUDA stream / capture queries a CPU run cannot answer."""

    def __init__(self):
        self.cuda = NS(
            current_stream=lambda *a, **k: None,
            is_current_stream_capturing=lambda: False,
        )

    def __getattr__(self, k):
        return getattr(torch, k)

    def get_device_module(self, *a, **k):
        return None


@dataclass
class Meta:  # InterleaveContextParallelMetadata's fields
    per_rank_actual_token: Optional[List[int]] = None
    max_rank_len: Optional[List[int]] = None
    per_rank_logical_token: Optional[List[int]] = None
    gather_index: Optional[torch.Tensor] = None
    local_index: Optional[torch.Tensor] = None
    moe_local_token_count: Optional[torch.Tensor] = None
    graph_num_tokens: Optional[int] = None
    total_seq_lens: int = 0
    bs: int = 0


class FM:
    def __init__(self, kind="extend"):
        self.kind = kind

    def is_context_parallel_extend(self, include_draft_extend_v2=False):
        return self.kind == "extend"

    def is_extend(self, include_draft_extend_v2=False):
        return self.kind == "extend"

    def is_extend_without_speculative(self):
        return self.kind == "extend"

    def is_decode(self):
        return self.kind == "decode"

    def is_decode_or_idle(self):
        return self.kind in ("decode", "idle")

    def is_target_verify(self):
        return False


class FB:
    """The ForwardBatch fields the CP extend paths read."""

    def __init__(self, ids, ext, prefix=None, mm=None):
        prefix = list(prefix or [0] * len(ext))
        self.input_ids = ids
        self.extend_seq_lens_cpu = list(ext)
        self.extend_prefix_lens_cpu = prefix
        self.extend_seq_lens = torch.tensor(ext)
        self.seq_lens_cpu = torch.tensor([p + e for p, e in zip(prefix, ext)])
        self.positions = torch.cat(
            [torch.arange(p, p + e) for p, e in zip(prefix, ext)]
        )
        self.batch_size = len(ext)
        self.forward_mode = FM()
        self.mm_inputs = mm
        self.attn_cp_metadata = None
        self.spec_info = None
        self.return_logprob = False
        self.capture_hidden_mode = None
        self.engram_staged_rows = None

    def contains_mm_inputs(self):
        return self.mm_inputs is not None and any(m is not None for m in self.mm_inputs)

    contains_image_inputs = contains_mm_inputs

    def needs_forward_metadata_init(self):
        return False


class Par(NS):
    pass


def cp_env(cp, rank=0):
    """The CP helpers (layers/cp utils / interleave / padding, unmodified) bound to a
    fake parallel state."""
    par = Par(
        attn_cp_size=cp,
        attn_cp_rank=rank,
        enable_cp_tp_group_sharing=False,
        attn_dcp_size=1,
        attn_dp_size=1,
    )
    g = {
        "torch": torch,
        "np": np,
        "get_parallel": lambda: par,
        "contextmanager": contextlib.contextmanager,
        "is_cp_active": lambda fb: True,
        "get_moe_a2a_backend": lambda: NS(is_none=lambda: True),
        "get_cp_padding_align_size": lambda: par.attn_cp_size,
        "InterleaveContextParallelMetadata": Meta,
    }
    load(PAD, ["pad_logical_token_to_physical", "pad_local_rows"], g)
    methods = (
        "shard_hidden_states",
        "shard_position_ids",
        "_interleave_shard",
        "build_metadata",
        "can_apply",
    )
    fns = load(INTER, [f"InterleaveCPStrategy.{m}" for m in methods], {**g})
    cls = type("IS", (), {k.split(".")[1]: v for k, v in fns.items()})
    cls.cp_rank = property(lambda self: par.attn_cp_rank)
    strategy = cls()
    strategy.cp_size = cp
    g["get_cp_strategy"] = lambda: strategy
    load(
        UTILS,
        [
            "cp_shard_model_inputs",
            "cp_shard_hidden_states",
            "cp_shard_position_ids",
            "cp_interleave_input_ids",
        ],
        g,
    )
    return par, strategy, g


def cp_meta(g, strategy, fb):
    fb.attn_cp_metadata = strategy.build_metadata(
        num_tokens=int(sum(fb.extend_seq_lens_cpu)),
        seqs_len=fb.seq_lens_cpu.tolist(),
        extend_seqs_len=fb.extend_seq_lens_cpu,
    )
    g["pad_logical_token_to_physical"](fb.attn_cp_metadata)
    return fb.attn_cp_metadata


def ref_shard(x, cp, rank, rows):
    """Rank rank's interleave rows of x (token t -> rank t % cp), zero-padded to rows."""
    loc = x[rank::cp]
    pad = torch.zeros((rows - loc.shape[0], *x.shape[1:]), dtype=x.dtype)
    return torch.cat([loc, pad])


def image_batch(ext, spans, seed=0):
    """Raw scheduler ids (image spans hold their image's pad id >= MM_PAD_SHIFT_VALUE),
    the model ids, the merged full-sequence embeddings (text rows from a table, image
    rows their own feature), the image row mask and the text embedding table."""
    gen = torch.Generator().manual_seed(seed)
    total = int(sum(ext))
    raw = torch.randint(0, VOCAB, (total,), generator=gen)
    raw[raw == IMG] = IMG - 1
    mask = torch.zeros(total, dtype=torch.bool)
    for k, (a, b) in enumerate(spans):
        raw[a:b] = MMS + 7919 * (k + 1)
        mask[a:b] = True
    ids = raw.masked_fill(raw >= MMS, IMG)
    table = torch.arange(VOCAB, dtype=torch.float32)[:, None] * torch.tensor(
        [1.0, -1.0, 0.5]
    )
    merged = table[raw.clamp(0, VOCAB - 1)].clone()
    feats = torch.arange(int(mask.sum()), dtype=torch.float32)[:, None]
    merged[mask] = 1e7 + feats * torch.tensor([1.0, 2.0, 3.0])
    return raw, ids, merged, mask, table


def plmi():
    """DeepseekV4ForCausalLM.prepare_language_model_inputs (not changed by [vcp])."""
    g = {"MM_PAD_SHIFT_VALUE": MMS, "torch": torch}
    name = "?.prepare_language_model_inputs"
    return load(DSV4, [name], g)[name]


class LM:
    """V4.1 CausalLM stand-in for the runner: records what the CP extend hands the
    body and the logits."""

    def __init__(self, raw, merged, mask, table):
        self.vision = object()
        self.config = NS(image_token_id=IMG)
        self.pp_group = NS(is_last_rank=True)
        self.capture_aux_hidden_states = False
        self.lm_head = "lm_head"
        self.log, self.prep = {}, 0
        self._merged, self._table = merged, table
        self.prepare_language_model_inputs = types.MethodType(plmi(), self)

    def _prepare_mm_embeddings(self, input_ids, fb):
        self.prep += 1
        return self._merged.clone()

    def get_input_embeddings(self):
        def embed(ids):
            self.log["embed_ids"] = ids
            return self._table[ids.clamp(0, VOCAB - 1)]

        return embed

    def model(self, ids, positions, fb, **kw):
        self.log.update(
            model_ids=ids.clone(),
            model_embeds=kw["input_embeds"].clone(),
            positions=positions.clone(),
            ids_global=fb.input_ids_global.clone(),
        )
        return (kw["input_embeds"], None)

    def logits_processor(self, ids, hidden, lm_head, fb, aux, **kw):
        self.log["logit_ids"] = ids
        return "logits"


# ----------------------------------------------------------------------------------- #
# 1. the image rows merged on the full sequence, then the interleave split: every rank
#    gets its own rows


@pytest.mark.parametrize("cp", [4, 8])
@pytest.mark.parametrize(
    "ext,spans",
    [([37, 91], [(5, 21), (77, 108)]), ([144], [(20, 120)]), ([7, 129], [(9, 60)])],
)
def test_merge_then_interleave_split(cp, ext, spans):
    raw, ids, merged, mask, table = image_batch(ext, spans)
    total = int(sum(ext))
    for rank in range(cp):
        par, strategy, g = cp_env(cp, rank)
        fb = FB(raw.clone(), ext, mm=[object()] + [None] * (len(ext) - 1))
        meta = cp_meta(g, strategy, fb)
        rows = meta.per_rank_actual_token[0]
        lm = LM(raw, merged, mask, table)
        mids, emb = lm.prepare_language_model_inputs(fb.input_ids, fb, None)
        assert lm.prep == 1 and torch.equal(mids, ids) and torch.equal(emb, merged)
        assert torch.equal(fb.input_ids, raw), "scheduler hash ids must stay intact"
        with g["cp_shard_model_inputs"](emb, fb.positions, fb, mids) as (se, sp, sid):
            assert torch.equal(se, ref_shard(merged, cp, rank, rows))
            assert torch.equal(sp, ref_shard(fb.positions, cp, rank, rows))
            assert torch.equal(sid, ref_shard(ids, cp, rank, rows))
            assert int((sid >= MMS).sum()) == 0
            want_global = torch.cat([ref_shard(ids, cp, r, rows) for r in range(cp)])
            assert torch.equal(fb.input_ids_global, want_global)
            # every image row of this rank is a token t with t % cp == rank and
            # carries that token's feature
            img_rows = torch.nonzero(sid == IMG).squeeze(1)
            toks = img_rows * cp + rank
            assert bool(mask[toks].all()) and torch.equal(se[img_rows], merged[toks])
        assert not hasattr(fb, "input_ids_global")
    assert int(mask.sum()) == sum(
        int(ref_shard(ids, cp, r, total).eq(IMG).sum()) for r in range(cp)
    )


# ----------------------------------------------------------------------------------- #
# 2. EagerRunner._execute_extend_cp / _execute_extend


def runner_fns(vcp, par):
    g = {
        "torch": TorchProxy(),
        "os": os,
        "logger": LOG,
        "_CP_LAST_ROWS": False,
        "_CP_DSPARK": False,
        "_cpds_check_full_rows": lambda *a: None,
        "cp_gather_after_forward": lambda x, fb, stream=None: x,
        "get_parallel": lambda: par,
        "_VCP": vcp,
        "_vcp_seen": [False],
        "is_cp_active": lambda fb: True,
        "prepare_cp_forward": lambda fb: None,
        "_CP_EARLY_EMBED": True,
        "maybe_publish_prefill_shared_read_done": lambda *a: None,
        "device_timer_ctx": lambda *a: contextlib.nullcontext(),
        "forward_context": lambda *a, **k: contextlib.nullcontext(),
        "get_forward_context": lambda: None,
    }
    names = [
        "EagerRunner._execute_extend_cp",
        "EagerRunner._execute_extend",
        "_vcp_mm_batch",
    ]
    return g, load(RUNNER, names, g)


def run_cp(vcp, cp, rank, batch, ext, mm, monkeypatch):
    raw, ids, merged, mask, table = batch
    monkeypatch.setenv("SGLANG_DSV41_HIP_PREFILL_CP", "1")
    par, strategy, g = cp_env(cp, rank)
    rg, fns = runner_fns(vcp, par)
    rg["cp_shard_model_inputs"] = g["cp_shard_model_inputs"]
    fb = FB(raw.clone(), ext, mm=mm)
    meta = cp_meta(g, strategy, fb)
    lm = LM(raw, merged, mask, table)
    out = fns["EagerRunner._execute_extend_cp"](NS(model_runner=NS(model=lm)), fb, {})
    assert out == "logits"
    return lm, fb, meta


@pytest.mark.parametrize("cp", [4, 8])
def test_runner_image_batch_env_set(cp, monkeypatch):
    ext, spans = [37, 91], [(5, 21), (77, 108)]
    batch = image_batch(ext, spans)
    raw, ids, merged, mask, table = batch
    for rank in range(cp):
        lm, fb, meta = run_cp(True, cp, rank, batch, ext, [object(), None], monkeypatch)
        rows = meta.per_rank_actual_token[0]
        assert lm.prep == 1 and "embed_ids" not in lm.log
        assert torch.equal(lm.log["model_ids"], ref_shard(ids, cp, rank, rows))
        assert torch.equal(lm.log["model_embeds"], ref_shard(merged, cp, rank, rows))
        want_global = torch.cat([ref_shard(ids, cp, r, rows) for r in range(cp)])
        assert torch.equal(lm.log["ids_global"], want_global)
        assert torch.equal(lm.log["logit_ids"], ids) and torch.equal(fb.input_ids, raw)


@pytest.mark.parametrize("vcp", [True, False])
@pytest.mark.parametrize("mm", [None, [None, None]])
def test_runner_text_batch_unchanged(vcp, mm, monkeypatch):
    ext = [37, 91]
    batch = image_batch(ext, [])
    raw = batch[0]
    lm, fb, meta = run_cp(vcp, 4, 1, batch, ext, mm, monkeypatch)
    rows = meta.per_rank_actual_token[0]
    assert lm.prep == 0 and lm.log["embed_ids"] is fb.input_ids
    assert lm.log["logit_ids"] is fb.input_ids
    assert torch.equal(lm.log["model_ids"], ref_shard(raw, 4, 1, rows))


def test_runner_image_batch_env_unset(monkeypatch):
    """The stock CP extend: the scheduler's ids (image pad ids included) reach the
    body and the logits, every row embedded as text."""
    ext, spans = [37, 91], [(5, 21), (77, 108)]
    batch = image_batch(ext, spans)
    raw, ids, merged, mask, table = batch
    lm, fb, meta = run_cp(False, 4, 2, batch, ext, [object(), None], monkeypatch)
    rows = meta.per_rank_actual_token[0]
    assert lm.prep == 0 and lm.log["embed_ids"] is fb.input_ids
    assert lm.log["logit_ids"] is fb.input_ids
    assert torch.equal(lm.log["model_ids"], ref_shard(raw, 4, 2, rows))
    text_rows = table[raw.clamp(0, VOCAB - 1)]
    assert torch.equal(lm.log["model_embeds"], ref_shard(text_rows, 4, 2, rows))
    assert int((lm.log["model_ids"] >= MMS).sum()) > 0


@pytest.mark.parametrize(
    "vcp,mm,early",
    [
        (True, [object(), None], False),
        (True, None, True),
        (True, [None, None], True),
        (False, [object(), None], True),
        (False, None, True),
    ],
)
def test_early_embed_gate(vcp, mm, early):
    ext = [37, 91]
    raw, ids, merged, mask, table = image_batch(ext, [(5, 21)])
    par, strategy, g = cp_env(4, 0)
    rg, fns = runner_fns(vcp, par)
    lm = LM(raw, merged, mask, table)
    mr = NS(
        model=lm,
        _extend_forward_kwargs=lambda fb, pp: {},
        device=None,
        device_timer=None,
        attn_backend=NS(
            init_forward_metadata=lambda fb: None,
            resolve_prefill_shared_read_ends=lambda fb, num_qo_tokens: None,
        ),
    )
    me = NS(
        model_runner=mr,
        enable_pdmux=False,
        load_batch=lambda fb, pp: fb,
        _execute_extend_cp=lambda fb, kw: dict(kw),
    )
    fb = FB(raw.clone(), ext, mm=mm)
    kw = fns["EagerRunner._execute_extend"](me, fb)
    assert ("input_embeds" in kw) == early


# ----------------------------------------------------------------------------------- #
# 3. the bounded-replay tail: its rows' ids in the CP MoE's gather order


@pytest.fixture
def tail_env(monkeypatch):
    mod = types.ModuleType("sglang.srt.layers.cp.interleave")
    mod.InterleaveContextParallelMetadata = Meta
    monkeypatch.setitem(sys.modules, "sglang.srt.layers.cp.interleave", mod)
    monkeypatch.setattr(torch.Tensor, "pin_memory", lambda self, *a, **k: self)
    yield


def tail_fns(par):
    g = {
        "torch": torch,
        "np": np,
        "get_parallel": lambda: par,
        "InterleaveContextParallelMetadata": Meta,
        "async_h2d": lambda vals, dtype, device: torch.tensor(
            vals, dtype=dtype, device=device
        ),
        "Optional": Optional,
    }
    f = load(
        KERN,
        ["late_layer_tail_lens", "late_layer_tail_layout", "_whole_extend_tail_layout"],
        g,
    )
    f.update(load(RADIX, ["_cp_tail_layout_host"], g))
    names = [
        "?._late_layer_tail_cp_layout",
        "LateLayerTail.rows",
        "LateLayerTail.real_rows",
        "_tail_rows",
    ]
    f.update(load(BACKEND, names, g))
    f.update(load(DSV4, ["_vcp_tail_ids_global"], g))
    return f


class Tail:
    def __init__(self, f, **kw):
        self.__dict__.update(kw)
        self._f = f

    def rows(self, t):
        return self._f["LateLayerTail.rows"](self, t)

    def real_rows(self, t):
        return self._f["LateLayerTail.real_rows"](self, t)


TAIL_CASES = [
    ("144", [144], [0], [(20, 120)]),
    ("129", [129], [0], [(1, 129)]),
    ("7+129", [7, 129], [0, 0], [(2, 5), (30, 136)]),
    ("chunk1 16384", [16384], [0], [(16300, 16384)]),
    ("chunk2 129 after 16384", [129], [16384], [(0, 100)]),
    ("mixed chunks", [7, 129, 300], [0, 1000, 0], [(3, 7), (60, 120), (200, 400)]),
]


@pytest.mark.parametrize("cp", [4, 8])
@pytest.mark.parametrize(
    "name,ext,prefix,spans", TAIL_CASES, ids=[c[0] for c in TAIL_CASES]
)
def test_tail_ids_gather_order(tail_env, cp, name, ext, prefix, spans):
    raw, ids, merged, mask, table = image_batch(ext, spans, seed=len(name))
    total = int(sum(ext))
    outs, per_rank = [], []
    for rank in range(cp):
        par, strategy, g = cp_env(cp, rank)
        f = tail_fns(par)
        fb = FB(raw.clone(), ext, prefix=prefix, mm=[object()] * len(ext))
        meta = cp_meta(g, strategy, fb)
        rows = meta.per_rank_actual_token[0]
        ids_global = g["cp_interleave_input_ids"](ids, fb)
        local = ref_shard(ids, cp, rank, rows)
        token_indices, tail_lens, _ = f["late_layer_tail_layout"](
            extend_lens_cpu=ext,
            seq_lens_cpu=fb.seq_lens_cpu.tolist(),
            tail_len=SWA,
            device="cpu",
            whole_extend=None,
        )
        assert tail_lens == [min(SWA, n) for n in ext]
        host = f["_cp_tail_layout_host"](fb, ext, tail_lens, "cpu")
        ref = f["?._late_layer_tail_cp_layout"](
            None, fb, token_indices, torch.tensor(tail_lens)
        )
        hm, rm = host["cp_metadata"], ref["cp_metadata"]
        assert torch.equal(hm.gather_index, rm.gather_index)
        assert torch.equal(hm.local_index, rm.local_index)
        assert torch.equal(host["local_token_indices"], ref["local_token_indices"])
        assert host["pad_rows"] == ref["pad_rows"]
        assert list(hm.per_rank_logical_token) == list(rm.per_rank_logical_token)
        tail = Tail(
            f,
            token_indices=host["local_token_indices"],
            contiguous_start=None,
            pad_rows=host["pad_rows"],
            cp_metadata=hm,
            global_token_indices=token_indices,
        )
        per_rank.append((tail, local, ids_global, hm))
        outs.append(f["_vcp_tail_ids_global"](tail, ids_global))
    # reference: what the CP MoE gathers, each rank's tail rows of its local ids
    # all-gathered in rank order
    want = torch.cat([t.rows(loc) for t, loc, _, _ in per_rank])
    for got in outs:
        assert torch.equal(got, want)
    tail0, _, ids_global0, hm = per_rank[0]
    max_local = hm.per_rank_actual_token[0]
    assert want.shape[0] == cp * max_local
    # every real slot holds its row's model id, padding slots 0, and the image rows
    # of the tail are found
    gi = hm.gather_index
    assert torch.equal(want[gi], ids[tail0.global_token_indices])
    pad = torch.ones(cp * max_local, dtype=torch.bool)
    pad[gi] = False
    assert int(want[pad].abs().sum()) == 0
    assert int((want == IMG).sum()) == int(mask[tail0.global_token_indices].sum()) > 0
    # the MoE's gathered hidden rows (global row index + 1 as the value) line up with
    # these ids
    hid = torch.arange(1, total + 1)
    rank_rows = ids_global0.shape[0] // cp
    hid_rows = torch.cat(
        [
            t.rows(ref_shard(hid, cp, r, rank_rows))
            for r, (t, _, _, _) in enumerate(per_rank)
        ]
    )
    real = hid_rows > 0
    assert torch.equal(want[real], ids[hid_rows[real] - 1])
    assert int(want[~real].abs().sum()) == 0
    # the stock line misses: local tail indices into the global rank-major array,
    # one rank's share of the rows
    old = tail0.rows(ids_global0)
    assert old.shape[0] == max_local < want.shape[0]


# ----------------------------------------------------------------------------------- #
# 4. the gates: image batches leave the text-only fast paths; text batches and an
#    unset env keep them


def stub(monkeypatch, name, **attrs):
    mod = types.ModuleType(name)
    mod.__dict__.update(attrs)
    monkeypatch.setitem(sys.modules, name, mod)


def head_case(monkeypatch, vcp, mm):
    par = Par(attn_cp_size=8, attn_dp_size=1, tp_group=NS(world_size=8))
    stub(monkeypatch, "sglang.srt.layers.cp.utils", is_cp_active=lambda fb: True)
    stub(
        monkeypatch,
        "sglang.srt.model_executor.forward_context",
        get_attn_backend=lambda: NS(token_to_kv_pool=NS(request_window=None)),
    )
    stub(monkeypatch, "sglang.srt.runtime_context", get_parallel=lambda: par)
    g = {
        "torch": TorchProxy(),
        "_VCP": vcp,
        "_CP_SIZES": {8},
        "_MIN_TOKENS": 512,
        "_MAX_TOKENS": 8192,
        "_STEP": 32,
        "_dspark_eligible": lambda m: True,
    }
    f = load(HEAD, ["_ineligible", "_max_rows"], g)
    n = 512
    fb = FB(torch.zeros(4096, dtype=torch.long), [4096], mm=mm)
    fb.attn_cp_metadata = NS(per_rank_actual_token=[n] * 8)
    state = NS(pre=None, input=None, stats=None, streams=torch.zeros(n, 4, 2))
    model = NS(late_layer_start=20, start_layer=0)
    return f["_ineligible"](
        model,
        state,
        torch.zeros(n),
        torch.zeros(n),
        torch.zeros(8 * n),
        fb,
        False,
        object(),
        None,
    )


def tail_case(monkeypatch, vcp, mm):
    stub(
        monkeypatch,
        "sglang.srt.models.deepseek_v4_mhc",
        HcPending=type("HcPending", (), {}),
    )
    g = {
        "torch": TorchProxy(),
        "_VCP": vcp,
        "_ROWS": 128,
        "_st": {"skip": {}},
        "logger": LOG,
    }
    f = load(TAILG, ["_ineligible"], g)
    fb = FB(torch.zeros(4096, dtype=torch.long), [4096], mm=mm)
    model = NS(late_layer_start=20, layers={20: NS(self_attn=NS(attn_tp_size=1))})
    state = NS(input=None, stats=None, streams=torch.zeros(16, 4, 2))
    tail = NS(cp_metadata=object(), extend_seq_lens_cpu=[128])
    return f["_ineligible"](model, state, fb, False, tail)


def moe_case(monkeypatch, vcp, mm, bias):
    par = Par(
        attn_cp_size=4, attn_cp_rank=1, tp_group=NS(world_size=4, rank_in_group=1)
    )
    stub(monkeypatch, "sglang.srt.layers.cp.utils", is_cp_active=lambda fb: True)
    stub(
        monkeypatch,
        "sglang.srt.layers.moe",
        get_moe_a2a_backend=lambda: NS(is_none=lambda: True),
    )
    stub(monkeypatch, "sglang.srt.runtime_context", get_parallel=lambda: par)
    g = {
        "torch": TorchProxy(),
        "_VCP": vcp,
        "MIN_ROWS": 256,
        "_moe_ok": {},
        "_moe_supported": lambda m: (True, "ok"),
        "logger": LOG,
        "_state": {},
    }
    f = load(CPMOE, ["_eligible", "_vcp_vision_batch"], g)
    gate = NS(e_score_correction_bias_vl=torch.zeros(4) if bias else None)
    layer = NS(config=NS(model_type="deepseek_v41"), mlp=NS(layer_id=3, gate=gate))
    fb = FB(torch.zeros(1024, dtype=torch.long), [1024], mm=mm)
    return f["_eligible"](layer, torch.zeros(512, 8, dtype=torch.bfloat16), fb)


IMAGE, TEXTS = [object()], (None, [None])


@pytest.mark.parametrize("mm", TEXTS)
@pytest.mark.parametrize("vcp", [True, False])
def test_gates_text_batch_unchanged(monkeypatch, vcp, mm):
    assert head_case(monkeypatch, vcp, mm) is None
    assert tail_case(monkeypatch, vcp, mm) is None
    for bias in (True, False):
        assert moe_case(monkeypatch, vcp, mm, bias) is True


def test_gates_image_batch(monkeypatch):
    assert head_case(monkeypatch, True, IMAGE) == "mm"
    assert tail_case(monkeypatch, True, IMAGE) == "mm"
    assert moe_case(monkeypatch, True, IMAGE, bias=True) is False
    # no vision routing at that layer: the local router keeps it
    assert moe_case(monkeypatch, True, IMAGE, bias=False) is True


def test_gates_image_batch_env_unset(monkeypatch):
    """Without the env an image batch keeps the text fast paths, as before [vcp]."""
    assert head_case(monkeypatch, False, IMAGE) is None
    assert tail_case(monkeypatch, False, IMAGE) is None
    assert moe_case(monkeypatch, False, IMAGE, bias=True) is True


@pytest.mark.parametrize(
    "vcp,hip,a2a,ok",
    [
        (True, True, True, True),
        (True, True, False, False),
        (True, False, True, False),
        (False, True, True, False),
    ],
)
def test_vision_guard(vcp, hip, a2a, ok):
    g = {
        "_VCP": vcp,
        "_is_hip": hip,
        "get_moe_a2a_backend": lambda: NS(is_none=lambda: a2a),
        "logger": LOG,
        "get_parallel": lambda: NS(attn_cp_size=4),
    }
    assert load(DSV4, ["_vcp_cp_vision_ok"], g)["_vcp_cp_vision_ok"]() is ok


@pytest.mark.parametrize("vcp", [True, False])
def test_logit_ids(vcp):
    raw, ids, merged, mask, table = image_batch([37, 91], [(5, 21)])
    g = {"_VCP": vcp, "MM_PAD_SHIFT_VALUE": MMS, "torch": torch}
    f = load(DSV4, ["_vcp_logit_ids", "_vcp_has_mm"], g)
    model = NS(vision=object(), config=NS(image_token_id=IMG))
    fb = FB(raw.clone(), [37, 91], mm=[object(), None])
    out = f["_vcp_logit_ids"](model, fb)
    if vcp:
        assert torch.equal(out, ids) and torch.equal(fb.input_ids, raw)
    else:
        assert out is fb.input_ids
    fb_text = FB(raw.clone(), [37, 91], mm=None)
    assert f["_vcp_logit_ids"](model, fb_text) is fb_text.input_ids
    no_vision = NS(vision=None, config=model.config)
    assert f["_vcp_logit_ids"](no_vision, fb) is fb.input_ids


# ----------------------------------------------------------------------------------- #
# 5. the flags read both envs, and every [vcp] site is where the change put it

FLAG_SRC = {
    DSV4: ([], {"_s15_os": os}),
    RUNNER: ([], {"os": os}),
    CPMOE: (["_on", "=_CP"], {"os": os}),
    HEAD: (["_on"], {"os": os}),
    TAILG: (["_on"], {"os": os}),
}


@pytest.mark.parametrize(
    "env,on",
    [
        ({}, False),
        ({"SGLANG_DSV41_HIP_PREFILL_CP": "1"}, False),
        ({VISION_ENV: "1"}, False),
        ({"SGLANG_DSV41_HIP_PREFILL_CP": "1", VISION_ENV: "1"}, True),
        ({"SGLANG_DSV41_HIP_PREFILL_CP": "true", VISION_ENV: "true"}, True),
        ({"SGLANG_DSV41_HIP_PREFILL_CP": "1", VISION_ENV: "0"}, False),
    ],
)
def test_env_flags(monkeypatch, env, on):
    for k in ("SGLANG_DSV41_HIP_PREFILL_CP", VISION_ENV):
        monkeypatch.delenv(k, raising=False)
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    for path, (deps, g) in FLAG_SRC.items():
        assert load(path, deps + ["=_VCP"], dict(g))["=_VCP"] is on, path


def _vcp_first(test):
    if isinstance(test, ast.Name):
        return test.id == "_VCP"
    return (
        isinstance(test, ast.BoolOp)
        and isinstance(test.op, ast.And)
        and _vcp_first(test.values[0])
    )


def _gated(call, parents):
    """call runs only when _VCP is true: it sits behind `_VCP and` in the same
    expression, or in the body of an `if _VCP and ...:`."""
    child, node = call, parents.get(call)
    while node is not None:
        if isinstance(node, ast.BoolOp) and isinstance(node.op, ast.And):
            if _vcp_first(node.values[0]) and child is not node.values[0]:
                return True
        if isinstance(node, ast.If) and child in node.body and _vcp_first(node.test):
            return True
        child, node = node, parents.get(node)
    return False


@pytest.mark.parametrize(
    "path,qualname,helper,gated",
    [
        # these two helpers return the stock value themselves when _VCP is false
        (DSV4, "DeepseekV4ForCausalLM.__init__", "_vcp_cp_vision_ok", False),
        (DSV4, "DeepseekV4ForCausalLM.postprocess_cp_output", "_vcp_logit_ids", False),
        (
            DSV4,
            "DeepseekV4Model._forward_layers_hc_pre_from_prev",
            "_vcp_tail_ids_global",
            True,
        ),
        (RUNNER, "EagerRunner._execute_extend", "_vcp_mm_batch", True),
        (RUNNER, "EagerRunner._execute_extend_cp", "_vcp_mm_batch", True),
        (CPMOE, "_eligible", "_vcp_vision_batch", True),
    ],
)
def test_vcp_call_sites(path, qualname, helper, gated):
    func = _defs(path)[qualname]
    parents = {ch: node for node in ast.walk(func) for ch in ast.iter_child_nodes(node)}
    calls = [
        n
        for n in ast.walk(func)
        if isinstance(n, ast.Call) and getattr(n.func, "id", None) == helper
    ]
    assert len(calls) == 1, f"{qualname} calls {helper} {len(calls)} times"
    if gated:
        assert _gated(calls[0], parents), f"{helper} in {qualname} is not behind _VCP"


def test_vision_guard_site():
    """The vision tower is refused under prefill CP unless _vcp_cp_vision_ok()."""
    func = _defs(DSV4)["DeepseekV4ForCausalLM.__init__"]
    exprs = [ast.unparse(n) for n in ast.walk(func) if isinstance(n, ast.BoolOp)]
    want = "get_parallel().attn_cp_size != 1 and (not _vcp_cp_vision_ok())"
    assert exprs.count(want) == 1


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
