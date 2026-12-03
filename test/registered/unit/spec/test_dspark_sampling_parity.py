"""[dspark-parity] DSPARK verify sampling against the regular sampler (SGLANG_DSPARK_SAMPLING_PARITY). CPU only:
  HIP_VISIBLE_DEVICES= CUDA_VISIBLE_DEVICES= python3 -m pytest -q test_dspark_sampling_parity.py

It imports the real sglang.srt.sampling (SamplingBatchInfo, penaltylib) and the installed dspark_sampling_parity.
Modules that need a GPU at import (layers/sampler.py, dflash_utils.py, dspark_accept.py, dspark_verify.py) are not
imported: the functions under test are compiled from their source text, and the accept kernel (reject_sampling.py)
runs in the Triton interpreter. DSPARK_PARITY_TEST_N (default 3000) sets the number of verify rows of C5.
  C0 the [dspark-parity] hooks are in place (dspark_verify 5, dspark_accept 2, schedule_batch 1)
  C1 switch parsing; with the switch off every hook is a no-op (logits bit-identical, the same tensor back,
     verify_logits_adjustments_are_noop as before)
  C2 bans: each verify row equals the regular SamplingBatchInfo.apply_lazy_ng20_mask row; the verify target
     probabilities equal the regular softmax(masked / T) within 1e-6 and banned tokens are exactly 0
  C3 min_p (alone, with top_p, with top_k, mixed with min_p 0 rows): the verify target distribution equals the
     regular top_k_top_p_min_p_sampling_from_probs_torch weights (normalised) within 1e-6
  C4 penalties: committed tokens fed in uneven steps by cumulate_penalty_tokens give the penalizer state of
     feeding each request token by token; every verify row equals the regular (logits + additive) then scaling
  C5 end to end through the patched _accept_sampling_core and chain_speculative_sampling_triton: the first
     emitted token follows the regular distribution (chi-square p > 1e-3, banned tokens never emitted); with
     the switch off the banned token is emitted (the shipped gap is reproduced)
  C6 fast-path gate: verify_logits_adjustments_are_noop is False exactly when bans / penalty buffers / min_p
     are due, and _blockwise_rejection_applies excludes min_p batches
"""
import os

os.environ.setdefault("TRITON_INTERPRET", "1")

import __future__
import ast
import functools
import importlib.util
import logging
import math
import sys
import time
import types
from typing import Any, Optional

import pytest
import torch
import torch.nn.functional as F

import sglang
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=180, suite="base-a-test-cpu")

ROOT = os.path.dirname(os.path.abspath(sglang.__file__))
N = int(os.environ.get("DSPARK_PARITY_TEST_N", "3000"))
HOOKS = {
    "srt/speculative/dspark_components/dspark_verify.py": 5,
    "kernels/ops/speculative/dspark/dspark_accept.py": 2,
    "srt/managers/schedule_batch.py": 1,
}
BANS = torch.tensor([[3, 7], [-1, -1], [11, -1], [0, 49]])


def _src(rel):
    return os.path.join(ROOT, rel)


def load_funcs(path, names, namespace):
    tree = ast.parse(open(path, encoding="utf-8").read(), path)
    nodes = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name in names]
    missing = set(names) - {n.name for n in nodes}
    if missing:
        raise RuntimeError(f"{path}: {sorted(missing)} not found")
    code = compile(ast.Module(body=nodes, type_ignores=[]), path, "exec",
                   flags=__future__.annotations.compiler_flag, dont_inherit=True)
    exec(code, namespace)
    return [namespace[n] for n in names]


def load_path(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class Info:
    """The SamplingBatchInfo fields the verify path reads."""

    def __init__(self, bs, **kw):
        self.bs = bs
        self.temperatures = torch.ones(bs, 1)
        self.top_ps = torch.ones(bs)
        self.top_ks = torch.full((bs,), 1 << 30, dtype=torch.int32)
        self.min_ps = torch.zeros(bs)
        self.need_top_p_sampling = False
        self.need_top_k_sampling = False
        self.need_min_p_sampling = False
        self.is_all_greedy = False
        self.is_any_greedy = False
        self.has_custom_logit_processor = False
        self.penalizer_orchestrator = None
        self.acc_additive_penalties = None
        self.acc_scaling_penalties = None
        self.grammar_mask = None
        self.logit_bias = None
        self.lazy_ng20_token_ids = None
        for k, v in kw.items():
            setattr(self, k, v)

    def __len__(self):
        return self.bs


def chi2_sf(x, k):
    """Upper tail of the chi-square distribution (regularized incomplete gamma Q(k/2, x/2))."""
    a, x = k / 2.0, x / 2.0
    if x <= 0:
        return 1.0
    gln = math.lgamma(a)
    if x < a + 1:
        term = total = 1.0 / a
        ap = a
        for _ in range(1000):
            ap += 1
            term *= x / ap
            total += term
            if abs(term) < abs(total) * 1e-12:
                break
        return 1.0 - total * math.exp(-x + a * math.log(x) - gln)
    b = x + 1 - a
    c, d = 1e300, 1 / b
    h = d
    for i in range(1, 1000):
        an = -i * (i - a)
        b += 2
        d = an * d + b
        d = 1e-300 if abs(d) < 1e-300 else d
        c = b + an / c
        c = 1e-300 if abs(c) < 1e-300 else c
        d = 1 / d
        h *= d * c
        if abs(d * c - 1) < 1e-12:
            break
    return math.exp(-x + a * math.log(x) - gln) * h


def chi_square(counts, probs, n):
    exp = probs * n
    keep = exp >= 5
    obs_k, exp_k = counts[keep], exp[keep]
    obs_r, exp_r = counts[~keep].sum(), exp[~keep].sum()
    stat = float(((obs_k - exp_k) ** 2 / exp_k).sum())
    dof = int(keep.sum()) - 1
    if exp_r >= 5:
        stat += float((obs_r - exp_r) ** 2 / exp_r)
        dof += 1
    return stat, max(dof, 1), chi2_sf(stat, max(dof, 1))


@pytest.fixture(scope="module")
def h():
    """The parity module, the regular sampler and the DSPARK verify functions (compiled from their source)."""
    from sglang.srt.sampling import penaltylib
    from sglang.srt.sampling.sampling_batch_info import SamplingBatchInfo
    from sglang.srt.speculative.dspark_components import dspark_sampling_parity as parity

    ns_s = {"torch": torch, "Optional": Optional, "envs": None}
    (regular_filter, top_p_normalize_probs_torch) = load_funcs(
        _src("srt/layers/sampler.py"),
        ["top_k_top_p_min_p_sampling_from_probs_torch", "top_p_normalize_probs_torch"], ns_s)
    # _topp_nosort_fn ([topp-nosort]) returns None for CPU tensors: the renorm falls through to the torch path
    ns_d = {"torch": torch, "F": F, "Optional": Optional, "Any": Any, "top_k_renorm_prob": None,
            "top_p_renorm_prob": None, "is_npu": lambda: False, "_DFLASH_CHAIN_VERIFY_BUFFERS": {},
            "top_p_normalize_probs_torch": top_p_normalize_probs_torch,
            "apply_custom_logit_processor": None, "logger": logging.getLogger("dflash_utils"),
            "_TOPP_IS_HIP": torch.version.hip is not None,
            "_TOPP_NOSORT": {"mode": None, "at": 0.0, "warned": False},
            "_topp_os": os, "_topp_time": time, "_topp_functools": functools}
    dflash_utils = _src("srt/speculative/dflash_utils.py")
    (build_target_probs, get_buffers, apply_dflash_adjust) = load_funcs(
        dflash_utils,
        ["build_speculative_verify_target_probs", "_get_or_create_chain_verify_buffers",
         "apply_dflash_verify_logits_adjustments"], ns_d)
    renorm = ["_dflash_top_k_renorm_prob", "_dflash_top_p_renorm_prob", "_dflash_npu_top_k_top_p_renorm_prob"]
    if "\ndef _topp_nosort_fn(" in open(dflash_utils, encoding="utf-8").read():
        renorm.append("_topp_nosort_fn")
    load_funcs(dflash_utils, renorm, ns_d)
    rs = load_path("dspark_parity_reject_sampling", _src("kernels/ops/speculative/reject_sampling.py"))
    ns_a = {"torch": torch, "Optional": Optional, "partial": functools.partial, "_is_npu": False,
            "build_speculative_verify_target_probs": build_target_probs,
            "_get_or_create_chain_verify_buffers": get_buffers,
            "chain_speculative_sampling_triton": rs.chain_speculative_sampling_triton,
            "_dspark_parity": parity, "DFlashDraftInputV2": object}
    (softmax_temp, accept_core) = load_funcs(
        _src("kernels/ops/speculative/dspark/dspark_accept.py"), ["softmax_temp", "_accept_sampling_core"], ns_a)

    class SoftmaxTemp:
        @classmethod
        def execute(cls, **kw):
            return softmax_temp(**kw)

    ns_a["SoftmaxTemp"] = SoftmaxTemp
    ns_v = {"_dspark_parity": parity, "Optional": Optional}
    (noop_gate, blockwise_applies) = load_funcs(
        _src("srt/speculative/dspark_components/dspark_verify.py"),
        ["verify_logits_adjustments_are_noop", "_blockwise_rejection_applies"], ns_v)
    yield types.SimpleNamespace(
        parity=parity, penaltylib=penaltylib, SamplingBatchInfo=SamplingBatchInfo, regular_filter=regular_filter,
        build_target_probs=build_target_probs, apply_dflash_adjust=apply_dflash_adjust,
        softmax_temp=softmax_temp, accept_core=accept_core, noop_gate=noop_gate,
        blockwise_applies=blockwise_applies)
    parity.reload()


@pytest.fixture(autouse=True)
def _fresh_state(h):
    torch.manual_seed(1234)
    yield
    h.parity.reload()


# ---------------------------------------------------------------- C0 hooks


def test_c0_hooks_present():
    counts = {rel: open(_src(rel), encoding="utf-8").read().count("[dspark-parity]") for rel in HOOKS}
    assert counts == HOOKS


# ---------------------------------------------------------------- C1 parsing and off identity


def test_c1_parse(h):
    full = frozenset(h.parity.PARTS)
    cases = {None: frozenset(), "": frozenset(), "0": frozenset(), "off": frozenset(), "1": full, "on": full,
             "ALL": full, "guards": frozenset({"guards"}), "guards, minp": frozenset({"guards", "minp"}),
             "penalties,bogus": frozenset({"penalties"})}
    assert {k: h.parity.parse(k) for k in cases} == cases


def _all_due_info(bs, vocab):
    """A batch on which every hook would act with the switch on."""
    return Info(bs, lazy_ng20_token_ids=BANS, acc_additive_penalties=torch.randn(bs, vocab),
                acc_scaling_penalties=torch.rand(bs, vocab) + 1.0, need_min_p_sampling=True,
                min_ps=torch.full((bs,), 0.3))


def test_c1_off_logits_bit_identical(h):
    bs, rows, vocab = 4, 6, 50
    info = _all_due_info(bs, vocab)
    h.parity.reload("0")
    logits = torch.randn(bs * rows, vocab)
    before = logits.clone()
    h.parity.adjust_verify_logits(logits, info, rows)
    assert torch.equal(logits, before)


def test_c1_off_min_p_returns_the_same_tensor_unchanged(h):
    bs, rows, vocab = 4, 6, 50
    info = _all_due_info(bs, vocab)
    h.parity.reload("0")
    probs = torch.rand(bs, rows, vocab)
    before = probs.clone()
    assert h.parity.filter_min_p(probs, info) is probs
    assert torch.equal(probs, before)


def test_c1_off_requires_eager_false(h):
    info = _all_due_info(4, 50)
    h.parity.reload("0")
    assert not h.parity.requires_eager(info)


def test_c1_off_noop_gate_as_shipped(h):
    """Bans are ignored with the switch off; logit_bias still takes the slow path."""
    h.parity.reload("0")
    assert h.noop_gate(Info(4, lazy_ng20_token_ids=BANS)) is True
    assert h.noop_gate(None) is True
    assert h.noop_gate(Info(4, logit_bias=torch.zeros(4, 50))) is False


# ---------------------------------------------------------------- C2 bans


def _bans_case(h):
    bs, rows, vocab = 4, 6, 50
    h.parity.reload("1")
    temps = torch.tensor([0.7, 1.0, 0.6, 1.3]).view(bs, 1)
    base = torch.randn(bs, vocab) * 3
    info = Info(bs, lazy_ng20_token_ids=BANS, temperatures=temps)
    regular = base.clone()
    h.SamplingBatchInfo.apply_lazy_ng20_mask(info, regular)
    verify = base.repeat_interleave(rows, dim=0).clone()
    h.parity.adjust_verify_logits(verify, info, rows)
    return types.SimpleNamespace(bs=bs, rows=rows, vocab=vocab, temps=temps, base=base, regular=regular,
                                 verify=verify)


def test_c2_bans_every_verify_row_equals_regular_masked_row(h):
    c = _bans_case(h)
    assert torch.equal(c.verify.view(c.bs, c.rows, c.vocab), c.regular[:, None, :].expand(c.bs, c.rows, c.vocab))


def test_c2_bans_verify_target_probs_equal_regular(h):
    c = _bans_case(h)
    p_reg = torch.softmax(c.regular / c.temps, dim=-1)
    p_dsp = h.softmax_temp(logits=c.verify, temperatures=c.temps, rows_per_request=c.rows).view(
        c.bs, c.rows, c.vocab)
    err = (p_dsp - p_reg[:, None, :]).abs().max().item()
    banned_mass = sum(p_dsp[i, :, t].sum().item() for i in range(c.bs) for t in BANS[i].tolist() if t >= 0)
    assert err <= 1e-6, f"max |dp| {err:.2e}"
    assert banned_mass == 0.0


def test_c2_shipped_gap_banned_logits_stay_finite(h):
    """apply_dflash_verify_logits_adjustments, the path without the switch, does not apply the bans."""
    c = _bans_case(h)
    raw = c.base.repeat_interleave(c.rows, dim=0).clone()
    h.apply_dflash_adjust(next_token_logits=raw, sampling_info=Info(c.bs, lazy_ng20_token_ids=BANS),
                          draft_token_num=c.rows)
    assert bool(torch.isfinite(raw.view(c.bs, c.rows, c.vocab)[0, :, 3]).all())


# ---------------------------------------------------------------- C3 min_p


def _regular_weights(h, logits2d, temps2d, top_ks, top_ps, min_ps):
    probs = torch.softmax(logits2d / temps2d, dim=-1)
    _, sort, idx, _ = h.regular_filter(probs, top_ks, top_ps, min_ps, True, None, None, return_filtered_probs=True)
    dense = torch.zeros_like(probs).scatter_(1, idx.long(), sort)
    return dense / dense.sum(dim=-1, keepdim=True)


MIN_P_CASES = {
    "min_p": (None, None, [0.05, 0.2, 0.5, 0.0, 0.1, 0.9]),
    "min_p + top_p": (None, [0.9, 0.8, 0.95, 0.7, 1.0, 0.5], [0.05, 0.2, 0.0, 0.1, 0.3, 0.02]),
    "min_p + top_k (dense)": ([20, 50, 400, 5, 100, 1 << 30], None, [0.05, 0.0, 0.2, 0.1, 0.3, 0.02]),
    "min_p + top_k (sparse)": ([20, 50, 300, 5, 100, 7], None, [0.05, 0.0, 0.2, 0.1, 0.3, 0.02]),
}


@pytest.mark.parametrize("label", list(MIN_P_CASES))
def test_c3_min_p_verify_target_equals_regular_filtered_weights(h, label):
    top_k, top_p, mins = MIN_P_CASES[label]
    v3, bs3, rows3 = 400, 6, 3
    h.parity.reload("1")
    logits3 = torch.randn(bs3 * rows3, v3) * 2.5
    temps3 = torch.tensor([0.7, 1.0, 0.6, 1.2, 0.8, 0.9]).view(bs3, 1)
    info3 = Info(bs3, temperatures=temps3, min_ps=torch.tensor(mins), need_min_p_sampling=True)
    if top_k is not None:
        info3.top_ks = torch.tensor(top_k, dtype=torch.int32)
        info3.need_top_k_sampling = True
    if top_p is not None:
        info3.top_ps = torch.tensor(top_p)
        info3.need_top_p_sampling = True
    if top_k is None and top_p is None:
        dsp = h.softmax_temp(logits=logits3, temperatures=temps3, rows_per_request=rows3).view(bs3, rows3, -1)
    else:
        dsp = h.build_target_probs(next_token_logits=logits3, sampling_info=info3, draft_token_num=rows3,
                                   bs=bs3, max_top_k=None, uniform_top_k_value=None)
    dsp = h.parity.filter_min_p(dsp, info3)
    reg = _regular_weights(h, logits3, temps3.repeat_interleave(rows3, dim=0),
                           info3.top_ks.repeat_interleave(rows3), info3.top_ps.repeat_interleave(rows3),
                           info3.min_ps.repeat_interleave(rows3)).view(bs3, rows3, -1)
    err = (dsp - reg).abs().max().item()
    assert torch.equal(dsp > 0, reg > 0), "support differs"
    assert err <= 1e-6, f"max |dp| {err:.2e}"


# ---------------------------------------------------------------- C4 penalties


class Tok:
    eos_token_id = 0
    additional_stop_token_ids = None


class Req:
    def __init__(self, freq, pres, rep, min_new):
        self.sampling_params = types.SimpleNamespace(
            frequency_penalty=freq, presence_penalty=pres, repetition_penalty=rep,
            min_new_tokens=min_new, stop_token_ids=None)
        self.eos_token_ids = {1}
        self.tokenizer = Tok()
        self.output_ids = []


class Batch:
    def __init__(self, reqs):
        self.reqs = reqs
        self.device = "cpu"


PENALTY_PARAMS = [(0.5, 0.0, 1.0, 0), (0.0, 0.7, 1.0, 12), (0.0, 0.0, 1.3, 0), (0.3, 0.4, 1.1, 30),
                  (0.0, 0.0, 1.0, 5)]
V4, ROWS4 = 40, 5


def _penalizers(h):
    pl = h.penaltylib
    return {pl.BatchedFrequencyPenalizer, pl.BatchedMinNewTokensPenalizer, pl.BatchedPresencePenalizer,
            pl.BatchedRepetitionPenalizer}


def _penalty_run(h):
    """Committed tokens fed by cumulate_penalty_tokens in uneven DSPARK steps, with the switch on."""
    h.parity.reload("1")
    reqs = [Req(*p) for p in PENALTY_PARAMS]
    batch = Batch(reqs)
    orch = h.penaltylib.BatchedPenalizerOrchestrator(vocab_size=V4, batch=batch, penalizers=_penalizers(h))
    batch.sampling_info = types.SimpleNamespace(penalizer_orchestrator=orch)
    g = torch.Generator().manual_seed(7)
    streams = [torch.randint(2, V4, (int(torch.randint(5, 25, (1,), generator=g)),), generator=g).tolist()
               for _ in reqs]
    pos = [0] * len(reqs)
    while any(pos[i] < len(streams[i]) for i in range(len(reqs))):
        for i, r in enumerate(reqs):
            k = int(torch.randint(0, 7, (1,), generator=g))
            r.output_ids.extend(streams[i][pos[i]:pos[i] + k])
            pos[i] = min(pos[i] + k, len(streams[i]))
        h.parity.cumulate_penalty_tokens(batch)
    h.parity.cumulate_penalty_tokens(batch)
    add_all = torch.zeros(len(reqs), V4)
    orch.accumulate_additive_penalties(add_all)
    scale_all = orch.accumulate_scaling_penalties()
    info = Info(len(reqs), acc_additive_penalties=add_all, acc_scaling_penalties=scale_all)
    return types.SimpleNamespace(batch=batch, orch=orch, streams=streams, add_all=add_all, scale_all=scale_all,
                                 info=info, logits=torch.randn(len(reqs) * ROWS4, V4) * 4)


def test_c4_penalty_state_after_uneven_steps_equals_token_by_token(h):
    r = _penalty_run(h)
    for i, p in enumerate(PENALTY_PARAMS):
        ref = h.penaltylib.BatchedPenalizerOrchestrator(vocab_size=V4, batch=Batch([Req(*p)]),
                                                        penalizers=_penalizers(h))
        for t in r.streams[i]:
            ref.cumulate_output_tokens(torch.tensor([t]))
        add_ref = torch.zeros(1, V4)
        ref.accumulate_additive_penalties(add_ref)
        scale_ref = ref.accumulate_scaling_penalties()
        assert torch.equal(r.add_all[i], add_ref[0]), f"request {i}: additive penalties differ"
        if scale_ref is None:
            assert r.scale_all is None or torch.all(r.scale_all[i] == 1.0), f"request {i}: scaling differs"
        else:
            assert torch.equal(r.scale_all[i], scale_ref[0]), f"request {i}: scaling differs"
    min_new = r.orch.penalizers[h.penaltylib.BatchedMinNewTokensPenalizer]
    assert min_new.len_output_tokens.view(-1).tolist() == [len(s) for s in r.streams]


def test_c4_verify_rows_equal_regular_additive_then_scaling(h):
    r = _penalty_run(h)
    got = r.logits.clone()
    h.parity.adjust_verify_logits(got, r.info, ROWS4)
    x = r.logits.view(-1, ROWS4, V4) + r.add_all[:, None, :]
    s = r.scale_all[:, None, :]
    want = torch.where(x < 0, x * s, x / s)
    got3 = got.view(-1, ROWS4, V4)
    finite = torch.isfinite(want)
    # the -inf entries are the min_new_tokens stop mask
    assert torch.equal(torch.isinf(got3), torch.isinf(want)) and torch.equal(got3[~finite], want[~finite])
    err = (got3[finite] - want[finite]).abs().max().item()
    assert err <= 1e-6, f"max err {err:.2e} on finite entries"


def test_c4_guards_minp_leaves_penalties_alone(h):
    r = _penalty_run(h)
    h.parity.reload("guards,minp")
    got = r.logits.clone()
    h.parity.adjust_verify_logits(got, r.info, ROWS4)
    h.parity.cumulate_penalty_tokens(r.batch)
    assert torch.equal(got, r.logits)


# ---------------------------------------------------------------- C5 end to end through the kernel


GAMMA, VOCAB5, TEMP5 = 4, 24, 0.7


def _first_emitted_tokens(h, mode, min_p):
    """Histogram of the first emitted token over N verify rows of the same request through the accept kernel."""
    w = GAMMA + 1
    g = torch.Generator().manual_seed(11)
    t_logits = torch.randn(w, VOCAB5, generator=g)
    t_logits[0, 5] = t_logits[0].max() + 1.5  # the looping token the guard bans: most of row 0's mass
    # a draft close to the target that proposes the looping token as well, so both the accepted-draft
    # branch and the residual branch of the kernel carry weight
    q_logits = t_logits[:GAMMA] / TEMP5 + 0.5 * torch.randn(GAMMA, VOCAB5, generator=g)
    q_logits[0, 5] = q_logits[0].max() + 1.0
    q = torch.softmax(q_logits, dim=-1)
    h.parity.reload(mode)
    ban = torch.tensor([[5, 9]]).repeat(N, 1)
    info5 = Info(N, temperatures=torch.full((N, 1), TEMP5), lazy_ng20_token_ids=ban,
                 min_ps=torch.full((N,), min_p), need_min_p_sampling=min_p > 0)
    logits = t_logits.repeat(N, 1).clone()
    h.parity.adjust_verify_logits(logits, info5, w)
    drafts = torch.stack([torch.multinomial(q[j], N, replacement=True, generator=g) for j in range(GAMMA)], 1)
    cands = torch.cat([torch.full((N, 1), 2, dtype=torch.int64), drafts], dim=1)
    dprobs = q.unsqueeze(0).expand(N, GAMMA, VOCAB5).contiguous()
    draft_input = types.SimpleNamespace(max_top_k=None, uniform_top_k_value=None)
    correct, _, acc_idx, predicts = h.accept_core(
        candidates=cands, target_logits=logits, draft_probs=dprobs, sampling_info=info5,
        draft_input=draft_input, gamma=GAMMA, verify_num_draft_tokens=w, cutoff_verify_lens=None,
        block_verification=False)
    bonus = predicts[acc_idx[torch.arange(N), correct.long()].long()].long()
    first = torch.where(correct >= 1, cands[:, 1], bonus)
    return torch.bincount(first, minlength=VOCAB5).double(), t_logits


def _regular_row0(t_logits, min_p, banned):
    lg = t_logits[0].clone()
    if banned:
        lg[[5, 9]] = float("-inf")
    p = torch.softmax(lg / TEMP5, dim=-1).double()
    if min_p > 0:
        p = torch.where(p < p.max() * min_p, torch.zeros_like(p), p)
        p = p / p.sum()
    return p


@pytest.mark.parametrize("min_p", [0.0, 0.05], ids=["bans", "bans + min_p"])
def test_c5_first_emitted_token_follows_regular_distribution(h, min_p):
    counts, t_logits = _first_emitted_tokens(h, "1", min_p)
    p0 = _regular_row0(t_logits, min_p, banned=True)
    stat, dof, pval = chi_square(counts, p0, N)
    assert int(counts[5] + counts[9]) == 0, "banned token emitted"
    assert int(counts[p0 == 0].sum()) == 0, "token outside the regular support emitted"
    assert dof >= 3 and pval > 1e-3, f"n {N}, chi2 {stat:.1f} dof {dof} p {pval:.3f}"


def test_c5_switch_off_emits_the_banned_token(h):
    """The shipped behaviour: the bans are not applied and the unmasked distribution is sampled."""
    counts, t_logits = _first_emitted_tokens(h, "0", 0.0)
    p = _regular_row0(t_logits, 0.0, banned=False)
    stat, dof, pval = chi_square(counts, p, N)
    assert counts[5] > 0.5 * N * p[5].item(), f"banned token 5 emitted {int(counts[5])} of {N}"
    assert pval > 1e-3, f"chi2 {stat:.1f} dof {dof} p {pval:.3f}"


# ---------------------------------------------------------------- C6 fast-path gate


def _gate_cases():
    bs = 3
    return {
        "nothing due": (Info(bs), True),
        "bans": (Info(bs, lazy_ng20_token_ids=torch.tensor([[1], [-1], [2]])), False),
        "additive": (Info(bs, acc_additive_penalties=torch.zeros(bs, 8)), False),
        "scaling": (Info(bs, acc_scaling_penalties=torch.ones(bs, 8)), False),
        "min_p": (Info(bs, need_min_p_sampling=True, min_ps=torch.full((bs,), 0.1)), False),
        "min_p all greedy": (Info(bs, need_min_p_sampling=True, is_all_greedy=True), True),
    }


def test_c6_noop_gate_with_the_switch_on(h):
    cases = _gate_cases()
    h.parity.reload("1")
    got = {k: h.noop_gate(info) for k, (info, _) in cases.items()}
    assert all(got[k] is want for k, (_, want) in cases.items()), got


def test_c6_guards_only_gates_on_bans(h):
    cases = _gate_cases()
    h.parity.reload("guards")
    assert h.noop_gate(cases["bans"][0]) is False
    assert h.noop_gate(cases["additive"][0]) is True
    assert h.noop_gate(cases["min_p"][0]) is True


def test_c6_blockwise_rejection_excludes_min_p(h):
    cases = _gate_cases()
    h.parity.reload("1")
    noise = object()
    assert h.blockwise_applies(sampling_info=cases["nothing due"][0], rejection_noise=noise,
                               block_verification=False) is True
    assert h.blockwise_applies(sampling_info=cases["min_p"][0], rejection_noise=noise,
                               block_verification=False) is False


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
