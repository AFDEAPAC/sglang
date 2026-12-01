"""[cpds] Prefill CP x DSPARK on DeepSeek-V4.1: the compact bounded-replay tail rows keep their global order through
the CP gather, the logits and the DSpark KV injection (sglang #47406 / #50039 ports + a simulation of the HIP tail CP
layouts of every rank). CPU only, the GPUs hidden:
  HIP_VISIBLE_DEVICES= CUDA_VISIBLE_DEVICES= python3 -m pytest -q test_dsv41_cp_dspark_tail.py
"""

import contextlib
import random
import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.kernels.ops.attention.dsv4.attn_metadata_kernels import (
    late_layer_tail_layout,
)
from sglang.srt.layers.attention import deepseek_v4_backend as dsv4_backend
from sglang.srt.layers.attention import deepseek_v4_backend_hip_radix as hip_backend
from sglang.srt.layers.attention.deepseek_v4_backend import LateLayerTail
from sglang.srt.layers.cp import interleave
from sglang.srt.layers.cp.interleave import (
    InterleaveContextParallelMetadata,
    InterleaveCPStrategy,
)
from sglang.srt.layers.cp.padding import pad_logical_token_to_physical
from sglang.srt.model_executor.forward_batch_info import ForwardMode
from sglang.srt.model_executor.runner import eager_runner
from sglang.srt.models import deepseek_v4, deepseek_v4_nextn
from sglang.srt.models.deepseek_v4 import DeepseekV4ForCausalLM
from sglang.srt.runtime_context import get_context, get_parallel
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=30, suite="base-a-test-cpu")

TAIL = 128  # SWA_WINDOW
DIM = 5


# ----------------------------------------------------------------------------- #47406 model-side tests (ported)
def make_model(capture=True, bounded=True):
    model = DeepseekV4ForCausalLM.__new__(DeepseekV4ForCausalLM)
    torch.nn.Module.__init__(model)
    model.capture_aux_hidden_states = capture
    model.model = SimpleNamespace(late_layer_start=3 if bounded else None)
    model.lm_head = object()
    model.logits_processor = mock.Mock(return_value=SimpleNamespace())
    return model


def make_batch():
    return SimpleNamespace(
        input_ids=torch.arange(512),
        forward_mode=ForwardMode.EXTEND,
        attn_cp_metadata=object(),
        return_logprob=False,
        extend_seq_lens_cpu=[302, 210],
        extend_logprob_start_lens_cpu=[302, 210],
    )


def make_tail(*, cp=True, graph=False, global_indices=True):
    indices = torch.tensor([300, 301, 510, 511])
    return LateLayerTail(
        token_indices=torch.tensor([75, 127]) if cp else indices,
        positions=torch.arange(2 if cp else 4),
        extend_seq_lens=torch.tensor([2, 2]),
        extend_seq_lens_cpu=[2, 2],
        swa_out_cache_loc=torch.arange(4),
        cp_metadata=object() if cp else None,
        global_token_indices=indices if (cp and global_indices) else None,
        real_rows_count=3 if graph else None,
    )


def backend_with(tail):
    return SimpleNamespace(tail_forward_metadata=SimpleNamespace(late_layer_tail=tail))


def same(a, b):
    if isinstance(a, torch.Tensor) or isinstance(b, torch.Tensor):
        return isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor) and torch.equal(a, b)
    return a == b


class TestCpBoundedReplayOutput(CustomTestCase):
    def test_compact_global_rows_reach_logits_and_dspark(self):
        model, batch, tail = make_model(), make_batch(), make_tail()
        original_metadata = batch.attn_cp_metadata
        local_hidden, local_pre = torch.zeros(2, 3), torch.zeros(2, 6)
        local_aux = torch.zeros(2, 9)
        hidden, global_aux = torch.arange(12.0).view(4, 3), torch.arange(36.0).view(4, 9)
        seen = []

        def gather(value, fb, stream):
            seen.append((value, fb.attn_cp_metadata))
            return hidden if value is local_hidden else global_aux

        with (
            mock.patch.object(deepseek_v4, "get_attn_backend", return_value=backend_with(tail)),
            mock.patch.object(deepseek_v4, "cp_gather_after_forward", side_effect=gather),
            mock.patch.object(torch.cuda, "current_stream", return_value=None),
            mock.patch.object(deepseek_v4.LogitsMetadata, "from_forward_batch", return_value=SimpleNamespace()),
        ):
            output = model.postprocess_cp_output(((local_hidden, local_pre), local_aux), batch)

        args, kwargs = model.logits_processor.call_args
        torch.testing.assert_close(args[0], torch.tensor([300, 301, 510, 511]))
        self.assertIs(args[1], hidden)
        self.assertIs(args[4], global_aux)
        self.assertEqual(args[3].extend_seq_lens_cpu, [2, 2])
        self.assertEqual(args[3].extend_logprob_start_lens_cpu, [2, 2])
        self.assertIsNone(kwargs["hidden_states_before_norm"])
        torch.testing.assert_close(output.hidden_states_token_indices, tail.global_token_indices)
        # hidden and aux gathered with the tail layout; pre_hc_head never gathered (#45096)
        self.assertEqual([m for _, m in seen], [tail.cp_metadata] * 2)
        self.assertEqual([v is local_pre for v, _ in seen], [False, False])
        self.assertIs(batch.attn_cp_metadata, original_metadata)

    def test_collective_failure_restores_full_metadata(self):
        model, batch, tail = make_model(), make_batch(), make_tail()
        original_metadata = batch.attn_cp_metadata
        with (
            mock.patch.object(deepseek_v4, "get_attn_backend", return_value=backend_with(tail)),
            mock.patch.object(deepseek_v4, "cp_gather_after_forward",
                              side_effect=RuntimeError("collective failed")),
            mock.patch.object(torch.cuda, "current_stream", return_value=None),
            self.assertRaisesRegex(RuntimeError, "collective failed"),
        ):
            model.postprocess_cp_output(((torch.zeros(2, 3), None), torch.zeros(2, 9)), batch)
        self.assertIs(batch.attn_cp_metadata, original_metadata)
        model.logits_processor.assert_not_called()

    def test_missing_cp_layout_fails_before_collective(self):
        for tail in (make_tail(cp=False), make_tail(global_indices=False)):
            model, batch = make_model(), make_batch()
            original_metadata = batch.attn_cp_metadata
            with (
                self.subTest(cp_metadata=tail.cp_metadata is not None),
                mock.patch.object(deepseek_v4, "get_attn_backend", return_value=backend_with(tail)),
                mock.patch.object(deepseek_v4, "cp_gather_after_forward") as gather,
                self.assertRaisesRegex(RuntimeError, "missing its tail layout"),
            ):
                model.postprocess_cp_output(((torch.zeros(2, 3), None), torch.zeros(2, 9)), batch)
            gather.assert_not_called()
            self.assertIs(batch.attn_cp_metadata, original_metadata)

    def test_full_rows_are_left_to_the_runner(self):
        # No tail (no bounded replay / no DSpark capture): None, nothing gathered, metadata untouched.
        for capture, bounded in ((True, False), (False, True), (False, False)):
            model, batch = make_model(capture=capture, bounded=bounded), make_batch()
            metadata = batch.attn_cp_metadata
            hidden, pre, aux = (torch.ones(512, n) for n in (3, 6, 9))
            raw = ((hidden, pre), aux) if capture else (hidden, pre)
            with (
                self.subTest(capture=capture, bounded=bounded),
                mock.patch.object(deepseek_v4, "get_attn_backend",
                                  side_effect=AssertionError("no tail lookup without a tail")),
                mock.patch.object(deepseek_v4, "cp_gather_after_forward") as gather,
            ):
                self.assertIsNone(model.postprocess_cp_output(raw, batch))
            gather.assert_not_called()
            model.logits_processor.assert_not_called()
            self.assertIs(batch.attn_cp_metadata, metadata)

    def test_non_cp_graph_tail_still_trims_padding(self):
        model, batch, tail = make_model(), make_batch(), make_tail(cp=False, graph=True)
        raw = ((torch.ones(4, 3), torch.ones(4, 6)), torch.ones(4, 9))
        with (
            mock.patch.object(deepseek_v4, "get_attn_backend", return_value=backend_with(tail)),
            mock.patch.object(deepseek_v4.LogitsMetadata, "from_forward_batch", return_value=SimpleNamespace()),
        ):
            output = model._postprocess_output(raw, batch.input_ids, batch)
        args, _ = model.logits_processor.call_args
        torch.testing.assert_close(args[0], torch.tensor([300, 301, 510]))
        self.assertEqual(args[1].shape[0], 3)
        self.assertEqual(args[4].shape[0], 3)
        torch.testing.assert_close(output.hidden_states_token_indices, tail.token_indices[:3])

    def test_prompt_logprob_offsets_use_compact_lengths(self):
        model, batch, tail = make_model(), make_batch(), make_tail(cp=False)
        batch.return_logprob = True
        batch.extend_logprob_start_lens_cpu = [0, 210]
        with (
            mock.patch.object(deepseek_v4, "get_attn_backend", return_value=backend_with(tail)),
            mock.patch.object(deepseek_v4.LogitsMetadata, "from_forward_batch", return_value=SimpleNamespace()),
        ):
            model._postprocess_output(((torch.ones(4, 3), torch.ones(4, 6)), torch.ones(4, 9)),
                                      batch.input_ids, batch)
        metadata = model.logits_processor.call_args.args[3]
        self.assertEqual(metadata.extend_logprob_start_lens_cpu, [0, 2])

    def test_untouched_forward_agrees_with_postprocess_output_on_non_cp_tails(self):
        # forward() is unchanged; for a non-CP tail it and _postprocess_output make the same logits call.
        for graph in (False, True):
            calls = []
            for use_forward in (True, False):
                raw = ((torch.arange(12.0).view(4, 3), torch.ones(4, 6)), torch.arange(36.0).view(4, 9))
                model, batch, tail = make_model(), make_batch(), make_tail(cp=False, graph=graph)
                model.pp_group = SimpleNamespace(is_last_rank=True)
                model.model = mock.Mock(late_layer_start=3)
                model.model.forward.return_value = raw
                model.prepare_language_model_inputs = lambda ids, fb, emb: (ids, emb)
                with (
                    self.subTest(graph=graph, use_forward=use_forward),
                    mock.patch.object(deepseek_v4, "get_attn_backend", return_value=backend_with(tail)),
                    mock.patch.object(deepseek_v4, "get_attn_tp_context",
                                      return_value=SimpleNamespace(
                                          maybe_input_scattered=lambda fb: contextlib.nullcontext())),
                    mock.patch.object(deepseek_v4.LogitsMetadata, "from_forward_batch",
                                      side_effect=lambda fb: SimpleNamespace()),
                ):
                    if use_forward:
                        out = model.forward(batch.input_ids, None, batch)
                    else:
                        out = model._postprocess_output(raw, batch.input_ids, batch)
                args, kwargs = model.logits_processor.call_args
                calls.append((args, kwargs, out.hidden_states_token_indices))
            (fa, fk, fi), (pa, pk, pi) = calls
            for a, b in ((fa[0], pa[0]), (fa[1], pa[1]), (fa[4], pa[4]), (fi, pi)):
                torch.testing.assert_close(a, b)
            fm, pm = vars(fa[3]), vars(pa[3])
            self.assertEqual(sorted(fm), sorted(pm))
            self.assertTrue(all(same(fm[k], pm[k]) for k in fm))
            self.assertEqual(sorted(fk), sorted(pk))
            self.assertTrue(all(same(fk[k], pk[k]) for k in fk))


# ----------------------------------------------------------------------------- runner hook ([cpds] A3)
@contextlib.contextmanager
def no_shard(*_args):
    yield None, None, None


def runner_for(model):
    return SimpleNamespace(model_runner=SimpleNamespace(model=model))


def padded_main(per_rank, cp):
    meta = InterleaveContextParallelMetadata(per_rank_actual_token=list(per_rank), total_seq_lens=sum(per_rank))
    with mock.patch("sglang.srt.layers.cp.padding.get_parallel", return_value=SimpleNamespace(attn_cp_size=cp)), \
            mock.patch("sglang.srt.layers.cp.base.is_zigzag", return_value=False):
        pad_logical_token_to_physical(meta)
    return meta


class TestEagerCpOutputHook(CustomTestCase):
    def _model(self, raw, hook, *, capture=True):
        return SimpleNamespace(
            prepare_cp_inputs=lambda *_a, **_k: (None, None, {}),
            model=mock.Mock(spec=[], return_value=raw),
            pp_group=SimpleNamespace(is_last_rank=True),
            capture_aux_hidden_states=capture,
            postprocess_cp_output=hook,
            logits_processor=mock.Mock(return_value="generic"),
            lm_head=object(),
        )

    def test_env_on_hook_receives_raw_output_before_generic_gather(self):
        raw, result = ((torch.zeros(2, 3), torch.zeros(2, 6)), torch.zeros(2, 9)), object()
        hook = mock.Mock(return_value=result)
        model, batch = self._model(raw, hook), make_batch()
        with (
            mock.patch.object(eager_runner, "_CP_DSPARK", True),
            mock.patch.object(eager_runner, "cp_shard_model_inputs", no_shard),
            mock.patch.object(eager_runner, "cp_gather_after_forward") as generic,
        ):
            actual = eager_runner.EagerRunner._execute_extend_cp(runner_for(model), batch, {})
        self.assertIs(actual, result)
        (got, fb), _ = hook.call_args
        self.assertIs(fb, batch)
        self.assertIs(got[0], raw[0])
        self.assertIs(got[1], raw[1])
        generic.assert_not_called()

    def test_env_off_keeps_the_shipped_gather(self):
        raw = ((torch.zeros(2, 3), torch.zeros(2, 6)), torch.zeros(2, 9))
        hook = mock.Mock(side_effect=AssertionError("env off must not reach the hook"))
        model, batch = self._model(raw, hook), make_batch()
        gathered = (torch.ones(4, 3), torch.ones(4, 6))
        with (
            mock.patch.object(eager_runner, "_CP_DSPARK", False),
            mock.patch.object(eager_runner, "cp_shard_model_inputs", no_shard),
            mock.patch.object(eager_runner, "cp_gather_after_forward",
                              side_effect=[gathered, torch.ones(4, 9)]) as generic,
            mock.patch.object(torch.cuda, "current_stream", return_value=None),
        ):
            out = eager_runner.EagerRunner._execute_extend_cp(runner_for(model), batch, {})
        self.assertEqual(out, "generic")
        hook.assert_not_called()
        self.assertEqual(generic.call_count, 2)  # (hidden, pre) and aux, with the main metadata

    def test_env_on_without_aux_keeps_the_shipped_gather(self):
        raw = (torch.zeros(2, 3), torch.zeros(2, 6))
        hook = mock.Mock(side_effect=AssertionError("no DSpark aux, no hook"))
        model, batch = self._model(raw, hook, capture=False), make_batch()
        batch.capture_hidden_mode = None
        with (
            mock.patch.object(eager_runner, "_CP_DSPARK", True),
            mock.patch.object(eager_runner, "cp_shard_model_inputs", no_shard),
            mock.patch.object(eager_runner, "cp_gather_after_forward",
                              return_value=torch.ones(4, 3)) as generic,
            mock.patch.object(torch.cuda, "current_stream", return_value=None),
            mock.patch.dict("os.environ", {"SGLANG_DSV41_HIP_PREFILL_CP": "1"}),
            mock.patch.object(eager_runner, "_CP_LAST_ROWS", False),
        ):
            eager_runner.EagerRunner._execute_extend_cp(runner_for(model), batch, {})
        hook.assert_not_called()
        generic.assert_called_once()

    def test_hook_none_requires_main_layout_rows(self):
        hook = mock.Mock(return_value=None)
        for rows, ok in ((24, True), (17, False)):
            raw = ((torch.zeros(rows, 3), torch.zeros(rows, 6)), torch.zeros(rows, 9))
            model, batch = self._model(raw, hook), make_batch()
            batch.attn_cp_metadata = padded_main([17] * 8, 8)  # 136 rows: logical 17, padded 24
            ctx = contextlib.nullcontext() if ok else self.assertRaisesRegex(RuntimeError, "another layout")
            with (
                self.subTest(rows=rows),
                mock.patch.object(eager_runner, "_CP_DSPARK", True),
                mock.patch.object(eager_runner, "cp_shard_model_inputs", no_shard),
                mock.patch.object(eager_runner, "cp_gather_after_forward",
                                  side_effect=[(torch.ones(136, 3), torch.ones(136, 6)), torch.ones(136, 9)]),
                mock.patch.object(torch.cuda, "current_stream", return_value=None),
                mock.patch.object(eager_runner, "get_parallel", return_value=SimpleNamespace(attn_cp_rank=7)),
                ctx,
            ):
                eager_runner.EagerRunner._execute_extend_cp(runner_for(model), batch, {})

    def test_middle_pp_stage_preserves_proxy_with_aux_capture(self):
        proxy = object()
        model = SimpleNamespace(
            prepare_cp_inputs=lambda *_a, **_k: (None, None, {}),
            model=mock.Mock(spec=[], return_value=(proxy, None)),
            pp_group=SimpleNamespace(is_last_rank=False),
            capture_aux_hidden_states=True,
            postprocess_cp_output=mock.Mock(side_effect=AssertionError("PP hook")),
        )
        with (
            mock.patch.object(eager_runner, "_CP_DSPARK", True),
            mock.patch.object(eager_runner, "cp_shard_model_inputs", no_shard),
        ):
            out = eager_runner.EagerRunner._execute_extend_cp(runner_for(model), make_batch(), {})
        self.assertIs(out[0], proxy)

    def test_nextn_cp_prefill_keeps_full_rows(self):
        """The NextN draft inherits the hook; it captures no aux, so the runner never calls it."""
        hidden, pre = (torch.arange(512 * n).view(512, n) for n in (3, 6))
        local = hidden[::4], pre[::4]

        def logits(input_ids, states, head, batch, aux, **kwargs):
            self.assertIsNone(aux)
            return SimpleNamespace(input_ids=input_ids, hidden_states=states,
                                   pre_hc_head=kwargs["hidden_states_before_norm"])

        with (
            get_context().override_server_args(tp_size=4, attn_cp_size=4, enable_prefill_cp=True,
                                               speculative_algorithm="EAGLE",
                                               enable_decoder_swa_bounded_replay=True),
            get_parallel().override(pp_group=SimpleNamespace(is_last_rank=True)),
            mock.patch.object(deepseek_v4_nextn, "DeepseekV4ModelNextN",
                              return_value=mock.Mock(spec=[], return_value=local)),
            mock.patch.object(deepseek_v4_nextn, "ParallelLMHead"),
            mock.patch.object(deepseek_v4_nextn, "LogitsProcessor", return_value=logits),
        ):
            model = deepseek_v4_nextn.DeepseekV4ForCausalLMNextN(SimpleNamespace(vocab_size=16, hidden_size=3))
            self.assertFalse(model.capture_aux_hidden_states)
            model.postprocess_cp_output = mock.Mock(side_effect=AssertionError("NextN must not reach the hook"))
            batch = make_batch()
            batch.positions = torch.arange(512)
            batch.capture_hidden_mode = None
            with (
                mock.patch.object(eager_runner, "_CP_DSPARK", True),
                mock.patch.object(eager_runner, "cp_shard_model_inputs", no_shard),
                mock.patch.object(eager_runner, "cp_gather_after_forward", return_value=(hidden, pre)),
                mock.patch.object(torch.cuda, "current_stream", return_value=None),
                mock.patch.dict("os.environ", {"SGLANG_DSV41_HIP_PREFILL_CP": "0"}),
            ):
                out = eager_runner.EagerRunner._execute_extend_cp(
                    runner_for(model), batch, {"input_embeds": torch.zeros(512, 3)})
        torch.testing.assert_close(out.hidden_states, hidden)
        torch.testing.assert_close(out.pre_hc_head, pre)


# ----------------------------------------------------------------------------- HIP tail CP layout simulation
class _Rank(InterleaveCPStrategy):
    """InterleaveCPStrategy as seen from one CP rank."""

    def __init__(self, cp, rank):
        super().__init__(cp)
        self._rank = rank

    @property
    def cp_rank(self):
        return self._rank


def batch_for(ext, prefix):
    positions = torch.cat([torch.arange(p, p + n) for n, p in zip(ext, prefix)])
    return SimpleNamespace(positions=positions, batch_size=len(ext))


def marker(rows, dim=DIM):
    """Row g carries g + 1 in every column (never 0, the pad value)."""
    return (rows.to(torch.float32) + 1).unsqueeze(1).expand(-1, dim).contiguous()


def all_gather_of(locals_by_dim, meta):
    """Fake CP all-gather: every rank's local rows padded the way _gather_interleaved_tensor pads them."""
    logical = meta.per_rank_logical_token or meta.per_rank_actual_token
    physical = max(meta.per_rank_actual_token)

    def fake(out, local):
        padded = []
        for r, t in enumerate(locals_by_dim[out.shape[1]]):
            n = physical if logical[r] == physical else logical[r]
            p = t.new_zeros((physical, *t.shape[1:]))
            p[: min(n, t.shape[0])] = t[: min(n, t.shape[0])]
            padded.append(p)
        out.copy_(torch.cat(padded))

    return fake


@contextlib.contextmanager
def gather_env(locals_by_dim, meta, strict=False):
    with (
        mock.patch.object(interleave, "attn_cp_all_gather_into_tensor", all_gather_of(locals_by_dim, meta)),
        mock.patch.object(interleave, "use_symmetric_memory", lambda *a, **k: contextlib.nullcontext()),
        mock.patch.object(interleave, "is_allocation_symmetric", return_value=False),
        mock.patch.object(interleave, "get_parallel", return_value=SimpleNamespace(attn_cp_group=None)),
        mock.patch.object(interleave, "_CPDS_STRICT", strict),
    ):
        yield


def build_layouts(ext, prefix, cp, whole=None):
    """Per-rank HIP tail layouts (host build, checked against the tensor build) + the global tail rows (A1)."""
    seq = [p + n for n, p in zip(ext, prefix)]
    fb = batch_for(ext, prefix)
    layouts = []
    with mock.patch.object(torch.Tensor, "pin_memory", lambda self: self):
        token_indices, tail_lens, _floor = late_layer_tail_layout(
            extend_lens_cpu=ext, seq_lens_cpu=seq, tail_len=TAIL, device=torch.device("cpu"), whole_extend=whole)
        for r in range(cp):
            par = SimpleNamespace(attn_cp_rank=r, attn_cp_size=cp)
            with (
                mock.patch.object(hip_backend, "get_parallel", return_value=par),
                mock.patch.object(dsv4_backend, "get_parallel", return_value=par),
            ):
                host = hip_backend._cp_tail_layout_host(fb, ext, tail_lens, torch.device("cpu"))
                ref = dsv4_backend.DeepseekV4AttnBackend._late_layer_tail_cp_layout(
                    None, fb, token_indices, torch.tensor(tail_lens, dtype=torch.int32))
            hm, rm = host["cp_metadata"], ref["cp_metadata"]
            assert host["pad_rows"] == ref["pad_rows"] and list(host["local_lens_cpu"]) == list(ref["local_lens_cpu"])
            assert list(hm.per_rank_logical_token) == list(rm.per_rank_logical_token)
            assert list(hm.per_rank_actual_token) == list(rm.per_rank_actual_token)
            assert torch.equal(hm.gather_index, rm.gather_index) and torch.equal(hm.local_index, rm.local_index)
            assert torch.equal(host["local_token_indices"], ref["local_token_indices"])
            assert torch.equal(host["local_positions"], ref["local_positions"])
            layouts.append(host)
    return token_indices, tail_lens, layouts


def main_metadata(ext, cp):
    meta = _Rank(cp, 0).build_metadata(num_tokens=sum(ext), seqs_len=None, extend_seqs_len=list(ext))
    with mock.patch("sglang.srt.layers.cp.padding.get_parallel", return_value=SimpleNamespace(attn_cp_size=cp)), \
            mock.patch("sglang.srt.layers.cp.base.is_zigzag", return_value=False):
        pad_logical_token_to_physical(meta)
    return meta


def body_tail_rows(ext, cp, layouts, dim=DIM):
    """What each rank's model body returns under DSpark: its main-shard rows picked by the tail (+ zero padding)."""
    total = sum(ext)
    main = main_metadata(ext, cp)
    physical = main.per_rank_actual_token[0]
    out = []
    for r, lay in enumerate(layouts):
        local_rows = torch.arange(r, total, cp)  # global rows of rank r's main shard
        shard = torch.zeros(physical, dim)
        shard[: local_rows.shape[0]] = marker(local_rows, dim)
        tail = shard[lay["local_token_indices"]]
        if lay["pad_rows"]:
            tail = torch.cat([tail, tail.new_zeros(lay["pad_rows"], dim)])
        out.append(tail)
    return out, main


def gather_with(meta, cp, locals_by_rank, strict=False):
    results = []
    dim = locals_by_rank[0].shape[1]
    for r in range(cp):
        with gather_env({dim: locals_by_rank}, meta, strict):
            results.append(
                _Rank(cp, r)._gather_interleaved_tensor(locals_by_rank[r], SimpleNamespace(attn_cp_metadata=meta)))
    return results


SCENARIOS = {
    "single_144": ([144], [0]),
    "single_129": ([129], [0]),
    "pair_7_129": ([7, 129], [0, 0]),
    "pair_15_129": ([15, 129], [0, 0]),
    "all_short": ([7, 100, 128], [0, 0, 0]),
    "radix_hit_reprefill_128": ([128 + 57, 128 + 3], [872, 4000]),
    "chunk_first_16384": ([16384], [0]),
    "chunk_second_after_16384": ([5000], [16384]),
    "mixed_long_short": ([1, 300, 2, 129, 1000, 64], [0, 0, 0, 0, 0, 0]),
}


class TestHipTailLayoutSimulation(CustomTestCase):
    def check(self, ext, prefix, cp, whole=None):
        token_indices, tail_lens, layouts = build_layouts(ext, prefix, cp, whole)
        # A1: the global indices are each request's last tail rows in request order
        starts = (torch.cumsum(torch.tensor(ext), 0) - torch.tensor(ext)).tolist()
        expect = torch.cat([torch.arange(s + n - t, s + n) for s, n, t in zip(starts, ext, tail_lens)])
        torch.testing.assert_close(token_indices, expect)
        locals_by_rank, main = body_tail_rows(ext, cp, layouts)
        tail_meta = layouts[0]["cp_metadata"]
        # the fixed path: gather with the tail's own layout (strict check on)
        for r, got in enumerate(gather_with(tail_meta, cp, locals_by_rank, strict=True)):
            torch.testing.assert_close(got, marker(token_indices), msg=f"rank {r}")
            self.assertTrue(bool((got != 0).all()), "a zero row reached the DSpark injection (#50039)")
        # logits read each request's last compact row = its last extend row
        last = torch.cumsum(torch.tensor(tail_lens), 0) - 1
        torch.testing.assert_close(marker(token_indices)[last], marker(torch.cumsum(torch.tensor(ext), 0) - 1))
        return token_indices, tail_lens, layouts, locals_by_rank, main

    def test_scenarios_cp4_cp8(self):
        for cp in (4, 8):
            for name, (ext, prefix) in SCENARIOS.items():
                with self.subTest(cp=cp, scenario=name):
                    self.check(ext, prefix, cp)

    def test_prompt_logprob_reader_tail_is_its_whole_extend(self):
        for cp in (4, 8):
            with self.subTest(cp=cp):
                _, tail_lens, *_ = self.check([300, 200], [0, 0], cp, whole=[True, False])
                self.assertEqual(tail_lens, [300, 128])

    def test_random_batches(self):
        rng = random.Random(33)
        for cp in (4, 8):
            for _ in range(40):
                bs = rng.randint(1, 8)
                ext = [rng.choice([rng.randint(1, 140), rng.randint(1, 700)]) for _ in range(bs)]
                if sum(ext) < cp:
                    ext[-1] += cp
                prefix = [rng.choice([0, rng.randint(1, 5000)]) for _ in range(bs)]
                with self.subTest(cp=cp, ext=ext):
                    self.check(ext, prefix, cp)

    def test_shipped_main_layout_gather_crashes_or_misplaces(self):
        """The bug being fixed: the compact rows gathered with the main layout."""
        cases = {(4, "single_144"): "raise", (8, "single_144"): "raise", (8, "single_129"): "raise",
                 (4, "single_129"): "raise", (8, "pair_7_129"): "misplace", (4, "pair_7_129"): "misplace",
                 (4, "pair_15_129"): "misplace"}
        for (cp, name), want in cases.items():
            ext, prefix = SCENARIOS[name]
            _, _, layouts = build_layouts(ext, prefix, cp)
            locals_by_rank, main = body_tail_rows(ext, cp, layouts)
            with self.subTest(cp=cp, scenario=name):
                if want == "raise":
                    with self.assertRaisesRegex(RuntimeError, "unexpected local token count"):
                        gather_with(main, cp, locals_by_rank)
                else:
                    got = gather_with(main, cp, locals_by_rank)[0]
                    full = marker(torch.arange(sum(ext)))
                    self.assertFalse(torch.equal(got, full))
                    last = sum(ext) - 1  # the long request's last row: its first output token
                    self.assertFalse(torch.equal(got[last], full[last]))

    def test_strict_tail_gather_rejects_other_layout_rows(self):
        ext, prefix, cp = [144], [0], 8
        _, _, layouts = build_layouts(ext, prefix, cp)
        tail_meta = layouts[0]["cp_metadata"]
        physical = max(tail_meta.per_rank_actual_token)
        wrong = [torch.ones(physical + 2, DIM) for _ in range(cp)]  # rows of another layout under the tail layout
        with self.assertRaisesRegex(RuntimeError, "another layout"):
            gather_with(tail_meta, cp, wrong, strict=True)
        gather_with(tail_meta, cp, wrong, strict=False)  # shipped behaviour: no error (truncates)

    def test_runner_full_row_check_catches_the_7_129_shape(self):
        ext, prefix, cp = [7, 129], [0, 0], 8
        _, _, layouts = build_layouts(ext, prefix, cp)
        locals_by_rank, main = body_tail_rows(ext, cp, layouts)
        batch = SimpleNamespace(attn_cp_metadata=main)
        with mock.patch.object(eager_runner, "get_parallel", return_value=SimpleNamespace(attn_cp_rank=7)):
            with self.assertRaisesRegex(RuntimeError, "another layout"):
                eager_runner._cpds_check_full_rows((locals_by_rank[7], None), batch)
            eager_runner._cpds_check_full_rows((torch.zeros(main.per_rank_actual_token[7], DIM), None), batch)

    def test_short_extend_below_cp_size_is_not_cp(self):
        for cp in (4, 8):
            fb = SimpleNamespace(forward_mode=ForwardMode.EXTEND, extend_seq_lens_cpu=[cp - 1])
            self.assertFalse(_Rank(cp, 0).can_apply(cp - 1, fb))


class TestHookEndToEndOnSimulatedRanks(CustomTestCase):
    """postprocess_cp_output on every simulated rank with the real interleave gather: logits rows, input ids and the
    DSpark injection indices follow the global tail order, identically on all ranks."""

    def test_rank_outputs(self):
        for cp in (4, 8):
            for name in ("single_144", "pair_7_129", "pair_15_129", "radix_hit_reprefill_128", "mixed_long_short"):
                ext, prefix = SCENARIOS[name]
                token_indices, tail_lens, layouts = build_layouts(ext, prefix, cp)
                hidden_locals, main = body_tail_rows(ext, cp, layouts, DIM)
                aux_locals, _ = body_tail_rows(ext, cp, layouts, 3 * DIM)
                tail_meta = layouts[0]["cp_metadata"]
                total = sum(ext)
                for r in range(cp):
                    lay = layouts[r]
                    tail = LateLayerTail(
                        token_indices=lay["local_token_indices"], positions=lay["local_positions"],
                        extend_seq_lens=torch.tensor(tail_lens), extend_seq_lens_cpu=tail_lens,
                        swa_out_cache_loc=torch.arange(token_indices.shape[0]), pad_rows=lay["pad_rows"],
                        cp_metadata=lay["cp_metadata"], local_lens_cpu=lay["local_lens_cpu"],
                        global_token_indices=token_indices)
                    model = make_model()
                    batch = SimpleNamespace(input_ids=torch.arange(1000, 1000 + total), forward_mode=ForwardMode.EXTEND,
                                            attn_cp_metadata=main, return_logprob=False,
                                            extend_seq_lens_cpu=ext, extend_logprob_start_lens_cpu=ext)
                    rank = _Rank(cp, r)
                    with (
                        self.subTest(cp=cp, scenario=name, rank=r),
                        mock.patch.object(deepseek_v4, "get_attn_backend", return_value=backend_with(tail)),
                        mock.patch.object(deepseek_v4, "cp_gather_after_forward",
                                          side_effect=lambda x, fb, s, rank=rank: rank._gather_interleaved_tensor(x, fb)),
                        mock.patch.object(deepseek_v4.LogitsMetadata, "from_forward_batch",
                                          side_effect=lambda fb: SimpleNamespace()),
                        mock.patch.object(torch.cuda, "current_stream", return_value=None),
                        gather_env({DIM: hidden_locals, 3 * DIM: aux_locals}, tail_meta, strict=True),
                    ):
                        out = model.postprocess_cp_output(((hidden_locals[r], None), aux_locals[r]), batch)
                    args, kwargs = model.logits_processor.call_args
                    torch.testing.assert_close(args[0], batch.input_ids[token_indices])
                    torch.testing.assert_close(args[1], marker(token_indices))
                    torch.testing.assert_close(args[4], marker(token_indices, 3 * DIM))
                    self.assertEqual(args[3].extend_seq_lens_cpu, tail_lens)
                    self.assertIsNone(kwargs["hidden_states_before_norm"])
                    torch.testing.assert_close(out.hidden_states_token_indices, token_indices)
                    self.assertIs(batch.attn_cp_metadata, main)


if __name__ == "__main__":
    unittest.main()
