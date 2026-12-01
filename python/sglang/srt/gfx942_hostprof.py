"""Env-gated host timeline of extend (prefill) batches: SGLANG_GFX942_HOSTPROF=1 (imported by eager_runner.py).

On the first extend forward the scheduler, model-runner, CP, attention-metadata, model, layer, logits and result
methods get perf_counter marks; a few also record a GPU event. After each extend batch every rank appends one line to
$SGLANG_GFX942_HOSTPROF_DIR/rank<r>.log (default /tmp/hostprof):
  T=<tokens> pre <mark>=<ms> ... host <mark>=<ms> ... | gpu <mark>=<ms> ... | gc <gen>:<ms>@<ms> ...
host and pre times are ms from Scheduler.run_batch entry (pre = before it), gpu times are ms from an event recorded
there, gc lists collector pauses over 0.1 ms. A mark costs ~1 us, an event ~5 us.
"""
import gc
import os
import sys
import time

import torch

_DIR = os.environ.get("SGLANG_GFX942_HOSTPROF_DIR", "/tmp/hostprof")
_GPU_LAYERS = {0, 1, 2, 3, 19, 20, 21, 39}
_state = {"on": False, "installed": False, "t0": 0.0, "tokens": 0, "file": None}
_pre = {}
_marks = []
_events = []
_gcs = []
_gc_start = [0.0]


def _mark(name, gpu=False):
    _marks.append((name, time.perf_counter()))
    if gpu:
        e = torch.cuda.Event(enable_timing=True)
        e.record()
        _events.append((name, e))


def _wrap(owner, attr, name, gpu_in=False, gpu_out=False):
    orig = getattr(owner, attr, None)
    if orig is None or getattr(orig, "_hostprof", False):
        return

    def wrapper(*args, **kwargs):
        if not _state["on"]:
            return orig(*args, **kwargs)
        _mark(name + ">", gpu_in)
        try:
            return orig(*args, **kwargs)
        finally:
            _mark(name + "<", gpu_out)

    wrapper._hostprof = True
    setattr(owner, attr, wrapper)


def _wrap_pre(owner, attr, name, when=lambda r: True):
    orig = getattr(owner, attr, None)
    if orig is None or getattr(orig, "_hostprof", False):
        return

    def wrapper(*args, **kwargs):
        t = time.perf_counter()
        r = orig(*args, **kwargs)
        if not _state["on"] and when(r):
            _pre[name + ">"] = t
            _pre[name + "<"] = time.perf_counter()
        return r

    wrapper._hostprof = True
    setattr(owner, attr, wrapper)


def _wrap_layer(owner, attr):
    orig = getattr(owner, attr, None)
    if orig is None or getattr(orig, "_hostprof", False):
        return

    def wrapper(self, *args, **kwargs):
        if _state["on"]:
            lid = getattr(self, "layer_id", -1)
            _mark(f"L{lid}", lid in _GPU_LAYERS)
        return orig(self, *args, **kwargs)

    wrapper._hostprof = True
    setattr(owner, attr, wrapper)


def _is_extend(batch):
    fm = getattr(batch, "forward_mode", None)
    return fm is not None and fm.is_extend() and not fm.is_decode()


def _flush():
    t0 = _state["t0"]
    if _events:
        _events[-1][1].synchronize()
        ev0 = _events[0][1]
        gpu = " ".join(f"{n}={ev0.elapsed_time(e):.3f}" for n, e in _events[1:])
    else:
        gpu = ""
    pre = " ".join(f"{n}={(t - t0) * 1e3:.3f}" for n, t in sorted(_pre.items(), key=lambda kv: kv[1]))
    host = " ".join(f"{n}={(t - t0) * 1e3:.3f}" for n, t in _marks)
    gcs = " ".join(f"{g}:{d * 1e3:.2f}@{(s - t0) * 1e3:.1f}" for g, s, d in _gcs)
    if _state["file"] is None:
        os.makedirs(_DIR, exist_ok=True)
        rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else os.getpid()
        _state["file"] = open(f"{_DIR}/rank{rank}.log", "a", buffering=1)
    _state["file"].write(f"T={_state['tokens']} pre {pre} host {host} | gpu {gpu} | gc {gcs}\n")


def _run_batch(orig):
    def run_batch(self, batch, *args, **kwargs):
        ext = _is_extend(batch)
        if ext:
            _marks.clear()
            _events.clear()
            _gcs.clear()
            _state["on"] = True
            _state["t0"] = time.perf_counter()
            _state["tokens"] = int(getattr(batch, "extend_num_tokens", 0) or 0)
            _mark("run_batch>", True)
        try:
            return orig(self, batch, *args, **kwargs)
        finally:
            if ext:
                _mark("run_batch<")

    run_batch._hostprof = True
    return run_batch


def _process_batch_result(orig):
    def process_batch_result(self, batch, result, *args, **kwargs):
        on = _state["on"] and _is_extend(batch)
        if on:
            _mark("pbr>")
        try:
            return orig(self, batch, result, *args, **kwargs)
        finally:
            if on:
                _mark("pbr<")
                _flush()
                _state["on"] = False
                _pre.clear()

    process_batch_result._hostprof = True
    return process_batch_result


def _gc_callback(phase, info):
    if phase == "start":
        _gc_start[0] = time.perf_counter()
    elif _state["on"]:
        d = time.perf_counter() - _gc_start[0]
        if d > 1e-4:
            _gcs.append((info.get("generation"), _gc_start[0], d))


def _scheduler(S):
    if not getattr(S.run_batch, "_hostprof", False):
        S.run_batch = _run_batch(S.run_batch)
    if not getattr(S.process_batch_result, "_hostprof", False):
        S.process_batch_result = _process_batch_result(S.process_batch_result)
    _wrap_pre(S, "handle_generate_request", "req")
    _wrap_pre(S, "recv_requests", "recv", when=lambda r: bool(r))
    _wrap_pre(S, "get_next_batch_to_run", "next_batch", when=lambda r: r is not None and _is_extend(r))
    _wrap(S, "publish_load_snapshot", "loadsnap")


# (module, owner attribute or "" for the module itself, method, mark name, gpu_in, gpu_out)
_SITES = [
    ("sglang.srt.model_executor.model_runner", "ModelRunner", "forward", "mr_forward", False, False),
    ("sglang.srt.model_executor.model_runner", "ModelRunner", "sample", "sample", False, True),
    ("sglang.srt.model_executor.runner.eager_runner", "EagerRunner", "_execute_extend", "exec_extend", False, False),
    ("sglang.srt.model_executor.runner.eager_runner", "EagerRunner", "load_batch", "load_batch", False, False),
    ("sglang.srt.model_executor.runner.eager_runner", "EagerRunner", "_execute_extend_cp", "exec_cp", False, False),
    ("sglang.srt.model_executor.runner.eager_runner", "", "prepare_cp_forward", "prep_cp", False, False),
    ("sglang.srt.model_executor.runner.eager_runner", "", "cp_gather_after_forward", "cp_gather", False, True),
    ("sglang.srt.model_executor.runner.eager_runner", "", "maybe_publish_prefill_shared_read_done", "pub_read_done",
     False, False),
    ("sglang.srt.layers.attention.deepseek_v4_backend_hip_radix", "DeepseekV4HipRadixBackend",
     "init_forward_metadata", "init_meta", False, True),
    ("sglang.srt.layers.attention.deepseek_v4_backend_hip_radix", "DeepseekV4HipRadixBackend",
     "init_forward_metadata_prefill", "meta_prefill", False, False),
    ("sglang.srt.layers.attention.deepseek_v4_backend_hip_radix", "DeepseekV4HipRadixBackend",
     "_build_late_layer_tail_metadata", "tail_meta", False, False),
    ("sglang.srt.layers.attention.deepseek_v4_backend_hip_radix", "DeepseekV4HipRadixBackend",
     "_late_layer_tail_cp_layout", "tail_cp_layout", False, False),
    ("sglang.srt.layers.attention.deepseek_v4_backend_hip_radix", "DeepseekV4HipRadixBackend",
     "write_tail_source_kv", "tail_src_kv", False, False),
    ("sglang.srt.layers.attention.deepseek_v4_backend_hip_radix", "DeepseekV4HipRadixBackend",
     "enter_late_layer_tail", "enter_tail", False, False),
    ("sglang.srt.layers.attention.deepseek_v4_backend_hip_radix", "DeepseekV4HipRadixBackend",
     "resolve_prefill_shared_read_ends", "read_ends", False, False),
    ("sglang.srt.layers.vocab_parallel_embedding", "VocabParallelEmbedding", "forward", "embed", False, True),
    ("sglang.srt.models.deepseek_v4", "DeepseekV4Model", "_forward_impl", "model", True, True),
    ("sglang.srt.layers.logits_processor", "LogitsProcessor", "forward", "logits", False, True),
    ("sglang.srt.managers.scheduler_components.batch_result_processor", "SchedulerBatchResultProcessor",
     "process_batch_result_prefill", "pbr_prefill", False, False),
    ("sglang.srt.managers.scheduler_components.batch_result_processor", "", "release_kv_cache", "release_kv",
     False, False),
    ("sglang.srt.managers.scheduler_components.output_streamer", "SchedulerOutputStreamer", "stream_output",
     "stream_out", False, False),
]


def install():
    if _state["installed"]:
        return
    _state["installed"] = True
    failed = []
    m = sys.modules
    try:
        _scheduler(m["sglang.srt.managers.scheduler"].Scheduler)
    except Exception as e:  # a missing site only loses its marks
        failed.append(f"Scheduler: {e!r}")
    for mod, owner, attr, name, gpu_in, gpu_out in _SITES:
        try:
            obj = m[mod] if not owner else getattr(m[mod], owner)
            _wrap(obj, attr, name, gpu_in, gpu_out)
        except Exception as e:
            failed.append(f"{mod}.{owner}.{attr}: {e!r}")
    try:
        _wrap_layer(m["sglang.srt.models.deepseek_v4_platform_stage"].NonCudaDecoderMixin, "forward_hc_pre_from_prev")
    except Exception as e:
        failed.append(f"layers: {e!r}")
    gc.callbacks.append(_gc_callback)
    print(f"[gfx942 hostprof] installed; failed: {failed}", flush=True)


def _bootstrap():
    er = sys.modules["sglang.srt.model_executor.runner.eager_runner"]
    orig = er.EagerRunner._execute_extend

    def first_execute_extend(self, *args, **kwargs):
        er.EagerRunner._execute_extend = orig
        install()
        return orig(self, *args, **kwargs)

    er.EagerRunner._execute_extend = first_execute_extend


_bootstrap()
