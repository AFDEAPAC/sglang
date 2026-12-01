"""Launch the inference server."""

import asyncio
import os
import sys
import warnings

from sglang.srt.arg_groups.overrides import resolving_view
from sglang.srt.plugins import load_plugins
from sglang.srt.server_args import prepare_server_args
from sglang.srt.utils import kill_process_tree
from sglang.srt.utils.common import suppress_noisy_warnings

suppress_noisy_warnings()


def _gfx942_apply_uclamp_min():
    value = os.environ.get("SGLANG_GFX942_UCLAMP_MIN", "")
    if not value:
        return
    import ctypes

    class _SchedAttr(ctypes.Structure):
        _fields_ = [
            ("size", ctypes.c_uint32),
            ("sched_policy", ctypes.c_uint32),
            ("sched_flags", ctypes.c_uint64),
            ("sched_nice", ctypes.c_int32),
            ("sched_priority", ctypes.c_uint32),
            ("sched_runtime", ctypes.c_uint64),
            ("sched_deadline", ctypes.c_uint64),
            ("sched_period", ctypes.c_uint64),
            ("sched_util_min", ctypes.c_uint32),
            ("sched_util_max", ctypes.c_uint32),
        ]

    # SCHED_FLAG_KEEP_POLICY | SCHED_FLAG_KEEP_PARAMS | SCHED_FLAG_UTIL_CLAMP_MIN; x86_64 __NR_sched_setattr
    attr = _SchedAttr(size=ctypes.sizeof(_SchedAttr), sched_flags=0x08 | 0x10 | 0x20, sched_util_min=int(value))
    libc = ctypes.CDLL(None, use_errno=True)
    applied, failed = 0, []
    for tid in os.listdir("/proc/self/task"):
        if libc.syscall(314, int(tid), ctypes.byref(attr), 0) == 0:
            applied += 1
        else:
            failed.append((tid, os.strerror(ctypes.get_errno())))
    print(
        f"[gfx942] SGLANG_GFX942_UCLAMP_MIN={value}: applied to {applied} thread(s), failed {failed}",
        file=sys.stderr,
        flush=True,
    )



def run_server(server_args):
    """Run the server based on the gRPC flags and server_args.encoder_only."""
    # smg-grpc-servicer reads the raw `server_args.tokenizer_path`, which
    # resolution defaults into the stash but never writes back. Seed it here,
    # before resolve_once() seals the record.
    if (
        server_args.smg_grpc_mode or server_args.grpc_mode
    ) and server_args.tokenizer_path is None:
        server_args.tokenizer_path = server_args.model_path

    # The flags dispatched on below are decided by resolution (`--grpc-mode`
    # folds into `smg_grpc_mode`), and `prepare_server_args` returns raw input.
    server_args.resolve_once()
    cfg = resolving_view(server_args)

    if cfg.encoder_only:
        # For encoder disaggregation
        if cfg.smg_grpc_mode or cfg.grpc_mode:
            from sglang.srt.disaggregation.encoder.grpc_server import (
                serve_grpc_encoder,
            )

            asyncio.run(serve_grpc_encoder(server_args))
        else:
            from sglang.srt.disaggregation.encoder.http_server import launch_server

            launch_server(server_args)
    elif cfg.smg_grpc_mode:
        # Legacy SMG gRPC server (--smg-grpc-mode, or the deprecated --grpc-mode
        # which __post_init__ folds into smg_grpc_mode). The native Rust gRPC
        # server is a separate path, enabled by --grpc-port, that starts
        # alongside the default HTTP server below.
        from sglang.srt.entrypoints.grpc_server import serve_grpc

        asyncio.run(serve_grpc(server_args))
    elif cfg.use_ray:
        # Ray mode: HTTP mode with Ray backend.
        try:
            from sglang.srt.ray.http_server import launch_server
        except ImportError:
            raise ImportError(
                "Ray is required for --use-ray mode. "
                "Install it with: pip install 'sglang[ray]'"
            )

        launch_server(server_args)
    else:
        # Default mode: HTTP mode.
        from sglang.srt.entrypoints.http_server import launch_server

        launch_server(server_args)


if __name__ == "__main__":
    _gfx942_apply_uclamp_min()
    warnings.warn(
        "'python -m sglang.launch_server' is still supported, but "
        "'sglang serve' is the recommended entrypoint.\n"
        "  Example: sglang serve --model-path <model> [options]",
        UserWarning,
        stacklevel=1,
    )

    load_plugins()

    server_args = prepare_server_args(sys.argv[1:])

    try:
        run_server(server_args)
    finally:
        kill_process_tree(os.getpid(), include_parent=False)
