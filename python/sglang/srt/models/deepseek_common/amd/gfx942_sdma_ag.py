"""[cp4] CU-free all-gather of the CP MoE operands on the SDMA engines (installed by patch_cp4.py as
sglang/srt/models/deepseek_common/amd/gfx942_sdma_ag.py; used by gfx942_cp4_moe.py under
SGLANG_DSV41_HIP_PREFILL_CP_MOE_SDMA_AG=1).

SESSION CP-4 microbench (sdma_bench.cpp, MI308X): a GPU-to-GPU hipMemcpyAsync with hipMemcpyDeviceToDeviceNoCU runs on
an SDMA engine (one per HIP stream; ~45 GB/s per peer, ~130 GB/s to three peers at once) and finishes while a spinner
holds every wave slot of both GPUs; a 4-byte NoCU copy does too (it is the flag). hipStreamWriteValue32 and small
hipMemcpyPeerAsync copies are blit kernels (they need a CU: not used). hipStreamWaitValue32 is a polling kernel: it is
only issued on the compute stream, in program order, and only waits for SDMA writes.

Per call (every CP rank calls in the same order; seq = call number, parity seq & 1 picks one of two buffer sets):
  push_rows(q)     the local fp8 rows go into this rank's slot of its own buffer (a device copy on the compute
                   stream), an event is recorded and one side stream per peer copies the slot into that peer's
                   buffer (NoCU) as soon as the event fires: the copies run under the router / top-k that follow
  push_meta(meta)  the same for the packed top-k rows, then a 4-byte NoCU copy of seq into the peer's flag[rank]
  wait()           hipStreamWaitValue32(flag[peer] >= seq) on the compute stream for every peer; the gathered
                   [cp * n, H] fp8 rows and [cp * n, 16] fp32 meta are views of this rank's buffers.
Host cost: ~9 us per HIP call (2 event waits + 3 copies per peer + 1 wait per peer: ~370 us per all-gather at CP8).
  SGLANG_DSV41_HIP_PREFILL_CP_MOE_SDMA_AG_ONEPUSH=1  rows and meta leave together after the router (one event wait per
      peer instead of two; the rows no longer travel under the router)
  SGLANG_DSV41_HIP_PREFILL_CP_MOE_SDMA_AG_NATIVE=1   each push / wait is one call into gfx942_sdma_push.so (built by
      patch_cp4.py with hipcc; the Python loop is used when it is missing)
  SGLANG_DSV41_HIP_PREFILL_CP_MOE_SDMA_AG_THREAD=1   DO NOT ENABLE: the pushes are issued by a Python helper thread
      (FIFO). It needs the GIL; a forward thread that blocks in a GPU sync while holding the GIL, with this rank's
      pushes still queued, deadlocks every rank (the 8-GPU microbench hung in this mode). A native (C++) thread would
      be needed. (Slot reuse itself would be safe: each layer's reduce-scatter completes only after every rank's
      pushes of that layer landed.)
Buffers: two sets for SGLANG_DSV41_HIP_PREFILL_CP_MOE_SDMA_AG_MAX_TOKENS gathered rows (default 16448), IPC-shared over
the TP CPU group and checked once (every rank reads a stamp of every peer back over SDMA); larger calls, calls with fewer
than SGLANG_DSV41_HIP_PREFILL_CP_MOE_SDMA_AG_MIN_ROWS local rows (default 0), or any setup failure (decided together by
all ranks), use the collective path.
Deadlock: side streams carry only event waits and SDMA copies; the polling kernels (hipStreamWaitValue32, RCCL,
custom AR) all sit on the compute stream in program order, and each flag wait depends only on SDMA copies of data
every rank produced earlier in its own program order, so no wait can starve a co-residency kernel into a cycle
(SESSION CP-3's hangs needed a spinning collective kernel on a side stream next to such a kernel).
"""

import ctypes
import logging
import os

import torch

logger = logging.getLogger(__name__)

MAX_TOKENS = int(os.environ.get("SGLANG_DSV41_HIP_PREFILL_CP_MOE_SDMA_AG_MAX_TOKENS", "16448"))
# local rows below this keep the collective (the SDMA path issues ~3 HIP calls per peer per layer on the host)
MIN_ROWS = int(os.environ.get("SGLANG_DSV41_HIP_PREFILL_CP_MOE_SDMA_AG_MIN_ROWS", "0"))
ONEPUSH = os.environ.get("SGLANG_DSV41_HIP_PREFILL_CP_MOE_SDMA_AG_ONEPUSH", "0").lower() in ("1", "true")
NATIVE = os.environ.get("SGLANG_DSV41_HIP_PREFILL_CP_MOE_SDMA_AG_NATIVE", "0").lower() in ("1", "true")
THREAD = os.environ.get("SGLANG_DSV41_HIP_PREFILL_CP_MOE_SDMA_AG_THREAD", "0").lower() in ("1", "true")
_META = 16
_FLAG_STRIDE = 16  # int32 words between two flags (64 bytes)
_RING = 64  # seq values kept on the device as flag-copy sources
_NOCU = 1024  # hipMemcpyDeviceToDeviceNoCU
_WAIT_GTE = 0  # hipStreamWaitValueGte
_U64 = ctypes.c_uint64


class _IpcHandle(ctypes.Structure):
    _fields_ = [("reserved", ctypes.c_char * 64)]


def _libhip():
    path = None
    with open("/proc/self/maps") as f:
        for line in f:
            if "libamdhip64.so" in line:
                path = line.split()[-1]
                break
    lib = ctypes.CDLL(path or "libamdhip64.so")
    lib.hipMemcpyAsync.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_void_p]
    lib.hipStreamWaitValue32.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint,
                                         ctypes.c_uint32]
    lib.hipIpcGetMemHandle.argtypes = [ctypes.POINTER(_IpcHandle), ctypes.c_void_p]
    lib.hipIpcOpenMemHandle.argtypes = [ctypes.POINTER(ctypes.c_void_p), _IpcHandle, ctypes.c_uint]
    lib.hipGetErrorString.restype = ctypes.c_char_p
    lib.hipGetErrorString.argtypes = [ctypes.c_int]
    return lib


def _libpush():
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "gfx942_sdma_push.so")
    if not os.path.exists(path):
        logger.warning("[cp4] %s missing: SDMA pushes from Python", path)
        return None
    lib = ctypes.CDLL(path)
    P = ctypes.POINTER(_U64)
    lib.sdma_push.argtypes = [ctypes.c_int, P, P, _U64, ctypes.c_int, P, P, _U64, _U64, _U64]
    lib.sdma_wait.argtypes = [ctypes.c_int, _U64, P, ctypes.c_uint]
    return lib


class _Ring:
    """One rank's buffers and its mappings of the peers' buffers."""

    def __init__(self, cp, rank, hidden, device):
        self.cp, self.rank, self.hidden, self.device = cp, rank, hidden, device
        self.hip = _libhip()
        self.push_lib = _libpush() if NATIVE else None
        self.q_bytes = MAX_TOKENS * hidden
        self.m_bytes = MAX_TOKENS * _META * 4
        self.set_bytes = (self.q_bytes + self.m_bytes + 4095) // 4096 * 4096
        self.flag_off = 2 * self.set_bytes
        self.total = self.flag_off + 4096
        self.buf = torch.zeros(self.total, dtype=torch.uint8, device=device)
        self.base = self.buf.data_ptr()
        self.vals = torch.zeros(_RING, dtype=torch.int32, device=device)
        self.flags = self.buf[self.flag_off :].view(torch.int32)
        self.peer = [0] * cp
        self.side = [None] * cp
        self.events = []
        self.seq = 0
        self.worker = None

    def _ck(self, rc, what):
        if rc != 0:
            raise RuntimeError(f"[cp4] {what}: {self.hip.hipGetErrorString(rc).decode()}")

    def setup(self, group):
        import torch.distributed as dist

        cg = group.cpu_group

        def agree(err, what):
            errs = [None] * self.cp
            dist.all_gather_object(errs, err, group=cg)
            bad = [f"rank {i}: {e}" for i, e in enumerate(errs) if e]
            if bad:
                raise RuntimeError(f"[cp4] SDMA all-gather {what} failed: " + "; ".join(bad))

        err, mine = None, None
        try:
            h = _IpcHandle()
            self._ck(self.hip.hipIpcGetMemHandle(ctypes.byref(h), ctypes.c_void_p(self.base)), "hipIpcGetMemHandle")
            mine = ctypes.string_at(ctypes.addressof(h), ctypes.sizeof(h))  # all 64 bytes (a c_char field stops at NUL)
        except Exception as e:  # noqa: BLE001
            err = str(e)
        handles = [None] * self.cp
        dist.all_gather_object(handles, mine, group=cg)
        if err is None:
            try:
                for j in range(self.cp):
                    if j == self.rank:
                        self.peer[j] = self.base
                        continue
                    if handles[j] is None or len(handles[j]) != ctypes.sizeof(_IpcHandle):
                        raise RuntimeError(f"no handle from rank {j}")
                    hj = _IpcHandle.from_buffer_copy(handles[j])
                    p = ctypes.c_void_p()
                    self._ck(self.hip.hipIpcOpenMemHandle(ctypes.byref(p), hj, 1), "hipIpcOpenMemHandle")
                    self.peer[j] = p.value
                    self.side[j] = torch.cuda.Stream(device=self.device)
            except Exception as e:  # noqa: BLE001
                err = str(e)
        agree(err, "IPC setup")
        # check: every rank stamps flag word 0 with 1000 + rank, reads every peer's stamp back over SDMA into its
        # own scratch words and compares
        scratch = _FLAG_STRIDE * self.cp
        self.flags.zero_()
        self.flags[0].fill_(1000 + self.rank)
        torch.cuda.current_stream().synchronize()
        dist.barrier(group=cg)
        main = torch.cuda.current_stream()
        err = None
        try:
            for j in range(self.cp):
                if j != self.rank:
                    self._ck(self.hip.hipMemcpyAsync(
                        ctypes.c_void_p(self.base + self.flag_off + 4 * (scratch + j)),
                        ctypes.c_void_p(self.peer[j] + self.flag_off), 4, _NOCU, ctypes.c_void_p(main.cuda_stream)),
                        "check copy")
            main.synchronize()
            got = self.flags[scratch : scratch + self.cp].tolist()
            bad = [j for j in range(self.cp) if j != self.rank and got[j] != 1000 + j]
            if bad:
                err = f"peers {bad} read back {got}"
        except Exception as e:  # noqa: BLE001
            err = str(e)
        dist.barrier(group=cg)
        self.flags.zero_()
        torch.cuda.current_stream().synchronize()
        agree(err, "read-back check")
        # argument arrays of the native helper: 0 marks this rank
        self.peers_arr = (_U64 * self.cp)(*[0 if j == self.rank else self.peer[j] for j in range(self.cp)])
        self.streams_arr = (_U64 * self.cp)(*[0 if s is None else s.cuda_stream for s in self.side])
        self.waits_arr = (_U64 * self.cp)(*[0 if j == self.rank else self.base + self.flag_off + 4 * _FLAG_STRIDE * j
                                            for j in range(self.cp)])
        if THREAD:
            import queue
            import threading

            self.worker = queue.SimpleQueue()
            threading.Thread(target=self._thread_main, name="cp4-sdma-push", daemon=True).start()
        logger.warning("[cp4] SDMA all-gather ready: cp %d, %d MB per rank, up to %d gathered rows, one push %s, "
                       "native helper %s, push thread %s", self.cp, self.total >> 20, MAX_TOKENS, ONEPUSH,
                       self.push_lib is not None, THREAD)

    def _views(self, par, rows):
        o = par * self.set_bytes
        q = self.buf[o : o + rows * self.hidden].view(rows, self.hidden)
        m = self.buf[o + self.q_bytes : o + self.q_bytes + rows * _META * 4].view(torch.float32).view(rows, _META)
        return q, m

    def _record(self):
        ev = torch.cuda.current_stream().record_event()
        self.events.append(ev)
        del self.events[:-64]  # alive until the (possibly queued) side-stream waits on it are issued
        return ev

    def _push(self, ev, regions, flag):
        """Every peer's side stream waits for ev, then copies the (offset, bytes) regions to the same offsets of the
        peer's buffer, then (flag) seq into the peer's flag[rank]. With THREAD the calls are made by a helper thread
        (FIFO, so every side stream still sees the pushes in program order)."""
        flag_off = self.flag_off + 4 * _FLAG_STRIDE * self.rank
        flag_src = self.vals.data_ptr() + 4 * (self.seq % _RING) if flag else 0
        if self.worker is not None:
            self.worker.put((ev, regions, flag, flag_off, flag_src))
            return
        self._issue(ev, regions, flag, flag_off, flag_src)

    def _thread_main(self):
        torch.cuda.set_device(self.device)
        while True:
            item = self.worker.get()
            try:
                self._issue(*item)
            except Exception as e:  # noqa: BLE001 - surfaces on the compute stream as a missing flag; log it loudly
                logger.error("[cp4] SDMA push thread: %s", e)

    def _issue(self, ev, regions, flag, flag_off, flag_src):
        if self.push_lib is not None:
            k = len(regions)
            offs = (_U64 * k)(*[o for o, _ in regions])
            sizes = (_U64 * k)(*[b for _, b in regions])
            self._ck(self.push_lib.sdma_push(self.cp, self.peers_arr, self.streams_arr, self.base, k, offs, sizes,
                                             ev.cuda_event, flag_off, flag_src), "sdma_push")
            return
        for j in range(self.cp):
            if j == self.rank:
                continue
            s = self.side[j]
            s.wait_event(ev)
            st = ctypes.c_void_p(s.cuda_stream)
            for off, nbytes in regions:
                self._ck(self.hip.hipMemcpyAsync(ctypes.c_void_p(self.peer[j] + off),
                                                 ctypes.c_void_p(self.base + off), nbytes, _NOCU, st), "SDMA copy")
            if flag:
                self._ck(self.hip.hipMemcpyAsync(ctypes.c_void_p(self.peer[j] + flag_off), ctypes.c_void_p(flag_src),
                                                 4, _NOCU, st), "SDMA flag copy")

    def begin(self, n):
        self.seq += 1
        self.n = n
        self.par = self.seq & 1
        self.qg, self.mg = self._views(self.par, self.cp * n)

    def _rows_region(self):
        return (self.par * self.set_bytes + self.rank * self.n * self.hidden, self.n * self.hidden)

    def _meta_region(self):
        return (self.par * self.set_bytes + self.q_bytes + self.rank * self.n * _META * 4, self.n * _META * 4)

    def push_rows(self, q):
        n, r = self.n, self.rank
        self.qg[r * n : (r + 1) * n].copy_(q.contiguous().view(torch.uint8))
        if not ONEPUSH:
            self._push(self._record(), [self._rows_region()], False)

    def push_meta(self, meta):
        n, r = self.n, self.rank
        self.mg[r * n : (r + 1) * n].copy_(meta)
        self.vals[self.seq % _RING].fill_(self.seq & 0x7FFFFFFF)
        regions = [self._rows_region(), self._meta_region()] if ONEPUSH else [self._meta_region()]
        self._push(self._record(), regions, True)

    def wait(self):
        st = torch.cuda.current_stream().cuda_stream
        if self.push_lib is not None:
            self._ck(self.push_lib.sdma_wait(self.cp, st, self.waits_arr, self.seq & 0x7FFFFFFF), "sdma_wait")
            return
        for j in range(self.cp):
            if j != self.rank:
                self._ck(self.hip.hipStreamWaitValue32(
                    ctypes.c_void_p(st), ctypes.c_void_p(self.base + self.flag_off + 4 * _FLAG_STRIDE * j),
                    self.seq & 0x7FFFFFFF, _WAIT_GTE, 0xFFFFFFFF), "hipStreamWaitValue32")


_rings = {}
_failed = set()


def get(cp, hidden, device):
    """This rank's ring for (cp, hidden), set up on first use (collective over the TP CPU group), or None."""
    key = (cp, hidden, device.index)
    if key in _failed:
        return None
    r = _rings.get(key)
    if r is None:
        from sglang.srt.runtime_context import get_parallel

        p = get_parallel()
        try:
            r = _Ring(cp, p.attn_cp_rank, hidden, device)
            r.setup(p.tp_group)
        except Exception as e:  # noqa: BLE001 - agreed by every rank: all of them take the collective path
            logger.error("[cp4] SDMA all-gather unavailable, using the collective: %s", e)
            _failed.add(key)
            return None
        _rings[key] = r
    return r


def fits(n, cp):
    return MIN_ROWS <= n and cp * n <= MAX_TOKENS
