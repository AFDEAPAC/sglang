// [cp4] One host call per SDMA all-gather step for gfx942_sdma_ag.py (built by patch_cp4.py with hipcc into
// srt/models/deepseek_common/amd/gfx942_sdma_push.so; used under SGLANG_DSV41_HIP_PREFILL_CP_MOE_SDMA_AG_NATIVE=1).
// sdma_push: for every peer (peers[j] != 0) its side stream waits for the event, then copies the n_reg regions
//   [base + off[k], + bytes[k]) to the same offsets of the peer's buffer and, with flag_src != 0, 4 bytes from flag_src
//   to the peer's flag_off, all as hipMemcpyDeviceToDeviceNoCU (SDMA, no compute unit).
// sdma_wait: hipStreamWaitValue32(flag >= value) on the given stream for every non-zero flag address.
#include <hip/hip_runtime.h>

typedef unsigned long long u64;

extern "C" int sdma_push(int n, const u64* peers, const u64* streams, u64 base, int n_reg, const u64* off, const u64* bytes,
                         u64 event, u64 flag_off, u64 flag_src) {
  for (int j = 0; j < n; ++j) {
    if (!peers[j]) continue;
    hipStream_t s = (hipStream_t)streams[j];
    hipError_t e = hipStreamWaitEvent(s, (hipEvent_t)event, 0);
    if (e != hipSuccess) return (int)e;
    for (int k = 0; k < n_reg; ++k) {
      e = hipMemcpyAsync((void*)(peers[j] + off[k]), (const void*)(base + off[k]), bytes[k], hipMemcpyDeviceToDeviceNoCU, s);
      if (e != hipSuccess) return (int)e;
    }
    if (flag_src) {
      e = hipMemcpyAsync((void*)(peers[j] + flag_off), (const void*)flag_src, 4, hipMemcpyDeviceToDeviceNoCU, s);
      if (e != hipSuccess) return (int)e;
    }
  }
  return 0;
}

extern "C" int sdma_wait(int n, u64 stream, const u64* flags, unsigned value) {
  for (int j = 0; j < n; ++j) {
    if (!flags[j]) continue;
    hipError_t e = hipStreamWaitValue32((hipStream_t)stream, (void*)flags[j], value, hipStreamWaitValueGte, 0xffffffffu);
    if (e != hipSuccess) return (int)e;
  }
  return 0;
}
