// gfx942 sparse MLA prefill with the split-K combine fused, one CTA per token over all 64 query heads (prefill CP).
// The fused head-group kernel (sparse_mla_prefill_fused_hg_gfx942) runs one CTA per 16-head group, so every group
// gathers the same keys again, and each wave gathers them twice (QK^T and PV layouts). Here the CTA gathers a tile
// once into LDS with LDS-DMA (global_load_lds_dword, no VGPR staging) and its four 16-head groups read it from there.
//
// Same arithmetic as the fused head-group kernel: two key ranges (splits) of per_split positions, 16-key tiles in the
// same order, the fp8 MFMA QK^T on the hi/lo query halves with the chunk scales folded in the same order (s = chunks
// 0-3 part + chunks 4-6 and rope part), the bf16 PV, the online softmax, and the merge of the two splits with sink,
// inverse RoPE and the combined lse.
//
// Wave w (8 per CTA): split sp = w >> 2, head group hg = w & 3 (heads 16 hg .. +16); it computes all 512 output dims
// of its heads over its split's keys. Lane l: n = l % 16 (head n of the group for scores, dim slot for O), g = l / 16.
// LDS tile-step = 32 key rows (16 per split) of 148 dwords: 144 data dwords (448 fp8 + 64 bf16 rope dims), the 8
// scale bytes, a valid flag (DMA'd from the int32 1 after the zero bytes, or from a zero) and a pad that keeps the
// QK^T row reads free of bank conflicts. Wave w DMAs rows 4w .. 4w + 3 (keys 4 (w & 3) .. +4 of split sp) as three
// instructions per row; the next tiles' key indices come into LDS by DMA as well, so the tile loop holds no
// compiler-visible global load and its vmcnt waits are explicit.
//
// SHARE_SKEW=1 (measured slower, 761 vs 739 us at CP8 4096; default 0): split 1 runs half a tile behind split 0. Between two barriers split 0 computes tile it
// (QK^T, softmax, PV) while split 1 computes the PV of tile it - 1 and then QK^T and softmax of tile it, so the two
// waves sharing a SIMD are in different phases (MFMA-heavy QK^T against VALU-heavy PV) instead of in lockstep. Tiles
// are then DMA'd one tile-step ahead (buffers it - 1, it, it + 1 in use). SHARE_SKEW=0: both splits in lockstep,
// two tile-steps ahead.
#include <hip/hip_runtime.h>
#include <stdint.h>

typedef float f32x4 __attribute__((ext_vector_type(4)));
typedef float f32x2 __attribute__((ext_vector_type(2)));
typedef uint32_t u32x4 __attribute__((ext_vector_type(4)));
typedef uint32_t u32x2 __attribute__((ext_vector_type(2)));
typedef short i16x4 __attribute__((ext_vector_type(4)));
typedef unsigned short u16x2 __attribute__((ext_vector_type(2)));
typedef __attribute__((address_space(3))) uint32_t lds_u32;

struct __attribute__((packed)) ArgsS {
    const uint16_t* q;          // bf16 [T, 64, 512]
    const uint8_t* kv_main;     // [blocks, block_main * 584]
    const int32_t* idx_main;    // [T, topk_main] contiguous rows, -1 = no key
    const int32_t* len_main;    // [T / s_q] valid keys per request
    const uint8_t* kv_extra;
    const int32_t* idx_extra;
    const int32_t* len_extra;
    const uint8_t* zero;        // 640 zero bytes, then the int32 1
    uint16_t* out;              // bf16 [T, 64, 512]
    float* lse;                 // [T, 64]
    const float* sink;          // [64] or null
    const float* freqs;         // [positions, 64] interleaved (cos, sin)
    const void* pos;            // [T] int64 or int32
    float sm_scale;
    int32_t q_t, q_h;
    int32_t kv_main_block, main_shift, idx_main_t;
    int32_t kv_extra_block, extra_shift, idx_extra_t;
    int32_t o_t, o_h, lse_t, lse_h, fr_pos, fr_d, has_sink, inv_rope, pos_i64;
    int32_t T, s_q, topk_main, topk_extra, per_split;
};

#ifndef SHARE_SKEW
#define SHARE_SKEW 0
#endif
// SHARE_STAGE=1 (default): tiles come into LDS through VGPRs (global_load_dwordx4, issued after the tile's PV and
// written after the next barrier, two buffers); 0: LDS-DMA (global_load_lds_dword, dword granularity: 104 instructions
// per CU and tile-step keep the address unit busy, ~2200 cycles per tile-step measured)
#ifndef SHARE_STAGE
#define SHARE_STAGE 0
#endif
// SHARE_PRIO=1: split 1's waves issue at s_setprio 1 (the SIMD arbiter favours the older split-0 wave otherwise and
// split 0 idles at the barrier; measured 757 vs 742 us at CP8 4096, so off). Split 0's waves DMA-ing both splits' rows
// moved the stall onto them (8 rows: 76.7k cycles per CTA), and interleaving the DMA rows or single instructions with
// the QK^T / PV steps slowed those steps more than it saved (QK^T 37k -> 84-102k cycles): the dword LDS-DMA throughput
// of the CU is the limit, so the rows go out back to back right after the barrier.
#ifndef SHARE_PRIO
#define SHARE_PRIO 0
#endif
// [s27pv] SHARE_DSPLIT=1 (SGLANG_GFX942_HIP_SPARSE_MLA_SHARE_DSPLIT=1): dim-split PV. QK^T and the online softmax stay
// per head group; each wave puts its tile's P (A operand, by lane) and alpha into LDS and, after one more barrier, wave
// (sp, dq = hg) accumulates the dims of chunks 2 dq, 2 dq + 1 (dq 3: chunk 6 + rope) for all 64 heads, so a V chunk is
// dequantized by one wave of the split instead of four. Same operands and order per output element as pv_tile.
#ifndef SHARE_DSPLIT
#define SHARE_DSPLIT 0
#endif
#if SHARE_DSPLIT && (SHARE_STAGE || SHARE_SKEW)
#error "SHARE_DSPLIT needs the lockstep LDS-DMA loop (SHARE_STAGE=0, SHARE_SKEW=0)"
#endif

constexpr int ROW = 148;               // dwords per key row
constexpr int STEP_DW = 32 * ROW;      // one tile-step: 16 rows per split
constexpr int NBUF = SHARE_STAGE ? 2 : 3;
#ifndef SHARE_SB
#define SHARE_SB 1
#endif
#ifndef SHARE_SB_PV
#define SHARE_SB_PV 1
#endif
// ablation switches for timing only (outputs are wrong with them): no tile DMA in the loop / no V dequant
#ifndef SHARE_NODMA
#define SHARE_NODMA 0
#endif
#ifndef SHARE_DMA_SPREAD
#define SHARE_DMA_SPREAD 0
#endif
#ifndef SHARE_NODQ
#define SHARE_NODQ 0
#endif
// SHARE_TIMING=1 (diagnostics): lane 0 of every wave adds the s_memtime cycles of the loop phases (barrier + wait, DMA
// issue, QK^T + softmax, PV) into a uint64 [T, 8, 4] buffer passed as ArgsS::lse (the lse is not written then)
#ifndef SHARE_TIMING
#define SHARE_TIMING 0
#endif
#if SHARE_TIMING
#define TSTAMP(v) do { asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory"); v = __builtin_readcyclecounter(); } while (0)
#else
#define TSTAMP(v) do { } while (0)
#endif
// scheduling fence between the phases of a tile: keeps the scheduler from hoisting LDS operands into live ranges the
// 256-register budget (two waves per SIMD) cannot hold
#define SB() do { if (SHARE_SB) __builtin_amdgcn_sched_barrier(0); } while (0)
#define SBPV() do { if (SHARE_SB && SHARE_SB_PV) __builtin_amdgcn_sched_barrier(0); } while (0)

__device__ __forceinline__ float bf16_lo(uint32_t d) { return __uint_as_float(d << 16); }
__device__ __forceinline__ float bf16_hi(uint32_t d) { return __uint_as_float(d & 0xffff0000u); }
__device__ __forceinline__ float pow2_e8m0(uint32_t e) { return __uint_as_float(e << 23); }
__device__ __forceinline__ uint64_t u64(uint32_t a, uint32_t b) { return (uint64_t)a | ((uint64_t)b << 32); }
__device__ __forceinline__ i16x4 bf16x4(uint32_t a, uint32_t b) { return __builtin_bit_cast(i16x4, u64(a, b)); }

__device__ __forceinline__ uint32_t rne_bf16_bits(float x) {
    const uint32_t u = __float_as_uint(x);
    return (u + 0x7fffu + ((u >> 16) & 1u)) >> 16;
}

__device__ __forceinline__ void q_split(u32x4 d, float s, uint64_t& hi, uint64_t& lo) {
    float x[8];
#pragma unroll
    for (int w = 0; w < 4; ++w) {
        x[2 * w] = bf16_lo(d[w]) * s;
        x[2 * w + 1] = bf16_hi(d[w]) * s;
    }
    uint32_t h[2], l[2];
#pragma unroll
    for (int w = 0; w < 2; ++w) {
        int hv = __builtin_amdgcn_cvt_pk_fp8_f32(x[4 * w], x[4 * w + 1], 0, false);
        hv = __builtin_amdgcn_cvt_pk_fp8_f32(x[4 * w + 2], x[4 * w + 3], hv, true);
        const f32x2 h01 = __builtin_amdgcn_cvt_pk_f32_fp8(hv, false);
        const f32x2 h23 = __builtin_amdgcn_cvt_pk_f32_fp8(hv, true);
        int lv = __builtin_amdgcn_cvt_pk_fp8_f32(x[4 * w] - h01[0], x[4 * w + 1] - h01[1], 0, false);
        lv = __builtin_amdgcn_cvt_pk_fp8_f32(x[4 * w + 2] - h23[0], x[4 * w + 3] - h23[1], lv, true);
        h[w] = (uint32_t)hv;
        l[w] = (uint32_t)lv;
    }
    hi = u64(h[0], h[1]);
    lo = u64(l[0], l[1]);
}

__device__ __forceinline__ uint32_t lds_off(const uint32_t* p) { return (uint32_t)(size_t)(lds_u32*)(p); }

// One dword per active lane from sbase + voff (or vaddr) into LDS at m0 + 4 * lane. sbase and m0 must be uniform (an
// operand the compiler cannot keep in an SGPR fails to assemble rather than silently taking one lane's value).
__device__ __forceinline__ void dma_s(uint32_t m0, const void* sbase, uint32_t voff) {
    asm volatile("global_load_lds_dword %0, %1" ::"v"(voff), "s"(sbase), "{m0}"(m0) : "memory");
}
__device__ __forceinline__ void dma_v(uint32_t m0, const void* vaddr) {
    asm volatile("global_load_lds_dword %0, off" ::"v"(vaddr), "{m0}"(m0) : "memory");
}
__device__ __forceinline__ void barrier_lds() { asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory"); }

struct Tile {
    const int32_t* idx;   // index row of the tile's scope at the tile's first position
    const uint8_t* kv;
    int blk_bytes;
    int len;              // valid positions from the tile's first one (<= 0: none)
    int shift;
};

__device__ __forceinline__ Tile tile_at(const ArgsS& a, const int32_t* idx_main_row, const int32_t* idx_extra_row,
                                        int len_main, int len_extra, int tile, int k1) {
    const bool main = tile < a.topk_main;
    const int pos0 = main ? tile : tile - a.topk_main;
    Tile tl;
    tl.idx = (main ? idx_main_row : idx_extra_row) + pos0;
    tl.kv = main ? a.kv_main : a.kv_extra;
    tl.blk_bytes = main ? a.kv_main_block : a.kv_extra_block;
    tl.len = min(main ? len_main : len_extra, pos0 + (k1 - tile)) - pos0;  // keys past k1 are not this range's
    tl.shift = main ? a.main_shift : a.extra_shift;
    return tl;
}

// The wave's 4 key rows of one tile-step: 3 DMA instructions per row (dwords 0-63, 64-127, then 128-143 + the two
// scale dwords + the flag + a pad). An invalid key (past the tile's valid count, index < 0, or a dead tile) reads
// the zero bytes and a zero flag.
__device__ __forceinline__ void dma_rows(const ArgsS& a, const Tile& tl, bool live, u32x4 kidx, int q4, uint32_t lds_row0,
                                         int lane) {
    const uint32_t mask = (1u << tl.shift) - 1u;
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int ki = __builtin_amdgcn_readfirstlane((int)kidx[r]);
        const bool ok = live && 4 * q4 + r < tl.len && ki >= 0;
        const uint8_t* blk = tl.kv + (size_t)(ki >> tl.shift) * (size_t)tl.blk_bytes;
        const uint8_t* data = ok ? blk + (size_t)(ki & mask) * 576u : a.zero;
        const uint8_t* scale = ok ? blk + ((size_t)576u << tl.shift) + (size_t)(ki & mask) * 8u : a.zero + 576;
        const uint8_t* flag = ok ? a.zero + 640 : a.zero;
        const uint32_t m0 = lds_row0 + (uint32_t)r * (ROW * 4);
        dma_s(m0, data, (uint32_t)lane * 4u);
        dma_s(m0 + 256u, data, (uint32_t)lane * 4u + 256u);
        if (lane < 20) {
            const uint8_t* p = lane < 16 ? data + 512 + 4 * lane : lane < 18 ? scale + 4 * (lane - 16) : lane == 18 ? flag : a.zero;
            dma_v(m0 + 512u, p);
        }
    }
}

// A tile-step's DMA of the wave's 4 rows, issued one row at a time between compute steps (issuing them back to back
// stalls the wave behind the address unit: ~2200 cycles per tile-step measured).
struct DmaJob {
    Tile tl;
    u32x4 kidx;
    uint32_t lds_row0;
    bool live, on;
};

__device__ __forceinline__ void dma_row(const ArgsS& a, const DmaJob& j, int q4, int r, int lane) {
    if (!j.on) return;
    const Tile& tl = j.tl;
    const uint32_t mask = (1u << tl.shift) - 1u;
    const int ki = __builtin_amdgcn_readfirstlane((int)j.kidx[r]);
    const bool ok = j.live && 4 * q4 + r < tl.len && ki >= 0;
    const uint8_t* blk = tl.kv + (size_t)(ki >> tl.shift) * (size_t)tl.blk_bytes;
    const uint8_t* data = ok ? blk + (size_t)(ki & mask) * 576u : a.zero;
    const uint8_t* scale = ok ? blk + ((size_t)576u << tl.shift) + (size_t)(ki & mask) * 8u : a.zero + 576;
    const uint8_t* flag = ok ? a.zero + 640 : a.zero;
    const uint32_t m0 = j.lds_row0 + (uint32_t)r * (ROW * 4);
    dma_s(m0, data, (uint32_t)lane * 4u);
    dma_s(m0 + 256u, data, (uint32_t)lane * 4u + 256u);
    if (lane < 20) {
        const uint8_t* p = lane < 16 ? data + 512 + 4 * lane : lane < 18 ? scale + 4 * (lane - 16) : lane == 18 ? flag : a.zero;
        dma_v(m0 + 512u, p);
    }
}

// A tile-step's 4 rows of this wave in VGPRs: the 144 data granules (16 B) of rows r = u / 36 at granule u = 64 j + lane,
// the 8 scale bytes of row `lane` (lanes 0-3) and its valid flag.
struct Stage {
    u32x4 d[3];
    u32x2 sc;
    uint32_t flag;
};

__device__ __forceinline__ void stage_load(const ArgsS& a, const Tile& tl, bool live, u32x4 kidx, int q4, int lane,
                                           Stage& st) {
    const uint32_t mask = (1u << tl.shift) - 1u;
    const uint8_t* data[4];
    const uint8_t* scale[4];
    bool ok[4];
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int ki = __builtin_amdgcn_readfirstlane((int)kidx[r]);
        ok[r] = live && 4 * q4 + r < tl.len && ki >= 0;
        const uint8_t* blk = tl.kv + (size_t)(ki >> tl.shift) * (size_t)tl.blk_bytes;
        data[r] = ok[r] ? blk + (size_t)(ki & mask) * 576u : a.zero;
        scale[r] = ok[r] ? blk + ((size_t)576u << tl.shift) + (size_t)(ki & mask) * 8u : a.zero + 576;
    }
    // j = 0: granules 0-63 = row 0 (0-35), row 1 (0-27); j = 1: row 1 (28-35), row 2, row 3 (0-19); j = 2: row 3 (20-35)
    st.d[0] = *(const u32x4*)(lane < 36 ? data[0] + 16 * lane : data[1] + 16 * (lane - 36));
    st.d[1] = *(const u32x4*)(lane < 8 ? data[1] + 16 * (lane + 28) : lane < 44 ? data[2] + 16 * (lane - 8)
                                                                               : data[3] + 16 * (lane - 44));
    if (lane < 16) st.d[2] = *(const u32x4*)(data[3] + 16 * (lane + 20));
    if (lane < 4) {
        st.sc = *(const u32x2*)(lane == 0 ? scale[0] : lane == 1 ? scale[1] : lane == 2 ? scale[2] : scale[3]);
        st.flag = (lane == 0 ? ok[0] : lane == 1 ? ok[1] : lane == 2 ? ok[2] : ok[3]) ? 1u : 0u;
    }
}

__device__ __forceinline__ void stage_write(uint32_t* rows, const Stage& st, int lane) {   // rows = the wave's row 0
    *(u32x4*)(rows + (lane < 36 ? 4 * lane : ROW + 4 * (lane - 36))) = st.d[0];
    *(u32x4*)(rows + (lane < 8 ? ROW + 4 * (lane + 28) : lane < 44 ? 2 * ROW + 4 * (lane - 8) : 3 * ROW + 4 * (lane - 44))) = st.d[1];
    if (lane < 16) *(u32x4*)(rows + 3 * ROW + 4 * (lane + 20)) = st.d[2];
    if (lane < 4) {
        *(u32x2*)(rows + lane * ROW + 144) = st.sc;
        rows[lane * ROW + 146] = st.flag;
    }
}

// Instruction k (0-11: row k / 3, part k % 3) of a DmaJob, for fine-grained interleaving with compute.
__device__ __forceinline__ void dma_ins(const ArgsS& a, const DmaJob& j, int q4, int k, int lane) {
    if (!j.on) return;
    const int r = k / 3, part = k - 3 * (k / 3);
    const Tile& tl = j.tl;
    const uint32_t mask = (1u << tl.shift) - 1u;
    const int ki = __builtin_amdgcn_readfirstlane((int)j.kidx[r]);
    const bool ok = j.live && 4 * q4 + r < tl.len && ki >= 0;
    const uint8_t* blk = tl.kv + (size_t)(ki >> tl.shift) * (size_t)tl.blk_bytes;
    const uint8_t* data = ok ? blk + (size_t)(ki & mask) * 576u : a.zero;
    const uint32_t m0 = j.lds_row0 + (uint32_t)r * (ROW * 4);
    if (part < 2) {
        dma_s(m0 + 256u * part, data, (uint32_t)lane * 4u + 256u * part);
    } else if (lane < 20) {
        const uint8_t* scale = ok ? blk + ((size_t)576u << tl.shift) + (size_t)(ki & mask) * 8u : a.zero + 576;
        const uint8_t* flag = ok ? a.zero + 640 : a.zero;
        const uint8_t* p = lane < 16 ? data + 512 + 4 * lane : lane < 18 ? scale + 4 * (lane - 16) : lane == 18 ? flag : a.zero;
        dma_v(m0 + 512u, p);
    }
}

// The indices of the wave's 4 keys of a tile (or zeros for a dead tile) into one of its LDS slots.
__device__ __forceinline__ void dma_idx(const ArgsS& a, const Tile& tl, bool live, int q4, uint32_t slot, int lane) {
    if (lane < 4) dma_s(slot, live ? (const void*)(tl.idx + 4 * q4) : (const void*)a.zero, (uint32_t)lane * 4u);
}

// PV of chunk c (fp8 dims 64c .. +64) into blocks 4c + k: B row k = key 4g + k, column n = dim 64c + 4n + k.
__device__ __forceinline__ void pv_chunk(int c, i16x4 pa4, const uint32_t (&vx)[4], const u32x2 (&sc)[4], f32x4 (&o)[32]) {
    float v[4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t ew = c < 4 ? sc[i][0] >> (8 * c) : sc[i][1] >> (8 * (c - 4));
        const float e = pow2_e8m0(ew & 0xffu);
        const f32x2 lo = __builtin_amdgcn_cvt_pk_f32_fp8((int)vx[i], false) * e;
        const f32x2 hi = __builtin_amdgcn_cvt_pk_f32_fp8((int)vx[i], true) * e;
        v[i][0] = lo[0];
        v[i][1] = lo[1];
        v[i][2] = hi[0];
        v[i][3] = hi[1];
    }
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const i16x4 vb = bf16x4(__builtin_amdgcn_perm(__float_as_uint(v[1][k]), __float_as_uint(v[0][k]), 0x07060302u),
                                __builtin_amdgcn_perm(__float_as_uint(v[3][k]), __float_as_uint(v[2][k]), 0x07060302u));
        o[4 * c + k] = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(pa4, vb, o[4 * c + k], 0, 0, 0);
    }
}

struct SoftSt {
    i16x4 pa4;     // the tile's P for head n (bf16, the A operand of the PV MFMAs)
    float alpha;   // rescale of head n's running O
    bool any;      // some head of the wave rescales
};

// QK^T and the online softmax of one tile of this wave's split (16 key rows at kt) for head n. Part 0 = chunks 0-3,
// part 1 = chunks 4-6 + rope (the two halves of the fused kernel), software pipelined in fenced steps: step c loads
// the K operand of chunk c + 1, issues chunk c's MFMAs and folds chunk c - 1 into its part's sum in chunk order.
__device__ __forceinline__ SoftSt qk_softmax(const uint32_t* kt, const u32x4 (&qop)[16], float c_nope, float c_rope,
                                             int n, int g, float& m_run, float& l_run, const ArgsS& a, const DmaJob& job,
                                             int q4, int lane) {
    u32x2 sc[4];
    bool cv[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const u32x4 sf = *(const u32x4*)(kt + (4 * g + i) * ROW + 144);
        sc[i] = u32x2{sf[0], sf[1]};
        cv[i] = sf[2] != 0u;
    }
    float part0[4], part1[4];
    {
        float nope0[4] = {0.f, 0.f, 0.f, 0.f}, nope1[4] = {0.f, 0.f, 0.f, 0.f};
        f32x4 acc[2];
        u32x4 kr = *(const u32x4*)(kt + n * ROW + 4 * g);
#pragma unroll
        for (int c = 0; c < 8; ++c) {
            u32x4 krn;
            if (c < 6) krn = *(const u32x4*)(kt + n * ROW + 16 * (c + 1) + 4 * g);
            if (c < 7) {
                const u32x4 qh = qop[2 * c], ql = qop[2 * c + 1];
                f32x4& ac = acc[c & 1];
                ac = f32x4{0.f, 0.f, 0.f, 0.f};
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const long ka8 = (long)u64(kr[2 * j], kr[2 * j + 1]);
                    ac = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(ka8, (long)u64(qh[2 * j], qh[2 * j + 1]), ac, 0, 0, 0);
                    ac = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(ka8, (long)u64(ql[2 * j], ql[2 * j + 1]), ac, 0, 0, 0);
                }
            }
            if (c > 0) {
                const int cp = c - 1;
                const f32x4& ap = acc[cp & 1];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const uint32_t e = cp < 4 ? (sc[i][0] >> (8 * cp)) & 0xffu : (sc[i][1] >> (8 * (cp - 4))) & 0xffu;
                    if (cp < 4) {
                        nope0[i] += pow2_e8m0(e) * ap[i];
                        asm volatile("" : "+v"(nope0[i]));   // fold here, so the chunk's accumulator dies here
                    } else {
                        nope1[i] += pow2_e8m0(e) * ap[i];
                        asm volatile("" : "+v"(nope1[i]));
                    }
                }
            }
            if (c < 6) kr = krn;
            if (SHARE_DMA_SPREAD == 1 && (c & 1)) dma_row(a, job, q4, c >> 1, lane);   // measured slower: rows after QK steps
            if (SHARE_DMA_SPREAD == 2) dma_ins(a, job, q4, c, lane);                  // instructions 0-7 after QK steps
            SB();
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) part0[i] = c_nope * nope0[i];
        f32x4 ar = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const u32x4 krr = *(const u32x4*)(kt + n * ROW + 112 + 8 * g + 4 * p);
            const u32x4 qr = qop[14 + p];
#pragma unroll
            for (int h2 = 0; h2 < 2; ++h2)
                ar = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(bf16x4(krr[2 * h2], krr[2 * h2 + 1]),
                                                               bf16x4(qr[2 * h2], qr[2 * h2 + 1]), ar, 0, 0, 0);
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) part1[i] = c_nope * nope1[i] + c_rope * ar[i];
    }
    float s[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) s[i] = cv[i] ? part0[i] + part1[i] : -INFINITY;
    SB();

    // online softmax over the tile's 16 keys, per head (column n)
    float tmax = fmaxf(fmaxf(s[0], s[1]), fmaxf(s[2], s[3]));
    tmax = fmaxf(tmax, __shfl_xor(tmax, 16));
    tmax = fmaxf(tmax, __shfl_xor(tmax, 32));
    const float m_new = fmaxf(m_run, tmax);
    const bool none = m_new == -INFINITY;
    const float alpha = none ? 1.f : exp2f(m_run - m_new);
    float p[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) p[i] = none ? 0.f : exp2f(s[i] - m_new);
    l_run = l_run * alpha + ((p[0] + p[1]) + (p[2] + p[3]));
    m_run = m_new;
    SoftSt st;
    st.pa4 = bf16x4(rne_bf16_bits(p[0]) | (rne_bf16_bits(p[1]) << 16), rne_bf16_bits(p[2]) | (rne_bf16_bits(p[3]) << 16));
    st.alpha = alpha;
    st.any = __any(alpha != 1.f);
    return st;
}

// The rescale of the running O by the tile's alpha (O rows are heads 4g + i, their alpha sits in lane 4g + i; a
// scale by 1 changes nothing, so it is skipped) and the PV of the tile: chunks 0-6 as blocks 4c + k (dim 64c + 4n + k),
// rope dim 448 + 4n + k as block 28 + k.
__device__ __forceinline__ void pv_tile(const uint32_t* kt, const SoftSt& st, f32x4 (&o)[32], int n, int g,
                                        const ArgsS& a, const DmaJob& job, int q4, int lane) {
    if (st.any) {
        float al[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) al[i] = __shfl(st.alpha, 4 * g + i);
#pragma unroll
        for (int blk = 0; blk < 32; ++blk)
#pragma unroll
            for (int i = 0; i < 4; ++i) o[blk][i] *= al[i];
    }
    SB();
    u32x2 sc[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        sc[i] = *(const u32x2*)(kt + (4 * g + i) * ROW + 144);
        asm volatile("" : "+v"(sc[i]));   // recompute the scale floats here instead of holding QK^T's 28
    }
    {
        uint32_t vx[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) vx[i] = kt[(4 * g + i) * ROW + n];
#pragma unroll
        for (int c = 0; c < 7; ++c) {
            uint32_t vn[4];
            if (c < 6) {
#pragma unroll
                for (int i = 0; i < 4; ++i) vn[i] = kt[(4 * g + i) * ROW + 16 * (c + 1) + n];
            }
            if (SHARE_NODQ) {
#pragma unroll
                for (int k = 0; k < 4; ++k)
                    o[4 * c + k] = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(st.pa4, bf16x4(vx[k], vx[(k + 1) & 3]),
                                                                            o[4 * c + k], 0, 0, 0);
            } else {
                pv_chunk(c, st.pa4, vx, sc, o);
            }
            if (c < 6) {
#pragma unroll
                for (int i = 0; i < 4; ++i) vx[i] = vn[i];
            }
            if (SHARE_DMA_SPREAD == 2 && c < 4) dma_ins(a, job, q4, 8 + c, lane);   // instructions 8-11
            SBPV();
        }
    }
    u32x2 r[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) r[i] = *(const u32x2*)(kt + (4 * g + i) * ROW + 112 + 2 * n);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const uint32_t sel = (k & 1) ? 0x07060302u : 0x05040100u;
        const i16x4 vb = bf16x4(__builtin_amdgcn_perm(r[1][k / 2], r[0][k / 2], sel),
                                __builtin_amdgcn_perm(r[3][k / 2], r[2][k / 2], sel));
        o[28 + k] = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(st.pa4, vb, o[28 + k], 0, 0, 0);
    }
}

// The split merge in four rounds: split 0 merges chunks 0, 1, 4, 5 and split 1 chunks 2, 3, 6, 7 (= rope) of its
// head group, as the fused kernel's split 0 / split 1 merge blocks 0-7 / 8-15 of each half; in round r each wave
// first publishes the chunk its partner (wave ^ 4) merges.
template <int SP>
__device__ __forceinline__ void merge_rounds(const f32x4 (&o)[32], f32x4* ex, uint16_t* orow, const ArgsS& a,
                                             const float (&s0)[4], const float (&s1)[4], const float (&fr)[4],
                                             int wave, int lane, int n, int g) {
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int cm = SP == 0 ? (r < 2 ? r : r + 2) : (r < 2 ? r + 2 : r + 4);   // chunk this wave merges
        const int cpub = SP == 0 ? (r < 2 ? r + 2 : r + 4) : (r < 2 ? r : r + 2);  // chunk the partner merges
        if (r > 0) barrier_lds();   // the partner has read this wave's previous chunk
#pragma unroll
        for (int k = 0; k < 4; ++k) ex[(wave * 4 + k) * 64 + lane] = o[4 * cpub + k];
        barrier_lds();
        f32x4 x[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) x[k] = ex[((wave ^ 4) * 4 + k) * 64 + lane];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            float c[4];
#pragma unroll
            for (int k = 0; k < 4; ++k)
                c[k] = SP == 0 ? s0[i] * o[4 * cm + k][i] + s1[i] * x[k][i] : s0[i] * x[k][i] + s1[i] * o[4 * cm + k][i];
            if (cm == 7 && a.inv_rope) {
                float rr[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) rr[j] = __uint_as_float(rne_bf16_bits(c[j]) << 16);
                c[0] = rr[0] * fr[0] + rr[1] * fr[1];
                c[1] = rr[1] * fr[0] - rr[0] * fr[1];
                c[2] = rr[2] * fr[2] + rr[3] * fr[3];
                c[3] = rr[3] * fr[2] - rr[2] * fr[3];
            }
            uint16_t* row = orow + (size_t)(4 * g + i) * a.o_h;
            const int dim = cm < 7 ? 64 * cm + 4 * n : 448 + 4 * n;
            *(u32x2*)(row + dim) = u32x2{rne_bf16_bits(c[0]) | (rne_bf16_bits(c[1]) << 16),
                                         rne_bf16_bits(c[2]) | (rne_bf16_bits(c[3]) << 16)};
        }
    }
}

#if SHARE_DSPLIT
// [s27pv] PV of one tile for the wave of dim quarter dq: o[8 hh + 4 jj + k] = heads 16 hh + 4 g + i, dims
// 64 (2 dq + jj) + 4 n + k (chunk 7 = rope dims 448 + 4 n + k). pp = the split's P [4 head groups][64 lanes], pal = its
// alpha [4][16 heads]. The rescale, the V dequant (truncated to bf16) and the MFMAs are pv_tile's, per element. dq stays a
// runtime value: one copy per dq (a switch over templates) spills ~200 VGPRs, this form 15 (the stock kernel 18).
__device__ __forceinline__ void pv_tile_dsplit(const uint32_t* kt, const uint64_t* pp, const float* pal, f32x4 (&o)[32],
                                               int n, int g, int dq, int lane) {
#pragma unroll
    for (int hh = 0; hh < 4; ++hh) {
        float al[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) al[i] = pal[hh * 16 + 4 * g + i];
        if (__any(al[0] != 1.f || al[1] != 1.f || al[2] != 1.f || al[3] != 1.f)) {
#pragma unroll
            for (int blk = 0; blk < 8; ++blk)
#pragma unroll
                for (int i = 0; i < 4; ++i) o[8 * hh + blk][i] *= al[i];
        }
    }
    SB();
#pragma unroll
    for (int jj = 0; jj < 2; ++jj) {
        const int c = 2 * dq + jj;
        i16x4 vb[4];
        if (c < 7) {
            u32x2 sc[4];
            uint32_t vx[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                sc[i] = *(const u32x2*)(kt + (4 * g + i) * ROW + 144);
                vx[i] = kt[(4 * g + i) * ROW + 16 * c + n];
            }
            float v[4][4];
            const int sh = 8 * (c & 3);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint32_t ew = (c < 4 ? sc[i][0] : sc[i][1]) >> sh;
                const float e = pow2_e8m0(ew & 0xffu);
                const f32x2 lo = __builtin_amdgcn_cvt_pk_f32_fp8((int)vx[i], false) * e;
                const f32x2 hi = __builtin_amdgcn_cvt_pk_f32_fp8((int)vx[i], true) * e;
                v[i][0] = lo[0];
                v[i][1] = lo[1];
                v[i][2] = hi[0];
                v[i][3] = hi[1];
            }
#pragma unroll
            for (int k = 0; k < 4; ++k)
                vb[k] = bf16x4(__builtin_amdgcn_perm(__float_as_uint(v[1][k]), __float_as_uint(v[0][k]), 0x07060302u),
                               __builtin_amdgcn_perm(__float_as_uint(v[3][k]), __float_as_uint(v[2][k]), 0x07060302u));
        } else {
            u32x2 r[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) r[i] = *(const u32x2*)(kt + (4 * g + i) * ROW + 112 + 2 * n);
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const uint32_t sel = (k & 1) ? 0x07060302u : 0x05040100u;
                vb[k] = bf16x4(__builtin_amdgcn_perm(r[1][k / 2], r[0][k / 2], sel),
                               __builtin_amdgcn_perm(r[3][k / 2], r[2][k / 2], sel));
            }
        }
#pragma unroll
        for (int hh = 0; hh < 4; ++hh) {
            const i16x4 pa = __builtin_bit_cast(i16x4, pp[hh * 64 + lane]);
#pragma unroll
            for (int k = 0; k < 4; ++k)
                o[8 * hh + 4 * jj + k] =
                    __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(pa, vb[k], o[8 * hh + 4 * jj + k], 0, 0, 0);
        }
        SBPV();
    }
}

// [s27pv] The split merge of the dim-split layout in four rounds: wave (SP, dq) merges head groups 2 SP, 2 SP + 1 of its
// two chunks, its partner (wave ^ 4) head groups 2 (1 - SP), 2 (1 - SP) + 1; in round r each publishes the four blocks
// the other merges. The merge (with merge_rounds' contraction per chunk) and inverse-RoPE arithmetic are merge_rounds'.
template <int SP>
__device__ __forceinline__ void merge_rounds_dsplit(const f32x4 (&o)[32], f32x4* ex, const ArgsS& a, const float* w,
                                                    const float (&fr)[4], int wave, int dq, int lane, int n, int g,
                                                    int t) {
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int jj = r & 1;
        const int hm = 2 * SP + (r >> 1);          // head group this wave merges
        const int hp = 2 * (1 - SP) + (r >> 1);    // head group the partner merges (same chunk)
        const int cm = 2 * dq + jj;                // chunk 0-6, 7 = rope
        if (r > 0) barrier_lds();   // the partner has read this wave's previous blocks
#pragma unroll
        for (int k = 0; k < 4; ++k) ex[(wave * 4 + k) * 64 + lane] = o[8 * hp + 4 * jj + k];
        barrier_lds();
        f32x4 x[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) x[k] = ex[((wave ^ 4) * 4 + k) * 64 + lane];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float s0 = w[hm * 16 + 4 * g + i], s1 = w[64 + hm * 16 + 4 * g + i];
            float c[4];
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                // merge_rounds contracts split 0's chunks (0, 1, 4, 5) as fma(s0, O0, s1 O1) and split 1's (2, 3, 6, 7) as
                // fma(s1, O1, s0 O0); the same forms per chunk keep the output bit-identical
                const float o0 = SP == 0 ? o[8 * hm + 4 * jj + k][i] : x[k][i];
                const float o1 = SP == 0 ? x[k][i] : o[8 * hm + 4 * jj + k][i];
                c[k] = (cm & 2) ? __builtin_fmaf(s1, o1, s0 * o0) : __builtin_fmaf(s0, o0, s1 * o1);
            }
            if (cm == 7 && a.inv_rope) {
                float rr[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) rr[j] = __uint_as_float(rne_bf16_bits(c[j]) << 16);
                c[0] = rr[0] * fr[0] + rr[1] * fr[1];
                c[1] = rr[1] * fr[0] - rr[0] * fr[1];
                c[2] = rr[2] * fr[2] + rr[3] * fr[3];
                c[3] = rr[3] * fr[2] - rr[2] * fr[3];
            }
            uint16_t* row = a.out + (size_t)t * a.o_t + (size_t)(16 * hm + 4 * g + i) * a.o_h;
            const int dim = cm < 7 ? 64 * cm + 4 * n : 448 + 4 * n;
            *(u32x2*)(row + dim) = u32x2{rne_bf16_bits(c[0]) | (rne_bf16_bits(c[1]) << 16),
                                         rne_bf16_bits(c[2]) | (rne_bf16_bits(c[3]) << 16)};
        }
    }
}
#endif

extern "C" __global__ void __launch_bounds__(512) sparse_mla_prefill_share_gfx942(ArgsS a) {
    __shared__ __attribute__((aligned(16))) uint32_t s_kv[NBUF * STEP_DW];   // tile-steps; then the epilogue's exchange
    __shared__ __attribute__((aligned(16))) uint32_t s_idx[8][2][4];         // per wave: two slots of its 4 key indices
    __shared__ float s_l[4][2][16];             // epilogue: lse of each split by head group and head
#if SHARE_DSPLIT
    __shared__ __attribute__((aligned(16))) uint64_t s_p[2][4][64];   // [s27pv] the tile's P by split / head group / lane
    __shared__ float s_al[2][4][16];            // the tile's alpha by split / head group / head
    __shared__ float s_lt[2][4][16];            // epilogue: l by split / head group / head
    __shared__ float s_w[2][4][16];             // epilogue: merge weight of split 0 / 1 by head group / head
#endif
    const int lane = threadIdx.x & 63;
    const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 6);
    const int sp = wave >> 2, hg = wave & 3, q4 = wave & 3;
    const int n = lane & 15, g = lane >> 4;
    const int t = blockIdx.x;
    if (SHARE_PRIO && sp == 1) __builtin_amdgcn_s_setprio(1);
    const int b = t / a.s_q;
    const int total = a.topk_main + a.topk_extra;
    const int k0 = sp * a.per_split;
    const int k1 = min(k0 + a.per_split, total);
    const int n_iter = a.per_split / 16;
    constexpr float LOG2E = 1.4426950408889634f;
    const int32_t* idx_main_row = a.idx_main + (size_t)t * a.idx_main_t;
    const int32_t* idx_extra_row = a.idx_extra + (size_t)t * a.idx_extra_t;
    const int len_main = a.len_main[b], len_extra = a.len_extra[b];
    const uint32_t kv_base = lds_off(s_kv);
    const uint32_t row0 = (uint32_t)(sp * 16 + 4 * q4) * (ROW * 4);   // byte offset of the wave's rows in a tile-step
    const int rowd = (sp * 16 + 4 * q4) * ROW;                         // the same in dwords
#define TILE(i) tile_at(a, idx_main_row, idx_extra_row, len_main, len_extra, k0 + 16 * (i), k1)
#define LIVE(tl, i) (k0 + 16 * (i) < k1 && (tl).len > 0)
#define KIDX(tl, l) ((l) ? *(const u32x4*)((tl).idx + 4 * q4) : u32x4{0u, 0u, 0u, 0u})

    // ---- prologue: tile-step 0 (indices loaded directly); stage: tile-step 1 in VGPRs and the indices of tile-step 2;
    // skew: the indices of tile-step 1 by DMA; lockstep DMA: tile-step 1 and the indices of tile-step 2 by DMA
#if SHARE_STAGE
    Stage stg;
    u32x4 inext = {0u, 0u, 0u, 0u};
    {
        const Tile t0 = TILE(0);
        const bool l0 = LIVE(t0, 0);
        stage_load(a, t0, l0, KIDX(t0, l0), q4, lane, stg);
        stage_write(s_kv + rowd, stg, lane);
        if (n_iter > 1) {
            const Tile t1 = TILE(1);
            const bool l1 = LIVE(t1, 1);
            stage_load(a, t1, l1, KIDX(t1, l1), q4, lane, stg);
        }
        if (n_iter > 2) {
            const Tile t2 = TILE(2);
            inext = KIDX(t2, LIVE(t2, 2));
        }
    }
#else
    {
        const Tile t0 = TILE(0);
        const bool l0 = LIVE(t0, 0);
        const u32x4 i0 = l0 ? *(const u32x4*)(t0.idx + 4 * q4) : u32x4{0u, 0u, 0u, 0u};
#if SHARE_SKEW
        dma_rows(a, t0, l0, i0, q4, kv_base + row0, lane);
        if (n_iter > 1) {
            const Tile t1 = TILE(1);
            dma_idx(a, t1, LIVE(t1, 1), q4, lds_off(&s_idx[wave][1][0]), lane);
        }
#else
        u32x4 i1 = {0u, 0u, 0u, 0u};
        Tile t1 = t0;
        bool l1 = false;
        if (n_iter > 1) {
            t1 = TILE(1);
            l1 = LIVE(t1, 1);
            if (l1) i1 = *(const u32x4*)(t1.idx + 4 * q4);
        }
        dma_rows(a, t0, l0, i0, q4, kv_base + row0, lane);
        if (n_iter > 2) {
            const Tile t2 = TILE(2);
            dma_idx(a, t2, LIVE(t2, 2), q4, lds_off(&s_idx[wave][0][0]), lane);
        }
        if (n_iter > 1) dma_rows(a, t1, l1, i1, q4, kv_base + STEP_DW * 4 + row0, lane);
#endif
    }
#endif

    // ---- the head group's query operands in registers: pairs 0-13 = chunk c hi (even) / lo (odd), 14-15 = rope
    u32x4 qop[16];
    float c_nope;
    const float c_rope = a.sm_scale * LOG2E;
    {
        const uint16_t* qh = a.q + (size_t)t * a.q_t + (size_t)(16 * hg + n) * a.q_h;
        u32x4 qraw[16];
#pragma unroll
        for (int c = 0; c < 7; ++c) {
            qraw[2 * c] = *(const u32x4*)(qh + 64 * c + 16 * g);
            qraw[2 * c + 1] = *(const u32x4*)(qh + 64 * c + 16 * g + 8);
        }
        qraw[14] = *(const u32x4*)(qh + 448 + 16 * g);
        qraw[15] = *(const u32x4*)(qh + 448 + 16 * g + 8);
        u16x2 mx = {0, 0};
#pragma unroll
        for (int i = 0; i < 14; ++i)
#pragma unroll
            for (int w = 0; w < 4; ++w)
                mx = __builtin_elementwise_max(mx, __builtin_bit_cast(u16x2, (uint32_t)(qraw[i][w] & 0x7fff7fffu)));
        uint32_t amax = max((uint32_t)mx[0], (uint32_t)mx[1]);
        amax = max(amax, (uint32_t)__shfl_xor((int)amax, 16));
        amax = max(amax, (uint32_t)__shfl_xor((int)amax, 32));
        const int ef = (int)(amax >> 7);
        const float qs = __uint_as_float((uint32_t)min(max(260 - ef, 1), 254) << 23);
        const float qinv = __uint_as_float((uint32_t)min(max(ef - 6, 1), 254) << 23);
#pragma unroll
        for (int c = 0; c < 7; ++c) {
            uint64_t hi0, lo0, hi1, lo1;
            q_split(qraw[2 * c], qs, hi0, lo0);
            q_split(qraw[2 * c + 1], qs, hi1, lo1);
            qop[2 * c] = u32x4{(uint32_t)hi0, (uint32_t)(hi0 >> 32), (uint32_t)hi1, (uint32_t)(hi1 >> 32)};
            qop[2 * c + 1] = u32x4{(uint32_t)lo0, (uint32_t)(lo0 >> 32), (uint32_t)lo1, (uint32_t)(lo1 >> 32)};
        }
        qop[14] = qraw[14];
        qop[15] = qraw[15];
        c_nope = a.sm_scale * LOG2E * (ef > 0 ? qinv : 0.f);
    }
    SB();   // the raw query is dead before the accumulators come alive

    f32x4 o[32];
#pragma unroll
    for (int i = 0; i < 32; ++i) o[i] = f32x4{0.f, 0.f, 0.f, 0.f};
    float m_run = -INFINITY, l_run = 0.f;

#if SHARE_STAGE
    uint64_t tacc[4] = {0, 0, 0, 0}, tp0 = 0, tp1 = 0;
    for (int it = 0; it < n_iter; ++it) {
        TSTAMP(tp0);
        barrier_lds();   // every wave wrote tile-step it (previous step) and is done reading tile-step it - 1
        TSTAMP(tp1);
        tacc[0] += tp1 - tp0;
        if (it + 1 < n_iter) stage_write(s_kv + ((it + 1) % NBUF) * STEP_DW + rowd, stg, lane);
        u32x4 i2;   // indices of tile-step it + 2 (loaded in the previous step), uniform
#pragma unroll
        for (int r = 0; r < 4; ++r) i2[r] = (uint32_t)__builtin_amdgcn_readfirstlane((int)inext[r]);
        SB();
        TSTAMP(tp0);
        tacc[1] += tp0 - tp1;
        const uint32_t* kt = s_kv + (it % NBUF) * STEP_DW + sp * 16 * ROW;
        DmaJob off;
        off.on = false;
        const SoftSt st = qk_softmax(kt, qop, c_nope, c_rope, n, g, m_run, l_run, a, off, q4, lane);
        TSTAMP(tp1);
        tacc[2] += tp1 - tp0;
        pv_tile(kt, st, o, n, g, a, off, q4, lane);
        SB();
        if (it + 2 < n_iter) {
            const Tile t2 = TILE(it + 2);
            stage_load(a, t2, LIVE(t2, it + 2), i2, q4, lane, stg);
        }
        if (it + 3 < n_iter) {
            const Tile t3 = TILE(it + 3);
            inext = KIDX(t3, LIVE(t3, it + 3));
        }
        TSTAMP(tp0);
        tacc[3] += tp0 - tp1;
    }
#if SHARE_TIMING
    if (lane == 0) {
        uint64_t* tb = reinterpret_cast<uint64_t*>(a.lse) + ((size_t)t * 8 + wave) * 4;
#pragma unroll
        for (int j = 0; j < 4; ++j) tb[j] = tacc[j];
    }
#endif
#elif SHARE_SKEW
    SoftSt pend;   // split 1: the softmax state of the tile whose PV is due in the next step
    pend.pa4 = i16x4{0, 0, 0, 0};
    pend.alpha = 1.f;
    pend.any = false;
    for (int it = 0; it <= n_iter; ++it) {
        // every wave's DMA issued in the previous step has landed (tile-step it, the indices of it + 1)
        asm volatile("s_waitcnt vmcnt(0) lgkmcnt(0)\n\ts_barrier" ::: "memory");
        if (it + 2 < n_iter) {   // its slot held the indices of tile-step it, read in the previous step
            const Tile t2 = TILE(it + 2);
            dma_idx(a, t2, LIVE(t2, it + 2), q4, lds_off(&s_idx[wave][it & 1][0]), lane);
        }
        if (it + 1 < n_iter && !SHARE_NODMA) {   // its buffer held tile-step it - 2, last read in the previous step
            const Tile t1 = TILE(it + 1);
            const u32x4 i1 = *(const u32x4*)&s_idx[wave][(it + 1) & 1][0];
            dma_rows(a, t1, LIVE(t1, it + 1), i1, q4, kv_base + (uint32_t)(((it + 1) % NBUF) * STEP_DW * 4) + row0, lane);
        }
        SB();
        // one instruction stream for both splits: [split 1: PV of tile it - 1] QK^T + softmax of tile it [split 0: its PV]
        const uint32_t* kt = s_kv + (it % NBUF) * STEP_DW + sp * 16 * ROW;
        DmaJob off;
        off.on = false;
        if (sp == 1 && it > 0) pv_tile(s_kv + ((it + NBUF - 1) % NBUF) * STEP_DW + 16 * ROW, pend, o, n, g, a, off, q4, lane);
        if (it < n_iter) {
            pend = qk_softmax(kt, qop, c_nope, c_rope, n, g, m_run, l_run, a, off, q4, lane);
            if (sp == 0) pv_tile(kt, pend, o, n, g, a, off, q4, lane);
        }
    }
#else
    uint64_t tacc[4] = {0, 0, 0, 0}, tp0 = 0, tp1 = 0;
    for (int it = 0; it < n_iter; ++it) {
        TSTAMP(tp0);
        // this wave's DMA of tile-step it and of the indices of tile-step it + 2 have landed; then every wave's
        if (it + 1 < n_iter)
            asm volatile("s_waitcnt vmcnt(12) lgkmcnt(0)\n\ts_barrier" ::: "memory");
        else
            asm volatile("s_waitcnt vmcnt(0) lgkmcnt(0)\n\ts_barrier" ::: "memory");
        TSTAMP(tp1);
        tacc[0] += tp1 - tp0;
        if (it + 3 < n_iter) {
            const Tile t3 = TILE(it + 3);
            dma_idx(a, t3, LIVE(t3, it + 3), q4, lds_off(&s_idx[wave][(it + 3) & 1][0]), lane);
        }
        DmaJob job;   // tile-step it + 2
        job.tl = TILE(it + 2);
        job.live = LIVE(job.tl, it + 2);
        job.on = it + 2 < n_iter && !SHARE_NODMA;
        job.kidx = *(const u32x4*)&s_idx[wave][(it + 2) & 1][0];
        job.lds_row0 = kv_base + (uint32_t)(((it + 2) % NBUF) * STEP_DW * 4) + row0;
        if (!SHARE_DMA_SPREAD) {
#pragma unroll
            for (int r = 0; r < 4; ++r) dma_row(a, job, q4, r, lane);
        }
        SB();
        TSTAMP(tp0);
        tacc[1] += tp0 - tp1;
        const uint32_t* kt = s_kv + (it % NBUF) * STEP_DW + sp * 16 * ROW;
        const SoftSt st = qk_softmax(kt, qop, c_nope, c_rope, n, g, m_run, l_run, a, job, q4, lane);
        TSTAMP(tp1);
        tacc[2] += tp1 - tp0;
#if SHARE_DSPLIT
        s_p[sp][hg][lane] = __builtin_bit_cast(uint64_t, st.pa4);   // [s27pv]
        if (g == 0) s_al[sp][hg][n] = st.alpha;
        barrier_lds();   // the split's four head groups' P and alpha of this tile are in LDS
        pv_tile_dsplit(kt, &s_p[sp][0][0], &s_al[sp][0][0], o, n, g, hg, lane);
#else
        pv_tile(kt, st, o, n, g, a, job, q4, lane);
#endif
        TSTAMP(tp0);
        tacc[3] += tp0 - tp1;
    }
#if SHARE_TIMING
    if (lane == 0) {
        uint64_t* tb = reinterpret_cast<uint64_t*>(a.lse) + ((size_t)t * 8 + wave) * 4;
#pragma unroll
        for (int j = 0; j < 4; ++j) tb[j] = tacc[j];
    }
#endif
#endif
#undef TILE
#undef LIVE

#if SHARE_DSPLIT
    // ---- [s27pv] epilogue of the dim-split layout: this wave holds the dims of chunks 2 hg, 2 hg + 1 of all 64 heads of
    // its split; normalization, merge weights, lse and inverse RoPE are the fused kernel's arithmetic, per element
    constexpr float INF_T = 1e30f;
    {
        float l_tot = l_run + __shfl_xor(l_run, 16);
        l_tot += __shfl_xor(l_tot, 32);
        if (g == 0) {
            s_l[hg][sp][n] = l_tot > 0.f ? (m_run + log2f(l_tot)) * 0.6931471805599453f : INFINITY;
            s_lt[sp][hg][n] = l_tot;
        }
    }
    barrier_lds();   // s_l / s_lt complete; every wave is past its last tile, so s_kv is free
#pragma unroll
    for (int hh = 0; hh < 4; ++hh) {
        float inv[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float lh = s_lt[sp][hh][4 * g + i];
            inv[i] = lh > 0.f ? 1.f / lh : 0.f;
        }
#pragma unroll
        for (int blk = 0; blk < 8; ++blk)
            o[8 * hh + blk] = f32x4{o[8 * hh + blk][0] * inv[0], o[8 * hh + blk][1] * inv[1],
                                    o[8 * hh + blk][2] * inv[2], o[8 * hh + blk][3] * inv[3]};
    }
    {
        const int head0 = 16 * hg;
        float sink = 0.f;
        if (a.has_sink) sink = a.sink[head0 + n];
        const float l0 = s_l[hg][0][n], l1 = s_l[hg][1][n];
        const bool v0 = fabsf(l0) < INF_T, v1 = fabsf(l1) < INF_T;
        const float mx = fmaxf(v0 ? l0 : -INFINITY, v1 ? l1 : -INFINITY);
        const float e0 = v0 ? exp2f((l0 - mx) * LOG2E) : 0.f;
        const float e1 = v1 ? exp2f((l1 - mx) * LOG2E) : 0.f;
        const float sum = e0 + e1;
        const bool none = sum == 0.f;
        const float sum_safe = none ? 1.f : sum;
        const float clse = none ? INFINITY : mx + log2f(sum_safe) / LOG2E;
        float sink_scale = 1.f;
        if (a.has_sink) {
            const bool lonely = clse > INF_T;
            const float diff = fminf(fmaxf(sink - (lonely ? 0.f : clse), -100.f), 100.f);
            const float ed = lonely ? 0.f : exp2f(diff * LOG2E);
            sink_scale = lonely ? 1.f : 1.f / (1.f + ed);
        }
        const float w0 = none ? 0.f : (e0 / sum_safe) * sink_scale;
        const float w1 = none ? 0.f : (e1 / sum_safe) * sink_scale;
        if (!SHARE_TIMING && sp == 0 && g == 0) a.lse[(size_t)t * a.lse_t + (size_t)(head0 + n) * a.lse_h] = clse;
        if (sp == 0 && g == 0) {
            s_w[0][hg][n] = w0;
            s_w[1][hg][n] = w1;
        }
    }
    float fr[4] = {0.f, 0.f, 0.f, 0.f};
    if (hg == 3 && a.inv_rope) {   // the dq 3 waves hold the rope dims
        const int64_t pos = a.pos_i64 ? ((const int64_t*)a.pos)[t] : (int64_t)((const int32_t*)a.pos)[t];
        const float* frp = a.freqs + pos * a.fr_pos + (int64_t)(4 * n) * a.fr_d;
#pragma unroll
        for (int j = 0; j < 4; ++j) fr[j] = frp[j * a.fr_d];
    }
    barrier_lds();   // s_w complete
    {
        f32x4* ex = reinterpret_cast<f32x4*>(s_kv);
        if (sp == 0)
            merge_rounds_dsplit<0>(o, ex, a, &s_w[0][0][0], fr, wave, hg, lane, n, g, t);
        else
            merge_rounds_dsplit<1>(o, ex, a, &s_w[0][0][0], fr, wave, hg, lane, n, g, t);
    }
#else
    // ---- epilogue: merge the two splits of every head (the fused kernel's arithmetic)
    constexpr float INF_T = 1e30f;
    const int head0 = 16 * hg;
    float sink = 0.f, fr[4] = {0.f, 0.f, 0.f, 0.f};
    if (a.has_sink) sink = a.sink[head0 + n];
    if (sp == 1 && a.inv_rope) {
        const int64_t pos = a.pos_i64 ? ((const int64_t*)a.pos)[t] : (int64_t)((const int32_t*)a.pos)[t];
        const float* frp = a.freqs + pos * a.fr_pos + (int64_t)(4 * n) * a.fr_d;
#pragma unroll
        for (int j = 0; j < 4; ++j) fr[j] = frp[j * a.fr_d];
    }
    float l_tot = l_run + __shfl_xor(l_run, 16);
    l_tot += __shfl_xor(l_tot, 32);
    if (g == 0) s_l[hg][sp][n] = l_tot > 0.f ? (m_run + log2f(l_tot)) * 0.6931471805599453f : INFINITY;
    {
        float inv[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float lh = __shfl(l_tot, 4 * g + i);
            inv[i] = lh > 0.f ? 1.f / lh : 0.f;
        }
#pragma unroll
        for (int blk = 0; blk < 32; ++blk)
            o[blk] = f32x4{o[blk][0] * inv[0], o[blk][1] * inv[1], o[blk][2] * inv[2], o[blk][3] * inv[3]};
    }
    barrier_lds();   // s_l complete; every wave is past its last tile, so s_kv is free
    float w0, w1;
    {
        const float l0 = s_l[hg][0][n], l1 = s_l[hg][1][n];
        const bool v0 = fabsf(l0) < INF_T, v1 = fabsf(l1) < INF_T;
        const float mx = fmaxf(v0 ? l0 : -INFINITY, v1 ? l1 : -INFINITY);
        const float e0 = v0 ? exp2f((l0 - mx) * LOG2E) : 0.f;
        const float e1 = v1 ? exp2f((l1 - mx) * LOG2E) : 0.f;
        const float sum = e0 + e1;
        const bool none = sum == 0.f;
        const float sum_safe = none ? 1.f : sum;
        const float clse = none ? INFINITY : mx + log2f(sum_safe) / LOG2E;
        float sink_scale = 1.f;
        if (a.has_sink) {
            const bool lonely = clse > INF_T;
            const float diff = fminf(fmaxf(sink - (lonely ? 0.f : clse), -100.f), 100.f);
            const float ed = lonely ? 0.f : exp2f(diff * LOG2E);
            sink_scale = lonely ? 1.f : 1.f / (1.f + ed);
        }
        w0 = none ? 0.f : (e0 / sum_safe) * sink_scale;
        w1 = none ? 0.f : (e1 / sum_safe) * sink_scale;
        if (!SHARE_TIMING && sp == 0 && g == 0) a.lse[(size_t)t * a.lse_t + (size_t)(head0 + n) * a.lse_h] = clse;
    }
    float s0[4], s1[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        s0[i] = __shfl(w0, 4 * g + i);
        s1[i] = __shfl(w1, 4 * g + i);
    }
    f32x4* ex = reinterpret_cast<f32x4*>(s_kv);
    uint16_t* orow = a.out + (size_t)t * a.o_t + (size_t)head0 * a.o_h;
    if (sp == 0)
        merge_rounds<0>(o, ex, orow, a, s0, s1, fr, wave, lane, n, g);
    else
        merge_rounds<1>(o, ex, orow, a, s0, s1, fr, wave, lane, n, g);
#endif
}
