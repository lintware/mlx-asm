#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

constant constexpr uint MAX_NT = 16u;
constant constexpr uint HC_STRIDE = 268u;
constant constexpr uint HC_SPLITS = 4u;
constant constexpr ulong EXPERT_BYTES = 589824ul;

constexpr constant auto TILE = matmul2d_descriptor(16, 32, 16, false, true, false,
                                                   matmul2d_descriptor::mode::multiply_accumulate);

#define TILE_TENSORS(WEIGHT) \
    matmul2d<TILE, execution_simdgroup> op; \
    auto L = op.get_left_input_cooperative_tensor<half, WEIGHT, float>(); \
    auto R = op.get_right_input_cooperative_tensor<half, WEIGHT, float>(); \
    auto D = op.get_destination_cooperative_tensor<decltype(L), decltype(R), float>(); \
    clear_tile(D);

static inline ushort2 lane_at(ushort l) {
    return ushort2(((l >> 3) & 1) * 8 + (l & 1) * 4, ((l >> 4) & 1) * 4 + ((l >> 1) & 3));
}

template <typename D>
static inline void clear_tile(thread D &d) {
    #pragma unroll
    for (ushort e = 0; e < 16; ++e) d[e] = 0.0f;
}

static inline float swiglu(float g, float u) {
    return (g / (1.0f + exp(-g))) * u;
}
static inline float4 silu(float4 v) {
    return v / (1.0f + exp(-v));
}

static inline half4 decode4(ushort w, half2 sm) {
    ushort4 v = ushort4(w << 6, w << 2, w >> 2, w >> 6) & 0x03C0;
    return fma(as_type<half4>(v | 0x3C00) - 1.0h, half4(sm.x), half4(sm.y));
}

struct Q4Matrix {
    device const ushort *q;
    device const half2 *dm;
    uint k;

    Q4Matrix(device const uchar *w, uint n, uint k_)
        : q((device const ushort *)w), dm((device const half2 *)(w + ulong(n) * (k_ >> 1))), k(k_) {}

    ushort4 nibbles(uint r, uint g, uint ch) const {
        device const ushort *p = q + ulong(r >> 5) * 8u * k + (g * 32u + (r & 31u)) * 16u + ch;
        return ushort4(p[0], p[4], p[8], p[12]);
    }
    half2 scale(uint r, uint g) const {
        half2 v = dm[ulong(r >> 5) * (k >> 1) + g * 32u + (r & 31u)];
        return half2(v.x * 16.0h, v.y);
    }
};

struct Rows {
    device const float *p[2];
    bool on[2];

    void begin(uint) {}
    half4 at(ushort i, uint o) const {
        return on[i] ? half4(*(device const float4 *)(p[i] + o)) : half4(0.0h);
    }
};

struct GdnRows {
    device const float *raw;
    device const float *rms;
    uint t[2];
    bool on[2];
    float inv[2];

    void begin(uint g) {
        #pragma unroll
        for (ushort i = 0; i < 2; ++i) {
            if (!on[i]) continue;
            device const float4 *p = (device const float4 *)(rms + (ulong(t[i]) * 32u + (g >> 1)) * 16u);
            float4 s = (p[0] + p[1]) + (p[2] + p[3]);
            inv[i] = rsqrt(((s.x + s.y) + (s.z + s.w)) / 128.0f + 1e-6f);
        }
    }
    half4 at(ushort i, uint o) const {
        return on[i] ? half4(*(device const float4 *)(raw + ulong(t[i]) * 4096u + o) * inv[i]) : half4(0.0h);
    }
};

struct SiluPartRows {
    device const float *part;
    uint stride;
    uint t[2];
    bool on[2];

    half4 at(ushort i, uint o) const {
        if (!on[i]) return half4(0.0h);
        float4 s = 0.0f;
        #pragma unroll
        for (uint sp = 0; sp < HC_SPLITS; ++sp)
            s += *(device const float4 *)(part + ulong(sp * stride + t[i]) * HC_STRIDE + o);
        return half4(silu(0.25f * s));
    }
};

static inline Rows dense_rows(device const float *x, uint k, uint t0, uint cnt, ushort2 c) {
    Rows s;
    #pragma unroll
    for (ushort i = 0; i < 2; ++i) {
        uint r = uint(c.y) + 8u * i;
        s.on[i] = r < cnt;
        s.p[i] = x + ulong(t0 + (r < cnt ? r : 0u)) * k + c.x;
    }
    return s;
}

template <typename LT, typename S>
static inline void load_left(thread LT &L, thread const S &src, uint o) {
    half4 a = src.at(0, o), b = src.at(1, o);
    L[0] = a.x; L[1] = a.y; L[2] = a.z; L[3] = a.w;
    L[4] = b.x; L[5] = b.y; L[6] = b.z; L[7] = b.w;
}

template <typename OP, typename LT, typename RT, typename DT, typename S>
static inline void accumulate_q4(thread OP &op, thread LT &L, thread RT &R, thread DT &D, thread S &src,
                                 Q4Matrix w, uint row0, uint g0, uint gstep, ushort2 c) {
    const uint ng = w.k >> 6, ch = c.x >> 2;
    for (uint g = g0; g < ng; g += gstep) {
        ushort4 nib[4];
        half2 sm[4];
        #pragma unroll
        for (ushort j = 0; j < 4; ++j) {
            uint r = row0 + c.y + 8u * j;
            nib[j] = w.nibbles(r, g, ch);
            sm[j] = w.scale(r, g);
        }
        src.begin(g);
        #pragma unroll
        for (ushort t = 0; t < 4; ++t) {
            #pragma unroll
            for (ushort j = 0; j < 4; ++j) {
                half4 v = decode4(nib[j][t], sm[j]);
                R[4 * j] = v.x; R[4 * j + 1] = v.y; R[4 * j + 2] = v.z; R[4 * j + 3] = v.w;
            }
            load_left(L, src, g * 64u + t * 16u);
            op.run(L, R, D);
        }
    }
}

template <typename OP, typename LT, typename RT, typename DT, typename S>
static inline void accumulate_bf16(thread OP &op, thread LT &L, thread RT &R, thread DT &D, thread const S &src,
                                   device const bfloat *block, uint rows, uint k0, uint k_end, uint k_step, ushort2 c) {
    for (uint kt = k0; kt < k_end; kt += k_step) {
        #pragma unroll
        for (ushort j = 0; j < 4; ++j) {
            uint r = c.y + 8u * j;
            bfloat4 v = r < rows ? *(device const bfloat4 *)(block + (kt * rows + r) * 16u + c.x) : bfloat4(0.0bf);
            R[4 * j] = v.x; R[4 * j + 1] = v.y; R[4 * j + 2] = v.z; R[4 * j + 3] = v.w;
        }
        load_left(L, src, kt * 16u);
        op.run(L, R, D);
    }
}

template <typename DT>
static inline void tile_to_threadgroup(thread DT &D, threadgroup float (&red)[16][32], ushort2 c) {
    #pragma unroll
    for (ushort e = 0; e < 16; ++e) red[c.y + (e / 4 % 2) * 8][c.x + (e / 8) * 16 + e % 4] = D[e];
}

static inline float sum4(threadgroup const float (&red)[4][16][32], uint t, ushort lane) {
    return (red[0][t][lane] + red[1][t][lane]) + (red[2][t][lane] + red[3][t][lane]);
}

static inline float swiglu4(threadgroup const float (&red)[4][16][32], uint t, ushort lane) {
    return swiglu(red[0][t][lane] + red[1][t][lane], red[2][t][lane] + red[3][t][lane]);
}

static inline uint nth_set_bit(uint mask, uint i) {
    for (; i > 0u; --i) mask &= mask - 1u;
    return ctz(mask);
}

kernel void m4_layout_probe(
    device uint *bad [[buffer(0)]],
    ushort lane      [[thread_index_in_simdgroup]],
    ushort width     [[threads_per_simdgroup]])
{
    TILE_TENSORS(half)
    ushort2 c = lane_at(lane);
    uint n = (width != 32 || L.get_capacity() != 8 || R.get_capacity() != 16 || D.get_capacity() != 16) ? 1u : 0u;
    for (ushort e = 0; e < 8; ++e) {
        auto i = L.get_multidimensional_index(e);
        n += (int(i[0]) != c.x + e % 4 || int(i[1]) != c.y + (e / 4) * 8);
    }
    for (ushort e = 0; e < 16; ++e) {
        auto i = R.get_multidimensional_index(e);
        n += (int(i[0]) != c.x + e % 4 || int(i[1]) != c.y + (e / 4) * 8);
    }
    for (ushort e = 0; e < 16; ++e) {
        auto i = D.get_multidimensional_index(e);
        n += (int(i[0]) != c.x + (e / 8) * 16 + e % 4 || int(i[1]) != c.y + (e / 4 % 2) * 8);
    }
    bad[lane] = n;
}

kernel void m4_gemm(
    constant     uint  *cfg [[buffer(0)]],
    device const uchar *w   [[buffer(1)]],
    device const float *x   [[buffer(2)]],
    device       float *y   [[buffer(3)]],
    uint2  tg               [[threadgroup_position_in_grid]],
    ushort sg               [[simdgroup_index_in_threadgroup]],
    ushort lane             [[thread_index_in_simdgroup]])
{
    const uint k = cfg[0], n = cfg[1], t0 = tg.y * 16u, cnt = min(16u, cfg[2] - t0), row0 = tg.x * 32u;
    const ushort2 c = lane_at(lane);
    TILE_TENSORS(half)
    Rows src = dense_rows(x, k, t0, cnt, c);
    accumulate_q4(op, L, R, D, src, Q4Matrix(w, n, k), row0, sg, 4u, c);
    threadgroup float red[4][16][32];
    tile_to_threadgroup(D, red[sg], c);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint t = sg; t < cnt; t += 4u) y[ulong(t0 + t) * cfg[3] + row0 + lane] = sum4(red, t, lane);
}

kernel void m4_ssm_out(
    constant     uint  *cfg     [[buffer(0)]],
    device const uchar *w       [[buffer(1)]],
    device const float *gdn_raw [[buffer(2)]],
    device const float *gdn_rms [[buffer(3)]],
    device       float *y       [[buffer(4)]],
    uint2  tg               [[threadgroup_position_in_grid]],
    ushort sg               [[simdgroup_index_in_threadgroup]],
    ushort lane             [[thread_index_in_simdgroup]])
{
    const uint k = cfg[0], n = cfg[1], t0 = tg.y * 16u, cnt = min(16u, cfg[2] - t0), row0 = tg.x * 32u;
    const ushort2 c = lane_at(lane);
    TILE_TENSORS(half)
    GdnRows src;
    src.raw = gdn_raw + c.x;
    src.rms = gdn_rms;
    #pragma unroll
    for (ushort i = 0; i < 2; ++i) {
        uint r = uint(c.y) + 8u * i;
        src.t[i] = t0 + r;
        src.on[i] = r < cnt;
        src.inv[i] = 0.0f;
    }
    accumulate_q4(op, L, R, D, src, Q4Matrix(w, n, k), row0, sg, 4u, c);
    threadgroup float red[4][16][32];
    tile_to_threadgroup(D, red[sg], c);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint t = sg; t < cnt; t += 4u) y[ulong(t0 + t) * n + row0 + lane] = sum4(red, t, lane);
}

kernel void m4_swiglu(
    constant     uint  *cfg [[buffer(0)]],
    device const uchar *wg  [[buffer(1)]],
    device const uchar *wu  [[buffer(2)]],
    device const float *x   [[buffer(3)]],
    device       float *y   [[buffer(4)]],
    uint2  tg               [[threadgroup_position_in_grid]],
    ushort sg               [[simdgroup_index_in_threadgroup]],
    ushort lane             [[thread_index_in_simdgroup]])
{
    const uint k = cfg[0], n = cfg[1], t0 = tg.y * 16u, cnt = min(16u, cfg[2] - t0), row0 = tg.x * 32u;
    const uint y_stride = cfg[3], y_off = cfg[4];
    const ushort2 c = lane_at(lane);
    TILE_TENSORS(half)
    Rows src = dense_rows(x, k, t0, cnt, c);
    accumulate_q4(op, L, R, D, src, Q4Matrix(sg < 2 ? wg : wu, n, k), row0, sg & 1u, 2u, c);
    threadgroup float red[4][16][32];
    tile_to_threadgroup(D, red[sg], c);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint t = sg; t < cnt; t += 4u) y[ulong(t0 + t) * y_stride + y_off + row0 + lane] = swiglu4(red, t, lane);
}

kernel void m4_moe_gate_up(
    device const uchar *w_gate_exps  [[buffer(0)]],
    device const uchar *w_up_exps    [[buffer(1)]],
    device const uchar *w_gate_shexp [[buffer(2)]],
    device const uchar *w_up_shexp   [[buffer(3)]],
    device const float *cur          [[buffer(4)]],
    device const uint  *n_uniq       [[buffer(5)]],
    device const int   *u_exp        [[buffer(6)]],
    device const uint  *u_mask       [[buffer(7)]],
    device const uint  *u_slot       [[buffer(8)]],
    device       float *moe_act      [[buffer(9)]],
    uint2  tg                        [[threadgroup_position_in_grid]],
    ushort sg                        [[simdgroup_index_in_threadgroup]],
    ushort lane                      [[thread_index_in_simdgroup]])
{
    const uint u = tg.y;
    if (u >= n_uniq[0]) return;
    const int e = u_exp[u];
    const uint mask = u_mask[u], cnt = popcount(mask), row0 = tg.x * 32u;
    device const uchar *w = sg < 2 ? (e >= 0 ? w_gate_exps + ulong(e) * EXPERT_BYTES : w_gate_shexp)
                                   : (e >= 0 ? w_up_exps + ulong(e) * EXPERT_BYTES : w_up_shexp);
    TILE_TENSORS(half)
    const ushort2 c = lane_at(lane);
    Rows src;
    #pragma unroll
    for (ushort i = 0; i < 2; ++i) {
        uint r = uint(c.y) + 8u * i;
        src.on[i] = r < cnt;
        src.p[i] = cur + ulong(nth_set_bit(mask, r < cnt ? r : 0u)) * 2048u + c.x;
    }
    accumulate_q4(op, L, R, D, src, Q4Matrix(w, 512u, 2048u), row0, sg & 1u, 2u, c);
    threadgroup float red[4][16][32];
    tile_to_threadgroup(D, red[sg], c);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = sg; i < cnt; i += 4u) {
        uint tok = nth_set_bit(mask, i), slot = u_slot[u * MAX_NT + tok];
        moe_act[(ulong(tok) * 9u + slot) * 512u + row0 + lane] = swiglu4(red, i, lane);
    }
}

kernel void m4_moe_down(
    device const uchar *w_down_exps  [[buffer(0)]],
    device const uchar *w_down_shexp [[buffer(1)]],
    device const float *moe_act      [[buffer(2)]],
    device const uint  *n_uniq       [[buffer(3)]],
    device const int   *u_exp        [[buffer(4)]],
    device const uint  *u_mask       [[buffer(5)]],
    device const uint  *u_slot       [[buffer(6)]],
    device const float *top_w        [[buffer(7)]],
    device       float *moe_out      [[buffer(8)]],
    uint2  tg                        [[threadgroup_position_in_grid]],
    ushort sg                        [[simdgroup_index_in_threadgroup]],
    ushort lane                      [[thread_index_in_simdgroup]])
{
    const uint u = tg.y;
    if (u >= n_uniq[0]) return;
    const int e = u_exp[u];
    const uint mask = u_mask[u], cnt = popcount(mask), row0 = tg.x * 64u + (sg >> 1) * 32u;
    device const uchar *w = e >= 0 ? w_down_exps + ulong(e) * EXPERT_BYTES : w_down_shexp;
    TILE_TENSORS(half)
    const ushort2 c = lane_at(lane);
    Rows src;
    #pragma unroll
    for (ushort i = 0; i < 2; ++i) {
        uint r = uint(c.y) + 8u * i, tok = nth_set_bit(mask, r < cnt ? r : 0u);
        src.on[i] = r < cnt;
        src.p[i] = moe_act + (ulong(tok) * 9u + u_slot[u * MAX_NT + tok]) * 512u + c.x;
    }
    accumulate_q4(op, L, R, D, src, Q4Matrix(w, 2048u, 512u), row0, sg & 1u, 2u, c);
    threadgroup float red[4][16][32];
    tile_to_threadgroup(D, red[sg], c);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = sg & 1u; i < cnt; i += 2u) {
        uint tok = nth_set_bit(mask, i), slot = u_slot[u * MAX_NT + tok], s = sg & 2u;
        moe_out[(ulong(tok) * 9u + slot) * 2048u + row0 + lane] =
            (red[s][i][lane] + red[s + 1u][i][lane]) * top_w[ulong(tok) * 9u + slot];
    }
}

kernel void m4_pf_moe_gate_up(
    device const uchar *w_gate_exps [[buffer(0)]],
    device const uchar *w_up_exps   [[buffer(1)]],
    device const float *cur         [[buffer(2)]],
    device const uint  *b_tok       [[buffer(3)]],
    device const uint  *b_slot      [[buffer(4)]],
    device const uint4 *work_tiles  [[buffer(5)]],
    device       float *moe_act     [[buffer(6)]],
    uint2  tg                       [[threadgroup_position_in_grid]],
    ushort sg                       [[simdgroup_index_in_threadgroup]],
    ushort lane                     [[thread_index_in_simdgroup]])
{
    const uint4 wt = work_tiles[tg.y];
    const uint row0 = tg.x * 32u;
    const ushort2 c = lane_at(lane);
    device const uchar *w = (sg < 2 ? w_gate_exps : w_up_exps) + ulong(wt.x) * EXPERT_BYTES;
    threadgroup float red[4][16][32];
    for (uint f = 0; f < wt.z; f += 16u) {
        const uint off = wt.y + f, cnt = min(16u, wt.z - f);
        TILE_TENSORS(half)
        Rows src;
        #pragma unroll
        for (ushort i = 0; i < 2; ++i) {
            uint r = uint(c.y) + 8u * i;
            src.on[i] = r < cnt;
            src.p[i] = cur + ulong(b_tok[off + (r < cnt ? r : 0u)]) * 2048u + c.x;
        }
        accumulate_q4(op, L, R, D, src, Q4Matrix(w, 512u, 2048u), row0, sg & 1u, 2u, c);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        tile_to_threadgroup(D, red[sg], c);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = sg; i < cnt; i += 4u)
            moe_act[(ulong(b_tok[off + i]) * 9u + b_slot[off + i]) * 512u + row0 + lane] = swiglu4(red, i, lane);
    }
}

template <typename DT>
static inline void store_scaled(thread DT &D, thread const bool (&on)[2], thread const float (&scale)[2],
                                device float *a, device float *b) {
    if (on[0]) {
        *(device float4 *)a         = float4(D[0], D[1], D[2], D[3]) * scale[0];
        *(device float4 *)(a + 16u) = float4(D[8], D[9], D[10], D[11]) * scale[0];
    }
    if (on[1]) {
        *(device float4 *)b         = float4(D[4], D[5], D[6], D[7]) * scale[1];
        *(device float4 *)(b + 16u) = float4(D[12], D[13], D[14], D[15]) * scale[1];
    }
}

kernel void m4_pf_moe_down(
    device const uchar *w_down_exps [[buffer(0)]],
    device const float *moe_act     [[buffer(1)]],
    device const float *top_w       [[buffer(2)]],
    device const uint  *b_tok       [[buffer(3)]],
    device const uint  *b_slot      [[buffer(4)]],
    device const uint4 *work_tiles  [[buffer(5)]],
    device       float *moe_out     [[buffer(6)]],
    uint2  tg                       [[threadgroup_position_in_grid]],
    ushort sg                       [[simdgroup_index_in_threadgroup]],
    ushort lane                     [[thread_index_in_simdgroup]])
{
    const uint4 wt = work_tiles[tg.y];
    const uint row0 = tg.x * 64u + sg * 32u;
    const ushort2 c = lane_at(lane);
    device const uchar *w = w_down_exps + ulong(wt.x) * EXPERT_BYTES;
    for (uint f = 0; f < wt.z; f += 16u) {
        const uint off = wt.y + f, cnt = min(16u, wt.z - f);
        TILE_TENSORS(half)
        Rows src;
        ulong at[2];
        float scale[2];
        #pragma unroll
        for (ushort i = 0; i < 2; ++i) {
            uint r = uint(c.y) + 8u * i, b = off + (r < cnt ? r : 0u);
            at[i] = ulong(b_tok[b]) * 9u + b_slot[b];
            scale[i] = top_w[at[i]];
            src.on[i] = r < cnt;
            src.p[i] = moe_act + at[i] * 512u + c.x;
        }
        accumulate_q4(op, L, R, D, src, Q4Matrix(w, 2048u, 512u), row0, 0u, 1u, c);
        store_scaled(D, src.on, scale, moe_out + at[0] * 2048u + row0 + c.x, moe_out + at[1] * 2048u + row0 + c.x);
    }
}

kernel void m4_pf_shexp_down(
    constant     uint  &M       [[buffer(0)]],
    device const uchar *w_down  [[buffer(1)]],
    device const float *moe_act [[buffer(2)]],
    device const float *top_w   [[buffer(3)]],
    device       float *moe_out [[buffer(4)]],
    uint2  tg                   [[threadgroup_position_in_grid]],
    ushort sg                   [[simdgroup_index_in_threadgroup]],
    ushort lane                 [[thread_index_in_simdgroup]])
{
    const uint t0 = tg.y * 16u, cnt = min(16u, M - t0), row0 = tg.x * 64u + sg * 32u;
    const ushort2 c = lane_at(lane);
    TILE_TENSORS(half)
    Rows src;
    ulong at[2];
    float scale[2];
    #pragma unroll
    for (ushort i = 0; i < 2; ++i) {
        uint r = uint(c.y) + 8u * i;
        at[i] = ulong(t0 + (r < cnt ? r : 0u)) * 9u + 8u;
        scale[i] = top_w[at[i]];
        src.on[i] = r < cnt;
        src.p[i] = moe_act + at[i] * 512u + c.x;
    }
    accumulate_q4(op, L, R, D, src, Q4Matrix(w_down, 2048u, 512u), row0, 0u, 1u, c);
    store_scaled(D, src.on, scale, moe_out + at[0] * 2048u + row0 + c.x, moe_out + at[1] * 2048u + row0 + c.x);
}

kernel void m4_hc_down(
    constant     uint   *cfg    [[buffer(0)]],
    device const bfloat *w      [[buffer(1)]],
    device const float  *x_norm [[buffer(2)]],
    device       float  *part   [[buffer(3)]],
    uint3  tg                   [[threadgroup_position_in_grid]],
    ushort sg                   [[simdgroup_index_in_threadgroup]],
    ushort lane                 [[thread_index_in_simdgroup]])
{
    const uint n = cfg[0], t0 = tg.y * 16u, cnt = min(16u, cfg[1] - t0), stride = cfg[2];
    const uint row0 = tg.x * 32u, rows = min(32u, n - row0), chunk = 512u / HC_SPLITS;
    const ushort2 c = lane_at(lane);
    TILE_TENSORS(bfloat)
    Rows src = dense_rows(x_norm, 8192u, t0, cnt, c);
    accumulate_bf16(op, L, R, D, src, w + ulong(row0) * 8192u, rows, tg.z * chunk + sg, (tg.z + 1u) * chunk, 4u, c);
    threadgroup float red[4][16][32];
    tile_to_threadgroup(D, red[sg], c);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane < rows)
        for (uint t = sg; t < cnt; t += 4u)
            part[ulong(tg.z * stride + t0 + t) * HC_STRIDE + row0 + lane] = sum4(red, t, lane);
}

kernel void m4_hc_up_mix(
    constant     uint   *cfg    [[buffer(0)]],
    device const bfloat *w_up   [[buffer(1)]],
    device const float  *part   [[buffer(2)]],
    device const float  *x_norm [[buffer(3)]],
    device       float  *down   [[buffer(4)]],
    device       float  *cur    [[buffer(5)]],
    uint2  tg                   [[threadgroup_position_in_grid]],
    ushort tid                  [[thread_index_in_threadgroup]],
    ushort sg                   [[simdgroup_index_in_threadgroup]],
    ushort lane                 [[thread_index_in_simdgroup]])
{
    const uint t0 = tg.y * 16u, cnt = min(16u, cfg[1] - t0), stride = cfg[2], col0 = tg.x * 32u;
    const ushort2 c = lane_at(lane);
    if (tg.x == 0u && cfg[0] > 256u && tid < cnt * 4u) {
        const uint t = t0 + (tid >> 2), row = 256u + (tid & 3u);
        float s = 0.0f;
        #pragma unroll
        for (uint sp = 0; sp < HC_SPLITS; ++sp) s += part[ulong(sp * stride + t) * HC_STRIDE + row];
        down[ulong(t) * HC_STRIDE + row] = 0.25f * s;
    }
    TILE_TENSORS(bfloat)
    SiluPartRows src;
    src.part = part + c.x;
    src.stride = stride;
    #pragma unroll
    for (ushort i = 0; i < 2; ++i) {
        uint r = uint(c.y) + 8u * i;
        src.t[i] = t0 + r;
        src.on[i] = r < cnt;
    }
    accumulate_bf16(op, L, R, D, src, w_up + ulong(sg * 2048u + col0) * 256u, 32u, 0u, 16u, 1u, c);
    threadgroup float red[4][16][32];
    tile_to_threadgroup(D, red[sg], c);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint t = sg; t < cnt; t += 4u) {
        device const float *xn = x_norm + ulong(t0 + t) * 8192u + col0 + lane;
        float s = 0.0f;
        #pragma unroll
        for (uint st = 0; st < 4u; ++st) s += xn[st * 2048u] / (1.0f + exp(-red[st][t][lane]));
        cur[ulong(t0 + t) * 2048u + col0 + lane] = 0.25f * s;
    }
}
