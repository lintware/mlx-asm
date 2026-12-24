#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

constant constexpr uint MAX_NT = 16u;
constant constexpr uint HC_STRIDE = 268u;
constant constexpr ulong EXPERT_BYTES = 589824ul;
constant constexpr float HC_Q8_GAIN = 64.0f;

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

template <uint Splits>
struct SiluPartRows {
    device const float *part;
    uint stride;
    uint t[2];
    bool on[2];

    half4 at(ushort i, uint o) const {
        if (!on[i]) return half4(0.0h);
        float4 s = 0.0f;
        #pragma unroll
        for (uint sp = 0; sp < Splits; ++sp)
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

struct Bf16Block {
    typedef bfloat element;
    static constant constexpr float inverse_gain = 1.0f;
    static constant constexpr uint splits = 4u;
    device const bfloat *w;
    uint rows;

    Bf16Block(device const uchar *base, uint, uint k, uint row0, uint rows_)
        : w((device const bfloat *)base + ulong(row0) * k), rows(rows_) {}
    bfloat4 at(uint kt, uint r, uint x) const {
        return r < rows ? *(device const bfloat4 *)(w + (kt * rows + r) * 16u + x) : bfloat4(0.0bf);
    }
};

struct Q8Block {
    typedef half element;
    static constant constexpr float inverse_gain = 1.0f / HC_Q8_GAIN;
    static constant constexpr uint splits = 8u;
    device const char *q;
    device const half *d;
    uint rows;

    Q8Block(device const uchar *base, uint n, uint k, uint row0, uint rows_)
        : q((device const char *)base + ulong(row0) * k),
          d((device const half *)(base + ulong(n) * k) + ulong(row0) * (k >> 5)), rows(rows_) {}
    half4 at(uint kt, uint r, uint x) const {
        if (r >= rows) return half4(0.0h);
        return half4(*(device const char4 *)(q + (kt * rows + r) * 16u + x)) * d[(kt >> 1) * rows + r];
    }
};

template <typename OP, typename LT, typename RT, typename DT, typename S, typename W>
static inline void accumulate_block(thread OP &op, thread LT &L, thread RT &R, thread DT &D, thread const S &src,
                                    W w, uint k0, uint k_end, uint k_step, ushort2 c) {
    for (uint kt = k0; kt < k_end; kt += k_step) {
        #pragma unroll
        for (ushort j = 0; j < 4; ++j) {
            auto v = w.at(kt, c.y + 8u * j, c.x);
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

template <typename W>
static inline void hc_down(constant uint *cfg, device const uchar *w, device const float *x_norm, device float *part,
                           threadgroup float (&red)[4][16][32], uint3 tg, ushort sg, ushort lane)
{
    const uint n = cfg[0], t0 = tg.y * 16u, cnt = min(16u, cfg[1] - t0), stride = cfg[2];
    const uint row0 = tg.x * 32u, rows = min(32u, n - row0), chunk = 512u / W::splits;
    const ushort2 c = lane_at(lane);
    TILE_TENSORS(typename W::element)
    Rows src = dense_rows(x_norm, 8192u, t0, cnt, c);
    accumulate_block(op, L, R, D, src, W(w, n, 8192u, row0, rows), tg.z * chunk + sg, (tg.z + 1u) * chunk, 4u, c);
    tile_to_threadgroup(D, red[sg], c);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane < rows)
        for (uint t = sg; t < cnt; t += 4u)
            part[ulong(tg.z * stride + t0 + t) * HC_STRIDE + row0 + lane] = sum4(red, t, lane) * W::inverse_gain;
}

template <typename W>
static inline void hc_up_mix(constant uint *cfg, device const uchar *w_up, device const float *part,
                             device const float *x_norm, device float *down, device float *cur,
                             threadgroup float (&red)[4][16][32], uint2 tg, ushort tid, ushort sg, ushort lane)
{
    const uint t0 = tg.y * 16u, cnt = min(16u, cfg[1] - t0), stride = cfg[2], col0 = tg.x * 32u;
    const ushort2 c = lane_at(lane);
    if (tg.x == 0u && cfg[0] > 256u && tid < cnt * 4u) {
        const uint t = t0 + (tid >> 2), row = 256u + (tid & 3u);
        float s = 0.0f;
        #pragma unroll
        for (uint sp = 0; sp < W::splits; ++sp) s += part[ulong(sp * stride + t) * HC_STRIDE + row];
        down[ulong(t) * HC_STRIDE + row] = 0.25f * s;
    }
    TILE_TENSORS(typename W::element)
    SiluPartRows<W::splits> src;
    src.part = part + c.x;
    src.stride = stride;
    #pragma unroll
    for (ushort i = 0; i < 2; ++i) {
        uint r = uint(c.y) + 8u * i;
        src.t[i] = t0 + r;
        src.on[i] = r < cnt;
    }
    accumulate_block(op, L, R, D, src, W(w_up, 8192u, 256u, sg * 2048u + col0, 32u), 0u, 16u, 1u, c);
    tile_to_threadgroup(D, red[sg], c);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint t = sg; t < cnt; t += 4u) {
        device const float *xn = x_norm + ulong(t0 + t) * 8192u + col0 + lane;
        float s = 0.0f;
        #pragma unroll
        for (uint st = 0; st < 4u; ++st) s += xn[st * 2048u] / (1.0f + exp(-red[st][t][lane] * W::inverse_gain));
        cur[ulong(t0 + t) * 2048u + col0 + lane] = 0.25f * s;
    }
}

#define HC_KERNELS(SUFFIX, W) \
kernel void m4_hc_down##SUFFIX( \
    constant     uint  *cfg    [[buffer(0)]], \
    device const uchar *w      [[buffer(1)]], \
    device const float *x_norm [[buffer(2)]], \
    device       float *part   [[buffer(3)]], \
    uint3  tg                  [[threadgroup_position_in_grid]], \
    ushort sg                  [[simdgroup_index_in_threadgroup]], \
    ushort lane                [[thread_index_in_simdgroup]]) \
{ \
    threadgroup float red[4][16][32]; \
    hc_down<W>(cfg, w, x_norm, part, red, tg, sg, lane); \
} \
kernel void m4_hc_up_mix##SUFFIX( \
    constant     uint  *cfg    [[buffer(0)]], \
    device const uchar *w_up   [[buffer(1)]], \
    device const float *part   [[buffer(2)]], \
    device const float *x_norm [[buffer(3)]], \
    device       float *down   [[buffer(4)]], \
    device       float *cur    [[buffer(5)]], \
    uint2  tg                  [[threadgroup_position_in_grid]], \
    ushort tid                 [[thread_index_in_threadgroup]], \
    ushort sg                  [[simdgroup_index_in_threadgroup]], \
    ushort lane                [[thread_index_in_simdgroup]]) \
{ \
    threadgroup float red[4][16][32]; \
    hc_up_mix<W>(cfg, w_up, part, x_norm, down, cur, red, tg, tid, sg, lane); \
}

HC_KERNELS(, Bf16Block)
HC_KERNELS(_q8, Q8Block)

constexpr constant auto TILE_I8 = matmul2d_descriptor(16, 32, 16, false, true, false,
                                                      matmul2d_descriptor::mode::multiply_accumulate);
constexpr constant auto TILE_I8_SET = matmul2d_descriptor(16, 32, 16, false, true, false,
                                                          matmul2d_descriptor::mode::multiply);
constant constexpr ushort I8_FRAGMENTS = 2;

#define TILE_TENSORS_I8 \
    matmul2d<TILE_I8, execution_simdgroup> op; \
    auto L = op.get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>(); \
    auto R = op.get_right_input_cooperative_tensor<int8_t, int8_t, int32_t>(); \
    auto D0 = op.get_destination_cooperative_tensor<decltype(L), decltype(R), int32_t>(); \
    auto D1 = op.get_destination_cooperative_tensor<decltype(L), decltype(R), int32_t>();

struct TileSums {
    float v[I8_FRAGMENTS][16];
};

struct CodeRows {
    device const uint *q[I8_FRAGMENTS][2];
    device const float2 *s[I8_FRAGMENTS][2];
    bool on[I8_FRAGMENTS][2];

    template <typename LT>
    void load(thread LT &L, ushort f, uint o) const {
        #pragma unroll
        for (ushort i = 0; i < 2; ++i) {
            char4 v = on[f][i] ? as_type<char4>(q[f][i][o]) : char4(0);
            L[4 * i] = v.x; L[4 * i + 1] = v.y; L[4 * i + 2] = v.z; L[4 * i + 3] = v.w;
        }
    }
    float2 scale(ushort f, ushort i, uint g) const { return on[f][i] ? s[f][i][g] : float2(0.0f); }
};

template <typename RowOf>
static inline CodeRows code_rows(device const char *codes, device const float2 *scales, uint k, uint cnt, ushort2 c,
                                 RowOf row_of) {
    CodeRows src;
    #pragma unroll
    for (ushort f = 0; f < I8_FRAGMENTS; ++f) {
        #pragma unroll
        for (ushort i = 0; i < 2; ++i) {
            const uint r = f * 16u + c.y + 8u * i;
            const ulong row = row_of(r < cnt ? r : 0u);
            src.on[f][i] = r < cnt;
            src.q[f][i] = (device const uint *)(codes + row * k + c.x);
            src.s[f][i] = scales + row * (k >> 6);
        }
    }
    return src;
}

static inline char4 nibble_codes(ushort w) {
    uint x = w;
    x = (x | (x << 8)) & 0x00FF00FFu;
    return as_type<char4>((x | (x << 4)) & 0x0F0F0F0Fu);
}

static inline TileSums i8_tile(Q4Matrix w, thread const CodeRows &src, bool second, uint row0, uint g0, uint gstep, ushort2 c) {
    TILE_TENSORS_I8
    matmul2d<TILE_I8_SET, execution_simdgroup> op_set;
    TileSums out;
    #pragma unroll
    for (ushort e = 0; e < 16; ++e) { out.v[0][e] = 0.0f; out.v[1][e] = 0.0f; }
    const uint ng = w.k >> 6, ch = c.x >> 2;
    device const half2 *dm = w.dm + ulong(row0 >> 5) * (w.k >> 1) + c.x;
    for (uint g = g0; g < ng; g += gstep) {
        ushort4 nib[4];
        #pragma unroll
        for (ushort j = 0; j < 4; ++j) nib[j] = w.nibbles(row0 + c.y + 8u * j, g, ch);
        #pragma unroll
        for (ushort t = 0; t < 4; ++t) {
            #pragma unroll
            for (ushort j = 0; j < 4; ++j) {
                char4 v = nibble_codes(nib[j][t]);
                R[4 * j] = v.x; R[4 * j + 1] = v.y; R[4 * j + 2] = v.z; R[4 * j + 3] = v.w;
            }
            const uint o = g * 16u + t * 4u;
            src.load(L, 0, o);
            if (t == 0) op_set.run(L, R, D0); else op.run(L, R, D0);
            if (second) {
                src.load(L, 1, o);
                if (t == 0) op_set.run(L, R, D1); else op.run(L, R, D1);
            }
        }
        const half4 lo = *(device const half4 *)(dm + g * 32u), lo2 = *(device const half4 *)(dm + g * 32u + 2u);
        const half4 hi = *(device const half4 *)(dm + g * 32u + 16u), hi2 = *(device const half4 *)(dm + g * 32u + 18u);
        const float4 d[2] = {float4(half4(lo.xz, lo2.xz)), float4(half4(hi.xz, hi2.xz))};
        const float4 m[2] = {float4(half4(lo.yw, lo2.yw)), float4(half4(hi.yw, hi2.yw))};
        #pragma unroll
        for (ushort h = 0; h < 2; ++h) {
            #pragma unroll
            for (ushort i = 0; i < 2; ++i) {
                const ushort b = h * 8 + i * 4;
                const float2 s0 = src.scale(0, i, g);
                const float4 a0 = float4(int4(D0[b], D0[b + 1], D0[b + 2], D0[b + 3]));
                const float4 y0 = fma(d[h] * s0.x, a0, m[h] * s0.y);
                out.v[0][b] += y0.x; out.v[0][b + 1] += y0.y; out.v[0][b + 2] += y0.z; out.v[0][b + 3] += y0.w;
                if (second) {
                    const float2 s1 = src.scale(1, i, g);
                    const float4 a1 = float4(int4(D1[b], D1[b + 1], D1[b + 2], D1[b + 3]));
                    const float4 y1 = fma(d[h] * s1.x, a1, m[h] * s1.y);
                    out.v[1][b] += y1.x; out.v[1][b + 1] += y1.y; out.v[1][b + 2] += y1.z; out.v[1][b + 3] += y1.w;
                }
            }
        }
    }
    return out;
}

template <typename Store>
static inline void for_each_output(uint cnt, ushort2 c, Store store) {
    #pragma unroll
    for (ushort f = 0; f < I8_FRAGMENTS; ++f) {
        #pragma unroll
        for (ushort e = 0; e < 16; ++e) {
            const uint r = f * 16u + c.y + (e / 4 % 2) * 8u;
            if (r < cnt) store(f, e, r, c.x + (e / 8) * 16u + e % 4);
        }
    }
}

kernel void m4_layout_probe_i8(
    device uint *bad [[buffer(0)]],
    ushort lane      [[thread_index_in_simdgroup]],
    ushort width     [[threads_per_simdgroup]])
{
    TILE_TENSORS_I8
    ushort2 c = lane_at(lane);
    uint n = (width != 32 || L.get_capacity() != 8 || R.get_capacity() != 16 || D0.get_capacity() != 16 || D1.get_capacity() != 16) ? 1u : 0u;
    for (ushort e = 0; e < 8; ++e) {
        auto i = L.get_multidimensional_index(e);
        n += (int(i[0]) != c.x + e % 4 || int(i[1]) != c.y + (e / 4) * 8);
    }
    for (ushort e = 0; e < 16; ++e) {
        auto i = R.get_multidimensional_index(e);
        n += (int(i[0]) != c.x + e % 4 || int(i[1]) != c.y + (e / 4) * 8);
    }
    for (ushort e = 0; e < 16; ++e) {
        auto i = D0.get_multidimensional_index(e);
        n += (int(i[0]) != c.x + (e / 8) * 16 + e % 4 || int(i[1]) != c.y + (e / 4 % 2) * 8);
    }
    bad[lane] = n;
}

kernel void m4_i8_quantize(
    constant     uint   *cfg    [[buffer(0)]],
    device const float  *x      [[buffer(1)]],
    device       char   *codes  [[buffer(2)]],
    device       float2 *scales [[buffer(3)]],
    uint tid                    [[thread_position_in_grid]])
{
    if (tid >= cfg[0]) return;
    device const float4 *in = (device const float4 *)(x + ulong(tid) * 64u);
    device char4 *out = (device char4 *)(codes + ulong(tid) * 64u);
    float4 peak4 = 0.0f;
    #pragma unroll
    for (ushort i = 0; i < 16; ++i) peak4 = max(peak4, fabs(in[i]));
    const float peak = max(max(peak4.x, peak4.y), max(peak4.z, peak4.w));
    const float inverse = peak > 0x1p-100f ? 127.0f / peak : 0.0f, step = peak > 0x1p-100f ? peak / 127.0f : 0.0f;
    int4 total = 0;
    #pragma unroll
    for (ushort i = 0; i < 16; ++i) {
        const int4 q = int4(clamp(rint(in[i] * inverse), -127.0f, 127.0f));
        out[i] = char4(q);
        total += q;
    }
    scales[tid] = float2(step, step * float(total.x + total.y + total.z + total.w));
}

kernel void m4_i8_gemm(
    constant     uint   *cfg    [[buffer(0)]],
    device const uchar  *w      [[buffer(1)]],
    device const char   *codes  [[buffer(2)]],
    device const float2 *scales [[buffer(3)]],
    device       float  *y      [[buffer(4)]],
    uint2  tg                   [[threadgroup_position_in_grid]],
    ushort sg                   [[simdgroup_index_in_threadgroup]],
    ushort lane                 [[thread_index_in_simdgroup]])
{
    const uint k = cfg[0], n = cfg[1], t0 = tg.y * 32u, cnt = min(32u, cfg[2] - t0), row0 = (tg.x * 4u + sg) * 32u;
    if (row0 >= n) return;
    const ushort2 c = lane_at(lane);
    const CodeRows src = code_rows(codes, scales, k, cnt, c, [=](uint r) { return ulong(t0 + r); });
    const TileSums sums = i8_tile(Q4Matrix(w, n, k), src, cnt > 16u, row0, 0u, 1u, c);
    for_each_output(cnt, c, [&](ushort f, ushort e, uint r, uint col) {
        y[ulong(t0 + r) * n + row0 + col] = sums.v[f][e];
    });
}

kernel void m4_i8_swiglu(
    constant     uint   *cfg    [[buffer(0)]],
    device const uchar  *wg     [[buffer(1)]],
    device const uchar  *wu     [[buffer(2)]],
    device const char   *codes  [[buffer(3)]],
    device const float2 *scales [[buffer(4)]],
    device       float  *y      [[buffer(5)]],
    uint2  tg                   [[threadgroup_position_in_grid]],
    ushort sg                   [[simdgroup_index_in_threadgroup]],
    ushort lane                 [[thread_index_in_simdgroup]])
{
    const uint k = cfg[0], n = cfg[1], t0 = tg.y * 32u, cnt = min(32u, cfg[2] - t0), row0 = (tg.x * 4u + sg) * 32u;
    const uint y_stride = cfg[3], y_off = cfg[4];
    if (row0 >= n) return;
    const ushort2 c = lane_at(lane);
    const CodeRows src = code_rows(codes, scales, k, cnt, c, [=](uint r) { return ulong(t0 + r); });
    const TileSums gate = i8_tile(Q4Matrix(wg, n, k), src, cnt > 16u, row0, 0u, 1u, c);
    const TileSums up = i8_tile(Q4Matrix(wu, n, k), src, cnt > 16u, row0, 0u, 1u, c);
    for_each_output(cnt, c, [&](ushort f, ushort e, uint r, uint col) {
        y[ulong(t0 + r) * y_stride + y_off + row0 + col] = swiglu(gate.v[f][e], up.v[f][e]);
    });
}

kernel void m4_i8_moe_gate_up(
    device const uchar  *w_gate_exps [[buffer(0)]],
    device const uchar  *w_up_exps   [[buffer(1)]],
    device const char   *codes       [[buffer(2)]],
    device const uint   *b_tok       [[buffer(3)]],
    device const uint   *b_slot      [[buffer(4)]],
    device const uint4  *work_tiles  [[buffer(5)]],
    device       float  *moe_act     [[buffer(6)]],
    device const float2 *scales      [[buffer(7)]],
    uint2  tg                        [[threadgroup_position_in_grid]],
    ushort sg                        [[simdgroup_index_in_threadgroup]],
    ushort lane                      [[thread_index_in_simdgroup]])
{
    const uint4 wt = work_tiles[tg.y];
    const uint row0 = tg.x * 32u;
    const ushort2 c = lane_at(lane);
    device const uchar *w = (sg < 2 ? w_gate_exps : w_up_exps) + ulong(wt.x) * EXPERT_BYTES;
    threadgroup float red[4][32][32];
    for (uint first = 0; first < wt.z; first += 32u) {
        const uint off = wt.y + first, cnt = min(32u, wt.z - first);
        const CodeRows src = code_rows(codes, scales, 2048u, cnt, c, [=](uint r) { return ulong(b_tok[off + r]); });
        const TileSums sums = i8_tile(Q4Matrix(w, 512u, 2048u), src, cnt > 16u, row0, sg & 1u, 2u, c);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for_each_output(cnt, c, [&](ushort f, ushort e, uint r, uint col) { red[sg][r][col] = sums.v[f][e]; });
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = sg; i < cnt; i += 4u)
            moe_act[(ulong(b_tok[off + i]) * 9u + b_slot[off + i]) * 512u + row0 + lane] =
                swiglu(red[0][i][lane] + red[1][i][lane], red[2][i][lane] + red[3][i][lane]);
    }
}

kernel void m4_i8_moe_down(
    device const uchar  *w_down_exps [[buffer(0)]],
    device const char   *codes       [[buffer(1)]],
    device const float  *top_w       [[buffer(2)]],
    device const uint   *b_tok       [[buffer(3)]],
    device const uint   *b_slot      [[buffer(4)]],
    device const uint4  *work_tiles  [[buffer(5)]],
    device       float  *moe_out     [[buffer(6)]],
    device const float2 *scales      [[buffer(7)]],
    uint2  tg                        [[threadgroup_position_in_grid]],
    ushort sg                        [[simdgroup_index_in_threadgroup]],
    ushort lane                      [[thread_index_in_simdgroup]])
{
    const uint4 wt = work_tiles[tg.y];
    const uint row0 = tg.x * 64u + sg * 32u;
    const ushort2 c = lane_at(lane);
    device const uchar *w = w_down_exps + ulong(wt.x) * EXPERT_BYTES;
    for (uint first = 0; first < wt.z; first += 32u) {
        const uint off = wt.y + first, cnt = min(32u, wt.z - first);
        const auto slot_of = [=](uint r) { return ulong(b_tok[off + r]) * 9u + b_slot[off + r]; };
        const CodeRows src = code_rows(codes, scales, 512u, cnt, c, slot_of);
        const TileSums sums = i8_tile(Q4Matrix(w, 2048u, 512u), src, cnt > 16u, row0, 0u, 1u, c);
        for_each_output(cnt, c, [&](ushort f, ushort e, uint r, uint col) {
            const ulong at = slot_of(r);
            moe_out[at * 2048u + row0 + col] = sums.v[f][e] * top_w[at];
        });
    }
}

kernel void m4_i8_shexp_down(
    constant     uint   &M       [[buffer(0)]],
    device const uchar  *w_down  [[buffer(1)]],
    device const char   *codes   [[buffer(2)]],
    device const float  *top_w   [[buffer(3)]],
    device       float  *moe_out [[buffer(4)]],
    device const float2 *scales  [[buffer(5)]],
    uint2  tg                    [[threadgroup_position_in_grid]],
    ushort sg                    [[simdgroup_index_in_threadgroup]],
    ushort lane                  [[thread_index_in_simdgroup]])
{
    const uint t0 = tg.y * 32u, cnt = min(32u, M - t0), row0 = tg.x * 64u + sg * 32u;
    const ushort2 c = lane_at(lane);
    const auto slot_of = [=](uint r) { return ulong(t0 + r) * 9u + 8u; };
    const CodeRows src = code_rows(codes, scales, 512u, cnt, c, slot_of);
    const TileSums sums = i8_tile(Q4Matrix(w_down, 2048u, 512u), src, cnt > 16u, row0, 0u, 1u, c);
    for_each_output(cnt, c, [&](ushort f, ushort e, uint r, uint col) {
        const ulong at = slot_of(r);
        moe_out[at * 2048u + row0 + col] = sums.v[f][e] * top_w[at];
    });
}
