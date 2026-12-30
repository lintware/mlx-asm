#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

constant bool FC_ALIGNED_W [[function_constant(0)]];
constant bool FC_ALIGNED_BF16_S [[function_constant(1)]];

constexpr constant auto TILE = matmul2d_descriptor(16, 32, 16, false, true, false,
                                                   matmul2d_descriptor::mode::multiply_accumulate);

#define TILE_TENSORS \
    matmul2d<TILE, execution_simdgroup> op; \
    auto L = op.get_left_input_cooperative_tensor<half, half, float>(); \
    auto R = op.get_right_input_cooperative_tensor<half, half, float>(); \
    auto D = op.get_destination_cooperative_tensor<decltype(L), decltype(R), float>();

static inline ushort2 lane_at(ushort l) {
    return ushort2(((l >> 3) & 1) * 8 + (l & 1) * 4, ((l >> 4) & 1) * 4 + ((l >> 1) & 3));
}

static inline float swiglu(float g, float u) {
    return (g / (1.0f + exp(-g))) * u;
}

static inline ushort gl4_ld_u16_ua(device const uchar *p) {
    packed_uchar2 b = *(device const packed_uchar2 *)p;
    return ushort(b[0]) | (ushort(b[1]) << 8u);
}

static inline uint gl4_ld_u32_ua(device const uchar *p) {
    packed_uchar4 b = *(device const packed_uchar4 *)p;
    return uint(b[0]) | (uint(b[1]) << 8u) | (uint(b[2]) << 16u) | (uint(b[3]) << 24u);
}

static inline half gl4_read_h(device const uchar *buf, ulong idx, uint dtype) {
    if (FC_ALIGNED_BF16_S && dtype == 0u) {
        ushort u = ((device const ushort *)buf)[idx];
        return half(as_type<float>(uint(u) << 16u));
    }
    if (dtype == 0u) {
        ushort u = gl4_ld_u16_ua(buf + (idx << 1));
        return half(as_type<float>(uint(u) << 16u));
    }
    if (dtype == 1u) {
        ushort u = FC_ALIGNED_BF16_S ? ((device const ushort *)buf)[idx] : gl4_ld_u16_ua(buf + (idx << 1));
        return as_type<half>(u);
    }
    return half(as_type<float>(gl4_ld_u32_ua(buf + (idx << 2))));
}

static inline float gl4_read_f(device const uchar *buf, ulong idx, uint dtype) {
    if (FC_ALIGNED_BF16_S && dtype == 0u) {
        ushort u = ((device const ushort *)buf)[idx];
        return as_type<float>(uint(u) << 16u);
    }
    if (dtype == 0u) {
        ushort u = gl4_ld_u16_ua(buf + (idx << 1));
        return as_type<float>(uint(u) << 16u);
    }
    if (dtype == 1u) {
        ushort u = FC_ALIGNED_BF16_S ? ((device const ushort *)buf)[idx] : gl4_ld_u16_ua(buf + (idx << 1));
        return float(as_type<half>(u));
    }
    return as_type<float>(gl4_ld_u32_ua(buf + (idx << 2)));
}

static inline half4 decode4(ushort w, half2 sm) {
    const ushort4 v = ushort4(w << 6, w << 2, w >> 2, w >> 6) & 0x03C0;
    return fma(as_type<half4>(v | 0x3C00) - 1.0h, half4(sm.x), half4(sm.y));
}

struct Rows {
    device const half *p[2];
    bool on[2];

    half4 at(ushort i, uint o) const {
        return on[i] ? *(device const half4 *)(p[i] + o) : half4(0.0h);
    }
};

static inline Rows token_rows(device const half *x, uint k, uint t0, uint cnt, ushort2 c) {
    Rows s;
    #pragma unroll
    for (ushort i = 0; i < 2; ++i) {
        const uint r = uint(c.y) + 8u * i;
        s.on[i] = r < cnt;
        s.p[i] = x + ulong(t0 + (r < cnt ? r : 0u)) * k + c.x;
    }
    return s;
}

template <typename LT>
static inline void load_left(thread LT &L, thread const Rows &src, uint o) {
    const half4 a = src.at(0, o), b = src.at(1, o);
    L[0] = a.x; L[1] = a.y; L[2] = a.z; L[3] = a.w;
    L[4] = b.x; L[5] = b.y; L[6] = b.z; L[7] = b.w;
}

struct Af4Matrix {
    device const uchar *w;
    device const uchar *s;
    device const uchar *b;
    uint n;
    uint k;
    uint dtype;

    Af4Matrix(device const uchar *w_, device const uchar *s_, device const uchar *b_,
              uint n_, uint k_, uint dtype_)
        : w(w_), s(s_), b(b_), n(n_), k(k_), dtype(dtype_) {}

    ushort4 nibbles(uint r, uint g, uint ch) const {
        const uint rr = min(r, n - 1u);
        if (FC_ALIGNED_W) {
            device const ushort *p = ((device const ushort *)w) + ulong(rr) * (k >> 2) + g * 16u + ch;
            return ushort4(p[0], p[4], p[8], p[12]);
        }
        device const uchar *bp = w + ulong(rr) * (k >> 1) + g * 32u + ch * 2u;
        return ushort4(gl4_ld_u16_ua(bp), gl4_ld_u16_ua(bp + 8u),
                       gl4_ld_u16_ua(bp + 16u), gl4_ld_u16_ua(bp + 24u));
    }

    half2 scale(uint r, uint g) const {
        const ulong idx = ulong(min(r, n - 1u)) * (k >> 6) + g;
        const half d = gl4_read_h(s, idx, dtype);
        const half m = gl4_read_h(b, idx, dtype);
        return half2(d * 16.0h, m);
    }

    float2 scale_f(uint r, uint g) const {
        const ulong idx = ulong(min(r, n - 1u)) * (k >> 6) + g;
        return float2(gl4_read_f(s, idx, dtype), gl4_read_f(b, idx, dtype));
    }
};

struct Fq4Matrix {
    device const uchar *w;
    device const uchar *s;
    device const uchar *o;
    uint n;
    uint k;
    uint gs_chunks;
    uint n_groups;

    Fq4Matrix(device const uchar *w_, device const uchar *s_, device const uchar *o_,
              uint n_, uint k_, uint group_size_)
        : w(w_), s(s_), o(o_), n(n_), k(k_),
          gs_chunks(group_size_ >> 6), n_groups(k_ / group_size_) {}

    ushort4 nibbles(uint r, uint g, uint ch) const {
        const uint rr = min(r, n - 1u);
        if (FC_ALIGNED_W) {
            device const ushort *p = ((device const ushort *)w) + ulong(rr) * (k >> 2) + g * 16u + ch;
            return ushort4(p[0], p[4], p[8], p[12]);
        }
        device const uchar *bp = w + ulong(rr) * (k >> 1) + g * 32u + ch * 2u;
        return ushort4(gl4_ld_u16_ua(bp), gl4_ld_u16_ua(bp + 8u),
                       gl4_ld_u16_ua(bp + 16u), gl4_ld_u16_ua(bp + 24u));
    }

    half2 scale(uint r, uint g) const {
        const ulong idx = ulong(min(r, n - 1u)) * n_groups + (g / gs_chunks);
        const half d = gl4_read_h(s, idx, 1u);
        const half off = gl4_read_h(o, idx, 1u);
        return half2(d * 16.0h, off * d);
    }
};

struct Af8Matrix {
    device const uchar *w;
    device const uchar *s;
    device const uchar *b;
    uint n;
    uint k;
    uint dtype;

    Af8Matrix(device const uchar *w_, device const uchar *s_, device const uchar *b_,
              uint n_, uint k_, uint dtype_)
        : w(w_), s(s_), b(b_), n(n_), k(k_), dtype(dtype_) {}

    float2 scale_f(uint r, uint g) const {
        const ulong idx = ulong(min(r, n - 1u)) * (k >> 6) + g;
        return float2(gl4_read_f(s, idx, dtype), gl4_read_f(b, idx, dtype));
    }

    half4 load4(uint r, uint k_off, float2 dm) const {
        const uint rr = min(r, n - 1u);
        device const uchar *bp = w + ulong(rr) * k + k_off;
        packed_uchar4 q = *(device const packed_uchar4 *)bp;
        return half4(fma(float4(q[0], q[1], q[2], q[3]), dm.x, dm.y));
    }
};

template <typename OP, typename LT, typename RT, typename DT, typename Mat>
static inline void accumulate_4b(thread OP &op, thread LT &L, thread RT &R, thread DT &D,
                                 thread const Rows &src, Mat w, uint row0, uint first, uint step, ushort2 c) {
    const uint groups = w.k >> 6, ch = c.x >> 2;
    for (uint g = first; g < groups; g += step) {
        ushort4 nib[4];
        half2 sm[4];
        #pragma unroll
        for (ushort j = 0; j < 4; ++j) {
            const uint r = row0 + c.y + 8u * j;
            nib[j] = w.nibbles(r, g, ch);
            sm[j] = w.scale(r, g);
        }
        #pragma unroll
        for (ushort t = 0; t < 4; ++t) {
            #pragma unroll
            for (ushort j = 0; j < 4; ++j) {
                const half4 v = decode4(nib[j][t], sm[j]);
                R[4 * j] = v.x; R[4 * j + 1] = v.y; R[4 * j + 2] = v.z; R[4 * j + 3] = v.w;
            }
            load_left(L, src, g * 64u + t * 16u);
            op.run(L, R, D);
        }
    }
}

template <typename OP, typename LT, typename RT, typename DT>
static inline void accumulate_8b(thread OP &op, thread LT &L, thread RT &R, thread DT &D,
                                 thread const Rows &src, Af8Matrix w, uint row0, uint first, uint step, ushort2 c) {
    const uint groups = w.k >> 6;
    for (uint g = first; g < groups; g += step) {
        float2 dm[4];
        #pragma unroll
        for (ushort j = 0; j < 4; ++j) dm[j] = w.scale_f(row0 + c.y + 8u * j, g);
        #pragma unroll
        for (ushort t = 0; t < 4; ++t) {
            const uint ko = g * 64u + t * 16u;
            #pragma unroll
            for (ushort j = 0; j < 4; ++j) {
                const half4 v = w.load4(row0 + c.y + 8u * j, ko + c.x, dm[j]);
                R[4 * j] = v.x; R[4 * j + 1] = v.y; R[4 * j + 2] = v.z; R[4 * j + 3] = v.w;
            }
            load_left(L, src, ko);
            op.run(L, R, D);
        }
    }
}

template <typename OP, typename LT, typename RT, typename DT>
static inline void accumulate_bf16(thread OP &op, thread LT &L, thread RT &R, thread DT &D,
                                   thread const Rows &src, device const uchar *w, uint n, uint k,
                                   uint row0, uint first, uint step, ushort2 c) {
    const uint blocks = k >> 4;
    for (uint b = first; b < blocks; b += step) {
        const uint ko = b * 16u;
        #pragma unroll
        for (ushort j = 0; j < 4; ++j) {
            const uint rr = min(row0 + c.y + 8u * j, n - 1u);
            half4 v;
            if (FC_ALIGNED_W) {
                ushort4 u = *(device const ushort4 *)(w + (ulong(rr) * k + ko + c.x) * 2u);
                v = half4(as_type<float4>(uint4(u.x, u.y, u.z, u.w) << 16u));
            } else {
                device const uchar *bp = w + (ulong(rr) * k + ko + c.x) * 2u;
                ushort u0 = gl4_ld_u16_ua(bp);
                ushort u1 = gl4_ld_u16_ua(bp + 2u);
                ushort u2 = gl4_ld_u16_ua(bp + 4u);
                ushort u3 = gl4_ld_u16_ua(bp + 6u);
                v = half4(as_type<float4>(uint4(u0, u1, u2, u3) << 16u));
            }
            R[4 * j] = v.x; R[4 * j + 1] = v.y; R[4 * j + 2] = v.z; R[4 * j + 3] = v.w;
        }
        load_left(L, src, ko);
        op.run(L, R, D);
    }
}

template <typename DT>
static inline void clear_tile(thread DT &D) {
    #pragma unroll
    for (ushort e = 0; e < 16; ++e) D[e] = 0.0f;
}

template <typename DT>
static inline void tile_to_threadgroup(thread DT &D, threadgroup float (&red)[16][32], ushort2 c) {
    #pragma unroll
    for (ushort e = 0; e < 16; ++e) red[c.y + (e / 4 % 2) * 8][c.x + (e / 8) * 16 + e % 4] = D[e];
}

static inline float sum4(threadgroup const float (&red)[4][16][32], uint t, ushort lane) {
    return (red[0][t][lane] + red[1][t][lane]) + (red[2][t][lane] + red[3][t][lane]);
}

kernel void gl4_layout_probe(
    device uint *bad [[buffer(0)]],
    ushort lane      [[thread_index_in_simdgroup]],
    ushort width     [[threads_per_simdgroup]])
{
    TILE_TENSORS
    const ushort2 c = lane_at(lane);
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

kernel void gl4_af4_gemm(
    constant     uint  *cfg [[buffer(0)]],
    device const uchar *W   [[buffer(1)]],
    device const uchar *S   [[buffer(2)]],
    device const uchar *B   [[buffer(3)]],
    device const half  *x   [[buffer(4)]],
    device       float *y   [[buffer(5)]],
    uint2  tg               [[threadgroup_position_in_grid]],
    ushort sg               [[simdgroup_index_in_threadgroup]],
    ushort lane             [[thread_index_in_simdgroup]])
{
    const uint k = cfg[0], n = cfg[1], m = cfg[2], dtype = cfg[3], add_res = cfg[4];
    const uint t0 = tg.y * 16u, cnt = min(16u, m - t0), row0 = tg.x * 32u;
    const ushort2 c = lane_at(lane);
    TILE_TENSORS
    clear_tile(D);
    accumulate_4b(op, L, R, D, token_rows(x, k, t0, cnt, c), Af4Matrix(W, S, B, n, k, dtype), row0, sg, 4u, c);
    threadgroup float red[4][16][32];
    tile_to_threadgroup(D, red[sg], c);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (row0 + lane >= n) return;
    for (uint t = sg; t < cnt; t += 4u) {
        const float v = sum4(red, t, lane);
        if (add_res) y[ulong(t0 + t) * n + row0 + lane] += v;
        else y[ulong(t0 + t) * n + row0 + lane] = v;
    }
}

kernel void gl4_af4_qkvg(
    constant     uint  *cfg [[buffer(0)]],
    device const uchar *Wq  [[buffer(1)]],
    device const uchar *Sq  [[buffer(2)]],
    device const uchar *Bq  [[buffer(3)]],
    device const uchar *Wk  [[buffer(4)]],
    device const uchar *Sk  [[buffer(5)]],
    device const uchar *Bk  [[buffer(6)]],
    device const uchar *Wv  [[buffer(7)]],
    device const uchar *Sv  [[buffer(8)]],
    device const uchar *Bv  [[buffer(9)]],
    device const uchar *Wg  [[buffer(10)]],
    device const uchar *Sg  [[buffer(11)]],
    device const uchar *Bg  [[buffer(12)]],
    device const half  *x   [[buffer(13)]],
    device       float *yq  [[buffer(14)]],
    device       float *yk  [[buffer(15)]],
    device       float *yv  [[buffer(16)]],
    device       float *yg  [[buffer(17)]],
    uint2  tg               [[threadgroup_position_in_grid]],
    ushort sg               [[simdgroup_index_in_threadgroup]],
    ushort lane             [[thread_index_in_simdgroup]])
{
    const uint k = cfg[0], q_dim = cfg[1], kv_dim = cfg[2], m = cfg[3], dtype = cfg[4];
    const uint g_row = tg.x * 32u;
    const uint t0 = tg.y * 16u, cnt = min(16u, m - t0);
    device const uchar *W = Wg, *S = Sg, *B = Bg;
    device float *Y = yg;
    uint row0 = g_row - q_dim - kv_dim * 2u, n = q_dim;
    if (g_row < q_dim) {
        W = Wq; S = Sq; B = Bq; Y = yq; row0 = g_row; n = q_dim;
    } else if (g_row < q_dim + kv_dim) {
        W = Wk; S = Sk; B = Bk; Y = yk; row0 = g_row - q_dim; n = kv_dim;
    } else if (g_row < q_dim + kv_dim * 2u) {
        W = Wv; S = Sv; B = Bv; Y = yv; row0 = g_row - q_dim - kv_dim; n = kv_dim;
    }
    const ushort2 c = lane_at(lane);
    TILE_TENSORS
    clear_tile(D);
    accumulate_4b(op, L, R, D, token_rows(x, k, t0, cnt, c), Af4Matrix(W, S, B, n, k, dtype), row0, sg, 4u, c);
    threadgroup float red[4][16][32];
    tile_to_threadgroup(D, red[sg], c);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (row0 + lane >= n) return;
    for (uint t = sg; t < cnt; t += 4u) Y[ulong(t0 + t) * n + row0 + lane] = sum4(red, t, lane);
}

kernel void gl4_af4_swiglu(
    constant     uint  *cfg [[buffer(0)]],
    device const uchar *Wg  [[buffer(1)]],
    device const uchar *Sg  [[buffer(2)]],
    device const uchar *Bg  [[buffer(3)]],
    device const uchar *Wu  [[buffer(4)]],
    device const uchar *Su  [[buffer(5)]],
    device const uchar *Bu  [[buffer(6)]],
    device const half  *x   [[buffer(7)]],
    device       half  *y   [[buffer(8)]],
    uint2  tg               [[threadgroup_position_in_grid]],
    ushort sg               [[simdgroup_index_in_threadgroup]],
    ushort lane             [[thread_index_in_simdgroup]])
{
    const uint k = cfg[0], n = cfg[1], m = cfg[2], dtype = cfg[3];
    const uint t0 = tg.y * 16u, cnt = min(16u, m - t0), row0 = tg.x * 32u;
    const ushort2 c = lane_at(lane);
    TILE_TENSORS
    clear_tile(D);
    Af4Matrix w = (sg < 2) ? Af4Matrix(Wg, Sg, Bg, n, k, dtype) : Af4Matrix(Wu, Su, Bu, n, k, dtype);
    accumulate_4b(op, L, R, D, token_rows(x, k, t0, cnt, c), w, row0, sg & 1u, 2u, c);
    threadgroup float red[4][16][32];
    tile_to_threadgroup(D, red[sg], c);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (row0 + lane >= n) return;
    for (uint t = sg; t < cnt; t += 4u) {
        y[ulong(t0 + t) * n + row0 + lane] = half(swiglu(red[0][t][lane] + red[1][t][lane],
                                                         red[2][t][lane] + red[3][t][lane]));
    }
}

kernel void gl4_af8_gemm(
    constant     uint  *cfg [[buffer(0)]],
    device const uchar *W   [[buffer(1)]],
    device const uchar *S   [[buffer(2)]],
    device const uchar *B   [[buffer(3)]],
    device const half  *x   [[buffer(4)]],
    device       float *y   [[buffer(5)]],
    uint2  tg               [[threadgroup_position_in_grid]],
    ushort sg               [[simdgroup_index_in_threadgroup]],
    ushort lane             [[thread_index_in_simdgroup]])
{
    const uint k = cfg[0], n = cfg[1], m = cfg[2], dtype = cfg[3], add_res = cfg[4];
    const uint t0 = tg.y * 16u, cnt = min(16u, m - t0), row0 = tg.x * 32u;
    const ushort2 c = lane_at(lane);
    TILE_TENSORS
    clear_tile(D);
    accumulate_8b(op, L, R, D, token_rows(x, k, t0, cnt, c), Af8Matrix(W, S, B, n, k, dtype), row0, sg, 4u, c);
    threadgroup float red[4][16][32];
    tile_to_threadgroup(D, red[sg], c);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (row0 + lane >= n) return;
    for (uint t = sg; t < cnt; t += 4u) {
        const float v = sum4(red, t, lane);
        if (add_res) y[ulong(t0 + t) * n + row0 + lane] += v;
        else y[ulong(t0 + t) * n + row0 + lane] = v;
    }
}

kernel void gl4_fq4_gemm(
    constant     uint  *cfg [[buffer(0)]],
    device const uchar *W   [[buffer(1)]],
    device const uchar *S   [[buffer(2)]],
    device const uchar *O   [[buffer(3)]],
    device const half  *x   [[buffer(4)]],
    device       float *y   [[buffer(5)]],
    uint2  tg               [[threadgroup_position_in_grid]],
    ushort sg               [[simdgroup_index_in_threadgroup]],
    ushort lane             [[thread_index_in_simdgroup]])
{
    const uint k = cfg[0], n = cfg[1], m = cfg[2], gs = cfg[3], add_res = cfg[4];
    const uint t0 = tg.y * 16u, cnt = min(16u, m - t0), row0 = tg.x * 32u;
    const ushort2 c = lane_at(lane);
    TILE_TENSORS
    clear_tile(D);
    accumulate_4b(op, L, R, D, token_rows(x, k, t0, cnt, c), Fq4Matrix(W, S, O, n, k, gs), row0, sg, 4u, c);
    threadgroup float red[4][16][32];
    tile_to_threadgroup(D, red[sg], c);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (row0 + lane >= n) return;
    for (uint t = sg; t < cnt; t += 4u) {
        const float v = sum4(red, t, lane);
        if (add_res) y[ulong(t0 + t) * n + row0 + lane] += v;
        else y[ulong(t0 + t) * n + row0 + lane] = v;
    }
}

kernel void gl4_fq4_swiglu(
    constant     uint  *cfg [[buffer(0)]],
    device const uchar *Wg  [[buffer(1)]],
    device const uchar *Sg  [[buffer(2)]],
    device const uchar *Og  [[buffer(3)]],
    device const uchar *Wu  [[buffer(4)]],
    device const uchar *Su  [[buffer(5)]],
    device const uchar *Ou  [[buffer(6)]],
    device const half  *x   [[buffer(7)]],
    device       half  *y   [[buffer(8)]],
    uint2  tg               [[threadgroup_position_in_grid]],
    ushort sg               [[simdgroup_index_in_threadgroup]],
    ushort lane             [[thread_index_in_simdgroup]])
{
    const uint k = cfg[0], n = cfg[1], m = cfg[2], gs = cfg[3];
    const uint t0 = tg.y * 16u, cnt = min(16u, m - t0), row0 = tg.x * 32u;
    const ushort2 c = lane_at(lane);
    TILE_TENSORS
    clear_tile(D);
    Fq4Matrix w = (sg < 2) ? Fq4Matrix(Wg, Sg, Og, n, k, gs) : Fq4Matrix(Wu, Su, Ou, n, k, gs);
    accumulate_4b(op, L, R, D, token_rows(x, k, t0, cnt, c), w, row0, sg & 1u, 2u, c);
    threadgroup float red[4][16][32];
    tile_to_threadgroup(D, red[sg], c);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (row0 + lane >= n) return;
    for (uint t = sg; t < cnt; t += 4u) {
        y[ulong(t0 + t) * n + row0 + lane] = half(swiglu(red[0][t][lane] + red[1][t][lane],
                                                         red[2][t][lane] + red[3][t][lane]));
    }
}

kernel void gl4_bf16_gemm(
    constant     uint  *cfg [[buffer(0)]],
    device const uchar *W   [[buffer(1)]],
    device const half  *x   [[buffer(2)]],
    device       float *y   [[buffer(3)]],
    uint2  tg               [[threadgroup_position_in_grid]],
    ushort sg               [[simdgroup_index_in_threadgroup]],
    ushort lane             [[thread_index_in_simdgroup]])
{
    const uint k = cfg[0], n = cfg[1], m = cfg[2], add_res = cfg[3];
    const uint t0 = tg.y * 16u, cnt = min(16u, m - t0), row0 = tg.x * 32u;
    const ushort2 c = lane_at(lane);
    TILE_TENSORS
    clear_tile(D);
    accumulate_bf16(op, L, R, D, token_rows(x, k, t0, cnt, c), W, n, k, row0, sg, 4u, c);
    threadgroup float red[4][16][32];
    tile_to_threadgroup(D, red[sg], c);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (row0 + lane >= n) return;
    for (uint t = sg; t < cnt; t += 4u) {
        const float v = sum4(red, t, lane);
        if (add_res) y[ulong(t0 + t) * n + row0 + lane] += v;
        else y[ulong(t0 + t) * n + row0 + lane] = v;
    }
}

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
            const char4 v = on[f][i] ? as_type<char4>(q[f][i][o]) : char4(0);
            L[4 * i] = v.x; L[4 * i + 1] = v.y; L[4 * i + 2] = v.z; L[4 * i + 3] = v.w;
        }
    }
    float2 scale(ushort f, ushort i, uint g) const { return on[f][i] ? s[f][i][g] : float2(0.0f); }
};

static inline CodeRows code_rows(device const char *codes, device const float2 *scales,
                                 uint k, uint t0, uint cnt, ushort2 c) {
    CodeRows src;
    #pragma unroll
    for (ushort f = 0; f < I8_FRAGMENTS; ++f) {
        #pragma unroll
        for (ushort i = 0; i < 2; ++i) {
            const uint r = f * 16u + c.y + 8u * i;
            const ulong row = t0 + (r < cnt ? r : 0u);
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

static inline TileSums i8_tile_af4(Af4Matrix w, thread const CodeRows &src, bool second, uint row0, ushort2 c) {
    TILE_TENSORS_I8
    matmul2d<TILE_I8_SET, execution_simdgroup> op_set;
    TileSums out;
    #pragma unroll
    for (ushort e = 0; e < 16; ++e) { out.v[0][e] = 0.0f; out.v[1][e] = 0.0f; }
    const uint groups = w.k >> 6, ch = c.x >> 2;
    for (uint g = 0; g < groups; ++g) {
        ushort4 nib[4];
        #pragma unroll
        for (ushort j = 0; j < 4; ++j) nib[j] = w.nibbles(row0 + c.y + 8u * j, g, ch);
        #pragma unroll
        for (ushort t = 0; t < 4; ++t) {
            #pragma unroll
            for (ushort j = 0; j < 4; ++j) {
                const char4 v = nibble_codes(nib[j][t]);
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
        float4 d[2], m[2];
        #pragma unroll
        for (ushort h = 0; h < 2; ++h) {
            const uint rbase = row0 + h * 16u + c.x;
            const float2 s0 = w.scale_f(rbase + 0u, g);
            const float2 s1 = w.scale_f(rbase + 1u, g);
            const float2 s2 = w.scale_f(rbase + 2u, g);
            const float2 s3 = w.scale_f(rbase + 3u, g);
            d[h] = float4(s0.x, s1.x, s2.x, s3.x);
            m[h] = float4(s0.y, s1.y, s2.y, s3.y);
        }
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

kernel void gl4_layout_probe_i8(
    device uint *bad [[buffer(0)]],
    ushort lane      [[thread_index_in_simdgroup]],
    ushort width     [[threads_per_simdgroup]])
{
    TILE_TENSORS_I8
    const ushort2 c = lane_at(lane);
    uint n = (width != 32 || L.get_capacity() != 8 || R.get_capacity() != 16 ||
              D0.get_capacity() != 16 || D1.get_capacity() != 16) ? 1u : 0u;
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

kernel void gl4_i8_quantize(
    constant     uint   *cfg    [[buffer(0)]],
    device const half   *x      [[buffer(1)]],
    device       char   *codes  [[buffer(2)]],
    device       float2 *scales [[buffer(3)]],
    uint tid                    [[thread_position_in_grid]])
{
    if (tid >= cfg[0]) return;
    device const half4 *in = (device const half4 *)(x + ulong(tid) * 64u);
    device char4 *out = (device char4 *)(codes + ulong(tid) * 64u);
    float4 peak4 = 0.0f;
    #pragma unroll
    for (ushort i = 0; i < 16; ++i) peak4 = max(peak4, fabs(float4(in[i])));
    const float peak = max(max(peak4.x, peak4.y), max(peak4.z, peak4.w));
    const float inverse = peak > 0x1p-100f ? 127.0f / peak : 0.0f;
    const float step = peak > 0x1p-100f ? peak / 127.0f : 0.0f;
    int4 total = 0;
    #pragma unroll
    for (ushort i = 0; i < 16; ++i) {
        const int4 q = int4(clamp(rint(float4(in[i]) * inverse), -127.0f, 127.0f));
        out[i] = char4(q);
        total += q;
    }
    scales[tid] = float2(step, step * float(total.x + total.y + total.z + total.w));
}

kernel void gl4_af4_i8_gemm(
    constant     uint   *cfg    [[buffer(0)]],
    device const uchar  *W      [[buffer(1)]],
    device const uchar  *S      [[buffer(2)]],
    device const uchar  *B      [[buffer(3)]],
    device const char   *codes  [[buffer(4)]],
    device const float2 *scales [[buffer(5)]],
    device       float  *y      [[buffer(6)]],
    uint2  tg                   [[threadgroup_position_in_grid]],
    ushort sg                   [[simdgroup_index_in_threadgroup]],
    ushort lane                 [[thread_index_in_simdgroup]])
{
    const uint k = cfg[0], n = cfg[1], m = cfg[2], dtype = cfg[3], add_res = cfg[4];
    const uint t0 = tg.y * 32u, cnt = min(32u, m - t0), row0 = (tg.x * 4u + sg) * 32u;
    if (row0 >= n) return;
    const ushort2 c = lane_at(lane);
    const TileSums sums = i8_tile_af4(Af4Matrix(W, S, B, n, k, dtype),
                                      code_rows(codes, scales, k, t0, cnt, c), cnt > 16u, row0, c);
    for_each_output(cnt, c, [&](ushort f, ushort e, uint r, uint col) {
        if (row0 + col < n) {
            if (add_res) y[ulong(t0 + r) * n + row0 + col] += sums.v[f][e];
            else y[ulong(t0 + r) * n + row0 + col] = sums.v[f][e];
        }
    });
}

kernel void gl4_af4_i8_qkvg(
    constant     uint   *cfg    [[buffer(0)]],
    device const uchar  *Wq     [[buffer(1)]],
    device const uchar  *Sq     [[buffer(2)]],
    device const uchar  *Bq     [[buffer(3)]],
    device const uchar  *Wk     [[buffer(4)]],
    device const uchar  *Sk     [[buffer(5)]],
    device const uchar  *Bk     [[buffer(6)]],
    device const uchar  *Wv     [[buffer(7)]],
    device const uchar  *Sv     [[buffer(8)]],
    device const uchar  *Bv     [[buffer(9)]],
    device const uchar  *Wg     [[buffer(10)]],
    device const uchar  *Sg     [[buffer(11)]],
    device const uchar  *Bg     [[buffer(12)]],
    device const char   *codes  [[buffer(13)]],
    device const float2 *scales [[buffer(14)]],
    device       float  *yq     [[buffer(15)]],
    device       float  *yk     [[buffer(16)]],
    device       float  *yv     [[buffer(17)]],
    device       float  *yg     [[buffer(18)]],
    uint2  tg                   [[threadgroup_position_in_grid]],
    ushort sg                   [[simdgroup_index_in_threadgroup]],
    ushort lane                 [[thread_index_in_simdgroup]])
{
    const uint k = cfg[0], q_dim = cfg[1], kv_dim = cfg[2], m = cfg[3], dtype = cfg[4];
    const uint g_row = (tg.x * 4u + sg) * 32u;
    if (g_row >= (q_dim + kv_dim) * 2u) return;
    const uint t0 = tg.y * 32u, cnt = min(32u, m - t0);
    device const uchar *W = Wg, *S = Sg, *B = Bg;
    device float *Y = yg;
    uint row0 = g_row - q_dim - kv_dim * 2u, n = q_dim;
    if (g_row < q_dim) {
        W = Wq; S = Sq; B = Bq; Y = yq; row0 = g_row; n = q_dim;
    } else if (g_row < q_dim + kv_dim) {
        W = Wk; S = Sk; B = Bk; Y = yk; row0 = g_row - q_dim; n = kv_dim;
    } else if (g_row < q_dim + kv_dim * 2u) {
        W = Wv; S = Sv; B = Bv; Y = yv; row0 = g_row - q_dim - kv_dim; n = kv_dim;
    }
    const ushort2 c = lane_at(lane);
    const TileSums sums = i8_tile_af4(Af4Matrix(W, S, B, n, k, dtype),
                                      code_rows(codes, scales, k, t0, cnt, c), cnt > 16u, row0, c);
    for_each_output(cnt, c, [&](ushort f, ushort e, uint r, uint col) {
        if (row0 + col < n) Y[ulong(t0 + r) * n + row0 + col] = sums.v[f][e];
    });
}

kernel void gl4_af4_i8_swiglu(
    constant     uint   *cfg    [[buffer(0)]],
    device const uchar  *Wg     [[buffer(1)]],
    device const uchar  *Sg     [[buffer(2)]],
    device const uchar  *Bg     [[buffer(3)]],
    device const uchar  *Wu     [[buffer(4)]],
    device const uchar  *Su     [[buffer(5)]],
    device const uchar  *Bu     [[buffer(6)]],
    device const char   *codes  [[buffer(7)]],
    device const float2 *scales [[buffer(8)]],
    device       half   *y      [[buffer(9)]],
    uint2  tg                   [[threadgroup_position_in_grid]],
    ushort sg                   [[simdgroup_index_in_threadgroup]],
    ushort lane                 [[thread_index_in_simdgroup]])
{
    const uint k = cfg[0], n = cfg[1], m = cfg[2], dtype = cfg[3];
    const uint t0 = tg.y * 32u, cnt = min(32u, m - t0), row0 = (tg.x * 4u + sg) * 32u;
    if (row0 >= n) return;
    const ushort2 c = lane_at(lane);
    const CodeRows src = code_rows(codes, scales, k, t0, cnt, c);
    const TileSums gate = i8_tile_af4(Af4Matrix(Wg, Sg, Bg, n, k, dtype), src, cnt > 16u, row0, c);
    const TileSums up = i8_tile_af4(Af4Matrix(Wu, Su, Bu, n, k, dtype), src, cnt > 16u, row0, c);
    for_each_output(cnt, c, [&](ushort f, ushort e, uint r, uint col) {
        if (row0 + col < n) y[ulong(t0 + r) * n + row0 + col] = half(swiglu(gate.v[f][e], up.v[f][e]));
    });
}

struct MGParams {
    uint u[16];
};

struct MGLinearDesc {
    device const uchar *wp;
    device const half2 *wso;
    uint64_t flags;
    uint N;
    uint K;
};

inline float m4_load_xsum_g256(device const float *x_sum, uint gm, uint g, uint G, uint xsum_s64) {
    if (xsum_s64 == 2u) {
        device const float4 *p = reinterpret_cast<device const float4 *>(x_sum + uint64_t(gm) * uint64_t(G << 3));
        const float4 s = p[g * 2u] + p[g * 2u + 1u];
        return (s.x + s.y) + (s.z + s.w);
    }
    if (xsum_s64 != 0u) {
        device const float4 *p = reinterpret_cast<device const float4 *>(x_sum + uint64_t(gm) * uint64_t(G << 2));
        const float4 s = p[g];
        return (s.x + s.y) + (s.z + s.w);
    }
    return x_sum[uint64_t(gm) * uint64_t(G) + uint64_t(g)];
}

inline float m4_load_xsum_gs64(device const float *x_sum, uint gm, uint g, uint sub, uint G, uint xsum_s64) {
    if (xsum_s64 == 2u) {
        device const float *p = x_sum + uint64_t(gm) * uint64_t(G << 3) + uint64_t(g * 8u + sub * 2u);
        return p[0] + p[1];
    }
    return x_sum[uint64_t(gm) * uint64_t(G << 2) + uint64_t((g << 2) + sub)];
}

inline float m4_m1_xsum_g256(device const bfloat *X, uint g, uint lane) {
    device const bfloat4 *x4 = reinterpret_cast<device const bfloat4 *>(X + uint64_t(g << 8));
    const float4 s = float4(x4[lane * 2u]) + float4(x4[lane * 2u + 1u]);
    return simd_sum((s.x + s.y) + (s.z + s.w));
}

inline void m4_deq32_to_tg_half(uint4 packed, half sc, half off, threadgroup half *dst) {
    const uint ws[4] = {packed.x, packed.y, packed.z, packed.w};
    threadgroup half4 *d4 = reinterpret_cast<threadgroup half4 *>(dst);
    const half4 c1024 = half4(1024.0h);
    #pragma unroll
    for (uint w = 0u; w < 4u; ++w) {
        const uint u = ws[w];
        const ushort4 q0 = ushort4((u & 15u) | 0x6400u, ((u >> 4) & 15u) | 0x6400u,
                                   ((u >> 8) & 15u) | 0x6400u, ((u >> 12) & 15u) | 0x6400u);
        const ushort4 q1 = ushort4(((u >> 16) & 15u) | 0x6400u, ((u >> 20) & 15u) | 0x6400u,
                                   ((u >> 24) & 15u) | 0x6400u, ((u >> 28) & 15u) | 0x6400u);
        d4[w * 2u + 0u] = fma(as_type<half4>(q0) - c1024, sc, off);
        d4[w * 2u + 1u] = fma(as_type<half4>(q1) - c1024, sc, off);
    }
}

kernel void mg_m4_q4_dec_m1(
    device const bfloat           *X       [[buffer(0)]],
    device const MGLinearDesc     *descs   [[buffer(1)]],
    device float                  *Y       [[buffer(2)]],
    device coherent(device) float *PartSal [[buffer(3)]],
    device atomic_uint            *locks   [[buffer(4)]],
    constant MGParams             &p       [[buffer(11)]],
    uint3 gid                              [[threadgroup_position_in_grid]],
    uint tid                               [[thread_index_in_threadgroup]],
    uint sg                                [[simdgroup_index_in_threadgroup]],
    uint lane                              [[thread_index_in_simdgroup]])
{
    const int N = int(p.u[1]);
    const int K = int(p.u[2]);
    const uint desc_idx = p.u[3];
    const uint apply_softcap = p.u[4];
    const float mult = as_type<float>(p.u[5]);
    const float softcap = as_type<float>(p.u[6]);
    const uint SK = (p.u[8] > 1u) ? p.u[8] : 1u;
    const uint nt = gid.x;
    const uint sk = gid.z;
    const int n0 = int(nt) * 32;
    if (n0 >= N || sk >= SK) return;

    const MGLinearDesc d = descs[desc_idx];
    const uint G = uint(K) >> 8;
    const uint g0 = (sk * G) / SK;
    const uint g1 = ((sk + 1u) * G) / SK;

    auto tX = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        (device bfloat *)X, dextents<int32_t, 2>(K, 1));
    constexpr auto mdesc = matmul2d_descriptor(
        8, 32, 256, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<mdesc, execution_simdgroup> op;
    auto mX0 = tX.slice(0, 0);
    auto tW0 = tensor<device metal::uint4b_format, dextents<int32_t, 2>, tensor_inline>(
        (device uchar *)d.wp, dextents<int32_t, 2>(256, 32), array<int32_t, 2>{1, 256});
    auto acc_g = op.template get_destination_cooperative_tensor<decltype(mX0), decltype(tW0), float>();
    auto tot = op.template get_destination_cooperative_tensor<decltype(mX0), decltype(tW0), float>();
    const uint16_t cap = acc_g.get_capacity();
    #pragma unroll
    for (uint16_t i = 0; i < cap; ++i) tot[i] = 0.0f;

    const uint64_t nt_g = uint64_t(nt) * uint64_t(G);
    for (uint g = g0 + sg; g < g1; g += 4u) {
        const uint64_t tidx = nt_g + uint64_t(g);
        const float xs = m4_m1_xsum_g256(X, g, lane);
        auto mX = tX.slice(int(g << 8), 0);
        auto tW = tensor<device metal::uint4b_format, dextents<int32_t, 2>, tensor_inline>(
            (device uchar *)(d.wp + tidx * 4096ull), dextents<int32_t, 2>(256, 32), array<int32_t, 2>{1, 256});
        op.run(mX, tW, acc_g);
        device const half2 *wso = d.wso + tidx * 32ull;
        #pragma unroll
        for (uint16_t i = 0; i < cap; ++i) {
            if (!acc_g.is_valid_element(i)) continue;
            auto idx = acc_g.get_multidimensional_index(i);
            if (idx[1] == 0) {
                const float2 so = float2(wso[idx[0]]);
                tot[i] = fma(so.y, xs, fma(so.x, acc_g[i], tot[i]));
            }
        }
    }

    threadgroup float red[4][32];
    #pragma unroll
    for (uint16_t i = 0; i < cap; ++i) {
        if (!tot.is_valid_element(i)) continue;
        auto idx = tot.get_multidimensional_index(i);
        if (idx[1] == 0) red[sg][idx[0]] = tot[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (SK == 1u) {
        if (apply_softcap == 2u) {
            if (tid < 32u) {
                float v = -INFINITY;
                uint col = 0xFFFFFFFFu;
                if (n0 + int(tid) < N) {
                    const float raw = (red[0][tid] + red[1][tid]) + (red[2][tid] + red[3][tid]);
                    v = softcap * tanh(clamp((raw * mult) / softcap, -20.0f, 20.0f));
                    col = uint(n0 + int(tid));
                }
                #pragma unroll
                for (uint offset = 16u; offset > 0u; offset >>= 1) {
                    const float ov = simd_shuffle_down(v, offset);
                    const uint oc = simd_shuffle_down(col, offset);
                    if (ov > v || (ov == v && oc < col)) { v = ov; col = oc; }
                }
                if (tid == 0u) {
                    Y[nt] = v;
                    reinterpret_cast<device uint *>(PartSal)[nt] = col;
                }
            }
            return;
        }
        if (tid < 32u && n0 + int(tid) < N) {
            float v = (red[0][tid] + red[1][tid]) + (red[2][tid] + red[3][tid]);
            if (apply_softcap != 0u) v = softcap * tanh(clamp((v * mult) / softcap, -20.0f, 20.0f));
            Y[n0 + int(tid)] = v;
        }
        return;
    }

    const uint64_t tile_base = uint64_t(nt) * uint64_t(SK) * 32ull;
    if (tid < 32u) {
        PartSal[tile_base + uint64_t(sk) * 32ull + uint64_t(tid)] =
            (red[0][tid] + red[1][tid]) + (red[2][tid] + red[3][tid]);
    }
    threadgroup_barrier(mem_flags::mem_device);
    threadgroup uint is_last[1];
    if (tid == 0u) {
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
        const uint prev = atomic_fetch_add_explicit(&locks[nt], 1u, memory_order_relaxed);
        if (prev == SK - 1u) {
            atomic_store_explicit(&locks[nt], 0u, memory_order_relaxed);
            is_last[0] = 1u;
        } else {
            is_last[0] = 0u;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (is_last[0] == 0u) return;
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);

    if (tid < 32u && n0 + int(tid) < N) {
        float s = 0.0f;
        {
            #pragma clang fp reassociate(off)
            for (uint k = 0u; k < SK; ++k) s = s + PartSal[tile_base + uint64_t(k) * 32ull + uint64_t(tid)];
        }
        if (apply_softcap != 0u) s = softcap * tanh(clamp((s * mult) / softcap, -20.0f, 20.0f));
        Y[n0 + int(tid)] = s;
    }
}

kernel void mg_m4_q4_multi_dec_m1(
    device const bfloat           *X       [[buffer(0)]],
    device const MGLinearDesc     *descs   [[buffer(1)]],
    device float                  *Y0      [[buffer(2)]],
    device float                  *Y1      [[buffer(3)]],
    device float                  *Y2      [[buffer(4)]],
    device float                  *Y3      [[buffer(5)]],
    device coherent(device) float *PartSal [[buffer(6)]],
    device atomic_uint            *locks   [[buffer(7)]],
    constant MGParams             &p       [[buffer(11)]],
    uint3 gid                              [[threadgroup_position_in_grid]],
    uint tid                               [[thread_index_in_threadgroup]],
    uint sg                                [[simdgroup_index_in_threadgroup]],
    uint lane                              [[thread_index_in_simdgroup]])
{
    const int K = int(p.u[1]);
    const uint n_projs = p.u[2];
    const uint desc_base = p.u[3];
    const uint SK = (p.u[4] > 1u) ? p.u[4] : 1u;
    const uint gx = gid.x;
    const uint sk = gid.z;
    if (sk >= SK) return;

    const uint t0 = descs[desc_base + 0u].N >> 5;
    const uint t1 = (n_projs > 1u) ? (descs[desc_base + 1u].N >> 5) : 0u;
    const uint t2 = (n_projs > 2u) ? (descs[desc_base + 2u].N >> 5) : 0u;
    uint proj_i, nt;
    device float *Y_ptr;
    if (gx < t0) { proj_i = 0u; nt = gx; Y_ptr = Y0; }
    else if (gx < t0 + t1) { proj_i = 1u; nt = gx - t0; Y_ptr = Y1; }
    else if (gx < t0 + t1 + t2) { proj_i = 2u; nt = gx - t0 - t1; Y_ptr = Y2; }
    else { proj_i = 3u; nt = gx - t0 - t1 - t2; Y_ptr = Y3; }

    const MGLinearDesc d = descs[desc_base + proj_i];
    const int N = int(d.N);
    const int n0 = int(nt) * 32;
    if (n0 >= N) return;

    const uint G = uint(K) >> 8;
    const uint g0 = (sk * G) / SK;
    const uint g1 = ((sk + 1u) * G) / SK;

    auto tX = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        (device bfloat *)X, dextents<int32_t, 2>(K, 1));
    constexpr auto mdesc = matmul2d_descriptor(
        8, 32, 256, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<mdesc, execution_simdgroup> op;
    auto mX0 = tX.slice(0, 0);
    auto tW0 = tensor<device metal::uint4b_format, dextents<int32_t, 2>, tensor_inline>(
        (device uchar *)d.wp, dextents<int32_t, 2>(256, 32), array<int32_t, 2>{1, 256});
    auto acc_g = op.template get_destination_cooperative_tensor<decltype(mX0), decltype(tW0), float>();
    auto tot = op.template get_destination_cooperative_tensor<decltype(mX0), decltype(tW0), float>();
    const uint16_t cap = acc_g.get_capacity();
    #pragma unroll
    for (uint16_t i = 0; i < cap; ++i) tot[i] = 0.0f;

    const uint64_t nt_g = uint64_t(nt) * uint64_t(G);
    for (uint g = g0 + sg; g < g1; g += 4u) {
        const uint64_t tidx = nt_g + uint64_t(g);
        const float xs = m4_m1_xsum_g256(X, g, lane);
        auto mX = tX.slice(int(g << 8), 0);
        auto tW = tensor<device metal::uint4b_format, dextents<int32_t, 2>, tensor_inline>(
            (device uchar *)(d.wp + tidx * 4096ull), dextents<int32_t, 2>(256, 32), array<int32_t, 2>{1, 256});
        op.run(mX, tW, acc_g);
        device const half2 *wso = d.wso + tidx * 32ull;
        #pragma unroll
        for (uint16_t i = 0; i < cap; ++i) {
            if (!acc_g.is_valid_element(i)) continue;
            auto idx = acc_g.get_multidimensional_index(i);
            if (idx[1] == 0) {
                const float2 so = float2(wso[idx[0]]);
                tot[i] = fma(so.y, xs, fma(so.x, acc_g[i], tot[i]));
            }
        }
    }

    threadgroup float red[4][32];
    #pragma unroll
    for (uint16_t i = 0; i < cap; ++i) {
        if (!tot.is_valid_element(i)) continue;
        auto idx = tot.get_multidimensional_index(i);
        if (idx[1] == 0) red[sg][idx[0]] = tot[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (SK == 1u) {
        if (tid < 32u && n0 + int(tid) < N) {
            Y_ptr[n0 + int(tid)] = (red[0][tid] + red[1][tid]) + (red[2][tid] + red[3][tid]);
        }
        return;
    }

    const uint64_t tile_base = uint64_t(gx) * uint64_t(SK) * 32ull;
    if (tid < 32u) {
        PartSal[tile_base + uint64_t(sk) * 32ull + uint64_t(tid)] =
            (red[0][tid] + red[1][tid]) + (red[2][tid] + red[3][tid]);
    }
    threadgroup_barrier(mem_flags::mem_device);
    threadgroup uint is_last[1];
    if (tid == 0u) {
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
        const uint prev = atomic_fetch_add_explicit(&locks[gx], 1u, memory_order_relaxed);
        if (prev == SK - 1u) {
            atomic_store_explicit(&locks[gx], 0u, memory_order_relaxed);
            is_last[0] = 1u;
        } else {
            is_last[0] = 0u;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (is_last[0] == 0u) return;
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);

    if (tid < 32u && n0 + int(tid) < N) {
        float s = 0.0f;
        {
            #pragma clang fp reassociate(off)
            for (uint k = 0u; k < SK; ++k) s = s + PartSal[tile_base + uint64_t(k) * 32ull + uint64_t(tid)];
        }
        Y_ptr[n0 + int(tid)] = s;
    }
}

kernel void mg_m4_q4_gu_dec_m1(
    device const bfloat       *X        [[buffer(0)]],
    device const MGLinearDesc *descs    [[buffer(1)]],
    device bfloat             *out_bf16 [[buffer(2)]],
    constant MGParams         &p        [[buffer(11)]],
    uint2 gid                           [[threadgroup_position_in_grid]],
    uint tid                            [[thread_index_in_threadgroup]],
    uint sg                             [[simdgroup_index_in_threadgroup]],
    uint lane                           [[thread_index_in_simdgroup]])
{
    const int N = int(p.u[1]);
    const int K = int(p.u[2]);
    const uint desc_base = p.u[3];
    const uint nt = gid.x;
    const int n0 = int(nt) * 32;
    if (n0 >= N) return;

    const MGLinearDesc dg = descs[desc_base];
    const MGLinearDesc du = descs[desc_base + 1u];
    const uint G = uint(K) >> 8;

    auto tX = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        (device bfloat *)X, dextents<int32_t, 2>(K, 1));
    constexpr auto mdesc = matmul2d_descriptor(
        8, 32, 256, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<mdesc, execution_simdgroup> op;
    auto mX0 = tX.slice(0, 0);
    auto tW0 = tensor<device metal::uint4b_format, dextents<int32_t, 2>, tensor_inline>(
        (device uchar *)dg.wp, dextents<int32_t, 2>(256, 32), array<int32_t, 2>{1, 256});
    auto acc = op.template get_destination_cooperative_tensor<decltype(mX0), decltype(tW0), float>();
    auto tg = op.template get_destination_cooperative_tensor<decltype(mX0), decltype(tW0), float>();
    auto tu = op.template get_destination_cooperative_tensor<decltype(mX0), decltype(tW0), float>();
    const uint16_t cap = acc.get_capacity();
    #pragma unroll
    for (uint16_t i = 0; i < cap; ++i) { tg[i] = 0.0f; tu[i] = 0.0f; }

    const uint64_t nt_g = uint64_t(nt) * uint64_t(G);
    for (uint g = sg; g < G; g += 4u) {
        const uint64_t tidx = nt_g + uint64_t(g);
        const float xs = m4_m1_xsum_g256(X, g, lane);
        auto mX = tX.slice(int(g << 8), 0);
        {
            auto tWg = tensor<device metal::uint4b_format, dextents<int32_t, 2>, tensor_inline>(
                (device uchar *)(dg.wp + tidx * 4096ull), dextents<int32_t, 2>(256, 32), array<int32_t, 2>{1, 256});
            op.run(mX, tWg, acc);
            device const half2 *wsog = dg.wso + tidx * 32ull;
            #pragma unroll
            for (uint16_t i = 0; i < cap; ++i) {
                if (!acc.is_valid_element(i)) continue;
                auto idx = acc.get_multidimensional_index(i);
                if (idx[1] == 0) {
                    const float2 so = float2(wsog[idx[0]]);
                    tg[i] = fma(so.y, xs, fma(so.x, acc[i], tg[i]));
                }
            }
        }
        {
            auto tWu = tensor<device metal::uint4b_format, dextents<int32_t, 2>, tensor_inline>(
                (device uchar *)(du.wp + tidx * 4096ull), dextents<int32_t, 2>(256, 32), array<int32_t, 2>{1, 256});
            op.run(mX, tWu, acc);
            device const half2 *wsou = du.wso + tidx * 32ull;
            #pragma unroll
            for (uint16_t i = 0; i < cap; ++i) {
                if (!acc.is_valid_element(i)) continue;
                auto idx = acc.get_multidimensional_index(i);
                if (idx[1] == 0) {
                    const float2 so = float2(wsou[idx[0]]);
                    tu[i] = fma(so.y, xs, fma(so.x, acc[i], tu[i]));
                }
            }
        }
    }

    threadgroup float redG[4][32];
    threadgroup float redU[4][32];
    #pragma unroll
    for (uint16_t i = 0; i < cap; ++i) {
        if (!tg.is_valid_element(i)) continue;
        auto idx = tg.get_multidimensional_index(i);
        if (idx[1] == 0) {
            redG[sg][idx[0]] = tg[i];
            redU[sg][idx[0]] = tu[i];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 32u && n0 + int(tid) < N) {
        const float gv = (redG[0][tid] + redG[1][tid]) + (redG[2][tid] + redG[3][tid]);
        const float uv = (redU[0][tid] + redU[1][tid]) + (redU[2][tid] + redU[3][tid]);
        const float l2e = 1.4426950408889634f;
        out_bf16[n0 + int(tid)] = bfloat((gv / (1.0f + fast::exp2(-gv * l2e))) * uv);
    }
}

template <int BM, int BN_TILES>
kernel void mg_m4_q4_dec_sg4_t(
    device const bfloat           *X       [[buffer(0)]],
    device const MGLinearDesc     *descs   [[buffer(1)]],
    device float                  *Y       [[buffer(2)]],
    device const float            *x_sum   [[buffer(3)]],
    device coherent(device) float *PartSal [[buffer(4)]],
    device atomic_uint            *locks   [[buffer(5)]],
    constant MGParams             &p       [[buffer(11)]],
    uint3 gid                              [[threadgroup_position_in_grid]],
    uint tid                               [[thread_index_in_threadgroup]],
    uint lane                              [[thread_index_in_simdgroup]])
{
    const int M = int(p.u[0]);
    const int N = int(p.u[1]);
    const int K = int(p.u[2]);
    const uint desc_idx = p.u[3];
    const uint apply_softcap = p.u[4];
    const float mult = as_type<float>(p.u[5]);
    const float softcap = as_type<float>(p.u[6]);
    const uint xsum_s64 = p.u[7];
    const uint SK = (p.u[8] > 1u) ? p.u[8] : 1u;
    const uint nt_base = gid.x * uint(BN_TILES);
    const uint sk = gid.z;
    const int n0 = int(nt_base) * 32;
    if (n0 >= N || sk >= SK) return;
    const bool has1 = (BN_TILES == 2) && (n0 + 32 < N);

    const MGLinearDesc d = descs[desc_idx];
    const uint G = uint(K) >> 8;
    const uint g0 = (sk * G) / SK;
    const uint g1 = ((sk + 1u) * G) / SK;

    auto tX = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        (device bfloat *)X, dextents<int32_t, 2>(K, M));
    constexpr auto mdesc = matmul2d_descriptor(
        BM, 32, 256, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<mdesc, execution_simdgroups<4>> op;
    auto mX0 = tX.slice(0, 0);
    auto tW0 = tensor<device metal::uint4b_format, dextents<int32_t, 2>, tensor_inline>(
        (device uchar *)d.wp, dextents<int32_t, 2>(256, 32), array<int32_t, 2>{1, 256});
    auto acc_g = op.template get_destination_cooperative_tensor<decltype(mX0), decltype(tW0), float>();
    auto tot0 = op.template get_destination_cooperative_tensor<decltype(mX0), decltype(tW0), float>();
    auto tot1 = op.template get_destination_cooperative_tensor<decltype(mX0), decltype(tW0), float>();
    const uint16_t cap = acc_g.get_capacity();
    #pragma unroll
    for (uint16_t i = 0; i < cap; ++i) {
        tot0[i] = 0.0f;
        if (BN_TILES == 2) tot1[i] = 0.0f;
    }

    const bool full_m = (M == BM);
    if (full_m) {
        for (uint g = g0; g < g1; ++g) {
            const float xs_l = (lane < uint(BM)) ? m4_load_xsum_g256(x_sum, lane, g, G, xsum_s64) : 0.0f;
            auto mX = tX.template slice<256, BM>(int(g << 8), 0);
            {
                const uint64_t tidx = uint64_t(nt_base) * uint64_t(G) + uint64_t(g);
                const float2 so_l = float2(d.wso[tidx * 32ull + uint64_t(lane)]);
                auto tW = tensor<device metal::uint4b_format, dextents<int32_t, 2>, tensor_inline>(
                    (device uchar *)(d.wp + tidx * 4096ull), dextents<int32_t, 2>(256, 32), array<int32_t, 2>{1, 256});
                op.run(mX, tW, acc_g);
                #pragma unroll
                for (uint16_t i = 0; i < cap; ++i) {
                    if (!acc_g.is_valid_element(i)) continue;
                    auto idx = acc_g.get_multidimensional_index(i);
                    const float xs = simd_shuffle(xs_l, ushort(idx[1]));
                    const float sx = simd_shuffle(so_l.x, ushort(idx[0]));
                    const float sy = simd_shuffle(so_l.y, ushort(idx[0]));
                    tot0[i] = fma(sy, xs, fma(sx, acc_g[i], tot0[i]));
                }
            }
            if (has1) {
                const uint64_t tidx = uint64_t(nt_base + 1u) * uint64_t(G) + uint64_t(g);
                const float2 so_l = float2(d.wso[tidx * 32ull + uint64_t(lane)]);
                auto tW = tensor<device metal::uint4b_format, dextents<int32_t, 2>, tensor_inline>(
                    (device uchar *)(d.wp + tidx * 4096ull), dextents<int32_t, 2>(256, 32), array<int32_t, 2>{1, 256});
                op.run(mX, tW, acc_g);
                #pragma unroll
                for (uint16_t i = 0; i < cap; ++i) {
                    if (!acc_g.is_valid_element(i)) continue;
                    auto idx = acc_g.get_multidimensional_index(i);
                    const float xs = simd_shuffle(xs_l, ushort(idx[1]));
                    const float sx = simd_shuffle(so_l.x, ushort(idx[0]));
                    const float sy = simd_shuffle(so_l.y, ushort(idx[0]));
                    tot1[i] = fma(sy, xs, fma(sx, acc_g[i], tot1[i]));
                }
            }
        }
    } else {
        for (uint g = g0; g < g1; ++g) {
            const float xs_l = (lane < uint(M)) ? m4_load_xsum_g256(x_sum, lane, g, G, xsum_s64) : 0.0f;
            auto mX = tX.slice(int(g << 8), 0);
            {
                const uint64_t tidx = uint64_t(nt_base) * uint64_t(G) + uint64_t(g);
                const float2 so_l = float2(d.wso[tidx * 32ull + uint64_t(lane)]);
                auto tW = tensor<device metal::uint4b_format, dextents<int32_t, 2>, tensor_inline>(
                    (device uchar *)(d.wp + tidx * 4096ull), dextents<int32_t, 2>(256, 32), array<int32_t, 2>{1, 256});
                op.run(mX, tW, acc_g);
                #pragma unroll
                for (uint16_t i = 0; i < cap; ++i) {
                    if (!acc_g.is_valid_element(i)) continue;
                    auto idx = acc_g.get_multidimensional_index(i);
                    const float xs = simd_shuffle(xs_l, ushort(idx[1]));
                    const float sx = simd_shuffle(so_l.x, ushort(idx[0]));
                    const float sy = simd_shuffle(so_l.y, ushort(idx[0]));
                    tot0[i] = fma(sy, xs, fma(sx, acc_g[i], tot0[i]));
                }
            }
            if (has1) {
                const uint64_t tidx = uint64_t(nt_base + 1u) * uint64_t(G) + uint64_t(g);
                const float2 so_l = float2(d.wso[tidx * 32ull + uint64_t(lane)]);
                auto tW = tensor<device metal::uint4b_format, dextents<int32_t, 2>, tensor_inline>(
                    (device uchar *)(d.wp + tidx * 4096ull), dextents<int32_t, 2>(256, 32), array<int32_t, 2>{1, 256});
                op.run(mX, tW, acc_g);
                #pragma unroll
                for (uint16_t i = 0; i < cap; ++i) {
                    if (!acc_g.is_valid_element(i)) continue;
                    auto idx = acc_g.get_multidimensional_index(i);
                    const float xs = simd_shuffle(xs_l, ushort(idx[1]));
                    const float sx = simd_shuffle(so_l.x, ushort(idx[0]));
                    const float sy = simd_shuffle(so_l.y, ushort(idx[0]));
                    tot1[i] = fma(sy, xs, fma(sx, acc_g[i], tot1[i]));
                }
            }
        }
    }

    if (SK == 1u) {
        #pragma unroll
        for (uint16_t i = 0; i < cap; ++i) {
            if (!tot0.is_valid_element(i)) continue;
            auto idx = tot0.get_multidimensional_index(i);
            const int gm = idx[1];
            if (gm < M) {
                if (n0 + idx[0] < N) {
                    float v = tot0[i];
                    if (apply_softcap != 0u) v = softcap * tanh(clamp((v * mult) / softcap, -20.0f, 20.0f));
                    Y[uint64_t(gm) * uint64_t(N) + uint64_t(n0 + idx[0])] = v;
                }
                if (has1 && n0 + 32 + idx[0] < N) {
                    float v = tot1[i];
                    if (apply_softcap != 0u) v = softcap * tanh(clamp((v * mult) / softcap, -20.0f, 20.0f));
                    Y[uint64_t(gm) * uint64_t(N) + uint64_t(n0 + 32 + idx[0])] = v;
                }
            }
        }
        return;
    }

    constexpr uint BN = uint(BN_TILES) * 32u;
    constexpr uint tile_elems = uint(BM) * BN;
    const uint64_t tile_base = uint64_t(gid.x) * uint64_t(SK) * uint64_t(tile_elems);
    const uint64_t my_base = tile_base + uint64_t(sk) * uint64_t(tile_elems);
    #pragma unroll
    for (uint16_t i = 0; i < cap; ++i) {
        if (!tot0.is_valid_element(i)) continue;
        auto idx = tot0.get_multidimensional_index(i);
        PartSal[my_base + uint64_t(idx[1] * int(BN) + idx[0])] = tot0[i];
        if (has1) PartSal[my_base + uint64_t(idx[1] * int(BN) + 32 + idx[0])] = tot1[i];
    }
    threadgroup_barrier(mem_flags::mem_device);
    threadgroup uint is_last[1];
    if (tid == 0u) {
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
        const uint prev = atomic_fetch_add_explicit(&locks[gid.x], 1u, memory_order_relaxed);
        if (prev == SK - 1u) {
            atomic_store_explicit(&locks[gid.x], 0u, memory_order_relaxed);
            is_last[0] = 1u;
        } else {
            is_last[0] = 0u;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (is_last[0] == 0u) return;
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);

    for (uint elem = tid; elem < tile_elems; elem += 128u) {
        const int r = int(elem / BN);
        const int c = int(elem % BN);
        if (r < M && n0 + c < N) {
            float s = 0.0f;
            {
                #pragma clang fp reassociate(off)
                for (uint k = 0u; k < SK; ++k) s = s + PartSal[tile_base + uint64_t(k) * uint64_t(tile_elems) + uint64_t(elem)];
            }
            if (apply_softcap != 0u) s = softcap * tanh(clamp((s * mult) / softcap, -20.0f, 20.0f));
            Y[uint64_t(r) * uint64_t(N) + uint64_t(n0 + c)] = s;
        }
    }
}

template <int BM>
kernel void mg_m4_q4_dec_n64_argmax_t(
    device const bfloat           *X       [[buffer(0)]],
    device const MGLinearDesc     *descs   [[buffer(1)]],
    device float                  *PartV   [[buffer(2)]],
    device const float            *x_sum   [[buffer(3)]],
    device uint                   *PartI   [[buffer(4)]],
    device atomic_uint            *locks   [[buffer(5)]],
    constant MGParams             &p       [[buffer(11)]],
    uint3 gid                              [[threadgroup_position_in_grid]],
    uint tid                               [[thread_index_in_threadgroup]],
    uint lane                              [[thread_index_in_simdgroup]])
{
    (void)locks;
    const int M = int(p.u[0]);
    const int N = int(p.u[1]);
    const int K = int(p.u[2]);
    const uint desc_idx = p.u[3];
    const float mult = as_type<float>(p.u[5]);
    const float softcap = as_type<float>(p.u[6]);
    const uint xsum_s64 = p.u[7];
    const uint nt_base = gid.x * 2u;
    const int n0 = int(nt_base) * 32;
    if (n0 >= N) return;
    const bool has1 = (n0 + 32 < N);

    const MGLinearDesc d = descs[desc_idx];
    const uint G = uint(K) >> 8;

    auto tX = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        (device bfloat *)X, dextents<int32_t, 2>(K, M));
    constexpr auto mdesc = matmul2d_descriptor(
        BM, 32, 256, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<mdesc, execution_simdgroups<4>> op;
    auto mX0 = tX.slice(0, 0);
    auto tW0 = tensor<device metal::uint4b_format, dextents<int32_t, 2>, tensor_inline>(
        (device uchar *)d.wp, dextents<int32_t, 2>(256, 32), array<int32_t, 2>{1, 256});
    auto acc_g = op.template get_destination_cooperative_tensor<decltype(mX0), decltype(tW0), float>();
    auto tot0 = op.template get_destination_cooperative_tensor<decltype(mX0), decltype(tW0), float>();
    auto tot1 = op.template get_destination_cooperative_tensor<decltype(mX0), decltype(tW0), float>();
    const uint16_t cap = acc_g.get_capacity();
    #pragma unroll
    for (uint16_t i = 0; i < cap; ++i) { tot0[i] = 0.0f; tot1[i] = 0.0f; }

    for (uint g = 0u; g < G; ++g) {
        const float xs_l = (lane < uint(M)) ? m4_load_xsum_g256(x_sum, lane, g, G, xsum_s64) : 0.0f;
        auto mX = tX.slice(int(g << 8), 0);
        {
            const uint64_t tidx = uint64_t(nt_base) * uint64_t(G) + uint64_t(g);
            const float2 so_l = float2(d.wso[tidx * 32ull + uint64_t(lane)]);
            auto tW = tensor<device metal::uint4b_format, dextents<int32_t, 2>, tensor_inline>(
                (device uchar *)(d.wp + tidx * 4096ull), dextents<int32_t, 2>(256, 32), array<int32_t, 2>{1, 256});
            op.run(mX, tW, acc_g);
            #pragma unroll
            for (uint16_t i = 0; i < cap; ++i) {
                if (!acc_g.is_valid_element(i)) continue;
                auto idx = acc_g.get_multidimensional_index(i);
                const float xs = simd_shuffle(xs_l, ushort(idx[1]));
                const float sx = simd_shuffle(so_l.x, ushort(idx[0]));
                const float sy = simd_shuffle(so_l.y, ushort(idx[0]));
                tot0[i] = fma(sy, xs, fma(sx, acc_g[i], tot0[i]));
            }
        }
        if (has1) {
            const uint64_t tidx = uint64_t(nt_base + 1u) * uint64_t(G) + uint64_t(g);
            const float2 so_l = float2(d.wso[tidx * 32ull + uint64_t(lane)]);
            auto tW = tensor<device metal::uint4b_format, dextents<int32_t, 2>, tensor_inline>(
                (device uchar *)(d.wp + tidx * 4096ull), dextents<int32_t, 2>(256, 32), array<int32_t, 2>{1, 256});
            op.run(mX, tW, acc_g);
            #pragma unroll
            for (uint16_t i = 0; i < cap; ++i) {
                if (!acc_g.is_valid_element(i)) continue;
                auto idx = acc_g.get_multidimensional_index(i);
                const float xs = simd_shuffle(xs_l, ushort(idx[1]));
                const float sx = simd_shuffle(so_l.x, ushort(idx[0]));
                const float sy = simd_shuffle(so_l.y, ushort(idx[0]));
                tot1[i] = fma(sy, xs, fma(sx, acc_g[i], tot1[i]));
            }
        }
    }

    threadgroup float sVal[BM][64];
    #pragma unroll
    for (uint16_t i = 0; i < cap; ++i) {
        if (!tot0.is_valid_element(i)) continue;
        auto idx = tot0.get_multidimensional_index(i);
        const int gm = idx[1];
        if (gm < M) {
            sVal[gm][idx[0]] = (n0 + idx[0] < N)
                ? (softcap * tanh(clamp((tot0[i] * mult) / softcap, -20.0f, 20.0f))) : -INFINITY;
            sVal[gm][32 + idx[0]] = (has1 && n0 + 32 + idx[0] < N)
                ? (softcap * tanh(clamp((tot1[i] * mult) / softcap, -20.0f, 20.0f))) : -INFINITY;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint sg_id = tid >> 5;
    const uint nTG = (uint(N) + 63u) >> 6;
    for (uint r = sg_id; r < uint(M); r += 4u) {
        float bv = (n0 + int(lane) < N) ? sVal[r][lane] : -INFINITY;
        uint bi = (n0 + int(lane) < N) ? uint(n0 + int(lane)) : 0xFFFFFFFFu;
        if (has1 && n0 + 32 + int(lane) < N) {
            const float v2 = sVal[r][32u + lane];
            const uint i2 = uint(n0 + 32 + int(lane));
            if (v2 > bv || (v2 == bv && i2 < bi)) { bv = v2; bi = i2; }
        }
        #pragma unroll
        for (uint offset = 16u; offset > 0u; offset >>= 1) {
            const float ov = simd_shuffle_down(bv, offset);
            const uint oi = simd_shuffle_down(bi, offset);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0u) {
            const uint64_t idx_out = uint64_t(r) * uint64_t(nTG) + uint64_t(gid.x);
            PartV[idx_out] = bv;
            PartI[idx_out] = bi;
        }
    }
}

template [[host_name("mg_m4_q4_dec_m8")]]
kernel void mg_m4_q4_dec_sg4_t<8, 1>(
    device const bfloat *, device const MGLinearDesc *, device float *, device const float *,
    device coherent(device) float *, device atomic_uint *, constant MGParams &, uint3, uint, uint);

template [[host_name("mg_m4_q4_dec_n64_m8")]]
kernel void mg_m4_q4_dec_sg4_t<8, 2>(
    device const bfloat *, device const MGLinearDesc *, device float *, device const float *,
    device coherent(device) float *, device atomic_uint *, constant MGParams &, uint3, uint, uint);

template [[host_name("mg_m4_q4_dec_m16")]]
kernel void mg_m4_q4_dec_sg4_t<16, 1>(
    device const bfloat *, device const MGLinearDesc *, device float *, device const float *,
    device coherent(device) float *, device atomic_uint *, constant MGParams &, uint3, uint, uint);

template [[host_name("mg_m4_q4_dec_n64_m16")]]
kernel void mg_m4_q4_dec_sg4_t<16, 2>(
    device const bfloat *, device const MGLinearDesc *, device float *, device const float *,
    device coherent(device) float *, device atomic_uint *, constant MGParams &, uint3, uint, uint);

template [[host_name("mg_m4_q4_dec_n64_m8_argmax")]]
kernel void mg_m4_q4_dec_n64_argmax_t<8>(
    device const bfloat *, device const MGLinearDesc *, device float *, device const float *,
    device uint *, device atomic_uint *, constant MGParams &, uint3, uint, uint);

template <int BM, int BN_TILES, int KS>
kernel void mg_m4_q4_dec_nosal_t(
    device const bfloat       *X     [[buffer(0)]],
    device const MGLinearDesc *descs [[buffer(1)]],
    device float              *Y     [[buffer(2)]],
    device const float        *x_sum [[buffer(3)]],
    constant MGParams         &p     [[buffer(11)]],
    uint3 gid                        [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint sg                          [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]])
{
    const int M = int(p.u[0]);
    const int N = int(p.u[1]);
    const int K = int(p.u[2]);
    const uint desc_idx = p.u[3];
    const uint apply_softcap = p.u[4];
    const float mult = as_type<float>(p.u[5]);
    const float softcap = as_type<float>(p.u[6]);
    const uint xsum_s64 = p.u[7];
    const uint nt_base = gid.x * uint(BN_TILES);
    const int n0 = int(nt_base) * 32;
    if (n0 >= N) return;
    const bool has1 = (BN_TILES == 2) && (n0 + 32 < N);

    const MGLinearDesc d = descs[desc_idx];
    const uint G = uint(K) >> 8;
    const uint g0 = (sg * G) / uint(KS);
    const uint g1 = ((sg + 1u) * G) / uint(KS);

    auto tX = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        (device bfloat *)X, dextents<int32_t, 2>(K, M));
    constexpr auto mdesc = matmul2d_descriptor(
        BM, 32, 256, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<mdesc, execution_simdgroup> op;
    auto mX0 = tX.slice(0, 0);
    auto tW0 = tensor<device metal::uint4b_format, dextents<int32_t, 2>, tensor_inline>(
        (device uchar *)d.wp, dextents<int32_t, 2>(256, 32), array<int32_t, 2>{1, 256});
    auto acc_g = op.template get_destination_cooperative_tensor<decltype(mX0), decltype(tW0), float>();
    auto tot0 = op.template get_destination_cooperative_tensor<decltype(mX0), decltype(tW0), float>();
    auto tot1 = op.template get_destination_cooperative_tensor<decltype(mX0), decltype(tW0), float>();
    const uint16_t cap = acc_g.get_capacity();
    #pragma unroll
    for (uint16_t i = 0; i < cap; ++i) {
        tot0[i] = 0.0f;
        if (BN_TILES == 2) tot1[i] = 0.0f;
    }

    const bool full_m = (M == BM);
    if (full_m) {
        for (uint g = g0; g < g1; ++g) {
            const float xs_l = (lane < uint(BM)) ? m4_load_xsum_g256(x_sum, lane, g, G, xsum_s64) : 0.0f;
            auto mX = tX.template slice<256, BM>(int(g << 8), 0);
            {
                const uint64_t tidx = uint64_t(nt_base) * uint64_t(G) + uint64_t(g);
                const float2 so_l = float2(d.wso[tidx * 32ull + uint64_t(lane)]);
                auto tW = tensor<device metal::uint4b_format, dextents<int32_t, 2>, tensor_inline>(
                    (device uchar *)(d.wp + tidx * 4096ull), dextents<int32_t, 2>(256, 32), array<int32_t, 2>{1, 256});
                op.run(mX, tW, acc_g);
                #pragma unroll
                for (uint16_t i = 0; i < cap; ++i) {
                    if (!acc_g.is_valid_element(i)) continue;
                    auto idx = acc_g.get_multidimensional_index(i);
                    const float xs = simd_shuffle(xs_l, ushort(idx[1]));
                    const float sx = simd_shuffle(so_l.x, ushort(idx[0]));
                    const float sy = simd_shuffle(so_l.y, ushort(idx[0]));
                    tot0[i] = fma(sy, xs, fma(sx, acc_g[i], tot0[i]));
                }
            }
            if (has1) {
                const uint64_t tidx = uint64_t(nt_base + 1u) * uint64_t(G) + uint64_t(g);
                const float2 so_l = float2(d.wso[tidx * 32ull + uint64_t(lane)]);
                auto tW = tensor<device metal::uint4b_format, dextents<int32_t, 2>, tensor_inline>(
                    (device uchar *)(d.wp + tidx * 4096ull), dextents<int32_t, 2>(256, 32), array<int32_t, 2>{1, 256});
                op.run(mX, tW, acc_g);
                #pragma unroll
                for (uint16_t i = 0; i < cap; ++i) {
                    if (!acc_g.is_valid_element(i)) continue;
                    auto idx = acc_g.get_multidimensional_index(i);
                    const float xs = simd_shuffle(xs_l, ushort(idx[1]));
                    const float sx = simd_shuffle(so_l.x, ushort(idx[0]));
                    const float sy = simd_shuffle(so_l.y, ushort(idx[0]));
                    tot1[i] = fma(sy, xs, fma(sx, acc_g[i], tot1[i]));
                }
            }
        }
    } else {
        for (uint g = g0; g < g1; ++g) {
            const float xs_l = (lane < uint(M)) ? m4_load_xsum_g256(x_sum, lane, g, G, xsum_s64) : 0.0f;
            auto mX = tX.slice(int(g << 8), 0);
            {
                const uint64_t tidx = uint64_t(nt_base) * uint64_t(G) + uint64_t(g);
                const float2 so_l = float2(d.wso[tidx * 32ull + uint64_t(lane)]);
                auto tW = tensor<device metal::uint4b_format, dextents<int32_t, 2>, tensor_inline>(
                    (device uchar *)(d.wp + tidx * 4096ull), dextents<int32_t, 2>(256, 32), array<int32_t, 2>{1, 256});
                op.run(mX, tW, acc_g);
                #pragma unroll
                for (uint16_t i = 0; i < cap; ++i) {
                    if (!acc_g.is_valid_element(i)) continue;
                    auto idx = acc_g.get_multidimensional_index(i);
                    const float xs = simd_shuffle(xs_l, ushort(idx[1]));
                    const float sx = simd_shuffle(so_l.x, ushort(idx[0]));
                    const float sy = simd_shuffle(so_l.y, ushort(idx[0]));
                    tot0[i] = fma(sy, xs, fma(sx, acc_g[i], tot0[i]));
                }
            }
            if (has1) {
                const uint64_t tidx = uint64_t(nt_base + 1u) * uint64_t(G) + uint64_t(g);
                const float2 so_l = float2(d.wso[tidx * 32ull + uint64_t(lane)]);
                auto tW = tensor<device metal::uint4b_format, dextents<int32_t, 2>, tensor_inline>(
                    (device uchar *)(d.wp + tidx * 4096ull), dextents<int32_t, 2>(256, 32), array<int32_t, 2>{1, 256});
                op.run(mX, tW, acc_g);
                #pragma unroll
                for (uint16_t i = 0; i < cap; ++i) {
                    if (!acc_g.is_valid_element(i)) continue;
                    auto idx = acc_g.get_multidimensional_index(i);
                    const float xs = simd_shuffle(xs_l, ushort(idx[1]));
                    const float sx = simd_shuffle(so_l.x, ushort(idx[0]));
                    const float sy = simd_shuffle(so_l.y, ushort(idx[0]));
                    tot1[i] = fma(sy, xs, fma(sx, acc_g[i], tot1[i]));
                }
            }
        }
    }

    constexpr uint BN = uint(BN_TILES) * 32u;
    constexpr uint tile_elems = uint(BM) * BN;
    threadgroup float red[KS][tile_elems];
    #pragma unroll
    for (uint16_t i = 0; i < cap; ++i) {
        if (!tot0.is_valid_element(i)) continue;
        auto idx = tot0.get_multidimensional_index(i);
        red[sg][idx[1] * int(BN) + idx[0]] = tot0[i];
        if (has1) red[sg][idx[1] * int(BN) + 32 + idx[0]] = tot1[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint elem = tid; elem < tile_elems; elem += uint(KS) * 32u) {
        const int r = int(elem / BN);
        const int c = int(elem % BN);
        if (r < M && n0 + c < N) {
            float s = 0.0f;
            {
                #pragma clang fp reassociate(off)
                for (uint k = 0u; k < uint(KS); ++k) s = s + red[k][elem];
            }
            if (apply_softcap != 0u) s = softcap * tanh(clamp((s * mult) / softcap, -20.0f, 20.0f));
            Y[uint64_t(r) * uint64_t(N) + uint64_t(n0 + c)] = s;
        }
    }
}

template [[host_name("mg_m4_q4_dec_nosal_n32_ks8_m8")]]
kernel void mg_m4_q4_dec_nosal_t<8, 1, 8>(
    device const bfloat *, device const MGLinearDesc *, device float *, device const float *,
    constant MGParams &, uint3, uint, uint, uint);

template [[host_name("mg_m4_q4_dec_nosal_n64_ks4_m8")]]
kernel void mg_m4_q4_dec_nosal_t<8, 2, 4>(
    device const bfloat *, device const MGLinearDesc *, device float *, device const float *,
    constant MGParams &, uint3, uint, uint, uint);

template [[host_name("mg_m4_q4_dec_nosal_n32_ks8_m16")]]
kernel void mg_m4_q4_dec_nosal_t<16, 1, 8>(
    device const bfloat *, device const MGLinearDesc *, device float *, device const float *,
    constant MGParams &, uint3, uint, uint, uint);

template [[host_name("mg_m4_q4_dec_nosal_n64_ks4_m16")]]
kernel void mg_m4_q4_dec_nosal_t<16, 2, 4>(
    device const bfloat *, device const MGLinearDesc *, device float *, device const float *,
    constant MGParams &, uint3, uint, uint, uint);

template [[host_name("mg_m4_q4_dec_n64_m16_argmax")]]
kernel void mg_m4_q4_dec_n64_argmax_t<16>(
    device const bfloat *, device const MGLinearDesc *, device float *, device const float *,
    device uint *, device atomic_uint *, constant MGParams &, uint3, uint, uint);

template <int BM>
kernel void mg_m4_q4_dec_gs64_t(
    device const bfloat           *X       [[buffer(0)]],
    device const MGLinearDesc     *descs   [[buffer(1)]],
    device float                  *Y       [[buffer(2)]],
    device const float            *x_sum   [[buffer(3)]],
    device coherent(device) float *PartSal [[buffer(4)]],
    device atomic_uint            *locks   [[buffer(5)]],
    constant MGParams             &p       [[buffer(11)]],
    uint3 gid                              [[threadgroup_position_in_grid]],
    uint tid                               [[thread_index_in_threadgroup]],
    uint lane                              [[thread_index_in_simdgroup]])
{
    const int M = int(p.u[0]);
    const int N = int(p.u[1]);
    const int K = int(p.u[2]);
    const uint desc_idx = p.u[3];
    const uint xsum_s64 = p.u[7];
    const uint SK = (p.u[8] > 1u) ? p.u[8] : 1u;
    const uint nt = gid.x;
    const uint sk = gid.z;
    const int n0 = int(nt) * 32;
    if (n0 >= N || sk >= SK) return;

    const MGLinearDesc d = descs[desc_idx];
    const uint G = uint(K) >> 8;
    const uint g0 = (sk * G) / SK;
    const uint g1 = ((sk + 1u) * G) / SK;

    auto tX = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        (device bfloat *)X, dextents<int32_t, 2>(K, M));
    constexpr auto mdesc = matmul2d_descriptor(
        BM, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<mdesc, execution_simdgroups<4>> op;
    auto mX0 = tX.slice(0, 0);
    auto tW0 = tensor<device metal::uint4b_format, dextents<int32_t, 2>, tensor_inline>(
        (device uchar *)d.wp, dextents<int32_t, 2>(64, 32), array<int32_t, 2>{1, 256});
    auto acc_g = op.template get_destination_cooperative_tensor<decltype(mX0), decltype(tW0), float>();
    auto tot = op.template get_destination_cooperative_tensor<decltype(mX0), decltype(tW0), float>();
    const uint16_t cap = acc_g.get_capacity();
    #pragma unroll
    for (uint16_t i = 0; i < cap; ++i) tot[i] = 0.0f;

    const uint64_t nt_g = uint64_t(nt) * uint64_t(G);
    for (uint g = g0; g < g1; ++g) {
        const uint64_t tidx = nt_g + uint64_t(g);
        #pragma unroll
        for (uint sub = 0u; sub < 4u; ++sub) {
            const float xs_l = (lane < uint(M)) ? m4_load_xsum_gs64(x_sum, lane, g, sub, G, xsum_s64) : 0.0f;
            const float2 so_l = float2(d.wso[tidx * 128ull + uint64_t(sub) * 32ull + uint64_t(lane)]);
            auto mX = tX.slice(int((g << 8) + (sub << 6)), 0);
            auto tW = tensor<device metal::uint4b_format, dextents<int32_t, 2>, tensor_inline>(
                (device uchar *)(d.wp + tidx * 4096ull + uint64_t(sub) * 32ull),
                dextents<int32_t, 2>(64, 32), array<int32_t, 2>{1, 256});
            op.run(mX, tW, acc_g);
            #pragma unroll
            for (uint16_t i = 0; i < cap; ++i) {
                if (!acc_g.is_valid_element(i)) continue;
                auto idx = acc_g.get_multidimensional_index(i);
                const float xs = simd_shuffle(xs_l, ushort(idx[1]));
                const float sx = simd_shuffle(so_l.x, ushort(idx[0]));
                const float sy = simd_shuffle(so_l.y, ushort(idx[0]));
                tot[i] = fma(sy, xs, fma(sx, acc_g[i], tot[i]));
            }
        }
    }

    if (SK == 1u) {
        #pragma unroll
        for (uint16_t i = 0; i < cap; ++i) {
            if (!tot.is_valid_element(i)) continue;
            auto idx = tot.get_multidimensional_index(i);
            if (idx[1] < M && n0 + idx[0] < N) {
                Y[uint64_t(idx[1]) * uint64_t(N) + uint64_t(n0 + idx[0])] = tot[i];
            }
        }
        return;
    }

    const uint tile_elems = uint(BM * 32);
    const uint64_t tile_base = uint64_t(nt) * uint64_t(SK) * uint64_t(tile_elems);
    const uint64_t my_base = tile_base + uint64_t(sk) * uint64_t(tile_elems);
    #pragma unroll
    for (uint16_t i = 0; i < cap; ++i) {
        if (!tot.is_valid_element(i)) continue;
        auto idx = tot.get_multidimensional_index(i);
        PartSal[my_base + uint64_t(idx[1] * 32 + idx[0])] = tot[i];
    }
    threadgroup_barrier(mem_flags::mem_device);
    threadgroup uint is_last[1];
    if (tid == 0u) {
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
        const uint prev = atomic_fetch_add_explicit(&locks[nt], 1u, memory_order_relaxed);
        if (prev == SK - 1u) {
            atomic_store_explicit(&locks[nt], 0u, memory_order_relaxed);
            is_last[0] = 1u;
        } else {
            is_last[0] = 0u;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (is_last[0] == 0u) return;
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);

    for (uint elem = tid; elem < tile_elems; elem += 128u) {
        const int r = int(elem >> 5);
        const int c = int(elem & 31u);
        if (r < M && n0 + c < N) {
            float s = 0.0f;
            {
                #pragma clang fp reassociate(off)
                for (uint k = 0u; k < SK; ++k) s = s + PartSal[tile_base + uint64_t(k) * uint64_t(tile_elems) + uint64_t(elem)];
            }
            Y[uint64_t(r) * uint64_t(N) + uint64_t(n0 + c)] = s;
        }
    }
}

template [[host_name("mg_m4_q4_dec_gs64_m8")]]
kernel void mg_m4_q4_dec_gs64_t<8>(
    device const bfloat *, device const MGLinearDesc *, device float *, device const float *,
    device coherent(device) float *, device atomic_uint *, constant MGParams &, uint3, uint, uint);

template [[host_name("mg_m4_q4_dec_gs64_m16")]]
kernel void mg_m4_q4_dec_gs64_t<16>(
    device const bfloat *, device const MGLinearDesc *, device float *, device const float *,
    device coherent(device) float *, device atomic_uint *, constant MGParams &, uint3, uint, uint);

template <int BM>
kernel void mg_m4_q4_multi_dec_t(
    device const bfloat           *X       [[buffer(0)]],
    device const MGLinearDesc     *descs   [[buffer(1)]],
    device float                  *Y0      [[buffer(2)]],
    device float                  *Y1      [[buffer(3)]],
    device float                  *Y2      [[buffer(4)]],
    device float                  *Y3      [[buffer(5)]],
    device const float            *x_sum   [[buffer(6)]],
    device coherent(device) float *PartSal [[buffer(7)]],
    device atomic_uint            *locks   [[buffer(8)]],
    constant MGParams             &p       [[buffer(11)]],
    uint3 gid                              [[threadgroup_position_in_grid]],
    uint tid                               [[thread_index_in_threadgroup]],
    uint lane                              [[thread_index_in_simdgroup]])
{
    const int M = int(p.u[0]);
    const int K = int(p.u[1]);
    const uint n_projs = p.u[2];
    const uint desc_base = p.u[3];
    const uint SK = (p.u[4] > 1u) ? p.u[4] : 1u;
    const uint gx = gid.x;
    const uint sk = gid.z;
    if (sk >= SK) return;

    const uint t0 = descs[desc_base + 0u].N >> 5;
    const uint t1 = (n_projs > 1u) ? (descs[desc_base + 1u].N >> 5) : 0u;
    const uint t2 = (n_projs > 2u) ? (descs[desc_base + 2u].N >> 5) : 0u;
    uint proj_i, nt;
    device float *Y_ptr;
    if (gx < t0) { proj_i = 0u; nt = gx; Y_ptr = Y0; }
    else if (gx < t0 + t1) { proj_i = 1u; nt = gx - t0; Y_ptr = Y1; }
    else if (gx < t0 + t1 + t2) { proj_i = 2u; nt = gx - t0 - t1; Y_ptr = Y2; }
    else { proj_i = 3u; nt = gx - t0 - t1 - t2; Y_ptr = Y3; }

    const MGLinearDesc d = descs[desc_base + proj_i];
    const int N = int(d.N);
    const int n0 = int(nt) * 32;
    if (n0 >= N) return;

    const uint G = uint(K) >> 8;
    const uint g0 = (sk * G) / SK;
    const uint g1 = ((sk + 1u) * G) / SK;

    auto tX = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        (device bfloat *)X, dextents<int32_t, 2>(K, M));
    constexpr auto mdesc = matmul2d_descriptor(
        BM, 32, 256, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<mdesc, execution_simdgroups<4>> op;
    auto mX0 = tX.slice(0, 0);
    auto tW0 = tensor<device metal::uint4b_format, dextents<int32_t, 2>, tensor_inline>(
        (device uchar *)d.wp, dextents<int32_t, 2>(256, 32), array<int32_t, 2>{1, 256});
    auto acc_g = op.template get_destination_cooperative_tensor<decltype(mX0), decltype(tW0), float>();
    auto tot = op.template get_destination_cooperative_tensor<decltype(mX0), decltype(tW0), float>();
    const uint16_t cap = acc_g.get_capacity();
    #pragma unroll
    for (uint16_t i = 0; i < cap; ++i) tot[i] = 0.0f;

    const uint64_t nt_g = uint64_t(nt) * uint64_t(G);
    const bool full_m = (M == BM);
    if (full_m) {
        for (uint g = g0; g < g1; ++g) {
            const uint64_t tidx = nt_g + uint64_t(g);
            const float xs_l = (lane < uint(BM)) ? x_sum[uint64_t(lane) * uint64_t(G) + uint64_t(g)] : 0.0f;
            const float2 so_l = float2(d.wso[tidx * 32ull + uint64_t(lane)]);
            auto mX = tX.template slice<256, BM>(int(g << 8), 0);
            auto tW = tensor<device metal::uint4b_format, dextents<int32_t, 2>, tensor_inline>(
                (device uchar *)(d.wp + tidx * 4096ull), dextents<int32_t, 2>(256, 32), array<int32_t, 2>{1, 256});
            op.run(mX, tW, acc_g);
            #pragma unroll
            for (uint16_t i = 0; i < cap; ++i) {
                if (!acc_g.is_valid_element(i)) continue;
                auto idx = acc_g.get_multidimensional_index(i);
                const float xs = simd_shuffle(xs_l, ushort(idx[1]));
                const float sx = simd_shuffle(so_l.x, ushort(idx[0]));
                const float sy = simd_shuffle(so_l.y, ushort(idx[0]));
                tot[i] = fma(sy, xs, fma(sx, acc_g[i], tot[i]));
            }
        }
    } else {
        for (uint g = g0; g < g1; ++g) {
            const uint64_t tidx = nt_g + uint64_t(g);
            const float xs_l = (lane < uint(M)) ? x_sum[uint64_t(lane) * uint64_t(G) + uint64_t(g)] : 0.0f;
            const float2 so_l = float2(d.wso[tidx * 32ull + uint64_t(lane)]);
            auto mX = tX.slice(int(g << 8), 0);
            auto tW = tensor<device metal::uint4b_format, dextents<int32_t, 2>, tensor_inline>(
                (device uchar *)(d.wp + tidx * 4096ull), dextents<int32_t, 2>(256, 32), array<int32_t, 2>{1, 256});
            op.run(mX, tW, acc_g);
            #pragma unroll
            for (uint16_t i = 0; i < cap; ++i) {
                if (!acc_g.is_valid_element(i)) continue;
                auto idx = acc_g.get_multidimensional_index(i);
                const float xs = simd_shuffle(xs_l, ushort(idx[1]));
                const float sx = simd_shuffle(so_l.x, ushort(idx[0]));
                const float sy = simd_shuffle(so_l.y, ushort(idx[0]));
                tot[i] = fma(sy, xs, fma(sx, acc_g[i], tot[i]));
            }
        }
    }

    if (SK == 1u) {
        #pragma unroll
        for (uint16_t i = 0; i < cap; ++i) {
            if (!tot.is_valid_element(i)) continue;
            auto idx = tot.get_multidimensional_index(i);
            if (idx[1] < M && n0 + idx[0] < N) {
                Y_ptr[uint64_t(idx[1]) * uint64_t(N) + uint64_t(n0 + idx[0])] = tot[i];
            }
        }
        return;
    }

    const uint tile_elems = uint(BM * 32);
    const uint64_t tile_base = uint64_t(gx) * uint64_t(SK) * uint64_t(tile_elems);
    const uint64_t my_base = tile_base + uint64_t(sk) * uint64_t(tile_elems);
    #pragma unroll
    for (uint16_t i = 0; i < cap; ++i) {
        if (!tot.is_valid_element(i)) continue;
        auto idx = tot.get_multidimensional_index(i);
        PartSal[my_base + uint64_t(idx[1] * 32 + idx[0])] = tot[i];
    }
    threadgroup_barrier(mem_flags::mem_device);
    threadgroup uint is_last[1];
    if (tid == 0u) {
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
        const uint prev = atomic_fetch_add_explicit(&locks[gx], 1u, memory_order_relaxed);
        if (prev == SK - 1u) {
            atomic_store_explicit(&locks[gx], 0u, memory_order_relaxed);
            is_last[0] = 1u;
        } else {
            is_last[0] = 0u;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (is_last[0] == 0u) return;
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);

    for (uint elem = tid; elem < tile_elems; elem += 128u) {
        const int r = int(elem >> 5);
        const int c = int(elem & 31u);
        if (r < M && n0 + c < N) {
            float s = 0.0f;
            {
                #pragma clang fp reassociate(off)
                for (uint k = 0u; k < SK; ++k) s = s + PartSal[tile_base + uint64_t(k) * uint64_t(tile_elems) + uint64_t(elem)];
            }
            Y_ptr[uint64_t(r) * uint64_t(N) + uint64_t(n0 + c)] = s;
        }
    }
}

template [[host_name("mg_m4_q4_multi_dec_m8")]]
kernel void mg_m4_q4_multi_dec_t<8>(
    device const bfloat *, device const MGLinearDesc *, device float *, device float *,
    device float *, device float *, device const float *,
    device coherent(device) float *, device atomic_uint *, constant MGParams &, uint3, uint, uint);

template <int BM, int KS>
kernel void mg_m4_q4_multi_dec_nosal_t(
    device const bfloat       *X     [[buffer(0)]],
    device const MGLinearDesc *descs [[buffer(1)]],
    device float              *Y0    [[buffer(2)]],
    device float              *Y1    [[buffer(3)]],
    device float              *Y2    [[buffer(4)]],
    device float              *Y3    [[buffer(5)]],
    device const float        *x_sum [[buffer(6)]],
    constant MGParams         &p     [[buffer(11)]],
    uint3 gid                        [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint sg                          [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]])
{
    const int M = int(p.u[0]);
    const int K = int(p.u[1]);
    const uint n_projs = p.u[2];
    const uint desc_base = p.u[3];
    const uint gx = gid.x;

    const uint t0 = descs[desc_base + 0u].N >> 5;
    const uint t1 = (n_projs > 1u) ? (descs[desc_base + 1u].N >> 5) : 0u;
    const uint t2 = (n_projs > 2u) ? (descs[desc_base + 2u].N >> 5) : 0u;
    uint proj_i, nt;
    device float *Y_ptr;
    if (gx < t0) { proj_i = 0u; nt = gx; Y_ptr = Y0; }
    else if (gx < t0 + t1) { proj_i = 1u; nt = gx - t0; Y_ptr = Y1; }
    else if (gx < t0 + t1 + t2) { proj_i = 2u; nt = gx - t0 - t1; Y_ptr = Y2; }
    else { proj_i = 3u; nt = gx - t0 - t1 - t2; Y_ptr = Y3; }

    const MGLinearDesc d = descs[desc_base + proj_i];
    const int N = int(d.N);
    const int n0 = int(nt) * 32;
    if (n0 >= N) return;

    const uint G = uint(K) >> 8;
    const uint g0 = (sg * G) / uint(KS);
    const uint g1 = ((sg + 1u) * G) / uint(KS);

    auto tX = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        (device bfloat *)X, dextents<int32_t, 2>(K, M));
    constexpr auto mdesc = matmul2d_descriptor(
        BM, 32, 256, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<mdesc, execution_simdgroup> op;
    auto mX0 = tX.slice(0, 0);
    auto tW0 = tensor<device metal::uint4b_format, dextents<int32_t, 2>, tensor_inline>(
        (device uchar *)d.wp, dextents<int32_t, 2>(256, 32), array<int32_t, 2>{1, 256});
    auto acc_g = op.template get_destination_cooperative_tensor<decltype(mX0), decltype(tW0), float>();
    auto tot = op.template get_destination_cooperative_tensor<decltype(mX0), decltype(tW0), float>();
    const uint16_t cap = acc_g.get_capacity();
    #pragma unroll
    for (uint16_t i = 0; i < cap; ++i) tot[i] = 0.0f;

    const uint64_t nt_g = uint64_t(nt) * uint64_t(G);
    const bool full_m = (M == BM);
    if (full_m) {
        for (uint g = g0; g < g1; ++g) {
            const uint64_t tidx = nt_g + uint64_t(g);
            const float xs_l = (lane < uint(BM)) ? x_sum[uint64_t(lane) * uint64_t(G) + uint64_t(g)] : 0.0f;
            const float2 so_l = float2(d.wso[tidx * 32ull + uint64_t(lane)]);
            auto mX = tX.template slice<256, BM>(int(g << 8), 0);
            auto tW = tensor<device metal::uint4b_format, dextents<int32_t, 2>, tensor_inline>(
                (device uchar *)(d.wp + tidx * 4096ull), dextents<int32_t, 2>(256, 32), array<int32_t, 2>{1, 256});
            op.run(mX, tW, acc_g);
            #pragma unroll
            for (uint16_t i = 0; i < cap; ++i) {
                if (!acc_g.is_valid_element(i)) continue;
                auto idx = acc_g.get_multidimensional_index(i);
                const float xs = simd_shuffle(xs_l, ushort(idx[1]));
                const float sx = simd_shuffle(so_l.x, ushort(idx[0]));
                const float sy = simd_shuffle(so_l.y, ushort(idx[0]));
                tot[i] = fma(sy, xs, fma(sx, acc_g[i], tot[i]));
            }
        }
    } else {
        for (uint g = g0; g < g1; ++g) {
            const uint64_t tidx = nt_g + uint64_t(g);
            const float xs_l = (lane < uint(M)) ? x_sum[uint64_t(lane) * uint64_t(G) + uint64_t(g)] : 0.0f;
            const float2 so_l = float2(d.wso[tidx * 32ull + uint64_t(lane)]);
            auto mX = tX.slice(int(g << 8), 0);
            auto tW = tensor<device metal::uint4b_format, dextents<int32_t, 2>, tensor_inline>(
                (device uchar *)(d.wp + tidx * 4096ull), dextents<int32_t, 2>(256, 32), array<int32_t, 2>{1, 256});
            op.run(mX, tW, acc_g);
            #pragma unroll
            for (uint16_t i = 0; i < cap; ++i) {
                if (!acc_g.is_valid_element(i)) continue;
                auto idx = acc_g.get_multidimensional_index(i);
                const float xs = simd_shuffle(xs_l, ushort(idx[1]));
                const float sx = simd_shuffle(so_l.x, ushort(idx[0]));
                const float sy = simd_shuffle(so_l.y, ushort(idx[0]));
                tot[i] = fma(sy, xs, fma(sx, acc_g[i], tot[i]));
            }
        }
    }

    constexpr uint tile_elems = uint(BM) * 32u;
    threadgroup float red[KS][tile_elems];
    #pragma unroll
    for (uint16_t i = 0; i < cap; ++i) {
        if (!tot.is_valid_element(i)) continue;
        auto idx = tot.get_multidimensional_index(i);
        red[sg][idx[1] * 32 + idx[0]] = tot[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint elem = tid; elem < tile_elems; elem += uint(KS) * 32u) {
        const int r = int(elem >> 5);
        const int c = int(elem & 31u);
        if (r < M && n0 + c < N) {
            float s = 0.0f;
            {
                #pragma clang fp reassociate(off)
                for (uint k = 0u; k < uint(KS); ++k) s = s + red[k][elem];
            }
            Y_ptr[uint64_t(r) * uint64_t(N) + uint64_t(n0 + c)] = s;
        }
    }
}

template [[host_name("mg_m4_q4_multi_dec_nosal_ks4_m8")]]
kernel void mg_m4_q4_multi_dec_nosal_t<8, 4>(
    device const bfloat *, device const MGLinearDesc *, device float *, device float *,
    device float *, device float *, device const float *, constant MGParams &, uint3, uint, uint, uint);

template [[host_name("mg_m4_q4_multi_dec_nosal_ks4_m16")]]
kernel void mg_m4_q4_multi_dec_nosal_t<16, 4>(
    device const bfloat *, device const MGLinearDesc *, device float *, device float *,
    device float *, device float *, device const float *, constant MGParams &, uint3, uint, uint, uint);

template [[host_name("mg_m4_q4_multi_dec_nosal_ks8_m16")]]
kernel void mg_m4_q4_multi_dec_nosal_t<16, 8>(
    device const bfloat *, device const MGLinearDesc *, device float *, device float *,
    device float *, device float *, device const float *, constant MGParams &, uint3, uint, uint, uint);

template [[host_name("mg_m4_q4_multi_dec_m16")]]
kernel void mg_m4_q4_multi_dec_t<16>(
    device const bfloat *, device const MGLinearDesc *, device float *, device float *,
    device float *, device float *, device const float *,
    device coherent(device) float *, device atomic_uint *, constant MGParams &, uint3, uint, uint);

template <int BM>
kernel void mg_m4_q4_gu_dec_t(
    device const bfloat       *X         [[buffer(0)]],
    device const MGLinearDesc *descs     [[buffer(1)]],
    device bfloat             *out_bf16  [[buffer(2)]],
    device const float        *x_sum_in  [[buffer(3)]],
    device float              *x_sum_out [[buffer(4)]],
    constant MGParams         &p         [[buffer(11)]],
    uint2 gid                            [[threadgroup_position_in_grid]],
    uint sg                              [[simdgroup_index_in_threadgroup]],
    uint lane                            [[thread_index_in_simdgroup]])
{
    const int M = int(p.u[0]);
    const int N = int(p.u[1]);
    const int K = int(p.u[2]);
    const uint desc_base = p.u[3];
    const uint nt = gid.x;
    const int n0 = int(nt) * 32;
    if (n0 >= N) return;

    const MGLinearDesc dg = descs[desc_base];
    const MGLinearDesc du = descs[desc_base + 1u];
    const uint G = uint(K) >> 8;

    auto tX = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        (device bfloat *)X, dextents<int32_t, 2>(K, M));
    constexpr auto mdesc = matmul2d_descriptor(
        BM, 32, 256, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<mdesc, execution_simdgroups<4>> op;
    auto mX0 = tX.slice(0, 0);
    auto tW0 = tensor<device metal::uint4b_format, dextents<int32_t, 2>, tensor_inline>(
        (device uchar *)dg.wp, dextents<int32_t, 2>(256, 32), array<int32_t, 2>{1, 256});
    auto acc = op.template get_destination_cooperative_tensor<decltype(mX0), decltype(tW0), float>();
    auto tg = op.template get_destination_cooperative_tensor<decltype(mX0), decltype(tW0), float>();
    auto tu = op.template get_destination_cooperative_tensor<decltype(mX0), decltype(tW0), float>();
    const uint16_t cap = acc.get_capacity();
    #pragma unroll
    for (uint16_t i = 0; i < cap; ++i) { tg[i] = 0.0f; tu[i] = 0.0f; }

    const uint64_t nt_g = uint64_t(nt) * uint64_t(G);
    const bool full_m = (M == BM);
    if (full_m) {
        for (uint g = 0u; g < G; ++g) {
            const uint64_t tidx = nt_g + uint64_t(g);
            const float xs_l = (lane < uint(BM)) ? x_sum_in[uint64_t(lane) * uint64_t(G) + uint64_t(g)] : 0.0f;
            const float2 sog = float2(dg.wso[tidx * 32ull + uint64_t(lane)]);
            const float2 sou = float2(du.wso[tidx * 32ull + uint64_t(lane)]);
            auto mX = tX.template slice<256, BM>(int(g << 8), 0);
            {
                auto tWg = tensor<device metal::uint4b_format, dextents<int32_t, 2>, tensor_inline>(
                    (device uchar *)(dg.wp + tidx * 4096ull), dextents<int32_t, 2>(256, 32), array<int32_t, 2>{1, 256});
                op.run(mX, tWg, acc);
                #pragma unroll
                for (uint16_t i = 0; i < cap; ++i) {
                    if (!acc.is_valid_element(i)) continue;
                    auto idx = acc.get_multidimensional_index(i);
                    const float xs = simd_shuffle(xs_l, ushort(idx[1]));
                    const float sx = simd_shuffle(sog.x, ushort(idx[0]));
                    const float sy = simd_shuffle(sog.y, ushort(idx[0]));
                    tg[i] = fma(sy, xs, fma(sx, acc[i], tg[i]));
                }
            }
            {
                auto tWu = tensor<device metal::uint4b_format, dextents<int32_t, 2>, tensor_inline>(
                    (device uchar *)(du.wp + tidx * 4096ull), dextents<int32_t, 2>(256, 32), array<int32_t, 2>{1, 256});
                op.run(mX, tWu, acc);
                #pragma unroll
                for (uint16_t i = 0; i < cap; ++i) {
                    if (!acc.is_valid_element(i)) continue;
                    auto idx = acc.get_multidimensional_index(i);
                    const float xs = simd_shuffle(xs_l, ushort(idx[1]));
                    const float sx = simd_shuffle(sou.x, ushort(idx[0]));
                    const float sy = simd_shuffle(sou.y, ushort(idx[0]));
                    tu[i] = fma(sy, xs, fma(sx, acc[i], tu[i]));
                }
            }
        }
    } else {
        for (uint g = 0u; g < G; ++g) {
            const uint64_t tidx = nt_g + uint64_t(g);
            const float xs_l = (lane < uint(M)) ? x_sum_in[uint64_t(lane) * uint64_t(G) + uint64_t(g)] : 0.0f;
            const float2 sog = float2(dg.wso[tidx * 32ull + uint64_t(lane)]);
            const float2 sou = float2(du.wso[tidx * 32ull + uint64_t(lane)]);
            auto mX = tX.slice(int(g << 8), 0);
            {
                auto tWg = tensor<device metal::uint4b_format, dextents<int32_t, 2>, tensor_inline>(
                    (device uchar *)(dg.wp + tidx * 4096ull), dextents<int32_t, 2>(256, 32), array<int32_t, 2>{1, 256});
                op.run(mX, tWg, acc);
                #pragma unroll
                for (uint16_t i = 0; i < cap; ++i) {
                    if (!acc.is_valid_element(i)) continue;
                    auto idx = acc.get_multidimensional_index(i);
                    const float xs = simd_shuffle(xs_l, ushort(idx[1]));
                    const float sx = simd_shuffle(sog.x, ushort(idx[0]));
                    const float sy = simd_shuffle(sog.y, ushort(idx[0]));
                    tg[i] = fma(sy, xs, fma(sx, acc[i], tg[i]));
                }
            }
            {
                auto tWu = tensor<device metal::uint4b_format, dextents<int32_t, 2>, tensor_inline>(
                    (device uchar *)(du.wp + tidx * 4096ull), dextents<int32_t, 2>(256, 32), array<int32_t, 2>{1, 256});
                op.run(mX, tWu, acc);
                #pragma unroll
                for (uint16_t i = 0; i < cap; ++i) {
                    if (!acc.is_valid_element(i)) continue;
                    auto idx = acc.get_multidimensional_index(i);
                    const float xs = simd_shuffle(xs_l, ushort(idx[1]));
                    const float sx = simd_shuffle(sou.x, ushort(idx[0]));
                    const float sy = simd_shuffle(sou.y, ushort(idx[0]));
                    tu[i] = fma(sy, xs, fma(sx, acc[i], tu[i]));
                }
            }
        }
    }

    threadgroup bfloat sO[BM][32];
    const float l2e = 1.4426950408889634f;
    #pragma unroll
    for (uint16_t i = 0; i < cap; ++i) {
        if (!tg.is_valid_element(i)) continue;
        auto idx = tg.get_multidimensional_index(i);
        const float gv = tg[i];
        const bool in_n = (n0 + idx[0] < N);
        const bfloat ov = in_n ? bfloat((gv / (1.0f + fast::exp2(-gv * l2e))) * tu[i]) : bfloat(0.0f);
        sO[idx[1]][idx[0]] = ov;
        if (idx[1] < M && in_n) out_bf16[uint64_t(idx[1]) * uint64_t(N) + uint64_t(n0 + idx[0])] = ov;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint G32 = uint(N) >> 5;
    for (uint r = sg; r < uint(M); r += 4u) {
        const float s32 = simd_sum(float(sO[r][lane]));
        if (lane == 0u) x_sum_out[uint64_t(r) * uint64_t(G32) + uint64_t(nt)] = s32;
    }
}

template [[host_name("mg_m4_q4_gu_dec_m8")]]
kernel void mg_m4_q4_gu_dec_t<8>(
    device const bfloat *, device const MGLinearDesc *, device bfloat *, device const float *,
    device float *, constant MGParams &, uint2, uint, uint);

template <int BM, int KS>
kernel void mg_m4_q4_gu_dec_nosal_t(
    device const bfloat       *X         [[buffer(0)]],
    device const MGLinearDesc *descs     [[buffer(1)]],
    device bfloat             *out_bf16  [[buffer(2)]],
    device const float        *x_sum_in  [[buffer(3)]],
    device float              *x_sum_out [[buffer(4)]],
    constant MGParams         &p         [[buffer(11)]],
    uint2 gid                            [[threadgroup_position_in_grid]],
    uint sg                              [[simdgroup_index_in_threadgroup]],
    uint lane                            [[thread_index_in_simdgroup]])
{
    const int M = int(p.u[0]);
    const int N = int(p.u[1]);
    const int K = int(p.u[2]);
    const uint desc_base = p.u[3];
    const uint nt = gid.x;
    const int n0 = int(nt) * 32;
    if (n0 >= N) return;

    const MGLinearDesc dg = descs[desc_base];
    const MGLinearDesc du = descs[desc_base + 1u];
    const uint G = uint(K) >> 8;
    const uint g0 = (sg * G) / uint(KS);
    const uint g1 = ((sg + 1u) * G) / uint(KS);

    auto tX = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        (device bfloat *)X, dextents<int32_t, 2>(K, M));
    constexpr auto mdesc = matmul2d_descriptor(
        BM, 32, 256, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<mdesc, execution_simdgroup> op;
    auto mX0 = tX.slice(0, 0);
    auto tW0 = tensor<device metal::uint4b_format, dextents<int32_t, 2>, tensor_inline>(
        (device uchar *)dg.wp, dextents<int32_t, 2>(256, 32), array<int32_t, 2>{1, 256});
    auto acc = op.template get_destination_cooperative_tensor<decltype(mX0), decltype(tW0), float>();
    auto tg = op.template get_destination_cooperative_tensor<decltype(mX0), decltype(tW0), float>();
    auto tu = op.template get_destination_cooperative_tensor<decltype(mX0), decltype(tW0), float>();
    const uint16_t cap = acc.get_capacity();
    #pragma unroll
    for (uint16_t i = 0; i < cap; ++i) { tg[i] = 0.0f; tu[i] = 0.0f; }

    const uint64_t nt_g = uint64_t(nt) * uint64_t(G);
    const bool full_m = (M == BM);
    if (full_m) {
        for (uint g = g0; g < g1; ++g) {
            const uint64_t tidx = nt_g + uint64_t(g);
            const float xs_l = (lane < uint(BM)) ? x_sum_in[uint64_t(lane) * uint64_t(G) + uint64_t(g)] : 0.0f;
            const float2 sog = float2(dg.wso[tidx * 32ull + uint64_t(lane)]);
            const float2 sou = float2(du.wso[tidx * 32ull + uint64_t(lane)]);
            auto mX = tX.template slice<256, BM>(int(g << 8), 0);
            {
                auto tWg = tensor<device metal::uint4b_format, dextents<int32_t, 2>, tensor_inline>(
                    (device uchar *)(dg.wp + tidx * 4096ull), dextents<int32_t, 2>(256, 32), array<int32_t, 2>{1, 256});
                op.run(mX, tWg, acc);
                #pragma unroll
                for (uint16_t i = 0; i < cap; ++i) {
                    if (!acc.is_valid_element(i)) continue;
                    auto idx = acc.get_multidimensional_index(i);
                    const float xs = simd_shuffle(xs_l, ushort(idx[1]));
                    const float sx = simd_shuffle(sog.x, ushort(idx[0]));
                    const float sy = simd_shuffle(sog.y, ushort(idx[0]));
                    tg[i] = fma(sy, xs, fma(sx, acc[i], tg[i]));
                }
            }
            {
                auto tWu = tensor<device metal::uint4b_format, dextents<int32_t, 2>, tensor_inline>(
                    (device uchar *)(du.wp + tidx * 4096ull), dextents<int32_t, 2>(256, 32), array<int32_t, 2>{1, 256});
                op.run(mX, tWu, acc);
                #pragma unroll
                for (uint16_t i = 0; i < cap; ++i) {
                    if (!acc.is_valid_element(i)) continue;
                    auto idx = acc.get_multidimensional_index(i);
                    const float xs = simd_shuffle(xs_l, ushort(idx[1]));
                    const float sx = simd_shuffle(sou.x, ushort(idx[0]));
                    const float sy = simd_shuffle(sou.y, ushort(idx[0]));
                    tu[i] = fma(sy, xs, fma(sx, acc[i], tu[i]));
                }
            }
        }
    } else {
        for (uint g = g0; g < g1; ++g) {
            const uint64_t tidx = nt_g + uint64_t(g);
            const float xs_l = (lane < uint(M)) ? x_sum_in[uint64_t(lane) * uint64_t(G) + uint64_t(g)] : 0.0f;
            const float2 sog = float2(dg.wso[tidx * 32ull + uint64_t(lane)]);
            const float2 sou = float2(du.wso[tidx * 32ull + uint64_t(lane)]);
            auto mX = tX.slice(int(g << 8), 0);
            {
                auto tWg = tensor<device metal::uint4b_format, dextents<int32_t, 2>, tensor_inline>(
                    (device uchar *)(dg.wp + tidx * 4096ull), dextents<int32_t, 2>(256, 32), array<int32_t, 2>{1, 256});
                op.run(mX, tWg, acc);
                #pragma unroll
                for (uint16_t i = 0; i < cap; ++i) {
                    if (!acc.is_valid_element(i)) continue;
                    auto idx = acc.get_multidimensional_index(i);
                    const float xs = simd_shuffle(xs_l, ushort(idx[1]));
                    const float sx = simd_shuffle(sog.x, ushort(idx[0]));
                    const float sy = simd_shuffle(sog.y, ushort(idx[0]));
                    tg[i] = fma(sy, xs, fma(sx, acc[i], tg[i]));
                }
            }
            {
                auto tWu = tensor<device metal::uint4b_format, dextents<int32_t, 2>, tensor_inline>(
                    (device uchar *)(du.wp + tidx * 4096ull), dextents<int32_t, 2>(256, 32), array<int32_t, 2>{1, 256});
                op.run(mX, tWu, acc);
                #pragma unroll
                for (uint16_t i = 0; i < cap; ++i) {
                    if (!acc.is_valid_element(i)) continue;
                    auto idx = acc.get_multidimensional_index(i);
                    const float xs = simd_shuffle(xs_l, ushort(idx[1]));
                    const float sx = simd_shuffle(sou.x, ushort(idx[0]));
                    const float sy = simd_shuffle(sou.y, ushort(idx[0]));
                    tu[i] = fma(sy, xs, fma(sx, acc[i], tu[i]));
                }
            }
        }
    }

    constexpr uint tile_elems = uint(BM) * 32u;
    threadgroup float rg[KS][tile_elems];
    threadgroup float ru[KS][tile_elems];
    #pragma unroll
    for (uint16_t i = 0; i < cap; ++i) {
        if (!tg.is_valid_element(i)) continue;
        auto idx = tg.get_multidimensional_index(i);
        rg[sg][idx[1] * 32 + idx[0]] = tg[i];
        ru[sg][idx[1] * 32 + idx[0]] = tu[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint G32 = uint(N) >> 5;
    const float l2e = 1.4426950408889634f;
    const bool in_n = (n0 + int(lane) < N);
    for (uint r = sg; r < uint(M); r += uint(KS)) {
        const uint elem = r * 32u + lane;
        float gv = 0.0f;
        float uv = 0.0f;
        {
            #pragma clang fp reassociate(off)
            for (uint k = 0u; k < uint(KS); ++k) {
                gv = gv + rg[k][elem];
                uv = uv + ru[k][elem];
            }
        }
        const bfloat ov = in_n ? bfloat((gv / (1.0f + fast::exp2(-gv * l2e))) * uv) : bfloat(0.0f);
        if (in_n) out_bf16[uint64_t(r) * uint64_t(N) + uint64_t(n0) + uint64_t(lane)] = ov;
        const float s32 = simd_sum(float(ov));
        if (lane == 0u) x_sum_out[uint64_t(r) * uint64_t(G32) + uint64_t(nt)] = s32;
    }
}

template [[host_name("mg_m4_q4_gu_dec_m16_nosal_ks4")]]
kernel void mg_m4_q4_gu_dec_nosal_t<16, 4>(
    device const bfloat *, device const MGLinearDesc *, device bfloat *, device const float *,
    device float *, constant MGParams &, uint2, uint, uint);

template [[host_name("mg_m4_q4_gu_dec_m16")]]
kernel void mg_m4_q4_gu_dec_t<16>(
    device const bfloat *, device const MGLinearDesc *, device bfloat *, device const float *,
    device float *, constant MGParams &, uint2, uint, uint);

template <int BM>
kernel void mg_m4_q4_gemm_pf_impl(
    device const bfloat       *X     [[buffer(0)]],
    device const MGLinearDesc *descs [[buffer(1)]],
    device float              *Y     [[buffer(2)]],
    device const float        *x_sum [[buffer(3)]],
    constant MGParams         &p     [[buffer(11)]],
    uint2 gid                        [[threadgroup_position_in_grid]])
{
    const int M = int(p.u[0]);
    const int N = int(p.u[1]);
    const int K = int(p.u[2]);
    const uint desc_idx = p.u[3];
    const uint apply_softcap = p.u[4];
    const float mult = as_type<float>(p.u[5]);
    const float softcap = as_type<float>(p.u[6]);

    const uint nt = gid.x;
    const int n0 = int(nt) * 32;
    const int m0 = int(gid.y) * BM;
    if (m0 >= M || n0 >= N) return;

    const MGLinearDesc d = descs[desc_idx];
    const uint G = uint(K) >> 8;
    const uint G_w = (p.u[7] != 0u) ? p.u[7] : G;

    auto tX = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        (device bfloat *)X, dextents<int32_t, 2>(K, M));
    constexpr auto mdesc = matmul2d_descriptor(
        BM, 32, 256, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<mdesc, execution_simdgroups<4>> op;

    auto mX0 = tX.slice(0, m0);
    auto tW0 = tensor<device metal::uint4b_format, dextents<int32_t, 2>, tensor_inline>(
        (device uchar *)d.wp, dextents<int32_t, 2>(256, 32), array<int32_t, 2>{1, 256});
    auto acc_g = op.template get_destination_cooperative_tensor<decltype(mX0), decltype(tW0), float>();
    auto tot = op.template get_destination_cooperative_tensor<decltype(mX0), decltype(tW0), float>();
    const uint16_t cap = acc_g.get_capacity();
    #pragma unroll
    for (uint16_t i = 0; i < cap; ++i) tot[i] = 0.0f;

    const uint64_t nt_g = uint64_t(nt) * uint64_t(G_w);
    const bool inside_m = (m0 + BM <= M);

    if (inside_m) {
        for (uint g = 0u; g < G; ++g) {
            const uint64_t tidx = nt_g + uint64_t(g);
            auto mX = tX.template slice<256, BM>(int(g << 8), m0);
            auto tW = tensor<device metal::uint4b_format, dextents<int32_t, 2>, tensor_inline>(
                (device uchar *)(d.wp + tidx * 4096ull), dextents<int32_t, 2>(256, 32), array<int32_t, 2>{1, 256});
            op.run(mX, tW, acc_g);
            device const half2 *wso = d.wso + tidx * 32ull;
            #pragma unroll
            for (uint16_t i = 0; i < cap; ++i) {
                if (!acc_g.is_valid_element(i)) continue;
                auto idx = acc_g.get_multidimensional_index(i);
                const float2 so = float2(wso[idx[0]]);
                const float xs = x_sum[uint64_t(m0 + idx[1]) * uint64_t(G) + uint64_t(g)];
                tot[i] = fma(so.y, xs, fma(so.x, acc_g[i], tot[i]));
            }
        }
    } else {
        for (uint g = 0u; g < G; ++g) {
            const uint64_t tidx = nt_g + uint64_t(g);
            auto mX = tX.slice(int(g << 8), m0);
            auto tW = tensor<device metal::uint4b_format, dextents<int32_t, 2>, tensor_inline>(
                (device uchar *)(d.wp + tidx * 4096ull), dextents<int32_t, 2>(256, 32), array<int32_t, 2>{1, 256});
            op.run(mX, tW, acc_g);
            device const half2 *wso = d.wso + tidx * 32ull;
            #pragma unroll
            for (uint16_t i = 0; i < cap; ++i) {
                if (!acc_g.is_valid_element(i)) continue;
                auto idx = acc_g.get_multidimensional_index(i);
                const int gm = m0 + idx[1];
                if (gm < M) {
                    const float xs = x_sum[uint64_t(gm) * uint64_t(G) + uint64_t(g)];
                    const float2 so = float2(wso[idx[0]]);
                    tot[i] = fma(so.y, xs, fma(so.x, acc_g[i], tot[i]));
                }
            }
        }
    }

    for (uint16_t i = 0; i < cap; ++i) {
        if (!tot.is_valid_element(i)) continue;
        auto idx = tot.get_multidimensional_index(i);
        const int gm = m0 + idx[1];
        if (!inside_m && gm >= M) continue;
        float v = tot[i];
        if (apply_softcap != 0u) v = softcap * tanh(clamp((v * mult) / softcap, -20.0f, 20.0f));
        Y[uint64_t(gm) * uint64_t(N) + uint64_t(n0 + idx[0])] = v;
    }
}

template [[host_name("mg_m4_q4_gemm_m32")]]
kernel void mg_m4_q4_gemm_pf_impl<32>(
    device const bfloat *, device const MGLinearDesc *, device float *, device const float *,
    constant MGParams &, uint2);

template [[host_name("mg_m4_q4_gemm_m64")]]
kernel void mg_m4_q4_gemm_pf_impl<64>(
    device const bfloat *, device const MGLinearDesc *, device float *, device const float *,
    constant MGParams &, uint2);

template <int BM>
kernel void mg_m4_q4_multi_pf_impl(
    device const bfloat       *X     [[buffer(0)]],
    device const MGLinearDesc *descs [[buffer(1)]],
    device float              *Y0    [[buffer(2)]],
    device float              *Y1    [[buffer(3)]],
    device float              *Y2    [[buffer(4)]],
    device float              *Y3    [[buffer(5)]],
    device const float        *x_sum [[buffer(6)]],
    constant MGParams         &p     [[buffer(11)]],
    uint2 gid                        [[threadgroup_position_in_grid]])
{
    const int M = int(p.u[0]);
    const int K = int(p.u[1]);
    const uint n_projs = p.u[2];
    const uint desc_base = p.u[3];

    const uint gx = gid.x;
    const int m0 = int(gid.y) * BM;
    if (m0 >= M) return;

    const uint t0 = descs[desc_base + 0u].N >> 5;
    const uint t1 = (n_projs > 1u) ? (descs[desc_base + 1u].N >> 5) : 0u;
    const uint t2 = (n_projs > 2u) ? (descs[desc_base + 2u].N >> 5) : 0u;

    uint proj_i;
    uint nt;
    device float *Y_ptr;
    if (gx < t0) {
        proj_i = 0u; nt = gx; Y_ptr = Y0;
    } else if (gx < t0 + t1) {
        proj_i = 1u; nt = gx - t0; Y_ptr = Y1;
    } else if (gx < t0 + t1 + t2) {
        proj_i = 2u; nt = gx - t0 - t1; Y_ptr = Y2;
    } else {
        proj_i = 3u; nt = gx - t0 - t1 - t2; Y_ptr = Y3;
    }

    const MGLinearDesc d = descs[desc_base + proj_i];
    const int N = int(d.N);
    const int n0 = int(nt) * 32;
    if (n0 >= N) return;

    const uint G = uint(K) >> 8;

    auto tX = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        (device bfloat *)X, dextents<int32_t, 2>(K, M));
    constexpr auto mdesc = matmul2d_descriptor(
        BM, 32, 256, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<mdesc, execution_simdgroups<4>> op;

    auto mX0 = tX.slice(0, m0);
    auto tW0 = tensor<device metal::uint4b_format, dextents<int32_t, 2>, tensor_inline>(
        (device uchar *)d.wp, dextents<int32_t, 2>(256, 32), array<int32_t, 2>{1, 256});
    auto acc_g = op.template get_destination_cooperative_tensor<decltype(mX0), decltype(tW0), float>();
    auto tot = op.template get_destination_cooperative_tensor<decltype(mX0), decltype(tW0), float>();
    const uint16_t cap = acc_g.get_capacity();
    #pragma unroll
    for (uint16_t i = 0; i < cap; ++i) tot[i] = 0.0f;

    const uint64_t nt_g = uint64_t(nt) * uint64_t(G);
    const bool inside_m = (m0 + BM <= M);

    if (inside_m) {
        for (uint g = 0u; g < G; ++g) {
            const uint64_t tidx = nt_g + uint64_t(g);
            auto mX = tX.template slice<256, BM>(int(g << 8), m0);
            auto tW = tensor<device metal::uint4b_format, dextents<int32_t, 2>, tensor_inline>(
                (device uchar *)(d.wp + tidx * 4096ull), dextents<int32_t, 2>(256, 32), array<int32_t, 2>{1, 256});
            op.run(mX, tW, acc_g);
            device const half2 *wso = d.wso + tidx * 32ull;
            #pragma unroll
            for (uint16_t i = 0; i < cap; ++i) {
                if (!acc_g.is_valid_element(i)) continue;
                auto idx = acc_g.get_multidimensional_index(i);
                const float2 so = float2(wso[idx[0]]);
                const float xs = x_sum[uint64_t(m0 + idx[1]) * uint64_t(G) + uint64_t(g)];
                tot[i] = fma(so.y, xs, fma(so.x, acc_g[i], tot[i]));
            }
        }
    } else {
        for (uint g = 0u; g < G; ++g) {
            const uint64_t tidx = nt_g + uint64_t(g);
            auto mX = tX.slice(int(g << 8), m0);
            auto tW = tensor<device metal::uint4b_format, dextents<int32_t, 2>, tensor_inline>(
                (device uchar *)(d.wp + tidx * 4096ull), dextents<int32_t, 2>(256, 32), array<int32_t, 2>{1, 256});
            op.run(mX, tW, acc_g);
            device const half2 *wso = d.wso + tidx * 32ull;
            #pragma unroll
            for (uint16_t i = 0; i < cap; ++i) {
                if (!acc_g.is_valid_element(i)) continue;
                auto idx = acc_g.get_multidimensional_index(i);
                const int gm = m0 + idx[1];
                if (gm < M) {
                    const float xs = x_sum[uint64_t(gm) * uint64_t(G) + uint64_t(g)];
                    const float2 so = float2(wso[idx[0]]);
                    tot[i] = fma(so.y, xs, fma(so.x, acc_g[i], tot[i]));
                }
            }
        }
    }

    for (uint16_t i = 0; i < cap; ++i) {
        if (!tot.is_valid_element(i)) continue;
        auto idx = tot.get_multidimensional_index(i);
        const int gm = m0 + idx[1];
        if (!inside_m && gm >= M) continue;
        Y_ptr[uint64_t(gm) * uint64_t(N) + uint64_t(n0 + idx[0])] = tot[i];
    }
}

template [[host_name("mg_m4_q4_multi_m32")]]
kernel void mg_m4_q4_multi_pf_impl<32>(
    device const bfloat *, device const MGLinearDesc *, device float *, device float *,
    device float *, device float *, device const float *, constant MGParams &, uint2);

template [[host_name("mg_m4_q4_multi_m64")]]
kernel void mg_m4_q4_multi_pf_impl<64>(
    device const bfloat *, device const MGLinearDesc *, device float *, device float *,
    device float *, device float *, device const float *, constant MGParams &, uint2);

template <int BM>
kernel void mg_m4_q4_gate_up_swiglu_pf_impl(
    device const bfloat       *X        [[buffer(0)]],
    device const MGLinearDesc *descs    [[buffer(1)]],
    device bfloat             *out_bf16 [[buffer(2)]],
    device const float        *x_sum    [[buffer(3)]],
    constant MGParams         &p        [[buffer(11)]],
    uint2 gid                           [[threadgroup_position_in_grid]])
{
    const int M = int(p.u[0]);
    const int N = int(p.u[1]);
    const int K = int(p.u[2]);
    const uint desc_base = p.u[3];

    const uint nt = gid.x;
    const int n0 = int(nt) * 32;
    const int m0 = int(gid.y) * BM;
    if (m0 >= M || n0 >= N) return;

    const MGLinearDesc dg = descs[desc_base];
    const MGLinearDesc du = descs[desc_base + 1u];
    const uint G = uint(K) >> 8;

    auto tX = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        (device bfloat *)X, dextents<int32_t, 2>(K, M));
    constexpr auto mdesc = matmul2d_descriptor(
        BM, 32, 256, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<mdesc, execution_simdgroups<4>> op;

    auto mX0 = tX.slice(0, m0);
    auto tW0 = tensor<device metal::uint4b_format, dextents<int32_t, 2>, tensor_inline>(
        (device uchar *)dg.wp, dextents<int32_t, 2>(256, 32), array<int32_t, 2>{1, 256});
    auto acc = op.template get_destination_cooperative_tensor<decltype(mX0), decltype(tW0), float>();
    auto tg = op.template get_destination_cooperative_tensor<decltype(mX0), decltype(tW0), float>();
    auto tu = op.template get_destination_cooperative_tensor<decltype(mX0), decltype(tW0), float>();
    const uint16_t cap = acc.get_capacity();
    #pragma unroll
    for (uint16_t i = 0; i < cap; ++i) { tg[i] = 0.0f; tu[i] = 0.0f; }

    const uint64_t nt_g = uint64_t(nt) * uint64_t(G);
    const bool inside_m = (m0 + BM <= M);

    if (inside_m) {
        for (uint g = 0u; g < G; ++g) {
            const uint64_t tidx = nt_g + uint64_t(g);
            auto mX = tX.template slice<256, BM>(int(g << 8), m0);
            auto tWg = tensor<device metal::uint4b_format, dextents<int32_t, 2>, tensor_inline>(
                (device uchar *)(dg.wp + tidx * 4096ull), dextents<int32_t, 2>(256, 32), array<int32_t, 2>{1, 256});
            op.run(mX, tWg, acc);
            device const half2 *wsog = dg.wso + tidx * 32ull;
            #pragma unroll
            for (uint16_t i = 0; i < cap; ++i) {
                if (!acc.is_valid_element(i)) continue;
                auto idx = acc.get_multidimensional_index(i);
                const float xs = x_sum[uint64_t(m0 + idx[1]) * uint64_t(G) + uint64_t(g)];
                const float2 sog = float2(wsog[idx[0]]);
                tg[i] = fma(sog.y, xs, fma(sog.x, acc[i], tg[i]));
            }
            auto tWu = tensor<device metal::uint4b_format, dextents<int32_t, 2>, tensor_inline>(
                (device uchar *)(du.wp + tidx * 4096ull), dextents<int32_t, 2>(256, 32), array<int32_t, 2>{1, 256});
            op.run(mX, tWu, acc);
            device const half2 *wsou = du.wso + tidx * 32ull;
            #pragma unroll
            for (uint16_t i = 0; i < cap; ++i) {
                if (!acc.is_valid_element(i)) continue;
                auto idx = acc.get_multidimensional_index(i);
                const float xs = x_sum[uint64_t(m0 + idx[1]) * uint64_t(G) + uint64_t(g)];
                const float2 sou = float2(wsou[idx[0]]);
                tu[i] = fma(sou.y, xs, fma(sou.x, acc[i], tu[i]));
            }
        }
    } else {
        for (uint g = 0u; g < G; ++g) {
            const uint64_t tidx = nt_g + uint64_t(g);
            auto mX = tX.slice(int(g << 8), m0);
            auto tWg = tensor<device metal::uint4b_format, dextents<int32_t, 2>, tensor_inline>(
                (device uchar *)(dg.wp + tidx * 4096ull), dextents<int32_t, 2>(256, 32), array<int32_t, 2>{1, 256});
            op.run(mX, tWg, acc);
            device const half2 *wsog = dg.wso + tidx * 32ull;
            #pragma unroll
            for (uint16_t i = 0; i < cap; ++i) {
                if (!acc.is_valid_element(i)) continue;
                auto idx = acc.get_multidimensional_index(i);
                const int gm = m0 + idx[1];
                if (gm < M) {
                    const float xs = x_sum[uint64_t(gm) * uint64_t(G) + uint64_t(g)];
                    const float2 sog = float2(wsog[idx[0]]);
                    tg[i] = fma(sog.y, xs, fma(sog.x, acc[i], tg[i]));
                }
            }
            auto tWu = tensor<device metal::uint4b_format, dextents<int32_t, 2>, tensor_inline>(
                (device uchar *)(du.wp + tidx * 4096ull), dextents<int32_t, 2>(256, 32), array<int32_t, 2>{1, 256});
            op.run(mX, tWu, acc);
            device const half2 *wsou = du.wso + tidx * 32ull;
            #pragma unroll
            for (uint16_t i = 0; i < cap; ++i) {
                if (!acc.is_valid_element(i)) continue;
                auto idx = acc.get_multidimensional_index(i);
                const int gm = m0 + idx[1];
                if (gm < M) {
                    const float xs = x_sum[uint64_t(gm) * uint64_t(G) + uint64_t(g)];
                    const float2 sou = float2(wsou[idx[0]]);
                    tu[i] = fma(sou.y, xs, fma(sou.x, acc[i], tu[i]));
                }
            }
        }
    }

    const float l2e = 1.4426950408889634f;
    for (uint16_t i = 0; i < cap; ++i) {
        if (!tg.is_valid_element(i)) continue;
        auto idx = tg.get_multidimensional_index(i);
        const int gm = m0 + idx[1];
        if (!inside_m && gm >= M) continue;
        const float gv = tg[i];
        out_bf16[uint64_t(gm) * uint64_t(N) + uint64_t(n0 + idx[0])] =
            bfloat((gv / (1.0f + fast::exp2(-gv * l2e))) * tu[i]);
    }
}

template [[host_name("mg_m4_q4_gate_up_swiglu_m32")]]
kernel void mg_m4_q4_gate_up_swiglu_pf_impl<32>(
    device const bfloat *, device const MGLinearDesc *, device bfloat *, device const float *,
    constant MGParams &, uint2);

template [[host_name("mg_m4_q4_gate_up_swiglu_m64")]]
kernel void mg_m4_q4_gate_up_swiglu_pf_impl<64>(
    device const bfloat *, device const MGLinearDesc *, device bfloat *, device const float *,
    constant MGParams &, uint2);

#define M4_STAGED_KLOOP_STATIC(T_X, M0, BASE_WP, BASE_WSO, G_CNT, STAGE, B0, B1, OP, ACC, ROW, SUB) \
    do { \
        uint4 p_cur = *reinterpret_cast<device const uint4 *>((BASE_WP) + uint64_t(SUB) * 16ull); \
        for (uint g = 0u; g < (G_CNT); ++g) { \
            const half2 so = (BASE_WSO)[uint64_t(g) * 32ull]; \
            device const uchar *gwp = (BASE_WP) + uint64_t(g) * 4096ull + uint64_t(SUB) * 16ull; \
            const int kbase = int(g << 8); \
            m4_deq32_to_tg_half(p_cur, so.x, so.y, (STAGE) + (ROW) * 64u + (SUB) * 32u); \
            threadgroup_barrier(mem_flags::mem_threadgroup); \
            p_cur = *reinterpret_cast<device const uint4 *>(gwp + 32ull); \
            { auto sX0 = (T_X).template slice<64, 32>(kbase + 0, (M0)); (OP).run(sX0, (B0), (ACC)); } \
            m4_deq32_to_tg_half(p_cur, so.x, so.y, (STAGE) + 2048u + (ROW) * 64u + (SUB) * 32u); \
            threadgroup_barrier(mem_flags::mem_threadgroup); \
            p_cur = *reinterpret_cast<device const uint4 *>(gwp + 64ull); \
            { auto sX1 = (T_X).template slice<64, 32>(kbase + 64, (M0)); (OP).run(sX1, (B1), (ACC)); } \
            m4_deq32_to_tg_half(p_cur, so.x, so.y, (STAGE) + (ROW) * 64u + (SUB) * 32u); \
            threadgroup_barrier(mem_flags::mem_threadgroup); \
            p_cur = *reinterpret_cast<device const uint4 *>(gwp + 96ull); \
            { auto sX2 = (T_X).template slice<64, 32>(kbase + 128, (M0)); (OP).run(sX2, (B0), (ACC)); } \
            m4_deq32_to_tg_half(p_cur, so.x, so.y, (STAGE) + 2048u + (ROW) * 64u + (SUB) * 32u); \
            threadgroup_barrier(mem_flags::mem_threadgroup); \
            if (g + 1u < (G_CNT)) p_cur = *reinterpret_cast<device const uint4 *>(gwp + 4096ull); \
            { auto sX3 = (T_X).template slice<64, 32>(kbase + 192, (M0)); (OP).run(sX3, (B1), (ACC)); } \
        } \
    } while (0)

#define M4_STAGED_KLOOP_DYN(T_X, M0, BASE_WP, BASE_WSO, G_CNT, STAGE, B0, B1, OP, ACC, ROW, SUB) \
    do { \
        uint4 p_cur = *reinterpret_cast<device const uint4 *>((BASE_WP) + uint64_t(SUB) * 16ull); \
        for (uint g = 0u; g < (G_CNT); ++g) { \
            const half2 so = (BASE_WSO)[uint64_t(g) * 32ull]; \
            device const uchar *gwp = (BASE_WP) + uint64_t(g) * 4096ull + uint64_t(SUB) * 16ull; \
            const int kbase = int(g << 8); \
            m4_deq32_to_tg_half(p_cur, so.x, so.y, (STAGE) + (ROW) * 64u + (SUB) * 32u); \
            threadgroup_barrier(mem_flags::mem_threadgroup); \
            p_cur = *reinterpret_cast<device const uint4 *>(gwp + 32ull); \
            { auto sX0 = (T_X).slice(kbase + 0, (M0)); (OP).run(sX0, (B0), (ACC)); } \
            m4_deq32_to_tg_half(p_cur, so.x, so.y, (STAGE) + 2048u + (ROW) * 64u + (SUB) * 32u); \
            threadgroup_barrier(mem_flags::mem_threadgroup); \
            p_cur = *reinterpret_cast<device const uint4 *>(gwp + 64ull); \
            { auto sX1 = (T_X).slice(kbase + 64, (M0)); (OP).run(sX1, (B1), (ACC)); } \
            m4_deq32_to_tg_half(p_cur, so.x, so.y, (STAGE) + (ROW) * 64u + (SUB) * 32u); \
            threadgroup_barrier(mem_flags::mem_threadgroup); \
            p_cur = *reinterpret_cast<device const uint4 *>(gwp + 96ull); \
            { auto sX2 = (T_X).slice(kbase + 128, (M0)); (OP).run(sX2, (B0), (ACC)); } \
            m4_deq32_to_tg_half(p_cur, so.x, so.y, (STAGE) + 2048u + (ROW) * 64u + (SUB) * 32u); \
            threadgroup_barrier(mem_flags::mem_threadgroup); \
            if (g + 1u < (G_CNT)) p_cur = *reinterpret_cast<device const uint4 *>(gwp + 4096ull); \
            { auto sX3 = (T_X).slice(kbase + 192, (M0)); (OP).run(sX3, (B1), (ACC)); } \
        } \
    } while (0)

#define M4_STAGED_N64_2ACC_STATIC(T_X, M0, BASE_WP, BASE_WSO, G_CNT, STAGE, B0A, B0B, B1A, B1B, OP, ACC0, ACC1, ROW, SUB, HAS1) \
    do { \
        uint4 p_cur = *reinterpret_cast<device const uint4 *>((BASE_WP) + uint64_t(SUB) * 16ull); \
        for (uint g = 0u; g < (G_CNT); ++g) { \
            const half2 so = (BASE_WSO)[uint64_t(g) * 32ull]; \
            device const uchar *gwp = (BASE_WP) + uint64_t(g) * 4096ull + uint64_t(SUB) * 16ull; \
            const int kbase = int(g << 8); \
            m4_deq32_to_tg_half(p_cur, so.x, so.y, (STAGE) + (ROW) * 64u + (SUB) * 32u); \
            threadgroup_barrier(mem_flags::mem_threadgroup); \
            p_cur = *reinterpret_cast<device const uint4 *>(gwp + 32ull); \
            { auto sX0 = (T_X).template slice<64, 32>(kbase + 0, (M0)); (OP).run(sX0, (B0A), (ACC0)); if (HAS1) (OP).run(sX0, (B0B), (ACC1)); } \
            m4_deq32_to_tg_half(p_cur, so.x, so.y, (STAGE) + 4096u + (ROW) * 64u + (SUB) * 32u); \
            threadgroup_barrier(mem_flags::mem_threadgroup); \
            p_cur = *reinterpret_cast<device const uint4 *>(gwp + 64ull); \
            { auto sX1 = (T_X).template slice<64, 32>(kbase + 64, (M0)); (OP).run(sX1, (B1A), (ACC0)); if (HAS1) (OP).run(sX1, (B1B), (ACC1)); } \
            m4_deq32_to_tg_half(p_cur, so.x, so.y, (STAGE) + (ROW) * 64u + (SUB) * 32u); \
            threadgroup_barrier(mem_flags::mem_threadgroup); \
            p_cur = *reinterpret_cast<device const uint4 *>(gwp + 96ull); \
            { auto sX2 = (T_X).template slice<64, 32>(kbase + 128, (M0)); (OP).run(sX2, (B0A), (ACC0)); if (HAS1) (OP).run(sX2, (B0B), (ACC1)); } \
            m4_deq32_to_tg_half(p_cur, so.x, so.y, (STAGE) + 4096u + (ROW) * 64u + (SUB) * 32u); \
            threadgroup_barrier(mem_flags::mem_threadgroup); \
            if (g + 1u < (G_CNT)) p_cur = *reinterpret_cast<device const uint4 *>(gwp + 4096ull); \
            { auto sX3 = (T_X).template slice<64, 32>(kbase + 192, (M0)); (OP).run(sX3, (B1A), (ACC0)); if (HAS1) (OP).run(sX3, (B1B), (ACC1)); } \
        } \
    } while (0)

#define M4_STAGED_N64_2ACC_DYN(T_X, M0, BASE_WP, BASE_WSO, G_CNT, STAGE, B0A, B0B, B1A, B1B, OP, ACC0, ACC1, ROW, SUB, HAS1) \
    do { \
        uint4 p_cur = *reinterpret_cast<device const uint4 *>((BASE_WP) + uint64_t(SUB) * 16ull); \
        for (uint g = 0u; g < (G_CNT); ++g) { \
            const half2 so = (BASE_WSO)[uint64_t(g) * 32ull]; \
            device const uchar *gwp = (BASE_WP) + uint64_t(g) * 4096ull + uint64_t(SUB) * 16ull; \
            const int kbase = int(g << 8); \
            m4_deq32_to_tg_half(p_cur, so.x, so.y, (STAGE) + (ROW) * 64u + (SUB) * 32u); \
            threadgroup_barrier(mem_flags::mem_threadgroup); \
            p_cur = *reinterpret_cast<device const uint4 *>(gwp + 32ull); \
            { auto sX0 = (T_X).slice(kbase + 0, (M0)); (OP).run(sX0, (B0A), (ACC0)); if (HAS1) (OP).run(sX0, (B0B), (ACC1)); } \
            m4_deq32_to_tg_half(p_cur, so.x, so.y, (STAGE) + 4096u + (ROW) * 64u + (SUB) * 32u); \
            threadgroup_barrier(mem_flags::mem_threadgroup); \
            p_cur = *reinterpret_cast<device const uint4 *>(gwp + 64ull); \
            { auto sX1 = (T_X).slice(kbase + 64, (M0)); (OP).run(sX1, (B1A), (ACC0)); if (HAS1) (OP).run(sX1, (B1B), (ACC1)); } \
            m4_deq32_to_tg_half(p_cur, so.x, so.y, (STAGE) + (ROW) * 64u + (SUB) * 32u); \
            threadgroup_barrier(mem_flags::mem_threadgroup); \
            p_cur = *reinterpret_cast<device const uint4 *>(gwp + 96ull); \
            { auto sX2 = (T_X).slice(kbase + 128, (M0)); (OP).run(sX2, (B0A), (ACC0)); if (HAS1) (OP).run(sX2, (B0B), (ACC1)); } \
            m4_deq32_to_tg_half(p_cur, so.x, so.y, (STAGE) + 4096u + (ROW) * 64u + (SUB) * 32u); \
            threadgroup_barrier(mem_flags::mem_threadgroup); \
            if (g + 1u < (G_CNT)) p_cur = *reinterpret_cast<device const uint4 *>(gwp + 4096ull); \
            { auto sX3 = (T_X).slice(kbase + 192, (M0)); (OP).run(sX3, (B1A), (ACC0)); if (HAS1) (OP).run(sX3, (B1B), (ACC1)); } \
        } \
    } while (0)

#define M4_STAGED_N64_1ACC_STATIC(T_X, M0, BASE_WP, BASE_WSO, G_CNT, STAGE, B0, B1, OP, ACC, ROW, SUB) \
    do { \
        uint4 p_cur = *reinterpret_cast<device const uint4 *>((BASE_WP) + uint64_t(SUB) * 16ull); \
        for (uint g = 0u; g < (G_CNT); ++g) { \
            const half2 so = (BASE_WSO)[uint64_t(g) * 32ull]; \
            device const uchar *gwp = (BASE_WP) + uint64_t(g) * 4096ull + uint64_t(SUB) * 16ull; \
            const int kbase = int(g << 8); \
            m4_deq32_to_tg_half(p_cur, so.x, so.y, (STAGE) + (ROW) * 64u + (SUB) * 32u); \
            threadgroup_barrier(mem_flags::mem_threadgroup); \
            p_cur = *reinterpret_cast<device const uint4 *>(gwp + 32ull); \
            { auto sX0 = (T_X).template slice<64, 32>(kbase + 0, (M0)); (OP).run(sX0, (B0), (ACC)); } \
            m4_deq32_to_tg_half(p_cur, so.x, so.y, (STAGE) + 4096u + (ROW) * 64u + (SUB) * 32u); \
            threadgroup_barrier(mem_flags::mem_threadgroup); \
            p_cur = *reinterpret_cast<device const uint4 *>(gwp + 64ull); \
            { auto sX1 = (T_X).template slice<64, 32>(kbase + 64, (M0)); (OP).run(sX1, (B1), (ACC)); } \
            m4_deq32_to_tg_half(p_cur, so.x, so.y, (STAGE) + (ROW) * 64u + (SUB) * 32u); \
            threadgroup_barrier(mem_flags::mem_threadgroup); \
            p_cur = *reinterpret_cast<device const uint4 *>(gwp + 96ull); \
            { auto sX2 = (T_X).template slice<64, 32>(kbase + 128, (M0)); (OP).run(sX2, (B0), (ACC)); } \
            m4_deq32_to_tg_half(p_cur, so.x, so.y, (STAGE) + 4096u + (ROW) * 64u + (SUB) * 32u); \
            threadgroup_barrier(mem_flags::mem_threadgroup); \
            if (g + 1u < (G_CNT)) p_cur = *reinterpret_cast<device const uint4 *>(gwp + 4096ull); \
            { auto sX3 = (T_X).template slice<64, 32>(kbase + 192, (M0)); (OP).run(sX3, (B1), (ACC)); } \
        } \
    } while (0)

#define M4_STAGED_N64_1ACC_DYN(T_X, M0, BASE_WP, BASE_WSO, G_CNT, STAGE, B0, B1, OP, ACC, ROW, SUB) \
    do { \
        uint4 p_cur = *reinterpret_cast<device const uint4 *>((BASE_WP) + uint64_t(SUB) * 16ull); \
        for (uint g = 0u; g < (G_CNT); ++g) { \
            const half2 so = (BASE_WSO)[uint64_t(g) * 32ull]; \
            device const uchar *gwp = (BASE_WP) + uint64_t(g) * 4096ull + uint64_t(SUB) * 16ull; \
            const int kbase = int(g << 8); \
            m4_deq32_to_tg_half(p_cur, so.x, so.y, (STAGE) + (ROW) * 64u + (SUB) * 32u); \
            threadgroup_barrier(mem_flags::mem_threadgroup); \
            p_cur = *reinterpret_cast<device const uint4 *>(gwp + 32ull); \
            { auto sX0 = (T_X).slice(kbase + 0, (M0)); (OP).run(sX0, (B0), (ACC)); } \
            m4_deq32_to_tg_half(p_cur, so.x, so.y, (STAGE) + 4096u + (ROW) * 64u + (SUB) * 32u); \
            threadgroup_barrier(mem_flags::mem_threadgroup); \
            p_cur = *reinterpret_cast<device const uint4 *>(gwp + 64ull); \
            { auto sX1 = (T_X).slice(kbase + 64, (M0)); (OP).run(sX1, (B1), (ACC)); } \
            m4_deq32_to_tg_half(p_cur, so.x, so.y, (STAGE) + (ROW) * 64u + (SUB) * 32u); \
            threadgroup_barrier(mem_flags::mem_threadgroup); \
            p_cur = *reinterpret_cast<device const uint4 *>(gwp + 96ull); \
            { auto sX2 = (T_X).slice(kbase + 128, (M0)); (OP).run(sX2, (B0), (ACC)); } \
            m4_deq32_to_tg_half(p_cur, so.x, so.y, (STAGE) + 4096u + (ROW) * 64u + (SUB) * 32u); \
            threadgroup_barrier(mem_flags::mem_threadgroup); \
            if (g + 1u < (G_CNT)) p_cur = *reinterpret_cast<device const uint4 *>(gwp + 4096ull); \
            { auto sX3 = (T_X).slice(kbase + 192, (M0)); (OP).run(sX3, (B1), (ACC)); } \
        } \
    } while (0)

kernel void mg_m4_q4_staged_gemm_m64(
    device const ushort       *X_raw [[buffer(0)]],
    device const MGLinearDesc *descs [[buffer(1)]],
    device float              *Y     [[buffer(2)]],
    constant MGParams         &p     [[buffer(11)]],
    uint2 gid                        [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint sg                          [[simdgroup_index_in_threadgroup]])
{
    const int M = int(p.u[0]);
    const int N = int(p.u[1]);
    const int K = int(p.u[2]);
    const uint desc_idx = p.u[3];
    const uint x_is_f16_s8 = p.u[8];
    const uint nt = gid.x;
    const int n0 = int(nt) * 32;
    const int m0_tg = int(gid.y) * 64;
    const int m0 = m0_tg + int(sg) * 32;
    if (m0_tg >= M || n0 >= N) return;

    const MGLinearDesc d = descs[desc_idx];
    const uint G = uint(K) >> 8;
    const uint G_w = (p.u[7] != 0u) ? p.u[7] : G;
    const bool sg_active = (m0 < M);
    const bool full_tg = (m0_tg + 64 <= M);
    const int m0_safe = sg_active ? m0 : m0_tg;

    threadgroup half stage[2 * 32 * 64];
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> bt0(stage, dextents<int32_t, 2>(64, 32), array<int32_t, 2>{1, 64});
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> bt1(stage + 2048, dextents<int32_t, 2>(64, 32), array<int32_t, 2>{1, 64});
    auto b0 = bt0.template slice<64, 32>(0, 0);
    auto b1 = bt1.template slice<64, 32>(0, 0);
    constexpr auto desc = matmul2d_descriptor(32, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;

    const uint row = tid >> 1;
    const uint sub = tid & 1u;
    const uint64_t nt_g = uint64_t(nt) * uint64_t(G_w);
    device const uchar *base_wp = d.wp + nt_g * 4096ull + uint64_t(row) * 128ull;
    device const half2 *base_wso = d.wso + nt_g * 32ull + uint64_t(row);

    if (x_is_f16_s8 != 0u) {
        auto tX = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
            (device half *)X_raw, dextents<int32_t, 2>(K, M));
        auto a0 = tX.slice(0, m0_safe);
        auto acc = op.template get_destination_cooperative_tensor<decltype(a0), decltype(b0), float>();
        const uint16_t cap = acc.get_capacity();
        #pragma unroll
        for (uint16_t i = 0; i < cap; ++i) acc[i] = 0.0f;
        if (full_tg) M4_STAGED_KLOOP_STATIC(tX, m0_safe, base_wp, base_wso, G, stage, b0, b1, op, acc, row, sub);
        else M4_STAGED_KLOOP_DYN(tX, m0_safe, base_wp, base_wso, G, stage, b0, b1, op, acc, row, sub);
        if (!sg_active) return;
        const bool inside_m = (m0 + 32 <= M);
        for (uint16_t i = 0; i < cap; ++i) {
            if (!acc.is_valid_element(i)) continue;
            auto idx = acc.get_multidimensional_index(i);
            const int gm = m0 + idx[1];
            if (!inside_m && gm >= M) continue;
            Y[uint64_t(gm) * uint64_t(N) + uint64_t(n0 + idx[0])] = acc[i] * 8.0f;
        }
    } else {
        auto tX = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
            (device bfloat *)X_raw, dextents<int32_t, 2>(K, M));
        auto a0 = tX.slice(0, m0_safe);
        auto acc = op.template get_destination_cooperative_tensor<decltype(a0), decltype(b0), float>();
        const uint16_t cap = acc.get_capacity();
        #pragma unroll
        for (uint16_t i = 0; i < cap; ++i) acc[i] = 0.0f;
        if (full_tg) M4_STAGED_KLOOP_STATIC(tX, m0_safe, base_wp, base_wso, G, stage, b0, b1, op, acc, row, sub);
        else M4_STAGED_KLOOP_DYN(tX, m0_safe, base_wp, base_wso, G, stage, b0, b1, op, acc, row, sub);
        if (!sg_active) return;
        const bool inside_m = (m0 + 32 <= M);
        for (uint16_t i = 0; i < cap; ++i) {
            if (!acc.is_valid_element(i)) continue;
            auto idx = acc.get_multidimensional_index(i);
            const int gm = m0 + idx[1];
            if (!inside_m && gm >= M) continue;
            Y[uint64_t(gm) * uint64_t(N) + uint64_t(n0 + idx[0])] = acc[i];
        }
    }
}

kernel void mg_m4_q4_staged_gemm_m128_n64(
    device const bfloat       *X     [[buffer(0)]],
    device const MGLinearDesc *descs [[buffer(1)]],
    device float              *Y     [[buffer(2)]],
    constant MGParams         &p     [[buffer(11)]],
    uint2 gid                        [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint sg                          [[simdgroup_index_in_threadgroup]])
{
    const int M = int(p.u[0]);
    const int N = int(p.u[1]);
    const int K = int(p.u[2]);
    const uint desc_idx = p.u[3];
    const uint nt_base = gid.x * 2u;
    const int n0 = int(nt_base) * 32;
    const int m0_tg = int(gid.y) * 128;
    const int m0 = m0_tg + int(sg) * 32;
    if (m0_tg >= M || n0 >= N) return;

    const MGLinearDesc d = descs[desc_idx];
    const uint G = uint(K) >> 8;
    const uint G_w = (p.u[7] != 0u) ? p.u[7] : G;
    const bool has1 = (n0 + 32 < N);
    const bool sg_active = (m0 < M);
    const bool full_tg = (m0_tg + 128 <= M);
    const int m0_safe = sg_active ? m0 : m0_tg;

    threadgroup half stage[2 * 64 * 64];
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> bt0(stage,        dextents<int32_t, 2>(64, 64), array<int32_t, 2>{1, 64});
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> bt1(stage + 4096, dextents<int32_t, 2>(64, 64), array<int32_t, 2>{1, 64});
    auto b0 = bt0.template slice<64, 64>(0, 0);
    auto b1 = bt1.template slice<64, 64>(0, 0);
    constexpr auto desc = matmul2d_descriptor(32, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;

    auto tX = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        (device bfloat *)X, dextents<int32_t, 2>(K, M));
    auto a0 = tX.slice(0, m0_safe);
    auto acc = op.template get_destination_cooperative_tensor<decltype(a0), decltype(b0), float>();
    const uint16_t cap = acc.get_capacity();
    #pragma unroll
    for (uint16_t i = 0; i < cap; ++i) acc[i] = 0.0f;

    const uint row = tid >> 1;
    const uint sub = tid & 1u;
    const uint n_sub = row >> 5;
    const uint n_loc = row & 31u;
    const uint nt_me = nt_base + (has1 ? n_sub : 0u);
    const uint64_t nt_g = uint64_t(nt_me) * uint64_t(G_w);
    device const uchar *base_wp = d.wp + nt_g * 4096ull + uint64_t(n_loc) * 128ull;
    device const half2 *base_wso = d.wso + nt_g * 32ull + uint64_t(n_loc);

    if (full_tg) M4_STAGED_N64_1ACC_STATIC(tX, m0_safe, base_wp, base_wso, G, stage, b0, b1, op, acc, row, sub);
    else M4_STAGED_N64_1ACC_DYN(tX, m0_safe, base_wp, base_wso, G, stage, b0, b1, op, acc, row, sub);

    if (!sg_active) return;
    const bool inside_m = (m0 + 32 <= M);
    for (uint16_t i = 0; i < cap; ++i) {
        if (!acc.is_valid_element(i)) continue;
        auto idx = acc.get_multidimensional_index(i);
        const int gm = m0 + idx[1];
        if (!inside_m && gm >= M) continue;
        if (!has1 && idx[0] >= 32) continue;
        Y[uint64_t(gm) * uint64_t(N) + uint64_t(n0 + idx[0])] = acc[i];
    }
}

kernel void mg_m4_q4_staged_gemm_m64_n64(
    device const bfloat       *X     [[buffer(0)]],
    device const MGLinearDesc *descs [[buffer(1)]],
    device float              *Y     [[buffer(2)]],
    constant MGParams         &p     [[buffer(11)]],
    uint2 gid                        [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint sg                          [[simdgroup_index_in_threadgroup]])
{
    const int M = int(p.u[0]);
    const int N = int(p.u[1]);
    const int K = int(p.u[2]);
    const uint desc_idx = p.u[3];
    const uint nt_base = gid.x * 2u;
    const int n0_tg = int(nt_base) * 32;
    const int m0_tg = int(gid.y) * 64;
    if (m0_tg >= M || n0_tg >= N) return;

    const uint sg_m = sg >> 1;
    const uint sg_n = sg & 1u;
    const int m0 = m0_tg + int(sg_m) * 32;
    const int n0 = n0_tg + int(sg_n) * 32;

    const MGLinearDesc d = descs[desc_idx];
    const uint G = uint(K) >> 8;
    const uint G_w = (p.u[7] != 0u) ? p.u[7] : G;
    const bool has1 = (n0_tg + 32 < N);
    const bool sg_active = (m0 < M) && (n0 < N);
    const bool full_tg = (m0_tg + 64 <= M);
    const int m0_safe = (m0 < M) ? m0 : m0_tg;

    threadgroup half stage[2 * 64 * 64];
    const uint st_n_off = (has1 ? sg_n : 0u) * 2048u;
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> bt0(stage + st_n_off,        dextents<int32_t, 2>(64, 32), array<int32_t, 2>{1, 64});
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> bt1(stage + 4096u + st_n_off, dextents<int32_t, 2>(64, 32), array<int32_t, 2>{1, 64});
    auto b0 = bt0.template slice<64, 32>(0, 0);
    auto b1 = bt1.template slice<64, 32>(0, 0);
    constexpr auto desc = matmul2d_descriptor(32, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;

    auto tX = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        (device bfloat *)X, dextents<int32_t, 2>(K, M));
    auto a0 = tX.slice(0, m0_safe);
    auto acc = op.template get_destination_cooperative_tensor<decltype(a0), decltype(b0), float>();
    const uint16_t cap = acc.get_capacity();
    #pragma unroll
    for (uint16_t i = 0; i < cap; ++i) acc[i] = 0.0f;

    const uint row = tid >> 1;
    const uint sub = tid & 1u;
    const uint n_sub = row >> 5;
    const uint n_loc = row & 31u;
    const uint nt_me = nt_base + (has1 ? n_sub : 0u);
    const uint64_t nt_g = uint64_t(nt_me) * uint64_t(G_w);
    device const uchar *base_wp = d.wp + nt_g * 4096ull + uint64_t(n_loc) * 128ull;
    device const half2 *base_wso = d.wso + nt_g * 32ull + uint64_t(n_loc);

    if (full_tg) M4_STAGED_N64_1ACC_STATIC(tX, m0_safe, base_wp, base_wso, G, stage, b0, b1, op, acc, row, sub);
    else M4_STAGED_N64_1ACC_DYN(tX, m0_safe, base_wp, base_wso, G, stage, b0, b1, op, acc, row, sub);

    if (!sg_active) return;
    const bool inside_m = (m0 + 32 <= M);
    for (uint16_t i = 0; i < cap; ++i) {
        if (!acc.is_valid_element(i)) continue;
        auto idx = acc.get_multidimensional_index(i);
        const int gm = m0 + idx[1];
        if (!inside_m && gm >= M) continue;
        Y[uint64_t(gm) * uint64_t(N) + uint64_t(n0 + idx[0])] = acc[i];
    }
}

kernel void mg_m4_q4_staged_multi_m64(
    device const bfloat       *X     [[buffer(0)]],
    device const MGLinearDesc *descs [[buffer(1)]],
    device float              *Y0    [[buffer(2)]],
    device float              *Y1    [[buffer(3)]],
    device float              *Y2    [[buffer(4)]],
    device float              *Y3    [[buffer(5)]],
    constant MGParams         &p     [[buffer(11)]],
    uint2 gid                        [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint sg                          [[simdgroup_index_in_threadgroup]])
{
    const int M = int(p.u[0]);
    const int K = int(p.u[1]);
    const uint n_projs = p.u[2];
    const uint desc_base = p.u[3];
    const uint gx = gid.x;
    const int m0_tg = int(gid.y) * 64;
    const int m0 = m0_tg + int(sg) * 32;
    if (m0_tg >= M) return;

    const uint t0 = descs[desc_base + 0u].N >> 5;
    const uint t1 = (n_projs > 1u) ? (descs[desc_base + 1u].N >> 5) : 0u;
    const uint t2 = (n_projs > 2u) ? (descs[desc_base + 2u].N >> 5) : 0u;

    uint proj_i, nt;
    device float *Y_ptr;
    if (gx < t0) { proj_i = 0u; nt = gx; Y_ptr = Y0; }
    else if (gx < t0 + t1) { proj_i = 1u; nt = gx - t0; Y_ptr = Y1; }
    else if (gx < t0 + t1 + t2) { proj_i = 2u; nt = gx - t0 - t1; Y_ptr = Y2; }
    else { proj_i = 3u; nt = gx - t0 - t1 - t2; Y_ptr = Y3; }

    const MGLinearDesc d = descs[desc_base + proj_i];
    const int N = int(d.N);
    const int n0 = int(nt) * 32;
    if (n0 >= N) return;

    const uint G = uint(K) >> 8;
    const bool sg_active = (m0 < M);
    const bool full_tg = (m0_tg + 64 <= M);
    const int m0_safe = sg_active ? m0 : m0_tg;

    threadgroup half stage[2 * 32 * 64];
    auto tX = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        (device bfloat *)X, dextents<int32_t, 2>(K, M));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> bt0(stage, dextents<int32_t, 2>(64, 32), array<int32_t, 2>{1, 64});
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> bt1(stage + 2048, dextents<int32_t, 2>(64, 32), array<int32_t, 2>{1, 64});
    auto b0 = bt0.template slice<64, 32>(0, 0);
    auto b1 = bt1.template slice<64, 32>(0, 0);

    constexpr auto desc = matmul2d_descriptor(32, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto a0 = tX.slice(0, m0_safe);
    auto acc = op.template get_destination_cooperative_tensor<decltype(a0), decltype(b0), float>();
    const uint16_t cap = acc.get_capacity();
    #pragma unroll
    for (uint16_t i = 0; i < cap; ++i) acc[i] = 0.0f;

    const uint row = tid >> 1;
    const uint sub = tid & 1u;
    const uint64_t nt_g = uint64_t(nt) * uint64_t(G);
    device const uchar *base_wp = d.wp + nt_g * 4096ull + uint64_t(row) * 128ull;
    device const half2 *base_wso = d.wso + nt_g * 32ull + uint64_t(row);

    if (full_tg) M4_STAGED_KLOOP_STATIC(tX, m0_safe, base_wp, base_wso, G, stage, b0, b1, op, acc, row, sub);
    else M4_STAGED_KLOOP_DYN(tX, m0_safe, base_wp, base_wso, G, stage, b0, b1, op, acc, row, sub);

    if (!sg_active) return;
    const bool inside_m = (m0 + 32 <= M);
    for (uint16_t i = 0; i < cap; ++i) {
        if (!acc.is_valid_element(i)) continue;
        auto idx = acc.get_multidimensional_index(i);
        const int gm = m0 + idx[1];
        if (!inside_m && gm >= M) continue;
        Y_ptr[uint64_t(gm) * uint64_t(N) + uint64_t(n0 + idx[0])] = acc[i];
    }
}

kernel void mg_m4_q4_staged_multi_m128_n64(
    device const bfloat       *X     [[buffer(0)]],
    device const MGLinearDesc *descs [[buffer(1)]],
    device float              *Y0    [[buffer(2)]],
    device float              *Y1    [[buffer(3)]],
    device float              *Y2    [[buffer(4)]],
    device float              *Y3    [[buffer(5)]],
    constant MGParams         &p     [[buffer(11)]],
    uint2 gid                        [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint sg                          [[simdgroup_index_in_threadgroup]])
{
    const int M = int(p.u[0]);
    const int K = int(p.u[1]);
    const uint n_projs = p.u[2];
    const uint desc_base = p.u[3];
    const uint gx = gid.x;
    const int m0_tg = int(gid.y) * 128;
    const int m0 = m0_tg + int(sg) * 32;
    if (m0_tg >= M) return;

    const uint t0 = descs[desc_base + 0u].N >> 6;
    const uint t1 = (n_projs > 1u) ? (descs[desc_base + 1u].N >> 6) : 0u;
    const uint t2 = (n_projs > 2u) ? (descs[desc_base + 2u].N >> 6) : 0u;

    uint proj_i, nt64;
    device float *Y_ptr;
    if (gx < t0) { proj_i = 0u; nt64 = gx; Y_ptr = Y0; }
    else if (gx < t0 + t1) { proj_i = 1u; nt64 = gx - t0; Y_ptr = Y1; }
    else if (gx < t0 + t1 + t2) { proj_i = 2u; nt64 = gx - t0 - t1; Y_ptr = Y2; }
    else { proj_i = 3u; nt64 = gx - t0 - t1 - t2; Y_ptr = Y3; }

    const MGLinearDesc d = descs[desc_base + proj_i];
    const int N = int(d.N);
    const uint nt_base = nt64 * 2u;
    const int n0 = int(nt_base) * 32;
    if (n0 >= N) return;

    const uint G = uint(K) >> 8;
    const bool has1 = (n0 + 32 < N);
    const bool sg_active = (m0 < M);
    const bool full_tg = (m0_tg + 128 <= M);
    const int m0_safe = sg_active ? m0 : m0_tg;

    threadgroup half stage[2 * 64 * 64];
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> bt0(stage,        dextents<int32_t, 2>(64, 64), array<int32_t, 2>{1, 64});
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> bt1(stage + 4096, dextents<int32_t, 2>(64, 64), array<int32_t, 2>{1, 64});
    auto b0 = bt0.template slice<64, 64>(0, 0);
    auto b1 = bt1.template slice<64, 64>(0, 0);
    constexpr auto desc = matmul2d_descriptor(32, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;

    auto tX = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        (device bfloat *)X, dextents<int32_t, 2>(K, M));
    auto a0 = tX.slice(0, m0_safe);
    auto acc = op.template get_destination_cooperative_tensor<decltype(a0), decltype(b0), float>();
    const uint16_t cap = acc.get_capacity();
    #pragma unroll
    for (uint16_t i = 0; i < cap; ++i) acc[i] = 0.0f;

    const uint row = tid >> 1;
    const uint sub = tid & 1u;
    const uint n_sub = row >> 5;
    const uint n_loc = row & 31u;
    const uint nt_me = nt_base + (has1 ? n_sub : 0u);
    const uint64_t nt_g = uint64_t(nt_me) * uint64_t(G);
    device const uchar *base_wp = d.wp + nt_g * 4096ull + uint64_t(n_loc) * 128ull;
    device const half2 *base_wso = d.wso + nt_g * 32ull + uint64_t(n_loc);

    if (full_tg) M4_STAGED_N64_1ACC_STATIC(tX, m0_safe, base_wp, base_wso, G, stage, b0, b1, op, acc, row, sub);
    else M4_STAGED_N64_1ACC_DYN(tX, m0_safe, base_wp, base_wso, G, stage, b0, b1, op, acc, row, sub);

    if (!sg_active) return;
    const bool inside_m = (m0 + 32 <= M);
    for (uint16_t i = 0; i < cap; ++i) {
        if (!acc.is_valid_element(i)) continue;
        auto idx = acc.get_multidimensional_index(i);
        const int gm = m0 + idx[1];
        if (!inside_m && gm >= M) continue;
        if (!has1 && idx[0] >= 32) continue;
        Y_ptr[uint64_t(gm) * uint64_t(N) + uint64_t(n0 + idx[0])] = acc[i];
    }
}

kernel void mg_m4_q4_staged_multi_m64_n64(
    device const bfloat       *X     [[buffer(0)]],
    device const MGLinearDesc *descs [[buffer(1)]],
    device float              *Y0    [[buffer(2)]],
    device float              *Y1    [[buffer(3)]],
    device float              *Y2    [[buffer(4)]],
    device float              *Y3    [[buffer(5)]],
    constant MGParams         &p     [[buffer(11)]],
    uint2 gid                        [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint sg                          [[simdgroup_index_in_threadgroup]])
{
    const int M = int(p.u[0]);
    const int K = int(p.u[1]);
    const uint n_projs = p.u[2];
    const uint desc_base = p.u[3];
    const uint gx = gid.x;
    const int m0_tg = int(gid.y) * 64;
    if (m0_tg >= M) return;

    const uint t0 = descs[desc_base + 0u].N >> 6;
    const uint t1 = (n_projs > 1u) ? (descs[desc_base + 1u].N >> 6) : 0u;
    const uint t2 = (n_projs > 2u) ? (descs[desc_base + 2u].N >> 6) : 0u;

    uint proj_i, nt64;
    device float *Y_ptr;
    if (gx < t0) { proj_i = 0u; nt64 = gx; Y_ptr = Y0; }
    else if (gx < t0 + t1) { proj_i = 1u; nt64 = gx - t0; Y_ptr = Y1; }
    else if (gx < t0 + t1 + t2) { proj_i = 2u; nt64 = gx - t0 - t1; Y_ptr = Y2; }
    else { proj_i = 3u; nt64 = gx - t0 - t1 - t2; Y_ptr = Y3; }

    const MGLinearDesc d = descs[desc_base + proj_i];
    const int N = int(d.N);
    const uint nt_base = nt64 * 2u;
    const int n0_tg = int(nt_base) * 32;
    if (n0_tg >= N) return;

    const uint sg_m = sg >> 1;
    const uint sg_n = sg & 1u;
    const int m0 = m0_tg + int(sg_m) * 32;
    const int n0 = n0_tg + int(sg_n) * 32;

    const uint G = uint(K) >> 8;
    const bool has1 = (n0_tg + 32 < N);
    const bool sg_active = (m0 < M) && (n0 < N);
    const bool full_tg = (m0_tg + 64 <= M);
    const int m0_safe = (m0 < M) ? m0 : m0_tg;

    threadgroup half stage[2 * 64 * 64];
    const uint st_n_off = (has1 ? sg_n : 0u) * 2048u;
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> bt0(stage + st_n_off,         dextents<int32_t, 2>(64, 32), array<int32_t, 2>{1, 64});
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> bt1(stage + 4096u + st_n_off, dextents<int32_t, 2>(64, 32), array<int32_t, 2>{1, 64});
    auto b0 = bt0.template slice<64, 32>(0, 0);
    auto b1 = bt1.template slice<64, 32>(0, 0);
    constexpr auto desc = matmul2d_descriptor(32, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;

    auto tX = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        (device bfloat *)X, dextents<int32_t, 2>(K, M));
    auto a0 = tX.slice(0, m0_safe);
    auto acc = op.template get_destination_cooperative_tensor<decltype(a0), decltype(b0), float>();
    const uint16_t cap = acc.get_capacity();
    #pragma unroll
    for (uint16_t i = 0; i < cap; ++i) acc[i] = 0.0f;

    const uint row = tid >> 1;
    const uint sub = tid & 1u;
    const uint n_sub = row >> 5;
    const uint n_loc = row & 31u;
    const uint nt_me = nt_base + (has1 ? n_sub : 0u);
    const uint64_t nt_g = uint64_t(nt_me) * uint64_t(G);
    device const uchar *base_wp = d.wp + nt_g * 4096ull + uint64_t(n_loc) * 128ull;
    device const half2 *base_wso = d.wso + nt_g * 32ull + uint64_t(n_loc);

    if (full_tg) M4_STAGED_N64_1ACC_STATIC(tX, m0_safe, base_wp, base_wso, G, stage, b0, b1, op, acc, row, sub);
    else M4_STAGED_N64_1ACC_DYN(tX, m0_safe, base_wp, base_wso, G, stage, b0, b1, op, acc, row, sub);

    if (!sg_active) return;
    const bool inside_m = (m0 + 32 <= M);
    for (uint16_t i = 0; i < cap; ++i) {
        if (!acc.is_valid_element(i)) continue;
        auto idx = acc.get_multidimensional_index(i);
        const int gm = m0 + idx[1];
        if (!inside_m && gm >= M) continue;
        Y_ptr[uint64_t(gm) * uint64_t(N) + uint64_t(n0 + idx[0])] = acc[i];
    }
}

kernel void mg_m4_q4_staged_gu_m128(
    device const bfloat       *X        [[buffer(0)]],
    device const MGLinearDesc *descs    [[buffer(1)]],
    device bfloat             *out_bf16 [[buffer(2)]],
    constant MGParams         &p        [[buffer(11)]],
    uint2 gid                           [[threadgroup_position_in_grid]],
    uint tid                            [[thread_index_in_threadgroup]],
    uint sg                             [[simdgroup_index_in_threadgroup]])
{
    const int M = int(p.u[0]);
    const int N = int(p.u[1]);
    const int K = int(p.u[2]);
    const uint desc_base = p.u[3];
    const uint nt = gid.x;
    const int n0 = int(nt) * 32;
    const int m0_tg = int(gid.y) * 128;
    const int m0 = m0_tg + int(sg) * 32;
    if (m0_tg >= M || n0 >= N) return;

    const MGLinearDesc dg = descs[desc_base];
    const MGLinearDesc du = descs[desc_base + 1u];
    const uint G = uint(K) >> 8;
    const bool sg_active = (m0 < M);
    const bool full_tg = (m0_tg + 128 <= M);
    const int m0_safe = sg_active ? m0 : m0_tg;

    threadgroup half stage[2 * 64 * 64];
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> bt0(stage,        dextents<int32_t, 2>(64, 64), array<int32_t, 2>{1, 64});
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> bt1(stage + 4096, dextents<int32_t, 2>(64, 64), array<int32_t, 2>{1, 64});
    auto b0 = bt0.template slice<64, 64>(0, 0);
    auto b1 = bt1.template slice<64, 64>(0, 0);
    constexpr auto desc = matmul2d_descriptor(32, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;

    auto tX = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        (device bfloat *)X, dextents<int32_t, 2>(K, M));
    auto a0 = tX.slice(0, m0_safe);
    auto acc = op.template get_destination_cooperative_tensor<decltype(a0), decltype(b0), float>();
    const uint16_t cap = acc.get_capacity();
    #pragma unroll
    for (uint16_t i = 0; i < cap; ++i) acc[i] = 0.0f;

    const uint is_up = tid >> 6;
    const uint ltid = tid & 63u;
    const uint row = ltid >> 1;
    const uint sub = ltid & 1u;
    const uint st_row = is_up * 32u + row;
    const uint64_t nt_g = uint64_t(nt) * uint64_t(G);
    device const uchar *base_wp = ((is_up != 0u) ? du.wp : dg.wp) + nt_g * 4096ull + uint64_t(row) * 128ull;
    device const half2 *base_wso = ((is_up != 0u) ? du.wso : dg.wso) + nt_g * 32ull + uint64_t(row);

    if (full_tg) M4_STAGED_N64_1ACC_STATIC(tX, m0_safe, base_wp, base_wso, G, stage, b0, b1, op, acc, st_row, sub);
    else M4_STAGED_N64_1ACC_DYN(tX, m0_safe, base_wp, base_wso, G, stage, b0, b1, op, acc, st_row, sub);

    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!sg_active) return;

    threadgroup float *sOut = reinterpret_cast<threadgroup float *>(stage) + sg * (16u * 64u);
    const uint lane = tid & 31u;
    const float l2e = 1.4426950408889634f;
    const bool in_n = (n0 + int(lane) < N);

    #pragma unroll
    for (uint16_t i = 0; i < cap; ++i) {
        if (!acc.is_valid_element(i)) continue;
        auto idx = acc.get_multidimensional_index(i);
        if (idx[1] < 16) sOut[idx[1] * 64 + idx[0]] = acc[i];
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    if (in_n) {
        for (uint r = 0u; r < 16u; ++r) {
            const int gm = m0 + int(r);
            if (gm < M) {
                const float gv = sOut[r * 64u + lane];
                const float uv = sOut[r * 64u + 32u + lane];
                out_bf16[uint64_t(gm) * uint64_t(N) + uint64_t(n0) + uint64_t(lane)] =
                    bfloat((gv / (1.0f + fast::exp2(-gv * l2e))) * uv);
            }
        }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    #pragma unroll
    for (uint16_t i = 0; i < cap; ++i) {
        if (!acc.is_valid_element(i)) continue;
        auto idx = acc.get_multidimensional_index(i);
        if (idx[1] >= 16) sOut[(idx[1] - 16) * 64 + idx[0]] = acc[i];
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    if (in_n) {
        for (uint r = 0u; r < 16u; ++r) {
            const int gm = m0 + 16 + int(r);
            if (gm < M) {
                const float gv = sOut[r * 64u + lane];
                const float uv = sOut[r * 64u + 32u + lane];
                out_bf16[uint64_t(gm) * uint64_t(N) + uint64_t(n0) + uint64_t(lane)] =
                    bfloat((gv / (1.0f + fast::exp2(-gv * l2e))) * uv);
            }
        }
    }
}

kernel void mg_m4_q4_staged_gu_m64(
    device const bfloat       *X        [[buffer(0)]],
    device const MGLinearDesc *descs    [[buffer(1)]],
    device bfloat             *out_bf16 [[buffer(2)]],
    constant MGParams         &p        [[buffer(11)]],
    uint2 gid                           [[threadgroup_position_in_grid]],
    uint tid                            [[thread_index_in_threadgroup]],
    uint sg                             [[simdgroup_index_in_threadgroup]])
{
    const int M = int(p.u[0]);
    const int N = int(p.u[1]);
    const int K = int(p.u[2]);
    const uint desc_base = p.u[3];
    const uint nt = gid.x;
    const int n0 = int(nt) * 32;
    const int m0_tg = int(gid.y) * 64;
    const int m0 = m0_tg + int(sg) * 32;
    if (m0_tg >= M || n0 >= N) return;

    const MGLinearDesc dg = descs[desc_base];
    const MGLinearDesc du = descs[desc_base + 1u];
    const uint G = uint(K) >> 8;
    const bool sg_active = (m0 < M);
    const bool full_tg = (m0_tg + 64 <= M);
    const int m0_safe = sg_active ? m0 : m0_tg;

    threadgroup half stage[2 * 32 * 64];
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> bt0(stage,        dextents<int32_t, 2>(64, 32), array<int32_t, 2>{1, 64});
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> bt1(stage + 2048, dextents<int32_t, 2>(64, 32), array<int32_t, 2>{1, 64});
    auto b0 = bt0.template slice<64, 32>(0, 0);
    auto b1 = bt1.template slice<64, 32>(0, 0);
    constexpr auto desc = matmul2d_descriptor(32, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;

    auto tX = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        (device bfloat *)X, dextents<int32_t, 2>(K, M));
    auto a0 = tX.slice(0, m0_safe);
    auto accG = op.template get_destination_cooperative_tensor<decltype(a0), decltype(b0), float>();
    auto accU = op.template get_destination_cooperative_tensor<decltype(a0), decltype(b0), float>();
    const uint16_t cap = accG.get_capacity();
    #pragma unroll
    for (uint16_t i = 0; i < cap; ++i) { accG[i] = 0.0f; accU[i] = 0.0f; }

    const uint row = tid >> 1;
    const uint sub = tid & 1u;
    const uint64_t nt_g = uint64_t(nt) * uint64_t(G);
    device const uchar *base_wpg = dg.wp + nt_g * 4096ull + uint64_t(row) * 128ull;
    device const half2 *base_wsog = dg.wso + nt_g * 32ull + uint64_t(row);
    device const uchar *base_wpu = du.wp + nt_g * 4096ull + uint64_t(row) * 128ull;
    device const half2 *base_wsou = du.wso + nt_g * 32ull + uint64_t(row);

    if (full_tg) {
        M4_STAGED_KLOOP_STATIC(tX, m0_safe, base_wpg, base_wsog, G, stage, b0, b1, op, accG, row, sub);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        M4_STAGED_KLOOP_STATIC(tX, m0_safe, base_wpu, base_wsou, G, stage, b0, b1, op, accU, row, sub);
    } else {
        M4_STAGED_KLOOP_DYN(tX, m0_safe, base_wpg, base_wsog, G, stage, b0, b1, op, accG, row, sub);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        M4_STAGED_KLOOP_DYN(tX, m0_safe, base_wpu, base_wsou, G, stage, b0, b1, op, accU, row, sub);
    }

    if (!sg_active) return;
    const bool inside_m = (m0 + 32 <= M);
    const float l2e = 1.4426950408889634f;
    for (uint16_t i = 0; i < cap; ++i) {
        if (!accG.is_valid_element(i)) continue;
        auto idx = accG.get_multidimensional_index(i);
        const int gm = m0 + idx[1];
        if (!inside_m && gm >= M) continue;
        const float gv = accG[i];
        out_bf16[uint64_t(gm) * uint64_t(N) + uint64_t(n0 + idx[0])] =
            bfloat((gv / (1.0f + fast::exp2(-gv * l2e))) * accU[i]);
    }
}

inline float4 m4_kv_deq4_f4(device const uchar *cache_bytes, uint slot, uint kvh, uint c4)
{
    device const uchar *blk = cache_bytes + (uint64_t(slot) * 2ull + uint64_t(kvh)) * 80ull;
    const uint q = uint(reinterpret_cast<device const ushort *>(blk)[c4]);
    const half2 sm = reinterpret_cast<device const half2 *>(blk + 64u)[c4 >> 3];
    const float sc = float(sm.x);
    const float mn = float(sm.y);
    return float4(fma(float(q & 15u), sc, mn),
                  fma(float((q >> 4) & 15u), sc, mn),
                  fma(float((q >> 8) & 15u), sc, mn),
                  fma(float((q >> 12) & 15u), sc, mn));
}

kernel void mg_m4_attn_gqa16_prefill(
    device const float  *Q        [[buffer(0)]],
    device const bfloat *K_cache  [[buffer(1)]],
    device const bfloat *V_cache  [[buffer(2)]],
    device const float  *Gate     [[buffer(3)]],
    device bfloat       *Out_bf16 [[buffer(4)]],
    device float        *x_sum    [[buffer(5)]],
    constant MGParams   &p        [[buffer(11)]],
    uint2 gid                     [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]],
    uint sg                       [[simdgroup_index_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]])
{
    const uint M = p.u[0];
    const uint base_pos = p.u[1];
    const uint is_sliding = p.u[2];
    const uint is_q4 = p.u[3];
    const uint kvh = gid.x;
    const uint m0_tg = gid.y * 4u;
    if (kvh >= 2u || m0_tg >= M) return;

    const uint gm = m0_tg + sg;
    const bool tok_active = (gm < M);
    const uint gm_safe = tok_active ? gm : m0_tg;
    const uint cur_pos = base_pos + gm_safe;
    const uint start_p = (is_sliding != 0u && cur_pos >= 2047u) ? (cur_pos - 2047u) : 0u;
    const uint max_m_in_tg = min(M - 1u, m0_tg + 3u);
    const uint tg_pos_min = base_pos + m0_tg;
    const uint tg_pos_max = base_pos + max_m_in_tg;
    const uint tg_start_min = (is_sliding != 0u && tg_pos_min >= 2047u) ? (tg_pos_min - 2047u) : 0u;

    const float scale_log2 = 0.08838834764831845f * 1.4426950408889634f;

    threadgroup half sQ[4][16 * 128];
    threadgroup half sKV[32 * 128];
    threadgroup float sSP[4][16 * 32];
    threadgroup half *sP = reinterpret_cast<threadgroup half *>(sSP[sg]);

    {
        device const float4 *Q4 = reinterpret_cast<device const float4 *>(
            Q + uint64_t(gm_safe) * 4096ull + uint64_t(kvh) * 2048ull);
        threadgroup half4 *sQ4 = reinterpret_cast<threadgroup half4 *>(sQ[sg]);
        #pragma unroll
        for (uint i = 0u; i < 16u; ++i) {
            const uint idx = i * 32u + lane;
            sQ4[idx] = half4(Q4[idx] * scale_log2);
        }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tQ(sQ[sg], dextents<int32_t, 2>(128, 16), array<int32_t, 2>{1, 128});
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tK(sKV, dextents<int32_t, 2>(128, 32), array<int32_t, 2>{1, 128});
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tP(sP, dextents<int32_t, 2>(32, 16), array<int32_t, 2>{1, 32});
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tV(sKV, dextents<int32_t, 2>(128, 32), array<int32_t, 2>{1, 128});

    constexpr auto descQK = matmul2d_descriptor(
        16, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto descPV = matmul2d_descriptor(
        16, 64, 32, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descQK, execution_simdgroup> opQK;
    matmul2d<descPV, execution_simdgroup> opPV;

    auto q0 = tQ.template slice<32, 16>(0, 0);
    auto k0 = tK.template slice<32, 32>(0, 0);
    auto p0 = tP.template slice<32, 16>(0, 0);
    auto v00 = tV.template slice<64, 32>(0, 0);
    auto S = opQK.template get_destination_cooperative_tensor<decltype(q0), decltype(k0), float>();
    auto O0 = opPV.template get_destination_cooperative_tensor<decltype(p0), decltype(v00), float>();
    auto O1 = opPV.template get_destination_cooperative_tensor<decltype(p0), decltype(v00), float>();
    const uint16_t capS = S.get_capacity();
    const uint16_t capO = O0.get_capacity();
    #pragma unroll
    for (uint16_t i = 0; i < capO; ++i) { O0[i] = 0.0f; O1[i] = 0.0f; }

    float m_row[16];
    float l_row[16];
    #pragma unroll
    for (uint r = 0u; r < 16u; ++r) { m_row[r] = -INFINITY; l_row[r] = 0.0f; }

    device const bfloat4 *K4 = reinterpret_cast<device const bfloat4 *>(K_cache);
    device const bfloat4 *V4 = reinterpret_cast<device const bfloat4 *>(V_cache);
    device const uchar *Kb = reinterpret_cast<device const uchar *>(K_cache);
    device const uchar *Vb = reinterpret_cast<device const uchar *>(V_cache);
    threadgroup half4 *sKV4 = reinterpret_cast<threadgroup half4 *>(sKV);
    const uint ld_r0 = tid >> 5;
    const uint ld_c4 = tid & 31u;

    for (uint kp_blk = tg_start_min; kp_blk <= tg_pos_max; kp_blk += 32u) {
        const uint blk_len = min(32u, tg_pos_max - kp_blk + 1u);
        #pragma unroll
        for (uint u = 0u; u < 32u; u += 4u) {
            const uint b = u + ld_r0;
            if (b < blk_len) {
                const uint kp = kp_blk + b;
                const uint slot = (is_sliding != 0u) ? (kp & 4095u) : kp;
                const uint64_t off4 = (uint64_t(slot) * 256u + uint64_t(kvh) * 128u) >> 2;
                sKV4[b * 32u + ld_c4] = (is_q4 != 0u) ? half4(m4_kv_deq4_f4(Kb, slot, kvh, ld_c4)) : half4(float4(K4[off4 + ld_c4]));
            } else {
                sKV4[b * 32u + ld_c4] = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const bool sg_skip = (kp_blk > cur_pos) || (kp_blk + blk_len <= start_p);
        if (!sg_skip) {
            #pragma unroll
            for (uint16_t i = 0; i < capS; ++i) S[i] = 0.0f;
            #pragma unroll
            for (int kd = 0; kd < 128; kd += 32) {
                auto qs = tQ.template slice<32, 16>(kd, 0);
                auto ks = tK.template slice<32, 32>(kd, 0);
                opQK.run(qs, ks, S);
            }
            const bool full_blk = (blk_len == 32u) && (kp_blk >= start_p) && (kp_blk + 31u <= cur_pos);
            #pragma unroll
            for (uint16_t i = 0; i < capS; ++i) {
                if (!S.is_valid_element(i)) continue;
                auto idx = S.get_multidimensional_index(i);
                const uint kp = kp_blk + uint(idx[0]);
                const float sv = (!full_blk && (uint(idx[0]) >= blk_len || kp < start_p || kp > cur_pos)) ? -INFINITY : S[i];
                sSP[sg][idx[1] * 32 + idx[0]] = sv;
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);

            float alpha[16];
            half pv_r[16];
            #pragma unroll
            for (uint r = 0u; r < 16u; ++r) {
                const float sc = sSP[sg][r * 32u + lane];
                const float mb = simd_max(sc);
                const float mn = max(m_row[r], mb);
                const float a = (m_row[r] == -INFINITY || mn == -INFINITY) ? 0.0f : exp2(m_row[r] - mn);
                const float pv = (sc == -INFINITY) ? 0.0f : exp2(sc - mn);
                const float lb = simd_sum(pv);
                pv_r[r] = half(pv);
                alpha[r] = a;
                l_row[r] = fma(l_row[r], a, lb);
                m_row[r] = mn;
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (uint r = 0u; r < 16u; ++r) sP[r * 32u + lane] = pv_r[r];
            #pragma unroll
            for (uint16_t i = 0; i < capO; ++i) {
                if (!O0.is_valid_element(i)) continue;
                auto idx = O0.get_multidimensional_index(i);
                const float a = alpha[idx[1]];
                O0[i] *= a; O1[i] *= a;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint u = 0u; u < 32u; u += 4u) {
            const uint b = u + ld_r0;
            if (b < blk_len) {
                const uint kp = kp_blk + b;
                const uint slot = (is_sliding != 0u) ? (kp & 4095u) : kp;
                const uint64_t off4 = (uint64_t(slot) * 256u + uint64_t(kvh) * 128u) >> 2;
                sKV4[b * 32u + ld_c4] = (is_q4 != 0u) ? half4(m4_kv_deq4_f4(Vb, slot, kvh, ld_c4)) : half4(float4(V4[off4 + ld_c4]));
            } else {
                sKV4[b * 32u + ld_c4] = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (!sg_skip) {
            auto v0 = tV.template slice<64, 32>(0, 0);
            auto v1 = tV.template slice<64, 32>(64, 0);
            opPV.run(p0, v0, O0);
            opPV.run(p0, v1, O1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (!tok_active) return;

    const float l2e = 1.4426950408889634f;
    device const float *Gp = Gate + uint64_t(gm) * 4096ull + uint64_t(kvh) * 2048ull;
    device bfloat *Op = Out_bf16 + uint64_t(gm) * 4096ull + uint64_t(kvh) * 2048ull;
    float gsum[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll
    for (uint16_t i = 0; i < capO; ++i) {
        if (!O0.is_valid_element(i)) continue;
        auto idx = O0.get_multidimensional_index(i);
        const uint r = uint(idx[1]);
        const uint d = uint(idx[0]);
        const float inv_l = (l_row[r] > 0.0f) ? (1.0f / l_row[r]) : 0.0f;
        const uint base = r * 128u + d;
        const bfloat ob0 = bfloat((O0[i] * inv_l) / (1.0f + fast::exp2(-Gp[base + 0u]  * l2e)));
        const bfloat ob1 = bfloat((O1[i] * inv_l) / (1.0f + fast::exp2(-Gp[base + 64u] * l2e)));
        Op[base + 0u]  = ob0;
        Op[base + 64u] = ob1;
        gsum[r >> 1] += float(ob0) + float(ob1);
    }
    #pragma unroll
    for (uint grp = 0u; grp < 8u; ++grp) {
        const float gs = simd_sum(gsum[grp]);
        if (lane == 0u) x_sum[uint64_t(gm) * 16ull + uint64_t(kvh * 8u + grp)] = gs;
    }
}

#undef M4_STAGED_KLOOP_STATIC
#undef M4_STAGED_KLOOP_DYN
#undef M4_STAGED_N64_2ACC_STATIC
#undef M4_STAGED_N64_2ACC_DYN
#undef M4_STAGED_N64_1ACC_STATIC
#undef M4_STAGED_N64_1ACC_DYN
