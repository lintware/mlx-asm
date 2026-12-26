#include <metal_stdlib>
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

    half2 scale(uint r, uint g) const {
        const ulong idx = ulong(min(r, n - 1u)) * (k >> 6) + g;
        return half2(gl4_read_h(s, idx, dtype), gl4_read_h(b, idx, dtype));
    }

    half4 load4(uint r, uint k_off, half2 dm) const {
        const uint rr = min(r, n - 1u);
        device const uchar *bp = w + ulong(rr) * k + k_off;
        packed_uchar4 q = *(device const packed_uchar4 *)bp;
        return fma(half4(ushort4(q[0], q[1], q[2], q[3])), half4(dm.x), half4(dm.y));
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
        half2 dm[4];
        #pragma unroll
        for (ushort j = 0; j < 4; ++j) dm[j] = w.scale(row0 + c.y + 8u * j, g);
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
