#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

constant uint FC_EPILOGUE [[function_constant(0)]];

struct block_q8_0 {
    half d;
    char qs[32];
};

struct block_q4_K {
    half d;
    half dmin;
    uchar scales[12];
    uchar qs[128];
};

struct block_q6_K {
    uchar ql[128];
    uchar qh[64];
    char scales[16];
    half d;
};

constexpr constant auto MCPO_M4_TILE = matmul2d_descriptor(
    16, 32, 16, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);

static inline ushort2 m4_lane_at(ushort l) {
    return ushort2(((l >> 3) & 1) * 8 + (l & 1) * 4, ((l >> 4) & 1) * 4 + ((l >> 1) & 3));
}

static inline float m4_silu(float x) {
    return x / (1.0f + exp(-x));
}

static inline float m4_gelu_tanh(float x) {
    if (x > 10.0f) return x;
    if (x < -10.0f) return 0.0f;
    return 0.5f * x * (1.0f + tanh(0.7978845608028654f * (x + 0.044715f * x * x * x)));
}

static inline float m4_erf(float x) {
    float ax = fabs(x);
    float t = 1.0f / (1.0f + 0.3275911f * ax);
    float p = ((((1.061405429f * t - 1.453152027f) * t + 1.421413741f) * t - 0.284496736f) * t + 0.254829592f) * t;
    float r = 1.0f - p * exp(-ax * ax);
    return x >= 0.0f ? r : -r;
}

static inline float m4_gelu_exact(float x) {
    return 0.5f * x * (1.0f + m4_erf(x * 0.70710678118654752440f));
}

static inline float m4_apply_epilogue(float v, float bias_v) {
    v += bias_v;
    if (FC_EPILOGUE == 1u) return m4_gelu_exact(v);
    if (FC_EPILOGUE == 2u) return m4_gelu_tanh(v);
    if (FC_EPILOGUE == 3u) return max(v, 0.0f);
    return v;
}

static inline half4 m4_decode4(ushort w, half s, half m) {
    ushort4 v = ushort4(w << 6, w << 2, w >> 2, w >> 6) & 0x03C0;
    return fma(as_type<half4>(v | 0x3C00), half4(s), half4(m));
}

static inline void m4_k4_scale_min(uint j, device const uchar *sc, thread half &d, thread half &m, half gd, half gm) {
    uchar sv, mv;
    if (j < 4u) {
        sv = sc[j] & 63u;
        mv = sc[j + 4u] & 63u;
    } else {
        sv = (sc[j + 4u] & 0x0Fu) | ((sc[j - 4u] >> 6) << 4);
        mv = (sc[j + 4u] >> 4) | ((sc[j] >> 6) << 4);
    }
    d = gd * half(sv);
    m = gm * half(mv);
}

static inline half4 m4_load_q4k_4(device const block_q4_K *W, uint row, uint nb, uint k0, uint cx) {
    uint b = k0 >> 8;
    uint sb = (k0 >> 5) & 7u;
    uint jj = sb >> 1;
    uint is_hi = sb & 1u;
    uint off32 = (k0 & 16u) + cx;
    device const block_q4_K &blk = W[ulong(row) * nb + b];
    half d1, m1;
    m4_k4_scale_min(sb, blk.scales, d1, m1, blk.d, blk.dmin);
    uchar4 bv = *(device const uchar4 *)(blk.qs + jj * 32u + off32);
    uchar4 q = is_hi ? (bv >> 4) : (bv & 0x0Fu);
    return fma(half4(q), half4(d1), -half4(m1));
}

static inline half4 m4_load_q6k_4(device const block_q6_K *W, uint row, uint nb, uint k0, uint cx) {
    uint b = k0 >> 8;
    uint sb = (k0 >> 5) & 7u;
    uint half_idx = sb >> 2;
    uint quad = sb & 3u;
    uint off32 = (k0 & 16u) + cx;
    uint is = off32 >> 4;
    device const block_q6_K &blk = W[ulong(row) * nb + b];
    device const uchar *ql = blk.ql + half_idx * 64u;
    device const uchar *qh = blk.qh + half_idx * 32u;
    device const char *sc = blk.scales + half_idx * 8u;
    device const uchar2 *ql2 = (quad == 0u || quad == 2u)
        ? (device const uchar2 *)(ql + off32)
        : (device const uchar2 *)(ql + 32u + off32);
    device const uchar2 *qh2 = (device const uchar2 *)(qh + off32);
    uchar4 qlv = uchar4(ql2[0].x, ql2[0].y, ql2[1].x, ql2[1].y);
    uchar4 qlow = (quad < 2u) ? (qlv & 0x0Fu) : (qlv >> 4);
    uchar4 qhv = (uchar4(qh2[0].x, qh2[0].y, qh2[1].x, qh2[1].y) >> (quad * 2u)) & 3u;
    half4 qf = half4(int4(qlow | (qhv << 4)) - 32);
    return qf * (blk.d * half(sc[is + quad * 2u]));
}

static inline half4 m4_load_q8_4(device const block_q8_0 *W, uint row, uint nb, uint k0, uint cx) {
    uint b = k0 >> 5;
    uint off_in_blk = (k0 & 16u) + cx;
    device const block_q8_0 &blk = W[ulong(row) * nb + b];
    device const char2 *q2 = (device const char2 *)(blk.qs + off_in_blk);
    return half4(q2[0].x, q2[0].y, q2[1].x, q2[1].y) * blk.d;
}

template <typename DT>
static inline void m4_tile_to_tg(thread DT &D, threadgroup float (&red)[16][32], ushort2 c) {
    #pragma unroll
    for (ushort e = 0u; e < 16u; ++e) {
        red[c.y + ((e >> 2) & 1u) * 8u][c.x + (e >> 3) * 16u + (e & 3u)] = D[e];
    }
}

kernel void mcpo_m4_layout_probe(
    device uint *bad [[buffer(0)]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort width [[threads_per_simdgroup]])
{
    matmul2d<MCPO_M4_TILE, execution_simdgroup> op;
    auto L = op.get_left_input_cooperative_tensor<half, half, float>();
    auto R = op.get_right_input_cooperative_tensor<half, half, float>();
    auto D = op.get_destination_cooperative_tensor<decltype(L), decltype(R), float>();
    ushort2 c = m4_lane_at(lane);
    uint n = (width != 32u || L.get_capacity() != 8u || R.get_capacity() != 16u || D.get_capacity() != 16u) ? 1u : 0u;
    for (ushort e = 0u; e < 8u; ++e) {
        auto i = L.get_multidimensional_index(e);
        n += (int(i[0]) != c.x + e % 4 || int(i[1]) != c.y + (e / 4) * 8);
    }
    for (ushort e = 0u; e < 16u; ++e) {
        auto i = R.get_multidimensional_index(e);
        n += (int(i[0]) != c.x + e % 4 || int(i[1]) != c.y + (e / 4) * 8);
    }
    for (ushort e = 0u; e < 16u; ++e) {
        auto i = D.get_multidimensional_index(e);
        n += (int(i[0]) != c.x + (e / 8) * 16 + e % 4 || int(i[1]) != c.y + (e / 4 % 2) * 8);
    }
    bad[lane] = n;
}

kernel void mcpo_m4_gemm_f16(
    constant uint *cfg [[buffer(0)]],
    device const float *A [[buffer(1)]],
    device const half *W [[buffer(2)]],
    device const float *Bias [[buffer(3)]],
    device float *C [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    uint M = cfg[0], N = cfg[1], K = cfg[2], has_bias = cfg[3], add_res = cfg[4];
    uint m0 = tg.y * 64u + sg * 16u;
    uint n0 = tg.x * 32u;
    if (m0 >= M || n0 >= N) return;
    ushort2 c = m4_lane_at(lane);

    matmul2d<MCPO_M4_TILE, execution_simdgroup> op;
    auto L = op.get_left_input_cooperative_tensor<half, half, float>();
    auto R = op.get_right_input_cooperative_tensor<half, half, float>();
    auto D = op.get_destination_cooperative_tensor<decltype(L), decltype(R), float>();
    #pragma unroll
    for (ushort e = 0u; e < 16u; ++e) D[e] = 0.0f;

    uint r0 = m0 + c.y, r1 = m0 + c.y + 8u;
    bool ok0 = r0 < M, ok1 = r1 < M;
    bool k_vec = ((K & 3u) == 0u);
    for (uint k0 = 0u; k0 < K; k0 += 16u) {
        uint kcol = k0 + c.x;
        half4 a0 = half4(0.0h), a1 = half4(0.0h);
        if (k_vec && kcol + 4u <= K) {
            if (ok0) a0 = half4(*(device const float4 *)(A + ulong(r0) * K + kcol));
            if (ok1) a1 = half4(*(device const float4 *)(A + ulong(r1) * K + kcol));
        } else {
            if (ok0) {
                a0 = half4(kcol + 0u < K ? A[ulong(r0) * K + kcol + 0u] : 0.0f,
                           kcol + 1u < K ? A[ulong(r0) * K + kcol + 1u] : 0.0f,
                           kcol + 2u < K ? A[ulong(r0) * K + kcol + 2u] : 0.0f,
                           kcol + 3u < K ? A[ulong(r0) * K + kcol + 3u] : 0.0f);
            }
            if (ok1) {
                a1 = half4(kcol + 0u < K ? A[ulong(r1) * K + kcol + 0u] : 0.0f,
                           kcol + 1u < K ? A[ulong(r1) * K + kcol + 1u] : 0.0f,
                           kcol + 2u < K ? A[ulong(r1) * K + kcol + 2u] : 0.0f,
                           kcol + 3u < K ? A[ulong(r1) * K + kcol + 3u] : 0.0f);
            }
        }
        L[0] = a0.x; L[1] = a0.y; L[2] = a0.z; L[3] = a0.w;
        L[4] = a1.x; L[5] = a1.y; L[6] = a1.z; L[7] = a1.w;
        #pragma unroll
        for (ushort j = 0u; j < 4u; ++j) {
            uint row = n0 + c.y + 8u * j;
            half4 wv = half4(0.0h);
            if (row < N) {
                if (k_vec && kcol + 4u <= K) {
                    wv = *(device const half4 *)(W + ulong(row) * K + kcol);
                } else {
                    wv = half4(kcol + 0u < K ? W[ulong(row) * K + kcol + 0u] : 0.0h,
                               kcol + 1u < K ? W[ulong(row) * K + kcol + 1u] : 0.0h,
                               kcol + 2u < K ? W[ulong(row) * K + kcol + 2u] : 0.0h,
                               kcol + 3u < K ? W[ulong(row) * K + kcol + 3u] : 0.0h);
                }
            }
            R[4u * j + 0u] = wv.x; R[4u * j + 1u] = wv.y; R[4u * j + 2u] = wv.z; R[4u * j + 3u] = wv.w;
        }
        op.run(L, R, D);
    }

    #pragma unroll
    for (ushort e = 0u; e < 16u; ++e) {
        uint r = m0 + c.y + ((e >> 2) & 1u) * 8u;
        uint col = n0 + c.x + (e >> 3) * 16u + (e & 3u);
        if (r < M && col < N) {
            float bv = has_bias ? Bias[col] : 0.0f;
            float v = m4_apply_epilogue(D[e], bv);
            if (add_res) C[ulong(r) * N + col] += v;
            else C[ulong(r) * N + col] = v;
        }
    }
}

kernel void mcpo_m4_gemm_q4a(
    constant uint *cfg [[buffer(0)]],
    device const float *A [[buffer(1)]],
    device const uchar *W [[buffer(2)]],
    device float *C [[buffer(3)]],
    uint2 tg [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    uint M = cfg[0], N = cfg[1], K = cfg[2], add_res = cfg[3];
    uint ng = K >> 6;
    uint k4 = K >> 2;
    uint m0 = tg.y * 64u + sg * 16u;
    uint n0 = tg.x * 32u;
    if (m0 >= M || n0 >= N) return;
    ushort2 c = m4_lane_at(lane);
    uint ch = c.x >> 2;

    device const ushort *q_all = (device const ushort *)W;
    device const half2 *dm_all = (device const half2 *)(W + ulong(N) * (K >> 1));

    matmul2d<MCPO_M4_TILE, execution_simdgroup> op;
    auto L = op.get_left_input_cooperative_tensor<half, half, float>();
    auto R = op.get_right_input_cooperative_tensor<half, half, float>();
    auto D = op.get_destination_cooperative_tensor<decltype(L), decltype(R), float>();
    #pragma unroll
    for (ushort e = 0u; e < 16u; ++e) D[e] = 0.0f;

    uint r0 = m0 + c.y, r1 = m0 + c.y + 8u;
    bool ok0 = r0 < M, ok1 = r1 < M;

    for (uint g = 0u; g < ng; ++g) {
        half sv[4], mv[4];
        ushort4 nb_w[4];
        #pragma unroll
        for (ushort j = 0u; j < 4u; ++j) {
            uint row = n0 + c.y + 8u * j;
            if (row < N) {
                half2 dmv = dm_all[ulong(row) * ng + g];
                sv[j] = dmv.x * 16.0h;
                mv[j] = fma(-16.0h, dmv.x, dmv.y);
                device const ushort *p = q_all + ulong(row) * k4 + g * 16u + ch;
                nb_w[j] = ushort4(p[0], p[4], p[8], p[12]);
            } else {
                sv[j] = 0.0h; mv[j] = 0.0h; nb_w[j] = ushort4(0u);
            }
        }
        #pragma unroll
        for (ushort qk = 0u; qk < 4u; ++qk) {
            uint k0 = g * 64u + qk * 16u;
            half4 a0 = ok0 ? half4(*(device const float4 *)(A + ulong(r0) * K + k0 + c.x)) : half4(0.0h);
            half4 a1 = ok1 ? half4(*(device const float4 *)(A + ulong(r1) * K + k0 + c.x)) : half4(0.0h);
            L[0] = a0.x; L[1] = a0.y; L[2] = a0.z; L[3] = a0.w;
            L[4] = a1.x; L[5] = a1.y; L[6] = a1.z; L[7] = a1.w;
            #pragma unroll
            for (ushort j = 0u; j < 4u; ++j) {
                half4 wv = m4_decode4(nb_w[j][qk], sv[j], mv[j]);
                R[4u * j + 0u] = wv.x; R[4u * j + 1u] = wv.y; R[4u * j + 2u] = wv.z; R[4u * j + 3u] = wv.w;
            }
            op.run(L, R, D);
        }
    }

    #pragma unroll
    for (ushort e = 0u; e < 16u; ++e) {
        uint r = m0 + c.y + ((e >> 2) & 1u) * 8u;
        uint col = n0 + c.x + (e >> 3) * 16u + (e & 3u);
        if (r < M && col < N) {
            if (add_res) C[ulong(r) * N + col] += D[e];
            else C[ulong(r) * N + col] = D[e];
        }
    }
}

kernel void mcpo_m4_gemm_q4a_sk(
    constant uint *cfg [[buffer(0)]],
    device const float *A [[buffer(1)]],
    device const uchar *W [[buffer(2)]],
    device float *C [[buffer(3)]],
    uint2 tg [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    uint M = cfg[0], N = cfg[1], K = cfg[2], add_res = cfg[3];
    uint ng = K >> 6;
    uint k4 = K >> 2;
    uint m0 = tg.y * 16u;
    uint cnt = min(16u, M - m0);
    uint n0 = tg.x * 32u;
    ushort2 c = m4_lane_at(lane);
    uint ch = c.x >> 2;

    device const ushort *q_all = (device const ushort *)W;
    device const half2 *dm_all = (device const half2 *)(W + ulong(N) * (K >> 1));

    matmul2d<MCPO_M4_TILE, execution_simdgroup> op;
    auto L = op.get_left_input_cooperative_tensor<half, half, float>();
    auto R = op.get_right_input_cooperative_tensor<half, half, float>();
    auto D = op.get_destination_cooperative_tensor<decltype(L), decltype(R), float>();
    #pragma unroll
    for (ushort e = 0u; e < 16u; ++e) D[e] = 0.0f;

    uint r0 = m0 + c.y, r1 = m0 + c.y + 8u;
    bool ok0 = r0 < M, ok1 = r1 < M;

    for (uint g = sg; g < ng; g += 4u) {
        half sv[4], mv[4];
        ushort4 nb_w[4];
        #pragma unroll
        for (ushort j = 0u; j < 4u; ++j) {
            uint row = n0 + c.y + 8u * j;
            if (row < N) {
                half2 dmv = dm_all[ulong(row) * ng + g];
                sv[j] = dmv.x * 16.0h;
                mv[j] = fma(-16.0h, dmv.x, dmv.y);
                device const ushort *p = q_all + ulong(row) * k4 + g * 16u + ch;
                nb_w[j] = ushort4(p[0], p[4], p[8], p[12]);
            } else {
                sv[j] = 0.0h; mv[j] = 0.0h; nb_w[j] = ushort4(0u);
            }
        }
        #pragma unroll
        for (ushort qk = 0u; qk < 4u; ++qk) {
            uint k0 = g * 64u + qk * 16u;
            half4 a0 = ok0 ? half4(*(device const float4 *)(A + ulong(r0) * K + k0 + c.x)) : half4(0.0h);
            half4 a1 = ok1 ? half4(*(device const float4 *)(A + ulong(r1) * K + k0 + c.x)) : half4(0.0h);
            L[0] = a0.x; L[1] = a0.y; L[2] = a0.z; L[3] = a0.w;
            L[4] = a1.x; L[5] = a1.y; L[6] = a1.z; L[7] = a1.w;
            #pragma unroll
            for (ushort j = 0u; j < 4u; ++j) {
                half4 wv = m4_decode4(nb_w[j][qk], sv[j], mv[j]);
                R[4u * j + 0u] = wv.x; R[4u * j + 1u] = wv.y; R[4u * j + 2u] = wv.z; R[4u * j + 3u] = wv.w;
            }
            op.run(L, R, D);
        }
    }

    threadgroup float red[4][16][32];
    m4_tile_to_tg(D, red[sg], c);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint t = sg; t < cnt; t += 4u) {
        uint col = n0 + lane;
        if (col < N) {
            float s = (red[0][t][lane] + red[1][t][lane]) + (red[2][t][lane] + red[3][t][lane]);
            if (add_res) C[ulong(m0 + t) * N + col] += s;
            else C[ulong(m0 + t) * N + col] = s;
        }
    }
}

kernel void mcpo_m4_gemm_q8_0(
    constant uint *cfg [[buffer(0)]],
    device const float *A [[buffer(1)]],
    device const block_q8_0 *W [[buffer(2)]],
    device float *C [[buffer(3)]],
    uint2 tg [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    uint M = cfg[0], N = cfg[1], K = cfg[2], add_res = cfg[3];
    uint nb = K >> 5;
    uint m0 = tg.y * 64u + sg * 16u;
    uint n0 = tg.x * 32u;
    if (m0 >= M || n0 >= N) return;
    ushort2 c = m4_lane_at(lane);

    matmul2d<MCPO_M4_TILE, execution_simdgroup> op;
    auto L = op.get_left_input_cooperative_tensor<half, half, float>();
    auto R = op.get_right_input_cooperative_tensor<half, half, float>();
    auto D = op.get_destination_cooperative_tensor<decltype(L), decltype(R), float>();
    #pragma unroll
    for (ushort e = 0u; e < 16u; ++e) D[e] = 0.0f;

    uint r0 = m0 + c.y, r1 = m0 + c.y + 8u;
    bool ok0 = r0 < M, ok1 = r1 < M;
    for (uint k0 = 0u; k0 < K; k0 += 16u) {
        half4 a0 = ok0 ? half4(*(device const float4 *)(A + ulong(r0) * K + k0 + c.x)) : half4(0.0h);
        half4 a1 = ok1 ? half4(*(device const float4 *)(A + ulong(r1) * K + k0 + c.x)) : half4(0.0h);
        L[0] = a0.x; L[1] = a0.y; L[2] = a0.z; L[3] = a0.w;
        L[4] = a1.x; L[5] = a1.y; L[6] = a1.z; L[7] = a1.w;
        #pragma unroll
        for (ushort j = 0u; j < 4u; ++j) {
            uint row = n0 + c.y + 8u * j;
            half4 wv = (row < N) ? m4_load_q8_4(W, row, nb, k0, c.x) : half4(0.0h);
            R[4u * j + 0u] = wv.x; R[4u * j + 1u] = wv.y; R[4u * j + 2u] = wv.z; R[4u * j + 3u] = wv.w;
        }
        op.run(L, R, D);
    }

    #pragma unroll
    for (ushort e = 0u; e < 16u; ++e) {
        uint r = m0 + c.y + ((e >> 2) & 1u) * 8u;
        uint col = n0 + c.x + (e >> 3) * 16u + (e & 3u);
        if (r < M && col < N) {
            if (add_res) C[ulong(r) * N + col] += D[e];
            else C[ulong(r) * N + col] = D[e];
        }
    }
}

kernel void mcpo_m4_gemm_q4_k(
    constant uint *cfg [[buffer(0)]],
    device const float *A [[buffer(1)]],
    device const block_q4_K *W [[buffer(2)]],
    device float *C [[buffer(3)]],
    uint2 tg [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    uint M = cfg[0], N = cfg[1], K = cfg[2], add_res = cfg[3];
    uint nb = K >> 8;
    uint m0 = tg.y * 64u + sg * 16u;
    uint n0 = tg.x * 32u;
    if (m0 >= M || n0 >= N) return;
    ushort2 c = m4_lane_at(lane);

    matmul2d<MCPO_M4_TILE, execution_simdgroup> op;
    auto L = op.get_left_input_cooperative_tensor<half, half, float>();
    auto R = op.get_right_input_cooperative_tensor<half, half, float>();
    auto D = op.get_destination_cooperative_tensor<decltype(L), decltype(R), float>();
    #pragma unroll
    for (ushort e = 0u; e < 16u; ++e) D[e] = 0.0f;

    uint r0 = m0 + c.y, r1 = m0 + c.y + 8u;
    bool ok0 = r0 < M, ok1 = r1 < M;
    for (uint k0 = 0u; k0 < K; k0 += 16u) {
        half4 a0 = ok0 ? half4(*(device const float4 *)(A + ulong(r0) * K + k0 + c.x)) : half4(0.0h);
        half4 a1 = ok1 ? half4(*(device const float4 *)(A + ulong(r1) * K + k0 + c.x)) : half4(0.0h);
        L[0] = a0.x; L[1] = a0.y; L[2] = a0.z; L[3] = a0.w;
        L[4] = a1.x; L[5] = a1.y; L[6] = a1.z; L[7] = a1.w;
        #pragma unroll
        for (ushort j = 0u; j < 4u; ++j) {
            uint row = n0 + c.y + 8u * j;
            half4 wv = (row < N) ? m4_load_q4k_4(W, row, nb, k0, c.x) : half4(0.0h);
            R[4u * j + 0u] = wv.x; R[4u * j + 1u] = wv.y; R[4u * j + 2u] = wv.z; R[4u * j + 3u] = wv.w;
        }
        op.run(L, R, D);
    }

    #pragma unroll
    for (ushort e = 0u; e < 16u; ++e) {
        uint r = m0 + c.y + ((e >> 2) & 1u) * 8u;
        uint col = n0 + c.x + (e >> 3) * 16u + (e & 3u);
        if (r < M && col < N) {
            if (add_res) C[ulong(r) * N + col] += D[e];
            else C[ulong(r) * N + col] = D[e];
        }
    }
}

kernel void mcpo_m4_gemm_q6_k(
    constant uint *cfg [[buffer(0)]],
    device const float *A [[buffer(1)]],
    device const block_q6_K *W [[buffer(2)]],
    device float *C [[buffer(3)]],
    uint2 tg [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    uint M = cfg[0], N = cfg[1], K = cfg[2], add_res = cfg[3];
    uint nb = K >> 8;
    uint m0 = tg.y * 64u + sg * 16u;
    uint n0 = tg.x * 32u;
    if (m0 >= M || n0 >= N) return;
    ushort2 c = m4_lane_at(lane);

    matmul2d<MCPO_M4_TILE, execution_simdgroup> op;
    auto L = op.get_left_input_cooperative_tensor<half, half, float>();
    auto R = op.get_right_input_cooperative_tensor<half, half, float>();
    auto D = op.get_destination_cooperative_tensor<decltype(L), decltype(R), float>();
    #pragma unroll
    for (ushort e = 0u; e < 16u; ++e) D[e] = 0.0f;

    uint r0 = m0 + c.y, r1 = m0 + c.y + 8u;
    bool ok0 = r0 < M, ok1 = r1 < M;
    for (uint k0 = 0u; k0 < K; k0 += 16u) {
        half4 a0 = ok0 ? half4(*(device const float4 *)(A + ulong(r0) * K + k0 + c.x)) : half4(0.0h);
        half4 a1 = ok1 ? half4(*(device const float4 *)(A + ulong(r1) * K + k0 + c.x)) : half4(0.0h);
        L[0] = a0.x; L[1] = a0.y; L[2] = a0.z; L[3] = a0.w;
        L[4] = a1.x; L[5] = a1.y; L[6] = a1.z; L[7] = a1.w;
        #pragma unroll
        for (ushort j = 0u; j < 4u; ++j) {
            uint row = n0 + c.y + 8u * j;
            half4 wv = (row < N) ? m4_load_q6k_4(W, row, nb, k0, c.x) : half4(0.0h);
            R[4u * j + 0u] = wv.x; R[4u * j + 1u] = wv.y; R[4u * j + 2u] = wv.z; R[4u * j + 3u] = wv.w;
        }
        op.run(L, R, D);
    }

    #pragma unroll
    for (ushort e = 0u; e < 16u; ++e) {
        uint r = m0 + c.y + ((e >> 2) & 1u) * 8u;
        uint col = n0 + c.x + (e >> 3) * 16u + (e & 3u);
        if (r < M && col < N) {
            if (add_res) C[ulong(r) * N + col] += D[e];
            else C[ulong(r) * N + col] = D[e];
        }
    }
}

kernel void mcpo_m4_pf_moe_gu_q4a(
    constant uint *cfg [[buffer(0)]],
    device const uchar *w_gate_exps [[buffer(1)]],
    device const uchar *w_up_exps [[buffer(2)]],
    device const float *x [[buffer(3)]],
    device const uint *b_tok [[buffer(4)]],
    device const uint *b_slot [[buffer(5)]],
    device const uint4 *work_tiles [[buffer(6)]],
    device float *moe_act [[buffer(7)]],
    uint2 tg [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    uint n_ff = cfg[0], dim = cfg[1], topk = cfg[2];
    uint4 wt = work_tiles[tg.y];
    uint exp_id = wt.x, off = wt.y, cnt = wt.z;
    uint n0 = tg.x * 32u;
    uint ng = dim >> 6;
    uint k4 = dim >> 2;
    ulong exp_bytes = ulong(n_ff) * (dim >> 1) + ulong(n_ff) * ng * 4u;

    uint m_base = (sg & 1u) * 16u;
    uint k_half = sg >> 1;
    if (n0 >= n_ff) return;

    device const uchar *wg = w_gate_exps + ulong(exp_id) * exp_bytes;
    device const uchar *wu = w_up_exps + ulong(exp_id) * exp_bytes;
    device const ushort *qg = (device const ushort *)wg;
    device const half2 *dmg = (device const half2 *)(wg + ulong(n_ff) * (dim >> 1));
    device const ushort *qu = (device const ushort *)wu;
    device const half2 *dmu = (device const half2 *)(wu + ulong(n_ff) * (dim >> 1));
    ushort2 c = m4_lane_at(lane);
    uint ch = c.x >> 2;

    matmul2d<MCPO_M4_TILE, execution_simdgroup> op;
    auto L = op.get_left_input_cooperative_tensor<half, half, float>();
    auto Rg = op.get_right_input_cooperative_tensor<half, half, float>();
    auto Ru = op.get_right_input_cooperative_tensor<half, half, float>();
    auto Dg = op.get_destination_cooperative_tensor<decltype(L), decltype(Rg), float>();
    auto Du = op.get_destination_cooperative_tensor<decltype(L), decltype(Ru), float>();
    #pragma unroll
    for (ushort e = 0u; e < 16u; ++e) { Dg[e] = 0.0f; Du[e] = 0.0f; }

    uint r0 = m_base + c.y, r1 = m_base + c.y + 8u;
    bool ok0 = r0 < cnt, ok1 = r1 < cnt;
    uint tok0 = ok0 ? b_tok[off + r0] : 0u;
    uint tok1 = ok1 ? b_tok[off + r1] : 0u;

    if (m_base < cnt) {
        for (uint g = k_half; g < ng; g += 2u) {
            half sgv[4], mgv[4], suv[4], muv[4];
            ushort4 nbg[4], nbu[4];
            #pragma unroll
            for (ushort j = 0u; j < 4u; ++j) {
                uint row = n0 + c.y + 8u * j;
                if (row < n_ff) {
                    half2 dg = dmg[ulong(row) * ng + g];
                    half2 du = dmu[ulong(row) * ng + g];
                    sgv[j] = dg.x * 16.0h; mgv[j] = fma(-16.0h, dg.x, dg.y);
                    suv[j] = du.x * 16.0h; muv[j] = fma(-16.0h, du.x, du.y);
                    device const ushort *pg = qg + ulong(row) * k4 + g * 16u + ch;
                    device const ushort *pu = qu + ulong(row) * k4 + g * 16u + ch;
                    nbg[j] = ushort4(pg[0], pg[4], pg[8], pg[12]);
                    nbu[j] = ushort4(pu[0], pu[4], pu[8], pu[12]);
                } else {
                    sgv[j] = 0.0h; mgv[j] = 0.0h; suv[j] = 0.0h; muv[j] = 0.0h;
                    nbg[j] = ushort4(0u); nbu[j] = ushort4(0u);
                }
            }
            #pragma unroll
            for (ushort qk = 0u; qk < 4u; ++qk) {
                uint k0 = g * 64u + qk * 16u;
                half4 a0 = ok0 ? half4(*(device const float4 *)(x + ulong(tok0) * dim + k0 + c.x)) : half4(0.0h);
                half4 a1 = ok1 ? half4(*(device const float4 *)(x + ulong(tok1) * dim + k0 + c.x)) : half4(0.0h);
                L[0] = a0.x; L[1] = a0.y; L[2] = a0.z; L[3] = a0.w;
                L[4] = a1.x; L[5] = a1.y; L[6] = a1.z; L[7] = a1.w;
                #pragma unroll
                for (ushort j = 0u; j < 4u; ++j) {
                    half4 wgv = m4_decode4(nbg[j][qk], sgv[j], mgv[j]);
                    half4 wuv = m4_decode4(nbu[j][qk], suv[j], muv[j]);
                    Rg[4u * j + 0u] = wgv.x; Rg[4u * j + 1u] = wgv.y; Rg[4u * j + 2u] = wgv.z; Rg[4u * j + 3u] = wgv.w;
                    Ru[4u * j + 0u] = wuv.x; Ru[4u * j + 1u] = wuv.y; Ru[4u * j + 2u] = wuv.z; Ru[4u * j + 3u] = wuv.w;
                }
                op.run(L, Rg, Dg);
                op.run(L, Ru, Du);
            }
        }
    }

    threadgroup float rg_tg[4][16][32];
    threadgroup float ru_tg[4][16][32];
    m4_tile_to_tg(Dg, rg_tg[sg], c);
    m4_tile_to_tg(Du, ru_tg[sg], c);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint r = sg; r < cnt; r += 4u) {
        uint col = n0 + lane;
        if (col < n_ff) {
            uint mb = r >> 4;
            uint lr = r & 15u;
            float gv = rg_tg[mb][lr][lane] + rg_tg[mb + 2u][lr][lane];
            float uv = ru_tg[mb][lr][lane] + ru_tg[mb + 2u][lr][lane];
            uint tok = b_tok[off + r];
            uint slot = b_slot[off + r];
            moe_act[(ulong(tok) * (topk + 1u) + slot) * n_ff + col] = m4_silu(gv) * uv;
        }
    }
}

kernel void mcpo_m4_pf_moe_dn_q4a(
    constant uint *cfg [[buffer(0)]],
    device const uchar *w_dn_exps [[buffer(1)]],
    device const float *moe_act [[buffer(2)]],
    device const float *top_w [[buffer(3)]],
    device const uint *b_tok [[buffer(4)]],
    device const uint *b_slot [[buffer(5)]],
    device const uint4 *work_tiles [[buffer(6)]],
    device float *slot_out [[buffer(7)]],
    uint2 tg [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    uint dim = cfg[0], n_ff = cfg[1], topk = cfg[2];
    uint4 wt = work_tiles[tg.y];
    uint exp_id = wt.x, off = wt.y, cnt = wt.z;
    uint n0 = tg.x * 32u;
    uint ng = n_ff >> 6;
    uint k4 = n_ff >> 2;
    ulong exp_bytes = ulong(dim) * (n_ff >> 1) + ulong(dim) * ng * 4u;

    uint m_base = sg * 16u;
    if (m_base >= cnt || n0 >= dim) return;

    device const uchar *wd = w_dn_exps + ulong(exp_id) * exp_bytes;
    device const ushort *q_all = (device const ushort *)wd;
    device const half2 *dm_all = (device const half2 *)(wd + ulong(dim) * (n_ff >> 1));
    ushort2 c = m4_lane_at(lane);
    uint ch = c.x >> 2;

    matmul2d<MCPO_M4_TILE, execution_simdgroup> op;
    auto L = op.get_left_input_cooperative_tensor<half, half, float>();
    auto R = op.get_right_input_cooperative_tensor<half, half, float>();
    auto D = op.get_destination_cooperative_tensor<decltype(L), decltype(R), float>();
    #pragma unroll
    for (ushort e = 0u; e < 16u; ++e) D[e] = 0.0f;

    uint r0 = m_base + c.y, r1 = m_base + c.y + 8u;
    bool ok0 = r0 < cnt, ok1 = r1 < cnt;
    ulong act0 = ok0 ? (ulong(b_tok[off + r0]) * (topk + 1u) + b_slot[off + r0]) : 0ul;
    ulong act1 = ok1 ? (ulong(b_tok[off + r1]) * (topk + 1u) + b_slot[off + r1]) : 0ul;

    for (uint g = 0u; g < ng; ++g) {
        half sv[4], mv[4];
        ushort4 nb_w[4];
        #pragma unroll
        for (ushort j = 0u; j < 4u; ++j) {
            uint row = n0 + c.y + 8u * j;
            if (row < dim) {
                half2 dmv = dm_all[ulong(row) * ng + g];
                sv[j] = dmv.x * 16.0h; mv[j] = fma(-16.0h, dmv.x, dmv.y);
                device const ushort *p = q_all + ulong(row) * k4 + g * 16u + ch;
                nb_w[j] = ushort4(p[0], p[4], p[8], p[12]);
            } else {
                sv[j] = 0.0h; mv[j] = 0.0h; nb_w[j] = ushort4(0u);
            }
        }
        #pragma unroll
        for (ushort qk = 0u; qk < 4u; ++qk) {
            uint k0 = g * 64u + qk * 16u;
            half4 a0 = ok0 ? half4(*(device const float4 *)(moe_act + act0 * n_ff + k0 + c.x)) : half4(0.0h);
            half4 a1 = ok1 ? half4(*(device const float4 *)(moe_act + act1 * n_ff + k0 + c.x)) : half4(0.0h);
            L[0] = a0.x; L[1] = a0.y; L[2] = a0.z; L[3] = a0.w;
            L[4] = a1.x; L[5] = a1.y; L[6] = a1.z; L[7] = a1.w;
            #pragma unroll
            for (ushort j = 0u; j < 4u; ++j) {
                half4 wv = m4_decode4(nb_w[j][qk], sv[j], mv[j]);
                R[4u * j + 0u] = wv.x; R[4u * j + 1u] = wv.y; R[4u * j + 2u] = wv.z; R[4u * j + 3u] = wv.w;
            }
            op.run(L, R, D);
        }
    }

    #pragma unroll
    for (ushort e = 0u; e < 16u; ++e) {
        uint r = m_base + c.y + ((e >> 2) & 1u) * 8u;
        uint col = n0 + c.x + (e >> 3) * 16u + (e & 3u);
        if (r < cnt && col < dim) {
            uint tok = b_tok[off + r];
            uint slot = b_slot[off + r];
            float wgt = top_w[ulong(tok) * (topk + 1u) + slot];
            slot_out[(ulong(tok) * (topk + 1u) + slot) * dim + col] = D[e] * wgt;
        }
    }
}

kernel void mcpo_m4_pf_moe_gu_q4_k(
    constant uint *cfg [[buffer(0)]],
    device const block_q4_K *w_gate_exps [[buffer(1)]],
    device const block_q4_K *w_up_exps [[buffer(2)]],
    device const float *x [[buffer(3)]],
    device const uint *b_tok [[buffer(4)]],
    device const uint *b_slot [[buffer(5)]],
    device const uint4 *work_tiles [[buffer(6)]],
    device float *moe_act [[buffer(7)]],
    uint2 tg [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    uint n_ff = cfg[0], dim = cfg[1], topk = cfg[2];
    uint4 wt = work_tiles[tg.y];
    uint exp_id = wt.x, off = wt.y, cnt = wt.z;
    uint n0 = tg.x * 32u;
    uint nb = dim >> 8;
    uint m_base = sg * 16u;
    if (m_base >= cnt || n0 >= n_ff) return;

    device const block_q4_K *wg = w_gate_exps + ulong(exp_id) * n_ff * nb;
    device const block_q4_K *wu = w_up_exps + ulong(exp_id) * n_ff * nb;
    ushort2 c = m4_lane_at(lane);

    matmul2d<MCPO_M4_TILE, execution_simdgroup> op;
    auto L = op.get_left_input_cooperative_tensor<half, half, float>();
    auto Rg = op.get_right_input_cooperative_tensor<half, half, float>();
    auto Ru = op.get_right_input_cooperative_tensor<half, half, float>();
    auto Dg = op.get_destination_cooperative_tensor<decltype(L), decltype(Rg), float>();
    auto Du = op.get_destination_cooperative_tensor<decltype(L), decltype(Ru), float>();
    #pragma unroll
    for (ushort e = 0u; e < 16u; ++e) { Dg[e] = 0.0f; Du[e] = 0.0f; }

    uint r0 = m_base + c.y, r1 = m_base + c.y + 8u;
    bool ok0 = r0 < cnt, ok1 = r1 < cnt;
    uint tok0 = ok0 ? b_tok[off + r0] : 0u;
    uint tok1 = ok1 ? b_tok[off + r1] : 0u;

    for (uint k0 = 0u; k0 < dim; k0 += 16u) {
        half4 a0 = ok0 ? half4(*(device const float4 *)(x + ulong(tok0) * dim + k0 + c.x)) : half4(0.0h);
        half4 a1 = ok1 ? half4(*(device const float4 *)(x + ulong(tok1) * dim + k0 + c.x)) : half4(0.0h);
        L[0] = a0.x; L[1] = a0.y; L[2] = a0.z; L[3] = a0.w;
        L[4] = a1.x; L[5] = a1.y; L[6] = a1.z; L[7] = a1.w;
        #pragma unroll
        for (ushort j = 0u; j < 4u; ++j) {
            uint row = n0 + c.y + 8u * j;
            half4 wgv = (row < n_ff) ? m4_load_q4k_4(wg, row, nb, k0, c.x) : half4(0.0h);
            half4 wuv = (row < n_ff) ? m4_load_q4k_4(wu, row, nb, k0, c.x) : half4(0.0h);
            Rg[4u * j + 0u] = wgv.x; Rg[4u * j + 1u] = wgv.y; Rg[4u * j + 2u] = wgv.z; Rg[4u * j + 3u] = wgv.w;
            Ru[4u * j + 0u] = wuv.x; Ru[4u * j + 1u] = wuv.y; Ru[4u * j + 2u] = wuv.z; Ru[4u * j + 3u] = wuv.w;
        }
        op.run(L, Rg, Dg);
        op.run(L, Ru, Du);
    }

    #pragma unroll
    for (ushort e = 0u; e < 16u; ++e) {
        uint r = m_base + c.y + ((e >> 2) & 1u) * 8u;
        uint col = n0 + c.x + (e >> 3) * 16u + (e & 3u);
        if (r < cnt && col < n_ff) {
            uint tok = b_tok[off + r];
            uint slot = b_slot[off + r];
            moe_act[(ulong(tok) * (topk + 1u) + slot) * n_ff + col] = m4_silu(Dg[e]) * Du[e];
        }
    }
}

kernel void mcpo_m4_pf_moe_dn_q6_k(
    constant uint *cfg [[buffer(0)]],
    device const block_q6_K *w_dn_exps [[buffer(1)]],
    device const float *moe_act [[buffer(2)]],
    device const float *top_w [[buffer(3)]],
    device const uint *b_tok [[buffer(4)]],
    device const uint *b_slot [[buffer(5)]],
    device const uint4 *work_tiles [[buffer(6)]],
    device float *slot_out [[buffer(7)]],
    uint2 tg [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    uint dim = cfg[0], n_ff = cfg[1], topk = cfg[2];
    uint4 wt = work_tiles[tg.y];
    uint exp_id = wt.x, off = wt.y, cnt = wt.z;
    uint n0 = tg.x * 32u;
    uint nb = n_ff >> 8;
    uint m_base = sg * 16u;
    if (m_base >= cnt || n0 >= dim) return;

    device const block_q6_K *wd = w_dn_exps + ulong(exp_id) * dim * nb;
    ushort2 c = m4_lane_at(lane);

    matmul2d<MCPO_M4_TILE, execution_simdgroup> op;
    auto L = op.get_left_input_cooperative_tensor<half, half, float>();
    auto R = op.get_right_input_cooperative_tensor<half, half, float>();
    auto D = op.get_destination_cooperative_tensor<decltype(L), decltype(R), float>();
    #pragma unroll
    for (ushort e = 0u; e < 16u; ++e) D[e] = 0.0f;

    uint r0 = m_base + c.y, r1 = m_base + c.y + 8u;
    bool ok0 = r0 < cnt, ok1 = r1 < cnt;
    ulong act0 = ok0 ? (ulong(b_tok[off + r0]) * (topk + 1u) + b_slot[off + r0]) : 0ul;
    ulong act1 = ok1 ? (ulong(b_tok[off + r1]) * (topk + 1u) + b_slot[off + r1]) : 0ul;

    for (uint k0 = 0u; k0 < n_ff; k0 += 16u) {
        half4 a0 = ok0 ? half4(*(device const float4 *)(moe_act + act0 * n_ff + k0 + c.x)) : half4(0.0h);
        half4 a1 = ok1 ? half4(*(device const float4 *)(moe_act + act1 * n_ff + k0 + c.x)) : half4(0.0h);
        L[0] = a0.x; L[1] = a0.y; L[2] = a0.z; L[3] = a0.w;
        L[4] = a1.x; L[5] = a1.y; L[6] = a1.z; L[7] = a1.w;
        #pragma unroll
        for (ushort j = 0u; j < 4u; ++j) {
            uint row = n0 + c.y + 8u * j;
            half4 wv = (row < dim) ? m4_load_q6k_4(wd, row, nb, k0, c.x) : half4(0.0h);
            R[4u * j + 0u] = wv.x; R[4u * j + 1u] = wv.y; R[4u * j + 2u] = wv.z; R[4u * j + 3u] = wv.w;
        }
        op.run(L, R, D);
    }

    #pragma unroll
    for (ushort e = 0u; e < 16u; ++e) {
        uint r = m_base + c.y + ((e >> 2) & 1u) * 8u;
        uint col = n0 + c.x + (e >> 3) * 16u + (e & 3u);
        if (r < cnt && col < dim) {
            uint tok = b_tok[off + r];
            uint slot = b_slot[off + r];
            float wgt = top_w[ulong(tok) * (topk + 1u) + slot];
            slot_out[(ulong(tok) * (topk + 1u) + slot) * dim + col] = D[e] * wgt;
        }
    }
}

kernel void mcpo_m4_pf_moe_dn_q4_k(
    constant uint *cfg [[buffer(0)]],
    device const block_q4_K *w_dn_exps [[buffer(1)]],
    device const float *moe_act [[buffer(2)]],
    device const float *top_w [[buffer(3)]],
    device const uint *b_tok [[buffer(4)]],
    device const uint *b_slot [[buffer(5)]],
    device const uint4 *work_tiles [[buffer(6)]],
    device float *slot_out [[buffer(7)]],
    uint2 tg [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    uint dim = cfg[0], n_ff = cfg[1], topk = cfg[2];
    uint4 wt = work_tiles[tg.y];
    uint exp_id = wt.x, off = wt.y, cnt = wt.z;
    uint n0 = tg.x * 32u;
    uint nb = n_ff >> 8;
    uint m_base = sg * 16u;
    if (m_base >= cnt || n0 >= dim) return;

    device const block_q4_K *wd = w_dn_exps + ulong(exp_id) * dim * nb;
    ushort2 c = m4_lane_at(lane);

    matmul2d<MCPO_M4_TILE, execution_simdgroup> op;
    auto L = op.get_left_input_cooperative_tensor<half, half, float>();
    auto R = op.get_right_input_cooperative_tensor<half, half, float>();
    auto D = op.get_destination_cooperative_tensor<decltype(L), decltype(R), float>();
    #pragma unroll
    for (ushort e = 0u; e < 16u; ++e) D[e] = 0.0f;

    uint r0 = m_base + c.y, r1 = m_base + c.y + 8u;
    bool ok0 = r0 < cnt, ok1 = r1 < cnt;
    ulong act0 = ok0 ? (ulong(b_tok[off + r0]) * (topk + 1u) + b_slot[off + r0]) : 0ul;
    ulong act1 = ok1 ? (ulong(b_tok[off + r1]) * (topk + 1u) + b_slot[off + r1]) : 0ul;

    for (uint k0 = 0u; k0 < n_ff; k0 += 16u) {
        half4 a0 = ok0 ? half4(*(device const float4 *)(moe_act + act0 * n_ff + k0 + c.x)) : half4(0.0h);
        half4 a1 = ok1 ? half4(*(device const float4 *)(moe_act + act1 * n_ff + k0 + c.x)) : half4(0.0h);
        L[0] = a0.x; L[1] = a0.y; L[2] = a0.z; L[3] = a0.w;
        L[4] = a1.x; L[5] = a1.y; L[6] = a1.z; L[7] = a1.w;
        #pragma unroll
        for (ushort j = 0u; j < 4u; ++j) {
            uint row = n0 + c.y + 8u * j;
            half4 wv = (row < dim) ? m4_load_q4k_4(wd, row, nb, k0, c.x) : half4(0.0h);
            R[4u * j + 0u] = wv.x; R[4u * j + 1u] = wv.y; R[4u * j + 2u] = wv.z; R[4u * j + 3u] = wv.w;
        }
        op.run(L, R, D);
    }

    #pragma unroll
    for (ushort e = 0u; e < 16u; ++e) {
        uint r = m_base + c.y + ((e >> 2) & 1u) * 8u;
        uint col = n0 + c.x + (e >> 3) * 16u + (e & 3u);
        if (r < cnt && col < dim) {
            uint tok = b_tok[off + r];
            uint slot = b_slot[off + r];
            float wgt = top_w[ulong(tok) * (topk + 1u) + slot];
            slot_out[(ulong(tok) * (topk + 1u) + slot) * dim + col] = D[e] * wgt;
        }
    }
}

kernel void mcpo_m4_pf_moe_gu_q8_0(
    constant uint *cfg [[buffer(0)]],
    device const block_q8_0 *w_gate_exps [[buffer(1)]],
    device const block_q8_0 *w_up_exps [[buffer(2)]],
    device const float *x [[buffer(3)]],
    device const uint *b_tok [[buffer(4)]],
    device const uint *b_slot [[buffer(5)]],
    device const uint4 *work_tiles [[buffer(6)]],
    device float *moe_act [[buffer(7)]],
    uint2 tg [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    uint n_ff = cfg[0], dim = cfg[1], topk = cfg[2];
    uint4 wt = work_tiles[tg.y];
    uint exp_id = wt.x, off = wt.y, cnt = wt.z;
    uint n0 = tg.x * 32u;
    uint nb = dim >> 5;
    uint m_base = sg * 16u;
    if (m_base >= cnt || n0 >= n_ff) return;

    device const block_q8_0 *wg = w_gate_exps + ulong(exp_id) * n_ff * nb;
    device const block_q8_0 *wu = w_up_exps + ulong(exp_id) * n_ff * nb;
    ushort2 c = m4_lane_at(lane);

    matmul2d<MCPO_M4_TILE, execution_simdgroup> op;
    auto L = op.get_left_input_cooperative_tensor<half, half, float>();
    auto Rg = op.get_right_input_cooperative_tensor<half, half, float>();
    auto Ru = op.get_right_input_cooperative_tensor<half, half, float>();
    auto Dg = op.get_destination_cooperative_tensor<decltype(L), decltype(Rg), float>();
    auto Du = op.get_destination_cooperative_tensor<decltype(L), decltype(Ru), float>();
    #pragma unroll
    for (ushort e = 0u; e < 16u; ++e) { Dg[e] = 0.0f; Du[e] = 0.0f; }

    uint r0 = m_base + c.y, r1 = m_base + c.y + 8u;
    bool ok0 = r0 < cnt, ok1 = r1 < cnt;
    uint tok0 = ok0 ? b_tok[off + r0] : 0u;
    uint tok1 = ok1 ? b_tok[off + r1] : 0u;

    for (uint k0 = 0u; k0 < dim; k0 += 16u) {
        half4 a0 = ok0 ? half4(*(device const float4 *)(x + ulong(tok0) * dim + k0 + c.x)) : half4(0.0h);
        half4 a1 = ok1 ? half4(*(device const float4 *)(x + ulong(tok1) * dim + k0 + c.x)) : half4(0.0h);
        L[0] = a0.x; L[1] = a0.y; L[2] = a0.z; L[3] = a0.w;
        L[4] = a1.x; L[5] = a1.y; L[6] = a1.z; L[7] = a1.w;
        #pragma unroll
        for (ushort j = 0u; j < 4u; ++j) {
            uint row = n0 + c.y + 8u * j;
            half4 wgv = (row < n_ff) ? m4_load_q8_4(wg, row, nb, k0, c.x) : half4(0.0h);
            half4 wuv = (row < n_ff) ? m4_load_q8_4(wu, row, nb, k0, c.x) : half4(0.0h);
            Rg[4u * j + 0u] = wgv.x; Rg[4u * j + 1u] = wgv.y; Rg[4u * j + 2u] = wgv.z; Rg[4u * j + 3u] = wgv.w;
            Ru[4u * j + 0u] = wuv.x; Ru[4u * j + 1u] = wuv.y; Ru[4u * j + 2u] = wuv.z; Ru[4u * j + 3u] = wuv.w;
        }
        op.run(L, Rg, Dg);
        op.run(L, Ru, Du);
    }

    #pragma unroll
    for (ushort e = 0u; e < 16u; ++e) {
        uint r = m_base + c.y + ((e >> 2) & 1u) * 8u;
        uint col = n0 + c.x + (e >> 3) * 16u + (e & 3u);
        if (r < cnt && col < n_ff) {
            uint tok = b_tok[off + r];
            uint slot = b_slot[off + r];
            moe_act[(ulong(tok) * (topk + 1u) + slot) * n_ff + col] = m4_silu(Dg[e]) * Du[e];
        }
    }
}

kernel void mcpo_m4_pf_moe_dn_q8_0(
    constant uint *cfg [[buffer(0)]],
    device const block_q8_0 *w_dn_exps [[buffer(1)]],
    device const float *moe_act [[buffer(2)]],
    device const float *top_w [[buffer(3)]],
    device const uint *b_tok [[buffer(4)]],
    device const uint *b_slot [[buffer(5)]],
    device const uint4 *work_tiles [[buffer(6)]],
    device float *slot_out [[buffer(7)]],
    uint2 tg [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    uint dim = cfg[0], n_ff = cfg[1], topk = cfg[2];
    uint4 wt = work_tiles[tg.y];
    uint exp_id = wt.x, off = wt.y, cnt = wt.z;
    uint n0 = tg.x * 32u;
    uint nb = n_ff >> 5;
    uint m_base = sg * 16u;
    if (m_base >= cnt || n0 >= dim) return;

    device const block_q8_0 *wd = w_dn_exps + ulong(exp_id) * dim * nb;
    ushort2 c = m4_lane_at(lane);

    matmul2d<MCPO_M4_TILE, execution_simdgroup> op;
    auto L = op.get_left_input_cooperative_tensor<half, half, float>();
    auto R = op.get_right_input_cooperative_tensor<half, half, float>();
    auto D = op.get_destination_cooperative_tensor<decltype(L), decltype(R), float>();
    #pragma unroll
    for (ushort e = 0u; e < 16u; ++e) D[e] = 0.0f;

    uint r0 = m_base + c.y, r1 = m_base + c.y + 8u;
    bool ok0 = r0 < cnt, ok1 = r1 < cnt;
    ulong act0 = ok0 ? (ulong(b_tok[off + r0]) * (topk + 1u) + b_slot[off + r0]) : 0ul;
    ulong act1 = ok1 ? (ulong(b_tok[off + r1]) * (topk + 1u) + b_slot[off + r1]) : 0ul;

    for (uint k0 = 0u; k0 < n_ff; k0 += 16u) {
        half4 a0 = ok0 ? half4(*(device const float4 *)(moe_act + act0 * n_ff + k0 + c.x)) : half4(0.0h);
        half4 a1 = ok1 ? half4(*(device const float4 *)(moe_act + act1 * n_ff + k0 + c.x)) : half4(0.0h);
        L[0] = a0.x; L[1] = a0.y; L[2] = a0.z; L[3] = a0.w;
        L[4] = a1.x; L[5] = a1.y; L[6] = a1.z; L[7] = a1.w;
        #pragma unroll
        for (ushort j = 0u; j < 4u; ++j) {
            uint row = n0 + c.y + 8u * j;
            half4 wv = (row < dim) ? m4_load_q8_4(wd, row, nb, k0, c.x) : half4(0.0h);
            R[4u * j + 0u] = wv.x; R[4u * j + 1u] = wv.y; R[4u * j + 2u] = wv.z; R[4u * j + 3u] = wv.w;
        }
        op.run(L, R, D);
    }

    #pragma unroll
    for (ushort e = 0u; e < 16u; ++e) {
        uint r = m_base + c.y + ((e >> 2) & 1u) * 8u;
        uint col = n0 + c.x + (e >> 3) * 16u + (e & 3u);
        if (r < cnt && col < dim) {
            uint tok = b_tok[off + r];
            uint slot = b_slot[off + r];
            float wgt = top_w[ulong(tok) * (topk + 1u) + slot];
            slot_out[(ulong(tok) * (topk + 1u) + slot) * dim + col] = D[e] * wgt;
        }
    }
}
