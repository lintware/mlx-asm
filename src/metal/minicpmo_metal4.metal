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

static inline float m4_q4a_dot16_ns(
    uint2 q, float4 x0, float4 x1, float4 x2, float4 x3, float xsum, half2 dm)
{
    uint lo = q.x, hi = q.y;
    float s = dot(x0, float4(float(lo & 0x000Fu), float(lo & 0x00F0u), float(lo & 0x0F00u), float(lo & 0xF000u)));
    lo >>= 16;
    s += dot(x1, float4(float(lo & 0x000Fu), float(lo & 0x00F0u), float(lo & 0x0F00u), float(lo & 0xF000u)));
    s += dot(x2, float4(float(hi & 0x000Fu), float(hi & 0x00F0u), float(hi & 0x0F00u), float(hi & 0xF000u)));
    hi >>= 16;
    s += dot(x3, float4(float(hi & 0x000Fu), float(hi & 0x00F0u), float(hi & 0x0F00u), float(hi & 0xF000u)));
    return fma(s, float(dm.x), xsum * float(dm.y));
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

static inline uchar4 m4_load_u4_2b(device const uchar *p) {
    device const uchar2 *p2 = (device const uchar2 *)p;
    uchar2 a = p2[0], b = p2[1];
    return uchar4(a.x, a.y, b.x, b.y);
}

static inline half4 m4_load_c4_2b(device const char *p) {
    device const char2 *p2 = (device const char2 *)p;
    char2 a = p2[0], b = p2[1];
    return half4(a.x, a.y, b.x, b.y);
}

template <typename LT>
static inline void m4_load_L_vec4(
    thread LT &L, device const float *A,
    ulong off0, bool ok0, ulong off1, bool ok1, uint kcol)
{
    half4 a0 = ok0 ? half4(*(device const float4 *)(A + off0 + kcol)) : half4(0.0h);
    half4 a1 = ok1 ? half4(*(device const float4 *)(A + off1 + kcol)) : half4(0.0h);
    L[0] = a0.x; L[1] = a0.y; L[2] = a0.z; L[3] = a0.w;
    L[4] = a1.x; L[5] = a1.y; L[6] = a1.z; L[7] = a1.w;
}

template <typename LT>
static inline void m4_load_L_gen(
    thread LT &L, device const float *A, uint M, uint K,
    uint r0, uint kcol, bool k_vec)
{
    uint r1 = r0 + 8u;
    bool ok0 = r0 < M, ok1 = r1 < M;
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
}

template <typename DT>
static inline void m4_tile_to_tg(thread DT &D, threadgroup float (&red)[16][32], ushort2 c) {
    #pragma unroll
    for (ushort e = 0u; e < 16u; ++e) {
        red[c.y + ((e >> 2) & 1u) * 8u][c.x + (e >> 3) * 16u + (e & 3u)] = D[e];
    }
}

template <typename DT>
static inline void m4_store_dense(
    thread DT &D, device float *C, uint M, uint N, uint m_base, uint n0,
    uint add_res, ushort2 c)
{
    #pragma unroll
    for (ushort e = 0u; e < 16u; ++e) {
        uint r = m_base + c.y + ((e >> 2) & 1u) * 8u;
        uint col = n0 + c.x + (e >> 3) * 16u + (e & 3u);
        if (r < M && col < N) {
            if (add_res) C[ulong(r) * N + col] += D[e];
            else C[ulong(r) * N + col] = D[e];
        }
    }
}

template <typename DT>
static inline void m4_store_moe_dn(
    thread DT &D, device float *slot_out, device const float *top_w,
    device const uint *b_tok, device const uint *b_slot,
    uint off, uint cnt, uint dim, uint topk, uint m_base, uint n0, ushort2 c)
{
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

template <typename DT>
static inline void m4_reduce_moe_gu(
    thread DT &D0, thread DT &D1, threadgroup float (&red)[4][16][32],
    device const uint *b_tok, device const uint *b_slot, device float *moe_act,
    uint off, uint cnt, uint n_ff, uint topk, uint n0, ushort sg, ushort lane, ushort2 c)
{
    m4_tile_to_tg(D0, red[sg], c);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint cnt0 = min(cnt, 16u);
    uint col = n0 + lane;
    for (uint r = sg; r < cnt0; r += 4u) {
        if (col < n_ff) {
            float gv = red[0][r][lane] + red[1][r][lane];
            float uv = red[2][r][lane] + red[3][r][lane];
            uint tok = b_tok[off + r];
            uint slot = b_slot[off + r];
            moe_act[(ulong(tok) * (topk + 1u) + slot) * n_ff + col] = m4_silu(gv) * uv;
        }
    }
    if (cnt > 16u) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        m4_tile_to_tg(D1, red[sg], c);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint cnt1 = cnt - 16u;
        for (uint r = sg; r < cnt1; r += 4u) {
            if (col < n_ff) {
                float gv = red[0][r][lane] + red[1][r][lane];
                float uv = red[2][r][lane] + red[3][r][lane];
                uint tok = b_tok[off + 16u + r];
                uint slot = b_slot[off + 16u + r];
                moe_act[(ulong(tok) * (topk + 1u) + slot) * n_ff + col] = m4_silu(gv) * uv;
            }
        }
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
    uint m0 = tg.y * 32u;
    uint n0 = (tg.x * 4u + sg) * 32u;
    if (m0 >= M || n0 >= N) return;
    bool has_m1 = (m0 + 16u) < M;
    ushort2 c = m4_lane_at(lane);

    matmul2d<MCPO_M4_TILE, execution_simdgroup> op;
    auto L = op.get_left_input_cooperative_tensor<half, half, float>();
    auto R = op.get_right_input_cooperative_tensor<half, half, float>();
    auto D0 = op.get_destination_cooperative_tensor<decltype(L), decltype(R), float>();
    auto D1 = op.get_destination_cooperative_tensor<decltype(L), decltype(R), float>();
    #pragma unroll
    for (ushort e = 0u; e < 16u; ++e) { D0[e] = 0.0f; D1[e] = 0.0f; }

    bool k_vec = ((K & 3u) == 0u);
    for (uint k0 = 0u; k0 < K; k0 += 16u) {
        uint kcol = k0 + c.x;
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
        m4_load_L_gen(L, A, M, K, m0 + c.y, kcol, k_vec);
        op.run(L, R, D0);
        if (has_m1) {
            m4_load_L_gen(L, A, M, K, m0 + 16u + c.y, kcol, k_vec);
            op.run(L, R, D1);
        }
    }

    #pragma unroll
    for (ushort e = 0u; e < 16u; ++e) {
        uint r = m0 + c.y + ((e >> 2) & 1u) * 8u;
        uint col = n0 + c.x + (e >> 3) * 16u + (e & 3u);
        if (r < M && col < N) {
            float bv = has_bias ? Bias[col] : 0.0f;
            float v = m4_apply_epilogue(D0[e], bv);
            if (add_res) C[ulong(r) * N + col] += v;
            else C[ulong(r) * N + col] = v;
        }
    }
    if (has_m1) {
        #pragma unroll
        for (ushort e = 0u; e < 16u; ++e) {
            uint r = m0 + 16u + c.y + ((e >> 2) & 1u) * 8u;
            uint col = n0 + c.x + (e >> 3) * 16u + (e & 3u);
            if (r < M && col < N) {
                float bv = has_bias ? Bias[col] : 0.0f;
                float v = m4_apply_epilogue(D1[e], bv);
                if (add_res) C[ulong(r) * N + col] += v;
                else C[ulong(r) * N + col] = v;
            }
        }
    }
}

static inline void m4_load_sb_64x32(
    threadgroup half (&sb)[64][32], device const half *W,
    uint N, uint K, uint n_tg, uint k0, uint w_r0, uint w_col, bool k_vec)
{
    if (k_vec && k0 + 32u <= K) {
        #pragma unroll
        for (uint p = 0u; p < 4u; ++p) {
            uint lr = w_r0 + p * 16u;
            uint gr = n_tg + lr;
            *(threadgroup half4 *)(&sb[lr][w_col]) = (gr < N)
                ? *(device const half4 *)(W + ulong(gr) * K + k0 + w_col)
                : half4(0.0h);
        }
    } else {
        #pragma unroll
        for (uint p = 0u; p < 4u; ++p) {
            uint lr = w_r0 + p * 16u;
            uint gr = n_tg + lr;
            uint gk = k0 + w_col;
            half4 wv = half4(0.0h);
            if (gr < N) {
                if (k_vec && gk + 4u <= K) {
                    wv = *(device const half4 *)(W + ulong(gr) * K + gk);
                } else {
                    wv = half4(gk + 0u < K ? W[ulong(gr) * K + gk + 0u] : 0.0h,
                               gk + 1u < K ? W[ulong(gr) * K + gk + 1u] : 0.0h,
                               gk + 2u < K ? W[ulong(gr) * K + gk + 2u] : 0.0h,
                               gk + 3u < K ? W[ulong(gr) * K + gk + 3u] : 0.0h);
                }
            }
            *(threadgroup half4 *)(&sb[lr][w_col]) = wv;
        }
    }
}

template <typename DT>
static inline void m4_store_f16_tile(
    thread DT &D, device const float *Bias, device float *C,
    uint M, uint N, uint m_base, uint n_base, uint has_bias, uint add_res, ushort2 c)
{
    float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
    float b4 = 0.0f, b5 = 0.0f, b6 = 0.0f, b7 = 0.0f;
    uint c0 = n_base + c.x;
    uint c1 = c0 + 16u;
    if (has_bias) {
        if (c0 + 0u < N) b0 = Bias[c0 + 0u];
        if (c0 + 1u < N) b1 = Bias[c0 + 1u];
        if (c0 + 2u < N) b2 = Bias[c0 + 2u];
        if (c0 + 3u < N) b3 = Bias[c0 + 3u];
        if (c1 + 0u < N) b4 = Bias[c1 + 0u];
        if (c1 + 1u < N) b5 = Bias[c1 + 1u];
        if (c1 + 2u < N) b6 = Bias[c1 + 2u];
        if (c1 + 3u < N) b7 = Bias[c1 + 3u];
    }
    const float bv[8] = { b0, b1, b2, b3, b4, b5, b6, b7 };
    #pragma unroll
    for (ushort e = 0u; e < 16u; ++e) {
        uint r = m_base + c.y + ((e >> 2) & 1u) * 8u;
        uint col = n_base + c.x + (e >> 3) * 16u + (e & 3u);
        if (r < M && col < N) {
            float v = m4_apply_epilogue(D[e], bv[((e >> 3) << 2) | (e & 3u)]);
            if (add_res) C[ulong(r) * N + col] += v;
            else C[ulong(r) * N + col] = v;
        }
    }
}

kernel void mcpo_m4_gemm_f16_128x64(
    constant uint *cfg [[buffer(0)]],
    device const float *A [[buffer(1)]],
    device const half *W [[buffer(2)]],
    device const float *Bias [[buffer(3)]],
    device float *C [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    uint M = cfg[0], N = cfg[1], K = cfg[2], has_bias = cfg[3], add_res = cfg[4];
    uint m_tg = tg.y * 128u;
    uint n_tg = tg.x * 64u;
    if (m_tg >= M || n_tg >= N) return;
    uint m0 = m_tg + sg * 32u;
    bool has_m0 = m0 < M;
    bool has_m1 = (m0 + 16u) < M;
    bool has_n1 = (n_tg + 32u) < N;
    ushort2 c = m4_lane_at(lane);
    uint w_col = (tid & 7u) * 4u;
    uint w_r0 = tid >> 3;
    bool k_vec = ((K & 3u) == 0u);

    threadgroup half sb[2][64][32];
    m4_load_sb_64x32(sb[0], W, N, K, n_tg, 0u, w_r0, w_col, k_vec);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    matmul2d<MCPO_M4_TILE, execution_simdgroup> op;
    auto L0 = op.get_left_input_cooperative_tensor<half, half, float>();
    auto L1 = op.get_left_input_cooperative_tensor<half, half, float>();
    auto R = op.get_right_input_cooperative_tensor<half, half, float>();
    auto D00 = op.get_destination_cooperative_tensor<decltype(L0), decltype(R), float>();
    auto D01 = op.get_destination_cooperative_tensor<decltype(L0), decltype(R), float>();
    auto D10 = op.get_destination_cooperative_tensor<decltype(L0), decltype(R), float>();
    auto D11 = op.get_destination_cooperative_tensor<decltype(L0), decltype(R), float>();
    #pragma unroll
    for (ushort e = 0u; e < 16u; ++e) {
        D00[e] = 0.0f; D01[e] = 0.0f; D10[e] = 0.0f; D11[e] = 0.0f;
    }

    uint r0 = m0 + c.y, r1 = r0 + 8u, r2 = r0 + 16u, r3 = r0 + 24u;
    bool ok0 = r0 < M, ok1 = r1 < M, ok2 = r2 < M, ok3 = r3 < M;
    ulong o0 = ulong(r0) * K, o1 = ulong(r1) * K, o2 = ulong(r2) * K, o3 = ulong(r3) * K;

    uint buf = 0u;
    for (uint k0 = 0u; k0 < K; k0 += 32u) {
        bool has_next = (k0 + 32u) < K;
        if (has_next) {
            m4_load_sb_64x32(sb[buf ^ 1u], W, N, K, n_tg, k0 + 32u, w_r0, w_col, k_vec);
        }
        if (has_m0) {
            bool full_k = k_vec && (k0 + 32u <= K);
            #pragma unroll
            for (uint kk = 0u; kk < 32u; kk += 16u) {
                uint kcol = k0 + kk + c.x;
                if (full_k) {
                    m4_load_L_vec4(L0, A, o0, ok0, o1, ok1, kcol);
                    if (has_m1) m4_load_L_vec4(L1, A, o2, ok2, o3, ok3, kcol);
                } else {
                    m4_load_L_gen(L0, A, M, K, r0, kcol, k_vec);
                    if (has_m1) m4_load_L_gen(L1, A, M, K, r2, kcol, k_vec);
                }
                #pragma unroll
                for (ushort j = 0u; j < 4u; ++j) {
                    half4 wv = *(threadgroup const half4 *)(&sb[buf][c.y + 8u * j][kk + c.x]);
                    R[4u * j + 0u] = wv.x; R[4u * j + 1u] = wv.y; R[4u * j + 2u] = wv.z; R[4u * j + 3u] = wv.w;
                }
                op.run(L0, R, D00);
                if (has_m1) op.run(L1, R, D10);
                if (has_n1) {
                    #pragma unroll
                    for (ushort j = 0u; j < 4u; ++j) {
                        half4 wv = *(threadgroup const half4 *)(&sb[buf][32u + c.y + 8u * j][kk + c.x]);
                        R[4u * j + 0u] = wv.x; R[4u * j + 1u] = wv.y; R[4u * j + 2u] = wv.z; R[4u * j + 3u] = wv.w;
                    }
                    op.run(L0, R, D01);
                    if (has_m1) op.run(L1, R, D11);
                }
            }
        }
        if (has_next) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            buf ^= 1u;
        }
    }

    if (has_m0) {
        m4_store_f16_tile(D00, Bias, C, M, N, m0, n_tg, has_bias, add_res, c);
        if (has_n1) m4_store_f16_tile(D01, Bias, C, M, N, m0, n_tg + 32u, has_bias, add_res, c);
    }
    if (has_m1) {
        m4_store_f16_tile(D10, Bias, C, M, N, m0 + 16u, n_tg, has_bias, add_res, c);
        if (has_n1) m4_store_f16_tile(D11, Bias, C, M, N, m0 + 16u, n_tg + 32u, has_bias, add_res, c);
    }
}

kernel void mcpo_m4_gemm_f16_64x64(
    constant uint *cfg [[buffer(0)]],
    device const float *A [[buffer(1)]],
    device const half *W [[buffer(2)]],
    device const float *Bias [[buffer(3)]],
    device float *C [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    uint M = cfg[0], N = cfg[1], K = cfg[2], has_bias = cfg[3], add_res = cfg[4];
    uint m_tg = tg.y * 64u;
    uint n_tg = tg.x * 64u;
    if (m_tg >= M || n_tg >= N) return;
    uint sg_m = sg >> 1;
    uint sg_n = sg & 1u;
    uint m0 = m_tg + sg_m * 32u;
    uint n0 = n_tg + sg_n * 32u;
    bool has_m0 = m0 < M && n0 < N;
    bool has_m1 = (m0 + 16u) < M && n0 < N;
    ushort2 c = m4_lane_at(lane);
    uint w_col = (tid & 7u) * 4u;
    uint w_r0 = tid >> 3;
    bool k_vec = ((K & 3u) == 0u);

    threadgroup half sb[2][64][32];
    m4_load_sb_64x32(sb[0], W, N, K, n_tg, 0u, w_r0, w_col, k_vec);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    matmul2d<MCPO_M4_TILE, execution_simdgroup> op;
    auto L = op.get_left_input_cooperative_tensor<half, half, float>();
    auto R = op.get_right_input_cooperative_tensor<half, half, float>();
    auto D0 = op.get_destination_cooperative_tensor<decltype(L), decltype(R), float>();
    auto D1 = op.get_destination_cooperative_tensor<decltype(L), decltype(R), float>();
    #pragma unroll
    for (ushort e = 0u; e < 16u; ++e) { D0[e] = 0.0f; D1[e] = 0.0f; }

    uint r0 = m0 + c.y, r1 = r0 + 8u, r2 = r0 + 16u, r3 = r0 + 24u;
    bool ok0 = r0 < M, ok1 = r1 < M, ok2 = r2 < M, ok3 = r3 < M;
    ulong o0 = ulong(r0) * K, o1 = ulong(r1) * K, o2 = ulong(r2) * K, o3 = ulong(r3) * K;
    uint sb_row_base = sg_n * 32u;

    uint buf = 0u;
    for (uint k0 = 0u; k0 < K; k0 += 32u) {
        bool has_next = (k0 + 32u) < K;
        if (has_next) {
            m4_load_sb_64x32(sb[buf ^ 1u], W, N, K, n_tg, k0 + 32u, w_r0, w_col, k_vec);
        }
        if (has_m0) {
            bool full_k = k_vec && (k0 + 32u <= K);
            #pragma unroll
            for (uint kk = 0u; kk < 32u; kk += 16u) {
                uint kcol = k0 + kk + c.x;
                #pragma unroll
                for (ushort j = 0u; j < 4u; ++j) {
                    half4 wv = *(threadgroup const half4 *)(&sb[buf][sb_row_base + c.y + 8u * j][kk + c.x]);
                    R[4u * j + 0u] = wv.x; R[4u * j + 1u] = wv.y; R[4u * j + 2u] = wv.z; R[4u * j + 3u] = wv.w;
                }
                if (full_k) {
                    m4_load_L_vec4(L, A, o0, ok0, o1, ok1, kcol);
                    op.run(L, R, D0);
                    if (has_m1) {
                        m4_load_L_vec4(L, A, o2, ok2, o3, ok3, kcol);
                        op.run(L, R, D1);
                    }
                } else {
                    m4_load_L_gen(L, A, M, K, r0, kcol, k_vec);
                    op.run(L, R, D0);
                    if (has_m1) {
                        m4_load_L_gen(L, A, M, K, r2, kcol, k_vec);
                        op.run(L, R, D1);
                    }
                }
            }
        }
        if (has_next) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            buf ^= 1u;
        }
    }

    if (has_m0) m4_store_f16_tile(D0, Bias, C, M, N, m0, n0, has_bias, add_res, c);
    if (has_m1) m4_store_f16_tile(D1, Bias, C, M, N, m0 + 16u, n0, has_bias, add_res, c);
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
    uint n_pad = (N + 31u) & ~31u;
    uint m0 = tg.y * 32u;
    uint n0 = (tg.x * 4u + sg) * 32u;
    if (m0 >= M || n0 >= N) return;
    bool has_m1 = (m0 + 16u) < M;
    uint strip = n0 >> 5;
    ushort2 c = m4_lane_at(lane);
    uint ch = c.x >> 2;

    device const ushort *q_all = (device const ushort *)W;
    device const half2 *dm_all = (device const half2 *)(W + ulong(n_pad) * (K >> 1));

    matmul2d<MCPO_M4_TILE, execution_simdgroup> op;
    auto L = op.get_left_input_cooperative_tensor<half, half, float>();
    auto R = op.get_right_input_cooperative_tensor<half, half, float>();
    auto D0 = op.get_destination_cooperative_tensor<decltype(L), decltype(R), float>();
    auto D1 = op.get_destination_cooperative_tensor<decltype(L), decltype(R), float>();
    #pragma unroll
    for (ushort e = 0u; e < 16u; ++e) { D0[e] = 0.0f; D1[e] = 0.0f; }

    uint r0 = m0 + c.y, r1 = r0 + 8u, r2 = r0 + 16u, r3 = r0 + 24u;
    bool ok0 = r0 < M, ok1 = r1 < M, ok2 = r2 < M, ok3 = r3 < M;
    ulong o0 = ulong(r0) * K, o1 = ulong(r1) * K, o2 = ulong(r2) * K, o3 = ulong(r3) * K;

    for (uint g = 0u; g < ng; ++g) {
        ulong gb = ulong(strip) * ng + g;
        device const ushort *qg = q_all + gb * 512u + ch;
        device const half2 *dmg = dm_all + gb * 32u;
        half sv[4], mv[4];
        ushort4 nb_w[4];
        #pragma unroll
        for (ushort j = 0u; j < 4u; ++j) {
            uint lr = c.y + 8u * j;
            half2 dmv = dmg[lr];
            sv[j] = dmv.x * 16.0h;
            mv[j] = fma(-16.0h, dmv.x, dmv.y);
            device const ushort *p = qg + lr * 16u;
            nb_w[j] = ushort4(p[0], p[4], p[8], p[12]);
        }
        #pragma unroll
        for (ushort qk = 0u; qk < 4u; ++qk) {
            uint kcol = g * 64u + qk * 16u + c.x;
            #pragma unroll
            for (ushort j = 0u; j < 4u; ++j) {
                half4 wv = m4_decode4(nb_w[j][qk], sv[j], mv[j]);
                R[4u * j + 0u] = wv.x; R[4u * j + 1u] = wv.y; R[4u * j + 2u] = wv.z; R[4u * j + 3u] = wv.w;
            }
            m4_load_L_vec4(L, A, o0, ok0, o1, ok1, kcol);
            op.run(L, R, D0);
            if (has_m1) {
                m4_load_L_vec4(L, A, o2, ok2, o3, ok3, kcol);
                op.run(L, R, D1);
            }
        }
    }

    m4_store_dense(D0, C, M, N, m0, n0, add_res, c);
    if (has_m1) m4_store_dense(D1, C, M, N, m0 + 16u, n0, add_res, c);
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
    uint n_pad = (N + 31u) & ~31u;
    uint m0 = tg.y * 16u;
    uint cnt = min(16u, M - m0);
    uint n0 = tg.x * 32u;
    if (n0 >= N) return;
    uint strip = tg.x;
    ushort2 c = m4_lane_at(lane);
    uint ch = c.x >> 2;

    device const ushort *q_all = (device const ushort *)W;
    device const half2 *dm_all = (device const half2 *)(W + ulong(n_pad) * (K >> 1));

    matmul2d<MCPO_M4_TILE, execution_simdgroup> op;
    auto L = op.get_left_input_cooperative_tensor<half, half, float>();
    auto R = op.get_right_input_cooperative_tensor<half, half, float>();
    auto D = op.get_destination_cooperative_tensor<decltype(L), decltype(R), float>();
    #pragma unroll
    for (ushort e = 0u; e < 16u; ++e) D[e] = 0.0f;

    uint r0 = m0 + c.y, r1 = m0 + c.y + 8u;
    bool ok0 = r0 < M, ok1 = r1 < M;
    ulong o0 = ulong(r0) * K, o1 = ulong(r1) * K;

    for (uint g = sg; g < ng; g += 4u) {
        ulong gb = ulong(strip) * ng + g;
        device const ushort *qg = q_all + gb * 512u + ch;
        device const half2 *dmg = dm_all + gb * 32u;
        half sv[4], mv[4];
        ushort4 nb_w[4];
        #pragma unroll
        for (ushort j = 0u; j < 4u; ++j) {
            uint lr = c.y + 8u * j;
            half2 dmv = dmg[lr];
            sv[j] = dmv.x * 16.0h;
            mv[j] = fma(-16.0h, dmv.x, dmv.y);
            device const ushort *p = qg + lr * 16u;
            nb_w[j] = ushort4(p[0], p[4], p[8], p[12]);
        }
        #pragma unroll
        for (ushort qk = 0u; qk < 4u; ++qk) {
            uint kcol = g * 64u + qk * 16u + c.x;
            m4_load_L_vec4(L, A, o0, ok0, o1, ok1, kcol);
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
    uint m0 = tg.y * 32u;
    uint n0 = (tg.x * 4u + sg) * 32u;
    if (m0 >= M || n0 >= N) return;
    bool has_m1 = (m0 + 16u) < M;
    ushort2 c = m4_lane_at(lane);

    matmul2d<MCPO_M4_TILE, execution_simdgroup> op;
    auto L = op.get_left_input_cooperative_tensor<half, half, float>();
    auto R = op.get_right_input_cooperative_tensor<half, half, float>();
    auto D0 = op.get_destination_cooperative_tensor<decltype(L), decltype(R), float>();
    auto D1 = op.get_destination_cooperative_tensor<decltype(L), decltype(R), float>();
    #pragma unroll
    for (ushort e = 0u; e < 16u; ++e) { D0[e] = 0.0f; D1[e] = 0.0f; }

    uint r0 = m0 + c.y, r1 = r0 + 8u, r2 = r0 + 16u, r3 = r0 + 24u;
    bool ok0 = r0 < M, ok1 = r1 < M, ok2 = r2 < M, ok3 = r3 < M;
    ulong o0 = ulong(r0) * K, o1 = ulong(r1) * K, o2 = ulong(r2) * K, o3 = ulong(r3) * K;

    for (uint b = 0u; b < nb; ++b) {
        half4 w0[4], w1[4];
        #pragma unroll
        for (ushort j = 0u; j < 4u; ++j) {
            uint row = n0 + c.y + 8u * j;
            if (row < N) {
                device const block_q8_0 &blk = W[ulong(row) * nb + b];
                half dv = blk.d;
                w0[j] = m4_load_c4_2b(blk.qs + c.x) * dv;
                w1[j] = m4_load_c4_2b(blk.qs + 16u + c.x) * dv;
            } else {
                w0[j] = half4(0.0h); w1[j] = half4(0.0h);
            }
        }
        uint kcol0 = b * 32u + c.x;
        #pragma unroll
        for (ushort j = 0u; j < 4u; ++j) {
            R[4u * j + 0u] = w0[j].x; R[4u * j + 1u] = w0[j].y; R[4u * j + 2u] = w0[j].z; R[4u * j + 3u] = w0[j].w;
        }
        m4_load_L_vec4(L, A, o0, ok0, o1, ok1, kcol0);
        op.run(L, R, D0);
        if (has_m1) {
            m4_load_L_vec4(L, A, o2, ok2, o3, ok3, kcol0);
            op.run(L, R, D1);
        }
        uint kcol1 = kcol0 + 16u;
        #pragma unroll
        for (ushort j = 0u; j < 4u; ++j) {
            R[4u * j + 0u] = w1[j].x; R[4u * j + 1u] = w1[j].y; R[4u * j + 2u] = w1[j].z; R[4u * j + 3u] = w1[j].w;
        }
        m4_load_L_vec4(L, A, o0, ok0, o1, ok1, kcol1);
        op.run(L, R, D0);
        if (has_m1) {
            m4_load_L_vec4(L, A, o2, ok2, o3, ok3, kcol1);
            op.run(L, R, D1);
        }
    }

    m4_store_dense(D0, C, M, N, m0, n0, add_res, c);
    if (has_m1) m4_store_dense(D1, C, M, N, m0 + 16u, n0, add_res, c);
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
    uint m0 = tg.y * 32u;
    uint n0 = (tg.x * 4u + sg) * 32u;
    if (m0 >= M || n0 >= N) return;
    bool has_m1 = (m0 + 16u) < M;
    ushort2 c = m4_lane_at(lane);

    matmul2d<MCPO_M4_TILE, execution_simdgroup> op;
    auto L = op.get_left_input_cooperative_tensor<half, half, float>();
    auto R = op.get_right_input_cooperative_tensor<half, half, float>();
    auto D0 = op.get_destination_cooperative_tensor<decltype(L), decltype(R), float>();
    auto D1 = op.get_destination_cooperative_tensor<decltype(L), decltype(R), float>();
    #pragma unroll
    for (ushort e = 0u; e < 16u; ++e) { D0[e] = 0.0f; D1[e] = 0.0f; }

    uint r0 = m0 + c.y, r1 = r0 + 8u, r2 = r0 + 16u, r3 = r0 + 24u;
    bool ok0 = r0 < M, ok1 = r1 < M, ok2 = r2 < M, ok3 = r3 < M;
    ulong o0 = ulong(r0) * K, o1 = ulong(r1) * K, o2 = ulong(r2) * K, o3 = ulong(r3) * K;

    for (uint b = 0u; b < nb; ++b) {
        for (uint jj = 0u; jj < 4u; ++jj) {
            half dl[4], ml[4], dh[4], mh[4];
            uchar4 b0[4], b1[4];
            #pragma unroll
            for (ushort j = 0u; j < 4u; ++j) {
                uint row = n0 + c.y + 8u * j;
                if (row < N) {
                    device const block_q4_K &blk = W[ulong(row) * nb + b];
                    m4_k4_scale_min(2u * jj, blk.scales, dl[j], ml[j], blk.d, blk.dmin);
                    m4_k4_scale_min(2u * jj + 1u, blk.scales, dh[j], mh[j], blk.d, blk.dmin);
                    b0[j] = *(device const uchar4 *)(blk.qs + jj * 32u + c.x);
                    b1[j] = *(device const uchar4 *)(blk.qs + jj * 32u + 16u + c.x);
                } else {
                    dl[j] = 0.0h; ml[j] = 0.0h; dh[j] = 0.0h; mh[j] = 0.0h;
                    b0[j] = uchar4(0u); b1[j] = uchar4(0u);
                }
            }
            uint kb = b * 256u + jj * 64u + c.x;
            #pragma unroll
            for (ushort j = 0u; j < 4u; ++j) {
                half4 wv = fma(half4(b0[j] & 0x0Fu), half4(dl[j]), -half4(ml[j]));
                R[4u * j + 0u] = wv.x; R[4u * j + 1u] = wv.y; R[4u * j + 2u] = wv.z; R[4u * j + 3u] = wv.w;
            }
            m4_load_L_vec4(L, A, o0, ok0, o1, ok1, kb);
            op.run(L, R, D0);
            if (has_m1) { m4_load_L_vec4(L, A, o2, ok2, o3, ok3, kb); op.run(L, R, D1); }

            #pragma unroll
            for (ushort j = 0u; j < 4u; ++j) {
                half4 wv = fma(half4(b1[j] & 0x0Fu), half4(dl[j]), -half4(ml[j]));
                R[4u * j + 0u] = wv.x; R[4u * j + 1u] = wv.y; R[4u * j + 2u] = wv.z; R[4u * j + 3u] = wv.w;
            }
            m4_load_L_vec4(L, A, o0, ok0, o1, ok1, kb + 16u);
            op.run(L, R, D0);
            if (has_m1) { m4_load_L_vec4(L, A, o2, ok2, o3, ok3, kb + 16u); op.run(L, R, D1); }

            #pragma unroll
            for (ushort j = 0u; j < 4u; ++j) {
                half4 wv = fma(half4(b0[j] >> 4), half4(dh[j]), -half4(mh[j]));
                R[4u * j + 0u] = wv.x; R[4u * j + 1u] = wv.y; R[4u * j + 2u] = wv.z; R[4u * j + 3u] = wv.w;
            }
            m4_load_L_vec4(L, A, o0, ok0, o1, ok1, kb + 32u);
            op.run(L, R, D0);
            if (has_m1) { m4_load_L_vec4(L, A, o2, ok2, o3, ok3, kb + 32u); op.run(L, R, D1); }

            #pragma unroll
            for (ushort j = 0u; j < 4u; ++j) {
                half4 wv = fma(half4(b1[j] >> 4), half4(dh[j]), -half4(mh[j]));
                R[4u * j + 0u] = wv.x; R[4u * j + 1u] = wv.y; R[4u * j + 2u] = wv.z; R[4u * j + 3u] = wv.w;
            }
            m4_load_L_vec4(L, A, o0, ok0, o1, ok1, kb + 48u);
            op.run(L, R, D0);
            if (has_m1) { m4_load_L_vec4(L, A, o2, ok2, o3, ok3, kb + 48u); op.run(L, R, D1); }
        }
    }

    m4_store_dense(D0, C, M, N, m0, n0, add_res, c);
    if (has_m1) m4_store_dense(D1, C, M, N, m0 + 16u, n0, add_res, c);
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
    uint m0 = tg.y * 32u;
    uint n0 = (tg.x * 4u + sg) * 32u;
    if (m0 >= M || n0 >= N) return;
    bool has_m1 = (m0 + 16u) < M;
    ushort2 c = m4_lane_at(lane);

    matmul2d<MCPO_M4_TILE, execution_simdgroup> op;
    auto L = op.get_left_input_cooperative_tensor<half, half, float>();
    auto R = op.get_right_input_cooperative_tensor<half, half, float>();
    auto D0 = op.get_destination_cooperative_tensor<decltype(L), decltype(R), float>();
    auto D1 = op.get_destination_cooperative_tensor<decltype(L), decltype(R), float>();
    #pragma unroll
    for (ushort e = 0u; e < 16u; ++e) { D0[e] = 0.0f; D1[e] = 0.0f; }

    uint r0 = m0 + c.y, r1 = r0 + 8u, r2 = r0 + 16u, r3 = r0 + 24u;
    bool ok0 = r0 < M, ok1 = r1 < M, ok2 = r2 < M, ok3 = r3 < M;
    ulong o0 = ulong(r0) * K, o1 = ulong(r1) * K, o2 = ulong(r2) * K, o3 = ulong(r3) * K;

    for (uint b = 0u; b < nb; ++b) {
        for (uint h = 0u; h < 2u; ++h) {
            for (uint half16 = 0u; half16 < 2u; ++half16) {
                uint off32 = half16 * 16u + c.x;
                uchar4 qa[4], qb[4], qhv[4];
                half4 ds[4];
                #pragma unroll
                for (ushort j = 0u; j < 4u; ++j) {
                    uint row = n0 + c.y + 8u * j;
                    if (row < N) {
                        device const block_q6_K &blk = W[ulong(row) * nb + b];
                        device const uchar *ql = blk.ql + h * 64u;
                        device const uchar *qh = blk.qh + h * 32u;
                        device const char *sc = blk.scales + h * 8u;
                        qa[j] = m4_load_u4_2b(ql + off32);
                        qb[j] = m4_load_u4_2b(ql + 32u + off32);
                        qhv[j] = m4_load_u4_2b(qh + off32);
                        half gd = blk.d;
                        ds[j] = half4(gd * half(sc[half16]),
                                      gd * half(sc[half16 + 2u]),
                                      gd * half(sc[half16 + 4u]),
                                      gd * half(sc[half16 + 6u]));
                    } else {
                        qa[j] = uchar4(0u); qb[j] = uchar4(0u); qhv[j] = uchar4(0u); ds[j] = half4(0.0h);
                    }
                }
                uint kb = b * 256u + h * 128u + off32;

                #pragma unroll
                for (ushort j = 0u; j < 4u; ++j) {
                    half4 wv = half4(int4((qa[j] & 0x0Fu) | ((qhv[j] & 3u) << 4)) - 32) * ds[j].x;
                    R[4u * j + 0u] = wv.x; R[4u * j + 1u] = wv.y; R[4u * j + 2u] = wv.z; R[4u * j + 3u] = wv.w;
                }
                m4_load_L_vec4(L, A, o0, ok0, o1, ok1, kb);
                op.run(L, R, D0);
                if (has_m1) { m4_load_L_vec4(L, A, o2, ok2, o3, ok3, kb); op.run(L, R, D1); }

                #pragma unroll
                for (ushort j = 0u; j < 4u; ++j) {
                    half4 wv = half4(int4((qb[j] & 0x0Fu) | (((qhv[j] >> 2) & 3u) << 4)) - 32) * ds[j].y;
                    R[4u * j + 0u] = wv.x; R[4u * j + 1u] = wv.y; R[4u * j + 2u] = wv.z; R[4u * j + 3u] = wv.w;
                }
                m4_load_L_vec4(L, A, o0, ok0, o1, ok1, kb + 32u);
                op.run(L, R, D0);
                if (has_m1) { m4_load_L_vec4(L, A, o2, ok2, o3, ok3, kb + 32u); op.run(L, R, D1); }

                #pragma unroll
                for (ushort j = 0u; j < 4u; ++j) {
                    half4 wv = half4(int4((qa[j] >> 4) | (((qhv[j] >> 4) & 3u) << 4)) - 32) * ds[j].z;
                    R[4u * j + 0u] = wv.x; R[4u * j + 1u] = wv.y; R[4u * j + 2u] = wv.z; R[4u * j + 3u] = wv.w;
                }
                m4_load_L_vec4(L, A, o0, ok0, o1, ok1, kb + 64u);
                op.run(L, R, D0);
                if (has_m1) { m4_load_L_vec4(L, A, o2, ok2, o3, ok3, kb + 64u); op.run(L, R, D1); }

                #pragma unroll
                for (ushort j = 0u; j < 4u; ++j) {
                    half4 wv = half4(int4((qb[j] >> 4) | (((qhv[j] >> 6) & 3u) << 4)) - 32) * ds[j].w;
                    R[4u * j + 0u] = wv.x; R[4u * j + 1u] = wv.y; R[4u * j + 2u] = wv.z; R[4u * j + 3u] = wv.w;
                }
                m4_load_L_vec4(L, A, o0, ok0, o1, ok1, kb + 96u);
                op.run(L, R, D0);
                if (has_m1) { m4_load_L_vec4(L, A, o2, ok2, o3, ok3, kb + 96u); op.run(L, R, D1); }
            }
        }
    }

    m4_store_dense(D0, C, M, N, m0, n0, add_res, c);
    if (has_m1) m4_store_dense(D1, C, M, N, m0 + 16u, n0, add_res, c);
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
    if (n0 >= n_ff) return;
    bool has_m1 = cnt > 16u;
    uint ng = dim >> 6;
    uint n_pad = (n_ff + 31u) & ~31u;
    uint strip = tg.x;
    ulong exp_bytes = ulong(n_pad) * (dim >> 1) + ulong(n_pad) * ng * 4u;

    uint is_up = sg >> 1;
    uint k_half = sg & 1u;
    device const uchar *w_base = (is_up ? w_up_exps : w_gate_exps) + ulong(exp_id) * exp_bytes;
    device const ushort *q_all = (device const ushort *)w_base;
    device const half2 *dm_all = (device const half2 *)(w_base + ulong(n_pad) * (dim >> 1));
    ushort2 c = m4_lane_at(lane);
    uint ch = c.x >> 2;

    matmul2d<MCPO_M4_TILE, execution_simdgroup> op;
    auto L = op.get_left_input_cooperative_tensor<half, half, float>();
    auto R = op.get_right_input_cooperative_tensor<half, half, float>();
    auto D0 = op.get_destination_cooperative_tensor<decltype(L), decltype(R), float>();
    auto D1 = op.get_destination_cooperative_tensor<decltype(L), decltype(R), float>();
    #pragma unroll
    for (ushort e = 0u; e < 16u; ++e) { D0[e] = 0.0f; D1[e] = 0.0f; }

    uint r0 = c.y, r1 = r0 + 8u, r2 = r0 + 16u, r3 = r0 + 24u;
    bool ok0 = r0 < cnt, ok1 = r1 < cnt, ok2 = r2 < cnt, ok3 = r3 < cnt;
    ulong o0 = ok0 ? ulong(b_tok[off + r0]) * dim : 0ul;
    ulong o1 = ok1 ? ulong(b_tok[off + r1]) * dim : 0ul;
    ulong o2 = ok2 ? ulong(b_tok[off + r2]) * dim : 0ul;
    ulong o3 = ok3 ? ulong(b_tok[off + r3]) * dim : 0ul;

    for (uint g = k_half; g < ng; g += 2u) {
        ulong gb = ulong(strip) * ng + g;
        device const ushort *qg = q_all + gb * 512u + ch;
        device const half2 *dmg = dm_all + gb * 32u;
        half sv[4], mv[4];
        ushort4 nb_w[4];
        #pragma unroll
        for (ushort j = 0u; j < 4u; ++j) {
            uint lr = c.y + 8u * j;
            half2 dmv = dmg[lr];
            sv[j] = dmv.x * 16.0h;
            mv[j] = fma(-16.0h, dmv.x, dmv.y);
            device const ushort *p = qg + lr * 16u;
            nb_w[j] = ushort4(p[0], p[4], p[8], p[12]);
        }
        #pragma unroll
        for (ushort qk = 0u; qk < 4u; ++qk) {
            uint kcol = g * 64u + qk * 16u + c.x;
            #pragma unroll
            for (ushort j = 0u; j < 4u; ++j) {
                half4 wv = m4_decode4(nb_w[j][qk], sv[j], mv[j]);
                R[4u * j + 0u] = wv.x; R[4u * j + 1u] = wv.y; R[4u * j + 2u] = wv.z; R[4u * j + 3u] = wv.w;
            }
            m4_load_L_vec4(L, x, o0, ok0, o1, ok1, kcol);
            op.run(L, R, D0);
            if (has_m1) {
                m4_load_L_vec4(L, x, o2, ok2, o3, ok3, kcol);
                op.run(L, R, D1);
            }
        }
    }

    threadgroup float red[4][16][32];
    m4_reduce_moe_gu(D0, D1, red, b_tok, b_slot, moe_act, off, cnt, n_ff, topk, n0, sg, lane, c);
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
    uint n0 = (tg.x * 4u + sg) * 32u;
    if (n0 >= dim) return;
    bool has_m1 = cnt > 16u;
    uint ng = n_ff >> 6;
    uint n_pad = (dim + 31u) & ~31u;
    uint strip = n0 >> 5;
    ulong exp_bytes = ulong(n_pad) * (n_ff >> 1) + ulong(n_pad) * ng * 4u;

    device const uchar *wd = w_dn_exps + ulong(exp_id) * exp_bytes;
    device const ushort *q_all = (device const ushort *)wd;
    device const half2 *dm_all = (device const half2 *)(wd + ulong(n_pad) * (n_ff >> 1));
    ushort2 c = m4_lane_at(lane);
    uint ch = c.x >> 2;

    matmul2d<MCPO_M4_TILE, execution_simdgroup> op;
    auto L = op.get_left_input_cooperative_tensor<half, half, float>();
    auto R = op.get_right_input_cooperative_tensor<half, half, float>();
    auto D0 = op.get_destination_cooperative_tensor<decltype(L), decltype(R), float>();
    auto D1 = op.get_destination_cooperative_tensor<decltype(L), decltype(R), float>();
    #pragma unroll
    for (ushort e = 0u; e < 16u; ++e) { D0[e] = 0.0f; D1[e] = 0.0f; }

    uint r0 = c.y, r1 = r0 + 8u, r2 = r0 + 16u, r3 = r0 + 24u;
    bool ok0 = r0 < cnt, ok1 = r1 < cnt, ok2 = r2 < cnt, ok3 = r3 < cnt;
    ulong o0 = ok0 ? (ulong(b_tok[off + r0]) * (topk + 1u) + b_slot[off + r0]) * n_ff : 0ul;
    ulong o1 = ok1 ? (ulong(b_tok[off + r1]) * (topk + 1u) + b_slot[off + r1]) * n_ff : 0ul;
    ulong o2 = ok2 ? (ulong(b_tok[off + r2]) * (topk + 1u) + b_slot[off + r2]) * n_ff : 0ul;
    ulong o3 = ok3 ? (ulong(b_tok[off + r3]) * (topk + 1u) + b_slot[off + r3]) * n_ff : 0ul;

    for (uint g = 0u; g < ng; ++g) {
        ulong gb = ulong(strip) * ng + g;
        device const ushort *qg = q_all + gb * 512u + ch;
        device const half2 *dmg = dm_all + gb * 32u;
        half sv[4], mv[4];
        ushort4 nb_w[4];
        #pragma unroll
        for (ushort j = 0u; j < 4u; ++j) {
            uint lr = c.y + 8u * j;
            half2 dmv = dmg[lr];
            sv[j] = dmv.x * 16.0h; mv[j] = fma(-16.0h, dmv.x, dmv.y);
            device const ushort *p = qg + lr * 16u;
            nb_w[j] = ushort4(p[0], p[4], p[8], p[12]);
        }
        #pragma unroll
        for (ushort qk = 0u; qk < 4u; ++qk) {
            uint kcol = g * 64u + qk * 16u + c.x;
            #pragma unroll
            for (ushort j = 0u; j < 4u; ++j) {
                half4 wv = m4_decode4(nb_w[j][qk], sv[j], mv[j]);
                R[4u * j + 0u] = wv.x; R[4u * j + 1u] = wv.y; R[4u * j + 2u] = wv.z; R[4u * j + 3u] = wv.w;
            }
            m4_load_L_vec4(L, moe_act, o0, ok0, o1, ok1, kcol);
            op.run(L, R, D0);
            if (has_m1) {
                m4_load_L_vec4(L, moe_act, o2, ok2, o3, ok3, kcol);
                op.run(L, R, D1);
            }
        }
    }

    m4_store_moe_dn(D0, slot_out, top_w, b_tok, b_slot, off, cnt, dim, topk, 0u, n0, c);
    if (has_m1) m4_store_moe_dn(D1, slot_out, top_w, b_tok, b_slot, off, cnt, dim, topk, 16u, n0, c);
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
    if (n0 >= n_ff) return;
    bool has_m1 = cnt > 16u;
    uint nb = dim >> 8;

    uint is_up = sg >> 1;
    uint k_half = sg & 1u;
    device const block_q4_K *W = (is_up ? w_up_exps : w_gate_exps) + ulong(exp_id) * n_ff * nb;
    ushort2 c = m4_lane_at(lane);

    matmul2d<MCPO_M4_TILE, execution_simdgroup> op;
    auto L = op.get_left_input_cooperative_tensor<half, half, float>();
    auto R = op.get_right_input_cooperative_tensor<half, half, float>();
    auto D0 = op.get_destination_cooperative_tensor<decltype(L), decltype(R), float>();
    auto D1 = op.get_destination_cooperative_tensor<decltype(L), decltype(R), float>();
    #pragma unroll
    for (ushort e = 0u; e < 16u; ++e) { D0[e] = 0.0f; D1[e] = 0.0f; }

    uint r0 = c.y, r1 = r0 + 8u, r2 = r0 + 16u, r3 = r0 + 24u;
    bool ok0 = r0 < cnt, ok1 = r1 < cnt, ok2 = r2 < cnt, ok3 = r3 < cnt;
    ulong o0 = ok0 ? ulong(b_tok[off + r0]) * dim : 0ul;
    ulong o1 = ok1 ? ulong(b_tok[off + r1]) * dim : 0ul;
    ulong o2 = ok2 ? ulong(b_tok[off + r2]) * dim : 0ul;
    ulong o3 = ok3 ? ulong(b_tok[off + r3]) * dim : 0ul;

    for (uint b = k_half; b < nb; b += 2u) {
        for (uint jj = 0u; jj < 4u; ++jj) {
            half dl[4], ml[4], dh[4], mh[4];
            uchar4 b0[4], b1[4];
            #pragma unroll
            for (ushort j = 0u; j < 4u; ++j) {
                uint row = n0 + c.y + 8u * j;
                if (row < n_ff) {
                    device const block_q4_K &blk = W[ulong(row) * nb + b];
                    m4_k4_scale_min(2u * jj, blk.scales, dl[j], ml[j], blk.d, blk.dmin);
                    m4_k4_scale_min(2u * jj + 1u, blk.scales, dh[j], mh[j], blk.d, blk.dmin);
                    b0[j] = *(device const uchar4 *)(blk.qs + jj * 32u + c.x);
                    b1[j] = *(device const uchar4 *)(blk.qs + jj * 32u + 16u + c.x);
                } else {
                    dl[j] = 0.0h; ml[j] = 0.0h; dh[j] = 0.0h; mh[j] = 0.0h;
                    b0[j] = uchar4(0u); b1[j] = uchar4(0u);
                }
            }
            uint kb = b * 256u + jj * 64u + c.x;
            #pragma unroll
            for (ushort j = 0u; j < 4u; ++j) {
                half4 wv = fma(half4(b0[j] & 0x0Fu), half4(dl[j]), -half4(ml[j]));
                R[4u * j + 0u] = wv.x; R[4u * j + 1u] = wv.y; R[4u * j + 2u] = wv.z; R[4u * j + 3u] = wv.w;
            }
            m4_load_L_vec4(L, x, o0, ok0, o1, ok1, kb);
            op.run(L, R, D0);
            if (has_m1) { m4_load_L_vec4(L, x, o2, ok2, o3, ok3, kb); op.run(L, R, D1); }

            #pragma unroll
            for (ushort j = 0u; j < 4u; ++j) {
                half4 wv = fma(half4(b1[j] & 0x0Fu), half4(dl[j]), -half4(ml[j]));
                R[4u * j + 0u] = wv.x; R[4u * j + 1u] = wv.y; R[4u * j + 2u] = wv.z; R[4u * j + 3u] = wv.w;
            }
            m4_load_L_vec4(L, x, o0, ok0, o1, ok1, kb + 16u);
            op.run(L, R, D0);
            if (has_m1) { m4_load_L_vec4(L, x, o2, ok2, o3, ok3, kb + 16u); op.run(L, R, D1); }

            #pragma unroll
            for (ushort j = 0u; j < 4u; ++j) {
                half4 wv = fma(half4(b0[j] >> 4), half4(dh[j]), -half4(mh[j]));
                R[4u * j + 0u] = wv.x; R[4u * j + 1u] = wv.y; R[4u * j + 2u] = wv.z; R[4u * j + 3u] = wv.w;
            }
            m4_load_L_vec4(L, x, o0, ok0, o1, ok1, kb + 32u);
            op.run(L, R, D0);
            if (has_m1) { m4_load_L_vec4(L, x, o2, ok2, o3, ok3, kb + 32u); op.run(L, R, D1); }

            #pragma unroll
            for (ushort j = 0u; j < 4u; ++j) {
                half4 wv = fma(half4(b1[j] >> 4), half4(dh[j]), -half4(mh[j]));
                R[4u * j + 0u] = wv.x; R[4u * j + 1u] = wv.y; R[4u * j + 2u] = wv.z; R[4u * j + 3u] = wv.w;
            }
            m4_load_L_vec4(L, x, o0, ok0, o1, ok1, kb + 48u);
            op.run(L, R, D0);
            if (has_m1) { m4_load_L_vec4(L, x, o2, ok2, o3, ok3, kb + 48u); op.run(L, R, D1); }
        }
    }

    threadgroup float red[4][16][32];
    m4_reduce_moe_gu(D0, D1, red, b_tok, b_slot, moe_act, off, cnt, n_ff, topk, n0, sg, lane, c);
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
    uint n0 = (tg.x * 4u + sg) * 32u;
    if (n0 >= dim) return;
    bool has_m1 = cnt > 16u;
    uint nb = n_ff >> 8;

    device const block_q6_K *wd = w_dn_exps + ulong(exp_id) * dim * nb;
    ushort2 c = m4_lane_at(lane);

    matmul2d<MCPO_M4_TILE, execution_simdgroup> op;
    auto L = op.get_left_input_cooperative_tensor<half, half, float>();
    auto R = op.get_right_input_cooperative_tensor<half, half, float>();
    auto D0 = op.get_destination_cooperative_tensor<decltype(L), decltype(R), float>();
    auto D1 = op.get_destination_cooperative_tensor<decltype(L), decltype(R), float>();
    #pragma unroll
    for (ushort e = 0u; e < 16u; ++e) { D0[e] = 0.0f; D1[e] = 0.0f; }

    uint r0 = c.y, r1 = r0 + 8u, r2 = r0 + 16u, r3 = r0 + 24u;
    bool ok0 = r0 < cnt, ok1 = r1 < cnt, ok2 = r2 < cnt, ok3 = r3 < cnt;
    ulong o0 = ok0 ? (ulong(b_tok[off + r0]) * (topk + 1u) + b_slot[off + r0]) * n_ff : 0ul;
    ulong o1 = ok1 ? (ulong(b_tok[off + r1]) * (topk + 1u) + b_slot[off + r1]) * n_ff : 0ul;
    ulong o2 = ok2 ? (ulong(b_tok[off + r2]) * (topk + 1u) + b_slot[off + r2]) * n_ff : 0ul;
    ulong o3 = ok3 ? (ulong(b_tok[off + r3]) * (topk + 1u) + b_slot[off + r3]) * n_ff : 0ul;

    for (uint b = 0u; b < nb; ++b) {
        for (uint h = 0u; h < 2u; ++h) {
            for (uint half16 = 0u; half16 < 2u; ++half16) {
                uint off32 = half16 * 16u + c.x;
                uchar4 qa[4], qb[4], qhv[4];
                half4 ds[4];
                #pragma unroll
                for (ushort j = 0u; j < 4u; ++j) {
                    uint row = n0 + c.y + 8u * j;
                    if (row < dim) {
                        device const block_q6_K &blk = wd[ulong(row) * nb + b];
                        device const uchar *ql = blk.ql + h * 64u;
                        device const uchar *qh = blk.qh + h * 32u;
                        device const char *sc = blk.scales + h * 8u;
                        qa[j] = m4_load_u4_2b(ql + off32);
                        qb[j] = m4_load_u4_2b(ql + 32u + off32);
                        qhv[j] = m4_load_u4_2b(qh + off32);
                        half gd = blk.d;
                        ds[j] = half4(gd * half(sc[half16]),
                                      gd * half(sc[half16 + 2u]),
                                      gd * half(sc[half16 + 4u]),
                                      gd * half(sc[half16 + 6u]));
                    } else {
                        qa[j] = uchar4(0u); qb[j] = uchar4(0u); qhv[j] = uchar4(0u); ds[j] = half4(0.0h);
                    }
                }
                uint kb = b * 256u + h * 128u + off32;

                #pragma unroll
                for (ushort j = 0u; j < 4u; ++j) {
                    half4 wv = half4(int4((qa[j] & 0x0Fu) | ((qhv[j] & 3u) << 4)) - 32) * ds[j].x;
                    R[4u * j + 0u] = wv.x; R[4u * j + 1u] = wv.y; R[4u * j + 2u] = wv.z; R[4u * j + 3u] = wv.w;
                }
                m4_load_L_vec4(L, moe_act, o0, ok0, o1, ok1, kb);
                op.run(L, R, D0);
                if (has_m1) { m4_load_L_vec4(L, moe_act, o2, ok2, o3, ok3, kb); op.run(L, R, D1); }

                #pragma unroll
                for (ushort j = 0u; j < 4u; ++j) {
                    half4 wv = half4(int4((qb[j] & 0x0Fu) | (((qhv[j] >> 2) & 3u) << 4)) - 32) * ds[j].y;
                    R[4u * j + 0u] = wv.x; R[4u * j + 1u] = wv.y; R[4u * j + 2u] = wv.z; R[4u * j + 3u] = wv.w;
                }
                m4_load_L_vec4(L, moe_act, o0, ok0, o1, ok1, kb + 32u);
                op.run(L, R, D0);
                if (has_m1) { m4_load_L_vec4(L, moe_act, o2, ok2, o3, ok3, kb + 32u); op.run(L, R, D1); }

                #pragma unroll
                for (ushort j = 0u; j < 4u; ++j) {
                    half4 wv = half4(int4((qa[j] >> 4) | (((qhv[j] >> 4) & 3u) << 4)) - 32) * ds[j].z;
                    R[4u * j + 0u] = wv.x; R[4u * j + 1u] = wv.y; R[4u * j + 2u] = wv.z; R[4u * j + 3u] = wv.w;
                }
                m4_load_L_vec4(L, moe_act, o0, ok0, o1, ok1, kb + 64u);
                op.run(L, R, D0);
                if (has_m1) { m4_load_L_vec4(L, moe_act, o2, ok2, o3, ok3, kb + 64u); op.run(L, R, D1); }

                #pragma unroll
                for (ushort j = 0u; j < 4u; ++j) {
                    half4 wv = half4(int4((qb[j] >> 4) | (((qhv[j] >> 6) & 3u) << 4)) - 32) * ds[j].w;
                    R[4u * j + 0u] = wv.x; R[4u * j + 1u] = wv.y; R[4u * j + 2u] = wv.z; R[4u * j + 3u] = wv.w;
                }
                m4_load_L_vec4(L, moe_act, o0, ok0, o1, ok1, kb + 96u);
                op.run(L, R, D0);
                if (has_m1) { m4_load_L_vec4(L, moe_act, o2, ok2, o3, ok3, kb + 96u); op.run(L, R, D1); }
            }
        }
    }

    m4_store_moe_dn(D0, slot_out, top_w, b_tok, b_slot, off, cnt, dim, topk, 0u, n0, c);
    if (has_m1) m4_store_moe_dn(D1, slot_out, top_w, b_tok, b_slot, off, cnt, dim, topk, 16u, n0, c);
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
    uint n0 = (tg.x * 4u + sg) * 32u;
    if (n0 >= dim) return;
    bool has_m1 = cnt > 16u;
    uint nb = n_ff >> 8;

    device const block_q4_K *wd = w_dn_exps + ulong(exp_id) * dim * nb;
    ushort2 c = m4_lane_at(lane);

    matmul2d<MCPO_M4_TILE, execution_simdgroup> op;
    auto L = op.get_left_input_cooperative_tensor<half, half, float>();
    auto R = op.get_right_input_cooperative_tensor<half, half, float>();
    auto D0 = op.get_destination_cooperative_tensor<decltype(L), decltype(R), float>();
    auto D1 = op.get_destination_cooperative_tensor<decltype(L), decltype(R), float>();
    #pragma unroll
    for (ushort e = 0u; e < 16u; ++e) { D0[e] = 0.0f; D1[e] = 0.0f; }

    uint r0 = c.y, r1 = r0 + 8u, r2 = r0 + 16u, r3 = r0 + 24u;
    bool ok0 = r0 < cnt, ok1 = r1 < cnt, ok2 = r2 < cnt, ok3 = r3 < cnt;
    ulong o0 = ok0 ? (ulong(b_tok[off + r0]) * (topk + 1u) + b_slot[off + r0]) * n_ff : 0ul;
    ulong o1 = ok1 ? (ulong(b_tok[off + r1]) * (topk + 1u) + b_slot[off + r1]) * n_ff : 0ul;
    ulong o2 = ok2 ? (ulong(b_tok[off + r2]) * (topk + 1u) + b_slot[off + r2]) * n_ff : 0ul;
    ulong o3 = ok3 ? (ulong(b_tok[off + r3]) * (topk + 1u) + b_slot[off + r3]) * n_ff : 0ul;

    for (uint b = 0u; b < nb; ++b) {
        for (uint jj = 0u; jj < 4u; ++jj) {
            half dl[4], ml[4], dh[4], mh[4];
            uchar4 b0[4], b1[4];
            #pragma unroll
            for (ushort j = 0u; j < 4u; ++j) {
                uint row = n0 + c.y + 8u * j;
                if (row < dim) {
                    device const block_q4_K &blk = wd[ulong(row) * nb + b];
                    m4_k4_scale_min(2u * jj, blk.scales, dl[j], ml[j], blk.d, blk.dmin);
                    m4_k4_scale_min(2u * jj + 1u, blk.scales, dh[j], mh[j], blk.d, blk.dmin);
                    b0[j] = *(device const uchar4 *)(blk.qs + jj * 32u + c.x);
                    b1[j] = *(device const uchar4 *)(blk.qs + jj * 32u + 16u + c.x);
                } else {
                    dl[j] = 0.0h; ml[j] = 0.0h; dh[j] = 0.0h; mh[j] = 0.0h;
                    b0[j] = uchar4(0u); b1[j] = uchar4(0u);
                }
            }
            uint kb = b * 256u + jj * 64u + c.x;
            #pragma unroll
            for (ushort j = 0u; j < 4u; ++j) {
                half4 wv = fma(half4(b0[j] & 0x0Fu), half4(dl[j]), -half4(ml[j]));
                R[4u * j + 0u] = wv.x; R[4u * j + 1u] = wv.y; R[4u * j + 2u] = wv.z; R[4u * j + 3u] = wv.w;
            }
            m4_load_L_vec4(L, moe_act, o0, ok0, o1, ok1, kb);
            op.run(L, R, D0);
            if (has_m1) { m4_load_L_vec4(L, moe_act, o2, ok2, o3, ok3, kb); op.run(L, R, D1); }

            #pragma unroll
            for (ushort j = 0u; j < 4u; ++j) {
                half4 wv = fma(half4(b1[j] & 0x0Fu), half4(dl[j]), -half4(ml[j]));
                R[4u * j + 0u] = wv.x; R[4u * j + 1u] = wv.y; R[4u * j + 2u] = wv.z; R[4u * j + 3u] = wv.w;
            }
            m4_load_L_vec4(L, moe_act, o0, ok0, o1, ok1, kb + 16u);
            op.run(L, R, D0);
            if (has_m1) { m4_load_L_vec4(L, moe_act, o2, ok2, o3, ok3, kb + 16u); op.run(L, R, D1); }

            #pragma unroll
            for (ushort j = 0u; j < 4u; ++j) {
                half4 wv = fma(half4(b0[j] >> 4), half4(dh[j]), -half4(mh[j]));
                R[4u * j + 0u] = wv.x; R[4u * j + 1u] = wv.y; R[4u * j + 2u] = wv.z; R[4u * j + 3u] = wv.w;
            }
            m4_load_L_vec4(L, moe_act, o0, ok0, o1, ok1, kb + 32u);
            op.run(L, R, D0);
            if (has_m1) { m4_load_L_vec4(L, moe_act, o2, ok2, o3, ok3, kb + 32u); op.run(L, R, D1); }

            #pragma unroll
            for (ushort j = 0u; j < 4u; ++j) {
                half4 wv = fma(half4(b1[j] >> 4), half4(dh[j]), -half4(mh[j]));
                R[4u * j + 0u] = wv.x; R[4u * j + 1u] = wv.y; R[4u * j + 2u] = wv.z; R[4u * j + 3u] = wv.w;
            }
            m4_load_L_vec4(L, moe_act, o0, ok0, o1, ok1, kb + 48u);
            op.run(L, R, D0);
            if (has_m1) { m4_load_L_vec4(L, moe_act, o2, ok2, o3, ok3, kb + 48u); op.run(L, R, D1); }
        }
    }

    m4_store_moe_dn(D0, slot_out, top_w, b_tok, b_slot, off, cnt, dim, topk, 0u, n0, c);
    if (has_m1) m4_store_moe_dn(D1, slot_out, top_w, b_tok, b_slot, off, cnt, dim, topk, 16u, n0, c);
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
    if (n0 >= n_ff) return;
    bool has_m1 = cnt > 16u;
    uint nb = dim >> 5;

    uint is_up = sg >> 1;
    uint k_half = sg & 1u;
    device const block_q8_0 *W = (is_up ? w_up_exps : w_gate_exps) + ulong(exp_id) * n_ff * nb;
    ushort2 c = m4_lane_at(lane);

    matmul2d<MCPO_M4_TILE, execution_simdgroup> op;
    auto L = op.get_left_input_cooperative_tensor<half, half, float>();
    auto R = op.get_right_input_cooperative_tensor<half, half, float>();
    auto D0 = op.get_destination_cooperative_tensor<decltype(L), decltype(R), float>();
    auto D1 = op.get_destination_cooperative_tensor<decltype(L), decltype(R), float>();
    #pragma unroll
    for (ushort e = 0u; e < 16u; ++e) { D0[e] = 0.0f; D1[e] = 0.0f; }

    uint r0 = c.y, r1 = r0 + 8u, r2 = r0 + 16u, r3 = r0 + 24u;
    bool ok0 = r0 < cnt, ok1 = r1 < cnt, ok2 = r2 < cnt, ok3 = r3 < cnt;
    ulong o0 = ok0 ? ulong(b_tok[off + r0]) * dim : 0ul;
    ulong o1 = ok1 ? ulong(b_tok[off + r1]) * dim : 0ul;
    ulong o2 = ok2 ? ulong(b_tok[off + r2]) * dim : 0ul;
    ulong o3 = ok3 ? ulong(b_tok[off + r3]) * dim : 0ul;

    for (uint b = k_half; b < nb; b += 2u) {
        half4 w0[4], w1[4];
        #pragma unroll
        for (ushort j = 0u; j < 4u; ++j) {
            uint row = n0 + c.y + 8u * j;
            if (row < n_ff) {
                device const block_q8_0 &blk = W[ulong(row) * nb + b];
                half dv = blk.d;
                w0[j] = m4_load_c4_2b(blk.qs + c.x) * dv;
                w1[j] = m4_load_c4_2b(blk.qs + 16u + c.x) * dv;
            } else {
                w0[j] = half4(0.0h); w1[j] = half4(0.0h);
            }
        }
        uint kcol0 = b * 32u + c.x;
        #pragma unroll
        for (ushort j = 0u; j < 4u; ++j) {
            R[4u * j + 0u] = w0[j].x; R[4u * j + 1u] = w0[j].y; R[4u * j + 2u] = w0[j].z; R[4u * j + 3u] = w0[j].w;
        }
        m4_load_L_vec4(L, x, o0, ok0, o1, ok1, kcol0);
        op.run(L, R, D0);
        if (has_m1) { m4_load_L_vec4(L, x, o2, ok2, o3, ok3, kcol0); op.run(L, R, D1); }

        uint kcol1 = kcol0 + 16u;
        #pragma unroll
        for (ushort j = 0u; j < 4u; ++j) {
            R[4u * j + 0u] = w1[j].x; R[4u * j + 1u] = w1[j].y; R[4u * j + 2u] = w1[j].z; R[4u * j + 3u] = w1[j].w;
        }
        m4_load_L_vec4(L, x, o0, ok0, o1, ok1, kcol1);
        op.run(L, R, D0);
        if (has_m1) { m4_load_L_vec4(L, x, o2, ok2, o3, ok3, kcol1); op.run(L, R, D1); }
    }

    threadgroup float red[4][16][32];
    m4_reduce_moe_gu(D0, D1, red, b_tok, b_slot, moe_act, off, cnt, n_ff, topk, n0, sg, lane, c);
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
    uint n0 = (tg.x * 4u + sg) * 32u;
    if (n0 >= dim) return;
    bool has_m1 = cnt > 16u;
    uint nb = n_ff >> 5;

    device const block_q8_0 *wd = w_dn_exps + ulong(exp_id) * dim * nb;
    ushort2 c = m4_lane_at(lane);

    matmul2d<MCPO_M4_TILE, execution_simdgroup> op;
    auto L = op.get_left_input_cooperative_tensor<half, half, float>();
    auto R = op.get_right_input_cooperative_tensor<half, half, float>();
    auto D0 = op.get_destination_cooperative_tensor<decltype(L), decltype(R), float>();
    auto D1 = op.get_destination_cooperative_tensor<decltype(L), decltype(R), float>();
    #pragma unroll
    for (ushort e = 0u; e < 16u; ++e) { D0[e] = 0.0f; D1[e] = 0.0f; }

    uint r0 = c.y, r1 = r0 + 8u, r2 = r0 + 16u, r3 = r0 + 24u;
    bool ok0 = r0 < cnt, ok1 = r1 < cnt, ok2 = r2 < cnt, ok3 = r3 < cnt;
    ulong o0 = ok0 ? (ulong(b_tok[off + r0]) * (topk + 1u) + b_slot[off + r0]) * n_ff : 0ul;
    ulong o1 = ok1 ? (ulong(b_tok[off + r1]) * (topk + 1u) + b_slot[off + r1]) * n_ff : 0ul;
    ulong o2 = ok2 ? (ulong(b_tok[off + r2]) * (topk + 1u) + b_slot[off + r2]) * n_ff : 0ul;
    ulong o3 = ok3 ? (ulong(b_tok[off + r3]) * (topk + 1u) + b_slot[off + r3]) * n_ff : 0ul;

    for (uint b = 0u; b < nb; ++b) {
        half4 w0[4], w1[4];
        #pragma unroll
        for (ushort j = 0u; j < 4u; ++j) {
            uint row = n0 + c.y + 8u * j;
            if (row < dim) {
                device const block_q8_0 &blk = wd[ulong(row) * nb + b];
                half dv = blk.d;
                w0[j] = m4_load_c4_2b(blk.qs + c.x) * dv;
                w1[j] = m4_load_c4_2b(blk.qs + 16u + c.x) * dv;
            } else {
                w0[j] = half4(0.0h); w1[j] = half4(0.0h);
            }
        }
        uint kcol0 = b * 32u + c.x;
        #pragma unroll
        for (ushort j = 0u; j < 4u; ++j) {
            R[4u * j + 0u] = w0[j].x; R[4u * j + 1u] = w0[j].y; R[4u * j + 2u] = w0[j].z; R[4u * j + 3u] = w0[j].w;
        }
        m4_load_L_vec4(L, moe_act, o0, ok0, o1, ok1, kcol0);
        op.run(L, R, D0);
        if (has_m1) { m4_load_L_vec4(L, moe_act, o2, ok2, o3, ok3, kcol0); op.run(L, R, D1); }

        uint kcol1 = kcol0 + 16u;
        #pragma unroll
        for (ushort j = 0u; j < 4u; ++j) {
            R[4u * j + 0u] = w1[j].x; R[4u * j + 1u] = w1[j].y; R[4u * j + 2u] = w1[j].z; R[4u * j + 3u] = w1[j].w;
        }
        m4_load_L_vec4(L, moe_act, o0, ok0, o1, ok1, kcol1);
        op.run(L, R, D0);
        if (has_m1) { m4_load_L_vec4(L, moe_act, o2, ok2, o3, ok3, kcol1); op.run(L, R, D1); }
    }

    m4_store_moe_dn(D0, slot_out, top_w, b_tok, b_slot, off, cnt, dim, topk, 0u, n0, c);
    if (has_m1) m4_store_moe_dn(D1, slot_out, top_w, b_tok, b_slot, off, cnt, dim, topk, 16u, n0, c);
}

template <typename DT>
static inline void m4_reduce_shexp_gu(
    thread DT &D0, thread DT &D1, threadgroup float (&red)[4][16][32],
    device float *moe_act, uint m0, uint cnt, uint n_ff, uint topk, uint n0,
    ushort sg, ushort lane, ushort2 c)
{
    m4_tile_to_tg(D0, red[sg], c);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint cnt0 = min(cnt, 16u);
    uint col = n0 + lane;
    for (uint r = sg; r < cnt0; r += 4u) {
        if (col < n_ff) {
            float gv = red[0][r][lane] + red[1][r][lane];
            float uv = red[2][r][lane] + red[3][r][lane];
            moe_act[(ulong(m0 + r) * (topk + 1u) + topk) * n_ff + col] = m4_silu(gv) * uv;
        }
    }
    if (cnt > 16u) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        m4_tile_to_tg(D1, red[sg], c);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint cnt1 = cnt - 16u;
        for (uint r = sg; r < cnt1; r += 4u) {
            if (col < n_ff) {
                float gv = red[0][r][lane] + red[1][r][lane];
                float uv = red[2][r][lane] + red[3][r][lane];
                moe_act[(ulong(m0 + 16u + r) * (topk + 1u) + topk) * n_ff + col] = m4_silu(gv) * uv;
            }
        }
    }
}

template <typename DT>
static inline void m4_store_shexp_dn(
    thread DT &D, device float *slot_out, device const float *top_w,
    uint M, uint dim, uint topk, uint m_base, uint n0, ushort2 c)
{
    #pragma unroll
    for (ushort e = 0u; e < 16u; ++e) {
        uint r = m_base + c.y + ((e >> 2) & 1u) * 8u;
        uint col = n0 + c.x + (e >> 3) * 16u + (e & 3u);
        if (r < M && col < dim) {
            ulong slot_idx = ulong(r) * (topk + 1u) + topk;
            slot_out[slot_idx * dim + col] = D[e] * top_w[slot_idx];
        }
    }
}

kernel void mcpo_m4_pf_shexp_gu_q4a(
    constant uint *cfg [[buffer(0)]],
    device const uchar *w_gate [[buffer(1)]],
    device const uchar *w_up [[buffer(2)]],
    device const float *x [[buffer(3)]],
    device float *moe_act [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    uint M = cfg[0], n_ff = cfg[1], dim = cfg[2], topk = cfg[3];
    uint m0 = tg.y * 32u;
    uint n0 = tg.x * 32u;
    if (m0 >= M || n0 >= n_ff) return;
    uint cnt = min(32u, M - m0);
    bool has_m1 = cnt > 16u;
    uint ng = dim >> 6;
    uint n_pad = (n_ff + 31u) & ~31u;
    uint strip = tg.x;
    uint is_up = sg >> 1;
    uint k_half = sg & 1u;
    device const uchar *wb = is_up ? w_up : w_gate;
    device const ushort *q_all = (device const ushort *)wb;
    device const half2 *dm_all = (device const half2 *)(wb + ulong(n_pad) * (dim >> 1));
    ushort2 c = m4_lane_at(lane);
    uint ch = c.x >> 2;

    matmul2d<MCPO_M4_TILE, execution_simdgroup> op;
    auto L = op.get_left_input_cooperative_tensor<half, half, float>();
    auto R = op.get_right_input_cooperative_tensor<half, half, float>();
    auto D0 = op.get_destination_cooperative_tensor<decltype(L), decltype(R), float>();
    auto D1 = op.get_destination_cooperative_tensor<decltype(L), decltype(R), float>();
    #pragma unroll
    for (ushort e = 0u; e < 16u; ++e) { D0[e] = 0.0f; D1[e] = 0.0f; }

    uint r0 = m0 + c.y, r1 = r0 + 8u, r2 = r0 + 16u, r3 = r0 + 24u;
    bool ok0 = r0 < M, ok1 = r1 < M, ok2 = r2 < M, ok3 = r3 < M;
    ulong o0 = ulong(r0) * dim, o1 = ulong(r1) * dim, o2 = ulong(r2) * dim, o3 = ulong(r3) * dim;

    for (uint g = k_half; g < ng; g += 2u) {
        ulong gb = ulong(strip) * ng + g;
        device const ushort *qg = q_all + gb * 512u + ch;
        device const half2 *dmg = dm_all + gb * 32u;
        half sv[4], mv[4];
        ushort4 nb_w[4];
        #pragma unroll
        for (ushort j = 0u; j < 4u; ++j) {
            uint lr = c.y + 8u * j;
            half2 dmv = dmg[lr];
            sv[j] = dmv.x * 16.0h;
            mv[j] = fma(-16.0h, dmv.x, dmv.y);
            device const ushort *p = qg + lr * 16u;
            nb_w[j] = ushort4(p[0], p[4], p[8], p[12]);
        }
        #pragma unroll
        for (ushort qk = 0u; qk < 4u; ++qk) {
            uint kcol = g * 64u + qk * 16u + c.x;
            #pragma unroll
            for (ushort j = 0u; j < 4u; ++j) {
                half4 wv = m4_decode4(nb_w[j][qk], sv[j], mv[j]);
                R[4u * j + 0u] = wv.x; R[4u * j + 1u] = wv.y; R[4u * j + 2u] = wv.z; R[4u * j + 3u] = wv.w;
            }
            m4_load_L_vec4(L, x, o0, ok0, o1, ok1, kcol);
            op.run(L, R, D0);
            if (has_m1) {
                m4_load_L_vec4(L, x, o2, ok2, o3, ok3, kcol);
                op.run(L, R, D1);
            }
        }
    }

    threadgroup float red[4][16][32];
    m4_reduce_shexp_gu(D0, D1, red, moe_act, m0, cnt, n_ff, topk, n0, sg, lane, c);
}

kernel void mcpo_m4_pf_shexp_gu_q4_k(
    constant uint *cfg [[buffer(0)]],
    device const block_q4_K *w_gate [[buffer(1)]],
    device const block_q4_K *w_up [[buffer(2)]],
    device const float *x [[buffer(3)]],
    device float *moe_act [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    uint M = cfg[0], n_ff = cfg[1], dim = cfg[2], topk = cfg[3];
    uint m0 = tg.y * 32u;
    uint n0 = tg.x * 32u;
    if (m0 >= M || n0 >= n_ff) return;
    uint cnt = min(32u, M - m0);
    bool has_m1 = cnt > 16u;
    uint nb = dim >> 8;
    uint is_up = sg >> 1;
    uint k_half = sg & 1u;
    device const block_q4_K *W = is_up ? w_up : w_gate;
    ushort2 c = m4_lane_at(lane);

    matmul2d<MCPO_M4_TILE, execution_simdgroup> op;
    auto L = op.get_left_input_cooperative_tensor<half, half, float>();
    auto R = op.get_right_input_cooperative_tensor<half, half, float>();
    auto D0 = op.get_destination_cooperative_tensor<decltype(L), decltype(R), float>();
    auto D1 = op.get_destination_cooperative_tensor<decltype(L), decltype(R), float>();
    #pragma unroll
    for (ushort e = 0u; e < 16u; ++e) { D0[e] = 0.0f; D1[e] = 0.0f; }

    uint r0 = m0 + c.y, r1 = r0 + 8u, r2 = r0 + 16u, r3 = r0 + 24u;
    bool ok0 = r0 < M, ok1 = r1 < M, ok2 = r2 < M, ok3 = r3 < M;
    ulong o0 = ulong(r0) * dim, o1 = ulong(r1) * dim, o2 = ulong(r2) * dim, o3 = ulong(r3) * dim;

    for (uint b = k_half; b < nb; b += 2u) {
        for (uint jj = 0u; jj < 4u; ++jj) {
            half dl[4], ml[4], dh[4], mh[4];
            uchar4 b0[4], b1[4];
            #pragma unroll
            for (ushort j = 0u; j < 4u; ++j) {
                uint row = n0 + c.y + 8u * j;
                if (row < n_ff) {
                    device const block_q4_K &blk = W[ulong(row) * nb + b];
                    m4_k4_scale_min(2u * jj, blk.scales, dl[j], ml[j], blk.d, blk.dmin);
                    m4_k4_scale_min(2u * jj + 1u, blk.scales, dh[j], mh[j], blk.d, blk.dmin);
                    b0[j] = *(device const uchar4 *)(blk.qs + jj * 32u + c.x);
                    b1[j] = *(device const uchar4 *)(blk.qs + jj * 32u + 16u + c.x);
                } else {
                    dl[j] = 0.0h; ml[j] = 0.0h; dh[j] = 0.0h; mh[j] = 0.0h;
                    b0[j] = uchar4(0u); b1[j] = uchar4(0u);
                }
            }
            uint kb = b * 256u + jj * 64u + c.x;
            #pragma unroll
            for (ushort j = 0u; j < 4u; ++j) {
                half4 wv = fma(half4(b0[j] & 0x0Fu), half4(dl[j]), -half4(ml[j]));
                R[4u * j + 0u] = wv.x; R[4u * j + 1u] = wv.y; R[4u * j + 2u] = wv.z; R[4u * j + 3u] = wv.w;
            }
            m4_load_L_vec4(L, x, o0, ok0, o1, ok1, kb);
            op.run(L, R, D0);
            if (has_m1) { m4_load_L_vec4(L, x, o2, ok2, o3, ok3, kb); op.run(L, R, D1); }

            #pragma unroll
            for (ushort j = 0u; j < 4u; ++j) {
                half4 wv = fma(half4(b1[j] & 0x0Fu), half4(dl[j]), -half4(ml[j]));
                R[4u * j + 0u] = wv.x; R[4u * j + 1u] = wv.y; R[4u * j + 2u] = wv.z; R[4u * j + 3u] = wv.w;
            }
            m4_load_L_vec4(L, x, o0, ok0, o1, ok1, kb + 16u);
            op.run(L, R, D0);
            if (has_m1) { m4_load_L_vec4(L, x, o2, ok2, o3, ok3, kb + 16u); op.run(L, R, D1); }

            #pragma unroll
            for (ushort j = 0u; j < 4u; ++j) {
                half4 wv = fma(half4(b0[j] >> 4), half4(dh[j]), -half4(mh[j]));
                R[4u * j + 0u] = wv.x; R[4u * j + 1u] = wv.y; R[4u * j + 2u] = wv.z; R[4u * j + 3u] = wv.w;
            }
            m4_load_L_vec4(L, x, o0, ok0, o1, ok1, kb + 32u);
            op.run(L, R, D0);
            if (has_m1) { m4_load_L_vec4(L, x, o2, ok2, o3, ok3, kb + 32u); op.run(L, R, D1); }

            #pragma unroll
            for (ushort j = 0u; j < 4u; ++j) {
                half4 wv = fma(half4(b1[j] >> 4), half4(dh[j]), -half4(mh[j]));
                R[4u * j + 0u] = wv.x; R[4u * j + 1u] = wv.y; R[4u * j + 2u] = wv.z; R[4u * j + 3u] = wv.w;
            }
            m4_load_L_vec4(L, x, o0, ok0, o1, ok1, kb + 48u);
            op.run(L, R, D0);
            if (has_m1) { m4_load_L_vec4(L, x, o2, ok2, o3, ok3, kb + 48u); op.run(L, R, D1); }
        }
    }

    threadgroup float red[4][16][32];
    m4_reduce_shexp_gu(D0, D1, red, moe_act, m0, cnt, n_ff, topk, n0, sg, lane, c);
}

kernel void mcpo_m4_pf_shexp_gu_q8_0(
    constant uint *cfg [[buffer(0)]],
    device const block_q8_0 *w_gate [[buffer(1)]],
    device const block_q8_0 *w_up [[buffer(2)]],
    device const float *x [[buffer(3)]],
    device float *moe_act [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    uint M = cfg[0], n_ff = cfg[1], dim = cfg[2], topk = cfg[3];
    uint m0 = tg.y * 32u;
    uint n0 = tg.x * 32u;
    if (m0 >= M || n0 >= n_ff) return;
    uint cnt = min(32u, M - m0);
    bool has_m1 = cnt > 16u;
    uint nb = dim >> 5;
    uint is_up = sg >> 1;
    uint k_half = sg & 1u;
    device const block_q8_0 *W = is_up ? w_up : w_gate;
    ushort2 c = m4_lane_at(lane);

    matmul2d<MCPO_M4_TILE, execution_simdgroup> op;
    auto L = op.get_left_input_cooperative_tensor<half, half, float>();
    auto R = op.get_right_input_cooperative_tensor<half, half, float>();
    auto D0 = op.get_destination_cooperative_tensor<decltype(L), decltype(R), float>();
    auto D1 = op.get_destination_cooperative_tensor<decltype(L), decltype(R), float>();
    #pragma unroll
    for (ushort e = 0u; e < 16u; ++e) { D0[e] = 0.0f; D1[e] = 0.0f; }

    uint r0 = m0 + c.y, r1 = r0 + 8u, r2 = r0 + 16u, r3 = r0 + 24u;
    bool ok0 = r0 < M, ok1 = r1 < M, ok2 = r2 < M, ok3 = r3 < M;
    ulong o0 = ulong(r0) * dim, o1 = ulong(r1) * dim, o2 = ulong(r2) * dim, o3 = ulong(r3) * dim;

    for (uint b = k_half; b < nb; b += 2u) {
        half4 w0[4], w1[4];
        #pragma unroll
        for (ushort j = 0u; j < 4u; ++j) {
            uint row = n0 + c.y + 8u * j;
            if (row < n_ff) {
                device const block_q8_0 &blk = W[ulong(row) * nb + b];
                half dv = blk.d;
                w0[j] = m4_load_c4_2b(blk.qs + c.x) * dv;
                w1[j] = m4_load_c4_2b(blk.qs + 16u + c.x) * dv;
            } else {
                w0[j] = half4(0.0h); w1[j] = half4(0.0h);
            }
        }
        uint kcol0 = b * 32u + c.x;
        #pragma unroll
        for (ushort j = 0u; j < 4u; ++j) {
            R[4u * j + 0u] = w0[j].x; R[4u * j + 1u] = w0[j].y; R[4u * j + 2u] = w0[j].z; R[4u * j + 3u] = w0[j].w;
        }
        m4_load_L_vec4(L, x, o0, ok0, o1, ok1, kcol0);
        op.run(L, R, D0);
        if (has_m1) { m4_load_L_vec4(L, x, o2, ok2, o3, ok3, kcol0); op.run(L, R, D1); }

        uint kcol1 = kcol0 + 16u;
        #pragma unroll
        for (ushort j = 0u; j < 4u; ++j) {
            R[4u * j + 0u] = w1[j].x; R[4u * j + 1u] = w1[j].y; R[4u * j + 2u] = w1[j].z; R[4u * j + 3u] = w1[j].w;
        }
        m4_load_L_vec4(L, x, o0, ok0, o1, ok1, kcol1);
        op.run(L, R, D0);
        if (has_m1) { m4_load_L_vec4(L, x, o2, ok2, o3, ok3, kcol1); op.run(L, R, D1); }
    }

    threadgroup float red[4][16][32];
    m4_reduce_shexp_gu(D0, D1, red, moe_act, m0, cnt, n_ff, topk, n0, sg, lane, c);
}

kernel void mcpo_m4_pf_shexp_dn_q4a(
    constant uint *cfg [[buffer(0)]],
    device const uchar *w_dn [[buffer(1)]],
    device const float *moe_act [[buffer(2)]],
    device const float *top_w [[buffer(3)]],
    device float *slot_out [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    uint M = cfg[0], dim = cfg[1], n_ff = cfg[2], topk = cfg[3];
    uint m0 = tg.y * 32u;
    uint n0 = (tg.x * 4u + sg) * 32u;
    if (m0 >= M || n0 >= dim) return;
    bool has_m1 = (m0 + 16u) < M;
    uint ng = n_ff >> 6;
    uint n_pad = (dim + 31u) & ~31u;
    uint strip = n0 >> 5;
    device const ushort *q_all = (device const ushort *)w_dn;
    device const half2 *dm_all = (device const half2 *)(w_dn + ulong(n_pad) * (n_ff >> 1));
    ushort2 c = m4_lane_at(lane);
    uint ch = c.x >> 2;

    matmul2d<MCPO_M4_TILE, execution_simdgroup> op;
    auto L = op.get_left_input_cooperative_tensor<half, half, float>();
    auto R = op.get_right_input_cooperative_tensor<half, half, float>();
    auto D0 = op.get_destination_cooperative_tensor<decltype(L), decltype(R), float>();
    auto D1 = op.get_destination_cooperative_tensor<decltype(L), decltype(R), float>();
    #pragma unroll
    for (ushort e = 0u; e < 16u; ++e) { D0[e] = 0.0f; D1[e] = 0.0f; }

    uint r0 = m0 + c.y, r1 = r0 + 8u, r2 = r0 + 16u, r3 = r0 + 24u;
    bool ok0 = r0 < M, ok1 = r1 < M, ok2 = r2 < M, ok3 = r3 < M;
    ulong o0 = ok0 ? (ulong(r0) * (topk + 1u) + topk) * n_ff : 0ul;
    ulong o1 = ok1 ? (ulong(r1) * (topk + 1u) + topk) * n_ff : 0ul;
    ulong o2 = ok2 ? (ulong(r2) * (topk + 1u) + topk) * n_ff : 0ul;
    ulong o3 = ok3 ? (ulong(r3) * (topk + 1u) + topk) * n_ff : 0ul;

    for (uint g = 0u; g < ng; ++g) {
        ulong gb = ulong(strip) * ng + g;
        device const ushort *qg = q_all + gb * 512u + ch;
        device const half2 *dmg = dm_all + gb * 32u;
        half sv[4], mv[4];
        ushort4 nb_w[4];
        #pragma unroll
        for (ushort j = 0u; j < 4u; ++j) {
            uint lr = c.y + 8u * j;
            half2 dmv = dmg[lr];
            sv[j] = dmv.x * 16.0h; mv[j] = fma(-16.0h, dmv.x, dmv.y);
            device const ushort *p = qg + lr * 16u;
            nb_w[j] = ushort4(p[0], p[4], p[8], p[12]);
        }
        #pragma unroll
        for (ushort qk = 0u; qk < 4u; ++qk) {
            uint kcol = g * 64u + qk * 16u + c.x;
            #pragma unroll
            for (ushort j = 0u; j < 4u; ++j) {
                half4 wv = m4_decode4(nb_w[j][qk], sv[j], mv[j]);
                R[4u * j + 0u] = wv.x; R[4u * j + 1u] = wv.y; R[4u * j + 2u] = wv.z; R[4u * j + 3u] = wv.w;
            }
            m4_load_L_vec4(L, moe_act, o0, ok0, o1, ok1, kcol);
            op.run(L, R, D0);
            if (has_m1) {
                m4_load_L_vec4(L, moe_act, o2, ok2, o3, ok3, kcol);
                op.run(L, R, D1);
            }
        }
    }

    m4_store_shexp_dn(D0, slot_out, top_w, M, dim, topk, m0, n0, c);
    if (has_m1) m4_store_shexp_dn(D1, slot_out, top_w, M, dim, topk, m0 + 16u, n0, c);
}

kernel void mcpo_m4_pf_shexp_dn_q6_k(
    constant uint *cfg [[buffer(0)]],
    device const block_q6_K *w_dn [[buffer(1)]],
    device const float *moe_act [[buffer(2)]],
    device const float *top_w [[buffer(3)]],
    device float *slot_out [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    uint M = cfg[0], dim = cfg[1], n_ff = cfg[2], topk = cfg[3];
    uint m0 = tg.y * 32u;
    uint n0 = (tg.x * 4u + sg) * 32u;
    if (m0 >= M || n0 >= dim) return;
    bool has_m1 = (m0 + 16u) < M;
    uint nb = n_ff >> 8;
    ushort2 c = m4_lane_at(lane);

    matmul2d<MCPO_M4_TILE, execution_simdgroup> op;
    auto L = op.get_left_input_cooperative_tensor<half, half, float>();
    auto R = op.get_right_input_cooperative_tensor<half, half, float>();
    auto D0 = op.get_destination_cooperative_tensor<decltype(L), decltype(R), float>();
    auto D1 = op.get_destination_cooperative_tensor<decltype(L), decltype(R), float>();
    #pragma unroll
    for (ushort e = 0u; e < 16u; ++e) { D0[e] = 0.0f; D1[e] = 0.0f; }

    uint r0 = m0 + c.y, r1 = r0 + 8u, r2 = r0 + 16u, r3 = r0 + 24u;
    bool ok0 = r0 < M, ok1 = r1 < M, ok2 = r2 < M, ok3 = r3 < M;
    ulong o0 = ok0 ? (ulong(r0) * (topk + 1u) + topk) * n_ff : 0ul;
    ulong o1 = ok1 ? (ulong(r1) * (topk + 1u) + topk) * n_ff : 0ul;
    ulong o2 = ok2 ? (ulong(r2) * (topk + 1u) + topk) * n_ff : 0ul;
    ulong o3 = ok3 ? (ulong(r3) * (topk + 1u) + topk) * n_ff : 0ul;

    for (uint b = 0u; b < nb; ++b) {
        for (uint h = 0u; h < 2u; ++h) {
            for (uint half16 = 0u; half16 < 2u; ++half16) {
                uint off32 = half16 * 16u + c.x;
                uchar4 qa[4], qb[4], qhv[4];
                half4 ds[4];
                #pragma unroll
                for (ushort j = 0u; j < 4u; ++j) {
                    uint row = n0 + c.y + 8u * j;
                    if (row < dim) {
                        device const block_q6_K &blk = w_dn[ulong(row) * nb + b];
                        device const uchar *ql = blk.ql + h * 64u;
                        device const uchar *qh = blk.qh + h * 32u;
                        device const char *sc = blk.scales + h * 8u;
                        qa[j] = m4_load_u4_2b(ql + off32);
                        qb[j] = m4_load_u4_2b(ql + 32u + off32);
                        qhv[j] = m4_load_u4_2b(qh + off32);
                        half gd = blk.d;
                        ds[j] = half4(gd * half(sc[half16]),
                                      gd * half(sc[half16 + 2u]),
                                      gd * half(sc[half16 + 4u]),
                                      gd * half(sc[half16 + 6u]));
                    } else {
                        qa[j] = uchar4(0u); qb[j] = uchar4(0u); qhv[j] = uchar4(0u); ds[j] = half4(0.0h);
                    }
                }
                uint kb = b * 256u + h * 128u + off32;

                #pragma unroll
                for (ushort j = 0u; j < 4u; ++j) {
                    half4 wv = half4(int4((qa[j] & 0x0Fu) | ((qhv[j] & 3u) << 4)) - 32) * ds[j].x;
                    R[4u * j + 0u] = wv.x; R[4u * j + 1u] = wv.y; R[4u * j + 2u] = wv.z; R[4u * j + 3u] = wv.w;
                }
                m4_load_L_vec4(L, moe_act, o0, ok0, o1, ok1, kb);
                op.run(L, R, D0);
                if (has_m1) { m4_load_L_vec4(L, moe_act, o2, ok2, o3, ok3, kb); op.run(L, R, D1); }

                #pragma unroll
                for (ushort j = 0u; j < 4u; ++j) {
                    half4 wv = half4(int4((qb[j] & 0x0Fu) | (((qhv[j] >> 2) & 3u) << 4)) - 32) * ds[j].y;
                    R[4u * j + 0u] = wv.x; R[4u * j + 1u] = wv.y; R[4u * j + 2u] = wv.z; R[4u * j + 3u] = wv.w;
                }
                m4_load_L_vec4(L, moe_act, o0, ok0, o1, ok1, kb + 32u);
                op.run(L, R, D0);
                if (has_m1) { m4_load_L_vec4(L, moe_act, o2, ok2, o3, ok3, kb + 32u); op.run(L, R, D1); }

                #pragma unroll
                for (ushort j = 0u; j < 4u; ++j) {
                    half4 wv = half4(int4((qa[j] >> 4) | (((qhv[j] >> 4) & 3u) << 4)) - 32) * ds[j].z;
                    R[4u * j + 0u] = wv.x; R[4u * j + 1u] = wv.y; R[4u * j + 2u] = wv.z; R[4u * j + 3u] = wv.w;
                }
                m4_load_L_vec4(L, moe_act, o0, ok0, o1, ok1, kb + 64u);
                op.run(L, R, D0);
                if (has_m1) { m4_load_L_vec4(L, moe_act, o2, ok2, o3, ok3, kb + 64u); op.run(L, R, D1); }

                #pragma unroll
                for (ushort j = 0u; j < 4u; ++j) {
                    half4 wv = half4(int4((qb[j] >> 4) | (((qhv[j] >> 6) & 3u) << 4)) - 32) * ds[j].w;
                    R[4u * j + 0u] = wv.x; R[4u * j + 1u] = wv.y; R[4u * j + 2u] = wv.z; R[4u * j + 3u] = wv.w;
                }
                m4_load_L_vec4(L, moe_act, o0, ok0, o1, ok1, kb + 96u);
                op.run(L, R, D0);
                if (has_m1) { m4_load_L_vec4(L, moe_act, o2, ok2, o3, ok3, kb + 96u); op.run(L, R, D1); }
            }
        }
    }

    m4_store_shexp_dn(D0, slot_out, top_w, M, dim, topk, m0, n0, c);
    if (has_m1) m4_store_shexp_dn(D1, slot_out, top_w, M, dim, topk, m0 + 16u, n0, c);
}

kernel void mcpo_m4_pf_shexp_dn_q4_k(
    constant uint *cfg [[buffer(0)]],
    device const block_q4_K *w_dn [[buffer(1)]],
    device const float *moe_act [[buffer(2)]],
    device const float *top_w [[buffer(3)]],
    device float *slot_out [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    uint M = cfg[0], dim = cfg[1], n_ff = cfg[2], topk = cfg[3];
    uint m0 = tg.y * 32u;
    uint n0 = (tg.x * 4u + sg) * 32u;
    if (m0 >= M || n0 >= dim) return;
    bool has_m1 = (m0 + 16u) < M;
    uint nb = n_ff >> 8;
    ushort2 c = m4_lane_at(lane);

    matmul2d<MCPO_M4_TILE, execution_simdgroup> op;
    auto L = op.get_left_input_cooperative_tensor<half, half, float>();
    auto R = op.get_right_input_cooperative_tensor<half, half, float>();
    auto D0 = op.get_destination_cooperative_tensor<decltype(L), decltype(R), float>();
    auto D1 = op.get_destination_cooperative_tensor<decltype(L), decltype(R), float>();
    #pragma unroll
    for (ushort e = 0u; e < 16u; ++e) { D0[e] = 0.0f; D1[e] = 0.0f; }

    uint r0 = m0 + c.y, r1 = r0 + 8u, r2 = r0 + 16u, r3 = r0 + 24u;
    bool ok0 = r0 < M, ok1 = r1 < M, ok2 = r2 < M, ok3 = r3 < M;
    ulong o0 = ok0 ? (ulong(r0) * (topk + 1u) + topk) * n_ff : 0ul;
    ulong o1 = ok1 ? (ulong(r1) * (topk + 1u) + topk) * n_ff : 0ul;
    ulong o2 = ok2 ? (ulong(r2) * (topk + 1u) + topk) * n_ff : 0ul;
    ulong o3 = ok3 ? (ulong(r3) * (topk + 1u) + topk) * n_ff : 0ul;

    for (uint b = 0u; b < nb; ++b) {
        for (uint jj = 0u; jj < 4u; ++jj) {
            half dl[4], ml[4], dh[4], mh[4];
            uchar4 b0[4], b1[4];
            #pragma unroll
            for (ushort j = 0u; j < 4u; ++j) {
                uint row = n0 + c.y + 8u * j;
                if (row < dim) {
                    device const block_q4_K &blk = w_dn[ulong(row) * nb + b];
                    m4_k4_scale_min(2u * jj, blk.scales, dl[j], ml[j], blk.d, blk.dmin);
                    m4_k4_scale_min(2u * jj + 1u, blk.scales, dh[j], mh[j], blk.d, blk.dmin);
                    b0[j] = *(device const uchar4 *)(blk.qs + jj * 32u + c.x);
                    b1[j] = *(device const uchar4 *)(blk.qs + jj * 32u + 16u + c.x);
                } else {
                    dl[j] = 0.0h; ml[j] = 0.0h; dh[j] = 0.0h; mh[j] = 0.0h;
                    b0[j] = uchar4(0u); b1[j] = uchar4(0u);
                }
            }
            uint kb = b * 256u + jj * 64u + c.x;
            #pragma unroll
            for (ushort j = 0u; j < 4u; ++j) {
                half4 wv = fma(half4(b0[j] & 0x0Fu), half4(dl[j]), -half4(ml[j]));
                R[4u * j + 0u] = wv.x; R[4u * j + 1u] = wv.y; R[4u * j + 2u] = wv.z; R[4u * j + 3u] = wv.w;
            }
            m4_load_L_vec4(L, moe_act, o0, ok0, o1, ok1, kb);
            op.run(L, R, D0);
            if (has_m1) { m4_load_L_vec4(L, moe_act, o2, ok2, o3, ok3, kb); op.run(L, R, D1); }

            #pragma unroll
            for (ushort j = 0u; j < 4u; ++j) {
                half4 wv = fma(half4(b1[j] & 0x0Fu), half4(dl[j]), -half4(ml[j]));
                R[4u * j + 0u] = wv.x; R[4u * j + 1u] = wv.y; R[4u * j + 2u] = wv.z; R[4u * j + 3u] = wv.w;
            }
            m4_load_L_vec4(L, moe_act, o0, ok0, o1, ok1, kb + 16u);
            op.run(L, R, D0);
            if (has_m1) { m4_load_L_vec4(L, moe_act, o2, ok2, o3, ok3, kb + 16u); op.run(L, R, D1); }

            #pragma unroll
            for (ushort j = 0u; j < 4u; ++j) {
                half4 wv = fma(half4(b0[j] >> 4), half4(dh[j]), -half4(mh[j]));
                R[4u * j + 0u] = wv.x; R[4u * j + 1u] = wv.y; R[4u * j + 2u] = wv.z; R[4u * j + 3u] = wv.w;
            }
            m4_load_L_vec4(L, moe_act, o0, ok0, o1, ok1, kb + 32u);
            op.run(L, R, D0);
            if (has_m1) { m4_load_L_vec4(L, moe_act, o2, ok2, o3, ok3, kb + 32u); op.run(L, R, D1); }

            #pragma unroll
            for (ushort j = 0u; j < 4u; ++j) {
                half4 wv = fma(half4(b1[j] >> 4), half4(dh[j]), -half4(mh[j]));
                R[4u * j + 0u] = wv.x; R[4u * j + 1u] = wv.y; R[4u * j + 2u] = wv.z; R[4u * j + 3u] = wv.w;
            }
            m4_load_L_vec4(L, moe_act, o0, ok0, o1, ok1, kb + 48u);
            op.run(L, R, D0);
            if (has_m1) { m4_load_L_vec4(L, moe_act, o2, ok2, o3, ok3, kb + 48u); op.run(L, R, D1); }
        }
    }

    m4_store_shexp_dn(D0, slot_out, top_w, M, dim, topk, m0, n0, c);
    if (has_m1) m4_store_shexp_dn(D1, slot_out, top_w, M, dim, topk, m0 + 16u, n0, c);
}

kernel void mcpo_m4_pf_shexp_dn_q8_0(
    constant uint *cfg [[buffer(0)]],
    device const block_q8_0 *w_dn [[buffer(1)]],
    device const float *moe_act [[buffer(2)]],
    device const float *top_w [[buffer(3)]],
    device float *slot_out [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    uint M = cfg[0], dim = cfg[1], n_ff = cfg[2], topk = cfg[3];
    uint m0 = tg.y * 32u;
    uint n0 = (tg.x * 4u + sg) * 32u;
    if (m0 >= M || n0 >= dim) return;
    bool has_m1 = (m0 + 16u) < M;
    uint nb = n_ff >> 5;
    ushort2 c = m4_lane_at(lane);

    matmul2d<MCPO_M4_TILE, execution_simdgroup> op;
    auto L = op.get_left_input_cooperative_tensor<half, half, float>();
    auto R = op.get_right_input_cooperative_tensor<half, half, float>();
    auto D0 = op.get_destination_cooperative_tensor<decltype(L), decltype(R), float>();
    auto D1 = op.get_destination_cooperative_tensor<decltype(L), decltype(R), float>();
    #pragma unroll
    for (ushort e = 0u; e < 16u; ++e) { D0[e] = 0.0f; D1[e] = 0.0f; }

    uint r0 = m0 + c.y, r1 = r0 + 8u, r2 = r0 + 16u, r3 = r0 + 24u;
    bool ok0 = r0 < M, ok1 = r1 < M, ok2 = r2 < M, ok3 = r3 < M;
    ulong o0 = ok0 ? (ulong(r0) * (topk + 1u) + topk) * n_ff : 0ul;
    ulong o1 = ok1 ? (ulong(r1) * (topk + 1u) + topk) * n_ff : 0ul;
    ulong o2 = ok2 ? (ulong(r2) * (topk + 1u) + topk) * n_ff : 0ul;
    ulong o3 = ok3 ? (ulong(r3) * (topk + 1u) + topk) * n_ff : 0ul;

    for (uint b = 0u; b < nb; ++b) {
        half4 w0[4], w1[4];
        #pragma unroll
        for (ushort j = 0u; j < 4u; ++j) {
            uint row = n0 + c.y + 8u * j;
            if (row < dim) {
                device const block_q8_0 &blk = w_dn[ulong(row) * nb + b];
                half dv = blk.d;
                w0[j] = m4_load_c4_2b(blk.qs + c.x) * dv;
                w1[j] = m4_load_c4_2b(blk.qs + 16u + c.x) * dv;
            } else {
                w0[j] = half4(0.0h); w1[j] = half4(0.0h);
            }
        }
        uint kcol0 = b * 32u + c.x;
        #pragma unroll
        for (ushort j = 0u; j < 4u; ++j) {
            R[4u * j + 0u] = w0[j].x; R[4u * j + 1u] = w0[j].y; R[4u * j + 2u] = w0[j].z; R[4u * j + 3u] = w0[j].w;
        }
        m4_load_L_vec4(L, moe_act, o0, ok0, o1, ok1, kcol0);
        op.run(L, R, D0);
        if (has_m1) { m4_load_L_vec4(L, moe_act, o2, ok2, o3, ok3, kcol0); op.run(L, R, D1); }

        uint kcol1 = kcol0 + 16u;
        #pragma unroll
        for (ushort j = 0u; j < 4u; ++j) {
            R[4u * j + 0u] = w1[j].x; R[4u * j + 1u] = w1[j].y; R[4u * j + 2u] = w1[j].z; R[4u * j + 3u] = w1[j].w;
        }
        m4_load_L_vec4(L, moe_act, o0, ok0, o1, ok1, kcol1);
        op.run(L, R, D0);
        if (has_m1) { m4_load_L_vec4(L, moe_act, o2, ok2, o3, ok3, kcol1); op.run(L, R, D1); }
    }

    m4_store_shexp_dn(D0, slot_out, top_w, M, dim, topk, m0, n0, c);
    if (has_m1) m4_store_shexp_dn(D1, slot_out, top_w, M, dim, topk, m0 + 16u, n0, c);
}

kernel void mcpo_m4_moe_gu_dedup_q4a(
    constant uint *cfg [[buffer(0)]],
    device const uchar *w_gate_exps [[buffer(1)]],
    device const uchar *w_up_exps [[buffer(2)]],
    device const uchar *w_gate_sh [[buffer(3)]],
    device const uchar *w_up_sh [[buffer(4)]],
    device const float *x [[buffer(5)]],
    device const int *u_exp [[buffer(6)]],
    device const uint *u_mask [[buffer(7)]],
    device const uint *u_slot [[buffer(8)]],
    device float *moe_act [[buffer(9)]],
    uint2 tg [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    uint n_ff = cfg[0], dim = cfg[1], topk = cfg[2];
    uint ng = dim >> 6;
    uint n_pad = (n_ff + 31u) & ~31u;
    ulong exp_bytes = ulong(n_pad) * (dim >> 1) + ulong(n_pad) * ng * 4u;
    uint u = tg.y;
    int e = u_exp[u];
    uint mask = u_mask[u];
    uint toks[8];
    uint cnt = 0u;
    uint mm = mask;
    while (mm) { toks[cnt++] = ctz(mm); mm &= mm - 1u; }
    if (cnt == 0u) return;

    threadgroup float red[4][8][32];

    if (cnt == 1u) {
        uint tok = toks[0];
        uint sl = u_slot[u * 8u + tok];
        uint nb16 = dim >> 4;
        device const uchar *wg = (e >= 0) ? (w_gate_exps + ulong(e) * exp_bytes) : w_gate_sh;
        device const uchar *wu = (e >= 0) ? (w_up_exps + ulong(e) * exp_bytes) : w_up_sh;
        device const uint2 *wgq_all = (device const uint2 *)wg;
        device const half2 *wgd_all = (device const half2 *)(wg + ulong(n_pad) * (dim >> 1));
        device const uint2 *wuq_all = (device const uint2 *)wu;
        device const half2 *wud_all = (device const half2 *)(wu + ulong(n_pad) * (dim >> 1));
        device const float4 *x4 = (device const float4 *)(x + ulong(tok) * dim);
        const float4 sc = float4(1.0f, 1.0f / 16.0f, 1.0f / 256.0f, 1.0f / 4096.0f);
        ulong out_base = (ulong(tok) * (topk + 1u) + sl) * n_ff;
        uint strip = tg.x;
        uint r_sg = strip * 32u + sg * 8u;
        device const uint2 *wgq_s = wgq_all + ulong(strip) * ng * 128u;
        device const half2 *wgd_s = wgd_all + ulong(strip) * ng * 32u;
        device const uint2 *wuq_s = wuq_all + ulong(strip) * ng * 128u;
        device const half2 *wud_s = wud_all + ulong(strip) * ng * 32u;
        for (uint p = 0u; p < 4u; ++p) {
            uint r0 = r_sg + p * 2u;
            if (r0 >= n_ff) break;
            bool ok1 = (r0 + 1u) < n_ff;
            uint lr = r0 & 31u;
            device const uint2 *qg = wgq_s + lr * 4u;
            device const half2 *dg = wgd_s + lr;
            device const uint2 *qu = wuq_s + lr * 4u;
            device const half2 *du = wud_s + lr;
            float g0 = 0.0f, g1 = 0.0f, u0 = 0.0f, u1 = 0.0f;
            for (uint b = lane; b < nb16; b += 32u) {
                uint xi4 = b << 2;
                float4 v0 = x4[xi4], v1 = x4[xi4 + 1u], v2 = x4[xi4 + 2u], v3 = x4[xi4 + 3u];
                float xsum = ((v0.x + v0.y) + (v0.z + v0.w)) + ((v1.x + v1.y) + (v1.z + v1.w))
                           + ((v2.x + v2.y) + (v2.z + v2.w)) + ((v3.x + v3.y) + (v3.z + v3.w));
                v0 *= sc; v1 *= sc; v2 *= sc; v3 *= sc;
                uint g = b >> 2, sub = b & 3u;
                ulong qo = ulong(g) * 128u + sub;
                ulong doff = ulong(g) * 32u;
                half4 gd01 = *(device const half4 *)(dg + doff);
                half4 ud01 = *(device const half4 *)(du + doff);
                g0 += m4_q4a_dot16_ns(qg[qo], v0, v1, v2, v3, xsum, gd01.xy);
                g1 += m4_q4a_dot16_ns(qg[qo + 4u], v0, v1, v2, v3, xsum, gd01.zw);
                u0 += m4_q4a_dot16_ns(qu[qo], v0, v1, v2, v3, xsum, ud01.xy);
                u1 += m4_q4a_dot16_ns(qu[qo + 4u], v0, v1, v2, v3, xsum, ud01.zw);
            }
            g0 = simd_sum(g0); g1 = simd_sum(g1); u0 = simd_sum(u0); u1 = simd_sum(u1);
            if (lane == 0u) {
                moe_act[out_base + r0] = m4_silu(g0) * u0;
                if (ok1) moe_act[out_base + r0 + 1u] = m4_silu(g1) * u1;
            }
        }
        return;
    }

    uint n0 = tg.x * 32u;
    if (n0 >= n_ff) return;
    uint strip = tg.x;
    uint is_up = sg >> 1;
    uint k_half = sg & 1u;
    device const uchar *wb = is_up
        ? ((e >= 0) ? (w_up_exps + ulong(e) * exp_bytes) : w_up_sh)
        : ((e >= 0) ? (w_gate_exps + ulong(e) * exp_bytes) : w_gate_sh);
    device const ushort *q_all = (device const ushort *)wb;
    device const half2 *dm_all = (device const half2 *)(wb + ulong(n_pad) * (dim >> 1));
    ushort2 c = m4_lane_at(lane);
    uint ch = c.x >> 2;

    matmul2d<MCPO_M4_TILE, execution_simdgroup> op;
    auto L = op.get_left_input_cooperative_tensor<half, half, float>();
    auto R = op.get_right_input_cooperative_tensor<half, half, float>();
    auto D = op.get_destination_cooperative_tensor<decltype(L), decltype(R), float>();
    #pragma unroll
    for (ushort i = 0u; i < 16u; ++i) D[i] = 0.0f;

    bool ok0 = c.y < cnt;
    ulong o0 = ok0 ? ulong(toks[c.y]) * dim : 0ul;
    L[4] = 0.0h; L[5] = 0.0h; L[6] = 0.0h; L[7] = 0.0h;

    for (uint g = k_half; g < ng; g += 2u) {
        ulong gb = ulong(strip) * ng + g;
        device const ushort *qg = q_all + gb * 512u + ch;
        device const half2 *dmg = dm_all + gb * 32u;
        half sv[4], mv[4];
        ushort4 nb_w[4];
        #pragma unroll
        for (ushort j = 0u; j < 4u; ++j) {
            uint lr = c.y + 8u * j;
            half2 dmv = dmg[lr];
            sv[j] = dmv.x * 16.0h;
            mv[j] = fma(-16.0h, dmv.x, dmv.y);
            device const ushort *p = qg + lr * 16u;
            nb_w[j] = ushort4(p[0], p[4], p[8], p[12]);
        }
        #pragma unroll
        for (ushort qk = 0u; qk < 4u; ++qk) {
            uint kcol = g * 64u + qk * 16u + c.x;
            half4 a0 = ok0 ? half4(*(device const float4 *)(x + o0 + kcol)) : half4(0.0h);
            L[0] = a0.x; L[1] = a0.y; L[2] = a0.z; L[3] = a0.w;
            #pragma unroll
            for (ushort j = 0u; j < 4u; ++j) {
                half4 wv = m4_decode4(nb_w[j][qk], sv[j], mv[j]);
                R[4u * j + 0u] = wv.x; R[4u * j + 1u] = wv.y; R[4u * j + 2u] = wv.z; R[4u * j + 3u] = wv.w;
            }
            op.run(L, R, D);
        }
    }

    red[sg][c.y][c.x + 0u] = D[0]; red[sg][c.y][c.x + 1u] = D[1];
    red[sg][c.y][c.x + 2u] = D[2]; red[sg][c.y][c.x + 3u] = D[3];
    red[sg][c.y][c.x + 16u] = D[8]; red[sg][c.y][c.x + 17u] = D[9];
    red[sg][c.y][c.x + 18u] = D[10]; red[sg][c.y][c.x + 19u] = D[11];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint col = n0 + lane;
    if (col < n_ff) {
        for (uint r = sg; r < cnt; r += 4u) {
            float gv = red[0][r][lane] + red[1][r][lane];
            float uv = red[2][r][lane] + red[3][r][lane];
            uint tok = toks[r];
            uint sl = u_slot[u * 8u + tok];
            moe_act[(ulong(tok) * (topk + 1u) + sl) * n_ff + col] = m4_silu(gv) * uv;
        }
    }
}

kernel void mcpo_m4_moe_dn_dedup_q4a(
    constant uint *cfg [[buffer(0)]],
    device const uchar *w_dn_exps [[buffer(1)]],
    device const uchar *w_dn_sh [[buffer(2)]],
    device const float *moe_act [[buffer(3)]],
    device const int *u_exp [[buffer(4)]],
    device const uint *u_mask [[buffer(5)]],
    device const uint *u_slot [[buffer(6)]],
    device const float *top_w [[buffer(7)]],
    device float *slot_out [[buffer(8)]],
    uint2 tg [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    uint dim = cfg[0], n_ff = cfg[1], topk = cfg[2];
    uint ng = n_ff >> 6;
    uint n_pad = (dim + 31u) & ~31u;
    ulong exp_bytes = ulong(n_pad) * (n_ff >> 1) + ulong(n_pad) * ng * 4u;
    uint u = tg.y;
    int e = u_exp[u];
    uint mask = u_mask[u];
    uint toks[8], slots[8];
    uint cnt = 0u;
    uint mm = mask;
    while (mm) {
        uint tk = ctz(mm);
        toks[cnt] = tk;
        slots[cnt] = u_slot[u * 8u + tk];
        cnt++;
        mm &= mm - 1u;
    }
    if (cnt == 0u) return;

    device const uchar *wb = (e >= 0) ? (w_dn_exps + ulong(e) * exp_bytes) : w_dn_sh;
    threadgroup float red[4][8][32];

    if (cnt == 1u) {
        uint tok = toks[0], sl = slots[0];
        uint nb16 = n_ff >> 4;
        float wgt = top_w[ulong(tok) * (topk + 1u) + sl];
        device const uint2 *wq_all = (device const uint2 *)wb;
        device const half2 *wd_all = (device const half2 *)(wb + ulong(n_pad) * (n_ff >> 1));
        device const float4 *x4 = (device const float4 *)(moe_act + (ulong(tok) * (topk + 1u) + sl) * n_ff);
        const float4 sc = float4(1.0f, 1.0f / 16.0f, 1.0f / 256.0f, 1.0f / 4096.0f);
        ulong out_base = (ulong(tok) * (topk + 1u) + sl) * dim;
        uint r_sg = tg.x * 64u + sg * 16u;
        uint strip = r_sg >> 5;
        device const uint2 *wq_s = wq_all + ulong(strip) * ng * 128u;
        device const half2 *wd_s = wd_all + ulong(strip) * ng * 32u;
        for (uint p = 0u; p < 4u; ++p) {
            uint r0 = r_sg + p * 4u;
            if (r0 >= dim) break;
            bool ok1 = (r0 + 1u) < dim, ok2 = (r0 + 2u) < dim, ok3 = (r0 + 3u) < dim;
            uint lr = r0 & 31u;
            device const uint2 *wq = wq_s + lr * 4u;
            device const half2 *wd = wd_s + lr;
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            for (uint b = lane; b < nb16; b += 32u) {
                uint xi4 = b << 2;
                float4 v0 = x4[xi4], v1 = x4[xi4 + 1u], v2 = x4[xi4 + 2u], v3 = x4[xi4 + 3u];
                float xsum = ((v0.x + v0.y) + (v0.z + v0.w)) + ((v1.x + v1.y) + (v1.z + v1.w))
                           + ((v2.x + v2.y) + (v2.z + v2.w)) + ((v3.x + v3.y) + (v3.z + v3.w));
                v0 *= sc; v1 *= sc; v2 *= sc; v3 *= sc;
                uint g = b >> 2, sub = b & 3u;
                ulong qo = ulong(g) * 128u + sub;
                ulong doff = ulong(g) * 32u;
                half4 d01 = *(device const half4 *)(wd + doff);
                half4 d23 = *(device const half4 *)(wd + doff + 2u);
                a0 += m4_q4a_dot16_ns(wq[qo], v0, v1, v2, v3, xsum, d01.xy);
                a1 += m4_q4a_dot16_ns(wq[qo + 4u], v0, v1, v2, v3, xsum, d01.zw);
                a2 += m4_q4a_dot16_ns(wq[qo + 8u], v0, v1, v2, v3, xsum, d23.xy);
                a3 += m4_q4a_dot16_ns(wq[qo + 12u], v0, v1, v2, v3, xsum, d23.zw);
            }
            a0 = simd_sum(a0) * wgt; a1 = simd_sum(a1) * wgt;
            a2 = simd_sum(a2) * wgt; a3 = simd_sum(a3) * wgt;
            if (lane == 0u) {
                slot_out[out_base + r0] = a0;
                if (ok1) slot_out[out_base + r0 + 1u] = a1;
                if (ok2) slot_out[out_base + r0 + 2u] = a2;
                if (ok3) slot_out[out_base + r0 + 3u] = a3;
            }
        }
        return;
    }

    uint n0 = tg.x * 64u + (sg >> 1) * 32u;
    if (n0 >= dim) return;
    uint strip = n0 >> 5;
    uint k_half = sg & 1u;
    device const ushort *q_all = (device const ushort *)wb;
    device const half2 *dm_all = (device const half2 *)(wb + ulong(n_pad) * (n_ff >> 1));
    ushort2 c = m4_lane_at(lane);
    uint ch = c.x >> 2;

    matmul2d<MCPO_M4_TILE, execution_simdgroup> op;
    auto L = op.get_left_input_cooperative_tensor<half, half, float>();
    auto R = op.get_right_input_cooperative_tensor<half, half, float>();
    auto D = op.get_destination_cooperative_tensor<decltype(L), decltype(R), float>();
    #pragma unroll
    for (ushort i = 0u; i < 16u; ++i) D[i] = 0.0f;

    bool ok0 = c.y < cnt;
    ulong o0 = ok0 ? (ulong(toks[c.y]) * (topk + 1u) + slots[c.y]) * n_ff : 0ul;
    L[4] = 0.0h; L[5] = 0.0h; L[6] = 0.0h; L[7] = 0.0h;

    for (uint g = k_half; g < ng; g += 2u) {
        ulong gb = ulong(strip) * ng + g;
        device const ushort *qg = q_all + gb * 512u + ch;
        device const half2 *dmg = dm_all + gb * 32u;
        half sv[4], mv[4];
        ushort4 nb_w[4];
        #pragma unroll
        for (ushort j = 0u; j < 4u; ++j) {
            uint lr = c.y + 8u * j;
            half2 dmv = dmg[lr];
            sv[j] = dmv.x * 16.0h; mv[j] = fma(-16.0h, dmv.x, dmv.y);
            device const ushort *p = qg + lr * 16u;
            nb_w[j] = ushort4(p[0], p[4], p[8], p[12]);
        }
        #pragma unroll
        for (ushort qk = 0u; qk < 4u; ++qk) {
            uint kcol = g * 64u + qk * 16u + c.x;
            half4 a0 = ok0 ? half4(*(device const float4 *)(moe_act + o0 + kcol)) : half4(0.0h);
            L[0] = a0.x; L[1] = a0.y; L[2] = a0.z; L[3] = a0.w;
            #pragma unroll
            for (ushort j = 0u; j < 4u; ++j) {
                half4 wv = m4_decode4(nb_w[j][qk], sv[j], mv[j]);
                R[4u * j + 0u] = wv.x; R[4u * j + 1u] = wv.y; R[4u * j + 2u] = wv.z; R[4u * j + 3u] = wv.w;
            }
            op.run(L, R, D);
        }
    }

    red[sg][c.y][c.x + 0u] = D[0]; red[sg][c.y][c.x + 1u] = D[1];
    red[sg][c.y][c.x + 2u] = D[2]; red[sg][c.y][c.x + 3u] = D[3];
    red[sg][c.y][c.x + 16u] = D[8]; red[sg][c.y][c.x + 17u] = D[9];
    red[sg][c.y][c.x + 18u] = D[10]; red[sg][c.y][c.x + 19u] = D[11];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint col = n0 + lane;
    uint base_sg = sg & 2u;
    if (col < dim) {
        for (uint r = k_half; r < cnt; r += 2u) {
            float v = red[base_sg][r][lane] + red[base_sg + 1u][r][lane];
            uint tok = toks[r], sl = slots[r];
            ulong sidx = ulong(tok) * (topk + 1u) + sl;
            slot_out[sidx * dim + col] = v * top_w[sidx];
        }
    }
}

kernel void mcpo_m4_lm_argmax_q4a(
    constant uint *cfg [[buffer(0)]],
    device const uchar *W [[buffer(1)]],
    device const float *X [[buffer(2)]],
    device float *p_vals [[buffer(3)]],
    device int *p_idxs [[buffer(4)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint n_tgs [[threadgroups_per_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    uint N = cfg[0], K = cfg[1], M = cfg[2];
    uint ng = K >> 6;
    uint n_pad = (N + 31u) & ~31u;
    uint n_tiles = (N + 127u) >> 7;
    uint t_per = (n_tiles + n_tgs - 1u) / n_tgs;
    uint r_beg = tg_id * t_per * 128u;
    uint r_end = min(N, (tg_id + 1u) * t_per * 128u);

    device const ushort *q_all = (device const ushort *)W;
    device const half2 *dm_all = (device const half2 *)(W + ulong(n_pad) * (K >> 1));
    ushort2 c = m4_lane_at(lane);
    uint ch = c.x >> 2;

    matmul2d<MCPO_M4_TILE, execution_simdgroup> op;
    auto L = op.get_left_input_cooperative_tensor<half, half, float>();
    auto R = op.get_right_input_cooperative_tensor<half, half, float>();
    auto D = op.get_destination_cooperative_tensor<decltype(L), decltype(R), float>();

    bool ok0 = c.y < M;
    ulong o0 = ok0 ? ulong(c.y) * K : 0ul;
    L[4] = 0.0h; L[5] = 0.0h; L[6] = 0.0h; L[7] = 0.0h;

    float bv = -INFINITY;
    int bi = 0;

    for (uint r0 = r_beg + sg * 32u; r0 < r_end; r0 += 128u) {
        uint strip = r0 >> 5;
        #pragma unroll
        for (ushort e = 0u; e < 16u; ++e) D[e] = 0.0f;
        for (uint g = 0u; g < ng; ++g) {
            ulong gb = ulong(strip) * ng + g;
            device const ushort *qg = q_all + gb * 512u + ch;
            device const half2 *dmg = dm_all + gb * 32u;
            half sv[4], mv[4];
            ushort4 nb_w[4];
            #pragma unroll
            for (ushort j = 0u; j < 4u; ++j) {
                uint lr = c.y + 8u * j;
                half2 dmv = dmg[lr];
                sv[j] = dmv.x * 16.0h; mv[j] = fma(-16.0h, dmv.x, dmv.y);
                device const ushort *p = qg + lr * 16u;
                nb_w[j] = ushort4(p[0], p[4], p[8], p[12]);
            }
            #pragma unroll
            for (ushort qk = 0u; qk < 4u; ++qk) {
                uint kcol = g * 64u + qk * 16u + c.x;
                half4 a0 = ok0 ? half4(*(device const float4 *)(X + o0 + kcol)) : half4(0.0h);
                L[0] = a0.x; L[1] = a0.y; L[2] = a0.z; L[3] = a0.w;
                #pragma unroll
                for (ushort j = 0u; j < 4u; ++j) {
                    half4 wv = m4_decode4(nb_w[j][qk], sv[j], mv[j]);
                    R[4u * j + 0u] = wv.x; R[4u * j + 1u] = wv.y; R[4u * j + 2u] = wv.z; R[4u * j + 3u] = wv.w;
                }
                op.run(L, R, D);
            }
        }
        if (ok0) {
            #pragma unroll
            for (ushort q = 0u; q < 4u; ++q) {
                uint col = r0 + c.x + q;
                if (col < r_end) {
                    float v = D[q];
                    if (v > bv || (v == bv && int(col) < bi)) { bv = v; bi = int(col); }
                }
            }
            #pragma unroll
            for (ushort q = 0u; q < 4u; ++q) {
                uint col = r0 + c.x + 16u + q;
                if (col < r_end) {
                    float v = D[8u + q];
                    if (v > bv || (v == bv && int(col) < bi)) { bv = v; bi = int(col); }
                }
            }
        }
    }

    float ov = simd_shuffle_xor(bv, 1);
    int oi = simd_shuffle_xor(bi, 1);
    if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    ov = simd_shuffle_xor(bv, 8);
    oi = simd_shuffle_xor(bi, 8);
    if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }

    threadgroup float sv[4][8];
    threadgroup int si[4][8];
    if ((lane & 9u) == 0u) {
        sv[sg][c.y] = bv;
        si[sg][c.y] = bi;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && lane < M) {
        float fv = sv[0][lane];
        int fi = si[0][lane];
        #pragma unroll
        for (uint s = 1u; s < 4u; ++s) {
            if (sv[s][lane] > fv || (sv[s][lane] == fv && si[s][lane] < fi)) {
                fv = sv[s][lane];
                fi = si[s][lane];
            }
        }
        p_vals[ulong(lane) * n_tgs + tg_id] = fv;
        p_idxs[ulong(lane) * n_tgs + tg_id] = fi;
    }
}

kernel void mcpo_m4_pf_gqa_8h(
    constant uint *cfg [[buffer(0)]],
    device const float4 *q [[buffer(1)]],
    device const float4 *qfull [[buffer(2)]],
    device const half *k_cache [[buffer(3)]],
    device const half *v_cache [[buffer(4)]],
    device float *out [[buffer(5)]],
    uint3 tg [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    uint pos0 = cfg[3];
    uint max_ctx = cfg[4];
    uint M = cfg[5];
    uint kvh = tg.x;
    uint tok0 = tg.y * 2u;
    uint seq_idx = tg.z;
    uint nt_q = min(2u, M - tok0);
    uint max_pos = pos0 + tok0 + nt_q - 1u;
    const float scale = 1.0f / 16.0f;
    ulong seq_kv_off = ulong(seq_idx) * max_ctx * 2u * 256u;
    ushort2 c = m4_lane_at(lane);

    threadgroup half sq[16][256];
    threadgroup float shared_blk[4096];
    threadgroup half p_mat[16][32];
    threadgroup float row_m[16];
    threadgroup float row_l[16];
    threadgroup float row_alpha[16];

    {
        uint qr = tid >> 3;
        uint qc = (tid & 7u) * 8u;
        uint qt = qr >> 3;
        uint h = kvh * 8u + (qr & 7u);
        threadgroup half4 *sq4 = (threadgroup half4 *)(sq[qr] + qc * 4u);
        if (qt < nt_q) {
            ulong tidx = ulong(seq_idx) * M + tok0 + qt;
            device const float4 *qp = q + tidx * 1024u + h * 64u + qc;
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) sq4[j] = half4(qp[j]);
        } else {
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) sq4[j] = half4(0.0h);
        }
    }
    if (tid < 16u) { row_m[tid] = -1e30f; row_l[tid] = 0.0f; }

    matmul2d<MCPO_M4_TILE, execution_simdgroup> op;
    auto L = op.get_left_input_cooperative_tensor<half, half, float>();
    auto R = op.get_right_input_cooperative_tensor<half, half, float>();
    auto O0 = op.get_destination_cooperative_tensor<decltype(L), decltype(R), float>();
    auto O1 = op.get_destination_cooperative_tensor<decltype(L), decltype(R), float>();
    #pragma unroll
    for (ushort e = 0u; e < 16u; ++e) { O0[e] = 0.0f; O1[e] = 0.0f; }

    uint d_sg = sg * 64u;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint t0 = 0u; t0 <= max_pos; t0 += 32u) {
        uint tn = min(32u, max_pos + 1u - t0);

        auto S = op.get_destination_cooperative_tensor<decltype(L), decltype(R), float>();
        #pragma unroll
        for (ushort e = 0u; e < 16u; ++e) S[e] = 0.0f;

        #pragma unroll
        for (uint dd = 0u; dd < 64u; dd += 16u) {
            uint kcol = d_sg + dd + c.x;
            half4 a0 = *(threadgroup const half4 *)(sq[c.y] + kcol);
            half4 a1 = *(threadgroup const half4 *)(sq[c.y + 8u] + kcol);
            L[0] = a0.x; L[1] = a0.y; L[2] = a0.z; L[3] = a0.w;
            L[4] = a1.x; L[5] = a1.y; L[6] = a1.z; L[7] = a1.w;
            #pragma unroll
            for (ushort j = 0u; j < 4u; ++j) {
                uint kt = c.y + 8u * j;
                half4 kv = (kt < tn)
                    ? *(device const half4 *)(k_cache + seq_kv_off + (ulong(t0 + kt) * 2u + kvh) * 256u + kcol)
                    : half4(0.0h);
                R[4u * j + 0u] = kv.x; R[4u * j + 1u] = kv.y; R[4u * j + 2u] = kv.z; R[4u * j + 3u] = kv.w;
            }
            op.run(L, R, S);
        }

        threadgroup float *sp_my = shared_blk + sg * 512u;
        #pragma unroll
        for (ushort e = 0u; e < 16u; ++e) {
            uint r = c.y + ((e >> 2) & 1u) * 8u;
            uint col = c.x + (e >> 3) * 16u + (e & 3u);
            sp_my[r * 32u + col] = S[e];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint i = 0u; i < 4u; ++i) {
            uint r = sg * 4u + i;
            uint qt = r >> 3;
            uint lim_pos = pos0 + tok0 + qt;
            uint idx = r * 32u + lane;
            float sv_val = (lane < tn && qt < nt_q && (t0 + lane) <= lim_pos)
                ? ((shared_blk[idx] + shared_blk[512u + idx]) + (shared_blk[1024u + idx] + shared_blk[1536u + idx])) * scale
                : -1e30f;
            float rm = simd_max(sv_val);
            float old_m = row_m[r], old_l = row_l[r];
            float new_m = max(old_m, rm);
            float alpha = (old_l > 0.0f) ? exp(old_m - new_m) : 0.0f;
            float pv = (sv_val > -1e20f) ? exp(sv_val - new_m) : 0.0f;
            float ls = simd_sum(pv);
            p_mat[r][lane] = half(pv);
            if (lane == 0u) {
                row_m[r] = new_m;
                row_l[r] = old_l * alpha + ls;
                row_alpha[r] = alpha;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        threadgroup half *sv = (threadgroup half *)shared_blk;
        {
            uint kt = tid >> 2;
            uint dc = (tid & 3u) * 64u;
            if (kt < tn) {
                device const half4 *vp = (device const half4 *)(v_cache + seq_kv_off + (ulong(t0 + kt) * 2u + kvh) * 256u + dc);
                #pragma unroll
                for (uint j = 0u; j < 16u; ++j) {
                    half4 vv = vp[j];
                    uint d0 = dc + j * 4u;
                    sv[(d0 + 0u) * 32u + kt] = vv.x;
                    sv[(d0 + 1u) * 32u + kt] = vv.y;
                    sv[(d0 + 2u) * 32u + kt] = vv.z;
                    sv[(d0 + 3u) * 32u + kt] = vv.w;
                }
            } else {
                #pragma unroll
                for (uint j = 0u; j < 16u; ++j) {
                    uint d0 = dc + j * 4u;
                    sv[(d0 + 0u) * 32u + kt] = 0.0h;
                    sv[(d0 + 1u) * 32u + kt] = 0.0h;
                    sv[(d0 + 2u) * 32u + kt] = 0.0h;
                    sv[(d0 + 3u) * 32u + kt] = 0.0h;
                }
            }
        }
        if (t0 > 0u) {
            float a0 = row_alpha[c.y];
            float a1 = row_alpha[c.y + 8u];
            #pragma unroll
            for (ushort q_i = 0u; q_i < 4u; ++q_i) {
                O0[q_i] *= a0; O0[8u + q_i] *= a0;
                O1[q_i] *= a0; O1[8u + q_i] *= a0;
                O0[4u + q_i] *= a1; O0[12u + q_i] *= a1;
                O1[4u + q_i] *= a1; O1[12u + q_i] *= a1;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint kk = 0u; kk < 32u; kk += 16u) {
            half4 p0 = *(threadgroup const half4 *)(p_mat[c.y] + kk + c.x);
            half4 p1 = *(threadgroup const half4 *)(p_mat[c.y + 8u] + kk + c.x);
            L[0] = p0.x; L[1] = p0.y; L[2] = p0.z; L[3] = p0.w;
            L[4] = p1.x; L[5] = p1.y; L[6] = p1.z; L[7] = p1.w;

            #pragma unroll
            for (ushort j = 0u; j < 4u; ++j) {
                half4 vv = *(threadgroup const half4 *)(sv + (d_sg + c.y + 8u * j) * 32u + kk + c.x);
                R[4u * j + 0u] = vv.x; R[4u * j + 1u] = vv.y; R[4u * j + 2u] = vv.z; R[4u * j + 3u] = vv.w;
            }
            op.run(L, R, O0);

            #pragma unroll
            for (ushort j = 0u; j < 4u; ++j) {
                half4 vv = *(threadgroup const half4 *)(sv + (d_sg + 32u + c.y + 8u * j) * 32u + kk + c.x);
                R[4u * j + 0u] = vv.x; R[4u * j + 1u] = vv.y; R[4u * j + 2u] = vv.z; R[4u * j + 3u] = vv.w;
            }
            op.run(L, R, O1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    uint h = kvh * 8u + c.y;
    {
        float inv0 = 1.0f / row_l[c.y];
        ulong tidx0 = ulong(seq_idx) * M + tok0;
        device const float4 *g_base = qfull + tidx0 * 2048u + h * 128u + 64u;
        device float4 *o_base = (device float4 *)(out + (tidx0 * 16u + h) * 256u);
        uint c4 = (d_sg + c.x) >> 2;
        float4 v00 = float4(O0[0], O0[1], O0[2], O0[3]) * inv0;
        float4 v01 = float4(O0[8], O0[9], O0[10], O0[11]) * inv0;
        float4 v10 = float4(O1[0], O1[1], O1[2], O1[3]) * inv0;
        float4 v11 = float4(O1[8], O1[9], O1[10], O1[11]) * inv0;
        o_base[c4] = v00 / (1.0f + exp(-g_base[c4]));
        o_base[c4 + 4u] = v01 / (1.0f + exp(-g_base[c4 + 4u]));
        o_base[c4 + 8u] = v10 / (1.0f + exp(-g_base[c4 + 8u]));
        o_base[c4 + 12u] = v11 / (1.0f + exp(-g_base[c4 + 12u]));
    }
    if (nt_q > 1u) {
        float inv1 = 1.0f / row_l[c.y + 8u];
        ulong tidx1 = ulong(seq_idx) * M + tok0 + 1u;
        device const float4 *g_base = qfull + tidx1 * 2048u + h * 128u + 64u;
        device float4 *o_base = (device float4 *)(out + (tidx1 * 16u + h) * 256u);
        uint c4 = (d_sg + c.x) >> 2;
        float4 v00 = float4(O0[4], O0[5], O0[6], O0[7]) * inv1;
        float4 v01 = float4(O0[12], O0[13], O0[14], O0[15]) * inv1;
        float4 v10 = float4(O1[4], O1[5], O1[6], O1[7]) * inv1;
        float4 v11 = float4(O1[12], O1[13], O1[14], O1[15]) * inv1;
        o_base[c4] = v00 / (1.0f + exp(-g_base[c4]));
        o_base[c4 + 4u] = v01 / (1.0f + exp(-g_base[c4 + 4u]));
        o_base[c4 + 8u] = v10 / (1.0f + exp(-g_base[c4 + 8u]));
        o_base[c4 + 12u] = v11 / (1.0f + exp(-g_base[c4 + 12u]));
    }
}

template <uint NO>
kernel void mcpo_m4_sdpa_bidir_t(
    constant uint *cfg [[buffer(0)]],
    device const float *q [[buffer(1)]],
    device const float *k [[buffer(2)]],
    device const float *v [[buffer(3)]],
    device float *out [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    uint seq = cfg[0];
    uint n_heads = cfg[1];
    uint hd = cfg[2];
    uint dim = n_heads * hd;
    uint h = tg.x;
    uint q0 = tg.y * 64u;
    if (h >= n_heads || q0 >= seq) return;
    float scale = rsqrt(float(hd));
    ushort2 c = m4_lane_at(lane);

    threadgroup half sq[64][80];
    threadgroup half skv_mem[3072];
    threadgroup float ss[4][16][32];
    threadgroup half sp[4][16][32];
    threadgroup float row_m[4][16];
    threadgroup float row_l[4][16];
    threadgroup float row_a[4][16];

    bool vec4 = ((hd & 3u) == 0u) && ((dim & 3u) == 0u);
    uint rl = tid >> 2;
    uint q4 = tid & 3u;

    if (vec4) {
        uint gr0 = q0 + rl;
        uint gr1 = gr0 + 32u;
        #pragma unroll
        for (uint it = 0u; it < 5u; ++it) {
            uint col = (q4 + it * 4u) * 4u;
            *(threadgroup half4 *)(sq[rl] + col) = (gr0 < seq && col < hd)
                ? half4(*(device const float4 *)(q + ulong(gr0) * dim + h * hd + col))
                : half4(0.0h);
            *(threadgroup half4 *)(sq[rl + 32u] + col) = (gr1 < seq && col < hd)
                ? half4(*(device const float4 *)(q + ulong(gr1) * dim + h * hd + col))
                : half4(0.0h);
        }
    } else {
        for (uint idx = tid; idx < 64u * 80u; idx += 128u) {
            uint r = idx / 80u;
            uint col = idx % 80u;
            uint gr = q0 + r;
            sq[r][col] = (gr < seq && col < hd) ? half(q[ulong(gr) * dim + h * hd + col]) : 0.0h;
        }
    }
    if (lane < 16u) {
        row_m[sg][lane] = -1e30f;
        row_l[sg][lane] = 0.0f;
        row_a[sg][lane] = 0.0f;
    }

    matmul2d<MCPO_M4_TILE, execution_simdgroup> op;
    auto L = op.get_left_input_cooperative_tensor<half, half, float>();
    auto R = op.get_right_input_cooperative_tensor<half, half, float>();
    auto O0 = op.get_destination_cooperative_tensor<decltype(L), decltype(R), float>();
    auto O1 = op.get_destination_cooperative_tensor<decltype(L), decltype(R), float>();
    auto O2 = op.get_destination_cooperative_tensor<decltype(L), decltype(R), float>();
    #pragma unroll
    for (ushort e = 0u; e < 16u; ++e) { O0[e] = 0.0f; O1[e] = 0.0f; if (NO > 2u) O2[e] = 0.0f; }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint t0 = 0u; t0 < seq; t0 += 32u) {
        uint tn = min(32u, seq - t0);
        if (vec4) {
            #pragma unroll
            for (uint it = 0u; it < 5u; ++it) {
                uint col = (q4 + it * 4u) * 4u;
                *(threadgroup half4 *)(skv_mem + rl * 80u + col) = (rl < tn && col < hd)
                    ? half4(*(device const float4 *)(k + ulong(t0 + rl) * dim + h * hd + col))
                    : half4(0.0h);
            }
        } else {
            for (uint idx = tid; idx < 32u * 80u; idx += 128u) {
                uint r = idx / 80u;
                uint col = idx % 80u;
                skv_mem[idx] = (r < tn && col < hd) ? half(k[ulong(t0 + r) * dim + h * hd + col]) : 0.0h;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto S = op.get_destination_cooperative_tensor<decltype(L), decltype(R), float>();
        #pragma unroll
        for (ushort e = 0u; e < 16u; ++e) S[e] = 0.0f;

        uint qr0 = sg * 16u + c.y;
        uint qr1 = qr0 + 8u;
        for (uint dd = 0u; dd < hd; dd += 16u) {
            uint kc = dd + c.x;
            half4 a0 = *(threadgroup const half4 *)(sq[qr0] + kc);
            half4 a1 = *(threadgroup const half4 *)(sq[qr1] + kc);
            L[0] = a0.x; L[1] = a0.y; L[2] = a0.z; L[3] = a0.w;
            L[4] = a1.x; L[5] = a1.y; L[6] = a1.z; L[7] = a1.w;
            #pragma unroll
            for (ushort j = 0u; j < 4u; ++j) {
                half4 kv = *(threadgroup const half4 *)(skv_mem + (c.y + 8u * j) * 80u + kc);
                R[4u * j + 0u] = kv.x; R[4u * j + 1u] = kv.y; R[4u * j + 2u] = kv.z; R[4u * j + 3u] = kv.w;
            }
            op.run(L, R, S);
        }

        m4_tile_to_tg(S, ss[sg], c);
        simdgroup_barrier(mem_flags::mem_threadgroup);

        for (uint r = 0u; r < 16u; ++r) {
            float sv_val = (lane < tn) ? (ss[sg][r][lane] * scale) : -1e30f;
            float rm = simd_max(sv_val);
            float old_m = row_m[sg][r], old_l = row_l[sg][r];
            float new_m = max(old_m, rm);
            float alpha = (old_l > 0.0f) ? exp(old_m - new_m) : 0.0f;
            float pv = (lane < tn) ? exp(sv_val - new_m) : 0.0f;
            float ls = simd_sum(pv);
            sp[sg][r][lane] = half(pv);
            if (lane == 0u) {
                row_m[sg][r] = new_m;
                row_l[sg][r] = old_l * alpha + ls;
                row_a[sg][r] = alpha;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (vec4) {
            #pragma unroll
            for (uint it = 0u; it < NO * 2u; ++it) {
                uint d = (q4 + it * 4u) * 4u;
                half4 vv = (rl < tn && d < hd)
                    ? half4(*(device const float4 *)(v + ulong(t0 + rl) * dim + h * hd + d))
                    : half4(0.0h);
                skv_mem[(d + 0u) * 32u + rl] = vv.x;
                skv_mem[(d + 1u) * 32u + rl] = vv.y;
                skv_mem[(d + 2u) * 32u + rl] = vv.z;
                skv_mem[(d + 3u) * 32u + rl] = vv.w;
            }
        } else {
            uint v_cols = NO * 32u;
            for (uint idx = tid; idx < 32u * v_cols; idx += 128u) {
                uint kt = idx / v_cols;
                uint d = idx % v_cols;
                skv_mem[d * 32u + kt] = (kt < tn && d < hd) ? half(v[ulong(t0 + kt) * dim + h * hd + d]) : 0.0h;
            }
        }
        if (t0 > 0u) {
            float a0 = row_a[sg][c.y];
            float a1 = row_a[sg][c.y + 8u];
            #pragma unroll
            for (ushort q_i = 0u; q_i < 4u; ++q_i) {
                O0[q_i] *= a0; O0[8u + q_i] *= a0;
                O0[4u + q_i] *= a1; O0[12u + q_i] *= a1;
                O1[q_i] *= a0; O1[8u + q_i] *= a0;
                O1[4u + q_i] *= a1; O1[12u + q_i] *= a1;
                if (NO > 2u) {
                    O2[q_i] *= a0; O2[8u + q_i] *= a0;
                    O2[4u + q_i] *= a1; O2[12u + q_i] *= a1;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint kk = 0u; kk < 32u; kk += 16u) {
            half4 p0 = *(threadgroup const half4 *)(sp[sg][c.y] + kk + c.x);
            half4 p1 = *(threadgroup const half4 *)(sp[sg][c.y + 8u] + kk + c.x);
            L[0] = p0.x; L[1] = p0.y; L[2] = p0.z; L[3] = p0.w;
            L[4] = p1.x; L[5] = p1.y; L[6] = p1.z; L[7] = p1.w;

            #pragma unroll
            for (ushort j = 0u; j < 4u; ++j) {
                half4 vv = *(threadgroup const half4 *)(skv_mem + (c.y + 8u * j) * 32u + kk + c.x);
                R[4u * j + 0u] = vv.x; R[4u * j + 1u] = vv.y; R[4u * j + 2u] = vv.z; R[4u * j + 3u] = vv.w;
            }
            op.run(L, R, O0);

            #pragma unroll
            for (ushort j = 0u; j < 4u; ++j) {
                half4 vv = *(threadgroup const half4 *)(skv_mem + (32u + c.y + 8u * j) * 32u + kk + c.x);
                R[4u * j + 0u] = vv.x; R[4u * j + 1u] = vv.y; R[4u * j + 2u] = vv.z; R[4u * j + 3u] = vv.w;
            }
            op.run(L, R, O1);

            if (NO > 2u) {
                #pragma unroll
                for (ushort j = 0u; j < 4u; ++j) {
                    half4 vv = *(threadgroup const half4 *)(skv_mem + (64u + c.y + 8u * j) * 32u + kk + c.x);
                    R[4u * j + 0u] = vv.x; R[4u * j + 1u] = vv.y; R[4u * j + 2u] = vv.z; R[4u * j + 3u] = vv.w;
                }
                op.run(L, R, O2);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    float inv0 = 1.0f / row_l[sg][c.y];
    float inv1 = 1.0f / row_l[sg][c.y + 8u];
    uint gr0 = q0 + sg * 16u + c.y;
    uint gr1 = gr0 + 8u;

    if (vec4) {
        uint col0 = c.x;
        uint col1 = c.x + 16u;
        if (gr0 < seq) {
            ulong b0 = ulong(gr0) * dim + h * hd;
            if (col0 < hd) *(device float4 *)(out + b0 + col0) = float4(O0[0], O0[1], O0[2], O0[3]) * inv0;
            if (col1 < hd) *(device float4 *)(out + b0 + col1) = float4(O0[8], O0[9], O0[10], O0[11]) * inv0;
            if (col0 + 32u < hd) *(device float4 *)(out + b0 + col0 + 32u) = float4(O1[0], O1[1], O1[2], O1[3]) * inv0;
            if (col1 + 32u < hd) *(device float4 *)(out + b0 + col1 + 32u) = float4(O1[8], O1[9], O1[10], O1[11]) * inv0;
            if (NO > 2u) {
                if (col0 + 64u < hd) *(device float4 *)(out + b0 + col0 + 64u) = float4(O2[0], O2[1], O2[2], O2[3]) * inv0;
                if (col1 + 64u < hd) *(device float4 *)(out + b0 + col1 + 64u) = float4(O2[8], O2[9], O2[10], O2[11]) * inv0;
            }
        }
        if (gr1 < seq) {
            ulong b1 = ulong(gr1) * dim + h * hd;
            if (col0 < hd) *(device float4 *)(out + b1 + col0) = float4(O0[4], O0[5], O0[6], O0[7]) * inv1;
            if (col1 < hd) *(device float4 *)(out + b1 + col1) = float4(O0[12], O0[13], O0[14], O0[15]) * inv1;
            if (col0 + 32u < hd) *(device float4 *)(out + b1 + col0 + 32u) = float4(O1[4], O1[5], O1[6], O1[7]) * inv1;
            if (col1 + 32u < hd) *(device float4 *)(out + b1 + col1 + 32u) = float4(O1[12], O1[13], O1[14], O1[15]) * inv1;
            if (NO > 2u) {
                if (col0 + 64u < hd) *(device float4 *)(out + b1 + col0 + 64u) = float4(O2[4], O2[5], O2[6], O2[7]) * inv1;
                if (col1 + 64u < hd) *(device float4 *)(out + b1 + col1 + 64u) = float4(O2[12], O2[13], O2[14], O2[15]) * inv1;
            }
        }
    } else {
        #pragma unroll
        for (ushort e = 0u; e < 16u; ++e) {
            uint is_hi_r = (e >> 2) & 1u;
            uint gr = is_hi_r ? gr1 : gr0;
            float inv = is_hi_r ? inv1 : inv0;
            uint col0 = c.x + (e >> 3) * 16u + (e & 3u);
            if (gr < seq) {
                ulong base = ulong(gr) * dim + h * hd;
                if (col0 < hd) out[base + col0] = O0[e] * inv;
                if (col0 + 32u < hd) out[base + col0 + 32u] = O1[e] * inv;
                if (NO > 2u && col0 + 64u < hd) out[base + col0 + 64u] = O2[e] * inv;
            }
        }
    }
}

template [[host_name("mcpo_m4_sdpa_bidir_2")]] kernel void mcpo_m4_sdpa_bidir_t<2u>(
    constant uint*, device const float*, device const float*, device const float*, device float*, uint2, ushort, ushort, ushort);
template [[host_name("mcpo_m4_sdpa_bidir_3")]] kernel void mcpo_m4_sdpa_bidir_t<3u>(
    constant uint*, device const float*, device const float*, device const float*, device float*, uint2, ushort, ushort, ushort);

constexpr constant auto MCPO_M4_TILE_I8_32 = matmul2d_descriptor(
    32, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
constexpr constant auto MCPO_M4_TILE_I8_32_SET = matmul2d_descriptor(
    32, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply);
constexpr constant auto MCPO_M4_TILE_I8_16 = matmul2d_descriptor(
    16, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
constexpr constant auto MCPO_M4_TILE_I8_16_SET = matmul2d_descriptor(
    16, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply);

static inline char4 m4_nibble_codes(ushort w) {
    uint x = w;
    x = (x | (x << 8)) & 0x00FF00FFu;
    return as_type<char4>((x | (x << 4)) & 0x0F0F0F0Fu);
}

kernel void mcpo_m4_layout_probe_i8(
    device uint *bad [[buffer(0)]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort width [[threads_per_simdgroup]])
{
    ushort2 c = m4_lane_at(lane);
    uint n = (width != 32u) ? 1u : 0u;
    {
        matmul2d<MCPO_M4_TILE_I8_32, execution_simdgroup> op;
        auto L = op.get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>();
        auto R = op.get_right_input_cooperative_tensor<int8_t, int8_t, int32_t>();
        auto D = op.get_destination_cooperative_tensor<decltype(L), decltype(R), int32_t>();
        n += (L.get_capacity() != 32u || R.get_capacity() != 32u || D.get_capacity() != 32u);
        for (ushort e = 0u; e < 32u; ++e) {
            auto il = L.get_multidimensional_index(e);
            int ek = c.x + (e % 4) + ((e / 8) % 2) * 16;
            int em = c.y + ((e / 4) % 2) * 8 + (e / 16) * 16;
            n += (int(il[0]) != ek || int(il[1]) != em);
        }
        for (ushort e = 0u; e < 32u; ++e) {
            auto ir = R.get_multidimensional_index(e);
            int ek = c.x + (e % 4) + (e / 16) * 16;
            int en = c.y + ((e / 4) % 4) * 8;
            n += (int(ir[0]) != ek || int(ir[1]) != en);
        }
        for (ushort e = 0u; e < 32u; ++e) {
            auto id = D.get_multidimensional_index(e);
            int en = c.x + (e % 4) + ((e / 8) % 2) * 16;
            int em = c.y + ((e / 4) % 2) * 8 + (e / 16) * 16;
            n += (int(id[0]) != en || int(id[1]) != em);
        }
    }
    {
        matmul2d<MCPO_M4_TILE_I8_16, execution_simdgroup> op;
        auto L = op.get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>();
        auto R = op.get_right_input_cooperative_tensor<int8_t, int8_t, int32_t>();
        auto D = op.get_destination_cooperative_tensor<decltype(L), decltype(R), int32_t>();
        n += (L.get_capacity() != 16u || R.get_capacity() != 32u || D.get_capacity() != 16u);
        for (ushort e = 0u; e < 16u; ++e) {
            auto il = L.get_multidimensional_index(e);
            int ek = c.x + (e % 4) + (e / 8) * 16;
            int em = c.y + ((e / 4) % 2) * 8;
            n += (int(il[0]) != ek || int(il[1]) != em);
        }
        for (ushort e = 0u; e < 32u; ++e) {
            auto ir = R.get_multidimensional_index(e);
            int ek = c.x + (e % 4) + (e / 16) * 16;
            int en = c.y + ((e / 4) % 4) * 8;
            n += (int(ir[0]) != ek || int(ir[1]) != en);
        }
        for (ushort e = 0u; e < 16u; ++e) {
            auto id = D.get_multidimensional_index(e);
            int en = c.x + (e % 4) + (e / 8) * 16;
            int em = c.y + ((e / 4) % 2) * 8;
            n += (int(id[0]) != en || int(id[1]) != em);
        }
    }
    bad[lane] = n;
}

kernel void mcpo_m4_i8_quantize64(
    constant uint *cfg [[buffer(0)]],
    device const float *x [[buffer(1)]],
    device char *codes [[buffer(2)]],
    device float2 *scales [[buffer(3)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid >= cfg[0]) return;
    device const float4 *in = (device const float4 *)(x + ulong(tid) * 64u);
    device char4 *out = (device char4 *)(codes + ulong(tid) * 64u);
    float4 peak4 = 0.0f;
    #pragma unroll
    for (ushort i = 0u; i < 16u; ++i) peak4 = max(peak4, fabs(in[i]));
    float peak = max(max(peak4.x, peak4.y), max(peak4.z, peak4.w));
    float inv = peak > 0x1p-100f ? (127.0f / peak) : 0.0f;
    float step = peak > 0x1p-100f ? (peak / 127.0f) : 0.0f;
    int4 total = 0;
    #pragma unroll
    for (ushort i = 0u; i < 16u; ++i) {
        int4 q = int4(clamp(rint(in[i] * inv), -127.0f, 127.0f));
        out[i] = char4(q);
        total += q;
    }
    scales[tid] = float2(step, step * float((total.x + total.y) + (total.z + total.w)));
}

kernel void mcpo_m4_i8_gemm_q4a(
    constant uint *cfg [[buffer(0)]],
    device const char *codes [[buffer(1)]],
    device const float2 *scales [[buffer(2)]],
    device const uchar *W [[buffer(3)]],
    device float *C [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    uint M = cfg[0], N = cfg[1], K = cfg[2], add_res = cfg[3];
    uint m0 = tg.y * 32u;
    uint n0 = (tg.x * 4u + sg) * 32u;
    if (m0 >= M || n0 >= N) return;
    uint ng = K >> 6;
    uint n_pad = (N + 31u) & ~31u;
    uint strip = n0 >> 5;
    ushort2 c = m4_lane_at(lane);
    uint ch = c.x >> 2;
    device const ushort *q_all = (device const ushort *)W;
    device const half2 *dm_all = (device const half2 *)(W + ulong(n_pad) * (K >> 1));

    matmul2d<MCPO_M4_TILE_I8_32_SET, execution_simdgroup> ops;
    matmul2d<MCPO_M4_TILE_I8_32, execution_simdgroup> opa;
    auto L = ops.get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>();
    auto R = ops.get_right_input_cooperative_tensor<int8_t, int8_t, int32_t>();
    auto D = ops.get_destination_cooperative_tensor<decltype(L), decltype(R), int32_t>();
    float out[32];
    #pragma unroll
    for (ushort e = 0u; e < 32u; ++e) out[e] = 0.0f;

    uint r0 = m0 + c.y, r1 = r0 + 8u, r2 = r0 + 16u, r3 = r0 + 24u;
    bool ok0 = r0 < M, ok1 = r1 < M, ok2 = r2 < M, ok3 = r3 < M;
    ulong o0 = ulong(r0) * K, o1 = ulong(r1) * K, o2 = ulong(r2) * K, o3 = ulong(r3) * K;
    ulong so0 = o0 >> 6, so1 = o1 >> 6, so2 = o2 >> 6, so3 = o3 >> 6;

    for (uint g = 0u; g < ng; ++g) {
        ulong gb = ulong(strip) * ng + g;
        device const ushort *qg = q_all + gb * 512u + ch;
        ushort4 nw[4];
        #pragma unroll
        for (ushort j = 0u; j < 4u; ++j) {
            device const ushort *p = qg + (c.y + 8u * j) * 16u;
            nw[j] = ushort4(p[0], p[4], p[8], p[12]);
        }
        #pragma unroll
        for (ushort hk = 0u; hk < 2u; ++hk) {
            uint kc0 = g * 64u + hk * 32u + c.x;
            uint kc1 = kc0 + 16u;
            #pragma unroll
            for (ushort j = 0u; j < 4u; ++j) {
                char4 w0 = m4_nibble_codes(nw[j][hk * 2u]);
                char4 w1 = m4_nibble_codes(nw[j][hk * 2u + 1u]);
                R[4u * j + 0u] = w0.x; R[4u * j + 1u] = w0.y; R[4u * j + 2u] = w0.z; R[4u * j + 3u] = w0.w;
                R[16u + 4u * j + 0u] = w1.x; R[16u + 4u * j + 1u] = w1.y; R[16u + 4u * j + 2u] = w1.z; R[16u + 4u * j + 3u] = w1.w;
            }
            char4 a0 = ok0 ? *(device const char4 *)(codes + o0 + kc0) : char4(0);
            char4 a1 = ok1 ? *(device const char4 *)(codes + o1 + kc0) : char4(0);
            char4 b0 = ok0 ? *(device const char4 *)(codes + o0 + kc1) : char4(0);
            char4 b1 = ok1 ? *(device const char4 *)(codes + o1 + kc1) : char4(0);
            char4 c0 = ok2 ? *(device const char4 *)(codes + o2 + kc0) : char4(0);
            char4 c1 = ok3 ? *(device const char4 *)(codes + o3 + kc0) : char4(0);
            char4 d0 = ok2 ? *(device const char4 *)(codes + o2 + kc1) : char4(0);
            char4 d1 = ok3 ? *(device const char4 *)(codes + o3 + kc1) : char4(0);
            L[0] = a0.x; L[1] = a0.y; L[2] = a0.z; L[3] = a0.w;
            L[4] = a1.x; L[5] = a1.y; L[6] = a1.z; L[7] = a1.w;
            L[8] = b0.x; L[9] = b0.y; L[10] = b0.z; L[11] = b0.w;
            L[12] = b1.x; L[13] = b1.y; L[14] = b1.z; L[15] = b1.w;
            L[16] = c0.x; L[17] = c0.y; L[18] = c0.z; L[19] = c0.w;
            L[20] = c1.x; L[21] = c1.y; L[22] = c1.z; L[23] = c1.w;
            L[24] = d0.x; L[25] = d0.y; L[26] = d0.z; L[27] = d0.w;
            L[28] = d1.x; L[29] = d1.y; L[30] = d1.z; L[31] = d1.w;
            if (hk == 0u) ops.run(L, R, D); else opa.run(L, R, D);
        }
        device const half2 *dmg = dm_all + gb * 32u + c.x;
        half4 h0a = *(device const half4 *)(dmg);
        half4 h0b = *(device const half4 *)(dmg + 2u);
        half4 h1a = *(device const half4 *)(dmg + 16u);
        half4 h1b = *(device const half4 *)(dmg + 18u);
        float4 dv[2] = { float4(h0a.x, h0a.z, h0b.x, h0b.z), float4(h1a.x, h1a.z, h1b.x, h1b.z) };
        float4 mv[2] = { float4(h0a.y, h0a.w, h0b.y, h0b.w), float4(h1a.y, h1a.w, h1b.y, h1b.w) };
        float2 sv0[2] = { ok0 ? scales[so0 + g] : float2(0.0f), ok1 ? scales[so1 + g] : float2(0.0f) };
        float2 sv1[2] = { ok2 ? scales[so2 + g] : float2(0.0f), ok3 ? scales[so3 + g] : float2(0.0f) };
        #pragma unroll
        for (ushort h = 0u; h < 2u; ++h) {
            #pragma unroll
            for (ushort i = 0u; i < 2u; ++i) {
                ushort b0 = h * 8u + i * 4u;
                ushort b1 = 16u + b0;
                float4 y0 = fma(dv[h] * sv0[i].x, float4(int4(D[b0], D[b0 + 1u], D[b0 + 2u], D[b0 + 3u])), mv[h] * sv0[i].y);
                float4 y1 = fma(dv[h] * sv1[i].x, float4(int4(D[b1], D[b1 + 1u], D[b1 + 2u], D[b1 + 3u])), mv[h] * sv1[i].y);
                out[b0] += y0.x; out[b0 + 1u] += y0.y; out[b0 + 2u] += y0.z; out[b0 + 3u] += y0.w;
                out[b1] += y1.x; out[b1 + 1u] += y1.y; out[b1 + 2u] += y1.z; out[b1 + 3u] += y1.w;
            }
        }
    }
    if (add_res) {
        #pragma unroll
        for (ushort e = 0u; e < 16u; ++e) {
            uint r = m0 + c.y + ((e >> 2) & 1u) * 8u;
            uint col = n0 + c.x + (e >> 3) * 16u + (e & 3u);
            if (col < N) {
                if (r < M) C[ulong(r) * N + col] += out[e];
                if ((r + 16u) < M) C[ulong(r + 16u) * N + col] += out[16u + e];
            }
        }
    } else {
        #pragma unroll
        for (ushort e = 0u; e < 16u; ++e) {
            uint r = m0 + c.y + ((e >> 2) & 1u) * 8u;
            uint col = n0 + c.x + (e >> 3) * 16u + (e & 3u);
            if (col < N) {
                if (r < M) C[ulong(r) * N + col] = out[e];
                if ((r + 16u) < M) C[ulong(r + 16u) * N + col] = out[16u + e];
            }
        }
    }
}

kernel void mcpo_m4_i8_pf_shexp_gu_q4a(
    constant uint *cfg [[buffer(0)]],
    device const uchar *w_gate [[buffer(1)]],
    device const uchar *w_up [[buffer(2)]],
    device const char *codes [[buffer(3)]],
    device const float2 *scales [[buffer(4)]],
    device float *moe_act [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    uint M = cfg[0], n_ff = cfg[1], dim = cfg[2], topk = cfg[3];
    uint m0 = tg.y * 32u;
    uint n0 = tg.x * 32u;
    if (m0 >= M || n0 >= n_ff) return;
    uint cnt = min(32u, M - m0);
    uint ng = dim >> 6;
    uint n_pad = (n_ff + 31u) & ~31u;
    uint strip = tg.x;
    device const uchar *W = (sg >= 2u) ? w_up : w_gate;
    ushort2 c = m4_lane_at(lane);
    uint ch = c.x >> 2;
    device const ushort *q_all = (device const ushort *)W;
    device const half2 *dm_all = (device const half2 *)(W + ulong(n_pad) * (dim >> 1));

    matmul2d<MCPO_M4_TILE_I8_32_SET, execution_simdgroup> ops;
    matmul2d<MCPO_M4_TILE_I8_32, execution_simdgroup> opa;
    auto L = ops.get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>();
    auto R = ops.get_right_input_cooperative_tensor<int8_t, int8_t, int32_t>();
    auto D = ops.get_destination_cooperative_tensor<decltype(L), decltype(R), int32_t>();
    float out[32];
    #pragma unroll
    for (ushort e = 0u; e < 32u; ++e) out[e] = 0.0f;

    uint r0 = m0 + c.y, r1 = r0 + 8u, r2 = r0 + 16u, r3 = r0 + 24u;
    bool ok0 = r0 < M, ok1 = r1 < M, ok2 = r2 < M, ok3 = r3 < M;
    ulong o0 = ulong(r0) * dim, o1 = ulong(r1) * dim, o2 = ulong(r2) * dim, o3 = ulong(r3) * dim;
    ulong so0 = o0 >> 6, so1 = o1 >> 6, so2 = o2 >> 6, so3 = o3 >> 6;

    for (uint g = (sg & 1u); g < ng; g += 2u) {
        ulong gb = ulong(strip) * ng + g;
        device const ushort *qg = q_all + gb * 512u + ch;
        ushort4 nw[4];
        #pragma unroll
        for (ushort j = 0u; j < 4u; ++j) {
            device const ushort *p = qg + (c.y + 8u * j) * 16u;
            nw[j] = ushort4(p[0], p[4], p[8], p[12]);
        }
        #pragma unroll
        for (ushort hk = 0u; hk < 2u; ++hk) {
            uint kc0 = g * 64u + hk * 32u + c.x;
            uint kc1 = kc0 + 16u;
            #pragma unroll
            for (ushort j = 0u; j < 4u; ++j) {
                char4 w0 = m4_nibble_codes(nw[j][hk * 2u]);
                char4 w1 = m4_nibble_codes(nw[j][hk * 2u + 1u]);
                R[4u * j + 0u] = w0.x; R[4u * j + 1u] = w0.y; R[4u * j + 2u] = w0.z; R[4u * j + 3u] = w0.w;
                R[16u + 4u * j + 0u] = w1.x; R[16u + 4u * j + 1u] = w1.y; R[16u + 4u * j + 2u] = w1.z; R[16u + 4u * j + 3u] = w1.w;
            }
            char4 a0 = ok0 ? *(device const char4 *)(codes + o0 + kc0) : char4(0);
            char4 a1 = ok1 ? *(device const char4 *)(codes + o1 + kc0) : char4(0);
            char4 b0 = ok0 ? *(device const char4 *)(codes + o0 + kc1) : char4(0);
            char4 b1 = ok1 ? *(device const char4 *)(codes + o1 + kc1) : char4(0);
            char4 c0 = ok2 ? *(device const char4 *)(codes + o2 + kc0) : char4(0);
            char4 c1 = ok3 ? *(device const char4 *)(codes + o3 + kc0) : char4(0);
            char4 d0 = ok2 ? *(device const char4 *)(codes + o2 + kc1) : char4(0);
            char4 d1 = ok3 ? *(device const char4 *)(codes + o3 + kc1) : char4(0);
            L[0] = a0.x; L[1] = a0.y; L[2] = a0.z; L[3] = a0.w;
            L[4] = a1.x; L[5] = a1.y; L[6] = a1.z; L[7] = a1.w;
            L[8] = b0.x; L[9] = b0.y; L[10] = b0.z; L[11] = b0.w;
            L[12] = b1.x; L[13] = b1.y; L[14] = b1.z; L[15] = b1.w;
            L[16] = c0.x; L[17] = c0.y; L[18] = c0.z; L[19] = c0.w;
            L[20] = c1.x; L[21] = c1.y; L[22] = c1.z; L[23] = c1.w;
            L[24] = d0.x; L[25] = d0.y; L[26] = d0.z; L[27] = d0.w;
            L[28] = d1.x; L[29] = d1.y; L[30] = d1.z; L[31] = d1.w;
            if (hk == 0u) ops.run(L, R, D); else opa.run(L, R, D);
        }
        device const half2 *dmg = dm_all + gb * 32u + c.x;
        half4 h0a = *(device const half4 *)(dmg);
        half4 h0b = *(device const half4 *)(dmg + 2u);
        half4 h1a = *(device const half4 *)(dmg + 16u);
        half4 h1b = *(device const half4 *)(dmg + 18u);
        float4 dv[2] = { float4(h0a.x, h0a.z, h0b.x, h0b.z), float4(h1a.x, h1a.z, h1b.x, h1b.z) };
        float4 mv[2] = { float4(h0a.y, h0a.w, h0b.y, h0b.w), float4(h1a.y, h1a.w, h1b.y, h1b.w) };
        float2 sv0[2] = { ok0 ? scales[so0 + g] : float2(0.0f), ok1 ? scales[so1 + g] : float2(0.0f) };
        float2 sv1[2] = { ok2 ? scales[so2 + g] : float2(0.0f), ok3 ? scales[so3 + g] : float2(0.0f) };
        #pragma unroll
        for (ushort h = 0u; h < 2u; ++h) {
            #pragma unroll
            for (ushort i = 0u; i < 2u; ++i) {
                ushort b0 = h * 8u + i * 4u;
                ushort b1 = 16u + b0;
                float4 y0 = fma(dv[h] * sv0[i].x, float4(int4(D[b0], D[b0 + 1u], D[b0 + 2u], D[b0 + 3u])), mv[h] * sv0[i].y);
                float4 y1 = fma(dv[h] * sv1[i].x, float4(int4(D[b1], D[b1 + 1u], D[b1 + 2u], D[b1 + 3u])), mv[h] * sv1[i].y);
                out[b0] += y0.x; out[b0 + 1u] += y0.y; out[b0 + 2u] += y0.z; out[b0 + 3u] += y0.w;
                out[b1] += y1.x; out[b1 + 1u] += y1.y; out[b1 + 2u] += y1.z; out[b1 + 3u] += y1.w;
            }
        }
    }
    threadgroup float red[4][16][32];
    #pragma unroll
    for (ushort e = 0u; e < 16u; ++e) red[sg][c.y + ((e >> 2) & 1u) * 8u][c.x + (e >> 3) * 16u + (e & 3u)] = out[e];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint cnt0 = min(cnt, 16u);
    uint col = n0 + lane;
    for (uint r = sg; r < cnt0; r += 4u) {
        if (col < n_ff) {
            float gv = red[0][r][lane] + red[1][r][lane];
            float uv = red[2][r][lane] + red[3][r][lane];
            moe_act[(ulong(m0 + r) * (topk + 1u) + topk) * n_ff + col] = m4_silu(gv) * uv;
        }
    }
    if (cnt > 16u) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (ushort e = 0u; e < 16u; ++e) red[sg][c.y + ((e >> 2) & 1u) * 8u][c.x + (e >> 3) * 16u + (e & 3u)] = out[16u + e];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint cnt1 = cnt - 16u;
        for (uint r = sg; r < cnt1; r += 4u) {
            if (col < n_ff) {
                float gv = red[0][r][lane] + red[1][r][lane];
                float uv = red[2][r][lane] + red[3][r][lane];
                moe_act[(ulong(m0 + 16u + r) * (topk + 1u) + topk) * n_ff + col] = m4_silu(gv) * uv;
            }
        }
    }
}

kernel void mcpo_m4_i8_pf_shexp_dn_q4a(
    constant uint *cfg [[buffer(0)]],
    device const uchar *w_dn [[buffer(1)]],
    device const char *codes [[buffer(2)]],
    device const float2 *scales [[buffer(3)]],
    device const float *top_w [[buffer(4)]],
    device float *slot_out [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    uint M = cfg[0], dim = cfg[1], n_ff = cfg[2], topk = cfg[3];
    uint m0 = tg.y * 32u;
    uint n0 = (tg.x * 4u + sg) * 32u;
    if (m0 >= M || n0 >= dim) return;
    uint ng = n_ff >> 6;
    uint n_pad = (dim + 31u) & ~31u;
    uint strip = n0 >> 5;
    ushort2 c = m4_lane_at(lane);
    uint ch = c.x >> 2;
    device const ushort *q_all = (device const ushort *)w_dn;
    device const half2 *dm_all = (device const half2 *)(w_dn + ulong(n_pad) * (n_ff >> 1));

    matmul2d<MCPO_M4_TILE_I8_32_SET, execution_simdgroup> ops;
    matmul2d<MCPO_M4_TILE_I8_32, execution_simdgroup> opa;
    auto L = ops.get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>();
    auto R = ops.get_right_input_cooperative_tensor<int8_t, int8_t, int32_t>();
    auto D = ops.get_destination_cooperative_tensor<decltype(L), decltype(R), int32_t>();
    float out[32];
    #pragma unroll
    for (ushort e = 0u; e < 32u; ++e) out[e] = 0.0f;

    uint r0 = m0 + c.y, r1 = r0 + 8u, r2 = r0 + 16u, r3 = r0 + 24u;
    bool ok0 = r0 < M, ok1 = r1 < M, ok2 = r2 < M, ok3 = r3 < M;
    ulong o0 = ok0 ? (ulong(r0) * (topk + 1u) + topk) * n_ff : 0ul;
    ulong o1 = ok1 ? (ulong(r1) * (topk + 1u) + topk) * n_ff : 0ul;
    ulong o2 = ok2 ? (ulong(r2) * (topk + 1u) + topk) * n_ff : 0ul;
    ulong o3 = ok3 ? (ulong(r3) * (topk + 1u) + topk) * n_ff : 0ul;
    ulong so0 = o0 >> 6, so1 = o1 >> 6, so2 = o2 >> 6, so3 = o3 >> 6;

    for (uint g = 0u; g < ng; ++g) {
        ulong gb = ulong(strip) * ng + g;
        device const ushort *qg = q_all + gb * 512u + ch;
        ushort4 nw[4];
        #pragma unroll
        for (ushort j = 0u; j < 4u; ++j) {
            device const ushort *p = qg + (c.y + 8u * j) * 16u;
            nw[j] = ushort4(p[0], p[4], p[8], p[12]);
        }
        #pragma unroll
        for (ushort hk = 0u; hk < 2u; ++hk) {
            uint kc0 = g * 64u + hk * 32u + c.x;
            uint kc1 = kc0 + 16u;
            #pragma unroll
            for (ushort j = 0u; j < 4u; ++j) {
                char4 w0 = m4_nibble_codes(nw[j][hk * 2u]);
                char4 w1 = m4_nibble_codes(nw[j][hk * 2u + 1u]);
                R[4u * j + 0u] = w0.x; R[4u * j + 1u] = w0.y; R[4u * j + 2u] = w0.z; R[4u * j + 3u] = w0.w;
                R[16u + 4u * j + 0u] = w1.x; R[16u + 4u * j + 1u] = w1.y; R[16u + 4u * j + 2u] = w1.z; R[16u + 4u * j + 3u] = w1.w;
            }
            char4 a0 = ok0 ? *(device const char4 *)(codes + o0 + kc0) : char4(0);
            char4 a1 = ok1 ? *(device const char4 *)(codes + o1 + kc0) : char4(0);
            char4 b0 = ok0 ? *(device const char4 *)(codes + o0 + kc1) : char4(0);
            char4 b1 = ok1 ? *(device const char4 *)(codes + o1 + kc1) : char4(0);
            char4 c0 = ok2 ? *(device const char4 *)(codes + o2 + kc0) : char4(0);
            char4 c1 = ok3 ? *(device const char4 *)(codes + o3 + kc0) : char4(0);
            char4 d0 = ok2 ? *(device const char4 *)(codes + o2 + kc1) : char4(0);
            char4 d1 = ok3 ? *(device const char4 *)(codes + o3 + kc1) : char4(0);
            L[0] = a0.x; L[1] = a0.y; L[2] = a0.z; L[3] = a0.w;
            L[4] = a1.x; L[5] = a1.y; L[6] = a1.z; L[7] = a1.w;
            L[8] = b0.x; L[9] = b0.y; L[10] = b0.z; L[11] = b0.w;
            L[12] = b1.x; L[13] = b1.y; L[14] = b1.z; L[15] = b1.w;
            L[16] = c0.x; L[17] = c0.y; L[18] = c0.z; L[19] = c0.w;
            L[20] = c1.x; L[21] = c1.y; L[22] = c1.z; L[23] = c1.w;
            L[24] = d0.x; L[25] = d0.y; L[26] = d0.z; L[27] = d0.w;
            L[28] = d1.x; L[29] = d1.y; L[30] = d1.z; L[31] = d1.w;
            if (hk == 0u) ops.run(L, R, D); else opa.run(L, R, D);
        }
        device const half2 *dmg = dm_all + gb * 32u + c.x;
        half4 h0a = *(device const half4 *)(dmg);
        half4 h0b = *(device const half4 *)(dmg + 2u);
        half4 h1a = *(device const half4 *)(dmg + 16u);
        half4 h1b = *(device const half4 *)(dmg + 18u);
        float4 dv[2] = { float4(h0a.x, h0a.z, h0b.x, h0b.z), float4(h1a.x, h1a.z, h1b.x, h1b.z) };
        float4 mv[2] = { float4(h0a.y, h0a.w, h0b.y, h0b.w), float4(h1a.y, h1a.w, h1b.y, h1b.w) };
        float2 sv0[2] = { ok0 ? scales[so0 + g] : float2(0.0f), ok1 ? scales[so1 + g] : float2(0.0f) };
        float2 sv1[2] = { ok2 ? scales[so2 + g] : float2(0.0f), ok3 ? scales[so3 + g] : float2(0.0f) };
        #pragma unroll
        for (ushort h = 0u; h < 2u; ++h) {
            #pragma unroll
            for (ushort i = 0u; i < 2u; ++i) {
                ushort b0 = h * 8u + i * 4u;
                ushort b1 = 16u + b0;
                float4 y0 = fma(dv[h] * sv0[i].x, float4(int4(D[b0], D[b0 + 1u], D[b0 + 2u], D[b0 + 3u])), mv[h] * sv0[i].y);
                float4 y1 = fma(dv[h] * sv1[i].x, float4(int4(D[b1], D[b1 + 1u], D[b1 + 2u], D[b1 + 3u])), mv[h] * sv1[i].y);
                out[b0] += y0.x; out[b0 + 1u] += y0.y; out[b0 + 2u] += y0.z; out[b0 + 3u] += y0.w;
                out[b1] += y1.x; out[b1 + 1u] += y1.y; out[b1 + 2u] += y1.z; out[b1 + 3u] += y1.w;
            }
        }
    }
    #pragma unroll
    for (ushort e = 0u; e < 16u; ++e) {
        uint r = m0 + c.y + ((e >> 2) & 1u) * 8u;
        uint col = n0 + c.x + (e >> 3) * 16u + (e & 3u);
        if (col < dim) {
            if (r < M) {
                ulong sidx = ulong(r) * (topk + 1u) + topk;
                slot_out[sidx * dim + col] = out[e] * top_w[sidx];
            }
            if ((r + 16u) < M) {
                ulong sidx = ulong(r + 16u) * (topk + 1u) + topk;
                slot_out[sidx * dim + col] = out[16u + e] * top_w[sidx];
            }
        }
    }
}

kernel void mcpo_m4_i8_pf_moe_gu_q4a(
    constant uint *cfg [[buffer(0)]],
    device const uchar *w_gate_exps [[buffer(1)]],
    device const uchar *w_up_exps [[buffer(2)]],
    device const char *codes [[buffer(3)]],
    device const float2 *scales [[buffer(4)]],
    device const uint *b_tok [[buffer(5)]],
    device const uint *b_slot [[buffer(6)]],
    device const uint4 *work_tiles [[buffer(7)]],
    device float *moe_act [[buffer(8)]],
    uint2 tg [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    uint n_ff = cfg[0], dim = cfg[1], topk = cfg[2];
    uint4 wt = work_tiles[tg.y];
    uint exp_id = wt.x, off = wt.y, cnt = wt.z;
    uint n0 = tg.x * 32u;
    if (n0 >= n_ff) return;
    uint ng = dim >> 6;
    uint n_pad = (n_ff + 31u) & ~31u;
    uint strip = tg.x;
    ulong exp_stride = ulong(n_pad) * (dim >> 1) + ulong(n_pad) * ng * 4u;
    device const uchar *W = ((sg >= 2u) ? w_up_exps : w_gate_exps) + ulong(exp_id) * exp_stride;
    ushort2 c = m4_lane_at(lane);
    uint ch = c.x >> 2;
    device const ushort *q_all = (device const ushort *)W;
    device const half2 *dm_all = (device const half2 *)(W + ulong(n_pad) * (dim >> 1));

    threadgroup float red[4][16][32];
    uint r0 = c.y, r1 = r0 + 8u;
    bool ok0 = r0 < cnt, ok1 = r1 < cnt;
    ulong o0 = ok0 ? ulong(b_tok[off + r0]) * dim : 0ul;
    ulong o1 = ok1 ? ulong(b_tok[off + r1]) * dim : 0ul;
    ulong so0 = o0 >> 6, so1 = o1 >> 6;

    if (cnt <= 16u) {
        matmul2d<MCPO_M4_TILE_I8_16_SET, execution_simdgroup> ops;
        matmul2d<MCPO_M4_TILE_I8_16, execution_simdgroup> opa;
        auto L = ops.get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>();
        auto R = ops.get_right_input_cooperative_tensor<int8_t, int8_t, int32_t>();
        auto D = ops.get_destination_cooperative_tensor<decltype(L), decltype(R), int32_t>();
        float out[16];
        #pragma unroll
        for (ushort e = 0u; e < 16u; ++e) out[e] = 0.0f;

        for (uint g = (sg & 1u); g < ng; g += 2u) {
            ulong gb = ulong(strip) * ng + g;
            device const ushort *qg = q_all + gb * 512u + ch;
            ushort4 nw[4];
            #pragma unroll
            for (ushort j = 0u; j < 4u; ++j) {
                device const ushort *p = qg + (c.y + 8u * j) * 16u;
                nw[j] = ushort4(p[0], p[4], p[8], p[12]);
            }
            #pragma unroll
            for (ushort hk = 0u; hk < 2u; ++hk) {
                uint kc0 = g * 64u + hk * 32u + c.x;
                uint kc1 = kc0 + 16u;
                #pragma unroll
                for (ushort j = 0u; j < 4u; ++j) {
                    char4 w0 = m4_nibble_codes(nw[j][hk * 2u]);
                    char4 w1 = m4_nibble_codes(nw[j][hk * 2u + 1u]);
                    R[4u * j + 0u] = w0.x; R[4u * j + 1u] = w0.y; R[4u * j + 2u] = w0.z; R[4u * j + 3u] = w0.w;
                    R[16u + 4u * j + 0u] = w1.x; R[16u + 4u * j + 1u] = w1.y; R[16u + 4u * j + 2u] = w1.z; R[16u + 4u * j + 3u] = w1.w;
                }
                char4 a0 = ok0 ? *(device const char4 *)(codes + o0 + kc0) : char4(0);
                char4 a1 = ok1 ? *(device const char4 *)(codes + o1 + kc0) : char4(0);
                char4 b0 = ok0 ? *(device const char4 *)(codes + o0 + kc1) : char4(0);
                char4 b1 = ok1 ? *(device const char4 *)(codes + o1 + kc1) : char4(0);
                L[0] = a0.x; L[1] = a0.y; L[2] = a0.z; L[3] = a0.w;
                L[4] = a1.x; L[5] = a1.y; L[6] = a1.z; L[7] = a1.w;
                L[8] = b0.x; L[9] = b0.y; L[10] = b0.z; L[11] = b0.w;
                L[12] = b1.x; L[13] = b1.y; L[14] = b1.z; L[15] = b1.w;
                if (hk == 0u) ops.run(L, R, D); else opa.run(L, R, D);
            }
            device const half2 *dmg = dm_all + gb * 32u + c.x;
            half4 h0a = *(device const half4 *)(dmg);
            half4 h0b = *(device const half4 *)(dmg + 2u);
            half4 h1a = *(device const half4 *)(dmg + 16u);
            half4 h1b = *(device const half4 *)(dmg + 18u);
            float4 dv[2] = { float4(h0a.x, h0a.z, h0b.x, h0b.z), float4(h1a.x, h1a.z, h1b.x, h1b.z) };
            float4 mv[2] = { float4(h0a.y, h0a.w, h0b.y, h0b.w), float4(h1a.y, h1a.w, h1b.y, h1b.w) };
            float2 sv0[2] = { ok0 ? scales[so0 + g] : float2(0.0f), ok1 ? scales[so1 + g] : float2(0.0f) };
            #pragma unroll
            for (ushort h = 0u; h < 2u; ++h) {
                #pragma unroll
                for (ushort i = 0u; i < 2u; ++i) {
                    ushort b0 = h * 8u + i * 4u;
                    float4 y0 = fma(dv[h] * sv0[i].x, float4(int4(D[b0], D[b0 + 1u], D[b0 + 2u], D[b0 + 3u])), mv[h] * sv0[i].y);
                    out[b0] += y0.x; out[b0 + 1u] += y0.y; out[b0 + 2u] += y0.z; out[b0 + 3u] += y0.w;
                }
            }
        }
        #pragma unroll
        for (ushort e = 0u; e < 16u; ++e) red[sg][c.y + ((e >> 2) & 1u) * 8u][c.x + (e >> 3) * 16u + (e & 3u)] = out[e];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint col = n0 + lane;
        for (uint r = sg; r < cnt; r += 4u) {
            if (col < n_ff) {
                float gv = red[0][r][lane] + red[1][r][lane];
                float uv = red[2][r][lane] + red[3][r][lane];
                uint tok = b_tok[off + r];
                uint slot = b_slot[off + r];
                moe_act[(ulong(tok) * (topk + 1u) + slot) * n_ff + col] = m4_silu(gv) * uv;
            }
        }
    } else {
        matmul2d<MCPO_M4_TILE_I8_32_SET, execution_simdgroup> ops;
        matmul2d<MCPO_M4_TILE_I8_32, execution_simdgroup> opa;
        auto L = ops.get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>();
        auto R = ops.get_right_input_cooperative_tensor<int8_t, int8_t, int32_t>();
        auto D = ops.get_destination_cooperative_tensor<decltype(L), decltype(R), int32_t>();
        float out[32];
        #pragma unroll
        for (ushort e = 0u; e < 32u; ++e) out[e] = 0.0f;

        uint r2 = r0 + 16u, r3 = r0 + 24u;
        bool ok2 = r2 < cnt, ok3 = r3 < cnt;
        ulong o2 = ok2 ? ulong(b_tok[off + r2]) * dim : 0ul;
        ulong o3 = ok3 ? ulong(b_tok[off + r3]) * dim : 0ul;
        ulong so2 = o2 >> 6, so3 = o3 >> 6;

        for (uint g = (sg & 1u); g < ng; g += 2u) {
            ulong gb = ulong(strip) * ng + g;
            device const ushort *qg = q_all + gb * 512u + ch;
            ushort4 nw[4];
            #pragma unroll
            for (ushort j = 0u; j < 4u; ++j) {
                device const ushort *p = qg + (c.y + 8u * j) * 16u;
                nw[j] = ushort4(p[0], p[4], p[8], p[12]);
            }
            #pragma unroll
            for (ushort hk = 0u; hk < 2u; ++hk) {
                uint kc0 = g * 64u + hk * 32u + c.x;
                uint kc1 = kc0 + 16u;
                #pragma unroll
                for (ushort j = 0u; j < 4u; ++j) {
                    char4 w0 = m4_nibble_codes(nw[j][hk * 2u]);
                    char4 w1 = m4_nibble_codes(nw[j][hk * 2u + 1u]);
                    R[4u * j + 0u] = w0.x; R[4u * j + 1u] = w0.y; R[4u * j + 2u] = w0.z; R[4u * j + 3u] = w0.w;
                    R[16u + 4u * j + 0u] = w1.x; R[16u + 4u * j + 1u] = w1.y; R[16u + 4u * j + 2u] = w1.z; R[16u + 4u * j + 3u] = w1.w;
                }
                char4 a0 = ok0 ? *(device const char4 *)(codes + o0 + kc0) : char4(0);
                char4 a1 = ok1 ? *(device const char4 *)(codes + o1 + kc0) : char4(0);
                char4 b0 = ok0 ? *(device const char4 *)(codes + o0 + kc1) : char4(0);
                char4 b1 = ok1 ? *(device const char4 *)(codes + o1 + kc1) : char4(0);
                char4 c0 = ok2 ? *(device const char4 *)(codes + o2 + kc0) : char4(0);
                char4 c1 = ok3 ? *(device const char4 *)(codes + o3 + kc0) : char4(0);
                char4 d0 = ok2 ? *(device const char4 *)(codes + o2 + kc1) : char4(0);
                char4 d1 = ok3 ? *(device const char4 *)(codes + o3 + kc1) : char4(0);
                L[0] = a0.x; L[1] = a0.y; L[2] = a0.z; L[3] = a0.w;
                L[4] = a1.x; L[5] = a1.y; L[6] = a1.z; L[7] = a1.w;
                L[8] = b0.x; L[9] = b0.y; L[10] = b0.z; L[11] = b0.w;
                L[12] = b1.x; L[13] = b1.y; L[14] = b1.z; L[15] = b1.w;
                L[16] = c0.x; L[17] = c0.y; L[18] = c0.z; L[19] = c0.w;
                L[20] = c1.x; L[21] = c1.y; L[22] = c1.z; L[23] = c1.w;
                L[24] = d0.x; L[25] = d0.y; L[26] = d0.z; L[27] = d0.w;
                L[28] = d1.x; L[29] = d1.y; L[30] = d1.z; L[31] = d1.w;
                if (hk == 0u) ops.run(L, R, D); else opa.run(L, R, D);
            }
            device const half2 *dmg = dm_all + gb * 32u + c.x;
            half4 h0a = *(device const half4 *)(dmg);
            half4 h0b = *(device const half4 *)(dmg + 2u);
            half4 h1a = *(device const half4 *)(dmg + 16u);
            half4 h1b = *(device const half4 *)(dmg + 18u);
            float4 dv[2] = { float4(h0a.x, h0a.z, h0b.x, h0b.z), float4(h1a.x, h1a.z, h1b.x, h1b.z) };
            float4 mv[2] = { float4(h0a.y, h0a.w, h0b.y, h0b.w), float4(h1a.y, h1a.w, h1b.y, h1b.w) };
            float2 sv0[2] = { ok0 ? scales[so0 + g] : float2(0.0f), ok1 ? scales[so1 + g] : float2(0.0f) };
            float2 sv1[2] = { ok2 ? scales[so2 + g] : float2(0.0f), ok3 ? scales[so3 + g] : float2(0.0f) };
            #pragma unroll
            for (ushort h = 0u; h < 2u; ++h) {
                #pragma unroll
                for (ushort i = 0u; i < 2u; ++i) {
                    ushort b0 = h * 8u + i * 4u;
                    ushort b1 = 16u + b0;
                    float4 y0 = fma(dv[h] * sv0[i].x, float4(int4(D[b0], D[b0 + 1u], D[b0 + 2u], D[b0 + 3u])), mv[h] * sv0[i].y);
                    float4 y1 = fma(dv[h] * sv1[i].x, float4(int4(D[b1], D[b1 + 1u], D[b1 + 2u], D[b1 + 3u])), mv[h] * sv1[i].y);
                    out[b0] += y0.x; out[b0 + 1u] += y0.y; out[b0 + 2u] += y0.z; out[b0 + 3u] += y0.w;
                    out[b1] += y1.x; out[b1 + 1u] += y1.y; out[b1 + 2u] += y1.z; out[b1 + 3u] += y1.w;
                }
            }
        }
        #pragma unroll
        for (ushort e = 0u; e < 16u; ++e) red[sg][c.y + ((e >> 2) & 1u) * 8u][c.x + (e >> 3) * 16u + (e & 3u)] = out[e];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint col = n0 + lane;
        for (uint r = sg; r < 16u; r += 4u) {
            if (col < n_ff) {
                float gv = red[0][r][lane] + red[1][r][lane];
                float uv = red[2][r][lane] + red[3][r][lane];
                uint tok = b_tok[off + r];
                uint slot = b_slot[off + r];
                moe_act[(ulong(tok) * (topk + 1u) + slot) * n_ff + col] = m4_silu(gv) * uv;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (ushort e = 0u; e < 16u; ++e) red[sg][c.y + ((e >> 2) & 1u) * 8u][c.x + (e >> 3) * 16u + (e & 3u)] = out[16u + e];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint cnt1 = cnt - 16u;
        for (uint r = sg; r < cnt1; r += 4u) {
            if (col < n_ff) {
                float gv = red[0][r][lane] + red[1][r][lane];
                float uv = red[2][r][lane] + red[3][r][lane];
                uint tok = b_tok[off + 16u + r];
                uint slot = b_slot[off + 16u + r];
                moe_act[(ulong(tok) * (topk + 1u) + slot) * n_ff + col] = m4_silu(gv) * uv;
            }
        }
    }
}

kernel void mcpo_m4_i8_pf_moe_dn_q4a(
    constant uint *cfg [[buffer(0)]],
    device const uchar *w_dn_exps [[buffer(1)]],
    device const char *codes [[buffer(2)]],
    device const float2 *scales [[buffer(3)]],
    device const float *top_w [[buffer(4)]],
    device const uint *b_tok [[buffer(5)]],
    device const uint *b_slot [[buffer(6)]],
    device const uint4 *work_tiles [[buffer(7)]],
    device float *slot_out [[buffer(8)]],
    uint2 tg [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    uint dim = cfg[0], n_ff = cfg[1], topk = cfg[2];
    uint4 wt = work_tiles[tg.y];
    uint exp_id = wt.x, off = wt.y, cnt = wt.z;
    uint n0 = (tg.x * 4u + sg) * 32u;
    if (n0 >= dim) return;
    uint ng = n_ff >> 6;
    uint n_pad = (dim + 31u) & ~31u;
    uint strip = n0 >> 5;
    ulong exp_stride = ulong(n_pad) * (n_ff >> 1) + ulong(n_pad) * ng * 4u;
    device const uchar *wd = w_dn_exps + ulong(exp_id) * exp_stride;
    ushort2 c = m4_lane_at(lane);
    uint ch = c.x >> 2;
    device const ushort *q_all = (device const ushort *)wd;
    device const half2 *dm_all = (device const half2 *)(wd + ulong(n_pad) * (n_ff >> 1));

    uint r0 = c.y, r1 = r0 + 8u;
    bool ok0 = r0 < cnt, ok1 = r1 < cnt;
    ulong o0 = ok0 ? (ulong(b_tok[off + r0]) * (topk + 1u) + b_slot[off + r0]) * n_ff : 0ul;
    ulong o1 = ok1 ? (ulong(b_tok[off + r1]) * (topk + 1u) + b_slot[off + r1]) * n_ff : 0ul;
    ulong so0 = o0 >> 6, so1 = o1 >> 6;

    if (cnt <= 16u) {
        matmul2d<MCPO_M4_TILE_I8_16_SET, execution_simdgroup> ops;
        matmul2d<MCPO_M4_TILE_I8_16, execution_simdgroup> opa;
        auto L = ops.get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>();
        auto R = ops.get_right_input_cooperative_tensor<int8_t, int8_t, int32_t>();
        auto D = ops.get_destination_cooperative_tensor<decltype(L), decltype(R), int32_t>();
        float out[16];
        #pragma unroll
        for (ushort e = 0u; e < 16u; ++e) out[e] = 0.0f;

        for (uint g = 0u; g < ng; ++g) {
            ulong gb = ulong(strip) * ng + g;
            device const ushort *qg = q_all + gb * 512u + ch;
            ushort4 nw[4];
            #pragma unroll
            for (ushort j = 0u; j < 4u; ++j) {
                device const ushort *p = qg + (c.y + 8u * j) * 16u;
                nw[j] = ushort4(p[0], p[4], p[8], p[12]);
            }
            #pragma unroll
            for (ushort hk = 0u; hk < 2u; ++hk) {
                uint kc0 = g * 64u + hk * 32u + c.x;
                uint kc1 = kc0 + 16u;
                #pragma unroll
                for (ushort j = 0u; j < 4u; ++j) {
                    char4 w0 = m4_nibble_codes(nw[j][hk * 2u]);
                    char4 w1 = m4_nibble_codes(nw[j][hk * 2u + 1u]);
                    R[4u * j + 0u] = w0.x; R[4u * j + 1u] = w0.y; R[4u * j + 2u] = w0.z; R[4u * j + 3u] = w0.w;
                    R[16u + 4u * j + 0u] = w1.x; R[16u + 4u * j + 1u] = w1.y; R[16u + 4u * j + 2u] = w1.z; R[16u + 4u * j + 3u] = w1.w;
                }
                char4 a0 = ok0 ? *(device const char4 *)(codes + o0 + kc0) : char4(0);
                char4 a1 = ok1 ? *(device const char4 *)(codes + o1 + kc0) : char4(0);
                char4 b0 = ok0 ? *(device const char4 *)(codes + o0 + kc1) : char4(0);
                char4 b1 = ok1 ? *(device const char4 *)(codes + o1 + kc1) : char4(0);
                L[0] = a0.x; L[1] = a0.y; L[2] = a0.z; L[3] = a0.w;
                L[4] = a1.x; L[5] = a1.y; L[6] = a1.z; L[7] = a1.w;
                L[8] = b0.x; L[9] = b0.y; L[10] = b0.z; L[11] = b0.w;
                L[12] = b1.x; L[13] = b1.y; L[14] = b1.z; L[15] = b1.w;
                if (hk == 0u) ops.run(L, R, D); else opa.run(L, R, D);
            }
            device const half2 *dmg = dm_all + gb * 32u + c.x;
            half4 h0a = *(device const half4 *)(dmg);
            half4 h0b = *(device const half4 *)(dmg + 2u);
            half4 h1a = *(device const half4 *)(dmg + 16u);
            half4 h1b = *(device const half4 *)(dmg + 18u);
            float4 dv[2] = { float4(h0a.x, h0a.z, h0b.x, h0b.z), float4(h1a.x, h1a.z, h1b.x, h1b.z) };
            float4 mv[2] = { float4(h0a.y, h0a.w, h0b.y, h0b.w), float4(h1a.y, h1a.w, h1b.y, h1b.w) };
            float2 sv0[2] = { ok0 ? scales[so0 + g] : float2(0.0f), ok1 ? scales[so1 + g] : float2(0.0f) };
            #pragma unroll
            for (ushort h = 0u; h < 2u; ++h) {
                #pragma unroll
                for (ushort i = 0u; i < 2u; ++i) {
                    ushort b0 = h * 8u + i * 4u;
                    float4 y0 = fma(dv[h] * sv0[i].x, float4(int4(D[b0], D[b0 + 1u], D[b0 + 2u], D[b0 + 3u])), mv[h] * sv0[i].y);
                    out[b0] += y0.x; out[b0 + 1u] += y0.y; out[b0 + 2u] += y0.z; out[b0 + 3u] += y0.w;
                }
            }
        }
        #pragma unroll
        for (ushort e = 0u; e < 16u; ++e) {
            uint r = c.y + ((e >> 2) & 1u) * 8u;
            uint col = n0 + c.x + (e >> 3) * 16u + (e & 3u);
            if (r < cnt && col < dim) {
                uint tok = b_tok[off + r];
                uint slot = b_slot[off + r];
                ulong sidx = ulong(tok) * (topk + 1u) + slot;
                slot_out[sidx * dim + col] = out[e] * top_w[sidx];
            }
        }
    } else {
        matmul2d<MCPO_M4_TILE_I8_32_SET, execution_simdgroup> ops;
        matmul2d<MCPO_M4_TILE_I8_32, execution_simdgroup> opa;
        auto L = ops.get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>();
        auto R = ops.get_right_input_cooperative_tensor<int8_t, int8_t, int32_t>();
        auto D = ops.get_destination_cooperative_tensor<decltype(L), decltype(R), int32_t>();
        float out[32];
        #pragma unroll
        for (ushort e = 0u; e < 32u; ++e) out[e] = 0.0f;

        uint r2 = r0 + 16u, r3 = r0 + 24u;
        bool ok2 = r2 < cnt, ok3 = r3 < cnt;
        ulong o2 = ok2 ? (ulong(b_tok[off + r2]) * (topk + 1u) + b_slot[off + r2]) * n_ff : 0ul;
        ulong o3 = ok3 ? (ulong(b_tok[off + r3]) * (topk + 1u) + b_slot[off + r3]) * n_ff : 0ul;
        ulong so2 = o2 >> 6, so3 = o3 >> 6;

        for (uint g = 0u; g < ng; ++g) {
            ulong gb = ulong(strip) * ng + g;
            device const ushort *qg = q_all + gb * 512u + ch;
            ushort4 nw[4];
            #pragma unroll
            for (ushort j = 0u; j < 4u; ++j) {
                device const ushort *p = qg + (c.y + 8u * j) * 16u;
                nw[j] = ushort4(p[0], p[4], p[8], p[12]);
            }
            #pragma unroll
            for (ushort hk = 0u; hk < 2u; ++hk) {
                uint kc0 = g * 64u + hk * 32u + c.x;
                uint kc1 = kc0 + 16u;
                #pragma unroll
                for (ushort j = 0u; j < 4u; ++j) {
                    char4 w0 = m4_nibble_codes(nw[j][hk * 2u]);
                    char4 w1 = m4_nibble_codes(nw[j][hk * 2u + 1u]);
                    R[4u * j + 0u] = w0.x; R[4u * j + 1u] = w0.y; R[4u * j + 2u] = w0.z; R[4u * j + 3u] = w0.w;
                    R[16u + 4u * j + 0u] = w1.x; R[16u + 4u * j + 1u] = w1.y; R[16u + 4u * j + 2u] = w1.z; R[16u + 4u * j + 3u] = w1.w;
                }
                char4 a0 = ok0 ? *(device const char4 *)(codes + o0 + kc0) : char4(0);
                char4 a1 = ok1 ? *(device const char4 *)(codes + o1 + kc0) : char4(0);
                char4 b0 = ok0 ? *(device const char4 *)(codes + o0 + kc1) : char4(0);
                char4 b1 = ok1 ? *(device const char4 *)(codes + o1 + kc1) : char4(0);
                char4 c0 = ok2 ? *(device const char4 *)(codes + o2 + kc0) : char4(0);
                char4 c1 = ok3 ? *(device const char4 *)(codes + o3 + kc0) : char4(0);
                char4 d0 = ok2 ? *(device const char4 *)(codes + o2 + kc1) : char4(0);
                char4 d1 = ok3 ? *(device const char4 *)(codes + o3 + kc1) : char4(0);
                L[0] = a0.x; L[1] = a0.y; L[2] = a0.z; L[3] = a0.w;
                L[4] = a1.x; L[5] = a1.y; L[6] = a1.z; L[7] = a1.w;
                L[8] = b0.x; L[9] = b0.y; L[10] = b0.z; L[11] = b0.w;
                L[12] = b1.x; L[13] = b1.y; L[14] = b1.z; L[15] = b1.w;
                L[16] = c0.x; L[17] = c0.y; L[18] = c0.z; L[19] = c0.w;
                L[20] = c1.x; L[21] = c1.y; L[22] = c1.z; L[23] = c1.w;
                L[24] = d0.x; L[25] = d0.y; L[26] = d0.z; L[27] = d0.w;
                L[28] = d1.x; L[29] = d1.y; L[30] = d1.z; L[31] = d1.w;
                if (hk == 0u) ops.run(L, R, D); else opa.run(L, R, D);
            }
            device const half2 *dmg = dm_all + gb * 32u + c.x;
            half4 h0a = *(device const half4 *)(dmg);
            half4 h0b = *(device const half4 *)(dmg + 2u);
            half4 h1a = *(device const half4 *)(dmg + 16u);
            half4 h1b = *(device const half4 *)(dmg + 18u);
            float4 dv[2] = { float4(h0a.x, h0a.z, h0b.x, h0b.z), float4(h1a.x, h1a.z, h1b.x, h1b.z) };
            float4 mv[2] = { float4(h0a.y, h0a.w, h0b.y, h0b.w), float4(h1a.y, h1a.w, h1b.y, h1b.w) };
            float2 sv0[2] = { ok0 ? scales[so0 + g] : float2(0.0f), ok1 ? scales[so1 + g] : float2(0.0f) };
            float2 sv1[2] = { ok2 ? scales[so2 + g] : float2(0.0f), ok3 ? scales[so3 + g] : float2(0.0f) };
            #pragma unroll
            for (ushort h = 0u; h < 2u; ++h) {
                #pragma unroll
                for (ushort i = 0u; i < 2u; ++i) {
                    ushort b0 = h * 8u + i * 4u;
                    ushort b1 = 16u + b0;
                    float4 y0 = fma(dv[h] * sv0[i].x, float4(int4(D[b0], D[b0 + 1u], D[b0 + 2u], D[b0 + 3u])), mv[h] * sv0[i].y);
                    float4 y1 = fma(dv[h] * sv1[i].x, float4(int4(D[b1], D[b1 + 1u], D[b1 + 2u], D[b1 + 3u])), mv[h] * sv1[i].y);
                    out[b0] += y0.x; out[b0 + 1u] += y0.y; out[b0 + 2u] += y0.z; out[b0 + 3u] += y0.w;
                    out[b1] += y1.x; out[b1 + 1u] += y1.y; out[b1 + 2u] += y1.z; out[b1 + 3u] += y1.w;
                }
            }
        }
        #pragma unroll
        for (ushort e = 0u; e < 16u; ++e) {
            uint r = c.y + ((e >> 2) & 1u) * 8u;
            uint col = n0 + c.x + (e >> 3) * 16u + (e & 3u);
            if (col < dim) {
                if (r < cnt) {
                    uint tok = b_tok[off + r];
                    uint slot = b_slot[off + r];
                    ulong sidx = ulong(tok) * (topk + 1u) + slot;
                    slot_out[sidx * dim + col] = out[e] * top_w[sidx];
                }
                if ((r + 16u) < cnt) {
                    uint tok = b_tok[off + 16u + r];
                    uint slot = b_slot[off + 16u + r];
                    ulong sidx = ulong(tok) * (topk + 1u) + slot;
                    slot_out[sidx * dim + col] = out[16u + e] * top_w[sidx];
                }
            }
        }
    }
}
