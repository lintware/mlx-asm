#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

constant uint FC_EPILOGUE [[function_constant(0)]];

static inline half4 to_h4(half4 v) { return v; }
static inline half4 to_h4(bfloat4 v) { return half4(float4(v)); }
static inline float4 to_f4(half4 v) { return float4(v); }
static inline float4 to_f4(bfloat4 v) { return float4(v); }

template <typename T>
static inline vec<T, 4> from_f4(float4 v);
template <>
inline half4 from_f4<half>(float4 v) { return half4(v); }
template <>
inline bfloat4 from_f4<bfloat>(float4 v) { return bfloat4(v); }

template <typename T>
static inline T from_f1(float v);
template <>
inline half from_f1<half>(float v) { return half(v); }
template <>
inline bfloat from_f1<bfloat>(float v) { return bfloat(v); }

static inline float4 gelu_approx_f4(float4 v) {
    float4 c = 0.7978845608028654f * (v + 0.044715f * v * v * v);
    float4 g = 0.5f * v * (1.0f + tanh(c));
    return select(select(g, float4(0.0f), v < -10.0f), v, v > 10.0f);
}

static inline float silu_f(float v) {
    return v / (1.0f + exp(-v));
}

static inline half4 silu_h4(half4 h) {
    float4 v = float4(h);
    return half4(v / (1.0f + exp(-v)));
}

kernel void pixr_bf16_to_fp16(
    constant uint *cfg [[buffer(0)]],
    device const bfloat4 *src [[buffer(1)]],
    device half4 *dst [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    uint n4 = cfg[0];
    if (gid >= n4) return;
    dst[gid] = half4(float4(src[gid]));
}

kernel void pixr_bf16_to_q8_g32(
    constant uint *cfg [[buffer(0)]],
    device const bfloat *src [[buffer(1)]],
    device char *dst_q [[buffer(2)]],
    device half *dst_s [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint K = cfg[0], N = cfg[1];
    uint nb = K >> 5;
    uint b = gid.x, row = gid.y;
    if (b >= nb || row >= N) return;
    device const bfloat *p = src + ulong(row) * K + (b << 5);
    float vals[32];
    float amax = 0.0f;
    #pragma clang loop unroll(full)
    for (uint i = 0; i < 32u; ++i) {
        float v = float(p[i]);
        vals[i] = v;
        amax = max(amax, fabs(v));
    }
    float d = amax / 127.0f;
    float inv = d > 0.0f ? (127.0f / amax) : 0.0f;
    dst_s[ulong(row) * nb + b] = half(d);
    device char *q = dst_q + ulong(row) * K + (b << 5);
    #pragma clang loop unroll(full)
    for (uint i = 0; i < 32u; ++i) {
        q[i] = char(clamp(int(rint(vals[i] * inv)), -127, 127));
    }
}

template <typename T>
static inline void pixr_gemm_epilogue(
    threadgroup float *sc,
    thread simdgroup_matrix<float, 8, 8> mc[16],
    device const float *Bias,
    device const T *Residual,
    device const T *Gate,
    device T *C,
    uint M, uint N, uint m0, uint n0, uint frame_tokens, uint split_n,
    uint sgr, uint sgc, uint r_a, uint q_a)
{
    uint cb = q_a * 16u;
    for (uint hm = 0; hm < 2u; ++hm) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sgr == hm) {
            #pragma clang loop unroll(full)
            for (uint i = 0; i < 4u; ++i) {
                #pragma clang loop unroll(full)
                for (uint j = 0; j < 4u; ++j) {
                    simdgroup_store(mc[i * 4u + j], sc + (i * 8u) * 64u + sgc * 32u + j * 8u, 64, 0, false);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint r = m0 + hm * 32u + r_a;
        if (r < M) {
            threadgroup const float4 *sp = (threadgroup const float4 *)(sc + r_a * 64u + cb);
            device const float4 *bp = (device const float4 *)(Bias + n0 + cb);
            float4 v0 = sp[0] + bp[0];
            float4 v1 = sp[1] + bp[1];
            float4 v2 = sp[2] + bp[2];
            float4 v3 = sp[3] + bp[3];
            if (FC_EPILOGUE == 1u) {
                v0 = gelu_approx_f4(v0);
                v1 = gelu_approx_f4(v1);
                v2 = gelu_approx_f4(v2);
                v3 = gelu_approx_f4(v3);
            } else if (FC_EPILOGUE == 2u) {
                ulong roff = ulong(r) * N + n0 + cb;
                ulong goff = ulong(r / frame_tokens) * N + n0 + cb;
                device const vec<T, 4> *rp = (device const vec<T, 4> *)(Residual + roff);
                device const vec<T, 4> *gp = (device const vec<T, 4> *)(Gate + goff);
                v0 = fma(v0, to_f4(gp[0]), to_f4(rp[0]));
                v1 = fma(v1, to_f4(gp[1]), to_f4(rp[1]));
                v2 = fma(v2, to_f4(gp[2]), to_f4(rp[2]));
                v3 = fma(v3, to_f4(gp[3]), to_f4(rp[3]));
            }
            ulong dst_off;
            if (FC_EPILOGUE == 3u) {
                uint part = n0 / split_n;
                uint cloc = (n0 - part * split_n) + cb;
                dst_off = (ulong(part) * M + ulong(r)) * split_n + cloc;
            } else {
                dst_off = ulong(r) * N + n0 + cb;
            }
            device vec<T, 4> *dp = (device vec<T, 4> *)(C + dst_off);
            dp[0] = from_f4<T>(v0);
            dp[1] = from_f4<T>(v1);
            dp[2] = from_f4<T>(v2);
            dp[3] = from_f4<T>(v3);
        }
    }
}

static inline uint2 swizzle_mn(uint2 tgpig, uint M, uint N) {
    uint n_tiles = N >> 6;
    uint m_tiles = (M + 63u) >> 6;
    uint tile_id = tgpig.y * n_tiles + tgpig.x;
    uint strip_tiles = m_tiles << 3;
    uint strip = tile_id / strip_tiles;
    uint rem = tile_id - strip * strip_tiles;
    uint sw = min(8u, n_tiles - (strip << 3));
    uint m_tile = rem / sw;
    uint n_tile = (strip << 3) + (rem - m_tile * sw);
    return uint2(m_tile << 6, n_tile << 6);
}

template <typename AT, typename WT>
kernel void pixr_gemm_dense_t(
    constant uint *cfg [[buffer(0)]],
    device const AT *A [[buffer(1)]],
    device const WT *W [[buffer(2)]],
    device const float *Bias [[buffer(3)]],
    device const AT *Residual [[buffer(4)]],
    device const AT *Gate [[buffer(5)]],
    device AT *C [[buffer(6)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd [[simdgroup_index_in_threadgroup]])
{
    uint M = cfg[0], N = cfg[1], K = cfg[2], frame_tokens = cfg[3], split_n = cfg[4];
    uint2 mn = swizzle_mn(tgpig, M, N);
    uint m0 = mn.x, n0 = mn.y;
    uint sgr = simd >> 1, sgc = simd & 1u;

    uint r_w = tid >> 1, hi_w = tid & 1u;
    uint in_w = r_w >> 3, lr_w = r_w & 7u;
    uint r_a = tid >> 2, q_a = tid & 3u;
    uint im0 = r_a >> 3, im1 = im0 + 4u, ly_a = r_a & 7u;
    bool ok0 = (m0 + r_a < M), ok1 = (m0 + r_a + 32u < M);

    simdgroup_matrix<float, 8, 8> mc[16];
    #pragma clang loop unroll(full)
    for (uint i = 0; i < 16u; ++i) mc[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    threadgroup float smem[2048];
    threadgroup half *sa = (threadgroup half *)smem;
    threadgroup half *sb = sa + 64u * 32u;
    threadgroup half4 *sb_base = (threadgroup half4 *)(sb + (hi_w * 16u + in_w) * 64u + lr_w * 8u);
    threadgroup half4 *sa0 = (threadgroup half4 *)(sa + (q_a * 8u + im0) * 64u + ly_a * 8u);
    threadgroup half4 *sa1 = (threadgroup half4 *)(sa + (q_a * 8u + im1) * 64u + ly_a * 8u);

    for (uint k0 = 0; k0 < K; k0 += 32u) {
        device const vec<WT, 4> *wp = (device const vec<WT, 4> *)(W + ulong(n0 + r_w) * K + k0 + hi_w * 16u);
        half4 w0 = to_h4(wp[0]), w1 = to_h4(wp[1]), w2 = to_h4(wp[2]), w3 = to_h4(wp[3]);
        half4 a0a = half4(0.0h), a0b = half4(0.0h), a1a = half4(0.0h), a1b = half4(0.0h);
        if (ok0) {
            device const vec<AT, 4> *ap = (device const vec<AT, 4> *)(A + ulong(m0 + r_a) * K + k0 + q_a * 8u);
            a0a = to_h4(ap[0]); a0b = to_h4(ap[1]);
        }
        if (ok1) {
            device const vec<AT, 4> *ap = (device const vec<AT, 4> *)(A + ulong(m0 + r_a + 32u) * K + k0 + q_a * 8u);
            a1a = to_h4(ap[0]); a1b = to_h4(ap[1]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        sb_base[0] = w0; sb_base[1] = w1;
        sb_base[128] = w2; sb_base[129] = w3;
        sa0[0] = a0a; sa0[1] = a0b;
        sa1[0] = a1a; sa1[1] = a1b;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        threadgroup const half *pa = sa + sgr * 256u;
        threadgroup const half *pb = sb + sgc * 256u;
        #pragma clang loop unroll(full)
        for (uint ik = 0; ik < 4u; ++ik) {
            simdgroup_matrix<half, 8, 8> ma[4], mb[4];
            #pragma clang loop unroll(full)
            for (uint j = 0; j < 4u; ++j) simdgroup_load(mb[j], pb + j * 64u, 8, 0, true);
            #pragma clang loop unroll(full)
            for (uint i = 0; i < 4u; ++i) simdgroup_load(ma[i], pa + i * 64u, 8, 0, false);
            #pragma clang loop unroll(full)
            for (uint i = 0; i < 4u; ++i) {
                #pragma clang loop unroll(full)
                for (uint j = 0; j < 4u; ++j) {
                    simdgroup_multiply_accumulate(mc[i * 4u + j], ma[i], mb[j], mc[i * 4u + j]);
                }
            }
            pa += 512u; pb += 512u;
        }
    }
    pixr_gemm_epilogue<AT>(smem, mc, Bias, Residual, Gate, C, M, N, m0, n0, frame_tokens, split_n, sgr, sgc, r_a, q_a);
}

template [[host_name("pixr_gemm_fp16_f16")]]
kernel void pixr_gemm_dense_t<half, half>(
    constant uint *, device const half *, device const half *, device const float *,
    device const half *, device const half *, device half *, uint2, uint, uint);

template [[host_name("pixr_gemm_bf16_bf16")]]
kernel void pixr_gemm_dense_t<bfloat, bfloat>(
    constant uint *, device const bfloat *, device const bfloat *, device const float *,
    device const bfloat *, device const bfloat *, device bfloat *, uint2, uint, uint);

template <typename AT>
kernel void pixr_gemm_q8g32_t(
    constant uint *cfg [[buffer(0)]],
    device const AT *A [[buffer(1)]],
    device const char *Wq [[buffer(2)]],
    device const half *Ws [[buffer(3)]],
    device const float *Bias [[buffer(4)]],
    device const AT *Residual [[buffer(5)]],
    device const AT *Gate [[buffer(6)]],
    device AT *C [[buffer(7)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd [[simdgroup_index_in_threadgroup]])
{
    uint M = cfg[0], N = cfg[1], K = cfg[2], frame_tokens = cfg[3], split_n = cfg[4];
    uint2 mn = swizzle_mn(tgpig, M, N);
    uint m0 = mn.x, n0 = mn.y;
    uint nb = K >> 5;
    uint sgr = simd >> 1, sgc = simd & 1u;

    uint r_w = tid >> 1, hi_w = tid & 1u;
    uint in_w = r_w >> 3, lr_w = r_w & 7u;
    uint r_a = tid >> 2, q_a = tid & 3u;
    uint im0 = r_a >> 3, im1 = im0 + 4u, ly_a = r_a & 7u;
    bool ok0 = (m0 + r_a < M), ok1 = (m0 + r_a + 32u < M);

    simdgroup_matrix<float, 8, 8> mc[16];
    #pragma clang loop unroll(full)
    for (uint i = 0; i < 16u; ++i) mc[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    threadgroup float smem[2048];
    threadgroup half *sa = (threadgroup half *)smem;
    threadgroup half *sb = sa + 64u * 32u;
    threadgroup half4 *sb_base = (threadgroup half4 *)(sb + (hi_w * 16u + in_w) * 64u + lr_w * 8u);
    threadgroup half4 *sa0 = (threadgroup half4 *)(sa + (q_a * 8u + im0) * 64u + ly_a * 8u);
    threadgroup half4 *sa1 = (threadgroup half4 *)(sa + (q_a * 8u + im1) * 64u + ly_a * 8u);

    for (uint b = 0; b < nb; ++b) {
        half d = Ws[ulong(n0 + r_w) * nb + b];
        uint4 qu = *(device const uint4 *)(Wq + ulong(n0 + r_w) * K + (b << 5) + hi_w * 16u);
        half4 w0 = half4(as_type<char4>(qu.x)) * d;
        half4 w1 = half4(as_type<char4>(qu.y)) * d;
        half4 w2 = half4(as_type<char4>(qu.z)) * d;
        half4 w3 = half4(as_type<char4>(qu.w)) * d;
        half4 a0a = half4(0.0h), a0b = half4(0.0h), a1a = half4(0.0h), a1b = half4(0.0h);
        if (ok0) {
            device const vec<AT, 4> *ap = (device const vec<AT, 4> *)(A + ulong(m0 + r_a) * K + (b << 5) + q_a * 8u);
            a0a = to_h4(ap[0]); a0b = to_h4(ap[1]);
        }
        if (ok1) {
            device const vec<AT, 4> *ap = (device const vec<AT, 4> *)(A + ulong(m0 + r_a + 32u) * K + (b << 5) + q_a * 8u);
            a1a = to_h4(ap[0]); a1b = to_h4(ap[1]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        sb_base[0] = w0; sb_base[1] = w1;
        sb_base[128] = w2; sb_base[129] = w3;
        sa0[0] = a0a; sa0[1] = a0b;
        sa1[0] = a1a; sa1[1] = a1b;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        threadgroup const half *pa = sa + sgr * 256u;
        threadgroup const half *pb = sb + sgc * 256u;
        #pragma clang loop unroll(full)
        for (uint ik = 0; ik < 4u; ++ik) {
            simdgroup_matrix<half, 8, 8> ma[4], mb[4];
            #pragma clang loop unroll(full)
            for (uint j = 0; j < 4u; ++j) simdgroup_load(mb[j], pb + j * 64u, 8, 0, true);
            #pragma clang loop unroll(full)
            for (uint i = 0; i < 4u; ++i) simdgroup_load(ma[i], pa + i * 64u, 8, 0, false);
            #pragma clang loop unroll(full)
            for (uint i = 0; i < 4u; ++i) {
                #pragma clang loop unroll(full)
                for (uint j = 0; j < 4u; ++j) {
                    simdgroup_multiply_accumulate(mc[i * 4u + j], ma[i], mb[j], mc[i * 4u + j]);
                }
            }
            pa += 512u; pb += 512u;
        }
    }
    pixr_gemm_epilogue<AT>(smem, mc, Bias, Residual, Gate, C, M, N, m0, n0, frame_tokens, split_n, sgr, sgc, r_a, q_a);
}

template [[host_name("pixr_gemm_q8g32_f16")]]
kernel void pixr_gemm_q8g32_t<half>(
    constant uint *, device const half *, device const char *, device const half *,
    device const float *, device const half *, device const half *, device half *, uint2, uint, uint);

template [[host_name("pixr_gemm_q8g32_bf16")]]
kernel void pixr_gemm_q8g32_t<bfloat>(
    constant uint *, device const bfloat *, device const char *, device const half *,
    device const float *, device const bfloat *, device const bfloat *, device bfloat *, uint2, uint, uint);

template <typename AT>
kernel void pixr_gemm_q8mlx_t(
    constant uint *cfg [[buffer(0)]],
    device const AT *A [[buffer(1)]],
    device const uchar *Wq [[buffer(2)]],
    device const half *Ws [[buffer(3)]],
    device const half *Wb [[buffer(4)]],
    device const float *Bias [[buffer(5)]],
    device const AT *Residual [[buffer(6)]],
    device const AT *Gate [[buffer(7)]],
    device AT *C [[buffer(8)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd [[simdgroup_index_in_threadgroup]])
{
    uint M = cfg[0], N = cfg[1], K = cfg[2], frame_tokens = cfg[3], split_n = cfg[4];
    uint2 mn = swizzle_mn(tgpig, M, N);
    uint m0 = mn.x, n0 = mn.y;
    uint nb = K >> 5;
    uint ng = K >> 6;
    uint sgr = simd >> 1, sgc = simd & 1u;

    uint r_w = tid >> 1, hi_w = tid & 1u;
    uint in_w = r_w >> 3, lr_w = r_w & 7u;
    uint r_a = tid >> 2, q_a = tid & 3u;
    uint im0 = r_a >> 3, im1 = im0 + 4u, ly_a = r_a & 7u;
    bool ok0 = (m0 + r_a < M), ok1 = (m0 + r_a + 32u < M);

    simdgroup_matrix<float, 8, 8> mc[16];
    #pragma clang loop unroll(full)
    for (uint i = 0; i < 16u; ++i) mc[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    threadgroup float smem[2048];
    threadgroup half *sa = (threadgroup half *)smem;
    threadgroup half *sb = sa + 64u * 32u;
    threadgroup half4 *sb_base = (threadgroup half4 *)(sb + (hi_w * 16u + in_w) * 64u + lr_w * 8u);
    threadgroup half4 *sa0 = (threadgroup half4 *)(sa + (q_a * 8u + im0) * 64u + ly_a * 8u);
    threadgroup half4 *sa1 = (threadgroup half4 *)(sa + (q_a * 8u + im1) * 64u + ly_a * 8u);

    for (uint b = 0; b < nb; ++b) {
        ulong gidx = ulong(n0 + r_w) * ng + (b >> 1);
        half sc = Ws[gidx];
        half bi = Wb[gidx];
        uint4 qu = *(device const uint4 *)(Wq + ulong(n0 + r_w) * K + (b << 5) + hi_w * 16u);
        half4 w0 = fma(half4(as_type<uchar4>(qu.x)), sc, bi);
        half4 w1 = fma(half4(as_type<uchar4>(qu.y)), sc, bi);
        half4 w2 = fma(half4(as_type<uchar4>(qu.z)), sc, bi);
        half4 w3 = fma(half4(as_type<uchar4>(qu.w)), sc, bi);
        half4 a0a = half4(0.0h), a0b = half4(0.0h), a1a = half4(0.0h), a1b = half4(0.0h);
        if (ok0) {
            device const vec<AT, 4> *ap = (device const vec<AT, 4> *)(A + ulong(m0 + r_a) * K + (b << 5) + q_a * 8u);
            a0a = to_h4(ap[0]); a0b = to_h4(ap[1]);
        }
        if (ok1) {
            device const vec<AT, 4> *ap = (device const vec<AT, 4> *)(A + ulong(m0 + r_a + 32u) * K + (b << 5) + q_a * 8u);
            a1a = to_h4(ap[0]); a1b = to_h4(ap[1]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        sb_base[0] = w0; sb_base[1] = w1;
        sb_base[128] = w2; sb_base[129] = w3;
        sa0[0] = a0a; sa0[1] = a0b;
        sa1[0] = a1a; sa1[1] = a1b;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        threadgroup const half *pa = sa + sgr * 256u;
        threadgroup const half *pb = sb + sgc * 256u;
        #pragma clang loop unroll(full)
        for (uint ik = 0; ik < 4u; ++ik) {
            simdgroup_matrix<half, 8, 8> ma[4], mb[4];
            #pragma clang loop unroll(full)
            for (uint j = 0; j < 4u; ++j) simdgroup_load(mb[j], pb + j * 64u, 8, 0, true);
            #pragma clang loop unroll(full)
            for (uint i = 0; i < 4u; ++i) simdgroup_load(ma[i], pa + i * 64u, 8, 0, false);
            #pragma clang loop unroll(full)
            for (uint i = 0; i < 4u; ++i) {
                #pragma clang loop unroll(full)
                for (uint j = 0; j < 4u; ++j) {
                    simdgroup_multiply_accumulate(mc[i * 4u + j], ma[i], mb[j], mc[i * 4u + j]);
                }
            }
            pa += 512u; pb += 512u;
        }
    }
    pixr_gemm_epilogue<AT>(smem, mc, Bias, Residual, Gate, C, M, N, m0, n0, frame_tokens, split_n, sgr, sgc, r_a, q_a);
}

template [[host_name("pixr_gemm_q8mlx_f16")]]
kernel void pixr_gemm_q8mlx_t<half>(
    constant uint *, device const half *, device const uchar *, device const half *,
    device const half *, device const float *, device const half *, device const half *, device half *, uint2, uint, uint);

template [[host_name("pixr_gemm_q8mlx_bf16")]]
kernel void pixr_gemm_q8mlx_t<bfloat>(
    constant uint *, device const bfloat *, device const uchar *, device const half *,
    device const half *, device const float *, device const bfloat *, device const bfloat *, device bfloat *, uint2, uint, uint);

template <typename AT, typename WT>
kernel void pixr_gemm_dense_k16_t(
    constant uint *cfg [[buffer(0)]],
    device const AT *A [[buffer(1)]],
    device const WT *W [[buffer(2)]],
    device const float *Bias [[buffer(3)]],
    device const AT *Residual [[buffer(4)]],
    device const AT *Gate [[buffer(5)]],
    device AT *C [[buffer(6)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd [[simdgroup_index_in_threadgroup]])
{
    uint M = cfg[0], N = cfg[1], K = cfg[2], frame_tokens = cfg[3], split_n = cfg[4];
    uint2 mn = swizzle_mn(tgpig, M, N);
    uint m0 = mn.x, n0 = mn.y;
    uint sgr = simd >> 1, sgc = simd & 1u;

    uint row_t = tid >> 1, k_half = tid & 1u;
    uint blk_t = row_t >> 3, sub_t = row_t & 7u;
    bool ok_a = (m0 + row_t < M);

    simdgroup_matrix<float, 8, 8> mc[16];
    #pragma clang loop unroll(full)
    for (uint i = 0; i < 16u; ++i) mc[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    threadgroup float smem[1024];
    threadgroup half *sa = (threadgroup half *)smem;
    threadgroup half *sb = sa + 64u * 16u;
    threadgroup half4 *sa_p = (threadgroup half4 *)(sa + (k_half * 8u + blk_t) * 64u + sub_t * 8u);
    threadgroup half4 *sb_p = (threadgroup half4 *)(sb + (k_half * 8u + blk_t) * 64u + sub_t * 8u);

    for (uint k0 = 0; k0 < K; k0 += 16u) {
        device const vec<WT, 4> *wp = (device const vec<WT, 4> *)(W + ulong(n0 + row_t) * K + k0 + k_half * 8u);
        half4 w0 = to_h4(wp[0]), w1 = to_h4(wp[1]);
        half4 a0 = half4(0.0h), a1 = half4(0.0h);
        if (ok_a) {
            device const vec<AT, 4> *ap = (device const vec<AT, 4> *)(A + ulong(m0 + row_t) * K + k0 + k_half * 8u);
            a0 = to_h4(ap[0]); a1 = to_h4(ap[1]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        sb_p[0] = w0; sb_p[1] = w1;
        sa_p[0] = a0; sa_p[1] = a1;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        threadgroup const half *pa = sa + sgr * 256u;
        threadgroup const half *pb = sb + sgc * 256u;
        #pragma clang loop unroll(full)
        for (uint ik = 0; ik < 2u; ++ik) {
            simdgroup_matrix<half, 8, 8> ma[4], mb[4];
            simdgroup_barrier(mem_flags::mem_none);
            #pragma clang loop unroll(full)
            for (uint j = 0; j < 4u; ++j) simdgroup_load(mb[j], pb + j * 64u, 8, 0, true);
            simdgroup_barrier(mem_flags::mem_none);
            #pragma clang loop unroll(full)
            for (uint i = 0; i < 4u; ++i) simdgroup_load(ma[i], pa + i * 64u, 8, 0, false);
            simdgroup_barrier(mem_flags::mem_none);
            #pragma clang loop unroll(full)
            for (uint i = 0; i < 4u; ++i) {
                #pragma clang loop unroll(full)
                for (uint j = 0; j < 4u; ++j) {
                    simdgroup_multiply_accumulate(mc[i * 4u + j], ma[i], mb[j], mc[i * 4u + j]);
                }
            }
            pa += 512u; pb += 512u;
        }
    }
    uint r_sub = tid >> 3, c_grp = tid & 7u;
    uint cb = c_grp * 8u;
    for (uint qm = 0; qm < 4u; ++qm) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sgr == (qm >> 1)) {
            uint i0 = (qm & 1u) * 2u;
            #pragma clang loop unroll(full)
            for (uint i = 0; i < 2u; ++i) {
                #pragma clang loop unroll(full)
                for (uint j = 0; j < 4u; ++j) {
                    simdgroup_store(mc[(i0 + i) * 4u + j], smem + (i * 8u) * 64u + sgc * 32u + j * 8u, 64, 0, false);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint r = m0 + qm * 16u + r_sub;
        if (r < M) {
            threadgroup const float4 *sp = (threadgroup const float4 *)(smem + r_sub * 64u + cb);
            device const float4 *bp = (device const float4 *)(Bias + n0 + cb);
            float4 v0 = sp[0] + bp[0];
            float4 v1 = sp[1] + bp[1];
            if (FC_EPILOGUE == 1u) {
                v0 = gelu_approx_f4(v0);
                v1 = gelu_approx_f4(v1);
            } else if (FC_EPILOGUE == 2u) {
                ulong roff = ulong(r) * N + n0 + cb;
                ulong goff = ulong(r / frame_tokens) * N + n0 + cb;
                device const vec<AT, 4> *rp = (device const vec<AT, 4> *)(Residual + roff);
                device const vec<AT, 4> *gp = (device const vec<AT, 4> *)(Gate + goff);
                v0 = fma(v0, to_f4(gp[0]), to_f4(rp[0]));
                v1 = fma(v1, to_f4(gp[1]), to_f4(rp[1]));
            }
            ulong dst_off;
            if (FC_EPILOGUE == 3u) {
                uint part = n0 / split_n;
                uint cloc = (n0 - part * split_n) + cb;
                dst_off = (ulong(part) * M + ulong(r)) * split_n + cloc;
            } else {
                dst_off = ulong(r) * N + n0 + cb;
            }
            device vec<AT, 4> *dp = (device vec<AT, 4> *)(C + dst_off);
            dp[0] = from_f4<AT>(v0);
            dp[1] = from_f4<AT>(v1);
        }
    }
}

template [[host_name("pixr_gemm_fp16_k16_f16")]]
kernel void pixr_gemm_dense_k16_t<half, half>(
    constant uint *, device const half *, device const half *, device const float *,
    device const half *, device const half *, device half *, uint2, uint, uint);

template [[host_name("pixr_gemm_bf16_k16_bf16")]]
kernel void pixr_gemm_dense_k16_t<bfloat, bfloat>(
    constant uint *, device const bfloat *, device const bfloat *, device const float *,
    device const bfloat *, device const bfloat *, device bfloat *, uint2, uint, uint);

template <typename T>
kernel void pixr_add_mod_t(
    constant uint *cfg [[buffer(0)]],
    device const T *block_mod [[buffer(1)]],
    device const T *time_mod [[buffer(2)]],
    device T *out_mod [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    uint F = cfg[0], D = cfg[1];
    uint total = 6u * F * D;
    if (gid >= total) return;
    uint slot = gid / (F * D);
    uint rem = gid - slot * (F * D);
    uint f = rem / D;
    uint c = rem - f * D;
    float v = float(block_mod[slot * D + c]) + float(time_mod[(f * 6u + slot) * D + c]);
    out_mod[gid] = from_f1<T>(v);
}

template [[host_name("pixr_add_mod_f16")]]
kernel void pixr_add_mod_t<half>(constant uint *, device const half *, device const half *, device half *, uint);
template [[host_name("pixr_add_mod_bf16")]]
kernel void pixr_add_mod_t<bfloat>(constant uint *, device const bfloat *, device const bfloat *, device bfloat *, uint);

template <typename T>
kernel void pixr_adaln_t(
    constant uint *cfg [[buffer(0)]],
    device const T *x [[buffer(1)]],
    device const T *shift [[buffer(2)]],
    device const T *scale [[buffer(3)]],
    device T *out [[buffer(4)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd [[simdgroup_index_in_threadgroup]])
{
    uint frame_tokens = cfg[0], D = cfg[1];
    uint spans = D >> 10;
    ulong base = ulong(row) * ulong(D >> 3);
    threadgroup float sum_tg[4], sq_tg[4];
    float vals[32];
    float s1 = 0.0f, s2 = 0.0f;
    for (uint i = 0; i < spans; ++i) {
        uint c8 = tid + i * 128u;
        device const vec<T, 4> *xp = (device const vec<T, 4> *)(x + (base + c8) * 8ul);
        float4 a = to_f4(xp[0]), b = to_f4(xp[1]);
        vals[i * 8u + 0u] = a.x; vals[i * 8u + 1u] = a.y; vals[i * 8u + 2u] = a.z; vals[i * 8u + 3u] = a.w;
        vals[i * 8u + 4u] = b.x; vals[i * 8u + 5u] = b.y; vals[i * 8u + 6u] = b.z; vals[i * 8u + 7u] = b.w;
        s1 += (a.x + a.y) + (a.z + a.w) + (b.x + b.y) + (b.z + b.w);
        s2 += dot(a, a) + dot(b, b);
    }
    s1 = simd_sum(s1);
    s2 = simd_sum(s2);
    if (lane == 0u) { sum_tg[simd] = s1; sq_tg[simd] = s2; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mean = ((sum_tg[0] + sum_tg[1]) + (sum_tg[2] + sum_tg[3])) / float(D);
    float squares = (sq_tg[0] + sq_tg[1]) + (sq_tg[2] + sq_tg[3]);
    float inv = rsqrt(max(squares / float(D) - mean * mean, 0.0f) + 1e-6f);
    ulong at = ulong(row / frame_tokens) * ulong(D);
    for (uint i = 0; i < spans; ++i) {
        uint c8 = tid + i * 128u;
        ulong co = at + ulong(c8 * 8u);
        device const vec<T, 4> *scp = (device const vec<T, 4> *)(scale + co);
        device const vec<T, 4> *shp = (device const vec<T, 4> *)(shift + co);
        float4 va(vals[i * 8u + 0u], vals[i * 8u + 1u], vals[i * 8u + 2u], vals[i * 8u + 3u]);
        float4 vb(vals[i * 8u + 4u], vals[i * 8u + 5u], vals[i * 8u + 6u], vals[i * 8u + 7u]);
        float4 oa = fma((va - mean) * inv, 1.0f + to_f4(scp[0]), to_f4(shp[0]));
        float4 ob = fma((vb - mean) * inv, 1.0f + to_f4(scp[1]), to_f4(shp[1]));
        device vec<T, 4> *op = (device vec<T, 4> *)(out + (base + c8) * 8ul);
        op[0] = from_f4<T>(oa);
        op[1] = from_f4<T>(ob);
    }
}

template [[host_name("pixr_adaln_f16")]]
kernel void pixr_adaln_t<half>(constant uint *, device const half *, device const half *, device const half *, device half *, uint, uint, uint, uint);
template [[host_name("pixr_adaln_bf16")]]
kernel void pixr_adaln_t<bfloat>(constant uint *, device const bfloat *, device const bfloat *, device const bfloat *, device bfloat *, uint, uint, uint, uint);

template <typename T>
kernel void pixr_gated_add_norm_t(
    constant uint *cfg [[buffer(0)]],
    device const T *x [[buffer(1)]],
    device const T *y [[buffer(2)]],
    device const T *gate [[buffer(3)]],
    device const T *weight [[buffer(4)]],
    device const T *bias [[buffer(5)]],
    device T *sum_out [[buffer(6)]],
    device T *norm_out [[buffer(7)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd [[simdgroup_index_in_threadgroup]])
{
    uint frame_tokens = cfg[0], D = cfg[1];
    uint spans = D >> 10;
    ulong base = ulong(row) * ulong(D >> 3);
    ulong gate_at = ulong(row / frame_tokens) * ulong(D);
    threadgroup float sum_tg[4], sq_tg[4];
    float vals[32];
    float s1 = 0.0f, s2 = 0.0f;
    for (uint i = 0; i < spans; ++i) {
        uint c8 = tid + i * 128u;
        ulong off = (base + c8) * 8ul;
        device const vec<T, 4> *xp = (device const vec<T, 4> *)(x + off);
        device const vec<T, 4> *yp = (device const vec<T, 4> *)(y + off);
        device const vec<T, 4> *gp = (device const vec<T, 4> *)(gate + gate_at + ulong(c8 * 8u));
        vec<T, 4> sa_t = from_f4<T>(fma(to_f4(yp[0]), to_f4(gp[0]), to_f4(xp[0])));
        vec<T, 4> sb_t = from_f4<T>(fma(to_f4(yp[1]), to_f4(gp[1]), to_f4(xp[1])));
        device vec<T, 4> *sp = (device vec<T, 4> *)(sum_out + off);
        sp[0] = sa_t; sp[1] = sb_t;
        float4 a = to_f4(sa_t), b = to_f4(sb_t);
        vals[i * 8u + 0u] = a.x; vals[i * 8u + 1u] = a.y; vals[i * 8u + 2u] = a.z; vals[i * 8u + 3u] = a.w;
        vals[i * 8u + 4u] = b.x; vals[i * 8u + 5u] = b.y; vals[i * 8u + 6u] = b.z; vals[i * 8u + 7u] = b.w;
        s1 += (a.x + a.y) + (a.z + a.w) + (b.x + b.y) + (b.z + b.w);
        s2 += dot(a, a) + dot(b, b);
    }
    s1 = simd_sum(s1);
    s2 = simd_sum(s2);
    if (lane == 0u) { sum_tg[simd] = s1; sq_tg[simd] = s2; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mean = ((sum_tg[0] + sum_tg[1]) + (sum_tg[2] + sum_tg[3])) / float(D);
    float squares = (sq_tg[0] + sq_tg[1]) + (sq_tg[2] + sq_tg[3]);
    float inv = rsqrt(max(squares / float(D) - mean * mean, 0.0f) + 1e-6f);
    for (uint i = 0; i < spans; ++i) {
        uint c8 = tid + i * 128u;
        device const vec<T, 4> *wp = (device const vec<T, 4> *)(weight + c8 * 8u);
        device const vec<T, 4> *bp = (device const vec<T, 4> *)(bias + c8 * 8u);
        float4 va(vals[i * 8u + 0u], vals[i * 8u + 1u], vals[i * 8u + 2u], vals[i * 8u + 3u]);
        float4 vb(vals[i * 8u + 4u], vals[i * 8u + 5u], vals[i * 8u + 6u], vals[i * 8u + 7u]);
        float4 oa = fma((va - mean) * inv, to_f4(wp[0]), to_f4(bp[0]));
        float4 ob = fma((vb - mean) * inv, to_f4(wp[1]), to_f4(bp[1]));
        device vec<T, 4> *op = (device vec<T, 4> *)(norm_out + (base + c8) * 8ul);
        op[0] = from_f4<T>(oa);
        op[1] = from_f4<T>(ob);
    }
}

template [[host_name("pixr_gated_add_norm_f16")]]
kernel void pixr_gated_add_norm_t<half>(
    constant uint *, device const half *, device const half *, device const half *,
    device const half *, device const half *, device half *, device half *, uint, uint, uint, uint);
template [[host_name("pixr_gated_add_norm_bf16")]]
kernel void pixr_gated_add_norm_t<bfloat>(
    constant uint *, device const bfloat *, device const bfloat *, device const bfloat *,
    device const bfloat *, device const bfloat *, device bfloat *, device bfloat *, uint, uint, uint, uint);

template <typename T>
kernel void pixr_add_adaln_t(
    constant uint *cfg [[buffer(0)]],
    device const T *x [[buffer(1)]],
    device const T *y [[buffer(2)]],
    device const T *shift [[buffer(3)]],
    device const T *scale [[buffer(4)]],
    device T *sum_out [[buffer(5)]],
    device T *norm_out [[buffer(6)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd [[simdgroup_index_in_threadgroup]])
{
    uint frame_tokens = cfg[0], D = cfg[1];
    uint spans = D >> 10;
    ulong base = ulong(row) * ulong(D >> 3);
    threadgroup float sum_tg[4], sq_tg[4];
    float vals[32];
    float s1 = 0.0f, s2 = 0.0f;
    for (uint i = 0; i < spans; ++i) {
        uint c8 = tid + i * 128u;
        ulong off = (base + c8) * 8ul;
        device const vec<T, 4> *xp = (device const vec<T, 4> *)(x + off);
        device const vec<T, 4> *yp = (device const vec<T, 4> *)(y + off);
        vec<T, 4> sa_t = from_f4<T>(to_f4(xp[0]) + to_f4(yp[0]));
        vec<T, 4> sb_t = from_f4<T>(to_f4(xp[1]) + to_f4(yp[1]));
        device vec<T, 4> *sp = (device vec<T, 4> *)(sum_out + off);
        sp[0] = sa_t; sp[1] = sb_t;
        float4 a = to_f4(sa_t), b = to_f4(sb_t);
        vals[i * 8u + 0u] = a.x; vals[i * 8u + 1u] = a.y; vals[i * 8u + 2u] = a.z; vals[i * 8u + 3u] = a.w;
        vals[i * 8u + 4u] = b.x; vals[i * 8u + 5u] = b.y; vals[i * 8u + 6u] = b.z; vals[i * 8u + 7u] = b.w;
        s1 += (a.x + a.y) + (a.z + a.w) + (b.x + b.y) + (b.z + b.w);
        s2 += dot(a, a) + dot(b, b);
    }
    s1 = simd_sum(s1);
    s2 = simd_sum(s2);
    if (lane == 0u) { sum_tg[simd] = s1; sq_tg[simd] = s2; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mean = ((sum_tg[0] + sum_tg[1]) + (sum_tg[2] + sum_tg[3])) / float(D);
    float squares = (sq_tg[0] + sq_tg[1]) + (sq_tg[2] + sq_tg[3]);
    float inv = rsqrt(max(squares / float(D) - mean * mean, 0.0f) + 1e-6f);
    ulong at = ulong(row / frame_tokens) * ulong(D);
    for (uint i = 0; i < spans; ++i) {
        uint c8 = tid + i * 128u;
        ulong co = at + ulong(c8 * 8u);
        device const vec<T, 4> *scp = (device const vec<T, 4> *)(scale + co);
        device const vec<T, 4> *shp = (device const vec<T, 4> *)(shift + co);
        float4 va(vals[i * 8u + 0u], vals[i * 8u + 1u], vals[i * 8u + 2u], vals[i * 8u + 3u]);
        float4 vb(vals[i * 8u + 4u], vals[i * 8u + 5u], vals[i * 8u + 6u], vals[i * 8u + 7u]);
        float4 oa = fma((va - mean) * inv, 1.0f + to_f4(scp[0]), to_f4(shp[0]));
        float4 ob = fma((vb - mean) * inv, 1.0f + to_f4(scp[1]), to_f4(shp[1]));
        device vec<T, 4> *op = (device vec<T, 4> *)(norm_out + (base + c8) * 8ul);
        op[0] = from_f4<T>(oa);
        op[1] = from_f4<T>(ob);
    }
}

template [[host_name("pixr_add_adaln_f16")]]
kernel void pixr_add_adaln_t<half>(
    constant uint *, device const half *, device const half *, device const half *,
    device const half *, device half *, device half *, uint, uint, uint, uint);
template [[host_name("pixr_add_adaln_bf16")]]
kernel void pixr_add_adaln_t<bfloat>(
    constant uint *, device const bfloat *, device const bfloat *, device const bfloat *,
    device const bfloat *, device bfloat *, device bfloat *, uint, uint, uint, uint);

template <typename T>
kernel void pixr_rms_rope_heads_t(
    constant uint *cfg [[buffer(0)]],
    device const T *x [[buffer(1)]],
    device const T *weight [[buffer(2)]],
    device const float *cos_tab [[buffer(3)]],
    device const float *sin_tab [[buffer(4)]],
    device T *out [[buffer(5)]],
    uint row [[threadgroup_position_in_grid]],
    uint rows [[threadgroups_per_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd [[simdgroup_index_in_threadgroup]])
{
    uint D = cfg[0], has_rope = cfg[1];
    uint spans = D >> 10;
    ulong base = ulong(row) * ulong(D >> 3);
    threadgroup float sq_tg[4];
    float vals[32];
    float s2 = 0.0f;
    for (uint i = 0; i < spans; ++i) {
        uint c8 = tid + i * 128u;
        device const vec<T, 4> *xp = (device const vec<T, 4> *)(x + (base + c8) * 8ul);
        float4 a = to_f4(xp[0]), b = to_f4(xp[1]);
        vals[i * 8u + 0u] = a.x; vals[i * 8u + 1u] = a.y; vals[i * 8u + 2u] = a.z; vals[i * 8u + 3u] = a.w;
        vals[i * 8u + 4u] = b.x; vals[i * 8u + 5u] = b.y; vals[i * 8u + 6u] = b.z; vals[i * 8u + 7u] = b.w;
        s2 += dot(a, a) + dot(b, b);
    }
    s2 = simd_sum(s2);
    if (lane == 0u) sq_tg[simd] = s2;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float squares = (sq_tg[0] + sq_tg[1]) + (sq_tg[2] + sq_tg[3]);
    float inv = rsqrt(squares / float(D) + 1e-6f);
    for (uint i = 0; i < spans; ++i) {
        uint c8 = tid + i * 128u;
        uint head = c8 >> 4, d8 = c8 & 15u;
        device const vec<T, 4> *wp = (device const vec<T, 4> *)(weight + c8 * 8u);
        float4 wa = to_f4(wp[0]) * inv, wb = to_f4(wp[1]) * inv;
        float rb[8];
        rb[0] = vals[i * 8u + 0u] * wa.x; rb[1] = vals[i * 8u + 1u] * wa.y;
        rb[2] = vals[i * 8u + 2u] * wa.z; rb[3] = vals[i * 8u + 3u] * wa.w;
        rb[4] = vals[i * 8u + 4u] * wb.x; rb[5] = vals[i * 8u + 5u] * wb.y;
        rb[6] = vals[i * 8u + 6u] * wb.z; rb[7] = vals[i * 8u + 7u] * wb.w;
        float ob[8];
        if (has_rope) {
            ulong turn = ulong(row) * 64ul + ulong(d8 * 4u);
            #pragma clang loop unroll(full)
            for (uint k = 0; k < 4u; ++k) {
                float c = cos_tab[turn + k], s = sin_tab[turn + k];
                ob[2u * k] = rb[2u * k] * c - rb[2u * k + 1u] * s;
                ob[2u * k + 1u] = rb[2u * k] * s + rb[2u * k + 1u] * c;
            }
        } else {
            #pragma clang loop unroll(full)
            for (uint k = 0; k < 8u; ++k) ob[k] = rb[k];
        }
        ulong to = (ulong(head) * ulong(rows) + ulong(row)) * 128ul + ulong(d8 * 8u);
        device vec<T, 4> *op = (device vec<T, 4> *)(out + to);
        op[0] = from_f4<T>(float4(ob[0], ob[1], ob[2], ob[3]));
        op[1] = from_f4<T>(float4(ob[4], ob[5], ob[6], ob[7]));
    }
}

template [[host_name("pixr_rms_rope_heads_f16")]]
kernel void pixr_rms_rope_heads_t<half>(
    constant uint *, device const half *, device const half *,
    device const float *, device const float *, device half *, uint, uint, uint, uint, uint);
template [[host_name("pixr_rms_rope_heads_bf16")]]
kernel void pixr_rms_rope_heads_t<bfloat>(
    constant uint *, device const bfloat *, device const bfloat *,
    device const float *, device const float *, device bfloat *, uint, uint, uint, uint, uint);

static inline uint map_ring_row(uint row, constant uint *wcfg) {
    uint n_segs = wcfg[3];
    for (uint s = 0; s < n_segs; ++s) {
        uint dst_start = wcfg[4u + s * 3u + 0u];
        uint src_start = wcfg[4u + s * 3u + 1u];
        uint cnt = wcfg[4u + s * 3u + 2u];
        if (row >= src_start && row < src_start + cnt) {
            return dst_start + (row - src_start);
        }
    }
    return 0u;
}

template <typename T>
kernel void pixr_rms_rope_write_k_dense_t(
    constant uint *wcfg [[buffer(0)]],
    device const T *k_lin [[buffer(1)]],
    device const T *weight [[buffer(2)]],
    device const float *cos_tab [[buffer(3)]],
    device const float *sin_tab [[buffer(4)]],
    device T *k_ring [[buffer(5)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd [[simdgroup_index_in_threadgroup]])
{
    uint D = wcfg[0], KT = wcfg[1];
    uint spans = D >> 10;
    uint ring_row = map_ring_row(row, wcfg);
    ulong base = ulong(row) * ulong(D >> 3);
    threadgroup float sq_tg[4];
    float vals[32];
    float s2 = 0.0f;
    for (uint i = 0; i < spans; ++i) {
        uint c8 = tid + i * 128u;
        device const vec<T, 4> *xp = (device const vec<T, 4> *)(k_lin + (base + c8) * 8ul);
        float4 a = to_f4(xp[0]), b = to_f4(xp[1]);
        vals[i * 8u + 0u] = a.x; vals[i * 8u + 1u] = a.y; vals[i * 8u + 2u] = a.z; vals[i * 8u + 3u] = a.w;
        vals[i * 8u + 4u] = b.x; vals[i * 8u + 5u] = b.y; vals[i * 8u + 6u] = b.z; vals[i * 8u + 7u] = b.w;
        s2 += dot(a, a) + dot(b, b);
    }
    s2 = simd_sum(s2);
    if (lane == 0u) sq_tg[simd] = s2;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = rsqrt(((sq_tg[0] + sq_tg[1]) + (sq_tg[2] + sq_tg[3])) / float(D) + 1e-6f);
    for (uint i = 0; i < spans; ++i) {
        uint c8 = tid + i * 128u;
        uint head = c8 >> 4, d8 = c8 & 15u;
        device const vec<T, 4> *wp = (device const vec<T, 4> *)(weight + c8 * 8u);
        float4 wa = to_f4(wp[0]) * inv, wb = to_f4(wp[1]) * inv;
        float rb[8];
        rb[0] = vals[i * 8u + 0u] * wa.x; rb[1] = vals[i * 8u + 1u] * wa.y;
        rb[2] = vals[i * 8u + 2u] * wa.z; rb[3] = vals[i * 8u + 3u] * wa.w;
        rb[4] = vals[i * 8u + 4u] * wb.x; rb[5] = vals[i * 8u + 5u] * wb.y;
        rb[6] = vals[i * 8u + 6u] * wb.z; rb[7] = vals[i * 8u + 7u] * wb.w;
        float ob[8];
        ulong turn = ulong(row) * 64ul + ulong(d8 * 4u);
        #pragma clang loop unroll(full)
        for (uint k = 0; k < 4u; ++k) {
            float c = cos_tab[turn + k], s = sin_tab[turn + k];
            ob[2u * k] = rb[2u * k] * c - rb[2u * k + 1u] * s;
            ob[2u * k + 1u] = rb[2u * k] * s + rb[2u * k + 1u] * c;
        }
        ulong to = (ulong(head) * ulong(KT) + ulong(ring_row)) * 128ul + ulong(d8 * 8u);
        device vec<T, 4> *op = (device vec<T, 4> *)(k_ring + to);
        op[0] = from_f4<T>(float4(ob[0], ob[1], ob[2], ob[3]));
        op[1] = from_f4<T>(float4(ob[4], ob[5], ob[6], ob[7]));
    }
}

template [[host_name("pixr_rms_rope_write_k_dense_f16")]]
kernel void pixr_rms_rope_write_k_dense_t<half>(
    constant uint *, device const half *, device const half *,
    device const float *, device const float *, device half *, uint, uint, uint, uint);
template [[host_name("pixr_rms_rope_write_k_dense_bf16")]]
kernel void pixr_rms_rope_write_k_dense_t<bfloat>(
    constant uint *, device const bfloat *, device const bfloat *,
    device const float *, device const float *, device bfloat *, uint, uint, uint, uint);

template <typename T>
kernel void pixr_rms_rope_write_k_int8_t(
    constant uint *wcfg [[buffer(0)]],
    device const T *k_lin [[buffer(1)]],
    device const T *weight [[buffer(2)]],
    device const float *cos_tab [[buffer(3)]],
    device const float *sin_tab [[buffer(4)]],
    device char *k_ring [[buffer(5)]],
    device half *k_scales [[buffer(6)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd [[simdgroup_index_in_threadgroup]])
{
    uint D = wcfg[0], KT = wcfg[1], time_dim = wcfg[2];
    uint spans = D >> 10;
    uint ring_row = map_ring_row(row, wcfg);
    ulong base = ulong(row) * ulong(D >> 3);
    threadgroup float sq_tg[4];
    float vals[32];
    float s2 = 0.0f;
    for (uint i = 0; i < spans; ++i) {
        uint c8 = tid + i * 128u;
        device const vec<T, 4> *xp = (device const vec<T, 4> *)(k_lin + (base + c8) * 8ul);
        float4 a = to_f4(xp[0]), b = to_f4(xp[1]);
        vals[i * 8u + 0u] = a.x; vals[i * 8u + 1u] = a.y; vals[i * 8u + 2u] = a.z; vals[i * 8u + 3u] = a.w;
        vals[i * 8u + 4u] = b.x; vals[i * 8u + 5u] = b.y; vals[i * 8u + 6u] = b.z; vals[i * 8u + 7u] = b.w;
        s2 += dot(a, a) + dot(b, b);
    }
    s2 = simd_sum(s2);
    if (lane == 0u) sq_tg[simd] = s2;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = rsqrt(((sq_tg[0] + sq_tg[1]) + (sq_tg[2] + sq_tg[3])) / float(D) + 1e-6f);
    for (uint i = 0; i < spans; ++i) {
        uint c8 = tid + i * 128u;
        uint head = c8 >> 4, d8 = c8 & 15u;
        device const vec<T, 4> *wp = (device const vec<T, 4> *)(weight + c8 * 8u);
        float4 wa = to_f4(wp[0]) * inv, wb = to_f4(wp[1]) * inv;
        float rb[8];
        rb[0] = vals[i * 8u + 0u] * wa.x; rb[1] = vals[i * 8u + 1u] * wa.y;
        rb[2] = vals[i * 8u + 2u] * wa.z; rb[3] = vals[i * 8u + 3u] * wa.w;
        rb[4] = vals[i * 8u + 4u] * wb.x; rb[5] = vals[i * 8u + 5u] * wb.y;
        rb[6] = vals[i * 8u + 6u] * wb.z; rb[7] = vals[i * 8u + 7u] * wb.w;
        float ob[8];
        ulong turn = ulong(row) * 64ul + ulong(d8 * 4u);
        float peak = 0.0f;
        #pragma clang loop unroll(full)
        for (uint k = 0; k < 4u; ++k) {
            float c = cos_tab[turn + k], s = sin_tab[turn + k];
            float r0 = rb[2u * k] * c - rb[2u * k + 1u] * s;
            float r1 = rb[2u * k] * s + rb[2u * k + 1u] * c;
            ob[2u * k] = r0;
            ob[2u * k + 1u] = r1;
            peak = max(peak, max(fabs(r0), fabs(r1)));
            if (d8 * 8u + 2u * k < time_dim) {
                peak = max(peak, sqrt(r0 * r0 + r1 * r1));
            }
        }
        peak = max(peak, simd_shuffle_xor(peak, 1));
        peak = max(peak, simd_shuffle_xor(peak, 2));
        peak = max(peak, simd_shuffle_xor(peak, 4));
        peak = max(peak, simd_shuffle_xor(peak, 8));
        half sc_h = half(max(peak / 127.0f, 1e-6f));
        float inv_sc = 1.0f / float(sc_h);
        char4 q0(
            char(clamp(int(rint(ob[0] * inv_sc)), -127, 127)),
            char(clamp(int(rint(ob[1] * inv_sc)), -127, 127)),
            char(clamp(int(rint(ob[2] * inv_sc)), -127, 127)),
            char(clamp(int(rint(ob[3] * inv_sc)), -127, 127)));
        char4 q1(
            char(clamp(int(rint(ob[4] * inv_sc)), -127, 127)),
            char(clamp(int(rint(ob[5] * inv_sc)), -127, 127)),
            char(clamp(int(rint(ob[6] * inv_sc)), -127, 127)),
            char(clamp(int(rint(ob[7] * inv_sc)), -127, 127)));
        ulong line = ulong(head) * ulong(KT) + ulong(ring_row);
        device char4 *qp = (device char4 *)(k_ring + line * 128ul + ulong(d8 * 8u));
        qp[0] = q0; qp[1] = q1;
        if (d8 == 0u) k_scales[line] = sc_h;
    }
}

template [[host_name("pixr_rms_rope_write_k_int8_f16")]]
kernel void pixr_rms_rope_write_k_int8_t<half>(
    constant uint *, device const half *, device const half *,
    device const float *, device const float *, device char *, device half *, uint, uint, uint, uint);
template [[host_name("pixr_rms_rope_write_k_int8_bf16")]]
kernel void pixr_rms_rope_write_k_int8_t<bfloat>(
    constant uint *, device const bfloat *, device const bfloat *,
    device const float *, device const float *, device char *, device half *, uint, uint, uint, uint);

template <typename T>
kernel void pixr_write_v_dense_t(
    constant uint *wcfg [[buffer(0)]],
    device const T *v_lin [[buffer(1)]],
    device T *v_ring [[buffer(2)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint D = wcfg[0], KT = wcfg[1];
    uint spans = D >> 10;
    uint ring_row = map_ring_row(row, wcfg);
    ulong base = ulong(row) * ulong(D >> 3);
    for (uint i = 0; i < spans; ++i) {
        uint c8 = tid + i * 128u;
        uint head = c8 >> 4, d8 = c8 & 15u;
        uint4 v = ((device const uint4 *)v_lin)[base + c8];
        ulong to = (ulong(head) * ulong(KT) + ulong(ring_row)) * 16ul + ulong(d8);
        ((device uint4 *)v_ring)[to] = v;
    }
}

template [[host_name("pixr_write_v_dense_f16")]]
kernel void pixr_write_v_dense_t<half>(constant uint *, device const half *, device half *, uint, uint);
template [[host_name("pixr_write_v_dense_bf16")]]
kernel void pixr_write_v_dense_t<bfloat>(constant uint *, device const bfloat *, device bfloat *, uint, uint);

template <typename T>
kernel void pixr_write_v_int8_t(
    constant uint *wcfg [[buffer(0)]],
    device const T *v_lin [[buffer(1)]],
    device char *v_ring [[buffer(2)]],
    device half *v_scales [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint D = wcfg[0], KT = wcfg[1];
    uint spans = D >> 10;
    uint ring_row = map_ring_row(row, wcfg);
    ulong base = ulong(row) * ulong(D >> 3);
    for (uint i = 0; i < spans; ++i) {
        uint c8 = tid + i * 128u;
        uint head = c8 >> 4, d8 = c8 & 15u;
        device const vec<T, 4> *vp = (device const vec<T, 4> *)(v_lin + (base + c8) * 8ul);
        float4 a = to_f4(vp[0]), b = to_f4(vp[1]);
        float4 aa = fabs(a), ab = fabs(b);
        float peak = max(max(max(aa.x, aa.y), max(aa.z, aa.w)), max(max(ab.x, ab.y), max(ab.z, ab.w)));
        peak = max(peak, simd_shuffle_xor(peak, 1));
        peak = max(peak, simd_shuffle_xor(peak, 2));
        peak = max(peak, simd_shuffle_xor(peak, 4));
        peak = max(peak, simd_shuffle_xor(peak, 8));
        half sc_h = half(max(peak / 127.0f, 1e-6f));
        float inv_sc = 1.0f / float(sc_h);
        char4 q0(
            char(clamp(int(rint(a.x * inv_sc)), -127, 127)),
            char(clamp(int(rint(a.y * inv_sc)), -127, 127)),
            char(clamp(int(rint(a.z * inv_sc)), -127, 127)),
            char(clamp(int(rint(a.w * inv_sc)), -127, 127)));
        char4 q1(
            char(clamp(int(rint(b.x * inv_sc)), -127, 127)),
            char(clamp(int(rint(b.y * inv_sc)), -127, 127)),
            char(clamp(int(rint(b.z * inv_sc)), -127, 127)),
            char(clamp(int(rint(b.w * inv_sc)), -127, 127)));
        ulong line = ulong(head) * ulong(KT) + ulong(ring_row);
        device char4 *qp = (device char4 *)(v_ring + line * 128ul + ulong(d8 * 8u));
        qp[0] = q0; qp[1] = q1;
        if (d8 == 0u) v_scales[line] = sc_h;
    }
}

template [[host_name("pixr_write_v_int8_f16")]]
kernel void pixr_write_v_int8_t<half>(constant uint *, device const half *, device char *, device half *, uint, uint);
template [[host_name("pixr_write_v_int8_bf16")]]
kernel void pixr_write_v_int8_t<bfloat>(constant uint *, device const bfloat *, device char *, device half *, uint, uint);

template <typename T>
kernel void pixr_split_heads_t(
    constant uint *cfg [[buffer(0)]],
    device const T *x [[buffer(1)]],
    device T *out [[buffer(2)]],
    uint row [[threadgroup_position_in_grid]],
    uint rows [[threadgroups_per_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint D = cfg[0];
    uint spans = D >> 10;
    ulong base = ulong(row) * ulong(D >> 3);
    for (uint i = 0; i < spans; ++i) {
        uint c8 = tid + i * 128u;
        uint head = c8 >> 4, d8 = c8 & 15u;
        uint4 v = ((device const uint4 *)x)[base + c8];
        ulong to = (ulong(head) * ulong(rows) + ulong(row)) * 16ul + ulong(d8);
        ((device uint4 *)out)[to] = v;
    }
}

template [[host_name("pixr_split_heads_f16")]]
kernel void pixr_split_heads_t<half>(constant uint *, device const half *, device half *, uint, uint, uint);
template [[host_name("pixr_split_heads_bf16")]]
kernel void pixr_split_heads_t<bfloat>(constant uint *, device const bfloat *, device bfloat *, uint, uint, uint);

template <typename T>
kernel void pixr_copy_prefix_dense_t(
    constant uint *cfg [[buffer(0)]],
    device const T *k_ring [[buffer(1)]],
    device T *orig [[buffer(2)]],
    uint3 gid [[thread_position_in_grid]])
{
    uint end_tok = cfg[0], KT = cfg[1], tdim = cfg[2];
    uint c = gid.x, t = gid.y, h = gid.z;
    if (c >= tdim || t >= end_tok) return;
    orig[(ulong(h) * end_tok + t) * tdim + c] = k_ring[(ulong(h) * KT + t) * 128ul + c];
}

template [[host_name("pixr_copy_prefix_dense_f16")]]
kernel void pixr_copy_prefix_dense_t<half>(constant uint *, device const half *, device half *, uint3);
template [[host_name("pixr_copy_prefix_dense_bf16")]]
kernel void pixr_copy_prefix_dense_t<bfloat>(constant uint *, device const bfloat *, device bfloat *, uint3);

kernel void pixr_copy_prefix_int8(
    constant uint *cfg [[buffer(0)]],
    device const char *k_ring [[buffer(1)]],
    device const half *k_scales [[buffer(2)]],
    device half *orig [[buffer(3)]],
    uint3 gid [[thread_position_in_grid]])
{
    uint end_tok = cfg[0], KT = cfg[1], tdim = cfg[2];
    uint c = gid.x, t = gid.y, h = gid.z;
    if (c >= tdim || t >= end_tok) return;
    ulong line = ulong(h) * KT + t;
    orig[(ulong(h) * end_tok + t) * tdim + c] = half(float(k_ring[line * 128ul + c]) * float(k_scales[line]));
}

template <typename T>
kernel void pixr_rotate_prefix_dense_t(
    constant uint *cfg [[buffer(0)]],
    device const T *orig [[buffer(1)]],
    device const float *cos_turn [[buffer(2)]],
    device const float *sin_turn [[buffer(3)]],
    device T *k_ring [[buffer(4)]],
    uint3 gid [[thread_position_in_grid]])
{
    uint end_tok = cfg[0], KT = cfg[1], tdim = cfg[2];
    uint pair = gid.x, t = gid.y, h = gid.z;
    if (pair * 2u >= tdim || t >= end_tok) return;
    ulong src = (ulong(h) * end_tok + t) * tdim + pair * 2u;
    float a = float(orig[src]), b = float(orig[src + 1u]);
    float c = cos_turn[pair], s = sin_turn[pair];
    ulong dst = (ulong(h) * KT + t) * 128ul + pair * 2u;
    k_ring[dst] = from_f1<T>(a * c - b * s);
    k_ring[dst + 1u] = from_f1<T>(a * s + b * c);
}

template [[host_name("pixr_rotate_prefix_dense_f16")]]
kernel void pixr_rotate_prefix_dense_t<half>(constant uint *, device const half *, device const float *, device const float *, device half *, uint3);
template [[host_name("pixr_rotate_prefix_dense_bf16")]]
kernel void pixr_rotate_prefix_dense_t<bfloat>(constant uint *, device const bfloat *, device const float *, device const float *, device bfloat *, uint3);

kernel void pixr_rotate_prefix_int8(
    constant uint *cfg [[buffer(0)]],
    device const half *orig [[buffer(1)]],
    device const float *cos_turn [[buffer(2)]],
    device const float *sin_turn [[buffer(3)]],
    device const half *k_scales [[buffer(4)]],
    device char *k_ring [[buffer(5)]],
    uint3 gid [[thread_position_in_grid]])
{
    uint end_tok = cfg[0], KT = cfg[1], tdim = cfg[2];
    uint pair = gid.x, t = gid.y, h = gid.z;
    if (pair * 2u >= tdim || t >= end_tok) return;
    ulong src = (ulong(h) * end_tok + t) * tdim + pair * 2u;
    float a = float(orig[src]), b = float(orig[src + 1u]);
    float c = cos_turn[pair], s = sin_turn[pair];
    ulong line = ulong(h) * KT + t;
    float inv_sc = 1.0f / float(k_scales[line]);
    ulong dst = line * 128ul + pair * 2u;
    k_ring[dst] = char(clamp(int(rint((a * c - b * s) * inv_sc)), -127, 127));
    k_ring[dst + 1u] = char(clamp(int(rint((a * s + b * c) * inv_sc)), -127, 127));
}

template <typename T>
kernel void pixr_fa_dense_bc32_t(
    constant uint *cfg [[buffer(0)]],
    device const T *Q [[buffer(1)]],
    device const T *K [[buffer(2)]],
    device const T *V [[buffer(3)]],
    constant uint *ranges [[buffer(4)]],
    device T *Out [[buffer(5)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint S = cfg[0], KT = cfg[1], n_ranges = cfg[2], HEADS = cfg[3];
    uint q_first = tgpig.x * 32u;
    uint head = tgpig.y;

    threadgroup half K_sm[32 * 136];
    threadgroup half V_sm[32 * 136];
    constexpr float LOG2E_SCALE = 0.12751743518534824f;

    uint col = tid & 15u;
    uint row_base = tid >> 4;
    uint lane_row = ((lane >> 2) & 4u) | ((lane >> 1) & 3u);
    uint lane_col = ((lane & 8u) >> 1) | ((lane & 1u) << 1);

    simdgroup_matrix<half, 8, 8> q_mat[16];
    simdgroup_matrix<float, 8, 8> o_mat[16];
    uint q_row = q_first + simd * 8u + lane_row;
    bool q_ok = q_row < S;
    ulong q_at = (ulong(head) * S + q_row) * 128ul + lane_col;
    #pragma clang loop unroll(full)
    for (uint t = 0; t < 16u; ++t) {
        o_mat[t] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        #pragma clang loop unroll(full)
        for (uint e = 0; e < 2u; ++e) {
            q_mat[t].thread_elements()[e] = q_ok ? half(float(Q[q_at + t * 8u + e]) * LOG2E_SCALE) : half(0.0h);
        }
    }

    float peak = -1e30f;
    float mass = 0.0f;

    for (uint r_idx = 0; r_idx < n_ranges; ++r_idx) {
        uint k_first = ranges[2u * r_idx], k_count = ranges[2u * r_idx + 1u];
        ulong head_base = ulong(head) * KT + k_first;
        for (uint k_base = 0; k_base < k_count; k_base += 32u) {
            bool full_tile = (k_base + 32u <= k_count);
            half4 rk0[4], rk1[4], rv0[4], rv1[4];
            #pragma clang loop unroll(full)
            for (uint it = 0; it < 4u; ++it) {
                uint kr = k_base + row_base + it * 8u;
                if (full_tile || kr < k_count) {
                    ulong off = (head_base + kr) * 128ul + col * 8u;
                    device const vec<T, 4> *kp = (device const vec<T, 4> *)(K + off);
                    device const vec<T, 4> *vp = (device const vec<T, 4> *)(V + off);
                    rk0[it] = to_h4(kp[0]); rk1[it] = to_h4(kp[1]);
                    rv0[it] = to_h4(vp[0]); rv1[it] = to_h4(vp[1]);
                } else {
                    rk0[it] = half4(0.0h); rk1[it] = half4(0.0h);
                    rv0[it] = half4(0.0h); rv1[it] = half4(0.0h);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma clang loop unroll(full)
            for (uint it = 0; it < 4u; ++it) {
                uint r = row_base + it * 8u;
                threadgroup half4 *dk = (threadgroup half4 *)(K_sm + r * 136u + col * 8u);
                threadgroup half4 *dv = (threadgroup half4 *)(V_sm + r * 136u + col * 8u);
                dk[0] = rk0[it]; dk[1] = rk1[it];
                dv[0] = rv0[it]; dv[1] = rv1[it];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            simdgroup_matrix<float, 8, 8> score[4];
            #pragma clang loop unroll(full)
            for (uint s = 0; s < 4u; ++s) score[s] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

            #pragma clang loop unroll(full)
            for (uint d = 0; d < 16u; ++d) {
                #pragma clang loop unroll(full)
                for (uint s = 0; s < 4u; ++s) {
                    simdgroup_matrix<half, 8, 8> km;
                    simdgroup_load(km, K_sm + s * 1088u + d * 8u, 136, ulong2(0, 0), true);
                    simdgroup_multiply_accumulate(score[s], q_mat[d], km, score[s]);
                }
            }

            float logit[8];
            float top = -1e30f;
            if (full_tile) {
                #pragma clang loop unroll(full)
                for (uint e = 0; e < 8u; ++e) {
                    logit[e] = score[e >> 1].thread_elements()[e & 1u];
                    top = max(top, logit[e]);
                }
            } else {
                #pragma clang loop unroll(full)
                for (uint e = 0; e < 8u; ++e) {
                    bool ok = k_base + (e >> 1) * 8u + lane_col + (e & 1u) < k_count;
                    logit[e] = ok ? score[e >> 1].thread_elements()[e & 1u] : -1e30f;
                    top = max(top, logit[e]);
                }
            }
            top = max(top, simd_shuffle_xor(top, 1));
            top = max(top, simd_shuffle_xor(top, 8));

            if (simd_any(top > peak)) {
                float next = max(peak, top);
                float decay = fast::exp2(peak - next);
                mass *= decay;
                peak = next;
                #pragma clang loop unroll(full)
                for (uint t = 0; t < 16u; ++t) {
                    o_mat[t].thread_elements()[0] *= decay;
                    o_mat[t].thread_elements()[1] *= decay;
                }
            }

            simdgroup_matrix<half, 8, 8> prob[4];
            float added = 0.0f;
            if (full_tile) {
                #pragma clang loop unroll(full)
                for (uint e = 0; e < 8u; ++e) {
                    float p = fast::exp2(logit[e] - peak);
                    prob[e >> 1].thread_elements()[e & 1u] = half(p);
                    added += p;
                }
            } else {
                #pragma clang loop unroll(full)
                for (uint e = 0; e < 8u; ++e) {
                    bool ok = k_base + (e >> 1) * 8u + lane_col + (e & 1u) < k_count;
                    float p = ok ? fast::exp2(logit[e] - peak) : 0.0f;
                    prob[e >> 1].thread_elements()[e & 1u] = half(p);
                    added += p;
                }
            }
            added += simd_shuffle_xor(added, 1);
            added += simd_shuffle_xor(added, 8);
            mass += added;

            #pragma clang loop unroll(full)
            for (uint side = 0; side < 4u; ++side) {
                #pragma clang loop unroll(full)
                for (uint grp = 0; grp < 2u; ++grp) {
                    simdgroup_matrix<half, 8, 8> vm[8];
                    #pragma clang loop unroll(full)
                    for (uint j = 0; j < 8u; ++j) simdgroup_load(vm[j], V_sm + side * 1088u + (grp * 8u + j) * 8u, 136);
                    #pragma clang loop unroll(full)
                    for (uint j = 0; j < 8u; ++j) {
                        uint t = grp * 8u + j;
                        simdgroup_multiply_accumulate(o_mat[t], prob[side], vm[j], o_mat[t]);
                    }
                }
            }
        }
    }

    if (q_ok) {
        float inv = 1.0f / mass;
        ulong to = (ulong(q_row) * HEADS + head) * 128ul + lane_col;
        #pragma clang loop unroll(full)
        for (uint t = 0; t < 16u; ++t) {
            Out[to + t * 8u] = from_f1<T>(o_mat[t].thread_elements()[0] * inv);
            Out[to + t * 8u + 1u] = from_f1<T>(o_mat[t].thread_elements()[1] * inv);
        }
    }
}

template [[host_name("pixr_fa_dense_bc32_f16")]]
kernel void pixr_fa_dense_bc32_t<half>(
    constant uint *, device const half *, device const half *, device const half *,
    constant uint *, device half *, uint2, uint, uint, uint);
template [[host_name("pixr_fa_dense_bc32_bf16")]]
kernel void pixr_fa_dense_bc32_t<bfloat>(
    constant uint *, device const bfloat *, device const bfloat *, device const bfloat *,
    constant uint *, device bfloat *, uint2, uint, uint, uint);

template <typename T>
kernel void pixr_fa_int8_bc32_t(
    constant uint *cfg [[buffer(0)]],
    device const T *Q [[buffer(1)]],
    device const char *K [[buffer(2)]],
    device const char *V [[buffer(3)]],
    device const half *Ks [[buffer(4)]],
    device const half *Vs [[buffer(5)]],
    constant uint *ranges [[buffer(6)]],
    device T *Out [[buffer(7)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint S = cfg[0], KT = cfg[1], n_ranges = cfg[2], HEADS = cfg[3];
    uint q_first = tgpig.x * 32u;
    uint head = tgpig.y;

    threadgroup half K_sm[32 * 136];
    threadgroup half V_sm[32 * 136];
    constexpr float LOG2E_SCALE = 0.12751743518534824f;

    uint col = tid & 15u;
    uint row_base = tid >> 4;
    uint lane_row = ((lane >> 2) & 4u) | ((lane >> 1) & 3u);
    uint lane_col = ((lane & 8u) >> 1) | ((lane & 1u) << 1);

    simdgroup_matrix<half, 8, 8> q_mat[16];
    simdgroup_matrix<float, 8, 8> o_mat[16];
    uint q_row = q_first + simd * 8u + lane_row;
    bool q_ok = q_row < S;
    ulong q_at = (ulong(head) * S + q_row) * 128ul + lane_col;
    #pragma clang loop unroll(full)
    for (uint t = 0; t < 16u; ++t) {
        o_mat[t] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        #pragma clang loop unroll(full)
        for (uint e = 0; e < 2u; ++e) {
            q_mat[t].thread_elements()[e] = q_ok ? half(float(Q[q_at + t * 8u + e]) * LOG2E_SCALE) : half(0.0h);
        }
    }

    float peak = -1e30f;
    float mass = 0.0f;

    for (uint r_idx = 0; r_idx < n_ranges; ++r_idx) {
        uint k_first = ranges[2u * r_idx], k_count = ranges[2u * r_idx + 1u];
        ulong head_base = ulong(head) * KT + k_first;
        for (uint k_base = 0; k_base < k_count; k_base += 32u) {
            bool full_tile = (k_base + 32u <= k_count);
            half4 rk0[4], rk1[4], rv0[4], rv1[4];
            #pragma clang loop unroll(full)
            for (uint it = 0; it < 4u; ++it) {
                uint kr = k_base + row_base + it * 8u;
                if (full_tile || kr < k_count) {
                    ulong line = head_base + kr;
                    ulong off = line * 128ul + col * 8u;
                    half ks = Ks[line], vs = Vs[line];
                    uint2 qk = *(device const uint2 *)(K + off);
                    uint2 qv = *(device const uint2 *)(V + off);
                    rk0[it] = half4(as_type<char4>(qk.x)) * ks;
                    rk1[it] = half4(as_type<char4>(qk.y)) * ks;
                    rv0[it] = half4(as_type<char4>(qv.x)) * vs;
                    rv1[it] = half4(as_type<char4>(qv.y)) * vs;
                } else {
                    rk0[it] = half4(0.0h); rk1[it] = half4(0.0h);
                    rv0[it] = half4(0.0h); rv1[it] = half4(0.0h);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma clang loop unroll(full)
            for (uint it = 0; it < 4u; ++it) {
                uint r = row_base + it * 8u;
                threadgroup half4 *dk = (threadgroup half4 *)(K_sm + r * 136u + col * 8u);
                threadgroup half4 *dv = (threadgroup half4 *)(V_sm + r * 136u + col * 8u);
                dk[0] = rk0[it]; dk[1] = rk1[it];
                dv[0] = rv0[it]; dv[1] = rv1[it];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            simdgroup_matrix<float, 8, 8> score[4];
            #pragma clang loop unroll(full)
            for (uint s = 0; s < 4u; ++s) score[s] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

            #pragma clang loop unroll(full)
            for (uint d = 0; d < 16u; ++d) {
                #pragma clang loop unroll(full)
                for (uint s = 0; s < 4u; ++s) {
                    simdgroup_matrix<half, 8, 8> km;
                    simdgroup_load(km, K_sm + s * 1088u + d * 8u, 136, ulong2(0, 0), true);
                    simdgroup_multiply_accumulate(score[s], q_mat[d], km, score[s]);
                }
            }

            float logit[8];
            float top = -1e30f;
            if (full_tile) {
                #pragma clang loop unroll(full)
                for (uint e = 0; e < 8u; ++e) {
                    logit[e] = score[e >> 1].thread_elements()[e & 1u];
                    top = max(top, logit[e]);
                }
            } else {
                #pragma clang loop unroll(full)
                for (uint e = 0; e < 8u; ++e) {
                    bool ok = k_base + (e >> 1) * 8u + lane_col + (e & 1u) < k_count;
                    logit[e] = ok ? score[e >> 1].thread_elements()[e & 1u] : -1e30f;
                    top = max(top, logit[e]);
                }
            }
            top = max(top, simd_shuffle_xor(top, 1));
            top = max(top, simd_shuffle_xor(top, 8));

            if (simd_any(top > peak)) {
                float next = max(peak, top);
                float decay = fast::exp2(peak - next);
                mass *= decay;
                peak = next;
                #pragma clang loop unroll(full)
                for (uint t = 0; t < 16u; ++t) {
                    o_mat[t].thread_elements()[0] *= decay;
                    o_mat[t].thread_elements()[1] *= decay;
                }
            }

            simdgroup_matrix<half, 8, 8> prob[4];
            float added = 0.0f;
            if (full_tile) {
                #pragma clang loop unroll(full)
                for (uint e = 0; e < 8u; ++e) {
                    float p = fast::exp2(logit[e] - peak);
                    prob[e >> 1].thread_elements()[e & 1u] = half(p);
                    added += p;
                }
            } else {
                #pragma clang loop unroll(full)
                for (uint e = 0; e < 8u; ++e) {
                    bool ok = k_base + (e >> 1) * 8u + lane_col + (e & 1u) < k_count;
                    float p = ok ? fast::exp2(logit[e] - peak) : 0.0f;
                    prob[e >> 1].thread_elements()[e & 1u] = half(p);
                    added += p;
                }
            }
            added += simd_shuffle_xor(added, 1);
            added += simd_shuffle_xor(added, 8);
            mass += added;

            #pragma clang loop unroll(full)
            for (uint side = 0; side < 4u; ++side) {
                #pragma clang loop unroll(full)
                for (uint grp = 0; grp < 2u; ++grp) {
                    simdgroup_matrix<half, 8, 8> vm[8];
                    #pragma clang loop unroll(full)
                    for (uint j = 0; j < 8u; ++j) simdgroup_load(vm[j], V_sm + side * 1088u + (grp * 8u + j) * 8u, 136);
                    #pragma clang loop unroll(full)
                    for (uint j = 0; j < 8u; ++j) {
                        uint t = grp * 8u + j;
                        simdgroup_multiply_accumulate(o_mat[t], prob[side], vm[j], o_mat[t]);
                    }
                }
            }
        }
    }

    if (q_ok) {
        float inv = 1.0f / mass;
        ulong to = (ulong(q_row) * HEADS + head) * 128ul + lane_col;
        #pragma clang loop unroll(full)
        for (uint t = 0; t < 16u; ++t) {
            Out[to + t * 8u] = from_f1<T>(o_mat[t].thread_elements()[0] * inv);
            Out[to + t * 8u + 1u] = from_f1<T>(o_mat[t].thread_elements()[1] * inv);
        }
    }
}

template [[host_name("pixr_fa_int8_bc32_f16")]]
kernel void pixr_fa_int8_bc32_t<half>(
    constant uint *, device const half *, device const char *, device const char *,
    device const half *, device const half *, constant uint *, device half *, uint2, uint, uint, uint);
template [[host_name("pixr_fa_int8_bc32_bf16")]]
kernel void pixr_fa_int8_bc32_t<bfloat>(
    constant uint *, device const bfloat *, device const char *, device const char *,
    device const half *, device const half *, constant uint *, device bfloat *, uint2, uint, uint, uint);

template <typename T>
kernel void pixr_fa_dense_bc16_t(
    constant uint *cfg [[buffer(0)]],
    device const T *Q [[buffer(1)]],
    device const T *K [[buffer(2)]],
    device const T *V [[buffer(3)]],
    constant uint *ranges [[buffer(4)]],
    device T *Out [[buffer(5)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint S = cfg[0], KT = cfg[1], n_ranges = cfg[2], HEADS = cfg[3];
    uint q_first = tgpig.x * 64u;
    uint head = tgpig.y;

    threadgroup half K_sm[16 * 136];
    threadgroup half V_sm[16 * 136];
    constexpr float LOG2E_SCALE = 0.12751743518534824f;

    uint col = tid & 15u, line_at = tid >> 4;
    uint lane_row = ((lane >> 2) & 4u) | ((lane >> 1) & 3u);
    uint lane_col = ((lane & 8u) >> 1) | ((lane & 1u) << 1);
    threadgroup half4 *dk = (threadgroup half4 *)(K_sm + line_at * 136u + col * 8u);
    threadgroup half4 *dv = (threadgroup half4 *)(V_sm + line_at * 136u + col * 8u);

    simdgroup_matrix<half, 8, 8> q_mat[16];
    simdgroup_matrix<float, 8, 8> o_mat[16];
    uint q_row = q_first + simd * 8u + lane_row;
    bool q_ok = q_row < S;
    ulong q_at = (ulong(head) * S + q_row) * 128ul + lane_col;
    #pragma clang loop unroll(full)
    for (uint t = 0; t < 16u; ++t) {
        o_mat[t] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        #pragma clang loop unroll(full)
        for (uint e = 0; e < 2u; ++e) {
            q_mat[t].thread_elements()[e] = q_ok ? half(float(Q[q_at + t * 8u + e]) * LOG2E_SCALE) : half(0.0h);
        }
    }

    float peak = -1e30f;
    float mass = 0.0f;

    for (uint r_idx = 0; r_idx < n_ranges; ++r_idx) {
        uint k_first = ranges[2u * r_idx], k_count = ranges[2u * r_idx + 1u];
        for (uint k_base = 0; k_base < k_count; k_base += 16u) {
            uint kr = k_base + line_at;
            if (kr < k_count) {
                ulong off = (ulong(head) * KT + k_first + kr) * 128ul + col * 8u;
                device const vec<T, 4> *kp = (device const vec<T, 4> *)(K + off);
                device const vec<T, 4> *vp = (device const vec<T, 4> *)(V + off);
                dk[0] = to_h4(kp[0]); dk[1] = to_h4(kp[1]);
                dv[0] = to_h4(vp[0]); dv[1] = to_h4(vp[1]);
            } else {
                dk[0] = half4(0.0h); dk[1] = half4(0.0h);
                dv[0] = half4(0.0h); dv[1] = half4(0.0h);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            simdgroup_matrix<float, 8, 8> score[2];
            score[0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            score[1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            #pragma clang loop unroll(full)
            for (uint grp = 0; grp < 4u; ++grp) {
                simdgroup_matrix<half, 8, 8> k0[4], k1[4];
                simdgroup_barrier(mem_flags::mem_none);
                #pragma clang loop unroll(full)
                for (uint j = 0; j < 4u; ++j) {
                    simdgroup_load(k0[j], K_sm + (grp * 4u + j) * 8u, 136, ulong2(0, 0), true);
                    simdgroup_load(k1[j], K_sm + 1088u + (grp * 4u + j) * 8u, 136, ulong2(0, 0), true);
                }
                simdgroup_barrier(mem_flags::mem_none);
                #pragma clang loop unroll(full)
                for (uint j = 0; j < 4u; ++j) {
                    simdgroup_multiply_accumulate(score[0], q_mat[grp * 4u + j], k0[j], score[0]);
                    simdgroup_multiply_accumulate(score[1], q_mat[grp * 4u + j], k1[j], score[1]);
                }
            }

            float logit[4];
            bool valid[4];
            float top = -1e30f;
            #pragma clang loop unroll(full)
            for (uint e = 0; e < 4u; ++e) {
                valid[e] = k_base + (e >> 1) * 8u + lane_col + (e & 1u) < k_count;
                logit[e] = valid[e] ? score[e >> 1].thread_elements()[e & 1u] : -1e30f;
                top = max(top, logit[e]);
            }
            top = max(top, simd_shuffle_xor(top, 1));
            top = max(top, simd_shuffle_xor(top, 8));
            float next = max(peak, top);
            float decay = fast::exp2(peak - next);

            simdgroup_matrix<half, 8, 8> prob[2];
            float added = 0.0f;
            #pragma clang loop unroll(full)
            for (uint e = 0; e < 4u; ++e) {
                float p = valid[e] ? fast::exp2(logit[e] - next) : 0.0f;
                prob[e >> 1].thread_elements()[e & 1u] = half(p);
                added += p;
            }
            added += simd_shuffle_xor(added, 1);
            added += simd_shuffle_xor(added, 8);
            mass = mass * decay + added;
            peak = next;

            #pragma clang loop unroll(full)
            for (uint t = 0; t < 16u; ++t) {
                o_mat[t].thread_elements()[0] *= decay;
                o_mat[t].thread_elements()[1] *= decay;
            }
            #pragma clang loop unroll(full)
            for (uint side = 0; side < 2u; ++side) {
                #pragma clang loop unroll(full)
                for (uint grp = 0; grp < 2u; ++grp) {
                    simdgroup_matrix<half, 8, 8> vm[8];
                    simdgroup_barrier(mem_flags::mem_none);
                    #pragma clang loop unroll(full)
                    for (uint j = 0; j < 8u; ++j) {
                        simdgroup_load(vm[j], V_sm + side * 1088u + (grp * 8u + j) * 8u, 136);
                    }
                    simdgroup_barrier(mem_flags::mem_none);
                    #pragma clang loop unroll(full)
                    for (uint j = 0; j < 8u; ++j) {
                        uint t = grp * 8u + j;
                        simdgroup_multiply_accumulate(o_mat[t], prob[side], vm[j], o_mat[t]);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (q_ok) {
        float inv = 1.0f / mass;
        ulong to = (ulong(q_row) * HEADS + head) * 128ul + lane_col;
        #pragma clang loop unroll(full)
        for (uint t = 0; t < 16u; ++t) {
            Out[to + t * 8u] = from_f1<T>(o_mat[t].thread_elements()[0] * inv);
            Out[to + t * 8u + 1u] = from_f1<T>(o_mat[t].thread_elements()[1] * inv);
        }
    }
}

template [[host_name("pixr_fa_dense_bc16_f16")]]
kernel void pixr_fa_dense_bc16_t<half>(
    constant uint *, device const half *, device const half *, device const half *,
    constant uint *, device half *, uint2, uint, uint, uint);
template [[host_name("pixr_fa_dense_bc16_bf16")]]
kernel void pixr_fa_dense_bc16_t<bfloat>(
    constant uint *, device const bfloat *, device const bfloat *, device const bfloat *,
    constant uint *, device bfloat *, uint2, uint, uint, uint);

template <typename T>
kernel void pixr_fa_int8_bc16_t(
    constant uint *cfg [[buffer(0)]],
    device const T *Q [[buffer(1)]],
    device const char *K [[buffer(2)]],
    device const char *V [[buffer(3)]],
    device const half *Ks [[buffer(4)]],
    device const half *Vs [[buffer(5)]],
    constant uint *ranges [[buffer(6)]],
    device T *Out [[buffer(7)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint S = cfg[0], KT = cfg[1], n_ranges = cfg[2], HEADS = cfg[3];
    uint q_first = tgpig.x * 64u;
    uint head = tgpig.y;

    threadgroup half K_sm[16 * 136];
    threadgroup half V_sm[16 * 136];
    constexpr float LOG2E_SCALE = 0.12751743518534824f;

    uint col = tid & 15u, line_at = tid >> 4;
    uint lane_row = ((lane >> 2) & 4u) | ((lane >> 1) & 3u);
    uint lane_col = ((lane & 8u) >> 1) | ((lane & 1u) << 1);
    threadgroup half4 *dk = (threadgroup half4 *)(K_sm + line_at * 136u + col * 8u);
    threadgroup half4 *dv = (threadgroup half4 *)(V_sm + line_at * 136u + col * 8u);

    simdgroup_matrix<half, 8, 8> q_mat[16];
    simdgroup_matrix<float, 8, 8> o_mat[16];
    uint q_row = q_first + simd * 8u + lane_row;
    bool q_ok = q_row < S;
    ulong q_at = (ulong(head) * S + q_row) * 128ul + lane_col;
    #pragma clang loop unroll(full)
    for (uint t = 0; t < 16u; ++t) {
        o_mat[t] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        #pragma clang loop unroll(full)
        for (uint e = 0; e < 2u; ++e) {
            q_mat[t].thread_elements()[e] = q_ok ? half(float(Q[q_at + t * 8u + e]) * LOG2E_SCALE) : half(0.0h);
        }
    }

    float peak = -1e30f;
    float mass = 0.0f;

    for (uint r_idx = 0; r_idx < n_ranges; ++r_idx) {
        uint k_first = ranges[2u * r_idx], k_count = ranges[2u * r_idx + 1u];
        for (uint k_base = 0; k_base < k_count; k_base += 16u) {
            uint kr = k_base + line_at;
            if (kr < k_count) {
                ulong line = ulong(head) * KT + k_first + kr;
                ulong off = line * 128ul + col * 8u;
                half ks = Ks[line], vs = Vs[line];
                uint2 qk = *(device const uint2 *)(K + off);
                uint2 qv = *(device const uint2 *)(V + off);
                dk[0] = half4(as_type<char4>(qk.x)) * ks;
                dk[1] = half4(as_type<char4>(qk.y)) * ks;
                dv[0] = half4(as_type<char4>(qv.x)) * vs;
                dv[1] = half4(as_type<char4>(qv.y)) * vs;
            } else {
                dk[0] = half4(0.0h); dk[1] = half4(0.0h);
                dv[0] = half4(0.0h); dv[1] = half4(0.0h);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            simdgroup_matrix<float, 8, 8> score[2];
            score[0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            score[1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            #pragma clang loop unroll(full)
            for (uint grp = 0; grp < 4u; ++grp) {
                simdgroup_matrix<half, 8, 8> k0[4], k1[4];
                simdgroup_barrier(mem_flags::mem_none);
                #pragma clang loop unroll(full)
                for (uint j = 0; j < 4u; ++j) {
                    simdgroup_load(k0[j], K_sm + (grp * 4u + j) * 8u, 136, ulong2(0, 0), true);
                    simdgroup_load(k1[j], K_sm + 1088u + (grp * 4u + j) * 8u, 136, ulong2(0, 0), true);
                }
                simdgroup_barrier(mem_flags::mem_none);
                #pragma clang loop unroll(full)
                for (uint j = 0; j < 4u; ++j) {
                    simdgroup_multiply_accumulate(score[0], q_mat[grp * 4u + j], k0[j], score[0]);
                    simdgroup_multiply_accumulate(score[1], q_mat[grp * 4u + j], k1[j], score[1]);
                }
            }

            float logit[4];
            bool valid[4];
            float top = -1e30f;
            #pragma clang loop unroll(full)
            for (uint e = 0; e < 4u; ++e) {
                valid[e] = k_base + (e >> 1) * 8u + lane_col + (e & 1u) < k_count;
                logit[e] = valid[e] ? score[e >> 1].thread_elements()[e & 1u] : -1e30f;
                top = max(top, logit[e]);
            }
            top = max(top, simd_shuffle_xor(top, 1));
            top = max(top, simd_shuffle_xor(top, 8));
            float next = max(peak, top);
            float decay = fast::exp2(peak - next);

            simdgroup_matrix<half, 8, 8> prob[2];
            float added = 0.0f;
            #pragma clang loop unroll(full)
            for (uint e = 0; e < 4u; ++e) {
                float p = valid[e] ? fast::exp2(logit[e] - next) : 0.0f;
                prob[e >> 1].thread_elements()[e & 1u] = half(p);
                added += p;
            }
            added += simd_shuffle_xor(added, 1);
            added += simd_shuffle_xor(added, 8);
            mass = mass * decay + added;
            peak = next;

            #pragma clang loop unroll(full)
            for (uint t = 0; t < 16u; ++t) {
                o_mat[t].thread_elements()[0] *= decay;
                o_mat[t].thread_elements()[1] *= decay;
            }
            #pragma clang loop unroll(full)
            for (uint side = 0; side < 2u; ++side) {
                #pragma clang loop unroll(full)
                for (uint grp = 0; grp < 2u; ++grp) {
                    simdgroup_matrix<half, 8, 8> vm[8];
                    simdgroup_barrier(mem_flags::mem_none);
                    #pragma clang loop unroll(full)
                    for (uint j = 0; j < 8u; ++j) {
                        simdgroup_load(vm[j], V_sm + side * 1088u + (grp * 8u + j) * 8u, 136);
                    }
                    simdgroup_barrier(mem_flags::mem_none);
                    #pragma clang loop unroll(full)
                    for (uint j = 0; j < 8u; ++j) {
                        uint t = grp * 8u + j;
                        simdgroup_multiply_accumulate(o_mat[t], prob[side], vm[j], o_mat[t]);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (q_ok) {
        float inv = 1.0f / mass;
        ulong to = (ulong(q_row) * HEADS + head) * 128ul + lane_col;
        #pragma clang loop unroll(full)
        for (uint t = 0; t < 16u; ++t) {
            Out[to + t * 8u] = from_f1<T>(o_mat[t].thread_elements()[0] * inv);
            Out[to + t * 8u + 1u] = from_f1<T>(o_mat[t].thread_elements()[1] * inv);
        }
    }
}

template [[host_name("pixr_fa_int8_bc16_f16")]]
kernel void pixr_fa_int8_bc16_t<half>(
    constant uint *, device const half *, device const char *, device const char *,
    device const half *, device const half *, constant uint *, device half *, uint2, uint, uint, uint);
template [[host_name("pixr_fa_int8_bc16_bf16")]]
kernel void pixr_fa_int8_bc16_t<bfloat>(
    constant uint *, device const bfloat *, device const char *, device const char *,
    device const half *, device const half *, constant uint *, device bfloat *, uint2, uint, uint, uint);

template <typename T>
kernel void pixr_patchify_t(
    constant uint *cfg [[buffer(0)]],
    device const float *latent [[buffer(1)]],
    device const float *patch_w [[buffer(2)]],
    device const float *patch_b [[buffer(3)]],
    device const float *role_emb [[buffer(4)]],
    device T *tokens [[buffer(5)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd [[simdgroup_index_in_threadgroup]])
{
    uint F = cfg[0], H = cfg[1], W = cfg[2], C = cfg[3], D = cfg[4];
    uint gh = H >> 1, gw = W >> 1;
    uint ft = gh * gw;
    uint total_m = F * ft;
    uint in_dim = 4u * C;
    uint n0 = tgpig.x * 32u;
    uint m0 = tgpig.y * 32u;
    uint sgr = simd >> 1, sgc = simd & 1u;

    uint r_a = tid >> 2, c_a = (tid & 3u) * 4u;
    uint tok = m0 + r_a;
    bool m_ok = tok < total_m;
    uint f = tok / ft;
    uint rem = tok - f * ft;
    uint gy = rem / gw, gx = rem - gy * gw;
    ulong base00 = ((ulong(f) * H + gy * 2u) * W + gx * 2u) * C;
    ulong qbase[4] = {base00, base00 + C, base00 + ulong(W) * C, base00 + ulong(W) * C + C};

    uint d_w = n0 + r_a;
    bool w_ok = d_w < D;

    simdgroup_matrix<float, 8, 8> mc[4];
    #pragma clang loop unroll(full)
    for (uint i = 0; i < 4u; ++i) mc[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    threadgroup float smem[1280];
    threadgroup float *sa = smem;
    threadgroup float *sb = smem + 640;

    for (uint k0 = 0; k0 < in_dim; k0 += 16u) {
        uint quad = k0 / C;
        uint kc = k0 - quad * C;
        float4 av = float4(0.0f);
        if (m_ok) av = *(device const float4 *)(latent + qbase[quad] + kc + c_a);
        float4 wv = float4(0.0f);
        if (w_ok) wv = *(device const float4 *)(patch_w + ulong(d_w) * in_dim + k0 + c_a);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        *(threadgroup float4 *)(sa + r_a * 20u + c_a) = av;
        *(threadgroup float4 *)(sb + r_a * 20u + c_a) = wv;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint ik = 0; ik < 16u; ik += 8u) {
            simdgroup_matrix<float, 8, 8> ma0, ma1, mb0, mb1;
            simdgroup_load(ma0, sa + (sgr * 16u + 0u) * 20u + ik, 20);
            simdgroup_load(ma1, sa + (sgr * 16u + 8u) * 20u + ik, 20);
            simdgroup_load(mb0, sb + (sgc * 16u + 0u) * 20u + ik, 20, ulong2(0, 0), true);
            simdgroup_load(mb1, sb + (sgc * 16u + 8u) * 20u + ik, 20, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(mc[0], ma0, mb0, mc[0]);
            simdgroup_multiply_accumulate(mc[1], ma0, mb1, mc[1]);
            simdgroup_multiply_accumulate(mc[2], ma1, mb0, mc[2]);
            simdgroup_multiply_accumulate(mc[3], ma1, mb1, mc[3]);
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_store(mc[0], smem + (sgr * 16u + 0u) * 32u + sgc * 16u + 0u, 32, 0, false);
    simdgroup_store(mc[1], smem + (sgr * 16u + 0u) * 32u + sgc * 16u + 8u, 32, 0, false);
    simdgroup_store(mc[2], smem + (sgr * 16u + 8u) * 32u + sgc * 16u + 0u, 32, 0, false);
    simdgroup_store(mc[3], smem + (sgr * 16u + 8u) * 32u + sgc * 16u + 8u, 32, 0, false);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (m_ok) {
        uint cb = (tid & 3u) * 8u;
        uint d0 = n0 + cb;
        if (d0 < D) {
            threadgroup const float4 *sp = (threadgroup const float4 *)(smem + r_a * 32u + cb);
            device const float4 *bp = (device const float4 *)(patch_b + d0);
            device const float4 *rp = (device const float4 *)(role_emb + d0);
            device vec<T, 4> *dp = (device vec<T, 4> *)(tokens + ulong(tok) * D + d0);
            dp[0] = from_f4<T>(sp[0] + bp[0] + rp[0]);
            dp[1] = from_f4<T>(sp[1] + bp[1] + rp[1]);
        }
    }
}

template [[host_name("pixr_patchify_f16")]]
kernel void pixr_patchify_t<half>(
    constant uint *, device const float *, device const float *,
    device const float *, device const float *, device half *, uint2, uint, uint);
template [[host_name("pixr_patchify_bf16")]]
kernel void pixr_patchify_t<bfloat>(
    constant uint *, device const float *, device const float *,
    device const float *, device const float *, device bfloat *, uint2, uint, uint);

template <typename T>
kernel void pixr_head_adaln_f32_t(
    constant uint *cfg [[buffer(0)]],
    device const T *x [[buffer(1)]],
    device const float *head_mod [[buffer(2)]],
    device const float *time_emb [[buffer(3)]],
    device float *out [[buffer(4)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd [[simdgroup_index_in_threadgroup]])
{
    uint frame_tokens = cfg[0], D = cfg[1];
    uint spans = D >> 10;
    ulong base = ulong(row) * ulong(D >> 3);
    threadgroup float sum_tg[4], sq_tg[4];
    float vals[32];
    float s1 = 0.0f, s2 = 0.0f;
    for (uint i = 0; i < spans; ++i) {
        uint c8 = tid + i * 128u;
        device const vec<T, 4> *xp = (device const vec<T, 4> *)(x + (base + c8) * 8ul);
        float4 a = to_f4(xp[0]), b = to_f4(xp[1]);
        vals[i * 8u + 0u] = a.x; vals[i * 8u + 1u] = a.y; vals[i * 8u + 2u] = a.z; vals[i * 8u + 3u] = a.w;
        vals[i * 8u + 4u] = b.x; vals[i * 8u + 5u] = b.y; vals[i * 8u + 6u] = b.z; vals[i * 8u + 7u] = b.w;
        s1 += (a.x + a.y) + (a.z + a.w) + (b.x + b.y) + (b.z + b.w);
        s2 += dot(a, a) + dot(b, b);
    }
    s1 = simd_sum(s1);
    s2 = simd_sum(s2);
    if (lane == 0u) { sum_tg[simd] = s1; sq_tg[simd] = s2; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mean = ((sum_tg[0] + sum_tg[1]) + (sum_tg[2] + sum_tg[3])) / float(D);
    float squares = (sq_tg[0] + sq_tg[1]) + (sq_tg[2] + sq_tg[3]);
    float inv = rsqrt(max(squares / float(D) - mean * mean, 0.0f) + 1e-6f);
    uint frame = row / frame_tokens;
    ulong eo = ulong(frame) * D;
    for (uint i = 0; i < spans; ++i) {
        uint c8 = tid + i * 128u;
        uint c0 = c8 * 8u;
        for (uint k = 0; k < 8u; ++k) {
            uint c = c0 + k;
            float sh = head_mod[c] + time_emb[eo + c];
            float sc = head_mod[D + c] + time_emb[eo + c];
            out[(base + c8) * 8ul + k] = (vals[i * 8u + k] - mean) * inv * (1.0f + sc) + sh;
        }
    }
}

template [[host_name("pixr_head_adaln_f32_f16")]]
kernel void pixr_head_adaln_f32_t<half>(
    constant uint *, device const half *, device const float *,
    device const float *, device float *, uint, uint, uint, uint);
template [[host_name("pixr_head_adaln_f32_bf16")]]
kernel void pixr_head_adaln_f32_t<bfloat>(
    constant uint *, device const bfloat *, device const float *,
    device const float *, device float *, uint, uint, uint, uint);

kernel void pixr_interval_head_euler(
    constant uint *cfg [[buffer(0)]],
    constant float *fcfg [[buffer(1)]],
    device const float *y [[buffer(2)]],
    device const float *map_w [[buffer(3)]],
    device const float *map_b [[buffer(4)]],
    device const float *anchor [[buffer(5)]],
    device float *x_lat [[buffer(6)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd [[simdgroup_index_in_threadgroup]])
{
    uint gh = cfg[1], gw = cfg[2], C = cfg[3], D = cfg[4];
    uint pin_first = cfg[5];
    uint out_dim = 4u * C;
    uint ft = gh * gw;
    uint H = gh * 2u, W = gw * 2u;
    uint f = tgpig.z;
    uint n0 = tgpig.x * 32u;
    uint m0 = tgpig.y * 32u;
    uint r_a = tid >> 2, c_a = (tid & 3u) * 4u;
    uint ltok = m0 + r_a;
    bool m_ok = ltok < ft;

    if (pin_first && f == 0u) {
        if (m_ok) {
            uint gy = ltok / gw, gx = ltok - gy * gw;
            uint cb = (tid & 3u) * 8u;
            for (uint j = 0; j < 8u; ++j) {
                uint o = n0 + cb + j;
                if (o < out_dim) {
                    uint p = o / C, c = o - p * C;
                    uint dy = p >> 1, dx = p & 1u;
                    ulong idx = (ulong(gy * 2u + dy) * W + gx * 2u + dx) * C + c;
                    x_lat[idx] = anchor[idx];
                }
            }
        }
        return;
    }

    uint map_idx = cfg[6u + f];
    float dt = fcfg[0];
    uint sgr = simd >> 1, sgc = simd & 1u;
    uint r_b = tid >> 3, c_b = (tid & 7u) * 4u;

    simdgroup_matrix<float, 8, 8> mc[4];
    #pragma clang loop unroll(full)
    for (uint i = 0; i < 4u; ++i) mc[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    threadgroup float smem[1280];
    threadgroup float *sa = smem;
    threadgroup float *sb = smem + 640;

    ulong y_row = (ulong(f) * ft + ltok) * D;
    ulong w_base = ulong(map_idx) * ulong(D) * out_dim;

    for (uint k0 = 0; k0 < D; k0 += 16u) {
        float4 av = m_ok ? *(device const float4 *)(y + y_row + k0 + c_a) : float4(0.0f);
        float4 wv = (n0 + c_b < out_dim) ? *(device const float4 *)(map_w + w_base + ulong(k0 + r_b) * out_dim + n0 + c_b) : float4(0.0f);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        *(threadgroup float4 *)(sa + r_a * 20u + c_a) = av;
        *(threadgroup float4 *)(sb + r_b * 36u + c_b) = wv;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint ik = 0; ik < 16u; ik += 8u) {
            simdgroup_matrix<float, 8, 8> ma0, ma1, mb0, mb1;
            simdgroup_load(ma0, sa + (sgr * 16u + 0u) * 20u + ik, 20);
            simdgroup_load(ma1, sa + (sgr * 16u + 8u) * 20u + ik, 20);
            simdgroup_load(mb0, sb + ik * 36u + sgc * 16u + 0u, 36, ulong2(0, 0), false);
            simdgroup_load(mb1, sb + ik * 36u + sgc * 16u + 8u, 36, ulong2(0, 0), false);
            simdgroup_multiply_accumulate(mc[0], ma0, mb0, mc[0]);
            simdgroup_multiply_accumulate(mc[1], ma0, mb1, mc[1]);
            simdgroup_multiply_accumulate(mc[2], ma1, mb0, mc[2]);
            simdgroup_multiply_accumulate(mc[3], ma1, mb1, mc[3]);
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_store(mc[0], smem + (sgr * 16u + 0u) * 32u + sgc * 16u + 0u, 32, 0, false);
    simdgroup_store(mc[1], smem + (sgr * 16u + 0u) * 32u + sgc * 16u + 8u, 32, 0, false);
    simdgroup_store(mc[2], smem + (sgr * 16u + 8u) * 32u + sgc * 16u + 0u, 32, 0, false);
    simdgroup_store(mc[3], smem + (sgr * 16u + 8u) * 32u + sgc * 16u + 8u, 32, 0, false);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (m_ok) {
        uint gy = ltok / gw, gx = ltok - gy * gw;
        uint cb = (tid & 3u) * 8u;
        for (uint j = 0; j < 8u; ++j) {
            uint o = n0 + cb + j;
            if (o < out_dim) {
                uint p = o / C, c = o - p * C;
                uint dy = p >> 1, dx = p & 1u;
                ulong dst = ((ulong(f) * H + gy * 2u + dy) * W + gx * 2u + dx) * C + c;
                float acc = smem[r_a * 32u + cb + j] + map_b[ulong(map_idx) * out_dim + o];
                x_lat[dst] = x_lat[dst] + dt * acc;
            }
        }
    }
}

kernel void pixr_relax_latent(
    constant uint *cfg [[buffer(0)]],
    constant float *fcfg [[buffer(1)]],
    device const float *noise [[buffer(2)]],
    device float *lat [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= cfg[0]) return;
    float r = fcfg[0];
    lat[gid] = (1.0f - r) * lat[gid] + r * noise[gid];
}

kernel void pixr_pin_first_frame(
    constant uint *cfg [[buffer(0)]],
    device const float *anchor [[buffer(1)]],
    device float *lat [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= cfg[0]) return;
    lat[gid] = anchor[gid];
}

kernel void pixr_pixel_unshuffle(
    constant uint *cfg [[buffer(0)]],
    device const uchar *rgb [[buffer(1)]],
    device half *out [[buffer(2)]],
    uint3 gid [[thread_position_in_grid]])
{
    uint T = cfg[0], H = cfg[1], W = cfg[2];
    uint oh = H >> 2, ow = W >> 2;
    uint oc = gid.x, x = gid.y, nt = gid.z;
    if (oc >= 48u || x >= ow || nt >= T * oh) return;
    uint t = nt / oh, y = nt - t * oh;
    uint c = oc >> 4;
    uint sub = oc & 15u;
    uint dy = sub >> 2, dx = sub & 3u;
    ulong src = ((ulong(t) * H + (y << 2) + dy) * W + (x << 2) + dx) * 3ul + c;
    float v = float(rgb[src]) / 127.5f - 1.0f;
    out[(ulong(nt) * ow + x) * 48ul + oc] = half(v);
}

kernel void pixr_channel_norm_film_silu(
    constant uint *cfg [[buffer(0)]],
    device const half *x [[buffer(1)]],
    device const half *w [[buffer(2)]],
    device const half *film_scale [[buffer(3)]],
    device const half *film_shift [[buffer(4)]],
    device half *out [[buffer(5)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd [[simdgroup_index_in_threadgroup]])
{
    uint C = cfg[0], has_film = cfg[1], do_silu = cfg[2];
    ulong base = ulong(row) * C;
    float s2 = 0.0f;
    for (uint c = tid; c < C; c += 64u) {
        float v = float(x[base + c]);
        s2 += v * v;
    }
    s2 = simd_sum(s2);
    threadgroup float sq_tg[2];
    if (lane == 0u) sq_tg[simd] = s2;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = rsqrt((sq_tg[0] + sq_tg[1]) / float(C) + 1e-6f);
    for (uint c = tid; c < C; c += 64u) {
        float v = float(x[base + c]) * inv * float(w[c]);
        if (has_film) v = v * (1.0f + float(film_scale[c])) + float(film_shift[c]);
        if (do_silu) v = silu_f(v);
        out[base + c] = half(v);
    }
}

static inline float sample_conv_in(
    device const half *X, uint n, int y, int x, uint c,
    uint H_in, uint W_in, uint C_in, uint pad_mode, uint pre_silu, uint pre_up)
{
    float v;
    if (pre_up) {
        int cy = clamp(y, 0, int(2u * H_in) - 1);
        int cx = clamp(x, 0, int(2u * W_in) - 1);
        int y0 = cy >> 1, x0 = cx >> 1;
        int y1 = clamp(y0 + ((cy & 1) ? 1 : -1), 0, int(H_in) - 1);
        int x1 = clamp(x0 + ((cx & 1) ? 1 : -1), 0, int(W_in) - 1);
        ulong base_n = ulong(n) * H_in * W_in;
        float u0 = 0.75f * float(X[(base_n + ulong(y0) * W_in + x0) * C_in + c])
                 + 0.25f * float(X[(base_n + ulong(y0) * W_in + x1) * C_in + c]);
        float u1 = 0.75f * float(X[(base_n + ulong(y1) * W_in + x0) * C_in + c])
                 + 0.25f * float(X[(base_n + ulong(y1) * W_in + x1) * C_in + c]);
        v = 0.75f * u0 + 0.25f * u1;
    } else if (pad_mode == 1u) {
        int cy = clamp(y, 0, int(H_in) - 1);
        int cx = clamp(x, 0, int(W_in) - 1);
        v = float(X[((ulong(n) * H_in + cy) * W_in + cx) * C_in + c]);
    } else {
        if (y < 0 || y >= int(H_in) || x < 0 || x >= int(W_in)) return 0.0f;
        v = float(X[((ulong(n) * H_in + y) * W_in + x) * C_in + c]);
    }
    return pre_silu ? silu_f(v) : v;
}

kernel void pixr_upsample_2x(
    constant uint *cfg [[buffer(0)]],
    device const half *X [[buffer(1)]],
    device half *Y [[buffer(2)]],
    uint3 gid [[thread_position_in_grid]])
{
    uint N = cfg[0], H_in = cfg[1], W_in = cfg[2], C_in = cfg[3];
    uint H_out = H_in << 1, W_out = W_in << 1;
    uint c4_n = C_in >> 2;
    uint c4 = gid.x, ox = gid.y, no = gid.z;
    if (c4 >= c4_n || ox >= W_out || no >= N * H_out) return;
    uint n = no / H_out, oy = no - n * H_out;
    int y0 = int(oy >> 1), x0 = int(ox >> 1);
    int y1 = clamp(y0 + ((oy & 1u) ? 1 : -1), 0, int(H_in) - 1);
    int x1 = clamp(x0 + ((ox & 1u) ? 1 : -1), 0, int(W_in) - 1);
    ulong base_n = ulong(n) * H_in * W_in;
    device const half4 *X4 = (device const half4 *)X;
    float4 a00 = float4(X4[(base_n + ulong(y0) * W_in + uint(x0)) * c4_n + c4]);
    float4 a01 = float4(X4[(base_n + ulong(y0) * W_in + uint(x1)) * c4_n + c4]);
    float4 a10 = float4(X4[(base_n + ulong(y1) * W_in + uint(x0)) * c4_n + c4]);
    float4 a11 = float4(X4[(base_n + ulong(y1) * W_in + uint(x1)) * c4_n + c4]);
    float4 u0 = 0.75f * a00 + 0.25f * a01;
    float4 u1 = 0.75f * a10 + 0.25f * a11;
    ((device half4 *)Y)[(ulong(no) * W_out + ox) * c4_n + c4] = half4(0.75f * u0 + 0.25f * u1);
}

kernel void pixr_conv3x3_tc(
    constant uint *cfg [[buffer(0)]],
    constant float *fcfg [[buffer(1)]],
    device const half *X [[buffer(2)]],
    device const half *W [[buffer(3)]],
    device const half *B [[buffer(4)]],
    device const half *Skip [[buffer(5)]],
    device half *Y [[buffer(6)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd [[simdgroup_index_in_threadgroup]])
{
    uint N = cfg[0], H_in = cfg[1], W_in = cfg[2], C_in = cfg[3];
    uint H_out = cfg[4], W_out = cfg[5], C_out = cfg[6];
    uint stride = cfg[7], dil = cfg[8], pad_mode = cfg[9];
    uint pre_silu = cfg[10], has_skip = cfg[12], do_clip = cfg[13];
    float res_scale = fcfg[0], clip_val = fcfg[1];

    uint total_m = N * H_out * W_out;
    uint co0 = tgpig.x * 32u;
    uint m0 = tgpig.y * 64u;
    uint sgr = simd >> 1, sgc = simd & 1u;

    uint r_a = tid >> 2, q_a = tid & 3u;
    uint im0 = r_a >> 3, im1 = im0 + 4u, ly = r_a & 7u;
    uint in_w = r_a >> 3;
    uint gm0 = m0 + r_a, gm1 = m0 + r_a + 32u;
    bool ok0 = gm0 < total_m, ok1 = gm1 < total_m;
    uint hw_out = H_out * W_out;
    uint fn0 = gm0 / hw_out, rem0 = gm0 - fn0 * hw_out;
    uint oy0 = rem0 / W_out, ox0 = rem0 - oy0 * W_out;
    int by0 = (pad_mode == 2u) ? int(oy0 * stride) : int(oy0 * stride) - int(dil);
    int bx0 = (pad_mode == 2u) ? int(ox0 * stride) : int(ox0 * stride) - int(dil);
    uint fn1 = gm1 / hw_out, rem1 = gm1 - fn1 * hw_out;
    uint oy1 = rem1 / W_out, ox1 = rem1 - oy1 * W_out;
    int by1 = (pad_mode == 2u) ? int(oy1 * stride) : int(oy1 * stride) - int(dil);
    int bx1 = (pad_mode == 2u) ? int(ox1 * stride) : int(ox1 * stride) - int(dil);

    uint gco = co0 + r_a;
    bool w_ok = gco < C_out;

    simdgroup_matrix<float, 8, 8> mc[8];
    #pragma clang loop unroll(full)
    for (uint i = 0; i < 8u; ++i) mc[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    threadgroup float smem[2048];
    threadgroup half *sa = (threadgroup half *)smem;
    threadgroup half *sb = sa + 64u * 32u;
    threadgroup half4 *sa0 = (threadgroup half4 *)(sa + (q_a * 8u + im0) * 64u + ly * 8u);
    threadgroup half4 *sa1 = (threadgroup half4 *)(sa + (q_a * 8u + im1) * 64u + ly * 8u);
    threadgroup half4 *sb0 = (threadgroup half4 *)(sb + (q_a * 4u + in_w) * 64u + ly * 8u);

    for (uint tap = 0; tap < 9u; ++tap) {
        int dy_t = int((tap / 3u) * dil);
        int dx_t = int((tap % 3u) * dil);
        int iy0 = by0 + dy_t, ix0 = bx0 + dx_t;
        int iy1 = by1 + dy_t, ix1 = bx1 + dx_t;
        bool in0 = ok0, in1 = ok1;
        if (pad_mode == 1u) {
            iy0 = clamp(iy0, 0, int(H_in) - 1);
            ix0 = clamp(ix0, 0, int(W_in) - 1);
            iy1 = clamp(iy1, 0, int(H_in) - 1);
            ix1 = clamp(ix1, 0, int(W_in) - 1);
        } else {
            in0 = in0 && (iy0 >= 0 && iy0 < int(H_in) && ix0 >= 0 && ix0 < int(W_in));
            in1 = in1 && (iy1 >= 0 && iy1 < int(H_in) && ix1 >= 0 && ix1 < int(W_in));
        }
        ulong base0 = in0 ? (((ulong(fn0) * H_in + uint(iy0)) * W_in + uint(ix0)) * C_in) : 0ul;
        ulong base1 = in1 ? (((ulong(fn1) * H_in + uint(iy1)) * W_in + uint(ix1)) * C_in) : 0ul;
        ulong wbase = (ulong(gco) * 9ul + tap) * C_in;

        for (uint ci0 = 0; ci0 < C_in; ci0 += 32u) {
            uint ci = ci0 + q_a * 8u;
            bool c_ok = (ci < C_in);
            half4 a0a = half4(0.0h), a0b = half4(0.0h), a1a = half4(0.0h), a1b = half4(0.0h);
            if (in0 && c_ok) {
                device const half4 *ap = (device const half4 *)(X + base0 + ci);
                a0a = ap[0]; a0b = ap[1];
                if (pre_silu) { a0a = silu_h4(a0a); a0b = silu_h4(a0b); }
            }
            if (in1 && c_ok) {
                device const half4 *ap = (device const half4 *)(X + base1 + ci);
                a1a = ap[0]; a1b = ap[1];
                if (pre_silu) { a1a = silu_h4(a1a); a1b = silu_h4(a1b); }
            }
            half4 w0 = half4(0.0h), w1 = half4(0.0h);
            if (w_ok && c_ok) {
                device const half4 *wp = (device const half4 *)(W + wbase + ci);
                w0 = wp[0]; w1 = wp[1];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            sa0[0] = a0a; sa0[1] = a0b;
            sa1[0] = a1a; sa1[1] = a1b;
            sb0[0] = w0; sb0[1] = w1;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            threadgroup const half *pa = sa + sgr * 256u;
            threadgroup const half *pb = sb + sgc * 128u;
            #pragma clang loop unroll(full)
            for (uint ik = 0; ik < 4u; ++ik) {
                simdgroup_matrix<half, 8, 8> ma[4], mb[2];
                simdgroup_load(mb[0], pb, 8, 0, true);
                simdgroup_load(mb[1], pb + 64u, 8, 0, true);
                #pragma clang loop unroll(full)
                for (uint i = 0; i < 4u; ++i) simdgroup_load(ma[i], pa + i * 64u, 8, 0, false);
                #pragma clang loop unroll(full)
                for (uint i = 0; i < 4u; ++i) {
                    simdgroup_multiply_accumulate(mc[i * 2u + 0u], ma[i], mb[0], mc[i * 2u + 0u]);
                    simdgroup_multiply_accumulate(mc[i * 2u + 1u], ma[i], mb[1], mc[i * 2u + 1u]);
                }
                pa += 512u; pb += 256u;
            }
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma clang loop unroll(full)
    for (uint i = 0; i < 4u; ++i) {
        simdgroup_store(mc[i * 2u + 0u], smem + (sgr * 32u + i * 8u) * 32u + sgc * 16u + 0u, 32, 0, false);
        simdgroup_store(mc[i * 2u + 1u], smem + (sgr * 32u + i * 8u) * 32u + sgc * 16u + 8u, 32, 0, false);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint cb = q_a * 8u;
    uint gcol = co0 + cb;
    if (gcol < C_out) {
        device const half4 *bp = (device const half4 *)(B + gcol);
        float4 b0 = float4(bp[0]), b1 = float4(bp[1]);
        if (ok0) {
            threadgroup const float4 *sp = (threadgroup const float4 *)(smem + r_a * 32u + cb);
            float4 v0 = sp[0] + b0, v1 = sp[1] + b1;
            ulong dst = ulong(gm0) * C_out + gcol;
            if (has_skip) {
                device const half4 *kp = (device const half4 *)(Skip + dst);
                v0 = fma(float4(res_scale), v0, float4(kp[0]));
                v1 = fma(float4(res_scale), v1, float4(kp[1]));
            }
            if (do_clip) {
                v0 = clamp(v0, float4(-clip_val), float4(clip_val));
                v1 = clamp(v1, float4(-clip_val), float4(clip_val));
            }
            device half4 *yp = (device half4 *)(Y + dst);
            yp[0] = half4(v0); yp[1] = half4(v1);
        }
        if (ok1) {
            threadgroup const float4 *sp = (threadgroup const float4 *)(smem + (r_a + 32u) * 32u + cb);
            float4 v0 = sp[0] + b0, v1 = sp[1] + b1;
            ulong dst = ulong(gm1) * C_out + gcol;
            if (has_skip) {
                device const half4 *kp = (device const half4 *)(Skip + dst);
                v0 = fma(float4(res_scale), v0, float4(kp[0]));
                v1 = fma(float4(res_scale), v1, float4(kp[1]));
            }
            if (do_clip) {
                v0 = clamp(v0, float4(-clip_val), float4(clip_val));
                v1 = clamp(v1, float4(-clip_val), float4(clip_val));
            }
            device half4 *yp = (device half4 *)(Y + dst);
            yp[0] = half4(v0); yp[1] = half4(v1);
        }
    }
}

kernel void pixr_conv3x3_general_f32(
    constant uint *cfg [[buffer(0)]],
    device const half *X [[buffer(1)]],
    device const half *W [[buffer(2)]],
    device const half *B [[buffer(3)]],
    device float *Y [[buffer(4)]],
    uint3 gid [[thread_position_in_grid]])
{
    uint N = cfg[0], H_in = cfg[1], W_in = cfg[2], C_in = cfg[3];
    uint H_out = cfg[4], W_out = cfg[5], C_out = cfg[6];
    uint stride = cfg[7], dil = cfg[8], pad_mode = cfg[9];
    uint pre_silu = cfg[10], pre_up = cfg[11];
    uint co = gid.x, ox = gid.y, no = gid.z;
    if (co >= C_out || ox >= W_out || no >= N * H_out) return;
    uint n = no / H_out, oy = no - n * H_out;
    int base_y = (pad_mode == 2u) ? int(oy * stride) : int(oy * stride) - int(dil);
    int base_x = (pad_mode == 2u) ? int(ox * stride) : int(ox * stride) - int(dil);
    float acc = float(B[co]);
    if (!pre_up && (C_in & 3u) == 0u) {
        uint c4 = C_in >> 2;
        for (uint tap = 0; tap < 9u; ++tap) {
            int iy = base_y + int((tap / 3u) * dil);
            int ix = base_x + int((tap % 3u) * dil);
            if (pad_mode == 1u) {
                iy = clamp(iy, 0, int(H_in) - 1);
                ix = clamp(ix, 0, int(W_in) - 1);
            } else if (iy < 0 || iy >= int(H_in) || ix < 0 || ix >= int(W_in)) {
                continue;
            }
            device const half4 *xp = (device const half4 *)(X + ((ulong(n) * H_in + uint(iy)) * W_in + uint(ix)) * C_in);
            device const half4 *wp = (device const half4 *)(W + (ulong(co) * 9ul + tap) * C_in);
            for (uint i = 0; i < c4; ++i) {
                float4 xv = float4(xp[i]);
                if (pre_silu) xv = xv / (1.0f + exp(-xv));
                acc += dot(xv, float4(wp[i]));
            }
        }
    } else {
        for (uint tap = 0; tap < 9u; ++tap) {
            int iy = base_y + int((tap / 3u) * dil);
            int ix = base_x + int((tap % 3u) * dil);
            device const half *wp = W + (ulong(co) * 9ul + tap) * C_in;
            for (uint ci = 0; ci < C_in; ++ci) {
                acc = fma(sample_conv_in(X, n, iy, ix, ci, H_in, W_in, C_in, pad_mode, pre_silu, pre_up), float(wp[ci]), acc);
            }
        }
    }
    Y[(ulong(no) * W_out + ox) * C_out + co] = acc;
}

kernel void pixr_conv3x3_general_f16(
    constant uint *cfg [[buffer(0)]],
    constant float *fcfg [[buffer(1)]],
    device const half *X [[buffer(2)]],
    device const half *W [[buffer(3)]],
    device const half *B [[buffer(4)]],
    device const half *Skip [[buffer(5)]],
    device half *Y [[buffer(6)]],
    uint3 gid [[thread_position_in_grid]])
{
    uint N = cfg[0], H_in = cfg[1], W_in = cfg[2], C_in = cfg[3];
    uint H_out = cfg[4], W_out = cfg[5], C_out = cfg[6];
    uint stride = cfg[7], dil = cfg[8], pad_mode = cfg[9];
    uint pre_silu = cfg[10], pre_up = cfg[11], has_skip = cfg[12], do_clip = cfg[13];
    float res_scale = fcfg[0], clip_val = fcfg[1];
    uint co = gid.x, ox = gid.y, no = gid.z;
    if (co >= C_out || ox >= W_out || no >= N * H_out) return;
    uint n = no / H_out, oy = no - n * H_out;
    int base_y = (pad_mode == 2u) ? int(oy * stride) : int(oy * stride) - int(dil);
    int base_x = (pad_mode == 2u) ? int(ox * stride) : int(ox * stride) - int(dil);
    float acc = float(B[co]);
    for (uint tap = 0; tap < 9u; ++tap) {
        int iy = base_y + int((tap / 3u) * dil);
        int ix = base_x + int((tap % 3u) * dil);
        device const half *wp = W + (ulong(co) * 9ul + tap) * C_in;
        for (uint ci = 0; ci < C_in; ++ci) {
            acc = fma(sample_conv_in(X, n, iy, ix, ci, H_in, W_in, C_in, pad_mode, pre_silu, pre_up), float(wp[ci]), acc);
        }
    }
    ulong dst = (ulong(no) * W_out + ox) * C_out + co;
    if (has_skip) acc = float(Skip[dst]) + res_scale * acc;
    if (do_clip) acc = clamp(acc, -clip_val, clip_val);
    Y[dst] = half(acc);
}

kernel void pixr_dw_time_silu(
    constant uint *cfg [[buffer(0)]],
    device const half *prev [[buffer(1)]],
    device const half *cur [[buffer(2)]],
    device const half *dw_w [[buffer(3)]],
    device const half *dw_b [[buffer(4)]],
    device half *out [[buffer(5)]],
    uint3 gid [[thread_position_in_grid]])
{
    uint T = cfg[0], HW = cfg[1], C = cfg[2], is_first = cfg[3];
    uint c = gid.x, p = gid.y, t = gid.z;
    if (c >= C || p >= HW || t >= T) return;
    auto fetch = [&](uint idx) -> float {
        if (is_first) {
            uint f = idx < 2u ? 0u : idx - 2u;
            return float(cur[(ulong(f) * HW + p) * C + c]);
        } else {
            if (idx < 2u) return float(prev[(ulong(idx) * HW + p) * C + c]);
            return float(cur[(ulong(idx - 2u) * HW + p) * C + c]);
        }
    };
    float v = fetch(t) * float(dw_w[c]) + fetch(t + 1u) * float(dw_w[C + c]) + fetch(t + 2u) * float(dw_w[2u * C + c]) + float(dw_b[c]);
    out[(ulong(t) * HW + p) * C + c] = half(silu_f(v));
}

kernel void pixr_pw_residual(
    constant uint *cfg [[buffer(0)]],
    device const half *x [[buffer(1)]],
    device const half *W [[buffer(2)]],
    device const half *B [[buffer(3)]],
    device const half *Skip [[buffer(4)]],
    device half *Y [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint M = cfg[0], C_in = cfg[1], C_out = cfg[2], has_skip = cfg[3];
    uint co = gid.x, m = gid.y;
    if (co >= C_out || m >= M) return;
    device const half4 *xp = (device const half4 *)(x + ulong(m) * C_in);
    device const half4 *wp = (device const half4 *)(W + ulong(co) * C_in);
    float acc = float(B[co]);
    uint c4 = C_in >> 2;
    for (uint i = 0; i < c4; ++i) acc += dot(float4(xp[i]), float4(wp[i]));
    ulong dst = ulong(m) * C_out + co;
    if (has_skip) acc += float(Skip[dst]);
    Y[dst] = half(acc);
}

kernel void pixr_down_time_conv_shortcut(
    constant uint *cfg [[buffer(0)]],
    device const half *prev_y [[buffer(1)]],
    device const half *y [[buffer(2)]],
    device const half *tc_w [[buffer(3)]],
    device const half *tc_b [[buffer(4)]],
    device const half *x_in [[buffer(5)]],
    device half *out [[buffer(6)]],
    uint3 gid [[thread_position_in_grid]])
{
    uint T_in = cfg[0], H_in = cfg[1], W_in = cfg[2], C_in = cfg[3];
    uint T_out = cfg[4], H_out = cfg[5], W_out = cfg[6], C_out = cfg[7];
    uint is_first = cfg[8], has_shortcut = cfg[9];
    uint co = gid.x, ox = gid.y, no = gid.z;
    if (co >= C_out || ox >= W_out || no >= T_out * H_out) return;
    uint ot = no / H_out, oy = no - ot * H_out;
    uint p_out = oy * W_out + ox;
    uint HW_out = H_out * W_out;
    auto fetch_y = [&](uint idx, uint c) -> float {
        if (is_first) {
            uint f = idx < 2u ? 0u : idx - 2u;
            return float(y[(ulong(f) * HW_out + p_out) * C_out + c]);
        } else {
            if (idx == 0u) return float(prev_y[ulong(p_out) * C_out + c]);
            return float(y[(ulong(idx - 1u) * HW_out + p_out) * C_out + c]);
        }
    };
    float acc = float(tc_b[co]);
    device const half *wp = tc_w + ulong(co) * (3u * C_out);
    for (uint k = 0; k < 3u; ++k) {
        uint idx = ot * 2u + k;
        for (uint ci = 0; ci < C_out; ++ci) {
            acc = fma(fetch_y(idx, ci), float(wp[k * C_out + ci]), acc);
        }
    }
    if (has_shortcut) {
        uint group = (4u * C_in) / C_out;
        float sc_sum = 0.0f;
        uint t0 = is_first ? (ot == 0u ? 0u : ot * 2u - 1u) : ot * 2u;
        uint t1 = is_first ? (ot * 2u) : (ot * 2u + 1u);
        for (uint g = 0; g < group; ++g) {
            uint flat = co * group + g;
            uint c_in = flat >> 2;
            uint dh = (flat >> 1) & 1u;
            uint dw = flat & 1u;
            ulong pos0 = ((ulong(t0) * H_in + oy * 2u + dh) * W_in + ox * 2u + dw) * C_in + c_in;
            ulong pos1 = ((ulong(t1) * H_in + oy * 2u + dh) * W_in + ox * 2u + dw) * C_in + c_in;
            sc_sum += 0.5f * (float(x_in[pos0]) + float(x_in[pos1]));
        }
        acc += sc_sum / float(group);
    }
    out[(ulong(no) * W_out + ox) * C_out + co] = half(acc);
}

kernel void pixr_readout_ln_f16(
    constant uint *cfg [[buffer(0)]],
    device const half *x [[buffer(1)]],
    device const float *w [[buffer(2)]],
    device const float *b [[buffer(3)]],
    device half *out [[buffer(4)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd [[simdgroup_index_in_threadgroup]])
{
    uint D = cfg[0];
    uint spans = D >> 10;
    ulong base = ulong(row) * ulong(D >> 3);
    threadgroup float sum_tg[4], sq_tg[4];
    float vals[32];
    float s1 = 0.0f, s2 = 0.0f;
    for (uint i = 0; i < spans; ++i) {
        uint c8 = tid + i * 128u;
        device const half4 *xp = (device const half4 *)(x + (base + c8) * 8ul);
        float4 a = float4(xp[0]), b4 = float4(xp[1]);
        vals[i * 8u + 0u] = a.x; vals[i * 8u + 1u] = a.y; vals[i * 8u + 2u] = a.z; vals[i * 8u + 3u] = a.w;
        vals[i * 8u + 4u] = b4.x; vals[i * 8u + 5u] = b4.y; vals[i * 8u + 6u] = b4.z; vals[i * 8u + 7u] = b4.w;
        s1 += (a.x + a.y) + (a.z + a.w) + (b4.x + b4.y) + (b4.z + b4.w);
        s2 += dot(a, a) + dot(b4, b4);
    }
    s1 = simd_sum(s1);
    s2 = simd_sum(s2);
    if (lane == 0u) { sum_tg[simd] = s1; sq_tg[simd] = s2; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mean = ((sum_tg[0] + sum_tg[1]) + (sum_tg[2] + sum_tg[3])) / float(D);
    float squares = (sq_tg[0] + sq_tg[1]) + (sq_tg[2] + sq_tg[3]);
    float inv = rsqrt(max(squares / float(D) - mean * mean, 0.0f) + 1e-5f);
    for (uint i = 0; i < spans; ++i) {
        uint c8 = tid + i * 128u;
        device const float4 *wp = (device const float4 *)(w + c8 * 8u);
        device const float4 *bp = (device const float4 *)(b + c8 * 8u);
        float4 va(vals[i * 8u + 0u], vals[i * 8u + 1u], vals[i * 8u + 2u], vals[i * 8u + 3u]);
        float4 vb(vals[i * 8u + 4u], vals[i * 8u + 5u], vals[i * 8u + 6u], vals[i * 8u + 7u]);
        device half4 *op = (device half4 *)(out + (base + c8) * 8ul);
        op[0] = half4(fma((va - mean) * inv, wp[0], bp[0]));
        op[1] = half4(fma((vb - mean) * inv, wp[1], bp[1]));
    }
}

kernel void pixr_readout_ln_bf16_to_f16(
    constant uint *cfg [[buffer(0)]],
    device const bfloat *x [[buffer(1)]],
    device const float *w [[buffer(2)]],
    device const float *b [[buffer(3)]],
    device half *out [[buffer(4)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd [[simdgroup_index_in_threadgroup]])
{
    uint D = cfg[0];
    uint spans = D >> 10;
    ulong base = ulong(row) * ulong(D >> 3);
    threadgroup float sum_tg[4], sq_tg[4];
    float vals[32];
    float s1 = 0.0f, s2 = 0.0f;
    for (uint i = 0; i < spans; ++i) {
        uint c8 = tid + i * 128u;
        device const bfloat4 *xp = (device const bfloat4 *)(x + (base + c8) * 8ul);
        float4 a = float4(xp[0]), b4 = float4(xp[1]);
        vals[i * 8u + 0u] = a.x; vals[i * 8u + 1u] = a.y; vals[i * 8u + 2u] = a.z; vals[i * 8u + 3u] = a.w;
        vals[i * 8u + 4u] = b4.x; vals[i * 8u + 5u] = b4.y; vals[i * 8u + 6u] = b4.z; vals[i * 8u + 7u] = b4.w;
        s1 += (a.x + a.y) + (a.z + a.w) + (b4.x + b4.y) + (b4.z + b4.w);
        s2 += dot(a, a) + dot(b4, b4);
    }
    s1 = simd_sum(s1);
    s2 = simd_sum(s2);
    if (lane == 0u) { sum_tg[simd] = s1; sq_tg[simd] = s2; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mean = ((sum_tg[0] + sum_tg[1]) + (sum_tg[2] + sum_tg[3])) / float(D);
    float squares = (sq_tg[0] + sq_tg[1]) + (sq_tg[2] + sq_tg[3]);
    float inv = rsqrt(max(squares / float(D) - mean * mean, 0.0f) + 1e-5f);
    for (uint i = 0; i < spans; ++i) {
        uint c8 = tid + i * 128u;
        device const float4 *wp = (device const float4 *)(w + c8 * 8u);
        device const float4 *bp = (device const float4 *)(b + c8 * 8u);
        float4 va(vals[i * 8u + 0u], vals[i * 8u + 1u], vals[i * 8u + 2u], vals[i * 8u + 3u]);
        float4 vb(vals[i * 8u + 4u], vals[i * 8u + 5u], vals[i * 8u + 6u], vals[i * 8u + 7u]);
        device half4 *op = (device half4 *)(out + (base + c8) * 8ul);
        op[0] = half4(fma((va - mean) * inv, wp[0], bp[0]));
        op[1] = half4(fma((vb - mean) * inv, wp[1], bp[1]));
    }
}

kernel void pixr_readout_unfold(
    constant uint *cfg [[buffer(0)]],
    device const half *proj [[buffer(1)]],
    device half *out [[buffer(2)]],
    uint3 gid [[thread_position_in_grid]])
{
    uint gh = cfg[0], gw = cfg[1], side = cfg[2], pdim = cfg[3], drop_first3 = cfg[4];
    uint H = gh * side, W = gw * side;
    uint F = drop_first3 ? 1u : 4u;
    uint c = gid.x, x = gid.y, nt = gid.z;
    if (c >= pdim || x >= W || nt >= F * H) return;
    uint f = nt / H, y = nt - f * H;
    uint t_sub = drop_first3 ? 3u : f;
    uint gy = y / side, dy = y - gy * side;
    uint gx = x / side, dx = x - gx * side;
    uint tok = gy * gw + gx;
    uint out_dim = 4u * pdim * side * side;
    uint col = (((t_sub * pdim + c) * side + dy) * side + dx);
    out[(ulong(nt) * W + x) * pdim + c] = proj[ulong(tok) * out_dim + col];
}

kernel void pixr_readout_concat_cur_old(
    constant uint *cfg [[buffer(0)]],
    device const half *cur [[buffer(1)]],
    device const half *prev [[buffer(2)]],
    device half *out [[buffer(3)]],
    uint3 gid [[thread_position_in_grid]])
{
    uint F = cfg[0], H = cfg[1], W = cfg[2], C = cfg[3], has_prev = cfg[4];
    uint c = gid.x, x = gid.y, nt = gid.z;
    if (c >= 2u * C || x >= W || nt >= F * H) return;
    uint f = nt / H, y = nt - f * H;
    half v;
    if (c < C) {
        v = cur[(ulong(nt) * W + x) * C + c];
    } else {
        uint cc = c - C;
        if (f == 0u) {
            v = has_prev ? prev[(ulong(y) * W + x) * C + cc] : cur[(ulong(y) * W + x) * C + cc];
        } else {
            v = cur[(ulong((f - 1u) * H + y) * W + x) * C + cc];
        }
    }
    out[(ulong(nt) * W + x) * (2u * C) + c] = v;
}

kernel void pixr_readout_warp_sub(
    constant uint *cfg [[buffer(0)]],
    device const half *cur [[buffer(1)]],
    device const half *prev [[buffer(2)]],
    device const float *motion [[buffer(3)]],
    device half *out [[buffer(4)]],
    uint3 gid [[thread_position_in_grid]])
{
    uint F = cfg[0], H = cfg[1], W = cfg[2], C = cfg[3], has_prev = cfg[4];
    uint c = gid.x, x = gid.y, nt = gid.z;
    if (c >= C || x >= W || nt >= F * H) return;
    uint f = nt / H, y = nt - f * H;
    ulong pix = ulong(nt) * W + x;
    float fx_raw = 24.0f * tanh(motion[pix * 3ul + 0ul] / 24.0f);
    float fy_raw = 24.0f * tanh(motion[pix * 3ul + 1ul] / 24.0f);
    float col = clamp(float(x) + fx_raw, 0.0f, float(W - 1u));
    float row = clamp(float(y) + fy_raw, 0.0f, float(H - 1u));
    uint c0 = uint(col), r0 = uint(row);
    uint c1 = min(c0 + 1u, W - 1u), r1 = min(r0 + 1u, H - 1u);
    float fc = col - float(c0), fr = row - float(r0);
    device const half *src = (f == 0u && has_prev) ? prev : (cur + ulong((f == 0u ? 0u : f - 1u) * H) * W * C);
    float a = float(src[(ulong(r0) * W + c0) * C + c]) * (1.0f - fc) + float(src[(ulong(r0) * W + c1) * C + c]) * fc;
    float b = float(src[(ulong(r1) * W + c0) * C + c]) * (1.0f - fc) + float(src[(ulong(r1) * W + c1) * C + c]) * fc;
    float warped = a * (1.0f - fr) + b * fr;
    out[pix * C + c] = half(warped - float(cur[pix * C + c]));
}

kernel void pixr_readout_gate_mix(
    constant uint *cfg [[buffer(0)]],
    device const half *cur [[buffer(1)]],
    device const half *update [[buffer(2)]],
    device const float *motion [[buffer(3)]],
    device half *out [[buffer(4)]],
    uint3 gid [[thread_position_in_grid]])
{
    uint F = cfg[0], H = cfg[1], W = cfg[2], C = cfg[3], has_prev = cfg[4];
    uint c = gid.x, x = gid.y, nt = gid.z;
    if (c >= C || x >= W || nt >= F * H) return;
    uint f = nt / H;
    ulong pix = ulong(nt) * W + x;
    float g = (f == 0u && !has_prev) ? 0.0f : (1.0f / (1.0f + exp(-motion[pix * 3ul + 2ul])));
    out[pix * C + c] = half(float(cur[pix * C + c]) + float(half(g)) * float(update[pix * C + c]));
}

kernel void pixr_rgb_to_uint8(
    constant uint *cfg [[buffer(0)]],
    device const float *rgb [[buffer(1)]],
    device uchar *out_u8 [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= cfg[0]) return;
    float v = (clamp(rgb[gid], -1.0f, 1.0f) + 1.0f) * 127.5f;
    out_u8[gid] = uchar(clamp(int(rint(v)), 0, 255));
}

kernel void pixr_f16_to_f32(
    constant uint *cfg [[buffer(0)]],
    device const half *src [[buffer(1)]],
    device float *dst [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= cfg[0]) return;
    dst[gid] = float(src[gid]);
}
